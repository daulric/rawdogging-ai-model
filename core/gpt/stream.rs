use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

use rand::seq::SliceRandom;
use rand::Rng;

use crate::core::gpt::vocab::Vocab;

/// Streams text files line-by-line into a bounded-RAM token chunk buffer,
/// carrying over `context` overlap tokens across chunk and file boundaries
/// so no token transitions are lost, and dropping old chunks once fed.
pub struct StreamingTokenLoader {
    paths: Vec<String>,
    file_idx: usize,
    reader: Option<BufReader<File>>,
    chunk_capacity: usize,
    overlap: usize,
    carryover: Vec<usize>,
    current_chunk: Vec<usize>,
    window_starts: Vec<usize>,
    window_cursor: usize,
    shuffle_windows: bool,
    pub total_tokens_streamed: usize,
    pub epochs_completed: usize,
}

impl StreamingTokenLoader {
    pub fn new(paths: Vec<String>, chunk_capacity: usize, context: usize, shuffle_windows: bool) -> Result<Self, &'static str> {
        let valid_paths: Vec<String> = paths
            .into_iter()
            .filter(|p| Path::new(p).exists())
            .collect();

        if valid_paths.is_empty() {
            return Err("no valid corpus files found for streaming");
        }

        return Ok(Self {
            paths: valid_paths,
            file_idx: 0,
            reader: None,
            chunk_capacity: chunk_capacity.max(context + 2),
            overlap: context,
            carryover: Vec::with_capacity(context),
            current_chunk: Vec::new(),
            window_starts: Vec::new(),
            window_cursor: 0,
            shuffle_windows,
            total_tokens_streamed: 0,
            epochs_completed: 0,
        })
    }

    pub fn load_next_chunk(&mut self, vocab: &Vocab, rng: &mut impl Rng) -> Result<bool, &'static str> {
        // Drop previous chunk from RAM before filling the next one.
        self.current_chunk.clear();
        self.current_chunk.shrink_to_fit();
        self.current_chunk.extend_from_slice(&self.carryover);

        let mut line = String::new();
        let mut guard_passes = 0usize;

        while self.current_chunk.len() < self.chunk_capacity {
            if self.reader.is_none() {
                if self.file_idx >= self.paths.len() {
                    self.file_idx = 0;
                    self.epochs_completed += 1;
                    guard_passes += 1;
                    if guard_passes > 1 && self.current_chunk.len() <= self.carryover.len() {
                        return Ok(false);
                    }
                    // If we already accumulated tokens in this chunk, yield it cleanly before wrapping.
                    if self.current_chunk.len() > self.overlap + 1 {
                        break;
                    }
                }
                let file = File::open(&self.paths[self.file_idx])
                    .map_err(|_| "failed to open corpus file for streaming")?;
                self.reader = Some(BufReader::with_capacity(64 * 1024, file));
            }

            line.clear();

            let bytes_read = self
                .reader
                .as_mut()
                .unwrap()
                .read_line(&mut line)
                .map_err(|_| "failed reading line from corpus file")?;

            if bytes_read == 0 {
                // Finished this file: drop reader and advance to next file without losing carryover.
                self.reader = None;
                self.file_idx += 1;
                continue;
            }

            let normalized = line.replace("\r\n", "\n").to_lowercase();
            let encoded = vocab.encode(&normalized);
            self.total_tokens_streamed += encoded.len();

            self.current_chunk.extend_from_slice(&encoded);
        }

        if self.current_chunk.len() <= self.overlap + 1 {
            return Ok(false);
        }

        // Save the trailing `overlap` tokens so the next chunk starts seamlessly without data loss.
        let keep_start = self.current_chunk.len().saturating_sub(self.overlap);
        self.carryover.clear();
        self.carryover.extend_from_slice(&self.current_chunk[keep_start..]);

        // Build all window start offsets within `current_chunk` (stride = context / 2, plus tail window).
        let max_start = self.current_chunk.len() - self.overlap - 1;
        let stride = (self.overlap / 2).max(1);
        self.window_starts.clear();
        let mut pos = 0usize;

        while pos <= max_start {
            self.window_starts.push(pos);
            pos += stride;
        }

        if self.window_starts.last().copied() != Some(max_start) {
            self.window_starts.push(max_start);
        }

        if self.shuffle_windows {
            self.window_starts.shuffle(rng);
        }

        self.window_cursor = 0;

        return Ok(true);
    }

    pub fn next_window(&mut self, vocab: &Vocab, rng: &mut impl Rng) -> Result<(&[usize], &[usize]), &'static str> {
        if self.window_cursor >= self.window_starts.len() {
            if !self.load_next_chunk(vocab, rng)? {
                return Err("corpus did not contain enough tokens for context window");
            }
        }

        let start = self.window_starts[self.window_cursor];
        self.window_cursor += 1;
        let end = start + self.overlap;
        
        return Ok((
            &self.current_chunk[start..end],
            &self.current_chunk[start + 1..end + 1],
        ))
    }

    pub fn current_chunk_len(&self) -> usize {
        return self.current_chunk.len()
    }
}

/// Samples up to `max_bytes` across `paths` using `BufReader` so BPE vocab construction
/// never loads huge datasets into RAM.
pub fn sample_corpus_for_vocab(paths: &[String], max_bytes: usize) -> Result<String, &'static str> {
    let valid: Vec<&String> = paths.iter().filter(|p| Path::new(p.as_str()).exists()).collect();
    
    if valid.is_empty() {
        return Err("no valid corpus files found");
    }

    let per_file_budget = (max_bytes / valid.len()).max(64 * 1024);
    let mut out = String::with_capacity(max_bytes.min(8 * 1024 * 1024));

    for path in valid {
        let file = File::open(path).map_err(|_| "failed to open corpus file for vocab")?;
        let mut reader = BufReader::with_capacity(64 * 1024, file);
        let mut line = String::new();
        let mut file_bytes = 0usize;
        
        while file_bytes < per_file_budget && out.len() < max_bytes {
            line.clear();
            let n = reader.read_line(&mut line).map_err(|_| "failed reading vocab sample")?;
            if n == 0 {
                break;
            }
            let norm = line.replace("\r\n", "\n").to_lowercase();
            out.push_str(&norm);
            file_bytes += norm.len();
        }
    }
    
    return Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn streams_all_tokens_with_overlap_and_bounded_ram() {
        let tmp_dir = std::env::temp_dir();
        let p1 = tmp_dir.join("rawdog_stream_test_1.txt");
        let p2 = tmp_dir.join("rawdog_stream_test_2.txt");

        let text1 = "the quick brown fox jumps over the lazy dog.\n".repeat(40);
        let text2 = "a wizard is never late nor is he early.\n".repeat(40);
        std::fs::write(&p1, &text1).unwrap();
        std::fs::write(&p2, &text2).unwrap();

        let full = format!("{text1}{text2}");
        let vocab = Vocab::from_text(&full);
        let expected_tokens = vocab.encode(&full).len();

        let mut loader = StreamingTokenLoader::new(
            vec![p1.to_string_lossy().to_string(), p2.to_string_lossy().to_string()],
            256,
            16,
            false,
        )
        .unwrap();

        let mut rng = rand::rng();
        let mut chunks = 0usize;
        while loader.epochs_completed == 0 {
            assert!(loader.load_next_chunk(&vocab, &mut rng).unwrap());
            assert!(loader.current_chunk_len() <= 256 + 128);
            chunks += 1;
            if chunks > 100 {
                break;
            }
        }

        assert!(chunks >= 2);
        assert!(loader.total_tokens_streamed >= expected_tokens);

        let _ = std::fs::remove_file(&p1);
        let _ = std::fs::remove_file(&p2);
    }
}
