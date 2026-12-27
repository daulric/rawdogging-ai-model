use std::collections::HashMap;

#[derive(Clone, Debug)]
pub struct Vocab {
    pub chars: Vec<char>,
    pub tokens: Vec<String>,
    pub merges: Vec<(usize, usize)>,
    char_to_id: HashMap<char, usize>,
    merge_ranks: HashMap<(usize, usize), (usize, usize)>,
    pub fallback_id: usize,
}

fn pretokenize(text: &str) -> Vec<&str> {
    let bytes = text.as_bytes();
    let mut chunks = Vec::new();
    let mut i = 0;
    
    while i < bytes.len() {
        let ch = text[i..].chars().next().unwrap();
        let ch_len = ch.len_utf8();
        if ch == '\n' {
            chunks.push(&text[i..i + ch_len]);
            i += ch_len;
        } else if ch == ' ' {
            let next_start = i + ch_len;
            if next_start < bytes.len() {
                let next_ch = text[next_start..].chars().next().unwrap();
                if next_ch.is_alphabetic() {
                    let mut end = next_start + next_ch.len_utf8();
                    while end < bytes.len() {
                        let c = text[end..].chars().next().unwrap();
                        if c.is_alphabetic() {
                            end += c.len_utf8();
                        } else {
                            break;
                        }
                    }
                    chunks.push(&text[i..end]);
                    i = end;
                    continue;
                }
            }
            chunks.push(&text[i..i + ch_len]);
            i += ch_len;
        } else if ch.is_alphabetic() {
            let mut end = i + ch_len;

            while end < bytes.len() {
                let c = text[end..].chars().next().unwrap();
                if c.is_alphabetic() {
                    end += c.len_utf8();
                } else {
                    break;
                }
            }

            chunks.push(&text[i..end]);
            i = end;
        } else {
            chunks.push(&text[i..i + ch_len]);
            i += ch_len;
        }
    }
    
    return chunks
}

impl Vocab {
    pub fn from_text(text: &str) -> Self {
        let mut chars: Vec<char> = text.chars().collect();
        chars.sort_unstable();
        chars.dedup();
        return Self::from_chars(chars)
    }

    pub fn from_chars(chars: Vec<char>) -> Self {
        let tokens: Vec<String> = chars.iter().map(|c| c.to_string()).collect();
        let char_to_id: HashMap<char, usize> = chars.iter().enumerate().map(|(i, &c)| (c, i)).collect();
        let fallback_id = char_to_id.get(&' ').copied().unwrap_or(0);
        
        return Self {
            chars,
            tokens,
            merges: Vec::new(),
            char_to_id,
            merge_ranks: HashMap::new(),
            fallback_id,
        }
    }

    pub fn from_bpe(tokens: Vec<String>, merges: Vec<(usize, usize)>) -> Self {
        let mut chars = Vec::new();
        let mut char_to_id = HashMap::new();
        
        for (i, tok) in tokens.iter().enumerate() {
            let mut it = tok.chars();
            if let (Some(c), None) = (it.next(), it.next()) {
                chars.push(c);
                char_to_id.insert(c, i);
            }
        }
        
        let base_count = tokens.len() - merges.len();
        let mut merge_ranks = HashMap::with_capacity(merges.len());
        
        for (rank, &(a, b)) in merges.iter().enumerate() {
            merge_ranks.insert((a, b), (rank, base_count + rank));
        }

        let fallback_id = char_to_id.get(&' ').copied().unwrap_or(0);
        
        return Self {
            chars,
            tokens,
            merges,
            char_to_id,
            merge_ranks,
            fallback_id,
        }
    }

    pub fn train_bpe(text: &str, target_vocab_size: usize) -> Self {
        let mut base_chars: Vec<char> = text.chars().collect();
        base_chars.sort_unstable();
        base_chars.dedup();

        let mut tokens: Vec<String> = base_chars.iter().map(|c| c.to_string()).collect();
        let char_to_id: HashMap<char, usize> =
            base_chars.iter().enumerate().map(|(i, &c)| (c, i)).collect();
        let fallback_id = char_to_id.get(&' ').copied().unwrap_or(0);

        let mut chunk_counts: HashMap<Vec<usize>, usize> = HashMap::new();
        for chunk in pretokenize(text) {
            let ids: Vec<usize> = chunk
                .chars()
                .map(|c| char_to_id.get(&c).copied().unwrap_or(fallback_id))
                .collect();
            if ids.len() >= 2 {
                *chunk_counts.entry(ids).or_insert(0) += 1;
            }
        }

        let mut word_freqs: Vec<(Vec<usize>, usize)> = chunk_counts.into_iter().collect();
        let mut merges = Vec::new();

        while tokens.len() < target_vocab_size {
            let mut pair_counts: HashMap<(usize, usize), usize> = HashMap::new();
            for (ids, freq) in &word_freqs {
                for w in ids.windows(2) {
                    *pair_counts.entry((w[0], w[1])).or_insert(0) += *freq;
                }
            }

            let Some((&best_pair, &best_freq)) = pair_counts
                .iter()
                .max_by(|a, b| a.1.cmp(b.1).then_with(|| b.0.cmp(a.0)))
            else {
                break;
            };
            if best_freq < 2 {
                break;
            }

            let new_id = tokens.len();
            let merged_str = format!("{}{}", tokens[best_pair.0], tokens[best_pair.1]);
            tokens.push(merged_str);
            merges.push(best_pair);

            for (ids, _) in &mut word_freqs {
                let mut i = 0;
                while i + 1 < ids.len() {
                    if ids[i] == best_pair.0 && ids[i + 1] == best_pair.1 {
                        ids[i] = new_id;
                        ids.remove(i + 1);
                    } else {
                        i += 1;
                    }
                }
            }
        }

        Self::from_bpe(tokens, merges)
    }

    pub fn is_bpe(&self) -> bool {
        return !self.merges.is_empty()
    }

    pub fn len(&self) -> usize {
        return self.tokens.len()
    }

    pub fn is_empty(&self) -> bool {
        return self.tokens.is_empty()
    }

    pub fn token_ends_sentence(&self, id: usize) -> bool {
        return self.tokens
            .get(id)
            .is_some_and(|t| t.ends_with(['.', '?', '!', '\n']))
    }

    pub fn encode(&self, text: &str) -> Vec<usize> {
        if self.merges.is_empty() {
            return text
                .chars()
                .map(|ch| self.char_to_id.get(&ch).copied().unwrap_or(self.fallback_id))
                .collect();
        }

        let mut out = Vec::new();
        for chunk in pretokenize(text) {
            let mut ids: Vec<usize> = chunk
                .chars()
                .map(|ch| self.char_to_id.get(&ch).copied().unwrap_or(self.fallback_id))
                .collect();
            while ids.len() >= 2 {
                let mut best_pos = None;
                let mut best_rank = usize::MAX;
                let mut best_merged = 0;
                for i in 0..ids.len() - 1 {
                    if let Some(&(rank, merged)) = self.merge_ranks.get(&(ids[i], ids[i + 1])) {
                        if rank < best_rank {
                            best_rank = rank;
                            best_pos = Some(i);
                            best_merged = merged;
                        }
                    }
                }
                if let Some(pos) = best_pos {
                    ids[pos] = best_merged;
                    ids.remove(pos + 1);
                } else {
                    break;
                }
            }
            out.extend_from_slice(&ids);
        }
        out
    }

    pub fn decode(&self, ids: &[usize]) -> String {
        let mut out = String::new();
        
        for &id in ids {
            if let Some(tok) = self.tokens.get(id) {
                out.push_str(tok);
            }
        }
        
        return out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bpe_round_trip_and_compression() {
        let sample = "q: hello, how are you?\na: i am doing well, thank you!\nq: what is your name?\na: i am doing well!\n";
        let vocab = Vocab::train_bpe(sample, 64);
        assert!(vocab.is_bpe());
        let ids = vocab.encode(sample);
        assert!(ids.len() < sample.chars().count());
        assert_eq!(vocab.decode(&ids), sample);
    }
}
