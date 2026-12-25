use std::fs::File;
use std::io::{BufRead, BufReader};
use std::process::Command;

use serde_json::Value;

fn url_encode(input: &str) -> String {
    let mut out = String::with_capacity(input.len() * 3);
    for b in input.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(b as char);
            }
            b' ' => out.push_str("%20"),
            _ => out.push_str(&format!("%{:02X}", b)),
        }
    }
    out
}

fn fetch_json(url: &str) -> Result<Value, String> {
    let output = Command::new("curl")
        .args(["-sL", "--max-time", "8", "-A", "rawdogging-ai-model/0.1", url])
        .output()
        .map_err(|e| format!("failed to run curl: {e}"))?;

    if !output.status.success() {
        return Err(format!("curl exited with status {}", output.status));
    }

    return serde_json::from_slice(&output.stdout).map_err(|e| format!("invalid JSON response: {e}"))
}

fn trim_to_sentence(text: &str, max_chars: usize) -> String {
    let trimmed = text.trim();

    if trimmed.chars().count() <= max_chars {
        return trimmed.to_string();
    }

    let prefix: String = trimmed.chars().take(max_chars).collect();

    if let Some(pos) = prefix.rfind(['.', '!', '?']) {
        if pos >= 20 {
            return prefix[..=pos].trim().to_string();
        }
    }

    if let Some(space_pos) = prefix.rfind(char::is_whitespace) {
        let cut = prefix[..space_pos].trim_end_matches([',', ';', ':', '-']).trim();
        if !cut.is_empty() {
            return format!("{cut}.");
        }
    }
    
    return format!("{}.", prefix.trim())
}

fn strip_html_tags(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut in_tag = false;

    for ch in s.chars() {
        match ch {
            '<' => in_tag = true,
            '>' => in_tag = false,
            _ if !in_tag => out.push(ch),
            _ => {}
        }
    }

    return out.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Queries Wikipedia's search + summary API and returns a clean lowercase snippet.
pub fn wiki_search(query: &str) -> Result<String, String> {
    let q = query.trim();

    if q.is_empty() {
        return Err("empty search query".to_string());
    }

    let encoded_q = url_encode(q);
    let search_url = format!(
        "https://en.wikipedia.org/w/api.php?action=query&list=search&srsearch={encoded_q}&srlimit=1&format=json"
    );

    let search_json = fetch_json(&search_url)?;
    let hit = search_json["query"]["search"]
        .as_array()
        .and_then(|arr| arr.first())
        .ok_or_else(|| format!("no wikipedia results found for \"{q}\""))?;

    let title = hit["title"]
        .as_str()
        .ok_or_else(|| "missing wikipedia title".to_string())?;
    let snippet = hit["snippet"].as_str().unwrap_or("");

    let encoded_title = url_encode(title);
    let summary_url = format!(
        "https://en.wikipedia.org/w/api.php?action=query&prop=extracts&exintro=1&explaintext=1&exsentences=2&titles={encoded_title}&format=json"
    );

    let extract = match fetch_json(&summary_url) {
        Ok(sum_json) => sum_json["query"]["pages"]
            .as_object()
            .and_then(|pages| pages.values().next())
            .and_then(|page| page["extract"].as_str())
            .unwrap_or("")
            .to_string(),
        Err(_) => String::new(),
    };

    let clean = strip_html_tags(if extract.trim().is_empty() {
        snippet
    } else {
        &extract
    });

    let result = trim_to_sentence(&clean.to_lowercase(), 240);
    if result.is_empty() {
        return Ok(title.to_lowercase())
    } else {
        return Ok(result)
    }
}

pub fn local_corpus_search(query: &str) -> Option<String> {
    let keywords: Vec<String> = query
        .to_lowercase()
        .split_whitespace()
        .filter(|w| w.len() >= 3)
        .map(|w| w.trim_matches(|c: char| !c.is_alphanumeric()).to_string())
        .filter(|w| !w.is_empty())
        .collect();

    if keywords.is_empty() {
        return None;
    }

    let candidates = [
        "data/text/combined_sentences.txt",
        "data/text/english_corpus.txt",
    ];

    for path in candidates {
        let Ok(file) = File::open(path) else {
            continue;
        };

        let reader = BufReader::new(file);
        let mut best: Option<(usize, String)> = None;
        
        for (idx, line) in reader.lines().enumerate() {
            if idx >= 100_000 {
                break;
            }
            
            let Ok(s) = line else { continue };
            let lower = s.to_lowercase();
            let score = keywords.iter().filter(|kw| lower.contains(kw.as_str())).count();
            
            if score == keywords.len() {
                return Some(trim_to_sentence(&lower, 240));
            }

            if score > 0 && best.as_ref().is_none_or(|(b, _)| score > *b) {
                best = Some((score, trim_to_sentence(&lower, 240)));
            }
        }

        if let Some((_, match_line)) = best {
            return Some(match_line);
        }
    }

    return None
}

/// Searches Wikipedia first and falls back to the local corpus if offline.
pub fn search(query: &str) -> String {
    match wiki_search(query) {
        Ok(res) => res,
        Err(err) => local_corpus_search(query).unwrap_or_else(|| format!("search error: {err}")),
    }
}