use std::collections::HashMap;

#[derive(Clone, Debug)]
pub struct Vocab {
    pub chars: Vec<char>,
    char_to_id: HashMap<char, usize>,
    pub fallback_id: usize,
}

impl Vocab {
    pub fn from_text(text: &str) -> Self {
        let mut chars: Vec<char> = text.chars().collect();
        chars.sort_unstable();
        chars.dedup();
        let char_to_id: HashMap<char, usize> =
            chars.iter().enumerate().map(|(i, &c)| (c, i)).collect();
        let fallback_id = char_to_id.get(&' ').copied().unwrap_or(0);
        Self {
            chars,
            char_to_id,
            fallback_id,
        }
    }

    pub fn from_chars(chars: Vec<char>) -> Self {
        let char_to_id: HashMap<char, usize> =
            chars.iter().enumerate().map(|(i, &c)| (c, i)).collect();
        let fallback_id = char_to_id.get(&' ').copied().unwrap_or(0);
        Self {
            chars,
            char_to_id,
            fallback_id,
        }
    }

    pub fn len(&self) -> usize {
        self.chars.len()
    }

    pub fn is_empty(&self) -> bool {
        self.chars.is_empty()
    }

    pub fn encode(&self, text: &str) -> Vec<usize> {
        text.chars()
            .map(|ch| self.char_to_id.get(&ch).copied().unwrap_or(self.fallback_id))
            .collect()
    }

    pub fn decode(&self, ids: &[usize]) -> String {
        ids.iter()
            .filter_map(|&id| self.chars.get(id).copied())
            .collect()
    }
}
