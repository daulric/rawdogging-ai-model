#![allow(dead_code)]

use crate::core::layers::dense_layer::Layer;
use crate::core::matrix::Matrix;
use crate::core::run::types::TrainingSample;
use crate::core::run::utils::sample_with_temperature;

pub const VOCAB: &str = "abcdefghijklmnopqrstuvwxyz .";
pub const WINDOW_SIZE: usize = 12;

fn char_to_one_hot(ch: char, vocab_length: usize) -> Matrix {
    let idx = VOCAB.chars().position(|c| c == ch);

    (0..vocab_length)
        .map(|i| vec![if Some(i) == idx { 1.0 } else { 0.0 }])
        .collect()
}

fn window_to_one_hot(window_str: &str) -> Matrix {
    let mut input: Matrix = Vec::new();

    for ch in window_str.chars() {
        input.extend(char_to_one_hot(ch, VOCAB.len()));
    }

    input
}

pub fn generate_self_text(layers: &mut [Layer], seed: &str, steps: usize, temperature: f64) -> String {
    let clean_seed = seed.to_lowercase();
    let seed_len = clean_seed.chars().count();

    let mut generated = if seed_len < WINDOW_SIZE {
        format!("{}{}", " ".repeat(WINDOW_SIZE - seed_len), clean_seed)
    } else {
        clean_seed
    };

    for _ in 0..steps {
        let window_str: String = generated
            .chars()
            .rev()
            .take(WINDOW_SIZE)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect();

        let mut current: Matrix = window_to_one_hot(&window_str);

        for layer in layers.iter_mut() {
            current = layer.activate(&current);
        }

        let next_idx = sample_with_temperature(&current, temperature);
        let next_char = VOCAB.chars().nth(next_idx).unwrap_or(' ');
        generated.push(next_char);
    }

    generated.trim_start().to_string()
}

pub fn build_text_samples(texts: &[&str], window_size: usize) -> Vec<TrainingSample> {
    let mut samples: Vec<TrainingSample> = Vec::new();
    let pad = " ".repeat(window_size);

    for raw_text in texts {
        let text = format!("{}{}", pad, raw_text.to_lowercase().trim());
        let chars: Vec<char> = text.chars().collect();

        if chars.len() <= window_size {
            continue;
        }

        for i in 0..(chars.len() - window_size) {
            let window_chars = &chars[i..i + window_size];
            let next_char = chars[i + window_size];

            // Skip characters outside VOCAB
            if !VOCAB.contains(next_char) {
                continue;
            }
            if window_chars.iter().any(|&ch| !VOCAB.contains(ch)) {
                continue;
            }

            let window_str: String = window_chars.iter().collect();
            let input: Matrix = window_to_one_hot(&window_str);
            let target: Matrix = char_to_one_hot(next_char, VOCAB.len());

            samples.push(TrainingSample { input, target });
        }
    }

    samples
}
