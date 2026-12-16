#![allow(dead_code)]
use std::ptr;
use rand::Rng;
use crate::core::matrix::Matrix;
use crate::core::layer::{ Layer};
use crate::core::activation::{ relu, sigmoid, softmax };

pub const VOCAB: &str = "abcdefghijklmnopqrstuvwxyz .";
pub const WINDOW_SIZE: usize = 12;

#[derive(Debug, serde::Serialize)]
pub struct LiteNeuron {
    pub weights: Vec<f64>,
    pub bias: f64,
}

#[derive(Debug, serde::Serialize)]
pub struct SerializedLayer {
    pub layer_index: usize,
    pub neurons: Vec<LiteNeuron>
}

#[derive(Debug)]
pub struct Parameters {
    pub total_params: usize,
    pub total_weights: usize,
    pub total_biases: usize,
    pub per_layer: Vec<LayerParams>,
}

#[derive(Debug)]
pub struct LayerParams {
    pub layer: usize,
    pub inputs: usize,
    pub neurons: usize,
    pub params: usize,
}

#[derive(Clone, Debug)]
pub struct TrainingSample {
    pub input: Matrix,
    pub target: Matrix,
}

pub struct TrainOptions {
    pub epochs: usize,
    pub learning_rate: f64,
    pub log_every: Option<usize>,
}

pub struct MatrixShape {
    pub rows: usize,
    pub cols: usize,
}

pub struct TrainResult {
    pub weights: Matrix, // Match whatever `output_layer.get_weights()` returns
    pub value: Matrix,
    pub shape: MatrixShape,
    pub params: Parameters,
    pub exported_weights: Vec<SerializedLayer>,
}

#[derive(Debug, Clone)]
pub struct TestResult {
    pub accuracy: f64,
    pub correct: usize,
    pub total: usize,
    pub loss: f64,
}

#[derive(Debug, Clone)]
pub struct SplitDataset {
    pub train_set: Vec<TrainingSample>,
    pub test_set: Vec<TrainingSample>,
}

fn shuffle_array<T: Clone>(items: &[T]) -> Vec<T> {
    let mut rng = rand::rng();
    let mut copied_arr = items.to_vec();

    for i in (1..copied_arr.len()).rev() {
        let j = rng.random_range(0..=i);
        copied_arr.swap(i, j);
    }

    return copied_arr;
}

pub pub fn forward_pass(layers: &mut [Layer], input: &Matrix) -> Matrix {
    let mut current = input.clone();
    
    for layer in layers {
        current = layer.activate(&current);
    }

    return current;
}

pub fn export_model_weights(layers: &mut [Layer]) -> Vec<SerializedLayer> {
    return layers
        .iter()
        .enumerate()
        .map(|(layer_index, layer)| SerializedLayer {
            layer_index,
            neurons: layer.neurons
                .iter()
                .map(|neuron| LiteNeuron {
                    weights: neuron.weights.iter().flatten().copied().collect(),
                    bias: neuron.bias,
                })
                .collect()

        })
        .collect();
}

fn char_to_one_hot(ch: char, vocab_length: usize) -> Matrix {
    let idx = VOCAB.chars().position(|c| c == ch);

    return (0..vocab_length)
        .map(|i| vec![if Some(i) == idx { 1.0 } else { 0.0 }])
        .collect();
}

fn window_to_one_hot(window_str: &str) -> Matrix {
    let mut input: Matrix = Vec::new();

    for ch in window_str.chars() {
        input.extend(char_to_one_hot(ch, VOCAB.len()));
    }

    return input;
}

fn count_parameters(layers: &[Layer]) -> Parameters {
    let mut total_weights = 0;
    let mut total_biases = 0;

    let per_layer: Vec<LayerParams> = layers
        .iter()
        .enumerate()
        .map(|(index, layer)| {
            let neurons = layer.neurons.len();
            let inputs = layer
                .neurons
                .first()
                .and_then(|n| n.weights.first())
                .map_or(0, |row| row.len());
            let weights = neurons * inputs;
            let biases = neurons;

            total_weights += weights;
            total_biases += biases;

            LayerParams {
                layer: index + 1,
                inputs,
                neurons,
                params: weights + biases,
            }
        })
        .collect();

    return Parameters {
        total_params: total_weights + total_biases,
        total_weights,
        total_biases,
        per_layer,
    };
}

fn argmax_index(output: &Matrix) -> usize {
    let mut best_idx = 0;
    let mut best_val = f64::NEG_INFINITY;

    for (i, row) in output.iter().enumerate() {
        let val = row.first().copied().unwrap_or(f64::NEG_INFINITY);
        if val > best_val {
            best_val = val;
            best_idx = i;
        }
    }

    return best_idx;
}

fn sample_with_temperature(output: &Matrix, temperature: f64) -> usize {
    if temperature <= 0.0 || output.is_empty() {
        return argmax_index(output);
    }

    let logits: Vec<f64> = output
        .iter()
        .map(|row| {
            let prob = row.first().copied().unwrap_or(1e-12).max(1e-12);
            return prob.ln() / temperature;
        })
        .collect();

    let max_logit = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);

    let weights: Vec<f64> = logits.iter().map(|&l| (l - max_logit).exp()).collect();
    let sum: f64 = weights.iter().sum();

    let mut rng = rand::rng();
    let mut r = rng.random_range(0.0..sum);

    for (i, &w) in weights.iter().enumerate() {
        r -= w;
        if r <= 0.0 {
            return i;
        }
    }

    return weights.len() - 1;
}

pub fn train(layers: &mut [Layer], training_data: &[TrainingSample], options: TrainOptions) -> Result<TrainResult, String> {
    let TrainOptions { epochs, learning_rate, log_every } = options;

    if !learning_rate.is_finite() || learning_rate > 1.0 {
        return Err("Learning Rate cant be these value; recommend to keep between 0.01 to 1".to_string());
    }

    if layers.is_empty() {
        return Err("Layers cant be empty".to_string());
    }

    let use_softmax_ce = {
        let output_layer = layers.last().unwrap();
        ptr::fn_addr_eq(output_layer.activation_fn, softmax as fn(&Matrix) -> Matrix)
    };

    let mut last_output: Matrix = vec![vec![0.0]];

    for epoch in 0..epochs {
        let mut total_loss = 0.0;
        let epoch_samples = shuffle_array(training_data);

        for sample in &epoch_samples {
            let TrainingSample { input, target } = sample;

            // forward passing
            let mut activatons: Vec<Matrix> = vec![input.clone()];
            for layer in layers.iter_mut() {
                let prev_output = activatons.last().expect("There are no inputs");
                let activated_output = layer.activate(prev_output);
                activatons.push(activated_output);
            }

            let output = activatons.last().expect("There are no activations");
            last_output = output.clone();

            let out_cols = output.first().map_or(0, |row| row.len());
            let target_cols = target.first().map_or(0, |row| row.len());

            if output.len() != target.len() || out_cols != target_cols {
                return Err(format!(
                    "Output shape [{}, {}] does not match target shape [{}, {}].",
                    output.len(),
                    out_cols,
                    target.len(),
                    target_cols
                ));
            }

            let sample_loss = if use_softmax_ce {
                -output
                    .iter()
                    .enumerate()
                    .map(|(i, row)| {
                        row.iter()
                            .enumerate()
                            .map(|(j, &val)| target[i][j] * val.max(1e-12).ln())
                            .sum::<f64>()
                    })
                    .sum::<f64>()
            } else {
                output.iter()
                    .enumerate()
                    .map(|(i, row)| {
                        row.iter()
                            .enumerate()
                            .map(|(j, &val)| (val - target[i][j]).powi(2))
                            .sum::<f64>()
                    })
                    .sum::<f64>() / output.len() as f64
            };

            total_loss += sample_loss;

            // Backward pass
            let mut error: Matrix = output
                .iter()
                .enumerate()
                .map(|(i, row)| {
                    row.iter()
                        .enumerate()
                        .map(|(j, &val)| val - target[i][j])
                        .collect()
                })
                .collect();

            let num_layers = layers.len();

            for layer_index in (0..num_layers).rev() {
                let layer = &mut layers[layer_index];
                let prev_activation = &activatons[layer_index];

                let deltas: Vec<f64> = layer
                    .neurons
                    .iter()
                    .enumerate()
                    .map(|(neuron_idx, neuron)| {
                        let err_val = error
                            .get(neuron_idx)
                            .and_then(|r| r.first())
                            .copied()
                            .unwrap_or(0.0);
                        let z_val = neuron
                            .last_z
                            .first()
                            .and_then(|r| r.first())
                            .copied()
                            .unwrap_or(0.0);
                        let a_val = neuron
                            .last_output
                            .as_ref()
                            .and_then(|m| m.first())
                            .and_then(|r| r.first())
                            .copied()
                            .unwrap_or(0.0);

                        // Note: adjust `as fn(&Matrix) -> Matrix` if your activation_fn has a different signature
                        let is_softmax = std::ptr::fn_addr_eq(
                            neuron.activation_fn,
                            softmax as fn(&Matrix) -> Matrix,
                        );
                        let is_relu = std::ptr::fn_addr_eq(
                            neuron.activation_fn,
                            relu as fn(&Matrix) -> Matrix,
                        );
                        let is_sigmoid = std::ptr::fn_addr_eq(
                            neuron.activation_fn,
                            sigmoid as fn(&Matrix) -> Matrix,
                        );

                        let deriv = if is_softmax && layer_index == num_layers - 1 {
                            1.0
                        } else if is_relu {
                            if z_val > 0.0 { 1.0 } else { 0.0 }
                        } else if is_sigmoid {
                            a_val * (1.0 - a_val)
                        } else {
                            1.0
                        };

                        err_val * deriv
                    })
                    .collect();

                // Propagate deltas to previous layer BEFORE mutating weights
                let next_error: Option<Matrix> = if layer_index > 0 {
                    Some(
                        (0..prev_activation.len())
                            .map(|prev_neuron_idx| {
                                let sum_for_prev: f64 = layer
                                    .neurons
                                    .iter()
                                    .enumerate()
                                    .map(|(neuron_idx, neuron)| {
                                        let w = neuron
                                            .weights
                                            .first()
                                            .and_then(|row| row.get(prev_neuron_idx))
                                            .copied()
                                            .unwrap_or(0.0);
                                        w * deltas[neuron_idx]
                                    })
                                    .sum();
                                vec![sum_for_prev]
                            })
                            .collect(),
                    )
                } else {
                    None
                };

                // Update weights and biases using deltas
                for (neuron_index, neuron) in layer.neurons.iter_mut().enumerate() {
                    let delta = deltas[neuron_index];

                    if let Some(weight_row) = neuron.weights.first_mut() {
                        for (weight_index, weight) in weight_row.iter_mut().enumerate() {
                            let input_val = prev_activation
                                .get(weight_index)
                                .and_then(|r| r.first())
                                .copied()
                                .unwrap_or(0.0);
                            *weight -= learning_rate * delta * input_val;
                        }
                    }

                    neuron.bias -= learning_rate * delta;
                }

                if let Some(next_err) = next_error {
                    error = next_err;
                }
            }


        }
    
        let log_every = log_every.unwrap_or(1);
        
        if log_every > 0 && epoch % log_every == 0 {
            println!(
                "Epoch {}/{}, Loss: {}",
                epoch + 1,
                epochs,
                total_loss / training_data.len() as f64
            );
        }
    }

    let rows = last_output.len();
    let cols = last_output.first().map_or(0, |row| row.len());
    let output_weights = layers.last().unwrap().get_weights();

    return Ok(TrainResult {
        weights: output_weights,
        value: last_output,
        shape: MatrixShape { rows, cols },
        params: count_parameters(layers),
        exported_weights: export_model_weights(layers),
    });
}

pub fn test(layers: &mut [Layer], test_set: &[TrainingSample], threshold: f64) -> TestResult {
    if test_set.is_empty() {
        return TestResult {
            accuracy: 0.0,
            correct: 0,
            total: 0,
            loss: 0.0,
        };
    }

    let mut correct = 0;
    let mut total_loss = 0.0;

    for sample in test_set {
        let output = forward_pass(layers, &sample.input);
        let score = output[0][0];
        let predicted = if score >= threshold { 1.0 } else { 0.0 };
        let expected = sample.target[0][0];

        if (predicted - expected).abs() < f64::EPSILON {
            correct += 1;
        }

        let diff = score - expected;
        total_loss += diff * diff;
    }

    let total = test_set.len();

    return TestResult {
        accuracy: correct as f64 / total as f64,
        correct,
        total,
        loss: total_loss / total as f64,
    };
}

pub fn split(samples: &[TrainingSample], ratio: f64) -> SplitDataset {
    if samples.is_empty() {
        return SplitDataset {
            train_set: Vec::new(),
            test_set: Vec::new(),
        };
    }

    if samples.len() == 1 {
        return SplitDataset {
            train_set: samples.to_vec(),
            test_set: Vec::new(),
        };
    }

    let clamped_ratio = ratio.clamp(0.1, 0.9);
    let mut shuffled = shuffle_array(samples);
    let raw_split = (shuffled.len() as f64 * clamped_ratio).floor() as usize;
    let split_index = raw_split.clamp(1, samples.len() - 1);

    let test_set = shuffled.split_off(split_index);

    return SplitDataset {
        train_set: shuffled,
        test_set,
    };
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

    return generated.trim_start().to_string();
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

    return samples;
}
