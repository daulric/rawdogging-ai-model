#![allow(dead_code)]
use std::ptr;
use std::thread;
use rand::Rng;
use crate::core::matrix::Matrix;
use crate::core::layer::{ Layer};
use crate::core::activation::{ relu, sigmoid, softmax };
use crate::core::layers::conv2d_layer::{ Conv2DLayer, Tensor3D };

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

#[derive(Clone, Debug)]
pub struct FlatSample {
    pub input: Vec<f64>,
    pub target: Vec<f64>,
}

pub struct TrainOptions {
    pub epochs: usize,
    pub learning_rate: f64,
    pub log_every: Option<usize>,
}

pub struct BatchTrainStats {
    pub total_loss: f64,
    pub sample_count: usize,
    pub last_output: Matrix,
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

#[derive(Clone, Debug)]
pub struct ImageSample {
    pub input: Tensor3D,
    pub target: Matrix,
}

#[derive(Debug, serde::Serialize)]
pub struct SerializedConvLayer {
    pub layer_index: usize,
    pub in_channels: usize,
    pub kernel_size: usize,
    pub stride: usize,
    pub padding: usize,
    pub filters: Vec<LiteNeuron>,
}

#[derive(Debug, serde::Serialize)]
pub struct SerializedCnnModel {
    pub conv_layers: Vec<SerializedConvLayer>,
    pub dense_layers: Vec<SerializedLayer>,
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

pub fn forward_pass(layers: &mut [Layer], input: &Matrix) -> Matrix {
    let mut current = input.clone();
    
    for layer in layers {
        current = layer.activate(&current);
    }

    return current;
}

/// Fast forward pass for a flat 1D input vector
pub fn forward_pass_flat(layers: &mut [Layer], input: &[f64]) -> Matrix {
    if layers.is_empty() {
        return Vec::new();
    }

    let is_softmax = ptr::fn_addr_eq(
        layers[0].activation_fn,
        softmax as fn(&Matrix) -> Matrix,
    );
    let is_relu = ptr::fn_addr_eq(
        layers[0].activation_fn,
        relu as fn(&Matrix) -> Matrix,
    );
    let is_sigmoid = ptr::fn_addr_eq(
        layers[0].activation_fn,
        sigmoid as fn(&Matrix) -> Matrix,
    );

    let mut current: Matrix = if is_softmax {
        let logits: Matrix = layers[0]
            .neurons
            .iter_mut()
            .map(|neuron| {
                let mut z = neuron.bias;
                for (&w, &x) in neuron.weights[0].iter().zip(input.iter()) {
                    z += w * x;
                }
                neuron.last_z = vec![vec![z]];
                vec![z]
            })
            .collect();
        let probs = softmax(&logits);
        for (neuron, prob) in layers[0].neurons.iter_mut().zip(&probs) {
            neuron.last_output = Some(vec![prob.clone()]);
        }
        return probs
    } else {
        layers[0]
            .neurons
            .iter_mut()
            .map(|neuron| {
                let mut z = neuron.bias;
                for (&w, &x) in neuron.weights[0].iter().zip(input.iter()) {
                    z += w * x;
                }
                let a = if is_relu {
                    if z > 0.0 { z } else { 0.0 }
                } else if is_sigmoid {
                    1.0 / (1.0 + (-z).exp())
                } else {
                    (neuron.activation_fn)(&vec![vec![z]])[0][0]
                };
                neuron.last_z = vec![vec![z]];
                neuron.last_output = Some(vec![vec![a]]);
                vec![a]
            })
            .collect()
    };

    for layer in &mut layers[1..] {
        current = layer.activate(&current);
    }

    return current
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

fn train_sample(layers: &mut [Layer], sample: &TrainingSample, learning_rate: f64, use_softmax_ce: bool) -> Result<(f64, Matrix), String> {
    let TrainingSample { input, target } = sample;
    let num_layers = layers.len();

    // Forward pass
    let mut layer_outputs: Vec<Matrix> = Vec::with_capacity(num_layers);
    for (layer_idx, layer) in layers.iter_mut().enumerate() {
        let prev_output = if layer_idx == 0 {
            input
        } else {
            &layer_outputs[layer_idx - 1]
        };
        layer_outputs.push(layer.activate(prev_output));
    }

    let output = layer_outputs.last().expect("There are no activations");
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
        output
            .iter()
            .enumerate()
            .map(|(i, row)| {
                row.iter()
                    .enumerate()
                    .map(|(j, &val)| (val - target[i][j]).powi(2))
                    .sum::<f64>()
            })
            .sum::<f64>()
            / output.len() as f64
    };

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

    for layer_index in (0..num_layers).rev() {
        let layer = &mut layers[layer_index];
        let prev_activation = if layer_index == 0 {
            input
        } else {
            &layer_outputs[layer_index - 1]
        };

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
            if delta == 0.0 {
                continue;
            }

            let scaled_delta = learning_rate * delta;
            if let Some(weight_row) = neuron.weights.first_mut() {
                for (weight, row) in weight_row.iter_mut().zip(prev_activation.iter()) {
                    let input_val = row.first().copied().unwrap_or(0.0);
                    *weight -= scaled_delta * input_val;
                }
            }

            neuron.bias -= scaled_delta;
        }

        if let Some(next_err) = next_error {
            error = next_err;
        }
    }

    let final_output = layer_outputs.pop().unwrap_or_else(|| vec![vec![0.0]]);
    Ok((sample_loss, final_output))
}

/// Trains `layers` on a single streamed batch of samples without cloning the batch.
pub fn train_batch(layers: &mut [Layer], batch: &[TrainingSample], learning_rate: f64) -> Result<BatchTrainStats, String> {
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

    let mut total_loss = 0.0;
    let mut last_output: Matrix = vec![vec![0.0]];

    for sample in batch {
        let (sample_loss, output) = train_sample(layers, sample, learning_rate, use_softmax_ce)?;
        total_loss += sample_loss;
        last_output = output;
    }

    Ok(BatchTrainStats {
        total_loss,
        sample_count: batch.len(),
        last_output,
    })
}

/// Trains `layers` on a mini-batch of flat `Vec<f64>` samples, parallelizing Layer 0 across CPU cores.
pub fn train_minibatch_flat(
    layers: &mut [Layer],
    batch: &[FlatSample],
    learning_rate: f64,
) -> Result<BatchTrainStats, String> {
    if !learning_rate.is_finite() || learning_rate > 1.0 {
        return Err("Learning Rate cant be these value; recommend to keep between 0.01 to 1".to_string());
    }

    if layers.is_empty() {
        return Err("Layers cant be empty".to_string());
    }

    if batch.is_empty() {
        return Ok(BatchTrainStats {
            total_loss: 0.0,
            sample_count: 0,
            last_output: vec![vec![0.0]],
        });
    }

    let num_layers = layers.len();
    let batch_len = batch.len();
    let scaled_lr = learning_rate / batch_len as f64;
    let use_softmax_ce = ptr::fn_addr_eq(
        layers.last().unwrap().activation_fn,
        softmax as fn(&Matrix) -> Matrix,
    );

    // 1. Parallel Layer 0 forward pass across neurons
    let n0 = layers[0].neurons.len();
    let l0_act_fn = layers[0].activation_fn;
    let l0_is_softmax = ptr::fn_addr_eq(l0_act_fn, softmax as fn(&Matrix) -> Matrix);
    let l0_is_relu = ptr::fn_addr_eq(l0_act_fn, relu as fn(&Matrix) -> Matrix);
    let l0_is_sigmoid = ptr::fn_addr_eq(l0_act_fn, sigmoid as fn(&Matrix) -> Matrix);

    let workers = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(n0)
        .max(1);
    let chunk_size = n0.div_ceil(workers);

    // z_and_a[neuron_idx][sample_idx] = (z, a)
    let mut l0_za: Vec<Vec<(f64, f64)>> = Vec::with_capacity(n0);
    thread::scope(|s| {
        let handles: Vec<_> = layers[0]
            .neurons
            .chunks(chunk_size)
            .map(|neuron_chunk| {
                s.spawn(move || {
                    neuron_chunk
                        .iter()
                        .map(|neuron| {
                            let w_row = &neuron.weights[0];
                            let bias = neuron.bias;
                            batch
                                .iter()
                                .map(|sample| {
                                    let mut z = bias;
                                    for (&w, &x) in w_row.iter().zip(sample.input.iter()) {
                                        z += w * x;
                                    }
                                    let a = if l0_is_relu {
                                        if z > 0.0 { z } else { 0.0 }
                                    } else if l0_is_sigmoid {
                                        1.0 / (1.0 + (-z).exp())
                                    } else if l0_is_softmax {
                                        z
                                    } else {
                                        (l0_act_fn)(&vec![vec![z]])[0][0]
                                    };
                                    (z, a)
                                })
                                .collect::<Vec<(f64, f64)>>()
                        })
                        .collect::<Vec<_>>()
                })
            })
            .collect();

        for handle in handles {
            if let Ok(part) = handle.join() {
                l0_za.extend(part);
            }
        }
    });

    // If Layer 0 itself is softmax (1-layer network), normalize per sample
    if l0_is_softmax {
        for s_idx in 0..batch_len {
            let logits: Matrix = (0..n0).map(|n| vec![l0_za[n][s_idx].0]).collect();
            let probs = softmax(&logits);
            for n in 0..n0 {
                l0_za[n][s_idx].1 = probs[n][0];
            }
        }
    }

    // 2. Layers 1.. forward + backward pass per sample
    let mut total_loss = 0.0;
    let mut last_output: Matrix = vec![vec![0.0]];
    let mut l0_deltas: Vec<Vec<f64>> = vec![vec![0.0; n0]; batch_len];

    for (s_idx, sample) in batch.iter().enumerate() {
        let l0_out: Matrix = (0..n0).map(|n| vec![l0_za[n][s_idx].1]).collect();

        let mut upper_outputs: Vec<Matrix> = Vec::with_capacity(num_layers - 1);
        for layer_idx in 1..num_layers {
            let prev = if layer_idx == 1 {
                &l0_out
            } else {
                &upper_outputs[layer_idx - 2]
            };
            upper_outputs.push(layers[layer_idx].activate(prev));
        }

        let output = if num_layers == 1 {
            &l0_out
        } else {
            upper_outputs.last().expect("There are no activations")
        };
        last_output = output.clone();

        if output.len() != sample.target.len() {
            return Err(format!(
                "Output length {} does not match target length {}.",
                output.len(),
                sample.target.len()
            ));
        }

        let sample_loss = if use_softmax_ce {
            -output
                .iter()
                .zip(sample.target.iter())
                .map(|(row, &t)| t * row[0].max(1e-12).ln())
                .sum::<f64>()
        } else {
            output
                .iter()
                .zip(sample.target.iter())
                .map(|(row, &t)| (row[0] - t).powi(2))
                .sum::<f64>()
                / output.len() as f64
        };
        total_loss += sample_loss;

        let mut error: Matrix = output
            .iter()
            .zip(sample.target.iter())
            .map(|(row, &t)| vec![row[0] - t])
            .collect();

        for layer_index in (1..num_layers).rev() {
            let layer = &mut layers[layer_index];
            let prev_activation = if layer_index == 1 {
                &l0_out
            } else {
                &upper_outputs[layer_index - 2]
            };

            let deltas: Vec<f64> = layer
                .neurons
                .iter()
                .enumerate()
                .map(|(neuron_idx, neuron)| {
                    let err_val = error.get(neuron_idx).and_then(|r| r.first()).copied().unwrap_or(0.0);
                    let z_val = neuron.last_z.first().and_then(|r| r.first()).copied().unwrap_or(0.0);
                    let a_val = neuron
                        .last_output
                        .as_ref()
                        .and_then(|m| m.first())
                        .and_then(|r| r.first())
                        .copied()
                        .unwrap_or(0.0);

                    let is_softmax = ptr::fn_addr_eq(neuron.activation_fn, softmax as fn(&Matrix) -> Matrix);
                    let is_relu = ptr::fn_addr_eq(neuron.activation_fn, relu as fn(&Matrix) -> Matrix);
                    let is_sigmoid = ptr::fn_addr_eq(neuron.activation_fn, sigmoid as fn(&Matrix) -> Matrix);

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

            let next_error: Matrix = (0..prev_activation.len())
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
                .collect();

            for (neuron_index, neuron) in layer.neurons.iter_mut().enumerate() {
                let delta = deltas[neuron_index];
                if delta == 0.0 {
                    continue;
                }
                let sd = scaled_lr * delta;
                if let Some(weight_row) = neuron.weights.first_mut() {
                    for (weight, row) in weight_row.iter_mut().zip(prev_activation.iter()) {
                        *weight -= sd * row.first().copied().unwrap_or(0.0);
                    }
                }
                neuron.bias -= sd;
            }

            error = next_error;
        }

        // Compute Layer 0 deltas for this sample
        for n in 0..n0 {
            let err_val = error.get(n).and_then(|r| r.first()).copied().unwrap_or(0.0);
            let (z_val, a_val) = l0_za[n][s_idx];
            let deriv = if l0_is_softmax && num_layers == 1 {
                1.0
            } else if l0_is_relu {
                if z_val > 0.0 { 1.0 } else { 0.0 }
            } else if l0_is_sigmoid {
                a_val * (1.0 - a_val)
            } else {
                1.0
            };
            l0_deltas[s_idx][n] = err_val * deriv;
        }
    }

    // 3. Parallel Layer 0 weight & bias update once per mini-batch
    let l0_deltas_ref = &l0_deltas;
    thread::scope(|s| {
        for (chunk_idx, neuron_chunk) in layers[0].neurons.chunks_mut(chunk_size).enumerate() {
            let base_n = chunk_idx * chunk_size;
            s.spawn(move || {
                for (local_n, neuron) in neuron_chunk.iter_mut().enumerate() {
                    let n = base_n + local_n;
                    let mut active: Vec<(usize, f64)> = Vec::with_capacity(batch_len);
                    let mut bias_grad = 0.0;

                    for (s_idx, deltas_row) in l0_deltas_ref.iter().enumerate() {
                        let d = deltas_row[n];
                        if d != 0.0 {
                            let sd = scaled_lr * d;
                            active.push((s_idx, sd));
                            bias_grad += sd;
                        }
                    }

                    if active.is_empty() {
                        continue;
                    }

                    neuron.bias -= bias_grad;
                    if let Some(w_row) = neuron.weights.first_mut() {
                        for (i, w) in w_row.iter_mut().enumerate() {
                            let mut grad = 0.0;
                            for &(s_idx, sd) in &active {
                                grad += sd * batch[s_idx].input[i];
                            }
                            *w -= grad;
                        }
                    }
                }
            });
        }
    });

    Ok(BatchTrainStats {
        total_loss,
        sample_count: batch_len,
        last_output,
    })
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
            let (sample_loss, output) = train_sample(layers, sample, learning_rate, use_softmax_ce)?;
            total_loss += sample_loss;
            last_output = output;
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

pub fn forward_cnn(conv_layers: &mut [Conv2DLayer], dense_layers: &mut [Layer], image: &Tensor3D) -> Result<Matrix, &'static str> {
    let mut current_tensor = image.clone();

    for conv in conv_layers.iter_mut() {
        current_tensor = conv.activate(&current_tensor)?;
    }

    let mut current_vec = Conv2DLayer::flatten(&current_tensor);

    for dense in dense_layers.iter_mut() {
        current_vec = dense.activate(&current_vec);
    }

    return Ok(current_vec);
}

pub fn export_cnn_weights(conv_layers: &mut [Conv2DLayer], dense_layers: &mut [Layer]) -> SerializedCnnModel {
    let serialized_conv = conv_layers.iter()
        .enumerate()
        .map(|(layer_index, conv)| SerializedConvLayer {
            layer_index,
            in_channels: conv.in_channels,
            kernel_size: conv.kernel_size,
            stride: conv.stride,
            padding: conv.padding,
            filters: conv.filters.iter()
                .map(|filter| LiteNeuron {
                    weights: filter.weights.iter().flatten().copied().collect(),
                    bias: filter.bias,
                })
                .collect(),
        })
        .collect();
    
    return SerializedCnnModel { 
        conv_layers: serialized_conv, 
        dense_layers: export_model_weights(dense_layers),
    }
}

pub fn count_cnn_parameters(conv_layers: &mut [Conv2DLayer], dense_layers: &mut [Layer]) -> Parameters {
    let mut total_weights = 0;
    let mut total_biases = 0;
    let mut per_layer: Vec<LayerParams> = Vec::new();

    for (index, conv) in conv_layers.iter().enumerate() {
        let neurons = conv.filters.len();
        let inputs = conv
            .filters
            .first()
            .and_then(|f| f.weights.first())
            .map_or(0, |row| row.len());
        let weights = neurons * inputs;
        let biases = neurons;

        total_weights += weights;
        total_biases += biases;

        per_layer.push(LayerParams {
            layer: index + 1,
            inputs,
            neurons,
            params: weights + biases,
        });
    }

    let offset = conv_layers.len();
    let dense_params = count_parameters(dense_layers);
    total_weights += dense_params.total_weights;
    total_biases += dense_params.total_biases;

    for mut lp in dense_params.per_layer {
        lp.layer += offset;
        per_layer.push(lp);
    }

    return Parameters { 
        total_params: total_weights + total_biases, 
        total_weights, 
        total_biases, 
        per_layer 
    }
}

pub fn train_cnn_sample(conv_layers: &mut [Conv2DLayer], dense_layers: &mut [Layer], sample: &ImageSample, learning_rate: f64, use_softmax_ce: bool) -> Result<(f64, Matrix), String> {
    if dense_layers.is_empty() {
        return Err("Dense classifier layers cant be empty".to_string());
    }

    let mut current_tensor = sample.input.clone();

    for conv in conv_layers.iter_mut() {
        current_tensor = conv
            .activate(&current_tensor)
            .map_err(|e| e.to_string())?;
    }

    let out_c = current_tensor.len();
    let out_h = current_tensor[0].len();
    let out_w = current_tensor[0][0].len();

    let flat_input = Conv2DLayer::flatten(&current_tensor);
    let num_dense = dense_layers.len();
    let mut dense_outputs: Vec<Matrix> = Vec::with_capacity(num_dense);

    for (layer_idx, layer) in dense_layers.iter_mut().enumerate() {
        let prev_output = if layer_idx == 0 {
            &flat_input
        } else {
            &dense_outputs[layer_idx - 1]
        };

        dense_outputs.push(layer.activate(prev_output));
    }

    let output = dense_outputs.last().expect("There are no activations");
    let out_cols = output.first().map_or(0, |row| row.len());
    let target_cols = sample.target.first().map_or(0, |row| row.len());

    if output.len() != sample.target.len() || out_cols != target_cols {
        return Err(format!(
            "Output shape [{}, {}] does not match target shape [{}, {}].",
            output.len(),
            out_cols,
            sample.target.len(),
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
                    .map(|(j, &val)| sample.target[i][j] * val.max(1e-12).ln())
                    .sum::<f64>()
            })
            .sum::<f64>()
    } else {
        output
            .iter()
            .enumerate()
            .map(|(i, row)| {
                row.iter()
                    .enumerate()
                    .map(|(j, &val)| (val - sample.target[i][j]).powi(2))
                    .sum::<f64>()
            })
            .sum::<f64>()
            / output.len() as f64
    };

    let mut error: Matrix = output
        .iter()
        .enumerate()
        .map(|(i, row)| {
            row.iter()
                .enumerate()
                .map(|(j, &val)| val - sample.target[i][j])
                .collect()
        })
        .collect();


    for layer_index in (0..num_dense).rev() {
        let layer = &mut dense_layers[layer_index];
        let prev_activation = if layer_index == 0 {
            &flat_input
        } else {
            &dense_outputs[layer_index - 1]
        };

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

                let is_softmax = ptr::fn_addr_eq(
                    neuron.activation_fn,
                    softmax as fn(&Matrix) -> Matrix,
                );
                let is_relu = ptr::fn_addr_eq(
                    neuron.activation_fn,
                    relu as fn(&Matrix) -> Matrix,
                );
                let is_sigmoid = ptr::fn_addr_eq(
                    neuron.activation_fn,
                    sigmoid as fn(&Matrix) -> Matrix,
                );

                let deriv = if is_softmax && layer_index == num_dense - 1 {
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

        // Always propagate error backward so dense Layer 0 passes gradients to Conv2d
        let next_error: Matrix = (0..prev_activation.len())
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
            .collect();

        // Update dense weights and biases
        for (neuron_index, neuron) in layer.neurons.iter_mut().enumerate() {
            let delta = deltas[neuron_index];
            if delta == 0.0 {
                continue;
            }

            let scaled_delta = learning_rate * delta;
            if let Some(weight_row) = neuron.weights.first_mut() {
                for (weight, row) in weight_row.iter_mut().zip(prev_activation.iter()) {
                    let input_val = row.first().copied().unwrap_or(0.0);
                    *weight -= scaled_delta * input_val;
                }
            }

            neuron.bias -= scaled_delta;
        }

        error = next_error;
    }

    // 5. Unflatten dense Layer 0 error and backpropagate through Conv2d layers
    if !conv_layers.is_empty() {
        let mut grad_tensor = Conv2DLayer::unflatten(&error, out_c, out_h, out_w);
        for conv in conv_layers.iter_mut().rev() {
            grad_tensor = conv
                .backward(&grad_tensor, learning_rate)
                .map_err(|e| e.to_string())?;
        }
    }

    let final_output = dense_outputs.pop().unwrap_or_else(|| vec![vec![0.0]]);
    return Ok((
        sample_loss, 
        final_output
    ))


}

pub fn train_cnn_batch(conv_layers: &mut [Conv2DLayer], dense_layers: &mut [Layer], batch: &[ImageSample], learning_rate: f64) -> Result<BatchTrainStats, String> {
    if !learning_rate.is_finite() || learning_rate <= 0.0 || learning_rate > 1.0 {
        return Err(
            "Learning Rate cant be these value; recommend to keep between 0.01 to 1".to_string(),
        );
    }

    if dense_layers.is_empty() {
        return Err("Dense layers cant be empty".to_string());
    }

    if batch.is_empty() {
        return Ok(BatchTrainStats {
            total_loss: 0.0,
            sample_count: 0,
            last_output: vec![vec![0.0]],
        });
    }

    let use_softmax_ce = {
        let output_layer = dense_layers.last().unwrap();
        ptr::fn_addr_eq(output_layer.activation_fn, softmax as fn(&Matrix) -> Matrix)
    };

    let mut total_loss = 0.0;
    let mut last_output: Matrix = vec![vec![0.0]];

    for sample in batch {
        let (sample_loss, output) = train_cnn_sample(
            conv_layers,
            dense_layers,
            sample,
            learning_rate,
            use_softmax_ce,
        )?;
        total_loss += sample_loss;
        last_output = output;
    }

    return Ok(BatchTrainStats {
        total_loss,
        sample_count: batch.len(),
        last_output,
    })
}