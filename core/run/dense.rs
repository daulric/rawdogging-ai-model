use crate::core::activation::{classify_activation, softmax, ActivationKind};
use crate::core::layers::dense_layer::Layer;
use crate::core::matrix::Matrix;
use crate::core::gpu::GpuLayer0Trainer;
use crate::core::run::types::{FlatSample, MatrixShape, TestResult, TrainResult, TrainingSample};
use crate::core::run::utils::{count_parameters, export_model_weights, shuffle_array};
use crate::core::optimizer::{sdg::Sdg, Optimizer};

pub fn forward_pass(layers: &mut [Layer], input: &Matrix) -> Matrix {
    let mut current = input.clone();

    for layer in layers {
        current = layer.activate(&current);
    }

    current
}

/// Fast forward pass for a flat 1D input vector
pub fn forward_pass_flat(layers: &mut [Layer], input: &[f64]) -> Matrix {
    if layers.is_empty() {
        return Vec::new();
    }

    let l0_kind = layers[0].activation_kind;

    let mut current: Matrix = if l0_kind == ActivationKind::Softmax {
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
        return probs;
    } else {
        layers[0]
            .neurons
            .iter_mut()
            .map(|neuron| {
                let mut z = neuron.bias;
                for (&w, &x) in neuron.weights[0].iter().zip(input.iter()) {
                    z += w * x;
                }
                let a = match l0_kind {
                    ActivationKind::Relu => {
                        if z > 0.0 {
                            z
                        } else {
                            0.0
                        }
                    }
                    ActivationKind::Sigmoid => 1.0 / (1.0 + (-z).exp()),
                    ActivationKind::Softmax | ActivationKind::Linear => {
                        (neuron.activation_fn)(&vec![vec![z]])[0][0]
                    }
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

    current
}

fn train_sample(layers: &mut [Layer], sample: &TrainingSample, learning_rate: f64, use_softmax_ce: bool, mut optimizer: Option<&mut dyn Optimizer>) -> Result<(f64, Matrix), String> {
    let TrainingSample { input, target } = sample;
    let num_layers = layers.len();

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

    let mut flat_params = Vec::new();
    let mut flat_grads = Vec::new();

    for layer_index in (0..num_layers).rev() {
        let layer = &mut layers[layer_index];
        let layer_kind = layer.activation_kind;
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

                let deriv = if layer_kind == ActivationKind::Softmax && layer_index == num_layers - 1 {
                    1.0
                } else {
                    match classify_activation(neuron.activation_fn) {
                        ActivationKind::Relu => {
                            if z_val > 0.0 {
                                1.0
                            } else {
                                0.0
                            }
                        }
                        ActivationKind::Sigmoid => a_val * (1.0 - a_val),
                        ActivationKind::Softmax | ActivationKind::Linear => 1.0,
                    }
                };

                err_val * deriv
            })
            .collect();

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

        for (neuron_index, neuron) in layer.neurons.iter_mut().enumerate() {
            let delta = deltas[neuron_index];
            if let Some(weight_row) = neuron.weights.first_mut() {
                for (weight, row) in weight_row.iter_mut().zip(prev_activation.iter()) {
                    let input_val = row.first().copied().unwrap_or(0.0);
                    if optimizer.is_some() {
                        flat_params.push(*weight);
                        flat_grads.push(delta * input_val);
                    } else {
                        *weight -= learning_rate * delta * input_val;
                    }
                }
            }
            if optimizer.is_some() {
                flat_params.push(neuron.bias);
                flat_grads.push(delta);
            } else {
                neuron.bias -= learning_rate * delta;
            }
        }

        if let Some(next_err) = next_error {
            error = next_err;
        }
    }

    if let Some(opt) = optimizer.as_deref_mut() {
        opt.step(&mut flat_params, &flat_grads).map_err(str::to_string)?;
        let mut values = flat_params.into_iter();
        // Gradient collection walks layers in reverse; write updated values back in that order.
        for layer in layers.iter_mut().rev() {
            for neuron in &mut layer.neurons {
                for weight in &mut neuron.weights[0] {
                    *weight = values.next().expect("optimizer parameter count changed");
                }
                neuron.bias = values.next().expect("optimizer parameter count changed");
            }
        }
    }

    let final_output = layer_outputs.pop().unwrap_or_else(|| vec![vec![0.0]]);
    Ok((sample_loss, final_output))
}

pub fn train(layers: &mut [Layer], training_data: &[TrainingSample], epochs: usize, learning_rate: f64, batch_size: Option<usize>, log_every: Option<usize>, use_gpu: Option<bool>, optimizer: Option<Box<dyn Optimizer>>) -> Result<TrainResult, String> {

    if !learning_rate.is_finite() || learning_rate > 1.0 {
        return Err(
            "Learning Rate cant be these value; recommend to keep between 0.01 to 1".to_string(),
        );
    }

    if layers.is_empty() {
        return Err("Layers cant be empty".to_string());
    }

    if matches!(batch_size, Some(0)) {
        return Err("Batch size must be greater than zero when provided".to_string());
    }

    let use_gpu = use_gpu.unwrap_or(false);

    if use_gpu && optimizer.is_some() {
        return Err("The dense GPU trainer currently supports SGD only; pass no optimizer or use use_gpu=false".to_string());
    }

    let effective_batch_size = batch_size.unwrap_or(1);

    let gpu_trainer = if use_gpu {
        print!("using gpu");

        Some(
            GpuLayer0Trainer::try_new(&layers[0], effective_batch_size)
            .ok_or_else(|| "Could not initialize the dense GPU trainer".to_string())?
        )
    } else {
        None
    };

    let mut optimizer = optimizer.unwrap_or_else(|| Box::new(Sdg::new(learning_rate)));
    let use_softmax_ce = layers.last().unwrap().activation_kind == ActivationKind::Softmax;
    let mut last_output: Matrix = vec![vec![0.0]];

    for epoch in 0..epochs {
        let mut total_loss = 0.0;
        let epoch_samples = shuffle_array(training_data);

        for batch in epoch_samples.chunks(effective_batch_size) {
            if let Some(gpu) = &gpu_trainer {
                let flat_batch: Vec<FlatSample> = batch.iter().map(|sample| FlatSample {
                    input: sample.input.iter().map(|row| row.first().copied().unwrap_or(0.0)).collect(),
                    target: sample.target.iter().map(|row| row.first().copied().unwrap_or(0.0)).collect(),
                }).collect();
                let stats = gpu.train_minibatch(layers, &flat_batch, learning_rate)?;
                total_loss += stats.total_loss;
                last_output = stats.last_output;
            } else {
                for sample in batch {
                    let (sample_loss, output) = train_sample(
                        layers,
                        sample,
                        learning_rate,
                        use_softmax_ce,
                        Some(&mut *optimizer),
                    )?;
                    total_loss += sample_loss;
                    last_output = output;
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

    if let Some(gpu) = &gpu_trainer {
        gpu.sync_weights_to_layer(&mut layers[0]);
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
    })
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
    }
}
