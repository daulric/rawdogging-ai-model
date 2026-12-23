#![allow(dead_code)]

use crate::core::activation::{classify_activation, ActivationKind};
use crate::core::layers::convolutional_layer::{Conv2DLayer, Tensor3D};
use crate::core::layers::dense_layer::Layer;
use crate::core::layers::pooling_layer::{GlobalAvgPool2D, MaxPool2DLayer};
use crate::core::matrix::Matrix;
use crate::core::run::types::{
    BatchTrainStats, ImageSample, LayerParams, LiteNeuron, Parameters, SerializedCnnModel,
    SerializedConvLayer,
};
use crate::core::run::utils::{count_parameters, export_model_weights};

pub fn forward_cnn_pooled(conv_layers: &mut [Conv2DLayer], pool_layers: &mut [Option<MaxPool2DLayer>], gap: Option<&mut GlobalAvgPool2D>, dense_layers: &mut [Layer], image: &Tensor3D) -> Result<Matrix, &'static str> {
    let mut current_tensor = image.clone();

    for (i, conv) in conv_layers.iter_mut().enumerate() {
        current_tensor = conv.activate(&current_tensor)?;
        if let Some(Some(pool)) = pool_layers.get_mut(i) {
            current_tensor = pool.forward(&current_tensor)?;
        }
    }

    let mut current_vec = match gap {
        Some(gap_layer) => gap_layer.forward(&current_tensor)?,
        None => Conv2DLayer::flatten(&current_tensor),
    };

    for dense in dense_layers.iter_mut() {
        current_vec = dense.activate(&current_vec);
    }

    Ok(current_vec)
}

pub fn forward_cnn(conv_layers: &mut [Conv2DLayer], dense_layers: &mut [Layer], image: &Tensor3D) -> Result<Matrix, &'static str> {
    return forward_cnn_pooled(conv_layers, &mut [], None, dense_layers, image)
}

pub fn export_cnn_weights(conv_layers: &mut [Conv2DLayer], dense_layers: &mut [Layer]) -> SerializedCnnModel {
    let serialized_conv = conv_layers
        .iter()
        .enumerate()
        .map(|(layer_index, conv)| SerializedConvLayer {
            layer_index,
            in_channels: conv.in_channels,
            kernel_size: conv.kernel_size,
            stride: conv.stride,
            padding: conv.padding,
            filters: conv
                .filters
                .iter()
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

    Parameters {
        total_params: total_weights + total_biases,
        total_weights,
        total_biases,
        per_layer,
    }
}

fn train_cnn_sample_pooled(conv_layers: &mut [Conv2DLayer], pool_layers: &mut [Option<MaxPool2DLayer>], mut gap: Option<&mut GlobalAvgPool2D>, dense_layers: &mut [Layer], sample: &ImageSample, learning_rate: f64, use_softmax_ce: bool) -> Result<(f64, Matrix), String> {
    if dense_layers.is_empty() {
        return Err("Dense classifier layers cant be empty".to_string());
    }

    let mut current_tensor = sample.input.clone();

    for (i, conv) in conv_layers.iter_mut().enumerate() {
        current_tensor = conv.activate(&current_tensor).map_err(|e| e.to_string())?;
        if let Some(Some(pool)) = pool_layers.get_mut(i) {
            current_tensor = pool.forward(&current_tensor).map_err(|e| e.to_string())?;
        }
    }

    let out_c = current_tensor.len();
    let out_h = current_tensor[0].len();
    let out_w = current_tensor[0][0].len();

    let flat_input = match gap.as_deref_mut() {
        Some(gap_layer) => gap_layer.forward(&current_tensor).map_err(|e| e.to_string())?,
        None => Conv2DLayer::flatten(&current_tensor),
    };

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
        let layer_kind = layer.activation_kind;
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

                let deriv = if layer_kind == ActivationKind::Softmax && layer_index == num_dense - 1 {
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

    if !conv_layers.is_empty() {
        let mut grad_tensor = match gap {
            Some(gap_layer) => gap_layer.backward(&error).map_err(|e| e.to_string())?,
            None => Conv2DLayer::unflatten(&error, out_c, out_h, out_w),
        };

        for i in (0..conv_layers.len()).rev() {
            if let Some(Some(pool)) = pool_layers.get(i) {
                grad_tensor = pool.backward(&grad_tensor).map_err(|e| e.to_string())?;
            }
            grad_tensor = conv_layers[i]
                .backward(&grad_tensor, learning_rate)
                .map_err(|e| e.to_string())?;
        }
    }

    let final_output = dense_outputs.pop().unwrap_or_else(|| vec![vec![0.0]]);
    Ok((sample_loss, final_output))
}

/// Trains a batch of CNN samples with optional per-conv `MaxPool2DLayer`s and optional `GlobalAvgPool2D`.
pub fn train(conv_layers: &mut [Conv2DLayer], pool_layers: &mut [Option<MaxPool2DLayer>], mut gap: Option<&mut GlobalAvgPool2D>, dense_layers: &mut [Layer], batch: &[ImageSample], learning_rate: f64, use_gpu: Option<bool>) -> Result<BatchTrainStats, String> {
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

    if use_gpu.unwrap_or(false) {
        print!("using gpu on cnn");

        let input = &batch[0].input;
        let (in_c, in_h, in_w) = (input.len(), input[0].len(), input[0][0].len());
        let gpu = crate::core::gpu::GpuCnnTrainer::try_new_pooled_full_gpu(
            conv_layers,
            pool_layers,
            gap.is_some(),
            dense_layers,
            in_c,
            in_h,
            in_w,
            batch.len(),
        ).ok_or_else(|| "Could not initialize the CNN GPU trainer".to_string())?;
        let stats = gpu.train_minibatch_full_gpu(batch, learning_rate)?;
        
        gpu.sync_weights_to_conv_layers(conv_layers);
        gpu.sync_weights_to_dense_layers(dense_layers);

        return Ok(stats);
    }

    let use_softmax_ce = dense_layers.last().unwrap().activation_kind == ActivationKind::Softmax;
    let per_sample_learning_rate = learning_rate / batch.len() as f64;

    let mut total_loss = 0.0;
    let mut last_output: Matrix = vec![vec![0.0]];

    for sample in batch {
        let (sample_loss, output) = train_cnn_sample_pooled(
            conv_layers,
            pool_layers,
            gap.as_deref_mut(),
            dense_layers,
            sample,
            per_sample_learning_rate,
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
