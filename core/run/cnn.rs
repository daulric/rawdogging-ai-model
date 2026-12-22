#![allow(dead_code)]

use std::ptr;

use crate::core::activation::{relu, sigmoid, softmax};
use crate::core::layers::dense_layer::Layer;
use crate::core::layers::convolutional_layer::{Conv2DLayer, Tensor3D};
use crate::core::layers::pooling_layer::{GlobalAvgPool2D, MaxPool2DLayer};
use crate::core::gpu::GpuCnnTrainer;
use crate::core::matrix::Matrix;
use crate::core::run::types::{
    BatchTrainStats, ImageSample, LayerParams, LiteNeuron, Parameters, SerializedCnnModel,
    SerializedConvLayer,
};
use crate::core::run::utils::{count_parameters, export_model_weights};

/// Runs a forward pass through `conv_layers`, optional per-layer `pool_layers`,
/// optional `GlobalAvgPool2D` (falling back to flatten), and `dense_layers`.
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

    return Ok(current_vec)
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

    return Parameters {
        total_params: total_weights + total_biases,
        total_weights,
        total_biases,
        per_layer,
    }
}

/// Trains a single CNN sample with optional per-conv `MaxPool2DLayer`s and optional `GlobalAvgPool2D`.
pub fn train_cnn_sample_pooled(conv_layers: &mut [Conv2DLayer], pool_layers: &mut [Option<MaxPool2DLayer>], mut gap: Option<&mut GlobalAvgPool2D>, dense_layers: &mut [Layer], sample: &ImageSample, learning_rate: f64, use_softmax_ce: bool) -> Result<(f64, Matrix), String> {
    if dense_layers.is_empty() {
        return Err("Dense classifier layers cant be empty".to_string());
    }

    let mut current_tensor = sample.input.clone();

    for (i, conv) in conv_layers.iter_mut().enumerate() {
        current_tensor = conv
            .activate(&current_tensor)
            .map_err(|e| e.to_string())?;
        if let Some(Some(pool)) = pool_layers.get_mut(i) {
            current_tensor = pool
                .forward(&current_tensor)
                .map_err(|e| e.to_string())?;
        }
    }

    let out_c = current_tensor.len();
    let out_h = current_tensor[0].len();
    let out_w = current_tensor[0][0].len();

    let flat_input = match gap.as_deref_mut() {
        Some(gap_layer) => gap_layer
            .forward(&current_tensor)
            .map_err(|e| e.to_string())?,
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

        // Always propagate error backward so dense Layer 0 passes gradients to Conv2d / pooling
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

    // 5. Unflatten or backprop through GAP, then reverse through (MaxPool -> Conv2D)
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
    return Ok((sample_loss, final_output))
}

pub fn train_cnn_sample(conv_layers: &mut [Conv2DLayer], dense_layers: &mut [Layer], sample: &ImageSample, learning_rate: f64, use_softmax_ce: bool) -> Result<(f64, Matrix), String> {
    return train_cnn_sample_pooled(
        conv_layers,
        &mut [],
        None,
        dense_layers,
        sample,
        learning_rate,
        use_softmax_ce,
    )
}

/// Trains a batch of CNN samples with optional per-conv `MaxPool2DLayer`s and optional `GlobalAvgPool2D`.
pub fn train_cnn_batch_pooled(conv_layers: &mut [Conv2DLayer], pool_layers: &mut [Option<MaxPool2DLayer>], mut gap: Option<&mut GlobalAvgPool2D>, dense_layers: &mut [Layer], batch: &[ImageSample], learning_rate: f64) -> Result<BatchTrainStats, String> {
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
        let (sample_loss, output) = train_cnn_sample_pooled(
            conv_layers,
            pool_layers,
            gap.as_deref_mut(),
            dense_layers,
            sample,
            learning_rate,
            use_softmax_ce,
        )?;
        total_loss += sample_loss;
        last_output = output;
    }

    Ok(BatchTrainStats {
        total_loss,
        sample_count: batch.len(),
        last_output,
    })
}

pub fn train_cnn_batch(conv_layers: &mut [Conv2DLayer], dense_layers: &mut [Layer], batch: &[ImageSample], learning_rate: f64) -> Result<BatchTrainStats, String> {
    return train_cnn_batch_pooled(
        conv_layers,
        &mut [],
        None,
        dense_layers,
        batch,
        learning_rate,
    )
}

pub fn train_cnn_batch_gpu(gpu: &GpuCnnTrainer, dense_layers: &mut [Layer], batch: &[ImageSample], learning_rate: f64) -> Result<BatchTrainStats, String> {
    return gpu.train_minibatch(dense_layers, batch, learning_rate)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn forward_and_train_cnn_pooled_with_max_pool_and_gap() {
        let mut conv_layers = vec![Conv2DLayer::new(4, 1, 3, 1, 1, Some(relu)).unwrap()];
        let mut pool_layers = vec![Some(MaxPool2DLayer::new(2, 2).unwrap())];
        let mut gap = GlobalAvgPool2D::new();
        let mut dense_layers = vec![Layer::new(2, 4, Some(softmax)).unwrap()];

        let image = vec![vec![
            vec![0.1, 0.9, 0.2, 0.4],
            vec![0.3, 0.8, 0.1, 0.5],
            vec![0.7, 0.2, 0.6, 0.3],
            vec![0.4, 0.1, 0.9, 0.2],
        ]];
        let sample = ImageSample {
            input: image.clone(),
            target: vec![vec![1.0], vec![0.0]],
        };

        let out = forward_cnn_pooled(
            &mut conv_layers,
            &mut pool_layers,
            Some(&mut gap),
            &mut dense_layers,
            &image,
        )
        .unwrap();
        assert_eq!(out.len(), 2);

        let first = train_cnn_batch_pooled(
            &mut conv_layers,
            &mut pool_layers,
            Some(&mut gap),
            &mut dense_layers,
            &[sample.clone()],
            0.1,
        )
        .unwrap();
        let second = train_cnn_batch_pooled(
            &mut conv_layers,
            &mut pool_layers,
            Some(&mut gap),
            &mut dense_layers,
            &[sample],
            0.1,
        )
        .unwrap();

        assert!(first.total_loss.is_finite());
        assert!(second.total_loss.is_finite());
        assert_eq!(second.sample_count, 1);
    }

    #[test]
    fn forward_and_train_cnn_pooled_without_gap() {
        let mut conv_layers = vec![Conv2DLayer::new(2, 1, 3, 1, 1, Some(relu)).unwrap()];
        let mut pool_layers = vec![Some(MaxPool2DLayer::new(2, 2).unwrap())];
        // Input 4x4 -> Conv(p=1,s=1) 4x4 -> MaxPool(2,2) 2x2 -> 2*2*2 = 8 features
        let mut dense_layers = vec![Layer::new(2, 8, Some(softmax)).unwrap()];

        let image = vec![vec![vec![0.5; 4]; 4]];
        let sample = ImageSample {
            input: image.clone(),
            target: vec![vec![0.0], vec![1.0]],
        };

        let out = forward_cnn_pooled(
            &mut conv_layers,
            &mut pool_layers,
            None,
            &mut dense_layers,
            &image,
        )
        .unwrap();
        assert_eq!(out.len(), 2);

        let stats = train_cnn_batch_pooled(
            &mut conv_layers,
            &mut pool_layers,
            None,
            &mut dense_layers,
            &[sample],
            0.05,
        )
        .unwrap();
        assert!(stats.total_loss.is_finite());
    }
}
