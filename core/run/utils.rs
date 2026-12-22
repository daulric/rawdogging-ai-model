#![allow(dead_code)]

use rand::Rng;

use crate::core::layers::dense_layer::Layer;
use crate::core::matrix::Matrix;
use crate::core::run::types::{
    LayerParams, LiteNeuron, Parameters, SerializedLayer, SplitDataset, TrainingSample,
};

pub(crate) fn shuffle_array<T: Clone>(items: &[T]) -> Vec<T> {
    let mut rng = rand::rng();
    let mut copied_arr = items.to_vec();

    for i in (1..copied_arr.len()).rev() {
        let j = rng.random_range(0..=i);
        copied_arr.swap(i, j);
    }

    copied_arr
}

pub fn export_model_weights(layers: &mut [Layer]) -> Vec<SerializedLayer> {
    layers
        .iter()
        .enumerate()
        .map(|(layer_index, layer)| SerializedLayer {
            layer_index,
            neurons: layer
                .neurons
                .iter()
                .map(|neuron| LiteNeuron {
                    weights: neuron.weights.iter().flatten().copied().collect(),
                    bias: neuron.bias,
                })
                .collect(),
        })
        .collect()
}

pub(crate) fn count_parameters(layers: &[Layer]) -> Parameters {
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

    Parameters {
        total_params: total_weights + total_biases,
        total_weights,
        total_biases,
        per_layer,
    }
}

pub(crate) fn argmax_index(output: &Matrix) -> usize {
    let mut best_idx = 0;
    let mut best_val = f64::NEG_INFINITY;

    for (i, row) in output.iter().enumerate() {
        let val = row.first().copied().unwrap_or(f64::NEG_INFINITY);
        if val > best_val {
            best_val = val;
            best_idx = i;
        }
    }

    best_idx
}

pub(crate) fn sample_with_temperature(output: &Matrix, temperature: f64) -> usize {
    if temperature <= 0.0 || output.is_empty() {
        return argmax_index(output);
    }

    let logits: Vec<f64> = output
        .iter()
        .map(|row| {
            let prob = row.first().copied().unwrap_or(1e-12).max(1e-12);
            prob.ln() / temperature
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

    weights.len() - 1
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

    SplitDataset {
        train_set: shuffled,
        test_set,
    }
}
