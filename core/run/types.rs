#![allow(dead_code)]

use crate::core::layers::convolutional_layer::Tensor3D;
use crate::core::matrix::Matrix;

#[derive(Debug, serde::Serialize)]
pub struct LiteNeuron {
    pub weights: Vec<f64>,
    pub bias: f64,
}

#[derive(Debug, serde::Serialize)]
pub struct SerializedLayer {
    pub layer_index: usize,
    pub neurons: Vec<LiteNeuron>,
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
    pub weights: Matrix,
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
