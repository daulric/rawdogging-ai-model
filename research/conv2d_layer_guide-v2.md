# Building & Training a 2D Convolutional Layer (`Conv2dLayer`) in Rust

This guide is tailored directly to the `rawdogging-ai-model` repository (`lib.rs`, `core/`, `aggregation/`, and `src/bin/image_detection.rs`).

To build a **2D convolutional layer (`Conv2dLayer`) for images** on top of your existing `Matrix` (`Vec<Vec<f64>>`), `Neuron`, and `Layer` structs, represent multi-channel images as `Vec<Matrix>` (`[channels][height][width]`) and **treat each 2D filter as a `Neuron` with `size = in_channels * kernel_size * kernel_size`**.

Because `Matrix` is 2D (`Vec<Vec<f64>>`), a single grayscale image is a `Matrix` (`in_channels = 1`), and an RGB image or multi-filter feature map is a `Vec<Matrix>` (`in_channels = 3`, or `num_filters`).

---

## 1. Where This Fits in Your Repository

Your workspace already has the module scaffolding started (`core/layers/conv2d_layer.rs` exists as an empty file):

```text
rawdogging-ai-model/
├── Cargo.toml                     # image 0.25.10, rand 0.9, serde, serde_json, wgpu 31.0.1
├── lib.rs                         # pub mod aggregation; pub mod core;
├── aggregation/
│   └── get_data_set.rs            # save_to_file(), image_to_matrix() (28×28 luma), load_image_dataset()
├── core/
│   ├── mod.rs                     # matrix, activation, neuron, layer, gpu, run (+ add `pub mod layers;`)
│   ├── matrix.rs                  # pub type Matrix = Vec<Vec<f64>>
│   ├── activation.rs              # relu, relu_derivative, sigmoid, sigmoid_derivative, softmax
│   ├── neuron.rs                  # pub type ActivationFn, pub struct Neuron
│   ├── layer.rs                   # pub struct Layer
│   ├── gpu.rs                     # GpuLayer0Trainer (f32 wgpu, dense Layer 0 only)
│   ├── run.rs                     # train, train_batch, train_minibatch_flat, forward_pass*, export_model_weights
│   └── layers/
│       ├── mod.rs                 # <-- add this: `pub mod conv2d_layer;`
│       └── conv2d_layer.rs        # <-- already exists (empty); paste implementation here
└── src/bin/
    └── image_detection.rs         # streaming cat/dog trainer (currently 640×640 luma -> dense MLP)
```

### Wire Up the Module

1. Create `core/layers/mod.rs`:
   ```rust
   pub mod conv2d_layer;
   ```
2. Declare `pub mod layers;` in `core/mod.rs`:
   ```rust
   pub mod matrix;
   pub mod activation;
   pub mod neuron;
   pub mod layer;
   pub mod layers;
   pub mod gpu;
   pub mod run;
   ```
3. Import paths:
   - Inside the crate (`core/run.rs`): `use crate::core::layers::conv2d_layer::{Conv2dLayer, Tensor3D};`
   - Inside binaries (`src/bin/image_detection.rs`): `use rawdogging_ai_model::core::layers::conv2d_layer::{Conv2dLayer, Tensor3D};`

*(This guide covers the Rust implementation. There is no TypeScript `Conv2dLayer` counterpart in `core/*.ts`.)*

---

## 2. How Your Existing Types Map to `Conv2dLayer`

* **Image / Feature Map (`Tensor3D = Vec<Matrix>`):** Shape `[in_channels][height][width]`. Matches `notes.md` (width, height, and color): grayscale uses `in_channels = 1`, RGB uses `in_channels = 3`.
* **Filter = `Neuron`:** Each filter is a `Neuron` of size `in_channels * kernel_size * kernel_size` (e.g., `3 * 3 * 3 = 27` weights + 1 bias for an RGB 3×3 filter). `Neuron::new` already initializes weights with `1.0 / (size as f64).sqrt()` and `bias: 0.0`. As the window slides across `(oy, ox)`, the 3D patch is flattened into a `[patch_size, 1]` column `Matrix` and passed straight into `filter.activate(&patch)`.
* **Output (`Tensor3D`):** Shape `[num_filters][out_height][out_width]`, so you can stack multiple `Conv2dLayer`s directly.
* **Spatial Caches (`last_zs` & `last_outputs`):** Because a filter slides over `out_h * out_w` positions per image, `filter.last_z` and `filter.last_output` get overwritten at every spatial coordinate. Caching `last_zs` and `last_outputs` as `Tensor3D` (`[num_filters][out_h][out_w]`) preserves every pre- and post-activation value needed for backpropagation.
* **Activation matching:** Matches `core/layer.rs` (`ptr::fn_addr_eq(self.activation_fn, relu as ActivationFn)`). `Conv2dLayer::backward` supports `relu`, `sigmoid`, and a linear (`1.0`) fallback.

### Important Caveat on `core/gpu.rs` & `train_minibatch_flat`

Your current `src/bin/image_detection.rs` uses:
* `GpuLayer0Trainer` (`core/gpu.rs`) — accelerates **dense Layer 0** in `f32` via `wgpu`.
* `train_minibatch_flat` (`core/run.rs`) — parallelizes **dense Layer 0** on CPU across `FlatSample`s.
* `forward_pass_flat` (`core/run.rs`) — assumes `layers[0]` accepts a flat `&[f64]`.

Neither `GpuLayer0Trainer` nor `train_minibatch_flat` can sit directly behind `Conv2dLayer` as-is because:
1. They expect `layers[0]` to be a dense `Layer` receiving raw pixel slices (`FlatSample`).
2. They do not return the backpropagated gradient (`d_input`) from dense Layer 0 back to `Conv2dLayer`.

Use the `Conv2dLayer` + dense `train_cnn_batch` / `train_cnn` functions in Section 5 instead (which reuse `BatchTrainStats`, `TrainOptions`, `TrainResult`, `Parameters`, `LayerParams`, `LiteNeuron`, `SerializedLayer`, and `MatrixShape` from `core/run.rs`).

---

## 3. Full Implementation (`core/layers/conv2d_layer.rs`)

Matches your repo conventions (`#![allow(dead_code)]`, `pub(crate)` fields, `Result<_, &'static str>`, `ActivationFn`, `ptr::fn_addr_eq`).

> **Weight-sharing fix in `backward`:** Because a conv filter's weights are shared across **every** `(oy, ox)` position, `backward` accumulates `d_weights` and `d_bias` across all spatial positions and computes `d_padded` using the **unmodified** weights, then updates `filter.weights` and `filter.bias` **after** the `(oy, ox)` loops finish. Mutating weights inside the spatial loop would corrupt both `d_padded` and later positions' gradients on the same image.

```rust
#![allow(dead_code)]
use std::ptr;

use crate::core::activation::{relu, sigmoid};
use crate::core::matrix::Matrix;
use crate::core::neuron::{ActivationFn, Neuron};

/// Represents a 3D volume: [channels][height][width]
pub type Tensor3D = Vec<Matrix>;

pub struct Conv2dLayer {
    pub(crate) filters: Vec<Neuron>,
    pub(crate) in_channels: usize,
    pub(crate) kernel_size: usize,
    pub(crate) stride: usize,
    pub(crate) padding: usize,
    pub(crate) activation_fn: ActivationFn,
    pub(crate) last_input: Option<Tensor3D>,
    // Shape: [num_filters][out_h][out_w]
    pub(crate) last_zs: Tensor3D,
    pub(crate) last_outputs: Tensor3D,
}

impl Conv2dLayer {
    pub fn new(
        num_filters: usize,
        in_channels: usize,
        kernel_size: usize,
        stride: usize,
        padding: usize,
        activation_fn: Option<ActivationFn>,
    ) -> Result<Self, &'static str> {
        if num_filters == 0 || in_channels == 0 || kernel_size == 0 || stride == 0 {
            return Err("Filters, channels, kernel size, and stride must be greater than 0.");
        }

        let activate_fn = activation_fn.unwrap_or(relu);
        let patch_size = in_channels * kernel_size * kernel_size;

        // Each filter is a Neuron taking a flattened [in_channels * kernel_size * kernel_size, 1] patch
        let filters = (0..num_filters)
            .map(|_| Neuron::new(patch_size, Some(activate_fn)))
            .collect::<Result<Vec<Neuron>, _>>()?;

        Ok(Self {
            filters,
            in_channels,
            kernel_size,
            stride,
            padding,
            activation_fn: activate_fn,
            last_input: None,
            last_zs: Vec::new(),
            last_outputs: Vec::new(),
        })
    }

    pub fn in_channels(&self) -> usize {
        self.in_channels
    }

    pub fn num_filters(&self) -> usize {
        self.filters.len()
    }

    fn pad_input(&self, inputs: &Tensor3D) -> Tensor3D {
        if self.padding == 0 {
            return inputs.clone();
        }

        let in_h = inputs[0].len();
        let in_w = inputs[0][0].len();
        let padded_h = in_h + 2 * self.padding;
        let padded_w = in_w + 2 * self.padding;

        let mut padded = vec![vec![vec![0.0; padded_w]; padded_h]; self.in_channels];

        for c in 0..self.in_channels {
            for y in 0..in_h {
                for x in 0..in_w {
                    padded[c][y + self.padding][x + self.padding] = inputs[c][y][x];
                }
            }
        }

        padded
    }

    /// Extracts a 3D patch at top-left `(start_y, start_x)` and flattens it into a
    /// column Matrix `[in_channels * kernel_size * kernel_size, 1]` for `Neuron::activate`.
    fn extract_patch(&self, padded: &Tensor3D, start_y: usize, start_x: usize) -> Matrix {
        let mut patch = Vec::with_capacity(self.in_channels * self.kernel_size * self.kernel_size);

        for c in 0..self.in_channels {
            for ky in 0..self.kernel_size {
                for kx in 0..self.kernel_size {
                    patch.push(vec![padded[c][start_y + ky][start_x + kx]]);
                }
            }
        }

        patch
    }

    pub fn activate(&mut self, inputs: &Tensor3D) -> Result<Tensor3D, &'static str> {
        if inputs.len() != self.in_channels || inputs[0].is_empty() || inputs[0][0].is_empty() {
            return Err(
                "Input must have shape [in_channels, height, width] with height, width > 0.",
            );
        }

        let in_h = inputs[0].len();
        let in_w = inputs[0][0].len();
        if inputs.iter().any(|ch| {
            ch.len() != in_h || ch.iter().any(|row| row.len() != in_w)
        }) {
            return Err("All input channels must have matching non-jagged [height, width] shapes.");
        }

        self.last_input = Some(inputs.clone());
        let padded = self.pad_input(inputs);
        let padded_h = padded[0].len();
        let padded_w = padded[0][0].len();

        if padded_h < self.kernel_size || padded_w < self.kernel_size {
            return Err("Padded image dimensions are smaller than kernel_size.");
        }

        let out_h = (padded_h - self.kernel_size) / self.stride + 1;
        let out_w = (padded_w - self.kernel_size) / self.stride + 1;
        let num_filters = self.filters.len();

        let mut zs = vec![vec![vec![0.0; out_w]; out_h]; num_filters];
        let mut output = vec![vec![vec![0.0; out_w]; out_h]; num_filters];

        // Slide the 2D window vertically and horizontally
        for oy in 0..out_h {
            for ox in 0..out_w {
                let start_y = oy * self.stride;
                let start_x = ox * self.stride;
                let patch = self.extract_patch(&padded, start_y, start_x);

                // Pass the patch through every filter (Neuron)
                for (f_idx, filter) in self.filters.iter_mut().enumerate() {
                    let activated = filter.activate(&patch);
                    zs[f_idx][oy][ox] = filter.last_z[0][0];
                    output[f_idx][oy][ox] = activated[0][0];
                }
            }
        }

        self.last_zs = zs;
        self.last_outputs = output.clone();

        Ok(output)
    }

    /// Backpropagates gradient `d_out` ([num_filters][out_h][out_w]), accumulates and applies
    /// shared filter weight & bias updates, and returns the gradient with respect to the
    /// layer's input ([in_channels][in_h][in_w]).
    pub fn backward(&mut self, d_out: &Tensor3D, learning_rate: f64) -> Result<Tensor3D, &'static str> {
        let input = self
            .last_input
            .as_ref()
            .ok_or("Must call activate before backward.")?;
        let padded = self.pad_input(input);
        let in_h = input[0].len();
        let in_w = input[0][0].len();
        let padded_h = padded[0].len();
        let padded_w = padded[0][0].len();

        let num_filters = self.filters.len();
        let out_h = self.last_zs[0].len();
        let out_w = self.last_zs[0][0].len();

        if d_out.len() != num_filters
            || d_out.iter().any(|ch| {
                ch.len() != out_h || ch.iter().any(|row| row.len() != out_w)
            })
        {
            return Err("d_out shape must match [num_filters, out_h, out_w] from the last activate call.");
        }

        let is_relu = ptr::fn_addr_eq(self.activation_fn, relu as ActivationFn);
        let is_sigmoid = ptr::fn_addr_eq(self.activation_fn, sigmoid as ActivationFn);
        let patch_size = self.in_channels * self.kernel_size * self.kernel_size;

        let mut d_padded = vec![vec![vec![0.0; padded_w]; padded_h]; self.in_channels];

        for f_idx in 0..num_filters {
            let filter = &mut self.filters[f_idx];
            let w_row = &mut filter.weights[0];
            let mut d_weights = vec![0.0; patch_size];
            let mut d_bias = 0.0;

            for oy in 0..out_h {
                for ox in 0..out_w {
                    let err_val = d_out[f_idx][oy][ox];
                    let z_val = self.last_zs[f_idx][oy][ox];
                    let a_val = self.last_outputs[f_idx][oy][ox];

                    let deriv = if is_relu {
                        if z_val > 0.0 { 1.0 } else { 0.0 }
                    } else if is_sigmoid {
                        a_val * (1.0 - a_val)
                    } else {
                        1.0
                    };

                    let delta = err_val * deriv;
                    if delta == 0.0 {
                        continue;
                    }

                    d_bias += delta;

                    let start_y = oy * self.stride;
                    let start_x = ox * self.stride;
                    let mut w_idx = 0;

                    for c in 0..self.in_channels {
                        for ky in 0..self.kernel_size {
                            for kx in 0..self.kernel_size {
                                let py = start_y + ky;
                                let px = start_x + kx;

                                // Propagate gradient using unmodified shared weights
                                d_padded[c][py][px] += w_row[w_idx] * delta;

                                // Accumulate shared filter weight gradient
                                d_weights[w_idx] += delta * padded[c][py][px];
                                w_idx += 1;
                            }
                        }
                    }
                }
            }

            // Apply accumulated updates AFTER finishing all spatial positions for this filter
            filter.bias -= learning_rate * d_bias;
            for (weight, dw) in w_row.iter_mut().zip(d_weights.iter()) {
                *weight -= learning_rate * dw;
            }
        }

        // Remove padding to match original input shape [in_channels][in_h][in_w]
        let mut d_input = vec![vec![vec![0.0; in_w]; in_h]; self.in_channels];
        for c in 0..self.in_channels {
            for y in 0..in_h {
                for x in 0..in_w {
                    d_input[c][y][x] = d_padded[c][y + self.padding][x + self.padding];
                }
            }
        }

        Ok(d_input)
    }

    /// Flattens a [channels][height][width] Tensor3D into a [N, 1] column Matrix
    /// so you can feed it straight into your existing dense `Layer`.
    pub fn flatten(feature_maps: &Tensor3D) -> Matrix {
        feature_maps
            .iter()
            .flat_map(|channel| {
                channel
                    .iter()
                    .flat_map(|row| row.iter().map(|&val| vec![val]))
            })
            .collect()
    }

    /// Reshapes a [channels * height * width, 1] gradient Matrix from dense Layer 0
    /// back into a [channels][height][width] Tensor3D for `Conv2dLayer::backward`.
    pub fn unflatten(flat_grad: &Matrix, channels: usize, height: usize, width: usize) -> Tensor3D {
        let mut tensor = vec![vec![vec![0.0; width]; height]; channels];
        let mut idx = 0;

        for c in 0..channels {
            for y in 0..height {
                for x in 0..width {
                    tensor[c][y][x] = flat_grad[idx][0];
                    idx += 1;
                }
            }
        }

        tensor
    }
}
```

---

## 4. Forward Pass & Serialization Helpers (`core/run.rs`)

Your existing `export_model_weights` and `count_parameters` in `core/run.rs` only accept `&mut [Layer]` / `&[Layer]`, and `count_parameters` / `shuffle_array` are private to `core/run.rs`. Add the CNN helpers right inside `core/run.rs` so they can reuse `LiteNeuron`, `SerializedLayer`, `Parameters`, `LayerParams`, `BatchTrainStats`, `TrainOptions`, `TrainResult`, `MatrixShape`, `shuffle_array`, and `count_parameters` directly.

```rust
use crate::core::layers::conv2d_layer::{Conv2dLayer, Tensor3D};

#[derive(Clone, Debug)]
pub struct ImageSample {
    pub input: Tensor3D, // [channels][height][width]
    pub target: Matrix,  // [num_classes, 1]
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

pub fn forward_cnn(
    conv_layers: &mut [Conv2dLayer],
    dense_layers: &mut [Layer],
    image: &Tensor3D,
) -> Result<Matrix, &'static str> {
    let mut current_tensor = image.clone();
    for conv in conv_layers.iter_mut() {
        current_tensor = conv.activate(&current_tensor)?;
    }

    let mut current_vec = Conv2dLayer::flatten(&current_tensor);
    for dense in dense_layers.iter_mut() {
        current_vec = dense.activate(&current_vec);
    }

    Ok(current_vec)
}

pub fn export_cnn_weights(
    conv_layers: &[Conv2dLayer],
    dense_layers: &mut [Layer],
) -> SerializedCnnModel {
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

    SerializedCnnModel {
        conv_layers: serialized_conv,
        dense_layers: export_model_weights(dense_layers),
    }
}

pub fn count_cnn_parameters(conv_layers: &[Conv2dLayer], dense_layers: &[Layer]) -> Parameters {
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
```

---

## 5. Training & Backpropagation (`core/run.rs`)

### Key Architectural Difference in `train_cnn_sample`
In your dense-only `train_sample` (`core/run.rs`), you skip computing `next_error` when `layer_index == 0` (`if layer_index > 0`) because Layer 0 is the start of the network. When `Conv2dLayer`s sit before your dense `Layer`s, **dense Layer 0 must also compute `next_error`** so `Conv2dLayer::unflatten` can pass that gradient back into the convolutional layers.

Below are:
* `train_cnn_sample` (single image forward + backward)
* `train_cnn_batch` (matches `train_batch` in `core/run.rs` — **use this for streaming batches in `src/bin/image_detection.rs`**)
* `train_cnn` (matches `train` in `core/run.rs` — convenient for small in-memory datasets; note `TrainResult.params` and `TrainResult.exported_weights` only cover dense layers for type compatibility with `TrainResult`, so call `count_cnn_parameters` and `export_cnn_weights` when saving full CNN weights).

> **Learning rate note:** Like `train_batch`, `train_cnn_batch` applies `learning_rate` per sample (SGD), whereas `train_minibatch_flat` divides by `batch.len()` (averaged mini-batch SGD). Start with a smaller learning rate (e.g. `0.001`–`0.01`) when switching from `train_minibatch_flat` to `train_cnn_batch`.

```rust
fn train_cnn_sample(
    conv_layers: &mut [Conv2dLayer],
    dense_layers: &mut [Layer],
    sample: &ImageSample,
    learning_rate: f64,
    use_softmax_ce: bool,
) -> Result<(f64, Matrix), String> {
    if dense_layers.is_empty() {
        return Err("Dense classifier layers cannot be empty.".to_string());
    }

    // 1. Forward pass through Conv2d layers
    let mut current_tensor = sample.input.clone();
    for conv in conv_layers.iter_mut() {
        current_tensor = conv
            .activate(&current_tensor)
            .map_err(|e| e.to_string())?;
    }

    let out_c = current_tensor.len();
    let out_h = current_tensor[0].len();
    let out_w = current_tensor[0][0].len();

    // 2. Flatten and forward pass through Dense layers
    let flat_input = Conv2dLayer::flatten(&current_tensor);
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

    // 3. Compute Loss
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

    // 4. Backward pass through Dense layers (computing `next_error` even at layer_index == 0)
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
        let mut grad_tensor = Conv2dLayer::unflatten(&error, out_c, out_h, out_w);
        for conv in conv_layers.iter_mut().rev() {
            grad_tensor = conv
                .backward(&grad_tensor, learning_rate)
                .map_err(|e| e.to_string())?;
        }
    }

    let final_output = dense_outputs.pop().unwrap_or_else(|| vec![vec![0.0]]);
    Ok((sample_loss, final_output))
}

/// Trains `conv_layers` + `dense_layers` on a single streamed batch of `ImageSample`s.
/// Drop-in counterpart to `train_batch` for `src/bin/image_detection.rs`.
pub fn train_cnn_batch(
    conv_layers: &mut [Conv2dLayer],
    dense_layers: &mut [Layer],
    batch: &[ImageSample],
    learning_rate: f64,
) -> Result<BatchTrainStats, String> {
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

    Ok(BatchTrainStats {
        total_loss,
        sample_count: batch.len(),
        last_output,
    })
}

/// Full-dataset epoch loop matching `core/run.rs::train`.
/// Note: `TrainResult.params` and `TrainResult.exported_weights` only contain dense layers;
/// use `count_cnn_parameters` and `export_cnn_weights` for the full CNN.
pub fn train_cnn(
    conv_layers: &mut [Conv2dLayer],
    dense_layers: &mut [Layer],
    training_data: &[ImageSample],
    options: TrainOptions,
) -> Result<TrainResult, String> {
    let TrainOptions {
        epochs,
        learning_rate,
        log_every,
    } = options;

    if !learning_rate.is_finite() || learning_rate <= 0.0 || learning_rate > 1.0 {
        return Err(
            "Learning Rate cant be these value; recommend to keep between 0.01 to 1".to_string(),
        );
    }

    if dense_layers.is_empty() {
        return Err("Dense layers cant be empty".to_string());
    }

    if training_data.is_empty() {
        return Err("Training data cant be empty".to_string());
    }

    let use_softmax_ce = {
        let output_layer = dense_layers.last().unwrap();
        ptr::fn_addr_eq(output_layer.activation_fn, softmax as fn(&Matrix) -> Matrix)
    };

    let mut last_output: Matrix = vec![vec![0.0]];

    for epoch in 0..epochs {
        let mut total_loss = 0.0;
        let epoch_samples = shuffle_array(training_data);

        for sample in &epoch_samples {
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
    let output_weights = dense_layers.last().unwrap().get_weights();

    Ok(TrainResult {
        weights: output_weights,
        value: last_output,
        shape: MatrixShape { rows, cols },
        params: count_parameters(dense_layers),
        exported_weights: export_model_weights(dense_layers),
    })
}
```

---

## 6. Integrating with `src/bin/image_detection.rs`

Your existing `src/bin/image_detection.rs` streams cat/dog images (`./data/cats`, `./data/dogs`) at `640×640` grayscale in batches of 16 and saves `out/image_weights.json` via `serde_json::to_string_pretty` + `aggregation::get_data_set::save_to_file`.

### Image Resolution & CPU Performance Note

With pure-CPU `f64` `Conv2dLayer`, running `640×640` with `stride = 1` creates `409,600` sliding-window patch allocations **per image**. Start with a smaller input size (e.g., `64×64`, or `28×28` to match `aggregation/get_data_set.rs::load_image_dataset`) and `stride = 2`:

| Model | Input | Layer Shapes | Total Parameters |
| --- | --- | --- | --- |
| Current dense MLP (`image_detection.rs`) | `640×640` luma | `409600 -> 64 -> 32 -> 2` | `26,216,610` |
| Example CNN below | `64×64` RGB | `[3][64][64] -> [8][32][32] -> [16][16][16] -> 4096 -> 32 -> 2` | `132,562` (~198× smaller) |

Formula for output spatial size: `out = (in + 2 * padding - kernel_size) / stride + 1`.

### Decoding Images as `Tensor3D`

Replace `image_to_flat_vec` with a `Tensor3D` loader (uses `image 0.25.10`, matching your existing `FilterType::Triangle` + `INV_255` logic):

```rust
use image::imageops::FilterType;
use image::GenericImageView;
use rawdogging_ai_model::core::layers::conv2d_layer::Tensor3D;

pub fn image_to_tensor3d(
    path: &str,
    width: u32,
    height: u32,
    in_channels: usize,
) -> Result<Tensor3D, Box<dyn std::error::Error>> {
    let img = image::open(path)?;
    let resized = if img.dimensions() == (width, height) {
        img
    } else {
        img.resize_exact(width, height, FilterType::Triangle)
    };

    let w = width as usize;
    let h = height as usize;

    match in_channels {
        1 => {
            let raw = resized.to_luma8().into_raw();
            let mut channel = vec![vec![0.0; w]; h];
            for y in 0..h {
                for x in 0..w {
                    channel[y][x] = raw[y * w + x] as f64 * INV_255;
                }
            }
            Ok(vec![channel])
        }
        3 => {
            let raw = resized.to_rgb8().into_raw();
            let mut tensor = vec![vec![vec![0.0; w]; h]; 3];
            for y in 0..h {
                for x in 0..w {
                    let base = (y * w + x) * 3;
                    tensor[0][y][x] = raw[base] as f64 * INV_255;
                    tensor[1][y][x] = raw[base + 1] as f64 * INV_255;
                    tensor[2][y][x] = raw[base + 2] as f64 * INV_255;
                }
            }
            Ok(tensor)
        }
        _ => Err("in_channels must be 1 (grayscale) or 3 (RGB).".into()),
    }
}
```

### Streaming CNN Loop & Saving `out/image_weights.json`

```rust
use rawdogging_ai_model::aggregation::get_data_set::save_to_file;
use rawdogging_ai_model::core::activation::{relu, softmax};
use rawdogging_ai_model::core::layer::Layer;
use rawdogging_ai_model::core::layers::conv2d_layer::{Conv2dLayer, Tensor3D};
use rawdogging_ai_model::core::run::{
    count_cnn_parameters, export_cnn_weights, forward_cnn, train_cnn_batch, ImageSample,
};

const IMG_WIDTH: u32 = 64;
const IMG_HEIGHT: u32 = 64;
const IN_CHANNELS: usize = 3; // 3 for RGB, 1 for grayscale
const BATCH_SIZE: usize = 16;

// Build CNN: [3][64][64] -> [8][32][32] -> [16][16][16] -> flatten (4096) -> 32 -> num_classes
let mut conv_layers = vec![
    Conv2dLayer::new(8, IN_CHANNELS, 3, 2, 1, Some(relu))?,
    Conv2dLayer::new(16, 8, 3, 2, 1, Some(relu))?,
];

let flat_size = 16 * 16 * 16; // 4096
let mut dense_layers = vec![
    Layer::new(32, flat_size, Some(relu))?,
    Layer::new(num_classes, 32, Some(softmax))?,
];

let params = count_cnn_parameters(&conv_layers, &dense_layers);
println!("CNN parameters: {}", params.total_params);

// In your epoch/batch loop (after parallel decoding each batch into Vec<(&ImageEntry, Tensor3D)>):
let batch_samples: Vec<ImageSample> = decoded_batch
    .into_iter()
    .map(|(entry, input)| ImageSample {
        input,
        target: targets[entry.class_idx].iter().map(|&t| vec![t]).collect(),
    })
    .collect();

let stats = train_cnn_batch(&mut conv_layers, &mut dense_layers, &batch_samples, learning_rate)?;

// Evaluation helper replacing `detect_image`:
fn detect_image_cnn(
    conv_layers: &mut [Conv2dLayer],
    dense_layers: &mut [Layer],
    input: &Tensor3D,
    class_names: &[&str],
) -> Result<(String, f64), &'static str> {
    let output = forward_cnn(conv_layers, dense_layers, input)?;
    let (best_idx, best_prob) = output
        .iter()
        .enumerate()
        .map(|(i, row)| (i, row.first().copied().unwrap_or(0.0)))
        .fold((0, f64::NEG_INFINITY), |best, curr| {
            if curr.1 > best.1 { curr } else { best }
        });
    Ok((class_names[best_idx].to_string(), best_prob))
}

// Save full CNN weights (conv filters + dense layers) to `out/image_weights.json`:
let exported = export_cnn_weights(&conv_layers, &mut dense_layers);
let weights_json = serde_json::to_string_pretty(&exported)?;
save_to_file("image_weights", "json", &weights_json)?;
```

*(Note: `build_one_hot_targets` in `src/bin/image_detection.rs` returns `Vec<Vec<f64>>` (one flat vector per class), so the snippet above maps each `f64` to `vec![t]` to produce the `[num_classes, 1]` column `Matrix` expected by `ImageSample.target`. Also note `neural_network_weights_architecture_visualizer.html` expects the dense `Vec<SerializedLayer>` shape — exporting `SerializedCnnModel` changes that JSON format, so keep dense-only export if you want to load it in the existing visualizer unchanged.)*

---

## 7. Quick Sanity-Check Example

```rust
use rawdogging_ai_model::core::activation::softmax;
use rawdogging_ai_model::core::layer::Layer;
use rawdogging_ai_model::core::layers::conv2d_layer::{Conv2dLayer, Tensor3D};
use rawdogging_ai_model::core::run::{train_cnn, ImageSample, TrainOptions};

fn run_example() {
    // 3-channel (RGB) 16x16 image
    let image: Tensor3D = vec![vec![vec![0.5; 16]; 16]; 3];
    // One-hot target for 10 classes
    let mut target = vec![vec![0.0]; 10];
    target[2][0] = 1.0;

    let dataset = vec![ImageSample { input: image, target }];

    // Conv1: [3][16][16] -> [8][16][16]
    let conv1 = Conv2dLayer::new(8, 3, 3, 1, 1, None).unwrap();
    // Conv2: [8][16][16] -> [16][8][8]
    let conv2 = Conv2dLayer::new(16, 8, 3, 2, 1, None).unwrap();
    let mut conv_layers = vec![conv1, conv2];

    // Flattened size: 16 channels * 8 * 8 = 1024
    let classifier = Layer::new(10, 1024, Some(softmax)).unwrap();
    let mut dense_layers = vec![classifier];

    let result = train_cnn(
        &mut conv_layers,
        &mut dense_layers,
        &dataset,
        TrainOptions {
            epochs: 5,
            learning_rate: 0.01,
            log_every: Some(1),
        },
    )
    .unwrap();

    println!("Final output shape: {}x{}", result.shape.rows, result.shape.cols);
}
```

---

## 8. Natural Next Steps (from `notes.md`)

1. **Pooling layer (`core/layers/max_pool2d_layer.rs`):** Slide a `2×2` window with `stride = 2` to halve height and width between conv layers with zero extra parameters (cache argmax `(py, px)` coordinates per output cell for `backward`).
2. **Avoid per-patch `Matrix` allocations:** Once `Conv2dLayer` trains cleanly, compute the dot product directly over `padded[c][start_y + ky][start_x + kx]` and `filter.weights[0][w_idx]` instead of allocating a `Vec<Vec<f64>>` per window.
3. **GPU / `f32` acceleration (`core/gpu.rs`):** After validating gradients on CPU, move `Conv2dLayer` forward/backward to `wgpu` compute shaders (im2col + matmul or direct 2D conv kernel) if you want to train at higher resolutions like `640×640`.
