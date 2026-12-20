# Building & Wiring Pooling Layers (`MaxPool2DLayer` & `GlobalAvgPool2D`) in Rust

This guide is tailored directly to the `rawdogging-ai-model` repository (`core/layers/`, `core/run.rs`, `core/gpu.rs`, and `src/bin/image_detection.rs`).

It shows how to add **2D pooling layers** right after your `Conv2DLayer`s to give your CNN:
1. **Local shift tolerance** via **`MaxPool2DLayer`** (e.g., `2×2`, stride `2`) after each `Conv2DLayer` (letting your conv layers use `stride = 1` instead of skipping pixels with `stride = 2`).
2. **Global position invariance & far fewer dense parameters** via **`GlobalAvgPool2D`** right after the last conv block (shrinking `[C][H][W]` down to `[C]` instead of flattening `16×16×16 = 4,096` into `Dense(32)`).

> **Why this matters here:** Your current `out/image_weights.json` puts **131,072 / 132,562 (98.9%)** of its parameters in `Dense 0` (`4096 → 32`). Because every weight is locked to an exact `(x, y)` position, shifting an image by just 4–6 px drops accuracy from **91.7% → ~64–66%**.

---

## 1. Where This Fits in Your Repository

```text
rawdogging-ai-model/
├── core/
│   ├── layers/
│   │   ├── mod.rs                # add `pub mod pooling_layer;`
│   │   ├── conv2d_layer.rs       # existing Conv2DLayer + Tensor3D
│   │   └── pooling_layer.rs      # <-- create this file
│   ├── gpu.rs                    # GpuCnnTrainer (Conv2D only — see Section 6)
│   └── run.rs                    # forward_cnn, train_cnn_sample, export_cnn_weights
├── src/bin/
│   └── image_detection.rs        # switch Conv2D stride 2 -> 1, add MaxPool (+ optional GAP)
├── image_detector.html           # update inference if JSON schema adds pooling metadata
└── neural_network_weights_architecture_visualizer.html
```

### Wire Up the Module

1. Create `core/layers/pooling_layer.rs` using Section 3 below.
2. Update `core/layers/mod.rs`:
   ```rust
   pub mod conv2d_layer;
   pub mod pooling_layer;
   ```
3. Import paths:
   - Inside the crate (`core/run.rs`):
     ```rust
     use crate::core::layers::pooling_layer::{GlobalAvgPool2D, MaxPool2DLayer};
     ```
   - Inside binaries (`src/bin/image_detection.rs`):
     ```rust
     use rawdogging_ai_model::core::layers::pooling_layer::{GlobalAvgPool2D, MaxPool2DLayer};
     ```

---

## 2. How Pooling Works (Forward & Backward)

Pooling layers have **zero trainable weights or biases** — they only downsample feature maps and route gradients during backpropagation.

### A. `MaxPool2DLayer` (`pool_size`, `stride`)

Output dimensions (same formula as `Conv2DLayer` with `padding = 0`):

```text
out_h = (in_h - pool_size) / stride + 1
out_w = (in_w - pool_size) / stride + 1
```

* **Forward pass:** For each channel `c` and output coordinate `(oy, ox)`, scan the `pool_size × pool_size` window starting at `(oy * stride, ox * stride)`. Emit the **maximum** value, and cache the winning `(max_y, max_x)` index in `last_argmax`.
* **Backward pass:** Initialize `d_input` to all zeros with shape `[C][in_h][in_w]`. For every `(c, oy, ox)`, look up the cached `(max_y, max_x)` and **accumulate** (`+=`):
  ```rust
  d_input[c][max_y][max_x] += d_out[c][oy][ox];
  ```
  Using `+=` (instead of `=`) ensures both **non-overlapping** (`stride == pool_size`) and **overlapping** (`stride < pool_size`) pooling produce exact gradients.

### B. `GlobalAvgPool2D`

Collapses each spatial feature map `[H][W]` into a single average value, turning `[C][H][W]` into a `[C, 1]` column `Matrix` (ready to feed straight into `Layer::activate`!).

* **Forward pass:**
  ```text
  out[c][0] = (1 / (H * W)) * sum_{y, x} input[c][y][x]
  ```
* **Backward pass:** Distribute each channel's gradient evenly across every pixel in that channel:
  ```text
  d_input[c][y][x] = d_out[c][0] / (H * W)
  ```

---

## 3. Full Implementation (`core/layers/pooling_layer.rs`)

Matches your repository conventions (`#![allow(dead_code)]`, `pub(crate)` fields, `Tensor3D`, `Matrix`, `Result<_, &'static str>`).

```rust
#![allow(dead_code)]

use crate::core::layers::conv2d_layer::Tensor3D;
use crate::core::matrix::Matrix;

/// 2D Max Pooling layer: downsamples [C][H][W] -> [C][out_h][out_w]
/// with zero trainable parameters.
pub struct MaxPool2DLayer {
    pub(crate) pool_size: usize,
    pub(crate) stride: usize,
    pub(crate) last_input_shape: Option<(usize, usize, usize)>, // (channels, in_h, in_w)
    // Cached winning input coordinates (iy, ix) for each (c, oy, ox)
    pub(crate) last_argmax: Vec<Vec<Vec<(usize, usize)>>>,
}

impl MaxPool2DLayer {
    pub fn new(pool_size: usize, stride: usize) -> Result<Self, &'static str> {
        if pool_size == 0 || stride == 0 {
            return Err("pool_size and stride must be greater than 0");
        }

        Ok(Self {
            pool_size,
            stride,
            last_input_shape: None,
            last_argmax: Vec::new(),
        })
    }

    pub fn pool_size(&self) -> usize {
        self.pool_size
    }

    pub fn stride(&self) -> usize {
        self.stride
    }

    pub fn output_shape(&self, in_c: usize, in_h: usize, in_w: usize) -> Result<(usize, usize, usize), &'static str> {
        if in_c == 0 || in_h < self.pool_size || in_w < self.pool_size {
            return Err("input dimensions must be at least pool_size and channels > 0");
        }
        let out_h = (in_h - self.pool_size) / self.stride + 1;
        let out_w = (in_w - self.pool_size) / self.stride + 1;
        Ok((in_c, out_h, out_w))
    }

    pub fn forward(&mut self, inputs: &Tensor3D) -> Result<Tensor3D, &'static str> {
        if inputs.is_empty() || inputs[0].is_empty() || inputs[0][0].is_empty() {
            return Err("Inputs must have shape [channels][height][width] with non-zero dimensions");
        }

        let channels = inputs.len();
        let in_h = inputs[0].len();
        let in_w = inputs[0][0].len();

        if inputs
            .iter()
            .any(|ch| ch.len() != in_h || ch.iter().any(|row| row.len() != in_w))
        {
            return Err("Input channels must have matching, non-jagged height and width");
        }

        let (_, out_h, out_w) = self.output_shape(channels, in_h, in_w)?;

        let mut output = vec![vec![vec![0.0; out_w]; out_h]; channels];
        let mut argmax = vec![vec![vec![(0, 0); out_w]; out_h]; channels];

        for c in 0..channels {
            for oy in 0..out_h {
                let start_y = oy * self.stride;
                for ox in 0..out_w {
                    let start_x = ox * self.stride;
                    let mut best_val = f64::NEG_INFINITY;
                    let mut best_pos = (start_y, start_x);

                    for ky in 0..self.pool_size {
                        let iy = start_y + ky;
                        for kx in 0..self.pool_size {
                            let ix = start_x + kx;
                            let val = inputs[c][iy][ix];
                            if val > best_val {
                                best_val = val;
                                best_pos = (iy, ix);
                            }
                        }
                    }

                    output[c][oy][ox] = best_val;
                    argmax[c][oy][ox] = best_pos;
                }
            }
        }

        self.last_input_shape = Some((channels, in_h, in_w));
        self.last_argmax = argmax;
        Ok(output)
    }

    pub fn backward(&self, d_out: &Tensor3D) -> Result<Tensor3D, &'static str> {
        let (channels, in_h, in_w) = self
            .last_input_shape
            .ok_or("must call forward before calling backward")?;

        let out_h = self.last_argmax[0].len();
        let out_w = self.last_argmax[0][0].len();

        if d_out.len() != channels
            || d_out
                .iter()
                .any(|ch| ch.len() != out_h || ch.iter().any(|row| row.len() != out_w))
        {
            return Err("d_out shape must match the output shape from the last forward pass");
        }

        let mut d_input = vec![vec![vec![0.0; in_w]; in_h]; channels];

        for c in 0..channels {
            for oy in 0..out_h {
                for ox in 0..out_w {
                    let (iy, ix) = self.last_argmax[c][oy][ox];
                    // Accumulate (+=) so overlapping pools (stride < pool_size) are exact
                    d_input[c][iy][ix] += d_out[c][oy][ox];
                }
            }
        }

        Ok(d_input)
    }
}

/// Global Average Pooling: averages each [H][W] feature map down to 1 scalar.
/// Forward:  [C][H][W] -> Matrix of shape [C, 1] (ready for dense Layer::activate)
/// Backward: Matrix [C, 1] -> [C][H][W]
pub struct GlobalAvgPool2D {
    pub(crate) last_input_shape: Option<(usize, usize, usize)>, // (channels, in_h, in_w)
}

impl GlobalAvgPool2D {
    pub fn new() -> Self {
        Self {
            last_input_shape: None,
        }
    }

    pub fn forward(&mut self, inputs: &Tensor3D) -> Result<Matrix, &'static str> {
        if inputs.is_empty() || inputs[0].is_empty() || inputs[0][0].is_empty() {
            return Err("Inputs must have shape [channels][height][width] with non-zero dimensions");
        }

        let channels = inputs.len();
        let in_h = inputs[0].len();
        let in_w = inputs[0][0].len();

        if inputs
            .iter()
            .any(|ch| ch.len() != in_h || ch.iter().any(|row| row.len() != in_w))
        {
            return Err("Input channels must have matching, non-jagged height and width");
        }

        let inv_area = 1.0 / (in_h * in_w) as f64;
        let mut out = Vec::with_capacity(channels);

        for c in 0..channels {
            let mut sum = 0.0;
            for y in 0..in_h {
                for x in 0..in_w {
                    sum += inputs[c][y][x];
                }
            }
            out.push(vec![sum * inv_area]);
        }

        self.last_input_shape = Some((channels, in_h, in_w));
        Ok(out)
    }

    pub fn backward(&self, d_out: &Matrix) -> Result<Tensor3D, &'static str> {
        let (channels, in_h, in_w) = self
            .last_input_shape
            .ok_or("must call forward before calling backward")?;

        if d_out.len() != channels || d_out.iter().any(|row| row.is_empty()) {
            return Err("d_out shape must match [channels, 1] from the last forward pass");
        }

        let inv_area = 1.0 / (in_h * in_w) as f64;
        let mut d_input = vec![vec![vec![0.0; in_w]; in_h]; channels];

        for c in 0..channels {
            let shared_grad = d_out[c][0] * inv_area;
            for y in 0..in_h {
                for x in 0..in_w {
                    d_input[c][y][x] = shared_grad;
                }
            }
        }

        Ok(d_input)
    }
}

impl Default for GlobalAvgPool2D {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn max_pool_forward_and_backward_non_overlapping() {
        let input: Tensor3D = vec![vec![
            vec![1.0, 3.0, 2.0, 0.0],
            vec![4.0, 2.0, 1.0, 5.0],
            vec![0.0, 6.0, 3.0, 2.0],
            vec![1.0, 2.0, 9.0, 4.0],
        ]];

        let mut pool = MaxPool2DLayer::new(2, 2).unwrap();
        let out = pool.forward(&input).unwrap();
        assert_eq!(out, vec![vec![vec![4.0, 5.0], vec![6.0, 9.0]]]);

        let d_out: Tensor3D = vec![vec![vec![10.0, 20.0], vec![30.0, 40.0]]];
        let d_in = pool.backward(&d_out).unwrap();
        assert_eq!(
            d_in,
            vec![vec![
                vec![0.0, 0.0, 0.0, 0.0],
                vec![10.0, 0.0, 0.0, 20.0],
                vec![0.0, 30.0, 0.0, 0.0],
                vec![0.0, 0.0, 40.0, 0.0],
            ]]
        );
    }

    #[test]
    fn max_pool_backward_accumulates_when_overlapping() {
        let input: Tensor3D = vec![vec![
            vec![1.0, 5.0, 2.0],
            vec![0.0, 3.0, 1.0],
            vec![2.0, 4.0, 0.0],
        ]];

        let mut pool = MaxPool2DLayer::new(2, 1).unwrap();
        let out = pool.forward(&input).unwrap();
        // Both top windows pick (0, 1) = 5.0; both bottom windows pick (2, 1) = 4.0
        assert_eq!(out, vec![vec![vec![5.0, 5.0], vec![4.0, 4.0]]]);

        let d_out: Tensor3D = vec![vec![vec![1.0, 2.0], vec![3.0, 4.0]]];
        let d_in = pool.backward(&d_out).unwrap();
        assert_eq!(d_in[0][0][1], 3.0); // 1.0 + 2.0
        assert_eq!(d_in[0][2][1], 7.0); // 3.0 + 4.0
    }

    #[test]
    fn global_avg_pool_forward_and_backward() {
        let input: Tensor3D = vec![
            vec![vec![1.0, 3.0], vec![5.0, 7.0]],   // mean = 4.0
            vec![vec![2.0, 2.0], vec![6.0, 6.0]],   // mean = 4.0
        ];

        let mut gap = GlobalAvgPool2D::new();
        let out = gap.forward(&input).unwrap();
        assert_eq!(out, vec![vec![4.0], vec![4.0]]);

        let d_out: Matrix = vec![vec![8.0], vec![-4.0]];
        let d_in = gap.backward(&d_out).unwrap();
        assert_eq!(d_in[0], vec![vec![2.0, 2.0], vec![2.0, 2.0]]);
        assert_eq!(d_in[1], vec![vec![-1.0, -1.0], vec![-1.0, -1.0]]);
    }
}
```

Run just these unit tests with:
```bash
cargo test pooling_layer
```

---

## 4. Wiring Into `core/run.rs`

Keep one `Option<MaxPool2DLayer>` paired with each `Conv2DLayer` (or a `Vec<Option<MaxPool2DLayer>>` of the same length as `conv_layers`), plus an optional `GlobalAvgPool2D` before the dense head.

### Forward Pass

```rust
use crate::core::layers::pooling_layer::{GlobalAvgPool2D, MaxPool2DLayer};

pub fn forward_cnn_pooled(
    conv_layers: &mut [Conv2DLayer],
    pool_layers: &mut [Option<MaxPool2DLayer>],
    gap: Option<&mut GlobalAvgPool2D>,
    dense_layers: &mut [Layer],
    image: &Tensor3D,
) -> Result<Matrix, &'static str> {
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
```

### Backward Pass (inside `train_cnn_sample`)

Right after backpropagating through `dense_layers` (when `error` holds the gradient with respect to `flat_input` / GAP output):

```rust
// 5. Unflatten or backprop through GAP, then reverse through (MaxPool -> Conv2D)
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
```

*(Save `out_c`, `out_h`, `out_w` right **after** the last conv/pool step and **before** `flatten`.)*

---

## 5. Recommended Architecture in `src/bin/image_detection.rs`

Switch your conv layers from `stride = 2` to `stride = 1` so every filter inspects every pixel, then downsample with `MaxPool2DLayer::new(2, 2)`:

```rust
// [3][64][64]
//   -> Conv0 (8,  3->8,  k=3, s=1, p=1) -> [8][64][64]  -> MaxPool(2, 2) -> [8][32][32]
//   -> Conv1 (16, 8->16, k=3, s=1, p=1) -> [16][32][32] -> MaxPool(2, 2) -> [16][16][16]
//   -> Conv2 (32, 16->32,k=3, s=1, p=1) -> [32][16][16] -> MaxPool(2, 2) -> [32][8][8]
//   -> GlobalAvgPool2D                                  -> [32]
//   -> Dense (32 -> 2, softmax)
let mut conv_layers = vec![
    Conv2DLayer::new(8, IN_CHANNELS, 3, 1, 1, Some(relu))?,
    Conv2DLayer::new(16, 8, 3, 1, 1, Some(relu))?,
    Conv2DLayer::new(32, 16, 3, 1, 1, Some(relu))?,
];

let mut pool_layers = vec![
    Some(MaxPool2DLayer::new(2, 2)?),
    Some(MaxPool2DLayer::new(2, 2)?),
    Some(MaxPool2DLayer::new(2, 2)?),
];

let mut gap = Some(GlobalAvgPool2D::new());

let mut dense_layers = vec![
    Layer::new(num_classes, 32, Some(softmax))?,
];
```

### Parameter Comparison

| Architecture | Classifier Params | Total Params | Translation Tolerance |
| --- | --- | --- | --- |
| Current (`stride=2`, `Flatten(4096) → Dense(32) → Dense(2)`) | **131,170** | 132,562 | Weak (exact `(x, y)` locked) |
| With `MaxPool(2,2)` + `GAP` (`32 → 2`) | **66** | 6,098 | Strong (spatial invariance) |

---

## 6. Exporting Pooling Metadata (for `image_detector.html` & Visualizer)

Pooling layers have no weights, **but** inference in `image_detector.html` needs to know whether each conv layer is followed by pooling and whether `GlobalAvgPool2D` runs before dense layers.

Extend `SerializedConvLayer` and `SerializedCnnModel` in `core/run.rs`:

```rust
#[derive(Debug, serde::Serialize)]
pub struct SerializedPoolConfig {
    pub kind: &'static str, // "max"
    pub pool_size: usize,
    pub stride: usize,
}

#[derive(Debug, serde::Serialize)]
pub struct SerializedConvLayer {
    pub layer_index: usize,
    pub in_channels: usize,
    pub kernel_size: usize,
    pub stride: usize,
    pub padding: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pool: Option<SerializedPoolConfig>,
    pub filters: Vec<LiteNeuron>,
}

#[derive(Debug, serde::Serialize)]
pub struct SerializedCnnModel {
    pub conv_layers: Vec<SerializedConvLayer>,
    #[serde(default)]
    pub global_avg_pool: bool,
    pub dense_layers: Vec<SerializedLayer>,
}
```

Using `skip_serializing_if` keeps old exports without pooling valid. Once you switch `image_detection.rs` to emit `pool` / `global_avg_pool`, update `image_detector.html` (forward pass, shape inference, and focus-circle backward pass) and `neural_network_weights_architecture_visualizer.html` to read those optional fields.

---

## 7. GPU Implementation (`core/gpu.rs` — `wgpu` / WGSL)

Your existing `GpuCnnTrainer` in `core/gpu.rs` already runs `Conv2D` layers in `f32` on the GPU using `wgpu 31.0.1`, `bytemuck`, and `pollster`. You can add **race-free `MaxPool2D` and `GlobalAvgPool2D` compute shaders** using the exact same buffer-chaining pattern (`a_buf` forward, `grad_out_buf` backward).

### Key Design Choices

* **Zero atomics / zero race conditions:**
  * `max_pool_forward` launches **1 thread per output cell** `(ox, oy, b * c)` and stores the winning `in_idx` (`u32`) in `argmax_buf`.
  * `max_pool_backward` **gathers** with **1 thread per input cell** `(ix, iy, b * c)` (same safe pattern as `conv2d_backward_input` in `core/gpu.rs`). It checks every output window covering `(iy, ix)` and sums `grad_out_buf[out_idx]` wherever `argmax_buf[out_idx] == in_idx`. This is exact for **both** non-overlapping (`stride == pool_size`) and overlapping (`stride < pool_size`) pools.
* **Buffer chaining:**
  * Forward: `conv[i].a_buf` → `pool[i]` → `pool[i].out_buf` → `conv[i + 1]` (or `gap` → `readback_staging_buf`).
  * Backward: `conv[i + 1].grad_in_buf` (or uploaded dense gradient) → `gap` (optional) → `pool[i].grad_out_buf` → `pool[i].grad_in_buf` → `conv[i].grad_out_buf`.
  * Because `pool[i]` sits between `conv[i]` and `conv[i + 1]`, **only the final `flat_size` vector** is copied back to CPU (`32 * batch_size` floats with `GAP` instead of `4,096 * batch_size` — **128× less GPU→CPU readback!**).

### A. Uniform Struct (`core/gpu.rs`)

```rust
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct PoolGpuParams {
    batch_size: u32,
    channels: u32,
    in_h: u32,
    in_w: u32,
    out_h: u32,
    out_w: u32,
    pool_size: u32,
    stride: u32,
}
```
*(32 bytes total — naturally 16-byte aligned for WGSL uniform buffers.)*

### B. WGSL Compute Shaders (`POOL_SHADER_SRC`)

```rust
const POOL_SHADER_SRC: &str = r#"
struct PoolParams {
    batch_size: u32,
    channels: u32,
    in_h: u32,
    in_w: u32,
    out_h: u32,
    out_w: u32,
    pool_size: u32,
    stride: u32,
};

@group(0) @binding(0) var<uniform> params: PoolParams;
@group(0) @binding(1) var<storage, read> input_buf: array<f32>;
@group(0) @binding(2) var<storage, read_write> out_buf: array<f32>;
@group(0) @binding(3) var<storage, read_write> argmax_buf: array<u32>;
@group(0) @binding(4) var<storage, read_write> grad_out_buf: array<f32>;
@group(0) @binding(5) var<storage, read_write> grad_in_buf: array<f32>;

@compute @workgroup_size(8, 8, 1)
fn max_pool_forward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let ox = gid.x;
    let oy = gid.y;
    let bc = gid.z;

    if (ox >= params.out_w || oy >= params.out_h || bc >= params.batch_size * params.channels) {
        return;
    }

    let in_base = bc * params.in_h * params.in_w;
    let start_y = oy * params.stride;
    let start_x = ox * params.stride;

    var best_val: f32 = -3.40282347e+38;
    var best_idx: u32 = in_base + start_y * params.in_w + start_x;

    for (var ky: u32 = 0u; ky < params.pool_size; ky = ky + 1u) {
        let iy = start_y + ky;
        for (var kx: u32 = 0u; kx < params.pool_size; kx = kx + 1u) {
            let ix = start_x + kx;
            let in_idx = in_base + iy * params.in_w + ix;
            let val = input_buf[in_idx];
            if (val > best_val) {
                best_val = val;
                best_idx = in_idx;
            }
        }
    }

    let out_idx = (bc * params.out_h + oy) * params.out_w + ox;
    out_buf[out_idx] = best_val;
    argmax_buf[out_idx] = best_idx;
}

@compute @workgroup_size(8, 8, 1)
fn max_pool_backward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let ix = gid.x;
    let iy = gid.y;
    let bc = gid.z;

    if (ix >= params.in_w || iy >= params.in_h || bc >= params.batch_size * params.channels) {
        return;
    }

    let in_idx = (bc * params.in_h + iy) * params.in_w + ix;
    let out_base = bc * params.out_h * params.out_w;

    // Range of output windows (oy, ox) that could contain (iy, ix):
    //   oy * stride <= iy < oy * stride + pool_size
    var oy_start: u32 = 0u;
    if (iy >= params.pool_size) {
        oy_start = (iy - params.pool_size) / params.stride + 1u;
    }
    let oy_end = min(params.out_h, iy / params.stride + 1u);

    var ox_start: u32 = 0u;
    if (ix >= params.pool_size) {
        ox_start = (ix - params.pool_size) / params.stride + 1u;
    }
    let ox_end = min(params.out_w, ix / params.stride + 1u);

    var sum: f32 = 0.0;
    for (var oy: u32 = oy_start; oy < oy_end; oy = oy + 1u) {
        for (var ox: u32 = ox_start; ox < ox_end; ox = ox + 1u) {
            let out_idx = out_base + oy * params.out_w + ox;
            if (argmax_buf[out_idx] == in_idx) {
                sum = sum + grad_out_buf[out_idx];
            }
        }
    }

    grad_in_buf[in_idx] = sum;
}

@compute @workgroup_size(64, 1, 1)
fn gap_forward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let bc = gid.x;
    let total = params.batch_size * params.channels;
    if (bc >= total) {
        return;
    }

    let area = params.in_h * params.in_w;
    let in_base = bc * area;

    var sum: f32 = 0.0;
    for (var i: u32 = 0u; i < area; i = i + 1u) {
        sum = sum + input_buf[in_base + i];
    }

    out_buf[bc] = sum / f32(area);
}

@compute @workgroup_size(8, 8, 1)
fn gap_backward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let ix = gid.x;
    let iy = gid.y;
    let bc = gid.z;

    if (ix >= params.in_w || iy >= params.in_h || bc >= params.batch_size * params.channels) {
        return;
    }

    let area = f32(params.in_h * params.in_w);
    let in_idx = (bc * params.in_h + iy) * params.in_w + ix;
    grad_in_buf[in_idx] = grad_out_buf[bc] / area;
}
"#;
```

### C. Rust State & Bind Group Setup (`core/gpu.rs`)

Add these alongside `GpuConvLayerState`:

```rust
struct GpuPoolLayerState {
    channels: usize,
    in_h: usize,
    in_w: usize,
    out_h: usize,
    out_w: usize,
    pool_size: usize,
    stride: usize,
    params_buf: wgpu::Buffer,
    out_buf: wgpu::Buffer,
    argmax_buf: wgpu::Buffer,
    grad_out_buf: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
}

struct GpuGapState {
    channels: usize,
    in_h: usize,
    in_w: usize,
    params_buf: wgpu::Buffer,
    out_buf: wgpu::Buffer,        // [batch_size * channels]
    grad_out_buf: wgpu::Buffer,   // [batch_size * channels]
    bind_group: wgpu::BindGroup,
}
```

When creating each layer in `GpuCnnTrainer::try_new` (pass `pool_layers: &[Option<MaxPool2DLayer>]` and `use_gap: bool`):

1. After creating `conv_state` for layer `idx`, if `pool_layers[idx]` is `Some(pool)`:
   * Compute `out_h = (cur_h - pool.pool_size) / pool.stride + 1`, `out_w = (cur_w - pool.pool_size) / pool.stride + 1`.
   * Create `out_buf` (`max_batch * cur_c * out_h * out_w * 4` bytes, `STORAGE | COPY_SRC`), `argmax_buf` (same byte size, `STORAGE`), and `grad_out_buf` (same byte size, `STORAGE | COPY_DST`).
   * Bind:
     * `binding(0)`: `pool.params_buf`
     * `binding(1)`: `conv_state.a_buf` (input from conv)
     * `binding(2)`: `pool.out_buf`
     * `binding(3)`: `pool.argmax_buf`
     * `binding(4)`: `pool.grad_out_buf`
     * `binding(5)`: `conv_state.grad_out_buf` (gradient written straight back into conv!)
   * Advance `cur_h = out_h; cur_w = out_w;` and set the next conv layer's `input_ref` to `&pool.out_buf` and its `grad_in_ref` to `&pool.grad_out_buf`.
2. After the loop, if `use_gap`:
   * Create `gap_state` with `out_buf` and `grad_out_buf` of size `max_batch * cur_c * 4` bytes.
   * Bind `binding(1)` to the last stage's output buffer (`pool.out_buf` or `conv.a_buf`), `binding(3)` to a 4-byte dummy `u32` buffer (unused by GAP), and `binding(5)` to the last stage's `grad_out_buf`.
   * Set `flat_size = cur_c;` (instead of `cur_c * cur_h * cur_w`).
3. Create pipelines with `immediate_size: 0` (matching your existing `core/gpu.rs` `wgpu` pipeline setup).

### D. Dispatching Forward & Backward Passes

**Forward (inside `run_conv_forward`):**

```rust
// After dispatching conv[idx].forward_pipeline:
if let Some(pool) = &layer.pool {
    let pool_params = PoolGpuParams {
        batch_size: batch_len as u32,
        channels: pool.channels as u32,
        in_h: pool.in_h as u32,
        in_w: pool.in_w as u32,
        out_h: pool.out_h as u32,
        out_w: pool.out_w as u32,
        pool_size: pool.pool_size as u32,
        stride: pool.stride as u32,
    };
    self.queue
        .write_buffer(&pool.params_buf, 0, bytemuck::bytes_of(&pool_params));

    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
        label: Some("max_pool_forward_pass"),
        timestamp_writes: None,
    });
    pass.set_pipeline(&self.max_pool_forward_pipeline);
    pass.set_bind_group(0, &pool.bind_group, &[]);
    pass.dispatch_workgroups(
        (pool.out_w as u32).div_ceil(8),
        (pool.out_h as u32).div_ceil(8),
        (batch_len * pool.channels) as u32,
    );
}

// After all conv+pool layers, if GAP is enabled:
if let Some(gap) = &self.gap {
    let gap_params = PoolGpuParams {
        batch_size: batch_len as u32,
        channels: gap.channels as u32,
        in_h: gap.in_h as u32,
        in_w: gap.in_w as u32,
        out_h: 1,
        out_w: 1,
        pool_size: 1,
        stride: 1,
    };
    self.queue
        .write_buffer(&gap.params_buf, 0, bytemuck::bytes_of(&gap_params));

    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
        label: Some("gap_forward_pass"),
        timestamp_writes: None,
    });
    pass.set_pipeline(&self.gap_forward_pipeline);
    pass.set_bind_group(0, &gap.bind_group, &[]);
    pass.dispatch_workgroups((batch_len * gap.channels).div_ceil(64) as u32, 1, 1);
}
```

Then read back `&self.gap.out_buf` (if `use_gap`) or the last `pool.out_buf` / `conv.a_buf` into `readback_staging_buf`.

**Backward (inside `train_minibatch`):**

1. Upload `conv_grad_flat` into `gap.grad_out_buf` (if `use_gap`), otherwise into the last `pool.grad_out_buf` / `conv.grad_out_buf`.
2. If `use_gap`, dispatch `gap_backward_pipeline`:
   ```rust
   pass.set_pipeline(&self.gap_backward_pipeline);
   pass.set_bind_group(0, &gap.bind_group, &[]);
   pass.dispatch_workgroups(
       (gap.in_w as u32).div_ceil(8),
       (gap.in_h as u32).div_ceil(8),
       (batch_len * gap.channels) as u32,
   );
   ```
3. Inside `for idx in (0..self.layers.len()).rev()`:
   * First, if `layer.pool` is `Some(pool)`, dispatch `max_pool_backward_pipeline` (writes directly into `layer.grad_out_buf`):
     ```rust
     pass.set_pipeline(&self.max_pool_backward_pipeline);
     pass.set_bind_group(0, &pool.bind_group, &[]);
     pass.dispatch_workgroups(
         (pool.in_w as u32).div_ceil(8),
         (pool.in_h as u32).div_ceil(8),
         (batch_len * pool.channels) as u32,
     );
     ```
   * Then run `conv2d_compute_delta`, `conv2d_backward_input` (if `idx > 0`), `conv2d_update_weights`, and `conv2d_update_biases` exactly as you already do.

### E. GPU Verification Test

Compare GPU forward outputs and weight updates against the CPU `MaxPool2DLayer` + `GlobalAvgPool2D` implementation from Section 3 on a tiny synthetic batch (e.g. `batch_size = 2`, `in = [3][8][8]`) and assert `|gpu - cpu| < 1e-4` (allowing for `f32` vs `f64`). Also test an overlapping pool (`pool_size = 2, stride = 1`) to verify the gather loop matches `+=`.

---

## 8. Other Fixes to Pair With Pooling

* **Fix per-sample dense mutation in `core/gpu.rs`:** In `train_minibatch`, dense layers currently update weights *inside* the per-sample loop while conv gradients accumulate across the whole batch. Accumulate dense weight/bias gradients across the batch and apply them once per mini-batch so every sample backpropagates through the same weights.
* **Pair pooling with augmentation & best-epoch checkpointing:** Pooling solves *local shift sensitivity*, **not** left-vs-right flipping or epoch-120 memorization. In `image_detection.rs`, add:
  1. Random horizontal flip (50% chance during training only)
  2. Small random shift/crop (±4 px) or mild brightness jitter
  3. Validation accuracy/loss check after each epoch, saving `out/image_weights.json` from the **best** validation epoch instead of the last epoch.
