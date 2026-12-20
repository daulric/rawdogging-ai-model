# Improving CNN Accuracy Beyond ~68%

## Baseline Result & Diagnosis

From `src/bin/image_detection.rs`:
- **Dataset:** 10,133 images (`cat` vs `dog`), 80/20 stratified split (2,028 held-out test images)
- **Input:** `64x64` RGB, scaled to `[0, 1]` (`* 1.0 / 255.0`)
- **Architecture:** `Conv2D(8) -> MaxPool(2x2) -> Conv2D(16) -> MaxPool(2x2) -> Conv2D(32) -> MaxPool(2x2) -> GlobalAvgPool2D -> Dense(32 -> 2, softmax)`
- **Training:** 120 epochs, batch size `16`, vanilla SGD with fixed `learning_rate = 0.01`
- **Observed Result:**
  - **Test Accuracy:** `1381/2028 (68.1%)`
  - **Overall Dataset Accuracy:** `6931/10133 (68.4%)`

### Key Takeaway
Because held-out test accuracy (**68.1%**) and overall accuracy (**68.4%**) are nearly identical, the model is **not overfitting**—it is **underfitting (capacity-limited)**. The network does not have enough representational capacity, optimization momentum, or input signal detail to separate harder cat/dog examples.

---

## Prioritized Improvements

### 1. Scale Up the CNN & Dense Head (Highest Impact)
The current `8 -> 16 -> 32` filter progression with a single `32 -> 2` linear classifier is very small for 10k natural images.

- **Widen and deepen the conv stack** in `src/bin/image_detection.rs`:
  - Example 4-block stack for `64x64` inputs (reduces spatial size `64 -> 32 -> 16 -> 8 -> 4` before `GlobalAvgPool2D`):
    - `Conv0`: `3 -> 16` (`k=3, s=1, p=1`, ReLU) + `MaxPool(2, 2)`
    - `Conv1`: `16 -> 32` (`k=3, s=1, p=1`, ReLU) + `MaxPool(2, 2)`
    - `Conv2`: `32 -> 64` (`k=3, s=1, p=1`, ReLU) + `MaxPool(2, 2)`
    - `Conv3`: `64 -> 128` (`k=3, s=1, p=1`, ReLU) + `MaxPool(2, 2)`
  - Or a wider 3-block stack (`32 -> 64 -> 128`) if keeping 3 pooling stages.
- **Add a hidden dense layer** before the softmax output:
  - `Layer::new(64, 128, Some(relu))` -> `Layer::new(num_classes, 64, Some(softmax))`
  - Gives the classifier non-linear decision boundaries over the pooled feature maps.

### 2. Add Learning Rate Decay (and Momentum / Adam)
`src/bin/image_detection.rs` currently uses a fixed `learning_rate = 0.01` with plain SGD for all 120 epochs.

- **Quick win — Cosine or Step LR Decay:**
  - Start with a slightly higher LR (e.g., `0.02–0.03`) so early epochs make fast progress, then decay smoothly down to `0.001` by the final epoch so weights settle cleanly into a sharper minimum.
  - Example cosine schedule per epoch:
    ```rust
    let progress = epoch as f64 / epochs as f64;
    let lr = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + (std::f64::consts::PI * progress).cos());
    ```
- **Bigger upgrade — Optimizer state (Momentum or Adam):**
  - Adding SGD with momentum (`beta = 0.9`) or Adam in `core/gpu/cnn.rs` and `core/run/dense.rs` dramatically speeds up convergence and avoids oscillating in narrow loss valleys.

### 3. Training Data Augmentation
Currently `decode_image_batch` only decodes and resizes images. Once you scale up the model's capacity, augmentation prevents it from memorizing the ~8,100 training images.

- **Random Horizontal Flip (50% chance):** Cats and dogs remain cats and dogs when mirrored left-to-right.
- **Light Brightness / Contrast Jitter:** Small random scaling/offset on pixel values improves robustness to lighting differences.
- **Important:** Only apply augmentation to `train_entries`, never to `test_entries` or evaluation passes.

### 4. Center Inputs & Use He Initialization for ReLU
- **Center pixel inputs to `[-1.0, 1.0]`** instead of `[0.0, 1.0]`:
  - In `image_to_tensor3d` (`src/bin/image_detection.rs`), replace `* (1.0 / 255.0)` with `(val / 127.5) - 1.0`. Zero-centered inputs produce better-conditioned gradients in the first `Conv2DLayer`.
- **He Initialization in `core/neuron.rs`:**
  - `Neuron::new` currently initializes weights uniformly in `[-1 / sqrt(size), 1 / sqrt(size)]`.
  - For `ReLU` layers (especially 4+ conv layers deep), He scaling (`sqrt(2.0 / size)`) prevents activation variance from shrinking across layers.

### 5. Increase Input Resolution (Pair With a Larger CNN, Not Alone)
- `IMG_WIDTH = 64`, `IMG_HEIGHT = 64` blurs fine details (ears, whiskers, snouts, fur patterns).
- Increasing to `96x96` or `128x128` gives the convolutional filters much clearer texture and edge information at the cost of ~2.25x–4x more compute per batch.
- **Why resolution alone isn't enough:** `GlobalAvgPool2D` collapses the entire spatial map into one number per final conv channel (`32` numbers in the baseline `8 -> 16 -> 32` network) regardless of whether the input is `64x64` or `128x128`. With only 3 conv layers, larger inputs also make `3x3` kernels cover a smaller fraction of the object while slowing training ~4x. Scale up the conv channels + LR decay **first**, then bump resolution so the network has enough capacity to use the extra detail.

### 6. Longer-Term Architectural Additions
Once the steps above are in place, further gains typically come from:
- **Batch Normalization** after Conv2D layers (stabilizes deeper networks and allows higher learning rates).
- **Dropout** on the hidden dense layer (reduces overfitting if train accuracy climbs much higher than test accuracy).
- **Residual (Skip) Connections** if going deeper than 5–6 conv layers.

---

## Applicability Across Other Labelled Datasets

These improvements are general-purpose and apply to any labelled image dataset plugged into `src/bin/image_detection.rs` (which builds `num_classes` and one-hot targets dynamically from `classes`), with a few dataset-specific caveats:
- **Horizontal flip augmentation:** Safe for most natural photo datasets (animals, objects, scenes), **but skip it** if left/right orientation changes the label (e.g., characters/digits like `b` vs `d`, directional arrows, or left/right medical scans).
- **Many classes (`10+` or `100+`):** Increase the final conv channels (e.g., `256`) and hidden dense width proportionally.
- **Aspect ratio:** `image_to_tensor3d` uses `resize_exact`, which squashes non-square images; if exact proportions matter, center-crop or pad to square before resizing.

---

## Suggested Experiment Order

Run one change (or small group) at a time and record the held-out test accuracy:

1. **Architecture + LR Schedule + `[-1, 1]` Inputs:**
   - `16 -> 32 -> 64 -> 128` conv stack + `Dense(128 -> 64 -> 2)` + cosine LR decay (`0.025 -> 0.001`) + `[-1, 1]` normalization.
2. **Add Data Augmentation:**
   - Random horizontal flip + slight brightness jitter on training batches.
3. **He Initialization + Higher Resolution (`96x96` or `128x128`):**
   - Update `Neuron::new` scale for ReLU and bump `IMG_WIDTH`/`IMG_HEIGHT`.
4. **Optimizer Upgrade (Momentum / Adam):**
   - Add velocity/moment buffers to `GpuCnnTrainer` and `core/run/dense.rs`.
