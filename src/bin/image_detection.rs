use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::thread;
use image::imageops::FilterType;
use image::GenericImageView;
use rand::seq::SliceRandom;
use rand::Rng;

use rawdogging_ai_model::aggregation::get_data_set::save_to_file;
use rawdogging_ai_model::core::activation::{relu, softmax};
use rawdogging_ai_model::core::gpu::GpuCnnTrainer;
use rawdogging_ai_model::core::layers::dense_layer::Layer;
use rawdogging_ai_model::core::layers::convolutional_layer::{Conv2DLayer, Tensor3D};
use rawdogging_ai_model::core::layers::pooling_layer::{GlobalAvgPool2D, MaxPool2DLayer};
use rawdogging_ai_model::core::run::{
    count_cnn_parameters, export_cnn_weights, forward_cnn_pooled, train_cnn_batch_pooled,
    ImageSample,
};

const IMG_WIDTH: u32 = 128;
const IMG_HEIGHT: u32 = 128;
const IN_CHANNELS: usize = 3;
const BATCH_SIZE: usize = 16;
const INV_255: f64 = 1.0 / 255.0;

// Lightweight index entry so we don't hold decoded image tensors in RAM
#[derive(Clone)]
struct ImageEntry {
    file_path: String,
    label: String,
    class_idx: usize,
}

pub fn image_to_tensor3d(path: &str, width: u32, height: u32, in_channels: usize) -> Result<Tensor3D, Box<dyn std::error::Error>> {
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

fn collect_files_recursive(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };

    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_files_recursive(&path, out);
        } else if path.is_file() {
            out.push(path);
        }
    }
}

/// Indexes image paths and labels using a fast header-only dimension check.
fn index_image_dataset(classes: &[(&str, &str)]) -> Vec<ImageEntry> {
    let mut entries = Vec::new();

    for (class_idx, (label, folder)) in classes.iter().enumerate() {
        let mut files = Vec::new();
        collect_files_recursive(Path::new(folder), &mut files);

        for path in files {
            if let Some(path_str) = path.to_str() {
                if image::image_dimensions(&path).is_ok() {
                    entries.push(ImageEntry {
                        file_path: path_str.to_string(),
                        label: (*label).to_string(),
                        class_idx,
                    });
                }
            }
        }
    }

    entries
}

/// Decodes and resizes a single batch of images in parallel across cpu cores.
fn decode_image_batch<'a>(batch: &'a [ImageEntry], width: u32, height: u32, in_channels: usize) -> Vec<(&'a ImageEntry, Tensor3D)> {
    if batch.is_empty() {
        return Vec::new();
    }

    let workers = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(batch.len())
        .max(1);
    let chunk_size = batch.len().div_ceil(workers);

    thread::scope(|s| {
        let handles: Vec<_> = batch
            .chunks(chunk_size)
            .map(|chunk| {
                s.spawn(move || {
                    chunk
                        .iter()
                        .filter_map(|entry| {
                            image_to_tensor3d(&entry.file_path, width, height, in_channels)
                                .ok()
                                .map(|tensor| (entry, tensor))
                        })
                        .collect::<Vec<_>>()
                })
            })
            .collect();

        let mut decoded = Vec::with_capacity(batch.len());
        for handle in handles {
            if let Ok(part) = handle.join() {
                decoded.extend(part);
            }
        }
        decoded
    })
}

fn augment_tensor3d(tensor: &mut Tensor3D, rng: &mut impl Rng) {
    if rng.random_bool(0.5) {
        for channel in tensor.iter_mut() {
            for row in channel.iter_mut() {
                row.reverse();
            }
        }
    }

    let contrast = rng.random_range(0.9..=1.1);
    let brightness = rng.random_range(-0.08..=0.08);
    for channel in tensor.iter_mut() {
        for row in channel.iter_mut() {
            for val in row.iter_mut() {
                *val = ((*val - 0.5) * contrast + 0.5 + brightness).clamp(0.0, 1.0);
            }
        }
    }
}

fn build_one_hot_targets(num_classes: usize) -> Vec<Vec<f64>> {
    (0..num_classes)
        .map(|class_idx| {
            (0..num_classes)
                .map(|i| if i == class_idx { 1.0 } else { 0.0 })
                .collect()
        })
        .collect()
}

fn detect_image_cnn(conv_layers: &mut [Conv2DLayer], pool_layers: &mut [Option<MaxPool2DLayer>], gap: Option<&mut GlobalAvgPool2D>, dense_layers: &mut [Layer], input: &Tensor3D, class_names: &[&str]) -> Result<(String, f64), &'static str> {
    let output = forward_cnn_pooled(conv_layers, pool_layers, gap, dense_layers, input)?;
    let (best_idx, best_prob) = output
        .iter()
        .enumerate()
        .map(|(i, row)| (i, row.first().copied().unwrap_or(0.0)))
        .fold((0, f64::NEG_INFINITY), |best, curr| {
            if curr.1 > best.1 { curr } else { best }
        });

    return Ok((class_names[best_idx].to_string(), best_prob))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("Indexing image dataset...");

    // 1. Define your class names and folder paths
    let classes: [(&str, &str); 2] = [
        ("cat", "./data/cats"),
        ("dog", "./data/dogs"),
    ];
    let class_names: Vec<&str> = classes.iter().map(|(name, _)| *name).collect();
    let num_classes = classes.len();
    let targets = build_one_hot_targets(num_classes);

    let all_entries = index_image_dataset(&classes);
    if all_entries.is_empty() {
        return Err("No valid images found! Check your folder paths in `classes`.".into());
    }
    println!(
        "Indexed {} images across {} classes (streaming in batches of {} at {}x{}).",
        all_entries.len(),
        num_classes,
        BATCH_SIZE,
        IMG_WIDTH,
        IMG_HEIGHT
    );

    // 2. Split 80% for training and 20% for held-out testing (stratified by class)
    let mut rng = rand::rng();
    let mut train_entries: Vec<ImageEntry> = Vec::new();
    let mut test_entries: Vec<ImageEntry> = Vec::new();

    for (class_idx, (class_name, _)) in classes.iter().enumerate() {
        let mut class_items: Vec<ImageEntry> = all_entries
            .iter()
            .filter(|item| item.class_idx == class_idx)
            .cloned()
            .collect();
        class_items.shuffle(&mut rng);
        let split_idx = ((class_items.len() as f64) * 0.8).floor() as usize;
        let clamped_split = split_idx.clamp(1, class_items.len().saturating_sub(1));
        let (train_slice, test_slice) = class_items.split_at(clamped_split);
        train_entries.extend_from_slice(train_slice);
        test_entries.extend_from_slice(test_slice);
        println!(
            "Class '{}' (idx {}): {} total ({} train, {} test)",
            class_name,
            class_idx,
            class_items.len(),
            train_slice.len(),
            test_slice.len()
        );
    }

    // 3. Build CNN:
   
    let mut conv_layers = vec![
        Conv2DLayer::new(16, IN_CHANNELS, 3, 1, 1, Some(relu))?,
        Conv2DLayer::new(32, 16, 3, 1, 1, Some(relu))?,
        Conv2DLayer::new(64, 32, 3, 1, 1, Some(relu))?,
        Conv2DLayer::new(128, 64, 3, 1, 1, Some(relu))?,
    ];

    let mut pool_layers = vec![
        Some(MaxPool2DLayer::new(2, 2)?),
        Some(MaxPool2DLayer::new(2, 2)?),
        Some(MaxPool2DLayer::new(2, 2)?),
        Some(MaxPool2DLayer::new(2, 2)?),
    ];

    let mut gap = Some(GlobalAvgPool2D::new());

    let mut dense_layers = vec![
        // GAP emits one feature per final convolution channel (128 here).
        Layer::new(128, 128, Some(relu))?,
        Layer::new(64, 128, Some(relu))?,
        Layer::new(num_classes, 64, Some(softmax))?,
    ];

    let params = count_cnn_parameters(&mut conv_layers, &mut dense_layers);
    println!("CNN parameters: {}", params.total_params);

    let gpu_trainer = GpuCnnTrainer::try_new_pooled_full_gpu(
        &conv_layers,
        &pool_layers,
        gap.is_some(),
        &dense_layers,
        IN_CHANNELS,
        IMG_HEIGHT as usize,
        IMG_WIDTH as usize,
        BATCH_SIZE,
    );
    if gpu_trainer.is_none() {
        println!("No suitable GPU found; falling back to CPU for Conv2D + pooling.");
    }

    // 4. Stream batches into the model for training
    let epochs = 100;
    let lr_max = 0.025;
    let lr_min = 0.001;
    let log_every = 1;
    let total_batches = train_entries.len().div_ceil(BATCH_SIZE);
    let progress_every = 25usize;
    println!(
        "Training CNN on {} samples (batch size: {}, {} batches/epoch)...",
        train_entries.len(),
        BATCH_SIZE,
        total_batches
    );

    for epoch in 0..epochs {
        let progress = if epochs <= 1 {
            1.0
        } else {
            epoch as f64 / (epochs - 1) as f64
        };
        let learning_rate =
            lr_min + 0.5 * (lr_max - lr_min) * (1.0 + (std::f64::consts::PI * progress).cos());

        train_entries.shuffle(&mut rng);
        let mut epoch_loss = 0.0;
        let mut epoch_samples = 0usize;

        for (batch_idx, batch_entries) in train_entries.chunks(BATCH_SIZE).enumerate() {
            let decoded_batch = decode_image_batch(batch_entries, IMG_WIDTH, IMG_HEIGHT, IN_CHANNELS);
            let batch_samples: Vec<ImageSample> = decoded_batch
                .into_iter()
                .map(|(entry, mut input)| {
                    augment_tensor3d(&mut input, &mut rng);
                    ImageSample {
                        input,
                        target: targets[entry.class_idx].iter().map(|&t| vec![t]).collect(),
                    }
                })
                .collect();

            let stats = if let Some(gpu) = &gpu_trainer {
                gpu.train_minibatch_full_gpu(&batch_samples, learning_rate)?
            } else {
                train_cnn_batch_pooled(
                    &mut conv_layers,
                    &mut pool_layers,
                    gap.as_mut(),
                    &mut dense_layers,
                    &batch_samples,
                    learning_rate,
                )?
            };
            epoch_loss += stats.total_loss;
            epoch_samples += stats.sample_count;

            let batch_num = batch_idx + 1;
            if batch_num == 1 || batch_num % progress_every == 0 || batch_num == total_batches {
                println!(
                    "  Epoch {}/{} | Batch {}/{} ({}/{} samples) | Running Loss: {:.4}",
                    epoch + 1,
                    epochs,
                    batch_num,
                    total_batches,
                    epoch_samples,
                    train_entries.len(),
                    epoch_loss / epoch_samples.max(1) as f64
                );
                let _ = io::stdout().flush();
            }
        }

        if log_every > 0 && epoch % log_every == 0 && epoch_samples > 0 {
            println!(
                "Epoch {}/{}, LR: {:.5}, Loss: {:.6}",
                epoch + 1,
                epochs,
                learning_rate,
                epoch_loss / epoch_samples as f64
            );
        }
    }

    if let Some(gpu) = &gpu_trainer {
        gpu.sync_weights_to_conv_layers(&mut conv_layers);
    }

    // 5. Stream evaluation on held-out test set and full dataset
    println!("\n--- Held-out Test Set Results ({} images) ---", test_entries.len());
    let mut test_correct = 0usize;
    let mut test_total = 0usize;
    for batch_entries in test_entries.chunks(BATCH_SIZE) {
        let decoded_batch = decode_image_batch(batch_entries, IMG_WIDTH, IMG_HEIGHT, IN_CHANNELS);
        for (entry, input) in &decoded_batch {
            let (predicted_label, confidence) = detect_image_cnn(
                &mut conv_layers,
                &mut pool_layers,
                gap.as_mut(),
                &mut dense_layers,
                input,
                &class_names,
            )?;
            let is_match = predicted_label == entry.label;
            if is_match {
                test_correct += 1;
            }
            test_total += 1;
            println!(
                "[{}] {} -> Detected: {} ({:.1}% confidence) | Actual: {}",
                if is_match { "OK" } else { "MISS" },
                entry.file_path,
                predicted_label,
                confidence * 100.0,
                entry.label
            );
        }
    }
    println!(
        "\nTest Accuracy: {}/{} ({:.1}%)",
        test_correct,
        test_total,
        if test_total == 0 {
            0.0
        } else {
            (test_correct as f64 / test_total as f64) * 100.0
        }
    );

    let mut all_correct = 0usize;
    let mut all_total = 0usize;
    for batch_entries in all_entries.chunks(BATCH_SIZE) {
        let decoded_batch = decode_image_batch(batch_entries, IMG_WIDTH, IMG_HEIGHT, IN_CHANNELS);
        for (entry, input) in &decoded_batch {
            let (predicted_label, _) = detect_image_cnn(
                &mut conv_layers,
                &mut pool_layers,
                gap.as_mut(),
                &mut dense_layers,
                input,
                &class_names,
            )?;
            if predicted_label == entry.label {
                all_correct += 1;
            }
            all_total += 1;
        }
    }
    println!(
        "Overall Dataset Accuracy: {}/{} ({:.1}%)",
        all_correct,
        all_total,
        if all_total == 0 {
            0.0
        } else {
            (all_correct as f64 / all_total as f64) * 100.0
        }
    );

    // 6. Save full CNN weights (conv filters + dense layers) to `out/image_weights.json`
    let exported_weights = export_cnn_weights(&mut conv_layers, &mut dense_layers);
    let weights_json = serde_json::to_string_pretty(&exported_weights)?;
    save_to_file("image_weights", "json", &weights_json)?;

    Ok(())
}
