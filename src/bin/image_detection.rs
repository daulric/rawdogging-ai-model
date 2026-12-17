use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::thread;
use image::imageops::FilterType;
use image::GenericImageView;
use rand::seq::SliceRandom;

use rawdogging_ai_model::aggregation::get_data_set::save_to_file;
use rawdogging_ai_model::core::activation::{relu, softmax};
use rawdogging_ai_model::core::gpu::GpuLayer0Trainer;
use rawdogging_ai_model::core::layer::Layer;
use rawdogging_ai_model::core::run::{
    export_model_weights, forward_pass_flat, train_minibatch_flat, FlatSample,
};

const IMG_WIDTH: u32 = 640;
const IMG_HEIGHT: u32 = 640;
const BATCH_SIZE: usize = 16;
const INV_255: f64 = 1.0 / 255.0;

// Lightweight index entry so we don't hold decoded 640x640 image matrices in RAM
#[derive(Clone)]
struct ImageEntry {
    file_path: String,
    label: String,
    class_idx: usize,
}

pub fn image_to_flat_vec(path: &str, width: u32, height: u32) -> Result<Vec<f64>, image::ImageError> {
    let img = image::open(path)?;
    let resized = if img.dimensions() == (width, height) {
        img
    } else {
        img.resize_exact(width, height, FilterType::Triangle)
    };
    let raw = resized.to_luma8().into_raw();

    Ok(raw.into_iter().map(|pixel| pixel as f64 * INV_255).collect())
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
fn decode_image_batch<'a>(batch: &'a [ImageEntry], width: u32, height: u32) -> Vec<(&'a ImageEntry, Vec<f64>)> {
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
                            image_to_flat_vec(&entry.file_path, width, height)
                                .ok()
                                .map(|pixels| (entry, pixels))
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

fn build_one_hot_targets(num_classes: usize) -> Vec<Vec<f64>> {
    (0..num_classes)
        .map(|class_idx| {
            (0..num_classes)
                .map(|i| if i == class_idx { 1.0 } else { 0.0 })
                .collect()
        })
        .collect()
}

fn detect_image(layers: &mut [Layer], input: &[f64], class_names: &[&str]) -> (String, f64) {
    let output = forward_pass_flat(layers, input);

    let mut best_idx = 0;
    let mut best_prob = f64::NEG_INFINITY;

    for (i, row) in output.iter().enumerate() {
        let prob = row.first().copied().unwrap_or(0.0);
        if prob > best_prob {
            best_prob = prob;
            best_idx = i;
        }
    }

    (class_names[best_idx].to_string(), best_prob)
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

    // 3. Build the neural network (640 * 640 = 409600 inputs -> 64 -> 32 -> num_classes)
    let input_size = (IMG_WIDTH * IMG_HEIGHT) as usize;

    let mut layer_1 = Layer::new(64, input_size, Some(relu))?;
    let w1 = layer_1.generate_random_weights(Some(0.04));
    let b1 = layer_1.generate_random_biases(0.01);
    layer_1.set_weights(w1)?;
    layer_1.set_biases(b1)?;

    let mut layer_2 = Layer::new(32, 64, Some(relu))?;
    let w2 = layer_2.generate_random_weights(Some(0.15));
    let b2 = layer_2.generate_random_biases(0.01);
    layer_2.set_weights(w2)?;
    layer_2.set_biases(b2)?;

    let mut final_layer = Layer::new(num_classes, 32, Some(softmax))?;
    let wf = final_layer.generate_random_weights(Some(0.15));
    let bf = final_layer.generate_random_biases(0.01);
    final_layer.set_weights(wf)?;
    final_layer.set_biases(bf)?;

    let mut layers = vec![layer_1, layer_2, final_layer];
    let gpu_trainer = GpuLayer0Trainer::try_new(&layers[0], BATCH_SIZE);
    if gpu_trainer.is_none() {
        println!("No suitable GPU found; falling back to parallel CPU.");
    }

    // 4. Stream batches into the model for training
    let epochs = 120;
    let learning_rate = 0.01;
    let log_every = 1;
    let total_batches = train_entries.len().div_ceil(BATCH_SIZE);
    let progress_every = 25usize;
    println!(
        "Training model on {} samples (batch size: {}, {} batches/epoch)...",
        train_entries.len(),
        BATCH_SIZE,
        total_batches
    );

    for epoch in 0..epochs {
        train_entries.shuffle(&mut rng);
        let mut epoch_loss = 0.0;
        let mut epoch_samples = 0usize;

        for (batch_idx, batch_entries) in train_entries.chunks(BATCH_SIZE).enumerate() {
            let decoded_batch = decode_image_batch(batch_entries, IMG_WIDTH, IMG_HEIGHT);
            let batch_samples: Vec<FlatSample> = decoded_batch
                .into_iter()
                .map(|(entry, input)| FlatSample {
                    input,
                    target: targets[entry.class_idx].clone(),
                })
                .collect();

            let stats = if let Some(gpu) = &gpu_trainer {
                gpu.train_minibatch(&mut layers, &batch_samples, learning_rate)?
            } else {
                train_minibatch_flat(&mut layers, &batch_samples, learning_rate)?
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
                "Epoch {}/{}, Loss: {:.6}",
                epoch + 1,
                epochs,
                epoch_loss / epoch_samples as f64
            );
        }
    }

    if let Some(gpu) = &gpu_trainer {
        gpu.sync_weights_to_layer(&mut layers[0]);
    }

    // 5. Stream evaluation on held-out test set and full dataset
    println!("\n--- Held-out Test Set Results ({} images) ---", test_entries.len());
    let mut test_correct = 0usize;
    let mut test_total = 0usize;
    for batch_entries in test_entries.chunks(BATCH_SIZE) {
        let decoded_batch = decode_image_batch(batch_entries, IMG_WIDTH, IMG_HEIGHT);
        for (entry, input) in &decoded_batch {
            let (predicted_label, confidence) = detect_image(&mut layers, input, &class_names);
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
        let decoded_batch = decode_image_batch(batch_entries, IMG_WIDTH, IMG_HEIGHT);
        for (entry, input) in &decoded_batch {
            let (predicted_label, _) = detect_image(&mut layers, input, &class_names);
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

    // 6. Save trained weights to `out/image_weights.json`
    let exported_weights = export_model_weights(&mut layers);
    let weights_json = serde_json::to_string_pretty(&exported_weights)?;
    save_to_file("image_weights", "json", &weights_json)?;

    Ok(())
}
