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
use rawdogging_ai_model::core::layers::convolutional_layer::{Conv2DLayer, Tensor3D};
use rawdogging_ai_model::core::layers::dense_layer::Layer;
use rawdogging_ai_model::core::layers::pooling_layer::{GlobalAvgPool2D, MaxPool2DLayer};
use rawdogging_ai_model::core::run::{
    count_cnn_parameters, export_cnn_weights, forward_cnn_pooled, train_cnn_batch_pooled,
    ImageSample,
};

const IMG_WIDTH: u32 = 128;
const IMG_HEIGHT: u32 = 128;
const IN_CHANNELS: usize = 3;
const BATCH_SIZE: usize = 16;
const MAX_DATASET_IMAGES: usize = 10_000;
const INV_255: f64 = 1.0 / 255.0;
const CLASSES: &[u8] = b"1234567890ABCDEFGHIJKLMNOPQRSTUVWXYZ";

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

fn index_asl_dataset(root: &Path, class_names: &[String]) -> Vec<ImageEntry> {
    let mut entries = Vec::new();

    for (class_idx, label) in class_names.iter().enumerate() {
        let dir = root.join(label);
        let mut files = Vec::new();
        collect_files_recursive(&dir, &mut files);

        for path in files {
            if let Some(path_str) = path.to_str() {
                entries.push(ImageEntry {
                    file_path: path_str.to_string(),
                    label: label.clone(),
                    class_idx,
                });
            }
        }
    }

    entries
}

fn decode_image_batch<'a>(batch: &'a [ImageEntry], width: u32, height: u32, in_channels: usize) -> (Vec<(&'a ImageEntry, Tensor3D)>, usize) {
    if batch.is_empty() {
        return (Vec::new(), 0);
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
                    let mut local = Vec::with_capacity(chunk.len());
                    let mut failed = 0usize;
                    for entry in chunk {
                        match image_to_tensor3d(&entry.file_path, width, height, in_channels) {
                            Ok(tensor) => local.push((entry, tensor)),
                            Err(err) => {
                                failed += 1;
                                eprintln!("WARN decode failed for {}: {err}", entry.file_path);
                            }
                        }
                    }
                    (local, failed)
                })
            })
            .collect();

        let mut decoded = Vec::with_capacity(batch.len());
        let mut total_failed = 0usize;
        for handle in handles {
            if let Ok((part, failed)) = handle.join() {
                decoded.extend(part);
                total_failed += failed;
            }
        }
        (decoded, total_failed)
    })
}

fn augment_tensor3d(tensor: &mut Tensor3D, rng: &mut impl Rng, allow_hflip: bool) {
    if allow_hflip && rng.random_bool(0.5) {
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

fn detect_image_cnn(conv_layers: &mut [Conv2DLayer], pool_layers: &mut [Option<MaxPool2DLayer>], gap: Option<&mut GlobalAvgPool2D>, dense_layers: &mut [Layer], input: &Tensor3D, class_names: &[String]) -> Result<(String, f64), &'static str> {
    let output = forward_cnn_pooled(conv_layers, pool_layers, gap, dense_layers, input)?;
    let (best_idx, best_prob) = output
        .iter()
        .enumerate()
        .map(|(i, row)| (i, row.first().copied().unwrap_or(0.0)))
        .fold((0, f64::NEG_INFINITY), |best, curr| {
            if curr.1 > best.1 { curr } else { best }
        });

    Ok((class_names[best_idx].clone(), best_prob))
}

fn evaluate_test_set(test_entries: &[ImageEntry], conv_layers: &mut [Conv2DLayer], pool_layers: &mut [Option<MaxPool2DLayer>], gap: &mut Option<GlobalAvgPool2D>, dense_layers: &mut [Layer], class_names: &[String], verbose: bool) -> Result<(usize, usize, f64), Box<dyn std::error::Error>> {
    let mut test_correct = 0usize;
    let mut test_total = 0usize;
    let mut failed_total = 0usize;

    for batch_entries in test_entries.chunks(BATCH_SIZE) {
        let (mut decoded_batch, failed) =
            decode_image_batch(batch_entries, IMG_WIDTH, IMG_HEIGHT, IN_CHANNELS);
        failed_total += failed;

        for (entry, input) in &mut decoded_batch {
            normalize(input);

            let (predicted_label, confidence) = detect_image_cnn(
                conv_layers,
                pool_layers,
                gap.as_mut(),
                dense_layers,
                input,
                class_names,
            )
            .map_err(|e| -> Box<dyn std::error::Error> { e.into() })?;
            let is_match = predicted_label == entry.label;
            if is_match {
                test_correct += 1;
            }
            test_total += 1;

            if verbose {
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
    }

    if failed_total > 0 {
        eprintln!("WARN test set had {failed_total} failed image decodes.");
    }

    let accuracy = if test_total == 0 {
        0.0
    } else {
        (test_correct as f64 / test_total as f64) * 100.0
    };

    Ok((test_correct, test_total, accuracy))
}

fn normalize(tensor: &mut Tensor3D) {
    for val in tensor.iter_mut().flatten().flatten() {
        *val = (*val - 0.5) * 4.0;
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("Indexing ASL dataset...");

    let root = Path::new("./data/asl_alphabet");
    let class_names: Vec<String> = CLASSES.iter().map(|&b| (b as char).to_string()).collect();
    let num_classes = class_names.len();
    let targets = build_one_hot_targets(num_classes);

    let all_entries = index_asl_dataset(root, &class_names);
    if all_entries.is_empty() {
        return Err(
            "No valid ASL images found! Check ./data/asl_alphabet.".into(),
        );
    }

    // Sample evenly across classes so the 10k cap preserves class balance.
    let mut rng = rand::rng();
    let sample_limit = all_entries.len().min(MAX_DATASET_IMAGES);
    let per_class = sample_limit / num_classes;
    let extra_classes = sample_limit % num_classes;
    let mut sampled_entries = Vec::with_capacity(sample_limit);
    for class_idx in 0..num_classes {
        let mut class_items: Vec<ImageEntry> = all_entries
            .iter()
            .filter(|item| item.class_idx == class_idx)
            .cloned()
            .collect();
        class_items.shuffle(&mut rng);
        let take = per_class + usize::from(class_idx < extra_classes);
        sampled_entries.extend(class_items.into_iter().take(take));
    }
    sampled_entries.shuffle(&mut rng);
    println!(
        "Indexed {} images across {} classes (streaming in batches of {} at {}x{}).",
        sampled_entries.len(),
        num_classes,
        BATCH_SIZE,
        IMG_WIDTH,
        IMG_HEIGHT
    );

    let mut train_entries: Vec<ImageEntry> = Vec::new();
    let mut test_entries: Vec<ImageEntry> = Vec::new();

    for (class_idx, class_name) in class_names.iter().enumerate() {
        let mut class_items: Vec<ImageEntry> = sampled_entries
            .iter()
            .filter(|item| item.class_idx == class_idx)
            .cloned()
            .collect();

        if class_items.len() < 2 {
            return Err(format!(
                "Class '{class_name}' needs at least 2 images for train/test split (found {}).",
                class_items.len()
            )
            .into());
        }

        class_items.shuffle(&mut rng);
        let split_idx = ((class_items.len() as f64) * 0.8).floor() as usize;
        let clamped_split = split_idx.clamp(1, class_items.len() - 1);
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

    let epochs = 100;
    let lr_max = 0.015;
    let lr_min = 0.0005;
    let log_every = 1;
    let total_batches = train_entries.len().div_ceil(BATCH_SIZE);
    let progress_every = 50usize;
    println!(
        "Training CNN on {} samples (batch size: {}, {} batches/epoch)...",
        train_entries.len(),
        BATCH_SIZE,
        total_batches
    );

    let mut best_accuracy = -1.0f64;
    let mut best_weights_json: Option<String> = None;

    for epoch in 0..epochs {
        let progress = if epochs <= 1 {
            1.0
        } else {
            epoch as f64 / (epochs - 1) as f64
        };
        let learning_rate =
            lr_min + 0.5 * (lr_max - lr_min) * (1.0 + (std::f64::consts::PI * progress).cos());

        train_entries.shuffle(&mut rng);
        train_entries.truncate(64);
        test_entries.truncate(64);

        let mut epoch_loss = 0.0;
        let mut epoch_samples = 0usize;
        let mut epoch_failed_decodes = 0usize;

        for (batch_idx, batch_entries) in train_entries.chunks(BATCH_SIZE).enumerate() {
            let (decoded_batch, failed) =
                decode_image_batch(batch_entries, IMG_WIDTH, IMG_HEIGHT, IN_CHANNELS);
            epoch_failed_decodes += failed;

            let batch_samples: Vec<ImageSample> = decoded_batch
                .into_iter()
                .map(|(entry, mut input)| {
                    augment_tensor3d(&mut input, &mut rng, false);
                    normalize(&mut input);
                    ImageSample {
                        input,
                        target: targets[entry.class_idx].iter().map(|&t| vec![t]).collect(),
                    }
                })
                .collect();

            if batch_samples.is_empty() {
                continue;
            }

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

        if epoch_failed_decodes > 0 {
            eprintln!(
                "WARN epoch {} had {epoch_failed_decodes} failed image decodes.",
                epoch + 1
            );
        }

        if let Some(gpu) = &gpu_trainer {
            gpu.sync_all_weights(&mut conv_layers, &mut dense_layers);
        }

        let (test_correct, test_total, test_accuracy) = evaluate_test_set(
            &test_entries,
            &mut conv_layers,
            &mut pool_layers,
            &mut gap,
            &mut dense_layers,
            &class_names,
            false,
        )?;

        if test_accuracy > best_accuracy {
            best_accuracy = test_accuracy;
            let exported_weights = export_cnn_weights(&mut conv_layers, &mut dense_layers);
            best_weights_json = Some(serde_json::to_string_pretty(&exported_weights)?);
        }

        if log_every > 0 && epoch % log_every == 0 && epoch_samples > 0 {
            println!(
                "Epoch {}/{}, LR: {:.5}, Loss: {:.6}, Test Acc: {}/{} ({:.1}%)",
                epoch + 1,
                epochs,
                learning_rate,
                epoch_loss / epoch_samples as f64,
                test_correct,
                test_total,
                test_accuracy
            );
        }
    }

    println!(
        "\n--- Held-out Test Set Results ({} images) ---",
        test_entries.len()
    );
    let (test_correct, test_total, test_accuracy) = evaluate_test_set(
        &test_entries,
        &mut conv_layers,
        &mut pool_layers,
        &mut gap,
        &mut dense_layers,
        &class_names,
        true,
    )?;
    println!(
        "\nFinal Test Accuracy: {}/{} ({:.1}%) | Best Checkpoint Accuracy: {:.1}%",
        test_correct, test_total, test_accuracy, best_accuracy
    );

    let weights_json = match best_weights_json {
        Some(json) => json,
        None => {
            let exported_weights = export_cnn_weights(&mut conv_layers, &mut dense_layers);
            serde_json::to_string_pretty(&exported_weights)?
        }
    };
    save_to_file("asl_weights", "json", &weights_json)?;

    fs::create_dir_all("./out")?;
    fs::write(
        "./out/asl_labels.json",
        serde_json::to_vec_pretty(&class_names)?,
    )?;
    println!("Saved ASL weights and labels.");

    Ok(())
}