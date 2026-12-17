use std::fs;
use std::path::{Path, PathBuf};
use image::imageops::FilterType;
use rand::seq::SliceRandom;

use rawdogging_ai_model::aggregation::get_data_set::save_to_file;
use rawdogging_ai_model::core::activation::{relu, softmax};
use rawdogging_ai_model::core::layer::Layer;
use rawdogging_ai_model::core::matrix::Matrix;
use rawdogging_ai_model::core::run::{
    forward_pass, train, TrainOptions, TrainingSample,
};

const IMG_WIDTH: u32 = 640;
const IMG_HEIGHT: u32 = 640;

// Keep track of each sample alongside its file path so we can print what each test image is
#[derive(Clone)]
struct LabeledImage {
    file_path: String,
    label: String,
    sample: TrainingSample,
}

pub fn image_to_matrix(path: &str, width: u32, height: u32) -> Result<Matrix, image::ImageError> {
    let img = image::open(path)?
        .resize_exact(width, height, FilterType::Triangle)
        .to_luma8();

    let matrix: Matrix = img
        .pixels()
        .map(|pixel| vec![pixel[0] as f64 / 255.0])
        .collect();

    return Ok(matrix);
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

fn load_image_dataset(classes: &[(&str, &str)], width: u32, height: u32) -> Vec<LabeledImage> {
    let mut dataset = Vec::new();
    let num_classes = classes.len();

    for (class_idx, (label, folder)) in classes.iter().enumerate() {
        let target: Matrix = (0..num_classes)
            .map(|i| vec![if i == class_idx { 1.0 } else { 0.0 }])
            .collect();

        let mut files = Vec::new();
        collect_files_recursive(Path::new(folder), &mut files);

        for path in files {
            if let Some(path_str) = path.to_str() {
                if let Ok(input) = image_to_matrix(path_str, width, height) {
                    dataset.push(LabeledImage {
                        file_path: path_str.to_string(),
                        label: label.to_string(),
                        sample: TrainingSample {
                            input,
                            target: target.clone(),
                        },
                    });
                }
            }
        }
    }

    return dataset;
}

fn detect_image(layers: &mut [Layer], input: &Matrix, class_names: &[&str]) -> (String, f64) {
    let output = forward_pass(layers, input);

    let mut best_idx = 0;
    let mut best_prob = f64::NEG_INFINITY;

    for (i, row) in output.iter().enumerate() {
        let prob = row.first().copied().unwrap_or(0.0);
        if prob > best_prob {
            best_prob = prob;
            best_idx = i;
        }
    }

    return (class_names[best_idx].to_string(), best_prob);
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("Loading image dataset...");

    // 1. Define your class names and folder paths
    let classes: [(&str, &str); 2] = [
        ("cat", "./data/cats"),
        ("dog", "./data/dogs"),
    ];
    let class_names: Vec<&str> = classes.iter().map(|(name, _)| *name).collect();

    let all_images = load_image_dataset(&classes, IMG_WIDTH, IMG_HEIGHT);
    if all_images.is_empty() {
        return Err("No valid images found! Check your folder paths in `classes`.".into());
    }
    println!("Loaded {} images across {} classes.", all_images.len(), classes.len());

    // 2. Split 80% for training and 20% for held-out testing (stratified by class)
    let mut rng = rand::rng();
    let mut train_set: Vec<TrainingSample> = Vec::new();
    let mut test_items: Vec<&LabeledImage> = Vec::new();

    for (class_idx, (class_name, _)) in classes.iter().enumerate() {
        let mut class_items: Vec<&LabeledImage> = all_images
            .iter()
            .filter(|item| item.label == *class_name)
            .collect();
        class_items.shuffle(&mut rng);
        let split_idx = ((class_items.len() as f64) * 0.8).floor() as usize;
        let (train_slice, test_slice) = class_items.split_at(split_idx.clamp(1, class_items.len().saturating_sub(1)));
        train_set.extend(train_slice.iter().map(|item| item.sample.clone()));
        test_items.extend_from_slice(test_slice);
        println!(
            "Class '{}' (idx {}): {} total ({} train, {} test)",
            class_name,
            class_idx,
            class_items.len(),
            train_slice.len(),
            test_slice.len()
        );
    }

    // 3. Build the neural network (32 * 32 = 1024 inputs -> 64 -> 32 -> num_classes)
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

    let mut final_layer = Layer::new(classes.len(), 32, Some(softmax))?;
    let wf = final_layer.generate_random_weights(Some(0.15));
    let bf = final_layer.generate_random_biases(0.01);
    final_layer.set_weights(wf)?;
    final_layer.set_biases(bf)?;

    let mut layers = vec![layer_1, layer_2, final_layer];

    // 4. Train the model
    println!("Training model on {} samples...", train_set.len());
    let model = train(
        &mut layers,
        &train_set,
        TrainOptions {
            epochs: 500,
            learning_rate: 0.01,
            log_every: Some(1),
        },
    )?;

    // 5. Evaluate on held-out test set and full dataset
    println!("\n--- Held-out Test Set Results ({} images) ---", test_items.len());
    let mut test_correct = 0;
    for item in &test_items {
        let (predicted_label, confidence) = detect_image(&mut layers, &item.sample.input, &class_names);
        let is_match = predicted_label == item.label;
        if is_match {
            test_correct += 1;
        }
        println!(
            "[{}] {} -> Detected: {} ({:.1}% confidence) | Actual: {}",
            if is_match { "OK" } else { "MISS" },
            item.file_path,
            predicted_label,
            confidence * 100.0,
            item.label
        );
    }
    println!(
        "\nTest Accuracy: {}/{} ({:.1}%)",
        test_correct,
        test_items.len(),
        if test_items.is_empty() {
            0.0
        } else {
            (test_correct as f64 / test_items.len() as f64) * 100.0
        }
    );

    let mut all_correct = 0;
    for item in &all_images {
        let (predicted_label, _) = detect_image(&mut layers, &item.sample.input, &class_names);
        if predicted_label == item.label {
            all_correct += 1;
        }
    }
    println!(
        "Overall Dataset Accuracy: {}/{} ({:.1}%)",
        all_correct,
        all_images.len(),
        (all_correct as f64 / all_images.len() as f64) * 100.0
    );

    // 6. Save trained weights to `out/image_weights.json`
    let weights_json = serde_json::to_string_pretty(&model.exported_weights)?;
    save_to_file("image_weights", "json", &weights_json)?;

    return Ok(());
}
