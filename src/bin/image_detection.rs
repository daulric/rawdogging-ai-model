use std::fs;
use image::imageops::FilterType;

use rawdogging_ai_model::aggregation::get_data_set::save_to_file;
use rawdogging_ai_model::core::activation::{relu, softmax};
use rawdogging_ai_model::core::layer::Layer;
use rawdogging_ai_model::core::matrix::Matrix;
use rawdogging_ai_model::core::run::{
    forward_pass, split, train, SplitDataset, TrainOptions, TrainingSample,
};

const IMG_WIDTH: u32 = 28;
const IMG_HEIGHT: u32 = 28;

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

fn load_image_dataset(classes: &[(&str, &str)], width: u32, height: u32) -> Vec<LabeledImage> {
    let mut dataset = Vec::new();
    let num_classes = classes.len();

    for (class_idx, (label, folder)) in classes.iter().enumerate() {
        let target: Matrix = (0..num_classes)
            .map(|i| vec![if i == class_idx { 1.0 } else { 0.0 }])
            .collect();

        if let Ok(entries) = fs::read_dir(folder) {
            for entry in entries.flatten() {
                let path = entry.path();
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

    // 2. Split 80% for training and keep 20% with filenames to test & display predictions
    let samples: Vec<TrainingSample> = all_images.iter().map(|item| item.sample.clone()).collect();
    let SplitDataset { train_set, .. } = split(&samples, 0.8);

    // 3. Build the neural network (28 * 28 = 784 inputs -> 128 -> 64 -> num_classes)
    let input_size = (IMG_WIDTH * IMG_HEIGHT) as usize;

    let mut layer_1 = Layer::new(128, input_size, Some(relu))?;
    let w1 = layer_1.generate_random_weights(Some(0.5));
    let b1 = layer_1.generate_random_biases(0.5);
    layer_1.set_weights(w1)?;
    layer_1.set_biases(b1)?;

    let mut layer_2 = Layer::new(64, 128, Some(relu))?;
    let w2 = layer_2.generate_random_weights(Some(0.5));
    let b2 = layer_2.generate_random_biases(0.5);
    layer_2.set_weights(w2)?;
    layer_2.set_biases(b2)?;

    let mut final_layer = Layer::new(classes.len(), 64, Some(softmax))?;
    let wf = final_layer.generate_random_weights(Some(0.5));
    let bf = final_layer.generate_random_biases(0.5);
    final_layer.set_weights(wf)?;
    final_layer.set_biases(bf)?;

    let mut layers = vec![layer_1, layer_2, final_layer];

    // 4. Train the model
    println!("Training model...");
    let model = train(
        &mut layers,
        &train_set,
        TrainOptions {
            epochs: 100,
            learning_rate: 0.01,
            log_every: Some(1),
        },
    )?;

    // 5. Run detection on images and output what each image is
    println!("\n--- Image Detection Results ---");
    let mut correct = 0;

    for item in &all_images {
        let (predicted_label, confidence) = detect_image(&mut layers, &item.sample.input, &class_names);
        let is_match = predicted_label == item.label;
        if is_match {
            correct += 1;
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
        "\nOverall Accuracy: {}/{} ({:.1}%)",
        correct,
        all_images.len(),
        (correct as f64 / all_images.len() as f64) * 100.0
    );

    // 6. Save trained weights to `out/image_weights.json`
    let weights_json = serde_json::to_string_pretty(&model.exported_weights)?;
    save_to_file("image_weights", "json", &weights_json)?;

    return Ok(());
}
