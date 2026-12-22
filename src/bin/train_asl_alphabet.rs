use std::fs;
use std::path::{Path, PathBuf};
use std::thread;

use image::imageops::FilterType;
use image::GenericImageView;
use rand::seq::SliceRandom;
use rawdogging_ai_model::core::activation::{relu, softmax};
use rawdogging_ai_model::core::gpu::GpuCnnTrainer;
use rawdogging_ai_model::core::layers::convolutional_layer::{Conv2DLayer, Tensor3D};
use rawdogging_ai_model::core::layers::dense_layer::Layer;
use rawdogging_ai_model::core::layers::pooling_layer::{GlobalAvgPool2D, MaxPool2DLayer};
use rawdogging_ai_model::core::run::{export_cnn_weights, forward_cnn_pooled, train_cnn_batch_gpu, ImageSample};

const SIDE: u32 = 64;
const BATCH_SIZE: usize = 16;
const EPOCHS: usize = 10;
const CLASSES: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZ";

#[derive(Clone)]
struct Entry {
    path: PathBuf,
    class: usize,
}

fn image_files(path: &Path, files: &mut Vec<PathBuf>) -> std::io::Result<()> {
    for item in fs::read_dir(path)? {
        let path = item?.path();
        if path.is_dir() {
            image_files(&path, files)?;
        } else if image::image_dimensions(&path).is_ok() {
            files.push(path);
        }
    }
    
    return Ok(())
}

fn load_tensor(path: &Path) -> Result<Tensor3D, Box<dyn std::error::Error>> {
    let image = image::open(path)?;
    let rgb = if image.dimensions() == (SIDE, SIDE) {
        image.to_rgb8()
    } else {
        image.resize_exact(SIDE, SIDE, FilterType::Triangle).to_rgb8()
    };
    let raw = rgb.into_raw();
    let mut tensor = vec![vec![vec![0.0; SIDE as usize]; SIDE as usize]; 3];
    for y in 0..SIDE as usize {
        for x in 0..SIDE as usize {
            let i = (y * SIDE as usize + x) * 3;
            for channel in 0..3 {
                tensor[channel][y][x] = raw[i + channel] as f64 / 255.0;
            }
        }
    }
    
    return Ok(tensor)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let root = Path::new("./data/asl_alphabet/asl_alphabet_train");
    let mut entries = Vec::new();
    let mut test_entries = Vec::new();
    let mut rng = rand::rng();
    let mut names = Vec::new();

    for (class, letter) in CLASSES.iter().enumerate() {
        let name = (*letter as char).to_string();
        let dir = root.join(&name);
        let mut files = Vec::new();
        image_files(&dir, &mut files)?;
        if files.is_empty() {
            return Err(format!("No images found for class {name} at {}", dir.display()).into());
        }
        println!("{name}: {} images", files.len());
        files.shuffle(&mut rng);
        let split = ((files.len() as f64) * 0.8).floor() as usize;
        let split = split.clamp(1, files.len().saturating_sub(1));
        entries.extend(files[..split].iter().cloned().map(|path| Entry { path, class }));
        test_entries.extend(files[split..].iter().cloned().map(|path| Entry { path, class }));
        names.push(name);
    }

    let num_classes = names.len();
    entries.shuffle(&mut rng);
    println!("Training {num_classes} classes on {} images; held out {} test images", entries.len(), test_entries.len());

    let mut conv = vec![
        Conv2DLayer::new(16, 3, 3, 1, 1, Some(relu))?,
        Conv2DLayer::new(32, 16, 3, 1, 1, Some(relu))?,
        Conv2DLayer::new(64, 32, 3, 1, 1, Some(relu))?,
    ];
    
    let mut pools = vec![
        Some(MaxPool2DLayer::new(2, 2)?),
        Some(MaxPool2DLayer::new(2, 2)?),
        Some(MaxPool2DLayer::new(2, 2)?),
    ];
    
    let mut dense = vec![
        Layer::new(64, 128, Some(relu))?,
        Layer::new(num_classes, 64, Some(softmax))?,
    ];
    let gpu = GpuCnnTrainer::try_new_pooled(&conv, &pools, true, 3, SIDE as usize, SIDE as usize, BATCH_SIZE);
    
    if gpu.is_none() {
        return Err("GPU CNN initialization failed; this trainer is configured to require the GPU path.".into());
    }

    for epoch in 0..EPOCHS {

        entries.shuffle(&mut rng);
        let mut loss = 0.0;
        let mut seen = 0;

        for batch in entries.chunks(BATCH_SIZE) {
            let samples: Vec<ImageSample> = thread::scope(|scope| {
                let handles: Vec<_> = batch.iter().map(|entry| scope.spawn(move || {
                    let input = load_tensor(&entry.path).ok()?;
                    let mut target = vec![vec![0.0]; num_classes];
                    target[entry.class][0] = 1.0;
                    Some(ImageSample { input, target })
                })).collect();
                handles.into_iter().filter_map(|h| h.join().ok().flatten()).collect()
            });
            if samples.is_empty() { continue; }
            let stats = train_cnn_batch_gpu(gpu.as_ref().unwrap(), &mut dense, &samples, 0.01)?;
            loss += stats.total_loss;
            seen += stats.sample_count;
        }
        
        println!("Epoch {}/{} loss {:.5}", epoch + 1, EPOCHS, loss / seen.max(1) as f64);

    }

    gpu.as_ref().unwrap().sync_weights_to_conv_layers(&mut conv);

    let mut correct = 0usize;
    let mut evaluated = 0usize;

    for entry in &test_entries {
        let input = load_tensor(&entry.path)?;
        let output = forward_cnn_pooled(&mut conv, &mut pools, Some(&mut GlobalAvgPool2D::new()), &mut dense, &input)?;
        let predicted = output.iter().enumerate().max_by(|a,b| a.1[0].total_cmp(&b.1[0])).map(|(i,_)| i).unwrap_or(usize::MAX);
        correct += usize::from(predicted == entry.class);
        evaluated += 1;
    }

    println!("Test accuracy: {correct}/{evaluated} ({:.2}%)", 100.0 * correct as f64 / evaluated.max(1) as f64);
    let model = export_cnn_weights(&mut conv, &mut dense);
    fs::create_dir_all("./out")?;
    fs::write("./out/asl_alphabet.json", serde_json::to_vec_pretty(&model)?)?;
    fs::write("./out/asl_labels.json", serde_json::to_vec_pretty(&names)?)?;
    println!("Saved model and class labels to ./out");
    Ok(())
}
