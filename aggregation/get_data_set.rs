#![allow(dead_code)]
use std::env;
use std::fs;
use std::io;
use std::path::Path;
use image::imageops::FilterType;
use crate::core::matrix::Matrix;
use crate::core::run::{ TrainingSample };

pub fn get_data_set_txt(file_p: &str) -> io::Result<String> {
    let file_path = env::current_dir()?.join(file_p);
    let content = fs::read_to_string(file_path)?;
    return Ok(content);
}

pub fn get_text_to_arr(content: &str) -> Vec<&str> {
    return content.lines().collect();
}

pub fn save_to_file(name: &str, ext: &str, content: &str) -> io::Result<()> {
    let dir = Path::new("out");
    let file_path = dir.join(format!("{}.{}", name, ext));

    if let Some(parent) = file_path.parent() {
        fs::create_dir_all(parent)?;
    }

    fs::write(file_path, content)?;
    println!("File saved successfully!");
    return Ok(());
}

pub fn image_to_matrix(path: &str, width: u32, height: u32) -> Result<Matrix, image::ImageError> {
    let img = image::open(path)?
        .resize_exact(width, height, FilterType::Triangle)
        .to_luma8();

    let matrix: Matrix = img
        .pixels()
        .map(|pixel| vec![pixel[0] as f64 / 255.0])
        .collect();

    return Ok(matrix)
}

pub fn load_image_dataset(class_folders: &[&str]) -> Vec<TrainingSample> {
    let mut samples = Vec::new();
    let num_classes = class_folders.len();

    for (class_idx, folder) in class_folders.iter().enumerate() {
        let target: Matrix = (0..num_classes)
            .map(|i| vec![if i == class_idx { 1.0 } else { 0.0 }])
            .collect();

        if let Ok(entries) = fs::read_dir(folder) {
            for entry in entries.flatten() {
                let path = entry.path();
                if let Some(path_str) = path.to_str() {
                    if let Ok(input) = image_to_matrix(path_str, 28, 28) {
                        samples.push(TrainingSample {
                            input,
                            target: target.clone(),
                        });
                    }
                }
            }
        }
    }

    return samples
}