#![allow(dead_code)]
use std::env;
use std::fs;
use std::io;
use std::path::Path;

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
    fs::create_dir_all(dir)?; // Ensures `out/` exists so `fs::write` won't fail

    let file_path = dir.join(format!("{}.{}", name, ext));
    fs::write(file_path, content)?;
    println!("File saved successfully!");
    return Ok(());
}