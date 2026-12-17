use std::fs;
use std::path::Path;
use image::{imageops::FilterType, DynamicImage, ImageBuffer, Rgb, RgbImage};
use rand::Rng;

fn motion_blur(img: &RgbImage, radius: i32, horizontal: bool) -> RgbImage {
    let (w, h) = img.dimensions();
    let count = (radius * 2 + 1) as u32;
    ImageBuffer::from_fn(w, h, |x, y| {
        let (mut r, mut g, mut b) = (0u32, 0u32, 0u32);
        for k in -radius..=radius {
            let sx = if horizontal {
                (x as i32 + k).clamp(0, w as i32 - 1) as u32
            } else {
                x
            };
            let sy = if horizontal {
                y
            } else {
                (y as i32 + k).clamp(0, h as i32 - 1) as u32
            };
            let p = img.get_pixel(sx, sy).0;
            r += p[0] as u32;
            g += p[1] as u32;
            b += p[2] as u32;
        }
        Rgb([(r / count) as u8, (g / count) as u8, (b / count) as u8])
    })
}

fn pixelate(img: &RgbImage, low_size: u32) -> RgbImage {
    let (w, h) = img.dimensions();
    let small = DynamicImage::ImageRgb8(img.clone())
        .resize_exact(low_size, low_size, FilterType::Triangle);
    small.resize_exact(w, h, FilterType::Nearest).to_rgb8()
}

fn dim_and_grainy(img: &RgbImage, scale: f32, noise_amp: i16, rng: &mut impl Rng) -> RgbImage {
    let (w, h) = img.dimensions();
    ImageBuffer::from_fn(w, h, |x, y| {
        let p = img.get_pixel(x, y).0;
        let grain = rng.random_range(-noise_amp..=noise_amp);
        Rgb([
            ((p[0] as f32 * scale) as i16 + grain).clamp(0, 255) as u8,
            ((p[1] as f32 * scale) as i16 + grain).clamp(0, 255) as u8,
            ((p[2] as f32 * scale) as i16 + grain).clamp(0, 255) as u8,
        ])
    })
}

fn awkward_corner_crop(img: &RgbImage, rng: &mut impl Rng) -> RgbImage {
    let (w, h) = img.dimensions();
    let bg_luma = rng.random_range(40..170) as u8;
    let small_w = (w as f32 * rng.random_range(0.45..0.68)) as u32;
    let small_h = (h as f32 * rng.random_range(0.45..0.68)) as u32;
    let shrunk = DynamicImage::ImageRgb8(img.clone())
        .resize_exact(small_w, small_h, FilterType::Triangle)
        .to_rgb8();

    let offset_x = rng.random_range(0..=(w - small_w));
    let offset_y = rng.random_range(0..=(h - small_h));

    ImageBuffer::from_fn(w, h, |x, y| {
        if x >= offset_x && x < offset_x + small_w && y >= offset_y && y < offset_y + small_h {
            *shrunk.get_pixel(x - offset_x, y - offset_y)
        } else {
            let jitter = rng.random_range(-8i16..=8i16);
            let v = (bg_luma as i16 + jitter).clamp(0, 255) as u8;
            Rgb([v, v, v])
        }
    })
}

fn awkward_rotate(img: &RgbImage, mode: usize) -> RgbImage {
    let dyn_img = DynamicImage::ImageRgb8(img.clone());
    match mode % 3 {
        0 => dyn_img.rotate90().to_rgb8(),
        1 => dyn_img.rotate180().to_rgb8(),
        _ => dyn_img.rotate270().to_rgb8(),
    }
}

fn generate_low_quality(src_dir: &str, out_dir: &str, prefix: &str, count: usize) -> Result<usize, Box<dyn std::error::Error>> {
    fs::create_dir_all(out_dir)?;
    let mut paths: Vec<_> = fs::read_dir(src_dir)?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_file())
        .collect();
    paths.sort();

    let mut base_images = Vec::new();
    for path in paths {
        if let Ok(dyn_img) = image::open(&path) {
            base_images.push(dyn_img.resize_exact(96, 96, FilterType::Triangle).to_rgb8());
        }
    }
    if base_images.is_empty() {
        return Err(format!("No base images in {}", src_dir).into());
    }

    let mut rng = rand::rng();
    for i in 0..count {
        let base = &base_images[i % base_images.len()];
        let (tag, out_img) = match i % 5 {
            0 => ("blur", motion_blur(base, rng.random_range(3..=5), i % 2 == 0)),
            1 => ("lowres", pixelate(base, rng.random_range(16..=26))),
            2 => ("dim", dim_and_grainy(base, rng.random_range(0.35..0.65), 24, &mut rng)),
            3 => ("offcenter", awkward_corner_crop(base, &mut rng)),
            _ => ("awkward_rot", awkward_rotate(base, i)),
        };
        let out_path = Path::new(out_dir).join(format!("{}_{}_{:04}.jpg", prefix, tag, i + 1));
        out_img.save(&out_path)?;
    }

    Ok(count)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cats = generate_low_quality("./data/cats", "./data/cats/low_quality", "lq_cat", 1000)?;
    let dogs = generate_low_quality("./data/dogs", "./data/dogs/low_quality", "lq_dog", 1000)?;
    println!("Generated {} low-quality/awkward cat images in ./data/cats/low_quality", cats);
    println!("Generated {} low-quality/awkward dog images in ./data/dogs/low_quality", dogs);
    Ok(())
}
