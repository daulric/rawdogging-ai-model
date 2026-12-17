use std::fs;
use std::path::Path;
use image::{DynamicImage, ImageBuffer, Rgb, RgbImage};
use rand::Rng;

fn sample_bilinear(img: &RgbImage, x: f32, y: f32) -> Rgb<u8> {
    let (w, h) = img.dimensions();
    let cx = x.clamp(0.0, (w - 1) as f32);
    let cy = y.clamp(0.0, (h - 1) as f32);

    let x0 = cx.floor() as u32;
    let y0 = cy.floor() as u32;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);

    let fx = cx - x0 as f32;
    let fy = cy - y0 as f32;

    let p00 = img.get_pixel(x0, y0).0;
    let p10 = img.get_pixel(x1, y0).0;
    let p01 = img.get_pixel(x0, y1).0;
    let p11 = img.get_pixel(x1, y1).0;

    let mut out = [0u8; 3];
    for c in 0..3 {
        let top = p00[c] as f32 * (1.0 - fx) + p10[c] as f32 * fx;
        let bot = p01[c] as f32 * (1.0 - fx) + p11[c] as f32 * fx;
        out[c] = (top * (1.0 - fy) + bot * fy).round().clamp(0.0, 255.0) as u8;
    }
    Rgb(out)
}

fn distort_bulge(img: &RgbImage, strength: f32) -> RgbImage {
    let (w, h) = img.dimensions();
    let cx = w as f32 / 2.0;
    let cy = h as f32 / 2.0;
    let max_r = cx.min(cy);

    ImageBuffer::from_fn(w, h, |x, y| {
        let dx = x as f32 - cx;
        let dy = y as f32 - cy;
        let r = (dx * dx + dy * dy).sqrt();
        if r < max_r && r > 0.0 {
            let norm = r / max_r;
            let factor = norm.powf(strength);
            let sx = cx + (dx / r) * factor * max_r;
            let sy = cy + (dy / r) * factor * max_r;
            sample_bilinear(img, sx, sy)
        } else {
            *img.get_pixel(x, y)
        }
    })
}

fn distort_wave(img: &RgbImage, amp_x: f32, amp_y: f32, freq: f32) -> RgbImage {
    let (w, h) = img.dimensions();
    ImageBuffer::from_fn(w, h, |x, y| {
        let sx = x as f32 + (y as f32 * freq).sin() * amp_x;
        let sy = y as f32 + (x as f32 * freq).cos() * amp_y;
        sample_bilinear(img, sx, sy)
    })
}

fn distort_swirl(img: &RgbImage, angle: f32) -> RgbImage {
    let (w, h) = img.dimensions();
    let cx = w as f32 / 2.0;
    let cy = h as f32 / 2.0;
    let max_r = cx.min(cy);

    ImageBuffer::from_fn(w, h, |x, y| {
        let dx = x as f32 - cx;
        let dy = y as f32 - cy;
        let r = (dx * dx + dy * dy).sqrt();
        if r < max_r {
            let theta = angle * (1.0 - r / max_r);
            let cos_t = theta.cos();
            let sin_t = theta.sin();
            let sx = cx + dx * cos_t - dy * sin_t;
            let sy = cy + dx * sin_t + dy * cos_t;
            sample_bilinear(img, sx, sy)
        } else {
            *img.get_pixel(x, y)
        }
    })
}

fn distort_mirror_face(img: &RgbImage) -> RgbImage {
    let (w, h) = img.dimensions();
    ImageBuffer::from_fn(w, h, |x, y| {
        let sx = if x < w / 2 { x } else { w - 1 - x };
        *img.get_pixel(sx, y)
    })
}

fn distort_flip_h(img: &RgbImage) -> RgbImage {
    let (w, h) = img.dimensions();
    ImageBuffer::from_fn(w, h, |x, y| *img.get_pixel(w - 1 - x, y))
}

fn distort_rotate(img: &RgbImage, angle_rad: f32) -> RgbImage {
    let (w, h) = img.dimensions();
    let cx = w as f32 / 2.0;
    let cy = h as f32 / 2.0;
    let cos_t = angle_rad.cos();
    let sin_t = angle_rad.sin();

    ImageBuffer::from_fn(w, h, |x, y| {
        let dx = x as f32 - cx;
        let dy = y as f32 - cy;
        let sx = cx + dx * cos_t + dy * sin_t;
        let sy = cy - dx * sin_t + dy * cos_t;
        sample_bilinear(img, sx, sy)
    })
}

fn distort_zoom_crop(img: &RgbImage, zoom: f32, offset_x: f32, offset_y: f32) -> RgbImage {
    let (w, h) = img.dimensions();
    let cx = w as f32 / 2.0 + offset_x;
    let cy = h as f32 / 2.0 + offset_y;
    ImageBuffer::from_fn(w, h, |x, y| {
        let sx = cx + (x as f32 - w as f32 / 2.0) / zoom;
        let sy = cy + (y as f32 - h as f32 / 2.0) / zoom;
        sample_bilinear(img, sx, sy)
    })
}

fn distort_brightness_contrast(img: &RgbImage, contrast: f32, brightness: f32) -> RgbImage {
    let (w, h) = img.dimensions();
    ImageBuffer::from_fn(w, h, |x, y| {
        let p = img.get_pixel(x, y).0;
        let mut out = [0u8; 3];
        for c in 0..3 {
            let v = (p[c] as f32 - 128.0) * contrast + 128.0 + brightness;
            out[c] = v.round().clamp(0.0, 255.0) as u8;
        }
        Rgb(out)
    })
}

fn distort_noise(img: &RgbImage, strength: i16, rng: &mut impl Rng) -> RgbImage {
    let (w, h) = img.dimensions();
    ImageBuffer::from_fn(w, h, |x, y| {
        let p = img.get_pixel(x, y).0;
        let delta = rng.random_range(-strength..=strength);
        Rgb([
            (p[0] as i16 + delta).clamp(0, 255) as u8,
            (p[1] as i16 + delta).clamp(0, 255) as u8,
            (p[2] as i16 + delta).clamp(0, 255) as u8,
        ])
    })
}

fn distort_wide_squash(img: &RgbImage) -> RgbImage {
    let (w, h) = img.dimensions();
    DynamicImage::ImageRgb8(img.clone())
        .resize_exact(w * 2, (h / 2).max(16), image::imageops::FilterType::Triangle)
        .to_rgb8()
}

fn generate_for_class(
    src_dir: &str,
    out_dir: &str,
    prefix: &str,
    target_total: usize,
) -> Result<usize, Box<dyn std::error::Error>> {
    fs::create_dir_all(out_dir)?;
    let mut paths: Vec<_> = fs::read_dir(src_dir)?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_file())
        .collect();
    paths.sort();

    let mut base_images: Vec<RgbImage> = Vec::new();
    for path in paths {
        if let Ok(dyn_img) = image::open(&path) {
            let rgb = dyn_img
                .resize_exact(96, 96, image::imageops::FilterType::Triangle)
                .to_rgb8();
            base_images.push(rgb);
        }
    }

    if base_images.is_empty() {
        return Err(format!("No base images found in {}", src_dir).into());
    }

    let mut rng = rand::rng();
    let mut generated = 0;

    while generated < target_total {
        let base = &base_images[generated % base_images.len()];
        let variant = generated % 11;
        let (tag, img) = match variant {
            0 => ("flip", distort_flip_h(base)),
            1 => ("rot_l", distort_rotate(base, rng.random_range(-0.35..-0.1))),
            2 => ("rot_r", distort_rotate(base, rng.random_range(0.1..0.35))),
            3 => (
                "zoom",
                distort_zoom_crop(
                    base,
                    rng.random_range(1.15..1.5),
                    rng.random_range(-8.0..8.0),
                    rng.random_range(-8.0..8.0),
                ),
            ),
            4 => (
                "tone",
                distort_brightness_contrast(
                    base,
                    rng.random_range(0.75..1.35),
                    rng.random_range(-30.0..30.0),
                ),
            ),
            5 => ("noise", distort_noise(base, 28, &mut rng)),
            6 => ("bulge", distort_bulge(base, rng.random_range(1.6..2.4))),
            7 => ("pinch", distort_bulge(base, rng.random_range(0.4..0.65))),
            8 => ("wave", distort_wave(base, rng.random_range(4.0..9.0), rng.random_range(3.0..7.0), 0.12)),
            9 => ("swirl", distort_swirl(base, rng.random_range(-2.2..2.2))),
            _ => {
                if generated % 2 == 0 {
                    ("mirror", distort_mirror_face(base))
                } else {
                    ("wide", distort_wide_squash(base))
                }
            }
        };

        let out_path = Path::new(out_dir).join(format!("{}_{}_{:04}.jpg", prefix, tag, generated + 1));
        img.save(&out_path)?;
        generated += 1;
    }

    Ok(generated)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cats = generate_for_class("./data/cats", "./data/cats/augmented", "aug_cat", 5000)?;
    let dogs = generate_for_class("./data/dogs", "./data/dogs/augmented", "aug_dog", 5000)?;
    println!("Generated {} augmented/distorted cat images in ./data/cats/augmented", cats);
    println!("Generated {} augmented/distorted dog images in ./data/dogs/augmented", dogs);
    Ok(())
}
