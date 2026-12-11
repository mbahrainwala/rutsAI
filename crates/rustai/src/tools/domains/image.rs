//! Image OCR and basic image inspection (ImageTool + ImageRecognitionTool).

use anyhow::{Result, anyhow};
use image::{DynamicImage, GenericImageView};

use super::files::{load, size};
use super::ocr;
use super::util::heading;
use crate::tools::{Access, Args, Ctx, Tool, Ty, req};

pub fn tools() -> Vec<Tool> {
    vec![
        Tool {
            name: "image_to_text",
            group: "documents",
            description: "Read the text in an image (screenshot, photo of a document, receipt, sign) with OCR. Accepts a path, URL or base64: content.",
            keywords: "image ocr text read screenshot photo scan receipt picture extract text png jpg",
            params: vec![req(
                "source",
                Ty::Str,
                "image path, URL, or base64: content",
            )],
            access: Access::ReadFiles,
            run: image_to_text,
        },
        Tool {
            name: "image_recognize_objects",
            group: "documents",
            description: "Quick facts about an image: size, orientation, dominant colours, brightness, whether it looks like a photo, screenshot or document, and any text in it. For identifying objects, attach the image to a vision model.",
            keywords: "image recognize objects what is in this picture photo describe colors analyze",
            params: vec![req(
                "source",
                Ty::Str,
                "image path, URL, or base64: content",
            )],
            access: Access::ReadFiles,
            run: image_inspect,
        },
    ]
}

fn decode(ctx: &Ctx, a: &Args) -> Result<(String, usize, DynamicImage)> {
    let src = load(ctx, &a.str("source")?)?;
    let img = image::load_from_memory(&src.bytes).map_err(|e| {
        anyhow!(
            "{} is not a supported image (PNG, JPEG, WebP, GIF, BMP): {e}",
            src.name
        )
    })?;
    Ok((src.name, src.bytes.len(), img))
}

fn image_to_text(ctx: &Ctx, a: &Args) -> Result<String> {
    let (name, bytes, img) = decode(ctx, a)?;
    let text = ocr::recognize(&img)?;
    Ok(format!(
        "{}Source: {name}\nImage: {}×{} px, {}\nEngine: {}\n\n{}",
        heading("Image Text (OCR)"),
        img.width(),
        img.height(),
        size(bytes as u64),
        ocr::engine_name(),
        if text.trim().is_empty() {
            "(no text found)".to_string()
        } else {
            text.trim().to_string()
        }
    ))
}

fn color_name(r: u8, g: u8, b: u8) -> &'static str {
    let (rf, gf, bf) = (r as f32, g as f32, b as f32);
    let max = rf.max(gf).max(bf);
    let min = rf.min(gf).min(bf);
    let l = (max + min) / 510.0;
    let s = if max == min { 0.0 } else { (max - min) / 255.0 };
    if s < 0.12 {
        return match l {
            l if l > 0.85 => "white",
            l if l > 0.6 => "light grey",
            l if l > 0.3 => "grey",
            l if l > 0.12 => "dark grey",
            _ => "black",
        };
    }
    let h = if max == rf {
        60.0 * (((gf - bf) / (max - min)).rem_euclid(6.0))
    } else if max == gf {
        60.0 * ((bf - rf) / (max - min) + 2.0)
    } else {
        60.0 * ((rf - gf) / (max - min) + 4.0)
    };
    match h as u32 {
        0..=14 | 345..=360 => {
            if l < 0.35 {
                "dark red"
            } else {
                "red"
            }
        }
        15..=40 => {
            if l < 0.4 {
                "brown"
            } else {
                "orange"
            }
        }
        41..=69 => "yellow",
        70..=160 => {
            if l < 0.3 {
                "dark green"
            } else {
                "green"
            }
        }
        161..=195 => "cyan / teal",
        196..=255 => {
            if l < 0.3 {
                "navy"
            } else {
                "blue"
            }
        }
        256..=290 => "purple",
        _ => "pink / magenta",
    }
}

fn image_inspect(ctx: &Ctx, a: &Args) -> Result<String> {
    let (name, bytes, img) = decode(ctx, a)?;
    let (w, h) = img.dimensions();
    let small = img.thumbnail(128, 128).to_rgb8();
    let n = (small.width() * small.height()).max(1) as f32;
    let mut counts: std::collections::HashMap<&str, u32> = std::collections::HashMap::new();
    let (mut lum, mut edges) = (0.0f32, 0u32);
    let mut uniq = std::collections::HashSet::new();
    for (x, y, p) in small.enumerate_pixels() {
        *counts.entry(color_name(p[0], p[1], p[2])).or_default() += 1;
        let l = 0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32;
        lum += l;
        uniq.insert((p[0] >> 3, p[1] >> 3, p[2] >> 3));
        if x + 1 < small.width() {
            let q = small.get_pixel(x + 1, y);
            let l2 = 0.299 * q[0] as f32 + 0.587 * q[1] as f32 + 0.114 * q[2] as f32;
            if (l - l2).abs() > 60.0 {
                edges += 1;
            }
        }
    }
    let mut cv: Vec<_> = counts.into_iter().collect();
    cv.sort_by_key(|x| std::cmp::Reverse(x.1));
    let colours = cv
        .iter()
        .take(4)
        .filter(|c| c.1 as f32 / n > 0.04)
        .map(|(c, k)| format!("{c} {:.0}%", *k as f32 / n * 100.0))
        .collect::<Vec<_>>()
        .join(", ");
    let bright = lum / n / 255.0;
    let text = ocr::recognize(&img).unwrap_or_default();
    let words = text.split_whitespace().count();
    let palette = uniq.len();
    let kind = if words > 40 && bright > 0.6 {
        "document or text-heavy image"
    } else if palette < 300 && edges as f32 / n > 0.02 {
        "screenshot, chart or graphic (flat colours)"
    } else if palette > 1500 {
        "photograph"
    } else {
        "illustration or mixed content"
    };
    let mut s = heading("Image Analysis")
        + &format!(
            "Source: {name}\nSize: {w}×{h} px ({:.1} MP), {} · {}\nLooks like: {kind}\nDominant colours: {colours}\nBrightness: {:.0}% ({})\n",
            (w * h) as f32 / 1e6,
            size(bytes as u64),
            if w > h {
                "landscape"
            } else if h > w {
                "portrait"
            } else {
                "square"
            },
            bright * 100.0,
            if bright < 0.3 {
                "dark"
            } else if bright > 0.7 {
                "bright"
            } else {
                "normal"
            }
        );
    if words > 0 {
        s += &format!(
            "\nText in image ({words} words):\n{}\n",
            super::util::clip(text.trim(), 3000)
        );
    }
    s += "\nNote: this tool does not identify objects. To describe what is in the picture, attach the image to a vision model (e.g. `rai ask --image photo.jpg`, or the web UI's attach button).";
    Ok(s)
}
