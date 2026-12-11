//! OCR for scanned PDFs and images. Windows uses the built-in Windows.Media.Ocr engine (no
//! download, runs on the CPU); macOS/Linux use the `tesseract` command if it is installed.

use anyhow::Result;
use image::DynamicImage;

/// Recognize text in an image. Large images are scaled down to the engine's limit; tiny ones up.
pub fn recognize(img: &DynamicImage) -> Result<String> {
    let img = prepare(img);
    platform(&img)
}

fn prepare(img: &DynamicImage) -> DynamicImage {
    let (w, h) = (img.width(), img.height());
    let long = w.max(h);
    if long > 4000 {
        img.resize(
            w * 4000 / long,
            h * 4000 / long,
            image::imageops::FilterType::Triangle,
        )
    } else if long < 800 && long > 0 {
        // Small text recognizes better when upscaled.
        let f = 1600 / long;
        img.resize(w * f, h * f, image::imageops::FilterType::CatmullRom)
    } else {
        img.clone()
    }
}

/// Name of the engine, for messages.
pub fn engine_name() -> &'static str {
    if cfg!(windows) {
        "Windows OCR"
    } else {
        "Tesseract"
    }
}

#[cfg(windows)]
fn platform(img: &DynamicImage) -> Result<String> {
    use windows::Graphics::Imaging::{BitmapAlphaMode, BitmapPixelFormat, SoftwareBitmap};
    use windows::Media::Ocr::OcrEngine;
    use windows::Storage::Streams::DataWriter;
    use windows::Win32::System::WinRT::{RO_INIT_MULTITHREADED, RoInitialize};

    // Each tool call runs on a worker thread; join the multithreaded apartment (ignore
    // "already initialized" results).
    unsafe {
        let _ = RoInitialize(RO_INIT_MULTITHREADED);
    }
    let engine = OcrEngine::TryCreateFromUserProfileLanguages().map_err(|_| {
        anyhow::anyhow!("Windows OCR has no recognizer for your display languages. Add one in Settings → Time & language → Language → (language) → Options → Optical character recognition")
    })?;
    let max = OcrEngine::MaxImageDimension().unwrap_or(10_000);
    let img = if img.width() > max || img.height() > max {
        let s = max as f64 / img.width().max(img.height()) as f64;
        img.resize(
            (img.width() as f64 * s) as u32,
            (img.height() as f64 * s) as u32,
            image::imageops::FilterType::Triangle,
        )
    } else {
        img.clone()
    };
    let rgba = img.to_rgba8();
    let (w, h) = rgba.dimensions();
    let mut bgra = rgba.into_raw();
    for px in bgra.as_chunks_mut::<4>().0 {
        px.swap(0, 2);
        px[3] = 255;
    }
    let run = || -> windows::core::Result<String> {
        let bmp = SoftwareBitmap::CreateWithAlpha(
            BitmapPixelFormat::Bgra8,
            w as i32,
            h as i32,
            BitmapAlphaMode::Premultiplied,
        )?;
        let writer = DataWriter::new()?;
        writer.WriteBytes(&bgra)?;
        bmp.CopyFromBuffer(&writer.DetachBuffer()?)?;
        let result = engine.RecognizeAsync(&bmp)?.join()?;
        let mut out = String::new();
        for line in result.Lines()? {
            out += &line.Text()?.to_string_lossy();
            out.push('\n');
        }
        Ok(out)
    };
    run().map_err(|e| anyhow::anyhow!("Windows OCR failed: {e}"))
}

#[cfg(not(windows))]
fn platform(img: &DynamicImage) -> Result<String> {
    use anyhow::bail;
    use std::process::Command;
    let dir = std::env::temp_dir().join(format!("rustai-ocr-{}", uuid::Uuid::new_v4().simple()));
    std::fs::create_dir_all(&dir)?;
    let file = dir.join("page.png");
    img.save(&file)?;
    let out = Command::new("tesseract")
        .arg(&file)
        .arg("stdout")
        .arg("--psm")
        .arg("3")
        .output();
    let _ = std::fs::remove_dir_all(&dir);
    match out {
        Ok(o) if o.status.success() => Ok(String::from_utf8_lossy(&o.stdout).into_owned()),
        Ok(o) => bail!(
            "tesseract failed: {}",
            String::from_utf8_lossy(&o.stderr).trim()
        ),
        Err(_) => bail!(
            "OCR needs Tesseract, which is not installed. Install it with `brew install tesseract` (macOS) or `sudo apt install tesseract-ocr` (Debian/Ubuntu), then try again"
        ),
    }
}
