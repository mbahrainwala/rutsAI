//! OCR for scanned PDFs and images. Windows uses the built-in Windows.Media.Ocr engine (no
//! download, runs on the CPU); macOS/Linux use the `tesseract` command if it is installed.

use anyhow::Result;
use image::DynamicImage;

/// Recognize text in an image. Large images are scaled down to the engine's limit; tiny ones up.
/// The words are laid out by where they are on the page, like `pdftotext -layout`, so a form's
/// box number stays on the line of its amount and columns stay apart.
pub fn recognize(img: &DynamicImage) -> Result<String> {
    let img = prepare(img);
    let words = platform(&img)?;
    Ok(layout(&words, img.width() as f32))
}

/// The words in an image with their boxes, scaled so the image is `width` units wide (e.g. the
/// page's width in PDF points, to merge them with the page's text layer).
pub(super) fn words(img: &DynamicImage, width: f32) -> Result<Vec<Word>> {
    let img = prepare(img);
    let k = width / img.width().max(1) as f32;
    Ok(platform(&img)?
        .into_iter()
        .map(|w| Word {
            x: w.x * k,
            y: w.y * k,
            w: w.w * k,
            h: w.h * k,
            text: w.text,
        })
        .collect())
}

/// `extra` words whose centre isn't inside any of `base`'s boxes, added to `base`: labels that
/// OCR found on a drawn form, next to the text layer's exact figures.
pub(super) fn merge(mut base: Vec<Word>, extra: Vec<Word>) -> Vec<Word> {
    let pad = 1.0;
    let covered = |e: &Word| {
        let (cx, cy) = (e.x + e.w / 2.0, e.y + e.h / 2.0);
        base.iter().any(|b| {
            cx >= b.x - pad && cx <= b.x + b.w + pad && cy >= b.y - pad && cy <= b.y + b.h + pad
        })
    };
    let add: Vec<Word> = extra.into_iter().filter(|e| !covered(e)).collect();
    base.extend(add);
    base
}

/// One recognized word and its box on the page, in pixels.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Word {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
    pub text: String,
}

/// Most columns a laid-out line gets: wider pages are scaled down to it.
const MAX_COLUMNS: f32 = 160.0;

fn median(mut v: Vec<f32>) -> f32 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(f32::total_cmp);
    v[v.len() / 2]
}

/// Words → text: rows of words whose centres are at the same height, each word at the column
/// its left edge is at (one character a column, the page's median character width), a blank
/// line where rows are far apart.
pub(super) fn layout(words: &[Word], page_width: f32) -> String {
    let words: Vec<&Word> = words.iter().filter(|w| !w.text.trim().is_empty()).collect();
    if words.is_empty() {
        return String::new();
    }
    let line_h = median(words.iter().map(|w| w.h).collect()).max(1.0);
    let char_w = median(
        words
            .iter()
            .map(|w| w.w / w.text.chars().count().max(1) as f32)
            .collect(),
    )
    .max(1.0);
    let cols_per_px = (1.0 / char_w).min(MAX_COLUMNS / page_width.max(1.0));

    let mut sorted = words.clone();
    sorted.sort_by(|a, b| (a.y + a.h / 2.0).total_cmp(&(b.y + b.h / 2.0)));
    // Rows: a word joins the row whose centre is within half a line of its own.
    let mut rows: Vec<(f32, Vec<&Word>)> = Vec::new();
    for w in sorted {
        let c = w.y + w.h / 2.0;
        match rows.last_mut() {
            Some((rc, row)) if (c - *rc).abs() <= line_h * 0.5 => {
                row.push(w);
                *rc = row.iter().map(|w| w.y + w.h / 2.0).sum::<f32>() / row.len() as f32;
            }
            _ => rows.push((c, vec![w])),
        }
    }
    let mut out = String::new();
    let mut prev: Option<f32> = None;
    for (c, mut row) in rows {
        if prev.is_some_and(|p| c - p > line_h * 2.2) {
            out.push('\n');
        }
        prev = Some(c);
        row.sort_by(|a, b| a.x.total_cmp(&b.x));
        let mut line = String::new();
        let mut col = 0usize;
        for w in row {
            let want = (w.x * cols_per_px).round() as usize;
            let gap = if line.is_empty() {
                want
            } else {
                want.saturating_sub(col).max(1)
            };
            line.extend(std::iter::repeat_n(' ', gap));
            line.push_str(w.text.trim());
            col = line.chars().count();
        }
        out.push_str(line.trim_end());
        out.push('\n');
    }
    out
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
fn platform(img: &DynamicImage) -> Result<Vec<Word>> {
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
    let run = || -> windows::core::Result<Vec<Word>> {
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
        let mut out = Vec::new();
        for line in result.Lines()? {
            for word in line.Words()? {
                let r = word.BoundingRect()?;
                out.push(Word {
                    x: r.X,
                    y: r.Y,
                    w: r.Width,
                    h: r.Height,
                    text: word.Text()?.to_string_lossy(),
                });
            }
        }
        Ok(out)
    };
    run().map_err(|e| anyhow::anyhow!("Windows OCR failed: {e}"))
}

#[cfg(not(windows))]
fn platform(img: &DynamicImage) -> Result<Vec<Word>> {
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
        .arg("tsv")
        .output();
    let _ = std::fs::remove_dir_all(&dir);
    match out {
        Ok(o) if o.status.success() => Ok(tsv_words(&String::from_utf8_lossy(&o.stdout))),
        Ok(o) => bail!(
            "tesseract failed: {}",
            String::from_utf8_lossy(&o.stderr).trim()
        ),
        Err(_) => bail!(
            "OCR needs Tesseract, which is not installed. Install it with `brew install tesseract` (macOS) or `sudo apt install tesseract-ocr` (Debian/Ubuntu), then try again"
        ),
    }
}

/// Tesseract's TSV output → words (level 5 rows: left, top, width, height, …, text).
#[cfg_attr(windows, allow(dead_code))]
fn tsv_words(tsv: &str) -> Vec<Word> {
    tsv.lines()
        .skip(1)
        .filter_map(|l| {
            let f: Vec<&str> = l.split('\t').collect();
            if f.len() < 12 || f[0] != "5" || f[11].trim().is_empty() {
                return None;
            }
            let n = |i: usize| f[i].parse::<f32>().ok();
            Some(Word {
                x: n(6)?,
                y: n(7)?,
                w: n(8)?,
                h: n(9)?,
                text: f[11].to_string(),
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn w(x: f32, y: f32, text: &str) -> Word {
        Word {
            x,
            y,
            w: text.chars().count() as f32 * 10.0,
            h: 20.0,
            text: text.into(),
        }
    }

    #[test]
    fn lays_out_a_form_by_position() {
        // A T4 row as Windows OCR returns it: in no useful order, labels and boxes mixed.
        let words = vec![
            w(700.0, 102.0, "55094"),
            w(400.0, 60.0, "Employment"),
            w(10.0, 300.0, "SMITH"),
            w(350.0, 100.0, "14"),
            w(400.0, 98.0, "210950"),
            w(470.0, 101.0, "43"),
            w(650.0, 100.0, "22"),
            w(760.0, 99.0, "99"),
            w(510.0, 60.0, "income"),
        ];
        let text = layout(&words, 1000.0);
        let lines: Vec<&str> = text.lines().collect();
        assert!(
            lines[0].trim_start().starts_with("Employment income"),
            "{text}"
        );
        // Box number, amount and the next box on one line, in order.
        let row = lines[1];
        let at = |s: &str| row.find(s).unwrap_or_else(|| panic!("{s} not in {row:?}"));
        assert!(
            at("14") < at("210950") && at("210950") < at("43") && at("43") < at("22"),
            "{text}"
        );
        assert!(at("22") < at("55094") && at("55094") < at("99"));
        // Far below: after a blank line.
        assert_eq!(lines[2], "");
        assert!(lines[3].trim() == "SMITH");
        // Columns: "Employment" starts where "210950" does, a line apart.
        assert_eq!(
            lines[0].find("Employment"),
            Some(row.find("210950").unwrap())
        );
    }

    #[test]
    fn merges_drawn_labels_with_the_text_layer() {
        // The text layer has the amount; OCR also reads it (slightly off) and the drawn heading.
        let base = vec![w(300.0, 100.0, "$500.00")];
        let ocr = vec![w(302.0, 101.0, "$5OO.OO"), w(300.0, 70.0, "Remainder")];
        let all = merge(base, ocr);
        assert_eq!(all.len(), 2);
        let text = layout(&all, 1000.0);
        assert!(text.contains("Remainder") && text.contains("$500.00") && !text.contains("5OO"));
        // Heading above the amount, in its column.
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(
            lines[0].find("Remainder"),
            lines[1].find("$500.00"),
            "{text}"
        );
    }

    #[test]
    fn reads_tesseract_tsv() {
        let tsv = "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext\n\
                   4\t1\t1\t1\t1\t0\t5\t5\t100\t20\t-1\t\n\
                   5\t1\t1\t1\t1\t1\t10\t20\t30\t12\t95\t14\n\
                   5\t1\t1\t1\t1\t2\t50\t20\t60\t12\t93\t210950.43\n";
        let words = tsv_words(tsv);
        assert_eq!(words.len(), 2);
        assert_eq!(words[1].text, "210950.43");
        let text = layout(&words, 200.0);
        let parts: Vec<&str> = text.split_whitespace().collect();
        assert_eq!(parts, ["14", "210950.43"]);
    }
}
