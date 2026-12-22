//! PDF text and metadata (PdfTool). Uses PDFium (downloaded once into rustAI's data folder, ~5 MB)
//! for accurate text extraction and page rendering; pages without a text layer (scans, photos of
//! documents, image-only exports) are rendered and OCR'd automatically.

use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use anyhow::{Context, Result, anyhow, bail};
use pdfium_render::prelude::*;

use super::files::{load, size};
use super::ocr;
use super::util::heading;
use crate::tools::{Access, Args, Ctx, Tool, Ty, opt, req};

/// PDFium build matching pdfium-render's `pdfium_latest` bindings.
const PDFIUM_BUILD: &str = "8179";

static PDFIUM: OnceLock<Pdfium> = OnceLock::new();
static INSTALL: Mutex<()> = Mutex::new(());

fn platform_asset() -> Result<(&'static str, &'static str)> {
    // (archive name, path of the library inside it)
    Ok(match (std::env::consts::OS, std::env::consts::ARCH) {
        ("windows", "x86_64") => ("pdfium-win-x64.tgz", "bin/pdfium.dll"),
        ("windows", "aarch64") => ("pdfium-win-arm64.tgz", "bin/pdfium.dll"),
        ("macos", "aarch64") => ("pdfium-mac-arm64.tgz", "lib/libpdfium.dylib"),
        ("macos", "x86_64") => ("pdfium-mac-x64.tgz", "lib/libpdfium.dylib"),
        ("linux", "x86_64") => ("pdfium-linux-x64.tgz", "lib/libpdfium.so"),
        ("linux", "aarch64") => ("pdfium-linux-arm64.tgz", "lib/libpdfium.so"),
        (os, arch) => bail!("no PDFium build for {os}/{arch}"),
    })
}

fn lib_path(data_dir: &Path) -> PathBuf {
    Pdfium::pdfium_platform_library_name_at_path(&data_dir.join("pdfium").join(PDFIUM_BUILD))
}

/// Download PDFium from the pdfium-binaries project on first use.
fn install(ctx: &Ctx, dest: &Path) -> Result<()> {
    if !ctx.policy.network {
        bail!(
            "reading PDFs needs the PDFium library, downloaded once (~5 MB) — but internet access is off (tools.network = false). Turn it on once, or place {} manually",
            dest.display()
        );
    }
    let (asset, inner) = platform_asset()?;
    let url = format!(
        "https://github.com/bblanchon/pdfium-binaries/releases/download/chromium%2F{PDFIUM_BUILD}/{asset}"
    );
    tracing::info!("downloading PDFium from {url}");
    let f = ctx.http.get(&url, 64 << 20)?;
    if f.status != 200 {
        bail!("PDFium download failed: HTTP {}", f.status);
    }
    let mut ar = tar::Archive::new(flate2::read::GzDecoder::new(&f.body[..]));
    std::fs::create_dir_all(dest.parent().unwrap())?;
    for e in ar.entries()? {
        let mut e = e?;
        if e.path()?.to_string_lossy().trim_start_matches("./") == inner {
            let tmp = dest.with_extension("part");
            e.unpack(&tmp)?;
            std::fs::rename(&tmp, dest)?;
            return Ok(());
        }
    }
    bail!("{inner} not found in {asset}")
}

pub fn pdfium(ctx: &Ctx) -> Result<&'static Pdfium> {
    if let Some(p) = PDFIUM.get() {
        return Ok(p);
    }
    let _g = INSTALL.lock().unwrap();
    if let Some(p) = PDFIUM.get() {
        return Ok(p);
    }
    let path = lib_path(&ctx.data_dir);
    if !path.exists() {
        install(ctx, &path).context("could not install PDFium")?;
    }
    let b = Pdfium::bind_to_library(&path)
        .map_err(|e| anyhow!("could not load {}: {e}", path.display()))?;
    Ok(PDFIUM.get_or_init(|| Pdfium::new(b)))
}

fn open<'a>(p: &'a Pdfium, bytes: &'a [u8], password: Option<&str>) -> Result<PdfDocument<'a>> {
    p.load_pdf_from_byte_slice(bytes, password)
        .map_err(|e| match e {
            PdfiumError::PdfiumLibraryInternalError(PdfiumInternalError::PasswordError) => {
                anyhow!(if password.is_some() {
                    "wrong password for this PDF"
                } else {
                    "this PDF is password-protected; pass its password"
                })
            }
            PdfiumError::PdfiumLibraryInternalError(PdfiumInternalError::FormatError) => {
                anyhow!("not a valid PDF (damaged or a different format)")
            }
            e => anyhow!("cannot open PDF: {e}"),
        })
}

/// A page's text layer laid out by position (like `pdftotext -layout`), from PDFium's text runs
/// and their boxes; `None` if the page has no text layer.
fn laid_out(page: &PdfPage) -> Option<String> {
    let text = page.text().ok()?;
    let height = page.height().value;
    let mut words: Vec<ocr::Word> = text
        .segments()
        .iter()
        .filter_map(|seg| {
            let b = seg.bounds();
            let t = seg.text().replace(['\r', '\n', '\u{2}'], " ");
            (!t.trim().is_empty()).then(|| ocr::Word {
                x: b.left().value,
                y: height - b.top().value,
                w: b.width().value,
                h: b.height().value,
                text: t,
            })
        })
        .collect();
    if words.is_empty() {
        return None;
    }
    // A short page (a slip, a receipt) often has its labels drawn rather than written: the
    // text layer holds the figures, but "First 60 days" and "Rest of the year" are graphics.
    // OCR the page too and add the words the text layer doesn't already have.
    let chars: usize = words.iter().map(|w| w.text.trim().len()).sum();
    if chars < SHORT_PAGE_CHARS
        && let Ok(found) = render(page).and_then(|img| ocr::words(&img, page.width().value))
    {
        words = ocr::merge(words, found);
    }
    Some(ocr::layout(&words, page.width().value))
}

/// Text-layer characters below which a page is OCR'd as well, for its drawn labels.
const SHORT_PAGE_CHARS: usize = 2500;

/// Render a page for OCR at ~200 dpi (capped).
fn render(page: &PdfPage) -> Result<image::DynamicImage> {
    let w_in = page.width().value / 72.0;
    let px = ((w_in * 200.0) as i32).clamp(800, 3400);
    let cfg = PdfRenderConfig::new()
        .set_target_width(px)
        .set_maximum_height(4400);
    page.render_with_config(&cfg)?
        .as_image()
        .map_err(|e| anyhow!("render failed: {e}"))
}

pub fn tools() -> Vec<Tool> {
    vec![
        Tool {
            name: "pdf_to_text",
            group: "documents",
            description: "Extract text from a PDF (local path, URL or base64:). Scanned / image-only pages are OCR'd automatically. Optional page range; forceOcr for garbled text layers.",
            keywords: "pdf read extract text document scan ocr pages summarize report paper",
            params: vec![
                req("source", Ty::Str, "file path, URL, or base64: content"),
                opt("startPage", Ty::Int, "first page (1-based)"),
                opt("endPage", Ty::Int, "last page (inclusive)"),
                opt("forceOcr", Ty::Bool, "OCR every page even if it has text"),
                opt("password", Ty::Str, "password for protected PDFs"),
            ],
            access: Access::ReadFiles,
            run: pdf_to_text,
        },
        Tool {
            name: "pdf_metadata",
            group: "documents",
            description: "PDF properties: title, author, dates, producer, page count and size, encryption, outline (bookmarks), and whether pages have a text layer or are scans.",
            keywords: "pdf metadata properties pages author title info outline bookmarks",
            params: vec![
                req("source", Ty::Str, "file path, URL, or base64: content"),
                opt("password", Ty::Str, "password for protected PDFs"),
            ],
            access: Access::ReadFiles,
            run: pdf_metadata,
        },
    ]
}

const MAX_OUT: usize = 120_000;

fn pdf_to_text(ctx: &Ctx, a: &Args) -> Result<String> {
    let src = load(ctx, &a.str("source")?)?;
    if !src.bytes.starts_with(b"%PDF")
        && !src.bytes[..src.bytes.len().min(1024)]
            .windows(4)
            .any(|w| w == b"%PDF")
    {
        bail!("{} is not a PDF", src.name);
    }
    let p = pdfium(ctx)?;
    let pw = a.opt_str("password");
    let doc = open(p, &src.bytes, pw.as_deref())?;
    let total = doc.pages().len() as i64;
    let start = a.opt_i64("startPage")?.filter(|x| *x > 0).unwrap_or(1);
    let end = a
        .opt_i64("endPage")?
        .filter(|x| *x > 0)
        .unwrap_or(total)
        .min(total);
    if start > end {
        bail!("page range {start}–{end} is empty (the PDF has {total} pages)");
    }
    let force = a.bool_or("forceOcr", false)?;
    let mut out = String::new();
    let (mut ocr_pages, mut empty_pages) = (Vec::new(), Vec::new());
    let mut ocr_err: Option<String> = None;
    let mut last = start;
    for i in start..=end {
        let page = doc.pages().get((i - 1) as _)?;
        let mut text = page.text().map(|t| t.all()).unwrap_or_default();
        // Forms read far better laid out: an amount stays under its column's heading.
        if let Some(laid) = laid_out(&page).filter(|t| !t.trim().is_empty()) {
            text = laid;
        }
        // OCR pages with no text layer, or a token one over an image (scans with a stamped header).
        let chars = text.split_whitespace().map(|w| w.len()).sum::<usize>();
        let thin = chars == 0
            || (chars < 25
                && page
                    .objects()
                    .iter()
                    .any(|o| o.object_type() == PdfPageObjectType::Image));
        if (force || thin) && ocr_err.is_none() {
            match render(&page).and_then(|img| ocr::recognize(&img)) {
                Ok(t) if !t.trim().is_empty() => {
                    text = t;
                    ocr_pages.push(i);
                }
                Ok(_) => {}
                Err(e) => ocr_err = Some(e.to_string()),
            }
        }
        if text.trim().is_empty() {
            empty_pages.push(i);
        }
        let clean: String = text
            .replace('\r', "\n")
            .replace('\u{2}', "")
            .lines()
            .map(str::trim_end)
            .collect::<Vec<_>>()
            .join("\n");
        // Blank lines off, but not the first line's indentation: it places a laid-out column.
        out += &format!(
            "\n--- Page {i} ---\n{}\n",
            clean.trim_matches('\n').trim_end()
        );
        last = i;
        if out.len() > MAX_OUT {
            break;
        }
    }
    let mut head = heading("PDF Text")
        + &format!(
            "Source: {}\nPages: {total} total, extracted {start}–{last}\n",
            src.name,
        );
    if !ocr_pages.is_empty() {
        head += &format!(
            "OCR ({}) used on page(s): {}\n",
            ocr::engine_name(),
            ranges(&ocr_pages)
        );
    }
    if !empty_pages.is_empty() {
        head += &format!("No text found on page(s): {}\n", ranges(&empty_pages));
    }
    if let Some(e) = ocr_err {
        head += &format!("OCR unavailable: {e}\n");
    }
    if last < end {
        head += &format!(
            "Output limit reached — continue with startPage={}\n",
            last + 1
        );
    }
    Ok(head + &out)
}

/// [1,2,3,5] → "1–3, 5"
fn ranges(v: &[i64]) -> String {
    let mut parts = Vec::new();
    let mut i = 0;
    while i < v.len() {
        let mut j = i;
        while j + 1 < v.len() && v[j + 1] == v[j] + 1 {
            j += 1;
        }
        parts.push(if i == j {
            v[i].to_string()
        } else {
            format!("{}–{}", v[i], v[j])
        });
        i = j + 1;
    }
    parts.join(", ")
}

fn pdf_date(s: &str) -> String {
    // D:YYYYMMDDHHmmSS+HH'mm'
    let t = s.trim_start_matches("D:");
    if t.len() >= 8 && t[..8].chars().all(|c| c.is_ascii_digit()) {
        let mut out = format!("{}-{}-{}", &t[..4], &t[4..6], &t[6..8]);
        if t.len() >= 12 && t[8..12].chars().all(|c| c.is_ascii_digit()) {
            out += &format!(" {}:{}", &t[8..10], &t[10..12]);
        }
        return out;
    }
    s.to_string()
}

fn pdf_metadata(ctx: &Ctx, a: &Args) -> Result<String> {
    let src = load(ctx, &a.str("source")?)?;
    let p = pdfium(ctx)?;
    let pw = a.opt_str("password");
    let doc = open(p, &src.bytes, pw.as_deref())?;
    let m = doc.metadata();
    let tag = |t: PdfDocumentMetadataTagType| {
        m.get(t)
            .map(|x| x.value().trim().to_string())
            .filter(|v| !v.is_empty())
    };
    let mut s = heading("PDF Metadata")
        + &format!(
            "Source: {}\nFile size: {}\n",
            src.name,
            size(src.bytes.len() as u64)
        );
    for (label, t, date) in [
        ("Title", PdfDocumentMetadataTagType::Title, false),
        ("Author", PdfDocumentMetadataTagType::Author, false),
        ("Subject", PdfDocumentMetadataTagType::Subject, false),
        ("Keywords", PdfDocumentMetadataTagType::Keywords, false),
        ("Creator", PdfDocumentMetadataTagType::Creator, false),
        ("Producer", PdfDocumentMetadataTagType::Producer, false),
        ("Created", PdfDocumentMetadataTagType::CreationDate, true),
        (
            "Modified",
            PdfDocumentMetadataTagType::ModificationDate,
            true,
        ),
    ] {
        if let Some(v) = tag(t) {
            s += &format!("{label}: {}\n", if date { pdf_date(&v) } else { v });
        }
    }
    let pages = doc.pages();
    let n = pages.len();
    s += &format!("PDF version: {:?}\nPages: {n}\n", doc.version())
        .replace("Pdf1_", "1.")
        .replace("Pdf2_", "2.");
    if n > 0 {
        let first = pages.get(0)?;
        let (w, h) = (first.width().value, first.height().value);
        let name = match ((w.min(h)).round() as i32, (w.max(h)).round() as i32) {
            (612, 792) => " (US Letter)",
            (595, 842) => " (A4)",
            (612, 1008) => " (US Legal)",
            (842, 1191) => " (A3)",
            _ => "",
        };
        s += &format!(
            "Page size: {:.1} × {:.1} in{name}{}\n",
            w / 72.0,
            h / 72.0,
            if w > h { ", landscape" } else { "" }
        );
        // Sample up to 5 pages for a text layer.
        let sample: Vec<i32> = (0..n).take(5).collect();
        let with_text = sample
            .iter()
            .filter(|i| {
                pages
                    .get(**i as _)
                    .ok()
                    .map(|p| {
                        p.text()
                            .map(|t| !t.all().trim().is_empty())
                            .unwrap_or(false)
                    })
                    .unwrap_or(false)
            })
            .count();
        s += &format!(
            "Text layer: {}\n",
            match with_text {
                0 => "none in sampled pages — likely scanned; pdf_to_text will OCR it",
                x if x == sample.len() => "yes",
                _ => "partial (some pages are images; pdf_to_text OCRs those)",
            }
        );
    }
    let perms = doc.permissions();
    match perms.security_handler_revision() {
        Ok(PdfSecurityHandlerRevision::Unprotected) | Err(_) => s += "Encrypted: no\n",
        Ok(rev) => s += &format!("Encrypted: yes ({rev:?})\n"),
    }
    let marks: Vec<String> = doc
        .bookmarks()
        .iter()
        .take(40)
        .filter_map(|b| b.title())
        .collect();
    if !marks.is_empty() {
        s += &format!(
            "\nOutline:\n{}",
            marks
                .iter()
                .map(|t| format!("  • {t}\n"))
                .collect::<String>()
        );
    }
    Ok(s.trim_end().to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn helpers() {
        assert_eq!(ranges(&[1, 2, 3, 5, 7, 8]), "1–3, 5, 7–8");
        assert_eq!(pdf_date("D:20240131143000+01'00'"), "2024-01-31 14:30");
    }

    /// Minimal one-page PDF whose only content is a JPEG (no text layer).
    fn image_pdf(jpeg: &[u8], w: u32, h: u32) -> Vec<u8> {
        let mut out: Vec<u8> = b"%PDF-1.4\n".to_vec();
        let mut offs = Vec::new();
        let content = format!("q 612 0 0 {} 0 0 cm /Im0 Do Q", 612 * h / w);
        let objs: Vec<Vec<u8>> = vec![
            b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
            format!("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 {}] /Resources << /XObject << /Im0 4 0 R >> >> /Contents 5 0 R >>", 612 * h / w).into_bytes(),
            [format!("<< /Type /XObject /Subtype /Image /Width {w} /Height {h} /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode /Length {} >>\nstream\n", jpeg.len()).into_bytes(), jpeg.to_vec(), b"\nendstream".to_vec()].concat(),
            [format!("<< /Length {} >>\nstream\n", content.len()).into_bytes(), content.into_bytes(), b"\nendstream".to_vec()].concat(),
        ];
        for (i, o) in objs.iter().enumerate() {
            offs.push(out.len());
            out.extend(format!("{} 0 obj\n", i + 1).into_bytes());
            out.extend(o);
            out.extend(b"\nendobj\n");
        }
        let xref = out.len();
        out.extend(format!("xref\n0 {}\n0000000000 65535 f \n", objs.len() + 1).into_bytes());
        for o in offs {
            out.extend(format!("{o:010} 00000 n \n").into_bytes());
        }
        out.extend(
            format!(
                "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
                objs.len() + 1
            )
            .into_bytes(),
        );
        out
    }

    /// Downloads PDFium on first run. `cargo test -p rustai pdf_live -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn pdf_live() {
        use base64::Engine;
        let ctx = Ctx::test();
        let url = "https://www.w3.org/WAI/ER/tests/xhtml/testfiles/resources/pdf/dummy.pdf";
        let t = pdf_to_text(&ctx, &Args::of(serde_json::json!({"source": url}))).unwrap();
        println!("{t}");
        assert!(t.contains("Dummy PDF file") && !t.contains("OCR ("), "{t}");
        let m = pdf_metadata(&ctx, &Args::of(serde_json::json!({"source": url}))).unwrap();
        println!("{m}");
        assert!(
            m.contains("Pages: 1") && m.contains("Text layer: yes") && m.contains("Encrypted: no"),
            "{m}"
        );
        // Scanned-style PDF: render page 1 to JPEG, wrap it in an image-only PDF, OCR it back.
        let bytes = ctx.http.get(url, 1 << 20).unwrap().body;
        let p = pdfium(&ctx).unwrap();
        let doc = open(p, &bytes, None).unwrap();
        let img = render(&doc.pages().get(0).unwrap()).unwrap().to_rgb8();
        let mut jpg = Vec::new();
        image::codecs::jpeg::JpegEncoder::new_with_quality(&mut jpg, 90)
            .encode_image(&img)
            .unwrap();
        let scan = image_pdf(&jpg, img.width(), img.height());
        let b64 = format!(
            "base64:{}",
            base64::engine::general_purpose::STANDARD.encode(&scan)
        );
        let o = pdf_to_text(&ctx, &Args::of(serde_json::json!({"source": b64}))).unwrap();
        println!("{o}");
        assert!(
            o.contains("OCR (") && o.to_lowercase().contains("dummy pdf"),
            "{o}"
        );
    }
}
