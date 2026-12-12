//! File-system tools (FileSystemTool) and the shared loader used by document tools: a local path
//! (checked against the read policy), an http(s) URL (network policy + SSRF guard) or
//! `base64:` / `data:` content.

use std::path::Path;
use std::time::SystemTime;

use anyhow::{Context, Result, anyhow, bail};
use base64::Engine;

use super::util::{clip, heading};
use crate::tools::net::MAX_DOC_BYTES;
use crate::tools::{Access, Args, Ctx, Tool, Ty, opt, req};

pub struct Source {
    /// What to show the user: file name or URL.
    pub name: String,
    /// Lower-case extension guess ("pdf", "docx", …), may be empty.
    pub ext: String,
    pub bytes: Vec<u8>,
}

fn ext_of(s: &str) -> String {
    let s = s.split(['?', '#']).next().unwrap_or(s);
    Path::new(s)
        .extension()
        .map(|e| e.to_string_lossy().to_lowercase())
        .unwrap_or_default()
}

pub fn load(ctx: &Ctx, source: &str) -> Result<Source> {
    let s = source.trim().trim_matches('"');
    if s.is_empty() {
        bail!("source must not be blank");
    }
    if let Some(b) = s.strip_prefix("base64:") {
        let bytes = base64::engine::general_purpose::STANDARD
            .decode(b.trim().replace(['\n', '\r', ' '], ""))
            .map_err(|e| anyhow!("invalid base64 content: {e}"))?;
        return Ok(Source {
            name: "(base64 content)".into(),
            ext: sniff(&bytes).into(),
            bytes,
        });
    }
    if let Some(rest) = s.strip_prefix("data:") {
        let (meta, data) = rest
            .split_once(',')
            .ok_or_else(|| anyhow!("malformed data: URL"))?;
        if !meta.ends_with(";base64") {
            bail!("only base64 data: URLs are supported");
        }
        let bytes = base64::engine::general_purpose::STANDARD
            .decode(data.trim())
            .map_err(|e| anyhow!("invalid base64 in data: URL: {e}"))?;
        return Ok(Source {
            name: "(inline data)".into(),
            ext: sniff(&bytes).into(),
            bytes,
        });
    }
    if s.starts_with("http://") || s.starts_with("https://") {
        if !ctx.policy.network {
            bail!("internet access is turned off (tools.network = false), so URLs can't be loaded");
        }
        let f = ctx.http.get(s, MAX_DOC_BYTES)?;
        if f.status >= 400 {
            bail!("HTTP {} from {}", f.status, f.url);
        }
        let mut ext = ext_of(&f.url);
        if ext.is_empty() || ext.len() > 5 {
            ext = sniff(&f.body).into();
        }
        return Ok(Source {
            name: f.url.clone(),
            ext,
            bytes: f.body,
        });
    }
    let p = ctx.readable(s)?;
    let meta = std::fs::metadata(&p).with_context(|| format!("cannot open {}", p.display()))?;
    if meta.is_dir() {
        bail!("{} is a folder; use list_directory", p.display());
    }
    if meta.len() as usize > MAX_DOC_BYTES {
        bail!(
            "{} is {:.0} MB, over the {} MB limit",
            p.display(),
            meta.len() as f64 / 1e6,
            MAX_DOC_BYTES >> 20
        );
    }
    let bytes = std::fs::read(&p).with_context(|| format!("cannot read {}", p.display()))?;
    let mut ext = ext_of(&p.to_string_lossy());
    if ext.is_empty() {
        ext = sniff(&bytes).into();
    }
    Ok(Source {
        name: p.display().to_string(),
        ext,
        bytes,
    })
}

/// Guess a type from magic bytes.
pub fn sniff(b: &[u8]) -> &'static str {
    match b {
        [0x25, 0x50, 0x44, 0x46, ..] => "pdf",
        [0x89, b'P', b'N', b'G', ..] => "png",
        [0xFF, 0xD8, 0xFF, ..] => "jpg",
        [b'G', b'I', b'F', b'8', ..] => "gif",
        [b'B', b'M', ..] => "bmp",
        [
            b'R',
            b'I',
            b'F',
            b'F',
            _,
            _,
            _,
            _,
            b'W',
            b'E',
            b'B',
            b'P',
            ..,
        ] => "webp",
        [0xD0, 0xCF, 0x11, 0xE0, ..] => "ole", // legacy .doc/.xls
        [b'P', b'K', 3, 4, ..] => {
            let head = &b[..b.len().min(4096)];
            let has = |n: &[u8]| head.windows(n.len()).any(|w| w == n);
            if has(b"word/") {
                "docx"
            } else if has(b"xl/") {
                "xlsx"
            } else if has(b"ppt/") {
                "pptx"
            } else if has(b"opendocument.text") {
                "odt"
            } else if has(b"opendocument.spreadsheet") {
                "ods"
            } else {
                "zip"
            }
        }
        [b'{', b'\\', b'r', b't', b'f', ..] => "rtf",
        _ => "",
    }
}

pub fn size(n: u64) -> String {
    match n {
        n if n >= 1 << 30 => format!("{:.2} GB", n as f64 / (1u64 << 30) as f64),
        n if n >= 1 << 20 => format!("{:.1} MB", n as f64 / (1u64 << 20) as f64),
        n if n >= 1 << 10 => format!("{:.1} KB", n as f64 / 1024.0),
        n => format!("{n} B"),
    }
}

fn when(t: std::io::Result<SystemTime>) -> String {
    t.ok()
        .map(|t| {
            chrono::DateTime::<chrono::Local>::from(t)
                .format("%Y-%m-%d %H:%M")
                .to_string()
        })
        .unwrap_or_default()
}

/// Glob with *, ? and {a,b}; case-insensitive.
pub fn glob(pat: &str, name: &str) -> bool {
    if let (Some(a), Some(b)) = (pat.find('{'), pat.find('}'))
        && a < b
    {
        return pat[a + 1..b]
            .split(',')
            .any(|alt| glob(&format!("{}{alt}{}", &pat[..a], &pat[b + 1..]), name));
    }
    fn m(p: &[char], n: &[char]) -> bool {
        match (p.first(), n.first()) {
            (None, None) => true,
            (Some('*'), _) => m(&p[1..], n) || (!n.is_empty() && m(p, &n[1..])),
            (Some('?'), Some(_)) => m(&p[1..], &n[1..]),
            (Some(a), Some(b)) => a.eq_ignore_ascii_case(b) && m(&p[1..], &n[1..]),
            _ => false,
        }
    }
    let p: Vec<char> = pat.chars().collect();
    let n: Vec<char> = name.chars().collect();
    m(&p, &n)
}

pub fn tools() -> Vec<Tool> {
    vec![
        Tool {
            name: "list_directory",
            group: "files",
            description: "List files and folders in an allowed folder (the project folder rustAI runs in, Documents, Downloads, Desktop by default; relative paths are inside the project folder), with sizes and dates; optional glob filter and recursion.",
            keywords: "list files folder directory documents downloads desktop find file ls dir",
            params: vec![
                req(
                    "path",
                    Ty::Str,
                    "folder, e.g. ~/Documents or C:/Users/me/Downloads",
                ),
                opt(
                    "pattern",
                    Ty::Str,
                    "glob filter, e.g. *.pdf or *.{xlsx,csv}",
                ),
                opt("depth", Ty::Int, "recursion depth (default 1, max 5)"),
                opt(
                    "includeHidden",
                    Ty::Bool,
                    "include hidden entries (default false)",
                ),
            ],
            access: Access::ReadFiles,
            run: list_directory,
        },
        Tool {
            name: "file_info",
            group: "files",
            description: "Details about a file or folder: type, size, dates, and for folders the number of items.",
            keywords: "file info size modified date properties exists",
            params: vec![req("path", Ty::Str, "file or folder path")],
            access: Access::ReadFiles,
            run: file_info,
        },
        Tool {
            name: "read_text_file",
            group: "files",
            description: "Read a plain-text file (.txt .md .csv .json .log .xml .yaml, source code…) from an allowed folder. Use pdf_to_text / doc_to_text / excel_to_text for binary documents.",
            keywords: "read text file open contents txt md csv json log code notes",
            params: vec![
                req("path", Ty::Str, "file path"),
                opt(
                    "maxChars",
                    Ty::Int,
                    "characters to return (default 20000, 0 = up to 200000)",
                ),
                opt("startLine", Ty::Int, "first line to return (1-based)"),
            ],
            access: Access::ReadFiles,
            run: read_text_file,
        },
    ]
}

fn list_directory(ctx: &Ctx, a: &Args) -> Result<String> {
    let root = ctx.readable(&a.str("path")?)?;
    if !root.is_dir() {
        bail!("{} is not a folder", root.display());
    }
    let pat = a
        .opt_str("pattern")
        .filter(|p| !p.trim().is_empty() && p.trim() != "*");
    let depth = a.opt_i64("depth")?.unwrap_or(1).clamp(1, 5) as usize;
    let hidden = a.bool_or("includeHidden", false)?;
    let mut lines = Vec::new();
    let (mut files, mut dirs, mut bytes) = (0usize, 0usize, 0u64);
    let mut stack = vec![(root.clone(), 0usize)];
    while let Some((dir, d)) = stack.pop() {
        let mut entries: Vec<_> = match std::fs::read_dir(&dir) {
            Ok(r) => r.filter_map(|e| e.ok()).collect(),
            Err(e) => {
                lines.push(format!("  (cannot read {}: {e})", dir.display()));
                continue;
            }
        };
        entries.sort_by_key(|e| {
            (
                !e.path().is_dir(),
                e.file_name().to_string_lossy().to_lowercase(),
            )
        });
        for e in entries {
            let name = e.file_name().to_string_lossy().to_string();
            if !hidden
                && (name.starts_with('.')
                    || name.eq_ignore_ascii_case("desktop.ini")
                    || name.eq_ignore_ascii_case("thumbs.db"))
            {
                continue;
            }
            let path = e.path();
            // Re-check each entry so denied subfolders (secrets, rustAI data) stay hidden.
            if ctx.readable(&path.to_string_lossy()).is_err() {
                continue;
            }
            let Ok(meta) = e.metadata() else { continue };
            let rel = path
                .strip_prefix(&root)
                .unwrap_or(&path)
                .to_string_lossy()
                .replace('\\', "/");
            if meta.is_dir() {
                if pat.is_none() {
                    dirs += 1;
                    lines.push(format!("  [DIR]  {rel}/"));
                }
                if d + 1 < depth {
                    stack.push((path, d + 1));
                }
            } else {
                if pat.as_ref().is_some_and(|p| !glob(p.trim(), &name)) {
                    continue;
                }
                files += 1;
                bytes += meta.len();
                lines.push(format!(
                    "  {:>9}  {}  {rel}",
                    size(meta.len()),
                    when(meta.modified())
                ));
            }
            if lines.len() >= 1000 {
                break;
            }
        }
        if lines.len() >= 1000 {
            lines.push("  … stopped after 1000 entries".into());
            break;
        }
    }
    Ok(format!(
        "{}Folder: {}\n{} file(s) ({}), {} folder(s){}\n\n{}",
        heading("Directory Listing"),
        root.display(),
        files,
        size(bytes),
        dirs,
        pat.map(|p| format!(", filter {p}")).unwrap_or_default(),
        if lines.is_empty() {
            "  (empty)".to_string()
        } else {
            lines.join("\n")
        }
    ))
}

fn file_info(ctx: &Ctx, a: &Args) -> Result<String> {
    let p = ctx.readable(&a.str("path")?)?;
    let m = std::fs::metadata(&p).with_context(|| format!("{} does not exist", p.display()))?;
    let mut s = heading("File Info")
        + &format!(
            "Path: {}\nType: {}\n",
            p.display(),
            if m.is_dir() { "folder" } else { "file" }
        );
    if m.is_dir() {
        let n = std::fs::read_dir(&p).map(|r| r.count()).unwrap_or(0);
        s += &format!("Items: {n}\n");
    } else {
        let head: Vec<u8> = std::fs::read(&p)
            .map(|b| b.into_iter().take(4096).collect())
            .unwrap_or_default();
        let kind = sniff(&head);
        s += &format!(
            "Size: {} ({} bytes)\nExtension: {}\n",
            size(m.len()),
            m.len(),
            ext_of(&p.to_string_lossy())
        );
        if !kind.is_empty() {
            s += &format!("Detected format: {kind}\n");
        } else if !head.is_empty() && std::str::from_utf8(&head).is_ok() {
            s += "Detected format: text (UTF-8)\n";
        }
    }
    s += &format!(
        "Modified: {}\nCreated: {}\nRead-only: {}",
        when(m.modified()),
        when(m.created()),
        m.permissions().readonly()
    );
    Ok(s)
}

/// Decode text: BOM-aware UTF-8/UTF-16, falling back to Windows-1252-ish Latin-1.
pub fn decode_text(b: &[u8]) -> String {
    if let Some(r) = b.strip_prefix(&[0xEF, 0xBB, 0xBF]) {
        return String::from_utf8_lossy(r).into_owned();
    }
    let utf16 = |r: &[u8], le: bool| {
        let u: Vec<u16> = r
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| {
                if le {
                    u16::from_le_bytes(*c)
                } else {
                    u16::from_be_bytes(*c)
                }
            })
            .collect();
        String::from_utf16_lossy(&u)
    };
    if let Some(r) = b.strip_prefix(&[0xFF, 0xFE]) {
        return utf16(r, true);
    }
    if let Some(r) = b.strip_prefix(&[0xFE, 0xFF]) {
        return utf16(r, false);
    }
    match std::str::from_utf8(b) {
        Ok(s) => s.to_string(),
        Err(_) => b.iter().map(|&c| c as char).collect(),
    }
}

fn read_text_file(ctx: &Ctx, a: &Args) -> Result<String> {
    let src = load(ctx, &a.str("path")?)?;
    if matches!(
        src.ext.as_str(),
        "pdf"
            | "docx"
            | "doc"
            | "xlsx"
            | "xls"
            | "pptx"
            | "odt"
            | "ods"
            | "png"
            | "jpg"
            | "jpeg"
            | "gif"
            | "webp"
            | "zip"
            | "exe"
            | "dll"
    ) {
        let tool = match src.ext.as_str() {
            "pdf" => "pdf_to_text",
            "xlsx" | "xls" | "ods" => "excel_to_text",
            "png" | "jpg" | "jpeg" | "gif" | "webp" => "image_to_text",
            "zip" | "exe" | "dll" => "nothing (binary file)",
            _ => "doc_to_text",
        };
        bail!("{} is a binary .{} file; use {tool}", src.name, src.ext);
    }
    if src.bytes.iter().take(8000).filter(|b| **b == 0).count() > 8
        && !src.bytes.starts_with(&[0xFF, 0xFE])
        && !src.bytes.starts_with(&[0xFE, 0xFF])
    {
        bail!("{} looks like a binary file", src.name);
    }
    let text = decode_text(&src.bytes);
    let max = match a.opt_i64("maxChars")?.unwrap_or(20_000) {
        0 => 200_000,
        n => n.clamp(100, 200_000) as usize,
    };
    let start = a.opt_i64("startLine")?.unwrap_or(1).max(1) as usize;
    let total_lines = text.lines().count();
    let body: String = if start > 1 {
        text.lines().skip(start - 1).collect::<Vec<_>>().join("\n")
    } else {
        text.clone()
    };
    let chars = body.chars().count();
    Ok(format!(
        "{}File: {}\nSize: {} · {total_lines} lines{}{}\n\n{}",
        heading("Text File"),
        src.name,
        size(src.bytes.len() as u64),
        if start > 1 {
            format!(" · from line {start}")
        } else {
            String::new()
        },
        if chars > max {
            format!(" · showing {max} of {chars} chars (use startLine to continue)")
        } else {
            String::new()
        },
        clip(&body, max)
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn helpers() {
        assert!(
            glob("*.{xlsx,csv}", "Budget.XLSX")
                && glob("report-??.pdf", "report-01.pdf")
                && !glob("*.pdf", "a.pdfx")
        );
        assert_eq!(sniff(b"%PDF-1.7"), "pdf");
        assert_eq!(decode_text(&[0xFF, 0xFE, b'h', 0, b'i', 0]), "hi");
        assert_eq!(decode_text(&[b'c', b'a', b'f', 0xE9]), "café");
        assert_eq!(size(1536), "1.5 KB");
    }
}
