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
            description: "Read a plain-text file (.txt .md .csv .json .log .xml .yaml, source code…) from an allowed folder; PDFs, Office documents and images are converted to text as read_file does.",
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
        Tool {
            name: "write_text_file",
            group: "files",
            description: "Create or overwrite a plain-text file (.txt .md .csv .json .html, source code such as .py .java .c .cpp .js .go .rs, scripts, config) in the folder rustAI is running in. Relative paths go inside it, and missing sub-folders are created (e.g. docs/notes.md). To change part of an existing file, use edit_file instead. Use doc_create / excel_create for Word and Excel files.",
            keywords: "write create save new text file notes code script markdown txt md csv json html output export",
            params: vec![
                req(
                    "path",
                    Ty::Str,
                    "path relative to the current folder, e.g. notes.md or src/utils/helpers.py",
                ),
                req("content", Ty::Str, "the full text to write"),
                opt(
                    "append",
                    Ty::Bool,
                    "add to the end of the file instead of replacing it (default false)",
                ),
            ],
            access: Access::WriteFiles,
            run: write_text_file,
        },
        Tool {
            name: "edit_file",
            group: "files",
            description: "Change part of an existing text or code file in the project folder: replaces old_text (copied exactly from read_file output, with enough surrounding lines to be unique) with new_text. Use it to fix or extend a file without rewriting all of it; use write_text_file for new files or complete rewrites. An empty new_text deletes old_text.",
            keywords: "edit change modify fix update patch replace insert delete line code file source correct bug refactor rename",
            params: vec![
                req("path", Ty::Str, "the file to change, e.g. src/index.html"),
                req(
                    "old_text",
                    Ty::Str,
                    "the exact text to replace, copied from the file; include a line or two around the change so it occurs only once",
                ),
                opt(
                    "new_text",
                    Ty::Str,
                    "the text to put in its place (empty or left out to delete old_text)",
                ),
                opt(
                    "replace_all",
                    Ty::Bool,
                    "replace every occurrence instead of requiring exactly one (default false)",
                ),
            ],
            access: Access::WriteFiles,
            run: edit_file,
        },
        Tool {
            name: "read_file",
            group: "files",
            description: "Read any file in an allowed folder (the folder rustAI runs in and its sub-folders, Documents, Downloads, Desktop): source code and text are returned as-is, PDFs, Word/PowerPoint, Excel and images (OCR) are converted to text automatically. Relative paths are inside the current folder.",
            keywords: "read open file contents show view code source pdf image picture document project folder look at",
            params: vec![
                req(
                    "path",
                    Ty::Str,
                    "file path, e.g. src/main.rs, docs/spec.pdf, diagram.png",
                ),
                opt(
                    "maxChars",
                    Ty::Int,
                    "characters to return for text files (default 16000; ask for more, up to 200000, when you need the whole of a large file)",
                ),
                opt(
                    "startLine",
                    Ty::Int,
                    "first line to return (1-based), to go on reading a long file where the last part stopped",
                ),
            ],
            access: Access::ReadFiles,
            run: read_file,
        },
        Tool {
            name: "read_files",
            group: "files",
            description: "Read all files in a folder and its sub-folders at once (code, text, PDFs, documents, images), optionally only those matching a glob. Each file is shortened to fit; read_file gives one file in full. Skips hidden folders and build output (.git, target, node_modules…).",
            keywords: "read all files folder project sub folders contents every file codebase overview summarize directory recursive",
            params: vec![
                opt("path", Ty::Str, "folder (default: the current folder)"),
                opt(
                    "pattern",
                    Ty::Str,
                    "glob filter on file names, e.g. *.java or *.{py,md}",
                ),
                opt(
                    "depth",
                    Ty::Int,
                    "how many folder levels to go down (default 4, max 10)",
                ),
            ],
            access: Access::ReadFiles,
            run: read_files,
        },
        Tool {
            name: "find_files",
            group: "files",
            description: "Find files by NAME in a folder and all its sub-folders (like find / glob), e.g. pom.xml, package.json, *.java, src/**/*.ts; returns their paths. Use search_files to look for text INSIDE files.",
            keywords: "find locate file name named where is pom.xml package.json build.gradle cargo.toml glob path project folder sub folders",
            params: vec![
                req(
                    "name",
                    Ty::Str,
                    "file name or glob, e.g. pom.xml, *.java, src/**/*.{ts,tsx}",
                ),
                opt(
                    "path",
                    Ty::Str,
                    "folder to search (default: the current folder)",
                ),
                opt("maxResults", Ty::Int, "paths to return (default 200)"),
            ],
            access: Access::ReadFiles,
            run: find_files,
        },
        Tool {
            name: "search_files",
            group: "files",
            description: "Search the CONTENTS of files in a folder and all its sub-folders for text or a regex (like grep); returns matching lines with file names and line numbers. Text and code files only. To find a file by its name (e.g. pom.xml) use find_files.",
            keywords: "search find grep text in files code where used defined occurrences project folder sub folders",
            params: vec![
                req(
                    "query",
                    Ty::Str,
                    "text to find (case-insensitive), or a regex when regex=true",
                ),
                opt(
                    "path",
                    Ty::Str,
                    "folder, or one file to search only that file (default: the current folder)",
                ),
                opt(
                    "pattern",
                    Ty::Str,
                    "only search files whose names match this glob, e.g. *.rs or pom.xml",
                ),
                opt(
                    "regex",
                    Ty::Bool,
                    "treat query as a regular expression (default false)",
                ),
                opt(
                    "maxResults",
                    Ty::Int,
                    "matching lines to return (default 100)",
                ),
                opt(
                    "context",
                    Ty::Int,
                    "lines to show before and after each match (default 2 when path is one file, else 1; max 10)",
                ),
            ],
            access: Access::ReadFiles,
            run: search_files,
        },
    ]
}

/// Folders never walked into by read_files / search_files: version control, dependencies and
/// build output, which are large and rarely what the user means.
const SKIP_DIRS: &[&str] = &[
    "target",
    "node_modules",
    "__pycache__",
    "venv",
    "dist",
    "build",
    "out",
    "bin",
    "obj",
];

const IMAGE_EXTS: &[&str] = &["png", "jpg", "jpeg", "gif", "bmp", "webp", "tif", "tiff"];

/// Files under `root` (allowed by the read policy) whose names match `pat`, sorted by path.
pub(crate) fn walk(
    ctx: &Ctx,
    root: &Path,
    pat: Option<&str>,
    depth: usize,
) -> Vec<std::path::PathBuf> {
    let mut out = Vec::new();
    let mut stack = vec![(root.to_path_buf(), 0usize)];
    while let Some((dir, d)) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&dir) else {
            continue;
        };
        for e in rd.filter_map(|e| e.ok()) {
            let name = e.file_name().to_string_lossy().to_string();
            if name.starts_with('.') {
                continue;
            }
            let path = e.path();
            let Ok(ft) = e.file_type() else { continue };
            if ft.is_dir() {
                if d + 1 < depth && !SKIP_DIRS.iter().any(|s| name.eq_ignore_ascii_case(s)) {
                    stack.push((path, d + 1));
                }
            } else if ft.is_file()
                && pat.is_none_or(|p| path_glob(p, root, &path, &name))
                && ctx.readable(&path.to_string_lossy()).is_ok()
            {
                out.push(path);
            }
        }
    }
    out.sort();
    out
}

/// Whether a file matches a glob: a bare pattern (pom.xml, *.java) matches the file name in any
/// folder; one with a slash (src/*.rs, src/**/*.ts) matches the path relative to `root`. A
/// leading `**/` or `./` is ignored, and `**/` in the middle may also match no folders.
fn path_glob(pat: &str, root: &Path, path: &Path, name: &str) -> bool {
    let mut p = pat.trim().replace('\\', "/");
    while let Some(rest) = p.strip_prefix("**/").or_else(|| p.strip_prefix("./")) {
        p = rest.to_string();
    }
    if !p.contains('/') {
        return glob(&p, name);
    }
    let r = rel(root, path);
    glob(&p, &r) || (p.contains("**/") && glob(&p.replace("**/", ""), &r))
}

/// Whether bytes look like a binary file (a NUL byte near the start).
fn is_binary(b: &[u8]) -> bool {
    b.iter().take(8192).any(|&c| c == 0)
}

/// The tool that reads files of this kind, if it isn't plain text.
fn reader_for(path: &Path) -> Option<&'static str> {
    let ext = ext_of(&path.to_string_lossy());
    let head: Vec<u8> = std::fs::File::open(path)
        .and_then(|f| {
            use std::io::Read;
            let mut b = Vec::new();
            f.take(4096).read_to_end(&mut b)?;
            Ok(b)
        })
        .unwrap_or_default();
    let kind = match sniff(&head) {
        "" | "zip" | "ole" => ext.as_str(),
        k => k,
    };
    match kind {
        "pdf" => Some("pdf_to_text"),
        "docx" | "doc" | "odt" | "pptx" | "rtf" => Some("doc_to_text"),
        "xlsx" | "xls" | "ods" => Some("excel_to_text"),
        k if IMAGE_EXTS.contains(&k) => Some("image_to_text"),
        _ => None,
    }
}

/// Read one file as text, whatever its type. `max` caps plain text.
pub(crate) fn read_any(ctx: &Ctx, path: &Path, max: usize) -> Result<String> {
    let p = path.to_string_lossy().to_string();
    if let Some(tool) = reader_for(path) {
        let t = crate::tools::catalog::get(tool).ok_or_else(|| anyhow!("{tool} is missing"))?;
        return (t.run)(ctx, &Args::from_value(&serde_json::json!({ "source": p }))?);
    }
    let bytes = std::fs::read(path).with_context(|| format!("cannot read {}", path.display()))?;
    if is_binary(&bytes) {
        bail!(
            "{} is a binary file ({}) that can't be shown as text",
            path.display(),
            size(bytes.len() as u64)
        );
    }
    Ok(clip(&decode_text(&bytes), max))
}

fn read_file(ctx: &Ctx, a: &Args) -> Result<String> {
    let path = ctx.readable(&a.str("path")?)?;
    if path.is_dir() {
        bail!(
            "{} is a folder: use list_directory or read_files",
            path.display()
        );
    }
    let max = match a.opt_i64("maxChars")? {
        Some(n) if n > 0 => n as usize,
        _ => 16_000,
    };
    let start = a.opt_i64("startLine")?.unwrap_or(1).max(1) as usize;
    // From the start, read only a little past what is shown (a large PDF isn't converted
    // whole to show its first page); further on, read all of it to find the line.
    let max = max.min(200_000);
    let all = read_any(
        ctx,
        &path,
        if start > 1 {
            200_000
        } else {
            (max * 2).min(200_000)
        },
    )?;
    Ok(format!(
        "{}\n\n{}",
        heading(&path.display().to_string()),
        lines_from(&all, start, max)
    ))
}

/// Up to `max` characters of whole lines from line `start`, saying where to go on when there
/// is more: a long file read part by part, not the same first part again.
fn lines_from(text: &str, start: usize, max: usize) -> String {
    let lines: Vec<&str> = text.lines().collect();
    let total = lines.len();
    if start > total {
        return format!("(the file has {total} lines; line {start} is past its end)");
    }
    let mut out = String::new();
    let mut end = start - 1;
    for line in &lines[start - 1..] {
        if !out.is_empty() && out.len() + line.len() + 1 > max {
            break;
        }
        out.push_str(&clip(line, max));
        out.push('\n');
        end += 1;
    }
    if start == 1 && end == total {
        return out;
    }
    let mut note = format!("\n[lines {start}–{end} of {total}");
    if end < total {
        note.push_str(&format!(
            "; to go on, call read_file with startLine={}; to find a line, use search_files",
            end + 1
        ));
    }
    note.push(']');
    out + &note
}

fn folder_arg(ctx: &Ctx, a: &Args) -> Result<std::path::PathBuf> {
    let root = ctx.readable(&a.str_or("path", "."))?;
    if !root.is_dir() {
        bail!("{} is not a folder", root.display());
    }
    Ok(root)
}

pub(crate) fn rel(root: &Path, p: &Path) -> String {
    p.strip_prefix(root)
        .unwrap_or(p)
        .to_string_lossy()
        .replace('\\', "/")
}

fn read_files(ctx: &Ctx, a: &Args) -> Result<String> {
    let root = folder_arg(ctx, a)?;
    let pat = a
        .opt_str("pattern")
        .filter(|p| !p.trim().is_empty() && p.trim() != "*");
    let depth = a.opt_i64("depth")?.unwrap_or(4).clamp(1, 10) as usize;
    let files = walk(ctx, &root, pat.as_deref().map(str::trim), depth);
    if files.is_empty() {
        return Ok(format!("No files found in {}.", root.display()));
    }
    // Share the result budget between the files; the rest are listed by name.
    let budget = ctx.policy.max_result_chars.max(4000);
    let per = (budget / files.len()).clamp(400, 8000);
    let mut out = format!("{} files in {}\n", files.len(), root.display());
    let mut skipped = Vec::new();
    for f in &files {
        let name = rel(&root, f);
        if out.len() + 200 > budget {
            skipped.push(name);
            continue;
        }
        let body = match read_any(ctx, f, per) {
            Ok(t) => clip(&t, per),
            Err(e) => format!("({e})"),
        };
        out.push_str(&format!("\n=== {name} ===\n{}\n", body.trim_end()));
    }
    if !skipped.is_empty() {
        out.push_str(&format!(
            "\n{} more files not shown (read them with read_file): {}",
            skipped.len(),
            skipped.join(", ")
        ));
    }
    Ok(out)
}

fn find_files(ctx: &Ctx, a: &Args) -> Result<String> {
    let root = folder_arg(ctx, a)?;
    let name = a
        .opt_str("name")
        .or_else(|| a.opt_str("pattern"))
        .or_else(|| a.opt_str("query"))
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .ok_or_else(|| anyhow!("give the file name or glob to find in 'name', e.g. pom.xml"))?;
    let max = a.opt_i64("maxResults")?.unwrap_or(200).clamp(1, 2000) as usize;
    let mut files = walk(ctx, &root, Some(&name), 12);
    let mut note = String::new();
    // A plain name with no exact match: fall back to names containing it ("pom" → pom.xml).
    if files.is_empty() && !name.contains(['*', '?', '{', '/', '\\']) {
        files = walk(ctx, &root, Some(&format!("*{name}*")), 12);
        if !files.is_empty() {
            note = format!("No file is named exactly '{name}'; names containing it:\n");
        }
    }
    if files.is_empty() {
        return Ok(format!(
            "No files named '{name}' under {} (hidden folders and build output such as target, node_modules, build are skipped).",
            root.display()
        ));
    }
    let total = files.len();
    let lines: Vec<String> = files
        .iter()
        .take(max)
        .map(|f| {
            let len = f.metadata().map(|m| m.len()).unwrap_or(0);
            format!("{}  ({})", rel(&root, f), size(len))
        })
        .collect();
    let mut s = format!(
        "{total} files matching '{name}' under {}:\n{note}{}",
        root.display(),
        lines.join("\n")
    );
    if total > max {
        s.push_str(&format!(
            "\n… {} more (narrow the pattern or raise maxResults)",
            total - max
        ));
    }
    Ok(s)
}

fn search_files(ctx: &Ctx, a: &Args) -> Result<String> {
    // A file as the path: search just that file (models do this to find a line in a long one).
    let target = ctx.readable(&a.str_or("path", "."))?;
    let (root, only) = if target.is_file() {
        let dir = target.parent().map(Path::to_path_buf).unwrap_or_default();
        (dir, Some(target))
    } else {
        (folder_arg(ctx, a)?, None)
    };
    let query = a.str("query")?;
    let re = if a.bool_or("regex", false)? {
        regex::RegexBuilder::new(&query)
            .case_insensitive(true)
            .build()?
    } else {
        regex::RegexBuilder::new(&regex::escape(&query))
            .case_insensitive(true)
            .build()?
    };
    let pat = a
        .opt_str("pattern")
        .filter(|p| !p.trim().is_empty() && p.trim() != "*");
    let max = a.opt_i64("maxResults")?.unwrap_or(100).clamp(1, 1000) as usize;
    let single = only.is_some();
    // Lines of context around each match: a few when searching one file, one otherwise.
    let context = match a.opt_i64("context")? {
        Some(n) => n.clamp(0, 10) as usize,
        None if single => 2,
        None => 1,
    };
    let files = match only {
        Some(f) => vec![f],
        None => walk(ctx, &root, pat.as_deref().map(str::trim), 12),
    };
    let mut hits = Vec::new();
    let mut in_files = 0;
    let mut more = 0;
    for f in &files {
        let text = if single && reader_for(f).is_some() {
            // One document named: search its text (a PDF, Word or Excel file).
            read_any(ctx, f, 200_000)?
        } else {
            let Ok(m) = f.metadata() else { continue };
            if m.len() > 5 * 1024 * 1024 || reader_for(f).is_some() {
                continue;
            }
            let Ok(bytes) = std::fs::read(f) else {
                continue;
            };
            if is_binary(&bytes) {
                continue;
            }
            decode_text(&bytes)
        };
        let mut found = false;
        let lines: Vec<&str> = text.lines().collect();
        for (i, line) in lines.iter().enumerate() {
            if re.is_match(line) {
                found = true;
                if hits.len() < max {
                    let mut hit =
                        format!("{}:{}: {}", rel(&root, f), i + 1, clip(line.trim(), 200));
                    // Lines around the match: in a form converted to text the amount is often
                    // a row or two away from its label or line number.
                    let (from, to) = (
                        i.saturating_sub(context),
                        (i + context).min(lines.len() - 1),
                    );
                    for (j, near) in lines.iter().enumerate().take(to + 1).skip(from) {
                        if j != i && !near.trim().is_empty() {
                            let mark = if j < i { "before" } else { "after" };
                            hit.push_str(&format!(
                                "\n    {}({mark}): {}",
                                j + 1,
                                clip(near.trim(), 200)
                            ));
                        }
                    }
                    hits.push(hit);
                } else {
                    more += 1;
                }
            }
        }
        in_files += found as usize;
    }
    if hits.is_empty() {
        let mut s = format!(
            "No matches for '{query}' inside {} files under {}.",
            files.len(),
            root.display()
        );
        // The model often means a file *name* ("pom.xml"): point it at those files.
        let q = query.trim();
        if !q.is_empty() && !q.contains(char::is_whitespace) {
            let named: Vec<String> = files
                .iter()
                .filter(|f| {
                    f.file_name()
                        .map(|n| {
                            n.to_string_lossy()
                                .to_lowercase()
                                .contains(&q.to_lowercase())
                        })
                        .unwrap_or(false)
                })
                .take(20)
                .map(|f| rel(&root, f))
                .collect();
            if !named.is_empty() {
                s.push_str(&format!(
                    "\nFiles whose NAME contains '{q}' (search_files looks inside files; use find_files to find files by name):\n{}",
                    named.join("\n")
                ));
            }
        }
        return Ok(s);
    }
    let mut s = format!(
        "{} matching lines in {in_files} files under {}:\n{}",
        hits.len() + more,
        root.display(),
        hits.join("\n")
    );
    if more > 0 {
        s.push_str(&format!(
            "\n… {more} more (narrow the search or raise maxResults)"
        ));
    }
    Ok(s)
}

/// 1-based line number of byte offset `at` in `s`.
fn line_at(s: &str, at: usize) -> usize {
    s[..at].matches('\n').count() + 1
}

/// Byte ranges of the lines of `text`, each without its line ending.
fn line_spans(text: &str) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut start = 0;
    for (i, c) in text.char_indices() {
        if c == '\n' {
            let end = if text[..i].ends_with('\r') { i - 1 } else { i };
            out.push((start, end));
            start = i + 1;
        }
    }
    if start < text.len() {
        out.push((start, text.len()));
    }
    out
}

/// Where `old` occurs in `text` when indentation and trailing spaces are ignored, line by line:
/// byte ranges covering whole lines. Small models often get the indent of copied code wrong.
fn loose_matches(text: &str, old: &str) -> Vec<(usize, usize)> {
    let want: Vec<&str> = old.trim_matches('\n').lines().map(str::trim).collect();
    if want.is_empty() || want.iter().all(|l| l.is_empty()) {
        return Vec::new();
    }
    let spans = line_spans(text);
    let mut out = Vec::new();
    if spans.len() < want.len() {
        return out;
    }
    for i in 0..=spans.len() - want.len() {
        if want
            .iter()
            .enumerate()
            .all(|(k, w)| text[spans[i + k].0..spans[i + k].1].trim() == *w)
        {
            out.push((spans[i].0, spans[i + want.len() - 1].1));
        }
    }
    out
}

/// A hint for old_text that wasn't found: the line where its first line nearly appears.
fn near_miss(text: &str, old: &str) -> String {
    let Some(first) = old.lines().map(str::trim).find(|l| !l.is_empty()) else {
        return String::new();
    };
    // The line sharing the longest start with old_text's first line (ignoring case and indent).
    let want: Vec<char> = first.to_lowercase().chars().collect();
    let best = text
        .lines()
        .enumerate()
        .map(|(n, line)| {
            let shared = line
                .trim()
                .to_lowercase()
                .chars()
                .zip(&want)
                .take_while(|(a, b)| a == *b)
                .count();
            (shared, n, line)
        })
        .max_by_key(|&(shared, n, _)| (shared, std::cmp::Reverse(n)));
    match best {
        Some((shared, n, line)) if shared >= 4.min(want.len()) => format!(
            " The closest line is {}: `{}`.",
            n + 1,
            clip(line.trim(), 160)
        ),
        _ => String::new(),
    }
}

fn edit_file(ctx: &Ctx, a: &Args) -> Result<String> {
    let path = a.str("path")?;
    // Raw: leading/trailing newlines and indentation matter when splicing text.
    let old = a.raw_str("old_text").unwrap_or_default();
    let new = a.raw_str("new_text").unwrap_or_default();
    let all = a.bool_or("replace_all", false)?;
    if old.is_empty() {
        bail!(
            "old_text is empty: give the exact text to replace (use write_text_file to create a file)"
        );
    }
    let out = ctx.writable(&path)?;
    if out.is_dir() {
        bail!("{} is a folder; give a file name", out.display());
    }
    let bytes = std::fs::read(&out).map_err(|_| {
        anyhow!(
            "{} does not exist; create it with write_text_file",
            out.display()
        )
    })?;
    if bytes.starts_with(&[0xFF, 0xFE]) || bytes.starts_with(&[0xFE, 0xFF]) {
        bail!(
            "{} is UTF-16 text; rewrite it with write_text_file",
            out.display()
        );
    }
    if is_binary(&bytes) {
        bail!(
            "{} is a binary file and can't be edited as text",
            out.display()
        );
    }
    let bom = bytes.starts_with(&[0xEF, 0xBB, 0xBF]);
    let text = decode_text(&bytes);
    // Keep the file's own line endings: models send \n even for CRLF files.
    let crlf = text.contains("\r\n");
    let fit = |s: &str| {
        if crlf {
            s.replace("\r\n", "\n").replace('\n', "\r\n")
        } else {
            s.replace("\r\n", "\n")
        }
    };
    let (old_f, new_f) = (fit(&old), fit(&new));

    let exact: Vec<usize> = text.match_indices(&old_f).map(|(i, _)| i).collect();
    let (ranges, loose) = if !exact.is_empty() {
        (
            exact
                .iter()
                .map(|&i| (i, i + old_f.len()))
                .collect::<Vec<_>>(),
            false,
        )
    } else {
        (loose_matches(&text, &old_f), true)
    };
    if ranges.is_empty() {
        bail!(
            "old_text was not found in {}.{} Read the file again with read_file and copy the text exactly.",
            out.display(),
            near_miss(&text, &old_f)
        );
    }
    if ranges.len() > 1 && !all {
        let lines: Vec<String> = ranges
            .iter()
            .take(10)
            .map(|r| line_at(&text, r.0).to_string())
            .collect();
        bail!(
            "old_text occurs {} times in {} (lines {}): include more surrounding lines so it is unique, or set replace_all=true",
            ranges.len(),
            out.display(),
            lines.join(", ")
        );
    }
    let first_line = line_at(&text, ranges[0].0);
    let mut result = String::with_capacity(text.len() + new_f.len());
    let mut last = 0;
    for &(s, e) in &ranges {
        result.push_str(&text[last..s]);
        result.push_str(&new_f);
        last = e;
    }
    result.push_str(&text[last..]);
    if result.len() > MAX_WRITE_BYTES {
        bail!(
            "the edited file would be over {}",
            size(MAX_WRITE_BYTES as u64)
        );
    }
    let mut data = Vec::with_capacity(result.len() + 3);
    if bom {
        data.extend_from_slice(&[0xEF, 0xBB, 0xBF]);
    }
    data.extend_from_slice(result.as_bytes());
    std::fs::write(&out, &data).with_context(|| format!("cannot write {}", out.display()))?;

    let added = new_f.lines().count().max(usize::from(!new_f.is_empty()));
    let removed = text[ranges[0].0..ranges[0].1].lines().count().max(1);
    let mut s = format!(
        "Edited {}: replaced {} {} at line {first_line} ({removed} line{} → {added} line{}); the file now has {} lines.",
        out.display(),
        ranges.len(),
        if ranges.len() == 1 {
            "occurrence"
        } else {
            "occurrences"
        },
        if removed == 1 { "" } else { "s" },
        if added == 1 { "" } else { "s" },
        result.lines().count()
    );
    if loose {
        s.push_str(
            " (old_text matched with different indentation; check the indent of the new lines.)",
        );
    }
    Ok(s)
}

/// Largest text file `write_text_file` will produce.
const MAX_WRITE_BYTES: usize = 10 * 1024 * 1024;

fn write_text_file(ctx: &Ctx, a: &Args) -> Result<String> {
    let path = a.str("path")?;
    let content = a.str("content")?;
    let append = a.bool_or("append", false)?;
    if content.len() > MAX_WRITE_BYTES {
        bail!(
            "content is {}; the limit is {}",
            size(content.len() as u64),
            size(MAX_WRITE_BYTES as u64)
        );
    }
    let out = ctx.writable(&path)?;
    if out.is_dir() {
        bail!("{} is a folder; give a file name", out.display());
    }
    let existed = out.exists();
    if append {
        use std::io::Write;
        let mut f = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&out)
            .with_context(|| format!("cannot open {}", out.display()))?;
        f.write_all(content.as_bytes())
            .with_context(|| format!("cannot write {}", out.display()))?;
    } else {
        std::fs::write(&out, &content)
            .with_context(|| format!("cannot write {}", out.display()))?;
    }
    let verb = match (append, existed) {
        (true, true) => "Appended to",
        (false, true) => "Overwrote",
        _ => "Created",
    };
    Ok(format!(
        "{verb} {} ({}, {} lines).",
        out.display(),
        size(content.len() as u64),
        content.lines().count()
    ))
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
        if matches!(src.ext.as_str(), "zip" | "exe" | "dll") {
            bail!(
                "{} is a binary .{} file that can't be read as text",
                src.name,
                src.ext
            );
        }
        // A document: read it as read_file does (converted to text) rather than send the
        // model off to another tool.
        return read_file(ctx, a);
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
    fn long_files_are_read_in_parts() {
        let text: String = (1..=100).map(|i| format!("line {i}\n")).collect();
        let first = lines_from(&text, 1, 60);
        assert!(
            first.starts_with("line 1\n") && first.contains("startLine="),
            "{first}"
        );
        let next: usize = first
            .split("startLine=")
            .nth(1)
            .unwrap()
            .split(';')
            .next()
            .unwrap()
            .parse()
            .unwrap();
        let second = lines_from(&text, next, 60);
        assert!(second.starts_with(&format!("line {next}\n")), "{second}");
        assert_eq!(lines_from("a\nb\n", 1, 100), "a\nb\n");
        assert!(lines_from("a\n", 5, 100).contains("past its end"));
    }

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

    #[test]
    fn read_and_search_folder() {
        let ctx = Ctx::test();
        let dir = format!("rustai-read-{}", std::process::id());
        let w = |p: &str, c: &str| {
            write_text_file(
                &ctx,
                &Args::of(serde_json::json!({ "path": format!("{dir}/{p}"), "content": c })),
            )
            .unwrap();
        };
        w("Main.java", "class Main { void hello() {} }\n");
        w("src/deep/util.c", "int hello(void) { return 1; }\n");
        w("target/junk.txt", "hello from build output\n");
        let root = ctx
            .writable(&format!("{dir}/x"))
            .unwrap()
            .parent()
            .unwrap()
            .to_path_buf();
        let rp = root.to_string_lossy().to_string();

        let one = read_file(
            &ctx,
            &Args::of(
                serde_json::json!({ "path": root.join("src/deep/util.c").to_string_lossy() }),
            ),
        )
        .unwrap();
        assert!(one.contains("int hello"), "{one}");

        let all = read_files(&ctx, &Args::of(serde_json::json!({ "path": rp }))).unwrap();
        assert!(
            all.contains("=== Main.java ===") && all.contains("=== src/deep/util.c ==="),
            "{all}"
        );
        assert!(!all.contains("junk"), "build output is skipped: {all}");
        let java = read_files(
            &ctx,
            &Args::of(serde_json::json!({ "path": rp, "pattern": "*.java" })),
        )
        .unwrap();
        assert!(java.starts_with("1 files"), "{java}");

        let hits = search_files(
            &ctx,
            &Args::of(serde_json::json!({ "path": rp, "query": "HELLO" })),
        )
        .unwrap();
        assert!(
            hits.contains("Main.java:1:") && hits.contains("src/deep/util.c:1:"),
            "{hits}"
        );
        let re = search_files(
            &ctx,
            &Args::of(serde_json::json!({ "path": rp, "query": "int\\s+hello", "regex": true })),
        )
        .unwrap();
        assert!(re.starts_with("1 matching"), "{re}");
        // A file as the path searches only that file.
        let one_file = search_files(
            &ctx,
            &Args::of(serde_json::json!({
                "path": root.join("Main.java").to_string_lossy(), "query": "hello"
            })),
        )
        .unwrap();
        assert!(
            one_file.starts_with("1 matching") && one_file.contains("Main.java:1:"),
            "{one_file}"
        );
        // One file searched: the lines around a match come along (a form's amounts row).
        w(
            "form.txt",
            "Total income\n12000\n12100\n12,345 67 45 10\nother\n",
        );
        let form = search_files(
            &ctx,
            &Args::of(serde_json::json!({
                "path": root.join("form.txt").to_string_lossy(), "query": "12000"
            })),
        )
        .unwrap();
        assert!(
            form.contains("form.txt:2: 12000")
                && form.contains("1(before): Total income")
                && form.contains("4(after): 12,345 67 45 10")
                && !form.contains("other"),
            "{form}"
        );

        w("pom.xml", "<project/>\n");
        w("sub/mod/pom.xml", "<project/>\n");
        let find = |n: &str| {
            find_files(
                &ctx,
                &Args::of(serde_json::json!({ "path": rp, "name": n })),
            )
            .unwrap()
        };
        let poms = find("pom.xml");
        assert!(
            poms.starts_with("2 files") && poms.contains("sub/mod/pom.xml"),
            "{poms}"
        );
        assert!(find("**/pom.xml").starts_with("2 files"));
        assert!(find("POM.XML").starts_with("2 files"), "case-insensitive");
        assert!(find("src/**/*.c").starts_with("1 files"));
        assert!(find("sub/*/pom.xml").starts_with("1 files"));
        let partial = find("pom");
        assert!(
            partial.contains("not") || partial.contains("containing"),
            "{partial}"
        );
        assert!(find("nothing.here").starts_with("No files"));
        let by_name = search_files(
            &ctx,
            &Args::of(serde_json::json!({ "path": rp, "query": "pom.xml" })),
        )
        .unwrap();
        assert!(
            by_name.contains("find_files") && by_name.contains("sub/mod/pom.xml"),
            "{by_name}"
        );
        std::fs::remove_dir_all(root).ok();
    }

    #[test]
    fn edit_files() {
        let ctx = Ctx::test();
        let name = format!("rustai-edit-{}.html", std::process::id());
        let p = ctx.writable(&name).unwrap();
        let read = || std::fs::read_to_string(&p).unwrap();
        let edit = |v: serde_json::Value| {
            let mut v = v;
            v["path"] = serde_json::json!(name);
            edit_file(&ctx, &Args::of(v))
        };
        std::fs::write(&p, "<html>\n  <body>\n    <p>hi</p>\n    <p>hi</p>\n").unwrap();

        // Ambiguous: refused with line numbers, file untouched.
        let e = edit(serde_json::json!({ "old_text": "<p>hi</p>", "new_text": "<p>yo</p>" }))
            .unwrap_err()
            .to_string();
        assert!(e.contains("2 times") && e.contains("lines 3, 4"), "{e}");

        // Append the missing closing tags after a unique anchor.
        let r = edit(serde_json::json!({
            "old_text": "    <p>hi</p>\n    <p>hi</p>\n",
            "new_text": "    <p>hi</p>\n    <p>hi</p>\n  </body>\n</html>\n"
        }))
        .unwrap();
        assert!(r.starts_with("Edited") && r.contains("line 3"), "{r}");
        assert!(read().ends_with("</body>\n</html>\n"), "{}", read());

        // replace_all, and deleting with an empty new_text.
        edit(serde_json::json!({ "old_text": "hi", "new_text": "yo", "replace_all": true }))
            .unwrap();
        assert_eq!(read().matches("yo").count(), 2);
        edit(serde_json::json!({ "old_text": "    <p>yo</p>\n    <p>yo</p>\n", "new_text": "" }))
            .unwrap();
        assert_eq!(read(), "<html>\n  <body>\n  </body>\n</html>\n");

        // Wrong indentation still matches (with a warning).
        let r = edit(serde_json::json!({ "old_text": "<body>\n</body>", "new_text": "  <body><b>x</b>\n  </body>" }))
            .unwrap();
        assert!(r.contains("indentation"), "{r}");
        assert!(read().contains("<body><b>x</b>"), "{}", read());

        // Not found: a pointer to the closest line.
        let e = edit(serde_json::json!({ "old_text": "<html lang=\"en\">", "new_text": "x" }))
            .unwrap_err()
            .to_string();
        assert!(
            e.contains("not found") && e.contains("closest line is 1: `<html>`"),
            "{e}"
        );

        // CRLF files keep CRLF, and a BOM is kept.
        let mut crlf = vec![0xEF, 0xBB, 0xBF];
        crlf.extend_from_slice(b"a\r\nb\r\nc\r\n");
        std::fs::write(&p, &crlf).unwrap();
        edit(serde_json::json!({ "old_text": "a\nb\n", "new_text": "a\nB\nb2\n" })).unwrap();
        assert_eq!(
            std::fs::read(&p).unwrap(),
            b"\xEF\xBB\xBFa\r\nB\r\nb2\r\nc\r\n".to_vec()
        );

        // Missing files and paths outside the project are refused.
        std::fs::remove_file(&p).ok();
        assert!(
            edit(serde_json::json!({ "old_text": "a", "new_text": "b" }))
                .unwrap_err()
                .to_string()
                .contains("write_text_file")
        );
        assert!(
            edit_file(
                &ctx,
                &Args::of(
                    serde_json::json!({ "path": "../x.txt", "old_text": "a", "new_text": "b" })
                )
            )
            .is_err()
        );
    }

    #[test]
    fn write_and_append() {
        let ctx = Ctx::test();
        let name = format!("rustai-write-{}.md", std::process::id());
        let args = |c: &str, append: bool| {
            Args::of(serde_json::json!({ "path": name, "content": c, "append": append }))
        };
        let r = write_text_file(&ctx, &args("# Title\n", false)).unwrap();
        assert!(r.starts_with("Created"), "{r}");
        let r = write_text_file(&ctx, &args("more\n", true)).unwrap();
        assert!(r.starts_with("Appended"), "{r}");
        let p = ctx.writable(&name).unwrap();
        assert_eq!(std::fs::read_to_string(&p).unwrap(), "# Title\nmore\n");
        std::fs::remove_file(p).ok();
        assert!(
            write_text_file(
                &ctx,
                &Args::of(serde_json::json!({ "path": "../x.txt", "content": "x" }))
            )
            .is_err()
        );
    }
}
