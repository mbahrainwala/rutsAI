//! Word documents (DocumentTool).
//! - doc_to_text: .docx, legacy .doc, .odt, .pptx and .rtf → markdown-ish text.
//! - doc_create: enhanced markdown → .docx. The WordprocessingML is written directly, which gives
//!   full control over styles, numbering, headers/footers and images.
//! - doc_edit: replace text (also across runs), append markdown, set properties.

use std::collections::HashMap;
use std::io::{Cursor, Read, Write};

use anyhow::{Context, Result, anyhow, bail};
use roxmltree::{Document, Node};

use super::files::{load, size};
use super::util::heading;
use super::xlsx::{edit_paths, frontmatter, parse_ops};
use crate::tools::{Access, Args, Ctx, Tool, Ty, opt, req};

const MAX_TEXT: usize = 100_000;

pub fn tools() -> Vec<Tool> {
    vec![
        Tool {
            name: "doc_to_text",
            group: "documents",
            description: "Extract text from a Word document (.docx or legacy .doc), OpenDocument (.odt), PowerPoint (.pptx) or RTF as markdown (headings, lists, tables, bold/italic). Path, URL or base64:. For .txt/.md/.csv use read_text_file.",
            keywords: "word docx doc read document extract text open contents odt pptx powerpoint slides rtf",
            params: vec![req("source", Ty::Str, "file path, URL, or base64: content")],
            access: Access::ReadFiles,
            run: doc_to_text,
        },
        Tool {
            name: "doc_create",
            group: "documents",
            description: "Create a styled .docx Word document from enhanced markdown. Optional frontmatter between --- lines: font, fontSize, pageSize (Letter|A4), margins (1in or top:… bottom:… left:… right:…), accentColor, lineSpacing, pageNumbers (bottom-center, top-right, none…), header, footer, title, author, subject. Syntax: # to #### headings; **bold** *italic* ***both*** __underline__ ~~strike~~ `code`; [text]{color:red size:14}; [link](https://…); - bullets / 1. numbered (indent 2 spaces to nest); | tables | (first row = header; cell prefix {bg:#hex}, suffix ^^N spans N columns); <<< page break; [TOC]; ::: center|right|justify … ::: alignment block; > quote; ``` code blocks; ![alt](path){width:3in align:center}; --- rule.",
            keywords: "word docx create document write new make report letter resume memo save export",
            params: vec![
                req(
                    "outputPath",
                    Ty::Str,
                    "where to save the .docx (relative to the current folder; sub-folders are created)",
                ),
                req("content", Ty::Str, "frontmatter + enhanced markdown"),
            ],
            access: Access::WriteFiles,
            run: doc_create,
        },
        Tool {
            name: "doc_edit",
            group: "documents",
            description: "Edit a .docx with a JSON array of operations: {\"type\":\"replace_text\",\"find\":\"old\",\"replace\":\"new\"}, {\"type\":\"append_markdown\",\"content\":\"## Section\\nText\"}, {\"type\":\"set_property\",\"property\":\"title|subject|author|description|keywords\",\"value\":\"…\"}.",
            keywords: "word docx edit modify update replace text append section document properties",
            params: vec![
                req(
                    "source",
                    Ty::Str,
                    "the .docx to edit (must be inside the current folder unless outputPath is given)",
                ),
                req("operations", Ty::Str, "JSON array of operations"),
                opt(
                    "outputPath",
                    Ty::Str,
                    "save here instead of overwriting the source",
                ),
            ],
            access: Access::WriteFiles,
            run: doc_edit,
        },
    ]
}

// ── zip helpers ─────────────────────────────────────────────────────────────

fn unzip(bytes: &[u8]) -> Result<Vec<(String, Vec<u8>)>> {
    let mut z =
        zip::ZipArchive::new(Cursor::new(bytes)).context("not a valid Office (zip) file")?;
    let mut out = Vec::new();
    let mut total = 0usize;
    for i in 0..z.len() {
        let mut f = z.by_index(i)?;
        if f.is_dir() {
            continue;
        }
        let mut b = Vec::new();
        f.by_ref().take(200 << 20).read_to_end(&mut b)?;
        total += b.len();
        if total > 400 << 20 {
            bail!("document expands to over 400 MB");
        }
        out.push((f.name().to_string(), b));
    }
    Ok(out)
}

fn part<'a>(parts: &'a [(String, Vec<u8>)], name: &str) -> Option<&'a [u8]> {
    parts
        .iter()
        .find(|(n, _)| n == name)
        .map(|(_, b)| b.as_slice())
}

fn part_str(parts: &[(String, Vec<u8>)], name: &str) -> Option<String> {
    part(parts, name).map(|b| String::from_utf8_lossy(b).into_owned())
}

fn zip_parts(parts: &[(String, Vec<u8>)]) -> Result<Vec<u8>> {
    let mut w = zip::ZipWriter::new(Cursor::new(Vec::new()));
    let o = zip::write::SimpleFileOptions::default()
        .compression_method(zip::CompressionMethod::Deflated);
    // [Content_Types].xml first, as Office writes it.
    let mut order: Vec<&(String, Vec<u8>)> = parts.iter().collect();
    order.sort_by_key(|(n, _)| n != "[Content_Types].xml");
    for (n, b) in order {
        w.start_file(n.as_str(), o)?;
        w.write_all(b)?;
    }
    Ok(w.finish()?.into_inner())
}

fn save_atomic(path: &std::path::Path, bytes: &[u8]) -> Result<()> {
    let tmp = path.with_extension("rustai-tmp");
    std::fs::write(&tmp, bytes).with_context(|| format!("cannot write {}", tmp.display()))?;
    std::fs::rename(&tmp, path).or_else(|_| {
        std::fs::copy(&tmp, path)?;
        std::fs::remove_file(&tmp)
    })?;
    Ok(())
}

// ── reading ─────────────────────────────────────────────────────────────────

fn attr<'a>(n: Node<'a, '_>, local: &str) -> Option<&'a str> {
    n.attributes()
        .find(|a| a.name() == local)
        .map(|a| a.value())
}

fn child<'a, 'i>(n: Node<'a, 'i>, local: &str) -> Option<Node<'a, 'i>> {
    n.children().find(|c| c.tag_name().name() == local)
}

fn on(n: Option<Node>) -> bool {
    n.is_some_and(|n| !matches!(attr(n, "val"), Some("0" | "false" | "none")))
}

struct DocxCtx {
    styles: HashMap<String, String>,
    /// numId → (ilvl → numFmt)
    numbering: HashMap<String, HashMap<String, String>>,
    links: HashMap<String, String>,
}

fn docx_ctx(parts: &[(String, Vec<u8>)]) -> DocxCtx {
    let mut styles = HashMap::new();
    if let Some(x) = part_str(parts, "word/styles.xml")
        && let Ok(d) = Document::parse(&x)
    {
        for s in d.descendants().filter(|n| n.tag_name().name() == "style") {
            if let (Some(id), Some(name)) = (
                attr(s, "styleId"),
                child(s, "name").and_then(|n| attr(n, "val")),
            ) {
                styles.insert(id.to_string(), name.to_lowercase());
            }
        }
    }
    let mut numbering = HashMap::new();
    if let Some(x) = part_str(parts, "word/numbering.xml")
        && let Ok(d) = Document::parse(&x)
    {
        let mut abs: HashMap<String, HashMap<String, String>> = HashMap::new();
        for a in d
            .descendants()
            .filter(|n| n.tag_name().name() == "abstractNum")
        {
            let lv = a
                .children()
                .filter(|l| l.tag_name().name() == "lvl")
                .filter_map(|l| {
                    Some((
                        attr(l, "ilvl")?.to_string(),
                        child(l, "numFmt")
                            .and_then(|f| attr(f, "val"))
                            .unwrap_or("decimal")
                            .to_string(),
                    ))
                })
                .collect();
            if let Some(id) = attr(a, "abstractNumId") {
                abs.insert(id.to_string(), lv);
            }
        }
        for n in d.descendants().filter(|n| n.tag_name().name() == "num") {
            if let (Some(id), Some(a)) = (
                attr(n, "numId"),
                child(n, "abstractNumId").and_then(|x| attr(x, "val")),
            ) {
                numbering.insert(id.to_string(), abs.get(a).cloned().unwrap_or_default());
            }
        }
    }
    let mut links = HashMap::new();
    if let Some(x) = part_str(parts, "word/_rels/document.xml.rels")
        && let Ok(d) = Document::parse(&x)
    {
        for r in d
            .descendants()
            .filter(|n| n.tag_name().name() == "Relationship")
        {
            if attr(r, "Type").is_some_and(|t| t.ends_with("/hyperlink"))
                && let (Some(id), Some(t)) = (attr(r, "Id"), attr(r, "Target"))
            {
                links.insert(id.to_string(), t.to_string());
            }
        }
    }
    DocxCtx {
        styles,
        numbering,
        links,
    }
}

#[derive(PartialEq, Clone, Copy, Default)]
struct Fmt {
    b: bool,
    i: bool,
}

fn wrap(text: &str, f: Fmt) -> String {
    if text.trim().is_empty() {
        return text.to_string();
    }
    let lead = &text[..text.len() - text.trim_start().len()];
    let trail = &text[text.trim_end().len()..];
    let m = match (f.b, f.i) {
        (true, true) => "***",
        (true, false) => "**",
        (false, true) => "*",
        _ => "",
    };
    format!("{lead}{m}{}{m}{trail}", text.trim())
}

/// Text of a paragraph with bold/italic markers; adjacent runs with equal formatting merged.
fn para_text(p: Node, cx: &DocxCtx, md: bool) -> String {
    let mut segs: Vec<(Fmt, String)> = Vec::new();
    fn walk(n: Node, cx: &DocxCtx, md: bool, segs: &mut Vec<(Fmt, String)>, link: Option<&str>) {
        for c in n.children() {
            match c.tag_name().name() {
                "r" => {
                    let rpr = child(c, "rPr");
                    let f = if md {
                        Fmt {
                            b: on(rpr.and_then(|r| child(r, "b"))),
                            i: on(rpr.and_then(|r| child(r, "i"))),
                        }
                    } else {
                        Fmt::default()
                    };
                    let mut t = String::new();
                    for x in c.children() {
                        match x.tag_name().name() {
                            "t" => t += x.text().unwrap_or(""),
                            "tab" => t.push('\t'),
                            "br" | "cr" if attr(x, "type") != Some("page") => t.push('\n'),
                            "noBreakHyphen" => t.push('-'),
                            "sym" => t.push('•'),
                            _ => {}
                        }
                    }
                    if !t.is_empty() {
                        match segs.last_mut() {
                            Some((lf, lt)) if *lf == f => lt.push_str(&t),
                            _ => segs.push((f, t)),
                        }
                    }
                }
                "hyperlink" if md => {
                    let mut inner = Vec::new();
                    walk(c, cx, false, &mut inner, None);
                    let text: String = inner.into_iter().map(|(_, t)| t).collect();
                    let url = attr(c, "id")
                        .and_then(|id| cx.links.get(id))
                        .map(String::as_str)
                        .or(link);
                    let s = match url {
                        Some(u) if !text.trim().is_empty() => format!("[{}]({u})", text.trim()),
                        _ => text,
                    };
                    segs.push((Fmt::default(), s));
                }
                "hyperlink" | "smartTag" | "ins" | "fldSimple" | "sdt" | "sdtContent"
                | "customXml" => walk(c, cx, md, segs, link),
                "del" | "pPr" | "rPr" => {}
                _ => {}
            }
        }
    }
    walk(p, cx, md, &mut segs, None);
    segs.into_iter().map(|(f, t)| wrap(&t, f)).collect()
}

fn table_md(t: Node, cx: &DocxCtx) -> String {
    let rows: Vec<Vec<String>> = t
        .children()
        .filter(|r| r.tag_name().name() == "tr")
        .map(|r| {
            r.children()
                .filter(|c| c.tag_name().name() == "tc")
                .flat_map(|c| {
                    let text = c
                        .descendants()
                        .filter(|p| p.tag_name().name() == "p")
                        .map(|p| para_text(p, cx, true))
                        .filter(|s| !s.trim().is_empty())
                        .collect::<Vec<_>>()
                        .join(" / ")
                        .replace('|', "\\|")
                        .replace('\n', " ");
                    // A cell spanning N columns becomes its text plus N-1 empty cells, so later
                    // values stay under their headers.
                    let span = child(c, "tcPr")
                        .and_then(|p| child(p, "gridSpan"))
                        .and_then(|g| attr(g, "val"))
                        .and_then(|v| v.parse::<usize>().ok())
                        .unwrap_or(1)
                        .clamp(1, 50);
                    std::iter::once(text).chain(std::iter::repeat_n(String::new(), span - 1))
                })
                .collect()
        })
        .filter(|r: &Vec<String>| !r.is_empty())
        .collect();
    if rows.is_empty() {
        return String::new();
    }
    let w = rows.iter().map(|r| r.len()).max().unwrap_or(1);
    let mut s = String::new();
    for (i, r) in rows.iter().enumerate() {
        let mut cells = r.clone();
        cells.resize(w, String::new());
        s += &format!("| {} |\n", cells.join(" | "));
        if i == 0 {
            s += &format!("|{}\n", "---|".repeat(w));
        }
    }
    s
}

struct Stats {
    paragraphs: usize,
    tables: usize,
    images: usize,
}

fn docx_body(parts: &[(String, Vec<u8>)]) -> Result<(String, Stats)> {
    let xml = part_str(parts, "word/document.xml")
        .ok_or_else(|| anyhow!("word/document.xml missing — not a Word document"))?;
    let d = Document::parse_with_options(
        &xml,
        roxmltree::ParsingOptions {
            allow_dtd: false,
            ..Default::default()
        },
    )
    .context("document.xml is not valid XML")?;
    let cx = docx_ctx(parts);
    let body = d
        .descendants()
        .find(|n| n.tag_name().name() == "body")
        .ok_or_else(|| anyhow!("document has no body"))?;
    let mut out = String::new();
    let mut st = Stats {
        paragraphs: 0,
        tables: 0,
        images: d
            .descendants()
            .filter(|n| n.tag_name().name() == "drawing" || n.tag_name().name() == "pict")
            .count(),
    };
    let mut counters: HashMap<(String, String), usize> = HashMap::new();
    fn blocks(
        n: Node,
        cx: &DocxCtx,
        out: &mut String,
        st: &mut Stats,
        counters: &mut HashMap<(String, String), usize>,
    ) {
        for c in n.children() {
            match c.tag_name().name() {
                "p" => {
                    let text = para_text(c, cx, true);
                    let ppr = child(c, "pPr");
                    let style = ppr
                        .and_then(|p| child(p, "pStyle"))
                        .and_then(|s| attr(s, "val"))
                        .unwrap_or("");
                    let sname = cx
                        .styles
                        .get(style)
                        .map(String::as_str)
                        .unwrap_or(style)
                        .to_lowercase();
                    if c.descendants()
                        .any(|x| x.tag_name().name() == "br" && attr(x, "type") == Some("page"))
                        && text.trim().is_empty()
                    {
                        continue;
                    }
                    if text.trim().is_empty() {
                        if !out.ends_with("\n\n") && !out.is_empty() {
                            out.push('\n');
                        }
                        continue;
                    }
                    st.paragraphs += 1;
                    let outline = ppr
                        .and_then(|p| child(p, "outlineLvl"))
                        .and_then(|o| attr(o, "val"))
                        .and_then(|v| v.parse::<usize>().ok());
                    let level = if sname == "title" {
                        Some(1)
                    } else if let Some(l) = sname
                        .strip_prefix("heading ")
                        .or_else(|| sname.strip_prefix("heading"))
                        .and_then(|l| l.trim().parse::<usize>().ok())
                    {
                        Some(l)
                    } else {
                        outline.filter(|l| *l < 6).map(|l| l + 1)
                    };
                    let plain = text.replace("**", "").replace('*', "");
                    if let Some(l) = level {
                        out.push_str(&format!(
                            "\n{} {}\n\n",
                            "#".repeat(l.clamp(1, 6)),
                            plain.trim()
                        ));
                        continue;
                    }
                    if let Some(np) = ppr.and_then(|p| child(p, "numPr")) {
                        let id = child(np, "numId")
                            .and_then(|x| attr(x, "val"))
                            .unwrap_or("0")
                            .to_string();
                        let lvl = child(np, "ilvl")
                            .and_then(|x| attr(x, "val"))
                            .unwrap_or("0")
                            .to_string();
                        if id != "0" {
                            let fmt = cx
                                .numbering
                                .get(&id)
                                .and_then(|m| m.get(&lvl))
                                .map(String::as_str)
                                .unwrap_or("bullet");
                            let indent = "  ".repeat(lvl.parse::<usize>().unwrap_or(0).min(6));
                            if fmt == "bullet" || fmt == "none" {
                                out.push_str(&format!("{indent}- {}\n", text.trim()));
                            } else {
                                let k = counters.entry((id.clone(), lvl.clone())).or_insert(0);
                                *k += 1;
                                out.push_str(&format!("{indent}{}. {}\n", k, text.trim()));
                            }
                            continue;
                        }
                    }
                    if sname.contains("quote") {
                        out.push_str(&format!("> {}\n\n", text.trim().trim_matches('*')));
                    } else {
                        out.push_str(&format!("{}\n\n", text.trim_end()));
                    }
                }
                "tbl" => {
                    st.tables += 1;
                    out.push_str(&format!("\n{}\n", table_md(c, cx)));
                }
                "sdt" | "sdtContent" | "customXml" | "ins" => blocks(c, cx, out, st, counters),
                _ => {}
            }
        }
    }
    blocks(body, &cx, &mut out, &mut st, &mut counters);
    Ok((tidy(&out), st))
}

fn tidy(s: &str) -> String {
    let mut out = String::new();
    let mut blank = 0;
    for l in s.lines() {
        if l.trim().is_empty() {
            blank += 1;
            if blank > 1 {
                continue;
            }
        } else {
            blank = 0;
        }
        out.push_str(l.trim_end());
        out.push('\n');
    }
    out.trim().to_string()
}

fn core_props(parts: &[(String, Vec<u8>)]) -> Vec<(String, String)> {
    let mut v = Vec::new();
    if let Some(x) = part_str(parts, "docProps/core.xml")
        && let Ok(d) = Document::parse(&x)
    {
        for (tag, label) in [
            ("title", "Title"),
            ("subject", "Subject"),
            ("creator", "Author"),
            ("description", "Description"),
            ("keywords", "Keywords"),
            ("lastModifiedBy", "Last modified by"),
            ("created", "Created"),
            ("modified", "Modified"),
        ] {
            if let Some(n) = d.descendants().find(|n| n.tag_name().name() == tag)
                && let Some(t) = n.text().map(str::trim).filter(|t| !t.is_empty())
            {
                let t = if matches!(tag, "created" | "modified") {
                    t.replacen('T', " ", 1).trim_end_matches('Z').to_string()
                } else {
                    t.to_string()
                };
                v.push((label.to_string(), t));
            }
        }
    }
    v
}

fn odt_body(parts: &[(String, Vec<u8>)]) -> Result<String> {
    let xml = part_str(parts, "content.xml")
        .ok_or_else(|| anyhow!("content.xml missing — not an OpenDocument file"))?;
    let d = Document::parse(&xml)?;
    fn text(n: Node) -> String {
        let mut s = String::new();
        for c in n.children() {
            if c.is_text() {
                s += c.text().unwrap_or("");
            } else {
                match c.tag_name().name() {
                    "s" => s += &" ".repeat(attr(c, "c").and_then(|x| x.parse().ok()).unwrap_or(1)),
                    "tab" => s.push('\t'),
                    "line-break" => s.push('\n'),
                    "note" => {}
                    _ => s += &text(c),
                }
            }
        }
        s
    }
    fn list(l: Node, out: &mut String, depth: usize) {
        for item in l.children().filter(|i| i.tag_name().name() == "list-item") {
            for x in item.children() {
                match x.tag_name().name() {
                    "p" | "h" => {
                        out.push_str(&format!("{}- {}\n", "  ".repeat(depth), text(x).trim()))
                    }
                    "list" => list(x, out, depth + 1),
                    _ => {}
                }
            }
        }
    }
    fn blocks(n: Node, out: &mut String, depth: usize) {
        for c in n.children() {
            match c.tag_name().name() {
                "h" => {
                    let l: usize = attr(c, "outline-level")
                        .and_then(|x| x.parse().ok())
                        .unwrap_or(1);
                    out.push_str(&format!(
                        "\n{} {}\n\n",
                        "#".repeat(l.clamp(1, 6)),
                        text(c).trim()
                    ));
                }
                "p" => {
                    let t = text(c);
                    if !t.trim().is_empty() {
                        out.push_str(&format!("{}\n\n", t.trim_end()));
                    }
                }
                "list" => {
                    list(c, out, depth);
                    out.push('\n');
                }
                "table" => {
                    let rows: Vec<Vec<String>> = c
                        .descendants()
                        .filter(|r| r.tag_name().name() == "table-row")
                        .map(|r| {
                            r.children()
                                .filter(|x| x.tag_name().name() == "table-cell")
                                .map(|x| text(x).trim().replace('|', "\\|").replace('\n', " "))
                                .collect()
                        })
                        .collect();
                    for (i, r) in rows.iter().enumerate() {
                        out.push_str(&format!("| {} |\n", r.join(" | ")));
                        if i == 0 {
                            out.push_str(&format!("|{}\n", "---|".repeat(r.len().max(1))));
                        }
                    }
                    out.push('\n');
                }
                "section" | "text" | "body" => blocks(c, out, depth),
                _ => {}
            }
        }
    }
    let mut out = String::new();
    if let Some(b) = d.descendants().find(|n| {
        n.tag_name().name() == "text" && n.parent().is_some_and(|p| p.tag_name().name() == "body")
    }) {
        blocks(b, &mut out, 0);
    }
    Ok(tidy(&out))
}

fn pptx_body(parts: &[(String, Vec<u8>)]) -> Result<(String, usize)> {
    let num = |n: &str, pre: &str| {
        n.strip_prefix(pre)
            .and_then(|r| r.strip_suffix(".xml"))
            .and_then(|x| x.parse::<usize>().ok())
    };
    let mut slides: Vec<(usize, &[u8])> = parts
        .iter()
        .filter_map(|(n, b)| Some((num(n, "ppt/slides/slide")?, b.as_slice())))
        .collect();
    slides.sort_by_key(|s| s.0);
    if slides.is_empty() {
        bail!("no slides found — not a PowerPoint file");
    }
    let paras = |b: &[u8]| -> Vec<String> {
        let x = String::from_utf8_lossy(b);
        let Ok(d) = Document::parse(&x) else {
            return vec![];
        };
        d.descendants()
            .filter(|n| {
                n.tag_name().name() == "p"
                    && n.tag_name()
                        .namespace()
                        .is_some_and(|ns| ns.contains("drawingml"))
            })
            .map(|p| {
                p.descendants()
                    .filter(|t| t.tag_name().name() == "t")
                    .filter_map(|t| t.text())
                    .collect::<String>()
            })
            .filter(|s| !s.trim().is_empty())
            .collect()
    };
    let mut out = String::new();
    for (n, b) in &slides {
        let ps = paras(b);
        out += &format!(
            "## Slide {n}{}\n",
            ps.first()
                .map(|t| format!(": {}", t.trim()))
                .unwrap_or_default()
        );
        for p in ps.iter().skip(1) {
            out += &format!("- {}\n", p.trim());
        }
        if let Some(notes) = part(parts, &format!("ppt/notesSlides/notesSlide{n}.xml")) {
            let ns: Vec<String> = paras(notes)
                .into_iter()
                .filter(|t| t.trim().parse::<usize>().is_err())
                .collect();
            if !ns.is_empty() {
                out += &format!("Notes: {}\n", ns.join(" "));
            }
        }
        out.push('\n');
    }
    Ok((out.trim().to_string(), slides.len()))
}

/// Minimal RTF → text: drops destinations (font tables, pictures…), decodes \'hh and \uN.
pub fn rtf_to_text(rtf: &[u8]) -> String {
    let s: Vec<char> = rtf.iter().map(|&b| b as char).collect();
    let mut out = String::new();
    let mut i = 0;
    let mut skip_depth: Option<usize> = None;
    let mut depth = 0usize;
    let mut uc = 1usize;
    let mut pending_skip = 0usize;
    let skip_dest = [
        "fonttbl",
        "colortbl",
        "stylesheet",
        "info",
        "pict",
        "header",
        "footer",
        "footnote",
        "listtable",
        "listoverridetable",
        "rsidtbl",
        "generator",
        "xmlnstbl",
        "themedata",
        "colorschememapping",
        "datastore",
        "latentstyles",
        "object",
        "fldinst",
    ];
    while i < s.len() {
        let c = s[i];
        match c {
            '{' => {
                depth += 1;
                i += 1;
            }
            '}' => {
                if skip_depth == Some(depth) {
                    skip_depth = None;
                }
                depth = depth.saturating_sub(1);
                i += 1;
            }
            '\\' => {
                i += 1;
                let Some(&n) = s.get(i) else { break };
                if n == '\'' {
                    let hex: String = s
                        .get(i + 1..i + 3)
                        .map(|x| x.iter().collect())
                        .unwrap_or_default();
                    i += 3;
                    if pending_skip > 0 {
                        pending_skip -= 1;
                        continue;
                    }
                    if skip_depth.is_none()
                        && let Ok(b) = u8::from_str_radix(&hex, 16)
                    {
                        out.push(cp1252(b));
                    }
                } else if n == '*' {
                    skip_depth.get_or_insert(depth);
                    i += 1;
                } else if n.is_ascii_alphabetic() {
                    let st = i;
                    while i < s.len() && s[i].is_ascii_alphabetic() {
                        i += 1;
                    }
                    let word: String = s[st..i].iter().collect();
                    let nst = i;
                    if i < s.len() && (s[i] == '-' || s[i].is_ascii_digit()) {
                        i += 1;
                        while i < s.len() && s[i].is_ascii_digit() {
                            i += 1;
                        }
                    }
                    let arg: Option<i64> = s[nst..i].iter().collect::<String>().parse().ok();
                    if i < s.len() && s[i] == ' ' {
                        i += 1;
                    }
                    if skip_dest.contains(&word.as_str()) {
                        skip_depth.get_or_insert(depth);
                    }
                    if skip_depth.is_some() {
                        continue;
                    }
                    match word.as_str() {
                        "par" | "line" | "row" | "sect" | "page" => out.push('\n'),
                        "tab" | "cell" => out.push('\t'),
                        "emdash" => out.push('—'),
                        "endash" => out.push('–'),
                        "bullet" => out.push('•'),
                        "lquote" => out.push('‘'),
                        "rquote" => out.push('’'),
                        "ldblquote" => out.push('“'),
                        "rdblquote" => out.push('”'),
                        "uc" => uc = arg.unwrap_or(1).max(0) as usize,
                        "u" => {
                            let v = arg.unwrap_or(0);
                            let v = if v < 0 { v + 65536 } else { v } as u32;
                            out.extend(char::from_u32(v));
                            pending_skip = uc;
                        }
                        _ => {}
                    }
                } else {
                    // Escaped symbol: \\ \{ \} \~ \- \_
                    if skip_depth.is_none() {
                        match n {
                            '~' => out.push('\u{a0}'),
                            '_' => out.push('-'),
                            '-' => {}
                            '\n' | '\r' => out.push('\n'),
                            x => out.push(x),
                        }
                    }
                    i += 1;
                }
            }
            '\r' | '\n' => i += 1,
            _ => {
                if pending_skip > 0 {
                    pending_skip -= 1;
                } else if skip_depth.is_none() {
                    out.push(c);
                }
                i += 1;
            }
        }
    }
    tidy(&out)
}

fn cp1252(b: u8) -> char {
    const HI: [char; 32] = [
        '€', '\u{81}', '‚', 'ƒ', '„', '…', '†', '‡', 'ˆ', '‰', 'Š', '‹', 'Œ', '\u{8d}', 'Ž',
        '\u{8f}', '\u{90}', '‘', '’', '“', '”', '•', '–', '—', '˜', '™', 'š', '›', 'œ', '\u{9d}',
        'ž', 'Ÿ',
    ];
    if (0x80..0xA0).contains(&b) {
        HI[(b - 0x80) as usize]
    } else {
        b as char
    }
}

/// Legacy Word 97-2003 .doc: read the piece table from the OLE container.
fn doc97_text(bytes: &[u8]) -> Result<String> {
    let mut cf =
        cfb::CompoundFile::open(Cursor::new(bytes)).context("not a valid .doc (OLE) file")?;
    let mut wd = Vec::new();
    cf.open_stream("/WordDocument")
        .context("no WordDocument stream — not a Word file")?
        .read_to_end(&mut wd)?;
    if wd.len() < 0x01AA {
        bail!("WordDocument stream too short");
    }
    let u16_at = |b: &[u8], o: usize| u16::from_le_bytes([b[o], b[o + 1]]);
    let u32_at = |b: &[u8], o: usize| u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]);
    if u16_at(&wd, 0) != 0xA5EC {
        bail!("unsupported Word format (pre-97 or not a Word document)");
    }
    let flags = u16_at(&wd, 0x0A);
    if flags & 0x0100 != 0 {
        bail!("this .doc is encrypted");
    }
    let table = if flags & 0x0200 != 0 {
        "/1Table"
    } else {
        "/0Table"
    };
    let mut tb = Vec::new();
    cf.open_stream(table)
        .with_context(|| format!("missing {table} stream"))?
        .read_to_end(&mut tb)?;
    let fc_clx = u32_at(&wd, 0x01A2) as usize;
    let lcb_clx = u32_at(&wd, 0x01A6) as usize;
    if fc_clx + lcb_clx > tb.len() || lcb_clx == 0 {
        bail!("damaged piece table");
    }
    let clx = &tb[fc_clx..fc_clx + lcb_clx];
    let mut p = 0;
    while p < clx.len() && clx[p] == 0x01 {
        let cb = u16_at(clx, p + 1) as usize;
        p += 3 + cb;
    }
    if p + 5 > clx.len() || clx[p] != 0x02 {
        bail!("damaged piece table");
    }
    let lcb = u32_at(clx, p + 1) as usize;
    let plc = &clx[p + 5..(p + 5 + lcb).min(clx.len())];
    let n = (plc.len().saturating_sub(4)) / 12;
    let mut out = String::new();
    for k in 0..n {
        let cp0 = u32_at(plc, k * 4) as usize;
        let cp1 = u32_at(plc, (k + 1) * 4) as usize;
        let pcd = &plc[(n + 1) * 4 + k * 8..];
        let fc = u32_at(pcd, 2);
        let len = cp1.saturating_sub(cp0);
        if fc & 0x4000_0000 != 0 {
            let start = ((fc & !0x4000_0000) / 2) as usize;
            if let Some(b) = wd.get(start..start + len) {
                out.extend(b.iter().map(|&c| cp1252(c)));
            }
        } else {
            let start = fc as usize;
            if let Some(b) = wd.get(start..start + len * 2) {
                let u: Vec<u16> = b
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| u16::from_le_bytes(*c))
                    .collect();
                out += &String::from_utf16_lossy(&u);
            }
        }
        if out.len() > MAX_TEXT * 2 {
            break;
        }
    }
    // Word control characters: \r paragraph, \x07 cell/row end, \x0b line break, \x0c page break,
    // \x13..\x15 field codes (keep the result, drop the instruction).
    let mut clean = String::new();
    let mut in_field_code = 0;
    for c in out.chars() {
        match c {
            '\u{13}' => in_field_code += 1,
            '\u{14}' => in_field_code = 0,
            '\u{15}' => in_field_code = 0,
            _ if in_field_code > 0 => {}
            '\r' => clean.push('\n'),
            '\u{7}' => clean.push('\t'),
            '\u{b}' => clean.push('\n'),
            '\u{c}' => clean.push_str("\n\n"),
            '\u{1}' | '\u{8}' => {}
            c => clean.push(c),
        }
    }
    Ok(tidy(&clean))
}

fn doc_to_text(ctx: &Ctx, a: &Args) -> Result<String> {
    let src = load(ctx, &a.str("source")?)?;
    let mut ext = src.ext.as_str();
    let sniffed = super::files::sniff(&src.bytes);
    if !sniffed.is_empty() && sniffed != "zip" {
        ext = sniffed;
    }
    let mut head = heading("Document Text")
        + &format!(
            "Source: {}\nSize: {}\n",
            src.name,
            size(src.bytes.len() as u64)
        );
    let body = match ext {
        "docx" | "docm" | "dotx" => {
            let parts = unzip(&src.bytes)?;
            let (b, st) = docx_body(&parts)?;
            head += &format!(
                "Format: DOCX\nParagraphs: {} · Tables: {} · Images: {}\n",
                st.paragraphs, st.tables, st.images
            );
            for (k, v) in core_props(&parts) {
                head += &format!("{k}: {v}\n");
            }
            if st.images > 0 && b.split_whitespace().count() < 20 {
                head += "Note: the document is mostly images; use image_to_text on them or convert it to PDF and use pdf_to_text (which OCRs).\n";
            }
            b
        }
        "odt" => {
            head += "Format: OpenDocument Text\n";
            odt_body(&unzip(&src.bytes)?)?
        }
        "pptx" => {
            let (b, n) = pptx_body(&unzip(&src.bytes)?)?;
            head += &format!("Format: PowerPoint · {n} slides\n");
            b
        }
        "rtf" => {
            head += "Format: RTF\n";
            rtf_to_text(&src.bytes)
        }
        "ole" | "doc" | "dot" => {
            head += "Format: Word 97-2003 (.doc) — text only\n";
            doc97_text(&src.bytes)?
        }
        "pdf" => bail!("{} is a PDF; use pdf_to_text", src.name),
        "xlsx" | "xls" | "ods" => bail!("{} is a spreadsheet; use excel_to_text", src.name),
        "png" | "jpg" | "gif" | "webp" | "bmp" => {
            bail!("{} is an image; use image_to_text", src.name)
        }
        e => bail!(
            "unsupported document type '{e}' (supported: .docx .doc .odt .pptx .rtf; plain text → read_text_file)"
        ),
    };
    let words = body.split_whitespace().count();
    head += &format!("Words: {words}\n\n");
    Ok(head + &super::util::clip(&body, MAX_TEXT))
}

// ── writing: shared config ──────────────────────────────────────────────────

pub fn xml_escape(s: &str) -> String {
    let mut o = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '&' => o += "&amp;",
            '<' => o += "&lt;",
            '>' => o += "&gt;",
            '"' => o += "&quot;",
            // Characters XML 1.0 forbids.
            c if (c as u32) < 0x20 && !matches!(c, '\t' | '\n' | '\r') => {}
            c => o.push(c),
        }
    }
    o
}

fn color_hex(c: &str) -> Result<String> {
    let named = match c.trim().to_lowercase().as_str() {
        "red" => "FF0000",
        "blue" => "0070C0",
        "darkblue" => "003366",
        "green" => "00B050",
        "darkgreen" => "006400",
        "orange" => "FF6600",
        "purple" => "7030A0",
        "black" => "000000",
        "gray" | "grey" => "808080",
        "lightgray" | "lightgrey" => "D3D3D3",
        "white" => "FFFFFF",
        "yellow" => "FFD700",
        "pink" => "FF69B4",
        "teal" => "008080",
        "brown" => "8B4513",
        "gold" => "DAA520",
        _ => "",
    };
    if !named.is_empty() {
        return Ok(named.into());
    }
    Ok(super::color::hex(super::color::parse_color(c)?)
        .trim_start_matches('#')
        .to_uppercase())
}

/// "1in", "2.5cm", "25mm", "72pt", "1440" (twips) → twips.
fn twips(s: &str) -> Option<i64> {
    let s = s.trim().to_lowercase();
    let (num, unit) = s.split_at(s.find(|c: char| c.is_ascii_alphabetic()).unwrap_or(s.len()));
    let v: f64 = num.trim().parse().ok()?;
    let t = match unit.trim() {
        "in" | "\"" => v * 1440.0,
        "cm" => v * 1440.0 / 2.54,
        "mm" => v * 144.0 / 2.54,
        "pt" => v * 20.0,
        "px" => v * 15.0,
        "" => {
            if v < 30.0 {
                v * 1440.0
            } else {
                v
            }
        }
        _ => return None,
    };
    Some(t.round() as i64)
}

#[derive(Clone)]
struct DocCfg {
    font: String,
    size: f64,
    page: (i64, i64),
    margins: [i64; 4], // top, right, bottom, left
    accent: String,
    line: f64,
    page_numbers: Option<(bool, String)>, // (top?, align)
    header: Option<String>,
    footer: Option<String>,
    title: Option<String>,
    author: Option<String>,
    subject: Option<String>,
}

impl DocCfg {
    fn parse(fm: &[(String, String)]) -> Result<Self> {
        let get = |k: &str| {
            fm.iter()
                .find(|(kk, _)| kk.eq_ignore_ascii_case(k))
                .map(|(_, v)| v.clone())
                .filter(|v| !v.is_empty())
        };
        let page = match get("pagesize").unwrap_or_default().to_lowercase().as_str() {
            "a4" => (11906, 16838),
            "legal" => (12240, 20160),
            "a5" => (8391, 11906),
            _ => (12240, 15840),
        };
        let mut margins = [1440i64; 4];
        if let Some(m) = get("margins") {
            if m.contains(':') {
                for part in m.split([' ', ',']).filter(|p| p.contains(':')) {
                    let (k, v) = part.split_once(':').unwrap();
                    let t = twips(v).ok_or_else(|| anyhow!("bad margin '{v}'"))?;
                    match k.trim().to_lowercase().as_str() {
                        "top" => margins[0] = t,
                        "right" => margins[1] = t,
                        "bottom" => margins[2] = t,
                        "left" => margins[3] = t,
                        _ => {}
                    }
                }
            } else {
                margins = [twips(&m).ok_or_else(|| anyhow!("bad margins '{m}'"))?; 4];
            }
        }
        for m in &mut margins {
            *m = (*m).clamp(0, 4320);
        }
        let pn = get("pagenumbers")
            .unwrap_or_else(|| "bottom-center".into())
            .to_lowercase();
        let page_numbers = if matches!(pn.as_str(), "false" | "none" | "no" | "off") {
            None
        } else {
            let top = pn.starts_with("top");
            let al = if pn.contains("right") {
                "right"
            } else if pn.contains("left") {
                "left"
            } else {
                "center"
            };
            Some((top, al.to_string()))
        };
        Ok(Self {
            font: get("font").unwrap_or_else(|| "Calibri".into()),
            size: get("fontsize")
                .and_then(|v| v.parse().ok())
                .unwrap_or(11.0f64)
                .clamp(6.0, 72.0),
            page,
            margins,
            accent: get("accentcolor")
                .map(|c| color_hex(&c))
                .transpose()?
                .unwrap_or_else(|| "2E74B5".into()),
            line: get("linespacing")
                .and_then(|v| v.parse().ok())
                .unwrap_or(1.15f64)
                .clamp(0.8, 3.0),
            page_numbers,
            header: get("header"),
            footer: get("footer"),
            title: get("title"),
            author: get("author"),
            subject: get("subject"),
        })
    }
}

// ── inline markdown → runs ──────────────────────────────────────────────────

#[derive(Clone, Default, Debug)]
struct Style {
    b: bool,
    i: bool,
    u: bool,
    strike: bool,
    code: bool,
    color: Option<String>,
    size: Option<f64>,
    link: Option<String>,
}

#[derive(Debug)]
struct Run {
    text: String,
    st: Style,
}

fn inline(s: &str, st: &Style, out: &mut Vec<Run>) {
    let push = |out: &mut Vec<Run>, t: &str, st: &Style| {
        if t.is_empty() {
            return;
        }
        match out.last_mut() {
            Some(r) if format!("{:?}", r.st) == format!("{st:?}") => r.text.push_str(t),
            _ => out.push(Run {
                text: t.to_string(),
                st: st.clone(),
            }),
        }
    };
    let mut i = 0;
    let mut lit = String::new();
    while i < s.len() {
        let rest = &s[i..];
        let mut handled = false;
        if let Some(r) = rest.strip_prefix('\\')
            && let Some(c) = r.chars().next()
            && "\\*_~`[]{}#|".contains(c)
        {
            lit.push(c);
            i += 1 + c.len_utf8();
            continue;
        }
        // Delimited spans.
        for (open, close, f) in [
            ("***", "***", 0u8),
            ("**", "**", 1),
            ("__", "__", 2),
            ("~~", "~~", 3),
            ("*", "*", 4),
            ("`", "`", 5),
        ] {
            if let Some(r) = rest.strip_prefix(open)
                && !r.starts_with(' ')
                && let Some(end) = closing(r, close)
            {
                let inner = &r[..end];
                let mut ns = st.clone();
                match f {
                    0 => {
                        ns.b = true;
                        ns.i = true
                    }
                    1 => ns.b = true,
                    2 => ns.u = true,
                    3 => ns.strike = true,
                    4 => ns.i = true,
                    _ => ns.code = true,
                }
                push(out, &std::mem::take(&mut lit), st);
                if f == 5 {
                    push(out, inner, &ns);
                } else {
                    inline(inner, &ns, out);
                }
                i += open.len() + end + close.len();
                handled = true;
                break;
            }
        }
        if handled {
            continue;
        }
        // [text](url) and [text]{attrs}
        if let Some(r) = rest.strip_prefix('[')
            && let Some(close) = find_matching(r)
        {
            let label = &r[..close];
            let after = &r[close + 1..];
            if let Some(a) = after.strip_prefix('(')
                && let Some(e) = a.find(')')
            {
                let url = a[..e].trim();
                if url.starts_with("http://")
                    || url.starts_with("https://")
                    || url.starts_with("mailto:")
                {
                    let mut ns = st.clone();
                    ns.link = Some(url.to_string());
                    push(out, &std::mem::take(&mut lit), st);
                    inline(label, &ns, out);
                    i += 1 + close + 1 + 1 + e + 1;
                    continue;
                }
            }
            if let Some(a) = after.strip_prefix('{')
                && let Some(e) = a.find('}')
            {
                let mut ns = st.clone();
                for kv in a[..e].split([' ', ';', ',']).filter(|x| !x.is_empty()) {
                    if let Some((k, v)) = kv.split_once(':') {
                        match k.trim().to_lowercase().as_str() {
                            "color" | "colour" => ns.color = color_hex(v).ok(),
                            "size" => ns.size = v.trim().trim_end_matches("pt").parse().ok(),
                            _ => {}
                        }
                    } else {
                        match kv.to_lowercase().as_str() {
                            "bold" => ns.b = true,
                            "italic" => ns.i = true,
                            "underline" => ns.u = true,
                            _ => {}
                        }
                    }
                }
                push(out, &std::mem::take(&mut lit), st);
                inline(label, &ns, out);
                i += 1 + close + 1 + 1 + e + 1;
                continue;
            }
        }
        let c = rest.chars().next().unwrap();
        lit.push(c);
        i += c.len_utf8();
    }
    push(out, &lit, st);
}

/// First closing delimiter that leaves the '*'s inside balanced, so "**a *b***" pairs correctly.
fn closing(r: &str, close: &str) -> Option<usize> {
    // Overlapping search: in "both***" the "**" that closes is the last two stars.
    (1..r.len())
        .filter(|&i| r.is_char_boundary(i) && r[i..].starts_with(close))
        .find(|&i| !close.contains('*') || r[..i].matches('*').count().is_multiple_of(2))
}

fn find_matching(r: &str) -> Option<usize> {
    let mut depth = 0;
    for (i, c) in r.char_indices() {
        match c {
            '[' => depth += 1,
            ']' if depth == 0 => return Some(i),
            ']' => depth -= 1,
            _ => {}
        }
    }
    None
}

// ── markdown → WordprocessingML ─────────────────────────────────────────────

const NS_R: &str = "http://schemas.openxmlformats.org/officeDocument/2006/relationships";
const REL: &str = "http://schemas.openxmlformats.org/officeDocument/2006/relationships";

struct Rel {
    id: String,
    kind: &'static str,
    target: String,
    external: bool,
}

/// Base run look for a block (quotes are grey italic, code is monospace…).
#[derive(Clone, Default)]
struct Base {
    font: Option<String>,
    size: Option<f64>,
    color: Option<String>,
    b: bool,
    i: bool,
}

struct Gen<'a> {
    ctx: &'a Ctx,
    cfg: &'a DocCfg,
    /// numbering.xml available (new documents); appends use text bullets.
    numbering: bool,
    rels: Vec<Rel>,
    media: Vec<(String, Vec<u8>)>,
    prefix: String,
    nums: Vec<u32>,
    img_n: u32,
    toc: bool,
    warnings: Vec<String>,
}

impl<'a> Gen<'a> {
    fn rel(&mut self, kind: &'static str, target: String, external: bool) -> String {
        if let Some(r) = self
            .rels
            .iter()
            .find(|r| r.kind == kind && r.target == target)
        {
            return r.id.clone();
        }
        let id = format!("{}{}", self.prefix, self.rels.len() + 1);
        self.rels.push(Rel {
            id: id.clone(),
            kind,
            target,
            external,
        });
        id
    }

    fn rpr(&self, st: &Style, base: &Base) -> String {
        let mut r = String::new();
        let font = if st.code {
            Some("Consolas".to_string())
        } else {
            base.font.clone()
        };
        if let Some(f) = font {
            let f = xml_escape(&f);
            r += &format!(r#"<w:rFonts w:ascii="{f}" w:hAnsi="{f}" w:cs="{f}"/>"#);
        }
        if st.b || base.b {
            r += "<w:b/><w:bCs/>";
        }
        if st.i || base.i {
            r += "<w:i/><w:iCs/>";
        }
        if st.strike {
            r += "<w:strike/>";
        }
        let color = if st.link.is_some() && st.color.is_none() {
            Some("0563C1".to_string())
        } else {
            st.color.clone().or_else(|| base.color.clone())
        };
        if let Some(c) = color {
            r += &format!(r#"<w:color w:val="{c}"/>"#);
        }
        if let Some(sz) = st.size.or(base.size).or(if st.code {
            Some(self.cfg.size - 1.0)
        } else {
            None
        }) {
            let hp = (sz * 2.0).round() as i64;
            r += &format!(r#"<w:sz w:val="{hp}"/><w:szCs w:val="{hp}"/>"#);
        }
        if st.u || st.link.is_some() {
            r += r#"<w:u w:val="single"/>"#;
        }
        if st.code {
            r += r#"<w:shd w:val="clear" w:color="auto" w:fill="F2F2F2"/>"#;
        }
        if r.is_empty() {
            r
        } else {
            format!("<w:rPr>{r}</w:rPr>")
        }
    }

    fn text_runs(text: &str, rpr: &str) -> String {
        let mut s = String::new();
        for (k, line) in text.split('\n').enumerate() {
            if k > 0 {
                s += &format!("<w:r>{rpr}<w:br/></w:r>");
            }
            for (j, piece) in line.split('\t').enumerate() {
                if j > 0 {
                    s += &format!("<w:r>{rpr}<w:tab/></w:r>");
                }
                if !piece.is_empty() {
                    s += &format!(
                        r#"<w:r>{rpr}<w:t xml:space="preserve">{}</w:t></w:r>"#,
                        xml_escape(piece)
                    );
                }
            }
        }
        s
    }

    fn runs(&mut self, md: &str, base: &Base) -> String {
        let mut rs = Vec::new();
        inline(md, &Style::default(), &mut rs);
        let mut s = String::new();
        for r in rs {
            let rpr = self.rpr(&r.st, base);
            let body = Self::text_runs(&r.text, &rpr);
            match &r.st.link {
                Some(url) => {
                    let id = self.rel("hyperlink", url.clone(), true);
                    s += &format!(
                        r#"<w:hyperlink xmlns:r="{NS_R}" r:id="{id}" w:history="1">{body}</w:hyperlink>"#
                    );
                }
                None => s += &body,
            }
        }
        s
    }

    fn spacing(&self, before: i64, after: i64) -> String {
        format!(
            r#"<w:spacing w:before="{before}" w:after="{after}" w:line="{}" w:lineRule="auto"/>"#,
            (self.cfg.line * 240.0).round() as i64
        )
    }

    fn image(&mut self, alt: &str, src: &str, attrs: &str, align: &str) -> String {
        let loaded = load(self.ctx, src).and_then(|s| {
            let img = image::load_from_memory(&s.bytes)
                .map_err(|e| anyhow!("{} is not a supported image: {e}", s.name))?;
            let (bytes, ext) = match super::files::sniff(&s.bytes) {
                "png" => (s.bytes.clone(), "png"),
                "jpg" => (s.bytes.clone(), "jpeg"),
                _ => {
                    let mut b = Vec::new();
                    img.write_to(&mut Cursor::new(&mut b), image::ImageFormat::Png)?;
                    (b, "png")
                }
            };
            Ok((bytes, ext, img.width(), img.height()))
        });
        let (bytes, ext, w, h) = match loaded {
            Ok(x) => x,
            Err(e) => {
                self.warnings.push(format!("image '{src}' skipped: {e}"));
                let runs = self.runs(
                    &format!("[image: {alt}]"),
                    &Base {
                        i: true,
                        color: Some("808080".into()),
                        ..Default::default()
                    },
                );
                return self.para("", &runs, 0, 120);
            }
        };
        let text_w = (self.cfg.page.0 - self.cfg.margins[1] - self.cfg.margins[3]) * 635; // EMU
        let mut cx = w as i64 * 9525; // 96 dpi
        let mut align = align.to_string();
        for kv in attrs.split([' ', ';', ',']).filter(|x| !x.is_empty()) {
            if let Some((k, v)) = kv.split_once(':') {
                match k.trim().to_lowercase().as_str() {
                    "width" => {
                        let v = v.trim();
                        if let Some(p) = v.strip_suffix('%') {
                            if let Ok(p) = p.parse::<f64>() {
                                cx = (text_w as f64 * p / 100.0) as i64;
                            }
                        } else if let Some(t) = twips(v) {
                            cx = t * 635;
                        }
                    }
                    "align" => align = v.trim().to_lowercase(),
                    _ => {}
                }
            }
        }
        cx = cx.clamp(9525 * 16, text_w);
        let cy = cx * h as i64 / w.max(1) as i64;
        self.img_n += 1;
        let n = self.img_n;
        let name = format!("media/{}img{n}.{ext}", self.prefix.to_lowercase());
        self.media.push((format!("word/{name}"), bytes));
        let rid = self.rel("image", name, false);
        let alt_x = xml_escape(alt);
        let drawing = format!(
            r#"<w:r><w:drawing><wp:inline xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing" distT="0" distB="0" distL="0" distR="0"><wp:extent cx="{cx}" cy="{cy}"/><wp:docPr id="{id}" name="Picture {n}" descr="{alt_x}"/><wp:cNvGraphicFramePr><a:graphicFrameLocks xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" noChangeAspect="1"/></wp:cNvGraphicFramePr><a:graphic xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture"><pic:pic xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture"><pic:nvPicPr><pic:cNvPr id="{id}" name="img{n}.{ext}" descr="{alt_x}"/><pic:cNvPicPr/></pic:nvPicPr><pic:blipFill><a:blip xmlns:r="{NS_R}" r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill><pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr></pic:pic></a:graphicData></a:graphic></wp:inline></w:drawing></w:r>"#,
            id = 1000 + n + if self.prefix.is_empty() { 0 } else { 5000 },
        );
        let jc = match align.as_str() {
            "center" | "centre" => "center",
            "right" => "right",
            _ => "left",
        };
        format!(
            r#"<w:p><w:pPr>{}<w:jc w:val="{jc}"/></w:pPr>{drawing}</w:p>"#,
            self.spacing(60, 120)
        )
    }

    fn para(&self, ppr_extra: &str, runs: &str, before: i64, after: i64) -> String {
        format!(
            "<w:p><w:pPr>{}{}</w:pPr>{runs}</w:p>",
            self.spacing(before, after),
            ppr_extra
        )
    }

    fn jc(align: &str) -> String {
        match align {
            "center" | "right" | "both" => format!(r#"<w:jc w:val="{align}"/>"#),
            _ => String::new(),
        }
    }

    fn table(&mut self, rows: &[Vec<String>], align: &str) -> String {
        // Parse cells: {bg:#hex} prefix and ^^N span suffix.
        struct Cell {
            text: String,
            bg: Option<String>,
            span: usize,
        }
        let parsed: Vec<Vec<Cell>> = rows
            .iter()
            .map(|r| {
                r.iter()
                    .map(|c| {
                        let mut t = c.trim().to_string();
                        let mut bg = None;
                        if let Some(rest) = t.strip_prefix("{bg:")
                            && let Some(e) = rest.find('}')
                        {
                            bg = color_hex(&rest[..e]).ok();
                            t = rest[e + 1..].trim().to_string();
                        }
                        let mut span = 1;
                        if let Some(p) = t.rfind("^^")
                            && let Ok(n) = t[p + 2..].trim().parse::<usize>()
                        {
                            span = n.clamp(1, 50);
                            t = t[..p].trim().to_string();
                        }
                        Cell { text: t, bg, span }
                    })
                    .collect()
            })
            .collect();
        let cols = parsed
            .iter()
            .map(|r| r.iter().map(|c| c.span).sum::<usize>())
            .max()
            .unwrap_or(1)
            .max(1);
        let text_w = self.cfg.page.0 - self.cfg.margins[1] - self.cfg.margins[3];
        let cw = text_w / cols as i64;
        let border = |side: &str| {
            format!(r#"<w:{side} w:val="single" w:sz="4" w:space="0" w:color="BFBFBF"/>"#)
        };
        let mut s = format!(
            r#"<w:tbl><w:tblPr><w:tblW w:w="5000" w:type="pct"/>{}<w:tblBorders>{}{}{}{}{}{}</w:tblBorders><w:tblLayout w:type="fixed"/><w:tblCellMar><w:top w:w="40" w:type="dxa"/><w:left w:w="100" w:type="dxa"/><w:bottom w:w="40" w:type="dxa"/><w:right w:w="100" w:type="dxa"/></w:tblCellMar><w:tblLook w:val="04A0" w:firstRow="1" w:lastRow="0" w:firstColumn="0" w:lastColumn="0" w:noHBand="0" w:noVBand="1"/></w:tblPr><w:tblGrid>{}</w:tblGrid>"#,
            if align == "center" {
                r#"<w:jc w:val="center"/>"#
            } else {
                ""
            },
            border("top"),
            border("left"),
            border("bottom"),
            border("right"),
            border("insideH"),
            border("insideV"),
            format!(r#"<w:gridCol w:w="{cw}"/>"#).repeat(cols)
        );
        for (ri, row) in parsed.iter().enumerate() {
            let header = ri == 0;
            s += if header {
                "<w:tr><w:trPr><w:tblHeader/></w:trPr>"
            } else {
                "<w:tr>"
            };
            let mut used = 0;
            for (ci, c) in row.iter().enumerate() {
                let mut span = c.span;
                if ci == row.len() - 1 && used + span < cols {
                    span = cols - used; // stretch the last cell over missing columns
                }
                used += span;
                let fill = if header {
                    Some(self.cfg.accent.clone())
                } else {
                    c.bg.clone()
                };
                let mut tcpr = format!(r#"<w:tcW w:w="{}" w:type="dxa"/>"#, cw * span as i64);
                if span > 1 {
                    tcpr += &format!(r#"<w:gridSpan w:val="{span}"/>"#);
                }
                if let Some(f) = fill.or_else(|| c.bg.clone()) {
                    tcpr += &format!(r#"<w:shd w:val="clear" w:color="auto" w:fill="{f}"/>"#);
                }
                tcpr += r#"<w:vAlign w:val="center"/>"#;
                let base = if header {
                    Base {
                        b: true,
                        color: Some("FFFFFF".into()),
                        ..Default::default()
                    }
                } else {
                    Base::default()
                };
                let runs = self.runs(&c.text, &base);
                let right = !header && looks_numeric(&c.text);
                s += &format!(
                    r#"<w:tc><w:tcPr>{tcpr}</w:tcPr><w:p><w:pPr><w:spacing w:before="0" w:after="0"/>{}</w:pPr>{runs}</w:p></w:tc>"#,
                    if right {
                        r#"<w:jc w:val="right"/>"#
                    } else {
                        ""
                    }
                );
            }
            s += "</w:tr>";
        }
        s += "</w:tbl>";
        // Word needs a paragraph between consecutive tables and after a final table.
        s + &self.para("", "", 0, 60)
    }

    fn list_item(
        &mut self,
        text: &str,
        level: usize,
        numbered: bool,
        num_id: u32,
        counter: usize,
        align: &str,
    ) -> String {
        let runs = self.runs(text, &Base::default());
        if self.numbering {
            let id = if numbered { num_id } else { 1 };
            format!(
                r#"<w:p><w:pPr><w:pStyle w:val="ListParagraph"/><w:numPr><w:ilvl w:val="{}"/><w:numId w:val="{id}"/></w:numPr>{}{}</w:pPr>{runs}</w:p>"#,
                level.min(8),
                self.spacing(0, 60),
                Self::jc(align)
            )
        } else {
            let marker = if numbered {
                format!("{counter}.")
            } else {
                ["•", "◦", "▪"][level % 3].to_string()
            };
            let ind = 360 * (level as i64 + 1);
            format!(
                r#"<w:p><w:pPr>{}<w:ind w:left="{}" w:hanging="360"/>{}</w:pPr><w:r><w:t xml:space="preserve">{}</w:t></w:r><w:r><w:tab/></w:r>{runs}</w:p>"#,
                self.spacing(0, 60),
                ind + 360,
                Self::jc(align),
                xml_escape(&marker)
            )
        }
    }

    fn body(&mut self, md: &str) -> String {
        let lines: Vec<&str> = md.lines().collect();
        let mut out = String::new();
        let mut align = String::new();
        let mut i = 0;
        // Numbered-list state: (num id, counter per level).
        let mut list_num: Option<u32> = None;
        let mut counters = [0usize; 9];
        while i < lines.len() {
            let raw = lines[i];
            let t = raw.trim();
            let indent = raw.len() - raw.trim_start().len();
            let is_list = list_marker(t).is_some();
            if !is_list && !t.is_empty() {
                list_num = None;
                counters = [0; 9];
            }
            if t.is_empty() {
                i += 1;
                continue;
            }
            if t.starts_with("```") {
                let mut code = Vec::new();
                i += 1;
                while i < lines.len() && !lines[i].trim_start().starts_with("```") {
                    code.push(lines[i]);
                    i += 1;
                }
                i += 1;
                for (k, l) in code.iter().enumerate() {
                    let rpr = self.rpr(
                        &Style {
                            code: true,
                            ..Default::default()
                        },
                        &Base::default(),
                    );
                    let runs = Self::text_runs(&l.replace('\t', "    "), &rpr);
                    let after = if k + 1 == code.len() { 160 } else { 0 };
                    out += &format!(
                        r#"<w:p><w:pPr><w:shd w:val="clear" w:color="auto" w:fill="F2F2F2"/><w:spacing w:before="0" w:after="{after}" w:line="240" w:lineRule="auto"/></w:pPr>{runs}</w:p>"#
                    );
                }
                continue;
            }
            if t == "<<<" {
                out += r#"<w:p><w:r><w:br w:type="page"/></w:r></w:p>"#;
                i += 1;
                continue;
            }
            if t.eq_ignore_ascii_case("[toc]") {
                self.toc = true;
                out += &format!(
                    r#"<w:p><w:pPr><w:spacing w:after="120"/></w:pPr><w:r><w:rPr><w:b/><w:color w:val="{}"/><w:sz w:val="28"/></w:rPr><w:t>Contents</w:t></w:r></w:p><w:p><w:r><w:fldChar w:fldCharType="begin" w:dirty="true"/></w:r><w:r><w:instrText xml:space="preserve"> TOC \o "1-3" \h \z \u </w:instrText></w:r><w:r><w:fldChar w:fldCharType="separate"/></w:r><w:r><w:rPr><w:i/><w:color w:val="808080"/></w:rPr><w:t>Right-click and choose Update Field to build the table of contents.</w:t></w:r><w:r><w:fldChar w:fldCharType="end"/></w:r></w:p>"#,
                    self.cfg.accent
                );
                i += 1;
                continue;
            }
            if let Some(d) = t.strip_prefix(":::") {
                let d = d.trim().to_lowercase();
                align = match d.as_str() {
                    "center" | "centre" => "center".into(),
                    "right" => "right".into(),
                    "justify" | "both" => "both".into(),
                    _ => String::new(),
                };
                i += 1;
                continue;
            }
            if t.len() >= 3
                && (t.chars().all(|c| c == '-')
                    || t.chars().all(|c| c == '*')
                    || t.chars().all(|c| c == '_'))
            {
                out += &format!(
                    r#"<w:p><w:pPr><w:pBdr><w:bottom w:val="single" w:sz="6" w:space="1" w:color="{}"/></w:pBdr><w:spacing w:before="120" w:after="120"/></w:pPr></w:p>"#,
                    self.cfg.accent
                );
                i += 1;
                continue;
            }
            if let Some(level) = heading_level(t) {
                let text = t[level..].trim().trim_end_matches('#').trim();
                let sizes: [f64; 6] = [16.0, 13.0, 12.0, 11.0, 11.0, 11.0];
                let base = Base {
                    b: true,
                    color: Some(self.cfg.accent.clone()),
                    size: Some(sizes[level - 1].max(self.cfg.size)),
                    i: level >= 4,
                    ..Default::default()
                };
                let runs = self.runs(text, &base);
                let (before, after) = if level == 1 { (360, 120) } else { (240, 80) };
                out += &format!(
                    r#"<w:p><w:pPr><w:pStyle w:val="Heading{level}"/><w:keepNext/>{}{}<w:outlineLvl w:val="{}"/></w:pPr>{runs}</w:p>"#,
                    self.spacing(before, after),
                    Self::jc(&align),
                    level - 1
                );
                i += 1;
                continue;
            }
            if let Some(q) = t.strip_prefix('>') {
                let mut text = q.trim().to_string();
                i += 1;
                while i < lines.len() && lines[i].trim().starts_with('>') {
                    text += " ";
                    text += lines[i].trim()[1..].trim();
                    i += 1;
                }
                let runs = self.runs(
                    &text,
                    &Base {
                        i: true,
                        color: Some("595959".into()),
                        ..Default::default()
                    },
                );
                out += &format!(
                    r#"<w:p><w:pPr><w:pStyle w:val="Quote"/><w:pBdr><w:left w:val="single" w:sz="18" w:space="8" w:color="{}"/></w:pBdr>{}<w:ind w:left="567" w:right="567"/></w:pPr>{runs}</w:p>"#,
                    self.cfg.accent,
                    self.spacing(120, 120)
                );
                continue;
            }
            if t.starts_with('|') {
                let mut rows = Vec::new();
                while i < lines.len() && lines[i].trim().starts_with('|') {
                    let l = lines[i].trim();
                    if !l.chars().all(|c| matches!(c, '|' | '-' | ':' | ' ')) {
                        rows.push(split_cells(l));
                    }
                    i += 1;
                }
                if !rows.is_empty() {
                    out += &self.table(&rows, &align);
                }
                continue;
            }
            if let Some(img) = parse_image(t) {
                out += &self.image(&img.0, &img.1, &img.2, &align);
                i += 1;
                continue;
            }
            if let Some((numbered, text)) = list_marker(t) {
                let level = (indent / 2).min(8);
                if numbered {
                    if list_num.is_none() {
                        let id = 2 + self.nums.len() as u32;
                        self.nums.push(id);
                        list_num = Some(id);
                    }
                    counters[level] += 1;
                    for c in counters.iter_mut().skip(level + 1) {
                        *c = 0;
                    }
                } else {
                    // A bullet list resets the next numbered list.
                    if level == 0 {
                        list_num = None;
                        counters = [0; 9];
                    }
                }
                out += &self.list_item(
                    text,
                    level,
                    numbered,
                    list_num.unwrap_or(1),
                    counters[level],
                    &align,
                );
                i += 1;
                continue;
            }
            let runs = self.runs(t, &Base::default());
            out += &self.para(&Self::jc(&align), &runs, 0, 160);
            i += 1;
        }
        out
    }
}

fn looks_numeric(s: &str) -> bool {
    let t = s
        .trim()
        .trim_start_matches(['$', '€', '£', '-', '+', '('])
        .trim_end_matches(['%', ')']);
    !t.is_empty()
        && t.chars()
            .all(|c| c.is_ascii_digit() || c == ',' || c == '.')
        && t.chars().any(|c| c.is_ascii_digit())
}

fn heading_level(t: &str) -> Option<usize> {
    let n = t.chars().take_while(|c| *c == '#').count();
    (1..=6)
        .contains(&n)
        .then_some(n)
        .filter(|&n| t[n..].starts_with(' '))
}

fn list_marker(t: &str) -> Option<(bool, &str)> {
    for m in ["- ", "* ", "+ ", "• "] {
        if let Some(r) = t.strip_prefix(m) {
            return Some((false, r.trim()));
        }
    }
    let digits = t.chars().take_while(|c| c.is_ascii_digit()).count();
    if (1..=3).contains(&digits) {
        let r = &t[digits..];
        if let Some(r) = r.strip_prefix(". ").or_else(|| r.strip_prefix(") ")) {
            return Some((true, r.trim()));
        }
    }
    None
}

fn split_cells(l: &str) -> Vec<String> {
    let t = l.trim().trim_start_matches('|');
    let t = t.strip_suffix('|').unwrap_or(t);
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut esc = false;
    for c in t.chars() {
        if esc {
            if c != '|' {
                cur.push('\\');
            }
            cur.push(c);
            esc = false;
        } else if c == '\\' {
            esc = true;
        } else if c == '|' {
            out.push(cur.trim().to_string());
            cur.clear();
        } else {
            cur.push(c);
        }
    }
    out.push(cur.trim().to_string());
    out
}

/// ![alt](src){attrs}
fn parse_image(t: &str) -> Option<(String, String, String)> {
    let r = t.strip_prefix("![")?;
    let close = r.find("](")?;
    let alt = r[..close].to_string();
    let rest = &r[close + 2..];
    let end = rest.find(')')?;
    let src = rest[..end].trim().to_string();
    let after = rest[end + 1..].trim();
    let attrs = after
        .strip_prefix('{')
        .and_then(|a| a.strip_suffix('}'))
        .unwrap_or("")
        .to_string();
    Some((alt, src, attrs))
}

// ── package parts ───────────────────────────────────────────────────────────

const XML_HEAD: &str = r#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?>"#;
const W_NS: &str = r#"xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships""#;

fn styles_xml(c: &DocCfg) -> String {
    let f = xml_escape(&c.font);
    let sz = (c.size * 2.0).round() as i64;
    let line = (c.line * 240.0).round() as i64;
    let heading = |n: usize, pts: f64, italic: bool| {
        let hp = (pts.max(c.size) * 2.0).round() as i64;
        format!(
            r#"<w:style w:type="paragraph" w:styleId="Heading{n}"><w:name w:val="heading {n}"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:uiPriority w:val="9"/><w:qFormat/><w:pPr><w:keepNext/><w:keepLines/><w:spacing w:before="{}" w:after="80"/><w:outlineLvl w:val="{}"/></w:pPr><w:rPr><w:b/><w:bCs/>{}<w:color w:val="{}"/><w:sz w:val="{hp}"/><w:szCs w:val="{hp}"/></w:rPr></w:style>"#,
            if n == 1 { 360 } else { 240 },
            n - 1,
            if italic { "<w:i/><w:iCs/>" } else { "" },
            c.accent
        )
    };
    format!(
        r#"{XML_HEAD}<w:styles {W_NS}><w:docDefaults><w:rPrDefault><w:rPr><w:rFonts w:ascii="{f}" w:eastAsia="{f}" w:hAnsi="{f}" w:cs="{f}"/><w:sz w:val="{sz}"/><w:szCs w:val="{sz}"/><w:lang w:val="en-US"/></w:rPr></w:rPrDefault><w:pPrDefault><w:pPr><w:spacing w:after="160" w:line="{line}" w:lineRule="auto"/></w:pPr></w:pPrDefault></w:docDefaults><w:style w:type="paragraph" w:default="1" w:styleId="Normal"><w:name w:val="Normal"/><w:qFormat/></w:style>{}{}{}{}<w:style w:type="paragraph" w:styleId="Title"><w:name w:val="Title"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:qFormat/><w:rPr><w:color w:val="{}"/><w:sz w:val="56"/></w:rPr></w:style><w:style w:type="paragraph" w:styleId="Quote"><w:name w:val="Quote"/><w:basedOn w:val="Normal"/><w:qFormat/><w:rPr><w:i/><w:color w:val="595959"/></w:rPr></w:style><w:style w:type="paragraph" w:styleId="ListParagraph"><w:name w:val="List Paragraph"/><w:basedOn w:val="Normal"/><w:qFormat/><w:pPr><w:ind w:left="720"/><w:contextualSpacing/></w:pPr></w:style><w:style w:type="table" w:default="1" w:styleId="TableNormal"><w:name w:val="Normal Table"/><w:tblPr><w:tblInd w:w="0" w:type="dxa"/><w:tblCellMar><w:top w:w="0" w:type="dxa"/><w:left w:w="108" w:type="dxa"/><w:bottom w:w="0" w:type="dxa"/><w:right w:w="108" w:type="dxa"/></w:tblCellMar></w:tblPr></w:style></w:styles>"#,
        heading(1, 16.0, false),
        heading(2, 13.0, false),
        heading(3, 12.0, false),
        heading(4, 11.0, true),
        c.accent
    )
}

fn numbering_xml(nums: &[u32]) -> String {
    let lvl = |i: usize, fmt: &str, text: &str, font: Option<&str>| {
        format!(
            r#"<w:lvl w:ilvl="{i}"><w:start w:val="1"/><w:numFmt w:val="{fmt}"/><w:lvlText w:val="{text}"/><w:lvlJc w:val="left"/><w:pPr><w:ind w:left="{}" w:hanging="360"/></w:pPr>{}</w:lvl>"#,
            720 * (i + 1),
            font.map(|f| format!(
                r#"<w:rPr><w:rFonts w:ascii="{f}" w:hAnsi="{f}" w:hint="default"/></w:rPr>"#
            ))
            .unwrap_or_default()
        )
    };
    let bullets: String = (0..9)
        .map(|i| lvl(i, "bullet", ["•", "◦", "▪"][i % 3], None))
        .collect();
    let decimal: String = (0..9)
        .map(|i| {
            lvl(
                i,
                ["decimal", "lowerLetter", "lowerRoman"][i % 3],
                &format!("%{}.", i + 1),
                None,
            )
        })
        .collect();
    let mut s = format!(
        r#"{XML_HEAD}<w:numbering {W_NS}><w:abstractNum w:abstractNumId="0"><w:multiLevelType w:val="hybridMultilevel"/>{bullets}</w:abstractNum><w:abstractNum w:abstractNumId="1"><w:multiLevelType w:val="hybridMultilevel"/>{decimal}</w:abstractNum><w:num w:numId="1"><w:abstractNumId w:val="0"/></w:num>"#
    );
    for id in nums {
        s += &format!(
            r#"<w:num w:numId="{id}"><w:abstractNumId w:val="1"/><w:lvlOverride w:ilvl="0"><w:startOverride w:val="1"/></w:lvlOverride></w:num>"#
        );
    }
    s + "</w:numbering>"
}

fn hf_xml(tag: &str, text: Option<&str>, page: Option<&str>) -> String {
    let mut body = String::new();
    let rpr = r#"<w:rPr><w:color w:val="808080"/><w:sz w:val="18"/><w:szCs w:val="18"/></w:rPr>"#;
    if let Some(t) = text {
        let jc = if page == Some("center") {
            "left"
        } else {
            "center"
        };
        body += &format!(
            r#"<w:p><w:pPr><w:spacing w:after="0"/><w:jc w:val="{jc}"/></w:pPr><w:r>{rpr}<w:t xml:space="preserve">{}</w:t></w:r></w:p>"#,
            xml_escape(t)
        );
    }
    if let Some(al) = page {
        body += &format!(
            r#"<w:p><w:pPr><w:spacing w:after="0"/><w:jc w:val="{al}"/></w:pPr><w:r>{rpr}<w:t xml:space="preserve">Page </w:t></w:r><w:r>{rpr}<w:fldChar w:fldCharType="begin"/></w:r><w:r>{rpr}<w:instrText xml:space="preserve"> PAGE </w:instrText></w:r><w:r>{rpr}<w:fldChar w:fldCharType="separate"/></w:r><w:r>{rpr}<w:t>1</w:t></w:r><w:r>{rpr}<w:fldChar w:fldCharType="end"/></w:r><w:r>{rpr}<w:t xml:space="preserve"> of </w:t></w:r><w:r>{rpr}<w:fldChar w:fldCharType="begin"/></w:r><w:r>{rpr}<w:instrText xml:space="preserve"> NUMPAGES </w:instrText></w:r><w:r>{rpr}<w:fldChar w:fldCharType="separate"/></w:r><w:r>{rpr}<w:t>1</w:t></w:r><w:r>{rpr}<w:fldChar w:fldCharType="end"/></w:r></w:p>"#
        );
    }
    if body.is_empty() {
        body = "<w:p/>".into();
    }
    format!(r#"{XML_HEAD}<w:{tag} {W_NS}>{body}</w:{tag}>"#)
}

fn core_xml(title: Option<&str>, author: Option<&str>, subject: Option<&str>) -> String {
    let now = chrono::Utc::now().format("%Y-%m-%dT%H:%M:%SZ");
    let el = |tag: &str, v: Option<&str>| {
        v.map(|v| format!("<{tag}>{}</{tag}>", xml_escape(v)))
            .unwrap_or_default()
    };
    format!(
        r#"{XML_HEAD}<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:dcterms="http://purl.org/dc/terms/" xmlns:dcmitype="http://purl.org/dc/dcmitype/" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">{}{}{}<cp:lastModifiedBy>rustAI</cp:lastModifiedBy><dcterms:created xsi:type="dcterms:W3CDTF">{now}</dcterms:created><dcterms:modified xsi:type="dcterms:W3CDTF">{now}</dcterms:modified></cp:coreProperties>"#,
        el("dc:title", title),
        el("dc:subject", subject),
        el("dc:creator", author.or(Some("rustAI")))
    )
}

fn rels_xml(rels: &[Rel]) -> String {
    let mut s = format!(
        r#"{XML_HEAD}<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">"#
    );
    for r in rels {
        s += &rel_entry(r);
    }
    s + "</Relationships>"
}

fn rel_entry(r: &Rel) -> String {
    format!(
        r#"<Relationship Id="{}" Type="{REL}/{}" Target="{}"{}/>"#,
        r.id,
        r.kind,
        xml_escape(&r.target),
        if r.external {
            r#" TargetMode="External""#
        } else {
            ""
        }
    )
}

fn doc_create(ctx: &Ctx, a: &Args) -> Result<String> {
    let out = ctx.writable(&a.str("outputPath")?)?;
    let out = if out.extension().is_none() {
        out.with_extension("docx")
    } else {
        out
    };
    if !out
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("docx"))
    {
        bail!("doc_create writes .docx files");
    }
    let content = a.str("content")?;
    let (fm, md) = frontmatter(&content);
    let cfg = DocCfg::parse(&fm)?;
    let mut g = Gen {
        ctx,
        cfg: &cfg,
        numbering: true,
        rels: Vec::new(),
        media: Vec::new(),
        prefix: "rId".into(),
        nums: Vec::new(),
        img_n: 0,
        toc: false,
        warnings: Vec::new(),
    };
    // Fixed relationships first so their ids are stable.
    g.rel("styles", "styles.xml".into(), false);
    g.rel("numbering", "numbering.xml".into(), false);
    g.rel("settings", "settings.xml".into(), false);
    let (top, al) = cfg
        .page_numbers
        .clone()
        .map(|(t, a)| (Some(t), a))
        .unwrap_or((None, String::new()));
    let want_header = cfg.header.is_some() || top == Some(true);
    let want_footer = cfg.footer.is_some() || top == Some(false);
    let hdr_id = want_header.then(|| g.rel("header", "header1.xml".into(), false));
    let ftr_id = want_footer.then(|| g.rel("footer", "footer1.xml".into(), false));
    let mut body = String::new();
    body += &g.body(md);
    let mut sect = String::from("<w:sectPr>");
    if let Some(id) = &hdr_id {
        sect += &format!(r#"<w:headerReference w:type="default" r:id="{id}"/>"#);
    }
    if let Some(id) = &ftr_id {
        sect += &format!(r#"<w:footerReference w:type="default" r:id="{id}"/>"#);
    }
    let [mt, mr, mb, ml] = cfg.margins;
    sect += &format!(
        r#"<w:pgSz w:w="{}" w:h="{}"/><w:pgMar w:top="{mt}" w:right="{mr}" w:bottom="{mb}" w:left="{ml}" w:header="708" w:footer="708" w:gutter="0"/><w:cols w:space="708"/></w:sectPr>"#,
        cfg.page.0, cfg.page.1
    );
    let document =
        format!(r#"{XML_HEAD}<w:document {W_NS}><w:body>{body}{sect}</w:body></w:document>"#);
    let settings = format!(
        r#"{XML_HEAD}<w:settings {W_NS}>{}<w:defaultTabStop w:val="720"/><w:characterSpacingControl w:val="doNotCompress"/><w:compat><w:compatSetting w:name="compatibilityMode" w:uri="http://schemas.microsoft.com/office/word" w:val="15"/></w:compat></w:settings>"#,
        if g.toc {
            r#"<w:updateFields w:val="true"/>"#
        } else {
            ""
        }
    );
    let mut parts: Vec<(String, Vec<u8>)> = Vec::new();
    let mut ct = format!(
        r#"{XML_HEAD}<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Default Extension="png" ContentType="image/png"/><Default Extension="jpeg" ContentType="image/jpeg"/><Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/><Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/><Override PartName="/word/numbering.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.numbering+xml"/><Override PartName="/word/settings.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.settings+xml"/><Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/><Override PartName="/docProps/app.xml" ContentType="application/vnd.openxmlformats-officedocument.extended-properties+xml"/>"#
    );
    if want_header {
        ct += r#"<Override PartName="/word/header1.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.header+xml"/>"#;
        parts.push((
            "word/header1.xml".into(),
            hf_xml(
                "hdr",
                cfg.header.as_deref(),
                if top == Some(true) {
                    Some(al.as_str())
                } else {
                    None
                },
            )
            .into_bytes(),
        ));
    }
    if want_footer {
        ct += r#"<Override PartName="/word/footer1.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.footer+xml"/>"#;
        parts.push((
            "word/footer1.xml".into(),
            hf_xml(
                "ftr",
                cfg.footer.as_deref(),
                if top == Some(false) {
                    Some(al.as_str())
                } else {
                    None
                },
            )
            .into_bytes(),
        ));
    }
    ct += "</Types>";
    parts.push(("[Content_Types].xml".into(), ct.into_bytes()));
    parts.push((
        "_rels/.rels".into(),
        format!(
            r#"{XML_HEAD}<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="{REL}/officeDocument" Target="word/document.xml"/><Relationship Id="rId2" Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties" Target="docProps/core.xml"/><Relationship Id="rId3" Type="{REL}/extended-properties" Target="docProps/app.xml"/></Relationships>"#
        )
        .into_bytes(),
    ));
    parts.push(("word/document.xml".into(), document.into_bytes()));
    parts.push(("word/styles.xml".into(), styles_xml(&cfg).into_bytes()));
    parts.push((
        "word/numbering.xml".into(),
        numbering_xml(&g.nums).into_bytes(),
    ));
    parts.push(("word/settings.xml".into(), settings.into_bytes()));
    parts.push((
        "word/_rels/document.xml.rels".into(),
        rels_xml(&g.rels).into_bytes(),
    ));
    parts.push((
        "docProps/core.xml".into(),
        core_xml(
            cfg.title.as_deref(),
            cfg.author.as_deref(),
            cfg.subject.as_deref(),
        )
        .into_bytes(),
    ));
    parts.push((
        "docProps/app.xml".into(),
        format!(r#"{XML_HEAD}<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties"><Application>rustAI</Application></Properties>"#).into_bytes(),
    ));
    parts.append(&mut g.media);
    let bytes = zip_parts(&parts)?;
    save_atomic(&out, &bytes)?;
    let mut s = format!(
        "Document created.\nPath: {}\nSize: {}\nFormat: DOCX",
        out.display(),
        size(bytes.len() as u64)
    );
    if g.toc {
        s += "\nNote: Word will offer to update fields on open, which fills in the table of contents.";
    }
    if !g.warnings.is_empty() {
        s += &format!(
            "\nWarnings:\n{}",
            g.warnings
                .iter()
                .map(|w| format!("  - {w}"))
                .collect::<Vec<_>>()
                .join("\n")
        );
    }
    Ok(s)
}

// ── edit ────────────────────────────────────────────────────────────────────

fn xml_unescape(s: &str) -> String {
    super::encoding::html_unescape(s)
}

/// Replace text in every paragraph of a WordprocessingML part, also when the match spans runs.
/// The replacement takes the formatting of the run where the match starts.
fn replace_in_xml(xml: &str, find: &str, repl: &str) -> (String, usize) {
    let para_re = regex::Regex::new(r"(?s)<w:p[ >].*?</w:p>").unwrap();
    let t_re = regex::Regex::new(r"(?s)<w:t(?:\s[^>]*)?>(.*?)</w:t>|<w:t\s*/>").unwrap();
    let mut count = 0;
    let out = para_re.replace_all(xml, |pm: &regex::Captures| {
        let p = pm.get(0).unwrap().as_str();
        let spans: Vec<(usize, usize, String)> = t_re
            .captures_iter(p)
            .map(|c| {
                let m = c.get(0).unwrap();
                (
                    m.start(),
                    m.end(),
                    c.get(1)
                        .map(|x| xml_unescape(x.as_str()))
                        .unwrap_or_default(),
                )
            })
            .collect();
        let full: String = spans.iter().map(|s| s.2.as_str()).collect();
        if !full.contains(find) {
            return p.to_string();
        }
        let mut segs: Vec<String> = spans.iter().map(|s| s.2.clone()).collect();
        // Segment boundaries in the concatenated text.
        let starts: Vec<usize> = segs
            .iter()
            .scan(0, |acc, s| {
                let st = *acc;
                *acc += s.len();
                Some(st)
            })
            .collect();
        let locate = |pos: usize, end: bool| -> (usize, usize) {
            for (k, &st) in starts.iter().enumerate().rev() {
                if (if end { pos > st } else { pos >= st }) || k == 0 {
                    return (k, pos - st);
                }
            }
            (0, 0)
        };
        let matches: Vec<usize> = full.match_indices(find).map(|(i, _)| i).collect();
        for &mi in matches.iter().rev() {
            let (sk, so) = locate(mi, false);
            let (ek, eo) = locate(mi + find.len(), true);
            if sk == ek {
                segs[sk].replace_range(so..eo, repl);
            } else {
                segs[sk].replace_range(so.., repl);
                segs[ek].replace_range(..eo, "");
                for s in segs.iter_mut().take(ek).skip(sk + 1) {
                    s.clear();
                }
            }
            count += 1;
        }
        let mut res = String::new();
        let mut last = 0;
        for (k, (st, en, _)) in spans.iter().enumerate() {
            res += &p[last..*st];
            res += &format!(
                r#"<w:t xml:space="preserve">{}</w:t>"#,
                xml_escape(&segs[k])
            );
            last = *en;
        }
        res += &p[last..];
        res
    });
    (out.into_owned(), count)
}

fn set_core_prop(xml: &str, prop: &str, value: &str) -> Result<String> {
    let tag = match prop.to_lowercase().as_str() {
        "title" => "dc:title",
        "subject" => "dc:subject",
        "author" | "creator" => "dc:creator",
        "description" | "comments" => "dc:description",
        "keywords" | "tags" => "cp:keywords",
        "category" => "cp:category",
        p => bail!(
            "unknown property '{p}' (title, subject, author, description, keywords, category)"
        ),
    };
    let re = regex::Regex::new(&format!(r"(?s)<{tag}(\s[^>]*)?>.*?</{tag}>|<{tag}\s*/>")).unwrap();
    let el = format!("<{tag}>{}</{tag}>", xml_escape(value));
    if re.is_match(xml) {
        return Ok(re.replace(xml, regex::NoExpand(&el)).into_owned());
    }
    let close = "</cp:coreProperties>";
    let at = xml
        .rfind(close)
        .ok_or_else(|| anyhow!("docProps/core.xml is malformed"))?;
    Ok(format!("{}{el}{}", &xml[..at], &xml[at..]))
}

fn doc_edit(ctx: &Ctx, a: &Args) -> Result<String> {
    let (src, out) = edit_paths(ctx, a)?;
    if !src
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("docx"))
    {
        bail!("only .docx files can be edited");
    }
    let ops = parse_ops(&a.str("operations")?)?;
    let bytes = std::fs::read(&src).with_context(|| format!("cannot read {}", src.display()))?;
    let mut parts = unzip(&bytes)?;
    let doc_i = parts
        .iter()
        .position(|(n, _)| n == "word/document.xml")
        .ok_or_else(|| anyhow!("not a Word document"))?;
    let mut done = Vec::new();
    let mut warnings = Vec::new();
    let fm: Vec<(String, String)> = Vec::new();
    let cfg = DocCfg::parse(&fm)?;
    for (k, op) in ops.iter().enumerate() {
        let s = |key: &str| op.get(key).and_then(|v| v.as_str()).map(str::to_string);
        let ty = s("type").unwrap_or_default();
        let r: Result<String> = (|| match ty.as_str() {
            "replace_text" => {
                let find = s("find")
                    .filter(|f| !f.is_empty())
                    .ok_or_else(|| anyhow!("replace_text needs 'find'"))?;
                let repl = op
                    .get("replace")
                    .map(|v| {
                        v.as_str()
                            .map(str::to_string)
                            .unwrap_or_else(|| v.to_string())
                    })
                    .unwrap_or_default();
                let mut total = 0;
                for (name, b) in parts.iter_mut() {
                    if name == "word/document.xml"
                        || (name.starts_with("word/header") || name.starts_with("word/footer"))
                            && name.ends_with(".xml")
                        || name == "word/footnotes.xml"
                    {
                        let x = String::from_utf8_lossy(b).into_owned();
                        let (nx, n) = replace_in_xml(&x, &find, &repl);
                        if n > 0 {
                            *b = nx.into_bytes();
                            total += n;
                        }
                    }
                }
                if total == 0 {
                    bail!("'{find}' not found");
                }
                Ok(format!("replaced {total} occurrence(s) of '{find}'"))
            }
            "append_markdown" => {
                let md = s("content")
                    .or_else(|| s("markdown"))
                    .ok_or_else(|| anyhow!("append_markdown needs 'content'"))?;
                let mut g = Gen {
                    ctx,
                    cfg: &cfg,
                    numbering: false,
                    rels: Vec::new(),
                    media: Vec::new(),
                    prefix: format!("rIdRai{}x", k + 1),
                    nums: Vec::new(),
                    img_n: 0,
                    toc: false,
                    warnings: Vec::new(),
                };
                let xml_body = g.body(&md);
                warnings.append(&mut g.warnings);
                let doc = String::from_utf8_lossy(&parts[doc_i].1).into_owned();
                let end_body = doc
                    .rfind("</w:body>")
                    .ok_or_else(|| anyhow!("document body not found"))?;
                let at = doc[..end_body]
                    .rfind("<w:sectPr")
                    .filter(|&p| !doc[p..end_body].contains("</w:p>"))
                    .unwrap_or(end_body);
                parts[doc_i].1 = format!("{}{xml_body}{}", &doc[..at], &doc[at..]).into_bytes();
                if !g.rels.is_empty() {
                    let ri = parts
                        .iter()
                        .position(|(n, _)| n == "word/_rels/document.xml.rels");
                    let entries: String = g.rels.iter().map(rel_entry).collect();
                    match ri {
                        Some(ri) => {
                            let x = String::from_utf8_lossy(&parts[ri].1).into_owned();
                            let at = x
                                .rfind("</Relationships>")
                                .ok_or_else(|| anyhow!("malformed relationships"))?;
                            parts[ri].1 = format!("{}{entries}{}", &x[..at], &x[at..]).into_bytes();
                        }
                        None => parts.push((
                            "word/_rels/document.xml.rels".into(),
                            rels_xml(&g.rels).into_bytes(),
                        )),
                    }
                    let ci = parts
                        .iter()
                        .position(|(n, _)| n == "[Content_Types].xml")
                        .ok_or_else(|| anyhow!("[Content_Types].xml missing"))?;
                    let mut x = String::from_utf8_lossy(&parts[ci].1).into_owned();
                    for (ext, mime) in [("png", "image/png"), ("jpeg", "image/jpeg")] {
                        if g.media.iter().any(|(n, _)| n.ends_with(ext))
                            && !x.to_lowercase().contains(&format!("extension=\"{ext}\""))
                        {
                            let at = x
                                .find("<Default")
                                .or_else(|| x.find("</Types>"))
                                .unwrap_or(x.len());
                            x.insert_str(
                                at,
                                &format!(r#"<Default Extension="{ext}" ContentType="{mime}"/>"#),
                            );
                        }
                    }
                    parts[ci].1 = x.into_bytes();
                    parts.append(&mut g.media);
                }
                Ok(format!(
                    "appended {} line(s) of markdown",
                    md.lines().count()
                ))
            }
            "set_property" => {
                let prop = s("property").ok_or_else(|| anyhow!("set_property needs 'property'"))?;
                let value = s("value").unwrap_or_default();
                let ci = parts
                    .iter()
                    .position(|(n, _)| n == "docProps/core.xml")
                    .ok_or_else(|| anyhow!("this document has no properties part"))?;
                let x = String::from_utf8_lossy(&parts[ci].1).into_owned();
                parts[ci].1 = set_core_prop(&x, &prop, &value)?.into_bytes();
                Ok(format!("set {prop}"))
            }
            "" => bail!("operation is missing 'type'"),
            t => bail!("unknown operation '{t}' (replace_text, append_markdown, set_property)"),
        })();
        match r {
            Ok(m) => done.push(m),
            Err(e) => warnings.push(format!("op {}: {e}", k + 1)),
        }
    }
    if done.is_empty() {
        bail!("no operation succeeded:\n{}", warnings.join("\n"));
    }
    let bytes = zip_parts(&parts)?;
    save_atomic(&out, &bytes)?;
    let mut s = format!(
        "Document saved: {}\nApplied {} of {} operation(s):\n{}",
        out.display(),
        done.len(),
        ops.len(),
        done.iter()
            .map(|d| format!("  ✓ {d}"))
            .collect::<Vec<_>>()
            .join("\n")
    );
    if !warnings.is_empty() {
        s += &format!(
            "\nProblems:\n{}",
            warnings
                .iter()
                .map(|w| format!("  ✗ {w}"))
                .collect::<Vec<_>>()
                .join("\n")
        );
    }
    Ok(s)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn inline_parsing() {
        let mut r = Vec::new();
        inline(
            "plain **bold *both*** __u__ [red]{color:red size:14} [site](https://x.org) `c`",
            &Style::default(),
            &mut r,
        );
        let d: Vec<String> = r
            .iter()
            .map(|x| {
                format!(
                    "{}|{}{}{}{}",
                    x.text,
                    x.st.b as u8,
                    x.st.i as u8,
                    x.st.u as u8,
                    x.st.link.is_some() as u8
                )
            })
            .collect();
        assert!(
            d.contains(&"bold |1000".to_string())
                && d.contains(&"both|1100".to_string())
                && d.contains(&"u|0010".to_string()),
            "{d:?}"
        );
        assert!(r.iter().any(|x| x.text == "red"
            && x.st.color.as_deref() == Some("FF0000")
            && x.st.size == Some(14.0)));
        assert!(
            r.iter()
                .any(|x| x.text == "site" && x.st.link.as_deref() == Some("https://x.org"))
        );
        assert_eq!(twips("0.5in"), Some(720));
        assert_eq!(
            rtf_to_text(
                br"{\rtf1\ansi{\fonttbl{\f0 Arial;}}\f0 Hello \b world\b0\par caf\'e9 \u8364?}"
            ),
            "Hello world\ncafé €"
        );
    }

    #[test]
    fn replace_across_runs() {
        let x = r#"<w:p><w:r><w:rPr><w:b/></w:rPr><w:t>Hel</w:t></w:r><w:r><w:t>lo Wor</w:t></w:r><w:r><w:t xml:space="preserve">ld &amp; more</w:t></w:r></w:p>"#;
        let (o, n) = replace_in_xml(x, "Hello World", "Bye & co");
        assert_eq!(n, 1);
        assert!(
            o.contains("<w:b/></w:rPr><w:t xml:space=\"preserve\">Bye &amp; co</w:t>")
                && o.contains("> &amp; more</w:t>"),
            "{o}"
        );
    }

    #[test]
    fn create_read_edit() {
        let ctx = Ctx::test();
        let name = format!("t-{}.docx", uuid::Uuid::new_v4().simple());
        let content = "---\ntitle: Test Report\nauthor: QA\npageSize: A4\nmargins: 0.75in\nheader: Confidential\n---\n# Quarterly Report\n\nIntro with **bold** and *italic* text.\n\n## Results\n- First point\n  - nested point\n- Second point\n\n1. Step one\n2. Step two\n\n| Region | Sales |\n|---|---|\n| North | 1,200 |\n| {bg:#FFF3E0}South^^2 |\n\n> A wise quote\n\n<<<\n::: center\nCentered line\n:::\n```\nlet x = 1;\n```\n---\n[TOC]";
        let r = doc_create(
            &ctx,
            &Args::of(json!({"outputPath": name, "content": content})),
        )
        .unwrap();
        assert!(r.contains("Document created"), "{r}");
        let path = ctx.writable(&name).unwrap();
        // Every XML part must be well-formed.
        for (n, b) in unzip(&std::fs::read(&path).unwrap()).unwrap() {
            if n.ends_with(".xml") || n.ends_with(".rels") {
                Document::parse(&String::from_utf8(b).unwrap())
                    .unwrap_or_else(|e| panic!("{n}: {e}"));
            }
        }
        let p = path.to_string_lossy().to_string();
        let t = doc_to_text(&ctx, &Args::of(json!({"source": p}))).unwrap();
        for want in [
            "| South |  |",
            "# Quarterly Report",
            "## Results",
            "**bold**",
            "*italic*",
            "- First point",
            "  - nested point",
            "1. Step one",
            "2. Step two",
            "| North | 1,200 |",
            "> A wise quote",
            "Title: Test Report",
            "Author: QA",
        ] {
            assert!(t.contains(want), "missing {want:?} in:\n{t}");
        }
        let ops = json!([
            {"type":"replace_text","find":"Quarterly","replace":"Annual"},
            {"type":"append_markdown","content":"## Appendix\n- extra item\nSee [docs](https://example.com)."},
            {"type":"set_property","property":"title","value":"Annual Report"},
            {"type":"replace_text","find":"nope-not-there","replace":"x"}
        ]);
        let e = doc_edit(
            &ctx,
            &Args::of(json!({"source": p, "operations": ops.to_string()})),
        )
        .unwrap();
        assert!(
            e.contains("Applied 3 of 4") && e.contains("not found"),
            "{e}"
        );
        for (n, b) in unzip(&std::fs::read(&path).unwrap()).unwrap() {
            if n.ends_with(".xml") || n.ends_with(".rels") {
                Document::parse(&String::from_utf8(b).unwrap())
                    .unwrap_or_else(|e| panic!("{n}: {e}"));
            }
        }
        let t = doc_to_text(&ctx, &Args::of(json!({"source": p}))).unwrap();
        assert!(
            t.contains("# Annual Report")
                && t.contains("## Appendix")
                && t.contains("extra item")
                && t.contains("[docs](https://example.com)")
                && t.contains("Title: Annual Report"),
            "{t}"
        );
        std::fs::remove_file(path).ok();
    }
}

/// Writes sample files for opening in Office: `cargo test -p rustai office_samples -- --ignored`
#[cfg(test)]
mod samples {
    use super::*;
    use serde_json::json;

    #[test]
    #[ignore]
    fn office_samples() {
        let ctx = Ctx::test();
        let img = ctx.writable("rustai-sample.png").unwrap();
        image::RgbImage::from_fn(240, 120, |x, y| {
            image::Rgb([(x % 256) as u8, (y * 2) as u8, 180])
        })
        .save(&img)
        .unwrap();
        let content = format!(
            "---\ntitle: Sample\nauthor: rustAI\nheader: Company Confidential\nfooter: Draft v1\npageNumbers: bottom-right\naccentColor: teal\n---\n# Sample Report\n[TOC]\n\n## Overview\nText with **bold**, *italic*, __underline__, ~~strike~~, `code`, [red text]{{color:red}} and a [link](https://example.com).\n\n- bullet one\n  - nested\n- bullet two\n\n1. first\n2. second\n   1. sub\n\n| Item | Qty | Price |\n|---|---|---|\n| Apples | 3 | $1.50 |\n| {{bg:#FFF3E0}}Total^^2 | $4.50 |\n\n> Quoted text here.\n\n![chart]({}){{width:3in align:center}}\n\n```\nfn main() {{}}\n```\n---\n<<<\n## Appendix\n::: center\nThe end\n:::",
            img.display()
        );
        println!(
            "{}",
            doc_create(
                &ctx,
                &Args::of(json!({"outputPath": "rustai-sample.docx", "content": content}))
            )
            .unwrap()
        );
        let p = ctx.writable("rustai-sample.docx").unwrap();
        let ops = json!([{"type":"append_markdown","content":format!("## Added later\n- item\n1. one\n![again]({})", img.display())},{"type":"replace_text","find":"Sample Report","replace":"Sample Report (edited)"}]);
        println!("{}", doc_edit(&ctx, &Args::of(json!({"source": p.to_string_lossy(), "outputPath": "rustai-sample-edited.docx", "operations": ops.to_string()}))).unwrap());
    }
}
