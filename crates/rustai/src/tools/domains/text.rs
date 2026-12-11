//! Text diff/analysis/case transforms, HTML → Markdown, Markdown → text, code-block extraction
//! (TextTool + MarkdownTool).

use std::collections::HashMap;

use anyhow::{Result, bail};
use pulldown_cmark::{CodeBlockKind, Event, Parser, Tag, TagEnd};
use scraper::{ElementRef, Html, Node};

use super::util::{clip, heading};
use crate::tools::{Access, Args, Ctx, Tool, Ty, opt, req};

pub fn tools() -> Vec<Tool> {
    vec![
        Tool {
            name: "text_diff",
            group: "text",
            description: "Line-by-line diff of two texts in unified format (+ added, - removed) with change counts.",
            keywords: "text diff compare difference two versions changes lines",
            params: vec![
                req("text1", Ty::Str, "original"),
                req("text2", Ty::Str, "modified"),
                opt("context", Ty::Int, "unchanged lines of context (default 2)"),
            ],
            access: Access::Pure,
            run: text_diff,
        },
        Tool {
            name: "text_analyze",
            group: "text",
            description: "Text statistics: characters, words, sentences, paragraphs, reading time, Flesch readability, grade level and top words.",
            keywords: "word count character count text statistics readability reading time sentences analyze",
            params: vec![req("text", Ty::Str, "the text")],
            access: Access::Pure,
            run: text_analyze,
        },
        Tool {
            name: "text_transform",
            group: "text",
            description: "Transform text: camel, snake, pascal, kebab, upper_snake, title, sentence, upper, lower, slug; lines: sort, sort_reverse, unique, reverse_lines, number_lines, trim_lines, remove_blank; reverse.",
            keywords: "text transform case camelcase snake_case kebab title case uppercase lowercase sort lines unique dedupe slug reverse",
            params: vec![
                req("text", Ty::Str, "the text"),
                req("operation", Ty::Str, "operation").one_of(&[
                    "camel",
                    "snake",
                    "pascal",
                    "kebab",
                    "upper_snake",
                    "title",
                    "sentence",
                    "upper",
                    "lower",
                    "slug",
                    "sort",
                    "sort_reverse",
                    "unique",
                    "reverse_lines",
                    "number_lines",
                    "trim_lines",
                    "remove_blank",
                    "reverse",
                ]),
            ],
            access: Access::Pure,
            run: text_transform,
        },
        Tool {
            name: "html_to_markdown",
            group: "markdown",
            description: "Convert HTML to Markdown (headings, lists, links, images, tables, code, quotes); scripts and styles dropped.",
            keywords: "html to markdown convert strip tags web page",
            params: vec![req("html", Ty::Str, "HTML content")],
            access: Access::Pure,
            run: html_to_markdown_tool,
        },
        Tool {
            name: "markdown_to_text",
            group: "markdown",
            description: "Strip Markdown formatting to plain text (keeps link text, list structure and code contents).",
            keywords: "markdown to plain text strip formatting",
            params: vec![req("markdown", Ty::Str, "Markdown content")],
            access: Access::Pure,
            run: markdown_to_text,
        },
        Tool {
            name: "extract_code_blocks",
            group: "markdown",
            description: "Extract fenced code blocks from Markdown, optionally only one language.",
            keywords: "extract code blocks markdown fenced snippet language",
            params: vec![
                req("markdown", Ty::Str, "Markdown text"),
                opt("language", Ty::Str, "only this language, e.g. python"),
            ],
            access: Access::Pure,
            run: extract_code,
        },
    ]
}

// ── Diff ────────────────────────────────────────────────────────────────────

/// LCS-based line diff → ops: (' ' | '-' | '+', line).
fn line_diff<'a>(a: &[&'a str], b: &[&'a str]) -> Vec<(char, &'a str)> {
    // Trim the common prefix/suffix first so the DP table stays small.
    let pre = a.iter().zip(b).take_while(|(x, y)| x == y).count();
    let suf = a[pre..]
        .iter()
        .rev()
        .zip(b[pre..].iter().rev())
        .take_while(|(x, y)| x == y)
        .count();
    let (x, y) = (&a[pre..a.len() - suf], &b[pre..b.len() - suf]);
    let (n, m) = (x.len(), y.len());
    let mut dp = vec![0u32; (n + 1) * (m + 1)];
    let w = m + 1;
    for i in (0..n).rev() {
        for j in (0..m).rev() {
            dp[i * w + j] = if x[i] == y[j] {
                dp[(i + 1) * w + j + 1] + 1
            } else {
                dp[(i + 1) * w + j].max(dp[i * w + j + 1])
            };
        }
    }
    let mut out: Vec<(char, &str)> = a[..pre].iter().map(|l| (' ', *l)).collect();
    let (mut i, mut j) = (0, 0);
    while i < n || j < m {
        if i < n && j < m && x[i] == y[j] {
            out.push((' ', x[i]));
            i += 1;
            j += 1;
        } else if j < m && (i == n || dp[i * w + j + 1] >= dp[(i + 1) * w + j]) {
            out.push(('+', y[j]));
            j += 1;
        } else {
            out.push(('-', x[i]));
            i += 1;
        }
    }
    out.extend(a[a.len() - suf..].iter().map(|l| (' ', *l)));
    out
}

fn text_diff(_: &Ctx, a: &Args) -> Result<String> {
    let t1 = a.str("text1")?;
    let t2 = a.str("text2")?;
    let ctx = a.opt_i64("context")?.unwrap_or(2).clamp(0, 20) as usize;
    let l1: Vec<&str> = t1.lines().collect();
    let l2: Vec<&str> = t2.lines().collect();
    if l1.len() > 5000 || l2.len() > 5000 {
        bail!("texts are limited to 5,000 lines each");
    }
    let ops = line_diff(&l1, &l2);
    let added = ops.iter().filter(|o| o.0 == '+').count();
    let removed = ops.iter().filter(|o| o.0 == '-').count();
    if added + removed == 0 {
        return Ok(heading("Text Diff") + "The texts are identical.");
    }
    // Hunks with context.
    let changed: Vec<usize> = ops
        .iter()
        .enumerate()
        .filter(|(_, o)| o.0 != ' ')
        .map(|(i, _)| i)
        .collect();
    let mut keep = vec![false; ops.len()];
    for &c in &changed {
        for k in keep
            .iter_mut()
            .take((c + ctx + 1).min(ops.len()))
            .skip(c.saturating_sub(ctx))
        {
            *k = true;
        }
    }
    let mut s = heading("Text Diff")
        + &format!(
            "{added} line(s) added, {removed} removed ({} → {} lines)\n",
            l1.len(),
            l2.len()
        );
    let (mut ln1, mut ln2) = (1, 1);
    let mut last_kept = true;
    let mut shown = 0;
    for (i, (op, line)) in ops.iter().enumerate() {
        if keep[i] {
            if !last_kept || i == 0 {
                s += &format!("@@ line {ln1} → {ln2} @@\n");
            }
            s += &format!("{op} {line}\n");
            shown += 1;
            if shown > 1500 {
                s += "… diff truncated\n";
                break;
            }
        }
        last_kept = keep[i];
        match op {
            '+' => ln2 += 1,
            '-' => ln1 += 1,
            _ => {
                ln1 += 1;
                ln2 += 1;
            }
        }
    }
    Ok(s.trim_end().to_string())
}

// ── Analysis ────────────────────────────────────────────────────────────────

fn syllables(w: &str) -> usize {
    let w = w.to_lowercase();
    let w = w.trim_end_matches(|c: char| !c.is_alphabetic());
    if w.len() <= 3 {
        return 1;
    }
    let vowel = |c: char| "aeiouy".contains(c);
    let mut n = 0;
    let mut prev = false;
    for c in w.chars() {
        let v = vowel(c);
        if v && !prev {
            n += 1;
        }
        prev = v;
    }
    if w.ends_with('e') && !w.ends_with("le") && n > 1 {
        n -= 1;
    }
    n.max(1)
}

const STOP: &[&str] = &[
    "the", "a", "an", "and", "or", "but", "of", "to", "in", "on", "at", "for", "with", "is", "are",
    "was", "were", "be", "been", "it", "its", "this", "that", "as", "by", "from", "i", "you", "he",
    "she", "we", "they", "not", "have", "has", "had", "do", "does", "did", "so", "if", "then",
    "than", "there", "their", "them", "his", "her", "my", "your", "our", "will", "would", "can",
    "could", "which", "who", "what", "when", "where", "how", "all", "any", "some", "no", "into",
    "about", "also", "more", "just",
];

fn text_analyze(_: &Ctx, a: &Args) -> Result<String> {
    let t = a.str("text")?;
    let words: Vec<String> = t
        .split(|c: char| !(c.is_alphanumeric() || c == '\'' || c == '-'))
        .map(|w| w.trim_matches(['\'', '-']).to_string())
        .filter(|w| !w.is_empty())
        .collect();
    let nw = words.len();
    let sentences = t
        .split(['.', '!', '?'])
        .filter(|s| s.chars().any(char::is_alphanumeric))
        .count()
        .max(if nw > 0 { 1 } else { 0 });
    let paragraphs = t.split("\n\n").filter(|p| !p.trim().is_empty()).count();
    let chars = t.chars().count();
    let no_ws = t.chars().filter(|c| !c.is_whitespace()).count();
    let syl: usize = words.iter().map(|w| syllables(w)).sum();
    let mut freq: HashMap<String, usize> = HashMap::new();
    for w in &words {
        let l = w.to_lowercase();
        if l.chars().count() > 2
            && !STOP.contains(&l.as_str())
            && !l.chars().all(|c| c.is_ascii_digit())
        {
            *freq.entry(l).or_default() += 1;
        }
    }
    let unique = words
        .iter()
        .map(|w| w.to_lowercase())
        .collect::<std::collections::HashSet<_>>()
        .len();
    let mut top: Vec<_> = freq.into_iter().collect();
    top.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    let mut s = heading("Text Analysis")
        + &format!(
            "Characters: {chars} ({no_ws} without spaces)\nWords: {nw} ({unique} unique)\nSentences: {sentences}\nParagraphs: {paragraphs}\nLines: {}\n",
            t.lines().count()
        );
    if nw > 0 {
        let wps = nw as f64 / sentences as f64;
        let spw = syl as f64 / nw as f64;
        let flesch = 206.835 - 1.015 * wps - 84.6 * spw;
        let grade = 0.39 * wps + 11.8 * spw - 15.59;
        let level = match flesch {
            f if f >= 90.0 => "very easy",
            f if f >= 70.0 => "easy",
            f if f >= 60.0 => "plain English",
            f if f >= 50.0 => "fairly difficult",
            f if f >= 30.0 => "difficult",
            _ => "very difficult",
        };
        s += &format!(
            "\nAvg word length: {:.1} chars\nAvg sentence length: {wps:.1} words\nReading time: ~{} min (238 wpm)   Speaking time: ~{} min (150 wpm)\n\nFlesch reading ease: {flesch:.1} ({level})\nFlesch–Kincaid grade: {:.1}\n",
            words.iter().map(|w| w.chars().count()).sum::<usize>() as f64 / nw as f64,
            (nw as f64 / 238.0).ceil(),
            (nw as f64 / 150.0).ceil(),
            grade.max(0.0)
        );
    }
    if !top.is_empty() {
        s += &format!(
            "\nTop words: {}",
            top.iter()
                .take(10)
                .map(|(w, c)| format!("{w} ({c})"))
                .collect::<Vec<_>>()
                .join(", ")
        );
    }
    Ok(s.trim_end().to_string())
}

/// Split identifiers and phrases into words: "parseHTTPResponse_v2" → [parse, HTTP, Response, v2].
fn words(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let ch: Vec<char> = s.chars().collect();
    for (i, &c) in ch.iter().enumerate() {
        if !c.is_alphanumeric() {
            if !cur.is_empty() {
                out.push(std::mem::take(&mut cur));
            }
            continue;
        }
        let prev = i.checked_sub(1).map(|p| ch[p]);
        let next = ch.get(i + 1).copied();
        let boundary = match prev {
            Some(p) if p.is_alphanumeric() => {
                (p.is_lowercase() && c.is_uppercase())
                    || (p.is_uppercase()
                        && c.is_uppercase()
                        && next.is_some_and(|n| n.is_lowercase()))
            }
            _ => false,
        };
        if boundary && !cur.is_empty() {
            out.push(std::mem::take(&mut cur));
        }
        cur.push(c);
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

fn cap(w: &str) -> String {
    let mut c = w.chars();
    c.next()
        .map(|f| f.to_uppercase().collect::<String>() + &c.as_str().to_lowercase())
        .unwrap_or_default()
}

fn text_transform(_: &Ctx, a: &Args) -> Result<String> {
    let t = a.str("text")?;
    let op = a
        .str("operation")?
        .trim()
        .to_lowercase()
        .replace(['-', ' '], "_");
    let per_line = |f: &dyn Fn(&str) -> String| t.lines().map(f).collect::<Vec<_>>().join("\n");
    let lines: Vec<&str> = t.lines().collect();
    let small = [
        "a", "an", "the", "and", "but", "or", "for", "nor", "on", "at", "to", "by", "of", "in",
        "up", "as", "is",
    ];
    let out = match op.as_str() {
        "camel" | "camelcase" => per_line(&|l| {
            words(l)
                .iter()
                .enumerate()
                .map(|(i, w)| if i == 0 { w.to_lowercase() } else { cap(w) })
                .collect()
        }),
        "pascal" | "pascalcase" => per_line(&|l| words(l).iter().map(|w| cap(w)).collect()),
        "snake" | "snake_case" => per_line(&|l| {
            words(l)
                .iter()
                .map(|w| w.to_lowercase())
                .collect::<Vec<_>>()
                .join("_")
        }),
        "upper_snake" | "constant" | "screaming_snake" => per_line(&|l| {
            words(l)
                .iter()
                .map(|w| w.to_uppercase())
                .collect::<Vec<_>>()
                .join("_")
        }),
        "kebab" | "kebab_case" => per_line(&|l| {
            words(l)
                .iter()
                .map(|w| w.to_lowercase())
                .collect::<Vec<_>>()
                .join("-")
        }),
        "slug" => per_line(&|l| {
            words(
                &l.chars()
                    .filter(|c| c.is_ascii() || c.is_alphanumeric())
                    .collect::<String>(),
            )
            .iter()
            .map(|w| w.to_lowercase())
            .collect::<Vec<_>>()
            .join("-")
        }),
        "title" | "title_case" => per_line(&|l| {
            let ws: Vec<&str> = l.split(' ').collect();
            let n = ws.len();
            ws.iter()
                .enumerate()
                .map(|(i, w)| {
                    if i > 0 && i + 1 < n && small.contains(&w.to_lowercase().as_str()) {
                        w.to_lowercase()
                    } else {
                        cap(w)
                    }
                })
                .collect::<Vec<_>>()
                .join(" ")
        }),
        "sentence" | "sentence_case" => {
            let mut out = String::new();
            let mut start = true;
            for c in t.chars() {
                if start && c.is_alphabetic() {
                    out.extend(c.to_uppercase());
                    start = false;
                } else {
                    out.extend(c.to_lowercase());
                }
                if ".!?".contains(c) {
                    start = true;
                }
            }
            out
        }
        "upper" | "uppercase" => t.to_uppercase(),
        "lower" | "lowercase" => t.to_lowercase(),
        "sort" => {
            let mut l = lines.clone();
            l.sort_by_key(|x| x.to_lowercase());
            l.join("\n")
        }
        "sort_reverse" => {
            let mut l = lines.clone();
            l.sort_by_key(|x| std::cmp::Reverse(x.to_lowercase()));
            l.join("\n")
        }
        "unique" | "dedupe" => {
            let mut seen = std::collections::HashSet::new();
            let kept: Vec<&str> = lines.iter().copied().filter(|l| seen.insert(*l)).collect();
            format!(
                "{}\n\n({} duplicate line(s) removed)",
                kept.join("\n"),
                lines.len() - kept.len()
            )
        }
        "reverse_lines" => lines.iter().rev().copied().collect::<Vec<_>>().join("\n"),
        "number_lines" => {
            let w = lines.len().to_string().len();
            lines
                .iter()
                .enumerate()
                .map(|(i, l)| format!("{:>w$}  {l}", i + 1))
                .collect::<Vec<_>>()
                .join("\n")
        }
        "trim_lines" | "trim" => per_line(&|l| l.trim().to_string()),
        "remove_blank" | "remove_blank_lines" => lines
            .iter()
            .filter(|l| !l.trim().is_empty())
            .copied()
            .collect::<Vec<_>>()
            .join("\n"),
        "reverse" => t.chars().rev().collect(),
        _ => bail!("unknown operation '{op}'"),
    };
    Ok(format!("{}{out}", heading(&format!("Text → {op}"))))
}

// ── HTML → Markdown ─────────────────────────────────────────────────────────

struct Md {
    out: String,
    list: Vec<(bool, usize)>, // (ordered, counter)
    pre: bool,
}

impl Md {
    fn block(&mut self) {
        let trimmed = self.out.trim_end_matches([' ', '\t']).len();
        self.out.truncate(trimmed);
        if !self.out.is_empty() && !self.out.ends_with("\n\n") {
            self.out.push_str(if self.out.ends_with('\n') {
                "\n"
            } else {
                "\n\n"
            });
        }
    }

    fn text(&mut self, t: &str) {
        if self.pre {
            self.out.push_str(t);
            return;
        }
        let collapsed: String = t.split_whitespace().collect::<Vec<_>>().join(" ");
        if collapsed.is_empty() {
            if t.chars().any(char::is_whitespace)
                && !self.out.ends_with([' ', '\n'])
                && !self.out.is_empty()
            {
                self.out.push(' ');
            }
            return;
        }
        if t.starts_with(char::is_whitespace)
            && !self.out.ends_with([' ', '\n'])
            && !self.out.is_empty()
        {
            self.out.push(' ');
        }
        self.out.push_str(&collapsed);
        if t.ends_with(char::is_whitespace) {
            self.out.push(' ');
        }
    }

    fn children(&mut self, el: ElementRef) {
        for c in el.children() {
            match c.value() {
                Node::Text(t) => self.text(t),
                Node::Element(_) => self.element(ElementRef::wrap(c).unwrap()),
                _ => {}
            }
        }
    }

    fn inner(&mut self, el: ElementRef) -> String {
        let saved = std::mem::take(&mut self.out);
        self.children(el);
        let r = std::mem::replace(&mut self.out, saved);
        r.trim().to_string()
    }

    fn element(&mut self, el: ElementRef) {
        let name = el.value().name();
        match name {
            "script" | "style" | "noscript" | "template" | "svg" | "head" | "iframe" | "nav"
            | "footer" | "form" | "button" | "select" | "input" => {}
            "h1" | "h2" | "h3" | "h4" | "h5" | "h6" => {
                self.block();
                let lvl = name[1..].parse::<usize>().unwrap_or(1);
                let t = self.inner(el);
                if !t.is_empty() {
                    self.out += &format!("{} {}", "#".repeat(lvl), t.replace('\n', " "));
                }
                self.block();
            }
            "p" | "div" | "section" | "article" | "main" | "header" | "aside" | "figure"
            | "figcaption" | "details" | "summary" | "dl" => {
                self.block();
                self.children(el);
                self.block();
            }
            "br" => self.out.push_str("  \n"),
            "hr" => {
                self.block();
                self.out.push_str("---");
                self.block();
            }
            "strong" | "b" => {
                let t = self.inner(el);
                if !t.is_empty() {
                    self.out += &format!("**{t}**");
                }
            }
            "em" | "i" => {
                let t = self.inner(el);
                if !t.is_empty() {
                    self.out += &format!("*{t}*");
                }
            }
            "del" | "s" | "strike" => {
                let t = self.inner(el);
                self.out += &format!("~~{t}~~");
            }
            "code" if !self.pre => {
                let t: String = el.text().collect();
                let fence = if t.contains('`') { "``" } else { "`" };
                self.out += &format!("{fence}{t}{fence}");
            }
            "pre" => {
                self.block();
                let lang = el
                    .select(&scraper::Selector::parse("code").unwrap())
                    .next()
                    .and_then(|c| c.value().attr("class"))
                    .and_then(|c| {
                        c.split_whitespace().find_map(|x| {
                            x.strip_prefix("language-")
                                .or_else(|| x.strip_prefix("lang-"))
                        })
                    })
                    .unwrap_or("");
                let code: String = el.text().collect();
                self.out += &format!("```{lang}\n{}\n```", code.trim_end_matches('\n'));
                self.block();
            }
            "a" => {
                let t = self.inner(el);
                match el
                    .value()
                    .attr("href")
                    .filter(|h| !h.starts_with("javascript:"))
                {
                    Some(h) if !t.is_empty() && !h.starts_with('#') => {
                        self.out += &format!("[{t}]({h})")
                    }
                    _ => self.out += &t,
                }
            }
            "img" => {
                if let Some(src) = el.value().attr("src").filter(|s| !s.starts_with("data:")) {
                    self.out += &format!("![{}]({src})", el.value().attr("alt").unwrap_or(""));
                }
            }
            "ul" | "ol" => {
                self.block();
                self.list.push((
                    name == "ol",
                    el.value()
                        .attr("start")
                        .and_then(|s| s.parse().ok())
                        .unwrap_or(1),
                ));
                for c in el.children().filter_map(ElementRef::wrap) {
                    if c.value().name() == "li" {
                        let depth = self.list.len() - 1;
                        let (ordered, n) = *self.list.last().unwrap();
                        let marker = if ordered { format!("{n}.") } else { "-".into() };
                        if let Some(l) = self.list.last_mut() {
                            l.1 += 1;
                        }
                        let body = self.inner(c);
                        let indent = "  ".repeat(depth);
                        let body = body
                            .lines()
                            .filter(|l| !l.trim().is_empty())
                            .collect::<Vec<_>>()
                            .join(&format!("\n{indent}  "));
                        if !self.out.is_empty() && !self.out.ends_with('\n') {
                            self.out.push('\n');
                        }
                        self.out += &format!("{indent}{marker} {body}\n");
                    }
                }
                self.list.pop();
                self.block();
            }
            "blockquote" => {
                self.block();
                let t = self.inner(el);
                self.out += &t
                    .lines()
                    .map(|l| format!("> {l}"))
                    .collect::<Vec<_>>()
                    .join("\n");
                self.block();
            }
            "dt" => {
                self.block();
                let t = self.inner(el);
                self.out += &format!("**{t}**\n");
            }
            "dd" => {
                let t = self.inner(el);
                self.out += &format!(": {t}");
                self.block();
            }
            "table" => {
                self.block();
                let row_sel = scraper::Selector::parse("tr").unwrap();
                let rows: Vec<Vec<String>> = el
                    .select(&row_sel)
                    .map(|r| {
                        r.children()
                            .filter_map(ElementRef::wrap)
                            .filter(|c| matches!(c.value().name(), "td" | "th"))
                            .map(|c| self.inner(c).replace('\n', " ").replace('|', "\\|"))
                            .collect()
                    })
                    .filter(|r: &Vec<String>| !r.is_empty())
                    .collect();
                if let Some(first) = rows.first() {
                    let w = rows.iter().map(|r| r.len()).max().unwrap_or(0);
                    let line = |r: &Vec<String>| {
                        format!(
                            "| {} |",
                            (0..w)
                                .map(|i| r.get(i).cloned().unwrap_or_default())
                                .collect::<Vec<_>>()
                                .join(" | ")
                        )
                    };
                    self.out += &line(first);
                    self.out += &format!("\n|{}\n", " --- |".repeat(w));
                    for r in &rows[1..] {
                        self.out += &line(r);
                        self.out.push('\n');
                    }
                }
                self.block();
            }
            _ => self.children(el),
        }
    }
}

/// HTML document or fragment → Markdown.
pub fn html_to_markdown(html: &str) -> String {
    let doc = Html::parse_document(html);
    let body = doc
        .select(&scraper::Selector::parse("body").unwrap())
        .next()
        .unwrap_or(doc.root_element());
    let mut md = Md {
        out: String::new(),
        list: Vec::new(),
        pre: false,
    };
    md.children(body);
    let mut out = String::new();
    let mut blank = 0;
    for l in md.out.lines() {
        let l = l.trim_end();
        if l.is_empty() {
            blank += 1;
            if blank > 1 {
                continue;
            }
        } else {
            blank = 0;
        }
        out += l;
        out.push('\n');
    }
    out.trim().to_string()
}

fn html_to_markdown_tool(_: &Ctx, a: &Args) -> Result<String> {
    Ok(clip(&html_to_markdown(&a.str("html")?), 40_000))
}

/// Markdown → readable plain text.
pub fn md_to_text(md: &str) -> String {
    let mut out = String::new();
    let mut lists: Vec<Option<u64>> = Vec::new();
    let mut link: Vec<String> = Vec::new();
    for ev in Parser::new_ext(md, pulldown_cmark::Options::all()) {
        match ev {
            Event::Text(t) | Event::Code(t) => out += &t,
            Event::SoftBreak => out.push(' '),
            Event::HardBreak => out.push('\n'),
            Event::Start(Tag::Item) => {
                let indent = "  ".repeat(lists.len().saturating_sub(1));
                let marker = match lists.last_mut() {
                    Some(Some(n)) => {
                        *n += 1;
                        format!("{}.", *n - 1)
                    }
                    _ => "•".into(),
                };
                if !out.ends_with('\n') && !out.is_empty() {
                    out.push('\n');
                }
                out += &format!("{indent}{marker} ");
            }
            Event::Start(Tag::List(start)) => lists.push(start),
            Event::End(TagEnd::List(_)) => {
                lists.pop();
                out.push('\n');
            }
            Event::Start(Tag::Link { dest_url, .. }) => link.push(dest_url.to_string()),
            Event::End(TagEnd::Link) => {
                if let Some(u) = link.pop()
                    && u.starts_with("http")
                    && !out.ends_with(&u)
                {
                    out += &format!(" ({u})");
                }
            }
            Event::End(
                TagEnd::Paragraph
                | TagEnd::Heading(_)
                | TagEnd::CodeBlock
                | TagEnd::BlockQuote(_)
                | TagEnd::Table,
            ) => out += "\n\n",
            Event::End(TagEnd::TableCell) => out += "\t",
            Event::End(TagEnd::TableRow | TagEnd::TableHead | TagEnd::Item) => {
                if !out.ends_with('\n') {
                    out.push('\n');
                }
            }
            Event::Rule => out += "\n",
            Event::Html(h) | Event::InlineHtml(h) if !h.trim_start().starts_with('<') => out += &h,
            _ => {}
        }
    }
    let mut res = String::new();
    let mut blank = 0;
    for l in out.lines() {
        if l.trim().is_empty() {
            blank += 1;
            if blank > 1 {
                continue;
            }
        } else {
            blank = 0;
        }
        res += l.trim_end();
        res.push('\n');
    }
    res.trim().to_string()
}

fn markdown_to_text(_: &Ctx, a: &Args) -> Result<String> {
    let t = md_to_text(&a.str("markdown")?);
    Ok(if t.is_empty() {
        "(empty)".into()
    } else {
        clip(&t, 40_000)
    })
}

fn extract_code(_: &Ctx, a: &Args) -> Result<String> {
    let md = a.str("markdown")?;
    let filter = a
        .opt_str("language")
        .map(|l| l.trim().to_lowercase())
        .filter(|l| !l.is_empty());
    let mut blocks: Vec<(String, String)> = Vec::new();
    let mut cur: Option<(String, String)> = None;
    for ev in Parser::new(&md) {
        match ev {
            Event::Start(Tag::CodeBlock(k)) => {
                let lang = match k {
                    CodeBlockKind::Fenced(l) => {
                        l.split([' ', ',', '{']).next().unwrap_or("").to_string()
                    }
                    CodeBlockKind::Indented => String::new(),
                };
                cur = Some((lang, String::new()));
            }
            Event::Text(t) => {
                if let Some(c) = cur.as_mut() {
                    c.1 += &t;
                }
            }
            Event::End(TagEnd::CodeBlock) => blocks.extend(cur.take()),
            _ => {}
        }
    }
    let blocks: Vec<_> = blocks
        .into_iter()
        .filter(|(l, _)| filter.as_ref().is_none_or(|f| l.eq_ignore_ascii_case(f)))
        .collect();
    if blocks.is_empty() {
        return Ok(match filter {
            Some(f) => format!("No code blocks in language '{f}'."),
            None => "No code blocks found.".into(),
        });
    }
    let mut s = heading(&format!("{} Code Block(s)", blocks.len()));
    for (i, (lang, code)) in blocks.iter().enumerate() {
        s += &format!(
            "--- block {} ({}) ---\n{}\n",
            i + 1,
            if lang.is_empty() { "no language" } else { lang },
            code.trim_end()
        );
    }
    Ok(clip(s.trim_end(), 40_000))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn run(f: fn(&Ctx, &Args) -> Result<String>, v: serde_json::Value) -> String {
        f(&Ctx::test(), &Args::of(v)).unwrap()
    }

    #[test]
    fn text_tools() {
        let d = run(
            text_diff,
            json!({"text1": "a\nb\nc\nd", "text2": "a\nB\nc\nd\ne"}),
        );
        assert!(
            d.contains("- b")
                && d.contains("+ B")
                && d.contains("+ e")
                && d.contains("2 line(s) added, 1 removed"),
            "{d}"
        );
        assert_eq!(
            words("parseHTTPResponse_v2"),
            vec!["parse", "HTTP", "Response", "v2"]
        );
        assert!(
            run(
                text_transform,
                json!({"text": "Hello world-wide Web", "operation": "camel"})
            )
            .ends_with("helloWorldWideWeb")
        );
        assert!(
            run(
                text_transform,
                json!({"text": "XMLHttpRequest", "operation": "snake"})
            )
            .ends_with("xml_http_request")
        );
        assert!(
            run(
                text_transform,
                json!({"text": "the lord of the rings", "operation": "title"})
            )
            .ends_with("The Lord of the Rings")
        );
        let an = run(
            text_analyze,
            json!({"text": "The cat sat on the mat. The cat was happy!"}),
        );
        assert!(
            an.contains("Words: 10") && an.contains("Sentences: 2") && an.contains("cat (2)"),
            "{an}"
        );
    }

    #[test]
    fn markdown_tools() {
        let md = html_to_markdown(
            "<html><head><style>x{}</style></head><body><h2>Title</h2><p>Hello <b>bold</b> and <a href='https://x.y'>link</a>.</p>\
             <ul><li>one</li><li>two<ol><li>sub</li></ol></li></ul><pre><code class='language-rust'>fn main() {}</code></pre>\
             <table><tr><th>A</th><th>B</th></tr><tr><td>1</td><td>2</td></tr></table><script>evil()</script></body></html>",
        );
        assert!(
            md.contains("## Title")
                && md.contains("**bold**")
                && md.contains("[link](https://x.y)"),
            "{md}"
        );
        assert!(
            md.contains("- one")
                && md.contains("  1. sub")
                && md.contains("```rust\nfn main() {}\n```"),
            "{md}"
        );
        assert!(
            md.contains("| A | B |")
                && md.contains("| 1 | 2 |")
                && !md.contains("evil")
                && !md.contains("x{}"),
            "{md}"
        );
        let t = md_to_text("# Head\n\nSome **bold** [text](https://a.b).\n\n1. x\n2. y\n");
        assert!(
            t.contains("Head\n\nSome bold text (https://a.b).") && t.contains("1. x\n2. y"),
            "{t}"
        );
        let c = run(
            extract_code,
            json!({"markdown": "x\n```python\nprint(1)\n```\n```js\nf()\n```", "language": "python"}),
        );
        assert!(c.contains("print(1)") && !c.contains("f()"), "{c}");
    }
}
