//! Picks the few tools relevant to a message. Sending all ~170 definitions would add tens of
//! thousands of prompt tokens (minutes of prefill for a big model on the CPU, and far over the
//! NPU's prompt window), so each request gets a handful chosen by BM25 keyword relevance plus a
//! few pattern rules, and `find_tools` lets the model ask for more.

use std::collections::HashMap;
use std::sync::OnceLock;

use super::Tool;
use super::catalog;

const STOP: &[&str] = &[
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "am", "do", "does", "did", "of",
    "to", "in", "on", "for", "with", "and", "or", "but", "if", "then", "than", "that", "this",
    "these", "those", "it", "its", "i", "me", "my", "you", "your", "we", "our", "he", "she",
    "they", "them", "what", "which", "who", "whom", "how", "why", "when", "where", "can", "could",
    "would", "should", "will", "shall", "may", "might", "must", "please", "tell", "give", "show",
    "get", "find", "need", "want", "like", "some", "any", "all", "from", "by", "at", "as", "about",
    "into", "out", "up", "down", "so", "not", "no", "yes", "there", "here", "just", "also", "use",
    "using", "make", "help", "let", "know", "much", "many", "more", "most", "one", "two", "value",
    "values", "result", "number",
];

fn stem(w: &str) -> String {
    let w = w.to_lowercase();
    for suf in ["ing", "ies", "es", "s"] {
        if w.len() > suf.len() + 3
            && let Some(base) = w.strip_suffix(suf)
        {
            return if suf == "ies" {
                format!("{base}y")
            } else {
                base.to_string()
            };
        }
    }
    w
}

pub fn tokens(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|w| w.len() > 1 && !STOP.contains(&w.to_lowercase().as_str()))
        .map(stem)
        .collect()
}

struct Index {
    docs: Vec<HashMap<String, f32>>,
    lens: Vec<f32>,
    avg: f32,
    df: HashMap<String, f32>,
}

fn index() -> &'static Index {
    static IX: OnceLock<Index> = OnceLock::new();
    IX.get_or_init(|| {
        let mut docs = Vec::new();
        let mut lens = Vec::new();
        let mut df: HashMap<String, f32> = HashMap::new();
        for t in catalog::all() {
            let mut tf: HashMap<String, f32> = HashMap::new();
            let mut add = |text: &str, w: f32| {
                for tok in tokens(text) {
                    *tf.entry(tok).or_default() += w;
                }
            };
            add(&t.name.replace('_', " "), 3.0);
            add(t.group, 2.0);
            add(t.keywords, 2.0);
            add(t.description, 1.0);
            for p in &t.params {
                add(&p.name.replace('_', " "), 0.5);
            }
            for k in tf.keys() {
                *df.entry(k.clone()).or_default() += 1.0;
            }
            lens.push(tf.values().sum());
            docs.push(tf);
        }
        let avg = lens.iter().sum::<f32>() / lens.len().max(1) as f32;
        Index {
            docs,
            lens,
            avg,
            df,
        }
    })
}

/// Relevance of every tool to `query`.
pub fn scores(query: &str) -> Vec<f32> {
    let ix = index();
    let n = ix.docs.len() as f32;
    let q = tokens(query);
    let (k1, b) = (1.2f32, 0.75f32);
    let mut out = vec![0f32; ix.docs.len()];
    for (i, doc) in ix.docs.iter().enumerate() {
        let mut s = 0.0;
        for term in &q {
            let Some(&f) = doc.get(term) else { continue };
            let df = ix.df.get(term).copied().unwrap_or(0.0);
            let idf = ((n - df + 0.5) / (df + 0.5) + 1.0).ln();
            s += idf * f * (k1 + 1.0) / (f + k1 * (1.0 - b + b * ix.lens[i] / ix.avg));
        }
        out[i] = s;
    }
    for (name, boost) in rules(query) {
        if let Some(i) = catalog::all().iter().position(|t| t.name == name) {
            out[i] += boost;
        }
    }
    out
}

/// Pattern rules that keyword matching misses.
fn rules(q: &str) -> Vec<(&'static str, f32)> {
    let lower = q.to_lowercase();
    let mut r = Vec::new();
    // Arithmetic: digits around an operator, or "what is 15% of".
    let b = q.as_bytes();
    let arith = b.windows(3).any(|w| {
        w[0].is_ascii_digit()
            && b"+-*/^%x".contains(&w[1])
            && (w[2].is_ascii_digit() || w[2] == b' ')
    }) || b.windows(5).any(|w| {
        w[0].is_ascii_digit()
            && w[1] == b' '
            && b"+-*/^x".contains(&w[2])
            && w[3] == b' '
            && w[4].is_ascii_digit()
    });
    if arith || lower.contains("% of") || lower.contains("percent of") {
        r.push(("calculate", 6.0));
    }
    if lower.contains("http://") || lower.contains("https://") || lower.contains("www.") {
        r.push(("fetch_webpage", 5.0));
    }
    for (ext, tool) in [
        (".pdf", "pdf_to_text"),
        (".docx", "doc_to_text"),
        (".doc", "doc_to_text"),
        (".xlsx", "excel_to_text"),
        (".xls", "excel_to_text"),
        (".csv", "read_text_file"),
        (".txt", "read_text_file"),
        (".md", "read_text_file"),
        (".json", "read_text_file"),
        (".png", "image_to_text"),
        (".jpg", "image_to_text"),
    ] {
        if lower.contains(ext) {
            r.push((tool, 6.0));
        }
    }
    if lower.contains("attached file") {
        r.push(("file_info", 1.0));
    }
    for w in [
        "latest", "today", "news", "current", "recent", "price of", "who won", "2025", "2026",
    ] {
        if lower.contains(w) {
            r.push(("web_research", 2.5));
            break;
        }
    }
    r
}

/// Up to `max` relevant tools for `query`, best first. Weak matches are dropped: a message that
/// needs no tools shouldn't pay for their definitions.
pub fn select(query: &str, max: usize) -> Vec<&'static Tool> {
    let all = catalog::all();
    let s = scores(query);
    let mut idx: Vec<usize> = (0..all.len())
        .filter(|&i| all[i].name != catalog::FIND_TOOLS)
        .collect();
    idx.sort_by(|a, b| s[*b].total_cmp(&s[*a]));
    let top = idx.first().map(|&i| s[i]).unwrap_or(0.0);
    let floor = (top * 0.4).max(2.5);
    idx.into_iter()
        .take_while(|&i| s[i] >= floor)
        .take(max)
        .map(|i| &all[i])
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names(q: &str) -> Vec<&'static str> {
        select(q, 6).iter().map(|t| t.name).collect()
    }

    #[test]
    fn picks_relevant_tools() {
        assert_eq!(names("what is 17 * 23 + 4?").first(), Some(&"calculate"));
        assert!(names("solve x^2 - 5x + 6 = 0 quadratic").contains(&"solve_quadratic"));
        assert!(names("what time is it in Tokyo right now").contains(&"get_current_datetime"));
        assert!(names("convert 72 fahrenheit to celsius").contains(&"convert_units"));
        assert!(names("summarize C:\\Users\\me\\Documents\\report.pdf").contains(&"pdf_to_text"));
        assert!(names("molar mass of C6H12O6").contains(&"molar_mass"));
        assert!(
            names("search the web for the latest rust release")
                .iter()
                .any(|n| n.starts_with("web_"))
        );
    }

    #[test]
    fn chit_chat_needs_no_tools() {
        assert!(names("hi, how are you?").is_empty());
        assert!(names("write me a short poem about autumn").len() <= 1);
    }
}
