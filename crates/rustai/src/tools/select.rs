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

const WRITE_TEXT_FILE: &str = "write_text_file";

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
    let rules = rules(query);
    // "write" alone ("write me a poem") is not a request for a file: the generic file writer
    // and editor only come along when the message names a file (see `rules`) or with other
    // file/coding tools (see `select`).
    if !rules.iter().any(|(n, _)| *n == WRITE_TEXT_FILE) {
        for name in [WRITE_TEXT_FILE, EDIT_FILE] {
            if let Some(i) = catalog::all().iter().position(|t| t.name == name) {
                out[i] = 0.0;
            }
        }
    }
    for (name, boost) in rules {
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
    // "create a file", "save it to notes.md", "write this to a file": a write is asked for.
    let wants_write = [
        "write", "create", "save", "make", "generate", "put", "store", "export", "fix", "edit",
        "update", "change", "modify", "correct", "repair", "rewrite", "refactor", "append",
    ]
    .iter()
    .any(|w| lower.contains(w));
    let names_file = lower.contains("file")
        || lower.contains("save it")
        || lower.contains("save this")
        || names_text_file(&lower)
        || [
            "script",
            "program",
            "source code",
            "class",
            "module",
            "makefile",
            "dockerfile",
        ]
        .iter()
        .any(|w| lower.contains(w));
    if wants_write && names_file {
        r.push((WRITE_TEXT_FILE, 6.0));
    } else if names_text_file(&lower) {
        // "explain src/main.rs", "what does Main.java do": read it.
        r.push(("read_file", 6.0));
    }
    // "write a script and run it", "compile and test", "mvn test": run it.
    let wants_run = [
        "run ", "run it", "execute", "compile", "build", "test", "debug", "verify", "check it",
        "works", "mvn", "maven", "gradle", "javac", "pytest", "npm ", "cargo ",
    ]
    .iter()
    .any(|w| lower.contains(w));
    let about_code = names_file
        || [
            "code",
            "java",
            "python",
            "rust",
            "golang",
            "c++",
            "javascript",
            "typescript",
            "node",
        ]
        .iter()
        .any(|w| lower.contains(w));
    if wants_run && about_code {
        r.push(("run_command", 6.0));
    }
    // The project folder as a whole: "read the files in this folder", "where is X used".
    if [
        "this folder",
        "current folder",
        "project",
        "codebase",
        "code base",
        "sub folder",
        "subfolder",
        "repo",
        "all the files",
        "all files",
        "every file",
    ]
    .iter()
    .any(|w| lower.contains(w))
    {
        r.push(("read_files", 4.0));
        r.push(("list_directory", 3.0));
        r.push(("search_files", 3.0));
        r.push(("find_files", 3.0));
    }
    // "find the pom.xml", "where is package.json", "locate the Dockerfile": find it by name.
    if ["find ", "locate", "where is", "where's", "which folder"]
        .iter()
        .any(|w| lower.contains(w))
        && (names_file || names_text_file(&lower))
    {
        r.push(("find_files", 5.0));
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

/// Extensions of plain-text files `write_text_file` is meant for: notes, data, config, code.
const TEXT_EXTS: &[&str] = &[
    "txt", "md", "csv", "tsv", "json", "jsonl", "xml", "yaml", "yml", "toml", "ini", "cfg", "conf",
    "log", "html", "htm", "css", "scss", "svg", "sql", "py", "rs", "js", "mjs", "ts", "tsx", "jsx",
    "java", "kt", "kts", "scala", "groovy", "gradle", "c", "h", "cpp", "cc", "cxx", "hpp", "hh",
    "cs", "fs", "vb", "go", "rb", "php", "pl", "lua", "r", "swift", "m", "dart", "sh", "bash",
    "zsh", "ps1", "bat", "cmd", "vue", "svelte", "tex", "proto", "graphql",
];

/// Whether `lower` names a file such as `Main.java` or `src/app.py` with a text extension.
fn names_text_file(lower: &str) -> bool {
    lower
        .split(|c: char| c.is_whitespace() || "\"'`,;:()[]{}<>".contains(c))
        .filter_map(|w| w.trim_end_matches(['.', '?', '!']).rsplit_once('.'))
        .any(|(stem, ext)| !stem.is_empty() && TEXT_EXTS.contains(&ext))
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
    let mut picked: Vec<&'static Tool> = idx
        .into_iter()
        .take_while(|&i| s[i] >= floor)
        .take(max)
        .map(|i| &all[i])
        .collect();
    // Work on files or code needs the whole kit: a model handed read_files and run_command but
    // no writer finds the bug and then can't save the fix ("fix the html page" names no file
    // and says no "write", so write_text_file wouldn't be picked on its own).
    if picked.iter().any(|t| CODING_KIT.contains(&t.name)) {
        for name in [READ_FILE, EDIT_FILE, WRITE_TEXT_FILE] {
            if !picked.iter().any(|t| t.name == name)
                && let Some(t) = catalog::get(name)
            {
                picked.push(t);
            }
        }
    }
    picked
}

const READ_FILE: &str = "read_file";

/// Tools whose presence means the request is about files or code in the project.
const CODING_KIT: &[&str] = &[
    "run_command",
    READ_FILE,
    "read_files",
    "read_text_file",
    "search_files",
    "find_files",
    "list_directory",
    WRITE_TEXT_FILE,
    EDIT_FILE,
];

const EDIT_FILE: &str = "edit_file";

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
    fn file_writes() {
        assert!(
            names("create a file called notes.md with a todo list").contains(&"write_text_file")
        );
        assert!(
            names("write a python script that renames photos and save it to a file")
                .contains(&"write_text_file")
        );
        assert!(names("make me a hello.py").contains(&"write_text_file"));
        for q in [
            "create Main.java that prints hello",
            "write a C program in src/main.c",
            "generate a bash script to back up my photos",
            "create a Makefile for this project",
        ] {
            assert!(names(q).contains(&"write_text_file"), "{q}");
        }
        assert!(!names("write me a short poem about autumn").contains(&"write_text_file"));
        assert!(names("explain what src/app.py does").contains(&"read_file"));
        let n = names("write a python script that sorts a list and run it to test it");
        assert!(
            n.contains(&"write_text_file") && n.contains(&"run_command"),
            "{n:?}"
        );
        assert!(names("compile Main.java and run the tests with maven").contains(&"run_command"));
        assert!(!names("what is the capital of France").contains(&"run_command"));
        assert!(
            names("read all the files in this folder and summarize them").contains(&"read_files")
        );
        assert!(names("find where parse_config is used in the project").contains(&"search_files"));
        assert!(!names("what is 3.5 times 2").contains(&"write_text_file"));
        // Code/file work always gets a reader and a writer, even when no file is named.
        for q in [
            "the html page in this project is broken, the closing tags are missing",
            "fix index.html",
            "compile it with maven and fix the errors",
            "find the pom.xml and add junit to it",
        ] {
            let n = names(q);
            assert!(
                n.contains(&"write_text_file")
                    && n.contains(&"read_file")
                    && n.contains(&"edit_file"),
                "{q}: {n:?}"
            );
        }
    }

    #[test]
    fn chit_chat_needs_no_tools() {
        assert!(names("hi, how are you?").is_empty());
        let n = names("write me a short poem about autumn");
        assert!(n.len() <= 1, "{n:?}");
    }
}
