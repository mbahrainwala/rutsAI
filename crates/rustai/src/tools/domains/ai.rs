//! LLM-workflow helpers: token estimates, chunking, keywords, similarity, language detection,
//! extractive summaries, vectors, prompt templates (AiTextTool + EmbeddingTool + PromptTool).

use std::collections::{HashMap, HashSet};

use anyhow::{Result, anyhow, bail};
use serde_json::{Value, json};

use super::data::{parse_json, schema};
use super::util::{clip, heading};
use crate::tools::{Access, Args, Ctx, Tool, Ty, fmt_sig, opt, req};

const STOP_EN: &[&str] = &[
    "the",
    "a",
    "an",
    "and",
    "or",
    "but",
    "if",
    "then",
    "else",
    "when",
    "at",
    "by",
    "for",
    "with",
    "about",
    "against",
    "between",
    "into",
    "through",
    "during",
    "before",
    "after",
    "above",
    "below",
    "to",
    "from",
    "up",
    "down",
    "in",
    "out",
    "on",
    "off",
    "over",
    "under",
    "again",
    "further",
    "once",
    "is",
    "am",
    "are",
    "was",
    "were",
    "be",
    "been",
    "being",
    "have",
    "has",
    "had",
    "having",
    "do",
    "does",
    "did",
    "doing",
    "this",
    "that",
    "these",
    "those",
    "i",
    "me",
    "my",
    "myself",
    "we",
    "our",
    "ours",
    "ourselves",
    "you",
    "your",
    "yours",
    "yourself",
    "he",
    "him",
    "his",
    "himself",
    "she",
    "her",
    "hers",
    "herself",
    "it",
    "its",
    "itself",
    "they",
    "them",
    "their",
    "theirs",
    "themselves",
    "what",
    "which",
    "who",
    "whom",
    "whose",
    "of",
    "as",
    "not",
    "no",
    "nor",
    "so",
    "than",
    "too",
    "very",
    "can",
    "will",
    "just",
    "should",
    "now",
    "also",
    "any",
    "all",
    "some",
    "such",
    "only",
    "own",
    "same",
    "there",
    "here",
    "would",
    "could",
    "may",
    "might",
    "must",
    "shall",
    "one",
    "two",
    "how",
    "why",
    "where",
    "each",
    "more",
    "most",
    "other",
    "many",
    "much",
    "well",
    "even",
    "like",
    "get",
    "got",
    "make",
    "made",
    "use",
    "used",
];

/// Words: letters/digits with inner apostrophes.
pub fn tokens(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let ch: Vec<char> = s.chars().collect();
    for (i, &c) in ch.iter().enumerate() {
        if c.is_alphanumeric()
            || ((c == '\'' || c == '’')
                && !cur.is_empty()
                && ch.get(i + 1).is_some_and(|n| n.is_alphanumeric()))
        {
            cur.push(c);
        } else if !cur.is_empty() {
            out.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

fn content_words(s: &str, min_len: usize) -> Vec<String> {
    tokens(&s.to_lowercase())
        .into_iter()
        .filter(|w| {
            w.chars().count() >= min_len
                && !STOP_EN.contains(&w.as_str())
                && !w.chars().all(|c| c.is_ascii_digit())
        })
        .collect()
}

/// Sentence split on . ! ? followed by whitespace + capital/quote, keeping common abbreviations together.
pub fn sentences(text: &str) -> Vec<String> {
    let abbrev = [
        "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc", "e.g", "i.e", "inc", "ltd",
        "fig", "no",
    ];
    let ch: Vec<char> = text.trim().chars().collect();
    let mut out = Vec::new();
    let mut start = 0;
    let mut i = 0;
    while i < ch.len() {
        if ".!?".contains(ch[i]) {
            let mut j = i + 1;
            while j < ch.len() && "\"')]”’".contains(ch[j]) {
                j += 1;
            }
            let ws = j < ch.len() && ch[j].is_whitespace();
            let mut k = j;
            while k < ch.len() && ch[k].is_whitespace() {
                k += 1;
            }
            let next_ok = k >= ch.len()
                || ch[k].is_uppercase()
                || "\"'([“‘".contains(ch[k])
                || ch[k].is_numeric();
            let word: String = ch[start..i]
                .iter()
                .rev()
                .take_while(|c| !c.is_whitespace())
                .collect::<String>()
                .chars()
                .rev()
                .collect::<String>()
                .to_lowercase();
            let is_abbrev = ch[i] == '.'
                && (abbrev.contains(&word.as_str())
                    || (word.chars().count() == 1 && word.chars().all(char::is_alphabetic)));
            if (ws || j >= ch.len()) && next_ok && !is_abbrev {
                let s: String = ch[start..j].iter().collect();
                if !s.trim().is_empty() {
                    out.push(s.trim().replace('\n', " "));
                }
                start = k;
                i = k;
                continue;
            }
        } else if ch[i] == '\n' && ch.get(i + 1) == Some(&'\n') {
            let s: String = ch[start..i].iter().collect();
            if !s.trim().is_empty() {
                out.push(s.trim().replace('\n', " "));
            }
            start = i + 2;
        }
        i += 1;
    }
    let tail: String = ch[start.min(ch.len())..].iter().collect();
    if !tail.trim().is_empty() {
        out.push(tail.trim().replace('\n', " "));
    }
    out
}

/// Rough token count: CJK ≈ 1 token/char, other text ≈ chars/ratio, plus punctuation-dense code.
pub fn estimate_tokens(text: &str, chars_per_token: f64) -> usize {
    let mut cjk = 0usize;
    let mut other = 0usize;
    let mut punct = 0usize;
    for c in text.chars() {
        let u = c as u32;
        if (0x3040..=0x30FF).contains(&u)
            || (0x3400..=0x9FFF).contains(&u)
            || (0xAC00..=0xD7AF).contains(&u)
            || (0xF900..=0xFAFF).contains(&u)
        {
            cjk += 1;
        } else if c.is_ascii_punctuation() {
            punct += 1;
        } else {
            other += 1;
        }
    }
    // Punctuation tends to be its own token; letters/space use the family ratio.
    (cjk as f64 * 1.0 + other as f64 / chars_per_token + punct as f64 * 0.7).ceil() as usize
}

pub fn tools() -> Vec<Tool> {
    vec![
        Tool {
            name: "count_tokens",
            group: "ai",
            description: "Estimate LLM token count for text (gpt, claude, llama, qwen, mistral, phi, gemma families); handles CJK and code. Heuristic, ±10–20%.",
            keywords: "count tokens estimate token length context window llm prompt size",
            params: vec![
                req("text", Ty::Str, "the text"),
                opt("model", Ty::Str, "model family (default gpt)"),
            ],
            access: Access::Pure,
            run: count_tokens,
        },
        Tool {
            name: "chunk_text",
            group: "ai",
            description: "Split text into overlapping chunks for embeddings/RAG by words, characters, sentences or estimated tokens; prefers sentence boundaries.",
            keywords: "chunk split text rag embedding overlap chunks segments",
            params: vec![
                req("text", Ty::Str, "the text"),
                req("chunkSize", Ty::Int, "chunk size in the unit"),
                opt(
                    "overlap",
                    Ty::Int,
                    "overlap in the unit (default 10% of size)",
                ),
                opt("unit", Ty::Str, "unit").one_of(&[
                    "words",
                    "characters",
                    "sentences",
                    "tokens",
                ]),
            ],
            access: Access::Pure,
            run: chunk_text,
        },
        Tool {
            name: "extract_keywords",
            group: "ai",
            description: "Extract the most informative keywords and key phrases (bigrams) from text.",
            keywords: "keywords key phrases extract topics tags important words",
            params: vec![
                req("text", Ty::Str, "the text"),
                opt("topN", Ty::Int, "how many (default 10)"),
                opt("minLen", Ty::Int, "minimum word length (default 3)"),
            ],
            access: Access::Pure,
            run: extract_keywords,
        },
        Tool {
            name: "text_similarity",
            group: "ai",
            description: "Similarity of two texts: cosine (TF), jaccard (word sets), levenshtein (edit distance), shingle (character 3-grams), or all.",
            keywords: "text similarity compare similar strings cosine jaccard levenshtein edit distance fuzzy match plagiarism",
            params: vec![
                req("text1", Ty::Str, "first text"),
                req("text2", Ty::Str, "second text"),
                opt("algorithm", Ty::Str, "algorithm (default all)").one_of(&[
                    "cosine",
                    "jaccard",
                    "levenshtein",
                    "shingle",
                    "all",
                ]),
            ],
            access: Access::Pure,
            run: text_similarity,
        },
        Tool {
            name: "detect_language",
            group: "ai",
            description: "Detect the language of text (writing system + stop-word signatures for ~14 Latin-script languages) with confidence.",
            keywords: "detect language identify what language is this text",
            params: vec![req("text", Ty::Str, "the text")],
            access: Access::Pure,
            run: detect_language,
        },
        Tool {
            name: "extract_sentences",
            group: "ai",
            description: "Extractive summary: the N most representative sentences (TextRank-style), in original order.",
            keywords: "summarize extractive summary key sentences tldr shorten",
            params: vec![
                req("text", Ty::Str, "the text"),
                opt("topN", Ty::Int, "sentences to keep (default 5)"),
            ],
            access: Access::Pure,
            run: extract_sentences,
        },
        Tool {
            name: "vector_similarity",
            group: "vectors",
            description: "Similarity/distance between two numeric vectors: cosine, euclidean, manhattan, dot, pearson (or all).",
            keywords: "vector similarity cosine distance euclidean dot product embedding",
            params: vec![
                req("vector1", Ty::Str, "comma-separated numbers"),
                req("vector2", Ty::Str, "comma-separated numbers"),
                opt("method", Ty::Str, "method (default all)").one_of(&[
                    "cosine",
                    "euclidean",
                    "manhattan",
                    "dot",
                    "pearson",
                    "all",
                ]),
            ],
            access: Access::Pure,
            run: vector_similarity,
        },
        Tool {
            name: "vector_normalize",
            group: "vectors",
            description: "Normalize a vector to unit length (L2) and report its norms.",
            keywords: "vector normalize unit length l2 norm magnitude",
            params: vec![req("vector", Ty::Str, "comma-separated numbers")],
            access: Access::Pure,
            run: vector_normalize,
        },
        Tool {
            name: "vector_top_k",
            group: "vectors",
            description: "Rank candidate vectors ('label: 0.1,0.2' per line) by similarity to a query vector; return the top K.",
            keywords: "nearest neighbors top k vector search similar embeddings rank",
            params: vec![
                req("query", Ty::Str, "query vector"),
                req("candidates", Ty::Str, "one per line: 'label: 0.1,0.2,0.3'"),
                opt("k", Ty::Int, "how many (default 5)"),
                opt("metric", Ty::Str, "metric (default cosine)").one_of(&[
                    "cosine",
                    "euclidean",
                    "manhattan",
                    "dot",
                ]),
            ],
            access: Access::Pure,
            run: vector_top_k,
        },
        Tool {
            name: "vector_centroid",
            group: "vectors",
            description: "Centroid (mean) of several vectors, plus each vector's distance to it.",
            keywords: "vector centroid mean average cluster center",
            params: vec![req(
                "vectors",
                Ty::Str,
                "one per line: '0.1,0.2' or 'label: 0.1,0.2'",
            )],
            access: Access::Pure,
            run: vector_centroid,
        },
        Tool {
            name: "prompt_template",
            group: "prompt",
            description: "Render a Mustache-style template: {{var}}, {{var|default}}, sections {{#var}}…{{/var}} (lists repeat, {{.}} = item) and {{^var}}…{{/var}}. Reports missing variables.",
            keywords: "prompt template render mustache variables placeholders fill",
            params: vec![
                req("template", Ty::Str, "template text"),
                req("variables", Ty::Str, "JSON object or 'name=value' lines"),
            ],
            access: Access::Pure,
            run: prompt_template,
        },
        Tool {
            name: "json_to_schema",
            group: "prompt",
            description: "Infer a JSON Schema (2020-12) from example JSON; several examples in an array are merged (optional fields detected).",
            keywords: "json schema infer generate from example structured output",
            params: vec![
                req("json", Ty::Str, "example object, or array of examples"),
                opt("title", Ty::Str, "schema title"),
            ],
            access: Access::Pure,
            run: json_to_schema,
        },
        Tool {
            name: "build_few_shot_prompt",
            group: "prompt",
            description: "Assemble a few-shot prompt from an instruction, input/output examples and a new query.",
            keywords: "few shot prompt examples build prompt engineering",
            params: vec![
                req("instruction", Ty::Str, "task description"),
                req("examplesJson", Ty::Str, "[{\"input\":…,\"output\":…}, …]"),
                req("query", Ty::Str, "the new input"),
                opt("inputLabel", Ty::Str, "default 'Input'"),
                opt("outputLabel", Ty::Str, "default 'Output'"),
            ],
            access: Access::Pure,
            run: few_shot,
        },
        Tool {
            name: "fit_to_context",
            group: "prompt",
            description: "Trim a chat message list to a token budget: keep system messages and the newest messages that fit.",
            keywords: "fit context window trim messages token budget conversation history truncate",
            params: vec![
                req(
                    "messagesJson",
                    Ty::Str,
                    "[{\"role\":…,\"content\":…}, …] oldest first",
                ),
                req("budget", Ty::Int, "token budget"),
                opt(
                    "minKeep",
                    Ty::Int,
                    "newest messages always kept (default 2)",
                ),
            ],
            access: Access::Pure,
            run: fit_to_context,
        },
    ]
}

fn family_ratio(model: &str) -> (&'static str, f64) {
    let m = model.to_lowercase();
    match () {
        _ if m.contains("claude") => ("claude", 3.5),
        _ if m.contains("llama") => ("llama 3", 4.1),
        _ if m.contains("qwen") => ("qwen", 4.0),
        _ if m.contains("mistral") || m.contains("mixtral") => ("mistral", 3.7),
        _ if m.contains("phi") => ("phi", 3.9),
        _ if m.contains("gemma") => ("gemma", 4.2),
        _ if m.contains("deepseek") => ("deepseek", 3.9),
        _ => ("gpt (o200k)", 4.2),
    }
}

fn count_tokens(_: &Ctx, a: &Args) -> Result<String> {
    let text = a.str("text")?;
    let (fam, ratio) = family_ratio(&a.opt_str("model").unwrap_or_default());
    let est = estimate_tokens(&text, ratio);
    let words = tokens(&text).len();
    Ok(format!(
        "{}Model family: {fam}\nCharacters: {}\nWords: {words}\nEstimated tokens: ~{est} (range {}–{})\n\nFits in: 4K {} · 8K {} · 32K {} · 128K {}\nNote: heuristic; exact counts need the model's own tokenizer.",
        heading("Token Estimate"),
        text.chars().count(),
        (est as f64 * 0.85) as usize,
        (est as f64 * 1.15).ceil() as usize,
        if est <= 4096 { "yes" } else { "no" },
        if est <= 8192 { "yes" } else { "no" },
        if est <= 32768 { "yes" } else { "no" },
        if est <= 131072 { "yes" } else { "no" },
    ))
}

fn chunk_text(_: &Ctx, a: &Args) -> Result<String> {
    let text = a.str("text")?;
    let size = a.i64("chunkSize")?;
    if size < 1 {
        bail!("chunkSize must be at least 1");
    }
    let size = size as usize;
    let overlap = a
        .opt_i64("overlap")?
        .map(|o| o.max(0) as usize)
        .unwrap_or(size / 10);
    if overlap >= size {
        bail!("overlap must be smaller than chunkSize");
    }
    let unit = a
        .opt_str("unit")
        .unwrap_or_else(|| "words".into())
        .to_lowercase();
    // Units are measured over sentence-aware pieces: whole sentences are packed into a chunk
    // until it would exceed `size`; long sentences are split by words.
    let measure = |s: &str| -> usize {
        match unit.as_str() {
            "characters" | "chars" => s.chars().count(),
            "tokens" => estimate_tokens(s, 4.0),
            "sentences" => 1,
            _ => s.split_whitespace().count(),
        }
    };
    let mut pieces: Vec<String> = Vec::new();
    for s in sentences(&text) {
        if measure(&s) <= size || unit == "sentences" {
            pieces.push(s);
        } else {
            // Split an over-long sentence into word runs.
            let mut cur = String::new();
            for w in s.split_whitespace() {
                let cand = if cur.is_empty() {
                    w.to_string()
                } else {
                    format!("{cur} {w}")
                };
                if measure(&cand) > size && !cur.is_empty() {
                    pieces.push(std::mem::take(&mut cur));
                    cur = w.to_string();
                } else {
                    cur = cand;
                }
            }
            if !cur.is_empty() {
                pieces.push(cur);
            }
        }
    }
    let mut chunks: Vec<String> = Vec::new();
    let mut i = 0;
    while i < pieces.len() {
        let mut j = i;
        let mut total = 0;
        while j < pieces.len() && (j == i || total + measure(&pieces[j]) <= size) {
            total += measure(&pieces[j]);
            j += 1;
        }
        chunks.push(pieces[i..j].join(" "));
        if j >= pieces.len() {
            break;
        }
        // Step back to create the overlap, without stalling.
        let mut back = j;
        let mut ov = 0;
        while back > i + 1 && ov + measure(&pieces[back - 1]) <= overlap {
            back -= 1;
            ov += measure(&pieces[back]);
        }
        i = back;
        if chunks.len() > 2000 {
            bail!("more than 2,000 chunks; use a larger chunkSize");
        }
    }
    let mut s = heading("Text Chunks")
        + &format!(
            "Unit: {unit}, size {size}, overlap {overlap} → {} chunk(s)\n",
            chunks.len()
        );
    for (n, c) in chunks.iter().enumerate() {
        s += &format!("\n--- chunk {} ({} {unit}) ---\n{}\n", n + 1, measure(c), c);
    }
    Ok(clip(s.trim_end(), 60_000))
}

fn extract_keywords(_: &Ctx, a: &Args) -> Result<String> {
    let text = a.str("text")?;
    let top = a.opt_i64("topN")?.unwrap_or(10).clamp(1, 100) as usize;
    let min = a.opt_i64("minLen")?.unwrap_or(3).max(1) as usize;
    let sents = sentences(&text);
    let mut tf: HashMap<String, f64> = HashMap::new();
    let mut df: HashMap<String, usize> = HashMap::new();
    let mut bigrams: HashMap<String, usize> = HashMap::new();
    for s in &sents {
        let ws = content_words(s, min);
        for w in &ws {
            *tf.entry(w.clone()).or_default() += 1.0;
        }
        for w in ws.iter().collect::<HashSet<_>>() {
            *df.entry(w.clone()).or_default() += 1;
        }
        // Adjacent content words in the original order form candidate phrases.
        let all = tokens(&s.to_lowercase());
        for p in all.windows(2) {
            if p.iter().all(|w| {
                w.chars().count() >= min
                    && !STOP_EN.contains(&w.as_str())
                    && !w.chars().all(|c| c.is_ascii_digit())
            }) {
                *bigrams.entry(p.join(" ")).or_default() += 1;
            }
        }
    }
    let n = sents.len().max(1) as f64;
    // TF weighted by spread across sentences (rewards terms that recur through the text).
    let mut scored: Vec<(String, f64, usize)> = tf
        .iter()
        .map(|(w, f)| {
            (
                w.clone(),
                f * (1.0 + (df[w] as f64 / n)).ln().max(0.1) * (w.chars().count() as f64).ln(),
                *f as usize,
            )
        })
        .collect();
    scored.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    let mut phrases: Vec<_> = bigrams.into_iter().filter(|(_, c)| *c >= 2).collect();
    phrases.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    let mut s = heading("Keywords");
    for (i, (w, _, f)) in scored.iter().take(top).enumerate() {
        s += &format!("{:>2}. {w} ({f}×)\n", i + 1);
    }
    if !phrases.is_empty() {
        s += &format!(
            "\nKey phrases: {}",
            phrases
                .iter()
                .take(top.min(8))
                .map(|(p, c)| format!("{p} ({c}×)"))
                .collect::<Vec<_>>()
                .join(", ")
        );
    }
    Ok(s.trim_end().to_string())
}

pub fn levenshtein(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    for i in 1..=a.len() {
        let mut cur = vec![i; b.len() + 1];
        for j in 1..=b.len() {
            cur[j] = (prev[j] + 1)
                .min(cur[j - 1] + 1)
                .min(prev[j - 1] + usize::from(a[i - 1] != b[j - 1]));
        }
        prev = cur;
    }
    prev[b.len()]
}

fn text_similarity(_: &Ctx, a: &Args) -> Result<String> {
    let (t1, t2) = (a.str("text1")?, a.str("text2")?);
    let algo = a
        .opt_str("algorithm")
        .unwrap_or_else(|| "all".into())
        .to_lowercase();
    let w1 = tokens(&t1.to_lowercase());
    let w2 = tokens(&t2.to_lowercase());
    let mut out = heading("Text Similarity");
    let want = |n: &str| algo == "all" || algo == n;
    if want("cosine") {
        let mut f1: HashMap<&str, f64> = HashMap::new();
        let mut f2: HashMap<&str, f64> = HashMap::new();
        w1.iter().for_each(|w| *f1.entry(w).or_default() += 1.0);
        w2.iter().for_each(|w| *f2.entry(w).or_default() += 1.0);
        let dot: f64 = f1.iter().map(|(k, v)| v * f2.get(k).unwrap_or(&0.0)).sum();
        let n = f1.values().map(|v| v * v).sum::<f64>().sqrt()
            * f2.values().map(|v| v * v).sum::<f64>().sqrt();
        out += &format!(
            "Cosine (word frequency): {:.4}\n",
            if n == 0.0 { 0.0 } else { dot / n }
        );
    }
    if want("jaccard") {
        let s1: HashSet<&String> = w1.iter().collect();
        let s2: HashSet<&String> = w2.iter().collect();
        let u = s1.union(&s2).count();
        out += &format!(
            "Jaccard (word sets): {:.4} ({} shared of {u} distinct words)\n",
            if u == 0 {
                1.0
            } else {
                s1.intersection(&s2).count() as f64 / u as f64
            },
            s1.intersection(&s2).count()
        );
    }
    if want("levenshtein") {
        if t1.chars().count() * t2.chars().count() > 25_000_000 {
            out += "Levenshtein: skipped (texts too long)\n";
        } else {
            let d = levenshtein(&t1, &t2);
            let m = t1.chars().count().max(t2.chars().count()).max(1);
            out += &format!(
                "Levenshtein: {d} edits (similarity {:.4})\n",
                1.0 - d as f64 / m as f64
            );
        }
    }
    if want("shingle") {
        let sh = |t: &str| -> HashSet<String> {
            let c: Vec<char> = t
                .to_lowercase()
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ")
                .chars()
                .collect();
            c.windows(3).map(|w| w.iter().collect()).collect()
        };
        let (a1, a2) = (sh(&t1), sh(&t2));
        let u = a1.union(&a2).count();
        out += &format!(
            "Shingle (char 3-gram Jaccard): {:.4}\n",
            if u == 0 {
                1.0
            } else {
                a1.intersection(&a2).count() as f64 / u as f64
            }
        );
    }
    out += "\n(1.0 = identical, 0.0 = nothing in common)";
    Ok(out)
}

const LANGS: &[(&str, &[&str])] = &[
    (
        "English",
        &[
            "the", "and", "of", "to", "in", "is", "that", "it", "for", "with", "as", "on", "be",
            "by", "this", "are", "was", "you", "have", "not",
        ],
    ),
    (
        "Spanish",
        &[
            "el", "la", "de", "que", "y", "en", "los", "las", "un", "una", "es", "por", "con",
            "para", "del", "se", "no", "lo", "como", "más",
        ],
    ),
    (
        "French",
        &[
            "le", "la", "de", "et", "les", "des", "un", "une", "est", "que", "pour", "dans", "sur",
            "avec", "ce", "du", "pas", "il", "je", "au",
        ],
    ),
    (
        "German",
        &[
            "der", "die", "das", "und", "ist", "den", "von", "zu", "mit", "ein", "eine", "auf",
            "im", "für", "auch", "dem", "nicht", "ich", "sie", "es",
        ],
    ),
    (
        "Italian",
        &[
            "il", "di", "e", "che", "è", "un", "una", "per", "con", "del", "della", "sono", "non",
            "gli", "alla", "le", "lo", "si", "ma", "anche",
        ],
    ),
    (
        "Portuguese",
        &[
            "o", "de", "que", "e", "do", "da", "em", "um", "para", "com", "não", "uma", "os", "no",
            "se", "na", "por", "mais", "as", "você",
        ],
    ),
    (
        "Dutch",
        &[
            "de", "het", "een", "van", "en", "is", "in", "op", "dat", "met", "voor", "te", "zijn",
            "aan", "door", "niet", "ik", "je", "ook", "maar",
        ],
    ),
    (
        "Swedish",
        &[
            "och", "att", "det", "som", "en", "på", "är", "av", "för", "med", "till", "den", "har",
            "inte", "om", "ett", "jag", "var", "men", "så",
        ],
    ),
    (
        "Danish/Norwegian",
        &[
            "og", "i", "at", "det", "en", "til", "er", "som", "på", "de", "med", "han", "af",
            "for", "ikke", "der", "var", "jeg", "et", "har",
        ],
    ),
    (
        "Polish",
        &[
            "i", "w", "nie", "na", "się", "z", "jest", "do", "że", "to", "jak", "ale", "co", "o",
            "od", "po", "tak", "są", "dla", "czy",
        ],
    ),
    (
        "Turkish",
        &[
            "ve", "bir", "bu", "da", "de", "için", "ile", "çok", "ne", "daha", "gibi", "olarak",
            "var", "ama", "en", "değil", "o", "mi", "kadar", "sonra",
        ],
    ),
    (
        "Indonesian/Malay",
        &[
            "yang", "dan", "di", "ini", "itu", "dengan", "untuk", "tidak", "dari", "dalam", "akan",
            "pada", "juga", "ke", "ada", "saya", "bisa", "kami", "atau", "oleh",
        ],
    ),
    (
        "Romanian",
        &[
            "și", "în", "de", "la", "cu", "nu", "pe", "o", "un", "care", "este", "să", "mai",
            "din", "pentru", "ce", "se", "sunt", "a", "fost",
        ],
    ),
    (
        "Vietnamese",
        &[
            "và", "của", "là", "có", "không", "được", "cho", "này", "các", "những", "một", "trong",
            "với", "người", "đã", "để", "khi", "từ", "như", "cũng",
        ],
    ),
];

fn detect_language(_: &Ctx, a: &Args) -> Result<String> {
    let text = a.str("text")?;
    // Writing systems first.
    let mut scripts: HashMap<&str, usize> = HashMap::new();
    let mut letters = 0;
    for c in text.chars().filter(|c| c.is_alphabetic()) {
        letters += 1;
        let u = c as u32;
        let s = match u {
            0x0400..=0x04FF => "Cyrillic (Russian/Ukrainian/Bulgarian/Serbian…)",
            0x0370..=0x03FF => "Greek",
            0x0590..=0x05FF => "Hebrew",
            0x0600..=0x06FF | 0x0750..=0x077F => "Arabic script (Arabic/Persian/Urdu)",
            0x0900..=0x097F => "Devanagari (Hindi/Marathi/Nepali)",
            0x0980..=0x09FF => "Bengali",
            0x0A00..=0x0A7F => "Gurmukhi (Punjabi)",
            0x0B80..=0x0BFF => "Tamil",
            0x0C00..=0x0C7F => "Telugu",
            0x0E00..=0x0E7F => "Thai",
            0x3040..=0x30FF => "Japanese (kana)",
            0xAC00..=0xD7AF | 0x1100..=0x11FF => "Korean (Hangul)",
            0x4E00..=0x9FFF | 0x3400..=0x4DBF => "Chinese characters (Han)",
            _ => "Latin",
        };
        *scripts.entry(s).or_default() += 1;
    }
    if letters == 0 {
        bail!("no letters to analyse");
    }
    let mut sc: Vec<_> = scripts.into_iter().collect();
    sc.sort_by_key(|x| std::cmp::Reverse(x.1));
    let (script, count) = sc[0];
    let mut out = heading("Language Detection");
    if script != "Latin" {
        // Kana anywhere means Japanese even if Han dominates.
        let lang = if sc.iter().any(|(s, _)| s.starts_with("Japanese")) {
            "Japanese (kana + kanji)"
        } else {
            script
        };
        out += &format!(
            "Language: {lang}\nConfidence: {:.0}% of letters in this script",
            count as f64 / letters as f64 * 100.0
        );
        if script.starts_with("Cyrillic") {
            let t = text.to_lowercase();
            let hint = if t.contains(['ї', 'є', 'і']) {
                "Ukrainian (ї/є/і present)"
            } else if t.contains(['ы', 'э', 'ё']) {
                "Russian (ы/э/ё present)"
            } else if t.contains(['ђ', 'ћ', 'џ', 'љ', 'њ']) {
                "Serbian"
            } else {
                "Russian or Bulgarian"
            };
            out += &format!("\nMost likely: {hint}");
        }
        return Ok(out);
    }
    let ws: Vec<String> = tokens(&text.to_lowercase());
    let total = ws.len().max(1) as f64;
    let mut scores: Vec<(&str, f64)> = LANGS
        .iter()
        .map(|(l, m)| {
            (
                *l,
                ws.iter().filter(|w| m.contains(&w.as_str())).count() as f64 / total,
            )
        })
        .collect();
    scores.sort_by(|a, b| b.1.total_cmp(&a.1));
    if scores[0].1 == 0.0 {
        out += "Language: unknown Latin-script language (no common words matched)";
        return Ok(out);
    }
    let conf = if scores.len() > 1 && scores[0].1 > 0.0 {
        (scores[0].1 - scores[1].1) / scores[0].1
    } else {
        1.0
    };
    let level = if ws.len() < 5 {
        "low (very short text)"
    } else if conf > 0.4 {
        "high"
    } else if conf > 0.15 {
        "medium"
    } else {
        "low"
    };
    out += &format!(
        "Language: {}\nConfidence: {level}\n\nScores (share of words that are common function words):\n",
        scores[0].0
    );
    for (l, s) in scores.iter().take(4).filter(|x| x.1 > 0.0) {
        out += &format!("  {l}: {:.1}%\n", s * 100.0);
    }
    Ok(out.trim_end().to_string())
}

fn extract_sentences(_: &Ctx, a: &Args) -> Result<String> {
    let text = a.str("text")?;
    let n = a.opt_i64("topN")?.unwrap_or(5).max(1) as usize;
    let sents = sentences(&text);
    if sents.len() <= n {
        return Ok(heading(&format!("All {} sentence(s)", sents.len())) + &sents.join(" "));
    }
    let bags: Vec<HashSet<String>> = sents
        .iter()
        .map(|s| content_words(s, 3).into_iter().collect())
        .collect();
    // TextRank: sentence graph weighted by normalized word overlap, PageRank iterations.
    let k = sents.len();
    let mut w = vec![vec![0.0; k]; k];
    for i in 0..k {
        for j in i + 1..k {
            let (a, b) = (&bags[i], &bags[j]);
            if a.len() < 2 || b.len() < 2 {
                continue;
            }
            let o = a.intersection(b).count() as f64;
            let v = o / ((a.len() as f64).ln() + (b.len() as f64).ln());
            w[i][j] = v;
            w[j][i] = v;
        }
    }
    let sums: Vec<f64> = w.iter().map(|r| r.iter().sum()).collect();
    let mut score = vec![1.0; k];
    for _ in 0..30 {
        score = (0..k)
            .map(|i| {
                0.15 + 0.85
                    * (0..k)
                        .filter(|j| sums[*j] > 0.0)
                        .map(|j| w[j][i] / sums[j] * score[j])
                        .sum::<f64>()
            })
            .collect();
    }
    let mut idx: Vec<usize> = (0..k).collect();
    idx.sort_by(|a, b| score[*b].total_cmp(&score[*a]));
    let mut keep: Vec<usize> = idx.into_iter().take(n).collect();
    keep.sort();
    let summary: Vec<&str> = keep.iter().map(|i| sents[*i].as_str()).collect();
    let orig = text.split_whitespace().count();
    let now = summary
        .iter()
        .map(|s| s.split_whitespace().count())
        .sum::<usize>();
    Ok(format!(
        "{}{}\n\n({n} of {k} sentences; {now} of {orig} words)",
        heading("Key Sentences"),
        summary.join(" ")
    ))
}

// ── Vectors ─────────────────────────────────────────────────────────────────

pub fn parse_vec(s: &str) -> Result<Vec<f64>> {
    let t = s.trim().trim_start_matches('[').trim_end_matches(']');
    let v: Result<Vec<f64>> = t
        .split([',', ' ', ';', '\t'])
        .filter(|x| !x.trim().is_empty())
        .map(|x| {
            x.trim()
                .parse::<f64>()
                .map_err(|_| anyhow!("'{x}' is not a number"))
        })
        .collect();
    let v = v?;
    if v.is_empty() {
        bail!("empty vector");
    }
    Ok(v)
}

fn labeled(line: &str, n: usize) -> Result<(String, Vec<f64>)> {
    match line.split_once(':') {
        Some((l, v)) if !l.trim().is_empty() && l.trim().parse::<f64>().is_err() => {
            Ok((l.trim().to_string(), parse_vec(v)?))
        }
        _ => Ok((format!("#{n}"), parse_vec(line)?)),
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn norm(a: &[f64]) -> f64 {
    dot(a, a).sqrt()
}

fn metric(m: &str, a: &[f64], b: &[f64]) -> Result<f64> {
    if a.len() != b.len() {
        bail!("dimension mismatch: {} vs {}", a.len(), b.len());
    }
    Ok(match m {
        "cosine" => {
            let n = norm(a) * norm(b);
            if n == 0.0 {
                bail!("cosine is undefined for a zero vector");
            }
            dot(a, b) / n
        }
        "euclidean" => a
            .iter()
            .zip(b)
            .map(|(x, y)| (x - y).powi(2))
            .sum::<f64>()
            .sqrt(),
        "manhattan" => a.iter().zip(b).map(|(x, y)| (x - y).abs()).sum(),
        "dot" => dot(a, b),
        "pearson" => {
            let n = a.len() as f64;
            let (ma, mb) = (a.iter().sum::<f64>() / n, b.iter().sum::<f64>() / n);
            let ca: Vec<f64> = a.iter().map(|x| x - ma).collect();
            let cb: Vec<f64> = b.iter().map(|x| x - mb).collect();
            let d = norm(&ca) * norm(&cb);
            if d == 0.0 {
                bail!("pearson is undefined for a constant vector");
            }
            dot(&ca, &cb) / d
        }
        _ => bail!("unknown metric '{m}'"),
    })
}

fn vector_similarity(_: &Ctx, a: &Args) -> Result<String> {
    let v1 = parse_vec(&a.str("vector1")?)?;
    let v2 = parse_vec(&a.str("vector2")?)?;
    let m = a
        .opt_str("method")
        .unwrap_or_else(|| "all".into())
        .to_lowercase();
    let ms: Vec<&str> = if m == "all" {
        vec!["cosine", "euclidean", "manhattan", "dot", "pearson"]
    } else {
        vec![m.as_str()]
    };
    let mut s = heading("Vector Similarity") + &format!("Dimensions: {}\n", v1.len());
    for name in ms {
        match metric(name, &v1, &v2) {
            Ok(x) => s += &format!("{name}: {}\n", fmt_sig(x, 8)),
            Err(e) => s += &format!("{name}: {e}\n"),
        }
    }
    if v1.len() != v2.len() {
        bail!("dimension mismatch: {} vs {}", v1.len(), v2.len());
    }
    Ok(s.trim_end().to_string())
}

fn vector_normalize(_: &Ctx, a: &Args) -> Result<String> {
    let v = parse_vec(&a.str("vector")?)?;
    let n = norm(&v);
    if n == 0.0 {
        bail!("cannot normalize a zero vector");
    }
    let u: Vec<String> = v.iter().map(|x| fmt_sig(x / n, 8)).collect();
    Ok(format!(
        "{}Dimensions: {}\nL2 norm: {}\nL1 norm: {}\nMax norm: {}\n\nUnit vector:\n[{}]",
        heading("Vector Normalize"),
        v.len(),
        fmt_sig(n, 10),
        fmt_sig(v.iter().map(|x| x.abs()).sum(), 10),
        fmt_sig(v.iter().fold(0.0, |m: f64, x| m.max(x.abs())), 10),
        u.join(", ")
    ))
}

fn vector_top_k(_: &Ctx, a: &Args) -> Result<String> {
    let q = parse_vec(&a.str("query")?)?;
    let k = a.opt_i64("k")?.unwrap_or(5).max(1) as usize;
    let m = a
        .opt_str("metric")
        .unwrap_or_else(|| "cosine".into())
        .to_lowercase();
    let mut scored = Vec::new();
    for (i, line) in a
        .str("candidates")?
        .lines()
        .filter(|l| !l.trim().is_empty())
        .enumerate()
    {
        let (label, v) = labeled(line, i + 1)?;
        scored.push((label, metric(&m, &q, &v)?));
    }
    let higher_better = m == "cosine" || m == "dot";
    scored.sort_by(|a, b| {
        if higher_better {
            b.1.total_cmp(&a.1)
        } else {
            a.1.total_cmp(&b.1)
        }
    });
    let mut s = heading("Top-K Vectors")
        + &format!(
            "Metric: {m} ({} is better), {} candidates\n\n",
            if higher_better { "higher" } else { "lower" },
            scored.len()
        );
    for (i, (l, x)) in scored.iter().take(k).enumerate() {
        s += &format!("{}. {l}: {}\n", i + 1, fmt_sig(*x, 6));
    }
    Ok(s.trim_end().to_string())
}

fn vector_centroid(_: &Ctx, a: &Args) -> Result<String> {
    let vs: Vec<(String, Vec<f64>)> = a
        .str("vectors")?
        .lines()
        .filter(|l| !l.trim().is_empty())
        .enumerate()
        .map(|(i, l)| labeled(l, i + 1))
        .collect::<Result<_>>()?;
    let d = vs.first().ok_or_else(|| anyhow!("no vectors"))?.1.len();
    if vs.iter().any(|v| v.1.len() != d) {
        bail!("all vectors must have {d} dimensions");
    }
    let c: Vec<f64> = (0..d)
        .map(|i| vs.iter().map(|v| v.1[i]).sum::<f64>() / vs.len() as f64)
        .collect();
    let mut s = heading("Vector Centroid")
        + &format!(
            "{} vectors, {d} dimensions\n\nCentroid: [{}]\n\nDistance to centroid (euclidean / cosine sim):\n",
            vs.len(),
            c.iter()
                .map(|x| fmt_sig(*x, 6))
                .collect::<Vec<_>>()
                .join(", ")
        );
    for (l, v) in &vs {
        s += &format!(
            "  {l}: {} / {}\n",
            fmt_sig(metric("euclidean", v, &c)?, 6),
            metric("cosine", v, &c)
                .map(|x| fmt_sig(x, 6))
                .unwrap_or("n/a".into())
        );
    }
    Ok(s.trim_end().to_string())
}

// ── Prompts ─────────────────────────────────────────────────────────────────

fn parse_vars(s: &str) -> Value {
    let t = s.trim();
    if t.starts_with('{')
        && let Ok(v @ Value::Object(_)) = serde_json::from_str::<Value>(t)
    {
        return v;
    }
    let mut m = serde_json::Map::new();
    for l in t.lines() {
        let l = l.trim();
        if l.is_empty() || l.starts_with('#') {
            continue;
        }
        if let Some((k, v)) = l.split_once('=').or_else(|| l.split_once(':')) {
            m.insert(k.trim().to_string(), Value::String(v.trim().to_string()));
        }
    }
    Value::Object(m)
}

fn lookup<'a>(ctx: &[&'a Value], key: &str) -> Option<&'a Value> {
    if key == "." {
        return ctx.last().copied();
    }
    for scope in ctx.iter().rev() {
        let mut cur = Some(*scope);
        for part in key.split('.') {
            cur = cur.and_then(|c| c.get(part));
        }
        if cur.is_some() {
            return cur;
        }
    }
    None
}

fn truthy(v: Option<&Value>) -> bool {
    match v {
        None | Some(Value::Null) | Some(Value::Bool(false)) => false,
        Some(Value::String(s)) => !s.is_empty(),
        Some(Value::Array(a)) => !a.is_empty(),
        _ => true,
    }
}

fn plain(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Null => String::new(),
        other => other.to_string(),
    }
}

/// Mustache subset. Returns rendered text; records filled and missing names.
fn render(
    tpl: &str,
    ctx: &mut Vec<&Value>,
    filled: &mut Vec<String>,
    missing: &mut Vec<String>,
    depth: usize,
) -> Result<String> {
    if depth > 20 {
        bail!("template nesting too deep");
    }
    let mut out = String::new();
    let mut rest = tpl;
    while let Some(i) = rest.find("{{") {
        out += &rest[..i];
        let after = &rest[i + 2..];
        let j = after.find("}}").ok_or_else(|| anyhow!("unclosed '{{{{'"))?;
        let tag = after[..j].trim();
        rest = &after[j + 2..];
        if let Some(name) = tag.strip_prefix('#').or_else(|| tag.strip_prefix('^')) {
            let name = name.trim();
            let close = format!("{{{{/{name}}}}}");
            let end = rest
                .find(&close)
                .ok_or_else(|| anyhow!("section '{name}' is not closed with {close}"))?;
            let body = &rest[..end];
            rest = &rest[end + close.len()..];
            let val = lookup(ctx, name);
            if tag.starts_with('^') {
                if !truthy(val) {
                    out += &render(body, ctx, filled, missing, depth + 1)?;
                }
            } else if let Some(Value::Array(items)) = val {
                for it in items {
                    ctx.push(it);
                    out += &render(body, ctx, filled, missing, depth + 1)?;
                    ctx.pop();
                }
            } else if truthy(val) {
                let v = val.unwrap();
                ctx.push(v);
                out += &render(body, ctx, filled, missing, depth + 1)?;
                ctx.pop();
            }
            if val.is_some() && !filled.contains(&name.to_string()) {
                filled.push(name.into());
            }
            continue;
        }
        if tag.starts_with('!') {
            continue; // comment
        }
        let (name, default) = match tag.split_once('|') {
            Some((n, d)) => (n.trim(), Some(d.trim().trim_matches(['"', '\'']))),
            None => (tag, None),
        };
        match (lookup(ctx, name), default) {
            (Some(v), _) => {
                out += &plain(v);
                if name != "." && !filled.contains(&name.to_string()) {
                    filled.push(name.into());
                }
            }
            (None, Some(d)) => out += d,
            (None, None) => {
                out += &format!("{{{{{name}}}}}");
                if !missing.contains(&name.to_string()) {
                    missing.push(name.into());
                }
            }
        }
    }
    out += rest;
    Ok(out)
}

fn prompt_template(_: &Ctx, a: &Args) -> Result<String> {
    let tpl = a.str("template")?;
    let vars = parse_vars(&a.str("variables")?);
    let (mut filled, mut missing) = (Vec::new(), Vec::new());
    let out = render(&tpl, &mut vec![&vars], &mut filled, &mut missing, 0)?;
    Ok(format!(
        "{}{out}\n\n---\nFilled: {}\nMissing: {}\nEstimated tokens: ~{}",
        heading("Rendered Template"),
        if filled.is_empty() {
            "(none)".into()
        } else {
            filled.join(", ")
        },
        if missing.is_empty() {
            "(none)".into()
        } else {
            missing.join(", ")
        },
        estimate_tokens(&out, 4.0)
    ))
}

fn json_to_schema(_: &Ctx, a: &Args) -> Result<String> {
    let v = parse_json(&a.str("json")?)?;
    let mut s = match &v {
        // An array of examples → schema of one item, merged across examples.
        Value::Array(items) if !items.is_empty() && items.iter().all(|x| x.is_object()) => {
            schema(&v)["items"].clone()
        }
        _ => schema(&v),
    };
    let o = s.as_object_mut().unwrap();
    o.insert(
        "$schema".into(),
        json!("https://json-schema.org/draft/2020-12/schema"),
    );
    if let Some(t) = a.opt_str("title").filter(|t| !t.trim().is_empty()) {
        o.insert("title".into(), json!(t.trim()));
    }
    Ok(heading("JSON Schema") + &serde_json::to_string_pretty(&s)?)
}

fn few_shot(_: &Ctx, a: &Args) -> Result<String> {
    let ex = parse_json(&a.str("examplesJson")?)?;
    let ex = ex
        .as_array()
        .ok_or_else(|| anyhow!("examplesJson must be a JSON array"))?;
    let il = a.opt_str("inputLabel").unwrap_or_else(|| "Input".into());
    let ol = a.opt_str("outputLabel").unwrap_or_else(|| "Output".into());
    let mut p = format!("{}\n\n", a.str("instruction")?.trim());
    for (i, e) in ex.iter().enumerate() {
        let get = |k: &[&str]| {
            k.iter()
                .find_map(|k| e.get(*k))
                .map(plain)
                .ok_or_else(|| anyhow!("example {} needs 'input' and 'output'", i + 1))
        };
        p += &format!(
            "{il}: {}\n{ol}: {}\n\n",
            get(&["input", "in", "q", "question"])?,
            get(&["output", "out", "a", "answer"])?
        );
    }
    p += &format!("{il}: {}\n{ol}:", a.str("query")?.trim());
    Ok(format!(
        "{}{p}\n\n---\n{} example(s), ~{} tokens",
        heading("Few-Shot Prompt"),
        ex.len(),
        estimate_tokens(&p, 4.0)
    ))
}

fn fit_to_context(_: &Ctx, a: &Args) -> Result<String> {
    let v = parse_json(&a.str("messagesJson")?)?;
    let msgs = v
        .as_array()
        .ok_or_else(|| anyhow!("messagesJson must be a JSON array"))?;
    let budget = a.i64("budget")?.max(1) as usize;
    let min_keep = a.opt_i64("minKeep")?.unwrap_or(2).max(0) as usize;
    let cost =
        |m: &Value| estimate_tokens(&plain(m.get("content").unwrap_or(&Value::Null)), 4.0) + 4;
    let total: usize = msgs.iter().map(cost).sum();
    let mut keep = vec![false; msgs.len()];
    let mut used = 0;
    for (i, m) in msgs.iter().enumerate() {
        if m.get("role").and_then(|r| r.as_str()) == Some("system") {
            keep[i] = true;
            used += cost(m);
        }
    }
    for (n, i) in (0..msgs.len()).rev().enumerate() {
        if keep[i] {
            continue;
        }
        let c = cost(&msgs[i]);
        if n < min_keep || used + c <= budget {
            keep[i] = true;
            used += c;
        } else {
            break; // keep a contiguous recent window
        }
    }
    let kept: Vec<&Value> = msgs
        .iter()
        .zip(&keep)
        .filter(|(_, k)| **k)
        .map(|(m, _)| m)
        .collect();
    Ok(format!(
        "{}Messages: {} → {} (dropped {} oldest)\nTokens: ~{total} → ~{used} (budget {budget}){}\n\n{}",
        heading("Fit to Context"),
        msgs.len(),
        kept.len(),
        msgs.len() - kept.len(),
        if used > budget {
            " — over budget because of system/minKeep messages"
        } else {
            ""
        },
        clip(&serde_json::to_string_pretty(&kept)?, 30_000)
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(f: fn(&Ctx, &Args) -> Result<String>, v: Value) -> String {
        f(&Ctx::test(), &Args::of(v)).unwrap()
    }

    #[test]
    fn ai_text() {
        let s = sentences("Dr. Smith went home. He was tired! Was it late? Yes.");
        assert_eq!(
            s,
            vec![
                "Dr. Smith went home.",
                "He was tired!",
                "Was it late?",
                "Yes."
            ]
        );
        assert_eq!(levenshtein("kitten", "sitting"), 3);
        let c = run(
            chunk_text,
            json!({"text": "One two three. Four five six. Seven eight nine. Ten eleven twelve.", "chunkSize": 6, "overlap": 3}),
        );
        assert!(
            c.contains("3 chunk(s)")
                && c.contains("One two three. Four five six.")
                && c.contains("Four five six. Seven eight nine."),
            "{c}"
        );
        assert!(run(detect_language, json!({"text": "Le chat est sur la table et il dort dans le salon avec les enfants."})).contains("French"));
        assert!(
            run(
                detect_language,
                json!({"text": "Привет, как дела? Это тест."})
            )
            .contains("Cyrillic")
        );
        assert!(
            run(
                text_similarity,
                json!({"text1": "the cat sat", "text2": "the cat sat", "algorithm": "cosine"})
            )
            .contains("1.0000")
        );
        let k = run(
            extract_keywords,
            json!({"text": "Rust compilers optimize code. The Rust compiler is fast. Rust code is safe. Memory safety matters."}),
        );
        assert!(k.contains("1. rust"), "{k}");
    }

    #[test]
    fn vectors_and_prompts() {
        assert!(
            run(
                vector_similarity,
                json!({"vector1": "1,0", "vector2": "0,1", "method": "cosine"})
            )
            .contains("cosine: 0")
        );
        let t = run(
            vector_top_k,
            json!({"query": "1,0", "candidates": "a: 0,1\nb: 1,0.1\nc: -1,0", "k": 2}),
        );
        assert!(
            t.find("b:").unwrap() < t.find("a:").unwrap() && !t.contains(". c:"),
            "{t}"
        );
        let r = run(
            prompt_template,
            json!({"template": "Hi {{name}}! {{#items}}- {{.}}\n{{/items}}{{^vip}}regular{{/vip}} {{tone|friendly}} {{x}}", "variables": r#"{"name":"Ann","items":["a","b"]}"#}),
        );
        assert!(
            r.contains("Hi Ann! - a\n- b\nregular friendly {{x}}") && r.contains("Missing: x"),
            "{r}"
        );
        let s = run(
            json_to_schema,
            json!({"json": r#"[{"a":1,"b":"x"},{"a":2}]"#}),
        );
        assert!(s.contains("\"required\": [\n    \"a\"\n  ]"), "{s}");
        let f = run(
            fit_to_context,
            json!({"messagesJson": r#"[{"role":"system","content":"sys"},{"role":"user","content":"old old old old old old old old old old old old old old old old"},{"role":"assistant","content":"hi"},{"role":"user","content":"new"}]"#, "budget": 20}),
        );
        assert!(f.contains("4 → 3"), "{f}");
    }
}
