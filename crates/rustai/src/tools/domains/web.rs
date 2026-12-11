//! Internet tools: search, page fetching, research, Wikipedia, dictionary, raw HTTP
//! (WebSearchTool, WebContentFetcherTool, WebResearchTool, WikipediaTool, DictionaryTool,
//! HttpClientTool). All requests go through `ctx.http`, which blocks private/local addresses.

use anyhow::{Result, anyhow, bail};
use scraper::{Html, Selector};
use serde_json::Value;

use super::encoding::html_unescape;
use super::text::html_to_markdown;
use super::util::{clip, heading};
use crate::tools::net::{MAX_PAGE_BYTES, enc};
use crate::tools::{Access, Args, Ctx, Tool, Ty, opt, req};

pub fn tools() -> Vec<Tool> {
    vec![
        Tool {
            name: "web_search",
            group: "web",
            description: "Search the web (DuckDuckGo) for current information: returns titles, URLs and snippets. Follow up with fetch_webpage to read a result.",
            keywords: "web search internet google look up online latest news current information find website",
            params: vec![
                req("query", Ty::Str, "search query"),
                opt("maxResults", Ty::Int, "1–10 (default 5)"),
            ],
            access: Access::Network,
            run: web_search,
        },
        Tool {
            name: "fetch_webpage",
            group: "web",
            description: "Fetch a web page and return its main content as Markdown (navigation, scripts and ads removed). JSON and plain text are returned as-is.",
            keywords: "fetch web page url read website content open link scrape article",
            params: vec![
                req("url", Ty::Str, "http(s) URL"),
                opt(
                    "maxChars",
                    Ty::Int,
                    "max characters (default 8000, max 50000)",
                ),
            ],
            access: Access::Network,
            run: fetch_webpage,
        },
        Tool {
            name: "web_research",
            group: "web",
            description: "Research in one call: search the web, then fetch and return the content of the top sources with their URLs.",
            keywords: "research topic web sources investigate compare find out latest",
            params: vec![
                req("query", Ty::Str, "question or search query"),
                opt("sources", Ty::Int, "pages to read, 1–5 (default 3)"),
                opt("maxCharsPerSource", Ty::Int, "default 3000, max 10000"),
            ],
            access: Access::Network,
            run: web_research,
        },
        Tool {
            name: "wikipedia_lookup",
            group: "web",
            description: "Summary of a topic from Wikipedia (finds the best-matching article), with link and related articles.",
            keywords: "wikipedia encyclopedia who is what is history biography summary",
            params: vec![
                req("topic", Ty::Str, "topic"),
                opt("language", Ty::Str, "Wikipedia language code (default en)"),
            ],
            access: Access::Network,
            run: wikipedia,
        },
        Tool {
            name: "define_word",
            group: "web",
            description: "Dictionary entry for an English word: pronunciation, meanings by part of speech, examples, synonyms and antonyms.",
            keywords: "define definition dictionary meaning word synonym antonym pronunciation",
            params: vec![req("word", Ty::Str, "the word")],
            access: Access::Network,
            run: define_word,
        },
        Tool {
            name: "http_request",
            group: "web",
            description: "Make an HTTP request to a public API (GET/POST/PUT/PATCH/DELETE/HEAD) and show status, headers, timing and body (JSON pretty-printed).",
            keywords: "http request api call rest endpoint get post curl test",
            params: vec![
                req("url", Ty::Str, "full URL"),
                opt("method", Ty::Str, "method (default GET)")
                    .one_of(&["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"]),
                opt("headers", Ty::Str, "'Name: value' lines"),
                opt(
                    "body",
                    Ty::Str,
                    "request body (JSON gets Content-Type automatically)",
                ),
            ],
            access: Access::Network,
            run: http_request,
        },
    ]
}

fn norm_url(u: &str) -> String {
    let t = u.trim();
    if t.starts_with("http://") || t.starts_with("https://") {
        t.to_string()
    } else {
        format!("https://{t}")
    }
}

pub struct Hit {
    pub title: String,
    pub url: String,
    pub snippet: String,
}

/// DuckDuckGo's HTML endpoint (no API key).
pub fn search(ctx: &Ctx, q: &str, n: usize) -> Result<Vec<Hit>> {
    let f = ctx.http.post_form(
        "https://html.duckduckgo.com/html/",
        &[("q", q), ("kl", "wt-wt")],
        2 << 20,
    )?;
    if f.status >= 400 {
        bail!("search failed: HTTP {}", f.status);
    }
    let doc = Html::parse_document(&f.text());
    let res = Selector::parse(".result").unwrap();
    let a = Selector::parse("a.result__a").unwrap();
    let sn = Selector::parse(".result__snippet").unwrap();
    let mut out = Vec::new();
    for r in doc.select(&res) {
        if r.value()
            .attr("class")
            .is_some_and(|c| c.contains("result--ad"))
        {
            continue;
        }
        let Some(link) = r.select(&a).next() else {
            continue;
        };
        let Some(href) = link.value().attr("href") else {
            continue;
        };
        // Older markup wraps targets in a //duckduckgo.com/l/?uddg=… redirect.
        let url = if href.contains("duckduckgo.com/l/") {
            url::Url::parse(&format!("https:{}", href.trim_start_matches("https:")))
                .ok()
                .and_then(|u| {
                    u.query_pairs()
                        .find(|(k, _)| k == "uddg")
                        .map(|(_, v)| v.into_owned())
                })
                .unwrap_or_default()
        } else {
            href.to_string()
        };
        if url.is_empty() || url.contains("duckduckgo.com/y.js") {
            continue;
        }
        out.push(Hit {
            title: link.text().collect::<String>().trim().to_string(),
            url,
            snippet: r
                .select(&sn)
                .next()
                .map(|s| {
                    s.text()
                        .collect::<String>()
                        .split_whitespace()
                        .collect::<Vec<_>>()
                        .join(" ")
                })
                .unwrap_or_default(),
        });
        if out.len() >= n {
            break;
        }
    }
    Ok(out)
}

fn web_search(ctx: &Ctx, a: &Args) -> Result<String> {
    let q = a.str("query")?;
    let n = a.opt_i64("maxResults")?.unwrap_or(5).clamp(1, 10) as usize;
    let hits = search(ctx, &q, n)?;
    if hits.is_empty() {
        return Ok(format!("No results for '{q}'. Try different words."));
    }
    let mut s = heading(&format!("Search: {q}"));
    for (i, h) in hits.iter().enumerate() {
        s += &format!("{}. {}\n   {}\n   {}\n\n", i + 1, h.title, h.url, h.snippet);
    }
    Ok(s.trim_end().to_string())
}

/// Page → (title, readable Markdown).
pub fn read_page(ctx: &Ctx, url: &str) -> Result<(String, String, String)> {
    let f = ctx.http.get_with(
        url,
        &[
            (
                "Accept",
                "text/html,application/xhtml+xml,application/json;q=0.9,text/plain;q=0.8,*/*;q=0.5",
            ),
            ("Accept-Language", "en"),
        ],
        MAX_PAGE_BYTES,
    )?;
    if f.status >= 400 {
        bail!("HTTP {} from {}", f.status, f.url);
    }
    let ct = f.content_type.to_lowercase();
    if ct.contains("pdf") || f.body.starts_with(b"%PDF") {
        bail!("{} is a PDF; use pdf_to_text with this URL", f.url);
    }
    if ct.starts_with("image/")
        || ct.starts_with("video/")
        || ct.starts_with("audio/")
        || ct.contains("zip")
        || ct.contains("octet-stream")
    {
        bail!("{} is not a web page ({ct})", f.url);
    }
    let text = f.text();
    if ct.contains("json") {
        let pretty = serde_json::from_str::<Value>(&text)
            .ok()
            .and_then(|v| serde_json::to_string_pretty(&v).ok())
            .unwrap_or(text);
        return Ok((f.url.clone(), String::new(), pretty));
    }
    if !ct.contains("html") && !text.trim_start().starts_with('<') {
        return Ok((f.url.clone(), String::new(), text));
    }
    let doc = Html::parse_document(&text);
    let title = doc
        .select(&Selector::parse("title").unwrap())
        .next()
        .map(|t| t.text().collect::<String>().trim().to_string())
        .unwrap_or_default();
    let main = [
        "article",
        "main",
        "[role=main]",
        "#content",
        "#main-content",
        ".post-content",
        ".article-body",
    ]
    .iter()
    .filter_map(|s| {
        doc.select(&Selector::parse(s).unwrap())
            .max_by_key(|e| e.text().map(str::len).sum::<usize>())
    })
    .find(|e| e.text().map(str::len).sum::<usize>() > 400);
    let md = match main {
        Some(e) => html_to_markdown(&e.html()),
        None => html_to_markdown(&text),
    };
    Ok((f.url.clone(), html_unescape(&title), md))
}

fn fetch_webpage(ctx: &Ctx, a: &Args) -> Result<String> {
    let url = norm_url(&a.str("url")?);
    let max = a.opt_i64("maxChars")?.unwrap_or(8000).clamp(500, 50_000) as usize;
    let (final_url, title, body) = read_page(ctx, &url)?;
    let total = body.chars().count();
    Ok(format!(
        "{}URL: {final_url}\n{}Length: {total} chars{}\n\n{}",
        heading("Web Page"),
        if title.is_empty() {
            String::new()
        } else {
            format!("Title: {title}\n")
        },
        if total > max {
            format!(" (showing first {max})")
        } else {
            String::new()
        },
        clip(&body, max)
    ))
}

fn web_research(ctx: &Ctx, a: &Args) -> Result<String> {
    let q = a.str("query")?;
    let n = a.opt_i64("sources")?.unwrap_or(3).clamp(1, 5) as usize;
    let per = a
        .opt_i64("maxCharsPerSource")?
        .unwrap_or(3000)
        .clamp(500, 10_000) as usize;
    let hits = search(ctx, &q, 8)?;
    if hits.is_empty() {
        return Ok(format!("No results for '{q}'."));
    }
    let mut s = heading(&format!("Research: {q}"));
    let mut read = 0;
    let mut failed = Vec::new();
    // Fetch candidates in parallel, keep the first `n` that work, in rank order.
    let results: Vec<Result<(String, String, String)>> = std::thread::scope(|sc| {
        let hs: Vec<_> = hits
            .iter()
            .take(n + 2)
            .map(|h| sc.spawn(|| read_page(ctx, &h.url)))
            .collect();
        hs.into_iter()
            .map(|h| h.join().unwrap_or_else(|_| Err(anyhow!("fetch crashed"))))
            .collect()
    });
    for (h, r) in hits.iter().zip(results) {
        if read >= n {
            break;
        }
        match r {
            Ok((url, title, body)) if body.trim().len() > 200 => {
                read += 1;
                s += &format!(
                    "## Source {read}: {}\n{url}\n\n{}\n\n",
                    if title.is_empty() { &h.title } else { &title },
                    clip(&body, per)
                );
            }
            Ok(_) => failed.push(format!("{} (no readable text)", h.url)),
            Err(e) => failed.push(format!("{} ({e})", h.url)),
        }
    }
    let others: Vec<String> = hits
        .iter()
        .skip(n + 2)
        .map(|h| format!("- {} — {}", h.title, h.url))
        .collect();
    if !others.is_empty() {
        s += &format!("Other results:\n{}\n", others.join("\n"));
    }
    if read == 0 {
        s += &format!("Could not read any source:\n{}", failed.join("\n"));
    }
    s += "\nCite the source URLs when using this information.";
    Ok(s)
}

fn wikipedia(ctx: &Ctx, a: &Args) -> Result<String> {
    let topic = a.str("topic")?;
    let lang = a
        .opt_str("language")
        .unwrap_or_else(|| "en".into())
        .trim()
        .to_lowercase();
    if !lang.chars().all(|c| c.is_ascii_lowercase() || c == '-') || lang.len() > 12 {
        bail!("language must be a code like en, de, fr");
    }
    let base = format!("https://{lang}.wikipedia.org");
    let s = ctx.http.get_json(&format!(
        "{base}/w/api.php?action=query&list=search&srsearch={}&srlimit=5&format=json&utf8=1",
        enc(&topic)
    ))?;
    let results = s["query"]["search"].as_array().cloned().unwrap_or_default();
    let title = results
        .first()
        .and_then(|r| r["title"].as_str())
        .ok_or_else(|| anyhow!("no Wikipedia article found for '{topic}'"))?
        .to_string();
    let sum = ctx.http.get_json(&format!(
        "{base}/api/rest_v1/page/summary/{}",
        enc(&title.replace(' ', "_"))
    ))?;
    let mut out = heading(&format!(
        "Wikipedia: {}",
        sum["title"].as_str().unwrap_or(&title)
    ));
    if let Some(d) = sum["description"].as_str() {
        out += &format!("{d}\n\n");
    }
    out += sum["extract"].as_str().unwrap_or("(no summary)");
    if sum["type"] == "disambiguation" {
        out += "\n\n(This is a disambiguation page — be more specific.)";
    }
    if let Some(u) = sum["content_urls"]["desktop"]["page"].as_str() {
        out += &format!("\n\nSource: {u}");
    }
    let related: Vec<&str> = results
        .iter()
        .skip(1)
        .filter_map(|r| r["title"].as_str())
        .collect();
    if !related.is_empty() {
        out += &format!("\nRelated articles: {}", related.join(", "));
    }
    Ok(out)
}

fn define_word(ctx: &Ctx, a: &Args) -> Result<String> {
    let w = a.str("word")?.trim().to_lowercase();
    if w.is_empty() || w.len() > 60 {
        bail!("give a single word");
    }
    let f = ctx.http.get_with(
        &format!(
            "https://api.dictionaryapi.dev/api/v2/entries/en/{}",
            enc(&w)
        ),
        &[("Accept", "application/json")],
        2 << 20,
    )?;
    if f.status == 404 {
        return Ok(format!(
            "No dictionary entry for '{w}'. Check the spelling."
        ));
    }
    let v: Value = serde_json::from_slice(&f.body)
        .map_err(|_| anyhow!("dictionary service returned HTTP {}", f.status))?;
    let entries = v
        .as_array()
        .ok_or_else(|| anyhow!("unexpected dictionary response"))?;
    let mut s = heading(&format!("Definition: {w}"));
    let phon: Vec<&str> = entries
        .iter()
        .flat_map(|e| e["phonetics"].as_array().into_iter().flatten())
        .filter_map(|p| p["text"].as_str())
        .collect::<std::collections::BTreeSet<_>>()
        .into_iter()
        .collect();
    if !phon.is_empty() {
        s += &format!("Pronunciation: {}\n", phon.join(", "));
    }
    let (mut syn, mut ant) = (Vec::new(), Vec::new());
    for e in entries {
        for m in e["meanings"].as_array().into_iter().flatten() {
            s += &format!("\n{}\n", m["partOfSpeech"].as_str().unwrap_or("?"));
            for (i, d) in m["definitions"]
                .as_array()
                .into_iter()
                .flatten()
                .take(5)
                .enumerate()
            {
                s += &format!("  {}. {}\n", i + 1, d["definition"].as_str().unwrap_or(""));
                if let Some(ex) = d["example"].as_str() {
                    s += &format!("     e.g. \"{ex}\"\n");
                }
            }
            for (list, key) in [(&mut syn, "synonyms"), (&mut ant, "antonyms")] {
                for x in m[key]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter_map(|x| x.as_str())
                {
                    if !list.contains(&x.to_string()) {
                        list.push(x.to_string());
                    }
                }
            }
        }
    }
    if !syn.is_empty() {
        s += &format!(
            "\nSynonyms: {}",
            syn.iter().take(12).cloned().collect::<Vec<_>>().join(", ")
        );
    }
    if !ant.is_empty() {
        s += &format!(
            "\nAntonyms: {}",
            ant.iter().take(12).cloned().collect::<Vec<_>>().join(", ")
        );
    }
    if let Some(o) = entries.first().and_then(|e| e["origin"].as_str()) {
        s += &format!("\nOrigin: {o}");
    }
    Ok(s.trim_end().to_string())
}

fn http_request(ctx: &Ctx, a: &Args) -> Result<String> {
    let url = norm_url(&a.str("url")?);
    let method = a
        .opt_str("method")
        .unwrap_or_else(|| "GET".into())
        .to_uppercase();
    let mut headers: Vec<(String, String)> = Vec::new();
    for l in a
        .opt_str("headers")
        .unwrap_or_default()
        .lines()
        .filter(|l| !l.trim().is_empty())
    {
        let (k, v) = l
            .split_once(':')
            .ok_or_else(|| anyhow!("header '{l}' must be 'Name: value'"))?;
        let k = k.trim();
        if k.eq_ignore_ascii_case("host") {
            bail!("the Host header can't be overridden");
        }
        headers.push((k.to_string(), v.trim().to_string()));
    }
    let body = a.opt_str("body").filter(|b| !b.is_empty());
    if let Some(b) = &body
        && !headers
            .iter()
            .any(|(k, _)| k.eq_ignore_ascii_case("content-type"))
        && serde_json::from_str::<Value>(b).is_ok()
    {
        headers.push(("Content-Type".into(), "application/json".into()));
    }
    let t0 = std::time::Instant::now();
    let f = ctx.http.request(&method, &url, &headers, body)?;
    let ms = t0.elapsed().as_millis();
    let text = f.text();
    let shown = if f.content_type.contains("json") {
        serde_json::from_str::<Value>(&text)
            .ok()
            .and_then(|v| serde_json::to_string_pretty(&v).ok())
            .unwrap_or(text)
    } else if f.content_type.contains("html") {
        format!(
            "(HTML, {} bytes — use fetch_webpage for readable text)\n{}",
            f.body.len(),
            clip(&text, 2000)
        )
    } else if f.body.iter().take(512).any(|b| *b == 0) {
        format!("(binary, {} bytes)", f.body.len())
    } else {
        text
    };
    let reason = reqwest::StatusCode::from_u16(f.status)
        .ok()
        .and_then(|s| s.canonical_reason())
        .unwrap_or("");
    let hdrs: String = f
        .headers
        .iter()
        .filter(|(k, _)| {
            !["set-cookie", "report-to", "nel", "content-security-policy"]
                .contains(&k.to_lowercase().as_str())
        })
        .take(25)
        .map(|(k, v)| format!("  {k}: {}\n", clip(v, 200)))
        .collect();
    Ok(format!(
        "{}{method} {}\nStatus: {} {reason}\nTime: {ms} ms\nSize: {} bytes\n\nHeaders:\n{hdrs}\nBody:\n{}",
        heading("HTTP Response"),
        f.url,
        f.status,
        f.body.len(),
        clip(&shown, 20_000)
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Live tests: `cargo test -p rustai web_live -- --ignored`
    #[test]
    #[ignore]
    fn web_live() {
        let ctx = Ctx::test();
        let hits = search(&ctx, "rust programming language", 5).unwrap();
        assert!(
            hits.iter().any(|h| h.url.contains("rust-lang.org")),
            "{:?}",
            hits.iter().map(|h| &h.url).collect::<Vec<_>>()
        );
        let (_, title, md) = read_page(
            &ctx,
            "https://en.wikipedia.org/wiki/Rust_(programming_language)",
        )
        .unwrap();
        assert!(title.contains("Rust") && md.contains("memory"), "{title}");
        let w = wikipedia(
            &ctx,
            &Args::of(serde_json::json!({"topic": "Albert Einstein"})),
        )
        .unwrap();
        assert!(w.contains("physicist"), "{w}");
        let d = define_word(&ctx, &Args::of(serde_json::json!({"word": "serendipity"}))).unwrap();
        assert!(d.contains("noun"), "{d}");
        assert!(
            http_request(
                &ctx,
                &Args::of(serde_json::json!({"url": "http://127.0.0.1:11500/v1/models"}))
            )
            .is_err()
        );
    }
}
