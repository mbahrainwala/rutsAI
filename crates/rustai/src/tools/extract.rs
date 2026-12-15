//! `extract_documents`: read a folder of financial or tax documents one at a time, have the
//! model copy each one's figures in a short, fresh prompt, and add them up here.
//!
//! A small model handed forty slips at once mixes them up: it copies a digit wrong, counts a
//! receipt twice, or misses one. One document per prompt keeps each copy job small, the totals
//! are summed in code, and files whose text is the same as another's are reported once.

use std::collections::{BTreeMap, HashMap};
use std::hash::{Hash, Hasher};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use anyhow::{Result, bail};
use serde_json::Value;
use tokio::sync::mpsc::UnboundedSender;

use super::domains::files;
use super::{Access, Args, Ctx, Tool, Ty, opt};
use crate::engine::worker::Target;
use crate::engine::{ChatMessage, Engine, Event, GenParams};

pub const NAME: &str = "extract_documents";

/// Most documents one call reads.
const MAX_DOCS: usize = 80;
/// Characters of each document the model sees (a slip is far shorter; a statement is cut).
const DOC_CHARS: usize = 12_000;

const PROMPT: &str = "You copy the figures out of one financial or tax document. Reply with one \
JSON object and nothing else:\n\
{\"type\": short document type (T4, T4A, T5, T3, RRSP receipt, donation receipt, notice of \
assessment, W-2, 1099-DIV, 1099-INT, invoice, bill, statement, tax return, spreadsheet, other), \
\"person\": the full name of the person the document is for (the employee, recipient, \
contributor, donor or taxpayer), or \"\", \
\"issuer\": who issued it, \"year\": the tax year as a number or null, \"period\": the dates it \
covers if shown, or \"\", \"amounts\": [{\"label\": the box number and name as printed, e.g. \
\"Box 14 Employment income\", \"amount\": number}], \"notes\": anything to know (a copy of \
another receipt, a contribution made in the first 60 days of the next year, an amount that is not \
tax-deductible), or \"\"}\n\
Rules: copy every amount exactly as printed, digit by digit. Slips print each box number right \
next to its amount: \"14 60962.90\" means box 14 is 60962.90, so put the box number in the label \
and never join it to the amount. Never add, round or guess, and leave \
out amounts you cannot read. For statements, spreadsheets and returns list only the main totals \
(at most 15 amounts). Write no reasoning.";

pub fn tool() -> Tool {
    Tool {
        name: NAME,
        group: "files",
        description: "Read every tax or financial document in a folder (PDF slips, receipts, statements, scans, spreadsheets) one at a time and return a table of each one's type, person, issuer, year and box amounts, copied exactly, plus totals per person and box added up for you. Files with the same text as another are listed as duplicates and not counted. Use it first when asked to go through tax documents, then answer from its table; read_file only to check one document.",
        keywords: "extract tax documents slips receipts statements boxes amounts table totals t4 t5 t3 w-2 1099 rrsp donations income folder go through review",
        params: vec![
            opt(
                "path",
                Ty::Str,
                "folder (or one file) to read; leave it out to read the folder you are in",
            ),
            opt(
                "pattern",
                Ty::Str,
                "only files matching this glob, e.g. *.pdf",
            ),
            opt(
                "depth",
                Ty::Int,
                "how many folder levels down to look (default 4)",
            ),
        ],
        access: Access::ReadFiles,
        run: needs_agent,
    }
}

/// `path` with a leading copy of the current folder's own name removed: models in
/// `Taxes 2025` ask for "Taxes 2025" or "Taxes 2025/Rental", meaning the folder they are in.
fn in_current_folder(path: &str) -> String {
    let Some(name) = std::env::current_dir()
        .ok()
        .and_then(|d| d.file_name().map(|n| n.to_string_lossy().into_owned()))
    else {
        return path.to_string();
    };
    strip_folder_name(path, &name)
}

fn strip_folder_name(path: &str, name: &str) -> String {
    let p = path.trim().trim_start_matches("./").replace('\\', "/");
    if Path::new(&p).is_absolute() {
        return path.to_string();
    }
    match p.split_once('/') {
        Some((first, rest)) if first.eq_ignore_ascii_case(name) => {
            if rest.trim_matches('/').is_empty() {
                ".".into()
            } else {
                rest.into()
            }
        }
        None if p.trim_end_matches('/').eq_ignore_ascii_case(name) => ".".into(),
        _ => path.to_string(),
    }
}

fn needs_agent(_: &Ctx, _: &Args) -> Result<String> {
    bail!("{NAME} runs only inside a chat turn, where it can ask the model about each document")
}

/// What the model copied out of one document.
#[derive(Debug, Clone, Default, PartialEq)]
struct Doc {
    kind: String,
    person: String,
    issuer: String,
    year: Option<i64>,
    period: String,
    amounts: Vec<(String, f64)>,
    notes: String,
}

/// Extractions already done, by model and document text: asking again is slow and gives the
/// same answer.
fn cache() -> &'static Mutex<HashMap<u64, Doc>> {
    static C: OnceLock<Mutex<HashMap<u64, Doc>>> = OnceLock::new();
    C.get_or_init(Default::default)
}

fn hash(parts: &[&str]) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    parts.hash(&mut h);
    h.finish()
}

/// Text with spacing and case evened out, so two exports of the same receipt compare equal.
fn normalized(text: &str) -> String {
    text.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

/// Run the tool for the agent loop. `params` are the turn's (temperature is lowered here).
#[allow(clippy::too_many_arguments)]
pub fn run(
    engine: &Engine,
    target: &Target,
    params: &GenParams,
    ctx: &Ctx,
    args: &Value,
    tx: &UnboundedSender<Event>,
    cancel: &Arc<AtomicBool>,
) -> Result<String> {
    let a = Args::from_value(args)?;
    let root = ctx.readable(&in_current_folder(&a.str_or("path", ".")))?;
    let pattern = a
        .opt_str("pattern")
        .filter(|p| !p.trim().is_empty() && p.trim() != "*");
    let depth = a.opt_i64("depth")?.unwrap_or(4).clamp(1, 10) as usize;
    let (base, mut paths) = if root.is_dir() {
        let found = files::walk(ctx, &root, pattern.as_deref().map(str::trim), depth);
        (root.clone(), found)
    } else {
        (
            root.parent().map(Path::to_path_buf).unwrap_or_default(),
            vec![root.clone()],
        )
    };
    if paths.is_empty() {
        return Ok(format!("No files found in {}.", root.display()));
    }
    let more = paths.len().saturating_sub(MAX_DOCS);
    paths.truncate(MAX_DOCS);

    let n = paths.len();
    let mut docs: Vec<(String, Doc)> = Vec::new();
    let mut duplicates: Vec<(String, String)> = Vec::new();
    let mut unreadable: Vec<(String, String)> = Vec::new();
    let mut seen: HashMap<u64, String> = HashMap::new();
    for (i, path) in paths.iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            bail!("cancelled");
        }
        let name = files::rel(&base, path);
        let _ = tx.send(Event::Status(format!("reading {}/{n}: {name}", i + 1)));
        let text = match files::read_any(ctx, path, DOC_CHARS) {
            Ok(t) if !t.trim().is_empty() => t,
            Ok(_) => {
                unreadable.push((name, "no text found".into()));
                continue;
            }
            Err(e) => {
                unreadable.push((name, format!("{e:#}")));
                continue;
            }
        };
        let norm = normalized(&text);
        let key = hash(&[&norm]);
        if let Some(first) = seen.get(&key) {
            duplicates.push((name, first.clone()));
            continue;
        }
        seen.insert(key, name.clone());
        let ckey = hash(&[&target.model_id, &norm]);
        let cached = cache().lock().unwrap().get(&ckey).cloned();
        let doc = match cached {
            Some(d) => d,
            None => match extract_one(engine, target, params, &name, &text, cancel) {
                Ok(d) => {
                    cache().lock().unwrap().insert(ckey, d.clone());
                    d
                }
                Err(e) => {
                    unreadable.push((name, format!("{e:#}")));
                    continue;
                }
            },
        };
        docs.push((name, doc));
    }
    let mut out = report(&base, &docs, &duplicates, &unreadable, more);
    // Models often repeat the current folder's name as the path ("Taxes 2025" while in it).
    if let Ok(cwd) = std::env::current_dir()
        && docs.len() < 3
        && files::rel(&cwd, &base) != "."
        && base != cwd
    {
        out.push_str(&format!(
            "\n\nOnly {} was read. You are in {}: to read the documents there, call {NAME} \
             without a path.",
            base.display(),
            cwd.display()
        ));
    }
    Ok(out)
}

/// Ask the model for one document's figures.
fn extract_one(
    engine: &Engine,
    target: &Target,
    params: &GenParams,
    name: &str,
    text: &str,
    cancel: &Arc<AtomicBool>,
) -> Result<Doc> {
    let messages = vec![
        ChatMessage::new("system", PROMPT),
        ChatMessage::new(
            "user",
            format!(
                "Document: {name}\n\n{}",
                super::domains::util::clip(text, DOC_CHARS)
            ),
        ),
    ];
    let p = GenParams {
        max_new_tokens: 1024,
        temperature: 0.1,
        // Copying figures needs no reasoning, and a reasoning model talks itself out of the
        // JSON (2,000 tokens over whether "person" means a name or a role).
        no_think: true,
        ..params.clone()
    };
    let mut req = engine.submit(
        target.clone(),
        messages,
        Vec::new(),
        None,
        p,
        cancel.clone(),
    );
    let mut out = String::new();
    while let Some(ev) = req.events.blocking_recv() {
        match ev {
            Event::Token(t) => out.push_str(&t),
            Event::Done(_) => break,
            Event::Error(e) => bail!("{e}"),
            _ => {}
        }
    }
    tracing::debug!(
        document = name,
        chars = out.len(),
        "extraction answer:\n{out}"
    );
    let answer = ::agent::prompt::strip_think(&out);
    let mut doc = parse_doc(&answer)
        .ok_or_else(|| anyhow::anyhow!("the model's answer was not the JSON asked for"))?;
    unglue_box_numbers(&mut doc, text);
    flag_box_numbers(&mut doc);
    Ok(doc)
}

/// Slips whose layout confuses the model come back with box numbers as the amounts ("Union
/// dues: 44", "Pension adjustment: 52"). Several whole numbers under 100 among the amounts mark
/// the document as one to check by hand, instead of letting them into the totals.
fn flag_box_numbers(doc: &mut Doc) {
    let small = doc
        .amounts
        .iter()
        .filter(|(_, a)| a.fract() == 0.0 && (1.0..100.0).contains(a))
        .count();
    if small >= 3 && small * 2 >= doc.amounts.len() {
        doc.amounts
            .retain(|(_, a)| !(a.fract() == 0.0 && (1.0..100.0).contains(a)));
        let warn = "LAYOUT NOT READ: most amounts were box numbers, not dollar values; read_file \
                    this document and take its figures from there";
        doc.notes = if doc.notes.is_empty() {
            warn.to_string()
        } else {
            format!("{warn}. {}", doc.notes)
        };
    }
}

/// Undo a box number the model joined to its amount. Slips print "22 8321.39" (box 22, $8,321.39)
/// and small models copy 228321.39. An amount that isn't in the document, while the document
/// does show its first one to three digits, a space, and the rest, is taken as that rest.
fn unglue_box_numbers(doc: &mut Doc, text: &str) {
    // Thousands separators out ("60,962.90" → "60962.90") and spacing evened out.
    static COMMA: OnceLock<regex::Regex> = OnceLock::new();
    let comma = COMMA.get_or_init(|| regex::Regex::new(r"(\d),(\d{3})").expect("valid regex"));
    let mut flat = text.split_whitespace().collect::<Vec<_>>().join(" ");
    for _ in 0..3 {
        flat = comma.replace_all(&flat, "$1$2").into_owned();
    }
    let shown = |n: &str| {
        flat.match_indices(n).any(|(i, _)| {
            let before = flat[..i].chars().next_back();
            let after = flat[i + n.len()..].chars().next();
            !before.is_some_and(|c| c.is_ascii_digit() || c == '.')
                && !after.is_some_and(|c| c.is_ascii_digit())
        })
    };
    for (label, amount) in doc.amounts.iter_mut() {
        if *amount < 0.0 {
            continue;
        }
        let a = format!("{amount:.2}");
        if shown(&a) || shown(a.trim_end_matches(".00")) {
            continue;
        }
        for k in 1..=3.min(a.find('.').unwrap_or(0).saturating_sub(1)) {
            let (prefix, rest) = a.split_at(k);
            if rest.starts_with('0') {
                continue;
            }
            if shown(&format!("{prefix} {rest}")) && shown(rest) {
                *amount = rest.parse().unwrap_or(*amount);
                if !label.contains(prefix) {
                    *label = format!("Box {prefix} {label}");
                }
                break;
            }
        }
    }
}

/// The model's JSON answer → a [`Doc`]. Lenient: amounts may come as "$1,234.50".
fn parse_doc(answer: &str) -> Option<Doc> {
    let v = super::parse::first_json(answer)
        .or_else(|| super::parse::first_json(&repair_quotes(answer)))
        .or_else(|| super::parse::close_truncated(answer))?;
    let s = |k: &str| match &v[k] {
        Value::String(s) => s.trim().to_string(),
        Value::Null => String::new(),
        other => other.to_string(),
    };
    let year = match &v["year"] {
        Value::Number(n) => n.as_i64(),
        Value::String(t) => t.trim().parse().ok(),
        _ => None,
    };
    let amounts = v["amounts"]
        .as_array()
        .map(|a| {
            a.iter()
                .filter_map(|x| {
                    let label = x["label"].as_str().unwrap_or("").trim().to_string();
                    let amount = match &x["amount"] {
                        Value::Number(n) => n.as_f64(),
                        Value::String(t) => parse_amount(t),
                        _ => None,
                    }?;
                    Some((label, amount))
                })
                .collect()
        })
        .unwrap_or_default();
    Some(Doc {
        kind: s("type"),
        person: s("person"),
        issuer: s("issuer"),
        year,
        period: s("period"),
        amounts,
        notes: s("notes"),
    })
}

/// Fix a slip small models make in JSON: a string value missing its opening quote
/// (`"type": spreadsheet",`).
fn repair_quotes(s: &str) -> String {
    static RE: OnceLock<regex::Regex> = OnceLock::new();
    let re = RE.get_or_init(|| {
        regex::Regex::new(r#":\s*([A-Za-z][^"\n,{}\[\]]*)""#).expect("valid regex")
    });
    re.replace_all(s, r#": "$1""#).into_owned()
}

/// "$1,234.50", "(250.00)", "-1 234,5" → a number.
fn parse_amount(t: &str) -> Option<f64> {
    let t = t.trim();
    let negative = t.starts_with('-') || (t.starts_with('(') && t.ends_with(')'));
    let digits: String = t
        .chars()
        .filter(|c| c.is_ascii_digit() || *c == '.')
        .collect();
    let x: f64 = digits.parse().ok()?;
    Some(if negative { -x } else { x })
}

fn money(x: f64) -> String {
    let neg = x < 0.0;
    let cents = (x.abs() * 100.0).round() as u128;
    let whole = (cents / 100).to_string();
    let mut grouped = String::new();
    for (i, c) in whole.chars().enumerate() {
        if i > 0 && (whole.len() - i).is_multiple_of(3) {
            grouped.push(',');
        }
        grouped.push(c);
    }
    format!("{}{grouped}.{:02}", if neg { "-" } else { "" }, cents % 100)
}

fn report(
    base: &Path,
    docs: &[(String, Doc)],
    duplicates: &[(String, String)],
    unreadable: &[(String, String)],
    more: usize,
) -> String {
    let mut s = format!(
        "Read {} documents in {}, one at a time ({} duplicates not counted, {} unreadable).\n",
        docs.len(),
        base.display(),
        duplicates.len(),
        unreadable.len()
    );
    // Totals: the same box of the same kind of document for the same person, added up.
    let mut totals: BTreeMap<(String, String, String), (f64, usize)> = BTreeMap::new();
    for (_, d) in docs {
        for (label, amount) in &d.amounts {
            let key = (
                if d.person.is_empty() {
                    "(no name)".into()
                } else {
                    d.person.clone()
                },
                d.kind.clone(),
                label.clone(),
            );
            let e = totals.entry(key).or_insert((0.0, 0));
            e.0 += amount;
            e.1 += 1;
        }
    }
    if !totals.is_empty() {
        s.push_str("\n## Totals by person, document type and box (added up by rustAI)\n");
        for ((person, kind, label), (sum, count)) in &totals {
            s.push_str(&format!(
                "- {person} | {kind} | {label}: {} ({count} document{})\n",
                money(*sum),
                if *count == 1 { "" } else { "s" }
            ));
        }
    }
    s.push_str("\n## Documents\n");
    for (name, d) in docs {
        let mut head = vec![if d.kind.is_empty() {
            "?".into()
        } else {
            d.kind.clone()
        }];
        for part in [&d.person, &d.issuer, &d.period] {
            if !part.is_empty() {
                head.push(part.clone());
            }
        }
        if let Some(y) = d.year {
            head.push(y.to_string());
        }
        let amounts = d
            .amounts
            .iter()
            .map(|(l, a)| format!("{l} = {}", money(*a)))
            .collect::<Vec<_>>()
            .join("; ");
        s.push_str(&format!("- {name} — {}: {amounts}", head.join(", ")));
        if !d.notes.is_empty() {
            s.push_str(&format!(" (note: {})", d.notes));
        }
        s.push('\n');
    }
    if !duplicates.is_empty() {
        s.push_str("\n## Duplicates (same text as another file; not counted)\n");
        for (dup, first) in duplicates {
            s.push_str(&format!("- {dup} = {first}\n"));
        }
    }
    if !unreadable.is_empty() {
        s.push_str("\n## Unreadable\n");
        for (name, why) in unreadable {
            s.push_str(&format!("- {name}: {why}\n"));
        }
    }
    if more > 0 {
        s.push_str(&format!(
            "\n{more} more files were not read (a call reads at most {MAX_DOCS}): narrow it with path or pattern.\n"
        ));
    }
    s.push_str(
        "\nThis table covers every document above: answer from it now, without reading them again. \
         The amounts were copied by the model one document at a time and may still contain \
         reading mistakes: read_file only the one document whose figure looks wrong.",
    );
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flags_box_numbers_as_amounts() {
        let mut d = Doc {
            amounts: vec![
                ("Union dues".into(), 44.0),
                ("RPP contributions".into(), 20.0),
                ("Pension adjustment".into(), 52.0),
                ("Employment income".into(), 60962.90),
            ],
            ..Default::default()
        };
        flag_box_numbers(&mut d);
        assert_eq!(d.amounts, vec![("Employment income".into(), 60962.90)]);
        assert!(d.notes.starts_with("LAYOUT NOT READ"));
        // A few round amounts among many real ones are left alone.
        let mut ok = Doc {
            amounts: vec![
                ("Fee".into(), 25.0),
                ("Tip".into(), 10.0),
                ("Gift".into(), 50.0),
                ("A".into(), 120.5),
                ("B".into(), 300.0),
                ("C".into(), 1200.0),
                ("D".into(), 99.99),
            ],
            ..Default::default()
        };
        flag_box_numbers(&mut ok);
        assert_eq!(ok.amounts.len(), 7);
    }

    #[test]
    fn unglues_box_numbers() {
        let text = "T4 Statement 14 60,962.90 22 8321.39 16 3419.04\nBox 18 999.55 Total 14500.00";
        let mut d = Doc {
            amounts: vec![
                ("Employment income".into(), 1460962.90),
                ("Income tax deducted".into(), 228321.39),
                ("Box 18 EI premiums".into(), 999.55),
                ("Total".into(), 14500.0),
            ],
            ..Default::default()
        };
        unglue_box_numbers(&mut d, text);
        assert_eq!(d.amounts[0], ("Box 14 Employment income".into(), 60962.90));
        assert_eq!(d.amounts[1], ("Box 22 Income tax deducted".into(), 8321.39));
        // Amounts that are in the document stay as they are.
        assert_eq!(d.amounts[2].1, 999.55);
        assert_eq!(d.amounts[3].1, 14500.0);
    }

    #[test]
    fn current_folder_name_means_here() {
        assert_eq!(strip_folder_name("Taxes 2025", "Taxes 2025"), ".");
        assert_eq!(strip_folder_name("./Taxes 2025/", "Taxes 2025"), ".");
        assert_eq!(
            strip_folder_name("Taxes 2025\\Rental", "Taxes 2025"),
            "Rental"
        );
        assert_eq!(strip_folder_name("Rental", "Taxes 2025"), "Rental");
        assert_eq!(
            strip_folder_name("C:/x/Taxes 2025", "Taxes 2025"),
            "C:/x/Taxes 2025"
        );
    }

    #[test]
    fn parses_lenient_json() {
        let d = parse_doc(
            "<think>x</think>{\"type\":\"T4\",\"person\":\"Ann Lee\",\"issuer\":\"Acme\",\"year\":\"2025\",\
             \"amounts\":[{\"label\":\"Box 14 Employment income\",\"amount\":\"$60,962.90\"},\
             {\"label\":\"Box 22 Income tax deducted\",\"amount\":9100.5}],\"notes\":\"\"}",
        )
        .unwrap();
        assert_eq!(d.kind, "T4");
        assert_eq!(d.year, Some(2025));
        assert_eq!(d.amounts[0], ("Box 14 Employment income".into(), 60962.90));
        assert_eq!(d.amounts[1].1, 9100.5);
        assert_eq!(parse_amount("(250.00)"), Some(-250.0));
        let d =
            parse_doc("{\n\"type\": spreadsheet\",\n\"person\": \"\",\"amounts\": []}").unwrap();
        assert_eq!(d.kind, "spreadsheet");
    }

    #[test]
    fn report_totals_and_duplicates() {
        let doc = |p: &str, a: f64| Doc {
            kind: "RRSP receipt".into(),
            person: p.into(),
            amounts: vec![("Contribution".into(), a)],
            ..Default::default()
        };
        let r = report(
            Path::new("taxes"),
            &[
                ("a.pdf".into(), doc("Ann", 500.0)),
                ("b.pdf".into(), doc("Ann", 2200.0)),
                ("c.pdf".into(), doc("Bob", 1234567.891)),
            ],
            &[("a2.pdf".into(), "a.pdf".into())],
            &[],
            0,
        );
        assert!(
            r.contains("Ann | RRSP receipt | Contribution: 2,700.00 (2 documents)"),
            "{r}"
        );
        assert!(
            r.contains("Bob | RRSP receipt | Contribution: 1,234,567.89 (1 document)"),
            "{r}"
        );
        assert!(r.contains("a2.pdf = a.pdf"));
        assert_eq!(
            normalized("Total  $500\n\nPaid"),
            normalized("total $500 paid")
        );
    }
}
