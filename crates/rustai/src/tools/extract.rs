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
use super::{Access, Args, Ctx, Tool, Ty, opt, slips};
use crate::engine::worker::Target;
use crate::engine::{ChatMessage, Engine, Event, GenParams};

pub const NAME: &str = "extract_documents";

/// Most documents one call reads.
const MAX_DOCS: usize = 80;
/// Characters of each document the model sees (a slip is far shorter; a statement is cut).
const DOC_CHARS: usize = 12_000;

const PROMPT: &str = "You copy the figures out of one financial or tax document. Reply with one \
JSON object and nothing else:\n\
{\"type\": short document type, using the form's own name when it has one (e.g. T4, T5, T3, \
RRSP receipt, W-2, 1099-DIV, Form 5498, P60, P11D, Form 16, PAYG summary, \
Lohnsteuerbescheinigung, donation receipt, notice of assessment, invoice, bill, statement, tax \
return, spreadsheet, other), \
\"person\": the full name of the person the document is for (the employee, recipient, \
contributor, donor or taxpayer), or \"\", \
\"person_id\": that person's tax or social insurance number as printed (SIN, SSN, NI number, \
TFN, PAN…, even if partly hidden), or \"\", \
\"contributor\": for a retirement or pension plan contribution receipt (RRSP, IRA, pension, \
superannuation…), the name of the contributor (who paid), else \"\", \"contributor_id\": the \
contributor's tax number as printed, or \"\", \
\"annuitant\": whose plan it is (annuitant, owner or member) exactly as printed, e.g. \"SAME AS \
CONTRIBUTOR\", or \"\", \"annuitant_id\": their tax number as printed, or \"\", \
\"receipt_no\": the receipt number, or \"\", \
\"currency\": the 3-letter code of the currency the amounts are in if the document shows it \
(a currency box such as box 27 of a T5, or a symbol such as £ or €), or \"\", \
\"issuer\": who issued it, \"year\": the tax year as a number or null, \"period\": the dates it \
covers if shown, or \"\" (for an RRSP receipt, the contribution period exactly as printed with \
its year, e.g. \"first 60 days of 2026\", \"remainder of 2025\", \"Jan-Feb 26\"; if the receipt has \
one column for the first 60 days and one for the rest of the year, name the column that holds the \
amount and the year printed on the receipt), \
\"amounts\": [{\"label\": the box number and name as printed, e.g. \
\"Box 14 Employment income\", \"amount\": number}], \"notes\": anything to know (a copy of \
another receipt, a summary of a slip, an amount that is not tax-deductible), or \"\"}\n\
Rules: copy every amount exactly as printed, digit by digit. Slips print each box number right \
next to its amount: \"14 60962.90\" means box 14 is 60962.90, so put the box number in the label \
and never join it to the amount. Use the box numbers and labels printed on the document, in its \
own language. If a scan of a common slip is hard to read, these are the usual boxes. Canada: T4: 14 employment income, 16 CPP, 16A second CPP, 18 EI, 22 \
income tax deducted, 24 EI insurable earnings, 26 CPP pensionable earnings, 44 union dues, 46 \
charitable donations, 52 pension adjustment. T5: 13 interest, 24 actual eligible dividends, 25 \
taxable eligible dividends, 26 eligible dividend tax credit, 10/11/12 the same three for \
dividends other than eligible, 18 capital gains dividends, 15 foreign income, 16 foreign tax \
paid. T3: 49 actual eligible dividends, 50 taxable eligible dividends, 51 eligible dividend tax \
credit, 23/32/39 the same three for dividends other than eligible, 21 capital gains, 26 other \
income, 25 foreign non-business income, 34 foreign tax paid, 42 return of capital. US: W-2: 1 \
wages, 2 federal income tax withheld, 12 codes such as D (401(k)); 1099-DIV: 1a total ordinary \
dividends, 1b qualified dividends, 2a capital gain distributions, 7 foreign tax paid; 1099-INT: 1 \
interest, 4 federal tax withheld; Form 5498: 1 IRA contributions. A slip printed \
twice on one page is one slip: list its amounts once. On a retirement plan receipt list each \
contribution once (copies for the federal and provincial return repeat it), and a total only if there are \
several contributions. Never add, round or guess, and leave out amounts you cannot read. For \
statements, spreadsheets and returns list only the main totals (at most 15 amounts). Write no \
reasoning.";

pub fn tool() -> Tool {
    Tool {
        name: NAME,
        group: "files",
        description: "Read tax or financial documents (PDF slips, receipts, statements, scans, spreadsheets) one at a time: a whole folder, or only the files named in files. Returns each one's type, person, issuer, year and box amounts, copied exactly; totals per person and box added up for you; retirement plan contributions by contributor and tax year (RRSP deduction years worked out); slip figures that don't agree with each other; and amounts not in the home currency. Works with documents of any country; pass country when you know it. Copies of the same slip or receipt are listed as duplicates and not counted. Use it first when asked about tax documents, also for a few named files, then answer from its report; read_file only to check one document.",
        keywords: "extract tax documents slips receipts statements boxes amounts table totals t4 t5 t3 w-2 1099 rrsp donations income folder go through review",
        params: vec![
            opt(
                "path",
                Ty::Str,
                "folder (or one file) to read; leave it out to read the folder you are in",
            ),
            opt(
                "country",
                Ty::Str,
                "the country whose tax return this is, e.g. Canada, US, UK, Germany (sets the home currency)",
            ),
            opt(
                "files",
                Ty::Str,
                "only these files, separated by ; (names in the folder, or paths), e.g. \"T4.pdf; T5.pdf\"",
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
    /// Last 3 digits of the person's SIN/SSN, when the document shows them.
    person_id: String,
    /// Receipt number without leading zeros, when the document shows it.
    receipt_no: String,
    /// Currency printed on the document (upper case), or "".
    currency: String,
    /// RRSP receipts: the plan's annuitant when it isn't the contributor (a spousal plan).
    annuitant: String,
    /// RRSP receipts: the tax year each amount is deductible for.
    deduct_for: Vec<Option<i64>>,
    /// Figures on the document that don't agree with each other.
    problems: Vec<String>,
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
    let named = named_files(&args["files"]);
    let (base, mut paths) = if !named.is_empty() {
        let dir = if root.is_dir() {
            root.clone()
        } else {
            root.parent().map(Path::to_path_buf).unwrap_or_default()
        };
        let mut found = Vec::new();
        let mut missing = Vec::new();
        let mut nearby: Option<Vec<std::path::PathBuf>> = None;
        for f in &named {
            let p = Path::new(f);
            let candidate = if p.is_absolute() {
                p.to_path_buf()
            } else {
                dir.join(p)
            };
            match ctx.readable(&candidate.to_string_lossy()) {
                Ok(p) if p.is_file() => found.push(p),
                _ => {
                    // Not where the model said: look for the name in and under the current
                    // folder (models often pass a sub-folder, or the folder they are in).
                    let all = nearby.get_or_insert_with(|| {
                        let cwd = ctx.readable(".").unwrap_or_else(|_| dir.clone());
                        let mut v = files::walk(ctx, &cwd, None, depth);
                        if cwd != dir {
                            v.extend(files::walk(ctx, &dir, None, depth));
                        }
                        v
                    });
                    let want = p.file_name().map(|n| n.to_string_lossy().to_lowercase());
                    match all
                        .iter()
                        .find(|c| c.file_name().map(|n| n.to_string_lossy().to_lowercase()) == want)
                    {
                        Some(c) => found.push(c.clone()),
                        None => missing.push(f.clone()),
                    }
                }
            }
        }
        if !missing.is_empty() && found.is_empty() {
            bail!(
                "none of the files were found in {}: {}. Use find_files to get their names.",
                dir.display(),
                missing.join("; ")
            );
        }
        if !missing.is_empty() {
            let _ = tx.send(Event::Status(format!("not found: {}", missing.join("; "))));
        }
        (dir, found)
    } else if root.is_dir() {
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
    let mut receipts: HashMap<(String, i64), String> = HashMap::new();
    for (i, path) in paths.iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            bail!("cancelled");
        }
        let name = files::rel(&base, path);
        let _ = tx.send(Event::Status(format!("reading {}/{n}: {name}", i + 1)));
        // Read more than the model sees: text laid out by position is mostly spaces, and a
        // multi-page receipt cut at the limit loses its later pages.
        let text = match files::read_any(ctx, path, DOC_CHARS * 6) {
            Ok(t) if !t.trim().is_empty() => squeeze(&t, DOC_CHARS),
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
        // The same receipt saved twice (a scan and a download, or filed under both spouses).
        if !doc.receipt_no.is_empty() {
            let first = doc
                .amounts
                .first()
                .map_or(0, |(_, a)| (a * 100.0).round() as i64);
            let key = (doc.receipt_no.clone(), first);
            if let Some(f) = receipts.get(&key) {
                duplicates.push((name, format!("{f} (same receipt number)")));
                continue;
            }
            receipts.insert(key, name.clone());
        }
        docs.push((name, doc));
    }
    same_figures(&mut docs, &mut duplicates);
    let country = a.opt_str("country").filter(|c| !c.trim().is_empty());
    let mut out = report(
        &base,
        &docs,
        &duplicates,
        &unreadable,
        more,
        country.as_deref(),
    );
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

/// Fit a document into `cap` characters with as little lost as possible: when it is longer,
/// runs of spaces in its layout shrink to two and blank lines go, before it is cut.
fn squeeze(text: &str, cap: usize) -> String {
    if text.len() <= cap {
        return text.to_string();
    }
    static RUNS: OnceLock<regex::Regex> = OnceLock::new();
    let runs = RUNS.get_or_init(|| regex::Regex::new(r" {3,}").unwrap());
    let mut out = String::with_capacity(cap);
    for line in text.lines() {
        let line = line.trim_end();
        if line.is_empty() {
            continue;
        }
        let lead = line.len() - line.trim_start().len();
        out.push_str(&" ".repeat(lead.min(2)));
        out.push_str(&runs.replace_all(line.trim_start(), "  "));
        out.push('\n');
    }
    super::domains::util::clip(&out, cap)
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
    let mut messages = vec![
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
    let ask = |messages: Vec<ChatMessage>| -> Result<String> {
        let mut req = engine.submit(
            target.clone(),
            messages,
            Vec::new(),
            None,
            p.clone(),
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
        Ok(::agent::prompt::strip_think(&out).to_string())
    };
    let mut answer = ask(messages.clone())?;
    // Now and then the model answers with something else (a made-up tool call): ask once more.
    if parse_doc(&answer).is_none() && !cancel.load(Ordering::Relaxed) {
        tracing::info!(
            document = name,
            "extraction answer wasn't JSON; asking again"
        );
        messages.push(ChatMessage::new("assistant", answer.trim()));
        messages.push(ChatMessage::new(
            "user",
            "That was not the JSON object asked for. There are no tools here: reply with only \
             the JSON object for this document.",
        ));
        answer = ask(messages)?;
    }
    let mut doc = parse_doc(&answer)
        .ok_or_else(|| anyhow::anyhow!("the model's answer was not the JSON asked for"))?;
    if let Some(v) = super::parse::first_json(&answer)
        .or_else(|| super::parse::first_json(&repair_quotes(&answer)))
    {
        assign_contributor(&mut doc, &v, text);
    }
    unglue_box_numbers(&mut doc, text);
    flag_box_numbers(&mut doc);
    apply_rules(&mut doc, text);
    Ok(doc)
}

/// The `files` argument: "a.pdf; b.pdf", one name per line, or a JSON list.
fn named_files(v: &Value) -> Vec<String> {
    let items: Vec<String> = match v {
        Value::Array(a) => a
            .iter()
            .filter_map(|x| x.as_str().map(String::from))
            .collect(),
        Value::String(s) => s.split([';', '\n', '|']).map(String::from).collect(),
        _ => Vec::new(),
    };
    items
        .into_iter()
        .map(|f| f.trim().trim_matches(['"', '\'']).trim().to_string())
        .filter(|f| !f.is_empty())
        .collect()
}

/// Checks and tax rules done in code rather than left to the model: ids and receipt numbers
/// kept only if the text shows them, an RRSP receipt given to its contributor with the year each
/// contribution is deductible for, and dividend boxes that must agree.
fn apply_rules(doc: &mut Doc, text: &str) {
    doc.person_id = slips::verified_id(&doc.person_id, text);
    doc.receipt_no = slips::verified_receipt(&doc.receipt_no, text);
    doc.currency = doc.currency.trim().to_ascii_uppercase();
    if !doc.currency.chars().all(|c| c.is_ascii_alphabetic()) || doc.currency.len() != 3 {
        doc.currency.clear();
    }
    if slips::is_retirement(&doc.kind) {
        // A receipt's own copies repeat the total; keep the total when there is one.
        if doc.amounts.len() > 1
            && doc
                .amounts
                .iter()
                .any(|(l, _)| l.to_lowercase().contains("total"))
        {
            doc.amounts
                .retain(|(l, _)| l.to_lowercase().contains("total"));
        }
        doc.deduct_for = if slips::is_rrsp(&doc.kind) {
            // Canada's 60-day rule, from the receipt's own wording.
            let whole = slips::rrsp_year(text);
            let stated = slips::rrsp_year_with(&format!("{} {}", doc.period, doc.notes), doc.year);
            doc.amounts
                .iter()
                .map(|(l, a)| {
                    slips::rrsp_year(l)
                        .or(whole)
                        .or_else(|| slips::rrsp_column_year(text, *a, doc.year))
                        .or(stated)
                })
                .collect()
        } else {
            // Elsewhere the form states the tax year (e.g. Form 5498 "IRA contributions for 2025").
            vec![doc.year; doc.amounts.len()]
        };
    } else {
        doc.annuitant.clear();
    }
    if doc.currency.is_empty()
        && let Some(c) = slips::t5_currency(&doc.kind, text)
    {
        doc.currency = c;
    }
    if let Some(note) = slips::relabel_dividends(&doc.kind, &mut doc.amounts) {
        doc.notes = if doc.notes.is_empty() {
            note
        } else {
            format!("{}. {note}", doc.notes)
        };
    }
    doc.problems = slips::dividend_problems(&doc.kind, &doc.amounts);
}

/// Pull an RRSP receipt's contributor into `person` (the deduction is theirs) and keep the
/// annuitant only for a spousal plan.
fn assign_contributor(doc: &mut Doc, v: &Value, text: &str) {
    let s = |k: &str| v[k].as_str().unwrap_or("").trim().to_string();
    if !slips::is_retirement(&doc.kind) {
        return;
    }
    let contributor = s("contributor");
    let cid = slips::verified_id(&s("contributor_id"), text);
    if !contributor.is_empty() && !slips::is_same_as(&contributor) {
        doc.person = contributor;
        doc.person_id = cid.clone();
    }
    let annuitant = s("annuitant");
    let aid = slips::verified_id(&s("annuitant_id"), text);
    let different = if !aid.is_empty() && !doc.person_id.is_empty() {
        aid != doc.person_id
    } else {
        slips::name_key(&annuitant) != slips::name_key(&doc.person)
    };
    if !slips::is_same_as(&annuitant) && different {
        doc.annuitant = annuitant;
    }
}

/// Documents for the same person whose figures are all on another document (an issuer's
/// summary of a slip, a scan and a download of the same slip) are counted once.
fn same_figures(docs: &mut Vec<(String, Doc)>, duplicates: &mut Vec<(String, String)>) {
    let cents = |d: &Doc| {
        let mut v: Vec<i64> = d
            .amounts
            .iter()
            .map(|(_, a)| (a * 100.0).round() as i64)
            .collect();
        v.sort();
        v
    };
    let contains = |big: &[i64], small: &[i64]| {
        let mut big = big.to_vec();
        small.iter().all(|x| match big.iter().position(|y| y == x) {
            Some(i) => {
                big.remove(i);
                true
            }
            None => false,
        })
    };
    let mut drop: Vec<(usize, usize)> = Vec::new();
    for j in 0..docs.len() {
        let cj = cents(&docs[j].1);
        if cj.len() < 2 || cj.iter().all(|c| *c == 0) {
            continue;
        }
        for i in 0..docs.len() {
            if i == j || drop.iter().any(|(d, _)| *d == i) {
                continue;
            }
            let (a, b) = (&docs[i].1, &docs[j].1);
            let same_person = (!a.person_id.is_empty() && a.person_id == b.person_id)
                || slips::name_key(&a.person) == slips::name_key(&b.person);
            let ci = cents(a);
            // j's figures all on i; when both hold the same, keep the earlier.
            if same_person && contains(&ci, &cj) && (ci.len() > cj.len() || i < j) {
                drop.push((j, i));
                break;
            }
        }
    }
    drop.sort_by_key(|d| std::cmp::Reverse(d.0));
    for (j, i) in drop {
        let first = docs[i].0.clone();
        let (name, _) = docs.remove(j);
        duplicates.push((name, format!("{first} (same figures)")));
    }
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
        person_id: s("person_id"),
        receipt_no: s("receipt_no"),
        currency: s("currency"),
        ..Default::default()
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

/// One display name per person: documents with the same SIN digits, or the same name words, are
/// the same person ("SMITH, Jane" and "Jane Smith").
fn people(docs: &[(String, Doc)]) -> Vec<String> {
    let mut clusters: Vec<(Vec<String>, Vec<String>, String)> = Vec::new(); // ids, keys, name
    let mut out = Vec::new();
    for (_, d) in docs {
        let key = slips::name_key(&d.person);
        if key.is_empty() && d.person_id.is_empty() {
            out.push("(no name)".to_string());
            continue;
        }
        let found = clusters.iter().position(|(ids, keys, _)| {
            (!d.person_id.is_empty() && ids.contains(&d.person_id))
                || (!key.is_empty() && keys.contains(&key))
        });
        let i = match found {
            Some(i) => i,
            None => {
                clusters.push((Vec::new(), Vec::new(), d.person.clone()));
                clusters.len() - 1
            }
        };
        let c = &mut clusters[i];
        if !d.person_id.is_empty() && !c.0.contains(&d.person_id) {
            c.0.push(d.person_id.clone());
        }
        if !key.is_empty() && !c.1.contains(&key) {
            c.1.push(key);
        }
        out.push(c.2.clone());
    }
    out
}

fn report(
    base: &Path,
    docs: &[(String, Doc)],
    duplicates: &[(String, String)],
    unreadable: &[(String, String)],
    more: usize,
    country: Option<&str>,
) -> String {
    let mut s = format!(
        "Read {} documents in {}, one at a time ({} duplicates not counted, {} unreadable).\n",
        docs.len(),
        base.display(),
        duplicates.len(),
        unreadable.len()
    );
    let who = people(docs);
    let home = slips::home_currency(
        country,
        docs.iter()
            .map(|(_, d)| (d.kind.as_str(), d.currency.as_str())),
    );
    let foreign = |d: &Doc| home.is_some_and(|h| !d.currency.is_empty() && d.currency != h);

    // Totals: the same box of the same kind of document for the same person, added up.
    let mut totals: BTreeMap<(String, String, String), (f64, usize)> = BTreeMap::new();
    for ((_, d), person) in docs.iter().zip(&who) {
        let kind = if foreign(d) {
            format!("{} (in {})", d.kind, d.currency)
        } else {
            d.kind.clone()
        };
        for (label, amount) in &d.amounts {
            let e = totals
                .entry((person.clone(), kind.clone(), label.clone()))
                .or_insert((0.0, 0));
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

    // Retirement contributions: by contributor and the year they are deductible for.
    let mut rrsp: BTreeMap<(String, Option<i64>), (f64, Vec<String>)> = BTreeMap::new();
    let any_rrsp = docs.iter().any(|(_, d)| slips::is_rrsp(&d.kind));
    for ((name, d), person) in docs.iter().zip(&who) {
        if !slips::is_retirement(&d.kind) {
            continue;
        }
        for (i, (_, amount)) in d.amounts.iter().enumerate() {
            let year = d.deduct_for.get(i).copied().flatten();
            let e = rrsp.entry((person.clone(), year)).or_default();
            e.0 += amount;
            let spousal = if d.annuitant.is_empty() {
                String::new()
            } else {
                format!(", spousal: into {}'s plan", d.annuitant)
            };
            e.1.push(format!("{} {}{spousal}", money(*amount), name));
        }
    }
    if !rrsp.is_empty() {
        s.push_str(
            "\n## Retirement plan contributions by contributor and tax year (added up by \
             rustAI)\nUse these contributors and years as they are, even if the question assumes \
             otherwise: they follow the tax rules from what each receipt shows. The deduction \
             belongs to the contributor (who paid), also when the plan is a spouse's: the plan's \
             owner does not claim it, and it is not on the owner's return. Each is limited by the \
             contributor's own contribution or deduction limit.\n",
        );
        if any_rrsp {
            s.push_str(
                "Canada (RRSP): a contribution made from March to December of a year, or in the \
                 first 60 days of the next year, is deductible for that year; rustAI worked out \
                 the year from each receipt's period.\n",
            );
        }
        for ((person, year), (sum, items)) in &rrsp {
            let y = year.map_or(
                "tax year not clear from the receipt: check its period".into(),
                |y| format!("for {y}"),
            );
            s.push_str(&format!(
                "- {person}, {y}: {} ({})\n",
                money(*sum),
                items.join("; ")
            ));
        }
        // Spelled out for the plan's owner too: models asked about the owner's return count
        // a spouse's contribution there unless told plainly.
        let mut into: BTreeMap<(String, String), f64> = BTreeMap::new();
        for ((_, d), person) in docs.iter().zip(&who) {
            if slips::is_retirement(&d.kind) && !d.annuitant.is_empty() {
                *into
                    .entry((d.annuitant.clone(), person.clone()))
                    .or_default() += d.amounts.iter().map(|(_, a)| a).sum::<f64>();
            }
        }
        for ((owner, payer), sum) in &into {
            s.push_str(&format!(
                "- Not deductible by {owner}: {} paid into {owner}'s plan by {payer} is {payer}'s \
                 deduction, not {owner}'s\n",
                money(*sum)
            ));
        }
    }

    let problems: Vec<_> = docs
        .iter()
        .filter(|(_, d)| !d.problems.is_empty())
        .collect();
    if !problems.is_empty() {
        s.push_str(
            "\n## Figures that don't agree (probably misread: read_file these documents and \
             correct them before using them)\n",
        );
        for (name, d) in problems {
            for p in &d.problems {
                s.push_str(&format!("- {name}: {p}\n"));
            }
        }
    }
    let other: Vec<_> = docs.iter().filter(|(_, d)| foreign(d)).collect();
    if let (false, Some(home)) = (other.is_empty(), home) {
        s.push_str(&format!(
            "\n## Amounts not in {home} (convert them to {home} before using them, at the rate \
             the tax authority accepts, usually its yearly average or the rate on the day \
             received, and say which rate you used)\n"
        ));
        for (name, d) in other {
            s.push_str(&format!("- {name}: in {}\n", d.currency));
        }
    }

    s.push_str("\n## Documents\n");
    for ((name, d), person) in docs.iter().zip(&who) {
        let mut head = vec![if d.kind.is_empty() {
            "?".into()
        } else {
            d.kind.clone()
        }];
        for part in [person, &d.issuer, &d.period] {
            if !part.is_empty() && part != "(no name)" {
                head.push(part.clone());
            }
        }
        if let Some(y) = d.year {
            head.push(y.to_string());
        }
        if !d.annuitant.is_empty() {
            head.push(format!("spousal RRSP, annuitant {}", d.annuitant));
        }
        if !d.currency.is_empty() {
            head.push(format!("in {}", d.currency));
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
        s.push_str("\n## Duplicates (copies of another document; not counted)\n");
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
        "\nThis report covers every document above: answer from it now, without reading them \
         again, and take RRSP deductions from the RRSP section. The amounts were copied by the \
         model one document at a time and may still contain reading mistakes: read_file only a \
         document listed under \"don't agree\" or whose figure looks wrong.",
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
            None,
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

    /// The IG receipt as the model reads it: John pays into Jane's plan.
    fn spousal_receipt() -> (Doc, &'static str) {
        let text = "IG WEALTH MANAGEMENT RETIREMENT SAVINGS PLAN CONTRIBUTIONS DURING THE \
                    FIRST 60 DAYS OF 2026 06 MAR 2026 300.00 300000001 900-111-102 900-555-017 \
                    0009902 SMITH, JOHN SMITH, JANE";
        let answer = r#"{"type":"RRSP receipt","person":"Jane Smith","person_id":"900-555-017",
            "contributor":"SMITH, JOHN","contributor_id":"900-111-102",
            "annuitant":"SMITH, JANE","annuitant_id":"900-555-017","receipt_no":"0009902",
            "issuer":"B2B Trustco","year":2026,"period":"first 60 days of 2026",
            "amounts":[{"label":"Contribution","amount":300.00}],"notes":""}"#;
        let mut d = parse_doc(answer).unwrap();
        assign_contributor(
            &mut d,
            &super::super::parse::first_json(answer).unwrap(),
            text,
        );
        apply_rules(&mut d, text);
        (d, text)
    }

    #[test]
    fn rrsp_goes_to_the_contributor_for_the_right_year() {
        let (d, _) = spousal_receipt();
        assert_eq!(d.person, "SMITH, JOHN");
        assert_eq!(d.person_id, "102");
        assert_eq!(d.annuitant, "SMITH, JANE");
        assert_eq!(d.receipt_no, "9902");
        // Paid in the first 60 days of 2026: deductible for 2025.
        assert_eq!(d.deduct_for, vec![Some(2025)]);

        // Own plan, Tangerine's two-column receipt: the model names the column.
        let text = "During the First 60 Days During the Remainder of the Year $50.00 900 555 017 \
                    900 555 017 7100001 2026 Jane Smith";
        let answer = r#"{"type":"RRSP receipt","person":"Jane Smith","contributor":"Jane Smith",
            "contributor_id":"900 555 017","annuitant":"Jane Smith","annuitant_id":"900 555 017",
            "receipt_no":"7100001","year":2026,"period":"first 60 days column, 2026",
            "amounts":[{"label":"Contribution","amount":50}]}"#;
        let mut d = parse_doc(answer).unwrap();
        assign_contributor(
            &mut d,
            &super::super::parse::first_json(answer).unwrap(),
            text,
        );
        apply_rules(&mut d, text);
        assert_eq!(d.annuitant, "", "own plan, not spousal");
        assert_eq!(d.deduct_for, vec![Some(2025)]);

        // In the report: the spousal contribution under John, with his other receipt.
        let own = Doc {
            kind: "RRSP receipt".into(),
            person: "John Smith".into(),
            person_id: "102".into(),
            amounts: vec![("Contribution".into(), 20000.00)],
            deduct_for: vec![Some(2025)],
            ..Default::default()
        };
        let (sp, _) = spousal_receipt();
        let r = report(
            Path::new("t"),
            &[("sun.pdf".into(), own), ("ig.pdf".into(), sp)],
            &[],
            &[],
            0,
            None,
        );
        assert!(r.contains("- John Smith, for 2025: 20,300.00"), "{r}");
        assert!(r.contains("spousal: into SMITH, JANE's plan"), "{r}");
        assert!(
            r.contains("- Not deductible by SMITH, JANE: 300.00 paid into"),
            "{r}"
        );
    }

    #[test]
    fn summaries_and_foreign_slips() {
        let t3 = Doc {
            kind: "T3".into(),
            person: "JANE JOHN SMITH".into(),
            person_id: "017".into(),
            amounts: vec![
                ("49".into(), 50.00),
                ("50".into(), 69.00),
                ("51".into(), 10.36),
                ("25".into(), 58.40),
                ("34".into(), 16.25),
            ],
            ..Default::default()
        };
        let summary = Doc {
            kind: "statement".into(),
            person: "Jane John Smith".into(),
            amounts: vec![
                ("FED 49".into(), 50.00),
                ("FED 50".into(), 69.00),
                ("FED 34".into(), 16.25),
            ],
            ..Default::default()
        };
        let mut docs = vec![("T3.pdf".into(), t3), ("T3-2.pdf".into(), summary)];
        let mut dups = Vec::new();
        same_figures(&mut docs, &mut dups);
        assert_eq!(docs.len(), 1);
        assert_eq!(
            dups,
            vec![("T3-2.pdf".to_string(), "T3.pdf (same figures)".to_string())]
        );

        let usd = Doc {
            kind: "T5".into(),
            person: "John Smith".into(),
            currency: "USD".into(),
            amounts: vec![
                ("24".into(), 5000.00),
                ("25".into(), 6900.00),
                ("26".into(), 1036.37),
            ],
            ..Default::default()
        };
        let r = report(
            Path::new("t"),
            &[("div.pdf".into(), usd)],
            &[],
            &[],
            0,
            None,
        );
        assert!(r.contains("T5 (in USD) | 24: 5,000.00"), "{r}");
        assert!(
            r.contains("## Amounts not in CAD") && r.contains("div.pdf: in USD"),
            "{r}"
        );
        // Its boxes agree, so no misreading is reported.
        assert!(!r.contains("## Figures that don't agree"), "{r}");
    }

    #[test]
    fn long_layouts_are_squeezed_not_cut() {
        let page = format!("Contribution{}100.00\n\n\n", " ".repeat(3000));
        let doc = format!(
            "{}Contribution Dec 31 2025{}2,200.00\n",
            page.repeat(5),
            " ".repeat(3000)
        );
        let s = squeeze(&doc, 12_000);
        assert!(
            s.contains("2,200.00") && s.matches("100.00").count() == 5,
            "{s}"
        );
        assert_eq!(squeeze("short  text", 100), "short  text");
    }

    #[test]
    fn named_files_argument() {
        assert_eq!(
            named_files(&Value::String("'a.pdf'; b c.pdf ;".into())),
            vec!["a.pdf", "b c.pdf"]
        );
        assert_eq!(
            named_files(&serde_json::json!(["x.pdf", "y.pdf"])),
            vec!["x.pdf", "y.pdf"]
        );
        assert!(named_files(&Value::Null).is_empty());
    }
}
