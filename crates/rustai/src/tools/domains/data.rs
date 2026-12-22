//! Regex, JSON, YAML and CSV utilities (RegexTool + JsonTool + CsvTool).

use anyhow::{Result, anyhow, bail};
use serde_json::{Map, Value, json};

use super::util::{clip, heading};
use crate::tools::{Access, Args, Ctx, Tool, Ty, opt, req};

pub fn tools() -> Vec<Tool> {
    vec![
        Tool {
            name: "regex_test",
            group: "regex",
            description: "Test a regular expression (lookaround and backreferences supported) against text: every match with position and capture groups.",
            keywords: "regex regular expression test match pattern capture groups",
            params: vec![
                req("pattern", Ty::Str, "the regex"),
                req("input", Ty::Str, "text to search"),
                opt(
                    "flags",
                    Ty::Str,
                    "i (ignore case), m (multiline), s (dot matches newline), x (verbose)",
                ),
            ],
            access: Access::Pure,
            run: regex_test,
        },
        Tool {
            name: "regex_replace",
            group: "regex",
            description: "Regex find-and-replace. Use $1 / ${name} for groups.",
            keywords: "regex replace substitute find and replace pattern",
            params: vec![
                req("pattern", Ty::Str, "the regex"),
                req("replacement", Ty::Str, "replacement ($1, ${name})"),
                req("input", Ty::Str, "text"),
                opt(
                    "replaceAll",
                    Ty::Bool,
                    "all matches (default true) or only the first",
                ),
                opt("flags", Ty::Str, "i, m, s, x"),
            ],
            access: Access::Pure,
            run: regex_replace,
        },
        Tool {
            name: "regex_explain",
            group: "regex",
            description: "Explain a regular expression token by token in plain English.",
            keywords: "regex explain what does this regular expression mean breakdown",
            params: vec![req("pattern", Ty::Str, "the regex")],
            access: Access::Pure,
            run: regex_explain,
        },
        Tool {
            name: "json_validate",
            group: "json",
            description: "Validate JSON and pretty-print it; on error show the line/column with context. Reports structure statistics.",
            keywords: "json validate pretty print format check syntax error lint",
            params: vec![req("json", Ty::Str, "the JSON text")],
            access: Access::Pure,
            run: json_validate,
        },
        Tool {
            name: "json_query",
            group: "json",
            description: "Extract values from JSON by path: 'a.b', 'items[0].price', 'users[*].email', 'items[-1]', '$.a.b'.",
            keywords: "json query path extract value field jsonpath",
            params: vec![
                req("json", Ty::Str, "the JSON"),
                req("path", Ty::Str, "path expression"),
            ],
            access: Access::Pure,
            run: json_query,
        },
        Tool {
            name: "json_diff",
            group: "json",
            description: "Compare two JSON documents: added, removed and changed values with their paths.",
            keywords: "json diff compare difference changes two documents",
            params: vec![
                req("json1", Ty::Str, "original"),
                req("json2", Ty::Str, "modified"),
            ],
            access: Access::Pure,
            run: json_diff,
        },
        Tool {
            name: "json_transform",
            group: "json",
            description: "Transform JSON: minify, pretty, sort_keys, flatten (dotted keys), unflatten, or schema (infer a JSON Schema).",
            keywords: "json minify sort keys flatten unflatten schema infer transform",
            params: vec![
                req("json", Ty::Str, "the JSON"),
                req("operation", Ty::Str, "operation").one_of(&[
                    "minify",
                    "pretty",
                    "sort_keys",
                    "flatten",
                    "unflatten",
                    "schema",
                ]),
            ],
            access: Access::Pure,
            run: json_transform,
        },
        Tool {
            name: "yaml_to_json",
            group: "json",
            description: "Convert YAML to JSON.",
            keywords: "yaml to json convert yml",
            params: vec![req("yaml", Ty::Str, "the YAML")],
            access: Access::Pure,
            run: yaml_to_json,
        },
        Tool {
            name: "json_to_yaml",
            group: "json",
            description: "Convert JSON to YAML.",
            keywords: "json to yaml convert yml",
            params: vec![req("json", Ty::Str, "the JSON")],
            access: Access::Pure,
            run: json_to_yaml,
        },
        Tool {
            name: "csv_to_json",
            group: "csv",
            description: "Parse CSV (delimiter auto-detected: , ; tab |) into JSON: objects when there is a header, arrays otherwise. Numbers and booleans are typed.",
            keywords: "csv to json parse convert comma separated tsv",
            params: vec![
                req("csv", Ty::Str, "the CSV text"),
                opt(
                    "hasHeader",
                    Ty::Bool,
                    "first row is a header (default true)",
                ),
            ],
            access: Access::Pure,
            run: csv_to_json,
        },
        Tool {
            name: "json_to_csv",
            group: "csv",
            description: "Convert a JSON array of objects (nested objects flattened to dotted columns) or arrays to CSV.",
            keywords: "json to csv convert export spreadsheet",
            params: vec![req("json", Ty::Str, "JSON array")],
            access: Access::Pure,
            run: json_to_csv,
        },
        Tool {
            name: "csv_stats",
            group: "csv",
            description: "Profile CSV data: rows, columns, per-column type, empties, unique values, min/max/mean/median for numbers, top values.",
            keywords: "csv statistics analyze columns profile summary data",
            params: vec![
                req("csv", Ty::Str, "the CSV text"),
                opt(
                    "hasHeader",
                    Ty::Bool,
                    "first row is a header (default true)",
                ),
            ],
            access: Access::Pure,
            run: csv_stats,
        },
        Tool {
            name: "csv_group",
            group: "csv",
            description: "Group a CSV file's rows and total them, like a pivot table or SQL GROUP BY: sum, average, count, min or max of a column, or of two columns multiplied (units*price), per value of one or more columns (month(date) and year(date) group dates by month or year). Exact for any number of rows: use it instead of adding numbers by hand.",
            keywords: "csv group by pivot total sum per region month category aggregate revenue average count breakdown",
            params: vec![
                opt("path", Ty::Str, "CSV or TSV file"),
                opt("csv", Ty::Str, "the CSV text, instead of path"),
                opt(
                    "groupBy",
                    Ty::Str,
                    "columns to group by, comma-separated, e.g. region or month(date),product; leave out for one grand total",
                ),
                req(
                    "value",
                    Ty::Str,
                    "column to total, or two multiplied: units*unit_price",
                ),
                opt("agg", Ty::Str, "sum (default), avg, count, min or max"),
            ],
            access: Access::ReadFiles,
            run: csv_group,
        },
    ]
}

/// The value of a group-by key for one row: a column, or month(col) / year(col) of a date.
fn group_key(h: &[String], row: &[String], key: &str) -> Result<String> {
    let key = key.trim();
    let (f, col) = match key.split_once('(') {
        Some((f, rest)) => (f.trim().to_lowercase(), rest.trim_end_matches(')').trim()),
        None => (String::new(), key),
    };
    let i = column_index(h, col)?;
    let v = row.get(i).map(|s| s.as_str()).unwrap_or("");
    Ok(match f.as_str() {
        "" => v.to_string(),
        "month" | "year" => {
            let d = chrono::NaiveDate::parse_from_str(v.get(..10).unwrap_or(v), "%Y-%m-%d")
                .or_else(|_| chrono::NaiveDate::parse_from_str(v, "%m/%d/%Y"))
                .or_else(|_| chrono::NaiveDate::parse_from_str(v, "%d.%m.%Y"))
                .map_err(|_| anyhow!("'{v}' in column {col} is not a date"))?;
            if f == "month" {
                d.format("%Y-%m").to_string()
            } else {
                d.format("%Y").to_string()
            }
        }
        _ => bail!("unknown function {f}(): use month(column) or year(column)"),
    })
}

fn column_index(h: &[String], col: &str) -> Result<usize> {
    h.iter()
        .position(|c| c.eq_ignore_ascii_case(col.trim()))
        .ok_or_else(|| {
            anyhow!(
                "no column '{}'; the columns are: {}",
                col.trim(),
                h.join(", ")
            )
        })
}

fn csv_group(ctx: &Ctx, a: &Args) -> Result<String> {
    let text = match a.opt_str("path") {
        Some(p) if !p.trim().is_empty() => {
            let path = ctx.readable(&p)?;
            std::fs::read_to_string(&path).map_err(|e| {
                anyhow!(
                    "can't read {} as text ({e}); for Excel use excel_analyze_data",
                    path.display()
                )
            })?
        }
        _ => a.str("csv")?,
    };
    let (h, rows) = read_csv(&text, true)?;
    let keys: Vec<String> = a
        .opt_str("groupBy")
        .unwrap_or_default()
        .split(',')
        .map(|k| k.trim().to_string())
        .filter(|k| !k.is_empty())
        .collect();
    let value = a.str("value")?;
    let cols: Vec<usize> = value
        .split('*')
        .map(|c| column_index(&h, c))
        .collect::<Result<_>>()?;
    let agg = a
        .opt_str("agg")
        .unwrap_or_else(|| "sum".into())
        .to_lowercase();
    let num = |s: &str| s.replace([',', '$', '%', ' '], "").parse::<f64>().ok();
    // Per group: count, sum, min, max.
    let mut groups: std::collections::BTreeMap<Vec<String>, (usize, f64, f64, f64)> =
        Default::default();
    let mut skipped = 0;
    for row in &rows {
        let key = keys
            .iter()
            .map(|k| group_key(&h, row, k))
            .collect::<Result<Vec<_>>>()?;
        let v = cols
            .iter()
            .map(|&i| row.get(i).and_then(|s| num(s)))
            .try_fold(1.0, |acc, x| x.map(|x| acc * x));
        let Some(v) = v else {
            skipped += 1;
            continue;
        };
        let g = groups
            .entry(key)
            .or_insert((0, 0.0, f64::INFINITY, f64::NEG_INFINITY));
        g.0 += 1;
        g.1 += v;
        g.2 = g.2.min(v);
        g.3 = g.3.max(v);
    }
    let pick = |&(n, sum, min, max): &(usize, f64, f64, f64)| -> Result<f64> {
        Ok(match agg.as_str() {
            "sum" | "total" => sum,
            "avg" | "mean" | "average" => sum / n.max(1) as f64,
            "count" => n as f64,
            "min" => min,
            "max" => max,
            _ => bail!("agg must be sum, avg, count, min or max"),
        })
    };
    let label = if keys.is_empty() {
        "all rows".to_string()
    } else {
        keys.join(" | ")
    };
    let mut s = heading("CSV Group") + &format!("{agg} of {value} by {label}\n\n");
    let mut results = Vec::new();
    for (k, g) in &groups {
        let v = pick(g)?;
        results.push((k, v));
        let name = if k.is_empty() {
            "all rows".to_string()
        } else {
            k.join(" | ")
        };
        s += &format!(
            "{name}: {} ({} rows)\n",
            crate::tools::fmt_num(round2(v)),
            g.0
        );
    }
    if keys.is_empty() || agg == "sum" || agg == "count" {
        let total: f64 = groups
            .values()
            .map(|g| if agg == "count" { g.0 as f64 } else { g.1 })
            .sum();
        s += &format!("\nTotal: {}\n", crate::tools::fmt_num(round2(total)));
    }
    if results.len() > 1
        && let (Some(hi), Some(lo)) = (
            results.iter().max_by(|a, b| a.1.total_cmp(&b.1)),
            results.iter().min_by(|a, b| a.1.total_cmp(&b.1)),
        )
    {
        s += &format!(
            "Highest: {} ({})  Lowest: {} ({})\n",
            hi.0.join(" | "),
            crate::tools::fmt_num(round2(hi.1)),
            lo.0.join(" | "),
            crate::tools::fmt_num(round2(lo.1))
        );
    }
    if skipped > 0 {
        s += &format!("{skipped} rows had no number in {value} and were left out\n");
    }
    Ok(s)
}

fn round2(x: f64) -> f64 {
    (x * 100.0).round() / 100.0
}

// ── Regex ───────────────────────────────────────────────────────────────────

fn build_regex(pattern: &str, flags: Option<String>) -> Result<fancy_regex::Regex> {
    let f = flags.unwrap_or_default().to_lowercase();
    fancy_regex::RegexBuilder::new(pattern)
        .case_insensitive(f.contains('i'))
        .multi_line(f.contains('m'))
        .dot_matches_new_line(f.contains('s'))
        .ignore_whitespace(f.contains('x'))
        .backtrack_limit(1_000_000)
        .build()
        .map_err(|e| anyhow!("invalid regex: {e}"))
}

fn regex_test(_: &Ctx, a: &Args) -> Result<String> {
    let pattern = a.str("pattern")?;
    let input = a.str("input")?;
    let re = build_regex(&pattern, a.opt_str("flags"))?;
    let names: Vec<Option<String>> = re.capture_names().map(|n| n.map(String::from)).collect();
    let mut s = heading("Regex Test")
        + &format!(
            "Pattern: {pattern}\nInput: {} chars\n\n",
            input.chars().count()
        );
    let mut n = 0;
    for c in re.captures_iter(&input) {
        let c = c.map_err(|e| anyhow!("regex aborted: {e} (catastrophic backtracking?)"))?;
        n += 1;
        if n > 100 {
            s += "… more than 100 matches, stopping\n";
            break;
        }
        let m = c.get(0).unwrap();
        let col = input[..m.start()].chars().count();
        let line = input[..m.start()].matches('\n').count() + 1;
        s += &format!(
            "Match {n}: {:?} at {col}–{} (line {line})\n",
            clip(m.as_str(), 200),
            col + m.as_str().chars().count()
        );
        for i in 1..c.len() {
            let label = names
                .get(i)
                .cloned()
                .flatten()
                .map(|x| format!("'{x}'"))
                .unwrap_or_else(|| i.to_string());
            match c.get(i) {
                Some(g) => s += &format!("  group {label}: {:?}\n", clip(g.as_str(), 200)),
                None => s += &format!("  group {label}: (no match)\n"),
            }
        }
    }
    if n == 0 {
        s += "No matches.";
    } else {
        s = s.replacen("\n\n", &format!("\nMatches: {}\n\n", n.min(100)), 1);
    }
    Ok(s.trim_end().to_string())
}

fn regex_replace(_: &Ctx, a: &Args) -> Result<String> {
    let pattern = a.str("pattern")?;
    let input = a.str("input")?;
    let rep = a.str("replacement")?;
    let re = build_regex(&pattern, a.opt_str("flags"))?;
    let all = a.bool_or("replaceAll", true)?;
    let count = re
        .find_iter(&input)
        .take(if all { usize::MAX } else { 1 })
        .filter(|m| m.is_ok())
        .count();
    let out = re
        .try_replacen(&input, if all { 0 } else { 1 }, rep.as_str())
        .map_err(|e| anyhow!("regex aborted: {e}"))?;
    Ok(format!(
        "{}Replacements: {count}\n\nResult:\n{out}",
        heading("Regex Replace")
    ))
}

fn class_desc(c: char) -> Option<&'static str> {
    Some(match c {
        'd' => "a digit (0-9)",
        'D' => "a non-digit",
        'w' => "a word character (letter, digit, _)",
        'W' => "a non-word character",
        's' => "whitespace",
        'S' => "non-whitespace",
        'b' => "a word boundary",
        'B' => "a non-word-boundary",
        'n' => "a newline",
        't' => "a tab",
        'r' => "a carriage return",
        'A' => "the start of the text",
        'z' | 'Z' => "the end of the text",
        _ => return None,
    })
}

fn regex_explain(_: &Ctx, a: &Args) -> Result<String> {
    let p = a.str("pattern")?;
    fancy_regex::Regex::new(&p).map_err(|e| anyhow!("invalid regex: {e}"))?;
    let ch: Vec<char> = p.chars().collect();
    let mut out = heading("Regex Explained") + &format!("Pattern: {p}\n\n");
    let mut depth = 0usize;
    let mut i = 0;
    let mut group_no = 0;
    while i < ch.len() {
        let start = i;
        let indent = "  ".repeat(depth);
        let desc: String = match ch[i] {
            '^' => "start of line/text".into(),
            '$' => "end of line/text".into(),
            '.' => "any character (except newline)".into(),
            '|' => "OR — alternatively match what follows".into(),
            '\\' if i + 1 < ch.len() => {
                i += 1;
                let c = ch[i];
                if c == 'p' || c == 'P' {
                    let end = ch[i..]
                        .iter()
                        .position(|x| *x == '}')
                        .map(|e| i + e)
                        .unwrap_or(i);
                    let prop: String = ch[i + 1..=end].iter().collect();
                    i = end;
                    format!(
                        "a character {}in Unicode class {prop}",
                        if c == 'P' { "NOT " } else { "" }
                    )
                } else if c.is_ascii_digit() {
                    format!("the same text matched by group {c} (backreference)")
                } else {
                    class_desc(c)
                        .map(String::from)
                        .unwrap_or_else(|| format!("the literal character '{c}'"))
                }
            }
            '[' => {
                let mut j = i + 1;
                if j < ch.len() && ch[j] == '^' {
                    j += 1;
                }
                if j < ch.len() && ch[j] == ']' {
                    j += 1;
                }
                while j < ch.len() && ch[j] != ']' {
                    if ch[j] == '\\' {
                        j += 1;
                    }
                    j += 1;
                }
                let body: String = ch[i + 1..j.min(ch.len())].iter().collect();
                i = j;
                match body.strip_prefix('^') {
                    Some(b) => format!("any character NOT in [{b}]"),
                    None => format!("one character from [{body}]"),
                }
            }
            '(' => {
                let rest: String = ch[i..ch.len().min(i + 4)].iter().collect();
                depth += 1;
                if rest.starts_with("(?:") {
                    i += 2;
                    "start of non-capturing group".into()
                } else if rest.starts_with("(?=") {
                    i += 2;
                    "start of lookahead: must be followed by".into()
                } else if rest.starts_with("(?!") {
                    i += 2;
                    "start of negative lookahead: must NOT be followed by".into()
                } else if rest.starts_with("(?<=") {
                    i += 3;
                    "start of lookbehind: must be preceded by".into()
                } else if rest.starts_with("(?<!") {
                    i += 3;
                    "start of negative lookbehind: must NOT be preceded by".into()
                } else if rest.starts_with("(?P<") || rest.starts_with("(?<") {
                    let end = ch[i..]
                        .iter()
                        .position(|x| *x == '>')
                        .map(|e| i + e)
                        .unwrap_or(i);
                    let name: String = ch[i..=end]
                        .iter()
                        .collect::<String>()
                        .trim_start_matches("(?P<")
                        .trim_start_matches("(?<")
                        .trim_end_matches('>')
                        .to_string();
                    i = end;
                    group_no += 1;
                    format!("start of capture group {group_no} named '{name}'")
                } else if rest.starts_with("(?") {
                    let end = ch[i..]
                        .iter()
                        .position(|x| *x == ')' || *x == ':')
                        .map(|e| i + e)
                        .unwrap_or(i);
                    let flags: String = ch[i + 2..end].iter().collect();
                    if ch.get(end) == Some(&')') {
                        depth -= 1;
                    }
                    i = end;
                    format!(
                        "inline flags '{flags}' (i=ignore case, m=multiline, s=dot-all, x=verbose)"
                    )
                } else {
                    group_no += 1;
                    format!("start of capture group {group_no}")
                }
            }
            ')' => {
                depth = depth.saturating_sub(1);
                "end of group".into()
            }
            c => {
                let mut j = i;
                while j + 1 < ch.len()
                    && !"\\^$.|?*+()[]{}".contains(ch[j + 1])
                    && !(j + 2 < ch.len() && "?*+{".contains(ch[j + 2]))
                {
                    j += 1;
                }
                let lit: String = ch[i..=j].iter().collect();
                i = j;
                if lit.chars().count() == 1 {
                    format!("the character '{c}'")
                } else {
                    format!("the text \"{lit}\"")
                }
            }
        };
        i += 1;
        // Quantifier that follows.
        let mut q = String::new();
        if i < ch.len() {
            match ch[i] {
                '*' => q = "zero or more times".into(),
                '+' => q = "one or more times".into(),
                '?' => q = "optional (zero or one)".into(),
                '{' => {
                    if let Some(e) = ch[i..].iter().position(|x| *x == '}') {
                        let body: String = ch[i + 1..i + e].iter().collect();
                        q = match body.split_once(',') {
                            None => format!("exactly {body} times"),
                            Some((lo, "")) => format!("{lo} or more times"),
                            Some((lo, hi)) => format!("{lo} to {hi} times"),
                        };
                        i += e;
                    }
                }
                _ => {}
            }
            if !q.is_empty() {
                i += 1;
                if i < ch.len() && ch[i] == '?' {
                    q += " (lazy: as few as possible)";
                    i += 1;
                } else if i < ch.len() && ch[i] == '+' {
                    q += " (possessive)";
                    i += 1;
                }
            }
        }
        let tok: String = ch[start..i].iter().collect();
        out += &format!(
            "{indent}{tok:<14} {desc}{}\n",
            if q.is_empty() {
                String::new()
            } else {
                format!(", {q}")
            }
        );
    }
    Ok(out.trim_end().to_string())
}

// ── JSON ────────────────────────────────────────────────────────────────────

pub fn parse_json(s: &str) -> Result<Value> {
    serde_json::from_str(s.trim()).map_err(|e| {
        let line = s
            .trim()
            .lines()
            .nth(e.line().saturating_sub(1))
            .unwrap_or("");
        anyhow!(
            "invalid JSON at line {}, column {}: {e}\n  {}\n  {}^",
            e.line(),
            e.column(),
            clip(line, 120),
            " ".repeat(e.column().saturating_sub(1).min(120))
        )
    })
}

fn stats(v: &Value, depth: usize, acc: &mut (usize, usize, usize, usize)) {
    acc.3 = acc.3.max(depth);
    match v {
        Value::Object(m) => {
            acc.0 += 1;
            acc.2 += m.len();
            m.values().for_each(|x| stats(x, depth + 1, acc));
        }
        Value::Array(a) => {
            acc.1 += 1;
            a.iter().for_each(|x| stats(x, depth + 1, acc));
        }
        _ => {}
    }
}

fn json_validate(_: &Ctx, a: &Args) -> Result<String> {
    let v = parse_json(&a.str("json")?)?;
    let mut acc = (0, 0, 0, 0);
    stats(&v, 0, &mut acc);
    let pretty = serde_json::to_string_pretty(&v)?;
    Ok(format!(
        "{}Valid JSON ✓\nRoot: {}\nObjects: {}, arrays: {}, keys: {}, max depth: {}\n\n{}",
        heading("JSON Validation"),
        kind(&v),
        acc.0,
        acc.1,
        acc.2,
        acc.3,
        clip(&pretty, 20_000)
    ))
}

fn kind(v: &Value) -> &'static str {
    match v {
        Value::Null => "null",
        Value::Bool(_) => "boolean",
        Value::Number(n) if n.is_i64() || n.is_u64() => "integer",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}

enum Seg {
    Key(String),
    Index(i64),
    All,
}

fn parse_path(p: &str) -> Result<Vec<Seg>> {
    let p = p.trim().trim_start_matches('$').trim_start_matches('.');
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut chars = p.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '.' => {
                if !cur.is_empty() {
                    out.push(Seg::Key(std::mem::take(&mut cur)));
                }
            }
            '[' => {
                if !cur.is_empty() {
                    out.push(Seg::Key(std::mem::take(&mut cur)));
                }
                let mut inner = String::new();
                for d in chars.by_ref() {
                    if d == ']' {
                        break;
                    }
                    inner.push(d);
                }
                let inner = inner.trim().trim_matches(['"', '\'']).to_string();
                out.push(if inner == "*" {
                    Seg::All
                } else if let Ok(i) = inner.parse() {
                    Seg::Index(i)
                } else {
                    Seg::Key(inner)
                });
            }
            '*' if cur.is_empty() => out.push(Seg::All),
            _ => cur.push(c),
        }
    }
    if !cur.is_empty() {
        out.push(Seg::Key(cur));
    }
    Ok(out)
}

fn query<'a>(v: &'a Value, path: &[Seg]) -> Vec<&'a Value> {
    let Some((first, rest)) = path.split_first() else {
        return vec![v];
    };
    match (first, v) {
        (Seg::Key(k), Value::Object(m)) => m.get(k).map(|x| query(x, rest)).unwrap_or_default(),
        (Seg::Key(k), Value::Array(a)) => a
            .iter()
            .flat_map(|x| query(x, &[Seg::Key(k.clone())]))
            .flat_map(|x| query(x, rest))
            .collect(),
        (Seg::Index(i), Value::Array(a)) => {
            let idx = if *i < 0 { a.len() as i64 + i } else { *i };
            a.get(idx as usize)
                .filter(|_| idx >= 0)
                .map(|x| query(x, rest))
                .unwrap_or_default()
        }
        (Seg::All, Value::Array(a)) => a.iter().flat_map(|x| query(x, rest)).collect(),
        (Seg::All, Value::Object(m)) => m.values().flat_map(|x| query(x, rest)).collect(),
        _ => vec![],
    }
}

fn json_query(_: &Ctx, a: &Args) -> Result<String> {
    let v = parse_json(&a.str("json")?)?;
    let path = a.str("path")?;
    let hits = query(&v, &parse_path(&path)?);
    let mut s = heading("JSON Query") + &format!("Path: {path}\nResults: {}\n\n", hits.len());
    if hits.is_empty() {
        let keys = match &v {
            Value::Object(m) => format!(
                "top-level keys: {}",
                m.keys().cloned().collect::<Vec<_>>().join(", ")
            ),
            Value::Array(a) => format!("root is an array of {} items", a.len()),
            _ => String::new(),
        };
        s += &format!("Nothing matched. ({keys})");
    } else if hits.len() == 1 {
        s += &serde_json::to_string_pretty(hits[0])?;
    } else {
        s += &serde_json::to_string_pretty(&Value::Array(hits.into_iter().cloned().collect()))?;
    }
    Ok(clip(&s, 20_000))
}

fn diff(a: &Value, b: &Value, path: &str, out: &mut Vec<String>) {
    let p = |k: &str| {
        if path.is_empty() {
            k.to_string()
        } else {
            format!("{path}.{k}")
        }
    };
    match (a, b) {
        (Value::Object(x), Value::Object(y)) => {
            for (k, va) in x {
                match y.get(k) {
                    Some(vb) => diff(va, vb, &p(k), out),
                    None => out.push(format!("- {}: {}", p(k), clip(&va.to_string(), 200))),
                }
            }
            for (k, vb) in y {
                if !x.contains_key(k) {
                    out.push(format!("+ {}: {}", p(k), clip(&vb.to_string(), 200)));
                }
            }
        }
        (Value::Array(x), Value::Array(y)) => {
            for i in 0..x.len().max(y.len()) {
                let ip = format!("{path}[{i}]");
                match (x.get(i), y.get(i)) {
                    (Some(va), Some(vb)) => diff(va, vb, &ip, out),
                    (Some(va), None) => out.push(format!("- {ip}: {}", clip(&va.to_string(), 200))),
                    (None, Some(vb)) => out.push(format!("+ {ip}: {}", clip(&vb.to_string(), 200))),
                    _ => {}
                }
            }
        }
        _ if a != b => out.push(format!(
            "~ {}: {} → {}",
            if path.is_empty() { "(root)" } else { path },
            clip(&a.to_string(), 200),
            clip(&b.to_string(), 200)
        )),
        _ => {}
    }
}

fn json_diff(_: &Ctx, a: &Args) -> Result<String> {
    let x = parse_json(&a.str("json1")?).map_err(|e| anyhow!("json1: {e}"))?;
    let y = parse_json(&a.str("json2")?).map_err(|e| anyhow!("json2: {e}"))?;
    let mut d = Vec::new();
    diff(&x, &y, "", &mut d);
    if d.is_empty() {
        return Ok(heading("JSON Diff")
            + "The documents are identical (ignoring key order and formatting).");
    }
    let count = |c: char| d.iter().filter(|l| l.starts_with(c)).count();
    let (added, removed, changed) = (count('+'), count('-'), count('~'));
    let total = d.len();
    d.truncate(300);
    Ok(format!(
        "{}{} difference(s): {} added, {} removed, {} changed\n(+ added, - removed, ~ changed)\n\n{}{}",
        heading("JSON Diff"),
        total,
        added,
        removed,
        changed,
        d.join("\n"),
        if total > 300 {
            format!("\n… {} more", total - 300)
        } else {
            String::new()
        }
    ))
}

fn sort_keys(v: &Value) -> Value {
    match v {
        Value::Object(m) => {
            let mut keys: Vec<&String> = m.keys().collect();
            keys.sort();
            Value::Object(
                keys.into_iter()
                    .map(|k| (k.clone(), sort_keys(&m[k])))
                    .collect(),
            )
        }
        Value::Array(a) => Value::Array(a.iter().map(sort_keys).collect()),
        _ => v.clone(),
    }
}

fn flatten(v: &Value, prefix: &str, out: &mut Map<String, Value>) {
    match v {
        Value::Object(m) if !m.is_empty() => m.iter().for_each(|(k, x)| {
            flatten(
                x,
                &if prefix.is_empty() {
                    k.clone()
                } else {
                    format!("{prefix}.{k}")
                },
                out,
            )
        }),
        Value::Array(a) if !a.is_empty() => a
            .iter()
            .enumerate()
            .for_each(|(i, x)| flatten(x, &format!("{prefix}[{i}]"), out)),
        _ => {
            out.insert(prefix.to_string(), v.clone());
        }
    }
}

fn unflatten(m: &Map<String, Value>) -> Result<Value> {
    let mut root = Value::Object(Map::new());
    for (k, v) in m {
        let segs = parse_path(k)?;
        let mut cur = &mut root;
        for (i, s) in segs.iter().enumerate() {
            let last = i + 1 == segs.len();
            let next_is_index = matches!(segs.get(i + 1), Some(Seg::Index(_)));
            let fresh = || if next_is_index { json!([]) } else { json!({}) };
            cur = match s {
                Seg::Key(key) => {
                    if !cur.is_object() {
                        *cur = json!({});
                    }
                    let e = cur
                        .as_object_mut()
                        .unwrap()
                        .entry(key.clone())
                        .or_insert_with(fresh);
                    if last {
                        *e = v.clone();
                    }
                    e
                }
                Seg::Index(ix) => {
                    if !cur.is_array() {
                        *cur = json!([]);
                    }
                    let arr = cur.as_array_mut().unwrap();
                    let ix = (*ix).max(0) as usize;
                    if ix > 100_000 {
                        bail!("index too large in '{k}'");
                    }
                    while arr.len() <= ix {
                        arr.push(Value::Null);
                    }
                    if last {
                        arr[ix] = v.clone();
                    } else if arr[ix].is_null() {
                        arr[ix] = fresh();
                    }
                    &mut arr[ix]
                }
                Seg::All => bail!("'*' is not allowed when unflattening"),
            };
        }
    }
    Ok(root)
}

pub fn schema(v: &Value) -> Value {
    match v {
        Value::Object(m) => {
            let props: Map<String, Value> = m.iter().map(|(k, x)| (k.clone(), schema(x))).collect();
            json!({"type": "object", "properties": props, "required": m.keys().collect::<Vec<_>>()})
        }
        Value::Array(a) => {
            let items = a
                .iter()
                .map(schema)
                .fold(None::<Value>, |acc, s| match acc {
                    None => Some(s),
                    Some(p) if p == s => Some(p),
                    Some(p) => {
                        // Merge objects: union of properties, required = intersection.
                        if p["type"] == "object" && s["type"] == "object" {
                            let mut props =
                                p["properties"].as_object().cloned().unwrap_or_default();
                            for (k, x) in s["properties"].as_object().cloned().unwrap_or_default() {
                                props.entry(k).or_insert(x);
                            }
                            let req: Vec<Value> = p["required"]
                                .as_array()
                                .cloned()
                                .unwrap_or_default()
                                .into_iter()
                                .filter(|r| s["required"].as_array().is_some_and(|x| x.contains(r)))
                                .collect();
                            Some(json!({"type": "object", "properties": props, "required": req}))
                        } else {
                            let mut types: Vec<Value> = [p["type"].clone(), s["type"].clone()]
                                .into_iter()
                                .flat_map(|t| if let Value::Array(x) = t { x } else { vec![t] })
                                .collect();
                            types.dedup();
                            Some(json!({"type": types}))
                        }
                    }
                });
            json!({"type": "array", "items": items.unwrap_or(json!({}))})
        }
        _ => json!({"type": kind(v)}),
    }
}

fn json_transform(_: &Ctx, a: &Args) -> Result<String> {
    let v = parse_json(&a.str("json")?)?;
    let op = a.str("operation")?.trim().to_lowercase();
    let out = match op.as_str() {
        "minify" => serde_json::to_string(&v)?,
        "pretty" => serde_json::to_string_pretty(&v)?,
        "sort_keys" | "sort" => serde_json::to_string_pretty(&sort_keys(&v))?,
        "flatten" => {
            let mut m = Map::new();
            flatten(&v, "", &mut m);
            serde_json::to_string_pretty(&Value::Object(m))?
        }
        "unflatten" => serde_json::to_string_pretty(&unflatten(
            v.as_object()
                .ok_or_else(|| anyhow!("unflatten needs an object of dotted keys"))?,
        )?)?,
        "schema" => {
            let mut s = schema(&v);
            s.as_object_mut().unwrap().insert(
                "$schema".into(),
                json!("https://json-schema.org/draft/2020-12/schema"),
            );
            serde_json::to_string_pretty(&s)?
        }
        _ => bail!("operation must be minify, pretty, sort_keys, flatten, unflatten or schema"),
    };
    Ok(clip(&(heading(&format!("JSON {op}")) + &out), 30_000))
}

fn yaml_to_json(_: &Ctx, a: &Args) -> Result<String> {
    let v: Value =
        serde_norway::from_str(&a.str("yaml")?).map_err(|e| anyhow!("invalid YAML: {e}"))?;
    Ok(heading("YAML → JSON") + &clip(&serde_json::to_string_pretty(&v)?, 30_000))
}

fn json_to_yaml(_: &Ctx, a: &Args) -> Result<String> {
    let v = parse_json(&a.str("json")?)?;
    Ok(heading("JSON → YAML") + &clip(&serde_norway::to_string(&v)?, 30_000))
}

// ── CSV ─────────────────────────────────────────────────────────────────────

fn sniff_delimiter(s: &str) -> u8 {
    let lines: Vec<&str> = s
        .lines()
        .filter(|l| !l.trim().is_empty())
        .take(10)
        .collect();
    *b",;\t|"
        .iter()
        .max_by_key(|d| {
            let counts: Vec<usize> = lines
                .iter()
                .map(|l| l.bytes().filter(|b| b == *d).count())
                .collect();
            let first = counts.first().copied().unwrap_or(0);
            // Prefer a delimiter that appears consistently on every line.
            if first > 0 && counts.iter().all(|c| *c == first) {
                first * 1000
            } else {
                counts.iter().sum()
            }
        })
        .unwrap()
}

pub fn read_csv(text: &str, header: bool) -> Result<(Vec<String>, Vec<Vec<String>>)> {
    let mut r = csv::ReaderBuilder::new()
        .delimiter(sniff_delimiter(text))
        .has_headers(false)
        .flexible(true)
        .trim(csv::Trim::All)
        .from_reader(text.trim_start_matches('\u{feff}').as_bytes());
    let mut rows: Vec<Vec<String>> = Vec::new();
    for rec in r.records() {
        let rec = rec.map_err(|e| anyhow!("CSV error: {e}"))?;
        if rec.iter().all(|f| f.is_empty()) {
            continue;
        }
        rows.push(rec.iter().map(String::from).collect());
        if rows.len() > 100_000 {
            bail!("too many rows (limit 100,000)");
        }
    }
    let width = rows.iter().map(|r| r.len()).max().unwrap_or(0);
    let headers = if header && !rows.is_empty() {
        let mut h = rows.remove(0);
        for i in h.len()..width {
            h.push(format!("column_{}", i + 1));
        }
        h.iter()
            .enumerate()
            .map(|(i, x)| {
                if x.is_empty() {
                    format!("column_{}", i + 1)
                } else {
                    x.clone()
                }
            })
            .collect()
    } else {
        (1..=width).map(|i| format!("column_{i}")).collect()
    };
    Ok((headers, rows))
}

pub fn typed(s: &str) -> Value {
    let t = s.trim();
    if t.is_empty() {
        return Value::Null;
    }
    match t.to_lowercase().as_str() {
        "true" => return Value::Bool(true),
        "false" => return Value::Bool(false),
        _ => {}
    }
    // Keep leading-zero codes (ZIPs, IDs) as strings.
    if t.len() > 1 && t.starts_with('0') && !t.starts_with("0.") {
        return Value::String(t.into());
    }
    if let Ok(i) = t.parse::<i64>() {
        return json!(i);
    }
    if let Ok(f) = t.parse::<f64>()
        && f.is_finite()
    {
        return json!(f);
    }
    Value::String(t.into())
}

fn csv_to_json(_: &Ctx, a: &Args) -> Result<String> {
    let header = a.bool_or("hasHeader", true)?;
    let (h, rows) = read_csv(&a.str("csv")?, header)?;
    let out: Vec<Value> = rows
        .iter()
        .map(|r| {
            if header {
                Value::Object(
                    h.iter()
                        .enumerate()
                        .map(|(i, k)| {
                            (k.clone(), r.get(i).map(|x| typed(x)).unwrap_or(Value::Null))
                        })
                        .collect(),
                )
            } else {
                Value::Array(r.iter().map(|x| typed(x)).collect())
            }
        })
        .collect();
    Ok(clip(
        &format!(
            "{}Rows: {}, columns: {}\n\n{}",
            heading("CSV → JSON"),
            rows.len(),
            h.len(),
            serde_json::to_string_pretty(&out)?
        ),
        30_000,
    ))
}

fn cell(v: &Value) -> String {
    match v {
        Value::Null => String::new(),
        Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

fn json_to_csv(_: &Ctx, a: &Args) -> Result<String> {
    let v = parse_json(&a.str("json")?)?;
    let arr = match v {
        Value::Array(a) => a,
        Value::Object(ref m) => m
            .values()
            .find_map(|x| x.as_array().cloned())
            .ok_or_else(|| anyhow!("expected a JSON array (or an object containing one)"))?,
        _ => bail!("expected a JSON array"),
    };
    let mut w = csv::Writer::from_writer(Vec::new());
    if arr.iter().all(|x| x.is_object()) {
        let flat: Vec<Map<String, Value>> = arr
            .iter()
            .map(|x| {
                let mut m = Map::new();
                flatten(x, "", &mut m);
                m
            })
            .collect();
        let mut cols: Vec<String> = Vec::new();
        for m in &flat {
            for k in m.keys() {
                if !cols.contains(k) {
                    cols.push(k.clone());
                }
            }
        }
        w.write_record(&cols)?;
        for m in &flat {
            w.write_record(cols.iter().map(|c| m.get(c).map(cell).unwrap_or_default()))?;
        }
    } else {
        for x in &arr {
            match x {
                Value::Array(r) => w.write_record(r.iter().map(cell))?,
                other => w.write_record([cell(other)])?,
            }
        }
    }
    let out = String::from_utf8(w.into_inner()?)?;
    Ok(clip(
        &format!("{}Rows: {}\n\n{out}", heading("JSON → CSV"), arr.len()),
        30_000,
    ))
}

fn csv_stats(_: &Ctx, a: &Args) -> Result<String> {
    let (h, rows) = read_csv(&a.str("csv")?, a.bool_or("hasHeader", true)?)?;
    let mut s = heading("CSV Profile") + &format!("Rows: {}  Columns: {}\n", rows.len(), h.len());
    for (i, name) in h.iter().enumerate() {
        let vals: Vec<&str> = rows
            .iter()
            .map(|r| r.get(i).map(|x| x.as_str()).unwrap_or(""))
            .collect();
        let present: Vec<&str> = vals.iter().copied().filter(|x| !x.is_empty()).collect();
        let nums: Vec<f64> = present
            .iter()
            .filter_map(|x| x.replace([',', '$', '%'], "").parse::<f64>().ok())
            .collect();
        let mut uniq: Vec<&str> = present.clone();
        uniq.sort();
        uniq.dedup();
        let numeric = !present.is_empty() && nums.len() * 10 >= present.len() * 9;
        s += &format!(
            "\n{}. {name} — {}, {} empty, {} unique\n",
            i + 1,
            if numeric { "numeric" } else { "text" },
            vals.len() - present.len(),
            uniq.len()
        );
        if numeric && !nums.is_empty() {
            let mut sorted = nums.clone();
            sorted.sort_by(f64::total_cmp);
            let n = sorted.len();
            let mean = nums.iter().sum::<f64>() / n as f64;
            let median = if n % 2 == 1 {
                sorted[n / 2]
            } else {
                (sorted[n / 2 - 1] + sorted[n / 2]) / 2.0
            };
            let sd = (nums.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n.max(2) - 1) as f64)
                .sqrt();
            s += &format!(
                "   min {}  max {}  mean {}  median {}  std {}  sum {}\n",
                crate::tools::fmt_num(sorted[0]),
                crate::tools::fmt_num(sorted[n - 1]),
                crate::tools::fmt_sig(mean, 6),
                crate::tools::fmt_num(median),
                crate::tools::fmt_sig(sd, 6),
                crate::tools::fmt_num(nums.iter().sum())
            );
        } else {
            let mut freq: std::collections::HashMap<&str, usize> = std::collections::HashMap::new();
            for v in &present {
                *freq.entry(v).or_default() += 1;
            }
            let mut top: Vec<_> = freq.into_iter().collect();
            top.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(b.0)));
            s += &format!(
                "   top: {}\n",
                top.iter()
                    .take(5)
                    .map(|(v, c)| format!("{} ({c})", clip(v, 40)))
                    .collect::<Vec<_>>()
                    .join(", ")
            );
        }
    }
    Ok(s.trim_end().to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn csv_group_totals_per_key() {
        let csv = "date,region,units,unit_price\n2025-01-15,North,2,10\n2025-01-20,South,1,5\n2025-02-03,North,3,10\n";
        let ctx = Ctx::test();
        let run = |extra: &[(&str, &str)]| {
            let mut m = serde_json::Map::new();
            m.insert("csv".into(), csv.into());
            for (k, v) in extra {
                m.insert((*k).into(), (*v).into());
            }
            csv_group(&ctx, &Args::of(Value::Object(m))).unwrap()
        };
        let r = run(&[("groupBy", "region"), ("value", "units*unit_price")]);
        assert!(
            r.contains("North: 50") && r.contains("South: 5") && r.contains("Total: 55"),
            "{r}"
        );
        let m = run(&[("groupBy", "month(date)"), ("value", "units*unit_price")]);
        assert!(
            m.contains("2025-01: 25") && m.contains("Highest: 2025-02 (30)"),
            "{m}"
        );
        let c = run(&[("value", "units"), ("agg", "avg")]);
        assert!(c.contains("all rows: 2"), "{c}");
    }

    fn run(f: fn(&Ctx, &Args) -> Result<String>, v: Value) -> String {
        f(&Ctx::test(), &Args::of(v)).unwrap()
    }

    #[test]
    fn regex_tools() {
        let t = run(
            regex_test,
            json!({"pattern": r"(?<y>\d{4})-(\d\d)", "input": "on 2024-05 and 2025-12"}),
        );
        assert!(
            t.contains("Matches: 2") && t.contains("group 'y': \"2024\""),
            "{t}"
        );
        assert!(
            run(
                regex_test,
                json!({"pattern": r"(?<=\$)\d+", "input": "cost $42"})
            )
            .contains("\"42\"")
        );
        assert!(
            run(
                regex_replace,
                json!({"pattern": r"(\w+)@(\w+)", "replacement": "$2 at $1", "input": "bob@home"})
            )
            .contains("home at bob")
        );
        let e = run(regex_explain, json!({"pattern": r"^\d{3}-[A-Z]+(?:x)?$"}));
        assert!(
            e.contains("exactly 3 times")
                && e.contains("one or more times")
                && e.contains("non-capturing"),
            "{e}"
        );
    }

    #[test]
    fn json_tools() {
        let doc = r#"{"users":[{"name":"a","email":"a@x"},{"name":"b","email":"b@x"}],"n":1}"#;
        assert!(
            run(json_query, json!({"json": doc, "path": "users[*].email"})).contains("\"b@x\"")
        );
        assert!(run(json_query, json!({"json": doc, "path": "users[-1].name"})).contains("\"b\""));
        let d = run(
            json_diff,
            json!({"json1": r#"{"a":1,"b":[1,2]}"#, "json2": r#"{"a":2,"b":[1],"c":true}"#}),
        );
        assert!(
            d.contains("~ a: 1 → 2") && d.contains("- b[1]: 2") && d.contains("+ c: true"),
            "{d}"
        );
        let f = run(json_transform, json!({"json": doc, "operation": "flatten"}));
        assert!(f.contains("\"users[1].email\": \"b@x\""), "{f}");
        let flat = r#"{"a.b[0].c": 1, "a.b[1].c": 2, "x": "y"}"#;
        assert!(
            run(
                json_transform,
                json!({"json": flat, "operation": "unflatten"})
            )
            .replace([' ', '\n'], "")
            .contains(r#""b":[{"c":1},{"c":2}]"#)
        );
        assert!(run(yaml_to_json, json!({"yaml": "a: 1\nb:\n  - x\n  - y\n"})).contains("\"x\""));
        assert!(run(json_to_yaml, json!({"json": r#"{"a":[1,2]}"#})).contains("- 1"));
        assert!(
            parse_json("{\"a\": 1,}")
                .unwrap_err()
                .to_string()
                .contains("line 1")
        );
    }

    #[test]
    fn csv_tools() {
        let csv = "name;age;zip\nAnn;30;02134\n\"Lee; Jr\";41;90210\n";
        let j = run(csv_to_json, json!({"csv": csv}));
        assert!(
            j.contains("\"age\": 30") && j.contains("\"zip\": \"02134\"") && j.contains("Lee; Jr"),
            "{j}"
        );
        let c = run(
            json_to_csv,
            json!({"json": r#"[{"a":1,"b":{"c":"x,y"}},{"a":2,"d":true}]"#}),
        );
        assert!(c.contains("a,b.c,d") && c.contains("1,\"x,y\","), "{c}");
        let s = run(csv_stats, json!({"csv": "x,y\n1,a\n2,a\n3,b\n"}));
        assert!(s.contains("mean 2") && s.contains("a (2)"), "{s}");
    }
}
