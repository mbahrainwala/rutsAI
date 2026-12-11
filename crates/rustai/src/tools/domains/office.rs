//! SQL formatting/explaining/building/reference and Excel formula help (SqlHelperTool + ExcelFormulaTool).

use std::sync::LazyLock;

use anyhow::{Result, bail};
use serde::Deserialize;

use super::util::heading;
use crate::tools::{Access, Args, Ctx, Tool, Ty, opt, req};

static SQL_REF: LazyLock<Vec<(String, String)>> = LazyLock::new(|| {
    let m: serde_json::Map<String, serde_json::Value> =
        serde_json::from_str(include_str!("refdata/sql_reference.json")).unwrap();
    m.into_iter()
        .map(|(k, v)| (k, v.as_str().unwrap_or_default().to_string()))
        .collect()
});

#[derive(Deserialize)]
struct XlFn {
    name: String,
    category: String,
    syntax: String,
    description: String,
    returns: String,
    examples: Vec<String>,
    tips: Option<String>,
}

static XL_FNS: LazyLock<Vec<XlFn>> =
    LazyLock::new(|| serde_json::from_str(include_str!("refdata/excel_functions.json")).unwrap());
static XL_RECIPES: LazyLock<Vec<String>> =
    LazyLock::new(|| serde_json::from_str(include_str!("refdata/excel_recipes.json")).unwrap());

pub fn tools() -> Vec<Tool> {
    vec![
        Tool {
            name: "sql_format",
            group: "sql",
            description: "Pretty-print SQL: uppercase keywords, one clause per line, indented subqueries, AND/OR and select lists on separate lines.",
            keywords: "sql format pretty print beautify indent query",
            params: vec![req("sql", Ty::Str, "the SQL")],
            access: Access::Pure,
            run: sql_format,
        },
        Tool {
            name: "sql_explain",
            group: "sql",
            description: "Explain a SQL statement in plain English (SELECT/INSERT/UPDATE/DELETE/CREATE) and flag common pitfalls.",
            keywords: "sql explain query what does this sql do meaning review",
            params: vec![req("sql", Ty::Str, "the SQL")],
            access: Access::Pure,
            run: sql_explain,
        },
        Tool {
            name: "sql_build",
            group: "sql",
            description: "Build SQL from plain English for common patterns ('count orders by status', 'top 5 products by price', 'create table users with name, email, age').",
            keywords: "sql build generate query from english create table select where",
            params: vec![
                req("description", Ty::Str, "what the query should do"),
                opt("dialect", Ty::Str, "dialect (default standard)").one_of(&[
                    "standard",
                    "mysql",
                    "postgresql",
                    "sqlite",
                    "sqlserver",
                ]),
            ],
            access: Access::Pure,
            run: sql_build,
        },
        Tool {
            name: "sql_reference",
            group: "sql",
            description: "SQL syntax reference with examples: joins, aggregates, subqueries, window_functions, indexes, constraints, data_types, string_functions, date_functions, case_expressions, set_operations, transactions.",
            keywords: "sql reference syntax joins window functions index constraints cheat sheet",
            params: vec![req("topic", Ty::Str, "topic")],
            access: Access::Pure,
            run: sql_reference,
        },
        Tool {
            name: "excel_function_lookup",
            group: "excel",
            description: "Look up an Excel function (syntax, arguments, examples, tips) or list a category: lookup, math, statistical, text, date, logical, dynamic.",
            keywords: "excel function vlookup xlookup sumifs syntax spreadsheet formula help",
            params: vec![req("query", Ty::Str, "function name or category")],
            access: Access::Pure,
            run: excel_lookup,
        },
        Tool {
            name: "excel_formula_explain",
            group: "excel",
            description: "Break an Excel formula into its parts (functions, references, criteria) and explain each, nested.",
            keywords: "excel formula explain what does this formula do breakdown",
            params: vec![req(
                "formula",
                Ty::Str,
                "e.g. =IF(VLOOKUP(A1,Sheet2!A:C,3,0)>100,\"High\",\"Low\")",
            )],
            access: Access::Pure,
            run: excel_explain,
        },
        Tool {
            name: "excel_formula_build",
            group: "excel",
            description: "Suggest an Excel formula for a task described in English (conditional sums/counts, lookups, duplicates, ranks, dates, text, errors…).",
            keywords: "excel formula build spreadsheet formula for sum if count lookup",
            params: vec![req("description", Ty::Str, "what to calculate")],
            access: Access::Pure,
            run: excel_build,
        },
    ]
}

// ── SQL tokenizer ───────────────────────────────────────────────────────────

#[derive(Debug, Clone, PartialEq)]
enum T {
    Word(String),
    Str(String),
    Num(String),
    Sym(String),
    Comment(String),
}

fn sql_tokens(s: &str) -> Result<Vec<T>> {
    let c: Vec<char> = s.chars().collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i < c.len() {
        let ch = c[i];
        if ch.is_whitespace() {
            i += 1;
        } else if ch == '-' && c.get(i + 1) == Some(&'-') {
            let e = c[i..]
                .iter()
                .position(|x| *x == '\n')
                .map(|p| i + p)
                .unwrap_or(c.len());
            out.push(T::Comment(c[i..e].iter().collect()));
            i = e;
        } else if ch == '/' && c.get(i + 1) == Some(&'*') {
            let e = (i + 2..c.len().saturating_sub(1))
                .find(|&k| c[k] == '*' && c[k + 1] == '/')
                .map(|k| k + 2)
                .unwrap_or(c.len());
            out.push(T::Comment(c[i..e].iter().collect()));
            i = e;
        } else if ch == '\'' || ch == '"' || ch == '`' || ch == '[' {
            let close = if ch == '[' { ']' } else { ch };
            let mut j = i + 1;
            while j < c.len() {
                if c[j] == close {
                    if c.get(j + 1) == Some(&close) && close != ']' {
                        j += 2;
                        continue;
                    }
                    break;
                }
                j += 1;
            }
            if j >= c.len() {
                bail!("unterminated quote starting at character {}", i + 1);
            }
            let tok: String = c[i..=j].iter().collect();
            out.push(if ch == '\'' {
                T::Str(tok)
            } else {
                T::Word(tok)
            });
            i = j + 1;
        } else if ch.is_ascii_digit()
            || (ch == '.' && c.get(i + 1).is_some_and(|d| d.is_ascii_digit()))
        {
            let mut j = i;
            while j < c.len() && (c[j].is_ascii_alphanumeric() || c[j] == '.') {
                j += 1;
            }
            out.push(T::Num(c[i..j].iter().collect()));
            i = j;
        } else if ch.is_alphanumeric()
            || ch == '_'
            || ch == '@'
            || ch == '#'
            || ch == '$'
            || ch == ':' && c.get(i + 1).is_some_and(|x| x.is_alphabetic())
        {
            let mut j = i + 1;
            while j < c.len()
                && (c[j].is_alphanumeric()
                    || c[j] == '_'
                    || c[j] == '$'
                    || c[j] == '.'
                    || c[j] == '*' && c[j - 1] == '.')
            {
                j += 1;
            }
            out.push(T::Word(c[i..j].iter().collect()));
            i = j;
        } else {
            let two: String = c[i..(i + 2).min(c.len())].iter().collect();
            let sym = if ["<=", ">=", "<>", "!=", "||", "::", "->"].contains(&two.as_str()) {
                two
            } else {
                ch.to_string()
            };
            i += sym.chars().count();
            out.push(T::Sym(sym));
        }
    }
    Ok(out)
}

const KEYWORDS: &[&str] = &[
    "select",
    "from",
    "where",
    "and",
    "or",
    "not",
    "in",
    "is",
    "null",
    "as",
    "on",
    "join",
    "inner",
    "left",
    "right",
    "full",
    "outer",
    "cross",
    "group",
    "by",
    "order",
    "having",
    "limit",
    "offset",
    "insert",
    "into",
    "values",
    "update",
    "set",
    "delete",
    "create",
    "table",
    "drop",
    "alter",
    "add",
    "column",
    "index",
    "unique",
    "primary",
    "key",
    "foreign",
    "references",
    "distinct",
    "union",
    "all",
    "intersect",
    "except",
    "case",
    "when",
    "then",
    "else",
    "end",
    "asc",
    "desc",
    "like",
    "ilike",
    "between",
    "exists",
    "with",
    "recursive",
    "over",
    "partition",
    "count",
    "sum",
    "avg",
    "min",
    "max",
    "coalesce",
    "cast",
    "default",
    "constraint",
    "check",
    "returning",
    "top",
    "fetch",
    "next",
    "rows",
    "only",
    "view",
    "if",
    "begin",
    "commit",
    "rollback",
    "truncate",
    "natural",
    "using",
    "lateral",
    "window",
    "filter",
    "nulls",
    "first",
    "last",
    "true",
    "false",
    "interval",
    "varchar",
    "int",
    "integer",
    "text",
    "boolean",
    "timestamp",
    "date",
    "decimal",
    "numeric",
    "serial",
    "bigint",
    "replace",
    "upsert",
    "conflict",
    "do",
    "nothing",
    "row_number",
    "rank",
    "dense_rank",
    "lag",
    "lead",
    "auto_increment",
    "identity",
    "temporary",
    "temp",
];

fn is_kw(w: &str) -> bool {
    KEYWORDS.contains(&w.to_lowercase().as_str())
}

fn sql_format(_: &Ctx, a: &Args) -> Result<String> {
    let toks = sql_tokens(&a.str("sql")?)?;
    let clause = [
        "select",
        "from",
        "where",
        "group",
        "order",
        "having",
        "limit",
        "offset",
        "union",
        "intersect",
        "except",
        "values",
        "set",
        "returning",
        "with",
        "insert",
        "update",
        "delete",
        "fetch",
        "window",
    ];
    let joins = ["join", "inner", "left", "right", "full", "cross", "natural"];
    let mut out = String::new();
    let mut depth: usize = 0;
    let mut paren_kind: Vec<bool> = Vec::new(); // true = subquery paren
    let mut in_select = false;
    let mut case_depth = 0;
    let ind = |d: usize| "    ".repeat(d);
    let mut prev: Option<T> = None;
    let mut i = 0;
    while i < toks.len() {
        let t = &toks[i];
        let lower = match t {
            T::Word(w) => w.to_lowercase(),
            _ => String::new(),
        };
        let prev_word = match &prev {
            Some(T::Word(w)) => w.to_lowercase(),
            _ => String::new(),
        };
        let newline = |out: &mut String, d: usize| {
            let trimmed = out.trim_end().len();
            out.truncate(trimmed);
            if !out.is_empty() {
                out.push('\n');
            }
            out.push_str(&ind(d));
        };
        match t {
            T::Word(w) => {
                let base = paren_kind.iter().filter(|k| **k).count();
                let starts_join =
                    joins.contains(&lower.as_str()) && !joins.contains(&prev_word.as_str());
                if (clause.contains(&lower.as_str())
                    && !(lower == "by" || (lower == "all" && prev_word == "union")))
                    || starts_join
                {
                    if !(lower == "with" && prev_word == "start")
                        && !(lower == "set" && prev_word == "character")
                    {
                        newline(&mut out, base);
                    }
                    in_select = lower == "select";
                } else if (lower == "and" || lower == "or")
                    && case_depth == 0
                    && prev_word != "between"
                    && !matches!(toks.get(i.saturating_sub(2)), Some(T::Word(w)) if w.eq_ignore_ascii_case("between"))
                {
                    newline(&mut out, base + 1);
                } else if (lower == "on" && !out.ends_with(' '))
                    || !out.is_empty()
                        && !out.ends_with(['(', ' ', '\n'])
                        && !matches!(prev, Some(T::Sym(ref s)) if s == ".")
                {
                    out.push(' ');
                }
                if lower == "case" {
                    case_depth += 1;
                } else if lower == "end" && case_depth > 0 {
                    case_depth -= 1;
                }
                out += &if is_kw(w) && !w.starts_with(['"', '`', '[']) {
                    w.to_uppercase()
                } else {
                    w.clone()
                };
                let next_modifier = matches!(toks.get(i + 1), Some(T::Word(n)) if ["by", "distinct", "all", "into", "from"].iter().any(|m| n.eq_ignore_ascii_case(m)));
                let clause_start =
                    clause.contains(&lower.as_str()) && lower != "with" && !next_modifier;
                if clause_start
                    || (lower == "by" && ["group", "order"].contains(&prev_word.as_str()))
                    || ((lower == "distinct" || lower == "all") && prev_word == "select")
                {
                    newline(&mut out, base + 1);
                }
            }
            T::Sym(s) if s == "(" => {
                let sub = matches!(toks.get(i + 1), Some(T::Word(w)) if w.eq_ignore_ascii_case("select") || w.eq_ignore_ascii_case("with"));
                if !out.ends_with([' ', '\n', '('])
                    && matches!(prev, Some(T::Word(ref w)) if is_kw(w) && !["count", "sum", "avg", "min", "max", "coalesce", "cast", "row_number", "rank", "dense_rank", "lag", "lead", "over", "replace", "varchar", "decimal", "numeric"].contains(&w.to_lowercase().as_str()))
                {
                    out.push(' ');
                }
                out.push('(');
                paren_kind.push(sub);
                if sub {
                    depth += 1;
                }
            }
            T::Sym(s) if s == ")" => {
                if paren_kind.pop() == Some(true) {
                    depth = depth.saturating_sub(1);
                    let base = paren_kind.iter().filter(|k| **k).count();
                    newline(&mut out, base + 1);
                }
                out.push(')');
            }
            T::Sym(s) if s == "," => {
                out.push(',');
                let base = paren_kind.iter().filter(|k| **k).count();
                let in_func = paren_kind.last().is_some_and(|k| !k);
                if in_select && !in_func {
                    newline(&mut out, base + 1);
                }
            }
            T::Sym(s) if s == ";" => {
                out.push_str(";\n");
                in_select = false;
            }
            T::Sym(s) if s == "." => out.push('.'),
            T::Comment(c) => {
                newline(&mut out, depth);
                out += c;
                out.push('\n');
            }
            other => {
                if !out.is_empty() && !out.ends_with(['(', ' ', '\n', '.']) {
                    out.push(' ');
                }
                out += &match other {
                    T::Str(x) | T::Num(x) | T::Sym(x) => x.clone(),
                    _ => unreachable!(),
                };
            }
        }
        prev = Some(t.clone());
        i += 1;
    }
    let body: Vec<&str> = out
        .lines()
        .map(|l| l.trim_end())
        .filter(|l| !l.trim().is_empty())
        .collect();
    Ok(heading("Formatted SQL") + &body.join("\n"))
}

/// Top-level clause split for explanations: (keyword, text) at paren depth 0.
fn clauses(sql: &str) -> Result<Vec<(String, String)>> {
    let toks = sql_tokens(sql)?;
    let heads = [
        "select",
        "from",
        "where",
        "group by",
        "having",
        "order by",
        "limit",
        "offset",
        "union all",
        "union",
        "intersect",
        "except",
        "insert into",
        "values",
        "update",
        "set",
        "delete from",
        "returning",
        "with",
    ];
    let joins = [
        "join",
        "inner join",
        "left join",
        "left outer join",
        "right join",
        "right outer join",
        "full join",
        "full outer join",
        "cross join",
        "natural join",
    ];
    let mut out: Vec<(String, String)> = Vec::new();
    let mut depth = 0;
    let mut i = 0;
    let text = |t: &T| match t {
        T::Word(x) | T::Str(x) | T::Num(x) | T::Sym(x) => x.clone(),
        T::Comment(_) => String::new(),
    };
    while i < toks.len() {
        if let T::Sym(s) = &toks[i] {
            if s == "(" {
                depth += 1;
            } else if s == ")" {
                depth -= 1;
            }
        }
        if depth == 0 {
            let w = |k: usize| match toks.get(i + k) {
                Some(T::Word(x)) => x.to_lowercase(),
                _ => String::new(),
            };
            let cands = [
                format!("{} {} {}", w(0), w(1), w(2)),
                format!("{} {}", w(0), w(1)),
                w(0),
            ];
            if let Some((n, kw)) = cands
                .iter()
                .enumerate()
                .find(|(_, c)| heads.contains(&c.as_str()) || joins.contains(&c.as_str()))
            {
                out.push((kw.clone(), String::new()));
                i += 3 - n;
                continue;
            }
        }
        if !matches!(toks[i], T::Comment(_)) {
            if let Some(last) = out.last_mut() {
                let t = text(&toks[i]);
                let glue = !(last.1.is_empty()
                    || last.1.ends_with(['(', '.'])
                    || t == ")"
                    || t == ","
                    || t == "."
                    || t == "(" && last.1.ends_with(|c: char| c.is_alphanumeric()));
                if glue {
                    last.1.push(' ');
                }
                last.1 += &t;
            } else if let T::Word(w) = &toks[i] {
                out.push((w.to_lowercase(), String::new()));
            }
        }
        i += 1;
    }
    Ok(out)
}

fn sql_explain(_: &Ctx, a: &Args) -> Result<String> {
    let sql = a.str("sql")?;
    let cl = clauses(sql.trim().trim_end_matches(';'))?;
    if cl.is_empty() {
        bail!("no SQL statement found");
    }
    let mut s = heading("SQL Explained");
    let mut warn: Vec<String> = Vec::new();
    let get = |k: &str| cl.iter().find(|c| c.0 == k).map(|c| c.1.trim().to_string());
    let low = sql.to_lowercase();
    match cl[0].0.as_str() {
        "with" => s += &format!("Defines common table expression(s) first: {}\n", cl[0].1),
        "create" => {
            s += "Creates a database object (table, index or view). Columns and constraints are listed in the parentheses.\n"
        }
        "drop" => {
            s += "Permanently DELETES a database object and all its data.\n";
            warn.push("DROP cannot be undone outside a transaction — back up first.".into());
        }
        "alter" => s += "Changes the structure of an existing table.\n",
        _ => {}
    }
    for (k, v) in &cl {
        let v = v.trim();
        let line = match k.as_str() {
            "select" => {
                let distinct = v.to_lowercase().starts_with("distinct");
                if v == "*" || v.ends_with(".*") {
                    warn.push("SELECT * returns every column; list the columns you need.".into());
                }
                format!(
                    "Returns {}columns: {v}",
                    if distinct { "unique rows of the " } else { "" }
                )
            }
            "from" => {
                if v.contains(',') && get("where").is_none() {
                    warn.push("Comma-separated tables without a WHERE produce a cross join (every row × every row).".into());
                }
                format!("Reads from: {v}")
            }
            k if k.contains("join") => {
                let what = match k {
                    "join" | "inner join" => "rows that match in both tables",
                    "left join" | "left outer join" => {
                        "all rows from the left table, matched rows from the right (NULLs where none)"
                    }
                    "right join" | "right outer join" => {
                        "all rows from the right table, matched rows from the left"
                    }
                    "full join" | "full outer join" => {
                        "all rows from both tables, matched where possible"
                    }
                    "cross join" => "every combination of rows (Cartesian product)",
                    _ => "rows joined on columns with the same name",
                };
                format!("{} {v} — keeps {what}", k.to_uppercase())
            }
            "where" => {
                if v.contains("like '%") || v.to_lowercase().contains("like '%") {
                    warn.push(
                        "LIKE with a leading % cannot use an ordinary index (full scan).".into(),
                    );
                }
                if v.to_lowercase().contains("not in (select") {
                    warn.push("NOT IN (subquery) returns no rows if the subquery yields any NULL; prefer NOT EXISTS.".into());
                }
                if v.contains("= null")
                    || v.to_lowercase().contains("= null")
                    || v.to_lowercase().contains("!= null")
                    || v.contains("<> null")
                {
                    warn.push("'= NULL' is never true; use IS NULL / IS NOT NULL.".into());
                }
                if ["upper(", "lower(", "year(", "date(", "cast("]
                    .iter()
                    .any(|f| v.to_lowercase().contains(f))
                {
                    warn.push("A function on a column in WHERE can prevent index use.".into());
                }
                format!("Keeps only rows where: {v}")
            }
            "group by" => {
                format!("Groups rows by {v} — aggregates (COUNT, SUM, AVG…) are computed per group")
            }
            "having" => format!("Keeps only groups where: {v}"),
            "order by" => format!(
                "Sorts by {v}{}",
                if v.to_lowercase().contains("desc") {
                    " (DESC = largest/latest first)"
                } else {
                    " (ascending unless DESC)"
                }
            ),
            "limit" => format!("Returns at most {v} rows"),
            "offset" => format!("Skips the first {v} rows"),
            "union" => "UNION — appends the next query's rows and removes duplicates".into(),
            "union all" => "UNION ALL — appends the next query's rows, keeping duplicates".into(),
            "intersect" => "INTERSECT — keeps rows present in both queries".into(),
            "except" => "EXCEPT — removes rows that appear in the next query".into(),
            "insert into" => format!("Inserts new rows into {v}"),
            "values" => format!("With values: {v}"),
            "update" => format!("Modifies rows in {v}"),
            "set" => format!("Setting: {v}"),
            "delete from" => format!("Deletes rows from {v}"),
            "returning" => format!("Returns from the changed rows: {v}"),
            _ => continue,
        };
        s += &format!("• {line}\n");
    }
    if (low.trim_start().starts_with("update") || low.trim_start().starts_with("delete"))
        && get("where").is_none()
    {
        warn.push("No WHERE clause: this affects EVERY row in the table.".into());
    }
    if get("limit").is_some() && get("order by").is_none() {
        warn.push("LIMIT without ORDER BY returns an arbitrary set of rows.".into());
    }
    if low.contains("select") && low.matches("select").count() > 1 {
        s += "• Contains subquer(ies) — evaluated as part of the outer query.\n";
    }
    if low.contains(" over (") || low.contains(" over(") {
        s += "• Uses window functions — computed across related rows without collapsing them.\n";
    }
    if !warn.is_empty() {
        s += &format!(
            "\nWarnings:\n{}",
            warn.iter()
                .map(|w| format!("  ⚠ {w}\n"))
                .collect::<String>()
        );
    }
    Ok(s.trim_end().to_string())
}

fn col_type(name: &str, dialect: &str) -> String {
    let n = name.to_lowercase();
    let has = |xs: &[&str]| xs.iter().any(|x| n.contains(x));
    if n == "id" || n.ends_with("_id") {
        return "INTEGER".into();
    }
    if has(&["price", "amount", "salary", "cost", "balance", "total"]) {
        return "DECIMAL(10,2)".into();
    }
    if has(&[
        "date", "created", "updated", "birthday", "born", "_at", "time",
    ]) {
        return if dialect == "sqlserver" {
            "DATETIME2".into()
        } else {
            "TIMESTAMP".into()
        };
    }
    if has(&["active", "enabled", "deleted", "verified", "is_", "has_"]) {
        return match dialect {
            "mysql" => "TINYINT(1)",
            "sqlserver" => "BIT",
            "sqlite" => "INTEGER",
            _ => "BOOLEAN",
        }
        .into();
    }
    if has(&[
        "age", "count", "quantity", "qty", "number", "num", "year", "rank",
    ]) {
        return "INTEGER".into();
    }
    if has(&["text", "content", "body", "bio", "notes", "description"]) {
        return "TEXT".into();
    }
    "VARCHAR(255)".into()
}

fn cond(s: &str) -> String {
    // "age > 18 and status is active" → "age > 18 AND status = 'active'"
    let re_is = regex::Regex::new(r"(?i)\b(\w+)\s+(?:is|equals?|=)\s+(?:'([^']*)'|(\w+))").unwrap();
    let s = re_is.replace_all(s.trim(), |c: &regex::Captures| {
        let v = c.get(2).or(c.get(3)).unwrap().as_str();
        match v.to_lowercase().as_str() {
            "null" | "empty" => format!("{} IS NULL", &c[1]),
            "true" | "false" => format!("{} = {}", &c[1], v.to_uppercase()),
            _ if v.parse::<f64>().is_ok() => format!("{} = {v}", &c[1]),
            _ => format!("{} = '{v}'", &c[1]),
        }
    });
    let s = regex::Regex::new(r"(?i)\b(greater than|more than|over|above)\b")
        .unwrap()
        .replace_all(&s, ">");
    let s = regex::Regex::new(r"(?i)\b(less than|under|below)\b")
        .unwrap()
        .replace_all(&s, "<");
    let s = regex::Regex::new(r"(?i)\b(\w+)\s+contains\s+'?(\w+)'?")
        .unwrap()
        .replace_all(&s, "$1 LIKE '%$2%'");
    let s = regex::Regex::new(r"(?i)\b(\w+)\s+starts with\s+'?(\w+)'?")
        .unwrap()
        .replace_all(&s, "$1 LIKE '$2%'");
    regex::Regex::new(r"(?i)\b(and|or|not)\b")
        .unwrap()
        .replace_all(&s, |c: &regex::Captures| c[1].to_uppercase())
        .to_string()
}

fn limit_clause(n: &str, dialect: &str, select_body: &str) -> String {
    if dialect == "sqlserver" {
        select_body.replacen("SELECT ", &format!("SELECT TOP {n} "), 1)
    } else {
        format!("{select_body}\nLIMIT {n}")
    }
}

fn sql_build(_: &Ctx, a: &Args) -> Result<String> {
    let desc = a.str("description")?;
    let d = desc.trim().to_string();
    let dialect = a
        .opt_str("dialect")
        .unwrap_or_else(|| "standard".into())
        .to_lowercase();
    let re = |p: &str| regex::Regex::new(&format!("(?i){p}")).unwrap().captures(&d);
    let id_col = match dialect.as_str() {
        "mysql" => "id INT AUTO_INCREMENT PRIMARY KEY",
        "postgresql" => "id INTEGER GENERATED ALWAYS AS IDENTITY PRIMARY KEY",
        "sqlite" => "id INTEGER PRIMARY KEY AUTOINCREMENT",
        "sqlserver" => "id INT IDENTITY(1,1) PRIMARY KEY",
        _ => "id INTEGER PRIMARY KEY",
    };
    let sql = if let Some(c) = re(
        r"create\s+(?:a\s+)?table\s+(?:for\s+|named?\s+|called\s+)?(\w+)\s+with\s+(?:columns?\s+)?(.+)",
    ) {
        let cols: Vec<String> = c[2]
            .split([',', ' '])
            .map(|x| x.trim())
            .filter(|x| {
                !x.is_empty() && !x.eq_ignore_ascii_case("and") && !x.eq_ignore_ascii_case("id")
            })
            .map(|x| {
                format!(
                    "    {x} {}{}",
                    col_type(x, &dialect),
                    if x.contains("email") || x == "username" {
                        " UNIQUE"
                    } else {
                        ""
                    }
                )
            })
            .collect();
        format!(
            "CREATE TABLE {} (\n    {id_col},\n{}\n);",
            &c[1],
            cols.join(",\n")
        )
    } else if let Some(c) = re(r"(?:top|first)\s+(\d+)\s+(\w+)\s+by\s+(\w+)") {
        limit_clause(
            &c[1],
            &dialect,
            &format!("SELECT *\nFROM {}\nORDER BY {} DESC", &c[2], &c[3]),
        )
    } else if let Some(c) = re(r"count\s+(?:of\s+)?(\w+)\s+(?:by|per|for each)\s+(\w+)") {
        format!(
            "SELECT {g}, COUNT(*) AS {t}_count\nFROM {t}\nGROUP BY {g}\nORDER BY {t}_count DESC;",
            g = &c[2],
            t = &c[1]
        )
    } else if let Some(c) = re(
        r"(sum|total|average|avg|mean|min|minimum|max|maximum)\s+(?:of\s+)?(\w+)\s+(?:from|in|of)\s+(\w+)(?:\s+(?:by|per|grouped?\s+by|for each)\s+(\w+))?",
    ) {
        let f = match c[1].to_lowercase().as_str() {
            "sum" | "total" => "SUM",
            "average" | "avg" | "mean" => "AVG",
            "min" | "minimum" => "MIN",
            _ => "MAX",
        };
        match c.get(4) {
            Some(g) => format!(
                "SELECT {g}, {f}({col}) AS {fl}_{col}\nFROM {t}\nGROUP BY {g}\nORDER BY {g};",
                g = g.as_str(),
                col = &c[2],
                t = &c[3],
                fl = f.to_lowercase()
            ),
            None => format!(
                "SELECT {f}({col}) AS {fl}_{col}\nFROM {t};",
                col = &c[2],
                t = &c[3],
                fl = f.to_lowercase()
            ),
        }
    } else if let Some(c) = re(r"join\s+(\w+)\s+(?:and|with|to)\s+(\w+)(?:\s+on\s+(.+))?") {
        let on = c.get(3).map(|x| x.as_str().to_string()).unwrap_or_else(|| {
            format!("{}.{}_id = {}.id", &c[1], c[2].trim_end_matches('s'), &c[2])
        });
        format!(
            "SELECT *\nFROM {a}\nINNER JOIN {b} ON {on};",
            a = &c[1],
            b = &c[2]
        )
    } else if let Some(c) = re(r"update\s+(\w+)\s+set\s+(.+?)\s+where\s+(.+)") {
        format!(
            "UPDATE {}\nSET {}\nWHERE {};",
            &c[1],
            cond(&c[2]).replace(" AND ", ", "),
            cond(&c[3])
        )
    } else if let Some(c) = re(r"delete\s+(?:from\s+)?(\w+)\s+where\s+(.+)") {
        format!("DELETE FROM {}\nWHERE {};", &c[1], cond(&c[2]))
    } else if let Some(c) = re(r"insert\s+(?:into\s+)?(\w+)\s+(?:values?|with)\s+(.+)") {
        let pairs: Vec<(String, String)> = c[2]
            .split(',')
            .filter_map(|p| {
                p.split_once(['=', ':'])
                    .map(|(k, v)| (k.trim().to_string(), v.trim().to_string()))
            })
            .collect();
        if pairs.is_empty() {
            format!(
                "INSERT INTO {} VALUES ({});",
                &c[1],
                c[2].split(',')
                    .map(|v| format!("'{}'", v.trim()))
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        } else {
            let q = |v: &str| {
                if v.parse::<f64>().is_ok() {
                    v.to_string()
                } else {
                    format!("'{}'", v.trim_matches(['\'', '"']))
                }
            };
            format!(
                "INSERT INTO {} ({})\nVALUES ({});",
                &c[1],
                pairs
                    .iter()
                    .map(|p| p.0.clone())
                    .collect::<Vec<_>>()
                    .join(", "),
                pairs.iter().map(|p| q(&p.1)).collect::<Vec<_>>().join(", ")
            )
        }
    } else if let Some(c) = re(r"select\s+(.+?)\s+from\s+(\w+)\s+where\s+(.+)") {
        let cols = if ["all", "everything", "*"].contains(&c[1].trim().to_lowercase().as_str()) {
            "*".to_string()
        } else {
            c[1].replace(" and ", ", ").replace(" AND ", ", ")
        };
        format!("SELECT {cols}\nFROM {}\nWHERE {};", &c[2], cond(&c[3]))
    } else if let Some(c) =
        re(r"(?:select|get|find|fetch|show|list)\s+(?:all\s+)?(\w+)\s+(?:where|with|whose)\s+(.+)")
    {
        format!("SELECT *\nFROM {}\nWHERE {};", &c[1], cond(&c[2]))
    } else if let Some(c) =
        re(r"(?:select|get|find|fetch|show|list)\s+(?:all\s+)?(?:from\s+)?(\w+)")
    {
        format!("SELECT *\nFROM {};", &c[1])
    } else {
        bail!(
            "could not turn that into SQL. Patterns: 'select name, email from users where age > 18', 'count orders by status', 'average price from products by category', 'top 5 products by price', 'join orders and customers', 'create table users with name, email, age', 'update users set status = active where id = 5', 'delete from logs where created before 2024'"
        );
    };
    let hints = match dialect.as_str() {
        "mysql" => "LIMIT n; AUTO_INCREMENT ids; quote identifiers with `backticks`; CONCAT(a, b)",
        "postgresql" => {
            "LIMIT/OFFSET; GENERATED AS IDENTITY ids; \"double quotes\" for identifiers; a || b; RETURNING on writes; ILIKE for case-insensitive match"
        }
        "sqlite" => {
            "LIMIT/OFFSET; INTEGER PRIMARY KEY auto-increments; no real BOOLEAN (0/1); a || b"
        }
        "sqlserver" => {
            "TOP n or OFFSET … FETCH NEXT n ROWS ONLY; IDENTITY(1,1); [brackets] for identifiers; a + b"
        }
        _ => "",
    };
    let sql = if sql.ends_with(';') {
        sql
    } else {
        format!("{sql};")
    };
    Ok(format!(
        "{}Request: {desc}\nDialect: {dialect}\n\n{sql}{}",
        heading("Generated SQL"),
        if hints.is_empty() {
            String::new()
        } else {
            format!("\n\nDialect notes: {hints}")
        }
    ))
}

fn sql_reference(_: &Ctx, a: &Args) -> Result<String> {
    let t = a
        .str("topic")?
        .trim()
        .to_lowercase()
        .replace([' ', '-'], "_");
    let aliases = [
        ("join", "joins"),
        ("window", "window_functions"),
        ("group", "aggregates"),
        ("aggregate", "aggregates"),
        ("index", "indexes"),
        ("type", "data_types"),
        ("string", "string_functions"),
        ("date", "date_functions"),
        ("case", "case_expressions"),
        ("union", "set_operations"),
        ("transaction", "transactions"),
        ("subquer", "subqueries"),
        ("constraint", "constraints"),
        ("cte", "subqueries"),
    ];
    let key = SQL_REF
        .iter()
        .find(|(k, _)| *k == t)
        .map(|x| x.0.clone())
        .or_else(|| {
            aliases
                .iter()
                .find(|(a, _)| t.contains(a))
                .map(|x| x.1.to_string())
        })
        .or_else(|| {
            SQL_REF
                .iter()
                .find(|(k, _)| k.contains(&t) || t.contains(k.as_str()))
                .map(|x| x.0.clone())
        });
    match key.and_then(|k| SQL_REF.iter().find(|(x, _)| *x == k)) {
        Some((k, body)) => Ok(heading(&format!("SQL: {}", k.replace('_', " "))) + body),
        None => Ok(format!(
            "Topic '{t}' not found. Topics: {}",
            SQL_REF
                .iter()
                .map(|x| x.0.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        )),
    }
}

// ── Excel ───────────────────────────────────────────────────────────────────

fn fmt_fn(f: &XlFn) -> String {
    format!(
        "{} ({})\nSyntax: {}\n{}\nReturns: {}\nExamples:\n{}{}",
        f.name,
        f.category,
        f.syntax,
        f.description,
        f.returns,
        f.examples
            .iter()
            .map(|e| format!("  {e}\n"))
            .collect::<String>(),
        f.tips
            .as_ref()
            .map(|t| format!("Tip: {t}"))
            .unwrap_or_default()
    )
}

fn excel_lookup(_: &Ctx, a: &Args) -> Result<String> {
    let q = a
        .str("query")?
        .trim()
        .trim_start_matches('=')
        .trim_end_matches(['(', ')'])
        .to_uppercase();
    if let Some(f) = XL_FNS.iter().find(|f| f.name == q) {
        return Ok(heading("Excel Function") + &fmt_fn(f));
    }
    let cat: Vec<&XlFn> = XL_FNS
        .iter()
        .filter(|f| {
            f.category.eq_ignore_ascii_case(&q)
                || (q.len() >= 4 && f.category.to_uppercase().starts_with(&q[..4]))
        })
        .collect();
    if !cat.is_empty() {
        let mut s = heading(&format!("Excel {} Functions", cat[0].category));
        for f in cat {
            s += &format!("{:<12} {}\n", f.name, f.description);
        }
        return Ok(s.trim_end().to_string());
    }
    let near: Vec<&XlFn> = XL_FNS
        .iter()
        .filter(|f| f.name.contains(&q) || f.description.to_uppercase().contains(&q))
        .take(8)
        .collect();
    if near.len() == 1 {
        return Ok(heading("Excel Function") + &fmt_fn(near[0]));
    }
    if !near.is_empty() {
        return Ok(format!(
            "{}{}",
            heading(&format!("Matches for '{q}'")),
            near.iter()
                .map(|f| format!("{:<12} {}\n", f.name, f.description))
                .collect::<String>()
        ));
    }
    let cats: std::collections::BTreeSet<&str> =
        XL_FNS.iter().map(|f| f.category.as_str()).collect();
    Ok(format!(
        "'{q}' is not in the reference ({} functions). Categories: {}",
        XL_FNS.len(),
        cats.into_iter().collect::<Vec<_>>().join(", ")
    ))
}

#[derive(Debug)]
enum Xl {
    Func(String, Vec<Xl>),
    Atom(String),
    Expr(Vec<Xl>),
}

struct XlParser {
    c: Vec<char>,
    i: usize,
}

impl XlParser {
    fn expr(&mut self, stop: &[char]) -> Result<Xl> {
        let mut parts = Vec::new();
        let mut atom = String::new();
        while self.i < self.c.len() {
            let ch = self.c[self.i];
            if stop.contains(&ch) {
                break;
            }
            match ch {
                '"' => {
                    let st = self.i;
                    self.i += 1;
                    while self.i < self.c.len()
                        && !(self.c[self.i] == '"' && self.c.get(self.i + 1) != Some(&'"'))
                    {
                        self.i += if self.c[self.i] == '"' { 2 } else { 1 };
                    }
                    self.i += 1;
                    atom += &self.c[st..self.i.min(self.c.len())]
                        .iter()
                        .collect::<String>();
                }
                '\'' => {
                    let st = self.i;
                    self.i += 1;
                    while self.i < self.c.len() && self.c[self.i] != '\'' {
                        self.i += 1;
                    }
                    self.i += 1;
                    atom += &self.c[st..self.i.min(self.c.len())]
                        .iter()
                        .collect::<String>();
                }
                '(' => {
                    self.i += 1;
                    let name = atom.trim().to_string();
                    atom.clear();
                    let mut args = Vec::new();
                    loop {
                        if self.c.get(self.i) == Some(&')') {
                            self.i += 1;
                            break;
                        }
                        args.push(self.expr(&[',', ')', ';'])?);
                        match self.c.get(self.i) {
                            Some(',') | Some(';') => self.i += 1,
                            Some(')') => {
                                self.i += 1;
                                break;
                            }
                            _ => bail!("missing ')' — parentheses are unbalanced"),
                        }
                    }
                    parts.push(if name.is_empty() {
                        Xl::Expr(args)
                    } else {
                        Xl::Func(name.to_uppercase(), args)
                    });
                    continue;
                }
                _ => {
                    if "+-*/^&=<>".contains(ch) && !atom.trim().is_empty() {
                        parts.push(Xl::Atom(atom.trim().to_string()));
                        atom.clear();
                    }
                    if "+-*/^&=<>".contains(ch) {
                        let mut op = ch.to_string();
                        if let Some(n) = self.c.get(self.i + 1).filter(|n| {
                            (ch == '<' && (**n == '=' || **n == '>')) || (ch == '>' && **n == '=')
                        }) {
                            op.push(*n);
                            self.i += 1;
                        }
                        parts.push(Xl::Atom(op));
                    } else {
                        atom.push(ch);
                    }
                    self.i += 1;
                    continue;
                }
            }
        }
        if !atom.trim().is_empty() {
            parts.push(Xl::Atom(atom.trim().to_string()));
        }
        Ok(if parts.len() == 1 {
            parts.pop().unwrap()
        } else {
            Xl::Expr(parts)
        })
    }
}

fn show(x: &Xl) -> String {
    match x {
        Xl::Atom(a) => a.clone(),
        Xl::Func(n, args) => format!(
            "{n}({})",
            args.iter().map(show).collect::<Vec<_>>().join(",")
        ),
        Xl::Expr(p) => p.iter().map(show).collect::<Vec<_>>().join(""),
    }
}

fn atom_desc(a: &str) -> Option<String> {
    let re_ref = regex::Regex::new(
        r"^(?:(?:'[^']+'|[A-Za-z0-9_]+)!)?\$?[A-Za-z]{1,3}\$?\d*(?::\$?[A-Za-z]{1,3}\$?\d*)?$",
    )
    .unwrap();
    if a.starts_with('"') {
        let inner = a.trim_matches('"');
        if inner.starts_with(['>', '<', '=']) || inner.contains('*') || inner.contains('?') {
            return Some(format!(
                "criteria {a} ({})",
                if inner.contains(['*', '?']) {
                    "wildcard match"
                } else {
                    "comparison"
                }
            ));
        }
        return Some(format!("text {a}"));
    }
    if re_ref.is_match(a)
        && a.chars().any(|c| c.is_ascii_alphabetic())
        && !["TRUE", "FALSE"].contains(&a.to_uppercase().as_str())
    {
        let sheet = a
            .split_once('!')
            .map(|(s, _)| format!(" on sheet {}", s.trim_matches('\'')))
            .unwrap_or_default();
        let r = a.rsplit('!').next().unwrap();
        let kind = if r.contains(':') {
            if r.chars().filter(|c| c.is_ascii_digit()).count() == 0 {
                "whole column(s)"
            } else {
                "range"
            }
        } else {
            "cell"
        };
        let abs = if r.contains('$') {
            ", with $ absolute parts that don't shift when copied"
        } else {
            ""
        };
        return Some(format!("{kind} {r}{sheet}{abs}"));
    }
    match a.to_uppercase().as_str() {
        "TRUE" | "FALSE" => Some(format!("boolean {a}")),
        "0" => Some("0 (often FALSE = exact match)".into()),
        _ => None,
    }
}

fn explain_node(x: &Xl, depth: usize, out: &mut String) {
    let ind = "  ".repeat(depth);
    match x {
        Xl::Func(n, args) => {
            let info = XL_FNS.iter().find(|f| &f.name == n);
            *out += &format!(
                "{ind}{n}(…) — {}\n",
                info.map(|f| f.description.as_str()).unwrap_or("function")
            );
            let names: Vec<String> = info
                .map(|f| {
                    f.syntax
                        .split_once('(')
                        .map(|(_, r)| {
                            r.trim_end_matches(')')
                                .split(',')
                                .map(|p| p.trim().trim_matches(['[', ']']).to_string())
                                .collect()
                        })
                        .unwrap_or_default()
                })
                .unwrap_or_default();
            for (i, a) in args.iter().enumerate() {
                let label = names
                    .get(i)
                    .filter(|n| !n.contains("..."))
                    .cloned()
                    .unwrap_or_else(|| format!("arg {}", i + 1));
                match a {
                    Xl::Func(..) | Xl::Expr(_)
                        if matches!(a, Xl::Func(..)) || show(a).contains('(') =>
                    {
                        *out += &format!("{ind}  • {label}: {}\n", show(a));
                        explain_node(a, depth + 2, out);
                    }
                    _ => {
                        *out += &format!(
                            "{ind}  • {label}: {}{}\n",
                            show(a),
                            atom_desc(&show(a))
                                .map(|d| format!(" → {d}"))
                                .unwrap_or_default()
                        )
                    }
                }
            }
        }
        Xl::Expr(parts) => {
            for p in parts {
                match p {
                    Xl::Func(..) => explain_node(p, depth, out),
                    Xl::Atom(a)
                        if "+-*/^&=<>".contains(a.as_str())
                            || ["<=", ">=", "<>"].contains(&a.as_str()) =>
                    {
                        let op = match a.as_str() {
                            "&" => "joins text",
                            "=" => "equals",
                            "<>" => "not equal",
                            "^" => "power",
                            _ => "operator",
                        };
                        *out += &format!("{ind}{a}  ({op})\n");
                    }
                    other => {
                        *out += &format!(
                            "{ind}{}{}\n",
                            show(other),
                            atom_desc(&show(other))
                                .map(|d| format!(" — {d}"))
                                .unwrap_or_default()
                        )
                    }
                }
            }
        }
        Xl::Atom(a) => {
            *out += &format!(
                "{ind}{a}{}\n",
                atom_desc(a).map(|d| format!(" — {d}")).unwrap_or_default()
            )
        }
    }
}

fn excel_explain(_: &Ctx, a: &Args) -> Result<String> {
    let f = a.str("formula")?;
    let body = f.trim().trim_start_matches('=');
    let mut p = XlParser {
        c: body.chars().collect(),
        i: 0,
    };
    let tree = p.expr(&[])?;
    if p.i < p.c.len() {
        bail!(
            "unexpected '{}' at position {} — check parentheses",
            p.c[p.i],
            p.i + 2
        );
    }
    let mut s = heading("Formula Breakdown") + &format!("Formula: ={body}\n\n");
    explain_node(&tree, 0, &mut s);
    let fns: Vec<String> = {
        let re = regex::Regex::new(r"([A-Z][A-Z0-9.]*)\(").unwrap();
        let mut v: Vec<String> = re
            .captures_iter(&body.to_uppercase())
            .map(|c| c[1].to_string())
            .collect();
        v.dedup();
        v
    };
    let mut tips = Vec::new();
    if fns.iter().any(|f| f == "VLOOKUP") {
        tips.push("VLOOKUP breaks when columns are inserted; XLOOKUP or INDEX/MATCH are sturdier.");
    }
    if fns.iter().filter(|f| *f == "IF").count() >= 3
        || body.to_uppercase().matches("IF(").count() >= 3
    {
        tips.push("Deeply nested IFs are hard to read; consider IFS() or a lookup table.");
    }
    if fns
        .iter()
        .any(|f| ["OFFSET", "INDIRECT", "NOW", "TODAY", "RAND"].contains(&f.as_str()))
    {
        tips.push("Contains a volatile function — it recalculates on every change and can slow big workbooks.");
    }
    if !fns.iter().any(|f| f == "IFERROR" || f == "IFNA")
        && fns
            .iter()
            .any(|f| ["VLOOKUP", "XLOOKUP", "MATCH", "INDEX"].contains(&f.as_str()))
    {
        tips.push(
            "Lookups return #N/A when nothing matches; wrap with IFERROR/IFNA if that's expected.",
        );
    }
    if !tips.is_empty() {
        s += &format!(
            "\nTips:\n{}",
            tips.iter()
                .map(|t| format!("  • {t}\n"))
                .collect::<String>()
        );
    }
    Ok(s.trim_end().to_string())
}

fn excel_build(_: &Ctx, a: &Args) -> Result<String> {
    let desc = a.str("description")?;
    let l = desc.to_lowercase();
    let has = |w: &str| l.contains(w);
    let any = |ws: &[&str]| ws.iter().any(|w| l.contains(w));
    let r = |i: usize| XL_RECIPES.get(i).cloned().unwrap_or_default();
    let extra = |s: &str| s.to_string();
    let body = if has("sum") && any(&["where", " if", "condition", "criteria", "only"]) {
        if any(&["multiple", " and ", "conditions", "both"]) {
            r(0)
        } else {
            r(1)
        }
    } else if has("count") && has("unique") || has("distinct") {
        r(2)
    } else if has("count") && any(&["where", " if", "condition", "criteria", "how many"]) {
        extra(
            "FORMULA: =COUNTIF(range, criteria)   or   =COUNTIFS(range1, crit1, range2, crit2)\n\nEXAMPLES:\n  =COUNTIF(A:A, \"Apple\")\n  =COUNTIF(B:B, \">100\")\n  =COUNTIFS(A:A, \"Apple\", B:B, \">=10\")\n  =COUNTIF(A:A, \"*berry*\")   (wildcard)\n\nCount non-blank cells: =COUNTA(A:A)   Count blanks: =COUNTBLANK(A1:A100)",
        )
    } else if any(&["average", "mean"]) && any(&["where", " if", "condition", "criteria"]) {
        extra(
            "FORMULA: =AVERAGEIF(range, criteria, [average_range])   or   =AVERAGEIFS(average_range, range1, crit1, …)\n\nEXAMPLE:\n  =AVERAGEIF(A:A, \"East\", C:C)\n  =AVERAGEIFS(C:C, A:A, \"East\", B:B, \">=2024-01-01\")",
        )
    } else if has("last") && any(&["non-empty", "non empty", "value", "row", "entry"]) {
        r(3)
    } else if any(&["percent", "%"])
        && any(&["change", "increase", "decrease", "growth", "difference"])
    {
        r(4)
    } else if any(&["percent of", "percentage of", "share of", "% of total"]) {
        extra(
            "FORMULA: =part / total   (format the cell as %)\n\nEXAMPLE:\n  =B2/SUM($B$2:$B$100)\n\nThe $ signs keep the total range fixed when you copy the formula down.",
        )
    } else if any(&["vlookup", "lookup", "look up", "find the value", "match"]) {
        r(5)
    } else if has("duplicate") {
        r(6)
    } else if any(&["concatenate", "combine", "join", "merge text", "full name"]) {
        r(7)
    } else if any(&[
        "split",
        "extract",
        "first name",
        "last name",
        "before",
        "after",
        "left",
        "right",
        "middle",
    ]) && any(&[
        "text",
        "name",
        "string",
        "character",
        "word",
        "cell",
        "email",
        "domain",
    ]) {
        extra(
            "TEXT EXTRACTION:\n  First word:       =TEXTBEFORE(A1, \" \")              (365)   or =LEFT(A1, FIND(\" \", A1)-1)\n  After first space: =TEXTAFTER(A1, \" \")              (365)   or =MID(A1, FIND(\" \", A1)+1, 999)\n  Last word:        =TEXTAFTER(A1, \" \", -1)\n  Email domain:     =TEXTAFTER(A1, \"@\")                     or =MID(A1, FIND(\"@\", A1)+1, 999)\n  Split to columns: =TEXTSPLIT(A1, \",\")\n  First N chars:    =LEFT(A1, 5)    Last N: =RIGHT(A1, 4)",
        )
    } else if any(&[
        "rank", "top", "bottom", "largest", "smallest", "highest", "lowest",
    ]) {
        r(8)
    } else if any(&["workday", "business day", "working day", "weekday"]) {
        extra(
            "WORKING DAYS:\n  Count between dates:  =NETWORKDAYS(A1, B1, holidays)\n  Date after N workdays: =WORKDAY(A1, 10, holidays)\n  Custom weekends:      =NETWORKDAYS.INTL(A1, B1, 7)   (7 = Fri/Sat weekend)\n  Day name:             =TEXT(A1, \"dddd\")",
        )
    } else if any(&["age", "years old", "birthday"]) {
        extra(
            "AGE FROM BIRTH DATE:\n  =DATEDIF(A1, TODAY(), \"Y\")                       (whole years)\n  =DATEDIF(A1, TODAY(), \"Y\") & \"y \" & DATEDIF(A1, TODAY(), \"YM\") & \"m\"\n  =YEARFRAC(A1, TODAY())                           (fractional years)",
        )
    } else if has("date") && any(&["difference", "between", "days", "months", "years"]) {
        r(9)
    } else if any(&["dropdown", "drop-down", "validation"]) {
        r(10)
    } else if any(&["error", "#n/a", "#div", "iferror"]) {
        extra(
            "HANDLE ERRORS:\n  =IFERROR(your_formula, \"\")              (any error → blank)\n  =IFNA(XLOOKUP(…), \"Not found\")         (only #N/A)\n  Avoid #DIV/0!: =IF(B1=0, \"\", A1/B1)",
        )
    } else if any(&[
        "grade",
        "if score",
        "nested if",
        "tier",
        "bracket",
        "category based",
    ]) {
        extra(
            "TIERS / GRADES:\n  =IFS(A1>=90, \"A\", A1>=80, \"B\", A1>=70, \"C\", A1>=60, \"D\", TRUE, \"F\")      (2019+)\n  Lookup table (easier to maintain), thresholds ascending in D:E:\n  =XLOOKUP(A1, D2:D6, E2:E6, , -1)\n  =VLOOKUP(A1, $D$2:$E$6, 2, TRUE)",
        )
    } else if any(&["running total", "cumulative", "running sum"]) {
        extra(
            "RUNNING TOTAL:\n  In C2: =SUM($B$2:B2)   then fill down\n  365 single formula: =SCAN(0, B2:B100, LAMBDA(a, x, a + x))",
        )
    } else if any(&["round"]) {
        extra(
            "ROUNDING:\n  =ROUND(A1, 2)  =ROUNDUP(A1, 0)  =ROUNDDOWN(A1, 0)\n  To nearest 5: =MROUND(A1, 5)   Up to multiple: =CEILING(A1, 0.25)   Down: =FLOOR(A1, 0.25)",
        )
    } else if any(&["filter", "rows where", "list all", "extract rows"]) {
        extra(
            "FILTER ROWS (365):\n  =FILTER(A2:D100, C2:C100=\"East\", \"None\")\n  Multiple conditions (AND): =FILTER(A2:D100, (C2:C100=\"East\")*(D2:D100>100))\n  OR: =FILTER(A2:D100, (C2:C100=\"East\")+(C2:C100=\"West\"))\n  Sorted: =SORT(FILTER(…), 4, -1)",
        )
    } else if any(&["sum", "total", "add up"]) {
        extra(
            "SUM:\n  =SUM(A1:A10)          =SUM(A:A)\n  Visible rows only (after filtering): =SUBTOTAL(109, A2:A100)\n  Conditional: see SUMIF / SUMIFS",
        )
    } else {
        r(11)
    };
    Ok(format!(
        "{}Request: {desc}\n\n{body}",
        heading("Formula Builder")
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn run(f: fn(&Ctx, &Args) -> Result<String>, v: serde_json::Value) -> String {
        f(&Ctx::test(), &Args::of(v)).unwrap()
    }

    #[test]
    fn sql() {
        let f = run(
            sql_format,
            json!({"sql": "select a, b from t join u on t.id=u.tid where x > 1 and y in (select z from w) order by a desc"}),
        );
        assert!(f.contains("SELECT\n    a,\n    b\nFROM\n    t\nJOIN u ON t.id = u.tid\nWHERE\n    x > 1\n    AND y IN ("), "{f}");
        let e = run(sql_explain, json!({"sql": "DELETE FROM users"}));
        assert!(e.contains("EVERY row"), "{e}");
        let e = run(
            sql_explain,
            json!({"sql": "SELECT * FROM a LEFT JOIN b ON a.id = b.aid WHERE name = NULL LIMIT 5"}),
        );
        assert!(
            e.contains("LEFT JOIN")
                && e.contains("IS NULL")
                && e.contains("SELECT *")
                && e.contains("without ORDER BY"),
            "{e}"
        );
        let b = run(sql_build, json!({"description": "count orders by status"}));
        assert!(
            b.contains("SELECT status, COUNT(*) AS orders_count\nFROM orders\nGROUP BY status"),
            "{b}"
        );
        let b = run(
            sql_build,
            json!({"description": "create table users with name, email, age, is_active", "dialect": "postgresql"}),
        );
        assert!(
            b.contains("email VARCHAR(255) UNIQUE")
                && b.contains("age INTEGER")
                && b.contains("is_active BOOLEAN"),
            "{b}"
        );
        assert!(
            run(
                sql_build,
                json!({"description": "get users where age greater than 18 and country is US"})
            )
            .contains("WHERE age > 18 AND country = 'US'")
        );
        assert!(
            run(
                sql_build,
                json!({"description": "top 5 products by price", "dialect": "sqlserver"})
            )
            .contains("SELECT TOP 5 *")
        );
        assert!(run(sql_reference, json!({"topic": "window"})).contains("ROW_NUMBER"));
    }

    #[test]
    fn excel() {
        assert_eq!(XL_FNS.len(), 79);
        assert!(run(excel_lookup, json!({"query": "xlookup"})).contains("Syntax: XLOOKUP("));
        assert!(
            run(excel_lookup, json!({"query": "statistical"}))
                .contains("Excel Statistical Functions")
        );
        let e = run(
            excel_explain,
            json!({"formula": "=IF(VLOOKUP(A1,Sheet2!A:C,3,0)>100,\"High\",\"Low\")"}),
        );
        assert!(
            e.contains("VLOOKUP(…)")
                && e.contains("whole column(s) A:C on sheet Sheet2")
                && e.contains("XLOOKUP or INDEX/MATCH"),
            "{e}"
        );
        assert!(excel_explain(&Ctx::test(), &Args::of(json!({"formula": "=SUM(A1:A3"}))).is_err());
        assert!(
            run(
                excel_build,
                json!({"description": "sum column B where column A is Apple"})
            )
            .contains("SUMIF(")
        );
        assert!(
            run(
                excel_build,
                json!({"description": "count unique values in A1:A100"})
            )
            .contains("UNIQUE")
        );
        assert!(
            run(
                excel_build,
                json!({"description": "extract the domain from an email"})
            )
            .contains("TEXTAFTER")
        );
    }
}
