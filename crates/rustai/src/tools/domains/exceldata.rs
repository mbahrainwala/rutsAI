//! Excel data analysis and how-to guides: charts, conditional formatting, pivots, VBA, shortcuts
//! (ExcelDataTool). The guide texts are extracted from the Java tool into refdata/excel_guides.json,
//! each with its original keyword condition.

use std::sync::LazyLock;

use anyhow::{Result, bail};
use serde::Deserialize;

use super::data::read_csv;
use super::util::heading;
use crate::tools::{Access, Args, Ctx, Tool, Ty, fmt_num, fmt_sig, req};

#[derive(Deserialize)]
struct Branch {
    cond: String,
    text: String,
}

#[derive(Deserialize)]
struct Guide {
    prefix: String,
    branches: Vec<Branch>,
    suffix: String,
}

#[derive(Deserialize)]
struct Guides {
    chart: Guide,
    conditional_format: Guide,
    pivot: Guide,
    vba: Guide,
    shortcuts: Guide,
}

static GUIDES: LazyLock<Guides> =
    LazyLock::new(|| serde_json::from_str(include_str!("refdata/excel_guides.json")).unwrap());

/// Evaluates the extracted Java conditions: "word" means `text.contains(word)`, with && || ! ( ),
/// `true`, and `all` (the query is exactly "all").
fn eval(cond: &str, text: &str) -> bool {
    struct P<'a> {
        s: &'a [u8],
        i: usize,
        text: &'a str,
    }
    impl P<'_> {
        fn ws(&mut self) {
            while self.i < self.s.len() && self.s[self.i].is_ascii_whitespace() {
                self.i += 1;
            }
        }
        fn or(&mut self) -> bool {
            let mut v = self.and();
            loop {
                self.ws();
                if self.s[self.i..].starts_with(b"||") {
                    self.i += 2;
                    let r = self.and();
                    v = v || r;
                } else {
                    return v;
                }
            }
        }
        fn and(&mut self) -> bool {
            let mut v = self.atom();
            loop {
                self.ws();
                if self.s[self.i..].starts_with(b"&&") {
                    self.i += 2;
                    let r = self.atom();
                    v = v && r;
                } else {
                    return v;
                }
            }
        }
        fn atom(&mut self) -> bool {
            self.ws();
            match self.s.get(self.i) {
                Some(b'!') => {
                    self.i += 1;
                    !self.atom()
                }
                Some(b'(') => {
                    self.i += 1;
                    let v = self.or();
                    self.ws();
                    self.i += 1; // ')'
                    v
                }
                Some(b'"') => {
                    let st = self.i;
                    self.i += 1;
                    while self.i < self.s.len() && self.s[self.i] != b'"' {
                        self.i += if self.s[self.i] == b'\\' { 2 } else { 1 };
                    }
                    self.i += 1;
                    let w: String = serde_json::from_slice(&self.s[st..self.i]).unwrap_or_default();
                    self.text.contains(&w)
                }
                _ => {
                    let st = self.i;
                    while self.i < self.s.len() && self.s[self.i].is_ascii_alphanumeric() {
                        self.i += 1;
                    }
                    match &self.s[st..self.i] {
                        b"true" => true,
                        b"all" => self.text.trim() == "all",
                        _ => false,
                    }
                }
            }
        }
    }
    P {
        s: cond.as_bytes(),
        i: 0,
        text,
    }
    .or()
}

fn first_match(g: &Guide, text: &str) -> String {
    let body = g
        .branches
        .iter()
        .find(|b| eval(&b.cond, text))
        .map(|b| b.text.as_str())
        .unwrap_or("");
    format!("{}{}{}", g.prefix, body, g.suffix)
        .trim_end()
        .to_string()
}

pub fn tools() -> Vec<Tool> {
    vec![
        Tool {
            name: "excel_analyze_data",
            group: "excel",
            description: "Analyze CSV/tab-separated data pasted from Excel: per-column stats, data quality and ready-to-use formulas with the right cell ranges.",
            keywords: "excel analyze data spreadsheet summary statistics columns quality formulas",
            params: vec![req(
                "data",
                Ty::Str,
                "CSV or tab-separated data with a header row",
            )],
            access: Access::Pure,
            run: analyze,
        },
        Tool {
            name: "excel_chart_recommend",
            group: "excel",
            description: "Recommend an Excel chart type for the data and goal described (trend, share, comparison, correlation, heat map, funnel, timeline).",
            keywords: "excel chart recommend which chart graph type visualize",
            params: vec![req(
                "description",
                Ty::Str,
                "your data and what you want to show",
            )],
            access: Access::Pure,
            run: |_, a| {
                Ok(first_match(
                    &GUIDES.chart,
                    &a.str("description")?.to_lowercase(),
                ))
            },
        },
        Tool {
            name: "excel_conditional_format",
            group: "excel",
            description: "Conditional formatting rules for Excel: duplicates, above/below average, traffic lights, whole-row highlights, zebra stripes, data bars, blanks.",
            keywords: "excel conditional formatting highlight rule color cells duplicates",
            params: vec![req("description", Ty::Str, "what to highlight")],
            access: Access::Pure,
            run: |_, a| {
                Ok(first_match(
                    &GUIDES.conditional_format,
                    &a.str("description")?.to_lowercase(),
                ))
            },
        },
        Tool {
            name: "excel_pivot_guide",
            group: "excel",
            description: "Step-by-step pivot table instructions for your columns and the summary you want.",
            keywords: "excel pivot table guide summarize group how to",
            params: vec![req(
                "description",
                Ty::Str,
                "your columns and what to summarize",
            )],
            access: Access::Pure,
            run: pivot,
        },
        Tool {
            name: "excel_vba_snippet",
            group: "excel",
            description: "VBA macro code for common automation: loop and highlight, delete blank rows, export PDF, consolidate sheets, split to sheets by unique value, protect sheets.",
            keywords: "excel vba macro code automate script",
            params: vec![req("description", Ty::Str, "what to automate")],
            access: Access::Pure,
            run: |_, a| {
                Ok(first_match(
                    &GUIDES.vba,
                    &a.str("description")?.to_lowercase(),
                ))
            },
        },
        Tool {
            name: "excel_shortcut_reference",
            group: "excel",
            description: "Excel keyboard shortcuts by action or category (navigation, selection, formatting, formulas, data, file) or 'all'.",
            keywords: "excel keyboard shortcuts hotkeys keys",
            params: vec![req("query", Ty::Str, "action, category or 'all'")],
            access: Access::Pure,
            run: shortcuts,
        },
    ]
}

fn col_letter(mut i: usize) -> String {
    let mut s = String::new();
    i += 1;
    while i > 0 {
        let r = (i - 1) % 26;
        s.insert(0, (b'A' + r as u8) as char);
        i = (i - 1) / 26;
    }
    s
}

fn analyze(_: &Ctx, a: &Args) -> Result<String> {
    let (h, rows) = read_csv(&a.str("data")?, true)?;
    if rows.is_empty() {
        bail!("need a header row and at least one data row");
    }
    let last = rows.len() + 1;
    let mut s = heading("Data Analysis")
        + &format!(
            "Rows: {} | Columns: {}\nHeaders: {}\n\nCOLUMN ANALYSIS\n",
            rows.len(),
            h.len(),
            h.join(", ")
        );
    let mut missing = 0;
    let mut formulas = String::new();
    for (i, name) in h.iter().enumerate() {
        let vals: Vec<&str> = rows
            .iter()
            .map(|r| r.get(i).map(|x| x.trim()).unwrap_or(""))
            .collect();
        let blanks = vals.iter().filter(|v| v.is_empty()).count();
        missing += blanks;
        let nums: Vec<f64> = vals
            .iter()
            .filter(|v| !v.is_empty())
            .filter_map(|v| v.replace([',', '$', '%'], "").parse().ok())
            .collect();
        let present = vals.len() - blanks;
        let col = col_letter(i);
        s += &format!("\n  {name} (column {col}):\n");
        if present > 0 && nums.len() * 10 >= present * 9 {
            let sum: f64 = nums.iter().sum();
            let mean = sum / nums.len() as f64;
            let mut sorted = nums.clone();
            sorted.sort_by(f64::total_cmp);
            let n = sorted.len();
            let median = if n % 2 == 1 {
                sorted[n / 2]
            } else {
                (sorted[n / 2 - 1] + sorted[n / 2]) / 2.0
            };
            s += &format!(
                "    Type: numeric\n    Min: {} | Max: {} | Mean: {} | Median: {} | Sum: {}\n    Count: {}{}\n",
                fmt_num(sorted[0]),
                fmt_num(sorted[n - 1]),
                fmt_sig(mean, 6),
                fmt_num(median),
                fmt_num(sum),
                n,
                if blanks > 0 {
                    format!(" | Blanks: {blanks}")
                } else {
                    String::new()
                }
            );
            formulas += &format!(
                "  {name}:\n    =SUM({col}2:{col}{last})  =AVERAGE({col}2:{col}{last})  =MEDIAN({col}2:{col}{last})\n    =MAX({col}2:{col}{last})  =COUNTIF({col}2:{col}{last},\">\"&AVERAGE({col}2:{col}{last}))\n"
            );
        } else {
            let mut freq: std::collections::HashMap<&str, usize> = std::collections::HashMap::new();
            for v in vals.iter().filter(|v| !v.is_empty()) {
                *freq.entry(v).or_default() += 1;
            }
            let mut top: Vec<_> = freq.iter().collect();
            top.sort_by(|a, b| b.1.cmp(a.1).then(a.0.cmp(b.0)));
            s += &format!(
                "    Type: text\n    Unique values: {}{}\n",
                freq.len(),
                if blanks > 0 {
                    format!(" | Blanks: {blanks}")
                } else {
                    String::new()
                }
            );
            if freq.len() <= 20 {
                s += &format!(
                    "    Values: {}\n",
                    top.iter()
                        .take(10)
                        .map(|(k, v)| format!("{k} ({v})"))
                        .collect::<Vec<_>>()
                        .join(", ")
                );
                if let Some((k, _)) = top.first() {
                    formulas += &format!(
                        "  {name}:\n    =COUNTIF({col}2:{col}{last},\"{k}\")  =COUNTA(UNIQUE({col}2:{col}{last}))\n"
                    );
                }
            }
        }
    }
    let total = rows.len() * h.len();
    s += &format!(
        "\nDATA QUALITY\n  Completeness: {:.1}%\n  Missing cells: {missing}/{total}\n",
        100.0 * (total - missing) as f64 / total as f64
    );
    if !formulas.is_empty() {
        s += &format!("\nSUGGESTED FORMULAS (header in row 1)\n{formulas}");
    }
    Ok(s.trim_end().to_string())
}

fn pivot(_: &Ctx, a: &Args) -> Result<String> {
    let l = a.str("description")?.to_lowercase();
    let has = |w: &[&str]| w.iter().any(|x| l.contains(x));
    let mut mid = String::new();
    if has(&["revenue", "sales", "amount"]) {
        mid += "  ROWS:     Product (or the main category)\n";
        if has(&["region", "area", "location"]) {
            mid += "  COLUMNS:  Region\n";
        } else if has(&["month", "quarter", "year"]) {
            mid += "  COLUMNS:  Date (Excel auto-groups into months/quarters)\n";
        }
        mid += "  VALUES:   Sum of Revenue\n";
        if has(&["quantity", "count"]) {
            mid += "            Count/Sum of Quantity\n";
        }
        if l.contains("month") && has(&["region", "product"]) {
            mid += "  FILTERS:  Date (or use Timeline slicer)\n";
        }
    } else {
        mid += "  ROWS:     Your main grouping category\n  COLUMNS:  Your secondary grouping (or leave empty)\n  VALUES:   The numbers to summarize (Sum, Count, Average)\n  FILTERS:  Fields to filter the entire pivot by\n";
    }
    Ok(
        format!("{}{mid}{}", GUIDES.pivot.prefix, GUIDES.pivot.suffix)
            .trim_end()
            .to_string(),
    )
}

fn shortcuts(_: &Ctx, a: &Args) -> Result<String> {
    let q = a.str("query")?.trim().to_lowercase();
    let g = &GUIDES.shortcuts;
    let body: String = g
        .branches
        .iter()
        .filter(|b| eval(&b.cond, &q))
        .map(|b| b.text.as_str())
        .collect();
    if body.is_empty() {
        return Ok(format!(
            "{}No shortcuts matched '{q}'.\nTry: navigation, selection, formatting, formulas, data, file, or all",
            g.prefix
        ));
    }
    Ok(format!("{}{body}", g.prefix).trim_end().to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn excel_guides() {
        assert!(eval(
            r#""loop" && ("highlight" || "color")"#,
            "loop and color cells"
        ));
        assert!(!eval(r#""loop" && ("highlight" || "color")"#, "loop rows"));
        assert!(eval(r#"all || "nav""#, "all"));
        let run = |name: &str, v: serde_json::Value| {
            let t = tools().into_iter().find(|t| t.name == name).unwrap();
            (t.run)(&Ctx::test(), &Args::of(v)).unwrap()
        };
        assert!(
            run(
                "excel_vba_snippet",
                json!({"description": "loop through rows and highlight if > 100"})
            )
            .contains("Sub HighlightCells()")
        );
        assert!(
            run(
                "excel_chart_recommend",
                json!({"description": "monthly sales trend"})
            )
            .to_lowercase()
            .contains("line")
        );
        assert!(
            run(
                "excel_conditional_format",
                json!({"description": "highlight duplicates in column A"})
            )
            .contains("COUNTIF")
        );
        let p = run(
            "excel_pivot_guide",
            json!({"description": "sales by region"}),
        );
        assert!(
            p.contains("COLUMNS:  Region") && p.contains("STEP 3"),
            "{p}"
        );
        assert!(run("excel_shortcut_reference", json!({"query": "paste"})).contains("Ctrl"));
        let d = run(
            "excel_analyze_data",
            json!({"data": "name\tsales\nA\t10\nB\t20\nC\t\n"}),
        );
        assert!(
            d.contains("=SUM(B2:B4)") && d.contains("Missing cells: 1/6"),
            "{d}"
        );
    }
}
