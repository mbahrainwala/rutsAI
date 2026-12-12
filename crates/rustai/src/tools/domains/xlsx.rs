//! Excel workbooks (ExcelTool): read .xlsx/.xls/.ods with calamine, create and edit .xlsx with
//! umya-spreadsheet. Writes go only to the tools write folder.

use std::io::Cursor;

use anyhow::{Context, Result, anyhow, bail};
use calamine::{Data, Reader, open_workbook_auto_from_rs};
use serde_json::Value;
use umya_spreadsheet::{
    Coordinate, HorizontalAlignmentValues, Pane, PaneStateValues, PaneValues, Worksheet,
};

use super::files::{load, size};
use super::util::heading;
use crate::tools::{Access, Args, Ctx, Tool, Ty, opt, req};

const MAX_TEXT: usize = 100_000;

pub fn tools() -> Vec<Tool> {
    vec![
        Tool {
            name: "excel_to_text",
            group: "documents",
            description: "Read an Excel workbook (.xlsx, .xls, .ods) as markdown tables, one per sheet, with formulas shown next to their values (e.g. 1500 [=SUM(B2:B5)]). Path, URL or base64:.",
            keywords: "excel read spreadsheet xlsx xls workbook sheet open contents table",
            params: vec![
                req("source", Ty::Str, "file path, URL, or base64: content"),
                opt("sheet", Ty::Str, "only this sheet"),
                opt("maxRows", Ty::Int, "rows per sheet (default 500)"),
            ],
            access: Access::ReadFiles,
            run: excel_to_text,
        },
        Tool {
            name: "excel_create",
            group: "documents",
            description: "Create a styled .xlsx workbook. Optional frontmatter between --- lines (font, fontSize, accentColor, alternateRows, freezeHeader, autoWidth, title, author). Content: '## Sheet: Name' starts a sheet; '# Heading' adds a bold heading row; markdown tables (first row = header); cells starting with = are formulas; cell prefixes {bold} {currency} {pct} {date} {int} {color:#hex} {bg:#hex}; '::: widths 25 12 12' and '::: freeze 1 0'.",
            keywords: "excel create spreadsheet xlsx workbook new make save budget table export",
            params: vec![
                req(
                    "outputPath",
                    Ty::Str,
                    "where to save the .xlsx (relative to the current folder; sub-folders are created)",
                ),
                req("content", Ty::Str, "frontmatter + sheet definitions"),
            ],
            access: Access::WriteFiles,
            run: excel_create,
        },
        Tool {
            name: "excel_edit",
            group: "documents",
            description: "Edit an .xlsx with a JSON array of operations: set_cell {sheet,cell,value|formula}; append_row {sheet,values}; insert_row {sheet,after_row,values}; delete_row {sheet,row}; fill_formula {sheet,range,formula with {row}/{col}}; set_style {sheet,range,bold,bgColor,fontColor,format}; set_column_width {sheet,column,width}; freeze_panes {sheet,rows,cols}; add_sheet {name}; rename_sheet {from,to}; delete_sheet {name}.",
            keywords: "excel edit update modify spreadsheet xlsx cell row formula sheet style",
            params: vec![
                req(
                    "source",
                    Ty::Str,
                    "the .xlsx to edit (must be inside the current folder unless outputPath is given)",
                ),
                req("operations", Ty::Str, "JSON array of operations"),
                opt(
                    "outputPath",
                    Ty::Str,
                    "save here instead of overwriting the source",
                ),
            ],
            access: Access::WriteFiles,
            run: excel_edit,
        },
    ]
}

// ── reading ─────────────────────────────────────────────────────────────────

pub fn col_letter(mut c: u32) -> String {
    // 1-based
    let mut s = String::new();
    while c > 0 {
        let r = (c - 1) % 26;
        s.insert(0, (b'A' + r as u8) as char);
        c = (c - 1) / 26;
    }
    s
}

fn col_index(s: &str) -> Result<u32> {
    let s = s.trim().to_ascii_uppercase();
    if s.is_empty() || !s.chars().all(|c| c.is_ascii_uppercase()) || s.len() > 3 {
        bail!("invalid column '{s}'");
    }
    Ok(s.bytes().fold(0, |a, b| a * 26 + (b - b'A' + 1) as u32))
}

/// "B12" → (col 2, row 12), 1-based.
fn parse_cell(s: &str) -> Result<(u32, u32)> {
    let s = s.trim().replace('$', "");
    let split = s
        .find(|c: char| c.is_ascii_digit())
        .ok_or_else(|| anyhow!("invalid cell '{s}'"))?;
    let col = col_index(&s[..split])?;
    let row: u32 = s[split..]
        .parse()
        .map_err(|_| anyhow!("invalid cell '{s}'"))?;
    if row == 0 {
        bail!("invalid cell '{s}'");
    }
    Ok((col, row))
}

fn parse_range(s: &str) -> Result<((u32, u32), (u32, u32))> {
    let (a, b) = s.split_once(':').unwrap_or((s, s));
    let (c1, r1) = parse_cell(a)?;
    let (c2, r2) = parse_cell(b)?;
    if (c2 - c1.min(c2) + 1) as u64 * (r2 - r1.min(r2) + 1) as u64 > 200_000 {
        bail!("range {s} is too large");
    }
    Ok(((c1.min(c2), r1.min(r2)), (c1.max(c2), r1.max(r2))))
}

fn serial_to_date(v: f64) -> String {
    let base = chrono::NaiveDate::from_ymd_opt(1899, 12, 30)
        .unwrap()
        .and_hms_opt(0, 0, 0)
        .unwrap();
    let dt = base + chrono::Duration::milliseconds((v * 86_400_000.0).round() as i64);
    if v.fract().abs() < 1e-9 {
        dt.format("%Y-%m-%d").to_string()
    } else if v < 1.0 {
        dt.format("%H:%M:%S").to_string()
    } else {
        dt.format("%Y-%m-%d %H:%M").to_string()
    }
}

fn show(d: &Data) -> String {
    match d {
        Data::Empty => String::new(),
        Data::String(s) => s.replace('|', "\\|").replace('\n', " "),
        Data::Int(i) => i.to_string(),
        Data::Float(f) => {
            if f.fract() == 0.0 && f.abs() < 1e15 {
                format!("{f:.0}")
            } else {
                format!("{}", (f * 1e10).round() / 1e10)
            }
        }
        Data::Bool(b) => if *b { "TRUE" } else { "FALSE" }.into(),
        Data::DateTime(dt) => serial_to_date(dt.as_f64()),
        Data::DateTimeIso(s) | Data::DurationIso(s) => s.clone(),
        Data::Error(e) => format!("#{e:?}"),
    }
}

fn excel_to_text(ctx: &Ctx, a: &Args) -> Result<String> {
    let src = load(ctx, &a.str("source")?)?;
    let mut wb = open_workbook_auto_from_rs(Cursor::new(src.bytes.clone()))
        .map_err(|e| anyhow!("cannot read {} as a workbook: {e}", src.name))?;
    let names = wb.sheet_names();
    let only = a.opt_str("sheet");
    let max_rows = a.opt_i64("maxRows")?.unwrap_or(500).clamp(1, 10_000) as usize;
    let mut s = heading("Excel Workbook")
        + &format!(
            "Source: {}\nSize: {}\nSheets: {}\n",
            src.name,
            size(src.bytes.len() as u64),
            names.join(", ")
        );
    for (si, name) in names.iter().enumerate() {
        if only.as_ref().is_some_and(|o| !o.eq_ignore_ascii_case(name)) {
            continue;
        }
        let range = wb
            .worksheet_range(name)
            .map_err(|e| anyhow!("sheet {name}: {e}"))?;
        let formulas = wb.worksheet_formula(name).ok();
        s += &format!("\n## Sheet: {name}\n");
        let Some((r0, c0)) = range.start() else {
            s += "(empty)\n";
            continue;
        };
        let (h, w) = range.get_size();
        s += &format!(
            "Used range: {}{}:{}{} ({h} rows × {w} cols)\n\n",
            col_letter(c0 + 1),
            r0 + 1,
            col_letter(c0 + w as u32),
            r0 + h as u32
        );
        let cols = w.min(40);
        s += &format!(
            "| Row | {} |\n|---|{}\n",
            (0..cols)
                .map(|c| col_letter(c0 + c as u32 + 1))
                .collect::<Vec<_>>()
                .join(" | "),
            "---|".repeat(cols)
        );
        for (ri, row) in range.rows().enumerate().take(max_rows) {
            if row.iter().all(|c| matches!(c, Data::Empty)) {
                continue;
            }
            let abs_r = r0 + ri as u32;
            let cells: Vec<String> = row
                .iter()
                .take(cols)
                .enumerate()
                .map(|(ci, d)| {
                    let mut v = show(d);
                    if let Some(f) = formulas
                        .as_ref()
                        .and_then(|f| f.get_value((abs_r, c0 + ci as u32)))
                        .filter(|f| !f.is_empty())
                    {
                        v = format!("{v} [={}]", f.trim_start_matches('='));
                    }
                    v
                })
                .collect();
            s += &format!("| {} | {} |\n", abs_r + 1, cells.join(" | "));
            if s.len() > MAX_TEXT {
                s += &format!(
                    "\n… truncated ({} more sheet(s) not shown)\n",
                    names.len() - si - 1
                );
                return Ok(s);
            }
        }
        if h > max_rows {
            s += &format!("… {} more rows (raise maxRows)\n", h - max_rows);
        }
        if w > cols {
            s += &format!("… {} more columns not shown\n", w - cols);
        }
    }
    Ok(s)
}

// ── styling helpers ─────────────────────────────────────────────────────────

fn argb(c: &str) -> Result<String> {
    let named = match c.trim().to_lowercase().as_str() {
        "red" => "FF0000",
        "blue" => "0070C0",
        "green" => "00B050",
        "orange" => "FF6600",
        "purple" => "7030A0",
        "black" => "000000",
        "white" => "FFFFFF",
        "gray" | "grey" => "808080",
        "yellow" => "FFD700",
        "teal" => "008080",
        _ => "",
    };
    if !named.is_empty() {
        return Ok(format!("FF{named}"));
    }
    let rgb = super::color::parse_color(c)?;
    Ok(format!(
        "FF{}",
        super::color::hex(rgb)
            .trim_start_matches('#')
            .to_uppercase()
    ))
}

fn number_format(f: &str) -> String {
    match f.to_lowercase().as_str() {
        "currency" => "$#,##0.00".into(),
        "percent" | "pct" => "0.00%".into(),
        "date" => "yyyy-mm-dd".into(),
        "int" | "integer" => "#,##0".into(),
        _ => f.to_string(),
    }
}

/// Write a JSON or text value; text starting with = becomes a formula, numeric text a number.
fn set_value(ws: &mut Worksheet, col: u32, row: u32, v: &Value) {
    let cell = ws.cell_mut((col, row));
    match v {
        Value::Number(n) => {
            cell.set_value_number(n.as_f64().unwrap_or(0.0));
        }
        Value::Bool(b) => {
            cell.set_value_bool(*b);
        }
        Value::Null => {
            cell.set_value_string("");
        }
        Value::String(s) => set_text(ws, col, row, s),
        other => {
            cell.set_value_string(other.to_string());
        }
    }
}

fn set_text(ws: &mut Worksheet, col: u32, row: u32, s: &str) {
    let cell = ws.cell_mut((col, row));
    let t = s.trim();
    if let Some(f) = t.strip_prefix('=') {
        cell.set_formula(f);
    } else if let Some(n) = plain_number(t) {
        cell.set_value_number(n);
    } else if t.eq_ignore_ascii_case("true") || t.eq_ignore_ascii_case("false") {
        cell.set_value_bool(t.eq_ignore_ascii_case("true"));
    } else {
        cell.set_value_string(s);
    }
}

fn plain_number(t: &str) -> Option<f64> {
    if t.is_empty() || t.len() > 20 || (t.len() > 1 && t.starts_with('0') && !t.starts_with("0.")) {
        return None; // keep zip codes / IDs like 00123 as text
    }
    let c = t.replace(',', "");
    if t.contains(',')
        && !t
            .split(',')
            .skip(1)
            .all(|g| g.len() == 3 || g.contains('.') && g.split('.').next().unwrap().len() == 3)
    {
        return None;
    }
    c.parse::<f64>().ok().filter(|x| x.is_finite())
}

// ── create ──────────────────────────────────────────────────────────────────

struct Cfg {
    font: String,
    size: f64,
    accent: String,
    alternate: bool,
    freeze_header: bool,
    auto_width: bool,
    title: Option<String>,
    author: Option<String>,
}

pub fn frontmatter(content: &str) -> (Vec<(String, String)>, &str) {
    let t = content.trim_start_matches('\u{feff}');
    let t2 = t.trim_start();
    if let Some(rest) = t2.strip_prefix("---")
        && let Some(end) = rest.find("\n---")
    {
        let kv = rest[..end]
            .lines()
            .filter_map(|l| {
                let l = l.split(" #").next().unwrap_or(l);
                let (k, v) = l.split_once(':')?;
                Some((
                    k.trim().to_lowercase(),
                    v.trim().trim_matches(['"', '\'']).to_string(),
                ))
            })
            .collect();
        let after = &rest[end + 4..];
        return (
            kv,
            after
                .strip_prefix('\n')
                .or_else(|| after.strip_prefix("\r\n"))
                .unwrap_or(after),
        );
    }
    (Vec::new(), t)
}

pub fn truthy(v: &str) -> bool {
    matches!(v.to_lowercase().as_str(), "true" | "yes" | "on" | "1")
}

fn split_row(line: &str) -> Vec<String> {
    let t = line.trim().trim_start_matches('|').trim_end_matches('|');
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut chars = t.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\\' && chars.peek() == Some(&'|') {
            cur.push('|');
            chars.next();
        } else if c == '|' {
            out.push(cur.trim().to_string());
            cur.clear();
        } else {
            cur.push(c);
        }
    }
    out.push(cur.trim().to_string());
    out
}

fn is_separator(line: &str) -> bool {
    let t = line.trim();
    t.starts_with('|') && t.chars().all(|c| matches!(c, '|' | '-' | ':' | ' '))
}

#[derive(Default, Clone)]
struct CellFmt {
    bold: bool,
    format: Option<String>,
    color: Option<String>,
    bg: Option<String>,
}

/// Strip {bold}{currency}{color:#hex}… prefixes.
fn cell_prefixes(mut s: &str) -> Result<(CellFmt, String)> {
    let mut f = CellFmt::default();
    while let Some(rest) = s.strip_prefix('{') {
        let Some(end) = rest.find('}') else { break };
        let tag = rest[..end].trim().to_lowercase();
        match tag.as_str() {
            "bold" | "b" => f.bold = true,
            "currency" | "pct" | "percent" | "date" | "int" | "integer" => {
                f.format = Some(number_format(&tag))
            }
            t if t.starts_with("color:") => f.color = Some(argb(&t[6..])?),
            t if t.starts_with("bg:") => f.bg = Some(argb(&t[3..])?),
            t if t.starts_with("format:") => f.format = Some(number_format(rest[7..end].trim())),
            _ => break,
        }
        s = &rest[end + 1..];
    }
    Ok((f, s.trim().to_string()))
}

fn apply_fmt(ws: &mut Worksheet, col: u32, row: u32, f: &CellFmt) {
    let st = ws.style_mut((col, row));
    if f.bold {
        st.font_mut().set_bold(true);
    }
    if let Some(c) = &f.color {
        st.font_mut().color_mut().set_argb_str(c);
    }
    if let Some(bg) = &f.bg {
        st.set_background_color(bg);
    }
    if let Some(nf) = &f.format {
        st.number_format_mut().set_format_code(nf);
    }
}

fn freeze(ws: &mut Worksheet, rows: u32, cols: u32) {
    let views = ws.sheet_views_mut().sheet_view_list_mut();
    if views.is_empty() {
        views.push(Default::default());
    }
    let view = &mut views[0];
    if rows == 0 && cols == 0 {
        return;
    }
    let mut pane = Pane::default();
    if cols > 0 {
        pane.set_horizontal_split(cols as f64);
    }
    if rows > 0 {
        pane.set_vertical_split(rows as f64);
    }
    let mut tl = Coordinate::default();
    tl.set_coordinate(format!("{}{}", col_letter(cols + 1), rows + 1));
    pane.set_top_left_cell(tl);
    pane.set_active_pane(match (rows > 0, cols > 0) {
        (true, true) => PaneValues::BottomRight,
        (true, false) => PaneValues::BottomLeft,
        _ => PaneValues::TopRight,
    });
    pane.set_state(PaneStateValues::Frozen);
    view.set_pane(pane);
}

fn build_sheet(ws: &mut Worksheet, lines: &[&str], cfg: &Cfg) -> Result<()> {
    let mut row = 0u32;
    let mut widths: Vec<usize> = Vec::new();
    let mut fixed_widths = false;
    let mut froze = false;
    let mut first_table = true;
    let mut i = 0;
    while i < lines.len() {
        let line = lines[i].trim_end();
        let t = line.trim();
        if let Some(d) = t.strip_prefix(":::") {
            let parts: Vec<&str> = d.split_whitespace().collect();
            match parts.first().map(|s| s.to_lowercase()).as_deref() {
                Some("widths") => {
                    for (ci, w) in parts[1..].iter().enumerate() {
                        if let Ok(w) = w.parse::<f64>() {
                            ws.column_dimension_mut(&col_letter(ci as u32 + 1))
                                .set_width(w.clamp(1.0, 255.0));
                        }
                    }
                    fixed_widths = true;
                }
                Some("freeze") => {
                    let r = parts.get(1).and_then(|x| x.parse().ok()).unwrap_or(1);
                    let c = parts.get(2).and_then(|x| x.parse().ok()).unwrap_or(0);
                    freeze(ws, r, c);
                    froze = true;
                }
                _ => {}
            }
            i += 1;
            continue;
        }
        if t.is_empty() {
            if row > 0 {
                row += 1;
            }
            i += 1;
            continue;
        }
        if let Some(h) = t.strip_prefix('#').filter(|_| !t.starts_with("##")) {
            row += 1;
            let c = ws.cell_mut((1, row));
            c.set_value_string(h.trim());
            let st = ws.style_mut((1, row));
            st.font_mut()
                .set_bold(true)
                .set_size(cfg.size + 3.0)
                .set_name(&cfg.font);
            st.font_mut().color_mut().set_argb_str(&cfg.accent);
            i += 1;
            continue;
        }
        if t.starts_with('|') {
            // Table block.
            let mut rows_in: Vec<Vec<String>> = Vec::new();
            while i < lines.len() && lines[i].trim().starts_with('|') {
                if !is_separator(lines[i]) {
                    rows_in.push(split_row(lines[i]));
                }
                i += 1;
            }
            let header_row = row + 1;
            for (ri, cells) in rows_in.iter().enumerate() {
                row += 1;
                for (ci, raw) in cells.iter().enumerate() {
                    let col = ci as u32 + 1;
                    let (fmt, text) = cell_prefixes(raw)?;
                    if widths.len() <= ci {
                        widths.resize(ci + 1, 0);
                    }
                    widths[ci] = widths[ci].max(text.chars().count().min(60));
                    if ri == 0 {
                        ws.cell_mut((col, row)).set_value_string(&text);
                        let st = ws.style_mut((col, row));
                        st.font_mut()
                            .set_bold(true)
                            .set_name(&cfg.font)
                            .set_size(cfg.size);
                        st.font_mut().color_mut().set_argb_str("FFFFFFFF");
                        st.set_background_color(&cfg.accent);
                        st.alignment_mut()
                            .set_horizontal(HorizontalAlignmentValues::Center);
                    } else {
                        let text = text.replace("{row}", &row.to_string());
                        set_text(ws, col, row, &text);
                        {
                            let st = ws.style_mut((col, row));
                            st.font_mut().set_name(&cfg.font).set_size(cfg.size);
                            if cfg.alternate && ri % 2 == 0 {
                                st.set_background_color("FFF2F2F2");
                            }
                        }
                        apply_fmt(ws, col, row, &fmt);
                    }
                }
            }
            if first_table && cfg.freeze_header && !froze && !rows_in.is_empty() {
                freeze(ws, header_row, 0);
                froze = true;
            }
            first_table = false;
            continue;
        }
        // Plain line: a single cell.
        row += 1;
        let (fmt, text) = cell_prefixes(t)?;
        set_text(ws, 1, row, &text);
        apply_fmt(ws, 1, row, &fmt);
        i += 1;
    }
    if cfg.auto_width && !fixed_widths {
        for (ci, w) in widths.iter().enumerate() {
            ws.column_dimension_mut(&col_letter(ci as u32 + 1))
                .set_width((*w as f64 + 3.0).clamp(8.0, 60.0));
        }
    }
    Ok(())
}

fn excel_create(ctx: &Ctx, a: &Args) -> Result<String> {
    let out = ctx.writable(&a.str("outputPath")?)?;
    let out = if out.extension().is_none() {
        out.with_extension("xlsx")
    } else {
        out
    };
    if !out
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("xlsx"))
    {
        bail!("excel_create writes .xlsx files");
    }
    let content = a.str("content")?;
    let (fm, body) = frontmatter(&content);
    let get = |k: &str| {
        fm.iter()
            .find(|(kk, _)| kk.eq_ignore_ascii_case(k))
            .map(|(_, v)| v.clone())
    };
    let cfg = Cfg {
        font: get("font").unwrap_or_else(|| "Calibri".into()),
        size: get("fontsize").and_then(|v| v.parse().ok()).unwrap_or(11.0),
        accent: get("accentcolor")
            .map(|c| argb(&c))
            .transpose()?
            .unwrap_or_else(|| "FF2E74B5".into()),
        alternate: get("alternaterows").is_some_and(|v| truthy(&v)),
        freeze_header: get("freezeheader").is_none_or(|v| truthy(&v)),
        auto_width: get("autowidth").is_none_or(|v| truthy(&v)),
        title: get("title"),
        author: get("author"),
    };
    // Split into sheets.
    let mut sheets: Vec<(String, Vec<&str>)> = Vec::new();
    for line in body.lines() {
        let t = line.trim();
        if let Some(name) = t
            .strip_prefix("## Sheet:")
            .or_else(|| t.strip_prefix("##Sheet:"))
            .or_else(|| t.strip_prefix("## sheet:"))
        {
            sheets.push((
                name.trim()
                    .chars()
                    .filter(|c| !"[]:*?/\\".contains(*c))
                    .take(31)
                    .collect(),
                Vec::new(),
            ));
        } else {
            if sheets.is_empty() {
                sheets.push(("Sheet1".into(), Vec::new()));
            }
            sheets.last_mut().unwrap().1.push(line);
        }
    }
    let mut wb = umya_spreadsheet::new_file_empty_worksheet();
    let mut names = Vec::new();
    for (name, lines) in &sheets {
        let name = if name.is_empty() {
            format!("Sheet{}", names.len() + 1)
        } else {
            name.clone()
        };
        let ws = wb
            .new_sheet(name.clone())
            .map_err(|e| anyhow!("sheet '{name}': {e}"))?;
        build_sheet(ws, lines, &cfg)?;
        names.push(name);
    }
    if let Some(t) = &cfg.title {
        wb.properties_mut().set_title(t);
    }
    if let Some(au) = &cfg.author {
        wb.properties_mut().set_creator(au);
    }
    umya_spreadsheet::writer::xlsx::write(&wb, &out)
        .map_err(|e| anyhow!("could not save {}: {e}", out.display()))?;
    let len = std::fs::metadata(&out).map(|m| m.len()).unwrap_or(0);
    Ok(format!(
        "Workbook created.\nPath: {}\nSize: {}\nSheets: {}",
        out.display(),
        size(len),
        names.join(", ")
    ))
}

// ── edit ────────────────────────────────────────────────────────────────────

fn sheet_name(wb: &umya_spreadsheet::Workbook, op: &Value) -> Result<String> {
    let names: Vec<String> = wb
        .sheet_collection()
        .iter()
        .map(|s| s.name().to_string())
        .collect();
    match op.get("sheet").and_then(|v| v.as_str()) {
        Some(n) => names
            .iter()
            .find(|x| x.eq_ignore_ascii_case(n))
            .cloned()
            .ok_or_else(|| anyhow!("sheet '{n}' not found (sheets: {})", names.join(", "))),
        None => names
            .first()
            .cloned()
            .ok_or_else(|| anyhow!("workbook has no sheets")),
    }
}

fn last_row(ws: &Worksheet) -> u32 {
    ws.highest_row()
}

fn fill_values(ws: &mut Worksheet, row: u32, values: &Value) -> Result<()> {
    let arr = values
        .as_array()
        .ok_or_else(|| anyhow!("'values' must be an array"))?;
    for (ci, v) in arr.iter().enumerate() {
        let col = ci as u32 + 1;
        match v {
            Value::String(s) => set_text(
                ws,
                col,
                row,
                &s.replace("{row}", &row.to_string())
                    .replace("{col}", &col_letter(col)),
            ),
            v => set_value(ws, col, row, v),
        }
    }
    Ok(())
}

fn num(op: &Value, k: &str) -> Option<i64> {
    op.get(k).and_then(|v| {
        v.as_i64()
            .or_else(|| v.as_f64().map(|f| f as i64))
            .or_else(|| v.as_str().and_then(|s| s.trim().parse().ok()))
    })
}

fn apply_op(wb: &mut umya_spreadsheet::Workbook, op: &Value) -> Result<String> {
    let ty = op.get("type").and_then(|v| v.as_str()).unwrap_or("");
    let s = |k: &str| op.get(k).and_then(|v| v.as_str()).map(str::to_string);
    match ty {
        "set_cell" => {
            let name = sheet_name(wb, op)?;
            let cell = s("cell").ok_or_else(|| anyhow!("set_cell needs 'cell'"))?;
            let (c, r) = parse_cell(&cell)?;
            let ws = wb.sheet_by_name_mut(&name)?;
            if let Some(f) = s("formula") {
                ws.cell_mut((c, r)).set_formula(f.trim_start_matches('='));
            } else {
                set_value(ws, c, r, op.get("value").unwrap_or(&Value::Null));
            }
            Ok(format!("set {name}!{cell}"))
        }
        "append_row" => {
            let name = sheet_name(wb, op)?;
            let ws = wb.sheet_by_name_mut(&name)?;
            let row = last_row(ws) + 1;
            fill_values(ws, row, op.get("values").unwrap_or(&Value::Null))?;
            Ok(format!("appended row {row} to {name}"))
        }
        "insert_row" => {
            let name = sheet_name(wb, op)?;
            let after = num(op, "after_row")
                .or_else(|| num(op, "afterRow"))
                .unwrap_or(0)
                .max(0) as u32;
            wb.insert_new_row(&name, after + 1, 1);
            let ws = wb.sheet_by_name_mut(&name)?;
            if op.get("values").is_some() {
                fill_values(ws, after + 1, &op["values"])?;
            }
            Ok(format!("inserted row {} in {name}", after + 1))
        }
        "delete_row" => {
            let name = sheet_name(wb, op)?;
            let row = num(op, "row")
                .filter(|r| *r >= 1)
                .ok_or_else(|| anyhow!("delete_row needs 'row' (1-based)"))?
                as u32;
            wb.remove_row(&name, row, 1);
            Ok(format!("deleted row {row} from {name}"))
        }
        "fill_formula" => {
            let name = sheet_name(wb, op)?;
            let ((c1, r1), (c2, r2)) =
                parse_range(&s("range").ok_or_else(|| anyhow!("fill_formula needs 'range'"))?)?;
            let tmpl = s("formula").ok_or_else(|| anyhow!("fill_formula needs 'formula'"))?;
            let ws = wb.sheet_by_name_mut(&name)?;
            for r in r1..=r2 {
                for c in c1..=c2 {
                    let f = tmpl
                        .trim_start_matches('=')
                        .replace("{row}", &r.to_string())
                        .replace("{col}", &col_letter(c));
                    ws.cell_mut((c, r)).set_formula(f);
                }
            }
            Ok(format!(
                "filled {} cells in {name}",
                (r2 - r1 + 1) * (c2 - c1 + 1)
            ))
        }
        "set_style" => {
            let name = sheet_name(wb, op)?;
            let ((c1, r1), (c2, r2)) = parse_range(
                &s("range")
                    .or_else(|| s("cell"))
                    .ok_or_else(|| anyhow!("set_style needs 'range'"))?,
            )?;
            let fmt = CellFmt {
                bold: op.get("bold").and_then(|v| v.as_bool()).unwrap_or(false),
                format: s("format")
                    .or_else(|| s("numberFormat"))
                    .map(|f| number_format(&f)),
                color: s("fontColor").map(|c| argb(&c)).transpose()?,
                bg: s("bgColor")
                    .or_else(|| s("background"))
                    .map(|c| argb(&c))
                    .transpose()?,
            };
            let italic = op.get("italic").and_then(|v| v.as_bool());
            let ws = wb.sheet_by_name_mut(&name)?;
            for r in r1..=r2 {
                for c in c1..=c2 {
                    apply_fmt(ws, c, r, &fmt);
                    if let Some(it) = italic {
                        ws.style_mut((c, r)).font_mut().set_italic(it);
                    }
                }
            }
            Ok(format!(
                "styled {} cells in {name}",
                (r2 - r1 + 1) * (c2 - c1 + 1)
            ))
        }
        "set_column_width" => {
            let name = sheet_name(wb, op)?;
            let col = s("column").unwrap_or_else(|| "A".into());
            col_index(&col)?;
            let w = op
                .get("width")
                .and_then(|v| v.as_f64())
                .unwrap_or(10.0)
                .clamp(1.0, 255.0);
            wb.sheet_by_name_mut(&name)?
                .column_dimension_mut(&col.to_uppercase())
                .set_width(w);
            Ok(format!("column {col} width {w}"))
        }
        "freeze_panes" => {
            let name = sheet_name(wb, op)?;
            let rows = num(op, "rows").unwrap_or(1).max(0) as u32;
            let cols = num(op, "cols").unwrap_or(0).max(0) as u32;
            freeze(wb.sheet_by_name_mut(&name)?, rows, cols);
            Ok(format!("froze {rows} row(s), {cols} col(s) in {name}"))
        }
        "add_sheet" => {
            let n = s("name").unwrap_or_else(|| format!("Sheet{}", wb.sheet_count() + 1));
            if wb.sheet_by_name(&n).is_err() {
                wb.new_sheet(n.clone()).map_err(|e| anyhow!("{e}"))?;
            }
            Ok(format!("added sheet {n}"))
        }
        "rename_sheet" => {
            let from = s("from").ok_or_else(|| anyhow!("rename_sheet needs 'from'"))?;
            let to = s("to").ok_or_else(|| anyhow!("rename_sheet needs 'to'"))?;
            let idx = wb
                .sheet_collection()
                .iter()
                .position(|w| w.name().eq_ignore_ascii_case(&from))
                .ok_or_else(|| anyhow!("sheet '{from}' not found"))?;
            wb.set_sheet_name(idx, to.clone())
                .map_err(|e| anyhow!("{e}"))?;
            Ok(format!("renamed {from} → {to}"))
        }
        "delete_sheet" => {
            let n = s("name").ok_or_else(|| anyhow!("delete_sheet needs 'name'"))?;
            let idx = wb
                .sheet_collection()
                .iter()
                .position(|w| w.name().eq_ignore_ascii_case(&n))
                .ok_or_else(|| anyhow!("sheet '{n}' not found"))?;
            if wb.sheet_count() == 1 {
                bail!("cannot delete the only sheet");
            }
            wb.remove_sheet(idx).map_err(|e| anyhow!("{e}"))?;
            Ok(format!("deleted sheet {n}"))
        }
        "" => bail!("operation is missing 'type'"),
        t => bail!("unknown operation '{t}'"),
    }
}

pub fn parse_ops(raw: &str) -> Result<Vec<Value>> {
    let v: Value = serde_json::from_str(raw.trim()).context("operations must be a JSON array")?;
    match v {
        Value::Array(a) => Ok(a),
        o @ Value::Object(_) => Ok(vec![o]),
        _ => bail!("operations must be a JSON array"),
    }
}

/// Source must be readable; the output (default: the source) must be writable.
pub fn edit_paths(ctx: &Ctx, a: &Args) -> Result<(std::path::PathBuf, std::path::PathBuf)> {
    let src = ctx.readable(&a.str("source")?)?;
    let out = match a.opt_str("outputPath") {
        Some(o) => ctx.writable(&o)?,
        None => ctx
            .writable(&src.to_string_lossy())
            .map_err(|e| anyhow!("{e}. Give an outputPath to save an edited copy there"))?,
    };
    Ok((src, out))
}

fn excel_edit(ctx: &Ctx, a: &Args) -> Result<String> {
    let (src, out) = edit_paths(ctx, a)?;
    let ops = parse_ops(&a.str("operations")?)?;
    let mut wb = umya_spreadsheet::reader::xlsx::read(&src).map_err(|e| {
        anyhow!(
            "cannot open {} (only .xlsx can be edited): {e}",
            src.display()
        )
    })?;
    let mut done = Vec::new();
    let mut warnings = Vec::new();
    for (i, op) in ops.iter().enumerate() {
        match apply_op(&mut wb, op) {
            Ok(m) => done.push(m),
            Err(e) => warnings.push(format!("op {}: {e}", i + 1)),
        }
    }
    if done.is_empty() {
        bail!("no operation succeeded:\n{}", warnings.join("\n"));
    }
    umya_spreadsheet::writer::xlsx::write(&wb, &out)
        .map_err(|e| anyhow!("could not save {}: {e}", out.display()))?;
    let mut s = format!(
        "Workbook saved: {}\nApplied {} of {} operation(s):\n{}",
        out.display(),
        done.len(),
        ops.len(),
        done.iter()
            .map(|d| format!("  ✓ {d}"))
            .collect::<Vec<_>>()
            .join("\n")
    );
    if !warnings.is_empty() {
        s += &format!(
            "\nProblems:\n{}",
            warnings
                .iter()
                .map(|w| format!("  ✗ {w}"))
                .collect::<Vec<_>>()
                .join("\n")
        );
    }
    Ok(s)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn helpers() {
        assert_eq!(col_letter(28), "AB");
        assert_eq!(col_index("AB").unwrap(), 28);
        assert_eq!(parse_cell("$C$7").unwrap(), (3, 7));
        assert_eq!(parse_range("B5:A1").unwrap(), ((1, 1), (2, 5)));
        assert_eq!(plain_number("1,500.25"), Some(1500.25));
        assert_eq!(plain_number("00123"), None);
        assert_eq!(serial_to_date(45672.0), "2025-01-15");
    }

    #[test]
    fn create_read_edit() {
        let ctx = Ctx::test();
        let name = format!("t-{}.xlsx", uuid::Uuid::new_v4().simple());
        let content = "---\ntitle: Budget\nalternateRows: true\n---\n## Sheet: Costs\n# Q1 Budget\n| Item | Cost | Qty | Total |\n|---|---|---|---|\n| Rent | {currency}1500 | 1 | =B3*C3 |\n| Pens | 2.5 | 10 | =B{row}*C{row} |\n::: freeze 3 0\n## Sheet: Notes\nhello";
        let r = excel_create(
            &ctx,
            &Args::of(json!({"outputPath": name, "content": content})),
        )
        .unwrap();
        assert!(r.contains("Costs, Notes"), "{r}");
        let path = ctx.writable(&name).unwrap();
        let t = excel_to_text(&ctx, &Args::of(json!({"source": path.to_string_lossy()}))).unwrap();
        assert!(
            t.contains("Rent")
                && t.contains("[=B3*C3]")
                && t.contains("[=B4*C4]")
                && t.contains("hello"),
            "{t}"
        );
        let ops = json!([
            {"type":"append_row","sheet":"costs","values":["Desk", 200, 1, "=B{row}*C{row}"]},
            {"type":"set_cell","sheet":"Costs","cell":"A10","value":"Total"},
            {"type":"set_cell","sheet":"Costs","cell":"D10","formula":"=SUM(D3:D5)"},
            {"type":"set_style","sheet":"Costs","range":"A10:D10","bold":true,"bgColor":"yellow"},
            {"type":"rename_sheet","from":"Notes","to":"Readme"},
            {"type":"bogus"}
        ]);
        let e = excel_edit(
            &ctx,
            &Args::of(json!({"source": path.to_string_lossy(), "operations": ops.to_string()})),
        )
        .unwrap();
        assert!(
            e.contains("Applied 5 of 6") && e.contains("unknown operation"),
            "{e}"
        );
        let t = excel_to_text(&ctx, &Args::of(json!({"source": path.to_string_lossy()}))).unwrap();
        assert!(
            t.contains("Desk")
                && t.contains("[=B5*C5]")
                && t.contains("[=SUM(D3:D5)]")
                && t.contains("Readme"),
            "{t}"
        );
        std::fs::remove_file(path).ok();
    }
}

#[cfg(test)]
mod samples {
    use super::*;
    use serde_json::json;

    #[test]
    #[ignore]
    fn office_samples_xlsx() {
        let ctx = Ctx::test();
        let content = "---\ntitle: Budget\nalternateRows: true\naccentColor: teal\n---\n## Sheet: Costs\n# Q1 Budget\n| Item | Cost | Qty | Total |\n|---|---|---|---|\n| Rent | {currency}1500 | 1 | =B3*C3 |\n| Pens | {currency}2.5 | 10 | =B{row}*C{row} |\n| {bold}Total | | | =SUM(D3:D4) |\n::: widths 20 12 8 12\n## Sheet: Notes\n{color:red}hello\n{pct}0.25\n{date}2025-01-15";
        println!(
            "{}",
            excel_create(
                &ctx,
                &Args::of(json!({"outputPath": "rustai-sample.xlsx", "content": content}))
            )
            .unwrap()
        );
        let p = ctx.writable("rustai-sample.xlsx").unwrap();
        let ops = json!([{"type":"insert_row","sheet":"Costs","after_row":3,"values":["Desk",200,1,"=B{row}*C{row}"]},{"type":"set_style","sheet":"Costs","range":"A6:D6","bold":true,"bgColor":"#FFF3E0"},{"type":"freeze_panes","sheet":"Costs","rows":2,"cols":1},{"type":"add_sheet","name":"Extra"}]);
        println!("{}", excel_edit(&ctx, &Args::of(json!({"source": p.to_string_lossy(), "outputPath": "rustai-sample-edited.xlsx", "operations": ops.to_string()}))).unwrap());
    }
}
