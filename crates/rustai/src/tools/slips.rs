//! Rules about tax slips that `extract_documents` applies in code, because a small model reading a
//! scan gets them wrong: dividend gross-ups that tie a slip's boxes together, which tax year an
//! RRSP contribution is deductible for, and whose deduction it is.

use std::sync::OnceLock;

use regex::Regex;

/// Gross-up and federal dividend tax credit rate (of the taxable amount), Canada, 2019 on.
const ELIGIBLE: (f64, f64) = (1.38, 0.150198);
const OTHER: (f64, f64) = (1.15, 0.090301);

#[derive(Debug, Clone, Copy, PartialEq)]
enum Part {
    Actual,
    Taxable,
    Credit,
}

/// The box number a label starts with or names ("Box 14 …", "14 Employment income", "box 16A").
pub fn box_number(label: &str) -> Option<u32> {
    static RE: OnceLock<Regex> = OnceLock::new();
    let re = RE.get_or_init(|| {
        Regex::new(r"(?i)^\s*(?:box|case|fed|federal)?\s*#?\s*(\d{1,3})[a-z]?\b")
            .expect("valid regex")
    });
    re.captures(label)?.get(1)?.as_str().parse().ok()
}

fn is_kind(kind: &str, slip: &str) -> bool {
    let k = kind.to_ascii_uppercase();
    k == slip || k.starts_with(&format!("{slip} ")) || k.starts_with(&format!("{slip}("))
}

/// Which dividend amount a label is: (eligible?, part). By its words first, then by the box
/// numbers of a T5 (24/25/26, 10/11/12) or T3 (49/50/51, 23/32/39).
fn dividend_part(kind: &str, label: &str) -> Option<(bool, Part)> {
    let l = label.to_lowercase();
    if l.contains("dividend") && !l.contains("capital gain") && !l.contains("foreign") {
        let eligible = !(l.contains("other than")
            || l.contains("non-eligible")
            || l.contains("non eligible")
            || l.contains("autres que"));
        let part = if l.contains("credit") || l.contains("crédit") {
            Part::Credit
        } else if l.contains("taxable") || l.contains("imposable") {
            Part::Taxable
        } else if l.contains("actual") || l.contains("réel") {
            Part::Actual
        } else {
            return None;
        };
        return Some((eligible, part));
    }
    let n = box_number(label)?;
    let t5 = [
        (24, true, Part::Actual),
        (25, true, Part::Taxable),
        (26, true, Part::Credit),
    ];
    let t5b = [
        (10, false, Part::Actual),
        (11, false, Part::Taxable),
        (12, false, Part::Credit),
    ];
    let t3 = [
        (49, true, Part::Actual),
        (50, true, Part::Taxable),
        (51, true, Part::Credit),
    ];
    let t3b = [
        (23, false, Part::Actual),
        (32, false, Part::Taxable),
        (39, false, Part::Credit),
    ];
    let table: Vec<_> = if is_kind(kind, "T5") {
        t5.into_iter().chain(t5b).collect()
    } else if is_kind(kind, "T3") {
        t3.into_iter().chain(t3b).collect()
    } else {
        return None;
    };
    table
        .into_iter()
        .find(|(b, ..)| *b == n)
        .map(|(_, e, p)| (e, p))
}

fn money(x: f64) -> String {
    format!("{x:.2}")
}

/// Dividend boxes on a T5 or T3 that don't agree with each other: the taxable amount is the
/// actual amount grossed up, and the credit a fixed share of the taxable amount. Each problem
/// says which figures would be consistent, so the document can be checked against them.
pub fn dividend_problems(kind: &str, amounts: &[(String, f64)]) -> Vec<String> {
    let mut out = Vec::new();
    for eligible in [true, false] {
        let find = |part: Part| {
            amounts
                .iter()
                .find(|(l, _)| dividend_part(kind, l) == Some((eligible, part)))
                .map(|(l, a)| (l.as_str(), *a))
        };
        let (gross, rate) = if eligible { ELIGIBLE } else { OTHER };
        let what = if eligible {
            "eligible dividends"
        } else {
            "other than eligible dividends"
        };
        let (actual, taxable, credit) =
            (find(Part::Actual), find(Part::Taxable), find(Part::Credit));
        if let (Some((la, a)), Some((lt, t))) = (actual, taxable) {
            let want = a * gross;
            if (want - t).abs() > 0.02_f64.max(t.abs() * 0.001) {
                out.push(format!(
                    "{what}: \"{lt}\" = {} but \"{la}\" {} × {gross} = {}; one of them is misread. \
                     If {} is the actual amount, the taxable amount is {} and the federal credit \
                     {}; if {} is really the taxable amount, the actual amount is {} and the credit \
                     {}; if {} is the taxable amount, the actual amount is {}. Check which the \
                     document shows",
                    money(t),
                    money(a),
                    money(want),
                    money(a),
                    money(want),
                    money(want * rate),
                    money(a),
                    money(a / gross),
                    money(a * rate),
                    money(t),
                    money(t / gross)
                ));
                continue;
            }
        }
        if let (Some((lt, t)), Some((lc, c))) = (taxable, credit) {
            let want = t * rate;
            if (want - c).abs() > 0.05_f64.max(c.abs() * 0.002) {
                out.push(format!(
                    "{what}: \"{lc}\" = {} but the credit on \"{lt}\" {} is {}; one of them is \
                     misread",
                    money(c),
                    money(t),
                    money(want)
                ));
            }
        }
    }
    out
}

/// The standard label of a T5 or T3 dividend box.
fn dividend_label(kind: &str, eligible: bool, part: Part) -> Option<String> {
    let (b, what) = match (is_kind(kind, "T3"), eligible, part) {
        (false, true, Part::Actual) => (24, "Actual amount of eligible dividends"),
        (false, true, Part::Taxable) => (25, "Taxable amount of eligible dividends"),
        (false, true, Part::Credit) => (26, "Dividend tax credit for eligible dividends"),
        (false, false, Part::Actual) => (10, "Actual amount of dividends other than eligible"),
        (false, false, Part::Taxable) => (11, "Taxable amount of dividends other than eligible"),
        (false, false, Part::Credit) => {
            (12, "Dividend tax credit for dividends other than eligible")
        }
        (true, true, Part::Actual) => (49, "Actual amount of eligible dividends"),
        (true, true, Part::Taxable) => (50, "Taxable amount of eligible dividends"),
        (true, true, Part::Credit) => (51, "Dividend tax credit for eligible dividends"),
        (true, false, Part::Actual) => (23, "Actual amount of dividends other than eligible"),
        (true, false, Part::Taxable) => (32, "Taxable amount of dividends other than eligible"),
        (true, false, Part::Credit) => {
            (39, "Dividend tax credit for dividends other than eligible")
        }
    };
    (is_kind(kind, "T5") || is_kind(kind, "T3")).then(|| format!("Box {b} {what}"))
}

/// On a T5 or T3, find amounts that are a dividend and its gross-up (and credit) by their values
/// alone, and give them their boxes' labels: OCR of a scan often pairs an amount with the wrong
/// box, but 5,000.00 / 6,900.00 / 1,036.37 can only be actual / taxable / credit of eligible
/// dividends. Returns a note when a label changed.
pub fn relabel_dividends(kind: &str, amounts: &mut [(String, f64)]) -> Option<String> {
    dividend_label(kind, true, Part::Actual)?;
    let close = |a: f64, b: f64, tol: f64| (a - b).abs() <= tol.max(b.abs() * 0.0005);
    let mut changed = Vec::new();
    for eligible in [true, false] {
        let (gross, rate) = if eligible { ELIGIBLE } else { OTHER };
        let n = amounts.len();
        let mut found = None;
        'outer: for i in 0..n {
            for j in 0..n {
                let (a, t) = (amounts[i].1, amounts[j].1);
                if i == j || a <= 0.0 || !close(a * gross, t, 0.02) {
                    continue;
                }
                let k = (0..n).find(|&k| k != i && k != j && close(t * rate, amounts[k].1, 0.03));
                found = Some((i, j, k));
                break 'outer;
            }
        }
        let Some((i, j, k)) = found else { continue };
        for (idx, part) in [
            (Some(i), Part::Actual),
            (Some(j), Part::Taxable),
            (k, Part::Credit),
        ] {
            let Some(idx) = idx else { continue };
            if dividend_part(kind, &amounts[idx].0) == Some((eligible, part)) {
                continue;
            }
            let label = dividend_label(kind, eligible, part)?;
            changed.push(format!("{} → {label}", amounts[idx].0));
            amounts[idx].0 = label;
        }
    }
    (!changed.is_empty()).then(|| {
        format!(
            "box labels corrected from the dividend gross-up: {}",
            changed.join("; ")
        )
    })
}

/// The currency in box 27 of a T5 ("27 USD"), if the text shows one.
pub fn t5_currency(kind: &str, text: &str) -> Option<String> {
    if !is_kind(kind, "T5") {
        return None;
    }
    static RE: OnceLock<Regex> = OnceLock::new();
    let re =
        RE.get_or_init(|| Regex::new(r"\b27\b[\s|:\]\[]{0,16}([A-Z]{3})\b").expect("valid regex"));
    let c = re.captures(text)?.get(1)?.as_str();
    [
        "USD", "CAD", "EUR", "GBP", "JPY", "CHF", "AUD", "HKD", "INR",
    ]
    .contains(&c)
    .then(|| c.to_string())
}

pub fn is_rrsp(kind: &str) -> bool {
    let k = kind.to_lowercase();
    k.contains("rrsp")
        || k.contains("rsp")
        || k.contains("retirement savings")
        || k.contains("reer")
}

/// 2-digit years are 20xx.
fn full_year(s: &str) -> Option<i64> {
    let y: i64 = s.parse().ok()?;
    Some(if y < 100 { 2000 + y } else { y })
}

/// The tax year an RRSP contribution is deductible for, from wording such as "first 60 days of
/// 2026" (→ 2025), "remainder of 2025", "Jan-Feb 26" (→ 2025) or "Mar-Dec 25". A contribution in
/// the first 60 days of a year is deductible for the year before; one later in the year, for that
/// year. Several different answers in `text` give none.
pub fn rrsp_year(text: &str) -> Option<i64> {
    static RES: OnceLock<Vec<(Regex, i64)>> = OnceLock::new();
    let res = RES.get_or_init(|| {
        [
            (
                r"first\s+60\s+days\s+(?:of\s+)?(?:the\s+year\s+)?(\d{4})",
                -1,
            ),
            (r"60\s+premiers\s+jours\s+(?:de\s+)?(\d{4})", -1),
            (r"(?:remainder|rest)\s+of\s+(?:the\s+year\s+)?(\d{4})", 0),
            (
                r"\bjan(?:uary)?\.?\s*(?:-|–|to)\s*feb(?:ruary)?\.?,?\s*'?(\d{4}|\d{2})\b",
                -1,
            ),
            (
                r"\bmar(?:ch)?\.?\s*(?:-|–|to)\s*dec(?:ember)?\.?,?\s*'?(\d{4}|\d{2})\b",
                0,
            ),
        ]
        .into_iter()
        .map(|(p, d)| (Regex::new(&format!("(?i){p}")).expect("valid regex"), d))
        .collect()
    });
    let mut found: Option<i64> = None;
    for (re, delta) in res {
        for c in re.captures_iter(text) {
            let Some(y) = c.get(1).and_then(|m| full_year(m.as_str())) else {
                continue;
            };
            let year = y + delta;
            match found {
                Some(f) if f != year => return None,
                _ => found = Some(year),
            }
        }
    }
    found
}

/// [`rrsp_year`] for wording without a year ("first 60 days", "rest of the year"), given the
/// calendar year the receipt is for.
pub fn rrsp_year_with(text: &str, paid_year: Option<i64>) -> Option<i64> {
    rrsp_year(text).or_else(|| {
        let t = text.to_lowercase();
        let y = paid_year?;
        if t.contains("first 60") || t.contains("60 premiers") {
            Some(y - 1)
        } else if t.contains("remainder") || t.contains("rest of") {
            Some(y)
        } else {
            None
        }
    })
}

/// On a laid-out RRSP receipt with two columns, "first 60 days" and "remainder of the year",
/// the year `amount` is deductible for: by which heading is nearest the column the amount is
/// printed in, on one of the few lines below the headings. `paid_year` is the year printed on
/// the receipt (the year the money was paid).
pub fn rrsp_column_year(text: &str, amount: f64, paid_year: Option<i64>) -> Option<i64> {
    let year = paid_year?;
    let lines: Vec<String> = text.lines().map(str::to_lowercase).collect();
    let col = |line: &str, needle: &str| line.find(needle).map(|b| line[..b].chars().count());
    let shown = [format!("{amount:.2}"), money_commas(amount)];
    for (i, l) in lines.iter().enumerate() {
        let (Some(first), Some(rest)) = (col(l, "first 60"), col(l, "remainder")) else {
            continue;
        };
        for below in lines.iter().skip(i + 1).take(6) {
            let Some(at) = shown.iter().find_map(|s| col(below, s)) else {
                continue;
            };
            let near_first = at.abs_diff(first) < at.abs_diff(rest);
            return Some(if near_first { year - 1 } else { year });
        }
    }
    None
}

fn money_commas(x: f64) -> String {
    let s = format!("{x:.2}");
    let (int, dec) = s.split_once('.').unwrap_or((&s, "00"));
    let mut out = String::new();
    for (i, c) in int.chars().enumerate() {
        if i > 0 && (int.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    format!("{out}.{dec}")
}

/// A name reduced to its sorted words, so "SMITH, Jane" and "Jane Smith" match.
pub fn name_key(name: &str) -> String {
    let mut w: Vec<String> = name
        .split(|c: char| !c.is_alphabetic())
        .filter(|w| w.chars().count() >= 2)
        .map(str::to_lowercase)
        .filter(|w| !matches!(w.as_str(), "mr" | "mrs" | "ms" | "dr" | "miss"))
        .collect();
    w.sort();
    w.dedup();
    w.join(" ")
}

/// "Same as contributor", "", or a name.
pub fn is_same_as(name: &str) -> bool {
    let n = name.to_lowercase();
    n.trim().is_empty() || n.contains("same as") || n.contains("même que")
}

/// The last 3 digits of an id (SIN, SSN), if the document's text shows the digits given.
pub fn verified_id(id: &str, text: &str) -> String {
    let d: String = id.chars().filter(char::is_ascii_digit).collect();
    if d.len() < 3 {
        return String::new();
    }
    let digits: String = text.chars().filter(char::is_ascii_digit).collect();
    if digits.contains(&d) {
        d[d.len() - 3..].to_string()
    } else {
        String::new()
    }
}

/// A receipt number with its leading zeros gone, if the document's text shows it.
pub fn verified_receipt(no: &str, text: &str) -> String {
    let n: String = no.chars().filter(char::is_ascii_alphanumeric).collect();
    let flat: String = text.chars().filter(char::is_ascii_alphanumeric).collect();
    if n.len() < 2 || !flat.to_lowercase().contains(&n.to_lowercase()) {
        return String::new();
    }
    let t = n.trim_start_matches('0');
    if t.is_empty() { n } else { t.to_uppercase() }
}

/// Document types that only one country issues, and its currency.
const KINDS: &[(&str, &[&str])] = &[
    (
        "CAD",
        &[
            "T4", "T5", "T3", "T2200", "T2202", "T1", "RRSP", "RL-", "TFSA", "FHSA",
        ],
    ),
    (
        "USD",
        &["W-2", "W2", "1099", "1098", "5498", "1040", "K-1", "W-4"],
    ),
    ("GBP", &["P60", "P45", "P11D", "SA302", "SA100"]),
    ("INR", &["FORM 16", "FORM 26AS", "FORM 12BB"]),
    ("AUD", &["PAYG"]),
];

/// The currency of a country given by name or code ("Canada", "UK", "de", "Ontario" is not one).
pub fn currency_of_country(country: &str) -> Option<&'static str> {
    let c = country.trim().to_lowercase();
    let table: &[(&[&str], &str)] = &[
        (&["canada", "ca", "can"], "CAD"),
        (
            &[
                "united states",
                "usa",
                "us",
                "america",
                "united states of america",
            ],
            "USD",
        ),
        (
            &[
                "united kingdom",
                "uk",
                "gb",
                "great britain",
                "england",
                "scotland",
                "wales",
            ],
            "GBP",
        ),
        (&["australia", "au", "aus"], "AUD"),
        (&["new zealand", "nz"], "NZD"),
        (&["india", "in", "ind"], "INR"),
        (&["japan", "jp"], "JPY"),
        (&["switzerland", "ch"], "CHF"),
        (&["singapore", "sg"], "SGD"),
        (&["united arab emirates", "uae", "ae"], "AED"),
        (&["pakistan", "pk"], "PKR"),
        (&["south africa", "za"], "ZAR"),
        (&["mexico", "mx"], "MXN"),
        (&["brazil", "br"], "BRL"),
        (&["sweden", "se"], "SEK"),
        (&["norway", "no"], "NOK"),
        (&["denmark", "dk"], "DKK"),
        (&["poland", "pl"], "PLN"),
        (
            &[
                "germany",
                "de",
                "france",
                "fr",
                "ireland",
                "ie",
                "netherlands",
                "nl",
                "spain",
                "es",
                "italy",
                "it",
                "portugal",
                "pt",
                "austria",
                "at",
                "belgium",
                "be",
                "finland",
                "fi",
                "greece",
                "gr",
                "luxembourg",
                "lu",
            ],
            "EUR",
        ),
    ];
    table
        .iter()
        .find(|(names, _)| names.contains(&c.as_str()))
        .map(|(_, cur)| *cur)
}

/// The home currency of a set of documents: the country's, when it is known; else the one whose
/// country-specific document types are most common; else the currency printed most often; else
/// none (and nothing is flagged as foreign).
pub fn home_currency<'a>(
    country: Option<&str>,
    docs: impl Iterator<Item = (&'a str, &'a str)>, // (kind, printed currency)
) -> Option<&'static str> {
    if let Some(c) = country.and_then(currency_of_country) {
        return Some(c);
    }
    let mut by_kind: Vec<(&'static str, usize)> = Vec::new();
    let mut printed: Vec<(String, usize)> = Vec::new();
    let bump = |v: &mut Vec<(String, usize)>, k: &str| match v.iter_mut().find(|(x, _)| x == k) {
        Some(e) => e.1 += 1,
        None => v.push((k.to_string(), 1)),
    };
    for (kind, cur) in docs {
        let k = kind.to_ascii_uppercase();
        if let Some((c, _)) = KINDS
            .iter()
            .find(|(_, ps)| ps.iter().any(|p| k.starts_with(p)))
        {
            match by_kind.iter_mut().find(|(x, _)| x == c) {
                Some(e) => e.1 += 1,
                None => by_kind.push((c, 1)),
            }
        }
        if !cur.is_empty() {
            bump(&mut printed, cur);
        }
    }
    if let Some((c, _)) = by_kind.iter().max_by_key(|(_, n)| *n) {
        return Some(c);
    }
    let (top, _) = printed.iter().max_by_key(|(_, n)| *n)?;
    KINDS
        .iter()
        .map(|(c, _)| *c)
        .chain([
            "EUR", "NZD", "JPY", "CHF", "SGD", "AED", "PKR", "ZAR", "MXN", "BRL", "SEK", "NOK",
            "DKK", "PLN",
        ])
        .find(|c| c == top)
}

/// A receipt for a contribution to a retirement or pension plan, of any country: RRSP, IRA
/// (Form 5498), 401(k), pension, superannuation, SIPP.
pub fn is_retirement(kind: &str) -> bool {
    let k = kind.to_lowercase();
    is_rrsp(kind)
        || k.contains("ira")
        || k.contains("5498")
        || k.contains("401")
        || k.contains("pension contribution")
        || k.contains("superannuation")
        || k.contains("sipp")
        || k.contains("retirement")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn amounts(v: &[(&str, f64)]) -> Vec<(String, f64)> {
        v.iter().map(|(l, a)| (l.to_string(), *a)).collect()
    }

    #[test]
    fn dividend_boxes_must_agree() {
        // A misread T3: the actual amount copied into the taxable box, the wrong credit.
        let bad = amounts(&[
            ("Box 24 Actual amount of eligible dividends", 50.00),
            ("Box 25 Taxable amount of eligible dividends", 50.00),
            ("Box 26 Dividend tax credit for eligible dividends", 20.60),
        ]);
        let p = dividend_problems("T3", &bad);
        assert_eq!(p.len(), 1, "{p:?}");
        assert!(p[0].contains("69.00") && p[0].contains("10.36"), "{p:?}");
        // The summary read with the taxable amount as the actual one: the second reading fits.
        let summary = amounts(&[
            ("FED 49 Actual eligible dividends", 69.00),
            ("FED 50 Taxable", 17.96),
        ]);
        let p = dividend_problems("T3", &summary);
        assert!(
            p[0].contains("the actual amount is 50.00 and the credit 10.36"),
            "{p:?}"
        );
        // The real slip, by T3 box numbers only.
        let good = amounts(&[("Box 49", 50.00), ("Box 50", 69.00), ("Box 51", 10.36)]);
        assert!(dividend_problems("T3", &good).is_empty());
        // A wrong credit alone.
        let credit = amounts(&[("50 Taxable eligible", 69.00), ("51", 16.25)]);
        assert_eq!(dividend_problems("T3", &credit).len(), 1);
        // Other than eligible, on a T5.
        let t5 = amounts(&[("10", 100.0), ("11", 115.0), ("12", 10.38)]);
        assert!(dividend_problems("T5", &t5).is_empty());
        let t5 = amounts(&[("10", 100.0), ("11", 138.0)]);
        assert_eq!(dividend_problems("T5", &t5).len(), 1);
        // Box numbers mean nothing on other documents.
        assert!(dividend_problems("T4", &amounts(&[("24", 65700.0), ("25", 1.0)])).is_empty());
    }

    #[test]
    fn dividends_found_by_value() {
        // A T5 as OCR paired it: the right figures under the wrong boxes.
        let mut a = amounts(&[
            ("Box 13 Interest from Canadian sources", 5000.00),
            (
                "Box 10 Actual amount of dividends other than eligible",
                6900.00,
            ),
            ("Box 11 Taxable amount", 1036.37),
        ]);
        let note = relabel_dividends("T5", &mut a).unwrap();
        assert_eq!(a[0].0, "Box 24 Actual amount of eligible dividends");
        assert_eq!(a[1].0, "Box 25 Taxable amount of eligible dividends");
        assert_eq!(a[2].0, "Box 26 Dividend tax credit for eligible dividends");
        assert!(note.contains("gross-up"));
        // Right already: nothing to say.
        assert_eq!(relabel_dividends("T5", &mut a), None);
        // T3 boxes, and a T3 missing its credit.
        let mut t3 = amounts(&[("Box 24", 50.00), ("Box 25", 69.00)]);
        relabel_dividends("T3", &mut t3);
        assert_eq!(t3[0].0, "Box 49 Actual amount of eligible dividends");
        assert_eq!(t3[1].0, "Box 50 Taxable amount of eligible dividends");
        // Other documents are left alone; unrelated amounts too.
        let mut t4 = amounts(&[("14", 100.0), ("22", 138.0)]);
        assert_eq!(relabel_dividends("T4", &mut t4), None);
        let mut interest = amounts(&[("13 Interest", 88.40)]);
        assert_eq!(relabel_dividends("T5", &mut interest), None);
        assert_eq!(t5_currency("T5", "27 USD 28"), Some("USD".into()));
        // OCR lays a scanned form out by position: wide gaps.
        assert_eq!(
            t5_currency("T5", "                27          USD        28"),
            Some("USD".into())
        );
        assert_eq!(t5_currency("T5", "Box 27 | CAD"), Some("CAD".into()));
        assert_eq!(t5_currency("T5", "27 ABC"), None);
        assert_eq!(t5_currency("T4", "27 USD"), None);
    }

    #[test]
    fn rrsp_deduction_year() {
        assert_eq!(
            rrsp_year("CONTRIBUTIONS DURING THE FIRST 60 DAYS OF 2026"),
            Some(2025)
        );
        assert_eq!(
            rrsp_year("CONTRIBUTIONS DURING THE REMAINDER OF 2025"),
            Some(2025)
        );
        assert_eq!(rrsp_year("Period Covered JAN-FEB 26"), Some(2025));
        assert_eq!(rrsp_year("Period Covered MAR-DEC 25"), Some(2025));
        assert_eq!(rrsp_year("Jan - Feb 2025"), Some(2024));
        // Both halves of two different years: can't tell from the text.
        assert_eq!(rrsp_year("first 60 days of 2026 … remainder of 2026"), None);
        assert_eq!(
            rrsp_year("DURING THE REMAINDER OF THE YEAR 2025"),
            Some(2025)
        );
        assert_eq!(rrsp_year("REMAINDER OF THE YEAR 2,200.00 2025/25"), None);
        assert_eq!(
            rrsp_year_with("During the First 60 Days $50.00", Some(2026)),
            Some(2025)
        );
        assert_eq!(
            rrsp_year_with("remainder of the year", Some(2025)),
            Some(2025)
        );
        assert_eq!(rrsp_year_with("no period", Some(2025)), None);
        assert!(is_rrsp("RRSP receipt") && is_rrsp("RSP contribution receipt"));
        assert!(!is_rrsp("T4"));
    }

    #[test]
    fn rrsp_column_from_layout() {
        let head = "  During the First 60 Days During the Remainder of the Year  Receipt No.\n\n";
        let rest = format!("{head}                                   $500.00   900 555 017\n");
        let first = format!("{head}     $50.00                           900 555 017\n");
        assert_eq!(rrsp_column_year(&rest, 500.0, Some(2025)), Some(2025));
        assert_eq!(rrsp_column_year(&first, 50.0, Some(2026)), Some(2025));
        assert_eq!(rrsp_column_year(&first, 75.0, Some(2026)), None);
        assert_eq!(
            rrsp_column_year("no headings $50.00", 50.0, Some(2026)),
            None
        );
        assert_eq!(money_commas(12345.67), "12,345.67");
    }

    #[test]
    fn names_ids_and_receipts() {
        assert_eq!(name_key("SMITH, Jane"), name_key("Jane Smith"));
        assert_eq!(name_key("MR JOHN SMITH"), name_key("Smith John"));
        assert_ne!(name_key("JANE JO SMITH"), name_key("John Smith"));
        assert!(is_same_as("SAME AS CONTRIBUTOR") && is_same_as(""));
        assert_eq!(verified_id("900-555-017", "SIN 900 555 017"), "017");
        assert_eq!(verified_id("***-**6-102", "no. ***-**6-102"), "102");
        assert_eq!(verified_id("123456789", "SIN 900 555 017"), "");
        assert_eq!(verified_receipt("0009902", "RECEIPT 0009902"), "9902");
        assert_eq!(
            verified_receipt("9634180", "Receipt no. 9634180"),
            "9634180"
        );
        assert_eq!(verified_receipt("555", "nothing"), "");
        assert_eq!(box_number("Box 16A Second CPP"), Some(16));
        assert_eq!(box_number("14 Employment income"), Some(14));
        assert_eq!(box_number("Employment income"), None);
        assert_eq!(box_number("FED 50 Taxable"), Some(50));
        let docs = |v: &'static [(&'static str, &'static str)]| v.iter().copied();
        assert_eq!(
            home_currency(
                None,
                docs(&[("T4", ""), ("T5", "USD"), ("RRSP receipt", "")])
            ),
            Some("CAD")
        );
        assert_eq!(
            home_currency(None, docs(&[("W-2", ""), ("1099-DIV", "")])),
            Some("USD")
        );
        assert_eq!(
            home_currency(None, docs(&[("P60", ""), ("statement", "USD")])),
            Some("GBP")
        );
        // Unknown document types: the currency printed most often.
        assert_eq!(
            home_currency(
                None,
                docs(&[
                    ("Lohnsteuerbescheinigung", "EUR"),
                    ("statement", "EUR"),
                    ("statement", "USD")
                ])
            ),
            Some("EUR")
        );
        // Nothing to go by: no home currency, nothing is called foreign.
        assert_eq!(home_currency(None, docs(&[("invoice", "")])), None);
        // The country the user named wins.
        assert_eq!(
            home_currency(Some("Germany"), docs(&[("statement", "USD")])),
            Some("EUR")
        );
        assert_eq!(currency_of_country("UK"), Some("GBP"));
        assert_eq!(currency_of_country("Atlantis"), None);
        assert!(is_retirement("IRA contribution (Form 5498)") && is_retirement("RRSP receipt"));
        assert!(is_retirement("superannuation statement") && !is_retirement("T4"));
    }
}
