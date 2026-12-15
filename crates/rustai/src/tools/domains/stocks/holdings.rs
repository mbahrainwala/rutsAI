//! Holdings as people actually write them down (JSON, a pasted list, or a brokerage CSV/XLSX
//! export), and the rule-based pitfall checks run over a priced portfolio. No network here.

use anyhow::{Result, anyhow, bail};
use serde_json::Value;

/// The kind of account a holding sits in: decides how gains, losses and dividends are taxed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Account {
    Tfsa,
    Rrsp,
    Resp,
    Fhsa,
    /// US tax-advantaged: 401(k), IRA, Roth IRA, HSA.
    UsSheltered,
    Taxable,
}

impl Account {
    pub fn parse(s: &str) -> Option<Self> {
        let k: String = s
            .to_ascii_lowercase()
            .chars()
            .filter(|c| c.is_ascii_alphanumeric())
            .collect();
        Some(match k.as_str() {
            "tfsa" | "celi" => Account::Tfsa,
            "rrsp" | "rrif" | "lira" | "lif" | "spousalrrsp" | "reer" | "rsp" | "grsp" => {
                Account::Rrsp
            }
            "resp" => Account::Resp,
            "fhsa" => Account::Fhsa,
            "401k" | "403b" | "ira" | "rothira" | "roth" | "hsa" | "sepira" => Account::UsSheltered,
            "taxable" | "nonregistered" | "nonreg" | "unregistered" | "cash" | "margin"
            | "brokerage" | "individual" | "joint" | "open" => Account::Taxable,
            _ => return None,
        })
    }

    pub fn label(self) -> &'static str {
        match self {
            Account::Tfsa => "TFSA",
            Account::Rrsp => "RRSP",
            Account::Resp => "RESP",
            Account::Fhsa => "FHSA",
            Account::UsSheltered => "IRA/401k",
            Account::Taxable => "taxable",
        }
    }

    pub fn sheltered(self) -> bool {
        self != Account::Taxable
    }

    pub fn canadian(self) -> bool {
        matches!(
            self,
            Account::Tfsa | Account::Rrsp | Account::Resp | Account::Fhsa
        )
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Holding {
    pub symbol: String,
    pub shares: f64,
    /// Average cost per share, in the currency the symbol trades in.
    pub avg_cost: Option<f64>,
    pub account: Option<Account>,
}

/// Holdings from JSON (`[{symbol, shares, avgCost, account}]`), a CSV/TSV/markdown table with a
/// header row, or free text such as `AAPL 10 @ 150 TFSA` / `200 shares of TD.TO at $78.50`.
pub fn parse(text: &str) -> Result<Vec<Holding>> {
    let text = text.trim();
    let hs = if text.starts_with('[') || text.starts_with('{') {
        from_json(text)?
    } else if let Some(t) = from_table(text) {
        t
    } else {
        from_text(text)
    };
    if hs.is_empty() {
        bail!(
            "no holdings found: give one per line as `SYMBOL shares [@ avg cost] [account]`, \
             a CSV with symbol and shares columns, or JSON [{{\"symbol\",\"shares\",\"avgCost\",\"account\"}}]"
        );
    }
    if hs.len() > 40 {
        bail!("give at most 40 holdings ({} found)", hs.len());
    }
    Ok(hs)
}

fn from_json(text: &str) -> Result<Vec<Holding>> {
    let v: Value = serde_json::from_str(text).map_err(|e| anyhow!("holdings JSON: {e}"))?;
    let arr = match &v {
        Value::Array(a) => a.clone(),
        Value::Object(o) => match o.get("holdings") {
            Some(Value::Array(a)) => a.clone(),
            _ => vec![v.clone()],
        },
        _ => bail!("holdings must be a JSON array"),
    };
    let num = |h: &Value, keys: &[&str]| {
        keys.iter()
            .find_map(|k| h[*k].as_f64().or_else(|| h[*k].as_str().and_then(number)))
    };
    let mut out = Vec::new();
    for h in &arr {
        let symbol = ["symbol", "ticker"]
            .iter()
            .find_map(|k| h[*k].as_str())
            .ok_or_else(|| anyhow!("each holding needs a symbol"))?
            .trim()
            .to_ascii_uppercase();
        let shares = num(h, &["shares", "quantity", "qty", "units"])
            .ok_or_else(|| anyhow!("{symbol}: shares is required"))?;
        let mut avg_cost = num(h, &["avgCost", "avg_cost", "averageCost", "cost", "price"]);
        if avg_cost.is_none()
            && let Some(total) = num(h, &["bookValue", "book_value", "costBasis", "cost_basis"])
            && shares > 0.0
        {
            avg_cost = Some(total / shares);
        }
        let account = ["account", "accountType", "account_type"]
            .iter()
            .find_map(|k| h[*k].as_str())
            .and_then(account_in);
        out.push(Holding {
            symbol,
            shares,
            avg_cost,
            account,
        });
    }
    Ok(out)
}

/// A table with a header row naming at least a symbol and a shares column.
fn from_table(text: &str) -> Option<Vec<Holding>> {
    let rows: Vec<Vec<String>> = text
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.chars().all(|c| "|-:+ ".contains(c)))
        .map(split_cells)
        .collect();
    let (hi, header) = rows.iter().enumerate().take(10).find(|(_, r)| {
        r.iter().any(|c| col(c) == Some(Col::Symbol))
            && r.iter().any(|c| col(c) == Some(Col::Shares))
    })?;
    let cols: Vec<Option<Col>> = header.iter().map(|c| col(c)).collect();
    let at = |r: &[String], want: Col| {
        cols.iter()
            .position(|c| *c == Some(want))
            .and_then(|i| r.get(i))
            .map(|s| s.trim().to_string())
    };
    let mut out = Vec::new();
    for r in &rows[hi + 1..] {
        let Some(symbol) = at(r, Col::Symbol).filter(|s| is_ticker(s, true)) else {
            continue;
        };
        let Some(shares) = at(r, Col::Shares).and_then(|s| number(&s)) else {
            continue;
        };
        let avg_cost = at(r, Col::AvgCost).and_then(|s| number(&s)).or_else(|| {
            at(r, Col::TotalCost)
                .and_then(|s| number(&s))
                .filter(|_| shares > 0.0)
                .map(|t| t / shares)
        });
        out.push(Holding {
            symbol: symbol.to_ascii_uppercase(),
            shares,
            avg_cost,
            account: at(r, Col::Account).as_deref().and_then(account_in),
        });
    }
    Some(out)
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Col {
    Symbol,
    Shares,
    AvgCost,
    TotalCost,
    Account,
}

fn col(cell: &str) -> Option<Col> {
    let k: String = cell
        .to_ascii_lowercase()
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .collect();
    Some(match k.as_str() {
        "symbol" | "ticker" | "securitysymbol" | "stocksymbol" | "code" => Col::Symbol,
        "shares" | "quantity" | "qty" | "units" | "sharesowned" | "position" => Col::Shares,
        "avgcost"
        | "averagecost"
        | "costpershare"
        | "avgprice"
        | "averageprice"
        | "pricepaid"
        | "acbpershare"
        | "averagecostpershare"
        | "unitcost"
        | "costpershareusd" => Col::AvgCost,
        "bookvalue" | "bookcost" | "totalcost" | "acb" | "costbasis" | "adjustedcostbase" => {
            Col::TotalCost
        }
        "account" | "accounttype" | "accountname" | "plan" | "plantype" => Col::Account,
        _ => return None,
    })
}

fn split_cells(line: &str) -> Vec<String> {
    let line = line.trim().trim_matches('|');
    let sep = ['\t', '|', ';', ',']
        .into_iter()
        .find(|c| line.contains(*c));
    let Some(sep) = sep else {
        return line.split_whitespace().map(str::to_string).collect();
    };
    // Exports quote cells that contain the separator ("2,950.00"); "" is a literal quote.
    let (mut cells, mut cur, mut quoted) = (Vec::new(), String::new(), false);
    let mut it = line.chars().peekable();
    while let Some(c) = it.next() {
        match c {
            '"' if quoted && it.peek() == Some(&'"') => {
                cur.push('"');
                it.next();
            }
            '"' => quoted = !quoted,
            c if c == sep && !quoted => cells.push(std::mem::take(&mut cur).trim().to_string()),
            c => cur.push(c),
        }
    }
    cells.push(cur.trim().to_string());
    cells
}

/// Free text: one holding per line or per `;`, or several per line separated by commas.
fn from_text(text: &str) -> Vec<Holding> {
    let mut out = Vec::new();
    for line in text.split(['\n', ';']) {
        let pieces: Vec<&str> = if line.split(',').filter(|p| has_ticker(p)).count() > 1 {
            line.split(',').collect()
        } else {
            vec![line]
        };
        out.extend(pieces.into_iter().filter_map(holding_in));
    }
    out
}

fn has_ticker(s: &str) -> bool {
    words(s).iter().any(|w| is_ticker(w, false))
}

fn words(s: &str) -> Vec<String> {
    // Thousands separators out first, so "1,000 shares" stays one number.
    let chars: Vec<char> = s.chars().collect();
    let mut clean = String::with_capacity(s.len());
    for (i, c) in chars.iter().enumerate() {
        let digit = |j: Option<&char>| j.is_some_and(|c| c.is_ascii_digit());
        if *c == ',' && i > 0 && digit(chars.get(i - 1)) && digit(chars.get(i + 1)) {
            continue;
        }
        clean.push(*c);
    }
    clean
        .split(|c: char| c.is_whitespace() || ",:()[]{}|=".contains(c))
        .flat_map(|w| {
            // "@150" → "@", "150"
            match w.strip_prefix('@') {
                Some(rest) if !rest.is_empty() => vec!["@".to_string(), rest.to_string()],
                _ => vec![w.to_string()],
            }
        })
        .filter(|w| !w.is_empty())
        .collect()
}

const NOT_TICKERS: &[&str] = &[
    "I", "A", "AT", "OF", "IN", "MY", "ON", "AND", "THE", "FOR", "WITH", "AVG", "COST", "USD",
    "CAD", "EUR", "GBP", "SHARES", "SHARE", "UNITS", "TFSA", "RRSP", "RESP", "FHSA", "RRIF",
    "LIRA", "IRA", "ROTH", "HSA", "ETF", "PER", "EACH", "TOTAL", "BOOK", "VALUE", "ACB", "NON",
    "REG", "OWN", "HAVE", "HOLD", "BOUGHT", "PAID",
];

/// A stock symbol: AAPL, BRK-B, TD.TO, VFV.TO, SHOP.NE, 7203.T, ^GSPC is not a holding.
/// Outside tables it must be written in capitals, so ordinary words aren't taken for symbols.
fn is_ticker(w: &str, any_case: bool) -> bool {
    let w = w.trim_matches(|c: char| c == '"' || c == '\'' || c == '$');
    if w.is_empty() || w.len() > 12 {
        return false;
    }
    let (base, suffix) = match w.split_once(['.', '-']) {
        Some((b, s)) => (b, Some(s)),
        None => (w, None),
    };
    let base_ok = !base.is_empty()
        && base.len() <= 6
        && base.chars().all(|c| c.is_ascii_alphanumeric())
        && base.chars().any(|c| c.is_ascii_alphabetic())
        || (base.len() >= 4 && base.chars().all(|c| c.is_ascii_digit()) && suffix.is_some());
    let suffix_ok = suffix
        .is_none_or(|s| (1..=3).contains(&s.len()) && s.chars().all(|c| c.is_ascii_alphabetic()));
    let case_ok = any_case || w.chars().all(|c| !c.is_ascii_lowercase());
    base_ok && suffix_ok && case_ok && !NOT_TICKERS.contains(&w.to_ascii_uppercase().as_str())
}

fn holding_in(piece: &str) -> Option<Holding> {
    let ws = words(piece);
    let symbol = ws.iter().find(|w| is_ticker(w, false))?;
    let symbol = symbol
        .trim_matches(|c: char| c == '"' || c == '\'' || c == '$')
        .to_ascii_uppercase();
    let (mut shares, mut avg_cost) = (None, None);
    let cost_word = |w: &str| {
        matches!(
            w.to_ascii_lowercase().trim_end_matches('.'),
            "@" | "at" | "avg" | "average" | "cost" | "price" | "paid" | "acb" | "costing"
        )
    };
    let shares_word = |w: &str| {
        matches!(
            w.to_ascii_lowercase().as_str(),
            "shares" | "share" | "sh" | "units" | "unit" | "x"
        )
    };
    for (i, w) in ws.iter().enumerate() {
        let Some(n) = number(w) else { continue };
        if *w == symbol {
            continue;
        }
        let after_cost = i > 0 && ws[..i].iter().rev().take(2).any(|p| cost_word(p));
        let before_shares = ws.get(i + 1).is_some_and(|n| shares_word(n));
        if before_shares && shares.is_none() {
            shares = Some(n);
        } else if after_cost && avg_cost.is_none() {
            avg_cost = Some(n);
        } else if shares.is_none() {
            shares = Some(n);
        } else if avg_cost.is_none() {
            avg_cost = Some(n);
        }
    }
    Some(Holding {
        symbol,
        shares: shares?,
        avg_cost,
        account: account_in(piece),
    })
}

/// The account named anywhere in `s` ("in my TFSA", "Non-registered", "Roth IRA").
fn account_in(s: &str) -> Option<Account> {
    let lower = s.to_ascii_lowercase();
    for two in [
        "non registered",
        "non-registered",
        "roth ira",
        "spousal rrsp",
        "sep ira",
    ] {
        if lower.contains(two) {
            return Account::parse(two);
        }
    }
    lower
        .split(|c: char| !c.is_ascii_alphanumeric())
        .find_map(Account::parse)
}

/// "$1,234.50", "78.5", "(12.00)" → number. Percentages and empty cells → None.
fn number(s: &str) -> Option<f64> {
    let t: String = s
        .trim()
        .trim_start_matches(['$', '€', '£'])
        .trim_end_matches(['$', ' '])
        .chars()
        .filter(|c| *c != ',' && *c != '_')
        .collect();
    let t = t
        .trim_start_matches("US")
        .trim_start_matches("CA")
        .trim_start_matches('$');
    if t.ends_with('%') {
        return None;
    }
    let (neg, t) = match t.strip_prefix('(').and_then(|t| t.strip_suffix(')')) {
        Some(inner) => (true, inner),
        None => (false, t),
    };
    let v: f64 = t.parse().ok().filter(|v: &f64| v.is_finite())?;
    Some(if neg { -v } else { v })
}

/// A fund's category from its name, for listings Yahoo gives no category (Canadian ETFs):
/// "Vanguard S&P 500 Index ETF" → "S&P 500", "iShares Core Equity ETF Portfolio" → global.
pub fn fund_category(name: &str) -> Option<&'static str> {
    let n = name.to_ascii_lowercase();
    let has = |ws: &[&str]| ws.iter().any(|w| n.contains(w));
    Some(
        if has(&["bond", "fixed income", "aggregate", "treasury", "gic"]) {
            "Bonds"
        } else if has(&[
            "balanced",
            "conservative",
            "asset allocation",
            "growth etf portfolio",
            "income etf portfolio",
        ]) {
            "Balanced / allocation"
        } else if has(&["s&p 500", "s&p500", "sp 500"]) {
            "S&P 500"
        } else if has(&["nasdaq"]) {
            "Nasdaq-100"
        } else if has(&["s&p/tsx", "tsx", "canadian", "canada"]) {
            "Canadian equity"
        } else if has(&["emerging"]) {
            "Emerging markets"
        } else if has(&[
            "international",
            "eafe",
            "developed",
            "ex-us",
            "ex us",
            "ex north america",
        ]) {
            "International equity"
        } else if has(&["total market", "total stock", "u.s. total", "us total"]) {
            "US total market"
        } else if has(&[
            "all-equity",
            "all equity",
            "equity etf portfolio",
            "all-world",
            "all world",
            "global",
            "world",
        ]) {
            "Global equity"
        } else {
            return None;
        },
    )
}

/// One priced holding, everything the pitfall rules look at.
#[derive(Debug, Clone, Default)]
pub struct Priced {
    pub symbol: String,
    /// Trading currency (minor units already folded: GBp → GBP).
    pub currency: String,
    /// Market value in the base currency.
    pub value: f64,
    /// Unrealized gain in the base currency, when the cost is known.
    pub gain: Option<f64>,
    pub gain_pct: Option<f64>,
    pub account: Option<Account>,
    pub etf: bool,
    pub dividend_yield: Option<f64>,
    pub pe: Option<f64>,
    pub beta: Option<f64>,
    pub expense_ratio: Option<f64>,
    pub category: Option<String>,
}

/// Rule-based pitfalls for a priced portfolio, worst first. `base` is the reporting currency.
pub fn pitfalls(hs: &[Priced], base: &str) -> Vec<String> {
    let total: f64 = hs.iter().map(|h| h.value).sum();
    if total <= 0.0 {
        return Vec::new();
    }
    let w = |h: &Priced| h.value / total * 100.0;
    let m = |x: f64| super::money(x);
    let mut out = Vec::new();

    // Concentration.
    let mut by_weight: Vec<&Priced> = hs.iter().collect();
    by_weight.sort_by(|a, b| b.value.total_cmp(&a.value));
    for h in &by_weight {
        if !h.etf && w(h) > 25.0 {
            out.push(format!(
                "{} is {:.1}% of the portfolio: a single position above 25% can sink the whole plan",
                h.symbol,
                w(h)
            ));
        } else if !h.etf && w(h) > 10.0 {
            out.push(format!(
                "{} is a single company at {:.1}%: most planners cap one stock near 5–10%",
                h.symbol,
                w(h)
            ));
        }
    }
    let top3: f64 = by_weight.iter().take(3).map(|h| w(h)).sum();
    if hs.len() > 3 && top3 > 60.0 {
        out.push(format!(
            "the top 3 holdings are {top3:.1}% of the portfolio"
        ));
    }
    let stocks = hs.iter().filter(|h| !h.etf).count();
    if hs.len() < 5 && stocks == hs.len() {
        out.push(format!(
            "only {} individual stocks and no funds: one bad year for one company hurts a lot",
            hs.len()
        ));
    }

    // Currency and home bias.
    let mut by_cur: Vec<(String, f64)> = Vec::new();
    for h in hs {
        match by_cur.iter_mut().find(|(c, _)| *c == h.currency) {
            Some(e) => e.1 += h.value,
            None => by_cur.push((h.currency.clone(), h.value)),
        }
    }
    let share = |c: &str| {
        by_cur
            .iter()
            .find(|(k, _)| k == c)
            .map(|(_, v)| v / total * 100.0)
            .unwrap_or(0.0)
    };
    // Canadian exposure: Canadian-listed companies, and funds whose category says Canada.
    // A Canadian-listed fund of US or global stocks (VFV, XEQT) isn't home bias.
    let canada: f64 = hs
        .iter()
        .filter(|h| {
            h.currency == "CAD"
                && (!h.etf
                    || h.category
                        .as_deref()
                        .is_some_and(|c| c.to_ascii_lowercase().contains("canad")))
        })
        .map(|h| h.value)
        .sum::<f64>()
        / total
        * 100.0;
    if base == "CAD" && canada > 60.0 {
        out.push(format!(
            "about {canada:.0}% is in Canadian companies: Canada is about 3% of world markets and is \
             heavy in banks and energy (home bias)"
        ));
    }
    for (c, _) in &by_cur {
        if c != base && share(c) > 50.0 {
            out.push(format!(
                "{:.0}% is held in {c}: the {base} value moves with the exchange rate as well as the stocks",
                share(c)
            ));
        }
    }

    // Accounts and tax.
    for h in hs {
        let Some(acct) = h.account else { continue };
        let dividends = h.value * h.dividend_yield.unwrap_or(0.0);
        if h.currency == "USD"
            && dividends > 0.0
            && matches!(acct, Account::Tfsa | Account::Resp | Account::Fhsa)
        {
            out.push(format!(
                "{} pays US dividends inside a {}: 15% US withholding tax (about {} a year here) \
                 is lost for good; an RRSP is exempt by treaty, and a taxable account gets a \
                 foreign tax credit",
                h.symbol,
                acct.label(),
                m(dividends * 0.15)
            ));
        }
        if let (Some(g), Some(p)) = (h.gain, h.gain_pct) {
            if acct.sheltered() && g < 0.0 && p < -20.0 {
                out.push(format!(
                    "{} is down {:.0}% inside a {}: a loss there can't be claimed against gains",
                    h.symbol,
                    -p,
                    acct.label()
                ));
            }
            if acct == Account::Taxable && g < -500.0 {
                let rule = if base == "CAD" {
                    "the superficial loss rule: don't rebuy it, or have a spouse or your TFSA/RRSP \
                     buy it, within 30 days"
                } else {
                    "the wash-sale rule: don't rebuy it within 30 days, including in an IRA"
                };
                out.push(format!(
                    "{} has an unrealized loss of {} in a taxable account: selling could offset \
                     capital gains (tax-loss harvesting), but mind {rule}",
                    h.symbol,
                    m(-g)
                ));
            }
            if acct == Account::Taxable && p > 50.0 && w(h) > 10.0 {
                out.push(format!(
                    "{} is up {:.0}% ({}) in a taxable account: trimming it triggers capital gains \
                     tax, so rebalance with new money or inside sheltered accounts first",
                    h.symbol,
                    p,
                    m(h.gain.unwrap_or(0.0))
                ));
            }
        }
    }
    if hs.iter().all(|h| h.account.is_none()) {
        out.push(
            "no account types given: which holdings sit in a TFSA/RRSP/IRA or a taxable account \
             changes the tax on dividends, gains and losses"
                .to_string(),
        );
    }

    // Funds.
    for h in hs.iter().filter(|h| h.etf) {
        if let Some(er) = h.expense_ratio.filter(|e| *e > 0.005) {
            out.push(format!(
                "{} charges {:.2}% a year (about {} on this position): broad index ETFs cost 0.03–0.25%",
                h.symbol,
                er * 100.0,
                m(h.value * er)
            ));
        }
    }
    let mut cats: Vec<(&str, Vec<&str>)> = Vec::new();
    for h in hs.iter().filter(|h| h.etf) {
        let Some(c) = h.category.as_deref().filter(|c| !c.is_empty()) else {
            continue;
        };
        match cats.iter_mut().find(|(k, _)| *k == c) {
            Some(e) => e.1.push(&h.symbol),
            None => cats.push((c, vec![&h.symbol])),
        }
    }
    for (c, syms) in cats.iter().filter(|(_, s)| s.len() > 1) {
        out.push(format!(
            "{} are {} {c} funds: they likely hold the same companies, so they add fees, not diversification",
            syms.join(", "),
            if syms.len() == 2 { "both" } else { "all" }
        ));
    }
    let bonds = hs.iter().any(|h| {
        h.category.as_deref().is_some_and(|c| {
            let c = c.to_ascii_lowercase();
            c.contains("bond") || c.contains("fixed income") || c.contains("allocation")
        })
    });
    if !bonds && hs.iter().any(|h| h.category.is_some()) {
        out.push(
            "no bond or balanced funds: fine for a long horizon, but nothing cushions a market drop \
             near a goal date"
                .to_string(),
        );
    }

    // Valuation and volatility.
    for h in hs.iter().filter(|h| !h.etf && w(h) > 5.0) {
        if let Some(pe) = h.pe.filter(|p| *p > 40.0) {
            out.push(format!(
                "{} trades at {pe:.0}× earnings: priced for strong growth, so it falls hard on disappointments",
                h.symbol
            ));
        }
        if let Some(b) = h.beta.filter(|b| *b > 1.5) {
            out.push(format!(
                "{} has a beta of {b:.1}: it tends to swing {b:.1}× as much as the market",
                h.symbol
            ));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn h(s: &str, n: f64, c: Option<f64>, a: Option<Account>) -> Holding {
        Holding {
            symbol: s.into(),
            shares: n,
            avg_cost: c,
            account: a,
        }
    }

    #[test]
    fn parses_free_text() {
        let t = "AAPL 10 @ 150 TFSA\n200 shares of TD.TO at $78.50 in my RRSP\n\
                 VFV.TO: 1,000 units, avg cost 95.20 (non-registered); BRK-B 5";
        assert_eq!(
            parse(t).unwrap(),
            vec![
                h("AAPL", 10.0, Some(150.0), Some(Account::Tfsa)),
                h("TD.TO", 200.0, Some(78.5), Some(Account::Rrsp)),
                h("VFV.TO", 1000.0, Some(95.2), Some(Account::Taxable)),
                h("BRK-B", 5.0, None, None),
            ]
        );
        assert_eq!(
            parse("MSFT 5, NVDA 20 @ 110, SHOP.TO 30").unwrap(),
            vec![
                h("MSFT", 5.0, None, None),
                h("NVDA", 20.0, Some(110.0), None),
                h("SHOP.TO", 30.0, None, None),
            ]
        );
        assert!(parse("I own some apple stock").is_err());
    }

    #[test]
    fn parses_tables_and_json() {
        let csv = "Account Type,Symbol,Description,Quantity,Book Value\n\
                   TFSA,XEQT.TO,iShares Core Equity,100,\"2,950.00\"\n\
                   RRSP,AAPL,Apple Inc,10,1500\n";
        assert_eq!(
            parse(csv).unwrap(),
            vec![
                h("XEQT.TO", 100.0, Some(29.5), Some(Account::Tfsa)),
                h("AAPL", 10.0, Some(150.0), Some(Account::Rrsp)),
            ]
        );
        let md = "| Ticker | Shares | Avg Cost | Account |\n|---|---|---|---|\n| msft | 5 | 300 | Roth IRA |";
        assert_eq!(
            parse(md).unwrap(),
            vec![h("MSFT", 5.0, Some(300.0), Some(Account::UsSheltered))]
        );
        let js = r#"[{"symbol":"aapl","shares":"10","avgCost":150,"account":"TFSA"}]"#;
        assert_eq!(
            parse(js).unwrap(),
            vec![h("AAPL", 10.0, Some(150.0), Some(Account::Tfsa))]
        );
    }

    fn p(s: &str, cur: &str, value: f64) -> Priced {
        Priced {
            symbol: s.into(),
            currency: cur.into(),
            value,
            ..Default::default()
        }
    }

    #[test]
    fn names_fund_categories() {
        assert_eq!(fund_category("Vanguard S&P 500 Index ETF"), Some("S&P 500"));
        assert_eq!(
            fund_category("iShares Core S&P 500 Index ETF"),
            Some("S&P 500")
        );
        assert_eq!(
            fund_category("iShares Core Equity ETF Portfolio"),
            Some("Global equity")
        );
        assert_eq!(
            fund_category("iShares S&P/TSX 60 Index ETF"),
            Some("Canadian equity")
        );
        assert_eq!(
            fund_category("Vanguard Balanced ETF Portfolio"),
            Some("Balanced / allocation")
        );
        assert_eq!(fund_category("BMO Aggregate Bond Index ETF"), Some("Bonds"));
        assert_eq!(fund_category("Apple Inc."), None);
    }

    #[test]
    fn finds_pitfalls() {
        let mut aapl = p("AAPL", "USD", 3000.0);
        aapl.account = Some(Account::Tfsa);
        aapl.dividend_yield = Some(0.02);
        let mut td = p("TD.TO", "CAD", 1000.0);
        td.account = Some(Account::Taxable);
        td.gain = Some(-800.0);
        td.gain_pct = Some(-30.0);
        let mut vfv = p("VFV.TO", "CAD", 3000.0);
        vfv.etf = true;
        vfv.category = Some("US Equity".into());
        vfv.account = Some(Account::Rrsp);
        let mut xus = p("XUS.TO", "CAD", 3000.0);
        xus.etf = true;
        xus.category = Some("US Equity".into());
        xus.expense_ratio = Some(0.009);
        xus.account = Some(Account::Rrsp);
        let all = pitfalls(&[aapl, td, vfv, xus], "CAD").join("\n");
        for want in [
            "AAPL is 30.0% of the portfolio",
            "15% US withholding tax",
            "superficial loss rule",
            "VFV.TO, XUS.TO are both US Equity funds",
            "XUS.TO charges 0.90% a year",
            "no bond or balanced funds",
        ] {
            assert!(all.contains(want), "missing {want:?} in:\n{all}");
        }
        // CAD-listed US-equity funds aren't home bias; Canadian banks are.
        assert!(!all.contains("home bias"));
        let banks = [
            p("TD.TO", "CAD", 4000.0),
            p("RY.TO", "CAD", 4000.0),
            p("AAPL", "USD", 2000.0),
        ];
        assert!(
            pitfalls(&banks, "CAD")
                .join(" ")
                .contains("about 80% is in Canadian companies")
        );
        // A US dividend payer in an RRSP is fine.
        let mut r = p("JNJ", "USD", 1000.0);
        r.account = Some(Account::Rrsp);
        r.dividend_yield = Some(0.03);
        assert!(!pitfalls(&[r], "CAD").join(" ").contains("withholding"));
    }
}
