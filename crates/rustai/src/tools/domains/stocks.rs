//! Market data from Yahoo Finance: quotes, fundamentals, history with technicals, portfolio
//! analysis and analyst/ETF reviews (StockTool). Informational only — not investment advice.

use std::collections::BTreeMap;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use anyhow::{Result, anyhow, bail};
use serde_json::Value;

use super::util::{clip, heading, money};
use crate::tools::net::enc;
use crate::tools::{Access, Args, Ctx, Tool, Ty, fmt_sig, opt, req};

const DISCLAIMER: &str =
    "\n\nData: Yahoo Finance (may be delayed). Informational only, not investment advice.";

/// Yahoo's cookie + crumb, needed by the quote and quoteSummary APIs.
static SESSION: Mutex<Option<(String, String, Instant)>> = Mutex::new(None);

fn session(ctx: &Ctx, refresh: bool) -> Result<(String, String)> {
    let mut g = SESSION.lock().unwrap();
    if !refresh
        && let Some((c, k, t)) = g.as_ref()
        && t.elapsed() < Duration::from_secs(3600)
    {
        return Ok((c.clone(), k.clone()));
    }
    let f = ctx.http.get("https://fc.yahoo.com/", 1 << 20)?;
    let cookie = f
        .headers
        .iter()
        .filter(|(k, _)| k.eq_ignore_ascii_case("set-cookie"))
        .filter_map(|(_, v)| v.split(';').next())
        .collect::<Vec<_>>()
        .join("; ");
    if cookie.is_empty() {
        bail!("Yahoo Finance did not issue a session cookie");
    }
    let c = ctx.http.get_with(
        "https://query2.finance.yahoo.com/v1/test/getcrumb",
        &[("Cookie", &cookie)],
        4096,
    )?;
    let crumb = c.text().trim().to_string();
    if c.status != 200 || crumb.is_empty() || crumb.contains('<') || crumb.len() > 64 {
        bail!(
            "Yahoo Finance refused a session (HTTP {}); try again later",
            c.status
        );
    }
    *g = Some((cookie.clone(), crumb.clone(), Instant::now()));
    Ok((cookie, crumb))
}

/// GET a crumb-protected Yahoo API, renewing the session once on 401/403.
fn yahoo(ctx: &Ctx, url: &str) -> Result<Value> {
    for attempt in 0..2 {
        let (cookie, crumb) = session(ctx, attempt > 0)?;
        let sep = if url.contains('?') { '&' } else { '?' };
        let f = ctx.http.get_with(
            &format!("{url}{sep}crumb={}", enc(&crumb)),
            &[("Cookie", &cookie), ("Accept", "application/json")],
            8 << 20,
        )?;
        if (f.status == 401 || f.status == 403) && attempt == 0 {
            continue;
        }
        let v: Value = serde_json::from_slice(&f.body)
            .map_err(|_| anyhow!("Yahoo Finance returned HTTP {}", f.status))?;
        return Ok(v);
    }
    bail!("Yahoo Finance rejected the request")
}

fn sym(s: &str) -> Result<String> {
    let t = s.trim().to_uppercase();
    if t.is_empty()
        || t.len() > 15
        || !t
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || ".-^=".contains(c))
    {
        bail!("'{s}' is not a valid ticker symbol");
    }
    Ok(t)
}

fn raw(v: &Value) -> Option<f64> {
    v.get("raw").and_then(|x| x.as_f64()).or_else(|| v.as_f64())
}

fn big(x: f64) -> String {
    let a = x.abs();
    let (d, s) = if a >= 1e12 {
        (1e12, "T")
    } else if a >= 1e9 {
        (1e9, "B")
    } else if a >= 1e6 {
        (1e6, "M")
    } else if a >= 1e3 {
        (1e3, "K")
    } else {
        return fmt_sig(x, 6);
    };
    format!("{:.2}{s}", x / d)
}

fn pct(x: f64) -> String {
    format!("{:+.2}%", x)
}

fn quotes(ctx: &Ctx, syms: &[String]) -> Result<Vec<Value>> {
    let v = yahoo(
        ctx,
        &format!(
            "https://query1.finance.yahoo.com/v7/finance/quote?symbols={}",
            enc(&syms.join(","))
        ),
    )?;
    if let Some(e) = v["quoteResponse"]["error"].as_object() {
        bail!(
            "Yahoo Finance: {}",
            e.get("description")
                .and_then(|d| d.as_str())
                .unwrap_or("error")
        );
    }
    Ok(v["quoteResponse"]["result"]
        .as_array()
        .cloned()
        .unwrap_or_default())
}

fn summary(ctx: &Ctx, s: &str, modules: &str) -> Result<Value> {
    let v = yahoo(
        ctx,
        &format!(
            "https://query2.finance.yahoo.com/v10/finance/quoteSummary/{}?modules={modules}",
            enc(s)
        ),
    )?;
    if let Some(e) = v["quoteSummary"]["error"].as_object() {
        bail!(
            "{s}: {}",
            e.get("description")
                .and_then(|d| d.as_str())
                .unwrap_or("not found")
        );
    }
    v["quoteSummary"]["result"]
        .get(0)
        .cloned()
        .ok_or_else(|| anyhow!("no data for {s}"))
}

/// Daily (or other interval) closes from the public chart API (no crumb needed).
struct Series {
    meta: Value,
    t: Vec<i64>,
    close: Vec<f64>,
    high: Vec<f64>,
    low: Vec<f64>,
    vol: Vec<f64>,
}

fn chart(ctx: &Ctx, s: &str, range: &str, interval: &str) -> Result<Series> {
    let v = ctx.http.get_json(&format!("https://query1.finance.yahoo.com/v8/finance/chart/{}?range={range}&interval={interval}&includePrePost=false&events=div,split", enc(s)))?;
    if let Some(e) = v["chart"]["error"].as_object() {
        bail!(
            "{s}: {}",
            e.get("description")
                .and_then(|d| d.as_str())
                .unwrap_or("not found")
        );
    }
    let r = &v["chart"]["result"][0];
    let q = &r["indicators"]["quote"][0];
    let col = |k: &str| q[k].as_array().cloned().unwrap_or_default();
    let ts = r["timestamp"].as_array().cloned().unwrap_or_default();
    let (c, h, l, vo) = (col("close"), col("high"), col("low"), col("volume"));
    let adj = r["indicators"]["adjclose"][0]["adjclose"]
        .as_array()
        .cloned();
    let mut out = Series {
        meta: r["meta"].clone(),
        t: vec![],
        close: vec![],
        high: vec![],
        low: vec![],
        vol: vec![],
    };
    for (i, t) in ts.iter().enumerate() {
        // Skip bars with missing data (holidays, halts).
        let Some(cl) = c.get(i).and_then(|x| x.as_f64()) else {
            continue;
        };
        out.t.push(t.as_i64().unwrap_or(0));
        out.close.push(
            adj.as_ref()
                .and_then(|a| a.get(i))
                .and_then(|x| x.as_f64())
                .unwrap_or(cl),
        );
        out.high
            .push(h.get(i).and_then(|x| x.as_f64()).unwrap_or(cl));
        out.low
            .push(l.get(i).and_then(|x| x.as_f64()).unwrap_or(cl));
        out.vol
            .push(vo.get(i).and_then(|x| x.as_f64()).unwrap_or(0.0));
    }
    if out.close.is_empty() {
        bail!("no price history for {s}");
    }
    Ok(out)
}

pub fn tools() -> Vec<Tool> {
    vec![
        Tool {
            name: "stock_quote",
            group: "stocks",
            description: "Live stock/ETF/index/crypto quotes (e.g. AAPL, MSFT, SPY, ^GSPC, BTC-USD): price, change, day range, volume, market cap, P/E, 52-week range.",
            keywords: "stock price quote share ticker market cap nasdaq dow s&p crypto bitcoin how much is trading",
            params: vec![req("symbols", Ty::Str, "comma-separated tickers (max 10)")],
            access: Access::Network,
            run: stock_quote,
        },
        Tool {
            name: "stock_analyze",
            group: "stocks",
            description: "Fundamental analysis of a stock: sector, valuation (P/E, forward P/E, PEG, P/B, P/S, EV/EBITDA), margins, growth, ROE, debt, cash flow, dividends, analyst targets, business summary.",
            keywords: "stock fundamentals valuation pe ratio earnings revenue margins analyst target dividend company financials analyze",
            params: vec![req("symbol", Ty::Str, "ticker")],
            access: Access::Network,
            run: stock_analyze,
        },
        Tool {
            name: "stock_history",
            group: "stocks",
            description: "Price history with performance and technicals: return, high/low, volatility, max drawdown, SMA 20/50/200, RSI(14), and a table of closes.",
            keywords: "stock history chart performance price over time return volatility moving average rsi drawdown",
            params: vec![
                req("symbol", Ty::Str, "ticker"),
                opt("period", Ty::Str, "range (default 3mo)").one_of(&[
                    "5d", "1mo", "3mo", "6mo", "ytd", "1y", "2y", "5y", "10y", "max",
                ]),
            ],
            access: Access::Network,
            run: stock_history,
        },
        Tool {
            name: "portfolio_analyze",
            group: "stocks",
            description: "Analyze holdings with live prices: value, unrealized P&L, allocation and concentration warnings. Holdings: [{\"symbol\":\"AAPL\",\"shares\":10,\"avgCost\":150}].",
            keywords: "portfolio holdings profit loss allocation my stocks investments value",
            params: vec![req(
                "holdings",
                Ty::Str,
                "JSON array of {symbol, shares, avgCost}",
            )],
            access: Access::Network,
            run: |c, a| portfolio(c, a, false),
        },
        Tool {
            name: "portfolio_suggest",
            group: "stocks",
            description: "Portfolio review with sector allocation, diversification gaps, valuation of each holding and a risk-profile framework for new money (conservative/moderate/aggressive).",
            keywords: "portfolio suggest diversify rebalance invest where to invest sectors risk",
            params: vec![
                req(
                    "holdings",
                    Ty::Str,
                    "JSON array of {symbol, shares, avgCost}",
                ),
                opt("investmentAmount", Ty::Num, "new money to invest (USD)"),
                opt("riskProfile", Ty::Str, "risk profile (default moderate)").one_of(&[
                    "conservative",
                    "moderate",
                    "aggressive",
                ]),
            ],
            access: Access::Network,
            run: |c, a| portfolio(c, a, true),
        },
        Tool {
            name: "stock_review",
            group: "stocks",
            description: "Analyst view of a stock (recommendation trend, recent upgrades/downgrades, sentiment) or, for an ETF, its expense ratio, allocation and top holdings.",
            keywords: "analyst rating upgrade downgrade buy sell hold recommendation etf holdings expense ratio",
            params: vec![req("symbol", Ty::Str, "ticker, e.g. NVDA or SPY")],
            access: Access::Network,
            run: stock_review,
        },
    ]
}

fn stock_quote(ctx: &Ctx, a: &Args) -> Result<String> {
    let syms: Vec<String> = a
        .str("symbols")?
        .split([',', ' '])
        .filter(|s| !s.trim().is_empty())
        .map(sym)
        .collect::<Result<_>>()?;
    if syms.is_empty() || syms.len() > 10 {
        bail!("give 1–10 symbols");
    }
    let qs = quotes(ctx, &syms)?;
    let mut s = heading("Stock Quotes");
    for want in &syms {
        let Some(q) = qs.iter().find(|q| q["symbol"].as_str() == Some(want)) else {
            s += &format!("{want}: not found\n\n");
            continue;
        };
        let f = |k: &str| q[k].as_f64();
        let cur = q["currency"].as_str().unwrap_or("");
        s += &format!(
            "{} — {}\n  Price: {} {cur}  {} ({})  [{}]\n",
            want,
            q["longName"]
                .as_str()
                .or(q["shortName"].as_str())
                .unwrap_or(""),
            f("regularMarketPrice")
                .map(|x| fmt_sig(x, 8))
                .unwrap_or("?".into()),
            f("regularMarketChange")
                .map(|x| format!("{x:+.2}"))
                .unwrap_or_default(),
            f("regularMarketChangePercent").map(pct).unwrap_or_default(),
            q["marketState"].as_str().unwrap_or("").to_lowercase()
        );
        if let (Some(lo), Some(hi)) = (f("regularMarketDayLow"), f("regularMarketDayHigh")) {
            s += &format!("  Day range: {lo:.2} – {hi:.2}");
        }
        if let (Some(lo), Some(hi)) = (f("fiftyTwoWeekLow"), f("fiftyTwoWeekHigh")) {
            s += &format!("   52-week: {lo:.2} – {hi:.2}");
        }
        s += "\n";
        let mut extra = Vec::new();
        if let Some(v) = f("regularMarketVolume") {
            extra.push(format!("Volume {}", big(v)));
        }
        if let Some(v) = f("marketCap") {
            extra.push(format!("Mkt cap {}", big(v)));
        }
        if let Some(v) = f("trailingPE") {
            extra.push(format!("P/E {v:.1}"));
        }
        if let Some(v) = f("dividendYield").or(f("trailingAnnualDividendYield").map(|x| x * 100.0))
        {
            extra.push(format!("Div yield {v:.2}%"));
        }
        if let Some(v) = f("postMarketPrice").filter(|_| {
            q["marketState"]
                .as_str()
                .is_some_and(|m| m.contains("POST"))
        }) {
            extra.push(format!("After hours {v:.2}"));
        }
        if !extra.is_empty() {
            s += &format!("  {}\n", extra.join(" · "));
        }
        s += "\n";
    }
    Ok(s.trim_end().to_string() + DISCLAIMER)
}

fn stock_analyze(ctx: &Ctx, a: &Args) -> Result<String> {
    let s = sym(&a.str("symbol")?)?;
    let d = summary(
        ctx,
        &s,
        "price,assetProfile,summaryDetail,defaultKeyStatistics,financialData,calendarEvents",
    )?;
    let (p, pr, sd, ks, fd) = (
        &d["price"],
        &d["assetProfile"],
        &d["summaryDetail"],
        &d["defaultKeyStatistics"],
        &d["financialData"],
    );
    let line = |label: &str, v: Option<f64>, f: &dyn Fn(f64) -> String| {
        v.map(|x| format!("  {label:<22} {}\n", f(x)))
            .unwrap_or_default()
    };
    let ratio = |x: f64| format!("{x:.2}");
    let pc = |x: f64| format!("{:.2}%", x * 100.0);
    let usd = |x: f64| big(x);
    let mut o = heading(&format!(
        "{s} — {}",
        p["longName"]
            .as_str()
            .or(p["shortName"].as_str())
            .unwrap_or("")
    ));
    o += &format!(
        "Sector: {} · Industry: {} · {}\nPrice: {} {} ({})\n",
        pr["sector"].as_str().unwrap_or("n/a"),
        pr["industry"].as_str().unwrap_or("n/a"),
        pr["country"].as_str().unwrap_or(""),
        raw(&p["regularMarketPrice"])
            .map(|x| format!("{x:.2}"))
            .unwrap_or("?".into()),
        p["currency"].as_str().unwrap_or(""),
        raw(&p["regularMarketChangePercent"])
            .map(|x| pct(x * 100.0))
            .unwrap_or_default()
    );
    o += "\nVALUATION\n";
    o += &line("Market cap", raw(&p["marketCap"]), &usd);
    o += &line("Enterprise value", raw(&ks["enterpriseValue"]), &usd);
    o += &line("P/E (trailing)", raw(&sd["trailingPE"]), &ratio);
    o += &line(
        "P/E (forward)",
        raw(&sd["forwardPE"]).or(raw(&ks["forwardPE"])),
        &ratio,
    );
    o += &line("PEG", raw(&ks["pegRatio"]), &ratio);
    o += &line("Price/Book", raw(&ks["priceToBook"]), &ratio);
    o += &line(
        "Price/Sales",
        raw(&sd["priceToSalesTrailing12Months"]),
        &ratio,
    );
    o += &line("EV/EBITDA", raw(&ks["enterpriseToEbitda"]), &ratio);
    o += "\nFINANCIALS (ttm)\n";
    o += &line("Revenue", raw(&fd["totalRevenue"]), &usd);
    o += &line("Revenue growth (yoy)", raw(&fd["revenueGrowth"]), &pc);
    o += &line("Earnings growth", raw(&fd["earningsGrowth"]), &pc);
    o += &line("Gross margin", raw(&fd["grossMargins"]), &pc);
    o += &line("Operating margin", raw(&fd["operatingMargins"]), &pc);
    o += &line("Net margin", raw(&fd["profitMargins"]), &pc);
    o += &line("Return on equity", raw(&fd["returnOnEquity"]), &pc);
    o += &line("Free cash flow", raw(&fd["freeCashflow"]), &usd);
    o += &line("Total cash", raw(&fd["totalCash"]), &usd);
    o += &line("Total debt", raw(&fd["totalDebt"]), &usd);
    o += &line("Debt/Equity", raw(&fd["debtToEquity"]), &|x| {
        format!("{:.2}", x / 100.0)
    });
    o += &line("Current ratio", raw(&fd["currentRatio"]), &ratio);
    o += "\nPER SHARE & RISK\n";
    o += &line("EPS (trailing)", raw(&ks["trailingEps"]), &ratio);
    o += &line("EPS (forward)", raw(&ks["forwardEps"]), &ratio);
    o += &line("Book value", raw(&ks["bookValue"]), &ratio);
    o += &line("Dividend yield", raw(&sd["dividendYield"]), &pc);
    o += &line("Payout ratio", raw(&sd["payoutRatio"]), &pc);
    o += &line("Beta", raw(&sd["beta"]).or(raw(&ks["beta"])), &ratio);
    o += &line("52-week change", raw(&ks["52WeekChange"]), &pc);
    o += &line("Short % of float", raw(&ks["shortPercentOfFloat"]), &pc);
    if raw(&fd["targetMeanPrice"]).is_some() {
        o += "\nANALYSTS\n";
        o += &format!(
            "  Consensus: {} ({} analysts)\n  Target: mean {} · low {} · high {}\n",
            fd["recommendationKey"]
                .as_str()
                .unwrap_or("n/a")
                .replace('_', " "),
            raw(&fd["numberOfAnalystOpinions"])
                .map(|x| x as i64)
                .unwrap_or(0),
            raw(&fd["targetMeanPrice"])
                .map(|x| format!("{x:.2}"))
                .unwrap_or_default(),
            raw(&fd["targetLowPrice"])
                .map(|x| format!("{x:.2}"))
                .unwrap_or_default(),
            raw(&fd["targetHighPrice"])
                .map(|x| format!("{x:.2}"))
                .unwrap_or_default()
        );
        if let (Some(t), Some(c)) = (raw(&fd["targetMeanPrice"]), raw(&fd["currentPrice"])) {
            o += &format!("  Implied upside: {}\n", pct((t / c - 1.0) * 100.0));
        }
    }
    if let Some(e) = d["calendarEvents"]["earnings"]["earningsDate"]
        .get(0)
        .and_then(|x| x["fmt"].as_str())
    {
        o += &format!("\nNext earnings: {e}\n");
    }
    if let Some(b) = pr["longBusinessSummary"].as_str() {
        o += &format!("\nBUSINESS\n{}\n", clip(b, 900));
    }
    Ok(o.trim_end().to_string() + DISCLAIMER)
}

fn sma(x: &[f64], n: usize) -> Option<f64> {
    (x.len() >= n).then(|| x[x.len() - n..].iter().sum::<f64>() / n as f64)
}

fn rsi(x: &[f64], n: usize) -> Option<f64> {
    if x.len() <= n {
        return None;
    }
    // Wilder smoothing over the whole series.
    let (mut g, mut l) = (0.0, 0.0);
    for i in 1..=n {
        let d = x[i] - x[i - 1];
        if d > 0.0 { g += d } else { l -= d }
    }
    g /= n as f64;
    l /= n as f64;
    for i in n + 1..x.len() {
        let d = x[i] - x[i - 1];
        g = (g * (n - 1) as f64 + d.max(0.0)) / n as f64;
        l = (l * (n - 1) as f64 + (-d).max(0.0)) / n as f64;
    }
    Some(if l == 0.0 {
        100.0
    } else {
        100.0 - 100.0 / (1.0 + g / l)
    })
}

fn stock_history(ctx: &Ctx, a: &Args) -> Result<String> {
    let s = sym(&a.str("symbol")?)?;
    let period = a
        .opt_str("period")
        .unwrap_or_else(|| "3mo".into())
        .to_lowercase();
    let interval = match period.as_str() {
        "5d" => "1h",
        "5y" | "10y" | "max" => "1wk",
        _ => "1d",
    };
    let h = chart(ctx, &s, &period, interval)?;
    // Technicals always use a year of daily closes.
    let daily = if interval == "1d" && h.close.len() >= 200 {
        None
    } else {
        chart(ctx, &s, "1y", "1d").ok()
    };
    let dc = daily.as_ref().map(|d| &d.close).unwrap_or(&h.close);
    let n = h.close.len();
    let (first, last) = (h.close[0], h.close[n - 1]);
    let hi = h.high.iter().cloned().fold(f64::MIN, f64::max);
    let lo = h.low.iter().cloned().fold(f64::MAX, f64::min);
    let rets: Vec<f64> = dc.windows(2).map(|w| (w[1] / w[0]).ln()).collect();
    let mean = rets.iter().sum::<f64>() / rets.len().max(1) as f64;
    let vol = (rets.iter().map(|r| (r - mean).powi(2)).sum::<f64>()
        / (rets.len().max(2) - 1) as f64)
        .sqrt()
        * 252f64.sqrt()
        * 100.0;
    let mut peak = f64::MIN;
    let mut mdd: f64 = 0.0;
    for c in &h.close {
        peak = peak.max(*c);
        mdd = mdd.min(c / peak - 1.0);
    }
    let fmt_t = |t: i64, intraday: bool| {
        chrono::DateTime::from_timestamp(t, 0)
            .map(|d| {
                d.format(if intraday {
                    "%Y-%m-%d %H:%M"
                } else {
                    "%Y-%m-%d"
                })
                .to_string()
            })
            .unwrap_or_default()
    };
    let cur = h.meta["currency"].as_str().unwrap_or("");
    let mut o = heading(&format!("{s} — {period} history ({interval} bars)"))
        + &format!(
            "Name: {}\nFrom {} to {}\nStart: {first:.2}  End: {last:.2} {cur}  Change: {}\nHigh: {hi:.2}  Low: {lo:.2}\nMax drawdown: {:.1}%\nVolatility (annualized, daily): {vol:.1}%\n",
            h.meta["longName"].as_str().unwrap_or(""),
            fmt_t(h.t[0], interval == "1h"),
            fmt_t(h.t[n - 1], interval == "1h"),
            pct((last / first - 1.0) * 100.0),
            mdd * 100.0
        );
    o += "\nTechnicals (daily)\n";
    let lastd = *dc.last().unwrap();
    for (lab, k) in [("SMA 20", 20), ("SMA 50", 50), ("SMA 200", 200)] {
        if let Some(m) = sma(dc, k) {
            o += &format!(
                "  {lab}: {m:.2} (price {} it)\n",
                if lastd >= m { "above" } else { "below" }
            );
        }
    }
    if let Some(r) = rsi(dc, 14) {
        o += &format!(
            "  RSI(14): {r:.1}{}\n",
            if r >= 70.0 {
                " — overbought zone"
            } else if r <= 30.0 {
                " — oversold zone"
            } else {
                ""
            }
        );
    }
    // Up to ~25 evenly spaced rows.
    let step = n.div_ceil(25).max(1);
    o += "\nDate              Close      Volume\n";
    let mut idx: Vec<usize> = (0..n).step_by(step).collect();
    if *idx.last().unwrap() != n - 1 {
        idx.push(n - 1);
    }
    for i in idx {
        o += &format!(
            "{:<17} {:>9.2}  {:>9}\n",
            fmt_t(h.t[i], interval == "1h"),
            h.close[i],
            big(h.vol[i])
        );
    }
    Ok(o.trim_end().to_string() + "\n(Closes are split/dividend adjusted.)" + DISCLAIMER)
}

const SECTORS: &[&str] = &[
    "Technology",
    "Healthcare",
    "Financial Services",
    "Consumer Cyclical",
    "Consumer Defensive",
    "Industrials",
    "Energy",
    "Utilities",
    "Real Estate",
    "Basic Materials",
    "Communication Services",
];

fn portfolio(ctx: &Ctx, a: &Args, detailed: bool) -> Result<String> {
    let v: Value = serde_json::from_str(a.str("holdings")?.trim())
        .map_err(|e| anyhow!("holdings must be a JSON array: {e}"))?;
    let arr = v
        .as_array()
        .ok_or_else(|| anyhow!("holdings must be a JSON array"))?;
    if arr.is_empty() || arr.len() > 40 {
        bail!("give 1–40 holdings");
    }
    let mut hs: Vec<(String, f64, Option<f64>)> = Vec::new();
    for h in arr {
        let s = sym(h["symbol"]
            .as_str()
            .or(h["ticker"].as_str())
            .ok_or_else(|| anyhow!("each holding needs a symbol"))?)?;
        let shares = h["shares"]
            .as_f64()
            .or(h["quantity"].as_f64())
            .ok_or_else(|| anyhow!("{s}: shares is required"))?;
        hs.push((
            s,
            shares,
            h["avgCost"]
                .as_f64()
                .or(h["avg_cost"].as_f64())
                .or(h["cost"].as_f64()),
        ));
    }
    let syms: Vec<String> = hs.iter().map(|h| h.0.clone()).collect();
    let qs = quotes(ctx, &syms)?;
    let price = |s: &str| {
        qs.iter()
            .find(|q| q["symbol"].as_str() == Some(s))
            .and_then(|q| q["regularMarketPrice"].as_f64())
    };
    let total: f64 = hs.iter().filter_map(|h| price(&h.0).map(|p| p * h.1)).sum();
    if total <= 0.0 {
        bail!("no prices found for these symbols");
    }
    let mut o = heading(if detailed {
        "Portfolio Investment Analysis"
    } else {
        "Portfolio Analysis"
    });
    o += &format!(
        "{:<8} {:>10} {:>10} {:>12} {:>7} {:>12} {:>8}\n",
        "Symbol", "Shares", "Price", "Value", "Weight", "P&L", "P&L %"
    );
    let (mut cost_total, mut weights) = (0.0, Vec::new());
    for (s, sh, avg) in &hs {
        let Some(p) = price(s) else {
            o += &format!("{s:<8} (no quote)\n");
            continue;
        };
        let val = p * sh;
        let w = val / total * 100.0;
        weights.push((s.clone(), w));
        let (pl, plp) = match avg {
            Some(c) => {
                cost_total += c * sh;
                (money(val - c * sh), pct((p / c - 1.0) * 100.0))
            }
            None => ("n/a".into(), String::new()),
        };
        o += &format!(
            "{s:<8} {:>10} {:>10.2} {:>12} {:>6.1}% {:>12} {:>8}\n",
            fmt_sig(*sh, 8),
            p,
            money(val),
            w,
            pl,
            plp
        );
    }
    o += &format!("\nTotal value: {}", money(total));
    if cost_total > 0.0 {
        o += &format!(
            "   Cost basis: {}   Unrealized P&L: {} ({})",
            money(cost_total),
            money(total - cost_total),
            pct((total / cost_total - 1.0) * 100.0)
        );
    }
    o += "\n";
    weights.sort_by(|a, b| b.1.total_cmp(&a.1));
    let mut warn = Vec::new();
    for (s, w) in &weights {
        if *w > 25.0 {
            warn.push(format!(
                "{s} is {w:.1}% of the portfolio (single-position risk above 25%)"
            ));
        }
    }
    let top3: f64 = weights.iter().take(3).map(|x| x.1).sum();
    if weights.len() > 3 && top3 > 60.0 {
        warn.push(format!("top 3 holdings are {top3:.1}% of the portfolio"));
    }
    if weights.len() < 5 {
        warn.push(format!(
            "only {} positions — consider broader diversification (or a broad index fund)",
            weights.len()
        ));
    }
    if !warn.is_empty() {
        o += &format!(
            "\nConcentration warnings:\n{}",
            warn.iter()
                .map(|w| format!("  ⚠ {w}\n"))
                .collect::<String>()
        );
    }
    if detailed {
        // Sector + valuation per holding, fetched in parallel.
        let infos: Vec<(String, Option<Value>)> = std::thread::scope(|sc| {
            let hs: Vec<_> = syms.iter().map(|s| sc.spawn(move || (s.clone(), summary(ctx, s, "assetProfile,summaryDetail,defaultKeyStatistics,financialData,quoteType").ok()))).collect();
            hs.into_iter().filter_map(|h| h.join().ok()).collect()
        });
        let mut sectors: BTreeMap<String, f64> = BTreeMap::new();
        o += "\nHoldings metrics\n";
        o += &format!(
            "  {:<8} {:<24} {:>7} {:>7} {:>8} {:>6}\n",
            "Symbol", "Sector", "P/E", "Fwd PE", "Margin", "Beta"
        );
        for (s, info) in &infos {
            let w = weights
                .iter()
                .find(|x| &x.0 == s)
                .map(|x| x.1)
                .unwrap_or(0.0);
            let (sector, pe, fpe, margin, beta) = match info {
                Some(d) => {
                    let etf = d["quoteType"]["quoteType"].as_str() == Some("ETF");
                    (
                        if etf {
                            "ETF / fund".to_string()
                        } else {
                            d["assetProfile"]["sector"]
                                .as_str()
                                .unwrap_or("Unknown")
                                .to_string()
                        },
                        raw(&d["summaryDetail"]["trailingPE"]),
                        raw(&d["summaryDetail"]["forwardPE"]),
                        raw(&d["financialData"]["profitMargins"]),
                        raw(&d["summaryDetail"]["beta"])
                            .or(raw(&d["defaultKeyStatistics"]["beta3Year"])),
                    )
                }
                None => ("Unknown".into(), None, None, None, None),
            };
            *sectors.entry(sector.clone()).or_default() += w;
            let f = |x: Option<f64>| x.map(|v| format!("{v:.1}")).unwrap_or("—".into());
            o += &format!(
                "  {s:<8} {:<24} {:>7} {:>7} {:>8} {:>6}\n",
                clip(&sector, 24),
                f(pe),
                f(fpe),
                margin
                    .map(|m| format!("{:.1}%", m * 100.0))
                    .unwrap_or("—".into()),
                f(beta)
            );
        }
        o += "\nSector allocation\n";
        let mut sv: Vec<_> = sectors.iter().collect();
        sv.sort_by(|a, b| b.1.total_cmp(a.1));
        for (k, w) in &sv {
            o += &format!(
                "  {k:<24} {w:>5.1}%  {}\n",
                "█".repeat((**w / 4.0).round() as usize)
            );
        }
        let gaps: Vec<&str> = SECTORS
            .iter()
            .copied()
            .filter(|s| !sectors.contains_key(*s))
            .collect();
        if !gaps.is_empty() && !sectors.contains_key("ETF / fund") {
            o += &format!("\nDiversification gaps (0%): {}\n", gaps.join(", "));
        } else if !gaps.is_empty() {
            o += &format!(
                "\nNo individual holdings in: {} (your funds may already cover them)\n",
                gaps.join(", ")
            );
        }
        let risk = a
            .opt_str("riskProfile")
            .unwrap_or_else(|| "moderate".into())
            .to_lowercase();
        let (eq, bond, cash, note) = match risk.as_str() {
            "conservative" => (
                40,
                50,
                10,
                "favor broad index funds, dividend payers and bonds; keep single stocks under 5% each",
            ),
            "aggressive" => (
                90,
                5,
                5,
                "growth stocks and sector tilts are acceptable; still cap any single stock near 10–15%",
            ),
            _ => (
                65,
                30,
                5,
                "core of broad index funds, satellites of individual stocks under ~10% each",
            ),
        };
        o += &format!(
            "\nFramework — {} profile\n  Typical mix: ~{eq}% stocks / {bond}% bonds / {cash}% cash\n  Guidance: {note}\n",
            risk.to_uppercase()
        );
        if let Some(amt) = a.opt_f64("investmentAmount")?.filter(|x| *x > 0.0) {
            let new_total = total + amt;
            o += &format!(
                "\nNew money: {} (portfolio becomes {})\n",
                money(amt),
                money(new_total)
            );
            if let Some((s, w)) = weights.first().filter(|x| x.1 > 25.0) {
                o += &format!(
                    "  Adding to {s} would deepen a {w:.0}% concentration — direct new money elsewhere.\n"
                );
            }
            if !gaps.is_empty() {
                o += &format!(
                    "  Consider covering gap sectors (e.g. via sector ETFs) before adding to existing positions: {}.\n",
                    gaps.iter().take(4).cloned().collect::<Vec<_>>().join(", ")
                );
            }
            o += &format!(
                "  Splitting it {eq}/{bond}/{cash}: {} stocks, {} bonds, {} cash.\n",
                money(amt * eq as f64 / 100.0),
                money(amt * bond as f64 / 100.0),
                money(amt * cash as f64 / 100.0)
            );
        }
        o += "\nNext steps: run stock_analyze on holdings and on candidates from gap sectors; compare valuation, growth and analyst targets.";
    }
    Ok(o.trim_end().to_string() + DISCLAIMER)
}

fn stock_review(ctx: &Ctx, a: &Args) -> Result<String> {
    let s = sym(&a.str("symbol")?)?;
    let d = summary(
        ctx,
        &s,
        "price,quoteType,recommendationTrend,upgradeDowngradeHistory,financialData,topHoldings,fundProfile,summaryDetail,defaultKeyStatistics",
    )?;
    let name = d["price"]["longName"]
        .as_str()
        .or(d["price"]["shortName"].as_str())
        .unwrap_or("")
        .to_string();
    let kind = d["quoteType"]["quoteType"].as_str().unwrap_or("");
    let mut o = heading(&format!("{s} — {name}"));
    if kind == "ETF" || kind == "MUTUALFUND" {
        let th = &d["topHoldings"];
        let fp = &d["fundProfile"];
        o += &format!(
            "Type: {kind} · Family: {} · Category: {}\n",
            fp["family"].as_str().unwrap_or("n/a"),
            fp["categoryName"].as_str().unwrap_or("n/a")
        );
        if let Some(er) = raw(&fp["feesExpensesInvestment"]["annualReportExpenseRatio"])
            .or(raw(&d["defaultKeyStatistics"]["annualReportExpenseRatio"]))
        {
            o += &format!("Expense ratio: {:.2}%\n", er * 100.0);
        }
        if let Some(n) = raw(&d["summaryDetail"]["totalAssets"]) {
            o += &format!("Net assets: {}\n", big(n));
        }
        if let Some(y) = raw(&d["summaryDetail"]["yield"]) {
            o += &format!("Yield: {:.2}%\n", y * 100.0);
        }
        let alloc: Vec<String> = [
            ("stockPosition", "stocks"),
            ("bondPosition", "bonds"),
            ("cashPosition", "cash"),
            ("otherPosition", "other"),
        ]
        .iter()
        .filter_map(|(k, l)| {
            raw(&th[*k])
                .filter(|x| *x > 0.0005)
                .map(|x| format!("{l} {:.1}%", x * 100.0))
        })
        .collect();
        if !alloc.is_empty() {
            o += &format!("Allocation: {}\n", alloc.join(", "));
        }
        if let (Some(pe), Some(pb)) = (
            raw(&th["equityHoldings"]["priceToEarnings"]),
            raw(&th["equityHoldings"]["priceToBook"]),
        ) {
            o += &format!("Holdings P/E {pe:.1} · P/B {pb:.1}\n");
        }
        let sw: Vec<(String, f64)> = th["sectorWeightings"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|m| {
                m.as_object()?
                    .iter()
                    .next()
                    .and_then(|(k, v)| raw(v).map(|x| (k.replace('_', " "), x)))
            })
            .filter(|x| x.1 > 0.0)
            .collect();
        if !sw.is_empty() {
            let mut sw = sw;
            sw.sort_by(|a, b| b.1.total_cmp(&a.1));
            o += &format!(
                "Sectors: {}\n",
                sw.iter()
                    .take(8)
                    .map(|(k, v)| format!("{k} {:.1}%", v * 100.0))
                    .collect::<Vec<_>>()
                    .join(", ")
            );
        }
        o += "\nTop holdings\n";
        for (i, h) in th["holdings"]
            .as_array()
            .into_iter()
            .flatten()
            .take(10)
            .enumerate()
        {
            o += &format!(
                "  {:>2}. {:<8} {:<34} {:>5.2}%\n",
                i + 1,
                h["symbol"].as_str().unwrap_or(""),
                clip(h["holdingName"].as_str().unwrap_or(""), 34),
                raw(&h["holdingPercent"]).unwrap_or(0.0) * 100.0
            );
        }
    } else {
        let trend = d["recommendationTrend"]["trend"]
            .as_array()
            .cloned()
            .unwrap_or_default();
        if trend.is_empty() {
            o += "No analyst recommendation data.\n";
        } else {
            o += "Recommendation trend (analyst counts)\n  Period  StrongBuy  Buy  Hold  Sell  StrongSell\n";
            for t in &trend {
                let g = |k: &str| t[k].as_i64().unwrap_or(0);
                o += &format!(
                    "  {:<7} {:>9} {:>4} {:>5} {:>5} {:>11}\n",
                    t["period"].as_str().unwrap_or(""),
                    g("strongBuy"),
                    g("buy"),
                    g("hold"),
                    g("sell"),
                    g("strongSell")
                );
            }
            let t = &trend[0];
            let g = |k: &str| t[k].as_f64().unwrap_or(0.0);
            let n = g("strongBuy") + g("buy") + g("hold") + g("sell") + g("strongSell");
            if n > 0.0 {
                // 1 = strong buy … 5 = strong sell
                let score = (g("strongBuy")
                    + 2.0 * g("buy")
                    + 3.0 * g("hold")
                    + 4.0 * g("sell")
                    + 5.0 * g("strongSell"))
                    / n;
                let mood = if score <= 2.0 {
                    "bullish"
                } else if score <= 2.6 {
                    "moderately bullish"
                } else if score <= 3.4 {
                    "neutral"
                } else {
                    "bearish"
                };
                o += &format!(
                    "\nSentiment: {mood} (score {score:.2} on 1 = strong buy … 5 = strong sell; {:.0}% buy-rated)\n",
                    (g("strongBuy") + g("buy")) / n * 100.0
                );
            }
        }
        let fd = &d["financialData"];
        if let (Some(t), Some(c)) = (raw(&fd["targetMeanPrice"]), raw(&fd["currentPrice"])) {
            o += &format!(
                "Mean price target {t:.2} vs price {c:.2} ({})\n",
                pct((t / c - 1.0) * 100.0)
            );
        }
        let hist = d["upgradeDowngradeHistory"]["history"]
            .as_array()
            .cloned()
            .unwrap_or_default();
        if !hist.is_empty() {
            o += "\nRecent rating changes\n";
            for h in hist.iter().take(12) {
                let date = h["epochGradeDate"]
                    .as_i64()
                    .and_then(|t| chrono::DateTime::from_timestamp(t, 0))
                    .map(|d| d.format("%Y-%m-%d").to_string())
                    .unwrap_or_default();
                let (from, to) = (
                    h["fromGrade"].as_str().unwrap_or(""),
                    h["toGrade"].as_str().unwrap_or(""),
                );
                o += &format!(
                    "  {date}  {:<22} {:<10} {}{}\n",
                    clip(h["firm"].as_str().unwrap_or(""), 22),
                    h["action"].as_str().unwrap_or(""),
                    if from.is_empty() || from == to {
                        String::new()
                    } else {
                        format!("{from} → ")
                    },
                    to
                );
            }
        }
    }
    Ok(o.trim_end().to_string() + DISCLAIMER)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn indicators() {
        let x: Vec<f64> = (1..=30).map(|i| i as f64).collect();
        assert_eq!(rsi(&x, 14), Some(100.0));
        assert_eq!(sma(&x, 10), Some(25.5));
        assert_eq!(big(2.95e12), "2.95T");
        assert!(
            sym("aapl").is_ok()
                && sym("BRK-B").is_ok()
                && sym("^GSPC").is_ok()
                && sym("a/b").is_err()
        );
    }

    /// `cargo test -p rustai stocks_live -- --ignored`
    #[test]
    #[ignore]
    fn stocks_live() {
        let ctx = Ctx::test();
        let run = |f: fn(&Ctx, &Args) -> Result<String>, v: Value| f(&ctx, &Args::of(v)).unwrap();
        let q = run(stock_quote, json!({"symbols": "AAPL,SPY"}));
        assert!(q.contains("Apple") && q.contains("SPY"), "{q}");
        let a = run(stock_analyze, json!({"symbol": "MSFT"}));
        assert!(a.contains("Technology") && a.contains("P/E"), "{a}");
        let h = run(stock_history, json!({"symbol": "AAPL", "period": "6mo"}));
        assert!(h.contains("RSI(14)") && h.contains("SMA 50"), "{h}");
        let r = run(stock_review, json!({"symbol": "SPY"}));
        assert!(r.contains("Top holdings"), "{r}");
        let p = portfolio(&ctx, &Args::of(json!({"holdings": r#"[{"symbol":"AAPL","shares":10,"avgCost":150},{"symbol":"MSFT","shares":5,"avgCost":300}]"#, "investmentAmount": 1000})), true).unwrap();
        assert!(
            p.contains("Sector allocation") && p.contains("Unrealized P&L"),
            "{p}"
        );
    }
}
