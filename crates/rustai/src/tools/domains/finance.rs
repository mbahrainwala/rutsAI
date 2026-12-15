//! Finance: compound interest, loans, NPV/IRR, break-even, depreciation, retirement, currency
//! (FinanceTool).

use anyhow::{Result, anyhow, bail};

use super::util::{grouped, heading, money, vals};
use crate::tools::{Access, Args, Ctx, Tool, Ty, fmt_sig, opt, req};

pub fn tools() -> Vec<Tool> {
    vec![
        Tool {
            name: "finance_compound_interest",
            group: "finance",
            description: "Compound interest with optional monthly contributions: final balance, interest earned, effective annual rate, year-by-year table.",
            keywords: "compound interest savings investment growth future value apy effective annual rate deposit",
            params: vec![
                req("principal", Ty::Num, "starting amount"),
                req("annual_rate", Ty::Num, "annual rate in percent (5 = 5%)"),
                req("years", Ty::Num, "duration in years"),
                opt(
                    "compounding_per_year",
                    Ty::Int,
                    "compounding periods per year (default 12; 365 daily, 1 yearly)",
                ),
                opt(
                    "monthly_contribution",
                    Ty::Num,
                    "amount added each month (default 0)",
                ),
            ],
            access: Access::Pure,
            run: compound,
        },
        Tool {
            name: "finance_loan_calculator",
            group: "finance",
            description: "Loan / mortgage: monthly payment, total paid, total interest, payoff time with optional extra payments, and the first 12 months of the amortization schedule.",
            keywords: "loan mortgage monthly payment amortization interest car loan home loan extra payment payoff",
            params: vec![
                req("principal", Ty::Num, "amount borrowed"),
                req("annual_rate", Ty::Num, "annual rate in percent"),
                req("term_years", Ty::Num, "term in years"),
                opt("extra_payment", Ty::Num, "extra monthly payment"),
            ],
            access: Access::Pure,
            run: loan,
        },
        Tool {
            name: "finance_investment_analysis",
            group: "finance",
            description: "Investment appraisal: NPV, IRR, payback period and profitability index from an initial investment and yearly cash flows.",
            keywords: "npv net present value irr internal rate of return payback period cash flow discount rate investment appraisal",
            params: vec![
                req("initial_investment", Ty::Num, "upfront cost (positive)"),
                req("cash_flows", Ty::Str, "yearly cash flows, comma-separated"),
                req("discount_rate", Ty::Num, "discount rate in percent"),
            ],
            access: Access::Pure,
            run: investment,
        },
        Tool {
            name: "finance_break_even",
            group: "finance",
            description: "Break-even analysis: break-even units and revenue, contribution margin, profit at several volumes.",
            keywords: "break even point units revenue contribution margin fixed costs variable cost price profit",
            params: vec![
                req("fixed_costs", Ty::Num, "total fixed costs"),
                req("variable_cost_per_unit", Ty::Num, "variable cost per unit"),
                req("selling_price_per_unit", Ty::Num, "price per unit"),
            ],
            access: Access::Pure,
            run: break_even,
        },
        Tool {
            name: "finance_depreciation",
            group: "finance",
            description: "Depreciation schedule: straight_line, declining_balance (double declining, switches to straight-line) or sum_of_years.",
            keywords: "depreciation straight line declining balance sum of years digits book value salvage asset schedule",
            params: vec![
                req("asset_cost", Ty::Num, "original cost"),
                req("salvage_value", Ty::Num, "value at end of life"),
                req("useful_life_years", Ty::Int, "useful life in years"),
                req("method", Ty::Str, "method").one_of(&[
                    "straight_line",
                    "declining_balance",
                    "sum_of_years",
                ]),
            ],
            access: Access::Pure,
            run: depreciation,
        },
        Tool {
            name: "finance_retirement_calculator",
            group: "finance",
            description: "Retirement projection: savings at retirement (nominal and in today's money), 4% rule income, and 5-year milestones. Give target_annual_income to get the monthly saving needed to reach it; quote its income figures rather than recomputing them.",
            keywords: "retirement savings 401k pension nest egg 4% rule inflation projection contribution",
            params: vec![
                req("current_age", Ty::Int, "current age"),
                req("retirement_age", Ty::Int, "target retirement age"),
                req("current_savings", Ty::Num, "savings today"),
                opt(
                    "monthly_contribution",
                    Ty::Num,
                    "monthly contribution (default 0; omit to solve for it with target_annual_income)",
                ),
                req("annual_return_rate", Ty::Num, "expected return in percent"),
                opt(
                    "inflation_rate",
                    Ty::Num,
                    "inflation in percent (default 2.5)",
                ),
                opt(
                    "target_annual_income",
                    Ty::Num,
                    "retirement income wanted per year from savings, in today's money: the tool works out the monthly saving that reaches it (4% rule)",
                ),
            ],
            access: Access::Pure,
            run: retirement,
        },
        Tool {
            name: "finance_currency_convert",
            group: "finance",
            description: "Convert money between currencies. Uses exchange_rate if given; otherwise fetches today's ECB reference rate (major currencies).",
            keywords: "currency exchange rate convert usd eur gbp jpy inr dollars euros pounds forex money",
            params: vec![
                req("amount", Ty::Num, "amount to convert"),
                req("from_currency", Ty::Str, "ISO code, e.g. USD"),
                req("to_currency", Ty::Str, "ISO code, e.g. EUR"),
                opt(
                    "exchange_rate",
                    Ty::Num,
                    "1 from = X to (omit for a live rate)",
                ),
            ],
            access: Access::Pure,
            run: currency,
        },
    ]
}

fn pct(x: f64) -> String {
    format!("{}%", fmt_sig(x, 6))
}

fn compound(_: &Ctx, a: &Args) -> Result<String> {
    let p = a.f64("principal")?;
    let rate = a.f64("annual_rate")?;
    let years = a.f64("years")?;
    let n = a.opt_i64("compounding_per_year")?.unwrap_or(12);
    let pmt = a.opt_f64("monthly_contribution")?.unwrap_or(0.0);
    if p < 0.0 || years <= 0.0 || n <= 0 || years > 200.0 {
        bail!("need principal ≥ 0, 0 < years ≤ 200, compounding_per_year > 0");
    }
    let r = rate / 100.0;
    let n = n as f64;
    // Balance after t years: lump sum plus monthly deposits (each compounded from its deposit date).
    let monthly_factor = (1.0 + r / n).powf(n / 12.0); // growth per month
    let balance = |t: f64| -> f64 {
        let lump = p * (1.0 + r / n).powf(n * t);
        let months = (t * 12.0).round();
        let dep = if pmt == 0.0 {
            0.0
        } else if (monthly_factor - 1.0).abs() < 1e-15 {
            pmt * months
        } else {
            pmt * (monthly_factor.powf(months) - 1.0) / (monthly_factor - 1.0)
        };
        lump + dep
    };
    let fin = balance(years);
    let contributed = p + pmt * (years * 12.0).round();
    let ear = (1.0 + r / n).powf(n) - 1.0;
    let mut s = heading("Compound Interest")
        + &format!(
            "  Principal:            {}\n  Annual rate:          {}\n  Compounding:          {} times/year\n  Monthly contribution: {}\n  Duration:             {} years\n\n\
             RESULTS\n  Final balance:        {}\n  Total contributed:    {}\n  Interest earned:      {}\n  Effective annual rate: {}\n\n{:<6} {:>18} {:>16}\n",
            money(p),
            pct(rate),
            n,
            money(pmt),
            fmt_sig(years, 6),
            money(fin),
            money(contributed),
            money(fin - contributed),
            pct(ear * 100.0),
            "Year",
            "Balance",
            "Interest"
        );
    let mut prev = p;
    let whole = years.ceil() as i64;
    let rows: Vec<i64> = if whole <= 40 {
        (1..=whole).collect()
    } else {
        (1..=whole).filter(|y| y % 5 == 0 || *y == whole).collect()
    };
    let mut last_y = 0.0;
    for y in rows {
        let t = (y as f64).min(years);
        let b = balance(t);
        let added = pmt * ((t * 12.0).round() - (last_y * 12.0f64).round());
        s += &format!(
            "{:<6} {:>18} {:>16}\n",
            y,
            money(b),
            money(b - prev - added)
        );
        prev = b;
        last_y = t;
    }
    Ok(s.trim_end().to_string())
}

fn payment(principal: f64, i: f64, n: f64) -> f64 {
    if i == 0.0 {
        principal / n
    } else {
        principal * i / (1.0 - (1.0 + i).powf(-n))
    }
}

fn loan(_: &Ctx, a: &Args) -> Result<String> {
    let p = a.f64("principal")?;
    let rate = a.f64("annual_rate")?;
    let years = a.f64("term_years")?;
    let extra = a.opt_f64("extra_payment")?.unwrap_or(0.0);
    if p <= 0.0 || years <= 0.0 || rate < 0.0 || extra < 0.0 {
        bail!("need principal > 0, term > 0, rate ≥ 0, extra ≥ 0");
    }
    let i = rate / 100.0 / 12.0;
    let n = (years * 12.0).round();
    let pay = payment(p, i, n);
    let (mut bal, mut total, mut interest, mut months) = (p, 0.0, 0.0, 0u32);
    let mut sched = Vec::new();
    while bal > 0.005 && months < 1200 {
        months += 1;
        let int = bal * i;
        let princ = (pay + extra - int).min(bal);
        bal -= princ;
        total += int + princ;
        interest += int;
        if months <= 12 {
            sched.push((months, princ, int, bal.max(0.0)));
        }
    }
    let base_interest = pay * n - p;
    let mut s = heading("Loan / Mortgage")
        + &format!(
            "  Loan amount:     {}\n  Annual rate:     {}\n  Term:            {} years ({} payments)\n{}\nPAYMENT SUMMARY\n  Monthly payment: {}\n{}  Total paid:      {}\n  Total interest:  {}\n  Paid off in:     {} months ({:.1} years)\n",
            money(p),
            pct(rate),
            fmt_sig(years, 4),
            n,
            if extra > 0.0 {
                format!("  Extra payment:   {}/month\n", money(extra))
            } else {
                String::new()
            },
            money(pay),
            if extra > 0.0 {
                format!("  With extra:      {}\n", money(pay + extra))
            } else {
                String::new()
            },
            money(total),
            money(interest),
            months,
            months as f64 / 12.0
        );
    if extra > 0.0 {
        s += &format!(
            "  Saved:           {} months and {} interest\n",
            n as u32 - months.min(n as u32),
            money(base_interest - interest)
        );
    }
    s += &format!(
        "\nFIRST 12 MONTHS\n{:<6} {:>14} {:>14} {:>16}\n",
        "Month", "Principal", "Interest", "Balance"
    );
    for (m, pr, int, b) in sched {
        s += &format!(
            "{:<6} {:>14} {:>14} {:>16}\n",
            m,
            money(pr),
            money(int),
            money(b)
        );
    }
    Ok(s.trim_end().to_string())
}

fn npv(rate: f64, initial: f64, flows: &[f64]) -> f64 {
    -initial
        + flows
            .iter()
            .enumerate()
            .map(|(t, cf)| cf / (1.0 + rate).powi(t as i32 + 1))
            .sum::<f64>()
}

/// IRR: scan for a sign change, then bisect.
fn irr(initial: f64, flows: &[f64]) -> Option<f64> {
    let mut lo = -0.99;
    let mut f_lo = npv(lo, initial, flows);
    let mut r = lo;
    while r < 100.0 {
        let step = if r < 1.0 { 0.01 } else { 0.25 };
        let hi = r + step;
        let f_hi = npv(hi, initial, flows);
        if f_lo.signum() != f_hi.signum() {
            let (mut a, mut b) = (lo, hi);
            for _ in 0..200 {
                let m = (a + b) / 2.0;
                if npv(m, initial, flows).signum() == npv(a, initial, flows).signum() {
                    a = m;
                } else {
                    b = m;
                }
            }
            return Some((a + b) / 2.0);
        }
        lo = hi;
        f_lo = f_hi;
        r = hi;
    }
    None
}

fn investment(_: &Ctx, a: &Args) -> Result<String> {
    let init = a.f64("initial_investment")?.abs();
    let flows = vals(&a.str("cash_flows")?)?;
    let rate = a.f64("discount_rate")?;
    if init == 0.0 || flows.is_empty() {
        bail!("need an initial investment and at least one cash flow");
    }
    let r = rate / 100.0;
    let v = npv(r, init, &flows);
    let pv = v + init;
    let mut cum = 0.0;
    let mut payback = None;
    for (t, cf) in flows.iter().enumerate() {
        let prev = cum;
        cum += cf;
        if payback.is_none() && cum >= init && *cf > 0.0 {
            payback = Some(t as f64 + (init - prev) / cf);
        }
    }
    let mut s = heading("Investment Analysis")
        + &format!(
            "  Initial investment: {}\n  Discount rate:      {}\n  Cash flows:\n",
            money(init),
            pct(rate)
        );
    for (i, cf) in flows.iter().enumerate() {
        s += &format!(
            "    Year {}: {}  (PV {})\n",
            i + 1,
            money(*cf),
            money(cf / (1.0 + r).powi(i as i32 + 1))
        );
    }
    s += &format!(
        "\nRESULTS\n  NPV: {} → {}\n  IRR: {}\n  Payback period: {}\n  Profitability index: {} → {}",
        money(v),
        if v >= 0.0 {
            "accept (NPV ≥ 0)"
        } else {
            "reject (NPV < 0)"
        },
        irr(init, &flows)
            .map(|x| pct(x * 100.0))
            .unwrap_or_else(|| "none (cash flows never recover the cost)".into()),
        payback
            .map(|p| format!("{p:.2} years"))
            .unwrap_or_else(|| "not recovered".into()),
        fmt_sig(pv / init, 5),
        if pv / init >= 1.0 { "accept" } else { "reject" }
    );
    Ok(s)
}

fn break_even(_: &Ctx, a: &Args) -> Result<String> {
    let fixed = a.f64("fixed_costs")?;
    let var = a.f64("variable_cost_per_unit")?;
    let price = a.f64("selling_price_per_unit")?;
    if fixed < 0.0 || var < 0.0 || price <= 0.0 {
        bail!("need fixed ≥ 0, variable ≥ 0, price > 0");
    }
    let cm = price - var;
    if cm <= 0.0 {
        bail!(
            "price must exceed variable cost per unit (margin is {})",
            money(cm)
        );
    }
    let units = fixed / cm;
    let mut s = heading("Break-Even Analysis")
        + &format!(
            "  Fixed costs:        {}\n  Variable cost/unit: {}\n  Price/unit:         {}\n\nRESULTS\n  Contribution margin: {} per unit ({})\n  Break-even units:    {} (round up to {})\n  Break-even revenue:  {}\n\n{:>12} {:>16} {:>16} {:>16}\n",
            money(fixed),
            money(var),
            money(price),
            money(cm),
            pct(cm / price * 100.0),
            grouped(units, 2),
            grouped(units.ceil(), 0),
            money(fixed / (cm / price)),
            "Units",
            "Revenue",
            "Total cost",
            "Profit"
        );
    let be = units.ceil().max(1.0);
    for k in [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0] {
        let u = (be * k).round();
        if u <= 0.0 {
            continue;
        }
        s += &format!(
            "{:>12} {:>16} {:>16} {:>16}\n",
            grouped(u, 0),
            money(u * price),
            money(fixed + u * var),
            money(u * price - fixed - u * var)
        );
    }
    Ok(s.trim_end().to_string())
}

fn depreciation(_: &Ctx, a: &Args) -> Result<String> {
    let cost = a.f64("asset_cost")?;
    let salvage = a.f64("salvage_value")?;
    let life = a.i64("useful_life_years")?;
    let m = a
        .str("method")?
        .trim()
        .to_lowercase()
        .replace([' ', '-'], "_");
    if cost <= 0.0 || salvage < 0.0 || salvage >= cost || !(1..=100).contains(&life) {
        bail!("need cost > salvage ≥ 0 and 1–100 years");
    }
    let base = cost - salvage;
    let mut rows: Vec<(i64, f64)> = Vec::new();
    let title = match m.as_str() {
        "straight_line" | "sl" => {
            rows = (1..=life).map(|y| (y, base / life as f64)).collect();
            "Straight-Line"
        }
        "declining_balance" | "double_declining" | "ddb" => {
            let rate = 2.0 / life as f64;
            let mut book = cost;
            for y in 1..=life {
                let remaining = (life - y + 1) as f64;
                // Switch to straight-line once it gives more.
                let ddb = book * rate;
                let sl = (book - salvage) / remaining;
                let d = ddb.max(sl).min(book - salvage).max(0.0);
                book -= d;
                rows.push((y, d));
            }
            "Double Declining Balance (switching to straight-line)"
        }
        "sum_of_years" | "syd" | "sum_of_years_digits" => {
            let syd = (life * (life + 1) / 2) as f64;
            rows = (1..=life)
                .map(|y| (y, base * (life - y + 1) as f64 / syd))
                .collect();
            "Sum-of-Years-Digits"
        }
        _ => bail!("unknown method; use straight_line, declining_balance, sum_of_years"),
    };
    let mut s = heading(&format!("Depreciation — {title}"))
        + &format!(
            "  Cost: {}, salvage: {}, life: {life} years, depreciable base: {}\n\n{:<6} {:>16} {:>16} {:>16}\n",
            money(cost),
            money(salvage),
            money(base),
            "Year",
            "Depreciation",
            "Accumulated",
            "Book value"
        );
    let mut acc = 0.0;
    for (y, d) in rows {
        acc += d;
        s += &format!(
            "{:<6} {:>16} {:>16} {:>16}\n",
            y,
            money(d),
            money(acc),
            money(cost - acc)
        );
    }
    Ok(s.trim_end().to_string())
}

fn retirement(_: &Ctx, a: &Args) -> Result<String> {
    let age = a.i64("current_age")?;
    let ret = a.i64("retirement_age")?;
    let sav = a.f64("current_savings")?;
    let rate = a.f64("annual_return_rate")?;
    let infl = a.opt_f64("inflation_rate")?.unwrap_or(2.5);
    let target = a.opt_f64("target_annual_income")?.filter(|t| *t > 0.0);
    let i = rate / 100.0 / 12.0;
    let grow = |m: f64| (1.0 + i).powf(m);
    let annuity = |m: f64| if i == 0.0 { m } else { (grow(m) - 1.0) / i };
    // The monthly saving that reaches the target: nest egg = income / 4%, in money of that year.
    let needed = target.map(|t| {
        let m = ((ret - age) * 12) as f64;
        let egg = t * (1.0 + infl / 100.0).powi((ret - age) as i32) / 0.04;
        (egg, ((egg - sav * grow(m)) / annuity(m)).max(0.0))
    });
    let pmt = match (a.opt_f64("monthly_contribution")?, needed) {
        (Some(p), _) => p,
        (None, Some((_, p))) => p,
        (None, None) => 0.0,
    };
    if age < 0 || ret <= age || ret - age > 100 || sav < 0.0 || pmt < 0.0 {
        bail!("need 0 ≤ current age < retirement age (within 100 years) and non-negative savings");
    }
    let fv = |years: i64| -> f64 {
        let m = (years * 12) as f64;
        sav * (1.0 + i).powf(m)
            + if i == 0.0 {
                pmt * m
            } else {
                pmt * ((1.0 + i).powf(m) - 1.0) / i
            }
    };
    let real = |x: f64, years: i64| x / (1.0 + infl / 100.0).powi(years as i32);
    let yrs = ret - age;
    let total = fv(yrs);
    let contributed = sav + pmt * (yrs * 12) as f64;
    let mut s = heading("Retirement Projection")
        + &format!(
            "  Age {age} → {ret} ({yrs} years), savings {}, contributing {}/month\n  Return {}, inflation {}\n\nAT RETIREMENT\n  Total contributed: {}\n  Investment growth: {}\n  Projected (nominal):      {}\n  Projected (today's money): {}\n\n\
             4% RULE INCOME\n  Annual (nominal):  {}\n  Monthly (nominal): {}\n  Monthly (today's money): {}\n\n{:<6} {:>18} {:>18}\n",
            money(sav),
            money(pmt),
            pct(rate),
            pct(infl),
            money(contributed),
            money(total - contributed),
            money(total),
            money(real(total, yrs)),
            money(total * 0.04),
            money(total * 0.04 / 12.0),
            money(real(total, yrs) * 0.04 / 12.0),
            "Age",
            "Nominal",
            "Today's money"
        );
    let mut ys: Vec<i64> = (1..=yrs).filter(|y| y % 5 == 0).collect();
    if yrs % 5 != 0 {
        ys.push(yrs);
    }
    for y in ys {
        s += &format!(
            "{:<6} {:>18} {:>18}\n",
            age + y,
            money(fv(y)),
            money(real(fv(y), y))
        );
    }
    if let (Some(t), Some((egg, p))) = (target, needed) {
        s += &format!(
            "\nTO REACH {} A YEAR (today's money)\n  Needed at {ret}: {} nominal ({} today's money), by the 4% rule\n  Monthly saving needed: {}{}\n",
            money(t),
            money(egg),
            money(egg / (1.0 + infl / 100.0).powi(yrs as i32)),
            money(p),
            if p == 0.0 {
                " (current savings already get there)"
            } else {
                ""
            }
        );
    }
    s += "\nProjections assume constant returns; real markets vary.";
    Ok(s)
}

fn currency(ctx: &Ctx, a: &Args) -> Result<String> {
    let amount = a.f64("amount")?;
    let from = a.str("from_currency")?.trim().to_uppercase();
    let to = a.str("to_currency")?.trim().to_uppercase();
    for c in [&from, &to] {
        if c.len() != 3 || !c.chars().all(|ch| ch.is_ascii_alphabetic()) {
            bail!("'{c}' is not an ISO 4217 code (e.g. USD, EUR, GBP)");
        }
    }
    let (rate, source) = match a.opt_f64("exchange_rate")? {
        Some(r) if r > 0.0 => (r, "rate you provided".to_string()),
        Some(_) => bail!("exchange_rate must be positive"),
        None if from == to => (1.0, "same currency".into()),
        None => {
            if !ctx.policy.network {
                bail!("no exchange_rate given and network tools are disabled; pass exchange_rate");
            }
            let url = format!("https://api.frankfurter.dev/v1/latest?base={from}&symbols={to}");
            let j = ctx
                .http
                .get_json(&url)
                .map_err(|e| anyhow!("could not fetch a live rate ({e}); pass exchange_rate"))?;
            let r = j["rates"][&to]
                .as_f64()
                .ok_or_else(|| anyhow!("no ECB rate for {from}→{to}; pass exchange_rate"))?;
            (
                r,
                format!(
                    "ECB reference rate for {} (via frankfurter.dev)",
                    j["date"].as_str().unwrap_or("today")
                ),
            )
        }
    };
    let mut s = heading("Currency Conversion")
        + &format!(
            "  {} {from} = {} {to}\n\n  Rate: 1 {from} = {} {to}\n  Inverse: 1 {to} = {} {from}\n  Source: {source}\n\n{:>14}  {:>16}\n",
            grouped(amount, 2),
            grouped(amount * rate, 2),
            fmt_sig(rate, 8),
            fmt_sig(1.0 / rate, 8),
            from,
            to
        );
    for r in [1.0, 10.0, 100.0, 1000.0, 10000.0] {
        s += &format!("{:>14}  {:>16}\n", grouped(r, 2), grouped(r * rate, 2));
    }
    Ok(s.trim_end().to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn run(f: fn(&Ctx, &Args) -> Result<String>, v: serde_json::Value) -> String {
        f(&Ctx::test(), &Args::of(v)).unwrap()
    }

    #[test]
    fn retirement_solves_for_the_saving() {
        let r = run(
            retirement,
            json!({"current_age": 40, "retirement_age": 60, "current_savings": 65000,
                   "annual_return_rate": 7, "inflation_rate": 2.5, "target_annual_income": 126000}),
        );
        // 126,000 × 1.025^20 / 4% = 5,161,641.79 nominal (checked by hand: 9,404.63 a month). Saving the monthly amount it reports
        // must project to that same nest egg.
        let num = |label: &str| -> f64 {
            let l = r.lines().find(|l| l.contains(label)).unwrap();
            let v = l.rsplit('$').next().unwrap();
            v.split_whitespace()
                .next()
                .unwrap()
                .replace(',', "")
                .parse()
                .unwrap()
        };
        let needed = num("Monthly saving needed:");
        assert!((needed - 9_404.63).abs() < 0.01, "{r}");
        assert!(
            (num("Projected (nominal):") - 5_161_641.79).abs() < 0.01,
            "{r}"
        );
        let s = run(
            retirement,
            json!({"current_age": 40, "retirement_age": 60, "current_savings": 5000000,
                   "annual_return_rate": 7, "target_annual_income": 50000}),
        );
        assert!(s.contains("already get there"), "{s}");
    }

    #[test]
    fn finance() {
        assert!(run(compound, json!({"principal": 10000, "annual_rate": 5, "years": 10, "compounding_per_year": 1})).contains("Final balance:        $16,288.95"));
        let l = run(
            loan,
            json!({"principal": 200000, "annual_rate": 6, "term_years": 30}),
        );
        assert!(l.contains("Monthly payment: $1,199.10"), "{l}");
        let i = run(
            investment,
            json!({"initial_investment": 1000, "cash_flows": "500, 500, 500", "discount_rate": 10}),
        );
        assert!(
            i.contains("IRR: 23.375") && i.contains("NPV: $243.43"),
            "{i}"
        );
        assert!(run(break_even, json!({"fixed_costs": 50000, "variable_cost_per_unit": 25, "selling_price_per_unit": 75})).contains("Break-even units:    1,000.00"));
        let d = run(
            depreciation,
            json!({"asset_cost": 10000, "salvage_value": 1000, "useful_life_years": 5, "method": "declining_balance"}),
        );
        assert!(d.contains("$9,000.00") && d.contains("$1,000.00"), "{d}");
        assert!(run(currency, json!({"amount": 100, "from_currency": "usd", "to_currency": "eur", "exchange_rate": 0.9})).contains("100.00 USD = 90.00 EUR"));
    }
}
