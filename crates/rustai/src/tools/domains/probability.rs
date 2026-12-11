//! Probability: combinatorics, distributions, Bayes, expected value, Markov chains (ProbabilityTool).

use anyhow::{Result, anyhow, bail};

use super::util::{
    choose_exact, heading, ln_choose, ln_gamma, normal_cdf, normal_inv, nums_min as check, vals,
};
use crate::tools::{Access, Args, Ctx, Tool, Ty, fmt_sig, opt, req};

fn fmt(x: f64) -> String {
    if x.is_infinite() {
        return if x > 0.0 { "∞".into() } else { "-∞".into() };
    }
    fmt_sig(x, 10)
}

/// A probability: plain decimal unless tiny.
fn prob(p: f64) -> String {
    if p != 0.0 && p.abs() < 1e-6 {
        format!("{p:.6e}")
    } else {
        fmt(p)
    }
}

pub fn tools() -> Vec<Tool> {
    vec![
        Tool {
            name: "probability_combinatorics",
            group: "probability",
            description: "Counting: permutation P(n,r), combination C(n,r), permutation_repetition n^r, combination_repetition C(n+r−1,r). Exact for big numbers.",
            keywords: "permutation combination choose nCr nPr arrangements ways selections lottery odds counting factorial",
            params: vec![
                req("n", Ty::Int, "total items"),
                req("r", Ty::Int, "items chosen"),
                req("type", Ty::Str, "which count").one_of(&[
                    "permutation",
                    "combination",
                    "permutation_repetition",
                    "combination_repetition",
                ]),
            ],
            access: Access::Pure,
            run: combinatorics,
        },
        Tool {
            name: "probability_distribution",
            group: "probability",
            description: "Distribution probabilities: binomial (n,p,k), normal (mean,sd,x[,x2] for P(x<X<x2)), normal_inverse (mean,sd,p → x), poisson (λ,k), \
                          geometric (p,k), uniform (a,b,x), exponential (rate,x), hypergeometric (N,K,n,k).",
            keywords: "probability distribution binomial normal gaussian bell curve z-score percentile poisson geometric uniform exponential hypergeometric cdf pmf",
            params: vec![
                req("distribution", Ty::Str, "which distribution").one_of(&[
                    "binomial",
                    "normal",
                    "normal_inverse",
                    "poisson",
                    "geometric",
                    "uniform",
                    "exponential",
                    "hypergeometric",
                ]),
                req(
                    "params",
                    Ty::Str,
                    "comma-separated parameters in the order listed",
                ),
            ],
            access: Access::Pure,
            run: distribution,
        },
        Tool {
            name: "probability_bayes",
            group: "probability",
            description: "Bayes' theorem P(A|B) = P(B|A)·P(A)/P(B). Give P(B), or the false-positive rate P(B|not A) and P(B) is computed (medical tests, spam filters).",
            keywords: "bayes theorem posterior prior likelihood conditional probability false positive test sensitivity specificity",
            params: vec![
                req("prior_probability", Ty::Num, "P(A)"),
                req("likelihood", Ty::Num, "P(B|A), e.g. test sensitivity"),
                opt("marginal_probability", Ty::Num, "P(B)"),
                opt(
                    "false_positive_rate",
                    Ty::Num,
                    "P(B|not A) = 1 − specificity",
                ),
            ],
            access: Access::Pure,
            run: bayes,
        },
        Tool {
            name: "probability_expected_value",
            group: "probability",
            description: "Expected value, variance and standard deviation of a discrete distribution from values and their probabilities.",
            keywords: "expected value mean variance standard deviation discrete random variable payoff",
            params: vec![
                req("values", Ty::Str, "comma-separated values, e.g. 1,2,3"),
                req(
                    "probabilities",
                    Ty::Str,
                    "matching probabilities, e.g. 0.2,0.5,0.3",
                ),
            ],
            access: Access::Pure,
            run: expected,
        },
        Tool {
            name: "probability_markov_chain",
            group: "probability",
            description: "Markov chain: state distribution after n steps and the steady state. Matrix rows separated by ';' (e.g. '0.7,0.3;0.4,0.6').",
            keywords: "markov chain transition matrix state steady state stationary distribution steps",
            params: vec![
                req(
                    "transition_matrix",
                    Ty::Str,
                    "rows ';' separated, values ',' separated",
                ),
                req("initial_state", Ty::Str, "e.g. 1,0"),
                req("steps", Ty::Int, "number of steps"),
            ],
            access: Access::Pure,
            run: markov,
        },
    ]
}

fn big(ln: f64) -> String {
    let e = (ln / std::f64::consts::LN_10).floor();
    format!(
        "≈ {:.6}e{}",
        10f64.powf(ln / std::f64::consts::LN_10 - e),
        e
    )
}

fn combinatorics(_: &Ctx, a: &Args) -> Result<String> {
    let n = a.i64("n")?;
    let r = a.i64("r")?;
    if n < 0 || r < 0 {
        bail!("n and r must be non-negative");
    }
    let (n, r) = (n as u64, r as u64);
    let t = a.str("type")?.trim().to_lowercase();
    let (formula, exact, ln): (&str, Option<u128>, f64) = match t.as_str() {
        "permutation" | "p" | "npr" => {
            if r > n {
                bail!("r cannot exceed n");
            }
            let mut v: Option<u128> = Some(1);
            for i in 0..r {
                v = v.and_then(|x| x.checked_mul((n - i) as u128));
            }
            (
                "P(n, r) = n! / (n − r)!",
                v,
                ln_gamma(n as f64 + 1.0) - ln_gamma((n - r) as f64 + 1.0),
            )
        }
        "combination" | "c" | "ncr" => {
            if r > n {
                bail!("r cannot exceed n");
            }
            (
                "C(n, r) = n! / (r!(n − r)!)",
                choose_exact(n, r),
                ln_choose(n as f64, r as f64),
            )
        }
        "permutation_repetition" => {
            let v = u32::try_from(r)
                .ok()
                .and_then(|r| (n as u128).checked_pow(r));
            ("n^r", v, r as f64 * (n as f64).ln())
        }
        "combination_repetition" => {
            if n == 0 {
                bail!("n must be at least 1");
            }
            (
                "C(n + r − 1, r)",
                choose_exact(n + r - 1, r),
                ln_choose((n + r - 1) as f64, r as f64),
            )
        }
        _ => bail!(
            "unknown type; use permutation, combination, permutation_repetition, combination_repetition"
        ),
    };
    let result = match exact {
        Some(x) => {
            let s = x.to_string();
            let mut g = String::new();
            for (i, c) in s.chars().enumerate() {
                if i > 0 && (s.len() - i) % 3 == 0 {
                    g.push(',');
                }
                g.push(c);
            }
            g
        }
        None => big(ln),
    };
    let odds = if t.starts_with("comb") || t == "c" || t == "ncr" {
        exact
            .map(|x| format!("\nOdds of one specific outcome: 1 in {x}"))
            .unwrap_or_default()
    } else {
        String::new()
    };
    Ok(format!(
        "{}n = {n}, r = {r}\nFormula: {formula}\n\nResult: {result}{odds}",
        heading("Combinatorics")
    ))
}

fn binom_pmf(n: u64, p: f64, k: u64) -> f64 {
    if p == 0.0 {
        return if k == 0 { 1.0 } else { 0.0 };
    }
    if p == 1.0 {
        return if k == n { 1.0 } else { 0.0 };
    }
    (ln_choose(n as f64, k as f64) + k as f64 * p.ln() + (n - k) as f64 * (1.0 - p).ln()).exp()
}

fn poisson_pmf(l: f64, k: u64) -> f64 {
    (k as f64 * l.ln() - l - ln_gamma(k as f64 + 1.0)).exp()
}

fn as_count(x: f64, name: &str) -> Result<u64> {
    if x < 0.0 || x.fract() != 0.0 {
        bail!("{name} must be a non-negative whole number");
    }
    Ok(x as u64)
}

fn distribution(_: &Ctx, a: &Args) -> Result<String> {
    let d = a.str("distribution")?.trim().to_lowercase();
    let v = vals(&a.str("params")?)?;
    Ok(match d.as_str() {
        "binomial" => {
            check(&v, 3, "n, p, k")?;
            let (n, p, k) = (as_count(v[0], "n")?, v[1], as_count(v[2], "k")?);
            if !(0.0..=1.0).contains(&p) {
                bail!("p must be between 0 and 1");
            }
            if k > n {
                bail!("k must be between 0 and n");
            }
            let cdf: f64 = (0..=k).map(|i| binom_pmf(n, p, i)).sum::<f64>().min(1.0);
            let var = n as f64 * p * (1.0 - p);
            format!(
                "{}n = {n}, p = {p}, k = {k}\nP(X = k) = C(n,k)·pᵏ·(1−p)ⁿ⁻ᵏ\n\n  P(X = {k})  = {}\n  P(X ≤ {k})  = {}\n  P(X ≥ {k})  = {}\n  P(X > {k})  = {}\n\n  Mean = np = {}\n  Variance = {}\n  Std dev = {}",
                heading("Binomial Distribution"),
                prob(binom_pmf(n, p, k)),
                prob(cdf),
                prob((1.0 - cdf + binom_pmf(n, p, k)).min(1.0)),
                prob((1.0 - cdf).max(0.0)),
                fmt(n as f64 * p),
                fmt(var),
                fmt(var.sqrt())
            )
        }
        "normal" | "gaussian" => {
            check(&v, 3, "mean, sd, x[, x2]")?;
            let (m, sd, x) = (v[0], v[1], v[2]);
            if sd <= 0.0 {
                bail!("standard deviation must be positive");
            }
            let z = (x - m) / sd;
            let c = normal_cdf(z);
            let mut s = format!(
                "{}μ = {}, σ = {}, x = {}\n\n  z = (x − μ)/σ = {}\n  P(X ≤ {}) = {}\n  P(X > {}) = {}\n  Percentile: {}",
                heading("Normal Distribution"),
                fmt(m),
                fmt(sd),
                fmt(x),
                fmt_sig(z, 6),
                fmt(x),
                prob(c),
                fmt(x),
                prob(1.0 - c),
                fmt_sig(c * 100.0, 4)
            );
            if let Some(x2) = v.get(3) {
                let (lo, hi) = (x.min(*x2), x.max(*x2));
                s += &format!(
                    "\n  P({} < X < {}) = {}",
                    fmt(lo),
                    fmt(hi),
                    prob(normal_cdf((hi - m) / sd) - normal_cdf((lo - m) / sd))
                );
            }
            s += &format!(
                "\n  Density f(x) = {}",
                prob((-z * z / 2.0).exp() / (sd * (2.0 * std::f64::consts::PI).sqrt()))
            );
            s
        }
        "normal_inverse" | "inverse_normal" | "quantile" => {
            check(&v, 3, "mean, sd, p")?;
            let (m, sd, p) = (v[0], v[1], v[2]);
            if !(0.0 < p && p < 1.0) {
                bail!("p must be strictly between 0 and 1");
            }
            let z = normal_inv(p);
            let zt = normal_inv(0.5 + p / 2.0);
            format!(
                "{}μ = {}, σ = {}, p = {}\n\n  z = {}\n  x such that P(X ≤ x) = p: {}\n  Central {}% interval: {} to {}",
                heading("Inverse Normal"),
                fmt(m),
                fmt(sd),
                fmt(p),
                fmt_sig(z, 7),
                fmt_sig(m + z * sd, 8),
                fmt(p * 100.0),
                fmt_sig(m - zt * sd, 8),
                fmt_sig(m + zt * sd, 8)
            )
        }
        "poisson" => {
            check(&v, 2, "λ, k")?;
            let (l, k) = (v[0], as_count(v[1], "k")?);
            if l <= 0.0 {
                bail!("λ must be positive");
            }
            let cdf: f64 = (0..=k).map(|i| poisson_pmf(l, i)).sum::<f64>().min(1.0);
            format!(
                "{}λ = {}, k = {k}\nP(X = k) = λᵏe^(−λ)/k!\n\n  P(X = {k}) = {}\n  P(X ≤ {k}) = {}\n  P(X > {k}) = {}\n\n  Mean = Variance = {}, Std dev = {}",
                heading("Poisson Distribution"),
                fmt(l),
                prob(poisson_pmf(l, k)),
                prob(cdf),
                prob((1.0 - cdf).max(0.0)),
                fmt(l),
                fmt(l.sqrt())
            )
        }
        "geometric" => {
            check(&v, 2, "p, k")?;
            let (p, k) = (v[0], as_count(v[1], "k")?);
            if !(p > 0.0 && p <= 1.0) {
                bail!("p must be in (0, 1]");
            }
            if k < 1 {
                bail!("k (trial of first success) must be at least 1");
            }
            let q = 1.0 - p;
            format!(
                "{}p = {}, k = {k} (trial of the first success)\n\n  P(X = {k}) = (1−p)^(k−1)·p = {}\n  P(X ≤ {k}) = 1 − (1−p)^k = {}\n\n  Mean = 1/p = {}\n  Variance = (1−p)/p² = {}",
                heading("Geometric Distribution"),
                fmt(p),
                prob(q.powi(k as i32 - 1) * p),
                prob(1.0 - q.powi(k as i32)),
                fmt(1.0 / p),
                fmt(q / (p * p))
            )
        }
        "uniform" => {
            check(&v, 3, "a, b, x")?;
            let (lo, hi, x) = (v[0], v[1], v[2]);
            if lo >= hi {
                bail!("a must be less than b");
            }
            let c = ((x - lo) / (hi - lo)).clamp(0.0, 1.0);
            format!(
                "{}a = {}, b = {}, x = {}\n\n  f(x) = 1/(b−a) = {}\n  P(X ≤ x) = {}\n  Mean = {}, Variance = {}",
                heading("Continuous Uniform"),
                fmt(lo),
                fmt(hi),
                fmt(x),
                fmt(1.0 / (hi - lo)),
                prob(c),
                fmt((lo + hi) / 2.0),
                fmt((hi - lo).powi(2) / 12.0)
            )
        }
        "exponential" => {
            check(&v, 2, "rate λ, x")?;
            let (l, x) = (v[0], v[1]);
            if l <= 0.0 {
                bail!("rate must be positive");
            }
            let c = if x < 0.0 { 0.0 } else { 1.0 - (-l * x).exp() };
            format!(
                "{}λ = {}, x = {}\n\n  P(X ≤ x) = 1 − e^(−λx) = {}\n  P(X > x) = {}\n  Mean = 1/λ = {}, median = {}",
                heading("Exponential Distribution"),
                fmt(l),
                fmt(x),
                prob(c),
                prob(1.0 - c),
                fmt(1.0 / l),
                fmt(2f64.ln() / l)
            )
        }
        "hypergeometric" => {
            check(
                &v,
                4,
                "N (population), K (successes in population), n (draws), k (successes drawn)",
            )?;
            let (nn, kk, n, k) = (
                as_count(v[0], "N")?,
                as_count(v[1], "K")?,
                as_count(v[2], "n")?,
                as_count(v[3], "k")?,
            );
            if kk > nn || n > nn || k > n || k > kk {
                bail!("need K ≤ N, n ≤ N, k ≤ n and k ≤ K");
            }
            let pmf = |i: u64| {
                if n - i > nn - kk {
                    0.0
                } else {
                    (ln_choose(kk as f64, i as f64) + ln_choose((nn - kk) as f64, (n - i) as f64)
                        - ln_choose(nn as f64, n as f64))
                    .exp()
                }
            };
            let cdf: f64 = (0..=k).map(pmf).sum::<f64>().min(1.0);
            format!(
                "{}N = {nn}, K = {kk}, n = {n}, k = {k}\n\n  P(X = {k}) = {}\n  P(X ≤ {k}) = {}\n  P(X ≥ {k}) = {}\n  Mean = nK/N = {}",
                heading("Hypergeometric Distribution"),
                prob(pmf(k)),
                prob(cdf),
                prob((1.0 - cdf + pmf(k)).min(1.0)),
                fmt(n as f64 * kk as f64 / nn as f64)
            )
        }
        _ => bail!(
            "unknown distribution; use binomial, normal, normal_inverse, poisson, geometric, uniform, exponential, hypergeometric"
        ),
    })
}

fn bayes(_: &Ctx, a: &Args) -> Result<String> {
    let pa = a.f64("prior_probability")?;
    let pba = a.f64("likelihood")?;
    for (n, x) in [("prior", pa), ("likelihood", pba)] {
        if !(0.0..=1.0).contains(&x) {
            bail!("{n} must be between 0 and 1 (use 0.05, not 5%)");
        }
    }
    let fp = a.opt_f64("false_positive_rate")?;
    let (pb, how) = match (a.opt_f64("marginal_probability")?, fp) {
        (Some(pb), _) => (pb, String::new()),
        (None, Some(fp)) => {
            let pb = pba * pa + fp * (1.0 - pa);
            (
                pb,
                format!(
                    "  P(B) = P(B|A)·P(A) + P(B|¬A)·P(¬A) = {}·{} + {}·{} = {}\n",
                    fmt(pba),
                    fmt(pa),
                    fmt(fp),
                    fmt(1.0 - pa),
                    prob(pb)
                ),
            )
        }
        (None, None) => bail!("give marginal_probability P(B), or false_positive_rate P(B|not A)"),
    };
    if pb <= 0.0 || pb > 1.0 {
        bail!("P(B) must be in (0, 1]");
    }
    let post = pba * pa / pb;
    let mut s = heading("Bayes' Theorem")
        + &format!(
            "P(A|B) = P(B|A)·P(A)/P(B)\n\n  P(A) = {}\n  P(B|A) = {}\n{how}  P(B) = {}\n\nPosterior P(A|B) = {} ({}%)",
            fmt(pa),
            fmt(pba),
            prob(pb),
            prob(post),
            fmt_sig(post * 100.0, 5)
        );
    if let Some(fp) = fp {
        let neg = (1.0 - pba) * pa / (1.0 - pb);
        s += &format!(
            "\nP(A|not B) = {} — chance of A despite a negative result\nOf 10,000 cases: {:.0} true positives, {:.0} false positives",
            prob(neg),
            pba * pa * 1e4,
            fp * (1.0 - pa) * 1e4
        );
    }
    if post > 1.0 + 1e-9 {
        s += "\n\nWarning: posterior > 1 — the inputs are inconsistent (P(B) is too small).";
    }
    Ok(s)
}

fn expected(_: &Ctx, a: &Args) -> Result<String> {
    let x = vals(&a.str("values")?)?;
    let p = vals(&a.str("probabilities")?)?;
    if x.len() != p.len() || x.is_empty() {
        bail!("{} values but {} probabilities", x.len(), p.len());
    }
    if p.iter().any(|q| *q < 0.0) {
        bail!("probabilities must be non-negative");
    }
    let sum: f64 = p.iter().sum();
    let ex: f64 = x.iter().zip(&p).map(|(x, p)| x * p).sum();
    let ex2: f64 = x.iter().zip(&p).map(|(x, p)| x * x * p).sum();
    let var = (ex2 - ex * ex).max(0.0);
    let mut s = heading("Expected Value")
        + &format!(
            "{:<12} | {:<12} | {:<14}\n{}\n",
            "X",
            "P(X)",
            "X·P(X)",
            "-".repeat(42)
        );
    for (xi, pi) in x.iter().zip(&p) {
        s += &format!(
            "{:<12} | {:<12} | {:<14}\n",
            fmt(*xi),
            fmt(*pi),
            fmt(xi * pi)
        );
    }
    if (sum - 1.0).abs() > 1e-6 {
        s += &format!(
            "\nWarning: probabilities sum to {} (expected 1)\n",
            fmt(sum)
        );
    }
    s += &format!(
        "\nE(X) = {}\nE(X²) = {}\nVar(X) = {}\nStd dev = {}",
        fmt(ex),
        fmt(ex2),
        fmt(var),
        fmt(var.sqrt())
    );
    Ok(s)
}

fn parse_matrix(s: &str) -> Result<Vec<Vec<f64>>> {
    let t = s.trim();
    if t.starts_with('[') {
        let m: Vec<Vec<f64>> = serde_json::from_str(t).map_err(|e| anyhow!("matrix JSON: {e}"))?;
        return Ok(m);
    }
    t.split([';', '\n'])
        .filter(|r| !r.trim().is_empty())
        .map(vals)
        .collect()
}

fn markov(_: &Ctx, a: &Args) -> Result<String> {
    let m = parse_matrix(&a.str("transition_matrix")?)?;
    let n = m.len();
    if n == 0 || m.iter().any(|r| r.len() != n) {
        bail!("transition matrix must be square");
    }
    let mut state = vals(&a.str("initial_state")?)?;
    if state.len() != n {
        bail!(
            "initial state has {} entries, matrix is {n}×{n}",
            state.len()
        );
    }
    let steps = a.i64("steps")?;
    if !(0..=1_000_000).contains(&steps) {
        bail!("steps must be between 0 and 1,000,000");
    }
    let mut warn = String::new();
    for (i, r) in m.iter().enumerate() {
        let s: f64 = r.iter().sum();
        if (s - 1.0).abs() > 1e-9 {
            warn += &format!("Warning: row {i} sums to {} (expected 1)\n", fmt(s));
        }
    }
    let step = |s: &[f64]| -> Vec<f64> {
        (0..n)
            .map(|j| (0..n).map(|i| s[i] * m[i][j]).sum())
            .collect()
    };
    for _ in 0..steps {
        state = step(&state);
    }
    // Steady state by power iteration from uniform.
    let mut ss = vec![1.0 / n as f64; n];
    let mut converged = false;
    for _ in 0..100_000 {
        let next = step(&ss);
        let diff: f64 = next.iter().zip(&ss).map(|(a, b)| (a - b).abs()).sum();
        ss = next;
        if diff < 1e-13 {
            converged = true;
            break;
        }
    }
    let show = |v: &[f64]| {
        format!(
            "[{}]",
            v.iter()
                .map(|x| fmt_sig(*x, 8))
                .collect::<Vec<_>>()
                .join(", ")
        )
    };
    let mut s = heading("Markov Chain") + "Transition matrix:\n";
    for r in &m {
        s += &format!("  {}\n", show(r));
    }
    s += &warn;
    s += &format!("\nState after {steps} step(s): {}\n", show(&state));
    s += &if converged {
        format!("Steady state: {}", show(&ss))
    } else {
        "Steady state: none (the chain is periodic or does not converge)".into()
    };
    Ok(s)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn run(f: fn(&Ctx, &Args) -> Result<String>, v: serde_json::Value) -> String {
        f(&Ctx::test(), &Args::of(v)).unwrap()
    }

    #[test]
    fn probability() {
        assert!(
            run(
                combinatorics,
                json!({"n": 49, "r": 6, "type": "combination"})
            )
            .contains("13,983,816")
        );
        assert!(
            run(
                combinatorics,
                json!({"n": 1000, "r": 500, "type": "combination"})
            )
            .contains("e299")
        );
        assert!(
            run(
                distribution,
                json!({"distribution": "binomial", "params": "10, 0.5, 5"})
            )
            .contains("P(X = 5)  = 0.24609375")
        );
        assert!(
            run(
                distribution,
                json!({"distribution": "normal", "params": "100, 15, 130"})
            )
            .contains("P(X ≤ 130) = 0.97724")
        );
        assert!(
            run(
                distribution,
                json!({"distribution": "normal_inverse", "params": "0, 1, 0.975"})
            )
            .contains("z = 1.959964")
        );
        let b = run(
            bayes,
            json!({"prior_probability": 0.01, "likelihood": 0.9, "false_positive_rate": 0.05}),
        );
        assert!(b.contains("Posterior P(A|B) = 0.1538461"), "{b}");
        let m = run(
            markov,
            json!({"transition_matrix": "0.9,0.1;0.5,0.5", "initial_state": "1,0", "steps": 1}),
        );
        assert!(
            m.contains("[0.9, 0.1]") && m.contains("Steady state: [0.83333333, 0.16666667]"),
            "{m}"
        );
    }
}
