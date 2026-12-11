//! Numerical calculus and linear algebra: derivatives, integrals, limits, series, matrices.
//!
//! Unlike the old Java tools, expressions here use RADIANS for trig and `ln` is the natural
//! log, so d/dx sin(x) at 0 is 1, as a calculus student expects.

use anyhow::{Result, bail};

use super::expr::{Angle, Expr, factorial};
use crate::tools::{Access, Args, Ctx, Tool, Ty, args::numbers, fmt_sig, opt, req, sci};

fn fmt(x: f64) -> String {
    if x.is_infinite() {
        return if x > 0.0 { "∞".into() } else { "-∞".into() };
    }
    fmt_sig(x, 12)
}

pub fn tools() -> Vec<Tool> {
    vec![
        Tool {
            name: "numerical_derivative",
            group: "calculus",
            description: "Numerical derivative (1st–4th order) of f(x) at a point, by central differences. Trig in radians.",
            keywords: "calculus derivative differentiate slope rate of change tangent gradient f'(x)",
            params: vec![
                req("expression", Ty::Str, "f(x), e.g. 'x^3 - 2x', 'sin(x)', 'e^x', 'ln(x)'"),
                req("atX", Ty::Num, "x value"),
                opt("order", Ty::Int, "1–4 (default 1)"),
            ],
            access: Access::Pure,
            run: derivative,
        },
        Tool {
            name: "numerical_integral",
            group: "calculus",
            description: "Definite integral of f(x) from a to b by Simpson's rule (with a trapezoid error estimate). Trig in radians.",
            keywords: "calculus integral integrate area under curve antiderivative definite simpson",
            params: vec![
                req("expression", Ty::Str, "f(x), e.g. 'x^2', 'sin(x)', '1/x'"),
                req("a", Ty::Num, "lower bound"),
                req("b", Ty::Num, "upper bound"),
                opt("intervals", Ty::Int, "number of intervals (default 1000)"),
            ],
            access: Access::Pure,
            run: integral,
        },
        Tool {
            name: "numerical_limit",
            group: "calculus",
            description: "Limit of f(x) as x approaches a value (or ±inf), from the left, right or both sides.",
            keywords: "calculus limit approaches tends infinity asymptote continuity",
            params: vec![
                req("expression", Ty::Str, "f(x), e.g. 'sin(x)/x'"),
                req("approachValue", Ty::Str, "the value x approaches: a number, 'inf' or '-inf'"),
                opt("direction", Ty::Str, "both (default), left or right").one_of(&["both", "left", "right"]),
            ],
            access: Access::Pure,
            run: limit,
        },
        Tool {
            name: "series_sum",
            group: "calculus",
            description: "Partial sums of series: geometric, harmonic, p-series, Taylor series of sin, cos, e^x, ln(1+x), or a custom term in n.",
            keywords: "series sum summation geometric harmonic taylor maclaurin convergence diverge partial sum sigma",
            params: vec![
                req("seriesType", Ty::Str, "geometric | harmonic | p_series | taylor_sin | taylor_cos | taylor_exp | taylor_ln | custom")
                    .one_of(&["geometric", "harmonic", "p_series", "taylor_sin", "taylor_cos", "taylor_exp", "taylor_ln", "custom"]),
                req(
                    "values",
                    Ty::Str,
                    "comma-separated: geometric 'a, r, n'; harmonic 'n'; p_series 'p, n'; taylor_* 'x, n'; custom 'expression in n; n_terms'",
                ),
            ],
            access: Access::Pure,
            run: series,
        },
        Tool {
            name: "matrix_operations",
            group: "calculus",
            description: "Matrix determinant, inverse, multiply, transpose, eigenvalues, or solve Ax=b. Rows separated by ';', values by ','.",
            keywords: "matrix matrices linear algebra determinant inverse transpose multiply eigenvalue eigenvector system equations gaussian elimination",
            params: vec![
                req("operation", Ty::Str, "determinant | inverse | multiply | transpose | eigenvalues | solve")
                    .one_of(&["determinant", "inverse", "multiply", "transpose", "eigenvalues", "solve"]),
                req(
                    "matrixStr",
                    Ty::Str,
                    "e.g. '1,2;3,4'. multiply: 'A|B' like '1,2;3,4|5,6;7,8'. solve: augmented [A|b] like '2,1,5;1,3,7' for 2x+y=5, x+3y=7",
                ),
            ],
            access: Access::Pure,
            run: matrix,
        },
    ]
}

fn func(expr: &str) -> Result<Expr> {
    let e = Expr::parse(expr, Angle::Radians)?;
    if let Some(v) = e.variables().into_iter().find(|v| v != "x") {
        bail!("unknown variable '{v}': write the function in terms of x");
    }
    Ok(e)
}

fn derivative(_: &Ctx, a: &Args) -> Result<String> {
    let expr = a.str("expression")?;
    let x0 = a.f64("atX")?;
    let n = a.i64_or("order", 1)?.clamp(1, 4) as i32;
    let e = func(&expr)?;
    let f = |x: f64| e.at("x", x).unwrap_or(f64::NAN);
    // Step sizes balanced for truncation vs rounding error per order.
    let h = [1e-5, 1e-4, 1e-3, 1e-2][n as usize - 1] * x0.abs().max(1.0);
    let r = match n {
        1 => (f(x0 + h) - f(x0 - h)) / (2.0 * h),
        2 => (f(x0 + h) - 2.0 * f(x0) + f(x0 - h)) / (h * h),
        3 => {
            (f(x0 + 2.0 * h) - 2.0 * f(x0 + h) + 2.0 * f(x0 - h) - f(x0 - 2.0 * h))
                / (2.0 * h * h * h)
        }
        _ => {
            (f(x0 + 2.0 * h) - 4.0 * f(x0 + h) + 6.0 * f(x0) - 4.0 * f(x0 - h) + f(x0 - 2.0 * h))
                / (h * h * h * h)
        }
    };
    let ord = ["1st", "2nd", "3rd", "4th"][n as usize - 1];
    Ok(format!(
        "Numerical Derivative\n────────────────────\nf(x) = {expr}\nOrder: {ord} derivative\nAt x = {}\n\nf({0}) = {}\nf{}({0}) ≈ {}\n\n\
         Method: central difference (h = {}); trig functions use radians.\n\
         For an exact formula, derive it symbolically and check it with calculate.",
        fmt(x0),
        fmt(f(x0)),
        "'".repeat(n as usize),
        fmt_sig(r, 8),
        sci(h, 1)
    ))
}

fn integral(_: &Ctx, a: &Args) -> Result<String> {
    let expr = a.str("expression")?;
    let (lo, hi) = (a.f64("a")?, a.f64("b")?);
    let mut n = a.i64_or("intervals", 1000)?.clamp(2, 2_000_000) as usize;
    if n % 2 == 1 {
        n += 1;
    }
    let e = func(&expr)?;
    let f = |x: f64| e.at("x", x).unwrap_or(f64::NAN);
    let h = (hi - lo) / n as f64;
    let mut simpson = f(lo) + f(hi);
    let mut trap = (f(lo) + f(hi)) / 2.0;
    for i in 1..n {
        let y = f(lo + i as f64 * h);
        simpson += if i % 2 == 0 { 2.0 } else { 4.0 } * y;
        trap += y;
    }
    let simpson = simpson * h / 3.0;
    let trap = trap * h;
    if !simpson.is_finite() {
        bail!(
            "the integral diverges or f(x) is undefined somewhere in [{}, {}]",
            fmt(lo),
            fmt(hi)
        );
    }
    let mut s = format!(
        "Numerical Integration\n─────────────────────\n∫ f(x) dx from {} to {}\nf(x) = {expr}\n\nResult (Simpson's rule): {}\nResult (Trapezoidal):    {}\nEstimated error: ~{}\nIntervals: {n}\n\nSample values:\n",
        fmt(lo),
        fmt(hi),
        fmt(simpson),
        fmt(trap),
        sci((simpson - trap).abs(), 6)
    );
    for i in 0..=5 {
        let x = lo + i as f64 * (hi - lo) / 5.0;
        s.push_str(&format!("  f({}) = {}\n", fmt(x), fmt(f(x))));
    }
    Ok(s)
}

fn limit(_: &Ctx, a: &Args) -> Result<String> {
    let expr = a.str("expression")?;
    let target = a.str("approachValue")?;
    let dir = a.str_or("direction", "both").to_lowercase();
    let e = func(&expr)?;
    let f = |x: f64| e.at("x", x).unwrap_or(f64::NAN);
    let mut s =
        format!("Limit Evaluation\n────────────────\nlim f(x) as x → {target}\nf(x) = {expr}\n\n");
    let t = target.trim().to_lowercase();
    if matches!(
        t.as_str(),
        "inf" | "+inf" | "infinity" | "∞" | "-inf" | "-infinity" | "-∞"
    ) {
        let sign = if t.starts_with('-') { -1.0 } else { 1.0 };
        s.push_str(&format!(
            "Approaching {}∞:\n",
            if sign < 0.0 { "-" } else { "+" }
        ));
        let mut last = f64::NAN;
        for p in [1e1, 1e2, 1e3, 1e4, 1e6, 1e8, 1e10] {
            last = f(sign * p);
            s.push_str(&format!("  f({}) = {}\n", sci(sign * p, 0), fmt(last)));
        }
        let far = f(sign * 1e12);
        s.push_str(&format!(
            "\nLimit ≈ {}",
            if far.is_finite() { fmt(far) } else { fmt(last) }
        ));
        return Ok(s);
    }
    let x0: f64 = super::super::args::parse_number(&target)
        .ok_or_else(|| anyhow::anyhow!("approachValue must be a number or 'inf'"))?;
    let offs = [0.1, 0.01, 0.001, 1e-4, 1e-5, 1e-6];
    if dir != "left" {
        s.push_str(&format!("From the right (x → {}⁺):\n", fmt(x0)));
        for h in offs {
            s.push_str(&format!("  f({}) = {}\n", fmt(x0 + h), fmt(f(x0 + h))));
        }
        s.push('\n');
    }
    if dir != "right" {
        s.push_str(&format!("From the left (x → {}⁻):\n", fmt(x0)));
        for h in offs {
            s.push_str(&format!("  f({}) = {}\n", fmt(x0 - h), fmt(f(x0 - h))));
        }
        s.push('\n');
    }
    // Richardson-style: use a small step that avoids catastrophic cancellation.
    let h = 1e-7 * x0.abs().max(1.0);
    let (r, l) = (f(x0 + h), f(x0 - h));
    let agree = (r - l).abs() < 1e-4 * r.abs().max(1.0) || (r.is_infinite() && r == l);
    match dir.as_str() {
        "left" => s.push_str(&format!("Left limit ≈ {}", fmt_sig(l, 8))),
        "right" => s.push_str(&format!("Right limit ≈ {}", fmt_sig(r, 8))),
        _ if agree => s.push_str(&format!(
            "Limit ≈ {} (left and right limits agree)",
            fmt_sig((r + l) / 2.0, 8)
        )),
        _ => s.push_str(&format!(
            "Left limit ≈ {}\nRight limit ≈ {}\nLIMIT DOES NOT EXIST (left ≠ right)",
            fmt_sig(l, 8),
            fmt_sig(r, 8)
        )),
    }
    Ok(s)
}

fn need(v: &[f64], n: usize, names: &str) -> Result<()> {
    if v.len() < n {
        bail!("need {n} values: {names}");
    }
    Ok(())
}

fn taylor(func: &str, x: f64, n: usize, approx: f64, exact: f64, series: &str) -> String {
    format!(
        "Taylor Series: {func}\n───────────────────\nSeries: {series}\nx = {}, terms = {n}\n\nTaylor approximation: {}\nExact value:          {}\nError:                {}",
        fmt(x),
        fmt(approx),
        fmt(exact),
        sci((approx - exact).abs(), 6)
    )
}

fn series(_: &Ctx, a: &Args) -> Result<String> {
    let kind = a.str("seriesType")?.trim().to_lowercase();
    let values = a.str("values")?;
    if kind == "custom" {
        let (expr, n) = values
            .rsplit_once([';', ','])
            .ok_or_else(|| anyhow::anyhow!("custom: give 'expression in n; number of terms'"))?;
        let n: usize = n
            .trim()
            .parse()
            .map_err(|_| anyhow::anyhow!("number of terms must be a whole number"))?;
        let e = Expr::parse(expr, Angle::Radians)?;
        let mut sum = 0.0;
        let mut first = Vec::new();
        for k in 1..=n.min(10_000_000) {
            let t = e.at("n", k as f64)?;
            sum += t;
            if k <= 6 {
                first.push(fmt(t));
            }
        }
        return Ok(format!(
            "Custom Series\n─────────────\nΣ {} for n = 1 to {n}\nFirst terms: {}{}\n\nPartial sum = {}",
            expr.trim(),
            first.join(" + "),
            if n > 6 { " + …" } else { "" },
            fmt(sum)
        ));
    }
    let v = numbers(&values)?;
    Ok(match kind.as_str() {
        "geometric" => {
            need(&v, 3, "first_term, common_ratio, num_terms")?;
            let (a0, r, n) = (v[0], v[1], v[2] as usize);
            let terms: Vec<String> = (0..n.min(10)).map(|i| fmt(a0 * r.powi(i as i32))).collect();
            let full: f64 = (0..n).map(|i| a0 * r.powi(i as i32)).sum();
            let inf = if r.abs() < 1.0 {
                format!(
                    "\nInfinite sum (|r|<1): S∞ = a/(1-r) = {}",
                    fmt(a0 / (1.0 - r))
                )
            } else {
                "\nSeries diverges (|r| ≥ 1)".into()
            };
            let closed = if r == 1.0 {
                a0 * n as f64
            } else {
                a0 * (1.0 - r.powi(n as i32)) / (1.0 - r)
            };
            format!(
                "Geometric Series\n────────────────\na = {}, r = {}, n = {n}\nTerms: {}{}\n\nPartial sum S({n}) = {}\nFormula: S(n) = a(1-rⁿ)/(1-r) = {}{inf}",
                fmt(a0),
                fmt(r),
                terms.join(" + "),
                if n > 10 { " + ..." } else { "" },
                fmt(full),
                fmt(closed)
            )
        }
        "harmonic" => {
            need(&v, 1, "num_terms")?;
            let n = v[0] as usize;
            let sum: f64 = (1..=n).map(|k| 1.0 / k as f64).sum();
            format!(
                "Harmonic Series\n───────────────\nH({n}) = Σ(1/k) for k=1 to {n}\n\nPartial sum = {}\nApproximation: ln({n}) + γ ≈ {}\nThe harmonic series diverges (grows without bound)",
                fmt(sum),
                fmt((n as f64).ln() + std::f64::consts::EULER_GAMMA)
            )
        }
        "p_series" => {
            need(&v, 2, "p, num_terms")?;
            let (p, n) = (v[0], v[1] as usize);
            let sum: f64 = (1..=n).map(|k| 1.0 / (k as f64).powf(p)).sum();
            let conv = if p > 1.0 {
                "CONVERGES (p > 1)"
            } else if p == 1.0 {
                "DIVERGES (harmonic)"
            } else {
                "DIVERGES (p < 1)"
            };
            let known = if p == 2.0 {
                format!(
                    "\nExact value (Basel problem): π²/6 ≈ {}",
                    fmt(std::f64::consts::PI.powi(2) / 6.0)
                )
            } else {
                String::new()
            };
            format!(
                "p-Series\n────────\nΣ(1/n^{}) for n=1 to {n}\n\nPartial sum = {}\nConvergence: {conv}{known}",
                fmt(p),
                fmt(sum)
            )
        }
        "taylor_sin" | "taylor_cos" | "taylor_exp" | "taylor_ln" => {
            need(&v, 2, "x, num_terms")?;
            let (x, n) = (v[0], (v[1] as usize).min(170));
            let f = |k: usize| factorial(k as f64).unwrap_or(f64::INFINITY);
            match kind.as_str() {
                "taylor_sin" => {
                    let sum: f64 = (0..n)
                        .map(|k| (-1f64).powi(k as i32) * x.powi(2 * k as i32 + 1) / f(2 * k + 1))
                        .sum();
                    taylor("sin(x)", x, n, sum, x.sin(), "x - x³/3! + x⁵/5! - ...")
                }
                "taylor_cos" => {
                    let sum: f64 = (0..n)
                        .map(|k| (-1f64).powi(k as i32) * x.powi(2 * k as i32) / f(2 * k))
                        .sum();
                    taylor("cos(x)", x, n, sum, x.cos(), "1 - x²/2! + x⁴/4! - ...")
                }
                "taylor_exp" => {
                    let sum: f64 = (0..n).map(|k| x.powi(k as i32) / f(k)).sum();
                    taylor("e^x", x, n, sum, x.exp(), "1 + x + x²/2! + x³/3! + ...")
                }
                _ => {
                    if x <= -1.0 || x > 1.0 {
                        bail!("the Taylor series for ln(1+x) converges only for -1 < x ≤ 1");
                    }
                    let sum: f64 = (1..=n)
                        .map(|k| (-1f64).powi(k as i32 + 1) * x.powi(k as i32) / k as f64)
                        .sum();
                    taylor("ln(1+x)", x, n, sum, x.ln_1p(), "x - x²/2 + x³/3 - ...")
                }
            }
        }
        _ => bail!(
            "unknown series type; use geometric, harmonic, p_series, taylor_sin, taylor_cos, taylor_exp, taylor_ln or custom"
        ),
    })
}

type Matrix = Vec<Vec<f64>>;

fn parse_matrix(s: &str) -> Result<Matrix> {
    // Also accept JSON: [[1,2],[3,4]]
    if let Ok(serde_json::Value::Array(rows)) = serde_json::from_str::<serde_json::Value>(s.trim())
    {
        let m: Matrix = rows
            .iter()
            .map(|r| {
                r.as_array()
                    .map(|r| r.iter().filter_map(serde_json::Value::as_f64).collect())
                    .unwrap_or_default()
            })
            .collect();
        return check_rect(m);
    }
    let m: Matrix = s
        .trim()
        .trim_matches(['[', ']'])
        .split(';')
        .map(numbers)
        .collect::<Result<_>>()?;
    check_rect(m)
}

fn check_rect(m: Matrix) -> Result<Matrix> {
    if m.is_empty() || m[0].is_empty() {
        bail!("empty matrix");
    }
    if m.iter().any(|r| r.len() != m[0].len()) {
        bail!("all rows must have the same number of values");
    }
    Ok(m)
}

fn fmt_matrix(m: &Matrix) -> String {
    m.iter()
        .map(|r| {
            format!(
                "  [{}]",
                r.iter()
                    .map(|v| format!("{:>10}", fmt(*v)))
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn dims(m: &Matrix) -> String {
    format!("{}×{}", m.len(), m[0].len())
}

/// Determinant by LU decomposition with partial pivoting.
fn determinant(m: &Matrix) -> f64 {
    let n = m.len();
    let mut a = m.clone();
    let mut det = 1.0;
    for i in 0..n {
        let p = (i..n)
            .max_by(|&x, &y| a[x][i].abs().total_cmp(&a[y][i].abs()))
            .unwrap_or(i);
        if a[p][i].abs() < 1e-300 {
            return 0.0;
        }
        if p != i {
            a.swap(p, i);
            det = -det;
        }
        det *= a[i][i];
        for k in i + 1..n {
            let f = a[k][i] / a[i][i];
            for j in i..n {
                a[k][j] -= f * a[i][j];
            }
        }
    }
    det
}

/// Gauss-Jordan inverse, or None if singular.
fn inverse(m: &Matrix) -> Option<Matrix> {
    let n = m.len();
    let mut a: Matrix = m
        .iter()
        .enumerate()
        .map(|(i, r)| {
            r.iter()
                .copied()
                .chain((0..n).map(|j| if i == j { 1.0 } else { 0.0 }))
                .collect()
        })
        .collect();
    for i in 0..n {
        let p = (i..n).max_by(|&x, &y| a[x][i].abs().total_cmp(&a[y][i].abs()))?;
        if a[p][i].abs() < 1e-12 {
            return None;
        }
        a.swap(p, i);
        let d = a[i][i];
        a[i].iter_mut().for_each(|v| *v /= d);
        for k in 0..n {
            if k != i {
                let f = a[k][i];
                for j in 0..2 * n {
                    a[k][j] -= f * a[i][j];
                }
            }
        }
    }
    Some(
        a.into_iter()
            .map(|r| {
                r[n..]
                    .iter()
                    .map(|v| if v.abs() < 1e-13 { 0.0 } else { *v })
                    .collect()
            })
            .collect(),
    )
}

fn multiply(a: &Matrix, b: &Matrix) -> Matrix {
    (0..a.len())
        .map(|i| {
            (0..b[0].len())
                .map(|j| (0..b.len()).map(|k| a[i][k] * b[k][j]).sum())
                .collect()
        })
        .collect()
}

fn transpose(m: &Matrix) -> Matrix {
    (0..m[0].len())
        .map(|j| m.iter().map(|r| r[j]).collect())
        .collect()
}

/// Real eigenvalues of a symmetric matrix by Jacobi rotation; general matrices via QR iteration
/// (real parts, with complex pairs reported from 2×2 blocks).
fn eigenvalues(m: &Matrix) -> Vec<(f64, f64)> {
    let n = m.len();
    if n == 2 {
        let (tr, det) = (m[0][0] + m[1][1], determinant(m));
        let disc = tr * tr - 4.0 * det;
        return if disc >= 0.0 {
            vec![
                ((tr + disc.sqrt()) / 2.0, 0.0),
                ((tr - disc.sqrt()) / 2.0, 0.0),
            ]
        } else {
            vec![
                (tr / 2.0, (-disc).sqrt() / 2.0),
                (tr / 2.0, -(-disc).sqrt() / 2.0),
            ]
        };
    }
    // Unshifted QR iterations on a Hessenberg-free copy (fine for small matrices).
    let mut a = m.clone();
    for _ in 0..500 {
        let (q, r) = qr(&a);
        a = multiply(&r, &q);
    }
    let mut out = Vec::new();
    let mut i = 0;
    while i < n {
        if i + 1 < n && a[i + 1][i].abs() > 1e-8 {
            let block = vec![
                vec![a[i][i], a[i][i + 1]],
                vec![a[i + 1][i], a[i + 1][i + 1]],
            ];
            out.extend(eigenvalues(&block));
            i += 2;
        } else {
            out.push((a[i][i], 0.0));
            i += 1;
        }
    }
    out
}

fn qr(a: &Matrix) -> (Matrix, Matrix) {
    let n = a.len();
    let mut q = vec![vec![0.0; n]; n];
    let mut r = vec![vec![0.0; n]; n];
    for j in 0..n {
        let mut v: Vec<f64> = (0..n).map(|i| a[i][j]).collect();
        for k in 0..j {
            let d: f64 = (0..n).map(|i| q[i][k] * a[i][j]).sum();
            r[k][j] = d;
            for i in 0..n {
                v[i] -= d * q[i][k];
            }
        }
        let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        r[j][j] = norm;
        for i in 0..n {
            q[i][j] = if norm > 1e-300 { v[i] / norm } else { 0.0 };
        }
    }
    (q, r)
}

fn solve(aug: &Matrix) -> Result<Vec<f64>> {
    let n = aug.len();
    if aug[0].len() != n + 1 {
        bail!("for 'solve' give the augmented matrix [A|b]: n rows of n+1 values");
    }
    let mut m = aug.clone();
    for i in 0..n {
        let p = (i..n)
            .max_by(|&x, &y| m[x][i].abs().total_cmp(&m[y][i].abs()))
            .unwrap_or(i);
        m.swap(i, p);
        if m[i][i].abs() < 1e-12 {
            bail!("the system has no unique solution (singular matrix)");
        }
        for k in i + 1..n {
            let f = m[k][i] / m[i][i];
            for j in i..=n {
                m[k][j] -= f * m[i][j];
            }
        }
    }
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        x[i] = (m[i][n] - (i + 1..n).map(|j| m[i][j] * x[j]).sum::<f64>()) / m[i][i];
    }
    Ok(x)
}

fn matrix(_: &Ctx, a: &Args) -> Result<String> {
    let op = a.str("operation")?.trim().to_lowercase();
    let s = a.str("matrixStr")?;
    let titled = |t: &str, m: &Matrix, body: String| {
        format!(
            "{t}\n{}\nA ({}) =\n{}\n\n{body}",
            "─".repeat(t.chars().count()),
            dims(m),
            fmt_matrix(m)
        )
    };
    Ok(match op.as_str() {
        "determinant" | "det" => {
            let m = parse_matrix(&s)?;
            if m.len() != m[0].len() {
                bail!("the determinant needs a square matrix");
            }
            titled(
                "Determinant",
                &m,
                format!("det(A) = {}", fmt(determinant(&m))),
            )
        }
        "transpose" => {
            let m = parse_matrix(&s)?;
            titled(
                "Transpose",
                &m,
                format!("Aᵀ =\n{}", fmt_matrix(&transpose(&m))),
            )
        }
        "inverse" => {
            let m = parse_matrix(&s)?;
            if m.len() != m[0].len() {
                bail!("the inverse needs a square matrix");
            }
            match inverse(&m) {
                Some(inv) => titled(
                    "Inverse",
                    &m,
                    format!(
                        "det = {}\n\nA⁻¹ =\n{}",
                        fmt(determinant(&m)),
                        fmt_matrix(&inv)
                    ),
                ),
                None => titled(
                    "Inverse",
                    &m,
                    "Matrix is singular (det = 0): no inverse exists.".into(),
                ),
            }
        }
        "multiply" => {
            let (x, y) = s
                .split_once('|')
                .ok_or_else(|| anyhow::anyhow!("separate the two matrices with '|'"))?;
            let (ma, mb) = (parse_matrix(x)?, parse_matrix(y)?);
            if ma[0].len() != mb.len() {
                bail!(
                    "incompatible dimensions: A is {} but B is {}",
                    dims(&ma),
                    dims(&mb)
                );
            }
            format!(
                "Matrix Multiplication\n─────────────────────\nA ({}) =\n{}\n\nB ({}) =\n{}\n\nA × B =\n{}",
                dims(&ma),
                fmt_matrix(&ma),
                dims(&mb),
                fmt_matrix(&mb),
                fmt_matrix(&multiply(&ma, &mb))
            )
        }
        "eigenvalues" | "eigen" => {
            let m = parse_matrix(&s)?;
            if m.len() != m[0].len() {
                bail!("eigenvalues need a square matrix");
            }
            let ev = eigenvalues(&m);
            let mut body = String::new();
            if m.len() == 2 {
                let tr = m[0][0] + m[1][1];
                let det = determinant(&m);
                body.push_str(&format!(
                    "Characteristic equation: λ² - {}λ + {} = 0\nTrace = {}, Det = {}, Discriminant = {}\n\n",
                    fmt(tr),
                    fmt(det),
                    fmt(tr),
                    fmt(det),
                    fmt(tr * tr - 4.0 * det)
                ));
            }
            for (i, (re, im)) in ev.iter().enumerate() {
                let v = if im.abs() < 1e-10 {
                    fmt_sig(*re, 10)
                } else {
                    format!(
                        "{} {} {}i",
                        fmt_sig(*re, 10),
                        if *im < 0.0 { "-" } else { "+" },
                        fmt_sig(im.abs(), 10)
                    )
                };
                body.push_str(&format!("λ{} = {v}\n", i + 1));
            }
            titled("Eigenvalues", &m, body.trim_end().to_string())
        }
        "solve" => {
            let m = parse_matrix(&s)?;
            let x = solve(&m)?;
            let mut out = format!(
                "Linear System Solution (Gaussian Elimination)\n──────────────────────────────────────────────\nAugmented matrix [A|b]:\n{}\n\nSolution:\n",
                fmt_matrix(&m)
            );
            for (i, v) in x.iter().enumerate() {
                out.push_str(&format!("  x{} = {}\n", i + 1, fmt(*v)));
            }
            out
        }
        _ => bail!(
            "unknown operation; use determinant, inverse, multiply, transpose, eigenvalues or solve"
        ),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn run(f: fn(&Ctx, &Args) -> Result<String>, v: serde_json::Value) -> String {
        f(&Ctx::test(), &Args::of(v)).unwrap()
    }

    #[test]
    fn calculus() {
        assert!(run(derivative, json!({"expression": "sin(x)", "atX": 0})).contains("f'(0) ≈ 1\n"));
        assert!(
            run(
                derivative,
                json!({"expression": "x^3", "atX": 2, "order": 2})
            )
            .contains("≈ 12")
        );
        assert!(
            run(integral, json!({"expression": "x^2", "a": 0, "b": 3}))
                .contains("Simpson's rule): 9\n")
        );
        assert!(
            run(
                limit,
                json!({"expression": "sin(x)/x", "approachValue": "0"})
            )
            .contains("Limit ≈ 1 ")
        );
        assert!(
            run(limit, json!({"expression": "1/x", "approachValue": "0"}))
                .contains("DOES NOT EXIST")
        );
        assert!(
            run(
                limit,
                json!({"expression": "(1+1/x)^x", "approachValue": "inf"})
            )
            .contains("2.718")
        );
        assert!(
            run(
                series,
                json!({"seriesType": "geometric", "values": "1, 0.5, 10"})
            )
            .contains("S∞ = a/(1-r) = 2")
        );
        assert!(
            run(
                series,
                json!({"seriesType": "custom", "values": "1/n^2; 1000"})
            )
            .contains("1.6439")
        );
    }

    #[test]
    fn matrices() {
        assert!(
            run(
                matrix,
                json!({"operation": "determinant", "matrixStr": "1,2;3,4"})
            )
            .contains("det(A) = -2")
        );
        assert!(
            run(
                matrix,
                json!({"operation": "determinant", "matrixStr": "[[2,0,0],[0,3,0],[0,0,4]]"})
            )
            .contains("det(A) = 24")
        );
        let s = run(
            matrix,
            json!({"operation": "solve", "matrixStr": "2,1,5;1,3,10"}),
        );
        assert!(s.contains("x1 = 1\n") && s.contains("x2 = 3\n"), "{s}");
        let e = run(
            matrix,
            json!({"operation": "eigenvalues", "matrixStr": "2,0,0;0,3,4;0,4,9"}),
        );
        assert!(
            e.contains("= 11") && e.contains("= 2") && e.contains("= 1"),
            "{e}"
        );
        assert!(
            run(
                matrix,
                json!({"operation": "inverse", "matrixStr": "4,7;2,6"})
            )
            .contains("0.6")
        );
        assert!(
            run(
                matrix,
                json!({"operation": "multiply", "matrixStr": "1,2;3,4|5,6;7,8"})
            )
            .contains("19")
        );
    }
}
