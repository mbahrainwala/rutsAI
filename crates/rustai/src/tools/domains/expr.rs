//! Safe math expression parser/evaluator shared by the math, calculus and probability tools.
//!
//! Grammar (lowest to highest precedence):
//! ```text
//! expr    := term (('+'|'-') term)*
//! term    := unary (('*'|'/'|'%'|implicit) unary)*
//! unary   := ('-'|'+') unary | power
//! power   := postfix ('^' unary)?          right-associative; -2^2 = -4
//! postfix := primary '!'*
//! primary := number | '(' expr ')' | ident '(' args ')' | ident
//! ```
//! Implicit multiplication is accepted: `3x^2`, `2pi`, `2(x+1)`, `(x+1)(x-1)`.

use std::collections::HashMap;

use anyhow::{Result, anyhow, bail};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Angle {
    Degrees,
    Radians,
}

#[derive(Debug, Clone)]
enum Node {
    Num(f64),
    Var(String),
    Neg(Box<Node>),
    Bin(char, Box<Node>, Box<Node>),
    Fact(Box<Node>),
    Call(String, Vec<Node>),
}

#[derive(Debug, Clone)]
pub struct Expr {
    root: Node,
    angle: Angle,
}

struct Parser<'a> {
    s: &'a [u8],
    src: &'a str,
    pos: usize,
}

impl Expr {
    pub fn parse(input: &str, angle: Angle) -> Result<Self> {
        let cleaned = normalize(input);
        let mut p = Parser {
            s: cleaned.as_bytes(),
            src: &cleaned,
            pos: 0,
        };
        let root = p.expr()?;
        p.skip_ws();
        if p.pos < p.s.len() {
            bail!(
                "unexpected '{}' at position {} in '{}'",
                cleaned[p.pos..].chars().next().unwrap_or(' '),
                p.pos + 1,
                input.trim()
            );
        }
        Ok(Self { root, angle })
    }

    /// Evaluate with no variables (constants pi, e, inf, and `ans` if given).
    pub fn eval(&self, ans: Option<f64>) -> Result<f64> {
        let mut vars = HashMap::new();
        if let Some(a) = ans.filter(|a| !a.is_nan()) {
            vars.insert("ans".to_string(), a);
        }
        self.eval_with(&vars)
    }

    pub fn eval_with(&self, vars: &HashMap<String, f64>) -> Result<f64> {
        eval(&self.root, vars, self.angle)
    }

    /// Evaluate as a function of one variable.
    pub fn at(&self, var: &str, x: f64) -> Result<f64> {
        let mut vars = HashMap::new();
        vars.insert(var.to_string(), x);
        self.eval_with(&vars)
    }

    /// Variable names used (other than constants and functions).
    pub fn variables(&self) -> Vec<String> {
        fn walk(n: &Node, out: &mut Vec<String>) {
            match n {
                Node::Var(v) if constant(v).is_none() && !out.contains(v) => out.push(v.clone()),
                Node::Neg(a) | Node::Fact(a) => walk(a, out),
                Node::Bin(_, a, b) => {
                    walk(a, out);
                    walk(b, out);
                }
                Node::Call(_, args) => args.iter().for_each(|a| walk(a, out)),
                _ => {}
            }
        }
        let mut v = Vec::new();
        walk(&self.root, &mut v);
        v
    }
}

/// Evaluate a constant expression in degrees mode (the calculator's convention).
pub fn calc(input: &str) -> Result<f64> {
    Expr::parse(input, Angle::Degrees)?.eval(None)
}

fn normalize(s: &str) -> String {
    s.trim()
        .replace("**", "^")
        .replace(['×', '·', '∙'], "*")
        .replace('÷', "/")
        .replace('−', "-")
        .replace('π', "pi")
        .replace('√', "sqrt")
        .replace("Math.", "")
}

impl Parser<'_> {
    fn skip_ws(&mut self) {
        while self.pos < self.s.len() && self.s[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.s.get(self.pos).copied()
    }

    fn expr(&mut self) -> Result<Node> {
        let mut left = self.term()?;
        while let Some(c @ (b'+' | b'-')) = self.peek() {
            self.pos += 1;
            let right = self.term()?;
            left = Node::Bin(c as char, Box::new(left), Box::new(right));
        }
        Ok(left)
    }

    fn term(&mut self) -> Result<Node> {
        let mut left = self.unary()?;
        loop {
            match self.peek() {
                Some(c @ (b'*' | b'/' | b'%')) => {
                    self.pos += 1;
                    let right = self.unary()?;
                    left = Node::Bin(c as char, Box::new(left), Box::new(right));
                }
                // Implicit multiplication: a number/identifier/paren directly follows.
                Some(c)
                    if c == b'(' || c.is_ascii_alphabetic() || c.is_ascii_digit() || c == b'.' =>
                {
                    let right = self.unary()?;
                    left = Node::Bin('*', Box::new(left), Box::new(right));
                }
                _ => break,
            }
        }
        Ok(left)
    }

    fn unary(&mut self) -> Result<Node> {
        match self.peek() {
            Some(b'-') => {
                self.pos += 1;
                Ok(Node::Neg(Box::new(self.unary()?)))
            }
            Some(b'+') => {
                self.pos += 1;
                self.unary()
            }
            _ => self.power(),
        }
    }

    fn power(&mut self) -> Result<Node> {
        let base = self.postfix()?;
        if self.peek() == Some(b'^') {
            self.pos += 1;
            let exp = self.unary()?; // right-associative, allows 2^-1
            return Ok(Node::Bin('^', Box::new(base), Box::new(exp)));
        }
        Ok(base)
    }

    fn postfix(&mut self) -> Result<Node> {
        let mut v = self.primary()?;
        while self.s.get(self.pos) == Some(&b'!') {
            self.pos += 1;
            v = Node::Fact(Box::new(v));
        }
        Ok(v)
    }

    fn primary(&mut self) -> Result<Node> {
        match self.peek() {
            Some(b'(') | Some(b'[') => {
                let close = if self.s[self.pos] == b'(' { b')' } else { b']' };
                self.pos += 1;
                let e = self.expr()?;
                if self.peek() != Some(close) {
                    bail!("missing closing parenthesis");
                }
                self.pos += 1;
                Ok(e)
            }
            Some(c) if c.is_ascii_alphabetic() || c == b'_' => {
                let start = self.pos;
                while self.pos < self.s.len()
                    && (self.s[self.pos].is_ascii_alphanumeric() || self.s[self.pos] == b'_')
                {
                    self.pos += 1;
                }
                let name = self.src[start..self.pos].to_lowercase();
                if self.peek() == Some(b'(') {
                    self.pos += 1;
                    let mut args = Vec::new();
                    if self.peek() != Some(b')') {
                        args.push(self.expr()?);
                        while self.peek() == Some(b',') {
                            self.pos += 1;
                            args.push(self.expr()?);
                        }
                    }
                    if self.peek() != Some(b')') {
                        bail!("missing closing parenthesis for {name}()");
                    }
                    self.pos += 1;
                    return Ok(Node::Call(name, args));
                }
                if FUNCS.contains(&name.as_str()) && constant(&name).is_none() {
                    // "sin x", "sqrt 16": function applied to the next factor.
                    let arg = self.power()?;
                    return Ok(Node::Call(name, vec![arg]));
                }
                Ok(Node::Var(name))
            }
            Some(c) if c.is_ascii_digit() || c == b'.' => {
                let start = self.pos;
                while self.pos < self.s.len()
                    && (self.s[self.pos].is_ascii_digit() || self.s[self.pos] == b'.')
                {
                    self.pos += 1;
                }
                // Exponent: 1e5, 2.5E-3 (but not "2e" followed by a variable like "2ex").
                if self.pos < self.s.len() && (self.s[self.pos] == b'e' || self.s[self.pos] == b'E')
                {
                    let mut p = self.pos + 1;
                    if p < self.s.len() && (self.s[p] == b'+' || self.s[p] == b'-') {
                        p += 1;
                    }
                    if p < self.s.len() && self.s[p].is_ascii_digit() {
                        while p < self.s.len() && self.s[p].is_ascii_digit() {
                            p += 1;
                        }
                        self.pos = p;
                    }
                }
                let t = &self.src[start..self.pos];
                t.parse::<f64>()
                    .map(Node::Num)
                    .map_err(|_| anyhow!("invalid number '{t}'"))
            }
            Some(c) => bail!("unexpected '{}' at position {}", c as char, self.pos + 1),
            None => bail!("expression ended unexpectedly"),
        }
    }
}

const FUNCS: &[&str] = &[
    "sqrt",
    "cbrt",
    "pow",
    "abs",
    "sign",
    "signum",
    "ceil",
    "floor",
    "round",
    "trunc",
    "sin",
    "cos",
    "tan",
    "asin",
    "acos",
    "atan",
    "atan2",
    "sec",
    "csc",
    "cot",
    "sinh",
    "cosh",
    "tanh",
    "asinh",
    "acosh",
    "atanh",
    "ln",
    "log",
    "log10",
    "log2",
    "logn",
    "exp",
    "factorial",
    "fact",
    "min",
    "max",
    "mod",
    "gcd",
    "lcm",
    "ncr",
    "npr",
    "choose",
    "hypot",
    "deg",
    "rad",
    "gamma",
];

fn constant(name: &str) -> Option<f64> {
    match name {
        "pi" => Some(std::f64::consts::PI),
        "e" => Some(std::f64::consts::E),
        "tau" => Some(std::f64::consts::TAU),
        "phi" => Some(std::f64::consts::GOLDEN_RATIO),
        "inf" | "infinity" => Some(f64::INFINITY),
        _ => None,
    }
}

fn eval(n: &Node, vars: &HashMap<String, f64>, angle: Angle) -> Result<f64> {
    Ok(match n {
        Node::Num(x) => *x,
        Node::Var(v) => match vars.get(v).copied().or_else(|| constant(v)) {
            Some(x) => x,
            None if v == "ans" => bail!("no previous result available for 'ans'"),
            None => bail!("unknown variable or constant '{v}'"),
        },
        Node::Neg(a) => -eval(a, vars, angle)?,
        Node::Fact(a) => factorial(eval(a, vars, angle)?)?,
        Node::Bin(op, a, b) => {
            let (x, y) = (eval(a, vars, angle)?, eval(b, vars, angle)?);
            match op {
                '+' => x + y,
                '-' => x - y,
                '*' => x * y,
                '/' => x / y,
                '%' => x % y,
                '^' => x.powf(y),
                _ => unreachable!(),
            }
        }
        Node::Call(f, args) => {
            let a: Vec<f64> = args
                .iter()
                .map(|a| eval(a, vars, angle))
                .collect::<Result<_>>()?;
            call(f, &a, angle)?
        }
    })
}

fn call(f: &str, a: &[f64], angle: Angle) -> Result<f64> {
    let one = || -> Result<f64> {
        if a.len() != 1 {
            bail!("{f}() expects 1 argument, got {}", a.len());
        }
        Ok(a[0])
    };
    let two = || -> Result<(f64, f64)> {
        if a.len() != 2 {
            bail!("{f}() expects 2 arguments, got {}", a.len());
        }
        Ok((a[0], a[1]))
    };
    let to_rad = |x: f64| {
        if angle == Angle::Degrees {
            x.to_radians()
        } else {
            x
        }
    };
    let from_rad = |x: f64| {
        if angle == Angle::Degrees {
            x.to_degrees()
        } else {
            x
        }
    };
    Ok(match f {
        "sqrt" => one()?.sqrt(),
        "cbrt" => one()?.cbrt(),
        "pow" => {
            let (x, y) = two()?;
            x.powf(y)
        }
        "exp" => one()?.exp(),
        "abs" => one()?.abs(),
        "sign" | "signum" => {
            let x = one()?;
            if x == 0.0 { 0.0 } else { x.signum() }
        }
        "ceil" => one()?.ceil(),
        "floor" => one()?.floor(),
        "round" => {
            if a.len() == 2 {
                let p = 10f64.powf(a[1]);
                (a[0] * p).round() / p
            } else {
                // Java Math.round: half up.
                (one()? + 0.5).floor()
            }
        }
        "trunc" => one()?.trunc(),
        "sin" => clean_trig(to_rad(one()?).sin()),
        "cos" => clean_trig(to_rad(one()?).cos()),
        "tan" => {
            let r = to_rad(one()?);
            if r.cos().abs() < 1e-15 {
                f64::INFINITY
            } else {
                clean_trig(r.tan())
            }
        }
        "sec" => 1.0 / to_rad(one()?).cos(),
        "csc" => 1.0 / to_rad(one()?).sin(),
        "cot" => 1.0 / to_rad(one()?).tan(),
        "asin" => from_rad(one()?.asin()),
        "acos" => from_rad(one()?.acos()),
        "atan" => from_rad(one()?.atan()),
        "atan2" => {
            let (y, x) = two()?;
            from_rad(y.atan2(x))
        }
        "sinh" => one()?.sinh(),
        "cosh" => one()?.cosh(),
        "tanh" => one()?.tanh(),
        "asinh" => one()?.asinh(),
        "acosh" => one()?.acosh(),
        "atanh" => one()?.atanh(),
        "ln" => one()?.ln(),
        "log" | "log10" => {
            if a.len() == 2 {
                a[1].ln() / a[0].ln()
            } else {
                one()?.log10()
            }
        }
        "log2" => one()?.log2(),
        "logn" => {
            let (b, x) = two()?;
            x.ln() / b.ln()
        }
        "factorial" | "fact" => factorial(one()?)?,
        "gamma" => gamma(one()?),
        "min" if !a.is_empty() => a.iter().copied().fold(f64::INFINITY, f64::min),
        "max" if !a.is_empty() => a.iter().copied().fold(f64::NEG_INFINITY, f64::max),
        "mod" => {
            let (x, y) = two()?;
            x.rem_euclid(y)
        }
        "hypot" => {
            let (x, y) = two()?;
            x.hypot(y)
        }
        "gcd" => {
            let (x, y) = two()?;
            gcd(x.abs() as u64, y.abs() as u64) as f64
        }
        "lcm" => {
            let (x, y) = two()?;
            let (x, y) = (x.abs() as u64, y.abs() as u64);
            if x == 0 || y == 0 {
                0.0
            } else {
                (x / gcd(x, y) * y) as f64
            }
        }
        "ncr" | "choose" => {
            let (n, r) = two()?;
            combinations(n, r)
        }
        "npr" => {
            let (n, r) = two()?;
            factorial(n)? / factorial(n - r)?
        }
        "deg" => one()?.to_degrees(),
        "rad" => one()?.to_radians(),
        _ => bail!("unknown function '{f}'"),
    })
}

/// sin(180°) should be 0, not 1.2e-16.
fn clean_trig(x: f64) -> f64 {
    if x.abs() < 1e-15 { 0.0 } else { x }
}

pub fn gcd(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

pub fn combinations(n: f64, r: f64) -> f64 {
    if r < 0.0 || r > n {
        return 0.0;
    }
    let r = r.min(n - r);
    let mut c = 1.0;
    for i in 0..r as u64 {
        c = c * (n - i as f64) / (i as f64 + 1.0);
    }
    c.round()
}

/// Exact product for integers up to 170, Gamma(x+1) otherwise.
pub fn factorial(x: f64) -> Result<f64> {
    if x.is_nan() {
        return Ok(f64::NAN);
    }
    if x == x.floor() && x < 0.0 {
        bail!("factorial is undefined for negative integers");
    }
    if x == x.floor() && x <= 170.0 {
        return Ok((2..=x as u64).fold(1.0, |acc, i| acc * i as f64));
    }
    Ok(gamma(x + 1.0))
}

/// Lanczos approximation (g = 7, n = 9).
pub fn gamma(x: f64) -> f64 {
    const L: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    if x < 0.5 {
        return std::f64::consts::PI / ((std::f64::consts::PI * x).sin() * gamma(1.0 - x));
    }
    let x = x - 1.0;
    let mut a = L[0];
    let t = x + 7.5;
    for (i, l) in L.iter().enumerate().skip(1) {
        a += l / (x + i as f64);
    }
    (2.0 * std::f64::consts::PI).sqrt() * t.powf(x + 0.5) * (-t).exp() * a
}

#[cfg(test)]
mod tests {
    use super::*;

    fn c(s: &str) -> f64 {
        calc(s).unwrap()
    }

    #[test]
    fn arithmetic() {
        assert_eq!(c("2 + 3 * 4"), 14.0);
        assert_eq!(c("2 ^ 10"), 1024.0);
        assert_eq!(c("2^3^2"), 512.0);
        assert_eq!(c("-2^2"), -4.0);
        assert_eq!(c("2^-1"), 0.5);
        assert_eq!(c("5!"), 120.0);
        assert_eq!(c("10 % 3"), 1.0);
        assert_eq!(c("2 ** 3"), 8.0);
        assert_eq!(c("1.5e3 + 1"), 1501.0);
        assert_eq!(c("2(3+4)"), 14.0);
        assert_eq!(c("(1+1)(2+2)"), 8.0);
        assert!((c("2pi") - std::f64::consts::TAU).abs() < 1e-12);
    }

    #[test]
    fn functions() {
        assert_eq!(c("sqrt(144)"), 12.0);
        assert_eq!(c("sin(90)"), 1.0);
        assert_eq!(c("sin(180)"), 0.0);
        assert!((c("cos(60)") - 0.5).abs() < 1e-12);
        assert_eq!(c("log(1000)"), 3.0);
        assert_eq!(c("logn(2, 8)"), 3.0);
        assert!((c("ln(e)") - 1.0).abs() < 1e-12);
        assert_eq!(c("max(3, 9, 4)"), 9.0);
        assert_eq!(c("nCr(5, 2)"), 10.0);
        assert_eq!(c("round(2.5)"), 3.0);
        assert!((c("0.5!") - 0.886_226_925_452_758).abs() < 1e-9);
        assert!(calc("foo(2)").is_err());
        assert!(calc("2 +").is_err());
        assert!(calc("(2").is_err());
    }

    #[test]
    fn variables_and_radians() {
        let e = Expr::parse("3x^2 - 2x + 1", Angle::Radians).unwrap();
        assert_eq!(e.at("x", 2.0).unwrap(), 9.0);
        assert_eq!(e.variables(), vec!["x"]);
        let s = Expr::parse("sin(x)", Angle::Radians).unwrap();
        assert!((s.at("x", std::f64::consts::FRAC_PI_2).unwrap() - 1.0).abs() < 1e-12);
        let ex = Expr::parse("e^x", Angle::Radians).unwrap();
        assert!((ex.at("x", 1.0).unwrap() - std::f64::consts::E).abs() < 1e-12);
        assert!(
            Expr::parse("ans + 1", Angle::Degrees)
                .unwrap()
                .eval(Some(41.0))
                .unwrap()
                == 42.0
        );
    }
}
