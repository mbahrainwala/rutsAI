//! Built-in tools the model can call to offload work: exact math, science formulas, web lookups,
//! file/document reading, data conversion and more (a native port of the old Java MCP server).
//!
//! * [`Tool`] describes one function: its JSON-schema parameters and a plain Rust handler.
//! * [`catalog`] lists all of them; [`select`] picks the few relevant to a message, because
//!   every tool definition sent to the model costs prompt tokens (and prefill time).
//! * [`parse`] finds tool calls in model output, in the formats common chat templates use.
//! * [`agent`] runs the generate → call tools → generate loop.
//! * [`policy`] limits what the model may touch: files, writes, private network addresses.

pub mod agent;
pub mod args;
pub mod catalog;
pub mod extract;
pub mod net;
pub mod parse;
pub mod policy;
pub mod select;
pub mod slips;

mod domains;

use std::sync::{Arc, Mutex};

use anyhow::Result;
use serde_json::{Value, json};

pub use args::Args;
pub use policy::{Policy, Scope};

/// What a tool can reach. Used by the policy to allow or refuse it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Access {
    /// Pure computation.
    Pure,
    /// Makes outbound network requests.
    Network,
    /// Reads local files (restricted to allowed folders).
    ReadFiles,
    /// Writes local files (restricted to the output folder).
    WriteFiles,
    /// Runs programs (allowlisted build tools and interpreters) in the project folder.
    Execute,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ty {
    Str,
    Num,
    Int,
    Bool,
}

impl Ty {
    fn json(self) -> &'static str {
        match self {
            Ty::Str => "string",
            Ty::Num => "number",
            Ty::Int => "integer",
            Ty::Bool => "boolean",
        }
    }
}

#[derive(Debug, Clone)]
pub struct Param {
    pub name: &'static str,
    pub ty: Ty,
    pub description: &'static str,
    pub required: bool,
    /// Allowed values, if the parameter is an enumeration.
    pub choices: &'static [&'static str],
}

/// A required parameter.
pub const fn req(name: &'static str, ty: Ty, description: &'static str) -> Param {
    Param {
        name,
        ty,
        description,
        required: true,
        choices: &[],
    }
}

/// An optional parameter.
pub const fn opt(name: &'static str, ty: Ty, description: &'static str) -> Param {
    Param {
        name,
        ty,
        description,
        required: false,
        choices: &[],
    }
}

impl Param {
    /// Restrict to a fixed set of values (also shown to the model).
    pub const fn one_of(mut self, choices: &'static [&'static str]) -> Self {
        self.choices = choices;
        self
    }
}

pub type Handler = fn(&Ctx, &Args) -> Result<String>;

pub struct Tool {
    pub name: &'static str,
    /// Category, for `find_tools` listings ("math", "physics", "web", …).
    pub group: &'static str,
    pub description: &'static str,
    /// Extra search words for tool selection (synonyms, typical question words).
    pub keywords: &'static str,
    pub params: Vec<Param>,
    pub access: Access,
    pub run: Handler,
}

impl Tool {
    /// OpenAI-style function definition, as chat templates expect in `tools`.
    pub fn definition(&self) -> Value {
        let mut props = serde_json::Map::new();
        let mut required = Vec::new();
        for p in &self.params {
            let mut prop = json!({ "type": p.ty.json(), "description": p.description });
            if !p.choices.is_empty() {
                prop["enum"] = json!(p.choices);
            }
            props.insert(p.name.into(), prop);
            if p.required {
                required.push(p.name);
            }
        }
        json!({
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": { "type": "object", "properties": props, "required": required },
            }
        })
    }
}

/// Shared by all requests: policy, HTTP client, calculator memory.
pub struct Toolkit {
    pub policy: Policy,
    pub http: Arc<net::Http>,
    last_result: Arc<Mutex<f64>>,
    pub data_dir: std::path::PathBuf,
}

impl Toolkit {
    pub fn new(policy: Policy, data_dir: std::path::PathBuf) -> Self {
        let http = Arc::new(net::Http::new(policy.allow_private_network));
        Self {
            policy,
            http,
            last_result: Arc::new(Mutex::new(f64::NAN)),
            data_dir,
        }
    }

    /// Context for one request with `scope`'s permissions.
    pub fn ctx(&self, scope: Scope) -> Ctx {
        Ctx {
            policy: self.policy.clone(),
            scope,
            http: self.http.clone(),
            last_result: self.last_result.clone(),
            data_dir: self.data_dir.clone(),
        }
    }
}

/// Everything a tool handler may need.
pub struct Ctx {
    pub policy: Policy,
    /// Per-request permissions.
    pub scope: Scope,
    pub http: Arc<net::Http>,
    /// Calculator memory (`ans`), like a desk calculator.
    pub last_result: Arc<Mutex<f64>>,
    /// rustAI's data dir, for downloaded helpers (pdfium) and caches.
    pub data_dir: std::path::PathBuf,
}

impl Ctx {
    /// A path the model asked to read, checked against the policy.
    pub fn readable(&self, path: &str) -> Result<std::path::PathBuf> {
        self.policy.readable(&self.scope, path)
    }

    /// A path the model asked to write, checked against the policy.
    pub fn writable(&self, path: &str) -> Result<std::path::PathBuf> {
        if !self.scope.files {
            anyhow::bail!("this request may not write files on the server");
        }
        self.policy.writable(path)
    }

    #[cfg(test)]
    pub fn test() -> Self {
        let dir = std::env::temp_dir();
        // Tests write into the temp folder, not the folder `cargo test` runs in.
        let cfg = crate::config::ToolsConfig {
            write_dir: Some(dir.join("rustai-test-out").to_string_lossy().into_owned()),
            ..Default::default()
        };
        let policy = Policy::from_config(&cfg, &dir.join("rustai-test-data"));
        Toolkit::new(policy, dir).ctx(Scope::local())
    }
}

/// Run `tool` with `args`, enforcing the policy. Errors become text the model can read.
pub fn run(ctx: &Ctx, tool: &Tool, args: &Value) -> (bool, String) {
    if let Err(e) = ctx.policy.check(tool, &ctx.scope) {
        return (false, format!("Error: {e}"));
    }
    let args = match Args::from_value(args) {
        Ok(a) => a,
        Err(e) => return (false, format!("Error: {e}")),
    };
    if let Some(missing) = tool.params.iter().find(|p| p.required && !args.has(p.name)) {
        let required: Vec<&str> = tool
            .params
            .iter()
            .filter(|p| p.required)
            .map(|p| p.name)
            .collect();
        return (
            false,
            format!(
                "Error: missing required parameter '{}' ({} needs {}){}",
                missing.name,
                tool.name,
                required.join(", "),
                if args.is_empty() {
                    "; the call arrived with no arguments, so they may not have been valid JSON"
                } else {
                    ""
                }
            ),
        );
    }
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| (tool.run)(ctx, &args))) {
        Ok(Ok(out)) => (true, out),
        Ok(Err(e)) => (false, format!("Error: {e:#}")),
        Err(_) => (
            false,
            format!("Error: tool '{}' crashed on these arguments", tool.name),
        ),
    }
}

/// Cut `s` to at most `max` chars, saying how much was left out.
pub fn truncate(s: &str, max: usize) -> String {
    let n = s.chars().count();
    if n <= max {
        return s.to_string();
    }
    let mut out: String = s.chars().take(max).collect();
    out.push_str(&format!("\n…[truncated: {} more characters]", n - max));
    out
}

/// Format a number the way the old tools did: integers without ".0", others rounded to 15
/// significant digits, written out in full (no scientific notation).
pub fn fmt_num(x: f64) -> String {
    fmt_sig(x, 15)
}

/// `x` rounded to `sig` significant digits, plain decimal notation, trailing zeros stripped.
pub fn fmt_sig(x: f64, sig: usize) -> String {
    if x.is_nan() {
        return "NaN".into();
    }
    if x.is_infinite() {
        return if x > 0.0 {
            "Infinity".into()
        } else {
            "-Infinity".into()
        };
    }
    if x == x.trunc() && x.abs() < 9.007_199_254_740_992e15 {
        return format!("{}", x as i64);
    }
    // Scientific with sig digits, then shift the decimal point.
    let s = format!("{:.*e}", sig.saturating_sub(1), x);
    let (mant, exp) = s.split_once('e').unwrap_or((&s, "0"));
    let exp: i32 = exp.parse().unwrap_or(0);
    let neg = mant.starts_with('-');
    let digits: String = mant.chars().filter(|c| c.is_ascii_digit()).collect();
    let point = 1 + exp; // position of the decimal point within `digits`
    let mut out = if point <= 0 {
        format!("0.{}{}", "0".repeat((-point) as usize), digits)
    } else if point as usize >= digits.len() {
        format!("{}{}", digits, "0".repeat(point as usize - digits.len()))
    } else {
        format!(
            "{}.{}",
            &digits[..point as usize],
            &digits[point as usize..]
        )
    };
    if out.contains('.') {
        out = out.trim_end_matches('0').trim_end_matches('.').to_string();
    }
    if neg && out != "0" {
        format!("-{out}")
    } else {
        out
    }
}

/// Scientific notation with `d` decimals, like Java's `%.{d}e` ("1.234560e-05").
pub fn sci(x: f64, d: usize) -> String {
    let s = format!("{:.*e}", d, x);
    match s.split_once('e') {
        Some((m, e)) => {
            let (sign, digits) = e.strip_prefix('-').map(|d| ('-', d)).unwrap_or(('+', e));
            format!("{m}e{sign}{digits:0>2}")
        }
        None => s,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers() {
        assert_eq!(fmt_num(4.0), "4");
        assert_eq!(fmt_num(0.1 + 0.2), "0.3");
        assert_eq!(fmt_num(1.0 / 3.0), "0.333333333333333");
        assert_eq!(fmt_num(-2.5), "-2.5");
        assert_eq!(fmt_num(1.234e-9), "0.000000001234");
        assert_eq!(fmt_num(1e20), "100000000000000000000");
        assert_eq!(fmt_sig(2.0f64.sqrt(), 12), "1.41421356237");
        assert_eq!(sci(0.0000123456, 6), "1.234560e-05");
    }

    #[test]
    fn every_tool_is_well_formed() {
        let all = catalog::all();
        let mut names = std::collections::HashSet::new();
        for t in all {
            assert!(names.insert(t.name), "duplicate tool {}", t.name);
            assert!(
                t.name
                    .chars()
                    .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_'),
                "{}",
                t.name
            );
            assert!(!t.description.is_empty(), "{}", t.name);
            let d = t.definition();
            assert_eq!(d["function"]["name"], t.name);
        }
    }
}
