//! The list of all tools.

use std::sync::OnceLock;

use anyhow::Result;

use super::{Access, Args, Ctx, Tool, Ty, domains, req, select};

/// Meta tool: lets the model discover tools that weren't sent with the message.
pub const FIND_TOOLS: &str = "find_tools";

pub fn all() -> &'static [Tool] {
    static ALL: OnceLock<Vec<Tool>> = OnceLock::new();
    ALL.get_or_init(|| {
        let mut v = domains::all();
        v.push(super::extract::tool());
        v.push(Tool {
            name: FIND_TOOLS,
            group: "meta",
            description: "Search rustAI's built-in tools (math, science, finance, web, files, documents, data, coding, running programs…). \
                          Call this when none of your current tools fit; the tools it finds become callable.",
            keywords: "tool tools capability function",
            params: vec![req("query", Ty::Str, "What you need to do, e.g. 'loan payment' or 'read a word document'")],
            access: Access::Pure,
            run: find_tools,
        });
        v
    })
}

/// Look a tool up by name, tolerating case and '-' for '_'.
pub fn get(name: &str) -> Option<&'static Tool> {
    let n = name.trim().to_lowercase().replace('-', "_");
    let n = n.strip_prefix("functions.").unwrap_or(&n);
    all().iter().find(|t| t.name == n)
}

fn find_tools(_: &Ctx, a: &Args) -> Result<String> {
    let q = a.str("query")?;
    let found = select::select(&q, 8);
    if found.is_empty() {
        return Ok(format!(
            "No tools match '{q}'. Tool groups: {}. Try other words, or answer without tools.",
            groups().join(", ")
        ));
    }
    let mut s = String::from("These tools are now available to call:\n");
    for t in found {
        s.push_str(&format!("- {} — {}\n", t.name, t.description));
    }
    Ok(s)
}

pub fn groups() -> Vec<&'static str> {
    let mut g: Vec<&str> = all()
        .iter()
        .map(|t| t.group)
        .filter(|g| *g != "meta")
        .collect();
    g.sort();
    g.dedup();
    g
}
