//! Choosing the server model's context window: from `--ctx`, or from a menu of the sizes the
//! server says its hardware supports for that model (GET/PUT /api/models/{id}/context).

use std::io::{BufRead, IsTerminal, Write};

use agent::ctx::{fmt_ctx, parse_ctx};
use anyhow::{Result, bail};
use serde_json::{Value, json};

use crate::client::Client;
use crate::enc;

/// `model`, or the server's default model.
fn model_id(c: &Client, model: Option<&str>) -> Result<String> {
    if let Some(m) = model.filter(|m| !m.is_empty()) {
        return Ok(m.to_string());
    }
    match c.get("/api/status")?["default_model"].as_str() {
        Some(m) => Ok(m.to_string()),
        None => bail!("the server has no default model; pass --model"),
    }
}

/// Set `model`'s context window on the server. With `requested`, that size or the next lower
/// one the server supports (the server's note says so). Otherwise, when `interactive` and in a
/// terminal, offer the supported sizes; Enter keeps the current one. A server too old for this
/// is skipped quietly unless a size was asked for.
pub fn pick(
    c: &Client,
    model: Option<&str>,
    requested: Option<usize>,
    interactive: bool,
) -> Result<()> {
    if requested.is_none() && (!interactive || !std::io::stdin().is_terminal()) {
        return Ok(());
    }
    let id = model_id(c, model)?;
    let path = format!("/api/models/{}/context", enc(&id));
    if let Some(r) = requested {
        return set(c, &path, &id, r);
    }
    let Ok(info) = c.get(&path) else {
        return Ok(());
    };
    let options: Vec<usize> = info["options"]
        .as_array()
        .map(|a| {
            a.iter()
                .filter_map(|v| v.as_u64().map(|n| n as usize))
                .collect()
        })
        .unwrap_or_default();
    if options.len() < 2 {
        return Ok(());
    }
    let current = info["current"].as_u64().unwrap_or(0) as usize;
    println!("Context window for {id} on the server (bigger holds more, but uses more memory):");
    for (i, o) in options.iter().enumerate() {
        println!(
            "  {}{}. {}",
            if *o == current { "*" } else { " " },
            i + 1,
            fmt_ctx(*o)
        );
    }
    loop {
        print!("Pick one [Enter = {}]: ", fmt_ctx(current));
        std::io::stdout().flush()?;
        let mut line = String::new();
        if std::io::stdin().lock().read_line(&mut line)? == 0 {
            return Ok(());
        }
        let line = line.trim();
        if line.is_empty() {
            return Ok(());
        }
        let size = match line.parse::<usize>() {
            Ok(n) if (1..=options.len()).contains(&n) => Some(options[n - 1]),
            _ => parse_ctx(line).ok(),
        };
        match size {
            Some(s) => return set(c, &path, &id, s),
            None => println!(
                "  Enter a number from 1 to {}, or a size such as {}.",
                options.len(),
                fmt_ctx(options[options.len() - 1])
            ),
        }
    }
}

fn set(c: &Client, path: &str, id: &str, size: usize) -> Result<()> {
    let v: Value = c
        .put(path, &json!({"size": size}))
        .map_err(|e| anyhow::anyhow!("could not set the context window of {id}: {e:#}"))?;
    if let Some(n) = v["note"].as_str() {
        eprintln!("\x1b[33mnote:\x1b[0m {id}: {n}");
    }
    if let Some(w) = v["context_window"].as_u64() {
        println!("Context window: {}", fmt_ctx(w as usize));
    }
    Ok(())
}
