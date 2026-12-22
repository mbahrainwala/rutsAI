//! Choosing a model's context window when it loads: from `--ctx`, or from a menu of the sizes
//! (8K–512K) the model was trained for and this machine's memory holds.

use std::io::{BufRead, IsTerminal, Write};

use anyhow::Result;

use crate::app::{App, fmt_ctx, parse_ctx};
use crate::models::registry::ModelEntry;

/// Set `model`'s context window. With `requested` (from `--ctx`), use that size, or the next
/// lower one this machine supports (and say so). Otherwise, when `interactive` and in a
/// terminal, offer the supported sizes; Enter keeps the default.
pub fn pick(
    app: &App,
    model: &ModelEntry,
    requested: Option<usize>,
    interactive: bool,
) -> Result<()> {
    if let Some(r) = requested {
        let (w, note) = app.choose_context(model, r);
        if let Some(n) = note {
            eprintln!("\x1b[33mnote:\x1b[0m {}: {n}", model.id);
        }
        println!("Context window: {}", fmt_ctx(w));
        return Ok(());
    }
    if !interactive || !std::io::stdin().is_terminal() {
        return Ok(());
    }
    let options = app.context_options(model);
    if options.len() < 2 {
        return Ok(());
    }
    let default = app.context_window(model);
    println!(
        "Context window for {} (bigger holds more, but uses more memory):",
        model.id
    );
    for (i, o) in options.iter().enumerate() {
        println!(
            "  {}{}. {}",
            if *o == default { "*" } else { " " },
            i + 1,
            fmt_ctx(*o)
        );
    }
    loop {
        print!("Pick one [Enter = {}]: ", fmt_ctx(default));
        std::io::stdout().flush()?;
        let mut line = String::new();
        if std::io::stdin().lock().read_line(&mut line)? == 0 {
            return Ok(());
        }
        let line = line.trim();
        if line.is_empty() {
            return Ok(());
        }
        // A menu number, or a size such as "128k".
        let size = match line.parse::<usize>() {
            Ok(n) if (1..=options.len()).contains(&n) => Some(options[n - 1]),
            _ => parse_ctx(line).ok(),
        };
        match size {
            Some(s) => {
                let (w, note) = app.choose_context(model, s);
                if let Some(n) = note {
                    eprintln!("\x1b[33mnote:\x1b[0m {n}");
                }
                println!("Context window: {}", fmt_ctx(w));
                return Ok(());
            }
            None => println!(
                "  Enter a number from 1 to {}, or a size such as {}.",
                options.len(),
                fmt_ctx(options[options.len() - 1])
            ),
        }
    }
}
