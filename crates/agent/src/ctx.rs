//! Context window sizes: the menu of sizes offered when loading a model (8K–512K), parsing
//! "64k"-style sizes, and falling back to the next lower size a machine supports. Shared by
//! `rustai` (this machine) and `rai` (sizes a server reports).

use anyhow::Result;

/// The context sizes offered when loading a model: 8K to 512K.
pub const CONTEXT_SIZES: [usize; 7] = [8192, 16384, 32768, 65536, 131072, 262144, 524288];

/// `n` tokens as "8K", "64K", "512K" (or the number, when not a multiple of 1024).
pub fn fmt_ctx(n: usize) -> String {
    if n >= 1024 && n.is_multiple_of(1024) {
        format!("{}K", n / 1024)
    } else {
        n.to_string()
    }
}

/// Parse a context size: "64k", "64K", "128k", "65536".
pub fn parse_ctx(s: &str) -> Result<usize> {
    let t = s.trim().to_lowercase();
    let (num, mult) = match t.strip_suffix('k') {
        Some(n) => (n, 1024),
        None => (t.as_str(), 1),
    };
    match num.trim().parse::<usize>() {
        Ok(n) if n > 0 => Ok(n * mult),
        _ => {
            anyhow::bail!("'{s}' is not a context size (use 8k, 16k, 32k, 64k, 128k, 256k or 512k)")
        }
    }
}

/// The sizes in [`CONTEXT_SIZES`] that fit `max`; just `max` when it is below 8K.
pub fn context_options(max: usize) -> Vec<usize> {
    let opts: Vec<usize> = CONTEXT_SIZES
        .iter()
        .copied()
        .filter(|&s| s <= max)
        .collect();
    if opts.is_empty() { vec![max] } else { opts }
}

/// The window to use when `requested` is asked for and `options` are possible: `requested`
/// itself if offered, else the next lower option (or the smallest), with a note saying so.
pub fn resolve_ctx(requested: usize, options: &[usize]) -> (usize, Option<String>) {
    if options.contains(&requested) {
        return (requested, None);
    }
    let biggest = options.iter().copied().max().unwrap_or(requested);
    match options.iter().copied().filter(|&o| o <= requested).max() {
        Some(o) => (
            o,
            Some(format!(
                "a {} context window isn't available here (up to {}); using {}",
                fmt_ctx(requested),
                fmt_ctx(biggest),
                fmt_ctx(o)
            )),
        ),
        None => {
            let smallest = options.iter().copied().min().unwrap_or(requested);
            (
                smallest,
                Some(format!(
                    "a {} context window is below the smallest offered; using {}",
                    fmt_ctx(requested),
                    fmt_ctx(smallest)
                )),
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn context_sizes() {
        assert_eq!(parse_ctx("64k").unwrap(), 65536);
        assert_eq!(parse_ctx(" 128K ").unwrap(), 131072);
        assert_eq!(parse_ctx("20000").unwrap(), 20000);
        assert!(parse_ctx("big").is_err() && parse_ctx("0").is_err());
        assert_eq!(fmt_ctx(524288), "512K");
        assert_eq!(fmt_ctx(69632), "68K");
        assert_eq!(fmt_ctx(5000), "5000");

        // Qwen4 on the RTX 5060 laptop: memory holds ~313K tokens.
        let opts = context_options(313_344);
        assert_eq!(opts, [8192, 16384, 32768, 65536, 131072, 262144]);
        assert_eq!(context_options(4096), [4096]);

        assert_eq!(resolve_ctx(131072, &opts), (131072, None));
        // Not possible here: the next lower size, with a note.
        let (w, note) = resolve_ctx(524288, &opts);
        assert_eq!(w, 262144);
        assert!(
            note.unwrap()
                .contains("512K context window isn't available here (up to 256K); using 256K")
        );
        // Between sizes: the next lower one.
        assert_eq!(resolve_ctx(100_000, &opts).0, 65536);
        // Below the smallest: the smallest.
        assert_eq!(resolve_ctx(4096, &opts).0, 8192);
    }
}
