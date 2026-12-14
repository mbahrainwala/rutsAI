//! Turns a persona + stored history into the message list sent to the NPU, fitting it into the
//! statically-sized prompt window (`MAX_PROMPT_LEN`).

use anyhow::{Result, bail};

use crate::engine::ChatMessage;

/// Conservative chars-per-token estimate (real tokenizers average ~3.5–4 for English).
const CHARS_PER_TOKEN: usize = 3;
/// Room for chat-template control tokens around each message.
const TEMPLATE_OVERHEAD_PER_MSG: usize = 8;

pub fn estimate_tokens(m: &ChatMessage) -> usize {
    text_tokens(&m.content) + TEMPLATE_OVERHEAD_PER_MSG
}

/// Tokens `s` likely takes. Digits and non-ASCII characters count one each (Qwen and Llama
/// tokenizers split numbers digit by digit, so tax forms and statements run far above the
/// usual ~3.5 characters a token); other text [`CHARS_PER_TOKEN`].
pub fn text_tokens(s: &str) -> usize {
    let (mut single, mut other) = (0usize, 0usize);
    for c in s.chars() {
        if c.is_ascii_digit() || !c.is_ascii() {
            single += 1;
        } else {
            other += 1;
        }
    }
    single + other.div_ceil(CHARS_PER_TOKEN)
}

/// Build the prompt messages.
///
/// * `system` is prepended (or, for templates without a system role, folded into the first user turn).
/// * Oldest turns are dropped until the estimate fits `max_prompt_tokens`. The newest message is
///   always kept; if it alone does not fit, an error explains how to raise the limit.
///
/// Returns the messages and how many history messages were dropped.
pub fn build_prompt(
    system: Option<&str>,
    history: &[ChatMessage],
    max_prompt_tokens: usize,
    system_role_supported: bool,
) -> Result<(Vec<ChatMessage>, usize)> {
    let system = system.map(str::trim).filter(|s| !s.is_empty());
    // Drop any system messages embedded in history (e.g. from API clients) in favour of `system`
    // when given; otherwise keep the first one as the system prompt.
    let embedded_system = history
        .iter()
        .find(|m| m.role == "system")
        .map(|m| m.content.clone());
    let system: Option<String> = system.map(str::to_string).or(embedded_system);
    let mut turns: Vec<ChatMessage> = history
        .iter()
        .filter(|m| m.role != "system")
        .cloned()
        .collect();
    if turns.is_empty() {
        bail!("no user message to answer");
    }

    let sys_cost = system
        .as_ref()
        .map(|s| s.chars().count().div_ceil(CHARS_PER_TOKEN) + TEMPLATE_OVERHEAD_PER_MSG)
        .unwrap_or(0);
    let mut total: usize = sys_cost + turns.iter().map(estimate_tokens).sum::<usize>();
    let mut dropped = 0;
    while total > max_prompt_tokens && turns.len() > 1 {
        total -= estimate_tokens(&turns.remove(0));
        dropped += 1;
        // Never start the window with an assistant turn.
        while turns.len() > 1 && turns[0].role == "assistant" {
            total -= estimate_tokens(&turns.remove(0));
            dropped += 1;
        }
    }
    if total > max_prompt_tokens {
        bail!(
            "the message is too long for the NPU prompt window (~{total} tokens estimated, limit {max_prompt_tokens}). \
             Raise `npu.max_prompt_len` in config.toml (costs NPU memory and recompiles the model)."
        );
    }

    let mut out = Vec::with_capacity(turns.len() + 1);
    match system {
        Some(s) if system_role_supported => {
            out.push(ChatMessage::new("system", s));
            out.extend(turns);
        }
        Some(s) => {
            if let Some(first_user) = turns.iter_mut().find(|m| m.role == "user") {
                first_user.content = format!("{s}\n\n{}", first_user.content);
            }
            out.extend(turns);
        }
        None => out.extend(turns),
    }
    Ok((out, dropped))
}

/// Short conversation title from the first user message.
pub fn title_from(text: &str) -> String {
    let line = text
        .lines()
        .find(|l| !l.trim().is_empty())
        .unwrap_or("")
        .trim();
    let mut t: String = line.chars().take(60).collect();
    if line.chars().count() > 60 {
        t.push('…');
    }
    if t.is_empty() {
        "New conversation".into()
    } else {
        t
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn m(r: &str, c: &str) -> ChatMessage {
        ChatMessage::new(r, c)
    }

    #[test]
    fn prepends_system() {
        let (p, d) = build_prompt(Some("be nice"), &[m("user", "hi")], 1000, true).unwrap();
        assert_eq!(d, 0);
        assert_eq!(p, vec![m("system", "be nice"), m("user", "hi")]);
    }

    #[test]
    fn folds_system_when_unsupported() {
        let (p, _) = build_prompt(Some("be nice"), &[m("user", "hi")], 1000, false).unwrap();
        assert_eq!(p, vec![m("user", "be nice\n\nhi")]);
    }

    #[test]
    fn trims_oldest_and_keeps_user_first() {
        let long = "x".repeat(300); // ~100 tokens + overhead
        let h = vec![
            m("user", &long),
            m("assistant", &long),
            m("user", &long),
            m("assistant", &long),
            m("user", "last"),
        ];
        let (p, d) = build_prompt(None, &h, 250, true).unwrap();
        assert_eq!(p.first().unwrap().role, "user");
        assert_eq!(p.last().unwrap().content, "last");
        assert!(d >= 2);
    }

    #[test]
    fn too_long_errors() {
        let h = vec![m("user", &"x".repeat(10_000))];
        assert!(build_prompt(None, &h, 100, true).is_err());
    }

    #[test]
    fn embedded_system_used_when_no_persona() {
        let (p, _) = build_prompt(None, &[m("system", "S"), m("user", "u")], 1000, true).unwrap();
        assert_eq!(p[0], m("system", "S"));
    }

    #[test]
    fn titles() {
        assert_eq!(title_from("\n  hello world \nmore"), "hello world");
        assert_eq!(title_from(""), "New conversation");
    }
}
