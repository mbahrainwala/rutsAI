//! Automatic context compaction for chat.
//!
//! When a conversation no longer fits the model's prompt window, the oldest turns are not just
//! dropped: the model summarizes them, and the summary goes in front of the recent turns. That
//! keeps long conversations (and big documents read early on) in play.
//!
//! * Summaries are cached by the exact messages they cover, so the next turn reuses the
//!   summary instead of paying for another one. The split point stays where it was until the
//!   recent part outgrows the window again; then the cached summary is extended with the turns
//!   that have aged out. API clients that resend the whole history get the same benefit.
//! * History far larger than the window is summarized in rolling chunks, each one fitting the
//!   window: summary₁ = S(chunk₁), summary₂ = S(summary₁ + chunk₂), …

use std::collections::{HashMap, VecDeque};
use std::hash::{Hash, Hasher};
use std::sync::Mutex;

use crate::engine::ChatMessage;

use super::session::estimate_tokens;

/// Summaries kept in memory.
const CACHE_SIZE: usize = 256;
/// Most tokens a summary may take in the prompt (and in generation).
pub const SUMMARY_TOKENS: usize = 500;
/// After compacting, recent turns take at most this share of the history budget, so the next
/// several turns fit without another summary.
const KEEP_SHARE: f32 = 0.5;

pub const SUMMARY_HEADER: &str = "[Summary of the earlier conversation]";

#[derive(Default)]
pub struct Compactor {
    cache: Mutex<Cache>,
}

#[derive(Default)]
struct Cache {
    map: HashMap<u64, String>,
    order: VecDeque<u64>,
}

/// What to do with a history that doesn't fit.
#[derive(Debug, Clone, PartialEq)]
pub struct Plan {
    /// Number of leading turns replaced by the summary.
    pub split: usize,
    /// Longest leading run (≤ split) that already has a cached summary, and that summary.
    pub cached: Option<(usize, String)>,
}

impl Plan {
    /// Whether the summary must be (partly) generated.
    #[cfg(test)]
    pub fn needs_model(&self) -> bool {
        self.cached.as_ref().is_none_or(|(n, _)| *n < self.split)
    }
}

/// Hashes of every prefix of `turns`: `out[k]` covers `turns[..k]`.
pub fn prefix_hashes(turns: &[ChatMessage]) -> Vec<u64> {
    let mut out = Vec::with_capacity(turns.len() + 1);
    let mut h = std::collections::hash_map::DefaultHasher::new();
    "rustai-compact-v1".hash(&mut h);
    out.push(h.finish());
    for m in turns {
        m.role.hash(&mut h);
        m.content.hash(&mut h);
        out.push(h.finish());
    }
    out
}

impl Compactor {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn get(&self, key: u64) -> Option<String> {
        self.cache.lock().unwrap().map.get(&key).cloned()
    }

    pub fn put(&self, key: u64, summary: String) {
        let mut c = self.cache.lock().unwrap();
        if c.map.insert(key, summary).is_none() {
            c.order.push_back(key);
            while c.order.len() > CACHE_SIZE {
                if let Some(old) = c.order.pop_front() {
                    c.map.remove(&old);
                }
            }
        }
    }

    /// Decide how to fit `turns` (system prompt excluded) into `budget` tokens, with room for
    /// a summary. `None` if they fit as they are, or if there's nothing old enough to
    /// summarize (only the newest exchange).
    pub fn plan(&self, turns: &[ChatMessage], budget: usize) -> Option<Plan> {
        let total: usize = turns.iter().map(estimate_tokens).sum();
        if total <= budget || turns.len() < 3 {
            return None;
        }
        let room = budget.saturating_sub(SUMMARY_TOKENS + 50);
        let hashes = prefix_hashes(turns);
        // tail[k] = tokens of turns[k..]
        let mut tail = vec![0usize; turns.len() + 1];
        for k in (0..turns.len()).rev() {
            tail[k] = tail[k + 1] + estimate_tokens(&turns[k]);
        }
        // The window must start at a user turn, and the newest user turn is always kept.
        let last_user = turns.iter().rposition(|m| m.role == "user")?;
        let starts: Vec<usize> = (1..=last_user)
            .filter(|&k| turns[k].role == "user")
            .collect();
        // Reuse a cached split when the turns after it still fit: no model call at all.
        let cached = starts
            .iter()
            .rev()
            .find_map(|&k| self.get(hashes[k]).map(|s| (k, s)));
        if let Some((k, s)) = &cached
            && tail[*k] <= room
        {
            return Some(Plan {
                split: *k,
                cached: Some((*k, s.clone())),
            });
        }
        // New split: keep recent turns within KEEP_SHARE of the budget (at least the newest
        // user turn and what follows it).
        let target = ((budget as f32 * KEEP_SHARE) as usize).min(room);
        let split = starts
            .iter()
            .copied()
            .find(|&k| tail[k] <= target)
            .unwrap_or(last_user)
            .max(1);
        let cached = starts
            .iter()
            .rev()
            .filter(|&&k| k <= split)
            .find_map(|&k| self.get(hashes[k]).map(|s| (k, s)));
        Some(Plan { split, cached })
    }
}

/// Prompt asking the model to fold `turns` into `previous` (if any).
pub fn summary_request(previous: Option<&str>, turns: &[ChatMessage]) -> Vec<ChatMessage> {
    let mut transcript = String::new();
    for m in turns {
        transcript.push_str(&format!("[{}]\n{}\n\n", m.role, m.content.trim()));
    }
    let prev = previous
        .map(|p| format!("Summary so far:\n{}\n\n", p.trim()))
        .unwrap_or_default();
    vec![
        ChatMessage::new(
            "system",
            "You condense conversations so they can continue in a small context window. \
             Write only the summary.",
        ),
        ChatMessage::new(
            "user",
            format!(
                "{prev}Conversation to add:\n{transcript}\
                 Write an updated summary in under 250 words. Keep what a continuation needs: \
                 the user's goals and preferences, facts, numbers, names, file paths and code \
                 identifiers mentioned, decisions and answers given, and open questions. \
                 Use short bullet points."
            ),
        ),
    ]
}

/// Split `turns` into consecutive chunks whose summary prompts fit `budget` tokens.
pub fn chunks(turns: &[ChatMessage], budget: usize) -> Vec<std::ops::Range<usize>> {
    // Room for the instructions, the previous summary and the reply.
    let room = budget.saturating_sub(SUMMARY_TOKENS * 2 + 200).max(200);
    let mut out = Vec::new();
    let mut start = 0;
    let mut used = 0;
    for (i, m) in turns.iter().enumerate() {
        let t = estimate_tokens(m).min(room);
        if used + t > room && i > start {
            out.push(start..i);
            start = i;
            used = 0;
        }
        used += t;
    }
    if start < turns.len() {
        out.push(start..turns.len());
    }
    out
}

/// One message too large for a summary prompt is cut to fit (its start and end kept).
pub fn fit_message(m: &ChatMessage, budget: usize) -> ChatMessage {
    let room_chars = budget.saturating_sub(SUMMARY_TOKENS * 2 + 200).max(200) * 3;
    let n = m.content.chars().count();
    if n <= room_chars {
        return m.clone();
    }
    let half = room_chars / 2;
    let head: String = m.content.chars().take(half).collect();
    let tail: String = m.content.chars().skip(n - half).collect();
    ChatMessage::new(
        &m.role,
        format!("{head}\n…[{} characters left out]…\n{tail}", n - 2 * half),
    )
}

/// Put `summary` in front of the kept turns: in the system message if there is one, else at
/// the start of the first user message.
pub fn insert_summary(messages: &mut [ChatMessage], summary: &str) {
    let block = format!("{SUMMARY_HEADER}\n{}", summary.trim());
    if let Some(m) = messages.iter_mut().find(|m| m.role == "system") {
        m.content = format!("{}\n\n{block}", m.content.trim_end());
    } else if let Some(m) = messages.iter_mut().find(|m| m.role == "user") {
        m.content = format!("{block}\n\n[Current conversation]\n{}", m.content);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn conv(n: usize, len: usize) -> Vec<ChatMessage> {
        (0..n)
            .map(|i| {
                let role = if i % 2 == 0 { "user" } else { "assistant" };
                ChatMessage::new(role, format!("{i} {}", "x".repeat(len)))
            })
            .collect()
    }

    #[test]
    fn fits_without_plan() {
        let c = Compactor::new();
        assert!(c.plan(&conv(4, 30), 10_000).is_none());
    }

    #[test]
    fn plans_and_reuses_cached_split() {
        let c = Compactor::new();
        // 20 turns of ~108 tokens = ~2160 tokens; budget 1500.
        let turns = conv(20, 300);
        let p = c.plan(&turns, 1500).unwrap();
        assert!(p.split > 0 && p.split < turns.len());
        assert_eq!(turns[p.split].role, "user");
        assert!(p.needs_model());
        let kept: usize = turns[p.split..].iter().map(estimate_tokens).sum();
        assert!(kept <= 750, "kept {kept}");

        // Once summarized, the next turn reuses the split without the model.
        c.put(prefix_hashes(&turns)[p.split], "summary".into());
        let mut next = turns.clone();
        next.extend(conv(2, 300));
        next.last_mut().unwrap().role = "assistant".into();
        next[20].role = "user".into();
        let q = c.plan(&next, 1500).unwrap();
        assert_eq!(q.split, p.split);
        assert!(!q.needs_model());
    }

    #[test]
    fn extends_cached_summary_when_tail_outgrows() {
        let c = Compactor::new();
        let turns = conv(20, 300);
        let p = c.plan(&turns, 1500).unwrap();
        c.put(prefix_hashes(&turns)[p.split], "summary".into());
        let mut more = turns.clone();
        for i in 0..10 {
            let role = if i % 2 == 0 { "user" } else { "assistant" };
            more.push(ChatMessage::new(role, "y".repeat(300)));
        }
        let q = c.plan(&more, 1500).unwrap();
        assert!(q.split > p.split);
        assert_eq!(q.cached.as_ref().map(|c| c.0), Some(p.split));
        assert!(q.needs_model());
    }

    #[test]
    fn chunking_and_insert() {
        let turns = conv(30, 600);
        let ch = chunks(&turns, 1500);
        assert!(ch.len() > 1);
        assert_eq!(ch.first().unwrap().start, 0);
        assert_eq!(ch.last().unwrap().end, 30);
        let big = ChatMessage::new("user", "z".repeat(100_000));
        assert!(fit_message(&big, 1500).content.len() < 10_000);

        let mut m = vec![
            ChatMessage::new("system", "S"),
            ChatMessage::new("user", "u"),
        ];
        insert_summary(&mut m, "sum");
        assert!(m[0].content.contains(SUMMARY_HEADER) && m[0].content.ends_with("sum"));
        let mut m = vec![ChatMessage::new("user", "u")];
        insert_summary(&mut m, "sum");
        assert!(m[0].content.starts_with(SUMMARY_HEADER) && m[0].content.ends_with("u"));
    }
}
