//! Catches a model that is going in circles: reasoning (`<think>…</think>`) far past its
//! budget, or the same text coming out again and again. The tool loop then stops that
//! generation and asks once more for a direct answer.

/// Why a generation was stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Trip {
    /// The same passage keeps repeating.
    Repeating,
    /// Reasoning went on past the think budget.
    ThinkingTooLong,
}

impl Trip {
    pub fn describe(self) -> &'static str {
        match self {
            Trip::Repeating => "the model started repeating itself",
            Trip::ThinkingTooLong => "the model was thinking for too long",
        }
    }
}

/// Characters per token, roughly, for turning the token budget into text length.
const CHARS_PER_TOKEN: usize = 4;
/// A passage this long seen this many times in the recent text is a loop.
const NEEDLE: usize = 150;
const NEEDLE_REPEATS: usize = 3;
const WINDOW: usize = 4000;
/// In reasoning, the same line this many times among the last few is a loop.
const LINE_MIN: usize = 25;
const LINE_REPEATS: usize = 4;
const LINE_WINDOW: usize = 30;
/// Check every this many new characters.
const CHECK_EVERY: usize = 64;

pub struct LoopGuard {
    text: String,
    /// Inside an explicit `<think>` block.
    in_think: bool,
    /// Saw a think tag (the model reasons in `<think>` blocks).
    pub saw_think: bool,
    think_start: Option<usize>,
    /// 0 = no limit.
    think_budget_chars: usize,
    checked_at: usize,
}

impl LoopGuard {
    /// `think_budget` in tokens; 0 turns the length limit off (repetition is still caught).
    pub fn new(think_budget: usize) -> Self {
        Self {
            text: String::new(),
            in_think: false,
            saw_think: false,
            think_start: None,
            think_budget_chars: think_budget * CHARS_PER_TOKEN,
            checked_at: 0,
        }
    }

    /// Inside an unfinished `<think>` block.
    /// The last `n` bytes of what was generated (at a character boundary), for logs.
    pub fn tail(&self, n: usize) -> &str {
        &self.text[floor(&self.text, self.text.len().saturating_sub(n))..]
    }

    pub fn in_think(&self) -> bool {
        self.in_think
    }

    /// Feed generated text; `Some` when the generation should be stopped.
    pub fn push(&mut self, t: &str) -> Option<Trip> {
        let from = floor(&self.text, self.text.len().saturating_sub(8));
        self.text.push_str(t);
        // Track think tags in the new text (and the few chars before it, for split tags).
        let mut i = from;
        while i < self.text.len() {
            let rest = &self.text[i..];
            let open = rest.find("<think>").map(|p| (p, true));
            let close = rest.find("</think>").map(|p| (p, false));
            let next = match (open, close) {
                (Some(a), Some(b)) => Some(if a.0 < b.0 { a } else { b }),
                (a, b) => a.or(b),
            };
            let Some((p, is_open)) = next else { break };
            let at = i + p;
            self.saw_think = true;
            if is_open {
                if !self.in_think {
                    self.in_think = true;
                    self.think_start = Some(at);
                }
                i = at + "<think>".len();
            } else {
                self.in_think = false;
                self.think_start = None;
                i = at + "</think>".len();
            }
        }
        if self.in_think
            && self.think_budget_chars > 0
            && let Some(s) = self.think_start
            && self.text.len() - s > self.think_budget_chars
        {
            return Some(Trip::ThinkingTooLong);
        }
        if self.text.len() - self.checked_at < CHECK_EVERY {
            return None;
        }
        self.checked_at = self.text.len();
        self.repeating().then_some(Trip::Repeating)
    }

    fn repeating(&self) -> bool {
        let window = &self.text[floor(&self.text, self.text.len().saturating_sub(WINDOW))..];
        if window.len() >= NEEDLE * NEEDLE_REPEATS {
            let needle = &window[floor(window, window.len() - NEEDLE)..];
            // Whitespace-only runs (padding, blank lines) aren't a loop.
            if needle.trim().len() > NEEDLE / 2 && window.matches(needle).count() >= NEEDLE_REPEATS
            {
                return true;
            }
        }
        if self.in_think {
            let start = self.think_start.unwrap_or(0);
            let thought = &self.text[floor(
                &self.text,
                start.max(self.text.len().saturating_sub(WINDOW)),
            )..];
            let lines: Vec<&str> = thought
                .lines()
                .rev()
                .take(LINE_WINDOW)
                .map(str::trim)
                .filter(|l| l.len() >= LINE_MIN)
                .collect();
            for l in &lines {
                if lines.iter().filter(|o| *o == l).count() >= LINE_REPEATS {
                    return true;
                }
            }
        }
        false
    }
}

/// The largest char boundary ≤ `i`.
fn floor(s: &str, mut i: usize) -> usize {
    i = i.min(s.len());
    while !s.is_char_boundary(i) {
        i -= 1;
    }
    i
}

/// The nudge added to the last user message when retrying after a trip.
pub fn retry_nudge(saw_think: bool) -> &'static str {
    if saw_think {
        "\n\n(Answer now, directly and briefly. Do not deliberate further.) /no_think"
    } else {
        "\n\n(Answer now, directly and briefly. Do not repeat yourself.)"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn feed(g: &mut LoopGuard, text: &str) -> Option<Trip> {
        // Feed in small pieces, like streamed tokens.
        let chars: Vec<char> = text.chars().collect();
        for c in chars.chunks(5) {
            if let Some(t) = g.push(&c.iter().collect::<String>()) {
                return Some(t);
            }
        }
        None
    }

    #[test]
    fn normal_text_passes() {
        let mut g = LoopGuard::new(2048);
        let text: String = (0..200)
            .map(|i| {
                format!(
                    "Sentence number {i} says something different about item {}. ",
                    i * 7
                )
            })
            .collect();
        assert_eq!(feed(&mut g, &format!("<think>short</think>{text}")), None);
        assert!(g.saw_think);
    }

    #[test]
    fn catches_repetition() {
        let mut g = LoopGuard::new(0);
        let para = "Wait, let me reconsider whether the answer is four. Two plus two is four, but maybe I should double-check that carefully once more. ";
        assert_eq!(feed(&mut g, &para.repeat(6)), Some(Trip::Repeating));
    }

    #[test]
    fn catches_repeated_lines_in_thinking() {
        let mut g = LoopGuard::new(0);
        let mut t = String::from("<think>\n");
        for i in 0..8 {
            t.push_str(&format!(
                "step {i}\nHmm, so the answer should be four, right?\n"
            ));
        }
        assert_eq!(feed(&mut g, &t), Some(Trip::Repeating));
    }

    #[test]
    fn think_budget() {
        let mut g = LoopGuard::new(100); // ~400 chars
        let long: String = (0..100).map(|i| format!("idea {i} ")).collect();
        assert_eq!(
            feed(&mut g, &format!("<think>{long}")),
            Some(Trip::ThinkingTooLong)
        );
        // Closed reasoning followed by a long answer is fine.
        let mut g = LoopGuard::new(100);
        assert_eq!(feed(&mut g, &format!("<think>ok</think>{long}")), None);
    }
}
