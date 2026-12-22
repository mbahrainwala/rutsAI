//! A coding agent in the style of Claude Code, shared by `rustai code` (local engine) and
//! `rai code` (any rustAI server over the OpenAI API).
//!
//! The model works inside one folder (the *workspace*) through tools that run **where the CLI
//! runs**: read/search files, edit or write them, run shell commands, and keep a todo list for
//! multi-step work. It loops — generate, run the tools it called, feed back results — until it
//! answers without calling a tool, so a single request can span many steps (explore → plan →
//! edit → build/test → fix → summarize).
//!
//! * [`Backend`] produces one assistant turn (text and tool calls) from a message list.
//! * [`Ui`] shows progress and asks before edits and commands (see [`Permissions`]).
//! * [`Agent`] owns the conversation, the tool loop and context compaction.
//! * [`term`] is the terminal front-end both binaries use.

pub mod ctx;
pub mod hw;
pub mod input;
pub mod prompt;
pub mod recommend;
pub mod term;
pub mod tools;

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::Result;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

/// Set while the agent is working; the host's Ctrl-C handler then sets [`INTERRUPT`] instead
/// of exiting.
pub static RUNNING: AtomicBool = AtomicBool::new(false);
/// Ctrl-C during a run: stop generating/running tools and return to the prompt.
pub static INTERRUPT: AtomicBool = AtomicBool::new(false);

/// For the host's Ctrl-C handler: `true` if the agent took the interrupt.
pub fn take_ctrl_c() -> bool {
    if RUNNING.load(Ordering::Relaxed) {
        INTERRUPT.store(true, Ordering::Relaxed);
        true
    } else {
        false
    }
}

pub fn interrupted() -> bool {
    INTERRUPT.load(Ordering::Relaxed)
}

/// A tool call made by the model. `arguments` is a JSON object.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Call {
    pub id: String,
    pub name: String,
    pub arguments: Value,
}

/// One chat message (OpenAI-like shape).
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct Msg {
    pub role: String,
    pub content: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<Call>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
}

impl Msg {
    pub fn new(role: &str, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: content.into(),
            ..Default::default()
        }
    }
}

/// One generated assistant turn.
#[derive(Debug, Clone, Default)]
pub struct Turn {
    /// Text meant for the user (tool-call markup removed by the backend).
    pub text: String,
    pub calls: Vec<Call>,
    /// "stop", "length", "tool_calls" or "cancelled".
    pub finish: String,
    pub prompt_tokens: usize,
    pub output_tokens: usize,
    pub tokens_per_sec: f32,
}

/// Where turns come from: the local engine or a remote server.
pub trait Backend {
    /// Generate the next assistant turn for `messages` with `tools` (OpenAI function
    /// definitions; empty array = no tools). Visible text is streamed to `on_text` as it arrives.
    /// Implementations should stop early (finish "cancelled") once [`interrupted`] is true.
    fn complete(
        &mut self,
        messages: &[Msg],
        tools: &Value,
        max_tokens: u32,
        on_text: &mut dyn FnMut(&str),
    ) -> Result<Turn>;

    /// Prompt window in tokens (history + tool definitions must fit).
    fn context_tokens(&self) -> usize;

    /// Model name, for the banner.
    fn model_name(&self) -> String;
}

/// A user's answer to a permission request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Approval {
    Yes,
    /// Yes, and don't ask again for this kind of action in this session.
    Always,
    No,
}

/// How a tool run went, for display.
pub struct ToolOutcome<'a> {
    pub ok: bool,
    /// Short summary line ("Read 120 lines", "exit 0", …).
    pub summary: &'a str,
}

/// Front-end callbacks.
pub trait Ui {
    /// Streamed model text.
    fn text(&mut self, chunk: &str);
    /// End of a streamed text block.
    fn end_text(&mut self);
    fn tool_start(&mut self, call: &Call);
    fn tool_end(&mut self, call: &Call, outcome: ToolOutcome);
    /// Ask before an edit or command. `detail` is a preview (diff, file head, command).
    fn confirm(&mut self, action: &str, detail: &str) -> Approval;
    fn status(&mut self, msg: &str);
    /// Todo list changed.
    fn todos(&mut self, todos: &[tools::Todo]);
    fn stats(&mut self, turns: usize, tokens: usize, secs: f32);
}

/// Which actions run without asking.
#[derive(Debug, Clone, Copy, Default)]
pub struct Permissions {
    /// write_file / edit_file without confirmation.
    pub auto_edit: bool,
    /// run_shell without confirmation.
    pub auto_shell: bool,
}

#[derive(Debug, Clone)]
pub struct Options {
    pub workspace: PathBuf,
    pub permissions: Permissions,
    /// Most model turns per request before the agent must stop and report.
    pub max_steps: usize,
    /// Output tokens per turn (thinking models need room to reason before calling a tool).
    pub max_tokens: u32,
    /// Tool output longer than this (characters) is cut before the model sees it.
    pub max_tool_output: usize,
    /// Default timeout for shell commands.
    pub shell_timeout_secs: u64,
}

impl Options {
    pub fn new(workspace: PathBuf) -> Self {
        Self {
            workspace,
            permissions: Permissions::default(),
            max_steps: 40,
            max_tokens: 4096,
            max_tool_output: 12_000,
            shell_timeout_secs: 120,
        }
    }
}

pub struct Agent<B: Backend> {
    pub backend: B,
    pub opts: Options,
    /// System prompt + conversation so far.
    pub messages: Vec<Msg>,
    pub todos: Vec<tools::Todo>,
    call_seq: usize,
}

/// Rough token count: ~3 characters per token for code and English (errs high).
pub fn estimate_tokens(text: &str) -> usize {
    // Code and JSON tokenize at about three characters per token.
    text.chars().count() / 3 + 1
}

/// Marks the request being worked on in a compaction summary.
const REQUEST_HEADER: &str = "[The request you are working on]";

fn msg_tokens(m: &Msg) -> usize {
    estimate_tokens(&m.content)
        + m.tool_calls
            .iter()
            .map(|c| estimate_tokens(&c.arguments.to_string()) + 8)
            .sum::<usize>()
        + 6
}

impl<B: Backend> Agent<B> {
    pub fn new(backend: B, opts: Options) -> Self {
        let system = prompt::system_prompt(&opts.workspace);
        Self {
            backend,
            opts,
            messages: vec![Msg::new("system", system)],
            todos: Vec::new(),
            call_seq: 0,
        }
    }

    /// Forget the conversation (keeps the system prompt).
    pub fn clear(&mut self) {
        self.messages.truncate(1);
        self.todos.clear();
    }

    pub fn context_used(&self) -> usize {
        self.messages.iter().map(msg_tokens).sum::<usize>()
            + estimate_tokens(&tools::definitions().to_string())
    }

    /// Work on `request` until the model answers without tools, the step limit is hit, or the
    /// user interrupts.
    pub fn run(&mut self, request: &str, ui: &mut dyn Ui) -> Result<()> {
        INTERRUPT.store(false, Ordering::Relaxed);
        RUNNING.store(true, Ordering::Relaxed);
        let result = self.run_inner(request, ui);
        RUNNING.store(false, Ordering::Relaxed);
        INTERRUPT.store(false, Ordering::Relaxed);
        result
    }

    fn run_inner(&mut self, request: &str, ui: &mut dyn Ui) -> Result<()> {
        self.messages.push(Msg::new("user", request));
        let defs = tools::definitions();
        let started = std::time::Instant::now();
        let mut turns = 0;
        let mut out_tokens = 0;
        for step in 0..self.opts.max_steps {
            self.compact_if_needed(ui)?;
            let last_step = step + 1 == self.opts.max_steps;
            let tools_now = if last_step { json!([]) } else { defs.clone() };
            if last_step {
                self.messages.push(Msg::new(
                    "user",
                    "Step limit reached. Stop using tools now: summarize what you did, what is left, and how to continue.",
                ));
            }
            let mut streamed = false;
            let turn = self.backend.complete(
                &self.messages,
                &tools_now,
                self.opts.max_tokens,
                &mut |t| {
                    streamed = true;
                    ui.text(t);
                },
            )?;
            if streamed {
                ui.end_text();
            }
            turns += 1;
            out_tokens += turn.output_tokens;
            if turn.finish == "cancelled" || interrupted() {
                // Keep what was said so the user can steer from here.
                if !turn.text.trim().is_empty() {
                    self.messages.push(Msg::new("assistant", turn.text));
                }
                self.messages.push(Msg::new(
                    "user",
                    "[Interrupted by the user. Wait for new instructions.]",
                ));
                ui.status("Interrupted.");
                return Ok(());
            }
            let calls: Vec<Call> = turn
                .calls
                .into_iter()
                .map(|mut c| {
                    self.call_seq += 1;
                    if c.id.is_empty() {
                        c.id = format!("call_{}", self.call_seq);
                    }
                    if !c.arguments.is_object() {
                        c.arguments = json!({});
                    }
                    c
                })
                .collect();
            self.messages.push(Msg {
                role: "assistant".into(),
                content: turn.text.clone(),
                tool_calls: calls.clone(),
                ..Default::default()
            });
            if calls.is_empty() {
                if turn.finish == "length" {
                    ui.status(
                        "The reply hit the output-token limit; say \"continue\" to let it go on.",
                    );
                }
                ui.stats(turns, out_tokens, started.elapsed().as_secs_f32());
                return Ok(());
            }
            for call in &calls {
                if interrupted() {
                    break;
                }
                ui.tool_start(call);
                let result = tools::run(call, &self.opts, &mut self.todos, ui);
                let text = tools::truncate(&result.output, self.opts.max_tool_output);
                ui.tool_end(
                    call,
                    ToolOutcome {
                        ok: result.ok,
                        summary: &result.summary,
                    },
                );
                self.messages.push(Msg {
                    role: "tool".into(),
                    content: text,
                    tool_call_id: Some(call.id.clone()),
                    name: Some(call.name.clone()),
                    ..Default::default()
                });
            }
        }
        ui.stats(turns, out_tokens, started.elapsed().as_secs_f32());
        Ok(())
    }

    /// Summarize older messages when the conversation nears the prompt window, so long tasks
    /// keep going instead of losing their beginning.
    pub fn compact_if_needed(&mut self, ui: &mut dyn Ui) -> Result<bool> {
        let limit = self.compact_threshold();
        if self.context_used() <= limit || self.messages.len() < 4 {
            return Ok(false);
        }
        self.compact(ui)?;
        // One huge recent tool result can keep it over: cut the largest ones down.
        self.shrink_tool_results(limit);
        Ok(true)
    }

    /// Context size (tokens) past which the conversation is compacted: three quarters of the
    /// window once the reply and the next tool results have room.
    fn compact_threshold(&self) -> usize {
        let budget = self.backend.context_tokens();
        budget.saturating_sub(self.opts.max_tokens as usize / 2) * 3 / 4
    }

    /// Where the kept part of the conversation starts when compacting: the earliest point from
    /// which the newest messages fit in `target` tokens. Cuts fall only before a user or an
    /// assistant message, so tool results always stay with the call that asked for them.
    fn split_point(&self, target: usize) -> Option<usize> {
        let n = self.messages.len();
        let mut tail = 0;
        let mut best = None;
        for i in (2..n).rev() {
            tail += msg_tokens(&self.messages[i]);
            let m = &self.messages[i];
            if (m.role == "user" || m.role == "assistant") && (tail <= target || best.is_none()) {
                best = Some(i);
            }
            if tail > target && best.is_some() {
                break;
            }
        }
        best
    }

    /// Replace the older part of the conversation with a summary, keeping the newest messages
    /// (about a third of the window) and the request being worked on. Works in the middle of a
    /// long tool loop too, where the last user message is far back.
    pub fn compact(&mut self, ui: &mut dyn Ui) -> Result<()> {
        let target = self.backend.context_tokens() / 3;
        let Some(keep_from) = self.split_point(target) else {
            return Ok(());
        };
        // The latest real request: kept word for word if it falls in the summarized part.
        let request = self.messages[1..keep_from]
            .iter()
            .rposition(|m| m.role == "user" && !m.content.starts_with('['))
            .map(|i| self.messages[i + 1].content.clone())
            // Or the one an earlier summary carried.
            .or_else(|| {
                let c = &self.messages[1].content;
                let at = c.find(REQUEST_HEADER)? + REQUEST_HEADER.len();
                let r = &c[at..];
                Some(r[..r.find("\n\n[").unwrap_or(r.len())].trim().to_string())
            })
            .filter(|_| {
                !self.messages[keep_from..]
                    .iter()
                    .any(|m| m.role == "user" && !m.content.starts_with('['))
            });
        ui.status("Context is getting full: summarizing earlier work…");
        // Leave room in the summary prompt for the instructions and the reply.
        let room_chars = self.backend.context_tokens().saturating_sub(1500).max(1000) * 3;
        let per_msg = (room_chars / (keep_from - 1).max(1)).clamp(300, 4000);
        let mut transcript = String::new();
        for m in &self.messages[1..keep_from] {
            let body = tools::truncate(&m.content, per_msg);
            match m.role.as_str() {
                "tool" => transcript.push_str(&format!(
                    "[tool {} result]\n{body}\n",
                    m.name.as_deref().unwrap_or("?")
                )),
                _ => {
                    transcript.push_str(&format!("[{}]\n{body}\n", m.role));
                    for c in &m.tool_calls {
                        let args = tools::truncate(&c.arguments.to_string(), 600);
                        transcript.push_str(&format!("(called {} {args})\n", c.name));
                    }
                }
            }
        }
        let transcript = tools::truncate(&transcript, room_chars);
        let ask = vec![
            Msg::new(
                "system",
                "You summarize a coding session so it can continue with less context.",
            ),
            Msg::new(
                "user",
                format!(
                    "Summarize this session for yourself in under 300 words: the user's goal, files read or changed \
                     (with paths), decisions, commands run and their results, and what remains to do.\n\n{transcript}"
                ),
            ),
        ];
        let turn = self.backend.complete(&ask, &json!([]), 800, &mut |_| {})?;
        let summary = prompt::strip_think(&turn.text);
        let mut text = format!(
            "[Summary of earlier work in this session]\n{}",
            summary.trim()
        );
        if let Some(r) = request {
            text.push_str(&format!(
                "\n\n{REQUEST_HEADER}\n{}",
                tools::truncate(&r, 6000)
            ));
        }
        if !self.todos.is_empty() {
            text.push_str(&format!(
                "\n\n[Current todo list]\n{}",
                tools::format_todos(&self.todos)
            ));
        }
        let mut kept = vec![self.messages[0].clone(), Msg::new("user", text)];
        // Keep user and assistant turns alternating.
        if self.messages[keep_from].role == "user" {
            kept.push(Msg::new(
                "assistant",
                "Understood. I'll continue from there.",
            ));
        }
        kept.extend(self.messages.drain(keep_from..));
        self.messages = kept;
        Ok(())
    }

    /// Cut the largest tool results (oldest first) until the context is under `limit` tokens.
    fn shrink_tool_results(&mut self, limit: usize) {
        for max_chars in [8000, 3000, 1000] {
            if self.context_used() <= limit {
                return;
            }
            for m in self.messages.iter_mut().filter(|m| m.role == "tool") {
                if m.content.chars().count() > max_chars {
                    m.content = tools::truncate(&m.content, max_chars);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Fake;
    impl Backend for Fake {
        fn complete(
            &mut self,
            _: &[Msg],
            _: &Value,
            _: u32,
            _: &mut dyn FnMut(&str),
        ) -> Result<Turn> {
            Ok(Turn {
                text: "did things".into(),
                finish: "stop".into(),
                ..Default::default()
            })
        }
        fn context_tokens(&self) -> usize {
            8192
        }
        fn model_name(&self) -> String {
            "fake".into()
        }
    }

    struct Quiet;
    impl Ui for Quiet {
        fn text(&mut self, _: &str) {}
        fn end_text(&mut self) {}
        fn tool_start(&mut self, _: &Call) {}
        fn tool_end(&mut self, _: &Call, _: ToolOutcome) {}
        fn confirm(&mut self, _: &str, _: &str) -> Approval {
            Approval::No
        }
        fn status(&mut self, _: &str) {}
        fn todos(&mut self, _: &[tools::Todo]) {}
        fn stats(&mut self, _: usize, _: usize, _: f32) {}
    }

    fn call(id: usize) -> Msg {
        Msg {
            role: "assistant".into(),
            tool_calls: vec![Call {
                id: format!("c{id}"),
                name: "read_file".into(),
                arguments: json!({"path": format!("f{id}.rs")}),
            }],
            ..Default::default()
        }
    }

    fn result(id: usize) -> Msg {
        Msg {
            role: "tool".into(),
            content: "x".repeat(3000),
            tool_call_id: Some(format!("c{id}")),
            name: Some("read_file".into()),
            ..Default::default()
        }
    }

    /// One request with many tool rounds (the last user message far back) still compacts,
    /// keeps the request, and never separates a tool result from its call.
    #[test]
    fn compacts_inside_a_long_tool_loop() {
        let mut a = Agent::new(Fake, Options::new(std::env::temp_dir()));
        a.messages.push(Msg::new("user", "earlier question"));
        a.messages.push(Msg::new("assistant", "earlier answer"));
        a.messages.push(Msg::new("user", "fix the parser"));
        for i in 0..20 {
            a.messages.push(call(i));
            a.messages.push(result(i));
        }
        let before = a.context_used();
        assert!(a.compact_if_needed(&mut Quiet).unwrap());
        assert!(
            a.context_used() < before / 2,
            "{} -> {}",
            before,
            a.context_used()
        );
        assert!(a.context_used() <= a.compact_threshold());
        assert!(a.messages[1].content.contains("fix the parser"));
        assert_eq!(a.messages[2].role, "assistant");
        for (i, m) in a.messages.iter().enumerate() {
            if m.role == "tool" {
                assert!(
                    !a.messages[i - 1].tool_calls.is_empty() || a.messages[i - 1].role == "tool"
                );
            }
        }

        // A second compaction still carries the request.
        for i in 20..40 {
            a.messages.push(call(i));
            a.messages.push(result(i));
        }
        assert!(a.compact_if_needed(&mut Quiet).unwrap());
        assert!(a.messages[1].content.contains("fix the parser"));
    }
}
