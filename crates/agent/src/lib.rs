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

pub mod input;
pub mod prompt;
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

/// Rough token count: ~3.5 characters per token for code and English.
pub fn estimate_tokens(text: &str) -> usize {
    text.chars().count() * 2 / 7 + 1
}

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
        let budget = self.backend.context_tokens();
        // Leave room for the reply and the next tool results.
        let limit = budget.saturating_sub(self.opts.max_tokens as usize / 2) * 3 / 4;
        if self.context_used() <= limit || self.messages.len() < 6 {
            return Ok(false);
        }
        self.compact(ui)?;
        Ok(true)
    }

    /// Replace everything but the system prompt and the latest exchange with a summary.
    pub fn compact(&mut self, ui: &mut dyn Ui) -> Result<()> {
        // Keep the newest messages, starting at a user message so tool results stay paired.
        let keep_from = self
            .messages
            .iter()
            .rposition(|m| m.role == "user")
            .filter(|&i| i > 1)
            .unwrap_or(self.messages.len());
        if keep_from <= 1 {
            return Ok(());
        }
        ui.status("Context is getting full: summarizing earlier work…");
        let mut transcript = String::new();
        for m in &self.messages[1..keep_from] {
            let body = tools::truncate(&m.content, 1500);
            match m.role.as_str() {
                "tool" => transcript.push_str(&format!(
                    "[tool {} result]\n{body}\n",
                    m.name.as_deref().unwrap_or("?")
                )),
                _ => {
                    transcript.push_str(&format!("[{}]\n{body}\n", m.role));
                    for c in &m.tool_calls {
                        transcript.push_str(&format!("(called {} {})\n", c.name, c.arguments));
                    }
                }
            }
        }
        let transcript = tools::truncate(&transcript, self.backend.context_tokens() * 2);
        let ask = vec![
            Msg::new(
                "system",
                "You summarize a coding session so it can continue with less context.",
            ),
            Msg::new(
                "user",
                format!(
                    "Summarize this session for yourself in under 250 words: the user's goal, files read or changed \
                     (with paths), decisions, commands run and their results, and what remains to do.\n\n{transcript}"
                ),
            ),
        ];
        let turn = self.backend.complete(&ask, &json!([]), 600, &mut |_| {})?;
        let summary = prompt::strip_think(&turn.text);
        let mut kept = vec![self.messages[0].clone()];
        kept.push(Msg::new(
            "user",
            format!("[Summary of earlier work in this session]\n{}", summary.trim()),
        ));
        kept.push(Msg::new(
            "assistant",
            "Understood. I'll continue from there.",
        ));
        kept.extend(self.messages.drain(keep_from..));
        self.messages = kept;
        if !self.todos.is_empty() {
            let list = tools::format_todos(&self.todos);
            self.messages
                .insert(1, Msg::new("user", format!("[Current todo list]\n{list}")));
        }
        Ok(())
    }
}
