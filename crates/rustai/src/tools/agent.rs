//! The tool loop: generate → if the model called tools, run them and feed back the results →
//! generate again, until it answers in plain text (or the round limit is reached, after which
//! it must answer without tools).
//!
//! Runs on its own thread so tools can block (network, file parsing) without stalling the
//! async server. Emits the same [`Event`]s as a plain generation, plus tool events, and only
//! streams text meant for the user (tool-call markup is filtered out).

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use serde_json::{Value, json};
use tokio::sync::mpsc::{UnboundedSender, unbounded_channel};

use super::parse::{self, StreamFilter};
use super::{Ctx, Tool, Toolkit, catalog, select, truncate};
use crate::chat::guard::{self, LoopGuard, Trip};
use crate::chat::{compact, session};
use crate::engine::worker::{Request, Target};
use crate::engine::{ChatMessage, Engine, Event, GenParams, GenStats, Image, ToolCall};

pub enum ToolMode {
    /// Plain generation.
    Off,
    /// Built-in tools, run here with this request's permissions, and how to pick the agent
    /// (see [`crate::chat::agents`]).
    Builtin(super::Scope, crate::chat::agents::Pick),
    /// Tools defined by an API client (OpenAI `tools`): calls are returned, not run.
    Client(Arc<Value>),
}

pub struct Turn {
    pub target: Target,
    /// The fitted prompt (system + history + new user message).
    pub messages: Vec<ChatMessage>,
    pub images: Vec<Image>,
    pub params: GenParams,
    pub mode: ToolMode,
    /// Prompt-token budget for this model (tool results are cut to fit).
    pub prompt_budget: usize,
    /// Older turns to summarize into the prompt before answering (automatic compaction).
    pub compact: Option<CompactJob>,
    /// Reasoning budget in tokens before the loop guard steps in (0: no length limit).
    pub think_budget: usize,
    /// Tools offered on every round on top of those picked for the request (the agent's).
    pub kit: &'static [&'static str],
    /// Shown to the user before the reply (e.g. which agent was picked).
    pub notice: Option<String>,
}

/// Older turns that didn't fit the prompt window, to be summarized in front of `messages`.
pub struct CompactJob {
    /// The turns the summary replaces (the conversation's first `plan.split` turns).
    pub older: Vec<ChatMessage>,
    pub plan: compact::Plan,
    pub compactor: Arc<compact::Compactor>,
    /// The model's prompt window, which each summary request must fit.
    pub budget: usize,
}

/// Start a turn on its own thread (compaction, loop guard, tools).
pub fn start(engine: &Engine, kit: &Arc<Toolkit>, turn: Turn) -> Request {
    let cancel = Arc::new(AtomicBool::new(false));
    let (tx, rx) = unbounded_channel();
    let engine = engine.clone();
    let kit = kit.clone();
    let flag = cancel.clone();
    std::thread::Builder::new()
        .name("tool-agent".into())
        .spawn(move || {
            let tx2 = tx.clone();
            if let Err(e) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                run(&engine, &kit, turn, &tx, &flag)
            })) {
                let msg = e
                    .downcast_ref::<String>()
                    .cloned()
                    .or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string()));
                let _ = tx2.send(Event::Error(format!(
                    "tool loop crashed: {}",
                    msg.unwrap_or_default()
                )));
            }
        })
        .expect("spawn tool thread");
    Request { events: rx, cancel }
}

/// Small models tend to do arithmetic "in their head" (and get it wrong) even with a calculator
/// offered; one sentence in the system prompt makes them reach for the tools.
const TOOL_HINT: &str = "You have tools. When one fits (calculations, unit or date math, reading or writing files, looking up current information), call it instead of working the answer out yourself, then answer from its result. To change part of an existing file use edit_file (old_text copied exactly from read_file, new_text to put in its place); create new files or rewrite whole ones with write_text_file. Never say you are unable to write files. If a tool you need is not in your list, call find_tools to get it (e.g. find_tools \"write file\") instead of giving up. When you write code, compile, run and test it with run_command, fix any errors and run it again before answering.";

/// Calculator-only rounds in a row before the model is asked for its answer.
const CALC_ROUNDS: usize = 12;

/// Reads of one file in a turn before the model is asked for its answer: paging a long file a
/// screen at a time instead of searching it can use up every round.
const READS_PER_FILE: usize = 20;

/// Exact repeats of a reading call in a turn before the model is asked for its answer.
const REPEATS: usize = 3;

/// Tools that save an office file of the answer: used only when the user asks for one (a model
/// otherwise saves a report into the user's folder unasked, even when told not to).
const FILE_MAKERS: &[&str] = &["excel_create", "doc_create"];

/// Whether a request asks for a file to be made: a spreadsheet, a document, something saved.
fn asks_for_file(request: &str) -> bool {
    let q = request.to_lowercase();
    [
        "spreadsheet",
        "excel",
        "xlsx",
        "workbook",
        "docx",
        "word doc",
        "word file",
        "a document",
        "save",
        "export",
        "download",
        "create a file",
        "make a file",
        "write a file",
        "into a file",
        "to a file",
        "put it in",
        "put this in",
        "put that in",
        "put the summary in",
    ]
    .iter()
    .any(|w| q.contains(w))
}

/// Tools that only read: the same call gives the same result, so a repeat is not run again.
const READ_ONLY: &[&str] = &[
    "read_file",
    "read_text_file",
    "read_files",
    "search_files",
    "find_files",
    "list_directory",
    "file_info",
    "pdf_to_text",
    "doc_to_text",
    "excel_to_text",
    "image_to_text",
    super::extract::NAME,
];

const ANSWER_NOW: &str = "Stop calling tools now. Write your final answer in words from what you \
already have, and say what you could not finish or check.";

fn add_tool_hint(messages: &mut Vec<ChatMessage>) {
    match messages.first_mut() {
        Some(m) if m.role == "system" => {
            if !m.content.contains(TOOL_HINT) {
                m.content = format!("{}\n\n{TOOL_HINT}", m.content.trim_end());
            }
        }
        _ => messages.insert(0, ChatMessage::new("system", TOOL_HINT)),
    }
}

/// Running totals across rounds.
#[derive(Default)]
struct Totals {
    input: usize,
    output: usize,
    gen_secs: f32,
    ttft_ms: Option<f32>,
    draft_acceptance: Option<f32>,
}

impl Totals {
    fn add(&mut self, s: &GenStats) {
        self.input = s.input_tokens;
        self.output += s.output_tokens;
        if s.tokens_per_sec > 0.0 {
            self.gen_secs += s.output_tokens as f32 / s.tokens_per_sec;
        }
        self.ttft_ms.get_or_insert(s.ttft_ms);
        if s.draft_acceptance.is_some() {
            self.draft_acceptance = s.draft_acceptance;
        }
    }

    fn stats(&self, finish: &str) -> GenStats {
        GenStats {
            input_tokens: self.input,
            output_tokens: self.output,
            ttft_ms: self.ttft_ms.unwrap_or(0.0),
            tokens_per_sec: if self.gen_secs > 0.0 {
                self.output as f32 / self.gen_secs
            } else {
                0.0
            },
            finish_reason: finish.into(),
            draft_acceptance: self.draft_acceptance,
        }
    }
}

fn definitions(tools: &[&Tool]) -> Value {
    Value::Array(tools.iter().map(|t| t.definition()).collect())
}

/// Text used to choose tools: the latest user message (plus the previous one if it's short,
/// e.g. "and in Paris?").
fn selection_query(messages: &[ChatMessage]) -> String {
    let users: Vec<&ChatMessage> = messages.iter().filter(|m| m.role == "user").collect();
    let Some(last) = users.last() else {
        return String::new();
    };
    let mut q = last.content.clone();
    if select::tokens(&q).len() < 4 && users.len() > 1 {
        q = format!("{} {}", users[users.len() - 2].content, q);
    }
    q
}

fn estimate(messages: &[ChatMessage], tools: &Value) -> usize {
    messages
        .iter()
        .map(|m| {
            session::estimate_tokens(m)
                + m.tool_calls
                    .iter()
                    .map(|c| session::text_tokens(&c.function.arguments.to_string()) + 10)
                    .sum::<usize>()
        })
        .sum::<usize>()
        + session::text_tokens(&tools.to_string())
}

/// Halve the longest tool result in `messages` (after the llama.cpp server said the prompt was
/// too long). False if none is long enough to be worth cutting.
fn shrink_largest_tool_result(messages: &mut [ChatMessage]) -> bool {
    let Some(m) = messages
        .iter_mut()
        .filter(|m| m.role == "tool")
        .max_by_key(|m| m.content.len())
        .filter(|m| m.content.chars().count() > 400)
    else {
        return false;
    };
    let keep = m.content.chars().count() / 2;
    m.content = truncate(&m.content, keep);
    true
}

/// llama-server's answer when the prompt doesn't fit its context window.
fn is_context_overflow(e: &str) -> bool {
    e.contains("exceeds the available context size")
        || e.contains("context size") && e.contains("exceed")
}

/// How one guarded generation ended.
enum Round {
    /// Finished normally (or cancelled by the user: see the stats' finish reason).
    Done(GenStats),
    /// The loop guard stopped it; whether the model reasons in think tags.
    Tripped(GenStats, Trip, bool),
    /// An error was already sent.
    Failed,
    /// The prompt didn't fit the context window (nothing sent yet): shrink it and retry.
    Overflow(String),
}

/// Run one generation, sending tokens to `out` (false = client gone) and other events to
/// `tx`, and stop it if the loop guard trips. The user's `cancel` stops it too.
#[allow(clippy::too_many_arguments)]
fn generate_guarded(
    engine: &Engine,
    target: &Target,
    messages: &[ChatMessage],
    images: &[Image],
    tools: Option<Arc<Value>>,
    params: &GenParams,
    think_budget: usize,
    cancel: &Arc<AtomicBool>,
    tx: &UnboundedSender<Event>,
    out: &mut dyn FnMut(String) -> bool,
) -> Round {
    // Our own flag, so a guard stop isn't mistaken for the user cancelling.
    let stop = Arc::new(AtomicBool::new(false));
    let mut req = engine.submit(
        target.clone(),
        messages.to_vec(),
        images.to_vec(),
        tools,
        params.clone(),
        stop.clone(),
    );
    let mut g = LoopGuard::new(think_budget);
    let mut trip: Option<(Trip, bool)> = None;
    while let Some(ev) = req.events.blocking_recv() {
        if cancel.load(Ordering::Relaxed) {
            stop.store(true, Ordering::Relaxed);
        }
        match ev {
            Event::Token(t) => {
                if trip.is_some() {
                    continue;
                }
                let tr = g.push(&t);
                if !out(t) {
                    cancel.store(true, Ordering::Relaxed);
                    stop.store(true, Ordering::Relaxed);
                }
                if let Some(tr) = tr {
                    tracing::info!(reason = tr.describe(), "loop guard stopped the generation");
                    tracing::debug!("text before the stop:\n{}", g.tail(1500));
                    stop.store(true, Ordering::Relaxed);
                    if g.in_think() {
                        // Close the reasoning so clients don't show the retry as thinking.
                        out("</think>".into());
                    }
                    trip = Some((tr, g.saw_think));
                }
            }
            Event::Done(s) => {
                return match trip {
                    Some((tr, saw)) if !cancel.load(Ordering::Relaxed) => {
                        Round::Tripped(s, tr, saw)
                    }
                    _ => Round::Done(s),
                };
            }
            Event::Error(e) if is_context_overflow(&e) => return Round::Overflow(e),
            Event::Error(e) => {
                let _ = tx.send(Event::Error(e));
                return Round::Failed;
            }
            other => {
                let _ = tx.send(other);
            }
        }
    }
    let _ = tx.send(Event::Error("the engine stopped unexpectedly".into()));
    Round::Failed
}

/// Tell the user, and ask the model once more for a direct answer.
fn retry_after_trip(
    messages: &mut [ChatMessage],
    trip: Trip,
    saw_think: bool,
    tx: &UnboundedSender<Event>,
) {
    let _ = tx.send(Event::Status(format!(
        "{}; asking for a direct answer",
        trip.describe()
    )));
    let _ = tx.send(Event::Token("\n\n".into()));
    if let Some(m) = messages.iter_mut().rev().find(|m| m.role == "user") {
        m.content.push_str(guard::retry_nudge(saw_think));
    }
}

/// Summarize `job.older` (extending a cached summary when there is one), in chunks that fit
/// the prompt window. Each step is cached. `None` if the model failed or was cancelled.
fn summarize(
    engine: &Engine,
    target: &Target,
    params: &GenParams,
    job: &CompactJob,
    tx: &UnboundedSender<Event>,
    cancel: &Arc<AtomicBool>,
) -> Option<String> {
    let (start, mut summary) = match &job.plan.cached {
        Some((n, s)) => (*n, Some(s.clone())),
        None => (0, None),
    };
    if start >= job.older.len() {
        return summary;
    }
    let hashes = compact::prefix_hashes(&job.older);
    let rest = &job.older[start..];
    let parts = compact::chunks(rest, job.budget);
    let n = parts.len();
    for (i, r) in parts.into_iter().enumerate() {
        let _ = tx.send(Event::Status(if n > 1 {
            format!(
                "Context full: summarizing earlier conversation ({}/{n})…",
                i + 1
            )
        } else {
            "Context full: summarizing earlier conversation…".into()
        }));
        let turns: Vec<ChatMessage> = rest[r.clone()]
            .iter()
            .map(|m| compact::fit_message(m, job.budget))
            .collect();
        let ask = compact::summary_request(summary.as_deref(), &turns);
        let p = GenParams {
            // Reasoning models think first: leave room for that on top of the summary.
            max_new_tokens: (compact::SUMMARY_TOKENS * 2) as u32,
            temperature: 0.2,
            ..params.clone()
        };
        let mut req = engine.submit(target.clone(), ask, Vec::new(), None, p, cancel.clone());
        let mut text = String::new();
        let mut done = false;
        while let Some(ev) = req.events.blocking_recv() {
            match ev {
                Event::Token(t) => text.push_str(&t),
                Event::Done(s) => {
                    done = s.finish_reason != "cancelled";
                    break;
                }
                Event::Error(e) => {
                    tracing::warn!("summary failed: {e}");
                    return None;
                }
                Event::Status(s) => {
                    let _ = tx.send(Event::Status(s));
                }
                _ => {}
            }
        }
        let s = agent_strip_think(&text);
        if !done || s.is_empty() || cancel.load(Ordering::Relaxed) {
            return None;
        }
        // Keep it within its prompt allowance.
        let s = truncate(&s, compact::SUMMARY_TOKENS * 3);
        job.compactor.put(hashes[start + r.end], s.clone());
        summary = Some(s);
    }
    summary
}

fn agent_strip_think(s: &str) -> String {
    ::agent::prompt::strip_think(s)
}

fn run(
    engine: &Engine,
    kit: &Toolkit,
    turn: Turn,
    tx: &UnboundedSender<Event>,
    cancel: &Arc<AtomicBool>,
) {
    let Turn {
        target,
        mut messages,
        images,
        mut params,
        mode,
        prompt_budget,
        compact,
        think_budget,
        kit: agent_kit,
        notice,
    } = turn;
    if let Some(n) = notice {
        let _ = tx.send(Event::Status(n));
    }
    if let Some(job) = compact {
        match summarize(engine, &target, &params, &job, tx, cancel) {
            Some(summary) => compact::insert_summary(&mut messages, &summary),
            None if cancel.load(Ordering::Relaxed) => {
                let _ = tx.send(Event::Done(Totals::default().stats("cancelled")));
                return;
            }
            None => {
                let _ = tx.send(Event::Status(format!(
                    "could not summarize; {} older messages left out",
                    job.older.len()
                )));
            }
        }
    }
    let (ctx, client_tools): (Option<Ctx>, Option<Arc<Value>>) = match mode {
        ToolMode::Builtin(scope, _) => (Some(kit.ctx(scope)), None),
        ToolMode::Client(v) => (None, Some(v)),
        ToolMode::Off => {
            // Plain generation: pass the reply through, watching for loops. After a conversation
            // with tool calls (the coding agent's last step, which offers no tools) a model may
            // still write call markup out of habit: hide it rather than show it as the answer.
            let used_tools = messages
                .iter()
                .any(|m| !m.tool_calls.is_empty() || m.role == "tool");
            let mut totals = Totals::default();
            let mut retried = false;
            loop {
                let mut filter = StreamFilter::new();
                let mut out = |t: String| {
                    let visible = if used_tools { filter.push(&t) } else { t };
                    visible.is_empty() || tx.send(Event::Token(visible)).is_ok()
                };
                let r = generate_guarded(
                    engine,
                    &target,
                    &messages,
                    &images,
                    None,
                    &params,
                    think_budget,
                    cancel,
                    tx,
                    &mut out,
                );
                match r {
                    Round::Done(s) => {
                        totals.add(&s);
                        if used_tools {
                            let hid_call = filter.in_call();
                            let tail = filter.finish(false);
                            if !tail.is_empty() {
                                let _ = tx.send(Event::Token(tail));
                            }
                            if hid_call {
                                let _ = tx.send(Event::Status(
                                    "(left out a tool call: no tools are offered on this step)"
                                        .into(),
                                ));
                            }
                        }
                        let _ = tx.send(Event::Done(totals.stats(&s.finish_reason)));
                        return;
                    }
                    Round::Failed => return,
                    Round::Overflow(e) => {
                        if shrink_largest_tool_result(&mut messages) {
                            continue;
                        }
                        let _ = tx.send(Event::Error(e));
                        return;
                    }
                    Round::Tripped(s, trip, saw_think) => {
                        totals.add(&s);
                        if retried || cancel.load(Ordering::Relaxed) {
                            let _ = tx.send(Event::Done(totals.stats("stop")));
                            return;
                        }
                        retried = true;
                        retry_after_trip(&mut messages, trip, saw_think, tx);
                        // Asking in the prompt isn't enough for every model: switch reasoning
                        // off for the retry, or it deliberates again and trips a second time.
                        params.no_think |= saw_think;
                    }
                }
            }
        }
    };
    let max_rounds = kit.policy.max_rounds;
    let mut active: Vec<&'static Tool> = Vec::new();
    if ctx.is_some() {
        active = select::select(&selection_query(&messages), kit.policy.max_tools);
        // The agent's own tools come every time, whatever the request's words.
        for t in agent_kit.iter().filter_map(|n| catalog::get(n)) {
            if !active.iter().any(|a| a.name == t.name) {
                active.push(t);
            }
        }
        if !asks_for_file(&selection_query(&messages)) {
            active.retain(|t| !FILE_MAKERS.contains(&t.name));
        }
        if let Some(f) = catalog::get(catalog::FIND_TOOLS) {
            active.push(f);
        }
        tracing::debug!(tools = ?active.iter().map(|t| t.name).collect::<Vec<_>>(), "tools offered");
        add_tool_hint(&mut messages);
    }
    let mut totals = Totals::default();
    let mut shown_text = false;
    let mut call_seq = 0usize;
    // The loop guard retries once per turn.
    let mut retried = false;
    let started = Instant::now();
    // Rounds in a row that only ran the calculator: a model that keeps recomputing has lost its
    // way, and is asked for its answer.
    let mut calc_streak = 0usize;
    // Asked to answer now without tools (out of rounds, or going round in circles); asked once.
    let mut must_answer = false;
    // Reading calls made this turn (name and arguments), reads per file, and exact repeats.
    let mut seen_calls: std::collections::HashSet<String> = Default::default();
    let mut file_reads: std::collections::HashMap<String, usize> = Default::default();
    let mut repeats = 0usize;

    // One round more than max_rounds: the extra one asks for the answer when the model is
    // still calling tools at the last round.
    for round in 0..=max_rounds + 1 {
        let mut tools_json = match &client_tools {
            Some(v) => Some(v.clone()),
            None if round < max_rounds && !must_answer => Some(Arc::new(definitions(&active))),
            None => None, // last round: answer with what you have
        };
        let mut filter;
        let mut raw;
        let mut sep_pending = round > 0 && shown_text;
        let stats = loop {
            filter = StreamFilter::new();
            raw = String::new();
            let mut out = |t: String| {
                raw.push_str(&t);
                let visible = filter.push(&t);
                if visible.is_empty() {
                    return true;
                }
                if std::mem::take(&mut sep_pending) {
                    let _ = tx.send(Event::Token("\n\n".into()));
                }
                shown_text = true;
                tx.send(Event::Token(visible)).is_ok()
            };
            match generate_guarded(
                engine,
                &target,
                &messages,
                &images,
                tools_json.clone(),
                &params,
                think_budget,
                cancel,
                tx,
                &mut out,
            ) {
                Round::Done(s) => break s,
                Round::Failed => return,
                Round::Overflow(e) => {
                    // The estimate was short: cut the biggest tool result and try again.
                    if shrink_largest_tool_result(&mut messages) {
                        tracing::info!("prompt over the context window; shortened a tool result");
                        continue;
                    }
                    let _ = tx.send(Event::Error(e));
                    return;
                }
                Round::Tripped(s, trip, saw_think) => {
                    totals.add(&s);
                    if cancel.load(Ordering::Relaxed) || (retried && must_answer) {
                        let _ = tx.send(Event::Done(totals.stats("stop")));
                        return;
                    }
                    if retried {
                        // Tripped again: one last try, without tools or reasoning.
                        tracing::info!("loop guard tripped again; asking for the answer");
                        messages.push(ChatMessage::new("user", ANSWER_NOW));
                        must_answer = true;
                        params.no_think = true;
                        tools_json = None;
                        continue;
                    }
                    retried = true;
                    retry_after_trip(&mut messages, trip, saw_think, tx);
                    // Asking in the prompt isn't enough for every model (Qwen4 ignores
                    // /no_think): switch reasoning off for the rest of the turn, or it
                    // deliberates again and trips a second time with no answer.
                    params.no_think |= saw_think;
                }
            }
        };
        totals.add(&stats);
        if stats.finish_reason == "cancelled" || cancel.load(Ordering::Relaxed) {
            let _ = tx.send(Event::Done(totals.stats("cancelled")));
            return;
        }
        tracing::debug!(round, finish = %stats.finish_reason, chars = raw.len(), "raw model output:\n{raw}");
        let (text, calls) = parse::extract(&raw);
        // Out of tool rounds but the model still calls tools: ask once for the answer in words,
        // then stop rather than run them.
        let out_of_rounds =
            !calls.is_empty() && client_tools.is_none() && (round >= max_rounds || must_answer);
        if out_of_rounds && !must_answer {
            tracing::info!(
                round,
                "out of tool rounds; asking for the answer without tools"
            );
            filter.finish(true);
            if !text.trim().is_empty() {
                messages.push(ChatMessage::new("assistant", text.trim()));
            }
            messages.push(ChatMessage::new("user", ANSWER_NOW));
            must_answer = true;
            continue;
        }
        if out_of_rounds {
            let _ = tx.send(Event::Status(format!(
                "stopped after {max_rounds} tool rounds (tools.max_rounds in config.toml)"
            )));
        }
        if calls.is_empty() || out_of_rounds {
            let tail = filter.finish(out_of_rounds);
            if !tail.is_empty() {
                if sep_pending {
                    let _ = tx.send(Event::Token("\n\n".into()));
                }
                let _ = tx.send(Event::Token(tail));
            }
            let _ = tx.send(Event::Done(totals.stats(&stats.finish_reason)));
            return;
        }
        filter.finish(true);
        let calls: Vec<ToolCall> = calls
            .into_iter()
            .map(|c| {
                call_seq += 1;
                let args = match c.arguments {
                    Value::Object(_) => c.arguments,
                    Value::Null => json!({}),
                    other => json!({ "input": other }),
                };
                ToolCall::new(format!("call_{call_seq}"), c.name, args)
            })
            .collect();

        let Some(ctx) = &ctx else {
            // Client-defined tools: hand the calls back.
            let _ = tx.send(Event::ClientToolCalls(calls));
            let _ = tx.send(Event::Done(totals.stats("tool_calls")));
            return;
        };

        messages.push(ChatMessage {
            role: "assistant".into(),
            content: text,
            tool_calls: calls.clone(),
            ..Default::default()
        });
        for call in &calls {
            if cancel.load(Ordering::Relaxed) || tx.is_closed() {
                let _ = tx.send(Event::Done(totals.stats("cancelled")));
                return;
            }
            let _ = tx.send(Event::ToolCall(call.clone()));
            let t0 = Instant::now();
            // The reply hit the token limit inside this call: its arguments are incomplete
            // (half a file), so don't run it; tell the model how to fit it in.
            let cut_off =
                stats.finish_reason == "length" && calls.last().is_some_and(|c| c.id == call.id);
            let read_only = READ_ONLY.contains(&call.function.name.as_str());
            let repeat = read_only
                && !seen_calls.insert(format!("{}{}", call.function.name, call.function.arguments));
            if read_only
                && call.function.name != "search_files"
                && let Some(path) = call.function.arguments.get("path").and_then(Value::as_str)
            {
                *file_reads.entry(path.to_lowercase()).or_default() += 1;
            }
            repeats += repeat as usize;
            let (ok, output) = match catalog::get(&call.function.name) {
                Some(t)
                    if FILE_MAKERS.contains(&t.name)
                        && !asks_for_file(&selection_query(&messages)) =>
                {
                    (
                        false,
                        "Error: the user did not ask for a file. Give the answer in your reply; \
                         you may offer to save it as a file."
                            .to_string(),
                    )
                }
                Some(_) if repeat => (
                    false,
                    "Error: you already made this exact call; its result is earlier in this \
                     conversation. Use that result, try something different, or answer."
                        .to_string(),
                ),
                Some(_) if cut_off => (
                    false,
                    format!(
                        "Error: this {} call was cut off: the reply reached the limit of {} tokens \
                         before the call was complete, so it was not run. Send less per call: \
                         write a long file in parts (write_text_file with the first part, then \
                         more write_text_file calls with append=true), or change it piece by \
                         piece with edit_file.",
                        call.function.name, params.max_new_tokens
                    ),
                ),
                // Needs the model, so it runs here rather than as a plain tool.
                Some(tool) if tool.name == super::extract::NAME => {
                    if !active.iter().any(|a| a.name == tool.name) {
                        active.push(tool);
                    }
                    match ctx.policy.check(tool, &ctx.scope).and_then(|_| {
                        super::extract::run(
                            engine,
                            &target,
                            &params,
                            ctx,
                            &call.function.arguments,
                            tx,
                            cancel,
                        )
                    }) {
                        Ok(out) => (true, out),
                        Err(e) => (false, format!("Error: {e:#}")),
                    }
                }
                Some(tool) => {
                    if tool.name == catalog::FIND_TOOLS {
                        let q = call
                            .function
                            .arguments
                            .get("query")
                            .and_then(Value::as_str)
                            .unwrap_or("");
                        for t in select::select(q, 8) {
                            if !active.iter().any(|a| a.name == t.name) {
                                active.push(t);
                            }
                        }
                    } else if !active.iter().any(|a| a.name == tool.name) {
                        active.push(tool); // the model knew it by name: keep offering it
                    }
                    super::run(ctx, tool, &call.function.arguments)
                }
                None => (
                    false,
                    format!(
                        "Error: there is no tool named '{}'. Available: {}. Use find_tools to search for others.",
                        call.function.name,
                        active.iter().map(|t| t.name).collect::<Vec<_>>().join(", ")
                    ),
                ),
            };
            tracing::info!(tool = %call.function.name, ok, ms = t0.elapsed().as_millis() as u64, chars = output.len(), "tool call");
            tracing::debug!(tool = %call.function.name, "tool output:\n{output}");
            // Fit the result into what's left of the prompt window.
            let used = estimate(&messages, &definitions(&active));
            // Characters that fit, at this output's own characters-per-token (number-heavy
            // documents take far more tokens per character than prose).
            let room_tokens = prompt_budget.saturating_sub(used + 300);
            let out_tokens = session::text_tokens(&output).max(1);
            let room_chars = (room_tokens as u128 * output.chars().count().max(1) as u128
                / out_tokens as u128) as usize;
            // A tool call asking for more (read_file maxChars=40000) may go past the usual cap,
            // as far as the window allows.
            // extract_documents' table is the whole point of calling it: let it use the room.
            let asked = if call.function.name == super::extract::NAME {
                120_000
            } else {
                call.function
                    .arguments
                    .get("maxChars")
                    .and_then(Value::as_u64)
                    .unwrap_or(0) as usize
            };
            let limit = kit
                .policy
                .max_result_chars
                .max(asked.min(200_000))
                .min(room_chars / calls.len().max(1))
                .max(200);
            let output = truncate(&output, limit);
            let _ = tx.send(Event::ToolResult {
                id: call.id.clone(),
                name: call.function.name.clone(),
                ok,
                output: output.clone(),
            });
            messages.push(ChatMessage::tool_result(call, output));
        }
        let calc_only = calls
            .iter()
            .all(|c| matches!(c.function.name.as_str(), "calculate" | "batch_calculate"));
        calc_streak = if calc_only { calc_streak + 1 } else { 0 };
        let circling = repeats >= REPEATS || file_reads.values().any(|&n| n >= READS_PER_FILE);
        if circling && client_tools.is_none() && !must_answer {
            tracing::info!(
                round,
                repeats,
                "repeated or endless reading; asking for the answer"
            );
            messages.push(ChatMessage::new("user", ANSWER_NOW));
            must_answer = true;
            continue;
        }
        if calc_streak >= CALC_ROUNDS && client_tools.is_none() && !must_answer {
            tracing::info!(
                round,
                "calculator-only rounds in a row; asking for the answer"
            );
            messages.push(ChatMessage::new("user", ANSWER_NOW));
            must_answer = true;
            continue;
        }
        if estimate(&messages, &definitions(&active)) + 200 > prompt_budget {
            // No room for another round of tool output: answer now.
            tracing::debug!("prompt window nearly full; final round without tools");
            active.clear();
        }
        tracing::debug!(
            round,
            secs = started.elapsed().as_secs_f32(),
            "tool round done"
        );
    }
    // Every round ran tools (client tools have no last-round cut): end the turn properly.
    let _ = tx.send(Event::Status(format!(
        "stopped after {max_rounds} tool rounds (tools.max_rounds in config.toml)"
    )));
    let _ = tx.send(Event::Done(totals.stats("stop")));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn office_files_only_when_asked() {
        assert!(asks_for_file("Put the summary in a spreadsheet please"));
        assert!(asks_for_file("save this as a Word document"));
        assert!(asks_for_file("export it to Excel"));
        assert!(!asks_for_file(
            "Compare his slips with the return. Read 'a.pdf'. Make a table: item, amount."
        ));
        assert!(!asks_for_file("List the files in this folder"));
    }

    #[test]
    fn query_uses_previous_message_when_short() {
        let m = |r: &str, c: &str| ChatMessage::new(r, c);
        let msgs = vec![
            m("user", "what time is it in Tokyo"),
            m("assistant", "10:00"),
            m("user", "and Paris?"),
        ];
        assert!(selection_query(&msgs).contains("Tokyo"));
    }
}
