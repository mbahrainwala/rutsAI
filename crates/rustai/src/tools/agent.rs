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
use crate::chat::session;
use crate::engine::worker::{Request, Target};
use crate::engine::{ChatMessage, Engine, Event, GenParams, GenStats, Image, ToolCall};

pub enum ToolMode {
    /// Plain generation.
    Off,
    /// Built-in tools, run here with this request's permissions.
    Builtin(super::Scope),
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
}

/// Start a turn. With tools off this is a plain engine request.
pub fn start(engine: &Engine, kit: &Arc<Toolkit>, turn: Turn) -> Request {
    let cancel = Arc::new(AtomicBool::new(false));
    if matches!(turn.mode, ToolMode::Off) {
        return engine.submit(
            turn.target,
            turn.messages,
            turn.images,
            None,
            turn.params,
            cancel,
        );
    }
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
const TOOL_HINT: &str = "You have tools. When one fits (calculations, unit or date math, reading or writing files, looking up current information), call it instead of working the answer out yourself, then answer from its result. You can create files with your file tools: never say you are unable to write files.";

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
                    .map(|c| c.function.arguments.to_string().len() / 3 + 10)
                    .sum::<usize>()
        })
        .sum::<usize>()
        + tools.to_string().len() / 3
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
        params,
        mode,
        prompt_budget,
    } = turn;
    let (ctx, client_tools): (Option<Ctx>, Option<Arc<Value>>) = match mode {
        ToolMode::Builtin(scope) => (Some(kit.ctx(scope)), None),
        ToolMode::Client(v) => (None, Some(v)),
        ToolMode::Off => unreachable!(),
    };
    let max_rounds = kit.policy.max_rounds;
    let mut active: Vec<&'static Tool> = Vec::new();
    if ctx.is_some() {
        active = select::select(&selection_query(&messages), kit.policy.max_tools);
        if let Some(f) = catalog::get(catalog::FIND_TOOLS) {
            active.push(f);
        }
        tracing::debug!(tools = ?active.iter().map(|t| t.name).collect::<Vec<_>>(), "tools offered");
        add_tool_hint(&mut messages);
    }
    let mut totals = Totals::default();
    let mut shown_text = false;
    let mut call_seq = 0usize;
    let started = Instant::now();

    for round in 0..=max_rounds {
        let tools_json = match &client_tools {
            Some(v) => Some(v.clone()),
            None if round < max_rounds => Some(Arc::new(definitions(&active))),
            None => None, // last round: answer with what you have
        };
        let mut req = engine.submit(
            target.clone(),
            messages.clone(),
            images.clone(),
            tools_json,
            params.clone(),
            cancel.clone(),
        );
        let mut filter = StreamFilter::new();
        let mut raw = String::new();
        let mut stats = None;
        let mut sep_pending = round > 0 && shown_text;
        while let Some(ev) = req.events.blocking_recv() {
            match ev {
                Event::Token(t) => {
                    raw.push_str(&t);
                    let visible = filter.push(&t);
                    if !visible.is_empty() {
                        if std::mem::take(&mut sep_pending) {
                            let _ = tx.send(Event::Token("\n\n".into()));
                        }
                        shown_text = true;
                        if tx.send(Event::Token(visible)).is_err() {
                            cancel.store(true, Ordering::Relaxed);
                        }
                    }
                }
                Event::Done(s) => {
                    stats = Some(s);
                    break;
                }
                Event::Error(e) => {
                    let _ = tx.send(Event::Error(e));
                    return;
                }
                other => {
                    let _ = tx.send(other);
                }
            }
        }
        let Some(stats) = stats else {
            let _ = tx.send(Event::Error("the engine stopped unexpectedly".into()));
            return;
        };
        totals.add(&stats);
        if stats.finish_reason == "cancelled" || cancel.load(Ordering::Relaxed) {
            let _ = tx.send(Event::Done(totals.stats("cancelled")));
            return;
        }
        tracing::debug!(round, finish = %stats.finish_reason, chars = raw.len(), "raw model output:\n{raw}");
        let (text, calls) = parse::extract(&raw);
        if calls.is_empty() {
            let tail = filter.finish(false);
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
            let (ok, output) = match catalog::get(&call.function.name) {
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
            // Fit the result into what's left of the prompt window.
            let used = estimate(&messages, &definitions(&active));
            let room_chars = prompt_budget.saturating_sub(used + 300) * 3;
            let limit = kit
                .policy
                .max_result_chars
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
}

#[cfg(test)]
mod tests {
    use super::*;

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
