//! rustAI — a local AI assistant that runs open-weight LLMs on the Intel NPU.

mod app;
mod chat;
mod config;
mod device;
mod engine;
mod images;
mod models;
mod paths;
mod runtime;
mod server;
mod spinner;
mod tools;

use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use anyhow::{Result, bail};
use clap::{Parser, Subcommand};

use crate::app::App;
use crate::chat::store::Conversation;
use crate::config::Config;
use crate::engine::{ChatMessage, Event, GenStats};
use crate::models::{Progress, PullOptions, Registry};
use crate::paths::Paths;
use crate::tools::Scope;
use crate::tools::agent::ToolMode;

#[derive(Parser)]
#[command(
    name = "rustai",
    version,
    about = "Local AI assistant that runs open-weight LLMs on the Intel NPU"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Install the OpenVINO GenAI runtime and the model-conversion venv
    Setup {
        /// Use an already-downloaded openvino_genai_windows_*.zip instead of downloading
        #[arg(long)]
        archive: Option<PathBuf>,
        /// Skip the Python venv (only pre-converted OpenVINO repos can then be pulled)
        #[arg(long)]
        skip_venv: bool,
    },
    /// Show runtime, NPU and converter status
    Doctor,
    /// Download a Hugging Face model and convert it for the NPU (INT4)
    Pull {
        /// Repo id, e.g. Qwen/Qwen2.5-7B-Instruct or OpenVINO/Qwen2.5-7B-Instruct-int4-cw-ov
        repo: String,
        /// Try even if the architecture is not on the tested list
        #[arg(long)]
        force: bool,
        /// Allow the repo's custom Python modeling code during conversion
        #[arg(long)]
        trust_remote_code: bool,
        /// Keep the original checkpoint after conversion
        #[arg(long)]
        keep_source: bool,
        /// Make this the default model
        #[arg(long)]
        default: bool,
        /// Where it runs: npu (dense text models), cpu or igpu. Default: automatic
        #[arg(long, value_enum)]
        device: Option<device::Device>,
    },
    /// Move an installed model to another device (npu, cpu, igpu)
    Device {
        id: String,
        #[arg(value_enum)]
        device: device::Device,
        /// Allow a device that is not recommended for this model
        #[arg(long)]
        force: bool,
    },
    /// List installed models
    List,
    /// Remove an installed model
    Rm { id: String },
    /// Set the default model
    Default { id: String },
    /// Interactive chat in the terminal
    Chat {
        #[arg(short, long)]
        model: Option<String>,
        #[arg(short, long)]
        persona: Option<String>,
        /// Resume a saved conversation (id or id prefix)
        #[arg(short, long)]
        resume: Option<String>,
        /// Don't let the model call built-in tools
        #[arg(long)]
        no_tools: bool,
    },
    /// One-shot question (not saved)
    Ask {
        prompt: Vec<String>,
        #[arg(short, long)]
        model: Option<String>,
        #[arg(short, long)]
        persona: Option<String>,
        /// Attach an image file (vision-language models); repeatable
        #[arg(short, long)]
        image: Vec<PathBuf>,
        /// Don't let the model call built-in tools
        #[arg(long)]
        no_tools: bool,
    },
    /// Run the OpenAI-compatible API and web UI
    Serve {
        #[arg(long)]
        host: Option<String>,
        #[arg(long)]
        port: Option<u16>,
    },
    /// Show the server API key, creating one if needed (--rotate replaces it)
    ApiKey {
        #[arg(long)]
        rotate: bool,
        /// Remove the key (server becomes open again)
        #[arg(long, conflicts_with = "rotate")]
        clear: bool,
    },
    /// Manage personas (system prompts)
    Persona {
        #[command(subcommand)]
        cmd: PersonaCmd,
    },
}

#[derive(Subcommand)]
enum PersonaCmd {
    List,
    Set { name: String, prompt: Vec<String> },
    Rm { name: String },
}

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "warn".into()),
        )
        .with_writer(std::io::stderr)
        .init();
    let cli = Cli::parse();
    let paths = Paths::resolve()?;
    let mut config = Config::load(&paths)?;

    match cli.cmd {
        Cmd::Setup { archive, skip_venv } => runtime::setup(&paths, archive, skip_venv),
        Cmd::Doctor => runtime::doctor(&paths),
        Cmd::Pull {
            repo,
            force,
            trust_remote_code,
            keep_source,
            default,
            device,
        } => {
            let log = |s: &str| println!("{s}");
            let progress = Progress {
                log: &log,
                interactive: true,
            };
            let entry = models::pull(
                &paths,
                &repo,
                &PullOptions {
                    force,
                    trust_remote_code,
                    keep_source,
                    device,
                },
                progress,
            )?;
            println!(
                "✓ Installed '{}' ({:.2} GB, runs on {}) at {}",
                entry.id,
                gb(entry.size_bytes),
                entry.device.as_str().to_uppercase(),
                entry.path.display()
            );
            if default || config.default_model.is_none() {
                config.default_model = Some(entry.id.clone());
                config.save(&paths)?;
                println!("  Default model: {}", entry.id);
            }
            println!("  Start chatting: rustai chat --model {}", entry.id);
            Ok(())
        }
        Cmd::List => {
            let reg = Registry::load(&paths)?;
            if reg.models.is_empty() {
                println!(
                    "No models installed. Try: rustai pull OpenVINO/Qwen2.5-1.5B-Instruct-int4-cw-ov"
                );
            }
            for m in &reg.models {
                let star = if config.default_model.as_deref() == Some(&m.id) {
                    "*"
                } else {
                    " "
                };
                let kind = match (m.kind, m.moe) {
                    (device::ModelKind::Vlm, _) => "vision",
                    (_, true) => "moe",
                    _ => "text",
                };
                println!(
                    "{star} {:<36} {:>7.2} GB  {:<4} {:<6} {:<14} {}",
                    m.id,
                    gb(m.size_bytes),
                    m.device.as_str(),
                    kind,
                    m.model_type,
                    m.repo
                );
            }
            Ok(())
        }
        Cmd::Rm { id } => {
            let m = models::remove(&paths, &id)?;
            if config.default_model.as_deref() == Some(&m.id) {
                config.default_model = None;
                config.save(&paths)?;
            }
            println!("Removed {}", m.id);
            Ok(())
        }
        Cmd::Device { id, device, force } => {
            let (m, notes) = models::set_device(&paths, &id, device, force)?;
            for n in notes {
                println!("! {n}");
            }
            println!(
                "'{}' now runs on {} (a running server switches on the model's next use)",
                m.id,
                m.device.as_str().to_uppercase()
            );
            Ok(())
        }
        Cmd::Default { id } => {
            let reg = Registry::load(&paths)?;
            let m = reg.resolve(Some(&id), None)?;
            config.default_model = Some(m.id.clone());
            config.save(&paths)?;
            println!("Default model: {}", m.id);
            Ok(())
        }
        Cmd::ApiKey { rotate, clear } => {
            if clear {
                config.server.api_key = None;
                config.save(&paths)?;
                println!("API key removed. Restart `rustai serve` to apply.");
            } else {
                if rotate || config.server.api_key.is_none() {
                    let key = format!(
                        "rai_{}{}",
                        uuid::Uuid::new_v4().simple(),
                        uuid::Uuid::new_v4().simple()
                    );
                    config.server.api_key = Some(key);
                    config.save(&paths)?;
                    println!(
                        "New API key saved to {}. Restart `rustai serve` to apply.",
                        paths.config().display()
                    );
                }
                println!("{}", config.server.api_key.as_deref().unwrap_or_default());
                println!(
                    "Client: rai server add <name> http://<this-host>:{} --key <key>",
                    config.server.port
                );
            }
            Ok(())
        }
        Cmd::Persona { cmd } => {
            let store = chat::store::Store::open(&paths.db())?;
            match cmd {
                PersonaCmd::List => {
                    for p in store.personas()? {
                        println!("{:<12} {}", p.name, p.system_prompt);
                    }
                }
                PersonaCmd::Set { name, prompt } => {
                    store.set_persona(&name.to_lowercase(), &prompt.join(" "))?
                }
                PersonaCmd::Rm { name } => {
                    if !store.delete_persona(&name)? {
                        bail!("no persona '{name}'");
                    }
                }
            }
            Ok(())
        }
        Cmd::Ask {
            prompt,
            model,
            persona,
            image,
            no_tools,
        } => {
            let app = App::start(paths, config)?;
            let model = app.model(model.as_deref())?;
            let persona = persona.unwrap_or_else(|| app.config.default_persona.clone());
            let system = app.store.persona(&persona)?.map(|p| p.system_prompt);
            let history = vec![ChatMessage::new("user", prompt.join(" "))];
            let images = image
                .iter()
                .map(|p| {
                    std::fs::read(p)
                        .map_err(anyhow::Error::from)
                        .and_then(|b| images::from_bytes(&b))
                })
                .collect::<Result<Vec<_>>>()?;
            let tools = if no_tools {
                ToolMode::Off
            } else {
                app.builtin_tools(Scope::local())
            };
            let (req, _) = app.generate(
                &model,
                system.as_deref(),
                &history,
                images,
                app.default_params(),
                tools,
            )?;
            let (_, stats) = print_stream(req)?;
            print_stats(&stats);
            Ok(())
        }
        Cmd::Chat {
            model,
            persona,
            resume,
            no_tools,
        } => {
            let app = App::start(paths, config)?;
            repl(&app, model, persona, resume, !no_tools)
        }
        Cmd::Serve { host, port } => {
            let host = host.unwrap_or_else(|| config.server.host.clone());
            let port = port.unwrap_or(config.server.port);
            let app = App::start(paths, config)?;
            tokio::runtime::Runtime::new()?.block_on(server::serve(app, &host, port))
        }
    }
}

fn gb(b: u64) -> f64 {
    b as f64 / 1e9
}

/// Cancel flag of the generation in progress, for the Ctrl-C handler.
static CURRENT: Mutex<Option<Arc<AtomicBool>>> = Mutex::new(None);

fn install_ctrlc() {
    let _ = ctrlc::set_handler(|| {
        if let Some(flag) = CURRENT.lock().unwrap().as_ref() {
            flag.store(true, Ordering::Relaxed);
        } else {
            std::process::exit(130);
        }
    });
}

/// Print tokens as they arrive. Returns the full text and stats (finish_reason "cancelled" on Ctrl-C).
fn print_stream(req: engine::worker::Request) -> Result<(String, GenStats)> {
    install_ctrlc();
    *CURRENT.lock().unwrap() = Some(req.cancel.clone());
    let mut events = req.events;
    let mut text = String::new();
    let mut result = Err(anyhow::anyhow!("generation ended unexpectedly"));
    let mut out = std::io::stdout();
    // Whether the cursor is at the start of a line (tool lines go on their own lines).
    let mut at_line_start = true;
    let mut thinking = false;
    let spinner = spinner::Spinner::start("thinking…");
    while let Some(ev) = events.blocking_recv() {
        spinner.stop();
        match ev {
            Event::Status(s) => {
                if !at_line_start {
                    println!();
                }
                eprintln!("\x1b[2m{s}\x1b[0m");
                at_line_start = true;
                spinner.resume("thinking…");
            }
            Event::Token(t) => {
                text.push_str(&t);
                print!("{}", style_think(&t, &mut thinking));
                out.flush().ok();
                at_line_start = t.ends_with('\n');
                spinner.idle();
            }
            Event::ToolCall(c) => {
                if !at_line_start {
                    println!();
                }
                eprintln!(
                    "\x1b[36m⚙ {}({})\x1b[0m",
                    c.function.name,
                    compact_args(&c.function.arguments)
                );
                at_line_start = true;
                spinner.resume("running tool…");
            }
            Event::ToolResult { ok, output, .. } => {
                let first: String = output
                    .lines()
                    .find(|l| !l.trim().is_empty())
                    .unwrap_or("")
                    .chars()
                    .take(110)
                    .collect();
                let more = if output.lines().filter(|l| !l.trim().is_empty()).count() > 1 {
                    " …"
                } else {
                    ""
                };
                eprintln!(
                    "\x1b[{}m  ↳ {first}{more}\x1b[0m",
                    if ok { "2" } else { "33" }
                );
                spinner.resume("thinking…");
            }
            Event::ClientToolCalls(_) => {}
            Event::Done(s) => {
                result = Ok(s);
                break;
            }
            Event::Error(e) => {
                result = Err(anyhow::anyhow!(e));
                break;
            }
        }
    }
    drop(spinner);
    *CURRENT.lock().unwrap() = None;
    println!();
    result.map(|s| (text, s))
}

/// `{"expression": "2+2", "x": 3}` → `expression="2+2", x=3` (shortened).
fn compact_args(v: &serde_json::Value) -> String {
    let s = match v.as_object() {
        Some(o) => o
            .iter()
            .map(|(k, v)| match v {
                serde_json::Value::String(s) => format!("{k}={s:?}"),
                v => format!("{k}={v}"),
            })
            .collect::<Vec<_>>()
            .join(", "),
        None => v.to_string(),
    };
    if s.chars().count() > 120 {
        format!("{}…", s.chars().take(120).collect::<String>())
    } else {
        s
    }
}

fn print_stats(s: &GenStats) {
    eprintln!(
        "\x1b[2m[{} prompt + {} generated tokens · {:.1} tok/s · first token {:.2}s{}]\x1b[0m",
        s.input_tokens,
        s.output_tokens,
        s.tokens_per_sec,
        s.ttft_ms / 1000.0,
        if s.finish_reason == "cancelled" {
            " · stopped"
        } else {
            ""
        }
    );
}

const HELP: &str = "Commands:
  /new                 start a new conversation
  /history             list recent conversations
  /resume <id>         continue a saved conversation
  /persona [name]      show personas or switch this conversation's persona
  /model [id]          show models or switch this conversation's model
  /regen               regenerate the last answer
  /tools [on|off]      let the model call built-in tools (math, web, files…)
  /exit                quit          (Ctrl-C stops a running answer)";

fn repl(
    app: &App,
    model: Option<String>,
    persona: Option<String>,
    resume: Option<String>,
    mut use_tools: bool,
) -> Result<()> {
    let mut conv: Conversation = match resume {
        Some(id) => app
            .store
            .conversation(&id)?
            .ok_or_else(|| anyhow::anyhow!("no conversation '{id}'"))?,
        None => {
            let model = app.model(model.as_deref())?;
            let persona = persona.unwrap_or_else(|| app.config.default_persona.clone());
            if app.store.persona(&persona)?.is_none() {
                bail!("unknown persona '{persona}' (see `rustai persona list`)");
            }
            app.store.create_conversation(&model.id, &persona)?
        }
    };
    println!(
        "rustAI · model {} · persona {} · on NPU   (/help for commands)",
        conv.model, conv.persona
    );
    for m in app.store.messages(&conv.id)? {
        println!("\x1b[1m{}>\x1b[0m {}", m.role, m.content);
    }

    let mut rl = rustyline::Editor::<PromptColor, rustyline::history::DefaultHistory>::new()?;
    rl.set_helper(Some(PromptColor));
    loop {
        let line = match rl.readline("you> ") {
            Ok(l) => l,
            Err(
                rustyline::error::ReadlineError::Interrupted | rustyline::error::ReadlineError::Eof,
            ) => break,
            Err(e) => return Err(e.into()),
        };
        let input = line.trim();
        if input.is_empty() {
            continue;
        }
        let _ = rl.add_history_entry(input);

        let mut regen = false;
        if let Some(cmd) = input.strip_prefix('/') {
            let (name, arg) = cmd
                .split_once(' ')
                .map(|(a, b)| (a, b.trim()))
                .unwrap_or((cmd, ""));
            match name {
                "exit" | "quit" | "q" => break,
                "help" | "?" => println!("{HELP}"),
                "new" => {
                    conv = app.store.create_conversation(&conv.model, &conv.persona)?;
                    println!("New conversation {}", &conv.id[..8]);
                }
                "history" => {
                    for c in app.store.conversations(20)? {
                        println!(
                            "  {}  {:<40}  {}  {}",
                            &c.id[..8],
                            c.title,
                            c.model,
                            &c.updated[..16]
                        );
                    }
                }
                "resume" if !arg.is_empty() => match app.store.conversation(arg)? {
                    Some(c) => {
                        conv = c;
                        println!("Resumed '{}'", conv.title);
                        for m in app.store.messages(&conv.id)? {
                            println!("\x1b[1m{}>\x1b[0m {}", m.role, m.content);
                        }
                    }
                    None => println!("No conversation '{arg}'"),
                },
                "persona" if arg.is_empty() => {
                    for p in app.store.personas()? {
                        let mark = if p.name == conv.persona { "*" } else { " " };
                        println!("{mark} {:<12} {}", p.name, p.system_prompt);
                    }
                }
                "persona" => {
                    if app.store.persona(arg)?.is_some() {
                        app.store
                            .update_conversation(&conv.id, None, None, Some(arg))?;
                        conv.persona = arg.to_string();
                        println!("Persona: {arg}");
                    } else {
                        println!("Unknown persona '{arg}'");
                    }
                }
                "model" if arg.is_empty() => {
                    for m in app.registry()?.models {
                        let mark = if m.id == conv.model { "*" } else { " " };
                        println!("{mark} {}", m.id);
                    }
                }
                "model" => match app.model(Some(arg)) {
                    Ok(m) => {
                        app.store
                            .update_conversation(&conv.id, None, Some(&m.id), None)?;
                        conv.model = m.id.clone();
                        println!("Model: {}", m.id);
                    }
                    Err(e) => println!("{e}"),
                },
                "regen" => regen = true,
                "tools" => {
                    use_tools = match arg {
                        "on" => true,
                        "off" => false,
                        _ => !use_tools,
                    };
                    println!("Tools {}", if use_tools { "on" } else { "off" });
                }
                _ => println!("Unknown command. {HELP}"),
            }
            if !regen {
                continue;
            }
        }

        let scope = use_tools.then(Scope::local);
        let (req, dropped) =
            match app.conversation_turn(&conv, if regen { None } else { Some(input) }, scope) {
                Ok(r) => r,
                Err(e) => {
                    println!("\x1b[31m{e:#}\x1b[0m");
                    continue;
                }
            };
        if dropped > 0 {
            eprintln!(
                "\x1b[2m({dropped} older messages left out to fit the NPU prompt window)\x1b[0m"
            );
        }
        print!("\x1b[1;32mrustai>\x1b[0m ");
        std::io::stdout().flush().ok();
        match print_stream(req) {
            Ok((text, stats)) => {
                app.finish_turn(&conv, &text, Some(&stats))?;
                print_stats(&stats);
            }
            Err(e) => println!("\x1b[31m{e:#}\x1b[0m"),
        }
        if let Some(c) = app.store.conversation(&conv.id)? {
            conv = c;
        }
    }
    Ok(())
}

/// Dim the model's reasoning (`<think>…</think>`) so the answer stands out. `thinking` carries
/// the state across streamed chunks; the tags themselves are dropped.
fn style_think(chunk: &str, thinking: &mut bool) -> String {
    let mut out = String::new();
    let mut rest = chunk;
    loop {
        let tag = if *thinking { "</think>" } else { "<think>" };
        let (seg, next) = match rest.find(tag) {
            Some(i) => (&rest[..i], Some(&rest[i + tag.len()..])),
            None => (rest, None),
        };
        if !seg.is_empty() {
            if *thinking {
                out += &format!("\x1b[2m{seg}\x1b[0m");
            } else {
                out += seg;
            }
        }
        let Some(next) = next else { break };
        *thinking = !*thinking;
        if *thinking {
            out += "\x1b[2m(thinking)\x1b[0m\n";
        } else {
            out += "\n";
        }
        rest = next.trim_start_matches('\n');
    }
    out
}

/// Colors the REPL prompt. The color is applied here rather than embedded in
/// the prompt string so rustyline measures the prompt's visible width and
/// places the cursor right after it.
struct PromptColor;

impl rustyline::highlight::Highlighter for PromptColor {
    fn highlight_prompt<'b, 's: 'b, 'p: 'b>(
        &'s self,
        prompt: &'p str,
        _default: bool,
    ) -> std::borrow::Cow<'b, str> {
        let body = prompt.trim_end();
        std::borrow::Cow::Owned(format!(
            "\x1b[1;34m{body}\x1b[0m{}",
            &prompt[body.len()..]
        ))
    }
}
impl rustyline::completion::Completer for PromptColor {
    type Candidate = String;
}
impl rustyline::hint::Hinter for PromptColor {
    type Hint = String;
}
impl rustyline::validate::Validator for PromptColor {}
impl rustyline::Helper for PromptColor {}
