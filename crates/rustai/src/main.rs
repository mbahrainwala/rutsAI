//! rustAI — a local AI assistant that runs open-weight LLMs on the Intel NPU.

mod app;
mod chat;
mod child_guard;
mod code;
mod config;
mod ctxpick;
mod device;
mod drivers;
mod engine;
mod gpu;
mod images;
mod llama;
mod mcp;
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

use agent::input::{Choice, Command, LineEditor, Read, command_choices, command_help};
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
        /// Don't check for missing GPU/NPU drivers (by default, setup offers to install Intel
        /// Driver & Support Assistant or the NVIDIA App with winget when one is missing)
        #[arg(long)]
        no_drivers: bool,
    },
    /// Show runtime, NPU and converter status
    Doctor,
    /// Download a model: by name (Qwen3, Qwen3.8-27B) or Hugging Face repo id
    Pull {
        /// A model name such as Qwen3 or Qwen3.8-27B (rustAI picks the size and format for this
        /// machine and lets you choose), or a repo id such as Qwen/Qwen3-8B or
        /// OpenVINO/Qwen2.5-7B-Instruct-int4-cw-ov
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
        /// GGUF quantization to pull, e.g. UD-IQ3_XXS or Q5_K_M (default: Q4_K_M or the
        /// closest). The UD- prefix may be left out.
        #[arg(long)]
        quant: Option<String>,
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
    /// Show or set the speculative-decoding draft model of a large model
    ///
    /// With no options: find (and pull) a compatible draft automatically.
    Draft {
        id: String,
        /// Use this Hugging Face repo (pulled if needed) or installed model as the draft
        #[arg(long, conflicts_with = "off")]
        repo: Option<String>,
        /// Run this model without speculative decoding
        #[arg(long)]
        off: bool,
        /// Measure the draft's speed on each device (dGPU, iGPU, NPU, CPU), so the faster of
        /// the NPU and iGPU is tried first. Runs automatically when both could host the draft.
        #[arg(long, conflicts_with = "off")]
        bench: bool,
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
        /// Context window: 8k, 16k, 32k, 64k, 128k, 256k or 512k (or a number of tokens). A size
        /// this machine can't hold falls back to the next lower one.
        #[arg(long, value_parser = app::parse_ctx)]
        ctx: Option<usize>,
    },
    /// Coding agent in this folder (Claude Code-style): reads, edits, runs commands, tracks todos
    Code {
        /// Run this task and exit (otherwise interactive)
        #[arg(short = 'p', long)]
        prompt: Option<String>,
        #[arg(short, long)]
        model: Option<String>,
        /// Workspace folder (default: the current folder)
        #[arg(short = 'C', long)]
        dir: Option<PathBuf>,
        /// Approve edits and shell commands without asking
        #[arg(short, long)]
        yes: bool,
        /// Most model turns per task
        #[arg(long, default_value_t = 40)]
        max_steps: usize,
        /// Context window: 8k, 16k, 32k, 64k, 128k, 256k or 512k (or a number of tokens). A size
        /// this machine can't hold falls back to the next lower one.
        #[arg(long, value_parser = app::parse_ctx)]
        ctx: Option<usize>,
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
        /// Context window: 8k, 16k, 32k, 64k, 128k, 256k or 512k (or a number of tokens). A size
        /// this machine can't hold falls back to the next lower one.
        #[arg(long, value_parser = app::parse_ctx)]
        ctx: Option<usize>,
    },
    /// Run the OpenAI-compatible API and web UI
    Serve {
        #[arg(long)]
        host: Option<String>,
        #[arg(long)]
        port: Option<u16>,
        /// Context window: 8k, 16k, 32k, 64k, 128k, 256k or 512k (or a number of tokens). Applies to
        /// every model; a size a model can't use here falls back to the next lower one.
        #[arg(long, value_parser = app::parse_ctx)]
        ctx: Option<usize>,
    },
    /// MCP server on stdin/stdout, so Claude Code and other MCP clients can hand light tasks
    /// to a local model (forwards to `rustai serve`, starting it if needed)
    Mcp {
        /// Model to use (default: the server's default model)
        #[arg(short, long)]
        model: Option<String>,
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
    agent::term::print_copyright();
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "warn".into()),
        )
        .with_writer(std::io::stderr)
        .init();
    let cli = parse_cli();
    let paths = Paths::resolve()?;
    let mut config = Config::load(&paths)?;

    match cli.cmd {
        Cmd::Setup {
            archive,
            skip_venv,
            no_drivers,
        } => {
            use std::io::IsTerminal;
            // Drivers first: the rest of setup (and doctor at its end) then sees the devices.
            drivers::setup(std::io::stdin().is_terminal(), no_drivers);
            runtime::setup(&paths, archive, skip_venv)?;
            setup_gpu_backend(&paths, &config);
            Ok(())
        }
        Cmd::Doctor => {
            runtime::doctor(&paths)?;
            doctor_gpu(&paths, &config);
            drivers::report();
            Ok(())
        }
        Cmd::Pull {
            repo,
            force,
            trust_remote_code,
            keep_source,
            default,
            device,
            quant,
        } => {
            let log = |s: &str| println!("{s}");
            let progress = Progress {
                log: &log,
                interactive: true,
            };
            let gpu = llama::plan(&paths, &config.gpu, progress);
            // A bare model name (`Qwen3`, `Qwen3.8-27B`): show the sizes and let the user pick.
            let (repo, device) = if models::names::is_bare_name(&repo) {
                let pick = pick_model_size(&repo, gpu.as_ref(), device)?;
                (pick.pull, Some(pick.device))
            } else {
                (repo, device)
            };
            let entry = models::pull(
                &paths,
                &repo,
                &PullOptions {
                    force,
                    trust_remote_code,
                    keep_source,
                    device,
                    speculative: Some(config.speculative.clone()),
                    gpu,
                    quant,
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
                let kind = if m.format == models::registry::ModelFormat::Gguf {
                    format!("{kind}·gguf")
                } else {
                    kind.to_string()
                };
                println!(
                    "{star} {:<36} {:>7.2} GB  {:<4} {:<11} {:<14} {}",
                    m.id,
                    gb(m.size_bytes),
                    m.device.as_str(),
                    kind,
                    m.model_type,
                    m.repo
                );
                if let Some(d) = &m.draft {
                    println!("    └ speculative draft: {d}");
                }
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
        Cmd::Draft {
            id,
            repo,
            off,
            bench,
        } => {
            let id = Registry::load(&paths)?.resolve(Some(&id), None)?.id.clone();
            let log = |s: &str| println!("{s}");
            let progress = Progress {
                log: &log,
                interactive: true,
            };
            if off {
                models::draft::set_draft(&paths, &id, None)?;
                println!("'{id}' now runs without speculative decoding");
            } else if let Some(repo) = repo {
                let reg = Registry::load(&paths)?;
                let draft_id = match reg.get(&repo) {
                    Some(m) => m.id.clone(),
                    None => {
                        // A GGUF model needs a GGUF draft on the same engine (llama.cpp).
                        let main = reg.get(&id).cloned();
                        drop(reg);
                        let gguf_main = main
                            .as_ref()
                            .is_some_and(|m| m.format == models::registry::ModelFormat::Gguf);
                        models::pull(
                            &paths,
                            &repo,
                            &PullOptions {
                                force: false,
                                trust_remote_code: false,
                                keep_source: false,
                                device: main.filter(|_| gguf_main).map(|m| m.device),
                                speculative: None,
                                gpu: if gguf_main {
                                    llama::plan(&paths, &config.gpu, progress)
                                } else {
                                    None
                                },
                                quant: None,
                            },
                            progress,
                        )?
                        .id
                    }
                };
                models::draft::set_draft(&paths, &id, Some(draft_id.clone()))?;
                println!("✓ '{id}' will use draft '{draft_id}'");
            } else {
                // An explicit request searches again even if an earlier search found nothing.
                let mut sc = config.speculative.clone();
                sc.enabled = true;
                let mut reg = Registry::load(&paths)?;
                if let Some(m) = reg.models.iter_mut().find(|m| m.id == id) {
                    m.draft_searched = false;
                }
                reg.save(&paths)?;
                let gpu = llama::plan(&paths, &config.gpu, progress);
                if models::draft::ensure_draft(&paths, &id, &sc, gpu.as_ref(), progress)?.is_none()
                {
                    println!(
                        "No draft set for '{id}' (below {}B parameters, a vision model, or nothing \
                         compatible found). Use --repo to choose one.",
                        sc.min_params_b
                    );
                }
            }
            if !off {
                bench_draft_if_useful(&paths, &config, &id, bench)?;
            }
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
            ctx,
        } => {
            let app = App::start(paths, config)?;
            let model = app.model(model.as_deref())?;
            ctxpick::pick(&app, &model, ctx, false)?;
            let persona = persona.unwrap_or_else(|| app.config.default_persona.clone());
            let system = app.persona_prompt(&persona)?;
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
                app.builtin_tools(Scope::local(), Some(&persona))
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
            ctx,
        } => {
            let app = App::start(paths, config)?;
            app.fetch_missing_drafts();
            app.set_requested_ctx(ctx);
            repl(&app, model, persona, resume, !no_tools, ctx)
        }
        Cmd::Code {
            prompt,
            model,
            dir,
            yes,
            max_steps,
            ctx,
        } => {
            let app = App::start(paths, config)?;
            install_ctrlc();
            code::run(app, model, dir, prompt, yes, max_steps, ctx)
        }
        Cmd::Mcp { model } => mcp::run(paths, &config, model),
        Cmd::Serve { host, port, ctx } => {
            let host = host.unwrap_or_else(|| config.server.host.clone());
            let port = port.unwrap_or(config.server.port);
            let app = App::start(paths, config)?;
            app.set_requested_ctx(ctx);
            app.fetch_missing_drafts();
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
        // The coding agent stops its task and returns to its prompt.
        let agent_took = agent::take_ctrl_c();
        if let Some(flag) = CURRENT.lock().unwrap().as_ref() {
            flag.store(true, Ordering::Relaxed);
        } else if !agent_took {
            std::process::exit(130);
        }
    });
}

/// Register (or clear) the cancel flag of the generation in progress, for Ctrl-C.
pub(crate) fn set_current_cancel(flag: Option<Arc<AtomicBool>>) {
    *CURRENT.lock().unwrap_or_else(|e| e.into_inner()) = flag;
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
        "\x1b[2m[{} prompt + {} generated tokens · {:.1} tok/s · first token {:.2}s{}{}]\x1b[0m",
        s.input_tokens,
        s.output_tokens,
        s.tokens_per_sec,
        s.ttft_ms / 1000.0,
        s.draft_acceptance
            .map(|a| format!(" · draft accepted {:.0}%", a * 100.0))
            .unwrap_or_default(),
        if s.finish_reason == "cancelled" {
            " · stopped"
        } else {
            ""
        }
    );
}

const COMMANDS: &[Command] = &[
    Command::new("new", "", "start a new conversation"),
    Command::new("history", "", "list recent conversations"),
    Command::new("resume", "<id>", "continue a saved conversation"),
    Command::new(
        "persona",
        "[name]",
        "show personas or switch this conversation's persona",
    ),
    Command::new(
        "model",
        "[id]",
        "show models or switch this conversation's model",
    ),
    Command::new(
        "ctx",
        "[size]",
        "show or set the context window (8k … 512k)",
    ),
    Command::new("regen", "", "regenerate the last answer"),
    Command::new(
        "tools",
        "[on|off]",
        "let the model call built-in tools (math, web, files…)",
    ),
    Command::new("help", "", "this help"),
    Command::new("exit", "", "quit          (Ctrl-C stops a running answer)"),
];

/// The slash-command popup, with models, personas and saved conversations as sub-menus.
fn chat_menu(app: &App, words: &[&str]) -> Vec<Choice> {
    match words {
        [] => command_choices(COMMANDS),
        ["/model"] => app
            .registry()
            .map(|r| {
                r.models
                    .iter()
                    .map(|m| Choice::new(&m.id, format!("{} · {}", m.device, m.repo)))
                    .collect()
            })
            .unwrap_or_default(),
        ["/persona"] => app
            .store
            .personas()
            .map(|ps| {
                ps.iter()
                    .map(|p| {
                        let d: String = p.system_prompt.chars().take(60).collect();
                        Choice::new(&p.name, d)
                    })
                    .collect()
            })
            .unwrap_or_default(),
        ["/resume"] => app
            .store
            .conversations(50)
            .map(|cs| {
                cs.iter()
                    .map(|c| {
                        Choice::new(
                            c.id.get(..8).unwrap_or(&c.id),
                            format!("{}  · {}", c.title, c.updated.get(..16).unwrap_or("")),
                        )
                    })
                    .collect()
            })
            .unwrap_or_default(),
        ["/tools"] => vec![Choice::new("on", ""), Choice::new("off", "")],
        _ => Vec::new(),
    }
}

fn repl(
    app: &App,
    model: Option<String>,
    persona: Option<String>,
    resume: Option<String>,
    mut use_tools: bool,
    ctx: Option<usize>,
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
    if let Ok(m) = app.model(Some(&conv.model)) {
        ctxpick::pick(app, &m, ctx, true)?;
    }
    println!(
        "rustAI · model {} · persona {} · on NPU   (/help for commands)",
        conv.model, conv.persona
    );
    for m in app.store.messages(&conv.id)? {
        println!("\x1b[1m{}>\x1b[0m {}", m.role, m.content);
    }

    let mut rl = LineEditor::new();
    loop {
        let line = match rl.read("\x1b[1;34myou>\x1b[0m ", &mut |w: &[&str]| {
            chat_menu(app, w)
        })? {
            Read::Line(l) => l,
            Read::Interrupted | Read::Eof => break,
        };
        let input = line.trim();
        if input.is_empty() {
            continue;
        }
        rl.add_history(input);

        let mut regen = false;
        if let Some(cmd) = input.strip_prefix('/') {
            let (name, arg) = cmd
                .split_once(' ')
                .map(|(a, b)| (a, b.trim()))
                .unwrap_or((cmd, ""));
            match name {
                "exit" | "quit" | "q" => break,
                "help" | "?" => println!("{}", command_help(COMMANDS)),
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
                        ctxpick::pick(app, &m, ctx, true)?;
                    }
                    Err(e) => println!("{e}"),
                },
                "ctx" => match app.model(Some(&conv.model)) {
                    Ok(m) if arg.is_empty() => {
                        let opts: Vec<String> = app
                            .context_options(&m)
                            .into_iter()
                            .map(app::fmt_ctx)
                            .collect();
                        println!(
                            "Context window: {} (available here: {})",
                            app::fmt_ctx(app.context_window(&m)),
                            if opts.is_empty() {
                                "fixed".into()
                            } else {
                                opts.join(", ")
                            }
                        );
                    }
                    Ok(m) => match app::parse_ctx(arg) {
                        Ok(r) => {
                            let (w, note) = app.choose_context(&m, r);
                            if let Some(n) = note {
                                println!("{n}");
                            }
                            println!(
                                "Context window: {} (from the next message)",
                                app::fmt_ctx(w)
                            );
                        }
                        Err(e) => println!("{e}"),
                    },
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
                _ => println!("Unknown command. {}", command_help(COMMANDS)),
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

/// After a draft is chosen: measure it on each device when asked (`--bench`), or when both the
/// NPU and the iGPU could run it and it hasn't been measured, so the faster one goes first.
fn bench_draft_if_useful(paths: &Paths, config: &Config, id: &str, force: bool) -> Result<()> {
    let reg = Registry::load(paths)?;
    let Some(model) = reg.get(id) else {
        return Ok(());
    };
    let Some(draft_id) = model.draft.clone() else {
        return Ok(());
    };
    if draft_id == model.id {
        if force {
            println!(
                "'{id}' uses its built-in MTP head, which always runs on the model's own device; nothing to measure."
            );
        }
        return Ok(());
    }
    let Some(draft) = reg.get(&draft_id).cloned() else {
        return Ok(());
    };
    if draft.format == models::registry::ModelFormat::Gguf {
        if force {
            println!(
                "'{draft_id}' is a GGUF draft: it runs inside llama.cpp, on the main model's GPU when both fit, else the CPU; nothing to compare."
            );
        }
        return Ok(());
    }
    drop(reg);
    let app = App::start(paths.clone(), config.clone())?;
    let both = app.devices.npu && app.devices.igpu.is_some() && models::is_npu_layout(&draft.path);
    if !force && (!both || !draft.draft_bench.is_empty()) {
        return Ok(());
    }
    println!("Measuring draft '{draft_id}' on each device:");
    let results = app.bench_draft(&draft_id, &|s| println!("{s}"))?;
    let speed = |l: &str| results.iter().find(|(d, _)| d == l).map(|(_, t)| *t);
    if let (Some(n), Some(i)) = (speed("npu"), speed("igpu")) {
        println!(
            "✓ The {} runs this draft faster ({n:.1} vs {i:.1} tok/s), so it is tried first.",
            if n > i { "NPU" } else { "iGPU" }
        );
    }
    Ok(())
}

/// After `setup`: on a PC with an NVIDIA or AMD GPU, install the matching llama.cpp build.
fn setup_gpu_backend(paths: &Paths, config: &Config) {
    let gpus = gpu::detect();
    let backend = config.gpu.wanted_backend();
    if !backend.is_llama() {
        if let Some(g) = gpu::best_discrete(gpus) {
            println!(
                "- GPU backend:   OpenVINO ([gpu] backend = \"{}\"; {} is not used)",
                config.gpu.backend, g.name
            );
        }
        return;
    }
    let log = |s: &str| println!("{s}");
    let p = Progress {
        log: &log,
        interactive: true,
    };
    match llama::plan(paths, &config.gpu, p) {
        Some(r) => println!(
            "✓ GPU backend:   llama.cpp {} ({}) on {} ({:.1} GB) — models that fit are pulled as GGUF and run there",
            llama::LLAMA_BUILD,
            r.backend,
            r.device.name,
            r.device.total_bytes as f64 / 1e9
        ),
        None => println!(
            "! GPU backend:   llama.cpp could not use the GPU; models run on OpenVINO (CPU/iGPU)"
        ),
    }
}

/// The sizes of the model family `name` that run on this machine; the user picks one (Enter takes
/// the recommended one, as does a non-interactive run).
fn pick_model_size(
    name: &str,
    gpu: Option<&llama::Resolved>,
    device: Option<device::Device>,
) -> Result<models::names::Choice> {
    use std::io::{BufRead, IsTerminal};
    println!("Looking up the sizes of {name}…");
    let (choices, best) = models::names::choices(name, gpu, device)?;
    if choices.len() == 1 || !std::io::stdin().is_terminal() {
        let pick = choices[best].clone();
        println!("✓ {}", pick.describe());
        return Ok(pick);
    }
    println!("Sizes that run on this machine:");
    for (i, c) in choices.iter().enumerate() {
        println!(
            "  {}{}. {}",
            if i == best { "*" } else { " " },
            i + 1,
            c.describe()
        );
    }
    loop {
        print!("Pick one [Enter = {}]: ", best + 1);
        std::io::stdout().flush()?;
        let mut line = String::new();
        if std::io::stdin().lock().read_line(&mut line)? == 0 {
            return Ok(choices[best].clone());
        }
        let line = line.trim();
        if line.is_empty() {
            return Ok(choices[best].clone());
        }
        match line.parse::<usize>() {
            Ok(n) if (1..=choices.len()).contains(&n) => return Ok(choices[n - 1].clone()),
            _ => println!("  Enter a number from 1 to {}.", choices.len()),
        }
    }
}

/// Parse the command line; the top-level and `pull` help also list models that fit this PC.
fn parse_cli() -> Cli {
    use clap::{CommandFactory, FromArgMatches};
    let args: Vec<String> = std::env::args().collect();
    if !agent::recommend::wants_help(&args, &[]) {
        return Cli::parse();
    }
    let text = machine_recommendations();
    let cmd = Cli::command()
        .arg_required_else_help(true)
        .after_help(text.clone())
        .mut_subcommand("pull", |s| s.after_help(text));
    Cli::from_arg_matches(&cmd.get_matches()).unwrap_or_else(|e| e.exit())
}

/// The help section of models that fit this PC: its RAM, and its NVIDIA/AMD GPU when models run
/// through llama.cpp.
fn machine_recommendations() -> String {
    let backend = Paths::resolve()
        .and_then(|p| Config::load(&p))
        .map(|c| c.gpu.wanted_backend())
        .unwrap_or_else(|_| gpu::auto_backend(gpu::detect()));
    let mut machine = agent::recommend::Machine::this_pc();
    if !backend.is_llama() {
        machine.gpu = None;
    }
    agent::recommend::help_text("rustai", "this PC", &machine)
}

/// `doctor`: GPUs and the backend that will run models.
fn doctor_gpu(paths: &Paths, config: &Config) {
    for g in gpu::detect() {
        println!("  GPU:           {}", g.describe());
    }
    let backend = config.gpu.wanted_backend();
    if !backend.is_llama() {
        println!("✓ Backend:       OpenVINO (NPU / iGPU / CPU)");
        return;
    }
    match llama::installed_server(paths, backend) {
        Some(exe) => match llama::list_devices(&exe) {
            Ok(devs) if !devs.is_empty() => {
                println!(
                    "✓ Backend:       llama.cpp {} ({backend})",
                    llama::LLAMA_BUILD
                );
                for d in devs {
                    println!(
                        "    {}: {} ({:.1} GB, {:.1} GB free)",
                        d.id,
                        d.name,
                        d.total_bytes as f64 / 1e9,
                        d.free_bytes as f64 / 1e9
                    );
                }
            }
            Ok(_) => println!(
                "! Backend:       llama.cpp ({backend}) sees no GPU; GGUF models fall back to Vulkan or OpenVINO"
            ),
            Err(e) => println!("✗ Backend:       llama.cpp ({backend}) failed: {e:#}"),
        },
        None => println!(
            "- Backend:       llama.cpp ({backend}) not installed yet; run `rustai setup` (or it downloads on the first GGUF pull)"
        ),
    }
}
