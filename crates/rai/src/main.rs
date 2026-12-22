//! rai — command-line client for a rustAI server running anywhere.

mod client;
mod code;
mod config;
mod ctxsel;
mod spinner;

use std::io::Write;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand};
use serde_json::{Value, json};

use agent::input::{Choice, Command, LineEditor, Read, command_choices, command_help};

use crate::client::{Client, Sse};
use crate::config::{ClientConfig, Server};

#[derive(Parser)]
#[command(
    name = "rai",
    version,
    about = "Client for a rustAI server (local or remote)"
)]
struct Cli {
    /// Server profile name or URL (overrides the current profile)
    #[arg(short = 's', long, global = true, env = "RAI_SERVER")]
    server: Option<String>,
    /// API key (overrides the profile's key)
    #[arg(long, global = true, env = "RAI_API_KEY", hide_env_values = true)]
    api_key: Option<String>,
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Manage server profiles
    Server {
        #[command(subcommand)]
        cmd: ServerCmd,
    },
    /// Show server, NPU and model status
    Status,
    /// List models installed on the server
    Models,
    /// Download + convert a Hugging Face model on the server (progress is streamed)
    Pull {
        repo: String,
        #[arg(long)]
        force: bool,
        #[arg(long)]
        trust_remote_code: bool,
        #[arg(long)]
        keep_source: bool,
        #[arg(long)]
        default: bool,
        /// Where it runs: npu (dense text models), cpu or igpu. Default: automatic
        #[arg(long)]
        device: Option<String>,
    },
    /// Move a model to another device on the server (npu, cpu, igpu)
    Device {
        id: String,
        device: String,
        #[arg(long)]
        force: bool,
    },
    /// Delete a model from the server
    Rm { id: String },
    /// Set the server's default model
    Default { id: String },
    /// Interactive chat (conversations are saved on the server)
    Chat {
        #[arg(short, long)]
        model: Option<String>,
        #[arg(short, long)]
        persona: Option<String>,
        /// Resume a saved conversation (id or prefix)
        #[arg(short, long)]
        resume: Option<String>,
        /// Context window on the server: 8k, 16k, 32k, 64k, 128k, 256k or 512k (or a number of
        /// tokens). A size the server can't hold falls back to the next lower one.
        #[arg(long, value_parser = agent::ctx::parse_ctx)]
        ctx: Option<usize>,
    },
    /// Coding agent in this folder (Claude Code-style), using the server's model: reads, edits,
    /// runs commands and tracks todos here, on this machine
    Code {
        /// Run this task and exit (otherwise interactive)
        #[arg(short = 'p', long)]
        prompt: Option<String>,
        #[arg(short, long)]
        model: Option<String>,
        /// Workspace folder (default: the current folder)
        #[arg(short = 'C', long)]
        dir: Option<std::path::PathBuf>,
        /// Approve edits and shell commands without asking
        #[arg(short, long)]
        yes: bool,
        /// Most model turns per task
        #[arg(long, default_value_t = 40)]
        max_steps: usize,
        /// Context window on the server: 8k, 16k, 32k, 64k, 128k, 256k or 512k (or a number of
        /// tokens). A size the server can't hold falls back to the next lower one.
        #[arg(long, value_parser = agent::ctx::parse_ctx)]
        ctx: Option<usize>,
    },
    /// One-shot question (not saved). Reads stdin if no prompt is given or stdin is piped.
    Ask {
        prompt: Vec<String>,
        #[arg(short, long)]
        model: Option<String>,
        #[arg(short, long)]
        persona: Option<String>,
        /// Sampling temperature (0 = deterministic)
        #[arg(short, long)]
        temperature: Option<f32>,
        #[arg(long)]
        max_tokens: Option<u32>,
        /// Attach an image file (vision-language models); repeatable
        #[arg(short, long)]
        image: Vec<std::path::PathBuf>,
        /// Attach a document (PDF, Word, Excel, PowerPoint, text, image…) for the server's tools
        /// to read, e.g. `rai ask -f report.pdf "summarize this"`; repeatable
        #[arg(short, long)]
        file: Vec<std::path::PathBuf>,
        /// Answer without the server's built-in tools
        #[arg(long)]
        no_tools: bool,
        /// Context window on the server: 8k, 16k, 32k, 64k, 128k, 256k or 512k (or a number of
        /// tokens). A size the server can't hold falls back to the next lower one.
        #[arg(long, value_parser = agent::ctx::parse_ctx)]
        ctx: Option<usize>,
    },
    /// List saved conversations
    History {
        #[arg(short = 'n', long, default_value_t = 20)]
        limit: usize,
    },
    /// Print a saved conversation
    Show { id: String },
    /// Delete a saved conversation
    Delete { id: String },
    /// Manage personas on the server
    Persona {
        #[command(subcommand)]
        cmd: PersonaCmd,
    },
}

#[derive(Subcommand)]
enum ServerCmd {
    /// Add or update a profile, e.g. `rai server add home 192.168.1.20 --key rai_...`
    Add {
        name: String,
        /// URL, host or host:port (default port 11500)
        url: String,
        #[arg(long)]
        key: Option<String>,
        /// Model to use on this server instead of its default
        #[arg(long)]
        model: Option<String>,
        /// Persona for new conversations
        #[arg(long)]
        persona: Option<String>,
        /// Don't make it the current profile
        #[arg(long)]
        no_use: bool,
    },
    /// Switch the current profile
    Use { name: String },
    /// List profiles
    List,
    /// Remove a profile
    Rm { name: String },
    /// Show the resolved server and config file location
    Show,
}

#[derive(Subcommand)]
enum PersonaCmd {
    List,
    Set { name: String, prompt: Vec<String> },
    Rm { name: String },
}

/// Parse the command line; the top-level and `pull` help also list models that fit this PC.
fn parse_cli() -> Cli {
    use clap::{CommandFactory, FromArgMatches};
    let args: Vec<String> = std::env::args().collect();
    if !agent::recommend::wants_help(&args, &["-s", "--server", "--api-key"]) {
        return Cli::parse();
    }
    let text = machine_recommendations();
    let cmd = Cli::command()
        .arg_required_else_help(true)
        .after_help(text.clone())
        .mut_subcommand("pull", |s| s.after_help(text));
    Cli::from_arg_matches(&cmd.get_matches()).unwrap_or_else(|e| e.exit())
}

/// The help section of models that fit this PC: its RAM and NVIDIA/AMD GPU.
fn machine_recommendations() -> String {
    agent::recommend::help_text("rai", "this PC", &agent::recommend::Machine::this_pc())
}

static CANCEL: AtomicBool = AtomicBool::new(false);
static STREAMING: AtomicBool = AtomicBool::new(false);

fn main() {
    agent::term::print_copyright();
    if let Err(e) = run() {
        eprintln!("\x1b[31merror:\x1b[0m {e:#}");
        std::process::exit(1);
    }
}

fn run() -> Result<()> {
    let cli = parse_cli();
    let mut cfg = ClientConfig::load()?;

    if let Cmd::Server { cmd } = cli.cmd {
        return server_cmd(&mut cfg, cmd);
    }

    let (label, server) = cfg.resolve(cli.server.as_deref())?;
    let key = cli.api_key.clone().or(server.api_key.clone());
    let c = Client::new(&server.url, key)?;
    let _ = ctrlc::set_handler(|| {
        if agent::take_ctrl_c() {
            // The coding agent stops its task and returns to its prompt.
        } else if STREAMING.load(Ordering::Relaxed) {
            CANCEL.store(true, Ordering::Relaxed);
        } else {
            std::process::exit(130);
        }
    });

    match cli.cmd {
        Cmd::Server { .. } => unreachable!(),
        Cmd::Status => status(&c, &label),
        Cmd::Models => models(&c),
        Cmd::Pull {
            repo,
            force,
            trust_remote_code,
            keep_source,
            default,
            device,
        } => {
            let body = json!({"repo": repo, "force": force, "trust_remote_code": trust_remote_code,
                              "keep_source": keep_source, "default": default, "device": device});
            let mut result = Ok(());
            println!("Pulling {repo} on {label} ({})…", c.base);
            c.stream("/api/models/pull", &body, &CANCEL, |ev| {
                let Sse::Data(d) = ev else { return Ok(true) };
                let v: Value = serde_json::from_str(&d)?;
                match v["type"].as_str() {
                    Some("log") => println!("{}", v["text"].as_str().unwrap_or("")),
                    Some("done") => {
                        let m = &v["model"];
                        println!(
                            "✓ Installed '{}' ({:.2} GB, runs on {}) on {label}",
                            m["id"].as_str().unwrap_or("?"),
                            m["size_bytes"].as_f64().unwrap_or(0.0) / 1e9,
                            s(&m["device"]).to_uppercase()
                        );
                        return Ok(false);
                    }
                    Some("error") => {
                        result = Err(anyhow::anyhow!(
                            "{}",
                            v["text"].as_str().unwrap_or("pull failed")
                        ));
                        return Ok(false);
                    }
                    _ => {}
                }
                Ok(true)
            })?;
            result
        }
        Cmd::Device { id, device, force } => {
            let v = c.put(
                &format!("/api/models/{}/device", enc(&id)),
                &json!({"device": device, "force": force}),
            )?;
            for n in v["notes"].as_array().into_iter().flatten() {
                println!("! {}", s(n));
            }
            println!(
                "'{}' now runs on {} on {label}",
                s(&v["id"]),
                s(&v["device"]).to_uppercase()
            );
            Ok(())
        }
        Cmd::Rm { id } => {
            let v = c.delete(&format!("/api/models/{}", enc(&id)))?;
            println!("Removed {}", v["deleted"].as_str().unwrap_or(&id));
            Ok(())
        }
        Cmd::Default { id } => {
            let v = c.put("/api/models/default", &json!({"id": id}))?;
            println!(
                "Default model on {label}: {}",
                v["default_model"].as_str().unwrap_or(&id)
            );
            Ok(())
        }
        Cmd::Chat {
            model,
            persona,
            resume,
            ctx,
        } => repl(
            &c,
            &label,
            model.or(server.model.clone()),
            persona.or(server.persona.clone()),
            resume,
            ctx,
        ),
        Cmd::Code {
            prompt,
            model,
            dir,
            yes,
            max_steps,
            ctx,
        } => code::run(
            &c,
            &label,
            code::CodeOpts {
                model: model.or(server.model.clone()),
                dir,
                task: prompt,
                yes,
                max_steps,
                ctx,
            },
        ),
        Cmd::Ask {
            prompt,
            model,
            persona,
            temperature,
            max_tokens,
            image,
            file,
            no_tools,
            ctx,
        } => ask(
            &c,
            &server,
            AskOpts {
                prompt,
                model,
                persona,
                temperature,
                max_tokens,
                images: image,
                files: file,
                no_tools,
                ctx,
            },
        ),
        Cmd::History { limit } => {
            let list = c.get("/api/conversations")?;
            for conv in list.as_array().into_iter().flatten().take(limit) {
                print_conv_line(conv);
            }
            Ok(())
        }
        Cmd::Show { id } => {
            let v = c.get(&format!("/api/conversations/{}", enc(&id)))?;
            let conv = &v["conversation"];
            println!(
                "\x1b[1m{}\x1b[0m  ({} · {} · {})",
                s(&conv["title"]),
                s(&conv["id"]),
                s(&conv["model"]),
                s(&conv["persona"])
            );
            print_messages(&v["messages"]);
            Ok(())
        }
        Cmd::Delete { id } => {
            let full = c.get(&format!("/api/conversations/{}", enc(&id)))?["conversation"]["id"]
                .as_str()
                .unwrap_or(&id)
                .to_string();
            c.delete(&format!("/api/conversations/{}", enc(&full)))?;
            println!("Deleted {full}");
            Ok(())
        }
        Cmd::Persona { cmd } => match cmd {
            PersonaCmd::List => {
                for p in c.get("/api/personas")?.as_array().into_iter().flatten() {
                    println!("{:<12} {}", s(&p["name"]), s(&p["system_prompt"]));
                }
                Ok(())
            }
            PersonaCmd::Set { name, prompt } => {
                c.put(
                    &format!("/api/personas/{}", enc(&name)),
                    &json!({"system_prompt": prompt.join(" ")}),
                )?;
                println!("Saved persona '{}'", name.to_lowercase());
                Ok(())
            }
            PersonaCmd::Rm { name } => {
                if c.delete(&format!("/api/personas/{}", enc(&name)))?["deleted"] == json!(true) {
                    println!("Removed persona '{name}'");
                    Ok(())
                } else {
                    bail!("no persona '{name}'")
                }
            }
        },
    }
}

fn server_cmd(cfg: &mut ClientConfig, cmd: ServerCmd) -> Result<()> {
    match cmd {
        ServerCmd::Add {
            name,
            url,
            key,
            model,
            persona,
            no_use,
        } => {
            let url = config::normalize_url(&url)?;
            let entry = Server {
                url: url.clone(),
                api_key: key,
                model,
                persona,
            };
            // Check it now so typos surface immediately; save either way.
            match Client::new(&url, entry.api_key.clone()).and_then(|c| c.get("/api/status")) {
                Ok(st) => println!(
                    "✓ Connected: rustAI {} · {} · {}",
                    s(&st["version"]),
                    s(&st["device"]),
                    s(&st["npu"])
                ),
                Err(e) => println!("! Saved, but the server did not answer: {e:#}"),
            }
            cfg.servers.insert(name.clone(), entry);
            if !no_use || cfg.current.is_none() {
                cfg.current = Some(name.clone());
            }
            cfg.save()?;
            println!(
                "Profile '{name}' → {url}{}",
                if cfg.current.as_deref() == Some(&name) {
                    " (current)"
                } else {
                    ""
                }
            );
        }
        ServerCmd::Use { name } => {
            if !cfg.servers.contains_key(&name) {
                bail!("no profile '{name}' (see `rai server list`)");
            }
            cfg.current = Some(name.clone());
            cfg.save()?;
            println!("Current server: {name}");
        }
        ServerCmd::List => {
            if cfg.servers.is_empty() {
                println!(
                    "No profiles; using {} . Add one: rai server add <name> <host[:port]> [--key KEY]",
                    config::DEFAULT_URL
                );
            }
            for (name, sv) in &cfg.servers {
                let mark = if cfg.current.as_deref() == Some(name) {
                    "*"
                } else {
                    " "
                };
                let auth = if sv.api_key.is_some() {
                    "key"
                } else {
                    "no key"
                };
                println!(
                    "{mark} {name:<14} {:<36} {auth}{}",
                    sv.url,
                    sv.model
                        .as_deref()
                        .map(|m| format!("  model={m}"))
                        .unwrap_or_default()
                );
            }
        }
        ServerCmd::Rm { name } => {
            if cfg.servers.remove(&name).is_none() {
                bail!("no profile '{name}'");
            }
            if cfg.current.as_deref() == Some(&name) {
                cfg.current = None;
            }
            cfg.save()?;
            println!("Removed profile '{name}'");
        }
        ServerCmd::Show => {
            let (label, sv) = cfg.resolve(None)?;
            println!("Config file: {}", config::path()?.display());
            println!(
                "Server:      {label} → {} ({})",
                sv.url,
                if sv.api_key.is_some() {
                    "API key set"
                } else {
                    "no API key"
                }
            );
        }
    }
    Ok(())
}

fn status(c: &Client, label: &str) -> Result<()> {
    let st = c.get("/api/status")?;
    println!("Server:        {label} → {}", c.base);
    println!("rustAI:        {}", s(&st["version"]));
    println!("Runtime:       OpenVINO GenAI {}", s(&st["runtime"]));
    let d = &st["devices"];
    println!(
        "NPU:           {}",
        if d["npu"] == json!(true) {
            s(&st["npu"])
        } else {
            "not available"
        }
    );
    println!(
        "iGPU:          {}",
        d["igpu"].as_str().unwrap_or("not available")
    );
    println!(
        "CPU:           yes · RAM {:.1} GB",
        st["ram_bytes"].as_f64().unwrap_or(0.0) / 1e9
    );
    if let Some(ex) = d["excluded"].as_array().filter(|a| !a.is_empty()) {
        println!(
            "Never used:    {}",
            ex.iter().map(s).collect::<Vec<_>>().join(", ")
        );
    }
    println!(
        "Models:        {} installed, default {}",
        st["models"],
        or_dash(&st["default_model"])
    );
    match st["loaded_model"].as_str() {
        Some(m) => println!(
            "Loaded:        {m} on {}",
            s(&st["loaded_device"]).to_uppercase()
        ),
        None => println!("Loaded:        —"),
    }
    let cpu = match st["cpu_igpu_max_prompt_len"].as_u64() {
        Some(0) => "automatic".to_string(),
        _ => st["cpu_igpu_max_prompt_len"].to_string(),
    };
    println!(
        "Prompt window: {} tokens (NPU), {cpu} (CPU/iGPU)",
        st["max_prompt_len"]
    );
    println!(
        "Converter:     {}",
        if st["converter"] == json!(true) {
            "installed (any supported HF repo can be pulled)"
        } else {
            "not installed (pre-converted OpenVINO repos only)"
        }
    );
    Ok(())
}

fn models(c: &Client) -> Result<()> {
    let list = c.get("/api/models")?;
    let list = list.as_array().cloned().unwrap_or_default();
    if list.is_empty() {
        println!(
            "No models on the server. Try: rai pull OpenVINO/Phi-3.5-mini-instruct-int4-cw-ov"
        );
    }
    for m in list {
        let mark = format!(
            "{}{}",
            if m["default"] == json!(true) {
                "*"
            } else {
                " "
            },
            if m["loaded"] == json!(true) {
                "●"
            } else {
                " "
            }
        );
        let kind = if m["kind"] == json!("vlm") {
            "vision"
        } else if m["moe"] == json!(true) {
            "moe"
        } else {
            "text"
        };
        println!(
            "{mark} {:<36} {:>7.2} GB  {:<4} {:<6} {:<12} {}",
            s(&m["id"]),
            m["size_bytes"].as_f64().unwrap_or(0.0) / 1e9,
            s(&m["device"]),
            kind,
            s(&m["model_type"]),
            s(&m["repo"])
        );
    }
    println!("  (* default, ● loaded)");
    Ok(())
}

#[allow(clippy::too_many_arguments)]
struct AskOpts {
    prompt: Vec<String>,
    model: Option<String>,
    persona: Option<String>,
    temperature: Option<f32>,
    max_tokens: Option<u32>,
    images: Vec<std::path::PathBuf>,
    files: Vec<std::path::PathBuf>,
    no_tools: bool,
    ctx: Option<usize>,
}

/// Largest total attachment size (the server accepts 32 MB requests; base64 adds a third).
const MAX_ATTACH: u64 = 22 << 20;

fn ask(c: &Client, server: &Server, o: AskOpts) -> Result<()> {
    use std::io::{IsTerminal, Read};
    let AskOpts {
        prompt,
        model,
        persona,
        temperature,
        max_tokens,
        images,
        files,
        no_tools,
        ctx,
    } = o;
    ctxsel::pick(c, model.as_deref().or(server.model.as_deref()), ctx, false)?;
    let mut text = prompt.join(" ");
    if !std::io::stdin().is_terminal() {
        let mut piped = String::new();
        std::io::stdin().read_to_string(&mut piped)?;
        if !piped.trim().is_empty() {
            text = if text.is_empty() {
                piped
            } else {
                format!("{text}\n\n{piped}")
            };
        }
    }
    if text.trim().is_empty() && !files.is_empty() {
        text = "Read the attached file and summarize it.".into();
    }
    if text.trim().is_empty() {
        bail!("nothing to ask: pass a prompt or pipe text on stdin");
    }
    if no_tools && !files.is_empty() {
        bail!("--file needs the server's tools to read it; drop --no-tools");
    }
    let persona = persona
        .or(server.persona.clone())
        .unwrap_or_else(|| "assistant".into());
    let system = c
        .get("/api/personas")?
        .as_array()
        .into_iter()
        .flatten()
        .find(|p| p["name"] == json!(persona))
        .map(|p| s(&p["system_prompt"]).to_string());
    if system.is_none() {
        bail!("unknown persona '{persona}' (see `rai persona list`)");
    }
    let mut messages = vec![json!({"role": "system", "content": system})];
    if images.is_empty() && files.is_empty() {
        messages.push(json!({"role": "user", "content": text}));
    } else {
        let total: u64 = images
            .iter()
            .chain(&files)
            .map(|p| std::fs::metadata(p).map(|m| m.len()).unwrap_or(0))
            .sum();
        if total > MAX_ATTACH {
            bail!(
                "attachments total {:.1} MB; the limit is {} MB",
                total as f64 / 1048576.0,
                MAX_ATTACH >> 20
            );
        }
        let mut parts = Vec::new();
        for path in &images {
            parts.push(json!({"type": "image_url", "image_url": {"url": data_url(path)?}}));
        }
        for path in &files {
            parts.push(file_part(path)?);
        }
        parts.push(json!({"type": "text", "text": text}));
        messages.push(json!({"role": "user", "content": parts}));
    }
    let mut body = json!({"messages": messages, "stream": true});
    if let Some(m) = model.or(server.model.clone()) {
        body["model"] = json!(m);
    }
    if let Some(t) = temperature {
        body["temperature"] = json!(t);
    }
    if let Some(n) = max_tokens {
        body["max_tokens"] = json!(n);
    }
    if no_tools {
        body["tool_choice"] = json!("none");
    }

    let start = Instant::now();
    let mut thinking = false;
    let mut first: Option<f32> = None;
    let mut usage = Value::Null;
    let mut err = None;
    STREAMING.store(true, Ordering::Relaxed);
    let spinner = spinner::Spinner::start("thinking…");
    let res = c.stream("/v1/chat/completions", &body, &CANCEL, |ev| {
        spinner.stop();
        match ev {
            Sse::Comment(note) => {
                eprintln!("{}", comment_line(&note));
                spinner.resume("working…");
            }
            Sse::Data(d) if d == "[DONE]" => return Ok(false),
            Sse::Data(d) => {
                let v: Value = serde_json::from_str(&d)?;
                if let Some(e) = v["error"]["message"].as_str() {
                    err = Some(e.to_string());
                    return Ok(false);
                }
                if let Some(t) = v["choices"][0]["delta"]["content"]
                    .as_str()
                    .filter(|t| !t.is_empty())
                {
                    first.get_or_insert(start.elapsed().as_secs_f32());
                    print!("{}", style_think(t, &mut thinking));
                    std::io::stdout().flush().ok();
                    spinner.idle();
                }
                if !v["usage"].is_null() {
                    usage = v["usage"].clone();
                }
            }
        }
        Ok(true)
    });
    drop(spinner);
    STREAMING.store(false, Ordering::Relaxed);
    println!();
    res?;
    if let Some(e) = err {
        bail!(e);
    }
    if let (Some(n), Some(ttft)) = (usage["completion_tokens"].as_f64(), first) {
        // Rate over the tokens after the first one; too few tokens give a meaningless number.
        let gen_secs = (start.elapsed().as_secs_f32() - ttft).max(0.001);
        let rate = if n >= 8.0 {
            format!(" · ~{:.1} tok/s", (n as f32 - 1.0) / gen_secs)
        } else {
            String::new()
        };
        eprintln!(
            "\x1b[2m[{} prompt + {n} tokens{rate} · first token {ttft:.2}s]\x1b[0m",
            usage["prompt_tokens"]
        );
    } else if CANCEL.load(Ordering::Relaxed) {
        eprintln!("\x1b[2m[stopped]\x1b[0m");
    }
    Ok(())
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
    Command::new("status", "", "server status"),
    Command::new("help", "", "this help"),
    Command::new("exit", "", "quit          (Ctrl-C stops a running answer)"),
];

/// The slash-command popup. Lists from the server are fetched once per prompt, when first
/// shown.
struct ChatMenu<'c> {
    c: &'c Client,
    models: Option<Vec<Choice>>,
    personas: Option<Vec<Choice>>,
    convs: Option<Vec<Choice>>,
}

impl<'c> ChatMenu<'c> {
    fn new(c: &'c Client) -> Self {
        Self {
            c,
            models: None,
            personas: None,
            convs: None,
        }
    }

    fn list(c: &Client, path: &str, f: impl Fn(&Value) -> Choice) -> Vec<Choice> {
        c.get(path)
            .ok()
            .and_then(|v| v.as_array().map(|a| a.iter().map(&f).collect()))
            .unwrap_or_default()
    }

    fn choices(&mut self, words: &[&str]) -> Vec<Choice> {
        let c = self.c;
        match words {
            [] => command_choices(COMMANDS),
            ["/model"] => self
                .models
                .get_or_insert_with(|| {
                    Self::list(c, "/api/models", |m| {
                        Choice::new(
                            s(&m["id"]),
                            format!(
                                "{:.1} GB · {}{}",
                                m["size_bytes"].as_f64().unwrap_or(0.0) / 1e9,
                                s(&m["device"]),
                                if m["default"] == json!(true) {
                                    " · default"
                                } else {
                                    ""
                                }
                            ),
                        )
                    })
                })
                .clone(),
            ["/persona"] => self
                .personas
                .get_or_insert_with(|| {
                    Self::list(c, "/api/personas", |p| {
                        Choice::new(s(&p["name"]), truncate(s(&p["system_prompt"]), 60))
                    })
                })
                .clone(),
            ["/resume"] => self
                .convs
                .get_or_insert_with(|| {
                    let mut v = Self::list(c, "/api/conversations", |cv| {
                        Choice::new(
                            short(s(&cv["id"])),
                            format!(
                                "{}  · {}",
                                truncate(s(&cv["title"]), 44),
                                s(&cv["updated"]).get(..16).unwrap_or("")
                            ),
                        )
                    });
                    v.truncate(50);
                    v
                })
                .clone(),
            _ => Vec::new(),
        }
    }
}

fn repl(
    c: &Client,
    label: &str,
    model: Option<String>,
    persona: Option<String>,
    resume: Option<String>,
    ctx: Option<usize>,
) -> Result<()> {
    let mut conv: Value = match resume {
        Some(id) => {
            let v = c.get(&format!("/api/conversations/{}", enc(&id)))?;
            print_messages(&v["messages"]);
            v["conversation"].clone()
        }
        None => new_conversation(c, model.as_deref(), persona.as_deref())?,
    };
    ctxsel::pick(c, conv["model"].as_str(), ctx, true)?;
    println!(
        "rai → {label} ({}) · model {} · persona {}   (/help for commands)",
        c.base,
        s(&conv["model"]),
        s(&conv["persona"])
    );

    let mut rl = LineEditor::new();
    loop {
        let mut menu = ChatMenu::new(c);
        let line = match rl.read("\x1b[1;34myou>\x1b[0m ", &mut |w: &[&str]| menu.choices(w))? {
            Read::Line(l) => l,
            Read::Interrupted | Read::Eof => break,
        };
        let input = line.trim();
        if input.is_empty() {
            continue;
        }
        rl.add_history(input);
        let id = s(&conv["id"]).to_string();

        let mut body = json!({"content": input});
        if let Some(cmd) = input.strip_prefix('/') {
            let (name, arg) = cmd
                .split_once(' ')
                .map(|(a, b)| (a, b.trim()))
                .unwrap_or((cmd, ""));
            let res: Result<()> = (|| {
                match name {
                    "exit" | "quit" | "q" => return Err(anyhow::anyhow!("__exit")),
                    "help" | "?" => println!("{}", command_help(COMMANDS)),
                    "status" => status(c, label)?,
                    "new" => {
                        conv = new_conversation(
                            c,
                            Some(s(&conv["model"])),
                            Some(s(&conv["persona"])),
                        )?;
                        println!("New conversation {}", short(s(&conv["id"])));
                    }
                    "history" => {
                        for cv in c
                            .get("/api/conversations")?
                            .as_array()
                            .into_iter()
                            .flatten()
                            .take(20)
                        {
                            print_conv_line(cv);
                        }
                    }
                    "resume" if !arg.is_empty() => {
                        let v = c.get(&format!("/api/conversations/{}", enc(arg)))?;
                        conv = v["conversation"].clone();
                        println!("Resumed '{}'", s(&conv["title"]));
                        print_messages(&v["messages"]);
                    }
                    "persona" if arg.is_empty() => {
                        for p in c.get("/api/personas")?.as_array().into_iter().flatten() {
                            let mark = if p["name"] == conv["persona"] {
                                "*"
                            } else {
                                " "
                            };
                            println!("{mark} {:<12} {}", s(&p["name"]), s(&p["system_prompt"]));
                        }
                    }
                    "persona" => {
                        conv = c.patch(
                            &format!("/api/conversations/{id}"),
                            &json!({"persona": arg}),
                        )?;
                        println!("Persona: {}", s(&conv["persona"]));
                    }
                    "model" if arg.is_empty() => models(c)?,
                    "model" => {
                        conv =
                            c.patch(&format!("/api/conversations/{id}"), &json!({"model": arg}))?;
                        println!("Model: {}", s(&conv["model"]));
                        ctxsel::pick(c, conv["model"].as_str(), ctx, true)?;
                    }
                    "ctx" if arg.is_empty() => {
                        let id = s(&conv["model"]);
                        let v = c.get(&format!("/api/models/{}/context", enc(id)))?;
                        let opts: Vec<String> = v["options"]
                            .as_array()
                            .into_iter()
                            .flatten()
                            .filter_map(|o| o.as_u64().map(|n| agent::ctx::fmt_ctx(n as usize)))
                            .collect();
                        println!(
                            "Context window: {} (available on the server: {})",
                            agent::ctx::fmt_ctx(v["current"].as_u64().unwrap_or(0) as usize),
                            if opts.is_empty() {
                                "fixed".into()
                            } else {
                                opts.join(", ")
                            }
                        );
                    }
                    "ctx" => {
                        let size = agent::ctx::parse_ctx(arg)?;
                        ctxsel::pick(c, conv["model"].as_str(), Some(size), false)?;
                    }
                    "regen" => body = json!({"regenerate": true}),
                    _ => println!("Unknown command. {}", command_help(COMMANDS)),
                }
                Ok(())
            })();
            match res {
                Err(e) if e.to_string() == "__exit" => break,
                Err(e) => {
                    println!("\x1b[31m{e:#}\x1b[0m");
                    continue;
                }
                Ok(()) if name != "regen" => continue,
                Ok(()) => {}
            }
        }

        print!("\x1b[1;32mrustai>\x1b[0m ");
        std::io::stdout().flush().ok();
        CANCEL.store(false, Ordering::Relaxed);
        STREAMING.store(true, Ordering::Relaxed);
        let mut stats = Value::Null;
        let mut thinking = false;
        let spinner = spinner::Spinner::start("thinking…");
        let res = c.stream(
            &format!("/api/conversations/{id}/messages"),
            &body,
            &CANCEL,
            |ev| {
                let Sse::Data(d) = ev else { return Ok(true) };
                let v: Value = serde_json::from_str(&d)?;
                spinner.stop();
                match v["type"].as_str() {
                    Some("token") => {
                        print!("{}", style_think(s(&v["text"]), &mut thinking));
                        std::io::stdout().flush().ok();
                        spinner.idle();
                    }
                    Some("status") => {
                        eprint!("\x1b[2m[{}]\x1b[0m ", s(&v["text"]));
                        spinner.resume("thinking…");
                    }
                    Some("tool_call") => {
                        eprintln!("{}", tool_call_line(&v));
                        spinner.resume("running tool…");
                    }
                    Some("tool_result") => {
                        eprintln!("{}", tool_result_line(&v));
                        spinner.resume("thinking…");
                    }
                    Some("error") => println!("\n\x1b[31m{}\x1b[0m", s(&v["text"])),
                    Some("done") => {
                        stats = v["stats"].clone();
                        return Ok(false);
                    }
                    _ => {}
                }
                Ok(true)
            },
        );
        drop(spinner);
        STREAMING.store(false, Ordering::Relaxed);
        println!();
        match res {
            Err(e) => println!("\x1b[31m{e:#}\x1b[0m"),
            Ok(()) if CANCEL.load(Ordering::Relaxed) => eprintln!("\x1b[2m[stopped]\x1b[0m"),
            Ok(()) if !stats.is_null() => eprintln!(
                "\x1b[2m[{} prompt + {} generated tokens · {:.1} tok/s · first token {:.2}s]\x1b[0m",
                stats["input_tokens"],
                stats["output_tokens"],
                stats["tokens_per_sec"].as_f64().unwrap_or(0.0),
                stats["ttft_ms"].as_f64().unwrap_or(0.0) / 1000.0
            ),
            Ok(()) => {}
        }
        // Refresh (title is set after the first exchange).
        if let Ok(v) = c.get(&format!("/api/conversations/{id}")) {
            conv = v["conversation"].clone();
        }
    }
    Ok(())
}

fn new_conversation(c: &Client, model: Option<&str>, persona: Option<&str>) -> Result<Value> {
    let mut body = json!({});
    if let Some(m) = model {
        body["model"] = json!(m);
    }
    if let Some(p) = persona {
        body["persona"] = json!(p);
    }
    c.post("/api/conversations", &body)
}

fn print_conv_line(cv: &Value) {
    println!(
        "  {}  {:<44}  {:<28}  {}",
        short(s(&cv["id"])),
        truncate(s(&cv["title"]), 44),
        s(&cv["model"]),
        s(&cv["updated"]).get(..16).unwrap_or("")
    );
}

fn print_messages(msgs: &Value) {
    for m in msgs.as_array().into_iter().flatten() {
        let color = if m["role"] == json!("user") {
            "1;34"
        } else {
            "1;32"
        };
        println!(
            "\x1b[{color}m{}>\x1b[0m {}",
            s(&m["role"]),
            s(&m["content"])
        );
    }
}

fn s(v: &Value) -> &str {
    v.as_str().unwrap_or("")
}

fn or_dash(v: &Value) -> &str {
    v.as_str().unwrap_or("—")
}

fn short(id: &str) -> &str {
    id.get(..8).unwrap_or(id)
}

fn truncate(t: &str, n: usize) -> String {
    if t.chars().count() <= n {
        t.to_string()
    } else {
        format!("{}…", t.chars().take(n - 1).collect::<String>())
    }
}

/// `⚙ pdf_to_text(source=report.pdf)` — compact, one line.
fn tool_call_line(v: &Value) -> String {
    let args = match &v["arguments"] {
        Value::Object(m) => m
            .iter()
            .map(|(k, x)| {
                let val = match x {
                    Value::String(t) => t.clone(),
                    o => o.to_string(),
                };
                let val: String = val.replace('\n', " ").chars().take(60).collect();
                format!("{k}={val}")
            })
            .collect::<Vec<_>>()
            .join(", "),
        Value::Null => String::new(),
        o => o.to_string().chars().take(80).collect(),
    };
    format!("\x1b[2m⚙ {}({args})\x1b[0m", s(&v["name"]))
}

fn tool_result_line(v: &Value) -> String {
    let ok = v["ok"].as_bool().unwrap_or(true);
    let body = v["summary"].as_str().or(v["output"].as_str()).unwrap_or("");
    let lines: Vec<&str> = body
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.chars().all(|c| c == '─' || c == '-'))
        .collect();
    let text = lines
        .iter()
        .find(|l| l.to_lowercase().starts_with("result") || l.to_lowercase().starts_with("answer"))
        .or(lines.first())
        .copied()
        .unwrap_or("")
        .chars()
        .take(100)
        .collect::<String>();
    if ok {
        format!("\x1b[2m  ✓ {} {text}\x1b[0m", s(&v["name"]))
    } else {
        format!("\x1b[33m  ✗ {} {text}\x1b[0m", s(&v["name"]))
    }
}

/// SSE comments from the OpenAI endpoint: tool activity as JSON, anything else is a note.
fn comment_line(note: &str) -> String {
    let parse = |p: &str| {
        note.strip_prefix(p)
            .and_then(|j| serde_json::from_str::<Value>(j.trim()).ok())
    };
    if let Some(v) = parse("tool_call") {
        tool_call_line(&v)
    } else if let Some(v) = parse("tool_result") {
        tool_result_line(&v)
    } else {
        format!("\x1b[2m{note}\x1b[0m")
    }
}

/// A document attachment as an OpenAI `file` content part.
fn file_part(path: &std::path::Path) -> Result<Value> {
    use base64::Engine as _;
    let bytes = std::fs::read(path).with_context(|| format!("cannot read {}", path.display()))?;
    let ext = path
        .extension()
        .map(|e| e.to_string_lossy().to_lowercase())
        .unwrap_or_default();
    let mime = match ext.as_str() {
        "pdf" => "application/pdf",
        "docx" => "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "xlsx" => "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        "pptx" => "application/vnd.openxmlformats-officedocument.presentationml.presentation",
        "doc" => "application/msword",
        "xls" => "application/vnd.ms-excel",
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "csv" => "text/csv",
        "txt" | "md" | "log" => "text/plain",
        "json" => "application/json",
        _ => "application/octet-stream",
    };
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_else(|| "upload.bin".into());
    Ok(json!({"type": "file", "file": {
        "filename": name,
        "file_data": format!("data:{mime};base64,{}", base64::engine::general_purpose::STANDARD.encode(bytes)),
    }}))
}

/// Read an image file as a `data:` URL (the server only accepts inline images).
fn data_url(path: &std::path::Path) -> Result<String> {
    use base64::Engine as _;
    let bytes =
        std::fs::read(path).map_err(|e| anyhow::anyhow!("reading {}: {e}", path.display()))?;
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_lowercase();
    let mime = match ext.as_str() {
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "webp" => "image/webp",
        "gif" => "image/gif",
        "bmp" => "image/bmp",
        _ => bail!(
            "{}: unsupported image type (png, jpg, webp, gif, bmp)",
            path.display()
        ),
    };
    Ok(format!(
        "data:{mime};base64,{}",
        base64::engine::general_purpose::STANDARD.encode(bytes)
    ))
}

/// Percent-encode a path segment.
fn enc(seg: &str) -> String {
    seg.bytes()
        .map(|b| match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                (b as char).to_string()
            }
            _ => format!("%{b:02X}"),
        })
        .collect()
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
