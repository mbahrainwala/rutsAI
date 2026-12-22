//! `rustai mcp`: a Model Context Protocol server on stdin/stdout, so Claude Code (or any MCP
//! client) can hand light tasks to a local model. It forwards to the OpenAI API of a running
//! `rustai serve` (started in the background if none answers), so every client shares one
//! loaded model.
//!
//! Files are read here, not by the client: the client sends paths, and only the local model's
//! answer goes back into its context. That is what saves the client's tokens. PDFs (OCR for
//! scans), Office documents, spreadsheets and images (OCR) go through rustAI's own document
//! tools; anything else is read as text.

use std::io::{BufRead, Write};
use std::path::Path;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use serde_json::{Value, json};

use crate::config::Config;
use crate::paths::Paths;
use crate::tools::{Policy, Scope, Toolkit, catalog};

/// Most characters of file content sent with one request (~50K tokens, inside the 64K window
/// of a partly offloaded model with room for the reply).
const MAX_FILE_CHARS: usize = 180_000;
/// How long to wait for a `rustai serve` started here to answer.
const START_TIMEOUT: Duration = Duration::from_secs(90);
const PROTOCOL_VERSION: &str = "2025-06-18";

struct Backend {
    base: String,
    key: Option<String>,
    model: Option<String>,
    http: reqwest::blocking::Client,
    paths: Paths,
    tools: Toolkit,
}

pub fn run(paths: Paths, config: &Config, model: Option<String>) -> Result<()> {
    let host = match config.server.host.as_str() {
        "0.0.0.0" | "" => "127.0.0.1".to_string(),
        h => h.to_string(),
    };
    let backend = Backend {
        base: format!("http://{host}:{}/v1", config.server.port),
        key: config.server.effective_api_key(),
        model,
        http: reqwest::blocking::Client::builder()
            .timeout(Duration::from_secs(30 * 60))
            .build()?,
        tools: Toolkit::new(
            Policy::from_config(&config.tools, &paths.home),
            paths.home.clone(),
        ),
        paths,
    };
    let stdin = std::io::stdin();
    let mut out = std::io::stdout().lock();
    for line in stdin.lock().lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let msg: Value = match serde_json::from_str(&line) {
            Ok(v) => v,
            Err(e) => {
                reply(
                    &mut out,
                    &error(Value::Null, -32700, &format!("parse error: {e}")),
                )?;
                continue;
            }
        };
        // Notifications (no id) get no answer.
        let Some(id) = msg.get("id").cloned() else {
            continue;
        };
        let method = msg["method"].as_str().unwrap_or("");
        let resp = match method {
            "initialize" => ok(
                id,
                json!({
                    "protocolVersion": msg["params"]["protocolVersion"].as_str().unwrap_or(PROTOCOL_VERSION),
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "rustai", "version": env!("CARGO_PKG_VERSION")},
                    "instructions": "Runs a local LLM on this machine. Use local_llm for light, \
                        self-contained tasks (summarizing or searching long text files, drafting, \
                        simple code, reformatting) to save tokens. Pass file paths in `files` \
                        instead of reading the files yourself. Check its answers: it is a much \
                        smaller model than you.",
                }),
            ),
            "ping" => ok(id, json!({})),
            "tools/list" => ok(id, json!({"tools": [tool_schema()]})),
            "tools/call" => {
                let name = msg["params"]["name"].as_str().unwrap_or("");
                let args = &msg["params"]["arguments"];
                if name != "local_llm" {
                    error(id, -32602, &format!("unknown tool {name}"))
                } else {
                    match backend.call(args) {
                        Ok(text) => ok(id, json!({"content": [{"type": "text", "text": text}]})),
                        Err(e) => ok(
                            id,
                            json!({"content": [{"type": "text", "text": format!("{e:#}")}], "isError": true}),
                        ),
                    }
                }
            }
            _ => error(id, -32601, &format!("method not found: {method}")),
        };
        reply(&mut out, &resp)?;
    }
    Ok(())
}

fn tool_schema() -> Value {
    json!({
        "name": "local_llm",
        "description": "Ask the local LLM running on this machine (free, private, no API tokens). \
            Good for light, self-contained tasks: summarizing or extracting from long text files, \
            first drafts, simple or boilerplate code, reformatting, classifying, translating. \
            List files in `files` and it reads them itself, so their contents never enter your \
            context. It is smaller and less reliable than you: verify anything important. \
            Reads text files, PDFs (OCR for scans), Word/PowerPoint/RTF, spreadsheets and \
            images (OCR).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {"type": "string", "description": "The task, self-contained: the local model sees nothing of this conversation."},
                "files": {"type": "array", "items": {"type": "string"}, "description": "Absolute paths of files to include: text, PDF, docx/pptx/rtf, xlsx/xls/ods, or images."},
                "system": {"type": "string", "description": "Optional system prompt."},
                "think": {"type": "boolean", "description": "Let the model reason before answering: slower, better on harder problems. Default false."},
                "max_tokens": {"type": "integer", "description": "Longest answer, in tokens. Default 4096."}
            },
            "required": ["prompt"]
        }
    })
}

impl Backend {
    fn call(&self, args: &Value) -> Result<String> {
        let prompt = args["prompt"].as_str().context("`prompt` is required")?;
        let files: Vec<String> = args["files"]
            .as_array()
            .map(|a| {
                a.iter()
                    .filter_map(|v| v.as_str().map(str::to_string))
                    .collect()
            })
            .unwrap_or_default();
        let mut user = String::new();
        let mut used = 0usize;
        for f in &files {
            let (text, truncated) =
                self.document_text(Path::new(f), MAX_FILE_CHARS.saturating_sub(used))?;
            used += text.len();
            user += &format!("File: {f}\n```\n{text}\n```\n");
            if truncated {
                user += "(truncated: too long to include in full)\n";
            }
            user += "\n";
        }
        user += prompt;
        let mut messages = Vec::new();
        if let Some(s) = args["system"].as_str().filter(|s| !s.is_empty()) {
            messages.push(json!({"role": "system", "content": s}));
        }
        messages.push(json!({"role": "user", "content": user}));
        let mut body = json!({
            "messages": messages,
            "max_tokens": args["max_tokens"].as_u64().unwrap_or(4096),
            "tool_choice": "none",
        });
        if let Some(m) = &self.model {
            body["model"] = json!(m);
        }
        if !args["think"].as_bool().unwrap_or(false) {
            body["reasoning_effort"] = json!("none");
        }
        self.ensure_server()?;
        let started = Instant::now();
        let mut req = self
            .http
            .post(format!("{}/chat/completions", self.base))
            .json(&body);
        if let Some(k) = &self.key {
            req = req.bearer_auth(k);
        }
        let resp = req.send().context("the rustAI server did not answer")?;
        let status = resp.status();
        let v: Value = resp
            .json()
            .context("unreadable answer from the rustAI server")?;
        if !status.is_success() {
            bail!(
                "rustAI server error {status}: {}",
                v["error"]["message"].as_str().unwrap_or(&v.to_string())
            );
        }
        // Thinking models may still send an (empty or full) reasoning block: only the answer goes back.
        let text = agent::prompt::strip_think(
            v["choices"][0]["message"]["content"].as_str().unwrap_or(""),
        );
        let text = text.trim();
        Ok(format!(
            "{text}\n\n[local {} · {} tokens · {:.0}s]",
            v["model"].as_str().unwrap_or("model"),
            v["usage"]["completion_tokens"].as_u64().unwrap_or(0),
            started.elapsed().as_secs_f64()
        ))
    }

    fn alive(&self) -> bool {
        let mut req = self
            .http
            .get(format!("{}/models", self.base))
            .timeout(Duration::from_secs(3));
        if let Some(k) = &self.key {
            req = req.bearer_auth(k);
        }
        req.send().is_ok_and(|r| r.status().is_success())
    }

    /// Start `rustai serve` in the background unless one already answers.
    fn ensure_server(&self) -> Result<()> {
        if self.alive() {
            return Ok(());
        }
        let exe = std::env::current_exe()?;
        let logs = self.paths.home.join("logs");
        std::fs::create_dir_all(&logs)?;
        let log = std::fs::File::create(logs.join("serve-mcp.log"))?;
        let mut cmd = std::process::Command::new(exe);
        cmd.arg("serve")
            .stdin(std::process::Stdio::null())
            .stdout(log.try_clone()?)
            .stderr(log);
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            const DETACHED_PROCESS: u32 = 0x0000_0008;
            const CREATE_NEW_PROCESS_GROUP: u32 = 0x0000_0200;
            cmd.creation_flags(CREATE_NO_WINDOW | DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP);
        }
        keep_stdio_private();
        cmd.spawn().context("could not start `rustai serve`")?;
        let start = Instant::now();
        while start.elapsed() < START_TIMEOUT {
            std::thread::sleep(Duration::from_millis(500));
            if self.alive() {
                return Ok(());
            }
        }
        bail!(
            "started `rustai serve` but it did not answer within {}s (log: {})",
            START_TIMEOUT.as_secs(),
            logs.join("serve-mcp.log").display()
        )
    }
}

/// Stop child processes from inheriting this process's stdin/stdout/stderr. Windows passes every
/// inheritable handle to a child, so the long-lived `rustai serve` started here would hold the
/// client's pipes open, and a client waiting for them to close at shutdown would hang.
fn keep_stdio_private() {
    #[cfg(windows)]
    {
        use std::os::windows::io::AsRawHandle;
        const HANDLE_FLAG_INHERIT: u32 = 1;
        unsafe extern "system" {
            fn SetHandleInformation(handle: *mut std::ffi::c_void, mask: u32, flags: u32) -> i32;
        }
        for h in [
            std::io::stdin().as_raw_handle(),
            std::io::stdout().as_raw_handle(),
            std::io::stderr().as_raw_handle(),
        ] {
            // SAFETY: the process's own std handles, valid for its lifetime; failure is harmless.
            unsafe {
                SetHandleInformation(h, HANDLE_FLAG_INHERIT, 0);
            }
        }
    }
}

/// The rustAI tool that turns a file with extension `ext` into text, if it isn't plain text.
fn reader_for(ext: &str) -> Option<&'static str> {
    Some(match ext {
        "pdf" => "pdf_to_text",
        "docx" | "doc" | "odt" | "pptx" | "rtf" => "doc_to_text",
        "xlsx" | "xls" | "xlsm" | "ods" => "excel_to_text",
        "png" | "jpg" | "jpeg" | "gif" | "webp" | "bmp" | "tif" | "tiff" => "image_to_text",
        _ => return None,
    })
}

/// `text` cut to `limit` bytes on a character boundary (and whether it was cut).
fn cut(text: String, limit: usize) -> (String, bool) {
    if text.len() <= limit {
        return (text, false);
    }
    let mut end = limit;
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    (text[..end].to_string(), true)
}

/// A plain text file's content.
fn read_plain(path: &Path) -> Result<String> {
    let bytes = std::fs::read(path).with_context(|| format!("can't read {}", path.display()))?;
    if bytes.iter().take(8000).any(|&b| b == 0) {
        bail!(
            "{} is a binary file the local model can't read (it reads text, PDF, Office documents, \
             spreadsheets and images)",
            path.display()
        );
    }
    Ok(String::from_utf8_lossy(&bytes).into_owned())
}

impl Backend {
    /// A file's content as text, cut to `limit` bytes (and whether it was cut).
    fn document_text(&self, path: &Path, limit: usize) -> Result<(String, bool)> {
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_lowercase();
        let Some(name) = reader_for(&ext) else {
            return Ok(cut(read_plain(path)?, limit));
        };
        let tool = catalog::get(name).with_context(|| format!("rustAI has no {name} tool"))?;
        // The client named this file, so this request may read it (the secrets filter still
        // applies), wherever tools.read_dirs points.
        let mut scope = Scope::local();
        scope.extra_read.push(path.to_path_buf());
        let ctx = self.tools.ctx(scope);
        let (ok, out) = crate::tools::run(&ctx, tool, &json!({"source": path.to_string_lossy()}));
        if !ok {
            bail!("{}: {out}", path.display());
        }
        Ok(cut(out, limit))
    }
}

fn ok(id: Value, result: Value) -> Value {
    json!({"jsonrpc": "2.0", "id": id, "result": result})
}

fn error(id: Value, code: i64, message: &str) -> Value {
    json!({"jsonrpc": "2.0", "id": id, "error": {"code": code, "message": message}})
}

fn reply(out: &mut impl Write, v: &Value) -> Result<()> {
    writeln!(out, "{v}")?;
    out.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cuts_text_on_char_boundary() {
        let dir = std::env::temp_dir().join(format!("rustai-mcp-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let f = dir.join("a.txt");
        std::fs::write(&f, "héllo wörld").unwrap();
        let text = read_plain(&f).unwrap();
        assert_eq!(cut(text.clone(), 2), ("h".to_string(), true));
        assert_eq!(cut(text, 100), ("héllo wörld".to_string(), false));
        std::fs::write(&f, [0u8, 1, 2]).unwrap();
        assert!(read_plain(&f).is_err());
        assert_eq!(reader_for("pdf"), Some("pdf_to_text"));
        assert_eq!(reader_for("xlsx"), Some("excel_to_text"));
        assert_eq!(reader_for("rs"), None);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn schema_requires_prompt() {
        assert_eq!(tool_schema()["inputSchema"]["required"], json!(["prompt"]));
    }
}

#[cfg(test)]
mod live {
    /// RUSTAI_MCP_DOC=<file> cargo test -p rustai --bin rustai mcp::live -- --ignored --nocapture
    #[test]
    #[ignore]
    fn reads_document() {
        let Ok(f) = std::env::var("RUSTAI_MCP_DOC") else {
            return;
        };
        let paths = crate::paths::Paths::resolve().unwrap();
        let config = crate::config::Config::load(&paths).unwrap();
        let b = super::Backend {
            base: String::new(),
            key: None,
            model: None,
            http: reqwest::blocking::Client::new(),
            tools: crate::tools::Toolkit::new(
                crate::tools::Policy::from_config(&config.tools, &paths.home),
                paths.home.clone(),
            ),
            paths,
        };
        let (t, cut) = b.document_text(std::path::Path::new(&f), 180_000).unwrap();
        println!(
            "chars={} cut={cut} first={:?}",
            t.len(),
            t.lines().find(|l| !l.trim().is_empty())
        );
        if std::env::var_os("RUSTAI_MCP_DOC_FULL").is_some() {
            println!("{t}");
        }
    }
}
