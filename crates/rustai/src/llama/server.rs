//! One `llama-server` process per loaded model. Requests go to its OpenAI-compatible
//! `/v1/chat/completions` endpoint (streaming). The model's chat template, tool-call parsing and
//! speculative decoding all happen inside llama.cpp; tool calls are handed back in the same
//! `<tool_call>{…}</tool_call>` text form the OpenVINO path produces, so the tool loop is shared.

use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use base64::Engine as _;
use serde_json::{Value, json};

use crate::engine::{ChatMessage, GenParams, GenStats, Image};

/// What to start: model files, where they run, and the server's settings.
#[derive(Clone, Debug)]
pub struct LlamaTarget {
    pub exe: PathBuf,
    pub model: PathBuf,
    /// Vision projector for multimodal GGUF models.
    pub mmproj: Option<PathBuf>,
    /// llama.cpp GPU id ("CUDA0", "Vulkan1", …); `None` runs on the CPU.
    pub gpu: Option<String>,
    /// Put every layer on the GPU (`-ngl all`). For models known to fit: llama.cpp's own
    /// `-ngl auto` keeps ~2 GiB free and so leaves layers on the CPU on 8 GB cards, which cut a
    /// 9B model from 55 to 19 tok/s on an RTX 5060 Laptop GPU. `false`: let llama.cpp fit it.
    pub all_layers: bool,
    /// Run the vision projector on the GPU. Only when there's room to spare: on an 8 GB card
    /// it pushed the model into shared system memory (55 → 40 tok/s). On the CPU it only makes
    /// reading images slower.
    pub mmproj_on_gpu: bool,
    pub ctx: u32,
    /// KV cache type ("q8_0", …); `None`: llama.cpp's default (f16).
    pub kv_cache: Option<&'static str>,
    pub threads: u32,
    pub draft: Option<LlamaDraft>,
    /// Server output goes here (for diagnosing load failures).
    pub log: PathBuf,
}

#[derive(Clone, Debug)]
pub struct LlamaDraft {
    pub model: PathBuf,
    /// llama.cpp GPU id for the draft; `None` runs it on the CPU.
    pub gpu: Option<String>,
    pub max_tokens: usize,
}

pub struct LlamaServer {
    child: Child,
    base: String,
    client: reqwest::blocking::Client,
    log: PathBuf,
}

impl LlamaServer {
    /// Start the server and wait until the model is loaded.
    pub fn start(t: &LlamaTarget) -> Result<Self> {
        let port = free_port()?;
        let mut cmd = Command::new(&t.exe);
        cmd.arg("-m")
            .arg(&t.model)
            .args(["--host", "127.0.0.1", "--port", &port.to_string()])
            .args([
                "--jinja",
                "--reasoning-format",
                "none",
                "--no-webui",
                "-np",
                "1",
            ])
            .args(["-c", &t.ctx.to_string()]);
        if t.threads > 0 {
            cmd.args(["-t", &t.threads.to_string()]);
        }
        match &t.gpu {
            // "auto" offloads as many layers as fit in the GPU's memory.
            Some(dev) => cmd.args([
                "--device",
                dev,
                "-ngl",
                if t.all_layers { "all" } else { "auto" },
            ]),
            None => cmd.args(["--device", "none", "-ngl", "0"]),
        };
        if let Some(kv) = t.kv_cache {
            // A quantized V cache needs flash attention.
            cmd.args([
                "--cache-type-k",
                kv,
                "--cache-type-v",
                kv,
                "--flash-attn",
                "on",
            ]);
        }
        if let Some(mm) = &t.mmproj {
            cmd.arg("--mmproj").arg(mm);
            if t.gpu.is_none() || !t.mmproj_on_gpu {
                cmd.arg("--no-mmproj-offload");
            }
        }
        if let Some(d) = &t.draft {
            cmd.arg("-md")
                .arg(&d.model)
                .args(["--spec-type", "draft-simple"])
                .args(["--spec-draft-n-max", &d.max_tokens.max(1).to_string()]);
            match &d.gpu {
                // Placed only where it was checked to fit, so all of it goes there.
                Some(dev) => cmd.args(["--device-draft", dev, "-ngld", "all"]),
                None => cmd.args(["--device-draft", "none", "-ngld", "0"]),
            };
        }
        if let Some(parent) = t.log.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let log = std::fs::File::create(&t.log)?;
        cmd.stdin(Stdio::null())
            .stdout(log.try_clone()?)
            .stderr(log);
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            cmd.creation_flags(CREATE_NO_WINDOW);
        }
        tracing::info!(cmd = ?cmd, "starting llama-server");
        let child = cmd
            .spawn()
            .with_context(|| format!("starting {}", t.exe.display()))?;
        // Ends with rustAI even when rustAI is killed instead of exiting.
        crate::child_guard::tie(&child);
        let mut server = Self {
            child,
            base: format!("http://127.0.0.1:{port}"),
            client: reqwest::blocking::Client::builder().timeout(None).build()?,
            log: t.log.clone(),
        };
        server.wait_ready(Duration::from_secs(30 * 60))?;
        Ok(server)
    }

    fn wait_ready(&mut self, limit: Duration) -> Result<()> {
        let started = Instant::now();
        loop {
            if let Some(status) = self.child.try_wait()? {
                bail!(
                    "llama-server exited ({status}) while loading the model:\n{}",
                    log_tail(&self.log, 12)
                );
            }
            if let Ok(r) = self
                .client
                .get(format!("{}/health", self.base))
                .timeout(Duration::from_secs(2))
                .send()
                && r.status().is_success()
            {
                return Ok(());
            }
            if started.elapsed() > limit {
                bail!(
                    "llama-server did not finish loading in {} minutes",
                    limit.as_secs() / 60
                );
            }
            std::thread::sleep(Duration::from_millis(250));
        }
    }

    /// Generate a reply; `on_token` gets text chunks and returns `false` to stop.
    pub fn generate(
        &mut self,
        messages: &[ChatMessage],
        images: &[Image],
        tools: Option<&Value>,
        params: &GenParams,
        on_token: &mut dyn FnMut(&str) -> bool,
    ) -> Result<GenStats> {
        let mut body = json!({
            "messages": openai_messages(messages, images)?,
            "stream": true,
            "max_tokens": params.max_new_tokens,
            "temperature": params.temperature,
            "top_p": params.top_p,
            "top_k": params.top_k,
            "cache_prompt": true,
        });
        if params.repetition_penalty > 0.0 {
            body["repeat_penalty"] = json!(params.repetition_penalty);
        }
        if let Some(seed) = params.seed {
            body["seed"] = json!(seed);
        }
        if params.no_think {
            body["chat_template_kwargs"] = json!({ "enable_thinking": false });
        }
        if !params.stop.is_empty() {
            body["stop"] = json!(params.stop);
        }
        if let Some(t) = tools.filter(|t| t.as_array().is_some_and(|a| !a.is_empty())) {
            body["tools"] = t.clone();
        }
        let resp = self
            .client
            .post(format!("{}/v1/chat/completions", self.base))
            .json(&body)
            .send()
            .context("llama-server request failed")?;
        if !resp.status().is_success() {
            let status = resp.status();
            let text = resp.text().unwrap_or_default();
            bail!("llama-server returned {status}: {}", error_message(&text));
        }

        let mut stats = GenStats::default();
        let mut calls: Vec<(String, String)> = Vec::new(); // (name, arguments JSON text)
        let mut stopped = false;
        let mut finish = String::new();
        for line in BufReader::new(resp).lines() {
            let line = line.context("reading llama-server stream")?;
            let Some(data) = line.strip_prefix("data: ") else {
                continue;
            };
            if data.trim() == "[DONE]" {
                break;
            }
            let Ok(v) = serde_json::from_str::<Value>(data) else {
                continue;
            };
            if let Some(err) = v.get("error") {
                bail!(
                    "llama-server: {}",
                    err["message"].as_str().unwrap_or("error")
                );
            }
            let choice = &v["choices"][0];
            let delta = &choice["delta"];
            if let Some(text) = delta["content"].as_str()
                && !text.is_empty()
                && !on_token(text)
            {
                stopped = true;
                break; // dropping the response closes the connection, which stops generation
            }
            if let Some(tcs) = delta["tool_calls"].as_array() {
                for tc in tcs {
                    let i = tc["index"].as_u64().unwrap_or(0) as usize;
                    while calls.len() <= i {
                        calls.push((String::new(), String::new()));
                    }
                    if let Some(n) = tc["function"]["name"].as_str() {
                        calls[i].0.push_str(n);
                    }
                    if let Some(a) = tc["function"]["arguments"].as_str() {
                        calls[i].1.push_str(a);
                    }
                }
            }
            if let Some(f) = choice["finish_reason"].as_str() {
                finish = f.to_string();
            }
            if let Some(t) = v.get("timings") {
                stats.input_tokens = t["prompt_n"].as_u64().unwrap_or(0) as usize
                    + t["cache_n"].as_u64().unwrap_or(0) as usize;
                stats.output_tokens = t["predicted_n"].as_u64().unwrap_or(0) as usize;
                stats.tokens_per_sec = t["predicted_per_second"].as_f64().unwrap_or(0.0) as f32;
                stats.ttft_ms = t["prompt_ms"].as_f64().unwrap_or(0.0) as f32;
                if let (Some(n), Some(acc)) =
                    (t["draft_n"].as_u64(), t["draft_n_accepted"].as_u64())
                    && n > 0
                {
                    stats.draft_acceptance = Some(acc as f32 / n as f32);
                }
            }
        }
        // Hand tool calls on in the text form the shared tool-call parser reads.
        if !stopped {
            for (name, args) in calls.iter().filter(|(n, _)| !n.is_empty()) {
                // Arguments cut off by the token limit: keep what arrived (the agent then tells
                // the model its call was cut off) rather than dropping every parameter.
                let args: Value = serde_json::from_str(args)
                    .ok()
                    .or_else(|| crate::tools::parse::close_truncated(args))
                    .unwrap_or_else(|| json!({}));
                let text = format!(
                    "\n<tool_call>\n{}\n</tool_call>",
                    json!({"name": name, "arguments": args})
                );
                if !on_token(&text) {
                    stopped = true;
                    break;
                }
            }
        }
        stats.finish_reason = if stopped {
            "cancelled".into()
        } else if finish == "length" {
            "length".into()
        } else {
            "stop".into()
        };
        Ok(stats)
    }
}

impl Drop for LlamaServer {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Our messages as OpenAI chat messages: tool-call arguments as JSON strings, and images (for
/// the latest user message) as PNG data URLs.
fn openai_messages(messages: &[ChatMessage], images: &[Image]) -> Result<Vec<Value>> {
    let last_user = messages.iter().rposition(|m| m.role == "user");
    let mut out = Vec::with_capacity(messages.len());
    for (i, m) in messages.iter().enumerate() {
        let mut v = json!({"role": m.role, "content": m.content});
        if Some(i) == last_user && !images.is_empty() {
            let mut parts = vec![json!({"type": "text", "text": m.content})];
            for img in images {
                parts.push(json!({"type": "image_url", "image_url": {"url": png_data_url(img)?}}));
            }
            v["content"] = Value::Array(parts);
        }
        if !m.tool_calls.is_empty() {
            v["tool_calls"] = m
                .tool_calls
                .iter()
                .map(|c| {
                    json!({
                        "id": c.id,
                        "type": "function",
                        "function": {
                            "name": c.function.name,
                            "arguments": match &c.function.arguments {
                                Value::String(s) => s.clone(),
                                other => other.to_string(),
                            },
                        },
                    })
                })
                .collect();
        }
        if let Some(id) = &m.tool_call_id {
            v["tool_call_id"] = json!(id);
        }
        if let Some(n) = &m.name {
            v["name"] = json!(n);
        }
        out.push(v);
    }
    Ok(out)
}

fn png_data_url(img: &Image) -> Result<String> {
    let buf = image::RgbImage::from_raw(img.width, img.height, img.rgb.clone())
        .context("invalid image buffer")?;
    let mut png = std::io::Cursor::new(Vec::new());
    buf.write_to(&mut png, image::ImageFormat::Png)?;
    Ok(format!(
        "data:image/png;base64,{}",
        base64::engine::general_purpose::STANDARD.encode(png.into_inner())
    ))
}

fn error_message(body: &str) -> String {
    serde_json::from_str::<Value>(body)
        .ok()
        .and_then(|v| v["error"]["message"].as_str().map(str::to_string))
        .unwrap_or_else(|| body.chars().take(400).collect())
}

/// A free TCP port on localhost.
fn free_port() -> Result<u16> {
    let l = std::net::TcpListener::bind("127.0.0.1:0")?;
    Ok(l.local_addr()?.port())
}

/// The last `n` meaningful lines of the server log.
fn log_tail(path: &Path, n: usize) -> String {
    let text = std::fs::read_to_string(path).unwrap_or_default();
    let lines: Vec<&str> = text.lines().filter(|l| !l.trim().is_empty()).collect();
    lines[lines.len().saturating_sub(n)..].join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::{FunctionCall, ToolCall};

    #[test]
    fn messages_use_string_arguments() {
        let mut a = ChatMessage::new("assistant", "");
        a.tool_calls = vec![ToolCall {
            id: "c1".into(),
            kind: "function".into(),
            function: FunctionCall {
                name: "calculate".into(),
                arguments: json!({"expression": "2+2"}),
            },
        }];
        let msgs = openai_messages(&[ChatMessage::new("user", "hi"), a], &[]).unwrap();
        assert_eq!(
            msgs[1]["tool_calls"][0]["function"]["arguments"],
            json!("{\"expression\":\"2+2\"}")
        );
    }
}
