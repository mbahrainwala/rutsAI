//! Blocking HTTP client for the rustAI server API, including Server-Sent-Event streams.

use std::io::{BufRead, BufReader};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use anyhow::{Context, Result, anyhow, bail};
use reqwest::Method;
use reqwest::blocking::{Client as Http, RequestBuilder, Response};
use serde_json::Value;

pub struct Client {
    pub base: String,
    key: Option<String>,
    http: Http,
}

/// One SSE frame.
pub enum Sse {
    /// A `data:` payload.
    Data(String),
    /// A `:` comment line (the server sends progress notes this way on the OpenAI endpoint).
    Comment(String),
}

impl Client {
    pub fn new(base: &str, key: Option<String>) -> Result<Self> {
        let http = Http::builder()
            .user_agent(concat!("rai/", env!("CARGO_PKG_VERSION")))
            .connect_timeout(Duration::from_secs(10))
            .timeout(None)
            .build()?;
        Ok(Self {
            base: base.trim_end_matches('/').to_string(),
            key: key.filter(|k| !k.is_empty()),
            http,
        })
    }

    fn req(&self, method: Method, path: &str) -> RequestBuilder {
        let r = self.http.request(method, format!("{}{path}", self.base));
        match &self.key {
            Some(k) => r.bearer_auth(k),
            None => r,
        }
    }

    fn send(&self, rb: RequestBuilder) -> Result<Response> {
        let resp = rb.send().map_err(|e| {
            if e.is_connect() || e.is_timeout() {
                anyhow!(
                    "cannot reach the rustAI server at {} — is `rustai serve` running there? ({e})",
                    self.base
                )
            } else {
                anyhow!(e)
            }
        })?;
        let status = resp.status();
        if status.is_success() {
            return Ok(resp);
        }
        let body: Value = resp.json().unwrap_or(Value::Null);
        let msg = body["error"]["message"]
            .as_str()
            .map(str::to_string)
            .unwrap_or_else(|| status.to_string());
        if status.as_u16() == 401 {
            bail!(
                "{msg}. This server requires an API key: run `rustai api-key` on the server, then \
                 `rai server add <name> {} --key <key>` (or pass --api-key / set RAI_API_KEY).",
                self.base
            );
        }
        bail!("{msg}")
    }

    pub fn get(&self, path: &str) -> Result<Value> {
        Ok(self.send(self.req(Method::GET, path))?.json()?)
    }

    pub fn post(&self, path: &str, body: &Value) -> Result<Value> {
        Ok(self.send(self.req(Method::POST, path).json(body))?.json()?)
    }

    pub fn put(&self, path: &str, body: &Value) -> Result<Value> {
        Ok(self.send(self.req(Method::PUT, path).json(body))?.json()?)
    }

    pub fn patch(&self, path: &str, body: &Value) -> Result<Value> {
        Ok(self
            .send(self.req(Method::PATCH, path).json(body))?
            .json()?)
    }

    pub fn delete(&self, path: &str) -> Result<Value> {
        Ok(self.send(self.req(Method::DELETE, path))?.json()?)
    }

    /// POST and read the response as an SSE stream, calling `on` for each frame until it returns
    /// `false`, the stream ends, or `cancel` is set. Dropping the connection cancels server-side work.
    pub fn stream(
        &self,
        path: &str,
        body: &Value,
        cancel: &AtomicBool,
        mut on: impl FnMut(Sse) -> Result<bool>,
    ) -> Result<()> {
        let resp = self.send(
            self.req(Method::POST, path)
                .header("Accept", "text/event-stream")
                .json(body),
        )?;
        let mut reader = BufReader::new(resp);
        let mut data: Vec<String> = Vec::new();
        let mut line = String::new();
        loop {
            if cancel.load(Ordering::Relaxed) {
                return Ok(());
            }
            line.clear();
            let n = reader
                .read_line(&mut line)
                .context("reading event stream")?;
            if n == 0 {
                if !data.is_empty() {
                    on(Sse::Data(data.join("\n")))?;
                }
                return Ok(());
            }
            let l = line.trim_end_matches(['\r', '\n']);
            if l.is_empty() {
                if !data.is_empty() && !on(Sse::Data(std::mem::take(&mut data).join("\n")))? {
                    return Ok(());
                }
            } else if let Some(c) = l.strip_prefix(':') {
                if !c.trim().is_empty() && !on(Sse::Comment(c.trim().to_string()))? {
                    return Ok(());
                }
            } else if let Some(d) = l.strip_prefix("data:") {
                data.push(d.strip_prefix(' ').unwrap_or(d).to_string());
            }
        }
    }
}
