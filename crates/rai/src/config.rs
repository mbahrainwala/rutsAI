//! Client configuration: named server profiles.
//!
//! Stored at `%APPDATA%\rustAI\rai.toml` (Windows) / `~/.config/rustai/rai.toml` (Linux) /
//! `~/Library/Application Support/rustAI/rai.toml` (macOS), or `RAI_CONFIG`.

use std::collections::BTreeMap;
use std::path::PathBuf;

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};

pub const DEFAULT_URL: &str = "http://127.0.0.1:11500";

#[derive(Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ClientConfig {
    /// Name of the profile used when none is given.
    pub current: Option<String>,
    pub servers: BTreeMap<String, Server>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Server {
    pub url: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub api_key: Option<String>,
    /// Model to use on this server instead of the server's default.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// Persona for new conversations instead of the server's default.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub persona: Option<String>,
}

pub fn path() -> Result<PathBuf> {
    if let Some(p) = std::env::var_os("RAI_CONFIG") {
        return Ok(PathBuf::from(p));
    }
    let base = directories::BaseDirs::new().context("cannot determine the config directory")?;
    let dir = if cfg!(windows) || cfg!(target_os = "macos") {
        "rustAI"
    } else {
        "rustai"
    };
    Ok(base.config_dir().join(dir).join("rai.toml"))
}

impl ClientConfig {
    pub fn load() -> Result<Self> {
        let p = path()?;
        if !p.exists() {
            return Ok(Self::default());
        }
        let text = std::fs::read_to_string(&p)?;
        toml::from_str(&text).with_context(|| format!("parsing {}", p.display()))
    }

    pub fn save(&self) -> Result<()> {
        let p = path()?;
        if let Some(dir) = p.parent() {
            std::fs::create_dir_all(dir)?;
        }
        std::fs::write(&p, toml::to_string_pretty(self)?)?;
        Ok(())
    }

    /// Pick the server: explicit `--server` (profile name or URL), else `current`, else localhost.
    /// Returns (label, server).
    pub fn resolve(&self, requested: Option<&str>) -> Result<(String, Server)> {
        if let Some(r) = requested.filter(|r| !r.is_empty()) {
            if let Some(s) = self.servers.get(r) {
                return Ok((r.to_string(), s.clone()));
            }
            if r.contains("://") || r.contains(':') || r.contains('.') {
                return Ok((
                    r.to_string(),
                    Server {
                        url: normalize_url(r)?,
                        ..Default::default()
                    },
                ));
            }
            bail!("no server profile named '{r}' (see `rai server list`)");
        }
        if let Some(name) = &self.current
            && let Some(s) = self.servers.get(name)
        {
            return Ok((name.clone(), s.clone()));
        }
        Ok((
            "local".into(),
            Server {
                url: DEFAULT_URL.into(),
                ..Default::default()
            },
        ))
    }
}

/// Accept `host`, `host:port` or a full URL; default scheme http and port 11500.
pub fn normalize_url(input: &str) -> Result<String> {
    let s = input.trim().trim_end_matches('/');
    if s.is_empty() {
        bail!("empty server URL");
    }
    let with_scheme = if s.contains("://") {
        s.to_string()
    } else {
        format!("http://{s}")
    };
    let (scheme, rest) = with_scheme.split_once("://").unwrap();
    if scheme != "http" && scheme != "https" {
        bail!("unsupported URL scheme '{scheme}' (use http or https)");
    }
    let host_part = rest.split('/').next().unwrap_or("");
    let has_port = host_part
        .rsplit_once(':')
        .is_some_and(|(_, p)| p.chars().all(|c| c.is_ascii_digit()) && !p.is_empty());
    // A trailing /v1 (OpenAI-style base URL) is accepted and stripped.
    let rest = rest.trim_end_matches("/v1");
    Ok(if has_port || scheme == "https" {
        format!("{scheme}://{rest}")
    } else {
        let (host, path) = rest
            .split_once('/')
            .map(|(h, p)| (h, format!("/{p}")))
            .unwrap_or((rest, String::new()));
        format!("{scheme}://{host}:11500{path}")
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn urls() {
        assert_eq!(normalize_url("myhost").unwrap(), "http://myhost:11500");
        assert_eq!(
            normalize_url("10.0.0.5:8080").unwrap(),
            "http://10.0.0.5:8080"
        );
        assert_eq!(
            normalize_url("http://box:11500/").unwrap(),
            "http://box:11500"
        );
        assert_eq!(
            normalize_url("http://box:11500/v1").unwrap(),
            "http://box:11500"
        );
        assert_eq!(
            normalize_url("https://ai.example.com").unwrap(),
            "https://ai.example.com"
        );
        assert!(normalize_url("ftp://x").is_err());
    }

    #[test]
    fn resolve_order() {
        let mut c = ClientConfig::default();
        assert_eq!(c.resolve(None).unwrap().1.url, DEFAULT_URL);
        c.servers.insert(
            "home".into(),
            Server {
                url: "http://home:11500".into(),
                ..Default::default()
            },
        );
        c.current = Some("home".into());
        assert_eq!(c.resolve(None).unwrap().0, "home");
        assert_eq!(
            c.resolve(Some("other:9000")).unwrap().1.url,
            "http://other:9000"
        );
        assert!(c.resolve(Some("nosuch")).is_err());
    }
}
