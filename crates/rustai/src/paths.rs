//! On-disk layout. Everything lives under `%LOCALAPPDATA%\rustAI` unless `RUSTAI_HOME` is set;
//! models can live elsewhere (e.g. a bigger drive) with `RUSTAI_MODELS`.

use std::path::PathBuf;

use anyhow::{Context, Result};

#[derive(Debug, Clone)]
pub struct Paths {
    pub home: PathBuf,
    /// Installed models: `RUSTAI_MODELS`, or `<home>\models`.
    models: PathBuf,
}

impl Paths {
    pub fn resolve() -> Result<Self> {
        let home = match std::env::var_os("RUSTAI_HOME") {
            Some(h) => PathBuf::from(h),
            None => directories::BaseDirs::new()
                .context("cannot determine the local app data directory")?
                .data_local_dir()
                .join("rustAI"),
        };
        std::fs::create_dir_all(&home).with_context(|| format!("creating {}", home.display()))?;
        let models = match std::env::var_os("RUSTAI_MODELS").filter(|v| !v.is_empty()) {
            Some(m) => PathBuf::from(m),
            None => home.join("models"),
        };
        Ok(Self { home, models })
    }

    /// Extracted OpenVINO GenAI archive (contains `runtime/`).
    pub fn runtime_root(&self) -> PathBuf {
        self.home.join("runtime")
    }
    /// The `runtime` folder handed to the loader.
    pub fn runtime_dir(&self) -> PathBuf {
        self.runtime_root().join("runtime")
    }
    pub fn venv(&self) -> PathBuf {
        self.home.join("venv")
    }
    pub fn venv_python(&self) -> PathBuf {
        self.venv().join("Scripts").join("python.exe")
    }
    pub fn venv_optimum_cli(&self) -> PathBuf {
        self.venv().join("Scripts").join("optimum-cli.exe")
    }
    pub fn models(&self) -> PathBuf {
        self.models.clone()
    }
    /// Raw HF downloads awaiting conversion.
    pub fn sources(&self) -> PathBuf {
        self.home.join("sources")
    }
    pub fn npu_cache(&self) -> PathBuf {
        self.home.join("npu-cache")
    }
    pub fn registry(&self) -> PathBuf {
        self.home.join("models.json")
    }
    pub fn config(&self) -> PathBuf {
        self.home.join("config.toml")
    }
    pub fn db(&self) -> PathBuf {
        self.home.join("rustai.db")
    }
}
