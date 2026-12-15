//! What tools may touch. A model can be steered by text it reads (a web page, a document), so
//! tool access is limited no matter what the model asks for:
//!
//! * file reads only inside `read_dirs` (and files uploaded with the request), never secrets
//!   such as SSH keys, `.env` files or rustAI's own config;
//! * file writes only inside `write_dir`;
//! * no network tools when `network = false`; no localhost/private addresses by default
//!   (enforced in [`super::net`]);
//! * requests from other machines don't get this machine's files unless `remote_file_access`.

use std::path::{Component, Path, PathBuf};

use anyhow::{Result, anyhow, bail};

use super::{Access, Tool};
use crate::config::ToolsConfig;

#[derive(Debug, Clone)]
pub struct Policy {
    pub enabled: bool,
    pub network: bool,
    pub allow_private_network: bool,
    pub read_dirs: Vec<PathBuf>,
    pub write_dir: PathBuf,
    /// Never readable (rustAI's data dir: config with API key, database).
    pub deny_dirs: Vec<PathBuf>,
    pub max_tools: usize,
    pub max_rounds: usize,
    pub max_result_chars: usize,
    /// `run_command` may be used at all.
    pub run_commands: bool,
    /// Programs `run_command` may start (names without extension).
    pub commands: Vec<String>,
    pub command_timeout_secs: u64,
}

/// Per-request permissions.
#[derive(Debug, Clone, Default)]
pub struct Scope {
    /// May use this machine's files (within the policy's folders).
    pub files: bool,
    /// Extra readable files/folders for this request (uploaded attachments).
    pub extra_read: Vec<PathBuf>,
}

impl Scope {
    pub fn local() -> Self {
        Self {
            files: true,
            extra_read: Vec::new(),
        }
    }
}

impl Policy {
    pub fn from_config(c: &ToolsConfig, data_dir: &Path) -> Self {
        let dirs = directories::UserDirs::new();
        let home = dirs
            .as_ref()
            .map(|d| d.home_dir().to_path_buf())
            .unwrap_or_default();
        let mut read_dirs: Vec<PathBuf> = match &c.read_dirs {
            Some(list) => list.iter().map(|d| expand(d, &home)).collect(),
            None => dirs
                .as_ref()
                .map(|d| {
                    [d.document_dir(), d.download_dir(), d.desktop_dir()]
                        .into_iter()
                        .flatten()
                        .map(Path::to_path_buf)
                        .collect()
                })
                .unwrap_or_default(),
        };
        let cwd = std::env::current_dir()
            .ok()
            .and_then(|d| project_dir(&d, &home));
        if c.read_cwd
            && let Some(cwd) = &cwd
            && !read_dirs.iter().any(|d| d == cwd)
        {
            read_dirs.push(cwd.clone());
        }
        // Files are written in the folder rustAI runs in (subfolders created as needed). When
        // that folder is too broad to expose (a service in System32, a drive root, the home
        // folder), Documents\rustAI is used instead.
        let write_dir = match (&c.write_dir, cwd) {
            (Some(d), _) => expand(d, &home),
            (None, Some(cwd)) => cwd,
            (None, None) => dirs
                .as_ref()
                .and_then(|d| d.document_dir().map(Path::to_path_buf))
                .unwrap_or(home.clone())
                .join("rustAI"),
        };
        // The model may read back what it wrote.
        if !read_dirs.iter().any(|d| write_dir.starts_with(d)) {
            read_dirs.push(write_dir.clone());
        }
        Self {
            enabled: c.enabled,
            network: c.network,
            allow_private_network: c.allow_private_network,
            read_dirs,
            write_dir,
            deny_dirs: vec![data_dir.to_path_buf()],
            max_tools: c.max_tools.clamp(1, 32),
            max_rounds: c.max_rounds.clamp(1, 500),
            max_result_chars: c.max_result_chars.max(500),
            run_commands: c.run_commands,
            commands: c.commands.clone().unwrap_or_else(|| {
                super::domains::exec::DEFAULT_COMMANDS
                    .iter()
                    .map(|s| s.to_string())
                    .collect()
            }),
            command_timeout_secs: c.command_timeout_secs.clamp(1, 1800),
        }
    }

    /// Whether `tool` may run at all in `scope`.
    pub fn check(&self, tool: &Tool, scope: &Scope) -> Result<()> {
        match tool.access {
            Access::Pure => Ok(()),
            Access::Network if !self.network => {
                bail!("internet tools are turned off (tools.network = false in config.toml)")
            }
            Access::Network => Ok(()),
            Access::ReadFiles if !scope.files && scope.extra_read.is_empty() => {
                bail!(
                    "this request may not read files on the server (tools.remote_file_access = false); attach the file instead"
                )
            }
            Access::ReadFiles => Ok(()),
            Access::WriteFiles if !scope.files => {
                bail!(
                    "this request may not write files on the server (tools.remote_file_access = false)"
                )
            }
            Access::WriteFiles => Ok(()),
            Access::Execute if !self.run_commands => {
                bail!("running programs is turned off (tools.run_commands = false in config.toml)")
            }
            Access::Execute if !scope.files => {
                bail!(
                    "requests from other machines may not run programs here (tools.remote_file_access = false)"
                )
            }
            Access::Execute => Ok(()),
        }
    }

    /// Resolve a path the model wants to read, or explain why it can't.
    pub fn readable(&self, scope: &Scope, path: &str) -> Result<PathBuf> {
        let home = directories::UserDirs::new()
            .map(|d| d.home_dir().to_path_buf())
            .unwrap_or_default();
        let raw = expand(path.trim().trim_matches('"'), &home);
        let p = dunce_canonical(&raw).map_err(|_| anyhow!("file not found: {}", raw.display()))?;
        deny_secrets(&p)?;
        if self
            .deny_dirs
            .iter()
            .filter_map(|d| dunce_canonical(d).ok())
            .any(|d| p.starts_with(&d))
        {
            bail!("{} is rustAI's private data folder", p.display());
        }
        let allowed = scope
            .extra_read
            .iter()
            .filter_map(|d| dunce_canonical(d).ok())
            .any(|d| p.starts_with(&d))
            || (scope.files
                && self
                    .read_dirs
                    .iter()
                    .filter_map(|d| dunce_canonical(d).ok())
                    .any(|d| p.starts_with(&d)));
        if !allowed {
            bail!(
                "{} is outside the folders tools may read ({}). Add its folder to tools.read_dirs in config.toml",
                p.display(),
                self.read_dirs
                    .iter()
                    .map(|d| d.display().to_string())
                    .collect::<Vec<_>>()
                    .join(", ")
            );
        }
        Ok(p)
    }

    /// Resolve a path the model wants to write. Relative paths go into `write_dir`; absolute
    /// ones must be inside it. Creates the parent folders.
    pub fn writable(&self, path: &str) -> Result<PathBuf> {
        let rel = Path::new(path.trim().trim_matches('"'));
        if rel.components().any(|c| matches!(c, Component::ParentDir)) {
            bail!("'..' is not allowed in output paths");
        }
        std::fs::create_dir_all(&self.write_dir)?;
        let root = dunce_canonical(&self.write_dir)?;
        let full = if rel.is_absolute() {
            rel.to_path_buf()
        } else {
            root.join(rel)
        };
        let parent = full
            .parent()
            .ok_or_else(|| anyhow!("invalid output path"))?;
        std::fs::create_dir_all(parent).ok();
        let parent = dunce_canonical(parent)
            .map_err(|_| anyhow!("invalid output folder {}", parent.display()))?;
        if !parent.starts_with(&root) {
            bail!(
                "tools may only write inside {} (tools.write_dir); got {}",
                root.display(),
                full.display()
            );
        }
        let out = parent.join(
            full.file_name()
                .ok_or_else(|| anyhow!("output path needs a file name"))?,
        );
        deny_secrets(&out)?;
        if self
            .deny_dirs
            .iter()
            .filter_map(|d| dunce_canonical(d).ok())
            .any(|d| out.starts_with(&d))
        {
            bail!("{} is rustAI's private data folder", out.display());
        }
        Ok(out)
    }

    pub fn describe(&self) -> String {
        format!(
            "network {}, reads {}, writes {}",
            if self.network { "on" } else { "off" },
            self.read_dirs
                .iter()
                .map(|d| d.display().to_string())
                .collect::<Vec<_>>()
                .join("; "),
            self.write_dir.display()
        )
    }
}

/// The folder rustAI runs in, as a readable project folder, unless it is too broad to expose:
/// a drive root, the home folder itself, or anything inside the Windows folder.
fn project_dir(cwd: &Path, home: &Path) -> Option<PathBuf> {
    let cwd = dunce_canonical(cwd).ok()?;
    cwd.parent()?;
    if let Ok(h) = dunce_canonical(home)
        && cwd == h
    {
        return None;
    }
    let windir = std::env::var_os("SystemRoot")
        .or_else(|| std::env::var_os("windir"))
        .map(PathBuf::from)
        .and_then(|w| dunce_canonical(&w).ok());
    if windir.is_some_and(|w| cwd.starts_with(&w)) {
        return None;
    }
    Some(cwd)
}

fn expand(p: &str, home: &Path) -> PathBuf {
    let path = if p == "~" {
        home.to_path_buf()
    } else if let Some(rest) = p.strip_prefix("~/").or_else(|| p.strip_prefix("~\\")) {
        home.join(rest)
    } else {
        PathBuf::from(p)
    };
    let real_home = directories::UserDirs::new();
    match &real_home {
        Some(u) if u.home_dir() == home => known_folder(path, home, |name| {
            match name.to_ascii_lowercase().as_str() {
                "documents" | "my documents" => u.document_dir(),
                "desktop" => u.desktop_dir(),
                "downloads" => u.download_dir(),
                "pictures" => u.picture_dir(),
                "music" => u.audio_dir(),
                "videos" => u.video_dir(),
                _ => None,
            }
            .map(Path::to_path_buf)
        }),
        _ => path,
    }
}

/// `~/Documents` where Windows keeps Documents elsewhere (OneDrive folder backup moves it to
/// `~/OneDrive/Documents`): the path in the folder that exists. Paths that exist stay as given.
fn known_folder(path: PathBuf, home: &Path, lookup: impl Fn(&str) -> Option<PathBuf>) -> PathBuf {
    let Ok(rest) = path.strip_prefix(home) else {
        return path;
    };
    let mut parts = rest.components();
    let Some(first) = parts.next().and_then(|c| c.as_os_str().to_str()) else {
        return path;
    };
    if home.join(first).exists() {
        return path;
    }
    match lookup(first) {
        Some(real) if real.exists() => real.join(parts.as_path()),
        _ => path,
    }
}

/// Canonicalize without Windows' `\\?\` prefix, so `starts_with` comparisons line up.
pub(crate) fn dunce_canonical(p: &Path) -> std::io::Result<PathBuf> {
    let c = std::fs::canonicalize(p)?;
    let s = c.to_string_lossy();
    Ok(match s.strip_prefix(r"\\?\") {
        Some(rest) if !rest.starts_with("UNC\\") => PathBuf::from(rest),
        _ => c,
    })
}

const SECRET_DIRS: &[&str] = &[
    ".ssh",
    ".gnupg",
    ".aws",
    ".azure",
    ".kube",
    ".docker",
    ".password-store",
    ".config\\gcloud",
];
const SECRET_FILES: &[&str] = &[
    ".netrc",
    "_netrc",
    ".git-credentials",
    ".npmrc",
    ".pypirc",
    "id_rsa",
    "id_ed25519",
    "id_ecdsa",
    "credentials",
    "credentials.json",
];
const SECRET_EXT: &[&str] = &["pem", "key", "pfx", "p12", "kdbx", "keystore", "jks"];

fn deny_secrets(p: &Path) -> Result<()> {
    for c in p.components() {
        let s = c.as_os_str().to_string_lossy().to_lowercase();
        if SECRET_DIRS.iter().any(|d| s == *d) {
            bail!(
                "{} looks like a credentials folder; tools may not access it",
                p.display()
            );
        }
    }
    let name = p
        .file_name()
        .map(|n| n.to_string_lossy().to_lowercase())
        .unwrap_or_default();
    let ext = p
        .extension()
        .map(|e| e.to_string_lossy().to_lowercase())
        .unwrap_or_default();
    if SECRET_FILES.contains(&name.as_str())
        || name.starts_with(".env")
        || SECRET_EXT.contains(&ext.as_str())
    {
        bail!(
            "{} looks like a secret (keys, credentials); tools may not access it",
            p.display()
        );
    }
    Ok(())
}

#[cfg(test)]
mod known_folder_tests {
    use super::known_folder;
    use std::path::PathBuf;

    #[test]
    fn redirected_documents_resolve() {
        let tmp = std::env::temp_dir().join(format!("rai-kf-{}", std::process::id()));
        let home = tmp.join("home");
        let docs = tmp.join("home").join("OneDrive").join("Documents");
        std::fs::create_dir_all(docs.join("Taxes")).unwrap();
        let lookup = |n: &str| (n == "Documents").then(|| docs.clone());
        assert_eq!(
            known_folder(home.join("Documents").join("Taxes"), &home, lookup),
            docs.join("Taxes")
        );
        // A folder that exists under home, and paths elsewhere, are left alone.
        std::fs::create_dir_all(home.join("Desktop")).unwrap();
        let p = home.join("Desktop").join("x");
        assert_eq!(known_folder(p.clone(), &home, |_| Some(docs.clone())), p);
        let other = PathBuf::from(r"D:\data\Documents");
        assert_eq!(known_folder(other.clone(), &home, lookup), other);
        let _ = std::fs::remove_dir_all(&tmp);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn policy(dir: &Path) -> Policy {
        Policy {
            enabled: true,
            network: true,
            allow_private_network: false,
            read_dirs: vec![dir.join("docs")],
            write_dir: dir.join("out"),
            deny_dirs: vec![dir.join("data")],
            max_tools: 6,
            max_rounds: 8,
            max_result_chars: 6000,
            run_commands: true,
            commands: vec!["git".into()],
            command_timeout_secs: 60,
        }
    }

    #[test]
    fn paths() {
        let dir = std::env::temp_dir().join(format!("rustai-policy-{}", std::process::id()));
        for d in ["docs", "data", "other", "docs/.ssh"] {
            std::fs::create_dir_all(dir.join(d)).unwrap();
        }
        for f in [
            "docs/a.txt",
            "data/config.toml",
            "other/b.txt",
            "docs/.env",
            "docs/.ssh/x",
        ] {
            std::fs::write(dir.join(f), "x").unwrap();
        }
        let p = policy(&dir);
        let local = Scope::local();
        assert!(
            p.readable(&local, &dir.join("docs/a.txt").to_string_lossy())
                .is_ok()
        );
        assert!(
            p.readable(&local, &dir.join("other/b.txt").to_string_lossy())
                .is_err()
        );
        assert!(
            p.readable(&local, &dir.join("docs/.env").to_string_lossy())
                .is_err()
        );
        assert!(
            p.readable(&local, &dir.join("docs/.ssh/x").to_string_lossy())
                .is_err()
        );
        assert!(
            p.readable(&local, &dir.join("docs/../other/b.txt").to_string_lossy())
                .is_err()
        );
        // Remote scope: only attachments.
        let remote = Scope {
            files: false,
            extra_read: vec![dir.join("other")],
        };
        assert!(
            p.readable(&remote, &dir.join("docs/a.txt").to_string_lossy())
                .is_err()
        );
        assert!(
            p.readable(&remote, &dir.join("other/b.txt").to_string_lossy())
                .is_ok()
        );
        // Writes.
        assert!(
            p.writable("report.docx")
                .unwrap()
                .starts_with(dunce_canonical(&dir.join("out")).unwrap())
        );
        assert!(p.writable("sub/x.xlsx").is_ok());
        // Sub-folders are created on demand.
        let deep = p.writable("a/b/c/notes.md").unwrap();
        assert!(deep.parent().unwrap().is_dir());
        // rustAI's data folder stays off-limits even inside the write folder.
        let inside = Policy {
            deny_dirs: vec![dir.join("out/data")],
            ..policy(&dir)
        };
        assert!(inside.writable("data/config.toml").is_err());
        assert!(p.writable("../x.txt").is_err());
        assert!(
            p.writable(&dir.join("other/x.txt").to_string_lossy())
                .is_err()
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn project_folder() {
        let dir = std::env::temp_dir().join(format!("rustai-proj-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("src/deep")).unwrap();
        std::fs::write(dir.join("src/deep/main.rs"), "fn main() {}").unwrap();
        let home = dir.join("home");
        std::fs::create_dir_all(&home).unwrap();

        // A normal project folder is readable, subfolders included.
        let proj = project_dir(&dir, &home).unwrap();
        let p = Policy {
            read_dirs: vec![proj],
            ..policy(&dir)
        };
        let local = Scope::local();
        assert!(
            p.readable(&local, &dir.join("src/deep/main.rs").to_string_lossy())
                .is_ok()
        );

        // Too broad: a drive root, the home folder itself, the Windows folder.
        let root = dir.ancestors().last().unwrap();
        assert!(project_dir(root, &home).is_none());
        assert!(project_dir(&home, &home).is_none());
        if let Some(w) = std::env::var_os("SystemRoot") {
            assert!(project_dir(&PathBuf::from(w).join("System32"), &home).is_none());
        }
        std::fs::remove_dir_all(&dir).ok();
    }
}
