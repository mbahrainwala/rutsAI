//! The coding tools. They run on the machine running the CLI, confined to the workspace folder.
//! Edits and shell commands ask for permission first unless the session allows them.

use std::io::Read;
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::{Approval, Call, Options, Ui, interrupted};

/// Folders never searched or listed recursively.
const SKIP_DIRS: &[&str] = &[
    ".git",
    "target",
    "node_modules",
    ".venv",
    "venv",
    "__pycache__",
    ".idea",
    ".vs",
    ".gradle",
    "dist",
    ".next",
];
const MAX_LIST: usize = 200;
const MAX_FILE_BYTES: u64 = 4_000_000;

pub struct ToolResult {
    pub ok: bool,
    /// What the model sees.
    pub output: String,
    /// One line for the user.
    pub summary: String,
}

fn ok(output: impl Into<String>, summary: impl Into<String>) -> ToolResult {
    ToolResult {
        ok: true,
        output: output.into(),
        summary: summary.into(),
    }
}

fn fail(msg: impl Into<String>) -> ToolResult {
    let msg = msg.into();
    ToolResult {
        ok: false,
        summary: msg.lines().next().unwrap_or("").chars().take(120).collect(),
        output: format!("Error: {msg}"),
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Todo {
    pub content: String,
    /// "pending", "in_progress" or "completed".
    pub status: String,
}

fn func(name: &str, description: &str, props: Value, required: &[&str]) -> Value {
    json!({
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": props, "required": required},
        }
    })
}

/// OpenAI-style definitions of all coding tools.
pub fn definitions() -> Value {
    json!([
        func(
            "read_file",
            "Read a text file in the workspace. Returns numbered lines. Use offset/limit for long files.",
            json!({
                "path": {"type": "string", "description": "File path, relative to the workspace"},
                "offset": {"type": "integer", "description": "First line to read (1-based, default 1)"},
                "limit": {"type": "integer", "description": "Number of lines (default 400)"}
            }),
            &["path"],
        ),
        func(
            "list_dir",
            "List the files and folders in a workspace directory.",
            json!({"path": {"type": "string", "description": "Directory, relative to the workspace (default: the workspace root)"}}),
            &[],
        ),
        func(
            "glob",
            "Find files by name pattern, e.g. '**/*.rs', 'src/**/test_*.py', '*.toml'. Newest first.",
            json!({"pattern": {"type": "string", "description": "Glob pattern relative to the workspace"}}),
            &["pattern"],
        ),
        func(
            "grep",
            "Search file contents with a regular expression. Returns path:line: text for each match.",
            json!({
                "pattern": {"type": "string", "description": "Regular expression"},
                "path": {"type": "string", "description": "Folder or file to search (default: workspace)"},
                "include": {"type": "string", "description": "Only files matching this glob, e.g. '*.rs'"},
                "ignore_case": {"type": "boolean", "description": "Case-insensitive search"}
            }),
            &["pattern"],
        ),
        func(
            "edit_file",
            "Replace an exact piece of text in a file. old_string must match the file exactly (including indentation) \
             and be unique unless replace_all is true. Read the file first.",
            json!({
                "path": {"type": "string", "description": "File path, relative to the workspace"},
                "old_string": {"type": "string", "description": "Exact text to replace"},
                "new_string": {"type": "string", "description": "Replacement text"},
                "replace_all": {"type": "boolean", "description": "Replace every occurrence"}
            }),
            &["path", "old_string", "new_string"],
        ),
        func(
            "write_file",
            "Create a file, or overwrite one entirely, with the given content. Prefer edit_file for changes to existing files.",
            json!({
                "path": {"type": "string", "description": "File path, relative to the workspace"},
                "content": {"type": "string", "description": "Full file content"}
            }),
            &["path", "content"],
        ),
        func(
            "run_shell",
            "Run a shell command in the workspace (PowerShell on Windows, sh elsewhere): build, test, git, etc. \
             Returns exit code and output. Do not start interactive programs or servers that never exit.",
            json!({
                "command": {"type": "string", "description": "The command line"},
                "timeout_secs": {"type": "integer", "description": "Kill after this many seconds (default 120)"}
            }),
            &["command"],
        ),
        func(
            "todo_write",
            "Replace the task list for multi-step work. One task per line, prefixed [ ] pending, [>] in progress, [x] done. \
             Keep exactly one task in progress; update it as you work.",
            json!({"todos": {"type": "string", "description": "e.g. \"[x] read main.rs\\n[>] add --verbose flag\\n[ ] run tests\""}}),
            &["todos"],
        ),
    ])
}

fn arg_str<'a>(c: &'a Call, k: &str) -> Option<&'a str> {
    c.arguments.get(k).and_then(Value::as_str)
}

fn arg_u64(c: &Call, k: &str) -> Option<u64> {
    let v = c.arguments.get(k)?;
    v.as_u64().or_else(|| v.as_str()?.trim().parse().ok())
}

fn arg_bool(c: &Call, k: &str) -> bool {
    match c.arguments.get(k) {
        Some(Value::Bool(b)) => *b,
        Some(Value::String(s)) => s.eq_ignore_ascii_case("true"),
        _ => false,
    }
}

fn required<'a>(c: &'a Call, k: &str) -> Result<&'a str, ToolResult> {
    arg_str(c, k).ok_or_else(|| fail(format!("missing required argument '{k}'")))
}

/// Run one tool call.
pub fn run(call: &Call, opts: &Options, todos: &mut Vec<Todo>, ui: &mut dyn Ui) -> ToolResult {
    let r = match call.name.trim().to_lowercase().as_str() {
        "read_file" | "read" | "cat" => read_file(call, opts),
        "list_dir" | "ls" | "list_directory" => list_dir(call, opts),
        "glob" | "find_files" => glob(call, opts),
        "grep" | "search" => grep(call, opts),
        "edit_file" | "edit" | "str_replace" => edit_file(call, opts, ui),
        "write_file" | "write" | "create_file" => write_file(call, opts, ui),
        "run_shell" | "bash" | "shell" | "run_command" => run_shell(call, opts, ui),
        "todo_write" | "todos" => todo_write(call, todos, ui),
        other => Err(fail(format!(
            "unknown tool '{other}'. Available: read_file, list_dir, glob, grep, edit_file, write_file, run_shell, todo_write"
        ))),
    };
    r.unwrap_or_else(|e| e)
}

// ---------------------------------------------------------------------------------------------
// Paths

/// Lexically normalize (resolve `.` and `..`) without touching the file system.
fn normalize(p: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for c in p.components() {
        match c {
            Component::ParentDir => {
                out.pop();
            }
            Component::CurDir => {}
            other => out.push(other.as_os_str()),
        }
    }
    out
}

/// Resolve a model-supplied path inside the workspace, refusing anything outside it.
pub fn resolve(workspace: &Path, path: &str) -> Result<PathBuf, ToolResult> {
    let path = path.trim().trim_matches('"');
    let p = Path::new(path);
    let full = if p.is_absolute() {
        normalize(p)
    } else {
        normalize(&workspace.join(p))
    };
    let ws = normalize(workspace);
    let lower = |p: &Path| p.to_string_lossy().to_lowercase().replace('\\', "/");
    let inside = if cfg!(windows) {
        let (f, w) = (lower(&full), lower(&ws));
        f == w || f.starts_with(&format!("{}/", w.trim_end_matches('/')))
    } else {
        full.starts_with(&ws)
    };
    if !inside {
        return Err(fail(format!(
            "{path} is outside the workspace ({}); only files inside it can be used",
            ws.display()
        )));
    }
    Ok(full)
}

fn rel(workspace: &Path, p: &Path) -> String {
    p.strip_prefix(normalize(workspace))
        .unwrap_or(p)
        .to_string_lossy()
        .replace('\\', "/")
}

/// Turn a glob into an anchored regex over '/'-separated relative paths.
pub fn glob_regex(pattern: &str) -> Option<regex::Regex> {
    let mut pat = pattern.trim().replace('\\', "/");
    if let Some(s) = pat.strip_prefix("./") {
        pat = s.to_string();
    }
    if !pat.contains('/') {
        pat = format!("**/{pat}");
    }
    let mut re = String::from("(?i)^");
    let chars: Vec<char> = pat.chars().collect();
    let mut i = 0;
    let mut braces = 0usize;
    while i < chars.len() {
        match chars[i] {
            '*' if chars.get(i + 1) == Some(&'*') => {
                if chars.get(i + 2) == Some(&'/') {
                    re.push_str("(?:.*/)?");
                    i += 3;
                } else {
                    re.push_str(".*");
                    i += 2;
                }
                continue;
            }
            '*' => re.push_str("[^/]*"),
            '?' => re.push_str("[^/]"),
            '{' => {
                braces += 1;
                re.push_str("(?:");
            }
            '}' if braces > 0 => {
                braces -= 1;
                re.push(')');
            }
            ',' if braces > 0 => re.push('|'),
            c => re.push_str(&regex::escape(&c.to_string())),
        }
        i += 1;
    }
    re.push('$');
    regex::Regex::new(&re).ok()
}

/// All files under `dir` (skipping build/VCS folders), depth-first.
fn walk(dir: &Path, out: &mut Vec<PathBuf>, limit: usize) {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    let mut entries: Vec<_> = rd.flatten().collect();
    entries.sort_by_key(|e| e.file_name());
    for e in entries {
        if out.len() >= limit || interrupted() {
            return;
        }
        let p = e.path();
        let name = e.file_name().to_string_lossy().to_string();
        match e.file_type() {
            Ok(t) if t.is_dir() => {
                if !SKIP_DIRS.contains(&name.as_str()) {
                    walk(&p, out, limit);
                }
            }
            Ok(t) if t.is_file() => out.push(p),
            _ => {}
        }
    }
}

fn read_text(p: &Path) -> Result<String, ToolResult> {
    let meta = std::fs::metadata(p).map_err(|e| fail(format!("{}: {e}", p.display())))?;
    if meta.len() > MAX_FILE_BYTES {
        return Err(fail(format!(
            "{} is {} bytes; too large to read whole (use grep)",
            p.display(),
            meta.len()
        )));
    }
    let bytes = std::fs::read(p).map_err(|e| fail(format!("{}: {e}", p.display())))?;
    if bytes.iter().take(8000).any(|&b| b == 0) {
        return Err(fail(format!("{} looks like a binary file", p.display())));
    }
    Ok(String::from_utf8_lossy(&bytes).into_owned())
}

// ---------------------------------------------------------------------------------------------
// Read-only tools

fn read_file(c: &Call, o: &Options) -> Result<ToolResult, ToolResult> {
    let path = resolve(&o.workspace, required(c, "path")?)?;
    if path.is_dir() {
        return list_path(&o.workspace, &path);
    }
    let text = read_text(&path)?;
    let offset = arg_u64(c, "offset").unwrap_or(1).max(1) as usize;
    let limit = arg_u64(c, "limit").unwrap_or(400).clamp(1, 2000) as usize;
    let lines: Vec<&str> = text.lines().collect();
    let total = lines.len();
    let mut out = String::new();
    for (i, line) in lines.iter().enumerate().skip(offset - 1).take(limit) {
        let line: String = line.chars().take(500).collect();
        out.push_str(&format!("{:>5}| {line}\n", i + 1));
    }
    let end = (offset - 1 + limit).min(total);
    if total == 0 {
        out.push_str("(empty file)\n");
    } else if end < total {
        out.push_str(&format!(
            "… {} more lines (read with offset={})\n",
            total - end,
            end + 1
        ));
    }
    Ok(ok(
        out,
        format!(
            "Read {} lines of {}",
            end.saturating_sub(offset - 1),
            rel(&o.workspace, &path)
        ),
    ))
}

fn list_path(ws: &Path, dir: &Path) -> Result<ToolResult, ToolResult> {
    let rd = std::fs::read_dir(dir).map_err(|e| fail(format!("{}: {e}", dir.display())))?;
    let mut items: Vec<(bool, String, u64)> = rd
        .flatten()
        .map(|e| {
            let m = e.metadata().ok();
            (
                m.as_ref().is_some_and(|m| m.is_dir()),
                e.file_name().to_string_lossy().to_string(),
                m.map(|m| m.len()).unwrap_or(0),
            )
        })
        .collect();
    items.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.to_lowercase().cmp(&b.1.to_lowercase())));
    let n = items.len();
    let mut out = format!("{}/\n", rel(ws, dir));
    for (is_dir, name, size) in items.iter().take(MAX_LIST) {
        if *is_dir {
            out.push_str(&format!("  {name}/\n"));
        } else {
            out.push_str(&format!("  {name}  ({size} bytes)\n"));
        }
    }
    if n > MAX_LIST {
        out.push_str(&format!("  … {} more\n", n - MAX_LIST));
    }
    Ok(ok(out, format!("{n} entries in {}/", rel(ws, dir))))
}

fn list_dir(c: &Call, o: &Options) -> Result<ToolResult, ToolResult> {
    let dir = resolve(&o.workspace, arg_str(c, "path").unwrap_or("."))?;
    list_path(&o.workspace, &dir)
}

fn glob(c: &Call, o: &Options) -> Result<ToolResult, ToolResult> {
    let pattern = required(c, "pattern")?;
    let re = glob_regex(pattern).ok_or_else(|| fail(format!("bad glob pattern '{pattern}'")))?;
    let mut files = Vec::new();
    walk(&o.workspace, &mut files, 50_000);
    let mut hits: Vec<(std::time::SystemTime, String)> = files
        .iter()
        .map(|p| (p, rel(&o.workspace, p)))
        .filter(|(_, r)| re.is_match(r))
        .map(|(p, r)| {
            let t = std::fs::metadata(p)
                .and_then(|m| m.modified())
                .unwrap_or(std::time::UNIX_EPOCH);
            (t, r)
        })
        .collect();
    hits.sort_by_key(|h| std::cmp::Reverse(h.0));
    let n = hits.len();
    let mut out: String = hits
        .iter()
        .take(MAX_LIST)
        .map(|(_, r)| format!("{r}\n"))
        .collect();
    if n == 0 {
        out = format!("No files match '{pattern}'.");
    } else if n > MAX_LIST {
        out.push_str(&format!("… {} more\n", n - MAX_LIST));
    }
    Ok(ok(out, format!("{n} files match {pattern}")))
}

fn grep(c: &Call, o: &Options) -> Result<ToolResult, ToolResult> {
    let pattern = required(c, "pattern")?;
    let re = regex::RegexBuilder::new(pattern)
        .case_insensitive(arg_bool(c, "ignore_case"))
        .build()
        .map_err(|e| fail(format!("bad regex: {e}")))?;
    let root = resolve(&o.workspace, arg_str(c, "path").unwrap_or("."))?;
    let include = arg_str(c, "include")
        .filter(|s| !s.trim().is_empty())
        .and_then(glob_regex);
    let mut files = Vec::new();
    if root.is_file() {
        files.push(root);
    } else {
        walk(&root, &mut files, 50_000);
    }
    let mut out = String::new();
    let mut matches = 0;
    let mut in_files = 0;
    for f in &files {
        if matches >= MAX_LIST || interrupted() {
            break;
        }
        let r = rel(&o.workspace, f);
        if include.as_ref().is_some_and(|g| !g.is_match(&r)) {
            continue;
        }
        let Ok(text) = read_text(f) else { continue };
        let mut hit = false;
        for (i, line) in text.lines().enumerate() {
            if re.is_match(line) {
                hit = true;
                matches += 1;
                let line: String = line.trim_end().chars().take(300).collect();
                out.push_str(&format!("{r}:{}: {line}\n", i + 1));
                if matches >= MAX_LIST {
                    out.push_str("… (more matches not shown; narrow the search)\n");
                    break;
                }
            }
        }
        in_files += hit as usize;
    }
    if matches == 0 {
        out = format!("No matches for /{pattern}/.");
    }
    Ok(ok(out, format!("{matches} matches in {in_files} files")))
}

// ---------------------------------------------------------------------------------------------
// Edits

fn ask(ui: &mut dyn Ui, auto: bool, action: &str, detail: &str) -> Option<ToolResult> {
    if auto {
        return None;
    }
    match ui.confirm(action, detail) {
        Approval::Yes | Approval::Always => None,
        Approval::No => Some(fail(
            "the user declined this action. Ask what they want instead, or try a different approach.",
        )),
    }
}

/// A compact diff preview of replacing `old` with `new`.
pub fn diff_preview(old: &str, new: &str) -> String {
    let mut s = String::new();
    for l in old.lines().take(30) {
        s.push_str(&format!("- {l}\n"));
    }
    if old.lines().count() > 30 {
        s.push_str("- …\n");
    }
    for l in new.lines().take(30) {
        s.push_str(&format!("+ {l}\n"));
    }
    if new.lines().count() > 30 {
        s.push_str("+ …\n");
    }
    s
}

fn edit_file(c: &Call, o: &Options, ui: &mut dyn Ui) -> Result<ToolResult, ToolResult> {
    let path = resolve(&o.workspace, required(c, "path")?)?;
    let mut old = required(c, "old_string")?.to_string();
    let mut new = arg_str(c, "new_string").unwrap_or("").to_string();
    if old.is_empty() {
        return Err(fail(
            "old_string is empty; use write_file to create a file",
        ));
    }
    let text = read_text(&path)?;
    // Files with Windows line endings: match the model's \n text against \r\n.
    if !text.contains(&old) && text.contains("\r\n") && !old.contains("\r\n") {
        old = old.replace('\n', "\r\n");
        new = new.replace("\r\n", "\n").replace('\n', "\r\n");
    }
    let count = text.matches(&old).count();
    let all = arg_bool(c, "replace_all");
    if count == 0 {
        return Err(fail(format!(
            "old_string was not found in {}. Read the file again and copy the exact text, including indentation.",
            rel(&o.workspace, &path)
        )));
    }
    if count > 1 && !all {
        return Err(fail(format!(
            "old_string occurs {count} times in {}; include more surrounding lines to make it unique, or set replace_all",
            rel(&o.workspace, &path)
        )));
    }
    let r = rel(&o.workspace, &path);
    if let Some(denied) = ask(
        ui,
        o.permissions.auto_edit,
        &format!("Edit {r}"),
        &diff_preview(&old, &new),
    ) {
        return Err(denied);
    }
    let updated = if all {
        text.replace(&old, &new)
    } else {
        text.replacen(&old, &new, 1)
    };
    std::fs::write(&path, updated).map_err(|e| fail(format!("writing {r}: {e}")))?;
    let (rem, add) = (old.lines().count(), new.lines().count());
    Ok(ok(
        format!("Edited {r}: replaced {count} occurrence(s)."),
        format!("Edited {r} (-{rem} +{add} lines)"),
    ))
}

fn write_file(c: &Call, o: &Options, ui: &mut dyn Ui) -> Result<ToolResult, ToolResult> {
    let path = resolve(&o.workspace, required(c, "path")?)?;
    let content = arg_str(c, "content").unwrap_or("");
    let r = rel(&o.workspace, &path);
    let exists = path.exists();
    let preview: String = content
        .lines()
        .take(40)
        .map(|l| format!("+ {l}\n"))
        .collect();
    let action = if exists {
        format!("Overwrite {r} ({} lines)", content.lines().count())
    } else {
        format!("Create {r} ({} lines)", content.lines().count())
    };
    if let Some(denied) = ask(ui, o.permissions.auto_edit, &action, &preview) {
        return Err(denied);
    }
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| fail(format!("creating folder: {e}")))?;
    }
    std::fs::write(&path, content).map_err(|e| fail(format!("writing {r}: {e}")))?;
    Ok(ok(
        format!(
            "{} {r} ({} lines).",
            if exists { "Overwrote" } else { "Created" },
            content.lines().count()
        ),
        action,
    ))
}

// ---------------------------------------------------------------------------------------------
// Shell

fn shell_command(cmd: &str) -> Command {
    if cfg!(windows) {
        let mut c = Command::new("powershell");
        c.args(["-NoProfile", "-NonInteractive", "-Command", cmd]);
        c
    } else {
        let mut c = Command::new("sh");
        c.args(["-c", cmd]);
        c
    }
}

fn run_shell(c: &Call, o: &Options, ui: &mut dyn Ui) -> Result<ToolResult, ToolResult> {
    let cmd = required(c, "command")?.trim().to_string();
    if cmd.is_empty() {
        return Err(fail("empty command"));
    }
    if let Some(denied) = ask(ui, o.permissions.auto_shell, "Run command", &cmd) {
        return Err(denied);
    }
    let timeout = Duration::from_secs(
        arg_u64(c, "timeout_secs")
            .unwrap_or(o.shell_timeout_secs)
            .clamp(1, 3600),
    );
    let mut child = shell_command(&cmd)
        .current_dir(&o.workspace)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| fail(format!("starting the shell: {e}")))?;
    let drain = |mut r: Box<dyn Read + Send>| {
        std::thread::spawn(move || {
            let mut buf = Vec::new();
            let _ = r.read_to_end(&mut buf);
            String::from_utf8_lossy(&buf).into_owned()
        })
    };
    let out_t = drain(Box::new(child.stdout.take().expect("piped")));
    let err_t = drain(Box::new(child.stderr.take().expect("piped")));
    let started = Instant::now();
    let mut killed = None;
    let status = loop {
        match child.try_wait() {
            Ok(Some(s)) => break Some(s),
            Ok(None) => {}
            Err(_) => break None,
        }
        if interrupted() {
            killed = Some("interrupted by the user");
        } else if started.elapsed() > timeout {
            killed = Some("timed out");
        }
        if killed.is_some() {
            let _ = child.kill();
            break child.wait().ok();
        }
        std::thread::sleep(Duration::from_millis(50));
    };
    let stdout = out_t.join().unwrap_or_default();
    let stderr = err_t.join().unwrap_or_default();
    let code = status.and_then(|s| s.code());
    let mut output = String::new();
    if !stdout.trim().is_empty() {
        output.push_str(stdout.trim_end());
        output.push('\n');
    }
    if !stderr.trim().is_empty() {
        output.push_str("[stderr]\n");
        output.push_str(stderr.trim_end());
        output.push('\n');
    }
    let secs = started.elapsed().as_secs_f32();
    let head = match (killed, code) {
        (Some(why), _) => format!("Command {why} after {secs:.0}s."),
        (None, Some(c)) => format!("Exit code {c} ({secs:.1}s)."),
        (None, None) => "Command ended without an exit code.".into(),
    };
    let summary = head.clone();
    let output = if output.is_empty() {
        format!("{head} (no output)")
    } else {
        format!("{head}\n{output}")
    };
    Ok(ToolResult {
        ok: killed.is_none() && code == Some(0),
        output,
        summary,
    })
}

// ---------------------------------------------------------------------------------------------
// Todos

/// Parse "[x] done\n[>] doing\n[ ] todo" (or a JSON array of {content,status}).
pub fn parse_todos(v: &Value) -> Vec<Todo> {
    if let Some(arr) = v.as_array() {
        return arr
            .iter()
            .filter_map(|t| {
                Some(Todo {
                    content: t.get("content")?.as_str()?.to_string(),
                    status: t
                        .get("status")
                        .and_then(Value::as_str)
                        .unwrap_or("pending")
                        .to_string(),
                })
            })
            .collect();
    }
    let text = v.as_str().unwrap_or("");
    if let Ok(parsed) = serde_json::from_str::<Value>(text)
        && parsed.is_array()
    {
        return parse_todos(&parsed);
    }
    text.lines()
        .map(|l| l.trim().trim_start_matches(['-', '*']).trim())
        .filter(|l| !l.is_empty())
        .map(|l| {
            let (status, rest) = if let Some(r) = l
                .strip_prefix("[x]")
                .or_else(|| l.strip_prefix("[X]"))
                .or_else(|| l.strip_prefix("[✓]"))
            {
                ("completed", r)
            } else if let Some(r) = l.strip_prefix("[>]").or_else(|| l.strip_prefix("[~]")) {
                ("in_progress", r)
            } else if let Some(r) = l.strip_prefix("[ ]").or_else(|| l.strip_prefix("[]")) {
                ("pending", r)
            } else {
                ("pending", l)
            };
            Todo {
                content: rest.trim().to_string(),
                status: status.into(),
            }
        })
        .collect()
}

pub fn format_todos(todos: &[Todo]) -> String {
    todos
        .iter()
        .map(|t| {
            let mark = match t.status.as_str() {
                "completed" => "[x]",
                "in_progress" => "[>]",
                _ => "[ ]",
            };
            format!("{mark} {}\n", t.content)
        })
        .collect()
}

fn todo_write(c: &Call, todos: &mut Vec<Todo>, ui: &mut dyn Ui) -> Result<ToolResult, ToolResult> {
    let v = c
        .arguments
        .get("todos")
        .cloned()
        .unwrap_or(Value::Null);
    let list = parse_todos(&v);
    if list.is_empty() {
        return Err(fail("no tasks given; pass one task per line"));
    }
    *todos = list;
    ui.todos(todos);
    let done = todos.iter().filter(|t| t.status == "completed").count();
    Ok(ok(
        format!("Todo list updated:\n{}", format_todos(todos)),
        format!("{done}/{} tasks done", todos.len()),
    ))
}

/// Cut `s` to about `max` characters, keeping the start and the end.
pub fn truncate(s: &str, max: usize) -> String {
    let n = s.chars().count();
    if n <= max {
        return s.to_string();
    }
    let head: String = s.chars().take(max * 2 / 3).collect();
    let tail: String = s
        .chars()
        .skip(n - max / 3)
        .collect();
    format!(
        "{head}\n… [{} characters omitted] …\n{tail}",
        n - head.chars().count() - tail.chars().count()
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn globs() {
        let g = glob_regex("*.rs").unwrap();
        assert!(g.is_match("main.rs"));
        assert!(g.is_match("src/deep/lib.rs"));
        assert!(!g.is_match("src/lib.rsx"));
        let g = glob_regex("src/**/*.toml").unwrap();
        assert!(g.is_match("src/Cargo.toml"));
        assert!(g.is_match("src/a/b/x.toml"));
        assert!(!g.is_match("Cargo.toml"));
        let g = glob_regex("**/*.{ts,tsx}").unwrap();
        assert!(g.is_match("web/app.tsx"));
        assert!(g.is_match("x.ts"));
    }

    #[test]
    fn workspace_confinement() {
        let ws = std::env::temp_dir().join("ws_test");
        assert!(resolve(&ws, "src/main.rs").is_ok());
        assert!(resolve(&ws, "./a/../b.txt").is_ok());
        assert!(resolve(&ws, "../outside.txt").is_err());
        assert!(resolve(&ws, "a/../../x").is_err());
        let abs_out = std::env::temp_dir().join("elsewhere.txt");
        assert!(resolve(&ws, &abs_out.to_string_lossy()).is_err());
        let abs_in = ws.join("in.txt");
        assert!(resolve(&ws, &abs_in.to_string_lossy()).is_ok());
    }

    #[test]
    fn todo_parsing() {
        let t = parse_todos(&json!("[x] read code\n[>] edit\n[ ] test\nplain"));
        assert_eq!(t.len(), 4);
        assert_eq!(t[0].status, "completed");
        assert_eq!(t[1].status, "in_progress");
        assert_eq!(t[2].status, "pending");
        assert_eq!(t[3].content, "plain");
        let j = parse_todos(&json!([{"content": "a", "status": "completed"}]));
        assert_eq!(j[0].status, "completed");
    }

    #[test]
    fn truncation() {
        let s = "a".repeat(100);
        assert_eq!(truncate(&s, 200), s);
        let t = truncate(&s, 30);
        assert!(t.contains("omitted") && t.len() < 100);
    }
}
