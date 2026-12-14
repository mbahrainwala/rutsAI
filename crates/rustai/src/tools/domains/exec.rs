//! Running build tools and programs, so the model can compile, run and test code it wrote.
//!
//! * One program per call, started directly (no shell): no `&&`, pipes or redirection, so a
//!   command can't smuggle in another one.
//! * Only programs on the allowlist (`tools.commands`, default: common compilers, build tools,
//!   interpreters and test runners) that are installed on this machine.
//! * Runs in the folder files are written to (the project folder by default), or a sub-folder
//!   of it; requests from other machines can't run commands (see `Access::Execute`).
//! * Stopped after the timeout, child processes included.

use std::io::Read;
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use anyhow::{Result, anyhow, bail};

use crate::tools::{Access, Args, Ctx, Tool, Ty, opt, req};

/// Programs the model may run unless `tools.commands` says otherwise.
pub const DEFAULT_COMMANDS: &[&str] = &[
    // Java / JVM
    "java", "javac", "jar", "mvn", "mvnw", "gradle", "gradlew", "kotlinc", "scala", "sbt",
    // Python
    "python", "python3", "py", "pip", "pip3", "pytest", "uv", "poetry",
    // JavaScript / TypeScript
    "node", "npm", "npx", "yarn", "pnpm", "tsc", "deno", "bun", // Rust, Go
    "cargo", "rustc", "go", // C / C++
    "gcc", "g++", "cc", "c++", "clang", "clang++", "cl", "make", "cmake", "ninja", "msbuild",
    // .NET
    "dotnet", // Others
    "ruby", "bundle", "rake", "php", "composer", "perl", "lua", "Rscript", "swift", "dart",
    "flutter", "elixir", "mix", "ghc", "stack", "julia",
    // Version info / VCS read-only use is common in builds
    "git",
];

pub fn tools() -> Vec<Tool> {
    vec![Tool {
        name: "run_command",
        group: "coding",
        description: "Run a build tool, compiler, interpreter or test runner in the current project folder and get its output and exit code: e.g. `javac Main.java`, `java Main`, `mvn -q test`, `python app.py`, `pytest`, `npm test`, `cargo run`, `gcc main.c -o main`, `go test ./...`. Use it after writing code to compile, run and test it; fix errors and run again. One command per call, no shell operators (&&, |, >). Only installed, allowed programs. No shells (powershell, cmd, bash). Simple file commands work inside the project folder: ls/dir, cat/type, find, mkdir, mv/move, cp/copy, pwd.",
        keywords: "run execute build compile test program script code maven mvn gradle javac java python pytest pip npm node yarn cargo rust go gcc g++ clang make cmake dotnet unit tests verify check works",
        params: vec![
            req(
                "command",
                Ty::Str,
                "the command line, e.g. `python -m pytest -q` or `javac -d out src/Main.java`",
            ),
            opt(
                "cwd",
                Ty::Str,
                "sub-folder of the project folder to run in (default: the project folder)",
            ),
            opt(
                "timeoutSecs",
                Ty::Int,
                "stop after this many seconds (default from config, max 1800)",
            ),
        ],
        access: Access::Execute,
        run: run_command,
    }]
}

/// Split a command line into words, honouring "double" and 'single' quotes.
pub fn split_command(line: &str) -> Result<Vec<String>> {
    let mut words = Vec::new();
    let mut cur = String::new();
    let mut quote: Option<char> = None;
    let mut has = false;
    for c in line.chars() {
        match (quote, c) {
            (Some(q), c) if c == q => quote = None,
            (Some(_), c) => cur.push(c),
            (None, '"' | '\'') => {
                quote = Some(c);
                has = true;
            }
            (None, c) if c.is_whitespace() => {
                if has || !cur.is_empty() {
                    words.push(std::mem::take(&mut cur));
                    has = false;
                }
            }
            (None, c) => cur.push(c),
        }
    }
    if quote.is_some() {
        bail!("unbalanced quote in the command");
    }
    if has || !cur.is_empty() {
        words.push(cur);
    }
    Ok(words)
}

/// Shell syntax that doesn't work without a shell: tell the model instead of passing it on.
fn shell_operator(words: &[String]) -> Option<&str> {
    words.iter().map(String::as_str).find(|w| {
        matches!(
            *w,
            "&&" | "||" | "|" | ";" | ">" | ">>" | "<" | "2>" | "2>&1" | "&"
        )
    })
}

/// Shells: never on the default allowlist, since one would run anything and bypass the
/// one-program, no-operators rules. Models reach for them out of habit, so they get a pointer to
/// the right tool instead of the generic refusal.
const SHELLS: &[&str] = &[
    "powershell",
    "pwsh",
    "cmd",
    "bash",
    "sh",
    "zsh",
    "wsl",
    "ash",
    "dash",
    "fish",
];

/// What to do instead of running a shell, worded for the model.
fn shell_refusal(shell: &str, rest: &[String]) -> String {
    // `powershell -c "mvn test"` / `cmd /c javac Main.java`: the real program is inside.
    let inner = rest
        .iter()
        .skip_while(|w| w.starts_with('-') || w.starts_with('/'))
        .flat_map(|w| w.split_whitespace())
        .next()
        .map(program_name);
    let mut s = format!(
        "'{shell}' is not available: run_command never starts a shell. Use rustAI's tools \
         instead of shell commands:\n\
         - list a folder (ls, dir, Get-ChildItem): list_directory\n\
         - find a file by name (find, where, Get-ChildItem -Recurse -Filter): find_files\n\
         - search text inside files (grep, findstr, Select-String): search_files\n\
         - read a file (cat, type, Get-Content): read_file\n\
         - create or change a file (echo >, Set-Content, Out-File): write_text_file \
         (missing folders are created for you, so no mkdir is needed)\n\
         - file size or dates: file_info\n\
         To compile, build, run or test, call the program directly with run_command, \
         e.g. `mvn test`, `javac Main.java`, `python app.py`, one command per call."
    );
    if let Some(p) = inner.filter(|p| !p.is_empty() && !SHELLS.contains(&p.as_str())) {
        s.push_str(&format!(
            "\nFor this command, call run_command with the program itself, starting with `{p}`, not `{shell} …`."
        ));
    }
    s
}

/// `ls`, `dir`, `cat`, `type`, `pwd` and their PowerShell names, answered with the file tools
/// (they're shell built-ins on Windows, and models reach for them all the time). `None` for
/// any other program.
fn file_command(ctx: &Ctx, name: &str, rest: &[String], dir: &Path) -> Option<Result<String>> {
    let tool = match name {
        "ls" | "dir" | "gci" | "get-childitem" => "list_directory",
        "cat" | "type" | "more" | "gc" | "get-content" => "read_file",
        "find" => "find_files",
        "mkdir" | "md" => "mkdir",
        "move" | "mv" | "move-item" | "ren" | "rename" | "rename-item" => "move",
        "copy" | "cp" | "copy-item" | "xcopy" => "copy",
        "pwd" | "get-location" => return Some(Ok(dir.display().to_string())),
        _ => return None,
    };
    let is_flag = |w: &str| w.starts_with('-') || (w.starts_with('/') && w.len() <= 3);
    let recursive = rest.iter().any(|w| {
        matches!(
            w.to_lowercase().as_str(),
            "-r" | "-recurse" | "/s" | "--recursive"
        ) || (w.starts_with('-') && !w.starts_with("--") && w.contains('R'))
    });
    let target = rest.iter().find(|w| !is_flag(w)).map(String::as_str);
    // Relative paths are relative to the folder the command would have run in.
    let resolve = |p: &str| -> String {
        if Path::new(p).is_absolute() || p.starts_with('~') {
            p.to_string()
        } else {
            dir.join(p).to_string_lossy().into_owned()
        }
    };
    if tool == "mkdir" {
        // Inside the write folder only; write_text_file would create these anyway.
        let mut made = Vec::new();
        for p in rest.iter().filter(|w| !is_flag(w)) {
            let res = ctx.writable(&resolve(p)).and_then(|full| {
                std::fs::create_dir_all(&full)?;
                Ok(full)
            });
            match res {
                Ok(full) => made.push(full.display().to_string()),
                Err(e) => return Some(Err(e)),
            }
        }
        if made.is_empty() {
            return Some(Err(anyhow!("mkdir: give the folder to create")));
        }
        return Some(Ok(format!("Created folder(s): {}", made.join(", "))));
    }
    if tool == "move" || tool == "copy" {
        return Some(move_or_copy(ctx, name, tool == "move", rest, &resolve));
    }
    let args = if tool == "find_files" {
        // `find [folder] -name PATTERN` (or -iname); no -name: every file.
        let name = rest
            .iter()
            .position(|w| matches!(w.as_str(), "-name" | "-iname"))
            .and_then(|i| rest.get(i + 1))
            .map(String::as_str)
            .unwrap_or("*");
        let folder = rest
            .first()
            .filter(|w| !is_flag(w))
            .map(String::as_str)
            .unwrap_or(".");
        serde_json::json!({ "name": name, "path": resolve(folder) })
    } else if tool == "list_directory" {
        let target = target.unwrap_or(".");
        // `ls src/*.java`: a folder and a filter.
        let (folder, pattern) = match Path::new(target).file_name() {
            Some(f) if target.contains(['*', '?']) => {
                let f = f.to_string_lossy().into_owned();
                let parent = target[..target.len() - f.len()].trim_end_matches(['/', '\\']);
                (if parent.is_empty() { "." } else { parent }, Some(f))
            }
            _ => (target, None),
        };
        let mut a = serde_json::json!({ "path": resolve(folder) });
        if let Some(p) = pattern {
            a["pattern"] = p.into();
        }
        if recursive {
            a["depth"] = 5.into();
        }
        a
    } else {
        let Some(t) = target else {
            return Some(Err(anyhow!("{name}: give the file to read")));
        };
        serde_json::json!({ "path": resolve(t) })
    };
    let tool = crate::tools::catalog::get(tool)?;
    let (ok, out) = crate::tools::run(ctx, tool, &args);
    Some(if ok {
        Ok(out)
    } else {
        Err(anyhow!("{}", out.trim_start_matches("Error: ")))
    })
}

/// `mv a b`, `move a b dir/`, `cp -r src dst`: files or folders, inside the write folder only.
/// The last path is the destination; it is a folder to put them in when it already is one,
/// ends in a slash, or there are several sources.
fn move_or_copy(
    ctx: &Ctx,
    name: &str,
    is_move: bool,
    rest: &[String],
    resolve: &dyn Fn(&str) -> String,
) -> Result<String> {
    // PowerShell's `-Destination x` / `-Path x` name what is otherwise positional.
    let paths: Vec<&str> = rest
        .iter()
        .map(String::as_str)
        .filter(|w| !(w.starts_with('-') || (w.starts_with('/') && w.len() <= 3)))
        .collect();
    let [sources @ .., dest] = paths.as_slice() else {
        bail!("{name}: give the source and the destination");
    };
    if sources.is_empty() {
        bail!("{name}: give the source and the destination");
    }
    let dest_raw = *dest;
    let dest = ctx.writable(&resolve(dest_raw))?;
    let into_dir = dest.is_dir() || dest_raw.ends_with(['/', '\\']) || sources.len() > 1;
    if into_dir {
        std::fs::create_dir_all(&dest)?;
    }
    let mut done = Vec::new();
    for s in sources {
        let src = if is_move {
            ctx.writable(&resolve(s))?
        } else {
            ctx.readable(&resolve(s))?
        };
        if !src.exists() {
            bail!("{name}: {} does not exist", src.display());
        }
        let target = if into_dir {
            dest.join(
                src.file_name()
                    .ok_or_else(|| anyhow!("{name}: bad source {s}"))?,
            )
        } else {
            dest.clone()
        };
        if let Some(parent) = target.parent() {
            std::fs::create_dir_all(parent)?;
        }
        if is_move {
            if std::fs::rename(&src, &target).is_err() {
                // Across drives: copy, then remove the original.
                copy_any(&src, &target)?;
                if src.is_dir() {
                    std::fs::remove_dir_all(&src)?;
                } else {
                    std::fs::remove_file(&src)?;
                }
            }
        } else {
            copy_any(&src, &target)?;
        }
        done.push(format!("{} → {}", src.display(), target.display()));
    }
    Ok(format!(
        "{} {}:\n{}",
        if is_move { "Moved" } else { "Copied" },
        done.len(),
        done.join("\n")
    ))
}

/// Copy a file, or a folder with everything in it.
fn copy_any(src: &Path, dst: &Path) -> Result<()> {
    if src.is_dir() {
        std::fs::create_dir_all(dst)?;
        for e in std::fs::read_dir(src)? {
            let e = e?;
            copy_any(&e.path(), &dst.join(e.file_name()))?;
        }
    } else {
        std::fs::copy(src, dst)?;
    }
    Ok(())
}

/// The program's name without folder or extension, lower-case ("mvn" for "C:\…\mvn.cmd").
fn program_name(p: &str) -> String {
    let file = Path::new(p)
        .file_name()
        .map(|f| f.to_string_lossy().to_string())
        .unwrap_or_else(|| p.to_string());
    let lower = file.to_lowercase();
    for ext in [".exe", ".cmd", ".bat", ".com", ".ps1", ".sh"] {
        if let Some(s) = lower.strip_suffix(ext) {
            return s.to_string();
        }
    }
    lower
}

/// Find `prog` on the PATH (with PATHEXT on Windows), or as a path relative to `dir`
/// (wrappers such as `./mvnw`, `gradlew.bat`).
pub fn find_program(prog: &str, dir: &Path) -> Option<PathBuf> {
    let exts: Vec<String> = if cfg!(windows) {
        std::env::var("PATHEXT")
            .unwrap_or_else(|_| ".COM;.EXE;.BAT;.CMD".into())
            .split(';')
            .filter(|e| !e.is_empty())
            .map(|e| e.to_lowercase())
            .collect()
    } else {
        Vec::new()
    };
    // On Windows only files with a runnable extension count: Maven, for one, ships an
    // extensionless `mvn` shell script next to `mvn.cmd`.
    let candidates = |base: &Path| -> Vec<PathBuf> {
        let mut v: Vec<PathBuf> = exts
            .iter()
            .map(|e| {
                let mut s = base.as_os_str().to_owned();
                s.push(e);
                PathBuf::from(s)
            })
            .collect();
        let runnable_ext = base
            .extension()
            .is_some_and(|e| exts.contains(&format!(".{}", e.to_string_lossy().to_lowercase())));
        if !cfg!(windows) || runnable_ext {
            v.insert(0, base.to_path_buf());
        }
        v
    };
    let is_file = |p: &PathBuf| p.is_file();
    if prog.contains('/') || prog.contains('\\') {
        let base = dir.join(prog);
        return candidates(&base).into_iter().find(is_file);
    }
    // Project wrappers (mvnw, gradlew) live in the project folder, not on the PATH.
    if matches!(program_name(prog).as_str(), "mvnw" | "gradlew")
        && let Some(p) = candidates(&dir.join(prog)).into_iter().find(is_file)
    {
        return Some(p);
    }
    let path = std::env::var_os("PATH")?;
    std::env::split_paths(&path)
        .flat_map(|d| candidates(&d.join(prog)))
        .find(is_file)
}

/// The allowed programs that are installed, for error messages.
fn installed(allowed: &[String], dir: &Path) -> Vec<String> {
    allowed
        .iter()
        .filter(|p| find_program(p, dir).is_some())
        .cloned()
        .collect()
}

/// The folder to run in: the write folder, or a sub-folder of it.
fn work_dir(ctx: &Ctx, sub: Option<&str>) -> Result<PathBuf> {
    let root = &ctx.policy.write_dir;
    std::fs::create_dir_all(root)?;
    let root = crate::tools::policy::dunce_canonical(root)?;
    let Some(sub) = sub.map(str::trim).filter(|s| !s.is_empty() && *s != ".") else {
        return Ok(root);
    };
    let rel = Path::new(sub.trim_matches('"'));
    if rel.components().any(|c| matches!(c, Component::ParentDir)) {
        bail!("'..' is not allowed in cwd");
    }
    let full = if rel.is_absolute() {
        rel.to_path_buf()
    } else {
        root.join(rel)
    };
    let full = crate::tools::policy::dunce_canonical(&full)
        .map_err(|_| anyhow!("no folder {}", full.display()))?;
    if !full.starts_with(&root) || !full.is_dir() {
        bail!(
            "cwd must be a folder inside the project folder {}",
            root.display()
        );
    }
    Ok(full)
}

fn run_command(ctx: &Ctx, a: &Args) -> Result<String> {
    let line = a.str("command")?;
    let words = split_command(line.trim())?;
    let Some(prog) = words.first() else {
        bail!("empty command");
    };
    if let Some(op) = shell_operator(&words) {
        bail!(
            "'{op}' needs a shell, which run_command doesn't use: run one command per call (and \
             read the output from the result instead of redirecting it)"
        );
    }
    let dir = work_dir(ctx, a.opt_str("cwd").as_deref())?;
    let allowed = &ctx.policy.commands;
    let name = program_name(prog);
    if !allowed.iter().any(|c| c.eq_ignore_ascii_case(&name)) {
        if let Some(out) = file_command(ctx, &name, &words[1..], &dir) {
            return out;
        }
        if SHELLS.contains(&name.as_str()) {
            bail!("{}", shell_refusal(&name, &words[1..]));
        }
        bail!(
            "'{name}' is not an allowed program. Allowed and installed: {}. (Add it to \
             tools.commands in config.toml.)",
            installed(allowed, &dir).join(", ")
        );
    }
    let exe = find_program(prog, &dir).ok_or_else(|| {
        anyhow!(
            "'{prog}' is not installed (not found on the PATH). Installed: {}",
            installed(allowed, &dir).join(", ")
        )
    })?;
    let timeout = Duration::from_secs(
        a.opt_i64("timeoutSecs")?
            .map(|t| t.clamp(1, 1800) as u64)
            .unwrap_or(ctx.policy.command_timeout_secs),
    );

    let mut cmd = Command::new(&exe);
    cmd.args(&words[1..])
        .current_dir(&dir)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        // Keep tools from waiting on prompts or drawing progress bars.
        .env("CI", "1")
        .env("PYTHONUNBUFFERED", "1")
        .env("PYTHONIOENCODING", "utf-8")
        .env("NO_COLOR", "1")
        .env("TERM", "dumb");
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    let mut child = cmd
        .spawn()
        .map_err(|e| anyhow!("could not start {}: {e}", exe.display()))?;
    let drain = |r: Option<Box<dyn Read + Send>>| {
        std::thread::spawn(move || {
            let mut buf = Vec::new();
            if let Some(mut r) = r {
                let _ = r.read_to_end(&mut buf);
            }
            buf
        })
    };
    let out_t = drain(
        child
            .stdout
            .take()
            .map(|s| Box::new(s) as Box<dyn Read + Send>),
    );
    let err_t = drain(
        child
            .stderr
            .take()
            .map(|s| Box::new(s) as Box<dyn Read + Send>),
    );
    let started = Instant::now();
    let mut timed_out = false;
    let status = loop {
        if let Some(s) = child.try_wait()? {
            break Some(s);
        }
        if started.elapsed() > timeout {
            timed_out = true;
            kill_tree(&mut child);
            break child.wait().ok();
        }
        std::thread::sleep(Duration::from_millis(50));
    };
    let secs = started.elapsed().as_secs_f32();
    let stdout = super::files::decode_text(&out_t.join().unwrap_or_default());
    let stderr = super::files::decode_text(&err_t.join().unwrap_or_default());

    let mut s = format!("$ {line}\n(in {})\n", dir.display());
    if !stdout.trim().is_empty() {
        s.push_str(&keep_ends(stdout.trim_end(), 6000));
        s.push('\n');
    }
    if !stderr.trim().is_empty() {
        s.push_str("[stderr]\n");
        s.push_str(&keep_ends(stderr.trim_end(), 6000));
        s.push('\n');
    }
    if stdout.trim().is_empty() && stderr.trim().is_empty() {
        s.push_str("(no output)\n");
    }
    match (timed_out, status.and_then(|st| st.code())) {
        (true, _) => s.push_str(&format!(
            "[stopped after {}s: timed out]",
            timeout.as_secs()
        )),
        (false, Some(0)) => s.push_str(&format!("[exit code 0 · {secs:.1}s]")),
        (false, Some(c)) => s.push_str(&format!("[exit code {c} (failed) · {secs:.1}s]")),
        (false, None) => s.push_str(&format!("[killed by a signal · {secs:.1}s]")),
    }
    Ok(s)
}

/// Stop the process and everything it started (mvn.cmd → java, npm → node, …).
fn kill_tree(child: &mut std::process::Child) {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        let _ = Command::new("taskkill")
            .args(["/T", "/F", "/PID", &child.id().to_string()])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .creation_flags(0x0800_0000)
            .status();
    }
    let _ = child.kill();
}

/// `s` cut to about `max` chars, keeping its start and (mostly) its end, where errors and
/// test summaries are.
fn keep_ends(s: &str, max: usize) -> String {
    let n = s.chars().count();
    if n <= max {
        return s.to_string();
    }
    let head = max / 4;
    let tail = max - head;
    let a: String = s.chars().take(head).collect();
    let b: String = s.chars().skip(n - tail).collect();
    format!("{a}\n…[{} characters left out]…\n{b}", n - head - tail)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splitting() {
        assert_eq!(
            split_command(r#"javac -d "out dir" 'src/Main.java'"#).unwrap(),
            vec!["javac", "-d", "out dir", "src/Main.java"]
        );
        assert_eq!(
            split_command(r#"python -c """#).unwrap(),
            vec!["python", "-c", ""]
        );
        assert!(split_command("echo \"open").is_err());
        let w = split_command("mvn test && rm -rf x").unwrap();
        assert_eq!(shell_operator(&w), Some("&&"));
        assert_eq!(program_name(r"C:\tools\maven\bin\mvn.cmd"), "mvn");
        assert_eq!(program_name("./gradlew"), "gradlew");
        assert!(keep_ends(&"x".repeat(100), 20).contains("[80 characters left out]"));
    }

    #[test]
    fn ls_and_cat_use_the_file_tools() {
        let ctx = Ctx::test();
        let dir = work_dir(&ctx, None).unwrap();
        for d in ["probe_dir", "probe_dir2"] {
            let _ = std::fs::remove_dir_all(dir.join(d));
        }
        std::fs::write(dir.join("ls_probe.txt"), "hello probe").unwrap();
        let run = |c: &str| run_command(&ctx, &Args::of(serde_json::json!({ "command": c })));
        for c in ["ls", "ls -la", "dir", "Get-ChildItem", "ls *.txt"] {
            assert!(run(c).unwrap().contains("ls_probe.txt"), "{c}");
        }
        assert!(run("cat ls_probe.txt").unwrap().contains("hello probe"));
        assert!(run("type ls_probe.txt").unwrap().contains("hello probe"));
        assert!(run("cat").is_err());
        assert!(run("mkdir -p probe_dir/a probe_dir/b").is_ok());
        assert!(dir.join("probe_dir/b").is_dir());
        assert!(
            run("find . -name \"ls_probe.*\"")
                .unwrap()
                .contains("ls_probe.txt")
        );
        // copy, then move into a folder, then rename
        run("cp ls_probe.txt probe_copy.txt").unwrap();
        assert!(dir.join("probe_copy.txt").is_file() && dir.join("ls_probe.txt").is_file());
        run("move probe_copy.txt probe_dir\\a\\").unwrap();
        assert!(dir.join("probe_dir/a/probe_copy.txt").is_file());
        assert!(!dir.join("probe_copy.txt").exists());
        run("mv probe_dir/a/probe_copy.txt probe_dir/b/renamed.txt").unwrap();
        assert!(dir.join("probe_dir/b/renamed.txt").is_file());
        run("cp -r probe_dir probe_dir2").unwrap();
        assert!(dir.join("probe_dir2/b/renamed.txt").is_file());
        assert!(run("mv nothing_here.txt x.txt").is_err());
        assert!(run("mv ls_probe.txt").is_err());
        let _ = std::fs::remove_dir_all(dir.join("probe_dir"));
        let _ = std::fs::remove_dir_all(dir.join("probe_dir2"));
    }

    #[test]
    fn runs_allowed_programs_only() {
        let ctx = Ctx::test();
        let run = |c: &str| {
            run_command(&ctx, &Args::of(serde_json::json!({ "command": c })))
                .unwrap_err()
                .to_string()
        };
        assert!(run("curl http://example.com").contains("not an allowed program"));
        // Shells are refused with a pointer to the file tools.
        let e = run("powershell -c whoami");
        assert!(
            e.contains("never starts a shell") && e.contains("list_directory"),
            "{e}"
        );
        let e = run("powershell -Command \"mvn -q test\"");
        assert!(e.contains("starting with `mvn`"), "{e}");
        let e = run("cmd /c javac Main.java");
        assert!(e.contains("starting with `javac`"), "{e}");
        assert!(run("bash").contains("find_files"));
        let r = run_command(
            &ctx,
            &Args::of(serde_json::json!({ "command": "git --version" })),
        );
        // git may not be installed on a build machine; either way the answer is clear.
        match r {
            Ok(out) => assert!(
                out.contains("git version") && out.contains("[exit code 0"),
                "{out}"
            ),
            Err(e) => assert!(e.to_string().contains("not installed"), "{e}"),
        }
        let r = run_command(
            &ctx,
            &Args::of(serde_json::json!({ "command": "git status", "cwd": "../.." })),
        );
        assert!(r.is_err());
    }

    /// Writes a Java program, compiles and runs it, and asks Maven for its version, with
    /// whatever of these this machine has installed.
    #[test]
    fn compile_and_run_java() {
        let ctx = Ctx::test();
        let dir = format!("rustai-exec-{}", std::process::id());
        let root = ctx
            .writable(&format!("{dir}/x"))
            .unwrap()
            .parent()
            .unwrap()
            .to_path_buf();
        std::fs::write(
            root.join("Hello.java"),
            "public class Hello { public static void main(String[] a) { System.out.println(\"hi \" + (6 * 7)); } }",
        )
        .unwrap();
        let run = |c: &str| {
            run_command(
                &ctx,
                &Args::of(serde_json::json!({ "command": c, "cwd": dir })),
            )
        };
        if find_program("javac", &root).is_some() {
            let out = run("javac Hello.java").unwrap();
            assert!(out.contains("[exit code 0"), "{out}");
            let out = run("java Hello").unwrap();
            assert!(
                out.contains("hi 42") && out.contains("[exit code 0"),
                "{out}"
            );
            let out = run("javac Missing.java").unwrap();
            assert!(out.contains("(failed)"), "{out}");
        }
        if find_program("mvn", &root).is_some() {
            let out = run("mvn -v").unwrap();
            assert!(out.contains("Apache Maven"), "{out}");
        }
        std::fs::remove_dir_all(root).ok();
    }
}
