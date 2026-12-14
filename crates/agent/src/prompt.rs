//! The coding agent's system prompt, plus project instructions found in the workspace.

use std::path::Path;

/// Project instruction files read into the prompt, first found wins.
const PROJECT_FILES: &[&str] = &[
    "RUSTAI.md",
    "AGENTS.md",
    "CLAUDE.md",
    ".rustai/instructions.md",
];
const MAX_PROJECT_CHARS: usize = 6000;

pub fn system_prompt(workspace: &Path) -> String {
    let os = if cfg!(windows) {
        "Windows (run_shell uses PowerShell: use `;` not `&&`, `Get-ChildItem`, `Select-String`; cargo/git/python work as usual)"
    } else if cfg!(target_os = "macos") {
        "macOS (run_shell uses sh)"
    } else {
        "Linux (run_shell uses sh)"
    };
    let mut p = format!(
        "You are rustAI Code, a careful software engineering agent working in a local project.\n\
         Workspace: {ws}\nOS: {os}\n\n\
         You complete tasks by calling tools — never pretend you ran something or read a file you didn't.\n\
         Tools: read_file, list_dir, glob, grep (explore); edit_file, write_file (change files); \
         run_shell (build, test, git); todo_write (track multi-step work).\n\n\
         How to work:\n\
         1. Understand first: look at the relevant files with glob/grep/read_file before changing anything.\n\
         2. For tasks with several steps, write a todo list with todo_write and keep it updated.\n\
         3. Make focused changes with edit_file. old_string must be copied exactly from read_file output \
            (without the line-number prefix) and be unique. Use write_file only for new files.\n\
         4. Verify: build or run the tests with run_shell, read errors, fix them, and re-run until it works.\n\
         5. When done, reply without calling tools: a short summary of what changed (files) and how it was verified.\n\n\
         Rules: paths are relative to the workspace and must stay inside it. Match the project's existing style. \
         Don't make unrelated changes. Don't run destructive commands (deleting files, git reset/push, \
         installing software) unless the user asked. If a tool fails, read the error and adjust; if you are \
         stuck, unsure or the request is unclear, ask the user a short question instead of guessing. \
         Think only as much as the step needs: don't deliberate over obvious steps and never repeat the \
         same reasoning. Keep replies brief.",
        ws = workspace.display()
    );
    if let Some((name, text)) = project_instructions(workspace) {
        p.push_str(&format!(
            "\n\nProject instructions from {name}:\n{}",
            crate::tools::truncate(text.trim(), MAX_PROJECT_CHARS)
        ));
    }
    p
}

fn project_instructions(workspace: &Path) -> Option<(String, String)> {
    PROJECT_FILES.iter().find_map(|f| {
        let text = std::fs::read_to_string(workspace.join(f)).ok()?;
        (!text.trim().is_empty()).then(|| (f.to_string(), text))
    })
}

/// Remove `<think>…</think>` blocks (Qwen3 / DeepSeek-R1 style reasoning).
pub fn strip_think(text: &str) -> String {
    let mut out = String::new();
    let mut rest = text;
    loop {
        match rest.find("<think>") {
            Some(i) => {
                out.push_str(&rest[..i]);
                match rest[i..].find("</think>") {
                    Some(j) => rest = &rest[i + j + "</think>".len()..],
                    None => break,
                }
            }
            None => {
                // A stray close tag (template opened the block in the prompt).
                match rest.find("</think>") {
                    Some(j) if out.is_empty() => out.push_str(&rest[j + 8..]),
                    _ => out.push_str(rest),
                }
                break;
            }
        }
    }
    out.trim().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn think_stripping() {
        assert_eq!(strip_think("<think>hmm</think>\nAnswer"), "Answer");
        assert_eq!(strip_think("a<think>x</think>b"), "ab");
        assert_eq!(strip_think("reasoning</think>Done"), "Done");
        assert_eq!(strip_think("plain"), "plain");
    }
}
