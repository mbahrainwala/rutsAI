//! Terminal front-end for the coding agent: streamed replies (reasoning hidden behind a
//! "thinking" marker), tool lines, permission prompts with previews, todo list, and the REPL.

use std::io::{BufRead, Write};

use anyhow::Result;

use crate::input::{Choice, Command, LineEditor, Read};
use crate::tools::Todo;
use crate::{Agent, Approval, Backend, Call, ToolOutcome, Ui};

const DIM: &str = "\x1b[2m";
const BOLD: &str = "\x1b[1m";
const CYAN: &str = "\x1b[36m";
const GREEN: &str = "\x1b[32m";
const RED: &str = "\x1b[31m";
const YELLOW: &str = "\x1b[33m";
const RESET: &str = "\x1b[0m";

pub struct TerminalUi {
    /// Print the model's <think> reasoning (dimmed) instead of hiding it.
    pub show_thinking: bool,
    always_edit: bool,
    always_shell: bool,
    in_think: bool,
    /// Holds a possible partial "<think>" / "</think>" tag split across chunks.
    pending: String,
    at_line_start: bool,
    printed_any: bool,
}

impl TerminalUi {
    pub fn new(show_thinking: bool) -> Self {
        Self {
            show_thinking,
            always_edit: false,
            always_shell: false,
            in_think: false,
            pending: String::new(),
            at_line_start: true,
            printed_any: false,
        }
    }

    /// Approve everything from now on (`/auto on`), or go back to asking.
    pub fn set_auto(&mut self, on: bool) {
        self.always_edit = on;
        self.always_shell = on;
    }

    pub fn auto(&self) -> bool {
        self.always_edit && self.always_shell
    }

    fn emit(&mut self, s: &str) {
        if s.is_empty() {
            return;
        }
        let mut out = std::io::stdout();
        if self.in_think {
            if self.show_thinking {
                let _ = write!(out, "{DIM}{s}{RESET}");
            } else {
                return;
            }
        } else {
            // Skip the blank lines templates put after </think>.
            let s = if !self.printed_any { s.trim_start() } else { s };
            if s.is_empty() {
                return;
            }
            self.printed_any = true;
            let _ = write!(out, "{s}");
        }
        self.at_line_start = s.ends_with('\n');
        let _ = out.flush();
    }

    fn newline(&mut self) {
        if !self.at_line_start {
            println!();
            self.at_line_start = true;
        }
    }
}

fn short(s: &str, n: usize) -> String {
    let one: String = s.split_whitespace().collect::<Vec<_>>().join(" ");
    if one.chars().count() > n {
        format!("{}…", one.chars().take(n).collect::<String>())
    } else {
        one
    }
}

/// "read_file(src/main.rs)", "run_shell(cargo test)".
pub fn describe_call(c: &Call) -> String {
    let a = &c.arguments;
    let s = |k: &str| a.get(k).and_then(|v| v.as_str()).unwrap_or("");
    let arg = match c.name.as_str() {
        "read_file" | "edit_file" | "write_file" | "list_dir" => s("path").to_string(),
        "glob" => s("pattern").to_string(),
        "grep" => {
            let p = s("path");
            if p.is_empty() {
                format!("/{}/", s("pattern"))
            } else {
                format!("/{}/ in {p}", s("pattern"))
            }
        }
        "run_shell" => s("command").to_string(),
        "todo_write" => String::new(),
        _ => a.to_string(),
    };
    format!("{}({})", c.name, short(&arg, 90))
}

impl Ui for TerminalUi {
    fn text(&mut self, chunk: &str) {
        self.pending.push_str(chunk);
        loop {
            let tag = if self.in_think { "</think>" } else { "<think>" };
            if let Some(i) = self.pending.find(tag) {
                let before = self.pending[..i].to_string();
                self.emit(&before);
                self.pending.drain(..i + tag.len());
                if self.in_think {
                    self.in_think = false;
                    if self.show_thinking {
                        self.newline();
                    } else {
                        // Clear the "Thinking…" marker before the reply overwrites it.
                        print!("\r\x1b[2K");
                        let _ = std::io::stdout().flush();
                    }
                } else {
                    self.in_think = true;
                    self.newline();
                    if !self.show_thinking {
                        print!("{DIM}✻ Thinking…{RESET}\r");
                        let _ = std::io::stdout().flush();
                    }
                }
                continue;
            }
            // A stray </think> when the template opened the block inside the prompt.
            if !self.in_think
                && let Some(i) = self.pending.find("</think>")
            {
                self.pending.drain(..i + 8);
                continue;
            }
            // Keep a tail that could be the start of a tag.
            let keep = (1..tag.len().min(self.pending.len() + 1))
                .rev()
                .find(|&k| {
                    self.pending.is_char_boundary(self.pending.len() - k)
                        && tag.starts_with(&self.pending[self.pending.len() - k..])
                })
                .unwrap_or(0);
            let flush_to = self.pending.len() - keep;
            let out = self.pending[..flush_to].to_string();
            self.pending.drain(..flush_to);
            self.emit(&out);
            break;
        }
    }

    fn end_text(&mut self) {
        let rest = std::mem::take(&mut self.pending);
        self.emit(&rest);
        if self.in_think && !self.show_thinking {
            // Clear the "Thinking…" marker.
            print!("\r\x1b[2K");
        }
        self.in_think = false;
        self.printed_any = false;
        self.newline();
    }

    fn tool_start(&mut self, call: &Call) {
        self.newline();
        println!("{CYAN}●{RESET} {BOLD}{}{RESET}", describe_call(call));
    }

    fn tool_end(&mut self, _call: &Call, o: ToolOutcome) {
        let color = if o.ok { DIM } else { RED };
        println!("  {color}⎿ {}{RESET}", short(o.summary, 140));
        self.at_line_start = true;
    }

    fn confirm(&mut self, action: &str, detail: &str) -> Approval {
        let is_shell = action.starts_with("Run");
        if (is_shell && self.always_shell) || (!is_shell && self.always_edit) {
            return Approval::Yes;
        }
        self.newline();
        println!("{YELLOW}?{RESET} {BOLD}{action}{RESET}");
        for line in detail.lines().take(60) {
            if let Some(l) = line.strip_prefix("+ ") {
                println!("    {GREEN}+ {l}{RESET}");
            } else if let Some(l) = line.strip_prefix("- ") {
                println!("    {RED}- {l}{RESET}");
            } else {
                println!("    {line}");
            }
        }
        let kind = if is_shell { "commands" } else { "edits" };
        loop {
            print!("  Allow? [y]es / [a]lways allow {kind} this session / [n]o: ");
            let _ = std::io::stdout().flush();
            let mut answer = String::new();
            if std::io::stdin().lock().read_line(&mut answer).unwrap_or(0) == 0 {
                return Approval::No;
            }
            match answer.trim().to_lowercase().as_str() {
                "y" | "yes" | "" => return Approval::Yes,
                "a" | "always" => {
                    if is_shell {
                        self.always_shell = true;
                    } else {
                        self.always_edit = true;
                    }
                    return Approval::Always;
                }
                "n" | "no" => return Approval::No,
                _ => continue,
            }
        }
    }

    fn status(&mut self, msg: &str) {
        self.newline();
        println!("{DIM}{msg}{RESET}");
    }

    fn todos(&mut self, todos: &[Todo]) {
        self.newline();
        for t in todos {
            match t.status.as_str() {
                "completed" => println!("  {GREEN}☑{RESET} {DIM}{}{RESET}", t.content),
                "in_progress" => println!("  {YELLOW}◐{RESET} {BOLD}{}{RESET}", t.content),
                _ => println!("  ☐ {}", t.content),
            }
        }
    }

    fn stats(&mut self, turns: usize, tokens: usize, secs: f32) {
        self.newline();
        println!("{DIM}({turns} turns · {tokens} tokens · {secs:.0}s){RESET}");
    }
}

const COMMANDS: &[Command] = &[
    Command::new("clear", "", "start over (forget the conversation)"),
    Command::new("compact", "", "summarize the conversation to free context"),
    Command::new("context", "", "show how much of the prompt window is used"),
    Command::new("todos", "", "show the task list"),
    Command::new(
        "auto",
        "[on|off]",
        "approve edits and commands without asking",
    ),
    Command::new("think", "[on|off]", "show the model's reasoning"),
    Command::new("help", "", "this help"),
    Command::new("exit", "", "quit"),
];

fn help() -> String {
    format!(
        "Type a task and press Enter (end a line with \\ to continue it).\n{}\nCtrl-C stops the current task.",
        crate::input::command_help(COMMANDS)
    )
}

fn menu(words: &[&str]) -> Vec<Choice> {
    match words {
        [] => crate::input::command_choices(COMMANDS),
        ["/auto"] | ["/think"] => vec![Choice::new("on", ""), Choice::new("off", "")],
        _ => Vec::new(),
    }
}

/// Run one task (non-interactive `-p`), then return.
pub fn run_once<B: Backend>(agent: &mut Agent<B>, ui: &mut TerminalUi, task: &str) -> Result<()> {
    agent.run(task, ui)
}

/// The interactive loop.
pub fn repl<B: Backend>(agent: &mut Agent<B>, ui: &mut TerminalUi) -> Result<()> {
    println!(
        "{BOLD}rustAI Code{RESET} · model {CYAN}{}{RESET} · workspace {}\n{DIM}Edits and commands ask first (/auto to allow all). /help for commands, Ctrl-C to interrupt.{RESET}",
        agent.backend.model_name(),
        agent.opts.workspace.display()
    );
    let mut rl = LineEditor::new();
    loop {
        let mut input = String::new();
        let mut prompt = format!("{BOLD}>{RESET} ");
        loop {
            match rl.read(&prompt, &mut menu)? {
                Read::Line(line) => {
                    if let Some(l) = line.strip_suffix('\\') {
                        input.push_str(l);
                        input.push('\n');
                        prompt = "  ".into();
                        continue;
                    }
                    input.push_str(&line);
                    break;
                }
                Read::Interrupted => {
                    input.clear();
                    break;
                }
                Read::Eof => return Ok(()),
            }
        }
        let input = input.trim().to_string();
        if input.is_empty() {
            continue;
        }
        rl.add_history(&input);
        if let Some(cmd) = input.strip_prefix('/') {
            let (name, arg) = cmd.split_once(' ').unwrap_or((cmd, ""));
            match name {
                "exit" | "quit" | "q" => return Ok(()),
                "help" | "?" => println!("{}", help()),
                "clear" | "new" => {
                    agent.clear();
                    println!("{DIM}Conversation cleared.{RESET}");
                }
                "compact" => {
                    if let Err(e) = agent.compact(ui) {
                        println!("{RED}compact failed:{RESET} {e:#}");
                    } else {
                        println!("{DIM}Context now ~{} tokens.{RESET}", agent.context_used());
                    }
                }
                "context" => println!(
                    "{DIM}~{} of {} prompt tokens used ({} messages).{RESET}",
                    agent.context_used(),
                    agent.backend.context_tokens(),
                    agent.messages.len()
                ),
                "todos" => {
                    if agent.todos.is_empty() {
                        println!("{DIM}No tasks.{RESET}");
                    } else {
                        let t = agent.todos.clone();
                        ui.todos(&t);
                    }
                }
                "auto" => {
                    let on = match arg.trim() {
                        "on" => true,
                        "off" => false,
                        _ => !ui.auto(),
                    };
                    ui.set_auto(on);
                    println!(
                        "{DIM}Auto-approve {}.{RESET}",
                        if on {
                            "on: edits and commands run without asking"
                        } else {
                            "off"
                        }
                    );
                }
                "think" => {
                    ui.show_thinking = match arg.trim() {
                        "on" => true,
                        "off" => false,
                        _ => !ui.show_thinking,
                    };
                    println!(
                        "{DIM}Reasoning {}.{RESET}",
                        if ui.show_thinking { "shown" } else { "hidden" }
                    );
                }
                other => println!("{DIM}Unknown command /{other}. /help lists commands.{RESET}"),
            }
            continue;
        }
        if let Err(e) = agent.run(&input, ui) {
            ui.newline();
            println!("{RED}error:{RESET} {e:#}");
        }
    }
}

/// The copyright line both programs print at start, in orange on a terminal (plain when stderr
/// is redirected or `NO_COLOR` is set). It goes to stderr so piped output stays clean.
pub fn print_copyright() {
    use crossterm::style::{Color, Print, ResetColor, SetForegroundColor};
    use std::io::IsTerminal;
    const NOTICE: &str = "2026 © Mustafa Behrainwala";
    let mut err = std::io::stderr();
    if !err.is_terminal() || std::env::var_os("NO_COLOR").is_some() {
        eprintln!("{NOTICE}");
        return;
    }
    let orange = Color::Rgb {
        r: 255,
        g: 135,
        b: 0,
    };
    if crossterm::execute!(
        err,
        SetForegroundColor(orange),
        Print(NOTICE),
        ResetColor,
        Print("\n")
    )
    .is_err()
    {
        eprintln!("{NOTICE}");
    }
}
