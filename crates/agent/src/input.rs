//! Line input for the REPLs with a slash-command popup.
//!
//! Typing `/` opens a menu of commands under the prompt; it narrows as you type. Choosing a
//! command that takes an argument opens a second menu with that command's options (models,
//! personas, on/off…), and so on for as many levels as the REPL describes. What the menus
//! contain comes from a callback, so each REPL lists its own commands.
//!
//! Keys: ↑/↓ move in the menu (or through history when no menu is open), Tab or Enter take
//! the highlighted choice, Esc closes the menu, Ctrl-C clears the line, Ctrl-D on an empty
//! line quits. The usual editing keys work (←/→, Home/End, Ctrl-A/E/U/K/W, Delete).

use std::io::{BufRead, IsTerminal, Write};

use anyhow::Result;
use crossterm::event::{self, Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
use crossterm::{cursor, queue, terminal};
use unicode_width::{UnicodeWidthChar, UnicodeWidthStr};

/// One entry in a popup.
#[derive(Debug, Clone)]
pub struct Choice {
    /// The word put in the line, e.g. `/model` or `on`.
    pub value: String,
    /// Shown dimmed after the value: argument hint and description.
    pub detail: String,
    /// Whether another menu (or an argument) follows. Choosing it then adds a space and keeps
    /// editing instead of submitting.
    pub more: bool,
}

impl Choice {
    /// A final choice: taking it with Enter submits the line.
    pub fn new(value: impl Into<String>, detail: impl Into<String>) -> Self {
        Self {
            value: value.into(),
            detail: detail.into(),
            more: false,
        }
    }

    /// A choice that is followed by more input (a sub-menu or an argument).
    pub fn more(value: impl Into<String>, detail: impl Into<String>) -> Self {
        Self {
            more: true,
            ..Self::new(value, detail)
        }
    }
}

/// A slash command, for building the top-level menu and the help text.
#[derive(Debug, Clone, Copy)]
pub struct Command {
    pub name: &'static str,
    /// Argument hint, e.g. `[on|off]` or `<id>`; empty if none.
    pub args: &'static str,
    pub help: &'static str,
}

impl Command {
    pub const fn new(name: &'static str, args: &'static str, help: &'static str) -> Self {
        Self { name, args, help }
    }
}

/// The top-level menu for `commands`. A command with an argument hint gets a sub-menu (or
/// waits for its argument) when chosen; one with an optional argument (`[…]`) can still be
/// submitted bare by typing it and pressing Enter.
pub fn command_choices(commands: &[Command]) -> Vec<Choice> {
    commands
        .iter()
        .map(|c| {
            let detail = if c.args.is_empty() {
                c.help.to_string()
            } else {
                format!("{}  {}", c.args, c.help)
            };
            let value = format!("/{}", c.name);
            if c.args.starts_with('<') {
                Choice::more(value, detail)
            } else {
                Choice::new(value, detail)
            }
        })
        .collect()
}

/// Help text for `commands`, aligned.
pub fn command_help(commands: &[Command]) -> String {
    let w = commands
        .iter()
        .map(|c| c.name.len() + c.args.len() + 2)
        .max()
        .unwrap_or(0);
    let mut s = String::from("Commands (type / for a menu):");
    for c in commands {
        let head = if c.args.is_empty() {
            format!("/{}", c.name)
        } else {
            format!("/{} {}", c.name, c.args)
        };
        s.push_str(&format!("\n  {head:<w$}  {}", c.help));
    }
    s
}

pub enum Read {
    Line(String),
    /// Ctrl-C.
    Interrupted,
    /// Ctrl-D on an empty line, or end of input.
    Eof,
}

/// The menu for the words typed so far. `words` are the finished words before the one being
/// typed (`[]` at the start, `["/model"]` after "/model "). Return no choices for no menu.
pub type Menu<'a> = dyn FnMut(&[&str]) -> Vec<Choice> + 'a;

/// Most menu rows shown at once.
const MAX_ROWS: usize = 8;

#[derive(Default)]
pub struct LineEditor {
    history: Vec<String>,
}

impl LineEditor {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add_history(&mut self, line: &str) {
        if !line.trim().is_empty() && self.history.last().map(String::as_str) != Some(line) {
            self.history.push(line.to_string());
        }
    }

    /// Read one line. `prompt` may contain ANSI color codes.
    pub fn read(&mut self, prompt: &str, menu: &mut Menu) -> Result<Read> {
        if !std::io::stdin().is_terminal() || !std::io::stdout().is_terminal() {
            return plain_read(prompt);
        }
        terminal::enable_raw_mode()?;
        let res = Session::new(prompt, &self.history).run(menu);
        let _ = terminal::disable_raw_mode();
        res
    }
}

fn plain_read(prompt: &str) -> Result<Read> {
    print!("{prompt}");
    std::io::stdout().flush().ok();
    let mut line = String::new();
    if std::io::stdin().lock().read_line(&mut line)? == 0 {
        return Ok(Read::Eof);
    }
    Ok(Read::Line(line.trim_end_matches(['\r', '\n']).to_string()))
}

struct Session<'h> {
    prompt: String,
    prompt_w: usize,
    buf: Vec<char>,
    /// Cursor position in `buf` (chars).
    pos: usize,
    history: &'h [String],
    /// Position while browsing history (`history.len()` = the line being edited).
    hist_pos: usize,
    /// The line being edited, kept while browsing history.
    draft: Vec<char>,
    /// Current menu (already filtered) and the highlighted row.
    choices: Vec<Choice>,
    sel: usize,
    /// First menu row shown (for scrolling).
    top: usize,
    /// Esc closes the menu until the text changes.
    dismissed: bool,
    /// Rows from the first prompt row to where the cursor was left by the last draw.
    cursor_row: usize,
}

impl<'h> Session<'h> {
    fn new(prompt: &str, history: &'h [String]) -> Self {
        Self {
            prompt: prompt.to_string(),
            prompt_w: visible_width(prompt),
            buf: Vec::new(),
            pos: 0,
            history,
            hist_pos: history.len(),
            draft: Vec::new(),
            choices: Vec::new(),
            sel: 0,
            top: 0,
            dismissed: false,
            cursor_row: 0,
        }
    }

    fn run(mut self, menu: &mut Menu) -> Result<Read> {
        let mut out = std::io::stdout();
        self.draw(&mut out)?;
        loop {
            let key = match event::read()? {
                Event::Key(k) if k.kind != KeyEventKind::Release => k,
                Event::Paste(text) => {
                    self.insert_str(&text.replace("\r\n", " ").replace(['\n', '\r'], " "));
                    self.changed(menu);
                    self.draw(&mut out)?;
                    continue;
                }
                Event::Resize(..) => {
                    self.draw(&mut out)?;
                    continue;
                }
                _ => continue,
            };
            match self.key(key, menu) {
                Some(r) => {
                    self.choices.clear();
                    self.draw(&mut out)?;
                    self.finish(&mut out)?;
                    return Ok(r);
                }
                None => self.draw(&mut out)?,
            }
        }
    }

    fn line(&self) -> String {
        self.buf.iter().collect()
    }

    fn menu_open(&self) -> bool {
        !self.choices.is_empty()
    }

    /// Handle a key; `Some` ends the read.
    fn key(&mut self, k: KeyEvent, menu: &mut Menu) -> Option<Read> {
        let ctrl = k.modifiers.contains(KeyModifiers::CONTROL);
        match k.code {
            KeyCode::Char('c') if ctrl => return Some(Read::Interrupted),
            KeyCode::Char('d') if ctrl => {
                if self.buf.is_empty() {
                    return Some(Read::Eof);
                }
                self.delete();
            }
            KeyCode::Char('a') if ctrl => self.pos = 0,
            KeyCode::Char('e') if ctrl => self.pos = self.buf.len(),
            KeyCode::Char('u') if ctrl => {
                self.buf.drain(..self.pos);
                self.pos = 0;
            }
            KeyCode::Char('k') if ctrl => self.buf.truncate(self.pos),
            KeyCode::Char('w') if ctrl => {
                let mut i = self.pos;
                while i > 0 && self.buf[i - 1] == ' ' {
                    i -= 1;
                }
                while i > 0 && self.buf[i - 1] != ' ' {
                    i -= 1;
                }
                self.buf.drain(i..self.pos);
                self.pos = i;
            }
            KeyCode::Char('l') if ctrl => {
                let _ = queue!(
                    std::io::stdout(),
                    terminal::Clear(terminal::ClearType::All),
                    cursor::MoveTo(0, 0)
                );
                self.cursor_row = 0;
                return None;
            }
            KeyCode::Char(c) if !ctrl || k.modifiers.contains(KeyModifiers::ALT) => {
                // AltGr arrives as Ctrl+Alt on Windows.
                self.insert_str(&c.to_string());
            }
            KeyCode::Enter => {
                if self.menu_open() && self.accept_would_change() {
                    let more = self.accept();
                    if more {
                        self.changed(menu);
                        return None;
                    }
                }
                return Some(Read::Line(self.line()));
            }
            KeyCode::Tab => {
                if self.menu_open() {
                    self.accept();
                } else {
                    // Reopen a dismissed menu.
                    self.dismissed = false;
                }
            }
            KeyCode::Esc => {
                if self.menu_open() {
                    self.dismissed = true;
                    self.choices.clear();
                }
                return None;
            }
            KeyCode::Up if self.menu_open() => {
                self.sel = if self.sel == 0 {
                    self.choices.len() - 1
                } else {
                    self.sel - 1
                };
                self.scroll();
                return None;
            }
            KeyCode::Down if self.menu_open() => {
                self.sel = (self.sel + 1) % self.choices.len();
                self.scroll();
                return None;
            }
            KeyCode::Up => {
                self.history_step(-1);
                self.changed(menu);
                return None;
            }
            KeyCode::Down => {
                self.history_step(1);
                self.changed(menu);
                return None;
            }
            KeyCode::Left => {
                self.pos = self.pos.saturating_sub(1);
                return None;
            }
            KeyCode::Right => {
                self.pos = (self.pos + 1).min(self.buf.len());
                return None;
            }
            KeyCode::Home => {
                self.pos = 0;
                return None;
            }
            KeyCode::End => {
                self.pos = self.buf.len();
                return None;
            }
            KeyCode::Backspace => {
                if self.pos > 0 {
                    self.pos -= 1;
                    self.buf.remove(self.pos);
                }
            }
            KeyCode::Delete => self.delete(),
            _ => return None,
        }
        self.changed(menu);
        None
    }

    fn delete(&mut self) {
        if self.pos < self.buf.len() {
            self.buf.remove(self.pos);
        }
    }

    fn insert_str(&mut self, s: &str) {
        for c in s.chars().filter(|c| !c.is_control()) {
            self.buf.insert(self.pos, c);
            self.pos += 1;
        }
    }

    fn history_step(&mut self, dir: i32) {
        if self.history.is_empty() {
            return;
        }
        if self.hist_pos == self.history.len() {
            self.draft = self.buf.clone();
        }
        let next = self.hist_pos as i64 + dir as i64;
        if next < 0 || next > self.history.len() as i64 {
            return;
        }
        self.hist_pos = next as usize;
        self.buf = match self.history.get(self.hist_pos) {
            Some(h) => h.chars().collect(),
            None => self.draft.clone(),
        };
        self.pos = self.buf.len();
        // A recalled line shouldn't pop a menu over itself.
        self.dismissed = true;
    }

    /// Start of the word the cursor is in.
    fn word_start(&self) -> usize {
        let mut i = self.pos;
        while i > 0 && self.buf[i - 1] != ' ' {
            i -= 1;
        }
        i
    }

    /// The text changed: recompute the menu.
    fn changed(&mut self, menu: &mut Menu) {
        let line = self.line();
        let before: String = self.buf[..self.pos].iter().collect();
        if !line.trim_start().starts_with('/') {
            self.dismissed = false;
            self.choices.clear();
            return;
        }
        let prev: Vec<String> = self.choices.iter().map(|c| c.value.clone()).collect();
        if self.dismissed {
            self.choices.clear();
            return;
        }
        let start = self.word_start();
        let word: String = self.buf[start..self.pos].iter().collect();
        let head: String = before[..before.len() - word.len()].to_string();
        let words: Vec<&str> = head.split_whitespace().collect();
        self.choices = filter(menu(&words), &word);
        // Keep the highlight on the same entry while narrowing.
        let cur = prev.get(self.sel).cloned();
        self.sel = cur
            .and_then(|v| self.choices.iter().position(|c| c.value == v))
            .unwrap_or(0);
        self.top = 0;
        self.scroll();
    }

    fn scroll(&mut self) {
        if self.sel < self.top {
            self.top = self.sel;
        } else if self.sel >= self.top + MAX_ROWS {
            self.top = self.sel + 1 - MAX_ROWS;
        }
    }

    fn accept_would_change(&self) -> bool {
        let start = self.word_start();
        let word: String = self.buf[start..self.pos].iter().collect();
        let c = &self.choices[self.sel];
        c.value != word || c.more
    }

    /// Put the highlighted choice in place of the current word. Returns whether more input
    /// follows it.
    fn accept(&mut self) -> bool {
        let c = self.choices[self.sel].clone();
        let start = self.word_start();
        let mut end = self.pos;
        while end < self.buf.len() && self.buf[end] != ' ' {
            end += 1;
        }
        let mut ins: Vec<char> = c.value.chars().collect();
        if c.more && self.buf.get(end) != Some(&' ') {
            ins.push(' ');
        }
        let n = ins.len();
        self.buf.splice(start..end, ins);
        self.pos = start + n;
        if c.more && self.buf.get(self.pos) == Some(&' ') {
            self.pos += 1;
        }
        self.choices.clear();
        c.more
    }

    fn draw(&mut self, out: &mut impl Write) -> Result<()> {
        let cols = (terminal::size().map(|s| s.0).unwrap_or(80) as usize).max(10);
        // Back to the start of the prompt, clear everything below.
        if self.cursor_row > 0 {
            queue!(out, cursor::MoveUp(self.cursor_row as u16))?;
        }
        queue!(
            out,
            cursor::MoveToColumn(0),
            terminal::Clear(terminal::ClearType::FromCursorDown)
        )?;
        let line = self.line();
        write!(out, "{}{}", self.prompt, line)?;
        let total = self.prompt_w + line.width();
        // At an exact multiple of the width the cursor sits past the edge; move it down.
        if total > 0 && total.is_multiple_of(cols) {
            write!(out, "\r\n")?;
        }
        let end_row = total / cols;

        let mut row = end_row;
        if self.menu_open() {
            let shown = &self.choices[self.top..(self.top + MAX_ROWS).min(self.choices.len())];
            let vw = shown.iter().map(|c| c.value.width()).max().unwrap_or(0);
            for (i, c) in shown.iter().enumerate() {
                let selected = self.top + i == self.sel;
                let text = format!(" {:<vw$}  {} ", c.value, c.detail);
                let text = clip(&text, cols - 1);
                let pad = " ".repeat((cols - 1).saturating_sub(text.width()).min(2));
                if selected {
                    write!(out, "\r\n\x1b[7m{text}{pad}\x1b[0m")?;
                } else {
                    let (v, d) = split_at_width(&text, vw + 1);
                    write!(out, "\r\n\x1b[36m{v}\x1b[0m\x1b[2m{d}\x1b[0m")?;
                }
                row += 1;
            }
            let hidden = self.choices.len() - shown.len();
            if hidden > 0 {
                write!(
                    out,
                    "\r\n\x1b[2m {}\x1b[0m",
                    clip(
                        &format!("… {hidden} more (↑/↓ to scroll, type to narrow)"),
                        cols - 1
                    )
                )?;
                row += 1;
            }
        }

        // Put the cursor where it belongs.
        let before: String = self.buf[..self.pos].iter().collect();
        let at = self.prompt_w + before.width();
        let (crow, ccol) = (at / cols, at % cols);
        if row > crow {
            queue!(out, cursor::MoveUp((row - crow) as u16))?;
        }
        queue!(out, cursor::MoveToColumn(ccol as u16))?;
        self.cursor_row = crow;
        out.flush()?;
        Ok(())
    }

    /// Leave the cursor on a fresh line after the input.
    fn finish(&mut self, out: &mut impl Write) -> Result<()> {
        let cols = (terminal::size().map(|s| s.0).unwrap_or(80) as usize).max(10);
        let total = self.prompt_w + self.line().width();
        let end_row = total / cols;
        if end_row > self.cursor_row {
            queue!(out, cursor::MoveDown((end_row - self.cursor_row) as u16))?;
        }
        if !(total > 0 && total.is_multiple_of(cols)) {
            write!(out, "\r\n")?;
        } else {
            queue!(out, cursor::MoveToColumn(0))?;
        }
        out.flush()?;
        Ok(())
    }
}

/// Choices matching `word`: prefix matches first, then other substring matches, case ignored.
fn filter(choices: Vec<Choice>, word: &str) -> Vec<Choice> {
    let w = word.to_lowercase();
    let (mut pre, mut sub) = (Vec::new(), Vec::new());
    for c in choices {
        let v = c.value.to_lowercase();
        if v.starts_with(&w) {
            pre.push(c);
        } else if !w.is_empty() && v.contains(w.trim_start_matches('/')) {
            sub.push(c);
        }
    }
    pre.extend(sub);
    pre
}

/// Width of `s` on screen, ignoring ANSI escape sequences.
fn visible_width(s: &str) -> usize {
    let mut w = 0;
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        if c == '\x1b' {
            for c in chars.by_ref() {
                if c.is_ascii_alphabetic() {
                    break;
                }
            }
        } else {
            w += c.width().unwrap_or(0);
        }
    }
    w
}

/// `s` cut to `max` columns.
fn clip(s: &str, max: usize) -> String {
    let mut out = String::new();
    let mut w = 0;
    for c in s.chars() {
        let cw = c.width().unwrap_or(0);
        if w + cw > max {
            break;
        }
        w += cw;
        out.push(c);
    }
    out
}

/// Split `s` after `at` columns.
fn split_at_width(s: &str, at: usize) -> (&str, &str) {
    let mut w = 0;
    for (i, c) in s.char_indices() {
        if w >= at {
            return (&s[..i], &s[i..]);
        }
        w += c.width().unwrap_or(0);
    }
    (s, "")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn menu(words: &[&str]) -> Vec<Choice> {
        match words {
            [] => command_choices(&[
                Command::new("model", "<id>", "switch model"),
                Command::new("tools", "[on|off]", "toggle tools"),
                Command::new("new", "", "new conversation"),
            ]),
            ["/model"] => vec![Choice::new("phi-3", ""), Choice::new("qwen3-8b", "")],
            ["/tools"] => vec![Choice::new("on", ""), Choice::new("off", "")],
            _ => vec![],
        }
    }

    fn typed(s: &mut Session, text: &str) {
        for c in text.chars() {
            s.key(KeyEvent::from(KeyCode::Char(c)), &mut menu);
        }
    }

    fn press(s: &mut Session, k: KeyCode) -> Option<Read> {
        s.key(KeyEvent::from(k), &mut menu)
    }

    #[test]
    fn slash_opens_and_narrows() {
        let mut s = Session::new("> ", &[]);
        typed(&mut s, "/");
        assert_eq!(s.choices.len(), 3);
        typed(&mut s, "m");
        assert_eq!(s.choices[0].value, "/model");
        assert_eq!(s.choices.len(), 1);
    }

    #[test]
    fn nested_menus() {
        let mut s = Session::new("> ", &[]);
        typed(&mut s, "/mo");
        // Enter on a command with a required argument opens its sub-menu instead of submitting.
        assert!(press(&mut s, KeyCode::Enter).is_none());
        assert_eq!(s.line(), "/model ");
        assert_eq!(s.choices.len(), 2);
        press(&mut s, KeyCode::Down);
        match press(&mut s, KeyCode::Enter) {
            Some(Read::Line(l)) => assert_eq!(l, "/model qwen3-8b"),
            _ => panic!("expected a line"),
        }
    }

    #[test]
    fn optional_argument_submits_bare() {
        let mut s = Session::new("> ", &[]);
        typed(&mut s, "/tools");
        match press(&mut s, KeyCode::Enter) {
            Some(Read::Line(l)) => assert_eq!(l, "/tools"),
            _ => panic!("expected a line"),
        }
        let mut s = Session::new("> ", &[]);
        typed(&mut s, "/tools o");
        press(&mut s, KeyCode::Down);
        assert!(press(&mut s, KeyCode::Tab).is_none());
        assert_eq!(s.line(), "/tools off");
    }

    #[test]
    fn esc_and_plain_text() {
        let mut s = Session::new("> ", &[]);
        typed(&mut s, "hello /x");
        assert!(s.choices.is_empty());
        let mut s = Session::new("> ", &[]);
        typed(&mut s, "/");
        press(&mut s, KeyCode::Esc);
        assert!(s.choices.is_empty());
        match press(&mut s, KeyCode::Enter) {
            Some(Read::Line(l)) => assert_eq!(l, "/"),
            _ => panic!("expected a line"),
        }
    }

    #[test]
    fn widths() {
        assert_eq!(visible_width("\x1b[1;34myou>\x1b[0m "), 5);
        assert_eq!(clip("abcdef", 3), "abc");
        assert_eq!(split_at_width("abcdef", 2), ("ab", "cdef"));
    }
}
