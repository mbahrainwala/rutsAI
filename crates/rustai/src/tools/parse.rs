//! Finding tool calls in model output. Chat templates teach models different formats:
//!
//! * Qwen 2.5/3, Hermes, many fine-tunes: `<tool_call>{"name": …, "arguments": {…}}</tool_call>`
//! * Qwen 3.5+/3.8, Qwen3-Coder: `<tool_call><function=NAME><parameter=K>V</parameter></function></tool_call>`
//! * Mistral: `[TOOL_CALLS][{"name": …, "arguments": {…}}]` (or `[TOOL_CALLS]NAME[ARGS]{…}`)
//! * Phi-4: `<|tool_call|>[{…}]<|/tool_call|>`
//! * Llama 3.x: `<|python_tag|>{…}` or a bare `{"name": …, "parameters": {…}}` reply
//!
//! [`StreamFilter`] hides this markup from the text streamed to the user.

use serde_json::{Map, Value};

/// A parsed call (before an id is assigned).
#[derive(Debug, Clone, PartialEq)]
pub struct Call {
    pub name: String,
    pub arguments: Value,
}

/// Markers that start a tool call anywhere in the output.
const MARKERS: &[&str] = &[
    "<tool_call>",
    "<|tool_call|>",
    "[TOOL_CALLS]",
    "<function=",
    "<|python_tag|>",
    "<tool_calls>",
];

/// Text after the model's reasoning block (`<think>…</think>`), where calls belong.
fn after_thinking(text: &str) -> &str {
    match text.rfind("</think>") {
        Some(i) => &text[i + "</think>".len()..],
        None if text.trim_start().starts_with("<think>") => "", // still thinking: no calls
        None => text,
    }
}

/// Split model output into (visible text before any call, calls).
pub fn extract(text: &str) -> (String, Vec<Call>) {
    let think_len = text.len() - after_thinking(text).len();
    let body = &text[think_len..];
    if let Some((at, _)) = MARKERS
        .iter()
        .filter_map(|m| body.find(m).map(|i| (i, *m)))
        .min_by_key(|(i, _)| *i)
    {
        let calls = parse_marked(&body[at..]);
        if !calls.is_empty() {
            return (text[..think_len + at].trim_end().to_string(), calls);
        }
    }
    // A reply that is nothing but a JSON call (Llama 3.x style), possibly fenced.
    let t = body.trim();
    let t = t
        .strip_prefix("```json")
        .or_else(|| t.strip_prefix("```"))
        .map(|s| s.trim_end_matches("```").trim())
        .unwrap_or(t);
    if t.starts_with('{') || t.starts_with('[') {
        let calls = json_calls(t);
        if !calls.is_empty() {
            return (text[..think_len].trim_end().to_string(), calls);
        }
    }
    (text.to_string(), Vec::new())
}

fn parse_marked(s: &str) -> Vec<Call> {
    let mut calls = Vec::new();
    // <tool_call> blocks (possibly several; the closing tag may be missing at end of output).
    for (open, close) in [
        ("<tool_call>", "</tool_call>"),
        ("<|tool_call|>", "<|/tool_call|>"),
        ("<tool_calls>", "</tool_calls>"),
    ] {
        let mut rest = s;
        while let Some(i) = rest.find(open) {
            let after = &rest[i + open.len()..];
            let (inner, next) = match after.find(close) {
                Some(j) => (&after[..j], &after[j + close.len()..]),
                None => (after, ""),
            };
            calls.extend(block_calls(inner));
            rest = next;
        }
        if !calls.is_empty() {
            return calls;
        }
    }
    if let Some(i) = s.find("[TOOL_CALLS]") {
        let after = s[i + "[TOOL_CALLS]".len()..].trim();
        // Newer Mistral: NAME[ARGS]{json}[TOOL_CALLS]NAME2[ARGS]{…}
        if !after.starts_with('[') && after.contains("[ARGS]") {
            for part in after.split("[TOOL_CALLS]") {
                if let Some((name, args)) = part.split_once("[ARGS]")
                    && let Some(v) = first_json(args)
                {
                    calls.push(Call {
                        name: name.trim().to_string(),
                        arguments: v,
                    });
                }
            }
            return calls;
        }
        return json_calls(after);
    }
    if s.contains("<function=") {
        return xml_calls(s);
    }
    if let Some(i) = s.find("<|python_tag|>") {
        return json_calls(&s[i + "<|python_tag|>".len()..]);
    }
    calls
}

fn block_calls(inner: &str) -> Vec<Call> {
    let t = inner.trim();
    if t.contains("<function=") {
        xml_calls(t)
    } else {
        json_calls(t)
    }
}

/// `<function=NAME><parameter=K>V</parameter>…</function>` (values may span lines).
fn xml_calls(s: &str) -> Vec<Call> {
    let mut calls = Vec::new();
    let mut rest = s;
    while let Some(i) = rest.find("<function=") {
        let after = &rest[i + "<function=".len()..];
        let Some(gt) = after.find('>') else { break };
        let name = after[..gt].trim().trim_matches('"').to_string();
        let body_end = after.find("</function>").unwrap_or(after.len());
        let body = &after[gt + 1..body_end];
        let mut args = Map::new();
        let mut b = body;
        while let Some(p) = b.find("<parameter=") {
            let pa = &b[p + "<parameter=".len()..];
            let Some(pgt) = pa.find('>') else { break };
            let key = pa[..pgt].trim().trim_matches('"').to_string();
            let val_end = pa.find("</parameter>").unwrap_or_else(|| {
                pa[pgt + 1..]
                    .find("<parameter=")
                    .map(|x| x + pgt + 1)
                    .unwrap_or(pa.len())
            });
            let raw = pa[pgt + 1..val_end].trim_matches('\n');
            args.insert(key, xml_value(raw));
            b = &pa[val_end.min(pa.len())..];
        }
        calls.push(Call {
            name,
            arguments: Value::Object(args),
        });
        rest = &after[body_end..];
    }
    calls
}

/// Parameter text → JSON value: numbers, booleans, arrays/objects stay typed; the rest is text.
fn xml_value(raw: &str) -> Value {
    let t = raw.trim();
    if (t.starts_with('{')
        || t.starts_with('[')
        || t == "true"
        || t == "false"
        || t == "null"
        || t.parse::<f64>().is_ok())
        && let Ok(v) = serde_json::from_str::<Value>(t)
    {
        return v;
    }
    Value::String(raw.to_string())
}

/// One call object, an array of them, or several objects one after another.
fn json_calls(s: &str) -> Vec<Call> {
    let mut calls = Vec::new();
    let mut rest = s.trim();
    while !rest.is_empty() {
        let mut de = serde_json::Deserializer::from_str(rest).into_iter::<Value>();
        match de.next() {
            Some(Ok(v)) => {
                let used = de.byte_offset();
                match v {
                    Value::Array(items) => calls.extend(items.iter().filter_map(call_from)),
                    v => calls.extend(call_from(&v)),
                }
                rest = rest[used..]
                    .trim_start_matches(|c: char| c.is_whitespace() || c == ',' || c == ';');
            }
            _ => {
                // Models sometimes double the closing brace or add text; try a repaired parse.
                // A call cut off by the token limit is closed up, so the caller can say so.
                if let Some(v) = first_json(rest).or_else(|| close_truncated(rest)) {
                    calls.extend(call_from(&v));
                }
                break;
            }
        }
    }
    calls
}

/// The first balanced `{…}` in `s`, parsed.
pub(crate) fn first_json(s: &str) -> Option<Value> {
    let start = s.find('{')?;
    let mut depth = 0i32;
    let mut in_str = false;
    let mut esc = false;
    for (i, c) in s[start..].char_indices() {
        if in_str {
            match c {
                _ if esc => esc = false,
                '\\' => esc = true,
                '"' => in_str = false,
                _ => {}
            }
            continue;
        }
        match c {
            '"' => in_str = true,
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    return serde_json::from_str(&s[start..start + i + 1]).ok();
                }
            }
            _ => {}
        }
    }
    None
}

/// JSON cut off part-way (`{"a": {"b": "tex`), closed up and parsed: the open string, arrays
/// and objects are ended. `None` if that still doesn't parse.
pub fn close_truncated(s: &str) -> Option<Value> {
    let start = s.find(['{', '['])?;
    let s = s[start..].trim_end();
    let mut open = Vec::new();
    let mut in_str = false;
    let mut esc = false;
    for c in s.chars() {
        if in_str {
            match c {
                _ if esc => esc = false,
                '\\' => esc = true,
                '"' => in_str = false,
                _ => {}
            }
            continue;
        }
        match c {
            '"' => in_str = true,
            '{' => open.push('}'),
            '[' => open.push(']'),
            '}' | ']' => {
                open.pop();
            }
            _ => {}
        }
    }
    let mut out = s.to_string();
    if esc {
        out.pop(); // a lone trailing backslash
    }
    if in_str {
        out.push('"');
    }
    let t = out.trim_end();
    if let Some(s) = t.strip_suffix(',') {
        out = s.to_string();
    } else if t.ends_with(':') {
        out.push_str("null");
    }
    while let Some(c) = open.pop() {
        out.push(c);
    }
    serde_json::from_str(&out).ok()
}

fn call_from(v: &Value) -> Option<Call> {
    let o = v.as_object()?;
    let f = o.get("function").and_then(Value::as_object).unwrap_or(o);
    let name = f.get("name")?.as_str()?.trim().to_string();
    if name.is_empty() {
        return None;
    }
    let args = f
        .get("arguments")
        .or_else(|| f.get("parameters"))
        .or_else(|| f.get("args"))
        .cloned()
        .unwrap_or(Value::Object(Map::new()));
    let args = match args {
        Value::String(s) => serde_json::from_str(&s).unwrap_or(Value::String(s)),
        v => v,
    };
    Some(Call {
        name,
        arguments: args,
    })
}

/// Streams visible text while holding back anything that may be the start of a tool call.
#[derive(Default)]
pub struct StreamFilter {
    buf: String,
    /// Bytes of `buf` already released.
    sent: usize,
    /// A call marker was seen: everything after it is hidden.
    in_call: bool,
    /// Nothing visible yet (a reply starting with `{` may be a bare JSON call).
    at_start: bool,
    thinking: bool,
}

impl StreamFilter {
    pub fn new() -> Self {
        Self {
            at_start: true,
            ..Default::default()
        }
    }

    /// Feed a chunk; returns text safe to show now.
    pub fn push(&mut self, chunk: &str) -> String {
        self.buf.push_str(chunk);
        if self.in_call {
            return String::new();
        }
        let mut out = String::new();
        // Reasoning blocks stream as-is; markers inside them are not calls.
        loop {
            let pending = &self.buf[self.sent..];
            if self.thinking {
                match pending.find("</think>") {
                    Some(i) => {
                        let end = i + "</think>".len();
                        out.push_str(&pending[..end]);
                        self.sent += end;
                        self.thinking = false;
                        continue;
                    }
                    None => {
                        out.push_str(pending);
                        self.sent = self.buf.len();
                        return out;
                    }
                }
            }
            let first_marker = MARKERS.iter().filter_map(|m| pending.find(m)).min();
            match pending.find("<think>") {
                Some(p) if first_marker.is_none_or(|m| p < m) => {
                    let end = p + "<think>".len();
                    out.push_str(&pending[..end]);
                    self.sent += end;
                    self.thinking = true;
                    self.at_start = false;
                }
                _ => break,
            }
        }
        let pending = &self.buf[self.sent..];
        if self.at_start {
            let t = pending.trim_start();
            if t.is_empty() {
                return out;
            }
            // A reply opening with JSON may be a bare call: decide at the end.
            if t.starts_with('{')
                || t.starts_with("```json")
                || (t.starts_with('[') && !t.starts_with("[TOOL"))
            {
                return out;
            }
            if "```json".starts_with(t) || "[TOOL_CALLS]".starts_with(t) || "<think>".starts_with(t)
            {
                return out;
            }
            self.at_start = false;
        }
        if let Some(i) = MARKERS.iter().filter_map(|m| pending.find(m)).min() {
            self.in_call = true;
            out.push_str(&pending[..i]);
            self.sent += i;
            return out;
        }
        // Hold back a suffix that could grow into a marker (or "<think>").
        let hold = MARKERS
            .iter()
            .chain(std::iter::once(&"<think>"))
            .flat_map(|m| (1..m.len()).filter(move |k| pending.ends_with(&m[..*k])))
            .max()
            .unwrap_or(0);
        let mut cut = pending.len() - hold;
        while !pending.is_char_boundary(cut) {
            cut -= 1;
        }
        out.push_str(&pending[..cut]);
        self.sent += cut;
        out
    }

    /// Whether a call marker was seen (and everything from it on hidden).
    pub fn in_call(&self) -> bool {
        self.in_call
    }

    /// End of output: the held-back text, unless it turned out to be a tool call.
    pub fn finish(&mut self, had_calls: bool) -> String {
        if had_calls || self.in_call {
            return String::new();
        }
        let out = self.buf[self.sent..].to_string();
        self.sent = self.buf.len();
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn c(name: &str, a: Value) -> Call {
        Call {
            name: name.into(),
            arguments: a,
        }
    }

    #[test]
    fn truncated_call_keeps_its_arguments() {
        let (_, calls) = extract(
            "<tool_call>\n{\"name\": \"write_text_file\", \"arguments\": {\"path\": \"Cube.java\", \"content\": \"class Cube {\\n  int x = ",
        );
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].arguments["path"], "Cube.java");
        assert_eq!(
            close_truncated("{\"a\": [1, 2,").unwrap(),
            json!({"a": [1, 2]})
        );
        assert_eq!(close_truncated("{\"a\":").unwrap(), json!({"a": null}));
    }

    #[test]
    fn hermes() {
        let (t, calls) = extract(
            "Let me compute.\n<tool_call>\n{\"name\": \"calculate\", \"arguments\": {\"expression\": \"2+2\"}}\n</tool_call>",
        );
        assert_eq!(t, "Let me compute.");
        assert_eq!(calls, vec![c("calculate", json!({"expression": "2+2"}))]);
        let (_, calls) = extract(
            "<tool_call>{\"name\":\"a\",\"arguments\":{}}</tool_call>\n<tool_call>{\"name\":\"b\",\"arguments\":\"{\\\"x\\\":1}\"}</tool_call>",
        );
        assert_eq!(calls, vec![c("a", json!({})), c("b", json!({"x": 1}))]);
    }

    #[test]
    fn qwen_xml() {
        let out = "<think>need math</think>\n\n<tool_call>\n<function=calculate>\n<parameter=expression>\n2 ^ 10\n</parameter>\n<parameter=precise>\ntrue\n</parameter>\n</function>\n</tool_call>";
        let (t, calls) = extract(out);
        assert_eq!(t, "<think>need math</think>");
        assert_eq!(
            calls,
            vec![c(
                "calculate",
                json!({"expression": "2 ^ 10", "precise": true})
            )]
        );
    }

    #[test]
    fn mistral_phi_llama() {
        assert_eq!(
            extract("[TOOL_CALLS][{\"name\": \"f\", \"arguments\": {\"a\": 1}}]").1,
            vec![c("f", json!({"a": 1}))]
        );
        assert_eq!(
            extract("[TOOL_CALLS]f[ARGS]{\"a\": 1}").1,
            vec![c("f", json!({"a": 1}))]
        );
        assert_eq!(
            extract("<|tool_call|>[{\"name\": \"f\", \"arguments\": {}}]<|/tool_call|>").1,
            vec![c("f", json!({}))]
        );
        assert_eq!(
            extract("{\"name\": \"f\", \"parameters\": {\"q\": \"x\"}}").1,
            vec![c("f", json!({"q": "x"}))]
        );
        assert_eq!(
            extract("```json\n{\"name\": \"f\", \"arguments\": {}}\n```").1,
            vec![c("f", json!({}))]
        );
    }

    #[test]
    fn plain_text_is_not_a_call() {
        let (t, calls) = extract("The JSON {\"name\": \"x\"} is an example.");
        assert!(calls.is_empty());
        assert_eq!(t, "The JSON {\"name\": \"x\"} is an example.");
        assert!(extract("{\"a\": 1}").1.is_empty());
    }

    #[test]
    fn markers_inside_thinking_are_ignored() {
        let (_, calls) = extract("<think>I could use <tool_call> here");
        assert!(calls.is_empty());
    }

    #[test]
    fn filter_hides_calls() {
        let mut f = StreamFilter::new();
        let mut shown = String::new();
        for ch in [
            "Let me ",
            "check.",
            "\n<tool",
            "_call>\n{\"name\"",
            ": \"x\"}",
        ] {
            shown += &f.push(ch);
        }
        shown += &f.finish(true);
        assert_eq!(shown, "Let me check.\n");

        let mut f = StreamFilter::new();
        let mut shown = String::new();
        for ch in ["Use a <", "b> tag and x < y."] {
            shown += &f.push(ch);
        }
        shown += &f.finish(false);
        assert_eq!(shown, "Use a <b> tag and x < y.");

        // Bare JSON reply is held until the end.
        let mut f = StreamFilter::new();
        assert_eq!(f.push("{\"name\": "), "");
        assert_eq!(f.finish(true), "");

        // Thinking is streamed, even if it mentions markers.
        let mut f = StreamFilter::new();
        let s = f.push("<think>maybe <tool_call>?</think>Answer");
        assert_eq!(
            s + &f.finish(false),
            "<think>maybe <tool_call>?</think>Answer"
        );
    }
}
