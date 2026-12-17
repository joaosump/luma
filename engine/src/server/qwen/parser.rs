//! Incremental parser of the model's text into reasoning, answer text and tool calls: a port of Strata's
//! serve/frontend.py `OutputParser` (with `stream_tools`, `recover` and `declared_only` as Strata's chat route runs it).
//!
//! Qwen writes `...reasoning</think>\n\nanswer` (the prompt already opened `<think>\n`) and calls tools as
//! `<tool_call>\n<function=NAME>\n<parameter=P>\nVALUE\n</parameter>\n</function>\n</tool_call>`. A tag split across
//! deltas is held back until it is complete, so clients never see `<tool_` or `</thi`; a call is announced as soon as its
//! name is known and its JSON arguments stream after it. Everything Strata repairs is repaired here the same way:
//! a call inside the reasoning that turns out to be an act (#804), calls written next to the template's form (a bare
//! `<function=`, `<parameter=NAME>` as the opener, JSON inside `<tool_call>`, misspelt or prefixed openers), tool-name
//! aliases, damaged JSON arguments, a quoted `</think>`, a stray second `</think>`. The comments keep Strata's issue
//! numbers so the two can be compared.

use std::collections::{HashMap, HashSet};
use std::sync::LazyLock;

use regex::Regex;
use serde_json::{Map, Value};

use super::pyjson::{self, is_py_space, lstrip, strip};

pub const THINK_END: &str = "</think>";
pub const CALL_START: &str = "<tool_call>";
pub const CALL_END: &str = "</tool_call>";
const PARAM_END: &str = "</parameter>";
const FUNC_START: &str = "<function=";
const FUNC_END: &str = "</function>";
/// #4701: how much text after a closing sequence is looked at before the value is taken as ended there
const CLOSE_LOOKAHEAD_CHARS: usize = 1500;
/// the most of a `<tool_call>` inside the reasoning that is held while waiting for its end (#804)
const RCALL_MAX: usize = 32768;
/// how far before a new delta a prefixed name or a misspelt opener can start
const PREFIX_LOOKBACK: usize = 256;
/// the longest value lenient_json will try
const LENIENT_MAX: usize = 1 << 20;

macro_rules! re {
    ($name:ident, $pat:expr) => {
        static $name: LazyLock<Regex> = LazyLock::new(|| Regex::new($pat).unwrap());
    };
}

// #3441: `<=NAME>`, `<function:NAME>`, `<function =NAME>`, or the bare `<NAME>`
re!(LOOSE_OPEN, r"^<\s*(?:function\s*[=:]\s*|=\s*)?([A-Za-z0-9_.\-]+)\s*>");
re!(LOOSE_PART, r"^<\s*(?:function[ \t]*[=:]?\s*|=\s*)?[A-Za-z0-9_.\-]*\s*\n?\z");
// #5409
re!(PREFIX_SPACED, r"(<function=\s*(?:tools|functions|default_api)[ \t]+)([^<>\s]+)\s*>");
re!(PREFIX_PART, r"<function=\s*(?:tools|functions|default_api)[ \t]+[^<>\s]{0,80}\s*\n?\z");
re!(PREFIX_BARE, r"(?s)(<tool_call>\s*)<function=\s*(tools|functions|default_api)\s*>(.*?)</function>");
re!(PREFIX_BARE_OPEN, r"(?s)<tool_call>\s*<function=\s*(tools|functions|default_api)\s*>");
// #5276
re!(MISSPELT_OPEN, r"<tool-?call>(\s*)<function=(\s*[^<>\s]+\s*)>");
re!(
    MISSPELT_PART,
    r"<tool-?call>\s*<function=[^<>]{0,80}\n?\z|<tool-?call>\s*(?:<(?:f(?:u(?:n(?:c(?:t(?:i(?:o(?:n)?)?)?)?)?)?)?)?)?\n?\z"
);
re!(QUOTED_OPEN, r"<function=[^<>\s]+>\s*(?:<parameter[ \t]*[=:]|</function>)");
re!(JSON_FENCE, r"(?i)^```[ \t]*(?:json)?[ \t]*\r?\n\s*");
re!(CALL_THEN_FUNC, r"^<tool_call>\s*<function=\s*[^<>\s]+\s*>");
re!(FUNC_NAME, r"^<function=(\s*[^<>\s]+\s*)>");
re!(FUNC_PARTIAL, r"^<function=\s*[^<>\s]*\s*\z");
re!(BARE_NAME, r"^\s*[^<>\s]*\s*\z");
re!(PARAM_OPEN, r"^<parameter[ \t]*[=:][ \t]*([^<>\s][^<>\r\n]*?)[ \t]*>");
re!(PARAM_OPEN_ANY, r"<parameter[ \t]*[=:][ \t]*([^<>\s][^<>\r\n]*?)[ \t]*>");
re!(PARAM_OPEN_PART, r"^<parameter[ \t]*(?:[=:][ \t]*[^<>\r\n]*)?\z");
re!(PARAM_NAMES, r"<parameter[ \t]*[=:][ \t]*([^<>\s]+?)[ \t]*>");
re!(CLOSE_SEQ, r"^(?:</function>)?\s*</tool_call>");

fn is_param_open_prefix(s: &str) -> bool {
    !s.is_empty() && ("<parameter".starts_with(s) || PARAM_OPEN_PART.is_match(s))
}

fn chars_over(s: &str, n: usize) -> bool {
    s.len() > n && s.chars().count() > n
}

#[derive(Debug, Clone, PartialEq)]
pub struct ToolCall {
    pub name: String,
    pub arguments: Map<String, Value>,
    pub id: String,
}

fn new_call_id() -> String {
    use std::sync::atomic::{AtomicU64, Ordering};
    static N: AtomicU64 = AtomicU64::new(0);
    let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(0);
    let mut r = crate::server::sample::Rng::new(t ^ N.fetch_add(1, Ordering::Relaxed).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    format!("call_{:016x}{:08x}", r.next_u64(), r.next_u64() as u32)
}

impl ToolCall {
    pub fn new(name: String, arguments: Map<String, Value>) -> Self {
        Self { name, arguments, id: new_call_id() }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum Event {
    Reasoning(String),
    Content(String),
    /// a call announced while it is written: its id and name
    ToolStart { id: String, name: String },
    /// a piece of that call's JSON arguments
    ToolArgs { id: String, text: String },
    /// a whole call (for one announced by ToolStart, the id is the same)
    ToolCall(ToolCall),
}

impl Event {
    fn is_call(&self) -> bool {
        matches!(self, Event::ToolCall(_))
    }
}

/// `_close_verdict`: "end" | "continue" | "hold"
fn close_verdict(after: &str, fin: bool) -> &'static str {
    let Some(m) = CLOSE_SEQ.find(after) else {
        let tail = if let Some(r) = after.strip_prefix(FUNC_END) { lstrip(r) } else { after };
        if !fin && CALL_END.starts_with(tail) {
            return "hold"; // #5040
        }
        return "end";
    };
    let rest = lstrip(&after[m.end()..]);
    if rest.is_empty() {
        return if fin { "end" } else { "hold" };
    }
    if rest.starts_with(CALL_START) {
        return "end";
    }
    if !fin && CALL_START.starts_with(rest) {
        return "hold";
    }
    if rest.contains(CALL_START) {
        return "end";
    }
    if rest.contains(PARAM_END) || rest.contains(CALL_END) || rest.contains(FUNC_END) {
        return "continue";
    }
    if fin || chars_over(rest, CLOSE_LOOKAHEAD_CHARS) {
        return "end";
    }
    "hold"
}

/// `param_end`: where a parameter value in `text` ends; -1: none yet; -2: a candidate whose follower has not arrived.
fn param_end(text: &str, fin: bool, name: Option<&str>, hold: bool) -> isize {
    let mut at = text.find(PARAM_END);
    while let Some(a) = at {
        if QUOTED_OPEN.find_iter(&text[..a]).count() <= text[..a].matches(FUNC_END).count() {
            let after = lstrip(&text[a + PARAM_END.len()..]);
            if let Some(c) = PARAM_OPEN.captures(after) {
                if name.is_none_or(|n| strip(&c[1]) != n) {
                    return a as isize;
                }
            } else if after.starts_with("<parameter") && after.contains('\n') {
                // #6032: a malformed `<parameter=...` opener (missing `>`) still terminates the previous parameter
                return a as isize;
            } else if after.starts_with(FUNC_END) || after.starts_with(CALL_END) {
                let verdict = if hold { close_verdict(after, fin) } else { "end" };
                if verdict == "end" {
                    return a as isize;
                }
                if verdict == "hold" {
                    return -2;
                }
            } else if after.is_empty() || is_param_open_prefix(after) || FUNC_END.starts_with(after) || CALL_END.starts_with(after) {
                return if fin { a as isize } else { -2 };
            }
        }
        at = text[a + 1..].find(PARAM_END).map(|x| x + a + 1);
    }
    -1
}

fn find_from(s: &str, pat: &str, from: usize) -> Option<usize> {
    if from > s.len() {
        return None;
    }
    s[from..].find(pat).map(|x| x + from)
}

/// `call_end`: where a tool call's body ends (the `</tool_call>` after its own `</function>`); -1: not complete yet.
fn call_end(text: &str, fin: bool, hold: bool) -> isize {
    let s = lstrip(text);
    let mut pos = text.len() - s.len();
    let opt = |o: Option<usize>| o.map_or(-1, |x| x as isize);
    if !s.starts_with(FUNC_START) {
        return if !FUNC_START.starts_with(s) { opt(text.find(CALL_END)) } else { -1 };
    }
    let Some(gt) = find_from(text, ">", pos) else { return -1 };
    pos = gt + 1;
    loop {
        let rest = &text[pos..];
        let s = lstrip(rest);
        pos += rest.len() - s.len();
        if let Some(c) = PARAM_OPEN.captures(s) {
            let m = c.get(0).unwrap();
            let pname = strip(&c[1]);
            let val_start = pos + m.end();
            let end = param_end(&text[val_start..], fin, Some(pname), hold);
            if end < 0 {
                return -1;
            }
            pos = val_start + end as usize + PARAM_END.len();
        } else if s.starts_with(FUNC_END) {
            let rest = &text[pos + FUNC_END.len()..];
            let s = lstrip(rest);
            if s.starts_with(CALL_END) {
                return (pos + FUNC_END.len() + rest.len() - s.len()) as isize;
            }
            return if CALL_END.starts_with(s) { -1 } else { opt(find_from(text, CALL_END, pos)) };
        } else if s.is_empty() || is_param_open_prefix(s) || FUNC_END.starts_with(s) {
            return -1;
        } else {
            return opt(find_from(text, CALL_END, pos));
        }
    }
}

/// `function_end`: just past the `</function>` of a `<function=NAME>...` at the start of `text`; -1: not complete.
fn function_end(text: &str) -> isize {
    let s = lstrip(text);
    let mut pos = text.len() - s.len();
    if !s.starts_with(FUNC_START) {
        return -1;
    }
    let Some(gt) = find_from(text, ">", pos) else { return -1 };
    pos = gt + 1;
    loop {
        let rest = &text[pos..];
        let s = lstrip(rest);
        pos += rest.len() - s.len();
        if let Some(c) = PARAM_OPEN.captures(s) {
            let m = c.get(0).unwrap();
            let pname = strip(&c[1]);
            let val_start = pos + m.end();
            let end = param_end(&text[val_start..], false, Some(pname), false);
            if end < 0 {
                return -1;
            }
            pos = val_start + end as usize + PARAM_END.len();
        } else if s.starts_with(FUNC_END) {
            return (pos + FUNC_END.len()) as isize;
        } else {
            return -1;
        }
    }
}

/// `json.loads`
fn json_loads(s: &str) -> Option<Value> {
    serde_json::from_str(s).ok()
}

/// `json_tool_call`: `{"name": N, "arguments": {...}}` of a declared tool -> its call.
fn json_tool_call(body: &str, schemas: &HashMap<String, Value>) -> Option<ToolCall> {
    let mut body = strip(body).to_string();
    if let Some(m) = JSON_FENCE.find(&body) {
        let mut b = pyjson::rstrip(&body[m.end()..]).to_string();
        if b.ends_with("```") {
            b.truncate(b.len() - 3);
        }
        body = b;
    }
    let obj = json_loads(&body)?;
    let o = obj.as_object()?;
    let name = o.get("name")?.as_str()?;
    if !schemas.contains_key(name) {
        return None;
    }
    let mut args = o.get("arguments").or_else(|| o.get("parameters")).cloned().unwrap_or(Value::Object(Map::new()));
    if let Value::String(s) = &args {
        args = json_loads(s)?;
    }
    if args.is_null() {
        args = Value::Object(Map::new());
    }
    match args {
        Value::Object(a) => Some(ToolCall::new(name.to_string(), a)),
        _ => None,
    }
}

/// `_Lenient`: a JSON reader for the slips a model makes inside an array or object argument (#4427).
struct Lenient<'a> {
    s: &'a str,
    i: usize,
}

impl<'a> Lenient<'a> {
    fn peek(&mut self) -> Option<char> {
        while let Some(c) = self.s[self.i..].chars().next() {
            if matches!(c, ' ' | '\t' | '\r' | '\n') {
                self.i += 1;
            } else {
                return Some(c);
            }
        }
        None
    }

    fn string(&mut self) -> Result<String, ()> {
        let q = self.s[self.i..].chars().next().ok_or(())?;
        self.i += q.len_utf8();
        let mut out = String::new();
        let b = self.s;
        while self.i < b.len() {
            let c = b[self.i..].chars().next().unwrap();
            if c == q {
                self.i += 1;
                return Ok(out);
            }
            if c == '\\' {
                self.i += 1;
                let e = b[self.i..].chars().next();
                if e == Some('u') {
                    let hex = b.get(self.i + 1..self.i + 5).unwrap_or("");
                    if hex.len() == 4 && hex.chars().all(|h| h.is_ascii_hexdigit()) {
                        // Python's chr() of a lone surrogate has no Rust char: U+FFFD stands in
                        out.push(char::from_u32(u32::from_str_radix(hex, 16).unwrap()).unwrap_or('\u{fffd}'));
                        self.i += 5;
                        continue;
                    }
                }
                let r = match e {
                    Some('"') => '"',
                    Some('\'') => '\'',
                    Some('\\') => '\\',
                    Some('/') => '/',
                    Some('b') => '\u{8}',
                    Some('f') => '\u{c}',
                    Some('n') => '\n',
                    Some('r') => '\r',
                    Some('t') => '\t',
                    _ => return Err(()),
                };
                out.push(r);
                self.i += 1;
            } else {
                out.push(c);
                self.i += c.len_utf8();
            }
        }
        Err(())
    }

    fn value(&mut self, depth: usize) -> Result<Value, ()> {
        if depth > 64 {
            return Err(());
        }
        match self.peek() {
            Some('{') => return self.obj(depth + 1),
            Some('[') => return self.arr(depth + 1),
            Some('"' | '\'') => return self.string().map(Value::String),
            _ => {}
        }
        let rest = &self.s[self.i..];
        let n: usize = rest.chars().take_while(|c| !is_py_space(*c) && !matches!(c, ',' | ']' | '}' | ':')).map(char::len_utf8).sum();
        if n == 0 {
            return Err(());
        }
        let tok = &rest[..n];
        self.i += n;
        match tok {
            "true" | "True" => Ok(Value::Bool(true)),
            "false" | "False" => Ok(Value::Bool(false)),
            "null" | "None" => Ok(Value::Null),
            _ => json_loads(tok).ok_or(()),
        }
    }

    fn obj(&mut self, depth: usize) -> Result<Value, ()> {
        self.i += 1;
        let mut out = Map::new();
        loop {
            match self.peek() {
                None => return Ok(Value::Object(out)),
                Some('}') => {
                    self.i += 1;
                    return Ok(Value::Object(out));
                }
                Some(',') => {
                    self.i += 1;
                    continue;
                }
                Some('"' | '\'') => {}
                Some(_) => return Err(()),
            }
            let key = self.string()?;
            match self.peek() {
                Some(':') => {
                    self.i += 1;
                    let v = self.value(depth)?;
                    out.insert(key, v);
                }
                None | Some(',' | '}') => {} // a bare string where a member belongs is dropped
                Some(_) => return Err(()),
            }
        }
    }

    fn arr(&mut self, depth: usize) -> Result<Value, ()> {
        self.i += 1;
        let mut out = vec![];
        loop {
            match self.peek() {
                None => return Ok(Value::Array(out)),
                Some(']') => {
                    self.i += 1;
                    return Ok(Value::Array(out));
                }
                Some(',') => {
                    self.i += 1;
                    continue;
                }
                Some(_) => {}
            }
            out.push(self.value(depth)?);
            match self.peek() {
                None | Some(',' | ']') => {}
                Some(_) => return Err(()),
            }
        }
    }
}

/// `lenient_json`: the JSON array or object `text` was meant to be.
fn lenient_json(text: &str) -> Option<Value> {
    let mut t = strip(text).to_string();
    if let Some(m) = JSON_FENCE.find(&t) {
        let mut b = pyjson::rstrip(&t[m.end()..]).to_string();
        if b.ends_with("```") {
            b = pyjson::rstrip(&b[..b.len() - 3]).to_string();
        }
        t = b;
    }
    if !(t.starts_with('[') || t.starts_with('{')) || chars_over(&t, LENIENT_MAX) {
        return None;
    }
    let mut r = Lenient { s: &t, i: 0 };
    let v = r.value(0).ok()?;
    if !t[r.i.min(t.len())..].trim_matches(|c| matches!(c, ']' | '}' | ')' | ' ' | '\t' | '\r' | '\n')).is_empty() {
        return None;
    }
    Some(v)
}

/// `coerce_value`: a non-string parameter's text -> its value by the tool's declared type.
fn coerce_value(value: &str, declared: Option<&Value>, notes: Option<&mut Vec<String>>) -> Value {
    if declared.and_then(Value::as_str) == Some("string") {
        return Value::String(value.into());
    }
    match json_loads(value) {
        None => {
            let ls = lstrip(value);
            let list_with_string = declared.and_then(Value::as_array).is_some_and(|a| a.iter().any(|x| x.as_str() == Some("string")));
            if !(ls.starts_with('[') || ls.starts_with('{') || ls.starts_with('`')) || list_with_string {
                return Value::String(value.into());
            }
            match lenient_json(value) {
                None => Value::String(value.into()),
                Some(v) => {
                    if let Some(n) = notes {
                        n.push(format!("a damaged JSON {} argument was read as written", if v.is_array() { "array" } else { "object" }));
                    }
                    v
                }
            }
        }
        Some(Value::String(s)) if matches!(declared.and_then(Value::as_str), Some("array" | "object")) && (lstrip(&s).starts_with('[') || lstrip(&s).starts_with('{')) => {
            match json_loads(&s) {
                Some(v) => v,
                None => coerce_value(&s, declared, notes),
            }
        }
        Some(v) => v,
    }
}

fn props_of(schema: Option<&Value>) -> Option<&Map<String, Value>> {
    schema.and_then(|s| s.get("parameters")).and_then(|p| p.get("properties")).and_then(Value::as_object)
}

/// `parse_tool_call`: `<function=NAME>\n<parameter=P>\nVALUE\n</parameter>...</function>` -> ToolCall.
fn parse_tool_call(body: &str, schema: Option<&Value>, mut notes: Option<&mut Vec<String>>) -> Option<ToolCall> {
    let body = strip(body);
    if !body.starts_with(FUNC_START) || !body.contains('>') {
        return None;
    }
    let gt = body.find('>').unwrap();
    let name = strip(&body[FUNC_START.len()..gt]).to_string();
    let mut rest = &body[gt + 1..];
    let props = props_of(schema);
    let mut args = Map::new();
    while let Some(c) = PARAM_OPEN_ANY.captures(rest) {
        let m = c.get(0).unwrap();
        let pname = strip(&c[1]).to_string();
        rest = &rest[m.end()..];
        let end = param_end(rest, true, Some(&pname), true);
        let mut value = if end >= 0 { &rest[..end as usize] } else { rest };
        rest = if end >= 0 { &rest[end as usize + PARAM_END.len()..] } else { "" };
        if let Some(v) = value.strip_prefix('\n') {
            value = v;
        }
        if let Some(v) = value.strip_suffix('\n') {
            value = v;
        }
        let declared = props.and_then(|p| p.get(&pname)).and_then(|d| d.get("type"));
        args.insert(pname, coerce_value(value, declared, notes.as_deref_mut()));
    }
    Some(ToolCall::new(name, args))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum State {
    Reasoning,
    Content,
    RCall,
    Call,
    Json,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Scan {
    Name,
    Between,
    Str,
    Raw,
    FunctionDone,
    Done,
}

type Snap = (String, String, usize, bool, bool);

pub struct OutputParser {
    pub state: State,
    pub buf: String,
    lead: bool,
    schemas: HashMap<String, Value>,
    aliases: HashMap<String, String>,
    declared_only: bool,
    deferred: bool,
    /// #3441: `<tool_call>` blocks that opened like a call and were returned as text
    pub unread: usize,
    pub unread_names: Vec<String>,
    /// #804: calls found inside the reasoning, waiting for what follows them
    pending: Vec<(String, Option<ToolCall>)>,
    pub rescued: usize,
    pub notes: Vec<String>,
    after_think: bool,
    pub stray_think: usize,
    pub refused: usize,
    fence: String,
    line: String,
    ticks: usize,
    prev_blank: bool,
    indented: bool,
    bare: bool,
    batch: bool,
    fin: bool,
    held: String,
    sp: usize,
    ss: Scan,
    scall: Option<ToolCall>,
    sfirst: bool,
    sval_started: bool,
    sdeclared: HashMap<String, Option<Value>>,
    spname: String,
    svstart: usize,
}

impl OutputParser {
    /// `tools`: function objects (name, parameters). `declared_only`: with no tools, a call stays text.
    pub fn new(thinking: bool, tools: Option<&[Value]>, declared_only: bool, deferred: bool) -> Self {
        let mut schemas = HashMap::new();
        for t in tools.unwrap_or(&[]) {
            if let Some(n) = t.get("name").and_then(Value::as_str) {
                schemas.insert(n.to_string(), t.clone());
            }
        }
        let mut aliases: HashMap<String, HashSet<String>> = HashMap::new();
        let mut add = |a: String, n: &str| {
            aliases.entry(a).or_default().insert(n.to_string());
        };
        for name in schemas.keys() {
            if let Some((ns, member)) = name.rsplit_once('.') {
                for a in [format!("{ns}__{member}"), format!("{ns}={member}"), format!("{ns}_{member}"), member.to_string()] {
                    add(a, name);
                }
            }
        }
        for name in schemas.keys() {
            if name.contains("__") {
                add(name.replace("__", "_"), name);
                let last = name.rsplit_once("__").unwrap().1;
                if !last.is_empty() {
                    add(last.to_string(), name);
                }
            }
            // #6486: MCP `mcp__server__tool` <-> `server__tool` / `mcp__tool`, and plain `tool` <-> `mcp__tool`
            if let Some(rest) = name.strip_prefix("mcp__") {
                if let Some((_, last)) = rest.rsplit_once("__") {
                    add(rest.to_string(), name);
                    if !last.is_empty() {
                        add(format!("mcp__{last}"), name);
                    }
                }
            } else if !name.is_empty() && !name.contains('.') && !name.contains("__") {
                add(format!("mcp__{name}"), name);
            }
        }
        for name in schemas.keys() {
            if !name.is_empty() {
                for p in ["tools.", "functions.", "default_api."] {
                    add(format!("{p}{name}"), name);
                }
            }
        }
        let aliases = aliases
            .into_iter()
            .filter(|(a, names)| names.len() == 1 && !schemas.contains_key(a))
            .map(|(a, names)| (a, names.into_iter().next().unwrap()))
            .collect();
        Self {
            state: if thinking { State::Reasoning } else { State::Content },
            buf: String::new(),
            lead: false,
            schemas,
            aliases,
            declared_only,
            deferred,
            unread: 0,
            unread_names: vec![],
            pending: vec![],
            rescued: 0,
            notes: vec![],
            after_think: false,
            stray_think: 0,
            refused: 0,
            fence: String::new(),
            line: String::new(),
            ticks: 0,
            prev_blank: false,
            indented: false,
            bare: false,
            batch: false,
            fin: false,
            held: String::new(),
            sp: 0,
            ss: Scan::Name,
            scall: None,
            sfirst: true,
            sval_started: false,
            sdeclared: HashMap::new(),
            spname: String::new(),
            svstart: 0,
        }
    }

    /// Nothing is held back: a clean point to stop the thinking at.
    pub fn clean(&self) -> bool {
        self.buf.is_empty() && self.held.is_empty()
    }

    fn alias(&self, name: &str) -> String {
        self.aliases.get(name).cloned().unwrap_or_else(|| name.to_string())
    }

    fn snap(&self) -> Snap {
        (self.fence.clone(), self.line.clone(), self.ticks, self.prev_blank, self.indented)
    }

    fn restore(&mut self, s: Snap) {
        (self.fence, self.line, self.ticks, self.prev_blank, self.indented) = s;
    }

    fn reset_track(&mut self) {
        self.fence.clear();
        self.line.clear();
        self.ticks = 0;
        self.prev_blank = false;
        self.indented = false;
    }

    /// Follow the text that has gone out: the open code fence, the current line, the backticks of the paragraph.
    fn track(&mut self, text: &str) -> String {
        if !text.contains('\n') {
            self.line.push_str(text);
            return text.to_string();
        }
        let parts: Vec<&str> = text.split('\n').collect();
        let last = parts.len() - 1;
        for (k, part) in parts.into_iter().enumerate() {
            if k < last {
                let line = std::mem::take(&mut self.line) + part;
                let s = lstrip(&line);
                let was_fenced = !self.fence.is_empty();
                if let Some(f0) = self.fence.chars().next() {
                    // #4702: closed only by a run at least as long, of the same character
                    let run = s.len() - s.trim_start_matches(f0).len();
                    if run >= self.fence.len() {
                        self.fence.clear();
                    }
                } else if (s.starts_with("```") || s.starts_with("~~~")) && !s[3..].contains(&s[..3]) {
                    let c = s.chars().next().unwrap();
                    self.fence = c.to_string().repeat(s.len() - s.trim_start_matches(c).len());
                } else if s.is_empty() {
                    self.ticks = 0;
                } else {
                    self.ticks += line.matches('`').count();
                }
                // #4703: an indented code block after a blank line
                if was_fenced || !self.fence.is_empty() {
                    self.prev_blank = false;
                    self.indented = false;
                } else if s.is_empty() {
                    self.prev_blank = true;
                } else if line.starts_with("    ") || line.starts_with('\t') {
                    self.indented = self.prev_blank || self.indented;
                    self.prev_blank = false;
                } else {
                    self.prev_blank = false;
                    self.indented = false;
                }
            } else if !part.is_empty() {
                self.line.push_str(part);
            }
        }
        text.to_string()
    }

    fn in_indented_block(&self) -> bool {
        (self.prev_blank || self.indented) && (self.line.starts_with("    ") || self.line.starts_with('\t'))
    }

    fn opener_ok(&self) -> bool {
        self.fence.is_empty() && strip(&self.line).is_empty() && self.ticks % 2 == 0 && !self.in_indented_block()
    }

    fn in_code(&self) -> bool {
        !self.fence.is_empty() || (self.ticks + self.line.matches('`').count()) % 2 == 1 || self.in_indented_block()
    }

    fn ok_at(&mut self, p: usize) -> bool {
        let s = self.snap();
        let head = self.buf[..p].to_string();
        self.track(&head);
        let ok = self.opener_ok();
        self.restore(s);
        ok
    }

    fn opens_at(&mut self, p: usize) -> bool {
        if self.state == State::Reasoning {
            return self.ok_at(p);
        }
        let s = self.snap();
        let head = self.buf[..p].to_string();
        self.track(&head);
        let ok = !self.in_code();
        self.restore(s);
        ok
    }

    fn callable(&self, name: &str) -> bool {
        if self.schemas.is_empty() {
            return !self.declared_only;
        }
        self.schemas.contains_key(name) || self.aliases.contains_key(name) || self.deferred
    }

    /// #3441: Some(Ok((name, opener length))), Some(Err(())) = "wait", None
    fn loose_open(&self, after: &str) -> Option<Result<(String, usize), ()>> {
        if let Some(c) = LOOSE_OPEN.captures(after) {
            let name = c.get(1).unwrap().as_str();
            return self.callable(name).then(|| Ok((name.to_string(), c.get(0).unwrap().end())));
        }
        if after.contains('>') || after.contains('\n') || !after.starts_with('<') {
            return None;
        }
        if LOOSE_PART.is_match(after) {
            let a1 = &after[1..];
            let bare = strip(strip(a1).trim_start_matches('='));
            if lstrip(a1).starts_with('=') || lstrip(a1).starts_with("function") {
                return Some(Err(()));
            }
            if self.schemas.keys().chain(self.aliases.keys()).any(|k| k.starts_with(bare)) {
                return Some(Err(()));
            }
        }
        None
    }

    /// recover: what a `<tool_call>` followed by `after` opens: "call", "param", "json", "wait" or "text".
    fn follower(&self, after: &str) -> &'static str {
        if after.starts_with(FUNC_START) {
            return "call";
        }
        if let Some(c) = PARAM_OPEN.captures(after) {
            return if self.schemas.contains_key(strip(&c[1])) { "param" } else { "text" };
        }
        if after.starts_with("<parameter") {
            return if is_param_open_prefix(after) { "wait" } else { "text" };
        }
        if after.starts_with('{') {
            return if self.schemas.is_empty() { "text" } else { "json" };
        }
        if after.starts_with("```") || (!after.is_empty() && "```".starts_with(after)) {
            if let Some(m) = JSON_FENCE.find(after) {
                let rest = &after[m.end()..];
                if rest.starts_with('{') {
                    return if self.schemas.is_empty() { "text" } else { "json" };
                }
                return if rest.is_empty() { "wait" } else { "text" };
            }
            return if !after.contains('\n') { "wait" } else { "text" };
        }
        if after.is_empty() || FUNC_START.starts_with(after) || is_param_open_prefix(after) {
            return "wait";
        }
        "text"
    }

    /// recover: the first `<function=` that opens a call without the wrapper -> (position, decided).
    fn bare_opener(&mut self) -> (isize, bool) {
        let mut p = self.buf.find(FUNC_START);
        while let Some(pp) = p {
            if self.ok_at(pp) {
                let gt = find_from(&self.buf, ">", pp);
                let raw_name = &self.buf[pp + FUNC_START.len()..gt.unwrap_or(self.buf.len())];
                let name = self.alias(strip(raw_name));
                if gt.is_none() && BARE_NAME.is_match(raw_name) {
                    return (pp as isize, false);
                }
                if gt.is_some() && self.schemas.contains_key(&name) {
                    return (pp as isize, true);
                }
            }
            p = find_from(&self.buf, FUNC_START, pp + 1);
        }
        (-1, false)
    }

    fn quoted_think_end(&self, i: usize) -> Option<bool> {
        let before = if i > 0 { self.buf[..i].chars().last() } else { self.line.chars().last() };
        let Some(q) = before.filter(|c| matches!(c, '"' | '\'' | '`')) else {
            return Some(false);
        };
        let after = &self.buf[i + THINK_END.len()..];
        let c = after.chars().next()?;
        Some(c == q)
    }

    fn stray_think_at(&self) -> isize {
        let mut k = self.buf.find(THINK_END);
        while let Some(kk) = k {
            let before = &self.buf[..kk];
            let l = match before.rsplit_once('\n') {
                Some((_, tail)) => tail.to_string(),
                None => self.line.clone() + before,
            };
            if strip(&l).is_empty() {
                return kk as isize;
            }
            k = find_from(&self.buf, THINK_END, kk + 1);
        }
        -1
    }

    fn release(&mut self, deliver: bool) -> Vec<Event> {
        let mut out = vec![];
        for (raw, call) in std::mem::take(&mut self.pending) {
            match call {
                Some(c) if deliver => {
                    out.push(Event::ToolCall(c));
                    self.rescued += 1;
                }
                call => {
                    if call.is_some() {
                        self.refused += 1;
                    }
                    if !raw.is_empty() {
                        let t = self.track(&raw);
                        out.push(Event::Reasoning(t));
                    }
                }
            }
        }
        out
    }

    fn reset_scan(&mut self) {
        self.sp = 0;
        self.ss = Scan::Name;
        self.scall = None;
        self.sfirst = true;
        self.sval_started = false;
        self.sdeclared.clear();
        self.spname.clear();
        self.svstart = 0;
    }

    /// `_hold`: byte length of the longest suffix of `text` that is a proper prefix of one of `tags`.
    fn hold(text: &str, tags: &[&str]) -> usize {
        let mut best = 0;
        let size = text.len();
        for tag in tags {
            if tag.len() <= 1 {
                continue;
            }
            let from = size.saturating_sub(tag.len() - 1);
            let first = &tag[..1];
            let mut start = (from..=size).find(|&i| text.is_char_boundary(i)).and_then(|f| find_from(text, first, f));
            while let Some(st) = start {
                if size - st <= best {
                    break;
                }
                if tag.starts_with(&text[st..]) {
                    best = size - st;
                    break;
                }
                start = find_from(text, first, st + 1);
            }
        }
        best
    }

    fn clamp_sp(&mut self) -> usize {
        let mut p = self.sp.min(self.buf.len());
        while p > 0 && !self.buf.is_char_boundary(p) {
            p -= 1;
        }
        self.sp = p;
        p
    }

    fn prefix_floor(&self) -> usize {
        let raw = match self.state {
            State::RCall => CALL_START.len(),
            State::Call => self.sp,
            _ => 0,
        };
        let mut f = raw.min(self.buf.len());
        while f > 0 && !self.buf.is_char_boundary(f) {
            f -= 1;
        }
        f
    }

    /// Advance the streaming view of the call body in self.buf.
    fn scan(&mut self) -> Vec<Event> {
        let mut out = vec![];
        loop {
            let sp = self.clamp_sp();
            let rest = self.buf[sp..].to_string();
            let id = self.scall.as_ref().map(|c| c.id.clone()).unwrap_or_default();
            let args = |s: String, out: &mut Vec<Event>| {
                if !s.is_empty() {
                    out.push(Event::ToolArgs { id: id.clone(), text: s });
                }
            };
            match self.ss {
                Scan::Name => {
                    let Some(a) = rest.find(FUNC_START) else { return out };
                    let Some(b) = find_from(&rest, ">", a + FUNC_START.len()) else { return out };
                    let raw_name = &rest[a + FUNC_START.len()..b];
                    let name = self.alias(strip(raw_name));
                    if raw_name != strip(raw_name) && !self.schemas.contains_key(&name) {
                        return out;
                    }
                    let call = ToolCall::new(name.clone(), Map::new());
                    let props = props_of(self.schemas.get(&name));
                    self.sdeclared = props.map(|p| p.iter().map(|(k, v)| (k.clone(), v.get("type").cloned())).collect()).unwrap_or_default();
                    out.push(Event::ToolStart { id: call.id.clone(), name: name.clone() });
                    out.push(Event::ToolArgs { id: call.id.clone(), text: "{".into() });
                    self.scall = Some(call);
                    self.sp += b + 1;
                    self.ss = Scan::Between;
                }
                Scan::Between => {
                    let stripped = lstrip(&rest);
                    self.sp += rest.len() - stripped.len();
                    if let Some(c) = PARAM_OPEN.captures(stripped) {
                        let m = c.get(0).unwrap();
                        let pname = strip(&c[1]);
                        args(format!("{}{}:", if self.sfirst { "" } else { "," }, pyjson::dumps_str(pname, true)), &mut out);
                        self.sfirst = false;
                        self.sp += m.end();
                        self.spname = pname.to_string();
                        if self.sdeclared.get(pname).and_then(|t| t.as_ref()).and_then(Value::as_str) == Some("string") {
                            args("\"".into(), &mut out);
                            self.ss = Scan::Str;
                            self.sval_started = false;
                        } else {
                            self.ss = Scan::Raw;
                        }
                    } else if stripped.starts_with(FUNC_END) {
                        self.sp += FUNC_END.len();
                        self.ss = Scan::FunctionDone;
                    } else {
                        return out;
                    }
                }
                Scan::Str => {
                    let mut rest = rest.as_str();
                    if !self.sval_started {
                        if rest.is_empty() {
                            return out;
                        }
                        if rest.starts_with('\n') {
                            self.sp += 1;
                            rest = &rest[1..];
                        }
                        self.sval_started = true;
                        self.svstart = self.sp;
                    }
                    let mut sv = self.svstart.min(self.sp).min(self.buf.len());
                    while sv > 0 && !self.buf.is_char_boundary(sv) {
                        sv -= 1;
                    }
                    self.svstart = sv;
                    let mut end = if rest.contains(PARAM_END) { param_end(&self.buf[sv..], self.fin, Some(&self.spname), true) } else { -1 };
                    if end >= 0 {
                        end -= (self.sp - sv) as isize;
                    }
                    if end >= 0 {
                        let mut value = &rest[..end as usize];
                        if let Some(v) = value.strip_suffix('\n') {
                            value = v;
                        }
                        let d = pyjson::dumps_str(value, true);
                        args(format!("{}\"", &d[1..d.len() - 1]), &mut out);
                        self.sp += end as usize + PARAM_END.len();
                        self.ss = Scan::Between;
                        continue;
                    }
                    let mut safe = if end == -2 { rest.find(PARAM_END).unwrap_or(0) } else { rest.len() - Self::hold(rest, &[PARAM_END]) };
                    if safe > 0 && rest.as_bytes()[safe - 1] == b'\n' {
                        safe -= 1;
                    }
                    if safe > 0 {
                        let d = pyjson::dumps_str(&rest[..safe], true);
                        args(d[1..d.len() - 1].to_string(), &mut out);
                        self.sp += safe;
                    }
                    return out;
                }
                Scan::Raw => {
                    let end = param_end(&rest, self.fin, Some(&self.spname), true);
                    if end < 0 {
                        return out;
                    }
                    let mut value = &rest[..end as usize];
                    if let Some(v) = value.strip_prefix('\n') {
                        value = v;
                    }
                    if let Some(v) = value.strip_suffix('\n') {
                        value = v;
                    }
                    let declared = self.sdeclared.get(&self.spname).cloned().flatten();
                    let v = coerce_value(value, declared.as_ref(), None);
                    args(pyjson::dumps(&v, false), &mut out);
                    self.sp += end as usize + PARAM_END.len();
                    self.ss = Scan::Between;
                }
                Scan::FunctionDone | Scan::Done => return out,
            }
        }
    }

    /// Close streamed JSON only after its call boundary has been confirmed.
    fn close_scan(&mut self) -> Vec<Event> {
        let Some(call) = &self.scall else { return vec![] };
        if self.ss == Scan::Done {
            return vec![];
        }
        let call_id = call.id.clone();
        let mut tail = String::new();
        if self.ss == Scan::Str {
            tail.push('"');
        } else if self.ss == Scan::Raw {
            let sp = self.clamp_sp();
            tail.push_str(&pyjson::dumps_str(self.buf[sp..].trim_matches('\n'), true));
        }
        tail.push('}');
        let ev = Event::ToolArgs { id: call_id, text: tail };
        self.ss = Scan::Done;
        vec![ev]
    }

    /// Byte index `chars` characters before `end` in self.buf (0 when there are fewer).
    fn back_chars(&self, end: usize, chars: usize) -> usize {
        let mut end = end.min(self.buf.len());
        while !self.buf.is_char_boundary(end) {
            end -= 1;
        }
        if chars == 0 {
            return end;
        }
        self.buf[..end].char_indices().rev().nth(chars - 1).map_or(0, |(i, _)| i)
    }

    /// #5409: `<function=tools NAME>` is the call NAME; `<function=tools>` the one declared tool that takes the call's
    /// parameters. Returns the tail of a call still arriving (held back until the next delta).
    fn prefixed(&mut self, fresh: usize) -> String {
        let floor = self.prefix_floor();
        let mut held = self.opener(fresh, floor);
        let floor = self.prefix_floor();
        let start = self.back_chars(self.buf.len() - fresh.min(self.buf.len()), PREFIX_LOOKBACK).max(floor);
        let orig = self.buf[start..].to_string();
        let mut buf = orig.clone();
        if buf.contains(FUNC_START) {
            buf = PREFIX_SPACED
                .replace_all(&buf, |c: &regex::Captures| {
                    let name = strip(&c[2]);
                    if self.schemas.contains_key(name) { format!("<function={name}>") } else { c[0].to_string() }
                })
                .into_owned();
            if let Some(m) = PREFIX_PART.find(&buf) {
                if held.is_empty() {
                    held = buf[m.start()..].to_string();
                    buf.truncate(m.start());
                }
            }
            buf = PREFIX_BARE
                .replace_all(&buf, |c: &regex::Captures| {
                    let body = &c[3];
                    let names: Vec<String> = PARAM_NAMES.captures_iter(body).map(|m| m[1].to_string()).collect();
                    let tool = if self.schemas.contains_key(&c[2]) { None } else { self.tool_by_params(&names) };
                    match tool {
                        Some(t) => format!("{}<function={t}>{body}</function>", &c[1]),
                        None => c[0].to_string(),
                    }
                })
                .into_owned();
            // `(?!.*</function>)`: the first opener with no `</function>` after it
            let mut found = None;
            for c in PREFIX_BARE_OPEN.captures_iter(&buf) {
                let m = c.get(0).unwrap();
                if !buf[m.end()..].contains(FUNC_END) {
                    found = Some((m.start(), c[1].to_string()));
                    break;
                }
            }
            if let Some((s, g1)) = found {
                if !self.schemas.contains_key(&g1) && held.is_empty() && !chars_over(&buf[s..], RCALL_MAX) {
                    held = buf[s..].to_string();
                    buf.truncate(s);
                }
            }
            if buf != orig {
                self.buf.truncate(start);
                self.buf.push_str(&buf);
            }
        }
        held
    }

    /// #5276: `<toolcall>` / `<tool-call>` then `<function=NAME>` of a declared tool is `<tool_call>`.
    fn opener(&mut self, fresh: usize, floor: usize) -> String {
        let start = self.back_chars(self.buf.len() - fresh.min(self.buf.len()), PREFIX_LOOKBACK).max(floor);
        if !self.buf[start..].contains("<tool") {
            return String::new();
        }
        let buf = self.buf.clone();
        let mut pos = start;
        let mut out = String::new();
        let mut any = false;
        let matches: Vec<(usize, usize, String, String)> =
            MISSPELT_OPEN.captures_iter(&buf[start..]).map(|c| (c.get(0).unwrap().start() + start, c.get(0).unwrap().end() + start, c[1].to_string(), c[2].to_string())).collect();
        for (ms, me, g1, g2) in matches {
            let name = self.alias(strip(&g2));
            if self.schemas.contains_key(&name) && self.opens_at(ms) {
                out.push_str(&buf[pos..ms]);
                out.push_str(CALL_START);
                out.push_str(&g1);
                out.push_str(FUNC_START);
                out.push_str(&g2);
                out.push('>');
                pos = me;
                any = true;
            }
        }
        let mut buf = if any { buf[..start].to_string() + &out + &buf[pos..] } else { buf };
        let start = start.min(buf.len());
        let mut tail = MISSPELT_PART.find(&buf[start..]).map(|m| buf[start + m.start()..].to_string()).unwrap_or_default();
        if tail.is_empty() {
            // the opener itself still arriving: a prefix of `<toolcall>` (never crossing `floor`)
            let suffix = &buf[start..];
            let nchars = suffix.chars().count();
            for k in (6..=nchars.min(11)).rev() {
                let i = suffix.char_indices().rev().nth(k - 1).map_or(0, |(i, _)| i);
                let t = &suffix[i..];
                if ["<toolcall>", "<tool-call>"].iter().any(|w| w.starts_with(t)) && t != "<tool_" {
                    tail = t.to_string();
                    break;
                }
            }
        }
        let mut held = String::new();
        if !tail.is_empty() {
            held = tail.clone();
            buf.truncate(buf.len() - tail.len());
        }
        self.buf = buf;
        held
    }

    fn tool_by_params(&self, names: &[String]) -> Option<String> {
        let mut found = vec![];
        for (tname, schema) in &self.schemas {
            let params = schema.get("parameters");
            let props = params.and_then(|p| p.get("properties")).and_then(Value::as_object);
            let required: Vec<&str> = params.and_then(|p| p.get("required")).and_then(Value::as_array).map(|r| r.iter().filter_map(Value::as_str).collect()).unwrap_or_default();
            if !names.is_empty() && names.iter().all(|n| props.is_some_and(|p| p.contains_key(n))) && required.iter().all(|r| names.iter().any(|n| n == r)) {
                found.push(tname.clone());
            }
        }
        if found.len() == 1 { found.pop() } else { None }
    }

    pub fn feed(&mut self, delta: &str) -> Vec<Event> {
        let mut delta = delta.to_string();
        if !self.held.is_empty() {
            delta = std::mem::take(&mut self.held) + &delta;
        }
        self.buf.push_str(&delta);
        if !self.schemas.is_empty() && !delta.is_empty() && !(self.state == State::Call && matches!(self.ss, Scan::Str | Scan::Raw)) {
            self.held = self.prefixed(delta.len());
        }
        self.feed_inner()
    }

    fn content(&mut self, text: &str, out: &mut Vec<Event>) {
        let t = self.track(text);
        out.push(Event::Content(t));
    }

    fn reasoning(&mut self, text: &str, out: &mut Vec<Event>) {
        let t = self.track(text);
        out.push(Event::Reasoning(t));
    }

    /// The content before position `i` minus the newlines right before it; the rest stays in buf.
    fn flush_before(&mut self, i: usize, out: &mut Vec<Event>) {
        let mut j = i;
        while j > 0 && self.buf.as_bytes()[j - 1] == b'\n' {
            j -= 1;
        }
        if j > 0 {
            let head = self.buf[..j].to_string();
            self.content(&head, out);
            self.buf.drain(..j);
        }
    }

    fn feed_inner(&mut self) -> Vec<Event> {
        let mut out: Vec<Event> = vec![];
        loop {
            match self.state {
                State::RCall => {
                    // #804: a `<tool_call>` inside the reasoning, held whole until it ends
                    let Some(body) = self.buf.strip_prefix(CALL_START).map(str::to_string) else {
                        return out;
                    };
                    let mut end = call_end(&body, false, false);
                    let think = body.find(THINK_END);
                    let mut drop = CALL_END.len();
                    let f = function_end(&body);
                    if f >= 0 && (end < 0 || f < end) && CALL_THEN_FUNC.is_match(lstrip(&body[f as usize..])) {
                        end = f;
                        drop = 0;
                    }
                    if end >= 0 && think.is_none_or(|t| t as isize >= end) {
                        let end = end as usize;
                        let mut call = None;
                        let head = strip(&body[..end]);
                        let name = head.get(FUNC_START.len()..).unwrap_or("").split('>').next().unwrap_or("");
                        let name = self.alias(strip(name));
                        if self.callable(&name) {
                            let schema = self.schemas.get(&name).cloned();
                            let mut notes = std::mem::take(&mut self.notes);
                            call = parse_tool_call(&body[..end], schema.as_ref(), Some(&mut notes)).map(|mut c| {
                                c.name = name.clone();
                                c
                            });
                            self.notes = notes;
                        }
                        let raw = self.buf[..CALL_START.len() + end + drop].to_string();
                        if call.is_some() || !self.pending.is_empty() {
                            self.pending.push((raw, call));
                        } else {
                            self.reasoning(&raw, &mut out);
                        }
                        self.buf = body[end + drop..].to_string();
                        self.state = State::Reasoning;
                    } else if let Some(t) = think {
                        // the thinking ended inside it: it never was a call
                        out.extend(self.release(false));
                        let head = self.buf[..CALL_START.len() + t].to_string();
                        self.reasoning(&head, &mut out);
                        self.buf = body[t..].to_string();
                        self.state = State::Reasoning;
                    } else if chars_over(&body, RCALL_MAX) {
                        out.extend(self.release(false));
                        let all = std::mem::take(&mut self.buf);
                        self.reasoning(&all, &mut out);
                        self.state = State::Reasoning;
                    } else {
                        return out;
                    }
                }
                State::Reasoning => {
                    if !self.pending.is_empty() {
                        let stripped_len = lstrip(&self.buf).len();
                        if stripped_len < self.buf.len() {
                            let ws = self.buf[..self.buf.len() - stripped_len].to_string();
                            self.pending.last_mut().unwrap().0.push_str(&ws);
                            self.buf.drain(..ws.len());
                        }
                        if self.buf.is_empty() {
                            return out;
                        }
                        if self.buf.starts_with(CALL_START) {
                            self.state = State::RCall;
                        } else if self.buf.starts_with(THINK_END) {
                            out.extend(self.release(true));
                        } else if CALL_START.starts_with(self.buf.as_str()) || THINK_END.starts_with(self.buf.as_str()) {
                            return out;
                        } else {
                            out.extend(self.release(false));
                        }
                        continue;
                    }
                    let i = self.buf.find(THINK_END);
                    let tool = if self.schemas.is_empty() { None } else { self.buf.find(CALL_START) };
                    if let Some(tool) = tool.filter(|&t| i.is_none_or(|i| t < i)) {
                        if tool > 0 {
                            let head = self.buf[..tool].to_string();
                            self.reasoning(&head, &mut out);
                        }
                        if self.opener_ok() {
                            self.buf.drain(..tool);
                            self.state = State::RCall;
                        } else {
                            // mid-sentence, in a fence or in inline code: a quote
                            self.reasoning(CALL_START, &mut out);
                            self.buf.drain(..tool + CALL_START.len());
                        }
                        continue;
                    }
                    let Some(i) = i else {
                        let tags: &[&str] = if self.schemas.is_empty() { &[THINK_END] } else { &[THINK_END, CALL_START] };
                        let keep = Self::hold(&self.buf, tags);
                        if self.buf.len() > keep {
                            let head = self.buf[..self.buf.len() - keep].to_string();
                            self.reasoning(&head, &mut out);
                            self.buf.drain(..head.len());
                        }
                        return out;
                    };
                    match self.quoted_think_end(i) {
                        None => {
                            // held like a partial tag until the character after it is here
                            if i > 0 {
                                let head = self.buf[..i].to_string();
                                self.reasoning(&head, &mut out);
                                self.buf.drain(..i);
                            }
                            return out;
                        }
                        Some(true) => {
                            // #537: a quoted `</think>` is reasoning text
                            let head = self.buf[..i + THINK_END.len()].to_string();
                            self.reasoning(&head, &mut out);
                            self.buf.drain(..head.len());
                            continue;
                        }
                        Some(false) => {}
                    }
                    if i > 0 {
                        let head = self.buf[..i].to_string();
                        self.reasoning(&head, &mut out);
                    }
                    self.buf.drain(..i + THINK_END.len());
                    self.state = State::Content;
                    self.lead = true;
                    self.after_think = true;
                    self.reset_track();
                }
                State::Content => {
                    if self.lead {
                        // newlines right after </think> or a call
                        let stripped = self.buf.trim_start_matches('\n');
                        if stripped.is_empty() {
                            self.buf.clear();
                            return out;
                        }
                        self.buf = stripped.to_string();
                        self.lead = false;
                    }
                    let i = self.buf.find(CALL_START);
                    let stray = if self.after_think { self.stray_think_at() } else { -1 };
                    if stray >= 0 && i.is_none_or(|i| (stray as usize) < i) {
                        // #4077: a second `</think>` at the start of a line: dropped, the text after it starts over
                        let stray = stray as usize;
                        if stray > 0 {
                            let head = self.buf[..stray].to_string();
                            self.content(&head, &mut out);
                        }
                        self.buf.drain(..stray + THINK_END.len());
                        self.reset_track();
                        self.lead = true;
                        self.stray_think += 1;
                        continue;
                    }
                    let (b, decided) = if !self.schemas.is_empty() { self.bare_opener() } else { (-1, false) };
                    if b >= 0 && i.is_none_or(|i| (b as usize) < i) {
                        // recover: <function=NAME> alone at the start of a line - the call without its <tool_call>
                        let b = b as usize;
                        let mut j = b;
                        while j > 0 && self.buf.as_bytes()[j - 1] == b'\n' {
                            j -= 1;
                        }
                        if j > 0 && !strip(&self.buf[..j]).is_empty() {
                            let head = self.buf[..j].to_string();
                            self.content(&head, &mut out);
                        }
                        if !decided {
                            self.buf.drain(..j);
                            return out;
                        }
                        self.buf.drain(..b);
                        self.state = State::Call;
                        self.bare = true;
                        continue;
                    }
                    let Some(i) = i else {
                        // hold a partial tag and the newlines before it
                        let tags: &[&str] = if self.after_think { &[CALL_START, THINK_END] } else { &[CALL_START] };
                        let mut j = self.buf.len() - Self::hold(&self.buf, tags);
                        if !self.schemas.is_empty() {
                            let k = self.buf.rfind('\n').map_or(0, |x| x + 1);
                            let tail = &self.buf[k..];
                            if !tail.is_empty() && FUNC_START.starts_with(tail) && self.ok_at(k) {
                                j = j.min(k);
                            }
                        }
                        while j > 0 && self.buf.as_bytes()[j - 1] == b'\n' {
                            j -= 1;
                        }
                        if j > 0 {
                            let head = self.buf[..j].to_string();
                            self.content(&head, &mut out);
                            self.buf.drain(..j);
                        }
                        return out;
                    };
                    // #1058: an opener inside a code fence or inline code is text
                    let s = self.snap();
                    let head = self.buf[..i].to_string();
                    self.track(&head);
                    let in_code = self.in_code();
                    self.restore(s);
                    if in_code {
                        let head = self.buf[..i + CALL_START.len()].to_string();
                        self.content(&head, &mut out);
                        self.buf.drain(..head.len());
                        continue;
                    }
                    let mut after = lstrip(&self.buf[i + CALL_START.len()..]).to_string();
                    if !self.schemas.is_empty() && !after.starts_with(FUNC_START) {
                        match self.loose_open(&after) {
                            Some(Err(())) => {
                                self.flush_before(i, &mut out);
                                return out;
                            }
                            Some(Ok((name, len))) => {
                                // #3441: `<=NAME>` etc. is `<function=NAME>`
                                let at = self.buf.len() - after.len();
                                self.buf = format!("{}{FUNC_START}{name}>{}", &self.buf[..at], &after[len..]);
                                continue;
                            }
                            None => {}
                        }
                    }
                    let kind = self.follower(&after);
                    if kind == "param" || kind == "json" {
                        if i > 0 && !strip(&self.buf[..i]).is_empty() {
                            let head = self.buf[..i].trim_end_matches('\n').to_string();
                            self.content(&head, &mut out);
                        }
                        let mut rest = self.buf[i + CALL_START.len()..].to_string();
                        if kind == "param" {
                            // <parameter=NAME> as the opener: the call's <function=NAME>
                            let at = rest.len() - after.len();
                            if let Some(c) = PARAM_OPEN.captures(&after) {
                                let m = c.get(0).unwrap();
                                rest = format!("{}{FUNC_START}{}>{}", &rest[..at], strip(&c[1]), &after[m.end()..]);
                            }
                        }
                        self.buf = rest;
                        self.state = if kind == "param" { State::Call } else { State::Json };
                        continue;
                    }
                    if kind == "wait" {
                        after.clear();
                    }
                    let mut is_call = FUNC_NAME.captures(&after).map(|c| c[1].to_string());
                    if let Some(raw_name) = &is_call {
                        let name = self.alias(strip(raw_name));
                        if raw_name.as_str() != strip(raw_name) && !self.schemas.contains_key(&name) {
                            is_call = None; // only declared names gain whitespace normalization
                        }
                    }
                    let is_partial = FUNC_START.starts_with(after.as_str()) || FUNC_PARTIAL.is_match(&after);
                    if is_call.is_none() && !is_partial {
                        let head = self.buf[..i + CALL_START.len()].to_string();
                        self.content(&head, &mut out);
                        self.buf.drain(..head.len());
                        continue;
                    }
                    if is_call.is_none() {
                        self.flush_before(i, &mut out);
                        return out;
                    }
                    if !self.schemas.is_empty() || self.declared_only {
                        // #3075: a call counts only for a declared tool; the name must be complete to tell
                        let gt = after.find('>');
                        let nl = after.find('\n');
                        if gt.is_none() && nl.is_none() {
                            self.flush_before(i, &mut out);
                            return out;
                        }
                        if let Some(gt) = gt {
                            let nm = strip(&after[FUNC_START.len()..gt]);
                            if nl.is_none_or(|nl| gt < nl) && !self.callable(nm) {
                                self.unread += 1;
                                if self.unread_names.len() < 5 {
                                    self.unread_names.push(nm.chars().take(80).collect());
                                }
                                let head = self.buf[..i + CALL_START.len()].to_string();
                                self.content(&head, &mut out);
                                self.buf.drain(..head.len());
                                continue;
                            }
                        }
                    }
                    if i > 0 && !strip(&self.buf[..i]).is_empty() {
                        let head = self.buf[..i].trim_end_matches('\n').to_string();
                        self.content(&head, &mut out);
                    }
                    self.buf.drain(..i + CALL_START.len());
                    self.state = State::Call;
                }
                State::Json => {
                    // recover: `{"name": ..., "arguments": {...}}` inside the wrapper, once its </tool_call> is here
                    let Some(i) = self.buf.find(CALL_END) else { return out };
                    let call = json_tool_call(strip(&self.buf[..i]), &self.schemas);
                    let ok = call.is_some();
                    match call {
                        None => {
                            let t = format!("{CALL_START}{}", &self.buf[..i + CALL_END.len()]);
                            self.content(&t, &mut out);
                        }
                        Some(c) => out.push(Event::ToolCall(c)),
                    }
                    self.buf.drain(..i + CALL_END.len());
                    self.state = State::Content;
                    self.lead = ok;
                }
                State::Call => {
                    let mut drop: Option<usize> = None;
                    let mut i: isize;
                    if self.bare {
                        // no wrapper: the call ends at its </function>; a stray </tool_call> after it is dropped
                        i = function_end(&self.buf);
                        if i >= 0 {
                            let rest = &self.buf[i as usize..];
                            let after = lstrip(rest);
                            if after.starts_with(CALL_END) {
                                drop = Some(rest.len() - after.len() + CALL_END.len());
                            } else if !after.is_empty() && !CALL_END.starts_with(after) {
                                drop = Some(0);
                            }
                        }
                    } else {
                        i = call_end(&self.buf, self.fin, true);
                        if i >= 0 {
                            drop = Some(CALL_END.len());
                        }
                        // only a following call opener confirms an omitted wrapper closer
                        let f = function_end(&self.buf);
                        let mut nxt = if f >= 0 { lstrip(&self.buf[f as usize..]).to_string() } else { String::new() };
                        if CALL_THEN_FUNC.is_match(&nxt) {
                            i = f;
                            drop = Some(0);
                        }
                        // a batch in one wrapper: the next call follows </function>
                        if nxt.starts_with("<parameter") && self.follower(&nxt) == "param" {
                            let at = self.buf.len() - nxt.len();
                            if let Some(c) = PARAM_OPEN.captures(&nxt) {
                                let m = c.get(0).unwrap();
                                self.buf = format!("{}{FUNC_START}{}>{}", &self.buf[..at], strip(&c[1]), &nxt[m.end()..]);
                                nxt = self.buf[at..].to_string();
                            }
                        }
                        if nxt.starts_with(FUNC_START) {
                            i = f;
                            drop = Some(0);
                            self.batch = true;
                        }
                    }
                    if i >= 0 {
                        let whole = std::mem::replace(&mut self.buf, String::new());
                        self.buf = whole[..i as usize].to_string();
                        let fin = std::mem::replace(&mut self.fin, true); // #5040
                        out.extend(self.scan());
                        out.extend(self.close_scan());
                        self.buf = whole;
                        self.fin = fin;
                    } else {
                        out.extend(self.scan());
                    }
                    let (Some(drop), true) = (drop, i >= 0) else { return out };
                    let i = i as usize;
                    let body = self.buf[..i].to_string();
                    self.buf.drain(..i + drop);
                    let batch = std::mem::replace(&mut self.batch, false);
                    out.extend(self.finish_call(&body));
                    if batch && out.last().is_some_and(Event::is_call) {
                        self.state = State::Call;
                        self.lead = false;
                    }
                }
            }
        }
    }

    /// End of generation: flush whatever is held. `natural`: the turn ended on its stop token (calls waiting from the
    /// reasoning become calls only then; a turn cut by max tokens keeps them as reasoning text, #1058).
    pub fn finish(&mut self, natural: bool) -> Vec<Event> {
        let mut out = vec![];
        if !self.held.is_empty() {
            let h = std::mem::take(&mut self.held);
            self.buf.push_str(&h);
        }
        if !self.buf.is_empty() && matches!(self.state, State::Call | State::RCall) {
            self.fin = true; // #4701
            out.extend(self.feed(""));
        }
        if self.state == State::RCall && natural {
            // #4427: a call in the reasoning whose `</function>` is the end of the output
            if let Some(body) = self.buf.strip_prefix(CALL_START).map(str::to_string) {
                let f = function_end(&body);
                let name = if f >= 0 { strip(lstrip(&body).get(FUNC_START.len()..).unwrap_or("").split('>').next().unwrap_or("")).to_string() } else { String::new() };
                let name = self.alias(&name);
                if f >= 0 && strip(&body[f as usize..]).is_empty() && self.callable(&name) {
                    let schema = self.schemas.get(&name).cloned();
                    let mut notes = std::mem::take(&mut self.notes);
                    let call = parse_tool_call(&body[..f as usize], schema.as_ref(), Some(&mut notes));
                    self.notes = notes;
                    if let Some(mut c) = call {
                        c.name = name;
                        let raw = std::mem::take(&mut self.buf);
                        self.pending.push((raw, Some(c)));
                        self.state = State::Reasoning;
                    }
                }
            }
        }
        if !self.pending.is_empty() {
            let deliver = natural && self.state == State::Reasoning && self.buf.is_empty();
            out.extend(self.release(deliver));
        }
        if self.state == State::Call && self.bare && function_end(&self.buf) >= 0 {
            // recover: a bare call is whole at its </function>
            let i = function_end(&self.buf) as usize;
            let body = self.buf[..i].to_string();
            let rest = strip(&self.buf[i..]).to_string();
            self.buf.clear();
            out.extend(self.finish_call(&body));
            if !rest.is_empty() && !CALL_END.starts_with(rest.as_str()) {
                self.content(&rest, &mut out);
            }
            return out;
        }
        if self.state == State::Call && self.scall.is_some() {
            out.extend(self.scan()); // the output ended inside a call that was already announced
            let sp = self.clamp_sp();
            if self.ss == Scan::FunctionDone && strip(&self.buf[sp..]).is_empty() && natural {
                out.extend(self.close_scan());
                let sc = self.scall.clone().unwrap();
                let mut notes = std::mem::take(&mut self.notes);
                let call = match parse_tool_call(&self.buf, self.schemas.get(&sc.name), Some(&mut notes)) {
                    Some(mut c) => {
                        c.name = sc.name.clone();
                        c.id = sc.id.clone();
                        c
                    }
                    None => sc,
                };
                self.notes = notes;
                out.push(Event::ToolCall(call));
            } else if self.ss == Scan::FunctionDone {
                let t = format!("{CALL_START}{}", self.buf);
                self.content(&t, &mut out);
            }
            self.buf.clear();
            self.reset_scan();
            return out;
        }
        if self.state == State::Reasoning && self.buf == THINK_END {
            // the output ends on a held `</think>`: its end
            self.buf.clear();
            self.state = State::Content;
        }
        if !self.buf.is_empty() {
            // an unfinished call inside the reasoning (#804) is reasoning text, never a call
            let text = if matches!(self.state, State::Call | State::Json) && !self.bare { format!("{CALL_START}{}", self.buf) } else { self.buf.clone() };
            out.push(match self.state {
                State::Reasoning | State::RCall => Event::Reasoning(text),
                _ => Event::Content(text),
            });
            self.buf.clear();
        }
        out
    }

    /// A whole call body in the template's form -> its tool_call event; one that does not parse is the text it is.
    fn finish_call(&mut self, body: &str) -> Vec<Event> {
        let raw_name = strip(body).get(FUNC_START.len()..).unwrap_or("").split('>').next().unwrap_or("").to_string();
        let name = self.alias(strip(&raw_name));
        let bare = std::mem::replace(&mut self.bare, false);
        let parsed = if raw_name != strip(&raw_name) && !self.schemas.contains_key(&name) {
            None // whitespace tool name is not declared
        } else {
            let schema = self.schemas.get(&name).cloned();
            let mut notes = std::mem::take(&mut self.notes);
            let c = parse_tool_call(body, schema.as_ref(), Some(&mut notes));
            self.notes = notes;
            c
        };
        let Some(mut call) = parsed else {
            self.reset_scan();
            self.state = State::Content;
            let t = if bare { body.to_string() } else { format!("{CALL_START}{body}{CALL_END}") };
            let t = self.track(&t);
            return vec![Event::Content(t)];
        };
        call.name = name;
        if let Some(sc) = &self.scall {
            call.id = sc.id.clone();
        }
        self.reset_scan();
        self.state = State::Content;
        self.lead = true;
        vec![Event::ToolCall(call)]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn run(thinking: bool, tools: &[Value], deltas: &[&str], natural: bool) -> Vec<Event> {
        let mut p = OutputParser::new(thinking, Some(tools), true, false);
        let mut out = vec![];
        for d in deltas {
            out.extend(p.feed(d));
        }
        out.extend(p.finish(natural));
        out
    }

    fn calls(evs: &[Event]) -> Vec<&ToolCall> {
        evs.iter()
            .filter_map(|e| match e {
                Event::ToolCall(c) => Some(c),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn panic_trace_1_rcall_prefixed_bare_open() {
        let tools = vec![json!({"name": "read", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}})];
        // Delta 1 puts parser into State::RCall; Delta 2 previously triggered PREFIX_BARE_OPEN truncating self.buf to ""
        let evs = run(true, &tools, &["<tool_call>\n", "<function=tools>", "\n</think>\n\nHello."], true);
        assert!(evs.iter().any(|e| matches!(e, Event::Content(s) if s == "Hello.")), "{evs:?}");
        // Also test finish() directly while still in State::RCall with <function=tools>
        let evs2 = run(true, &tools, &["<tool_call>\n", "<function=tools>"], true);
        assert!(!evs2.is_empty());
    }

    #[test]
    fn panic_trace_2_call_str_param_near_sp_with_utf8_and_prefixes() {
        let tools = vec![json!({"name": "write", "parameters": {"type": "object", "properties": {"content": {"type": "string"}}}})];
        // Stream a string parameter containing multi-byte UTF-8 and prefix/misspelt patterns near self.sp
        let deltas = [
            "ok\n</think>\n\n<tool_call>\n<function=write>\n<parameter=content>\n",
            "héllo 日本語 🚀 ",
            "<tool_call>\n<function=tools>",
            " and <function=tools wri",
            "te> plus <toolcall>",
            " and <tool-call><function=write> 日本語",
            "\n</parameter>\n</function>\n</tool_call>",
        ];
        let evs = run(true, &tools, &deltas, true);
        let cs = calls(&evs);
        assert_eq!(cs.len(), 1, "{evs:?}");
        assert_eq!(cs[0].name, "write");
        assert_eq!(
            cs[0].arguments.get("content").and_then(Value::as_str),
            Some("héllo 日本語 🚀 <tool_call>\n<function=tools> and <function=tools write> plus <toolcall> and <tool-call><function=write> 日本語")
        );
        // Verify streamed JSON arguments reassemble to valid JSON matching the final arguments
        let streamed_json: String = evs
            .iter()
            .filter_map(|e| match e {
                Event::ToolArgs { text, .. } => Some(text.as_str()),
                _ => None,
            })
            .collect();
        let parsed: Value = serde_json::from_str(&streamed_json).expect("valid streamed JSON");
        assert_eq!(parsed, Value::Object(cs[0].arguments.clone()));
    }

    #[test]
    fn mcp_alias_table() {
        let tools = vec![
            json!({"name": "bash", "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}}}),
            json!({"name": "mcp__github__list_prs", "parameters": {"type": "object", "properties": {"repo": {"type": "string"}}}}),
        ];
        let body = concat!(
            "<tool_call>\n<function=mcp__bash>\n<parameter=cmd>\nls\n</parameter>\n</function>\n</tool_call>\n",
            "<tool_call>\n<function=github__list_prs>\n<parameter=repo>\na/b\n</parameter>\n</function>\n</tool_call>\n",
            "<tool_call>\n<function=mcp__list_prs>\n<parameter=repo>\nc/d\n</parameter>\n</function>\n</tool_call>"
        );
        let evs = run(false, &tools, &[body], true);
        let cs = calls(&evs);
        assert_eq!(cs.len(), 3, "{evs:?}");
        assert_eq!(cs[0].name, "bash");
        assert_eq!(cs[0].arguments["cmd"], "ls");
        assert_eq!(cs[1].name, "mcp__github__list_prs");
        assert_eq!(cs[1].arguments["repo"], "a/b");
        assert_eq!(cs[2].name, "mcp__github__list_prs");
        assert_eq!(cs[2].arguments["repo"], "c/d");

        // Ambiguous collision stays unaliased: mcp__list collides between github and gitlab
        let colliding = vec![
            json!({"name": "mcp__github__list", "parameters": {"type": "object", "properties": {}}}),
            json!({"name": "mcp__gitlab__list", "parameters": {"type": "object", "properties": {}}}),
        ];
        let mut p = OutputParser::new(false, Some(&colliding), true, false);
        let evs = p.feed("<tool_call>\n<function=mcp__list>\n</function>\n</tool_call>");
        let mut evs = evs;
        evs.extend(p.finish(true));
        assert!(calls(&evs).is_empty(), "ambiguous mcp__list must not resolve: {evs:?}");
        assert_eq!(p.unread, 1);

        // Plain tool colliding with mcp__server__same_name: mcp__same_name stays unaliased
        let colliding2 = vec![
            json!({"name": "list", "parameters": {"type": "object", "properties": {}}}),
            json!({"name": "mcp__github__list", "parameters": {"type": "object", "properties": {}}}),
        ];
        let evs = run(false, &colliding2, &["<tool_call>\n<function=mcp__list>\n</function>\n</tool_call>"], true);
        assert!(calls(&evs).is_empty(), "plain/MCP collision must stay unaliased: {evs:?}");
    }

    #[test]
    fn declared_function_parameter_and_malformed_openers() {
        let tools = vec![json!({
            "name": "browser_evaluate",
            "parameters": {
                "type": "object",
                "properties": {
                    "function": {"type": "string"},
                    "timeout": {"type": "integer"}
                },
                "required": ["function"]
            }
        })];
        // Declared parameter literally named "function"
        let text = "<tool_call>\n<function=browser_evaluate>\n<parameter=function>\n() => document.title\n</parameter>\n<parameter=timeout>\n5\n</parameter>\n</function>\n</tool_call>";
        let evs = run(false, &tools, &[text], true);
        let cs = calls(&evs);
        assert_eq!(cs.len(), 1, "{evs:?}");
        assert_eq!(cs[0].name, "browser_evaluate");
        assert_eq!(cs[0].arguments["function"], "() => document.title");
        assert_eq!(cs[0].arguments["timeout"], 5);

        // #6032: whitespace before '>' and colon syntax `<parameter:name>`
        let alt = "<tool_call>\n<function=browser_evaluate>\n<parameter:function >\n() => 42\n</parameter>\n<parameter = timeout >\n10\n</parameter>\n</function>\n</tool_call>";
        // Stream char-by-char to exercise streaming scanner too
        let chars: Vec<String> = alt.chars().map(|c| c.to_string()).collect();
        let refs: Vec<&str> = chars.iter().map(String::as_str).collect();
        let evs = run(false, &tools, &refs, true);
        let cs = calls(&evs);
        assert_eq!(cs.len(), 1, "{evs:?}");
        assert_eq!(cs[0].arguments["function"], "() => 42");
        assert_eq!(cs[0].arguments["timeout"], 10);
        let streamed_json: String = evs
            .iter()
            .filter_map(|e| match e {
                Event::ToolArgs { text, .. } => Some(text.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(serde_json::from_str::<Value>(&streamed_json).unwrap(), Value::Object(cs[0].arguments.clone()));

        // #6032: malformed unterminated `<parameter=broken` opener does not panic or drop valid params
        let malformed = "<tool_call>\n<function=browser_evaluate>\n<parameter=function>\n() => 1\n</parameter>\n<parameter=broken\n</function>\n</tool_call>";
        let evs = run(false, &tools, &[malformed], true);
        let cs = calls(&evs);
        assert_eq!(cs.len(), 1, "{evs:?}");
        assert_eq!(cs[0].arguments["function"], "() => 1");
    }

    #[test]
    fn qwen4_compact_think_and_quoted_think_end() {
        // Qwen4 compact format: reasoning ends with a quote char, immediately followed by </think>Answer
        let evs = run(true, &[], &["The key is \"foo\"</think>Answer here."], true);
        let reasoning: String = evs.iter().filter_map(|e| match e { Event::Reasoning(s) => Some(s.as_str()), _ => None }).collect();
        let content: String = evs.iter().filter_map(|e| match e { Event::Content(s) => Some(s.as_str()), _ => None }).collect();
        assert_eq!(reasoning, "The key is \"foo\"");
        assert_eq!(content, "Answer here.");

        // Quoted `</think>` and "</think>" inside reasoning remain reasoning
        let evs2 = run(true, &[], &["The tag `</think>` and \"</think>\" end thinking.</think>Final."], true);
        let reasoning2: String = evs2.iter().filter_map(|e| match e { Event::Reasoning(s) => Some(s.as_str()), _ => None }).collect();
        let content2: String = evs2.iter().filter_map(|e| match e { Event::Content(s) => Some(s.as_str()), _ => None }).collect();
        assert_eq!(reasoning2, "The tag `</think>` and \"</think>\" end thinking.");
        assert_eq!(content2, "Final.");
    }
}
