//! OpenAI Chat Completions request -> the chat template's messages, tools and keyword arguments, as Strata's
//! serve/frontend.py `openai_to_messages` builds them (and Service.encode_prompt marks literal tags in them).

use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::Mutex;

use aho_corasick::{AhoCorasick, MatchKind};
use serde_json::{Map, Value, json};

use super::template::TemplateKwargs;

pub type Obj = Map<String, Value>;

/// A request the server answers with 400 and this message.
#[derive(Debug)]
pub struct BadRequest(pub String);

impl<S: Into<String>> From<S> for BadRequest {
    fn from(s: S) -> Self {
        BadRequest(s.into())
    }
}

type R<T> = Result<T, BadRequest>;

/// The content-part types read as text (a part with no type and a "text" field reads as text too).
fn is_text_part(t: Option<&Value>) -> bool {
    matches!(t, None | Some(Value::Null)) || matches!(t.and_then(Value::as_str), Some("text" | "input_text"))
}

fn is_image_part(t: Option<&Value>) -> bool {
    matches!(t.and_then(Value::as_str), Some("image_url" | "input_image" | "image"))
}

/// `_text_of`: a message's content as one string.
pub fn text_of(content: &Value) -> R<String> {
    match content {
        Value::Null => Ok(String::new()),
        Value::String(s) => Ok(s.clone()),
        Value::Array(parts) => {
            let mut out = String::new();
            for p in parts {
                if let Value::Object(o) = p {
                    if is_text_part(o.get("type")) {
                        match o.get("text") {
                            None => {}
                            Some(Value::String(s)) => out.push_str(s),
                            Some(_) => return Err("a content part's text must be a string".into()),
                        }
                    }
                }
            }
            Ok(out)
        }
        Value::Object(_) => Ok(String::new()),
        _ => Err("message content must be a string or a list of content parts".into()),
    }
}

/// `_check_parts`: a "refusal" part reads as its text; other unread kinds are left out.
fn check_parts(content: &Value) -> Value {
    let Value::Array(parts) = content else { return content.clone() };
    Value::Array(
        parts
            .iter()
            .map(|p| match p {
                Value::Object(o) if o.get("type").and_then(Value::as_str) == Some("refusal") => {
                    json!({"type": "text", "text": o.get("refusal").filter(|r| !r.is_null() && r.as_str() != Some("")).cloned().unwrap_or(json!(""))})
                }
                other => other.clone(),
            })
            .collect(),
    )
}

/// `_object_list`: a list of objects (a JSON string of one is decoded).
fn object_list(value: Option<&Value>, name: &str) -> R<Vec<Obj>> {
    let decoded;
    let v = match value {
        None | Some(Value::Null) => return Ok(vec![]),
        Some(Value::String(s)) => {
            decoded = serde_json::from_str::<Value>(s).map_err(|_| BadRequest(format!("{name} must be a list of objects (a string was sent that is not JSON)")))?;
            &decoded
        }
        Some(v) => v,
    };
    match v {
        Value::Array(a) if a.iter().all(Value::is_object) => Ok(a.iter().map(|x| x.as_object().unwrap().clone()).collect()),
        _ => Err(BadRequest(format!("{name} must be a list of objects"))),
    }
}

fn truthy(v: Option<&Value>) -> bool {
    match v {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_f64() != Some(0.0),
        Some(Value::String(s)) => !s.is_empty(),
        Some(Value::Array(a)) => !a.is_empty(),
        Some(Value::Object(o)) => !o.is_empty(),
    }
}

/// `tool_arguments`: a history call's arguments -> the mapping the template renders.
pub fn tool_arguments(raw: Option<&Value>) -> Value {
    match raw {
        None | Some(Value::Null) => json!({}),
        Some(Value::String(s)) if super::pyjson::strip(s).is_empty() => json!({}),
        Some(o @ Value::Object(_)) => o.clone(),
        Some(Value::String(s)) => match serde_json::from_str::<Value>(s) {
            Ok(o @ Value::Object(_)) => o,
            _ => json!({"arguments": s}),
        },
        Some(other) => json!({"arguments": super::pyjson::dumps(other, false)}),
    }
}

/// Thinking levels: the template knows low, medium and xhigh (its default; "high" means xhigh), and
/// enable_thinking=false for none.
pub fn effort_kwargs(value: Option<&Value>) -> R<TemplateKwargs> {
    let key = match value {
        None | Some(Value::Null) => return Ok(TemplateKwargs::default()),
        Some(Value::String(s)) if s.is_empty() => return Ok(TemplateKwargs::default()),
        Some(Value::Bool(false)) => return Ok(TemplateKwargs { enable_thinking: Some(false), ..Default::default() }),
        Some(Value::String(s)) => s.trim().to_lowercase(),
        Some(Value::Bool(true)) => "true".into(),
        Some(other) => other.to_string(),
    };
    let level = match key.as_str() {
        "none" | "off" | "minimal" | "disabled" | "false" => None,
        "low" => Some("low"),
        "medium" => Some("medium"),
        "high" => Some("high"),
        "xhigh" | "max" | "maximum" => Some("xhigh"),
        _ => {
            let shown = match value {
                Some(Value::String(s)) => format!("'{s}'"),
                Some(v) => v.to_string(),
                None => String::new(),
            };
            return Err(BadRequest(format!("unknown reasoning effort {shown}: use none, low, medium or high")));
        }
    };
    Ok(match level {
        None => TemplateKwargs { enable_thinking: Some(false), ..Default::default() },
        Some(l) => TemplateKwargs { reasoning_effort: Some(l.into()), ..Default::default() },
    })
}

/// `_order_chat_tool_results`: a complete, unambiguous run of tool results goes back into the calls' order.
fn order_tool_results(messages: &mut [Obj]) {
    let cid = |o: &Obj| o.get("_call_id").and_then(Value::as_str).filter(|s| !s.is_empty()).map(str::to_string);
    let mut i = 0;
    while i < messages.len() {
        if messages[i].get("role").and_then(Value::as_str) != Some("tool") {
            i += 1;
            continue;
        }
        let mut j = i + 1;
        while j < messages.len() && messages[j].get("role").and_then(Value::as_str) == Some("tool") {
            j += 1;
        }
        let calls: Vec<Option<String>> = if i > 0 && messages[i - 1].get("role").and_then(Value::as_str) == Some("assistant") {
            messages[i - 1].get("tool_calls").and_then(Value::as_array).map(|a| a.iter().map(|c| c.as_object().and_then(cid)).collect()).unwrap_or_default()
        } else {
            vec![]
        };
        let results: Vec<Option<String>> = messages[i..j].iter().map(cid).collect();
        if calls.len() == results.len() && calls.iter().chain(&results).all(Option::is_some) {
            let c: Vec<String> = calls.into_iter().flatten().collect();
            let r: Vec<String> = results.into_iter().flatten().collect();
            let cs: std::collections::HashSet<&String> = c.iter().collect();
            let rs: std::collections::HashSet<&String> = r.iter().collect();
            if cs.len() == c.len() && rs.len() == r.len() && cs == rs {
                let rank: HashMap<&String, usize> = c.iter().enumerate().map(|(n, x)| (x, n)).collect();
                let mut run: Vec<Obj> = messages[i..j].to_vec();
                run.sort_by_key(|m| rank[&cid(m).unwrap()]);
                messages[i..j].clone_from_slice(&run);
            }
        }
        i = j;
    }
    for m in messages.iter_mut() {
        m.remove("_call_id");
        if let Some(Value::Array(calls)) = m.get_mut("tool_calls") {
            for c in calls {
                if let Some(o) = c.as_object_mut() {
                    o.remove("_call_id");
                }
            }
        }
    }
}

/// A set of tool names -> the order it first came in (64 sets, least recently used out): clients send their tools in
/// the order their MCP servers registered, and one swap moves the prompt's shared prefix back (Strata
/// `_stable_tool_order`).
static TOOL_ORDERS: Mutex<Vec<(Vec<String>, Vec<String>)>> = Mutex::new(Vec::new());
const TOOL_ORDERS_MAX: usize = 64;

fn stable_tool_order(tools: Vec<Obj>, name_of: impl Fn(&Obj) -> String) -> Vec<Obj> {
    if tools.len() < 2 {
        return tools;
    }
    let names: Vec<String> = tools.iter().map(&name_of).collect();
    let mut key = names.clone();
    key.sort();
    if key.windows(2).any(|w| w[0] == w[1]) {
        return tools;
    }
    let order = {
        let mut orders = TOOL_ORDERS.lock().unwrap();
        match orders.iter().position(|(k, _)| *k == key) {
            None => {
                orders.push((key, names));
                while orders.len() > TOOL_ORDERS_MAX {
                    orders.remove(0);
                }
                return tools;
            }
            Some(p) => {
                let e = orders.remove(p);
                let order = e.1.clone();
                orders.push(e);
                order
            }
        }
    };
    let pos: HashMap<&String, usize> = order.iter().enumerate().map(|(k, n)| (n, k)).collect();
    let mut tools = tools;
    tools.sort_by_key(|t| pos[&name_of(t)]);
    tools
}

/// `_tool_list(value, "function")`: the request's tools, each with a name, in their stable order.
fn tool_list(value: Option<&Value>) -> R<Vec<Obj>> {
    if !truthy(value) {
        return Ok(vec![]);
    }
    let shape = r#"{"type": "function", "function": {"name": ..., "parameters": {...}}}"#;
    let tools = object_list(value, "tools").map_err(|_| BadRequest(format!("tools must be a list of tool objects, each {shape}")))?;
    let fn_of = |t: &Obj| -> Option<Obj> {
        if t.get("type").and_then(Value::as_str) == Some("function") {
            match t.get("function") {
                Some(Value::Object(f)) => Some(f.clone()),
                None => Some(t.clone()),
                Some(_) => None,
            }
        } else {
            Some(t.clone())
        }
    };
    for (i, t) in tools.iter().enumerate() {
        let f = fn_of(t);
        let name = f.as_ref().and_then(|f| f.get("name")).and_then(Value::as_str).filter(|n| !n.is_empty());
        let Some(name) = name else {
            return Err(BadRequest(format!("tools[{i}] has no name: each tool must be {shape}")));
        };
        if let Some(schema) = f.as_ref().unwrap().get("parameters") {
            if !schema.is_null() && !schema.is_object() {
                let kind = match schema {
                    Value::String(_) => "str",
                    Value::Array(_) => "list",
                    Value::Bool(_) => "bool",
                    Value::Number(n) if n.is_f64() => "float",
                    _ => "int",
                };
                return Err(BadRequest(format!(
                    "tools[{i}] ({name}): \"parameters\" must be an object (the JSON schema of its parameters), not {kind}"
                )));
            }
        }
    }
    Ok(stable_tool_order(tools, move |t| fn_of(t).and_then(|f| f.get("name").and_then(Value::as_str).map(str::to_string)).unwrap_or_default()))
}

/// The request as the template's inputs.
#[derive(Debug, Clone)]
pub struct Converted {
    pub messages: Vec<Value>,
    /// function objects (`{"name", "description", "parameters"}`), None = no tools
    pub tools: Option<Vec<Value>>,
    pub kwargs: TemplateKwargs,
    /// the images in prompt order (one `{"type": "image"}` item each in `messages`): (message index, source)
    pub images: Vec<(usize, String)>,
}

/// whether a content list has an image part (or the template's image item)
fn has_image(content: &Value) -> bool {
    matches!(content, Value::Array(parts) if parts.iter().any(|p| p.as_object().is_some_and(|o| is_image_part(o.get("type")))))
}

/// `_image_source`: an image part's source as one string. OpenAI `{"type": "image_url", "image_url": {"url": ...}}`
/// (or `"image_url": "..."`), Responses-style `{"type": "input_image", "image_url": ...}`, Anthropic-style
/// `{"type": "image", "source": {"type": "base64", "media_type": ..., "data": ...}}` or `{"source": {"url": ...}}`.
fn image_source(o: &Obj) -> String {
    let s = |v: Option<&Value>| v.and_then(Value::as_str).unwrap_or("").to_string();
    if let (Some("image"), Some(Value::Object(src))) = (o.get("type").and_then(Value::as_str), o.get("source")) {
        if src.get("type").and_then(Value::as_str) == Some("base64") {
            let media = src.get("media_type").and_then(Value::as_str).unwrap_or("image/png");
            return format!("data:{media};base64,{}", s(src.get("data")));
        }
        return s(src.get("url").or_else(|| src.get("path")));
    }
    match o.get("image_url") {
        Some(Value::Object(u)) => s(u.get("url")),
        other => s(other),
    }
}

/// `_parts_of`: a message's content for the template: its text when it has no image, else the template's list form,
/// text items and image items in order. Each image's source goes to `sources` (message `i`); its item holds the index
/// until `openai_to_messages` puts the sources in prompt order.
fn parts_of(content: &Value, i: usize, sources: &mut Vec<(usize, String)>) -> R<Value> {
    let Value::Array(parts) = content else { return Ok(Value::String(text_of(content)?)) };
    if !has_image(content) {
        return Ok(Value::String(text_of(content)?));
    }
    let mut items = vec![];
    for p in parts {
        let Value::Object(o) = p else { continue };
        if is_image_part(o.get("type")) {
            items.push(json!({"type": "image", "_image": sources.len()}));
            sources.push((i, image_source(o)));
        } else if is_text_part(o.get("type")) {
            match o.get("text") {
                None => {}
                Some(Value::String(s)) => items.push(json!({"type": "text", "text": s})),
                Some(_) => return Err("a content part's text must be a string".into()),
            }
        }
    }
    Ok(Value::Array(items))
}

/// `openai_to_messages`. An image is read in a user, tool or assistant message (Qwen::prepare refuses it when the
/// server has no vision encoder); a system message with one is a 400, as the template refuses it.
pub fn openai_to_messages(req: &Obj) -> R<Converted> {
    let raw_messages = object_list(req.get("messages"), "messages")?;
    if raw_messages.is_empty() {
        return Err("messages must be a non-empty list of objects".into());
    }
    let mut messages: Vec<Obj> = vec![];
    let mut sources: Vec<(usize, String)> = vec![];
    for (i, m) in raw_messages.into_iter().enumerate() {
        let mut role = m.get("role").cloned().unwrap_or(Value::Null);
        if role.as_str() == Some("developer") {
            role = json!("system");
        }
        let content = check_parts(m.get("content").unwrap_or(&Value::Null));
        let images = matches!(role.as_str(), Some("user" | "tool" | "assistant"));
        if role.as_str() == Some("system") && has_image(&content) {
            return Err(BadRequest(format!("messages[{i}]: a system message cannot contain images; send the image in a user message")));
        }
        let mut out = Obj::new();
        out.insert("role".into(), role.clone());
        out.insert("content".into(), if images { parts_of(&content, i, &mut sources)? } else { Value::String(text_of(&content)?) });
        if role.as_str() == Some("tool") {
            out.insert("_call_id".into(), m.get("tool_call_id").cloned().unwrap_or(Value::Null));
        }
        if truthy(m.get("reasoning_content")) {
            out.insert("reasoning_content".into(), m["reasoning_content"].clone());
        }
        if truthy(m.get("tool_calls")) {
            let mut calls = vec![];
            for c in object_list(m.get("tool_calls"), "tool_calls")? {
                let f = match c.get("function") {
                    Some(Value::Object(f)) => f.clone(),
                    None => c.clone(),
                    Some(_) => return Err("tool_calls must be a list of objects (each with a \"function\" object)".into()),
                };
                calls.push(json!({
                    "function": {"name": f.get("name").cloned().unwrap_or(Value::Null), "arguments": tool_arguments(f.get("arguments"))},
                    "_call_id": c.get("id").cloned().unwrap_or(Value::Null),
                }));
            }
            out.insert("tool_calls".into(), Value::Array(calls));
        }
        messages.push(out);
    }
    order_tool_results(&mut messages);
    // the sources in prompt order (the template renders one image per item, message by message)
    let mut images = Vec::with_capacity(sources.len());
    for m in &mut messages {
        if let Some(Value::Array(items)) = m.get_mut("content") {
            for it in items {
                if let Some(k) = it.get("_image").and_then(Value::as_u64) {
                    images.push(std::mem::take(&mut sources[k as usize]));
                    *it = json!({"type": "image"});
                }
            }
        }
    }
    let tools: Vec<Value> = tool_list(req.get("tools"))?
        .into_iter()
        .map(|t| match (t.get("type").and_then(Value::as_str), t.get("function")) {
            (Some("function"), Some(f)) => f.clone(),
            _ => Value::Object(t),
        })
        .collect();
    // OpenAI: "reasoning_effort"; Responses style: "reasoning": {"effort": ...}
    let given = req.get("reasoning_effort").filter(|v| !v.is_null() && v.as_str() != Some(""));
    let effort = given.or_else(|| req.get("reasoning").and_then(Value::as_object).and_then(|r| r.get("effort")));
    let mut kw = effort_kwargs(effort)?;
    // Anthropic / OpenAI-compat style: "thinking": {"type": "enabled"|"disabled"|"adaptive", "budget_tokens": N}
    if let Some(thinking) = req.get("thinking").filter(|v| !v.is_null()) {
        let Some(o) = thinking.as_object() else {
            return Err("thinking must be an object (e.g. {\"type\": \"enabled\"|\"disabled\"|\"adaptive\"})".into());
        };
        match o.get("type").and_then(Value::as_str) {
            Some("disabled") => {
                kw = TemplateKwargs { enable_thinking: Some(false), ..Default::default() };
            }
            Some("enabled" | "adaptive") => {
                if kw.enable_thinking == Some(false) {
                    kw.enable_thinking = None;
                }
            }
            Some(other) => {
                return Err(BadRequest(format!("unknown thinking.type {other:?}: use \"enabled\", \"disabled\", or \"adaptive\"")));
            }
            None => {
                return Err("thinking.type must be \"enabled\", \"disabled\", or \"adaptive\"".into());
            }
        }
    }
    // the vLLM / llama.cpp convention {"chat_template_kwargs": {...}}; "template_vars" (Strata's web UI, the benchmark
    // probes) is read the same way
    for field in ["chat_template_kwargs", "template_vars"] {
        if let Some(Value::Object(ctk)) = req.get(field) {
            for (k, v) in ctk {
                if k == "enable_thinking" && !truthy(Some(v)) {
                    kw = TemplateKwargs { enable_thinking: Some(false), ..Default::default() };
                } else if k == "reasoning_effort" && kw.enable_thinking.is_none() {
                    let e = effort_kwargs(Some(v))?;
                    if e.enable_thinking.is_some() {
                        kw.enable_thinking = e.enable_thinking;
                    }
                    if e.reasoning_effort.is_some() {
                        kw.reasoning_effort = e.reasoning_effort;
                    }
                }
            }
        }
    }
    // `_late_system_to_user`: a system message after the first is a user message, in place
    let messages = messages
        .into_iter()
        .enumerate()
        .map(|(i, mut m)| {
            if i > 0 && m.get("role").and_then(Value::as_str) == Some("system") {
                m.insert("role".into(), json!("user"));
            }
            Value::Object(m)
        })
        .collect();
    Ok(Converted { messages, tools: (!tools.is_empty()).then_some(tools), kwargs: kw, images })
}

/// `tool_choice_of`: ("auto" | "none" | "required" | "named" | "unknown", name).
pub fn tool_choice_of(tc: Option<&Value>) -> (&'static str, Option<String>) {
    match tc {
        None | Some(Value::Null) => ("auto", None),
        Some(Value::String(s)) => match s.as_str() {
            "auto" => ("auto", None),
            "none" => ("none", None),
            "required" => ("required", None),
            _ => ("unknown", None),
        },
        Some(Value::Object(o)) => match o.get("type").and_then(Value::as_str) {
            Some("auto") => ("auto", None),
            Some("none") => ("none", None),
            Some("any" | "required") => ("required", None),
            Some("function" | "tool") => {
                let name = o.get("function").and_then(Value::as_object).and_then(|f| f.get("name")).and_then(Value::as_str).filter(|s| !s.is_empty());
                let name = name.or_else(|| o.get("name").and_then(Value::as_str).filter(|s| !s.is_empty()));
                match name {
                    Some(n) => ("named", Some(n.to_string())),
                    None => ("unknown", None),
                }
            }
            _ => ("unknown", None),
        },
        _ => ("unknown", None),
    }
}

/// `forced_call`: the text that opens the call the reply must make (tool_choice required / named), or None.
pub fn forced_call(tc: Option<&Value>, tools: Option<&[Value]>) -> Option<String> {
    let (mut kind, mut name) = tool_choice_of(tc);
    let mut names: Vec<String> = tools.unwrap_or(&[]).iter().filter_map(|t| t.get("name").and_then(Value::as_str).map(str::to_string)).collect();
    names.sort();
    names.dedup();
    if kind == "auto" || kind == "none" {
        return None;
    }
    if kind == "required" && names.len() == 1 {
        kind = "named";
        name = Some(names[0].clone());
    }
    if kind == "required" && !names.is_empty() {
        return Some("<tool_call>\n".into());
    }
    if kind == "named" && name.as_ref().is_some_and(|n| names.contains(n)) {
        return Some(format!("<tool_call>\n<function={}>\n", name.unwrap()));
    }
    tracing::warn!("tool_choice {} is not supported here (or names no tool of the request): the model decides, as with \"auto\"", tc.map(|v| v.to_string()).unwrap_or_default());
    None
}

/// `with_history_tools`: a tool name this conversation's assistant turns called counts as declared (Strata #4663).
pub fn with_history_tools(tools: Option<&[Value]>, req: &Obj) -> Option<Vec<Value>> {
    let tools = tools?;
    let mut have: Vec<String> = tools.iter().filter_map(|t| t.get("name").and_then(Value::as_str).map(str::to_string)).collect();
    let mut out = tools.to_vec();
    for m in req.get("messages").and_then(Value::as_array).into_iter().flatten() {
        if m.get("role").and_then(Value::as_str) != Some("assistant") {
            continue;
        }
        for c in m.get("tool_calls").and_then(Value::as_array).into_iter().flatten() {
            if let Some(n) = c.get("function").and_then(|f| f.get("name")).and_then(Value::as_str) {
                if !n.is_empty() && !have.iter().any(|h| h == n) {
                    have.push(n.to_string());
                    out.push(json!({"name": n, "parameters": {"type": "object", "properties": {}}}));
                }
            }
        }
    }
    Some(out)
}

// ---- literal tags inside message text (#537 #554 #2026)

/// The texts that stay text inside a message (marked before rendering, encoded as plain text after).
pub const THINK_TAGS: [(&str, char); 2] = [("<think>", '\u{F0E01}'), ("</think>", '\u{F0E02}')];
pub const VISION_TAGS: [(&str, char); 4] =
    [("<|vision_start|>", '\u{F0E03}'), ("<|image_pad|>", '\u{F0E04}'), ("<|vision_end|>", '\u{F0E05}'), ("<|video_pad|>", '\u{F0E06}')];
pub const TOOL_LITERAL_TAGS: [(&str, char); 4] =
    [("</tool_call>", '\u{F0E07}'), ("<tool_call>", '\u{F0E08}'), ("<tool_response>", '\u{F0E09}'), ("</tool_response>", '\u{F0E0A}')];
const CONTROL_MARK0: u32 = 0xF0E10;

/// `literal_tags(controls)`: the fixed tags plus one mark per CONTROL token text, longest first (stable).
pub fn literal_tags(controls: &[String]) -> Vec<(String, char)> {
    let mut tags: Vec<(String, char)> = THINK_TAGS.iter().chain(&VISION_TAGS).chain(&TOOL_LITERAL_TAGS).map(|(t, c)| (t.to_string(), *c)).collect();
    let mut k = 0u32;
    for c in controls {
        if tags.iter().any(|(t, _)| t == c) {
            continue;
        }
        tags.push((c.clone(), char::from_u32(CONTROL_MARK0 + k).expect("mark")));
        k += 1;
    }
    tags.sort_by_key(|(t, _)| std::cmp::Reverse(t.chars().count()));
    tags
}

/// Precompiled Aho-Corasick matcher for a set of `(tag, mark)` pairs.
struct TagSet {
    tags: Vec<(String, char)>,
    ac: Option<AhoCorasick>,
    /// UTF-8 encoded mark string per pattern index in `ac`.
    marks: Vec<String>,
    /// True when single-pass `LeftmostLongest` Aho-Corasick replacement is provably identical
    /// to sequential `for (t, m) in tags { s = s.replace(t, m) }` for all inputs.
    ac_exact: bool,
}

impl TagSet {
    fn new(tags: Vec<(String, char)>) -> Self {
        let has_empty = tags.iter().any(|(t, _)| t.is_empty());
        let ac = if tags.is_empty() || has_empty {
            None
        } else {
            Some(
                AhoCorasick::builder()
                    .match_kind(MatchKind::LeftmostLongest)
                    .build(tags.iter().map(|(t, _)| t.as_str()))
                    .expect("literal tag automaton"),
            )
        };
        let marks = tags.iter().map(|(_, m)| m.to_string()).collect();
        let ac_exact = ac.is_some() && Self::check_ac_exact(&tags);
        Self { tags, ac, marks, ac_exact }
    }

    /// Single-pass `LeftmostLongest` matches sequential longest-first `str::replace` for every
    /// input iff tags are non-empty, distinct, contain no replacement mark characters, no later
    /// tag contains an earlier tag, and no later tag has a non-empty proper suffix that is a
    /// prefix of an earlier tag.
    fn check_ac_exact(tags: &[(String, char)]) -> bool {
        for (i, (ti, _)) in tags.iter().enumerate() {
            if ti.is_empty() || tags.iter().any(|(_, m)| ti.contains(*m)) {
                return false;
            }
            for (tj, _) in &tags[i + 1..] {
                if ti == tj || tj.contains(ti.as_str()) {
                    return false;
                }
                for (byte_idx, _) in tj.char_indices().skip(1) {
                    if ti.starts_with(&tj[byte_idx..]) {
                        return false;
                    }
                }
            }
        }
        true
    }

    fn has_tag_str(&self, s: &str) -> bool {
        match &self.ac {
            Some(ac) => ac.is_match(s),
            None => self.tags.iter().any(|(t, _)| s.contains(t.as_str())),
        }
    }

    fn has_tag_value(&self, v: &Value) -> bool {
        match v {
            Value::String(s) => self.has_tag_str(s),
            Value::Object(o) => o.values().any(|x| self.has_tag_value(x)),
            Value::Array(a) => a.iter().any(|x| self.has_tag_value(x)),
            _ => false,
        }
    }

    fn mark_sequential(&self, text: &str) -> String {
        let mut s = text.to_string();
        for (t, m) in &self.tags {
            if s.contains(t.as_str()) {
                s = s.replace(t.as_str(), &m.to_string());
            }
        }
        s
    }

    fn mark_into(&self, text: &str, out: &mut String) {
        if let Some(ac) = &self.ac {
            if !self.ac_exact {
                if ac.is_match(text) {
                    out.push_str(&self.mark_sequential(text));
                } else {
                    out.push_str(text);
                }
                return;
            }
            let mut last = 0;
            for mat in ac.find_iter(text) {
                out.push_str(&text[last..mat.start()]);
                out.push_str(&self.marks[mat.pattern().as_usize()]);
                last = mat.end();
            }
            out.push_str(&text[last..]);
        } else {
            out.push_str(&self.mark_sequential(text));
        }
    }

    fn mark_str(&self, text: &str) -> String {
        let mut out = String::with_capacity(text.len());
        self.mark_into(text, &mut out);
        out
    }

    fn mark_deep(&self, v: &Value) -> Value {
        match v {
            Value::String(s) => Value::String(self.mark_str(s)),
            Value::Object(o) => Value::Object(o.iter().map(|(k, x)| (k.clone(), self.mark_deep(x))).collect()),
            Value::Array(a) => Value::Array(a.iter().map(|x| self.mark_deep(x)).collect()),
            other => other.clone(),
        }
    }
}

/// Precompiled matcher for `mark_literals` and `unmark_literals` (built once per `Qwen` instance).
pub struct LiteralMatcher {
    all: TagSet,
    own: TagSet,
    /// Shared UTF-8 lead byte across all mark chars (`Some(0xF3)` for `literal_tags` Plane-15 PUA),
    /// enabling a single byte-scan fast path in `unmark_*`.
    mark_lead: Option<u8>,
    /// Direct lookup table for marks in `[mark_base, mark_base + mark_table.len())`.
    mark_base: u32,
    mark_table: Vec<Option<usize>>,
    /// Fallback map for marks outside `mark_table`.
    mark_extra: HashMap<char, usize>,
}

impl LiteralMatcher {
    pub fn new(tags: Vec<(String, char)>) -> Self {
        let own_tags: Vec<(String, char)> = tags.iter().filter(|(t, _)| !TOOL_LITERAL_TAGS.iter().any(|(x, _)| x == t)).cloned().collect();
        let mut mark_lead: Option<u8> = None;
        let mut same_lead = true;
        let mut min_cp = u32::MAX;
        let mut max_cp = 0u32;
        for (_, m) in &tags {
            let mut b = [0u8; 4];
            let lead = m.encode_utf8(&mut b).as_bytes()[0];
            match mark_lead {
                None => mark_lead = Some(lead),
                Some(prev) if prev != lead => same_lead = false,
                _ => {}
            }
            let cp = *m as u32;
            min_cp = min_cp.min(cp);
            max_cp = max_cp.max(cp);
        }
        let mark_lead = same_lead.then_some(mark_lead).flatten();
        let (mark_base, mut mark_table, mut mark_extra) = if !tags.is_empty() && max_cp - min_cp < 4096 {
            (min_cp, vec![None; (max_cp - min_cp + 1) as usize], HashMap::new())
        } else {
            (0, Vec::new(), HashMap::with_capacity(tags.len()))
        };
        for (idx, (_, m)) in tags.iter().enumerate() {
            let cp = *m as u32;
            if !mark_table.is_empty() && cp >= mark_base && ((cp - mark_base) as usize) < mark_table.len() {
                mark_table[(cp - mark_base) as usize] = Some(idx);
            } else {
                mark_extra.insert(*m, idx);
            }
        }
        Self { all: TagSet::new(tags), own: TagSet::new(own_tags), mark_lead, mark_base, mark_table, mark_extra }
    }

    pub fn from_controls(controls: &[String]) -> Self {
        Self::new(literal_tags(controls))
    }

    #[inline]
    fn lookup_mark(&self, c: char) -> Option<&str> {
        let cp = c as u32;
        let idx = if !self.mark_table.is_empty() && cp >= self.mark_base {
            let off = (cp - self.mark_base) as usize;
            if off < self.mark_table.len() { self.mark_table[off] } else { self.mark_extra.get(&c).copied() }
        } else {
            self.mark_extra.get(&c).copied()
        };
        idx.map(|i| self.all.tags[i].0.as_str())
    }

    /// Mark literal tags in `messages` and `tools`, borrowing every unchanged message and tool
    /// slice without cloning. Returns `(None, borrowed_tools, false)` when no literal tag appears.
    pub fn mark_cow<'a>(&self, messages: &'a [Value], tools: Option<&'a [Value]>) -> (Option<Vec<Cow<'a, Value>>>, Option<Cow<'a, [Value]>>, bool) {
        let msgs_have = messages.iter().any(|m| self.all.has_tag_value(m));
        let tools_have = tools.is_some_and(|ts| ts.iter().any(|t| self.all.has_tag_value(t)));
        if !msgs_have && !tools_have {
            return (None, tools.map(Cow::Borrowed), false);
        }
        let mut out = Vec::with_capacity(messages.len());
        for m in messages {
            let Some(o) = m.as_object() else {
                out.push(Cow::Borrowed(m));
                continue;
            };
            let role = o.get("role").and_then(Value::as_str);
            let mine = if role == Some("assistant") { &self.own } else { &self.all };
            if !o.iter().any(|(k, v)| k != "role" && mine.has_tag_value(v)) {
                out.push(Cow::Borrowed(m));
                continue;
            }
            let n: Obj = o
                .iter()
                .map(|(k, v)| {
                    let mv = if k == "role" {
                        v.clone()
                    } else if k == "content" && role == Some("user") {
                        keep_tool_result_wrap(v, &self.all).unwrap_or_else(|| mine.mark_deep(v))
                    } else if k == "content" && role == Some("assistant") {
                        keep_assistant_think(v, &self.own).unwrap_or_else(|| mine.mark_deep(v))
                    } else {
                        mine.mark_deep(v)
                    };
                    (k.clone(), mv)
                })
                .collect();
            out.push(Cow::Owned(Value::Object(n)));
        }
        let tools_out = tools.map(|ts| {
            if tools_have {
                Cow::Owned(ts.iter().map(|t| if self.all.has_tag_value(t) { self.all.mark_deep(t) } else { t.clone() }).collect())
            } else {
                Cow::Borrowed(ts)
            }
        });
        (Some(out), tools_out, true)
    }

    /// Unmark an owned prompt string: zero-copy when no mark appears in `prompt`.
    pub fn unmark_owned(&self, prompt: String) -> (String, Vec<(usize, usize)>) {
        if let Some(lead) = self.mark_lead {
            let bytes = prompt.as_bytes();
            let Some(first) = bytes.iter().position(|&b| b == lead) else {
                return (prompt, Vec::new());
            };
            let mut out = String::new();
            let mut spans = Vec::new();
            let mut cursor = 0usize;
            let mut scan = first;
            loop {
                let c = prompt[scan..].chars().next().expect("UTF-8 lead byte is a char boundary");
                let next = scan + c.len_utf8();
                if let Some(t) = self.lookup_mark(c) {
                    if out.is_empty() {
                        out.reserve(prompt.len());
                    }
                    out.push_str(&prompt[cursor..scan]);
                    spans.push((out.len(), out.len() + t.len()));
                    out.push_str(t);
                    cursor = next;
                }
                match bytes[next..].iter().position(|&b| b == lead) {
                    Some(rel) => scan = next + rel,
                    None => break,
                }
            }
            if cursor == 0 {
                return (prompt, Vec::new());
            }
            out.push_str(&prompt[cursor..]);
            return (out, spans);
        }
        self.unmark_str(&prompt)
    }

    /// Unmark a borrowed prompt slice.
    pub fn unmark_str(&self, prompt: &str) -> (String, Vec<(usize, usize)>) {
        if let Some(lead) = self.mark_lead {
            let bytes = prompt.as_bytes();
            let Some(first) = bytes.iter().position(|&b| b == lead) else {
                return (prompt.to_string(), Vec::new());
            };
            let mut out = String::new();
            let mut spans = Vec::new();
            let mut cursor = 0usize;
            let mut scan = first;
            loop {
                let c = prompt[scan..].chars().next().expect("UTF-8 lead byte is a char boundary");
                let next = scan + c.len_utf8();
                if let Some(t) = self.lookup_mark(c) {
                    if out.is_empty() {
                        out.reserve(prompt.len());
                    }
                    out.push_str(&prompt[cursor..scan]);
                    spans.push((out.len(), out.len() + t.len()));
                    out.push_str(t);
                    cursor = next;
                }
                match bytes[next..].iter().position(|&b| b == lead) {
                    Some(rel) => scan = next + rel,
                    None => break,
                }
            }
            if cursor == 0 {
                return (prompt.to_string(), Vec::new());
            }
            out.push_str(&prompt[cursor..]);
            return (out, spans);
        }
        let mut out = String::with_capacity(prompt.len());
        let mut spans = Vec::new();
        for c in prompt.chars() {
            if let Some(t) = self.lookup_mark(c) {
                spans.push((out.len(), out.len() + t.len()));
                out.push_str(t);
            } else {
                out.push(c);
            }
        }
        (out, spans)
    }
}

const RESULT_OPEN: &str = "<tool_response>";
const RESULT_CLOSE: &str = "</tool_response>";

/// `_keep_tool_result_wrap` for string content: a user message that is all `<tool_response>...</tool_response>` keeps
/// that outer pair as the markers.
fn keep_tool_result_wrap(content: &Value, all: &TagSet) -> Option<Value> {
    let Value::String(text) = content else {
        // a list content (a message with images) is marked as any text
        return None;
    };
    let body = super::pyjson::strip(text);
    if !(body.len() >= RESULT_OPEN.len() + RESULT_CLOSE.len() && body.starts_with(RESULT_OPEN) && body.ends_with(RESULT_CLOSE)) {
        return None;
    }
    let i = text.find(RESULT_OPEN).unwrap() + RESULT_OPEN.len();
    let j = text.rfind(RESULT_CLOSE).unwrap();
    let mut s = String::with_capacity(text.len());
    all.mark_into(&text[..i - RESULT_OPEN.len()], &mut s);
    s.push_str(RESULT_OPEN);
    all.mark_into(&text[i..j], &mut s);
    s.push_str(RESULT_CLOSE);
    all.mark_into(&text[j + RESULT_CLOSE.len()..], &mut s);
    Some(Value::String(s))
}

/// An assistant message whose text starts with `<think>...</think>` keeps that first outer pair as markers.
fn keep_assistant_think(content: &Value, own: &TagSet) -> Option<Value> {
    let Value::String(c) = content else { return None };
    if !super::pyjson::lstrip(c).starts_with("<think>") {
        return None;
    }
    let i = c.find("<think>")? + "<think>".len();
    let j = c.find("</think>")?;
    if j < i {
        return None;
    }
    let mut s = String::with_capacity(c.len());
    s.push_str(&c[..i]);
    own.mark_into(&c[i..j], &mut s);
    s.push_str("</think>");
    own.mark_into(&c[j + "</think>".len()..], &mut s);
    Some(Value::String(s))
}

/// `mark_think_literals`: (messages, tools, changed) with every literal tag in their text swapped for its mark.
pub fn mark_literals(messages: &[Value], tools: Option<&[Value]>, tags: &[(String, char)]) -> (Vec<Value>, Option<Vec<Value>>, bool) {
    let matcher = LiteralMatcher::new(tags.to_vec());
    let (msgs, tools_out, changed) = matcher.mark_cow(messages, tools);
    let msgs = match msgs {
        Some(v) => v.into_iter().map(Cow::into_owned).collect(),
        None => messages.to_vec(),
    };
    let tools_out = tools_out.map(Cow::into_owned);
    (msgs, tools_out, changed)
}

/// `unmark_think_literals`: the marks back to their tags' text, and the (start, end) byte spans of those tags.
pub fn unmark_literals(prompt: &str, tags: &[(String, char)]) -> (String, Vec<(usize, usize)>) {
    LiteralMatcher::new(tags.to_vec()).unmark_str(prompt)
}

/// True when `m` is an assistant turn with no text, no images, and no tool calls.
pub(crate) fn is_empty_assistant_turn(m: &Value) -> bool {
    m.get("role").and_then(Value::as_str) == Some("assistant")
        && super::pyjson::strip(&text_of(m.get("content").unwrap_or(&Value::Null)).unwrap_or_default()).is_empty()
        && !has_image(m.get("content").unwrap_or(&Value::Null))
        && !truthy(m.get("tool_calls"))
}

/// Strata's ChatTemplate.render filter: a completed assistant turn with no text and no tool calls is not rendered
/// (the last message is kept).
pub fn drop_empty_assistant_turns(messages: &[Value]) -> Vec<Value> {
    let n = messages.len();
    messages.iter().enumerate().filter(|(i, m)| *i == n - 1 || !is_empty_assistant_turn(m)).map(|(_, m)| m.clone()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn old_mark(text: &str, tags: &[(String, char)]) -> String {
        let mut s = text.to_string();
        for (t, m) in tags {
            if s.contains(t.as_str()) {
                s = s.replace(t.as_str(), &m.to_string());
            }
        }
        s
    }

    fn old_mark_deep(v: &Value, tags: &[(String, char)]) -> Value {
        match v {
            Value::String(s) => Value::String(old_mark(s, tags)),
            Value::Object(o) => Value::Object(o.iter().map(|(k, x)| (k.clone(), old_mark_deep(x, tags))).collect()),
            Value::Array(a) => Value::Array(a.iter().map(|x| old_mark_deep(x, tags)).collect()),
            other => other.clone(),
        }
    }

    fn old_has_tag(v: &Value, tags: &[(String, char)]) -> bool {
        match v {
            Value::String(s) => tags.iter().any(|(t, _)| s.contains(t.as_str())),
            Value::Object(o) => o.values().any(|x| old_has_tag(x, tags)),
            Value::Array(a) => a.iter().any(|x| old_has_tag(x, tags)),
            _ => false,
        }
    }

    fn old_keep_tool_result_wrap(content: &Value, tags: &[(String, char)]) -> Option<Value> {
        let Value::String(text) = content else { return None };
        let body = super::super::pyjson::strip(text);
        if !(body.len() >= RESULT_OPEN.len() + RESULT_CLOSE.len() && body.starts_with(RESULT_OPEN) && body.ends_with(RESULT_CLOSE)) {
            return None;
        }
        let i = text.find(RESULT_OPEN).unwrap() + RESULT_OPEN.len();
        let j = text.rfind(RESULT_CLOSE).unwrap();
        let head = old_mark(&text[..i - RESULT_OPEN.len()], tags) + RESULT_OPEN;
        let tail = RESULT_CLOSE.to_string() + &old_mark(&text[j + RESULT_CLOSE.len()..], tags);
        Some(Value::String(head + &old_mark(&text[i..j], tags) + &tail))
    }

    fn old_mark_literals(messages: &[Value], tools: Option<&[Value]>, tags: &[(String, char)]) -> (Vec<Value>, Option<Vec<Value>>, bool) {
        let tools_v = tools.map(|t| Value::Array(t.to_vec()));
        if !messages.iter().any(|m| old_has_tag(m, tags)) && !tools_v.as_ref().is_some_and(|t| old_has_tag(t, tags)) {
            return (messages.to_vec(), tools.map(<[Value]>::to_vec), false);
        }
        let own: Vec<(String, char)> = tags.iter().filter(|(t, _)| !TOOL_LITERAL_TAGS.iter().any(|(x, _)| x == t)).cloned().collect();
        let mut out = vec![];
        for m in messages {
            let Some(o) = m.as_object() else {
                out.push(m.clone());
                continue;
            };
            let role = o.get("role").and_then(Value::as_str);
            let mine = if role == Some("assistant") { &own } else { tags };
            let content = o.get("content").cloned();
            let mut n: Obj = o.iter().map(|(k, v)| (k.clone(), if k == "role" { v.clone() } else { old_mark_deep(v, mine) })).collect();
            if role == Some("user") {
                if let Some(kept) = content.as_ref().and_then(|c| old_keep_tool_result_wrap(c, tags)) {
                    n.insert("content".into(), kept);
                }
            }
            if role == Some("assistant") {
                if let Some(Value::String(c)) = &content {
                    if super::super::pyjson::lstrip(c).starts_with("<think>") && c.contains("</think>") {
                        let i = c.find("<think>").unwrap() + "<think>".len();
                        let j = c.find("</think>").unwrap();
                        if j >= i {
                            let s = c[..i].to_string() + &old_mark(&c[i..j], &own) + "</think>" + &old_mark(&c[j + "</think>".len()..], &own);
                            n.insert("content".into(), Value::String(s));
                        }
                    }
                }
            }
            out.push(Value::Object(n));
        }
        let tools = tools_v.map(|t| match old_mark_deep(&t, tags) {
            Value::Array(a) => a,
            _ => unreachable!(),
        });
        (out, tools, true)
    }

    fn old_unmark_literals(prompt: &str, tags: &[(String, char)]) -> (String, Vec<(usize, usize)>) {
        let marks: HashMap<char, &str> = tags.iter().map(|(t, m)| (*m, t.as_str())).collect();
        let mut out = String::with_capacity(prompt.len());
        let mut spans = vec![];
        for c in prompt.chars() {
            if let Some(t) = marks.get(&c) {
                spans.push((out.len(), out.len() + t.len()));
                out.push_str(t);
            } else {
                out.push(c);
            }
        }
        (out, spans)
    }

    #[test]
    fn literal_matcher_matches_sequential_on_all_qwen_tags() {
        let controls = vec![
            "<|endoftext|>".into(),
            "<|im_start|>".into(),
            "<|im_end|>".into(),
            "<|object_ref_start|>".into(),
            "<|object_ref_end|>".into(),
            "<|box_start|>".into(),
            "<|box_end|>".into(),
            "<|quad_start|>".into(),
            "<|quad_end|>".into(),
            "<|vision_start|>".into(),
            "<|vision_end|>".into(),
            "<|vision_pad|>".into(),
            "<|image_pad|>".into(),
            "<|video_pad|>".into(),
            "<|fim_prefix|>".into(),
            "<|fim_middle|>".into(),
            "<|fim_suffix|>".into(),
            "<|fim_pad|>".into(),
            "<|repo_name|>".into(),
            "<|file_sep|>".into(),
        ];
        let tags = literal_tags(&controls);
        let matcher = LiteralMatcher::new(tags.clone());
        assert!(matcher.all.ac_exact, "real Qwen tags must use fast AhoCorasick path");
        assert!(matcher.own.ac_exact, "real Qwen own tags must use fast AhoCorasick path");
        assert_eq!(matcher.mark_lead, Some(0xF3));

        // Exercise every single tag, adjacent tags, nested JSON, Unicode, unrelated Plane-15 PUA,
        // user tool_response wrapper, assistant <think> wrapper, and clean messages/tools.
        let all_concat: String = tags.iter().map(|(t, _)| t.as_str()).collect::<Vec<_>>().join("");
        let messages = vec![
            json!({"role": "system", "content": "plain system prompt with 日本語 and \u{F0001} PUA"}),
            json!({"role": "user", "content": format!("  <tool_response>inner <think> {all_concat} </think></tool_response>  ")}),
            json!({"role": "assistant", "content": "  <think>nested <think> and </think> plus <tool_call> and <|im_end|></think> tail <|endoftext|>"}),
            json!({"role": "user", "content": [
                {"type": "text", "text": "adjacent:<think></think><tool_call></tool_call><|vision_start|><|image_pad|><|vision_end|>"},
                {"type": "meta", "nested": {"arr": ["ok", "<|fim_prefix|><|fim_suffix|>", 42, true, null]}}
            ]}),
            json!({"role": "assistant", "content": "clean assistant with <tool_call> only"}),
            json!({"role": "user", "content": "completely clean message"}),
        ];
        let tools = vec![
            json!({"name": "clean_tool", "description": "no tags here", "parameters": {"type": "object"}}),
            json!({"name": "tag_tool", "description": "mentions <think> and <|im_start|>", "parameters": {"notes": ["</tool_call>", "日本語"]}}),
        ];

        let (old_m, old_t, old_c) = old_mark_literals(&messages, Some(&tools), &tags);
        let (new_m, new_t, new_c) = mark_literals(&messages, Some(&tools), &tags);
        assert_eq!((&new_m, &new_t, new_c), (&old_m, &old_t, old_c));

        // Verify borrowing behavior in mark_cow: clean messages stay Cow::Borrowed.
        let (cow_m, cow_t, cow_c) = matcher.mark_cow(&messages, Some(&tools));
        assert!(cow_c);
        let cow_m = cow_m.unwrap();
        assert!(matches!(cow_m[0], Cow::Borrowed(_)), "clean system message should be borrowed");
        assert!(matches!(cow_m[4], Cow::Borrowed(_)), "assistant message with only <tool_call> should be borrowed");
        assert!(matches!(cow_m[5], Cow::Borrowed(_)), "clean user message should be borrowed");
        assert!(matches!(cow_t, Some(Cow::Owned(_))));

        // Clean request borrows everything with zero cloning.
        let clean_msgs = vec![messages[0].clone(), messages[5].clone()];
        let clean_tools = vec![tools[0].clone()];
        let (cm, ct, cc) = matcher.mark_cow(&clean_msgs, Some(&clean_tools));
        assert!(!cc && cm.is_none());
        assert!(matches!(ct, Some(Cow::Borrowed(_))));

        // Unmark round-trip matches old_unmark_literals byte-for-byte across marked strings,
        // plain strings, and strings with unrelated Plane-15 PUA characters (0xF3 lead byte).
        let mut combined = String::new();
        for m in &new_m {
            combined.push_str(&m.to_string());
            combined.push('\n');
        }
        combined.push_str("\u{F0001}\u{F0EFF}\u{F0FFF}日本語");
        for sample in [
            combined.as_str(),
            "plain ascii prompt without any marks",
            "only unrelated PUA \u{F0001} and \u{F0FFF} here",
        ] {
            let expected = old_unmark_literals(sample, &tags);
            assert_eq!(unmark_literals(sample, &tags), expected);
            assert_eq!(matcher.unmark_str(sample), expected);
            assert_eq!(matcher.unmark_owned(sample.to_string()), expected);
        }
    }

    #[test]
    fn literal_matcher_preserves_exact_semantics_for_overlapping_and_prefix_tags() {
        // Case 1: prefix-only overlap (exact AC path)
        let prefix_tags = literal_tags(&["<think>extra".into(), "<|im_start|>long".into(), "<|im_start|>".into()]);
        let prefix_matcher = LiteralMatcher::new(prefix_tags.clone());
        assert!(prefix_matcher.all.ac_exact);
        let cases = [
            "<think>extra<think><|im_start|>long<|im_start|>",
            "<|im_start|><|im_start|>long<think><think>extra",
        ];
        for s in cases {
            assert_eq!(prefix_matcher.all.mark_str(s), old_mark(s, &prefix_tags));
        }

        // Case 2: cross-boundary overlapping tags (e.g. "bcde" and "ab", "aba" and "ba", equal-len "bc" and "ab")
        // where LeftmostLongest would diverge from sequential longest-first: ac_exact must be false and fallback exact.
        let overlap_tags = literal_tags(&["bcde".into(), "ab".into(), "aba".into(), "ba".into(), "bc".into(), "cd".into()]);
        let overlap_matcher = LiteralMatcher::new(overlap_tags.clone());
        assert!(!overlap_matcher.all.ac_exact);
        for s in ["abcde", "baba", "ababa", "abcd", "abcbabacde", "plain", "ababababa"] {
            assert_eq!(overlap_matcher.all.mark_str(s), old_mark(s, &overlap_tags), "input={s:?}");
            let marked = overlap_matcher.all.mark_str(s);
            assert_eq!(overlap_matcher.unmark_str(&marked), old_unmark_literals(&marked, &overlap_tags));
        }

        // Case 3: custom tags with mixed UTF-8 lead bytes (non-0xF3 fallback in unmark)
        let mixed_tags = vec![("<alpha>".into(), '\u{E001}'), ("<beta>".into(), '\u{F0E01}')];
        let mixed_matcher = LiteralMatcher::new(mixed_tags.clone());
        assert_eq!(mixed_matcher.mark_lead, None);
        let s = "x <alpha> y <beta> z";
        let marked = mixed_matcher.all.mark_str(s);
        assert_eq!(marked, old_mark(s, &mixed_tags));
        assert_eq!(mixed_matcher.unmark_owned(marked.clone()), old_unmark_literals(&marked, &mixed_tags));
    }
}
