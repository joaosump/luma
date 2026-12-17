//! POST /v1/messages and /v1/messages/count_tokens for the Qwen3.8 family: Anthropic Messages API translation over
//! the shared Qwen prompt pipeline (`Qwen::prepare`) and multi-pass runner (`chat::run_events`).

use std::collections::HashSet;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

use axum::body::{Body, Bytes};
use axum::http::{HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use serde_json::{Map, Value, json};
use tokio::sync::mpsc;
use tokio_stream::StreamExt;

use super::chat::{self, CTX_SLACK, GenJob, GenOut};
use super::parser::{Event as PEvent, OutputParser};
use super::pyjson;
use super::request::{self, BadRequest, Obj};
use crate::server::AppState;
use crate::server::engine;

const ANTHROPIC_MAX_STOP: usize = 16;

fn err(status: StatusCode, kind: &str, msg: impl Into<String>) -> Response {
    (status, axum::Json(json!({"type": "error", "error": {"type": kind, "message": msg.into()}}))).into_response()
}

fn bad(msg: impl Into<String>) -> Response {
    err(StatusCode::BAD_REQUEST, "invalid_request_error", msg)
}

fn vision_err((status, msg): (StatusCode, String)) -> Response {
    let kind = match status {
        StatusCode::BAD_REQUEST => "invalid_request_error",
        StatusCode::SERVICE_UNAVAILABLE => "overloaded_error",
        _ => "api_error",
    };
    err(status, kind, msg)
}

fn sse_frame(event: &str, data: &Value) -> String {
    format!("event: {event}\ndata: {}\n\n", serde_json::to_string(data).unwrap_or_default())
}

/// Parse Anthropic `max_tokens` (required integer >= 1).
fn parse_max_tokens(req: &Obj) -> Result<usize, String> {
    let Some(v) = req.get("max_tokens").filter(|v| !v.is_null()) else {
        return Err("max_tokens: field required".into());
    };
    match v {
        Value::Number(n) => {
            let Some(i) = n.as_i64() else {
                return Err(format!("max_tokens must be an integer >= 1, not {n}"));
            };
            if i < 1 {
                return Err(format!("max_tokens must be >= 1, got {i}"));
            }
            Ok(i as usize)
        }
        other => Err(format!("max_tokens must be an integer >= 1, not {other}")),
    }
}

/// Parse Anthropic `stop_sequences` (up to 16 strings; empty strings omitted).
fn stop_sequences(req: &Obj) -> Result<Vec<String>, String> {
    match req.get("stop_sequences") {
        None | Some(Value::Null) => Ok(vec![]),
        Some(Value::Array(a)) => {
            if a.len() > ANTHROPIC_MAX_STOP {
                return Err(format!("stop_sequences takes at most {ANTHROPIC_MAX_STOP} strings"));
            }
            let mut out = Vec::with_capacity(a.len());
            for item in a {
                let Some(s) = item.as_str() else {
                    return Err("stop_sequences must be a list of strings".into());
                };
                if !s.is_empty() {
                    out.push(s.to_string());
                }
            }
            Ok(out)
        }
        Some(_) => Err("stop_sequences must be a list of strings".into()),
    }
}

/// Convert Anthropic `system` (string or list of text blocks) to a system prompt string.
fn parse_system(v: &Value) -> Result<Option<String>, String> {
    match v {
        Value::Null => Ok(None),
        Value::String(s) => Ok((!s.is_empty()).then(|| s.clone())),
        Value::Array(blocks) => {
            let mut parts = Vec::new();
            for (i, b) in blocks.iter().enumerate() {
                let Some(o) = b.as_object() else {
                    return Err(format!("system[{i}] must be a content block object"));
                };
                match o.get("type").and_then(Value::as_str) {
                    Some("text") => {
                        let Some(t) = o.get("text").and_then(Value::as_str) else {
                            return Err(format!("system[{i}].text must be a string"));
                        };
                        if !t.is_empty() {
                            parts.push(t);
                        }
                    }
                    Some("image") => {
                        return Err(format!("system[{i}]: a system message cannot contain images; send the image in a user message"));
                    }
                    Some(other) => {
                        return Err(format!("system[{i}]: unsupported block type {other:?} in system"));
                    }
                    None => {
                        return Err(format!("system[{i}]: missing block type"));
                    }
                }
            }
            Ok((!parts.is_empty()).then(|| parts.join("\n\n")))
        }
        _ => Err("system must be a string or a list of text blocks".into()),
    }
}

/// Validate an Anthropic image block (already understood by `request::image_source`).
fn validate_image_block(o: &Obj, ctx: &str) -> Result<Value, String> {
    let Some(src) = o.get("source").and_then(Value::as_object) else {
        return Err(format!("{ctx}: image block requires a \"source\" object"));
    };
    match src.get("type").and_then(Value::as_str) {
        Some("base64") => {
            if src.get("data").and_then(Value::as_str).is_none() {
                return Err(format!("{ctx}: base64 image source requires \"data\" string"));
            }
        }
        Some("url") => {
            if src.get("url").and_then(Value::as_str).is_none() {
                return Err(format!("{ctx}: url image source requires \"url\" string"));
            }
        }
        Some(other) => return Err(format!("{ctx}: unsupported image source type {other:?}")),
        None => return Err(format!("{ctx}: image source missing \"type\"")),
    }
    Ok(Value::Object(o.clone()))
}

/// Convert a `tool_result` block's `content` (string, null/absent, or list of text/image blocks).
fn tool_result_content(v: Option<&Value>, ctx: &str) -> Result<Value, String> {
    match v {
        None | Some(Value::Null) => Ok(json!("")),
        Some(Value::String(s)) => Ok(json!(s)),
        Some(Value::Array(blocks)) => {
            let mut has_image = false;
            let mut parts = Vec::with_capacity(blocks.len());
            for (j, b) in blocks.iter().enumerate() {
                let Some(o) = b.as_object() else {
                    return Err(format!("{ctx}.content[{j}] must be a block object"));
                };
                match o.get("type").and_then(Value::as_str) {
                    Some("text") => {
                        let Some(t) = o.get("text").and_then(Value::as_str) else {
                            return Err(format!("{ctx}.content[{j}].text must be a string"));
                        };
                        parts.push(json!({"type": "text", "text": t}));
                    }
                    Some("image") => {
                        has_image = true;
                        parts.push(validate_image_block(o, &format!("{ctx}.content[{j}]"))?);
                    }
                    Some("document") => {
                        if let Some(t) = document_text(o) {
                            parts.push(json!({"type": "text", "text": t}));
                        } else {
                            return Err(format!("{ctx}.content[{j}]: binary document blocks are not supported by this server"));
                        }
                    }
                    Some(other) => {
                        return Err(format!("{ctx}.content[{j}]: unsupported tool_result block type {other:?}"));
                    }
                    None => return Err(format!("{ctx}.content[{j}]: missing block type")),
                }
            }
            if has_image {
                Ok(Value::Array(parts))
            } else {
                let joined: String = parts.iter().filter_map(|p| p.get("text").and_then(Value::as_str)).collect();
                Ok(Value::String(joined))
            }
        }
        Some(_) => Err(format!("{ctx}.content must be a string or a list of content blocks")),
    }
}

fn document_text(o: &Obj) -> Option<String> {
    let src = o.get("source")?.as_object()?;
    if src.get("type").and_then(Value::as_str) == Some("text") {
        src.get("data").and_then(Value::as_str).map(str::to_string)
    } else {
        None
    }
}

fn flush_user_parts(out_msgs: &mut Vec<Value>, parts: &mut Vec<Value>, has_image: &mut bool) {
    if parts.is_empty() {
        return;
    }
    let taken = std::mem::take(parts);
    let content = if std::mem::replace(has_image, false) {
        Value::Array(taken)
    } else {
        let joined: String = taken.iter().filter_map(|p| p.get("text").and_then(Value::as_str)).collect();
        Value::String(joined)
    };
    out_msgs.push(json!({"role": "user", "content": content}));
}

/// Translate an Anthropic `/v1/messages` request body into the OpenAI-shaped `Obj` accepted by `Qwen::prepare`.
fn anthropic_to_openai(req: &Obj) -> Result<Obj, String> {
    let mut out = Obj::new();
    let mut out_msgs: Vec<Value> = Vec::new();

    if let Some(sys) = req.get("system") {
        if let Some(s) = parse_system(sys)? {
            out_msgs.push(json!({"role": "system", "content": s}));
        }
    }

    let Some(msgs) = req.get("messages").and_then(Value::as_array) else {
        return Err("messages must be a non-empty list of objects".into());
    };
    if msgs.is_empty() {
        return Err("messages must be a non-empty list of objects".into());
    }

    for (i, m) in msgs.iter().enumerate() {
        let Some(mo) = m.as_object() else {
            return Err(format!("messages[{i}] must be an object"));
        };
        let Some(role) = mo.get("role").and_then(Value::as_str) else {
            return Err(format!("messages[{i}].role must be \"user\" or \"assistant\""));
        };
        let Some(content) = mo.get("content") else {
            return Err(format!("messages[{i}].content is required"));
        };

        match role {
            "user" => match content {
                Value::String(s) => out_msgs.push(json!({"role": "user", "content": s})),
                Value::Array(blocks) => {
                    let mut parts: Vec<Value> = Vec::new();
                    let mut has_image = false;
                    for (j, b) in blocks.iter().enumerate() {
                        let Some(o) = b.as_object() else {
                            return Err(format!("messages[{i}].content[{j}] must be an object"));
                        };
                        match o.get("type").and_then(Value::as_str) {
                            Some("tool_result") => {
                                flush_user_parts(&mut out_msgs, &mut parts, &mut has_image);
                                let Some(id) = o.get("tool_use_id").and_then(Value::as_str).filter(|s| !s.is_empty()) else {
                                    return Err(format!("messages[{i}].content[{j}]: tool_result requires non-empty \"tool_use_id\""));
                                };
                                let tc = tool_result_content(o.get("content"), &format!("messages[{i}].content[{j}]"))?;
                                out_msgs.push(json!({"role": "tool", "tool_call_id": id, "content": tc}));
                            }
                            Some("text") => {
                                let Some(t) = o.get("text").and_then(Value::as_str) else {
                                    return Err(format!("messages[{i}].content[{j}].text must be a string"));
                                };
                                parts.push(json!({"type": "text", "text": t}));
                            }
                            Some("image") => {
                                has_image = true;
                                parts.push(validate_image_block(o, &format!("messages[{i}].content[{j}]"))?);
                            }
                            Some("document") => {
                                if let Some(t) = document_text(o) {
                                    parts.push(json!({"type": "text", "text": t}));
                                } else {
                                    return Err(format!("messages[{i}].content[{j}]: binary document blocks are not supported by this server"));
                                }
                            }
                            Some(other) => {
                                return Err(format!("messages[{i}].content[{j}]: unsupported user block type {other:?}"));
                            }
                            None => return Err(format!("messages[{i}].content[{j}]: missing block type")),
                        }
                    }
                    flush_user_parts(&mut out_msgs, &mut parts, &mut has_image);
                }
                _ => return Err(format!("messages[{i}].content must be a string or a list of content blocks")),
            },
            "assistant" => match content {
                Value::String(s) => out_msgs.push(json!({"role": "assistant", "content": s})),
                Value::Array(blocks) => {
                    let mut reasoning = String::new();
                    let mut parts: Vec<Value> = Vec::new();
                    let mut has_image = false;
                    let mut tool_calls: Vec<Value> = Vec::new();
                    for (j, b) in blocks.iter().enumerate() {
                        let Some(o) = b.as_object() else {
                            return Err(format!("messages[{i}].content[{j}] must be an object"));
                        };
                        match o.get("type").and_then(Value::as_str) {
                            Some("thinking") => {
                                if let Some(t) = o.get("thinking").and_then(Value::as_str) {
                                    if !t.is_empty() {
                                        if !reasoning.is_empty() {
                                            reasoning.push('\n');
                                        }
                                        reasoning.push_str(t);
                                    }
                                }
                            }
                            Some("redacted_thinking") => {}
                            Some("text") => {
                                let Some(t) = o.get("text").and_then(Value::as_str) else {
                                    return Err(format!("messages[{i}].content[{j}].text must be a string"));
                                };
                                parts.push(json!({"type": "text", "text": t}));
                            }
                            Some("image") => {
                                has_image = true;
                                parts.push(validate_image_block(o, &format!("messages[{i}].content[{j}]"))?);
                            }
                            Some("tool_use") => {
                                let Some(name) = o.get("name").and_then(Value::as_str).filter(|s| !s.is_empty()) else {
                                    return Err(format!("messages[{i}].content[{j}]: tool_use requires non-empty \"name\""));
                                };
                                let id = o.get("id").and_then(Value::as_str).unwrap_or("");
                                let input = match o.get("input") {
                                    None | Some(Value::Null) => json!({}),
                                    Some(v @ Value::Object(_)) => v.clone(),
                                    Some(_) => return Err(format!("messages[{i}].content[{j}].input must be a JSON object")),
                                };
                                tool_calls.push(json!({
                                    "id": id,
                                    "type": "function",
                                    "function": {"name": name, "arguments": input}
                                }));
                            }
                            Some(other) => {
                                return Err(format!("messages[{i}].content[{j}]: unsupported assistant block type {other:?}"));
                            }
                            None => return Err(format!("messages[{i}].content[{j}]: missing block type")),
                        }
                    }
                    let mut msg = Obj::new();
                    msg.insert("role".into(), json!("assistant"));
                    let c = if has_image {
                        Value::Array(parts)
                    } else {
                        let joined: String = parts.iter().filter_map(|p| p.get("text").and_then(Value::as_str)).collect();
                        Value::String(joined)
                    };
                    msg.insert("content".into(), c);
                    if !reasoning.is_empty() {
                        msg.insert("reasoning_content".into(), Value::String(reasoning));
                    }
                    if !tool_calls.is_empty() {
                        msg.insert("tool_calls".into(), Value::Array(tool_calls));
                    }
                    out_msgs.push(Value::Object(msg));
                }
                _ => return Err(format!("messages[{i}].content must be a string or a list of content blocks")),
            },
            other => return Err(format!("messages[{i}].role must be \"user\" or \"assistant\", got {other:?}")),
        }
    }
    out.insert("messages".into(), Value::Array(out_msgs));

    if let Some(tools_v) = req.get("tools").filter(|v| !v.is_null()) {
        let Some(arr) = tools_v.as_array() else {
            return Err("tools must be a list of tool objects".into());
        };
        let mut out_tools = Vec::with_capacity(arr.len());
        for (i, t) in arr.iter().enumerate() {
            let Some(o) = t.as_object() else {
                return Err(format!("tools[{i}] must be an object"));
            };
            // Skip Anthropic server-side tools (e.g. web_search_20250305) that declare no input_schema
            if o.get("input_schema").is_none() && o.get("type").and_then(Value::as_str).is_some_and(|ty| ty.starts_with("web_search")) {
                continue;
            }
            let Some(name) = o.get("name").and_then(Value::as_str).filter(|s| !s.is_empty()) else {
                return Err(format!("tools[{i}] requires a non-empty \"name\""));
            };
            let schema = match o.get("input_schema") {
                None | Some(Value::Null) => json!({"type": "object", "properties": {}}),
                Some(v @ Value::Object(_)) => v.clone(),
                Some(_) => return Err(format!("tools[{i}] ({name}): \"input_schema\" must be a JSON object")),
            };
            let mut func = Obj::new();
            func.insert("name".into(), json!(name));
            if let Some(desc) = o.get("description").filter(|d| d.is_string()) {
                func.insert("description".into(), desc.clone());
            }
            func.insert("parameters".into(), schema);
            out_tools.push(json!({"type": "function", "function": Value::Object(func)}));
        }
        if !out_tools.is_empty() {
            out.insert("tools".into(), Value::Array(out_tools));
        }
    }

    if let Some(tc) = req.get("tool_choice").filter(|v| !v.is_null()) {
        let Some(o) = tc.as_object() else {
            return Err("tool_choice must be an object".into());
        };
        match o.get("type").and_then(Value::as_str) {
            Some("auto" | "any" | "none") => {}
            Some("tool") => {
                if o.get("name").and_then(Value::as_str).is_none_or(str::is_empty) {
                    return Err("tool_choice with type \"tool\" requires a non-empty \"name\"".into());
                }
            }
            Some(other) => return Err(format!("unknown tool_choice.type {other:?}: use \"auto\", \"any\", \"none\", or \"tool\"")),
            None => return Err("tool_choice.type is required".into()),
        }
        out.insert("tool_choice".into(), tc.clone());
    }

    if let Some(oc) = req.get("output_config").filter(|v| !v.is_null()) {
        let Some(o) = oc.as_object() else {
            return Err("output_config must be an object".into());
        };
        if let Some(effort) = o.get("effort").filter(|v| !v.is_null()) {
            out.insert("reasoning_effort".into(), effort.clone());
        }
    }

    if let Some(thinking) = req.get("thinking").filter(|v| !v.is_null()) {
        out.insert("thinking".into(), thinking.clone());
    }

    Ok(out)
}

pub async fn count_tokens(st: Arc<AppState>, body: Bytes) -> Response {
    let qwen = st.qwen.clone().expect("qwen family");
    let q_b = qwen.clone();
    let super::Prepared { mut conv, ids, .. } = match tokio::task::spawn_blocking(move || {
        let req: Obj = match serde_json::from_slice::<Value>(&body) {
            Ok(Value::Object(o)) => o,
            Ok(_) => return Err(bad("the request body must be a JSON object")),
            Err(e) => return Err(bad(format!("invalid JSON request: {e}"))),
        };
        let openai_req = anthropic_to_openai(&req).map_err(bad)?;
        q_b.prepare(&openai_req).map_err(|BadRequest(m)| bad(m))
    })
    .await
    {
        Ok(Ok(p)) => p,
        Ok(Err(r)) => return r,
        Err(e) => return err(StatusCode::INTERNAL_SERVER_ERROR, "api_error", format!("token counting failed: {e}")),
    };
    let ids = if conv.images.is_empty() {
        ids
    } else {
        match chat::encode_images_raw(&qwen, ids, std::mem::take(&mut conv.images)).await {
            Ok((ids, _)) => ids,
            Err(e) => return vision_err(e),
        }
    };
    axum::Json(json!({"input_tokens": ids.len()})).into_response()
}

pub async fn messages(st: Arc<AppState>, body: Bytes) -> Response {
    let qwen = st.qwen.clone().expect("qwen family");
    let st_b = st.clone();
    let q_b = qwen.clone();
    let prep = match tokio::task::spawn_blocking(move || {
        let req: Obj = match serde_json::from_slice::<Value>(&body) {
            Ok(Value::Object(o)) => o,
            Ok(_) => return Err(bad("the request body must be a JSON object")),
            Err(e) => return Err(bad(format!("invalid JSON request: {e}"))),
        };
        let max_req = parse_max_tokens(&req).map_err(bad)?;
        let stops = stop_sequences(&req).map_err(bad)?;
        let samp = chat::sampling(&st_b, &req).map_err(bad)?;
        let stream = match req.get("stream") {
            None | Some(Value::Null) => false,
            Some(Value::Bool(b)) => *b,
            Some(other) => return Err(bad(format!("stream must be a boolean, not {other}"))),
        };
        let openai_req = anthropic_to_openai(&req).map_err(bad)?;
        let budget = chat::reasoning_budget(&openai_req).map_err(bad)?;
        let prepared = q_b.prepare(&openai_req).map_err(|BadRequest(m)| bad(m))?;
        let model = req.get("model").and_then(Value::as_str).filter(|m| !m.is_empty()).map_or_else(|| st_b.cfg.model_name.clone(), str::to_string);
        let ablate = req.get("ablate").and_then(Value::as_bool);
        let parser_tools = request::with_history_tools(prepared.conv.tools.as_deref(), &openai_req);
        Ok((prepared, max_req, stops, samp, stream, budget, model, ablate, parser_tools))
    })
    .await
    {
        Ok(Ok(x)) => x,
        Ok(Err(r)) => return r,
        Err(e) => return err(StatusCode::INTERNAL_SERVER_ERROR, "api_error", format!("prompt preparation failed: {e}")),
    };
    let (super::Prepared { mut conv, force, prompt, ids }, max_req, stops, samp, stream, budget, model, ablate, parser_tools) = prep;
    tracing::debug!(prompt, "rendered prompt (anthropic)");
    let n_images = conv.images.len();
    let (ids, images) = if n_images == 0 {
        (ids, vec![])
    } else {
        match chat::encode_images_raw(&qwen, ids, std::mem::take(&mut conv.images)).await {
            Ok(x) => x,
            Err(e) => return vision_err(e),
        }
    };
    let thinking = conv.kwargs.thinking();
    let ctx = st.cfg.ctx;
    let room = ctx as i64 - CTX_SLACK as i64 - ids.len() as i64;
    if room < 1 {
        return bad(format!(
            "request exceeds the context window: prompt ({} tokens) leaves no room to answer in the context ({ctx}); requests are never truncated",
            ids.len()
        ));
    }
    let max_new = if (max_req as i64) > room {
        tracing::info!("max_tokens {max_req} shortened to {room}: the prompt ({} tokens) leaves that much of the context ({ctx})", ids.len());
        room as usize
    } else {
        max_req
    };
    let id = engine::request_id("msg_");
    let prompt_tokens = ids.len();
    tracing::info!(
        %id, %model, stream, thinking, effort = ?conv.kwargs.reasoning_effort, messages = conv.messages.len(),
        tools = conv.tools.as_ref().map_or(0, Vec::len), images = n_images, prompt_tokens, max_new,
        temperature = samp.temperature, top_p = samp.top_p, top_k = samp.top_k, "request (anthropic)"
    );
    let job = GenJob {
        st: st.clone(),
        qwen,
        ids,
        images: Arc::new(images),
        thinking,
        parser: OutputParser::new(thinking, parser_tools.as_deref(), true, false),
        max_new,
        budget,
        force,
        stops,
        samp,
        progress: false,
        ablate,
        id: id.clone(),
    };
    let (tx, rx) = mpsc::channel::<GenOut>(256);
    tokio::spawn(chat::run_events(job, tx));
    if stream {
        sse_messages(st, id, model, prompt_tokens, rx)
    } else {
        collect_messages(id, model, prompt_tokens, rx).await
    }
}

fn stop_reason_of(finish: &'static str, stop_sequence: Option<String>, whole_tool_calls: bool) -> (&'static str, Option<String>) {
    if let Some(s) = stop_sequence {
        ("stop_sequence", Some(s))
    } else if whole_tool_calls && finish == "stop" {
        ("tool_use", None)
    } else if finish == "length" {
        ("max_tokens", None)
    } else {
        ("end_turn", None)
    }
}

enum ActiveBlock {
    Thinking,
    Text,
    ToolUse { id: String },
}

struct SseState {
    id: String,
    model: String,
    pt: usize,
    started: bool,
    active: Option<ActiveBlock>,
    index: usize,
    total_calls: usize,
    streamed: HashSet<String>,
    finished_calls: HashSet<String>,
}

impl SseState {
    fn new(id: String, model: String, pt: usize) -> Self {
        Self {
            id,
            model,
            pt,
            started: false,
            active: None,
            index: 0,
            total_calls: 0,
            streamed: HashSet::new(),
            finished_calls: HashSet::new(),
        }
    }

    fn emit_start(&mut self, cached: usize, out: &mut String) {
        if std::mem::replace(&mut self.started, true) {
            return;
        }
        let cached = cached.min(self.pt);
        *out += &sse_frame(
            "message_start",
            &json!({
                "type": "message_start",
                "message": {
                    "id": self.id,
                    "type": "message",
                    "role": "assistant",
                    "model": self.model,
                    "content": [],
                    "stop_reason": null,
                    "stop_sequence": null,
                    "usage": {
                        "input_tokens": self.pt.saturating_sub(cached),
                        "cache_creation_input_tokens": 0,
                        "cache_read_input_tokens": cached,
                        "output_tokens": 0,
                        "service_tier": "standard"
                    }
                }
            }),
        );
        *out += &sse_frame("ping", &json!({"type": "ping"}));
    }

    fn close_block(&mut self, out: &mut String) {
        let Some(kind) = self.active.take() else { return };
        let idx = self.index;
        if matches!(kind, ActiveBlock::Thinking) {
            *out += &sse_frame(
                "content_block_delta",
                &json!({"type": "content_block_delta", "index": idx, "delta": {"type": "signature_delta", "signature": self.id}}),
            );
        }
        *out += &sse_frame("content_block_stop", &json!({"type": "content_block_stop", "index": idx}));
        self.index += 1;
    }

    fn push_event(&mut self, ev: PEvent, out: &mut String) {
        match ev {
            PEvent::Reasoning(t) if !t.is_empty() => {
                if !matches!(self.active, Some(ActiveBlock::Thinking)) {
                    self.close_block(out);
                    let idx = self.index;
                    *out += &sse_frame(
                        "content_block_start",
                        &json!({"type": "content_block_start", "index": idx, "content_block": {"type": "thinking", "thinking": ""}}),
                    );
                    self.active = Some(ActiveBlock::Thinking);
                }
                let idx = self.index;
                *out += &sse_frame(
                    "content_block_delta",
                    &json!({"type": "content_block_delta", "index": idx, "delta": {"type": "thinking_delta", "thinking": t}}),
                );
            }
            PEvent::Content(t) if !t.is_empty() => {
                if !matches!(self.active, Some(ActiveBlock::Text)) {
                    self.close_block(out);
                    let idx = self.index;
                    *out += &sse_frame(
                        "content_block_start",
                        &json!({"type": "content_block_start", "index": idx, "content_block": {"type": "text", "text": ""}}),
                    );
                    self.active = Some(ActiveBlock::Text);
                }
                let idx = self.index;
                *out += &sse_frame(
                    "content_block_delta",
                    &json!({"type": "content_block_delta", "index": idx, "delta": {"type": "text_delta", "text": t}}),
                );
            }
            PEvent::Reasoning(_) | PEvent::Content(_) => {}
            PEvent::ToolStart { id, name } => {
                self.close_block(out);
                self.streamed.insert(id.clone());
                self.total_calls += 1;
                let idx = self.index;
                *out += &sse_frame(
                    "content_block_start",
                    &json!({"type": "content_block_start", "index": idx, "content_block": {"type": "tool_use", "id": id, "name": name, "input": {}}}),
                );
                self.active = Some(ActiveBlock::ToolUse { id });
            }
            PEvent::ToolArgs { id, text } if !text.is_empty() => {
                if matches!(&self.active, Some(ActiveBlock::ToolUse { id: cur }) if cur == &id) {
                    let idx = self.index;
                    *out += &sse_frame(
                        "content_block_delta",
                        &json!({"type": "content_block_delta", "index": idx, "delta": {"type": "input_json_delta", "partial_json": text}}),
                    );
                }
            }
            PEvent::ToolArgs { .. } => {}
            PEvent::ToolCall(c) if self.streamed.contains(&c.id) => {
                self.finished_calls.insert(c.id.clone());
                if matches!(&self.active, Some(ActiveBlock::ToolUse { id: cur }) if cur == &c.id) {
                    self.close_block(out);
                }
            }
            PEvent::ToolCall(c) => {
                self.close_block(out);
                self.total_calls += 1;
                let idx = self.index;
                *out += &sse_frame(
                    "content_block_start",
                    &json!({"type": "content_block_start", "index": idx, "content_block": {"type": "tool_use", "id": c.id, "name": c.name, "input": {}}}),
                );
                let partial = pyjson::dumps(&Value::Object(c.arguments), false);
                *out += &sse_frame(
                    "content_block_delta",
                    &json!({"type": "content_block_delta", "index": idx, "delta": {"type": "input_json_delta", "partial_json": partial}}),
                );
                *out += &sse_frame("content_block_stop", &json!({"type": "content_block_stop", "index": idx}));
                self.index += 1;
            }
        }
    }

    fn finish(&mut self, finish: &'static str, stop_sequence: Option<String>, completion_tokens: usize, cached: usize, out: &mut String) {
        let cached = cached.min(self.pt);
        self.emit_start(cached, out);
        self.close_block(out);
        let whole = self.total_calls > 0 && self.streamed.iter().all(|k| self.finished_calls.contains(k));
        let (stop_reason, stop_seq) = stop_reason_of(finish, stop_sequence, whole);
        *out += &sse_frame(
            "message_delta",
            &json!({
                "type": "message_delta",
                "delta": {"stop_reason": stop_reason, "stop_sequence": stop_seq},
                "usage": {
                    "input_tokens": self.pt.saturating_sub(cached),
                    "cache_creation_input_tokens": 0,
                    "cache_read_input_tokens": cached,
                    "output_tokens": completion_tokens
                }
            }),
        );
        *out += &sse_frame("message_stop", &json!({"type": "message_stop"}));
    }
}

fn sse_messages(st: Arc<AppState>, id: String, model: String, pt: usize, rx: mpsc::Receiver<GenOut>) -> Response {
    let ended = Arc::new(AtomicBool::new(false));
    let seen = ended.clone();
    let mut state = SseState::new(id, model, pt);
    let events = tokio_stream::wrappers::ReceiverStream::new(rx)
        .map(move |o| {
            let mut s = String::new();
            match o {
                GenOut::Admitted { cached } => state.emit_start(cached, &mut s),
                GenOut::Progress(_) => {}
                GenOut::Event(ev) => {
                    state.emit_start(0, &mut s);
                    state.push_event(ev, &mut s);
                }
                GenOut::Done { finish, stop_sequence, completion_tokens, cached, .. } => {
                    seen.store(true, Relaxed);
                    state.finish(finish, stop_sequence, completion_tokens, cached, &mut s);
                }
                GenOut::Error(e) => {
                    seen.store(true, Relaxed);
                    s += &sse_frame("error", &json!({"type": "error", "error": {"type": "api_error", "message": format!("engine error: {e}")}}));
                }
            }
            Ok::<_, std::io::Error>(s)
        })
        .filter(|r| !r.as_ref().is_ok_and(String::is_empty));
    let tail = tokio_stream::iter([()]).map(move |_| {
        let mut s = String::new();
        if !ended.load(Relaxed) {
            s += &sse_frame("error", &json!({"type": "error", "error": {"type": "api_error", "message": "the request ended without an answer"}}));
        }
        Ok(s)
    });
    let events = events.chain(tail.filter(|r| !r.as_ref().is_ok_and(String::is_empty)));
    let events = events.timeout(st.cfg.keepalive).map(|r| r.unwrap_or_else(|_| Ok(sse_frame("ping", &json!({"type": "ping"})))));
    let mut res = Response::new(Body::from_stream(events));
    let h = res.headers_mut();
    h.insert(header::CONTENT_TYPE, HeaderValue::from_static("text/event-stream; charset=utf-8"));
    h.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    h.insert("x-accel-buffering", HeaderValue::from_static("no"));
    res
}

async fn collect_messages(id: String, model: String, pt: usize, mut rx: mpsc::Receiver<GenOut>) -> Response {
    let mut blocks: Vec<Value> = Vec::new();
    let mut cur_thinking = String::new();
    let mut cur_text = String::new();
    let mut active_tool: Option<(String, String, String)> = None;
    let mut streamed: HashSet<String> = HashSet::new();
    let mut finished_calls: HashSet<String> = HashSet::new();
    let mut total_calls = 0usize;
    let mut done_info: Option<(&'static str, Option<String>, usize, usize)> = None;

    let flush_text_thinking = |blocks: &mut Vec<Value>, cur_thinking: &mut String, cur_text: &mut String, id: &str| {
        if !cur_thinking.is_empty() {
            let t = std::mem::take(cur_thinking);
            blocks.push(json!({"type": "thinking", "thinking": t, "signature": id}));
        }
        if !cur_text.is_empty() {
            let t = std::mem::take(cur_text);
            blocks.push(json!({"type": "text", "text": t}));
        }
    };

    while let Some(o) = rx.recv().await {
        match o {
            GenOut::Admitted { .. } | GenOut::Progress(_) => {}
            GenOut::Event(ev) => match ev {
                PEvent::Reasoning(t) if !t.is_empty() => {
                    if !cur_text.is_empty() {
                        blocks.push(json!({"type": "text", "text": std::mem::take(&mut cur_text)}));
                    }
                    cur_thinking.push_str(&t);
                }
                PEvent::Content(t) if !t.is_empty() => {
                    if !cur_thinking.is_empty() {
                        blocks.push(json!({"type": "thinking", "thinking": std::mem::take(&mut cur_thinking), "signature": id}));
                    }
                    cur_text.push_str(&t);
                }
                PEvent::Reasoning(_) | PEvent::Content(_) => {}
                PEvent::ToolStart { id: cid, name } => {
                    flush_text_thinking(&mut blocks, &mut cur_thinking, &mut cur_text, &id);
                    streamed.insert(cid.clone());
                    total_calls += 1;
                    active_tool = Some((cid, name, String::new()));
                }
                PEvent::ToolArgs { id: cid, text } => {
                    if let Some((cur_id, _, args)) = &mut active_tool {
                        if *cur_id == cid {
                            args.push_str(&text);
                        }
                    }
                }
                PEvent::ToolCall(c) => {
                    flush_text_thinking(&mut blocks, &mut cur_thinking, &mut cur_text, &id);
                    if streamed.contains(&c.id) {
                        finished_calls.insert(c.id.clone());
                        if active_tool.as_ref().is_some_and(|(cur_id, _, _)| cur_id == &c.id) {
                            active_tool = None;
                        }
                    } else {
                        total_calls += 1;
                    }
                    blocks.push(json!({"type": "tool_use", "id": c.id, "name": c.name, "input": Value::Object(c.arguments)}));
                }
            },
            GenOut::Done { finish, stop_sequence, completion_tokens, cached, .. } => {
                done_info = Some((finish, stop_sequence, completion_tokens, cached));
            }
            GenOut::Error(e) => return err(StatusCode::INTERNAL_SERVER_ERROR, "api_error", format!("engine error: {e}")),
        }
    }

    let Some((finish, stop_sequence, completion_tokens, cached)) = done_info else {
        return err(StatusCode::INTERNAL_SERVER_ERROR, "api_error", "the request ended without an answer");
    };
    flush_text_thinking(&mut blocks, &mut cur_thinking, &mut cur_text, &id);
    // Drop an unfinished tool_use unless its streamed arguments already form a valid JSON object (#211)
    if let Some((cid, name, args)) = active_tool.take() {
        if let Ok(Value::Object(map)) = serde_json::from_str::<Value>(&args) {
            finished_calls.insert(cid.clone());
            blocks.push(json!({"type": "tool_use", "id": cid, "name": name, "input": Value::Object(map)}));
        }
    }
    let whole = total_calls > 0 && streamed.iter().all(|k| finished_calls.contains(k));
    let (stop_reason, stop_seq) = stop_reason_of(finish, stop_sequence, whole);
    let cached = cached.min(pt);
    let mut out = Map::new();
    out.insert("id".into(), json!(id));
    out.insert("type".into(), json!("message"));
    out.insert("role".into(), json!("assistant"));
    out.insert("model".into(), json!(model));
    out.insert("content".into(), Value::Array(blocks));
    out.insert("stop_reason".into(), json!(stop_reason));
    out.insert("stop_sequence".into(), match stop_seq {
        Some(s) => Value::String(s),
        None => Value::Null,
    });
    out.insert(
        "usage".into(),
        json!({
            "input_tokens": pt.saturating_sub(cached),
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": cached,
            "output_tokens": completion_tokens
        }),
    );
    axum::Json(Value::Object(out)).into_response()
}
