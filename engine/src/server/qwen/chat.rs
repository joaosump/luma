//! POST /v1/chat/completions for the Qwen family: Strata's `_openai` / `Service.run` / `openai_chunks` /
//! `openai_collect` on top of the engine thread. Thinking is split into `reasoning_content`, tool calls stream as
//! OpenAI `tool_calls` deltas, and the thinking is closed early enough to leave the answer room (Strata 0.1.45
//! answer room, #123 budgets, #984), a forced `tool_choice` opens its call after the thinking, a token repeated 256
//! times ends the reply (#606), and `stop` strings cut the answer.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use axum::body::{Body, Bytes};
use axum::http::{HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use serde_json::{Map, Value, json};
use tokio::sync::mpsc;
use tokio_stream::StreamExt;

use super::parser::{Event as PEvent, OutputParser, State, THINK_END};
use super::pyjson;
use super::request::{self, BadRequest, Obj};
use super::tokenizer::Detokenizer;
use super::vision::VisionError;
use crate::qwen::image::QwenImage;
use crate::server::engine::{self, Event, Finish, GenParams};
use crate::server::{AppState, Timing};

/// The positions a request leaves free past prompt + max_new: the engine's speculative verify window writes up to 8
/// cells past the position (qwen::serve: prompt + 9 < context). `strata --serve` kept 8, one fewer: a prompt of
/// context - 9 tokens passed this check and then failed in the engine with a 500.
pub(super) const CTX_SLACK: usize = 9;
/// from this max_tokens on, thinking without a budget is closed early enough to leave room to answer
const ANSWER_ROOM_MIN_CAP: usize = 1024;
/// the tokens kept for the answer when a thinking budget is cut down to fit max_tokens
const ANSWER_RESERVE_MIN: usize = 512;
/// #606: one token this many times in a row ends a reply
const REPEAT_STOP_TOKENS: usize = 256;
/// #123: what closes the thinking when it reaches its budget
const REASONING_WRAP_UP: &str = "\n\nI have thought about this long enough; time to give my answer.\n</think>\n\n";
const OPENAI_MAX_STOP: usize = 4;

fn bad(msg: impl Into<String>) -> Response {
    error(StatusCode::BAD_REQUEST, "invalid_request_error", msg)
}

fn error(status: StatusCode, kind: &str, msg: impl Into<String>) -> Response {
    (status, axum::Json(json!({"error": {"message": msg.into(), "type": kind, "param": null, "code": null}}))).into_response()
}

/// `int(x or 0)` for a token count field
fn int_field(v: Option<&Value>) -> Result<i64, String> {
    match v {
        None | Some(Value::Null) => Ok(0),
        Some(Value::Bool(b)) => Ok(*b as i64),
        Some(Value::Number(n)) => Ok(n.as_i64().unwrap_or_else(|| n.as_f64().unwrap_or(0.0) as i64)),
        Some(Value::String(s)) if s.is_empty() => Ok(0),
        Some(Value::String(s)) => s.trim().parse::<i64>().map_err(|_| format!("invalid literal for int(): {s:?}")),
        Some(other) => Err(format!("max_tokens must be a number, not {other}")),
    }
}

/// `stop_strings`: OpenAI's `stop` (a string or up to 4); empty strings left out.
fn stop_strings(req: &Obj) -> Result<Vec<String>, String> {
    let stop = match req.get("stop") {
        None | Some(Value::Null) => return Ok(vec![]),
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(a)) => {
            let v: Option<Vec<String>> = a.iter().map(|x| x.as_str().map(str::to_string)).collect();
            let v = v.ok_or("stop must be a string or a list of strings")?;
            if v.len() > OPENAI_MAX_STOP {
                return Err(format!("stop takes at most {OPENAI_MAX_STOP} strings"));
            }
            v
        }
        Some(_) => return Err("stop must be a string or a list of strings".into()),
    };
    Ok(stop.into_iter().filter(|s| !s.is_empty()).collect())
}

/// Cuts the answer's text at the first stop string; text that could still begin one is held back.
struct StopMatcher {
    stops: Vec<String>,
    held: String,
    hit: Option<String>,
}

impl StopMatcher {
    fn push(&mut self, text: &str) -> String {
        if self.hit.is_some() {
            return String::new();
        }
        let buf = std::mem::take(&mut self.held) + text;
        let mut first: Option<(usize, &String)> = None;
        for s in &self.stops {
            if let Some(i) = buf.find(s.as_str()) {
                if first.is_none_or(|(f, _)| i < f) {
                    first = Some((i, s));
                }
            }
        }
        if let Some((i, s)) = first {
            self.hit = Some(s.clone());
            return buf[..i].to_string();
        }
        // the longest end of buf that a stop string starts with, in characters
        let mut keep = 0usize;
        let nbuf = buf.chars().count();
        for s in &self.stops {
            let cs: Vec<usize> = s.char_indices().map(|(i, _)| i).chain([s.len()]).collect();
            let top = (cs.len() - 1).saturating_sub(1).min(nbuf);
            for k in (keep + 1..=top).rev() {
                if buf.ends_with(&s[..cs[k]]) {
                    keep = k;
                    break;
                }
            }
        }
        let cut = if keep == 0 { buf.len() } else { buf.char_indices().rev().nth(keep - 1).map_or(0, |(i, _)| i) };
        self.held = buf[cut..].to_string();
        buf[..cut].to_string()
    }

    fn flush(&mut self) -> String {
        std::mem::take(&mut self.held)
    }
}

/// A request's sampling settings, checked before anything is generated.
pub(super) struct Sampling {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub seed: Option<u64>,
}

fn num(req: &Obj, k: &str) -> Result<Option<f64>, String> {
    match req.get(k) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(n)) => Ok(n.as_f64()),
        Some(other) => Err(format!("{k} must be a number, not {other}")),
    }
}

/// A sampling field in deepseek-recipe's range (`validate_sampling`, the penalties' check, on the f32 the sampler gets).
fn ranged(req: &Obj, k: &str, ok: fn(f32) -> bool, range: &str) -> Result<Option<f32>, String> {
    match num(req, k)? {
        Some(v) if !ok(v as f32) => Err(format!("{k} must be in {range}")),
        v => Ok(v.map(|v| v as f32)),
    }
}

pub(super) fn sampling(st: &AppState, req: &Obj) -> Result<Sampling, String> {
    let c = &st.cfg;
    let seed = match req.get("seed") {
        None | Some(Value::Null) => None,
        Some(Value::Number(n)) if n.as_i64().is_some() || n.as_u64().is_some() => Some(n.as_i64().map_or_else(|| n.as_u64().unwrap(), |i| i as u64)),
        Some(other) => return Err(format!("seed must be an integer, not {other}")),
    };
    Ok(Sampling {
        temperature: ranged(req, "temperature", |v| (0.0..=2.0).contains(&v), "[0, 2]")?.unwrap_or(c.default_temperature),
        top_p: ranged(req, "top_p", |v| v > 0.0 && v <= 1.0, "(0, 1]")?.unwrap_or(c.default_top_p),
        top_k: num(req, "top_k")?.map_or(c.default_top_k, |v| v.max(0.0) as usize),
        presence_penalty: ranged(req, "presence_penalty", |v| (-2.0..=2.0).contains(&v), "[-2, 2]")?.unwrap_or(0.0),
        frequency_penalty: ranged(req, "frequency_penalty", |v| (-2.0..=2.0).contains(&v), "[-2, 2]")?.unwrap_or(0.0),
        seed,
    })
}

/// #123: the request's thinking budget (`reasoning_budget_tokens`, `thinking_budget_tokens`, or `thinking.budget_tokens`); 0 = none.
pub(super) fn reasoning_budget(req: &Obj) -> Result<Option<usize>, String> {
    let v = req
        .get("reasoning_budget_tokens")
        .filter(|v| !v.is_null())
        .or_else(|| req.get("thinking_budget_tokens").filter(|v| !v.is_null()))
        .or_else(|| req.get("thinking").and_then(Value::as_object).and_then(|t| t.get("budget_tokens")).filter(|v| !v.is_null()));
    match v {
        None => Ok(None),
        Some(Value::Number(n)) => {
            let i = n.as_i64().or_else(|| n.as_f64().filter(|f| f.fract() == 0.0).map(|f| f as i64));
            match i {
                Some(i) => Ok((i > 0).then_some(i as usize)),
                None => Err(format!("reasoning_budget_tokens={n}: expected a whole number of tokens (0: no budget)")),
            }
        }
        Some(other) => Err(format!("reasoning_budget_tokens={other}: expected a whole number of tokens (0: no budget)")),
    }
}

fn messages_mention_json(messages: &[Value]) -> bool {
    messages.iter().any(|m| match m.get("content") {
        Some(Value::String(s)) => s.to_ascii_lowercase().contains("json"),
        Some(Value::Array(parts)) => parts.iter().any(|p| {
            p.get("type").and_then(Value::as_str) == Some("text")
                && p.get("text").and_then(Value::as_str).is_some_and(|s| s.to_ascii_lowercase().contains("json"))
        }),
        _ => false,
    })
}

/// What the shared Qwen generation runner hands the protocol layer (OpenAI chat or Anthropic messages).
pub(super) enum GenOut {
    Admitted {
        cached: usize,
    },
    Event(PEvent),
    Progress(Value),
    Done {
        finish: &'static str,
        stop_sequence: Option<String>,
        completion_tokens: usize,
        cached: usize,
        timings: Value,
        rejected: Vec<Value>,
    },
    Error(String),
}

pub async fn chat_completions(st: Arc<AppState>, body: Bytes) -> Response {
    let qwen = st.qwen.clone().expect("qwen family");
    let st_b = st.clone();
    let q_b = qwen.clone();
    let prep = match tokio::task::spawn_blocking(move || {
        let req: Obj = match serde_json::from_slice::<Value>(&body) {
            Ok(Value::Object(o)) => o,
            Ok(_) => return Err(bad("the request body must be a JSON object")),
            Err(e) => return Err(bad(format!("invalid JSON request: {e}"))),
        };
        let json_mode = match req.get("response_format") {
            None | Some(Value::Null) => false,
            Some(Value::Object(f)) => match f.get("type").and_then(Value::as_str) {
                None | Some("text") => false,
                Some("json_object") => true,
                Some(t) => return Err(bad(format!("response_format {t:?} is not supported by this server (Qwen3.8 path): send none, \"text\", or \"json_object\""))),
            },
            Some(_) => return Err(bad("response_format must be an object")),
        };
        let mct = req.get("max_completion_tokens").filter(|v| request_truthy(v));
        let max_req = int_field(mct.or_else(|| req.get("max_tokens").filter(|v| request_truthy(v)))).map_err(bad)?;
        let stops = stop_strings(&req).map_err(bad)?;
        let samp = sampling(&st_b, &req).map_err(bad)?;
        let budget = reasoning_budget(&req).map_err(bad)?;
        let prepared = q_b.prepare(&req).map_err(|BadRequest(m)| bad(m))?;
        if json_mode && !messages_mention_json(&prepared.conv.messages) {
            return Err(bad("messages must contain the word 'json' in some form, to use 'response_format' of type 'json_object'"));
        }
        let model = req.get("model").and_then(Value::as_str).filter(|m| !m.is_empty()).map_or_else(|| st_b.cfg.model_name.clone(), str::to_string);
        let stream = req.get("stream").and_then(Value::as_bool).unwrap_or(false);
        let progress = req.get("return_progress").and_then(Value::as_bool).unwrap_or(false) && stream;
        let ablate = req.get("ablate").and_then(Value::as_bool);
        let parser_tools = request::with_history_tools(prepared.conv.tools.as_deref(), &req);
        Ok((prepared, max_req, stops, samp, budget, model, stream, progress, ablate, parser_tools))
    })
    .await
    {
        Ok(Ok(x)) => x,
        Ok(Err(r)) => return r,
        Err(e) => return error(StatusCode::INTERNAL_SERVER_ERROR, "server_error", format!("prompt preparation failed: {e}")),
    };
    let (super::Prepared { mut conv, force, prompt, ids }, max_req, stops, samp, budget, model, stream, progress, ablate, parser_tools) = prep;
    tracing::debug!(prompt, "rendered prompt");
    let n_images = conv.images.len();
    let (ids, images) = if n_images == 0 {
        (ids, vec![])
    } else {
        match encode_images(&qwen, ids, std::mem::take(&mut conv.images)).await {
            Ok(x) => x,
            Err(r) => return r,
        }
    };
    let thinking = conv.kwargs.thinking();
    let ctx = st.cfg.ctx;
    let room = ctx as i64 - CTX_SLACK as i64 - ids.len() as i64;
    let max_new = if max_req <= 0 || room < 1 {
        if room < 1 {
            return bad(format!(
                "request exceeds the context window: prompt ({} tokens) leaves no room to answer in the context ({ctx}); requests are never truncated",
                ids.len()
            ));
        }
        room as usize
    } else if max_req > room {
        tracing::info!("max_tokens {max_req} shortened to {room}: the prompt ({} tokens) leaves that much of the context ({ctx})", ids.len());
        room as usize
    } else {
        max_req as usize
    };
    let id = format!("chatcmpl-{}", &engine::request_id("")[..]);
    tracing::info!(
        %id, %model, stream, thinking, effort = ?conv.kwargs.reasoning_effort, messages = conv.messages.len(),
        tools = conv.tools.as_ref().map_or(0, Vec::len), images = n_images, prompt_tokens = ids.len(), max_new,
        temperature = samp.temperature, top_p = samp.top_p, top_k = samp.top_k,
        presence_penalty = samp.presence_penalty, frequency_penalty = samp.frequency_penalty, "request"
    );
    let prompt_tokens = ids.len();
    let created = crate::server::now();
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
        progress,
        ablate,
        id: id.clone(),
    };
    let (tx, rx) = mpsc::channel::<GenOut>(256);
    tokio::spawn(run_events(job, tx));
    if stream {
        sse(st, id, model, created, prompt_tokens, progress, rx)
    } else {
        collect(id, model, created, prompt_tokens, rx).await
    }
}

/// llama.cpp's /apply-template for the Qwen family: the prompt this server renders for a chat completions
/// body (the chat template's text, before any image is encoded), without generating.
pub async fn apply_template(st: Arc<AppState>, body: Bytes) -> Response {
    let qwen = st.qwen.clone().expect("qwen family");
    match tokio::task::spawn_blocking(move || {
        let req: Obj = match serde_json::from_slice::<Value>(&body) {
            Ok(Value::Object(o)) => o,
            Ok(_) => return Err(bad("the request body must be a JSON object")),
            Err(e) => return Err(bad(format!("invalid JSON request: {e}"))),
        };
        match qwen.prepare(&req) {
            Ok(p) => Ok(axum::Json(json!({"prompt": p.prompt})).into_response()),
            Err(BadRequest(m)) => Err(bad(m)),
        }
    })
    .await
    {
        Ok(Ok(r)) | Ok(Err(r)) => r,
        Err(e) => error(StatusCode::INTERNAL_SERVER_ERROR, "server_error", format!("template rendering failed: {e}")),
    }
}

fn request_truthy(v: &Value) -> bool {
    !matches!(v, Value::Null | Value::Bool(false)) && v.as_i64() != Some(0) && v.as_str() != Some("")
}

/// The request's images (their sources in prompt order) encoded off the async workers, and the prompt with each
/// image's run of pads: returns `(StatusCode, error_message)` so callers can format protocol-specific envelopes.
pub(super) async fn encode_images_raw(qwen: &Arc<super::Qwen>, ids: Vec<u32>, sources: Vec<(usize, String)>) -> Result<(Vec<u32>, Vec<QwenImage>), (StatusCode, String)> {
    let q = qwen.clone();
    let sources: Vec<String> = sources.into_iter().map(|(_, s)| s).collect();
    let res = tokio::task::spawn_blocking(move || {
        let encoded = q.vision.as_ref().expect("Qwen::prepare refuses images without --mmproj").encode_all(&sources)?;
        q.expand_images(&ids, &encoded).map_err(|BadRequest(m)| VisionError::Image(m))
    })
    .await;
    match res {
        Ok(Ok(x)) => Ok(x),
        Ok(Err(VisionError::Image(m))) => Err((StatusCode::BAD_REQUEST, m)),
        Ok(Err(VisionError::Encoder(m))) => {
            tracing::error!("images: {m}");
            Err((StatusCode::SERVICE_UNAVAILABLE, m))
        }
        Err(e) => Err((StatusCode::INTERNAL_SERVER_ERROR, format!("the image encode failed: {e}"))),
    }
}

async fn encode_images(qwen: &Arc<super::Qwen>, ids: Vec<u32>, sources: Vec<(usize, String)>) -> Result<(Vec<u32>, Vec<QwenImage>), Response> {
    encode_images_raw(qwen, ids, sources).await.map_err(|(status, msg)| {
        let kind = if status == StatusCode::BAD_REQUEST { "invalid_request_error" } else { "server_error" };
        error(status, kind, msg)
    })
}

pub(super) struct GenJob {
    pub st: Arc<AppState>,
    pub qwen: Arc<super::Qwen>,
    pub ids: Vec<u32>,
    /// the prompt's images (each request of this turn sends them: the thinking budget's second pass re-sends the prompt)
    pub images: Arc<Vec<QwenImage>>,
    pub thinking: bool,
    pub parser: OutputParser,
    pub max_new: usize,
    pub budget: Option<usize>,
    pub force: Option<String>,
    pub stops: Vec<String>,
    pub samp: Sampling,
    pub progress: bool,
    pub ablate: Option<bool>,
    pub id: String,
}

/// `openai_chunks`' delta bookkeeping.
struct Chunks {
    id: String,
    model: String,
    created: u64,
    calls: usize,
    streamed: HashMap<String, usize>,
    finished: HashSet<String>,
}

impl Chunks {
    fn chunk(&self, delta: Value, finish: Option<&str>) -> Value {
        json!({"id": self.id, "object": "chat.completion.chunk", "created": self.created, "model": self.model,
               "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]})
    }

    fn event(&mut self, ev: PEvent) -> Option<Value> {
        Some(match ev {
            PEvent::Reasoning(t) if !t.is_empty() => self.chunk(json!({"reasoning_content": t}), None),
            PEvent::Content(t) if !t.is_empty() => self.chunk(json!({"content": t}), None),
            PEvent::Reasoning(_) | PEvent::Content(_) => return None,
            PEvent::ToolStart { id, name } => {
                let index = self.calls;
                self.streamed.insert(id.clone(), index);
                self.calls += 1;
                self.chunk(json!({"tool_calls": [{"index": index, "id": id, "type": "function", "function": {"name": name, "arguments": ""}}]}), None)
            }
            PEvent::ToolArgs { id, text } => {
                let index = *self.streamed.get(&id)?;
                self.chunk(json!({"tool_calls": [{"index": index, "function": {"arguments": text}}]}), None)
            }
            PEvent::ToolCall(c) if self.streamed.contains_key(&c.id) => {
                self.finished.insert(c.id);
                return None;
            }
            PEvent::ToolCall(c) => {
                let index = self.calls;
                self.calls += 1;
                let args = pyjson::dumps(&Value::Object(c.arguments), false);
                self.chunk(json!({"tool_calls": [{"index": index, "id": c.id, "type": "function", "function": {"name": c.name, "arguments": args}}]}), None)
            }
        })
    }

    fn finish_chunk(&self, finish: &'static str, pt: usize, n: usize, cached: usize, timings: Value, rejected: Vec<Value>) -> Value {
        // a streamed call without its final tool_call is one the output ended inside: not "tool_calls" (#211)
        let whole = self.calls > 0 && self.streamed.keys().all(|k| self.finished.contains(k));
        let fr = if whole && finish == "stop" { "tool_calls" } else { finish };
        let mut last = self.chunk(json!({}), Some(fr));
        let cached_n = cached.min(pt);
        last["usage"] = json!({
            "prompt_tokens": pt,
            "completion_tokens": n,
            "total_tokens": pt + n,
            "prompt_tokens_details": {"cached_tokens": cached_n},
            "prompt_cache_hit_tokens": cached_n,
            "prompt_cache_miss_tokens": pt.saturating_sub(cached_n),
        });
        last["timings"] = timings;
        if !rejected.is_empty() {
            last["strata_rejected_tool_calls"] = Value::Array(rejected);
        }
        last
    }
}

impl GenJob {
    fn params(&self, max_new: usize, progress: bool) -> GenParams {
        GenParams {
            max_new,
            temperature: self.samp.temperature,
            top_p: self.samp.top_p,
            top_k: self.samp.top_k,
            presence_penalty: self.samp.presence_penalty,
            frequency_penalty: self.samp.frequency_penalty,
            seed: self.samp.seed,
            stop_token_ids: self.qwen.stop_ids.clone(),
            hesitation: None,
            ablate: self.ablate,
            images: Arc::new(vec![]),
            logprobs: None,
            progress,
            qwen_images: self.images.clone(),
            think_stop: None,
            text_stop: None,
        }
    }
}

/// Protocol-agnostic Qwen generation loop (Strata's `Service._run`), shared by OpenAI `/v1/chat/completions` and
/// Anthropic `/v1/messages`. Sending to a closed `tx` means the client left and cancels generation.
pub(super) async fn run_events(mut job: GenJob, tx: mpsc::Sender<GenOut>) {
    macro_rules! send {
        ($v:expr) => {
            if tx.send($v).await.is_err() {
                return;
            }
        };
    }
    let pt = job.ids.len();
    let max_new = job.max_new;
    let mut budget = if job.thinking { job.budget } else { None };
    if job.thinking && budget.is_none() && max_new >= ANSWER_ROOM_MIN_CAP {
        // 0.1.45: max_tokens counts the thinking too; leave the answer its quarter of the cap
        budget = Some(max_new - (max_new / 4).max(ANSWER_RESERVE_MIN).min(max_new / 2));
    }
    if let Some(b) = budget {
        // #984: a budget at or near max_tokens never fires before the reply is cut off while still thinking
        let reserve = (max_new / 4).max(ANSWER_RESERVE_MIN).min(max_new / 2);
        if b > max_new - reserve {
            budget = Some((max_new - reserve).max(1));
        }
    }
    let mut stops = (!job.stops.is_empty()).then(|| StopMatcher { stops: std::mem::take(&mut job.stops), held: String::new(), hit: None });
    let cut = |evs: Vec<PEvent>, stops: &mut Option<StopMatcher>| -> Vec<PEvent> {
        let Some(sm) = stops.as_mut() else { return evs };
        let mut out = vec![];
        for ev in evs {
            if sm.hit.is_some() {
                break;
            }
            if let PEvent::Content(t) = &ev {
                let t = sm.push(t);
                if !t.is_empty() {
                    out.push(PEvent::Content(t));
                }
                continue;
            }
            let held = sm.flush();
            if !held.is_empty() {
                out.push(PEvent::Content(held));
            }
            out.push(ev);
        }
        out
    };
    let mut force = job.force.take();
    let mut opening = vec![];
    if let (Some(f), false) = (&force, job.thinking) {
        // the prompt ends with the forced opening: the parser reads it as if the model had written it
        opening = job.parser.feed(f);
        force = None;
    }
    let tok = &job.qwen.tok;
    let mut detok = Detokenizer::default();
    let mut n = 0usize;
    let mut finish = "length";
    let (mut run_tok, mut run_len, mut repeated) = (u32::MAX, 0usize, false);
    let mut thought = 0usize;
    let mut tail = String::new();
    let mut prompt = job.ids.clone();
    let mut timing = Timing::new();
    let mut cached: Option<usize> = None;
    let mut admitted_sent = false;
    let mut pass = 0usize;
    let think_end = tok.token_id(THINK_END);
    loop {
        // #123: a call still thinking stops where the budget runs out (the worker counts), so the wrap-up's call
        // resumes from the engine's live state; past the budget without a clean place to wrap up, one token a call
        let mut params = job.params(max_new - n, job.progress && pass == 0);
        pass += 1;
        params.think_stop = match (budget, think_end) {
            (Some(b), Some(close)) if job.parser.state == State::Reasoning => Some((b.saturating_sub(thought).max(1), close)),
            _ => None,
        };
        let stop_in_thought = params.think_stop.is_some();
        let mut rx = match job.st.engine.submit(job.id.clone(), prompt.clone(), params) {
            Ok(rx) => rx,
            Err(e) => {
                let _ = tx.send(GenOut::Error(e.to_string())).await;
                return;
            }
        };
        let mut seg: Vec<u32> = vec![];
        let (mut wrap, mut opens, mut more) = (false, false, false);
        loop {
            // idle connections get the SSE layer's keep-alive; a client that leaves ends the generation here
            let ev = tokio::select! {
                ev = rx.recv() => ev,
                _ = tx.closed() => return,
            };
            match ev {
                Some(Event::Admitted { cached: c }) => {
                    let c = c.min(pt);
                    cached.get_or_insert(c);
                    if !admitted_sent {
                        admitted_sent = true;
                        send!(GenOut::Admitted { cached: c });
                    }
                }
                Some(Event::Progress { total, cache, processed, ms }) => {
                    if job.progress {
                        send!(GenOut::Progress(json!({"total": total, "cache": cache, "processed": processed, "time_ms": ms})));
                    }
                }
                Some(Event::Token(t)) => {
                    if !admitted_sent {
                        admitted_sent = true;
                        send!(GenOut::Admitted { cached: cached.unwrap_or(0).min(pt) });
                    }
                    if !opening.is_empty() {
                        for ev in std::mem::take(&mut opening) {
                            send!(GenOut::Event(ev));
                        }
                    }
                    timing.token();
                    n += 1;
                    seg.push(t);
                    run_len = if t == run_tok { run_len + 1 } else { 1 };
                    run_tok = t;
                    if run_len >= REPEAT_STOP_TOKENS {
                        repeated = true;
                        break;
                    }
                    let piece = detok.push(tok.token_bytes(t));
                    tail = last_chars(&(tail + &piece), 2);
                    let evs = cut(job.parser.feed(&piece), &mut stops);
                    let called = evs.iter().any(|e| matches!(e, PEvent::ToolStart { .. } | PEvent::ToolCall(_)));
                    for ev in evs {
                        send!(GenOut::Event(ev));
                    }
                    if stops.as_ref().is_some_and(|s| s.hit.is_some()) {
                        finish = "stop";
                        break;
                    }
                    if let Some(b) = budget {
                        if job.parser.state == State::Reasoning {
                            thought += 1;
                            if thought >= b && job.parser.clean() && !detok.pending() {
                                wrap = true;
                                break;
                            }
                        }
                    }
                    if force.is_some() {
                        if called {
                            force = None; // the model is writing a call of its own
                        } else if job.parser.state == State::Content && job.parser.clean() && !detok.pending() {
                            opens = true;
                            break;
                        }
                    }
                }
                Some(Event::Done { finish: f, cached_prompt_tokens }) => {
                    cached.get_or_insert(cached_prompt_tokens.min(pt));
                    match f {
                        Finish::Stop => {
                            if force.is_some() && job.parser.state == State::Reasoning && job.parser.buf == THINK_END {
                                opens = true; // #537: the held </think> was the end: the call opens there
                            } else {
                                n += 1; // the stop token (Strata counts it)
                                finish = "stop";
                            }
                        }
                        // the think stop (the worker's max_new is the reply's): the reply goes on
                        Finish::Length => more = stop_in_thought && n < max_new,
                        Finish::Cancelled => {}
                    }
                    break;
                }
                Some(Event::Error(e)) => {
                    let _ = tx.send(GenOut::Error(e)).await;
                    return;
                }
                Some(Event::Logprobs(_)) => {}
                // the engine dropped the request without Done or Error (its thread died): not a finished reply
                None => {
                    let _ = tx.send(GenOut::Error("the engine stopped before the reply finished".into())).await;
                    return;
                }
            }
        }
        drop(rx); // cancels the engine's generation if it is still running
        if repeated {
            tracing::info!("the reply repeated one token {REPEAT_STOP_TOKENS} times in a row: ended as \"length\" (#606)");
        }
        if more && !(wrap || opens) {
            prompt.extend_from_slice(&seg);
            continue;
        }
        if !(wrap || opens) {
            break;
        }
        // #123: close the thinking the way the model would and let it answer; a forced call opens the same way
        let text = if wrap {
            budget = None;
            tracing::info!("thinking budget reached ({thought} tokens): wrapping up the thinking");
            format!("{REASONING_WRAP_UP}{}", force.as_deref().unwrap_or(""))
        } else {
            let nl = tail.len() - tail.trim_end_matches('\n').len();
            "\n".repeat(2usize.saturating_sub(nl)) + force.as_deref().unwrap_or("")
        };
        force = None;
        let extra = match tok.encode(&text, &[]) {
            Ok(e) => e,
            Err(e) => {
                let _ = tx.send(GenOut::Error(format!("tokenizer: {e}"))).await;
                return;
            }
        };
        if (max_new as i64) - (n as i64) - (extra.len() as i64) < 1 {
            break; // no room left to answer: "length"
        }
        for &t in &extra {
            n += 1;
            let piece = detok.push(tok.token_bytes(t));
            for ev in cut(job.parser.feed(&piece), &mut stops) {
                send!(GenOut::Event(ev));
            }
        }
        if stops.as_ref().is_some_and(|s| s.hit.is_some()) {
            finish = "stop";
            break;
        }
        prompt.extend_from_slice(&seg);
        prompt.extend_from_slice(&extra);
    }
    let cached_n = cached.unwrap_or(0).min(pt);
    if !admitted_sent {
        send!(GenOut::Admitted { cached: cached_n });
    }
    if !opening.is_empty() {
        for ev in std::mem::take(&mut opening) {
            send!(GenOut::Event(ev));
        }
    }
    for ev in cut(job.parser.finish(finish == "stop"), &mut stops) {
        send!(GenOut::Event(ev));
    }
    if job.parser.rescued > 0 || job.parser.refused > 0 {
        tracing::info!("tool calls inside the thinking: {} read as calls, {} kept as reasoning", job.parser.rescued, job.parser.refused);
    }
    if job.parser.stray_think > 0 {
        tracing::info!("{} extra closing think tag(s) in the answer were dropped", job.parser.stray_think);
    }
    if !job.parser.notes.is_empty() {
        tracing::info!("{} tool call argument(s) repaired: {}", job.parser.notes.len(), job.parser.notes.join("; "));
    }
    let stop_sequence = stops.as_ref().and_then(|s| s.hit.clone());
    if let Some(sm) = stops.as_mut() {
        if sm.hit.is_none() {
            let held = sm.flush();
            if !held.is_empty() {
                send!(GenOut::Event(PEvent::Content(held)));
            }
        }
    }
    if finish == "length" && matches!(job.parser.state, State::Reasoning | State::RCall) {
        tracing::info!("the reply reached max tokens while still thinking, so it has no answer");
    }
    timing.admitted(cached_n);
    let timings = timing.json(pt);
    let mut rejected = vec![];
    if job.parser.unread > 0 {
        tracing::info!(
            "{} <tool_call> block(s) in the answer did not read as a call of a declared tool and went back as text; names: {}",
            job.parser.unread,
            job.parser.unread_names.join(", ")
        );
        // #3796: the same names for the client
        rejected = job.parser.unread_names.iter().map(|nm| json!({"name": nm, "reason": "undeclared"})).collect();
    }
    tracing::info!(id = %job.id, completion_tokens = n, finish, "qwen reply done");
    let _ = tx
        .send(GenOut::Done { finish, stop_sequence, completion_tokens: n, cached: cached_n, timings, rejected })
        .await;
}

/// The last `n` characters of `s`.
fn last_chars(s: &str, n: usize) -> String {
    let i = s.char_indices().rev().nth(n.saturating_sub(1)).map_or(0, |(i, _)| i);
    s[i..].to_string()
}

fn sse(st: Arc<AppState>, id: String, model: String, created: u64, pt: usize, progress: bool, rx: mpsc::Receiver<GenOut>) -> Response {
    // a generation task that ended without Done or Error (it panicked) did not finish the reply: the stream says so
    // before [DONE], as `collect` answers an error, so a client never takes a cut reply whole
    let ended = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let seen = ended.clone();
    let mut ch = Chunks { id: id.clone(), model: model.clone(), created, calls: 0, streamed: HashMap::new(), finished: HashSet::new() };
    let mut role_sent = false;
    let events = tokio_stream::wrappers::ReceiverStream::new(rx)
        .map(move |o| {
            use std::sync::atomic::Ordering::Relaxed;
            let mut s = String::new();
            let push = |s: &mut String, v: &Value| {
                *s += &format!("data: {}\n\n", serde_json::to_string(v).unwrap_or_default());
            };
            let ensure_role = |s: &mut String, role_sent: &mut bool, ch: &Chunks| {
                if !std::mem::replace(role_sent, true) {
                    push(s, &ch.chunk(json!({"role": "assistant", "content": ""}), None));
                }
            };
            match o {
                GenOut::Admitted { .. } => {
                    if !progress {
                        ensure_role(&mut s, &mut role_sent, &ch);
                    }
                }
                GenOut::Progress(p) => {
                    push(&mut s, &json!({"id": id, "object": "chat.completion.chunk", "created": created, "model": model, "choices": [], "prompt_progress": p}));
                }
                GenOut::Event(ev) => {
                    if let Some(c) = ch.event(ev) {
                        ensure_role(&mut s, &mut role_sent, &ch);
                        push(&mut s, &c);
                    }
                }
                GenOut::Done { finish, completion_tokens, cached, timings, rejected, .. } => {
                    seen.store(true, Relaxed);
                    ensure_role(&mut s, &mut role_sent, &ch);
                    let last = ch.finish_chunk(finish, pt, completion_tokens, cached, timings, rejected);
                    push(&mut s, &last);
                }
                GenOut::Error(e) => {
                    seen.store(true, Relaxed);
                    push(&mut s, &json!({"error": {"type": "server_error", "message": format!("engine error: {e}")}}));
                }
            }
            Ok::<_, std::io::Error>(s)
        })
        .filter(|r| !r.as_ref().is_ok_and(String::is_empty));
    let tail = tokio_stream::iter([()]).map(move |_| {
        let mut s = String::new();
        if !ended.load(std::sync::atomic::Ordering::Relaxed) {
            s += &format!("data: {}\n\n", json!({"error": {"type": "server_error", "message": "the request ended without an answer"}}));
        }
        Ok(s + "data: [DONE]\n\n")
    });
    let events = events.chain(tail);
    let events = events.timeout(st.cfg.keepalive).map(|r| r.unwrap_or_else(|_| Ok(": keep-alive\n\n".to_string())));
    let mut res = Response::new(Body::from_stream(events));
    let h = res.headers_mut();
    h.insert(header::CONTENT_TYPE, HeaderValue::from_static("text/event-stream; charset=utf-8"));
    h.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    h.insert("x-accel-buffering", HeaderValue::from_static("no"));
    res
}

/// `openai_collect`: the generation events as one chat.completion.
async fn collect(id: String, model: String, created: u64, pt: usize, mut rx: mpsc::Receiver<GenOut>) -> Response {
    let mut ch = Chunks { id, model, created, calls: 0, streamed: HashMap::new(), finished: HashSet::new() };
    let (mut content, mut reasoning) = (String::new(), String::new());
    let mut by_index: std::collections::BTreeMap<u64, Value> = Default::default();
    let mut last: Option<Value> = None;
    let mut apply = |c: Value| {
        let d = &c["choices"][0]["delta"];
        content.push_str(d.get("content").and_then(Value::as_str).unwrap_or(""));
        reasoning.push_str(d.get("reasoning_content").and_then(Value::as_str).unwrap_or(""));
        for tc in d.get("tool_calls").and_then(Value::as_array).into_iter().flatten() {
            let k = tc.get("index").and_then(Value::as_u64).unwrap_or(by_index.len() as u64);
            let cur = by_index.entry(k).or_insert_with(|| json!({"id": null, "type": "function", "function": {"name": "", "arguments": ""}}));
            if let Some(id) = tc.get("id").filter(|v| !v.is_null()) {
                cur["id"] = id.clone();
            }
            let f = tc.get("function").cloned().unwrap_or(json!({}));
            let name = cur["function"]["name"].as_str().unwrap_or("").to_string() + f.get("name").and_then(Value::as_str).unwrap_or("");
            let args = cur["function"]["arguments"].as_str().unwrap_or("").to_string() + f.get("arguments").and_then(Value::as_str).unwrap_or("");
            cur["function"]["name"] = json!(name);
            cur["function"]["arguments"] = json!(args);
        }
        last = Some(c);
    };
    while let Some(o) = rx.recv().await {
        match o {
            GenOut::Admitted { .. } | GenOut::Progress(_) => {}
            GenOut::Event(ev) => {
                if let Some(c) = ch.event(ev) {
                    apply(c);
                }
            }
            GenOut::Done { finish, completion_tokens, cached, timings, rejected, .. } => {
                apply(ch.finish_chunk(finish, pt, completion_tokens, cached, timings, rejected));
            }
            GenOut::Error(e) => return error(StatusCode::INTERNAL_SERVER_ERROR, "server_error", format!("engine error: {e}")),
        }
    }
    // a generation task that ended without its last chunk (a panic) is not a finished reply
    let Some(last) = last.filter(|l| l["choices"][0]["finish_reason"].is_string() && l["usage"].is_object()) else {
        return error(StatusCode::INTERNAL_SERVER_ERROR, "server_error", "the request ended without an answer");
    };
    let fr = last["choices"][0]["finish_reason"].clone();
    let mut calls: Vec<Value> = by_index.into_values().collect();
    if fr.as_str() != Some("tool_calls") {
        // a call the output ended inside (#211)
        calls.retain(|c| serde_json::from_str::<Value>(c["function"]["arguments"].as_str().unwrap_or("")).is_ok());
    }
    if !pyjson::strip(&reasoning).is_empty() && pyjson::strip(&reasoning) == pyjson::strip(&content) {
        reasoning.clear();
    }
    let mut msg = Map::new();
    msg.insert("role".into(), json!("assistant"));
    msg.insert("content".into(), if content.is_empty() { Value::Null } else { json!(content) });
    if !reasoning.is_empty() {
        msg.insert("reasoning_content".into(), json!(reasoning));
    }
    if !calls.is_empty() {
        msg.insert("tool_calls".into(), Value::Array(calls));
    }
    let mut out = json!({"id": last["id"], "object": "chat.completion", "created": last["created"], "model": last["model"],
                         "choices": [{"index": 0, "message": msg, "finish_reason": fr}], "usage": last["usage"]});
    if let Some(t) = last.get("timings") {
        out["timings"] = t.clone();
    }
    if let Some(r) = last.get("strata_rejected_tool_calls") {
        out["strata_rejected_tool_calls"] = r.clone();
    }
    axum::Json(out).into_response()
}
