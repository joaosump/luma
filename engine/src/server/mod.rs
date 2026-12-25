//! OpenAI / Anthropic compatible HTTP API over one engine thread, built on DeepSeek's `deepseek-recipe` crates:
//! request -> Conversation -> V4.1 prompt -> token ids -> engine -> token ids -> StreamProcessor -> protocol events.
//! Images (data URLs or inline bytes) are expanded into their spans when the engine has the vision weights loaded.
//! A Qwen3.8 (`qwen4exp`) model is served by `qwen` instead (AppState::new_qwen): its own tokenizer, chat template
//! and output parser, on `/v1/chat/completions` and `/v1/messages`.

// endpoints in llama.cpp server's shapes for existing clients: /props, /slots, /tokenize, /detokenize
pub mod compat;
// drafts for several-token passes, copied from the conversation (real.rs), GPU-free for its tests
pub mod draft;
pub mod engine;
// the conversation cache's disk tier (LUMA_KV_DISK_DIR), GPU-free for its tests
pub mod kvdisk;
// the live dashboard: GET / (also /dashboard), GET /metrics and /metrics/*; the playground, GET /playground
pub mod metrics;
pub mod mock;
// where a prompt resumes in the conversation cache (real.rs), GPU-free for its tests
pub mod prefix;
pub mod qwen;
// Qwen3.8 persistent SSD conversation cache (QW_KV_DISK_DIR / LUMA_KV_DISK_DIR, `.qkc`), GPU-free for its tests
pub mod qwen_kvdisk;
#[cfg(feature = "cuda")]
pub mod real;
pub mod sample;
pub mod stretches;

use std::collections::VecDeque;
use std::pin::{Pin, pin};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use axum::Router;
use axum::body::{Body, Bytes};
use axum::extract::{DefaultBodyLimit, State};
use axum::http::{HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use deepseek_recipe::anthropic::MessagesRequest;
use deepseek_recipe::openai::{ChatCompletionRequest, ResponsesRequest};
use deepseek_recipe::request::{ConversationRequest, ConversionError, ConversionOptions, ProtocolRequest};
use deepseek_recipe::response::ProtocolResponse;
use deepseek_recipe::stream::{ChunkGenerator, InferenceChunk, InferenceFinishReason, PromptUsage, StreamProcessor};
use deepseek_recipe::util::append_delta::AppendDelta;
use deepseek_recipe_core::multimodal::{IMAGE_SPECIAL_TOKEN, ImageSource};
use deepseek_recipe_encoding::PromptEncoding;
use deepseek_recipe_encoding::v4::dsv41::DeepseekV41Encoding;
use serde::Serialize;
use serde::de::DeserializeOwned;
use serde_json::json;
use tokenizers::Tokenizer;
use tokio_stream::{Stream, StreamExt};

use crate::vision::ImageInput;

pub use engine::{Emit, Engine, EngineHandle, Event, Finish, GenParams, GenStats, Hesitation, TokenLogprobs};

/// Tokens that end generation (never forwarded to the parser).
pub const STOP_TOKENS: [&str; 2] = ["<｜end▁of▁sentence｜>", "<｜User｜>"];

#[derive(Debug, Clone)]
pub struct ServerConfig {
    /// reported by /v1/models and used when a request names no model
    pub model_name: String,
    /// context window: prompt + generated tokens
    pub ctx: usize,
    /// generation cap when the request sets none
    pub default_max_tokens: usize,
    pub default_temperature: f32,
    pub default_top_p: f32,
    /// top-k when the request sets none (0 = off)
    pub default_top_k: usize,
    /// hesitation-token logit penalty while reasoning; 0 = off. Requests can set `hesitation_penalty`.
    pub hesitation_penalty: f32,
    /// the engine has the vision tower loaded: image inputs are accepted
    pub vision: bool,
    /// SSE comment interval while nothing else is sent (long prefills)
    pub keepalive: Duration,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            model_name: "deepseek-v4.1-flash".into(),
            ctx: 32768,
            default_max_tokens: 8192,
            default_temperature: 1.0,
            default_top_p: 1.0,
            default_top_k: 0,
            hesitation_penalty: 0.0,
            vision: false,
            keepalive: Duration::from_secs(10),
        }
    }
}

pub struct AppState {
    pub engine: EngineHandle,
    pub tok: Arc<Tokenizer>,
    /// `tok` for whole prompts, earlier ones' text kept with its ids (LUMA_TOK_CACHE_MB)
    prompt_tok: stretches::PromptTokenizer,
    /// the images of earlier requests, without their pixels
    images: crate::vision::Images,
    pub cfg: ServerConfig,
    stop_ids: Vec<u32>,
    /// single-token spellings of HESITATION_WORDS, and the reasoning delimiters
    hes_ids: Arc<Vec<u32>>,
    think: Option<(u32, u32)>,
    dsml_id: Option<u32>,
    /// the Qwen3.8 family: /v1/chat/completions goes to `qwen::chat`
    pub qwen: Option<Arc<qwen::Qwen>>,
}

/// Words a quantized model over-uses when it second-guesses itself (Lotfi et al., arXiv 2606.00206). Each is
/// penalized in the spellings the tokenizer has as one token: as is, lowercase, with a leading space.
pub const HESITATION_WORDS: [&str; 16] = [
    "Wait", "But", "Alternatively", "Hmm", "However", "Actually", "Hold", "Perhaps", "Maybe", "Oh", "Oops", "Instead",
    "Again", "Recheck", "Double", "Verify",
];

impl AppState {
    pub fn new(engine: EngineHandle, tok: Arc<Tokenizer>, cfg: ServerConfig) -> anyhow::Result<Arc<Self>> {
        let stop_ids = STOP_TOKENS
            .iter()
            .map(|t| tok.token_to_id(t).ok_or_else(|| anyhow::anyhow!("tokenizer has no {t} token: not a DeepSeek V4.1 tokenizer?")))
            .collect::<anyhow::Result<_>>()?;
        Self::build(engine, tok, cfg, stop_ids, None).map(Arc::new)
    }

    /// The Qwen3.8 family: chat completions rendered, parsed and stopped (`<|im_end|>`, `<|endoftext|>`) its way.
    pub fn new_qwen(engine: EngineHandle, qwen: Arc<qwen::Qwen>, cfg: ServerConfig) -> anyhow::Result<Arc<Self>> {
        let tok = qwen.tok.hf.clone();
        let stop_ids = qwen.stop_ids.clone();
        Self::build(engine, tok, cfg, stop_ids, Some(qwen)).map(Arc::new)
    }

    fn build(engine: EngineHandle, tok: Arc<Tokenizer>, cfg: ServerConfig, stop_ids: Vec<u32>, qwen: Option<Arc<qwen::Qwen>>) -> anyhow::Result<Self> {
        let mut hes: Vec<u32> = vec![];
        for w in HESITATION_WORDS {
            let lw = w.to_lowercase();
            for v in [w.to_string(), lw.clone(), format!(" {w}"), format!(" {lw}")] {
                if let Some(id) = tok.token_to_id(&v).or_else(|| {
                    let e = tok.encode(v.as_str(), false).ok()?;
                    (e.get_ids().len() == 1).then(|| e.get_ids()[0])
                }) {
                    hes.push(id);
                }
            }
        }
        hes.sort_unstable();
        hes.dedup();
        let think = tok.token_to_id("<think>").zip(tok.token_to_id("</think>"));
        let dsml_id = tok.token_to_id("｜DSML｜");
        if cfg.hesitation_penalty > 0.0 {
            tracing::info!(tokens = hes.len(), penalty = cfg.hesitation_penalty, "hesitation penalty");
        }
        // (the Qwen models' tokenizer keeps its own)
        let cache = if qwen.is_some() { 0 } else { std::env::var("LUMA_TOK_CACHE_MB").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(16) << 20 };
        let prompt_tok = stretches::PromptTokenizer::new(tok.clone(), cache)?;
        Ok(Self { engine, tok, prompt_tok, images: Default::default(), cfg, stop_ids, hes_ids: Arc::new(hes), think, dsml_id, qwen })
    }
}

/// request bodies up to 256 MiB instead of axum's 2 MB default, which answered 413 to a 2.3M-character
/// prompt: a 1,048,576-token conversation is several MB of JSON before any images (base64 data URLs).
const MAX_BODY: usize = 256 << 20;

fn web_ui_enabled(val: Option<&str>) -> bool {
    val != Some("0")
}

/// Whether the web UI (`/`, `/dashboard`, `/playground`, `/assets/*`, `/favicon.ico`) is enabled (`LUMA_WEB_UI=0` disables it).
pub fn web_ui_on() -> bool {
    web_ui_enabled(std::env::var("LUMA_WEB_UI").ok().as_deref())
}

pub fn router(st: Arc<AppState>) -> Router {
    router_with_ui(st, web_ui_on())
}

pub fn router_with_ui(st: Arc<AppState>, web_ui: bool) -> Router {
    let r = Router::new()
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/messages", post(messages))
        .route("/v1/messages/count_tokens", post(count_tokens))
        .route("/v1/responses", post(responses))
        .route("/v1/models", get(models))
        .route("/health", get(health))
        .route("/v1/health", get(health))
        .route("/props", get(compat::props))
        .route("/slots", get(compat::slots))
        // tokenizer and template endpoints (llama.cpp's shapes; no engine needed: they answer while loading)
        .route("/tokenize", post(compat::tokenize))
        .route("/detokenize", post(compat::detokenize))
        .route("/apply-template", post(apply_template))
        .route("/metrics", get(metrics::metrics))
        // the dashboard's incremental pieces: the live object, records, 24-hour history, expert map
        .route("/metrics/live", get(metrics::live))
        .route("/metrics/requests", get(metrics::requests))
        .route("/metrics/history", get(metrics::history))
        .route("/metrics/experts", get(metrics::experts));
    let r = if web_ui {
        let r = r
            // the dashboard is the home page; anything else 404s
            .route("/", get(metrics::page))
            .route("/dashboard", get(metrics::page))
            // the dashboard's embedded scripts, styles, fonts and images, and the favicon every page uses
            .route("/assets/{name}", get(metrics::asset))
            .route("/favicon.ico", get(metrics::favicon));
        // a chat page over /v1/chat/completions (LUMA_PLAYGROUND=0: none)
        if metrics::playground_on() { r.route("/playground", get(metrics::playground)) } else { r }
    } else {
        r
    };
    r.layer(DefaultBodyLimit::max(MAX_BODY)).with_state(st)
}

pub async fn serve(listener: tokio::net::TcpListener, st: Arc<AppState>) -> std::io::Result<()> {
    axum::serve(listener, router(st)).await
}

/// `serve` until `shutdown` resolves, then stop accepting connections and wait for the open ones (the
/// running requests, which the engine stops at the drain deadline).
pub async fn serve_until(listener: tokio::net::TcpListener, st: Arc<AppState>, shutdown: impl std::future::Future<Output = ()> + Send + 'static) -> std::io::Result<()> {
    axum::serve(listener, router(st)).with_graceful_shutdown(shutdown).await
}

// ---- errors

#[derive(Clone, Copy, PartialEq)]
enum Proto {
    OpenAi,
    Anthropic,
}

struct ApiError(Proto, ConversionError);

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let status = StatusCode::from_u16(self.1.status_code()).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
        let body = match self.0 {
            Proto::OpenAi => serde_json::to_value(self.1.into_response()).unwrap_or_default(),
            Proto::Anthropic => {
                let kind = if status.is_client_error() { "invalid_request_error" } else { "api_error" };
                json!({"type": "error", "error": {"type": kind, "message": self.1.to_string()}})
            }
        };
        (status, axum::Json(body)).into_response()
    }
}

/// While the model loads (the listener is bound first) or the server drains after SIGTERM / SIGINT, the
/// generation routes answer 503 with Retry-After, which both SDKs retry: llama.cpp's `unavailable_error` body for
/// OpenAI clients, Anthropic's `overloaded_error` for Anthropic ones. None: the engine takes requests.
fn unavailable(st: &AppState, proto: Proto) -> Option<Response> {
    if st.engine.accepting() {
        return None;
    }
    let (msg, retry) = match st.engine.life.state() {
        engine::LifeState::Loading => ("Loading model", "10"),
        engine::LifeState::Failed(_) => ("The engine failed (see the server log)", "60"),
        _ => ("Server shutting down", "5"),
    };
    let body = match proto {
        Proto::OpenAi => json!({"error": {"code": 503, "message": msg, "type": "unavailable_error"}}),
        Proto::Anthropic => json!({"type": "error", "error": {"type": "overloaded_error", "message": msg}}),
    };
    let mut r = (StatusCode::SERVICE_UNAVAILABLE, axum::Json(body)).into_response();
    r.headers_mut().insert(header::RETRY_AFTER, HeaderValue::from_static(retry));
    Some(r)
}

fn parse<T: DeserializeOwned>(body: &[u8]) -> Result<T, ConversionError> {
    serde_json::from_slice(body).map_err(|e| ConversionError::bad_request(format!("invalid JSON request: {e}")))
}

/// DeepSeek's image placeholder spelled out in request text (a tool result showing this server's source,
/// for one) breaks the request, and every later request of that conversation with it: deepseek-recipe rejects the
/// template's `<｜image｜>`, and the tokenizer's own spelling (1017: `<｜deepseek_image｜>`) would encode to the image
/// token, which `vision::Images::expand` then rejects as a placeholder without an image. Text never carries a real
/// placeholder (the adapters insert one per attached image), so both are rewritten with ASCII bars before conversion.
fn image_token_rewrites(st: &AppState) -> Vec<(String, String)> {
    let mut v = vec![IMAGE_SPECIAL_TOKEN.to_string()];
    v.extend(st.tok.id_to_token(crate::vision::IMAGE_TOKEN_ID).filter(|t| t != IMAGE_SPECIAL_TOKEN));
    v.into_iter().map(|t| (t.clone(), t.replace('\u{ff5c}', "|"))).collect()
}

fn neutralize_image_tokens(v: &mut serde_json::Value, rewrites: &[(String, String)]) {
    match v {
        serde_json::Value::String(s) => {
            if !s.contains('\u{ff5c}') {
                return;
            }
            for (from, to) in rewrites {
                if s.contains(from.as_str()) {
                    *s = s.replace(from.as_str(), to);
                }
            }
        }
        serde_json::Value::Array(a) => a.iter_mut().for_each(|x| neutralize_image_tokens(x, rewrites)),
        serde_json::Value::Object(o) => o.values_mut().for_each(|x| neutralize_image_tokens(x, rewrites)),
        _ => {}
    }
}

/// Fill in the server's name for single-model clients before deserializing the protocol request.
fn request_with_model<T: DeserializeOwned>(st: &AppState, mut v: serde_json::Value) -> Result<T, ConversionError> {
    if let Some(o) = v.as_object_mut() {
        if !o.get("model").is_some_and(|m| m.as_str().is_some_and(|s| !s.is_empty())) {
            o.insert("model".into(), json!(st.cfg.model_name));
        }
    }
    neutralize_image_tokens(&mut v, &image_token_rewrites(st));
    serde_json::from_value(v).map_err(|e| ConversionError::bad_request(format!("invalid JSON request: {e}")))
}

/// OpenAI chat request compatibility before `deepseek-recipe` deserialization:
/// alias `max_completion_tokens` -> `max_tokens` when `max_tokens` is absent/null, and
/// rewrite message `"role": "developer"` -> `"system"`.
fn normalize_openai_chat(v: &mut serde_json::Value) {
    let Some(o) = v.as_object_mut() else { return };
    if o.get("max_tokens").is_none_or(serde_json::Value::is_null) {
        if let Some(mct) = o.get("max_completion_tokens").filter(|x| !x.is_null()).cloned() {
            o.insert("max_tokens".into(), mct);
        }
    }
    if let Some(msgs) = o.get_mut("messages").and_then(serde_json::Value::as_array_mut) {
        for m in msgs {
            if m.get("role").and_then(serde_json::Value::as_str) == Some("developer") {
                m["role"] = json!("system");
            }
        }
    }
}

fn parse_generation<T: DeserializeOwned>(st: &AppState, body: &[u8]) -> Result<(T, Extensions), ConversionError> {
    let v = parse(body)?;
    // Read extensions from the original JSON before the protocol adapter consumes the value.
    let ext = extensions(&v);
    Ok((request_with_model(st, v)?, ext))
}

// ---- routes

async fn chat_completions(State(st): State<Arc<AppState>>, body: Bytes) -> Result<Response, ApiError> {
    if let Some(r) = unavailable(&st, Proto::OpenAi) {
        return Ok(r);
    }
    if st.qwen.is_some() {
        return Ok(qwen::chat::chat_completions(st, body).await);
    }
    let e = |err| ApiError(Proto::OpenAi, err);
    let st_b = st.clone();
    let (conv, seed, include_usage, ext) = tokio::task::spawn_blocking(move || {
        let mut v = parse(&body)?;
        let ext = extensions(&v);
        normalize_openai_chat(&mut v);
        let req: ChatCompletionRequest = request_with_model(&st_b, v)?;
        let (seed, include_usage) = (req.seed, req.include_usage());
        let conv = req.convert(ConversionOptions::default())?;
        Ok::<_, ConversionError>((conv, seed, include_usage, ext))
    })
    .await
    .map_err(|err| e(ConversionError::internal(format!("request parse task failed: {err}"))))?
    .map_err(e)?;
    let streaming = conv.stream;
    run::<ChatCompletionRequest>(st, conv, "chatcmpl-", seed, ext, |g| if streaming { g.with_include_usage(include_usage) } else { g })
        .await
        .map_err(e)
}

async fn messages(State(st): State<Arc<AppState>>, body: Bytes) -> Result<Response, ApiError> {
    let e = |err| ApiError(Proto::Anthropic, err);
    if let Some(r) = unavailable(&st, Proto::Anthropic) {
        return Ok(r);
    }
    if st.qwen.is_some() {
        return Ok(qwen::messages::messages(st, body).await);
    }
    let st_b = st.clone();
    let (conv, ext) = tokio::task::spawn_blocking(move || {
        let (req, ext): (MessagesRequest, _) = parse_generation(&st_b, &body)?;
        let conv = req.convert(ConversionOptions::default())?;
        Ok::<_, ConversionError>((conv, ext))
    })
    .await
    .map_err(|err| e(ConversionError::internal(format!("request parse task failed: {err}"))))?
    .map_err(e)?;
    run::<MessagesRequest>(st, conv, "msg_", None, ext, |g| g).await.map_err(e)
}

async fn responses(State(st): State<Arc<AppState>>, body: Bytes) -> Result<Response, ApiError> {
    let e = |err| ApiError(Proto::OpenAi, err);
    if let Some(r) = unavailable(&st, Proto::OpenAi) {
        return Ok(r);
    }
    qwen_unsupported(&st).map_err(e)?;
    let st_b = st.clone();
    let (conv, custom, ext) = tokio::task::spawn_blocking(move || {
        let (req, ext): (ResponsesRequest, _) = parse_generation(&st_b, &body)?;
        let custom = req.custom_tool_names();
        let conv = req.convert(ConversionOptions::default())?;
        if conv.conversation.messages.is_empty() {
            return Err(ConversionError::bad_request("input must contain at least one message"));
        }
        Ok::<_, ConversionError>((conv, custom, ext))
    })
    .await
    .map_err(|err| e(ConversionError::internal(format!("request parse task failed: {err}"))))?
    .map_err(e)?;
    run::<ResponsesRequest>(st, conv, "resp_", None, ext, move |g| g.with_custom_tool_names(custom)).await.map_err(e)
}

/// Anthropic token counting: the exact prompt length this server would prefill.
async fn count_tokens(State(st): State<Arc<AppState>>, body: Bytes) -> Result<Response, ApiError> {
    let e = |err| ApiError(Proto::Anthropic, err);
    if st.qwen.is_some() {
        return Ok(qwen::messages::count_tokens(st, body).await);
    }
    let st_b = st.clone();
    let n = tokio::task::spawn_blocking(move || {
        let req: MessagesRequest = parse(&body).and_then(|v| request_with_model(&st_b, v))?;
        let conv = req.convert(ConversionOptions::default())?;
        let (ids, _) = encode(&st_b, &conv)?;
        Ok::<_, ConversionError>(ids.len())
    })
    .await
    .map_err(|err| e(ConversionError::internal(format!("token counting task failed: {err}"))))?
    .map_err(e)?;
    Ok(axum::Json(json!({"input_tokens": n})).into_response())
}

/// llama.cpp's /apply-template: an OpenAI chat request's prompt as this server renders it (V4.1
/// template; a Qwen3.8 model's chat template), without generating; with /tokenize, what to compare when a prompt misses
/// the cache.
async fn apply_template(State(st): State<Arc<AppState>>, body: Bytes) -> Result<Response, ApiError> {
    if st.qwen.is_some() {
        return Ok(qwen::chat::apply_template(st, body).await);
    }
    let e = |err| ApiError(Proto::OpenAi, err);
    let st_b = st.clone();
    let prompt = tokio::task::spawn_blocking(move || {
        let mut v = parse(&body)?;
        normalize_openai_chat(&mut v);
        let req: ChatCompletionRequest = request_with_model(&st_b, v)?;
        let conv = req.convert(ConversionOptions::default())?;
        Ok::<_, ConversionError>(DeepseekV41Encoding::new().render_conversation(&conv.conversation).prompt)
    })
    .await
    .map_err(|err| e(ConversionError::internal(format!("template rendering task failed: {err}"))))?
    .map_err(e)?;
    Ok(axum::Json(json!({"prompt": prompt})).into_response())
}

/// The Qwen3.8 family serves Chat Completions and Anthropic Messages (not /v1/responses).
fn qwen_unsupported(st: &AppState) -> Result<(), ConversionError> {
    match st.qwen {
        Some(_) => Err(ConversionError::bad_request("this server runs Qwen3.8, which it serves on /v1/chat/completions and /v1/messages")),
        None => Ok(()),
    }
}

async fn models(State(st): State<Arc<AppState>>) -> Response {
    let created = now();
    let has_vision = st.qwen.as_ref().map_or(st.cfg.vision, |q| q.vision.is_some());
    let input = if has_vision { json!(["text", "image"]) } else { json!(["text"]) };
    let model = json!({
        "id": st.cfg.model_name,
        "object": "model",
        "created": created,
        "owned_by": "luma",
        "display_name": st.cfg.model_name,
        "type": "model",
        "context_length": st.cfg.ctx,
        "max_tokens": st.cfg.default_max_tokens,
        // what llama.cpp-style discovery (omp) reads, as Strata reports it
        "meta": {"n_ctx": st.cfg.ctx},
        "architecture": {"input_modalities": input, "output_modalities": ["text"]},
    });
    axum::Json(json!({"object": "list", "data": [model]})).into_response()
}

/// 200 `ok` once the engine serves; 503 while it loads (`loading`, as llama.cpp: `curl -f` health checks
/// keep waiting), when it failed to load or panicked while serving (`error`), and while draining or stopped (`draining`).
async fn health(State(st): State<Arc<AppState>>) -> Response {
    let (status, code) = match st.engine.life.state() {
        engine::LifeState::Ready if !st.engine.life.draining() => ("ok", StatusCode::OK),
        engine::LifeState::Loading => ("loading", StatusCode::SERVICE_UNAVAILABLE),
        engine::LifeState::Failed(_) => ("error", StatusCode::SERVICE_UNAVAILABLE),
        _ => ("draining", StatusCode::SERVICE_UNAVAILABLE),
    };
    (code, axum::Json(json!({"status": status, "model": st.cfg.model_name, "pending": st.engine.pending()}))).into_response()
}

// ---- the shared request path

type Gen<T> = <<T as ProtocolRequest>::Response as ProtocolResponse>::ChunkGenerator;
type Chunk<T> = <Gen<T> as ChunkGenerator>::Chunk;

/// Per-request fields the protocol parsers drop (they ignore unknown fields): Luma's extensions, and the sampling
/// settings deepseek-recipe's `InferenceOptions` leaves out.
#[derive(Default)]
struct Extensions {
    /// `hesitation_penalty`
    hesitation: Option<f32>,
    /// `top_k`, 0 = off (Anthropic's field too)
    top_k: Option<usize>,
    /// `presence_penalty` (deepseek-recipe checks its range, -2 to 2, on chat completions)
    presence_penalty: Option<f32>,
    /// `frequency_penalty` (deepseek-recipe checks its range, -2 to 2, on chat completions)
    frequency_penalty: Option<f32>,
    /// `thinking.budget_tokens` (positive integer when thinking is enabled/adaptive; ignored if disabled)
    thinking_budget: Option<Result<usize, String>>,
    /// `ablate`: true / false, LUMA_ABLATE on this request or not (`GenParams::ablate`)
    ablate: Option<bool>,
    /// OpenAI `logprobs: true` with `top_logprobs` (0-20), which deepseek-recipe accepts and drops (chat
    /// completions only)
    logprobs: Option<usize>,
    /// llama.cpp's `return_progress` (streamed chat completions)
    progress: bool,
}

fn parse_thinking_budget(v: &serde_json::Value) -> Option<Result<usize, String>> {
    let t = v.get("thinking").and_then(serde_json::Value::as_object)?;
    if t.get("type").and_then(serde_json::Value::as_str) == Some("disabled") {
        return None;
    }
    match t.get("budget_tokens") {
        None | Some(serde_json::Value::Null) => None,
        Some(serde_json::Value::Number(n)) => match n.as_u64() {
            Some(0) => None,
            Some(u) => Some(Ok(usize::try_from(u).unwrap_or(usize::MAX))),
            None => Some(Err(format!("thinking.budget_tokens must be a non-negative integer, not {n}"))),
        },
        Some(other) => Some(Err(format!("thinking.budget_tokens must be a non-negative integer, not {other}"))),
    }
}

fn extensions(v: &serde_json::Value) -> Extensions {
    Extensions {
        hesitation: v.get("hesitation_penalty").and_then(|x| x.as_f64()).map(|x| x as f32),
        top_k: v.get("top_k").and_then(|x| x.as_f64()).map(|x| x.max(0.0) as usize),
        presence_penalty: v.get("presence_penalty").and_then(|x| x.as_f64()).map(|x| x as f32),
        frequency_penalty: v.get("frequency_penalty").and_then(|x| x.as_f64()).map(|x| x as f32),
        thinking_budget: parse_thinking_budget(v),
        ablate: v.get("ablate").and_then(|x| x.as_bool()),
        logprobs: (v.get("logprobs").and_then(|x| x.as_bool()) == Some(true)).then(|| v.get("top_logprobs").and_then(|x| x.as_u64()).unwrap_or(0).min(20) as usize),
        progress: v.get("return_progress").and_then(|x| x.as_bool()).unwrap_or(false),
    }
}

/// OpenAI's logprobs entry for a token: its text, log-probability, UTF-8 bytes, and the alternatives.
fn logprob_json(tok: &Tokenizer, l: &TokenLogprobs) -> serde_json::Value {
    let one = |id: u32, lp: f32| {
        let b = compat::token_bytes(tok, id);
        json!({"token": String::from_utf8_lossy(&b), "logprob": lp, "bytes": b})
    };
    let mut v = one(l.token, l.logprob);
    v["top_logprobs"] = l.top.iter().map(|&(id, lp)| one(id, lp)).collect();
    v
}

/// Render + tokenize the conversation (V4.1 template), each image placeholder expanded into its span. Rejects images
/// when the vision weights are not loaded.
pub fn encode(st: &AppState, conv: &ConversationRequest) -> Result<(Vec<u32>, Vec<ImageInput>), ConversionError> {
    let rendered = DeepseekV41Encoding::new().render_conversation(&conv.conversation);
    if !rendered.image_sources.is_empty() && !st.cfg.vision {
        return Err(ConversionError::bad_request(format!(
            "this server was started without the vision weights (--no-vision, or no vision.safetensors beside the model); the request has {} image(s)",
            rendered.image_sources.len()
        )));
    }
    tracing::debug!(prompt = rendered.prompt, "rendered prompt");
    // the template writes `<｜image｜>`; tokenizer revisions spell the image token differently (1017:
    // `<｜deepseek_image｜>`), so use whatever this tokenizer has at the image token id
    let prompt = if !rendered.image_sources.is_empty()
        && let Some(t) = st.tok.id_to_token(crate::vision::IMAGE_TOKEN_ID)
        && t != IMAGE_SPECIAL_TOKEN
    {
        rendered.prompt.replace(IMAGE_SPECIAL_TOKEN, &t)
    } else {
        rendered.prompt
    };
    let ids = st.prompt_tok.encode(&prompt).map_err(|e| ConversionError::internal(format!("tokenizer: {e}")))?;
    let sources = rendered
        .image_sources
        .into_iter()
        .map(|s| match s {
            ImageSource::DataUrl { data_url, .. } => Ok(crate::vision::Source::DataUrl(data_url)),
            ImageSource::Bytes { data, .. } => Ok(crate::vision::Source::Bytes(data)),
            ImageSource::Url { .. } => Err(ConversionError::bad_request("remote image URLs are not fetched by this server; send the image as a data URL (base64)")),
        })
        .collect::<Result<Vec<_>, _>>()?;
    st.images.expand(&ids, sources).map_err(|e| ConversionError::bad_request(e.to_string()))
}

async fn run<T>(
    st: Arc<AppState>,
    conv: ConversationRequest,
    id_prefix: &str,
    seed: Option<u64>,
    ext: Extensions,
    configure: impl FnOnce(Gen<T>) -> Gen<T>,
) -> Result<Response, ConversionError>
where
    T: ProtocolRequest,
    Chunk<T>: Serialize + Send,
{
    for (name, val) in [("presence_penalty", ext.presence_penalty), ("frequency_penalty", ext.frequency_penalty)] {
        if val.is_some_and(|v| !(-2.0..=2.0).contains(&v)) {
            return Err(ConversionError::bad_request(format!("{name} must be in [-2, 2]")));
        }
    }
    let ext_budget = match ext.thinking_budget {
        Some(Ok(b)) => Some(b),
        Some(Err(msg)) => return Err(ConversionError::bad_request(msg)),
        None => None,
    };
    let (conv, encoded) = {
        let st_b = st.clone();
        tokio::task::spawn_blocking(move || {
            let res = encode(&st_b, &conv);
            (conv, res)
        })
        .await
        .map_err(|e| ConversionError::internal(format!("prompt encoding task failed: {e}")))?
    };
    let (prompt, images) = encoded?;
    let cfg = &st.cfg;
    let lambda = ext.hesitation.unwrap_or(cfg.hesitation_penalty);
    let hesitation = match st.think {
        Some((open, close)) if lambda > 0.0 && prompt.last() == Some(&open) => Some(Hesitation { lambda, ids: st.hes_ids.clone(), close }),
        _ => None,
    };
    if prompt.len() >= cfg.ctx {
        return Err(ConversionError::bad_request(format!(
            "prompt is {} tokens; this server's context window is {} tokens",
            prompt.len(),
            cfg.ctx
        )));
    }
    let io = &conv.inference_options;
    let room = cfg.ctx - prompt.len();
    // logprobs and prompt progress: chat completions only (the shapes are OpenAI's and llama.cpp's)
    let chat = id_prefix == "chatcmpl-";
    let logprobs = ext.logprobs.filter(|_| chat);
    let parse_tool_calls = conv.parsing_options.parse_tool_calls;
    let tool_call_initial = conv.parsing_options.tool_call_initial_stage;
    let max_new = io.max_tokens.map(|m| m as usize).unwrap_or(cfg.default_max_tokens).min(room);
    let requested_budget = ext_budget.or_else(|| {
        conv.conversation
            .thinking_mode
            .then_some(io.thinking_budget_tokens)
            .flatten()
            .filter(|&b| b > 0)
            .map(|b| usize::try_from(b).unwrap_or(usize::MAX))
    });
    let can_think_wrap = matches!(st.think, Some((open, _)) if !tool_call_initial && prompt.last() == Some(&open));
    let think_budget = if can_think_wrap {
        requested_budget.filter(|&b| b > 0 && b + 1 < max_new)
    } else {
        None
    };
    let think_stop = match (think_budget, st.think) {
        (Some(b), Some((_, close))) => Some((b, close)),
        _ => None,
    };
    let params = GenParams {
        max_new,
        temperature: io.temperature.unwrap_or(cfg.default_temperature),
        top_p: io.top_p.unwrap_or(cfg.default_top_p),
        top_k: ext.top_k.unwrap_or(cfg.default_top_k),
        presence_penalty: ext.presence_penalty.unwrap_or(0.0),
        frequency_penalty: ext.frequency_penalty.unwrap_or(0.0),
        seed,
        stop_token_ids: st.stop_ids.clone(),
        hesitation,
        ablate: ext.ablate,
        images: Arc::new(images),
        logprobs,
        progress: params_progress(&conv, &ext, chat),
        qwen_images: Arc::new(vec![]),
        think_stop,
        text_stop: (!conv.parsing_options.stop_sequences.is_empty()).then(|| engine::TextStop { tok: st.tok.clone(), parsing: conv.parsing_options.clone() }),
    };
    let id = engine::request_id(id_prefix);
    let model = conv.model.clone().filter(|m| !m.is_empty()).unwrap_or_else(|| cfg.model_name.clone());
    let c = &conv.conversation;
    let effort = c.reasoning_effort.map_or_else(|| "default".to_string(), |e| format!("{e:?}").to_lowercase());
    let ablate = params.ablate.map_or("default", |a| if a { "on" } else { "off" });
    tracing::info!(
        %id, %model, stream = conv.stream, thinking = c.thinking_mode, %effort, thinking_budget = ?think_budget,
        messages = c.messages.len(), tools = c.tools.len(), temperature = params.temperature, top_p = params.top_p, top_k = params.top_k,
        presence_penalty = params.presence_penalty, frequency_penalty = params.frequency_penalty,
        hesitation = params.hesitation.as_ref().map_or(0.0, |h| h.lambda), %ablate,
        "request"
    );
    let generator = configure(T::chunk_generator(&conv, id.clone(), model.clone()));
    let processor = StreamProcessor::new(generator, conv.parsing_options).with_tokenizer(st.tok.clone());
    let n_prompt = prompt.len();
    let progress = params.progress;
    let recover_on_eos = think_recover_on();
    let recover = match st.think {
        Some((_, close))
            if can_think_wrap
                && (recover_on_eos || think_budget.is_some())
                && params.max_new > 1 =>
        {
            Some(ThinkRecover {
                st: st.clone(),
                id: id.clone(),
                prompt: prompt.clone(),
                params: params.clone(),
                close_think: close,
                dsml_id: st.dsml_id,
                parse_tool_calls,
                recover_on_eos,
                budget: think_budget,
                generated: Vec::new(),
                exited_reasoning: false,
            })
        }
        _ => None,
    };
    let rx = st.engine.submit(id.clone(), prompt, params).map_err(|e| ConversionError::internal(e.to_string()))?;
    let failed = Arc::new(Mutex::new(None::<String>));
    let timing = Arc::new(Mutex::new(Timing::new()));
    // the side channels: logprobs waiting for the chunk that carries their tokens, prompt progress
    let lpq = logprobs.map(|_| Arc::new(Mutex::new(VecDeque::<TokenLogprobs>::new())));
    let (ptx, prx) = if progress {
        let (a, b) = tokio::sync::mpsc::unbounded_channel();
        (Some(a), Some(b))
    } else {
        (None, None)
    };
    let inference = inference_stream(rx, n_prompt, failed.clone(), timing.clone(), lpq.clone(), ptx, recover);

    if !conv.stream {
        let mut resp = T::Response::new(id, model, now(), n_prompt, 0);
        let mut chunks = pin!(processor.process(inference));
        while let Some(chunk) = chunks.next().await {
            resp.append(chunk.map_err(|e| ConversionError::internal(e.to_string()))?);
        }
        if let Some(err) = failed.lock().unwrap().take() {
            return Err(ConversionError::internal(format!("engine error: {err}")));
        }
        if let Some(q) = lpq {
            // every generated token's logprobs on the (only) choice
            let mut v = serde_json::to_value(&resp).map_err(|e| ConversionError::internal(e.to_string()))?;
            let content: Vec<serde_json::Value> = q.lock().unwrap().drain(..).map(|l| logprob_json(&st.tok, &l)).collect();
            if let Some(c) = v.get_mut("choices").and_then(|c| c.get_mut(0)) {
                c["logprobs"] = json!({"content": content});
            }
            return Ok(axum::Json(v).into_response());
        }
        return Ok(axum::Json(resp).into_response());
    }

    let tok = st.tok.clone();
    // An engine error ends the inference stream, and the processor then closes the reply as if it had finished
    // (OpenAI `stop`, Anthropic `end_turn`, Responses `completed`). Those closing chunks are dropped and the stream ends
    // with the protocol's error event instead (`tail`), so a client never takes a cut reply for a whole one.
    let cut = failed.clone();
    let events = processor.process(inference).filter(move |_| cut.lock().unwrap().is_none()).map(move |chunk| {
        let chunk = chunk.map_err(|e| std::io::Error::other(e.to_string()))?;
        let data = match &lpq {
            // the logprobs of the tokens generated since the previous chunk ride on the next chunk with
            // a choice (text the parser still holds back has its tokens' logprobs on an earlier chunk)
            Some(q) => {
                let mut v = serde_json::to_value(&chunk).map_err(std::io::Error::other)?;
                let mut q = q.lock().unwrap();
                if let Some(c) = v.get_mut("choices").and_then(|c| c.get_mut(0)).filter(|_| !q.is_empty()) {
                    c["logprobs"] = json!({"content": q.drain(..).map(|l| logprob_json(&tok, &l)).collect::<Vec<_>>()});
                }
                v.to_string()
            }
            None => serde_json::to_string(&chunk).map_err(std::io::Error::other)?,
        };
        Ok::<_, std::io::Error>(match <T::Response as ProtocolResponse>::chunk_event_type(&chunk) {
            Some(ev) => format!("event: {ev}\ndata: {data}\n\n"),
            None => format!("data: {data}\n\n"),
        })
    });
    // llama.cpp's prompt_progress chunks, merged in as the engine reports them
    let events: Pin<Box<dyn Stream<Item = std::io::Result<String>> + Send>> = match prx {
        Some(rx) => {
            let (pid, pmodel, created) = (id.clone(), model.clone(), now());
            let progress = tokio_stream::wrappers::UnboundedReceiverStream::new(rx).map(move |p| {
                Ok(format!("data: {}\n\n", json!({"id": pid, "object": "chat.completion.chunk", "created": created, "model": pmodel, "choices": [], "prompt_progress": p})))
            });
            Box::pin(events.merge(progress))
        }
        None => Box::pin(events),
    };
    // the end: the protocol's error event when the engine failed; else, for chat completions, a last chunk with
    // `timings` (llama.cpp's extension: clients show tok/s from it), and the protocol's done message
    let (tid, tmodel, kind, created) = (id.clone(), model.clone(), StreamKind::of(id_prefix), now());
    let done = <T::Response as ProtocolResponse>::done_message();
    let tail = tokio_stream::iter([()]).map(move |_| {
        if let Some(err) = failed.lock().unwrap().take() {
            let mut s = kind.error_event(&err);
            if let Some(m) = &done {
                s += &format!("data: {m}\n\n");
            }
            return Ok::<_, std::io::Error>(s);
        }
        let mut s = String::new();
        if chat {
            let t = timing.lock().unwrap().json(n_prompt);
            s += &format!("data: {}\n\n", json!({"id": tid, "object": "chat.completion.chunk", "created": created, "model": tmodel, "choices": [], "timings": t}));
        }
        if let Some(m) = &done {
            s += &format!("data: {m}\n\n");
        }
        Ok(s)
    });
    let events = events.chain(tail.filter(|r| !r.as_ref().is_ok_and(String::is_empty)));
    // SSE keepalives keep idle connections (long prefill, slow decode) alive across proxies
    let ka = kind.keepalive();
    let events = events.timeout(cfg.keepalive).map(move |r| r.unwrap_or_else(|_| Ok(ka.to_string())));
    let mut res = Response::new(Body::from_stream(events));
    let h = res.headers_mut();
    h.insert(header::CONTENT_TYPE, HeaderValue::from_static("text/event-stream; charset=utf-8"));
    h.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    h.insert("x-accel-buffering", HeaderValue::from_static("no"));
    Ok(res)
}

/// The protocol a streamed reply speaks, for its error and keepalive events.
#[derive(Clone, Copy)]
enum StreamKind {
    Chat,
    Messages,
    Responses,
}

impl StreamKind {
    fn of(id_prefix: &str) -> Self {
        match id_prefix {
            "msg_" => Self::Messages,
            "resp_" => Self::Responses,
            _ => Self::Chat,
        }
    }

    fn keepalive(self) -> &'static str {
        match self {
            Self::Messages => "event: ping\ndata: {\"type\":\"ping\"}\n\n",
            Self::Chat | Self::Responses => ": keep-alive\n\n",
        }
    }

    /// The event that ends a stream the engine failed in: an `error` object for chat completions (as the Qwen family
    /// sends it), Anthropic's `error` event, the Responses API's `error` event.
    fn error_event(self, err: &str) -> String {
        let message = format!("engine error: {err}");
        match self {
            Self::Chat => format!("data: {}\n\n", json!({"error": {"type": "server_error", "message": message}})),
            Self::Messages => format!("event: error\ndata: {}\n\n", json!({"type": "error", "error": {"type": "api_error", "message": message}})),
            Self::Responses => format!("event: error\ndata: {}\n\n", json!({"type": "error", "code": "server_error", "message": message, "param": null})),
        }
    }
}

/// The request streams llama.cpp's prompt_progress chunks.
fn params_progress(conv: &ConversationRequest, ext: &Extensions, chat: bool) -> bool {
    ext.progress && chat && conv.stream
}

fn think_recover_on() -> bool {
    std::env::var("LUMA_THINK_RECOVER").map_or(true, |v| v != "0")
}

/// One-shot continuation when DeepSeek stops inside `<think>` (premature EOS, or `thinking.budget_tokens`
/// reached without `</think>` / DSML tool calls): appends `</think>` to the live KV state and runs a single
/// continuation with the remaining `max_new` budget.
struct ThinkRecover {
    st: Arc<AppState>,
    id: String,
    prompt: Vec<u32>,
    params: GenParams,
    close_think: u32,
    dsml_id: Option<u32>,
    parse_tool_calls: bool,
    recover_on_eos: bool,
    budget: Option<usize>,
    generated: Vec<u32>,
    exited_reasoning: bool,
}

impl ThinkRecover {
    fn observe(&mut self, tok: u32) {
        self.generated.push(tok);
        if tok == self.close_think || (self.parse_tool_calls && self.dsml_id == Some(tok)) {
            self.exited_reasoning = true;
        }
    }

    fn still_in_reasoning(&self) -> bool {
        if self.exited_reasoning {
            return false;
        }
        if let Ok(text) = self.st.tok.decode(&self.generated, false) {
            if text.contains("</think>") || (self.parse_tool_calls && text.contains("｜DSML｜")) {
                return false;
            }
        }
        true
    }
}

struct InferenceStream {
    rx: tokio::sync::mpsc::UnboundedReceiver<Event>,
    n_prompt: usize,
    failed: Arc<Mutex<Option<String>>>,
    timing: Arc<Mutex<Timing>>,
    lpq: Option<Arc<Mutex<VecDeque<TokenLogprobs>>>>,
    progress: Option<tokio::sync::mpsc::UnboundedSender<serde_json::Value>>,
    recover: Option<ThinkRecover>,
    admitted: bool,
    done: bool,
}

impl InferenceStream {
    fn try_think_continue(&mut self, rec: ThinkRecover, is_budget: bool) -> Option<std::task::Poll<Option<InferenceChunk>>> {
        use std::task::Poll;
        let total_len = rec.prompt.len() + rec.generated.len() + 1;
        let rem = rec
            .params
            .max_new
            .saturating_sub(rec.generated.len() + 1)
            .min(rec.st.cfg.ctx.saturating_sub(total_len));
        if rem == 0 {
            return None;
        }
        let close = rec.close_think;
        if is_budget {
            tracing::info!(
                id = %rec.id,
                reasoning_tokens = rec.generated.len(),
                remaining = rem,
                "DeepSeek thinking budget reached; injecting </think> continuation"
            );
        } else {
            tracing::warn!(
                id = %rec.id,
                reasoning_tokens = rec.generated.len(),
                remaining = rem,
                "DeepSeek stopped inside <think>; injecting </think> continuation"
            );
        }
        let mut cont_prompt = rec.prompt;
        cont_prompt.extend_from_slice(&rec.generated);
        cont_prompt.push(close);
        let mut cont_params = rec.params;
        cont_params.max_new = rem;
        cont_params.think_stop = None;
        if let Some(s) = &mut cont_params.text_stop {
            // the reply goes on after the `</think>` added here
            s.parsing.reasoning_initial_stage = None;
        }
        cont_params.hesitation = None;
        cont_params.progress = false;
        match rec.st.engine.submit(format!("{}-r", rec.id), cont_prompt, cont_params) {
            Ok(rx2) => {
                self.rx = rx2;
                self.progress = None;
                if let Some(q) = &self.lpq {
                    q.lock().unwrap().push_back(TokenLogprobs { token: close, logprob: 0.0, top: vec![] });
                }
                self.timing.lock().unwrap().token();
                Some(Poll::Ready(Some(InferenceChunk::Token { token_id: close })))
            }
            Err(e) => {
                *self.failed.lock().unwrap() = Some(e.to_string());
                self.done = true;
                Some(Poll::Ready(None))
            }
        }
    }
}

impl Stream for InferenceStream {
    type Item = InferenceChunk;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut std::task::Context<'_>) -> std::task::Poll<Option<Self::Item>> {
        use std::task::Poll;
        let this = self.as_mut().get_mut();
        if this.done {
            return Poll::Ready(None);
        }
        loop {
            match this.rx.poll_recv(cx) {
                Poll::Pending => return Poll::Pending,
                Poll::Ready(None) => {
                    this.done = true;
                    return Poll::Ready(None);
                }
                Poll::Ready(Some(ev)) => match ev {
                    Event::Admitted { cached } => {
                        if !this.admitted {
                            this.admitted = true;
                            this.timing.lock().unwrap().admitted(cached);
                            return Poll::Ready(Some(ready_chunk(this.n_prompt, cached)));
                        }
                    }
                    Event::Progress { total, cache, processed, ms } => {
                        if let Some(p) = &this.progress {
                            let _ = p.send(json!({"total": total, "cache": cache, "processed": processed, "time_ms": ms}));
                        }
                    }
                    Event::Logprobs(l) => {
                        if let Some(q) = &this.lpq {
                            q.lock().unwrap().push_back(*l);
                        }
                    }
                    Event::Token(t) => {
                        if let Some(rec) = &mut this.recover {
                            rec.observe(t);
                        }
                        this.timing.lock().unwrap().token();
                        return Poll::Ready(Some(InferenceChunk::Token { token_id: t }));
                    }
                    Event::Done { finish: Finish::Stop, .. } => {
                        if let Some(rec) = this.recover.take() {
                            if rec.recover_on_eos && rec.still_in_reasoning() {
                                if let Some(res) = this.try_think_continue(rec, false) {
                                    return res;
                                }
                            }
                        }
                        this.done = true;
                        return Poll::Ready(Some(InferenceChunk::Finish { finish_reason: InferenceFinishReason::Stop }));
                    }
                    Event::Done { finish: Finish::Length, .. } => {
                        if let Some(rec) = this.recover.take() {
                            if rec.budget.is_some_and(|b| rec.generated.len() == b) && rec.still_in_reasoning() {
                                if let Some(res) = this.try_think_continue(rec, true) {
                                    return res;
                                }
                            }
                        }
                        this.done = true;
                        return Poll::Ready(Some(InferenceChunk::Finish { finish_reason: InferenceFinishReason::Length }));
                    }
                    Event::Done { finish: Finish::Cancelled, .. } => {
                        this.done = true;
                        return Poll::Ready(None);
                    }
                    Event::Error(e) => {
                        *this.failed.lock().unwrap() = Some(e);
                        this.done = true;
                        return Poll::Ready(None);
                    }
                },
            }
        }
    }
}

/// Engine events -> recipe inference chunks. Dropping the stream drops the receiver, which cancels generation.
/// Logprobs go to `lpq`, progress reports to `progress`.
fn inference_stream(
    rx: tokio::sync::mpsc::UnboundedReceiver<Event>,
    n_prompt: usize,
    failed: Arc<Mutex<Option<String>>>,
    timing: Arc<Mutex<Timing>>,
    lpq: Option<Arc<Mutex<VecDeque<TokenLogprobs>>>>,
    progress: Option<tokio::sync::mpsc::UnboundedSender<serde_json::Value>>,
    recover: Option<ThinkRecover>,
) -> Pin<Box<dyn Stream<Item = InferenceChunk> + Send>> {
    // the start (Anthropic message_start, the first OpenAI chunk) waits for the engine's admission, which
    // knows the prompt tokens reused from the conversation cache: the usage reports them (cached_tokens,
    // prompt_cache_hit_tokens; cache_read_input_tokens with input_tokens the rest)
    Box::pin(InferenceStream { rx, n_prompt, failed, timing, lpq, progress, recover, admitted: false, done: false })
}

/// The inference start: the prompt's length and the tokens of it reused from the cache.
fn ready_chunk(n_prompt: usize, cached: usize) -> InferenceChunk {
    InferenceChunk::Ready {
        system_fingerprint: Some("luma".into()),
        prompt_usage: PromptUsage { prompt_tokens: n_prompt, prompt_cache_hit_tokens: cached.min(n_prompt) },
    }
}

/// Request timing as seen by the HTTP layer: prompt = submit -> first token, predicted = first -> last token.
pub(crate) struct Timing {
    start: std::time::Instant,
    first: Option<std::time::Instant>,
    last: Option<std::time::Instant>,
    n: usize,
    /// prompt tokens reused from the conversation cache
    cached: usize,
}

impl Timing {
    pub(crate) fn new() -> Self {
        Self { start: std::time::Instant::now(), first: None, last: None, n: 0, cached: 0 }
    }
    pub(crate) fn token(&mut self) {
        let t = std::time::Instant::now();
        self.first.get_or_insert(t);
        self.last = Some(t);
        self.n += 1;
    }
    /// The prompt tokens the engine reused from the conversation cache (not prefilled).
    pub(crate) fn admitted(&mut self, cached: usize) {
        self.cached = cached;
    }
    /// llama.cpp's `timings` object: `prompt_n` the prompt tokens processed, `cache_n` those reused from the cache.
    pub(crate) fn json(&self, n_prompt: usize) -> serde_json::Value {
        let ms = |a: std::time::Instant, b: std::time::Instant| (b - a).as_secs_f64() * 1e3;
        let prompt_ms = self.first.map_or(0.0, |f| ms(self.start, f));
        // the first token comes with the prefill; decode speed is over the tokens after it
        let predicted_ms = match (self.first, self.last) { (Some(f), Some(l)) => ms(f, l), _ => 0.0 };
        let dn = self.n.saturating_sub(1);
        let cache_n = self.cached.min(n_prompt);
        let prompt_n = n_prompt - cache_n;
        json!({
            "cache_n": cache_n,
            "prompt_n": prompt_n, "prompt_ms": prompt_ms,
            "prompt_per_second": if prompt_ms > 0.0 { prompt_n as f64 * 1e3 / prompt_ms } else { 0.0 },
            "predicted_n": self.n, "predicted_ms": predicted_ms,
            "predicted_per_second": if predicted_ms > 0.0 { dn as f64 * 1e3 / predicted_ms } else { 0.0 },
        })
    }
}

pub(crate) fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn prep_state() -> Arc<AppState> {
        use std::io::Read;
        let mut bytes = Vec::new();
        let gz = std::fs::read(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/tokenizer-v41.json.gz")).unwrap();
        flate2::read::GzDecoder::new(&gz[..]).read_to_end(&mut bytes).unwrap();
        let tok = Arc::new(Tokenizer::from_bytes(bytes).unwrap());
        let t = tok.clone();
        let engine = EngineHandle::spawn(move |_| Ok(Box::new(mock::MockEngine::new(t, mock::MockMode::Scripted)))).unwrap();
        AppState::new(engine, tok, ServerConfig { vision: true, ..Default::default() }).unwrap()
    }

    #[test]
    fn generation_preparation_matches_protocol_ids() {
        fn check<T: DeserializeOwned + ProtocolRequest>(st: &AppState, raw: serde_json::Value, normalized: serde_json::Value) {
            let (req, ext) = parse_generation::<T>(st, &serde_json::to_vec(&raw).unwrap()).unwrap();
            assert_eq!((ext.top_k, ext.hesitation, ext.presence_penalty, ext.frequency_penalty), (Some(3), Some(1.5), Some(-0.25), Some(0.5)));
            assert_eq!((ext.ablate, ext.logprobs, ext.progress), (Some(false), Some(20), true));
            let conv = req.convert(ConversionOptions::default()).unwrap();
            assert_eq!(conv.model.as_deref(), Some(st.cfg.model_name.as_str()));
            let reference = serde_json::from_value::<T>(normalized).unwrap().convert(ConversionOptions::default()).unwrap();
            let ids = DeepseekV41Encoding::new().with_tokenizer(st.tok.clone()).encode(&reference.conversation).unwrap();
            let (actual, images) = encode(st, &conv).unwrap();
            assert_eq!(actual.as_slice(), ids.as_slice());
            assert!(images.is_empty());
        }
        let st = prep_state();
        for (proto, key) in [("chat", "messages"), ("messages", "messages"), ("responses", "input")] {
            let request = |text: &str| {
                let mut v = json!({"max_tokens": 42});
                v[key] = if key == "input" { json!(text) } else { json!([{"role":"user","content":text}]) };
                v
            };
            let mut normalized = request("quoted <|image|> 你好");
            normalized["model"] = json!(st.cfg.model_name);
            let mut raw = request("quoted <｜image｜> 你好");
            raw.as_object_mut().unwrap().extend(json!({"top_k":3.75, "hesitation_penalty":1.5, "presence_penalty":-0.25, "frequency_penalty":0.5,
                "ablate":false, "logprobs":true, "top_logprobs":27, "return_progress":true}).as_object().unwrap().clone());
            match proto {
                "chat" => check::<ChatCompletionRequest>(&st, raw, normalized),
                "messages" => check::<MessagesRequest>(&st, raw, normalized),
                _ => check::<ResponsesRequest>(&st, raw, normalized),
            }
        }
        let body = br#"{"n":2,"presence_penalty":9,"messages":[],"ablate":"not a boolean"}"#;
        let (req, ext) = parse_generation::<ChatCompletionRequest>(&st, body).unwrap();
        assert_eq!(ext.ablate, None);
        assert_eq!(req.convert(ConversionOptions::default()).err().unwrap().to_string(), "Invalid n value (currently only n = 1 is supported)");
        let broken = br#"{"model":,"ablate":null}"#;
        assert_eq!(parse_generation::<ChatCompletionRequest>(&st, broken).err().unwrap().to_string(),
            parse::<serde_json::Value>(broken).unwrap_err().to_string());
    }

    #[test]
    fn image_preparation_preserves_span_and_text_ids() {
        use base64::Engine as _;
        use crate::vision::{IMAGE_TOKEN_ID, num_image_tokens, plan_grid};
        let st = prep_state();
        let mut png = std::io::Cursor::new(Vec::new());
        image::DynamicImage::new_rgb8(2, 2).write_to(&mut png, image::ImageFormat::Png).unwrap();
        let url = format!("data:image/png;base64,{}", base64::engine::general_purpose::STANDARD.encode(png.get_ref()));
        let raw = json!({"messages":[{"role":"user","content":[{"type":"text","text":"quoted <｜image｜>"},
            {"type":"image_url","image_url":{"url":url}},{"type":"text","text":"after"}]}]});
        let (req, _) = parse_generation::<ChatCompletionRequest>(&st, &serde_json::to_vec(&raw).unwrap()).unwrap();
        let conv = req.convert(ConversionOptions::default()).unwrap();
        let rendered = DeepseekV41Encoding::new().render_conversation(&conv.conversation);
        assert_eq!(rendered.image_sources.len(), 1);
        assert!(rendered.prompt.contains("quoted <|image|>"));
        let prompt = rendered.prompt.replace(IMAGE_SPECIAL_TOKEN, &st.tok.id_to_token(IMAGE_TOKEN_ID).unwrap());
        let mut reference = st.tok.encode(prompt.as_str(), false).unwrap().get_ids().to_vec();
        let at = reference.iter().position(|&id| id == IMAGE_TOKEN_ID).unwrap();
        let (h, w, _, _) = plan_grid(2, 2);
        let count = num_image_tokens(h, w);
        reference.splice(at..=at, std::iter::repeat_n(IMAGE_TOKEN_ID, count));
        let (actual, images) = encode(&st, &conv).unwrap();
        assert_eq!(actual, reference);
        assert_eq!(images.len(), 1);
        assert_eq!((images[0].start, images[0].len()), (at, count));
    }

    /// A turn's images from the turns before are not decoded again unless asked for, and one that changed in place (the
    /// same size, the same tokens) is the new one: the cache key differs from its first token on.
    #[test]
    fn a_turns_old_images_are_remembered_by_content() {
        use crate::vision::{Pixels, cache_key};
        use base64::Engine as _;
        let url = |v: u8| {
            let mut png = std::io::Cursor::new(Vec::new());
            image::RgbImage::from_fn(60, 40, |x, y| image::Rgb([v, x as u8, y as u8])).write_to(&mut png, image::ImageFormat::Png).unwrap();
            format!("data:image/png;base64,{}", base64::engine::general_purpose::STANDARD.encode(png.get_ref()))
        };
        let turn = |st: &AppState, images: &[u8]| {
            let messages: Vec<_> = images.iter().map(|&v| json!({"role":"user","content":[{"type":"image_url","image_url":{"url":url(v)}},{"type":"text","text":"look"}]})).collect();
            let (req, _) = parse_generation::<ChatCompletionRequest>(st, &serde_json::to_vec(&json!({"messages":messages})).unwrap()).unwrap();
            encode(st, &req.convert(ConversionOptions::default()).unwrap()).unwrap()
        };
        let st = prep_state();
        let (first, a) = turn(&st, &[10, 20]);
        let old = cache_key(&first, &a);
        // the next turn, its second image exchanged, another behind it
        let ((ids, b), (fresh_ids, f)) = (turn(&st, &[10, 99, 30]), turn(&prep_state(), &[10, 99, 30]));
        assert_eq!(ids, fresh_ids);
        assert!(matches!(b[0].pixels, Pixels::Source(_)) && b[1..].iter().all(|i| matches!(i.pixels, Pixels::Patches(_))));
        let key = cache_key(&ids, &b);
        assert_eq!(key, cache_key(&ids, &f));
        assert_eq!(key.iter().zip(&old).position(|(x, y)| x != y), Some(b[1].start));
        // the turn after knows all of them, and gives what a server that never saw them gives
        for (k, n) in turn(&st, &[10, 99, 30]).1.iter().zip(&f) {
            assert!(matches!(k.pixels, Pixels::Source(_)));
            assert_eq!((k.start, k.n_vit_h, k.n_vit_w, k.n_llm_h, k.n_llm_w, &k.types, k.hash), (n.start, n.n_vit_h, n.n_vit_w, n.n_llm_h, n.n_llm_w, &n.types, n.hash));
            assert_eq!(k.patches().unwrap(), n.patches().unwrap());
        }
    }

    /// A conversation whose tool call and tool result quote both image-token spellings (raw UTF-8 and JSON-escaped)
    /// is the 400 that stuck a session; neutralized, it converts and renders with no image placeholder.
    #[test]
    fn image_tokens_in_text_convert() {
        let body = |a: &str, b: &str| {
            format!(
                r#"{{"model": "luma", "messages": [
                    {{"role": "user", "content": "read the file"}},
                    {{"role": "assistant", "content": "", "tool_calls": [{{"id": "c1", "type": "function",
                        "function": {{"name": "read", "arguments": "{{\"q\": \"{a}\"}}"}}}}]}},
                    {{"role": "tool", "tool_call_id": "c1", "content": "// the template writes `{a}`; 1017: `{b}`"}}]}}"#
            )
        };
        let rewrites = [IMAGE_SPECIAL_TOKEN, "<\u{ff5c}deepseek_image\u{ff5c}>"].map(|t| (t.to_string(), t.replace('\u{ff5c}', "|")));
        let convert = |v: serde_json::Value| serde_json::from_value::<ChatCompletionRequest>(v).unwrap().convert(ConversionOptions::default());
        let raw = body(IMAGE_SPECIAL_TOKEN, &rewrites[1].0);
        assert!(convert(parse(raw.as_bytes()).unwrap()).is_err());
        for b in [raw, body(r"<\uff5cimage\uff5c>", r"<\uff5cdeepseek_image\uff5c>")] {
            let mut v: serde_json::Value = parse(b.as_bytes()).unwrap();
            neutralize_image_tokens(&mut v, &rewrites);
            let conv = convert(v).expect("converts after neutralizing");
            let rendered = DeepseekV41Encoding::new().render_conversation(&conv.conversation);
            assert!(rendered.image_sources.is_empty());
            assert!(rendered.prompt.contains("`<|image|>`; 1017: `<|deepseek_image|>`"));
            assert!(rewrites.iter().all(|(from, _)| !rendered.prompt.contains(from.as_str())));
        }
    }

    #[test]
    fn web_ui_flag_parsing() {
        assert!(web_ui_enabled(None));
        assert!(web_ui_enabled(Some("1")));
        assert!(web_ui_enabled(Some("")));
        assert!(!web_ui_enabled(Some("0")));
    }
}
