//! The Qwen3.8 family's HTTP API end to end against mock engines: reasoning_content, tool_calls (whole and streamed),
//! tool results, thinking off (reasoning_effort none, chat_template_kwargs / template_vars), forced tool_choice, the
//! thinking budget's second pass, stop strings, discovery (/v1/models, /props, /health), image input through a
//! stand-in encoder (and the encoder process's protocol against a stand-in script).

use std::io::Read;
use std::sync::{Arc, LazyLock, Mutex};
use std::time::Duration;

use anyhow::Result;
use luma::qwen::image::{IMAGE_PAD, QwenImage};
use luma::server::mock::{MOCK_REASONING, MOCK_REPLY, MockEngine, MockMode};
use luma::server::qwen::Qwen;
use luma::server::qwen::tokenizer::QwenTokenizer;
use luma::server::qwen::vision::{self, Encoder, N_EMBD, Process, ProcessArgs, Rows, Vision, VisionError};
use luma::server::{AppState, Emit, Engine, EngineHandle, Finish, GenParams, ServerConfig};
use serde_json::{Value, json};
use sha2::Digest;

const DATA: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data");
const MODEL: &str = "qwen3.8-flash-next-unsloth-ud-iq3_xxs";

fn load_qwen() -> Qwen {
    let gz = std::fs::read(format!("{DATA}/tokenizer-qwen38.json.gz")).unwrap();
    let mut json = Vec::new();
    flate2::read::GzDecoder::new(&gz[..]).read_to_end(&mut json).unwrap();
    let tok = QwenTokenizer::from_hf(tokenizers::Tokenizer::from_bytes(json).unwrap()).unwrap();
    let tpl = std::fs::read_to_string(format!("{DATA}/qwen38-chat_template.jinja")).unwrap();
    Qwen::new(tok, tpl).unwrap()
}

static QWEN: LazyLock<Arc<Qwen>> = LazyLock::new(|| Arc::new(load_qwen()));

async fn start_on(q: Arc<Qwen>, make: impl FnOnce(Arc<tokenizers::Tokenizer>) -> Box<dyn Engine> + Send + 'static) -> String {
    start_on_ctx(q, 262144, make).await
}

async fn start_on_ctx(q: Arc<Qwen>, ctx: usize, make: impl FnOnce(Arc<tokenizers::Tokenizer>) -> Box<dyn Engine> + Send + 'static) -> String {
    let tok = q.tok.hf.clone();
    let engine = EngineHandle::spawn(move |_| Ok(make(tok))).unwrap();
    let cfg = ServerConfig { model_name: MODEL.into(), ctx, default_top_p: 0.95, default_top_k: 20, ..ServerConfig::default() };
    let st = AppState::new_qwen(engine, q, cfg).unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(luma::server::serve(listener, st));
    base
}

async fn start_with(make: impl FnOnce(Arc<tokenizers::Tokenizer>) -> Box<dyn Engine> + Send + 'static) -> String {
    start_on(QWEN.clone(), make).await
}

async fn start() -> String {
    start_with(|tok| Box::new(MockEngine::new(tok, MockMode::ScriptedQwen))).await
}

async fn post(base: &str, path: &str, body: Value) -> (u16, String) {
    let r = reqwest::Client::new().post(format!("{base}{path}")).json(&body).send().await.unwrap();
    (r.status().as_u16(), r.text().await.unwrap())
}

async fn chat(base: &str, body: Value) -> Value {
    let (status, text) = post(base, "/v1/chat/completions", body).await;
    assert_eq!(status, 200, "{text}");
    serde_json::from_str(&text).unwrap()
}

/// SSE body -> data objects (`[DONE]` as null).
fn sse(text: &str) -> Vec<Value> {
    text.split("\n\n")
        .filter(|f| !f.trim().is_empty() && !f.starts_with(':'))
        .map(|f| {
            let d = f.lines().find_map(|l| l.strip_prefix("data: ")).unwrap();
            if d == "[DONE]" { Value::Null } else { serde_json::from_str(d).unwrap() }
        })
        .collect()
}

fn weather() -> Value {
    json!([{"type": "function", "function": {"name": "get_weather", "description": "Weather for a city",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}, "required": ["city"]}}}])
}

fn user(text: &str) -> Value {
    json!([{"role": "system", "content": "You are helpful."}, {"role": "user", "content": text}])
}

#[tokio::test]
async fn reasoning_and_tool_call() {
    let base = start().await;
    let r = chat(&base, json!({"model": MODEL, "messages": user("Weather in Lisbon?"), "tools": weather()})).await;
    let c = &r["choices"][0];
    assert_eq!(c["finish_reason"], "tool_calls", "{r}");
    let m = &c["message"];
    assert_eq!(m["reasoning_content"], format!("{MOCK_REASONING}\n"));
    assert_eq!(m["content"], "I'll call get_weather.");
    let calls = m["tool_calls"].as_array().unwrap();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0]["type"], "function");
    assert_eq!(calls[0]["function"]["name"], "get_weather");
    let args: Value = serde_json::from_str(calls[0]["function"]["arguments"].as_str().unwrap()).unwrap();
    assert_eq!(args, json!({"city": "mock"}));
    assert!(calls[0]["id"].as_str().unwrap().starts_with("call_"));
    assert_eq!(r["model"], MODEL);
    assert_eq!(r["object"], "chat.completion");
    let u = &r["usage"];
    assert!(u["prompt_tokens"].as_u64().unwrap() > 100);
    assert_eq!(u["total_tokens"].as_u64().unwrap(), u["prompt_tokens"].as_u64().unwrap() + u["completion_tokens"].as_u64().unwrap());
}

#[tokio::test]
async fn streamed_tool_call() {
    let base = start().await;
    let (status, text) = post(
        &base,
        "/v1/chat/completions",
        json!({"messages": user("Weather in Lisbon?"), "tools": weather(), "stream": true, "stream_options": {"include_usage": true}}),
    )
    .await;
    assert_eq!(status, 200);
    let chunks = sse(&text);
    assert!(chunks.last().unwrap().is_null(), "ends with [DONE]");
    let chunks = &chunks[..chunks.len() - 1];
    assert_eq!(chunks[0]["choices"][0]["delta"]["role"], "assistant");
    let (mut reasoning, mut content, mut name, mut args, mut id) = (String::new(), String::new(), String::new(), String::new(), String::new());
    for c in chunks {
        assert_eq!(c["object"], "chat.completion.chunk");
        let d = &c["choices"][0]["delta"];
        reasoning += d["reasoning_content"].as_str().unwrap_or("");
        content += d["content"].as_str().unwrap_or("");
        for tc in d["tool_calls"].as_array().into_iter().flatten() {
            assert_eq!(tc["index"], 0);
            name += tc["function"]["name"].as_str().unwrap_or("");
            args += tc["function"]["arguments"].as_str().unwrap_or("");
            id += tc["id"].as_str().unwrap_or("");
        }
    }
    assert_eq!(reasoning, format!("{MOCK_REASONING}\n"));
    assert_eq!(content, "I'll call get_weather.");
    assert_eq!(name, "get_weather");
    assert!(id.starts_with("call_"));
    assert_eq!(serde_json::from_str::<Value>(&args).unwrap(), json!({"city": "mock"}));
    let last = chunks.last().unwrap();
    assert_eq!(last["choices"][0]["finish_reason"], "tool_calls");
    assert!(last["usage"]["completion_tokens"].as_u64().unwrap() > 10);
    assert!(last["timings"]["predicted_n"].as_u64().is_some());
    // the arguments streamed in pieces: the call is announced before its value is complete
    assert!(chunks.iter().filter(|c| c["choices"][0]["delta"]["tool_calls"].is_array()).count() >= 3);
}

#[tokio::test]
async fn tool_result_turn() {
    let base = start().await;
    let messages = json!([
        {"role": "user", "content": "Weather in Lisbon?"},
        {"role": "assistant", "content": "", "reasoning_content": "Call it.", "tool_calls": [
            {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\": \"Lisbon\"}"}}]},
        {"role": "tool", "tool_call_id": "call_1", "content": "Sunny, 24 C"}]);
    let r = chat(&base, json!({"messages": messages, "tools": weather()})).await;
    let c = &r["choices"][0];
    assert_eq!(c["finish_reason"], "stop");
    assert_eq!(c["message"]["content"], "The tool returned: Sunny, 24 C");
    assert!(c["message"].get("tool_calls").is_none());
}

#[tokio::test]
async fn thinking_off() {
    let base = start().await;
    for extra in [
        json!({"reasoning_effort": "none"}),
        json!({"chat_template_kwargs": {"enable_thinking": false}, "temperature": 0}),
        json!({"template_vars": {"enable_thinking": false}, "chat_template_kwargs": {"enable_thinking": false}, "temperature": 0}),
        json!({"reasoning": {"effort": "minimal"}}),
    ] {
        let mut body = json!({"messages": user("Hi"), "max_tokens": 64});
        body.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        let r = chat(&base, body.clone()).await;
        let m = &r["choices"][0]["message"];
        assert_eq!(m["content"], MOCK_REPLY, "{body}");
        assert!(m.get("reasoning_content").is_none(), "{body}: {r}");
        assert_eq!(r["choices"][0]["finish_reason"], "stop");
    }
    // the default thinks
    let r = chat(&base, json!({"messages": user("Hi"), "reasoning_effort": "high"})).await;
    assert_eq!(r["choices"][0]["message"]["reasoning_content"], format!("{MOCK_REASONING}\n"));
    // an effort the template does not know is a 400
    let (status, text) = post(&base, "/v1/chat/completions", json!({"messages": user("Hi"), "reasoning_effort": "bogus"})).await;
    assert_eq!(status, 400, "{text}");
}

#[tokio::test]
async fn forced_tool_choice() {
    let base = start().await;
    // thinking off: the prompt ends with the call's opening and the reply is the rest of the call
    let r = chat(&base, json!({"messages": user("Lisbon"), "tools": weather(), "tool_choice": "required", "reasoning_effort": "none"})).await;
    let c = &r["choices"][0];
    assert_eq!(c["finish_reason"], "tool_calls", "{r}");
    assert_eq!(c["message"]["tool_calls"][0]["function"]["name"], "get_weather");
    // tool_choice none: no tools offered, a plain answer
    let r = chat(&base, json!({"messages": user("Lisbon"), "tools": weather(), "tool_choice": "none"})).await;
    assert_eq!(r["choices"][0]["message"]["content"], MOCK_REPLY);
}

#[tokio::test]
async fn max_tokens_and_stop() {
    let base = start().await;
    let r = chat(&base, json!({"messages": user("Hi"), "max_tokens": 3})).await;
    assert_eq!(r["choices"][0]["finish_reason"], "length");
    assert_eq!(r["usage"]["completion_tokens"], 3);
    let r = chat(&base, json!({"messages": user("Hi"), "reasoning_effort": "none", "stop": ["mock"]})).await;
    assert_eq!(r["choices"][0]["finish_reason"], "stop");
    assert_eq!(r["choices"][0]["message"]["content"], "Hello from the Luma ");
}

/// The context check keeps the engine's margin (qwen::serve refuses prompt + 9 >= context: its verify window writes
/// past the position): a prompt that leaves no room is a 400 here, never the engine's 500, and one more position
/// answers one token.
#[tokio::test]
async fn context_edge_is_a_400() {
    let body = json!({"messages": user("Hi")});
    let n = chat(&start().await, body.clone()).await["usage"]["prompt_tokens"].as_u64().unwrap() as usize;
    let mock = |tok| Box::new(MockEngine::new(tok, MockMode::ScriptedQwen)) as Box<dyn Engine>;
    let (status, text) = post(&start_on_ctx(QWEN.clone(), n + 9, mock).await, "/v1/chat/completions", body.clone()).await;
    assert_eq!(status, 400, "{text}");
    let r = chat(&start_on_ctx(QWEN.clone(), n + 10, mock).await, body).await;
    assert_eq!((r["choices"][0]["finish_reason"].as_str(), r["usage"]["completion_tokens"].as_u64()), (Some("length"), Some(1)));
}

/// Reasons forever (a cycle of words) until the prompt has closed the thinking, then answers. Records each call's
/// prompt length, the tokens it got out (the last one refused included) and its images.
struct Thinker {
    tok: Arc<tokenizers::Tokenizer>,
    prompts: Arc<Mutex<Vec<(usize, usize, Vec<QwenImage>)>>>,
}

impl Engine for Thinker {
    fn generate(&mut self, prompt: &[u32], p: &GenParams, emit: &mut dyn Emit) -> Result<Finish> {
        let text = self.tok.decode(prompt, false).unwrap();
        let mut n = 0;
        let mut out = |t: u32| {
            n += 1;
            emit.token(t, None)
        };
        let f = if text.ends_with("</think>\n\n") {
            let ids = self.tok.encode("Answer.<|im_end|>", false).unwrap().get_ids().to_vec();
            if ids.iter().all(|&t| out(t)) { Finish::Stop } else { Finish::Cancelled }
        } else {
            let words = self.tok.encode(" one two three", false).unwrap().get_ids().to_vec();
            let mut i = 0;
            while out(words[i % words.len()]) {
                i += 1;
            }
            Finish::Cancelled
        };
        self.prompts.lock().unwrap().push((prompt.len(), n, p.qwen_images.to_vec()));
        Ok(f)
    }
}

#[tokio::test]
async fn thinking_budget_wraps_up() {
    let prompts = Arc::new(Mutex::new(vec![]));
    let p2 = prompts.clone();
    let base = start_with(move |tok| Box::new(Thinker { tok, prompts: p2 })).await;
    // max_tokens 1100: the thinking gets 1100 - 512 tokens, then the wrap-up closes it and the answer follows
    let r = chat(&base, json!({"messages": user("Think."), "max_tokens": 1100})).await;
    let m = &r["choices"][0]["message"];
    assert!(m["reasoning_content"].as_str().unwrap().ends_with("time to give my answer.\n"), "{r}");
    assert_eq!(m["content"], "Answer.");
    assert_eq!(r["choices"][0]["finish_reason"], "stop");
    let p = prompts.lock().unwrap().clone();
    assert_eq!(p.len(), 2, "a second pass after the wrap-up");
    assert!(p[1].0 > p[0].0 + 588);
    // the engine stopped at the budget's last token, not when the server stopped reading (its live state is the
    // reply as sent: the second pass resumes there)
    assert_eq!(p[0].1, 588, "tokens the first pass generated");
    // reasoning_budget_tokens: a budget of the request's own
    let r = chat(&base, json!({"messages": user("Think."), "max_tokens": 200, "reasoning_budget_tokens": 20})).await;
    assert_eq!(r["choices"][0]["message"]["content"], "Answer.");
}

/// One token over and over: the reply ends at 256 of them (Strata #606).
struct Repeater(u32);

impl Engine for Repeater {
    fn generate(&mut self, _prompt: &[u32], _p: &GenParams, emit: &mut dyn Emit) -> Result<Finish> {
        while emit.token(self.0, None) {}
        Ok(Finish::Cancelled)
    }
}

#[tokio::test]
async fn repeated_token_ends_reply() {
    let id = QWEN.tok.token_id("Ġthe").unwrap();
    let base = start_with(move |_| Box::new(Repeater(id))).await;
    let r = tokio::time::timeout(Duration::from_secs(30), chat(&base, json!({"messages": user("x"), "reasoning_effort": "none", "max_tokens": 5000})))
        .await
        .unwrap();
    assert_eq!(r["choices"][0]["finish_reason"], "length");
    assert_eq!(r["usage"]["completion_tokens"], 256);
}

/// `/tokenize` counts plain text: a chat-template tag in it stays text, not its special token (the real-prompt probe
/// counts generated text this way).
#[tokio::test]
async fn tokenize_counts_plain_text() {
    let base = start().await;
    let text = "Hello <|im_start|>assistant world";
    let (status, body) = post(&base, "/tokenize", json!({"content": text, "add_special": false})).await;
    assert_eq!(status, 200, "{body}");
    let v: Value = serde_json::from_str(&body).unwrap();
    let ids: Vec<u32> = v["tokens"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect();
    assert_eq!(ids, QWEN.tok.encode(text, &[(0, text.len())]).unwrap());
    assert!(!ids.contains(&QWEN.tok.token_id("<|im_start|>").unwrap()), "{ids:?}");
    let (status, _) = post(&base, "/tokenize", json!({"text": text})).await;
    assert_eq!(status, 400);
}

#[tokio::test]
async fn discovery_and_other_routes() {
    let base = start().await;
    let get = |p: &str| {
        let url = format!("{base}{p}");
        async move { reqwest::get(url).await.unwrap().json::<Value>().await.unwrap() }
    };
    let m = get("/v1/models").await;
    assert_eq!(m["data"][0]["id"], MODEL);
    assert_eq!(m["data"][0]["meta"]["n_ctx"], 262144);
    assert_eq!(m["data"][0]["architecture"]["input_modalities"], json!(["text"]));
    let p = get("/props").await;
    assert_eq!(p["default_generation_settings"]["n_ctx"], 262144);
    assert_eq!(p["default_generation_settings"]["params"]["top_k"], 20);
    assert_eq!(p["eos_token"], "<|im_end|>");
    assert_eq!(p["modalities"]["vision"], false);
    assert_eq!(get("/health").await["status"], "ok");
    // /v1/responses is not implemented for Qwen (400), while /v1/messages is supported (200)
    let (status, _) = post(&base, "/v1/responses", json!({"model": MODEL, "input": "hi"})).await;
    assert_eq!(status, 400);
    let (status, text) = post(&base, "/v1/messages", json!({"model": MODEL, "max_tokens": 10, "messages": [{"role": "user", "content": "hi"}]})).await;
    assert_eq!(status, 200, "{text}");
    // images are refused without --mmproj
    let img = json!([{"role": "user", "content": [{"type": "image_url", "image_url": {"url": data_url("image/png", &png(4, 3, 1))}}]}]);
    let (status, text) = post(&base, "/v1/chat/completions", json!({"messages": img})).await;
    assert_eq!(status, 400, "{text}");
    assert!(text.contains("--mmproj"), "{text}");
}

// ---- image input

/// row i of a stand-in image is all i + tag
fn fake_rows(nx: usize, ny: usize, tag: f32) -> Vec<f32> {
    (0..nx * ny).flat_map(|i| std::iter::repeat_n(i as f32 + tag, N_EMBD)).collect()
}

/// The encoder's stand-in: the grid is the image's size in pixels, tagged width / 100; an image 7 pixels wide is an
/// encoder that stopped. Records the bytes it was given.
struct FakeEncoder {
    seen: Arc<Mutex<Vec<Vec<u8>>>>,
}

impl Encoder for FakeEncoder {
    fn encode(&mut self, _key: &str, data: &[u8]) -> Result<Rows, VisionError> {
        self.seen.lock().unwrap().push(data.to_vec());
        let im = image::load_from_memory(data).map_err(|e| VisionError::Image(e.to_string()))?;
        let (nx, ny) = (im.width() as usize, im.height() as usize);
        if nx == 7 {
            return Err(VisionError::Encoder("the vision encoder stopped (exit status: 3)".into()));
        }
        Ok(Rows { nx, ny, rows: fake_rows(nx, ny, nx as f32 / 100.0) })
    }
}

type Seen = Arc<Mutex<Vec<Vec<u8>>>>;

fn vision_qwen() -> (Arc<Qwen>, Seen) {
    let seen: Seen = Arc::new(Mutex::new(vec![]));
    let q = load_qwen().with_vision(Vision::new(Box::new(FakeEncoder { seen: seen.clone() }), 1024)).unwrap();
    (Arc::new(q), seen)
}

type Calls = Arc<Mutex<Vec<(Vec<u32>, Vec<QwenImage>)>>>;

/// Answers "Seen." and records each call's prompt and images.
struct Recorder {
    tok: Arc<tokenizers::Tokenizer>,
    calls: Calls,
}

impl Engine for Recorder {
    fn generate(&mut self, prompt: &[u32], p: &GenParams, emit: &mut dyn Emit) -> Result<Finish> {
        self.calls.lock().unwrap().push((prompt.to_vec(), p.qwen_images.to_vec()));
        let ids = self.tok.encode("Seen.<|im_end|>", false).unwrap().get_ids().to_vec();
        Ok(if ids.iter().all(|&t| emit.token(t, None)) { Finish::Stop } else { Finish::Cancelled })
    }
}

async fn start_vision() -> (String, Calls, Seen) {
    let (q, seen) = vision_qwen();
    let calls: Calls = Arc::new(Mutex::new(vec![]));
    let c2 = calls.clone();
    let base = start_on(q, move |tok| Box::new(Recorder { tok, calls: c2 })).await;
    (base, calls, seen)
}

fn encoded(im: image::DynamicImage, format: image::ImageFormat) -> Vec<u8> {
    let mut c = std::io::Cursor::new(vec![]);
    im.write_to(&mut c, format).unwrap();
    c.into_inner()
}

fn png(w: u32, h: u32, shade: u8) -> Vec<u8> {
    encoded(image::RgbImage::from_pixel(w, h, image::Rgb([shade, 40, 90])).into(), image::ImageFormat::Png)
}

fn data_url(mime: &str, bytes: &[u8]) -> String {
    use base64::Engine as _;
    format!("data:{mime};base64,{}", base64::engine::general_purpose::STANDARD.encode(bytes))
}

fn image_url(bytes: &[u8]) -> Value {
    json!({"type": "image_url", "image_url": {"url": data_url("image/png", bytes)}})
}

fn tid(t: &str) -> u32 {
    QWEN.tok.token_id(t).unwrap()
}

/// the image sits on its run of pads between `<|vision_start|>` and `<|vision_end|>`, with the stand-in's rows
fn check_image(prompt: &[u32], im: &QwenImage, nx: usize, ny: usize, bytes: &[u8]) {
    assert_eq!((im.nx, im.ny), (nx, ny));
    assert!(prompt[im.start..im.start + nx * ny].iter().all(|&t| t == IMAGE_PAD));
    assert_eq!(prompt[im.start - 1], tid("<|vision_start|>"));
    assert_eq!(prompt[im.start + nx * ny], tid("<|vision_end|>"));
    assert_eq!(*im.rows, fake_rows(nx, ny, nx as f32 / 100.0));
    let h = sha2::Sha256::digest(bytes);
    assert_eq!(im.key, u64::from_le_bytes(h[..8].try_into().unwrap()));
}

fn pads(prompt: &[u32]) -> usize {
    prompt.iter().filter(|&&t| t == IMAGE_PAD).count()
}

#[tokio::test]
async fn image_url_reaches_engine() {
    let (base, calls, seen) = start_vision().await;
    let img = png(4, 3, 10);
    let messages = json!([{"role": "system", "content": "You are helpful."},
        {"role": "user", "content": [{"type": "text", "text": "What is this?"}, image_url(&img)]}]);
    let r = chat(&base, json!({"messages": messages, "reasoning_effort": "none"})).await;
    assert_eq!(r["choices"][0]["message"]["content"], "Seen.", "{r}");
    let (prompt, images) = calls.lock().unwrap()[0].clone();
    assert_eq!(images.len(), 1);
    check_image(&prompt, &images[0], 4, 3, &img);
    assert_eq!(pads(&prompt), 12);
    assert!(QWEN.tok.hf.decode(&prompt[..images[0].start], false).unwrap().ends_with("What is this?<|vision_start|>"));
    assert_eq!(r["usage"]["prompt_tokens"], prompt.len(), "the prompt counts every image cell");
    luma::qwen::image::plan(&prompt, &images, N_EMBD).unwrap();
    // a PNG reaches the encoder as it was sent
    assert_eq!(seen.lock().unwrap()[0], img);
    // the same picture again (the next turn of the conversation) is not encoded again
    chat(&base, json!({"messages": messages, "reasoning_effort": "none"})).await;
    assert_eq!(seen.lock().unwrap().len(), 1);
    let (_, again) = calls.lock().unwrap()[1].clone();
    assert_eq!((again[0].key, again[0].start), (images[0].key, images[0].start));
}

#[tokio::test]
async fn images_in_order() {
    let (base, calls, _) = start_vision().await;
    let (a, b, c) = (png(4, 3, 1), png(2, 5, 2), png(3, 1, 3));
    use base64::Engine as _;
    let anthropic = json!({"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                                      "data": base64::engine::general_purpose::STANDARD.encode(&b)}});
    let messages = json!([
        {"role": "user", "content": [image_url(&a), {"type": "text", "text": "and"}]},
        {"role": "assistant", "content": "A picture."},
        {"role": "user", "content": [anthropic, {"type": "input_image", "image_url": data_url("image/png", &c)}, {"type": "text", "text": "these?"}]}]);
    chat(&base, json!({"messages": messages, "reasoning_effort": "none"})).await;
    let (prompt, images) = calls.lock().unwrap()[0].clone();
    assert_eq!(images.len(), 3);
    check_image(&prompt, &images[0], 4, 3, &a);
    check_image(&prompt, &images[1], 2, 5, &b);
    check_image(&prompt, &images[2], 3, 1, &c);
    assert!(images[0].start < images[1].start && images[1].start < images[2].start);
    assert_eq!(pads(&prompt), 12 + 10 + 3);
    luma::qwen::image::plan(&prompt, &images, N_EMBD).unwrap();
}

#[tokio::test]
async fn literal_image_pad_stays_text() {
    let (base, calls, _) = start_vision().await;
    let quote = "The template writes <|vision_start|><|image_pad|><|vision_end|> per image.";
    let img = png(4, 3, 7);
    let messages = json!([{"role": "user", "content": [{"type": "text", "text": quote}, image_url(&img)]}]);
    chat(&base, json!({"messages": messages, "reasoning_effort": "none"})).await;
    let (prompt, images) = calls.lock().unwrap()[0].clone();
    assert_eq!(images.len(), 1);
    assert_eq!(pads(&prompt), 12, "only the image's cells are pads");
    check_image(&prompt, &images[0], 4, 3, &img);
    assert!(QWEN.tok.hf.decode(&prompt, false).unwrap().contains(quote));
    // without an image the quote is text too, and the engine gets no images
    chat(&base, json!({"messages": [{"role": "user", "content": quote}], "reasoning_effort": "none"})).await;
    let (prompt, images) = calls.lock().unwrap()[1].clone();
    assert!(images.is_empty());
    assert_eq!(pads(&prompt), 0);
}

#[tokio::test]
async fn webp_is_normalized() {
    let (base, calls, seen) = start_vision().await;
    let mut im = image::RgbaImage::from_pixel(5, 2, image::Rgba([200, 30, 60, 255]));
    im.put_pixel(0, 0, image::Rgba([0, 0, 0, 0]));
    let webp = encoded(im.into(), image::ImageFormat::WebP);
    let messages = json!([{"role": "user", "content": [{"type": "image_url", "image_url": {"url": data_url("image/webp", &webp)}}]}]);
    chat(&base, json!({"messages": messages, "reasoning_effort": "none"})).await;
    let got = seen.lock().unwrap()[0].clone();
    assert!(got.starts_with(b"\x89PNG\r\n\x1a\n"), "a WebP reaches the encoder as PNG");
    let png = image::load_from_memory_with_format(&got, image::ImageFormat::Png).unwrap().to_rgb8();
    assert_eq!(png.dimensions(), (5, 2));
    assert_eq!(png.get_pixel(0, 0).0, [255, 255, 255], "transparent is white");
    assert_eq!(png.get_pixel(1, 0).0, [200, 30, 60]);
    let (prompt, images) = calls.lock().unwrap()[0].clone();
    check_image(&prompt, &images[0], 5, 2, &got);
}

#[tokio::test]
async fn bad_images_are_400() {
    let (base, calls, _) = start_vision().await;
    let one = |part: Value| json!({"messages": [{"role": "user", "content": [{"type": "text", "text": "x"}, part]}]});
    for (part, says) in [
        (json!({"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}), "could not be read"),
        (json!({"type": "image_url", "image_url": {"url": "data:image/png;base64,***"}}), "data: URL"),
        (json!({"type": "image_url", "image_url": {"url": "https://example.com/cat.png"}}), "inline"),
        (json!({"type": "image_url", "image_url": {"url": "/home/someone/cat.png"}}), "files"),
        (json!({"type": "image_url", "image_url": {}}), "no image"),
    ] {
        let (status, text) = post(&base, "/v1/chat/completions", one(part.clone())).await;
        assert_eq!(status, 400, "{part}: {text}");
        assert!(text.contains(says), "{part}: {text}");
    }
    // a system message cannot hold an image (the template refuses it)
    let sys = json!({"messages": [{"role": "system", "content": [image_url(&png(2, 2, 0))]}, {"role": "user", "content": "hi"}]});
    let (status, text) = post(&base, "/v1/chat/completions", sys).await;
    assert_eq!(status, 400, "{text}");
    assert!(text.contains("system"), "{text}");
    // an encoder that stopped is the server's failure, not the request's
    let (status, text) = post(&base, "/v1/chat/completions", one(image_url(&png(7, 1, 0)))).await;
    assert_eq!(status, 503, "{text}");
    assert!(calls.lock().unwrap().is_empty(), "nothing reached the engine");
    // and the next request goes on
    let (status, text) = post(&base, "/v1/chat/completions", one(image_url(&png(2, 2, 0)))).await;
    assert_eq!(status, 200, "{text}");
}

#[tokio::test]
async fn discovery_reports_images() {
    let (base, _, _) = start_vision().await;
    let get = |p: &str| {
        let url = format!("{base}{p}");
        async move { reqwest::get(url).await.unwrap().json::<Value>().await.unwrap() }
    };
    assert_eq!(get("/v1/models").await["data"][0]["architecture"]["input_modalities"], json!(["text", "image"]));
    assert_eq!(get("/props").await["modalities"]["vision"], true);
}

/// The thinking budget's second pass re-sends the prompt: its images go with it.
#[tokio::test]
async fn thinking_second_pass_keeps_images() {
    let (q, _) = vision_qwen();
    let prompts = Arc::new(Mutex::new(vec![]));
    let p2 = prompts.clone();
    let base = start_on(q, move |tok| Box::new(Thinker { tok, prompts: p2 })).await;
    let img = png(4, 3, 5);
    let messages = json!([{"role": "user", "content": [image_url(&img), {"type": "text", "text": "Think."}]}]);
    let r = chat(&base, json!({"messages": messages, "max_tokens": 1100})).await;
    assert_eq!(r["choices"][0]["message"]["content"], "Answer.");
    let p = prompts.lock().unwrap().clone();
    assert_eq!(p.len(), 2);
    assert_eq!(p[0].2.len(), 1);
    assert_eq!(p[1].2.len(), 1);
    assert_eq!((p[1].2[0].start, p[1].2[0].key), (p[0].2[0].start, p[0].2[0].key));
}

/// The encoder process's line protocol against a stand-in script (tests/data/fake_strata_vision.py): READY after a
/// stray line, OK with an SVE1 file, ERR, a crash (503) and the restart after it, QUIT and the run directory removed.
#[test]
fn encoder_process_protocol() {
    let args = ProcessArgs {
        exe: format!("{DATA}/fake_strata_vision.py").into(),
        mmproj: "mmproj.gguf".into(),
        model: "model.gguf".into(),
        gpu: false,
        max_tokens: 0,
        cuda_devices: None,
        n_embd: N_EMBD,
    };
    let p = Process::start(args).unwrap();
    let dir = p.dir().to_path_buf();
    assert!(dir.is_dir());
    let v = Vision::new(Box::new(p), 0);
    let e = v.encode(&data_url("image/png", &png(3, 2, 0))).unwrap();
    assert_eq!((e.nx, e.ny), (3, 2));
    assert_eq!(*e.rows, fake_rows(3, 2, 0.03));
    match v.encode(&data_url("image/png", &png(9, 1, 0))) {
        Err(VisionError::Image(m)) => assert!(m.contains("cannot read the image"), "{m}"),
        other => panic!("{other:?}"),
    }
    match v.encode(&data_url("image/png", &png(7, 1, 0))) {
        Err(VisionError::Encoder(m)) => assert!(m.contains("stopped"), "{m}"),
        other => panic!("{other:?}"),
    }
    let e = v.encode(&data_url("image/png", &png(4, 1, 0))).unwrap();
    assert_eq!((e.nx, e.ny), (4, 1), "started again");
    assert!(std::fs::read_dir(&dir).unwrap().next().is_none(), "no image or output file is left behind");
    v.shutdown();
    assert!(!dir.exists());
}

#[test]
fn sve_files_are_checked() {
    let file = |h: [i32; 5], rows: usize| -> Vec<u8> {
        let mut b: Vec<u8> = h.iter().flat_map(|v| v.to_le_bytes()).collect();
        b.extend((0..rows * N_EMBD).flat_map(|i| (i as f32).to_le_bytes()));
        b
    };
    let r = vision::read_sve(&file([0x3145_5653, 2, 2, 1, 2560], 2), N_EMBD).unwrap();
    assert_eq!((r.nx, r.ny, r.rows.len(), r.rows[N_EMBD + 1]), (2, 1, 2 * N_EMBD, (N_EMBD + 1) as f32));
    assert!(vision::read_sve(&file([0x3145_5654, 2, 2, 1, 2560], 2), N_EMBD).is_err(), "magic");
    assert!(vision::read_sve(&file([0x3145_5653, 3, 2, 1, 2560], 3), N_EMBD).is_err(), "n != nx * ny");
    assert!(vision::read_sve(&file([0x3145_5653, 2, 2, 1, 2048], 2), N_EMBD).is_err(), "width");
    assert!(vision::read_sve(&file([0x3145_5653, 2, 2, 1, 2560], 1), N_EMBD).is_err(), "size");
}

// ---- Anthropic /v1/messages, cached_tokens fixes, return_progress, thinking, json_object

fn sse_named(text: &str) -> Vec<(String, Value)> {
    text.split("\n\n")
        .filter(|f| !f.trim().is_empty() && !f.starts_with(':'))
        .filter_map(|f| {
            let ev = f.lines().find_map(|l| l.strip_prefix("event: ")).unwrap_or("").to_string();
            let d = f.lines().find_map(|l| l.strip_prefix("data: "))?;
            Some((ev, serde_json::from_str(d).unwrap()))
        })
        .collect()
}

struct CachedProgressEngine {
    tok: Arc<tokenizers::Tokenizer>,
    reply: String,
    cached_override: Option<usize>,
    emit_progress: bool,
}

impl Engine for CachedProgressEngine {
    fn generate(&mut self, prompt: &[u32], p: &GenParams, out: &mut dyn Emit) -> Result<Finish> {
        let cached = self.cached_override.unwrap_or_else(|| prompt.len().saturating_sub(2));
        out.admitted(cached);
        if self.emit_progress && p.progress {
            out.prefill_chunk(cached + 1);
            out.prefill_chunk(prompt.len());
        }
        for &id in self.tok.encode(self.reply.as_str(), false).unwrap().get_ids() {
            if !out.token(id, None) {
                return Ok(Finish::Cancelled);
            }
        }
        Ok(Finish::Stop)
    }
}

#[tokio::test]
async fn anthropic_messages_non_stream_and_count_tokens() {
    let base = start().await;

    // 1. Plain text + thinking
    let (status, text) = post(&base, "/v1/messages", json!({
        "model": MODEL,
        "max_tokens": 64,
        "system": [{"type": "text", "text": "You are helpful."}],
        "messages": [{"role": "user", "content": "Hello"}]
    })).await;
    assert_eq!(status, 200, "{text}");
    let r: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(r["type"], "message");
    assert_eq!(r["role"], "assistant");
    assert_eq!(r["stop_reason"], "end_turn");
    assert_eq!(r["content"][0]["type"], "thinking");
    assert_eq!(r["content"][0]["thinking"], format!("{MOCK_REASONING}\n"));
    assert_eq!(r["content"][1]["type"], "text");
    assert_eq!(r["content"][1]["text"], MOCK_REPLY);
    assert!(r["usage"]["output_tokens"].as_u64().unwrap() > 0);

    // 2. Thinking disabled
    let (status, text) = post(&base, "/v1/messages", json!({
        "model": MODEL,
        "max_tokens": 64,
        "thinking": {"type": "disabled"},
        "messages": [{"role": "user", "content": "Hello"}]
    })).await;
    assert_eq!(status, 200, "{text}");
    let r: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(r["content"].as_array().unwrap().len(), 1);
    assert_eq!(r["content"][0]["type"], "text");

    // 3. Tool use
    let (status, text) = post(&base, "/v1/messages", json!({
        "model": MODEL,
        "max_tokens": 64,
        "tools": [{
            "name": "get_weather",
            "description": "Weather for a city",
            "input_schema": {
                "type": "object",
                "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
                "required": ["city"]
            }
        }],
        "messages": [{"role": "user", "content": "Weather in Lisbon?"}]
    })).await;
    assert_eq!(status, 200, "{text}");
    let r: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(r["stop_reason"], "tool_use", "{r}");
    let tu = r["content"].as_array().unwrap().iter().find(|b| b["type"] == "tool_use").expect("tool_use block");
    assert_eq!(tu["name"], "get_weather");
    assert_eq!(tu["input"], json!({"city": "mock"}));

    // 4. count_tokens
    let (status, text) = post(&base, "/v1/messages/count_tokens", json!({
        "model": MODEL,
        "system": "Be brief.",
        "messages": [{"role": "user", "content": "Count me"}]
    })).await;
    assert_eq!(status, 200, "{text}");
    let c: Value = serde_json::from_str(&text).unwrap();
    assert!(c["input_tokens"].as_u64().unwrap() > 5, "{c}");

    // 5. Validation error envelope
    let (status, text) = post(&base, "/v1/messages", json!({
        "model": MODEL,
        "messages": [{"role": "user", "content": "Missing max_tokens"}]
    })).await;
    assert_eq!(status, 400, "{text}");
    let e: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(e["type"], "error");
    assert_eq!(e["error"]["type"], "invalid_request_error");
}

#[tokio::test]
async fn anthropic_messages_streaming_sse_and_stop_sequences() {
    let base = start_with(|tok| {
        Box::new(CachedProgressEngine {
            tok,
            reply: "Let me check.\n</think>\n<tool_call>\n<function=get_weather>\n<parameter=city>\nLisbon\n</parameter>\n</function>\n</tool_call><|im_end|>".into(),
            cached_override: Some(12),
            emit_progress: false,
        })
    })
    .await;

    let resp = reqwest::Client::new()
        .post(format!("{base}/v1/messages"))
        .json(&json!({
            "model": MODEL,
            "max_tokens": 64,
            "stream": true,
            "tools": [{
                "name": "get_weather",
                "description": "Weather",
                "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}}
            }],
            "messages": [{"role": "user", "content": "Weather in Lisbon?"}]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    assert_eq!(resp.headers().get("x-accel-buffering").and_then(|v| v.to_str().ok()), Some("no"));
    let body = resp.text().await.unwrap();
    let frames = sse_named(&body);
    let names: Vec<&str> = frames.iter().map(|(e, _)| e.as_str()).collect();
    assert_eq!(names.first(), Some(&"message_start"));
    assert_eq!(names.last(), Some(&"message_stop"));
    let start_ev = &frames[0].1;
    assert_eq!(start_ev["message"]["usage"]["cache_read_input_tokens"], 12);
    assert!(frames.iter().any(|(e, d)| e == "content_block_delta" && d["delta"]["type"] == "thinking_delta"));
    assert!(frames.iter().any(|(e, d)| e == "content_block_delta" && d["delta"]["type"] == "signature_delta"));
    assert!(frames.iter().any(|(e, d)| e == "content_block_start" && d["content_block"]["type"] == "tool_use" && d["content_block"]["name"] == "get_weather"));
    assert!(frames.iter().any(|(e, d)| e == "content_block_delta" && d["delta"]["type"] == "input_json_delta"));
    let delta = frames.iter().find(|(e, _)| e == "message_delta").expect("message_delta");
    assert_eq!(delta.1["delta"]["stop_reason"], "tool_use");
    assert_eq!(delta.1["usage"]["cache_read_input_tokens"], 12);

    // Stop sequence handling
    let base2 = start_with(|tok| {
        Box::new(CachedProgressEngine {
            tok,
            reply: "</think>\nHello STOP_HERE trailing<|im_end|>".into(),
            cached_override: Some(5),
            emit_progress: false,
        })
    })
    .await;
    let (status, text) = post(&base2, "/v1/messages", json!({
        "model": MODEL,
        "max_tokens": 64,
        "stop_sequences": ["STOP_HERE"],
        "messages": [{"role": "user", "content": "Say hello"}]
    })).await;
    assert_eq!(status, 200, "{text}");
    let r: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(r["stop_reason"], "stop_sequence");
    assert_eq!(r["stop_sequence"], "STOP_HERE");
    assert_eq!(r["content"][0]["text"], "Hello ");
    assert_eq!(r["usage"]["cache_read_input_tokens"], 5);
}

#[tokio::test]
async fn cached_tokens_on_stop_and_wrapup_and_progress_and_json_object() {
    // 1. Stop-string early break preserves Event::Admitted cached_tokens & emits hit/miss fields
    let base = start_with(|tok| {
        Box::new(CachedProgressEngine {
            tok,
            reply: "</think>\nAlpha STOP Beta<|im_end|>".into(),
            cached_override: Some(9),
            emit_progress: true,
        })
    })
    .await;
    let r = chat(&base, json!({
        "model": MODEL,
        "messages": user("Test stop"),
        "stop": ["STOP"]
    })).await;
    let pt = r["usage"]["prompt_tokens"].as_u64().unwrap();
    assert_eq!(r["usage"]["prompt_tokens_details"]["cached_tokens"], 9);
    assert_eq!(r["usage"]["prompt_cache_hit_tokens"], 9);
    assert_eq!(r["usage"]["prompt_cache_miss_tokens"], pt - 9);
    assert_eq!(r["timings"]["cache_n"], 9);

    // 2. return_progress: true emits prompt_progress SSE chunks
    let (status, body) = post(&base, "/v1/chat/completions", json!({
        "model": MODEL,
        "stream": true,
        "return_progress": true,
        "messages": user("Progress please")
    })).await;
    assert_eq!(status, 200, "{body}");
    let chunks = sse(&body);
    assert!(chunks.iter().any(|c| c.get("prompt_progress").is_some()), "missing prompt_progress chunk: {body}");

    // 3. Multi-pass thinking wrap-up clamps cached_tokens <= prompt_tokens
    let prompts = Arc::new(Mutex::new(vec![]));
    let p2 = prompts.clone();
    let base_think = start_with(move |tok| Box::new(Thinker { tok, prompts: p2 })).await;
    let r = chat(&base_think, json!({
        "model": MODEL,
        "messages": user("Think with budget."),
        "max_tokens": 1100,
        "thinking": {"type": "enabled", "budget_tokens": 256}
    })).await;
    let pt = r["usage"]["prompt_tokens"].as_u64().unwrap();
    let ct = r["usage"]["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap();
    assert!(ct <= pt, "cached_tokens {ct} exceeded prompt_tokens {pt}");

    // 4. response_format: json_object validates "json" mention; json_schema still 400
    let (status, _) = post(&base, "/v1/chat/completions", json!({
        "model": MODEL,
        "messages": user("Respond with plain words"),
        "response_format": {"type": "json_object"}
    })).await;
    assert_eq!(status, 400);
    let (status, text) = post(&base, "/v1/chat/completions", json!({
        "model": MODEL,
        "messages": user("Return a JSON object"),
        "response_format": {"type": "json_object"}
    })).await;
    assert_eq!(status, 200, "{text}");
    let (status, _) = post(&base, "/v1/chat/completions", json!({
        "model": MODEL,
        "messages": user("Return JSON"),
        "response_format": {"type": "json_schema", "json_schema": {"name": "x"}}
    })).await;
    assert_eq!(status, 400);
}

#[tokio::test]
async fn empty_messages_return_400() {
    let base = start().await;
    for (path, body) in [
        ("/v1/chat/completions", json!({})),
        ("/v1/chat/completions", json!({"messages": []})),
        ("/v1/chat/completions", json!({"messages": null})),
        ("/apply-template", json!({})),
        ("/apply-template", json!({"messages": []})),
        ("/v1/messages", json!({})),
        ("/v1/messages", json!({"max_tokens": 16})),
        ("/v1/messages", json!({"max_tokens": 16, "messages": []})),
        ("/v1/messages/count_tokens", json!({})),
        ("/v1/messages/count_tokens", json!({"messages": []})),
    ] {
        let (status, text) = post(&base, path, body.clone()).await;
        assert_eq!(status, 400, "{path} {body}: {text}");
        if !(path == "/v1/messages" && body == json!({})) {
            assert!(text.contains("messages must be a non-empty list of objects"), "{path} {body}: {text}");
        }
    }
}

struct ParamRecorder {
    tok: Arc<tokenizers::Tokenizer>,
    seen: Arc<Mutex<Vec<GenParams>>>,
}

impl Engine for ParamRecorder {
    fn generate(&mut self, _prompt: &[u32], p: &GenParams, emit: &mut dyn Emit) -> Result<Finish> {
        self.seen.lock().unwrap().push(p.clone());
        let ids = self.tok.encode("OK.<|im_end|>", false).unwrap().get_ids().to_vec();
        Ok(if ids.iter().all(|&t| emit.token(t, None)) { Finish::Stop } else { Finish::Cancelled })
    }
}

#[tokio::test]
async fn frequency_penalty_validation_and_qwen_unsupported_message() {
    let seen: Arc<Mutex<Vec<GenParams>>> = Arc::new(Mutex::new(vec![]));
    let s2 = seen.clone();
    let base = start_with(move |tok| Box::new(ParamRecorder { tok, seen: s2 })).await;

    // Out-of-range frequency_penalty values rejected with 400 matching DeepSeek's exact error message
    for bad_val in [json!(-2.1), json!(2.1)] {
        let (status, text) = post(
            &base,
            "/v1/chat/completions",
            json!({"messages": user("Hi"), "frequency_penalty": bad_val}),
        )
        .await;
        assert_eq!(status, 400, "{bad_val}: {text}");
        assert!(text.contains("frequency_penalty must be in [-2, 2]"), "{bad_val}: {text}");
    }

    // Valid frequency_penalty accepted and forwarded into GenParams
    let (status, text) = post(
        &base,
        "/v1/chat/completions",
        json!({"messages": user("Hi"), "reasoning_effort": "none", "frequency_penalty": 0.5}),
    )
    .await;
    assert_eq!(status, 200, "{text}");
    let recorded = seen.lock().unwrap().clone();
    assert_eq!(recorded.len(), 1);
    assert!((recorded[0].frequency_penalty - 0.5).abs() < 1e-6, "got {}", recorded[0].frequency_penalty);

    // /v1/responses returns 400 and accurately lists both /v1/chat/completions and /v1/messages
    let (status, text) = post(&base, "/v1/responses", json!({"model": MODEL, "input": "hi"})).await;
    assert_eq!(status, 400, "{text}");
    assert!(text.contains("/v1/chat/completions"), "{text}");
    assert!(text.contains("/v1/messages"), "{text}");
    assert!(!text.contains("/v1/chat/completions only"), "{text}");
}
