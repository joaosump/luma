//! HTTP API end to end against the mock engine: OpenAI chat, Anthropic messages, Responses, tool calls, limits.

use std::io::Read;
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use deepseek_recipe::anthropic::MessagesRequest;
use deepseek_recipe::openai::ChatCompletionRequest;
use deepseek_recipe::request::{ConversionOptions, ProtocolRequest};
use deepseek_recipe_encoding::PromptEncoding;
use deepseek_recipe_encoding::v4::dsv41::DeepseekV41Encoding;
use luma::server::mock::{MOCK_REASONING, MOCK_REPLY, MockEngine, MockMode};
use luma::server::{AppState, Engine, EngineHandle, ServerConfig};
use serde_json::{Value, json};
use tokenizers::Tokenizer;

/// The bundled V4.1 tokenizer (MIT, DeepSeek; see tests/data/LICENSE-tokenizer).
fn tokenizer() -> Arc<Tokenizer> {
    static TOK: OnceLock<Arc<Tokenizer>> = OnceLock::new();
    TOK.get_or_init(|| {
        let gz = std::fs::read(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/tokenizer-v41.json.gz")).unwrap();
        let mut json = Vec::new();
        flate2::read::GzDecoder::new(&gz[..]).read_to_end(&mut json).unwrap();
        Arc::new(Tokenizer::from_bytes(json).unwrap())
    })
    .clone()
}

async fn start(mode: MockMode, delay_ms: u64) -> String {
    let tok = tokenizer();
    let t2 = tok.clone();
    let engine = EngineHandle::spawn(move |_| {
        let mut m = MockEngine::new(t2, mode);
        m.delay = Duration::from_millis(delay_ms);
        Ok(Box::new(m) as Box<dyn Engine>)
    })
    .unwrap();
    let st = AppState::new(engine, tok, ServerConfig::default()).unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(luma::server::serve(listener, st));
    base
}

async fn post(base: &str, path: &str, body: Value) -> (u16, String) {
    let r = reqwest::Client::new().post(format!("{base}{path}")).json(&body).send().await.unwrap();
    (r.status().as_u16(), r.text().await.unwrap())
}

async fn post_json(base: &str, path: &str, body: Value) -> Value {
    let (status, text) = post(base, path, body).await;
    assert_eq!(status, 200, "{text}");
    serde_json::from_str(&text).unwrap()
}

/// SSE body -> (event name, data JSON) pairs; `[DONE]` becomes a null data.
fn sse(text: &str) -> Vec<(String, Value)> {
    text.split("\n\n")
        .filter(|f| !f.trim().is_empty() && !f.starts_with(':'))
        .map(|f| {
            let mut ev = String::new();
            let mut data = Value::Null;
            for line in f.lines() {
                if let Some(e) = line.strip_prefix("event: ") {
                    ev = e.into();
                } else if let Some(d) = line.strip_prefix("data: ") {
                    data = if d == "[DONE]" { Value::Null } else { serde_json::from_str(d).unwrap() };
                }
            }
            (ev, data)
        })
        .collect()
}

fn weather_tool_openai() -> Value {
    json!([{"type": "function", "function": {"name": "get_weather", "description": "Weather for a city",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}])
}

fn weather_tool_anthropic() -> Value {
    json!([{"name": "get_weather", "description": "Weather for a city",
        "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}])
}

fn chat_prompt_tokens(body: &Value) -> usize {
    let conv = serde_json::from_value::<ChatCompletionRequest>(body.clone()).unwrap().convert(ConversionOptions::default()).unwrap();
    DeepseekV41Encoding::new().with_tokenizer(tokenizer()).encode(&conv.conversation).unwrap().len()
}

#[tokio::test(flavor = "multi_thread")]
async fn openai_chat_nonstream() {
    let base = start(MockMode::Scripted, 0).await;
    let body = json!({"model": "deepseek-v4.1-flash", "messages": [{"role": "user", "content": "Hello"}]});
    let r = post_json(&base, "/v1/chat/completions", body.clone()).await;
    let m = &r["choices"][0]["message"];
    assert_eq!(m["content"], MOCK_REPLY);
    assert_eq!(m["reasoning_content"], MOCK_REASONING);
    assert_eq!(r["choices"][0]["finish_reason"], "stop");
    assert_eq!(r["usage"]["prompt_tokens"], chat_prompt_tokens(&body));
    assert!(r["usage"]["completion_tokens"].as_u64().unwrap() > 5);
    // thinking disabled: no reasoning, the prompt ends in </think>
    let r = post_json(&base, "/v1/chat/completions", json!({"model": "m", "thinking": {"type": "disabled"},
        "messages": [{"role": "user", "content": "Hello"}]})).await;
    assert_eq!(r["choices"][0]["message"]["content"], MOCK_REPLY);
    assert!(r["choices"][0]["message"]["reasoning_content"].is_null());
}

#[tokio::test(flavor = "multi_thread")]
async fn openai_chat_stream() {
    let base = start(MockMode::Scripted, 0).await;
    let (status, text) = post(&base, "/v1/chat/completions", json!({"model": "m", "stream": true,
        "stream_options": {"include_usage": true}, "messages": [{"role": "user", "content": "Hello"}]})).await;
    assert_eq!(status, 200);
    let ev = sse(&text);
    assert!(ev.last().unwrap().1.is_null(), "ends with [DONE]");
    let (mut content, mut reasoning, mut finish, mut usage) = (String::new(), String::new(), None, None);
    for (_, d) in &ev {
        if let Some(c) = d["choices"].get(0) {
            content += c["delta"]["content"].as_str().unwrap_or("");
            reasoning += c["delta"]["reasoning_content"].as_str().unwrap_or("");
            if let Some(f) = c["finish_reason"].as_str() {
                finish = Some(f.to_string());
            }
        }
        if d["usage"].is_object() {
            usage = Some(d["usage"].clone());
        }
    }
    assert_eq!(content, MOCK_REPLY);
    assert_eq!(reasoning, MOCK_REASONING);
    assert_eq!(finish.as_deref(), Some("stop"));
    assert!(usage.unwrap()["completion_tokens"].as_u64().unwrap() > 5);
}

#[tokio::test(flavor = "multi_thread")]
async fn anthropic_messages_nonstream() {
    let base = start(MockMode::Scripted, 0).await;
    let r = post_json(&base, "/v1/messages", json!({"model": "m", "max_tokens": 256,
        "messages": [{"role": "user", "content": "Hello"}]})).await;
    assert_eq!(r["type"], "message");
    assert_eq!(r["content"][0]["type"], "thinking");
    assert_eq!(r["content"][0]["thinking"], MOCK_REASONING);
    assert_eq!(r["content"][1]["type"], "text");
    assert_eq!(r["content"][1]["text"], MOCK_REPLY);
    assert_eq!(r["stop_reason"], "end_turn");
    assert!(r["usage"]["input_tokens"].as_u64().unwrap() > 5);
    // errors use Anthropic's envelope
    let (status, text) = post(&base, "/v1/messages", json!({"model": "m"})).await;
    assert_eq!(status, 400);
    let e: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(e["type"], "error");
    assert_eq!(e["error"]["type"], "invalid_request_error");
}

#[tokio::test(flavor = "multi_thread")]
async fn anthropic_messages_stream() {
    let base = start(MockMode::Scripted, 0).await;
    let (status, text) = post(&base, "/v1/messages", json!({"model": "m", "max_tokens": 256, "stream": true,
        "thinking": {"type": "disabled"}, "messages": [{"role": "user", "content": "Hello"}]})).await;
    assert_eq!(status, 200);
    let ev = sse(&text);
    let names: Vec<&str> = ev.iter().map(|(e, _)| e.as_str()).collect();
    assert_eq!(names.first(), Some(&"message_start"));
    assert_eq!(names.last(), Some(&"message_stop"));
    assert!(names.contains(&"content_block_start") && names.contains(&"message_delta"));
    let text: String = ev
        .iter()
        .filter(|(e, d)| e == "content_block_delta" && d["delta"]["type"] == "text_delta")
        .map(|(_, d)| d["delta"]["text"].as_str().unwrap().to_string())
        .collect();
    assert_eq!(text, MOCK_REPLY);
    let delta = ev.iter().find(|(e, _)| e == "message_delta").unwrap();
    assert_eq!(delta.1["delta"]["stop_reason"], "end_turn");
}

#[tokio::test(flavor = "multi_thread")]
async fn openai_tool_call_round_trip() {
    let base = start(MockMode::Scripted, 0).await;
    let user = json!({"role": "user", "content": "Weather in Paris?"});
    let r = post_json(&base, "/v1/chat/completions", json!({"model": "m", "tools": weather_tool_openai(), "messages": [user]})).await;
    let c = &r["choices"][0];
    assert_eq!(c["finish_reason"], "tool_calls");
    let call = &c["message"]["tool_calls"][0];
    assert_eq!(call["type"], "function");
    assert_eq!(call["function"]["name"], "get_weather");
    let args: Value = serde_json::from_str(call["function"]["arguments"].as_str().unwrap()).unwrap();
    assert_eq!(args, json!({"city": "mock"}));
    // send the result back with the previous turn (thinking included) as history
    let mut assistant = c["message"].clone();
    assistant.as_object_mut().unwrap().retain(|k, _| ["role", "content", "reasoning_content", "tool_calls"].contains(&k.as_str()));
    let tool = json!({"role": "tool", "tool_call_id": call["id"], "content": "Sunny, 21C"});
    let r = post_json(&base, "/v1/chat/completions", json!({"model": "m", "tools": weather_tool_openai(),
        "messages": [user, assistant, tool]})).await;
    assert_eq!(r["choices"][0]["message"]["content"], "The tool returned: Sunny, 21C");
    assert_eq!(r["choices"][0]["finish_reason"], "stop");

    // streamed tool call: name and argument deltas reassemble
    let (_, text) = post(&base, "/v1/chat/completions", json!({"model": "m", "stream": true, "tools": weather_tool_openai(),
        "messages": [{"role": "user", "content": "Weather?"}]})).await;
    let (mut name, mut args, mut finish) = (String::new(), String::new(), String::new());
    for (_, d) in sse(&text) {
        if let Some(c) = d["choices"].get(0) {
            if let Some(tc) = c["delta"]["tool_calls"].get(0) {
                name += tc["function"]["name"].as_str().unwrap_or("");
                args += tc["function"]["arguments"].as_str().unwrap_or("");
            }
            if let Some(f) = c["finish_reason"].as_str() {
                finish = f.into();
            }
        }
    }
    assert_eq!(name, "get_weather");
    assert_eq!(serde_json::from_str::<Value>(&args).unwrap(), json!({"city": "mock"}));
    assert_eq!(finish, "tool_calls");
}

#[tokio::test(flavor = "multi_thread")]
async fn anthropic_tool_use_round_trip() {
    let base = start(MockMode::Scripted, 0).await;
    let user = json!({"role": "user", "content": "Weather in Paris?"});
    let r = post_json(&base, "/v1/messages", json!({"model": "m", "max_tokens": 512, "tools": weather_tool_anthropic(),
        "messages": [user]})).await;
    assert_eq!(r["stop_reason"], "tool_use");
    let blocks = r["content"].as_array().unwrap();
    let tu = blocks.iter().find(|b| b["type"] == "tool_use").unwrap();
    assert_eq!(tu["name"], "get_weather");
    assert_eq!(tu["input"], json!({"city": "mock"}));
    let result = json!({"role": "user", "content": [{"type": "tool_result", "tool_use_id": tu["id"], "content": "Rain"}]});
    let r = post_json(&base, "/v1/messages", json!({"model": "m", "max_tokens": 512, "tools": weather_tool_anthropic(),
        "messages": [user, {"role": "assistant", "content": r["content"]}, result]})).await;
    let text = r["content"].as_array().unwrap().iter().find(|b| b["type"] == "text").unwrap();
    assert_eq!(text["text"], "The tool returned: Rain");
    assert_eq!(r["stop_reason"], "end_turn");
}

#[tokio::test(flavor = "multi_thread")]
async fn responses_api() {
    let base = start(MockMode::Scripted, 0).await;
    let r = post_json(&base, "/v1/responses", json!({"model": "m", "input": "Hello"})).await;
    assert_eq!(r["status"], "completed");
    let out = r["output"].as_array().unwrap();
    let msg = out.iter().find(|o| o["type"] == "message").unwrap();
    assert_eq!(msg["content"][0]["text"], MOCK_REPLY);
    let (status, text) = post(&base, "/v1/responses", json!({"model": "m", "input": "Hello", "stream": true})).await;
    assert_eq!(status, 200);
    let ev = sse(&text);
    assert!(ev.iter().any(|(e, _)| e == "response.output_text.delta"));
    assert_eq!(ev.last().unwrap().0, "response.completed");
}

#[tokio::test(flavor = "multi_thread")]
async fn long_prompt_token_count() {
    let base = start(MockMode::Scripted, 0).await;
    let long: String = (0..6000).map(|i| format!("word{} ", i % 97)).collect();
    let body = json!({"model": "m", "max_tokens": 64, "messages": [{"role": "system", "content": "Be terse."},
        {"role": "user", "content": long}]});
    let r = post_json(&base, "/v1/chat/completions", body.clone()).await;
    let n = r["usage"]["prompt_tokens"].as_u64().unwrap() as usize;
    assert_eq!(n, chat_prompt_tokens(&body));
    assert!(n > 12_000 && n < 40_000, "{n}");
    // Anthropic count_tokens agrees with what /v1/messages prefills
    let mb = json!({"model": "m", "max_tokens": 64, "system": "Be terse.", "messages": [{"role": "user", "content": long}]});
    let c = post_json(&base, "/v1/messages/count_tokens", mb.clone()).await["input_tokens"].as_u64().unwrap();
    let conv = serde_json::from_value::<MessagesRequest>(mb.clone()).unwrap().convert(ConversionOptions::default()).unwrap();
    assert_eq!(c as usize, DeepseekV41Encoding::new().with_tokenizer(tokenizer()).encode(&conv.conversation).unwrap().len());
    let m = post_json(&base, "/v1/messages", mb).await;
    // the same prompt as the chat request: all but its last token reported as read from the cache
    assert_eq!(m["usage"]["input_tokens"].as_u64().unwrap() + m["usage"]["cache_read_input_tokens"].as_u64().unwrap(), c);
    // over the context window: 400
    let huge: String = (0..40_000).map(|i| format!("w{i} ")).collect();
    let (status, text) = post(&base, "/v1/chat/completions", json!({"model": "m", "messages": [{"role": "user", "content": huge}]})).await;
    assert_eq!(status, 400, "{text}");
    assert!(text.contains("context window"));
}

#[tokio::test(flavor = "multi_thread")]
async fn limits_and_stops() {
    let base = start(MockMode::Scripted, 0).await;
    let off = json!({"type": "disabled"});
    let r = post_json(&base, "/v1/chat/completions", json!({"model": "m", "thinking": off, "max_tokens": 3,
        "messages": [{"role": "user", "content": "Hello"}]})).await;
    assert_eq!(r["choices"][0]["finish_reason"], "length");
    assert_eq!(r["usage"]["completion_tokens"], 3);
    let r = post_json(&base, "/v1/chat/completions", json!({"model": "m", "thinking": off, "stop": [" mock"],
        "messages": [{"role": "user", "content": "Hello"}]})).await;
    assert_eq!(r["choices"][0]["message"]["content"], "Hello from the Luma");
    assert_eq!(r["choices"][0]["finish_reason"], "stop");
    let r = post_json(&base, "/v1/messages", json!({"model": "m", "max_tokens": 100, "thinking": off, "stop_sequences": [" mock"],
        "messages": [{"role": "user", "content": "Hello"}]})).await;
    assert_eq!(r["stop_reason"], "stop_sequence");
    assert_eq!(r["stop_sequence"], " mock");
    // images need the vision weights: rejected up front by a server without them
    let (status, text) = post(&base, "/v1/chat/completions", json!({"model": "m", "messages": [{"role": "user",
        "content": [{"type": "text", "text": "what is this"}, {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}]}]})).await;
    assert_eq!(status, 400);
    assert!(text.contains("vision weights"), "{text}");
}

#[tokio::test(flavor = "multi_thread")]
async fn disconnect_cancels_generation() {
    // echo a ~300-token prompt at 20 ms/token: ~6 s if nobody cancels
    let base = start(MockMode::Echo, 20).await;
    let long: String = (0..250).map(|i| format!("t{i} ")).collect();
    let client = reqwest::Client::new();
    let mut r = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&json!({"model": "m", "stream": true, "messages": [{"role": "user", "content": long}]}))
        .send()
        .await
        .unwrap();
    assert!(r.chunk().await.unwrap().is_some());
    let health = || async { client.get(format!("{base}/health")).send().await.unwrap().json::<Value>().await.unwrap() };
    assert_eq!(health().await["pending"], 1);
    drop(r);
    let t = Instant::now();
    while health().await["pending"] != 0 {
        assert!(t.elapsed() < Duration::from_secs(2), "generation was not cancelled");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    let models: Value = client.get(format!("{base}/v1/models")).send().await.unwrap().json().await.unwrap();
    assert_eq!(models["data"][0]["id"], "deepseek-v4.1-flash");
}

/// the dashboard page at / and /dashboard with its embedded assets and the favicon, nothing else served
/// as a page, and /metrics recording a finished request (engine-only fields are zeros)
#[tokio::test(flavor = "multi_thread")]
async fn dashboard_and_metrics() {
    let base = start(MockMode::Scripted, 0).await;
    let client = reqwest::Client::new();
    for path in ["/", "/dashboard"] {
        let page = client.get(format!("{base}{path}")).send().await.unwrap();
        assert_eq!(page.status(), 200, "{path}");
        assert!(page.headers()["content-type"].to_str().unwrap().starts_with("text/html"));
        assert!(page.text().await.unwrap().contains("<title>Luma</title>"), "{path}");
    }
    // every file the page links is served, with its type
    for (path, ty) in [("/assets/app.js", "text/javascript"), ("/assets/core.js", "text/javascript"), ("/assets/theme.css", "text/css"),
        ("/assets/icons.svg", "image/svg+xml"), ("/assets/GeistMono-latin.woff2", "font/woff2"), ("/assets/luma-mark-64.png", "image/png"),
        ("/favicon.ico", "image/x-icon")] {
        let r = client.get(format!("{base}{path}")).send().await.unwrap();
        assert_eq!(r.status(), 200, "{path}");
        assert!(r.headers()["content-type"].to_str().unwrap().starts_with(ty), "{path}");
        assert!(!r.bytes().await.unwrap().is_empty(), "{path}");
    }
    for path in ["/index.html", "/chat", "/tools", "/assets/PRODUCT.md", "/assets/index.html", "/assets/..%2Fmetrics.rs"] {
        assert_eq!(client.get(format!("{base}{path}")).send().await.unwrap().status(), 404, "{path}");
    }
    let props: Value = client.get(format!("{base}/props")).send().await.unwrap().json().await.unwrap();
    assert!(props["default_generation_settings"]["n_ctx"].as_u64().is_some_and(|n| n > 0));
    let body = json!({"model": "m", "messages": [{"role": "user", "content": "Hello"}]});
    let r = post_json(&base, "/v1/chat/completions", body.clone()).await;
    let metrics = || async { client.get(format!("{base}/metrics")).send().await.unwrap().json::<Value>().await.unwrap() };
    // the record lands just after the response's last event
    let t = Instant::now();
    let m = loop {
        let m = metrics().await;
        if m["requests"].as_array().is_some_and(|a| !a.is_empty()) {
            break m;
        }
        assert!(t.elapsed() < Duration::from_secs(2), "no request recorded: {m}");
        tokio::time::sleep(Duration::from_millis(20)).await;
    };
    let rec = &m["requests"][0];
    assert_eq!(rec["prompt_tokens"], chat_prompt_tokens(&body));
    assert_eq!(rec["generated"], r["usage"]["completion_tokens"]);
    assert_eq!(rec["finish"], "Stop");
    assert_eq!(m["totals"]["requests"], 1);
    assert_eq!(m["live"]["state"], "idle");
    assert_eq!(m["engine"]["experts"]["gpu0"], 0);
    assert_eq!(m["conversation_cache"]["parked"], 0);
    assert!(m["history"]["tok_s"].is_array());
    // the dashboard's incremental pieces: the live object without records, the records after a sequence
    // number, the 24-hour history, the expert map (none with the mock), and the playground page
    let get = |path: &'static str| {
        let (client, base) = (client.clone(), base.clone());
        async move { client.get(format!("{base}{path}")).send().await.unwrap().json::<Value>().await.unwrap() }
    };
    let live = get("/metrics/live").await;
    assert!(live.get("requests").is_none() && live.get("history").is_none());
    assert_eq!(live["requests_seq"], 1);
    assert!(live["health"]["checks"].is_array());
    assert!(get("/metrics/live?spark=1").await["history"]["tok_s"].is_array());
    let recs = get("/metrics/requests?after=0").await;
    assert_eq!(recs["seq"], 1);
    assert_eq!(recs["requests"][0]["id"], rec["id"]);
    assert_eq!(recs["requests"][0]["seq"], 1);
    assert!(recs["requests"][0]["start"].as_f64().unwrap() <= recs["requests"][0]["time"].as_f64().unwrap());
    assert_eq!(get("/metrics/requests?after=1").await["requests"].as_array().map(Vec::len), Some(0));
    assert!(get("/metrics/history?since=0").await["t"].is_array());
    assert_eq!(get("/metrics/experts").await["layers"], 0);
    let page = client.get(format!("{base}/playground")).send().await.unwrap();
    assert_eq!(page.status(), 200);
    assert!(page.text().await.unwrap().contains("Luma playground"));
}

/// Usage reports the prompt tokens reused from the cache: the mock reports its common prefix with the
/// previous prompt (one token always fed), as the engine reports the prefix it resumed. Anthropic splits the prompt
/// into cache_read_input_tokens and input_tokens; OpenAI reports prompt_tokens with cached_tokens inside it.
#[tokio::test(flavor = "multi_thread")]
async fn usage_reports_cache_hits() {
    let base = start(MockMode::Scripted, 0).await;
    let turn1 = json!([{"role": "user", "content": "Hello"}]);
    let turn2 = json!([{"role": "user", "content": "Hello"}, {"role": "assistant", "content": MOCK_REPLY},
        {"role": "user", "content": "And again?"}]);
    let a1 = post_json(&base, "/v1/messages", json!({"model": "m", "max_tokens": 64, "messages": turn1})).await;
    assert_eq!(a1["usage"]["cache_read_input_tokens"], 0);
    let total1 = a1["usage"]["input_tokens"].as_u64().unwrap();
    let a2 = post_json(&base, "/v1/messages", json!({"model": "m", "max_tokens": 64, "messages": turn2})).await;
    let (read, input) = (a2["usage"]["cache_read_input_tokens"].as_u64().unwrap(), a2["usage"]["input_tokens"].as_u64().unwrap());
    assert!(read > 0 && read <= total1, "{}", a2["usage"]);
    // the same OpenAI prompt twice: the second reuses everything but the last token
    let body = json!({"model": "m", "stream": true, "stream_options": {"include_usage": true}, "messages": turn2});
    let total2 = chat_prompt_tokens(&body) as u64;
    assert_eq!(read + input, total2);
    post(&base, "/v1/chat/completions", body.clone()).await;
    let (status, text) = post(&base, "/v1/chat/completions", body).await;
    assert_eq!(status, 200);
    let usage = sse(&text).into_iter().rev().find(|(_, d)| d["usage"].is_object()).unwrap().1["usage"].clone();
    assert_eq!(usage["prompt_tokens"], total2);
    assert_eq!(usage["prompt_tokens_details"]["cached_tokens"], total2 - 1);
    assert_eq!(usage["prompt_cache_hit_tokens"], total2 - 1);
    assert_eq!(usage["prompt_cache_miss_tokens"], 1);
    // llama.cpp's timings count the prompt tokens processed (prompt_n) apart from those reused (cache_n)
    let timings = sse(&text).into_iter().find_map(|(_, d)| d.get("timings").cloned()).unwrap();
    assert_eq!((timings["prompt_n"].as_u64(), timings["cache_n"].as_u64()), (Some(1), Some(total2 - 1)), "{timings}");
}

/// The listener serves while the engine loads: generation routes answer 503 with Retry-After (OpenAI's
/// unavailable_error, Anthropic's overloaded_error), /health says `loading` with 503, token counting works. Once
/// ready, a drain (SIGTERM) refuses new requests, stops the running one at the deadline, and the engine thread stops.
/// The stopped stream ends with an error event, not a finish: a client must not take the cut reply for a whole one.
#[tokio::test(flavor = "multi_thread")]
async fn loading_then_drain() {
    let tok = tokenizer();
    let t2 = tok.clone();
    let (go, wait) = std::sync::mpsc::channel::<()>();
    let engine = EngineHandle::spawn_loading(1, move |_| {
        wait.recv().unwrap();
        let mut m = MockEngine::new(t2, MockMode::Echo);
        m.delay = Duration::from_millis(20);
        Ok(Box::new(m) as Box<dyn Engine>)
    })
    .unwrap();
    let st = AppState::new(engine.clone(), tok, ServerConfig::default()).unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(luma::server::serve(listener, st));
    let client = reqwest::Client::new();
    let health = || async {
        let r = client.get(format!("{base}/health")).send().await.unwrap();
        (r.status().as_u16(), r.json::<Value>().await.unwrap())
    };
    let (code, h) = health().await;
    assert_eq!((code, h["status"].as_str()), (503, Some("loading")));
    let msg = json!({"model": "m", "max_tokens": 16, "messages": [{"role": "user", "content": "Hello"}]});
    for (path, kind) in [("/v1/chat/completions", "unavailable_error"), ("/v1/messages", "overloaded_error")] {
        let r = client.post(format!("{base}{path}")).json(&msg).send().await.unwrap();
        assert_eq!(r.status().as_u16(), 503, "{path}");
        assert!(r.headers().get("retry-after").is_some(), "{path}");
        let e: Value = r.json().await.unwrap();
        assert_eq!(e["error"]["type"], kind, "{path}");
    }
    assert!(post_json(&base, "/v1/messages/count_tokens", msg.clone()).await["input_tokens"].as_u64().unwrap() > 0);
    go.send(()).unwrap();
    let h = engine.clone();
    tokio::task::spawn_blocking(move || h.wait_ready()).await.unwrap().unwrap();
    assert_eq!(health().await.0, 200);
    // a ~300-token echo at 20 ms per token (~6 s), drained with a 300 ms grace
    let long: String = (0..250).map(|i| format!("t{i} ")).collect();
    let mut r = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&json!({"model": "m", "stream": true, "messages": [{"role": "user", "content": long}]}))
        .send()
        .await
        .unwrap();
    let mut body = r.chunk().await.unwrap().unwrap().to_vec();
    let t = Instant::now();
    engine.life.drain(Duration::from_millis(300));
    let (code, h) = health().await;
    assert_eq!((code, h["status"].as_str()), (503, Some("draining")));
    assert_eq!(client.post(format!("{base}/v1/chat/completions")).json(&msg).send().await.unwrap().status().as_u16(), 503);
    while let Some(c) = r.chunk().await.unwrap() {
        body.extend_from_slice(&c);
    }
    let ev = sse(&String::from_utf8(body).unwrap());
    let err = ev.iter().find_map(|(_, d)| d.get("error")).expect("the cut stream ends with an error event");
    assert!(err["message"].as_str().unwrap().contains("drain deadline"), "{err}");
    assert!(ev.iter().all(|(_, d)| d["choices"][0]["finish_reason"].is_null()), "no finish_reason on a cut reply");
    assert!(ev.iter().all(|(_, d)| d.get("timings").is_none()));
    assert!(t.elapsed() < Duration::from_secs(3), "the stream outlived the drain deadline: {:?}", t.elapsed());
    let h = engine.clone();
    tokio::time::timeout(Duration::from_secs(3), tokio::task::spawn_blocking(move || h.wait_stopped())).await.unwrap().unwrap();
    assert_eq!(engine.life.state(), luma::server::engine::LifeState::Stopped);
}

/// An engine that panics mid-reply: the stream ends with the panic's error event (no finish_reason, no timings), and the
/// engine is not used again: /health says `error` and a new request gets 503.
#[tokio::test(flavor = "multi_thread")]
async fn engine_panic_fails_the_request() {
    struct Panics;
    impl Engine for Panics {
        fn generate(&mut self, _: &[u32], _: &luma::server::GenParams, out: &mut dyn luma::server::Emit) -> anyhow::Result<luma::server::Finish> {
            out.admitted(0);
            for t in [100, 101, 102] {
                if !out.token(t, None) {
                    return Ok(luma::server::Finish::Cancelled);
                }
            }
            panic!("injected panic");
        }
    }
    let engine = EngineHandle::spawn(|_| Ok(Box::new(Panics) as Box<dyn Engine>)).unwrap();
    let st = AppState::new(engine.clone(), tokenizer(), ServerConfig::default()).unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(luma::server::serve(listener, st));
    let msg = json!({"model": "m", "messages": [{"role": "user", "content": "Hello"}]});
    let (code, text) = post(&base, "/v1/chat/completions", json!({"model": "m", "stream": true, "messages": msg["messages"]})).await;
    assert_eq!(code, 200);
    let ev = sse(&text);
    let err = ev.iter().find_map(|(_, d)| d.get("error")).expect("the cut stream ends with an error event");
    assert!(err["message"].as_str().unwrap().contains("injected panic"), "{err}");
    assert!(ev.iter().all(|(_, d)| d["choices"][0]["finish_reason"].is_null()), "no finish_reason on a cut reply");
    assert!(ev.iter().all(|(_, d)| d.get("timings").is_none()));
    let h = engine.clone();
    tokio::time::timeout(Duration::from_secs(3), tokio::task::spawn_blocking(move || h.wait_stopped())).await.unwrap().unwrap();
    assert!(matches!(engine.life.state(), luma::server::engine::LifeState::Failed(e) if e.contains("injected panic")));
    let r = reqwest::get(format!("{base}/health")).await.unwrap();
    assert_eq!(r.status().as_u16(), 503);
    assert_eq!(r.json::<Value>().await.unwrap()["status"], "error");
    assert_eq!(post(&base, "/v1/chat/completions", msg).await.0, 503);
}

/// /tokenize and /detokenize round-trip (special tokens included), pieces spell the text, and
/// /apply-template renders the prompt the chat endpoint prefills.
#[tokio::test(flavor = "multi_thread")]
async fn tokenize_detokenize_template() {
    let base = start(MockMode::Scripted, 0).await;
    let text = "Hello, world: ünïcødé 你好 <｜User｜>done";
    let t = post_json(&base, "/tokenize", json!({"content": text})).await;
    let ids: Vec<u64> = t["tokens"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap()).collect();
    assert!(ids.len() > 5);
    assert!(ids.contains(&(tokenizer().token_to_id("<｜User｜>").unwrap() as u64)));
    let d = post_json(&base, "/detokenize", json!({"tokens": ids})).await;
    assert_eq!(d["content"], text);
    let p = post_json(&base, "/tokenize", json!({"content": text, "with_pieces": true})).await;
    let mut bytes = vec![];
    for (piece, id) in p["tokens"].as_array().unwrap().iter().zip(&ids) {
        assert_eq!(piece["id"].as_u64().unwrap(), *id);
        match &piece["piece"] {
            Value::String(s) => bytes.extend(s.as_bytes()),
            Value::Array(a) => bytes.extend(a.iter().map(|b| b.as_u64().unwrap() as u8)),
            other => panic!("piece {other}"),
        }
    }
    assert_eq!(String::from_utf8(bytes).unwrap(), text);
    let (status, _) = post(&base, "/detokenize", json!({"tokens": "x"})).await;
    assert_eq!(status, 400);
    let body = json!({"model": "m", "messages": [{"role": "system", "content": "Be terse."}, {"role": "user", "content": "Hello"}]});
    let prompt = post_json(&base, "/apply-template", body.clone()).await["prompt"].as_str().unwrap().to_string();
    let n = post_json(&base, "/tokenize", json!({"content": prompt})).await["tokens"].as_array().unwrap().len();
    assert_eq!(n, chat_prompt_tokens(&body));
}

/// OpenAI logprobs (from the logits each token was sampled from: the mock's favour its token) on every
/// generated token, streamed and not; llama.cpp prompt_progress chunks before the content when return_progress.
#[tokio::test(flavor = "multi_thread")]
async fn logprobs_and_progress() {
    let base = start(MockMode::Scripted, 0).await;
    let msgs = json!([{"role": "user", "content": "Hello"}]);
    let r = post_json(&base, "/v1/chat/completions", json!({"model": "m", "messages": msgs, "logprobs": true, "top_logprobs": 3})).await;
    let lp = r["choices"][0]["logprobs"]["content"].as_array().unwrap();
    assert_eq!(lp.len() as u64, r["usage"]["completion_tokens"].as_u64().unwrap());
    let text: String = lp.iter().map(|e| e["token"].as_str().unwrap()).collect();
    assert!(text.contains(MOCK_REPLY), "{text}");
    for e in lp {
        assert!(e["logprob"].as_f64().unwrap() < 0.0);
        assert_eq!(e["top_logprobs"].as_array().unwrap().len(), 3);
        assert_eq!(e["top_logprobs"][0]["token"], e["token"]);
        assert_eq!(e["top_logprobs"][0]["logprob"], e["logprob"]);
    }
    // without logprobs: no field
    let r = post_json(&base, "/v1/chat/completions", json!({"model": "m", "messages": msgs})).await;
    assert!(r["choices"][0]["logprobs"].is_null());
    let (status, text) = post(&base, "/v1/chat/completions", json!({"model": "m", "stream": true, "messages": msgs,
        "logprobs": true, "return_progress": true})).await;
    assert_eq!(status, 200);
    let ev = sse(&text);
    let progress: Vec<&Value> = ev.iter().filter_map(|(_, d)| d.get("prompt_progress")).collect();
    assert!(!progress.is_empty());
    let last = progress.last().unwrap();
    assert_eq!(last["cache"].as_u64().unwrap() + last["processed"].as_u64().unwrap(), last["total"].as_u64().unwrap());
    let first_content = ev.iter().position(|(_, d)| d["choices"][0]["delta"]["content"].is_string()).unwrap();
    assert!(ev.iter().position(|(_, d)| d.get("prompt_progress").is_some()).unwrap() < first_content);
    let streamed: usize = ev.iter().filter_map(|(_, d)| d["choices"][0]["logprobs"]["content"].as_array()).map(|a| a.len()).sum();
    assert!(streamed > 5);
}

#[tokio::test(flavor = "multi_thread")]
async fn openai_compat_and_models_metadata() {
    let tok = tokenizer();
    let t2 = tok.clone();
    let engine = EngineHandle::spawn(move |_| Ok(Box::new(MockEngine::new(t2, MockMode::Scripted)) as Box<dyn Engine>)).unwrap();
    let cfg = ServerConfig { ctx: 65536, default_max_tokens: 4096, vision: true, ..Default::default() };
    let st = AppState::new(engine, tok, cfg).unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(luma::server::serve(listener, st));
    let client = reqwest::Client::new();

    // /v1/models publishes max_tokens, meta.n_ctx, and architecture.input_modalities for DeepSeek
    let models: Value = client.get(format!("{base}/v1/models")).send().await.unwrap().json().await.unwrap();
    let m = &models["data"][0];
    assert_eq!(m["context_length"], 65536);
    assert_eq!(m["max_tokens"], 4096);
    assert_eq!(m["meta"]["n_ctx"], 65536);
    assert_eq!(m["architecture"]["input_modalities"], json!(["text", "image"]));
    assert_eq!(m["architecture"]["output_modalities"], json!(["text"]));

    // Without vision, input_modalities is ["text"]
    let base_novis = start(MockMode::Scripted, 0).await;
    let m2: Value = client.get(format!("{base_novis}/v1/models")).send().await.unwrap().json().await.unwrap();
    assert_eq!(m2["data"][0]["architecture"]["input_modalities"], json!(["text"]));
    assert_eq!(m2["data"][0]["max_tokens"], ServerConfig::default().default_max_tokens);
    assert_eq!(m2["data"][0]["meta"]["n_ctx"], ServerConfig::default().ctx);

    // max_completion_tokens aliases to max_tokens when max_tokens is absent or null
    let off = json!({"type": "disabled"});
    let r = post_json(&base, "/v1/chat/completions", json!({
        "model": "m", "thinking": off, "max_completion_tokens": 3,
        "messages": [{"role": "user", "content": "Hello"}]
    })).await;
    assert_eq!(r["choices"][0]["finish_reason"], "length");
    assert_eq!(r["usage"]["completion_tokens"], 3);

    let r = post_json(&base, "/v1/chat/completions", json!({
        "model": "m", "thinking": off, "max_tokens": null, "max_completion_tokens": 2,
        "messages": [{"role": "user", "content": "Hello"}]
    })).await;
    assert_eq!(r["usage"]["completion_tokens"], 2);

    // role: "developer" is rewritten to "system" and accepted cleanly
    let dev_msgs = json!([{"role": "developer", "content": "Be brief."}, {"role": "user", "content": "Hello"}]);
    let sys_msgs = json!([{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hello"}]);
    let dev_tpl = post_json(&base, "/apply-template", json!({"model": "m", "messages": dev_msgs})).await;
    let sys_tpl = post_json(&base, "/apply-template", json!({"model": "m", "messages": sys_msgs})).await;
    assert_eq!(dev_tpl["prompt"], sys_tpl["prompt"]);
    let r = post_json(&base, "/v1/chat/completions", json!({"model": "m", "messages": dev_msgs})).await;
    assert_eq!(r["choices"][0]["message"]["content"], MOCK_REPLY);

    // SSE response sets x-accel-buffering: no and includes created on the trailing timings chunk
    let resp = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&json!({"model": "m", "stream": true, "messages": [{"role": "user", "content": "Hello"}]}))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    assert_eq!(resp.headers().get("x-accel-buffering").and_then(|v| v.to_str().ok()), Some("no"));
    let body = resp.text().await.unwrap();
    let timings_chunk = sse(&body).into_iter().find(|(_, d)| d.get("timings").is_some()).expect("timings chunk").1;
    assert!(timings_chunk["created"].as_u64().is_some_and(|c| c > 0), "{timings_chunk}");
}

#[tokio::test(flavor = "multi_thread")]
async fn sse_keepalive_protocols() {
    let tok = tokenizer();
    let t2 = tok.clone();
    let engine = EngineHandle::spawn(move |_| {
        let mut m = MockEngine::new(t2, MockMode::Scripted);
        m.delay = Duration::from_millis(60);
        Ok(Box::new(m) as Box<dyn Engine>)
    })
    .unwrap();
    let cfg = ServerConfig { keepalive: Duration::from_millis(20), ..Default::default() };
    let st = AppState::new(engine, tok, cfg).unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(luma::server::serve(listener, st));
    let client = reqwest::Client::new();

    // Anthropic /v1/messages emits event: ping keepalive and x-accel-buffering: no
    let resp = client
        .post(format!("{base}/v1/messages"))
        .json(&json!({"model": "m", "max_tokens": 16, "stream": true, "messages": [{"role": "user", "content": "Hello"}]}))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    assert_eq!(resp.headers().get("x-accel-buffering").and_then(|v| v.to_str().ok()), Some("no"));
    let text = resp.text().await.unwrap();
    assert!(text.contains("event: ping\ndata: {\"type\":\"ping\"}\n\n"), "missing Anthropic ping keepalive: {text}");

    // OpenAI /v1/chat/completions keeps `: keep-alive` comment
    let resp = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&json!({"model": "m", "max_tokens": 16, "stream": true, "messages": [{"role": "user", "content": "Hello"}]}))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    let text = resp.text().await.unwrap();
    assert!(text.contains(": keep-alive\n\n"), "missing OpenAI keep-alive comment: {text}");
}

#[tokio::test(flavor = "multi_thread")]
async fn max_new_zero_does_not_leak_previous_stats() {
    use luma::server::{Emit, Finish, GenParams, GenStats};
    struct StatsEngine {
        tok: Arc<Tokenizer>,
        last: GenStats,
    }
    impl Engine for StatsEngine {
        fn generate(&mut self, _prompt: &[u32], _p: &GenParams, out: &mut dyn Emit) -> anyhow::Result<Finish> {
            out.admitted(7);
            let ids = self.tok.encode("ok<｜end▁of▁sentence｜>", false).unwrap();
            for &id in ids.get_ids() {
                if !out.token(id, None) {
                    break;
                }
            }
            self.last = GenStats {
                cached_prompt_tokens: 7,
                prefill: Some(Duration::from_millis(123)),
                decode: Some(Duration::from_millis(45)),
                cpu_busy: Some(Duration::from_millis(12)),
            };
            Ok(Finish::Stop)
        }
        fn last_stats(&self) -> GenStats {
            self.last
        }
    }

    let tok = tokenizer();
    let t2 = tok.clone();
    let engine = EngineHandle::spawn(move |_| Ok(Box::new(StatsEngine { tok: t2, last: GenStats::default() }) as Box<dyn Engine>)).unwrap();
    let st = AppState::new(engine.clone(), tok, ServerConfig::default()).unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(luma::server::serve(listener, st));
    let client = reqwest::Client::new();

    // First request populates engine.last_stats() with cached_prompt_tokens = 7 and prefill = 123 ms
    let _ = post_json(&base, "/v1/chat/completions", json!({
        "model": "m", "thinking": {"type": "disabled"}, "max_tokens": 8,
        "messages": [{"role": "user", "content": "Hello"}]
    })).await;

    // Second job has max_new == 0 directly on EngineHandle: must NOT inherit previous request's GenStats
    let mut rx = engine
        .submit(
            "zero-max-new".into(),
            vec![1, 2, 3],
            GenParams {
                max_new: 0,
                temperature: 0.0,
                top_p: 1.0,
                top_k: 0,
                presence_penalty: 0.0,
                frequency_penalty: 0.0,
                seed: None,
                stop_token_ids: vec![],
                hesitation: None,
                ablate: None,
                images: Arc::new(vec![]),
                logprobs: None,
                progress: false,
                qwen_images: Arc::new(vec![]),
                think_stop: None,
                text_stop: None,
            },
        )
        .unwrap();
    let mut done_cached = None;
    while let Some(ev) = rx.recv().await {
        if let luma::server::Event::Done { finish, cached_prompt_tokens } = ev {
            assert_eq!(finish, Finish::Length);
            done_cached = Some(cached_prompt_tokens);
        }
    }
    assert_eq!(done_cached, Some(0), "max_new=0 Event::Done leaked previous cached_prompt_tokens");

    let t = Instant::now();
    let recs = loop {
        let m: Value = client.get(format!("{base}/metrics/requests?after=0")).send().await.unwrap().json().await.unwrap();
        let arr = m["requests"].as_array().unwrap();
        if arr.len() >= 2 {
            break arr.clone();
        }
        assert!(t.elapsed() < Duration::from_secs(2), "expected 2 request records: {m}");
        tokio::time::sleep(Duration::from_millis(20)).await;
    };
    assert_eq!(recs[0]["cached_tokens"], 7);
    assert_eq!(recs[1]["cached_tokens"], 0, "max_new=0 leaked previous cached_tokens: {}", recs[1]);
    assert_eq!(recs[1]["generated"], 0);
    assert_eq!(recs[1]["cpu_busy_ms_per_tok"], 0.0);
}

#[tokio::test(flavor = "multi_thread")]
async fn web_ui_disabled_returns_404() {
    let tok = tokenizer();
    let t2 = tok.clone();
    let engine = EngineHandle::spawn(move |_| Ok(Box::new(MockEngine::new(t2, MockMode::Scripted)) as Box<dyn Engine>)).unwrap();
    let st = AppState::new(engine, tok, ServerConfig::default()).unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move {
        axum::serve(listener, luma::server::router_with_ui(st, false)).await.unwrap();
    });
    let client = reqwest::Client::new();
    for path in ["/", "/dashboard", "/playground", "/assets/app.js", "/favicon.ico"] {
        assert_eq!(client.get(format!("{base}{path}")).send().await.unwrap().status(), 404, "{path}");
    }
    for path in ["/health", "/v1/models", "/metrics"] {
        assert_eq!(client.get(format!("{base}{path}")).send().await.unwrap().status(), 200, "{path}");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn deepseek_empty_turn_after_thinking_recovery() {
    use luma::server::{Emit, Finish, GenParams};
    use std::sync::Mutex;

    struct ThinkStopEngine {
        tok: Arc<Tokenizer>,
        calls: Arc<Mutex<Vec<Vec<u32>>>>,
        /// When true, pass 2 also returns empty EOS (to verify recovery never loops more than once).
        always_empty: bool,
    }
    impl Engine for ThinkStopEngine {
        fn generate(&mut self, prompt: &[u32], _p: &GenParams, out: &mut dyn Emit) -> anyhow::Result<Finish> {
            self.calls.lock().unwrap().push(prompt.to_vec());
            let cached = prompt.len().saturating_sub(1);
            out.admitted(cached);
            let text = self.tok.decode(prompt, false).unwrap();
            let reply = if text.ends_with("<think>") {
                // Premature EOS while still inside <think> (no </think> emitted)
                "Thinking step without closing.<｜end▁of▁sentence｜>"
            } else if text.ends_with("</think>") && !self.always_empty {
                "Recovered answer.<｜end▁of▁sentence｜>"
            } else {
                "<｜end▁of▁sentence｜>"
            };
            for &id in self.tok.encode(reply, false).unwrap().get_ids() {
                if !out.token(id, None) {
                    return Ok(Finish::Cancelled);
                }
            }
            Ok(Finish::Stop)
        }
    }

    let tok = tokenizer();
    let calls = Arc::new(Mutex::new(Vec::<Vec<u32>>::new()));
    let (t2, c2) = (tok.clone(), calls.clone());
    let engine = EngineHandle::spawn(move |_| Ok(Box::new(ThinkStopEngine { tok: t2, calls: c2, always_empty: false }) as Box<dyn Engine>)).unwrap();
    let st = AppState::new(engine, tok.clone(), ServerConfig::default()).unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(luma::server::serve(listener, st));

    // 1. Non-streaming OpenAI chat: recovers automatically with </think> continuation
    let r = post_json(&base, "/v1/chat/completions", json!({
        "model": "m", "max_tokens": 64,
        "messages": [{"role": "user", "content": "Solve it"}]
    })).await;
    assert_eq!(r["choices"][0]["finish_reason"], "stop");
    assert_eq!(r["choices"][0]["message"]["reasoning_content"], "Thinking step without closing.");
    assert_eq!(r["choices"][0]["message"]["content"], "Recovered answer.");
    {
        let log = calls.lock().unwrap();
        assert_eq!(log.len(), 2, "expected 1 initial pass + 1 recovery continuation");
        let close_think = tok.token_to_id("</think>").unwrap();
        assert_eq!(log[1].last(), Some(&close_think), "continuation prompt must end with </think>");
        assert!(log[1].starts_with(&log[0]), "continuation must extend original prompt for KV cache hit");
    }

    // 2. Streaming OpenAI chat: reasoning_content followed seamlessly by content
    calls.lock().unwrap().clear();
    let (status, text) = post(&base, "/v1/chat/completions", json!({
        "model": "m", "stream": true, "max_tokens": 64,
        "messages": [{"role": "user", "content": "Stream solve"}]
    })).await;
    assert_eq!(status, 200);
    let (mut reasoning, mut content, mut finish) = (String::new(), String::new(), None);
    for (_, d) in sse(&text) {
        if let Some(c) = d["choices"].get(0) {
            reasoning += c["delta"]["reasoning_content"].as_str().unwrap_or("");
            content += c["delta"]["content"].as_str().unwrap_or("");
            if let Some(f) = c["finish_reason"].as_str() {
                finish = Some(f.to_string());
            }
        }
    }
    assert_eq!(reasoning, "Thinking step without closing.");
    assert_eq!(content, "Recovered answer.");
    assert_eq!(finish.as_deref(), Some("stop"));
    assert_eq!(calls.lock().unwrap().len(), 2);

    // 3. Anthropic /v1/messages: recovers with both thinking and text blocks
    calls.lock().unwrap().clear();
    let r = post_json(&base, "/v1/messages", json!({
        "model": "m", "max_tokens": 64,
        "messages": [{"role": "user", "content": "Anthropic solve"}]
    })).await;
    assert_eq!(r["stop_reason"], "end_turn");
    assert_eq!(r["content"][0]["type"], "thinking");
    assert_eq!(r["content"][0]["thinking"], "Thinking step without closing.");
    assert_eq!(r["content"][1]["type"], "text");
    assert_eq!(r["content"][1]["text"], "Recovered answer.");

    // 4. Finish::Length inside <think> must NOT trigger recovery
    calls.lock().unwrap().clear();
    let r = post_json(&base, "/v1/chat/completions", json!({
        "model": "m", "max_tokens": 2,
        "messages": [{"role": "user", "content": "Short budget"}]
    })).await;
    assert_eq!(r["choices"][0]["finish_reason"], "length");
    assert_eq!(calls.lock().unwrap().len(), 1, "Finish::Length must not trigger recovery");

    // 5. Recovery is strictly capped at 1 continuation (never loops even if pass 2 is empty)
    let calls2 = Arc::new(Mutex::new(Vec::<Vec<u32>>::new()));
    let (t3, c3) = (tok.clone(), calls2.clone());
    let engine2 = EngineHandle::spawn(move |_| Ok(Box::new(ThinkStopEngine { tok: t3, calls: c3, always_empty: true }) as Box<dyn Engine>)).unwrap();
    let st2 = AppState::new(engine2, tok, ServerConfig::default()).unwrap();
    let listener2 = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base2 = format!("http://{}", listener2.local_addr().unwrap());
    tokio::spawn(luma::server::serve(listener2, st2));
    let r = post_json(&base2, "/v1/chat/completions", json!({
        "model": "m", "max_tokens": 64,
        "messages": [{"role": "user", "content": "Always empty"}]
    })).await;
    assert_eq!(r["choices"][0]["finish_reason"], "stop");
    assert_eq!(calls2.lock().unwrap().len(), 2, "must cap at 1 recovery continuation");
}

#[tokio::test(flavor = "multi_thread")]
async fn frequency_penalty_forwarded_and_validated() {
    use luma::server::{Emit, Finish, GenParams};
    use std::sync::Mutex;

    struct ParamRecorder {
        tok: Arc<Tokenizer>,
        seen: Arc<Mutex<Vec<GenParams>>>,
    }
    impl Engine for ParamRecorder {
        fn generate(&mut self, _prompt: &[u32], p: &GenParams, out: &mut dyn Emit) -> anyhow::Result<Finish> {
            self.seen.lock().unwrap().push(p.clone());
            out.admitted(0);
            for &id in self.tok.encode("ok<｜end▁of▁sentence｜>", false).unwrap().get_ids() {
                if !out.token(id, None) {
                    return Ok(Finish::Cancelled);
                }
            }
            Ok(Finish::Stop)
        }
    }

    let tok = tokenizer();
    let seen = Arc::new(Mutex::new(Vec::<GenParams>::new()));
    let (t2, s2) = (tok.clone(), seen.clone());
    let engine = EngineHandle::spawn(move |_| Ok(Box::new(ParamRecorder { tok: t2, seen: s2 }) as Box<dyn Engine>)).unwrap();
    let st = AppState::new(engine, tok, ServerConfig::default()).unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(luma::server::serve(listener, st));

    // Forwarded on /v1/chat/completions, /v1/messages, and /v1/responses
    let _ = post_json(&base, "/v1/chat/completions", json!({
        "model": "m", "thinking": {"type": "disabled"}, "max_tokens": 8,
        "frequency_penalty": 0.75, "presence_penalty": -0.25,
        "messages": [{"role": "user", "content": "Hi"}]
    })).await;
    let _ = post_json(&base, "/v1/messages", json!({
        "model": "m", "thinking": {"type": "disabled"}, "max_tokens": 8,
        "frequency_penalty": -1.5,
        "messages": [{"role": "user", "content": "Hi"}]
    })).await;
    let _ = post_json(&base, "/v1/responses", json!({
        "model": "m", "reasoning": {"effort": "none"}, "max_output_tokens": 8,
        "frequency_penalty": 1.25,
        "input": "Hi"
    })).await;

    let recorded = seen.lock().unwrap().clone();
    assert_eq!(recorded.len(), 3);
    assert_eq!(recorded[0].frequency_penalty, 0.75);
    assert_eq!(recorded[0].presence_penalty, -0.25);
    assert_eq!(recorded[1].frequency_penalty, -1.5);
    assert_eq!(recorded[2].frequency_penalty, 1.25);

    // Out-of-range frequency_penalty rejected with HTTP 400 on all 3 endpoints
    for (path, body) in [
        ("/v1/chat/completions", json!({"model": "m", "frequency_penalty": 2.5, "messages": [{"role": "user", "content": "Hi"}]})),
        ("/v1/chat/completions", json!({"model": "m", "frequency_penalty": -2.5, "messages": [{"role": "user", "content": "Hi"}]})),
        ("/v1/messages", json!({"model": "m", "max_tokens": 8, "frequency_penalty": 2.5, "messages": [{"role": "user", "content": "Hi"}]})),
        ("/v1/responses", json!({"model": "m", "frequency_penalty": -2.5, "input": "Hi"})),
    ] {
        let (status, text) = post(&base, path, body).await;
        assert_eq!(status, 400, "{path}: {text}");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn deepseek_thinking_budget_wrap_up() {
    use luma::server::{Emit, Finish, GenParams};
    use std::sync::Mutex;

    struct BudgetEngine {
        tok: Arc<Tokenizer>,
        calls: Arc<Mutex<Vec<(Vec<u32>, GenParams, usize)>>>,
        /// When true, pass 2 also generates tokens until max_new instead of stopping early.
        long_answer: bool,
    }
    impl Engine for BudgetEngine {
        fn generate(&mut self, prompt: &[u32], p: &GenParams, out: &mut dyn Emit) -> anyhow::Result<Finish> {
            out.admitted(prompt.len().saturating_sub(1));
            let text = self.tok.decode(prompt, false).unwrap();
            let mut n = 0usize;
            if text.ends_with("</think>") && !self.long_answer {
                for &id in self.tok.encode("Budget answer.<｜end▁of▁sentence｜>", false).unwrap().get_ids() {
                    if !out.token(id, None) {
                        self.calls.lock().unwrap().push((prompt.to_vec(), p.clone(), n));
                        return Ok(Finish::Cancelled);
                    }
                    n += 1;
                }
                self.calls.lock().unwrap().push((prompt.to_vec(), p.clone(), n));
                Ok(Finish::Stop)
            } else {
                let words = self.tok.encode(" step", false).unwrap().get_ids().to_vec();
                let tok = words[0];
                loop {
                    if !out.token(tok, None) {
                        n += 1;
                        break;
                    }
                    n += 1;
                }
                self.calls.lock().unwrap().push((prompt.to_vec(), p.clone(), n));
                Ok(Finish::Length)
            }
        }
    }

    let tok = tokenizer();
    let close_think = tok.token_to_id("</think>").unwrap();
    let calls = Arc::new(Mutex::new(Vec::<(Vec<u32>, GenParams, usize)>::new()));
    let (t2, c2) = (tok.clone(), calls.clone());
    let engine = EngineHandle::spawn(move |_| Ok(Box::new(BudgetEngine { tok: t2, calls: c2, long_answer: false }) as Box<dyn Engine>)).unwrap();
    let st = AppState::new(engine, tok.clone(), ServerConfig::default()).unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(luma::server::serve(listener, st));

    // 1. OpenAI /v1/chat/completions non-streaming: wraps up after budget_tokens = 5
    let r = post_json(&base, "/v1/chat/completions", json!({
        "model": "m",
        "max_tokens": 64,
        "thinking": {"type": "enabled", "budget_tokens": 5},
        "messages": [{"role": "user", "content": "Think hard"}]
    })).await;
    assert_eq!(r["choices"][0]["finish_reason"], "stop", "{r}");
    assert_eq!(r["choices"][0]["message"]["reasoning_content"], " step step step step step");
    assert_eq!(r["choices"][0]["message"]["content"], "Budget answer.");
    {
        let log = calls.lock().unwrap();
        assert_eq!(log.len(), 2);
        assert_eq!(log[0].1.think_stop, Some((5, close_think)));
        assert_eq!(log[0].2, 5, "pass 1 must stop at budget_tokens=5");
        assert_eq!(log[1].1.think_stop, None, "pass 2 must clear think_stop");
        assert_eq!(log[1].1.max_new, 64 - 6, "pass 2 max_new accounts for 5 thought + </think>");
        assert_eq!(log[1].0.last(), Some(&close_think));
        assert!(log[1].0.starts_with(&log[0].0));
    }

    // 2. OpenAI /v1/chat/completions streaming with adaptive thinking
    calls.lock().unwrap().clear();
    let (status, text) = post(&base, "/v1/chat/completions", json!({
        "model": "m",
        "stream": true,
        "max_tokens": 64,
        "thinking": {"type": "adaptive", "budget_tokens": 4},
        "messages": [{"role": "user", "content": "Stream budget"}]
    })).await;
    assert_eq!(status, 200, "{text}");
    let (mut reasoning, mut content, mut finish) = (String::new(), String::new(), None);
    for (_, d) in sse(&text) {
        if let Some(c) = d["choices"].get(0) {
            reasoning += c["delta"]["reasoning_content"].as_str().unwrap_or("");
            content += c["delta"]["content"].as_str().unwrap_or("");
            if let Some(f) = c["finish_reason"].as_str() {
                finish = Some(f.to_string());
            }
        }
    }
    assert_eq!(reasoning, " step step step step");
    assert_eq!(content, "Budget answer.");
    assert_eq!(finish.as_deref(), Some("stop"));
    assert_eq!(calls.lock().unwrap().len(), 2);

    // 3. Anthropic /v1/messages non-streaming + streaming
    calls.lock().unwrap().clear();
    let r = post_json(&base, "/v1/messages", json!({
        "model": "m",
        "max_tokens": 64,
        "thinking": {"type": "enabled", "budget_tokens": 5},
        "messages": [{"role": "user", "content": "Anthropic budget"}]
    })).await;
    assert_eq!(r["stop_reason"], "end_turn", "{r}");
    assert_eq!(r["content"][0]["type"], "thinking");
    assert_eq!(r["content"][0]["thinking"], " step step step step step");
    assert_eq!(r["content"][1]["type"], "text");
    assert_eq!(r["content"][1]["text"], "Budget answer.");
    assert_eq!(calls.lock().unwrap().len(), 2);

    calls.lock().unwrap().clear();
    let (status, text) = post(&base, "/v1/messages", json!({
        "model": "m",
        "stream": true,
        "max_tokens": 64,
        "thinking": {"type": "enabled", "budget_tokens": 3},
        "messages": [{"role": "user", "content": "Anthropic stream budget"}]
    })).await;
    assert_eq!(status, 200, "{text}");
    let mut anth_think = String::new();
    let mut anth_text = String::new();
    for (ev, d) in sse(&text) {
        if ev == "content_block_delta" {
            if d["delta"]["type"] == "thinking_delta" {
                anth_think += d["delta"]["thinking"].as_str().unwrap_or("");
            } else if d["delta"]["type"] == "text_delta" {
                anth_text += d["delta"]["text"].as_str().unwrap_or("");
            }
        }
    }
    assert_eq!(anth_think, " step step step");
    assert_eq!(anth_text, "Budget answer.");
    assert_eq!(calls.lock().unwrap().len(), 2);

    // 4. Budget >= max_tokens - 1: no wrap-up needed, single pass ends at max_tokens
    calls.lock().unwrap().clear();
    let r = post_json(&base, "/v1/chat/completions", json!({
        "model": "m",
        "max_tokens": 6,
        "thinking": {"type": "enabled", "budget_tokens": 5},
        "messages": [{"role": "user", "content": "No room for answer"}]
    })).await;
    assert_eq!(r["choices"][0]["finish_reason"], "length");
    assert_eq!(calls.lock().unwrap().len(), 1);
    assert_eq!(calls.lock().unwrap()[0].1.think_stop, None);

    // 5. Disabled thinking ignores budget_tokens; negative/non-int rejected with 400
    calls.lock().unwrap().clear();
    let r = post_json(&base, "/v1/chat/completions", json!({
        "model": "m",
        "max_tokens": 4,
        "thinking": {"type": "disabled", "budget_tokens": 2},
        "messages": [{"role": "user", "content": "Disabled"}]
    })).await;
    assert_eq!(r["choices"][0]["finish_reason"], "stop");
    assert_eq!(r["choices"][0]["message"]["content"], "Budget answer.");
    assert_eq!(calls.lock().unwrap().len(), 1);
    assert_eq!(calls.lock().unwrap()[0].1.think_stop, None);

    for bad_budget in [json!(-5), json!("ten"), json!(2.5)] {
        let (status, _) = post(&base, "/v1/chat/completions", json!({
            "model": "m", "max_tokens": 16,
            "thinking": {"type": "enabled", "budget_tokens": bad_budget},
            "messages": [{"role": "user", "content": "Bad"}]
        })).await;
        assert_eq!(status, 400);
    }

    // 6. Exact max_tokens accounting when pass 2 also hits length
    let calls2 = Arc::new(Mutex::new(Vec::<(Vec<u32>, GenParams, usize)>::new()));
    let (t3, c3) = (tok.clone(), calls2.clone());
    let engine2 = EngineHandle::spawn(move |_| Ok(Box::new(BudgetEngine { tok: t3, calls: c3, long_answer: true }) as Box<dyn Engine>)).unwrap();
    let st2 = AppState::new(engine2, tok, ServerConfig::default()).unwrap();
    let listener2 = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base2 = format!("http://{}", listener2.local_addr().unwrap());
    tokio::spawn(luma::server::serve(listener2, st2));

    let r = post_json(&base2, "/v1/chat/completions", json!({
        "model": "m",
        "max_tokens": 7,
        "thinking": {"type": "enabled", "budget_tokens": 4},
        "messages": [{"role": "user", "content": "Exact cap"}]
    })).await;
    assert_eq!(r["choices"][0]["finish_reason"], "length", "{r}");
    assert_eq!(r["usage"]["completion_tokens"], 7, "total emitted tokens must equal max_tokens (4 + </think> + 2)");
    assert_eq!(r["choices"][0]["message"]["reasoning_content"], " step step step step");
    assert_eq!(r["choices"][0]["message"]["content"], " step step");
    let log2 = calls2.lock().unwrap();
    assert_eq!(log2.len(), 2);
    assert_eq!(log2[0].2, 4);
    assert_eq!(log2[1].1.max_new, 2);
    assert_eq!(log2[1].2, 2);
}

#[tokio::test(flavor = "multi_thread")]
async fn empty_messages_return_400() {
    let base = start(MockMode::Scripted, 0).await;
    for (path, body) in [
        ("/v1/chat/completions", json!({})),
        ("/v1/chat/completions", json!({"messages": []})),
        ("/v1/messages", json!({})),
        ("/v1/messages", json!({"max_tokens": 16})),
        ("/v1/messages", json!({"max_tokens": 16, "messages": []})),
        ("/v1/messages/count_tokens", json!({})),
        ("/v1/messages/count_tokens", json!({"messages": []})),
        ("/v1/responses", json!({})),
        ("/v1/responses", json!({"input": []})),
        ("/apply-template", json!({})),
        ("/apply-template", json!({"messages": []})),
    ] {
        let (status, text) = post(&base, path, body.clone()).await;
        assert_eq!(status, 400, "{path} {body}: {text}");
    }
}

/// A text stop ends the reply at the token that completes it, however fast the engine runs ahead of the connection:
/// tokens picked after it would be in the engine's state (its cache, the experts it holds) by an accident of timing.
#[tokio::test(flavor = "multi_thread")]
async fn text_stop_ends_at_its_token() {
    use luma::server::{Emit, Finish, GenParams};
    use std::sync::Mutex;

    /// Replies `text`, a pause before each token; `taken`: the tokens accepted in each call.
    struct Fixed {
        ids: Vec<u32>,
        pause: Duration,
        taken: Arc<Mutex<Vec<usize>>>,
    }
    impl Engine for Fixed {
        fn generate(&mut self, _: &[u32], _: &GenParams, out: &mut dyn Emit) -> anyhow::Result<Finish> {
            out.admitted(0);
            let n = self.ids.iter().take_while(|&&t| { std::thread::sleep(self.pause); out.token(t, None) }).count();
            self.taken.lock().unwrap().push(n);
            Ok(Finish::Stop)
        }
    }

    let tok = tokenizer();
    // the stop spans tokens, begins inside one, and its first letters come once before it does; not one in the reasoning
    let reply = format!("a quiet END OF it</think>First END of all, a quiet END OF the list{}", ", and more".repeat(400));
    let ids = tok.encode(reply, false).unwrap().get_ids().to_vec();
    let last = (1..=ids.len()).find(|&n| tok.decode(&ids[..n], false).unwrap().split("</think>").nth(1).is_some_and(|t| t.contains("iet END OF"))).unwrap();
    for pause_us in [0, 200, 3000] {
        let taken = Arc::new(Mutex::new(vec![]));
        let (ids, t2) = (ids.clone(), taken.clone());
        let engine = EngineHandle::spawn(move |_| Ok(Box::new(Fixed { ids, pause: Duration::from_micros(pause_us), taken: t2 }) as Box<dyn Engine>)).unwrap();
        let st = AppState::new(engine, tok.clone(), ServerConfig::default()).unwrap();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        tokio::spawn(luma::server::serve(listener, st));
        let ask = json!([{"role": "user", "content": "Hello"}]);
        let r = post_json(&base, "/v1/chat/completions", json!({"model": "m", "max_tokens": 4096, "stop": ["END OF THE", "iet END OF"], "messages": ask})).await;
        assert_eq!(r["choices"][0]["message"]["content"], "First END of all, a qu");
        assert_eq!((r["choices"][0]["finish_reason"].as_str(), r["usage"]["completion_tokens"].as_u64()), (Some("stop"), Some(last as u64)));
        let r = post_json(&base, "/v1/messages", json!({"model": "m", "max_tokens": 4096, "stop_sequences": ["iet END OF"], "thinking": {"type": "enabled", "budget_tokens": 2048}, "messages": ask})).await;
        assert_eq!((r["stop_reason"].as_str(), r["stop_sequence"].as_str()), (Some("stop_sequence"), Some("iet END OF")));
        let (status, _) = post(&base, "/v1/chat/completions", json!({"model": "m", "max_tokens": 4096, "stream": true, "stop": "iet END OF", "messages": ask})).await;
        assert_eq!(status, 200);
        let t = Instant::now();
        while taken.lock().unwrap().len() < 3 && t.elapsed() < Duration::from_secs(5) {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        // the engine is told to stop at the stop's last token, so it accepted the ones before it
        assert_eq!(*taken.lock().unwrap(), [last - 1; 3], "a pause of {pause_us} us");
    }
}
