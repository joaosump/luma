//! Compatibility endpoints in the shapes of llama.cpp's server, for clients and tools that already speak them:
//! `/props` (model discovery reads the context size and image input from it), `/slots`, `/tokenize` and
//! `/detokenize`. `/apply-template` and the streamed `timings` / `prompt_progress` chunks are in mod.rs.

use std::sync::Arc;

use axum::extract::State;
use axum::response::{IntoResponse, Response};
use serde_json::json;

use super::AppState;

/// `/props` in llama.cpp's single-model shape: the model name, context size, modalities and sampling defaults.
pub async fn props(State(st): State<Arc<AppState>>) -> Response {
    let c = &st.cfg;
    let mut v = json!({
        "default_generation_settings": {
            "id": 0, "id_task": -1, "n_ctx": c.ctx, "speculative": false, "is_processing": st.engine.pending() > 0,
            "params": {
                "n_predict": -1, "seed": -1, "temperature": c.default_temperature, "top_k": c.default_top_k, "top_p": c.default_top_p,
                "min_p": 0.0, "max_tokens": c.default_max_tokens, "stream": true, "stop": [], "samplers": ["top_p", "temperature"],
                "chat_format": "DeepSeek V4.1", "reasoning_format": "deepseek", "reasoning_in_content": false,
                "timings_per_token": false, "lora": []
            },
            "prompt": ""
        },
        "total_slots": st.engine.slots,
        "model_path": c.model_name,
        "model_alias": c.model_name,
        "role": "model",
        "modalities": {"vision": c.vision, "audio": false, "video": false},
        "chat_template": "",
        "bos_token": "<｜begin▁of▁sentence｜>",
        "eos_token": "<｜end▁of▁sentence｜>",
        "build_info": concat!("luma ", env!("CARGO_PKG_VERSION"), " (", env!("LUMA_COMMIT"), ")"),
        "ui_settings": {}
    });
    if let Some(q) = &st.qwen {
        let p = &mut v["default_generation_settings"]["params"];
        p["samplers"] = json!(["top_k", "top_p", "temperature"]);
        p["chat_format"] = json!("Qwen3.8 (qwen4exp)");
        v["chat_template"] = json!(q.template.source);
        v["bos_token"] = json!(super::qwen::END_OF_TEXT);
        v["eos_token"] = json!(super::qwen::IM_END);
        v["modalities"]["vision"] = json!(q.vision.is_some());
    }
    axum::Json(v).into_response()
}

/// `/slots`: one entry per engine slot (`--slots`), as many busy as requests run.
pub async fn slots(State(st): State<Arc<AppState>>) -> Response {
    let (n, busy) = (st.engine.slots, st.engine.pending());
    axum::Json(json!((0..n).map(|i| json!({"id": i, "n_ctx": st.cfg.ctx, "is_processing": i < busy})).collect::<Vec<_>>())).into_response()
}

/// A token's bytes: the byte-level BPE alphabet (GPT-2's byte-to-character table) mapped back to bytes;
/// added tokens (outside that alphabet) as their UTF-8 text.
pub fn token_bytes(tok: &tokenizers::Tokenizer, id: u32) -> Vec<u8> {
    use std::sync::LazyLock;
    static UNICODE_TO_BYTE: LazyLock<std::collections::HashMap<char, u8>> = LazyLock::new(|| {
        let mut bs: Vec<u32> = (b'!' as u32..=b'~' as u32).chain(0xA1..=0xAC).chain(0xAE..=0xFF).collect();
        let mut cs = bs.clone();
        let mut n = 0;
        for b in 0..256u32 {
            if !bs.contains(&b) {
                bs.push(b);
                cs.push(256 + n);
                n += 1;
            }
        }
        bs.into_iter().zip(cs).map(|(b, c)| (char::from_u32(c).expect("table char"), b as u8)).collect()
    });
    let Some(s) = tok.id_to_token(id) else { return vec![] };
    s.chars().map(|c| UNICODE_TO_BYTE.get(&c).copied()).collect::<Option<Vec<u8>>>().unwrap_or_else(|| s.into_bytes())
}

/// `/tokenize`: `{content, add_special (false), with_pieces (false)}` -> `{tokens}`, ids, or with
/// pieces `{id, piece}` (the piece a string when its bytes are UTF-8, else the byte list). Special tokens written in
/// the text are parsed as such, as the server's own prompts are. A Qwen3.8 model's tokenizer keeps chat-template tags
/// as text (Strata's `parse_special=False`; the shared real-prompt probe counts generated tokens with it) and has no
/// special token to add (no BOS: Strata's tokenizer, `add_bos_token` false), so `add_special` changes nothing there.
pub async fn tokenize(State(st): State<Arc<AppState>>, body: axum::body::Bytes) -> Response {
    let Ok(v) = serde_json::from_slice::<serde_json::Value>(&body) else { return bad("invalid JSON") };
    let Some(content) = v.get("content").and_then(|c| c.as_str()) else { return bad("`content` (a string) is required") };
    let ids: Vec<u32> = match &st.qwen {
        Some(q) => match q.tok.encode(content, &[(0, content.len())]) {
            Ok(ids) => ids,
            Err(e) => return bad(&format!("tokenizer: {e}")),
        },
        None => {
            let add_special = v.get("add_special").and_then(|x| x.as_bool()).unwrap_or(false);
            let Ok(enc) = st.tok.encode(content, add_special) else { return bad("the tokenizer failed on this text") };
            enc.get_ids().to_vec()
        }
    };
    if v.get("with_pieces").and_then(|x| x.as_bool()).unwrap_or(false) {
        let toks: Vec<serde_json::Value> = ids
            .iter()
            .map(|&id| {
                let b = match &st.qwen {
                    Some(q) => q.tok.token_bytes(id).to_vec(),
                    None => token_bytes(&st.tok, id),
                };
                match String::from_utf8(b) {
                    Ok(s) => json!({"id": id, "piece": s}),
                    Err(e) => json!({"id": id, "piece": e.into_bytes()}),
                }
            })
            .collect();
        return axum::Json(json!({"tokens": toks})).into_response();
    }
    axum::Json(json!({"tokens": ids})).into_response()
}

/// `/detokenize`: `{tokens}` -> `{content}`, special tokens kept.
pub async fn detokenize(State(st): State<Arc<AppState>>, body: axum::body::Bytes) -> Response {
    let Ok(v) = serde_json::from_slice::<serde_json::Value>(&body) else { return bad("invalid JSON") };
    let Some(ids) = v.get("tokens").and_then(|t| t.as_array()).and_then(|a| a.iter().map(|x| x.as_u64().and_then(|n| u32::try_from(n).ok())).collect::<Option<Vec<u32>>>()) else {
        return bad("`tokens` (a list of token ids) is required");
    };
    match st.tok.decode(&ids, false) {
        Ok(content) => axum::Json(json!({"content": content})).into_response(),
        Err(e) => bad(&format!("cannot detokenize: {e}")),
    }
}

fn bad(msg: &str) -> Response {
    (axum::http::StatusCode::BAD_REQUEST, axum::Json(json!({"error": {"code": 400, "message": msg, "type": "invalid_request_error"}}))).into_response()
}
