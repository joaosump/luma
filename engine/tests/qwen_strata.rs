//! The Qwen3.8 family against Strata (the server it replaces), on the fixture tests/qwen_strata_reference.py wrote with
//! Strata's own code: the tokenizer's ids on a 584-string corpus, the rendered prompt and its ids for OpenAI chat
//! requests of many shapes, and the output parser's events (reasoning, content, streamed and whole tool calls) for
//! model outputs cut into deltas three ways. tests/data/tokenizer-qwen38.json.gz is the GGUF's tokenizer
//! (`write_tokenizer_fixture`).

use std::io::Read;
use std::sync::LazyLock;

use luma::server::qwen::Qwen;
use luma::server::qwen::parser::{Event, OutputParser};
use luma::server::qwen::tokenizer::QwenTokenizer;
use serde_json::{Value, json};

const DATA: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data");

fn gunzip(name: &str) -> Vec<u8> {
    let gz = std::fs::read(format!("{DATA}/{name}")).unwrap();
    let mut out = Vec::new();
    flate2::read::GzDecoder::new(&gz[..]).read_to_end(&mut out).unwrap();
    out
}

static QWEN: LazyLock<Qwen> = LazyLock::new(|| {
    let tok = tokenizers::Tokenizer::from_bytes(gunzip("tokenizer-qwen38.json.gz")).unwrap();
    let tpl = std::fs::read_to_string(format!("{DATA}/qwen38-chat_template.jinja")).unwrap();
    Qwen::new(QwenTokenizer::from_hf(tok).unwrap(), tpl).unwrap()
});

fn qwen() -> &'static Qwen {
    &QWEN
}

fn reference() -> Value {
    serde_json::from_slice(&gunzip("qwen38-strata-reference.json.gz")).unwrap()
}

#[test]
fn tokenizer_matches_strata() {
    let q = qwen();
    let r = reference();
    let corpus = r["corpus"].as_array().unwrap();
    assert!(corpus.len() >= 500);
    let mut bad = vec![];
    let mut n_ids = 0;
    for c in corpus {
        let text = c["text"].as_str().unwrap();
        let want: Vec<u32> = c["ids"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect();
        let got = q.tok.encode(text, &[]).unwrap();
        n_ids += want.len();
        if got != want {
            bad.push(format!("{:?}: strata {want:?}\n   ours {got:?}", text.chars().take(60).collect::<String>()));
        }
        assert_eq!(q.tok.decode(&got), text);
    }
    assert!(bad.is_empty(), "{} of {} strings differ:\n{}", bad.len(), corpus.len(), bad.join("\n"));
    eprintln!("tokenizer: {} strings, {n_ids} ids, identical to Strata", corpus.len());
}

/// One test for every request: the tool-order memory is process-wide, and the fixture's order matters to it.
#[test]
fn prompts_match_strata() {
    let q = qwen();
    let r = reference();
    let mut ok = 0;
    for e in r["requests"].as_array().unwrap() {
        let name = e["name"].as_str().unwrap();
        let req = e["request"].as_object().unwrap();
        let got = q.prepare(req);
        if let Some(err) = e.get("error") {
            assert!(got.is_err(), "{name}: Strata refused it ({err}), we did not");
            continue;
        }
        let p = got.unwrap_or_else(|b| panic!("{name}: refused: {}", b.0));
        let want_prompt = e["prompt"].as_str().unwrap();
        assert_eq!(p.prompt, want_prompt, "{name}: prompt differs");
        let want_ids: Vec<u32> = e["ids"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect();
        assert_eq!(p.ids, want_ids, "{name}: ids differ");
        assert_eq!(p.conv.kwargs.thinking(), e["thinking"].as_bool().unwrap(), "{name}: thinking");
        assert_eq!(p.force.as_deref(), e["force"].as_str(), "{name}: forced call");
        ok += 1;
    }
    assert!(ok >= 8);
    eprintln!("prompts: {ok} request shapes identical to Strata (text and ids)");
}

/// The stretch cache (`QwenTokenizer::set_stretch_cache`) gives the ids encoding without it gives: every corpus string
/// and rendered request prompt, cold and warm, the prompts as one growing conversation, and quoted literals (`plain`
/// spans), with a cache small enough to evict as it goes.
#[test]
fn stretch_cache_is_exact() {
    let r = reference();
    let tok = |cap: usize| {
        let mut t = QwenTokenizer::from_hf(tokenizers::Tokenizer::from_bytes(gunzip("tokenizer-qwen38.json.gz")).unwrap()).unwrap();
        t.set_stretch_cache(cap);
        t
    };
    let (plain, cached) = (tok(0), tok(64 << 10));
    let corpus = r["corpus"].as_array().unwrap().iter().map(|c| c["text"].as_str().unwrap());
    let prompts: Vec<&str> = r["requests"].as_array().unwrap().iter().filter_map(|e| e["prompt"].as_str()).collect();
    assert!(prompts.len() >= 8);
    let texts: Vec<&str> = corpus.chain(prompts.iter().copied()).collect();
    let mut n = 0;
    for _ in 0..2 {
        for t in &texts {
            assert_eq!(cached.encode(t, &[]).unwrap(), plain.encode(t, &[]).unwrap(), "{:?}", t.chars().take(60).collect::<String>());
            n += 1;
        }
    }
    let mut conv = String::new();
    for p in prompts.iter().chain(&prompts) {
        conv.push_str(p);
        assert_eq!(cached.encode(&conv, &[]).unwrap(), plain.encode(&conv, &[]).unwrap(), "a {}-byte conversation", conv.len());
        n += 1;
    }
    // a literal quoted inside a message: the stretch runs across it
    let body = prompts.iter().max_by_key(|p| p.len()).unwrap();
    for tag in ["<think>", "<|im_start|>", "<tool_call>"] {
        let text = format!("{body}{tag}{body}");
        let span = [(body.len(), body.len() + tag.len())];
        for _ in 0..2 {
            assert_eq!(cached.encode(&text, &span).unwrap(), plain.encode(&text, &span).unwrap(), "{tag} quoted");
            n += 1;
        }
        assert_ne!(plain.encode(&text, &span).unwrap(), plain.encode(&text, &[]).unwrap(), "{tag}: the span changes the ids");
    }
    eprintln!("stretch cache: {n} encodings identical to those without it");
}

/// The parser's events as the fixture records them: adjacent text of one kind merged, call ids numbered by appearance.
fn norm(events: Vec<Event>) -> Vec<Value> {
    let mut ids: Vec<String> = vec![];
    let mut out: Vec<Value> = vec![];
    for ev in events {
        let (kind, text) = match &ev {
            Event::Reasoning(t) => ("reasoning", t),
            Event::Content(t) => ("content", t),
            _ => ("", &String::new()),
        };
        if !kind.is_empty() {
            if text.is_empty() {
                continue;
            }
            match out.last_mut() {
                Some(last) if last["kind"] == kind => {
                    let joined = last["text"].as_str().unwrap().to_string() + text;
                    last["text"] = json!(joined);
                }
                _ => out.push(json!({"kind": kind, "text": text})),
            }
            continue;
        }
        let pos = |ids: &Vec<String>, id: &str| ids.iter().position(|x| x == id).map_or(Value::Null, |i| json!(i));
        out.push(match ev {
            Event::ToolStart { id, name } => {
                if !ids.contains(&id) {
                    ids.push(id.clone());
                }
                json!({"kind": "tool_start", "name": name, "call": pos(&ids, &id)})
            }
            Event::ToolArgs { id, text } => json!({"kind": "tool_args", "text": text, "call": pos(&ids, &id)}),
            Event::ToolCall(c) => json!({"kind": "tool_call", "name": c.name, "arguments": c.arguments, "call": pos(&ids, &c.id)}),
            _ => unreachable!(),
        });
    }
    out
}

#[test]
fn parser_matches_strata() {
    let r = reference();
    let cases = r["parser"].as_array().unwrap();
    let mut bad = vec![];
    for c in cases {
        let name = c["name"].as_str().unwrap();
        let tools: Vec<Value> = c["tools"].as_array().unwrap().clone();
        let mut p = OutputParser::new(c["thinking"].as_bool().unwrap(), Some(&tools), true, false);
        let mut evs = vec![];
        for d in c["deltas"].as_array().unwrap() {
            evs.extend(p.feed(d.as_str().unwrap()));
        }
        evs.extend(p.finish(c["finish"] == "stop"));
        let got = norm(evs);
        if got != *c["events"].as_array().unwrap() || p.unread as u64 != c["unread"].as_u64().unwrap() {
            bad.push(format!("{name}:\n  strata {}\n  ours   {}", Value::Array(c["events"].as_array().unwrap().clone()), Value::Array(got)));
        }
    }
    assert!(bad.is_empty(), "{} of {} parser cases differ:\n{}", bad.len(), cases.len(), bad.join("\n"));
    eprintln!("parser: {} cases identical to Strata", cases.len());
}

/// QWEN38_GGUF=<first shard> cargo test --release --test qwen_strata -- --ignored: (re)write the tokenizer fixture from
/// the GGUF, and check the GGUF's chat template is the fixture's.
#[test]
#[ignore]
fn write_tokenizer_fixture() {
    let gguf = std::env::var("QWEN38_GGUF").expect("QWEN38_GGUF");
    let q = Qwen::from_gguf(std::path::Path::new(&gguf), None).unwrap();
    let tpl = std::fs::read_to_string(format!("{DATA}/qwen38-chat_template.jinja")).unwrap();
    assert_eq!(q.template.source, tpl, "the GGUF's chat template is not the fixture's");
    let json = q.tok.hf.to_string(false).unwrap();
    let mut gz = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::best());
    std::io::Write::write_all(&mut gz, json.as_bytes()).unwrap();
    std::fs::write(format!("{DATA}/tokenizer-qwen38.json.gz"), gz.finish().unwrap()).unwrap();
    // the fixture reads back to the same tokenizer
    let back = QwenTokenizer::from_hf(tokenizers::Tokenizer::from_bytes(json.as_bytes()).unwrap()).unwrap();
    assert_eq!(back.controls, q.tok.controls);
    for c in reference()["corpus"].as_array().unwrap() {
        let t = c["text"].as_str().unwrap();
        assert_eq!(back.encode(t, &[]).unwrap(), q.tok.encode(t, &[]).unwrap());
    }
}
