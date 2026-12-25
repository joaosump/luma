#![cfg(feature = "cuda")]
//! A follow-up turn's way to its first token (qwen/serve.rs, qwen/spec.rs, `QwenGpu::save_state`) against the old one.
//! (a) `save_state_side_equals_stream`, on `QwenGpu`: QWEN_TT_PREFIX tokens of long118k.ids prefilled to 6 tokens
//! before their end, the state saved, then a 6-token verify window (it reads the GDN states the copy reads), a second
//! window of 4 kept 2 (it folds the first's rows into those states, after the copy), a settle, the state saved again
//! and straight away a 600-token prefill (its first layer writes the states the copy reads): with every copy on the
//! stream (the old path) twice, and with the GDN states on the copy stream (`side`): both snapshots' bytes, both
//! windows' logits, the states after the settle and after the prefill, and the prefill's logits, byte for byte.
//! (b) `serve_first_token_paths_equal`, on the engine (`qwen_engine`: the MTP drafter, no tier, `<|im_start|>` as the
//! message boundary): a conversation of three turns, each the last one's prompt to its message boundary, QWEN_TT_STEP
//! more tokens and the generation prompt again (it resumes from the last turn's boundary snapshot, feeds those tokens on
//! the batched prefill, snapshots the new boundary, then verifies the generation prompt): the new paths, the cache
//! emptied, the old ones (QW_SNAP_ASYNC=0, QW_FIRST_EARLY=0, QW_FEED_HEAD=1), the cache emptied, the new ones again: the
//! same greedy replies and cache hits.
//! cargo test --release --features cuda --test gpu_qwen_ttft -- --ignored --nocapture --test-threads=1
//! Env: QWEN_TT_PREFIX (60000), QWEN_TT_STEP (500), QWEN_TT_CTX (131072), QWEN_TT_EXPERT_GB (15), QWEN_TT_N (48),
//! QW_CPU_THREADS (14), QW_LOAD_THREADS (8). Inputs: QWEN_DATA, QWEN_SHARED, QWEN_FIXTURES (tests/qwen_paths/mod.rs).
use luma::gguf::Gguf;
use luma::gpu::HostBuf;
use luma::qwen::gpu::prefill::LogitsMode;
use luma::qwen::gpu::{Opts, QwenGpu};
use luma::server::engine::{Emit, Engine, GenParams};
use luma::server::metrics::Metrics;
use std::io::Read;
use std::path::Path;
use std::sync::Arc;

mod qwen_paths;
use qwen_paths::{DATA, FIXTURES as W};

fn ids(p: &str) -> Vec<u32> {
    std::fs::read_to_string(p).unwrap().split(|c: char| c == ',' || c.is_whitespace()).filter(|s| !s.is_empty()).map(|s| s.parse().unwrap()).collect()
}

fn env<T: std::str::FromStr>(k: &str, d: T) -> T {
    std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d)
}

fn opts() -> Opts {
    Opts {
        max_ctx: env("QWEN_TT_CTX", 131072),
        kv_int8: true,
        expert_gb: env("QWEN_TT_EXPERT_GB", 15.0),
        profile: Some(qwen_paths::profile().into()),
        cpu_threads: env("QW_CPU_THREADS", 14),
        load_threads: env("QW_LOAD_THREADS", 8),
        ..Default::default()
    }
}

fn long() -> Vec<u32> {
    ids(&format!("{W}/prefill/long118k.ids"))
}

fn bytes(x: &[f32]) -> Vec<u8> {
    x.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn states(m: &QwenGpu) -> Vec<u8> {
    m.state_regions().iter().flat_map(|&(p, b)| m.g.download::<u8>(p, b).unwrap()).collect()
}

/// (a)'s sequence; `side`: the GDN states' copies on the copy stream. Its outputs, named.
fn sequence(m: &mut QwenGpu, long: &[u32], side: bool) -> Vec<(&'static str, Vec<u8>)> {
    let pre = env("QWEN_TT_PREFIX", 60000);
    assert!(long.len() >= pre + 700, "long118k.ids: {} tokens", long.len());
    let (b, v) = (pre - 6, m.c.vocab);
    let total: usize = m.state_regions().iter().map(|r| r.1).sum();
    let (mut s1, mut s2) = (HostBuf::new(total).unwrap(), HostBuf::new(total).unwrap());
    m.reset().unwrap();
    assert!(m.prefill(&long[..b], LogitsMode::None, &mut |_, _, _, _| Ok(())).unwrap().is_none());
    m.save_state(&mut s1.as_mut_slice::<u8>()[..total], side).unwrap();
    m.verify(&long[b..pre]).unwrap();
    m.commit(6).unwrap();
    let l1 = m.g.download::<f32>(m.logits_dev(), 6 * v).unwrap();
    m.verify(&long[pre..pre + 4]).unwrap();
    m.commit(2).unwrap();
    let l2 = m.g.download::<f32>(m.logits_dev(), 4 * v).unwrap();
    m.settle().unwrap();
    let st2 = states(m);
    m.save_state(&mut s2.as_mut_slice::<u8>()[..total], side).unwrap();
    let l3 = m.prefill(&long[pre + 2..pre + 602], LogitsMode::Last, &mut |_, _, _, _| Ok(())).unwrap().unwrap();
    let st3 = states(m);
    m.save_state_wait().unwrap();
    vec![
        ("snapshot at the boundary", s1.as_slice::<u8>()[..total].to_vec()),
        ("window 1 logits", bytes(&l1)),
        ("window 2 logits", bytes(&l2)),
        ("states after the settle", st2),
        ("snapshot after the settle", s2.as_slice::<u8>()[..total].to_vec()),
        ("prefill logits", bytes(&l3)),
        ("states after the prefill", st3),
    ]
}

fn same(name: &str, want: &[(&str, Vec<u8>)], got: &[(&str, Vec<u8>)]) -> bool {
    let mut ok = true;
    for ((n, a), (_, b)) in want.iter().zip(got) {
        let eq = a == b;
        ok &= eq;
        eprintln!("  {name}: {n} {} ({} bytes)", if eq { "equal" } else { "DIFFER" }, a.len());
    }
    ok
}

#[test]
#[ignore]
fn save_state_side_equals_stream() {
    let gg = Gguf::open(Path::new(&qwen_paths::gguf(1))).unwrap();
    let mut m = QwenGpu::new(&gg, 0, &opts(), false).unwrap();
    let long = long();
    let a = sequence(&mut m, &long, false);
    let b = sequence(&mut m, &long, false);
    assert!(same("stream twice", &a, &b), "the old path does not repeat itself");
    let c = sequence(&mut m, &long, true);
    assert!(same("copy stream vs stream", &a, &c), "the copy-stream snapshot path differs from the old one");
}

/// the engine's side of a request: its cache hit and its tokens
struct Collect {
    cached: usize,
    toks: Vec<u32>,
    n: usize,
}

impl Emit for Collect {
    fn admitted(&mut self, cached: usize) {
        self.cached = cached;
    }
    fn prefill_chunk(&mut self, _done: usize) -> bool {
        true
    }
    fn wants_logits(&self) -> bool {
        false
    }
    fn token(&mut self, tok: u32, _raw: Option<&[f32]>) -> bool {
        self.toks.push(tok);
        self.toks.len() < self.n
    }
}

fn greedy(n: usize) -> GenParams {
    GenParams {
        max_new: n,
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
    }
}

const SWITCHES: [(&str, &str); 3] = [("QW_SNAP_ASYNC", "0"), ("QW_FIRST_EARLY", "0"), ("QW_FEED_HEAD", "1")];

#[test]
#[ignore]
fn serve_first_token_paths_equal() {
    let n = env("QWEN_TT_N", 48);
    let tok = {
        let gz = std::fs::read(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/tokenizer-qwen38.json.gz")).unwrap();
        let mut json = vec![];
        flate2::read::GzDecoder::new(&gz[..]).read_to_end(&mut json).unwrap();
        luma::server::qwen::tokenizer::QwenTokenizer::from_hf(tokenizers::Tokenizer::from_bytes(json).unwrap()).unwrap()
    };
    let turn_start = tok.token_id("<|im_start|>").unwrap();
    let mtp = Some((format!("{DATA}/mtp/rt").into(), qwen_paths::draft_vocab().into()));
    let o = luma::qwen::serve::ServeOpts { gpu: opts(), snapshots: 16, park_bytes: 0, mtp, dflash: None, tier: None, turn_start: Some(turn_start), ple: None };
    let max_ctx = o.gpu.max_ctx;
    let metrics = Arc::new(Metrics::default());
    let mut e = luma::qwen::serve::qwen_engine(Path::new(&qwen_paths::gguf(1)), &o, &metrics).unwrap();
    // the turns, chat-shaped: a user message of the file's first QWEN_TT_PREFIX tokens, per turn one more user message of
    // QWEN_TT_STEP more of it, then the generation prompt (the last `<|im_start|>`: each turn's message boundary)
    let long = long();
    let (pre, step) = (env("QWEN_TT_PREFIX", 60000), env("QWEN_TT_STEP", 500));
    assert!(long.len() >= pre + 3 * step, "long118k.ids: {} tokens", long.len());
    let enc = |s: &str| tok.encode(s, &[]).unwrap();
    let (user, close, opening) = (enc("<|im_start|>user\n"), enc("<|im_end|>\n"), enc("<|im_start|>assistant\n<think>\n"));
    assert_eq!((user[0], opening[0]), (turn_start, turn_start));
    let turns: Vec<Vec<u32>> = (0..3)
        .map(|k| {
            let mut t = user.clone();
            t.extend_from_slice(&long[..pre]);
            for i in 0..k {
                t.extend_from_slice(&close);
                t.extend_from_slice(&user);
                t.extend_from_slice(&long[pre + i * step..pre + (i + 1) * step]);
            }
            t.extend_from_slice(&close);
            t.extend_from_slice(&opening);
            t
        })
        .collect();
    let pass = |e: &mut Box<dyn Engine>, name: &str| -> Vec<(usize, Vec<u32>)> {
        // a request the engine refuses empties its cache
        assert!(e.generate(&vec![0; max_ctx], &greedy(n), &mut Collect { cached: 0, toks: vec![], n }).is_err());
        turns
            .iter()
            .enumerate()
            .map(|(k, t)| {
                let mut c = Collect { cached: 0, toks: vec![], n };
                e.generate(t, &greedy(n), &mut c).unwrap();
                eprintln!("  {name} turn {k}: {} tokens, {} from the cache; reply {:?}", t.len(), c.cached, &c.toks[..c.toks.len().min(12)]);
                (c.cached, c.toks)
            })
            .collect()
    };
    let new1 = pass(&mut e, "new");
    for (k, v) in SWITCHES {
        unsafe { std::env::set_var(k, v) };
    }
    let old = pass(&mut e, "old");
    for (k, _) in SWITCHES {
        unsafe { std::env::remove_var(k) };
    }
    let new2 = pass(&mut e, "new again");
    assert!(new1[1].0 > 0 && new1[2].0 > new1[1].0, "the later turns resume from the last turn's boundary snapshot");
    assert_eq!(old, new1, "the old paths' replies or cache hits differ from the new ones'");
    assert_eq!(new2, new1, "the new paths do not repeat themselves");
}
