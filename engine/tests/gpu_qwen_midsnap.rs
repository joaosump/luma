#![cfg(feature = "cuda")]
//! Mid snapshots (qwen/serve.rs): a prompt resumed at a chunk end of another prompt's long-prompt prefill, the rest on
//! the forced long plan (`QwenGpu::force_long_prefill`), gets every value a cold prefill of it gets, byte for byte.
//! A cold feed's layout as the engine makes it (`QwenEngine::cold_first`): a first chunk of QW_PREFILL_FIRST_CHUNK
//! (16384; 0: off) tokens when QW_MID_SNAP_MIN (4096) or more follow it, then the plan's chunks; else the plan's chunks
//! from the start.
//! The prompts: B, the first QWEN_MS_PREFIX tokens of long118k.ids, then QWEN_MS_SUFFIX tokens of its end; A, the same
//! prefix, then its continuation, then the same last 8 tokens (both end like the file: a chat prompt's generation
//! prompt, so a server splits them at the same message boundaries).
//! (a) `prefill_resumed_equals_cold`, on `QwenGpu`: B prefilled cold without a first chunk (its chunks must start at
//! 0 and every plan chunk on: the layout before QW_PREFILL_FIRST_CHUNK), then cold on the engine's layout twice (the
//! prefill must repeat itself for the rest to mean anything, and its chunks must follow that layout); A prefilled cold
//! with the state regions copied at each of its chunk ends inside the prefix (16384 and 49152 by default), as the
//! server's mid snapshots; each state restored (A's rows past it left in the caches, as in the server) and B's rest
//! prefilled on the forced long plan: the last token's logits, the final residual rows of every chunk after the
//! snapshot and the state regions afterwards against cold B's, byte for byte. The same for B cut QWEN_MS_TAILS tokens
//! past each snapshot whose cold layout still ends a chunk there (tails the own buffers or verify windows would take
//! unforced: the unforced prefill's difference is reported, not checked).
//! (b) `serve_resumed_equals_cold`, on the engine (`qwen_engine`: no drafter, no tier, `<|im_start|>` as the message
//! boundary, no park arena): B cold (its long feeds' chunk ends against the layout above), then A (resumed from B's
//! last mid snapshot it shares; B's boundary snapshot loses its rows and is dropped), then B again (from that mid
//! snapshot): the same greedy reply. Then, the cache emptied, C (20 tokens past that snapshot, then B's last 8: a tail
//! verify windows would take unforced) cold, B cold again, C again (from B's mid snapshot on the forced long plan): the
//! same greedy replies. Then, the cache emptied, D (QWEN_MS_DTAIL tokens past B's mid snapshot before that one, then
//! B's last 8) cold, B again, D again (from that earlier snapshot): the same greedy replies.
//! (c) `serve_mid_snapshot_after_parking`, on the engine with a park arena: E (QWEN_MS_ETAIL tokens past B's last mid
//! snapshot, then B's last 8) cold; the cache emptied, B cold, then a 15-token prompt that differs from B at position
//! 0 (B's end snapshot parks all of B's rows, its mid snapshots share them: QW_PARK_SHARE), then E again: from B's mid
//! snapshot (its rows from the park arena), the same greedy reply.
//! cargo test --release --features cuda --test gpu_qwen_midsnap -- --ignored --nocapture --test-threads=1
//! (and again with QW_PREFILL_FIRST_CHUNK=0: the earlier layout, its chunk ends checked the same way)
//! Env: QWEN_MS_PREFIX (70000), QWEN_MS_SUFFIX (500), QWEN_MS_TAILS (comma list, 5000,1000,20), QWEN_MS_DTAIL (5000),
//! QWEN_MS_ETAIL (5000), QWEN_MS_PARK_GB (4), QWEN_MS_CTX (131072), QWEN_MS_EXPERT_GB (15), QWEN_MS_N (greedy tokens
//! compared in (b) and (c), 32), QW_CPU_THREADS (14), QW_LOAD_THREADS (8); the engine's QW_PREFILL_FIRST_CHUNK,
//! QW_MID_SNAP_MIN, QW_PREFILL_LEND_CHUNK, QW_PREFILL_LEND_MIN, QW_HEAD_SNAP are read as it reads them.
//! Inputs: QWEN_DATA, QWEN_SHARED, QWEN_FIXTURES (tests/qwen_paths/mod.rs).
use luma::gguf::Gguf;
use luma::qwen::gpu::prefill::{LogitsMode, first_chunk};
use luma::qwen::gpu::{Opts, QwenGpu};
use luma::server::engine::{Emit, Engine, GenParams};
use luma::server::metrics::Metrics;
use sha2::{Digest, Sha256};
use std::io::Read;
use std::path::Path;
use std::sync::Arc;

mod qwen_paths;
use qwen_paths::FIXTURES as W;

fn ids(p: &str) -> Vec<u32> {
    std::fs::read_to_string(p).unwrap().split(|c: char| c == ',' || c.is_whitespace()).filter(|s| !s.is_empty()).map(|s| s.parse().unwrap()).collect()
}

fn env<T: std::str::FromStr>(k: &str, d: T) -> T {
    std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d)
}

fn opts() -> Opts {
    Opts {
        max_ctx: env("QWEN_MS_CTX", 131072),
        kv_int8: true,
        expert_gb: env("QWEN_MS_EXPERT_GB", 15.0),
        profile: Some(qwen_paths::profile().into()),
        cpu_threads: env("QW_CPU_THREADS", 14),
        load_threads: env("QW_LOAD_THREADS", 8),
        ..Default::default()
    }
}

/// The engine's cold layout of a long-plan feed of `len` tokens in chunks of c (serve.rs `cold_first`): its first
/// chunk's tokens (c: none cut short)
fn first_of(len: usize, c: usize) -> usize {
    let (f, min) = (first_chunk(), env("QW_MID_SNAP_MIN", 4096));
    if f > 0 && f < c && len >= f + min { f } else { c }
}

/// the chunk ends of that layout strictly inside a feed of `len` tokens, as offsets
fn grid(len: usize, c: usize) -> Vec<usize> {
    (first_of(len, c)..len).step_by(c).collect()
}

/// B (the prefix, then the file's end) and A (the prefix, then its continuation and the file's last 8 tokens)
fn prompts() -> (Vec<u32>, Vec<u32>) {
    let long = ids(&format!("{W}/prefill/long118k.ids"));
    let (pre, suf, end) = (env("QWEN_MS_PREFIX", 70000), env("QWEN_MS_SUFFIX", 500), 8);
    assert!(suf > end && long.len() >= pre + 2 * suf + 1000, "long118k.ids: {} tokens", long.len());
    let b: Vec<u32> = long[..pre].iter().chain(&long[long.len() - suf..]).copied().collect();
    let a: Vec<u32> = long[..pre + suf - end].iter().chain(&long[long.len() - end..]).copied().collect();
    assert_ne!(a[pre..], b[pre..], "the suffixes differ");
    (b, a)
}

/// a prefill's outputs: the last token's logits, per chunk (its position) the digest of its final residual rows, the
/// state regions after
#[derive(Default)]
struct Out {
    logits: Vec<f32>,
    chunks: Vec<(usize, usize, Vec<u8>)>,
    states: Vec<Vec<u8>>,
}

fn bytes(x: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(x.as_ptr() as *const u8, x.len() * 4) }
}

/// `toks` prefilled at the model's position (the long plan forced or not; its first chunk cut at `first`, 0: not);
/// the state regions at each chunk end in `snap_at` into `snaps`
fn prefill(m: &mut QwenGpu, toks: &[u32], long: bool, first: usize, snap_at: &[usize], snaps: &mut Vec<(usize, Vec<Vec<u8>>)>) -> Out {
    let regions = m.state_regions();
    let w = m.c.hc * m.c.dim;
    let mut chunks = vec![];
    m.force_long_prefill(long);
    m.prefill_first_chunk(first);
    let lg = m
        .prefill(toks, LogitsMode::Last, &mut |g, rows, p0, n| {
            let r = g.download::<f32>(rows, n * w)?;
            chunks.push((p0, n, Sha256::digest(bytes(&r)).to_vec()));
            if snap_at.contains(&(p0 + n)) {
                snaps.push((p0 + n, regions.iter().map(|&(p, b)| g.download::<u8>(p, b)).collect::<anyhow::Result<_>>()?));
            }
            Ok(())
        })
        .unwrap()
        .unwrap();
    let states = regions.iter().map(|&(p, b)| m.g.download::<u8>(p, b).unwrap()).collect();
    Out { logits: lg, chunks, states }
}

/// `toks` prefilled from an empty sequence, its first chunk cut at `first` (0: not)
fn cold(m: &mut QwenGpu, toks: &[u32], first: usize) -> Out {
    m.reset().unwrap();
    prefill(m, toks, false, first, &[], &mut vec![])
}

/// the state of a mid snapshot back, as the server's restore: an empty sequence, the regions, the tokens
fn restore(m: &mut QwenGpu, snap: &[Vec<u8>], toks: &[u32]) {
    m.reset().unwrap();
    for (&(p, _), b) in m.state_regions().iter().zip(snap) {
        m.g.htod_sync(p, b).unwrap();
    }
    m.toks = toks.to_vec();
    m.pos = toks.len();
}

/// whether `got` equals `want` byte for byte from position `from` on (logits, the chunks there, the states); a line each
fn same(name: &str, want: &Out, got: &Out, from: usize) -> bool {
    let lg = bytes(&want.logits) == bytes(&got.logits);
    let mx = want.logits.iter().zip(&got.logits).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    let wc: Vec<_> = want.chunks.iter().filter(|c| c.0 >= from).collect();
    let gc: Vec<_> = got.chunks.iter().filter(|c| c.0 >= from).collect();
    let ch = wc == gc;
    let st = want.states == got.states;
    let nst = want.states.iter().zip(&got.states).filter(|(a, b)| a != b).count();
    eprintln!(
        "  {name}: logits {} (max |d| {mx:.3e}); chunks from {from} {} ({:?} vs {:?}); state regions {} ({nst} of {} differ)",
        if lg { "equal" } else { "DIFFER" },
        if ch { "equal" } else { "DIFFER" },
        wc.iter().map(|c| (c.0, c.1)).collect::<Vec<_>>(),
        gc.iter().map(|c| (c.0, c.1)).collect::<Vec<_>>(),
        if st { "equal" } else { "DIFFER" },
        want.states.len()
    );
    lg && ch && st
}

/// the chunk starts of a prefill from 0
fn starts(o: &Out) -> Vec<usize> {
    o.chunks.iter().map(|c| c.0).collect()
}

#[test]
#[ignore]
fn prefill_resumed_equals_cold() {
    let gg = Gguf::open(Path::new(&qwen_paths::gguf(1))).unwrap();
    let mut m = QwenGpu::new(&gg, 0, &opts(), false).unwrap();
    let (b, a) = prompts();
    let c = m.long_prefill_chunk(a.len(), false).unwrap().expect("the long-prompt plan (a store to lend from)");
    let (pre, min) = (env("QWEN_MS_PREFIX", 70000), env("QW_MID_SNAP_MIN", 4096));
    let fa = first_of(a.len(), c);
    // A's chunk ends that B shares and a server snapshots (QW_MID_SNAP_MIN or more before A's end)
    let snap_at: Vec<usize> = grid(a.len(), c).into_iter().filter(|&p| p <= pre && p + min <= a.len()).collect();
    assert!(!snap_at.is_empty(), "no chunk end of A inside the shared prefix");
    eprintln!("B {} tokens, A {} tokens, long-plan chunks of {c}, first chunk {fa}: mid snapshots at {snap_at:?}", b.len(), a.len());
    let mut ok = true;

    // the layout without a first chunk (QW_PREFILL_FIRST_CHUNK=0): chunks of c from 0, as before it
    let flat = cold(&mut m, &b, 0);
    let want_flat: Vec<usize> = (0..b.len()).step_by(c).collect();
    eprintln!("  B cold, no first chunk: chunks at {:?} (want {want_flat:?})", starts(&flat));
    ok &= starts(&flat) == want_flat;

    let fb = first_of(b.len(), c);
    let fb_set = if fb < c { fb } else { 0 };
    let want = cold(&mut m, &b, fb_set);
    let want_starts: Vec<usize> = std::iter::once(0).chain(grid(b.len(), c)).collect();
    eprintln!("  B cold, first chunk {fb}: chunks at {:?} (want {want_starts:?})", starts(&want));
    ok &= starts(&want) == want_starts;
    let again = cold(&mut m, &b, fb_set);
    ok &= same("cold B again", &want, &again, 0);

    // A with its mid snapshots; then B's rest from each, A's rows past it still in the caches. A snapshot holds the
    // state regions only: as in the server, the attention caches must hold the cold rows below it, so the full resumes
    // run first (below each snapshot: A's rows, which are B's, or the last resume's, checked equal to cold B's), and
    // each tail case prefills its cold reference before resuming (an unforced resume writes other rows past p)
    m.reset().unwrap();
    let mut snaps = vec![];
    prefill(&mut m, &a, false, if fa < c { fa } else { 0 }, &snap_at, &mut snaps);
    assert_eq!(snaps.iter().map(|s| s.0).collect::<Vec<_>>(), snap_at, "A's chunks did not end at every snapshot position");
    for (p, snap) in &snaps {
        let p = *p;
        assert!(grid(b.len(), c).contains(&p), "{p} is not a chunk end of cold B");
        restore(&mut m, snap, &b[..p]);
        let got = prefill(&mut m, &b[p..], true, 0, &[], &mut vec![]);
        ok &= same(&format!("B resumed at {p}"), &want, &got, p);
    }
    // short tails: the forced plan where the length alone would pick the own buffers (or verify windows in a server);
    // only where B cut there still ends a cold chunk at p (as the server's `mid_resume` checks)
    for (p, snap) in &snaps {
        let p = *p;
        for t in std::env::var("QWEN_MS_TAILS").unwrap_or_else(|_| "5000,1000,20".into()).split(',').filter_map(|s| s.trim().parse::<usize>().ok()) {
            if p + t >= b.len() {
                eprintln!("  B cut {t} past {p}: past B's end (skipped)");
                continue;
            }
            let bt = &b[..p + t];
            if !grid(bt.len(), c).contains(&p) {
                eprintln!("  B cut {t} past {p}: its cold layout ends no chunk at {p} (skipped)");
                continue;
            }
            let ft = first_of(bt.len(), c);
            let want = cold(&mut m, bt, if ft < c { ft } else { 0 });
            restore(&mut m, snap, &b[..p]);
            let got = prefill(&mut m, &bt[p..], true, 0, &[], &mut vec![]);
            ok &= same(&format!("B cut {t} past {p}, resumed (forced)"), &want, &got, p);
            restore(&mut m, snap, &b[..p]);
            let free = prefill(&mut m, &bt[p..], false, 0, &[], &mut vec![]);
            same(&format!("B cut {t} past {p}, resumed unforced (reported only)"), &want, &free, p);
        }
    }
    assert!(ok, "a layout or a resumed prefill differs");
}

/// the engine's side of a request: its cache hit, its tokens and its prefill's chunk ends
struct Collect {
    cached: usize,
    toks: Vec<u32>,
    ends: Vec<usize>,
    n: usize,
}

impl Emit for Collect {
    fn admitted(&mut self, cached: usize) {
        self.cached = cached;
    }
    fn prefill_chunk(&mut self, done: usize) -> bool {
        self.ends.push(done);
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

/// the chat template's message opener, `<|im_start|>`
fn turn_start() -> Option<u32> {
    let gz = std::fs::read(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/tokenizer-qwen38.json.gz")).unwrap();
    let mut json = vec![];
    flate2::read::GzDecoder::new(&gz[..]).read_to_end(&mut json).unwrap();
    let tok = luma::server::qwen::tokenizer::QwenTokenizer::from_hf(tokenizers::Tokenizer::from_bytes(json).unwrap()).unwrap();
    tok.token_id("<|im_start|>")
}

/// the engine (`qwen_engine`: no drafter, no tier, `<|im_start|>` as the message boundary) with a park arena of
/// `park_bytes`, and its context
fn engine(park_bytes: usize) -> (Box<dyn Engine>, usize) {
    let o = luma::qwen::serve::ServeOpts { gpu: opts(), snapshots: 16, park_bytes, mtp: None, dflash: None, tier: None, turn_start: turn_start(), ple: None };
    let max_ctx = o.gpu.max_ctx;
    let metrics = Arc::new(Metrics::default());
    (luma::qwen::serve::qwen_engine(Path::new(&qwen_paths::gguf(1)), &o, &metrics).unwrap(), max_ctx)
}

/// a greedy request of n tokens, logged
fn run(e: &mut Box<dyn Engine>, name: &str, toks: &[u32], n: usize) -> Collect {
    let mut c = Collect { cached: 0, toks: vec![], ends: vec![], n };
    e.generate(toks, &greedy(n), &mut c).unwrap();
    eprintln!("  {name}: {} tokens, {} from the cache; reply {:?}", toks.len(), c.cached, &c.toks[..c.toks.len().min(12)]);
    c
}

/// an empty cache: a request the engine refuses empties it
fn empty(e: &mut Box<dyn Engine>, max_ctx: usize) {
    assert!(e.generate(&vec![0; max_ctx], &greedy(1), &mut Collect { cached: 0, toks: vec![], ends: vec![], n: 1 }).is_err());
}

/// A prompt's cold feeds as the engine splits them (`QwenEngine::feeds`: its first message boundary after the first
/// message when that is QW_HEAD_SNAP's 2048 tokens or more in and before its last one, its last one; none for a
/// prompt without message boundaries), as [start, end) with the chunk ends of the long ones' layout (`grid`)
fn layout(p: &[u32]) -> Vec<(usize, usize, Vec<usize>)> {
    let ts = turn_start().expect("<|im_start|>");
    let last = p.iter().rposition(|&x| x == ts).filter(|&l| l > 0);
    let head = p.iter().skip(1).position(|&x| x == ts).map(|i| i + 1).filter(|&h| !std::env::var("QW_HEAD_SNAP").is_ok_and(|v| v == "0") && h >= 2048 && last.is_some_and(|l| h < l));
    let c = env("QW_PREFILL_LEND_CHUNK", 32768);
    let mut s0 = 0;
    let mut out = vec![];
    for s1 in head.into_iter().chain(last).chain([p.len()]) {
        let g = if s1 - s0 >= env("QW_PREFILL_LEND_MIN", 8192) { grid(s1 - s0, c).into_iter().map(|x| s0 + x).collect() } else { vec![] };
        out.push((s0, s1, g));
        s0 = s1;
    }
    out
}

/// the positions of a cold prompt's mid snapshots (its long feeds' chunk ends QW_MID_SNAP_MIN or more before its end;
/// all of them: up to three a prompt)
fn mids(p: &[u32]) -> Vec<usize> {
    let min = env("QW_MID_SNAP_MIN", 4096);
    layout(p).into_iter().flat_map(|f| f.2).filter(|&x| x + min <= p.len()).collect()
}

#[test]
#[ignore]
fn serve_resumed_equals_cold() {
    let n = env("QWEN_MS_N", 32);
    // no park arena: a resume that rewrites a snapshot's rows drops it, so a prompt's second request resumes from the mid
    // snapshot rather than its own boundary snapshot
    let (mut e, max_ctx) = engine(0);
    let (b, a) = prompts();
    let run = |e: &mut Box<dyn Engine>, name: &str, toks: &[u32]| run(e, name, toks, n);
    let empty = |e: &mut Box<dyn Engine>| empty(e, max_ctx);

    // B's cold chunk ends against the layout's
    let b1 = run(&mut e, "B cold", &b);
    for (s0, s1, want) in layout(&b).into_iter().filter(|f| !f.2.is_empty()) {
        let got: Vec<usize> = b1.ends.iter().copied().filter(|&p| p > s0 && p < s1).collect();
        eprintln!("  B cold, feed [{s0}, {s1}): chunk ends {got:?} (want {want:?})");
        assert_eq!(got, want, "B's cold chunk ends in [{s0}, {s1}) are not the layout's");
    }
    let grid_b = mids(&b);

    let a1 = run(&mut e, "A (from B's mid snapshot)", &a);
    let b2 = run(&mut e, "B again (from the mid snapshot)", &b);
    let mid = a1.cached;
    assert!(mid > 0 && b2.cached == mid, "A and B again resume from B's mid snapshot ({} and {} tokens from the cache)", a1.cached, b2.cached);
    assert!(grid_b.contains(&mid), "A resumed at {mid}, not at one of B's mid snapshots {grid_b:?}");
    assert_eq!(b1.toks, b2.toks, "B's greedy reply after the mid snapshot differs from the cold one");
    // C: 20 tokens past the mid snapshot, then B's last 8 (its message boundary there): a tail the verify windows would
    // take unforced. Cold first, then B again for the mid snapshot
    let cp: Vec<u32> = b[..mid + 20].iter().chain(&b[b.len() - 8..]).copied().collect();
    empty(&mut e);
    let c1 = run(&mut e, "C cold", &cp);
    let b3 = run(&mut e, "B cold again", &b);
    let c2 = run(&mut e, "C again (from B's mid snapshot)", &cp);
    assert_eq!(b1.toks, b3.toks, "B's cold replies differ");
    assert!(c1.cached < mid && c2.cached == mid, "C again resumes from B's mid snapshot ({} tokens from the cache)", c2.cached);
    assert_eq!(c1.toks, c2.toks, "C's greedy reply after the mid snapshot differs from the cold one");
    // D: QWEN_MS_DTAIL tokens past B's mid snapshot before `mid` (16384 into its feed on the default layout), then B's
    // last 8. Cold first, then B again, then D from that snapshot
    let Some(&early) = grid_b.iter().filter(|&&p| p < mid).max() else {
        eprintln!("  no mid snapshot of B before {mid}: D skipped");
        return;
    };
    let dp: Vec<u32> = b[..early + env("QWEN_MS_DTAIL", 5000)].iter().chain(&b[b.len() - 8..]).copied().collect();
    empty(&mut e);
    let d1 = run(&mut e, "D cold", &dp);
    let b4 = run(&mut e, "B again", &b);
    let d2 = run(&mut e, &format!("D again (from the mid snapshot at {early})"), &dp);
    assert_eq!(b1.toks, b4.toks, "B's replies differ");
    assert!(d1.cached < early && d2.cached == early, "D again resumes from the mid snapshot at {early} ({} tokens from the cache)", d2.cached);
    assert_eq!(d1.toks, d2.toks, "D's greedy reply after the mid snapshot differs from the cold one");
}

/// With a park arena: B cold (its mid snapshots, its end snapshot), then S, a short prompt unrelated to B (it differs
/// at position 0: B's end snapshot parks every row of B and its mid snapshots share them), then E, B's first mid
/// snapshot's worth past its last one (QWEN_MS_ETAIL tokens, then B's last 8), resumes from that one's shared
/// rows with the greedy reply of a cold E (read first, the cache emptied after).
#[test]
#[ignore]
fn serve_mid_snapshot_after_parking() {
    let n = env("QWEN_MS_N", 32);
    let (mut e, max_ctx) = engine((env("QWEN_MS_PARK_GB", 4.0) * 1e9) as usize);
    let (b, _) = prompts();
    let m = *mids(&b).last().expect("a mid snapshot of B");
    let ep: Vec<u32> = b[..m + env("QWEN_MS_ETAIL", 5000)].iter().chain(&b[b.len() - 8..]).copied().collect();
    let s0 = (1000..b.len() - 15).find(|&i| b[i] != b[0]).unwrap();
    let sp = &b[s0..s0 + 15];
    let e1 = run(&mut e, "E cold", &ep, n);
    empty(&mut e, max_ctx);
    run(&mut e, "B cold", &b, n);
    let s = run(&mut e, "S (unrelated: B's rows parked)", sp, n);
    assert_eq!(s.cached, 0, "S shares nothing with B");
    let e2 = run(&mut e, &format!("E again (from B's mid snapshot at {m}, its rows parked)"), &ep, n);
    assert!(e1.cached < m && e2.cached == m, "E again resumes from B's mid snapshot at {m} ({} tokens from the cache)", e2.cached);
    assert_eq!(e1.toks, e2.toks, "E's greedy reply after the parked mid snapshot differs from the cold one");
}
