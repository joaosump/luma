#![cfg(feature = "cuda")]
//! DeepSeek V4.1 mid-prompt checkpoints (LUMA_MID_CKPT, server/real.rs): a prompt resumed at a chunk end of another
//! prompt's prefill, where its own cold prefill cuts a chunk too, gets every value the cold prefill gets, byte for byte.
//! The prompts: B, DS_MC_PREFIX tokens then DS_MC_SUFFIX tokens of its own; A, the same prefix then DS_MC_SUFFIX other
//! tokens. The checkpoint is the last chunk end of the grid from token 0 (multiples of DS_MC_CHUNK) at or before the
//! prefix's end with at least the decoder cone after it in both prompts.
//! (a) `prefill_resumed_equals_cold`, on `GpuModel`, as `Real::generate` runs a prefill (one part, `take_pb_for`,
//! `prefill_step` chunk by chunk): B cold twice (the prefill must repeat itself for the rest to mean anything); A cold
//! with a mark taken at the checkpoint, as the server's mid-prompt checkpoint; that mark restored (A's rows past it left
//! in the caches, as in the server) and the rest of B prefilled from it: the last token's logits and the whole state
//! after (window rings, compressor states, counters, Engram history, every compressed and index-key row below the
//! counters: what the server parks) against cold B's, byte for byte.
//! (b) `serve_resumed_equals_cold`, on the server engine (`real_engine`, one slot, LUMA_PARK_SLOTS=0 and no disk tier,
//! so nothing but the live conversation's checkpoints is kept): B cold, then A (resumed at B's mid-prompt checkpoint),
//! then B again (resumed at a mid-prompt checkpoint of A's conversation): the same DS_MC_N greedy tokens as the cold B,
//! and the logits of every one of them byte for byte.
//! Both need chunks of a fixed size (LUMA_PF_CHUNK_ADAPT unset or 0).
//! (c) `any_chunks_resumed_equal_the_same_cuts`, on the server engine with chunks sized to each prompt (LUMA_PF_CHUNK_ADAPT
//! above DS_MC_CHUNK; DS_MC_IDS of 5.3 times as many tokens; the prompts' lengths follow it): a stopped prompt sent again, one
//! that changes partway, another prompt after a stopped one, resumed before where that one stopped, one after a stopped
//! prompt whose checkpoint was overwritten, and prompts around a chunk read in two parts (LUMA_PF_RUN_AHEAD): the tokens
//! reused, and tokens and logits byte for byte those of a run that cuts the same chunks.
//! The tests build a model each (each pins its own arena), so run them one at a time:
//!   LUMA_MODEL=... cargo test --release --features cuda --test gpu_ds_midckpt -- --ignored --nocapture --test-threads=1 prefill
//!   LUMA_MODEL=... cargo test --release --features cuda --test gpu_ds_midckpt -- --ignored --nocapture --test-threads=1 serve
//!   LUMA_MODEL=... cargo test --release --features cuda --test gpu_ds_midckpt -- --ignored --nocapture --test-threads=1 any
//! Env: LUMA_MODEL (the GGUF, required), LUMA_ENGRAM (the Engram directory), DS_MC_RANK (expert rank file), DS_MC_IDS
//! (a token-id file for the prefix and suffixes, comma or space separated; else pseudo-random ordinary tokens),
//! DS_MC_CHUNK (16384, the server's --chunk), DS_MC_PREFIX (2 chunks + 3000), DS_MC_SUFFIX (3000), DS_MC_CTX (131072),
//! DS_MC_GPU0_GB (-0.6), DS_MC_GPU1_GB (0), DS_MC_ARENA_GB (110), DS_MC_N (16), and the serving LUMA_* variables
//! (LUMA_LEND, LUMA_HYBRID_MAX, ...) as the server takes them.
use luma::gpumodel::{GpuModel, Placement};
use luma::model::Model;
use luma::server::engine::{Emit, GenParams};
use std::path::PathBuf;
use std::sync::Arc;

fn env<T: std::str::FromStr>(k: &str, d: T) -> T {
    std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d)
}

fn chunk() -> usize {
    env("DS_MC_CHUNK", 16384)
}

fn model() -> Model {
    let p = PathBuf::from(std::env::var("LUMA_MODEL").expect("LUMA_MODEL: the DeepSeek GGUF"));
    let e = std::env::var_os("LUMA_ENGRAM").map(PathBuf::from);
    Model::load(&p, e.as_deref()).unwrap()
}

/// B (prefix, then its suffix) and A (prefix, then another suffix)
fn prompts() -> (Vec<u32>, Vec<u32>) {
    let (pre, suf) = (env("DS_MC_PREFIX", 2 * chunk() + 3000), env("DS_MC_SUFFIX", 3000));
    let n = pre + 2 * suf;
    let src: Vec<u32> = match std::env::var("DS_MC_IDS") {
        Ok(f) => std::fs::read_to_string(&f).unwrap().split(|c: char| c == ',' || c.is_whitespace()).filter(|s| !s.is_empty()).map(|s| s.parse().unwrap()).collect(),
        Err(_) => {
            let mut s = 0x9e37_79b9_7f4a_7c15u64;
            (0..n)
                .map(|_| {
                    s ^= s << 13;
                    s ^= s >> 7;
                    s ^= s << 17;
                    100 + (s % 100_000) as u32
                })
                .collect()
        }
    };
    assert!(src.len() >= n, "DS_MC_IDS: {} tokens, need {n}", src.len());
    let b: Vec<u32> = src[..pre + suf].to_vec();
    let a: Vec<u32> = src[..pre].iter().chain(&src[pre + suf..n]).copied().collect();
    assert_ne!(a[pre], b[pre], "the suffixes differ at their first token");
    (b, a)
}

/// the checkpoint: the last multiple of the chunk at or before the prefix's end with a decoder cone after it in both
fn checkpoint(b: &[u32], a: &[u32], cone: usize) -> usize {
    let pre = b.iter().zip(a).take_while(|(x, y)| x == y).count();
    let m = (1..).map(|k| k * chunk()).take_while(|&p| p <= pre && p + cone <= b.len() && p + cone <= a.len()).last();
    m.expect("no chunk end inside the shared prefix: DS_MC_PREFIX must exceed DS_MC_CHUNK")
}

fn bytes<T: Copy>(x: &[T]) -> Vec<u8> {
    unsafe { std::slice::from_raw_parts(x.as_ptr() as *const u8, std::mem::size_of_val(x)) }.to_vec()
}

/// `toks[start..]` prefilled from the model's state at `start` the way `Real::generate` does it (one part): the last
/// token's logits, and a mark at `mark_at` when that is a chunk end before the last
fn prefill(gm: &mut GpuModel, toks: &[u32], start: usize, mark_at: Option<usize>) -> (Vec<f32>, Option<luma::gpumodel::Mark>) {
    assert_eq!(gm.pos, start);
    let n = toks.len() - start;
    let mut pb = gm.take_pb_for(n).unwrap();
    let (mut off, mut logits, mut mark) = (0, None, None);
    while off < n {
        (off, logits) = gm.prefill_step(&mut pb, &toks[start..], off).unwrap();
        if off < n && mark_at == Some(start + off) {
            mark = Some(gm.take_mark().unwrap());
        }
    }
    gm.pb = Some(pb);
    (logits.unwrap(), mark)
}

/// the whole state as the server parks it, by section
fn state(gm: &GpuModel) -> Vec<(&'static str, Vec<u8>)> {
    let s = gm.snapshot().unwrap();
    let p = gm.park_copy(&s).unwrap();
    let d = p.disk();
    let flat: Vec<(usize, usize)> = d.counters.to_vec();
    let counters: Vec<u64> = flat.iter().flat_map(|&(a, b)| [a as u64, b as u64]).collect();
    vec![
        ("rings", d.rings.to_vec()),
        ("compressor states", d.states.to_vec()),
        ("counters", bytes(&counters)),
        ("Engram history", bytes(d.engram)),
        ("compressed rows", d.comp.concat()),
        ("index-key rows", d.idx.concat()),
    ]
}

fn same(what: &str, l1: &[f32], s1: &[(&str, Vec<u8>)], l2: &[f32], s2: &[(&str, Vec<u8>)]) {
    let diff = l1.iter().zip(l2).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
    assert_eq!(diff, 0, "{what}: {diff} of {} last-token logits differ", l1.len());
    for ((name, a), (_, b)) in s1.iter().zip(s2) {
        let d = a.iter().zip(b).filter(|(x, y)| x != y).count();
        assert!(a.len() == b.len() && d == 0, "{what}: {name}: {} vs {} bytes, {d} differ", a.len(), b.len());
    }
    eprintln!("{what}: logits and state identical ({} state bytes)", s1.iter().map(|s| s.1.len()).sum::<usize>());
}

#[test]
#[ignore]
fn prefill_resumed_equals_cold() {
    let m = model();
    let pl = Placement {
        gpu0_gb: env("DS_MC_GPU0_GB", -0.6),
        gpu1_gb: env("DS_MC_GPU1_GB", 0.0),
        arena_gb: env("DS_MC_ARENA_GB", 110.0),
        prefill_chunk: chunk(),
        rank: std::env::var_os("DS_MC_RANK").map(PathBuf::from),
        slots: 1,
    };
    let mut gm = GpuModel::with_placement(&m, 0, env("DS_MC_CTX", 131072), pl).unwrap();
    let (b, a) = prompts();
    let at = checkpoint(&b, &a, gm.cone());
    eprintln!("B {} tokens, A {} tokens, sharing {}; checkpoint at {at}", b.len(), a.len(), b.iter().zip(&a).take_while(|(x, y)| x == y).count());
    gm.reset();
    let (lb, _) = prefill(&mut gm, &b, 0, None);
    let sb = state(&gm);
    gm.reset();
    let (lb2, _) = prefill(&mut gm, &b, 0, None);
    same("B cold twice", &lb, &sb, &lb2, &state(&gm));
    gm.reset();
    let (_, mark) = prefill(&mut gm, &a, 0, Some(at));
    let mark = mark.expect("A's prefill has a chunk end at the checkpoint");
    gm.restore_mark(&mark).unwrap();
    let (lr, _) = prefill(&mut gm, &b, at, None);
    same("B resumed at A's checkpoint vs B cold", &lb, &sb, &lr, &state(&gm));
}

/// the engine's output for one request: the prompt tokens reused, the tokens and the logits each was picked from. The
/// request stops before its chunk `stop` (0: never), `done` tokens in; `ends`: where its chunks but the last ended
#[derive(Default)]
struct Rec {
    reused: usize,
    toks: Vec<u32>,
    logits: Vec<Vec<f32>>,
    stop: usize,
    chunks: usize,
    done: usize,
    ends: Vec<usize>,
}

impl Emit for Rec {
    fn admitted(&mut self, cached: usize) {
        self.reused = cached;
    }
    fn prefill_chunk(&mut self, done: usize) -> bool {
        (self.chunks, self.done) = (self.chunks + 1, done);
        self.ends.push(done);
        self.chunks != self.stop
    }
    fn wants_logits(&self) -> bool {
        true
    }
    fn token(&mut self, tok: u32, raw: Option<&[f32]>) -> bool {
        self.toks.push(tok);
        self.logits.push(raw.expect("raw logits").to_vec());
        true
    }
}

/// the server engine, one slot, with nothing parked and no disk tier: only the live conversation's checkpoints carry over
fn serve_engine() -> Box<dyn luma::server::engine::Engine> {
    unsafe {
        std::env::set_var("LUMA_PARK_SLOTS", "0");
        std::env::remove_var("LUMA_KV_DISK_DIR");
        std::env::remove_var("LUMA_MID_CKPT");
    }
    let args = luma::server::real::RealEngineArgs {
        model: PathBuf::from(std::env::var("LUMA_MODEL").expect("LUMA_MODEL: the DeepSeek GGUF")),
        engram: std::env::var_os("LUMA_ENGRAM").map(PathBuf::from),
        ctx: env("DS_MC_CTX", 131072),
        chunk: chunk(),
        gpu0_gb: env("DS_MC_GPU0_GB", -0.6),
        gpu1_gb: env("DS_MC_GPU1_GB", 0.0),
        arena_gb: env("DS_MC_ARENA_GB", 110.0),
        rank: std::env::var_os("DS_MC_RANK").map(PathBuf::from),
        vision: None,
        turn_token: None,
        tokenizer: PathBuf::new(),
        slots: 1,
    };
    luma::server::real::real_engine(&args, &Arc::new(luma::server::metrics::Metrics::default())).unwrap()
}

/// one greedy request, stopped before its chunk `stop` (0: never)
fn request(e: &mut Box<dyn luma::server::engine::Engine>, t: &[u32], stop: usize) -> Rec {
    let p = GenParams {
        max_new: env("DS_MC_N", 16),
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
        qwen_images: Arc::new(vec![]),
        think_stop: None,
        text_stop: None,
        logprobs: None,
        progress: false,
    };
    let mut r = Rec { stop, ..Default::default() };
    e.generate(t, &p, &mut r).unwrap();
    assert_eq!(r.toks.is_empty(), stop > 0, "a stopped request gives no token, another one does");
    r
}

#[test]
#[ignore]
fn any_chunks_resumed_equal_the_same_cuts() {
    let mut e = serve_engine();
    let f = std::env::var("DS_MC_IDS").expect("DS_MC_IDS: token ids, 5.3 times the longest chunk");
    let src: Vec<u32> = std::fs::read_to_string(&f).unwrap().split(|c: char| c == ',' || c.is_whitespace()).filter(|s| !s.is_empty()).map(|s| s.parse().unwrap()).collect();
    // the prompts' length `n`: three chunks or more, whose ends are read off stopped runs below; the second half of the ids is
    // the text that replaces a prompt's own
    let longest: usize = env("LUMA_PF_CHUNK_ADAPT", 0);
    assert!(longest > chunk(), "chunks sized to the prompt need LUMA_PF_CHUNK_ADAPT above DS_MC_CHUNK");
    let n = longest * 13 / 5;
    assert!(src.len() >= 2 * n + 600, "DS_MC_IDS: {} tokens, need {}", src.len(), 2 * n + 600);
    let cat = |parts: &[std::ops::Range<usize>]| -> Vec<u32> { parts.iter().flat_map(|r| src[r.clone()].iter().copied()).collect() };
    // another conversation: nothing of the one before it is left
    let forget = |e: &mut Box<dyn luma::server::engine::Engine>| assert_eq!(request(e, &src[2 * n..2 * n + 600], 0).reused, 0);
    // (the first token's logits: decode after it runs on whatever experts the last requests left on the GPUs)
    let same = |what: &str, got: &Rec, want: &Rec| {
        let (x, y) = (&want.logits[0], &got.logits[0]);
        let d = (x.iter().zip(y).map(|(a, b)| ((a - b) as f64).powi(2)).sum::<f64>() / x.iter().map(|a| (*a as f64).powi(2)).sum::<f64>()).sqrt();
        eprintln!("{what}: reused {}, first logits off by {d:.4}, token {} (want {})", got.reused, got.toks[0], want.toks[0]);
        assert_eq!(x.iter().zip(y).filter(|(a, b)| a.to_bits() != b.to_bits()).count(), 0, "{what}: first logits differ");
    };
    let a = cat(&[0..n]);
    let cold_a = request(&mut e, &a, 0);
    assert_eq!(cold_a.reused, 0);
    forget(&mut e);
    let one = request(&mut e, &a, 1).done;
    // (1) stopped after two chunks, then sent again
    forget(&mut e);
    let two = request(&mut e, &a, 2).done;
    eprintln!("{n} tokens: chunks end at {one}, {two}, ..");
    assert!(0 < one && one < two && two < n);
    let again = request(&mut e, &a, 0);
    assert_eq!(again.reused, two, "the finished chunks are kept");
    same("stopped and sent again", &again, &cold_a);
    // (2) a document that changes in the last chunk: both prompts are as long, so cut alike
    let at = two + (n - two) / 2;
    let b = cat(&[0..at, n..2 * n - at]);
    forget(&mut e);
    let cold_b = request(&mut e, &b, 0);
    assert_eq!(cold_b.reused, 0);
    forget(&mut e);
    request(&mut e, &a, 0);
    let rb = request(&mut e, &b, 0);
    assert_eq!(rb.reused, two, "B resumes at the last chunk end of the shared part");
    same("changed partway", &rb, &cold_b);
    // (3) stopped after two chunks, then a prompt that leaves it inside the second one: from the first one's end, as after
    // the whole prompt
    let at = one + (two - one) / 2;
    let c = cat(&[0..at, n..2 * n - at]);
    forget(&mut e);
    request(&mut e, &a, 0);
    let want = request(&mut e, &c, 0);
    assert_eq!(want.reused, one);
    forget(&mut e);
    request(&mut e, &a, 2);
    let rc = request(&mut e, &c, 0);
    assert_eq!(rc.reused, one);
    same("another prompt after a stopped one", &rc, &want);
    // (4) p (an odd length: half a compressed pair waits at its end); p + x stopped after a chunk; p + y over the same positions;
    // z, which leaves p + y just past that chunk's end: from p + y's own last chunk end before that, or p, as without p + x
    let p = longest * 2 / 5 | 1;
    let (x, y) = (cat(&[0..p, n..n + 2 * longest]), cat(&[0..p, p + 100..p + 100 + longest * 8 / 5]));
    let mut after = |x: Option<&[u32]>, z: Option<&[u32]>| {
        forget(&mut e);
        request(&mut e, &src[..p], 0);
        let sx = x.map(|x| request(&mut e, x, 1).done);
        let ry = request(&mut e, &y, 0);
        let at = sx.unwrap_or(0) + 200;
        let z = z.map_or_else(|| y[..at].iter().chain(&src[n..n + longest / 2]).copied().collect(), <[u32]>::to_vec);
        let rz = request(&mut e, &z, 0);
        (sx, ry, z, rz)
    };
    let (sx, ry, z, rz) = after(Some(&x), None);
    let sx = sx.unwrap();
    assert!(sx > p && sx + 200 < y.len() && ry.reused <= p && !ry.ends.contains(&sx), "X stopped at {sx}, Y reused {}, its chunks end at {:?}", ry.reused, ry.ends);
    assert_eq!(rz.reused, ry.ends.iter().copied().filter(|&e| e < sx).max().unwrap_or(p), "X's checkpoint at {sx} is not Y's");
    let (_, _, _, want) = after(None, Some(&z));
    assert_eq!(want.reused, rz.reused);
    same("after an overwritten checkpoint", &rz, &want);
    // (5) the chunk that goes on from p is read in two parts (LUMA_PF_RUN_AHEAD): p + x again from that chunk's end, and p + w,
    // which leaves p + x inside the first part
    forget(&mut e);
    request(&mut e, &src[..p], 0);
    let whole = request(&mut e, &x, 0);
    assert_eq!(whole.reused, p);
    forget(&mut e);
    request(&mut e, &src[..p], 0);
    let first = request(&mut e, &x, 1).done;
    assert!(first >= p + 22_528, "a first chunk of {} rows is not read in two parts", first - p);
    let rx = request(&mut e, &x, 0);
    assert_eq!(rx.reused, first);
    same("resumed after a chunk in two parts", &rx, &whole);
    let w: Vec<u32> = x[..p + 10_000].iter().chain(&src[p + 100..p + 100 + longest]).copied().collect();
    forget(&mut e);
    request(&mut e, &src[..p], 0);
    let want = request(&mut e, &w, 0);
    forget(&mut e);
    request(&mut e, &src[..p], 0);
    request(&mut e, &x, 1);
    let rw = request(&mut e, &w, 0);
    assert_eq!((rw.reused, want.reused), (p, p));
    same("another prompt that leaves it in the first part", &rw, &want);
}

#[test]
#[ignore]
fn serve_resumed_equals_cold() {
    let mut e = serve_engine();
    let (b, a) = prompts();
    let run = |e: &mut Box<dyn luma::server::engine::Engine>, t: &[u32]| request(e, t, 0);
    let cold = run(&mut e, &b);
    assert_eq!(cold.reused, 0, "the first request starts cold");
    let ra = run(&mut e, &a);
    eprintln!("A reused {} tokens", ra.reused);
    assert!(ra.reused > 0 && ra.reused % chunk() == 0, "A resumes at B's mid-prompt checkpoint (reused {})", ra.reused);
    let again = run(&mut e, &b);
    eprintln!("B again reused {} tokens", again.reused);
    assert!(again.reused > 0 && again.reused % chunk() == 0, "B resumes at a mid-prompt checkpoint (reused {})", again.reused);
    assert_eq!(cold.toks, again.toks, "greedy tokens");
    for (i, (x, y)) in cold.logits.iter().zip(&again.logits).enumerate() {
        let d = x.iter().zip(y).filter(|(p, q)| p.to_bits() != q.to_bits()).count();
        assert_eq!(d, 0, "token {i}: {d} logits differ");
    }
    eprintln!("B resumed: the same {} tokens and logits as B cold", cold.toks.len());
}
