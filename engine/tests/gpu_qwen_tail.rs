#![cfg(feature = "cuda")]
//! A resumed prompt's tail (a conversation's next turn, a reply's continuation): the time to feed the next k tokens
//! after a long context by verify windows (spec.rs `prompt`'s path for short tails) and by the batched prefill (with
//! its CPU share, QW_PREFILL_CPU, per case), the drafter's cells included as `prompt` makes them, and each path's last
//! logits against the windows' (KL). One process: the context (QWEN_TAIL_PROMPT ids, its first QWEN_TAIL_DEPTH tokens)
//! prefilled once, its recurrent state kept in host memory; per tail length and case the state is put back and the
//! prompt's next k tokens fed (the attention cells past the depth are rewritten each time).
//! cargo test --release --features cuda --test gpu_qwen_tail -- --ignored --nocapture
//! Env: QWEN_TAIL_PROMPT (prefill/long118k.ids), QWEN_TAIL_DEPTH (60000), QWEN_TAIL_K (comma list: 19,32,64,128,256,
//! 512,1024,2048), QWEN_TAIL_CASES (`|`-separated cases of `,`-separated VAR=value, set for the case: default
//! "QW_PREFILL_CPU=0|QW_PREFILL_CPU=0.5|QW_PREFILL_CPU=0.75"), QWEN_TAIL_CTX (262144), QWEN_TAIL_EXPERT_GB (12.36: the
//! server's at 262,144 cells), QWEN_TAIL_REPS (2: the last rep's time is reported), QWEN_TAIL_NOCELLS=1 (a case
//! variable: the batched prefill without the drafter's cells), QWEN_TAIL_REBUILD=1 (a case variable: the prefill's own
//! buffers made again for the case, so QW_PREFILL_SUB / QW_PREFILL_RING_MB apply), QWEN_TAIL_WIN_MAX (4096: longer tails skip the windows
//! and their KL is against the first case), QWEN_TAIL_PROF (comma list of tails whose first case's
//! prefill is profiled after the table: Stats::report), QW_CPU_THREADS (14), QW_LOAD_THREADS (8). Inputs: QWEN_DATA,
//! QWEN_SHARED, QWEN_FIXTURES (tests/qwen_paths/mod.rs).
use luma::gguf::Gguf;
use luma::gpu::Gpu;
use luma::qwen::gpu::prefill::LogitsMode;
use luma::qwen::gpu::{Opts, QwenGpu};
use luma::qwen_mtp::{DEFAULT_WINDOW, DraftVocab, QwenMtp};
use std::path::Path;
use std::time::Instant;

mod qwen_paths;
use qwen_paths::{DATA as M, FIXTURES as W};

fn env<T: std::str::FromStr>(k: &str, d: T) -> T {
    std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d)
}

fn kl(p: &[f32], q: &[f32]) -> f64 {
    let ls = |x: &[f32]| {
        let m = x.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b)) as f64;
        let s: f64 = x.iter().map(|&v| (v as f64 - m).exp()).sum();
        x.iter().map(|&v| v as f64 - m - s.ln()).collect::<Vec<f64>>()
    };
    let (lp, lq) = (ls(p), ls(q));
    lp.iter().zip(&lq).map(|(a, b)| a.exp() * (a - b)).sum()
}

/// the context's state at `depth` back in place (an empty sequence, then the recurrent state and the tokens)
fn put_back(m: &mut QwenGpu, host: &[u8], toks: &[u32]) {
    m.reset().unwrap();
    let mut o = 0;
    for (ptr, n) in m.state_regions() {
        m.g.htod(ptr, &host[o..o + n]).unwrap();
        o += n;
    }
    m.g.sync().unwrap();
    m.toks = toks.to_vec();
    m.pos = toks.len();
}

/// ctx[pos..] through verify windows of up to 8 rows, the drafter's cells for every fed position but the last
/// (spec.rs `prompt`); the last row's logits
fn windows(m: &mut QwenGpu, mtp: &mut QwenMtp, ctx: &[u32]) -> Vec<f32> {
    let (v, mut p0, mut last) = (m.c.vocab, m.pos, 0);
    while p0 < ctx.len() {
        let n = 8.min(ctx.len() - p0);
        m.verify(&ctx[p0..p0 + n]).unwrap();
        m.commit(n).unwrap();
        let cells = if p0 + n == ctx.len() { n - 1 } else { n };
        if cells > 0 {
            mtp.prefill(&m.g, m.final_res(), &ctx[p0 + 1..p0 + 1 + cells], p0).unwrap();
        }
        last = n - 1;
        p0 += n;
    }
    m.g.download::<f32>(m.logits_dev() + (last * v * 4) as u64, v).unwrap()
}

/// ctx[pos..] through the batched prefill, the drafter's cells per chunk as `prompt` makes them (those its window
/// reaches from the end; none with QWEN_TAIL_NOCELLS=1); the last logits
fn batched(m: &mut QwenGpu, mtp: &mut QwenMtp, ctx: &[u32]) -> Vec<f32> {
    let start = m.pos;
    let (lo, on) = (ctx.len().saturating_sub(mtp.window()), std::env::var("QWEN_TAIL_NOCELLS").map_or(true, |v| v != "1"));
    let mut cells_of = |g: &Gpu, rows: u64, p0: usize, n: usize| -> anyhow::Result<()> {
        let cells = if p0 + n == ctx.len() { n - 1 } else { n };
        let s = lo.saturating_sub(p0).min(cells);
        if on && s < cells {
            mtp.prefill(g, rows + (s * luma::qwen_mtp::HCD * 4) as u64, &ctx[p0 + s + 1..p0 + 1 + cells], p0 + s)?;
        }
        Ok(())
    };
    m.prefill(&ctx[start..], LogitsMode::Last, &mut cells_of).unwrap().expect("the last row's logits")
}

#[test]
#[ignore]
fn tail_cost() {
    let path = std::env::var("QWEN_TAIL_PROMPT").unwrap_or_else(|_| format!("{W}/prefill/long118k.ids"));
    let full: Vec<u32> = std::fs::read_to_string(&path).unwrap().split(|c: char| c == ',' || c.is_whitespace()).filter(|s| !s.is_empty()).map(|s| s.parse().unwrap()).collect();
    let depth: usize = env("QWEN_TAIL_DEPTH", 60000);
    let ks: Vec<usize> = std::env::var("QWEN_TAIL_K").unwrap_or_else(|_| "19,32,64,128,256,512,1024,2048".into()).split(',').map(|s| s.parse().unwrap()).collect();
    let kmax = *ks.iter().max().unwrap();
    assert!(depth + kmax <= full.len(), "the prompt has {} tokens: depth {depth} + {kmax} do not fit", full.len());
    let cases: Vec<Vec<(String, String)>> = std::env::var("QWEN_TAIL_CASES")
        .unwrap_or_else(|_| "QW_PREFILL_CPU=0|QW_PREFILL_CPU=0.5|QW_PREFILL_CPU=0.75".into())
        .split('|')
        .map(|c| c.split(',').filter(|s| !s.is_empty()).map(|kv| kv.split_once('=').map(|(a, b)| (a.to_string(), b.to_string())).unwrap()).collect())
        .collect();
    let reps: usize = env("QWEN_TAIL_REPS", 2);
    let win_max: usize = env("QWEN_TAIL_WIN_MAX", 4096);
    let gg = Gguf::open(Path::new(&qwen_paths::gguf(1))).unwrap();
    let opts = Opts {
        max_ctx: env("QWEN_TAIL_CTX", 262144),
        kv_int8: true,
        expert_gb: env("QWEN_TAIL_EXPERT_GB", 12.36),
        profile: Some(qwen_paths::profile().into()),
        cpu_threads: env("QW_CPU_THREADS", 14),
        load_threads: env("QW_LOAD_THREADS", 8),
        ..Default::default()
    };
    let mut m = QwenGpu::new(&gg, 0, &opts, false).unwrap();
    let vocab = DraftVocab::load(Path::new(&qwen_paths::draft_vocab())).unwrap();
    let mut mtp = QwenMtp::load(&m.g, Path::new(&format!("{M}/mtp/rt")), &gg, vocab, DEFAULT_WINDOW).unwrap();
    let t0 = Instant::now();
    if depth > 0 {
        m.prefill(&full[..depth], LogitsMode::None, &mut |g, rows, p0, n| mtp.prefill(g, rows, &full[p0 + 1..p0 + 1 + n], p0)).unwrap();
    }
    m.settle().unwrap();
    m.g.sync().unwrap();
    let bytes: usize = m.state_regions().iter().map(|r| r.1).sum();
    let mut host = vec![0u8; bytes];
    let mut o = 0;
    for (ptr, n) in m.state_regions() {
        m.g.dtoh(&mut host[o..o + n], ptr).unwrap();
        o += n;
    }
    m.g.sync().unwrap();
    eprintln!(
        "context {path}: {depth} tokens prefilled in {:.1} s; {} cells, int8 KV, {} GiB experts, {} CPU threads; tails {ks:?}, {reps} reps each",
        t0.elapsed().as_secs_f64(),
        opts.max_ctx,
        opts.expert_gb,
        opts.cpu_threads
    );
    let label = |c: &[(String, String)]| c.iter().map(|(a, b)| format!("{a}={b}")).collect::<Vec<_>>().join(",");
    eprintln!("| tail | windows ms | {} |", cases.iter().map(|c| format!("prefill {} ms (KL)", label(c))).collect::<Vec<_>>().join(" | "));
    for &k in &ks {
        let ctx = &full[..depth + k];
        let mut row = vec![];
        let mut want = vec![];
        for _ in 0..if k <= win_max { reps } else { 0 } {
            put_back(&mut m, &host, &full[..depth]);
            let t = Instant::now();
            want = windows(&mut m, &mut mtp, ctx);
            row.push(t.elapsed().as_secs_f64() * 1e3);
        }
        let mut cells = vec![row.last().map_or("-".into(), |ms| format!("{ms:.0}"))];
        for c in &cases {
            let saved: Vec<(String, Option<String>)> = c.iter().map(|(a, _)| (a.clone(), std::env::var(a).ok())).collect();
            for (a, b) in c {
                unsafe { std::env::set_var(a, b) };
            }
            // a case's own buffer sizes: made again now (and after it, for the next case's defaults)
            let rebuild = c.iter().any(|(a, b)| a == "QWEN_TAIL_REBUILD" && b == "1");
            if rebuild {
                m.prefill_release().unwrap();
            }
            let (mut ms, mut lg) = (0.0, vec![]);
            for _ in 0..reps {
                put_back(&mut m, &host, &full[..depth]);
                let t = Instant::now();
                lg = batched(&mut m, &mut mtp, ctx);
                ms = t.elapsed().as_secs_f64() * 1e3;
            }
            if want.is_empty() {
                want = lg.clone();
            }
            cells.push(format!("{ms:.0} ({:.4})", kl(&want, &lg)));
            for (a, b) in saved {
                match b {
                    Some(v) => unsafe { std::env::set_var(&a, v) },
                    None => unsafe { std::env::remove_var(&a) },
                }
            }
            if rebuild {
                m.prefill_release().unwrap();
            }
        }
        eprintln!("| {k} | {} |", cells.join(" | "));
    }
    let profs: Vec<usize> = std::env::var("QWEN_TAIL_PROF").unwrap_or_default().split(',').filter(|s| !s.is_empty()).map(|s| s.parse().unwrap()).collect();
    for k in profs {
        let saved: Vec<(String, Option<String>)> = cases[0].iter().map(|(a, _)| (a.clone(), std::env::var(a).ok())).collect();
        for (a, b) in &cases[0] {
            unsafe { std::env::set_var(a, b) };
        }
        put_back(&mut m, &host, &full[..depth]);
        batched(&mut m, &mut mtp, &full[..depth + k]);
        put_back(&mut m, &host, &full[..depth]);
        let pf = m.prefill_buffers_mut().expect("prefill buffers");
        pf.set_prof(true);
        pf.stats = Default::default();
        let t = Instant::now();
        batched(&mut m, &mut mtp, &full[..depth + k]);
        let ms = t.elapsed().as_secs_f64() * 1e3;
        let rep = m.prefill_stats().map(|s| s.report()).unwrap_or_default();
        eprintln!("profile: a {k}-token tail after {depth} ({}): {ms:.0} ms wall\n{rep}", label(&cases[0]));
        if let Some(pf) = m.prefill_buffers_mut() {
            pf.set_prof(false);
        }
        for (a, b) in saved {
            match b {
                Some(v) => unsafe { std::env::set_var(&a, v) },
                None => unsafe { std::env::remove_var(&a) },
            }
        }
    }
}
