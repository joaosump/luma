#![cfg(feature = "cuda")]
//! Batched prefill (qwen/prefill.rs) on the real model, one process.
//! (a) Correctness on the 209-token oracle prompt against token-by-token step(): logits of every prompt row (KL,
//! argmax), against the FP32 llama.cpp oracle's logits (prefill vs step(), all positions), GDN / PLE states, and decode
//! after the prefill (free-running greedy tokens, and teacher-forced on step()'s greedy tokens: argmax agreement and
//! KL), for one chunk, chunks of 50 (positions off the QSA blocks) and a split prompt (101 + 108: a prefill at pos > 0),
//! and the long-prompt path (buffers in borrowed expert-store slots, refilled after: its last row vs the 1-chunk one and
//! step()'s decode after it on the refilled store); Strata's batched prefill on the same prompt through this engine's
//! head (reported); then (q) the quality gate (`quality_set`: real prompts, every position's KL against the FP32
//! oracle, each case not statistically worse than Strata v0.2.12's prefill of the same prompts) and speculative
//! decoding (spec.rs) over a batched prompt. (b) Prefill timing at 3,845 tokens and on the long realprompt prompt, with
//! the per-stage breakdown.
//! cargo test --release --features cuda --test gpu_qwen_prefill -- --ignored --nocapture
//! Env: QWEN_PF_CTX (max context, 131072), QWEN_PF_KV8 (int8 KV, 1), QWEN_PF_EXPERT_GB (15), QWEN_PF_CHUNKS (comma
//! list of chunk sizes for the timings, 4096), QWEN_PF_LONG (ids file of the long prompt; "" skips it), QWEN_PF_N
//! (decode tokens compared, 32), QWEN_PF_SPEC (0 skips the speculative check), QWEN_PF_DEBUG=1 (also writes
//! qwen_oracle_cmp.py dumps of step() and of the prefill to prefill/cmp-step, prefill/cmp-pf; no timings),
//! QWEN_PF_TIMING_ONLY=1 (skips (a): kernel profiling runs), QWEN_PF_TIMING (0 skips (b)), QWEN_PF_KL_SMOKE (the
//! 209-position FP32-oracle KL smoke bound per prompt split, 0.008), QWEN_PF_GATE (0 skips (q)), QWEN_PF_GATE_SET /
//! QWEN_PF_GATE_OUT (see `quality_set`), QWEN_PF_STRATA209 (Strata's 209-token prefill residual), QW_CPU_THREADS (14),
//! QW_LOAD_THREADS (8). Inputs: QWEN_DATA, QWEN_SHARED, QWEN_FIXTURES (tests/qwen_paths/mod.rs).
//! Variants in one process: QWEN_PF_QENVS (the four prompt splits of (a) once per case) and QWEN_PF_ENVS ((b) once per
//! case and chunk size): cases separated by `|`, each a comma list of K=V settings for the engine's QW_* knobs (e.g.
//! "QW_PREFILL_AQ=00|QW_PREFILL_AQ=02,QW_PREFILL_I8=a"), set for the case and restored after.
use luma::gguf::Gguf;
use luma::qwen::gpu::prefill::{LogitsMode, Stats};
use luma::qwen::gpu::{Opts, QwenGpu};
use std::path::Path;
use std::time::Instant;

mod qwen_paths;
use qwen_paths::{DATA as M, FIXTURES as W};

fn ids(p: &str) -> Vec<u32> {
    std::fs::read_to_string(p).unwrap().split(|c: char| c == ',' || c.is_whitespace()).filter(|s| !s.is_empty()).map(|s| s.parse().unwrap()).collect()
}

fn env<T: std::str::FromStr>(k: &str, d: T) -> T {
    std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d)
}

/// `|`-separated cases of comma-separated K=V settings (unset or empty: one case of none)
fn env_cases(k: &str) -> Vec<Vec<(String, String)>> {
    match std::env::var(k) {
        Ok(s) if !s.trim().is_empty() => s.split('|').map(|c| c.split(',').filter_map(|kv| kv.split_once('=')).map(|(a, b)| (a.trim().to_string(), b.trim().to_string())).collect()).collect(),
        _ => vec![vec![]],
    }
}

fn case_label(case: &[(String, String)]) -> String {
    if case.is_empty() { "as set".into() } else { case.iter().map(|(k, v)| format!("{k}={v}")).collect::<Vec<_>>().join(",") }
}

/// set a case's variables; returns their previous values (for `restore_env`)
fn set_env(case: &[(String, String)]) -> Vec<(String, Option<String>)> {
    case.iter()
        .map(|(k, v)| {
            let old = std::env::var(k).ok();
            unsafe { std::env::set_var(k, v) };
            (k.clone(), old)
        })
        .collect()
}

fn restore_env(saved: Vec<(String, Option<String>)>) {
    for (k, old) in saved.into_iter().rev() {
        match old {
            Some(v) => unsafe { std::env::set_var(&k, v) },
            None => unsafe { std::env::remove_var(&k) },
        }
    }
}

fn log_softmax(x: &[f32]) -> Vec<f64> {
    let m = x.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b)) as f64;
    let s: f64 = x.iter().map(|&v| (v as f64 - m).exp()).sum();
    let l = s.ln();
    x.iter().map(|&v| v as f64 - m - l).collect()
}

/// KL(p || q) over the vocabulary (natural log)
fn kl(p: &[f32], q: &[f32]) -> f64 {
    let (lp, lq) = (log_softmax(p), log_softmax(q));
    lp.iter().zip(&lq).map(|(a, b)| a.exp() * (a - b)).sum()
}

fn argmax(x: &[f32]) -> u32 {
    x.iter().enumerate().fold((0, f32::NEG_INFINITY), |a, (i, &v)| if v > a.1 { (i, v) } else { a }).0 as u32
}

/// probabilities of the two most likely tokens
fn top2(x: &[f32]) -> (f64, f64) {
    let l = log_softmax(x);
    let mut p: Vec<f64> = l.iter().map(|v| v.exp()).collect();
    p.sort_by(|a, b| b.total_cmp(a));
    (p[0], p[1])
}

/// rows of `want` / `got` ([rows][v]): (mean KL, max KL, argmax agreement)
fn rows_cmp(want: &[f32], got: &[f32], v: usize) -> (f64, f64, f64) {
    let n = want.len() / v;
    let (mut s, mut mx, mut ag) = (0f64, 0f64, 0usize);
    for r in 0..n {
        let (a, b) = (&want[r * v..(r + 1) * v], &got[r * v..(r + 1) * v]);
        let k = kl(a, b);
        s += k;
        mx = mx.max(k);
        ag += (argmax(a) == argmax(b)) as usize;
    }
    (s / n as f64, mx, ag as f64 / n as f64)
}

/// per-row (KL(want || got), argmax equal) of [rows][v] slices, rows spread over threads
fn kl_rows(want: &[f32], got: &[f32], v: usize) -> Vec<(f64, bool)> {
    let n = got.len() / v;
    let per = n.div_ceil(std::thread::available_parallelism().map_or(8, |x| x.get()).min(16)).max(1);
    let mut out = vec![(0f64, false); n];
    std::thread::scope(|s| {
        for (ci, o) in out.chunks_mut(per).enumerate() {
            s.spawn(move || {
                for (i, x) in o.iter_mut().enumerate() {
                    let r = ci * per + i;
                    let (a, b) = (&want[r * v..(r + 1) * v], &got[r * v..(r + 1) * v]);
                    *x = (kl(a, b), argmax(a) == argmax(b));
                }
            });
        }
    });
    out
}

/// cluster bootstrap of the mean of per-position values `d` (`c[i]`: the cluster of position i, blocks of 1024
/// consecutive positions of one sequence, so that a divergence lasting hundreds of positions stays inside one; 4000
/// resamples of the clusters, fixed seed): (mean, 95% interval low, high)
fn boot_ci(d: &[f64], c: &[u32]) -> (f64, f64, f64) {
    let nc = *c.iter().max().unwrap() as usize + 1;
    let (mut sum, mut cnt) = (vec![0f64; nc], vec![0f64; nc]);
    for (x, &k) in d.iter().zip(c) {
        sum[k as usize] += x;
        cnt[k as usize] += 1.0;
    }
    let mut s = 0x9E37_79B9_7F4A_7C15u64;
    let mut means: Vec<f64> = (0..4000)
        .map(|_| {
            let (mut a, mut b) = (0.0, 0.0);
            for _ in 0..nc {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                let k = (s % nc as u64) as usize;
                a += sum[k];
                b += cnt[k];
            }
            a / b
        })
        .collect();
    means.sort_by(f64::total_cmp);
    (d.iter().sum::<f64>() / d.len() as f64, means[100], means[3899])
}

/// `n` little-endian f32 from the start of `path`
fn read_f32(path: &str, n: usize) -> Vec<f32> {
    use std::io::Read;
    let mut v = vec![0f32; n];
    std::fs::File::open(path).unwrap().read_exact(unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, n * 4) }).unwrap();
    v
}

/// residual rows [n][w] f32 of another engine: `.npy` (f32), `.bf16` (Strata's STRATA_PREFILL_DUMP_R_ALL: [n][w] bf16,
/// positions 0 ..) or `.bin` (STRATA_PREFILL_DUMP_R: records of i64 position + w f32); (positions, rows)
fn residual_rows(path: &str, w: usize) -> (Vec<usize>, Vec<f32>) {
    let b = std::fs::read(path).unwrap();
    if path.ends_with(".npy") {
        let (hl, h0) = if b[6] == 1 { (u16::from_le_bytes([b[8], b[9]]) as usize, 10) } else { (u32::from_le_bytes(b[8..12].try_into().unwrap()) as usize, 12) };
        let r: Vec<f32> = b[h0 + hl..].chunks_exact(4).map(|x| f32::from_le_bytes(x.try_into().unwrap())).collect();
        ((0..r.len() / w).collect(), r)
    } else if path.ends_with(".bf16") {
        let r: Vec<f32> = b.chunks_exact(2).map(|x| f32::from_bits((u16::from_le_bytes([x[0], x[1]]) as u32) << 16)).collect();
        ((0..r.len() / w).collect(), r)
    } else {
        let (mut pos, mut r) = (vec![], vec![]);
        for rec in b.chunks_exact(8 + 4 * w) {
            pos.push(i64::from_le_bytes(rec[..8].try_into().unwrap()) as usize);
            r.extend(rec[8..].chunks_exact(4).map(|x| f32::from_le_bytes(x.try_into().unwrap())));
        }
        (pos, r)
    }
}

/// round to bf16 (nearest even) and back, as Strata's residual dump stores it
fn bf16_round(x: &[f32]) -> Vec<f32> {
    x.iter().map(|v| f32::from_bits((v.to_bits().wrapping_add(0x7fff + ((v.to_bits() >> 16) & 1))) & 0xffff_0000)).collect()
}

fn write_f64(path: &str, x: &[f64]) {
    std::fs::write(path, x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
}

/// QWEN_PF_GATE_OUT (prefill/gate/out): the per-position KL files (f64; (q): index.txt, kl-*.f64; 209-token prompt:
/// kl209-strata.f64, kl209-luma-<case>-<split>.f64)
fn gate_out() -> String {
    let out = std::env::var("QWEN_PF_GATE_OUT").unwrap_or_else(|_| format!("{W}/prefill/gate/out"));
    std::fs::create_dir_all(&out).unwrap();
    out
}

/// (q) the quality gate. The set (QWEN_PF_GATE_SET, prefill/gate/set.txt): one sequence a line, `ids oracle strata`
/// (paths relative to the work dir): a real prompt, the llama.cpp FP32 oracle's logits of all its positions (f32
/// [n][vocab], qwen4exp-dump DUMP_LOGITS_ONLY=1) and Strata v0.2.12's batched prefill of the same ids (its final residual
/// rows, STRATA_PREFILL_DUMP_R_ALL bf16, through this engine's head; positions 0 .. n-2: the last token goes to Strata's
/// first verify window). Each QWEN_PF_QENVS case prefills every sequence in one chunk; per position KL(oracle || engine).
/// A case passes when it is not statistically worse than Strata: the 95% lower bound of the cluster-bootstrap mean of
/// the per-position KL_dsx - KL_strata <= 0. Per-position KLs (f64), clusters (u32) and index.txt go to QWEN_PF_GATE_OUT.
fn quality_set(m: &mut QwenGpu, chunk0: usize, qcases: &[Vec<(String, String)>]) -> bool {
    let set = std::env::var("QWEN_PF_GATE_SET").unwrap_or_else(|_| format!("{W}/prefill/gate/set.txt"));
    let full = |p: &str| if p.starts_with('/') { p.to_string() } else { format!("{W}/{p}") };
    let seqs: Vec<Vec<String>> = std::fs::read_to_string(&set).unwrap().lines().map(|l| l.split_whitespace().map(full).collect::<Vec<_>>()).filter(|f| f.len() == 3).collect();
    let out = gate_out();
    let (v, w, nq) = (m.c.vocab, m.c.hc * m.c.dim, qcases.len());
    const BLK: usize = 256;
    // [0] Strata, [1 + case] Luma: per-position (KL, argmax equal)
    let mut res: Vec<Vec<(f64, bool)>> = vec![vec![]; nq + 1];
    let mut cl: Vec<u32> = vec![];
    // every sequence in one chunk on the own buffers, whose rows prefill_all_logits reads: not on the lent plans a
    // server takes from QW_PREFILL_MID_MIN (3,072) tokens. Their rows get the own buffers' all-GPU arithmetic (the
    // QW_PREFILL_CPU=0 case: the plans prefetch from 2,048-row chunks), and the borrowed-slot checks below cover
    // their rounding.
    unsafe {
        std::env::set_var("QW_PREFILL_MID_MIN", usize::MAX.to_string());
        std::env::set_var("QW_PREFILL_LEND_MIN", usize::MAX.to_string());
    }
    eprintln!("(q) quality set ({set}): {} sequences", seqs.len());
    for (si, f) in seqs.iter().enumerate() {
        let toks = ids(&f[0]);
        let (_, st) = residual_rows(&f[2], w);
        let p = (st.len() / w).min(toks.len()).min(std::fs::metadata(&f[1]).unwrap().len() as usize / (v * 4));
        let ora = read_f32(&f[1], p * v);
        let c0 = cl.last().map_or(0, |&c| c + 1);
        cl.extend((0..p).map(|i| c0 + (i / 1024) as u32));
        m.prefill_buffers(chunk0.max(toks.len())).unwrap();
        let mut means = vec![];
        for e in 0..=nq {
            let saved = if e > 0 {
                let s = set_env(&qcases[e - 1]);
                m.reset().unwrap();
                m.prefill_buffers(chunk0.max(toks.len())).unwrap();
                m.prefill(&toks, LogitsMode::Last, &mut |_, _, _, _| Ok(())).unwrap();
                s
            } else {
                vec![]
            };
            let n0 = res[e].len();
            for r0 in (0..p).step_by(BLK) {
                let n = BLK.min(p - r0);
                let lg = if e == 0 { m.head_logits(&st[r0 * w..(r0 + n) * w]).unwrap() } else { m.prefill_all_logits(r0, n).unwrap() };
                res[e].extend(kl_rows(&ora[r0 * v..(r0 + n) * v], &lg, v));
            }
            means.push(format!("{:.4}", res[e][n0..].iter().map(|x| x.0).sum::<f64>() / p as f64));
            restore_env(saved);
        }
        eprintln!("  seq {si} ({p} positions, {}): KL mean Strata {}, Luma cases {}", f[0].rsplit('/').next().unwrap(), means[0], means[1..].join(" / "));
    }
    let kls: Vec<Vec<f64>> = res.iter().map(|r| r.iter().map(|x| x.0).collect()).collect();
    let mut ok = true;
    let mut index = vec![];
    for (e, k) in kls.iter().enumerate() {
        let name = if e == 0 { "Strata v0.2.12 prefill".to_string() } else { format!("Luma {}", case_label(&qcases[e - 1])) };
        let (mean, lo, hi) = boot_ci(k, &cl);
        let mut s = k.clone();
        s.sort_by(f64::total_cmp);
        let ag = res[e].iter().filter(|x| x.1).count() as f64 * 100.0 / k.len() as f64;
        eprintln!("  {name}: {} positions, KL mean {mean:.5} (95% {lo:.5} .. {hi:.5}) median {:.5} p95 {:.4} max {:.3}, argmax agreement {ag:.2}%", k.len(), s[s.len() / 2], s[s.len() * 95 / 100], s[s.len() - 1]);
        let file = if e == 0 { "kl-strata.f64".to_string() } else { format!("kl-luma-{}.f64", e - 1) };
        write_f64(&format!("{out}/{file}"), k);
        index.push(format!("{}\t{file}", if e == 0 { "strata".to_string() } else { case_label(&qcases[e - 1]) }));
        if e > 0 {
            let d: Vec<f64> = k.iter().zip(&kls[0]).map(|(a, b)| a - b).collect();
            let (dm, lo, hi) = boot_ci(&d, &cl);
            let c_ok = lo <= 0.0;
            eprintln!("    Luma - Strata: {dm:+.5} (95% {lo:+.5} .. {hi:+.5}): {}", if c_ok { "ok (not worse)" } else { "FAIL (statistically worse)" });
            ok &= c_ok;
        }
    }
    std::fs::write(format!("{out}/cluster.u32"), cl.iter().flat_map(|c| c.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
    std::fs::write(format!("{out}/index.txt"), index.join("\n") + "\n").unwrap();
    unsafe {
        std::env::remove_var("QW_PREFILL_MID_MIN");
        std::env::remove_var("QW_PREFILL_LEND_MIN");
    }
    ok
}

/// greedy decode of n tokens from `first` (the logits after the prompt): tokens and the logits each was picked from
fn greedy(m: &mut QwenGpu, first: &[f32], n: usize) -> (Vec<u32>, Vec<Vec<f32>>) {
    let (mut out, mut lgs) = (vec![argmax(first)], vec![first.to_vec()]);
    while out.len() < n {
        let lg = m.step(*out.last().unwrap()).unwrap().to_vec();
        out.push(argmax(&lg));
        lgs.push(lg);
    }
    (out, lgs)
}

/// decode teacher-forced on `toks` (step()'s greedy tokens) from `first`: (argmax agreement count, mean KL vs `want`)
fn forced(m: &mut QwenGpu, first: &[f32], toks: &[u32], want: &[Vec<f32>]) -> (usize, f64) {
    let mut lg = first.to_vec();
    let (mut ag, mut s) = (0, 0f64);
    for (i, &t) in toks.iter().enumerate() {
        ag += (argmax(&lg) == t) as usize;
        s += kl(&want[i], &lg);
        if i + 1 < toks.len() {
            lg = m.step(t).unwrap().to_vec();
        }
    }
    (ag, s / toks.len() as f64)
}

fn states(m: &QwenGpu) -> Vec<Vec<f32>> {
    m.state_regions().iter().map(|&(p, n)| m.g.download::<f32>(p, n / 4).unwrap()).collect()
}

/// worst max |a - b| / max |a| over the state regions
fn state_diff(a: &[Vec<f32>], b: &[Vec<f32>]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| {
            let mx = x.iter().fold(0f32, |a, v| a.max(v.abs())).max(1e-30);
            x.iter().zip(y).map(|(p, q)| (p - q).abs()).fold(0f32, f32::max) as f64 / mx as f64
        })
        .fold(0f64, f64::max)
}

/// a qwen_oracle_cmp.py dump: logits [n][V], l_last [n][L][hc D], topk i32 / weights [n][L][K], meta.json
fn write_dump(m: &QwenGpu, dir: &str, n: usize, lg: &[f32], ll: &[f32], sel: &[i32], wts: &[f32]) {
    std::fs::create_dir_all(dir).unwrap();
    let b = |v: &[f32]| unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }.to_vec();
    std::fs::write(format!("{dir}/logits.f32"), b(lg)).unwrap();
    std::fs::write(format!("{dir}/l_last.f32"), b(ll)).unwrap();
    std::fs::write(format!("{dir}/topk.i32"), unsafe { std::slice::from_raw_parts(sel.as_ptr() as *const u8, sel.len() * 4) }).unwrap();
    std::fs::write(format!("{dir}/weights.f32"), b(wts)).unwrap();
    let c = &m.c;
    std::fs::write(format!("{dir}/meta.json"), format!("{{\"n\": {n}, \"vocab\": {}, \"layers\": {}, \"hc\": {}, \"dim\": {}, \"k\": {}}}", c.vocab, c.n_layers, c.hc, c.dim, c.n_used)).unwrap();
    eprintln!("  dump written: {dir}");
}

/// a fresh sequence, `toks` through the batched prefill with chunks of `chunk`: its stats and the last logits
fn timed(m: &mut QwenGpu, chunk: usize, toks: &[u32], prof: bool) -> (Stats, Vec<f32>) {
    m.reset().unwrap();
    let pf = m.prefill_buffers(chunk).unwrap();
    pf.set_prof(prof);
    pf.stats = Stats::default();
    let lg = m.prefill(toks, LogitsMode::Last, &mut |_, _, _, _| Ok(())).unwrap().unwrap();
    (m.prefill_stats().unwrap().clone(), lg)
}

/// (b) prefill timing for each chunk size and QWEN_PF_ENVS case: 3,845 tokens (warm-up, timed, profiled), then the long
/// prompt (profiled first: it also warms the prompt's PLE rows, cold pages cost seconds; then timed); a summary last
fn timings(m: &mut QwenGpu, chunks: &[usize], max_ctx: usize) {
    let p4k = ids(&format!("{W}/spec/prompt4k.ids"));
    let long_path = std::env::var("QWEN_PF_LONG").unwrap_or_else(|_| format!("{W}/prefill/long118k.ids"));
    let long = if long_path.is_empty() { vec![] } else { ids(&long_path) };
    let cases = env_cases("QWEN_PF_ENVS");
    let mut summary = vec![];
    for &ch in chunks {
        for case in &cases {
            let saved = set_env(case);
            let (free, _) = m.g.mem_info().unwrap();
            eprintln!("(b) chunks of {ch}, {} ({:.2} GB VRAM free before the buffers)", case_label(case), free as f64 / 1e9);
            timed(m, ch, &p4k, false);
            let (s, _) = timed(m, ch, &p4k, false);
            let short = s.tokens as f64 / s.wall_s;
            eprintln!("  {} tokens: {short:.1} tok/s ({:.3} s)", p4k.len(), s.wall_s);
            let (s, _) = timed(m, ch, &p4k, true);
            eprintln!("  profiled: {}", s.report());
            let mut lt = 0.0;
            if !long.is_empty() && long.len() + 16 <= max_ctx {
                let (s, _) = timed(m, ch, &long, true);
                eprintln!("  profiled: {}", s.report());
                let (s, lg) = timed(m, ch, &long, false);
                lt = s.tokens as f64 / s.wall_s;
                eprintln!("  {} tokens: {lt:.1} tok/s ({:.2} s)", long.len(), s.wall_s);
                eprintln!("  {}", s.report());
                let (g8, _) = greedy(m, &lg, 8);
                eprintln!("  greedy after the long prefill: {g8:?}");
            }
            summary.push(format!("  chunks of {ch}, {}: {} tokens {short:.1} tok/s, {} tokens {lt:.1} tok/s", case_label(case), p4k.len(), long.len()));
            restore_env(saved);
        }
    }
    eprintln!("(b) summary:\n{}", summary.join("\n"));
}

#[test]
#[ignore]
fn prefill() {
    let n_dec: usize = env("QWEN_PF_N", 32);
    let debug = env("QWEN_PF_DEBUG", 0) == 1;
    let gg = Gguf::open(Path::new(&qwen_paths::gguf(1))).unwrap();
    let opts = Opts {
        max_ctx: env("QWEN_PF_CTX", 131072),
        kv_int8: env("QWEN_PF_KV8", 1) == 1,
        expert_gb: env("QWEN_PF_EXPERT_GB", 15.0),
        profile: Some(qwen_paths::profile().into()),
        cpu_threads: env("QW_CPU_THREADS", 14),
        load_threads: env("QW_LOAD_THREADS", 8),
        ..Default::default()
    };
    let t0 = Instant::now();
    let mut m = QwenGpu::new(&gg, 0, &opts, debug).unwrap();
    let (free, _) = m.g.mem_info().unwrap();
    eprintln!(
        "loaded in {:.1} s: max_ctx {}, {} KV, {} GiB experts in VRAM, {} CPU threads; {:.2} GB VRAM free",
        t0.elapsed().as_secs_f64(),
        opts.max_ctx,
        if opts.kv_int8 { "int8" } else { "f16" },
        opts.expert_gb,
        opts.cpu_threads,
        free as f64 / 1e9
    );
    let chunks: Vec<usize> = std::env::var("QWEN_PF_CHUNKS").unwrap_or_else(|_| "4096".into()).split(',').filter_map(|s| s.trim().parse().ok()).collect();
    let chunk0 = chunks[0];
    let v = m.c.vocab;

    if env("QWEN_PF_TIMING_ONLY", 0) == 1 {
        timings(&mut m, &chunks, opts.max_ctx);
        return;
    }

    // ---------------------------------------------------------------- (a) correctness, 209-token oracle prompt
    let mut ok = true;
    let prompt = ids(&format!("{W}/spec/oracle.ids"));
    let pn = prompt.len();
    eprintln!("(a) oracle prompt: {pn} tokens, {n_dec} decode tokens after");
    m.reset().unwrap();
    let ts = Instant::now();
    let (mut lg_steps, mut d_ll, mut d_sel, mut d_wts) = (Vec::with_capacity(pn * v), vec![], vec![], vec![]);
    for &t in &prompt {
        lg_steps.extend_from_slice(m.step(t).unwrap());
        if debug {
            let (nl, hcd, k) = (m.c.n_layers, m.c.hc * m.c.dim, m.c.n_used);
            d_ll.extend(m.g.download::<f32>(m.l_last.as_ref().unwrap().ptr, nl * hcd).unwrap());
            d_sel.extend(m.g.download::<i32>(m.l_sel.ptr, nl * k).unwrap());
            d_wts.extend(m.g.download::<f32>(m.l_wts.ptr, nl * k).unwrap());
        }
    }
    let step_s = ts.elapsed().as_secs_f64();
    if debug {
        write_dump(&m, &format!("{W}/prefill/cmp-step"), pn, &lg_steps, &d_ll, &d_sel, &d_wts);
    }
    let lg_ref = lg_steps[(pn - 1) * v..].to_vec();
    let st_ref = states(&m);
    let (toks_ref, lgs_ref) = greedy(&mut m, &lg_ref, n_dec);
    let (p1, p2) = top2(&lg_ref);
    eprintln!("  step(): prompt {step_s:.2} s ({:.1} tok/s); last row top-2 p {p1:.3} / {p2:.3}; greedy {:?}", pn as f64 / step_s, &toks_ref[..n_dec.min(12)]);
    // the FP32 oracle's logits of every position
    let ora: Option<Vec<f32>> = std::fs::read(format!("{W}/llamacpp/dump-f32/api_logits.f32")).ok().map(|b| b[..pn * v * 4].chunks_exact(4).map(|x| f32::from_le_bytes(x.try_into().unwrap())).collect());
    let ora_step = ora.as_ref().map(|o| rows_cmp(o, &lg_steps, v));
    if let Some((k, mx, ag)) = ora_step {
        eprintln!("  FP32 oracle vs step(), {pn} positions: KL mean {k:.5} max {mx:.4}, argmax agreement {:.1}%", ag * 100.0);
    }
    let sub0 = m.prefill_buffers(chunk0).unwrap().sub();
    // Strata v0.2.12's batched prefill on this prompt (oracle/npy/prefill_final_R.npy: its final residual rows 0 .. pn-2
    // as bf16, QWEN_PF_STRATA209) through this engine's head, against the FP32 oracle (Strata's teacher-forced verify
    // path: KL 0.0053 at positions 3 .. 207)
    let st209 = std::env::var("QWEN_PF_STRATA209").unwrap_or_else(|_| format!("{W}/oracle/npy/prefill_final_R.npy"));
    let out = gate_out();
    if let (Some(o), true) = (&ora, Path::new(&st209).exists()) {
        let (_, rows) = residual_rows(&st209, m.c.hc * m.c.dim);
        let lg = m.head_logits(&rows).unwrap();
        let n = lg.len() / v;
        let (k, mx, ag) = rows_cmp(&o[..n * v], &lg, v);
        let (k3, _, _) = rows_cmp(&o[3 * v..n * v], &lg[3 * v..], v);
        eprintln!("  Strata prefill (bf16 final residual, this head) vs FP32 oracle, positions 0 .. {}: KL mean {k:.5} max {mx:.4}, argmax agreement {:.1}% (positions 3 ..: {k3:.5})", n - 1, ag * 100.0);
        write_f64(&format!("{out}/kl209-strata.f64"), &kl_rows(&o[..n * v], &lg, v).iter().map(|x| x.0).collect::<Vec<_>>());
    }

    // prompt splits, each part one `prefill` call (and one chunk): every row's logits come from the part's chunk
    let variants: [(&str, Vec<usize>, usize); 4] = [
        ("1 chunk", vec![pn], sub0),
        ("1 chunk in passes of 64", vec![pn], 64),
        ("chunks of 50", vec![50, 50, 50, 50, pn - 200], sub0),
        ("101 + 108 (pos > 0)", vec![101, pn - 101], sub0),
    ];
    let (mut toks_pf, mut lg_1) = (vec![], vec![]);
    let qcases = env_cases("QWEN_PF_QENVS");
    let mut qsum = vec![];
    for (ci, case) in qcases.iter().enumerate() {
        let saved = set_env(case);
        eprintln!("  (a) case {}", case_label(case));
        let mut kps = vec![];
        for (vi, (name, parts, sub)) in variants.iter().enumerate() {
            // twice: teacher-forced decode, then free-running greedy (a fresh prefill each)
            let run = |m: &mut QwenGpu, dump: bool| -> (Vec<f32>, Vec<f32>) {
                m.reset().unwrap();
                let pf = m.prefill_buffers(chunk0).unwrap();
                pf.dump = if dump { Some(Default::default()) } else { None };
                pf.set_sub(*sub).unwrap();
                let (mut p0, mut lg, mut rows) = (0, vec![], vec![]);
                for &n in parts {
                    lg = m.prefill(&prompt[p0..p0 + n], LogitsMode::Last, &mut |_, _, _, _| Ok(())).unwrap().unwrap();
                    rows.extend(m.prefill_all_logits(0, n).unwrap());
                    p0 += n;
                }
                (lg, rows)
            };
            let first = ci == 0 && vi == 0;
            let (lg, rows) = run(&mut m, debug && first);
            m.prefill_buffers(chunk0).unwrap().set_sub(sub0).unwrap();
            if let (Some(o), 0) = (&ora, vi) {
                // positions 0 .. pn-2 (Strata's prefill rows): these rows, and the same final residual rounded to bf16 (as
                // Strata's dump stores it) through the head: what the bf16 storage alone costs
                let n = pn - 1;
                let lb = m.head_logits(&bf16_round(&m.prefill_final_res(0, n).unwrap())).unwrap();
                let ((k0, _, _), (kb, _, _)) = (rows_cmp(&o[..n * v], &rows[..n * v], v), rows_cmp(&o[..n * v], &lb, v));
                eprintln!("    FP32 oracle vs prefill, positions 0 .. {}: KL mean {k0:.5}; final residual rounded to bf16: {kb:.5}", n - 1);
            }
            let st = states(&m);
            if debug && first {
                let dm = m.prefill_buffers(chunk0).unwrap().dump.take().unwrap();
                let (k, nl, hcd) = (m.c.n_used, m.c.n_layers, m.c.hc * m.c.dim);
                // [L][n][..] -> [n][L][..]
                let tr = |x: &[f32], w: usize| -> Vec<f32> { (0..pn).flat_map(|t| (0..nl).flat_map(move |l| x[(l * pn + t) * w..(l * pn + t + 1) * w].iter().copied())).collect() };
                let ds = &dm.sel;
                let sel: Vec<i32> = (0..pn).flat_map(|t| (0..nl).flat_map(move |l| ds[(l * pn + t) * k..(l * pn + t + 1) * k].iter().copied())).collect();
                write_dump(&m, &format!("{W}/prefill/cmp-pf"), pn, &rows, &tr(&dm.res, hcd), &sel, &tr(&dm.wts, k));
            }
            let (fa, fk) = forced(&mut m, &lg, &toks_ref, &lgs_ref);
            let _ = run(&mut m, false);
            m.prefill_buffers(chunk0).unwrap().set_sub(sub0).unwrap();
            let (toks, _) = greedy(&mut m, &lg, n_dec);
            let same = toks.iter().zip(&toks_ref).take_while(|(a, b)| a == b).count();
            let (k, mx, ag) = rows_cmp(&lg_steps, &rows, v);
            let (q1, q2) = top2(&lg);
            eprintln!(
                "  prefill, {name}: {pn} rows vs step(): KL mean {k:.5} max {mx:.4}, argmax agreement {:.1}%; last row KL {:.4}, argmax {} vs {} (top-2 p {q1:.3} / {q2:.3}); states worst max|d|/max|x| {:.2e}",
                ag * 100.0,
                kl(&lg_ref, &lg),
                argmax(&lg),
                argmax(&lg_ref),
                state_diff(&st_ref, &st)
            );
            eprintln!("    decode after it: teacher-forced argmax agreement {fa}/{n_dec} (KL mean {fk:.5}), free greedy equal to step()'s for {same}/{n_dec}");
            // step() is not the exact reference (its non-resident experts run on the CPU on int8 activations): the gates
            // are the prompt rows' agreement and decode agreement on step()'s own tokens (a near tie may flip), and the FP32
            // oracle's KL <= QWEN_PF_KL_SMOKE (a smoke check: on 209 positions any change of rounding moves it by +-0.001;
            // the quality gate is (q)); free-running greedy equality is reported
            let mut v_ok = k < 0.02 && ag >= 0.95 && fa + 2 >= n_dec && fk < 0.05;
            if let (Some(o), Some((ks, _, _))) = (&ora, ora_step) {
                let (kp, mxp, agp) = rows_cmp(o, &rows, v);
                write_f64(&format!("{out}/kl209-luma-{ci}-{vi}.f64"), &kl_rows(o, &rows, v).iter().map(|x| x.0).collect::<Vec<_>>());
                eprintln!("    FP32 oracle vs prefill, {pn} positions: KL mean {kp:.5} max {mxp:.4}, argmax agreement {:.1}% (step(): KL mean {ks:.5})", agp * 100.0);
                v_ok &= kp <= env("QWEN_PF_KL_SMOKE", 0.008);
                kps.push(kp);
            }
            eprintln!("    {}", if v_ok { "ok" } else { "FAIL" });
            ok &= v_ok;
            if first {
                toks_pf = toks;
                lg_1 = lg;
            }
        }
        if !kps.is_empty() {
            let kl_s: Vec<String> = kps.iter().map(|x| format!("{x:.5}")).collect();
            qsum.push(format!("  {}: FP32 oracle KL {} (mean {:.5})", case_label(case), kl_s.join(" / "), kps.iter().sum::<f64>() / kps.len() as f64));
        }
        restore_env(saved);
    }
    if !qsum.is_empty() {
        eprintln!("(a) FP32 oracle KL per case (1 chunk / passes of 64 / chunks of 50 / 101 + 108):\n{}", qsum.join("\n"));
    }
    if env("QWEN_PF_GATE", 1) == 1 {
        let q_ok = quality_set(&mut m, chunk0, &qcases);
        eprintln!("(q) quality gate (every case not statistically worse than Strata's prefill): {}", if q_ok { "PASS" } else { "FAIL" });
        ok &= q_ok;
    }
    // the lent plans on the oracle prompt, the long one (QW_PREFILL_LEND_MIN) and the mid-size one (QW_PREFILL_MID_MIN):
    // last row vs step()'s and the 1-chunk prefill's (the borrowed experts are summed after the resident ones: rounding
    // only, but the near-flat last row amplifies it), then step() decode on the refilled store (teacher-forced: a broken
    // refill would wreck it)
    for (plan, var) in [("long", "QW_PREFILL_LEND_MIN"), ("mid-size", "QW_PREFILL_MID_MIN")] {
        unsafe { std::env::set_var(var, "1") };
        m.reset().unwrap();
        let lg = m.prefill(&prompt, LogitsMode::Last, &mut |_, _, _, _| Ok(())).unwrap().unwrap();
        unsafe { std::env::remove_var(var) };
        let st = states(&m);
        let (fa, fk) = forced(&mut m, &lg, &toks_ref, &lgs_ref);
        let (k1, ks) = (kl(&lg_1, &lg), kl(&lg_ref, &lg));
        let s = m.prefill_stats().unwrap();
        eprintln!(
            "  prefill, borrowed slots, {plan} plan ({} refilled): last row KL vs step() {ks:.4}, vs 1 chunk {k1:.4}, argmax {} vs {}; states worst max|d|/max|x| {:.2e}; decode after it (refilled store): teacher-forced argmax agreement {fa}/{n_dec} (KL mean {fk:.5})",
            s.refilled,
            argmax(&lg),
            argmax(&lg_ref),
            state_diff(&st_ref, &st)
        );
        let v_ok = s.refilled > 0 && argmax(&lg) == argmax(&lg_ref) && fa + 2 >= n_dec && fk < 0.05;
        eprintln!("    {}", if v_ok { "ok" } else { "FAIL" });
        ok &= v_ok;
    }

    // speculative decoding over a batched prompt (spec.rs prompt -> Target::prefill, MTP K/V from the chunk rows): the
    // drafter loads first, the prefill buffers are made by the first prompt from what VRAM is left. Under the first
    // QWEN_PF_QENVS case, whose 1-chunk prefill gave the reference tokens (toks_pf): with QW_PREFILL_CPU=0 first and
    // the 0.75 default here, a near-tie of the 209-token prompt went the other way after 6 tokens (q249, q255)
    if env("QWEN_PF_SPEC", 1) == 1 && !debug {
        let saved = set_env(&qcases[0]);
        use luma::qwen::spec::{SpecCfg, generate};
        use luma::qwen_mtp::{DEFAULT_WINDOW, DraftVocab, Picker, QwenMtp, Sampling};
        m.prefill_release().unwrap();
        let vocab = DraftVocab::load(Path::new(&qwen_paths::draft_vocab())).unwrap();
        let mut mtp = QwenMtp::load(&m.g, Path::new(&format!("{M}/mtp/rt")), &gg, vocab, DEFAULT_WINDOW).unwrap();
        let picker = Picker::new(&m.g, 8).unwrap();
        let cfg = SpecCfg::default();
        let s = Sampling::greedy();
        m.reset().unwrap();
        let (base, _) = generate(&mut m, None, &picker, &prompt, n_dec, &[], &s, &cfg).unwrap();
        m.reset().unwrap();
        let (spec, ss) = generate(&mut m, Some(&mut mtp), &picker, &prompt, n_dec, &[], &s, &cfg).unwrap();
        let e_base = base.iter().zip(&toks_pf).take_while(|(a, b)| a == b).count();
        let e_spec = spec.iter().zip(&base).take_while(|(a, b)| a == b).count();
        let s_ok = base == spec && e_base >= n_dec.min(base.len());
        eprintln!(
            "  spec.rs over a batched prompt: plain decode {} tokens, equal to the 1-chunk prefill + step() greedy for {e_base}; speculative equal to plain for {e_spec}/{}, {:.2} tokens/round, {}/{} drafts accepted: {}",
            base.len(),
            spec.len(),
            ss.tokens_per_round(),
            ss.accepted,
            ss.verified,
            if s_ok { "ok" } else { "FAIL" }
        );
        ok &= s_ok;
        drop(mtp);
        drop(picker);
        m.prefill_release().unwrap();
        restore_env(saved);
    }
    eprintln!("(a) correctness: {}", if ok { "PASS" } else { "FAIL" });
    if !debug && env("QWEN_PF_TIMING", 1) == 1 {
        timings(&mut m, &chunks, opts.max_ctx);
    }
    assert!(ok, "batched prefill disagrees with step()");
}
