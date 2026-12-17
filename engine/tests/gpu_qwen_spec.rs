#![cfg(feature = "cuda")]
//! Speculative decoding (qwen/spec.rs) on the real model: spec output == plain output (greedy, and seeded sampled with
//! coupled drafts), tok/s, tokens per round, draft acceptance and the per-round time breakdown.
//! cargo test --release --features cuda --test gpu_qwen_spec -- --ignored --nocapture
//! Env: QWEN_SPEC_PROMPT (ids file, comma/space separated; default `default_cases`), QWEN_SPEC_N (128),
//! QWEN_SPEC_PROMPT may list several cases, `path[@len][:n][#run+run..],...` (@len: the first len tokens; a prompt of
//! at least QW_PREFILL_MID_MIN = 3072 tokens takes the prefill on lent store slots, every run prefilling again; #runs:
//! that case's runs instead of QWEN_SPEC_RUNS'). QWEN_SPEC_RUNS (comma list: greedy, sampled = the model
//! card's thinking set temp 1 / top_p 0.95 / top_k 20, instruct = temp 0.7 / top_p 0.8 / top_k 20 / presence penalty
//! 1.5 over the last 64 reply tokens; seed 1; default greedy), QWEN_SPEC_POLICY
//! (comma list of auto / minp / cost / minp:<p> / plain (plain decoding only), default auto, each optionally `+lk` (with prompt lookup,
//! SpecCfg::lookup), then optionally `@<tier>`: the adaptive tier for that policy, `off` or
//! gpu::tier::TierCfg::parse's spec, optionally followed by `~mma` / `~mmh` / `~fp32` (the dense GEMVs on tensor cores
//! with split / f16 activations, or not: QwenGpu::set_dense_mma 1 / 2 / 0; default QW_DENSE_MMA) and `~mix` / `~nomix`
//! (the hc mixers on tensor cores or not: QwenGpu::set_mix_mma; default QW_MIX_MMA), `~few` / `~nofew` (the GEMVs of
//! fewer than 2048 rows on tensor cores or not: set_few_mma; default QW_FEW_MMA); plain decoding runs
//! once per tier for the comparison),
//! QWEN_SPEC_NOPLAIN=1 (speed rounds: no plain decoding, the spec == plain column 2), QWEN_SPEC_TIER (the policies'
//! default tier, `off`), QWEN_SPEC_MINP (0.70), QWEN_SPEC_DRAFTS (7), QWEN_SPEC_PROF=1
//! (sync after commit: its own time), QWEN_SPEC_STOP (comma list of token ids that end a reply, a server's end tokens;
//! default none), QW_CPU_THREADS (12), QW_LOAD_THREADS (8), QWEN_SPEC_EXPERT_GB (15), QWEN_SPEC_PROFILE (the
//! expert ranking, a STRP file; default QWEN_SHARED's expert-profile.bin), QWEN_SPEC_IMAGES=1 (Opts::images: every rope
//! reads the M-RoPE table, the identity for these text prompts, the drafter's too; the outputs must not change),
//! QWEN_SPEC_IMAGE=<file>@<start> (with QWEN_SPEC_IMAGES=1: a case whose ids hold `<|image_pad|>` cells gets the image
//! rows of a strata-vision SVE1 file at cell <start>, positions by qwen::image; the others none).
//! Every measured decode also prints a tab-separated `row` line: case, run, policy@tier (plain@tier: plain decoding),
//! tokens after the first, decode s, rounds, accepted drafts, verified drafts, prompt s, spec == plain (1/0), lookup
//! rounds, their accepted drafts, CPU expert picks, routed row entries (lookups), those on the CPU (misses), tier swaps.
//! QWEN_SPEC_TRACE=<dir>: first, for each ids file of QWEN_TRACE_PROMPTS (comma list), the prompt in verify windows of
//! 8 and QWEN_TRACE_N (256) greedy tokens one at a time, every committed position's picks written to
//! <dir>/<file stem>.routes (i16 [position][layer][k]).
//! Inputs: QWEN_DATA, QWEN_SHARED, QWEN_FIXTURES (tests/qwen_paths/mod.rs).
use luma::gguf::Gguf;
use luma::qwen::gpu::tier::TierCfg;
use luma::qwen::gpu::{Opts, QwenGpu};
use luma::qwen::image::{IMAGE_PAD, QwenImage};
use luma::qwen::spec::{SpecCfg, Stats, generate};
use luma::qwen_mtp::{DEFAULT_WINDOW, DraftVocab, Picker, QwenMtp, Sampling};
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

mod qwen_paths;
use qwen_paths::{DATA as M, FIXTURES as W};

/// the oracle prompt, and a regression case: the first 20,000 tokens of the 119k prompt take the prefill on lent
/// store slots, and every run prefills again (the second such prefill once read a zero row the refill had overwritten)
fn default_cases() -> String {
    format!("{W}/spec/oracle.ids,{W}/prefill/long118k.ids@20000:64")
}

fn ids(p: &str) -> Vec<u32> {
    std::fs::read_to_string(p).unwrap().split(|c: char| c == ',' || c.is_whitespace()).filter(|s| !s.is_empty()).map(|s| s.parse().unwrap()).collect()
}

/// a strata-vision output file (int32 'SVE1', n, nx, ny, width, then n x width f32) as an image at prompt cell `start`
fn sve_image(path: &str, start: usize) -> QwenImage {
    let b = std::fs::read(path).unwrap();
    let h: Vec<i32> = b[..20].chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect();
    assert!(h[0] == 0x3145_5653 && h[1] == h[2] * h[3], "{path}: not an SVE1 record ({h:?})");
    let rows: Vec<f32> = b[20..].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    assert_eq!(rows.len(), (h[1] * h[4]) as usize, "{path}: {} values for {} rows of {}", rows.len(), h[1], h[4]);
    QwenImage { start, nx: h[2] as usize, ny: h[3] as usize, key: 1, rows: Arc::new(rows) }
}

fn env<T: std::str::FromStr>(k: &str, d: T) -> T {
    std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d)
}

/// FNV-1a over the tokens: one build's output against another's
fn fnv(toks: &[u32]) -> u64 {
    toks.iter().fold(0xcbf29ce484222325u64, |h, &t| (h ^ t as u64).wrapping_mul(0x100000001b3))
}

fn per_round(ss: &Stats, x: f64) -> f64 {
    x * 1e3 / ss.rounds.max(1) as f64
}

/// this process's resident host memory (/proc/self/status VmRSS) and the host's MemAvailable, GiB
fn ram(tag: &str) {
    let s = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let m = std::fs::read_to_string("/proc/meminfo").unwrap_or_default();
    let kb = |txt: &str, k: &str| txt.lines().find_map(|l| l.strip_prefix(k)).and_then(|v| v.split_whitespace().next()?.parse::<f64>().ok()).unwrap_or(0.0) / (1u64 << 20) as f64;
    eprintln!("host RAM {tag}: RSS {:.2} GiB, MemAvailable {:.2} GiB", kb(&s, "VmRSS:"), kb(&m, "MemAvailable:"));
}

fn tier_of(s: &str) -> Option<TierCfg> {
    (s != "off" && !s.is_empty()).then(|| TierCfg::parse(s).unwrap())
}

/// a policy's `tier[~mma|~mmh|~fp32]` on the model
fn set_variant(m: &mut QwenGpu, v: &str) {
    let mut parts = v.split('~');
    let tier = parts.next().unwrap();
    let mut mma = luma::qwen::gpu::dense_mma_default();
    let mut mix = luma::qwen::gpu::mix_mma_default();
    let mut few = luma::qwen::gpu::few_mma_default();
    for f in parts {
        match f {
            "mma" => mma = 1,
            "mmh" => mma = 2,
            "fp32" => mma = 0,
            "mix" => mix = true,
            "nomix" => mix = false,
            "few" => few = true,
            "nofew" => few = false,
            x => panic!("tier variant ~{x}?"),
        }
    }
    m.set_dense_mma(mma).unwrap();
    m.set_mix_mma(mix).unwrap();
    m.set_few_mma(few).unwrap();
    m.set_tier(tier_of(tier)).unwrap();
}

/// the trace phase (QWEN_SPEC_TRACE)
fn trace(m: &mut QwenGpu, picker: &Picker, dir: &str) {
    let greedy = Sampling::greedy();
    let n: usize = env("QWEN_TRACE_N", 256);
    let v = m.c.vocab;
    for p in std::env::var("QWEN_TRACE_PROMPTS").unwrap_or_default().split(',').filter(|s| !s.is_empty()) {
        let toks = ids(p);
        m.reset().unwrap();
        m.set_tier(None).unwrap();
        m.set_route_trace(true);
        let t0 = std::time::Instant::now();
        let mut last = 0;
        for ch in toks.chunks(8) {
            m.verify(ch).unwrap();
            m.commit(ch.len()).unwrap();
            last = ch.len() - 1;
        }
        let mut x = picker.pick(&m.g, m.logits_dev() + (last * v * 4) as u64, v, v, 1, &greedy, toks.len() - 1).unwrap()[0].0;
        let mut out = vec![x];
        for _ in 1..n {
            let pos = m.pos;
            m.verify(&[x]).unwrap();
            x = picker.pick(&m.g, m.logits_dev(), v, v, 1, &greedy, pos).unwrap()[0].0;
            m.commit(1).unwrap();
            out.push(x);
        }
        // the last token's own picks
        let pos = m.pos;
        m.verify(&[x]).unwrap();
        picker.pick(&m.g, m.logits_dev(), v, v, 1, &greedy, pos).unwrap();
        m.commit(1).unwrap();
        let tr = m.take_route_trace();
        m.set_route_trace(false);
        let stem = Path::new(p).file_stem().unwrap().to_string_lossy().to_string();
        let f = format!("{dir}/{stem}.routes");
        let bytes: Vec<u8> = tr.iter().flat_map(|&e| (e as i16).to_le_bytes()).collect();
        std::fs::write(&f, bytes).unwrap();
        std::fs::write(format!("{dir}/{stem}.out"), out.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(",")).unwrap();
        eprintln!(
            "trace {p}: {} prompt + {} decoded positions, {} picks each ({} layers x {}) -> {f} in {:.1} s",
            toks.len(),
            n,
            tr.len() / (toks.len() + n),
            m.c.n_layers,
            m.c.n_used,
            t0.elapsed().as_secs_f64()
        );
    }
}

/// QWEN_SPEC_VPROF=<passes>: after the prompt, `passes` verify passes at each T of QWEN_VPROF_T (1,4,8), each
/// committing one row; the windows are the plain greedy continuation (every draft right: the routes of real rounds),
/// one cuProfilerStart/Stop range per T (nsys --capture-range=cudaProfilerApi --capture-range-end=repeat); wall ms,
/// CPU expert picks and busy ms per pass
fn vprof(m: &mut QwenGpu, picker: &Picker, toks: &[u32], n: usize) {
    let greedy = Sampling::greedy();
    let v = m.c.vocab;
    let ts: Vec<usize> = std::env::var("QWEN_VPROF_T").unwrap_or_else(|_| "1,4,8".into()).split(',').map(|s| s.parse().unwrap()).collect();
    m.set_tier(None).unwrap();
    m.reset().unwrap();
    let (base, _) = generate(m, None, picker, toks, ts.len() * (n + 4) + 9, &[], &greedy, &SpecCfg::default()).unwrap();
    m.reset().unwrap();
    generate(m, None, picker, toks, 1, &[], &greedy, &SpecCfg::default()).unwrap();
    let mut at = 0usize;
    for &t in &ts {
        let (mut wall, mut picks, mut busy, mut diff) = (0.0, 0u64, 0.0, 0usize);
        for i in 0..n + 4 {
            let w = base[at..at + t].to_vec();
            at += 1;
            if i == 4 {
                m.g.sync().unwrap();
                unsafe { cudarc::driver::sys::cuProfilerStart() };
            }
            let s0 = m.expert_stats().unwrap();
            let t0 = std::time::Instant::now();
            let pos = m.pos;
            m.verify(&w).unwrap();
            let pk = picker.pick(&m.g, m.logits_dev(), v, v, t, &greedy, pos).unwrap();
            // every row's pick is plain decoding's next token (the window is that decoding)
            diff += (0..t).filter(|&r| pk[r].0 != base[at + r]).count();
            m.commit(1).unwrap();
            m.g.sync().unwrap();
            let s1 = m.expert_stats().unwrap();
            if i >= 4 {
                wall += t0.elapsed().as_secs_f64();
                picks += s1.1 - s0.1;
                busy += s1.2 - s0.2;
            }
        }
        unsafe { cudarc::driver::sys::cuProfilerStop() };
        eprintln!(
            "vprof T{t}: {:.2} ms per pass (verify + pick + commit, synced); CPU experts per pass: {:.0} picks, {:.2} ms busy ({:.1} us per pick); {n} passes; {diff} row picks differ from plain decoding",
            wall * 1e3 / n as f64,
            picks as f64 / n as f64,
            busy * 1e3 / n as f64,
            busy * 1e6 / picks.max(1) as f64
        );
    }
}

/// (lookups, misses, tier swaps) since the given expert_lookups / tier_stats readings
fn lookups(m: &QwenGpu, l0: Option<(u64, u64)>, t0: Option<luma::qwen::gpu::tier::TierStats>) -> (u64, u64, u64) {
    let (a, b) = (l0.unwrap_or_default(), m.expert_lookups().unwrap_or_default());
    let sw = match (t0, m.tier_stats()) {
        (Some(x), Some(y)) => y.swaps - x.swaps,
        _ => 0,
    };
    (b.0 - a.0, b.1 - a.1, sw)
}

#[test]
#[ignore]
fn spec_decode() {
    // "path[@len][:n][#runs],..." (n default QWEN_SPEC_N; @len: the file's first len tokens; runs `+`-separated)
    let n_def: usize = env("QWEN_SPEC_N", 128);
    let cases: Vec<(String, Vec<u32>, usize, Option<String>)> = std::env::var("QWEN_SPEC_PROMPT")
        .unwrap_or_else(|_| default_cases())
        .split(',')
        .filter(|s| !s.is_empty())
        .map(|c| {
            let (c, runs) = c.split_once('#').map_or((c, None), |(c, r)| (c, Some(r.replace('+', ","))));
            let (pl, n) = c.rsplit_once(':').map_or((c, n_def), |(p, n)| (p, n.parse().unwrap()));
            let (p, len) = pl.rsplit_once('@').map_or((pl, usize::MAX), |(p, l)| (p, l.parse().unwrap()));
            let mut t = ids(p);
            t.truncate(len);
            (pl.to_string(), t, n, runs)
        })
        .collect();
    let stop: Vec<u32> = std::env::var("QWEN_SPEC_STOP").unwrap_or_default().split(',').filter(|s| !s.is_empty()).map(|s| s.parse().unwrap()).collect();
    let need = cases.iter().map(|c| c.1.len() + c.2).max().unwrap();
    let threads: usize = env("QW_CPU_THREADS", 12);
    let gg = Gguf::open(Path::new(&qwen_paths::gguf(1))).unwrap();
    let opts = Opts {
        max_ctx: (need.max(env::<usize>("QWEN_TRACE_MAXCTX", 0) + env::<usize>("QWEN_TRACE_N", 0)) + 64).next_multiple_of(256),
        expert_gb: env("QWEN_SPEC_EXPERT_GB", 15.0),
        profile: Some(std::env::var("QWEN_SPEC_PROFILE").unwrap_or_else(|_| qwen_paths::profile()).into()),
        cpu_threads: threads,
        load_threads: env("QW_LOAD_THREADS", 8),
        images: env::<usize>("QWEN_SPEC_IMAGES", 0) == 1,
        ..Default::default()
    };
    let mut m = QwenGpu::new(&gg, 0, &opts, false).unwrap();
    ram("after load");
    let vocab = DraftVocab::load(Path::new(&qwen_paths::draft_vocab())).unwrap();
    let mut mtp = QwenMtp::load(&m.g, Path::new(&format!("{M}/mtp/rt")), &gg, vocab, DEFAULT_WINDOW).unwrap();
    mtp.set_mrope(m.mtab_ptr());
    let picker = Picker::new(&m.g, 8).unwrap();
    if let Ok(dir) = std::env::var("QWEN_SPEC_TRACE") {
        trace(&mut m, &picker, &dir);
    }
    if let Ok(n) = std::env::var("QWEN_SPEC_VPROF") {
        for c in &cases {
            eprintln!("vprof {}: {} tokens", c.0, c.1.len());
            vprof(&mut m, &picker, &c.1, n.parse().unwrap());
        }
    }
    // QWEN_SPEC_COST_TABLE "T1,T2,..;T1,..;T1,..": the cost rule's starting round ms per context bucket (Strata
    // STRATA_SPEC_COST_TABLE); policy "cost" uses it, "cost0" starts from nothing
    let mut cost_seed = [[0f32; 8]; 3];
    for (b, list) in std::env::var("QWEN_SPEC_COST_TABLE").unwrap_or_default().split(';').take(3).enumerate() {
        for (i, v) in list.split(',').filter(|s| !s.is_empty()).take(8).enumerate() {
            cost_seed[b][i] = v.parse().unwrap();
        }
    }
    let base_cfg = SpecCfg { max_drafts: env("QWEN_SPEC_DRAFTS", 7), min_p: env("QWEN_SPEC_MINP", 0.70), cost_seed, prof: std::env::var("QWEN_SPEC_PROF").is_ok_and(|v| v == "1"), ..SpecCfg::default() };
    let def_tier = std::env::var("QWEN_SPEC_TIER").unwrap_or_else(|_| "off".into());
    let policies: Vec<String> = std::env::var("QWEN_SPEC_POLICY").unwrap_or_else(|_| "auto".into()).split(',').filter(|s| !s.is_empty()).map(str::to_string).collect();
    let sampled = Sampling { temperature: 1.0, top_k: 20, top_p: 0.95, min_p: 0.0, seed: 1, ..Sampling::greedy() };
    let instruct = Sampling { temperature: 0.7, top_k: 20, top_p: 0.8, presence_penalty: 1.5, penalty_last_n: 64, ..sampled };
    let parse_runs = |list: &str| -> Vec<(&'static str, Sampling)> {
        list.split(',')
            .map(|r| match r {
                "greedy" => ("greedy", Sampling::greedy()),
                "sampled" => ("sampled", sampled),
                "instruct" => ("instruct", instruct),
                x => panic!("QWEN_SPEC_RUNS: {x}?"),
            })
            .collect()
    };
    let def_runs = parse_runs(&std::env::var("QWEN_SPEC_RUNS").unwrap_or_else(|_| "greedy".into()));
    let tier_note = |m: &QwenGpu, t0: Option<luma::qwen::gpu::tier::TierStats>, rounds: usize| -> String {
        match (m.tier_stats(), t0) {
            (Some(b), Some(a)) => format!(
                "; tier {}: {} copies ({} fills; {} skipped: no region) at {} boundaries, host {:.2} ms per round (decide {:.2}, upload {:.2}, after the launch {:.2})",
                m.tier_cfg().unwrap(),
                b.swaps - a.swaps,
                b.fills - a.fills,
                b.skipped - a.skipped,
                b.boundaries - a.boundaries,
                (b.secs - a.secs) * 1e3 / rounds.max(1) as f64,
                (b.decide_secs - a.decide_secs) * 1e3 / rounds.max(1) as f64,
                (b.upload_secs - a.upload_secs) * 1e3 / rounds.max(1) as f64,
                (b.flush_secs - a.flush_secs) * 1e3 / rounds.max(1) as f64
            ),
            _ => String::new(),
        }
    };
    let mut fails: Vec<String> = vec![];
    // QWEN_SPEC_NOPLAIN=1: speed rounds only, no plain decoding (spec == plain unchecked: column 2)
    let noplain = std::env::var("QWEN_SPEC_NOPLAIN").is_ok_and(|v| v == "1");
    let image = std::env::var("QWEN_SPEC_IMAGE").ok().map(|s| {
        let (p, st) = s.rsplit_once('@').expect("QWEN_SPEC_IMAGE=<file>@<start>");
        sve_image(p, st.parse().unwrap())
    });
    for (prompt_path, prompt, n, case_runs) in &cases {
    let (prompt, n) = (prompt.as_slice(), *n);
    // the case's images (every run of the case, plain and speculative, decodes over the same table)
    let imgs = Arc::new(if prompt.contains(&IMAGE_PAD) { vec![image.clone().expect("a prompt with image pads: QWEN_SPEC_IMAGE")] } else { vec![] });
    m.set_images(prompt, &imgs).unwrap();
    eprintln!("prompt {prompt_path}: {} tokens ({} image cells), {n} new, {threads} CPU threads, {} GiB experts in VRAM", prompt.len(), imgs.iter().map(|i| i.len()).sum::<usize>(), opts.expert_gb);
    let runs = case_runs.as_deref().map_or_else(|| def_runs.clone(), parse_runs);
    for &(name, s) in &runs {
        // plain decoding per tier (generated when a policy first needs it)
        let mut bases: HashMap<String, Vec<u32>> = HashMap::new();
        for pol in &policies {
            let (pol, tier) = match pol.split_once('@') {
                Some((p, t)) => (p.to_string(), t.to_string()),
                None => (pol.clone(), def_tier.clone()),
            };
            if noplain && !bases.contains_key(&tier) {
                bases.insert(tier.clone(), vec![]);
            }
            if !bases.contains_key(&tier) {
                set_variant(&mut m, &tier);
                // a warm-up of each path first (graph captures, first-touch of the CPU arena pages), not timed
                m.reset().unwrap();
                generate(&mut m, None, &picker, &prompt[..prompt.len().min(64)], 8, &[], &s, &base_cfg).unwrap();
                m.reset().unwrap();
                let (t0, l0) = (m.tier_stats(), m.expert_lookups());
                let (base, sb) = generate(&mut m, None, &picker, &prompt, n, &stop, &s, &base_cfg).unwrap();
                let (lk, ms, sw) = lookups(&m, l0, t0);
                eprintln!(
                    "{name}@{tier}: base {:.2} tok/s ({} tokens in {:.2} s; prompt {:.1} s, out fnv {:016x}); CPU experts per token: {:.0} picks, {:.2} ms busy; hit rate {:.1}%{}",
                    (base.len() - 1) as f64 / sb.decode_s,
                    base.len(),
                    sb.decode_s,
                    sb.prompt_s,
                    fnv(&base),
                    sb.cpu_picks as f64 / sb.rounds as f64,
                    sb.cpu_busy_s * 1e3 / sb.rounds as f64,
                    100.0 * (1.0 - ms as f64 / lk.max(1) as f64),
                    tier_note(&m, t0, sb.rounds)
                );
                eprintln!("row\t{prompt_path}\t{name}\tplain@{tier}\t{}\t{:.5}\t{}\t0\t0\t{:.4}\t1\t0\t0\t{}\t{lk}\t{ms}\t{sw}", base.len() - 1, sb.decode_s, sb.rounds, sb.prompt_s, sb.cpu_picks);
                bases.insert(tier.clone(), base);
                ram(&format!("after {name}@{tier} plain"));
            }
            if pol == "plain" {
                // plain decoding with that tier only
                continue;
            }
            let base = &bases[&tier];
            set_variant(&mut m, &tier);
            // "auto" (SpecCfg::auto), "cost", "cost0", "minp" (QWEN_SPEC_MINP) or "minp:<p>"; a `+lk` suffix: with
            // prompt lookup (SpecCfg::lookup)
            let (pname, lookup) = pol.strip_suffix("+lk").map_or((pol.as_str(), false), |p| (p, true));
            let min_p = pname.strip_prefix("minp:").map_or(base_cfg.min_p, |v| v.parse().unwrap());
            let cfg = match pname {
                "auto" => SpecCfg { max_drafts: base_cfg.max_drafts, prof: base_cfg.prof, lookup, ..SpecCfg::auto(&s) },
                "cost" => SpecCfg { cost: true, lookup, ..base_cfg },
                "cost0" => SpecCfg { cost: true, cost_seed: [[0.0; 8]; 3], lookup, ..base_cfg },
                _ => SpecCfg { min_p, lookup, ..base_cfg },
            };
            m.reset().unwrap();
            generate(&mut m, Some(&mut mtp), &picker, &prompt[..prompt.len().min(64)], 16, &[], &s, &cfg).unwrap();
            m.reset().unwrap();
            let (t0, l0) = (m.tier_stats(), m.expert_lookups());
            let (spec, ss) = generate(&mut m, Some(&mut mtp), &picker, &prompt, n, &stop, &s, &cfg).unwrap();
            let (lk, ms, sw) = lookups(&m, l0, t0);
            let same = base.iter().zip(&spec).take_while(|(a, b)| a == b).count();
            eprintln!(
                "{name} {pol}@{tier}: spec {:.2} tok/s; {:.3} tokens/round over {} rounds; drafts {} made, {} verified, {} accepted ({:.1}% of verified); lookup rounds {} ({} accepted); per round: draft {:.2} ms, verify+pick {:.2} ms, commit {:.2} ms, total {:.2} ms{}{}",
                (spec.len() - 1) as f64 / ss.decode_s,
                ss.tokens_per_round(),
                ss.rounds,
                ss.drafted,
                ss.verified,
                ss.accepted,
                100.0 * ss.accepted as f64 / ss.verified.max(1) as f64,
                ss.lookup_rounds,
                ss.lookup_acc,
                per_round(&ss, ss.draft_s),
                per_round(&ss, ss.verify_s),
                per_round(&ss, ss.commit_s),
                per_round(&ss, ss.decode_s),
                if cfg.prof { " (commit synced)" } else { "" },
                tier_note(&m, t0, ss.rounds)
            );
            eprintln!(
                "row\t{prompt_path}\t{name}\t{pol}@{tier}\t{}\t{:.5}\t{}\t{}\t{}\t{:.4}\t{}\t{}\t{}\t{}\t{lk}\t{ms}\t{sw}",
                spec.len() - 1,
                ss.decode_s,
                ss.rounds,
                ss.accepted,
                ss.verified,
                ss.prompt_s,
                if noplain { 2 } else { (*base == spec) as u8 },
                ss.lookup_rounds,
                ss.lookup_acc,
                ss.cpu_picks
            );
            let wins: Vec<String> = (1..9)
                .filter(|&w| ss.windows[w] > 0)
                .map(|w| format!("T{w}: {} rounds, {:.2} acc, {:.1} ms", ss.windows[w], ss.win_acc[w] as f64 / ss.windows[w] as f64, ss.win_verify_s[w] * 1e3 / ss.windows[w] as f64))
                .collect();
            eprintln!("  windows (verify+pick ms): {}", wins.join(", "));
            eprintln!(
                "  CPU experts per round: {:.0} picks, {:.2} ms busy; hit rate {:.1}%; outputs equal for {same}/{} tokens; out fnv {:016x}",
                ss.cpu_picks as f64 / ss.rounds as f64,
                ss.cpu_busy_s * 1e3 / ss.rounds as f64,
                100.0 * (1.0 - ms as f64 / lk.max(1) as f64),
                base.len(),
                fnv(&spec)
            );
            if same < base.len() && !noplain {
                eprintln!("  base: {:?}\n  spec: {:?}", &base[same.saturating_sub(4)..base.len().min(same + 12)], &spec[same.saturating_sub(4)..spec.len().min(same + 12)]);
            }
            if *base != spec && !noplain {
                fails.push(format!("{prompt_path} {name} {pol}@{tier}"));
            }
        }
    }
    }
    m.set_tier(None).unwrap();
    assert!(fails.is_empty(), "speculative output differs from plain decoding: {fails:?}");
}
