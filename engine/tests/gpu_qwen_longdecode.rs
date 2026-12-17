#![cfg(feature = "cuda")]
//! Decode after a long batched prefill, one process: the prompt (QWEN_LD_PROMPT, default prefill/long118k.ids) through
//! spec.rs generate() for plain T = 1 decoding and speculative decoding (min_p 0.95 and 0.90), greedy and sampled
//! (temp 1, top_p 0.95, top_k 20, seed 1); each run prefills the prompt again (batched). tok/s, tokens per round,
//! acceptance; spec output must equal plain output.
//! cargo test --release --features cuda --test gpu_qwen_longdecode -- --ignored --nocapture
//! Env: QWEN_LD_N (256), QWEN_LD_CTX (the KV cache's cells; default the prompt + QWEN_LD_N + 64, to 4096s),
//! QWEN_LD_EXPERT_GB (14.5: room for the drafter and 4096-token prefill chunks at 131k),
//! QWEN_LD_MINP (comma list, 0.95,0.90), QWEN_LD_AUTO=1 (also SpecCfg::auto), QWEN_LD_TIER (the adaptive tier for every
//! run: `off` or gpu::tier::TierCfg::parse's spec), QWEN_LD_RUNS (comma list of greedy, sampled = the model card's thinking set,
//! instruct = temp 0.7 / top_p 0.8 / top_k 20 / presence penalty 1.5 over the last 64 reply tokens; default
//! greedy,sampled), QWEN_LD_LENS (comma list of prompt prefix lengths, each optionally `/nolend` = a prefill that does
//! not borrow the expert store's VRAM; default the whole prompt), QW_CPU_THREADS (14), QW_LOAD_THREADS (8),
//! QW_PREFILL_CHUNK (4096). A failing run is reported and the next one runs. Inputs: QWEN_DATA, QWEN_SHARED,
//! QWEN_FIXTURES (tests/qwen_paths/mod.rs).
use luma::gguf::Gguf;
use luma::qwen::gpu::tier::TierCfg;
use luma::qwen::gpu::{Opts, QwenGpu};
use luma::qwen::spec::{SpecCfg, generate};
use luma::qwen_mtp::{DEFAULT_WINDOW, DraftVocab, Picker, QwenMtp, Sampling};
use std::path::Path;

mod qwen_paths;
use qwen_paths::{DATA as M, FIXTURES as W};

fn env<T: std::str::FromStr>(k: &str, d: T) -> T {
    std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d)
}

#[test]
#[ignore]
fn long_decode() {
    let path = std::env::var("QWEN_LD_PROMPT").unwrap_or_else(|_| format!("{W}/prefill/long118k.ids"));
    let full: Vec<u32> = std::fs::read_to_string(&path).unwrap().split(|c: char| c == ',' || c.is_whitespace()).filter(|s| !s.is_empty()).map(|s| s.parse().unwrap()).collect();
    let lens: Vec<(usize, bool)> = std::env::var("QWEN_LD_LENS")
        .unwrap_or_default()
        .split(',')
        .filter(|s| !s.is_empty())
        .map(|s| {
            let (n, nolend) = s.strip_suffix("/nolend").map_or((s, false), |n| (n, true));
            (n.parse::<usize>().unwrap().min(full.len()), nolend)
        })
        .collect();
    let lens = if lens.is_empty() { vec![(full.len(), false)] } else { lens };
    let n: usize = env("QWEN_LD_N", 256);
    let gg = Gguf::open(Path::new(&qwen_paths::gguf(1))).unwrap();
    let longest = lens.iter().map(|l| l.0).max().unwrap();
    let opts = Opts {
        max_ctx: env("QWEN_LD_CTX", (longest + n + 64).next_multiple_of(4096)),
        kv_int8: true,
        expert_gb: env("QWEN_LD_EXPERT_GB", 14.5),
        profile: Some(qwen_paths::profile().into()),
        cpu_threads: env("QW_CPU_THREADS", 14),
        load_threads: env("QW_LOAD_THREADS", 8),
        ..Default::default()
    };
    let mut m = QwenGpu::new(&gg, 0, &opts, false).unwrap();
    let vocab = DraftVocab::load(Path::new(&qwen_paths::draft_vocab())).unwrap();
    let mut mtp = QwenMtp::load(&m.g, Path::new(&format!("{M}/mtp/rt")), &gg, vocab, DEFAULT_WINDOW).unwrap();
    let picker = Picker::new(&m.g, 8).unwrap();
    let tier = std::env::var("QWEN_LD_TIER").ok().filter(|t| t != "off" && !t.is_empty()).map(|t| TierCfg::parse(&t).unwrap());
    m.set_tier(tier).unwrap();
    let minps: Vec<f32> = std::env::var("QWEN_LD_MINP").unwrap_or_else(|_| "0.95,0.90".into()).split(',').filter(|s| !s.is_empty()).map(|s| s.parse().unwrap()).collect();
    let sampled = Sampling { temperature: 1.0, top_k: 20, top_p: 0.95, min_p: 0.0, seed: 1, ..Sampling::greedy() };
    let instruct = Sampling { temperature: 0.7, top_k: 20, top_p: 0.8, presence_penalty: 1.5, penalty_last_n: 64, ..sampled };
    let runs: Vec<(&str, Sampling)> = std::env::var("QWEN_LD_RUNS")
        .unwrap_or_else(|_| "greedy,sampled".into())
        .split(',')
        .map(|r| match r {
            "greedy" => ("greedy", Sampling::greedy()),
            "sampled" => ("sampled", sampled),
            "instruct" => ("instruct", instruct),
            x => panic!("QWEN_LD_RUNS: {x}?"),
        })
        .collect();
    let lend_env: Vec<(&str, Option<String>)> = ["QW_PREFILL_LEND_MIN", "QW_PREFILL_MID_MIN"].iter().map(|&k| (k, std::env::var(k).ok())).collect();
    let mut ok = true;
    for &(len, nolend) in &lens {
        let prompt = &full[..len];
        // the prefill reads QW_PREFILL_LEND_MIN / QW_PREFILL_MID_MIN per call
        for (k, v) in &lend_env {
            match (nolend, v) {
                (true, _) => unsafe { std::env::set_var(k, usize::MAX.to_string()) },
                (false, Some(v)) => unsafe { std::env::set_var(k, v) },
                (false, None) => unsafe { std::env::remove_var(k) },
            }
        }
        eprintln!(
            "prompt {path}: {len} tokens{}, {n} new; max_ctx {}, int8 KV, {} GiB experts, {} CPU threads, tier {}",
            if nolend { " (prefill without lending)" } else { "" },
            opts.max_ctx,
            opts.expert_gb,
            opts.cpu_threads,
            tier.map_or("off".into(), |t| t.to_string())
        );
        for &(name, ref s) in &runs {
            let base_cfg = SpecCfg::default();
            m.reset().unwrap();
            let (base, sb) = match generate(&mut m, None, &picker, prompt, n, &[], s, &base_cfg) {
                Ok(r) => r,
                Err(e) => {
                    eprintln!("{name} plain: FAILED: {e:#}");
                    ok = false;
                    continue;
                }
            };
            let h = base.iter().fold(0xcbf29ce484222325u64, |h, &x| (h ^ x as u64).wrapping_mul(0x100000001b3));
            eprintln!("VRAM free after plain: {:.0} MB", m.g.mem_info().unwrap().0 as f64 / 1e6);
            eprintln!("{name} plain: {:.2} tok/s ({} tokens in {:.2} s; prompt {:.1} s = {:.0} tok/s); output hash {h:016x}", (base.len() - 1) as f64 / sb.decode_s, base.len(), sb.decode_s, sb.prompt_s, len as f64 / sb.prompt_s);
            let mut cfgs: Vec<(String, SpecCfg)> = minps.iter().map(|&min_p| (format!("min_p {min_p}"), SpecCfg { min_p, ..base_cfg })).collect();
            if env("QWEN_LD_AUTO", 0) == 1 {
                cfgs.push(("auto".into(), SpecCfg::auto(s)));
            }
            for (label, cfg) in &cfgs {
                m.reset().unwrap();
                let (spec, ss) = match generate(&mut m, Some(&mut mtp), &picker, prompt, n, &[], s, cfg) {
                    Ok(r) => r,
                    Err(e) => {
                        eprintln!("{name} spec {label}: FAILED: {e:#} (VRAM free {:.0} MB)", m.g.mem_info().unwrap().0 as f64 / 1e6);
                        ok = false;
                        continue;
                    }
                };
                eprintln!("VRAM free after spec: {:.0} MB", m.g.mem_info().unwrap().0 as f64 / 1e6);
                let same = base.iter().zip(&spec).take_while(|(a, b)| a == b).count();
                eprintln!(
                    "{name} spec {label}: {:.2} tok/s ({:.2}x plain); {:.3} tokens/round over {} rounds; drafts {} verified, {} accepted ({:.1}%); output equal to plain for {same}/{}",
                    (spec.len() - 1) as f64 / ss.decode_s,
                    sb.decode_s / ss.decode_s * (spec.len() - 1) as f64 / (base.len() - 1) as f64,
                    ss.tokens_per_round(),
                    ss.rounds,
                    ss.verified,
                    ss.accepted,
                    100.0 * ss.accepted as f64 / ss.verified.max(1) as f64,
                    base.len()
                );
                ok &= spec == base;
            }
        }
    }
    assert!(ok, "a run failed, or speculative output differs from plain decoding");
}
