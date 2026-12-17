#![cfg(feature = "cuda")]
//! The hc mixer kernels alone (QwenGpu::bench_hc_mix): microseconds per mixer for T = 1..8 rows with the f32
//! CUDA-core kernels (qw_mix_a / _a4 / qw_mix_b) and the tensor-core ones (qw_mixm_a / qw_mixm_b), on the residual a
//! real 8-token verify pass leaves, and how far the two kernels' outputs differ (max |a - b| / max |a| of h and lo).
//! cargo test --release --features cuda --test gpu_qwen_mix -- --ignored --nocapture
//! Env: QWEN_MIX_LAYER (10), QWEN_MIX_ITERS (300); the model QWEN_DATA, QWEN_SHARED (tests/qwen_paths/mod.rs).
use luma::gguf::Gguf;
use luma::qwen::gpu::{Opts, QwenGpu};
use std::path::Path;

mod qwen_paths;

fn env<T: std::str::FromStr>(k: &str, d: T) -> T {
    std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d)
}

fn rel(a: &[f32], b: &[f32]) -> f64 {
    let mx = a.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-30);
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max) as f64 / mx as f64
}

#[test]
#[ignore]
fn hc_mix_bench() {
    let gg = Gguf::open(Path::new(&qwen_paths::gguf(1))).unwrap();
    let opts = Opts { max_ctx: 1024, profile: Some(qwen_paths::profile().into()), ..Default::default() };
    let mut m = QwenGpu::new(&gg, 0, &opts, false).unwrap();
    let toks: Vec<u32> = (0..8).map(|i| 1000 + 37 * i).collect();
    m.verify(&toks).unwrap();
    m.commit(8).unwrap();
    m.g.sync().unwrap();
    let (l, it) = (env("QWEN_MIX_LAYER", 10usize), env("QWEN_MIX_ITERS", 300usize));
    for side in [0usize, 1] {
        for t in [1usize, 2, 3, 4, 8] {
            let mut r = vec![];
            for mix in [false, true] {
                m.set_mix_mma(mix).unwrap();
                let o = m.bench_hc_mix(l, side, t, it).unwrap();
                r.push((o.0, o.1, o.2));
            }
            eprintln!(
                "layer {l} side {side} T={t}: f32 kernels {:.1} us, tensor cores {:.1} us; outputs h {:.2e}, lo {:.2e} (max rel diff)",
                r[0].0,
                r[1].0,
                rel(&r[0].1, &r[1].1),
                rel(&r[0].2, &r[1].2)
            );
        }
    }
}

fn bits(a: &[f32]) -> Vec<u32> {
    a.iter().map(|v| v.to_bits()).collect()
}

/// QW_MIXM_CL's kernels (qw_mixm_a_cl_p4 + qw_mixm_b_w_p4) against the opt / _pf ones on qwen35b (D 2048, rank 256):
/// h, lo, inj and rs bit for bit, T = 1..8, both sides of several layers, and microseconds per mixer.
/// QWEN35B_GGUF, QWEN35B_PLE (the engram file); cargo test --release --features cuda --test gpu_qwen_mix
/// hc_mix_cl_exact -- --ignored --nocapture
#[test]
#[ignore]
fn hc_mix_cl_exact() {
    let g = std::env::var("QWEN35B_GGUF").expect("QWEN35B_GGUF");
    let p = std::env::var("QWEN35B_PLE").ok();
    let gg = Gguf::open_with_ple(Path::new(&g), p.as_deref().map(Path::new)).unwrap();
    let opts = Opts { max_ctx: 1024, expert_gb: env("QWEN_MIX_EXPERT_GB", 23.5), kv_int8: true, ..Default::default() };
    let mut m = QwenGpu::new(&gg, 0, &opts, false).unwrap();
    let toks: Vec<u32> = (0..8).map(|i| 1000 + 37 * i).collect();
    m.verify(&toks).unwrap();
    m.commit(8).unwrap();
    m.g.sync().unwrap();
    let nl = m.c.n_layers;
    let it = env("QWEN_MIX_ITERS", 200usize);
    let mut bad = 0;
    for l in [0, 1, 3, nl / 2, nl - 1] {
        for side in [0usize, 1] {
            for t in 1..=8usize {
                let mut r = vec![];
                for cl in [false, true] {
                    m.set_mixm_cl(cl).unwrap();
                    r.push(m.bench_hc_mix(l, side, t, if l == 1 { it } else { 3 }).unwrap());
                }
                let (o, n) = (&r[0], &r[1]);
                let same = [(&o.1, &n.1), (&o.2, &n.2), (&o.3, &n.3), (&o.4, &n.4)].map(|(a, b)| bits(a) == bits(b));
                if same.contains(&false) {
                    bad += 1;
                }
                eprintln!(
                    "layer {l} side {side} T={t}: h/lo/inj/rs identical {same:?} (inj {} floats){}",
                    o.3.len(),
                    if l == 1 { format!("; opt {:.2} us, cl {:.2} us per mixer", o.0, n.0) } else { String::new() }
                );
            }
        }
    }
    assert_eq!(bad, 0, "QW_MIXM_CL kernels differ from the opt kernels");
}
