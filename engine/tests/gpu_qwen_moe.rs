#![cfg(feature = "cuda")]
//! [qwen4exp] routed-expert MoE at qwen4exp's decode / MTP-verify shapes (dim 2560, inter 640, top-10 of 512,
//! T = 1..9) on real expert matrices from the model GGUF:
//!   - GPU: GpuExperts::run_device_fast with every pick resident, us / layer and GB/s of expert bytes, per kernel
//!   - CPU: CpuMoe::forward for 1..10 missed experts, 16 threads and the 15 non-host cores, RAM GB/s (experts rotate
//!     through all 512 of the layer so the reads come from DRAM, not L3)
//! Skips when the model is absent: LUMA_QWEN_GGUF (the first shard), else QWEN_DATA (tests/qwen_paths/mod.rs).
use luma::cpu::moe::{CpuMoe, ExpertW, NO_TAILS};
use luma::cpu::pool::Pool;
use luma::experts::{ExpCfg, GpuExperts, RawExpert};
use luma::gguf::{GType, Gguf};
use luma::gpu::*;
use std::path::PathBuf;
use std::time::{Duration, Instant};

mod qwen_paths;

const DIM: usize = 2560;
const INTER: usize = 640;
const K: usize = 10;

fn model() -> Option<Gguf> {
    let Some(p) = std::env::var("LUMA_QWEN_GGUF").ok().or_else(|| qwen_paths::DATA.get().map(|_| qwen_paths::gguf(1))) else {
        eprintln!("skipping: LUMA_QWEN_GGUF / QWEN_DATA not set");
        return None;
    };
    let p = PathBuf::from(p);
    if !p.exists() {
        eprintln!("skipping: {} not found", p.display());
        return None;
    }
    Some(Gguf::open(&p).unwrap())
}

/// (type, bytes of one expert) of blk.l.ffn_{role}_exps
fn role<'a>(m: &'a Gguf, l: usize, r: &str) -> (GType, usize, &'a [u8]) {
    let t = m.get(&format!("blk.{l}.ffn_{r}_exps.weight")).unwrap();
    let n = t.dims[1] as usize * t.ty.row_bytes(t.dims[0] as usize);
    (t.ty, n, m.bytes(t))
}

/// the layers covering qwen4exp's (gate / up, down) type pairs: IQ2_S / IQ4_NL, IQ2_S / Q2_0, IQ3_XXS / IQ4_NL,
/// IQ4_XS / IQ4_NL
fn layers(m: &Gguf) -> Vec<usize> {
    let ty = |l: usize, r: &str| m.get(&format!("blk.{l}.ffn_{r}_exps.weight")).map(|t| t.ty).ok();
    let mut out = vec![];
    for (g, d) in [(GType::Iq2S, GType::Iq4Nl), (GType::Iq2S, GType::Q2_0), (GType::Iq3Xxs, GType::Iq4Nl), (GType::Iq4Xs, GType::Iq4Nl)] {
        if let Some(l) = (0..48).find(|&l| ty(l, "gate") == Some(g) && ty(l, "down") == Some(d)) {
            out.push(l);
        }
    }
    out
}

fn rng(s: &mut u64) -> u64 {
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    *s
}

#[test]
fn qwen_moe_gpu_bench() {
    let Some(m) = model() else { return };
    let g = Gpu::new(0).unwrap();
    // [qwen4exp-spec4] LUMA_MOE_NE experts per layer (16), resident; T up to 8 (verify windows)
    let ne: usize = std::env::var("LUMA_MOE_NE").ok().and_then(|v| v.parse().ok()).unwrap_or(16);
    for l in layers(&m) {
        let ((gt, gn, gb), (_, _, ub), (dt, dn, db)) = (role(&m, l, "gate"), role(&m, l, "up"), role(&m, l, "down"));
        let items: Vec<((usize, usize), RawExpert)> = (0..ne)
            .map(|e| ((0, e), RawExpert { gate: &gb[e * gn..(e + 1) * gn], up: &ub[e * gn..(e + 1) * gn], down: &db[e * dn..(e + 1) * dn], gu: gt, dn: dt }))
            .collect();
        let c = ExpCfg { n_layers: 1, n_experts: ne, inter: INTER, dim: DIM, lim: f32::INFINITY };
        let st = GpuExperts::build(&g, c, &items, true).unwrap();
        let per_expert = 2 * gn + dn;
        for t in [1usize, 2, 3, 4, 6, 8] {
            let mut seed = 0x1234_5678u64 ^ t as u64;
            // each token picks 10 distinct experts of the 16; T > 1 tokens overlap (MTP verify windows share many)
            let mut sel = vec![0i32; t * K];
            for tt in 0..t {
                let mut p: Vec<i32> = vec![];
                while p.len() < K {
                    let e = (rng(&mut seed) % ne as u64) as i32;
                    if !p.contains(&e) {
                        p.push(e);
                    }
                }
                sel[tt * K..(tt + 1) * K].copy_from_slice(&p);
            }
            let uniq = {
                let mut u = sel.clone();
                u.sort();
                u.dedup();
                u.len()
            };
            let wts: Vec<f32> = (0..t * K).map(|i| 0.05 + (i % 7) as f32 * 0.01).collect();
            let x: Vec<f32> = (0..t * DIM).map(|i| ((i * 37 % 101) as f32 - 50.0) / 50.0).collect();
            g.htod_sync(st.sel.ptr, &sel).unwrap();
            g.htod_sync(st.wts.ptr, &wts).unwrap();
            g.htod_sync(st.x.ptr, &x).unwrap();
            let run = || st.run_device_fast(&g, 0, st.sel.ptr, st.wts.ptr, K, t, st.x.ptr, st.out.ptr).unwrap();
            run();
            g.sync().unwrap();
            let (a, b) = (g.timed_event().unwrap(), g.timed_event().unwrap());
            let it = 200;
            g.record(a, false).unwrap();
            for _ in 0..it {
                run();
            }
            g.record(b, false).unwrap();
            g.sync().unwrap();
            let us = g.elapsed_ms(a, b).unwrap() as f64 * 1000.0 / it as f64;
            let bytes = (uniq * per_expert) as f64;
            // [qwen4exp-spec4] the outputs' FNV-1a hash: kernel changes meant to keep the arithmetic compare across builds
            let out: Vec<f32> = g.download(st.out.ptr, t * DIM).unwrap();
            let h = out.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, v| (h ^ v.to_bits() as u64).wrapping_mul(0x100_0000_01b3));
            eprintln!("GPU blk.{l} {gt:?}/{dt:?} T={t}: {us:.1} us/layer, {uniq} experts touched ({:.2} MB), {:.0} GB/s, out fnv {h:016x}", bytes / 1e6, bytes / us / 1e3);
        }
    }
}

#[test]
fn qwen_moe_cpu_bench() {
    let Some(m) = model() else { return };
    let ncpu = std::thread::available_parallelism().unwrap().get();
    let l = layers(&m)[0];
    let ((gt, gn, gb), (_, _, ub), (dt, dn, db)) = (role(&m, l, "gate"), role(&m, l, "up"), role(&m, l, "down"));
    // fault the layer's expert pages in once (page cache -> RAM), so later reads are DRAM, not disk
    let mut sum = 0u64;
    for s in [gb, ub, db] {
        for p in s.chunks(4096) {
            sum = sum.wrapping_add(p[0] as u64);
        }
    }
    std::hint::black_box(sum);
    let per_expert = 2 * gn + dn;
    // [box rule] at most 8 pool threads until the hybrid decode is cleared at more; LUMA_MOE_THREADS overrides
    let nt: usize = std::env::var("LUMA_MOE_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(8);
    for (name, cpus) in [(format!("{nt} threads (cores 0-{})", nt - 1), (0..nt).collect::<Vec<usize>>())] {
        if ncpu < nt {
            eprintln!("skipping CPU bench: {ncpu} CPUs");
            return;
        }
        let mut cm = CpuMoe::new(Pool::new(&cpus, Duration::from_millis(5)));
        for t in [1usize, 2, 4, 9] {
            for nmiss in [1usize, 2, 4, 6, 8, 10] {
                let x: Vec<f32> = (0..t * DIM).map(|i| ((i * 37 % 101) as f32 - 50.0) / 50.0).collect();
                let w = vec![0.1f32; nmiss * t];
                let mut out = vec![0f32; t * DIM];
                let mut e0 = 0usize;
                let mut call = |cm: &mut CpuMoe, e0: &mut usize| {
                    let ex: Vec<ExpertW> = (0..nmiss)
                        .map(|i| {
                            let e = (*e0 + i) % 512;
                            ExpertW { gu: gt, gate: &gb[e * gn..(e + 1) * gn], up: &ub[e * gn..(e + 1) * gn], dn: dt, down: &db[e * dn..(e + 1) * dn], tails: NO_TAILS }
                        })
                        .collect();
                    *e0 = (*e0 + nmiss) % 512;
                    out.fill(0.0);
                    cm.forward(&ex, DIM, &x, t, &w, &mut out);
                };
                for _ in 0..20 {
                    call(&mut cm, &mut e0);
                }
                let it = 200;
                let t0 = Instant::now();
                for _ in 0..it {
                    call(&mut cm, &mut e0);
                }
                let us = t0.elapsed().as_secs_f64() * 1e6 / it as f64;
                let bytes = (nmiss * per_expert) as f64;
                eprintln!("CPU {name} blk.{l} {gt:?}/{dt:?} T={t} misses={nmiss}: {us:.1} us/layer, {:.0} GB/s", bytes / us / 1e3);
            }
        }
    }
}
