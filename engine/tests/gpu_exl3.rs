#![cfg(feature = "cuda")]
//! EXL3 mul1 experts on the GPU (kernels/t16.cuh m1d_gemv_*, dequant_m1_f16):
//! - m1d_gemv, the decode store's GEMV, equals the CPU kernel (m1k::gemv_groups) per k-split bit for bit: random
//!   matrices at K 1.5 / 2 / 2.5 / 3 and the real ones of LUMA_EXL3_DATA (quant/exl3_oracle.py), several picks per call;
//! - dequant_m1_f16 (stored and repacked layouts) equals t16::decode_inner, and on real matrices exllamav3's own
//!   reconstruct, bit for bit;
//! - prefill (t16_pre, gemm_f16 on dequant_m1_f16, t16_post) and the decode store (run_device_fast) against the f32
//!   reference forward (int8 activations / f16 GEMM error).
mod exl3_common;
use luma::cpu::m1k;
use luma::cpu::t16k::{Act, scales};
use luma::experts::{ExpCfg, GpuExperts, RawExpert, repack};
use luma::gguf::GType;
use luma::gpu::*;
use luma::t16;

fn rng(seed: &mut u64) -> u64 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    *seed
}

fn random_matrix(ty: GType, k: usize, n: usize, seed: &mut u64) -> Vec<u8> {
    let tb = t16::trellis_bytes(t16::k2(ty).unwrap(), k, n);
    let mut v: Vec<u8> = (0..t16::matrix_bytes(ty, k, n)).map(|_| rng(seed) as u8).collect();
    for c in v[tb..].chunks_exact_mut(2) {
        let s = 0.02 * (0.5 + (rng(seed) % 1000) as f32 / 1000.0) * if rng(seed) % 2 == 0 { 1.0 } else { -1.0 };
        c.copy_from_slice(&half::f16::from_f32(s).to_le_bytes());
    }
    v
}

fn rel_rms(got: &[f32], want: &[f32]) -> f32 {
    let rms = |v: &[f32]| (v.iter().map(|a| (*a as f64).powi(2)).sum::<f64>() / v.len() as f64).sqrt() as f32;
    let d: Vec<f32> = want.iter().zip(got).map(|(a, b)| a - b).collect();
    rms(&d) / rms(want)
}

/// m1d_gemv on `mats` (each a k x n matrix of type ty, as role 0 of expert e = its index in one layer) for `picks`
/// (expert ids) with the activations `acts` (one per pick), S k-splits, against m1k::gemv_groups per split: the
/// number of differing outputs
fn gemv_mismatches(g: &Gpu, ty: GType, k: usize, n: usize, mats: &[&[u8]], picks: &[usize], acts: &[Act], s: usize) -> usize {
    let k2 = t16::k2(ty).unwrap();
    let mb = t16::matrix_bytes(ty, k, n);
    let al = mb.next_multiple_of(256);
    let (base, stage) = (g.alloc(al * mats.len()).unwrap(), g.alloc(mb).unwrap());
    for (e, m) in mats.iter().enumerate() {
        g.htod_sync(stage.ptr, m).unwrap();
        repack(g, ty, stage.ptr, base.ptr + (e * al) as u64, n, k).unwrap();
    }
    // ExpSlot {u64 gate, up, down; i32 gu, dn}: one layer, mats.len() experts, role 0 = gate
    let id = 2000 + ty as u32;
    let tab: Vec<u8> = (0..mats.len())
        .flat_map(|e| {
            let o = (e * al) as u64;
            [o.to_le_bytes(), o.to_le_bytes(), o.to_le_bytes()].concat().into_iter().chain(id.to_le_bytes()).chain(id.to_le_bytes())
        })
        .collect();
    let groups = k / 256;
    let xp: Vec<i32> = acts.iter().flat_map(|a| a.x4[..k / 2].iter().copied()).collect();
    let xd: Vec<f32> = acts.iter().flat_map(|a| a.d[..groups].iter().copied()).collect();
    let xs: Vec<i32> = acts.iter().flat_map(|a| a.s[..groups].iter().copied()).collect();
    let sel: Vec<i32> = picks.iter().map(|&e| e as i32).collect();
    let (tb, xpb, xdb, xsb, selb) = (g.upload(&tab).unwrap(), g.upload(&xp).unwrap(), g.upload(&xd).unwrap(), g.upload(&xs).unwrap(), g.upload(&sel).unwrap());
    let np = picks.len();
    let part = g.alloc_zeroed(s * np * n * 4).unwrap();
    let warps = np * (n / 32) * s;
    g.launch(
        g.kernel(&format!("m1d_gemv_{k2}")).unwrap(),
        ((warps as u32).div_ceil(4), 1, 1),
        128,
        0,
        &[Arg::P(xpb.ptr), Arg::P(xdb.ptr), Arg::P(xsb.ptr), Arg::P(selb.ptr), Arg::P(tb.ptr), Arg::P(base.ptr), Arg::I(0), Arg::I(mats.len() as i32), Arg::I(np as i32), Arg::I(1), Arg::I(0), Arg::I(k as i32), Arg::I(n as i32), Arg::I(s as i32), Arg::P(part.ptr)],
    )
    .unwrap();
    let got: Vec<f32> = g.download(part.ptr, s * np * n).unwrap();
    let mut bad = 0;
    for si in 0..s {
        let (g0, g1) = (groups * si / s, groups * (si + 1) / s);
        for (j, &e) in picks.iter().enumerate() {
            let mut want = vec![0f32; n];
            m1k::gemv_groups(mats[e], k2, k, n, &acts[j], 0, n / 16, &mut want, g0, g1);
            bad += want.iter().zip(&got[(si * np + j) * n..][..n]).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        }
    }
    bad
}

/// decode GEMV speed alone (ignored; `--ignored --nocapture gemv_speed`): T16's t16d_gemv next to m1d_gemv at each K,
/// one launch = 6 picks of 16 random experts (GEMV_SPEED_E experts: 1 or 2 keep them L2-resident, the compute alone),
/// gate shape 5120 -> 2304 (S 4) and down shape 2304 -> 5120 (S 3), us per launch (mean of 300, two interleaved rounds)
#[test]
#[ignore]
fn gemv_speed() {
    let g = Gpu::new(0).unwrap();
    let mut seed = 0x0e13_0000_5eed_0006u64;
    for (t16ty, m1ty) in [(GType::T16K15, GType::Exl3M1K15), (GType::T16K2, GType::Exl3M1K2), (GType::T16K25, GType::Exl3M1K25)] {
        for (k, n, s) in [(5120usize, 2304usize, 4usize), (2304, 5120, 3)] {
            let k2 = t16::k2(t16ty).unwrap();
            let groups = k / 256;
            let ne: usize = std::env::var("GEMV_SPEED_E").ok().and_then(|v| v.parse().ok()).unwrap_or(16);
            let picks: Vec<usize> = [3usize, 7, 11, 0, 14, 5].iter().map(|p| p % ne).collect();
            let mut runs: Vec<(&str, u64, u64)> = vec![];
            let mut keep = vec![];
            for ty in [t16ty, m1ty] {
                let mb = t16::matrix_bytes(ty, k, n);
                let al = mb.next_multiple_of(256);
                let (base, stage) = (g.alloc(al * ne).unwrap(), g.alloc(mb).unwrap());
                for e in 0..ne {
                    g.htod_sync(stage.ptr, &random_matrix(ty, k, n, &mut seed)).unwrap();
                    repack(&g, ty, stage.ptr, base.ptr + (e * al) as u64, n, k).unwrap();
                }
                let id = 2000 + ty as u32;
                let tab: Vec<u8> = (0..ne as u64).flat_map(|e| [(e * al as u64).to_le_bytes(); 3].concat().into_iter().chain(id.to_le_bytes()).chain(id.to_le_bytes())).collect();
                let tb = g.upload(&tab).unwrap();
                runs.push((if ty == t16ty { "t16d" } else { "m1d" }, base.ptr, tb.ptr));
                keep.push((base, stage, tb));
            }
            let acts = acts_for(&vec![0x3c00u16.to_le_bytes(); k].concat(), k, picks.len(), &mut seed);
            let xp: Vec<i32> = acts.iter().flat_map(|a| a.x4[..k / 2].iter().copied()).collect();
            let xd: Vec<f32> = acts.iter().flat_map(|a| a.d[..groups].iter().copied()).collect();
            let xs: Vec<i32> = acts.iter().flat_map(|a| a.s[..groups].iter().copied()).collect();
            let sel: Vec<i32> = picks.iter().map(|&e| e as i32).collect();
            let (xpb, xdb, xsb, selb) = (g.upload(&xp).unwrap(), g.upload(&xd).unwrap(), g.upload(&xs).unwrap(), g.upload(&sel).unwrap());
            let part = g.alloc_zeroed(s * picks.len() * n * 4).unwrap();
            let warps = picks.len() * (n / 32) * s;
            let mut tot = vec![0f64; runs.len()];
            for _round in 0..2 {
                for (ri, (v, base, tb)) in runs.iter().enumerate() {
                    let kern = g.kernel(&format!("{v}_gemv_{k2}")).unwrap();
                    let args = [Arg::P(xpb.ptr), Arg::P(xdb.ptr), Arg::P(xsb.ptr), Arg::P(selb.ptr), Arg::P(*tb), Arg::P(*base), Arg::I(0), Arg::I(ne as i32), Arg::I(picks.len() as i32), Arg::I(1), Arg::I(0), Arg::I(k as i32), Arg::I(n as i32), Arg::I(s as i32), Arg::P(part.ptr)];
                    let launch = || g.launch(kern, ((warps as u32).div_ceil(4), 1, 1), 128, 0, &args).unwrap();
                    launch();
                    g.sync().unwrap();
                    let ev = (g.timed_event().unwrap(), g.timed_event().unwrap());
                    g.record(ev.0, false).unwrap();
                    for _ in 0..300 {
                        launch();
                    }
                    g.record(ev.1, false).unwrap();
                    g.sync().unwrap();
                    tot[ri] += g.elapsed_ms(ev.0, ev.1).unwrap() as f64 * 1e3 / 300.0 / 2.0;
                }
            }
            let line: Vec<String> = runs.iter().zip(&tot).map(|(r, us)| format!("{} {us:.1}", r.0)).collect();
            println!("K2 {k2} {k}x{n} S {s}: {} us", line.join("  "));
        }
    }
}

/// dequant_m1_f16 of `w` (stored layout) and of its repack, against `inner` [k][n]: the number of differing weights
fn dequant_mismatches(g: &Gpu, ty: GType, w: &[u8], k: usize, n: usize, inner: &[f32]) -> [usize; 2] {
    let k2 = t16::k2(ty).unwrap();
    let (wb, rp, w16) = (g.alloc(w.len()).unwrap(), g.alloc(w.len()).unwrap(), g.alloc(n * k * 2).unwrap());
    g.htod_sync(wb.ptr, w).unwrap();
    repack(g, ty, wb.ptr, rp.ptr, n, k).unwrap();
    let mut bad = [0usize; 2];
    for (src, repacked) in [(wb.ptr, 0usize), (rp.ptr, 1)] {
        g.launch(g.kernel("dequant_m1_f16").unwrap(), ((k as u32).div_ceil(512), (n / 16) as u32, 1), 512, 0, &[Arg::I(k2 as i32), Arg::P(src), Arg::P(w16.ptr), Arg::I(n as i32), Arg::I(k as i32), Arg::I(repacked as i32)]).unwrap();
        let wh: Vec<u16> = g.download(w16.ptr, n * k).unwrap();
        bad[repacked] = (0..k).flat_map(|i| (0..n).map(move |j| (i, j))).filter(|&(i, j)| half::f16::from_bits(wh[j * k + i]).to_f32() != inner[i * n + j]).count();
    }
    bad
}

fn acts_for(suh: &[u8], k: usize, nt: usize, seed: &mut u64) -> Vec<Act> {
    (0..nt)
        .map(|_| {
            let x: Vec<f32> = (0..k).map(|_| (rng(seed) % 2001) as f32 / 1000.0 - 1.0).collect();
            let mut a = Act::default();
            m1k::prep(&x, suh, k, &mut a);
            a
        })
        .collect()
}

/// random matrices: m1d_gemv == m1k per split, dequant_m1_f16 == decode_inner, at every K and both expert shapes
#[test]
fn m1_kernels_match_cpu() {
    let g = Gpu::new(0).unwrap();
    let mut seed = 0x0e13_0000_5eed_0001u64;
    for (ty, k, n) in [(GType::Exl3M1K15, 5120usize, 2304usize), (GType::Exl3M1K2, 2304, 5120), (GType::Exl3M1K25, 5120, 2304), (GType::Exl3M1K15, 2304, 5120), (GType::Exl3M1K3, 5120, 2304), (GType::Exl3M1K3, 2304, 5120)] {
        let k2 = t16::k2(ty).unwrap();
        let mats: Vec<Vec<u8>> = (0..3).map(|_| random_matrix(ty, k, n, &mut seed)).collect();
        let inner = t16::decode_inner(&mats[0][..t16::trellis_bytes(k2, k, n)], ty, k, n);
        assert_eq!(dequant_mismatches(&g, ty, &mats[0], k, n, &inner), [0, 0], "{ty:?} {k}x{n}: dequant_m1_f16 vs decode_inner");
        let mr: Vec<&[u8]> = mats.iter().map(|m| &m[..]).collect();
        let picks = [2usize, 0, 1, 2, 1];
        let acts = acts_for(scales(&mats[0], k2, k, n).0, k, picks.len(), &mut seed);
        for s in [1usize, 3, 4] {
            assert_eq!(gemv_mismatches(&g, ty, k, n, &mr, &picks, &acts, s), 0, "{ty:?} {k}x{n} S {s}: m1d_gemv vs m1k");
        }
        println!("{ty:?} {k}x{n}: dequant_m1_f16 == decode_inner (stored, repacked); m1d_gemv == m1k::gemv_groups (S 1 / 3 / 4, 5 picks)");
    }
}

/// real matrices (LUMA_EXL3_DATA): dequant_m1_f16 == exllamav3's reconstruct, m1d_gemv == m1k per split
#[test]
fn m1_real_matrices_gpu() {
    let Ok(dir) = std::env::var("LUMA_EXL3_DATA") else {
        eprintln!("LUMA_EXL3_DATA not set: skipped");
        return;
    };
    let g = Gpu::new(0).unwrap();
    let mats = exl3_common::load(&dir);
    assert!(!mats.is_empty());
    let mut seed = 0x0e13_0000_5eed_0002u64;
    for m in &mats {
        let (k, n, k2) = (m.k, m.n, t16::k2(m.ty).unwrap());
        let oracle: Vec<f32> = m.oracle.iter().map(|&h| half::f16::from_bits(h).to_f32()).collect();
        assert_eq!(dequant_mismatches(&g, m.ty, &m.bytes, k, n, &oracle), [0, 0], "{}: dequant_m1_f16 vs exllamav3", m.name);
        let acts = acts_for(scales(&m.bytes, k2, k, n).0, k, 3, &mut seed);
        let s = if k == 5120 { 4 } else { 3 }; // the store's T16_SGU / T16_SD
        assert_eq!(gemv_mismatches(&g, m.ty, k, n, &[&m.bytes[..]], &[0, 0, 0], &acts, s), 0, "{}: m1d_gemv vs m1k", m.name);
        println!("{}: dequant_m1_f16 == exllamav3 reconstruct (stored, repacked); m1d_gemv == m1k (S {s})", m.name);
    }
}

/// prefill dequant speed (ignored; `--ignored --nocapture dequant_speed`): dequant_m1_f16 next to dequant_t16_f16 at
/// the same K on a 5120 x 2304 matrix, stored and repacked layouts, us per launch (mean of 200 after a warm-up)
#[test]
#[ignore]
fn dequant_speed() {
    let g = Gpu::new(0).unwrap();
    let mut seed = 0x0e13_0000_5eed_0005u64;
    let (k, n) = (5120usize, 2304usize);
    let out = g.alloc(n * k * 2).unwrap();
    for (t16ty, m1ty) in [(GType::T16K15, GType::Exl3M1K15), (GType::T16K2, GType::Exl3M1K2), (GType::T16K25, GType::Exl3M1K25)] {
        let mut line = format!("K2 {}:", t16::k2(t16ty).unwrap());
        for (ty, kern) in [(t16ty, "dequant_t16_f16"), (m1ty, "dequant_m1_f16")] {
            let k2 = t16::k2(ty).unwrap();
            let w = random_matrix(ty, k, n, &mut seed);
            let (wb, rp) = (g.alloc(w.len()).unwrap(), g.alloc(w.len()).unwrap());
            g.htod_sync(wb.ptr, &w).unwrap();
            repack(&g, ty, wb.ptr, rp.ptr, n, k).unwrap();
            for (src, repacked) in [(wb.ptr, 0i32), (rp.ptr, 1)] {
                let args = [Arg::I(k2 as i32), Arg::P(src), Arg::P(out.ptr), Arg::I(n as i32), Arg::I(k as i32), Arg::I(repacked)];
                let launch = || g.launch(g.kernel(kern).unwrap(), ((k as u32).div_ceil(512), (n / 16) as u32, 1), 512, 0, &args).unwrap();
                launch();
                g.sync().unwrap();
                let ev = (g.timed_event().unwrap(), g.timed_event().unwrap());
                g.record(ev.0, false).unwrap();
                for _ in 0..200 {
                    launch();
                }
                g.record(ev.1, false).unwrap();
                g.sync().unwrap();
                let us = g.elapsed_ms(ev.0, ev.1).unwrap() as f64 * 1e3 / 200.0;
                line += &format!("  {kern} {} {us:.1} us", if repacked == 1 { "repacked" } else { "stored" });
            }
        }
        println!("{line}");
    }
}

/// prefill: t16_pre, gemm_f16 on dequant_m1_f16's W_inner^T, t16_post against t16::forward
#[test]
fn m1_prefill_matches_reference() {
    let g = Gpu::new(0).unwrap();
    let kern = |n: &str| g.kernel(n).unwrap();
    let mut seed = 0x0e13_0000_5eed_0003u64;
    for (ty, k, n) in [(GType::Exl3M1K15, 5120usize, 2304usize), (GType::Exl3M1K2, 2304, 5120)] {
        let k2 = t16::k2(ty).unwrap();
        let trb = t16::trellis_bytes(k2, k, n) as u64;
        let w = random_matrix(ty, k, n, &mut seed);
        let nt = 5;
        let x16: Vec<u16> = (0..nt * k).map(|_| half::f16::from_f32((rng(&mut seed) % 2001) as f32 / 1000.0 - 1.0).to_bits()).collect();
        let want: Vec<f32> = (0..nt)
            .flat_map(|r| {
                let xr: Vec<f32> = x16[r * k..(r + 1) * k].iter().map(|&h| half::f16::from_bits(h).to_f32()).collect();
                t16::forward(&w, ty, k, n, &xr)
            })
            .collect();
        let (wb, xb, tb, w16, yb) = (g.alloc(w.len()).unwrap(), g.alloc(nt * k * 2).unwrap(), g.alloc(nt * k * 2).unwrap(), g.alloc(n * k * 2).unwrap(), g.alloc(nt * n * 4).unwrap());
        g.htod_sync(wb.ptr, &w).unwrap();
        g.htod_sync(xb.ptr, &x16).unwrap();
        let wgrid = |cols: usize, rows: usize| (((cols / 128 * rows) as u32).div_ceil(4), 1, 1);
        g.launch(kern("t16_pre"), wgrid(k, nt), 128, 0, &[Arg::P(xb.ptr), Arg::P(tb.ptr), Arg::P(wb.ptr + trb), Arg::I(k as i32), Arg::I(nt as i32)]).unwrap();
        g.launch(kern("dequant_m1_f16"), ((k as u32).div_ceil(512), (n / 16) as u32, 1), 512, 0, &[Arg::I(k2 as i32), Arg::P(wb.ptr), Arg::P(w16.ptr), Arg::I(n as i32), Arg::I(k as i32), Arg::I(0)]).unwrap();
        g.gemm_f16(tb.ptr, w16.ptr, yb.ptr, nt, k, n, n).unwrap();
        g.launch(kern("t16_post"), wgrid(n, nt), 128, 0, &[Arg::P(yb.ptr), Arg::P(wb.ptr + trb + 2 * k as u64), Arg::I(n as i32), Arg::I(nt as i32)]).unwrap();
        let got: Vec<f32> = g.download(yb.ptr, nt * n).unwrap();
        let e = rel_rms(&got, &want);
        println!("{ty:?} {k}x{n} prefill: rel rms {e:.2e} (f16 activations)");
        assert!(e < 2e-3, "{ty:?}: prefill vs reference {e}");
    }
}

/// the decode store (run_device_fast) on an EXL3 mul1 layer against the f32 reference; picks not resident give 0
#[test]
fn m1_decode_matches_reference() {
    let g = Gpu::new(0).unwrap();
    let mut seed = 0x0e13_0000_5eed_0004u64;
    let c = ExpCfg { n_layers: 2, n_experts: 10, inter: 2304, dim: 5120, lim: 10.0 };
    for (gu, dn) in [(GType::Exl3M1K15, GType::Exl3M1K15), (GType::Exl3M1K2, GType::Exl3M1K2)] {
        let mats: Vec<(Vec<u8>, Vec<u8>, Vec<u8>)> = (0..8)
            .map(|_| (random_matrix(gu, c.dim, c.inter, &mut seed), random_matrix(gu, c.dim, c.inter, &mut seed), random_matrix(dn, c.inter, c.dim, &mut seed)))
            .collect();
        let items: Vec<((usize, usize), RawExpert)> = mats.iter().enumerate().map(|(e, m)| ((1, e), RawExpert { gate: &m.0, up: &m.1, down: &m.2, gu, dn })).collect();
        let st = GpuExperts::build(&g, c, &items, true).unwrap();
        let k = 6;
        for t in [1usize, 2] {
            let sel: Vec<i32> = (0..t * k).map(|j| [3, 9, 0, 5, 7, 1, 2, 6, 8, 4, 1, 3][j % 12]).collect();
            let wts: Vec<f32> = (0..t * k).map(|_| 0.05 + (rng(&mut seed) % 100) as f32 * 0.003).collect();
            let x: Vec<f32> = (0..t * c.dim).map(|_| (rng(&mut seed) % 2001) as f32 / 1000.0 - 1.0).collect();
            g.htod_sync(st.sel.ptr, &sel).unwrap();
            g.htod_sync(st.wts.ptr, &wts).unwrap();
            g.htod_sync(st.x.ptr, &x).unwrap();
            st.run_device_fast(&g, 1, st.sel.ptr, st.wts.ptr, k, t, st.x.ptr, st.out.ptr).unwrap();
            let got: Vec<f32> = g.download(st.out.ptr, t * c.dim).unwrap();
            let mut want = vec![0f32; t * c.dim];
            for tt in 0..t {
                let xr = &x[tt * c.dim..(tt + 1) * c.dim];
                for j in 0..k {
                    let e = sel[tt * k + j] as usize;
                    if e >= mats.len() {
                        continue;
                    }
                    let m = &mats[e];
                    let (gv, uv) = (t16::forward(&m.0, gu, c.dim, c.inter, xr), t16::forward(&m.1, gu, c.dim, c.inter, xr));
                    let h: Vec<f32> = gv
                        .iter()
                        .zip(&uv)
                        .map(|(&a, &b)| {
                            let (a, b) = (a.min(c.lim), b.clamp(-c.lim, c.lim));
                            half::bf16::from_f32(a / (1.0 + (-a).exp()) * b * wts[tt * k + j]).to_f32()
                        })
                        .collect();
                    let o = t16::forward(&m.2, dn, c.inter, c.dim, &h);
                    for r in 0..c.dim {
                        want[tt * c.dim + r] += o[r];
                    }
                }
            }
            let e = rel_rms(&got, &want);
            println!("{gu:?}/{dn:?} decode T={t}: rel rms {e:.2e} (int8 activations)");
            assert!(e < 0.03, "{gu:?}/{dn:?} decode vs reference: {e}");
            st.run_device_fast(&g, 0, st.sel.ptr, st.wts.ptr, k, t, st.x.ptr, st.out.ptr).unwrap();
            let z: Vec<f32> = g.download(st.out.ptr, t * c.dim).unwrap();
            assert!(z.iter().all(|&v| v == 0.0), "empty layer");
        }
    }
}

/// EXL3 mul1 K = 4, 5, 6 (k2 = 8, 10, 12) on Qwen4-35B-A3B shapes (dim=2048, inter=512, K=8):
/// - dequant_m1_f16 (stored and repacked) bit-exact vs t16::decode_inner
/// - prefill (t16_pre + dequant_m1_f16 + gemm_f16 + t16_post) vs t16::forward
/// - decode (GpuExperts::run_device_fast -> m1d_gemv_{8,10,12}*) vs t16::forward
#[test]
fn m1_high_bpw_qwen4_matches_reference() {
    let g = Gpu::new(0).unwrap();
    let kern = |n: &str| g.kernel(n).unwrap();
    let mut seed = 0x0e13_0000_5eed_4560u64;
    for ty in [GType::Exl3M1K4, GType::Exl3M1K5, GType::Exl3M1K6] {
        let k2 = t16::k2(ty).unwrap();
        // 1. dequant_m1_f16 bit-exact (stored and repacked) on both 2048x512 and 512x2048
        for (k, n) in [(2048usize, 512usize), (512, 2048)] {
            let w = random_matrix(ty, k, n, &mut seed);
            let want = t16::decode_inner(&w[..t16::trellis_bytes(k2, k, n)], ty, k, n);
            let (wb, rp, out) = (g.alloc(w.len()).unwrap(), g.alloc(w.len()).unwrap(), g.alloc(n * k * 2).unwrap());
            g.htod_sync(wb.ptr, &w).unwrap();
            repack(&g, ty, wb.ptr, rp.ptr, n, k).unwrap();
            for (src, repacked) in [(wb.ptr, 0i32), (rp.ptr, 1)] {
                g.launch(kern("dequant_m1_f16"), ((k as u32).div_ceil(512), (n / 16) as u32, 1), 512, 0, &[Arg::I(k2 as i32), Arg::P(src), Arg::P(out.ptr), Arg::I(n as i32), Arg::I(k as i32), Arg::I(repacked)]).unwrap();
                let got: Vec<u16> = g.download(out.ptr, n * k).unwrap();
                let mut diff = 0usize;
                for r in 0..k {
                    for c in 0..n {
                        let wbits = half::f16::from_f32(want[r * n + c]).to_bits();
                        if got[c * k + r] != wbits {
                            diff += 1;
                        }
                    }
                }
                assert_eq!(diff, 0, "{ty:?} {k}x{n} repacked={repacked}: {diff} dequant mismatches");
            }
        }
        // 2. decode store (run_device_fast) on Qwen4 shape (dim=2048, inter=512, K=8, lim=INFINITY)
        let c = ExpCfg { n_layers: 1, n_experts: 12, inter: 512, dim: 2048, lim: f32::INFINITY };
        let mats: Vec<(Vec<u8>, Vec<u8>, Vec<u8>)> = (0..12)
            .map(|_| (random_matrix(ty, c.dim, c.inter, &mut seed), random_matrix(ty, c.dim, c.inter, &mut seed), random_matrix(ty, c.inter, c.dim, &mut seed)))
            .collect();
        let items: Vec<((usize, usize), RawExpert)> = mats.iter().enumerate().map(|(e, m)| ((0, e), RawExpert { gate: &m.0, up: &m.1, down: &m.2, gu: ty, dn: ty })).collect();
        let st = GpuExperts::build(&g, c, &items, true).unwrap();
        let kk = 8usize;
        for t in [1usize, 4] {
            let sel: Vec<i32> = (0..t * kk).map(|j| ((j * 5 + 1) % 12) as i32).collect();
            let wts: Vec<f32> = (0..t * kk).map(|_| 0.05 + (rng(&mut seed) % 100) as f32 * 0.003).collect();
            let x: Vec<f32> = (0..t * c.dim).map(|_| (rng(&mut seed) % 2001) as f32 / 1000.0 - 1.0).collect();
            g.htod_sync(st.sel.ptr, &sel).unwrap();
            g.htod_sync(st.wts.ptr, &wts).unwrap();
            g.htod_sync(st.x.ptr, &x).unwrap();
            st.run_device_fast(&g, 0, st.sel.ptr, st.wts.ptr, kk, t, st.x.ptr, st.out.ptr).unwrap();
            let got: Vec<f32> = g.download(st.out.ptr, t * c.dim).unwrap();
            let mut want = vec![0f32; t * c.dim];
            for tt in 0..t {
                let xr = &x[tt * c.dim..(tt + 1) * c.dim];
                for j in 0..kk {
                    let e = sel[tt * kk + j] as usize;
                    let m = &mats[e];
                    let (gv, uv) = (t16::forward(&m.0, ty, c.dim, c.inter, xr), t16::forward(&m.1, ty, c.dim, c.inter, xr));
                    let h: Vec<f32> = gv.iter().zip(&uv).map(|(&a, &b)| half::bf16::from_f32(a / (1.0 + (-a).exp()) * b * wts[tt * kk + j]).to_f32()).collect();
                    let o = t16::forward(&m.2, ty, c.inter, c.dim, &h);
                    for r in 0..c.dim {
                        want[tt * c.dim + r] += o[r];
                    }
                }
            }
            let e = rel_rms(&got, &want);
            println!("{ty:?} Qwen4 decode T={t}: rel rms {e:.2e}");
            assert!(e < 0.03, "{ty:?} Qwen4 decode T={t} rel rms {e}");
        }
    }
}

/// [DS-D104] Dual-K pure EXL3 layer on GPU (`tab16` + `tab`):
/// - Mixes (Exl3M1K3, Exl3M1K4) and (Exl3M1K2, Exl3M1K2) experts inside the same layer
/// - Verifies mixed picks (hitting both types in one token), all-primary picks, and all-secondary picks match reference
#[test]
fn m1_dual_k_gpu_matches_reference() {
    let g = Gpu::new(0).unwrap();
    let mut seed = 0x0d04_1040_5eed_9999u64;
    let c = ExpCfg { n_layers: 1, n_experts: 8, inter: 256, dim: 512, lim: 7.0 };
    let pairs = [
        (GType::Exl3M1K3, GType::Exl3M1K4),
        (GType::Exl3M1K3, GType::Exl3M1K4),
        (GType::Exl3M1K3, GType::Exl3M1K4),
        (GType::Exl3M1K3, GType::Exl3M1K4),
        (GType::Exl3M1K2, GType::Exl3M1K2),
        (GType::Exl3M1K2, GType::Exl3M1K2),
        (GType::Exl3M1K2, GType::Exl3M1K2),
        (GType::Exl3M1K2, GType::Exl3M1K2),
    ];
    let mats: Vec<(Vec<u8>, Vec<u8>, Vec<u8>, GType, GType)> = pairs
        .iter()
        .map(|&(gu, dn)| (random_matrix(gu, c.dim, c.inter, &mut seed), random_matrix(gu, c.dim, c.inter, &mut seed), random_matrix(dn, c.inter, c.dim, &mut seed), gu, dn))
        .collect();
    let items: Vec<((usize, usize), RawExpert)> = mats.iter().enumerate().map(|(e, m)| ((0, e), RawExpert { gate: &m.0, up: &m.1, down: &m.2, gu: m.3, dn: m.4 })).collect();
    let st = GpuExperts::build(&g, c, &items, true).unwrap();
    let k = 6usize;
    // Test 3 selection regimes: mixed (3 primary + 3 secondary), all-primary, all-secondary
    for (label, sel) in [
        ("mixed", vec![0i32, 4, 1, 5, 2, 6]),
        ("primary_only", vec![0i32, 1, 2, 3, 0, 1]),
        ("secondary_only", vec![4i32, 5, 6, 7, 4, 5]),
    ] {
        let wts: Vec<f32> = (0..k).map(|_| 0.1 + (rng(&mut seed) % 100) as f32 * 0.004).collect();
        let x: Vec<f32> = (0..c.dim).map(|_| (rng(&mut seed) % 2001) as f32 / 1000.0 - 1.0).collect();
        g.htod_sync(st.sel.ptr, &sel).unwrap();
        g.htod_sync(st.wts.ptr, &wts).unwrap();
        g.htod_sync(st.x.ptr, &x).unwrap();
        st.run_device_fast(&g, 0, st.sel.ptr, st.wts.ptr, k, 1, st.x.ptr, st.out.ptr).unwrap();
        let got: Vec<f32> = g.download(st.out.ptr, c.dim).unwrap();
        let mut want = vec![0f32; c.dim];
        for j in 0..k {
            let e = sel[j] as usize;
            let m = &mats[e];
            let (gv, uv) = (t16::forward(&m.0, m.3, c.dim, c.inter, &x), t16::forward(&m.1, m.3, c.dim, c.inter, &x));
            let h: Vec<f32> = gv
                .iter()
                .zip(&uv)
                .map(|(&a, &b)| {
                    let (a, b) = (a.min(c.lim), b.clamp(-c.lim, c.lim));
                    half::bf16::from_f32(a / (1.0 + (-a).exp()) * b * wts[j]).to_f32()
                })
                .collect();
            let o = t16::forward(&m.2, m.4, c.inter, c.dim, &h);
            for r in 0..c.dim {
                want[r] += o[r];
            }
        }
        let err = rel_rms(&got, &want);
        println!("DS-D104 Dual-K ({label}): rel rms {err:.2e}");
        assert!(err < 0.03, "DS-D104 Dual-K ({label}): rel rms {err}");
    }
}

/// [DS-D105] 5-bit EXL3 dense half (K2 = 10: m1f_gemv_10, m1f_gemv_10_ef, dequant_m1x_f16(k2=10)):
/// - dequant_m1x_f16(10) bit-exact vs t16::decode_inner (in exllamav3 tile-row-major dense layout)
/// - m1f_gemv_10 & m1f_gemv_10_ef match t16::forward (and match each other bit-for-bit on sm_100+)
#[test]
fn m1_dense_k5_matches_reference() {
    let g = Gpu::new(0).unwrap();
    let kern = |n: &str| g.kernel(n).unwrap();
    let mut seed = 0x0d05_1050_5eed_1010u64;
    let (k, n, k2) = (512usize, 256usize, 10usize);
    let ty = GType::Exl3M1K5;
    // Build a stored-order matrix (column-major tiles, big-endian bytes) then convert to exllamav3 dense layout
    // (row-major tiles, little-endian u32 words) matching up_m1()
    let stored = random_matrix(ty, k, n, &mut seed);
    let tb = t16::trellis_bytes(k2, k, n);
    let (kt, nt, tile_b) = (k / 16, n / 16, 16 * k2);
    let mut dense = vec![0u8; stored.len()];
    for kb in 0..kt {
        for nb in 0..nt {
            let src = &stored[(nb * kt + kb) * tile_b..][..tile_b];
            let dst = &mut dense[(kb * nt + nb) * tile_b..][..tile_b];
            for (d, s) in dst.chunks_exact_mut(4).zip(src.chunks_exact(4)) {
                d.copy_from_slice(&[s[3], s[2], s[1], s[0]]);
            }
        }
    }
    dense[tb..].copy_from_slice(&stored[tb..]);

    // 1. dequant_m1x_f16(k2=10) bit-exact vs t16::decode_inner
    let want_inner = t16::decode_inner(&stored[..tb], ty, k, n);
    let (wb, out16) = (g.alloc(dense.len()).unwrap(), g.alloc(n * k * 2).unwrap());
    g.htod_sync(wb.ptr, &dense).unwrap();
    g.launch(kern("dequant_m1x_f16"), ((k as u32).div_ceil(512), (n / 16) as u32, 1), 512, 0, &[Arg::I(k2 as i32), Arg::P(wb.ptr), Arg::P(out16.ptr), Arg::I(n as i32), Arg::I(k as i32)]).unwrap();
    let got16: Vec<u16> = g.download(out16.ptr, n * k).unwrap();
    let mut diff = 0usize;
    for r in 0..k {
        for c in 0..n {
            let wbits = half::f16::from_f32(want_inner[r * n + c]).to_bits();
            if got16[c * k + r] != wbits {
                diff += 1;
            }
        }
    }
    assert_eq!(diff, 0, "dequant_m1x_f16(k2=10): {diff} mismatches");

    // 2. m1f_gemv_10 and m1f_gemv_10_ef match t16::forward (and each other)
    let x: Vec<f32> = (0..k).map(|_| (rng(&mut seed) % 2001) as f32 / 1000.0 - 1.0).collect();
    let want = t16::forward(&stored, ty, k, n, &x);
    let (xb, yb, part, cnt) = (g.alloc(k * 4).unwrap(), g.alloc(n * 4).unwrap(), g.alloc(1 << 20).unwrap(), g.alloc_zeroed(1024 * 4).unwrap());
    g.htod_sync(xb.ptr, &x).unwrap();
    let s = 2usize;
    let smem = (4 * 256 * (k / 256).div_ceil(s)) as u32;
    let grid = ((s * n / 128) as u32, 1, 1);
    let mut prev: Option<Vec<u32>> = None;
    for kn in ["m1f_gemv_10", "m1f_gemv_10_ef"] {
        g.launch(kern(kn), grid, 128, smem, &[
            Arg::P(wb.ptr), Arg::P(dense.len() as u64), Arg::P(0),
            Arg::P(xb.ptr), Arg::I(0), Arg::P(yb.ptr),
            Arg::I(k as i32), Arg::I(n as i32), Arg::I(s as i32),
            Arg::P(part.ptr), Arg::P(cnt.ptr), Arg::I(0),
        ]).unwrap();
        let got: Vec<f32> = g.download(yb.ptr, n).unwrap();
        let err = rel_rms(&got, &want);
        println!("DS-D105 {kn}: rel rms {err:.2e}");
        assert!(err < 1e-3, "{kn} rel rms {err}");
        let bits: Vec<u32> = got.iter().map(|v| v.to_bits()).collect();
        if let Some(p) = &prev {
            assert_eq!(&bits, p, "{kn} differs from m1f_gemv_10");
        }
        prev = Some(bits);
    }
}

/// Fused single-pass dual-K EXL3 decode (`LUMA_DUAL_K_FUSE`): verifies bit-for-bit equality
/// between fused and unfused paths across mixed K2 pairs in 3..=6 and partial-absent selections.
#[test]
fn m1_dual_k_fuse_matches_unfused() {
    let g = Gpu::new(0).unwrap();
    let mut seed = 0x5eed_d0a1_f05e_1300u64;
    let c = ExpCfg { n_layers: 1, n_experts: 8, inter: 512, dim: 512, lim: 7.0 };
    let cases = [
        ("k1p5_k3_and_k2_k3", (GType::Exl3M1K15, GType::Exl3M1K3), (GType::Exl3M1K2, GType::Exl3M1K3)),
        ("k1p5_k2_and_k2p5_k3", (GType::Exl3M1K15, GType::Exl3M1K2), (GType::Exl3M1K25, GType::Exl3M1K3)),
        ("k2_k2_and_k2_k3", (GType::Exl3M1K2, GType::Exl3M1K2), (GType::Exl3M1K2, GType::Exl3M1K3)),
        ("k1p5_k1p5_and_k1p5_k3", (GType::Exl3M1K15, GType::Exl3M1K15), (GType::Exl3M1K15, GType::Exl3M1K3)),
    ];
    for (cname, p1, p2) in cases {
        // Leave experts 6 and 7 non-resident so partial-absent selections are exercised too
        let pairs = [p1, p1, p1, p2, p2, p2];
        let mats: Vec<(Vec<u8>, Vec<u8>, Vec<u8>, GType, GType)> = pairs
            .iter()
            .map(|&(gu, dn)| (random_matrix(gu, c.dim, c.inter, &mut seed), random_matrix(gu, c.dim, c.inter, &mut seed), random_matrix(dn, c.inter, c.dim, &mut seed), gu, dn))
            .collect();
        let items: Vec<((usize, usize), RawExpert)> = mats.iter().enumerate().map(|(e, m)| ((0, e), RawExpert { gate: &m.0, up: &m.1, down: &m.2, gu: m.3, dn: m.4 })).collect();
        let mut st = GpuExperts::build(&g, c, &items, true).unwrap();
        assert!(st.can_dual_fuse(0, 6), "{cname}: expected can_dual_fuse");
        let k = 6usize;
        for (rlabel, sel) in [
            ("mixed", vec![0i32, 3, 1, 4, 2, 5]),
            ("primary_only", vec![0i32, 1, 2, 0, 1, 2]),
            ("secondary_only", vec![3i32, 4, 5, 3, 4, 5]),
            ("partial_absent", vec![0i32, 6, 3, 7, 1, 4]),
            ("all_absent", vec![6i32, 7, 6, 7, 6, 7]),
        ] {
            let wts: Vec<f32> = (0..k).map(|_| 0.1 + (rng(&mut seed) % 100) as f32 * 0.004).collect();
            let x: Vec<f32> = (0..c.dim).map(|_| (rng(&mut seed) % 2001) as f32 / 1000.0 - 1.0).collect();
            g.htod_sync(st.sel.ptr, &sel).unwrap();
            g.htod_sync(st.wts.ptr, &wts).unwrap();
            g.htod_sync(st.x.ptr, &x).unwrap();

            st.set_dual_k_fuse(false);
            st.run_device_fast(&g, 0, st.sel.ptr, st.wts.ptr, k, 1, st.x.ptr, st.out.ptr).unwrap();
            let unfused: Vec<f32> = g.download(st.out.ptr, c.dim).unwrap();

            st.set_dual_k_fuse(true);
            st.run_device_fast(&g, 0, st.sel.ptr, st.wts.ptr, k, 1, st.x.ptr, st.out.ptr).unwrap();
            let fused: Vec<f32> = g.download(st.out.ptr, c.dim).unwrap();

            let mut diffs = 0usize;
            for r in 0..c.dim {
                if fused[r].to_bits() != unfused[r].to_bits() {
                    diffs += 1;
                }
            }
            assert_eq!(diffs, 0, "m1_dual_k_fuse ({cname}/{rlabel}): {diffs} bit mismatches");
        }
    }
}
