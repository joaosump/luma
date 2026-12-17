#![cfg(feature = "cuda")]
//! [qwen4exp] Qwen3.8-Flash-Next (UD-IQ3_XXS) expert quant types on their real shapes: gate / up [640 x 2560] in
//! IQ2_S / IQ3_XXS / IQ4_XS, down [2560 x 640] in IQ4_NL / Q2_0 (k = 640: a partial 256-block). Real expert slices
//! from the model GGUF; every path against formats::dequant_row's fp64 dot:
//!   - the fast decode GEMV (repack + quant_act + xgemv): exactly the int8-activation reference, plus its error vs fp32
//!   - the raw float GEMVs (gemv_iq4_nl / gemv_iq4_xs)
//!   - the CPU (QAct + dot_rows: AVX-512 / AVX2) and its scalar int8 reference
//!   - prefill dequant: dequant_f16 (raw and repacked), dequant_iq_f16_x8, dequant_i8_iq_rows
//!   - the resident expert path (GpuExperts::run_device_fast: quant_act, moe_gu_fast, moe_down_fast)
//! and the fast GEMV's bandwidth on 128 stacked experts. Skips when the model is absent: LUMA_QWEN_GGUF (the first
//! shard), else QWEN_DATA (tests/qwen_paths/mod.rs).
use luma::cpu::qdot::{QAct, dot_rows, dot_rows_scalar};
use luma::experts::{ExpCfg, GpuExperts, KS, RawExpert, repack, repacked_id};
use luma::formats::dequant_row;
use luma::gguf::{GType, Gguf};
use luma::gpu::*;
use std::path::PathBuf;

mod qwen_paths;

const DIM: usize = 2560;
const INTER: usize = 640;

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

/// (type, rows, k, expert e's bytes) of blk.{l}.ffn_{role}_exps
fn expert<'a>(m: &'a Gguf, l: usize, role: &str, e: usize) -> (GType, usize, usize, &'a [u8]) {
    let t = m.get(&format!("blk.{l}.ffn_{role}_exps.weight")).unwrap();
    let (k, rows) = (t.dims[0] as usize, t.dims[1] as usize);
    let n = rows * t.ty.row_bytes(k);
    (t.ty, rows, k, &m.bytes(t)[e * n..(e + 1) * n])
}

/// the first layer whose gate experts are of type `ty`
fn layer_of(m: &Gguf, role: &str, ty: GType) -> usize {
    (0..64).find(|l| m.tensors.get(&format!("blk.{l}.ffn_{role}_exps.weight")).is_some_and(|t| t.ty == ty)).unwrap()
}

fn rng(seed: &mut u64) -> u64 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    *seed
}

/// activation-like vectors: [-1, 1], every 97th value x 8
fn random_x(n: usize, seed: &mut u64) -> Vec<f32> {
    (0..n).map(|i| ((rng(seed) % 2001) as f32 / 1000.0 - 1.0) * if i % 97 == 0 { 8.0 } else { 1.0 }).collect()
}

/// quant_act / QAct on the CPU: per 256 (the last block of a vector partial) d = amax / 127, q = round(x / d); q * d
fn quantized(x: &[f32], k: usize) -> Vec<f32> {
    let mut o = vec![0f32; x.len()];
    for (xv, ov) in x.chunks(k).zip(o.chunks_mut(k)) {
        for (xb, ob) in xv.chunks(256).zip(ov.chunks_mut(256)) {
            let d = xb.iter().fold(0f32, |a, &v| a.max(v.abs())) / 127.0;
            let id = if d > 0.0 { 1.0 / d } else { 0.0 };
            for (o, &v) in ob.iter_mut().zip(xb) {
                *o = (v * id).round_ties_even() * d;
            }
        }
    }
    o
}

fn dequant(ty: GType, raw: &[u8], rows: usize, k: usize) -> Vec<f32> {
    let rb = ty.row_bytes(k);
    let mut w = vec![0f32; rows * k];
    for r in 0..rows {
        dequant_row(ty, &raw[r * rb..(r + 1) * rb], &mut w[r * k..(r + 1) * k]);
    }
    w
}

/// y [t][rows] = W x in fp64
fn dots(w: &[f32], rows: usize, k: usize, x: &[f32]) -> Vec<f32> {
    let t = x.len() / k;
    let mut y = vec![0f32; t * rows];
    for j in 0..t {
        for r in 0..rows {
            y[j * rows + r] = w[r * k..(r + 1) * k].iter().zip(&x[j * k..(j + 1) * k]).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>() as f32;
        }
    }
    y
}

fn rms(v: &[f32]) -> f64 {
    (v.iter().map(|x| (*x as f64).powi(2)).sum::<f64>() / v.len() as f64).sqrt()
}
/// max |a - b| / rms(a)
fn err(want: &[f32], got: &[f32]) -> f64 {
    want.iter().zip(got).map(|(a, b)| (a - b).abs() as f64).fold(0f64, f64::max) / rms(want)
}
/// rms(a - b) / rms(a)
fn err_rms(want: &[f32], got: &[f32]) -> f64 {
    rms(&want.iter().zip(got).map(|(a, b)| a - b).collect::<Vec<_>>()) / rms(want)
}

/// quant_act of x [nvec][k] (scales / sums padded to whole 256-blocks)
fn quant(g: &Gpu, x: u64, k: usize, nvec: usize) -> (Buf, Buf, Buf) {
    let nb = k.div_ceil(256);
    let (q, d, s) = (g.alloc(nvec * k).unwrap(), g.alloc(nvec * nb * 4).unwrap(), g.alloc(nvec * nb * 8).unwrap());
    g.launch(g.kernel("quant_act").unwrap(), (nb as u32, nvec as u32, 1), 256, 0,
        &[Arg::P(x), Arg::I(k as i32), Arg::P(q.ptr), Arg::P(d.ptr), Arg::P(s.ptr), Arg::P(0), Arg::P(0), Arg::P(0), Arg::I(0), Arg::I(0), Arg::I(0), Arg::I(0), Arg::P(0)]).unwrap();
    (q, d, s)
}

fn xgemv(g: &Gpu, id: i32, w: u64, rows: usize, k: usize, t: usize, q: &(Buf, Buf, Buf), y: u64) {
    g.launch(g.kernel("xgemv").unwrap(), ((rows as u32).div_ceil(16), 1, 1), 32 * KS, 0,
        &[Arg::I(id), Arg::P(w), Arg::I(rows as i32), Arg::I(k as i32), Arg::I(t as i32), Arg::P(q.0.ptr), Arg::P(q.1.ptr), Arg::P(q.2.ptr), Arg::P(y)]).unwrap();
}

/// the five (layer, role) cases: gate / up types at rows 640, k 2560; down types at rows 2560, k 640
fn cases(m: &Gguf) -> Vec<(usize, &'static str)> {
    vec![
        (layer_of(m, "gate", GType::Iq2S), "gate"),
        (layer_of(m, "gate", GType::Iq3Xxs), "gate"),
        (layer_of(m, "gate", GType::Iq4Xs), "gate"),
        (layer_of(m, "down", GType::Iq4Nl), "down"),
        (layer_of(m, "down", GType::Q2_0), "down"),
    ]
}

#[test]
fn qwen_expert_gemv_cpu_prefill() {
    let Some(m) = model() else { return };
    let g = Gpu::new(0).unwrap();
    let mut seed = 0x51a7_c0de_2026_1107u64;
    for (l, role) in cases(&m) {
        let (ty, rows, k, raw) = expert(&m, l, role, 3);
        assert_eq!((rows, k), if role == "down" { (DIM, INTER) } else { (INTER, DIM) });
        let wf = dequant(ty, raw, rows, k);
        let id = repacked_id(ty).unwrap();
        let src = g.upload(raw).unwrap();
        let dst = g.alloc(raw.len()).unwrap();
        repack(&g, ty, src.ptr, dst.ptr, rows, k).unwrap();
        for t in [1usize, 4, 8] {
            let x = random_x(t * k, &mut seed);
            let (want, want_q) = (dots(&wf, rows, k, &x), dots(&wf, rows, k, &quantized(&x, k)));
            // GPU fast GEMV
            let dx = g.upload(&x).unwrap();
            let q = quant(&g, dx.ptr, k, t);
            let dy = g.alloc(t * rows * 4).unwrap();
            xgemv(&g, id, dst.ptr, rows, k, t, &q, dy.ptr);
            let got: Vec<f32> = g.download(dy.ptr, t * rows).unwrap();
            let (eq, ef, er) = (err(&want_q, &got), err(&want, &got), err_rms(&want, &got));
            eprintln!("blk.{l} {role} {ty:?} {rows}x{k} T={t}: xgemv vs int8-x ref {eq:.1e}, vs fp32 ref max {ef:.2e} rms {er:.2e} (of rms)");
            assert!(eq < 1e-5, "{ty:?} T={t}: xgemv differs from its int8-activation reference");
            // the int8-activation floor with 8x outliers (per-256 scale = the outlier's): max ~1e-1, rms ~2e-2 of rms
            assert!(ef < 0.2 && er < 4e-2, "{ty:?} T={t}: xgemv int8 activation error");
            // CPU
            let act = QAct::new(&x, t, k, &[ty]);
            let toks: Vec<usize> = (0..t).collect();
            let (mut cpu, mut sc) = (vec![0f32; t * rows], vec![0f32; t * rows]);
            dot_rows(ty, raw, k, &act, &mut cpu);
            dot_rows_scalar(ty, raw, k, &act, &toks, &mut sc, rows);
            let (cs, cf) = (err(&sc, &cpu), err(&want, &cpu));
            eprintln!("blk.{l} {role} {ty:?} {rows}x{k} T={t}: CPU vs int8 scalar {cs:.1e}, vs fp32 ref {cf:.2e}; CPU vs GPU {:.1e}", err(&cpu, &got));
            assert!(cs < 1e-5 && err_rms(&want, &cpu) < 4e-2, "{ty:?} T={t}: CPU");
            // raw float GEMVs
            if matches!(ty, GType::Iq4Nl | GType::Iq4Xs) {
                let kn = if ty == GType::Iq4Nl { "gemv_iq4_nl" } else { "gemv_iq4_xs" };
                g.launch(g.kernel(kn).unwrap(), ((rows as u32).div_ceil(4), 1, 1), 128, 0,
                    &[Arg::P(src.ptr), Arg::P(dx.ptr), Arg::P(dy.ptr), Arg::I(rows as i32), Arg::I(k as i32), Arg::I(t as i32), Arg::I(k as i32), Arg::I(rows as i32)]).unwrap();
                let got: Vec<f32> = g.download(dy.ptr, t * rows).unwrap();
                let e = err(&want, &got);
                eprintln!("blk.{l} {role} {ty:?} T={t}: {kn} vs fp32 ref {e:.1e}");
                assert!(e < 1e-5, "{kn}");
            }
        }
        // prefill dequant: f16 of the raw and repacked layouts = dequant_row's values
        let w16 = g.alloc(rows * k * 2).unwrap();
        let want16: Vec<u16> = wf.iter().map(|&v| half::f16::from_f32(v).to_bits()).collect();
        let mut ids = vec![ty as u32 as i32, id];
        let iq = ty != GType::Q2_0;
        for &tid in &ids {
            g.launch(g.kernel("dequant_f16").unwrap(), ((k as u32).div_ceil(256), rows as u32, 1), 256, 0,
                &[Arg::I(tid), Arg::P(if tid >= 2000 { dst.ptr } else { src.ptr }), Arg::P(0), Arg::P(w16.ptr), Arg::I(rows as i32), Arg::I(k as i32)]).unwrap();
            let got: Vec<u16> = g.download(w16.ptr, rows * k).unwrap();
            assert_eq!(got.iter().zip(&want16).filter(|(a, b)| a != b).count(), 0, "{ty:?} type {tid}: dequant_f16");
            if iq {
                g.launch(g.kernel("dequant_iq_f16_x8").unwrap(), (((k / 8) as u32).div_ceil(256), rows as u32, 1), 256, 0,
                    &[Arg::I(tid), Arg::P(if tid >= 2000 { dst.ptr } else { src.ptr }), Arg::P(w16.ptr), Arg::I(rows as i32), Arg::I(k as i32)]).unwrap();
                let got: Vec<u16> = g.download(w16.ptr, rows * k).unwrap();
                assert_eq!(got.iter().zip(&want16).filter(|(a, b)| a != b).count(), 0, "{ty:?} type {tid}: dequant_iq_f16_x8");
            }
        }
        // int8 prefill rows: the IQ kernel = the generic dequant_i8_rows; scales = max|w| / 127
        if iq {
            ids.retain(|_| true);
            let (o1, o2, s1, s2) = (g.alloc(rows * k).unwrap(), g.alloc(rows * k).unwrap(), g.alloc(rows * 4).unwrap(), g.alloc(rows * 4).unwrap());
            for &tid in &ids {
                let wp = if tid >= 2000 { dst.ptr } else { src.ptr };
                g.launch(g.kernel("dequant_i8_iq_rows").unwrap(), (rows as u32, 1, 1), 256, 0, &[Arg::I(tid), Arg::P(wp), Arg::P(o1.ptr), Arg::P(s1.ptr), Arg::I(rows as i32), Arg::I(k as i32)]).unwrap();
                g.launch(g.kernel("dequant_i8_rows").unwrap(), (rows as u32, 1, 1), 256, 0, &[Arg::I(tid), Arg::P(wp), Arg::P(0), Arg::P(o2.ptr), Arg::P(s2.ptr), Arg::I(rows as i32), Arg::I(k as i32)]).unwrap();
                let (a, b): (Vec<i8>, Vec<i8>) = (g.download(o1.ptr, rows * k).unwrap(), g.download(o2.ptr, rows * k).unwrap());
                let (sa, sb): (Vec<f32>, Vec<f32>) = (g.download(s1.ptr, rows).unwrap(), g.download(s2.ptr, rows).unwrap());
                assert!(a == b && sa == sb, "{ty:?} type {tid}: dequant_i8_iq_rows != dequant_i8_rows");
                let mx = wf[..k].iter().fold(0f32, |m, v| m.max(v.abs()));
                assert_eq!(sa[0], mx / 127.0, "{ty:?} type {tid}: row scale");
                let worst = (0..rows * k).map(|i| (a[i] as f32 * sa[i / k] - wf[i]).abs() / sa[i / k]).fold(0f32, f32::max);
                assert!(worst <= 0.5 + 1e-3, "{ty:?} type {tid}: int8 rounding {worst}");
            }
        }
        eprintln!("blk.{l} {role} {ty:?}: prefill dequant (f16 raw / repacked{}) exact", if iq { ", x8, int8 rows" } else { "" });
    }
}

/// xgemv throughput on 128 stacked experts (one matrix of 128 x rows rows, larger than the 3090's L2)
#[test]
fn qwen_expert_gemv_bandwidth() {
    let Some(m) = model() else { return };
    let g = Gpu::new(0).unwrap();
    let ne = 128;
    for (l, role) in cases(&m) {
        let (ty, rows, k, _) = expert(&m, l, role, 0);
        let n = rows * ty.row_bytes(k);
        let t = m.get(&format!("blk.{l}.ffn_{role}_exps.weight")).unwrap();
        let raw = &m.bytes(t)[..ne * n];
        let rr = ne * rows;
        let src = g.upload(raw).unwrap();
        let dst = g.alloc(raw.len()).unwrap();
        repack(&g, ty, src.ptr, dst.ptr, rr, k).unwrap();
        let id = repacked_id(ty).unwrap();
        let x: Vec<f32> = (0..k).map(|i| ((i * 37 % 101) as f32 - 50.0) / 50.0).collect();
        let dx = g.upload(&x).unwrap();
        let q = quant(&g, dx.ptr, k, 1);
        let dy = g.alloc(rr * 4 * 8).unwrap();
        let (a, b) = (g.timed_event().unwrap(), g.timed_event().unwrap());
        for t in [1usize, 8] {
            let qt = if t == 1 { None } else { Some(quant(&g, g.upload(&x.repeat(t)).unwrap().ptr, k, t)) };
            let qq = qt.as_ref().unwrap_or(&q);
            xgemv(&g, id, dst.ptr, rr, k, t, qq, dy.ptr);
            let iters = 50;
            g.record(a, false).unwrap();
            for _ in 0..iters {
                xgemv(&g, id, dst.ptr, rr, k, t, qq, dy.ptr);
            }
            g.record(b, false).unwrap();
            g.sync().unwrap();
            let ms = g.elapsed_ms(a, b).unwrap() as f64 / iters as f64;
            eprintln!("blk.{l} {role} {ty:?} {rr}x{k} ({:.1} MB) T={t}: xgemv {:.1} us, {:.0} GB/s", raw.len() as f64 / 1e6, ms * 1e3, raw.len() as f64 / ms / 1e6);
        }
        // the raw float GEMV of the IQ4 types, T = 1
        if matches!(ty, GType::Iq4Nl | GType::Iq4Xs) {
            let kn = if ty == GType::Iq4Nl { "gemv_iq4_nl" } else { "gemv_iq4_xs" };
            let args = [Arg::P(src.ptr), Arg::P(dx.ptr), Arg::P(dy.ptr), Arg::I(rr as i32), Arg::I(k as i32), Arg::I(1), Arg::I(k as i32), Arg::I(rr as i32)];
            g.launch(g.kernel(kn).unwrap(), ((rr as u32).div_ceil(4), 1, 1), 128, 0, &args).unwrap();
            g.record(a, false).unwrap();
            for _ in 0..20 {
                g.launch(g.kernel(kn).unwrap(), ((rr as u32).div_ceil(4), 1, 1), 128, 0, &args).unwrap();
            }
            g.record(b, false).unwrap();
            g.sync().unwrap();
            let ms = g.elapsed_ms(a, b).unwrap() as f64 / 20.0;
            eprintln!("blk.{l} {role} {ty:?} {rr}x{k} T=1: {kn} (raw float) {:.1} us, {:.0} GB/s", ms * 1e3, raw.len() as f64 / ms / 1e6);
        }
    }
}

fn bf16r(x: f32) -> f32 {
    half::bf16::from_f32(x).to_f32()
}

/// the resident fast expert path on real experts of qwen4exp's type pairs (gate / up, down): run_device_fast vs its
/// exact CPU emulation (x and h quantized like quant_act, h bf16-rounded) and vs the fp32 reference
#[test]
fn qwen_moe_fast() {
    let Some(m) = model() else { return };
    let g = Gpu::new(0).unwrap();
    let mut seed = 0x0dd5_eed5_2026_1107u64;
    let lim = 10.0f32;
    let gl = |ty| layer_of(&m, "gate", ty);
    let dl = |ty| layer_of(&m, "down", ty);
    // (layer of gate / up, layer of down): every gate / up type with every down type
    let layers = [(gl(GType::Iq2S), dl(GType::Iq4Nl)), (gl(GType::Iq3Xxs), dl(GType::Q2_0)), (gl(GType::Iq4Xs), dl(GType::Iq4Nl)), (gl(GType::Iq2S), dl(GType::Q2_0))];
    let ne = 8;
    let c = ExpCfg { n_layers: 1, n_experts: ne + 2, inter: INTER, dim: DIM, lim };
    for (lg, ld) in layers {
        let mats: Vec<_> = (0..ne).map(|e| (expert(&m, lg, "gate", 10 + e), expert(&m, lg, "up", 10 + e), expert(&m, ld, "down", 10 + e))).collect();
        let items: Vec<((usize, usize), RawExpert)> =
            mats.iter().enumerate().map(|(e, (gt, up, dn))| ((0, e), RawExpert { gate: gt.3, up: up.3, down: dn.3, gu: gt.0, dn: dn.0 })).collect();
        let (gu, dn) = (mats[0].0.0, mats[0].2.0);
        let ex = GpuExperts::build(&g, c, &items, true).unwrap();
        let wf: Vec<[Vec<f32>; 3]> = mats.iter().map(|(a, b, d)| [dequant(a.0, a.3, INTER, DIM), dequant(b.0, b.3, INTER, DIM), dequant(d.0, d.3, DIM, INTER)]).collect();
        let k = 6;
        for t in [1usize, 3, 8] {
            let mut sel = vec![0i32; t * k];
            for tt in 0..t {
                let mut picked = vec![];
                while picked.len() < k {
                    let e = (rng(&mut seed) % (ne as u64 + 2)) as i32; // ne, ne + 1: not resident
                    if !picked.contains(&e) {
                        picked.push(e);
                    }
                }
                sel[tt * k..(tt + 1) * k].copy_from_slice(&picked);
            }
            let wts: Vec<f32> = (0..t * k).map(|_| 0.05 + (rng(&mut seed) % 100) as f32 * 0.003).collect();
            let x: Vec<f32> = random_x(t * DIM, &mut seed).iter().map(|v| v * 0.5).collect();
            g.htod_sync(ex.sel.ptr, &sel).unwrap();
            g.htod_sync(ex.wts.ptr, &wts).unwrap();
            g.htod_sync(ex.x.ptr, &x).unwrap();
            ex.run_device_fast(&g, 0, ex.sel.ptr, ex.wts.ptr, k, t, ex.x.ptr, ex.out.ptr).unwrap();
            let got: Vec<f32> = g.download(ex.out.ptr, t * DIM).unwrap();
            let (mut emu, mut reff) = (vec![0f32; t * DIM], vec![0f32; t * DIM]);
            for tt in 0..t {
                let xs = &x[tt * DIM..(tt + 1) * DIM];
                let xq = quantized(xs, DIM);
                for j in 0..k {
                    let e = sel[tt * k + j] as usize;
                    if e >= ne {
                        continue;
                    }
                    let w = &wf[e];
                    let h = |xv: &[f32], q: bool| -> Vec<f32> {
                        let (gv, uv) = (dots(&w[0], INTER, DIM, xv), dots(&w[1], INTER, DIM, xv));
                        let h: Vec<f32> = (0..INTER).map(|r| {
                            let (a, b) = (gv[r].min(lim), uv[r].clamp(-lim, lim));
                            let v = a / (1.0 + (-a).exp()) * b * wts[tt * k + j];
                            if q { bf16r(v) } else { v }
                        }).collect();
                        if q { quantized(&h, INTER) } else { h }
                    };
                    for (o, hv) in [(&mut emu, h(&xq, true)), (&mut reff, h(xs, false))] {
                        for (a, b) in o[tt * DIM..(tt + 1) * DIM].iter_mut().zip(dots(&w[2], DIM, INTER, &hv)) {
                            *a += b;
                        }
                    }
                }
            }
            let (ee, ef, er) = (err(&emu, &got), err(&reff, &got), err_rms(&reff, &got));
            eprintln!("moe {gu:?}/{dn:?} (blk.{lg}/{ld}) T={t}: vs CPU emulation {ee:.1e}, vs fp32 max {ef:.2e} rms {er:.2e} (of rms)");
            assert!(ee < 1e-3, "{gu:?}/{dn:?} T={t}: moe_*_fast semantics");
            assert!(er < 4e-2, "{gu:?}/{dn:?} T={t}: int8 activation error");
        }
    }
}
