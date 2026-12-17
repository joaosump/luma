#![cfg(feature = "cuda")]
//! Fast expert kernels: repacked GEMV, raw/repacked prefill dequant, and resident MoE. Q2_K / IQ3_XXS
//! use blockwise integer-dot references for quant_act + MMA, on both GPUs; float GEMV is a separate raw-path contract.
use luma::experts::{KS, ExpCfg, GpuExperts, RawExpert, repack, repacked_id};
use luma::formats::dequant_row;
use luma::gguf::GType;
use luma::gpu::*;

fn rng(seed: &mut u64) -> u64 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    *seed
}

/// random blocks with sane fp16 scales
fn random_rows(ty: GType, rows: usize, cols: usize, seed: &mut u64) -> Vec<u8> {
    let (w, b) = ty.block();
    let nb = rows * cols / w;
    let mut v: Vec<u8> = (0..nb * b).map(|_| rng(seed) as u8).collect();
    let scale_at: &[usize] = match ty {
        GType::Q8_0 | GType::Q2_0 | GType::Iq3Xxs => &[0],
        GType::Ptq1_0 => &[26],
        GType::Q2K => &[80, 82],
        GType::Q3K => &[108],
        _ => unreachable!(),
    };
    let scale = if ty == GType::Q8_0 { 1e-3 } else { 0.01 };
    for blk in 0..nb {
        for &at in scale_at {
            let s = half::f16::from_f32(scale * (1.0 + (rng(seed) % 100) as f32 * 0.01)).to_le_bytes();
            v[blk * b + at..blk * b + at + 2].copy_from_slice(&s);
        }
    }
    v
}

fn random_x(n: usize, outlier: f32, seed: &mut u64) -> Vec<f32> {
    // in [-1, 1], every 97th value scaled by `outlier`
    (0..n).map(|i| ((rng(seed) % 2001) as f32 / 1000.0 - 1.0) * if i % 97 == 0 { outlier } else { 1.0 }).collect()
}

/// quant_act on the CPU: per 256 d = amax / 127, q = round(x / d); returns q * d
fn quantized(x: &[f32]) -> Vec<f32> {
    let mut o = vec![0f32; x.len()];
    for (xb, ob) in x.chunks(256).zip(o.chunks_mut(256)) {
        let d = xb.iter().fold(0f32, |a, &v| a.max(v.abs())) / 127.0;
        let id = if d > 0.0 { 1.0 / d } else { 0.0 };
        for (o, &v) in ob.iter_mut().zip(xb) {
            *o = (v * id).round_ties_even() * d;
        }
    }
    o
}

fn rms(v: &[f32]) -> f32 {
    (v.iter().map(|x| (*x as f64).powi(2)).sum::<f64>() / v.len() as f64).sqrt() as f32
}

/// max |a - b| / rms(a)
fn err(want: &[f32], got: &[f32]) -> f32 {
    want.iter().zip(got).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max) / rms(want)
}

/// rms(a - b) / rms(a)
fn err_rms(want: &[f32], got: &[f32]) -> f32 {
    rms(&want.iter().zip(got).map(|(a, b)| a - b).collect::<Vec<_>>()) / rms(want)
}

struct QBufs {
    q: Buf,
    d: Buf,
    s: Buf,
}

fn quant(g: &Gpu, x: u64, k: usize, nvec: usize) -> QBufs {
    let b = QBufs { q: g.alloc(nvec * k).unwrap(), d: g.alloc(nvec * k / 64).unwrap(), s: g.alloc(nvec * k / 32).unwrap() };
    g.launch(g.kernel("quant_act").unwrap(), ((k / 256) as u32, nvec as u32, 1), 256, 0,
        &[Arg::P(x), Arg::I(k as i32), Arg::P(b.q.ptr), Arg::P(b.d.ptr), Arg::P(b.s.ptr), Arg::P(0), Arg::P(0), Arg::P(0), Arg::I(0), Arg::I(0), Arg::I(0), Arg::I(0), Arg::P(0), Arg::P(0), Arg::P(0), Arg::P(0), Arg::P(0)]).unwrap();
    b
}

#[test]
fn fast_gemv_matches_cpu() {
    let g = Gpu::new(0).unwrap();
    let mut seed = 0x1234_5678_9abc_def0u64;
    for ty in [GType::Q8_0, GType::Q2_0, GType::Ptq1_0, GType::Q3K] {
        for (rows, k) in [(200usize, 5120usize), (136, 2304)] {
            let w = random_rows(ty, rows, k, &mut seed);
            let rb = ty.row_bytes(k);
            let mut wf = vec![0f32; rows * k];
            for r in 0..rows {
                dequant_row(ty, &w[r * rb..(r + 1) * rb], &mut wf[r * k..(r + 1) * k]);
            }
            let src = g.upload(&w).unwrap();
            let dst = g.alloc(w.len()).unwrap();
            repack(&g, ty, src.ptr, dst.ptr, rows, k).unwrap();
            let id = repacked_id(ty).unwrap();
            // the prefill path reads the repacked store through dequant_f16
            let w16 = g.alloc(rows * k * 2).unwrap();
            g.launch(g.kernel("dequant_f16").unwrap(), ((k as u32).div_ceil(256), rows as u32, 1), 256, 0,
                &[Arg::I(id), Arg::P(dst.ptr), Arg::P(0), Arg::P(w16.ptr), Arg::I(rows as i32), Arg::I(k as i32)]).unwrap();
            let got16: Vec<half::f16> = g.download(w16.ptr, rows * k).unwrap();
            let bad = wf.iter().zip(&got16).filter(|(a, b)| (**a - b.to_f32()).abs() > 1e-3 * a.abs() + 1e-7).count();
            assert_eq!(bad, 0, "{ty:?} dequant_f16 of the repacked layout");
            for t in [1usize, 3, 6] {
                let x = random_x(t * k, 1.0, &mut seed);
                let xq = quantized(&x);
                let dot = |xs: &[f32]| -> Vec<f32> {
                    let mut y = vec![0f32; t * rows];
                    for tt in 0..t {
                        for r in 0..rows {
                            y[tt * rows + r] = wf[r * k..(r + 1) * k].iter().zip(&xs[tt * k..(tt + 1) * k]).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>() as f32;
                        }
                    }
                    y
                };
                let (want, want_q) = (dot(&x), dot(&xq));
                let dx = g.upload(&x).unwrap();
                let qb = quant(&g, dx.ptr, k, t);
                let dy = g.alloc(t * rows * 4).unwrap();
                g.launch(g.kernel("xgemv").unwrap(), ((rows as u32).div_ceil(16), 1, 1), 32 * KS, 0,
                    &[Arg::I(id), Arg::P(dst.ptr), Arg::I(rows as i32), Arg::I(k as i32), Arg::I(t as i32), Arg::P(qb.q.ptr), Arg::P(qb.d.ptr), Arg::P(qb.s.ptr), Arg::P(dy.ptr)]).unwrap();
                let got: Vec<f32> = g.download(dy.ptr, t * rows).unwrap();
                let (eq, ef) = (err(&want_q, &got), err(&want, &got));
                eprintln!("{ty:?} {rows}x{k} T={t}: vs int8-x reference {eq:.1e}, vs f32 reference: max {ef:.2e}, rms {:.2e} (of rms)", err_rms(&want, &got));
                assert!(eq < 1e-5, "{ty:?} {rows}x{k} T={t}: kernel differs from its exact reference");
                assert!(ef < 2e-2, "{ty:?} {rows}x{k} T={t}: int8 activation error");
            }
        }
    }
}

fn bf16r(x: f32) -> f32 {
    half::bf16::from_f32(x).to_f32()
}

/// rows of a matrix (raw GGUF) dotted with each of `xs` (f64 accumulation)
fn mat_dots(ty: GType, raw: &[u8], rows: usize, k: usize, xs: &[&[f32]]) -> Vec<Vec<f32>> {
    let rb = ty.row_bytes(k);
    let mut w = vec![0f32; k];
    let mut out = vec![vec![0f32; rows]; xs.len()];
    for r in 0..rows {
        dequant_row(ty, &raw[r * rb..(r + 1) * rb], &mut w);
        for (o, x) in out.iter_mut().zip(xs) {
            o[r] = w.iter().zip(*x).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>() as f32;
        }
    }
    out
}

#[test]
fn moe_fast_matches_moe_gu_down() {
    let g = Gpu::new(0).unwrap();
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let c = ExpCfg { n_layers: 2, n_experts: 14, inter: 2304, dim: 5120, lim: 10.0 };
    let kinds = [(GType::Q2_0, GType::Q2_0), (GType::Ptq1_0, GType::Q2_0), (GType::Q3K, GType::Q3K), (GType::Q2_0, GType::Q3K), (GType::Ptq1_0, GType::Ptq1_0), (GType::Q8_0, GType::Q8_0)];
    // layer 1: experts 0..10 resident, 10..14 not
    let mats: Vec<(GType, GType, Vec<u8>, Vec<u8>, Vec<u8>)> = (0..10)
        .map(|e| {
            let (gu, dn) = kinds[e % kinds.len()];
            (gu, dn, random_rows(gu, c.inter, c.dim, &mut seed), random_rows(gu, c.inter, c.dim, &mut seed), random_rows(dn, c.dim, c.inter, &mut seed))
        })
        .collect();
    let items: Vec<((usize, usize), RawExpert)> =
        mats.iter().enumerate().map(|(e, m)| ((1, e), RawExpert { gate: &m.2, up: &m.3, down: &m.4, gu: m.0, dn: m.1 })).collect();
    let old = GpuExperts::build(&g, c, &items, false).unwrap();
    let new = GpuExperts::build(&g, c, &items, true).unwrap();
    assert!(new.is_fast() && !old.is_fast());
    let k = 6;
    for t in [1usize, 3, 6] {
        // picks from 14 experts: tokens share some, a few are not resident
        let mut sel = vec![0i32; t * k];
        for tt in 0..t {
            let mut picked = vec![];
            while picked.len() < k {
                let e = (rng(&mut seed) % 14) as i32;
                if !picked.contains(&e) {
                    picked.push(e);
                }
            }
            sel[tt * k..(tt + 1) * k].copy_from_slice(&picked);
        }
        let wts: Vec<f32> = (0..t * k).map(|_| 0.05 + (rng(&mut seed) % 100) as f32 * 0.003).collect();
        let x: Vec<f32> = random_x(t * c.dim, 1.0, &mut seed);
        let mut want = vec![0f32; t * c.dim];
        for tt in 0..t {
            g.htod_sync(old.sel.ptr, &sel[tt * k..(tt + 1) * k]).unwrap();
            g.htod_sync(old.wts.ptr, &wts[tt * k..(tt + 1) * k]).unwrap();
            g.htod_sync(old.x.ptr, &x[tt * c.dim..(tt + 1) * c.dim]).unwrap();
            old.run_device(&g, 1, old.sel.ptr, old.wts.ptr, k, old.x.ptr, old.out.ptr).unwrap();
            let o: Vec<f32> = g.download(old.out.ptr, c.dim).unwrap();
            want[tt * c.dim..(tt + 1) * c.dim].copy_from_slice(&o);
        }
        g.htod_sync(new.sel.ptr, &sel).unwrap();
        g.htod_sync(new.wts.ptr, &wts).unwrap();
        g.htod_sync(new.x.ptr, &x).unwrap();
        new.run_device_fast(&g, 1, new.sel.ptr, new.wts.ptr, k, t, new.x.ptr, new.out.ptr).unwrap();
        let got: Vec<f32> = g.download(new.out.ptr, t * c.dim).unwrap();
        for tt in 0..t {
            let r = tt * c.dim..(tt + 1) * c.dim;
            let e = err(&want[r.clone()], &got[r.clone()]);
            let res = sel[tt * k..(tt + 1) * k].iter().filter(|&&e| e < 10).count();
            eprintln!("moe T={t} token {tt} ({res} resident picks) vs moe_gu + moe_down: max err {e:.2e}, rms err {:.2e} (of rms)", err_rms(&want[r.clone()], &got[r.clone()]));
            assert!(e < 0.1 && err_rms(&want[r.clone()], &got[r.clone()]) < 2.5e-2, "token {tt}");
        }
        // exact semantics: the same computation on the CPU with x and h quantized like quant_act
        let mut emu = vec![0f32; t * c.dim];
        let xq: Vec<Vec<f32>> = (0..t).map(|tt| quantized(&x[tt * c.dim..(tt + 1) * c.dim])).collect();
        for (e, m) in mats.iter().enumerate() {
            let users: Vec<(usize, usize)> = (0..t).filter_map(|tt| sel[tt * k..(tt + 1) * k].iter().position(|&s| s == e as i32).map(|j| (tt, j))).collect();
            if users.is_empty() {
                continue;
            }
            let xs: Vec<&[f32]> = users.iter().map(|&(tt, _)| xq[tt].as_slice()).collect();
            let (gt, ut) = (mat_dots(m.0, &m.2, c.inter, c.dim, &xs), mat_dots(m.0, &m.3, c.inter, c.dim, &xs));
            let hs: Vec<Vec<f32>> = users
                .iter()
                .enumerate()
                .map(|(n, &(tt, j))| {
                    let h: Vec<f32> = (0..c.inter)
                        .map(|r| {
                            let (gv, uv) = (gt[n][r].min(c.lim), ut[n][r].clamp(-c.lim, c.lim));
                            bf16r(gv / (1.0 + (-gv).exp()) * uv * wts[tt * k + j])
                        })
                        .collect();
                    quantized(&h)
                })
                .collect();
            let hr: Vec<&[f32]> = hs.iter().map(|v| v.as_slice()).collect();
            let o = mat_dots(m.1, &m.4, c.dim, c.inter, &hr);
            for (n, &(tt, _)) in users.iter().enumerate() {
                for r in 0..c.dim {
                    emu[tt * c.dim + r] += o[n][r];
                }
            }
        }
        let ee = err(&emu, &got);
        eprintln!("moe T={t}: vs the CPU emulation of quant_act + moe_*_fast: max err {ee:.1e} (of rms)");
        assert!(ee < 1e-3, "moe_*_fast semantics");
        // a layer with nothing resident gives zeros
        new.run_device_fast(&g, 0, new.sel.ptr, new.wts.ptr, k, t, new.x.ptr, new.out.ptr).unwrap();
        let z: Vec<f32> = g.download(new.out.ptr, t * c.dim).unwrap();
        assert!(z.iter().all(|&v| v == 0.0));
    }
}

/// dequant_iq_f16_x8 (GPU1's prefill dequant of IQ experts) writes exactly dequant_f16's values, on the raw
/// and the repacked layouts, and those are the CPU reference decoder's values rounded to f16.
#[test]
fn iq_f16_x8_matches_dequant_f16() {
    let g = Gpu::new(0).unwrap();
    let mut seed = 0x2545_f491_4f6c_dd1du64;
    for ty in [GType::Iq2Xxs, GType::Iq2Xs, GType::Iq2S, GType::Iq1S] {
        for (rows, k) in [(96usize, 4096usize), (64, 2048)] {
            // random blocks, each with a sane f16 d at byte 0
            let (bw, bb) = ty.block();
            let mut w: Vec<u8> = (0..rows * k / bw * bb).map(|_| rng(&mut seed) as u8).collect();
            for blk in w.chunks_mut(bb) {
                blk[..2].copy_from_slice(&half::f16::from_f32(0.01 * (1.0 + (rng(&mut seed) % 100) as f32 * 0.01)).to_le_bytes());
            }
            let rb = ty.row_bytes(k);
            let mut wf = vec![0f32; rows * k];
            for r in 0..rows {
                dequant_row(ty, &w[r * rb..(r + 1) * rb], &mut wf[r * k..(r + 1) * k]);
            }
            let src = g.upload(&w).unwrap();
            let rp = g.alloc(w.len()).unwrap();
            repack(&g, ty, src.ptr, rp.ptr, rows, k).unwrap();
            let (a, b) = (g.alloc(rows * k * 2).unwrap(), g.alloc(rows * k * 2).unwrap());
            for (id, p) in [(ty as u32 as i32, src.ptr), (repacked_id(ty).unwrap(), rp.ptr)] {
                g.launch(g.kernel("dequant_f16").unwrap(), ((k as u32).div_ceil(256), rows as u32, 1), 256, 0,
                    &[Arg::I(id), Arg::P(p), Arg::P(0), Arg::P(a.ptr), Arg::I(rows as i32), Arg::I(k as i32)]).unwrap();
                g.launch(g.kernel("dequant_iq_f16_x8").unwrap(), (((k / 8) as u32).div_ceil(256), rows as u32, 1), 256, 0,
                    &[Arg::I(id), Arg::P(p), Arg::P(b.ptr), Arg::I(rows as i32), Arg::I(k as i32)]).unwrap();
                let (va, vb): (Vec<u16>, Vec<u16>) = (g.download(a.ptr, rows * k).unwrap(), g.download(b.ptr, rows * k).unwrap());
                assert_eq!(va.iter().zip(&vb).filter(|(x, y)| x != y).count(), 0, "{ty:?} {rows}x{k} type {id}: dequant_iq_f16_x8 != dequant_f16");
                let bad = wf.iter().zip(&vb).filter(|(x, y)| half::f16::from_f32(**x).to_bits() != **y).count();
                assert_eq!(bad, 0, "{ty:?} {rows}x{k} type {id}: not the reference values in f16");
            }
        }
    }
}

// Deliberate affine, sign-parity, codebook-index and scale edges, including an entirely zero row.
fn expert_edge_rows(ty: GType, rows: usize, k: usize, seed: &mut u64) -> Vec<u8> {
    let mut raw = random_rows(ty, rows, k, seed);
    let (_, bb) = ty.block();
    let scales = [0.0, 0.015625, -0.03125, 0.000000059604645, 0.01];
    for (bid, b) in raw.chunks_mut(bb).enumerate() {
        let d = if bid < k / 256 { 0.0 } else { scales[bid % scales.len()] };
        match ty {
            GType::Q2K => {
                for (s, sc) in b[..16].iter_mut().enumerate() {
                    *sc = ((bid + s) & 15) as u8 | (((bid * 7 + s * 3) & 15) as u8) << 4;
                }
                for (i, q) in b[16..80].iter_mut().enumerate() {
                    *q = (bid * 73 + i * 29) as u8;
                }
                let dm = if bid < k / 256 { 0.0 } else { scales[(bid / 3 + 2) % scales.len()] };
                b[80..82].copy_from_slice(&half::f16::from_f32(d).to_le_bytes());
                b[82..84].copy_from_slice(&half::f16::from_f32(dm).to_le_bytes());
            }
            GType::Iq3Xxs => {
                b[..2].copy_from_slice(&half::f16::from_f32(d).to_le_bytes());
                for (i, ix) in b[2..66].iter_mut().enumerate() {
                    *ix = (bid * 67 + i) as u8;
                }
                let signs = [0u32, 1, 3, 127, 85, 42, 64, 126];
                for u in 0..8 {
                    let mut sw = (((bid + 5 * u) & 15) as u32) << 28;
                    for l in 0..4 {
                        sw |= signs[(bid + u + 3 * l) % signs.len()] << (7 * l);
                    }
                    b[66 + 4 * u..70 + 4 * u].copy_from_slice(&sw.to_le_bytes());
                }
            }
            _ => unreachable!(),
        }
    }
    raw
}

fn half_at(b: &[u8], at: usize) -> f32 {
    half::f16::from_le_bytes([b[at], b[at + 1]]).to_f32()
}

fn activation_codes(x: &[f32]) -> (Vec<i8>, Vec<f32>) {
    let mut q = vec![0i8; x.len()];
    let mut d = vec![0f32; x.len() / 256];
    for (b, (xb, qb)) in x.chunks_exact(256).zip(q.chunks_exact_mut(256)).enumerate() {
        d[b] = xb.iter().fold(0f32, |m, v| m.max(v.abs())) / 127.0;
        let inv = if d[b] > 0.0 { 1.0 / d[b] } else { 0.0 };
        for (q, x) in qb.iter_mut().zip(xb) {
            *q = (x * inv).round_ties_even() as i8;
        }
    }
    (q, d)
}

/// The MMA contract, not a dot of rounded/dequantized floats: exact s32 sums per 256-weight block followed by the
/// format's independent f32 scales, quant_act's scale, and the two k-split partial sums used by xgemv/moe_*_fast.
fn integer_dots(ty: GType, raw: &[u8], rows: usize, k: usize, x: &[f32]) -> Vec<f32> {
    let (q, dx) = activation_codes(x);
    let nb = k / 256;
    let bb = ty.block().1;
    let mut out = vec![0f32; x.len() / k * rows];
    for tt in 0..x.len() / k {
        for r in 0..rows {
            let mut part = [0f32; KS as usize];
            for b in 0..nb {
                let w = &raw[(r * nb + b) * bb..(r * nb + b + 1) * bb];
                let xq = &q[tt * k + b * 256..tt * k + (b + 1) * 256];
                let xd = dx[tt * nb + b];
                let v = match ty {
                    GType::Q2K => {
                        let (mut iq, mut im) = (0i32, 0i32);
                        for e in 0..256 {
                            let code = (w[16 + 32 * (e >> 7) + (e & 31)] >> (2 * ((e >> 5) & 3))) & 3;
                            let sc = w[e / 16];
                            iq += (sc & 15) as i32 * code as i32 * xq[e] as i32;
                            im += (sc >> 4) as i32 * xq[e] as i32;
                        }
                        xd * (half_at(w, 80) * iq as f32 - half_at(w, 82) * im as f32)
                    }
                    GType::Iq3Xxs => {
                        let mut dot = 0i32;
                        for u in 0..8 {
                            let sw = u32::from_le_bytes(w[66 + 4 * u..70 + 4 * u].try_into().unwrap());
                            let scale = (2 * (sw >> 28) + 1) as i32;
                            for l in 0..4 {
                                let s7 = (sw >> (7 * l)) & 127;
                                let signs = s7 | ((s7.count_ones() & 1) << 7);
                                for j in 0..8 {
                                    let grid = luma::iq_tables::IQ3XXS_GRID[w[2 + 8 * u + 2 * l + j / 4] as usize];
                                    let mag = ((grid >> (8 * (j & 3))) & 255) as i32;
                                    let val = if (signs >> j) & 1 != 0 { -mag } else { mag };
                                    dot += scale * val * xq[32 * u + 8 * l + j] as i32;
                                }
                            }
                        }
                        (half_at(w, 0) * 0.25) * xd * dot as f32
                    }
                    _ => unreachable!(),
                };
                part[b % KS as usize] += v;
            }
            out[tt * rows + r] = part.iter().sum();
        }
    }
    out
}

fn expected_repack(ty: GType, raw: &[u8], rows: usize, k: usize) -> Vec<u8> {
    let n = rows * k / 256;
    let mut out = vec![0u8; raw.len()];
    for (bid, b) in raw.chunks_exact(ty.block().1).enumerate() {
        match ty {
            GType::Q2K => {
                for e in 0..256 {
                    let code = (b[16 + 32 * (e >> 7) + (e & 31)] >> (2 * ((e >> 5) & 3))) & 3;
                    let q = (e >> 2) & 3;
                    out[(bid * 4 + q) * 16 + 4 * (e >> 6) + (e & 3)] |= code << (2 * ((e >> 4) & 3));
                }
                out[n * 64 + bid * 16..n * 64 + (bid + 1) * 16].copy_from_slice(&b[..16]);
                out[n * 80 + bid * 4..n * 80 + (bid + 1) * 4].copy_from_slice(&b[80..84]);
            }
            GType::Iq3Xxs => {
                for q in 0..4 {
                    for u in 0..8 {
                        for j in 0..2 {
                            out[(bid * 4 + q) * 16 + 2 * u + j] = b[2 + 8 * u + q + 4 * j];
                        }
                    }
                }
                out[n * 64 + bid * 32..n * 64 + (bid + 1) * 32].copy_from_slice(&b[66..98]);
                out[n * 96 + bid * 2..n * 96 + (bid + 1) * 2].copy_from_slice(&b[..2]);
            }
            _ => unreachable!(),
        }
    }
    out
}

fn assert_dot_close(want: &[f32], got: &[f32], context: &str) {
    let tolerance = 2e-5 * rms(want).max(1e-12);
    let worst = want.iter().zip(got).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    assert!(got.iter().all(|v| v.is_finite()) && worst <= tolerance, "{context}: max diff {worst}, tolerance {tolerance}");
}

#[test]
fn q2k_iq3_raw_repacked_prefill_and_integer_mma_both_gpus() {
    for device in [0, 1] {
        // the second GPU when the host has one
        let g = match Gpu::new(device) {
            Ok(g) => g,
            Err(e) if device > 0 => {
                eprintln!("GPU {device}: {e:#}; skipped");
                continue;
            }
            Err(e) => panic!("GPU 0: {e:#}"),
        };
        let mut seed = 0x352f_84a1_e927_60d3;
        for (ty, id) in [(GType::Q2K, 2010), (GType::Iq3Xxs, 2018)] {
            assert_eq!(repacked_id(ty).unwrap(), id);
            let (fixture, reference): (&[u8], &[u8]) = match ty {
                GType::Q2K => (include_bytes!("data/ud-iq2xxs-q2k.blocks"), include_bytes!("data/ud-iq2xxs-q2k.f32")),
                GType::Iq3Xxs => (include_bytes!("data/ud-iq2xxs-iq3xxs.blocks"), include_bytes!("data/ud-iq2xxs-iq3xxs.f32")),
                _ => unreachable!(),
            };
            for (rows, k) in [(17usize, 256usize), (32, 768), (19, 2304), (5, 8192), (3, 8448), (4, 4096)] {
                let real_blocks = rows == 4 && k == 4096;
                let raw = if real_blocks { fixture.to_vec() } else { expert_edge_rows(ty, rows, k, &mut seed) };
                assert_eq!(raw.len(), rows * ty.row_bytes(k));
                let mut wf = vec![0f32; rows * k];
                for (wr, fr) in raw.chunks_exact(ty.row_bytes(k)).zip(wf.chunks_exact_mut(k)) {
                    dequant_row(ty, wr, fr);
                }
                if real_blocks {
                    let expected: Vec<f32> = reference.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
                    assert_eq!(wf.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        "{ty:?} CPU decoder vs real GGUF/gguf-py fixture");
                    wf = expected;
                }
                let src = g.upload(&raw).unwrap();
                let rp = g.alloc(raw.len()).unwrap();
                repack(&g, ty, src.ptr, rp.ptr, rows, k).unwrap();
                let packed: Vec<u8> = g.download(rp.ptr, raw.len()).unwrap();
                assert_eq!(packed, expected_repack(ty, &raw, rows, k), "GPU{device} {ty:?} repack {rows}x{k}");
                let h = g.alloc(rows * k * 2).unwrap();
                let out = g.alloc(rows * k).unwrap();
                let rs = g.alloc(rows * 4).unwrap();
                let want_h: Vec<u16> = wf.iter().map(|v| half::f16::from_f32(*v).to_bits()).collect();
                let mut want_q = vec![0i8; rows * k];
                let mut want_s = vec![0f32; rows];
                for (r, (wr, qr)) in wf.chunks_exact(k).zip(want_q.chunks_exact_mut(k)).enumerate() {
                    let m = wr.iter().fold(0f32, |a, v| a.max(v.abs()));
                    want_s[r] = m / 127.0;
                    let inv = if m > 0.0 { 127.0 / m } else { 0.0 };
                    for (v, q) in wr.iter().zip(qr) {
                        *q = (v * inv).round_ties_even() as i8;
                    }
                }
                for (fmt, p) in [(ty as u32 as i32, src.ptr), (id, rp.ptr)] {
                    for kn in ["dequant_f16", "dequant_f16_x8"] {
                        let block_cols = if kn == "dequant_f16" { k } else { k / 8 };
                        g.launch(g.kernel(kn).unwrap(), ((block_cols as u32).div_ceil(256), rows as u32, 1), 256, 0,
                            &[Arg::I(fmt), Arg::P(p), Arg::P(0), Arg::P(h.ptr), Arg::I(rows as i32), Arg::I(k as i32)]).unwrap();
                        let got: Vec<u16> = g.download(h.ptr, rows * k).unwrap();
                        assert_eq!(got, want_h, "GPU{device} {ty:?} {fmt} {kn} {rows}x{k}");
                    }
                    if ty == GType::Iq3Xxs {
                        g.launch(g.kernel("dequant_iq_f16_x8").unwrap(), (((k / 8) as u32).div_ceil(256), rows as u32, 1), 256, 0,
                            &[Arg::I(fmt), Arg::P(p), Arg::P(h.ptr), Arg::I(rows as i32), Arg::I(k as i32)]).unwrap();
                        let got: Vec<u16> = g.download(h.ptr, rows * k).unwrap();
                        assert_eq!(got, want_h, "GPU{device} IQ3_XXS {fmt} specialized f16");
                    }
                    // Generic is also the IQ prefill fallback beyond 8192 columns.
                    g.launch(g.kernel("dequant_i8_rows").unwrap(), (rows as u32, 1, 1), 256, 0,
                        &[Arg::I(fmt), Arg::P(p), Arg::P(0), Arg::P(out.ptr), Arg::P(rs.ptr), Arg::I(rows as i32), Arg::I(k as i32)]).unwrap();
                    let got_q: Vec<i8> = g.download(out.ptr, rows * k).unwrap();
                    let got_s: Vec<f32> = g.download(rs.ptr, rows).unwrap();
                    assert_eq!(got_q, want_q, "GPU{device} {ty:?} {fmt} generic int8 rows");
                    assert_eq!(got_s, want_s, "GPU{device} {ty:?} {fmt} generic row scales");
                    if ty == GType::Q2K || k <= 8192 {
                        let kn = if ty == GType::Q2K { "dequant_i8_q2k_rows" } else { "dequant_i8_iq_rows" };
                        g.launch(g.kernel(kn).unwrap(), (rows as u32, 1, 1), 256, 0,
                            &[Arg::I(fmt), Arg::P(p), Arg::P(out.ptr), Arg::P(rs.ptr), Arg::I(rows as i32), Arg::I(k as i32)]).unwrap();
                        let got_q: Vec<i8> = g.download(out.ptr, rows * k).unwrap();
                        let got_s: Vec<f32> = g.download(rs.ptr, rows).unwrap();
                        assert_eq!(got_q, want_q, "GPU{device} {ty:?} {fmt} specialized int8 rows");
                        assert_eq!(got_s, want_s, "GPU{device} {ty:?} {fmt} specialized row scales");
                    }
                    if rows % 4 == 0 {
                        // Hybrid-prefill IMMA consumes these exact row int8 values. Assert s32 equality, not a
                        // zero-tolerance float GEMM against the unquantized GGUF matrix.
                        let xq: Vec<i8> = (0..4 * k).map(|i| (((i * 37) % 255) as i16 - 127) as i8).collect();
                        let xg = g.upload(&xq).unwrap();
                        let yg = g.alloc(4 * rows * 4).unwrap();
                        g.gemm_i8(xg.ptr, out.ptr, yg.ptr, 4, k, rows, rows).unwrap();
                        let got: Vec<i32> = g.download(yg.ptr, 4 * rows).unwrap();
                        let mut want = vec![0i32; 4 * rows];
                        for tt in 0..4 {
                            for r in 0..rows {
                                want[tt * rows + r] = xq[tt * k..(tt + 1) * k].iter().zip(&want_q[r * k..(r + 1) * k])
                                    .map(|(a, b)| *a as i32 * *b as i32).sum();
                            }
                        }
                        assert_eq!(got, want, "GPU{device} {ty:?} {fmt} prefill int8 GEMM");
                    }
                }
                for t in [1usize, 3, 8] {
                    let mut x: Vec<f32> = (0..t * k).map(|_| ((rng(&mut seed) % 509) as f32 - 254.0) * 0.5).collect();
                    for xb in x.chunks_exact_mut(256) {
                        xb[..5].copy_from_slice(&[127.0, -0.5, 0.5, -1.5, 1.5]); // d=1, ties-to-even
                    }
                    if k > 256 { x[256..512].fill(0.0); }
                    if t > 1 { x[(t - 1) * k..t * k].fill(0.0); }
                    let want = integer_dots(ty, &raw, rows, k, &x);
                    let xg = g.upload(&x).unwrap();
                    let qb = quant(&g, xg.ptr, k, t);
                    let yg = g.alloc(t * rows * 4).unwrap();
                    g.launch(g.kernel("xgemv").unwrap(), ((rows as u32).div_ceil(16), 1, 1), 32 * KS, 0,
                        &[Arg::I(id), Arg::P(rp.ptr), Arg::I(rows as i32), Arg::I(k as i32), Arg::I(t as i32),
                          Arg::P(qb.q.ptr), Arg::P(qb.d.ptr), Arg::P(qb.s.ptr), Arg::P(yg.ptr)]).unwrap();
                    let got: Vec<f32> = g.download(yg.ptr, t * rows).unwrap();
                    assert_dot_close(&want, &got, &format!("GPU{device} {ty:?} {rows}x{k} T={t} integer-dot reference"));
                }
            }
        }
    }
}

#[test]
fn q2k_iq3_resident_moe_both_gpus() {
    for device in [0, 1] {
        // the second GPU when the host has one
        let g = match Gpu::new(device) {
            Ok(g) => g,
            Err(e) if device > 0 => {
                eprintln!("GPU {device}: {e:#}; skipped");
                continue;
            }
            Err(e) => panic!("GPU 0: {e:#}"),
        };
        let mut seed = 0x85ba_6e37_4120_f9d1;
        let c = ExpCfg { n_layers: 2, n_experts: 5, inter: 512, dim: 768, lim: 10.0 };
        let kinds = [(GType::Q2K, GType::Q2K), (GType::Iq3Xxs, GType::Iq3Xxs), (GType::Q2K, GType::Iq3Xxs), (GType::Iq3Xxs, GType::Q2K)];
        let mats: Vec<_> = kinds.iter().map(|&(gu, dn)| (
            gu, dn, random_rows(gu, c.inter, c.dim, &mut seed),
            random_rows(gu, c.inter, c.dim, &mut seed), random_rows(dn, c.dim, c.inter, &mut seed),
        )).collect();
        let items: Vec<_> = mats.iter().enumerate().map(|(e, m)| (
            (1, e), RawExpert { gate: &m.2, up: &m.3, down: &m.4, gu: m.0, dn: m.1 },
        )).collect();
        let raw = GpuExperts::build(&g, c, &items, false).unwrap();
        let fast = GpuExperts::build(&g, c, &items, true).unwrap();
        for (e, m) in mats.iter().enumerate() {
            let (_, _, _, gt, dt) = fast.slot_ptrs(1, e).unwrap();
            assert_eq!((gt, dt), (repacked_id(m.0).unwrap(), repacked_id(m.1).unwrap()));
            let (_, _, _, gt, dt) = raw.slot_ptrs(1, e).unwrap();
            assert_eq!((gt, dt), (m.0 as u32 as i32, m.1 as u32 as i32));
        }
        let picks = 3;
        for t in [1usize, 3, 8] {
            let x = random_x(t * c.dim, 1.0, &mut seed);
            let sel: Vec<i32> = (0..t).flat_map(|tt| [tt as i32 % 4, (tt as i32 + 1) % 4, 4]).collect();
            let wts: Vec<f32> = (0..t * picks).map(|j| 0.1 + (j % 3) as f32 * 0.07).collect();
            let mut want = vec![0f32; t * c.dim];
            let mut want_raw = vec![0f32; t * c.dim];
            for tt in 0..t {
                let xt = &x[tt * c.dim..(tt + 1) * c.dim];
                for j in 0..picks {
                    let e = sel[tt * picks + j] as usize;
                    if e >= mats.len() { continue; }
                    let m = &mats[e];
                    let gv = integer_dots(m.0, &m.2, c.inter, c.dim, xt);
                    let uv = integer_dots(m.0, &m.3, c.inter, c.dim, xt);
                    let gr = mat_dots(m.0, &m.2, c.inter, c.dim, &[xt]);
                    let ur = mat_dots(m.0, &m.3, c.inter, c.dim, &[xt]);
                    let hidden = |g: &[f32], u: &[f32]| -> Vec<f32> {
                        g.iter().zip(u).map(|(&g, &u)| {
                            let (gv, uv) = (g.min(c.lim), u.clamp(-c.lim, c.lim));
                            bf16r(gv / (1.0 + (-gv).exp()) * uv * wts[tt * picks + j])
                        }).collect()
                    };
                    let h = hidden(&gv, &uv);
                    let hr = hidden(&gr[0], &ur[0]);
                    let y = integer_dots(m.1, &m.4, c.dim, c.inter, &h);
                    let yr = mat_dots(m.1, &m.4, c.dim, c.inter, &[&hr]);
                    for r in 0..c.dim {
                        want[tt * c.dim + r] += y[r];
                        want_raw[tt * c.dim + r] += yr[0][r];
                    }
                }
                // Raw device-driven kernels must dispatch both affine and codebook formats, not the Q8 fallback.
                g.htod_sync(raw.sel.ptr, &sel[tt * picks..(tt + 1) * picks]).unwrap();
                g.htod_sync(raw.wts.ptr, &wts[tt * picks..(tt + 1) * picks]).unwrap();
                g.htod_sync(raw.x.ptr, xt).unwrap();
                raw.run_device(&g, 1, raw.sel.ptr, raw.wts.ptr, picks, raw.x.ptr, raw.out.ptr).unwrap();
                let got: Vec<f32> = g.download(raw.out.ptr, c.dim).unwrap();
                assert!(err(&want_raw[tt * c.dim..(tt + 1) * c.dim], &got) < 2e-3, "GPU{device} raw MoE token {tt}");
                let resident: Vec<(usize, f32)> = (0..picks).filter_map(|j| {
                    let e = sel[tt * picks + j] as usize;
                    (e < mats.len()).then_some((e, wts[tt * picks + j]))
                }).collect();
                raw.run(&g, 1, &resident, raw.x.ptr, raw.out.ptr).unwrap();
                let got: Vec<f32> = g.download(raw.out.ptr, c.dim).unwrap();
                assert!(err(&want_raw[tt * c.dim..(tt + 1) * c.dim], &got) < 2e-3, "GPU{device} raw host launch token {tt}");
            }
            g.htod_sync(fast.sel.ptr, &sel).unwrap();
            g.htod_sync(fast.wts.ptr, &wts).unwrap();
            g.htod_sync(fast.x.ptr, &x).unwrap();
            fast.run_device_fast(&g, 1, fast.sel.ptr, fast.wts.ptr, picks, t, fast.x.ptr, fast.out.ptr).unwrap();
            let got: Vec<f32> = g.download(fast.out.ptr, t * c.dim).unwrap();
            assert!(err(&want, &got) < 2e-3, "GPU{device} MoE T={t} integer-dot reference");
            fast.run_device_fast(&g, 0, fast.sel.ptr, fast.wts.ptr, picks, t, fast.x.ptr, fast.out.ptr).unwrap();
            let got: Vec<f32> = g.download(fast.out.ptr, t * c.dim).unwrap();
            assert!(got.iter().all(|&v| v == 0.0), "GPU{device} empty residency");
        }
    }
}
