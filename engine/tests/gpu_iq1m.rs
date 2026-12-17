#![cfg(feature = "cuda")]
//! IQ1_M experts (the GSQ-RCO GGUFs) on the GPU, raw and repacked, against formats::dequant_row (ggml's
//! dequantize_row_iq1_m): the prefill dequants give the reference values exactly, the fast tile its exact int8 sums.
use luma::experts::{KS, repack, repacked_id};
use luma::formats::dequant_row;
use luma::gguf::GType;
use luma::gpu::*;

fn rng(seed: &mut u64) -> u64 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    *seed
}

/// random blocks with a sane d (its f16 bits in the top nibbles of the four scale words)
fn rows_iq1m(rows: usize, k: usize, seed: &mut u64) -> Vec<u8> {
    let mut v: Vec<u8> = (0..rows * k / 256 * 56).map(|_| rng(seed) as u8).collect();
    for blk in v.chunks_mut(56) {
        let d = half::f16::from_f32(0.01 * (1.0 + (rng(seed) % 100) as f32 * 0.01)).to_bits();
        for i in 0..4 {
            blk[49 + 2 * i] = (blk[49 + 2 * i] & 0x0f) | (((d >> (4 * i)) & 15) as u8) << 4;
        }
    }
    v
}

fn max_rel(want: &[f32], got: &[f32]) -> f32 {
    let rms = (want.iter().map(|x| (*x as f64).powi(2)).sum::<f64>() / want.len() as f64).sqrt() as f32;
    want.iter().zip(got).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max) / rms
}

#[test]
fn iq1m_dequants_and_tile_match_reference() {
    let g = Gpu::new(0).unwrap();
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let ty = GType::Iq1M;
    let id = repacked_id(ty).unwrap();
    for (rows, k) in [(96usize, 4096usize), (64, 2048)] {
        let w = rows_iq1m(rows, k, &mut seed);
        let rb = ty.row_bytes(k);
        let mut wf = vec![0f32; rows * k];
        for r in 0..rows {
            dequant_row(ty, &w[r * rb..(r + 1) * rb], &mut wf[r * k..(r + 1) * k]);
        }
        let src = g.upload(&w).unwrap();
        let rp = g.alloc(w.len()).unwrap();
        repack(&g, ty, src.ptr, rp.ptr, rows, k).unwrap();
        // f16 dequants: dq_one (dequant_f16) and iq_group8 (dequant_iq_f16_x8), raw and repacked
        let (a, b) = (g.alloc(rows * k * 2).unwrap(), g.alloc(rows * k * 2).unwrap());
        let (i8a, i8b, rsa, rsb) = (g.alloc(rows * k).unwrap(), g.alloc(rows * k).unwrap(), g.alloc(rows * 4).unwrap(), g.alloc(rows * 4).unwrap());
        for (t, p) in [(ty as u32 as i32, src.ptr), (id, rp.ptr)] {
            g.launch(g.kernel("dequant_f16").unwrap(), ((k as u32).div_ceil(256), rows as u32, 1), 256, 0,
                &[Arg::I(t), Arg::P(p), Arg::P(0), Arg::P(a.ptr), Arg::I(rows as i32), Arg::I(k as i32)]).unwrap();
            g.launch(g.kernel("dequant_iq_f16_x8").unwrap(), (((k / 8) as u32).div_ceil(256), rows as u32, 1), 256, 0,
                &[Arg::I(t), Arg::P(p), Arg::P(b.ptr), Arg::I(rows as i32), Arg::I(k as i32)]).unwrap();
            let (va, vb): (Vec<u16>, Vec<u16>) = (g.download(a.ptr, rows * k).unwrap(), g.download(b.ptr, rows * k).unwrap());
            let bad = wf.iter().zip(&va).filter(|(x, y)| half::f16::from_f32(**x).to_bits() != **y).count();
            assert_eq!(bad, 0, "{rows}x{k} type {t}: dequant_f16 is not the reference in f16");
            assert_eq!(va, vb, "{rows}x{k} type {t}: dequant_iq_f16_x8 != dequant_f16");
            // prefill's int8 rows: the IQ kernel equals the generic one
            g.launch(g.kernel("dequant_i8_rows").unwrap(), (rows as u32, 1, 1), 256, 0,
                &[Arg::I(t), Arg::P(p), Arg::P(0), Arg::P(i8a.ptr), Arg::P(rsa.ptr), Arg::I(rows as i32), Arg::I(k as i32)]).unwrap();
            g.launch(g.kernel("dequant_i8_iq_rows").unwrap(), (rows as u32, 1, 1), 256, 0,
                &[Arg::I(t), Arg::P(p), Arg::P(i8b.ptr), Arg::P(rsb.ptr), Arg::I(rows as i32), Arg::I(k as i32)]).unwrap();
            let (qa, qb): (Vec<i8>, Vec<i8>) = (g.download(i8a.ptr, rows * k).unwrap(), g.download(i8b.ptr, rows * k).unwrap());
            let (sa, sb): (Vec<f32>, Vec<f32>) = (g.download(rsa.ptr, rows).unwrap(), g.download(rsb.ptr, rows).unwrap());
            assert_eq!(qa, qb, "{rows}x{k} type {t}: dequant_i8_iq_rows != dequant_i8_rows");
            assert_eq!(sa, sb, "{rows}x{k} type {t}: row scales");
        }
        // the fast tile on the repacked layout: its exact int8-activation reference
        for t in [1usize, 3, 8] {
            let x: Vec<f32> = (0..t * k).map(|i| ((rng(&mut seed) % 2001) as f32 / 1000.0 - 1.0)).collect();
            let mut xq = vec![0f32; t * k];
            for (xb, ob) in x.chunks(256).zip(xq.chunks_mut(256)) {
                let d = xb.iter().fold(0f32, |a, &v| a.max(v.abs())) / 127.0;
                let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
                for (o, &v) in ob.iter_mut().zip(xb) {
                    *o = (v * inv).round_ties_even() * d;
                }
            }
            let dot = |xs: &[f32]| -> Vec<f32> {
                (0..t * rows)
                    .map(|i| {
                        let (tt, r) = (i / rows, i % rows);
                        wf[r * k..(r + 1) * k].iter().zip(&xs[tt * k..(tt + 1) * k]).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>() as f32
                    })
                    .collect()
            };
            let (want, want_q) = (dot(&x), dot(&xq));
            let dx = g.upload(&x).unwrap();
            let (q, d, s) = (g.alloc(t * k).unwrap(), g.alloc(t * k / 64).unwrap(), g.alloc(t * k / 32).unwrap());
            g.launch(g.kernel("quant_act").unwrap(), ((k / 256) as u32, t as u32, 1), 256, 0,
                &[Arg::P(dx.ptr), Arg::I(k as i32), Arg::P(q.ptr), Arg::P(d.ptr), Arg::P(s.ptr), Arg::P(0), Arg::P(0), Arg::P(0), Arg::I(0), Arg::I(0), Arg::I(0), Arg::I(0), Arg::P(0)]).unwrap();
            let dy = g.alloc(t * rows * 4).unwrap();
            g.launch(g.kernel("xgemv").unwrap(), ((rows as u32).div_ceil(16), 1, 1), 32 * KS as u32, 0,
                &[Arg::I(id), Arg::P(rp.ptr), Arg::I(rows as i32), Arg::I(k as i32), Arg::I(t as i32), Arg::P(q.ptr), Arg::P(d.ptr), Arg::P(s.ptr), Arg::P(dy.ptr)]).unwrap();
            let got: Vec<f32> = g.download(dy.ptr, t * rows).unwrap();
            let (eq, ef) = (max_rel(&want_q, &got), max_rel(&want, &got));
            eprintln!("IQ1_M {rows}x{k} T={t}: vs int8-x reference {eq:.1e}, vs f32 reference {ef:.2e} (max of rms)");
            assert!(eq < 1e-5, "{rows}x{k} T={t}: tile differs from its exact reference");
            assert!(ef < 2e-2, "{rows}x{k} T={t}: int8 activation error");
        }
    }
}
