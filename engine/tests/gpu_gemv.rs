#![cfg(feature = "cuda")]
//! GPU GEMV kernels vs the CPU block decoders on random blocks.
use luma::formats::dequant_row;
use luma::gguf::GType;
use luma::gpu::*;

fn rng(seed: &mut u64) -> u64 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    *seed
}

fn random_rows(ty: GType, rows: usize, cols: usize, seed: &mut u64) -> Vec<u8> {
    let (w, b) = ty.block();
    let nb = rows * cols / w;
    let mut v = vec![0u8; nb * b];
    for x in v.iter_mut() {
        *x = rng(seed) as u8;
    }
    // sane fp16 scales
    let scale_at: &[usize] = match ty {
        GType::Q8_0 | GType::Q2_0 | GType::Iq3Xxs => &[0],
        GType::Ptq1_0 => &[26],
        GType::Q2K => &[80, 82],
        GType::Q3K => &[108],
        GType::Q5K => &[0, 2],
        _ => &[],
    };
    for blk in 0..nb {
        for &o in scale_at {
            let s = half::f16::from_f32(0.01 + (rng(seed) % 100) as f32 * 1e-4).to_le_bytes();
            v[blk * b + o..blk * b + o + 2].copy_from_slice(&s);
        }
        if ty == GType::Ptq1_0 {
            // valid base-3 bytes only (<= 242 after the ceil mapping is any byte; all bytes decode, keep as is)
        }
    }
    v
}

#[test]
fn gemv_kernels_match_cpu() {
    let g = Gpu::new(0).unwrap();
    let mut seed = 0x1234_5678_9abc_def0u64;
    for (ty, kname) in [(GType::Q8_0, "gemv_q8_0"), (GType::Q2_0, "gemv_q2_0"), (GType::Ptq1_0, "gemv_ptq1_0"), (GType::Q3K, "gemv_q3_k")] {
        let (rows, cols, t) = (96usize, 5120usize, 3usize);
        let w = random_rows(ty, rows, cols, &mut seed);
        let x: Vec<f32> = (0..t * cols).map(|_| (rng(&mut seed) % 2001) as f32 / 1000.0 - 1.0).collect();
        let mut want = vec![0f32; t * rows];
        let rb = ty.row_bytes(cols);
        let mut buf = vec![0f32; cols];
        for r in 0..rows {
            dequant_row(ty, &w[r * rb..(r + 1) * rb], &mut buf);
            for tt in 0..t {
                want[tt * rows + r] = buf.iter().zip(&x[tt * cols..(tt + 1) * cols]).map(|(a, b)| (*a as f64) * (*b as f64)).sum::<f64>() as f32;
            }
        }
        let (dw, dx, dy) = (g.upload(&w).unwrap(), g.upload(&x).unwrap(), g.alloc(t * rows * 4).unwrap());
        g.launch(g.kernel(kname).unwrap(), ((rows as u32).div_ceil(4), 1, 1), 128, 0,
            &[Arg::P(dw.ptr), Arg::P(dx.ptr), Arg::P(dy.ptr), Arg::I(rows as i32), Arg::I(cols as i32), Arg::I(t as i32), Arg::I(cols as i32), Arg::I(rows as i32)]).unwrap();
        let got: Vec<f32> = g.download(dy.ptr, t * rows).unwrap();
        let maxrel = want.iter().zip(&got).map(|(a, b)| (a - b).abs() / a.abs().max(1e-2)).fold(0f32, f32::max);
        eprintln!("{kname}: max rel err {maxrel:.2e}");
        assert!(maxrel < 1e-3, "{kname}");
    }
}

#[test]
fn dequant_gemm_matches_gemv() {
    let g = Gpu::new(0).unwrap();
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    for (ty, kname, id) in [(GType::Q8_0, "gemv_q8_0", 8), (GType::Q2_0, "gemv_q2_0", 42), (GType::Ptq1_0, "gemv_ptq1_0", 143), (GType::Q3K, "gemv_q3_k", 11), (GType::Q5K, "gemv_q5_k", 13)] {
        let (rows, cols, t) = (256usize, 5120usize, 8usize);
        let w = random_rows(ty, rows, cols, &mut seed);
        let x: Vec<f32> = (0..t * cols).map(|_| ((rng(&mut seed) % 2001) as f32 / 1000.0 - 1.0) * 0.5).collect();
        let (dw, dx) = (g.upload(&w).unwrap(), g.upload(&x).unwrap());
        let (y1, y2) = (g.alloc(t * rows * 4).unwrap(), g.alloc(t * rows * 4).unwrap());
        g.launch(g.kernel(kname).unwrap(), ((rows as u32).div_ceil(4), 1, 1), 128, 0,
            &[Arg::P(dw.ptr), Arg::P(dx.ptr), Arg::P(y1.ptr), Arg::I(rows as i32), Arg::I(cols as i32), Arg::I(t as i32), Arg::I(cols as i32), Arg::I(rows as i32)]).unwrap();
        let (wh, xh) = (g.alloc(rows * cols * 2).unwrap(), g.alloc(t * cols * 2).unwrap());
        g.launch(g.kernel("dequant_f16").unwrap(), ((cols as u32).div_ceil(256), rows as u32, 1), 256, 0,
            &[Arg::I(id), Arg::P(dw.ptr), Arg::P(0), Arg::P(wh.ptr), Arg::I(rows as i32), Arg::I(cols as i32)]).unwrap();
        g.launch(g.kernel("to_f16").unwrap(), (((t * cols) as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(dx.ptr), Arg::P(xh.ptr), Arg::I((t * cols) as i32)]).unwrap();
        g.gemm_f16(xh.ptr, wh.ptr, y2.ptr, t, cols, rows, rows).unwrap();
        let (a, b): (Vec<f32>, Vec<f32>) = (g.download(y1.ptr, t * rows).unwrap(), g.download(y2.ptr, t * rows).unwrap());
        let scale = a.iter().fold(0f32, |m, v| m.max(v.abs()));
        let maxd = a.iter().zip(&b).map(|(p, q)| (p - q).abs()).fold(0f32, f32::max) / scale;
        eprintln!("{kname} vs dequant+cuBLAS: max |diff| / max |y| = {maxd:.2e}");
        assert!(maxd < 5e-3, "{kname}");
    }
}

/// Q5_K (Unsloth's shared experts): gemv_q5_k against the CPU decoder in f64 (T = 3, strided x and y),
/// and dequant_f16's values (dq_one, the prefill path) against the CPU decoder's rounded to f16.
#[test]
fn q5k_gemv_and_dequant() {
    let g = Gpu::new(0).unwrap();
    let mut seed = 0x51ab_3c0d_e9f2_7746u64;
    let (rows, k, t) = (37usize, 5120usize, 3usize);
    let (ldx, ldy) = (k + 32, rows + 5);
    let raw = random_rows(GType::Q5K, rows, k, &mut seed);
    let x: Vec<f32> = (0..t * ldx).map(|_| (rng(&mut seed) % 2001) as f32 / 1000.0 - 1.0).collect();
    let (mut want, mut wf) = (vec![0f32; t * ldy], vec![0f32; rows * k]);
    for r in 0..rows {
        let w = &mut wf[r * k..(r + 1) * k];
        dequant_row(GType::Q5K, &raw[r * GType::Q5K.row_bytes(k)..(r + 1) * GType::Q5K.row_bytes(k)], w);
        for tt in 0..t {
            want[tt * ldy + r] = w.iter().zip(&x[tt * ldx..tt * ldx + k]).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>() as f32;
        }
    }
    let (wg, xg, yg) = (g.upload(&raw).unwrap(), g.upload(&x).unwrap(), g.alloc_zeroed(t * ldy * 4).unwrap());
    g.launch(g.kernel("gemv_q5_k").unwrap(), ((rows as u32).div_ceil(4), 1, 1), 128, 0,
        &[Arg::P(wg.ptr), Arg::P(xg.ptr), Arg::P(yg.ptr), Arg::I(rows as i32), Arg::I(k as i32), Arg::I(t as i32), Arg::I(ldx as i32), Arg::I(ldy as i32)]).unwrap();
    let got: Vec<f32> = g.download(yg.ptr, t * ldy).unwrap();
    let rms = (want.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / (t * rows) as f64).sqrt() as f32;
    let worst = want.iter().zip(&got).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    eprintln!("gemv_q5_k: max diff {worst:.2e}, rms {rms:.2e}");
    assert!(got.iter().all(|v| v.is_finite()) && worst < 1e-5 * rms, "gemv_q5_k: max diff {worst}, rms {rms}");
    let wh = g.alloc(rows * k * 2).unwrap();
    g.launch(g.kernel("dequant_f16").unwrap(), ((k as u32).div_ceil(256), rows as u32, 1), 256, 0,
        &[Arg::I(13), Arg::P(wg.ptr), Arg::P(0), Arg::P(wh.ptr), Arg::I(rows as i32), Arg::I(k as i32)]).unwrap();
    let h: Vec<u16> = g.download(wh.ptr, rows * k).unwrap();
    // the GPU may fuse d sc q - dmin m into one FMA: at most one f16 step apart, and rarely
    let off: Vec<usize> = (0..rows * k).filter(|&i| h[i] != half::f16::from_f32(wf[i]).to_bits()).collect();
    assert!(off.iter().all(|&i| (h[i] as i32 - half::f16::from_f32(wf[i]).to_bits() as i32).abs() <= 1) && off.len() * 1000 < rows * k, "dequant_f16 Q5_K: {} values differ", off.len());
}

/// The raw expert fallback is a float GEMV, unlike the fast path's quant_act + integer MMA contract.
/// Exercise both format-specific host launch names, partial row tiles and independent input/output token strides.
#[test]
fn q2k_iq3_raw_gemv_both_gpus() {
    for device in [0, 1] {
        let g = Gpu::new(device).unwrap();
        let mut seed = 0xb6e4_280a_71d3_095f;
        for (ty, kn) in [(GType::Q2K, "gemv_q2_k"), (GType::Iq3Xxs, "gemv_iq3_xxs")] {
            let (rows, k, t) = (19usize, 768usize, 3usize);
            let (ldx, ldy) = (k + 32, rows + 5);
            let raw = random_rows(ty, rows, k, &mut seed);
            let x: Vec<f32> = (0..t * ldx).map(|_| (rng(&mut seed) % 2001) as f32 / 1000.0 - 1.0).collect();
            let mut want = vec![0f32; t * ldy];
            let mut w = vec![0f32; k];
            for r in 0..rows {
                dequant_row(ty, &raw[r * ty.row_bytes(k)..(r + 1) * ty.row_bytes(k)], &mut w);
                for tt in 0..t {
                    want[tt * ldy + r] = w.iter().zip(&x[tt * ldx..tt * ldx + k]).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>() as f32;
                }
            }
            let (wg, xg, yg) = (g.upload(&raw).unwrap(), g.upload(&x).unwrap(), g.alloc_zeroed(t * ldy * 4).unwrap());
            g.launch(g.kernel(kn).unwrap(), ((rows as u32).div_ceil(4), 1, 1), 128, 0,
                &[Arg::P(wg.ptr), Arg::P(xg.ptr), Arg::P(yg.ptr), Arg::I(rows as i32), Arg::I(k as i32),
                  Arg::I(t as i32), Arg::I(ldx as i32), Arg::I(ldy as i32)]).unwrap();
            let got: Vec<f32> = g.download(yg.ptr, t * ldy).unwrap();
            let scale = (want.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / (t * rows) as f64).sqrt() as f32;
            let worst = want.iter().zip(&got).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            assert!(got.iter().all(|v| v.is_finite()) && worst < 2e-5 * scale, "GPU{device} {kn}: max diff {worst}, rms {scale}");
            for tt in 0..t {
                assert!(got[tt * ldy + rows..(tt + 1) * ldy].iter().all(|&v| v == 0.0), "GPU{device} {kn} output padding");
            }
        }
    }
}
