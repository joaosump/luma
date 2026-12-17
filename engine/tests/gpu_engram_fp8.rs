#![cfg(feature = "cuda")]
//! [from lxe/dsx 75581c5 / cf73b39] The Engram projections uploaded as FP8 + 32x32 E8M0 scales (converted
//! exactly from the GGUF's F16 by numerics::f16_to_fp8b32) against the F16 upload, kernel by kernel, every output bit:
//! decode (gemv_f16_1 / gemv_f16 at T = 1 and 3 vs gemv_fp8b32_o1 / gemv_fp8b32_o) and prefill's weight expansions
//! (dequant_f16_x8 and dequant_i8_rows, type 1 = F16 vs 1000 = FP8). LUMA_MODEL=dsx-t16 GGUF: the real layer 1 and 14
//! projections; otherwise random FP8 codes and scales at the projection's shape. The speed test is --ignored:
//!   LUMA_MODEL=... cargo test --release --features cuda --test gpu_engram_fp8 -- --ignored --nocapture
use luma::gpu::*;

const ROWS: usize = 25600;
const COLS: usize = 6144;

fn rng(seed: &mut u64) -> u64 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    *seed
}

/// (name, F16 matrix [ROWS][COLS]): the model's Engram projections, or one random FP8-derived matrix
fn matrices() -> Vec<(String, Vec<half::f16>)> {
    if let Ok(p) = std::env::var("LUMA_MODEL") {
        let m = luma::model::Model::load(std::path::Path::new(&p), None).unwrap();
        return m
            .layers
            .iter()
            .filter_map(|l| l.engram_kv.as_ref())
            .map(|w| {
                assert_eq!((w.ty, w.rows, w.cols), (luma::gguf::GType::F16, ROWS, COLS));
                let h: &[half::f16] = unsafe { std::slice::from_raw_parts(w.bytes().as_ptr().cast(), ROWS * COLS) };
                (w.name.clone(), h.to_vec())
            })
            .collect();
    }
    let mut seed = 0x5eed_e17a_0f8b_32u64;
    let q: Vec<u8> = (0..ROWS * COLS).map(|_| rng(&mut seed) as u8).map(|b| if b & 0x7F == 0x7F { 0x7E } else { b }).collect();
    let sc: Vec<u8> = (0..ROWS / 32 * COLS / 32).map(|_| 109 + (rng(&mut seed) % 8) as u8).collect();
    let nb = COLS / 32;
    let h = (0..ROWS * COLS).map(|i| half::f16::from_f32(luma::model::fp8_e4m3_to_f32(q[i]) * luma::model::e8m0_to_f32(sc[i / COLS / 32 * nb + i % COLS / 32]))).collect();
    vec![("random".into(), h)]
}

fn bits_differ(a: &[f32], b: &[f32]) -> usize {
    a.iter().zip(b).filter(|(p, q)| p.to_bits() != q.to_bits()).count()
}

#[test]
fn engram_fp8_is_bit_identical_to_f16() {
    let g = Gpu::new(0).unwrap();
    for (name, h) in matrices() {
        let (q, sc) = luma::numerics::f16_to_fp8b32(&h, ROWS, COLS).expect("the F16 projection converts exactly");
        let (w16, w8, s8) = (g.upload(&h).unwrap(), g.upload(&q).unwrap(), g.upload(&sc).unwrap());
        // activations: random, and T = 3 rows with distinct values
        let t = 3;
        let mut seed = 0x1234_5678u64 ^ name.len() as u64;
        let x: Vec<f32> = (0..t * COLS).map(|_| ((rng(&mut seed) % 20001) as f32 / 10000.0 - 1.0) * 3.0).collect();
        let xb = g.upload(&x).unwrap();
        let (ya, yb) = (g.alloc(t * ROWS * 4).unwrap(), g.alloc(t * ROWS * 4).unwrap());
        let run = |kname: &str, w: u64, tt: usize, y: u64| {
            g.memset(y, t * ROWS * 4).unwrap();
            g.launch(g.kernel(kname).unwrap(), ((ROWS as u32).div_ceil(4), 1, 1), 128, 0,
                &[Arg::P(w), Arg::P(xb.ptr), Arg::P(y), Arg::I(ROWS as i32), Arg::I(COLS as i32), Arg::I(tt as i32), Arg::I(COLS as i32), Arg::I(ROWS as i32), Arg::P(s8.ptr)]).unwrap();
            g.sync().unwrap();
            g.download::<f32>(y, t * ROWS).unwrap()
        };
        for (k16, k8, tt) in [("gemv_f16_1", "gemv_fp8b32_o1", 1), ("gemv_f16", "gemv_fp8b32_o", 1), ("gemv_f16", "gemv_fp8b32_o", 3)] {
            let a = run(k16, w16.ptr, tt, ya.ptr);
            let b = run(k8, w8.ptr, tt, yb.ptr);
            let d = bits_differ(&a[..tt * ROWS], &b[..tt * ROWS]);
            println!("{name}: {k8} vs {k16}, T = {tt}: {d} of {} outputs differ in any bit", tt * ROWS);
            assert_eq!(d, 0);
            assert!(a[..tt * ROWS].iter().any(|v| *v != 0.0));
        }
        // prefill: f16 expansion (gemm's dequant16) and int8 rows (gemm8)
        let (o16a, o16b) = (g.alloc(ROWS * COLS * 2).unwrap(), g.alloc(ROWS * COLS * 2).unwrap());
        for (id, w, s, o) in [(1, w16.ptr, 0u64, o16a.ptr), (1000, w8.ptr, s8.ptr, o16b.ptr)] {
            g.launch(g.kernel("dequant_f16_x8").unwrap(), (((COLS / 8) as u32).div_ceil(256), ROWS as u32, 1), 256, 0,
                &[Arg::I(id), Arg::P(w), Arg::P(s), Arg::P(o), Arg::I(ROWS as i32), Arg::I(COLS as i32)]).unwrap();
        }
        g.sync().unwrap();
        let (a, b): (Vec<u16>, Vec<u16>) = (g.download(o16a.ptr, ROWS * COLS).unwrap(), g.download(o16b.ptr, ROWS * COLS).unwrap());
        let d = a.iter().zip(&b).filter(|(p, q)| p != q).count();
        println!("{name}: dequant_f16_x8 FP8 vs F16: {d} of {} values differ", ROWS * COLS);
        assert_eq!(d, 0);
        let (sa, sb) = (g.alloc(ROWS * 4).unwrap(), g.alloc(ROWS * 4).unwrap());
        for (id, w, s, o, rs) in [(1, w16.ptr, 0u64, o16a.ptr, sa.ptr), (1000, w8.ptr, s8.ptr, o16b.ptr, sb.ptr)] {
            g.launch(g.kernel("dequant_i8_rows").unwrap(), (ROWS as u32, 1, 1), 256, 0,
                &[Arg::I(id), Arg::P(w), Arg::P(s), Arg::P(o), Arg::P(rs), Arg::I(ROWS as i32), Arg::I(COLS as i32)]).unwrap();
        }
        g.sync().unwrap();
        let (a, b): (Vec<i8>, Vec<i8>) = (g.download(o16a.ptr, ROWS * COLS).unwrap(), g.download(o16b.ptr, ROWS * COLS).unwrap());
        let d = a.iter().zip(&b).filter(|(p, q)| p != q).count();
        let (ra, rb): (Vec<f32>, Vec<f32>) = (g.download(sa.ptr, ROWS).unwrap(), g.download(sb.ptr, ROWS).unwrap());
        let dr = bits_differ(&ra, &rb);
        println!("{name}: dequant_i8_rows FP8 vs F16: {d} of {} codes, {dr} of {ROWS} row scales differ", ROWS * COLS);
        assert_eq!((d, dr), (0, 0));
    }
}

#[test]
#[ignore]
fn engram_fp8_gemv_speed() {
    let g = Gpu::new(0).unwrap();
    let (_, h) = matrices().swap_remove(0);
    let (q, sc) = luma::numerics::f16_to_fp8b32(&h, ROWS, COLS).unwrap();
    let (w16, w8, s8) = (g.upload(&h).unwrap(), g.upload(&q).unwrap(), g.upload(&sc).unwrap());
    let x: Vec<f32> = (0..COLS).map(|i| (i % 17) as f32 * 0.1 - 0.8).collect();
    let (xb, y) = (g.upload(&x).unwrap(), g.alloc(ROWS * 4).unwrap());
    let (e0, e1) = (g.timed_event().unwrap(), g.timed_event().unwrap());
    let ks = [("gemv_f16_1", w16.ptr, ROWS * COLS * 2), ("gemv_fp8b32_o1", w8.ptr, ROWS * COLS + ROWS * COLS / 1024)];
    let mut t = [vec![], vec![]];
    for _ in 0..41 {
        for (i, (k, w, _)) in ks.iter().enumerate() {
            g.record(e0, false).unwrap();
            g.launch(g.kernel(k).unwrap(), ((ROWS as u32).div_ceil(4), 1, 1), 128, 0,
                &[Arg::P(*w), Arg::P(xb.ptr), Arg::P(y.ptr), Arg::I(ROWS as i32), Arg::I(COLS as i32), Arg::I(1), Arg::I(COLS as i32), Arg::I(ROWS as i32), Arg::P(s8.ptr)]).unwrap();
            g.record(e1, false).unwrap();
            g.sync().unwrap();
            t[i].push(g.elapsed_ms(e0, e1).unwrap());
        }
    }
    for (i, (k, _, bytes)) in ks.iter().enumerate() {
        t[i].sort_by(f32::total_cmp);
        let ms = t[i][t[i].len() / 2];
        println!("{k}: {:.1} us median ({:.1}..{:.1}), {:.0} GB/s", ms * 1e3, t[i][0] * 1e3, t[i][t[i].len() - 1] * 1e3, *bytes as f64 / ms as f64 / 1e6);
    }
}
