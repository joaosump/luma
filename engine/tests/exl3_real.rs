//! EXL3 mul1 experts on real matrices of turboderp's DeepSeek-V4.1-Flash-1017 1.68bpw quant against
//! exllamav3's own decode: LUMA_EXL3_DATA=DIR written by quant/exl3_oracle.py (l{L}.{role}.e{E}.t{TY}.k{K}.n{N}.bin:
//! the matrix as stored in the converted GGUF; .oracle: exllamav3's `reconstruct` of the checkpoint's trellis, fp16
//! [K][N], row = input). Skipped without it.
//! - t16::decode_inner equals the oracle bit for bit (every weight; K 1.5 and 2; gate, up and down);
//! - the CPU kernels (m1k: SIMD one token, multi-token, scalar) equal a GEMV built from the oracle alone, bit for bit:
//!   each weight's B recovered from its fp16 value (B = round((w + 3.453125) 2^17 / 887), unique since |fp16 - exact|
//!   <= 2^-10 < half a step of 887 / 2^17), exact integer sums per 256-group, then the stated f32 epilogue
//!   f = fma(d, fma(887/2^17, I, -(238/2^17) s), f).
mod exl3_common;
use luma::cpu::m1k;
use luma::cpu::t16k::{Act, isa, scales};
use luma::t16;
use exl3_common::{load, oracle_b, oracle_gemv, xvec};
use half::f16;

#[test]
fn exl3_real_matrices() {
    let Ok(dir) = std::env::var("LUMA_EXL3_DATA") else {
        eprintln!("LUMA_EXL3_DATA not set: skipped");
        return;
    };
    let mats = load(&dir);
    assert!(!mats.is_empty(), "no .bin matrices in {dir}");
    println!("m1k CPU kernel: {:?}", isa());
    let same = |p: &[f32], q: &[f32]| p.len() == q.len() && p.iter().zip(q).all(|(a, b)| a.to_bits() == b.to_bits());
    for m in &mats {
        let (k, n, k2) = (m.k, m.n, t16::k2(m.ty).unwrap());
        let (tr, _, _) = t16::parts(&m.bytes, m.ty, k, n);
        let inner = t16::decode_inner(tr, m.ty, k, n);
        let bad = inner.iter().zip(&m.oracle).filter(|(a, o)| f16::from_bits(**o).to_f32() != **a).count();
        assert_eq!(bad, 0, "{}: decode_inner differs from exllamav3's reconstruct in {bad} of {} weights", m.name, k * n);
        let b = oracle_b(m);
        let suh = scales(&m.bytes, k2, k, n).0;
        let acts: Vec<Act> = (0..6)
            .map(|t| {
                let mut a = Act::default();
                m1k::prep(&xvec(k, t as u64), suh, k, &mut a);
                a
            })
            .collect();
        let want: Vec<Vec<f32>> = acts.iter().map(|a| oracle_gemv(m, &b, a, 0, k / 256)).collect();
        let mut one = vec![0f32; n];
        m1k::gemv(&m.bytes, k2, k, n, &acts[0], 0, n / 16, &mut one);
        assert!(same(&one, &want[0]), "{}: m1k::gemv vs the oracle GEMV", m.name);
        let mut sc = vec![0f32; n];
        m1k::gemv_scalar(&m.bytes, k2, k, n, &acts[0], 0, n / 16, &mut sc);
        assert!(same(&sc, &want[0]), "{}: m1k::gemv_scalar vs the oracle GEMV", m.name);
        let mut got = vec![vec![0f32; n]; 6];
        let ar: Vec<&Act> = acts.iter().collect();
        let mut or: Vec<&mut [f32]> = got.iter_mut().map(|v| &mut v[..]).collect();
        m1k::gemv_multi(&m.bytes, k2, k, n, &ar, 0, n / 16, &mut or);
        for t in 0..6 {
            assert!(same(&got[t], &want[t]), "{}: m1k::gemv_multi token {t} vs the oracle GEMV", m.name);
        }
        println!("{}: K {}: decode_inner == exllamav3 ({} weights); m1k gemv / multi (6 tokens) / scalar == oracle GEMV", m.name, k2 as f32 / 2.0, k * n);
    }
    println!("{} real matrices checked", mats.len());
}
