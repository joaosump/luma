//! shared by tests/exl3_real.rs and tests/gpu_exl3.rs: the LUMA_EXL3_DATA matrices (quant/exl3_oracle.py)
//! and the GEMV built from exllamav3's decode alone
#![allow(dead_code)]
use luma::cpu::m1k::{C_1, C_B};
use luma::cpu::t16k::Act;
use luma::gguf::GType;
use luma::t16;
use half::f16;

pub struct Mat {
    pub name: String,
    pub ty: GType,
    pub k: usize,
    pub n: usize,
    pub bytes: Vec<u8>,
    pub oracle: Vec<u16>,
}

pub fn load(dir: &str) -> Vec<Mat> {
    let mut v: Vec<Mat> = std::fs::read_dir(dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .map(|e| e.file_name().into_string().unwrap())
        .filter(|n| n.ends_with(".bin"))
        .map(|name| {
            let stem = name.trim_end_matches(".bin");
            let f: Vec<&str> = stem.split('.').collect();
            let ty = GType::from_id(f[3][1..].parse().unwrap()).unwrap();
            let (k, n): (usize, usize) = (f[4][1..].parse().unwrap(), f[5][1..].parse().unwrap());
            let bytes = std::fs::read(format!("{dir}/{name}")).unwrap();
            assert!(t16::mul1(ty) && bytes.len() == t16::matrix_bytes(ty, k, n), "{name}");
            let o = std::fs::read(format!("{dir}/{stem}.oracle")).unwrap();
            assert_eq!(o.len(), 2 * k * n, "{stem}.oracle");
            let oracle = o.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
            Mat { name: stem.to_string(), ty, k, n, bytes, oracle }
        })
        .collect();
    v.sort_by(|a, b| a.name.cmp(&b.name));
    v
}

/// deterministic activations
pub fn xvec(k: usize, seed: u64) -> Vec<f32> {
    let mut s = 0x9e37_79b9_7f4a_7c15u64 ^ seed;
    (0..k)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 33) % 2001) as f32 / 1000.0 - 1.0
        })
        .collect()
}

/// B of every weight [k][n] from the oracle's fp16 values, checked to round back to them
pub fn oracle_b(m: &Mat) -> Vec<i32> {
    m.oracle
        .iter()
        .map(|&h| {
            let w = f16::from_bits(h).to_f64();
            let b = ((w + 3.453125) * 131072.0 / 887.0).round();
            assert!((0.0..=1020.0).contains(&b) && f16::from_f64((887.0 * b - 452608.0) / 131072.0).to_bits() == h, "{h:#06x} is not a mul1 value");
            b as i32
        })
        .collect()
}

/// raw outputs (before the output Hadamard) of the oracle GEMV over the input groups g0..g1, from 0
pub fn oracle_gemv(m: &Mat, b: &[i32], a: &Act, g0: usize, g1: usize) -> Vec<f32> {
    (0..m.n)
        .map(|j| {
            let mut f = 0f32;
            for gr in g0..g1 {
                let mut iw = 0i32;
                for i in 256 * gr..256 * gr + 256 {
                    let q = (a.x4[i / 2] >> (16 * (i % 2))) as i8 as i32;
                    iw += q * (b[i * m.n + j] - 510);
                }
                let s = a.s[gr];
                f = a.d[gr].mul_add(C_B.mul_add(iw as f32, -(C_1 * s as f32)), f);
            }
            f
        })
        .collect()
}
