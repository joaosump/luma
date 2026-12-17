//! T16 routed experts (lxe/dsx core/src/t16.rs, docs/t16-format.md): exllamav3's bitshift trellis with
//! the T16 codebook (dsx-t16 GGUFs, types 1010-1012). The gate / up output gains are baked into svh by the converter.
//!
//! One expert matrix W (inputs `k`, outputs `n`) is stored as one byte slice, `trellis | suh | svh`:
//! - trellis: one circular bit stream of 256 K bits (32 K bytes) per 16 x 16 tile, each tile's bytes in stream order
//!   (byte 0 holds bits 0-7, MSB first), tiles ordered by tile column: tile (kb, nb) (16 inputs kb, 16 outputs nb) at
//!   index nb * k/16 + kb. Position `t` of a tile holds input `t % 16` and output `t / 16` of that tile (column-major
//!   positions), and its 16-bit state is the window of the stream ending after its own bits. This is the layout the
//!   CPU kernel walks; the GPU store repacks to exllamav3's own order (`from_exl3` is the conversion from it).
//! - suh: f16 `[k]`, svh: f16 `[n]`.
//!
//! The expert computes `y = had128(had128(x * suh) @ W_inner) * svh`, with orthonormal 128-wide Walsh-Hadamard blocks.
//! A weight's value is `fp16(fma(fp16(1024 + b), fp16 0x20e6, fp16 0xca1e))`, where `b` is the byte sum of
//! `low16(state * 0x3A2F)`: 0.009567260742 b - 2.4375, rounded to fp16.
//!
//! EXL3 mul1 types (1020-1023, turboderp's exllamav3 quants; K 3 = 1023 has no T16 twin): the same blob,
//! stream and state chain, with exllamav3's own tile order and codebook. Position p of a tile holds input r, output c
//! with `p = m1_pos(r, c)` (exllamav3's `tensor_core_perm`), and a weight's value is
//! `fp16(fma(fp16(1024 + B), fp16 0x1eee, fp16 0xc931))`, B the sum of the four bytes of `state * 0x83DCD12D`:
//! (887 B - 452608) / 2^17, rounded to fp16. The converter (quant/splice_exl3m1.py) is `from_exl3` per matrix, every
//! bit of the EXL3 trellis kept.

use crate::gguf::GType;
use half::f16;

pub const MUL: u32 = 0x3A2F;
/// exllamav3's mul1 codebook multiplier
pub const MUL1: u32 = 0x83DC_D12D;
const K_INV: u16 = 0x20e6;
const K_BIAS: u16 = 0xca1e;

/// twice the bits per weight (3, 4, 5; 6, 8, 10, 12 for EXL3 mul1) of a T16 or EXL3 mul1 type (the same layout), or None
pub fn k2(ty: GType) -> Option<usize> {
    match ty {
        GType::T16K15 | GType::Exl3M1K15 => Some(3),
        GType::T16K2 | GType::Exl3M1K2 => Some(4),
        GType::T16K25 | GType::Exl3M1K25 => Some(5),
        GType::Exl3M1K3 => Some(6),
        GType::Exl3M1K4 => Some(8),
        GType::Exl3M1K5 => Some(10),
        GType::Exl3M1K6 => Some(12),
        _ => None,
    }
}

/// an EXL3 mul1 type (tensor-core tile order, mul1 codebook), not T16
pub fn mul1(ty: GType) -> bool {
    matches!(ty, GType::Exl3M1K15 | GType::Exl3M1K2 | GType::Exl3M1K25 | GType::Exl3M1K3 | GType::Exl3M1K4 | GType::Exl3M1K5 | GType::Exl3M1K6)
}

/// whether the CPU expert kernels decode the type: every non-T16 type, T16 and EXL3 mul1 of at most 3 bits a weight
/// (k2 3..=6: cpu/t16k.rs, cpu/m1k.rs). Wider EXL3 (Exl3M1K4..K6) runs on the GPU only.
pub fn cpu_decodes(ty: GType) -> bool {
    k2(ty).is_none_or(|k2| k2 <= 6 || (mul1(ty) && k2 == 8))
}

pub fn ty_for_k2(k2: usize) -> Option<GType> {
    match k2 {
        3 => Some(GType::T16K15),
        4 => Some(GType::T16K2),
        5 => Some(GType::T16K25),
        _ => None,
    }
}

/// the EXL3 mul1 type of k2
pub fn m1_ty_for_k2(k2: usize) -> Option<GType> {
    match k2 {
        3 => Some(GType::Exl3M1K15),
        4 => Some(GType::Exl3M1K2),
        5 => Some(GType::Exl3M1K25),
        6 => Some(GType::Exl3M1K3),
        8 => Some(GType::Exl3M1K4),
        10 => Some(GType::Exl3M1K5),
        12 => Some(GType::Exl3M1K6),
        _ => None,
    }
}

/// stream position of tile input r, output c in exllamav3's tensor-core order: `p = 8 L + j`,
/// `L = 4 (c & 7) + (r & 7) / 2`, `j = (r & 1) + 2 (r >> 3) + 4 (c >> 3)` (the inverse of `tensor_core_perm`)
pub const fn m1_pos(r: usize, c: usize) -> usize {
    8 * (4 * (c & 7) + ((r & 7) >> 1)) + (r & 1) + 2 * (r >> 3) + 4 * (c >> 3)
}

/// B of a 16-bit state: the byte sum of `state * 0x83DCD12D` (0..=1020)
pub fn m1_bsum(state: u32) -> u32 {
    state.wrapping_mul(MUL1).to_le_bytes().iter().map(|&b| b as u32).sum()
}

/// the value of a 16-bit state exactly as exllamav3's mul1 decode computes it:
/// fp16(fma(fp16(1024 + B), 0x1eee, 0xc931)), one rounding of (887 B - 452608) / 2^17
pub fn m1_value(state: u32) -> f32 {
    let a = 1024.0 + m1_bsum(state) as f64; // exact in fp16 (B <= 1020)
    f16::from_f64(a * f16::from_bits(0x1eee).to_f64() + f16::from_bits(0xc931).to_f64()).to_f32()
}

/// bytes of the trellis of a k x n matrix
pub fn trellis_bytes(k2: usize, k: usize, n: usize) -> usize {
    assert!(k % 16 == 0 && n % 16 == 0, "T16: {k} x {n} is not a whole number of 16 x 16 tiles");
    (k / 16) * (n / 16) * 16 * k2 // 8 k2 u16 per tile
}

/// bytes of one stored matrix: trellis, then suh (f16 per input), then svh (f16 per output)
pub fn matrix_bytes(ty: GType, k: usize, n: usize) -> usize {
    let k2 = k2(ty).expect("not a T16 type");
    trellis_bytes(k2, k, n) + 2 * k + 2 * n
}

/// bytes per tile
pub fn tile_bytes(k2: usize) -> usize {
    16 * k2
}

/// exllamav3's trellis (u16 `[k/16][n/16][8 k2]` as little-endian bytes: each tile is u32 words read MSB first) to
/// dsx's stored layout (tiles by column, each tile's bytes in stream order)
pub fn from_exl3(exl3: &[u8], k2: usize, k: usize, n: usize) -> Vec<u8> {
    assert_eq!(exl3.len(), trellis_bytes(k2, k, n));
    let (kt, nt, tb) = (k / 16, n / 16, tile_bytes(k2));
    let mut out = vec![0u8; exl3.len()];
    for kb in 0..kt {
        for nb in 0..nt {
            let src = &exl3[(kb * nt + nb) * tb..][..tb];
            let dst = &mut out[(nb * kt + kb) * tb..][..tb];
            for (d, s) in dst.chunks_exact_mut(4).zip(src.chunks_exact(4)) {
                d.copy_from_slice(&[s[3], s[2], s[1], s[0]]);
            }
        }
    }
    out
}

/// the value of a 16-bit state, exactly as exllamav3's T16 decode computes it
pub fn value(state: u32) -> f32 {
    let p = (state.wrapping_mul(MUL)) & 0xFFFF;
    let b = (p & 0xFF) + (p >> 8);
    let a = 1024.0 + b as f64; // exact in fp16 (b <= 510)
    let r = a * f16::from_bits(K_INV).to_f64() + f16::from_bits(K_BIAS).to_f64(); // the fma's exact product and sum
    f16::from_f64(r).to_f32()
}

/// the 511 values a weight can take, by byte sum b
pub fn value_of_bytesum(b: u32) -> f32 {
    let a = 1024.0 + b as f64;
    f16::from_f64(a * f16::from_bits(K_INV).to_f64() + f16::from_bits(K_BIAS).to_f64()).to_f32()
}

/// end bit (exclusive) of position t's bits in a tile of k2/2 bits per weight; half-integer K gives even positions
/// k2/2 rounded down and odd positions one more
fn bit_end(k2: usize, t: usize) -> usize {
    if k2 % 2 == 1 { (t + 1) * (k2 / 2) + (t + 1) / 2 } else { (t + 1) * (k2 / 2) }
}

/// the 16-bit state of position t of one tile (`tile`: its 16 k2 bytes, stream order)
pub fn state(tile: &[u8], k2: usize, t: usize) -> u32 {
    let nb = 128 * k2;
    let b0 = (bit_end(k2, t) + nb - 16) % nb;
    let mut st = 0u32;
    for i in 0..16 {
        let b = (b0 + i) % nb;
        st = (st << 1) | ((tile[b >> 3] as u32 >> (7 - (b & 7))) & 1);
    }
    st
}

fn u16s(b: &[u8]) -> impl Iterator<Item = u16> + '_ {
    b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]]))
}

/// the inner trellis matrix as f32 `[k][n]` (row = input), each weight the fp16 value its decoder computes (T16's or,
/// for the EXL3 mul1 types, exllamav3's)
pub fn decode_inner(trellis: &[u8], ty: GType, k: usize, n: usize) -> Vec<f32> {
    let k2 = k2(ty).expect("not a T16 / EXL3 mul1 type");
    assert_eq!(trellis.len(), trellis_bytes(k2, k, n));
    let tb = tile_bytes(k2);
    let (kt, nt) = (k / 16, n / 16);
    let m1 = mul1(ty);
    let mut w = vec![0f32; k * n];
    for ti in 0..kt {
        for tj in 0..nt {
            let tile = &trellis[(tj * kt + ti) * tb..][..tb];
            for r in 0..16 {
                for c in 0..16 {
                    let v = if m1 { m1_value(state(tile, k2, m1_pos(r, c))) } else { value(state(tile, k2, 16 * c + r)) };
                    w[(16 * ti + r) * n + 16 * tj + c] = v;
                }
            }
        }
    }
    w
}

/// split one stored matrix into (trellis, suh, svh)
pub fn parts(bytes: &[u8], ty: GType, k: usize, n: usize) -> (&[u8], Vec<f32>, Vec<f32>) {
    let k2 = k2(ty).expect("not a T16 type");
    assert_eq!(bytes.len(), matrix_bytes(ty, k, n), "T16 {k} x {n}: stored bytes");
    let tb = trellis_bytes(k2, k, n);
    let f = |b: &[u8]| u16s(b).map(|h| f16::from_bits(h).to_f32()).collect::<Vec<f32>>();
    (&bytes[..tb], f(&bytes[tb..tb + 2 * k]), f(&bytes[tb + 2 * k..]))
}

/// the effective matrix `diag(svh) H W_inner^T H diag(suh)` as f32 `[n][k]` (row = output), so `y = W_eff x`
pub fn dequant_effective(bytes: &[u8], ty: GType, k: usize, n: usize) -> Vec<f32> {
    use crate::numerics::fwht_blocks;
    let (tr, suh, svh) = parts(bytes, ty, k, n);
    let inner = decode_inner(tr, ty, k, n); // [k][n]
    // M = H_k W_inner H_n as a k x n matrix: rows (inputs) then columns (outputs)
    let mut m = inner;
    // H on the output side: each row of [k][n] holds n outputs
    for row in m.chunks_exact_mut(n) {
        fwht_blocks(row);
    }
    // H on the input side: transpose, transform, keep [n][k]
    let mut e = vec![0f32; n * k];
    for i in 0..k {
        for j in 0..n {
            e[j * k + i] = m[i * n + j];
        }
    }
    for (j, row) in e.chunks_exact_mut(k).enumerate() {
        fwht_blocks(row);
        for (i, v) in row.iter_mut().enumerate() {
            *v *= suh[i] * svh[j];
        }
    }
    e
}

/// y = had128(had128(x * suh) @ W_inner) * svh, the way the expert is defined (reference, slow)
pub fn forward(bytes: &[u8], ty: GType, k: usize, n: usize, x: &[f32]) -> Vec<f32> {
    use crate::numerics::fwht_blocks;
    let (tr, suh, svh) = parts(bytes, ty, k, n);
    let inner = decode_inner(tr, ty, k, n);
    let mut xs: Vec<f32> = x.iter().zip(&suh).map(|(a, s)| a * s).collect();
    fwht_blocks(&mut xs);
    let mut y = vec![0f32; n];
    for i in 0..k {
        let xi = xs[i];
        for (j, yj) in y.iter_mut().enumerate() {
            *yj += xi * inner[i * n + j];
        }
    }
    fwht_blocks(&mut y);
    y.iter_mut().zip(&svh).for_each(|(v, s)| *v *= s);
    y
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn values_match_the_affine_form() {
        // 0.009567260742 b - 2.4375, within half an fp16 ulp
        for b in 0..=510u32 {
            let v = value_of_bytesum(b);
            let lin = 0.009567260742f64 * b as f64 - 2.4375;
            let ulp = (f16::from_f32(v).to_f32() - f16::from_bits(f16::from_f32(v).to_bits() + 1).to_f32()).abs();
            assert!((v as f64 - lin).abs() <= ulp as f64, "b {b}: {v} vs {lin}");
        }
    }

    #[test]
    fn integer_k_positions_are_k_bits_apart() {
        // with every bit of the stream set, any window is all ones; with a single set bit at position j, exactly the
        // windows covering it see it
        let k2 = 4;
        let mut w = vec![0u8; tile_bytes(k2)];
        w[0] = 0x80; // the MSB of byte 0 is bit 0 of the stream
        let hits: Vec<usize> = (0..256).filter(|&t| state(&w, k2, t) != 0).collect();
        // bit 0 is covered by windows ending at bits 1..=16, i.e. positions whose end bit (t+1)*2 is in 1..=16
        assert_eq!(hits, (0..8).collect::<Vec<_>>());
        assert_eq!(state(&w, k2, 7), 0x8000); // the window of bits 0..16: bit 0 is its MSB
    }

    #[test]
    fn effective_matches_forward() {
        let (k, n) = (256, 128);
        for (k2, ty) in (3..=5).flat_map(|k2| [(k2, ty_for_k2(k2).unwrap()), (k2, m1_ty_for_k2(k2).unwrap())]) {
            let mut bytes = vec![0u8; matrix_bytes(ty, k, n)];
            let mut s = 0x9e3779b9u32;
            let tb = trellis_bytes(k2, k, n);
            for b in bytes[..tb].iter_mut() {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                *b = s as u8;
            }
            for (i, c) in bytes[tb..].chunks_exact_mut(2).enumerate() {
                let v = f16::from_f32(0.5 + (i % 7) as f32 * 0.1);
                c.copy_from_slice(&v.to_bits().to_le_bytes());
            }
            let x: Vec<f32> = (0..k).map(|i| ((i * 37 % 19) as f32 - 9.0) / 9.0).collect();
            let y = forward(&bytes, ty, k, n, &x);
            let e = dequant_effective(&bytes, ty, k, n);
            for j in 0..n {
                let ye: f32 = (0..k).map(|i| e[j * k + i] * x[i]).sum();
                assert!((ye - y[j]).abs() < 1e-3 * (1.0 + y[j].abs()), "k2 {k2} out {j}: {ye} vs {}", y[j]);
            }
        }
    }

    /// m1_pos inverts exllamav3's tensor_core_perm (exl3_lib/quantize.py, ported literally): perm_a[p] is
    /// the row-major tile element (row = input) of stream position p
    #[test]
    fn m1_pos_inverts_tensor_core_perm() {
        let mut perm_a = [0usize; 256];
        for t in 0..32 {
            let (r0, c0) = ((t % 4) * 2, t / 4);
            let (r1, r2, r3, c1) = (r0 + 1, r0 + 8, r0 + 9, c0 + 8);
            perm_a[t * 8..t * 8 + 8].copy_from_slice(&[r0 * 16 + c0, r1 * 16 + c0, r2 * 16 + c0, r3 * 16 + c0, r0 * 16 + c1, r1 * 16 + c1, r2 * 16 + c1, r3 * 16 + c1]);
        }
        for (p, &e) in perm_a.iter().enumerate() {
            assert_eq!(m1_pos(e / 16, e % 16), p);
        }
    }

    /// exllamav3's fp16 mul1 value is (887 B - 452608) / 2^17 rounded once (for every state), and within
    /// 2^-10 of the exact affine value (887 (B - 510) - 238) / 2^17 the decode kernels use
    #[test]
    fn m1_values_match_the_affine_form() {
        for st in 0..65536u32 {
            let b = m1_bsum(st);
            let exact = (887.0 * b as f64 - 452608.0) / 131072.0;
            assert_eq!(exact, (887.0 * (b as f64 - 510.0) - 238.0) / 131072.0);
            let v = m1_value(st);
            assert_eq!(v, f16::from_f64(exact).to_f32(), "state {st:#x}");
            assert!((v as f64 - exact).abs() <= 1.0 / 1024.0, "state {st:#x}: {v} vs {exact}");
        }
    }

    /// `from_exl3` + `state` read the windows exllamav3's unpack_trellis_frac reads from the native tile
    /// (quant/frac.cu ported literally: little-endian u32 words of the int16 array, MSB first, frac_s / frac_window,
    /// KA = k2 / 2, MASK 0xAAAA for odd k2 and 0 for integer K, the pack_trellis convention)
    #[test]
    fn from_exl3_states_match_exllamav3_unpack() {
        let (k, n) = (64, 48);
        let mut s = 0x1234_5678u32;
        for k2 in [3, 4, 5, 6, 8, 10, 12] {
            let (ka, mask) = (k2 / 2, if k2 % 2 == 1 { 0xAAAAu32 } else { 0 });
            let bpb = 16 * ka + mask.count_ones() as usize;
            let nat: Vec<u8> = (0..trellis_bytes(k2, k, n))
                .map(|_| {
                    s ^= s << 13;
                    s ^= s >> 17;
                    s ^= s << 5;
                    s as u8
                })
                .collect();
            let ours = from_exl3(&nat, k2, k, n);
            let (kt, nt, nw) = (k / 16, n / 16, bpb / 2);
            for kb in 0..kt {
                for nb in 0..nt {
                    let words: Vec<u32> = nat[(kb * nt + nb) * 4 * nw..][..4 * nw].chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
                    let tile = &ours[(nb * kt + kb) * tile_bytes(k2)..][..tile_bytes(k2)];
                    for i in 0..256usize {
                        let fs = (i >> 4) * bpb + (0..=(i & 15)).map(|j| ka + ((mask >> j) & 1) as usize).sum::<usize>();
                        let start = (fs + 32 * nw - 16) % (32 * nw);
                        let (wi, o) = (start >> 5, start & 31);
                        let v = ((words[wi] as u64) << 32) | words[(wi + 1) % nw] as u64;
                        assert_eq!(state(tile, k2, i), ((v >> (48 - o)) & 0xFFFF) as u32, "k2 {k2} tile ({kb}, {nb}) position {i}");
                    }
                }
            }
        }
    }
}
