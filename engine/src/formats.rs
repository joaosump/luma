//! Block layouts of the GSQ export and their reference (scalar, float) decoders.
//! Bit-for-bit the decoders of xolotl tools/v41/v41_formats.py and ggml's dequantize_row_*.

use crate::gguf::GType;
use crate::iq_tables::{IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3XXS_GRID};
use half::{bf16, f16};

#[inline]
pub fn f16_at(b: &[u8], i: usize) -> f32 {
    f16::from_le_bytes([b[i], b[i + 1]]).to_f32()
}

/// ggml's IQ1_M block scale: the f16 assembled from the top nibbles of its four scale words (bytes 48..56)
pub fn iq1m_d_bits(b: &[u8]) -> u16 {
    let w = |i: usize| u16::from_le_bytes([b[48 + 2 * i], b[49 + 2 * i]]);
    (w(0) >> 12) | ((w(1) >> 8) & 0x00f0) | ((w(2) >> 4) & 0x0f00) | (w(3) & 0xf000)
}

pub fn iq1m_d(b: &[u8]) -> f32 {
    f16::from_bits(iq1m_d_bits(b)).to_f32()
}

/// ggml's ksigns_iq2xs: 7 sign bits plus an 8th that makes the count even
#[inline]
pub fn iq_signs(i: u32) -> u32 {
    (i & 127) | (((i & 127).count_ones() & 1) << 7)
}

/// the 8 weights of a codebook entry (byte j = weight j)
#[inline]
fn grid_byte(g: u64, j: usize) -> u8 {
    (g >> (8 * j)) as u8
}

/// One row of `n` weights in type `t` -> f32.
pub fn dequant_row(t: GType, raw: &[u8], out: &mut [f32]) {
    let n = out.len();
    assert_eq!(raw.len(), t.row_bytes(n), "{t:?} row bytes");
    match t {
        GType::F32 => {
            for (i, o) in out.iter_mut().enumerate() {
                *o = f32::from_le_bytes(raw[4 * i..4 * i + 4].try_into().unwrap());
            }
        }
        GType::F16 => {
            for (i, o) in out.iter_mut().enumerate() {
                *o = f16_at(raw, 2 * i);
            }
        }
        GType::BF16 => {
            for (i, o) in out.iter_mut().enumerate() {
                *o = bf16::from_le_bytes([raw[2 * i], raw[2 * i + 1]]).to_f32();
            }
        }
        GType::Q5_1 => {
            // ggml block_q5_1: d fp16, m fp16, qh u32, qs[16]; low nibbles 0..15, high 16..31
            for (b, blk) in raw.chunks_exact(24).enumerate() {
                let (d, m) = (f16_at(blk, 0), f16_at(blk, 2));
                let qh = u32::from_le_bytes(blk[4..8].try_into().unwrap());
                for j in 0..16 {
                    let xh0 = ((qh >> j) << 4) & 0x10;
                    let xh1 = (qh >> (j + 12)) & 0x10;
                    let x0 = ((blk[8 + j] & 0x0F) as u32) | xh0;
                    let x1 = ((blk[8 + j] >> 4) as u32) | xh1;
                    out[32 * b + j] = x0 as f32 * d + m;
                    out[32 * b + 16 + j] = x1 as f32 * d + m;
                }
            }
        }
        GType::Q8_0 => {
            for (b, blk) in raw.chunks_exact(34).enumerate() {
                let d = f16_at(blk, 0);
                for j in 0..32 {
                    out[32 * b + j] = blk[2 + j] as i8 as f32 * d;
                }
            }
        }
        GType::Q2_0 => {
            // fp16 d, then qs[16]: byte m holds weights 4m..4m+3 (2 bits each, code - 1 in -1..2)
            for (b, blk) in raw.chunks_exact(18).enumerate() {
                let d = f16_at(blk, 0);
                for m in 0..16 {
                    let q = blk[2 + m];
                    for k in 0..4 {
                        out[64 * b + 4 * m + k] = (((q >> (2 * k)) & 3) as f32 - 1.0) * d;
                    }
                }
            }
        }
        GType::Ptq1_0 => {
            // qs[0..16]: weights m + 16n (n = 0..4); qs[16..24]: 80 + m + 8n; qh[0..2]: 120 + h + 2n (n = 0..3);
            // a byte is ceil(v * 256 / 243) of the base-3 number v; trit n = ((q * 3^n) & 255) * 3 >> 8
            for (b, blk) in raw.chunks_exact(28).enumerate() {
                let d = f16_at(blk, 26);
                let o = &mut out[128 * b..128 * b + 128];
                let trit = |q: u8, n: u32| -> f32 { (((((q as u32) * 3u32.pow(n)) & 0xFF) * 3) >> 8) as f32 - 1.0 };
                for m in 0..16 {
                    for n in 0..5 {
                        o[m + 16 * n as usize] = trit(blk[m], n) * d;
                    }
                }
                for m in 0..8 {
                    for n in 0..5 {
                        o[80 + m + 8 * n as usize] = trit(blk[16 + m], n) * d;
                    }
                }
                for h in 0..2 {
                    for n in 0..4 {
                        o[120 + h + 2 * n as usize] = trit(blk[24 + h], n) * d;
                    }
                }
            }
        }
        // ggml dequantize_row_q2_K: one scale/min pair per 16 weights.
        GType::Q2K => {
            for (b, blk) in raw.chunks_exact(84).enumerate() {
                let (d, dmin) = (f16_at(blk, 80), f16_at(blk, 82));
                for e in 0..256 {
                    let sc = blk[e / 16];
                    let q = (blk[16 + 32 * (e / 128) + e % 32] >> (2 * ((e / 32) & 3))) & 3;
                    let dl = d * (sc & 15) as f32;
                    let ml = dmin * (sc >> 4) as f32;
                    out[256 * b + e] = dl * q as f32 - ml;
                }
            }
        }
        GType::Q3K => {
            for (b, blk) in raw.chunks_exact(110).enumerate() {
                let (hm, qs, raw12) = (&blk[0..32], &blk[32..96], &blk[96..108]);
                let d = f16_at(blk, 108);
                let mut s = [0i32; 16];
                for i in 0..4 {
                    let (a, c, tmp) = (raw12[i] as i32, raw12[4 + i] as i32, raw12[8 + i] as i32);
                    s[i] = (a & 15) | ((tmp & 3) << 4);
                    s[4 + i] = (c & 15) | (((tmp >> 2) & 3) << 4);
                    s[8 + i] = (a >> 4) | (((tmp >> 4) & 3) << 4);
                    s[12 + i] = (c >> 4) | (((tmp >> 6) & 3) << 4);
                }
                let o = &mut out[256 * b..256 * b + 256];
                for h in 0..2 {
                    for j in 0..4 {
                        for l in 0..32 {
                            let e = 128 * h + 32 * j + l;
                            let low = ((qs[32 * h + l] >> (2 * j)) & 3) as i32;
                            let hb = (hm[l] >> (4 * h + j)) & 1;
                            let q = low - if hb == 1 { 0 } else { 4 };
                            o[e] = q as f32 * d * (s[e / 16] - 32) as f32;
                        }
                    }
                }
            }
        }
        GType::Mxfp4 => {
            for (b, blk) in raw.chunks_exact(17).enumerate() {
                let d = e8m0_half(blk[0]);
                for j in 0..16 {
                    out[32 * b + j] = KV_MXFP4[(blk[1 + j] & 15) as usize] as f32 * d;
                    out[32 * b + 16 + j] = KV_MXFP4[(blk[1 + j] >> 4) as usize] as f32 * d;
                }
            }
        }
        // ggml dequantize_row_iq2_xxs / iq2_xs / iq2_s / iq1_s (same f32 operations, so bit-identical)
        GType::Iq2Xxs => {
            for (b, blk) in raw.chunks_exact(66).enumerate() {
                let d = f16_at(blk, 0);
                for sb in 0..8 {
                    let q = &blk[2 + 8 * sb..10 + 8 * sb];
                    let aux1 = u32::from_le_bytes(q[4..8].try_into().unwrap());
                    let db = d * (0.5 + (aux1 >> 28) as f32) * 0.25;
                    for l in 0..4 {
                        let (g, s) = (IQ2XXS_GRID[q[l] as usize], iq_signs(aux1 >> (7 * l)));
                        for j in 0..8 {
                            let v = db * grid_byte(g, j) as f32;
                            out[256 * b + 32 * sb + 8 * l + j] = if s >> j & 1 == 1 { -v } else { v };
                        }
                    }
                }
            }
        }
        GType::Iq2Xs => {
            for (b, blk) in raw.chunks_exact(74).enumerate() {
                let d = f16_at(blk, 0);
                for sb in 0..8 {
                    let sc = blk[66 + sb];
                    let db = [d * (0.5 + (sc & 15) as f32) * 0.25, d * (0.5 + (sc >> 4) as f32) * 0.25];
                    for l in 0..4 {
                        let qs = u16::from_le_bytes([blk[2 + 2 * (4 * sb + l)], blk[3 + 2 * (4 * sb + l)]]) as u32;
                        let (g, s) = (IQ2XS_GRID[(qs & 511) as usize], iq_signs(qs >> 9));
                        for j in 0..8 {
                            let v = db[l / 2] * grid_byte(g, j) as f32;
                            out[256 * b + 32 * sb + 8 * l + j] = if s >> j & 1 == 1 { -v } else { v };
                        }
                    }
                }
            }
        }
        GType::Iq2S => {
            for (b, blk) in raw.chunks_exact(82).enumerate() {
                let d = f16_at(blk, 0);
                let (qs, signs, qh, sc) = (&blk[2..34], &blk[34..66], &blk[66..74], &blk[74..82]);
                for sb in 0..8 {
                    let db = [d * (0.5 + (sc[sb] & 15) as f32) * 0.25, d * (0.5 + (sc[sb] >> 4) as f32) * 0.25];
                    for l in 0..4 {
                        let g = IQ2S_GRID[qs[4 * sb + l] as usize | (((qh[sb] as usize) << (8 - 2 * l)) & 0x300)];
                        let s = signs[4 * sb + l];
                        for j in 0..8 {
                            let v = db[l / 2] * grid_byte(g, j) as f32;
                            out[256 * b + 32 * sb + 8 * l + j] = if s >> j & 1 == 1 { -v } else { v };
                        }
                    }
                }
            }
        }
        // ggml dequantize_row_iq3_xxs (same operation order as gguf-py).
        GType::Iq3Xxs => {
            for (b, blk) in raw.chunks_exact(98).enumerate() {
                let d = f16_at(blk, 0);
                for sb in 0..8 {
                    let aux = u32::from_le_bytes(blk[66 + 4 * sb..70 + 4 * sb].try_into().unwrap());
                    let db = d * (0.5 + (aux >> 28) as f32) * 0.5;
                    for l in 0..4 {
                        let signs = iq_signs(aux >> (7 * l));
                        for j in 0..8 {
                            let g = IQ3XXS_GRID[blk[2 + 8 * sb + 2 * l + j / 4] as usize];
                            let v = db * ((g >> (8 * (j & 3))) as u8) as f32;
                            out[256 * b + 32 * sb + 8 * l + j] = if signs >> j & 1 != 0 { -v } else { v };
                        }
                    }
                }
            }
        }
        GType::Iq1S => {
            for (b, blk) in raw.chunks_exact(50).enumerate() {
                let d = f16_at(blk, 0);
                for sb in 0..8 {
                    let qh = u16::from_le_bytes([blk[34 + 2 * sb], blk[35 + 2 * sb]]) as usize;
                    let dl = d * (2 * ((qh >> 12) & 7) + 1) as f32;
                    let delta = if qh & 0x8000 != 0 { -0.125f32 } else { 0.125 };
                    for l in 0..4 {
                        let g = IQ1S_GRID[blk[2 + 4 * sb + l] as usize | ((qh >> (3 * l)) & 7) << 8];
                        for j in 0..8 {
                            out[256 * b + 32 * sb + 8 * l + j] = dl * (grid_byte(g, j) as i8 as f32 + delta);
                        }
                    }
                }
            }
        }
        // ggml dequantize_row_iq1_m (GSQ-RCO experts): d f16 from the scales' top nibbles; per 16 weights
        // d (2 s + 1), per 8 weights the qh nibble's 3 index bits and delta sign
        GType::Iq1M => {
            for (b, blk) in raw.chunks_exact(56).enumerate() {
                let d = iq1m_d(blk);
                let (qs, qh, sc) = (&blk[0..32], &blk[32..48], &blk[48..56]);
                for g in 0..32 {
                    let s = u16::from_le_bytes([sc[2 * (g / 8)], sc[2 * (g / 8) + 1]]) as usize;
                    let dl = d * (2 * ((s >> (3 * (g / 2 % 4))) & 7) + 1) as f32;
                    let nib = (qh[g / 2] >> (4 * (g % 2))) as usize & 15;
                    let delta = if nib & 8 != 0 { -0.125f32 } else { 0.125 };
                    let e = IQ1S_GRID[qs[g] as usize | (nib & 7) << 8];
                    for j in 0..8 {
                        out[256 * b + 8 * g + j] = dl * (grid_byte(e, j) as i8 as f32 + delta);
                    }
                }
            }
        }
        GType::Q6K => {
            // ggml block_q6_K: ql[128], qh[64], scales[16] (int8), d fp16
            for (b, blk) in raw.chunks_exact(210).enumerate() {
                let (ql, qh, sc) = (&blk[0..128], &blk[128..192], &blk[192..208]);
                let d = f16_at(blk, 208);
                let o = &mut out[256 * b..256 * b + 256];
                for half in 0..2 {
                    let (ql, qh, sc, o) = (&ql[64 * half..], &qh[32 * half..], &sc[8 * half..], &mut o[128 * half..]);
                    for l in 0..32 {
                        let is = l / 16;
                        let q1 = ((ql[l] & 0xF) | ((qh[l] & 3) << 4)) as i32 - 32;
                        let q2 = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32;
                        let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32 - 32;
                        let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32 - 32;
                        o[l] = d * (sc[is] as i8) as f32 * q1 as f32;
                        o[l + 32] = d * (sc[is + 2] as i8) as f32 * q2 as f32;
                        o[l + 64] = d * (sc[is + 4] as i8) as f32 * q3 as f32;
                        o[l + 96] = d * (sc[is + 6] as i8) as f32 * q4 as f32;
                    }
                }
            }
        }
        // ggml dequantize_row_q4_K: per 32 weights a 6-bit scale and min (get_scale_min_k4), value
        // d * sc * q - dmin * m with q = 4 bits (qs, two sub-blocks per byte)
        GType::Q4K => {
            for (b, blk) in raw.chunks_exact(144).enumerate() {
                let (d, dmin) = (f16_at(blk, 0), f16_at(blk, 2));
                let (sc, qs) = (&blk[4..16], &blk[16..144]);
                for s in 0..8 {
                    let (scale, min) = q5k_scale_min(sc, s);
                    let (dl, ml) = (d * scale as f32, dmin * min as f32);
                    for l in 0..32 {
                        let q = (qs[32 * (s / 2) + l] >> (4 * (s % 2))) & 15;
                        out[256 * b + 32 * s + l] = dl * q as f32 - ml;
                    }
                }
            }
        }
        // ggml dequantize_row_q5_K: per 32 weights a 6-bit scale and min (get_scale_min_k4), value
        // d * sc * q - dmin * m with q = 4 low bits (qs, two sub-blocks per byte) | 1 high bit (qh bit s)
        GType::Q5K => {
            for (b, blk) in raw.chunks_exact(176).enumerate() {
                let (d, dmin) = (f16_at(blk, 0), f16_at(blk, 2));
                let (sc, qh, qs) = (&blk[4..16], &blk[16..48], &blk[48..176]);
                for s in 0..8 {
                    let (scale, min) = q5k_scale_min(sc, s);
                    let (dl, ml) = (d * scale as f32, dmin * min as f32);
                    for l in 0..32 {
                        let q = (qs[32 * (s / 2) + l] >> (4 * (s % 2))) & 15 | ((qh[l] >> s) & 1) << 4;
                        out[256 * b + 32 * s + l] = dl * q as f32 - ml;
                    }
                }
            }
        }
        // ggml dequantize_row_iq4_nl: d * kvalues_iq4nl[code], weights 0..15 the low nibbles, 16..31 the high
        GType::Iq4Nl => {
            for (b, blk) in raw.chunks_exact(18).enumerate() {
                let d = f16_at(blk, 0);
                for j in 0..16 {
                    out[32 * b + j] = d * KV_IQ4NL[(blk[2 + j] & 15) as usize] as f32;
                    out[32 * b + 16 + j] = d * KV_IQ4NL[(blk[2 + j] >> 4) as usize] as f32;
                }
            }
        }
        // [qwen4exp] ggml dequantize_row_iq4_xs: per 32 weights dl = d * (ls - 32), ls = 4 low bits from scales_l, 2 high
        // from scales_h; then IQ4_NL's nibble order
        GType::Iq4Xs => {
            for (b, blk) in raw.chunks_exact(136).enumerate() {
                let d = f16_at(blk, 0);
                let sh = u16::from_le_bytes([blk[2], blk[3]]) as i32;
                for ib in 0..8 {
                    let ls = ((blk[4 + ib / 2] >> (4 * (ib % 2))) & 15) as i32 | ((sh >> (2 * ib)) & 3) << 4;
                    let dl = d * (ls - 32) as f32;
                    let qs = &blk[8 + 16 * ib..24 + 16 * ib];
                    for j in 0..16 {
                        out[256 * b + 32 * ib + j] = dl * KV_IQ4NL[(qs[j] & 15) as usize] as f32;
                        out[256 * b + 32 * ib + 16 + j] = dl * KV_IQ4NL[(qs[j] >> 4) as usize] as f32;
                    }
                }
            }
        }
        GType::I8 | GType::I32 => panic!("{t:?} is not a weight format"),
        GType::Fp8B32 | GType::Fp4 => panic!("{t:?} needs its scales: dequant_row_scaled"),
        GType::T16K15
        | GType::T16K2
        | GType::T16K25
        | GType::Exl3M1K15
        | GType::Exl3M1K2
        | GType::Exl3M1K25
        | GType::Exl3M1K3
        | GType::Exl3M1K4
        | GType::Exl3M1K5
        | GType::Exl3M1K6 => {
            panic!("{t:?} has no rows: crate::t16::dequant_effective")
        }
    }
}

/// ggml kvalues_iq4nl
pub const KV_IQ4NL: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];

/// ggml get_scale_min_k4: Q5_K's (scale, min) of 32-weight sub-block `j` from its 12 scale bytes
#[inline]
pub fn q5k_scale_min(s: &[u8], j: usize) -> (u8, u8) {
    if j < 4 { (s[j] & 63, s[j + 4] & 63) } else { ((s[j + 4] & 15) | ((s[j - 4] >> 6) << 4), (s[j + 4] >> 4) | ((s[j] >> 6) << 4)) }
}

const E2M1_LUT: [f32; 16] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0];

/// ggml MXFP4 codes as int8: twice the E2M1 value
pub const KV_MXFP4: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

/// 2^(e - 128): half the E8M0 scale, the factor for KV_MXFP4 (ggml GGML_E8M0_TO_FP32_HALF)
pub fn e8m0_half(e: u8) -> f32 {
    if e < 2 { f32::from_bits(0x0020_0000 << e) } else { f32::from_bits((e as u32 - 1) << 23) }
}

/// HF checkpoint rows: `scale` = this row's E8M0 bytes, one per 32 columns.
pub fn dequant_row_scaled(t: GType, raw: &[u8], scale: &[u8], out: &mut [f32]) {
    let e8m0 = |b: u8| f32::from_bits((b as u32) << 23);
    match t {
        GType::Fp8B32 => {
            for (i, o) in out.iter_mut().enumerate() {
                *o = crate::model::fp8_e4m3_to_f32(raw[i]) * e8m0(scale[i / 32]);
            }
        }
        GType::Fp4 => {
            for (i, o) in out.iter_mut().enumerate() {
                let b = raw[i / 2];
                let code = if i % 2 == 0 { b & 15 } else { b >> 4 };
                *o = E2M1_LUT[code as usize] * e8m0(scale[i / 32]);
            }
        }
        _ => dequant_row(t, raw, out),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn h(x: f32) -> [u8; 2] {
        f16::from_f32(x).to_le_bytes()
    }

    #[test]
    fn q2_0_layout() {
        // codes 0..3 -> -1..2, weight 4m+k in byte m bits 2k
        let mut blk = vec![0u8; 18];
        blk[..2].copy_from_slice(&h(0.5));
        blk[2] = 0b11_10_01_00; // weights 0..3 = -1, 0, 1, 2
        let mut out = vec![0f32; 64];
        dequant_row(GType::Q2_0, &blk, &mut out);
        assert_eq!(&out[..4], &[-0.5, 0.0, 0.5, 1.0]);
        assert_eq!(out[4], -0.5);
    }

    #[test]
    fn ptq1_0_roundtrip() {
        // pack like v41_formats.pack_ptq1_0 and decode back
        let codes: Vec<i32> = (0..128).map(|i| ((i * 7 + 3) % 3) as i32 - 1).collect();
        let byte = |digits: &[u32]| -> u8 {
            let mut v = 0u32;
            for &d in digits {
                v = v * 3 + d;
            }
            if digits.len() == 4 {
                v *= 3;
            }
            ((v * 256 + 242) / 243) as u8
        };
        let g: Vec<u32> = codes.iter().map(|&c| (c + 1) as u32).collect();
        let mut blk = vec![0u8; 28];
        for m in 0..16 {
            blk[m] = byte(&(0..5).map(|n| g[m + 16 * n]).collect::<Vec<_>>());
        }
        for m in 0..8 {
            blk[16 + m] = byte(&(0..5).map(|n| g[80 + m + 8 * n]).collect::<Vec<_>>());
        }
        for hh in 0..2 {
            blk[24 + hh] = byte(&(0..4).map(|n| g[120 + hh + 2 * n]).collect::<Vec<_>>());
        }
        blk[26..28].copy_from_slice(&h(2.0));
        let mut out = vec![0f32; 128];
        dequant_row(GType::Ptq1_0, &blk, &mut out);
        for i in 0..128 {
            assert_eq!(out[i], codes[i] as f32 * 2.0, "weight {i}");
        }
    }

    // real UD-IQ2_XXS blocks, expected bytes from gguf-py's dequantize.
    #[test]
    fn unsloth_iq3_q2_reference_bit_exact() {
        for (ty, raw, expected) in [
            (GType::Q2K, include_bytes!("../tests/data/ud-iq2xxs-q2k.blocks").as_slice(),
             include_bytes!("../tests/data/ud-iq2xxs-q2k.f32").as_slice()),
            (GType::Iq3Xxs, include_bytes!("../tests/data/ud-iq2xxs-iq3xxs.blocks").as_slice(),
             include_bytes!("../tests/data/ud-iq2xxs-iq3xxs.f32").as_slice()),
        ] {
            let mut out = vec![0f32; expected.len() / 4];
            dequant_row(ty, raw, &mut out);
            for (i, (&got, want)) in out.iter().zip(expected.chunks_exact(4)).enumerate() {
                assert_eq!(got.to_bits(), u32::from_le_bytes(want.try_into().unwrap()), "{ty:?} weight {i}");
            }
        }
    }

    // real blocks of Unsloth's UD-IQ1_M dense half (Q6_K attn_q_b, Q5_K ffn_gate_shexp) and Engram table
    // (IQ4_NL), expected values from gguf-py's dequantize.
    #[test]
    fn unsloth_q6k_q5k_iq4nl_reference_bit_exact() {
        for (ty, raw, expected) in [
            (GType::Q6K, include_bytes!("../tests/data/ud-q6k.blocks").as_slice(), include_bytes!("../tests/data/ud-q6k.f32").as_slice()),
            (GType::Q5K, include_bytes!("../tests/data/ud-q5k.blocks").as_slice(), include_bytes!("../tests/data/ud-q5k.f32").as_slice()),
            (GType::Iq4Nl, include_bytes!("../tests/data/ud-iq4nl.blocks").as_slice(), include_bytes!("../tests/data/ud-iq4nl.f32").as_slice()),
            // GSQ-RCO IQ2_XXS's IQ1_M experts (blk.0.ffn_gate_exps, expert 0's first 64 blocks)
            (GType::Iq1M, include_bytes!("../tests/data/gsq-iq1m.blocks").as_slice(), include_bytes!("../tests/data/gsq-iq1m.f32").as_slice()),
            // [qwen4exp] Qwen3.8-Flash-Next UD-IQ3_XXS experts: blk.47.ffn_gate_exps (IQ4_XS) and blk.0.ffn_down_exps
            // (IQ4_NL), 32 / 64 blocks from the tensor's start and middle each
            (GType::Iq4Xs, include_bytes!("../tests/data/ud-iq4xs.blocks").as_slice(), include_bytes!("../tests/data/ud-iq4xs.f32").as_slice()),
            (GType::Iq4Nl, include_bytes!("../tests/data/ud-iq4nl-down.blocks").as_slice(), include_bytes!("../tests/data/ud-iq4nl-down.f32").as_slice()),
        ] {
            let mut out = vec![0f32; expected.len() / 4];
            dequant_row(ty, raw, &mut out);
            for (i, (&got, want)) in out.iter().zip(expected.chunks_exact(4)).enumerate() {
                assert_eq!(got.to_bits(), u32::from_le_bytes(want.try_into().unwrap()), "{ty:?} weight {i}");
            }
        }
    }

    #[test]
    fn q2k_scale_min_layout() {
        let mut blk = [0u8; 84];
        blk[80..82].copy_from_slice(&h(0.5));
        blk[82..84].copy_from_slice(&h(0.25));
        for s in 0..16 {
            blk[s] = ((15 - s) << 4 | s) as u8;
        }
        for (i, q) in blk[16..80].iter_mut().enumerate() {
            *q = (i * 37) as u8;
        }
        let mut out = [0f32; 256];
        dequant_row(GType::Q2K, &blk, &mut out);
        for i in 0..256 {
            let sc = i / 16;
            let q = (blk[16 + i / 128 * 32 + i % 32] >> (2 * (i / 32 % 4))) & 3;
            assert_eq!(out[i], 0.5 * sc as f32 * q as f32 - 0.25 * (15 - sc) as f32);
        }
    }

    #[test]
    fn q4k_and_q5_1_layout() {
        // Q4_K: 256 weights in 144 bytes: d(2), dmin(2), scales(12), qs(128).
        let mut blk = [0u8; 144];
        blk[0..2].copy_from_slice(&h(0.5));
        blk[2..4].copy_from_slice(&h(0.25));
        let sc = [1u8, 17, 33, 63, 2, 18, 34, 62];
        let mn = [3u8, 19, 35, 61, 4, 20, 36, 60];
        for j in 0..4 {
            blk[4 + j] = (sc[j] & 63) | ((sc[j + 4] >> 4) << 6);
            blk[4 + 4 + j] = (mn[j] & 63) | ((mn[j + 4] >> 4) << 6);
            blk[4 + 8 + j] = (sc[j + 4] & 15) | ((mn[j + 4] & 15) << 4);
        }
        for (i, q) in blk[16..144].iter_mut().enumerate() {
            *q = ((i * 29 + 7) & 0xff) as u8;
        }
        let mut out = [0f32; 256];
        dequant_row(GType::Q4K, &blk, &mut out);
        for i in 0..256 {
            let sb = i / 32;
            let qbyte = blk[16 + (i / 64) * 32 + (i % 32)];
            let q = if (i / 32) & 1 == 0 { qbyte & 0xf } else { qbyte >> 4 };
            let want = 0.5 * sc[sb] as f32 * q as f32 - 0.25 * mn[sb] as f32;
            assert_eq!(out[i], want, "q4k weight {i}");
        }

        // Q5_1: 32 weights in 24 bytes: d(2), m(2), qh(4), qs(16).
        let mut b51 = [0u8; 24];
        b51[0..2].copy_from_slice(&h(0.5));
        b51[2..4].copy_from_slice(&h(-1.25));
        let qh: u32 = 0xA5C3_3C5A;
        b51[4..8].copy_from_slice(&qh.to_le_bytes());
        for i in 0..16 {
            b51[8 + i] = ((i as u8) << 4) | (15 - i as u8);
        }
        let mut out51 = [0f32; 32];
        dequant_row(GType::Q5_1, &b51, &mut out51);
        for j in 0..16 {
            let b = b51[8 + j];
            let lo = (b & 0xf) | (((qh >> j) & 1) as u8) << 4;
            let hi = (b >> 4) | (((qh >> (j + 16)) & 1) as u8) << 4;
            assert_eq!(out51[j], lo as f32 * 0.5 - 1.25, "q5_1 lo {j}");
            assert_eq!(out51[j + 16], hi as f32 * 0.5 - 1.25, "q5_1 hi {j}");
        }
    }

    #[test]
    fn iq3xxs_all_grids_scales_signs() {
        let mut raw = Vec::new();
        for idx in 0..256usize {
            let mut blk = [0u8; 98];
            blk[..2].copy_from_slice(&h(0.5));
            blk[2..66].fill(idx as u8);
            for sb in 0..8 {
                let aux = ((idx % 16) as u32) << 28
                    | ((idx & 127) as u32) * (1 | 1 << 7 | 1 << 14 | 1 << 21);
                blk[66 + 4 * sb..70 + 4 * sb].copy_from_slice(&aux.to_le_bytes());
            }
            raw.extend_from_slice(&blk);
        }
        let mut out = vec![0f32; 256 * 256];
        dequant_row(GType::Iq3Xxs, &raw, &mut out);
        for idx in 0..256usize {
            let g = IQ3XXS_GRID[idx];
            let signs = iq_signs((idx & 127) as u32);
            let db = 0.5 * (0.5 + (idx % 16) as f32) * 0.5;
            for e in 0..256 {
                let v = db * ((g >> (8 * (e & 3))) as u8) as f32;
                let want = if signs >> (e & 7) & 1 != 0 { -v } else { v };
                assert_eq!(out[256 * idx + e].to_bits(), want.to_bits());
            }
        }
    }
}
