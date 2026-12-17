//! Dense weights in 6-bit planes the GPU reads with aligned vector loads: per row, low nibbles [k/2], high 2-bit codes
//! [k/4], int8 sub-scales per 16 [k/16], fp16 super-scale per 256 [k/256]. 6.56 bits/weight, like Q6_K. Filled by
//! requantizing Q8_0 at load (ggml's Q6_K algorithm) or by regrouping Q6_K blocks as they are (lossless).

fn nearest_int(f: f32) -> i32 {
    f.round_ties_even() as i32
}

/// ggml make_qx_quants(n, nmax, x, L, rmse_type = 1, NULL)
fn make_qx_quants(x: &[f32], nmax: i32, l: &mut [i8]) -> f32 {
    let (mut max, mut amax) = (0f32, 0f32);
    for &v in x {
        if v.abs() > amax {
            amax = v.abs();
            max = v;
        }
    }
    if amax < 1e-15 {
        l.iter_mut().for_each(|q| *q = 0);
        return 0.0;
    }
    let quant = |iscale: f32, l: &mut [i8]| -> (f32, f32) {
        let (mut sumlx, mut suml2) = (0f32, 0f32);
        for (i, &v) in x.iter().enumerate() {
            let q = nearest_int(iscale * v).clamp(-nmax, nmax - 1);
            l[i] = (q + nmax) as i8;
            let w = v * v;
            sumlx += w * v * q as f32;
            suml2 += w * (q * q) as f32;
        }
        (sumlx, suml2)
    };
    let mut iscale = -(nmax as f32) / max;
    let (sumlx, suml2) = quant(iscale, l);
    let mut scale = if suml2 != 0.0 { sumlx / suml2 } else { 0.0 };
    let mut best = scale * sumlx;
    let mut tmp = vec![0i8; x.len()];
    for is in -9..=9 {
        if is == 0 {
            continue;
        }
        iscale = -(nmax as f32 + 0.1 * is as f32) / max;
        let (slx, sl2) = quant(iscale, &mut tmp);
        if sl2 > 0.0 && slx * slx > best * sl2 {
            l.copy_from_slice(&tmp);
            scale = slx / sl2;
            best = scale * slx;
        }
    }
    scale
}

/// One row (k % 256 == 0) -> (lo nibbles, hi 2-bit codes, sub-scales, super-scales f16 bits)
pub fn quantize_row(x: &[f32], lo: &mut [u8], hi: &mut [u8], sc: &mut [i8], d: &mut [u16]) {
    let k = x.len();
    let mut l = [0i8; 256];
    let mut scales = [0f32; 16];
    for b in 0..k / 256 {
        let xb = &x[b * 256..(b + 1) * 256];
        let (mut max_scale, mut max_abs) = (0f32, 0f32);
        for ib in 0..16 {
            let s = make_qx_quants(&xb[16 * ib..16 * ib + 16], 32, &mut l[16 * ib..16 * ib + 16]);
            scales[ib] = s;
            if s.abs() > max_abs {
                max_abs = s.abs();
                max_scale = s;
            }
        }
        let mut codes = [32u8; 256];
        if max_abs < 1e-15 {
            d[b] = 0;
            for ib in 0..16 {
                sc[b * 16 + ib] = 0;
            }
        } else {
            let iscale = -128.0 / max_scale;
            let dh = half::f16::from_f32(1.0 / iscale);
            d[b] = dh.to_bits();
            for ib in 0..16 {
                sc[b * 16 + ib] = nearest_int(iscale * scales[ib]).min(127) as i8;
            }
            for j in 0..16 {
                let dd = dh.to_f32() * sc[b * 16 + j] as f32;
                if dd == 0.0 {
                    continue;
                }
                for ii in 0..16 {
                    let q = nearest_int(xb[16 * j + ii] / dd).clamp(-32, 31);
                    codes[16 * j + ii] = (q + 32) as u8;
                }
            }
        }
        pack_codes(&codes, b, lo, hi);
    }
}

/// block `b`'s 256 codes (0..63) into the lo / hi planes
fn pack_codes(codes: &[u8; 256], b: usize, lo: &mut [u8], hi: &mut [u8]) {
    for i in 0..256 {
        let g = b * 256 + i;
        let c = codes[i];
        if g % 2 == 0 {
            lo[g / 2] = c & 15;
        } else {
            lo[g / 2] |= (c & 15) << 4;
        }
        let sh = 2 * (g % 4);
        if sh == 0 {
            hi[g / 4] = c >> 4;
        } else {
            hi[g / 4] |= (c >> 4) << sh;
        }
    }
}

/// One row of ggml Q6_K blocks (ql[128], qh[64], int8 scales[16], fp16 d; weight = d * scale[e / 16] *
/// (code - 32)) -> the planes: the same codes, sub-scales and super-scales, so `dequant` gives ggml's values.
pub fn from_q6k(raw: &[u8], lo: &mut [u8], hi: &mut [u8], sc: &mut [i8], d: &mut [u16]) {
    let mut codes = [0u8; 256];
    for (b, blk) in raw.chunks_exact(210).enumerate() {
        let (ql, qh) = (&blk[..128], &blk[128..192]);
        for (e, c) in codes.iter_mut().enumerate() {
            // e = 128 h + 32 j + l: ql byte 64 h + 32 (j & 1) + l, nibble j >> 1; qh byte 32 h + l, bits 2 j
            let (h, j, l) = (e / 128, e / 32 % 4, e % 32);
            *c = (ql[64 * h + 32 * (j & 1) + l] >> (4 * (j >> 1))) & 15 | ((qh[32 * h + l] >> (2 * j)) & 3) << 4;
        }
        pack_codes(&codes, b, lo, hi);
        for (s, &v) in sc[16 * b..16 * b + 16].iter_mut().zip(&blk[192..208]) {
            *s = v as i8;
        }
        d[b] = u16::from_le_bytes([blk[208], blk[209]]);
    }
}

/// Decoded weight (reference for tests and the CPU side)
pub fn dequant(lo: &[u8], hi: &[u8], sc: &[i8], d: &[u16], g: usize) -> f32 {
    let c = ((lo[g / 2] >> (4 * (g % 2))) & 15) | (((hi[g / 4] >> (2 * (g % 4))) & 3) << 4);
    half::f16::from_bits(d[g / 256]).to_f32() * sc[g / 16] as f32 * (c as i32 - 32) as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q6_roundtrip_error() {
        let k = 1024;
        let x: Vec<f32> = (0..k).map(|i| ((i * 7919 % 1000) as f32 / 500.0 - 1.0) * if i % 97 == 0 { 8.0 } else { 1.0 }).collect();
        let (mut lo, mut hi, mut sc, mut d) = (vec![0u8; k / 2], vec![0u8; k / 4], vec![0i8; k / 16], vec![0u16; k / 256]);
        quantize_row(&x, &mut lo, &mut hi, &mut sc, &mut d);
        let rms = (x.iter().map(|v| v * v).sum::<f32>() / k as f32).sqrt();
        let err = (0..k).map(|g| (dequant(&lo, &hi, &sc, &d, g) - x[g]).powi(2)).sum::<f32>() / k as f32;
        let rel = err.sqrt() / rms;
        assert!(rel < 0.03, "relative rms error {rel}");
    }

    /// real Q6_K blocks (Unsloth's attn_q_b): the planes decode to gguf-py's dequantize, bit for bit
    #[test]
    fn q6k_planes_bit_exact() {
        let raw = include_bytes!("../tests/data/ud-q6k.blocks").as_slice();
        let want = include_bytes!("../tests/data/ud-q6k.f32").as_slice();
        let k = raw.len() / 210 * 256;
        let (mut lo, mut hi, mut sc, mut d) = (vec![0u8; k / 2], vec![0u8; k / 4], vec![0i8; k / 16], vec![0u16; k / 256]);
        from_q6k(raw, &mut lo, &mut hi, &mut sc, &mut d);
        for (g, w) in want.chunks_exact(4).enumerate() {
            assert_eq!(dequant(&lo, &hi, &sc, &d, g).to_bits(), u32::from_le_bytes(w.try_into().unwrap()), "weight {g}");
        }
    }
}
