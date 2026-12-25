//! EXL3 mul1 routed experts on the CPU (turboderp's exllamav3 quants, GGUF types 1020-1023; crate::t16
//! for the format). A matrix is T16's `trellis | suh | svh` (tiles by column, each tile's bytes in stream order); a tile
//! position holds input r, output c at `t16::m1_pos(r, c)` (exllamav3's tensor-core order) and its weight is the
//! exact affine value of B = byte sum of `state * 0x83DCD12D`: (887 (B - 510) - 238) / 2^17 (exllamav3 rounds it to
//! fp16: |difference| <= 2^-10).
//!
//! The activations are T16's (`t16k::prep_group`: x * suh, Hadamard, int8 per 256 inputs) plus quad words
//! [q q q q] (`prep_group` here); `gemv` gives the raw dot products of tile columns nb0..nb1: per output and 256-group
//! the exact integers A = sum q B, I = A - 510 s, then f += d (887/2^17 I - 238/2^17 s) (fused: fmsub, fmadd), groups
//! in ascending order; `t16k::post_block` applies the output Hadamard and svh. The AVX-512 VBMI kernel and the
//! scalar decode give the same bits.

use super::t16k::{Act, multi};
use crate::t16;

/// 887 / 2^17 and 238 / 2^17 (exact in f32): w = C_B (B - 510) - C_1
pub const C_B: f32 = 887.0 / 131072.0;
pub const C_1: f32 = 238.0 / 131072.0;

fn hend(k2: usize, p: usize) -> usize {
    if k2 % 2 == 1 { (p + 1) * (k2 / 2) + (p + 1) / 2 } else { (p + 1) * (k2 / 2) }
}

/// LUMA_M1K_PREP (default on; 0: legacy prep_group + dynamic Phase-1 atomic)
pub(super) fn prep_opt() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| !std::env::var("LUMA_M1K_PREP").is_ok_and(|v| v == "0"));
    *ON
}

/// one 256-input group (`x`: its values): direct AVX-512 x1/x2 packing for `n_toks` active tokens when SIMD is active and
/// `LUMA_M1K_PREP != 0`, skipping dead `x4` and unused `x2`/`x1` stores; bit-identical to `prep_group`
pub fn prep_group_for(x: &[f32], suh: &[u8], gr: usize, a: &mut Act, n_toks: usize) {
    if prep_opt() && simd() {
        let (wx1, wx2) = if !multi() || n_toks < 4 {
            (true, false)
        } else if n_toks % 8 == 0 || n_toks % 8 >= 4 {
            (false, true)
        } else {
            (true, true)
        };
        if super::t16k::prep_group_m1_fast(x, suh, gr, a, wx1, wx2) {
            return;
        }
    }
    prep_group(x, suh, gr, a);
}

/// one 256-input group (`x`: its values): t16k::prep_group, then the group's quad words and 16-bit pair words (`a.x1` sized k and `a.x2`
/// k / 2 beforehand, as x4 / d / s)
pub fn prep_group(x: &[f32], suh: &[u8], gr: usize, a: &mut Act) {
    super::t16k::prep_group(x, suh, gr, a);
    assert!(a.x1.len() >= 256 * (gr + 1) && a.x2.len() >= 128 * (gr + 1), "m1k::prep_group: x1 / x2 hold {} / {} words", a.x1.len(), a.x2.len());
    for i in 0..256 {
        let q = (a.x4[128 * gr + i / 2] >> (16 * (i % 2))) as u8 as u32;
        a.x1[256 * gr + i] = q.wrapping_mul(0x0101_0101) as i32;
    }
    for m in 0..128 {
        let p = a.x4[128 * gr + m] as u32;
        a.x2[128 * gr + m] = ((p as u8 as i8 as i16 as u16 as u32) | ((p >> 16) as u8 as i8 as i16 as u16 as u32) << 16) as i32;
    }
}

pub fn prep(x: &[f32], suh: &[u8], k: usize, a: &mut Act) {
    a.x4.resize(k / 2, 0);
    a.x1.resize(k, 0);
    a.x2.resize(k / 2, 0);
    a.d.resize(k / 256, 0.0);
    a.s.resize(k / 256, 0);
    for gr in 0..k / 256 {
        prep_group(&x[256 * gr..], suh, gr, a);
    }
}

/// the AVX-512 VBMI kernel wherever the CPU has its features (read once): LUMA_T16_ISA=scalar forces the scalar decode
/// (T16's too); its other values choose T16's kernel only
fn simd() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
            std::env::var("LUMA_T16_ISA").as_deref() != Ok("scalar")
                && is_x86_feature_detected!("avx512f")
                && is_x86_feature_detected!("avx512bw")
                && is_x86_feature_detected!("avx512vl")
                && is_x86_feature_detected!("avx512vnni")
                && is_x86_feature_detected!("avx512vbmi")
                && is_x86_feature_detected!("avx2")
                && is_x86_feature_detected!("fma")
                && is_x86_feature_detected!("f16c")
        });
        *ON
    }
    #[cfg(not(target_arch = "x86_64"))]
    false
}

/// raw outputs of tile columns nb0..nb1 into out[(nb - nb0) * 16 ..]
pub fn gemv(m: &[u8], k2: usize, k: usize, n: usize, a: &Act, nb0: usize, nb1: usize, out: &mut [f32]) {
    gemv_groups(m, k2, k, n, a, nb0, nb1, out, 0, k / 256)
}

/// gemv over the input groups g0..g1 only, adding to out's partial sums when g0 > 0 (bit for bit gemv when chained)
#[allow(clippy::too_many_arguments)]
pub fn gemv_groups(m: &[u8], k2: usize, k: usize, n: usize, a: &Act, nb0: usize, nb1: usize, out: &mut [f32], g0: usize, g1: usize) {
    assert!(g0 < g1 && g1 <= k / 256);
    #[cfg(target_arch = "x86_64")]
    if simd() {
        return unsafe { zmmv::gemv(m, k2, k, n, a, nb0, nb1, out, g0, g1) };
    }
    gemv_scalar_g(m, k2, k, n, a, nb0, nb1, out, g0, g1)
}

/// gemv for several tokens on the same columns, each tile decoded once per up to 8 tokens (bit for bit gemv per token)
#[allow(clippy::too_many_arguments)]
pub fn gemv_multi(m: &[u8], k2: usize, k: usize, n: usize, acts: &[&Act], nb0: usize, nb1: usize, outs: &mut [&mut [f32]]) {
    gemv_multi_groups(m, k2, k, n, acts, nb0, nb1, outs, 0, k / 256)
}

/// gemv_multi over the input groups g0..g1 (see gemv_groups)
#[allow(clippy::too_many_arguments)]
pub fn gemv_multi_groups(m: &[u8], k2: usize, k: usize, n: usize, acts: &[&Act], nb0: usize, nb1: usize, outs: &mut [&mut [f32]], g0: usize, g1: usize) {
    assert!(g0 < g1 && g1 <= k / 256);
    #[cfg(target_arch = "x86_64")]
    if multi() && simd() {
        return unsafe { zmmv::gemv_multi(m, k2, k, n, acts, nb0, nb1, outs, g0, g1) };
    }
    for (a, o) in acts.iter().zip(outs.iter_mut()) {
        gemv_groups(m, k2, k, n, a, nb0, nb1, o, g0, g1);
    }
}

/// the scalar decode (reference and fallback), from the pair words: bit for bit the SIMD kernel
pub fn gemv_scalar(m: &[u8], k2: usize, k: usize, n: usize, a: &Act, nb0: usize, nb1: usize, out: &mut [f32]) {
    gemv_scalar_g(m, k2, k, n, a, nb0, nb1, out, 0, k / 256)
}

#[allow(clippy::too_many_arguments)]
fn gemv_scalar_g(m: &[u8], k2: usize, k: usize, _n: usize, a: &Act, nb0: usize, nb1: usize, out: &mut [f32], g0: usize, g1: usize) {
    let (kt, tb) = (k / 16, t16::tile_bytes(k2));
    for nb in nb0..nb1 {
        for c in 0..16 {
            let mut f = if g0 == 0 { 0f32 } else { out[(nb - nb0) * 16 + c] };
            for gr in g0..g1 {
                let mut acc = 0i32;
                for kb in 16 * gr..16 * gr + 16 {
                    let tile = &m[(nb * kt + kb) * tb..][..tb];
                    for r in 0..16 {
                        let b = t16::m1_bsum(t16::state(tile, k2, t16::m1_pos(r, c)));
                        let q = (a.x4[8 * kb + r / 2] >> (16 * (r % 2))) as i8;
                        acc += b as i32 * q as i32;
                    }
                }
                let s = a.s[gr];
                f = a.d[gr].mul_add(C_B.mul_add((acc - 510 * s) as f32, -(C_1 * s as f32)), f);
            }
            out[(nb - nb0) * 16 + c] = f;
        }
    }
}

/// AVX-512 F / BW / VBMI / VNNI: a tile in one zmm (k2 = 5 / 6: 64 + 16 / 32 bytes, vpermi2b), lanes = its 16 output columns.
/// Inputs {2g, 2g+1, 2g+8, 2g+9} of output c are stream positions p0 .. p0 + 3, p0 = 32 (c & 7) + 8 g + 4 (c >> 3);
/// their four 16-bit windows lie in the 4 stream bytes ending at byte E = (end(p0 + 3) - 1) / 8, read as the
/// big-endian dword D (16 + 8 + 7 <= 32 bits): window i = (D >> 8 E + 8 - end(p0 + i)) & 0xFFFF. Per tile four vpermb
/// gather D for all 16 columns; per input one zero-masked vpmultishiftqb (the window's two bytes from D's bits s and
/// s + 8 of the qword, bytes 2 and 3 of each dword zeroed), vpmulld by 0x83DCD12D, and per token one vpdpbusd of the
/// four product bytes with the broadcast quad word [q q q q]: q B per lane, exactly. From PACK_MIN tokens two windows'
/// byte sums are packed into one dword (B <= 1020) and each token takes one vpdpwssd per two windows with its 16-bit
/// pair word [q, q'] instead. (vpmultishiftqb instead of vpsrld + vpshrdvw: one-token in-cache rate K1.5 / 2 / 2.5
/// +2 / +1 / +9%, two tokens -2%, more +1..3%; the packed products from 4 tokens: T=4 +13%, T=6 +29%, T=8 +35%;
/// cpubench t16 on the 9950X.)
#[cfg(target_arch = "x86_64")]
mod zmmv {
    use super::*;
    use std::arch::x86_64::*;

    /// per k2 (3..=6) and input quad g: vpermb indices (lane c's dword byte b, low first = stream byte E - b, mod the
    /// tile) and per window i the vpmultishiftqb controls (lane c's bytes 0, 1 = bits s, s + 8 of its dword within
    /// the qword, s = its right shift)
    struct Tab {
        idx: [[u8; 64]; 4],
        ms: [[[u8; 64]; 4]; 4],
    }

    const K2S: [usize; 5] = [3, 4, 5, 6, 8];
    static TABS: std::sync::LazyLock<[Tab; 5]> = std::sync::LazyLock::new(|| {
        std::array::from_fn(|j| {
            let (k2, tb) = (K2S[j], 16 * K2S[j]);
            let mut t = Tab { idx: [[0; 64]; 4], ms: [[[0; 64]; 4]; 4] };
            for g in 0..4 {
                for c in 0..16 {
                    let p0 = 32 * (c & 7) + 8 * g + 4 * (c >> 3);
                    let e: [usize; 4] = std::array::from_fn(|i| hend(k2, p0 + i));
                    let eb = (e[3] - 1) / 8;
                    assert!(8 * eb + 8 + 16 - e[0] <= 32, "k2 {k2}: the windows of positions {p0}..={} exceed a dword", p0 + 3);
                    for b in 0..4 {
                        t.idx[g][4 * c + b] = ((eb + tb - b) % tb) as u8;
                    }
                    for i in 0..4 {
                        let s = 32 * (c & 1) + 8 * eb + 8 - e[i];
                        t.ms[g][i][4 * c] = s as u8;
                        t.ms[g][i][4 * c + 1] = (s + 8) as u8;
                    }
                }
            }
            t
        })
    });

    /// tokens from which a tile's byte sums are packed for vpdpwssd (one per token and two products) instead of one
    /// vpdpbusd per token and product: per 32 weights 7 + N instructions instead of 4 + 2 N
    const PACK_MIN: usize = 4;

    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vnni,avx512vl,avx2,fma,f16c")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn gemv_n<const N: usize, const K2: usize>(m: &[u8], k: usize, acts: &[&Act], nb0: usize, nb1: usize, outs: &mut [&mut [f32]], g0: usize, g1: usize) {
        unsafe {
            let tab = &TABS[if K2 == 8 { 4 } else { K2 - 3 }];
            let iv: [__m512i; 4] = std::array::from_fn(|g| _mm512_loadu_si512(tab.idx[g].as_ptr() as *const __m512i));
            let sv: [[__m512i; 4]; 4] = std::array::from_fn(|g| std::array::from_fn(|i| _mm512_loadu_si512(tab.ms[g][i].as_ptr() as *const __m512i)));
            let (kt, tb) = (k / 16, 16 * K2);
            let mul = _mm512_set1_epi32(t16::MUL1 as i32);
            let ones = _mm512_set1_epi32(0x0101_0101);
            let pack = N >= PACK_MIN;
            let x: [*const i32; N] = std::array::from_fn(|i| if pack { acts[i].x2.as_ptr() } else { acts[i].x1.as_ptr() });
            let cb = _mm512_set1_ps(C_B);
            for nb in nb0..nb1 {
                let mut f = [_mm512_setzero_ps(); N];
                if g0 > 0 {
                    for i in 0..N {
                        f[i] = _mm512_loadu_ps(outs[i].as_ptr().add((nb - nb0) * 16));
                    }
                }
                let col = m.as_ptr().add(nb * kt * tb);
                for gr in g0..g1 {
                    // integer chains (any order is exact): N = 1 eight (window i, quad g odd / even); packed two per
                    // token (input pair h); else four per token (window i)
                    let mut acc = [_mm512_setzero_si512(); 16];
                    for kb in 16 * gr..16 * gr + 16 {
                        let t = col.add(kb * tb);
                        // the tile (k2 = 3: 48 bytes and 16 past it, inside the matrix's suh; k2 = 6: 96 bytes, the
                        // windows of 4 positions exactly fill a dword: 16 + 9 + 7 bits)
                        let lo = _mm512_loadu_si512(t as *const __m512i);
                        let hi = match K2 {
                            5 => _mm512_zextsi128_si512(_mm_loadu_si128(t.add(64) as *const __m128i)),
                            6 => _mm512_zextsi256_si512(_mm256_loadu_si256(t.add(64) as *const __m256i)),
                            8 => _mm512_loadu_si512(t.add(64) as *const __m512i),
                            _ => lo,
                        };
                        for g in 0..4 {
                            let d = if K2 >= 5 { _mm512_permutex2var_epi8(lo, iv[g], hi) } else { _mm512_permutexvar_epi8(iv[g], lo) };
                            let p: [__m512i; 4] = std::array::from_fn(|i| _mm512_mullo_epi32(_mm512_maskz_multishift_epi64_epi8(0x3333_3333_3333_3333, sv[g][i], d), mul));
                            if pack {
                                // windows 2h, 2h + 1 = inputs 2g + 8h, + 1: their byte sums B as the dword's 16-bit halves
                                // (B <= 1020), times the pair [q, q'] (x2 word g + 4h of the tile row)
                                for h in 0..2 {
                                    let bb = _mm512_dpbusd_epi32(_mm512_setzero_si512(), p[2 * h + 1], ones);
                                    let pk = _mm512_dpbusd_epi32(_mm512_slli_epi32::<16>(bb), p[2 * h], ones);
                                    for j in 0..N {
                                        acc[h * N + j] = _mm512_dpwssd_epi32(acc[h * N + j], pk, _mm512_set1_epi32(*x[j].add(8 * kb + g + 4 * h)));
                                    }
                                }
                            } else {
                                for i in 0..4 {
                                    let r = 2 * g + (i & 1) + 8 * (i >> 1);
                                    for j in 0..N {
                                        let c = if N == 1 { i + 4 * (g & 1) } else { i * N + j };
                                        acc[c] = _mm512_dpbusd_epi32(acc[c], p[i], _mm512_set1_epi32(*x[j].add(16 * kb + r)));
                                    }
                                }
                            }
                        }
                    }
                    for j in 0..N {
                        let a = if N == 1 {
                            let s4: [__m512i; 4] = std::array::from_fn(|i| _mm512_add_epi32(acc[i], acc[i + 4]));
                            _mm512_add_epi32(_mm512_add_epi32(s4[0], s4[1]), _mm512_add_epi32(s4[2], s4[3]))
                        } else if pack {
                            _mm512_add_epi32(acc[j], acc[N + j])
                        } else {
                            _mm512_add_epi32(_mm512_add_epi32(acc[j], acc[N + j]), _mm512_add_epi32(acc[2 * N + j], acc[3 * N + j]))
                        };
                        let s = *acts[j].s.get_unchecked(gr);
                        let iw = _mm512_sub_epi32(a, _mm512_set1_epi32(510 * s));
                        let dd = _mm512_set1_ps(*acts[j].d.get_unchecked(gr));
                        f[j] = _mm512_fmadd_ps(dd, _mm512_fmsub_ps(cb, _mm512_cvtepi32_ps(iw), _mm512_set1_ps(C_1 * s as f32)), f[j]);
                    }
                }
                for i in 0..N {
                    _mm512_storeu_ps(outs[i].as_mut_ptr().add((nb - nb0) * 16), f[i]);
                }
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vnni,avx512vl,avx2,fma,f16c")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn gemv_nk<const N: usize>(m: &[u8], k2: usize, k: usize, acts: &[&Act], nb0: usize, nb1: usize, outs: &mut [&mut [f32]], g0: usize, g1: usize) {
        unsafe {
            match k2 {
                3 => gemv_n::<N, 3>(m, k, acts, nb0, nb1, outs, g0, g1),
                4 => gemv_n::<N, 4>(m, k, acts, nb0, nb1, outs, g0, g1),
                5 => gemv_n::<N, 5>(m, k, acts, nb0, nb1, outs, g0, g1),
                6 => gemv_n::<N, 6>(m, k, acts, nb0, nb1, outs, g0, g1),
                8 => gemv_n::<N, 8>(m, k, acts, nb0, nb1, outs, g0, g1),
                _ => unreachable!("m1k: unsupported k2={k2}"),
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn check(m: &[u8], k2: usize, k: usize, n: usize, a: &Act, nb0: usize, nb1: usize, out: &[f32]) {
        assert!(((3..=6).contains(&k2) || k2 == 8) && m.len() >= t16::trellis_bytes(k2, k, n) + 16 && nb0 < nb1 && nb1 <= n / 16);
        assert!(a.x1.len() >= k && a.x2.len() >= k / 2 && a.d.len() >= k / 256 && a.s.len() >= k / 256 && out.len() >= 16 * (nb1 - nb0));
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vnni,avx512vl,avx2,fma,f16c")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn gemv(m: &[u8], k2: usize, k: usize, n: usize, a: &Act, nb0: usize, nb1: usize, out: &mut [f32], g0: usize, g1: usize) {
        unsafe {
            check(m, k2, k, n, a, nb0, nb1, out);
            gemv_nk::<1>(m, k2, k, &[a], nb0, nb1, &mut [out], g0, g1)
        }
    }

    /// chunks of up to 8 tokens per decode of a tile
    #[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vnni,avx512vl,avx2,fma,f16c")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn gemv_multi(m: &[u8], k2: usize, k: usize, n: usize, acts: &[&Act], nb0: usize, nb1: usize, outs: &mut [&mut [f32]], g0: usize, g1: usize) {
        unsafe {
            assert_eq!(acts.len(), outs.len());
            for (a, o) in acts.iter().zip(outs.iter()) {
                check(m, k2, k, n, a, nb0, nb1, o);
            }
            let mut i = 0;
            while i < acts.len() {
                let (a, o) = (&acts[i..], &mut outs[i..]);
                i += match a.len() {
                    1 => { gemv_nk::<1>(m, k2, k, a, nb0, nb1, o, g0, g1); 1 }
                    2 => { gemv_nk::<2>(m, k2, k, a, nb0, nb1, o, g0, g1); 2 }
                    3 => { gemv_nk::<3>(m, k2, k, a, nb0, nb1, o, g0, g1); 3 }
                    4 => { gemv_nk::<4>(m, k2, k, a, nb0, nb1, o, g0, g1); 4 }
                    5 => { gemv_nk::<5>(m, k2, k, a, nb0, nb1, o, g0, g1); 5 }
                    6 => { gemv_nk::<6>(m, k2, k, a, nb0, nb1, o, g0, g1); 6 }
                    7 => { gemv_nk::<7>(m, k2, k, a, nb0, nb1, o, g0, g1); 7 }
                    _ => { gemv_nk::<8>(m, k2, k, a, nb0, nb1, o, g0, g1); 8 }
                };
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::t16k::post_block;
    use half::f16;

    fn rng(s: &mut u64) -> u64 {
        *s ^= *s << 13;
        *s ^= *s >> 7;
        *s ^= *s << 17;
        *s
    }

    /// a random matrix (random trellis bits, suh / svh +-0.01..0.03) and `nt` prepared activations
    fn case(k2: usize, k: usize, n: usize, nt: usize, seed: &mut u64) -> (Vec<u8>, Vec<Vec<f32>>, Vec<Act>) {
        let ty = t16::m1_ty_for_k2(k2).unwrap();
        let mut m: Vec<u8> = (0..t16::matrix_bytes(ty, k, n)).map(|_| rng(seed) as u8).collect();
        let tb = t16::trellis_bytes(k2, k, n);
        for c in m[tb..].chunks_exact_mut(2) {
            let v = 0.02 * (0.5 + (rng(seed) % 1000) as f32 / 1000.0) * if rng(seed) % 2 == 0 { 1.0 } else { -1.0 };
            c.copy_from_slice(&f16::from_f32(v).to_le_bytes());
        }
        let suh = super::super::t16k::scales(&m, k2, k, n).0.to_vec();
        let xs: Vec<Vec<f32>> = (0..nt).map(|_| (0..k).map(|_| (rng(seed) % 2001) as f32 / 1000.0 - 1.0).collect()).collect();
        let acts = xs
            .iter()
            .map(|x| {
                let mut a = Act::default();
                prep(x, &suh, k, &mut a);
                a
            })
            .collect();
        (m, xs, acts)
    }

    /// the scalar decode is the exact affine GEMV: per 256-group d * sum_i q_i (887 (B - 510) - 238) / 2^17 in f64,
    /// summed over groups, within the f32 epilogue's rounding (1e-6 of the terms' magnitude); and with the output
    /// Hadamard and svh it is t16::forward (exllamav3's fp16 weights, f32 x) up to the int8 activations
    #[test]
    fn scalar_is_the_exact_affine_gemv() {
        let mut seed = 0x6a09_e667_f3bc_c908u64;
        for (k2, k, n) in [(3usize, 512usize, 256usize), (4, 768, 128), (5, 256, 384), (6, 512, 128), (8, 512, 128)] {
            let ty = t16::m1_ty_for_k2(k2).unwrap();
            let (m, xs, acts) = case(k2, k, n, 1, &mut seed);
            let a = &acts[0];
            let mut y = vec![0f32; n];
            gemv_scalar(&m, k2, k, n, a, 0, n / 16, &mut y);
            let tb = t16::tile_bytes(k2);
            for j in 0..n {
                let (mut want, mut mag) = (0f64, 0f64);
                for gr in 0..k / 256 {
                    let (mut s, mut sm) = (0f64, 0f64);
                    for i in 256 * gr..256 * gr + 256 {
                        let tile = &m[((j / 16) * (k / 16) + i / 16) * tb..][..tb];
                        let b = t16::m1_bsum(t16::state(tile, k2, t16::m1_pos(i % 16, j % 16))) as f64;
                        let q = (a.x4[i / 2] >> (16 * (i % 2))) as i8 as f64;
                        let w = (887.0 * (b - 510.0) - 238.0) / 131072.0;
                        s += q * w;
                        sm += (q * w).abs();
                    }
                    want += a.d[gr] as f64 * s;
                    mag += a.d[gr] as f64 * sm;
                }
                assert!((y[j] as f64 - want).abs() <= 1e-6 * mag, "k2 {k2} output {j}: {} vs {want} (terms {mag})", y[j]);
            }
            let svh = super::super::t16k::scales(&m, k2, k, n).1;
            for o in (0..n).step_by(128) {
                post_block(&mut y[o..], svh, o);
            }
            let want = t16::forward(&m, ty, k, n, &xs[0]);
            let wr = (want.iter().map(|v| v * v).sum::<f32>() / n as f32).sqrt();
            let er = (want.iter().zip(&y).map(|(a, b)| (a - b).powi(2)).sum::<f32>() / n as f32).sqrt() / wr;
            assert!(er < 0.02, "k2 {k2}: vs t16::forward rel rms {er}");
        }
    }

    /// whatever isa() picked, gemv_multi over 1..=9 tokens, whole and split into two group ranges, on column ranges
    /// starting past 0, equals the scalar decode bit for bit (the AVX-512 VBMI kernel on CPUs that have it)
    #[test]
    fn kernels_match_scalar() {
        let mut seed = 0x3c6e_f372_fe94_f82bu64;
        println!("m1k AVX-512 VBMI kernel: {}", simd());
        for (k2, k, n) in [(3usize, 512usize, 256usize), (4, 768, 128), (5, 256, 384), (6, 256, 384), (3, 2304, 64), (4, 512, 5120 / 16), (6, 2304, 64), (8, 2304, 64)] {
            let (m, _, acts) = case(k2, k, n, 9, &mut seed);
            for (nb0, nb1) in [(0, n / 16), (1, n / 16 - 1)] {
                let want: Vec<Vec<f32>> = acts
                    .iter()
                    .map(|a| {
                        let mut y = vec![0f32; 16 * (nb1 - nb0)];
                        gemv_scalar(&m, k2, k, n, a, nb0, nb1, &mut y);
                        y
                    })
                    .collect();
                for nt in 1..=9 {
                    let ar: Vec<&Act> = acts[..nt].iter().collect();
                    for g in 0..k / 256 {
                        let mut got = vec![vec![0f32; 16 * (nb1 - nb0)]; nt];
                        let mut or: Vec<&mut [f32]> = got.iter_mut().map(|v| &mut v[..]).collect();
                        if g == 0 {
                            gemv_multi(&m, k2, k, n, &ar, nb0, nb1, &mut or);
                        } else {
                            gemv_multi_groups(&m, k2, k, n, &ar, nb0, nb1, &mut or, 0, g);
                            gemv_multi_groups(&m, k2, k, n, &ar, nb0, nb1, &mut or, g, k / 256);
                        }
                        for i in 0..nt {
                            assert!(want[i].iter().zip(&got[i]).all(|(a, b)| a.to_bits() == b.to_bits()), "k2 {k2} cols {nb0}..{nb1} nt {nt} split {g} token {i}");
                        }
                    }
                    let mut one = vec![0f32; 16 * (nb1 - nb0)];
                    gemv(&m, k2, k, n, &acts[nt - 1], nb0, nb1, &mut one);
                    assert!(want[nt - 1].iter().zip(&one).all(|(a, b)| a.to_bits() == b.to_bits()), "k2 {k2} gemv token {}", nt - 1);
                }
            }
        }
    }

    #[test]
    fn prep_group_for_matches_legacy() {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let k = 1024usize;
        let x: Vec<f32> = (0..k).map(|i| if i % 37 == 0 { 0.0 } else { ((next() & 0xffff) as f32 / 32768.0 - 1.0) * 3.5 }).collect();
        let suh: Vec<u8> = (0..k).flat_map(|_| half::f16::from_f32((next() & 0xffff) as f32 / 32768.0 - 1.0).to_le_bytes()).collect();
        let mut base = Act::default();
        prep(&x, &suh, k, &mut base);
        for (nt, chk_x1, chk_x2) in [(1usize, true, false), (4, false, true), (9, true, true)] {
            let mut got = Act { x4: vec![0; k / 2], x1: vec![0; k], x2: vec![0; k / 2], d: vec![0.0; k / 256], s: vec![0; k / 256] };
            for gr in 0..k / 256 {
                prep_group_for(&x[256 * gr..], &suh, gr, &mut got, nt);
            }
            assert_eq!(got.s, base.s, "nt {nt} s mismatch");
            assert!(got.d.iter().zip(&base.d).all(|(a, b)| a.to_bits() == b.to_bits()), "nt {nt} d mismatch");
            if chk_x1 {
                assert_eq!(got.x1, base.x1, "nt {nt} x1 mismatch");
            }
            if chk_x2 {
                assert_eq!(got.x2, base.x2, "nt {nt} x2 mismatch");
            }
        }
    }
}
