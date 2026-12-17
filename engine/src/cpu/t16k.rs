//! T16 routed experts on the CPU, ported from dsx (lxe/dsx nvidia/src/cpu/t16k.rs, docs/t16.md "v6";
//! EXL3's mul1 benchmark twin left out). A matrix is `trellis | suh | svh` in the stored layout: tiles by column
//! (tile (kb, nb) at nb * k/16 + kb), each tile's bytes in bit-stream order.
//!
//! y = had128(had128(x * suh) @ W_inner) * svh: `prep` makes the int8 activations (x * suh, Hadamard, per 256
//! inputs a scale and the sum of codes), `gemv` gives the raw dot products of tile columns nb0..nb1 (each column's
//! 64-bit view from byte-aligned loads and vpshufb, 16 windows by shifts, vpmullw by 0x3A2F, vpdpbusd of the product
//! bytes [lo hi] with [x x 0 0]: x * byte sum b, then 0.009567260742 b - 2.4375 per group), `post` the output
//! Hadamard and svh. AVX2 + AVX-VNNI, or the same 256-bit kernel on AVX-512 VNNI's EVEX vpdpbusd; other CPUs take
//! the scalar decode. The value of a weight is taken as exactly affine in its byte sum (the stored codebook rounds
//! it to fp16: |difference| <= half an fp16 ulp, ~2e-3 at |w| ~ 2.4); `gemv_scalar` uses the same affine form.

use crate::numerics::fwht_blocks;
use crate::t16;
use half::f16;

pub const C_B: f32 = 0.009567260742;
pub const C_0: f32 = 2.4375;

/// which kernel `gemv` / `gemv_multi` run
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Isa {
    Scalar,
    /// AVX2 + AVX-VNNI (vpdpbusd, VEX)
    Vnni,
    /// AVX-512 VNNI + VL (vpdpbusd, EVEX, on ymm)
    Vnni512,
    /// AVX-512 F / BW / VNNI on zmm: a tile's 16 columns per register, all tokens' accumulators at once
    Zmm,
    /// Zmm with AVX-512 VBMI: each window pair's bytes gathered by vpermb instead of the views (zmmv)
    ZmmV,
}

/// the kernel for this CPU (read once): AVX-512 on zmm if present (with VBMI: zmmv), else AVX-VNNI, else AVX-512 VNNI
/// on ymm, else scalar; LUMA_T16_ISA=scalar | vnni | vnni512 | zmm | zmmv forces one (benchmarks)
static ISA: std::sync::LazyLock<Isa> = std::sync::LazyLock::new(|| {
    #[cfg(target_arch = "x86_64")]
    {
        let base = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") && is_x86_feature_detected!("f16c");
        let vnni = base && is_x86_feature_detected!("avxvnni");
        let v512 = base && is_x86_feature_detected!("avx512vnni") && is_x86_feature_detected!("avx512vl");
        let zmm = v512 && is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw");
        let zmmv = zmm && is_x86_feature_detected!("avx512vbmi");
        match std::env::var("LUMA_T16_ISA").as_deref() {
            Ok("scalar") => Isa::Scalar,
            Ok("vnni512") if v512 => Isa::Vnni512,
            Ok("vnni") if vnni => Isa::Vnni,
            Ok("zmm") if zmm => Isa::Zmm,
            _ if zmmv => Isa::ZmmV,
            _ if zmm => Isa::Zmm,
            _ if vnni => Isa::Vnni,
            _ if v512 => Isa::Vnni512,
            _ => Isa::Scalar,
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    Isa::Scalar
});

pub fn isa() -> Isa {
    *ISA
}

/// LUMA_T16_MULTI=0 (read once): gemv_multi runs gemv per token, the per-token baseline for benchmarks
static MULTI: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| std::env::var("LUMA_T16_MULTI").map_or(true, |v| v != "0"));

pub fn multi() -> bool {
    *MULTI
}

/// int8 activations of one matrix input as pair words: x4[i / 2] = bytes [q_i, q_i, q_i+1, q_i+1] for even i, so one
/// vpdpbusd of two windows' product bytes [lo_i hi_i lo_i+1 hi_i+1] gives q_i b_i + q_i+1 b_i+1; d / s per 256 inputs.
/// x1: the same activations as quad words [q_i q_i q_i q_i] (filled by m1k::prep_group for EXL3 mul1
/// matrices, whose vpdpbusd takes one product's four bytes; empty for T16); x2: as 16-bit pairs [q_i, q_i+1] (m1k's
/// multi-token kernel: one vpdpwssd per token of two byte sums packed in a dword; empty for T16)
#[derive(Default, Clone)]
pub struct Act {
    pub x4: Vec<i32>,
    pub x1: Vec<i32>,
    pub x2: Vec<i32>,
    pub d: Vec<f32>,
    pub s: Vec<i32>,
}

/// suh / svh of a stored matrix as f32
pub fn scales(m: &[u8], k2: usize, k: usize, n: usize) -> (&[u8], &[u8]) {
    let tb = t16::trellis_bytes(k2, k, n);
    (&m[tb..tb + 2 * k], &m[tb + 2 * k..tb + 2 * k + 2 * n])
}

#[inline]
fn h(b: &[u8], i: usize) -> f32 {
    f16::from_bits(u16::from_le_bytes([b[2 * i], b[2 * i + 1]])).to_f32()
}

/// one 256-input group of `prep`: x * suh, Hadamard per 128, int8 (round half to even, d = amax / 127)
pub fn prep_group(x: &[f32], suh: &[u8], gr: usize, a: &mut Act) {
    #[cfg(target_arch = "x86_64")]
    if matches!(isa(), Isa::Zmm | Isa::ZmmV) {
        return unsafe { vz::prep_group(x, suh, gr, a) };
    }
    prep_group_scalar(x, suh, gr, a)
}

/// direct AVX-512 EXL3 mul1 prep writing only the needed `x1` and/or `x2` arrays (skipping `x4` and dead format);
/// returns false when AVX-512 prep is unavailable so the caller falls back to `prep_group` + scalar packing
pub(super) fn prep_group_m1_fast(x: &[f32], suh: &[u8], gr: usize, a: &mut Act, write_x1: bool, write_x2: bool) -> bool {
    #[cfg(target_arch = "x86_64")]
    if matches!(isa(), Isa::Zmm | Isa::ZmmV) {
        unsafe { vz::prep_group_m1(x, suh, gr, a, write_x1, write_x2) };
        return true;
    }
    let _ = (x, suh, gr, a, write_x1, write_x2);
    false
}

fn prep_group_scalar(x: &[f32], suh: &[u8], gr: usize, a: &mut Act) {
    let mut v = [0f32; 256];
    for (i, vi) in v.iter_mut().enumerate() {
        *vi = x[256 * gr + i] * h(suh, 256 * gr + i);
    }
    fwht_blocks(&mut v);
    let m = v.iter().fold(0f32, |m, x| m.max(x.abs()));
    let id = if m > 0.0 { 127.0 / m } else { 0.0 };
    let mut sum = 0i32;
    for i in (0..256).step_by(2) {
        let (q0, q1) = ((v[i] * id).round_ties_even() as i32, (v[i + 1] * id).round_ties_even() as i32);
        sum += q0 + q1;
        let (b0, b1) = ((q0 & 255) as u32, (q1 & 255) as u32);
        a.x4[128 * gr + i / 2] = (b0 | b0 << 8 | b1 << 16 | b1 << 24) as i32;
    }
    a.d[gr] = m / 127.0;
    a.s[gr] = sum;
}

pub fn prep(x: &[f32], suh: &[u8], k: usize, a: &mut Act) {
    a.x4.resize(k / 2, 0);
    a.d.resize(k / 256, 0.0);
    a.s.resize(k / 256, 0);
    for gr in 0..k / 256 {
        prep_group(x, suh, gr, a);
    }
}

/// y (n raw outputs, the slice of `nb0 * 16 ..`) -> had128(y) * svh, in place, for one 128-block at `o`
pub fn post_block(y: &mut [f32], svh: &[u8], o: usize) {
    #[cfg(target_arch = "x86_64")]
    if matches!(isa(), Isa::Zmm | Isa::ZmmV) {
        return unsafe { vz::post_block(y, svh, o) };
    }
    post_block_scalar(y, svh, o)
}

fn post_block_scalar(y: &mut [f32], svh: &[u8], o: usize) {
    fwht_blocks(&mut y[..128]);
    for (i, v) in y[..128].iter_mut().enumerate() {
        *v *= h(svh, o + i);
    }
}

/// prep_group / post_block on AVX-512: 128 values in 8 zmm, the Hadamard's butterflies inside a register
/// (strides 1-8: the partner lane by a permute, a + c in the lower lane, a - c in the upper) and across registers
/// (16-64), in fwht_blocks' stage order, then its scale; the same products, int8 rounding (vcvtps2dq: ties to even)
/// and integer sum: bit for bit the scalar functions (prep_vectors_match_scalar)
#[cfg(target_arch = "x86_64")]
mod vz {
    use super::*;
    use std::arch::x86_64::*;

    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn fwht128(v: &mut [__m512; 8]) {
        for (h, m) in [(1usize, 0xAAAAu16), (2, 0xCCCC), (4, 0xF0F0), (8, 0xFF00)] {
            let idx = unsafe { _mm512_loadu_si512(std::array::from_fn::<i32, 16, _>(|l| (l ^ h) as i32).as_ptr() as *const __m512i) };
            for r in v.iter_mut() {
                let p = _mm512_permutexvar_ps(idx, *r);
                *r = _mm512_mask_blend_ps(m, _mm512_add_ps(*r, p), _mm512_sub_ps(p, *r));
            }
        }
        for h in [1usize, 2, 4] {
            for i in (0..8).step_by(2 * h) {
                for j in i..i + h {
                    let (a, c) = (v[j], v[j + h]);
                    v[j] = _mm512_add_ps(a, c);
                    v[j + h] = _mm512_sub_ps(a, c);
                }
            }
        }
        let s = _mm512_set1_ps(1.0 / (crate::numerics::ROT as f32).sqrt());
        for r in v.iter_mut() {
            *r = _mm512_mul_ps(*r, s);
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,f16c")]
    pub(super) unsafe fn prep_group(x: &[f32], suh: &[u8], gr: usize, a: &mut Act) {
        unsafe {
            assert!(x.len() >= 256 * (gr + 1) && suh.len() >= 512 * (gr + 1) && a.x4.len() >= 128 * (gr + 1) && a.d.len() > gr && a.s.len() > gr);
            let (xp, sp) = (x.as_ptr().add(256 * gr), suh.as_ptr().add(512 * gr));
            let mut v = [[_mm512_setzero_ps(); 8]; 2];
            for (b, vb) in v.iter_mut().enumerate() {
                for (i, r) in vb.iter_mut().enumerate() {
                    let o = 128 * b + 16 * i;
                    *r = _mm512_mul_ps(_mm512_loadu_ps(xp.add(o)), _mm512_cvtph_ps(_mm256_loadu_si256(sp.add(2 * o) as *const __m256i)));
                }
                fwht128(vb);
            }
            let mut mx = _mm512_setzero_ps();
            for r in v.iter().flatten() {
                mx = _mm512_max_ps(mx, _mm512_abs_ps(*r));
            }
            let m = _mm512_reduce_max_ps(mx);
            let idv = _mm512_set1_ps(if m > 0.0 { 127.0 / m } else { 0.0 });
            let mut sum = _mm512_setzero_si512();
            let xo = a.x4.as_mut_ptr().add(128 * gr);
            for (c, r) in v.iter().flatten().enumerate() {
                let q = _mm512_cvtps_epi32(_mm512_mul_ps(*r, idv));
                sum = _mm512_add_epi32(sum, q);
                // pair words [q_i q_i q_i+1 q_i+1]: the 16 low bytes, each doubled
                let q8 = _mm512_cvtepi32_epi8(q);
                _mm_storeu_si128(xo.add(8 * c) as *mut __m128i, _mm_unpacklo_epi8(q8, q8));
                _mm_storeu_si128(xo.add(8 * c + 4) as *mut __m128i, _mm_unpackhi_epi8(q8, q8));
            }
            a.d[gr] = m / 127.0;
            a.s[gr] = _mm512_reduce_add_epi32(sum);
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,f16c")]
    pub(super) unsafe fn prep_group_m1(x: &[f32], suh: &[u8], gr: usize, a: &mut Act, write_x1: bool, write_x2: bool) {
        unsafe {
            assert!(x.len() >= 256 * (gr + 1) && suh.len() >= 512 * (gr + 1) && a.d.len() > gr && a.s.len() > gr);
            if write_x1 {
                assert!(a.x1.len() >= 256 * (gr + 1));
            }
            if write_x2 {
                assert!(a.x2.len() >= 128 * (gr + 1));
            }
            let (xp, sp) = (x.as_ptr().add(256 * gr), suh.as_ptr().add(512 * gr));
            let mut v = [[_mm512_setzero_ps(); 8]; 2];
            for (b, vb) in v.iter_mut().enumerate() {
                for (i, r) in vb.iter_mut().enumerate() {
                    let o = 128 * b + 16 * i;
                    *r = _mm512_mul_ps(_mm512_loadu_ps(xp.add(o)), _mm512_cvtph_ps(_mm256_loadu_si256(sp.add(2 * o) as *const __m256i)));
                }
                fwht128(vb);
            }
            let mut mx = _mm512_setzero_ps();
            for r in v.iter().flatten() {
                mx = _mm512_max_ps(mx, _mm512_abs_ps(*r));
            }
            let m = _mm512_reduce_max_ps(mx);
            let idv = _mm512_set1_ps(if m > 0.0 { 127.0 / m } else { 0.0 });
            let mut sum = _mm512_setzero_si512();
            let bcast0 = _mm512_set_epi32(
                0x0c0c_0c0c, 0x0808_0808, 0x0404_0404, 0x0000_0000,
                0x0c0c_0c0c, 0x0808_0808, 0x0404_0404, 0x0000_0000,
                0x0c0c_0c0c, 0x0808_0808, 0x0404_0404, 0x0000_0000,
                0x0c0c_0c0c, 0x0808_0808, 0x0404_0404, 0x0000_0000,
            );
            let x1o = a.x1.as_mut_ptr().add(256 * gr);
            let x2o = a.x2.as_mut_ptr().add(128 * gr);
            for (c, r) in v.iter().flatten().enumerate() {
                let q = _mm512_cvtps_epi32(_mm512_mul_ps(*r, idv));
                sum = _mm512_add_epi32(sum, q);
                if write_x1 {
                    let q1 = _mm512_shuffle_epi8(q, bcast0);
                    _mm512_storeu_si512(x1o.add(16 * c) as *mut __m512i, q1);
                }
                if write_x2 {
                    let q2 = _mm512_cvtepi32_epi16(q);
                    _mm256_storeu_si256(x2o.add(8 * c) as *mut __m256i, q2);
                }
            }
            a.d[gr] = m / 127.0;
            a.s[gr] = _mm512_reduce_add_epi32(sum);
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,f16c")]
    pub(super) unsafe fn post_block(y: &mut [f32], svh: &[u8], o: usize) {
        unsafe {
            assert!(y.len() >= 128 && svh.len() >= 2 * (o + 128));
            let mut v: [__m512; 8] = std::array::from_fn(|i| _mm512_loadu_ps(y.as_ptr().add(16 * i)));
            fwht128(&mut v);
            let sp = svh.as_ptr().add(2 * o);
            for (i, r) in v.iter().enumerate() {
                _mm512_storeu_ps(y.as_mut_ptr().add(16 * i), _mm512_mul_ps(*r, _mm512_cvtph_ps(_mm256_loadu_si256(sp.add(32 * i) as *const __m256i))));
            }
        }
    }
}

fn hend(k2: usize, t: usize) -> usize {
    if k2 % 2 == 1 { (t + 1) * (k2 / 2) + (t + 1) / 2 } else { (t + 1) * (k2 / 2) }
}

/// raw outputs of tile columns nb0..nb1 into out[(nb - nb0) * 16 ..]: per 256-group d (C_B acc - C_0 s)
pub fn gemv(m: &[u8], k2: usize, k: usize, n: usize, a: &Act, nb0: usize, nb1: usize, out: &mut [f32]) {
    gemv_groups(m, k2, k, n, a, nb0, nb1, out, 0, k / 256)
}

/// gemv over the input groups g0..g1 only, adding to out's partial sums when g0 > 0: gemv_groups(0..g) then
/// gemv_groups(g..k/256) equals gemv bit for bit (the f32 sums go through memory unchanged)
#[allow(clippy::too_many_arguments)]
pub fn gemv_groups(m: &[u8], k2: usize, k: usize, n: usize, a: &Act, nb0: usize, nb1: usize, out: &mut [f32], g0: usize, g1: usize) {
    assert!(g0 < g1 && g1 <= k / 256);
    match isa() {
        #[cfg(target_arch = "x86_64")]
        Isa::Vnni => unsafe { vnni::gemv(m, k2, k, n, a, nb0, nb1, out, g0, g1) },
        #[cfg(target_arch = "x86_64")]
        Isa::Vnni512 => unsafe { vnni512::gemv(m, k2, k, n, a, nb0, nb1, out, g0, g1) },
        #[cfg(target_arch = "x86_64")]
        Isa::Zmm => unsafe { zmm::gemv(m, k2, k, n, a, nb0, nb1, out, g0, g1) },
        #[cfg(target_arch = "x86_64")]
        Isa::ZmmV => unsafe { zmmv::gemv(m, k2, k, n, a, nb0, nb1, out, g0, g1) },
        _ => gemv_scalar_g(m, k2, k, n, a, nb0, nb1, out, g0, g1),
    }
}

/// gemv for several tokens on the same columns: outs[i] = gemv(acts[i]) bit for bit, each tile decoded once per up
/// to 8 tokens (SIMD; the scalar path, and LUMA_T16_MULTI=0, run gemv per token)
#[allow(clippy::too_many_arguments)]
pub fn gemv_multi(m: &[u8], k2: usize, k: usize, n: usize, acts: &[&Act], nb0: usize, nb1: usize, outs: &mut [&mut [f32]]) {
    gemv_multi_groups(m, k2, k, n, acts, nb0, nb1, outs, 0, k / 256)
}

/// gemv_multi over the input groups g0..g1 (see gemv_groups)
#[allow(clippy::too_many_arguments)]
pub fn gemv_multi_groups(m: &[u8], k2: usize, k: usize, n: usize, acts: &[&Act], nb0: usize, nb1: usize, outs: &mut [&mut [f32]], g0: usize, g1: usize) {
    assert!(g0 < g1 && g1 <= k / 256);
    if multi() {
        match isa() {
            #[cfg(target_arch = "x86_64")]
            Isa::Vnni => return unsafe { vnni::gemv_multi(m, k2, k, n, acts, nb0, nb1, outs, g0, g1) },
            #[cfg(target_arch = "x86_64")]
            Isa::Vnni512 => return unsafe { vnni512::gemv_multi(m, k2, k, n, acts, nb0, nb1, outs, g0, g1) },
            #[cfg(target_arch = "x86_64")]
            Isa::Zmm => return unsafe { zmm::gemv_multi(m, k2, k, n, acts, nb0, nb1, outs, g0, g1) },
            #[cfg(target_arch = "x86_64")]
            Isa::ZmmV => return unsafe { zmmv::gemv_multi(m, k2, k, n, acts, nb0, nb1, outs, g0, g1) },
            _ => {}
        }
    }
    for (a, o) in acts.iter().zip(outs.iter_mut()) {
        gemv_groups(m, k2, k, n, a, nb0, nb1, o, g0, g1);
    }
}

/// the same with the scalar decode (reference and fallback): bit for bit the SIMD kernels' result (the same exact
/// integer sums, the same fused epilogue per 256-group)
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
                        let p = t16::state(tile, k2, 16 * c + r).wrapping_mul(t16::MUL) & 0xFFFF;
                        let b = (p & 0xFF) + (p >> 8);
                        let q = (a.x4[8 * kb + r / 2] >> (16 * (r % 2))) as i8;
                        acc += b as i32 * q as i32;
                    }
                }
                // fused like the SIMD epilogue (fmsub, then fmadd), so the two agree bit for bit
                f = a.d[gr].mul_add(C_B.mul_add(acc as f32, -(C_0 * a.s[gr] as f32)), f);
            }
            out[(nb - nb0) * 16 + c] = f;
        }
    }
}

/// per K2: for each of the 4 views (lo cols 0-7, lo 8-15, hi 0-7, hi 8-15) and 128-bit half (4 columns): one or two
/// 16-byte loads (stream byte offsets, may be negative = wrap to the tile end) and their vpshufb masks
#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
struct Plan {
    src: [[[i32; 2]; 2]; 4],
    mask: [[[[i8; 16]; 2]; 2]; 4],
    nsrc: [[u8; 2]; 4],
    tb: i32,
}

#[cfg(target_arch = "x86_64")]
fn plan(k2: usize) -> Plan {
    let mut p = Plan { src: [[[0; 2]; 2]; 4], mask: [[[[-1; 16]; 2]; 2]; 4], nsrc: [[0; 2]; 4], tb: (16 * k2) as i32 };
    for v in 0..4 {
        for hh in 0..2 {
            let mut off = [0i32; 4];
            for (i, o) in off.iter_mut().enumerate() {
                let c = 8 * (v & 1) + 4 * hh + i;
                let e = (hend(k2, 16 * c + 15) / 8) as i32;
                *o = if v < 2 { e - 4 } else { e - 8 };
            }
            let one = off[3] + 4 - off[0] <= 16;
            p.nsrc[v][hh] = if one { 1 } else { 2 };
            for part in 0..p.nsrc[v][hh] as usize {
                let base = if one { off[0] } else { off[2 * part] };
                p.src[v][hh][part] = base;
                for i in 0..4 {
                    let mine = one || i / 2 == part;
                    for b in 0..4 {
                        p.mask[v][hh][part][4 * i + b] = if mine { (off[i] - base + 3 - b as i32) as i8 } else { -1 };
                    }
                }
            }
        }
    }
    p
}

#[cfg(target_arch = "x86_64")]
fn plans() -> &'static [Plan; 3] {
    static P: std::sync::OnceLock<[Plan; 3]> = std::sync::OnceLock::new();
    P.get_or_init(|| [plan(3), plan(4), plan(5)])
}

// window macros of the SIMD kernels (outside t16_kernels so their $-variables are their own); `dp` and `view` resolve
// at the expansion site
// Two windows per 32-bit lane: window j (the view H:L shifted right by o_j) in the low half, window j + 1 in the high
// half (the view shifted by o_j+1 - 16; a negative shift is L shifted left), joined by vpblendw; one vpmullw and one
// vpdpbusd for both. `lo o`: (L >> o) | (H << 32 - o); `hi o`: H >> o; `zero`: L; `left o`: L << o.
macro_rules! sh {
    ($l:ident, $h:ident, lo $o:literal) => {
        _mm256_or_si256(_mm256_srli_epi32::<$o>($l), _mm256_slli_epi32::<{ 32 - $o }>($h))
    };
    ($l:ident, $h:ident, hi $o:literal) => {
        _mm256_srli_epi32::<$o>($h)
    };
    ($l:ident, $h:ident, zero) => {
        $l
    };
    ($l:ident, $h:ident, left $o:literal) => {
        _mm256_slli_epi32::<$o>($l)
    };
}

macro_rules! tile {
    ($t:ident, $p:ident, $msk:ident, $x:ident, $kb:ident, $a0:ident, $a1:ident, $mul:ident; $($q:literal: ($ka:ident $($oa:literal)?, $kb2:ident $($ob:literal)?)),*) => {{
        let l0 = view($t, $p, &$msk, 0);
        let l1 = view($t, $p, &$msk, 1);
        let h0 = view($t, $p, &$msk, 2);
        let h1 = view($t, $p, &$msk, 3);
        $(
            let xq = _mm256_set1_epi32(*$x.get_unchecked(8 * $kb + $q));
            let w0 = _mm256_blend_epi16::<0b1010_1010>(sh!(l0, h0, $ka $($oa)?), sh!(l0, h0, $kb2 $($ob)?));
            let w1 = _mm256_blend_epi16::<0b1010_1010>(sh!(l1, h1, $ka $($oa)?), sh!(l1, h1, $kb2 $($ob)?));
            $a0 = dp($a0, _mm256_mullo_epi16(w0, $mul), xq);
            $a1 = dp($a1, _mm256_mullo_epi16(w1, $mul), xq);
        )*
    }};
}

// tile! for N tokens (gemv_n), one half of the tile (columns 0-7: views 0 and 2, 8-15: 1 and 3): each pair's product
// is decoded once and dotted with every token's pair word; for N > 4 gemv_n runs a group's 16 tiles per half, so the
// N accumulators, two views and the shift temporaries fit the 16 registers up to N = 8
macro_rules! tile_n {
    ($t:ident, $p:ident, $msk:ident, $x:ident, $kb:ident, $acc:ident, $vl:literal, $vh:literal, $mul:ident; $($q:literal: ($ka:ident $($oa:literal)?, $kb2:ident $($ob:literal)?)),*) => {{
        let l = view($t, $p, &$msk, $vl);
        let h = view($t, $p, &$msk, $vh);
        $(
            let pr = _mm256_mullo_epi16(_mm256_blend_epi16::<0b1010_1010>(sh!(l, h, $ka $($oa)?), sh!(l, h, $kb2 $($ob)?)), $mul);
            for i in 0..N {
                $acc[i] = dp($acc[i], pr, _mm256_set1_epi32(*$x[i].add(8 * $kb + $q)));
            }
        )*
    }};
}

// tile_n for N <= 4: both halves per tile, 2N accumulator chains (vpdpbusd's latency, 5 clocks, would bound fewer)
macro_rules! tile_n2 {
    ($t:ident, $p:ident, $msk:ident, $x:ident, $kb:ident, $a0:ident, $a1:ident, $mul:ident; $($q:literal: ($ka:ident $($oa:literal)?, $kb2:ident $($ob:literal)?)),*) => {{
        let l0 = view($t, $p, &$msk, 0);
        let l1 = view($t, $p, &$msk, 1);
        let h0 = view($t, $p, &$msk, 2);
        let h1 = view($t, $p, &$msk, 3);
        $(
            let p0 = _mm256_mullo_epi16(_mm256_blend_epi16::<0b1010_1010>(sh!(l0, h0, $ka $($oa)?), sh!(l0, h0, $kb2 $($ob)?)), $mul);
            let p1 = _mm256_mullo_epi16(_mm256_blend_epi16::<0b1010_1010>(sh!(l1, h1, $ka $($oa)?), sh!(l1, h1, $kb2 $($ob)?)), $mul);
            for i in 0..N {
                let xq = _mm256_set1_epi32(*$x[i].add(8 * $kb + $q));
                $a0[i] = dp($a0[i], p0, xq);
                $a1[i] = dp($a1[i], p1, xq);
            }
        )*
    }};
}

macro_rules! t16_kernels {
    ($m:ident, $feat:literal, |$s:ident, $a:ident, $b:ident| $dp:expr) => {
        #[cfg(target_arch = "x86_64")]
        mod $m {
            use super::*;
            use std::arch::x86_64::*;

            #[inline]
            #[target_feature(enable = $feat)]
            unsafe fn dp($s: __m256i, $a: __m256i, $b: __m256i) -> __m256i {
                $dp
            }

            /// 16 bytes of the tile's stream from byte s (negative: wraps to the tile end)
            #[inline]
            #[target_feature(enable = $feat)]
            unsafe fn load16w(t: *const u8, s: i32, tb: i32) -> __m128i {
                unsafe {
                    if s >= 0 {
                        return _mm_loadu_si128(t.add(s as usize) as *const __m128i);
                    }
                    let head = _mm_loadu_si128(t as *const __m128i);
                    let tail = _mm_loadu_si128(t.add((tb - 16) as usize) as *const __m128i);
                    match -s {
                        1 => _mm_alignr_epi8::<15>(head, tail),
                        2 => _mm_alignr_epi8::<14>(head, tail),
                        3 => _mm_alignr_epi8::<13>(head, tail),
                        4 => _mm_alignr_epi8::<12>(head, tail),
                        5 => _mm_alignr_epi8::<11>(head, tail),
                        6 => _mm_alignr_epi8::<10>(head, tail),
                        7 => _mm_alignr_epi8::<9>(head, tail),
                        8 => _mm_alignr_epi8::<8>(head, tail),
                        9 => _mm_alignr_epi8::<7>(head, tail),
                        10 => _mm_alignr_epi8::<6>(head, tail),
                        11 => _mm_alignr_epi8::<5>(head, tail),
                        12 => _mm_alignr_epi8::<4>(head, tail),
                        _ => head,
                    }
                }
            }

            #[inline]
            #[target_feature(enable = $feat)]
            pub(super) unsafe fn view(t: *const u8, p: &Plan, msk: &[[[__m128i; 2]; 2]; 4], v: usize) -> __m256i {
                unsafe {
                    let mut r = [_mm_setzero_si128(); 2];
                    for hh in 0..2 {
                        r[hh] = _mm_shuffle_epi8(load16w(t, p.src[v][hh][0], p.tb), msk[v][hh][0]);
                        if p.nsrc[v][hh] == 2 {
                            r[hh] = _mm_or_si128(r[hh], _mm_shuffle_epi8(load16w(t, p.src[v][hh][1], p.tb), msk[v][hh][1]));
                        }
                    }
                    _mm256_set_m128i(r[1], r[0])
                }
            }

            #[allow(clippy::too_many_arguments)]
            #[target_feature(enable = $feat)]
            pub(super) unsafe fn gemv(m: &[u8], k2: usize, k: usize, n: usize, a: &Act, nb0: usize, nb1: usize, out: &mut [f32], g0: usize, g1: usize) {
                unsafe {
                    assert!(m.len() >= t16::trellis_bytes(k2, k, n) + 16 && nb1 <= n / 16 && a.x4.len() >= k / 2 && out.len() >= 16 * (nb1 - nb0));
                    let p = &plans()[k2 - 3];
                    let mut msk = [[[_mm_setzero_si128(); 2]; 2]; 4];
                    for v in 0..4 {
                        for hh in 0..2 {
                            for q in 0..2 {
                                msk[v][hh][q] = _mm_loadu_si128(p.mask[v][hh][q].as_ptr() as *const __m128i);
                            }
                        }
                    }
                    let (kt, tb) = (k / 16, 16 * k2);
                    let mul = _mm256_set1_epi16(t16::MUL as i16);
                    let x = &a.x4[..];
                    for nb in nb0..nb1 {
                        let o = out.as_mut_ptr().add((nb - nb0) * 16);
                        let (mut f0, mut f1) = if g0 == 0 { (_mm256_setzero_ps(), _mm256_setzero_ps()) } else { (_mm256_loadu_ps(o), _mm256_loadu_ps(o.add(8))) };
                        let col = m.as_ptr().add(nb * kt * tb);
                        for gr in g0..g1 {
                            let (mut a0, mut a1) = (_mm256_setzero_si256(), _mm256_setzero_si256());
                            for kb in 16 * gr..16 * gr + 16 {
                                let t = col.add(kb * tb);
                                match k2 {
                                    // o_j = end(15) - end(j); pair q = windows 2q (shift o) and 2q + 1 (shift o' - 16)
                                    3 => tile!(t, p, msk, x, kb, a0, a1, mul; 0: (lo 23, lo 5), 1: (lo 20, lo 2), 2: (lo 17, left 1), 3: (lo 14, left 4), 4: (lo 11, left 7), 5: (lo 8, left 10), 6: (lo 5, left 13), 7: (lo 2, left 16)),
                                    4 => tile!(t, p, msk, x, kb, a0, a1, mul; 0: (lo 30, lo 12), 1: (lo 26, lo 8), 2: (lo 22, lo 4), 3: (lo 18, zero), 4: (lo 14, left 4), 5: (lo 10, left 8), 6: (lo 6, left 12), 7: (lo 2, left 16)),
                                    _ => tile!(t, p, msk, x, kb, a0, a1, mul; 0: (hi 6, lo 19), 1: (hi 1, lo 14), 2: (lo 28, lo 9), 3: (lo 23, lo 4), 4: (lo 18, left 1), 5: (lo 13, left 6), 6: (lo 8, left 11), 7: (lo 3, left 16)),
                                }
                            }
                            let d = _mm256_set1_ps(a.d[gr]);
                            let c0 = _mm256_set1_ps(C_0 * a.s[gr] as f32);
                            let cb = _mm256_set1_ps(C_B);
                            f0 = _mm256_fmadd_ps(d, _mm256_fmsub_ps(cb, _mm256_cvtepi32_ps(a0), c0), f0);
                            f1 = _mm256_fmadd_ps(d, _mm256_fmsub_ps(cb, _mm256_cvtepi32_ps(a1), c0), f1);
                        }
                        _mm256_storeu_ps(o, f0);
                        _mm256_storeu_ps(o.add(8), f1);
                    }
                }
            }

            /// gemv for N tokens at once: the same integer accumulators and epilogue per token, the decode shared
            #[inline]
            #[target_feature(enable = $feat)]
            #[allow(clippy::too_many_arguments)]
            unsafe fn gemv_n<const N: usize, const BOTH: bool>(m: &[u8], k2: usize, k: usize, acts: &[&Act], nb0: usize, nb1: usize, outs: &mut [&mut [f32]], g0: usize, g1: usize) {
                unsafe {
                    let p = &plans()[k2 - 3];
                    let mut msk = [[[_mm_setzero_si128(); 2]; 2]; 4];
                    for v in 0..4 {
                        for hh in 0..2 {
                            for q in 0..2 {
                                msk[v][hh][q] = _mm_loadu_si128(p.mask[v][hh][q].as_ptr() as *const __m128i);
                            }
                        }
                    }
                    let (kt, tb) = (k / 16, 16 * k2);
                    let mul = _mm256_set1_epi16(t16::MUL as i16);
                    let x: [*const i32; N] = std::array::from_fn(|i| acts[i].x4.as_ptr());
                    for nb in nb0..nb1 {
                        let (mut f0, mut f1) = ([_mm256_setzero_ps(); N], [_mm256_setzero_ps(); N]);
                        if g0 > 0 {
                            for i in 0..N {
                                let o = outs[i].as_ptr().add((nb - nb0) * 16);
                                (f0[i], f1[i]) = (_mm256_loadu_ps(o), _mm256_loadu_ps(o.add(8)));
                            }
                        }
                        let col = m.as_ptr().add(nb * kt * tb);
                        for gr in g0..g1 {
                            let (mut a0, mut a1) = ([_mm256_setzero_si256(); N], [_mm256_setzero_si256(); N]);
                            if BOTH {
                                for kb in 16 * gr..16 * gr + 16 {
                                    let t = col.add(kb * tb);
                                    match k2 {
                                        3 => tile_n2!(t, p, msk, x, kb, a0, a1, mul; 0: (lo 23, lo 5), 1: (lo 20, lo 2), 2: (lo 17, left 1), 3: (lo 14, left 4), 4: (lo 11, left 7), 5: (lo 8, left 10), 6: (lo 5, left 13), 7: (lo 2, left 16)),
                                        4 => tile_n2!(t, p, msk, x, kb, a0, a1, mul; 0: (lo 30, lo 12), 1: (lo 26, lo 8), 2: (lo 22, lo 4), 3: (lo 18, zero), 4: (lo 14, left 4), 5: (lo 10, left 8), 6: (lo 6, left 12), 7: (lo 2, left 16)),
                                        _ => tile_n2!(t, p, msk, x, kb, a0, a1, mul; 0: (hi 6, lo 19), 1: (hi 1, lo 14), 2: (lo 28, lo 9), 3: (lo 23, lo 4), 4: (lo 18, left 1), 5: (lo 13, left 6), 6: (lo 8, left 11), 7: (lo 3, left 16)),
                                    }
                                }
                            } else {
                                // columns 0-7 of the group's 16 tiles, then 8-15: N accumulators live, not 2N
                                for kb in 16 * gr..16 * gr + 16 {
                                    let t = col.add(kb * tb);
                                    match k2 {
                                        3 => tile_n!(t, p, msk, x, kb, a0, 0, 2, mul; 0: (lo 23, lo 5), 1: (lo 20, lo 2), 2: (lo 17, left 1), 3: (lo 14, left 4), 4: (lo 11, left 7), 5: (lo 8, left 10), 6: (lo 5, left 13), 7: (lo 2, left 16)),
                                        4 => tile_n!(t, p, msk, x, kb, a0, 0, 2, mul; 0: (lo 30, lo 12), 1: (lo 26, lo 8), 2: (lo 22, lo 4), 3: (lo 18, zero), 4: (lo 14, left 4), 5: (lo 10, left 8), 6: (lo 6, left 12), 7: (lo 2, left 16)),
                                        _ => tile_n!(t, p, msk, x, kb, a0, 0, 2, mul; 0: (hi 6, lo 19), 1: (hi 1, lo 14), 2: (lo 28, lo 9), 3: (lo 23, lo 4), 4: (lo 18, left 1), 5: (lo 13, left 6), 6: (lo 8, left 11), 7: (lo 3, left 16)),
                                    }
                                }
                                for kb in 16 * gr..16 * gr + 16 {
                                    let t = col.add(kb * tb);
                                    match k2 {
                                        3 => tile_n!(t, p, msk, x, kb, a1, 1, 3, mul; 0: (lo 23, lo 5), 1: (lo 20, lo 2), 2: (lo 17, left 1), 3: (lo 14, left 4), 4: (lo 11, left 7), 5: (lo 8, left 10), 6: (lo 5, left 13), 7: (lo 2, left 16)),
                                        4 => tile_n!(t, p, msk, x, kb, a1, 1, 3, mul; 0: (lo 30, lo 12), 1: (lo 26, lo 8), 2: (lo 22, lo 4), 3: (lo 18, zero), 4: (lo 14, left 4), 5: (lo 10, left 8), 6: (lo 6, left 12), 7: (lo 2, left 16)),
                                        _ => tile_n!(t, p, msk, x, kb, a1, 1, 3, mul; 0: (hi 6, lo 19), 1: (hi 1, lo 14), 2: (lo 28, lo 9), 3: (lo 23, lo 4), 4: (lo 18, left 1), 5: (lo 13, left 6), 6: (lo 8, left 11), 7: (lo 3, left 16)),
                                    }
                                }
                            }
                            let cb = _mm256_set1_ps(C_B);
                            for i in 0..N {
                                let d = _mm256_set1_ps(*acts[i].d.get_unchecked(gr));
                                let c0 = _mm256_set1_ps(C_0 * *acts[i].s.get_unchecked(gr) as f32);
                                f0[i] = _mm256_fmadd_ps(d, _mm256_fmsub_ps(cb, _mm256_cvtepi32_ps(a0[i]), c0), f0[i]);
                                f1[i] = _mm256_fmadd_ps(d, _mm256_fmsub_ps(cb, _mm256_cvtepi32_ps(a1[i]), c0), f1[i]);
                            }
                        }
                        for i in 0..N {
                            let o = outs[i].as_mut_ptr().add((nb - nb0) * 16);
                            _mm256_storeu_ps(o, f0[i]);
                            _mm256_storeu_ps(o.add(8), f1[i]);
                        }
                    }
                }
            }

            /// gemv of several tokens' activations against the same columns: chunks of up to 8 tokens per decode. Chunks
            /// of up to 4 tokens at K 1.5 and 2, 2 at K 2.5 (longer shifts, more temporaries) take both halves of a tile
            /// at once (2N accumulator chains), larger ones a group's tiles per half (N live accumulators, no spills):
            /// the faster of the two per (K, N) on Raptor Cove
            #[target_feature(enable = $feat)]
            #[allow(clippy::too_many_arguments)]
            pub(super) unsafe fn gemv_multi(m: &[u8], k2: usize, k: usize, n: usize, acts: &[&Act], nb0: usize, nb1: usize, outs: &mut [&mut [f32]], g0: usize, g1: usize) {
                unsafe {
                    assert!(m.len() >= t16::trellis_bytes(k2, k, n) + 16 && nb1 <= n / 16 && acts.len() == outs.len());
                    for (a, o) in acts.iter().zip(outs.iter()) {
                        assert!(a.x4.len() >= k / 2 && a.d.len() >= k / 256 && a.s.len() >= k / 256 && o.len() >= 16 * (nb1 - nb0));
                    }
                    let mut i = 0;
                    while i < acts.len() {
                        let (a, o) = (&acts[i..], &mut outs[i..]);
                        let both = |c: usize| c <= [4, 4, 2][k2 - 3];
                        i += match a.len() {
                            1 => { gemv(m, k2, k, n, a[0], nb0, nb1, o[0], g0, g1); 1 }
                            2 => { gemv_n::<2, true>(m, k2, k, a, nb0, nb1, o, g0, g1); 2 }
                            3 if both(3) => { gemv_n::<3, true>(m, k2, k, a, nb0, nb1, o, g0, g1); 3 }
                            3 => { gemv_n::<3, false>(m, k2, k, a, nb0, nb1, o, g0, g1); 3 }
                            4 if both(4) => { gemv_n::<4, true>(m, k2, k, a, nb0, nb1, o, g0, g1); 4 }
                            4 => { gemv_n::<4, false>(m, k2, k, a, nb0, nb1, o, g0, g1); 4 }
                            5 => { gemv_n::<5, false>(m, k2, k, a, nb0, nb1, o, g0, g1); 5 }
                            6 => { gemv_n::<6, false>(m, k2, k, a, nb0, nb1, o, g0, g1); 6 }
                            7 => { gemv_n::<7, false>(m, k2, k, a, nb0, nb1, o, g0, g1); 7 }
                            _ => { gemv_n::<8, false>(m, k2, k, a, nb0, nb1, o, g0, g1); 8 }
                        };
                    }
                }
            }
        }
    };
}

t16_kernels!(vnni, "avx2,avxvnni,fma,f16c,ssse3", |s, a, b| _mm256_dpbusd_avx_epi32(s, a, b));
t16_kernels!(vnni512, "avx2,avx512vnni,avx512vl,fma,f16c,ssse3", |s, a, b| _mm256_dpbusd_epi32(s, a, b));

// the 256-bit kernels' arithmetic on zmm: a tile's 16 columns in one register (views 0 | 1 and 2 | 3 side
// by side, so lanes 0-7 are columns 0-7 and lanes 8-15 columns 8-15, as the ymm kernels' two accumulators), one
// vpmullw per pair of windows for all 16 columns, one vpdpbusd per token; the same integer sums and epilogue per lane,
// so bit for bit the other kernels' result. Shift macro as sh! (the 512-bit shifts take u32 counts).
macro_rules! sh5 {
    ($l:ident, $h:ident, lo $o:literal) => {
        _mm512_or_si512(_mm512_srli_epi32::<$o>($l), _mm512_slli_epi32::<{ 32 - $o }>($h))
    };
    ($l:ident, $h:ident, hi $o:literal) => {
        _mm512_srli_epi32::<$o>($h)
    };
    ($l:ident, $h:ident, zero) => {
        $l
    };
    ($l:ident, $h:ident, left $o:literal) => {
        _mm512_slli_epi32::<$o>($l)
    };
}

macro_rules! tile5 {
    ($t:ident, $p:ident, $msk:ident, $x:ident, $kb:ident, $acc:ident, $mul:ident; $($q:literal: ($ka:ident $($oa:literal)?, $kb2:ident $($ob:literal)?)),*) => {{
        let l = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(view($t, $p, &$msk, 0)), view($t, $p, &$msk, 1));
        let h = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(view($t, $p, &$msk, 2)), view($t, $p, &$msk, 3));
        $(
            let pr = _mm512_mullo_epi16(_mm512_mask_blend_epi16(0xAAAA_AAAA, sh5!(l, h, $ka $($oa)?), sh5!(l, h, $kb2 $($ob)?)), $mul);
            // even / odd window pairs into two accumulator chains (exact integer sums, added before the
            // epilogue): half the dependent vpdpbusd latency per tile
            for i in 0..N {
                if $q % 2 == 0 {
                    $acc[i] = _mm512_dpbusd_epi32($acc[i], pr, _mm512_set1_epi32(*$x[i].add(8 * $kb + $q)));
                } else {
                    $acc[N + i] = _mm512_dpbusd_epi32($acc[N + i], pr, _mm512_set1_epi32(*$x[i].add(8 * $kb + $q)));
                }
            }
        )*
    }};
}

#[cfg(target_arch = "x86_64")]
mod zmm {
    use super::vnni512::view;
    use super::*;
    use std::arch::x86_64::*;

    /// gemv for N <= 8 tokens: per 256-group N integer accumulators of 16 columns, the tile decoded once
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vnni,avx512vl,avx2,fma,f16c,ssse3")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn gemv_n<const N: usize>(m: &[u8], k2: usize, k: usize, acts: &[&Act], nb0: usize, nb1: usize, outs: &mut [&mut [f32]], g0: usize, g1: usize) {
        unsafe {
            let p = &plans()[k2 - 3];
            let mut msk = [[[_mm_setzero_si128(); 2]; 2]; 4];
            for v in 0..4 {
                for hh in 0..2 {
                    for q in 0..2 {
                        msk[v][hh][q] = _mm_loadu_si128(p.mask[v][hh][q].as_ptr() as *const __m128i);
                    }
                }
            }
            let (kt, tb) = (k / 16, 16 * k2);
            let mul = _mm512_set1_epi16(t16::MUL as i16);
            let x: [*const i32; N] = std::array::from_fn(|i| acts[i].x4.as_ptr());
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
                    // [0..N) even window pairs, [N..2N) odd (tile5)
                    let mut acc = [_mm512_setzero_si512(); 16];
                    for kb in 16 * gr..16 * gr + 16 {
                        let t = col.add(kb * tb);
                        match k2 {
                            3 => tile5!(t, p, msk, x, kb, acc, mul; 0: (lo 23, lo 5), 1: (lo 20, lo 2), 2: (lo 17, left 1), 3: (lo 14, left 4), 4: (lo 11, left 7), 5: (lo 8, left 10), 6: (lo 5, left 13), 7: (lo 2, left 16)),
                            4 => tile5!(t, p, msk, x, kb, acc, mul; 0: (lo 30, lo 12), 1: (lo 26, lo 8), 2: (lo 22, lo 4), 3: (lo 18, zero), 4: (lo 14, left 4), 5: (lo 10, left 8), 6: (lo 6, left 12), 7: (lo 2, left 16)),
                            _ => tile5!(t, p, msk, x, kb, acc, mul; 0: (hi 6, lo 19), 1: (hi 1, lo 14), 2: (lo 28, lo 9), 3: (lo 23, lo 4), 4: (lo 18, left 1), 5: (lo 13, left 6), 6: (lo 8, left 11), 7: (lo 3, left 16)),
                        }
                    }
                    for i in 0..N {
                        acc[i] = _mm512_add_epi32(acc[i], acc[N + i]);
                    }
                    for i in 0..N {
                        let d = _mm512_set1_ps(*acts[i].d.get_unchecked(gr));
                        let c0 = _mm512_set1_ps(C_0 * *acts[i].s.get_unchecked(gr) as f32);
                        f[i] = _mm512_fmadd_ps(d, _mm512_fmsub_ps(cb, _mm512_cvtepi32_ps(acc[i]), c0), f[i]);
                    }
                }
                for i in 0..N {
                    _mm512_storeu_ps(outs[i].as_mut_ptr().add((nb - nb0) * 16), f[i]);
                }
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vnni,avx512vl,avx2,fma,f16c,ssse3")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn gemv(m: &[u8], k2: usize, k: usize, n: usize, a: &Act, nb0: usize, nb1: usize, out: &mut [f32], g0: usize, g1: usize) {
        unsafe {
            assert!(m.len() >= t16::trellis_bytes(k2, k, n) + 16 && nb1 <= n / 16 && a.x4.len() >= k / 2 && out.len() >= 16 * (nb1 - nb0));
            gemv_n::<1>(m, k2, k, &[a], nb0, nb1, &mut [out], g0, g1)
        }
    }

    /// chunks of up to 8 tokens per decode of a tile
    #[target_feature(enable = "avx512f,avx512bw,avx512vnni,avx512vl,avx2,fma,f16c,ssse3")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn gemv_multi(m: &[u8], k2: usize, k: usize, n: usize, acts: &[&Act], nb0: usize, nb1: usize, outs: &mut [&mut [f32]], g0: usize, g1: usize) {
        unsafe {
            assert!(m.len() >= t16::trellis_bytes(k2, k, n) + 16 && nb1 <= n / 16 && acts.len() == outs.len());
            for (a, o) in acts.iter().zip(outs.iter()) {
                assert!(a.x4.len() >= k / 2 && a.d.len() >= k / 256 && a.s.len() >= k / 256 && o.len() >= 16 * (nb1 - nb0));
            }
            let mut i = 0;
            while i < acts.len() {
                let (a, o) = (&acts[i..], &mut outs[i..]);
                i += match a.len() {
                    1 => { gemv_n::<1>(m, k2, k, a, nb0, nb1, o, g0, g1); 1 }
                    2 => { gemv_n::<2>(m, k2, k, a, nb0, nb1, o, g0, g1); 2 }
                    3 => { gemv_n::<3>(m, k2, k, a, nb0, nb1, o, g0, g1); 3 }
                    4 => { gemv_n::<4>(m, k2, k, a, nb0, nb1, o, g0, g1); 4 }
                    5 => { gemv_n::<5>(m, k2, k, a, nb0, nb1, o, g0, g1); 5 }
                    6 => { gemv_n::<6>(m, k2, k, a, nb0, nb1, o, g0, g1); 6 }
                    7 => { gemv_n::<7>(m, k2, k, a, nb0, nb1, o, g0, g1); 7 }
                    _ => { gemv_n::<8>(m, k2, k, a, nb0, nb1, o, g0, g1); 8 }
                };
            }
        }
    }
}

// the zmm kernel on AVX-512 VBMI. Every column of a tile is exactly k2 bytes of its stream, so a window
// pair's bit offsets inside its column depend only on (k2, pair): pair q's two windows lie in the 4 stream bytes
// ending at byte E_q of the column (E_q = ceil(end(2q + 1) / 8)), as the big-endian dword D: window 2q is D >> s_lo,
// window 2q + 1 is D >> s_hi, s_lo = 8 E_q - end(2q) <= 10, s_hi = 8 E_q - end(2q + 1) <= 7. One vpermb (k2 = 5:
// vpermi2b over the 80-byte tile) gathers D for all 16 columns from the tile in a register (pairs with the same E_q
// share it: k2 gathers per tile), then (D >> s_lo, D << 16 - s_hi) word-blended, vpmullw and vpdpbusd as tile5!. The
// same windows, integer sums and epilogue: bit for bit the other kernels' result. At one token four accumulator
// chains (pair mod 4: vpdpbusd's latency would bound two), else two per token.
macro_rules! tilev {
    ($d:ident, $x:ident, $kb:ident, $acc:ident, $mul:ident; $($q:literal: ($e:literal, $slo:literal, $shl:literal)),*) => {{
        $(
            let w = $d[$e - 1];
            let pr = _mm512_mullo_epi16(_mm512_mask_blend_epi16(0xAAAA_AAAA, _mm512_srli_epi32::<$slo>(w), _mm512_slli_epi32::<$shl>(w)), $mul);
            for i in 0..N {
                let c = if N == 1 { $q % 4 } else { ($q % 2) * N + i };
                $acc[c] = _mm512_dpbusd_epi32($acc[c], pr, _mm512_set1_epi32(*$x[i].add(8 * $kb + $q)));
            }
        )*
    }};
}

#[cfg(target_arch = "x86_64")]
mod zmmv {
    use super::*;
    use std::arch::x86_64::*;

    /// vpermb indices per k2 and end byte E (1..=k2): lane c's dword bytes b = 0..4 (low first) are the column's stream
    /// bytes c k2 + E - 1 - b, mod the tile (column 0's first pairs reach back into the tile end)
    static IDX: std::sync::LazyLock<[[[u8; 64]; 5]; 3]> = std::sync::LazyLock::new(|| {
        std::array::from_fn(|j| {
            let (k2, tb) = (j + 3, 16 * (j + 3));
            let mut v = [[0u8; 64]; 5];
            for e in 1..=k2 {
                for c in 0..16 {
                    for b in 0..4 {
                        v[e - 1][4 * c + b] = ((c * k2 + tb + e - 1 - b) % tb) as u8;
                    }
                }
            }
            v
        })
    });

    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vnni,avx512vl,avx2,fma,f16c")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn gemv_n<const N: usize, const K2: usize>(m: &[u8], k: usize, acts: &[&Act], nb0: usize, nb1: usize, outs: &mut [&mut [f32]], g0: usize, g1: usize) {
        unsafe {
            let ix = &IDX[K2 - 3];
            let iv: [__m512i; 5] = std::array::from_fn(|e| _mm512_loadu_si512(ix[e].as_ptr() as *const __m512i));
            let (kt, tb) = (k / 16, 16 * K2);
            let mul = _mm512_set1_epi16(t16::MUL as i16);
            let x: [*const i32; N] = std::array::from_fn(|i| acts[i].x4.as_ptr());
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
                    let mut acc = [_mm512_setzero_si512(); 16];
                    for kb in 16 * gr..16 * gr + 16 {
                        let t = col.add(kb * tb);
                        // the tile (k2 = 3: 48 bytes and 16 past it, inside the matrix's 16-byte tail guard)
                        let lo = _mm512_loadu_si512(t as *const __m512i);
                        let mut d = [_mm512_setzero_si512(); 5];
                        if K2 == 5 {
                            let hi = _mm512_zextsi128_si512(_mm_loadu_si128(t.add(64) as *const __m128i));
                            for e in 0..5 {
                                d[e] = _mm512_permutex2var_epi8(lo, iv[e], hi);
                            }
                        } else {
                            for e in 0..K2 {
                                d[e] = _mm512_permutexvar_epi8(iv[e], lo);
                            }
                        }
                        match K2 {
                            // q: (E_q, s_lo, 16 - s_hi)
                            3 => tilev!(d, x, kb, acc, mul; 0: (1, 7, 11), 1: (1, 4, 14), 2: (2, 9, 9), 3: (2, 6, 12), 4: (2, 3, 15), 5: (3, 8, 10), 6: (3, 5, 13), 7: (3, 2, 16)),
                            4 => tilev!(d, x, kb, acc, mul; 0: (1, 6, 12), 1: (1, 2, 16), 2: (2, 6, 12), 3: (2, 2, 16), 4: (3, 6, 12), 5: (3, 2, 16), 6: (4, 6, 12), 7: (4, 2, 16)),
                            _ => tilev!(d, x, kb, acc, mul; 0: (1, 6, 13), 1: (2, 9, 10), 2: (2, 4, 15), 3: (3, 7, 12), 4: (4, 10, 9), 5: (4, 5, 14), 6: (5, 8, 11), 7: (5, 3, 16)),
                        }
                    }
                    for i in 0..N {
                        let s = if N == 1 {
                            _mm512_add_epi32(_mm512_add_epi32(acc[0], acc[1]), _mm512_add_epi32(acc[2], acc[3]))
                        } else {
                            _mm512_add_epi32(acc[i], acc[N + i])
                        };
                        let dd = _mm512_set1_ps(*acts[i].d.get_unchecked(gr));
                        let c0 = _mm512_set1_ps(C_0 * *acts[i].s.get_unchecked(gr) as f32);
                        f[i] = _mm512_fmadd_ps(dd, _mm512_fmsub_ps(cb, _mm512_cvtepi32_ps(s), c0), f[i]);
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
                _ => gemv_n::<N, 5>(m, k, acts, nb0, nb1, outs, g0, g1),
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vnni,avx512vl,avx2,fma,f16c")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn gemv(m: &[u8], k2: usize, k: usize, n: usize, a: &Act, nb0: usize, nb1: usize, out: &mut [f32], g0: usize, g1: usize) {
        unsafe {
            assert!((3..=5).contains(&k2) && m.len() >= t16::trellis_bytes(k2, k, n) + 16 && nb1 <= n / 16 && a.x4.len() >= k / 2 && out.len() >= 16 * (nb1 - nb0));
            gemv_nk::<1>(m, k2, k, &[a], nb0, nb1, &mut [out], g0, g1)
        }
    }

    /// chunks of up to 8 tokens per decode of a tile
    #[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vnni,avx512vl,avx2,fma,f16c")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn gemv_multi(m: &[u8], k2: usize, k: usize, n: usize, acts: &[&Act], nb0: usize, nb1: usize, outs: &mut [&mut [f32]], g0: usize, g1: usize) {
        unsafe {
            assert!((3..=5).contains(&k2) && m.len() >= t16::trellis_bytes(k2, k, n) + 16 && nb1 <= n / 16 && acts.len() == outs.len());
            for (a, o) in acts.iter().zip(outs.iter()) {
                assert!(a.x4.len() >= k / 2 && a.d.len() >= k / 256 && a.s.len() >= k / 256 && o.len() >= 16 * (nb1 - nb0));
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

    fn rng(s: &mut u64) -> u64 {
        *s ^= *s << 13;
        *s ^= *s >> 7;
        *s ^= *s << 17;
        *s
    }

    /// gemv_multi for 1..=17 tokens (chunks of 8 and every remainder) equals gemv per token bit for bit, on every K, also
    /// in two group ranges
    #[test]
    fn multi_matches_per_token() {
        let mut seed = 0x51d7_348f_00c4_2b77u64;
        for (k2, k, n) in [(3usize, 512usize, 256usize), (4, 768, 128), (5, 256, 384)] {
            let ty = t16::ty_for_k2(k2).unwrap();
            let m: Vec<u8> = (0..t16::matrix_bytes(ty, k, n)).map(|_| rng(&mut seed) as u8).collect();
            let (suh, _) = scales(&m, k2, k, n);
            let acts: Vec<Act> = (0..17)
                .map(|_| {
                    let x: Vec<f32> = (0..k).map(|_| (rng(&mut seed) % 2001) as f32 / 1000.0 - 1.0).collect();
                    let mut a = Act::default();
                    prep(&x, suh, k, &mut a);
                    a
                })
                .collect();
            for nt in 1..=17 {
                for (nb0, nb1) in [(0, n / 16), (1, 4)] {
                    let want: Vec<Vec<f32>> = (0..nt)
                        .map(|i| {
                            let mut y = vec![0f32; 16 * (nb1 - nb0)];
                            gemv(&m, k2, k, n, &acts[i], nb0, nb1, &mut y);
                            y
                        })
                        .collect();
                    let mut got = vec![vec![0f32; 16 * (nb1 - nb0)]; nt];
                    let ar: Vec<&Act> = acts[..nt].iter().collect();
                    let mut or: Vec<&mut [f32]> = got.iter_mut().map(|v| &mut v[..]).collect();
                    gemv_multi(&m, k2, k, n, &ar, nb0, nb1, &mut or);
                    for i in 0..nt {
                        assert!(want[i].iter().zip(&got[i]).all(|(a, b)| a.to_bits() == b.to_bits()), "k2 {k2} nt {nt} token {i} cols {nb0}..{nb1}");
                    }
                    // the same in two group ranges (the pipelined down phase), every split point
                    for g in 1..k / 256 {
                        let mut got = vec![vec![0f32; 16 * (nb1 - nb0)]; nt];
                        let mut or: Vec<&mut [f32]> = got.iter_mut().map(|v| &mut v[..]).collect();
                        gemv_multi_groups(&m, k2, k, n, &ar, nb0, nb1, &mut or, 0, g);
                        gemv_multi_groups(&m, k2, k, n, &ar, nb0, nb1, &mut or, g, k / 256);
                        for i in 0..nt {
                            assert!(want[i].iter().zip(&got[i]).all(|(a, b)| a.to_bits() == b.to_bits()), "k2 {k2} nt {nt} token {i} split {g}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn simd_matches_scalar_and_reference() {
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        for (k2, k, n) in [(3usize, 512usize, 256usize), (4, 768, 128), (5, 256, 384)] {
            let ty = t16::ty_for_k2(k2).unwrap();
            let mut m: Vec<u8> = (0..t16::matrix_bytes(ty, k, n)).map(|_| rng(&mut seed) as u8).collect();
            let tb = t16::trellis_bytes(k2, k, n);
            for c in m[tb..].chunks_exact_mut(2) {
                let v = 0.02 * (0.5 + (rng(&mut seed) % 1000) as f32 / 1000.0) * if rng(&mut seed) % 2 == 0 { 1.0 } else { -1.0 };
                c.copy_from_slice(&f16::from_f32(v).to_le_bytes());
            }
            let x: Vec<f32> = (0..k).map(|_| (rng(&mut seed) % 2001) as f32 / 1000.0 - 1.0).collect();
            let (suh, svh) = scales(&m, k2, k, n);
            let mut a = Act::default();
            prep(&x, suh, k, &mut a);
            let (mut ys, mut yv) = (vec![0f32; n], vec![0f32; n]);
            gemv_scalar(&m, k2, k, n, &a, 0, n / 16, &mut ys);
            gemv(&m, k2, k, n, &a, 0, n / 16, &mut yv);
            assert!(ys.iter().zip(&yv).all(|(a, b)| a.to_bits() == b.to_bits()), "k2 {k2}: SIMD vs scalar ({:?})", isa());
            for o in (0..n).step_by(128) {
                post_block(&mut yv[o..], svh, o);
            }
            let want = t16::forward(&m, ty, k, n, &x);
            let wr = (want.iter().map(|v| v * v).sum::<f32>() / n as f32).sqrt();
            let er = (want.iter().zip(&yv).map(|(a, b)| (a - b).powi(2)).sum::<f32>() / n as f32).sqrt() / wr;
            println!("k2 {k2}: SIMD = scalar bit for bit; vs f32 reference rms {er:.2e} (int8 activations), {:?}", isa());
            assert!(er < 0.02, "k2 {k2}: vs reference {er}");
        }
    }

    /// every SIMD variant the CPU has (vnni, vnni512, zmm, zmmv), gemv_multi over 1..=9 tokens, whole and
    /// split into two group ranges, bit for bit the scalar decode, whatever isa() picked
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn every_isa_matches_scalar() {
        let mut seed = 0x1234_5678_9abc_def1u64;
        let has = |f: &str| match f {
            "vnni" => is_x86_feature_detected!("avxvnni") && is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma"),
            "vnni512" => is_x86_feature_detected!("avx512vnni") && is_x86_feature_detected!("avx512vl") && is_x86_feature_detected!("fma"),
            "zmmv" => is_x86_feature_detected!("avx512vnni") && is_x86_feature_detected!("avx512vl") && is_x86_feature_detected!("avx512bw") && is_x86_feature_detected!("avx512vbmi") && is_x86_feature_detected!("fma"),
            _ => is_x86_feature_detected!("avx512vnni") && is_x86_feature_detected!("avx512vl") && is_x86_feature_detected!("avx512bw") && is_x86_feature_detected!("fma"),
        };
        let run = |f: &str, m: &[u8], k2: usize, k: usize, n: usize, ar: &[&Act], or: &mut [&mut [f32]], g0: usize, g1: usize| unsafe {
            match f {
                "vnni" => vnni::gemv_multi(m, k2, k, n, ar, 0, n / 16, or, g0, g1),
                "vnni512" => vnni512::gemv_multi(m, k2, k, n, ar, 0, n / 16, or, g0, g1),
                "zmmv" => zmmv::gemv_multi(m, k2, k, n, ar, 0, n / 16, or, g0, g1),
                _ => zmm::gemv_multi(m, k2, k, n, ar, 0, n / 16, or, g0, g1),
            }
        };
        for (k2, k, n) in [(3usize, 512usize, 256usize), (4, 768, 128), (5, 256, 384)] {
            let ty = t16::ty_for_k2(k2).unwrap();
            let m: Vec<u8> = (0..t16::matrix_bytes(ty, k, n)).map(|_| rng(&mut seed) as u8).collect();
            let (suh, _) = scales(&m, k2, k, n);
            let acts: Vec<Act> = (0..9)
                .map(|_| {
                    let x: Vec<f32> = (0..k).map(|_| (rng(&mut seed) % 2001) as f32 / 1000.0 - 1.0).collect();
                    let mut a = Act::default();
                    prep(&x, suh, k, &mut a);
                    a
                })
                .collect();
            let want: Vec<Vec<f32>> = acts
                .iter()
                .map(|a| {
                    let mut y = vec![0f32; n];
                    gemv_scalar(&m, k2, k, n, a, 0, n / 16, &mut y);
                    y
                })
                .collect();
            for f in ["vnni", "vnni512", "zmm", "zmmv"].into_iter().filter(|f| has(f)) {
                for nt in 1..=9 {
                    let ar: Vec<&Act> = acts[..nt].iter().collect();
                    let splits: Vec<usize> = (0..k / 256).collect();
                    for &g in &splits {
                        let mut got = vec![vec![0f32; n]; nt];
                        let mut or: Vec<&mut [f32]> = got.iter_mut().map(|v| &mut v[..]).collect();
                        if g == 0 {
                            run(f, &m, k2, k, n, &ar, &mut or, 0, k / 256);
                        } else {
                            run(f, &m, k2, k, n, &ar, &mut or, 0, g);
                            run(f, &m, k2, k, n, &ar, &mut or, g, k / 256);
                        }
                        for i in 0..nt {
                            assert!(want[i].iter().zip(&got[i]).all(|(a, b)| a.to_bits() == b.to_bits()), "{f} k2 {k2} nt {nt} split {g} token {i}");
                        }
                    }
                }
            }
        }
    }

    /// the AVX-512 prep_group / post_block equal the scalar ones bit for bit, over magnitudes from 1e-3 to
    /// 1e4 and a zero group
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn prep_vectors_match_scalar() {
        let has = is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw") && is_x86_feature_detected!("avx512vl") && is_x86_feature_detected!("f16c");
        if !has {
            return;
        }
        let mut seed = 0x0bad_5eed_1234_5678u64;
        let k = 1024;
        let same = |p: &[f32], q: &[f32]| p.iter().zip(q).all(|(a, b)| a.to_bits() == b.to_bits());
        for round in 0..200 {
            let scale = [1e-3f32, 1.0, 37.0, 1e4][round % 4];
            let mut x: Vec<f32> = (0..k).map(|_| ((rng(&mut seed) % 20001) as f32 / 10000.0 - 1.0) * scale).collect();
            if round == 7 {
                x[256..512].fill(0.0);
            }
            let suh: Vec<u8> = (0..k).flat_map(|_| f16::from_f32((rng(&mut seed) % 2001) as f32 / 1000.0 - 1.0).to_le_bytes()).collect();
            let mut a = Act { x4: vec![0; k / 2], x1: vec![], x2: vec![], d: vec![0.0; k / 256], s: vec![0; k / 256] };
            let mut b = a.clone();
            for gr in 0..k / 256 {
                prep_group_scalar(&x, &suh, gr, &mut a);
                unsafe { vz::prep_group(&x, &suh, gr, &mut b) };
            }
            assert!(a.x4 == b.x4 && a.s == b.s && same(&a.d, &b.d), "prep round {round}");
            let o = 128 * (round % (k / 128));
            let (mut y1, mut y2) = (x[o..o + 128].to_vec(), x[o..o + 128].to_vec());
            post_block_scalar(&mut y1, &suh, o);
            unsafe { vz::post_block(&mut y2, &suh, o) };
            assert!(same(&y1, &y2), "post round {round}");
        }
    }
}
