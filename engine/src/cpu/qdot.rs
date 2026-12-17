//! CPU expert matvec: int8 activations (256-blocks) x GGUF weight rows, AVX2 + AVX-VNNI.
//! Rows are read once and used for up to 8 token vectors (verify batches).
//!
//! Per-format activation layouts (built once per token, so weights need no shuffles):
//!   Q2_0  : per 128 (two blocks) byte 32k + 16j + m = q[64j + 4m + k], so bit-plane k of the
//!           two blocks' qs (loaded as one ymm) lines up with plane k of the activations
//!   PTQ1_0: per 128-block 160 bytes, plane n (32 bytes) = q at the weights of trit n of block bytes 0..32
//!           (bytes 26..32 and the 5th trit of qh are zero slots)
//!   Q2_K, Q3_K, Q8_0, IQ*: natural order
//! The offset formats (code - 1, trit - 1, Q3_K's -4) get the subtrahend from per-dword sums (`q2n`, `t1n`,
//! stored negated so they seed the accumulator) or per-16 sums (`s16`).

use crate::formats::dequant_row;
use crate::gguf::GType;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

pub const QK: usize = 256;
/// tokens per kernel pass (larger batches are split)
pub const MAX_T: usize = 8;

const fn q2_idx() -> [u8; 128] {
    let mut t = [0u8; 128];
    let mut k = 0;
    while k < 4 {
        let mut j = 0;
        while j < 2 {
            let mut m = 0;
            while m < 16 {
                t[32 * k + 16 * j + m] = (64 * j + 4 * m + k) as u8;
                m += 1;
            }
            j += 1;
        }
        k += 1;
    }
    t
}
const fn t1_idx() -> [u8; 160] {
    let mut t = [255u8; 160];
    let mut n = 0;
    while n < 5 {
        let mut j = 0;
        while j < 32 {
            t[32 * n + j] = if j < 16 {
                (16 * n + j) as u8
            } else if j < 24 {
                (80 + 8 * n + j - 16) as u8
            } else if j < 26 && n < 4 {
                (120 + 2 * n + j - 24) as u8
            } else {
                255
            };
            j += 1;
        }
        n += 1;
    }
    t
}
static Q2_IDX: [u8; 128] = q2_idx();
static T1_IDX: [u8; 160] = t1_idx();

const L_Q2: u8 = 1;
const L_T1: u8 = 2;

fn grow<V: Default + Clone>(v: &mut Vec<V>, len: usize) {
    if v.len() < len {
        v.resize(len, V::default())
    }
}

fn layout_bit(t: GType) -> u8 {
    match t {
        GType::Q2_0 => L_Q2,
        GType::Ptq1_0 => L_T1,
        GType::Q2K | GType::Q3K | GType::Q4K | GType::Q5K | GType::Q6K | GType::Q8_0 | GType::Mxfp4 | GType::Iq2Xxs | GType::Iq2Xs | GType::Iq3Xxs | GType::Iq2S | GType::Iq1S | GType::Iq1M | GType::Iq4Nl | GType::Iq4Xs => 0,
        _ => panic!("{t:?}: no CPU kernel"),
    }
}

/// T quantized activation vectors of n (a multiple of 64). Buffers are reused across `reset`s. [qwen4exp] n % 256 != 0
/// (qwen4exp's expert width 640): each vector is stored padded to np = n rounded up to 256, its last 256-block
/// quantized from the real values and zeros (so kernels whose weight blocks end at n never read the padding).
#[derive(Default)]
pub struct QAct {
    pub t: usize,
    pub n: usize,
    layouts: u8,
    d: Vec<f32>,   // [t][n/256]
    q: Vec<i8>,    // [t][n]
    s16: Vec<i16>, // [t][n/16]
    q2: Vec<i8>,   // [t][n]
    q2n: Vec<i32>, // [t][n/128][8]
    t1: Vec<i8>,   // [t][n/128*160]
    t1n: Vec<i32>, // [t][n/128][8]
}

/// Raw view of a QAct's buffers so several threads can quantize disjoint blocks.
#[derive(Clone, Copy)]
pub struct QActRaw {
    n: usize,
    layouts: u8,
    d: *mut f32,
    q: *mut i8,
    s16: *mut i16,
    q2: *mut i8,
    q2n: *mut i32,
    t1: *mut i8,
    t1n: *mut i32,
}
unsafe impl Send for QActRaw {}
unsafe impl Sync for QActRaw {}

impl QAct {
    pub fn new(x: &[f32], t: usize, n: usize, tys: &[GType]) -> QAct {
        let mut a = QAct::default();
        a.reset(t, n, tys);
        a.quantize(x);
        a
    }

    /// Size for t vectors of n with the layouts the weight types `tys` need.
    pub fn reset(&mut self, t: usize, n: usize, tys: &[GType]) {
        assert!(n % 64 == 0, "activation length {n} is not a multiple of 64");
        self.t = t;
        self.n = n;
        let np = self.np();
        self.layouts = tys.iter().fold(0, |a, &ty| a | layout_bit(ty));
        grow(&mut self.d, t * np / QK);
        grow(&mut self.q, t * np);
        grow(&mut self.s16, t * np / 16);
        if self.layouts & L_Q2 != 0 {
            grow(&mut self.q2, t * np);
            grow(&mut self.q2n, t * np / 16);
        }
        if self.layouts & L_T1 != 0 {
            grow(&mut self.t1, t * np / 128 * 160);
            grow(&mut self.t1n, t * np / 16);
        }
    }

    /// the per-vector stride: n rounded up to whole 256-blocks
    pub fn np(&self) -> usize {
        self.n.next_multiple_of(QK)
    }

    pub fn has(&self, ty: GType) -> bool {
        let b = layout_bit(ty);
        self.layouts & b == b
    }

    /// x: [t][n]
    pub fn quantize(&mut self, x: &[f32]) {
        assert_eq!(x.len(), self.t * self.n);
        let r = self.raw();
        for tok in 0..self.t {
            for b in 0..self.np() / QK {
                let x = &x[tok * self.n..][..self.n];
                unsafe { r.quantize_block(tok, b, &x[b * QK..(b * QK + QK).min(self.n)]) };
            }
        }
    }

    pub fn raw(&mut self) -> QActRaw {
        QActRaw {
            n: self.np(),
            layouts: self.layouts,
            d: self.d.as_mut_ptr(),
            q: self.q.as_mut_ptr(),
            s16: self.s16.as_mut_ptr(),
            q2: self.q2.as_mut_ptr(),
            q2n: self.q2n.as_mut_ptr(),
            t1: self.t1.as_mut_ptr(),
            t1n: self.t1n.as_mut_ptr(),
        }
    }

    pub fn scale(&self, tok: usize, blk: usize) -> f32 {
        self.d[tok * self.np() / QK + blk]
    }
    pub fn qs(&self, tok: usize) -> &[i8] {
        &self.q[tok * self.np()..][..self.n]
    }
    /// Dequantized vector (q * d).
    pub fn dequant(&self, tok: usize) -> Vec<f32> {
        self.qs(tok)
            .iter()
            .enumerate()
            .map(|(i, &q)| q as f32 * self.scale(tok, i / QK))
            .collect()
    }

    fn tok(&self, tok: usize, ty: GType) -> Tok {
        assert!(self.has(ty), "activation lacks the {ty:?} layout");
        let n = self.np();
        unsafe {
            match ty {
                GType::Q2_0 => Tok {
                    x: self.q2.as_ptr().add(tok * n),
                    o: self.q2n.as_ptr().add(tok * n / 16),
                    s: std::ptr::null(),
                    d: self.d.as_ptr().add(tok * n / QK),
                },
                GType::Ptq1_0 => Tok {
                    x: self.t1.as_ptr().add(tok * n / 128 * 160),
                    o: self.t1n.as_ptr().add(tok * n / 16),
                    s: std::ptr::null(),
                    d: self.d.as_ptr().add(tok * n / QK),
                },
                _ => Tok {
                    x: self.q.as_ptr().add(tok * n),
                    o: std::ptr::null(),
                    s: self.s16.as_ptr().add(tok * n / 16),
                    d: self.d.as_ptr().add(tok * n / QK),
                },
            }
        }
    }
}

impl QActRaw {
    /// Quantize 256 values into block `blk` of token `tok`: d = amax / 127, q = round(x / d) (ties to even).
    /// [qwen4exp] x may be shorter (a vector's last partial block): the rest quantizes as zeros.
    /// Safety: buffers sized by `reset`; no other thread touches this (tok, blk).
    pub unsafe fn quantize_block(&self, tok: usize, blk: usize, x: &[f32]) {
        let mut pad = [0f32; QK];
        let x: &[f32; QK] = match x.try_into() {
            Ok(x) => x,
            Err(_) => {
                pad[..x.len()].copy_from_slice(x);
                &pad
            }
        };
        #[cfg(target_arch = "x86_64")]
        if qact_512() {
            return unsafe { self.quantize_block_avx512(tok, blk, x) };
        }
        #[cfg(target_arch = "x86_64")]
        if simd_ok() {
            return unsafe { self.quantize_block_avx2(tok, blk, x) };
        }
        unsafe { self.quantize_block_scalar(tok, blk, x) }
    }

    unsafe fn quantize_block_scalar(&self, tok: usize, blk: usize, x: &[f32; QK]) {
        let amax = x.iter().fold(0f32, |a, &v| a.max(v.abs()));
        let d = amax / 127.0;
        let id = if d > 0.0 { 1.0 / d } else { 0.0 };
        let mut q = [0i8; QK];
        for (q, &v) in q.iter_mut().zip(x) {
            *q = (v * id).round_ties_even() as i8;
        }
        let n = self.n;
        let e0 = tok * n + blk * QK; // element offset
        unsafe {
            *self.d.add(e0 / QK) = d;
            std::ptr::copy_nonoverlapping(q.as_ptr(), self.q.add(e0), QK);
            for g in 0..16 {
                *self.s16.add(e0 / 16 + g) = q[16 * g..16 * g + 16].iter().map(|&v| v as i16).sum();
            }
            if self.layouts & L_Q2 != 0 {
                for h in 0..2 {
                    let src = &q[128 * h..128 * h + 128];
                    let dst = std::slice::from_raw_parts_mut(self.q2.add(e0 + 128 * h), 128);
                    for (o, &i) in dst.iter_mut().zip(&Q2_IDX) {
                        *o = src[i as usize];
                    }
                    let neg = std::slice::from_raw_parts_mut(self.q2n.add((e0 + 128 * h) / 16), 8);
                    dword_neg_sums(dst, neg);
                }
            }
            if self.layouts & L_T1 != 0 {
                for h in 0..2 {
                    let src = &q[128 * h..128 * h + 128];
                    let b128 = (e0 + 128 * h) / 128;
                    let dst = std::slice::from_raw_parts_mut(self.t1.add(b128 * 160), 160);
                    for (o, &i) in dst.iter_mut().zip(&T1_IDX) {
                        *o = if i == 255 { 0 } else { src[i as usize] };
                    }
                    let neg = std::slice::from_raw_parts_mut(self.t1n.add(b128 * 8), 8);
                    dword_neg_sums(dst, neg);
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
static QACT_512: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
    std::env::var("LUMA_QACT_512").map_or(true, |v| v != "0")
        && is_x86_feature_detected!("avx2")
        && is_x86_feature_detected!("fma")
        && is_x86_feature_detected!("f16c")
});

#[cfg(target_arch = "x86_64")]
fn qact_512() -> bool {
    iq512() && *QACT_512
}

#[cfg(target_arch = "x86_64")]
impl QActRaw {
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx2,fma,f16c")]
    #[inline]
    unsafe fn quantize_block_layouts_512(&self, e0: usize, q: *const i8) {
        let ones = _mm256_set1_epi8(1);
        unsafe {
            if self.layouts & L_Q2 != 0 {
                // per 128: 4x4 byte transpose in each 16-byte group, then a 4x4 dword transpose
                let t4 = _mm256_setr_epi8(
                    0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15, 0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7,
                    11, 15,
                );
                for h in 0..2 {
                    let src = q.add(128 * h);
                    let v: [__m256i; 4] = std::array::from_fn(|g| {
                        let lo = _mm_loadu_si128(src.add(16 * g) as *const __m128i);
                        let hi = _mm_loadu_si128(src.add(64 + 16 * g) as *const __m128i);
                        _mm256_shuffle_epi8(_mm256_set_m128i(hi, lo), t4)
                    });
                    let t0 = _mm256_unpacklo_epi32(v[0], v[1]);
                    let t1 = _mm256_unpacklo_epi32(v[2], v[3]);
                    let t2 = _mm256_unpackhi_epi32(v[0], v[1]);
                    let t3 = _mm256_unpackhi_epi32(v[2], v[3]);
                    let p = [
                        _mm256_unpacklo_epi64(t0, t1),
                        _mm256_unpackhi_epi64(t0, t1),
                        _mm256_unpacklo_epi64(t2, t3),
                        _mm256_unpackhi_epi64(t2, t3),
                    ];
                    let dst = self.q2.add(e0 + 128 * h);
                    let mut s = _mm256_setzero_si256();
                    for k in 0..4 {
                        _mm256_storeu_si256(dst.add(32 * k) as *mut __m256i, p[k]);
                        s = _mm256_dpbusd_epi32(s, ones, p[k]);
                    }
                    let neg = _mm256_sub_epi32(_mm256_setzero_si256(), s);
                    _mm256_storeu_si256(self.q2n.add((e0 + 128 * h) / 16) as *mut __m256i, neg);
                }
            }
            if self.layouts & L_T1 != 0 {
                for h in 0..2 {
                    let src = q.add(128 * h);
                    let b128 = (e0 + 128 * h) / 128;
                    let dst = self.t1.add(b128 * 160);
                    let mut s = _mm256_setzero_si256();
                    for n in 0..5 {
                        let lo = _mm_loadu_si128(src.add(16 * n) as *const __m128i);
                        let mut hi = _mm_loadl_epi64(src.add(80 + 8 * n) as *const __m128i);
                        if n < 4 {
                            let w = std::ptr::read_unaligned(src.add(120 + 2 * n) as *const i16);
                            hi = _mm_insert_epi16(hi, w as i32, 4);
                        }
                        let p = _mm256_set_m128i(hi, lo);
                        _mm256_storeu_si256(dst.add(32 * n) as *mut __m256i, p);
                        s = _mm256_dpbusd_epi32(s, ones, p);
                    }
                    let neg = _mm256_sub_epi32(_mm256_setzero_si256(), s);
                    _mm256_storeu_si256(self.t1n.add(b128 * 8) as *mut __m256i, neg);
                }
            }
        }
    }

    #[target_feature(enable = "avx2,avxvnni,fma,f16c")]
    #[inline]
    unsafe fn quantize_block_layouts_avx2(&self, e0: usize, q: *const i8) {
        let ones = _mm256_set1_epi8(1);
        unsafe {
            if self.layouts & L_Q2 != 0 {
                // per 128: 4x4 byte transpose in each 16-byte group, then a 4x4 dword transpose
                let t4 = _mm256_setr_epi8(
                    0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15, 0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7,
                    11, 15,
                );
                for h in 0..2 {
                    let src = q.add(128 * h);
                    let v: [__m256i; 4] = std::array::from_fn(|g| {
                        let lo = _mm_loadu_si128(src.add(16 * g) as *const __m128i);
                        let hi = _mm_loadu_si128(src.add(64 + 16 * g) as *const __m128i);
                        _mm256_shuffle_epi8(_mm256_set_m128i(hi, lo), t4)
                    });
                    let t0 = _mm256_unpacklo_epi32(v[0], v[1]);
                    let t1 = _mm256_unpacklo_epi32(v[2], v[3]);
                    let t2 = _mm256_unpackhi_epi32(v[0], v[1]);
                    let t3 = _mm256_unpackhi_epi32(v[2], v[3]);
                    let p = [
                        _mm256_unpacklo_epi64(t0, t1),
                        _mm256_unpackhi_epi64(t0, t1),
                        _mm256_unpacklo_epi64(t2, t3),
                        _mm256_unpackhi_epi64(t2, t3),
                    ];
                    let dst = self.q2.add(e0 + 128 * h);
                    let mut s = _mm256_setzero_si256();
                    for k in 0..4 {
                        _mm256_storeu_si256(dst.add(32 * k) as *mut __m256i, p[k]);
                        s = _mm256_dpbusd_avx_epi32(s, ones, p[k]);
                    }
                    let neg = _mm256_sub_epi32(_mm256_setzero_si256(), s);
                    _mm256_storeu_si256(self.q2n.add((e0 + 128 * h) / 16) as *mut __m256i, neg);
                }
            }
            if self.layouts & L_T1 != 0 {
                for h in 0..2 {
                    let src = q.add(128 * h);
                    let b128 = (e0 + 128 * h) / 128;
                    let dst = self.t1.add(b128 * 160);
                    let mut s = _mm256_setzero_si256();
                    for n in 0..5 {
                        let lo = _mm_loadu_si128(src.add(16 * n) as *const __m128i);
                        let mut hi = _mm_loadl_epi64(src.add(80 + 8 * n) as *const __m128i);
                        if n < 4 {
                            let w = std::ptr::read_unaligned(src.add(120 + 2 * n) as *const i16);
                            hi = _mm_insert_epi16(hi, w as i32, 4);
                        }
                        let p = _mm256_set_m128i(hi, lo);
                        _mm256_storeu_si256(dst.add(32 * n) as *mut __m256i, p);
                        s = _mm256_dpbusd_avx_epi32(s, ones, p);
                    }
                    let neg = _mm256_sub_epi32(_mm256_setzero_si256(), s);
                    _mm256_storeu_si256(self.t1n.add(b128 * 8) as *mut __m256i, neg);
                }
            }
        }
    }

    /// AVX-512 activation quantization (Strata 4414c29887): 4-way unrolled amax + vpmovsdb pack + vpsadbw s16 sums.
    /// Bit-exact with `quantize_block_avx2` and `quantize_block_scalar` (LUMA_QACT_512=0 disables).
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx512vbmi,gfni,avx2,fma,f16c")]
    unsafe fn quantize_block_avx512(&self, tok: usize, blk: usize, x: &[f32; QK]) {
        let xp = x.as_ptr();
        let abs_mask = _mm512_set1_epi32(0x7fff_ffff);
        let abs512 = |p: *const f32| {
            _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(unsafe { _mm512_loadu_ps(p) }), abs_mask))
        };
        let mut m0 = abs512(xp);
        let mut m1 = abs512(unsafe { xp.add(16) });
        let mut m2 = abs512(unsafe { xp.add(32) });
        let mut m3 = abs512(unsafe { xp.add(48) });
        for i in 1..4 {
            m0 = _mm512_max_ps(m0, abs512(unsafe { xp.add(64 * i) }));
            m1 = _mm512_max_ps(m1, abs512(unsafe { xp.add(64 * i + 16) }));
            m2 = _mm512_max_ps(m2, abs512(unsafe { xp.add(64 * i + 32) }));
            m3 = _mm512_max_ps(m3, abs512(unsafe { xp.add(64 * i + 48) }));
        }
        let m = _mm512_max_ps(_mm512_max_ps(m0, m1), _mm512_max_ps(m2, m3));
        let amax = _mm512_reduce_max_ps(m);
        let d = amax / 127.0;
        let id = _mm512_set1_ps(if d > 0.0 { 1.0 / d } else { 0.0 });
        let e0 = tok * self.n + blk * QK;
        let bias128 = _mm512_set1_epi8(-128);
        let zero = _mm512_setzero_si512();
        unsafe {
            *self.d.add(e0 / QK) = d;
            let q = self.q.add(e0);
            for g in 0..QK / 64 {
                let c = |k: usize| {
                    _mm512_cvtsepi32_epi8(_mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(xp.add(64 * g + 16 * k)), id)))
                };
                let lo256 = _mm256_set_m128i(c(1), c(0));
                let hi256 = _mm256_set_m128i(c(3), c(2));
                let qv = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo256), hi256);
                _mm512_storeu_si512(q.add(64 * g) as *mut _, qv);
                // per-16 sums: sad of (q ^ 0x80) over 8-byte halves
                let sad = _mm512_sad_epu8(_mm512_xor_si512(qv, bias128), zero);
                let mut e = [0u64; 8];
                _mm512_storeu_si512(e.as_mut_ptr() as *mut _, sad);
                *self.s16.add(e0 / 16 + 4 * g) = (e[0] + e[1]) as i16 - 2048;
                *self.s16.add(e0 / 16 + 4 * g + 1) = (e[2] + e[3]) as i16 - 2048;
                *self.s16.add(e0 / 16 + 4 * g + 2) = (e[4] + e[5]) as i16 - 2048;
                *self.s16.add(e0 / 16 + 4 * g + 3) = (e[6] + e[7]) as i16 - 2048;
            }
            if self.layouts & (L_Q2 | L_T1) != 0 {
                self.quantize_block_layouts_512(e0, q);
            }
        }
    }

    #[target_feature(enable = "avx2,avxvnni,fma,f16c")]
    unsafe fn quantize_block_avx2(&self, tok: usize, blk: usize, x: &[f32; QK]) {
        let xp = x.as_ptr();
        let mut m = _mm256_setzero_ps();
        let sign = _mm256_set1_ps(-0.0);
        for i in 0..QK / 8 {
            m = _mm256_max_ps(m, _mm256_andnot_ps(sign, unsafe { _mm256_loadu_ps(xp.add(8 * i)) }));
        }
        let m4 = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
        let m2 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        let amax = _mm_cvtss_f32(_mm_max_ss(m2, _mm_movehdup_ps(m2)));
        let d = amax / 127.0;
        let id = _mm256_set1_ps(if d > 0.0 { 1.0 / d } else { 0.0 });
        let e0 = tok * self.n + blk * QK;
        unsafe {
            *self.d.add(e0 / QK) = d;
            let q = self.q.add(e0);
            let fix = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
            for g in 0..QK / 32 {
                // cvtps rounds to nearest even (MXCSR default), like round_ties_even
                let c = |k: usize| _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xp.add(32 * g + 8 * k)), id));
                let ab = _mm256_packs_epi32(c(0), c(1));
                let cd = _mm256_packs_epi32(c(2), c(3));
                let v = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(ab, cd), fix);
                _mm256_storeu_si256(q.add(32 * g) as *mut __m256i, v);
                // per-16 sums: sad of q + 128 over 8 bytes
                let sad = _mm256_sad_epu8(_mm256_xor_si256(v, _mm256_set1_epi8(-128)), _mm256_setzero_si256());
                let mut e = [0u64; 4];
                _mm256_storeu_si256(e.as_mut_ptr() as *mut __m256i, sad);
                *self.s16.add(e0 / 16 + 2 * g) = (e[0] + e[1]) as i16 - 2048;
                *self.s16.add(e0 / 16 + 2 * g + 1) = (e[2] + e[3]) as i16 - 2048;
            }
            if self.layouts & (L_Q2 | L_T1) != 0 {
                self.quantize_block_layouts_avx2(e0, q);
            }
        }
    }
}

/// neg[l] = -(sum of bytes 4l..4l+4 of every 32-byte plane)
fn dword_neg_sums(planes: &[i8], neg: &mut [i32]) {
    neg.fill(0);
    for p in planes.chunks_exact(32) {
        for (l, o) in neg.iter_mut().enumerate() {
            *o -= p[4 * l..4 * l + 4].iter().map(|&v| v as i32).sum::<i32>();
        }
    }
}

#[derive(Clone, Copy)]
struct Tok {
    x: *const i8,
    o: *const i32,
    s: *const i16,
    d: *const f32,
}

pub fn simd_ok() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        use std::sync::OnceLock;
        static OK: OnceLock<bool> = OnceLock::new();
        *OK.get_or_init(|| {
            is_x86_feature_detected!("avx2")
                && is_x86_feature_detected!("avxvnni")
                && is_x86_feature_detected!("fma")
                && is_x86_feature_detected!("f16c")
        })
    }
    #[cfg(not(target_arch = "x86_64"))]
    false
}

/// out[j][r] = row r . token j, for all act.t tokens; rows = contiguous rows of `cols` weights.
pub fn dot_rows(ty: GType, rows: &[u8], cols: usize, act: &QAct, out: &mut [f32]) {
    let nr = rows.len() / ty.row_bytes(cols);
    let toks: Vec<usize> = (0..act.t).collect();
    dot_rows_sel(ty, rows, cols, act, &toks, out, nr);
}

/// out[j * ostride + r] = row r . token toks[j].
pub fn dot_rows_sel(ty: GType, rows: &[u8], cols: usize, act: &QAct, toks: &[usize], out: &mut [f32], ostride: usize) {
    let rb = ty.row_bytes(cols);
    assert!(rows.len() % rb == 0 && act.n == cols);
    let nr = rows.len() / rb;
    if nr == 0 || toks.is_empty() {
        return;
    }
    assert!(out.len() >= (toks.len() - 1) * ostride + nr && ostride >= nr);
    // Q2_0's kernel takes its 64-weight blocks in pairs: a row with an odd block count (cols = 64 mod 128; no served
    // model has one) takes the reference instead of losing its last block
    if !simd_ok() || (ty == GType::Q2_0 && cols % 128 != 0) || matches!(ty, GType::Q4K | GType::Q5K | GType::Q6K) {
        return dot_rows_scalar(ty, rows, cols, act, toks, out, ostride);
    }
    #[cfg(target_arch = "x86_64")]
    for (c, tc) in toks.chunks(MAX_T).enumerate() {
        let mut tp = [Tok {
            x: std::ptr::null(),
            o: std::ptr::null(),
            s: std::ptr::null(),
            d: std::ptr::null(),
        }; MAX_T];
        for (p, &t) in tp.iter_mut().zip(tc) {
            *p = act.tok(t, ty);
        }
        let o = out[c * MAX_T * ostride..].as_mut_ptr();
        macro_rules! go {
            ($f:ident) => {
                unsafe {
                    match tc.len() {
                        1 => $f::<1>(rows, nr, cols, &tp, o, ostride),
                        2 => $f::<2>(rows, nr, cols, &tp, o, ostride),
                        3 => $f::<3>(rows, nr, cols, &tp, o, ostride),
                        4 => $f::<4>(rows, nr, cols, &tp, o, ostride),
                        5 => $f::<5>(rows, nr, cols, &tp, o, ostride),
                        6 => $f::<6>(rows, nr, cols, &tp, o, ostride),
                        7 => $f::<7>(rows, nr, cols, &tp, o, ostride),
                        _ => $f::<8>(rows, nr, cols, &tp, o, ostride),
                    }
                }
            };
        }
        match ty {
            GType::Q2_0 => go!(rows_q2_0),
            GType::Ptq1_0 => go!(rows_ptq1_0),
            GType::Q2K if iq512() => go!(rows_q2_k_512),
            GType::Q2K => go!(rows_q2_k),
            GType::Q3K => go!(rows_q3_k),
            GType::Q8_0 => go!(rows_q8_0),
            GType::Mxfp4 => go!(rows_mxfp4),
            GType::Iq2Xxs if iq512() => go!(rows_iq2_xxs_512),
            GType::Iq2Xs if iq512() => go!(rows_iq2_xs_512),
            GType::Iq3Xxs if iq512() => go!(rows_iq3_xxs_512),
            GType::Iq1S if iq512() => go!(rows_iq1_s_512),
            GType::Iq1M if iq512() => go!(rows_iq1_m_512),
            GType::Iq2S if iq512() => go!(rows_iq2_s_512),
            GType::Iq2Xxs => go!(rows_iq2_xxs),
            GType::Iq2Xs => go!(rows_iq2_xs),
            GType::Iq3Xxs => go!(rows_iq3_xxs),
            GType::Iq1S => go!(rows_iq1_s),
            GType::Iq1M => go!(rows_iq1_m),
            GType::Iq2S => go!(rows_iq2_s),
            GType::Iq4Nl if iq512() && cols % 128 == 0 => go!(rows_iq4_nl_512),
            GType::Iq4Xs if iq512() => go!(rows_iq4_xs_512),
            GType::Iq4Nl => go!(rows_iq4_nl),
            GType::Iq4Xs => go!(rows_iq4_xs),
            _ => panic!("{ty:?}: no CPU kernel"),
        }
    }
}

/// Reference: formats::dequant_row weights x the int8 activations, exact per weight block, f64 across blocks.
pub fn dot_rows_scalar(
    ty: GType,
    rows: &[u8],
    cols: usize,
    act: &QAct,
    toks: &[usize],
    out: &mut [f32],
    ostride: usize,
) {
    let rb = ty.row_bytes(cols);
    let wb = ty.block().0.min(QK); // weight blocks never straddle a 256-block
    let mut w = vec![0f32; cols];
    for (r, row) in rows.chunks_exact(rb).enumerate() {
        dequant_row(ty, row, &mut w);
        for (j, &t) in toks.iter().enumerate() {
            let q = act.qs(t);
            let mut acc = 0f64;
            for b in 0..cols / wb {
                // code * d * q is exact in f32 and so is the block sum (multiples of d, < 2^24 units)
                let s: f32 = (b * wb..(b + 1) * wb).map(|i| w[i] * q[i] as f32).sum();
                acc += s as f64 * act.scale(t, b * wb / QK) as f64;
            }
            out[j * ostride + r] = acc as f32;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,avxvnni,fma,f16c")]
unsafe fn hsum(v: __m256) -> f32 {
    let a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    let a = _mm_add_ps(a, _mm_movehl_ps(a, a));
    _mm_cvtss_f32(_mm_add_ss(a, _mm_movehdup_ps(a)))
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,avxvnni,fma,f16c")]
unsafe fn f16_ld(p: *const u8) -> f32 {
    let bits = unsafe { std::ptr::read_unaligned(p as *const u16) };
    _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(bits as i32)))
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,avxvnni,fma,f16c")]
unsafe fn ld(p: *const i8) -> __m256i {
    unsafe { _mm256_loadu_si256(p as *const __m256i) }
}

/// an f16 given as its bits (IQ1_M's d, assembled from its scale words)
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,avxvnni,fma,f16c")]
unsafe fn f16_bits(bits: u16) -> f32 {
    _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(bits as i32)))
}

/// Q2_0: two blocks per step; qs of both in one ymm (lane = block), plane k = (v >> 2k) & 3.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avxvnni,fma,f16c")]
unsafe fn rows_q2_0<const T: usize>(w: &[u8], nr: usize, cols: usize, tp: &[Tok; MAX_T], out: *mut f32, os: usize) {
    let rb = cols / 64 * 18;
    let m3 = _mm256_set1_epi8(3);
    for r in 0..nr {
        let row = unsafe { w.as_ptr().add(r * rb) };
        let mut acc = [_mm256_setzero_ps(); T];
        for p in 0..cols / 128 {
            unsafe {
                let b = row.add(36 * p);
                let v = _mm256_set_m128i(
                    _mm_loadu_si128(b.add(20) as *const __m128i),
                    _mm_loadu_si128(b.add(2) as *const __m128i),
                );
                let c = [
                    _mm256_and_si256(v, m3),
                    _mm256_and_si256(_mm256_srli_epi16(v, 2), m3),
                    _mm256_and_si256(_mm256_srli_epi16(v, 4), m3),
                    _mm256_and_si256(_mm256_srli_epi16(v, 6), m3),
                ];
                let (d0, d1) = (
                    std::ptr::read_unaligned(b as *const i16),
                    std::ptr::read_unaligned(b.add(18) as *const i16),
                );
                let dw = _mm256_cvtph_ps(_mm_set_epi16(d1, d1, d1, d1, d0, d0, d0, d0));
                for j in 0..T {
                    let t = &tp[j];
                    let x = t.x.add(128 * p);
                    let mut s = _mm256_loadu_si256(t.o.add(8 * p) as *const __m256i);
                    s = _mm256_dpbusd_avx_epi32(s, c[0], ld(x));
                    s = _mm256_dpbusd_avx_epi32(s, c[1], ld(x.add(32)));
                    s = _mm256_dpbusd_avx_epi32(s, c[2], ld(x.add(64)));
                    s = _mm256_dpbusd_avx_epi32(s, c[3], ld(x.add(96)));
                    let sc = _mm256_mul_ps(dw, _mm256_broadcast_ss(&*t.d.add(p / 2)));
                    acc[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s), sc, acc[j]);
                }
            }
        }
        for j in 0..T {
            unsafe { *out.add(j * os + r) = hsum(acc[j]) };
        }
    }
}

/// PTQ1_0: one block per step, 32-byte load (26 used); trit planes by u <- 3u (mod 256) on u = q ^ 0x80,
/// trit = (u > -43) + (u > 42): the decoder's ((q * 3^n) & 255) * 3 >> 8 without byte multiplies.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avxvnni,fma,f16c")]
unsafe fn rows_ptq1_0<const T: usize>(w: &[u8], nr: usize, cols: usize, tp: &[Tok; MAX_T], out: *mut f32, os: usize) {
    let rb = cols / 128 * 28;
    let (k80, lo, hi) = (_mm256_set1_epi8(-128), _mm256_set1_epi8(-43), _mm256_set1_epi8(42));
    let zero = _mm256_setzero_si256();
    let mut tail = [0u8; 32];
    for r in 0..nr {
        let mut acc = [_mm256_setzero_ps(); T];
        for b in 0..cols / 128 {
            let off = r * rb + 28 * b;
            unsafe {
                let p = if off + 32 <= w.len() {
                    w.as_ptr().add(off)
                } else {
                    tail[..28].copy_from_slice(&w[off..off + 28]);
                    tail.as_ptr()
                };
                let mut u = _mm256_xor_si256(_mm256_loadu_si256(p as *const __m256i), k80);
                let mut c = [zero; 5];
                for cn in c.iter_mut() {
                    let (m1, m2) = (_mm256_cmpgt_epi8(u, lo), _mm256_cmpgt_epi8(u, hi));
                    *cn = _mm256_sub_epi8(_mm256_sub_epi8(zero, m1), m2);
                    u = _mm256_add_epi8(u, _mm256_add_epi8(u, u));
                    // keep LLVM from folding the chain into byte multiplies by 3^n (pmullw/pmaddubsw emulation)
                    std::arch::asm!("/* {0} */", inout(ymm_reg) u, options(pure, nomem, nostack, preserves_flags));
                }
                let dw = _mm256_set1_ps(f16_ld(p.add(26)));
                for j in 0..T {
                    let t = &tp[j];
                    let x = t.x.add(160 * b);
                    let mut s = _mm256_loadu_si256(t.o.add(8 * b) as *const __m256i);
                    for n in 0..5 {
                        s = _mm256_dpbusd_avx_epi32(s, c[n], ld(x.add(32 * n)));
                    }
                    acc[j] = _mm256_fmadd_ps(
                        _mm256_cvtepi32_ps(s),
                        _mm256_mul_ps(dw, _mm256_broadcast_ss(&*t.d.add(b / 2))),
                        acc[j],
                    );
                }
            }
        }
        for j in 0..T {
            unsafe { *out.add(j * os + r) = hsum(acc[j]) };
        }
    }
}

/// Q2_K: unsigned 2-bit planes in natural order, a scale/min nibble per 16 weights.
/// Keep the two affine integer sums separate: d * sum(scale * q * x) - dmin * sum(min * x).
/// The activation's existing s16 sums supply the minimum term without a second weight/activation dot.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avxvnni,fma,f16c")]
unsafe fn rows_q2_k<const T: usize>(w: &[u8], nr: usize, cols: usize, tp: &[Tok; MAX_T], out: *mut f32, os: usize) {
    let rb = cols / QK * 84;
    let m3 = _mm256_set1_epi8(3);
    let shuf: [__m256i; 4] = std::array::from_fn(|j| {
        let c: [i8; 32] = std::array::from_fn(|i| (4 * j + 2 * (i / 16) + i % 2) as i8);
        unsafe { _mm256_loadu_si256(c.as_ptr() as *const __m256i) }
    });
    for r in 0..nr {
        let mut acc = [_mm256_setzero_ps(); T];
        for blk in 0..cols / QK {
            unsafe {
                let p = w.as_ptr().add(r * rb + 84 * blk);
                let raw = _mm256_cvtepu8_epi16(_mm_loadu_si128(p as *const __m128i));
                let mins = _mm256_srli_epi16::<4>(raw);
                let scales = _mm256_and_si256(raw, _mm256_set1_epi16(15));
                let half = [
                    _mm256_permute2x128_si256(scales, scales, 0x00),
                    _mm256_permute2x128_si256(scales, scales, 0x11),
                ];
                let mut u = [_mm256_setzero_si256(); 8];
                let mut sc = [_mm256_setzero_si256(); 8];
                for h in 0..2 {
                    let qs = _mm256_loadu_si256(p.add(16 + 32 * h) as *const __m256i);
                    for j in 0..4 {
                        let q = match j {
                            0 => qs,
                            1 => _mm256_srli_epi16::<2>(qs),
                            2 => _mm256_srli_epi16::<4>(qs),
                            _ => _mm256_srli_epi16::<6>(qs),
                        };
                        u[4 * h + j] = _mm256_and_si256(q, m3);
                        sc[4 * h + j] = _mm256_shuffle_epi8(half[h], shuf[j]);
                    }
                }
                let (d, dm) = (f16_ld(p.add(80)), f16_ld(p.add(82)));
                for j in 0..T {
                    let t = &tp[j];
                    let x = t.x.add(QK * blk);
                    let mut sum = _mm256_setzero_si256();
                    for h in 0..8 {
                        sum = _mm256_add_epi32(sum, _mm256_madd_epi16(_mm256_maddubs_epi16(u[h], ld(x.add(32 * h))), sc[h]));
                    }
                    let min = _mm256_madd_epi16(mins, _mm256_loadu_si256(t.s.add(16 * blk) as *const __m256i));
                    let dx = *t.d.add(blk);
                    acc[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sum), _mm256_set1_ps(d * dx), acc[j]);
                    acc[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(min), _mm256_set1_ps(-dm * dx), acc[j]);
                }
            }
        }
        for j in 0..T {
            unsafe { *out.add(j * os + r) = hsum(acc[j]) };
        }
    }
}

/// Q2_K on AVX-512: one unsigned-byte VNNI dot per 64 weights, then the
/// per-16 scale in each dword's low word (the unscaled dot fits i16), and the same s16 minimum sum.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni,avx512vbmi,avx2,avxvnni,fma,f16c")]
unsafe fn rows_q2_k_512<const T: usize>(w: &[u8], nr: usize, cols: usize, tp: &[Tok; MAX_T], out: *mut f32, os: usize) {
    let rb = cols / QK * 84;
    let cv = |v: &V64| unsafe { _mm512_load_si512(v.0.as_ptr() as *const _) };
    for r in 0..nr {
        let mut acc = [_mm512_setzero_ps(); T];
        for blk in 0..cols / QK {
            unsafe {
                let p = w.as_ptr().add(r * rb + 84 * blk);
                let raw = _mm_loadu_si128(p as *const __m128i);
                let mins = _mm256_srli_epi16::<4>(_mm256_cvtepu8_epi16(raw));
                let scales = _mm512_castsi128_si512(_mm_and_si128(raw, _mm_set1_epi8(15)));
                let qs = [
                    _mm512_broadcast_i64x4(_mm256_loadu_si256(p.add(16) as *const __m256i)),
                    _mm512_broadcast_i64x4(_mm256_loadu_si256(p.add(48) as *const __m256i)),
                ];
                let mut sum = [_mm512_setzero_si512(); T];
                for h in 0..4 {
                    let q = _mm512_and_si512(_mm512_srlv_epi32(qs[h / 2], cv(&Q2K_SH[h % 2])), _mm512_set1_epi8(3));
                    let sc = _mm512_maskz_permutexvar_epi8(0x1111_1111_1111_1111, cv(&IQ_SC16[h]), scales);
                    for j in 0..T {
                        let x = _mm512_loadu_si512(tp[j].x.add(QK * blk + 64 * h) as *const _);
                        sum[j] = _mm512_dpwssd_epi32(sum[j], _mm512_dpbusd_epi32(_mm512_setzero_si512(), q, x), sc);
                    }
                }
                let (d, dm) = (f16_ld(p.add(80)), f16_ld(p.add(82)));
                for j in 0..T {
                    let min = _mm256_madd_epi16(mins, _mm256_loadu_si256(tp[j].s.add(16 * blk) as *const __m256i));
                    let min = _mm512_maskz_mov_epi32(0x00FF, _mm512_castsi256_si512(min));
                    let dx = *tp[j].d.add(blk);
                    acc[j] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(sum[j]), _mm512_set1_ps(d * dx), acc[j]);
                    acc[j] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(min), _mm512_set1_ps(-dm * dx), acc[j]);
                }
            }
        }
        for j in 0..T {
            unsafe { *out.add(j * os + r) = _mm512_reduce_add_ps(acc[j]) };
        }
    }
}

#[inline(always)]
fn q3k_scales(raw: &[u8]) -> [i8; 16] {
    let a = |i: usize| u32::from_le_bytes(raw[4 * i..4 * i + 4].try_into().unwrap());
    let (a0, a1, tmp) = (a(0), a(1), a(2));
    let (k1, k2) = (0x0303_0303u32, 0x0f0f_0f0fu32);
    let s = [
        (a0 & k2) | ((tmp & k1) << 4),
        (a1 & k2) | (((tmp >> 2) & k1) << 4),
        ((a0 >> 4) & k2) | (((tmp >> 4) & k1) << 4),
        ((a1 >> 4) & k2) | (((tmp >> 6) & k1) << 4),
    ];
    let mut o = [0i8; 16];
    for i in 0..16 {
        o[i] = (s[i / 4] >> (8 * (i % 4))) as u8 as i8 - 32;
    }
    o
}

/// Q3_K: chunk (h, j) of 32 weights = 128h + 32j + l, natural order; code u = low2 | hbit << 2 in 0..7 (q = u - 4).
/// maddubs + madd by the two 16-weight sub-scales, then -4 * sum(scale * s16) per block.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avxvnni,fma,f16c")]
unsafe fn rows_q3_k<const T: usize>(w: &[u8], nr: usize, cols: usize, tp: &[Tok; MAX_T], out: *mut f32, os: usize) {
    let rb = cols / 256 * 110;
    let (m3, m4) = (_mm256_set1_epi8(3), _mm256_set1_epi8(4));
    // lane 0 <- i16 element 2j, lane 1 <- 2j + 1
    let shuf: [__m256i; 4] = std::array::from_fn(|j| {
        let c: [i8; 32] = std::array::from_fn(|i| (4 * j + 2 * (i / 16) + i % 2) as i8);
        unsafe { _mm256_loadu_si256(c.as_ptr() as *const __m256i) }
    });
    for r in 0..nr {
        let mut acc = [_mm256_setzero_ps(); T];
        for blk in 0..cols / 256 {
            unsafe {
                let p = w.as_ptr().add(r * rb + 110 * blk);
                let hm = _mm256_loadu_si256(p as *const __m256i);
                let qs = [
                    _mm256_loadu_si256(p.add(32) as *const __m256i),
                    _mm256_loadu_si256(p.add(64) as *const __m256i),
                ];
                let sc8 = q3k_scales(std::slice::from_raw_parts(p.add(96), 12));
                let sc16 = _mm256_cvtepi8_epi16(_mm_loadu_si128(sc8.as_ptr() as *const __m128i));
                let half = [
                    _mm256_permute2x128_si256(sc16, sc16, 0x00),
                    _mm256_permute2x128_si256(sc16, sc16, 0x11),
                ];
                let mut u = [_mm256_setzero_si256(); 8];
                let mut sc = [_mm256_setzero_si256(); 8];
                for h in 0..2 {
                    for j in 0..4 {
                        let low = match j {
                            0 => qs[h],
                            1 => _mm256_srli_epi16(qs[h], 2),
                            2 => _mm256_srli_epi16(qs[h], 4),
                            _ => _mm256_srli_epi16(qs[h], 6),
                        };
                        // hmask bit 4h + j -> bit 2
                        let hb = match 4 * h + j {
                            0 => _mm256_slli_epi16(hm, 2),
                            1 => _mm256_slli_epi16(hm, 1),
                            2 => hm,
                            3 => _mm256_srli_epi16(hm, 1),
                            4 => _mm256_srli_epi16(hm, 2),
                            5 => _mm256_srli_epi16(hm, 3),
                            6 => _mm256_srli_epi16(hm, 4),
                            _ => _mm256_srli_epi16(hm, 5),
                        };
                        u[4 * h + j] = _mm256_or_si256(_mm256_and_si256(low, m3), _mm256_and_si256(hb, m4));
                        sc[4 * h + j] = _mm256_shuffle_epi8(half[h], shuf[j]);
                    }
                }
                let dw = _mm256_set1_ps(f16_ld(p.add(108)));
                for jt in 0..T {
                    let t = &tp[jt];
                    let x = t.x.add(256 * blk);
                    let s16 = _mm256_loadu_si256(t.s.add(16 * blk) as *const __m256i);
                    let mut s = _mm256_slli_epi32(_mm256_madd_epi16(sc16, s16), 2);
                    s = _mm256_sub_epi32(_mm256_setzero_si256(), s);
                    for c in 0..8 {
                        s = _mm256_add_epi32(
                            s,
                            _mm256_madd_epi16(_mm256_maddubs_epi16(u[c], ld(x.add(32 * c))), sc[c]),
                        );
                    }
                    acc[jt] = _mm256_fmadd_ps(
                        _mm256_cvtepi32_ps(s),
                        _mm256_mul_ps(dw, _mm256_broadcast_ss(&*t.d.add(blk))),
                        acc[jt],
                    );
                }
            }
        }
        for j in 0..T {
            unsafe { *out.add(j * os + r) = hsum(acc[j]) };
        }
    }
}

/// Q8_0: |w| x sign(x, w).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avxvnni,fma,f16c")]
unsafe fn rows_q8_0<const T: usize>(w: &[u8], nr: usize, cols: usize, tp: &[Tok; MAX_T], out: *mut f32, os: usize) {
    let rb = cols / 32 * 34;
    for r in 0..nr {
        let mut acc = [_mm256_setzero_ps(); T];
        for b in 0..cols / 32 {
            unsafe {
                let p = w.as_ptr().add(r * rb + 34 * b);
                let q = _mm256_loadu_si256(p.add(2) as *const __m256i);
                let aq = _mm256_sign_epi8(q, q);
                let dw = _mm256_set1_ps(f16_ld(p));
                for j in 0..T {
                    let t = &tp[j];
                    let xs = _mm256_sign_epi8(ld(t.x.add(32 * b)), q);
                    let s = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), aq, xs);
                    acc[j] = _mm256_fmadd_ps(
                        _mm256_cvtepi32_ps(s),
                        _mm256_mul_ps(dw, _mm256_broadcast_ss(&*t.d.add(b / 8))),
                        acc[j],
                    );
                }
            }
        }
        for j in 0..T {
            unsafe { *out.add(j * os + r) = hsum(acc[j]) };
        }
    }
}

/// MXFP4 (per 32 weights: E8M0 byte, then 16 bytes of codes, low nibbles = weights 0..15, high = 16..31):
/// a 16-entry shuffle turns the codes into int8 (twice E2M1, natural order), then Q8_0's |w| x sign(x, w); the block
/// scale 2^(e - 128) is exact in f32, so a row's dot equals the reference (dot_rows_scalar on formats::dequant_row).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avxvnni,fma")]
unsafe fn rows_mxfp4<const T: usize>(w: &[u8], nr: usize, cols: usize, tp: &[Tok; MAX_T], out: *mut f32, os: usize) {
    let rb = cols / 32 * 17;
    let lut = _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(crate::formats::KV_MXFP4.as_ptr() as *const __m128i) });
    let m4 = _mm256_set1_epi8(15);
    for r in 0..nr {
        let mut acc = [_mm256_setzero_ps(); T];
        for b in 0..cols / 32 {
            unsafe {
                let p = w.as_ptr().add(r * rb + 17 * b);
                let c = _mm_loadu_si128(p.add(1) as *const __m128i);
                let codes = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(c, 4), c), m4);
                let q = _mm256_shuffle_epi8(lut, codes);
                let aq = _mm256_sign_epi8(q, q);
                let dw = _mm256_set1_ps(crate::formats::e8m0_half(*p));
                for j in 0..T {
                    let t = &tp[j];
                    let xs = _mm256_sign_epi8(ld(t.x.add(32 * b)), q);
                    let s = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), aq, xs);
                    acc[j] = _mm256_fmadd_ps(
                        _mm256_cvtepi32_ps(s),
                        _mm256_mul_ps(dw, _mm256_broadcast_ss(&*t.d.add(b / 8))),
                        acc[j],
                    );
                }
            }
        }
        for j in 0..T {
            unsafe { *out.add(j * os + r) = hsum(acc[j]) };
        }
    }
}

/// byte j = -1 if bit j of the sign byte is set, else +1 (an _mm256_sign_epi8 source)
static IQ_SIGN64: [u64; 256] = {
    let mut t = [0u64; 256];
    let mut s = 0;
    while s < 256 {
        let mut j = 0;
        while j < 8 {
            t[s] |= (if (s >> j) & 1 == 1 { 0xFFu64 } else { 0x01 }) << (8 * j);
            j += 1;
        }
        s += 1;
    }
    t
};

/// ggml's codebook types, natural activation order, one block = one 256-block of the activations.
/// Per 32-weight sub-block: |w| (u8: the IQ2/IQ3 entries' magnitudes, or |8 g +- 1| for IQ1_S) and a sign source
/// (IQ_SIGN64 / 8 g +- 1) for sign(x), VNNI, times the integer sub-scales 2 ls + 1 per int32 lane (lanes 0..3 = the
/// first 16 weights, so IQ2_XS / IQ2_S's per-16 scales cost nothing); d / 8 once per block, or d / 4 for IQ3_XXS.
/// The signed grid magnitude times the odd sub-scale is retained exactly in the integer domain.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avxvnni,fma,f16c")]
unsafe fn rows_iq<const TY: u32, const T: usize>(w: &[u8], nr: usize, cols: usize, tp: &[Tok; MAX_T], out: *mut f32, os: usize) {
    use crate::formats::iq_signs;
    use crate::iq_tables::{IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3XXS_GRID};
    let bs = match TY {
        16 => 66,
        17 => 74,
        18 => 98,
        19 => 50,
        29 => 56,
        _ => 82,
    };
    let rb = cols / 256 * bs;
    let e = |g: &[u64], i: usize| unsafe { *g.get_unchecked(i) as i64 };
    let sg = |s: u32| IQ_SIGN64[(s & 255) as usize] as i64;
    let pair = |lo: u32, hi: u32| _mm256_setr_epi32(lo as i32, lo as i32, lo as i32, lo as i32, hi as i32, hi as i32, hi as i32, hi as i32);
    for r in 0..nr {
        let mut acc = [_mm256_setzero_ps(); T];
        for blk in 0..cols / 256 {
            unsafe {
                let p = w.as_ptr().add(r * rb + bs * blk);
                let b = std::slice::from_raw_parts(p, bs);
                let mut is = [_mm256_setzero_si256(); T];
                for u in 0..8 {
                    let (mag, sgn, sc) = match TY {
                        16 => {
                            let q = &b[2 + 8 * u..10 + 8 * u];
                            let a = u32::from_le_bytes([q[4], q[5], q[6], q[7]]);
                            let g = |l: usize| e(&IQ2XXS_GRID, q[l] as usize);
                            let s = |l: u32| sg(iq_signs(a >> (7 * l)));
                            (_mm256_set_epi64x(g(3), g(2), g(1), g(0)), _mm256_set_epi64x(s(3), s(2), s(1), s(0)), _mm256_set1_epi32(2 * (a >> 28) as i32 + 1))
                        }
                        17 => {
                            let qs = |l: usize| u16::from_le_bytes([b[2 + 2 * (4 * u + l)], b[3 + 2 * (4 * u + l)]]) as u32;
                            let g = |l: usize| e(&IQ2XS_GRID, (qs(l) & 511) as usize);
                            let s = |l: usize| sg(iq_signs(qs(l) >> 9));
                            let c = b[66 + u] as u32;
                            (_mm256_set_epi64x(g(3), g(2), g(1), g(0)), _mm256_set_epi64x(s(3), s(2), s(1), s(0)), pair(2 * (c & 15) + 1, 2 * (c >> 4) + 1))
                        }
                        18 => {
                            let a = u32::from_le_bytes(b[66 + 4 * u..70 + 4 * u].try_into().unwrap());
                            let g = |l: usize| (IQ3XXS_GRID[b[2 + 8 * u + 2 * l] as usize] as u64
                                | (IQ3XXS_GRID[b[3 + 8 * u + 2 * l] as usize] as u64) << 32) as i64;
                            let s = |l: u32| sg(iq_signs(a >> (7 * l)));
                            (_mm256_set_epi64x(g(3), g(2), g(1), g(0)), _mm256_set_epi64x(s(3), s(2), s(1), s(0)), _mm256_set1_epi32(2 * (a >> 28) as i32 + 1))
                        }
                        22 => {
                            let g = |l: usize| e(&IQ2S_GRID, b[2 + 4 * u + l] as usize | (((b[66 + u] as usize) << (8 - 2 * l)) & 0x300));
                            let s = |l: usize| sg(b[34 + 4 * u + l] as u32);
                            let c = b[74 + u] as u32;
                            (_mm256_set_epi64x(g(3), g(2), g(1), g(0)), _mm256_set_epi64x(s(3), s(2), s(1), s(0)), pair(2 * (c & 15) + 1, 2 * (c >> 4) + 1))
                        }
                        // IQ1_M: a qh nibble per 8 weights (3 index bits, delta sign), a scale per 16
                        29 => {
                            let nib = |l: usize| (b[32 + 2 * u + l / 2] >> (4 * (l % 2))) as usize & 15;
                            let g = |l: usize| e(&IQ1S_GRID, b[4 * u + l] as usize | (nib(l) & 7) << 8);
                            let g8 = _mm256_sign_epi8(_mm256_set1_epi8(8), _mm256_set_epi64x(g(3), g(2), g(1), g(0)));
                            let dl = |l: usize| if nib(l) & 8 != 0 { 0xFFFF_FFFF_FFFF_FFFFu64 as i64 } else { 0x0101_0101_0101_0101 };
                            let w8 = _mm256_add_epi8(g8, _mm256_set_epi64x(dl(3), dl(2), dl(1), dl(0)));
                            let sw = u16::from_le_bytes([b[48 + 2 * (u / 2)], b[49 + 2 * (u / 2)]]) as u32 >> (6 * (u % 2));
                            (_mm256_abs_epi8(w8), w8, pair(2 * (sw & 7) + 1, 2 * ((sw >> 3) & 7) + 1))
                        }
                        _ => {
                            let qh = u16::from_le_bytes([b[34 + 2 * u], b[35 + 2 * u]]) as usize;
                            let g = |l: usize| e(&IQ1S_GRID, b[2 + 4 * u + l] as usize | ((qh >> (3 * l)) & 7) << 8);
                            let g8 = _mm256_sign_epi8(_mm256_set1_epi8(8), _mm256_set_epi64x(g(3), g(2), g(1), g(0)));
                            let w8 = _mm256_add_epi8(g8, _mm256_set1_epi8(if qh & 0x8000 != 0 { -1 } else { 1 }));
                            (_mm256_abs_epi8(w8), w8, _mm256_set1_epi32(2 * ((qh >> 12) & 7) as i32 + 1))
                        }
                    };
                    for j in 0..T {
                        let xs = _mm256_sign_epi8(ld(tp[j].x.add(256 * blk + 32 * u)), sgn);
                        let dot = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), mag, xs);
                        is[j] = _mm256_add_epi32(is[j], _mm256_mullo_epi32(dot, sc));
                    }
                }
                let d = if TY == 29 { f16_bits(crate::formats::iq1m_d_bits(b)) } else { f16_ld(p) } * if TY == 18 { 0.25 } else { 0.125 };
                for j in 0..T {
                    acc[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(is[j]), _mm256_set1_ps(d * *tp[j].d.add(blk)), acc[j]);
                }
            }
        }
        for j in 0..T {
            unsafe { *out.add(j * os + r) = hsum(acc[j]) };
        }
    }
}

macro_rules! iq_kernel {
    ($name:ident, $ty:literal) => {
        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = "avx2,avxvnni,fma,f16c")]
        unsafe fn $name<const T: usize>(w: &[u8], nr: usize, cols: usize, tp: &[Tok; MAX_T], out: *mut f32, os: usize) {
            unsafe { rows_iq::<$ty, T>(w, nr, cols, tp, out, os) }
        }
    };
}
iq_kernel!(rows_iq2_xxs, 16);
iq_kernel!(rows_iq2_xs, 17);
iq_kernel!(rows_iq3_xxs, 18);
iq_kernel!(rows_iq1_s, 19);
iq_kernel!(rows_iq1_m, 29);
iq_kernel!(rows_iq2_s, 22);

/// the AVX-512 IQ kernels (Zen 4/5: F, BW, VL, VNNI, VBMI, GFNI)
static IQ512: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
    is_x86_feature_detected!("avx512f")
        && is_x86_feature_detected!("avx512bw")
        && is_x86_feature_detected!("avx512vl")
        && is_x86_feature_detected!("avx512vnni")
        && is_x86_feature_detected!("avx512vbmi")
        && is_x86_feature_detected!("gfni")
});
#[cfg(test)]
static FORCE_AVX2: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
fn iq512() -> bool {
    #[cfg(test)]
    if FORCE_AVX2.load(std::sync::atomic::Ordering::Relaxed) {
        return false;
    }
    *IQ512
}

/// rows_iq512's control vectors (vpermb / vpermi2b / vpermw / vpermd indices, variable shifts)
#[repr(C, align(64))]
struct V64([u8; 64]);
/// byte of the 16 bytes of a 64-weight chunk h holding group l's field (IQ2_XXS: idx in bytes 0-3 / 8-11, the
/// sign words in 4-7 / 12-15; the multishift output puts group l's 7 sign bits in byte l of the chunk's 2 qwords)
const fn xxs_byte(h: usize, l: usize) -> u8 {
    (16 * h + l + if l >= 4 { 4 } else { 0 }) as u8
}
/// dword i of 16, group g = 16 hp + i: byte 0 = qs[g] (table a), byte 1 = qh byte g / 4 (IQ2_S, table b)
/// or bytes 1-2 = qh word g / 4 (IQ1_S, table b)
const fn iq_ix_hi(hp: usize, word: bool) -> V64 {
    let mut t = [0u8; 64];
    let mut i = 0;
    while i < 16 {
        let g = 16 * hp + i;
        t[4 * i] = g as u8;
        if word {
            t[4 * i + 1] = (64 + 2 * (g / 4)) as u8;
            t[4 * i + 2] = (64 + 2 * (g / 4) + 1) as u8;
        } else {
            t[4 * i + 1] = (64 + g / 4) as u8;
        }
        i += 1;
    }
    V64(t)
}
/// dword lanes i32: shift right by `step` x (i % 4) (the high index bits of group i % 4 in its qh byte / word)
const fn iq_shift(step: u32) -> V64 {
    let mut t = [0u8; 64];
    let mut i = 0;
    while i < 16 {
        t[4 * i] = (step as usize * (i % 4)) as u8;
        i += 1;
    }
    V64(t)
}
/// multishift controls: group l's 7 sign bits to byte l of each qword (IQ2_XXS: the sign word's fields at bit
/// 32 + 7 l; IQ2_XS: bits 9-15 of word l)
const fn iq_ms(first: usize, step: usize) -> V64 {
    let mut t = [0u8; 64];
    let mut i = 0;
    while i < 64 {
        t[i] = (first + step * (i % 4)) as u8;
        i += 1;
    }
    V64(t)
}
/// the multishift output's sign bytes compacted: byte 8 h + l <- byte l of qword 2 h (l < 4) / l - 4 of 2 h + 1
const fn iq_sign_compact() -> V64 {
    let mut t = [0u8; 64];
    let mut b = 0;
    while b < 32 {
        t[b] = xxs_byte(b / 8, b % 8);
        b += 1;
    }
    V64(t)
}
/// vpermd: lanes 0-7 <- dword `a`, 8-15 <- `b`
const fn iq_dw2(a: u8, b: u8) -> V64 {
    let mut t = [0u8; 64];
    let mut i = 0;
    while i < 16 {
        t[4 * i] = if i < 8 { a } else { b };
        i += 1;
    }
    V64(t)
}
/// vpermb (dword lanes, bytes 1-3 masked to zero): lane i <- byte 4 h + i / 4 (a scale nibble per 16 weights)
const fn iq_sc16(h: usize) -> V64 {
    let mut t = [0u8; 64];
    let mut i = 0;
    while i < 16 {
        t[4 * i] = (4 * h + i / 4) as u8;
        i += 1;
    }
    V64(t)
}
static IQ_IX_S: [V64; 2] = [iq_ix_hi(0, false), iq_ix_hi(1, false)];
static IQ_IX_1S: [V64; 2] = [iq_ix_hi(0, true), iq_ix_hi(1, true)];
static IQ_SH_S: V64 = iq_shift(2);
static IQ_SH_1S: V64 = iq_shift(3);
/// IQ1_M: dword i, group g = 16 hp + i: byte 0 = qs[g] (table a), byte 1 = qh byte g / 2 (table b), whose
/// nibble g % 2 holds the group's 3 high index bits
const fn iq_ix_1m(hp: usize) -> V64 {
    let mut t = [0u8; 64];
    let mut i = 0;
    while i < 16 {
        let g = 16 * hp + i;
        t[4 * i] = g as u8;
        t[4 * i + 1] = (64 + g / 2) as u8;
        i += 1;
    }
    V64(t)
}
/// IQ1_M dword-lane tables: kind 0 = srlv count to a group's qh nibble, 1 = vpermd to block i's scale
/// word, 2 = srlv count to its 3 bits, 3 = vpermd from chunk h's lane i to block 4 h + i / 4
const fn iq1m_tab(kind: u8, h: usize) -> V64 {
    let mut t = [0u8; 64];
    let mut i = 0;
    while i < 16 {
        t[4 * i] = match kind {
            0 => 4 * (i % 2),
            1 => i / 4,
            2 => 3 * (i % 4),
            _ => 4 * h + i / 4,
        } as u8;
        i += 1;
    }
    V64(t)
}
static IQ_IX_1M: [V64; 2] = [iq_ix_1m(0), iq_ix_1m(1)];
static IQ_SH_1M: V64 = iq1m_tab(0, 0);
static IQ1M_SCW: V64 = iq1m_tab(1, 0);
static IQ1M_SCSH: V64 = iq1m_tab(2, 0);
static IQ1M_SL: [V64; 4] = [iq1m_tab(3, 0), iq1m_tab(3, 1), iq1m_tab(3, 2), iq1m_tab(3, 3)];
static IQ_MS_XXS: V64 = iq_ms(32, 7);
static IQ_MS_XS: V64 = iq_ms(9, 16);
static IQ_SGN: V64 = iq_sign_compact();
static IQ_SC_XXS: [V64; 4] = [iq_dw2(0, 2), iq_dw2(4, 6), iq_dw2(8, 10), iq_dw2(12, 14)];
static IQ_SC32: [V64; 4] = [iq_dw2(0, 1), iq_dw2(2, 3), iq_dw2(4, 5), iq_dw2(6, 7)];
static IQ_SD_1S: [V64; 4] = [iq_dw2(8, 9), iq_dw2(10, 11), iq_dw2(12, 13), iq_dw2(14, 15)];
static IQ_SC16: [V64; 4] = [iq_sc16(0), iq_sc16(1), iq_sc16(2), iq_sc16(3)];
static Q2K_SH: [V64; 2] = [iq_dw2(0, 2), iq_dw2(4, 6)];
/// codebook entry -> 16-bit code, 2 bits per weight: the index of its byte in `lv` (the IQ2 magnitudes 0x08, 0x19, 0x2b)
const fn iq_code(e: u64, lv: [u8; 3]) -> u16 {
    let mut c = 0u16;
    let mut b = 0;
    while b < 8 {
        let v = (e >> (8 * b)) as u8;
        c |= if v == lv[0] {
            0
        } else if v == lv[1] {
            1
        } else if v == lv[2] {
            2
        } else {
            panic!("IQ grid outside its three levels")
        } << (2 * b);
        b += 1;
    }
    c
}
const IQ2_LV: [u8; 3] = [0x08, 0x19, 0x2b];
/// IQ2_XXS / IQ2_XS codes, 32 per vector register (looked up by vpermi2w)
const fn iq2_codes(grid: &[u64]) -> [V64; 16] {
    let mut t = [const { V64([0; 64]) }; 16];
    let mut i = 0;
    while i < grid.len() {
        let c = iq_code(grid[i], IQ2_LV);
        t[i / 32].0[2 * (i % 32)] = c as u8;
        t[i / 32].0[2 * (i % 32) + 1] = (c >> 8) as u8;
        i += 1;
    }
    t
}
static IQ2XXS_CODES: [V64; 16] = iq2_codes(&crate::iq_tables::IQ2XXS_GRID);
static IQ2XS_CODES: [V64; 16] = iq2_codes(&crate::iq_tables::IQ2XS_GRID);

/// IQ3_XXS's four grid magnitudes fit in a 12-bit code (three bits per weight).
/// Reuse the register-resident 256-entry word lookup, twice for the block's 64 indices.
const IQ3_LV: [u8; 8] = [4, 12, 20, 28, 36, 44, 52, 62];
const fn iq3_codes() -> [V64; 16] {
    let mut t = [const { V64([0; 64]) }; 16];
    let mut i = 0;
    while i < 256 {
        let mut c = 0u16;
        let mut b = 0;
        while b < 4 {
            let v = (crate::iq_tables::IQ3XXS_GRID[i] >> (8 * b)) as u8;
            let code = v >> 3;
            if code > 7 || v != IQ3_LV[code as usize] {
                panic!("IQ3 grid outside its eight levels");
            }
            c |= (code as u16) << (3 * b);
            b += 1;
        }
        t[i / 32].0[2 * (i % 32)] = c as u8;
        t[i / 32].0[2 * (i % 32) + 1] = (c >> 8) as u8;
        i += 1;
    }
    t
}
static IQ3XXS_CODES: [V64; 16] = iq3_codes();
/// Word i's low byte <- index 32 h + i; high bytes are zeroed by the lookup's mask.
static IQ3_IXW: [V64; 2] = {
    let mut t = [const { V64([0; 64]) }; 2];
    let mut h = 0;
    while h < 2 {
        let mut i = 0;
        while i < 32 {
            t[h].0[2 * i] = (32 * h + i) as u8;
            i += 1;
        }
        h += 1;
    }
    t
};
/// Dword 2 l <- pair of codes 16 h + 2 l, 16 h + 2 l + 1, into qword l's low dword.
static IQ3_EXP: [V64; 2] = {
    let mut t = [const { V64([0; 64]) }; 2];
    let mut h = 0;
    while h < 2 {
        let mut l = 0;
        while l < 8 {
            t[h].0[8 * l] = (8 * h + l) as u8;
            l += 1;
        }
        h += 1;
    }
    t
};
/// Two sign/scale words per qword; compact four 7-bit sign fields from each word to bytes.
static IQ3_MS_SGN: V64 = {
    let mut t = [0u8; 64];
    let mut i = 0;
    while i < 64 {
        t[i] = (32 * (i % 8 / 4) + 7 * (i % 4)) as u8;
        i += 1;
    }
    V64(t)
};
/// Two 12-bit codes in the low words of each qword -> eight 3-bit magnitude indices.
static IQ3_MS_3B: V64 = {
    let mut t = [0u8; 64];
    let mut i = 0;
    while i < 64 {
        t[i] = [0, 3, 6, 9, 16, 19, 22, 25][i % 8];
        i += 1;
    }
    V64(t)
};
static IQ3_LEVELS: V64 = {
    let mut t = [0u8; 64];
    let mut i = 0;
    while i < 64 {
        t[i] = IQ3_LV[i & 7];
        i += 1;
    }
    V64(t)
};
/// IQ2_S / IQ1_S codes for dword gathers at scale 2 (one u16 of padding: the last entry's dword reads past it);
/// IQ1_S's code of a weight is g + 1
const fn iq_codes16<const N: usize>(grid: &[u64], lv: [u8; 3]) -> [u16; N] {
    let mut t = [0u16; N];
    let mut i = 0;
    while i < grid.len() {
        t[i] = iq_code(grid[i], lv);
        i += 1;
    }
    t
}
static IQ2S_CODES: [u16; 1025] = iq_codes16(&crate::iq_tables::IQ2S_GRID, IQ2_LV);
static IQ1S_CODES: [u16; 2049] = iq_codes16(&crate::iq_tables::IQ1S_GRID, [0xFF, 0x00, 0x01]);
/// vpermw: word 4 l (qword l's low word) <- the gathered code of group 8 (h % 2) + l (the low word of its dword)
const fn iq_expg(h: usize) -> V64 {
    let mut t = [0u8; 64];
    let mut l = 0;
    while l < 8 {
        t[8 * l] = (2 * (8 * h + l)) as u8;
        l += 1;
    }
    V64(t)
}
static IQ_EXPG: [V64; 2] = [iq_expg(0), iq_expg(1)];
/// word i (group i of the block) <- IQ2_XXS index byte (vpermb, high bytes masked to zero)
static IQ_IXW_XXS: V64 = {
    let mut t = [0u8; 64];
    let mut i = 0;
    while i < 32 {
        t[2 * i] = xxs_byte(i / 8, i % 8);
        i += 1;
    }
    V64(t)
};
/// vpermw: word 4 l (qword l's low word) <- code 8 h + l
const fn iq_exp(h: usize) -> V64 {
    let mut t = [0u8; 64];
    let mut l = 0;
    while l < 8 {
        t[8 * l] = (8 * h + l) as u8;
        l += 1;
    }
    V64(t)
}
static IQ_EXP: [V64; 4] = [iq_exp(0), iq_exp(1), iq_exp(2), iq_exp(3)];
/// multishift: byte b of each qword <- bits 2 b.. (weight b's 2-bit level in the low bits)
static IQ_MS_2B: V64 = iq_ms_2b();
const fn iq_ms_2b() -> V64 {
    let mut t = [0u8; 64];
    let mut i = 0;
    while i < 64 {
        t[i] = (2 * (i % 8)) as u8;
        i += 1;
    }
    V64(t)
}
/// vpermb table: byte i = the IQ2 magnitude of code i & 3
static IQ_LEVELS: V64 = {
    let mut t = [0u8; 64];
    let mut i = 0;
    while i < 64 {
        t[i] = [0x08, 0x19, 0x2b, 0][i & 3];
        i += 1;
    }
    V64(t)
};

/// the IQ kernels on AVX-512 (VBMI, GFNI), each 256-block decoded at once in vector registers. Codebook
/// entries as 16-bit codes (2 bits per weight, three levels): IQ2_XXS / IQ2_XS look them up in registers (vpermi2w
/// per 64 entries + blends: no gather), IQ2_S / IQ1_S by two 16-lane dword gathers per block (measured: four 8-lane
/// qword gathers of the entries as bytes, skipping the expansion below, are slower); per 64 weights one vpermw +
/// multishift expands the 8 codes to bytes. IQ2: a vpermb to the magnitudes; IQ2_XXS / IQ2_XS sign fields: one
/// multishift, their parity bits by one GF(2) affine (bit 7 = the parity of bits 0-6), one compaction vpermb; IQ2_S's
/// sign bytes as they are. The 64 signs negate the activations by mask, one 512-bit VNNI dot per 64 weights, the
/// sub-scales as dword lanes (one vpermd / vpermb per 64 weights) applied by vpdpwssd (the dot fits in 16 bits:
/// |4 x 43 x 128| < 2^15; the scale's high word is 0). IQ1_S, w = 8 g + delta, code u = g + 1:
/// sc w . x = 8 sc u . x + sc (delta - 8) (1 . x): two VNNI dots and two vpdpwssd per 64 weights, no sign work.
/// The same integer sums per dword lane as the previous kernels (0e26a3a; bit-identical f32 results; the test
/// iq512_lane_sums_exact) and the same integer sums as rows_iq (results differ only in the f32 summation order).
/// IQ3_XXS uses the same sign parity and VNNI accumulation, two 12-bit grid codes per eight weights, and d / 4.
/// Its largest unscaled dword dot still fits i16: 4 * 62 * 128 < 2^15. IQ1_M as IQ1_S with a scale per 16
/// weights (dword lanes 4 m..4 m + 3) and a delta per 8 (lanes 2 k, 2 k + 1, by mask), d from the scale words.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx512vbmi,gfni,bmi2,avx2,avxvnni,fma,f16c")]
unsafe fn rows_iq512<const TY: u32, const T: usize>(w: &[u8], nr: usize, cols: usize, tp: &[Tok; MAX_T], out: *mut f32, os: usize) {
    let bs = match TY {
        16 => 66,
        17 => 74,
        18 => 98,
        19 => 50,
        29 => 56,
        _ => 82,
    };
    let codes16: *const i32 = if TY == 19 || TY == 29 { IQ1S_CODES.as_ptr() } else { IQ2S_CODES.as_ptr() } as *const i32;
    let gather = |ix: __m512i| unsafe { _mm512_i32gather_epi32::<2>(ix, codes16) };
    let rb = cols / 256 * bs;
    let cv = |v: &V64| unsafe { _mm512_load_si512(v.0.as_ptr() as *const _) };
    // GF(2) matrix per byte: bits 0-6 kept, bit 7 = parity of bits 0-6 (ggml's ksigns)
    let parity = _mm256_set1_epi64x(0x0102_0408_1020_407F);
    for r in 0..nr {
        let mut acc = [_mm512_setzero_ps(); T];
        for blk in 0..cols / 256 {
            unsafe {
                let p = w.as_ptr().add(r * rb + bs * blk);
                let mut sg = [0u64; 4];
                // IQ1_M: bit k = group k's delta is negative
                let mut dm = 0u32;
                // ix: the block's codes (IQ2_S / IQ1_S: gathered, groups 0-15 / 16-31); scv: sub-scale source
                let (ix, scv) = match TY {
                    16 => {
                        let v = _mm512_loadu_si512(p.add(2) as *const _);
                        let s = _mm512_permutexvar_epi8(cv(&IQ_SGN), _mm512_multishift_epi64_epi8(cv(&IQ_MS_XXS), v));
                        _mm256_storeu_si256(sg.as_mut_ptr() as *mut __m256i, _mm256_gf2p8affine_epi64_epi8::<0>(_mm512_castsi512_si256(s), parity));
                        let ls = _mm512_srli_epi64::<60>(v);
                        let wi = _mm512_maskz_permutexvar_epi8(0x5555_5555_5555_5555, cv(&IQ_IXW_XXS), v);
                        ([iq_lookup::<4>(wi, &IQ2XXS_CODES), _mm512_setzero_si512()], _mm512_add_epi32(_mm512_add_epi32(ls, ls), _mm512_set1_epi32(1)))
                    }
                    17 => {
                        let v = _mm512_loadu_si512(p.add(2) as *const _);
                        let s = _mm512_permutexvar_epi8(cv(&IQ_SGN), _mm512_multishift_epi64_epi8(cv(&IQ_MS_XS), v));
                        _mm256_storeu_si256(sg.as_mut_ptr() as *mut __m256i, _mm256_gf2p8affine_epi64_epi8::<0>(_mm512_castsi512_si256(s), parity));
                        let wi = _mm512_and_si512(v, _mm512_set1_epi16(511));
                        ([iq_lookup::<8>(wi, &IQ2XS_CODES), _mm512_setzero_si512()], sc_nibbles((p.add(66) as *const u64).read_unaligned()))
                    }
                    18 => {
                        let v = _mm512_loadu_si512(p.add(2) as *const _);
                        let signs = _mm256_loadu_si256(p.add(66) as *const __m256i);
                        let s = _mm512_multishift_epi64_epi8(cv(&IQ3_MS_SGN), _mm512_castsi256_si512(signs));
                        _mm256_storeu_si256(sg.as_mut_ptr() as *mut __m256i, _mm256_gf2p8affine_epi64_epi8::<0>(_mm512_castsi512_si256(s), parity));
                        let ls = _mm256_srli_epi32::<28>(signs);
                        let sc = _mm256_add_epi32(_mm256_add_epi32(ls, ls), _mm256_set1_epi32(1));
                        let wi = |h: usize| _mm512_maskz_permutexvar_epi8(0x5555_5555_5555_5555, cv(&IQ3_IXW[h]), v);
                        ([iq_lookup::<4>(wi(0), &IQ3XXS_CODES), iq_lookup::<4>(wi(1), &IQ3XXS_CODES)], _mm512_castsi256_si512(sc))
                    }
                    22 => {
                        let a = _mm512_loadu_si512(p.add(2) as *const _);
                        let b = _mm512_castsi128_si512(_mm_loadu_si128(p.add(66) as *const __m128i));
                        for (h, s) in sg.iter_mut().enumerate() {
                            *s = (p.add(34 + 8 * h) as *const u64).read_unaligned();
                        }
                        let ix = |hp: usize| {
                            let dw = _mm512_maskz_permutex2var_epi8(0x3333_3333_3333_3333, a, cv(&IQ_IX_S[hp]), b);
                            let hi = _mm512_srlv_epi32(dw, cv(&IQ_SH_S));
                            _mm512_and_si512(_mm512_ternarylogic_epi32::<0xE4>(dw, hi, _mm512_set1_epi32(0xFF)), _mm512_set1_epi32(0x3FF))
                        };
                        ([gather(ix(0)), gather(ix(1))], sc_nibbles((p.add(74) as *const u64).read_unaligned()))
                    }
                    29 => {
                        let a = _mm512_castsi256_si512(_mm256_loadu_si256(p as *const __m256i));
                        let b = _mm512_castsi128_si512(_mm_loadu_si128(p.add(32) as *const __m128i));
                        let ix = |hp: usize| {
                            let dw = _mm512_maskz_permutex2var_epi8(0x3333_3333_3333_3333, a, cv(&IQ_IX_1M[hp]), b);
                            let hi = _mm512_srlv_epi32(dw, cv(&IQ_SH_1M));
                            _mm512_and_si512(_mm512_ternarylogic_epi32::<0xE4>(dw, hi, _mm512_set1_epi32(0xFF)), _mm512_set1_epi32(0x7FF))
                        };
                        let qh = |o: usize| (p.add(32 + o) as *const u64).read_unaligned();
                        dm = _pext_u64(qh(0), 0x8888_8888_8888_8888) as u32 | (_pext_u64(qh(8), 0x8888_8888_8888_8888) as u32) << 16;
                        // dword m = 2 s + 1 of 16-weight block m: word m / 4, bits 3 (m % 4)
                        let sw = _mm512_castsi128_si512(_mm_cvtepu16_epi32(_mm_loadl_epi64(p.add(48) as *const __m128i)));
                        let s = _mm512_and_si512(_mm512_srlv_epi32(_mm512_permutexvar_epi32(cv(&IQ1M_SCW), sw), cv(&IQ1M_SCSH)), _mm512_set1_epi32(7));
                        ([gather(ix(0)), gather(ix(1))], _mm512_add_epi32(_mm512_add_epi32(s, s), _mm512_set1_epi32(1)))
                    }
                    _ => {
                        let a = _mm512_castsi256_si512(_mm256_loadu_si256(p.add(2) as *const __m256i));
                        let q = _mm_loadu_si128(p.add(34) as *const __m128i);
                        let b = _mm512_castsi128_si512(q);
                        let ix = |hp: usize| {
                            let dw = _mm512_maskz_permutex2var_epi8(0x7777_7777_7777_7777, a, cv(&IQ_IX_1S[hp]), b);
                            let hi = _mm512_srlv_epi32(dw, cv(&IQ_SH_1S));
                            _mm512_and_si512(_mm512_ternarylogic_epi32::<0xE4>(dw, hi, _mm512_set1_epi32(0xFF)), _mm512_set1_epi32(0x7FF))
                        };
                        // dwords 0-7: 8 sc, 8-15: sc (delta - 8) in the low word (delta = -1 where bit 15 of qh is set)
                        let ls = _mm256_and_si256(_mm256_srli_epi32::<12>(_mm256_cvtepu16_epi32(q)), _mm256_set1_epi32(7));
                        let sc = _mm256_add_epi32(_mm256_add_epi32(ls, ls), _mm256_set1_epi32(1));
                        let sc8 = _mm256_slli_epi32::<3>(sc);
                        let m = _mm256_srai_epi32::<31>(_mm256_cvtepi16_epi32(q));
                        let sd = _mm256_sub_epi32(_mm256_sub_epi32(_mm256_xor_si256(sc, m), m), sc8);
                        ([gather(ix(0)), gather(ix(1))], _mm512_inserti64x4::<1>(_mm512_castsi256_si512(sc8), _mm256_and_si256(sd, _mm256_set1_epi32(0xFFFF))))
                    }
                };
                let mut is = [_mm512_setzero_si512(); T];
                for h in 0..4 {
                    // the 8 codes of chunk h to the low words of 8 qwords, each weight's 2 bits to the low bits of its byte
                    let q = match TY {
                        16 | 17 => _mm512_permutexvar_epi16(cv(&IQ_EXP[h]), ix[0]),
                        18 => _mm512_maskz_permutexvar_epi32(0x5555, cv(&IQ3_EXP[h % 2]), ix[h / 2]),
                        _ => _mm512_permutexvar_epi16(cv(&IQ_EXPG[h % 2]), ix[h / 2]),
                    };
                    let m = _mm512_multishift_epi64_epi8(cv(if TY == 18 { &IQ3_MS_3B } else { &IQ_MS_2B }), q);
                    if TY == 29 {
                        let u = _mm512_and_si512(m, _mm512_set1_epi8(3));
                        // lane i: scale of block 4 h + i / 4, delta of group 8 h + i / 2
                        let s = _mm512_permutexvar_epi32(cv(&IQ1M_SL[h]), scv);
                        let s8 = _mm512_slli_epi32::<3>(s);
                        let g8 = (dm >> (8 * h)) & 0xFF;
                        let kneg = (_pdep_u32(g8, 0x5555) | _pdep_u32(g8, 0xAAAA)) as __mmask16;
                        let base = _mm512_sub_epi32(s, s8);
                        let sd = _mm512_and_si512(_mm512_mask_sub_epi32(base, kneg, base, _mm512_add_epi32(s, s)), _mm512_set1_epi32(0xFFFF));
                        for j in 0..T {
                            let x = _mm512_loadu_si512(tp[j].x.add(256 * blk + 64 * h) as *const _);
                            let z = _mm512_setzero_si512();
                            let gx = _mm512_dpbusd_epi32(z, u, x);
                            let sx = _mm512_dpbusd_epi32(z, _mm512_set1_epi8(1), x);
                            is[j] = _mm512_dpwssd_epi32(_mm512_dpwssd_epi32(is[j], gx, s8), sx, sd);
                        }
                        continue;
                    }
                    if TY == 19 {
                        let u = _mm512_and_si512(m, _mm512_set1_epi8(3));
                        let (s8, sd) = (_mm512_permutexvar_epi32(cv(&IQ_SC32[h]), scv), _mm512_permutexvar_epi32(cv(&IQ_SD_1S[h]), scv));
                        for j in 0..T {
                            let x = _mm512_loadu_si512(tp[j].x.add(256 * blk + 64 * h) as *const _);
                            let z = _mm512_setzero_si512();
                            let gx = _mm512_dpbusd_epi32(z, u, x);
                            let sx = _mm512_dpbusd_epi32(z, _mm512_set1_epi8(1), x);
                            is[j] = _mm512_dpwssd_epi32(_mm512_dpwssd_epi32(is[j], gx, s8), sx, sd);
                        }
                        continue;
                    }
                    let (mag, k) = (_mm512_permutexvar_epi8(m, cv(if TY == 18 { &IQ3_LEVELS } else { &IQ_LEVELS })), sg[h]);
                    let sc = match TY {
                        16 => _mm512_permutexvar_epi32(cv(&IQ_SC_XXS[h]), scv),
                        18 => _mm512_permutexvar_epi32(cv(&IQ_SC32[h]), scv),
                        _ => _mm512_maskz_permutexvar_epi8(0x1111_1111_1111_1111, cv(&IQ_SC16[h]), scv),
                    };
                    for j in 0..T {
                        let x = _mm512_loadu_si512(tp[j].x.add(256 * blk + 64 * h) as *const _);
                        let xs = _mm512_mask_sub_epi8(x, k, _mm512_setzero_si512(), x);
                        is[j] = _mm512_dpwssd_epi32(is[j], _mm512_dpbusd_epi32(_mm512_setzero_si512(), mag, xs), sc);
                    }
                }
                let d = if TY == 29 { f16_bits(crate::formats::iq1m_d_bits(std::slice::from_raw_parts(p, 56))) } else { f16_ld(p) } * if TY == 18 { 0.25 } else { 0.125 };
                for j in 0..T {
                    acc[j] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(is[j]), _mm512_set1_ps(d * *tp[j].d.add(blk)), acc[j]);
                }
            }
        }
        for j in 0..T {
            unsafe { *out.add(j * os + r) = _mm512_reduce_add_ps(acc[j]) };
        }
    }
}

/// 32 codebook lookups (word indices `wi`) from 12/16-bit codes held in vector registers: one vpermi2w per
/// 64 entries, then blends on index bits 6, 7 (and 8 for IQ2_XS's 512 entries, NP = 8).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
#[inline]
fn iq_lookup<const NP: usize>(wi: __m512i, codes: &[V64; 16]) -> __m512i {
    let cv = |v: &V64| unsafe { _mm512_load_si512(v.0.as_ptr() as *const _) };
    let c = |m: usize| _mm512_permutex2var_epi16(cv(&codes[2 * m]), wi, cv(&codes[2 * m + 1]));
    let k6 = _mm512_test_epi16_mask(wi, _mm512_set1_epi16(0x40));
    let k7 = _mm512_test_epi16_mask(wi, _mm512_set1_epi16(0x80));
    let quad = |m: usize| _mm512_mask_blend_epi16(k7, _mm512_mask_blend_epi16(k6, c(m), c(m + 1)), _mm512_mask_blend_epi16(k6, c(m + 2), c(m + 3)));
    if NP == 4 { quad(0) } else { _mm512_mask_blend_epi16(_mm512_test_epi16_mask(wi, _mm512_set1_epi16(0x100)), quad(0), quad(4)) }
}

/// IQ2_XS / IQ2_S scale bytes (a nibble per 16 weights) -> bytes 2 n + 1 in weight order
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,sse2")]
#[inline]
fn sc_nibbles(c: u64) -> __m512i {
    let x = _mm_cvtsi64_si128(c as i64);
    let m = _mm_set1_epi8(15);
    let n = _mm_unpacklo_epi8(_mm_and_si128(x, m), _mm_and_si128(_mm_srli_epi16::<4>(x), m));
    _mm512_castsi128_si512(_mm_add_epi8(_mm_add_epi8(n, n), _mm_set1_epi8(1)))
}

macro_rules! iq512_kernel {
    ($name:ident, $ty:literal) => {
        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx512vbmi,gfni,bmi2,avx2,avxvnni,fma,f16c")]
        unsafe fn $name<const T: usize>(w: &[u8], nr: usize, cols: usize, tp: &[Tok; MAX_T], out: *mut f32, os: usize) {
            unsafe { rows_iq512::<$ty, T>(w, nr, cols, tp, out, os) }
        }
    };
}
iq512_kernel!(rows_iq2_xxs_512, 16);
iq512_kernel!(rows_iq2_xs_512, 17);
iq512_kernel!(rows_iq3_xxs_512, 18);
iq512_kernel!(rows_iq1_s_512, 19);
iq512_kernel!(rows_iq1_m_512, 29);
iq512_kernel!(rows_iq2_s_512, 22);

/// [qwen4exp] IQ4_XS sub-block u's scale d * (ls - 32) (formats::dequant_row's f32 product, exact)
#[inline]
fn iq4xs_scale(b: &[u8], u: usize) -> f32 {
    let ls = ((b[4 + u / 2] >> (4 * (u % 2))) & 15) as i32 | ((u16::from_le_bytes([b[2], b[3]]) as i32 >> (2 * u)) & 3) << 4;
    crate::formats::f16_at(b, 0) * (ls - 32) as f32
}

/// [qwen4exp] IQ4_NL (XS = false: 18-byte blocks of 32) / IQ4_XS (XS = true: 136-byte blocks of 256, eight 32-weight
/// sub-blocks): rows_mxfp4 with the kvalues_iq4nl shuffle (int8 -127..113, so |w| fits the u8 operand) and the f32
/// scale per 32 weights (d, or d (ls - 32)). Weight blocks end at cols, so cols % 32 (NL) / 256 (XS) == 0 suffices.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avxvnni,fma,f16c")]
unsafe fn rows_iq4<const XS: bool, const T: usize>(w: &[u8], nr: usize, cols: usize, tp: &[Tok; MAX_T], out: *mut f32, os: usize) {
    let rb = if XS { cols / 256 * 136 } else { cols / 32 * 18 };
    let lut = _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(crate::formats::KV_IQ4NL.as_ptr() as *const __m128i) });
    let m4 = _mm256_set1_epi8(15);
    for r in 0..nr {
        let row = &w[r * rb..(r + 1) * rb];
        let mut acc = [_mm256_setzero_ps(); T];
        for b in 0..cols / 32 {
            unsafe {
                let (qs, dl) = if XS {
                    let blk = &row[136 * (b / 8)..136 * (b / 8) + 136];
                    (blk.as_ptr().add(8 + 16 * (b % 8)), iq4xs_scale(blk, b % 8))
                } else {
                    (row.as_ptr().add(18 * b + 2), f16_ld(row.as_ptr().add(18 * b)))
                };
                let c = _mm_loadu_si128(qs as *const __m128i);
                let q = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(c, 4), c), m4));
                let aq = _mm256_sign_epi8(q, q);
                let dw = _mm256_set1_ps(dl);
                for j in 0..T {
                    let t = &tp[j];
                    let xs = _mm256_sign_epi8(ld(t.x.add(32 * b)), q);
                    let s = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), aq, xs);
                    acc[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s), _mm256_mul_ps(dw, _mm256_broadcast_ss(&*t.d.add(b / 8))), acc[j]);
                }
            }
        }
        for j in 0..T {
            unsafe { *out.add(j * os + r) = hsum(acc[j]) };
        }
    }
}

/// [qwen4exp] AVX-512 IQ4_NL / IQ4_XS: four 32-weight blocks (128 weights) per step, 128-bit lane i = block i: one zmm
/// of low-nibble codes (weights 0..15 of each block), one of high (16..31), the activations regrouped to match by a
/// qword permute; kv by vpshufb, |w| x sign(x, w) (masked negate) by VNNI, f32 scale per lane. Needs cols % 128 == 0
/// (else rows_iq4); the same integer block sums as rows_iq4 (f32 summation order differs).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx2,avxvnni,fma,f16c")]
unsafe fn rows_iq4_512<const XS: bool, const T: usize>(w: &[u8], nr: usize, cols: usize, tp: &[Tok; MAX_T], out: *mut f32, os: usize) {
    let rb = if XS { cols / 256 * 136 } else { cols / 32 * 18 };
    let lut = _mm512_broadcast_i32x4(unsafe { _mm_loadu_si128(crate::formats::KV_IQ4NL.as_ptr() as *const __m128i) });
    let m4 = _mm512_set1_epi8(15);
    let (ilo, ihi) = (_mm512_setr_epi64(0, 1, 4, 5, 8, 9, 12, 13), _mm512_setr_epi64(2, 3, 6, 7, 10, 11, 14, 15));
    for r in 0..nr {
        let row = &w[r * rb..(r + 1) * rb];
        let mut acc = [_mm512_setzero_ps(); T];
        for p in 0..cols / 128 {
            unsafe {
                let (c, sc) = if XS {
                    let blk = &row[136 * (p / 2)..136 * (p / 2) + 136];
                    let u0 = 4 * (p % 2);
                    let s = |i: usize| iq4xs_scale(blk, u0 + i);
                    (_mm512_loadu_si512(blk.as_ptr().add(8 + 64 * (p % 2)) as *const _), [s(0), s(1), s(2), s(3)])
                } else {
                    let b = |i: usize| row.as_ptr().add(18 * (4 * p + i));
                    let l = |i: usize| _mm_loadu_si128(b(i).add(2) as *const __m128i);
                    let v = _mm512_inserti64x4::<1>(
                        _mm512_castsi256_si512(_mm256_set_m128i(l(1), l(0))),
                        _mm256_set_m128i(l(3), l(2)),
                    );
                    (v, [f16_ld(b(0)), f16_ld(b(1)), f16_ld(b(2)), f16_ld(b(3))])
                };
                let qa = _mm512_shuffle_epi8(lut, _mm512_and_si512(c, m4));
                let qb = _mm512_shuffle_epi8(lut, _mm512_and_si512(_mm512_srli_epi16::<4>(c), m4));
                let (aa, ab) = (_mm512_abs_epi8(qa), _mm512_abs_epi8(qb));
                let (na, nb) = (_mm512_movepi8_mask(qa), _mm512_movepi8_mask(qb));
                let scl = _mm512_setr_ps(
                    sc[0], sc[0], sc[0], sc[0], sc[1], sc[1], sc[1], sc[1], sc[2], sc[2], sc[2], sc[2], sc[3], sc[3], sc[3], sc[3],
                );
                for j in 0..T {
                    let t = &tp[j];
                    let x = t.x.add(128 * p);
                    let (x0, x1) = (_mm512_loadu_si512(x as *const _), _mm512_loadu_si512(x.add(64) as *const _));
                    let (xa, xb) = (_mm512_permutex2var_epi64(x0, ilo, x1), _mm512_permutex2var_epi64(x0, ihi, x1));
                    let z = _mm512_setzero_si512();
                    let s = _mm512_dpbusd_epi32(z, aa, _mm512_mask_sub_epi8(xa, na, z, xa));
                    let s = _mm512_dpbusd_epi32(s, ab, _mm512_mask_sub_epi8(xb, nb, z, xb));
                    acc[j] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(s), _mm512_mul_ps(scl, _mm512_set1_ps(*t.d.add(p / 2))), acc[j]);
                }
            }
        }
        for j in 0..T {
            unsafe { *out.add(j * os + r) = _mm512_reduce_add_ps(acc[j]) };
        }
    }
}

macro_rules! iq4_kernel {
    ($name:ident, $name512:ident, $xs:literal) => {
        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = "avx2,avxvnni,fma,f16c")]
        unsafe fn $name<const T: usize>(w: &[u8], nr: usize, cols: usize, tp: &[Tok; MAX_T], out: *mut f32, os: usize) {
            unsafe { rows_iq4::<$xs, T>(w, nr, cols, tp, out, os) }
        }
        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx2,avxvnni,fma,f16c")]
        unsafe fn $name512<const T: usize>(w: &[u8], nr: usize, cols: usize, tp: &[Tok; MAX_T], out: *mut f32, os: usize) {
            unsafe { rows_iq4_512::<$xs, T>(w, nr, cols, tp, out, os) }
        }
    };
}
iq4_kernel!(rows_iq4_nl, rows_iq4_nl_512, false);
iq4_kernel!(rows_iq4_xs, rows_iq4_xs_512, true);

#[cfg(test)]
pub mod tests {
    use super::*;
    use half::f16;

    pub struct Rng(pub u64);
    impl Rng {
        pub fn u64(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        pub fn f32(&mut self) -> f32 {
            (self.u64() >> 40) as f32 / (1u64 << 24) as f32
        }
        pub fn normal(&mut self) -> f32 {
            let (a, b) = (self.f32().max(1e-7), self.f32());
            (-2.0 * a.ln()).sqrt() * (std::f32::consts::TAU * b).cos()
        }
    }

    /// Random rows: random codes, fp16 scales in a sane range.
    pub fn rand_rows(ty: GType, nr: usize, cols: usize, rng: &mut Rng) -> Vec<u8> {
        let mut v: Vec<u8> = (0..ty.row_bytes(cols) * nr).map(|_| rng.u64() as u8).collect();
        fix_scales(ty, &mut v, rng);
        v
    }

    pub fn fix_scales(ty: GType, v: &mut [u8], rng: &mut Rng) {
        if ty == GType::Mxfp4 {
            // E8M0 2^(e - 127) for e in 118..126: the checkpoint's scale range
            for blk in v.chunks_exact_mut(17) {
                blk[0] = 118 + (rng.u64() % 8) as u8;
            }
            return;
        }
        let (_, bs) = ty.block();
        if ty == GType::Iq1M {
            // d's 16 bits in the top nibbles of the 4 scale words
            for blk in v.chunks_exact_mut(bs) {
                let d = f16::from_f32(0.004 * (0.5 + rng.f32())).to_bits();
                for i in 0..4 {
                    let w = (u16::from_le_bytes([blk[48 + 2 * i], blk[49 + 2 * i]]) & 0x0fff) | ((d >> (4 * i)) & 15) << 12;
                    blk[48 + 2 * i..50 + 2 * i].copy_from_slice(&w.to_le_bytes());
                }
            }
            return;
        }
        let at = match ty {
            GType::Q2_0 | GType::Q8_0 | GType::Iq2Xxs | GType::Iq2Xs | GType::Iq3Xxs | GType::Iq2S | GType::Iq1S | GType::Iq4Nl | GType::Iq4Xs => 0,
            GType::Ptq1_0 => 26,
            GType::Q2K => 80,
            GType::Q3K => 108,
            _ => unreachable!(),
        };
        let range = match ty {
            GType::Q2K | GType::Q3K => 0.002,
            GType::Iq2Xxs | GType::Iq2Xs | GType::Iq3Xxs | GType::Iq2S | GType::Iq1S | GType::Iq1M | GType::Iq4Nl => 0.004,
            GType::Iq4Xs => 0.0002,
            _ => 0.05,
        };
        for blk in v.chunks_exact_mut(bs) {
            let d = f16::from_f32(range * (0.5 + rng.f32()));
            blk[at..at + 2].copy_from_slice(&d.to_le_bytes());
            if ty == GType::Q2K {
                let dm = f16::from_f32(range * (0.5 + rng.f32()));
                blk[82..84].copy_from_slice(&dm.to_le_bytes());
            }
        }
    }

    /// held by the tests whose kernel choice depends on FORCE_AVX2 (and by the ones comparing IQ results bit for bit
    /// across calls: cpu::moe's mixed_call_matches_parts)
    pub(crate) static KERNEL_CHOICE: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// KERNEL_CHOICE, also after a failed test poisoned it (and left FORCE_AVX2 set): the native kernels again
    pub(crate) fn kernel_choice() -> std::sync::MutexGuard<'static, ()> {
        let g = KERNEL_CHOICE.lock().unwrap_or_else(|e| e.into_inner());
        FORCE_AVX2.store(false, std::sync::atomic::Ordering::Relaxed);
        g
    }

    fn rel(a: &[f32], b: &[f32]) -> f64 {
        let num: f64 = a.iter().zip(b).map(|(&x, &y)| ((x - y) as f64).powi(2)).sum();
        let den: f64 = b.iter().map(|&y| (y as f64).powi(2)).sum();
        (num / den).sqrt()
    }

    pub fn f32_ref(ty: GType, rows: &[u8], cols: usize, x: &[f32]) -> Vec<f32> {
        let rb = ty.row_bytes(cols);
        let mut w = vec![0f32; cols];
        rows.chunks_exact(rb)
            .map(|row| {
                dequant_row(ty, row, &mut w);
                w.iter().zip(x).map(|(&a, &b)| a as f64 * b as f64).sum::<f64>() as f32
            })
            .collect()
    }

    #[test]
    fn kernels_match_scalar() {
        if !simd_ok() {
            println!("skipped: needs AVX2, AVX-VNNI, FMA and F16C (simd_ok)");
            return;
        }
        let _choice = kernel_choice();
        let mut rng = Rng(0x9e3779b97f4a7c15);
        // Q2_K and the IQ types twice: AVX-512 where available, then the AVX2 fallback.
        for avx2 in [false, true] {
            FORCE_AVX2.store(avx2, std::sync::atomic::Ordering::Relaxed);
            for ty in [GType::Q2_0, GType::Ptq1_0, GType::Q2K, GType::Q3K, GType::Q8_0, GType::Mxfp4, GType::Iq2Xxs, GType::Iq2Xs, GType::Iq3Xxs, GType::Iq2S, GType::Iq1S, GType::Iq1M, GType::Iq4Nl, GType::Iq4Xs] {
                if avx2 && !matches!(ty, GType::Q2K | GType::Iq2Xxs | GType::Iq2Xs | GType::Iq3Xxs | GType::Iq2S | GType::Iq1S | GType::Iq1M | GType::Iq4Nl | GType::Iq4Xs) {
                    continue;
                }
                // [qwen4exp] the types with blocks below 256 also at qwen4exp's down width 640 (padded QAct); Q2_0 also
                // at an odd number of its 64-weight blocks (the reference's, `dot_rows_sel`)
                let colsv: &[usize] = match ty {
                    GType::Q2_0 => &[5120, 2304, 640, 704],
                    GType::Iq4Nl => &[5120, 2304, 640],
                    _ => &[5120, 2304],
                };
                for &cols in colsv {
                    for t in [1usize, 3, 6, 8, 11] {
                        let nr = 37;
                        let rows = rand_rows(ty, nr, cols, &mut rng);
                        let x: Vec<f32> = (0..t * cols).map(|_| rng.normal()).collect();
                        let act = QAct::new(&x, t, cols, &[ty]);
                        let toks: Vec<usize> = (0..t).collect();
                        let (mut simd, mut sc) = (vec![0f32; t * nr], vec![0f32; t * nr]);
                        dot_rows(ty, &rows, cols, &act, &mut simd);
                        dot_rows_scalar(ty, &rows, cols, &act, &toks, &mut sc, nr);
                        let e_sc = rel(&simd, &sc);
                        let reff: Vec<f32> = (0..t)
                            .flat_map(|j| f32_ref(ty, &rows, cols, &x[j * cols..(j + 1) * cols]))
                            .collect();
                        let e_f32 = rel(&simd, &reff);
                        if t == 6 {
                            println!("{ty:?} avx2-only {avx2} cols {cols} T {t}: vs int8 scalar {e_sc:.2e}, vs f32 {e_f32:.2e}");
                        }
                        assert!(e_sc < 1e-6, "{ty:?} avx2-only {avx2} cols {cols} T {t}: {e_sc}");
                        assert!(e_f32 < 2e-2, "{ty:?} avx2-only {avx2} cols {cols} T {t}: {e_f32}");
                    }
                }
            }
        }
        FORCE_AVX2.store(false, std::sync::atomic::Ordering::Relaxed);
    }

    #[test]
    fn quantize_simd_matches_scalar() {
        let mut rng = Rng(3);
        let (t, n) = (3, 2304);
        let tys = [GType::Q2_0, GType::Ptq1_0, GType::Q3K];
        let mut x: Vec<f32> = (0..t * n).map(|_| rng.normal() * 3.0).collect();
        x[300..556].fill(0.0); // an all-zero block
        x[5] = 1e4; // an outlier
        let a = QAct::new(&x, t, n, &tys);
        let mut b = QAct::default();
        b.reset(t, n, &tys);
        let r = b.raw();
        for tok in 0..t {
            for blk in 0..n / QK {
                let xb: &[f32; QK] = x[tok * n + blk * QK..][..QK].try_into().unwrap();
                unsafe { r.quantize_block_scalar(tok, blk, xb) };
            }
        }
        assert_eq!(a.d, b.d);
        assert_eq!(a.q, b.q);
        assert_eq!(a.s16, b.s16);
        assert_eq!(a.q2, b.q2);
        assert_eq!(a.q2n, b.q2n);
        assert_eq!(a.t1, b.t1);
        assert_eq!(a.t1n, b.t1n);
    }

    /// the AVX-512 IQ kernels bit for bit against their defined integer sums: per 256-block, dword lane i
    /// sums sub-scale x integer weight x int8 activation over weights 64 h + 4 i..64 h + 4 i + 4 (h = 0..3), the lane
    /// is converted to f32 and fused-multiply-added with (d / div) x the activation scale across blocks, then the 16
    /// lanes reduced. Recover the integers from formats::dequant_row with div = 4 for IQ3_XXS, 8 otherwise.
    #[test]
    fn iq512_lane_sums_exact() {
        let _choice = kernel_choice();
        // dot_rows takes the AVX-512 kernels only behind simd_ok (AVX-VNNI)
        if !(simd_ok() && iq512()) {
            println!("skipped: needs simd_ok (AVX-VNNI) and the AVX-512 IQ set");
            return;
        }
        let mut rng = Rng(0x51ed_270b_27e4_92a1);
        for ty in [GType::Iq2Xxs, GType::Iq2Xs, GType::Iq3Xxs, GType::Iq2S, GType::Iq1S, GType::Iq1M] {
            let div = if ty == GType::Iq3Xxs { 4.0 } else { 8.0 };
            for &cols in &[5120usize, 2304] {
                for t in [1usize, 2, 5, 8] {
                    let (nr, bs) = (9, ty.block().1);
                    let rows = rand_rows(ty, nr, cols, &mut rng);
                    let x: Vec<f32> = (0..t * cols).map(|_| rng.normal()).collect();
                    let act = QAct::new(&x, t, cols, &[ty]);
                    let mut got = vec![0f32; t * nr];
                    dot_rows(ty, &rows, cols, &act, &mut got);
                    let mut wf = vec![0f32; cols];
                    for (r, row) in rows.chunks_exact(ty.row_bytes(cols)).enumerate() {
                        dequant_row(ty, row, &mut wf);
                        for j in 0..t {
                            let mut acc = [0f32; 16];
                            for blk in 0..cols / 256 {
                                let d = if ty == GType::Iq1M { crate::formats::iq1m_d(&row[bs * blk..]) } else { f16::from_le_bytes([row[bs * blk], row[bs * blk + 1]]).to_f32() };
                                let mut lane = [0i32; 16];
                                for k in 0..256 {
                                    let m = wf[256 * blk + k] as f64 * div / d as f64;
                                    assert!((m - m.round()).abs() < 1e-3, "{ty:?}: weight x {div} / d = {m}");
                                    lane[k % 64 / 4] += m.round() as i32 * act.qs(j)[256 * blk + k] as i32;
                                }
                                let s = d * (1.0 / div as f32) * act.scale(j, blk);
                                for (a, &l) in acc.iter_mut().zip(&lane) {
                                    *a = (l as f32).mul_add(s, *a);
                                }
                            }
                            let want = unsafe { _mm512_reduce_add_ps(_mm512_loadu_ps(acc.as_ptr())) };
                            assert_eq!(got[j * nr + r].to_bits(), want.to_bits(), "{ty:?} cols {cols} T {t} row {r} token {j}");
                        }
                    }
                }
            }
        }
    }

    /// Recover Q2_K's two affine integer sums independently through scalar dequantization,
    /// then reproduce the AVX-512 lane order and its two FMAs per block exactly.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn q2_k_512_lane_sums_exact() {
        let _choice = kernel_choice();
        if !(simd_ok() && iq512()) {
            println!("skipped: needs simd_ok (AVX-VNNI) and the AVX-512 IQ set");
            return;
        }
        let mut rng = Rng(0x292a_ba93_273f_2051);
        let ty = GType::Q2K;
        for cols in [256usize, 768, 2304, 5120] {
            for t in [1usize, 3, 8, 11] {
                let nr = 5;
                let rows = rand_rows(ty, nr, cols, &mut rng);
                let x: Vec<f32> = (0..t * cols).map(|_| rng.normal()).collect();
                let act = QAct::new(&x, t, cols, &[ty]);
                let mut got = vec![0f32; t * nr];
                dot_rows(ty, &rows, cols, &act, &mut got);
                for (r, row) in rows.chunks_exact(ty.row_bytes(cols)).enumerate() {
                    let (mut qrow, mut mrow) = (row.to_vec(), row.to_vec());
                    for (q, m) in qrow.chunks_exact_mut(84).zip(mrow.chunks_exact_mut(84)) {
                        q[82..84].fill(0);
                        m[80..82].fill(0);
                    }
                    let (mut qw, mut mw) = (vec![0f32; cols], vec![0f32; cols]);
                    dequant_row(ty, &qrow, &mut qw);
                    dequant_row(ty, &mrow, &mut mw);
                    for j in 0..t {
                        let mut acc = [0f32; 16];
                        for (blk, b) in row.chunks_exact(84).enumerate() {
                            let d = f16::from_le_bytes([b[80], b[81]]).to_f32();
                            let dm = f16::from_le_bytes([b[82], b[83]]).to_f32();
                            let (mut qsum, mut msum) = ([0i32; 16], [0i32; 16]);
                            for k in 0..QK {
                                let q = qw[QK * blk + k] as f64 / d as f64;
                                let m = -mw[QK * blk + k] as f64 / dm as f64;
                                assert_eq!(q, q.round());
                                assert_eq!(m, m.round());
                                let x = act.qs(j)[QK * blk + k] as i32;
                                qsum[k % 64 / 4] += q as i32 * x;
                                msum[k / 32] += m as i32 * x;
                            }
                            let (d, dm) = (d * act.scale(j, blk), -dm * act.scale(j, blk));
                            for i in 0..16 {
                                acc[i] = (qsum[i] as f32).mul_add(d, acc[i]);
                                acc[i] = (msum[i] as f32).mul_add(dm, acc[i]);
                            }
                        }
                        let want = unsafe { _mm512_reduce_add_ps(_mm512_loadu_ps(acc.as_ptr())) };
                        assert_eq!(got[j * nr + r].to_bits(), want.to_bits(), "Q2K cols {cols} T {t} row {r} token {j}");
                    }
                }
            }
        }
    }

    /// Integral scales keep every intermediate below 2^24, so even the final f32 outputs
    /// must equal the scalar integer dot exactly. Cover zero/negative block scales, zero/max scale nibbles,
    /// every IQ3 codebook index and sign index (including parity), +/-127 activations and zero tokens.
    #[test]
    fn q2_k_iq3_xxs_integer_edges() {
        let _choice = kernel_choice();
        for avx2 in [false, true] {
            FORCE_AVX2.store(avx2, std::sync::atomic::Ordering::Relaxed);
            for ty in [GType::Q2K, GType::Iq3Xxs] {
                for cols in [256usize, 512, 768] {
                    for nr in [1usize, 3, 9] {
                        let mut rows = vec![0u8; ty.row_bytes(cols) * nr];
                        for (bi, b) in rows.chunks_exact_mut(ty.block().1).enumerate() {
                            if ty == GType::Q2K {
                                for (k, sc) in b[..16].iter_mut().enumerate() {
                                    *sc = [0x00, 0x0F, 0xF0, 0xFF, 0x18, 0x81, 0x57, 0xA2][(k + bi) % 8];
                                }
                                for (k, q) in b[16..80].iter_mut().enumerate() {
                                    *q = (37 * k + 73 * bi) as u8;
                                }
                                b[16..20].copy_from_slice(&[0x00, 0x55, 0xAA, 0xFF]);
                                b[80..82].copy_from_slice(&f16::from_f32([0.0, 1.0, -1.0, 2.0][bi % 4]).to_le_bytes());
                                b[82..84].copy_from_slice(&f16::from_f32([2.0, 0.0, 1.0, -1.0][bi % 4]).to_le_bytes());
                            } else {
                                b[..2].copy_from_slice(&f16::from_f32([0.0, 4.0, -4.0, 8.0][bi % 4]).to_le_bytes());
                                for (k, q) in b[2..66].iter_mut().enumerate() {
                                    *q = (53 * bi + k) as u8;
                                }
                                for u in 0..8 {
                                    let mut a = ([0u32, 15, 1, 14, 7, 8, 2, 13][(u + bi) % 8]) << 28;
                                    for l in 0..4 {
                                        a |= (((29 * bi + 4 * u + l) % 128) as u32) << (7 * l);
                                    }
                                    b[66 + 4 * u..70 + 4 * u].copy_from_slice(&a.to_le_bytes());
                                }
                            }
                        }
                        for t in [1usize, 4, 11] {
                            let x: Vec<f32> = (0..t * cols).map(|i| {
                                let (tok, k) = (i / cols, i % cols);
                                if t > 1 && tok == 0 {
                                    0.0
                                } else {
                                    match k % QK {
                                        0 => 127.0,
                                        1 => -127.0,
                                        _ => ((5 * k + 3 * tok) % 7) as f32 - 3.0,
                                    }
                                }
                            }).collect();
                            let act = QAct::new(&x, t, cols, &[GType::Q2K, GType::Iq3Xxs]);
                            let toks: Vec<usize> = (0..t).rev().collect();
                            let os = nr + 3;
                            let (mut got, mut scalar) = (vec![123456.0f32; t * os], vec![123456.0f32; t * os]);
                            dot_rows_sel(ty, &rows, cols, &act, &toks, &mut got, os);
                            dot_rows_scalar(ty, &rows, cols, &act, &toks, &mut scalar, os);
                            let mut wf = vec![0f32; cols];
                            for (r, row) in rows.chunks_exact(ty.row_bytes(cols)).enumerate() {
                                dequant_row(ty, row, &mut wf);
                                for &w in &wf {
                                    assert_eq!(w, w.round());
                                }
                                for (j, &tok) in toks.iter().enumerate() {
                                    let want: i64 = wf.iter().zip(act.qs(tok)).map(|(&w, &q)| w as i64 * q as i64).sum();
                                    assert_eq!(got[j * os + r], want as f32, "{ty:?} avx2-only {avx2} cols {cols} rows {nr} T {t} row {r} token {tok}");
                                    assert_eq!(scalar[j * os + r], want as f32);
                                }
                            }
                            for j in 0..t {
                                assert_eq!(&got[j * os + nr..(j + 1) * os], &[123456.0; 3]);
                            }
                        }
                    }
                }
            }
        }
        FORCE_AVX2.store(false, std::sync::atomic::Ordering::Relaxed);
    }

    #[test]
    fn selected_tokens_and_stride() {
        let mut rng = Rng(7);
        let (ty, cols, nr) = (GType::Q2_0, 2304, 5);
        let rows = rand_rows(ty, nr, cols, &mut rng);
        let x: Vec<f32> = (0..4 * cols).map(|_| rng.normal()).collect();
        let act = QAct::new(&x, 4, cols, &[ty, GType::Ptq1_0]);
        let mut all = vec![0f32; 4 * nr];
        dot_rows(ty, &rows, cols, &act, &mut all);
        let mut sel = vec![0f32; 2 * 9];
        dot_rows_sel(ty, &rows, cols, &act, &[3, 1], &mut sel, 9);
        assert_eq!(&sel[..nr], &all[3 * nr..4 * nr]);
        assert_eq!(&sel[9..9 + nr], &all[nr..2 * nr]);
    }

    #[test]
    fn ptq1_tail_block() {
        // last block of a slice is read through the 32-byte tail copy
        let mut rng = Rng(11);
        let (ty, cols) = (GType::Ptq1_0, 2304);
        let rows = rand_rows(ty, 1, cols, &mut rng);
        let x: Vec<f32> = (0..cols).map(|_| rng.normal()).collect();
        let act = QAct::new(&x, 1, cols, &[ty]);
        let (mut a, mut b) = ([0f32], [0f32]);
        dot_rows(ty, &rows, cols, &act, &mut a);
        dot_rows_scalar(ty, &rows, cols, &act, &[0], &mut b, 1);
        assert!((a[0] - b[0]).abs() <= 1e-5 * b[0].abs().max(1.0));
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn quantize_avx512_matches_avx2_and_scalar() {
        let _choice = kernel_choice();
        if !iq512() {
            println!("skipped: needs iq512");
            return;
        }
        let tys = [GType::Q2_0, GType::Ptq1_0, GType::Q3K];
        let mut blocks: Vec<[f32; QK]> = Vec::new();
        // 1. All zeros
        blocks.push([0.0; QK]);
        // 2. All negative zeros
        blocks.push([-0.0; QK]);
        // 3. Exact ties-to-even with d = 1.0 (amax = 127.0)
        let mut ties = [0.0f32; QK];
        ties[0] = 127.0;
        let tie_vals = [0.5, 1.5, 2.5, 3.5, 126.5, -0.5, -1.5, -2.5, -3.5, -126.5, -127.0, 0.0, -0.0];
        for (i, &v) in tie_vals.iter().enumerate() {
            ties[1 + i] = v;
        }
        blocks.push(ties);
        // 4. All negative values
        let mut neg = [0.0f32; QK];
        for (i, v) in neg.iter_mut().enumerate() {
            *v = -((i as f32) * 0.37 + 0.1);
        }
        blocks.push(neg);
        // 5. Subnormals (d underflows to 0.0)
        blocks.push([1.0e-44; QK]);
        // 6. Subnormals mixed with tiny normal
        let mut sub_mix = [1.0e-44; QK];
        sub_mix[255] = 1.0e-35;
        sub_mix[128] = -1.0e-36;
        blocks.push(sub_mix);
        // 7. Large values near f32::MAX
        let mut large = [0.0f32; QK];
        large[0] = f32::MAX * 0.5;
        large[1] = -f32::MAX * 0.25;
        large[63] = f32::MAX * 0.125;
        blocks.push(large);
        // 8. 1,000 pseudo-random blocks (normals, uniform, heavy-tailed)
        let mut rng = Rng(0x243f_6a88_85a3_08d3);
        for b in 0..1000 {
            let mut blk = [0.0f32; QK];
            let scale = match b % 4 {
                0 => 1.0,
                1 => 1e-4,
                2 => 1e4,
                _ => 0.1,
            };
            for v in &mut blk {
                *v = rng.normal() * scale;
            }
            if b % 17 == 0 {
                blk[(rng.u64() as usize) % QK] *= 100.0;
            }
            blocks.push(blk);
        }

        let n_blk = blocks.len();
        let n = n_blk * QK;
        let (mut a512, mut asc) = (QAct::default(), QAct::default());
        a512.reset(1, n, &tys);
        asc.reset(1, n, &tys);
        let (r512, rsc) = (a512.raw(), asc.raw());
        for (bi, blk) in blocks.iter().enumerate() {
            unsafe {
                r512.quantize_block_avx512(0, bi, blk);
                rsc.quantize_block_scalar(0, bi, blk);
            }
        }
        assert_eq!(a512.d.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), asc.d.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
        assert_eq!(a512.q, asc.q);
        assert_eq!(a512.s16, asc.s16);
        assert_eq!(a512.q2, asc.q2);
        assert_eq!(a512.q2n, asc.q2n);
        assert_eq!(a512.t1, asc.t1);
        assert_eq!(a512.t1n, asc.t1n);
        if simd_ok() {
            let mut a2 = QAct::default();
            a2.reset(1, n, &tys);
            let r2 = a2.raw();
            for (bi, blk) in blocks.iter().enumerate() {
                unsafe { r2.quantize_block_avx2(0, bi, blk) };
            }
            assert_eq!(a512.d.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), a2.d.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
            assert_eq!(a512.q, a2.q);
            assert_eq!(a512.s16, a2.s16);
            assert_eq!(a512.q2, a2.q2);
            assert_eq!(a512.q2n, a2.q2n);
            assert_eq!(a512.t1, a2.t1);
            assert_eq!(a512.t1n, a2.t1n);
        }
    }
}
