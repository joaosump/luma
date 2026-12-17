// Routed experts, fast decode path. Weights are repacked at upload (repack_expert) into layouts built around the int8
// tensor-core fragment (mma.sync m16n8k32 / m16n8k16): a warp owns 16 rows, the 8 mma columns are the T <= 8 tokens,
// so a weight byte is decoded once for every token and the instruction count does not grow with T. Activations are
// quantized once per call to int8 (quant_act: per-256 scale, per-64 sums).
//
// k order: inside each 64-weight chunk, lane quad position q (= lane & 3) owns the 4 groups s = 0..3 of weights
// 16s + 4q + i (i = 0..3), so the activations are stored permuted (x byte 16q + 4s + i of a chunk = weight 16s + 4q + i)
// and a lane reads its B fragment of a chunk as one 16-byte load. Group pairs (0, 1), (2, 3) are the two k32 halves.
//
// Layouts (ExpSlot type id = ggml id + 2000; one matrix of `rows` x k; "q" = lane & 3; same bytes as the GGUF blocks):
//   2042 Q2_0   (2.25 bpw)  codes [rows][k/256][q][4 blocks] u32: byte i, bits 2s = code of weight 16s + 4q + i of the
//                           block; then d f16 [rows][k/64]. value = (code - 1) d
//   2143 PTQ1_0 (1.75 bpw)  per 128-block, lane q owns 32 weights (chunk h, group s -> group m = 4h + s): 6 base-3 bytes
//                           (GGUF trit encoding) and 2 trits of a shared byte. W [rows][k/256][q][2 blocks] u32:
//                           byte i trit n = weight i of group n (n < 5); H [rows][k/256][q][2 blocks] u16: byte j trits
//                           (n = 0..4) = group 5 weights j, 2 + j, group 6 weights j, 2 + j, group 7 weight j; C [rows][k/128]
//                           4 B: tail byte for q = 0, 1, tail byte for q = 2, 3 (trits 0, 1 / 2, 3 = group 7 weights
//                           2, 3), d f16. value = (trit - 1) d
//   2010 Q2_K   (2.625 bpw) low as Q3_K [rows][k/256][q][4 chunks] u32, then 16 ggml scale/min bytes per
//                           block, then d/dmin f16. Integer dots accumulate (scale & 15) * code and (scale >> 4)
//                           separately over 256 weights; value = d * scaled_code - dmin * scaled_min.
//   2011 Q3_K   (3.44 bpw)  low [rows][k/256][q][4 chunks] u32: byte i bits 2s = low 2 bits; nh [rows][k/256][q][2] u32:
//                           byte i bit 4 (h & 1) + s = NOT hmask bit (chunk h); then per 256-block the 12 ggml scale bytes,
//                           then d f16. q = low | (nh ? 0xfc : 0) as int8 = the signed 3-bit value
//   2008 Q8_0   (8.5 bpw)   qs [rows][k/64][q][16 B]: byte 4s + i = weight 16s + 4q + i; then d f16 [rows][k/32]
//   2039 MXFP4  (4.25 bpw)  qs [rows][k/64][q][8 B]: Q8_0's 16 bytes as nibbles, byte j = values 2j (low),
//                           2j + 1 (high), each a GGUF E2M1 code; then e E8M0 [rows][k/32]. value = kv(code) 2^(e - 128),
//                           kv = twice E2M1 (int8 -12..12, decoded in registers for the same mma as Q8_0)
//   2016 IQ2_XXS / 2017 IQ2_XS / 2018 IQ3_XXS / 2022 IQ2_S / 2019 IQ1_S codebook types, one x-block;
//                           lane pair p = q >> 1 decodes groups p and p + 2 (8 weights each) of every 32-weight sub-block
//                           u and keeps half q & 1 (its weights 4q..4q+3 and 16+4q..16+4q+3). Same bytes as the GGUF:
//                           2016  I [rows][k/256][p][16 B] byte 2u + j = grid index of group p + 2j; W [rows][k/256][8]
//                                 u32 (sign bits + scale, as GGUF); d f16 [rows][k/256]
//                           2017  Q [rows][k/256][p][32 B] u16 2u + j = qs of group p + 2j; S [rows][k/256][8 B] scales;
//                                 d f16
//                           2022  Q [rows][k/256][p][32 B] bytes 4u + j = index low byte, 4u + 2 + j = sign byte of group
//                                 p + 2j; H [rows][k/256][8 B] qh; S [rows][k/256][8 B] scales; d f16
//                           2019  I as 2016; H [rows][k/256][8] u16 qh (as GGUF); d f16
//                           2018  I [rows][k/256][q][16 B] byte 2u + j = 4-weight grid index q + 4j of sub-block u;
//                                 W [rows][k/256][8] u32 signs + scale (as GGUF); d f16. Integer scale 2 ls + 1, then d / 4.
//                           IQ2/IQ1 integer sub-scales 2 ls + 1 accumulate per x-block, then d / 8; IQ1_S decodes 8 g +- 1.
//                           2029  IQ1_M: I as 2016; H [rows][k/256][16 B] qh (as GGUF, a nibble per 8 weights); S
//                                 [rows][k/256][8 B] scales (as GGUF: 3 bits per 16 weights, d f16 in the top nibbles)
//   2020 IQ4_NL (4.5 bpw)   [qwen4exp] qs [rows][k/64][q][8 B] (MXFP4's nibble order, each nibble a kvalues_iq4nl index);
//                           then d f16 [rows][k/32]. value = d kv(code), kv int8 (-127..113) decoded in registers.
//   2023 IQ4_XS (4.25 bpw)  [qwen4exp] qs as 2020; then per 256-block the GGUF header [rows][k/256][8 B] (d f16,
//                           scales_h u16, scales_l[4]). Integer sub-scales ls - 32 accumulate per x-block, then d.
//
// [qwen4exp] k % 256 != 0 (qwen4exp's down projection, k = 640): quant_act pads the activations to whole x-blocks
// (d [v][ceil(k/256)], s [v][4 ceil(k/256)], zero sums past k; q keeps stride k), load_x zeroes the chunks past k.
// Supported for Q2_0 (codes of a partial x-block: [q][nt blocks] u32, nt = the x-block's 64-blocks) and IQ4_NL with
// k % 64 == 0; every other layout needs k % 256 == 0 (256-weight blocks, or 16-byte scale vectors).
#pragma once

#include "iq_tables.cuh"

#define RP_Q8 2008
#define RP_Q2 2042
#define RP_T1 2143
#define RP_Q2K 2010
#define RP_Q3 2011
#define RP_Q4K 2012
#define RP_Q5K 2013
#define RP_Q6K 2014
#define RP_F4 2039
#define RP_I2XXS 2016
#define RP_I2XS 2017
#define RP_I3XXS 2018
#define RP_I1S 2019
#define RP_I2S 2022
#define RP_I1M 2029
#define RP_I4NL 2020
#define RP_I4XS 2023
#define PLAN_W 18  // plan entry: expert, 0, pick index per token (-1 = not picked), routing weight per token (f32 bits)

struct XQ {
  const int8_t *q;  // [v][k] permuted
  const float *d;   // [v][k / 256]
  const short *s;   // [v][k / 64] sums of q
};

__device__ __forceinline__ int comp4(const int4 &v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }
__device__ __forceinline__ float h2f(unsigned v, int hi) { return __half2float(__ushort_as_half((unsigned short)(hi ? v >> 16 : v))); }

__device__ __forceinline__ void mma32(int (&c)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3, int b0, int b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma16(int (&c)[4], unsigned a0, unsigned a1, int b0) {
  c[0] = c[1] = c[2] = c[3] = 0;
  asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
               : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
               : "r"(a0), "r"(a1), "r"(b0));
}

// A warp's view of one call: B fragment token g (lane >> 2) as activation vector xv (-1 = none), and the C columns'
// tokens 2q, 2q + 1 as vectors c0, c1 (their scales and sums). acc[m][i]: C element i (rows g, g, g+8, g+8 x tokens
// 2q, 2q+1, 2q, 2q+1) of matrix m.
struct Lane {
  int q, xv, c0, c1, k0;  // k0: first x-block (warps of a block split the x-blocks, stride KS)
};
#define KS 2  // warps per block = per 16-row tile

// activations of x-block xb (256 weights): X[h] = this lane's 16 bytes of chunk h (zero past k); dx of the C tokens
__device__ __forceinline__ void load_x(const XQ &x, int k, int xb, const Lane &L, int4 (&X)[4], float &dx0, float &dx1) {
  const int hn = min(4, (k >> 6) - 4 * xb), nxb = (k + 255) >> 8;
#pragma unroll
  for (int h = 0; h < 4; h++)
    X[h] = L.xv < 0 || h >= hn ? make_int4(0, 0, 0, 0) : __ldg((const int4 *)(x.q + (size_t)L.xv * k + xb * 256 + h * 64 + L.q * 16));
  dx0 = L.c0 < 0 ? 0.f : __ldg(x.d + (size_t)L.c0 * nxb + xb);
  dx1 = L.c1 < 0 ? 0.f : __ldg(x.d + (size_t)L.c1 * nxb + xb);
}
// the four per-64 sums of x-block xb for C token vector v
__device__ __forceinline__ int2 load_s(const XQ &x, int k, int xb, int v) {
  return v < 0 ? make_int2(0, 0) : __ldg((const int2 *)(x.s + (size_t)v * (4 * ((k + 255) >> 8)) + xb * 4));
}
__device__ __forceinline__ int s64(int2 s, int h) { int v = h < 2 ? s.x : s.y; return (h & 1) ? (v >> 16) : (int)(short)v; }

// MXFP4 helpers. kv: twice the E2M1 value of code n (magnitudes 0 1 2 3 4 6 8 12 as nibbles of a constant)
__device__ __forceinline__ int f4_kv(int n) {
  int m = (int)((0xC8643210u >> (4 * (n & 7))) & 15);
  return (n & 8) ? -m : m;
}
// 2^(e - 128) (ggml GGML_E8M0_TO_FP32_HALF): the scale of kv
__device__ __forceinline__ float e8m0h(unsigned e) {
  return e < 2 ? __uint_as_float(0x00200000u << e) : __uint_as_float((e - 1) << 23);
}
// four codes (nibbles of n, low first) -> four int8 kv: magnitudes by byte permute, then negate the sign-bit bytes
__device__ __forceinline__ int f4x4(unsigned n) {
  unsigned sel = (n & 7) | ((n >> 4) & 7) << 4 | ((n >> 8) & 7) << 8 | ((n >> 12) & 7) << 12;
  unsigned mag = __byte_perm(0x03020100u, 0x0C080604u, sel);
  unsigned sg = ((n >> 3) & 1) * 0xFFu | ((n >> 7) & 1) * 0xFF00u | ((n >> 11) & 1) * 0xFF0000u | ((n >> 15) & 1) * 0xFF000000u;
  return (int)((mag & ~sg) | (__vsub4(0u, mag) & sg));
}

// ggml Q2_K's dl * code - ml, with no multiply/subtract contraction in the reference dequant path.
__device__ __forceinline__ float q2k_val(float d, float dm, unsigned sc, int code) {
  return __fsub_rn(__fmul_rn(d * (float)(sc & 15), (float)code), dm * (float)(sc >> 4));
}

// IQ helpers. ggml's ksigns_iq2xs: 7 sign bits plus the parity bit
__device__ __forceinline__ unsigned iq_signs8(unsigned i) {
  i &= 127;
  return i | ((__popc(i) & 1) << 7);
}
// 4 bits -> 0x01 bytes: bits 0..3 spread to bytes 0..3 by one multiply (the shifted copies never overlap)
__device__ __forceinline__ unsigned iq_ones4(unsigned b) {
  return ((b & 15) * 0x00204081u) & 0x01010101u;
}
// half hf (weights 4hf..4hf+3) of IQ2 codebook entry idx as int8, negated where sign byte s8 says. the
// negation as (mag ^ 0xff) + 1 per byte by one 32-bit add: magnitudes are 8..43, so no byte carries into the next
__device__ __forceinline__ unsigned iq2_q4(const uint64_t *grid, unsigned idx, int hf, unsigned s8) {
  unsigned mag = __ldg((const unsigned *)(grid + idx) + hf), o = iq_ones4(s8 >> (4 * hf));
  return (mag ^ (o * 0xFFu)) + o;
}
// IQ3_XXS has four magnitudes per u32; the sign nibble is the corresponding half of iq_signs8.
__device__ __forceinline__ unsigned iq3_q4(unsigned idx, unsigned s4) {
  unsigned mag = __ldg(iq3xxs_grid + idx), o = iq_ones4(s4);
  return (mag ^ (o * 0xFFu)) + o;
}
// half hf of IQ1_S entry idx as int8 8 g + delta (g = -1 / 0 / 1, delta = -1 if dneg else +1): ggml's g + delta / 8, x 8.
// per byte without carries: 8 g + 1 = 8 g | 1; 8 g - 1 = ~(-8 g), -8 g = 8 g ^ 0xf0 where g != 0 (bit 3)
__device__ __forceinline__ unsigned iq1_q4(unsigned idx, int hf, unsigned dneg) {
  unsigned x = __ldg((const unsigned *)(iq1s_grid8 + idx) + hf);
  return dneg ? ~(x ^ ((x & 0x08080808u) * 0x1Eu)) : (x | 0x01010101u);
}
// ggml's value of weight j of an IQ2 entry: d (0.5 + ls) / 4 x magnitude, signed (exact in f32)
__device__ __forceinline__ float iq2_val(float d, int ls, uint64_t g8, int j, unsigned s8) {
  float v = d * (float)(2 * ls + 1) * 0.125f * (float)((g8 >> (8 * j)) & 255);
  return ((s8 >> j) & 1) ? -v : v;
}
__device__ __forceinline__ float iq3_val(float d, int ls, unsigned g4, int j, unsigned s8) {
  float v = d * (float)(2 * ls + 1) * 0.25f * (float)((g4 >> (8 * (j & 3))) & 255);
  return ((s8 >> j) & 1) ? -v : v;
}
__device__ __forceinline__ float iq1_val(float d, unsigned qh, unsigned idx, int j) {
  float dl = d * (float)(2 * ((qh >> 12) & 7) + 1);
  return dl * ((float)(int8_t)((iq1s_grid[idx] >> (8 * j)) & 255) + ((qh & 0x8000) ? -0.125f : 0.125f));
}

// IQ1_M's d: the f16 in the top nibbles of its four scale words (s = the block's 8 scale bytes)
__device__ __forceinline__ float iq1m_d(uint2 s) {
  const unsigned b = ((s.x & 0xFFFFu) >> 12) | ((s.x >> 24) & 0xF0u) | ((s.y >> 4) & 0xF00u) | ((s.y >> 16) & 0xF000u);
  return __half2float(__ushort_as_half((unsigned short)b));
}
__device__ __forceinline__ uint2 ld_u2(const uint8_t *b) {
  return make_uint2(b[0] | b[1] << 8 | b[2] << 16 | (unsigned)b[3] << 24, b[4] | b[5] << 8 | b[6] << 16 | (unsigned)b[7] << 24);
}
// ggml's IQ1_M value of weight j of group g (0..31) of a block: qh nibble, scale bytes sc (as GGUF), grid index low byte
__device__ __forceinline__ float iq1m_val(float d, const uint8_t *sc, unsigned nib, unsigned lo, int g, int j) {
  const unsigned sw = sc[2 * (g >> 3)] | sc[2 * (g >> 3) + 1] << 8;
  const float dl = d * (float)(2 * ((sw >> (3 * ((g >> 1) & 3))) & 7) + 1);
  return dl * ((float)(int8_t)((iq1s_grid[lo | (nib & 7) << 8] >> (8 * j)) & 255) + ((nib & 8) ? -0.125f : 0.125f));
}

// Q2_0: x-block = 4 blocks
template <int NM>
__device__ __forceinline__ void tile_q2(const uint8_t *const (&m)[NM], int rows, int k, int ra, int rb, const XQ &x,
                                        const Lane &L, float (&acc)[NM][4]) {
  const int nb = k >> 6, ng = (k + 255) >> 8;
  const size_t pd = (size_t)rows * nb * 16;
  for (int xb = L.k0; xb < ng; xb += KS) {
    int4 X[4], wa[NM], wb[NM];
    int2 da[NM], db[NM];
    const int nt = min(4, nb - 4 * xb);
#pragma unroll
    for (int j = 0; j < NM; j++) {
      if ((nb & 3) == 0) {
        wa[j] = __ldg((const int4 *)(m[j] + (size_t)ra * nb * 16 + xb * 64 + L.q * 16));
        wb[j] = __ldg((const int4 *)(m[j] + (size_t)rb * nb * 16 + xb * 64 + L.q * 16));
        da[j] = __ldg((const int2 *)(m[j] + pd + ((size_t)ra * nb + 4 * xb) * 2));
        db[j] = __ldg((const int2 *)(m[j] + pd + ((size_t)rb * nb + 4 * xb) * 2));
      } else {  // [qwen4exp] k % 256 != 0: word / half loads, blocks past k code 0 with d 0
        unsigned c[2][4], h[2][4];
#pragma unroll
        for (int s = 0; s < 2; s++) {
          const size_t rr = s ? rb : ra;
          const uint8_t *cw = m[j] + rr * nb * 16 + xb * 64 + L.q * 4 * nt;
#pragma unroll
          for (int b = 0; b < 4; b++) {
            c[s][b] = b < nt ? __ldg((const unsigned *)cw + b) : 0u;
            h[s][b] = b < nt ? (unsigned)__ldg((const unsigned short *)(m[j] + pd) + rr * nb + 4 * xb + b) : 0u;
          }
        }
        wa[j] = make_int4(c[0][0], c[0][1], c[0][2], c[0][3]);
        wb[j] = make_int4(c[1][0], c[1][1], c[1][2], c[1][3]);
        da[j] = make_int2(h[0][0] | h[0][1] << 16, h[0][2] | h[0][3] << 16);
        db[j] = make_int2(h[1][0] | h[1][1] << 16, h[1][2] | h[1][3] << 16);
      }
    }
    float dx0, dx1;
    load_x(x, k, xb, L, X, dx0, dx1);
    int2 s0 = load_s(x, k, xb, L.c0), s1 = load_s(x, k, xb, L.c1);
#pragma unroll
    for (int j = 0; j < NM; j++) {
      float p[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int b = 0; b < 4; b++) {
        unsigned A = (unsigned)comp4(wa[j], b), B = (unsigned)comp4(wb[j], b);
        int c[4] = {0, 0, 0, 0};
        mma32(c, A & 0x03030303u, B & 0x03030303u, (A >> 2) & 0x03030303u, (B >> 2) & 0x03030303u, X[b].x, X[b].y);
        mma32(c, (A >> 4) & 0x03030303u, (B >> 4) & 0x03030303u, (A >> 6) & 0x03030303u, (B >> 6) & 0x03030303u, X[b].z, X[b].w);
        float fa = h2f(b < 2 ? da[j].x : da[j].y, b & 1), fb = h2f(b < 2 ? db[j].x : db[j].y, b & 1);
        int t0 = s64(s0, b), t1 = s64(s1, b);
        p[0] += fa * (float)(c[0] - t0);
        p[1] += fa * (float)(c[1] - t1);
        p[2] += fb * (float)(c[2] - t0);
        p[3] += fb * (float)(c[3] - t1);
      }
      acc[j][0] += p[0] * dx0;
      acc[j][1] += p[1] * dx1;
      acc[j][2] += p[2] * dx0;
      acc[j][3] += p[3] * dx1;
    }
  }
}

// next trit of the 4 bytes held as e = bytes 0, 2 and o = bytes 1, 3 in 16-bit lanes: 3 * lane = trit << 8 | rest,
// so byte 1 / 3 of the products is the trit (the decoder's ((q * 3^n) & 255) * 3 >> 8 without byte multiplies)
__device__ __forceinline__ unsigned t1_step(unsigned &e, unsigned &o) {
  unsigned E = e * 3, O = o * 3;
  e = E & 0x00ff00ffu;
  o = O & 0x00ff00ffu;
  return __byte_perm(E, O, 0x7351);
}
// a lane's 8 trit groups of one PTQ1_0 block (bytes of the groups = trits 0..2)
__device__ __forceinline__ void t1_groups(unsigned w, unsigned hw, unsigned tb, bool odd, unsigned (&gq)[8]) {
  unsigned e = w & 0x00ff00ffu, o = __byte_perm(w, 0, 0x4341);
#pragma unroll
  for (int n = 0; n < 5; n++) gq[n] = t1_step(e, o);
  unsigned v = __byte_perm(hw, 0, 0x4140), P[5];
#pragma unroll
  for (int n = 0; n < 5; n++) {
    P[n] = v * 3;
    v = P[n] & 0x00ff00ffu;
  }
  gq[5] = __byte_perm(P[0], P[1], 0x7531);
  gq[6] = __byte_perm(P[2], P[3], 0x7531);
  unsigned u = tb & 0xff, Q[4];
#pragma unroll
  for (int n = 0; n < 4; n++) {
    Q[n] = u * 3;
    u = Q[n] & 0xff;
  }
  unsigned tp = odd ? __byte_perm(Q[2], Q[3], 0x3351) : __byte_perm(Q[0], Q[1], 0x3351);
  gq[7] = __byte_perm(P[4], tp, 0x5431);
}

// PTQ1_0: x-block = 2 blocks
template <int NM>
__device__ __forceinline__ void tile_t1(const uint8_t *const (&m)[NM], int rows, int k, int ra, int rb, const XQ &x,
                                        const Lane &L, float (&acc)[NM][4]) {
  const int nb = k >> 7, ng = k >> 8;
  const size_t ph = (size_t)rows * nb * 16, pc = (size_t)rows * nb * 24;
  const bool odd = L.q & 1;
  for (int xb = L.k0; xb < ng; xb += KS) {
    int4 X[4];
    int2 wa[NM], wb[NM], ca[NM], cb[NM];
    unsigned ha[NM], hb[NM];
#pragma unroll
    for (int j = 0; j < NM; j++) {
      size_t oa = ((size_t)ra * ng + xb) * 4 + L.q, ob = ((size_t)rb * ng + xb) * 4 + L.q;
      wa[j] = __ldg((const int2 *)(m[j] + oa * 8));
      wb[j] = __ldg((const int2 *)(m[j] + ob * 8));
      ha[j] = __ldg((const unsigned *)(m[j] + ph + oa * 4));
      hb[j] = __ldg((const unsigned *)(m[j] + ph + ob * 4));
      ca[j] = __ldg((const int2 *)(m[j] + pc + ((size_t)ra * nb + 2 * xb) * 4));
      cb[j] = __ldg((const int2 *)(m[j] + pc + ((size_t)rb * nb + 2 * xb) * 4));
    }
    float dx0, dx1;
    load_x(x, k, xb, L, X, dx0, dx1);
    int2 s0 = load_s(x, k, xb, L.c0), s1 = load_s(x, k, xb, L.c1);
#pragma unroll
    for (int j = 0; j < NM; j++) {
      float p[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int b = 0; b < 2; b++) {
        unsigned ga[8], gb[8];
        unsigned cwa = (unsigned)(b ? ca[j].y : ca[j].x), cwb = (unsigned)(b ? cb[j].y : cb[j].x);
        t1_groups((unsigned)(b ? wa[j].y : wa[j].x), (b ? ha[j] >> 16 : ha[j]) & 0xffff, cwa >> (8 * (L.q >> 1)), odd, ga);
        t1_groups((unsigned)(b ? wb[j].y : wb[j].x), (b ? hb[j] >> 16 : hb[j]) & 0xffff, cwb >> (8 * (L.q >> 1)), odd, gb);
        int c[4] = {0, 0, 0, 0};
#pragma unroll
        for (int h = 0; h < 2; h++) {
          int4 xx = X[2 * b + h];
          mma32(c, ga[4 * h], gb[4 * h], ga[4 * h + 1], gb[4 * h + 1], xx.x, xx.y);
          mma32(c, ga[4 * h + 2], gb[4 * h + 2], ga[4 * h + 3], gb[4 * h + 3], xx.z, xx.w);
        }
        float fa = h2f(cwa, 1), fb = h2f(cwb, 1);
        int t0 = s64(s0, 2 * b) + s64(s0, 2 * b + 1), t1 = s64(s1, 2 * b) + s64(s1, 2 * b + 1);
        p[0] += fa * (float)(c[0] - t0);
        p[1] += fa * (float)(c[1] - t1);
        p[2] += fb * (float)(c[2] - t0);
        p[3] += fb * (float)(c[3] - t1);
      }
      acc[j][0] += p[0] * dx0;
      acc[j][1] += p[1] * dx1;
      acc[j][2] += p[2] * dx0;
      acc[j][3] += p[3] * dx1;
    }
  }
}

// Q2_K: one x-block, unsigned scale*code <= 45 and min <= 15 fit int8. Two integer MMA sums retain
// the independent d and dmin coefficients without requantizing the affine 16-weight sub-blocks.
template <int NM>
__device__ __forceinline__ void tile_q2k(const uint8_t *const (&m)[NM], int rows, int k, int ra, int rb, const XQ &x,
                                         const Lane &L, float (&acc)[NM][4]) {
  const int nb = k >> 8;
  const size_t ps = (size_t)rows * nb * 64, pd = (size_t)rows * nb * 80;
  for (int xb = L.k0; xb < nb; xb += KS) {
    int4 X[4];
    float dx0, dx1;
    load_x(x, k, xb, L, X, dx0, dx1);
#pragma unroll
    for (int j = 0; j < NM; j++) {
      const size_t oa = (size_t)ra * nb + xb, ob = (size_t)rb * nb + xb;
      const int4 la = __ldg((const int4 *)(m[j] + (oa * 4 + L.q) * 16));
      const int4 lb = __ldg((const int4 *)(m[j] + (ob * 4 + L.q) * 16));
      const int4 sa = __ldg((const int4 *)(m[j] + ps + oa * 16)), sb = __ldg((const int4 *)(m[j] + ps + ob * 16));
      int cq[4] = {0, 0, 0, 0}, cm[4] = {0, 0, 0, 0};
#pragma unroll
      for (int h = 0; h < 4; h++) {
        const unsigned A = (unsigned)comp4(la, h), B = (unsigned)comp4(lb, h);
        const unsigned SA = (unsigned)comp4(sa, h), SB = (unsigned)comp4(sb, h);
#pragma unroll
        for (int s = 0; s < 4; s += 2) {
          const unsigned a0 = (SA >> (8 * s)) & 255, a1 = (SA >> (8 * (s + 1))) & 255;
          const unsigned b0 = (SB >> (8 * s)) & 255, b1 = (SB >> (8 * (s + 1))) & 255;
          mma32(cq, ((A >> (2 * s)) & 0x03030303u) * (a0 & 15), ((B >> (2 * s)) & 0x03030303u) * (b0 & 15),
                ((A >> (2 * (s + 1))) & 0x03030303u) * (a1 & 15), ((B >> (2 * (s + 1))) & 0x03030303u) * (b1 & 15),
                comp4(X[h], s), comp4(X[h], s + 1));
          mma32(cm, (a0 >> 4) * 0x01010101u, (b0 >> 4) * 0x01010101u,
                (a1 >> 4) * 0x01010101u, (b1 >> 4) * 0x01010101u, comp4(X[h], s), comp4(X[h], s + 1));
        }
      }
      const unsigned da = __ldg((const unsigned *)(m[j] + pd) + oa), db = __ldg((const unsigned *)(m[j] + pd) + ob);
      const float fa = h2f(da, 0), fb = h2f(db, 0), ma = h2f(da, 1), mb = h2f(db, 1);
      acc[j][0] += dx0 * (fa * (float)cq[0] - ma * (float)cm[0]);
      acc[j][1] += dx1 * (fa * (float)cq[1] - ma * (float)cm[1]);
      acc[j][2] += dx0 * (fb * (float)cq[2] - mb * (float)cm[2]);
      acc[j][3] += dx1 * (fb * (float)cq[3] - mb * (float)cm[3]);
    }
  }
}

// the 16 6-bit scales of a Q3_K block (ggml packing): byte j of word w = scale 4w + j
__device__ __forceinline__ void q3_scales(const uint8_t *p, unsigned (&s)[4]) {
  unsigned a = __ldg((const unsigned *)p), c = __ldg((const unsigned *)p + 1), t = __ldg((const unsigned *)p + 2);
  s[0] = (a & 0x0f0f0f0fu) | ((t & 0x03030303u) << 4);
  s[1] = (c & 0x0f0f0f0fu) | (((t >> 2) & 0x03030303u) << 4);
  s[2] = ((a >> 4) & 0x0f0f0f0fu) | (((t >> 4) & 0x03030303u) << 4);
  s[3] = ((c >> 4) & 0x0f0f0f0fu) | (((t >> 6) & 0x03030303u) << 4);
}

// Q3_K: x-block = 1 block, k16 mma per 16-weight sub-block (sub-block 4h + s), integer scale per sub-block
template <int NM>
__device__ __forceinline__ void tile_q3(const uint8_t *const (&m)[NM], int rows, int k, int ra, int rb, const XQ &x,
                                        const Lane &L, float (&acc)[NM][4]) {
  const int nb = k >> 8;
  const size_t ph = (size_t)rows * nb * 64, ps = (size_t)rows * nb * 96, pd = (size_t)rows * nb * 108;
  for (int xb = L.k0; xb < nb; xb += KS) {
    int4 X[4], la[NM], lb[NM];
    int2 na[NM], nbm[NM];
    float fa[NM], fb[NM];
#pragma unroll
    for (int j = 0; j < NM; j++) {
      size_t oa = ((size_t)ra * nb + xb) * 4 + L.q, ob = ((size_t)rb * nb + xb) * 4 + L.q;
      la[j] = __ldg((const int4 *)(m[j] + oa * 16));
      lb[j] = __ldg((const int4 *)(m[j] + ob * 16));
      na[j] = __ldg((const int2 *)(m[j] + ph + oa * 8));
      nbm[j] = __ldg((const int2 *)(m[j] + ph + ob * 8));
      fa[j] = __half2float(__ldg((const __half *)(m[j] + pd) + (size_t)ra * nb + xb));
      fb[j] = __half2float(__ldg((const __half *)(m[j] + pd) + (size_t)rb * nb + xb));
    }
    float dx0, dx1;
    load_x(x, k, xb, L, X, dx0, dx1);
#pragma unroll
    for (int j = 0; j < NM; j++) {
      unsigned sa[4], sb[4];
      q3_scales(m[j] + ps + ((size_t)ra * nb + xb) * 12, sa);
      q3_scales(m[j] + ps + ((size_t)rb * nb + xb) * 12, sb);
      int is[4] = {0, 0, 0, 0};
#pragma unroll
      for (int h = 0; h < 4; h++) {
        unsigned A = (unsigned)comp4(la[j], h), B = (unsigned)comp4(lb[j], h);
        unsigned NA = (unsigned)(h < 2 ? na[j].x : na[j].y) >> (4 * (h & 1)), NB = (unsigned)(h < 2 ? nbm[j].x : nbm[j].y) >> (4 * (h & 1));
#pragma unroll
        for (int s = 0; s < 4; s++) {
          unsigned qa = ((A >> (2 * s)) & 0x03030303u) | ((NA >> s) & 0x01010101u) * 0xfcu;
          unsigned qb = ((B >> (2 * s)) & 0x03030303u) | ((NB >> s) & 0x01010101u) * 0xfcu;
          int c[4];
          mma16(c, qa, qb, comp4(X[h], s));
          int sub = 4 * h + s;
          int va = (int)((sa[sub >> 2] >> (8 * (sub & 3))) & 0xff) - 32, vb = (int)((sb[sub >> 2] >> (8 * (sub & 3))) & 0xff) - 32;
          is[0] += va * c[0];
          is[1] += va * c[1];
          is[2] += vb * c[2];
          is[3] += vb * c[3];
        }
      }
      acc[j][0] += fa[j] * dx0 * (float)is[0];
      acc[j][1] += fa[j] * dx1 * (float)is[1];
      acc[j][2] += fb[j] * dx0 * (float)is[2];
      acc[j][3] += fb[j] * dx1 * (float)is[3];
    }
  }
}

// Q8_0: x-block = 4 chunks of 2 blocks
template <int NM>
__device__ __forceinline__ void tile_q8(const uint8_t *const (&m)[NM], int rows, int k, int ra, int rb, const XQ &x,
                                        const Lane &L, float (&acc)[NM][4]) {
  const int nu = k >> 6, ng = k >> 8;
  const size_t pd = (size_t)rows * k;
  for (int xb = L.k0; xb < ng; xb += KS) {
    int4 X[4];
    float dx0, dx1;
    load_x(x, k, xb, L, X, dx0, dx1);
#pragma unroll
    for (int j = 0; j < NM; j++) {
      int4 da = __ldg((const int4 *)(m[j] + pd + ((size_t)ra * (k >> 5) + 8 * xb) * 2));
      int4 db = __ldg((const int4 *)(m[j] + pd + ((size_t)rb * (k >> 5) + 8 * xb) * 2));
      float p[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int h = 0; h < 4; h++) {
        int4 A = __ldg((const int4 *)(m[j] + (((size_t)ra * nu + 4 * xb + h) * 4 + L.q) * 16));
        int4 B = __ldg((const int4 *)(m[j] + (((size_t)rb * nu + 4 * xb + h) * 4 + L.q) * 16));
#pragma unroll
        for (int hb = 0; hb < 2; hb++) {
          int c[4] = {0, 0, 0, 0};
          if (hb == 0) mma32(c, A.x, B.x, A.y, B.y, X[h].x, X[h].y);
          else mma32(c, A.z, B.z, A.w, B.w, X[h].z, X[h].w);
          float fa = h2f((unsigned)comp4(da, h), hb), fb = h2f((unsigned)comp4(db, h), hb);
          p[0] += fa * (float)c[0];
          p[1] += fa * (float)c[1];
          p[2] += fb * (float)c[2];
          p[3] += fb * (float)c[3];
        }
      }
      acc[j][0] += p[0] * dx0;
      acc[j][1] += p[1] * dx1;
      acc[j][2] += p[2] * dx0;
      acc[j][3] += p[3] * dx1;
    }
  }
}

// MXFP4: tile_q8 with the 16 bytes decoded from 8 (f4x4) and E8M0 block scales
template <int NM>
__device__ __forceinline__ void tile_f4(const uint8_t *const (&m)[NM], int rows, int k, int ra, int rb, const XQ &x,
                                        const Lane &L, float (&acc)[NM][4]) {
  const int nu = k >> 6, ng = k >> 8;
  const size_t pe = (size_t)rows * k / 2;
  for (int xb = L.k0; xb < ng; xb += KS) {
    int4 X[4];
    float dx0, dx1;
    load_x(x, k, xb, L, X, dx0, dx1);
#pragma unroll
    for (int j = 0; j < NM; j++) {
      uint2 ea = __ldg((const uint2 *)(m[j] + pe + (size_t)ra * (k >> 5) + 8 * xb));
      uint2 eb = __ldg((const uint2 *)(m[j] + pe + (size_t)rb * (k >> 5) + 8 * xb));
      float p[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int h = 0; h < 4; h++) {
        uint2 pa = __ldg((const uint2 *)(m[j] + (((size_t)ra * nu + 4 * xb + h) * 4 + L.q) * 8));
        uint2 pb = __ldg((const uint2 *)(m[j] + (((size_t)rb * nu + 4 * xb + h) * 4 + L.q) * 8));
#pragma unroll
        for (int hb = 0; hb < 2; hb++) {
          unsigned wa = hb ? pa.y : pa.x, wb = hb ? pb.y : pb.x;
          int c[4] = {0, 0, 0, 0};
          mma32(c, f4x4(wa & 0xFFFF), f4x4(wb & 0xFFFF), f4x4(wa >> 16), f4x4(wb >> 16), hb ? X[h].z : X[h].x,
                hb ? X[h].w : X[h].y);
          int sh = 8 * ((2 * h + hb) & 3);
          float fa = e8m0h(((h < 2 ? ea.x : ea.y) >> sh) & 0xFF), fb = e8m0h(((h < 2 ? eb.x : eb.y) >> sh) & 0xFF);
          p[0] += fa * (float)c[0];
          p[1] += fa * (float)c[1];
          p[2] += fb * (float)c[2];
          p[3] += fb * (float)c[3];
        }
      }
      acc[j][0] += p[0] * dx0;
      acc[j][1] += p[1] * dx1;
      acc[j][2] += p[2] * dx0;
      acc[j][3] += p[3] * dx1;
    }
  }
}

// [qwen4exp] IQ4_NL (XS = false: f16 d per 32, k % 64 == 0, partial x-blocks) and IQ4_XS (XS = true: integer
// sub-scales ls - 32 per 32 accumulated over the 256-block, then its d; k % 256 == 0). MXFP4's mma with kv decode.
template <int NM, bool XS>
__device__ __forceinline__ void tile_i4(const uint8_t *const (&m)[NM], int rows, int k, int ra, int rb, const XQ &x,
                                        const Lane &L, float (&acc)[NM][4]) {
  const int nu = k >> 6, ng = (k + 255) >> 8, n32 = k >> 5;
  const size_t pe = (size_t)rows * k / 2;
  for (int xb = L.k0; xb < ng; xb += KS) {
    int4 X[4];
    float dx0, dx1;
    load_x(x, k, xb, L, X, dx0, dx1);
    const int hn = min(4, nu - 4 * xb);
#pragma unroll
    for (int j = 0; j < NM; j++) {
      float p[4] = {0.f, 0.f, 0.f, 0.f};
      int is[4] = {0, 0, 0, 0};
      uint2 ha = make_uint2(0, 0), hb2 = make_uint2(0, 0);
      if (XS) {
        ha = __ldg((const uint2 *)(m[j] + pe) + (size_t)ra * ng + xb);
        hb2 = __ldg((const uint2 *)(m[j] + pe) + (size_t)rb * ng + xb);
      }
#pragma unroll
      for (int h = 0; h < 4; h++) {
        if (h >= hn) break;
        const uint2 pa = __ldg((const uint2 *)(m[j] + (((size_t)ra * nu + 4 * xb + h) * 4 + L.q) * 8));
        const uint2 pb = __ldg((const uint2 *)(m[j] + (((size_t)rb * nu + 4 * xb + h) * 4 + L.q) * 8));
        unsigned da = 0, db = 0;
        if (!XS) {
          da = __ldg((const unsigned *)(m[j] + pe + ((size_t)ra * n32 + 8 * xb + 2 * h) * 2));
          db = __ldg((const unsigned *)(m[j] + pe + ((size_t)rb * n32 + 8 * xb + 2 * h) * 2));
        }
#pragma unroll
        for (int hb = 0; hb < 2; hb++) {
          const unsigned wa = hb ? pa.y : pa.x, wb = hb ? pb.y : pb.x;
          int c[4] = {0, 0, 0, 0};
          mma32(c, iq4x4(wa & 0xFFFF), iq4x4(wb & 0xFFFF), iq4x4(wa >> 16), iq4x4(wb >> 16), hb ? X[h].z : X[h].x,
                hb ? X[h].w : X[h].y);
          if (XS) {
            const int u = 2 * h + hb;
            const int la = (int)(((ha.y >> (4 * u)) & 15) | ((ha.x >> (16 + 2 * u)) & 3) << 4) - 32;
            const int lb = (int)(((hb2.y >> (4 * u)) & 15) | ((hb2.x >> (16 + 2 * u)) & 3) << 4) - 32;
            is[0] += la * c[0];
            is[1] += la * c[1];
            is[2] += lb * c[2];
            is[3] += lb * c[3];
          } else {
            const float fa = h2f(da, hb), fb = h2f(db, hb);
            p[0] += fa * (float)c[0];
            p[1] += fa * (float)c[1];
            p[2] += fb * (float)c[2];
            p[3] += fb * (float)c[3];
          }
        }
      }
      if (XS) {
        const float fa = h2f(ha.x, 0), fb = h2f(hb2.x, 0);
        p[0] = fa * (float)is[0];
        p[1] = fa * (float)is[1];
        p[2] = fb * (float)is[2];
        p[3] = fb * (float)is[3];
      }
      acc[j][0] += p[0] * dx0;
      acc[j][1] += p[1] * dx1;
      acc[j][2] += p[2] * dx0;
      acc[j][3] += p[3] * dx1;
    }
  }
}

// IQ2_XXS: x-block = 1 block, mma32 per sub-block (scale per 32)
template <int NM>
__device__ __forceinline__ void tile_i2xxs(const uint8_t *const (&m)[NM], int rows, int k, int ra, int rb, const XQ &x,
                                           const Lane &L, float (&acc)[NM][4]) {
  const int nb = k >> 8, p = L.q >> 1, hf = L.q & 1;
  const size_t ps = (size_t)rows * nb * 32, pd = (size_t)rows * nb * 64;
  for (int xb = L.k0; xb < nb; xb += KS) {
    int4 X[4];
    float dx0, dx1;
    load_x(x, k, xb, L, X, dx0, dx1);
#pragma unroll
    for (int j = 0; j < NM; j++) {
      const size_t oa = (size_t)ra * nb + xb, ob = (size_t)rb * nb + xb;
      const int4 ia = __ldg((const int4 *)(m[j] + (oa * 2 + p) * 16)), ib = __ldg((const int4 *)(m[j] + (ob * 2 + p) * 16));
      const int4 wa0 = __ldg((const int4 *)(m[j] + ps + oa * 32)), wa1 = __ldg((const int4 *)(m[j] + ps + oa * 32) + 1);
      const int4 wb0 = __ldg((const int4 *)(m[j] + ps + ob * 32)), wb1 = __ldg((const int4 *)(m[j] + ps + ob * 32) + 1);
      int is[4] = {0, 0, 0, 0};
#pragma unroll
      for (int u = 0; u < 8; u++) {
        const unsigned Ia = (unsigned)comp4(ia, u >> 1) >> (16 * (u & 1)), Ib = (unsigned)comp4(ib, u >> 1) >> (16 * (u & 1));
        const unsigned Wa = (unsigned)comp4(u < 4 ? wa0 : wa1, u & 3), Wb = (unsigned)comp4(u < 4 ? wb0 : wb1, u & 3);
        int c[4] = {0, 0, 0, 0};
        mma32(c, iq2_q4(iq2xxs_grid, Ia & 255, hf, iq_signs8(Wa >> (7 * p))), iq2_q4(iq2xxs_grid, Ib & 255, hf, iq_signs8(Wb >> (7 * p))),
              iq2_q4(iq2xxs_grid, (Ia >> 8) & 255, hf, iq_signs8(Wa >> (7 * p + 14))),
              iq2_q4(iq2xxs_grid, (Ib >> 8) & 255, hf, iq_signs8(Wb >> (7 * p + 14))),
              (u & 1) ? X[u >> 1].z : X[u >> 1].x, (u & 1) ? X[u >> 1].w : X[u >> 1].y);
        const int va = 2 * (int)(Wa >> 28) + 1, vb = 2 * (int)(Wb >> 28) + 1;
        is[0] += va * c[0];
        is[1] += va * c[1];
        is[2] += vb * c[2];
        is[3] += vb * c[3];
      }
      const float fa = 0.125f * __half2float(__ldg((const __half *)(m[j] + pd) + oa));
      const float fb = 0.125f * __half2float(__ldg((const __half *)(m[j] + pd) + ob));
      acc[j][0] += fa * dx0 * (float)is[0];
      acc[j][1] += fa * dx1 * (float)is[1];
      acc[j][2] += fb * dx0 * (float)is[2];
      acc[j][3] += fb * dx1 * (float)is[3];
    }
  }
}

// IQ3_XXS: one x-block, mma32 per 32-weight sub-block. A lane owns two 4-weight codebook entries,
// signed by the low/high nibble of the parity-expanded sign byte; integer odd scales accumulate before d / 4.
template <int NM>
__device__ __forceinline__ void tile_i3xxs(const uint8_t *const (&m)[NM], int rows, int k, int ra, int rb, const XQ &x,
                                           const Lane &L, float (&acc)[NM][4]) {
  const int nb = k >> 8, p = L.q >> 1, sh = 4 * (L.q & 1);
  const size_t ps = (size_t)rows * nb * 64, pd = (size_t)rows * nb * 96;
  for (int xb = L.k0; xb < nb; xb += KS) {
    int4 X[4];
    float dx0, dx1;
    load_x(x, k, xb, L, X, dx0, dx1);
#pragma unroll
    for (int j = 0; j < NM; j++) {
      const size_t oa = (size_t)ra * nb + xb, ob = (size_t)rb * nb + xb;
      const int4 ia = __ldg((const int4 *)(m[j] + (oa * 4 + L.q) * 16)), ib = __ldg((const int4 *)(m[j] + (ob * 4 + L.q) * 16));
      const int4 wa0 = __ldg((const int4 *)(m[j] + ps + oa * 32)), wa1 = __ldg((const int4 *)(m[j] + ps + oa * 32) + 1);
      const int4 wb0 = __ldg((const int4 *)(m[j] + ps + ob * 32)), wb1 = __ldg((const int4 *)(m[j] + ps + ob * 32) + 1);
      int is[4] = {0, 0, 0, 0};
#pragma unroll
      for (int u = 0; u < 8; u++) {
        const unsigned Ia = (unsigned)comp4(ia, u >> 1) >> (16 * (u & 1)), Ib = (unsigned)comp4(ib, u >> 1) >> (16 * (u & 1));
        const unsigned Wa = (unsigned)comp4(u < 4 ? wa0 : wa1, u & 3), Wb = (unsigned)comp4(u < 4 ? wb0 : wb1, u & 3);
        int c[4] = {0, 0, 0, 0};
        mma32(c, iq3_q4(Ia & 255, iq_signs8(Wa >> (7 * p)) >> sh), iq3_q4(Ib & 255, iq_signs8(Wb >> (7 * p)) >> sh),
              iq3_q4((Ia >> 8) & 255, iq_signs8(Wa >> (7 * p + 14)) >> sh),
              iq3_q4((Ib >> 8) & 255, iq_signs8(Wb >> (7 * p + 14)) >> sh),
              (u & 1) ? X[u >> 1].z : X[u >> 1].x, (u & 1) ? X[u >> 1].w : X[u >> 1].y);
        const int va = 2 * (int)(Wa >> 28) + 1, vb = 2 * (int)(Wb >> 28) + 1;
        is[0] += va * c[0];
        is[1] += va * c[1];
        is[2] += vb * c[2];
        is[3] += vb * c[3];
      }
      const float fa = 0.25f * __half2float(__ldg((const __half *)(m[j] + pd) + oa));
      const float fb = 0.25f * __half2float(__ldg((const __half *)(m[j] + pd) + ob));
      acc[j][0] += fa * dx0 * (float)is[0];
      acc[j][1] += fa * dx1 * (float)is[1];
      acc[j][2] += fb * dx0 * (float)is[2];
      acc[j][3] += fb * dx1 * (float)is[3];
    }
  }
}

// IQ2_XS (sh = 0: qs u16 = 9-bit index + 7 sign bits) and IQ2_S (index low byte + 2 qh bits, sign byte):
// x-block = 1 block, mma16 per 16 weights (scale per 16)
template <int NM, bool S>
__device__ __forceinline__ void tile_i2xs(const uint8_t *const (&m)[NM], int rows, int k, int ra, int rb, const XQ &x,
                                          const Lane &L, float (&acc)[NM][4]) {
  const int nb = k >> 8, p = L.q >> 1, hf = L.q & 1;
  const size_t ph = (size_t)rows * nb * 64, ps = (size_t)rows * nb * (S ? 72 : 64), pd = (size_t)rows * nb * (S ? 80 : 72);
  const uint64_t *grid = S ? iq2s_grid : iq2xs_grid;
  for (int xb = L.k0; xb < nb; xb += KS) {
    int4 X[4];
    float dx0, dx1;
    load_x(x, k, xb, L, X, dx0, dx1);
#pragma unroll
    for (int j = 0; j < NM; j++) {
      const size_t oa = (size_t)ra * nb + xb, ob = (size_t)rb * nb + xb;
      const int4 qa0 = __ldg((const int4 *)(m[j] + (oa * 2 + p) * 32)), qa1 = __ldg((const int4 *)(m[j] + (oa * 2 + p) * 32) + 1);
      const int4 qb0 = __ldg((const int4 *)(m[j] + (ob * 2 + p) * 32)), qb1 = __ldg((const int4 *)(m[j] + (ob * 2 + p) * 32) + 1);
      const uint2 sa = __ldg((const uint2 *)(m[j] + ps + oa * 8)), sb = __ldg((const uint2 *)(m[j] + ps + ob * 8));
      uint2 ha = make_uint2(0, 0), hb = make_uint2(0, 0);
      if (S) {
        ha = __ldg((const uint2 *)(m[j] + ph + oa * 8));
        hb = __ldg((const uint2 *)(m[j] + ph + ob * 8));
      }
      int is[4] = {0, 0, 0, 0};
#pragma unroll
      for (int u = 0; u < 8; u++) {
        const unsigned Qa = (unsigned)comp4(u < 4 ? qa0 : qa1, u & 3), Qb = (unsigned)comp4(u < 4 ? qb0 : qb1, u & 3);
        const int sh = 8 * (u & 3);
        const unsigned Sa = ((u < 4 ? sa.x : sa.y) >> sh) & 255, Sb = ((u < 4 ? sb.x : sb.y) >> sh) & 255;
        unsigned a[2], b[2];
#pragma unroll
        for (int jj = 0; jj < 2; jj++) {  // group p + 2 jj
          if (S) {
            const int l = p + 2 * jj;
            const unsigned Ha = ((u < 4 ? ha.x : ha.y) >> sh) & 255, Hb = ((u < 4 ? hb.x : hb.y) >> sh) & 255;
            a[jj] = iq2_q4(grid, ((Qa >> (8 * jj)) & 255) | ((Ha << (8 - 2 * l)) & 0x300), hf, (Qa >> (16 + 8 * jj)) & 255);
            b[jj] = iq2_q4(grid, ((Qb >> (8 * jj)) & 255) | ((Hb << (8 - 2 * l)) & 0x300), hf, (Qb >> (16 + 8 * jj)) & 255);
          } else {
            const unsigned qa = (Qa >> (16 * jj)) & 0xFFFF, qb = (Qb >> (16 * jj)) & 0xFFFF;
            a[jj] = iq2_q4(grid, qa & 511, hf, iq_signs8(qa >> 9));
            b[jj] = iq2_q4(grid, qb & 511, hf, iq_signs8(qb >> 9));
          }
          int c[4];
          mma16(c, a[jj], b[jj], jj ? ((u & 1) ? X[u >> 1].w : X[u >> 1].y) : ((u & 1) ? X[u >> 1].z : X[u >> 1].x));
          const int va = 2 * (int)((Sa >> (4 * jj)) & 15) + 1, vb = 2 * (int)((Sb >> (4 * jj)) & 15) + 1;
          is[0] += va * c[0];
          is[1] += va * c[1];
          is[2] += vb * c[2];
          is[3] += vb * c[3];
        }
      }
      const float fa = 0.125f * __half2float(__ldg((const __half *)(m[j] + pd) + oa));
      const float fb = 0.125f * __half2float(__ldg((const __half *)(m[j] + pd) + ob));
      acc[j][0] += fa * dx0 * (float)is[0];
      acc[j][1] += fa * dx1 * (float)is[1];
      acc[j][2] += fb * dx0 * (float)is[2];
      acc[j][3] += fb * dx1 * (float)is[3];
    }
  }
}

// IQ1_S: x-block = 1 block, mma32 per sub-block on 8 g +- 1 (scale per 32: d (2 ls + 1) / 8)
template <int NM>
__device__ __forceinline__ void tile_i1s(const uint8_t *const (&m)[NM], int rows, int k, int ra, int rb, const XQ &x,
                                         const Lane &L, float (&acc)[NM][4]) {
  const int nb = k >> 8, p = L.q >> 1, hf = L.q & 1;
  const size_t ph = (size_t)rows * nb * 32, pd = (size_t)rows * nb * 48;
  for (int xb = L.k0; xb < nb; xb += KS) {
    int4 X[4];
    float dx0, dx1;
    load_x(x, k, xb, L, X, dx0, dx1);
#pragma unroll
    for (int j = 0; j < NM; j++) {
      const size_t oa = (size_t)ra * nb + xb, ob = (size_t)rb * nb + xb;
      const int4 ia = __ldg((const int4 *)(m[j] + (oa * 2 + p) * 16)), ib = __ldg((const int4 *)(m[j] + (ob * 2 + p) * 16));
      const int4 ha = __ldg((const int4 *)(m[j] + ph + oa * 16)), hb = __ldg((const int4 *)(m[j] + ph + ob * 16));
      int is[4] = {0, 0, 0, 0};
#pragma unroll
      for (int u = 0; u < 8; u++) {
        const unsigned Ia = (unsigned)comp4(ia, u >> 1) >> (16 * (u & 1)), Ib = (unsigned)comp4(ib, u >> 1) >> (16 * (u & 1));
        const unsigned Ha = ((unsigned)comp4(ha, u >> 1) >> (16 * (u & 1))) & 0xFFFF;
        const unsigned Hb = ((unsigned)comp4(hb, u >> 1) >> (16 * (u & 1))) & 0xFFFF;
        int c[4] = {0, 0, 0, 0};
        mma32(c, iq1_q4((Ia & 255) | ((Ha >> (3 * p)) & 7) << 8, hf, Ha & 0x8000),
              iq1_q4((Ib & 255) | ((Hb >> (3 * p)) & 7) << 8, hf, Hb & 0x8000),
              iq1_q4(((Ia >> 8) & 255) | ((Ha >> (3 * p + 6)) & 7) << 8, hf, Ha & 0x8000),
              iq1_q4(((Ib >> 8) & 255) | ((Hb >> (3 * p + 6)) & 7) << 8, hf, Hb & 0x8000),
              (u & 1) ? X[u >> 1].z : X[u >> 1].x, (u & 1) ? X[u >> 1].w : X[u >> 1].y);
        const int va = 2 * (int)((Ha >> 12) & 7) + 1, vb = 2 * (int)((Hb >> 12) & 7) + 1;
        is[0] += va * c[0];
        is[1] += va * c[1];
        is[2] += vb * c[2];
        is[3] += vb * c[3];
      }
      const float fa = 0.125f * __half2float(__ldg((const __half *)(m[j] + pd) + oa));
      const float fb = 0.125f * __half2float(__ldg((const __half *)(m[j] + pd) + ob));
      acc[j][0] += fa * dx0 * (float)is[0];
      acc[j][1] += fa * dx1 * (float)is[1];
      acc[j][2] += fb * dx0 * (float)is[2];
      acc[j][3] += fb * dx1 * (float)is[3];
    }
  }
}

// IQ1_M: x-block = 1 block, mma16 per 16 weights (a scale per 16, a delta sign per 8 in the qh nibble)
template <int NM>
__device__ __forceinline__ void tile_i1m(const uint8_t *const (&m)[NM], int rows, int k, int ra, int rb, const XQ &x,
                                         const Lane &L, float (&acc)[NM][4]) {
  const int nb = k >> 8, p = L.q >> 1, hf = L.q & 1;
  const size_t ph = (size_t)rows * nb * 32, ps = (size_t)rows * nb * 48;
  for (int xb = L.k0; xb < nb; xb += KS) {
    int4 X[4];
    float dx0, dx1;
    load_x(x, k, xb, L, X, dx0, dx1);
#pragma unroll
    for (int j = 0; j < NM; j++) {
      const size_t oa = (size_t)ra * nb + xb, ob = (size_t)rb * nb + xb;
      const int4 ia = __ldg((const int4 *)(m[j] + (oa * 2 + p) * 16)), ib = __ldg((const int4 *)(m[j] + (ob * 2 + p) * 16));
      const int4 ha = __ldg((const int4 *)(m[j] + ph + oa * 16)), hb = __ldg((const int4 *)(m[j] + ph + ob * 16));
      const uint2 sa = __ldg((const uint2 *)(m[j] + ps + oa * 8)), sb = __ldg((const uint2 *)(m[j] + ps + ob * 8));
      int is[4] = {0, 0, 0, 0};
#pragma unroll
      for (int u = 0; u < 8; u++) {
        // index low bytes of groups p, p + 2 of sub-block u; qh bytes 2u, 2u + 1 (groups 4u, 4u + 1 / 4u + 2, 4u + 3)
        const unsigned Ia = (unsigned)comp4(ia, u >> 1) >> (16 * (u & 1)), Ib = (unsigned)comp4(ib, u >> 1) >> (16 * (u & 1));
        const unsigned Ha = (unsigned)comp4(ha, u >> 1) >> (16 * (u & 1)), Hb = (unsigned)comp4(hb, u >> 1) >> (16 * (u & 1));
        const unsigned Sa = (u < 4 ? sa.x : sa.y) >> (16 * ((u >> 1) & 1)), Sb = (u < 4 ? sb.x : sb.y) >> (16 * ((u >> 1) & 1));
#pragma unroll
        for (int jj = 0; jj < 2; jj++) {  // group p + 2 jj: qh byte 2u + jj, nibble p; scale of 16-block 2u + jj
          const unsigned na = (Ha >> (8 * jj + 4 * p)) & 15, nbb = (Hb >> (8 * jj + 4 * p)) & 15;
          int c[4];
          mma16(c, iq1_q4(((Ia >> (8 * jj)) & 255) | (na & 7) << 8, hf, na & 8),
                iq1_q4(((Ib >> (8 * jj)) & 255) | (nbb & 7) << 8, hf, nbb & 8),
                jj ? ((u & 1) ? X[u >> 1].w : X[u >> 1].y) : ((u & 1) ? X[u >> 1].z : X[u >> 1].x));
          const int sh = 3 * (2 * (u & 1) + jj);
          const int va = 2 * (int)((Sa >> sh) & 7) + 1, vb = 2 * (int)((Sb >> sh) & 7) + 1;
          is[0] += va * c[0];
          is[1] += va * c[1];
          is[2] += vb * c[2];
          is[3] += vb * c[3];
        }
      }
      const float fa = 0.125f * iq1m_d(sa), fb = 0.125f * iq1m_d(sb);
      acc[j][0] += fa * dx0 * (float)is[0];
      acc[j][1] += fa * dx1 * (float)is[1];
      acc[j][2] += fb * dx0 * (float)is[2];
      acc[j][3] += fb * dx1 * (float)is[3];
    }
  }
}

// 4 unsigned nibbles (bits 0..15) -> 4 int8 bytes 0..15
__device__ __forceinline__ unsigned u4_expand(unsigned v16) {
  return (v16 & 0x000Fu) | ((v16 & 0x00F0u) << 4) | ((v16 & 0x0F00u) << 8) | ((v16 & 0xF000u) << 12);
}

// Q4_K / Q5_K 6-bit scale and min for sub-block s (0..7) from 12 raw scale bytes (3 u32 words)
__device__ __forceinline__ void k4_sc_mn(const unsigned (&scw)[3], int s, int &sc, int &mn) {
  if (s < 4) {
    sc = (int)((scw[0] >> (8 * s)) & 63u);
    mn = (int)((scw[1] >> (8 * s)) & 63u);
  } else {
    const int k = s - 4;
    const unsigned b = (scw[2] >> (8 * k)) & 0xFFu;
    sc = (int)((b & 15u) | (((scw[0] >> (8 * k + 6)) & 3u) << 4));
    mn = (int)((b >> 4) | (((scw[1] >> (8 * k + 6)) & 3u) << 4));
  }
}

// Q4_K (HS = false) and Q5_K (HS = true): x-block = 1 block, mma32 per 32-weight sub-block for q*x and m*x.
template <int NM, bool Q5>
__device__ __forceinline__ void tile_q45k(const uint8_t *const (&m)[NM], int rows, int k, int ra, int rb, const XQ &x,
                                          const Lane &L, float (&acc)[NM][4]) {
  const int nu = k >> 6, nb = k >> 8;
  const size_t R = (size_t)rows * nb;
  const size_t ph = R * 128;
  const size_t ps = Q5 ? R * 160 : R * 128;
  const size_t pd = Q5 ? R * 172 : R * 140;
  for (int xb = L.k0; xb < nb; xb += KS) {
    int4 X[4];
    float dx0, dx1;
    load_x(x, k, xb, L, X, dx0, dx1);
#pragma unroll
    for (int j = 0; j < NM; j++) {
      const size_t oa = (size_t)ra * nb + xb, ob = (size_t)rb * nb + xb;
      unsigned sca[3], scb[3];
      const unsigned *psa = (const unsigned *)(m[j] + ps + oa * 12);
      const unsigned *psb = (const unsigned *)(m[j] + ps + ob * 12);
      sca[0] = __ldg(psa);
      sca[1] = __ldg(psa + 1);
      sca[2] = __ldg(psa + 2);
      scb[0] = __ldg(psb);
      scb[1] = __ldg(psb + 1);
      scb[2] = __ldg(psb + 2);
      uint2 qha = make_uint2(0, 0), qhb = make_uint2(0, 0);
      if constexpr (Q5) {
        qha = __ldg((const uint2 *)(m[j] + ph + (oa * 4 + L.q) * 8));
        qhb = __ldg((const uint2 *)(m[j] + ph + (ob * 4 + L.q) * 8));
      }
      int isq[4] = {0, 0, 0, 0}, ism[4] = {0, 0, 0, 0};
#pragma unroll
      for (int h = 0; h < 4; h++) {
        const uint2 pa = __ldg((const uint2 *)(m[j] + (((size_t)ra * nu + 4 * xb + h) * 4 + L.q) * 8));
        const uint2 pb = __ldg((const uint2 *)(m[j] + (((size_t)rb * nu + 4 * xb + h) * 4 + L.q) * 8));
#pragma unroll
        for (int hb = 0; hb < 2; hb++) {
          const unsigned wa = hb ? pa.y : pa.x, wb = hb ? pb.y : pb.x;
          unsigned qa0 = u4_expand(wa & 0xFFFFu), qb0 = u4_expand(wb & 0xFFFFu);
          unsigned qa1 = u4_expand(wa >> 16), qb1 = u4_expand(wb >> 16);
          if constexpr (Q5) {
            const unsigned ha = (h < 2 ? qha.x : qha.y) >> (4 * (h & 1) + 2 * hb);
            const unsigned hbb = (h < 2 ? qhb.x : qhb.y) >> (4 * (h & 1) + 2 * hb);
            qa0 |= (ha & 0x01010101u) << 4;
            qb0 |= (hbb & 0x01010101u) << 4;
            qa1 |= ((ha >> 1) & 0x01010101u) << 4;
            qb1 |= ((hbb >> 1) & 0x01010101u) << 4;
          }
          const int bx0 = hb ? X[h].z : X[h].x, bx1 = hb ? X[h].w : X[h].y;
          int c[4] = {0, 0, 0, 0};
          mma32(c, qa0, qb0, qa1, qb1, bx0, bx1);
          int sa, ma, sb, mb;
          k4_sc_mn(sca, 2 * h + hb, sa, ma);
          k4_sc_mn(scb, 2 * h + hb, sb, mb);
          isq[0] += sa * c[0];
          isq[1] += sa * c[1];
          isq[2] += sb * c[2];
          isq[3] += sb * c[3];
          const unsigned ma32 = (unsigned)ma * 0x01010101u, mb32 = (unsigned)mb * 0x01010101u;
          mma32(ism, ma32, mb32, ma32, mb32, bx0, bx1);
        }
      }
      const unsigned da = __ldg((const unsigned *)(m[j] + pd) + oa), db = __ldg((const unsigned *)(m[j] + pd) + ob);
      const float fa = h2f(da, 0), fb = h2f(db, 0), dma = h2f(da, 1), dmb = h2f(db, 1);
      acc[j][0] += dx0 * (fa * (float)isq[0] - dma * (float)ism[0]);
      acc[j][1] += dx1 * (fa * (float)isq[1] - dma * (float)ism[1]);
      acc[j][2] += dx0 * (fb * (float)isq[2] - dmb * (float)ism[2]);
      acc[j][3] += dx1 * (fb * (float)isq[3] - dmb * (float)ism[3]);
    }
  }
}

// Q6_K: x-block = 1 block, mma16 per 16-weight sub-block (signed 6-bit q - 32, signed int8 scale)
template <int NM>
__device__ __forceinline__ void tile_q6k(const uint8_t *const (&m)[NM], int rows, int k, int ra, int rb, const XQ &x,
                                         const Lane &L, float (&acc)[NM][4]) {
  const int nu = k >> 6, nb = k >> 8;
  const size_t R = (size_t)rows * nb;
  const size_t ph = R * 128, ps = R * 192, pd = R * 208;
  for (int xb = L.k0; xb < nb; xb += KS) {
    int4 X[4];
    float dx0, dx1;
    load_x(x, k, xb, L, X, dx0, dx1);
#pragma unroll
    for (int j = 0; j < NM; j++) {
      const size_t oa = (size_t)ra * nb + xb, ob = (size_t)rb * nb + xb;
      const int4 qha = __ldg((const int4 *)(m[j] + ph + (oa * 4 + L.q) * 16));
      const int4 qhb = __ldg((const int4 *)(m[j] + ph + (ob * 4 + L.q) * 16));
      const int4 sa = __ldg((const int4 *)(m[j] + ps + oa * 16));
      const int4 sb = __ldg((const int4 *)(m[j] + ps + ob * 16));
      int is[4] = {0, 0, 0, 0};
#pragma unroll
      for (int h = 0; h < 4; h++) {
        const uint2 pa = __ldg((const uint2 *)(m[j] + (((size_t)ra * nu + 4 * xb + h) * 4 + L.q) * 8));
        const uint2 pb = __ldg((const uint2 *)(m[j] + (((size_t)rb * nu + 4 * xb + h) * 4 + L.q) * 8));
        const unsigned QHA = (unsigned)comp4(qha, h), QHB = (unsigned)comp4(qhb, h);
        const unsigned SA = (unsigned)comp4(sa, h), SB = (unsigned)comp4(sb, h);
#pragma unroll
        for (int s = 0; s < 4; s++) {
          const unsigned wa = ((s < 2 ? pa.x : pa.y) >> (16 * (s & 1))) & 0xFFFFu;
          const unsigned wb = ((s < 2 ? pb.x : pb.y) >> (16 * (s & 1))) & 0xFFFFu;
          const unsigned qa = __vsub4(u4_expand(wa) | (((QHA >> (2 * s)) & 0x03030303u) << 4), 0x20202020u);
          const unsigned qb = __vsub4(u4_expand(wb) | (((QHB >> (2 * s)) & 0x03030303u) << 4), 0x20202020u);
          int c[4];
          mma16(c, qa, qb, comp4(X[h], s));
          const int va = (int)(int8_t)((SA >> (8 * s)) & 0xFFu);
          const int vb = (int)(int8_t)((SB >> (8 * s)) & 0xFFu);
          is[0] += va * c[0];
          is[1] += va * c[1];
          is[2] += vb * c[2];
          is[3] += vb * c[3];
        }
      }
      const float fa = __half2float(__ldg((const __half *)(m[j] + pd) + oa));
      const float fb = __half2float(__ldg((const __half *)(m[j] + pd) + ob));
      acc[j][0] += fa * dx0 * (float)is[0];
      acc[j][1] += fa * dx1 * (float)is[1];
      acc[j][2] += fb * dx0 * (float)is[2];
      acc[j][3] += fb * dx1 * (float)is[3];
    }
  }
}

template <int NM>
__device__ __forceinline__ void tile_dot(int ty, const uint8_t *const (&m)[NM], int rows, int k, int ra, int rb,
                                         const XQ &x, const Lane &L, float (&acc)[NM][4]) {
  if (ty == RP_Q2) tile_q2<NM>(m, rows, k, ra, rb, x, L, acc);
  else if (ty == RP_T1) tile_t1<NM>(m, rows, k, ra, rb, x, L, acc);
  else if (ty == RP_Q2K) tile_q2k<NM>(m, rows, k, ra, rb, x, L, acc);
  else if (ty == RP_Q3) tile_q3<NM>(m, rows, k, ra, rb, x, L, acc);
  else if (ty == RP_Q4K) tile_q45k<NM, false>(m, rows, k, ra, rb, x, L, acc);
  else if (ty == RP_Q5K) tile_q45k<NM, true>(m, rows, k, ra, rb, x, L, acc);
  else if (ty == RP_Q6K) tile_q6k<NM>(m, rows, k, ra, rb, x, L, acc);
  else if (ty == RP_Q8) tile_q8<NM>(m, rows, k, ra, rb, x, L, acc);
  else if (ty == RP_F4) tile_f4<NM>(m, rows, k, ra, rb, x, L, acc);
  else if (ty == RP_I2XXS) tile_i2xxs<NM>(m, rows, k, ra, rb, x, L, acc);
  else if (ty == RP_I3XXS) tile_i3xxs<NM>(m, rows, k, ra, rb, x, L, acc);
  else if (ty == RP_I2XS) tile_i2xs<NM, false>(m, rows, k, ra, rb, x, L, acc);
  else if (ty == RP_I2S) tile_i2xs<NM, true>(m, rows, k, ra, rb, x, L, acc);
  else if (ty == RP_I1S) tile_i1s<NM>(m, rows, k, ra, rb, x, L, acc);
  else if (ty == RP_I1M) tile_i1m<NM>(m, rows, k, ra, rb, x, L, acc);
  else if (ty == RP_I4NL) tile_i4<NM, false>(m, rows, k, ra, rb, x, L, acc);
  else if (ty == RP_I4XS) tile_i4<NM, true>(m, rows, k, ra, rb, x, L, acc);
}

// ---------------------------------------------------------------- activations
// x [nvec][k] -> q (permuted, see top), d, s (sums per 64). grid (k / 256, nvec), block 256.
// With sel != 0, block (0, 0) also writes the call's plan: the distinct resident experts among sel [T][K] in first-
// occurrence order, each with every token's pick index and weight (wts [T][K]). plan[0] = count, entry u at plan + 1 +
// u * PLAN_W. x, sel and wts may be mapped host memory (GPU1 reads GPU0's published route in place):
// read once each, uncached. [qwen4exp-spec2] win != 0: a resident expert serves token t only when rowpos[t] is in its
// win [layer * E + e] = (from, to) range (the adaptive tier's per-position residency); the CPU takes the others.
// [qwen4exp-spec4] cflag != 0: the plan waits until the adaptive tier's copies into this layer's regions have landed,
// cflag[layer] (written by the tier's background stream after each layer's copies) >= cneed[layer] (staged per pass);
// every kernel that reads an expert's weights runs after this one. On sm_90+ the next kernel is launched early (PDL)
// only when nothing here can spin: with copies still pending, block (0, 0) lets it launch after its wait (its early
// blocks would otherwise fill the SMs the background stream's repacks need, and the wait would never end: the RTX
// 5090's first Qwen request hung so); pdl_entry's two halves, apart. Elsewhere pdl_entry, a no-op there.
extern "C" __global__ void quant_act(const float *x, int k, int8_t *q, float *d, short *s, const int *sel, const float *wts,
                                     const ExpSlot *tab, int layer, int E, int K, int T, int *plan, const int2 *win,
                                     const int *rowpos, const unsigned *cflag, const unsigned *cneed) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
  const bool early = cflag == nullptr || *(volatile const unsigned *)(cflag + layer) >= cneed[layer];
  if (early) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#else
  pdl_entry();
#endif
  __shared__ float sh[8];
  __shared__ int ss[8], first[128], ssel[128], okp[128];  // T * K <= 128 picks (experts.rs MAXT * MAXK)
  int tid = threadIdx.x;
  // [qwen4exp] grid.x = ceil(k / 256): lanes past k quantize zeros (d over the real values, zero sums), q stride k
  const int nxb = (k + 255) >> 8, col = blockIdx.x * 256 + tid;
  const bool in = col < k;
  size_t i = (size_t)blockIdx.y * k + col;
  float v = in ? __ldcv(x + i) : 0.f, a = warp_max(fabsf(v));
  if ((tid & 31) == 0) sh[tid >> 5] = a;
  __syncthreads();
  a = sh[0];
#pragma unroll
  for (int j = 1; j < 8; j++) a = fmaxf(a, sh[j]);
  float dd = a / 127.f, id = dd > 0.f ? 1.f / dd : 0.f;
  int qv = __float2int_rn(v * id);
  int o = tid & 63;  // weight 16s + 4q + i -> byte 16q + 4s + i of its chunk
  if (in) q[i - o + 16 * ((o >> 2) & 3) + 4 * (o >> 4) + (o & 3)] = (int8_t)qv;
#pragma unroll
  for (int b = 1; b < 32; b <<= 1) qv += __shfl_xor_sync(0xffffffff, qv, b);
  if ((tid & 31) == 0) ss[tid >> 5] = qv;
  __syncthreads();
  if ((tid & 63) == 0) s[((size_t)blockIdx.y * nxb + blockIdx.x) * 4 + (tid >> 6)] = (short)(ss[tid >> 5] + ss[(tid >> 5) + 1]);
  if (tid == 0) d[(size_t)blockIdx.y * nxb + blockIdx.x] = dd;
  if (sel == nullptr || blockIdx.x != 0 || blockIdx.y != 0) return;
  if (cflag != nullptr) {
    if (tid == 0) {
      const unsigned need = cneed[layer];
      while (*(volatile const unsigned *)(cflag + layer) < need) __nanosleep(256);
    }
    __syncthreads();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if (!early) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
  }
  int n = T * K, e = -1, f = 0;
  if (tid < n) ssel[tid] = __ldcv(sel + tid);
  __syncthreads();
  if (tid < n) {
    e = ssel[tid];
    f = tab[layer * E + e].gate != ~0ull;
    if (f && win != nullptr) {
      const int2 w = win[layer * E + e];
      const int p = rowpos[tid / K];
      f = w.x <= p && p < w.y;
    }
    okp[tid] = f;
  }
  __syncthreads();
  if (tid < n)
    for (int j = 0; j < tid; j++) f &= !(ssel[j] == e && okp[j]);
  if (tid < 128) first[tid] = f;
  __syncthreads();
  // [qwen4exp] entries in ascending expert order (a token's sum order then does not depend on the other tokens of the
  // call): first[] doubles as the distinct resident ids (others: INT_MAX)
  __shared__ int ord[128];
  if (tid < 128) ord[tid] = (tid < n && f) ? e : 0x7fffffff;
  __syncthreads();
  if (f) {
    int u = 0;
    for (int j = 0; j < n; j++) u += ord[j] < e;
    int *ent = plan + 1 + u * PLAN_W;
    ent[0] = e;
    ent[1] = 0;
    for (int t = 0; t < 8; t++) {
      int jt = -1;
      if (t < T)
        for (int j = 0; j < K; j++)
          if (ssel[t * K + j] == e && okp[t * K + j]) jt = j;
      ent[2 + t] = jt;
      ent[10 + t] = jt >= 0 ? __float_as_int(__ldcv(wts + t * K + jt)) : 0;
    }
  }
  if (tid == 0) {
    int c = 0;
    for (int j = 0; j < n; j++) c += first[j];
    plan[0] = c;
  }
}

// ---------------------------------------------------------------- single matrix (tests, benchmarks)
// sum acc over the block's KS warps into warp 0 (all threads call); returns true in warp 0
template <int NM>
__device__ __forceinline__ bool ks_sum(float (&acc)[NM][4]) {
  __shared__ float sh[KS - 1][NM * 4][32];
  int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (w)
#pragma unroll
    for (int j = 0; j < NM * 4; j++) sh[w - 1][j][lane] = acc[j >> 2][j & 3];
  __syncthreads();
  if (w) return false;
#pragma unroll
  for (int v = 0; v < KS - 1; v++)
#pragma unroll
    for (int j = 0; j < NM * 4; j++) acc[j >> 2][j & 3] += sh[v][j][lane];
  return true;
}

// y [T][rows] = W x [T][k] for a repacked matrix (type ty), x from quant_act. grid ceil(rows / 16), block 32 * KS
extern "C" __global__ void __launch_bounds__(32 * KS) xgemv(int ty, const uint8_t *w, int rows, int k, int T,
                                                            const int8_t *xq, const float *xd, const short *xs, float *y) {
  pdl_entry();
  int lane = threadIdx.x & 31, g = lane >> 2;
  int r0 = blockIdx.x * 16;
  Lane L{lane & 3, g < T ? g : -1, 2 * (lane & 3) < T ? 2 * (lane & 3) : -1, 2 * (lane & 3) + 1 < T ? 2 * (lane & 3) + 1 : -1, (int)threadIdx.x >> 5};
  int ra = min(r0 + g, rows - 1), rb = min(r0 + g + 8, rows - 1);
  const uint8_t *m[1] = {w};
  float acc[1][4] = {{0.f, 0.f, 0.f, 0.f}};
  tile_dot<1>(ty, m, rows, k, ra, rb, XQ{xq, xd, xs}, L, acc);
  if (!ks_sum<1>(acc)) return;
#pragma unroll
  for (int i = 0; i < 4; i++) {
    int r = r0 + g + (i >> 1) * 8, t = (i & 1) ? L.c1 : L.c0;
    if (t >= 0 && r < rows) y[(size_t)t * rows + r] = acc[0][i];
  }
}

// ---------------------------------------------------------------- device-driven experts, T <= 8 tokens
// h [T][K][inter] = bf16(silu(min(gate x_t, lim)) * clamp(up x_t, -lim, lim) * w) for every (token, pick) whose expert
// is resident; one y-block per plan entry, so an expert picked by several tokens is read once.
// x: quant_act of x [T][dim] (which also wrote plan, with the routing weights). grid (ceil(inter / 16), T * K), block
// 64 * KS. warps [0, KS) run the gate matrix, [KS, 2 KS) up (twice the warps in flight; each matrix's
// x-block split and partial-sum order as with one warp group doing both)
extern "C" __global__ void __launch_bounds__(64 * KS) moe_gu_fast(const ExpSlot *tab, int layer, int E, const int *plan,
                                                             int K, const uint8_t *store,
                                                             const int8_t *xq, const float *xd, const short *xs,
                                                             float *h, int inter, int dim, float lim) {
  pdl_entry();
  __shared__ float sh[2 * KS - 1][4][32];
  if ((int)blockIdx.y >= plan[0]) return;
  const int *ent = plan + 1 + blockIdx.y * PLAN_W;
  int lane = threadIdx.x & 31, g = lane >> 2, q = lane & 3, w = threadIdx.x >> 5;
  int r0 = blockIdx.x * 16;
  int j0 = ent[2 + 2 * q], j1 = ent[3 + 2 * q];
  Lane L{q, ent[2 + g] >= 0 ? g : -1, j0 >= 0 ? 2 * q : -1, j1 >= 0 ? 2 * q + 1 : -1, w % KS};
  ExpSlot s = tab[layer * E + ent[0]];
  const uint8_t *m[1] = {store + (w < KS ? s.gate : s.up)};
  float part[1][4] = {{0.f, 0.f, 0.f, 0.f}};
  tile_dot<1>(s.gu, m, inter, dim, min(r0 + g, inter - 1), min(r0 + g + 8, inter - 1), XQ{xq, xd, xs}, L, part);
  if (w)
#pragma unroll
    for (int i = 0; i < 4; i++) sh[w - 1][i][lane] = part[0][i];
  __syncthreads();
  if (w) return;
  float acc[2][4];
#pragma unroll
  for (int i = 0; i < 4; i++) {
    acc[0][i] = part[0][i];
    acc[1][i] = sh[KS - 1][i][lane];
#pragma unroll
    for (int v = 1; v < KS; v++) {
      acc[0][i] += sh[v - 1][i][lane];
      acc[1][i] += sh[KS + v - 1][i][lane];
    }
  }
#pragma unroll
  for (int i = 0; i < 4; i++) {
    int r = r0 + g + (i >> 1) * 8, t = 2 * q + (i & 1), jt = (i & 1) ? j1 : j0;
    if (jt >= 0 && r < inter) {
      float gv = fminf(acc[0][i], lim), uv = fminf(fmaxf(acc[1][i], -lim), lim);
      h[((size_t)t * K + jt) * inter + r] = bf16r(gv / (1.f + expf(-gv)) * uv * __int_as_float(ent[10 + t]));
    }
  }
}

// out [T][dim] = sum over each token's resident picks of down . h. hx: quant_act of h [T * K][inter].
// One y-block per plan entry writes its partial sums (part [T * K][8][dim]); the last block of a row tile to finish adds
// them in entry order (deterministic) into out. cnt [ceil(dim / 16)] zeroed once, reset by the last block.
// grid (ceil(dim / 16), T * K), block 32 * KS.
extern "C" __global__ void __launch_bounds__(32 * KS) moe_down_fast(const ExpSlot *tab, int layer, int E, const int *plan,
                                                               int K, const uint8_t *store, const int8_t *hq,
                                                               const float *hd, const short *hs, float *out, int inter,
                                                               int dim, int T, float *part, int *cnt) {
  pdl_entry();
  __shared__ int last;
  int n = plan[0], u = blockIdx.y;
  int lane = threadIdx.x & 31, g = lane >> 2, q = lane & 3;
  int rt = blockIdx.x * 16;
  if (n == 0) {  // nothing resident: zeros
    if (u == 0)
      for (int i = threadIdx.x; i < 16 * T; i += 32 * KS)
        if (rt + (i & 15) < dim) out[(size_t)(i >> 4) * dim + rt + (i & 15)] = 0.f;
    return;
  }
  if (u >= n) return;
  const int *ent = plan + 1 + u * PLAN_W;
  {
    int j0 = ent[2 + 2 * q], j1 = ent[3 + 2 * q], jg = ent[2 + g];
    Lane L{q, jg >= 0 ? g * K + jg : -1, j0 >= 0 ? 2 * q * K + j0 : -1, j1 >= 0 ? (2 * q + 1) * K + j1 : -1, (int)threadIdx.x >> 5};
    ExpSlot s = tab[layer * E + ent[0]];
    const uint8_t *m[1] = {store + s.down};
    float acc[1][4] = {{0.f, 0.f, 0.f, 0.f}};
    tile_dot<1>(s.dn, m, dim, inter, min(rt + g, dim - 1), min(rt + g + 8, dim - 1), XQ{hq, hd, hs}, L, acc);
    if (ks_sum<1>(acc))
#pragma unroll
      for (int i = 0; i < 4; i++) {
        int r = rt + g + (i >> 1) * 8, t = 2 * q + (i & 1);
        if (r < dim) part[((size_t)u * 8 + t) * dim + r] = acc[0][i];  // inactive tokens: 0
      }
  }
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) last = atomicAdd(cnt + blockIdx.x, 1) == n - 1;
  __syncthreads();
  if (!last) return;
  __threadfence();
  for (int i = threadIdx.x; i < 16 * T; i += 32 * KS) {
    int r = rt + (i & 15), t = i >> 4;
    if (r >= dim) continue;
    float v = 0.f;
    for (int e = 0; e < n; e++) v += __ldcg(part + ((size_t)e * 8 + t) * dim + r);
    out[(size_t)t * dim + r] = v;
  }
  if (threadIdx.x == 0) cnt[blockIdx.x] = 0;
}

// ---------------------------------------------------------------- specialized high-occupancy GPU routed expert kernels
// (QW_EXP_FAST, default on; QW_EXP_FAST=0 dispatches the generic moe_gu_fast / moe_down_fast above).
// Bit-exact to moe_gu_fast / moe_down_fast on the existing repacked layouts: specializing per quant format drops
// register pressure from 128/96 (+ spill) to <= 64 regs, L1::no_allocate keeps iq2s_grid / iq3xxs_grid / X hot in L1,
// hf = q & 1 row-splits shared metadata across adjacent lanes, and moe_down_fast_* uses KS = 1 (4 row tiles / block)
// with even/odd accumulators (exact KS = 2 FMA + __fadd_rn tree) and sparse active-token part writes/reads.

__device__ __forceinline__ int4 ef_ldg_na_i4(const void *p) {
  int4 v;
  asm("ld.global.nc.L1::no_allocate.v4.s32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ uint2 ef_ldg_na_u2(const void *p) {
  uint2 v;
  asm("ld.global.nc.L1::no_allocate.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
  return v;
}
__device__ __forceinline__ int2 ef_ldg_na_i2(const void *p) {
  int2 v;
  asm("ld.global.nc.L1::no_allocate.v2.s32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
  return v;
}
__device__ __forceinline__ unsigned ef_ldg_na_u1(const void *p) {
  unsigned v;
  asm("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}
__device__ __forceinline__ unsigned short ef_ldcs_u16(const void *p) {
  return __ldcs((const unsigned short *)p);
}

// Specialized IQ2_S tile (bit-exact to tile_i2xs<1, true>): hf = q & 1 row-splits ra / rb across adjacent lanes
// (halving weight loads, grid lookups, and live weight registers) and streams weights with L1::no_allocate.
__device__ __forceinline__ void tile_i2s_opt(const uint8_t *m, int rows, int k, int ra, int rb, const XQ &x,
                                             const Lane &L, float (&acc)[4]) {
  const int nb = k >> 8, p = L.q >> 1, hf = L.q & 1;
  const size_t ph = (size_t)rows * nb * 64, ps = (size_t)rows * nb * 72, pd = (size_t)rows * nb * 80;
  const size_t r_own = hf ? (size_t)rb : (size_t)ra;
  for (int xb = L.k0; xb < nb; xb += KS) {
    int4 X[4];
    float dx0, dx1;
    load_x(x, k, xb, L, X, dx0, dx1);
    const size_t o_own = r_own * nb + xb;
    const int4 q0 = ef_ldg_na_i4(m + (o_own * 2 + p) * 32);
    const int4 q1 = ef_ldg_na_i4(m + (o_own * 2 + p) * 32 + 16);
    const uint2 s_own = ef_ldg_na_u2(m + ps + o_own * 8);
    const uint2 h_own = ef_ldg_na_u2(m + ph + o_own * 8);
    const unsigned short d_raw = ef_ldcs_u16((const unsigned short *)(m + pd) + o_own);
    int is[4] = {0, 0, 0, 0};
#pragma unroll
    for (int u = 0; u < 8; u++) {
      const unsigned Q = (unsigned)comp4(u < 4 ? q0 : q1, u & 3);
      const int sh = 8 * (u & 3);
      const unsigned H = ((u < 4 ? h_own.x : h_own.y) >> sh) & 255;
      const unsigned S_own = ((u < 4 ? s_own.x : s_own.y) >> sh) & 255;
      const unsigned S_oth = __shfl_xor_sync(0xffffffffu, S_own, 1);
      const unsigned Sa = hf ? S_oth : S_own;
      const unsigned Sb = hf ? S_own : S_oth;
      const unsigned idx0 = (Q & 255) | ((H << (8 - 2 * p)) & 0x300);
      const unsigned idx1 = ((Q >> 8) & 255) | ((H << (4 - 2 * p)) & 0x300);
      const uint2 g0 = __ldg((const uint2 *)(iq2s_grid + idx0));
      const uint2 g1 = __ldg((const uint2 *)(iq2s_grid + idx1));
      const unsigned s8_0 = (Q >> 16) & 255, s8_1 = (Q >> 24) & 255;
#pragma unroll
      for (int jj = 0; jj < 2; jj++) {
        const uint2 gv = jj ? g1 : g0;
        const unsigned s8 = jj ? s8_1 : s8_0;
        const unsigned o0 = iq_ones4(s8), o1 = iq_ones4(s8 >> 4);
        const unsigned w0 = (gv.x ^ (o0 * 0xFFu)) + o0;
        const unsigned w1 = (gv.y ^ (o1 * 0xFFu)) + o1;
        const unsigned recv = __shfl_xor_sync(0xffffffffu, hf ? w0 : w1, 1);
        const unsigned av = hf ? recv : w0;
        const unsigned bv = hf ? w1 : recv;
        int c[4];
        mma16(c, av, bv, jj ? ((u & 1) ? X[u >> 1].w : X[u >> 1].y) : ((u & 1) ? X[u >> 1].z : X[u >> 1].x));
        const int va = 2 * (int)((Sa >> (4 * jj)) & 15) + 1, vb = 2 * (int)((Sb >> (4 * jj)) & 15) + 1;
        is[0] += va * c[0];
        is[1] += va * c[1];
        is[2] += vb * c[2];
        is[3] += vb * c[3];
      }
    }
    const float f_own = 0.125f * __half2float(__ushort_as_half(d_raw));
    const float f_oth = __shfl_xor_sync(0xffffffffu, f_own, 1);
    const float fa = hf ? f_oth : f_own;
    const float fb = hf ? f_own : f_oth;
    acc[0] += fa * dx0 * (float)is[0];
    acc[1] += fa * dx1 * (float)is[1];
    acc[2] += fb * dx0 * (float)is[2];
    acc[3] += fb * dx1 * (float)is[3];
  }
}

// Specialized IQ3_XXS tile (bit-exact to tile_i3xxs<1>): hf = q & 1 row-splits sign/scale words and d across
// adjacent lanes and streams weights with L1::no_allocate so iq3xxs_grid stays hot in L1.
__device__ __forceinline__ void tile_i3xxs_opt(const uint8_t *m, int rows, int k, int ra, int rb, const XQ &x,
                                               const Lane &L, float (&acc)[4]) {
  const int nb = k >> 8, p = L.q >> 1, hf = L.q & 1, sh = 4 * hf;
  const size_t ps = (size_t)rows * nb * 64, pd = (size_t)rows * nb * 96;
  const size_t r_own = hf ? (size_t)rb : (size_t)ra;
  for (int xb = L.k0; xb < nb; xb += KS) {
    int4 X[4];
    float dx0, dx1;
    load_x(x, k, xb, L, X, dx0, dx1);
    const size_t oa = (size_t)ra * nb + xb, ob = (size_t)rb * nb + xb, o_own = r_own * nb + xb;
    const int4 ia = ef_ldg_na_i4(m + (oa * 4 + L.q) * 16);
    const int4 ib = ef_ldg_na_i4(m + (ob * 4 + L.q) * 16);
    const int4 w_own0 = ef_ldg_na_i4(m + ps + o_own * 32);
    const int4 w_own1 = ef_ldg_na_i4(m + ps + o_own * 32 + 16);
    const unsigned short d_raw = ef_ldcs_u16((const unsigned short *)(m + pd) + o_own);
    int is[4] = {0, 0, 0, 0};
#pragma unroll
    for (int u = 0; u < 8; u++) {
      const unsigned Ia = (unsigned)comp4(ia, u >> 1) >> (16 * (u & 1));
      const unsigned Ib = (unsigned)comp4(ib, u >> 1) >> (16 * (u & 1));
      const unsigned W_own = (unsigned)comp4(u < 4 ? w_own0 : w_own1, u & 3);
      const unsigned W_oth = __shfl_xor_sync(0xffffffffu, W_own, 1);
      const unsigned Wa = hf ? W_oth : W_own;
      const unsigned Wb = hf ? W_own : W_oth;
      int c[4] = {0, 0, 0, 0};
      mma32(c, iq3_q4(Ia & 255, iq_signs8(Wa >> (7 * p)) >> sh),
            iq3_q4(Ib & 255, iq_signs8(Wb >> (7 * p)) >> sh),
            iq3_q4((Ia >> 8) & 255, iq_signs8(Wa >> (7 * p + 14)) >> sh),
            iq3_q4((Ib >> 8) & 255, iq_signs8(Wb >> (7 * p + 14)) >> sh),
            (u & 1) ? X[u >> 1].z : X[u >> 1].x, (u & 1) ? X[u >> 1].w : X[u >> 1].y);
      const int va = 2 * (int)(Wa >> 28) + 1, vb = 2 * (int)(Wb >> 28) + 1;
      is[0] += va * c[0];
      is[1] += va * c[1];
      is[2] += vb * c[2];
      is[3] += vb * c[3];
    }
    const float f_own = 0.25f * __half2float(__ushort_as_half(d_raw));
    const float f_oth = __shfl_xor_sync(0xffffffffu, f_own, 1);
    const float fa = hf ? f_oth : f_own;
    const float fb = hf ? f_own : f_oth;
    acc[0] += fa * dx0 * (float)is[0];
    acc[1] += fa * dx1 * (float)is[1];
    acc[2] += fb * dx0 * (float)is[2];
    acc[3] += fb * dx1 * (float)is[3];
  }
}

// Specialized IQ4_XS tile (bit-exact to tile_i4<1, true>, k % 256 == 0): double-buffered pa / pb,
// hf = q & 1 header row-split, and L1::no_allocate streaming weight loads.
__device__ __forceinline__ void tile_i4xs_opt(const uint8_t *m, int rows, int k, int ra, int rb, const XQ &x,
                                              const Lane &L, float (&acc)[4]) {
  const int nu = k >> 6, ng = k >> 8, hf = L.q & 1;
  const size_t pe = (size_t)rows * k / 2;
  const size_t r_own = hf ? (size_t)rb : (size_t)ra;
  for (int xb = L.k0; xb < ng; xb += KS) {
    int4 X[4];
    float dx0, dx1;
    load_x(x, k, xb, L, X, dx0, dx1);
    const uint2 h_own = ef_ldg_na_u2(m + pe + (r_own * ng + xb) * 8);
    const uint2 h_oth = make_uint2(__shfl_xor_sync(0xffffffffu, h_own.x, 1), __shfl_xor_sync(0xffffffffu, h_own.y, 1));
    const uint2 ha = hf ? h_oth : h_own;
    const uint2 hb2 = hf ? h_own : h_oth;
    const size_t ba = ((size_t)ra * nu + 4 * xb) * 4 + L.q;
    const size_t bb = ((size_t)rb * nu + 4 * xb) * 4 + L.q;
    uint2 pa = ef_ldg_na_u2(m + ba * 8);
    uint2 pb = ef_ldg_na_u2(m + bb * 8);
    int is[4] = {0, 0, 0, 0};
#pragma unroll
    for (int h = 0; h < 4; h++) {
      uint2 pa_n, pb_n;
      if (h < 3) {
        pa_n = ef_ldg_na_u2(m + (ba + (size_t)(h + 1) * 4) * 8);
        pb_n = ef_ldg_na_u2(m + (bb + (size_t)(h + 1) * 4) * 8);
      }
#pragma unroll
      for (int hb = 0; hb < 2; hb++) {
        const unsigned wa = hb ? pa.y : pa.x, wb = hb ? pb.y : pb.x;
        int c[4] = {0, 0, 0, 0};
        mma32(c, iq4x4(wa & 0xFFFF), iq4x4(wb & 0xFFFF), iq4x4(wa >> 16), iq4x4(wb >> 16),
              hb ? X[h].z : X[h].x, hb ? X[h].w : X[h].y);
        const int u = 2 * h + hb;
        const int la = (int)(((ha.y >> (4 * u)) & 15) | ((ha.x >> (16 + 2 * u)) & 3) << 4) - 32;
        const int lb = (int)(((hb2.y >> (4 * u)) & 15) | ((hb2.x >> (16 + 2 * u)) & 3) << 4) - 32;
        is[0] += la * c[0];
        is[1] += la * c[1];
        is[2] += lb * c[2];
        is[3] += lb * c[3];
      }
      if (h < 3) {
        pa = pa_n;
        pb = pb_n;
      }
    }
    const float fa = h2f(ha.x, 0), fb = h2f(hb2.x, 0);
    const float p0 = fa * (float)is[0], p1 = fa * (float)is[1], p2 = fb * (float)is[2], p3 = fb * (float)is[3];
    acc[0] += p0 * dx0;
    acc[1] += p1 * dx1;
    acc[2] += p2 * dx0;
    acc[3] += p3 * dx1;
  }
}

template <int TY>
__device__ __forceinline__ void moe_gu_fast_spec(const ExpSlot *tab, int layer, int E, const int *plan, int K,
                                                 const uint8_t *store, const int8_t *xq, const float *xd,
                                                 const short *xs, float *h, int inter, int dim, float lim) {
  pdl_entry();
  __shared__ float sh[2 * KS - 1][4][32];
  if ((int)blockIdx.y >= plan[0]) return;
  const int *ent = plan + 1 + blockIdx.y * PLAN_W;
  const int lane = threadIdx.x & 31, g = lane >> 2, q = lane & 3, w = threadIdx.x >> 5;
  const int r0 = blockIdx.x * 16;
  const int j0 = ent[2 + 2 * q], j1 = ent[3 + 2 * q];
  const Lane L{q, ent[2 + g] >= 0 ? g : -1, j0 >= 0 ? 2 * q : -1, j1 >= 0 ? 2 * q + 1 : -1, w % KS};
  const ExpSlot s = tab[layer * E + ent[0]];
  const uint8_t *m = store + (w < KS ? s.gate : s.up);
  float part[4] = {0.f, 0.f, 0.f, 0.f};
  const int ra = min(r0 + g, inter - 1), rb = min(r0 + g + 8, inter - 1);
  if constexpr (TY == RP_I2S) tile_i2s_opt(m, inter, dim, ra, rb, XQ{xq, xd, xs}, L, part);
  else if constexpr (TY == RP_I3XXS) tile_i3xxs_opt(m, inter, dim, ra, rb, XQ{xq, xd, xs}, L, part);
  else if constexpr (TY == RP_I4XS) tile_i4xs_opt(m, inter, dim, ra, rb, XQ{xq, xd, xs}, L, part);
  if (w)
#pragma unroll
    for (int i = 0; i < 4; i++) sh[w - 1][i][lane] = part[i];
  __syncthreads();
  if (w) return;
  float acc[2][4];
#pragma unroll
  for (int i = 0; i < 4; i++) {
    acc[0][i] = part[i];
    acc[1][i] = sh[KS - 1][i][lane];
#pragma unroll
    for (int v = 1; v < KS; v++) {
      acc[0][i] += sh[v - 1][i][lane];
      acc[1][i] += sh[KS + v - 1][i][lane];
    }
  }
#pragma unroll
  for (int i = 0; i < 4; i++) {
    const int r = r0 + g + (i >> 1) * 8, t = 2 * q + (i & 1), jt = (i & 1) ? j1 : j0;
    if (jt >= 0 && r < inter) {
      const float gv = fminf(acc[0][i], lim), uv = fminf(fmaxf(acc[1][i], -lim), lim);
      h[((size_t)t * K + jt) * inter + r] = bf16r(gv / (1.f + expf(-gv)) * uv * __int_as_float(ent[10 + t]));
    }
  }
}

extern "C" __global__ void __launch_bounds__(64 * KS, 6) moe_gu_fast_i2s(const ExpSlot *tab, int layer, int E,
                                                                          const int *plan, int K, const uint8_t *store,
                                                                          const int8_t *xq, const float *xd,
                                                                          const short *xs, float *h, int inter,
                                                                          int dim, float lim) {
  moe_gu_fast_spec<RP_I2S>(tab, layer, E, plan, K, store, xq, xd, xs, h, inter, dim, lim);
}

extern "C" __global__ void __launch_bounds__(64 * KS, 5) moe_gu_fast_i3xxs(const ExpSlot *tab, int layer, int E,
                                                                            const int *plan, int K,
                                                                            const uint8_t *store, const int8_t *xq,
                                                                            const float *xd, const short *xs, float *h,
                                                                            int inter, int dim, float lim) {
  moe_gu_fast_spec<RP_I3XXS>(tab, layer, E, plan, K, store, xq, xd, xs, h, inter, dim, lim);
}

extern "C" __global__ void __launch_bounds__(64 * KS, 6) moe_gu_fast_i4xs(const ExpSlot *tab, int layer, int E,
                                                                           const int *plan, int K,
                                                                           const uint8_t *store, const int8_t *xq,
                                                                           const float *xd, const short *xs, float *h,
                                                                           int inter, int dim, float lim) {
  moe_gu_fast_spec<RP_I4XS>(tab, layer, E, plan, K, store, xq, xd, xs, h, inter, dim, lim);
}

// Specialized IQ4_NL KS = 1 tile (bit-exact to KS = 2 tile_i4<1, false> + ks_sum): accumulates even xb into acc0 and
// odd xb into acc1 with fmaf, then __fadd_rn(acc0, acc1) so the rounding tree matches KS = 2 bit-for-bit.
__device__ __forceinline__ void tile_i4nl_ks1(const uint8_t *m, int rows, int k, int ra, int rb, const XQ &x,
                                              const Lane &L, float (&acc)[4]) {
  const int nu = k >> 6, ng = (k + 255) >> 8, n32 = k >> 5, hf = L.q & 1;
  const size_t pe = (size_t)rows * k / 2;
  const size_t ro = hf ? (size_t)rb : (size_t)ra;
  float acc0[4] = {0.f, 0.f, 0.f, 0.f}, acc1[4] = {0.f, 0.f, 0.f, 0.f};
  for (int xb = 0; xb < ng; xb++) {
    int4 X[4];
    float dx0, dx1;
    load_x(x, k, xb, L, X, dx0, dx1);
    const int hn = min(4, nu - 4 * xb);
    uint2 d0 = make_uint2(0, 0), d1 = make_uint2(0, 0);
    const uint8_t *dp = m + pe + (ro * n32 + 8 * xb) * 2;
    if ((nu & 1) == 0) {
      d0 = ef_ldg_na_u2(dp);
      if (hn > 2) d1 = ef_ldg_na_u2(dp + 8);
    } else {
      d0.x = ef_ldg_na_u1(dp);
      if (hn > 1) d0.y = ef_ldg_na_u1(dp + 4);
      if (hn > 2) d1.x = ef_ldg_na_u1(dp + 8);
      if (hn > 3) d1.y = ef_ldg_na_u1(dp + 12);
    }
    const size_t ba = ((size_t)ra * nu + 4 * xb) * 4 + L.q;
    const size_t bb = ((size_t)rb * nu + 4 * xb) * 4 + L.q;
    uint2 pa = ef_ldg_na_u2(m + ba * 8);
    uint2 pb = ef_ldg_na_u2(m + bb * 8);
    float p[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int h = 0; h < 4; h++) {
      if (h >= hn) break;
      uint2 pa_n, pb_n;
      if (h + 1 < hn) {
        pa_n = ef_ldg_na_u2(m + (ba + (size_t)(h + 1) * 4) * 8);
        pb_n = ef_ldg_na_u2(m + (bb + (size_t)(h + 1) * 4) * 8);
      }
      const unsigned d_own = h < 2 ? (h == 0 ? d0.x : d0.y) : (h == 2 ? d1.x : d1.y);
      const unsigned d_oth = __shfl_xor_sync(0xffffffffu, d_own, 1);
      const unsigned da = hf ? d_oth : d_own;
      const unsigned db = hf ? d_own : d_oth;
#pragma unroll
      for (int hb = 0; hb < 2; hb++) {
        const unsigned wa = hb ? pa.y : pa.x, wb = hb ? pb.y : pb.x;
        int c[4] = {0, 0, 0, 0};
        mma32(c, iq4x4(wa & 0xFFFF), iq4x4(wb & 0xFFFF), iq4x4(wa >> 16), iq4x4(wb >> 16),
              hb ? X[h].z : X[h].x, hb ? X[h].w : X[h].y);
        const float fa = h2f(da, hb), fb = h2f(db, hb);
        p[0] += fa * (float)c[0];
        p[1] += fa * (float)c[1];
        p[2] += fb * (float)c[2];
        p[3] += fb * (float)c[3];
      }
      if (h + 1 < hn) {
        pa = pa_n;
        pb = pb_n;
      }
    }
    if (xb & 1) {
      acc1[0] = fmaf(p[0], dx0, acc1[0]);
      acc1[1] = fmaf(p[1], dx1, acc1[1]);
      acc1[2] = fmaf(p[2], dx0, acc1[2]);
      acc1[3] = fmaf(p[3], dx1, acc1[3]);
    } else {
      acc0[0] = fmaf(p[0], dx0, acc0[0]);
      acc0[1] = fmaf(p[1], dx1, acc0[1]);
      acc0[2] = fmaf(p[2], dx0, acc0[2]);
      acc0[3] = fmaf(p[3], dx1, acc0[3]);
    }
  }
#pragma unroll
  for (int i = 0; i < 4; i++) acc[i] = __fadd_rn(acc0[i], acc1[i]);
}

// Specialized Q2_0 KS = 1 tile (bit-exact to KS = 2 tile_q2<1> + ks_sum).
__device__ __forceinline__ void tile_q2_ks1(const uint8_t *m, int rows, int k, int ra, int rb, const XQ &x,
                                            const Lane &L, float (&acc)[4]) {
  const int nb = k >> 6, ng = (k + 255) >> 8, hf = L.q & 1;
  const size_t pd = (size_t)rows * nb * 16;
  const size_t ro = hf ? (size_t)rb : (size_t)ra;
  float acc0[4] = {0.f, 0.f, 0.f, 0.f}, acc1[4] = {0.f, 0.f, 0.f, 0.f};
  for (int xb = 0; xb < ng; xb++) {
    int4 X[4], wa, wb;
    const int nt = min(4, nb - 4 * xb);
    if ((nb & 3) == 0 || nt == 4) {
      wa = ef_ldg_na_i4(m + (size_t)ra * nb * 16 + xb * 64 + L.q * 16);
      wb = ef_ldg_na_i4(m + (size_t)rb * nb * 16 + xb * 64 + L.q * 16);
    } else if (nt == 2) {
      const int2 a2 = ef_ldg_na_i2(m + (size_t)ra * nb * 16 + xb * 64 + L.q * 8);
      const int2 b2 = ef_ldg_na_i2(m + (size_t)rb * nb * 16 + xb * 64 + L.q * 8);
      wa = make_int4(a2.x, a2.y, 0, 0);
      wb = make_int4(b2.x, b2.y, 0, 0);
    } else {
      unsigned c[2][4];
#pragma unroll
      for (int s = 0; s < 2; s++) {
        const size_t rr = s ? (size_t)rb : (size_t)ra;
        const uint8_t *cw = m + rr * nb * 16 + xb * 64 + L.q * 4 * nt;
#pragma unroll
        for (int b = 0; b < 4; b++) c[s][b] = b < nt ? ef_ldg_na_u1(cw + b * 4) : 0u;
      }
      wa = make_int4((int)c[0][0], (int)c[0][1], (int)c[0][2], (int)c[0][3]);
      wb = make_int4((int)c[1][0], (int)c[1][1], (int)c[1][2], (int)c[1][3]);
    }
    int2 d_own;
    const uint8_t *dp = m + pd + (ro * nb + 4 * xb) * 2;
    if ((nb & 3) == 0) {
      d_own = ef_ldg_na_i2(dp);
    } else if ((nb & 1) == 0) {
      const unsigned h01 = ef_ldg_na_u1(dp);
      const unsigned h23 = nt > 2 ? ef_ldg_na_u1(dp + 4) : 0u;
      d_own = make_int2((int)h01, (int)h23);
    } else {
      unsigned hh[4];
#pragma unroll
      for (int b = 0; b < 4; b++) hh[b] = b < nt ? (unsigned)ef_ldcs_u16((const unsigned short *)dp + b) : 0u;
      d_own = make_int2((int)(hh[0] | (hh[1] << 16)), (int)(hh[2] | (hh[3] << 16)));
    }
    float dx0, dx1;
    load_x(x, k, xb, L, X, dx0, dx1);
    const int2 s0 = load_s(x, k, xb, L.c0), s1 = load_s(x, k, xb, L.c1);
    const int2 d_oth = make_int2(__shfl_xor_sync(0xffffffffu, d_own.x, 1), __shfl_xor_sync(0xffffffffu, d_own.y, 1));
    const int2 da = hf ? d_oth : d_own;
    const int2 db = hf ? d_own : d_oth;
    float p[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int b = 0; b < 4; b++) {
      const unsigned A = (unsigned)comp4(wa, b), B = (unsigned)comp4(wb, b);
      int c[4] = {0, 0, 0, 0};
      mma32(c, A & 0x03030303u, B & 0x03030303u, (A >> 2) & 0x03030303u, (B >> 2) & 0x03030303u, X[b].x, X[b].y);
      mma32(c, (A >> 4) & 0x03030303u, (B >> 4) & 0x03030303u, (A >> 6) & 0x03030303u, (B >> 6) & 0x03030303u, X[b].z, X[b].w);
      const float fa = h2f(b < 2 ? da.x : da.y, b & 1), fb = h2f(b < 2 ? db.x : db.y, b & 1);
      const int t0 = s64(s0, b), t1 = s64(s1, b);
      p[0] += fa * (float)(c[0] - t0);
      p[1] += fa * (float)(c[1] - t1);
      p[2] += fb * (float)(c[2] - t0);
      p[3] += fb * (float)(c[3] - t1);
    }
    if (xb & 1) {
      acc1[0] = fmaf(p[0], dx0, acc1[0]);
      acc1[1] = fmaf(p[1], dx1, acc1[1]);
      acc1[2] = fmaf(p[2], dx0, acc1[2]);
      acc1[3] = fmaf(p[3], dx1, acc1[3]);
    } else {
      acc0[0] = fmaf(p[0], dx0, acc0[0]);
      acc0[1] = fmaf(p[1], dx1, acc0[1]);
      acc0[2] = fmaf(p[2], dx0, acc0[2]);
      acc0[3] = fmaf(p[3], dx1, acc0[3]);
    }
  }
#pragma unroll
  for (int i = 0; i < 4; i++) acc[i] = __fadd_rn(acc0[i], acc1[i]);
}

// 4 warps = 64 rows per block, KS = 1 per warp (grid ceil(dim / 64), T * K; block 128).
// Only active (u, t) entries write/read part; the last block per 64-row tile builds a per-token active expert mask
// and reduces in strictly ascending expert order.
#define DN_NW 4
template <int TY>
__device__ __forceinline__ void moe_down_fast_spec(const ExpSlot *tab, int layer, int E, const int *plan, int K,
                                                   const uint8_t *store, const int8_t *hq, const float *hd,
                                                   const short *hs, float *out, int inter, int dim, int T,
                                                   float *part, int *cnt) {
  pdl_entry();
  __shared__ int last;
  __shared__ unsigned act_mask[8][4];
  const int n = plan[0], u = blockIdx.y;
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, g = lane >> 2, q = lane & 3;
  const int rt_b = blockIdx.x * (16 * DN_NW);
  if (n == 0) {
    if (u == 0)
      for (int i = threadIdx.x; i < 16 * DN_NW * T; i += 32 * DN_NW) {
        const int r = rt_b + (i & (16 * DN_NW - 1));
        if (r < dim) out[(size_t)(i >> 6) * dim + r] = 0.f;
      }
    return;
  }
  if (u >= n) return;
  const int *ent = plan + 1 + u * PLAN_W;
  const int rt_w = rt_b + w * 16;
  if (rt_w < dim) {
    const int j0 = ent[2 + 2 * q], j1 = ent[3 + 2 * q], jg = ent[2 + g];
    const Lane L{q, jg >= 0 ? g * K + jg : -1, j0 >= 0 ? 2 * q * K + j0 : -1, j1 >= 0 ? (2 * q + 1) * K + j1 : -1, 0};
    const ExpSlot s = tab[layer * E + ent[0]];
    const uint8_t *m = store + s.down;
    float acc[4];
    const int ra = min(rt_w + g, dim - 1), rb = min(rt_w + g + 8, dim - 1);
    if constexpr (TY == RP_I4NL) tile_i4nl_ks1(m, dim, inter, ra, rb, XQ{hq, hd, hs}, L, acc);
    else if constexpr (TY == RP_Q2) tile_q2_ks1(m, dim, inter, ra, rb, XQ{hq, hd, hs}, L, acc);
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const int r = rt_w + g + (i >> 1) * 8, t = 2 * q + (i & 1), jt = (i & 1) ? j1 : j0;
      if (jt >= 0 && r < dim) part[((size_t)u * 8 + t) * dim + r] = acc[i];
    }
  }
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) last = atomicAdd(cnt + blockIdx.x, 1) == n - 1;
  __syncthreads();
  if (!last) return;
  __threadfence();
  for (int t = 0; t < T; t++) {
    const int ok = ((int)threadIdx.x < n) && (__ldg(plan + 1 + (int)threadIdx.x * PLAN_W + 2 + t) >= 0);
    const unsigned mask = __ballot_sync(0xffffffffu, ok);
    if (lane == 0) act_mask[t][w] = mask;
  }
  __syncthreads();
  for (int i = threadIdx.x; i < 16 * DN_NW * T; i += 32 * DN_NW) {
    const int r = rt_b + (i & (16 * DN_NW - 1)), t = i >> 6;
    if (r >= dim) continue;
    float v = 0.f;
#pragma unroll
    for (int ww = 0; ww < 4; ww++) {
      unsigned mm = act_mask[t][ww];
      while (mm) {
        const int b = __ffs((int)mm) - 1;
        mm &= mm - 1;
        const int e = (ww << 5) + b;
        v += __ldcg(part + ((size_t)e * 8 + t) * dim + r);
      }
    }
    out[(size_t)t * dim + r] = v;
  }
  if (threadIdx.x == 0) cnt[blockIdx.x] = 0;
}

extern "C" __global__ void __launch_bounds__(32 * DN_NW, 6) moe_down_fast_i4nl(const ExpSlot *tab, int layer, int E,
                                                                                const int *plan, int K,
                                                                                const uint8_t *store, const int8_t *hq,
                                                                                const float *hd, const short *hs,
                                                                                float *out, int inter, int dim, int T,
                                                                                float *part, int *cnt) {
  moe_down_fast_spec<RP_I4NL>(tab, layer, E, plan, K, store, hq, hd, hs, out, inter, dim, T, part, cnt);
}

extern "C" __global__ void __launch_bounds__(32 * DN_NW, 6) moe_down_fast_q2(const ExpSlot *tab, int layer, int E,
                                                                              const int *plan, int K,
                                                                              const uint8_t *store, const int8_t *hq,
                                                                              const float *hd, const short *hs,
                                                                              float *out, int inter, int dim, int T,
                                                                              float *part, int *cnt) {
  moe_down_fast_spec<RP_Q2>(tab, layer, E, plan, K, store, hq, hd, hs, out, inter, dim, T, part, cnt);
}

// [qwen4exp-spec4] the adaptive tier's changed residency entries (experts.rs upload_dirty): rec [n][11] u32 in mapped host
// memory = the entry's index, its ExpSlot (8 words), its row range from / to; rows null: no per-row table
extern "C" __global__ void tab_patch(int n, const unsigned *rec, unsigned *tab, int *rows) {
  pdl_entry();
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const unsigned *r = rec + (size_t)i * 11;
  const unsigned idx = __ldcv(r);
#pragma unroll
  for (int j = 0; j < 8; j++) tab[(size_t)idx * 8 + j] = __ldcv(r + 1 + j);
  if (rows != nullptr) {
    rows[2 * (size_t)idx] = (int)__ldcv(r + 9);
    rows[2 * (size_t)idx + 1] = (int)__ldcv(r + 10);
  }
}

// ---------------------------------------------------------------- upload-time repacking
__device__ __forceinline__ int q3_code(const uint8_t *b, int e) {  // signed value of weight e of a GGUF Q3_K block
  int h = e >> 7, j = (e >> 5) & 3, l = e & 31;
  return ((b[32 + 32 * h + l] >> (2 * j)) & 3) - (((b[l] >> (4 * h + j)) & 1) ? 0 : 4);
}
__device__ __forceinline__ uint8_t b3(const int *d, int n) {  // GGUF base-3 byte of n (4 or 5) trits 0..2
  unsigned v = 0;
  for (int i = 0; i < n; i++) v = v * 3 + d[i];
  if (n == 4) v *= 3;
  return (uint8_t)((v * 256 + 242) / 243);
}

// Q2_K's unsigned 2-bit code of weight e (scales are in consecutive 16-weight order).
__device__ __forceinline__ int q2k_code(const uint8_t *b, int e) {
  return (b[16 + 32 * (e >> 7) + (e & 31)] >> (2 * ((e >> 5) & 3))) & 3;
}

// raw GGUF matrix (ty = ggml id) -> repacked layout; one thread per source block. grid ceil(blocks / 256), block 256
extern "C" __global__ void repack_expert(int ty, const uint8_t *src, uint8_t *dst, int rows, int k) {
  pdl_entry();
  size_t bid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (ty == 42) {  // Q2_0 ([qwen4exp] a partial last x-block: [q][nt] u32, nt = its 64-blocks)
    size_t nb = k / 64, nt = nb - (bid % nb) / 4 * 4 < 4 ? nb - (bid % nb) / 4 * 4 : 4;
    if (bid >= rows * nb) return;
    size_t r = bid / nb, b = bid % nb;
    const uint8_t *s = src + bid * 18;
    for (int q = 0; q < 4; q++) {
      unsigned v = 0;
      for (int g = 0; g < 4; g++)
        for (int i = 0; i < 4; i++) {
          int o = 16 * g + 4 * q + i;
          v |= (unsigned)((s[2 + o / 4] >> (2 * (o % 4))) & 3) << (8 * i + 2 * g);
        }
      *(unsigned *)(dst + r * nb * 16 + (b / 4) * 64 + q * 4 * nt + (b % 4) * 4) = v;
    }
    dst[rows * nb * 16 + bid * 2] = s[0];
    dst[rows * nb * 16 + bid * 2 + 1] = s[1];
  } else if (ty == 20 || ty == 23) {  // [qwen4exp] IQ4_NL / IQ4_XS: thread per 32 weights, MXFP4's code bytes
    size_t nb = k / 32;
    if (bid >= rows * nb) return;
    size_t r = bid / nb, b = bid % nb, u = b / 2;
    const uint8_t *s = ty == 20 ? src + bid * 18 + 2 : src + (r * (k / 256) + b / 8) * 136 + 8 + 16 * (b % 8);
    auto code = [&](int wb) { return wb < 16 ? s[wb] & 15 : s[wb - 16] >> 4; };
    for (int q = 0; q < 4; q++)
      for (int gl = 0; gl < 2; gl++)
        for (int p = 0; p < 2; p++) {
          int g = 2 * (b % 2) + gl, wb = 16 * gl + 4 * q + 2 * p;
          dst[((r * (k / 64) + u) * 4 + q) * 8 + 2 * g + p] = (uint8_t)(code(wb) | code(wb + 1) << 4);
        }
    if (ty == 20) {
      dst[(size_t)rows * k / 2 + bid * 2] = src[bid * 18];
      dst[(size_t)rows * k / 2 + bid * 2 + 1] = src[bid * 18 + 1];
    } else if (b % 8 == 0) {
      for (int h = 0; h < 8; h++) dst[(size_t)rows * k / 2 + (r * (k / 256) + b / 8) * 8 + h] = src[(r * (k / 256) + b / 8) * 136 + h];
    }
  } else if (ty == 143) {  // PTQ1_0
    size_t nb = k / 128, ng = k / 256;
    if (bid >= rows * nb) return;
    size_t r = bid / nb, b = bid % nb;
    const uint8_t *s = src + bid * 28;
    const uint32_t p3[5] = {1, 3, 9, 27, 81};
    int t[128];  // trits 0..2 in weight order
    for (int m = 0; m < 16; m++)
      for (int n = 0; n < 5; n++) t[m + 16 * n] = (((s[m] * p3[n]) & 0xFF) * 3) >> 8;
    for (int m = 0; m < 8; m++)
      for (int n = 0; n < 5; n++) t[80 + m + 8 * n] = (((s[16 + m] * p3[n]) & 0xFF) * 3) >> 8;
    for (int h = 0; h < 2; h++)
      for (int n = 0; n < 4; n++) t[120 + h + 2 * n] = (((s[24 + h] * p3[n]) & 0xFF) * 3) >> 8;
    uint8_t tail[2];
    for (int q = 0; q < 4; q++) {
      // group m = 4h + s: weights 64h + 16s + 4q + i
      auto G = [&](int m, int i) { return t[64 * (m >> 2) + 16 * (m & 3) + 4 * q + i]; };
      unsigned w = 0;
      for (int i = 0; i < 4; i++) {
        int d[5] = {G(0, i), G(1, i), G(2, i), G(3, i), G(4, i)};
        w |= (unsigned)b3(d, 5) << (8 * i);
      }
      unsigned short hw = 0;
      for (int j = 0; j < 2; j++) {
        int d[5] = {G(5, j), G(5, 2 + j), G(6, j), G(6, 2 + j), G(7, j)};
        hw |= (unsigned short)(b3(d, 5) << (8 * j));
      }
      size_t o = (r * ng + b / 2) * 4 + q;
      *(unsigned *)(dst + o * 8 + (b % 2) * 4) = w;
      *(unsigned short *)(dst + rows * nb * 16 + o * 4 + (b % 2) * 2) = hw;
      if (q & 1) {  // tail byte of the pair: trits 0, 1 = group 7 weights 2, 3 of q - 1; trits 2, 3 = those of q
        int d[4] = {t[112 + 4 * (q - 1) + 2], t[112 + 4 * (q - 1) + 3], G(7, 2), G(7, 3)};
        tail[q >> 1] = b3(d, 4);
      }
    }
    uint8_t *c = dst + rows * nb * 24 + bid * 4;
    c[0] = tail[0];
    c[1] = tail[1];
    c[2] = s[26];
    c[3] = s[27];
  } else if (ty == 10) {  // Q2_K: 64 code bytes, 16 scale/min bytes, d/dmin f16
    const size_t nb = k / 256, R = (size_t)rows * nb;
    if (bid >= R) return;
    const uint8_t *s = src + bid * 84;
    for (int q = 0; q < 4; q++)
      for (int h = 0; h < 4; h++) {
        unsigned lo = 0;
        for (int g = 0; g < 4; g++)
          for (int i = 0; i < 4; i++)
            lo |= (unsigned)q2k_code(s, 64 * h + 16 * g + 4 * q + i) << (8 * i + 2 * g);
        *(unsigned *)(dst + (bid * 4 + q) * 16 + 4 * h) = lo;
      }
    for (int j = 0; j < 16; j++) dst[R * 64 + bid * 16 + j] = s[j];
    for (int j = 0; j < 4; j++) dst[R * 80 + bid * 4 + j] = s[80 + j];
  } else if (ty == 11) {  // Q3_K
    size_t nb = k / 256;
    if (bid >= rows * nb) return;
    const uint8_t *s = src + bid * 110;
    for (int q = 0; q < 4; q++) {
      unsigned lo[4] = {0, 0, 0, 0}, nh[2] = {0, 0};
      for (int h = 0; h < 4; h++)
        for (int g = 0; g < 4; g++)
          for (int i = 0; i < 4; i++) {
            int v = q3_code(s, 64 * h + 16 * g + 4 * q + i);  // -4..3
            lo[h] |= (unsigned)(v & 3) << (8 * i + 2 * g);
            nh[h >> 1] |= (unsigned)(v < 0) << (8 * i + 4 * (h & 1) + g);
          }
      for (int h = 0; h < 4; h++) *(unsigned *)(dst + (bid * 4 + q) * 16 + 4 * h) = lo[h];
      for (int h = 0; h < 2; h++) *(unsigned *)(dst + rows * nb * 64 + (bid * 4 + q) * 8 + 4 * h) = nh[h];
    }
    for (int j = 0; j < 12; j++) dst[rows * nb * 96 + bid * 12 + j] = s[96 + j];
    dst[rows * nb * 108 + bid * 2] = s[108];
    dst[rows * nb * 108 + bid * 2 + 1] = s[109];
  } else if (ty == 12 || ty == 13) {  // Q4_K (144 B) / Q5_K (176 B): thread per 256-block
    const size_t nb = k / 256, nu = k / 64, R = (size_t)rows * nb;
    if (bid >= R) return;
    const size_t r = bid / nb, xb = bid % nb;
    const uint8_t *s = src + bid * (ty == 12 ? 144 : 176);
    const uint8_t *qs = s + (ty == 12 ? 16 : 48);
    auto lo = [&](int e) -> int {
      const int sb = e >> 5, l = e & 31;
      return (qs[32 * (sb >> 1) + l] >> (4 * (sb & 1))) & 15;
    };
    for (int h = 0; h < 4; h++) {
      for (int q = 0; q < 4; q++) {
        uint8_t *o = dst + (((r * nu + 4 * xb + h) * 4 + q) * 8);
        for (int g = 0; g < 4; g++)
          for (int p = 0; p < 2; p++) {
            const int w0 = 64 * h + 16 * g + 4 * q + 2 * p;
            o[2 * g + p] = (uint8_t)(lo(w0) | (lo(w0 + 1) << 4));
          }
      }
    }
    if (ty == 13) {
      const uint8_t *qh = s + 16;
      for (int q = 0; q < 4; q++) {
        unsigned qhw[2] = {0u, 0u};
        for (int h = 0; h < 4; h++)
          for (int g = 0; g < 4; g++)
            for (int i = 0; i < 4; i++) {
              const int e = 64 * h + 16 * g + 4 * q + i;
              const unsigned bit = (qh[e & 31] >> (e >> 5)) & 1u;
              qhw[h >> 1] |= bit << (8 * i + 4 * (h & 1) + g);
            }
        *(unsigned *)(dst + R * 128 + (bid * 4 + q) * 8) = qhw[0];
        *(unsigned *)(dst + R * 128 + (bid * 4 + q) * 8 + 4) = qhw[1];
      }
    }
    const size_t ps = ty == 13 ? R * 160 : R * 128;
    const size_t pd = ty == 13 ? R * 172 : R * 140;
    for (int j = 0; j < 12; j++) dst[ps + bid * 12 + j] = s[4 + j];
    for (int j = 0; j < 4; j++) dst[pd + bid * 4 + j] = s[j];
  } else if (ty == 14) {  // Q6_K (210 B): thread per 256-block
    const size_t nb = k / 256, nu = k / 64, R = (size_t)rows * nb;
    if (bid >= R) return;
    const size_t r = bid / nb, xb = bid % nb;
    const uint8_t *s = src + bid * 210;
    auto lo = [&](int e) -> int {
      const int n = e >> 7, rr = e & 127, qg = rr >> 5, l = rr & 31;
      return (s[64 * n + 32 * (qg & 1) + l] >> (4 * (qg >> 1))) & 15;
    };
    auto hi = [&](int e) -> unsigned {
      const int n = e >> 7, rr = e & 127, qg = rr >> 5, l = rr & 31;
      return (unsigned)((s[128 + 32 * n + l] >> (2 * qg)) & 3);
    };
    for (int q = 0; q < 4; q++) {
      for (int h = 0; h < 4; h++) {
        uint8_t *o = dst + (((r * nu + 4 * xb + h) * 4 + q) * 8);
        unsigned qhw = 0u;
        for (int g = 0; g < 4; g++) {
          for (int p = 0; p < 2; p++) {
            const int w0 = 64 * h + 16 * g + 4 * q + 2 * p;
            o[2 * g + p] = (uint8_t)(lo(w0) | (lo(w0 + 1) << 4));
          }
          for (int i = 0; i < 4; i++) {
            const int e = 64 * h + 16 * g + 4 * q + i;
            qhw |= hi(e) << (8 * i + 2 * g);
          }
        }
        *(unsigned *)(dst + R * 128 + (bid * 4 + q) * 16 + 4 * h) = qhw;
      }
    }
    for (int j = 0; j < 16; j++) dst[R * 192 + bid * 16 + j] = s[192 + j];
    dst[R * 208 + bid * 2] = s[208];
    dst[R * 208 + bid * 2 + 1] = s[209];
  } else if (ty == 8) {  // Q8_0: thread per 32-block
    size_t nb = k / 32;
    if (bid >= rows * nb) return;
    size_t r = bid / nb, b = bid % nb, u = b / 2;
    const uint8_t *s = src + bid * 34;
    for (int o = 0; o < 32; o++) {
      int w = 32 * (b % 2) + o, g = w / 16, q = (w % 16) / 4, i = w % 4;
      dst[((r * (k / 64) + u) * 4 + q) * 16 + 4 * g + i] = s[2 + o];
    }
    dst[(size_t)rows * k + bid * 2] = s[0];
    dst[(size_t)rows * k + bid * 2 + 1] = s[1];
  } else if (ty == 39) {  // MXFP4: thread per 32-block, whole output bytes (a byte pairs weights i, i + 1)
    size_t nb = k / 32;
    if (bid >= rows * nb) return;
    size_t r = bid / nb, b = bid % nb, u = b / 2;
    const uint8_t *s = src + bid * 17;
    auto code = [&](int wb) { return wb < 16 ? s[1 + wb] & 15 : s[1 + wb - 16] >> 4; };
    for (int q = 0; q < 4; q++)
      for (int gl = 0; gl < 2; gl++)
        for (int p = 0; p < 2; p++) {
          int g = 2 * (b % 2) + gl, wb = 16 * gl + 4 * q + 2 * p;  // weight 16g + 4q + 2p of the chunk
          dst[((r * (k / 64) + u) * 4 + q) * 8 + 2 * g + p] = (uint8_t)(code(wb) | code(wb + 1) << 4);
        }
    dst[(size_t)rows * k / 2 + bid] = s[0];
  } else if (ty == 18) {  // IQ3_XXS: 64 grid indices, 32 sign/scale bytes, d f16
    const size_t nb = k / 256, R = (size_t)rows * nb;
    if (bid >= R) return;
    const uint8_t *s = src + bid * 98;
    for (int q = 0; q < 4; q++)
      for (int u = 0; u < 8; u++)
        for (int j = 0; j < 2; j++) dst[(bid * 4 + q) * 16 + 2 * u + j] = s[2 + 8 * u + q + 4 * j];
    for (int b = 0; b < 32; b++) dst[R * 64 + bid * 32 + b] = s[66 + b];
    dst[R * 96 + bid * 2] = s[0];
    dst[R * 96 + bid * 2 + 1] = s[1];
  } else if (ty == 29) {  // IQ1_M: qs [0, 32), qh [32, 48), scales [48, 56)
    const size_t nb = k / 256, R = (size_t)rows * nb;
    if (bid >= R) return;
    const uint8_t *s = src + bid * 56;
    for (int p = 0; p < 2; p++)
      for (int u = 0; u < 8; u++)
        for (int j = 0; j < 2; j++) dst[(bid * 2 + p) * 16 + 2 * u + j] = s[4 * u + p + 2 * j];
    for (int b = 0; b < 16; b++) dst[R * 32 + bid * 16 + b] = s[32 + b];
    for (int b = 0; b < 8; b++) dst[R * 48 + bid * 8 + b] = s[48 + b];
  } else if (ty == 16 || ty == 17 || ty == 19 || ty == 22) {  // IQ types: thread per 256-block
    const size_t nb = k / 256, R = (size_t)rows * nb;
    if (bid >= R) return;  // the regions are [rows][k/256] like the source blocks: slot = bid
    if (ty == 16) {
      const uint8_t *s = src + bid * 66;
      for (int p = 0; p < 2; p++)
        for (int u = 0; u < 8; u++)
          for (int j = 0; j < 2; j++) dst[(bid * 2 + p) * 16 + 2 * u + j] = s[2 + 8 * u + p + 2 * j];
      for (int u = 0; u < 8; u++)
        for (int b = 0; b < 4; b++) dst[R * 32 + bid * 32 + 4 * u + b] = s[2 + 8 * u + 4 + b];
      dst[R * 64 + bid * 2] = s[0];
      dst[R * 64 + bid * 2 + 1] = s[1];
    } else if (ty == 17) {
      const uint8_t *s = src + bid * 74;
      for (int p = 0; p < 2; p++)
        for (int u = 0; u < 8; u++)
          for (int j = 0; j < 2; j++)
            for (int b = 0; b < 2; b++) dst[(bid * 2 + p) * 32 + 2 * (2 * u + j) + b] = s[2 + 2 * (4 * u + p + 2 * j) + b];
      for (int u = 0; u < 8; u++) dst[R * 64 + bid * 8 + u] = s[66 + u];
      dst[R * 72 + bid * 2] = s[0];
      dst[R * 72 + bid * 2 + 1] = s[1];
    } else if (ty == 22) {
      const uint8_t *s = src + bid * 82;  // qs [2, 34), signs [34, 66), qh [66, 74), scales [74, 82)
      for (int p = 0; p < 2; p++)
        for (int u = 0; u < 8; u++)
          for (int j = 0; j < 2; j++) {
            dst[(bid * 2 + p) * 32 + 4 * u + j] = s[2 + 4 * u + p + 2 * j];
            dst[(bid * 2 + p) * 32 + 4 * u + 2 + j] = s[34 + 4 * u + p + 2 * j];
          }
      for (int u = 0; u < 8; u++) {
        dst[R * 64 + bid * 8 + u] = s[66 + u];
        dst[R * 72 + bid * 8 + u] = s[74 + u];
      }
      dst[R * 80 + bid * 2] = s[0];
      dst[R * 80 + bid * 2 + 1] = s[1];
    } else {  // 19 IQ1_S: qs [2, 34), qh [34, 50)
      const uint8_t *s = src + bid * 50;
      for (int p = 0; p < 2; p++)
        for (int u = 0; u < 8; u++)
          for (int j = 0; j < 2; j++) dst[(bid * 2 + p) * 16 + 2 * u + j] = s[2 + 4 * u + p + 2 * j];
      for (int b = 0; b < 16; b++) dst[R * 32 + bid * 16 + b] = s[34 + b];
      dst[R * 48 + bid * 2] = s[0];
      dst[R * 48 + bid * 2 + 1] = s[1];
    }
  }
}

// [qwen4exp-spec3] repack_expert's layouts for IQ3_XXS (18), IQ4_NL (20) and IQ2_S (22), one thread per output byte
// (repack_expert: one thread per source block, a few thousand threads doing ~100 dependent byte moves each). The
// adaptive tier repacks every expert it swaps in beside the decode; this finishes in a fraction of the time.
// grid ceil(source bytes / 256), block 256
extern "C" __global__ void repack_bytes(int ty, const uint8_t *src, uint8_t *dst, int rows, int k) {
  pdl_entry();
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (ty == 18) {  // 98-byte blocks: d f16, 64 grid indices, 32 sign/scale bytes
    const size_t R = (size_t)rows * (k / 256);
    if (t >= R * 98) return;
    const size_t bid = t / 98;
    const int o = (int)(t % 98);
    const uint8_t *s = src + bid * 98;
    if (o < 64) {
      const int q = o >> 4, w = o & 15;
      dst[bid * 64 + o] = s[2 + 8 * (w >> 1) + q + 4 * (w & 1)];
    } else if (o < 96) {
      dst[R * 64 + bid * 32 + (o - 64)] = s[o + 2];
    } else {
      dst[R * 96 + bid * 2 + (o - 96)] = s[o - 96];
    }
  } else if (ty == 22) {  // 82-byte blocks: d f16, qs [2, 34), signs [34, 66), qh [66, 74), scales [74, 82)
    const size_t R = (size_t)rows * (k / 256);
    if (t >= R * 82) return;
    const size_t bid = t / 82;
    const int o = (int)(t % 82);
    const uint8_t *s = src + bid * 82;
    if (o < 64) {
      const int p = o >> 5, u = (o & 31) >> 2, r = o & 3;
      dst[bid * 64 + o] = r < 2 ? s[2 + 4 * u + p + 2 * r] : s[34 + 4 * u + p + 2 * (r - 2)];
    } else if (o < 72) {
      dst[R * 64 + bid * 8 + (o - 64)] = s[o + 2];
    } else if (o < 80) {
      dst[R * 72 + bid * 8 + (o - 72)] = s[o + 2];
    } else {
      dst[R * 80 + bid * 2 + (o - 80)] = s[o - 80];
    }
  } else if (ty == 20) {  // 18-byte blocks of 32 weights: d f16, 16 code bytes (low nibbles 0..15, high 16..31)
    const size_t nb = k / 32;
    if (t >= (size_t)rows * nb * 18) return;
    const size_t bid = t / 18;
    const int o = (int)(t % 18);
    if (o < 16) {
      const size_t r = bid / nb, b = bid % nb, u = b / 2;
      const uint8_t *s = src + bid * 18 + 2;
      const int q = o >> 2, gl = (o >> 1) & 1, p = o & 1, g = 2 * (int)(b % 2) + gl, wb = 16 * gl + 4 * q + 2 * p;
      auto code = [&](int x) { return x < 16 ? s[x] & 15 : s[x - 16] >> 4; };
      dst[((r * (k / 64) + u) * 4 + q) * 8 + 2 * g + p] = (uint8_t)(code(wb) | code(wb + 1) << 4);
    } else {
      dst[(size_t)rows * k / 2 + bid * 2 + (o - 16)] = src[bid * 18 + (o - 16)];
    }
  }
}

// weight (r, c) of a repacked matrix (prefill's dequant_f16)
__device__ float rp_weight(int t, const uint8_t *w, int rows, int k, int r, int c) {
  int o = c & 63, g = o >> 4, q = (o >> 2) & 3, i = o & 3;  // group g, quad position q, byte i inside the chunk
  if (t == RP_Q2) {
    size_t nb = k / 64, b = c / 64, nt = nb - b / 4 * 4 < 4 ? nb - b / 4 * 4 : 4;
    unsigned v = *(const unsigned *)(w + (size_t)r * nb * 16 + (b / 4) * 64 + q * 4 * nt + (b % 4) * 4);
    int code = (v >> (8 * i + 2 * g)) & 3;
    return ld_h(w + rows * nb * 16 + ((size_t)r * nb + b) * 2) * (float)(code - 1);
  } else if (t == RP_T1) {
    size_t nb = k / 128, ng = k / 256, b = c / 128;
    int m = 4 * ((c & 127) >> 6) + g;  // group of this lane
    size_t ow = ((size_t)r * ng + b / 2) * 4 + q;
    const uint8_t *cc = w + rows * nb * 24 + ((size_t)r * nb + b) * 4;
    const uint32_t p3[5] = {1, 3, 9, 27, 81};
    int byte, n;
    if (m < 5) { byte = w[ow * 8 + (b % 2) * 4 + i]; n = m; }
    else if (m < 7) { byte = w[rows * nb * 16 + ow * 4 + (b % 2) * 2 + (i & 1)]; n = 2 * (m - 5) + (i >> 1); }
    else if (i < 2) { byte = w[rows * nb * 16 + ow * 4 + (b % 2) * 2 + i]; n = 4; }
    else { byte = cc[q >> 1]; n = 2 * (q & 1) + (i - 2); }
    return ld_h(cc + 2) * trit(byte, p3[n]);
  } else if (t == RP_Q2K) {  // preserve ggml's separate multiply/subtract rounding
    const size_t nb = k / 256, R = (size_t)rows * nb, bid = (size_t)r * nb + c / 256;
    const int e = c & 255;
    const int code = (w[(bid * 4 + q) * 16 + 4 * (e >> 6) + i] >> (2 * g)) & 3;
    const unsigned sc = w[R * 64 + bid * 16 + e / 16];
    const float d = ld_h(w + R * 80 + bid * 4), dm = ld_h(w + R * 80 + bid * 4 + 2);
    return q2k_val(d, dm, sc, code);
  } else if (t == RP_Q3) {
    size_t nb = k / 256, b = c / 256;
    int e = c & 255, h = e >> 6;
    size_t ol = ((size_t)r * nb + b) * 4 + q;
    int low = (w[ol * 16 + 4 * h + i] >> (2 * g)) & 3;
    int neg = (w[rows * nb * 64 + ol * 8 + 4 * (h >> 1) + i] >> (4 * (h & 1) + g)) & 1;
    const uint8_t *raw = w + rows * nb * 96 + ((size_t)r * nb + b) * 12;
    int s16 = e / 16, i4 = s16 & 3, grp = s16 >> 2, a = raw[i4], cc = raw[4 + i4], tmp = raw[8 + i4], sc;
    if (grp == 0) sc = (a & 15) | ((tmp & 3) << 4);
    else if (grp == 1) sc = (cc & 15) | (((tmp >> 2) & 3) << 4);
    else if (grp == 2) sc = (a >> 4) | (((tmp >> 4) & 3) << 4);
    else sc = (cc >> 4) | (((tmp >> 6) & 3) << 4);
    return ld_h(w + rows * nb * 108 + ((size_t)r * nb + b) * 2) * (float)(sc - 32) * (float)(low - 4 * neg);
  } else if (t == RP_Q4K || t == RP_Q5K) {
    const size_t nb = k / 256, R = (size_t)rows * nb, bid = (size_t)r * nb + c / 256;
    const int e = c & 255, h = e >> 6, sb = e >> 5;
    const uint8_t b = w[(((size_t)r * (k / 64) + c / 64) * 4 + q) * 8 + 2 * g + i / 2];
    int code = (i & 1) ? (b >> 4) : (b & 15);
    if (t == RP_Q5K) {
      const unsigned qhw = *(const unsigned *)(w + R * 128 + (bid * 4 + q) * 8 + 4 * (h >> 1));
      code |= (int)(((qhw >> (8 * i + 4 * (h & 1) + g)) & 1u) << 4);
    }
    const size_t ps = t == RP_Q5K ? R * 160 : R * 128;
    const size_t pd = t == RP_Q5K ? R * 172 : R * 140;
    const unsigned *sc_p = (const unsigned *)(w + ps + bid * 12);
    unsigned scw[3] = {sc_p[0], sc_p[1], sc_p[2]};
    int sc, mn;
    k4_sc_mn(scw, sb, sc, mn);
    return ld_h(w + pd + bid * 4) * (float)sc * (float)code - ld_h(w + pd + bid * 4 + 2) * (float)mn;
  } else if (t == RP_Q6K) {
    const size_t nb = k / 256, R = (size_t)rows * nb, bid = (size_t)r * nb + c / 256;
    const int e = c & 255, h = e >> 6;
    const uint8_t b = w[(((size_t)r * (k / 64) + c / 64) * 4 + q) * 8 + 2 * g + i / 2];
    const int lo = (i & 1) ? (b >> 4) : (b & 15);
    const unsigned qhw = *(const unsigned *)(w + R * 128 + (bid * 4 + q) * 16 + 4 * h);
    const int hi = (int)((qhw >> (8 * i + 2 * g)) & 3u);
    const int sc = (int)(int8_t)w[R * 192 + bid * 16 + (e >> 4)];
    return ld_h(w + R * 208 + bid * 2) * (float)sc * (float)((lo | (hi << 4)) - 32);
  } else if (t == RP_I3XXS) {  // four-weight grid, shared sign byte for each pair
    const size_t nb = k / 256, R = (size_t)rows * nb, bid = (size_t)r * nb + c / 256;
    const int e = c & 255, u = e >> 5, l = (e >> 3) & 3, j = e & 7;
    const unsigned sw = *(const unsigned *)(w + R * 64 + bid * 32 + 4 * u);
    const unsigned idx = w[(bid * 4 + ((e >> 2) & 3)) * 16 + 2 * u + ((e >> 4) & 1)];
    return iq3_val(ld_h(w + R * 96 + bid * 2), sw >> 28, iq3xxs_grid[idx], j, iq_signs8(sw >> (7 * l)));
  } else if (t == RP_I2XXS || t == RP_I2XS || t == RP_I2S || t == RP_I1S) {  // IQ types
    const size_t nb = k / 256, R = (size_t)rows * nb, bid = (size_t)r * nb + c / 256;
    const int e = c & 255, u = e >> 5, l = (e >> 3) & 3, j = e & 7, p = l & 1, jj = l >> 1;
    if (t == RP_I2XXS) {
      const unsigned sw = *(const unsigned *)(w + R * 32 + bid * 32 + 4 * u);
      return iq2_val(ld_h(w + R * 64 + bid * 2), sw >> 28, iq2xxs_grid[w[(bid * 2 + p) * 16 + 2 * u + jj]], j, iq_signs8(sw >> (7 * l)));
    } else if (t == RP_I2XS) {
      const unsigned qs = *(const unsigned short *)(w + (bid * 2 + p) * 32 + 2 * (2 * u + jj));
      const int sc = w[R * 64 + bid * 8 + u];
      return iq2_val(ld_h(w + R * 72 + bid * 2), l < 2 ? sc & 15 : sc >> 4, iq2xs_grid[qs & 511], j, iq_signs8(qs >> 9));
    } else if (t == RP_I2S) {
      const uint8_t *a = w + (bid * 2 + p) * 32 + 4 * u;
      const int idx = a[jj] | ((w[R * 64 + bid * 8 + u] << (8 - 2 * l)) & 0x300), sc = w[R * 72 + bid * 8 + u];
      return iq2_val(ld_h(w + R * 80 + bid * 2), l < 2 ? sc & 15 : sc >> 4, iq2s_grid[idx], j, a[2 + jj]);
    } else {
      const unsigned qh = *(const unsigned short *)(w + R * 32 + bid * 16 + 2 * u);
      return iq1_val(ld_h(w + R * 48 + bid * 2), qh, w[(bid * 2 + p) * 16 + 2 * u + jj] | ((qh >> (3 * l)) & 7) << 8, j);
    }
  } else if (t == RP_I1M) {  // IQ1_M
    const size_t nb = k / 256, R = (size_t)rows * nb, bid = (size_t)r * nb + c / 256;
    const int e = c & 255, u = e >> 5, l = (e >> 3) & 3, g = 4 * u + l;
    const uint8_t *sc = w + R * 48 + bid * 8;
    const unsigned nib = (w[R * 32 + bid * 16 + g / 2] >> (4 * (g & 1))) & 15;
    return iq1m_val(iq1m_d(ld_u2(sc)), sc, nib, w[(bid * 2 + (l & 1)) * 16 + 2 * u + (l >> 1)], g, e & 7);
  } else if (t == RP_I4NL || t == RP_I4XS) {  // [qwen4exp] IQ4_NL / IQ4_XS: formats::dequant_row's float products
    const uint8_t v = w[(((size_t)r * (k / 64) + c / 64) * 4 + q) * 8 + 2 * g + i / 2];
    const float kv = (float)iq4_kv((i & 1) ? v >> 4 : v & 15);
    if (t == RP_I4NL) return ld_h(w + (size_t)rows * k / 2 + ((size_t)r * (k / 32) + c / 32) * 2) * kv;
    const uint8_t *hd = w + (size_t)rows * k / 2 + ((size_t)r * (k / 256) + c / 256) * 8;
    const int u = (c & 255) >> 5, ls = ((hd[4 + u / 2] >> (4 * (u & 1))) & 15) | ((hd[2 + u / 4] >> (2 * (u & 3))) & 3) << 4;
    return ld_h(hd) * (float)(ls - 32) * kv;
  } else if (t == RP_F4) {  // MXFP4
    uint8_t v = w[(((size_t)r * (k / 64) + c / 64) * 4 + q) * 8 + 2 * g + i / 2];
    return (float)f4_kv((i & 1) ? v >> 4 : v & 15) * e8m0h(w[(size_t)rows * k / 2 + (size_t)r * (k / 32) + c / 32]);
  } else {  // RP_Q8
    size_t u = c / 64;
    int8_t v = (int8_t)w[(((size_t)r * (k / 64) + u) * 4 + q) * 16 + 4 * g + i];
    return (float)v * ld_h(w + (size_t)rows * k + ((size_t)r * (k / 32) + c / 32) * 2);
  }
}
