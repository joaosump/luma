// Kernels on compute capability 12.0's architecture-specific tensor cores (sm_120a: block-scaled FP4), a fatbin of their
// own (build.rs): the other GPUs run luma.cu's forms.
#include <math.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include "pdl.cuh"

// (2m) of an MXFP4 value (0 1 2 3 4 6 8 12, sign in bit 7: mxfp4_codes_f32's int8 codes), four a word -> E2M1 nibbles in the
// low halves of the bytes
__device__ __forceinline__ unsigned e2m1_bytes(unsigned c) {
  const unsigned sg = c & 0x80808080u, m1 = sg >> 7;              // 1 where negative
  const unsigned mag = (c ^ (m1 * 0xffu)) + m1;                   // |c| per byte (<= 12: no carry between bytes)
  const unsigned big = ((mag + 0x7b7b7b7bu) & 0x80808080u) >> 7;  // 1 where |c| > 4
  const unsigned q = (mag >> 2) & 0x03030303u;
  const unsigned lo = (mag & ~(big * 0xffu)) | ((q + big * 4u) & (big * 0xffu));
  return lo | (sg >> 4);
}
// eight codes (two words of four) -> one word of eight nibbles, element 0 lowest
__device__ __forceinline__ unsigned e2m1_pack8(unsigned a, unsigned b) {
  a = e2m1_bytes(a), b = e2m1_bytes(b);
  a = (a | a >> 4) & 0x00ff00ffu, a = (a | a >> 8) & 0xffffu;
  b = (b | b >> 4) & 0x00ff00ffu, b = (b | b >> 8) & 0xffffu;
  return a | b << 16;
}
// a block's unit u (value = 2m * u, a power of two) as the UE8M0 scale of m: 2u
__device__ __forceinline__ unsigned ue8m0(float u) { return u > 0.f ? min((__float_as_uint(u) >> 23) + 1u, 254u) : 0u; }

// d += a . b over 64 of the 128 values, blocks BID and BID + 1 of the four in the scale words
template <uint16_t BID>
__device__ __forceinline__ void mma_mxfp4(float (&d)[4], const unsigned (&a)[4], unsigned b0, unsigned b1, unsigned sa, unsigned sb) {
  asm volatile(
      "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sa), "h"(BID), "h"((uint16_t)0), "r"(sb), "h"(BID), "h"((uint16_t)0));
}

// `n` rows of 128 MXFP4 codes + 4 units -> 16 words of nibbles and one of scales. Grid ceil(n / 16), block 256
extern "C" __global__ void mxfp4_pack(const unsigned *code, const float *unit, unsigned *q4, unsigned *qs, int n) {
  pdl_entry();
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (i >= n * 16) return;
  q4[i] = e2m1_pack8(code[2 * i], code[2 * i + 1]);
  if (i % 16 == 0) {
    const float *u = unit + i / 4;
    qs[i / 16] = ue8m0(u[0]) | ue8m0(u[1]) << 8 | ue8m0(u[2]) << 16 | ue8m0(u[3]) << 24;
  }
}

// indexer_score_i8's dense scores (32 heads x 128) from mxfp4_pack's queries [T][32]: score[t][s] = sum_h w[t][h]
// relu(q[t][h] . k[s]), -inf at s >= n_vis[t]. 64 keys a block, 8 warps of 8 keys x 32 heads, `qn` queries a block one
// after the other over the staged keys. Grid (ceil(n / 64), ceil(T / qn)), block 256.
// HEAD_ORDER: the heads added in indexer_score_i8's order, through shared memory: its scores bit for bit where a head's sum
// over the four blocks fits f32's 24 bits (products of units within 2^11 of each other); a wider one may round otherwise,
// blocks 2 and 3 being added at once. Else the heads added as a tree over the warp's lanes (other last bits).
template <bool HEAD_ORDER>
__device__ __forceinline__ void score_mxfp4(const unsigned *q4, const unsigned *qs, const unsigned *kc, const float *ku, const float *w, float *score,
                                            const int *n_vis, int n, int T, int qn) {
  pdl_entry();
  __shared__ __align__(16) unsigned sk[64][18];  // 16 words of nibbles, the scales, a pad: conflict-free fragment loads
  __shared__ float sd[HEAD_ORDER ? 32 : 1][65];
  const int s0 = blockIdx.x * 64, tb = blockIdx.y * qn, te = min(T, tb + qn);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
  int nv = 0;
  for (int t = tb; t < te; t++) nv = max(nv, n_vis[t]);
  if (s0 >= nv) {
    for (int t = tb + (tid >> 6); t < te; t += 4)
      if (s0 + (tid & 63) < n) score[(size_t)t * n + s0 + (tid & 63)] = -INFINITY;
    return;
  }
  for (int i = tid; i < 64 * 8; i += 256) {
    const int r = i >> 3, c = i & 7, s = s0 + r;
    uint4 v = make_uint4(0, 0, 0, 0);
    if (s < nv) v = *(const uint4 *)(kc + (size_t)s * 32 + c * 4);
    sk[r][2 * c] = e2m1_pack8(v.x, v.y);
    sk[r][2 * c + 1] = e2m1_pack8(v.z, v.w);
  }
  if (tid < 64) {
    const int s = s0 + tid;
    unsigned b = 0;
    if (s < nv) {
      const float4 u = *(const float4 *)(ku + (size_t)s * 4);
      b = ue8m0(u.x) | ue8m0(u.y) << 8 | ue8m0(u.z) << 16 | ue8m0(u.w) << 24;
    }
    sk[tid][16] = b;
  }
  __syncthreads();
  const int kr = warp * 8 + g, col = warp * 8 + 2 * t4;
  const unsigned b0 = sk[kr][t4], b1 = sk[kr][4 + t4], b2 = sk[kr][8 + t4], b3 = sk[kr][12 + t4], sb = sk[kr][16];
  for (int t = tb; t < te; t++) {
    const float *wt = w + (size_t)t * 32;
    float e = 0.f, o = 0.f;
#pragma unroll
    for (int mh = 0; mh < 2; mh++) {
      const int h0 = mh * 16 + g, h1 = h0 + 8;
      const unsigned *r0 = q4 + ((size_t)t * 32 + h0) * 16, *r1 = r0 + 8 * 16;
      const unsigned a[4] = {r0[t4], r1[t4], r0[4 + t4], r1[4 + t4]}, c[4] = {r0[8 + t4], r1[8 + t4], r0[12 + t4], r1[12 + t4]};
      const unsigned sa = qs[(size_t)t * 32 + ((t4 & 1) ? h1 : h0)];
      float acc[4] = {0.f, 0.f, 0.f, 0.f};
      mma_mxfp4<0>(acc, a, b0, b1, sa, sb);
      mma_mxfp4<2>(acc, c, b2, b3, sa, sb);
      if (HEAD_ORDER) {
        sd[h0][col] = acc[0], sd[h0][col + 1] = acc[1], sd[h1][col] = acc[2], sd[h1][col + 1] = acc[3];
      } else {
        e += fmaxf(acc[0], 0.f) * wt[h0] + fmaxf(acc[2], 0.f) * wt[h1];
        o += fmaxf(acc[1], 0.f) * wt[h0] + fmaxf(acc[3], 0.f) * wt[h1];
      }
    }
    if (HEAD_ORDER) {
      __syncthreads();
      const int s = s0 + tid;
      if (tid < 64 && s < n) {
        float tot = -INFINITY;
        if (s < n_vis[t]) {
          tot = 0.f;
          for (int h = 0; h < 32; h++) tot += fmaxf(sd[h][tid], 0.f) * wt[h];
        }
        score[(size_t)t * n + s] = tot;
      }
      __syncthreads();
    } else {
#pragma unroll
      for (int x = 16; x >= 4; x >>= 1) e += __shfl_xor_sync(0xffffffffu, e, x), o += __shfl_xor_sync(0xffffffffu, o, x);
      if (g == 0) {
        const int s = s0 + col;
        if (s < n) score[(size_t)t * n + s] = s < n_vis[t] ? e : -INFINITY;
        if (s + 1 < n) score[(size_t)t * n + s + 1] = s + 1 < n_vis[t] ? o : -INFINITY;
      }
    }
  }
}
#define SCORE_ARGS const unsigned *q4, const unsigned *qs, const unsigned *kc, const float *ku, const float *w, float *score, const int *n_vis, int n, int T, int qn
extern "C" __global__ void __launch_bounds__(256) indexer_score_mxfp4(SCORE_ARGS) { score_mxfp4<true>(q4, qs, kc, ku, w, score, n_vis, n, T, qn); }
extern "C" __global__ void __launch_bounds__(256) indexer_score_mxfp4_tree(SCORE_ARGS) { score_mxfp4<false>(q4, qs, kc, ku, w, score, n_vis, n, T, qn); }

// ---------------------------------------------------------------- the draft model (gpumodel/dspark.rs)
// Products of a matrix, a row of k inputs (a multiple of 128) in blocks of 32 with a power-of-two scale each, with up to four
// rows of activations, each two MXFP4 columns: the values, then what those leave of them. Matrices are
//   MXFP4: k / 8 words of nibbles and k / 32 UE8M0 scale bytes;
//   2-bit: k / 16 words and k / 32 bytes. A value is +-lo or +-hi, one of four pairs of E2M1 values: bits 6-7 of the block's
//   byte name the pair, bits 0-5 + 64 are its scale. 64 values are four words; word w holds values 8w + i of the first 32 in
//   bits 0 (hi) and 3 (negative) of nibble i, those of the second 32 in bits 1 and 2.

__device__ __forceinline__ unsigned e2m1_near(float a) { return (a > .25f) + (a > .75f) + (a > 1.25f) + (a > 1.75f) + (a > 2.5f) + (a > 3.5f) + (a > 5.f); }
__device__ __forceinline__ float e2m1_value(unsigned c) { return c < 5 ? c * .5f : c == 5 ? 3.f : c == 6 ? 4.f : 6.f; }

// a warp's 32 values -> block w of columns q / q + ldq (words) and their scales s / s + lds (bytes)
__device__ __forceinline__ void slice32(float v, unsigned *q, uint8_t *s, int ldq, int lds, int w) {
  const int lane = threadIdx.x & 31;
#pragma unroll
  for (int sl = 0; sl < 2; sl++) {
    float a = fabsf(v);
#pragma unroll
    for (int x = 16; x; x >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, x));
    const unsigned b = __float_as_uint(a * (1.f / 6.f)), e = max((b >> 23) + ((b & 0x7fffffu) != 0), 1u);
    const float sc = __uint_as_float(e << 23);
    const unsigned c = e2m1_near(fabsf(v) / sc);
    unsigned n = (c | (v < 0.f ? 8u : 0u)) << 4 * (lane & 7);
#pragma unroll
    for (int x = 4; x; x >>= 1) n |= __shfl_xor_sync(0xffffffffu, n, x);
    if ((lane & 7) == 0) q[(size_t)sl * ldq + w * 4 + (lane >> 3)] = n;
    if (lane == 0) s[(size_t)sl * lds + w] = (uint8_t)e;
    v -= copysignf(e2m1_value(c) * sc, v);
  }
}

// A call's inputs, the first three from mapped host memory: the newest token's embedding x [d] into the four streams of row 0, h [T][4][d], and of
// the other rows the guesses' (x0 [T][d]); `mw` words of the token's row of the last-token matrix; one more word. Grid (ceil(d / 256), T),
// block 256
extern "C" __global__ void ds_start(const unsigned *x, const unsigned *x0, unsigned *h, int d, const unsigned *m, unsigned *mo, int mw,
                                    const unsigned *one, unsigned *oo) {
  pdl_entry();
  const int i = blockIdx.x * 256 + threadIdx.x, t = blockIdx.y;
  const bool more = blockIdx.x == 0 && t == 0;
  const unsigned v = i < d ? __ldcg(t ? x0 + (size_t)t * d + i : x + i) : 0u, w = more && i < mw ? __ldcg(m + i) : 0u;
  if (i < d)
#pragma unroll
    for (int s = 0; s < 4; s++) h[((size_t)t * 4 + s) * d + i] = v;
  if (more && i < mw) mo[i] = w;
  if (more && i == 0) *oo = __ldcg(one);
}

// x [T][ldx], k values of it -> columns 2t, 2t + 1. Grid (ceil(k / 256), T), block 256
extern "C" __global__ void ds_slices(const float *x, int ldx, int k, unsigned *q, uint8_t *s) {
  pdl_entry();
  const int w = blockIdx.x * 8 + (threadIdx.x >> 5), t = blockIdx.y;
  if (w * 32 >= k) return;
  slice32(x[(size_t)t * ldx + w * 32 + (threadIdx.x & 31)], q + (size_t)t * 2 * (k >> 3), s + (size_t)t * 2 * (k >> 5), k >> 3, k >> 5, w);
}

// the same of x's RMS norm by the weights nw. Grid T, block 1024
extern "C" __global__ void ds_norm_slices(const float *x, int ldx, int k, const float *nw, unsigned *q, uint8_t *s, float eps) {
  pdl_entry();
  __shared__ float sh[32];
  const int t = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  x += (size_t)t * ldx;
  float a = 0.f;
  for (int i = threadIdx.x; i < k; i += 1024) a += x[i] * x[i];
#pragma unroll
  for (int i = 16; i; i >>= 1) a += __shfl_xor_sync(0xffffffffu, a, i);
  if (lane == 0) sh[warp] = a;
  __syncthreads();
  a = sh[lane];
#pragma unroll
  for (int i = 16; i; i >>= 1) a += __shfl_xor_sync(0xffffffffu, a, i);
  const float r = rsqrtf(a / k + eps);
  for (int w = warp; w * 32 < k; w += 32) slice32(x[w * 32 + lane] * r * nw[w * 32 + lane], q + (size_t)t * 2 * (k >> 3), s + (size_t)t * 2 * (k >> 5), k >> 3, k >> 5, w);
}

extern __shared__ __align__(16) unsigned ds_smem[];

// columns [cols][k] (ldq words apart) and scales into shared memory: [cols][k / 8] words, then [cols][k / 128]
__device__ __forceinline__ void ds_stage(const unsigned *xq, const unsigned *xs, int cols, int k, int ldq) {
  const int W = k >> 5, S = k >> 7;
  for (int i = threadIdx.x; i < cols * W; i += blockDim.x) ((uint4 *)ds_smem)[i] = *(const uint4 *)(xq + (size_t)(i / W) * ldq + 4 * (i % W));
  for (int i = threadIdx.x; i < cols * S; i += blockDim.x) ds_smem[cols * W * 4 + i] = xs[(size_t)(i / S) * (ldq >> 4) + i % S];
  __syncthreads();
}

// a lane's share of 64 values of rows g and g + 8
struct Frag {
  unsigned a, b, c, d, s, t;
};
template <bool Q2>
__device__ __forceinline__ void frag_load(Frag &f, const unsigned *q, const unsigned *s, int R, int S, int c) {
  if (Q2) {
    f.a = q[c * 4], f.b = q[(size_t)8 * R + c * 4];
    f.s = s[c >> 1], f.t = s[8 * S + (c >> 1)];
  } else {
    f.a = q[c * 8], f.b = q[(size_t)8 * R + c * 8], f.c = q[c * 8 + 4], f.d = q[(size_t)8 * R + c * 8 + 4];
    f.s = s[(threadIdx.x & 1) * 8 * S + (c >> 1)];
  }
}
// eight values' nibbles: hi and sign bits at bits 0 and 3 of each, the pair in bits 6-7 of byte b of the scales
__device__ __forceinline__ unsigned q2_nibbles(unsigned hi, unsigned neg, unsigned s, int b) {
  const int p = ((s >> (8 * b + 6)) & 3) * 4;
  return (((0x4232u >> p) & 15u) * 0x11111111u ^ hi * ((0x3457u >> p) & 15u)) | neg;
}
template <bool Q2, uint16_t BID>
__device__ __forceinline__ void frag_mma(float (&acc)[4], const Frag &f, unsigned b0, unsigned b1, unsigned sb) {
  if (Q2) {
    const unsigned L = 0x11111111u, H = 0x88888888u;
    const unsigned a[4] = {q2_nibbles(f.a & L, f.a & H, f.s, BID), q2_nibbles(f.b & L, f.b & H, f.t, BID), q2_nibbles(f.a >> 1 & L, f.a << 1 & H, f.s, BID + 1),
                           q2_nibbles(f.b >> 1 & L, f.b << 1 & H, f.t, BID + 1)};
    mma_mxfp4<BID>(acc, a, b0, b1, (((threadIdx.x & 1) ? f.t : f.s) & 0x3f3f3f3fu) + 0x40404040u, sb);
  } else {
    const unsigned a[4] = {f.a, f.b, f.c, f.d};
    mma_mxfp4<BID>(acc, a, b0, b1, f.s, sb);
  }
}

// acc += 16 rows of W (wq / ws at the first) x the staged columns, this warp's share of the k / 64 chunks. A lane holds rows
// g and g + 8 (g = lane / 4) by columns 2 t4 and 2 t4 + 1; columns past the staged ones repeat the last
template <bool Q2>
__device__ __forceinline__ void ds_dot(float (&acc)[4], const unsigned *wq, const unsigned *ws, int cols, int k, int c0) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3, W = k >> 3, R = Q2 ? k >> 4 : W, S = k >> 7, C = k >> 6;
  const int col = min(g, cols - 1);
  const unsigned *q = wq + (size_t)g * R + t4, *s = ws + (size_t)g * S;
  const unsigned *bq = ds_smem + col * W + t4, *bs = ds_smem + cols * W + col * S;
  if (c0 >= C) return;
  Frag n;
  frag_load<Q2>(n, q, s, R, S, c0);
  for (int c = c0; c < C; c += 8) {
    const Frag f = n;
    if (c + 8 < C) frag_load<Q2>(n, q, s, R, S, c + 8);
    if (c & 1)
      frag_mma<Q2, 2>(acc, f, bq[c * 8], bq[c * 8 + 4], bs[c >> 1]);
    else
      frag_mma<Q2, 0>(acc, f, bq[c * 8], bq[c * 8 + 4], bs[c >> 1]);
  }
}

// y [T][ldy] = W [rows][k] x, W MXFP4. K > k: W is K / k groups of rows, each on its own k of the K inputs. Grid
// ceil(rows / 16), block 256
extern "C" __global__ void __launch_bounds__(256) ds_gemv(const unsigned *wq, const unsigned *ws, const unsigned *xq, const unsigned *xs, float *y, int rows, int k, int T, int K, int ldy) {
  pdl_entry();
  __shared__ float red[8][64];
  const int r0 = blockIdx.x * 16, grp = K > k ? r0 / (rows / (K / k)) : 0, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  ds_stage(xq + (size_t)grp * (k >> 3), xs + (size_t)grp * (k >> 7), 2 * T, k, K >> 3);
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  ds_dot<false>(acc, wq + (size_t)r0 * (k >> 3), ws + (size_t)r0 * (k >> 7), 2 * T, k, warp);
  red[warp][lane] = acc[0] + acc[1], red[warp][32 + lane] = acc[2] + acc[3];
  __syncthreads();
  if (threadIdx.x < 64) {
    const int row = r0 + (threadIdx.x >> 2), t = threadIdx.x & 3;
    if (t < T && row < rows) {
      float v = 0.f;
#pragma unroll
      for (int i = 0; i < 8; i++) v += red[i][threadIdx.x];
      y[(size_t)t * ldy + row] = v;
    }
  }
}

// RoPE of the last RD dimensions, adjacent pairs in neighbouring lanes
#define DS_HD 512
#define DS_RD 64
__device__ __forceinline__ float ds_rope(float v, int dim, int pos, float dir) {
  const int j = dim - (DS_HD - DS_RD);
  const float o = __shfl_xor_sync(0xffffffffu, v, 1);
  if (j < 0) return v;
  float s, c;
  sincosf((float)pos * expf((j >> 1) * (-9.210340371976184f * 2.f / DS_RD)), &s, &c);
  return v * c + (j & 1 ? o : -o) * s * dir;
}

// keys / values of T rows from position pos: x [T][ldx], stage z's 512 at 512 z -> normed, rotated, rounded to FP8 -> its ring
// [R][512]. Grid (T, stages), block 512
extern "C" __global__ void ds_kv(const float *x, int ldx, const float *nw, __nv_bfloat16 *ring, int R, int pos, float eps) {
  pdl_entry();
  __shared__ float sh[16];
  const int t = blockIdx.x, z = blockIdx.y, d = threadIdx.x, warp = d >> 5, lane = d & 31;
  float v = x[(size_t)t * ldx + z * DS_HD + d], a = v * v;
#pragma unroll
  for (int i = 16; i; i >>= 1) a += __shfl_xor_sync(0xffffffffu, a, i);
  if (lane == 0) sh[warp] = a;
  __syncthreads();
  a = 0.f;
#pragma unroll
  for (int i = 0; i < 16; i++) a += sh[i];
  v = ds_rope(v * rsqrtf(a / DS_HD + eps) * nw[z * DS_HD + d], d, pos + t, 1.f);
  // (E4M3 with a power-of-two scale a block of 32)
  a = fmaxf(fabsf(v), 1e-4f);
#pragma unroll
  for (int i = 16; i; i >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, i));
  const unsigned b = __float_as_uint(a * (1.f / 448.f));
  const float s = __uint_as_float(((b >> 23) + ((b & 0x7fffffu) != 0)) << 23), u = fminf(fabsf(v) / s, 448.f);
  const float step = __uint_as_float((max((int)(__float_as_uint(u) >> 23), 121) - 3) << 23);
  ring[((size_t)z * R + (pos + t) % R) * DS_HD + d] = __float2bfloat16(copysignf(rintf(u / step) * step * s, v));
}

// attention of head h of row t (position pos + t) over the ring's rows from `base` and the last 128 before pos on, up to
// pos + T: q [T][64][512] -> its share of the output's columns (32768 long). Grid (T, 64), block 512
extern "C" __global__ void ds_attn(const float *q, const __nv_bfloat16 *ring, const float *sinks, unsigned *oq, uint8_t *os, int R, int pos, int base, int T) {
  pdl_entry();
  __shared__ float sq[DS_HD], sc[256];
  const int t = blockIdx.x, h = blockIdx.y, d = threadIdx.x, warp = d >> 5, lane = d & 31;
  const int n0 = max(base, pos - 128), N = pos + T - n0;
  sq[d] = ds_rope(q[((size_t)t * 64 + h) * DS_HD + d], d, pos + t, 1.f);
  __syncthreads();
  float ql[16];
#pragma unroll
  for (int i = 0; i < 16; i++) ql[i] = sq[lane * 16 + i];
  for (int n = warp; n < N; n += 16) {
    const uint4 *k = (const uint4 *)(ring + (size_t)((n0 + n) % R) * DS_HD) + lane * 2;
    const uint4 a = k[0], b = k[1];
    const unsigned w[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) s += __uint_as_float(w[i] << 16) * ql[2 * i] + __uint_as_float(w[i] & 0xffff0000u) * ql[2 * i + 1];
#pragma unroll
    for (int i = 16; i; i >>= 1) s += __shfl_xor_sync(0xffffffffu, s, i);
    if (lane == 0) sc[n] = s * 0.044194173824159216f;
  }
  __syncthreads();
  float m = sinks[h];
  for (int n = lane; n < N; n += 32) m = fmaxf(m, sc[n]);
#pragma unroll
  for (int i = 16; i; i >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, i));
  __syncthreads();  // (every warp has read sc)
  if (d < N) sc[d] = expf(sc[d] - m);
  __syncthreads();
  float z = lane == 0 ? expf(sinks[h] - m) : 0.f;
  for (int n = lane; n < N; n += 32) z += sc[n];
#pragma unroll
  for (int i = 16; i; i >>= 1) z += __shfl_xor_sync(0xffffffffu, z, i);
  float v = 0.f;
  const int p0 = n0 % R, turn = min(N, R - p0);  // the ring's end
  const __nv_bfloat16 *k = ring + (size_t)p0 * DS_HD + d;
#pragma unroll 8
  for (int n = 0; n < turn; n++) v += sc[n] * __bfloat162float(k[n * DS_HD]);
  k = ring + d;
#pragma unroll 8
  for (int n = turn; n < N; n++) v += sc[n] * __bfloat162float(k[(n - turn) * DS_HD]);
  v = ds_rope(v / z, d, pos + t, -1.f);
  slice32(v, oq + (size_t)t * 2 * 4096, os + (size_t)t * 2 * 1024, 4096, 1024, h * 16 + warp);
}

// y [T][E] = gate [E][d] x. Grid (E, T), block 256
extern "C" __global__ void ds_gate(const __nv_bfloat16 *gate, const float *x, float *y, int E, int d) {
  pdl_entry();
  __shared__ float sh[8];
  const int e = blockIdx.x, t = blockIdx.y, lane = threadIdx.x & 31;
  const uint4 *w = (const uint4 *)(gate + (size_t)e * d);
  const float4 *v = (const float4 *)(x + (size_t)t * d);
  float s = 0.f;
  for (int i = threadIdx.x; i < d / 8; i += 256) {
    const uint4 r = w[i];
    const float4 a = v[2 * i], b = v[2 * i + 1];
    s += __uint_as_float(r.x << 16) * a.x + __uint_as_float(r.x & 0xffff0000u) * a.y + __uint_as_float(r.y << 16) * a.z + __uint_as_float(r.y & 0xffff0000u) * a.w;
    s += __uint_as_float(r.z << 16) * b.x + __uint_as_float(r.z & 0xffff0000u) * b.y + __uint_as_float(r.w << 16) * b.z + __uint_as_float(r.w & 0xffff0000u) * b.w;
  }
#pragma unroll
  for (int i = 16; i; i >>= 1) s += __shfl_xor_sync(0xffffffffu, s, i);
  if (lane == 0) sh[threadIdx.x >> 5] = s;
  __syncthreads();
  if (threadIdx.x) return;
  s = 0.f;
#pragma unroll
  for (int i = 0; i < 8; i++) s += sh[i];
  y[t * E + e] = s;
}

// the best three of the experts by key, those without a slot left out where `slot` is given
__device__ __forceinline__ void ds_best3(int (&b)[3], const float *key, const int *slot, int E) {
  b[0] = b[1] = b[2] = -1;
  for (int i = 0; i < E; i++) {
    if (slot && slot[i] < 0) continue;
    int x = i;
#pragma unroll
    for (int j = 0; j < 3; j++)
      if (b[j] < 0 || (x >= 0 && key[x] > key[b[j]])) {
        const int y = b[j];
        b[j] = x, x = y;
        if (x < 0) break;
      }
  }
}
// each token's picks among the experts with a slot (>= 0: where their matrices lie; at least three): the best by
// sqrt(softplus(logit)) + bias, their slots and weights. count (or null): one more for each of the three it would pick of all
// E <= 128. Grid T, block 128
extern "C" __global__ void ds_route(const float *logits, const float *bias, const int *slot, int *sel, float *wts, unsigned *count, int E, float route_scale) {
  pdl_entry();
  __shared__ float sc[128], key[128];
  __shared__ int sl[128];
  const int t = blockIdx.x, e = threadIdx.x;
  if (e < E) sc[e] = sqrtf(log1pf(expf(-fabsf(logits[t * E + e]))) + fmaxf(logits[t * E + e], 0.f)), key[e] = sc[e] + bias[e], sl[e] = slot[e];
  __syncthreads();
  int b[3];
  if (e == 0) {
    ds_best3(b, key, sl, E);
    const float s = route_scale / (sc[b[0]] + sc[b[1]] + sc[b[2]]);
#pragma unroll
    for (int j = 0; j < 3; j++) sel[t * 3 + j] = sl[b[j]], wts[t * 3 + j] = sc[b[j]] * s;
  } else if (e == 32 && count) {
    ds_best3(b, key, nullptr, E);
#pragma unroll
    for (int j = 0; j < 3; j++) atomicAdd(count + b[j], 1u);
  }
}

// gu [T][4][rows]: the picks' gate and up rows (2-bit) x their token's columns, the fourth the shared expert's (ds_gemv).
// Grid (ceil(rows / 16), T, 3), block 256
extern "C" __global__ void __launch_bounds__(256) ds_gate_up(const unsigned *eq, const unsigned *es, const int *sel, const unsigned *xq, const unsigned *xs, float *gu, int rows, int k) {
  pdl_entry();
  __shared__ float red[8][16];
  const int r0 = blockIdx.x * 16, t = blockIdx.y, j = blockIdx.z, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const size_t at = (size_t)sel[t * 3 + j] * rows + r0;
  ds_stage(xq + (size_t)t * 2 * (k >> 3), xs + (size_t)t * 2 * (k >> 7), 2, k, k >> 3);
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  ds_dot<true>(acc, eq + at * (k >> 4), es + at * (k >> 7), 2, k, warp);
  if ((lane & 3) == 0) red[warp][lane >> 2] = acc[0] + acc[1], red[warp][8 + (lane >> 2)] = acc[2] + acc[3];
  __syncthreads();
  if (threadIdx.x < 16 && r0 + threadIdx.x < rows) {
    float v = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) v += red[i][threadIdx.x];
    gu[((size_t)t * 4 + j) * rows + r0 + threadIdx.x] = v;
  }
}

// a pick's SwiGLU times its weight -> two columns: the picks' [T][3][2], behind them the shared expert's [T][2]. Grid
// (inter / 256, T, 4), block 256
extern "C" __global__ void ds_glu(const float *gu, const float *wts, unsigned *q, uint8_t *s, int inter, float lim, int T) {
  pdl_entry();
  const int w = blockIdx.x * 8 + (threadIdx.x >> 5), t = blockIdx.y, j = blockIdx.z, i = w * 32 + (threadIdx.x & 31), p = j < 3 ? t * 3 + j : T * 3 + t;
  if (w * 32 >= inter) return;
  const float *r = gu + ((size_t)t * 4 + j) * 2 * inter + i;
  const float g = fminf(r[0], lim), u = fminf(fmaxf(r[inter], -lim), lim);
  slice32(g / (1.f + expf(-g)) * u * (j < 3 ? wts[p] : 1.f), q + (size_t)p * 2 * (inter >> 3), s + (size_t)p * 2 * (inter >> 5), inter >> 3, inter >> 5, w);
}

// y [T][d] += the sum of a token's three picks' down products (2-bit). Grid (ceil(d / 16), T), block 256
extern "C" __global__ void __launch_bounds__(256) ds_down(const unsigned *eq, const unsigned *es, const int *sel, const unsigned *hq, const unsigned *hs, float *y, int d, int k) {
  pdl_entry();
  __shared__ float red[8][16];
  const int r0 = blockIdx.x * 16, t = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
  ds_stage(hq + (size_t)t * 6 * (k >> 3), hs + (size_t)t * 6 * (k >> 7), 6, k, k >> 3);
  float v0 = 0.f, v1 = 0.f;
#pragma unroll 1
  for (int j = 0; j < 3; j++) {
    // (columns 2j, 2j + 1 are pick j's: lanes t4 = j)
    const size_t at = (size_t)sel[t * 3 + j] * d + r0;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    ds_dot<true>(acc, eq + at * (k >> 4), es + at * (k >> 7), 6, k, warp);
    if (t4 == j) v0 = acc[0] + acc[1], v1 = acc[2] + acc[3];
  }
#pragma unroll
  for (int i = 1; i < 4; i <<= 1) v0 += __shfl_xor_sync(0xffffffffu, v0, i), v1 += __shfl_xor_sync(0xffffffffu, v1, i);
  if (t4 == 0) red[warp][g] = v0, red[warp][8 + g] = v1;
  __syncthreads();
  if (threadIdx.x < 16 && r0 + threadIdx.x < d) {
    float v = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) v += red[i][threadIdx.x];
    y[(size_t)t * d + r0 + threadIdx.x] += v;
  }
}

// the best of the draft vocabulary after its token *prev: logits + mh x the token's embedding me (rank 256), kept in `val`. A block's
// 64 ids: their best, the sum of exp(value - best), its id. Grid ceil(V / 64), block 256
extern "C" __global__ void ds_pick_blocks(const float *logits, const __nv_bfloat16 *mh, const __nv_bfloat16 *me, const int *prev, float *part, int V, float *val) {
  pdl_entry();
  __shared__ float sm[8], ss[8];
  __shared__ int sa[8];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, b0 = blockIdx.x * 64 + warp * 8;
  const __nv_bfloat16 *e = me + (size_t)*prev * 256 + lane * 8;
  float ev[8];
#pragma unroll
  for (int i = 0; i < 8; i++) ev[i] = __bfloat162float(e[i]);
  float v[8], m = -INFINITY;
  int a = b0;
#pragma unroll
  for (int n = 0; n < 8; n++) {
    float s = 0.f;
    if (b0 + n < V) {
      const uint4 w = *(const uint4 *)(mh + (size_t)(b0 + n) * 256 + lane * 8);
      const unsigned x[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
      for (int i = 0; i < 4; i++) s += __uint_as_float(x[i] << 16) * ev[2 * i] + __uint_as_float(x[i] & 0xffff0000u) * ev[2 * i + 1];
      if (lane == 0) s += logits[b0 + n];
    } else {
      s = -INFINITY;
    }
    v[n] = s;
  }
#pragma unroll
  for (int n = 0; n < 8; n++) {
#pragma unroll
    for (int i = 16; i; i >>= 1) v[n] += __shfl_xor_sync(0xffffffffu, v[n], i);
    if (v[n] > m) m = v[n], a = b0 + n;
  }
  if (lane == 0) {
#pragma unroll
    for (int n = 0; n < 8; n++)
      if (b0 + n < V) val[b0 + n] = v[n];
  }
  if (lane == 0) sm[warp] = m, sa[warp] = a;
  __syncthreads();
  m = sm[0], a = sa[0];
#pragma unroll
  for (int i = 1; i < 8; i++)
    if (sm[i] > m) m = sm[i], a = sa[i];
  if (lane == 0) {
    float s = 0.f;
#pragma unroll
    for (int n = 0; n < 8; n++) s += expf(v[n] - m);
    ss[warp] = s;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float *p = part + blockIdx.x * 4, s = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) s += ss[i];
    p[0] = m, p[1] = s, ((int *)p)[2] = a;
  }
}
// the best of the n blocks: its id in the draft vocabulary to *next, its token to host[0], its probability to host[1]. Grid 1,
// block 1024, n <= 1024
extern "C" __global__ void ds_pick(const float *part, const int *ids, int n, int *next, int *host) {
  pdl_entry();
  __shared__ float sm[32], ss[32];
  __shared__ int sa[32];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const float4 p = threadIdx.x < n ? ((const float4 *)part)[threadIdx.x] : make_float4(-INFINITY, 0.f, 0.f, 0.f);
  float m = p.x;
  int id = __float_as_int(p.z);
  // (of equals the lowest id, wherever it is)
#define DS_BEST(om, oid) { const float o = om; const int oi = oid; if (o > m || (o == m && oi < id)) m = o, id = oi; }
#pragma unroll
  for (int i = 16; i; i >>= 1) DS_BEST(__shfl_xor_sync(0xffffffffu, m, i), __shfl_xor_sync(0xffffffffu, id, i))
  if (lane == 0) sm[warp] = m, sa[warp] = id;
  __syncthreads();
  m = sm[lane], id = sa[lane];
#pragma unroll
  for (int i = 16; i; i >>= 1) DS_BEST(__shfl_xor_sync(0xffffffffu, m, i), __shfl_xor_sync(0xffffffffu, id, i))
#undef DS_BEST
  float s = p.y * expf(p.x - m);
#pragma unroll
  for (int i = 16; i; i >>= 1) s += __shfl_xor_sync(0xffffffffu, s, i);
  if (lane == 0) ss[warp] = s;
  __syncthreads();
  if (threadIdx.x) return;
  s = 0.f;
  for (int i = 0; i < 32; i++) s += ss[i];
  *next = id;
  host[0] = ids[id];
  ((float *)host)[1] = 1.f / s;
}
// how the draft vocabulary's values `val` lie around the token *at picked from them, in shares of its probability: a block's part of the
// probability of the tokens with lower ids, and of the sum of squared probabilities, to out[2 block]. Grid 8, block 1024
extern "C" __global__ void ds_below(const float *val, const int *ids, const int *at, int V, float *out) {
  pdl_entry();
  __shared__ float sl[32], sq[32];
  const int lane = threadIdx.x & 31, tok = ids[*at];
  const float m = val[*at];
  float l = 0.f, q = 0.f;
#pragma unroll 8
  for (int i = blockIdx.x * 1024 + threadIdx.x; i < V; i += 8 * 1024) {
    const float e = expf(val[i] - m);
    l += ids[i] < tok ? e : 0.f, q += e * e;
  }
#pragma unroll
  for (int i = 16; i; i >>= 1) l += __shfl_xor_sync(0xffffffffu, l, i), q += __shfl_xor_sync(0xffffffffu, q, i);
  if (lane == 0) sl[threadIdx.x >> 5] = l, sq[threadIdx.x >> 5] = q;
  __syncthreads();
  if (threadIdx.x >= 32) return;
  l = sl[lane], q = sq[lane];
#pragma unroll
  for (int i = 16; i; i >>= 1) l += __shfl_xor_sync(0xffffffffu, l, i), q += __shfl_xor_sync(0xffffffffu, q, i);
  if (lane == 0) out[2 * blockIdx.x] = l, out[2 * blockIdx.x + 1] = q;
}

// y [T][ldy] = the mean of the four streams of h [T][4][d], as bf16. Grid (ceil(d / 256), T), block 256
template <class H>
__device__ __forceinline__ void ds_mean_body(const H *h, float *y, int d, int ldy) {
  pdl_entry();
  const int i = blockIdx.x * 256 + threadIdx.x, t = blockIdx.y;
  if (i >= d) return;
  const H *r = h + (size_t)t * 4 * d + i;
  y[(size_t)t * ldy + i] = __bfloat162float(__float2bfloat16(.25f * ((float)r[0] + (float)r[d] + (float)r[2 * d] + (float)r[3 * d])));
}
extern "C" __global__ void ds_mean(const float *h, float *y, int d, int ldy) { ds_mean_body(h, y, d, ldy); }
extern "C" __global__ void ds_mean_hb(const __nv_bfloat16 *h, float *y, int d, int ldy) { ds_mean_body(h, y, d, ldy); }
