// Kernels on compute capability 12.0's architecture-specific tensor cores (sm_120a: block-scaled FP4), a fatbin of their
// own (build.rs): the other GPUs run luma.cu's forms.
#include <math.h>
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
