// DeepSeek-V4.1-Flash kernels for sm_86 (RTX 3090), also built for sm_120 (dev box).
// Activations f32 [T][n] row-major; window caches bf16, compressed KV packed FP4 (store_fp4_e4m3), index keys int8
// MXFP4 codes; weights stay in their GGUF block layout.
// Every kernel mirrors a step of model.rs's CPU reference, which follows DeepSeek's model.py.
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>

#define MAXT 8

#include "pdl.cuh"
#include "noise.cuh"

// [qwen4-35b] Bytes [p, p + bytes) requested into L2 by the block's threads, one 128-byte line each in turn: called
// before pdl_entry with data the previous kernels do not write (weights), it overlaps the next kernel's fetch with the
// end of the one before. A hint only (sm_90+, where PDL overlaps launches); no value changes.
__device__ __forceinline__ void l2_prefetch_range(const void *p, size_t bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  const char *c = (const char *)p;
  for (size_t o = (size_t)threadIdx.x * 128; o < bytes; o += (size_t)blockDim.x * 128) asm volatile("prefetch.global.L2 [%0];" ::"l"(c + o));
#endif
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
  return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
  for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o));
  return v;
}
__device__ __forceinline__ float bf16r(float x) { return __bfloat162float(__float2bfloat16(x)); }
// LUMA_PF_H_BF16: prefill's hc streams h stored as f32 or as bf16. Every kernel that writes them rounds to bf16 first, so
// the narrow store loses nothing. hv: a stored value; hset: store an already rounded one; h4: four at a 4-aligned index
__device__ __forceinline__ float hv(float v) { return v; }
__device__ __forceinline__ float hv(__nv_bfloat16 v) { return __bfloat162float(v); }
__device__ __forceinline__ void hset(float &d, float v) { d = v; }
__device__ __forceinline__ void hset(__nv_bfloat16 &d, float v) { d = __float2bfloat16(v); }
__device__ __forceinline__ float4 h4(const float *p) { return *(const float4 *)p; }
__device__ __forceinline__ float4 h4(const __nv_bfloat16 *p) {
  const uint2 u = *(const uint2 *)p;
  return make_float4(__uint_as_float(u.x << 16), __uint_as_float(u.x & 0xffff0000u), __uint_as_float(u.y << 16), __uint_as_float(u.y & 0xffff0000u));
}
__device__ __forceinline__ float ld_h(const uint8_t *p) {
  return __half2float(__ushort_as_half((uint16_t)p[0] | ((uint16_t)p[1] << 8)));
}

// block-wide sum over blockDim.x threads (<= 1024); `sh` holds 32 floats
__device__ float block_sum(float v, float *sh) {
  v = warp_sum(v);
  int w = threadIdx.x >> 5, l = threadIdx.x & 31;
  __syncthreads();
  if (l == 0) sh[w] = v;
  __syncthreads();
  int nw = (blockDim.x + 31) >> 5;
  v = (threadIdx.x < nw) ? sh[threadIdx.x] : 0.f;
  if (w == 0) v = warp_sum(v);
  if (threadIdx.x == 0) sh[0] = v;
  __syncthreads();
  float r = sh[0];
  __syncthreads();
  return r;
}

// ---------------------------------------------------------------- GEMV, T <= 8 tokens
// y[t][r] = sum_k W[r][k] x[t][k]. One warp per row, 4 rows per 128-thread block.
// ldx/ldy: row strides of x and y (floats). Weights: row r at w + r * row_bytes.

extern "C" __global__ void gemv_q8_0(const uint8_t *__restrict__ w, const float *__restrict__ x, float *__restrict__ y,
                                     int rows, int k, int T, int ldx, int ldy) {
  pdl_entry();
  int r = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (r >= rows) return;
  int nb = k / 32;
  const uint8_t *wr = w + (size_t)r * nb * 34;
  float acc[MAXT] = {0};
  for (int b = lane; b < nb; b += 32) {
    const uint8_t *blk = wr + b * 34;
    float d = ld_h(blk);
    int8_t q[32];
#pragma unroll
    for (int j = 0; j < 32; j++) q[j] = (int8_t)blk[2 + j];
    for (int t = 0; t < T; t++) {
      const float4 *xp = (const float4 *)(x + (size_t)t * ldx + b * 32);
      float s = 0.f;
#pragma unroll
      for (int j = 0; j < 8; j++) {
        float4 v = xp[j];
        s += q[4 * j] * v.x + q[4 * j + 1] * v.y + q[4 * j + 2] * v.z + q[4 * j + 3] * v.w;
      }
      acc[t] += d * s;
    }
  }
  for (int t = 0; t < T; t++) {
    float s = warp_sum(acc[t]);
    if (lane == 0) y[(size_t)t * ldy + r] = s;
  }
}

__device__ __forceinline__ void gemv_f16_body(const __half *__restrict__ w, const float *__restrict__ x, float *__restrict__ y,
                                              int rows, int k, int T, int ldx, int ldy) {
  int r = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (r >= rows) return;
  const __half *wr = w + (size_t)r * k;
  float acc[MAXT] = {0};
  for (int i = lane * 8; i < k; i += 256) {
    uint4 raw = *(const uint4 *)(wr + i);
    const __half *h = (const __half *)&raw;
    float wf[8];
#pragma unroll
    for (int j = 0; j < 8; j++) wf[j] = __half2float(h[j]);
    for (int t = 0; t < T; t++) {
      const float4 *xp = (const float4 *)(x + (size_t)t * ldx + i);
      float4 a = xp[0], b = xp[1];
      acc[t] += wf[0] * a.x + wf[1] * a.y + wf[2] * a.z + wf[3] * a.w + wf[4] * b.x + wf[5] * b.y + wf[6] * b.z + wf[7] * b.w;
    }
  }
  for (int t = 0; t < T; t++) {
    float s = warp_sum(acc[t]);
    if (lane == 0) y[(size_t)t * ldy + r] = s;
  }
}
extern "C" __global__ void gemv_f16(const __half *__restrict__ w, const float *__restrict__ x, float *__restrict__ y,
                                    int rows, int k, int T, int ldx, int ldy) {
  pdl_entry();
  gemv_f16_body(w, x, y, rows, k, T, ldx, ldy);
}
// one token (decode): T a literal 1 (see gemv_q6p1)
extern "C" __global__ void gemv_f16_1(const __half *__restrict__ w, const float *__restrict__ x, float *__restrict__ y, int rows, int k) {
  pdl_entry();
  gemv_f16_body(w, x, y, rows, k, 1, k, rows);
}

extern "C" __global__ void gemv_f32(const float *__restrict__ w, const float *__restrict__ x, float *__restrict__ y,
                                    int rows, int k, int T, int ldx, int ldy) {
  pdl_entry();
  int r = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (r >= rows) return;
  const float *wr = w + (size_t)r * k;
  float acc[MAXT] = {0};
  for (int i = lane * 4; i < k; i += 128) {
    float4 wv = *(const float4 *)(wr + i);
    for (int t = 0; t < T; t++) {
      float4 a = *(const float4 *)(x + (size_t)t * ldx + i);
      acc[t] += wv.x * a.x + wv.y * a.y + wv.z * a.z + wv.w * a.w;
    }
  }
  for (int t = 0; t < T; t++) {
    float s = warp_sum(acc[t]);
    if (lane == 0) y[(size_t)t * ldy + r] = s;
  }
}

// ---------------------------------------------------------------- elementwise / norms

// one block per row: out = w * x * rsqrt(mean(x^2) + eps), optionally bf16-rounded
extern "C" __global__ void rmsnorm(const float *x, const float *w, float *out, int n, int ld_in, int ld_out, float eps,
                                   int round) {
  pdl_entry();
  __shared__ float sh[32];
  const float *xr = x + (size_t)blockIdx.x * ld_in;
  float *o = out + (size_t)blockIdx.x * ld_out;
  float s = 0.f;
  for (int i = threadIdx.x; i < n; i += blockDim.x) s += xr[i] * xr[i];
  s = block_sum(s, sh);
  float r = rsqrtf(s / n + eps);
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    float v = w[i] * (xr[i] * r);
    o[i] = round ? bf16r(v) : v;
  }
}

extern "C" __global__ void round_bf16(float *x, int n) {
  pdl_entry();
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) x[i] = bf16r(x[i]);
}

// RoPE on the last `rd` dims of each of `heads` vectors of length `hd`, token t at position pos0 + t*pos_step.
// freqs: [rd/2] f32. Grid (ceil(heads * rd / 2 / 256), T), block 256. The pairs spread over blocks (one
// block per token before: 8 serial passes for the 64 query heads).
extern "C" __global__ void rope(float *x, const float *freqs, int heads, int hd, int rd, int ld, int pos0, int inverse) {
  pdl_entry();
  int t = blockIdx.y;
  float pos = (float)(pos0 + t);
  int half = rd / 2;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < heads * half; i += gridDim.x * blockDim.x) {
    int h = i / half, p = i % half;
    float ang = pos * freqs[p];
    float s, c;
    sincosf(ang, &s, &c);
    if (inverse) s = -s;
    float *v = x + (size_t)t * ld + h * hd + hd - rd + 2 * p;
    float a = v[0], b = v[1];
    v[0] = a * c - b * s;
    v[1] = a * s + b * c;
  }
}

// ---- fake quantizers (training-time FP8/FP4), see numerics.rs
__device__ float e4m3_round(float v) {
  if (v == 0.f) return 0.f;
  float a = fabsf(v);
  float q;
  if (a < 0.015625f) {  // 2^-6
    q = rintf(a * 512.f) / 512.f;
  } else {
    int e;
    frexpf(a, &e);  // a = m * 2^e, m in [0.5, 1)
    float step = ldexpf(1.f, e - 1 - 3);
    q = rintf(a / step) * step;
  }
  return copysignf(fminf(q, 448.f), v);
}
__device__ float pow2_ceil(float x) {
  uint32_t b = __float_as_uint(x);
  int e = (int)((b >> 23) & 0xFF) - 127 + ((b & 0x7FFFFF) ? 1 : 0);
  return __uint_as_float((uint32_t)(e + 127) << 23);
}
__device__ float e2m1_round(float v) {
  float a = fminf(fabsf(v), 6.f);
  // grid 0, .5, 1, 1.5, 2, 3, 4, 6 with ties to even mantissa
  float q;
  if (a <= 0.25f) q = 0.f;
  else if (a < 0.75f) q = 0.5f;
  else if (a <= 1.25f) q = 1.f;
  else if (a < 1.75f) q = 1.5f;
  else if (a <= 2.5f) q = 2.f;
  else if (a < 3.5f) q = 3.f;
  else if (a <= 5.f) q = 4.f;
  else q = 6.f;
  return copysignf(q, v);
}

// one warp per block of 32: FP8 E4M3 with a power-of-two scale. n multiple of 32.
extern "C" __global__ void fake_fp8(float *x, int n) {
  pdl_entry();
  int b = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (b * 32 >= n) return;
  float v = x[b * 32 + lane];
  float amax = fmaxf(warp_max(fabsf(v)), 1e-4f);
  float s = pow2_ceil(amax / 448.f);
  x[b * 32 + lane] = e4m3_round(fminf(fmaxf(v / s, -448.f), 448.f)) * s;
}

// the FP4 scale of v's block (16 or 32 lanes of a warp): E4M3-rounded or a power of two
__device__ __forceinline__ float fp4_scale(float v, int block, int e4m3s) {
  float a = fabsf(v);
  // reduce within groups of `block` lanes
  for (int o = block / 2; o; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, o));
  return e4m3s ? e4m3_round(fmaxf(a, 6.f * 0.001953125f) / 6.f) : pow2_ceil(fmaxf(a, 6.f * 1.1754944e-38f) / 6.f);
}

// FP4 E2M1 per block (16 or 32, one warp handles 32 values = 1 or 2 blocks); e4m3s: scale kind
extern "C" __global__ void fake_fp4(float *x, int n, int block, int e4m3s) {
  pdl_entry();
  int b = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (b * 32 >= n) return;
  float v = x[b * 32 + lane];
  float s = fp4_scale(v, block, e4m3s);
  x[b * 32 + lane] = e2m1_round(fminf(fmaxf(v / s, -6.f), 6.f)) * s;
}

// Packed compressed-KV rows: fake_fp4(row, 16, E4M3 scale) stored as its E2M1 codes, two per byte (low
// nibble first), then one E4M3 scale byte per 16 values: [hd / 2 code bytes | hd / 16 scale bytes] (288 B for hd 512
// instead of 1024 as bf16). Every fake_fp4 value is code * scale with scale in [2^-9, 448] on the E4M3 grid, so the
// decode below gives back exactly the value (and the bf16 bits, signed zeros included) the bf16 cache held.
__device__ __forceinline__ uint32_t e2m1_code(float q) {  // q: an e2m1_round result
  uint32_t b = __float_as_uint(q), a = b & 0x7fffffffu;
  uint32_t mag = a < 0x3f800000u ? (a != 0) : ((((a >> 23) - 126) << 1) | ((a >> 22) & 1));
  return mag | (b >> 28 & 8);
}
__device__ __forceinline__ uint32_t e4m3_code(float s) {  // s > 0 on the E4M3 grid
  uint32_t b = __float_as_uint(s);
  int e = (int)(b >> 23) - 127;
  return e < -6 ? (uint32_t)(s * 512.f) : ((uint32_t)(e + 7) << 3) | ((b >> 20) & 7);
}
__device__ __forceinline__ float e4m3_value(uint32_t c) {
  uint32_t e = (c >> 3) & 15, m = c & 7;
  return e ? (float)(8 + m) * __uint_as_float((e + 117) << 23) : (float)m * 0.001953125f;
}
__device__ __forceinline__ float e2m1_value(uint32_t c, float s) {  // code c (4 bits) times scale s
  float v = (float)((0xC8643210u >> ((c & 7) * 4)) & 15) * 0.5f * s;
  return __uint_as_float(__float_as_uint(v) | (c & 8) << 28);
}
// 8 values from 4 code bytes `codes` (value 0 in the lowest nibble) and scale byte `sc`, as 8 bf16
__device__ __forceinline__ uint4 fp4_bf16x8(uint32_t codes, uint32_t sc) {
  float s = e4m3_value(sc);
  uint32_t r[4];
#pragma unroll
  for (int j = 0; j < 4; j++) {
    __nv_bfloat162 p = __floats2bfloat162_rn(e2m1_value(codes >> (8 * j), s), e2m1_value(codes >> (8 * j + 4), s));
    r[j] = *(uint32_t *)&p;
  }
  return make_uint4(r[0], r[1], r[2], r[3]);
}

// x [n / hd][hd] f32 -> packed rows at dst (row stride hd / 2 + hd / 16); one warp per 32 values, n % 32 == 0
extern "C" __global__ void store_fp4_e4m3(const float *x, uint8_t *dst, int n, int hd) {
  pdl_entry();
  int b = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (b * 32 >= n) return;
  float v = x[b * 32 + lane];
  float s = fp4_scale(v, 16, 1);
  uint32_t c = e2m1_code(e2m1_round(fminf(fmaxf(v / s, -6.f), 6.f)));
  uint32_t hi = __shfl_down_sync(0xffffffff, c, 1);
  int row = b * 32 / hd, col = b * 32 % hd + lane;
  uint8_t *r = dst + (size_t)row * (hd / 2 + hd / 16);
  if (!(lane & 1)) r[col / 2] = (uint8_t)(c | hi << 4);
  if (!(lane & 15)) r[hd / 2 + col / 16] = (uint8_t)e4m3_code(s);
}

// ---------------------------------------------------------------- hyper-connections

// hc_mixes + Sinkhorn: per token, mixes[i] = fn[i] . h * rsqrt(mean(h^2)+eps), then pre/post/comb.
// fn: f16 [mix][hcd]. h: [T][hcd]. out: [T][24] = pre[4], post[4], comb[16]. Block 768 = 24 warps, grid T.
extern "C" __global__ void hc_mixes(const float *fn, const float *h, const float *scale, const float *base, float *out,
                                    int hcd, float eps, float hc_eps, int iters) {
  pdl_entry();
  __shared__ float sh[32];
  __shared__ float mix[24];
  int t = blockIdx.x, wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const float *x = h + (size_t)t * hcd;
  float ss = 0.f;
  for (int i = threadIdx.x; i < hcd; i += blockDim.x) ss += x[i] * x[i];
  ss = block_sum(ss, sh);
  float r = rsqrtf(ss / hcd + eps);
  {
    const float *row = fn + (size_t)wid * hcd;
    float acc = 0.f;
    for (int i = lane * 4; i < hcd; i += 128) {
      float4 wv = *(const float4 *)(row + i);
      acc += wv.x * x[i] + wv.y * x[i + 1] + wv.z * x[i + 2] + wv.w * x[i + 3];
    }
    acc = warp_sum(acc);
    if (lane == 0) mix[wid] = acc * r;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    const int hc = 4;
    float *o = out + t * 24;
    for (int j = 0; j < hc; j++) o[j] = 1.f / (1.f + expf(-(mix[j] * scale[0] + base[j]))) + hc_eps;
    for (int j = 0; j < hc; j++) o[4 + j] = 2.f / (1.f + expf(-(mix[j + hc] * scale[1] + base[j + hc])));
    float c[16];
    for (int j = 0; j < 16; j++) c[j] = mix[j + 2 * hc] * scale[2] + base[j + 2 * hc];
    for (int j = 0; j < hc; j++) {
      float mx = -INFINITY;
      for (int k = 0; k < hc; k++) mx = fmaxf(mx, c[j * hc + k]);
      float s = 0.f;
      for (int k = 0; k < hc; k++) { c[j * hc + k] = expf(c[j * hc + k] - mx); s += c[j * hc + k]; }
      for (int k = 0; k < hc; k++) c[j * hc + k] = c[j * hc + k] / s + hc_eps;
    }
    for (int k = 0; k < hc; k++) {
      float s = 0.f;
      for (int j = 0; j < hc; j++) s += c[j * hc + k];
      for (int j = 0; j < hc; j++) c[j * hc + k] /= s + hc_eps;
    }
    for (int it = 0; it < iters - 1; it++) {
      for (int j = 0; j < hc; j++) {
        float s = 0.f;
        for (int k = 0; k < hc; k++) s += c[j * hc + k];
        for (int k = 0; k < hc; k++) c[j * hc + k] /= s + hc_eps;
      }
      for (int k = 0; k < hc; k++) {
        float s = 0.f;
        for (int j = 0; j < hc; j++) s += c[j * hc + k];
        for (int j = 0; j < hc; j++) c[j * hc + k] /= s + hc_eps;
      }
    }
    for (int j = 0; j < 16; j++) o[8 + j] = c[j];
  }
}

// y[t] = bf16(sum_k mix[t][moff + k] * h[t][k]); grid T, block 256
template <class H>
__device__ __forceinline__ void hc_pre_body(const H *h, const float *mixes, int moff, float *y, int d) {
  pdl_entry();
  int t = blockIdx.x;
  const float *m = mixes + t * 24 + moff;
  const H *ht = h + (size_t)t * 4 * d;
  for (int i = threadIdx.x; i < d; i += blockDim.x)
    y[(size_t)t * d + i] = bf16r(m[0] * hv(ht[i]) + m[1] * hv(ht[d + i]) + m[2] * hv(ht[2 * d + i]) + m[3] * hv(ht[3 * d + i]));
}
extern "C" __global__ void hc_pre(const float *h, const float *mixes, int moff, float *y, int d) { hc_pre_body(h, mixes, moff, y, d); }
extern "C" __global__ void hc_pre_hb(const __nv_bfloat16 *h, const float *mixes, int moff, float *y, int d) { hc_pre_body(h, mixes, moff, y, d); }

// h[t][k] = bf16(post[k] x[t] + sum_j comb[j][k] res[t][j]); in place on h (h holds res). grid T, block 256
template <class H>
__device__ __forceinline__ void hc_post_body(H *h, const float *x, const float *mixes, int d) {
  pdl_entry();
  int t = blockIdx.x;
  const float *m = mixes + t * 24;
  H *ht = h + (size_t)t * 4 * d;
  for (int i = threadIdx.x; i < d; i += blockDim.x) {
    float r0 = hv(ht[i]), r1 = hv(ht[d + i]), r2 = hv(ht[2 * d + i]), r3 = hv(ht[3 * d + i]), xv = x[(size_t)t * d + i];
#pragma unroll
    for (int k = 0; k < 4; k++)
      hset(ht[k * d + i], bf16r(m[4 + k] * xv + m[8 + k] * r0 + m[8 + 4 + k] * r1 + m[8 + 8 + k] * r2 + m[8 + 12 + k] * r3));
  }
}
extern "C" __global__ void hc_post(float *h, const float *x, const float *mixes, int d) { hc_post_body(h, x, mixes, d); }
extern "C" __global__ void hc_post_hb(__nv_bfloat16 *h, const float *x, const float *mixes, int d) { hc_post_body(h, x, mixes, d); }

// h[t] = 4 copies of embedding row; emb f16 [vocab][d]; grid T
extern "C" __global__ void embed_hc(const __half *emb, const int *tok, float *h, int d) {
  pdl_entry();
  int t = blockIdx.x;
  const __half *e = emb + (size_t)tok[t] * d;
  for (int i = threadIdx.x; i < d; i += blockDim.x) {
    float v = __half2float(e[i]);
    for (int k = 0; k < 4; k++) h[(size_t)t * 4 * d + k * d + i] = v;
  }
}

// ---------------------------------------------------------------- attention (decode, MQA, sparse)
// For token t: rows = window slots (bf16 [W][hd], ring) listed in win_idx[t][W] (-1 = empty) plus compressed rows
// comp (packed FP4 [n][hd / 2 + hd / 16], store_fp4_e4m3) listed in comp_idx[t][K] (-1 = none). q: [T][H][hd] f32,
// out o: [T][H][hd] f32 (bf16-rounded). Grid (T, H/8), block 256: 8 warps = 8 heads, one row at a time, online softmax.
extern "C" __global__ void sparse_attn(const float *q, const __nv_bfloat16 *win, const int *win_idx, int W,
                                       const uint8_t *comp, const int *comp_idx, int K, const float *sinks, float *o,
                                       int H, int hd, float scale) {
  pdl_entry();
  int t = blockIdx.x, h = blockIdx.y * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  const float *qh = q + ((size_t)t * H + h) * hd;
  // hd = 512: each lane owns 16 dims
  float qv[16], acc[16];
#pragma unroll
  for (int j = 0; j < 16; j++) { qv[j] = qh[lane * 16 + j]; acc[j] = 0.f; }
  float m = -1e30f, l = 0.f;
  int nrows = W + K;
  for (int i = 0; i < nrows; i++) {
    int idx = i < W ? win_idx[t * W + i] : comp_idx[t * K + (i - W)];
    if (idx < 0) continue;
    float rv[16];
    if (i < W) {
      const __nv_bfloat16 *row = win + (size_t)idx * hd + lane * 16;
      uint4 a = *(const uint4 *)row, b = *(const uint4 *)(row + 8);
      const __nv_bfloat16 *pa = (const __nv_bfloat16 *)&a, *pb = (const __nv_bfloat16 *)&b;
#pragma unroll
      for (int j = 0; j < 8; j++) { rv[j] = __bfloat162float(pa[j]); rv[8 + j] = __bfloat162float(pb[j]); }
    } else {
      const uint8_t *row = comp + (size_t)idx * (hd / 2 + hd / 16);
      uint2 c = *(const uint2 *)(row + lane * 8);
      float s = e4m3_value(row[hd / 2 + lane]);
#pragma unroll
      for (int j = 0; j < 8; j++) { rv[j] = e2m1_value(c.x >> (4 * j), s); rv[8 + j] = e2m1_value(c.y >> (4 * j), s); }
    }
    float s = 0.f;
#pragma unroll
    for (int j = 0; j < 16; j++) s += qv[j] * rv[j];
    s = warp_sum(s) * scale;
    float mn = fmaxf(m, s);
    float corr = expf(m - mn), p = expf(s - mn);
    l = l * corr + p;
#pragma unroll
    for (int j = 0; j < 16; j++) acc[j] = acc[j] * corr + p * rv[j];
    m = mn;
  }
  l += expf(sinks[h] - m);
  float *oh = o + ((size_t)t * H + h) * hd;
#pragma unroll
  for (int j = 0; j < 16; j++) oh[lane * 16 + j] = bf16r(acc[j] / l);
}

// Split-K attention for T <= 8 queries (decode, verify), same contract as sparse_attn, whose serial row loop is
// latency-bound (8 blocks, a warp reduction + exp per row: 276 us for 640 rows on a 3090; this: 21 us). MQA: all heads
// share the rows. Grid (T, H/NH, ceil((W+K)/32)), block 32 NH: block z stages rows [32z, 32z+32) and its NH heads'
// queries in shared memory once, every input asked for before one is used: the rows' indices and the queries, then the
// rows. Scores: a lane serves G rows of a head, so a warp serves G heads; softmax over the 32 rows per head; PV: a thread
// = 4 output dims for 8 heads. The sums' order does not depend on NH and G (rows 16 and 8 apart first). part[t][z][h][hd
// + 2] = unnormalized acc, m, l; sparse_attn_merge adds the splits and the sink. Window indices W and up name `rows` (a
// pass's new rows), not slots of the ring. hd = 512; dynamic shared memory 33,280 + 2,048 NH bytes.
#define AP_R 32
#define AP_LD 520
template <int NH, int G>
__device__ __forceinline__ void sparse_attn_tile_body(const float *q, const __nv_bfloat16 *win, const int *win_idx, int W, const uint8_t *comp,
                                                    const int *comp_idx, int K, float *part, int H, int hd, float scale, const __nv_bfloat16 *rows) {
  pdl_entry();
  constexpr int B = 32 * NH, N = 2048 / B, LP = 32 / G;
  extern __shared__ __align__(16) uint8_t attn_sm[];
  __nv_bfloat16(*R)[AP_LD] = (__nv_bfloat16(*)[AP_LD])attn_sm;
  float(*Q)[512] = (float(*)[512])(attn_sm + sizeof(__nv_bfloat16) * AP_R * AP_LD);
  __shared__ float P[NH][AP_R];
  __shared__ float Mh[NH], Lh[NH];
  __shared__ int ok[AP_R];
  const int t = blockIdx.x, h0 = blockIdx.y * NH, z = blockIdx.z, S = gridDim.z, tid = threadIdx.x, lane = tid & 31, w = tid >> 5, nrows = W + K;
  {
    int idx[N];
    float4 qv[4];
    uint4 v[N];
#pragma unroll
    for (int j = 0; j < N; j++) {
      const int i = z * AP_R + ((tid + B * j) >> 6);
      idx[j] = i >= nrows ? -1 : i < W ? win_idx[t * W + i] : comp_idx[t * K + (i - W)];
    }
    const float *qa = q + ((size_t)t * H + h0) * hd + 16 * tid;
#pragma unroll
    for (int j = 0; j < 4; j++) qv[j] = *(const float4 *)(qa + 4 * j);
#pragma unroll
    for (int j = 0; j < N; j++) {
      const int c = tid + B * j, p16 = c & 63, i = z * AP_R + (c >> 6), id = idx[j];
      v[j] = make_uint4(0, 0, 0, 0);
      if (id < 0) continue;
      if (i < W) {
        v[j] = *(const uint4 *)((rows && id >= W ? rows + (size_t)(id - W) * hd : win + (size_t)id * hd) + p16 * 8);
      } else {
        const uint8_t *row = comp + (size_t)id * (hd / 2 + hd / 16);
        v[j].x = *(const uint32_t *)(row + p16 * 4), v[j].y = row[hd / 2 + p16 / 2];
      }
    }
#pragma unroll
    for (int j = 0; j < 4; j++) *(float4 *)&Q[0][16 * tid + 4 * j] = qv[j];
#pragma unroll
    for (int j = 0; j < N; j++) {
      const int c = tid + B * j, r = c >> 6, p16 = c & 63;
      *(uint4 *)&R[r][p16 * 8] = z * AP_R + r >= W && idx[j] >= 0 ? fp4_bf16x8(v[j].x, v[j].y) : v[j];
      if (p16 == 0) ok[r] = idx[j] >= 0;
    }
  }
  __syncthreads();
  if (w < NH / G) {
    const int h = w * G + lane / LP, l = lane % LP;
    float sa[G];
    bool v[G];
#pragma unroll
    for (int g = 0; g < G; g++) sa[g] = 0.f, v[g] = ok[l + LP * g];
#pragma unroll 4
    for (int d = 0; d < 512; d += 8) {
      const float4 a0 = *(const float4 *)&Q[h][d], a1 = *(const float4 *)&Q[h][d + 4];
#pragma unroll
      for (int g = 0; g < G; g++) {
        const uint4 rv = *(const uint4 *)&R[l + LP * g][d];
        const __nv_bfloat162 *r2 = (const __nv_bfloat162 *)&rv;
        const float2 x0 = __bfloat1622float2(r2[0]), x1 = __bfloat1622float2(r2[1]), x2 = __bfloat1622float2(r2[2]), x3 = __bfloat1622float2(r2[3]);
        sa[g] += a0.x * x0.x + a0.y * x0.y + a0.z * x1.x + a0.w * x1.y + a1.x * x2.x + a1.y * x2.y + a1.z * x3.x + a1.w * x3.y;
      }
    }
    float ma, pa[G], la;
#pragma unroll
    for (int g = 0; g < G; g++) sa[g] = v[g] ? sa[g] * scale : -1e30f, ma = g ? fmaxf(ma, sa[g]) : sa[g];
#pragma unroll
    for (int o = LP / 2; o; o >>= 1) ma = fmaxf(ma, __shfl_xor_sync(0xffffffffu, ma, o));
#pragma unroll
    for (int g = 0; g < G; g++) pa[g] = v[g] ? expf(sa[g] - ma) : 0.f, P[h][l + LP * g] = pa[g];
    if constexpr (G == 4) la = (pa[0] + pa[2]) + (pa[1] + pa[3]);
    else if constexpr (G == 2) la = pa[0] + pa[1];
    else la = pa[0];
#pragma unroll
    for (int o = LP / 2; o; o >>= 1) la += __shfl_xor_sync(0xffffffffu, la, o);
    if (l == 0) Mh[h] = ma, Lh[h] = la;
  }
  __syncthreads();
  if (tid < 16 * NH) {
    const int h = (tid >> 7) * 8, d = 4 * (tid & 127);
    float acc[8][4];
#pragma unroll
    for (int i = 0; i < 8; i++) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
#pragma unroll 4
    for (int r = 0; r < AP_R; r++) {
      const uint2 u = *(const uint2 *)&R[r][d];
      const float2 x = __bfloat1622float2(*(const __nv_bfloat162 *)&u.x), y = __bfloat1622float2(*(const __nv_bfloat162 *)&u.y);
#pragma unroll
      for (int i = 0; i < 8; i++) {
        const float p = P[h + i][r];
        acc[i][0] += p * x.x, acc[i][1] += p * x.y, acc[i][2] += p * y.x, acc[i][3] += p * y.y;
      }
    }
#pragma unroll
    for (int i = 0; i < 8; i++) {
      float *ph = part + (((size_t)t * S + z) * H + h0 + h + i) * (hd + 2) + d;
      *(float2 *)ph = make_float2(acc[i][0], acc[i][1]);
      *(float2 *)(ph + 2) = make_float2(acc[i][2], acc[i][3]);
    }
  }
  if (tid < NH) {
    float *ph = part + (((size_t)t * S + z) * H + h0 + tid) * (hd + 2);
    ph[hd] = Mh[tid];
    ph[hd + 1] = Lh[tid];
  }
}
extern "C" __global__ void __launch_bounds__(256) sparse_attn_tile(const float *q, const __nv_bfloat16 *win, const int *win_idx, int W,
                                                                   const uint8_t *comp, const int *comp_idx, int K, float *part,
                                                                   int H, int hd, float scale, const __nv_bfloat16 *rows) {
  sparse_attn_tile_body<8, 2>(q, win, win_idx, W, comp, comp_idx, K, part, H, hd, scale, rows);
}
// (several queries: more heads a block, so that the blocks fit the GPU at once)
extern "C" __global__ void __launch_bounds__(512) sparse_attn_tile_rows(const float *q, const __nv_bfloat16 *win, const int *win_idx, int W,
                                                                        const uint8_t *comp, const int *comp_idx, int K, float *part,
                                                                        int H, int hd, float scale, const __nv_bfloat16 *rows) {
  sparse_attn_tile_body<16, 2>(q, win, win_idx, W, comp, comp_idx, K, part, H, hd, scale, rows);
}

// merge for sparse_attn_tile: grid (T, H), block 256 (thread = 2 dims)
extern "C" __global__ void sparse_attn_merge(const float *part, int S, const float *sinks, float *o, int H, int hd) {
  pdl_entry();
  int t = blockIdx.x, h = blockIdx.y, tid = threadIdx.x;
  const float *p0 = part + ((size_t)t * S * H + h) * (hd + 2);
  size_t zs = (size_t)H * (hd + 2);
  float M = -1e30f;
  for (int z = 0; z < S; z++) M = fmaxf(M, p0[z * zs + hd]);
  float L = 0.f, a0 = 0.f, a1 = 0.f;
  for (int z = 0; z < S; z++) {
    const float *pz = p0 + z * zs;
    float f = expf(pz[hd] - M);
    L += pz[hd + 1] * f;
    float2 v = *(const float2 *)(pz + 2 * tid);
    a0 += v.x * f;
    a1 += v.y * f;
  }
  L += expf(sinks[h] - M);
  float *oh = o + ((size_t)t * H + h) * hd;
  oh[2 * tid] = bf16r(a0 / L);
  oh[2 * tid + 1] = bf16r(a1 / L);
}

// ---------------------------------------------------------------- attention (prefill, tensor cores)
// Same contract as sparse_attn; hd = 512, H % 32 == 0. Grid (T, H/32), block 256, dynamic smem attn::smem_bytes(W + K).
// Per token the 32 heads of a block share the rows: S = Q . R^T, O += P . R (mma m16n8k16 bf16, f32 accumulate),
// online softmax over tiles of TC_NT gathered rows (cp.async, double-buffered, 16-byte chunks XOR-swizzled by row).
// The valid row indices are compacted first, so -1 entries cost nothing. sparse_attn_tc splits q and p into bf16 hi + lo
// (2 mma each; matches sparse_attn to output rounding); sparse_attn_tc_fast rounds them to one bf16 (1.6x faster).
// Compressed rows (packed FP4) are copied raw into their row slot and expanded to the bf16 layout in shared memory.
// Warps: S phase warp w = head half (w & 1) x 128-dim slice (w >> 1), partial sums reduced through smem;
// softmax: 8 threads per head; PV phase warp w = 64-dim output slice for all 32 heads (64 f32 accumulators).
#define TC_NT 32
__device__ __forceinline__ uint32_t smem_u32(const void *p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], const void *p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(smem_u32(p)));
}
__device__ __forceinline__ void ldsm4t(uint32_t (&r)[4], const void *p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(smem_u32(p)));
}
__device__ __forceinline__ void mma_bf16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// 16-byte async copy; sz = 0 zero-fills
__device__ __forceinline__ void cp_async16(void *dst, const void *src, int sz) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(smem_u32(dst)), "l"(src), "r"(sz));
}
__device__ __forceinline__ uint32_t pack_bf16(float a, float b) {
  __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
  return *(uint32_t *)&v;
}

template <bool SPLIT, bool QBF16>
__device__ __forceinline__ void sparse_attn_tc_body(const float *q, const __nv_bfloat16 *win, const int *win_idx, int W,
                                                    const uint8_t *comp, const int *comp_idx, int K, const float *sinks,
                                                    float *o, int H, float scale) {
  constexpr int NT = TC_NT, PS = NT + 4, PP = NT + 8, RPT = NT / 8, NQ = SPLIT ? 2 : 1;
  extern __shared__ uint4 smem[];
  __nv_bfloat16 *rb = (__nv_bfloat16 *)smem;              // [2][NT][512] row tiles
  float *part = (float *)(rb + 2 * NT * 512);              // [4 slices][32 heads][PS] partial scores
  __nv_bfloat16 *pb = (__nv_bfloat16 *)(part + 4 * 32 * PS);  // [NQ][32][PP] probabilities (hi, lo)
  float *corr = (float *)(pb + NQ * 32 * PP), *lsum = corr + 32;
  int *wsum = (int *)(lsum + 32), *list = wsum + 8;        // list: valid rows, row * 2 + (from comp)
  int t = blockIdx.x, hb = blockIdx.y * 32, tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2, c = lane & 3;
  const int *wi = win_idx + (size_t)t * W, *ci = comp_idx + (size_t)t * K;

  // compact valid entries (in order): per-thread contiguous runs + block scan
  int n = W + K, per = (n + 255) / 256, i0 = min(tid * per, n), i1 = min(i0 + per, n), cnt = 0;
  for (int i = i0; i < i1; i++) cnt += (i < W ? wi[i] : ci[i - W]) >= 0;
  int inc = cnt;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    int v = __shfl_up_sync(0xffffffff, inc, d);
    if (lane >= d) inc += v;
  }
  if (lane == 31) wsum[w] = inc;

  // Q fragments for this warp's S-phase slice: heads hb + mt*16 + {g, g+8}, dims ks*128 + kk*16 + {2c, 2c+8}
  int mt = w & 1, ks = w >> 1;
  uint32_t qa[NQ][8][4];  // SPLIT: q = hi + lo, both bf16
  if constexpr (QBF16) {
    // q is already bf16 [T][H][512]: the packed pair `pack_bf16(x.x, x.y)` of the f32 path is stored directly
    const __nv_bfloat16 *qb = reinterpret_cast<const __nv_bfloat16 *>(q);
    const __nv_bfloat16 *q0 = qb + ((size_t)t * H + hb + mt * 16 + g) * 512 + ks * 128 + 2 * c, *q1 = q0 + 8 * 512;
#pragma unroll
    for (int kk = 0; kk < 8; kk++) {
      qa[0][kk][0] = *(const uint32_t *)(q0 + kk * 16);
      qa[0][kk][1] = *(const uint32_t *)(q1 + kk * 16);
      qa[0][kk][2] = *(const uint32_t *)(q0 + kk * 16 + 8);
      qa[0][kk][3] = *(const uint32_t *)(q1 + kk * 16 + 8);
    }
  } else {
    const float *q0 = q + ((size_t)t * H + hb + mt * 16 + g) * 512 + ks * 128 + 2 * c, *q1 = q0 + 8 * 512;
#pragma unroll
    for (int kk = 0; kk < 8; kk++) {
      float2 x[4] = {*(const float2 *)(q0 + kk * 16), *(const float2 *)(q1 + kk * 16), *(const float2 *)(q0 + kk * 16 + 8),
                     *(const float2 *)(q1 + kk * 16 + 8)};
#pragma unroll
      for (int j = 0; j < 4; j++) {
        qa[0][kk][j] = pack_bf16(x[j].x, x[j].y);
        if constexpr (SPLIT) {
          float hx = __bfloat162float(__float2bfloat16(x[j].x)), hy = __bfloat162float(__float2bfloat16(x[j].y));
          qa[NQ - 1][kk][j] = pack_bf16(x[j].x - hx, x[j].y - hy);
        }
      }
    }
  }
  __syncthreads();
  int pos = inc - cnt, nv = 0;
#pragma unroll
  for (int k = 0; k < 8; k++) {
    int s = wsum[k];
    pos += k < w ? s : 0;
    nv += s;
  }
  for (int i = i0; i < i1; i++) {
    int idx = i < W ? wi[i] : ci[i - W];
    if (idx >= 0) list[pos++] = idx * 2 + (i >= W);
  }
  __syncthreads();

  auto load = [&](int tile) {
    __nv_bfloat16 *dst = rb + (tile & 1) * NT * 512;
#pragma unroll
    for (int k = tid; k < NT * 64; k += 256) {
      int r = k >> 6, ch = k & 63, e = tile * NT + r;
      if (e < nv && (list[e] & 1)) {
        // a packed row: its 18 chunks to the slot's first 288 bytes, unswizzled
        if (ch < 18) cp_async16(dst + r * 512 + ch * 8, comp + (size_t)(list[e] >> 1) * 288 + ch * 16, 16);
      } else {
        cp_async16(dst + r * 512 + ((ch ^ (r & 7)) << 3), win + (e < nv ? (size_t)(list[e] >> 1) * 512 + ch * 8 : 0), e < nv ? 16 : 0);
      }
    }
    asm volatile("cp.async.commit_group;");
  };

  int sh = tid >> 3, sj = tid & 7;  // softmax role: head sh, rows sj*RPT ..
  float m_run = -1e30f, l_run = 0.f;
  float oacc[2][8][4];
#pragma unroll
  for (int a = 0; a < 2; a++)
#pragma unroll
    for (int b = 0; b < 8; b++) oacc[a][b][0] = oacc[a][b][1] = oacc[a][b][2] = oacc[a][b][3] = 0.f;
  int ntile = (nv + NT - 1) / NT, mi = lane >> 3, lr = lane & 7;
  if (ntile) load(0);
  for (int it = 0; it < ntile; it++) {
    if (it + 1 < ntile) {
      load(it + 1);
      asm volatile("cp.async.wait_group 1;");
    } else {
      asm volatile("cp.async.wait_group 0;");
    }
    __syncthreads();
    __nv_bfloat16 *R = rb + (it & 1) * NT * 512;
    // expand this tile's packed rows in place (comp rows follow the window rows in the list: the tile has
    // some iff its last row is one); each half of the tile reads all its rows' bytes before writing them
    if (list[min(it * NT + NT, nv) - 1] & 1) {
#pragma unroll
      for (int half = 0; half < 2; half++) {
        uint4 dec[4];
#pragma unroll
        for (int j = 0; j < 4; j++) {
          int k = tid + (half * 4 + j) * 256, r = k >> 6, ch = k & 63, e = it * NT + r;
          if (e < nv && (list[e] & 1)) {
            const uint8_t *raw = (const uint8_t *)(R + r * 512);
            dec[j] = fp4_bf16x8(*(const uint32_t *)(raw + ch * 4), raw[256 + ch / 2]);
          }
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < 4; j++) {
          int k = tid + (half * 4 + j) * 256, r = k >> 6, ch = k & 63, e = it * NT + r;
          if (e < nv && (list[e] & 1)) *(uint4 *)(R + r * 512 + ((ch ^ (r & 7)) << 3)) = dec[j];
        }
      }
      __syncthreads();
    }

    // S partials: 16 heads x NT rows over this warp's 128 dims
    float sacc[NT / 8][4];
#pragma unroll
    for (int b = 0; b < NT / 8; b++) sacc[b][0] = sacc[b][1] = sacc[b][2] = sacc[b][3] = 0.f;
#pragma unroll
    for (int kk = 0; kk < 8; kk++)
#pragma unroll
      for (int np = 0; np < NT / 16; np++) {
        uint32_t b[4];
        int r = np * 16 + (mi >> 1) * 8 + lr, ch = ks * 16 + kk * 2 + (mi & 1);
        ldsm4(b, R + r * 512 + ((ch ^ (r & 7)) << 3));
#pragma unroll
        for (int z = 0; z < NQ; z++) {
          mma_bf16(sacc[2 * np], qa[z][kk], b[0], b[1]);
          mma_bf16(sacc[2 * np + 1], qa[z][kk], b[2], b[3]);
        }
      }
    float *pw = part + (ks * 32 + mt * 16 + g) * PS + 2 * c;
#pragma unroll
    for (int b = 0; b < NT / 8; b++) {
      *(float2 *)(pw + b * 8) = make_float2(sacc[b][0], sacc[b][1]);
      *(float2 *)(pw + 8 * PS + b * 8) = make_float2(sacc[b][2], sacc[b][3]);
    }
    __syncthreads();

    // online softmax: reduce the 4 slices, mask the tile tail, p rounded to bf16 (hi + lo) and l sums the rounded p
    {
      float sv[RPT], mx = -INFINITY;
#pragma unroll
      for (int k = 0; k < RPT; k++) {
        float s = 0.f;
#pragma unroll
        for (int z = 0; z < 4; z++) s += part[(z * 32 + sh) * PS + sj * RPT + k];
        sv[k] = it * NT + sj * RPT + k < nv ? s * scale : -INFINITY;
        mx = fmaxf(mx, sv[k]);
      }
#pragma unroll
      for (int d = 1; d < 8; d <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, d));
      float mn = fmaxf(m_run, mx), cr = expf(m_run - mn), ps = 0.f;
#pragma unroll
      for (int k = 0; k < RPT; k++) {
        float pf = expf(sv[k] - mn);
        __nv_bfloat16 p = __float2bfloat16(pf);
        ps += __bfloat162float(p);
        pb[sh * PP + sj * RPT + k] = p;
        if (SPLIT) {
          __nv_bfloat16 pl = __float2bfloat16(pf - __bfloat162float(p));
          ps += __bfloat162float(pl);
          pb[(32 + sh) * PP + sj * RPT + k] = pl;
        }
      }
#pragma unroll
      for (int d = 1; d < 8; d <<= 1) ps += __shfl_xor_sync(0xffffffff, ps, d);
      l_run = l_run * cr + ps, m_run = mn;
      if (sj == 0) corr[sh] = cr;
    }
    __syncthreads();

    // O[32 heads][w*64 ..+64] = O * corr + P . R
#pragma unroll
    for (int a = 0; a < 2; a++) {
      float c0 = corr[a * 16 + g], c1 = corr[a * 16 + g + 8];
#pragma unroll
      for (int b = 0; b < 8; b++) oacc[a][b][0] *= c0, oacc[a][b][1] *= c0, oacc[a][b][2] *= c1, oacc[a][b][3] *= c1;
    }
#pragma unroll
    for (int kk = 0; kk < NT / 16; kk++) {
      uint32_t pa[NQ][2][4];
#pragma unroll
      for (int z = 0; z < NQ; z++)
#pragma unroll
        for (int a = 0; a < 2; a++) ldsm4(pa[z][a], pb + (z * 32 + a * 16 + (mi & 1) * 8 + lr) * PP + kk * 16 + (mi >> 1) * 8);
#pragma unroll
      for (int np = 0; np < 4; np++) {
        uint32_t b[4];
        int r = kk * 16 + (mi & 1) * 8 + lr, ch = w * 8 + np * 2 + (mi >> 1);
        ldsm4t(b, R + r * 512 + ((ch ^ (r & 7)) << 3));
#pragma unroll
        for (int z = 0; z < NQ; z++)
#pragma unroll
          for (int a = 0; a < 2; a++) {
            mma_bf16(oacc[a][2 * np], pa[z][a], b[0], b[1]);
            mma_bf16(oacc[a][2 * np + 1], pa[z][a], b[2], b[3]);
          }
      }
    }
    __syncthreads();
  }
  if (sj == 0) lsum[sh] = l_run + expf(sinks[hb + sh] - m_run);
  __syncthreads();
#pragma unroll
  for (int a = 0; a < 2; a++) {
    int h0 = a * 16 + g;
    float l0 = lsum[h0], l1 = lsum[h0 + 8];
    float *o0 = o + ((size_t)t * H + hb + h0) * 512 + w * 64 + 2 * c, *o1 = o0 + 8 * 512;
#pragma unroll
    for (int b = 0; b < 8; b++) {
      *(float2 *)(o0 + b * 8) = make_float2(bf16r(oacc[a][b][0] / l0), bf16r(oacc[a][b][1] / l0));
      *(float2 *)(o1 + b * 8) = make_float2(bf16r(oacc[a][b][2] / l1), bf16r(oacc[a][b][3] / l1));
    }
  }
}

extern "C" __global__ void __launch_bounds__(256) sparse_attn_tc(const float *q, const __nv_bfloat16 *win, const int *win_idx, int W,
                                                                  const uint8_t *comp, const int *comp_idx, int K,
                                                                  const float *sinks, float *o, int H, int hd, float scale) {
  pdl_entry();
  sparse_attn_tc_body<true, false>(q, win, win_idx, W, comp, comp_idx, K, sinks, o, H, scale);
}
extern "C" __global__ void __launch_bounds__(256) sparse_attn_tc_fast(const float *q, const __nv_bfloat16 *win, const int *win_idx, int W,
                                                                       const uint8_t *comp, const int *comp_idx, int K,
                                                                       const float *sinks, float *o, int H, int hd, float scale) {
  pdl_entry();
  sparse_attn_tc_body<false, false>(q, win, win_idx, W, comp, comp_idx, K, sinks, o, H, scale);
}
// [LUMA_PF_Q_BF16] the fast kernel reading a bf16 q buffer from `q_post_rope_bf16` (same arithmetic as packing f32 q)
extern "C" __global__ void __launch_bounds__(256) sparse_attn_tc_fast_qbf16(const float *q, const __nv_bfloat16 *win, const int *win_idx, int W,
                                                                           const uint8_t *comp, const int *comp_idx, int K,
                                                                           const float *sinks, float *o, int H, int hd, float scale) {
  pdl_entry();
  sparse_attn_tc_body<false, true>(q, win, win_idx, W, comp, comp_idx, K, sinks, o, H, scale);
}

// Single-block 64-head fast sparse attention (bf16 q, sm_120+): 16 warps (512 threads) process all 64 heads of
// one query token on a single shared KV tile R and double-buffered raw compressed tile raw_buf, halving KV loads
// and FP4 dequant work vs two 32-head blocks. Bit-exact to sparse_attn_tc_fast_qbf16.
extern "C" __global__ void __launch_bounds__(512) sparse_attn_tc_fast_qbf16_h64(
    const float *q, const __nv_bfloat16 *win, const int *win_idx, int W,
    const uint8_t *comp, const int *comp_idx, int K,
    const float *sinks, float *o, int H, int hd, float scale) {
  pdl_entry();
#if __CUDA_ARCH__ >= 1000
  constexpr int NT = 32, PS2 = 33, PP = NT + 8, RPT = NT / 8;
  extern __shared__ uint4 smem[];
  __nv_bfloat16 *R = (__nv_bfloat16 *)smem;
  uint8_t *raw_buf = (uint8_t *)(R + NT * 512);
  float *part = (float *)(raw_buf + 2 * NT * 288);
  __nv_bfloat16 *pb = (__nv_bfloat16 *)(part + 2 * 4 * 32 * PS2);
  float *corr = (float *)(pb + 2 * 32 * PP), *lsum = corr + 64;
  int *wsum = (int *)(lsum + 64), *list = wsum + 16;

  const __nv_bfloat16 *qb = (const __nv_bfloat16 *)q;
  const int t = blockIdx.x, tid = threadIdx.x;
  const int w = tid >> 5, lane = tid & 31, g = lane >> 2, c = lane & 3;
  int nv = 0;
  {
    const int *wi = win_idx + (size_t)t * W, *ci = comp_idx + (size_t)t * K;
    int n = W + K, per = (n + 511) / 512, i0 = min(tid * per, n), i1 = min(i0 + per, n), cnt = 0;
    for (int i = i0; i < i1; i++) cnt += (i < W ? wi[i] : ci[i - W]) >= 0;
    int inc = cnt;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) { int v = __shfl_up_sync(0xffffffff, inc, d); if (lane >= d) inc += v; }
    if (lane == 31) wsum[w] = inc;
    __syncthreads();
    int pos = inc - cnt;
#pragma unroll
    for (int k = 0; k < 16; k++) { int s = wsum[k]; pos += k < w ? s : 0; nv += s; }
    for (int i = i0; i < i1; i++) {
      int idx = i < W ? wi[i] : ci[i - W];
      if (idx >= 0) list[pos++] = idx * 2 + (i >= W);
    }
  }
  uint32_t qa[8][4];
  {
    const int lw = w & 7, hb = (w >> 3) * 32, mt = lw & 1, ks = lw >> 1;
    const __nv_bfloat16 *q0 = qb + ((size_t)t * H + hb + mt * 16 + g) * 512 + ks * 128 + 2 * c, *q1 = q0 + 8 * 512;
#pragma unroll
    for (int kk = 0; kk < 8; kk++) {
      qa[kk][0] = *(const uint32_t *)(q0 + kk * 16);
      qa[kk][1] = *(const uint32_t *)(q1 + kk * 16);
      qa[kk][2] = *(const uint32_t *)(q0 + kk * 16 + 8);
      qa[kk][3] = *(const uint32_t *)(q1 + kk * 16 + 8);
    }
  }
  if ((tid & 7) == 0) lsum[tid >> 3] = -1e30f;
  __syncthreads();

  auto load_comp = [&](int tile) {
    uint8_t *dst = raw_buf + (tile & 1) * NT * 288;
    for (int k = tid; k < NT * 18; k += 512) {
      int r = (k * 3641) >> 16, ch = k - r * 18, e = tile * NT + r;
      if (e < nv && (list[e] & 1)) {
        cp_async16(dst + r * 288 + ch * 16, comp + (size_t)(list[e] >> 1) * 288 + ch * 16, 16);
      }
    }
    asm volatile("cp.async.commit_group;");
  };
  auto load_win_to_R = [&](int tile) {
    for (int k = tid; k < NT * 64; k += 512) {
      int r = k >> 6, ch = k & 63, e = tile * NT + r;
      if (e >= nv || !(list[e] & 1)) {
        cp_async16(R + r * 512 + ((ch ^ (r & 7)) << 3), win + (e < nv ? (size_t)(list[e] >> 1) * 512 + ch * 8 : 0), e < nv ? 16 : 0);
      }
    }
    asm volatile("cp.async.commit_group;");
  };

  float l_run = 0.f;
  float oacc[2][8][4];
#pragma unroll
  for (int a = 0; a < 2; a++)
#pragma unroll
    for (int b = 0; b < 8; b++) oacc[a][b][0] = oacc[a][b][1] = oacc[a][b][2] = oacc[a][b][3] = 0.f;
  const int ntile = (nv + NT - 1) / NT;
  if (ntile) load_comp(0);
  for (int it = 0; it < ntile; it++) {
    const bool has_win = (it * NT < nv && !(list[it * NT] & 1)) || (it * NT + NT > nv);
    const bool has_comp = (list[min(it * NT + NT, nv) - 1] & 1);
    if (has_win) load_win_to_R(it);
    if (it + 1 < ntile) { load_comp(it + 1); asm volatile("cp.async.wait_group 1;"); }
    else { asm volatile("cp.async.wait_group 0;"); }
    __syncthreads();
    if (has_comp) {
      const uint8_t *src = raw_buf + (it & 1) * NT * 288;
#pragma unroll
      for (int j = 0; j < 4; j++) {
        int k = tid + j * 512, r = k >> 6, ch = k & 63, e = it * NT + r;
        if (e < nv && (list[e] & 1)) {
          const uint8_t *row = src + r * 288;
          uint4 dec = fp4_bf16x8(*(const uint32_t *)(row + ch * 4), row[256 + ch / 2]);
          *(uint4 *)(R + r * 512 + ((ch ^ (r & 7)) << 3)) = dec;
        }
      }
      __syncthreads();
    }

    const int lw = (threadIdx.x >> 5) & 7, hg = threadIdx.x >> 8, mt = lw & 1, ks = lw >> 1;
    float *pw = part + ((hg * 4 + ks) * 32 + mt * 16 + g) * PS2 + 2 * c;
#pragma unroll
    for (int np = 0; np < 2; np++) {
      float sacc0[4] = {0.f, 0.f, 0.f, 0.f}, sacc1[4] = {0.f, 0.f, 0.f, 0.f};
      const int mi = (threadIdx.x & 31) >> 3, lr = threadIdx.x & 7;
      const int r = np * 16 + (mi >> 1) * 8 + lr;
#pragma unroll
      for (int kk = 0; kk < 8; kk++) {
        uint32_t b[4];
        int ch = ks * 16 + kk * 2 + (mi & 1);
        ldsm4(b, R + r * 512 + ((ch ^ (r & 7)) << 3));
        mma_bf16(sacc0, qa[kk], b[0], b[1]);
        mma_bf16(sacc1, qa[kk], b[2], b[3]);
      }
      pw[(2 * np) * 8] = sacc0[0]; pw[(2 * np) * 8 + 1] = sacc0[1];
      pw[8 * PS2 + (2 * np) * 8] = sacc0[2]; pw[8 * PS2 + (2 * np) * 8 + 1] = sacc0[3];
      pw[(2 * np + 1) * 8] = sacc1[0]; pw[(2 * np + 1) * 8 + 1] = sacc1[1];
      pw[8 * PS2 + (2 * np + 1) * 8] = sacc1[2]; pw[8 * PS2 + (2 * np + 1) * 8 + 1] = sacc1[3];
    }
    __syncthreads();

    {
      const int sh = threadIdx.x >> 3, sj = threadIdx.x & 7, hhg = sh >> 5, lsh = sh & 31;
      float sv[RPT], mx = -INFINITY;
#pragma unroll
      for (int k = 0; k < RPT; k++) {
        float s = 0.f;
#pragma unroll
        for (int z = 0; z < 4; z++) s += part[((hhg * 4 + z) * 32 + lsh) * PS2 + sj * RPT + k];
        sv[k] = it * NT + sj * RPT + k < nv ? s * scale : -INFINITY;
        mx = fmaxf(mx, sv[k]);
      }
#pragma unroll
      for (int d = 1; d < 8; d <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, d));
      const float m_old = lsum[sh];
      const float mn = fmaxf(m_old, mx), cr = expf(m_old - mn);
      float ps = 0.f;
#pragma unroll
      for (int k = 0; k < RPT; k++) {
        float pf = expf(sv[k] - mn);
        __nv_bfloat16 p = __float2bfloat16(pf);
        ps += __bfloat162float(p);
        pb[sh * PP + sj * RPT + k] = p;
      }
#pragma unroll
      for (int d = 1; d < 8; d <<= 1) ps += __shfl_xor_sync(0xffffffff, ps, d);
      l_run = l_run * cr + ps;
      if (sj == 0) { corr[sh] = cr; lsum[sh] = mn; }
    }
    __syncthreads();

    const int hb = (threadIdx.x >> 8) * 32;
#pragma unroll
    for (int a = 0; a < 2; a++) {
      float c0 = corr[hb + a * 16 + g], c1 = corr[hb + a * 16 + g + 8];
#pragma unroll
      for (int b = 0; b < 8; b++) oacc[a][b][0] *= c0, oacc[a][b][1] *= c0, oacc[a][b][2] *= c1, oacc[a][b][3] *= c1;
    }
#pragma unroll
    for (int kk = 0; kk < 2; kk++) {
      uint32_t pa0[4], pa1[4];
      const int mi = (threadIdx.x & 31) >> 3, lr = threadIdx.x & 7;
      ldsm4(pa0, pb + (hb + (mi & 1) * 8 + lr) * PP + kk * 16 + (mi >> 1) * 8);
      ldsm4(pa1, pb + (hb + 16 + (mi & 1) * 8 + lr) * PP + kk * 16 + (mi >> 1) * 8);
#pragma unroll
      for (int np = 0; np < 4; np++) {
        uint32_t b[4];
        int r = kk * 16 + (mi & 1) * 8 + lr, ch = lw * 8 + np * 2 + (mi >> 1);
        ldsm4t(b, R + r * 512 + ((ch ^ (r & 7)) << 3));
        mma_bf16(oacc[0][2 * np], pa0, b[0], b[1]);
        mma_bf16(oacc[0][2 * np + 1], pa0, b[2], b[3]);
        mma_bf16(oacc[1][2 * np], pa1, b[0], b[1]);
        mma_bf16(oacc[1][2 * np + 1], pa1, b[2], b[3]);
      }
    }
    __syncthreads();
  }
  if ((threadIdx.x & 7) == 0) lsum[threadIdx.x >> 3] = l_run + expf(sinks[threadIdx.x >> 3] - lsum[threadIdx.x >> 3]);
  __syncthreads();
#pragma unroll
  for (int a = 0; a < 2; a++) {
    const int lw = (threadIdx.x >> 5) & 7, hb = (threadIdx.x >> 8) * 32;
    int h0 = hb + a * 16 + g;
    float l0 = lsum[h0], l1 = lsum[h0 + 8];
    float *o0 = o + ((size_t)t * H + h0) * 512 + lw * 64 + 2 * c, *o1 = o0 + 8 * 512;
#pragma unroll
    for (int b = 0; b < 8; b++) {
      *(float2 *)(o0 + b * 8) = make_float2(bf16r(oacc[a][b][0] / l0), bf16r(oacc[a][b][1] / l0));
      *(float2 *)(o1 + b * 8) = make_float2(bf16r(oacc[a][b][2] / l1), bf16r(oacc[a][b][3] / l1));
    }
  }
#endif
}


// store a [hd] f32 vector into a bf16 cache row
extern "C" __global__ void store_bf16(const float *x, __nv_bfloat16 *dst, int n) {
  pdl_entry();
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = __float2bfloat16(x[i]);
}

// decode's new KV row in one launch (rmsnorm, rope, fake_fp8 and store_bf16 before): rmsnorm's code
// (block 1024, round off), RoPE on the last rd dims (rope's, one head, forward), fake FP8 per 32 (fake_fp8's), bf16
// into the window slot (store_bf16's), so the row is bit-identical. n <= 512. Grid 1, block 1024.
extern "C" __global__ void kv_finish(const float *x, const float *w, int n, float eps, const float *freqs, int rd, int pos0,
                                     __nv_bfloat16 *dst) {
  pdl_entry();
  __shared__ float sh[32];
  __shared__ float v[512];
  float s = 0.f;
  for (int i = threadIdx.x; i < n; i += blockDim.x) s += x[i] * x[i];
  s = block_sum(s, sh);
  float r = rsqrtf(s / n + eps);
  for (int i = threadIdx.x; i < n; i += blockDim.x) v[i] = w[i] * (x[i] * r);
  __syncthreads();
  float pos = (float)pos0;
  for (int p = threadIdx.x; p < rd / 2; p += blockDim.x) {
    float ang = pos * freqs[p];
    float sn, cs;
    sincosf(ang, &sn, &cs);
    float *q = v + n - rd + 2 * p;
    float a = q[0], b = q[1];
    q[0] = a * cs - b * sn;
    q[1] = a * sn + b * cs;
  }
  __syncthreads();
  int b = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (b * 32 >= n) return;
  float y = v[b * 32 + lane];
  float amax = fmaxf(warp_max(fabsf(y)), 1e-4f);
  float sc = pow2_ceil(amax / 448.f);
  dst[b * 32 + lane] = __float2bfloat16(e4m3_round(fminf(fmaxf(y / sc, -448.f), 448.f)) * sc);
}

// rope then fake_fp8 on heads x hd values in one launch (the attention output before o_a): one warp per
// 32 values; in a head's last rd dims (whole warps: hd - rd and rd multiples of 32) lane pairs (2i, 2i+1) are rope's
// pairs, each lane computing its own output from both. The same arithmetic as rope + fake_fp8. Grid ceil(n/256).
extern "C" __global__ void rope_fp8(float *x, const float *freqs, int heads, int hd, int rd, int pos0, int inverse) {
  pdl_entry();
  int b = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (b * 32 >= heads * hd) return;
  int e = b * 32 + lane, j = e % hd;
  float v = x[e];
  if (j >= hd - rd) {
    float ang = (float)pos0 * freqs[(j - (hd - rd)) / 2];
    float s, c;
    sincosf(ang, &s, &c);
    if (inverse) s = -s;
    float u = __shfl_xor_sync(0xffffffff, v, 1);
    float a = (lane & 1) ? u : v, bb = (lane & 1) ? v : u;
    v = (lane & 1) ? a * s + bb * c : a * c - bb * s;
  }
  float amax = fmaxf(warp_max(fabsf(v)), 1e-4f);
  float s8 = pow2_ceil(amax / 448.f);
  x[e] = e4m3_round(fminf(fmaxf(v / s8, -448.f), 448.f)) * s8;
}

// ---------------------------------------------------------------- indexer on int8 tensor cores
// The indexer's queries and keys are MXFP4-rounded (fake_fp4 block 32, power-of-two scale): every value is
// m * s with 2m in {0, +-1, +-2, +-3, +-4, +-6, +-8, +-12}. Re-deriving s' = pow2_ceil(max / 6) <= s from the rounded
// values gives exact int8 codes v / (s'/2) (|code| <= 12) and a power-of-two unit per 32-block, so a 32-wide
// int8 MMA reproduces each block's dot product exactly, and the fp32 sum of the four scaled block sums matches
// the (exact) fp32 dot products of the rounded values. The key cache holds only these codes + units
// (written from the rounded f32 keys as each row is stored); the bf16 key cache and the fp32 indexer_score are gone.

// One warp per 32-value block; x is [nblocks * 32], codes likewise, unit [nblocks].
extern "C" __global__ void mxfp4_codes_f32(const float *x, signed char *code, float *unit, int nblocks) {
  pdl_entry();
  int b = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (b >= nblocks) return;
  float v = x[(size_t)b * 32 + lane], a = fabsf(v);
  for (int o = 16; o; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, o));
  float u = pow2_ceil(fmaxf(a, 6.f * 1.1754944e-38f) / 6.f) * 0.5f;
  code[(size_t)b * 32 + lane] = (signed char)__float2int_rn(v / u);
  if (lane == 0) unit[b] = u;
}

// Indexer score with IH = 32 heads, ID = 128: score[t][s] = sum_h w[t][h] * relu(q[t][h] . k[s]), -inf at s >= n_vis[t].
// q: codes [T][32][128] + units [T][32][4]; k: codes [n][128] + units [n][4]. Grid (ceil(n / 64), ceil(T / (2 qp))),
// block 128: 4 warps = 2 queries x 2 head halves, 64 keys per block staged in shared memory.
// blist (T = 1 only): score only the keys of the candidate blocks of 8 listed there (keep_compact):
// compact entry p is key blist[p / 8] * 8 + p % 8, scored into score[p] for p < *ncomp (grid sized for the most
// entries; blocks past *ncomp return). Each key's score is the same arithmetic as in the dense row.
// qp: query pairs per block, one after the other over the same staged keys (prefill: one pair per block
// re-read every key from DRAM for each pair of query rows). A pair's scores are the same arithmetic; keys a pair
// cannot see (s >= its n_vis) are staged when another pair of the block sees them, but those scores are -inf either way.
extern "C" __global__ void __launch_bounds__(128) indexer_score_i8(const signed char *qc, const float *qu, const signed char *kc,
                                                                   const float *ku, const float *w, float *score,
                                                                   const int *n_vis, int n, int T, const int *blist, const int *ncomp,
                                                                   int qp) {
  pdl_entry();
  __shared__ __align__(16) signed char sk[64][144]; // 128 codes + 16 pad: conflict-free fragment loads
  __shared__ float sku[64][4];
  __shared__ float sd[2][32][65];
  const int s0 = blockIdx.x * 64, tb = blockIdx.y * 2 * qp, te = min(T, tb + 2 * qp);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
  int nv = 0;
  for (int t = tb; t < te; t++) nv = max(nv, n_vis[t]);
  // the row's length and its entry -> key map: dense (entry = key) or the candidate list
  const int nrow = blist ? *ncomp : n;
  if (blist && s0 >= nrow) return;
  if (!blist && s0 >= nv) {
    for (int t0 = tb; t0 < te; t0 += 2) {
      const int ql = tid >> 6, s = s0 + (tid & 63), t = t0 + ql;
      if (t < te && s < n) score[(size_t)t * n + s] = -INFINITY;
    }
    return;
  }
  for (int i = tid; i < 64 * 8; i += 128) {
    const int r = i >> 3, c = (i & 7) * 16, p = s0 + r, s = blist ? (p < nrow ? blist[p >> 3] * 8 + (p & 7) : nv) : p;
    int4 v = make_int4(0, 0, 0, 0);
    if (s < nv) v = *(const int4 *)(kc + (size_t)s * 128 + c);
    *(int4 *)&sk[r][c] = v;
  }
  for (int i = tid; i < 64 * 4; i += 128) {
    const int r = i >> 2, b = i & 3, p = s0 + r, s = blist ? (p < nrow ? blist[p >> 3] * 8 + (p & 7) : nv) : p;
    sku[r][b] = s < nv ? ku[(size_t)s * 4 + b] : 0.f;
  }
  __syncthreads();
  for (int t0 = tb; t0 < te; t0 += 2) {
    const int ql = warp >> 1, hb = (warp & 1) * 16, t = t0 + ql;
    if (t < te) {
      float acc[8][4];
#pragma unroll
      for (int j = 0; j < 8; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
      const size_t r0 = (size_t)t * 32 + hb + g, r1 = r0 + 8;
      const signed char *q0 = qc + r0 * 128, *q1 = qc + r1 * 128;
#pragma unroll
      for (int b = 0; b < 4; b++) {
        const unsigned a0 = *(const unsigned *)(q0 + b * 32 + t4 * 4), a1 = *(const unsigned *)(q1 + b * 32 + t4 * 4);
        const unsigned a2 = *(const unsigned *)(q0 + b * 32 + 16 + t4 * 4), a3 = *(const unsigned *)(q1 + b * 32 + 16 + t4 * 4);
        const float u0 = qu[r0 * 4 + b], u1 = qu[r1 * 4 + b];
#pragma unroll
        for (int j = 0; j < 8; j++) {
          const signed char *kr = &sk[j * 8 + g][b * 32 + t4 * 4];
          const unsigned b0 = *(const unsigned *)kr, b1 = *(const unsigned *)(kr + 16);
          int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
          asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                       : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
                       : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
          const int col = j * 8 + t4 * 2;
          const float k0 = sku[col][b], k1 = sku[col + 1][b];
          acc[j][0] += (float)c0 * (u0 * k0);
          acc[j][1] += (float)c1 * (u0 * k1);
          acc[j][2] += (float)c2 * (u1 * k0);
          acc[j][3] += (float)c3 * (u1 * k1);
        }
      }
#pragma unroll
      for (int j = 0; j < 8; j++) {
        const int col = j * 8 + t4 * 2;
        sd[ql][hb + g][col] = acc[j][0];
        sd[ql][hb + g][col + 1] = acc[j][1];
        sd[ql][hb + g + 8][col] = acc[j][2];
        sd[ql][hb + g + 8][col + 1] = acc[j][3];
      }
    }
    __syncthreads();
    {
      // with blist: entry p = s0 + sl of the compact row, its key s (past the row: not written)
      const int ql = tid >> 6, sl = tid & 63, t = t0 + ql, p = s0 + sl;
      const int s = blist ? (p < nrow ? blist[p >> 3] * 8 + (p & 7) : -1) : p;
      if (t < te && p < nrow && s >= 0) {
        float tot = -INFINITY;
        if (s < n_vis[t]) {
          // model.rs indexer()'s head order and expression: identical fp32 rounding
          tot = 0.f;
          const float *wt = w + (size_t)t * 32;
          for (int h = 0; h < 32; h++) tot += fmaxf(sd[ql][h][sl], 0.f) * wt[h];
        }
        score[(size_t)t * nrow + p] = tot;
      }
    }
    // the next pair writes sd again
    __syncthreads();
  }
}

// ---------------------------------------------------------------- compressor (ratio 2 pooling)
// kv_state/score_state: [ratio][hd] f32; writes pooled latent (bf16-rounded) into out. grid 1, block 512
extern "C" __global__ void compress_pool(const float *kv_state, const float *score_state, float *out, int ratio, int hd) {
  pdl_entry();
  for (int j = threadIdx.x; j < hd; j += blockDim.x) {
    float mx = -INFINITY;
    for (int s = 0; s < ratio; s++) mx = fmaxf(mx, score_state[s * hd + j]);
    float den = 0.f, num = 0.f;
    for (int s = 0; s < ratio; s++) {
      float e = expf(score_state[s * hd + j] - mx);
      den += e;
      num += kv_state[s * hd + j] * e;
    }
    out[j] = bf16r(num / den);
  }
}

// ---------------------------------------------------------------- router
// scores = sqrt(softplus(logit)); pick top-k of scores + bias; weights = score / sum * route_scale.
// logits: [T][E]. out_idx [T][k], out_w [T][k]. grid T, block 32 (E = 384 <= 512, k = 6; the lookahead asks k <= 32).
// each lane loads its (up to 16) logits, biases and bonuses before any math (the original loop's dependent
// loads cost ~9 us per call) and keeps its selection keys in registers; same arithmetic, scan order and tie rule as the
// shared-memory version, so the picks and weights are bit-identical. Prefill's routing keeps it; gpumodel.rs's
// launches use router_topk_block (router_topk_par / router_publish_par, one thread per expert, the same bits)
// unless LUMA_ROUTER_PAR=0.
__device__ __forceinline__ void router_topk_warp(int t, int lane, const float *logits, const float *bias, int *out_idx, float *out_w,
                                                 int E, int k, float route_scale, const float *sel_bonus, float *sc) {
  const float *lg = logits + (size_t)t * E;
  float lv[16], bv[16], sv[16], kr[16];
#pragma unroll
  for (int j = 0; j < 16; j++) {
    int e = lane + 32 * j;
    if (e < E) {
      lv[j] = lg[e];
      bv[j] = bias[e];
      sv[j] = sel_bonus ? sel_bonus[e] : 0.f;
    }
  }
#pragma unroll
  for (int j = 0; j < 16; j++) {
    int e = lane + 32 * j;
    kr[j] = -INFINITY;
    if (e < E) {
      float x = lv[j];
      float sp = x > 20.f ? x : log1pf(expf(x));
      float s = sqrtf(sp);
      // sel_bonus (optional, off by default): a selection-only nudge toward GPU-resident experts; weights stay exact
      float kk = s + bv[j] + sv[j];
      // a NaN hidden state must not become an out-of-range expert index downstream (lxe/dsx eaed194)
      if (isnan(kk)) kk = -INFINITY;
      if (isnan(s)) s = 0.f;
      sc[e] = s;
      kr[j] = kk;
    }
  }
  __syncwarp();
  float wsum = 0.f;
  int mine = 0;  // lane r keeps round r's pick
  for (int r = 0; r < k; r++) {
    float best = -INFINITY;
    int bi = 0x7fffffff;
#pragma unroll
    for (int j = 0; j < 16; j++) {
      int e = lane + 32 * j;
      if (e < E && (kr[j] > best || (kr[j] == best && e < bi))) { best = kr[j]; bi = e; }
    }
    for (int o = 16; o; o >>= 1) {
      float ob = __shfl_xor_sync(0xffffffff, best, o);
      int oi = __shfl_xor_sync(0xffffffff, bi, o);
      if (ob > best || (ob == best && oi < bi)) { best = ob; bi = oi; }
    }
    if (bi >= E) bi = r;  // every key -inf (NaN input): any valid expert, zero weight below
    if (lane == r) mine = bi;
    wsum += sc[bi];
    if ((bi & 31) == lane) {
#pragma unroll
      for (int j = 0; j < 16; j++)
        if (j == (bi >> 5)) kr[j] = -INFINITY;
    }
  }
  if (lane < k) {
    out_idx[t * k + lane] = mine;
    out_w[t * k + lane] = sc[mine] / (wsum + 1e-20f) * route_scale;
  }
}
extern "C" __global__ void router_topk(const float *logits, const float *bias, int *out_idx, float *out_w, int E, int k,
                                       float route_scale, const float *sel_bonus) {
  pdl_entry();
  __shared__ float sc[512];
  router_topk_warp(blockIdx.x, threadIdx.x, logits, bias, out_idx, out_w, E, k, route_scale, sel_bonus, sc);
}

// ---------------------------------------------------------------- SwiGLU
// gu: [T][2*inter] (gate | up), out h [T][inter] = bf16(silu(min(g,lim)) * clamp(u,-lim,lim) * w[t])
extern "C" __global__ void swiglu(const float *g, const float *u, int ldgu, const float *w, float *h, int inter, float lim) {
  pdl_entry();
  int t = blockIdx.y;
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= inter) return;
  float gv = fminf(g[(size_t)t * ldgu + i], lim);
  float uv = fminf(fmaxf(u[(size_t)t * ldgu + i], -lim), lim);
  float wt = w ? w[t] : 1.f;
  h[(size_t)t * inter + i] = bf16r(gv / (1.f + expf(-gv)) * uv * wt);
}

// y += x (n floats)
extern "C" __global__ void add_inplace(float *y, const float *x, int n) {
  pdl_entry();
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] += x[i];
}
extern "C" __global__ void add_bf16_inplace(float *y, const __nv_bfloat16 *x, int n) {
  pdl_entry();
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] += __bfloat162float(x[i]);
}

// [DS-P33] LUMA_PF_TAIL_DMA: fused add_inplace(a, g1) + round_bf16 + hc_post in one pass over VRAM (`a` is dead after
// hc_post so not written back). Bit-exact to add_inplace + round_bf16 + hc_post (`__fadd_rn` prevents FMA). grid T, block 256.
template <class H, class G>
__device__ __forceinline__ void moe_tail_body(H *h, const float *a, const G *g1, const float *mixes, int d, int round) {
  pdl_entry();
  const int t = blockIdx.x;
  const float *m = mixes + (size_t)t * 24;
  H *ht = h + (size_t)t * 4 * d;
  const float *at = a + (size_t)t * d;
  const G *gt = g1 ? g1 + (size_t)t * d : nullptr;
  for (int i = threadIdx.x; i < d; i += blockDim.x) {
    float xv = gt ? __fadd_rn(at[i], hv(gt[i])) : at[i];
    if (round) xv = bf16r(xv);
    float r0 = hv(ht[i]), r1 = hv(ht[d + i]), r2 = hv(ht[2 * d + i]), r3 = hv(ht[3 * d + i]);
#pragma unroll
    for (int k = 0; k < 4; k++)
      hset(ht[k * d + i], bf16r(m[4 + k] * xv + m[8 + k] * r0 + m[8 + 4 + k] * r1 + m[8 + 8 + k] * r2 + m[8 + 12 + k] * r3));
  }
}
extern "C" __global__ void moe_tail_fused(float *h, const float *a, const float *g1, const float *mixes, int d, int round) {
  moe_tail_body(h, a, g1, mixes, d, round);
}
extern "C" __global__ void moe_tail_fused_hb(__nv_bfloat16 *h, const float *a, const float *g1, const float *mixes, int d, int round) {
  moe_tail_body(h, a, g1, mixes, d, round);
}
// [DS-P39] LUMA_G1_OUT_BF16 (Class A): moe_tail_fused reading GPU1's partial sum as bf16 (halves GPU1 D2H and GPU0 H2D).
extern "C" __global__ void moe_tail_fused_bf16(float *h, const float *a, const __nv_bfloat16 *g1, const float *mixes, int d, int round) {
  moe_tail_body(h, a, g1, mixes, d, round);
}
extern "C" __global__ void moe_tail_fused_bf16_hb(__nv_bfloat16 *h, const float *a, const __nv_bfloat16 *g1, const float *mixes, int d, int round) {
  moe_tail_body(h, a, g1, mixes, d, round);
}

// [DS-P37] LUMA_PF_ATTN_FUSE: fused hc_pre(h, mixes, moff=0 -> x) + rmsnorm(x, w -> out, round=1) in one pass (d <= 6144).
// Bit-exact to hc_pre + rmsnorm (same 32-warp block_sum tree at block=1024, static unrolled register array).
template <class H>
__device__ __forceinline__ void hc_pre_rms_body(const H *h, const float *mixes, const float *w, float *out, int d, float eps) {
  pdl_entry();
  __shared__ float sh[32];
  const int t = blockIdx.x;
  const float *m = mixes + (size_t)t * 24;
  const H *ht = h + (size_t)t * 4 * d;
  float *o = out + (size_t)t * d;
  float xv[6];
  float s = 0.f;
#pragma unroll
  for (int e = 0; e < 6; e++) {
    const int i = threadIdx.x + e * 1024;
    if (i < d) {
      const float v = bf16r(m[0] * hv(ht[i]) + m[1] * hv(ht[d + i]) + m[2] * hv(ht[2 * d + i]) + m[3] * hv(ht[3 * d + i]));
      xv[e] = v;
      s += v * v;
    }
  }
  s = block_sum(s, sh);
  const float r = rsqrtf(s / (float)d + eps);
#pragma unroll
  for (int e = 0; e < 6; e++) {
    const int i = threadIdx.x + e * 1024;
    if (i < d) o[i] = bf16r(w[i] * (xv[e] * r));
  }
}
extern "C" __global__ void hc_pre_rms_rows(const float *h, const float *mixes, const float *w, float *out, int d, float eps) {
  hc_pre_rms_body(h, mixes, w, out, d, eps);
}
extern "C" __global__ void hc_pre_rms_rows_hb(const __nv_bfloat16 *h, const float *mixes, const float *w, float *out, int d, float eps) {
  hc_pre_rms_body(h, mixes, w, out, d, eps);
}

// What LUMA_ABLATE takes out of a projection s = v . y: all of it, or with a range [v[d], v[d + 1]] left alone what lies beyond
// its nearer end (0, 0: no range)
__device__ __forceinline__ float ablate_part(float s, const float *v, int d) { return s - fminf(fmaxf(s, v[d]), v[d + 1]); }

// [DS-P37] LUMA_PF_ATTN_FUSE: fused ablate_rows(ABL_ATTN, round=0) + hc_post(h, a, mix_a) + hc_pre(h, mix_a -> x) +
// rmsnorm(x, ffn_norm -> x_out, round=1) in one pass (d <= 6144). `a` is dead after hc_post so not written back.
// Bit-exact to the four separate launches (same block=1024 block_sum trees, static unrolled register arrays).
template <class H, class X>
__device__ __forceinline__ void attn_tail_body(H *h, const float *a, const float *mixes, const float *abl_v,
                                               const float *ffn_norm, X *x_out, int d, float eps) {
  pdl_entry();
  __shared__ float sh[32];
  const int t = blockIdx.x;
  const float *m = mixes + (size_t)t * 24;
  H *ht = h + (size_t)t * 4 * d;
  const float *at = a + (size_t)t * d;
  X *xt = x_out + (size_t)t * d;
  float av[6];
  if (abl_v) {
    float s = 0.f;
#pragma unroll
    for (int e = 0; e < 6; e++) {
      const int i = threadIdx.x + e * 1024;
      if (i < d) {
        const float v = at[i];
        av[e] = v;
        s += abl_v[i] * v;
      }
    }
    s = ablate_part(block_sum(s, sh), abl_v, d);
#pragma unroll
    for (int e = 0; e < 6; e++) {
      const int i = threadIdx.x + e * 1024;
      if (i < d) av[e] = av[e] - s * abl_v[i];
    }
  } else {
#pragma unroll
    for (int e = 0; e < 6; e++) {
      const int i = threadIdx.x + e * 1024;
      if (i < d) av[e] = at[i];
    }
  }
  float xv[6];
  float ss = 0.f;
#pragma unroll
  for (int e = 0; e < 6; e++) {
    const int i = threadIdx.x + e * 1024;
    if (i < d) {
      const float r0 = hv(ht[i]), r1 = hv(ht[d + i]), r2 = hv(ht[2 * d + i]), r3 = hv(ht[3 * d + i]);
      const float a_i = av[e];
      float hn[4];
#pragma unroll
      for (int k = 0; k < 4; k++) {
        hn[k] = bf16r(m[4 + k] * a_i + m[8 + k] * r0 + m[8 + 4 + k] * r1 + m[8 + 8 + k] * r2 + m[8 + 12 + k] * r3);
        hset(ht[k * d + i], hn[k]);
      }
      const float x_i = bf16r(m[0] * hn[0] + m[1] * hn[1] + m[2] * hn[2] + m[3] * hn[3]);
      xv[e] = x_i;
      ss += x_i * x_i;
    }
  }
  ss = block_sum(ss, sh);
  const float inv = rsqrtf(ss / (float)d + eps);
#pragma unroll
  for (int e = 0; e < 6; e++) {
    const int i = threadIdx.x + e * 1024;
    if (i < d) hset(xt[i], bf16r(ffn_norm[i] * (xv[e] * inv)));
  }
}
extern "C" __global__ void attn_tail_fused(float *h, const float *a, const float *mixes, const float *abl_v,
                                           const float *ffn_norm, float *x_out, int d, float eps) {
  attn_tail_body(h, a, mixes, abl_v, ffn_norm, x_out, d, eps);
}
extern "C" __global__ void attn_tail_fused_hb(__nv_bfloat16 *h, const float *a, const float *mixes, const float *abl_v,
                                              const float *ffn_norm, float *x_out, int d, float eps) {
  attn_tail_body(h, a, mixes, abl_v, ffn_norm, x_out, d, eps);
}
// both h and the FFN's input x as bf16 (PrefillBufs::narrow)
extern "C" __global__ void attn_tail_fused_xb(__nv_bfloat16 *h, const float *a, const float *mixes, const float *abl_v,
                                              const float *ffn_norm, __nv_bfloat16 *x_out, int d, float eps) {
  attn_tail_body(h, a, mixes, abl_v, ffn_norm, x_out, d, eps);
}

// y[rows[i]] += x[i] for the listed rows (the hybrid prefill's compact CPU sum into the pass's rows: the other rows'
// sum is zero); per element the add_inplace of before. grid (row count, ceil(d / 256)), block 256
extern "C" __global__ void add_rows(float *y, const float *x, const unsigned *rows, int d) {
  pdl_entry();
  const size_t i = blockIdx.x, r = rows[i];
  const int j = blockIdx.y * blockDim.x + threadIdx.x;
  if (j < d) y[r * d + j] += x[i * d + j];
}

// dst[i] = x[rows[i]] ([d] f32 rows): the hybrid prefill's CPU rows of x, gathered for one copy to the host.
// grid (row count, ceil(d / 256)), block 256
extern "C" __global__ void gather_rows(const float *x, const unsigned *rows, int d, float *dst) {
  pdl_entry();
  const size_t i = blockIdx.x, r = rows[i];
  const int j = blockIdx.y * blockDim.x + threadIdx.x;
  if (j < d) dst[i * d + j] = x[r * d + j];
}
// the same from bf16 rows
extern "C" __global__ void gather_rows_xb(const __nv_bfloat16 *x, const unsigned *rows, int d, float *dst) {
  pdl_entry();
  const size_t i = blockIdx.x, r = rows[i];
  const int j = blockIdx.y * blockDim.x + threadIdx.x;
  if (j < d) dst[i * d + j] = hv(x[r * d + j]);
}
// the same into bf16 rows, from f32 rows that hold bf16 values and from bf16 ones
extern "C" __global__ void gather_rows_b(const float *x, const unsigned *rows, int d, __nv_bfloat16 *dst) {
  pdl_entry();
  const size_t i = blockIdx.x, r = rows[i];
  const int j = blockIdx.y * blockDim.x + threadIdx.x;
  if (j < d) dst[i * d + j] = __float2bfloat16(x[r * d + j]);
}
extern "C" __global__ void gather_rows_xb_b(const __nv_bfloat16 *x, const unsigned *rows, int d, __nv_bfloat16 *dst) {
  pdl_entry();
  const size_t i = blockIdx.x, r = rows[i];
  const int j = blockIdx.y * blockDim.x + threadIdx.x;
  if (j < d) dst[i * d + j] = x[r * d + j];
}

// LUMA_ABLATE: directional ablation of a residual writer's output, y[t] -= (v . y[t]) v, v = sqrt(s) r
// (r the unit direction, s the strength): the same as the weight edit W - s r r^T W on every matrix writing y. v[d], v[d + 1]: the
// range of v . y left alone (ablate_part).
// round: bf16 result. grid T, block 1024, rows ldy floats apart
extern "C" __global__ void ablate_rows(float *y, const float *v, int d, int ldy, int round) {
  pdl_entry();
  __shared__ float sh[32];
  float *yt = y + (size_t)blockIdx.x * ldy;
  float s = 0.f;
  for (int i = threadIdx.x; i < d; i += blockDim.x) s += v[i] * yt[i];
  s = ablate_part(block_sum(s, sh), v, d);
  for (int i = threadIdx.x; i < d; i += blockDim.x) {
    float o = yt[i] - s * v[i];
    yt[i] = round ? bf16r(o) : o;
  }
}

// ---------------------------------------------------------------- engram gate (one token)
// h [hc][d] updated in place: h[k] = bf16(h[k] + sigmoid(signed_sqrt(dot_k)) * value), dot_k from key[k] (kv[0..hc*d]),
// value = kv[hc*d..]. qk: [hc][d]. grid hc, block 1024
extern "C" __global__ void engram_gate(float *h, const float *kv, const float *qk, int d, float eps) {
  pdl_entry();
  __shared__ float sh[32];
  int k = blockIdx.x;
  float *hk = h + (size_t)k * d;
  const float *key = kv + (size_t)k * d, *val = kv + (size_t)4 * d;
  float sh2 = 0.f, sk2 = 0.f, sd = 0.f;
  for (int i = threadIdx.x; i < d; i += blockDim.x) {
    sh2 += hk[i] * hk[i];
    sk2 += key[i] * key[i];
    sd += hk[i] * qk[k * d + i] * key[i];
  }
  sh2 = block_sum(sh2, sh);
  sk2 = block_sum(sk2, sh);
  sd = block_sum(sd, sh);
  float dt = sd * rsqrtf(sh2 / d + eps) * rsqrtf(sk2 / d + eps) * rsqrtf((float)d);
  float g = 1.f / (1.f + expf(-copysignf(sqrtf(fmaxf(fabsf(dt), 1e-6f)), dt)));
  for (int i = threadIdx.x; i < d; i += blockDim.x) hk[i] = bf16r(hk[i] + g * val[i]);
}

// y[i] = x[i] * s (indexer weights scale + bf16 rounding)
extern "C" __global__ void scale_bf16(float *x, int n, float s) {
  pdl_entry();
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) x[i] = bf16r(x[i] * s);
}

// ---------------------------------------------------------------- routed-expert GEMV (VRAM-resident experts)
// Same calling convention as gemv_q8_0: one warp per row, T <= 8 tokens, x f32 [T][ldx].

// Q2_0: 64 weights / 18 B: fp16 d, qs[16]; byte m holds weights 4m..4m+3, value (code - 1) * d
extern "C" __global__ void gemv_q2_0(const uint8_t *__restrict__ w, const float *__restrict__ x, float *__restrict__ y,
                                     int rows, int k, int T, int ldx, int ldy) {
  pdl_entry();
  int r = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (r >= rows) return;
  int nb = k / 64;
  const uint8_t *wr = w + (size_t)r * nb * 18;
  float acc[MAXT] = {0};
  for (int b = lane; b < nb; b += 32) {
    const uint8_t *blk = wr + b * 18;
    float d = ld_h(blk);
    float wv[64];
#pragma unroll
    for (int m = 0; m < 16; m++) {
      uint8_t q = blk[2 + m];
#pragma unroll
      for (int j = 0; j < 4; j++) wv[4 * m + j] = (float)(((q >> (2 * j)) & 3) - 1);
    }
    for (int t = 0; t < T; t++) {
      const float4 *xp = (const float4 *)(x + (size_t)t * ldx + b * 64);
      float s = 0.f;
#pragma unroll
      for (int j = 0; j < 16; j++) {
        float4 v = xp[j];
        s += wv[4 * j] * v.x + wv[4 * j + 1] * v.y + wv[4 * j + 2] * v.z + wv[4 * j + 3] * v.w;
      }
      acc[t] += d * s;
    }
  }
  for (int t = 0; t < T; t++) {
    float s = warp_sum(acc[t]);
    if (lane == 0) y[(size_t)t * ldy + r] = s;
  }
}

__device__ __forceinline__ float trit(uint32_t q, uint32_t p3) { return (float)((((q * p3) & 0xFF) * 3) >> 8) - 1.f; }

// PTQ1_0: 128 weights / 28 B (see formats.rs)
extern "C" __global__ void gemv_ptq1_0(const uint8_t *__restrict__ w, const float *__restrict__ x, float *__restrict__ y,
                                       int rows, int k, int T, int ldx, int ldy) {
  pdl_entry();
  int r = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (r >= rows) return;
  int nb = k / 128;
  const uint8_t *wr = w + (size_t)r * nb * 28;
  const uint32_t p3[5] = {1, 3, 9, 27, 81};
  float acc[MAXT] = {0};
  for (int b = lane; b < nb; b += 32) {
    const uint8_t *blk = wr + b * 28;
    float d = ld_h(blk + 26);
    float wv[128];
#pragma unroll
    for (int m = 0; m < 16; m++)
#pragma unroll
      for (int n = 0; n < 5; n++) wv[m + 16 * n] = trit(blk[m], p3[n]);
#pragma unroll
    for (int m = 0; m < 8; m++)
#pragma unroll
      for (int n = 0; n < 5; n++) wv[80 + m + 8 * n] = trit(blk[16 + m], p3[n]);
#pragma unroll
    for (int h = 0; h < 2; h++)
#pragma unroll
      for (int n = 0; n < 4; n++) wv[120 + h + 2 * n] = trit(blk[24 + h], p3[n]);
    for (int t = 0; t < T; t++) {
      const float4 *xp = (const float4 *)(x + (size_t)t * ldx + b * 128);
      float s = 0.f;
#pragma unroll
      for (int j = 0; j < 32; j++) {
        float4 v = xp[j];
        s += wv[4 * j] * v.x + wv[4 * j + 1] * v.y + wv[4 * j + 2] * v.z + wv[4 * j + 3] * v.w;
      }
      acc[t] += d * s;
    }
  }
  for (int t = 0; t < T; t++) {
    float s = warp_sum(acc[t]);
    if (lane == 0) y[(size_t)t * ldy + r] = s;
  }
}

// Q3_K: ggml block_q3_K, 256 weights / 110 B: hmask[32] qs[64] scales[12] d(fp16). Each lane takes a 16-weight
// sub-block (16 per block), so a warp covers 2 blocks per step.
extern "C" __global__ void gemv_q3_k(const uint8_t *__restrict__ w, const float *__restrict__ x, float *__restrict__ y,
                                     int rows, int k, int T, int ldx, int ldy) {
  pdl_entry();
  int r = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (r >= rows) return;
  int nb = k / 256;
  const uint8_t *wr = w + (size_t)r * nb * 110;
  float acc[MAXT] = {0};
  for (int sb = lane; sb < nb * 16; sb += 32) {
    int b = sb >> 4, s16 = sb & 15;
    const uint8_t *blk = wr + b * 110;
    const uint8_t *hm = blk, *qs = blk + 32, *raw = blk + 96;
    float d = ld_h(blk + 108);
    int i4 = s16 & 3, grp = s16 >> 2;  // scale index s16: s[0..4], s[4..8], s[8..12], s[12..16]
    int a = raw[i4], c = raw[4 + i4], tmp = raw[8 + i4];
    int sc;
    if (grp == 0) sc = (a & 15) | ((tmp & 3) << 4);
    else if (grp == 1) sc = (c & 15) | (((tmp >> 2) & 3) << 4);
    else if (grp == 2) sc = (a >> 4) | (((tmp >> 4) & 3) << 4);
    else sc = (c >> 4) | (((tmp >> 6) & 3) << 4);
    float dl = d * (float)(sc - 32);
    // element e = 16*s16 + i, e = 128h + 32j + l
    float wv[16];
#pragma unroll
    for (int i = 0; i < 16; i++) {
      int e = 16 * s16 + i;
      int h = e >> 7, j = (e >> 5) & 3, l = e & 31;
      int low = (qs[32 * h + l] >> (2 * j)) & 3;
      int hb = (hm[l] >> (4 * h + j)) & 1;
      wv[i] = (float)(low - (hb ? 0 : 4));
    }
    for (int t = 0; t < T; t++) {
      const float4 *xp = (const float4 *)(x + (size_t)t * ldx + b * 256 + 16 * s16);
      float s = 0.f;
#pragma unroll
      for (int j = 0; j < 4; j++) {
        float4 v = xp[j];
        s += wv[4 * j] * v.x + wv[4 * j + 1] * v.y + wv[4 * j + 2] * v.z + wv[4 * j + 3] * v.w;
      }
      acc[t] += dl * s;
    }
  }
  for (int t = 0; t < T; t++) {
    float s = warp_sum(acc[t]);
    if (lane == 0) y[(size_t)t * ldy + r] = s;
  }
}

// ggml get_scale_min_k4: Q5_K's 6-bit (scale, min) of 32-weight sub-block j from its 12 scale bytes
__device__ __forceinline__ void q5k_scale_min(const uint8_t *s, int j, int &sc, int &m) {
  if (j < 4) { sc = s[j] & 63; m = s[j + 4] & 63; }
  else { sc = (s[j + 4] & 15) | ((s[j - 4] >> 6) << 4); m = (s[j + 4] >> 4) | ((s[j] >> 6) << 4); }
}

// Q5_K: ggml block_q5_K, 256 weights / 176 B: d, dmin (fp16), scales[12], qh[32], qs[128]; weight
// d sc q - dmin m with q = qs nibble (sub-block s: byte 32 (s / 2) + l, high nibble for odd s) | qh[l] bit s << 4.
// Each lane takes a 32-weight sub-block (8 per block): sum (d sc q - dmin m) x = d sc (q . x) - dmin m (sum x).
// 16-byte loads: qs and qh start at 16-byte offsets of the 176-byte block.
extern "C" __global__ void gemv_q5_k(const uint8_t *__restrict__ w, const float *__restrict__ x, float *__restrict__ y,
                                     int rows, int k, int T, int ldx, int ldy) {
  pdl_entry();
  int r = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (r >= rows) return;
  int nb = k / 256;
  const uint8_t *wr = w + (size_t)r * nb * 176;
  float acc[MAXT] = {0};
  for (int sb = lane; sb < nb * 8; sb += 32) {
    int b = sb >> 3, s = sb & 7;
    const uint8_t *blk = wr + b * 176;
    int sc, m;
    q5k_scale_min(blk + 4, s, sc, m);
    const float dl = ld_h(blk) * (float)sc, ml = ld_h(blk + 2) * (float)m;
    __align__(16) uint8_t qs[32], qh[32];
    *(uint4 *)qs = *(const uint4 *)(blk + 48 + 32 * (s >> 1));
    *(uint4 *)(qs + 16) = *(const uint4 *)(blk + 64 + 32 * (s >> 1));
    *(uint4 *)qh = *(const uint4 *)(blk + 16);
    *(uint4 *)(qh + 16) = *(const uint4 *)(blk + 32);
    float wv[32];
#pragma unroll
    for (int l = 0; l < 32; l++) wv[l] = (float)(((qs[l] >> (4 * (s & 1))) & 15) | (((qh[l] >> s) & 1) << 4));
    for (int t = 0; t < T; t++) {
      const float4 *xp = (const float4 *)(x + (size_t)t * ldx + b * 256 + 32 * s);
      float sq = 0.f, sx = 0.f;
#pragma unroll
      for (int j = 0; j < 8; j++) {
        float4 v = xp[j];
        sq += wv[4 * j] * v.x + wv[4 * j + 1] * v.y + wv[4 * j + 2] * v.z + wv[4 * j + 3] * v.w;
        sx += v.x + v.y + v.z + v.w;
      }
      acc[t] += dl * sq - ml * sx;
    }
  }
  for (int t = 0; t < T; t++) {
    float v = warp_sum(acc[t]);
    if (lane == 0) y[(size_t)t * ldy + r] = v;
  }
}

// FP8 E4M3 weights with an E8M0 scale per 32x32 block (DeepSeek checkpoint). scale: [rows/32][k/32]
__device__ __forceinline__ float e4m3_to_f32(uint8_t b) {
  int e = (b >> 3) & 15, m = b & 7;
  float v = e ? ldexpf(1.f + m * 0.125f, e - 7) : ldexpf((float)m, -9);
  return (b & 0x80) ? -v : v;
}
extern "C" __global__ void gemv_fp8b32(const uint8_t *__restrict__ w, const float *__restrict__ x, float *__restrict__ y,
                                       int rows, int k, int T, int ldx, int ldy, const uint8_t *__restrict__ scale) {
  pdl_entry();
  int r = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (r >= rows) return;
  int nb = k / 32;
  const uint8_t *wr = w + (size_t)r * k;
  const uint8_t *sr = scale + (size_t)(r / 32) * nb;
  float acc[MAXT] = {0};
  for (int b = lane; b < nb; b += 32) {
    float d = __uint_as_float((uint32_t)sr[b] << 23);
    float wv[32];
    uint4 a0 = *(const uint4 *)(wr + b * 32), a1 = *(const uint4 *)(wr + b * 32 + 16);
    const uint8_t *p0 = (const uint8_t *)&a0, *p1 = (const uint8_t *)&a1;
#pragma unroll
    for (int j = 0; j < 16; j++) { wv[j] = e4m3_to_f32(p0[j]); wv[16 + j] = e4m3_to_f32(p1[j]); }
    for (int t = 0; t < T; t++) {
      const float4 *xp = (const float4 *)(x + (size_t)t * ldx + b * 32);
      float s = 0.f;
#pragma unroll
      for (int j = 0; j < 8; j++) {
        float4 v = xp[j];
        s += wv[4 * j] * v.x + wv[4 * j + 1] * v.y + wv[4 * j + 2] * v.z + wv[4 * j + 3] * v.w;
      }
      acc[t] += d * s;
    }
  }
  for (int t = 0; t < T; t++) {
    float s = warp_sum(acc[t]);
    if (lane == 0) y[(size_t)t * ldy + r] = s;
  }
}

// [from lxe/dsx 75581c5] gemv_f16's exact arithmetic on FP8 + 32x32 E8M0 weights: each e4m3 x 2^s is
// exactly the f16 value it came from (numerics::f16_to_fp8b32), and the lane / column order, the 8-product expression
// and the warp sum are gemv_f16_body's, so the output is bit-identical to gemv_f16 on the F16 copy at half the bytes
// (the Engram projections, converted at upload). e4m3 bits shifted into f16 (sign to bit 15, exponent + mantissa to
// bits 7..14) are the value times 2^-8, subnormals included; the 2^8 goes into the block scale (bytes <= 246).
__device__ __forceinline__ void gemv_fp8b32_o_body(const uint8_t *__restrict__ w, const float *__restrict__ x, float *__restrict__ y,
                                                   int rows, int k, int T, int ldx, int ldy, const uint8_t *__restrict__ scale) {
  int r = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (r >= rows) return;
  const uint8_t *wr = w + (size_t)r * k;
  const uint8_t *sr = scale + (size_t)(r / 32) * (k / 32);
  float acc[MAXT] = {0};
  for (int i = lane * 8; i < k; i += 256) {
    uint2 raw = *(const uint2 *)(wr + i);
    const float d = __uint_as_float(((uint32_t)sr[i / 32] + 8) << 23);
    const uint32_t u[2] = {raw.x, raw.y};
    float wf[8];
#pragma unroll
    for (int j = 0; j < 2; j++) {
#pragma unroll
      for (int h = 0; h < 2; h++) {
        uint32_t xx = __byte_perm(u[j], 0, h ? 0x4342 : 0x4140);
        uint32_t f = ((xx & 0x00800080u) << 8) | ((xx & 0x007F007Fu) << 7);
        float2 v = __half22float2(*(const __half2 *)&f);
        wf[4 * j + 2 * h] = v.x * d;
        wf[4 * j + 2 * h + 1] = v.y * d;
      }
    }
    for (int t = 0; t < T; t++) {
      const float4 *xp = (const float4 *)(x + (size_t)t * ldx + i);
      float4 a = xp[0], b = xp[1];
      acc[t] += wf[0] * a.x + wf[1] * a.y + wf[2] * a.z + wf[3] * a.w + wf[4] * b.x + wf[5] * b.y + wf[6] * b.z + wf[7] * b.w;
    }
  }
  for (int t = 0; t < T; t++) {
    float s = warp_sum(acc[t]);
    if (lane == 0) y[(size_t)t * ldy + r] = s;
  }
}
extern "C" __global__ void gemv_fp8b32_o(const uint8_t *__restrict__ w, const float *__restrict__ x, float *__restrict__ y,
                                         int rows, int k, int T, int ldx, int ldy, const uint8_t *__restrict__ scale) {
  pdl_entry();
  gemv_fp8b32_o_body(w, x, y, rows, k, T, ldx, ldy, scale);
}
// one token (decode): T a literal 1, as gemv_f16_1 (T / ldx / ldy ignored; the launch passes gemv_rows_on's list)
extern "C" __global__ void gemv_fp8b32_o1(const uint8_t *__restrict__ w, const float *__restrict__ x, float *__restrict__ y,
                                          int rows, int k, int T, int ldx, int ldy, const uint8_t *__restrict__ scale) {
  pdl_entry();
  gemv_fp8b32_o_body(w, x, y, rows, k, 1, k, rows, scale);
}

extern "C" __global__ void gemv_bf16(const __nv_bfloat16 *__restrict__ w, const float *__restrict__ x, float *__restrict__ y,
                                     int rows, int k, int T, int ldx, int ldy) {
  pdl_entry();
  int r = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (r >= rows) return;
  const __nv_bfloat16 *wr = w + (size_t)r * k;
  float acc[MAXT] = {0};
  for (int i = lane * 8; i < k; i += 256) {
    uint4 raw = *(const uint4 *)(wr + i);
    const __nv_bfloat16 *h = (const __nv_bfloat16 *)&raw;
    float wf[8];
#pragma unroll
    for (int j = 0; j < 8; j++) wf[j] = __bfloat162float(h[j]);
    for (int t = 0; t < T; t++) {
      const float4 *xp = (const float4 *)(x + (size_t)t * ldx + i);
      float4 a = xp[0], b = xp[1];
      acc[t] += wf[0] * a.x + wf[1] * a.y + wf[2] * a.z + wf[3] * a.w + wf[4] * b.x + wf[5] * b.y + wf[6] * b.z + wf[7] * b.w;
    }
  }
  for (int t = 0; t < T; t++) {
    float s = warp_sum(acc[t]);
    if (lane == 0) y[(size_t)t * ldy + r] = s;
  }
}

// dst = fake_fp8(src) (n multiple of 32), for FP8-checkpoint linears whose input DeepSeek quantizes first
extern "C" __global__ void fake_fp8_copy(const float *src, float *dst, int n) {
  pdl_entry();
  int b = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (b * 32 >= n) return;
  float v = src[b * 32 + lane];
  float amax = fmaxf(warp_max(fabsf(v)), 1e-4f);
  float s = pow2_ceil(amax / 448.f);
  dst[b * 32 + lane] = e4m3_round(fminf(fmaxf(v / s, -448.f), 448.f)) * s;
}

// zero-copy handshake: publish `v` at `flag` (mapped host memory) after this kernel's prior writes are visible
extern "C" __global__ void signal_host(volatile uint32_t *flag, uint32_t v) {
  pdl_entry();
  __threadfence_system();
  *flag = v;
}

#include "topk.cuh"

// h = bf16(silu(min(g,lim)) * clamp(u,-lim,lim) * w), one token, scalar routing weight
extern "C" __global__ void swiglu_s(const float *g, const float *u, float *h, int inter, float lim, float w) {
  pdl_entry();
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= inter) return;
  float gv = fminf(g[i], lim), uv = fminf(fmaxf(u[i], -lim), lim);
  h[i] = bf16r(gv / (1.f + expf(-gv)) * uv * w);
}
#include "moe.cuh"
#include "expert_fast.cuh"
#include "t16.cuh"  // dsx's T16 experts: decode GEMVs, prefill dequant / Hadamards, repack
#include "pf_m1_i8.cuh"  // LUMA_PF_M1_I8: prefill's EXL3 products on the int8 tensor cores
#include "qwen_attn.cuh"  // [qwen4exp] full-attention layers + QSA indexer
#include "qwen_gdn.cuh"  // [qwen4exp] gated delta net layers: conv, decode step, prefill scans, gated norm
#include "qwen_mtp.cuh"  // the qwen4exp MTP draft layer (qwen_mtp.rs)
#include "qwen_spec.cuh"  // greedy / sampled token picks for speculative decoding (qwen/spec.rs)

// ---------------------------------------------------------------- cross-device expert handoff (mapped host memory)
// xch layout (bytes): route_flag @0, cpu_flag @64, gpu1_flag @128, ntok @192, sel[8][8] i32 @256, wts[8][8] f32 @512,
// x[T][dim] f32 @1024, y_cpu[T][dim] @1024 + 32*dim, y_gpu1[T][dim] @1024 + 64*dim (room for T <= 8)
#define XCH_T 192
#define XCH_SEL 256
#define XCH_WTS 512
#define XCH_X 1024
// expert GPUs past GPU1 (handoff.rs MORE): GPU 2 + j's flag at XCH_MORE + 64 j, its sums [T][dim] f32 at XCH_MORE + 256 + 32 dim j
#define XCH_MORE ((1 << 20) + 4096)

// the sums of the `n` - 1 expert GPUs past GPU1 (n = 2, 3) for value i of [T][dim]: both read before they are added
__device__ __forceinline__ float more_sums(const uint8_t *xch, int dim, int n, size_t i) {
  const volatile float *y = (const volatile float *)(xch + XCH_MORE + 256);
  const float a = y[i], b = n > 2 ? y[i + 8 * (size_t)dim] : 0.f;
  return a + b;
}

// copy this layer's picks and expert inputs (T tokens, k picks each) to mapped host memory, then route_flag = seq.
// grid 1, block 1024
extern "C" __global__ void publish_route(const int *sel, const float *wts, int k, const float *x, int dim, uint8_t *xch,
                                         uint32_t seq, int T) {
  pdl_entry();
  int *hs = (int *)(xch + XCH_SEL);
  float *hw = (float *)(xch + XCH_WTS), *hx = (float *)(xch + XCH_X);
  for (int i = threadIdx.x; i < T * dim; i += blockDim.x) hx[i] = x[i];
  if (threadIdx.x < T * k) {
    hs[threadIdx.x] = sel[threadIdx.x];
    hw[threadIdx.x] = wts[threadIdx.x];
  }
  if (threadIdx.x == 0) *(volatile int *)(xch + XCH_T) = T;
  __syncthreads();
  if (threadIdx.x == 0) {
    unsigned long long now;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
    *(volatile unsigned long long *)(xch + 8) = now;  // handoff timing (LUMA_HANDOFF_TS readers)
    __threadfence_system();
    *(volatile uint32_t *)xch = seq;
  }
}

// one token: router_topk (warp 0, block 0) and publish_route in one launch, the other warps copying x to
// the exchange meanwhile; the picks, weights and exchange contents are the two kernels'. Grid 1, block 1024.
// `tword`: the token-count word (1, or 1 | handoff::NTOK_DEFER for a LUMA_DEFER pass).
extern "C" __global__ void router_publish(const float *logits, const float *bias, int *sel, float *wts, int E, int k,
                                          float route_scale, const float *sel_bonus, const float *x, int dim, uint8_t *xch,
                                          uint32_t seq, int tword) {
  pdl_entry();
  __shared__ float sc[512];
  int *hs = (int *)(xch + XCH_SEL);
  float *hw = (float *)(xch + XCH_WTS), *hx = (float *)(xch + XCH_X);
  if (threadIdx.x < 32) router_topk_warp(0, threadIdx.x, logits, bias, sel, wts, E, k, route_scale, sel_bonus, sc);
  else
    for (int i = threadIdx.x - 32; i < dim; i += blockDim.x - 32) hx[i] = x[i];
  __syncthreads();
  if (threadIdx.x < k) {
    hs[threadIdx.x] = sel[threadIdx.x];
    hw[threadIdx.x] = wts[threadIdx.x];
  }
  if (threadIdx.x == 0) *(volatile int *)(xch + XCH_T) = tword;
  __syncthreads();
  if (threadIdx.x == 0) {
    unsigned long long now;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
    *(volatile unsigned long long *)(xch + 8) = now;  // handoff timing (LUMA_HANDOFF_TS readers)
    __threadfence_system();
    *(volatile uint32_t *)xch = seq;
  }
}

// LUMA_ROUTER_PAR (default; =0 restores router_topk / router_publish): router_topk_warp's picks and weights, bit for
// bit, with one thread per expert instead of 16 per lane. Threads [0, nthr) of the block take part, nthr = E rounded
// up to 32 (E <= 512, k <= 32); thread e evaluates router_topk_warp's score and key expressions for expert e (same
// operations, same order, same NaN rules). Each round picks the maximum of (tk_key desc, index asc): tk_key preserves
// the float order of the non-NaN keys and maps -0 to +0's key, as the float compares tie them, so the pick is the one
// router_topk_warp's scan + butterfly makes. Per warp: __reduce_max_sync on the key, the lowest lane holding it
// (lane order = index order); then every warp reduces the warp winners the same way (lowest warp = lowest index).
// The pick's key becomes tk_key(-inf) and stays eligible, as kr = -INFINITY does (an all -inf row re-picks expert
// 0 every round). Padding threads' key 0 is below tk_key(-inf). Warp 0 adds wsum in round order and writes the
// weights with the same expression. One named barrier (1, nthr threads) per round: wk / wi alternate by round, so a
// warp's next write never meets a slower warp's read of the round before.
__device__ __forceinline__ void router_topk_block(int t, const float *logits, const float *bias, int *out_idx, float *out_w,
                                                  int E, int k, float route_scale, const float *sel_bonus, float *sc,
                                                  uint32_t (*wk)[16], int (*wi)[16]) {
  const int e = threadIdx.x, lane = e & 31, wid = e >> 5, nw = (E + 31) >> 5;
  const float *lg = logits + (size_t)t * E;
  uint32_t key = 0u;
  if (e < E) {
    float x = lg[e];
    float bv = bias[e];
    float sv = sel_bonus ? sel_bonus[e] : 0.f;
    float sp = x > 20.f ? x : log1pf(expf(x));
    float s = sqrtf(sp);
    float kk = s + bv + sv;
    if (isnan(kk)) kk = -INFINITY;
    if (isnan(s)) s = 0.f;
    sc[e] = s;
    key = tk_key(kk);
  }
  float wsum = 0.f;
  int mine = 0;  // warp 0's lane r keeps round r's pick
  for (int r = 0; r < k; r++) {
    const int b = r & 1;
    const uint32_t m = __reduce_max_sync(0xffffffffu, key);
    const unsigned bal = __ballot_sync(0xffffffffu, key == m);
    if (lane == 0) {
      wk[b][wid] = m;
      wi[b][wid] = (wid << 5) + __ffs(bal) - 1;
    }
    asm volatile("bar.sync 1, %0;" ::"r"(nw << 5) : "memory");
    const uint32_t ck = lane < nw ? wk[b][lane] : 0u;
    const uint32_t cm = __reduce_max_sync(0xffffffffu, ck);
    const unsigned cb = __ballot_sync(0xffffffffu, lane < nw && ck == cm);
    int bi = wi[b][__ffs(cb) - 1];
    if (bi >= E) bi = r;  // as router_topk_warp (unreachable for E >= 1)
    if (e == bi) key = TK_KEY_NEGINF;
    if (wid == 0) {
      if (lane == r) mine = bi;
      wsum += sc[bi];
    }
  }
  if (wid == 0 && lane < k) {
    out_idx[t * k + lane] = mine;
    out_w[t * k + lane] = sc[mine] / (wsum + 1e-20f) * route_scale;
  }
}
// router_topk's arguments and outputs; grid T, block E rounded up to 32 (384)
extern "C" __global__ void router_topk_par(const float *logits, const float *bias, int *out_idx, float *out_w, int E, int k,
                                           float route_scale, const float *sel_bonus) {
  pdl_entry();
  __shared__ float sc[512];
  __shared__ uint32_t wk[2][16];
  __shared__ int wi[2][16];
  if ((int)threadIdx.x < ((E + 31) & ~31))
    router_topk_block(blockIdx.x, logits, bias, out_idx, out_w, E, k, route_scale, sel_bonus, sc, wk, wi);
}
// router_publish with router_topk_block on threads [0, nthr), the rest copying x; the same picks, weights and
// exchange bytes. Grid 1, block 1024.
extern "C" __global__ void router_publish_par(const float *logits, const float *bias, int *sel, float *wts, int E, int k,
                                              float route_scale, const float *sel_bonus, const float *x, int dim, uint8_t *xch,
                                              uint32_t seq, int tword) {
  pdl_entry();
  __shared__ float sc[512];
  __shared__ uint32_t wk[2][16];
  __shared__ int wi[2][16];
  int *hs = (int *)(xch + XCH_SEL);
  float *hw = (float *)(xch + XCH_WTS), *hx = (float *)(xch + XCH_X);
  const int nthr = (E + 31) & ~31;
  if ((int)threadIdx.x < nthr) router_topk_block(0, logits, bias, sel, wts, E, k, route_scale, sel_bonus, sc, wk, wi);
  else
    for (int i = threadIdx.x - nthr; i < dim; i += blockDim.x - nthr) hx[i] = x[i];
  __syncthreads();
  if (threadIdx.x < k) {
    hs[threadIdx.x] = sel[threadIdx.x];
    hw[threadIdx.x] = wts[threadIdx.x];
  }
  if (threadIdx.x == 0) *(volatile int *)(xch + XCH_T) = tword;
  __syncthreads();
  if (threadIdx.x == 0) {
    unsigned long long now;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
    *(volatile unsigned long long *)(xch + 8) = now;  // handoff timing (LUMA_HANDOFF_TS readers)
    __threadfence_system();
    *(volatile uint32_t *)xch = seq;
  }
}

// lookahead: the next layer's predicted picks (k ids) into the exchange at XCH_PRED + 64, then the
// PRED flag (XCH_PRED) = seq: the CPU worker prefetches those experts while the GPU runs the next attention.
extern "C" __global__ void publish_pred(const int *ids, int k, uint8_t *xch, uint32_t seq) {
  pdl_entry();
  if (threadIdx.x < k) ((int *)(xch + 768 + 64))[threadIdx.x] = ids[threadIdx.x];
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence_system();
    *(volatile uint32_t *)(xch + 768) = seq;
  }
}

// LUMA_LANE (t16.cuh): the lane's flag (exchange offset `off`) = seq once its outputs are written (stream order)
extern "C" __global__ void lane_publish(uint8_t *xch, int off, uint32_t seq) {
  pdl_entry();
  __threadfence_system();
  *(volatile uint32_t *)(xch + off) = seq;
}

// a several-token pass's lookahead (gpumodel/pass.rs): `rows` predictions of `kr` ids each (best first) merged rank by
// rank (every row's best, then every row's second, ...) without repeats into `k` ids (-1 past the end), published as
// publish_pred does. One block of 32 (rows * kr <= 256).
extern "C" __global__ void publish_pred_rows(const int *ids, int rows, int kr, int k, uint8_t *xch, uint32_t seq) {
  pdl_entry();
  __shared__ int sid[8 * 32];
  __shared__ int m[48];
  for (int i = threadIdx.x; i < rows * kr && i < 8 * 32; i += blockDim.x) sid[i] = ids[i];
  __syncthreads();
  if (threadIdx.x != 0) return;
  int n = 0;
  for (int r = 0; r < kr && n < k && n < 48; r++)
    for (int t = 0; t < rows && n < k && n < 48; t++) {
      const int e = sid[t * kr + r];
      bool dup = false;
      for (int j = 0; j < n; j++) dup |= m[j] == e;
      if (!dup) m[n++] = e;
    }
  int *out = (int *)(xch + 768 + 64);
  for (int j = 0; j < k; j++) out[j] = j < n ? m[j] : -1;
  __threadfence_system();
  *(volatile uint32_t *)(xch + 768) = seq;
}

// Warp `row` of a block picks its row's k best keys: ky[row][e], e < E <= 512, 16 a lane, best first, the lower id among
// equal keys; a taken key counts as -inf. Returns the pick of rank `lane`; each(id) runs in every lane, best first.
template <class F>
__device__ __forceinline__ int warp_picks(const uint32_t *__restrict__ ky, int E, int k, F each) {
  const int lane = threadIdx.x & 31;
  uint32_t key[16];
#pragma unroll
  for (int q = 0; q < 16; q++) key[q] = 32 * q + lane < E ? ky[32 * q + lane] : 0u;
  int mine = 0;
  for (int rd = 0; rd < k; rd++) {
    uint32_t m[8];
#pragma unroll
    for (int q = 0; q < 8; q++) m[q] = max(key[2 * q], key[2 * q + 1]);
#pragma unroll
    for (int d = 4; d; d >>= 1)
#pragma unroll
      for (int q = 0; q < d; q++) m[q] = max(m[q], m[q + d]);
    const uint32_t best = __reduce_max_sync(0xffffffffu, m[0]);
    uint32_t id = 0xffffu;
#pragma unroll
    for (int q = 15; q >= 0; q--)
      if (key[q] == best) id = 32 * q + lane;
    const int bi = (int)__reduce_min_sync(0xffffffffu, id);
#pragma unroll
    for (int q = 0; q < 16; q++)
      if (32 * q + lane == bi) key[q] = TK_KEY_NEGINF;
    if (lane == rd) mine = bi;
    each(bi);
  }
  return mine;
}
// a router score's square root and selection key
__device__ __forceinline__ uint32_t route_key(float lv, float bias, float bonus, float *ss) {
  const float s = sqrtf(lv > 20.f ? lv : log1pf(expf(lv)));
  float kk = s + bias + bonus;
  if (isnan(kk)) kk = -INFINITY;
  *ss = isnan(s) ? 0.f : s;
  return tk_key(kk);
}

// The next layer's guesses of T rows (T <= 4, E <= 512; T kr <= 64): `logits += corr`, a warp a row picks its kr best at
// once, then the rows' picks merged rank by rank without repeats into k ids at XCH_PRED + 64 (-1 past the end) and the
// flag. The same ids in the same order as a row after the other. Grid 1, block E rounded up to 32, at least 128.
extern "C" __global__ void lookahead_pub_rows(const float *logits, const float *corr, const float *__restrict__ bias, int E,
                                          int kr, int k, const float *__restrict__ sel_bonus, uint8_t *xch, uint32_t seq, int T) {
  pdl_entry();
  __shared__ uint32_t ky[4][512];
  __shared__ int first[512];
  __shared__ int cand[64];
  __shared__ int n0;
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, nc = T * kr;
  for (int i = tid; i < T * E; i += blockDim.x) {
    const int row = i / E, e = i - row * E;
    float ss;
    ky[row][e] = route_key(corr ? logits[i] + corr[i] : logits[i], bias[e], sel_bonus ? sel_bonus[e] : 0.f, &ss);
  }
  for (int e = tid; e < E; e += blockDim.x) first[e] = nc;
  __syncthreads();
  if (w < T) {
    const int id = warp_picks(ky[w], E, kr, [](int) {});
    if (lane < kr) cand[lane * T + w] = id;
  }
  __syncthreads();
  if (tid < nc) atomicMin(&first[cand[tid]], tid);
  __syncthreads();
  if (w < 2) {
    // a candidate stays if no earlier one is the same id
    const bool keep = tid < nc && first[cand[tid]] == tid;
    const unsigned b = __ballot_sync(0xffffffffu, keep);
    if (tid == 0) n0 = __popc(b);
    asm volatile("bar.sync 1, 64;" ::: "memory");
    const int at = (w ? n0 : 0) + __popc(b & ((1u << lane) - 1u));
    int *out = (int *)(xch + 768 + 64);
    const int kept = __shfl_sync(0xffffffffu, at + (keep ? 1 : 0), 31);
    if (keep && at < k) out[at] = cand[tid];
    if (w == 1)
      for (int j = kept + lane; j < k; j += 32) out[j] = -1;
  }
  __syncthreads();
  if (tid == 0) {
    __threadfence_system();
    *(volatile uint32_t *)(xch + 768) = seq;
  }
}

// Copy this layer's staged rows to the ring after attention. Save overwritten slots from token 2
// onwards at this layer's stash offset for undo. Grid (T), block 128.
extern "C" __global__ void pass_ring_store(__nv_bfloat16 *win, __nv_bfloat16 *rows, int W, int hd, int p0, int stash) {
  pdl_entry();
  const int t = blockIdx.x;
  const __nv_bfloat16 *s = rows + (size_t)t * hd;
  __nv_bfloat16 *d = win + (size_t)((p0 + t) % W) * hd, *o = rows + (size_t)(stash + t) * hd;
  for (int i = threadIdx.x; i < hd; i += blockDim.x) {
    if (t >= 2) o[i] = d[i];
    d[i] = s[i];
  }
}
// the ring slots of the tokens from `from` (>= 2) on back as they were before the pass, in every layer's window buffer.
// Grid (T - from, layers), block 128.
extern "C" __global__ void pass_ring_undo(__nv_bfloat16 *const *wins, const __nv_bfloat16 *rows, int W, int hd, int p0, int stride, int from) {
  pdl_entry();
  const int t = from + blockIdx.x;
  __nv_bfloat16 *win = wins[blockIdx.y];
  const __nv_bfloat16 *o = rows + ((size_t)(blockIdx.y + 1) * stride + t) * hd;
  __nv_bfloat16 *d = win + (size_t)((p0 + t) % W) * hd;
  for (int i = threadIdx.x; i < hd; i += blockDim.x) d[i] = o[i];
}

// test helper: keep one thread busy for `ns` nanoseconds of GPU time
extern "C" __global__ void gpu_sleep(uint32_t ns) {
  pdl_entry();
  unsigned long long t0, t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
  do { asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); } while (t - t0 < ns);
}

// one thread spins on a u32 in mapped host memory until it is >= seq (LUMA_SPIN_WAIT: instead of cuStreamWaitValue32)
// diag (optional): [2] u64 += (globaltimer when seen - the CPU's store timestamp at flag + 8), count
extern "C" __global__ void spin_wait(const volatile uint32_t *flag, uint32_t seq, unsigned long long *diag) {
  pdl_entry();
  while (*flag < seq) __nanosleep(200);
  __threadfence_system();
  if (diag) {
    unsigned long long now;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
    diag[0] += now - *(const volatile unsigned long long *)((const volatile uint8_t *)flag + 8);
    diag[1] += 1;
  }
}

// GPU1's wait for the route (as spin_wait) and the only read of what it published: T rows' picks and weights
// ([picks] words at xch + XCH_SEL / XCH_WTS) and x (at xch + `x`, [T][n16] of 16 bytes) from mapped host memory into
// `out` (picks at 0, weights at 256, x at 512), for the kernels behind it. Grid (T), block 640: 2 x 16 bytes a
// thread at dim 5120.
extern "C" __global__ void route_fetch(const uint8_t *xch, uint32_t seq, int x, int n16, int picks, uint8_t *__restrict__ out) {
  pdl_entry();
  const int tid = threadIdx.x, t = blockIdx.x;
  if (tid == 0)
    while (*(const volatile uint32_t *)xch < seq) __nanosleep(200);
  __threadfence_system();
  __syncthreads();
  const size_t row = (size_t)t * n16;
  const uint4 *src = (const uint4 *)(xch + x) + row;
  uint4 *dst = (uint4 *)(out + 512) + row;
  for (int i = tid; i < n16; i += 2 * blockDim.x) {
    const int j = i + blockDim.x;
    const uint4 a = __ldcg(src + i);
    const uint4 b = j < n16 ? __ldcg(src + j) : make_uint4(0, 0, 0, 0);
    dst[i] = a;
    if (j < n16) dst[j] = b;
  }
  if (t == 0 && tid < picks) {
    const uint32_t a = __ldcg((const uint32_t *)(xch + XCH_SEL) + tid), b = __ldcg((const uint32_t *)(xch + XCH_WTS) + tid);
    ((uint32_t *)out)[tid] = a;
    ((uint32_t *)(out + 256))[tid] = b;
  }
}

// L2 prefetch of up to 8 device regions (16-byte aligned, sizes multiples of 16): block (x, y) covers
// region y's bytes [x * 256 KiB, + 256 KiB), 8 KiB per thread (32 threads), so a later kernel's weights come from L2
// instead of DRAM (the values read are the same). Grid (blocks of the largest region, regions).
extern "C" __global__ void l2_prefetch(const char *p0, uint32_t n0, const char *p1, uint32_t n1, const char *p2, uint32_t n2,
                                       const char *p3, uint32_t n3, const char *p4, uint32_t n4, const char *p5, uint32_t n5,
                                       const char *p6, uint32_t n6, const char *p7, uint32_t n7) {
  pdl_entry();
  const char *ps[8] = {p0, p1, p2, p3, p4, p5, p6, p7};
  const uint32_t ns[8] = {n0, n1, n2, n3, n4, n5, n6, n7};
  const char *p = ps[blockIdx.y];
  uint32_t n = ns[blockIdx.y], off = blockIdx.x * 262144u + threadIdx.x * 8192u;
  if (off >= n) return;
  uint32_t len = min(8192u, n - off);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(p + off), "r"(len) : "memory");
#else
  for (uint32_t i = 0; i < len; i += 128) asm volatile("prefetch.global.L2 [%0];" ::"l"(p + off + i));
#endif
}

// LUMA_L2PF_LD (gpumodel.rs l2_prefetch_attn): l2_prefetch's regions read with real loads instead of
// cp.async.bulk.prefetch.L2 hints, which the RTX 5090 mostly drops (a 12-80 MB region read back 200 us after the hints
// came at 1.6-1.9 TB/s, against 1.3-1.7 TB/s from DRAM and 3.3-4.7 TB/s after real loads). A grid-stride loop over
// each region in turn, in argument order (the first ones, used first, arrive first), 16 bytes per thread per load with
// four loads in flight; the values are only folded into a register stored to `sink` when it is not null (the host
// passes null: nothing is written, but the compiler must keep the loads), so a later kernel reads the same values from
// L2. Unused argument pairs are (null, 0). Grid: LUMA_L2PF_BLOCKS (gpumodel.rs l2pf_blocks), on a low-priority stream
// of its own.
extern "C" __global__ void __launch_bounds__(256) l2_prefetch_ld(const char *p0, uint32_t n0, const char *p1, uint32_t n1, const char *p2,
                                                                 uint32_t n2, const char *p3, uint32_t n3, const char *p4, uint32_t n4,
                                                                 const char *p5, uint32_t n5, const char *p6, uint32_t n6, const char *p7,
                                                                 uint32_t n7, uint32_t *sink) {
  pdl_entry();
  const char *ps[8] = {p0, p1, p2, p3, p4, p5, p6, p7};
  const uint32_t ns[8] = {n0, n1, n2, n3, n4, n5, n6, n7};
  const size_t st = (size_t)gridDim.x * blockDim.x * 16, t0 = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * 16;
  uint32_t acc = 0;
  for (int r = 0; r < 8; r++) {
    const char *p = ps[r];
    const size_t n = ns[r];
    for (size_t o = t0; o < n; o += 4 * st) {
      int4 v[4];
#pragma unroll
      for (int u = 0; u < 4; u++) v[u] = o + u * st < n ? __ldg((const int4 *)(p + o + u * st)) : make_int4(0, 0, 0, 0);
#pragma unroll
      for (int u = 0; u < 4; u++) acc ^= (uint32_t)(v[u].x ^ v[u].y ^ v[u].z ^ v[u].w);
    }
  }
  if (sink) sink[blockIdx.x * blockDim.x + threadIdx.x] = acc;
}

// a[t] = bf16(a[t] + out0[t] + y_cpu[t] + y_gpu1[t]) for T tokens; grid ceil(T*dim/256)
extern "C" __global__ void combine_experts(float *a, const float *out0, const uint8_t *xch, int dim, int use_cpu, int use_gpu1, int T) {
  pdl_entry();
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= T * dim) return;
  const volatile float *yc = (const volatile float *)(xch + XCH_X + 32 * dim);
  const volatile float *y1 = (const volatile float *)(xch + XCH_X + 64 * dim);
  float v = a[i] + out0[i];
  if (use_cpu) v += yc[i];
  if (use_gpu1) v += y1[i];
  if (use_gpu1 > 1) v += more_sums(xch, dim, use_gpu1, i);
  a[i] = bf16r(v);
}

// LUMA_DEFER (one-token decode): combine_experts (T = 1) plus the deferral's work in one launch:
// `own_off` >= 0 (last layer): this layer's deferred CPU experts too (summed after the immediate ones, before GPU1's);
// `inj_off` >= 0: the previous layer's deferred experts y enter the residual with that layer's output weights,
// h[k] = bf16(h[k] + post_prev[k] y); post_cur[0..4] = mixes[4..8] (this layer's output weights, for its own deferred
// experts next layer). As lxe/dsx's combine_post without the hc_post. grid ceil(dim / 256), block 256.
extern "C" __global__ void combine_defer(float *a, const float *out0, const uint8_t *xch, int dim, int use_gpu1, int own_off,
                                         float *h, int inj_off, const float *post_prev, float *post_cur, const float *mixes) {
  pdl_entry();
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < 4) post_cur[i] = mixes[4 + i];
  if (i >= dim) return;
  const volatile float *yc = (const volatile float *)(xch + XCH_X + 32 * dim);
  const volatile float *y1 = (const volatile float *)(xch + XCH_X + 64 * dim);
  float v = a[i] + out0[i];
  v += yc[i];
  if (own_off >= 0) v += ((const volatile float *)(xch + own_off))[i];
  if (use_gpu1) v += y1[i];
  if (use_gpu1 > 1) v += more_sums(xch, dim, use_gpu1, i);
  a[i] = bf16r(v);
  if (inj_off >= 0) {
    float y = ((const volatile float *)(xch + inj_off))[i];
#pragma unroll
    for (int k = 0; k < 4; k++) h[k * dim + i] = bf16r(h[k * dim + i] + post_prev[k] * y);
  }
}

// ---------------------------------------------------------------- prefill: weights -> f16 for cuBLAS
// out[r][c] (f16) for rows [0, rows) of a weight in type t (ggml id, or 1000 = FP8 + 32x32 E8M0 scales, scale[rows/32][k/32]).
// grid (ceil(k/256), rows), block 256: each thread one element.
// element (r, c) of a [rows][k] weight of type t as dequant_f16 writes it (before the f16 rounding)
__device__ __forceinline__ float dq_one(int t, const uint8_t *w, const uint8_t *scale, int rows, int k, int r, int c) {
  float v;
  if (t == 8) {  // Q8_0
    const uint8_t *blk = w + (size_t)r * (k / 32) * 34 + (c / 32) * 34;
    v = ld_h(blk) * (float)(int8_t)blk[2 + c % 32];
  } else if (t == 42) {  // Q2_0
    const uint8_t *blk = w + (size_t)r * (k / 64) * 18 + (c / 64) * 18;
    int i = c % 64;
    v = ld_h(blk) * (float)(((blk[2 + i / 4] >> (2 * (i % 4))) & 3) - 1);
  } else if (t == 143) {  // PTQ1_0
    const uint8_t *blk = w + (size_t)r * (k / 128) * 28 + (c / 128) * 28;
    int i = c % 128, byte, n;
    if (i < 80) { byte = i % 16; n = i / 16; }
    else if (i < 120) { byte = 16 + (i - 80) % 8; n = (i - 80) / 8; }
    else { byte = 24 + (i - 120) % 2; n = (i - 120) / 2; }
    const uint32_t p3[5] = {1, 3, 9, 27, 81};
    v = ld_h(blk + 26) * trit(blk[byte], p3[n]);
  } else if (t == 10) {  // Q2_K: scales[16], qs[64], d/dmin f16
    const uint8_t *blk = w + ((size_t)r * (k / 256) + c / 256) * 84;
    const int e = c & 255;
    v = q2k_val(ld_h(blk + 80), ld_h(blk + 82), blk[e / 16], q2k_code(blk, e));
  } else if (t == 11) {  // Q3_K
    const uint8_t *blk = w + (size_t)r * (k / 256) * 110 + (c / 256) * 110;
    int e = c % 256, h = e >> 7, j = (e >> 5) & 3, l = e & 31, s16 = e / 16;
    const uint8_t *hm = blk, *qs = blk + 32, *raw = blk + 96;
    int i4 = s16 & 3, grp = s16 >> 2, a = raw[i4], cc = raw[4 + i4], tmp = raw[8 + i4], sc;
    if (grp == 0) sc = (a & 15) | ((tmp & 3) << 4);
    else if (grp == 1) sc = (cc & 15) | (((tmp >> 2) & 3) << 4);
    else if (grp == 2) sc = (a >> 4) | (((tmp >> 4) & 3) << 4);
    else sc = (cc >> 4) | (((tmp >> 6) & 3) << 4);
    int low = (qs[32 * h + l] >> (2 * j)) & 3, hb = (hm[l] >> (4 * h + j)) & 1;
    v = ld_h(blk + 108) * (float)(sc - 32) * (float)(low - (hb ? 0 : 4));
  } else if (t == 12) {  // Q4_K: d(2), dmin(2), scales(12), qs(128)
    const uint8_t *blk = w + ((size_t)r * (k / 256) + c / 256) * 144;
    const int e = c & 255, s = e >> 5, l = e & 31;
    int sc, m;
    q5k_scale_min(blk + 4, s, sc, m);
    const int q = (blk[16 + 32 * (s >> 1) + l] >> (4 * (s & 1))) & 15;
    v = ld_h(blk) * (float)sc * (float)q - ld_h(blk + 2) * (float)m;
  } else if (t == 13) {  // Q5_K (gemv_q5_k's layout)
    const uint8_t *blk = w + ((size_t)r * (k / 256) + c / 256) * 176;
    const int e = c & 255, s = e >> 5, l = e & 31;
    int sc, m;
    q5k_scale_min(blk + 4, s, sc, m);
    const int q = ((blk[48 + 32 * (s >> 1) + l] >> (4 * (s & 1))) & 15) | (((blk[16 + l] >> s) & 1) << 4);
    v = ld_h(blk) * (float)sc * (float)q - ld_h(blk + 2) * (float)m;
  } else if (t == 14) {  // Q6_K: ql(128), qh(64), scales(16), d(2)
    const uint8_t *blk = w + ((size_t)r * (k / 256) + c / 256) * 210;
    const int e = c & 255, n = e >> 7, rr = e & 127, qg = rr >> 5, l = rr & 31;
    const int lo = (blk[64 * n + 32 * (qg & 1) + l] >> (4 * (qg >> 1))) & 15;
    const int hi = (blk[128 + 32 * n + l] >> (2 * qg)) & 3;
    const int sc = (int)(int8_t)blk[192 + (e >> 4)];
    v = ld_h(blk + 208) * (float)sc * (float)((lo | (hi << 4)) - 32);
  } else if (t == 39) {  // MXFP4
    const uint8_t *blk = w + ((size_t)r * (k / 32) + c / 32) * 17;
    int i = c % 32;
    v = e8m0h(blk[0]) * (float)f4_kv(i < 16 ? blk[1 + i] & 15 : blk[1 + i - 16] >> 4);
  } else if (t == 18) {  // IQ3_XXS: d f16, 64 four-weight indices, 8 sign/scale words
    const uint8_t *b = w + ((size_t)r * (k / 256) + c / 256) * 98;
    const int e = c & 255, u = e >> 5, l = (e >> 3) & 3, j = e & 7;
    const uint8_t *s = b + 66 + 4 * u;
    const unsigned sw = s[0] | s[1] << 8 | s[2] << 16 | (unsigned)s[3] << 24;
    v = iq3_val(ld_h(b), sw >> 28, iq3xxs_grid[b[2 + 8 * u + 2 * l + (j >> 2)]], j, iq_signs8(sw >> (7 * l)));
  } else if (t == 29) {  // IQ1_M (ggml dequantize_row_iq1_m, same values)
    const uint8_t *b = w + ((size_t)r * (k / 256) + c / 256) * 56;
    const int e = c & 255, g = e >> 3;
    v = iq1m_val(iq1m_d(ld_u2(b + 48)), b + 48, (b[32 + g / 2] >> (4 * (g & 1))) & 15, b[g], g, e & 7);
  } else if (t == 16 || t == 17 || t == 19 || t == 22) {  // IQ types (ggml dequantize_row_iq*, same values)
    const int bs = t == 16 ? 66 : t == 17 ? 74 : t == 19 ? 50 : 82;
    const uint8_t *b = w + ((size_t)r * (k / 256) + c / 256) * bs;
    const int e = c & 255, u = e >> 5, l = (e >> 3) & 3, j = e & 7;
    const float d = ld_h(b);
    if (t == 16) {
      const uint8_t *q = b + 2 + 8 * u;
      const unsigned aux1 = q[4] | q[5] << 8 | q[6] << 16 | (unsigned)q[7] << 24;
      v = iq2_val(d, aux1 >> 28, iq2xxs_grid[q[l]], j, iq_signs8(aux1 >> (7 * l)));
    } else if (t == 17) {
      const unsigned qs = b[2 + 2 * (4 * u + l)] | b[3 + 2 * (4 * u + l)] << 8;
      v = iq2_val(d, l < 2 ? b[66 + u] & 15 : b[66 + u] >> 4, iq2xs_grid[qs & 511], j, iq_signs8(qs >> 9));
    } else if (t == 22) {
      const int idx = b[2 + 4 * u + l] | ((b[66 + u] << (8 - 2 * l)) & 0x300);
      v = iq2_val(d, l < 2 ? b[74 + u] & 15 : b[74 + u] >> 4, iq2s_grid[idx], j, b[34 + 4 * u + l]);
    } else {
      const unsigned qh = b[34 + 2 * u] | b[35 + 2 * u] << 8;
      v = iq1_val(d, qh, b[2 + 4 * u + l] | ((qh >> (3 * l)) & 7) << 8, j);
    }
  } else if (t == 20 || t == 23) {  // [qwen4exp] IQ4_NL / IQ4_XS (formats::dequant_row's float products)
    v = iq4_raw(t, w, k, r, c);
  } else if (t >= 2000) {  // routed experts repacked for the fast decode path (expert_fast.cuh)
    v = rp_weight(t, w, rows, k, r, c);
  } else if (t == 1008) {  // Q8_0 repacked: w = qs int8 [rows][k], scale = d f16 [rows][k/32]
    v = (float)((const int8_t *)w)[(size_t)r * k + c] * __half2float(((const __half *)scale)[(size_t)r * (k / 32) + c / 32]);
  } else if (t == 1000) {  // FP8 checkpoint
    v = e4m3_to_f32(w[(size_t)r * k + c]) * __uint_as_float((uint32_t)scale[(size_t)(r / 32) * (k / 32) + c / 32] << 23);
  } else if (t == 1) {
    v = __half2float(((const __half *)w)[(size_t)r * k + c]);
  } else if (t == 30) {
    v = __bfloat162float(((const __nv_bfloat16 *)w)[(size_t)r * k + c]);
  } else {
    v = ((const float *)w)[(size_t)r * k + c];
  }
  return v;
}

// raw expert GEMVs share moe_gu/moe_down's scalar fallback instead of a second format decoder.
template <int TY>
__device__ __forceinline__ void gemv_raw_expert(const uint8_t *w, const float *x, float *y,
                                                int rows, int k, int T, int ldx, int ldy) {
  const int r = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (r >= rows) return;
  const uint8_t *row = w + (size_t)r * row_bytes(TY, k);
  for (int t = 0; t < T; t++) {
    const float s = warp_sum(row_dot_lane(TY, row, x + (size_t)t * ldx, k, lane));
    if (lane == 0) y[(size_t)t * ldy + r] = s;
  }
}
extern "C" __global__ void gemv_q2_k(const uint8_t *w, const float *x, float *y,
                                    int rows, int k, int T, int ldx, int ldy) {
  pdl_entry();
  gemv_raw_expert<10>(w, x, y, rows, k, T, ldx, ldy);
}
extern "C" __global__ void gemv_q4_k(const uint8_t *w, const float *x, float *y,
                                    int rows, int k, int T, int ldx, int ldy) {
  pdl_entry();
  gemv_raw_expert<12>(w, x, y, rows, k, T, ldx, ldy);
}
extern "C" __global__ void gemv_q6_k(const uint8_t *w, const float *x, float *y,
                                    int rows, int k, int T, int ldx, int ldy) {
  pdl_entry();
  gemv_raw_expert<14>(w, x, y, rows, k, T, ldx, ldy);
}
extern "C" __global__ void gemv_iq3_xxs(const uint8_t *w, const float *x, float *y,
                                       int rows, int k, int T, int ldx, int ldy) {
  pdl_entry();
  gemv_raw_expert<18>(w, x, y, rows, k, T, ldx, ldy);
}
// [qwen4exp] raw IQ4_NL / IQ4_XS expert GEMVs (moe_gu / moe_down's float fallback: row_dot_lane's kv decode)
extern "C" __global__ void gemv_iq4_nl(const uint8_t *w, const float *x, float *y,
                                      int rows, int k, int T, int ldx, int ldy) {
  pdl_entry();
  gemv_raw_expert<20>(w, x, y, rows, k, T, ldx, ldy);
}
extern "C" __global__ void gemv_iq4_xs(const uint8_t *w, const float *x, float *y,
                                      int rows, int k, int T, int ldx, int ldy) {
  pdl_entry();
  gemv_raw_expert<23>(w, x, y, rows, k, T, ldx, ldy);
}

extern "C" __global__ void dequant_f16(int t, const uint8_t *w, const uint8_t *scale, __half *out, int rows, int k) {
  pdl_entry();
  int r = blockIdx.y, c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= k) return;
  out[(size_t)r * k + c] = __float2half(dq_one(t, w, scale, rows, k, r, c));
}

// dequant_f16 with eight consecutive values per thread (the same dq_one, so identical values) and one 16-byte store:
// a warp writes 512 B per store instead of 64. k % 8 == 0; grid ((k / 8 + 255) / 256, rows), block 256.
extern "C" __global__ void dequant_f16_x8(int t, const uint8_t *w, const uint8_t *scale, __half *out, int rows, int k) {
  pdl_entry();
  int r = blockIdx.y, c0 = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
  if (c0 >= k) return;
  __align__(16) __half v[8];
#pragma unroll
  for (int j = 0; j < 8; j++) v[j] = __float2half(dq_one(t, w, scale, rows, k, r, c0 + j));
  *(uint4 *)(out + (size_t)r * k + c0) = *(const uint4 *)v;
}

// Engram rows [rows][per * hd] as f16, piece p of row t being the distinct row u[idx[t][p]] ([hd] bf16): dequant_f16_x8's
// values of the same rows in place. Eight values a thread; hd % 8 == 0. Grid ((per * hd / 8 + 255) / 256, rows), block 256.
extern "C" __global__ void engram_gather(const __nv_bfloat16 *u, const uint32_t *idx, __half *out, int per, int hd) {
  pdl_entry();
  const int t = blockIdx.y, c = (blockIdx.x * 256 + threadIdx.x) * 8, k = per * hd;
  if (c >= k) return;
  __align__(16) __nv_bfloat16 s[8];
  *(uint4 *)s = *(const uint4 *)(u + (size_t)idx[(size_t)t * per + c / hd] * hd + c % hd);
  __align__(16) __half v[8];
#pragma unroll
  for (int j = 0; j < 8; j++) v[j] = __float2half(__bfloat162float(s[j]));
  *(uint4 *)(out + (size_t)t * k + c) = *(const uint4 *)v;
}

// dequant_f16_x8 specialised for the two common expert types: the block header is read once per 8 values and the
// quants come from contiguous bytes; the per-element arithmetic is dequant_f16's, so the values are identical.
// Q2_0: 64 weights / 18 B (f16 d, 2-bit codes - 1). grid ((k / 8 + 255) / 256, rows), block 256; k % 64 == 0.
extern "C" __global__ void dequant_q2_0_x8(const uint8_t *w, __half *out, int rows, int k) {
  pdl_entry();
  int r = blockIdx.y, c0 = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
  if (c0 >= k) return;
  const uint8_t *blk = w + (size_t)r * (k / 64) * 18 + (c0 / 64) * 18;
  const int i0 = c0 % 64;
  const float d = ld_h(blk);
  const uint32_t q = (uint32_t)blk[2 + i0 / 4] | ((uint32_t)blk[3 + i0 / 4] << 8);
  __align__(16) __half v[8];
#pragma unroll
  for (int j = 0; j < 8; j++) v[j] = __float2half(d * (float)((int)((q >> (2 * j)) & 3) - 1));
  *(uint4 *)(out + (size_t)r * k + c0) = *(const uint4 *)v;
}

// PTQ1_0: 128 weights / 28 B (trits; f16 d at byte 26). Values 0..119 come in runs of 8 from 8 consecutive bytes and one
// trit position; 120..127 alternate bytes 24/25 and are done per element as in dequant_f16. k % 128 == 0.
extern "C" __global__ void dequant_ptq1_0_x8(const uint8_t *w, __half *out, int rows, int k) {
  pdl_entry();
  int r = blockIdx.y, c0 = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
  if (c0 >= k) return;
  const uint8_t *blk = w + (size_t)r * (k / 128) * 28 + (c0 / 128) * 28;
  const int i0 = c0 % 128;
  const float d = ld_h(blk + 26);
  const uint32_t p3[5] = {1, 3, 9, 27, 81};
  __align__(16) __half v[8];
  if (i0 < 80) {
    const uint8_t *b = blk + i0 % 16;
    const uint32_t p = p3[i0 / 16];
#pragma unroll
    for (int j = 0; j < 8; j++) v[j] = __float2half(d * trit(b[j], p));
  } else if (i0 < 120) {
    const uint32_t p = p3[(i0 - 80) / 8];
#pragma unroll
    for (int j = 0; j < 8; j++) v[j] = __float2half(d * trit(blk[16 + j], p));
  } else {
#pragma unroll
    for (int j = 0; j < 8; j++) v[j] = __float2half(d * trit(blk[24 + j % 2], p3[j / 2]));
  }
  *(uint4 *)(out + (size_t)r * k + c0) = *(const uint4 *)v;
}

// f32 -> f16 (activations into a GEMM), n elements
extern "C" __global__ void to_f16(const float *x, __half *y, int n) {
  pdl_entry();
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = __float2half(x[i]);
}
extern "C" __global__ void to_f16_xb(const __nv_bfloat16 *x, __half *y, int n) {
  pdl_entry();
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = __float2half(hv(x[i]));
}

// prefill embedding: h[t][k][:] = x[t][:] for the hc streams k; grid (ceil(d/256), tokens)
template <class H>
__device__ __forceinline__ void hc_bcast_body(const float *x, H *h, int d, int hc) {
  pdl_entry();
  int t = blockIdx.y, c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= d) return;
  float v = x[(size_t)t * d + c];
  for (int k = 0; k < hc; k++) hset(h[((size_t)t * hc + k) * d + c], v);
}
extern "C" __global__ void hc_bcast(const float *x, float *h, int d, int hc) { hc_bcast_body(x, h, d, hc); }
extern "C" __global__ void hc_bcast_hb(const float *x, __nv_bfloat16 *h, int d, int hc) { hc_bcast_body(x, h, d, hc); }
// the same from the distinct tokens' f16 rows u: token t's row is u[idx[t]]
template <class H>
__device__ __forceinline__ void embed_gather_body(const __half *u, const int *idx, H *h, int d, int hc) {
  pdl_entry();
  const int t = blockIdx.y, c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= d) return;
  const float v = __half2float(u[(size_t)idx[t] * d + c]);
  for (int k = 0; k < hc; k++) hset(h[((size_t)t * hc + k) * d + c], v);
}
extern "C" __global__ void embed_gather(const __half *u, const int *idx, float *h, int d, int hc) { embed_gather_body(u, idx, h, d, hc); }
extern "C" __global__ void embed_gather_hb(const __half *u, const int *idx, __nv_bfloat16 *h, int d, int hc) { embed_gather_body(u, idx, h, d, hc); }
// a prefill chunk's tables, for tokens p0 .. p0 + tn: positions [tn], window rows [tn][w] (the w tokens up to each: w + the
// chunk row, or the ring slot of one before the chunk, -1 before token 0), the first hc mix [tn][24] (stream 0 alone).
// Grid ceil(tn * max(w, 24) / 256), block 256
extern "C" __global__ void prefill_tables(int *pos, int *widx, float *mix, int p0, int tn, int w) {
  pdl_entry();
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (i < tn) pos[i] = p0 + i;
  if (i < tn * w) {
    const int q = p0 + i / w - (w - 1) + i % w;
    widx[i] = q < 0 ? -1 : q >= p0 ? w + q - p0 : q % w;
  }
  if (i < tn * 24) mix[i] = i % 24 == 0 ? 1.f : 0.f;
}

// ---------------------------------------------------------------- prefill helpers
// RoPE with an explicit position per row
extern "C" __global__ void rope_pos(float *x, const float *freqs, int heads, int hd, int rd, int ld, const int *pos, int inverse) {
  pdl_entry();
  int t = blockIdx.x;
  float p = (float)pos[t];
  int half = rd / 2;
  for (int i = threadIdx.x; i < heads * half; i += blockDim.x) {
    int h = i / half, q = i % half;
    float s, c;
    sincosf(p * freqs[q], &s, &c);
    if (inverse) s = -s;
    float *v = x + (size_t)t * ld + h * hd + hd - rd + 2 * q;
    float a = v[0], b = v[1];
    v[0] = a * c - b * s;
    v[1] = a * s + b * c;
  }
}

// ratio-2 compressor over a chunk: group g pools rows (a, b) = (2g - off, 2g + 1 - off) of kv/sc [T][hd];
// row -1 (off = 1, first group) comes from the carried state slot 0. out[g][hd] = bf16(softmax-pooled kv). grid G, block 512
extern "C" __global__ void compress_pairs(const float *kv, const float *sc, const float *st_kv, const float *st_sc, int off,
                                          float *out, int hd) {
  pdl_entry();
  int g = blockIdx.x;
  int ra = 2 * g - off, rb = ra + 1;
  for (int j = threadIdx.x; j < hd; j += blockDim.x) {
    float ka = ra < 0 ? st_kv[j] : kv[(size_t)ra * hd + j], sa = ra < 0 ? st_sc[j] : sc[(size_t)ra * hd + j];
    float kb = kv[(size_t)rb * hd + j], sb = sc[(size_t)rb * hd + j];
    float mx = fmaxf(sa, sb), ea = expf(sa - mx), eb = expf(sb - mx);
    out[(size_t)g * hd + j] = bf16r((ka * ea + kb * eb) / (ea + eb));
  }
}

// gather rows (f32 [*, k]) by index into f16 [n][k]; grid (ceil(k/256), n)
extern "C" __global__ void gather_f16(const float *x, const int *rows, __half *y, int k) {
  pdl_entry();
  int r = blockIdx.y, c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c < k) y[(size_t)r * k + c] = __float2half(x[(size_t)rows[r] * k + c]);
}
extern "C" __global__ void gather_f16_xb(const __nv_bfloat16 *x, const int *rows, __half *y, int k) {
  pdl_entry();
  int r = blockIdx.y, c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c < k) y[(size_t)r * k + c] = __float2half(hv(x[(size_t)rows[r] * k + c]));
}

// ---------------------------------------------------------------- int8 prefill for routed experts
// (LUMA_PREFILL_I8): each weight as int8 with one scale per output row, each GEMM input as int8 with one scale per token,
// s8 x s8 -> s32 GEMMs (cuBLAS IMMA: ~2.5-3.4x the f16 rate at 256+ tokens per expert), the scales applied by the kernel
// that reads the s32 results. Held-out KL 0.4664 (f16 path, hybrid off) -> 0.4610; per-token activations and per-row
// weights measured as good as per-32/128-element activation blocks. Block 256 throughout; rows of at most I8_MAXV * 256.
#define I8_MAXV 32
__device__ __forceinline__ float block_max256(float m, float *sh) {
  for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
  int w = threadIdx.x >> 5, l = threadIdx.x & 31;
  if (l == 0) sh[w] = m;
  __syncthreads();
  m = 0.f;
#pragma unroll
  for (int i = 0; i < 8; i++) m = fmaxf(m, sh[i]);
  return m;
}

// eight consecutive Q2_K weights, raw or repacked: one scale/min pair and one d/dmin pair.
__device__ __forceinline__ void q2k_group8(int t, const uint8_t *w, int rows, int k, int r, int c0, float (&v)[8]) {
  const size_t nb = k / 256, R = (size_t)rows * nb, bid = (size_t)r * nb + c0 / 256;
  const int e = c0 & 255;
  float d, dm;
  unsigned sc;
  if (t == RP_Q2K) {
    d = ld_h(w + R * 80 + bid * 4);
    dm = ld_h(w + R * 80 + bid * 4 + 2);
    sc = w[R * 64 + bid * 16 + e / 16];
#pragma unroll
    for (int j = 0; j < 8; j++) {
      const int o = e + j, q = (o >> 2) & 3, i = o & 3;
      const int code = (w[(bid * 4 + q) * 16 + 4 * (o >> 6) + i] >> (2 * ((o >> 4) & 3))) & 3;
      v[j] = q2k_val(d, dm, sc, code);
    }
  } else {
    const uint8_t *b = w + bid * 84;
    d = ld_h(b + 80);
    dm = ld_h(b + 82);
    sc = b[e / 16];
#pragma unroll
    for (int j = 0; j < 8; j++) v[j] = q2k_val(d, dm, sc, q2k_code(b, e + j));
  }
}

// Q2_K raw/repacked rows -> int8, using the exact decoded row max (not an affine header bound).
// grid rows, block 256; k % 256 == 0. No row-width register-cache limit.
extern "C" __global__ void dequant_i8_q2k_rows(int t, const uint8_t *w, int8_t *out, float *rs, int rows, int k) {
  pdl_entry();
  __shared__ float sh[8];
  const int r = blockIdx.x;
  float m = 0.f, v[8];
  for (int c0 = threadIdx.x * 8; c0 < k; c0 += 256 * 8) {
    q2k_group8(t, w, rows, k, r, c0, v);
#pragma unroll
    for (int j = 0; j < 8; j++) m = fmaxf(m, fabsf(v[j]));
  }
  m = block_max256(m, sh);
  const float inv = m > 0.f ? 127.f / m : 0.f;
  for (int c0 = threadIdx.x * 8; c0 < k; c0 += 256 * 8) {
    q2k_group8(t, w, rows, k, r, c0, v);
    __align__(8) int8_t q[8];
#pragma unroll
    for (int j = 0; j < 8; j++) q[j] = (int8_t)rintf(v[j] * inv);
    *(uint2 *)(out + (size_t)r * k + c0) = *(const uint2 *)q;
  }
  if (threadIdx.x == 0) rs[r] = m / 127.f;
}

// one IQ group (8 consecutive weights, c0 % 8 == 0) of a raw (16 / 17 / 18 / 19 / 22) or repacked matrix:
// the block fields and the codebook entry once, then dq_one's values (the same functions, so the same floats)
__device__ __forceinline__ void iq_group8(int t, const uint8_t *w, int rows, int k, int r, int c0, float (&v)[8]) {
  const int e = c0 & 255, u = e >> 5, l = (e >> 3) & 3, p = l & 1, jj = l >> 1;
  const bool rp = t >= 2000;
  const int tt = rp ? t - 2000 : t;
  const size_t nb = k / 256, R = (size_t)rows * nb, bid = (size_t)r * nb + c0 / 256;
  if (tt == 20 || tt == 23) {  // [qwen4exp] IQ4_NL / IQ4_XS (k % 32 == 0 for IQ4_NL: no 256-block assumption)
#pragma unroll
    for (int j = 0; j < 8; j++) v[j] = rp ? rp_weight(t, w, rows, k, r, c0 + j) : iq4_raw(t, w, k, r, c0 + j);
    return;
  }
  if (tt == 18) {
    unsigned sw, idx[2];
    float d;
    if (rp) {
      sw = *(const unsigned *)(w + R * 64 + bid * 32 + 4 * u);
      for (int h = 0; h < 2; h++) idx[h] = w[(bid * 4 + 2 * (l & 1) + h) * 16 + 2 * u + (l >> 1)];
      d = ld_h(w + R * 96 + bid * 2);
    } else {
      const uint8_t *b = w + bid * 98, *s = b + 66 + 4 * u;
      sw = s[0] | s[1] << 8 | s[2] << 16 | (unsigned)s[3] << 24;
      for (int h = 0; h < 2; h++) idx[h] = b[2 + 8 * u + 2 * l + h];
      d = ld_h(b);
    }
    const unsigned s8 = iq_signs8(sw >> (7 * l)), g0 = iq3xxs_grid[idx[0]], g1 = iq3xxs_grid[idx[1]];
#pragma unroll
    for (int j = 0; j < 8; j++) v[j] = iq3_val(d, sw >> 28, j < 4 ? g0 : g1, j, s8);
    return;
  }
  if (tt == 29) {  // IQ1_M: group g = 4u + l of the block
    const int g = 4 * u + l;
    const uint8_t *sc;
    unsigned nib, lo;
    if (rp) {
      sc = w + R * 48 + bid * 8;
      nib = (w[R * 32 + bid * 16 + g / 2] >> (4 * (g & 1))) & 15;
      lo = w[(bid * 2 + p) * 16 + 2 * u + jj];
    } else {
      const uint8_t *b = w + bid * 56;
      sc = b + 48;
      nib = (b[32 + g / 2] >> (4 * (g & 1))) & 15;
      lo = b[g];
    }
    const float d = iq1m_d(ld_u2(sc));
#pragma unroll
    for (int j = 0; j < 8; j++) v[j] = iq1m_val(d, sc, nib, lo, g, j);
    return;
  }
  if (tt == 19) {
    unsigned qh, idx;
    float d;
    if (rp) {
      qh = *(const unsigned short *)(w + R * 32 + bid * 16 + 2 * u);
      idx = w[(bid * 2 + p) * 16 + 2 * u + jj];
      d = ld_h(w + R * 48 + bid * 2);
    } else {
      const uint8_t *b = w + bid * 50;
      qh = b[34 + 2 * u] | b[35 + 2 * u] << 8;
      idx = b[2 + 4 * u + l];
      d = ld_h(b);
    }
    idx |= ((qh >> (3 * l)) & 7) << 8;
#pragma unroll
    for (int j = 0; j < 8; j++) v[j] = iq1_val(d, qh, idx, j);
    return;
  }
  float d;
  int ls;
  uint64_t g8;
  unsigned s8;
  if (tt == 16) {
    unsigned sw, ix;
    if (rp) {
      sw = *(const unsigned *)(w + R * 32 + bid * 32 + 4 * u);
      ix = w[(bid * 2 + p) * 16 + 2 * u + jj];
      d = ld_h(w + R * 64 + bid * 2);
    } else {
      const uint8_t *q = w + bid * 66 + 2 + 8 * u;
      sw = q[4] | q[5] << 8 | q[6] << 16 | (unsigned)q[7] << 24;
      ix = q[l];
      d = ld_h(w + bid * 66);
    }
    ls = sw >> 28;
    g8 = iq2xxs_grid[ix];
    s8 = iq_signs8(sw >> (7 * l));
  } else if (tt == 17) {
    unsigned qs;
    int sc;
    if (rp) {
      qs = *(const unsigned short *)(w + (bid * 2 + p) * 32 + 2 * (2 * u + jj));
      sc = w[R * 64 + bid * 8 + u];
      d = ld_h(w + R * 72 + bid * 2);
    } else {
      const uint8_t *b = w + bid * 74;
      qs = b[2 + 2 * (4 * u + l)] | b[3 + 2 * (4 * u + l)] << 8;
      sc = b[66 + u];
      d = ld_h(b);
    }
    ls = l < 2 ? sc & 15 : sc >> 4;
    g8 = iq2xs_grid[qs & 511];
    s8 = iq_signs8(qs >> 9);
  } else {  // 22
    int lo, qhb, sc;
    if (rp) {
      const uint8_t *a = w + (bid * 2 + p) * 32 + 4 * u;
      lo = a[jj];
      s8 = a[2 + jj];
      qhb = w[R * 64 + bid * 8 + u];
      sc = w[R * 72 + bid * 8 + u];
      d = ld_h(w + R * 80 + bid * 2);
    } else {
      const uint8_t *b = w + bid * 82;
      lo = b[2 + 4 * u + l];
      s8 = b[34 + 4 * u + l];
      qhb = b[66 + u];
      sc = b[74 + u];
      d = ld_h(b);
    }
    ls = l < 2 ? sc & 15 : sc >> 4;
    g8 = iq2s_grid[lo | ((qhb << (8 - 2 * l)) & 0x300)];
  }
#pragma unroll
  for (int j = 0; j < 8; j++) v[j] = iq2_val(d, ls, g8, j, s8);
}

// dequant_i8_rows for the IQ types (raw or repacked), k <= 8192: each thread decodes its groups of 8 once
// (iq_group8) and keeps them in registers for both passes. The same values, max and rounding as dequant_i8_rows.
extern "C" __global__ void dequant_i8_iq_rows(int t, const uint8_t *w, int8_t *out, float *rs, int rows, int k) {
  pdl_entry();
  __shared__ float sh[8];
  const int r = blockIdx.x;
  float v[4][8];
  float m = 0.f;
#pragma unroll
  for (int i = 0; i < 4; i++) {
    const int c0 = (threadIdx.x + 256 * i) * 8;
    if (c0 < k) {
      iq_group8(t, w, rows, k, r, c0, v[i]);
#pragma unroll
      for (int j = 0; j < 8; j++) m = fmaxf(m, fabsf(v[i][j]));
    }
  }
  m = block_max256(m, sh);
  const float inv = m > 0.f ? 127.f / m : 0.f;
#pragma unroll
  for (int i = 0; i < 4; i++) {
    const int c0 = (threadIdx.x + 256 * i) * 8;
    if (c0 < k) {
      __align__(8) int8_t q[8];
#pragma unroll
      for (int j = 0; j < 8; j++) q[j] = (int8_t)rintf(v[i][j] * inv);
      *(uint2 *)(out + (size_t)r * k + c0) = *(const uint2 *)q;
    }
  }
  if (threadIdx.x == 0) rs[r] = m / 127.f;
}

// dequant_f16 for the IQ types (raw or repacked; GPU1's prefill experts): each thread decodes one group of
// 8 (iq_group8: dq_one's values) and writes them with one 16-byte store, so the f16 values are identical.
// k % 256 == 0; grid ((k / 8 + 255) / 256, rows), block 256.
extern "C" __global__ void dequant_iq_f16_x8(int t, const uint8_t *w, __half *out, int rows, int k) {
  pdl_entry();
  const int r = blockIdx.y, c0 = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
  if (c0 >= k) return;
  float v[8];
  iq_group8(t, w, rows, k, r, c0, v);
  __align__(16) __half h[8];
#pragma unroll
  for (int j = 0; j < 8; j++) h[j] = __float2half(v[j]);
  *(uint4 *)(out + (size_t)r * k + c0) = *(const uint4 *)h;
}

// row r of a type-t weight [rows][k] (dq_one's types) -> out int8 [r][k] = round(w * 127 / max|w[r]|), rs[r] = max / 127.
// Generic: dq_one twice per element (the max, then the values), eight consecutive values per thread and one 8-byte store.
// grid rows; k % 8 == 0
extern "C" __global__ void dequant_i8_rows(int t, const uint8_t *w, const uint8_t *scale, int8_t *out, float *rs, int rows, int k) {
  pdl_entry();
  __shared__ float sh[8];
  int r = blockIdx.x;
  float m = 0.f;
  for (int c0 = threadIdx.x * 8; c0 < k; c0 += 256 * 8)
#pragma unroll
    for (int j = 0; j < 8; j++) m = fmaxf(m, fabsf(dq_one(t, w, scale, rows, k, r, c0 + j)));
  m = block_max256(m, sh);
  float inv = m > 0.f ? 127.f / m : 0.f;
  for (int c0 = threadIdx.x * 8; c0 < k; c0 += 256 * 8) {
    __align__(8) int8_t v[8];
#pragma unroll
    for (int j = 0; j < 8; j++) v[j] = (int8_t)rintf(dq_one(t, w, scale, rows, k, r, c0 + j) * inv);
    *(uint2 *)(out + (size_t)r * k + c0) = *(const uint2 *)v;
  }
  if (threadIdx.x == 0) rs[r] = m / 127.f;
}

// PTQ1_0 rows -> int8: values are d * {-1, 0, 1}, so the row scale is max|d| / 127 from the block headers and each
// block quantizes to trit * round(127 d / max|d|) (rint(t x) = t rint(x) for t in {-1, 0, 1}); the trit layout is
// dequant_ptq1_0_x8's. grid rows; k % 128 == 0
extern "C" __global__ void dequant_i8_ptq1_rows(const uint8_t *w, int8_t *out, float *rs, int k) {
  pdl_entry();
  __shared__ float sh[8];
  int r = blockIdx.x, nb = k / 128;
  const uint8_t *row = w + (size_t)r * nb * 28;
  float m = 0.f;
  for (int b = threadIdx.x; b < nb; b += 256) m = fmaxf(m, fabsf(ld_h(row + b * 28 + 26)));
  m = block_max256(m, sh);
  float inv = m > 0.f ? 127.f / m : 0.f;
  const uint32_t p3[5] = {1, 3, 9, 27, 81};
  for (int c0 = threadIdx.x * 8; c0 < k; c0 += 256 * 8) {
    const uint8_t *blk = row + (c0 / 128) * 28;
    const int i0 = c0 % 128;
    const float q = rintf(ld_h(blk + 26) * inv);
    __align__(8) int8_t v[8];
    if (i0 < 80) {
      const uint8_t *bb = blk + i0 % 16;
      const uint32_t p = p3[i0 / 16];
#pragma unroll
      for (int j = 0; j < 8; j++) v[j] = (int8_t)(trit(bb[j], p) * q);
    } else if (i0 < 120) {
      const uint32_t p = p3[(i0 - 80) / 8];
#pragma unroll
      for (int j = 0; j < 8; j++) v[j] = (int8_t)(trit(blk[16 + j], p) * q);
    } else {
#pragma unroll
      for (int j = 0; j < 8; j++) v[j] = (int8_t)(trit(blk[24 + j % 2], p3[j / 2]) * q);
    }
    *(uint2 *)(out + (size_t)r * k + c0) = *(const uint2 *)v;
  }
  if (threadIdx.x == 0) rs[r] = m / 127.f;
}

// Q3_K sub-scale s16 (0..15) of a 256-weight block (raw = the 12 scale bytes), minus 32: dq_one's decoding
__device__ __forceinline__ int q3k_sub(const uint8_t *raw, int s16) {
  int i4 = s16 & 3, grp = s16 >> 2, a = raw[i4], cc = raw[4 + i4], tmp = raw[8 + i4], sc;
  if (grp == 0) sc = (a & 15) | ((tmp & 3) << 4);
  else if (grp == 1) sc = (cc & 15) | (((tmp >> 2) & 3) << 4);
  else if (grp == 2) sc = (a >> 4) | (((tmp >> 4) & 3) << 4);
  else sc = (cc >> 4) | (((tmp >> 6) & 3) << 4);
  return sc - 32;
}

// Q3_K rows -> int8: values d * (sc - 32) * (q - 4), q - 4 in [-4, 3]. The row max is exact (a first decode pass: the
// header bound 4 max|d (sc - 32)| is up to 1/3 too large when a sub-block lacks the -4 code, and that coarser grid cost
// +0.005 held-out KL). Eight consecutive weights share a sub-scale and come from eight consecutive qs / hmask bytes
// (dq_one's layout). grid rows; k % 256 == 0
__device__ __forceinline__ void q3k_8(const uint8_t *blk, int e, float mul, float (&v)[8]) {
  int h = e >> 7, j = (e >> 5) & 3, l = e & 31;
  const uint8_t *hm = blk, *qs = blk + 32;
  const float dq = ld_h(blk + 108) * (float)q3k_sub(blk + 96, e / 16) * mul;
#pragma unroll
  for (int t = 0; t < 8; t++) {
    int low = (qs[32 * h + l + t] >> (2 * j)) & 3, hb = (hm[l + t] >> (4 * h + j)) & 1;
    v[t] = dq * (float)(low - (hb ? 0 : 4));
  }
}
extern "C" __global__ void dequant_i8_q3k_rows(const uint8_t *w, int8_t *out, float *rs, int k) {
  pdl_entry();
  __shared__ float sh[8];
  int r = blockIdx.x, nb = k / 256;
  const uint8_t *row = w + (size_t)r * nb * 110;
  float m = 0.f, v[8];
  for (int c0 = threadIdx.x * 8; c0 < k; c0 += 256 * 8) {
    q3k_8(row + (c0 / 256) * 110, c0 % 256, 1.f, v);
#pragma unroll
    for (int t = 0; t < 8; t++) m = fmaxf(m, fabsf(v[t]));
  }
  m = block_max256(m, sh);
  float inv = m > 0.f ? 127.f / m : 0.f;
  for (int c0 = threadIdx.x * 8; c0 < k; c0 += 256 * 8) {
    q3k_8(row + (c0 / 256) * 110, c0 % 256, 1.f, v);
    __align__(8) int8_t q[8];
#pragma unroll
    for (int t = 0; t < 8; t++) q[t] = (int8_t)rintf(v[t] * inv);
    *(uint2 *)(out + (size_t)r * k + c0) = *(const uint2 *)q;
  }
  if (threadIdx.x == 0) rs[r] = m / 127.f;
}

// Q2_0 rows -> int8: values d * (code - 1), code - 1 in {-1, 0, 1, 2}: row scale 2 max|d| / 127 from the headers.
// grid rows; k % 64 == 0
extern "C" __global__ void dequant_i8_q2_rows(const uint8_t *w, int8_t *out, float *rs, int k) {
  pdl_entry();
  __shared__ float sh[8];
  int r = blockIdx.x, nb = k / 64;
  const uint8_t *row = w + (size_t)r * nb * 18;
  float m = 0.f;
  for (int b = threadIdx.x; b < nb; b += 256) m = fmaxf(m, fabsf(ld_h(row + b * 18)));
  m = 2.f * block_max256(m, sh);
  float inv = m > 0.f ? 127.f / m : 0.f;
  for (int c0 = threadIdx.x * 8; c0 < k; c0 += 256 * 8) {
    const uint8_t *blk = row + (c0 / 64) * 18;
    const int i0 = c0 % 64;
    const float dq = ld_h(blk) * inv;
    const uint32_t q = (uint32_t)blk[2 + i0 / 4] | ((uint32_t)blk[3 + i0 / 4] << 8);
    __align__(8) int8_t v[8];
#pragma unroll
    for (int j = 0; j < 8; j++) v[j] = (int8_t)rintf(dq * (float)((int)((q >> (2 * j)) & 3) - 1));
    *(uint2 *)(out + (size_t)r * k + c0) = *(const uint2 *)v;
  }
  if (threadIdx.x == 0) rs[r] = m / 127.f;
}

// y int8 [r][k] = x[rows[r]] (f32) per row on int8 levels, sx[r] its scale; rows n.. of the grid are zero padding (the
// GEMM's row count is a multiple of 4). grid rp >= n
extern "C" __global__ void gather_q8(const float *x, const int *rows, int n, int8_t *y, float *sx, int k) {
  pdl_entry();
  __shared__ float sh[8];
  int r = blockIdx.x;
  if (r >= n) {
    for (int c = threadIdx.x; c < k; c += 256) y[(size_t)r * k + c] = 0;
    if (threadIdx.x == 0) sx[r] = 0.f;
    return;
  }
  const float *xr = x + (size_t)rows[r] * k;
  float v[I8_MAXV], m = 0.f;
#pragma unroll
  for (int j = 0; j < I8_MAXV; j++) {
    int c = threadIdx.x + j * 256;
    v[j] = c < k ? xr[c] : 0.f;
    m = fmaxf(m, fabsf(v[j]));
  }
  m = block_max256(m, sh);
  float inv = m > 0.f ? 127.f / m : 0.f;
#pragma unroll
  for (int j = 0; j < I8_MAXV; j++) {
    int c = threadIdx.x + j * 256;
    if (c < k) y[(size_t)r * k + c] = (int8_t)rintf(v[j] * inv);
  }
  if (threadIdx.x == 0) sx[r] = m / 127.f;
}

// h = bf16(silu(min(g, lim)) * clamp(u, -lim, lim) * w[r]) as swiglu_rows_f16, with g = g32 * sx[r] * sg[i] and
// u = u32 * sx[r] * su[i] from the s32 GEMM results; then hq int8 [r][inter] per row, shs[r] its scale. grid rp >= n
extern "C" __global__ void swiglu_q8(const int *g32, const int *u32, const float *sx, const float *sg, const float *su,
                                     const float *w, int n, int8_t *hq, float *shs, int inter, float lim) {
  pdl_entry();
  __shared__ float sh[8];
  int r = blockIdx.x;
  if (r >= n) {
    for (int i = threadIdx.x; i < inter; i += 256) hq[(size_t)r * inter + i] = 0;
    if (threadIdx.x == 0) shs[r] = 0.f;
    return;
  }
  float s = sx[r], wt = w ? w[r] : 1.f, v[I8_MAXV], m = 0.f;
#pragma unroll
  for (int j = 0; j < I8_MAXV; j++) {
    int i = threadIdx.x + j * 256;
    v[j] = 0.f;
    if (i < inter) {
      float g = (float)g32[(size_t)r * inter + i] * s * sg[i], u = (float)u32[(size_t)r * inter + i] * s * su[i];
      float gv = fminf(g, lim), uv = fminf(fmaxf(u, -lim), lim);
      v[j] = bf16r(gv / (1.f + expf(-gv)) * uv * wt);
    }
    m = fmaxf(m, fabsf(v[j]));
  }
  m = block_max256(m, sh);
  float inv = m > 0.f ? 127.f / m : 0.f;
#pragma unroll
  for (int j = 0; j < I8_MAXV; j++) {
    int i = threadIdx.x + j * 256;
    if (i < inter) hq[(size_t)r * inter + i] = (int8_t)rintf(v[j] * inv);
  }
  if (threadIdx.x == 0) shs[r] = m / 127.f;
}

// dense: x f32 rows [r][ldx] (cols 0..k) -> int8 y [r][k] per row, sx[r] its scale; grid n
extern "C" __global__ void quant_rows_i8(const float *x, int ldx, int8_t *y, float *sx, int k) {
  pdl_entry();
  __shared__ float sh[8];
  int r = blockIdx.x;
  const float *xr = x + (size_t)r * ldx;
  float v[I8_MAXV], m = 0.f;
#pragma unroll
  for (int j = 0; j < I8_MAXV; j++) {
    int c = threadIdx.x + j * 256;
    v[j] = c < k ? xr[c] : 0.f;
    m = fmaxf(m, fabsf(v[j]));
  }
  m = block_max256(m, sh);
  float inv = m > 0.f ? 127.f / m : 0.f;
#pragma unroll
  for (int j = 0; j < I8_MAXV; j++) {
    int c = threadIdx.x + j * 256;
    if (c < k) y[(size_t)r * k + c] = (int8_t)rintf(v[j] * inv);
  }
  if (threadIdx.x == 0) sx[r] = m / 127.f;
}

// dense: rows of a 6-bit q6.rs plane weight [rows][k] -> int8 out [r][k] + per-row scale rs[r] (dequant_q6p_f16's
// values before the f16 rounding); grid rows
extern "C" __global__ void dequant_q6p_i8_rows(const uint8_t *lo, const uint8_t *hi, const int8_t *sc, const __half *d, int8_t *out,
                                               float *rs, int k) {
  pdl_entry();
  __shared__ float sh[8];
  size_t r = blockIdx.x;
  float v[I8_MAXV], m = 0.f;
#pragma unroll
  for (int j = 0; j < I8_MAXV; j++) {
    int c = threadIdx.x + j * 256;
    v[j] = 0.f;
    if (c < k) {
      size_t g = r * k + c;
      int q = ((lo[g / 2] >> (4 * (g & 1))) & 15) | (((hi[g / 4] >> (2 * (g & 3))) & 3) << 4);
      v[j] = __half2float(d[g / 256]) * (float)sc[g / 16] * (float)(q - 32);
    }
    m = fmaxf(m, fabsf(v[j]));
  }
  m = block_max256(m, sh);
  float inv = m > 0.f ? 127.f / m : 0.f;
#pragma unroll
  for (int j = 0; j < I8_MAXV; j++) {
    int c = threadIdx.x + j * 256;
    if (c < k) out[r * k + c] = (int8_t)rintf(v[j] * inv);
  }
  if (threadIdx.x == 0) rs[r] = m / 127.f;
}

// dense epilogue in place: y [n][ldy] holds s32 GEMM results in columns 0..rows; y = s32 * sx[r] * sw[c] (f32);
// grid (ceil(rows/256), n)
extern "C" __global__ void scale_i32_rows(float *y, int ldy, int rows, const float *sx, const float *sw) {
  pdl_entry();
  int r = blockIdx.y, c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= rows) return;
  float *p = y + (size_t)r * ldy + c;
  *p = (float)*(const int *)p * sx[r] * sw[c];
}

// out[rows[r]][c] += o32[r][c] * shs[r] * sd[c] (rows distinct within one call); grid (ceil(k/256), n)
extern "C" __global__ void scatter_add_q8(const int *o32, const float *shs, const float *sd, const int *rows, float *out, int k) {
  pdl_entry();
  int r = blockIdx.y, c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c < k) out[(size_t)rows[r] * k + c] += (float)o32[(size_t)r * k + c] * shs[r] * sd[c];
}

// h (f16) = bf16(silu(min(g,lim)) * clamp(u,-lim,lim) * w[row]); g/u f32 [n][inter]; grid (ceil(inter/256), n)
extern "C" __global__ void swiglu_rows_f16(const float *g, const float *u, const float *w, __half *h, int inter, float lim) {
  pdl_entry();
  int r = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= inter) return;
  float gv = fminf(g[(size_t)r * inter + i], lim), uv = fminf(fmaxf(u[(size_t)r * inter + i], -lim), lim);
  float wt = w ? w[r] : 1.f;
  h[(size_t)r * inter + i] = __float2half(bf16r(gv / (1.f + expf(-gv)) * uv * wt));
}

// out[rows[r]] += o[r] (rows distinct within one call); grid (ceil(k/256), n)
extern "C" __global__ void scatter_add(const float *o, const int *rows, float *out, int k) {
  pdl_entry();
  int r = blockIdx.y, c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c < k) out[(size_t)rows[r] * k + c] += o[(size_t)r * k + c];
}

// engram gate for T tokens: h [T][hc][d], kv [T][(hc+1)d]; grid (hc, T), block 1024
template <class H>
__device__ __forceinline__ void engram_gate_t_body(H *h, const float *kv, const float *qk, int d, float eps) {
  pdl_entry();
  __shared__ float sh[32];
  int k = blockIdx.x, t = blockIdx.y;
  H *hk = h + ((size_t)t * 4 + k) * d;
  const float *kt = kv + (size_t)t * 5 * d;
  const float *key = kt + (size_t)k * d, *val = kt + (size_t)4 * d;
  float sh2 = 0.f, sk2 = 0.f, sd = 0.f;
  for (int i = threadIdx.x; i < d; i += blockDim.x) {
    sh2 += hv(hk[i]) * hv(hk[i]);
    sk2 += key[i] * key[i];
    sd += hv(hk[i]) * qk[k * d + i] * key[i];
  }
  sh2 = block_sum(sh2, sh);
  sk2 = block_sum(sk2, sh);
  sd = block_sum(sd, sh);
  float dt = sd * rsqrtf(sh2 / d + eps) * rsqrtf(sk2 / d + eps) * rsqrtf((float)d);
  float gt = 1.f / (1.f + expf(-copysignf(sqrtf(fmaxf(fabsf(dt), 1e-6f)), dt)));
  for (int i = threadIdx.x; i < d; i += blockDim.x) hset(hk[i], bf16r(hv(hk[i]) + gt * val[i]));
}
extern "C" __global__ void engram_gate_t(float *h, const float *kv, const float *qk, int d, float eps) { engram_gate_t_body(h, kv, qk, d, eps); }
extern "C" __global__ void engram_gate_t_hb(__nv_bfloat16 *h, const float *kv, const float *qk, int d, float eps) { engram_gate_t_body(h, kv, qk, d, eps); }

// engram_gate_t reading fp16 kv directly from a CUBLAS_COMPUTE_16F projection (LUMA_PF_ENGRAM_FP16_ACC)
template <class H>
__device__ __forceinline__ void engram_gate_t_f16_body(H *h, const __half *kv, const float *qk, int d, float eps) {
  pdl_entry();
  __shared__ float sh[32];
  int k = blockIdx.x, t = blockIdx.y;
  H *hk = h + ((size_t)t * 4 + k) * d;
  const __half *kt = kv + (size_t)t * 5 * d;
  const __half *key = kt + (size_t)k * d, *val = kt + (size_t)4 * d;
  float sh2 = 0.f, sk2 = 0.f, sd = 0.f;
  for (int i = threadIdx.x; i < d; i += blockDim.x) {
    float hi = hv(hk[i]), ki = __half2float(key[i]);
    sh2 += hi * hi;
    sk2 += ki * ki;
    sd += hi * qk[k * d + i] * ki;
  }
  sh2 = block_sum(sh2, sh);
  sk2 = block_sum(sk2, sh);
  sd = block_sum(sd, sh);
  float dt = sd * rsqrtf(sh2 / d + eps) * rsqrtf(sk2 / d + eps) * rsqrtf((float)d);
  float gt = 1.f / (1.f + expf(-copysignf(sqrtf(fmaxf(fabsf(dt), 1e-6f)), dt)));
  for (int i = threadIdx.x; i < d; i += blockDim.x) hset(hk[i], bf16r(hv(hk[i]) + gt * __half2float(val[i])));
}
extern "C" __global__ void engram_gate_t_f16(float *h, const __half *kv, const float *qk, int d, float eps) { engram_gate_t_f16_body(h, kv, qk, d, eps); }
extern "C" __global__ void engram_gate_t_f16_hb(__nv_bfloat16 *h, const __half *kv, const float *qk, int d, float eps) { engram_gate_t_f16_body(h, kv, qk, d, eps); }

// y = bf16(y) elementwise over n, plus add (y += x) variants are add_inplace / round_bf16

// decode ring <- the last W rows of a chunk: ring[(p0 + t) % W] = src[t] for t >= T - W; grid T, block 128 (hd bf16)
extern "C" __global__ void ring_scatter(const __nv_bfloat16 *src, __nv_bfloat16 *ring, int p0, int T, int W, int hd) {
  pdl_entry();
  int t = blockIdx.x;
  if (t < T - W) return;
  const __nv_bfloat16 *s = src + (size_t)t * hd;
  __nv_bfloat16 *d = ring + (size_t)((p0 + t) % W) * hd;
  for (int i = threadIdx.x; i < hd; i += blockDim.x) d[i] = s[i];
}

// strided f32 columns -> packed f16: y[r][c] = x[r * ldx + c], c < k; grid (ceil(k/256), n)
extern "C" __global__ void pack_f16(const float *x, int ldx, __half *y, int k) {
  pdl_entry();
  int r = blockIdx.y, c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c < k) y[(size_t)r * k + c] = __float2half(x[(size_t)r * ldx + c]);
}

// ---------------------------------------------------------------- Q8_0 repacked for coalesced loads
// Layout (built at upload): qs int8 [rows][k] contiguous, then d f16 [rows][k/32]. A lane loads 16 int8 at a time.
// One warp per row, 4 rows per block, T <= 8 tokens.
extern "C" __global__ void gemv_q8r(const int8_t *__restrict__ qs, const float *__restrict__ x, float *__restrict__ y,
                                    int rows, int k, int T, int ldx, int ldy, const __half *__restrict__ d) {
  pdl_entry();
  int r = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (r >= rows) return;
  const int8_t *qr = qs + (size_t)r * k;
  const __half *dr = d + (size_t)r * (k / 32);
  float acc[MAXT] = {0};
  for (int i = lane * 16; i < k; i += 512) {
    int4 raw = *(const int4 *)(qr + i);
    const int8_t *q = (const int8_t *)&raw;
    float sc = __half2float(dr[i / 32]);
    float w[16];
#pragma unroll
    for (int j = 0; j < 16; j++) w[j] = (float)q[j] * sc;
#pragma unroll
    for (int t = 0; t < MAXT; t++) {  // [qwen4exp] registers, not local memory (see gemv_q6p_sk_body)
      if (t >= T) break;
      const float4 *xp = (const float4 *)(x + (size_t)t * ldx + i);
      float4 a = xp[0], b = xp[1], c = xp[2], e = xp[3];
      acc[t] += w[0] * a.x + w[1] * a.y + w[2] * a.z + w[3] * a.w + w[4] * b.x + w[5] * b.y + w[6] * b.z + w[7] * b.w +
                w[8] * c.x + w[9] * c.y + w[10] * c.z + w[11] * c.w + w[12] * e.x + w[13] * e.y + w[14] * e.z + w[15] * e.w;
    }
  }
#pragma unroll
  for (int t = 0; t < MAXT; t++) {
    if (t >= T) break;
    float s = warp_sum(acc[t]);
    if (lane == 0) y[(size_t)t * ldy + r] = s;
  }
}

// [qwen4exp-spec2] The verify-window GEMVs' activation tiles (gemv_q8r_xs, gemv_q6p_xs; blocks of 256 threads): step s
// = columns s 512 .. + 511 of the T rows, staged in shared memory as [buf][t][j][lane] float4 (lane L's elements
// L 16 + 4j .. + 3: conflict-free reads), double-buffered. A step's tile is fetched into registers (thread element
// e = threadIdx.x + 256 u: row e / 128, float4 e % 128) before the previous step's math and stored after it, so the
// loads' latency hides behind the math.
struct XsTile {
  float4 v[MAXT / 2];
  __device__ __forceinline__ void fetch(const float *x, int ldx, int k, int T, int s) {
#pragma unroll
    for (int u = 0; u < MAXT / 2; u++) {
      const int e = threadIdx.x + u * 256, t = e >> 7, i = s * 512 + (e & 127) * 4;
      if (t < T && i < k) v[u] = *(const float4 *)(x + (size_t)t * ldx + i);
    }
  }
  __device__ __forceinline__ void put(float4 *xs4, int k, int T, int s, int buf) const {
#pragma unroll
    for (int u = 0; u < MAXT / 2; u++) {
      const int e = threadIdx.x + u * 256, t = e >> 7, f = e & 127, i = s * 512 + f * 4;
      if (t < T && i < k) xs4[((buf * T + t) * 4 + (f & 3)) * 32 + (f >> 2)] = v[u];
    }
  }
};

// [qwen4exp-spec2] gemv_q8r for verify windows (T >= 2): the T activation rows staged (XsTile) per block of 8 warps x
// 4 rows. Every row's arithmetic is gemv_q8r's. grid ceil(rows / 32), block 256, dynamic smem 2 T 2 KB.
extern "C" __global__ void __launch_bounds__(256) gemv_q8r_xs(const int8_t *__restrict__ qs, const float *__restrict__ x,
                                                              float *__restrict__ y, int rows, int k, int T, int ldx, int ldy,
                                                              const __half *__restrict__ d) {
  pdl_entry();
  extern __shared__ float4 xs4[];
  constexpr int R = 4;
  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
  const int r0 = (blockIdx.x * 8 + wid) * R;
  const int steps = (k + 511) / 512;
  float acc[R][MAXT];
#pragma unroll
  for (int q = 0; q < R; q++)
#pragma unroll
    for (int t = 0; t < MAXT; t++) acc[q][t] = 0.f;
  XsTile tile;
  tile.fetch(x, ldx, k, T, 0);
  tile.put(xs4, k, T, 0, 0);
  for (int s = 0; s < steps; s++) {
    const int buf = s & 1;
    __syncthreads();
    if (s + 1 < steps) tile.fetch(x, ldx, k, T, s + 1);
    const int i = s * 512 + lane * 16;
    if (r0 < rows && i < k) {
      float w[R][16];
#pragma unroll
      for (int q = 0; q < R; q++) {
        const size_t r = min(r0 + q, rows - 1);
        int4 raw = *(const int4 *)(qs + r * k + i);
        const int8_t *qv = (const int8_t *)&raw;
        float sc = __half2float(d[r * (k / 32) + i / 32]);
#pragma unroll
        for (int j = 0; j < 16; j++) w[q][j] = (float)qv[j] * sc;
      }
#pragma unroll
      for (int t = 0; t < MAXT; t++) {
        if (t >= T) break;
        const float4 *xp = xs4 + ((buf * T + t) * 4) * 32 + lane;
        float4 a = xp[0], b = xp[32], c = xp[64], e = xp[96];
#pragma unroll
        for (int q = 0; q < R; q++)
          acc[q][t] += w[q][0] * a.x + w[q][1] * a.y + w[q][2] * a.z + w[q][3] * a.w + w[q][4] * b.x + w[q][5] * b.y + w[q][6] * b.z + w[q][7] * b.w +
                       w[q][8] * c.x + w[q][9] * c.y + w[q][10] * c.z + w[q][11] * c.w + w[q][12] * e.x + w[q][13] * e.y + w[q][14] * e.z + w[q][15] * e.w;
      }
    }
    if (s + 1 < steps) tile.put(xs4, k, T, s + 1, buf ^ 1);
  }
  if (r0 >= rows) return;
#pragma unroll
  for (int q = 0; q < R; q++)
#pragma unroll
    for (int t = 0; t < MAXT; t++) {
      if (t >= T) break;
      float v = warp_sum(acc[q][t]);
      if (lane == 0 && r0 + q < rows) y[(size_t)t * ldy + r0 + q] = v;
    }
}

// ---------------------------------------------------------------- hc mixes split across blocks
// dots[t][i] = fn[i] . h[t] * rsqrt(mean(h[t]^2) + eps); grid (24, T), block 256
extern "C" __global__ void hc_dots(const float *fn, const float *h, float *dots, int hcd, float eps) {
  pdl_entry();
  __shared__ float sh[32];
  int i = blockIdx.x, t = blockIdx.y;
  const float *x = h + (size_t)t * hcd, *row = fn + (size_t)i * hcd;
  float ss = 0.f, acc = 0.f;
  for (int j = threadIdx.x * 4; j < hcd; j += blockDim.x * 4) {
    float4 xv = *(const float4 *)(x + j), wv = *(const float4 *)(row + j);
    ss += xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
    acc += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
  }
  ss = block_sum(ss, sh);
  acc = block_sum(acc, sh);
  if (threadIdx.x == 0) dots[t * 24 + i] = acc * rsqrtf(ss / hcd + eps);
}

// hc_dots for all 24 mixes of a token in one block (grid T): h is read once instead of 24 times. Each mix keeps
// hc_dots's per-thread accumulation order and block_sum, so the dots are identical. blockDim must match hc_dots's (256).
extern "C" __global__ void hc_dots_t(const float *fn, const float *h, float *dots, int hcd, float eps) {
  pdl_entry();
  __shared__ float sh[32];
  int t = blockIdx.y;
  const float *x = h + (size_t)t * hcd;
  float ss = 0.f, acc[24];
#pragma unroll
  for (int i = 0; i < 24; i++) acc[i] = 0.f;
  for (int j = threadIdx.x * 4; j < hcd; j += blockDim.x * 4) {
    float4 xv = *(const float4 *)(x + j);
    ss += xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
#pragma unroll
    for (int i = 0; i < 24; i++) {
      float4 wv = *(const float4 *)(fn + (size_t)i * hcd + j);
      acc[i] += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
    }
  }
  ss = block_sum(ss, sh);
  float r = rsqrtf(ss / hcd + eps);
  for (int i = 0; i < 24; i++) {
    float a = block_sum(acc[i], sh);
    if (threadIdx.x == 0) dots[t * 24 + i] = a * r;
  }
}

// hc_dots_t's per-iteration term `a.x*b.x + a.y*b.y + a.z*b.z + a.w*b.w` as nvcc contracts it there (sm_86 SASS:
// FMUL y, FFMA x, FFMA z, FFMA w, then FADD into the accumulator). Written out with _rn intrinsics so the tiled kernel
// below cannot be contracted differently (left to nvcc, its wv-held loop fused another product first in some chains).
__device__ __forceinline__ float hc_dot4(float4 a, float4 b) {
  return __fmaf_rn(a.w, b.w, __fmaf_rn(a.z, b.z, __fmaf_rn(a.x, b.x, __fmul_rn(a.y, b.y))));
}

// hc_dots_t for T tokens x M mixes per block (grid (24/M, ceil(n/T)), block 256): each fn row is read from L2 once per
// T tokens instead of once per token, and the M-mix split keeps the T*M accumulators in registers (the mix groups of a
// token block are adjacent in launch order, so h comes from DRAM once). Per (token, mix) the per-thread accumulation
// is hc_dots_t's (same j order, same contracted terms: hc_dot4), and the block reduction is block_sum's done for all
// (M+1)*T values at once: every warp's warp_sum of a value lands in sh[value][warp], then one warp sums lanes l < nw
// (others 0) of that value with warp_sum, exactly as block_sum's warp 0 does, so the dots are bit-identical
// (tests/gpu_hc_dots.rs). Tokens past n (last token block) load nothing and store nothing.
template <int T, int M, class H>
__device__ __forceinline__ void hc_dots_tok(const float *fn, const H *h, float *dots, int hcd, float eps, int n) {
  pdl_entry();
  constexpr int NV = (M + 1) * T;  // M*T accs, then T ss
  __shared__ float sh[NV * 32];
  __shared__ float fin[NV];
  int i0 = blockIdx.x * M, t0 = blockIdx.y * T, nt = min(T, n - t0);
  float ss[T], acc[T][M];
#pragma unroll
  for (int t = 0; t < T; t++) {
    ss[t] = 0.f;
#pragma unroll
    for (int i = 0; i < M; i++) acc[t][i] = 0.f;
  }
  for (int j = threadIdx.x * 4; j < hcd; j += blockDim.x * 4) {
    if constexpr (M < T) {
      // hold the M fn vectors, stream the tokens (fewer live registers when M < T)
      float4 wv[M];
#pragma unroll
      for (int i = 0; i < M; i++) wv[i] = *(const float4 *)(fn + (size_t)(i0 + i) * hcd + j);
#pragma unroll
      for (int t = 0; t < T; t++) {
        float4 xv = t < nt ? h4(h + (size_t)(t0 + t) * hcd + j) : make_float4(0.f, 0.f, 0.f, 0.f);
        ss[t] = __fadd_rn(ss[t], hc_dot4(xv, xv));
#pragma unroll
        for (int i = 0; i < M; i++) acc[t][i] = __fadd_rn(acc[t][i], hc_dot4(wv[i], xv));
      }
    } else {
      float4 xv[T];
#pragma unroll
      for (int t = 0; t < T; t++) {
        xv[t] = t < nt ? h4(h + (size_t)(t0 + t) * hcd + j) : make_float4(0.f, 0.f, 0.f, 0.f);
        ss[t] = __fadd_rn(ss[t], hc_dot4(xv[t], xv[t]));
      }
#pragma unroll
      for (int i = 0; i < M; i++) {
        float4 wv = *(const float4 *)(fn + (size_t)(i0 + i) * hcd + j);
#pragma unroll
        for (int t = 0; t < T; t++) acc[t][i] = __fadd_rn(acc[t][i], hc_dot4(wv, xv[t]));
      }
    }
  }
  int w = threadIdx.x >> 5, l = threadIdx.x & 31, nw = (blockDim.x + 31) >> 5;
#pragma unroll
  for (int t = 0; t < T; t++) {
#pragma unroll
    for (int i = 0; i < M; i++) {
      float v = warp_sum(acc[t][i]);
      if (l == 0) sh[(t * M + i) * 32 + w] = v;
    }
    float v = warp_sum(ss[t]);
    if (l == 0) sh[(M * T + t) * 32 + w] = v;
  }
  __syncthreads();
  for (int k = w; k < NV; k += nw) {
    float v = l < nw ? sh[k * 32 + l] : 0.f;
    v = warp_sum(v);
    if (l == 0) fin[k] = v;
  }
  __syncthreads();
  for (int k = threadIdx.x; k < M * nt; k += blockDim.x) {
    int t = k / M, i = k % M;
    float r = rsqrtf(fin[M * T + t] / hcd + eps);
    dots[(size_t)(t0 + t) * 24 + i0 + i] = fin[k] * r;
  }
}
#define HC_DOTS_TOK(T, M)                                                                                              \
  extern "C" __global__ void __launch_bounds__(256)                                                                    \
      hc_dots_t##T##m##M(const float *fn, const float *h, float *dots, int hcd, float eps, int n) {                   \
    hc_dots_tok<T, M>(fn, h, dots, hcd, eps, n);                                                                       \
  }                                                                                                                    \
  extern "C" __global__ void __launch_bounds__(256)                                                                    \
      hc_dots_t##T##m##M##_hb(const float *fn, const __nv_bfloat16 *h, float *dots, int hcd, float eps, int n) {      \
    hc_dots_tok<T, M>(fn, h, dots, hcd, eps, n);                                                                       \
  }
// T x M tuned on the 3090 (tests/gpu_hc_dots.rs, n = 2048 / 16384, hc_dots_t 0.583 / 4.138 ms): 12x12 0.359 / 2.690 ms,
// 16x8 0.360 / 2.971, 8x12 0.395 / 2.975, 2x24 0.463 / 3.525; 16x12 spills.
HC_DOTS_TOK(12, 12)

// pre/post/comb from the dots (Sinkhorn), one thread per token; in place on mixes [T][24]
extern "C" __global__ void hc_finish(float *mixes, const float *scale, const float *base, float hc_eps, int iters, int T) {
  pdl_entry();
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= T) return;
  const int hc = 4;
  float *o = mixes + t * 24;
  float mix[24];
  for (int j = 0; j < 24; j++) mix[j] = o[j];
  for (int j = 0; j < hc; j++) o[j] = 1.f / (1.f + expf(-(mix[j] * scale[0] + base[j]))) + hc_eps;
  for (int j = 0; j < hc; j++) o[4 + j] = 2.f / (1.f + expf(-(mix[j + hc] * scale[1] + base[j + hc])));
  float c[16];
  for (int j = 0; j < 16; j++) c[j] = mix[j + 2 * hc] * scale[2] + base[j + 2 * hc];
  for (int j = 0; j < hc; j++) {
    float mx = -INFINITY;
    for (int k = 0; k < hc; k++) mx = fmaxf(mx, c[j * hc + k]);
    float s = 0.f;
    for (int k = 0; k < hc; k++) { c[j * hc + k] = expf(c[j * hc + k] - mx); s += c[j * hc + k]; }
    for (int k = 0; k < hc; k++) c[j * hc + k] = c[j * hc + k] / s + hc_eps;
  }
  for (int k = 0; k < hc; k++) {
    float s = 0.f;
    for (int j = 0; j < hc; j++) s += c[j * hc + k];
    for (int j = 0; j < hc; j++) c[j * hc + k] /= s + hc_eps;
  }
  for (int it = 0; it < iters - 1; it++) {
    for (int j = 0; j < hc; j++) {
      float s = 0.f;
      for (int k = 0; k < hc; k++) s += c[j * hc + k];
      for (int k = 0; k < hc; k++) c[j * hc + k] /= s + hc_eps;
    }
    for (int k = 0; k < hc; k++) {
      float s = 0.f;
      for (int j = 0; j < hc; j++) s += c[j * hc + k];
      for (int j = 0; j < hc; j++) c[j * hc + k] /= s + hc_eps;
    }
  }
  for (int j = 0; j < 16; j++) o[8 + j] = c[j];
}

// Q8_0 repacked, 4 rows per warp: one load of x serves 4 rows (x traffic was 4x the weight traffic at 1 row/warp).
// block 128 = 4 warps = 16 rows. T <= 8.
extern "C" __global__ void gemv_q8r4(const int8_t *__restrict__ qs, const float *__restrict__ x, float *__restrict__ y,
                                     int rows, int k, int T, int ldx, int ldy, const __half *__restrict__ d) {
  pdl_entry();
  int r0 = (blockIdx.x * 4 + (threadIdx.x >> 5)) * 4, lane = threadIdx.x & 31;
  if (r0 >= rows) return;
  int nr = min(4, rows - r0);
  float acc[MAXT][4];
#pragma unroll
  for (int t = 0; t < MAXT; t++)
#pragma unroll
    for (int j = 0; j < 4; j++) acc[t][j] = 0.f;
  int nb = k / 32;
  for (int i = lane * 16; i < k; i += 512) {
    float w[4][16];
#pragma unroll
    for (int j = 0; j < 4; j++) {
      if (j < nr) {
        int4 raw = __ldg((const int4 *)(qs + (size_t)(r0 + j) * k + i));
        const int8_t *q = (const int8_t *)&raw;
        float sc = __half2float(d[(size_t)(r0 + j) * nb + i / 32]);
#pragma unroll
        for (int e = 0; e < 16; e++) w[j][e] = (float)q[e] * sc;
      } else {
#pragma unroll
        for (int e = 0; e < 16; e++) w[j][e] = 0.f;
      }
    }
    for (int t = 0; t < T; t++) {
      const float4 *xp = (const float4 *)(x + (size_t)t * ldx + i);
      float xv[16];
      *(float4 *)&xv[0] = xp[0];
      *(float4 *)&xv[4] = xp[1];
      *(float4 *)&xv[8] = xp[2];
      *(float4 *)&xv[12] = xp[3];
#pragma unroll
      for (int j = 0; j < 4; j++) {
        float s = 0.f;
#pragma unroll
        for (int e = 0; e < 16; e++) s += w[j][e] * xv[e];
        acc[t][j] += s;
      }
    }
  }
  for (int t = 0; t < T; t++)
#pragma unroll
    for (int j = 0; j < 4; j++) {
      float s = warp_sum(acc[t][j]);
      if (lane == 0 && j < nr) y[(size_t)t * ldy + r0 + j] = s;
    }
}

// hc_finish with one warp per token: lane (j*4+k) owns comb[j][k]; row/col sums by shuffles
extern "C" __global__ void hc_finish_w(float *mixes, const float *scale, const float *base, float hc_eps, int iters, int T) {
  pdl_entry();
  int t = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (t >= T) return;
  float *o = mixes + t * 24;
  float m = lane < 24 ? o[lane] : 0.f;
  __syncwarp();
  if (lane < 4) o[lane] = 1.f / (1.f + expf(-(m * scale[0] + base[lane]))) + hc_eps;
  else if (lane < 8) o[lane] = 2.f / (1.f + expf(-(m * scale[1] + base[lane])));
  // comb lanes 8..23 -> index c = lane - 8 = j*4 + k; work in lanes 0..15 via a shuffle
  float c = __shfl_sync(0xffffffff, m, (lane & 15) + 8) * scale[2] + base[(lane & 15) + 8];
  // row softmax over k (groups of 4 lanes)
  float mx = c;
  mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 1));
  mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 2));
  c = expf(c - mx);
  float s = c + __shfl_xor_sync(0xffffffff, c, 1);
  s += __shfl_xor_sync(0xffffffff, s, 2);
  c = c / s + hc_eps;
  // column normalize (lanes with the same k: xor 4, 8)
  s = c + __shfl_xor_sync(0xffffffff, c, 4);
  s += __shfl_xor_sync(0xffffffff, s, 8);
  c = c / (s + hc_eps);
  for (int it = 0; it < iters - 1; it++) {
    s = c + __shfl_xor_sync(0xffffffff, c, 1);
    s += __shfl_xor_sync(0xffffffff, s, 2);
    c = c / (s + hc_eps);
    s = c + __shfl_xor_sync(0xffffffff, c, 4);
    s += __shfl_xor_sync(0xffffffff, s, 8);
    c = c / (s + hc_eps);
  }
  __syncwarp();
  if (lane < 16) o[8 + lane] = c;
}
// Decode hc mixes (T >= 1): hc_reduce + hc_finish_w in one warp per row (grid T, block 32), the same sums and Sinkhorn order.
extern "C" __global__ void hc_reduce_finish(const float *__restrict__ part, float *__restrict__ mixes,
                                            const float *__restrict__ scale, const float *__restrict__ base,
                                            int hcd, int S, float eps, float hc_eps, int iters) {
  pdl_entry();
  const int row = blockIdx.x, lane = threadIdx.x & 31;
  part += (size_t)row * 25 * S;
  mixes += (size_t)row * 24;
  float ss = 0.f;
  for (int s = 0; s < S; s++) ss += part[((size_t)24) * S + s];
  float r = rsqrtf(ss / hcd + eps);
  if (lane < 24) {
    float acc = 0.f;
    for (int s = 0; s < S; s++) acc += part[(size_t)lane * S + s];
    mixes[lane] = acc * r;
  }
  __syncwarp();
  float m = lane < 24 ? mixes[lane] : 0.f;
  __syncwarp();
  if (lane < 4) mixes[lane] = 1.f / (1.f + expf(-(m * scale[0] + base[lane]))) + hc_eps;
  else if (lane < 8) mixes[lane] = 2.f / (1.f + expf(-(m * scale[1] + base[lane])));
  float c = __shfl_sync(0xffffffffu, m, (lane & 15) + 8) * scale[2] + base[(lane & 15) + 8];
  float mx = c;
  mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
  mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
  c = expf(c - mx);
  float s = c + __shfl_xor_sync(0xffffffffu, c, 1);
  s += __shfl_xor_sync(0xffffffffu, s, 2);
  c = c / s + hc_eps;
  s = c + __shfl_xor_sync(0xffffffffu, c, 4);
  s += __shfl_xor_sync(0xffffffffu, s, 8);
  c = c / (s + hc_eps);
  for (int it = 0; it < iters - 1; it++) {
    s = c + __shfl_xor_sync(0xffffffffu, c, 1);
    s += __shfl_xor_sync(0xffffffffu, s, 2);
    c = c / (s + hc_eps);
    s = c + __shfl_xor_sync(0xffffffffu, c, 4);
    s += __shfl_xor_sync(0xffffffffu, s, 8);
    c = c / (s + hc_eps);
  }
  __syncwarp();
  if (lane < 16) mixes[8 + lane] = c;
}

// Q8_0 repacked, one row per warp, 4 independent 16-byte loads in flight per lane (latency hiding).
extern "C" __global__ void __launch_bounds__(128) gemv_q8u(const int8_t *__restrict__ qs, const float *__restrict__ x,
                                                           float *__restrict__ y, int rows, int k, int T, int ldx, int ldy,
                                                           const __half *__restrict__ d) {
  pdl_entry();
  int r = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (r >= rows) return;
  const int8_t *qr = qs + (size_t)r * k;
  const __half *dr = d + (size_t)r * (k / 32);
  float acc[MAXT] = {0};
  int i = lane * 16;
  for (; i + 3 * 512 < k; i += 4 * 512) {
    int4 raw[4];
    float sc[4];
#pragma unroll
    for (int u = 0; u < 4; u++) {
      raw[u] = __ldg((const int4 *)(qr + i + u * 512));
      sc[u] = __half2float(dr[(i + u * 512) / 32]);
    }
#pragma unroll
    for (int u = 0; u < 4; u++) {
      const int8_t *q = (const int8_t *)&raw[u];
      int ii = i + u * 512;
      for (int t = 0; t < T; t++) {
        const float4 *xp = (const float4 *)(x + (size_t)t * ldx + ii);
        float4 a = xp[0], b = xp[1], c = xp[2], e = xp[3];
        acc[t] += sc[u] * (q[0] * a.x + q[1] * a.y + q[2] * a.z + q[3] * a.w + q[4] * b.x + q[5] * b.y + q[6] * b.z +
                           q[7] * b.w + q[8] * c.x + q[9] * c.y + q[10] * c.z + q[11] * c.w + q[12] * e.x + q[13] * e.y +
                           q[14] * e.z + q[15] * e.w);
      }
    }
  }
  for (; i < k; i += 512) {
    int4 raw = __ldg((const int4 *)(qr + i));
    const int8_t *q = (const int8_t *)&raw;
    float sc = __half2float(dr[i / 32]);
    for (int t = 0; t < T; t++) {
      const float4 *xp = (const float4 *)(x + (size_t)t * ldx + i);
      float4 a = xp[0], b = xp[1], c = xp[2], e = xp[3];
      acc[t] += sc * (q[0] * a.x + q[1] * a.y + q[2] * a.z + q[3] * a.w + q[4] * b.x + q[5] * b.y + q[6] * b.z +
                      q[7] * b.w + q[8] * c.x + q[9] * c.y + q[10] * c.z + q[11] * c.w + q[12] * e.x + q[13] * e.y +
                      q[14] * e.z + q[15] * e.w);
    }
  }
  for (int t = 0; t < T; t++) {
    float s = warp_sum(acc[t]);
    if (lane == 0) y[(size_t)t * ldy + r] = s;
  }
}

// Q8_0 repacked with grouped input: row r reads x + (r / rpg) * xgs (the block-diagonal wo_a in one launch)
extern "C" __global__ void gemv_q8g(const int8_t *__restrict__ qs, const float *__restrict__ x, float *__restrict__ y,
                                    int rows, int k, int rpg, int xgs, const __half *__restrict__ d) {
  pdl_entry();
  int r = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (r >= rows) return;
  const int8_t *qr = qs + (size_t)r * k;
  const __half *dr = d + (size_t)r * (k / 32);
  const float *xr = x + (size_t)(r / rpg) * xgs;
  float acc = 0.f;
  for (int i = lane * 16; i < k; i += 512) {
    int4 raw = __ldg((const int4 *)(qr + i));
    const int8_t *q = (const int8_t *)&raw;
    const float4 *xp = (const float4 *)(xr + i);
    float4 a = xp[0], b = xp[1], c = xp[2], e = xp[3];
    acc += __half2float(dr[i / 32]) * (q[0] * a.x + q[1] * a.y + q[2] * a.z + q[3] * a.w + q[4] * b.x + q[5] * b.y +
                                       q[6] * b.z + q[7] * b.w + q[8] * c.x + q[9] * c.y + q[10] * c.z + q[11] * c.w +
                                       q[12] * e.x + q[13] * e.y + q[14] * e.z + q[15] * e.w);
  }
  acc = warp_sum(acc);
  if (lane == 0) y[r] = acc;
}

// multi-block hc_pre / hc_post for one token: grid ceil(d/256)
extern "C" __global__ void hc_pre_mb(const float *h, const float *mixes, int moff, float *y, int d) {
  pdl_entry();
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= d) return;
  const float *m = mixes + moff;
  y[i] = bf16r(m[0] * h[i] + m[1] * h[d + i] + m[2] * h[2 * d + i] + m[3] * h[3 * d + i]);
}
extern "C" __global__ void hc_post_mb(float *h, const float *x, const float *mixes, int d) {
  pdl_entry();
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= d) return;
  const float *m = mixes;
  float r0 = h[i], r1 = h[d + i], r2 = h[2 * d + i], r3 = h[3 * d + i], xv = x[i];
#pragma unroll
  for (int k = 0; k < 4; k++) h[k * d + i] = bf16r(m[4 + k] * xv + m[8 + k] * r0 + m[12 + k] * r1 + m[16 + k] * r2 + m[20 + k] * r3);
}
// hc_post_mb then hc_pre_mb (moff 0) on the same mixes, one launch: the new streams written to h and
// collapsed into y from registers (the values hc_pre_mb reads back)
extern "C" __global__ void hc_post_pre_mb(float *h, const float *x, const float *mixes, float *y, int d) {
  pdl_entry();
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= d) return;
  const float *m = mixes;
  float r0 = h[i], r1 = h[d + i], r2 = h[2 * d + i], r3 = h[3 * d + i], xv = x[i], n[4];
#pragma unroll
  for (int k = 0; k < 4; k++) {
    n[k] = bf16r(m[4 + k] * xv + m[8 + k] * r0 + m[12 + k] * r1 + m[16 + k] * r2 + m[20 + k] * r3);
    h[k * d + i] = n[k];
  }
  y[i] = bf16r(m[0] * n[0] + m[1] * n[1] + m[2] * n[2] + m[3] * n[3]);
}

extern "C" __global__ void to_bf16(const float *x, __nv_bfloat16 *y, int n) {
  pdl_entry();
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = __float2bfloat16(x[i]);
}

// gather f16 rows by index: y[r] = x[rows[r]] (x already f16); grid (ceil(k/256), n)
extern "C" __global__ void gather_h(const __half *x, const int *rows, __half *y, int k) {
  pdl_entry();
  int r = blockIdx.y, c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c < k) y[(size_t)r * k + c] = x[(size_t)rows[r] * k + c];
}

// ---------------------------------------------------------------- split-K GEMV for matrices with few rows
// One block (4 warps) per row; the warps split k and reduce through shared memory. T <= 8.
template <int TY>
__device__ __forceinline__ float load_w(const void *w, size_t i);
template <> __device__ __forceinline__ float load_w<1>(const void *w, size_t i) { return __half2float(((const __half *)w)[i]); }
template <> __device__ __forceinline__ float load_w<30>(const void *w, size_t i) { return __bfloat162float(((const __nv_bfloat16 *)w)[i]); }
template <> __device__ __forceinline__ float load_w<0>(const void *w, size_t i) { return ((const float *)w)[i]; }

template <int TY>
__device__ void gemv_sk_plain(const void *w, const float *x, float *y, int rows, int k, int T, int ldx, int ldy) {
  __shared__ float red[4][MAXT];
  int r = blockIdx.x, wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
  float acc[MAXT] = {0};
  size_t base = (size_t)r * k;
  for (int i = threadIdx.x * 4; i < k; i += blockDim.x * 4) {
    float w0 = load_w<TY>(w, base + i), w1 = load_w<TY>(w, base + i + 1), w2 = load_w<TY>(w, base + i + 2), w3 = load_w<TY>(w, base + i + 3);
#pragma unroll
    for (int t = 0; t < MAXT; t++) {  // [qwen4exp] registers, not local memory (see gemv_q6p_sk_body)
      if (t >= T) break;
      float4 a = *(const float4 *)(x + (size_t)t * ldx + i);
      acc[t] += w0 * a.x + w1 * a.y + w2 * a.z + w3 * a.w;
    }
  }
#pragma unroll
  for (int t = 0; t < MAXT; t++) {
    if (t >= T) break;
    float s = warp_sum(acc[t]);
    if (lane == 0) red[wid][t] = s;
  }
  __syncthreads();
  if (threadIdx.x < T) y[(size_t)threadIdx.x * ldy + r] = red[0][threadIdx.x] + red[1][threadIdx.x] + red[2][threadIdx.x] + red[3][threadIdx.x];
}
extern "C" __global__ void gemv_f16_sk(const void *w, const float *x, float *y, int rows, int k, int T, int ldx, int ldy) {
  pdl_entry(); gemv_sk_plain<1>(w, x, y, rows, k, T, ldx, ldy); }
extern "C" __global__ void gemv_bf16_sk(const void *w, const float *x, float *y, int rows, int k, int T, int ldx, int ldy) {
  pdl_entry(); gemv_sk_plain<30>(w, x, y, rows, k, T, ldx, ldy); }
// one token (decode): T a literal 1 (see gemv_q6p1)
extern "C" __global__ void gemv_f16_sk1(const void *w, const float *x, float *y, int rows, int k) {
  pdl_entry(); gemv_sk_plain<1>(w, x, y, rows, k, 1, k, rows); }
extern "C" __global__ void gemv_bf16_sk1(const void *w, const float *x, float *y, int rows, int k) {
  pdl_entry(); gemv_sk_plain<30>(w, x, y, rows, k, 1, k, rows); }
// Lookahead: gate_w x and the low-rank V x in one launch (both BF16 matrices over the same x). Grid rows0 + rows1,
// block 128, the same per-row reduction as gemv_bf16_sk1; the predictions only choose CPU prefetches.
extern "C" __global__ void gemv_bf16_pair(const void *w0, const void *w1, const float *__restrict__ x, float *__restrict__ y0,
                                          float *__restrict__ y1, int rows0, int rows1, int k) {
  pdl_entry();
  __shared__ float red[4];
  const int r = blockIdx.x, wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const bool second = r >= rows0;
  const void *w = second ? w1 : w0;
  const int rr = second ? r - rows0 : r;
  float *y = second ? y1 : y0;
  float acc = 0.f;
  const size_t base = (size_t)rr * k;
  for (int i = threadIdx.x * 4; i < k; i += blockDim.x * 4) {
    float w0v = __bfloat162float(((const __nv_bfloat16 *)w)[base + i]);
    float w1v = __bfloat162float(((const __nv_bfloat16 *)w)[base + i + 1]);
    float w2v = __bfloat162float(((const __nv_bfloat16 *)w)[base + i + 2]);
    float w3v = __bfloat162float(((const __nv_bfloat16 *)w)[base + i + 3]);
    float4 a = *(const float4 *)(x + i);
    acc += w0v * a.x + w1v * a.y + w2v * a.z + w3v * a.w;
  }
  float s = warp_sum(acc);
  if (lane == 0) red[wid] = s;
  __syncthreads();
  if (threadIdx.x == 0) y[rr] = red[0] + red[1] + red[2] + red[3];
}
// Multi-row lookahead pair GEMV (T <= 4): gate_w @ x and optional V @ x in one launch, vectorized L1::no_allocate weight loads.
extern "C" __global__ void __launch_bounds__(128) gemv_bf16_pair_rows(const __nv_bfloat16 *__restrict__ w0,
                                                                      const __nv_bfloat16 *__restrict__ w1,
                                                                      const float *__restrict__ x, float *__restrict__ y0,
                                                                      float *__restrict__ y1, int rows0, int rows1,
                                                                      int k, int T) {
  pdl_entry();
  __shared__ float red[4][4];
  const int r = blockIdx.x, wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const bool second = r >= rows0;
  const __nv_bfloat16 *w = second ? w1 : w0;
  const int rr = second ? r - rows0 : r;
  const int ldy = second ? rows1 : rows0;
  float *y = second ? y1 : y0;
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  const size_t base = (size_t)rr * k;
  for (int i = threadIdx.x * 4; i < k; i += 512) {
    uint2 raw;
    asm("ld.global.nc.L1::no_allocate.v2.u32 {%0, %1}, [%2];" : "=r"(raw.x), "=r"(raw.y) : "l"(w + base + i));
    const __nv_bfloat16 *hw = (const __nv_bfloat16 *)&raw;
    const float w0v = __bfloat162float(hw[0]), w1v = __bfloat162float(hw[1]);
    const float w2v = __bfloat162float(hw[2]), w3v = __bfloat162float(hw[3]);
#pragma unroll
    for (int t = 0; t < 4; t++) {
      if (t >= T) break;
      const float4 a = *(const float4 *)(x + (size_t)t * k + i);
      acc[t] += w0v * a.x + w1v * a.y + w2v * a.z + w3v * a.w;
    }
  }
#pragma unroll
  for (int t = 0; t < 4; t++) {
    if (t >= T) break;
    const float s = warp_sum(acc[t]);
    if (lane == 0) red[t][wid] = s;
  }
  __syncthreads();
  if (threadIdx.x < T) y[(size_t)threadIdx.x * ldy + rr] = red[threadIdx.x][0] + red[threadIdx.x][1] + red[threadIdx.x][2] + red[threadIdx.x][3];
}
extern "C" __global__ void gemv_f32_sk(const void *w, const float *x, float *y, int rows, int k, int T, int ldx, int ldy) {
  pdl_entry(); gemv_sk_plain<0>(w, x, y, rows, k, T, ldx, ldy); }

extern "C" __global__ void gemv_q8r_sk(const int8_t *__restrict__ qs, const float *__restrict__ x, float *__restrict__ y, int rows,
                                       int k, int T, int ldx, int ldy, const __half *__restrict__ d) {
  pdl_entry();
  __shared__ float red[4][MAXT];
  int r = blockIdx.x, wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int8_t *qr = qs + (size_t)r * k;
  const __half *dr = d + (size_t)r * (k / 32);
  float acc[MAXT] = {0};
  for (int i = threadIdx.x * 16; i < k; i += blockDim.x * 16) {
    int4 raw = __ldg((const int4 *)(qr + i));
    const int8_t *q = (const int8_t *)&raw;
    float sc = __half2float(dr[i / 32]);
#pragma unroll
    for (int t = 0; t < MAXT; t++) {  // [qwen4exp] registers, not local memory (see gemv_q6p_sk_body)
      if (t >= T) break;
      const float4 *xp = (const float4 *)(x + (size_t)t * ldx + i);
      float4 a = xp[0], b = xp[1], c = xp[2], e = xp[3];
      acc[t] += sc * (q[0] * a.x + q[1] * a.y + q[2] * a.z + q[3] * a.w + q[4] * b.x + q[5] * b.y + q[6] * b.z + q[7] * b.w +
                      q[8] * c.x + q[9] * c.y + q[10] * c.z + q[11] * c.w + q[12] * e.x + q[13] * e.y + q[14] * e.z + q[15] * e.w);
    }
  }
#pragma unroll
  for (int t = 0; t < MAXT; t++) {
    if (t >= T) break;
    float s = warp_sum(acc[t]);
    if (lane == 0) red[wid][t] = s;
  }
  __syncthreads();
  if (threadIdx.x < T) y[(size_t)threadIdx.x * ldy + r] = red[0][threadIdx.x] + red[1][threadIdx.x] + red[2][threadIdx.x] + red[3][threadIdx.x];
}

// hc dots in more blocks: part[t][i][s] for rows i < 24 (dot) and i = 24 (sum of squares), S splits of hcd.
// grid (25, T, S), block 256
extern "C" __global__ void hc_part(const float *fn, const float *h, float *part, int hcd, int S) {
  pdl_entry();
  __shared__ float sh[32];
  int i = blockIdx.x, t = blockIdx.y, sp = blockIdx.z;
  int chunk = hcd / S, j0 = sp * chunk;
  const float *x = h + (size_t)t * hcd + j0;
  float acc = 0.f;
  if (i < 24) {
    const float *row = fn + (size_t)i * hcd + j0;
    for (int j = threadIdx.x * 4; j < chunk; j += blockDim.x * 4) {
      float4 xv = *(const float4 *)(x + j), wv = *(const float4 *)(row + j);
      acc += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
    }
  } else {
    for (int j = threadIdx.x * 4; j < chunk; j += blockDim.x * 4) {
      float4 xv = *(const float4 *)(x + j);
      acc += xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
    }
  }
  acc = block_sum(acc, sh);
  if (threadIdx.x == 0) part[((size_t)t * 25 + i) * S + sp] = acc;
}

// mixes[t][i] = sum_s part[t][i] * rsqrt(sum_s part[t][24] / hcd + eps); grid T, block 32
extern "C" __global__ void hc_reduce(const float *part, float *mixes, int hcd, int S, float eps) {
  pdl_entry();
  int t = blockIdx.x, i = threadIdx.x;
  float ss = 0.f;
  for (int s = 0; s < S; s++) ss += part[((size_t)t * 25 + 24) * S + s];
  float r = rsqrtf(ss / hcd + eps);
  if (i < 24) {
    float acc = 0.f;
    for (int s = 0; s < S; s++) acc += part[((size_t)t * 25 + i) * S + s];
    mixes[t * 24 + i] = acc * r;
  }
}

// ---------------------------------------------------------------- 6-bit dense weights (q6.rs plane layout)
// Per row r: lo nibbles at lo + r*k/2, hi 2-bit codes at hi + r*k/4, int8 sub-scales at sc + r*k/16, f16 at d + r*k/256.
// A lane takes 16 consecutive weights per step, one sub-scale (8 B of nibbles + 4 B of high bits; the
// gemv_q8r shape: the earlier 32-per-lane version held 32 decoded floats and ran latency-bound at ~40% of the
// bandwidth). Four 6-bit codes per 32-bit op: lo word q holds elements 8q..8q+7 (even ones in the low nibbles), their
// high bits are hi bytes 2q, 2q+1, spread to [h0, h0, h1, h1] and moved to bits 4-5 of each element's byte; bytes ->
// floats through the 2^23 mantissa (no I2F). T <= 8.
// gemv_q6p_sk: one block per row, the 4 warps splitting k (few rows).
__device__ __forceinline__ void gemv_q6p_sk_body(const uint8_t *__restrict__ lo, const float *__restrict__ x, float *__restrict__ y,
                                                 int rows, int k, int T, int ldx, int ldy, const uint8_t *__restrict__ hi,
                                                 const int8_t *__restrict__ sc, const __half *__restrict__ d) {
  __shared__ float red[4][MAXT];
  int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
  int r = blockIdx.x;
  if (r >= rows) return;
  const uint8_t *lr = lo + (size_t)r * (k / 2), *hr = hi + (size_t)r * (k / 4);
  const int8_t *sr = sc + (size_t)r * (k / 16);
  const __half *dr = d + (size_t)r * (k / 256);
  float acc[MAXT] = {0};
#pragma unroll 2
  for (int i = threadIdx.x * 16; i < k; i += blockDim.x * 16) {
    uint2 l8 = __ldg((const uint2 *)(lr + i / 2));
    uint32_t h4 = __ldg((const uint32_t *)(hr + i / 4));
    float s = __half2float(dr[i / 256]) * (float)sr[i / 16];
    float w[16];
#pragma unroll
    for (int q = 0; q < 2; q++) {
      uint32_t L = q ? l8.y : l8.x, hx = __byte_perm(h4, 0, q ? 0x3322 : 0x1100);
      uint32_t ce = (L & 0x0F0F0F0Fu) | ((hx << 4) & 0x00300030u) | (hx & 0x30003000u);
      uint32_t co = ((L >> 4) & 0x0F0F0F0Fu) | ((hx << 2) & 0x00300030u) | ((hx >> 2) & 0x30003000u);
#pragma unroll
      for (int j = 0; j < 4; j++) {
        w[8 * q + 2 * j] = __int_as_float(__byte_perm(ce, 0x4B000000u, 0x7440 | j)) - 8388640.f;
        w[8 * q + 2 * j + 1] = __int_as_float(__byte_perm(co, 0x4B000000u, 0x7440 | j)) - 8388640.f;
      }
    }
    // [qwen4exp] unrolled to MAXT with a uniform guard: acc stays in registers (a runtime-T loop indexes it in local
    // memory, so the kernel's time grew with T); each token's arithmetic is unchanged
#pragma unroll
    for (int t = 0; t < MAXT; t++) {
      if (t >= T) break;
      const float4 *xp = (const float4 *)(x + (size_t)t * ldx + i);
      float4 a = xp[0], b = xp[1], c = xp[2], e = xp[3];
      acc[t] += s * (w[0] * a.x + w[1] * a.y + w[2] * a.z + w[3] * a.w + w[4] * b.x + w[5] * b.y + w[6] * b.z + w[7] * b.w +
                     w[8] * c.x + w[9] * c.y + w[10] * c.z + w[11] * c.w + w[12] * e.x + w[13] * e.y + w[14] * e.z + w[15] * e.w);
    }
  }
#pragma unroll
  for (int t = 0; t < MAXT; t++) {
    if (t >= T) break;
    float v = warp_sum(acc[t]);
    if (lane == 0) red[wid][t] = v;
  }
  __syncthreads();
  if (threadIdx.x < T) y[(size_t)threadIdx.x * ldy + r] = red[0][threadIdx.x] + red[1][threadIdx.x] + red[2][threadIdx.x] + red[3][threadIdx.x];
}

// gemv_q6p / gemv_q6g: one warp per row, the lane taking every 32nd 16-weight step. R rows per warp (4
// warps per block): each lane's x values loaded once for R rows (one row per warp read x per row: 4 B of activations
// per 0.8 B of weights), weights streamed past L1 (no allocation, so x stays cached). Every row's arithmetic is the one
// row per warp version's (same lanes, steps, expression, warp_sum), so the outputs are bit-identical; 32768 x 1024 at
// DRAM speed 22.5 -> 19.8 us, 4096 x 8192 20.3 -> 19.5, grouped 8192 x 4096 21.7 -> 17.4 (RTX 5090).
__device__ __forceinline__ uint2 ldg_na_u2(const void *p) {
  uint2 v;
  asm("ld.global.nc.L1::no_allocate.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
  return v;
}
__device__ __forceinline__ uint32_t ldg_na_u1(const void *p) {
  uint32_t v;
  asm("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}
template <int R, bool RND>
__device__ __forceinline__ void gemv_q6p_rows(const uint8_t *__restrict__ lo, const float *__restrict__ x, float *__restrict__ y,
                                              int rows, int k, int T, int ldx, int ldy, const uint8_t *__restrict__ hi,
                                              const int8_t *__restrict__ sc, const __half *__restrict__ d, int rpg) {
  int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
  int r0 = (blockIdx.x * 4 + wid) * R;
  if (r0 >= rows) return;
  if (rpg > 0) x += (size_t)(r0 / rpg) * k;  // grouped: R divides rpg, so the R rows share x
  float acc[R][MAXT];
#pragma unroll
  for (int q = 0; q < R; q++)
    for (int t = 0; t < MAXT; t++) acc[q][t] = 0.f;
#pragma unroll 2
  for (int i = lane * 16; i < k; i += 32 * 16) {
    float w[R][16], s[R];
#pragma unroll
    for (int q = 0; q < R; q++) {
      size_t r = min(r0 + q, rows - 1);
      uint2 l8 = ldg_na_u2(lo + r * (k / 2) + i / 2);
      uint32_t h4 = ldg_na_u1(hi + r * (k / 4) + i / 4);
      s[q] = __half2float(d[r * (k / 256) + i / 256]) * (float)sc[r * (k / 16) + i / 16];
#pragma unroll
      for (int p = 0; p < 2; p++) {
        uint32_t L = p ? l8.y : l8.x, hx = __byte_perm(h4, 0, p ? 0x3322 : 0x1100);
        uint32_t ce = (L & 0x0F0F0F0Fu) | ((hx << 4) & 0x00300030u) | (hx & 0x30003000u);
        uint32_t co = ((L >> 4) & 0x0F0F0F0Fu) | ((hx << 2) & 0x00300030u) | ((hx >> 2) & 0x30003000u);
#pragma unroll
        for (int j = 0; j < 4; j++) {
          w[q][8 * p + 2 * j] = __int_as_float(__byte_perm(ce, 0x4B000000u, 0x7440 | j)) - 8388640.f;
          w[q][8 * p + 2 * j + 1] = __int_as_float(__byte_perm(co, 0x4B000000u, 0x7440 | j)) - 8388640.f;
        }
      }
    }
#pragma unroll
    for (int t = 0; t < MAXT; t++) {  // [qwen4exp] registers, not local memory (see gemv_q6p_sk_body)
      if (t >= T) break;
      const float4 *xp = (const float4 *)(x + (size_t)t * ldx + i);
      float4 a = xp[0], b = xp[1], c = xp[2], e = xp[3];
#pragma unroll
      for (int q = 0; q < R; q++)
        acc[q][t] += s[q] * (w[q][0] * a.x + w[q][1] * a.y + w[q][2] * a.z + w[q][3] * a.w + w[q][4] * b.x + w[q][5] * b.y + w[q][6] * b.z + w[q][7] * b.w +
                             w[q][8] * c.x + w[q][9] * c.y + w[q][10] * c.z + w[q][11] * c.w + w[q][12] * e.x + w[q][13] * e.y + w[q][14] * e.z + w[q][15] * e.w);
    }
  }
#pragma unroll
  for (int q = 0; q < R; q++)
#pragma unroll
    for (int t = 0; t < MAXT; t++) {
      if (t >= T) break;
      float v = warp_sum(acc[q][t]);
      if (lane == 0 && r0 + q < rows) y[(size_t)t * ldy + r0 + q] = RND ? bf16r(v) : v;
    }
}
extern "C" __global__ void gemv_q6p(const uint8_t *__restrict__ lo, const float *__restrict__ x, float *__restrict__ y, int rows,
                                    int k, int T, int ldx, int ldy, const uint8_t *__restrict__ hi, const int8_t *__restrict__ sc,
                                    const __half *__restrict__ d) {
  pdl_entry();
  gemv_q6p_rows<2, false>(lo, x, y, rows, k, T, ldx, ldy, hi, sc, d, 0);
}
// grouped (the attention output's o_a, as gemv_q8g): row r reads x + (r / rpg) * k, one token. Outputs
// bf16-rounded (the round_bf16 launch that followed it).
extern "C" __global__ void gemv_q6g(const uint8_t *__restrict__ lo, const float *__restrict__ x, float *__restrict__ y, int rows,
                                    int k, int rpg, const uint8_t *__restrict__ hi, const int8_t *__restrict__ sc,
                                    const __half *__restrict__ d) {
  pdl_entry();
  gemv_q6p_rows<2, true>(lo, x, y, rows, k, 1, k, rows, hi, sc, d, rpg);
}
extern "C" __global__ void gemv_q6p_sk(const uint8_t *__restrict__ lo, const float *__restrict__ x, float *__restrict__ y, int rows,
                                       int k, int T, int ldx, int ldy, const uint8_t *__restrict__ hi, const int8_t *__restrict__ sc,
                                       const __half *__restrict__ d) {
  pdl_entry();
  gemv_q6p_sk_body(lo, x, y, rows, k, T, ldx, ldy, hi, sc, d);
}
// one token (decode): with T a literal 1 the compiler keeps a single accumulator per row in registers
// (gemv_q6p: 80 registers and a 64-byte stack frame -> fewer, so more warps per SM); each row's arithmetic is the
// T-generic kernel's (same lanes, steps, expression, reduction)
extern "C" __global__ void gemv_q6p1(const uint8_t *__restrict__ lo, const float *__restrict__ x, float *__restrict__ y, int rows,
                                     int k, const uint8_t *__restrict__ hi, const int8_t *__restrict__ sc, const __half *__restrict__ d) {
  pdl_entry();
  gemv_q6p_rows<2, false>(lo, x, y, rows, k, 1, k, rows, hi, sc, d, 0);
}
extern "C" __global__ void gemv_q6p_sk1(const uint8_t *__restrict__ lo, const float *__restrict__ x, float *__restrict__ y, int rows,
                                        int k, const uint8_t *__restrict__ hi, const int8_t *__restrict__ sc, const __half *__restrict__ d) {
  pdl_entry();
  gemv_q6p_sk_body(lo, x, y, rows, k, 1, k, rows, hi, sc, d);
}

// [qwen4exp-spec2] gemv_q6p for verify windows (T >= 2): the T activation rows are staged in shared memory per block,
// one 512-weight step at a time (XsTile, defined at gemv_q8r_xs), and shared by the block's 8 warps x Q6XS_R rows
// (gemv_q6p read them per warp of 2 rows, mostly from L2: at T = 8 that traffic, 16 B a weight, set its time, 4x the
// T = 1 time). Every row's arithmetic is gemv_q6p's (same lanes, steps, expression, warp_sum), so the outputs are
// bit-identical. grid ceil(rows / (8 Q6XS_R)), block 256, dynamic smem 2 T 2 KB.
#define Q6XS_R 4
extern "C" __global__ void __launch_bounds__(256) gemv_q6p_xs(const uint8_t *__restrict__ lo, const float *__restrict__ x,
                                                              float *__restrict__ y, int rows, int k, int T, int ldx, int ldy,
                                                              const uint8_t *__restrict__ hi, const int8_t *__restrict__ sc,
                                                              const __half *__restrict__ d) {
  pdl_entry();
  extern __shared__ float4 xs4[];
  constexpr int R = Q6XS_R;
  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
  const int r0 = (blockIdx.x * 8 + wid) * R;
  const int steps = (k + 511) / 512;
  float acc[R][MAXT];
#pragma unroll
  for (int q = 0; q < R; q++)
#pragma unroll
    for (int t = 0; t < MAXT; t++) acc[q][t] = 0.f;
  XsTile tile;
  tile.fetch(x, ldx, k, T, 0);
  tile.put(xs4, k, T, 0, 0);
  for (int s = 0; s < steps; s++) {
    const int buf = s & 1;
    __syncthreads();  // step s staged; every warp done with step s - 1's buffer (buf ^ 1)
    if (s + 1 < steps) tile.fetch(x, ldx, k, T, s + 1);
    const int i = s * 512 + lane * 16;
    if (r0 < rows && i < k) {
      float w[R][16], sv[R];
#pragma unroll
      for (int q = 0; q < R; q++) {
        size_t r = min(r0 + q, rows - 1);
        uint2 l8 = ldg_na_u2(lo + r * (k / 2) + i / 2);
        uint32_t h4 = ldg_na_u1(hi + r * (k / 4) + i / 4);
        sv[q] = __half2float(d[r * (k / 256) + i / 256]) * (float)sc[r * (k / 16) + i / 16];
#pragma unroll
        for (int p = 0; p < 2; p++) {
          uint32_t L = p ? l8.y : l8.x, hx = __byte_perm(h4, 0, p ? 0x3322 : 0x1100);
          uint32_t ce = (L & 0x0F0F0F0Fu) | ((hx << 4) & 0x00300030u) | (hx & 0x30003000u);
          uint32_t co = ((L >> 4) & 0x0F0F0F0Fu) | ((hx << 2) & 0x00300030u) | ((hx >> 2) & 0x30003000u);
#pragma unroll
          for (int j = 0; j < 4; j++) {
            w[q][8 * p + 2 * j] = __int_as_float(__byte_perm(ce, 0x4B000000u, 0x7440 | j)) - 8388640.f;
            w[q][8 * p + 2 * j + 1] = __int_as_float(__byte_perm(co, 0x4B000000u, 0x7440 | j)) - 8388640.f;
          }
        }
      }
#pragma unroll
      for (int t = 0; t < MAXT; t++) {
        if (t >= T) break;
        const float4 *xp = xs4 + ((buf * T + t) * 4) * 32 + lane;
        float4 a = xp[0], b = xp[32], c = xp[64], e = xp[96];
#pragma unroll
        for (int q = 0; q < R; q++)
          acc[q][t] += sv[q] * (w[q][0] * a.x + w[q][1] * a.y + w[q][2] * a.z + w[q][3] * a.w + w[q][4] * b.x + w[q][5] * b.y + w[q][6] * b.z + w[q][7] * b.w +
                                w[q][8] * c.x + w[q][9] * c.y + w[q][10] * c.z + w[q][11] * c.w + w[q][12] * e.x + w[q][13] * e.y + w[q][14] * e.z + w[q][15] * e.w);
      }
    }
    if (s + 1 < steps) tile.put(xs4, k, T, s + 1, buf ^ 1);
  }
  if (r0 >= rows) return;
#pragma unroll
  for (int q = 0; q < R; q++)
#pragma unroll
    for (int t = 0; t < MAXT; t++) {
      if (t >= T) break;
      float v = warp_sum(acc[q][t]);
      if (lane == 0 && r0 + q < rows) y[(size_t)t * ldy + r0 + q] = v;
    }
}

// [qwen4exp-spec3] The dense GEMVs (q6p, q8r) for every T (1..8) on fp16 tensor cores (mma.sync m16n8k16, f32
// accumulate). gemv_q6p / gemv_q6p_xs spend one f32 FMA per weight and token: over the model +0.5 ms per verify row
// (RTX 3090, nsys, spec3 p1), the largest per-row cost of a verify window; here the 8 mma columns are the tokens, so the
// work does not grow with T. Weights f16(f16(d sc) (q - 32)) (q8r: f16(d q)); activations f16 (mmh) or split into two f16
// parts (mma: hi = f16(x), lo = f16(x - hi), ~22 bits, two mma per tile). A warp owns 16 rows and one of NKS k slices
// (reduced in warp order); per 128 columns thread (g, c) = (lane / 4, lane % 4) decodes the 32 consecutive weights 32 c ..
// of rows g and g + 8 (q6p: one 16-byte lo, one 8-byte hi load each) and loads the same columns of token g: mma m takes
// columns 32 c + 4 m .. + 3 in its k slots 2c, 2c + 1, 2c + 8, 2c + 9 (one permutation of the 128 columns for A and B).
// A token's outputs depend on its own column only, so a verify row's arithmetic is a T = 1 pass's: plain and
// speculative decoding stay identical. grid rows / 16, block 32 NKS; rows % 16 == 0, k % (128 NKS) == 0.

// 8 q6p weights (lo word L, hi bits hx as gemv_q6p's) -> 4 half2 pairs f16((q - 32) s): 1024 + q as f16 bits, less 1056
__device__ __forceinline__ void q6m_dq8(uint32_t L, uint32_t hx, __half2 s, uint32_t *w) {
  const uint32_t ce = (L & 0x0F0F0F0Fu) | ((hx << 4) & 0x00300030u) | (hx & 0x30003000u);
  const uint32_t co = ((L >> 4) & 0x0F0F0F0Fu) | ((hx << 2) & 0x00300030u) | ((hx >> 2) & 0x30003000u);
  const uint32_t t[2] = {__byte_perm(ce, co, 0x5140), __byte_perm(ce, co, 0x7362)};  // codes 0..3, 4..7
  const __half2 off = __float2half2_rn(1056.f);
#pragma unroll
  for (int j = 0; j < 4; j++) {
    const uint32_t u = __byte_perm(t[j >> 1], 0x64646464u, (j & 1) ? 0x4342 : 0x4140);
    const __half2 v = __hmul2(__hsub2(*(const __half2 *)&u, off), s);
    w[j] = *(const uint32_t *)&v;
  }
}
__device__ __forceinline__ uint32_t q6m_h2(float a, float b) {
  const __half2 h = __floats2half2_rn(a, b);
  return *(const uint32_t *)&h;
}
__device__ __forceinline__ void q6m_split(float a, float b, uint32_t &hi, uint32_t &lo) {
  const __half2 h = __floats2half2_rn(a, b);
  const float2 f = __half22float2(h);
  hi = *(const uint32_t *)&h;
  lo = q6m_h2(a - f.x, b - f.y);
}
__device__ __forceinline__ void q6m_mma(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint4 ldg_na_u4(const void *p) {
  uint4 v;
  asm("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
// one row's 32 weights from column e (rk = row k): q6p lo in a, hi in b.x / b.y, s = the two sc bytes | d << 16; q8r the
// 32 bytes in a, b and s = d (its scale per 32)
struct DmmRaw {
  uint4 a, b;
  uint32_t s;
};
template <bool Q8>
__device__ __forceinline__ DmmRaw dmm_load(const uint8_t *__restrict__ lo, const uint8_t *__restrict__ hi, const int8_t *__restrict__ sc,
                                           const __half *__restrict__ d, size_t rk, int e) {
  DmmRaw r;
  if constexpr (Q8) {
    r.a = ldg_na_u4(lo + rk + e);
    r.b = ldg_na_u4(lo + rk + e + 16);
    r.s = *(const unsigned short *)(d + (rk + e) / 32);
  } else {
    r.a = ldg_na_u4(lo + (rk + e) / 2);
    const uint2 h = ldg_na_u2(hi + (rk + e) / 4);
    r.b = make_uint4(h.x, h.y, 0u, 0u);
    r.s = (uint32_t) * (const unsigned short *)(sc + (rk + e) / 16) | ((uint32_t) * (const unsigned short *)(d + (rk + e) / 256) << 16);
  }
  return r;
}
// -> w[i] = weights 2 i, 2 i + 1 as half2
template <bool Q8>
__device__ __forceinline__ void dmm_dq(const DmmRaw &r, uint32_t (&w)[16]) {
  if constexpr (Q8) {
    const __half2 s = __half2half2(__ushort_as_half((unsigned short)r.s)), off = __float2half2_rn(1152.f);
    const uint32_t v[8] = {r.a.x, r.a.y, r.a.z, r.a.w, r.b.x, r.b.y, r.b.z, r.b.w};
#pragma unroll
    for (int p = 0; p < 8; p++) {
      const uint32_t u = v[p] ^ 0x80808080u;  // q + 128
#pragma unroll
      for (int j = 0; j < 2; j++) {
        const uint32_t h = __byte_perm(u, 0x64646464u, j ? 0x4342 : 0x4140);
        const __half2 q = __hmul2(__hsub2(*(const __half2 *)&h, off), s);
        w[2 * p + j] = *(const uint32_t *)&q;
      }
    }
  } else {
    const float df = __half2float(__ushort_as_half((unsigned short)(r.s >> 16)));
    const __half2 s0 = __float2half2_rn(df * (float)(int8_t)(r.s & 0xFF)), s1 = __float2half2_rn(df * (float)(int8_t)((r.s >> 8) & 0xFF));
    const uint32_t L[4] = {r.a.x, r.a.y, r.a.z, r.a.w};
#pragma unroll
    for (int p = 0; p < 4; p++)
      q6m_dq8(L[p], __byte_perm(p < 2 ? r.b.x : r.b.y, 0, (p & 1) ? 0x3322 : 0x1100), p < 2 ? s0 : s1, &w[4 * p]);
  }
}
template <int NKS, bool Q8, bool LO, bool NO_OVLD = false, bool PF = false>
__device__ __forceinline__ void gemv_mma_body(const uint8_t *__restrict__ lo, const float *__restrict__ x, float *__restrict__ y,
                                              int k, int T, int ldx, int ldy, const uint8_t *__restrict__ hi,
                                              const int8_t *__restrict__ sc, const __half *__restrict__ d) {
  __shared__ float4 red[NKS][32];
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, g = lane >> 2, c = lane & 3;
  const size_t ra = (size_t)blockIdx.x * 16 + g, rb = ra + 8, rka = ra * k, rkb = rb * k;
  // warp w takes the 128-column steps w, w + NKS, ..: at each step the block reads NKS 128 consecutive columns of its
  // 16 rows (k slices, one per warp, read the rows NKS places at a time and ran at ~720 GB/s)
  constexpr int KST = 128 * NKS;
  const bool tok = g < T;
  const float *xr = x + (size_t)(tok ? g : 0) * ldx + 32 * c;
  // two accumulators (even / odd mma), so a chain is half the step's mma
  float acc0[4] = {0.f, 0.f, 0.f, 0.f}, acc1[4] = {0.f, 0.f, 0.f, 0.f};
  int k0 = w * 128;
  DmmRaw A = dmm_load<Q8>(lo, hi, sc, d, rka, k0 + 32 * c), B = dmm_load<Q8>(lo, hi, sc, d, rkb, k0 + 32 * c);
  // [qwen4-35b] PF (the _pf kernels): the first step's weights are in flight before the kernel's own PDL wait
  if constexpr (PF) pdl_entry();
  for (; k0 < k; k0 += KST) {
    // the next step's weights in flight while these compute (NO_OVLD skips the discarded load on the last step)
    DmmRaw A2, B2;
    if constexpr (NO_OVLD) {
      if (k0 + KST < k) {
        const int kn = k0 + KST;
        A2 = dmm_load<Q8>(lo, hi, sc, d, rka, kn + 32 * c);
        B2 = dmm_load<Q8>(lo, hi, sc, d, rkb, kn + 32 * c);
      }
    } else {
      const int kn = k0 + KST < k ? k0 + KST : k0;
      A2 = dmm_load<Q8>(lo, hi, sc, d, rka, kn + 32 * c);
      B2 = dmm_load<Q8>(lo, hi, sc, d, rkb, kn + 32 * c);
    }
    uint32_t xh[16], xl[LO ? 16 : 1];
    if (tok) {
      const float4 *xp = (const float4 *)(xr + k0);
#pragma unroll
      for (int u = 0; u < 8; u++) {
        const float4 v = xp[u];
        if constexpr (LO) {
          q6m_split(v.x, v.y, xh[2 * u], xl[2 * u]);
          q6m_split(v.z, v.w, xh[2 * u + 1], xl[2 * u + 1]);
        } else {
          xh[2 * u] = q6m_h2(v.x, v.y);
          xh[2 * u + 1] = q6m_h2(v.z, v.w);
        }
      }
    } else {
#pragma unroll
      for (int u = 0; u < 16; u++) {
        xh[u] = 0u;
        if constexpr (LO) xl[u] = 0u;
      }
    }
    uint32_t wa[16], wb[16];
    dmm_dq<Q8>(A, wa);
    dmm_dq<Q8>(B, wb);
#pragma unroll
    for (int m = 0; m < 8; m++) {
      float(&acc)[4] = (m & 1) ? acc1 : acc0;
      q6m_mma(acc, wa[2 * m], wb[2 * m], wa[2 * m + 1], wb[2 * m + 1], xh[2 * m], xh[2 * m + 1]);
      if constexpr (LO) q6m_mma(acc, wa[2 * m], wb[2 * m], wa[2 * m + 1], wb[2 * m + 1], xl[2 * m], xl[2 * m + 1]);
    }
    if constexpr (NO_OVLD) {
      if (k0 + KST < k) A = A2, B = B2;
    } else {
      A = A2, B = B2;
    }
  }
  red[w][lane] = make_float4(acc0[0] + acc1[0], acc0[1] + acc1[1], acc0[2] + acc1[2], acc0[3] + acc1[3]);
  __syncthreads();
  if (w != 0) return;
  float4 v = red[0][lane];
#pragma unroll
  for (int i = 1; i < NKS; i++) {
    const float4 u = red[i][lane];
    v.x += u.x, v.y += u.y, v.z += u.z, v.w += u.w;
  }
  // c0, c1: row g, tokens 2c, 2c + 1; c2, c3: row g + 8
  const int t0 = 2 * c;
  if (t0 < T) y[(size_t)t0 * ldy + ra] = v.x, y[(size_t)t0 * ldy + rb] = v.z;
  if (t0 + 1 < T) y[(size_t)(t0 + 1) * ldy + ra] = v.y, y[(size_t)(t0 + 1) * ldy + rb] = v.w;
}
// gemv_{q6p,q8r}_{mma,mmh}{4,5,8}: NKS k slices (block 32 NKS), mma = activations hi + lo, mmh = f16 activations; the
// gemv_q6p / gemv_q8r argument lists. _opt (QW_MMA_NO_OVLD): NO_OVLD = true skips the discarded final-tile load.
#define GEMV_Q6_MMA_IMPL(NAME, NKS, LO, NO_OVLD)                                                                                    \
  extern "C" __global__ void __launch_bounds__(32 * NKS)                                                                         \
      NAME(const uint8_t *__restrict__ lo, const float *__restrict__ x, float *__restrict__ y, int rows, int k, int T, int ldx, \
           int ldy, const uint8_t *__restrict__ hi, const int8_t *__restrict__ sc, const __half *__restrict__ d) {                 \
    pdl_entry();                                                                                                                 \
    gemv_mma_body<NKS, false, LO, NO_OVLD>(lo, x, y, k, T, ldx, ldy, hi, sc, d);                                                 \
  }
#define GEMV_Q6_MMA(NAME, NKS, LO) GEMV_Q6_MMA_IMPL(NAME, NKS, LO, false)
#define GEMV_Q6_MMA_OPT(NAME, NKS, LO) GEMV_Q6_MMA_IMPL(NAME, NKS, LO, true)
#define GEMV_Q8_MMA_IMPL(NAME, NKS, LO, NO_OVLD)                                                                                    \
  extern "C" __global__ void __launch_bounds__(32 * NKS) NAME(const int8_t *__restrict__ qs, const float *__restrict__ x,       \
                                                             float *__restrict__ y, int rows, int k, int T, int ldx, int ldy,   \
                                                             const __half *__restrict__ d) {                                    \
    pdl_entry();                                                                                                                 \
    gemv_mma_body<NKS, true, LO, NO_OVLD>((const uint8_t *)qs, x, y, k, T, ldx, ldy, nullptr, nullptr, d);                       \
  }
#define GEMV_Q8_MMA(NAME, NKS, LO) GEMV_Q8_MMA_IMPL(NAME, NKS, LO, false)
#define GEMV_Q8_MMA_OPT(NAME, NKS, LO) GEMV_Q8_MMA_IMPL(NAME, NKS, LO, true)
GEMV_Q6_MMA(gemv_q6p_mma4, 4, true)
GEMV_Q6_MMA(gemv_q6p_mma5, 5, true)
GEMV_Q6_MMA(gemv_q6p_mma8, 8, true)
GEMV_Q6_MMA(gemv_q6p_mmh4, 4, false)
GEMV_Q6_MMA(gemv_q6p_mmh5, 5, false)
GEMV_Q6_MMA(gemv_q6p_mmh8, 8, false)
GEMV_Q8_MMA(gemv_q8r_mma4, 4, true)
GEMV_Q8_MMA(gemv_q8r_mma5, 5, true)
GEMV_Q8_MMA(gemv_q8r_mma8, 8, true)
GEMV_Q8_MMA(gemv_q8r_mmh4, 4, false)
GEMV_Q8_MMA(gemv_q8r_mmh5, 5, false)
GEMV_Q8_MMA(gemv_q8r_mmh8, 8, false)
GEMV_Q6_MMA_OPT(gemv_q6p_mma4_opt, 4, true)
GEMV_Q6_MMA_OPT(gemv_q6p_mma5_opt, 5, true)
GEMV_Q6_MMA_OPT(gemv_q6p_mma8_opt, 8, true)
GEMV_Q6_MMA_OPT(gemv_q6p_mmh4_opt, 4, false)
GEMV_Q6_MMA_OPT(gemv_q6p_mmh5_opt, 5, false)
GEMV_Q6_MMA_OPT(gemv_q6p_mmh8_opt, 8, false)
GEMV_Q8_MMA_OPT(gemv_q8r_mma4_opt, 4, true)
GEMV_Q8_MMA_OPT(gemv_q8r_mma5_opt, 5, true)
GEMV_Q8_MMA_OPT(gemv_q8r_mma8_opt, 8, true)
GEMV_Q8_MMA_OPT(gemv_q8r_mmh4_opt, 4, false)
GEMV_Q8_MMA_OPT(gemv_q8r_mmh5_opt, 5, false)
GEMV_Q8_MMA_OPT(gemv_q8r_mmh8_opt, 8, false)
// [qwen4-35b] QW_PF_L2: the q8r GEMVs with their block's weights (16 rows of k bytes and their scales) requested into
// L2 and the first step's in registers before the PDL wait, so a decode chain's next GEMV fetches while the kernel
// before it finishes; the arithmetic is gemv_mma_body's (bit-identical to the _opt kernels).
#define GEMV_Q8_MMA_PF(NAME, NKS, LO)                                                                                               \
  extern "C" __global__ void __launch_bounds__(32 * NKS) NAME(const int8_t *__restrict__ qs, const float *__restrict__ x,       \
                                                             float *__restrict__ y, int rows, int k, int T, int ldx, int ldy,   \
                                                             const __half *__restrict__ d) {                                    \
    l2_prefetch_range(qs + (size_t)blockIdx.x * 16 * k, (size_t)16 * k);                                                         \
    l2_prefetch_range(d + (size_t)blockIdx.x * 16 * (k / 32), (size_t)16 * (k / 32) * 2);                                         \
    gemv_mma_body<NKS, true, LO, true, true>((const uint8_t *)qs, x, y, k, T, ldx, ldy, nullptr, nullptr, d);                    \
  }
GEMV_Q8_MMA_PF(gemv_q8r_mma4_opt_pf, 4, true)
GEMV_Q8_MMA_PF(gemv_q8r_mma5_opt_pf, 5, true)
GEMV_Q8_MMA_PF(gemv_q8r_mma8_opt_pf, 8, true)

// [qwen4exp-spec4] BF16 matrices (the router, GDN alpha / beta, indexer projections: rows < 2048, gemv_bf16_sk / _sk4) of
// every T on bf16 tensor cores (QW_FEW_MMA, QwenGpu::set_few_mma): weights exact, activations split in three bf16
// parts (x = h + m + l, 24 bits), 3 mma per k16 step, f32 accumulate; the same kernel for every T (plain and
// speculative decoding stay identical), so a verify row costs about nothing more than one token (gemv_bf16_sk4: +0.11
// ms per row on the 3090). 64-column chunks: thread (g, c) takes columns 16 c .. + 15 of rows g, g + 8 and of token g,
// mma s takes columns 16 c + 4 s .. + 3 in k slots 2c, 2c + 1, 2c + 8, 2c + 9; warp w of NKS takes chunks w, w + NKS,
// .., the warps' sums added in warp order. grid rows / 16, block 32 NKS; rows % 16 == 0, k % 64 == 0.
__device__ __forceinline__ void bf_mma(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void bf_split3(float a, float b, uint32_t &h, uint32_t &m, uint32_t &l) {
  const __nv_bfloat162 hh = __floats2bfloat162_rn(a, b);
  const float2 hf = __bfloat1622float2(hh);
  const float ra = a - hf.x, rb = b - hf.y;
  const __nv_bfloat162 mm = __floats2bfloat162_rn(ra, rb);
  const float2 mf = __bfloat1622float2(mm);
  const __nv_bfloat162 ll = __floats2bfloat162_rn(ra - mf.x, rb - mf.y);
  h = *(const uint32_t *)&hh, m = *(const uint32_t *)&mm, l = *(const uint32_t *)&ll;
}
template <int NKS>
__device__ __forceinline__ void gemv_bf16_mma_body(const __nv_bfloat16 *__restrict__ w, const float *__restrict__ x, float *__restrict__ y,
                                                   int rows, int k, int T, int ldx, int ldy) {
  __shared__ float4 red[NKS][32];
  const int lane = threadIdx.x & 31, wi = threadIdx.x >> 5, g = lane >> 2, c = lane & 3;
  const size_t ra = (size_t)blockIdx.x * 16 + g, rb = ra + 8;
  const bool tok = g < T;
  const float *xr = x + (size_t)(tok ? g : 0) * ldx;
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  for (int ch = wi; ch < k / 64; ch += NKS) {
    const int k0 = ch * 64 + 16 * c;
    const uint4 a0 = ldg_na_u4(w + ra * k + k0), a1 = ldg_na_u4(w + ra * k + k0 + 8);
    const uint4 b0 = ldg_na_u4(w + rb * k + k0), b1 = ldg_na_u4(w + rb * k + k0 + 8);
    const uint32_t wa[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w}, wb[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
    uint32_t xh[8], xm[8], xl[8];
    if (tok) {
#pragma unroll
      for (int u = 0; u < 4; u++) {
        const float4 v = *(const float4 *)(xr + k0 + 4 * u);
        bf_split3(v.x, v.y, xh[2 * u], xm[2 * u], xl[2 * u]);
        bf_split3(v.z, v.w, xh[2 * u + 1], xm[2 * u + 1], xl[2 * u + 1]);
      }
    } else {
#pragma unroll
      for (int u = 0; u < 8; u++) xh[u] = xm[u] = xl[u] = 0u;
    }
#pragma unroll
    for (int s = 0; s < 4; s++) {
      bf_mma(acc, wa[2 * s], wb[2 * s], wa[2 * s + 1], wb[2 * s + 1], xh[2 * s], xh[2 * s + 1]);
      bf_mma(acc, wa[2 * s], wb[2 * s], wa[2 * s + 1], wb[2 * s + 1], xm[2 * s], xm[2 * s + 1]);
      bf_mma(acc, wa[2 * s], wb[2 * s], wa[2 * s + 1], wb[2 * s + 1], xl[2 * s], xl[2 * s + 1]);
    }
  }
  red[wi][lane] = make_float4(acc[0], acc[1], acc[2], acc[3]);
  __syncthreads();
  if (wi != 0) return;
  float4 v = red[0][lane];
#pragma unroll
  for (int i = 1; i < NKS; i++) {
    const float4 u = red[i][lane];
    v.x += u.x, v.y += u.y, v.z += u.z, v.w += u.w;
  }
  const int t0 = 2 * c;
  if (t0 < T) y[(size_t)t0 * ldy + ra] = v.x, y[(size_t)t0 * ldy + rb] = v.z;
  if (t0 + 1 < T) y[(size_t)(t0 + 1) * ldy + ra] = v.y, y[(size_t)(t0 + 1) * ldy + rb] = v.w;
}
extern "C" __global__ void __launch_bounds__(256) gemv_bf16_mma8(const __nv_bfloat16 *w, const float *x, float *y, int rows, int k, int T,
                                                                 int ldx, int ldy) {
  pdl_entry();
  gemv_bf16_mma_body<8>(w, x, y, rows, k, T, ldx, ldy);
}

// [qwen4exp-spec2] gemv_q6p_sk / gemv_bf16_sk for verify windows (T >= 2): 4 rows per block (one block per row read
// the T activation rows per row, mostly from L2: at T = 8 4x the T = 1 time). Every row's arithmetic is the one-row
// kernel's (same threads, steps, expression, warp_sum, reduction order). grid ceil(rows / 4), block 128.
extern "C" __global__ void __launch_bounds__(128) gemv_q6p_sk4(const uint8_t *__restrict__ lo, const float *__restrict__ x,
                                                               float *__restrict__ y, int rows, int k, int T, int ldx, int ldy,
                                                               const uint8_t *__restrict__ hi, const int8_t *__restrict__ sc,
                                                               const __half *__restrict__ d) {
  pdl_entry();
  constexpr int RB = 4;
  __shared__ float red[RB][4][MAXT];
  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, r0 = blockIdx.x * RB;
  float acc[RB][MAXT];
#pragma unroll
  for (int q = 0; q < RB; q++)
#pragma unroll
    for (int t = 0; t < MAXT; t++) acc[q][t] = 0.f;
#pragma unroll 2
  for (int i = threadIdx.x * 16; i < k; i += blockDim.x * 16) {
    float w[RB][16], s[RB];
#pragma unroll
    for (int q = 0; q < RB; q++) {
      const size_t r = min(r0 + q, rows - 1);
      uint2 l8 = __ldg((const uint2 *)(lo + r * (k / 2) + i / 2));
      uint32_t h4 = __ldg((const uint32_t *)(hi + r * (k / 4) + i / 4));
      s[q] = __half2float(d[r * (k / 256) + i / 256]) * (float)sc[r * (k / 16) + i / 16];
#pragma unroll
      for (int p = 0; p < 2; p++) {
        uint32_t L = p ? l8.y : l8.x, hx = __byte_perm(h4, 0, p ? 0x3322 : 0x1100);
        uint32_t ce = (L & 0x0F0F0F0Fu) | ((hx << 4) & 0x00300030u) | (hx & 0x30003000u);
        uint32_t co = ((L >> 4) & 0x0F0F0F0Fu) | ((hx << 2) & 0x00300030u) | ((hx >> 2) & 0x30003000u);
#pragma unroll
        for (int j = 0; j < 4; j++) {
          w[q][8 * p + 2 * j] = __int_as_float(__byte_perm(ce, 0x4B000000u, 0x7440 | j)) - 8388640.f;
          w[q][8 * p + 2 * j + 1] = __int_as_float(__byte_perm(co, 0x4B000000u, 0x7440 | j)) - 8388640.f;
        }
      }
    }
#pragma unroll
    for (int t = 0; t < MAXT; t++) {
      if (t >= T) break;
      const float4 *xp = (const float4 *)(x + (size_t)t * ldx + i);
      float4 a = xp[0], b = xp[1], c = xp[2], e = xp[3];
#pragma unroll
      for (int q = 0; q < RB; q++)
        acc[q][t] += s[q] * (w[q][0] * a.x + w[q][1] * a.y + w[q][2] * a.z + w[q][3] * a.w + w[q][4] * b.x + w[q][5] * b.y + w[q][6] * b.z + w[q][7] * b.w +
                             w[q][8] * c.x + w[q][9] * c.y + w[q][10] * c.z + w[q][11] * c.w + w[q][12] * e.x + w[q][13] * e.y + w[q][14] * e.z + w[q][15] * e.w);
    }
  }
#pragma unroll
  for (int q = 0; q < RB; q++)
#pragma unroll
    for (int t = 0; t < MAXT; t++) {
      if (t >= T) break;
      float v = warp_sum(acc[q][t]);
      if (lane == 0) red[q][wid][t] = v;
    }
  __syncthreads();
  if ((int)threadIdx.x >= RB * T) return;
  const int q = threadIdx.x / T, t = threadIdx.x - q * T;
  if (r0 + q < rows) y[(size_t)t * ldy + r0 + q] = red[q][0][t] + red[q][1][t] + red[q][2][t] + red[q][3][t];
}
// [qwen35b-perf] RB rows per block (gemv_bf16_sk4: 4; gemv_bf16_sk2: 2, twice the blocks for the router's 257 rows at
// T >= 2, 65 blocks on 170 SMs): every row's arithmetic is the same whatever RB
template <int RB>
__device__ __forceinline__ void gemv_bf16_skn_body(const void *w, const float *x, float *y, int rows, int k, int T, int ldx, int ldy) {
  __shared__ float red[RB][4][MAXT];
  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, r0 = blockIdx.x * RB;
  float acc[RB][MAXT];
#pragma unroll
  for (int q = 0; q < RB; q++)
#pragma unroll
    for (int t = 0; t < MAXT; t++) acc[q][t] = 0.f;
  for (int i = threadIdx.x * 4; i < k; i += blockDim.x * 4) {
    float w0[RB], w1[RB], w2[RB], w3[RB];
#pragma unroll
    for (int q = 0; q < RB; q++) {
      const size_t base = (size_t)min(r0 + q, rows - 1) * k;
      w0[q] = load_w<30>(w, base + i), w1[q] = load_w<30>(w, base + i + 1), w2[q] = load_w<30>(w, base + i + 2), w3[q] = load_w<30>(w, base + i + 3);
    }
#pragma unroll
    for (int t = 0; t < MAXT; t++) {
      if (t >= T) break;
      float4 a = *(const float4 *)(x + (size_t)t * ldx + i);
#pragma unroll
      for (int q = 0; q < RB; q++) acc[q][t] += w0[q] * a.x + w1[q] * a.y + w2[q] * a.z + w3[q] * a.w;
    }
  }
#pragma unroll
  for (int q = 0; q < RB; q++)
#pragma unroll
    for (int t = 0; t < MAXT; t++) {
      if (t >= T) break;
      float v = warp_sum(acc[q][t]);
      if (lane == 0) red[q][wid][t] = v;
    }
  __syncthreads();
  if ((int)threadIdx.x >= RB * T) return;
  const int q = threadIdx.x / T, t = threadIdx.x - q * T;
  if (r0 + q < rows) y[(size_t)t * ldy + r0 + q] = red[q][0][t] + red[q][1][t] + red[q][2][t] + red[q][3][t];
}
extern "C" __global__ void __launch_bounds__(128) gemv_bf16_sk4(const void *w, const float *x, float *y, int rows, int k, int T,
                                                                int ldx, int ldy) {
  pdl_entry();
  gemv_bf16_skn_body<4>(w, x, y, rows, k, T, ldx, ldy);
}
extern "C" __global__ void __launch_bounds__(128) gemv_bf16_sk2(const void *w, const float *x, float *y, int rows, int k, int T,
                                                                int ldx, int ldy) {
  pdl_entry();
  gemv_bf16_skn_body<2>(w, x, y, rows, k, T, ldx, ldy);
}

// q6 planes -> f16 for prefill GEMMs: one thread per weight; planes laid out as above (k-major per row)
extern "C" __global__ void dequant_q6p_f16(const uint8_t *lo, const uint8_t *hi, const int8_t *sc, const __half *d, __half *out,
                                           int rows, int k) {
  pdl_entry();
  int r = blockIdx.y, c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= k) return;
  size_t g = (size_t)r * k + c;
  int q = ((lo[g / 2] >> (4 * (g & 1))) & 15) | (((hi[g / 4] >> (2 * (g & 3))) & 3) << 4);
  out[g] = __float2half(__half2float(d[g / 256]) * (float)sc[g / 16] * (float)(q - 32));
}

// ---------------------------------------------------------------------------------------------------------------
// Vision tower (DeepSeek ViT + aligner), prefill-time only. Activations f32, GEMM inputs bf16.

// out[n][D] (bf16) = rmsnorm(x[n][D]) * w   (eps 1e-6, as vision.py); one block per row
extern "C" __global__ void vit_rmsnorm(const float *x, const float *w, __nv_bfloat16 *out, int D, float eps) {
  pdl_entry();
  const float *r = x + (size_t)blockIdx.x * D;
  __shared__ float red[32];
  float s = 0.f;
  for (int i = threadIdx.x; i < D; i += blockDim.x) s += r[i] * r[i];
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffff, s, o);
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = s;
  __syncthreads();
  if (threadIdx.x < 32) {
    s = threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : 0.f;
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffff, s, o);
    if (threadIdx.x == 0) red[0] = rsqrtf(s / D + eps);
  }
  __syncthreads();
  float k = red[0];
  for (int i = threadIdx.x; i < D; i += blockDim.x) out[(size_t)blockIdx.x * D + i] = __float2bfloat16(r[i] * k * w[i]);
}

// x[n][D] += y[n][D] + b[D]  (b may be null); or with acc == 0: x = y + b
extern "C" __global__ void vit_bias_add(float *x, const float *y, const float *b, int n, int D, int acc) {
  pdl_entry();
  long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n * D) return;
  float v = y[i] + (b ? b[i % D] : 0.f);
  x[i] = acc ? x[i] + v : v;
}

// qkv[n][3*H*64] (f32, bias not yet added) -> q, k, v as bf16 [H][n][64], 2D RoPE on q and k:
// element i < 32 pairs with i + 32; angle uses the row index for i % 32 < 16, the column index otherwise
extern "C" __global__ void vit_rope_split(const float *qkv, const float *bqkv, __nv_bfloat16 *q, __nv_bfloat16 *k,
                                          __nv_bfloat16 *v, int n, int H, int nw, float theta) {
  pdl_entry();
  int t = blockIdx.x, h = blockIdx.y, i = threadIdx.x;  // 32 threads: i in 0..32
  int D = H * 64;
  const float *row = qkv + (size_t)t * 3 * D;
  int hp = t / nw, wp = t % nw;
  int f = i & 15;
  float inv = powf(theta, -(float)(2 * f) / 32.f);
  float ang = (i < 16 ? hp : wp) * inv;
  float c = cosf(ang), s = sinf(ang);
  size_t o = ((size_t)h * n + t) * 64;
  for (int part = 0; part < 2; part++) {
    const float *src = row + part * D + h * 64;
    const float *bb = bqkv + part * D + h * 64;
    float x1 = src[i] + bb[i], x2 = src[i + 32] + bb[i + 32];
    __nv_bfloat16 *dst = part == 0 ? q : k;
    dst[o + i] = __float2bfloat16(x1 * c - x2 * s);
    dst[o + i + 32] = __float2bfloat16(x2 * c + x1 * s);
  }
  const float *src = row + 2 * D + h * 64;
  const float *bb = bqkv + 2 * D + h * 64;
  v[o + i] = __float2bfloat16(src[i] + bb[i]);
  v[o + i + 32] = __float2bfloat16(src[i + 32] + bb[i + 32]);
}

// row softmax of s[rows][n] * scale -> p (bf16); one block per row
extern "C" __global__ void vit_softmax(const float *s, __nv_bfloat16 *p, int n, float scale) {
  pdl_entry();
  const float *r = s + (size_t)blockIdx.x * n;
  __nv_bfloat16 *o = p + (size_t)blockIdx.x * n;
  __shared__ float red[32];
  float m = -INFINITY;
  for (int i = threadIdx.x; i < n; i += blockDim.x) m = fmaxf(m, r[i]);
  for (int k = 16; k; k >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, k));
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = m;
  __syncthreads();
  if (threadIdx.x < 32) {
    m = threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : -INFINITY;
    for (int k = 16; k; k >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, k));
    if (threadIdx.x == 0) red[0] = m;
  }
  __syncthreads();
  m = red[0];
  __syncthreads();
  float sum = 0.f;
  for (int i = threadIdx.x; i < n; i += blockDim.x) sum += expf((r[i] - m) * scale);
  for (int k = 16; k; k >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, k);
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = sum;
  __syncthreads();
  if (threadIdx.x < 32) {
    sum = threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : 0.f;
    for (int k = 16; k; k >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, k);
    if (threadIdx.x == 0) red[0] = 1.f / sum;
  }
  __syncthreads();
  float inv = red[0];
  for (int i = threadIdx.x; i < n; i += blockDim.x) o[i] = __float2bfloat16(expf((r[i] - m) * scale) * inv);
}

// o[H][qc][64] (f32) -> cat[q0 + t][h * 64 + j] (bf16)
extern "C" __global__ void vit_heads_merge(const float *o, __nv_bfloat16 *cat, int H, int qc, int q0) {
  pdl_entry();
  int t = blockIdx.x, h = blockIdx.y, j = threadIdx.x;
  cat[(size_t)(q0 + t) * H * 64 + h * 64 + j] = __float2bfloat16(o[((size_t)h * qc + t) * 64 + j]);
}

// g[n][2I] (gate | up, f32) -> a[n][I] = silu(gate) * up (bf16)
extern "C" __global__ void vit_swiglu(const float *g, __nv_bfloat16 *a, int n, int I) {
  pdl_entry();
  long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n * I) return;
  long t = i / I;
  int j = i % I;
  float gt = g[t * 2 * I + j], up = g[t * 2 * I + I + j];
  a[i] = __float2bfloat16(gt / (1.f + expf(-gt)) * up);
}

// F.unfold(pad(x as [C][nh][nw]), 3, stride 3)^T: out[(i * lw + j)][c * 9 + ky * 3 + kx] = x[(3i+ky) * nw + 3j+kx][c]
extern "C" __global__ void vit_unfold3(const float *x, __nv_bfloat16 *out, int C, int nh, int nw, int lw) {
  pdl_entry();
  int L = blockIdx.x, i = L / lw, j = L % lw;
  for (int e = threadIdx.x; e < C * 9; e += blockDim.x) {
    int c = e / 9, kk = e % 9, ky = kk / 3, kx = kk % 3;
    int y = 3 * i + ky, xx = 3 * j + kx;
    float v = (y < nh && xx < nw) ? x[((size_t)y * nw + xx) * C + c] : 0.f;
    out[(size_t)L * C * 9 + e] = __float2bfloat16(v);
  }
}

// x = gelu(y + b) (exact, erf) -> bf16
extern "C" __global__ void vit_gelu_bias(const float *y, const float *b, __nv_bfloat16 *out, int n, int D) {
  pdl_entry();
  long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n * D) return;
  float v = y[i] + b[i % D];
  out[i] = __float2bfloat16(0.5f * v * (1.f + erff(v * 0.70710678f)));
}

// ---------------------------------------------------------------- one-token decode kernels (lxe/dsx ports)
// Each kernel repeats the arithmetic of the launches it replaces, value by value, in the same order: outputs are
// bit-identical (tests/gpu_decode1.rs compares the bits on the 3090).

// gemv_q8r with T = 1 (lxe/dsx c2c3d70): one accumulator instead of MAXT, so fewer registers and more warps per SM.
// gemv_q8r's signature (T, ldx, ldy ignored but for ldy = rows): grid ceil(rows / 4), block 128.
extern "C" __global__ void gemv_q8r1(const int8_t *__restrict__ qs, const float *__restrict__ x, float *__restrict__ y,
                                     int rows, int k, int T, int ldx, int ldy, const __half *__restrict__ d) {
  pdl_entry();
  int r = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (r >= rows) return;
  const int8_t *qr = qs + (size_t)r * k;
  const __half *dr = d + (size_t)r * (k / 32);
  float acc = 0.f;
  for (int i = lane * 16; i < k; i += 512) {
    int4 raw = __ldg((const int4 *)(qr + i));
    const int8_t *q = (const int8_t *)&raw;
    float sc = __half2float(dr[i / 32]);
    float w[16];
#pragma unroll
    for (int j = 0; j < 16; j++) w[j] = (float)q[j] * sc;
    const float4 *xp = (const float4 *)(x + i);
    float4 a = xp[0], b = xp[1], c = xp[2], e = xp[3];
    acc += w[0] * a.x + w[1] * a.y + w[2] * a.z + w[3] * a.w + w[4] * b.x + w[5] * b.y + w[6] * b.z + w[7] * b.w +
           w[8] * c.x + w[9] * c.y + w[10] * c.z + w[11] * c.w + w[12] * e.x + w[13] * e.y + w[14] * e.z + w[15] * e.w;
  }
  float s = warp_sum(acc);
  if (lane == 0) y[r] = s;
}

// gemv_q8r_sk with T = 1 (lxe/dsx 414da52): one row per block, the 4 warps splitting k. Grid rows, block 128.
extern "C" __global__ void gemv_q8r_sk1(const int8_t *__restrict__ qs, const float *__restrict__ x, float *__restrict__ y, int rows,
                                        int k, int T, int ldx, int ldy, const __half *__restrict__ d) {
  pdl_entry();
  __shared__ float red[4];
  int r = blockIdx.x, wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int8_t *qr = qs + (size_t)r * k;
  const __half *dr = d + (size_t)r * (k / 32);
  float acc = 0.f;
  for (int i = threadIdx.x * 16; i < k; i += blockDim.x * 16) {
    int4 raw = __ldg((const int4 *)(qr + i));
    const int8_t *q = (const int8_t *)&raw;
    float sc = __half2float(dr[i / 32]);
    const float4 *xp = (const float4 *)(x + i);
    float4 a = xp[0], b = xp[1], c = xp[2], e = xp[3];
    acc += sc * (q[0] * a.x + q[1] * a.y + q[2] * a.z + q[3] * a.w + q[4] * b.x + q[5] * b.y + q[6] * b.z + q[7] * b.w +
                 q[8] * c.x + q[9] * c.y + q[10] * c.z + q[11] * c.w + q[12] * e.x + q[13] * e.y + q[14] * e.z + q[15] * e.w);
  }
  float s = warp_sum(acc);
  if (lane == 0) red[wid] = s;
  __syncthreads();
  if (threadIdx.x == 0) y[r] = red[0] + red[1] + red[2] + red[3];
}

// gemv_q8g then round_bf16 (lxe/dsx 795d236, wo_a): gemv_q8g's dot, the output bf16-rounded. Grid ceil(rows / 4), block 128.
extern "C" __global__ void gemv_q8g_bf(const int8_t *__restrict__ qs, const float *__restrict__ x, float *__restrict__ y,
                                       int rows, int k, int rpg, int xgs, const __half *__restrict__ d) {
  pdl_entry();
  int r = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (r >= rows) return;
  const int8_t *qr = qs + (size_t)r * k;
  const __half *dr = d + (size_t)r * (k / 32);
  const float *xr = x + (size_t)(r / rpg) * xgs;
  float acc = 0.f;
  for (int i = lane * 16; i < k; i += 512) {
    int4 raw = __ldg((const int4 *)(qr + i));
    const int8_t *q = (const int8_t *)&raw;
    const float4 *xp = (const float4 *)(xr + i);
    float4 a = xp[0], b = xp[1], c = xp[2], e = xp[3];
    acc += __half2float(dr[i / 32]) * (q[0] * a.x + q[1] * a.y + q[2] * a.z + q[3] * a.w + q[4] * b.x + q[5] * b.y +
                                       q[6] * b.z + q[7] * b.w + q[8] * c.x + q[9] * c.y + q[10] * c.z + q[11] * c.w +
                                       q[12] * e.x + q[13] * e.y + q[14] * e.z + q[15] * e.w);
  }
  acc = warp_sum(acc);
  if (lane == 0) y[r] = bf16r(acc);
}

// one token (lxe/dsx 6a55b4b): sparse_attn_merge, then rope_fp8 (inverse RoPE on each head's last rd dims, fake FP8
// per 32 values) in one launch. Thread e of head h's block holds dim e: the merge's per-dim sums are sparse_attn_merge's,
// the rest rope_fp8's warp code (a warp is 32 consecutive dims). Grid (1, H), block hd.
extern "C" __global__ void sparse_attn_merge_rf(const float *part, int S, const float *sinks, float *o, int H, int hd,
                                                const float *freqs, int rd, int pos0, int inverse) {
  pdl_entry();
  int h = blockIdx.y, e = threadIdx.x, lane = e & 31;
  const float *p0 = part + (size_t)h * (hd + 2);
  size_t zs = (size_t)H * (hd + 2);
  float M = -1e30f;
  for (int z = 0; z < S; z++) M = fmaxf(M, p0[z * zs + hd]);
  float L = 0.f, acc = 0.f;
  for (int z = 0; z < S; z++) {
    const float *pz = p0 + z * zs;
    float f = expf(pz[hd] - M);
    L += pz[hd + 1] * f;
    acc += pz[e] * f;
  }
  L += expf(sinks[h] - M);
  float v = bf16r(acc / L);
  if (e >= hd - rd) {
    float ang = (float)pos0 * freqs[(e - (hd - rd)) / 2];
    float s, c;
    sincosf(ang, &s, &c);
    if (inverse) s = -s;
    float u = __shfl_xor_sync(0xffffffff, v, 1);
    float a = (lane & 1) ? u : v, bb = (lane & 1) ? v : u;
    v = (lane & 1) ? a * s + bb * c : a * c - bb * s;
  }
  float amax = fmaxf(warp_max(fabsf(v)), 1e-4f);
  float s8 = pow2_ceil(amax / 448.f);
  o[(size_t)h * hd + e] = e4m3_round(fminf(fmaxf(v / s8, -448.f), 448.f)) * s8;
}

// ---------------------------------------------------------------- several-token passes (gpumodel/pass.rs)
// Each of these computes every row exactly as the one-token kernel it is named after (tests/gpu_pass_rows.rs).

// kv_finish, row t at position pos0 + t. Grid (rows), block 1024.
extern "C" __global__ void kv_finish_rows(const float *x, const float *w, int n, float eps, const float *freqs, int rd,
                                          int pos0, __nv_bfloat16 *dst) {
  pdl_entry();
  __shared__ float sh[32];
  __shared__ float v[512];
  const int t = blockIdx.x;
  x += (size_t)t * n;
  dst += (size_t)t * n;
  float s = 0.f;
  for (int i = threadIdx.x; i < n; i += blockDim.x) s += x[i] * x[i];
  s = block_sum(s, sh);
  float r = rsqrtf(s / n + eps);
  for (int i = threadIdx.x; i < n; i += blockDim.x) v[i] = w[i] * (x[i] * r);
  __syncthreads();
  float pos = (float)(pos0 + t);
  for (int p = threadIdx.x; p < rd / 2; p += blockDim.x) {
    float sn, cs;
    sincosf(pos * freqs[p], &sn, &cs);
    float *q = v + n - rd + 2 * p;
    float a = q[0], b = q[1];
    q[0] = a * cs - b * sn;
    q[1] = a * sn + b * cs;
  }
  __syncthreads();
  int b = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (b * 32 >= n) return;
  float y = v[b * 32 + lane];
  float amax = fmaxf(warp_max(fabsf(y)), 1e-4f);
  float sc = pow2_ceil(amax / 448.f);
  dst[b * 32 + lane] = __float2bfloat16(e4m3_round(fminf(fmaxf(y / sc, -448.f), 448.f)) * sc);
}

// combine_post_pre_norm (row t: h + 4 t dim, mixes + 24 t, the rest + t dim); collapse = 0: only h, as
// combine_post_pre_mb's (an Engram layer changes h next). Grid (rows), block 1024, dim <= 8192.
// `sum(i)`: value i of the row's FFN output, from wherever its parts are (combine_post_pre_norm_rows, split_moe_tail).
template <class Sum>
__device__ __forceinline__ void moe_tail_of(Sum sum, int dim, float *__restrict__ h, const float *__restrict__ mixes,
                                              const float *__restrict__ w, float *__restrict__ y, float eps, int round, int collapse) {
  __shared__ float sh[32];
  const int tid = threadIdx.x, t = blockIdx.x;
  const size_t at = (size_t)t * dim;
  y += at, h += 4 * at, mixes += t * 24;
  float xp[8];
  float ss = 0.f;
#pragma unroll
  for (int j = 0; j < 8; j++) {
    int i = tid + j * 1024;
    if (i < dim) {
      float xv = bf16r(sum(i));
      float r0 = h[i], r1 = h[dim + i], r2 = h[2 * dim + i], r3 = h[3 * dim + i], n[4];
#pragma unroll
      for (int k = 0; k < 4; k++) {
        n[k] = bf16r(mixes[4 + k] * xv + mixes[8 + k] * r0 + mixes[12 + k] * r1 + mixes[16 + k] * r2 + mixes[20 + k] * r3);
        h[k * dim + i] = n[k];
      }
      float xval = bf16r(mixes[0] * n[0] + mixes[1] * n[1] + mixes[2] * n[2] + mixes[3] * n[3]);
      xp[j] = xval;
      ss += xval * xval;
    }
  }
  if (!collapse) return;  // (only h)
  ss = block_sum(ss, sh);
  float r = rsqrtf(ss / dim + eps);
#pragma unroll
  for (int j = 0; j < 8; j++) {
    int i = tid + j * 1024;
    if (i < dim) {
      float o = w[i] * (xp[j] * r);
      y[i] = round ? bf16r(o) : o;
    }
  }
}
extern "C" __global__ __launch_bounds__(1024) void combine_post_pre_norm_rows(
    const float *__restrict__ a, const float *__restrict__ out0, const uint8_t *__restrict__ xch,
    int dim, int use_cpu, int use_gpu1, float *__restrict__ h, const float *__restrict__ mixes,
    const float *__restrict__ w, float *__restrict__ y, float eps, int round, int collapse) {
  pdl_entry();
  const size_t at = (size_t)blockIdx.x * dim;
  const volatile float *yc = (const volatile float *)(xch + XCH_X + 32 * dim) + at;
  const volatile float *y1 = (const volatile float *)(xch + XCH_X + 64 * dim) + at;
  a += at, out0 += at;
  moe_tail_of([=](int i) {
    float v = a[i] + out0[i];
    if (use_cpu) v += yc[i];
    if (use_gpu1) v += y1[i];
    if (use_gpu1 > 1) v += more_sums(xch, dim, use_gpu1, at + i);
    return v;
  }, dim, h, mixes, w, y, eps, round, collapse);
}

// ablate_post_pre_norm, the normalized rows also written to hx (the CPU's and GPU1's input, mapped host memory; null: not).
// Grid (rows), block 1024, d <= 8192. `sum(i)`: value i of the row's attention output (ablate_post_pre_norm_rows,
// split_attn_tail).
template <class Sum>
__device__ __forceinline__ void attn_tail_of(Sum sum, float *__restrict__ h, const float *__restrict__ v, const float *__restrict__ mixes,
                                               const float *__restrict__ w, float *__restrict__ x, float *__restrict__ hx, int d, float eps) {
  __shared__ float sh[32];
  const int tid = threadIdx.x, t = blockIdx.x;
  const size_t at = (size_t)t * d;
  h += 4 * at, x += at, mixes += t * 24;
  if (hx) hx += at;
  float ax[8], vi[8];
  float s = 0.f;
  if (v) {
#pragma unroll
    for (int j = 0; j < 8; j++) {
      int i = tid + j * 1024;
      if (i < d) {
        float av = sum(i), vv = v[i];
        ax[j] = av;
        vi[j] = vv;
        s += vv * av;
      }
    }
    s = ablate_part(block_sum(s, sh), v, d);
  }
  float ss = 0.f;
#pragma unroll
  for (int j = 0; j < 8; j++) {
    int i = tid + j * 1024;
    if (i < d) {
      float xv = v ? (ax[j] - s * vi[j]) : sum(i);
      float r0 = h[i], r1 = h[d + i], r2 = h[2 * d + i], r3 = h[3 * d + i], n[4];
#pragma unroll
      for (int k = 0; k < 4; k++) {
        n[k] = bf16r(mixes[4 + k] * xv + mixes[8 + k] * r0 + mixes[12 + k] * r1 + mixes[16 + k] * r2 + mixes[20 + k] * r3);
        h[k * d + i] = n[k];
      }
      float xp = bf16r(mixes[0] * n[0] + mixes[1] * n[1] + mixes[2] * n[2] + mixes[3] * n[3]);
      ax[j] = xp;
      ss += xp * xp;
    }
  }
  ss = block_sum(ss, sh);
  float r = rsqrtf(ss / d + eps);
#pragma unroll
  for (int j = 0; j < 8; j++) {
    int i = tid + j * 1024;
    if (i < d) {
      float o = bf16r(w[i] * (ax[j] * r));
      x[i] = o;
      if (hx) hx[i] = o;
    }
  }
}
extern "C" __global__ __launch_bounds__(1024) void ablate_post_pre_norm_rows(
    float *__restrict__ h, const float *__restrict__ a, const float *__restrict__ v, const float *__restrict__ mixes,
    const float *__restrict__ w, float *__restrict__ x, float *__restrict__ hx, int d, float eps) {
  pdl_entry();
  a += (size_t)blockIdx.x * d;
  attn_tail_of([=](int i) { return a[i]; }, h, v, mixes, w, x, hx, d, eps);
}

// router_publish_par_nox: the rows' top-k one after another in one block, then the route published without the inputs
// (ablate_post_pre_norm_rows wrote them on this stream); `tword`: the token-count word, T in its low byte.
// Grid 1, block (E + 31) & ~31.
extern "C" __global__ void router_publish_rows_nox(const float *logits, const float *bias, int *sel, float *wts, int E, int k,
                                                   float route_scale, const float *sel_bonus, uint8_t *xch, uint32_t seq, int tword) {
  pdl_entry();
  __shared__ float sc[512];
  __shared__ uint32_t wk[2][16];
  __shared__ int wi[2][16];
  int *hs = (int *)(xch + XCH_SEL);
  float *hw = (float *)(xch + XCH_WTS);
  const int T = tword & 255;
  for (int t = 0; t < T; t++) {
    router_topk_block(t, logits, bias, sel, wts, E, k, route_scale, sel_bonus, sc, wk, wi);
    __syncthreads();
  }
  if (threadIdx.x < T * k) {
    hs[threadIdx.x] = sel[threadIdx.x];
    hw[threadIdx.x] = wts[threadIdx.x];
  }
  if (threadIdx.x == 0) *(volatile int *)(xch + XCH_T) = tword;
  __syncthreads();
  if (threadIdx.x == 0) {
    unsigned long long now;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
    *(volatile unsigned long long *)(xch + 8) = now;
    __threadfence_system();
    *(volatile uint32_t *)xch = seq;
  }
}

// [IDX-1] sparse_attn_merge_rf (the same bits) with the tiles' scales and the sum of their weights computed once a head,
// the tiles' values asked for eight at a time; row t at position pos0 + t. S <= 64. Grid (rows, H), block hd.
extern "C" __global__ void sparse_attn_merge_rf_rows(const float *part, int S, const float *sinks, float *o, int H,
                                                     int hd, const float *freqs, int rd, int pos0, int inverse) {
  pdl_entry();
  __shared__ float sf[64], sl[64];
  __shared__ float sL;
  const int t = blockIdx.x, h = blockIdx.y, e = threadIdx.x, lane = e & 31;
  const float *p0 = part + ((size_t)t * S * H + h) * (hd + 2);
  const size_t zs = (size_t)H * (hd + 2);
  float v8[8];
#pragma unroll
  for (int z = 0; z < 8; z++) v8[z] = z < S ? p0[z * zs + e] : 0.f;
  if (e < 64) {
    float m = -1e30f, l = 0.f, snk = 0.f;
    if (e < S) m = p0[e * zs + hd], l = p0[e * zs + hd + 1];
    if (e == 0) snk = sinks[h];
    sl[e] = l;
    float M = fmaxf(-1e30f, m);
    sf[e] = M;
    asm volatile("bar.sync 1, 64;" ::: "memory");
    M = fmaxf(M, sf[e ^ 32]);
#pragma unroll
    for (int o2 = 16; o2; o2 >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, o2));
    asm volatile("bar.sync 1, 64;" ::: "memory");
    if (e < S) sf[e] = expf(m - M);
    asm volatile("bar.sync 1, 64;" ::: "memory");
    if (e == 0) {
      float lsum = 0.f;
      for (int z = 0; z < S; z++) lsum += sl[z] * sf[z];
      lsum += expf(snk - M);
      sL = lsum;
    }
  }
  __syncthreads();
  float acc = 0.f;
  for (int z0 = 0; z0 < S; z0 += 8) {
    float n8[8];
#pragma unroll
    for (int z = 0; z < 8; z++) n8[z] = z0 + 8 + z < S ? p0[(z0 + 8 + z) * zs + e] : 0.f;
#pragma unroll
    for (int z = 0; z < 8; z++)
      if (z0 + z < S) acc += v8[z] * sf[z0 + z];
#pragma unroll
    for (int z = 0; z < 8; z++) v8[z] = n8[z];
  }
  float v = bf16r(acc / sL);
  if (e >= hd - rd) {
    float s, c;
    sincosf((float)(pos0 + t) * freqs[(e - (hd - rd)) / 2], &s, &c);
    if (inverse) s = -s;
    float u = __shfl_xor_sync(0xffffffffu, v, 1);
    float a = (lane & 1) ? u : v, bb = (lane & 1) ? v : u;
    v = (lane & 1) ? a * s + bb * c : a * c - bb * s;
  }
  float amax = fmaxf(warp_max(fabsf(v)), 1e-4f);
  float s8 = pow2_ceil(amax / 448.f);
  o[((size_t)t * H + h) * hd + e] = e4m3_round(fminf(fmaxf(v / s8, -448.f), 448.f)) * s8;
}

// LUMA_FUSE_TAIL (T1): fused combine_experts (T = 1) + hc_post_pre_mb (collapse = 1) or hc_post_mb (collapse = 0).
// Exact combine_experts arithmetic + hc_post[_pre]_mb math; `a` is dead after hc_post so not written back.
// Grid ceil(dim / 256), block 256.
extern "C" __global__ void combine_post_pre_mb(const float *__restrict__ a, const float *__restrict__ out0,
                                               const uint8_t *__restrict__ xch, int dim, int use_cpu, int use_gpu1,
                                               float *__restrict__ h, const float *__restrict__ mixes,
                                               float *__restrict__ y, int collapse) {
  pdl_entry();
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= dim) return;
  const volatile float *yc = (const volatile float *)(xch + XCH_X + 32 * dim);
  const volatile float *y1 = (const volatile float *)(xch + XCH_X + 64 * dim);
  float v = a[i] + out0[i];
  if (use_cpu) v += yc[i];
  if (use_gpu1) v += y1[i];
  if (use_gpu1 > 1) v += more_sums(xch, dim, use_gpu1, i);
  float xv = bf16r(v);
  const float *m = mixes;
  float r0 = h[i], r1 = h[dim + i], r2 = h[2 * dim + i], r3 = h[3 * dim + i], n[4];
#pragma unroll
  for (int k = 0; k < 4; k++) {
    n[k] = bf16r(m[4 + k] * xv + m[8 + k] * r0 + m[12 + k] * r1 + m[16 + k] * r2 + m[20 + k] * r3);
    h[k * dim + i] = n[k];
  }
  if (collapse) y[i] = bf16r(m[0] * n[0] + m[1] * n[1] + m[2] * n[2] + m[3] * n[3]);
}

// LUMA_G1_SPLIT: combine_post_pre_mb with GPU1's sum in two rows (a dual-K layer's two type pairs, computed on GPU1's
// two streams), added here in the order t16d_post_down_p_add adds them (first + second), then into v as before.
// The same bits.
extern "C" __global__ void combine_post_pre_mb_s(const float *__restrict__ a, const float *__restrict__ out0,
                                                 const uint8_t *__restrict__ xch, int dim, int use_cpu, int use_gpu1,
                                                 float *__restrict__ h, const float *__restrict__ mixes,
                                                 float *__restrict__ y, int collapse) {
  pdl_entry();
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= dim) return;
  const volatile float *yc = (const volatile float *)(xch + XCH_X + 32 * dim);
  const volatile float *y1 = (const volatile float *)(xch + XCH_X + 64 * dim);
  float v = a[i] + out0[i];
  if (use_cpu) v += yc[i];
  if (use_gpu1) {
    const float g = y1[i] + y1[dim + i];
    v += g;
  }
  float xv = bf16r(v);
  const float *m = mixes;
  float r0 = h[i], r1 = h[dim + i], r2 = h[2 * dim + i], r3 = h[3 * dim + i], n[4];
#pragma unroll
  for (int k = 0; k < 4; k++) {
    n[k] = bf16r(m[4 + k] * xv + m[8 + k] * r0 + m[12 + k] * r1 + m[16 + k] * r2 + m[20 + k] * r3);
    h[k * dim + i] = n[k];
  }
  if (collapse) y[i] = bf16r(m[0] * n[0] + m[1] * n[1] + m[2] * n[2] + m[3] * n[3]);
}

// LUMA_G1_SPLIT: combine_post_pre_norm with GPU1's sum in two rows (see combine_post_pre_mb_s). The same bits.
extern "C" __global__ __launch_bounds__(1024, 1) void combine_post_pre_norm_s(
    const float *__restrict__ a, const float *__restrict__ out0, const uint8_t *__restrict__ xch,
    int dim, int use_cpu, int use_gpu1, float *__restrict__ h, const float *__restrict__ mixes,
    const float *__restrict__ w, float *__restrict__ y, float eps, int round) {
  pdl_entry();
  __shared__ float sh[32];
  int tid = threadIdx.x;
  const volatile float *yc = (const volatile float *)(xch + XCH_X + 32 * dim);
  const volatile float *y1 = (const volatile float *)(xch + XCH_X + 64 * dim);
  float xp[8];
  float ss = 0.f;
#pragma unroll
  for (int j = 0; j < 8; j++) {
    int i = tid + j * 1024;
    if (i < dim) {
      float v = a[i] + out0[i];
      if (use_cpu) v += yc[i];
      if (use_gpu1) {
        const float g = y1[i] + y1[dim + i];
        v += g;
      }
      float xv = bf16r(v);
      float r0 = h[i], r1 = h[dim + i], r2 = h[2 * dim + i], r3 = h[3 * dim + i], n[4];
#pragma unroll
      for (int k = 0; k < 4; k++) {
        n[k] = bf16r(mixes[4 + k] * xv + mixes[8 + k] * r0 + mixes[12 + k] * r1 + mixes[16 + k] * r2 + mixes[20 + k] * r3);
        h[k * dim + i] = n[k];
      }
      float xval = bf16r(mixes[0] * n[0] + mixes[1] * n[1] + mixes[2] * n[2] + mixes[3] * n[3]);
      xp[j] = xval;
      ss += xval * xval;
    }
  }
  ss = block_sum(ss, sh);
  float r = rsqrtf(ss / dim + eps);
#pragma unroll
  for (int j = 0; j < 8; j++) {
    int i = tid + j * 1024;
    if (i < dim) {
      float o = w[i] * (xp[j] * r);
      y[i] = round ? bf16r(o) : o;
    }
  }
}

// [DS-D99] LUMA_COMBINE_NORM (default on; 0 off): fused combine_post_pre_mb (collapse = 1) + next layer's rmsnorm
// (attn_norm or out_norm). Grid (1, 1, 1), block 1024. Bit-exact to combine_post_pre_mb + rmsnorm (dim <= 8192).
extern "C" __global__ __launch_bounds__(1024, 1) void combine_post_pre_norm(
    const float *__restrict__ a, const float *__restrict__ out0, const uint8_t *__restrict__ xch,
    int dim, int use_cpu, int use_gpu1, float *__restrict__ h, const float *__restrict__ mixes,
    const float *__restrict__ w, float *__restrict__ y, float eps, int round) {
  pdl_entry();
  __shared__ float sh[32];
  int tid = threadIdx.x;
  const volatile float *yc = (const volatile float *)(xch + XCH_X + 32 * dim);
  const volatile float *y1 = (const volatile float *)(xch + XCH_X + 64 * dim);
  float xp[8];
  float ss = 0.f;
#pragma unroll
  for (int j = 0; j < 8; j++) {
    int i = tid + j * 1024;
    if (i < dim) {
      float v = a[i] + out0[i];
      if (use_cpu) v += yc[i];
      if (use_gpu1) v += y1[i];
      if (use_gpu1 > 1) v += more_sums(xch, dim, use_gpu1, i);
      float xv = bf16r(v);
      float r0 = h[i], r1 = h[dim + i], r2 = h[2 * dim + i], r3 = h[3 * dim + i], n[4];
#pragma unroll
      for (int k = 0; k < 4; k++) {
        n[k] = bf16r(mixes[4 + k] * xv + mixes[8 + k] * r0 + mixes[12 + k] * r1 + mixes[16 + k] * r2 + mixes[20 + k] * r3);
        h[k * dim + i] = n[k];
      }
      float xval = bf16r(mixes[0] * n[0] + mixes[1] * n[1] + mixes[2] * n[2] + mixes[3] * n[3]);
      xp[j] = xval;
      ss += xval * xval;
    }
  }
  ss = block_sum(ss, sh);
  float r = rsqrtf(ss / dim + eps);
#pragma unroll
  for (int j = 0; j < 8; j++) {
    int i = tid + j * 1024;
    if (i < dim) {
      float o = w[i] * (xp[j] * r);
      y[i] = round ? bf16r(o) : o;
    }
  }
}

// LUMA_FUSE_TAIL + LUMA_DEFER: fused combine_defer + hc_post_pre_mb (collapse = 1) or hc_post_mb (collapse = 0).
// Grid ceil(dim / 256), block 256.
extern "C" __global__ void combine_defer_post_pre_mb(const float *__restrict__ a, const float *__restrict__ out0,
                                                     const uint8_t *__restrict__ xch, int dim, int use_gpu1, int own_off,
                                                     float *__restrict__ h, int inj_off, const float *__restrict__ post_prev,
                                                     float *__restrict__ post_cur, const float *__restrict__ mixes,
                                                     float *__restrict__ y, int collapse) {
  pdl_entry();
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < 4) post_cur[i] = mixes[4 + i];
  if (i >= dim) return;
  const volatile float *yc = (const volatile float *)(xch + XCH_X + 32 * dim);
  const volatile float *y1 = (const volatile float *)(xch + XCH_X + 64 * dim);
  float v = a[i] + out0[i];
  v += yc[i];
  if (own_off >= 0) v += ((const volatile float *)(xch + own_off))[i];
  if (use_gpu1) v += y1[i];
  if (use_gpu1 > 1) v += more_sums(xch, dim, use_gpu1, i);
  float xv = bf16r(v);
  float r[4] = {h[i], h[dim + i], h[2 * dim + i], h[3 * dim + i]};
  if (inj_off >= 0) {
    float yi = ((const volatile float *)(xch + inj_off))[i];
#pragma unroll
    for (int k = 0; k < 4; k++) r[k] = bf16r(r[k] + post_prev[k] * yi);
  }
  const float *m = mixes;
  float n[4];
#pragma unroll
  for (int k = 0; k < 4; k++) {
    n[k] = bf16r(m[4 + k] * xv + m[8 + k] * r[0] + m[12 + k] * r[1] + m[16 + k] * r[2] + m[20 + k] * r[3]);
    h[k * dim + i] = n[k];
  }
  if (collapse) y[i] = bf16r(m[0] * n[0] + m[1] * n[1] + m[2] * n[2] + m[3] * n[3]);
}

// LUMA_FUSE_TAIL (D-ABL): fused ablate_rows(ABL_ATTN, round=0) + hc_post_pre_mb(mix_a) + rmsnorm(ffn_norm, round=1)
// [+ optional write of normalized x to mapped host hx = xch + XCH_X].
// Requires d <= 8192 (8 * 1024). Exact thread-stride (tid + j * 1024) and block_sum trees as the unfused kernels.
// Grid 1, block 1024.
extern "C" __global__ __launch_bounds__(1024, 1) void ablate_post_pre_norm(
    float *__restrict__ h, const float *__restrict__ a, const float *__restrict__ v, const float *__restrict__ mixes,
    const float *__restrict__ w, float *__restrict__ x, float *__restrict__ hx, int d, float eps) {
  pdl_entry();
  __shared__ float sh[32];
  int tid = threadIdx.x;
  float ax[8], vi[8];
  float s = 0.f;
  if (v) {
#pragma unroll
    for (int j = 0; j < 8; j++) {
      int i = tid + j * 1024;
      if (i < d) {
        float av = a[i], vv = v[i];
        ax[j] = av;
        vi[j] = vv;
        s += vv * av;
      }
    }
    s = ablate_part(block_sum(s, sh), v, d);
  }
  float ss = 0.f;
#pragma unroll
  for (int j = 0; j < 8; j++) {
    int i = tid + j * 1024;
    if (i < d) {
      float xv = v ? (ax[j] - s * vi[j]) : a[i];
      float r0 = h[i], r1 = h[d + i], r2 = h[2 * d + i], r3 = h[3 * d + i], n[4];
#pragma unroll
      for (int k = 0; k < 4; k++) {
        n[k] = bf16r(mixes[4 + k] * xv + mixes[8 + k] * r0 + mixes[12 + k] * r1 + mixes[16 + k] * r2 + mixes[20 + k] * r3);
        h[k * d + i] = n[k];
      }
      float xp = bf16r(mixes[0] * n[0] + mixes[1] * n[1] + mixes[2] * n[2] + mixes[3] * n[3]);
      ax[j] = xp;
      ss += xp * xp;
    }
  }
  ss = block_sum(ss, sh);
  float r = rsqrtf(ss / d + eps);
#pragma unroll
  for (int j = 0; j < 8; j++) {
    int i = tid + j * 1024;
    if (i < d) {
      float o = bf16r(w[i] * (ax[j] * r));
      x[i] = o;
      if (hx) hx[i] = o;
    }
  }
}

// The two layer tails over a cluster of eight blocks a row (sm_90+). One block of 1,024 threads read and wrote a row's
// streams through one SM and, its stores being possible aliases, waited for the mixes and streams again in each of five
// slots; here every thread asks for all it reads at once, from eight SMs. Thread 128 rank + tid does what thread tid of
// the one block did and `tail_sum` adds in its order: the same bits. dim <= 5120.
#define TAIL_CL 8
constexpr int TAIL_N = 5;  // (slots of the cluster's 1,024 threads)
__device__ __forceinline__ void cluster_sync() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
#endif
}
// block_sum over the cluster's 1,024 threads: a warp's sum goes to every block, each adds the 32 of them
__device__ __forceinline__ float tail_sum(float v, float *sh) {
  v = warp_sum(v);
  const int lane = threadIdx.x & 31, w = 4 * (blockIdx.x % TAIL_CL) + (threadIdx.x >> 5);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  if (lane < TAIL_CL) {
    uint32_t a;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(a) : "r"((uint32_t)__cvta_generic_to_shared(sh + w)), "r"(lane));
    asm volatile("st.shared::cluster.f32 [%0], %1;" ::"r"(a), "f"(v) : "memory");
  }
#endif
  cluster_sync();
  return warp_sum(sh[lane]);
}
// h's four rows and x's row at a slot from the attention's or the experts' output xv (hc_post, then hc_pre): the
// products contracted as in the kernels before
__device__ __forceinline__ float tail_mix(const float (&m)[24], float xv, const float (&r)[4], float *__restrict__ h, int d, int i) {
  float n[4];
#pragma unroll
  for (int k = 0; k < 4; k++) {
    n[k] = bf16r(fmaf(m[20 + k], r[3], fmaf(m[16 + k], r[2], fmaf(m[12 + k], r[1], fmaf(m[4 + k], xv, __fmul_rn(m[8 + k], r[0]))))));
    h[k * d + i] = n[k];
  }
  return bf16r(fmaf(m[3], n[3], fmaf(m[2], n[2], fmaf(m[0], n[0], __fmul_rn(m[1], n[1])))));
}
// ablate_post_pre_norm_rows. Grid (8 rows), clusters of 8, block 128.
extern "C" __global__ void ablate_tail_cl(float *__restrict__ h, const float *a, const float *__restrict__ v, const float *mixes,
                                          const float *__restrict__ w, float *__restrict__ x, float *__restrict__ hx, int d, float eps) {
  pdl_entry();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  // Peer st.shared::cluster in tail_sum requires every CTA in the cluster to exist first:
  // arrive now and wait after the initial global loads hide the arrival latency.
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
#endif
  __shared__ float sh[2][32];
  const int tid = 128 * (blockIdx.x % TAIL_CL) + threadIdx.x, t = blockIdx.x / TAIL_CL;
  const size_t at = (size_t)t * d;
  h += 4 * at, a += at, x += at, mixes += t * 24;
  if (hx) hx += at;
  float ax[TAIL_N], vi[TAIL_N], wv[TAIL_N], r[TAIL_N][4], m[24];
#pragma unroll
  for (int k = 0; k < 24; k++) m[k] = mixes[k];
#pragma unroll
  for (int j = 0; j < TAIL_N; j++) {
    const int i = tid + j * 1024;
    ax[j] = vi[j] = wv[j] = r[j][0] = r[j][1] = r[j][2] = r[j][3] = 0.f;
    if (i >= d) continue;
    ax[j] = a[i], wv[j] = w[i];
    if (v) vi[j] = v[i];
#pragma unroll
    for (int k = 0; k < 4; k++) r[j][k] = h[k * d + i];
  }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
#endif
  float s = 0.f;
  if (v) {
#pragma unroll
    for (int j = 0; j < TAIL_N; j++)
      if (tid + j * 1024 < d) s = fmaf(vi[j], ax[j], s);
    s = ablate_part(tail_sum(s, sh[0]), v, d);
  }
  float ss = 0.f;
#pragma unroll
  for (int j = 0; j < TAIL_N; j++) {
    const int i = tid + j * 1024;
    if (i >= d) continue;
    ax[j] = tail_mix(m, v ? __fsub_rn(ax[j], __fmul_rn(s, vi[j])) : ax[j], r[j], h, d, i);
    ss = fmaf(ax[j], ax[j], ss);
  }
  ss = tail_sum(ss, sh[1]);
  const float rn = rsqrtf(ss / d + eps);
#pragma unroll
  for (int j = 0; j < TAIL_N; j++) {
    const int i = tid + j * 1024;
    if (i >= d) continue;
    const float o = bf16r(wv[j] * (ax[j] * rn));
    x[i] = o;
    if (hx) hx[i] = o;
  }
}
// combine_post_pre_norm_rows that waits for the CPU's flag (and GPU1's) itself: launched while the layer's experts still
// run, it holds everything else it reads by then, so the flags are followed by one read of the two sums instead of a
// stream's wait, a launch and every load. Grid (8 rows), clusters of 8, block 128.
extern "C" __global__ void combine_tail_cl(const float *a, const float *out0, const uint8_t *xch, int dim,
                                           int use_gpu1, float *__restrict__ h, const float *mixes, const float *__restrict__ w,
                                           float *__restrict__ y, float eps, int round, int collapse, uint32_t seq) {
  pdl_wait();
  __shared__ float sh[32];
  const int rank = blockIdx.x % TAIL_CL, tid = 128 * rank + threadIdx.x, t = blockIdx.x / TAIL_CL;
  const size_t at = (size_t)t * dim;
  const volatile float *yc = (const volatile float *)(xch + XCH_X + 32 * dim) + at;
  const volatile float *y1 = (const volatile float *)(xch + XCH_X + 64 * dim) + at;
  a += at, out0 += at, y += at, h += 4 * at, mixes += t * 24;
  float v[TAIL_N], wv[TAIL_N], r[TAIL_N][4], m[24], c[TAIL_N], g[TAIL_N];
#pragma unroll
  for (int k = 0; k < 24; k++) m[k] = mixes[k];
#pragma unroll
  for (int j = 0; j < TAIL_N; j++) {
    const int i = tid + j * 1024;
    v[j] = wv[j] = c[j] = g[j] = r[j][0] = r[j][1] = r[j][2] = r[j][3] = 0.f;
    if (i >= dim) continue;
    v[j] = a[i] + out0[i], wv[j] = w[i];
#pragma unroll
    for (int k = 0; k < 4; k++) r[j][k] = h[k * dim + i];
  }
  // GPU1 is nearly always done before the CPU: its sums come over while the CPU works
  if (use_gpu1) {
    if (tid == 0) {
      while (*(const volatile uint32_t *)(xch + 128) < seq) {}
      __threadfence_system();
    }
    cluster_sync();
#pragma unroll
    for (int j = 0; j < TAIL_N; j++)
      if (tid + j * 1024 < dim) g[j] = y1[tid + j * 1024];
  }
  if (tid == 0) {
    while (*(const volatile uint32_t *)(xch + 64) < seq) {}
    __threadfence_system();
  }
  cluster_sync();
  pdl_release();
#pragma unroll
  for (int j = 0; j < TAIL_N; j++)
    if (tid + j * 1024 < dim) c[j] = yc[tid + j * 1024];
  float ss = 0.f;
#pragma unroll
  for (int j = 0; j < TAIL_N; j++) {
    const int i = tid + j * 1024;
    if (i >= dim) continue;
    float s = v[j] + c[j];
    if (use_gpu1) s += g[j];
    v[j] = tail_mix(m, bf16r(s), r[j], h, dim, i);
    ss = fmaf(v[j], v[j], ss);
  }
  if (!collapse) return;  // (only h)
  ss = tail_sum(ss, sh);
  const float rn = rsqrtf(ss / dim + eps);
#pragma unroll
  for (int j = 0; j < TAIL_N; j++) {
    const int i = tid + j * 1024;
    if (i >= dim) continue;
    const float o = wv[j] * (v[j] * rn);
    y[i] = round ? bf16r(o) : o;
  }
}

// LUMA_FUSE_TAIL: router_publish_par when xch + XCH_X was already written by ablate_post_pre_norm on this stream.
// Grid 1, block nthr = (E + 31) & ~31.
extern "C" __global__ void router_publish_par_nox(const float *logits, const float *bias, int *sel, float *wts, int E, int k,
                                                  float route_scale, const float *sel_bonus, uint8_t *xch, uint32_t seq, int tword) {
  pdl_entry();
  __shared__ float sc[512];
  __shared__ uint32_t wk[2][16];
  __shared__ int wi[2][16];
  int *hs = (int *)(xch + XCH_SEL);
  float *hw = (float *)(xch + XCH_WTS);
  router_topk_block(0, logits, bias, sel, wts, E, k, route_scale, sel_bonus, sc, wk, wi);
  __syncthreads();
  if (threadIdx.x < k) {
    hs[threadIdx.x] = sel[threadIdx.x];
    hw[threadIdx.x] = wts[threadIdx.x];
  }
  if (threadIdx.x == 0) *(volatile int *)(xch + XCH_T) = tword;
  __syncthreads();
  if (threadIdx.x == 0) {
    unsigned long long now;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
    *(volatile unsigned long long *)(xch + 8) = now;
    __threadfence_system();
    *(volatile uint32_t *)xch = seq;
  }
}

// [R2] LUMA_ROUTER_FUSE: the BF16 router's GEMV on T <= R rows (E <= 512, dim % 4 == 0; weights past L1), and in the
// block that finishes last the picks, their weights and the route's publication (as router_publish_par_nox, a row after
// the other: the same bits). Every loop asks for all its inputs before it uses one, and a warp picks a row's experts, so
// the rows pick at once. Grid E, block 128; cnt: a zeroed counter, reset by the last block.
template <int R>
__device__ __forceinline__ void router_pub_body(const __nv_bfloat16 *__restrict__ w, const float *x, float *__restrict__ logits,
                                                const float *__restrict__ bias, int *__restrict__ sel, float *__restrict__ wts, int E, int dim, int k,
                                                float route_scale, const float *__restrict__ sel_bonus, uint8_t *xch, uint32_t seq, int tword,
                                                unsigned *__restrict__ cnt) {
  constexpr int AHEAD = 5, NS = 4 * R;  // (loads a thread has under way: slots of 512 inputs; its scores)
  __shared__ float red[R][4];
  __shared__ int last;
  __shared__ float sc[R][512];
  __shared__ uint32_t ky[R][512];
  const int r = blockIdx.x, tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int T = R == 1 ? 1 : tword & 255;
  const size_t base = (size_t)r * dim;
  float acc[R];
#pragma unroll
  for (int t = 0; t < R; t++) acc[t] = 0.f;
  for (int i0 = tid * 4; i0 < dim; i0 += AHEAD * 512) {
    uint2 raw[AHEAD];
    float4 a[R][AHEAD];
#pragma unroll
    for (int q = 0; q < AHEAD; q++) {
      const int i = i0 + 512 * q;
      raw[q] = make_uint2(0u, 0u);
      if (i < dim) asm("ld.global.nc.L1::no_allocate.v2.u32 {%0, %1}, [%2];" : "=r"(raw[q].x), "=r"(raw[q].y) : "l"(w + base + i));
#pragma unroll
      for (int t = 0; t < R; t++) a[t][q] = i < dim && t < T ? *(const float4 *)(x + (size_t)t * dim + i) : make_float4(0.f, 0.f, 0.f, 0.f);
    }
#pragma unroll
    for (int q = 0; q < AHEAD; q++) {
      if (i0 + 512 * q >= dim) break;
      const __nv_bfloat16 *hw = (const __nv_bfloat16 *)&raw[q];
      const float w0 = __bfloat162float(hw[0]), w1 = __bfloat162float(hw[1]), w2 = __bfloat162float(hw[2]), w3 = __bfloat162float(hw[3]);
#pragma unroll
      for (int t = 0; t < R; t++) acc[t] += w0 * a[t][q].x + w1 * a[t][q].y + w2 * a[t][q].z + w3 * a[t][q].w;
    }
  }
#pragma unroll
  for (int t = 0; t < R; t++) {
    if (t >= T) break;
    const float s = warp_sum(acc[t]);
    if (lane == 0) red[t][wid] = s;
  }
  __syncthreads();
  if (tid < T) logits[(size_t)tid * E + r] = red[tid][0] + red[tid][1] + red[tid][2] + red[tid][3];
  __threadfence();
  __syncthreads();
  if (tid == 0) last = atomicAdd(cnt, 1u) == (unsigned)(E - 1);
  __syncthreads();
  if (!last) return;
  __threadfence();
  float lv[NS], bv[NS], sv[NS];
#pragma unroll
  for (int q = 0; q < NS; q++) {
    const int i = tid + 128 * q, e = i % E;
    lv[q] = bv[q] = sv[q] = 0.f;
    if (i < T * E) lv[q] = __ldcg(logits + i), bv[q] = bias[e], sv[q] = sel_bonus ? sel_bonus[e] : 0.f;
  }
#pragma unroll
  for (int q = 0; q < NS; q++) {
    const int i = tid + 128 * q, row = i / E, e = i - row * E;
    if (i < T * E) ky[row][e] = route_key(lv[q], bv[q], sv[q], &sc[row][e]);
  }
  __syncthreads();
  int *hs = (int *)(xch + XCH_SEL);
  float *hw = (float *)(xch + XCH_WTS);
  if (wid < T) {
    float wsum = 0.f;
    const int mine = warp_picks(ky[wid], E, k, [&](int id) { wsum += sc[wid][id]; });
    if (lane < k) {
      const float wv = sc[wid][mine] / (wsum + 1e-20f) * route_scale;
      sel[wid * k + lane] = mine;
      wts[wid * k + lane] = wv;
      hs[wid * k + lane] = mine;
      hw[wid * k + lane] = wv;
    }
  }
  if (tid == 0) {
    *(volatile int *)(xch + XCH_T) = tword;
    *cnt = 0u;
  }
  __syncthreads();
  if (tid == 0) {
    unsigned long long now;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
    *(volatile unsigned long long *)(xch + 8) = now;
    __threadfence_system();
    *(volatile uint32_t *)xch = seq;
  }
}
extern "C" __global__ void __launch_bounds__(128) gemv_bf16_router_pub(
    const __nv_bfloat16 *__restrict__ w, const float *x, float *__restrict__ logits,
    const float *__restrict__ bias, int *__restrict__ sel, float *__restrict__ wts, int E, int dim, int k,
    float route_scale, const float *__restrict__ sel_bonus, uint8_t *xch, uint32_t seq, int tword,
    unsigned *__restrict__ cnt) {
  pdl_entry();
  router_pub_body<1>(w, x, logits, bias, sel, wts, E, dim, k, route_scale, sel_bonus, xch, seq, tword, cnt);
}
// a several-token pass's (T <= 4, the low byte of `tword`)
extern "C" __global__ void __launch_bounds__(128) gemv_bf16_router_pub_rows(
    const __nv_bfloat16 *__restrict__ w, const float *x, float *__restrict__ logits,
    const float *__restrict__ bias, int *__restrict__ sel, float *__restrict__ wts, int E, int dim, int k,
    float route_scale, const float *__restrict__ sel_bonus, uint8_t *xch, uint32_t seq, int tword,
    unsigned *__restrict__ cnt) {
  pdl_entry();
  router_pub_body<4>(w, x, logits, bias, sel, wts, E, dim, k, route_scale, sel_bonus, xch, seq, tword, cnt);
}

// [IDX-1] LUMA_IDX_OPT: dedicated T = 1 indexer_score_i8 using all 4 warps (2 head halves x 2 key halves)
// and half sd shared memory (18.6 KB vs 26.9 KB -> 5 blocks/SM vs 3). Exact same FP32 head accumulation order.
extern "C" __global__ void __launch_bounds__(128) indexer_score_i8_1(const signed char *qc, const float *qu,
                                                                     const signed char *kc, const float *ku,
                                                                     const float *w, float *score, const int *n_vis,
                                                                     int n, const int *blist, const int *ncomp) {
  pdl_entry();
  __shared__ __align__(16) signed char sk[64][144];
  __shared__ float sku[64][4];
  __shared__ float sd[32][65];
  const int s0 = blockIdx.x * 64;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
  const int nv = n_vis[0];
  const int nrow = blist ? *ncomp : n;
  if (blist && s0 >= nrow) return;
  if (!blist && s0 >= nv) {
    if (tid < 64 && s0 + tid < n) score[s0 + tid] = -INFINITY;
    return;
  }
  for (int i = tid; i < 64 * 8; i += 128) {
    const int r = i >> 3, c = (i & 7) * 16, p = s0 + r;
    const int s = blist ? (p < nrow ? blist[p >> 3] * 8 + (p & 7) : nv) : p;
    int4 v = make_int4(0, 0, 0, 0);
    if (s < nv) v = *(const int4 *)(kc + (size_t)s * 128 + c);
    *(int4 *)&sk[r][c] = v;
  }
  for (int i = tid; i < 64 * 4; i += 128) {
    const int r = i >> 2, b = i & 3, p = s0 + r;
    const int s = blist ? (p < nrow ? blist[p >> 3] * 8 + (p & 7) : nv) : p;
    sku[r][b] = s < nv ? ku[(size_t)s * 4 + b] : 0.f;
  }
  __syncthreads();
  const int hb = (warp >> 1) * 16, j0 = (warp & 1) * 4;
  float acc[4][4];
#pragma unroll
  for (int jj = 0; jj < 4; jj++) acc[jj][0] = acc[jj][1] = acc[jj][2] = acc[jj][3] = 0.f;
  const size_t r0 = (size_t)(hb + g), r1 = r0 + 8;
  const signed char *q0 = qc + r0 * 128, *q1 = qc + r1 * 128;
#pragma unroll
  for (int b = 0; b < 4; b++) {
    const unsigned a0 = *(const unsigned *)(q0 + b * 32 + t4 * 4), a1 = *(const unsigned *)(q1 + b * 32 + t4 * 4);
    const unsigned a2 = *(const unsigned *)(q0 + b * 32 + 16 + t4 * 4), a3 = *(const unsigned *)(q1 + b * 32 + 16 + t4 * 4);
    const float u0 = qu[r0 * 4 + b], u1 = qu[r1 * 4 + b];
#pragma unroll
    for (int jj = 0; jj < 4; jj++) {
      const int j = j0 + jj;
      const signed char *kr = &sk[j * 8 + g][b * 32 + t4 * 4];
      const unsigned b0 = *(const unsigned *)kr, b1 = *(const unsigned *)(kr + 16);
      int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
      asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                   : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
                   : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
      const int col = j * 8 + t4 * 2;
      const float k0 = sku[col][b], k1 = sku[col + 1][b];
      acc[jj][0] += (float)c0 * (u0 * k0);
      acc[jj][1] += (float)c1 * (u0 * k1);
      acc[jj][2] += (float)c2 * (u1 * k0);
      acc[jj][3] += (float)c3 * (u1 * k1);
    }
  }
#pragma unroll
  for (int jj = 0; jj < 4; jj++) {
    const int col = (j0 + jj) * 8 + t4 * 2;
    sd[hb + g][col] = acc[jj][0];
    sd[hb + g][col + 1] = acc[jj][1];
    sd[hb + g + 8][col] = acc[jj][2];
    sd[hb + g + 8][col + 1] = acc[jj][3];
  }
  __syncthreads();
  if (tid < 64) {
    const int p = s0 + tid;
    const int s = blist ? (p < nrow ? blist[p >> 3] * 8 + (p & 7) : -1) : p;
    if (p < nrow && s >= 0) {
      float tot = -INFINITY;
      if (s < nv) {
        tot = 0.f;
        for (int h = 0; h < 32; h++) tot += fmaxf(sd[h][tid], 0.f) * w[h];
      }
      score[p] = tot;
    }
  }
}

// [B1-waits] LUMA_IDX_FUSE: fuse rope(inverse=0) + fake_fp4(32, 0) + mxfp4_codes_f32 for decode idx_queries.
// Grid ceil(nh * (hd / 32) / 8), block 256 (one warp per 32-value block; hd and rd multiples of 32).
extern "C" __global__ void rope_mxfp4_codes(const float *__restrict__ x, const float *__restrict__ freqs, int nh,
                                            int hd, int rd, int pos0, signed char *__restrict__ code,
                                            float *__restrict__ unit) {
  pdl_entry();
  const int b = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  const int bph = hd >> 5;
  if (b >= nh * bph) return;
  float v = x[(size_t)b * 32 + lane];
  const int col = (b % bph) * 32 + lane;
  if (col >= hd - rd) {
    const float ang = (float)pos0 * freqs[(col - (hd - rd)) >> 1];
    float s, c;
    sincosf(ang, &s, &c);
    const float u = __shfl_xor_sync(0xffffffffu, v, 1);
    const float a = (lane & 1) ? u : v, bb = (lane & 1) ? v : u;
    v = (lane & 1) ? a * s + bb * c : a * c - bb * s;
  }
  const float s4 = fp4_scale(v, 32, 0);
  v = e2m1_round(fminf(fmaxf(v / s4, -6.f), 6.f)) * s4;
  float am = fabsf(v);
  for (int o = 16; o; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
  const float uu = pow2_ceil(fmaxf(am, 6.f * 1.1754944e-38f) / 6.f) * 0.5f;
  code[(size_t)b * 32 + lane] = (signed char)__float2int_rn(v / uu);
  if (lane == 0) unit[b] = uu;
}

// [B1-waits] LUMA_IDX_FUSE: fuse rmsnorm(round=0) + rope + fake_fp4(32, 0) + mxfp4_codes_f32 for 1 decode index key.
// Grid 1, block id (id <= 1024, id and rd multiples of 32; 128 on DeepSeek).
extern "C" __global__ void idx_k_finish(const float *__restrict__ x, const float *__restrict__ norm_w,
                                        const float *__restrict__ freqs, int id, int rd, float eps, int pos0,
                                        signed char *__restrict__ kc_dst, float *__restrict__ ku_dst) {
  pdl_entry();
  __shared__ float sh[32];
  const int i = threadIdx.x, lane = i & 31, b = i >> 5;
  const float xi = x[i];
  const float ss = block_sum(xi * xi, sh);
  const float r = rsqrtf(ss / id + eps);
  float v = norm_w[i] * (xi * r);
  if (i >= id - rd) {
    const float ang = (float)pos0 * freqs[(i - (id - rd)) >> 1];
    float s, c;
    sincosf(ang, &s, &c);
    const float u = __shfl_xor_sync(0xffffffffu, v, 1);
    const float a = (lane & 1) ? u : v, bb = (lane & 1) ? v : u;
    v = (lane & 1) ? a * s + bb * c : a * c - bb * s;
  }
  const float s4 = fp4_scale(v, 32, 0);
  v = e2m1_round(fminf(fmaxf(v / s4, -6.f), 6.f)) * s4;
  float am = fabsf(v);
  for (int o = 16; o; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
  const float uu = pow2_ceil(fmaxf(am, 6.f * 1.1754944e-38f) / 6.f) * 0.5f;
  kc_dst[i] = (signed char)__float2int_rn(v / uu);
  if (lane == 0) ku_dst[b] = uu;
}

// [B1-waits] LUMA_IDX_FUSE: fuse compress_pool + rmsnorm(round=0) on hd = 512. Grid 1, block hd (<= 1024).
extern "C" __global__ void compress_pool_norm(const float *__restrict__ kv_state, const float *__restrict__ score_state,
                                              const float *__restrict__ norm_w, float *__restrict__ out, int ratio,
                                              int hd, float eps) {
  pdl_entry();
  __shared__ float sh[32];
  const int j = threadIdx.x;
  float mx = -INFINITY;
  for (int s = 0; s < ratio; s++) mx = fmaxf(mx, score_state[s * hd + j]);
  float den = 0.f, num = 0.f;
  for (int s = 0; s < ratio; s++) {
    float e = expf(score_state[s * hd + j] - mx);
    den += e;
    num += kv_state[s * hd + j] * e;
  }
  const float val = bf16r(num / den);
  const float ss = block_sum(val * val, sh);
  const float r = rsqrtf(ss / hd + eps);
  out[j] = norm_w[j] * (val * r);
}

// [B1-waits] LUMA_IDX_FUSE: fuse rope(1 head, inverse=0) + store_fp4_e4m3 on 1 compressed KV row.
// Grid 1, block hd (hd <= 1024, hd and rd multiples of 32).
extern "C" __global__ void rope_store_fp4_e4m3(const float *__restrict__ x, const float *__restrict__ freqs,
                                               uint8_t *__restrict__ dst, int hd, int rd, int pos0) {
  pdl_entry();
  const int col = threadIdx.x, lane = col & 31;
  float v = x[col];
  if (col >= hd - rd) {
    const float ang = (float)pos0 * freqs[(col - (hd - rd)) >> 1];
    float s, c;
    sincosf(ang, &s, &c);
    const float u = __shfl_xor_sync(0xffffffffu, v, 1);
    const float a = (lane & 1) ? u : v, bb = (lane & 1) ? v : u;
    v = (lane & 1) ? a * s + bb * c : a * c - bb * s;
  }
  const float s = fp4_scale(v, 16, 1);
  const uint32_t c = e2m1_code(e2m1_round(fminf(fmaxf(v / s, -6.f), 6.f)));
  const uint32_t hi = __shfl_down_sync(0xffffffffu, c, 1);
  if (!(lane & 1)) dst[col >> 1] = (uint8_t)(c | hi << 4);
  if (!(lane & 15)) dst[(hd >> 1) + (col >> 4)] = (uint8_t)e4m3_code(s);
}

// [DS-P22] LUMA_PF_IDX_CLEAN: fill out[i] = base + i * step for i < n (replaces htod_sync(pb.ns, lat_pos)).
extern "C" __global__ void fill_linear_i32(int *__restrict__ out, int base, int step, int n) {
  pdl_entry();
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = base + i * step;
}

// [DS-P22] LUMA_PF_IDX_CLEAN: fill out[i] = (base + i) / ratio for i < n (replaces htod_sync(pb.ns, ns)).
extern "C" __global__ void fill_div_i32(int *__restrict__ out, int base, int ratio, int n) {
  pdl_entry();
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = (base + i) / ratio;
}

// [DS-P22] LUMA_PF_IDX_CLEAN: dense prefill indexer_score_i8 fused with cand_block=8 topk_blockmax on cand_layer.
// Writes identical score[t][s] plus bmax[t][b] = (tk_key(b == nb_t - 1 ? +inf : block_max), b) or (0, TK_NONE).
extern "C" __global__ void __launch_bounds__(128)
indexer_score_i8_bmax(const signed char *qc, const float *qu, const signed char *kc, const float *ku,
                      const float *w, float *score, uint2 *bmax, const int *n_vis, int n, int T, int nb_max,
                      int qp) {
  pdl_entry();
  __shared__ __align__(16) signed char sk[64][144];
  __shared__ float sku[64][4];
  __shared__ float sd[2][32][65];
  const int s0 = blockIdx.x * 64, tb = blockIdx.y * 2 * qp, te = min(T, tb + 2 * qp);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
  int nv = 0;
  for (int t = tb; t < te; t++) nv = max(nv, n_vis[t]);
  if (s0 >= nv) {
    for (int t0 = tb; t0 < te; t0 += 2) {
      const int ql = tid >> 6, sl = tid & 63, s = s0 + sl, t = t0 + ql;
      if (t < te && s < n) score[(size_t)t * n + s] = -INFINITY;
      if (t < te && (sl & 7) == 0) {
        const int b = s >> 3;
        if (b < nb_max) bmax[(size_t)t * nb_max + b] = make_uint2(0u, TK_NONE);
      }
    }
    return;
  }
  for (int i = tid; i < 64 * 8; i += 128) {
    const int r = i >> 3, c = (i & 7) * 16, s = s0 + r;
    int4 v = make_int4(0, 0, 0, 0);
    if (s < nv) v = *(const int4 *)(kc + (size_t)s * 128 + c);
    *(int4 *)&sk[r][c] = v;
  }
  for (int i = tid; i < 64 * 4; i += 128) {
    const int r = i >> 2, b = i & 3, s = s0 + r;
    sku[r][b] = s < nv ? ku[(size_t)s * 4 + b] : 0.f;
  }
  __syncthreads();
  for (int t0 = tb; t0 < te; t0 += 2) {
    const int ql = warp >> 1, hb = (warp & 1) * 16, t = t0 + ql;
    if (t < te) {
      float acc[8][4];
#pragma unroll
      for (int j = 0; j < 8; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
      const size_t r0 = (size_t)t * 32 + hb + g, r1 = r0 + 8;
      const signed char *q0 = qc + r0 * 128, *q1 = qc + r1 * 128;
#pragma unroll
      for (int b = 0; b < 4; b++) {
        const unsigned a0 = *(const unsigned *)(q0 + b * 32 + t4 * 4), a1 = *(const unsigned *)(q1 + b * 32 + t4 * 4);
        const unsigned a2 = *(const unsigned *)(q0 + b * 32 + 16 + t4 * 4), a3 = *(const unsigned *)(q1 + b * 32 + 16 + t4 * 4);
        const float u0 = qu[r0 * 4 + b], u1 = qu[r1 * 4 + b];
#pragma unroll
        for (int j = 0; j < 8; j++) {
          const signed char *kr = &sk[j * 8 + g][b * 32 + t4 * 4];
          const unsigned b0 = *(const unsigned *)kr, b1 = *(const unsigned *)(kr + 16);
          int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
          asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                       : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
                       : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
          const int col = j * 8 + t4 * 2;
          const float k0 = sku[col][b], k1 = sku[col + 1][b];
          acc[j][0] += (float)c0 * (u0 * k0);
          acc[j][1] += (float)c1 * (u0 * k1);
          acc[j][2] += (float)c2 * (u1 * k0);
          acc[j][3] += (float)c3 * (u1 * k1);
        }
      }
#pragma unroll
      for (int j = 0; j < 8; j++) {
        const int col = j * 8 + t4 * 2;
        sd[ql][hb + g][col] = acc[j][0];
        sd[ql][hb + g][col + 1] = acc[j][1];
        sd[ql][hb + g + 8][col] = acc[j][2];
        sd[ql][hb + g + 8][col + 1] = acc[j][3];
      }
    }
    __syncthreads();
    {
      const int ql = tid >> 6, sl = tid & 63, t = t0 + ql, p = s0 + sl;
      float tot = -INFINITY;
      if (t < te && p < n) {
        if (p < n_vis[t]) {
          tot = 0.f;
          const float *wt = w + (size_t)t * 32;
          for (int h = 0; h < 32; h++) tot += fmaxf(sd[ql][h][sl], 0.f) * wt[h];
        }
        score[(size_t)t * n + p] = tot;
      }
      float mx = tot;
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
      if (t < te && (sl & 7) == 0) {
        const int b = p >> 3;
        if (b < nb_max) {
          const int nb_t = (n_vis[t] + 7) >> 3;
          bmax[(size_t)t * nb_max + b] =
              (b < nb_t) ? make_uint2(tk_key(b == nb_t - 1 ? INFINITY : mx), (uint32_t)b) : make_uint2(0u, TK_NONE);
        }
      }
    }
    __syncthreads();
  }
}

// [DS-P22] LUMA_PF_IDX_CLEAN: dense prefill indexer_score_i8 for decoder index layers (cand_block=8), skipping
// unkept 64-key tiles (CTA-wide) and unkept 8-key sub-tiles (per-query, uniform per warp).
extern "C" __global__ void __launch_bounds__(128)
indexer_score_i8_mask(const signed char *qc, const float *qu, const signed char *kc, const float *ku,
                      const float *w, float *score, const int *n_vis, int n, int T,
                      const uint8_t *__restrict__ keep_mask, int nbmax, int qp) {
  pdl_entry();
  __shared__ __align__(16) signed char sk[64][144];
  __shared__ float sku[64][4];
  __shared__ float sd[2][32][65];
  __shared__ uint32_t s_any_j[4];
  const int s0 = blockIdx.x * 64, tb = blockIdx.y * 2 * qp, te = min(T, tb + 2 * qp);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
  uint32_t my_any = 0;
  const int nq = te - tb;
  const int b0 = s0 >> 3;
  for (int idx = tid; idx < nq * 8; idx += 128) {
    const int t = tb + (idx >> 3), j = idx & 7;
    if (s0 + j * 8 < n_vis[t] && keep_mask[(size_t)t * nbmax + b0 + j]) my_any |= 1u << j;
  }
  for (int o = 16; o > 0; o >>= 1) my_any |= __shfl_xor_sync(0xffffffffu, my_any, o);
  if (lane == 0) s_any_j[warp] = my_any;
  __syncthreads();
  const uint32_t any_j = s_any_j[0] | s_any_j[1] | s_any_j[2] | s_any_j[3];
  if (any_j == 0) {
    for (int t0 = tb; t0 < te; t0 += 2) {
      const int ql = tid >> 6, s = s0 + (tid & 63), t = t0 + ql;
      if (t < te && s < n) score[(size_t)t * n + s] = -INFINITY;
    }
    return;
  }
  int nv = 0;
  for (int t = tb; t < te; t++) nv = max(nv, n_vis[t]);
  for (int i = tid; i < 64 * 8; i += 128) {
    const int r = i >> 3, c = (i & 7) * 16, s = s0 + r;
    if (!((any_j >> (r >> 3)) & 1u)) continue;
    int4 v = make_int4(0, 0, 0, 0);
    if (s < nv) v = *(const int4 *)(kc + (size_t)s * 128 + c);
    *(int4 *)&sk[r][c] = v;
  }
  for (int i = tid; i < 64 * 4; i += 128) {
    const int r = i >> 2, b = i & 3, s = s0 + r;
    if (!((any_j >> (r >> 3)) & 1u)) continue;
    sku[r][b] = s < nv ? ku[(size_t)s * 4 + b] : 0.f;
  }
  __syncthreads();
  for (int t0 = tb; t0 < te; t0 += 2) {
    const int ql = warp >> 1, hb = (warp & 1) * 16, t = t0 + ql;
    uint32_t km = 0;
    if (t < te) {
      const int nvt = n_vis[t];
#pragma unroll
      for (int j = 0; j < 8; j++) {
        if (((any_j >> j) & 1u) && s0 + j * 8 < nvt && keep_mask[(size_t)t * nbmax + b0 + j]) km |= 1u << j;
      }
    }
    if (km != 0) {
      float acc[8][4];
#pragma unroll
      for (int j = 0; j < 8; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
      const size_t r0 = (size_t)t * 32 + hb + g, r1 = r0 + 8;
      const signed char *q0 = qc + r0 * 128, *q1 = qc + r1 * 128;
#pragma unroll
      for (int b = 0; b < 4; b++) {
        const unsigned a0 = *(const unsigned *)(q0 + b * 32 + t4 * 4), a1 = *(const unsigned *)(q1 + b * 32 + t4 * 4);
        const unsigned a2 = *(const unsigned *)(q0 + b * 32 + 16 + t4 * 4), a3 = *(const unsigned *)(q1 + b * 32 + 16 + t4 * 4);
        const float u0 = qu[r0 * 4 + b], u1 = qu[r1 * 4 + b];
#pragma unroll
        for (int j = 0; j < 8; j++) {
          if (!((km >> j) & 1u)) continue;
          const signed char *kr = &sk[j * 8 + g][b * 32 + t4 * 4];
          const unsigned b0k = *(const unsigned *)kr, b1k = *(const unsigned *)(kr + 16);
          int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
          asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                       : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
                       : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0k), "r"(b1k));
          const int col = j * 8 + t4 * 2;
          const float k0 = sku[col][b], k1 = sku[col + 1][b];
          acc[j][0] += (float)c0 * (u0 * k0);
          acc[j][1] += (float)c1 * (u0 * k1);
          acc[j][2] += (float)c2 * (u1 * k0);
          acc[j][3] += (float)c3 * (u1 * k1);
        }
      }
#pragma unroll
      for (int j = 0; j < 8; j++) {
        if (!((km >> j) & 1u)) continue;
        const int col = j * 8 + t4 * 2;
        sd[ql][hb + g][col] = acc[j][0];
        sd[ql][hb + g][col + 1] = acc[j][1];
        sd[ql][hb + g + 8][col] = acc[j][2];
        sd[ql][hb + g + 8][col + 1] = acc[j][3];
      }
    }
    __syncthreads();
    {
      const int ql = tid >> 6, sl = tid & 63, t = t0 + ql, p = s0 + sl;
      if (t < te && p < n) {
        float tot = -INFINITY;
        if (p < n_vis[t] && keep_mask[(size_t)t * nbmax + (p >> 3)]) {
          tot = 0.f;
          const float *wt = w + (size_t)t * 32;
          for (int h = 0; h < 32; h++) tot += fmaxf(sd[ql][h][sl], 0.f) * wt[h];
        }
        score[(size_t)t * n + p] = tot;
      }
    }
    __syncthreads();
  }
}

// [DS-D33 / Strata #6779] GPU top-128 logits extraction + non-finite flag.
// Exact descending order by (val, -id) with NaN canonicalized to -INFINITY (matching sample::argmax / top_k_mask /
// nucleus_fast). Two-stage launch:
//   1. luma_topk128_stage1: grid (nblocks, 1, 1), block 256, nblocks = min(32, ceil(vocab / 256))
//   2. luma_topk128_stage2: grid (1, 1, 1), block 256 -> writes out_vals[128], out_ids[128], out_nf[1]
__device__ __forceinline__ bool luma_topk_better(float va, int ia, float vb, int ib) {
  return (va > vb) || (va == vb && ia < ib);
}

__device__ __forceinline__ void luma_bitonic256_desc(float *sv, int *si, int tid) {
  for (int k = 2; k <= 256; k <<= 1) {
    const bool asc = (tid & k) != 0;
    for (int j = k >> 1; j > 0; j >>= 1) {
      const int ixj = tid ^ j;
      if (ixj > tid) {
        const float va = sv[tid];
        const int ia = si[tid];
        const float vb = sv[ixj];
        const int ib = si[ixj];
        const bool swap = asc ? luma_topk_better(va, ia, vb, ib) : luma_topk_better(vb, ib, va, ia);
        if (swap) {
          sv[tid] = vb;
          si[tid] = ib;
          sv[ixj] = va;
          si[ixj] = ia;
        }
      }
      __syncthreads();
    }
  }
}

extern "C" __global__ void __launch_bounds__(256)
luma_topk128_stage1(const float *__restrict__ logits, int vocab, float *__restrict__ part_vals,
                    int *__restrict__ part_ids, int *__restrict__ part_nf) {
  pdl_entry();
  __shared__ float sv[256];
  __shared__ int si[256];
  __shared__ int scnt;
  const int tid = threadIdx.x;
  const int nblocks = gridDim.x;
  const int chunk = (((vocab + nblocks - 1) / nblocks) + 255) & ~255;
  const int start = blockIdx.x * chunk;
  const int end = start + chunk < vocab ? start + chunk : vocab;

  if (tid < 128) {
    sv[tid] = -INFINITY;
    si[tid] = 0x7fffffff;
  }
  __syncthreads();

  int nf = 0;
  for (int base = start; base < end; base += 256) {
    const int idx = base + tid;
    float v = -INFINITY;
    int id = 0x7fffffff;
    bool qual = false;
    if (idx < end) {
      const float raw = logits[idx];
      if (!isfinite(raw)) nf = 1;
      v = isnan(raw) ? -INFINITY : raw;
      id = idx;
      qual = luma_topk_better(v, id, sv[127], si[127]);
    }
    const int nq = __syncthreads_count(qual);
    if (nq == 0) continue;

    if (nq <= 128) {
      if (tid == 0) scnt = 0;
      if (tid >= 128) {
        sv[tid] = -INFINITY;
        si[tid] = 0x7fffffff;
      }
      __syncthreads();
      if (qual) {
        const int pos = atomicAdd(&scnt, 1);
        sv[128 + pos] = v;
        si[128 + pos] = id;
      }
      __syncthreads();
      luma_bitonic256_desc(sv, si, tid);
    } else {
      if (tid < 128) {
        sv[128 + tid] = v;
        si[128 + tid] = id;
      }
      __syncthreads();
      luma_bitonic256_desc(sv, si, tid);
      if (tid >= 128) {
        sv[tid] = v;
        si[tid] = id;
      }
      __syncthreads();
      luma_bitonic256_desc(sv, si, tid);
    }
  }

  const int blk_nf = __syncthreads_or(nf);
  if (tid < 128) {
    part_vals[blockIdx.x * 128 + tid] = sv[tid];
    part_ids[blockIdx.x * 128 + tid] = si[tid];
  }
  if (tid == 0) part_nf[blockIdx.x] = blk_nf ? 1 : 0;
}

extern "C" __global__ void __launch_bounds__(256)
luma_topk128_stage2(const float *__restrict__ part_vals, const int *__restrict__ part_ids,
                    const int *__restrict__ part_nf, int nblocks, float *__restrict__ out_vals,
                    int *__restrict__ out_ids, int *__restrict__ out_nf) {
  pdl_entry();
  __shared__ float sv[256];
  __shared__ int si[256];
  __shared__ int scnt;
  const int tid = threadIdx.x;
  const int total = nblocks * 128;

  if (tid < 128) {
    sv[tid] = -INFINITY;
    si[tid] = 0x7fffffff;
  }
  __syncthreads();

  for (int base = 0; base < total; base += 256) {
    const int idx = base + tid;
    float v = -INFINITY;
    int id = 0x7fffffff;
    bool qual = false;
    if (idx < total) {
      v = part_vals[idx];
      id = part_ids[idx];
      qual = luma_topk_better(v, id, sv[127], si[127]);
    }
    const int nq = __syncthreads_count(qual);
    if (nq == 0) continue;

    if (nq <= 128) {
      if (tid == 0) scnt = 0;
      if (tid >= 128) {
        sv[tid] = -INFINITY;
        si[tid] = 0x7fffffff;
      }
      __syncthreads();
      if (qual) {
        const int pos = atomicAdd(&scnt, 1);
        sv[128 + pos] = v;
        si[128 + pos] = id;
      }
      __syncthreads();
      luma_bitonic256_desc(sv, si, tid);
    } else {
      if (tid < 128) {
        sv[128 + tid] = v;
        si[128 + tid] = id;
      }
      __syncthreads();
      luma_bitonic256_desc(sv, si, tid);
      if (tid >= 128) {
        sv[tid] = v;
        si[tid] = id;
      }
      __syncthreads();
      luma_bitonic256_desc(sv, si, tid);
    }
  }

  int nf = 0;
  for (int b = tid; b < nblocks; b += 256) {
    if (part_nf[b]) nf = 1;
  }
  const int any_nf = __syncthreads_or(nf);
  if (tid < 128) {
    out_vals[tid] = sv[tid];
    out_ids[tid] = si[tid];
  }
  if (tid == 0) out_nf[0] = any_nf ? 1 : 0;
}

// LUMA_GPU_SAMPLE: GPU-side full categorical sampling (top_k == 0, top_p >= 1.0, T > 0) and
// full-vocab exp-sum helper for GPU top-128 nucleus sampling (top_k == 0, top_p < 1.0, T > 0).
// Both avoid the 517 KiB D2H logits copy and 129K-element host exp() pass on every decode step.
// luma_sample_full_stage1..4 sample gridDim.y rows of logits at once: row r's at logits + r * vocab, what the stages hand
// on at part_* + r * SF_BLKS and out_* + r.
#define SF_BLKS 256   // most blocks of a row's vocabulary
#define SF_CHUNK 2048 // most ids of such a block
extern "C" __global__ void __launch_bounds__(256)
luma_sample_full_stage1(const float *__restrict__ logits, int vocab, float *__restrict__ part_max,
                        int *__restrict__ part_argmax, int *__restrict__ part_nf) {
  pdl_entry();
  const size_t row = blockIdx.y;
  logits += row * vocab, part_max += row * SF_BLKS, part_argmax += row * SF_BLKS, part_nf += row * SF_BLKS;
  __shared__ float sm[256];
  __shared__ int si[256];
  const int tid = threadIdx.x;
  const int nblocks = gridDim.x;
  const int chunk = (vocab + nblocks - 1) / nblocks;
  const int start = blockIdx.x * chunk;
  const int end = (start + chunk < vocab) ? (start + chunk) : vocab;

  float best_v = -INFINITY;
  int best_i = 0x7fffffff;
  int nf = 0;
  for (int idx = start + tid; idx < end; idx += 256) {
    const float raw = logits[idx];
    if (!isfinite(raw)) nf = 1;
    if (raw > best_v) {
      best_v = raw;
      best_i = idx;
    }
  }
  const int blk_nf = __syncthreads_or(nf);
  sm[tid] = best_v;
  si[tid] = best_i;
  __syncthreads();
  for (int stride = 128; stride > 0; stride >>= 1) {
    if (tid < stride) {
      const float vb = sm[tid + stride];
      const int ib = si[tid + stride];
      if (vb > sm[tid] || (vb == sm[tid] && ib < si[tid])) {
        sm[tid] = vb;
        si[tid] = ib;
      }
    }
    __syncthreads();
  }
  if (tid == 0) {
    part_max[blockIdx.x] = sm[0];
    part_argmax[blockIdx.x] = (sm[0] > -INFINITY) ? si[0] : 0;
    part_nf[blockIdx.x] = blk_nf ? 1 : 0;
  }
}

extern "C" __global__ void __launch_bounds__(256)
luma_sample_full_stage2(const float *__restrict__ logits, int vocab,
                        const float *__restrict__ part_max, const int *__restrict__ part_argmax,
                        const int *__restrict__ part_nf, int nblocks, double inv_t,
                        double *__restrict__ part_sum, int *__restrict__ part_last,
                        float *__restrict__ out_mx, int *__restrict__ out_argmax,
                        int *__restrict__ out_nf) {
  pdl_entry();
  const size_t row = blockIdx.y;
  logits += row * vocab, part_max += row * SF_BLKS, part_argmax += row * SF_BLKS, part_nf += row * SF_BLKS;
  part_sum += row * SF_BLKS, part_last += row * SF_BLKS, out_mx += row, out_argmax += row, out_nf += row;
  __shared__ float sm[256];
  __shared__ int si[256];
  __shared__ double ssum[256];
  __shared__ int slast[256];
  const int tid = threadIdx.x;

  float best_v = -INFINITY;
  int best_i = 0x7fffffff;
  int nf = 0;
  for (int b = tid; b < nblocks; b += 256) {
    if (part_nf[b]) nf = 1;
    const float v = part_max[b];
    const int i = part_argmax[b];
    if (v > best_v || (v == best_v && i < best_i)) {
      best_v = v;
      best_i = i;
    }
  }
  const int any_nf = __syncthreads_or(nf) ? 1 : 0;
  sm[tid] = best_v;
  si[tid] = best_i;
  __syncthreads();
  for (int stride = 128; stride > 0; stride >>= 1) {
    if (tid < stride) {
      const float vb = sm[tid + stride];
      const int ib = si[tid + stride];
      if (vb > sm[tid] || (vb == sm[tid] && ib < si[tid])) {
        sm[tid] = vb;
        si[tid] = ib;
      }
    }
    __syncthreads();
  }
  const float mx = sm[0];
  const int global_argmax = (mx > -INFINITY) ? si[0] : 0;
  if (blockIdx.x == 0 && tid == 0) {
    out_mx[0] = mx;
    out_argmax[0] = global_argmax;
    out_nf[0] = any_nf;
  }
  if (!isfinite(mx)) {
    if (tid == 0) {
      part_sum[blockIdx.x] = 0.0;
      part_last[blockIdx.x] = -1;
    }
    return;
  }

  const int chunk = (vocab + nblocks - 1) / nblocks;
  const int start = blockIdx.x * chunk;
  const int end = (start + chunk < vocab) ? (start + chunk) : vocab;
  double tsum = 0.0;
  int tlast = -1;
  for (int idx = start + tid; idx < end; idx += 256) {
    const float raw = logits[idx];
    const double w = isnan(raw) ? 0.0 : exp((double)(raw - mx) * inv_t);
    tsum += w;
    if (w > 0.0) tlast = idx;
  }
  ssum[tid] = tsum;
  slast[tid] = tlast;
  __syncthreads();
  for (int stride = 128; stride > 0; stride >>= 1) {
    if (tid < stride) {
      ssum[tid] += ssum[tid + stride];
      if (slast[tid + stride] > slast[tid]) slast[tid] = slast[tid + stride];
    }
    __syncthreads();
  }
  if (tid == 0) {
    part_sum[blockIdx.x] = ssum[0];
    part_last[blockIdx.x] = slast[0];
  }
}

// The draw, one operation after the other: u of the sum of the blocks' sums less block after block, then less one id's weight
// after the other in the block where that turns negative: the id where it does.
__device__ __forceinline__ void sf_serial(const float *__restrict__ logits, int vocab, const double *part_sum, const int *part_last,
                                          float mx, const int *out_argmax, int any_nf, int nblocks, double inv_t,
                                          double u, int *__restrict__ out_res) {
  __shared__ double sw[2048];
  __shared__ int s_target_blk;
  __shared__ int s_last_blk;
  __shared__ double s_rem;
  __shared__ int s_found;
  const int tid = threadIdx.x;
  if (tid == 0) {
    double total_sum = 0.0;
    int last_blk = -1;
    for (int b = 0; b < nblocks; b++) {
      total_sum += part_sum[b];
      if (part_last[b] >= 0) last_blk = b;
    }
    double r = u * total_sum;
    int target_blk = -1;
    for (int b = 0; b < nblocks; b++) {
      const double ps = part_sum[b];
      if (ps > 0.0) {
        if (r - ps < 0.0) {
          target_blk = b;
          break;
        }
        r -= ps;
      }
    }
    s_target_blk = target_blk;
    s_last_blk = last_blk;
    s_rem = r;
    s_found = 0;
  }
  __syncthreads();
  const int target_blk = s_target_blk;
  const int last_blk = s_last_blk;
  if (target_blk < 0) {
    if (tid == 0) {
      out_res[0] = (last_blk >= 0) ? part_last[last_blk] : out_argmax[0];
      out_res[1] = any_nf;
    }
    return;
  }

  const int chunk = (vocab + nblocks - 1) / nblocks;
  const int start = target_blk * chunk;
  const int end = (start + chunk < vocab) ? (start + chunk) : vocab;
  const int len = (end > start) ? (end - start) : 0;
  double r = s_rem;
  int picked = (part_last[target_blk] >= 0) ? part_last[target_blk]
               : ((last_blk >= 0) ? part_last[last_blk] : out_argmax[0]);
  for (int off = 0; off < len; off += 2048) {
    const int sub = (len - off < 2048) ? (len - off) : 2048;
    for (int j = tid; j < sub; j += 256) {
      const float raw = logits[start + off + j];
      sw[j] = isnan(raw) ? 0.0 : exp((double)(raw - mx) * inv_t);
    }
    __syncthreads();
    if (tid == 0) {
      for (int j = 0; j < sub; j++) {
        const double p = sw[j];
        if (p > 0.0) {
          picked = start + off + j;
          r -= p;
          if (r < 0.0) {
            s_found = 1;
            break;
          }
        }
      }
    }
    __syncthreads();
    if (s_found) break;
  }
  if (tid == 0) {
    out_res[0] = picked;
    out_res[1] = any_nf;
  }
}

// inclusive prefix sums of v over the block's 256 threads
__device__ __forceinline__ double sf_scan(double v, double *sh) {
  const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
  double x = v;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const double y = __shfl_up_sync(0xffffffffu, x, o);
    if (lane >= o) x += y;
  }
  if (lane == 31) sh[w] = x;
  __syncthreads();
  double before = 0.0;
#pragma unroll
  for (int i = 0; i < 8; i++)
    if (i < w) before += sh[i];
  __syncthreads();
  return before + x;
}

// What stage 3 hands to stage 4: the block the draw falls in (-1: ask sf_serial), what is left of it there, and the margin.
struct SfPick {
  double rem, eps;
  int blk, pad;
};

// sf_serial's draw in parallel, in two launches: the block by prefix sums and that block's weights (grid (ceil(chunk / 256),
// rows)), then the id by prefix sums over them. The sums are rounded in another order, so a draw within `eps` of a boundary is
// left to sf_serial: its at most SF_BLKS + SF_CHUNK sequential operations are off by under 1e-12 of the total, `eps` is four
// times that. The ids are sf_serial's.
extern "C" __global__ void __launch_bounds__(256)
luma_sample_full_stage3(const float *__restrict__ logits, int vocab, const double *part_sum, const float *out_mx, int nblocks,
                        double inv_t, double u0, double u1, double u2, double u3, double *__restrict__ wts, SfPick *__restrict__ pick) {
  pdl_entry();
  __shared__ double sh[8], rem;
  const int tid = threadIdx.x, row = blockIdx.y;
  const double u = row == 0 ? u0 : row == 1 ? u1 : row == 2 ? u2 : u3;
  logits += (size_t)row * vocab, part_sum += (size_t)row * SF_BLKS, wts += (size_t)row * SF_CHUNK;
  const float mx = out_mx[row];
  const double ps = tid < nblocks ? part_sum[tid] : 0.0;
  if (!isfinite(mx)) return;
  const double p = sf_scan(ps, sh);
  if (tid == 255) rem = p;
  __syncthreads();
  const double total = rem, eps = 4e-12 * total, r = u * total;
  __syncthreads();
  const bool near = __syncthreads_or(!(fabs(r - p) > eps));
  const int blk = __syncthreads_count(p <= r);
  const bool ok = !near && blk < nblocks;
  if (ok && tid == blk) rem = r - (p - ps);
  __syncthreads();
  if (blockIdx.x == 0 && tid == 0) pick[row].rem = rem, pick[row].eps = eps, pick[row].blk = ok ? blk : -1;
  if (!ok) return;
  const int chunk = (vocab + nblocks - 1) / nblocks, j = blockIdx.x * 256 + tid, id = blk * chunk + j;
  double w = 0.0;
  if (j < chunk && id < vocab) {
    const float raw = logits[id];
    w = isnan(raw) ? 0.0 : exp((double)(raw - mx) * inv_t);
  }
  wts[j] = w;
}
extern "C" __global__ void __launch_bounds__(256)
luma_sample_full_stage4(const float *__restrict__ logits, int vocab, const double *part_sum, const int *part_last,
                        const float *out_mx, const int *out_argmax, const int *out_nf, int nblocks, double inv_t, double u0, double u1,
                        double u2, double u3, const double *wts, const SfPick *pick, int *__restrict__ out_res) {
  pdl_entry();
  __shared__ double sh[8];
  constexpr int E = SF_CHUNK / 256;
  const int tid = threadIdx.x, row = blockIdx.x;
  logits += (size_t)row * vocab, part_sum += (size_t)row * SF_BLKS, part_last += (size_t)row * SF_BLKS, wts += (size_t)row * SF_CHUNK;
  out_argmax += row, out_res += 2 * row;
  const float mx = out_mx[row];
  const int any_nf = out_nf[row], blk = pick[row].blk;
  const double rem = pick[row].rem, eps = pick[row].eps;
  const int chunk = (vocab + nblocks - 1) / nblocks, n = (chunk + 255) / 256 * 256;
  double w[E];
#pragma unroll
  for (int i = 0; i < E; i++) w[i] = tid * E + i < n ? wts[tid * E + i] : 0.0;
  if (!isfinite(mx)) {
    if (tid == 0) out_res[0] = out_argmax[0], out_res[1] = any_nf;
    return;
  }
  if (blk >= 0) {
#pragma unroll
    for (int i = 1; i < E; i++) w[i] += w[i - 1];
    const double before = sf_scan(w[E - 1], sh) - w[E - 1];
    bool near = false;
    int under = 0;  // this thread's ids the draw is behind
#pragma unroll
    for (int i = 0; i < E; i++) {
      const double d = rem - (before + w[i]);
      near |= !(fabs(d) > eps), under += d > 0.0;
    }
    const bool mine = !near && under < E && (tid == 0 || rem - before > eps);
    if (!__syncthreads_or(near) && __syncthreads_count(mine) == 1) {
      if (mine) out_res[0] = blk * chunk + tid * E + under, out_res[1] = any_nf;
      return;
    }
  }
  sf_serial(logits, vocab, part_sum, part_last, mx, out_argmax, any_nf, nblocks, inv_t, row == 0 ? u0 : row == 1 ? u1 : row == 2 ? u2 : u3, out_res);
}

// A token drawn from each of gridDim.y rows of logits as a race (noise.cuh): the largest logit * inv_t + noise, ties to the
// lowest id, NaN never, 0 where nothing can win. Stage 1: the best of a block's share of the ids; stage 2 (grid rows): of the
// blocks', to out[2 row] = {token, whether any logit is not finite}.
struct RaceBest {
  float v;
  int id, nf, pad;
};
__device__ __forceinline__ RaceBest race_block_best(RaceBest b, RaceBest *sh) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
#pragma unroll
  for (int o = 16; o; o >>= 1) {
    const float v = __shfl_xor_sync(0xffffffffu, b.v, o);
    const int id = __shfl_xor_sync(0xffffffffu, b.id, o);
    if (v > b.v || (v == b.v && id < b.id)) b.v = v, b.id = id;
  }
  if (lane == 0) sh[warp] = b;
  b.nf = __syncthreads_or(b.nf);
  b.v = sh[0].v, b.id = sh[0].id;
#pragma unroll
  for (int i = 1; i < 8; i++)
    if (sh[i].v > b.v || (sh[i].v == b.v && sh[i].id < b.id)) b.v = sh[i].v, b.id = sh[i].id;
  return b;
}
extern "C" __global__ void __launch_bounds__(256)
luma_race_blocks(const float *__restrict__ logits, int vocab, float inv_t, uint64_t k0, uint64_t k1, uint64_t k2, uint64_t k3,
                 RaceBest *__restrict__ part) {
  pdl_entry();
  __shared__ RaceBest sh[8];
  const int row = blockIdx.y, nb = gridDim.x, chunk = (vocab + nb - 1) / nb, start = blockIdx.x * chunk, end = min(start + chunk, vocab);
  const uint64_t key = row == 0 ? k0 : row == 1 ? k1 : row == 2 ? k2 : k3;
  logits += (size_t)row * vocab;
  RaceBest b = {-INFINITY, 0x7fffffff, 0, 0};
  for (int i = start + threadIdx.x; i < end; i += 256) {
    const float l = logits[i], v = l * inv_t + race_noise(key, i);
    b.nf |= !isfinite(l);
    if (v > b.v) b.v = v, b.id = i;
  }
  b = race_block_best(b, sh);
  if (threadIdx.x == 0) part[(size_t)row * nb + blockIdx.x] = b;
}
extern "C" __global__ void __launch_bounds__(256) luma_race(const RaceBest *__restrict__ part, int nb, int *__restrict__ out) {
  pdl_entry();
  __shared__ RaceBest sh[8];
  RaceBest b = {-INFINITY, 0x7fffffff, 0, 0};
  if (threadIdx.x < nb) b = part[(size_t)blockIdx.x * nb + threadIdx.x];
  b = race_block_best(b, sh);
  if (threadIdx.x == 0) out[2 * blockIdx.x] = b.v > -INFINITY ? b.id : 0, out[2 * blockIdx.x + 1] = b.nf ? 1 : 0;
}

extern "C" __global__ void __launch_bounds__(256)
luma_sum_exp_stage1(const float *__restrict__ logits, int vocab, const float *__restrict__ mx_ptr,
                    double inv_t, double *__restrict__ part_sum) {
  pdl_entry();
  __shared__ double ssum[256];
  const int tid = threadIdx.x;
  const float mx = mx_ptr[0];
  if (!isfinite(mx)) {
    if (tid == 0) part_sum[blockIdx.x] = 0.0;
    return;
  }
  const int nblocks = gridDim.x;
  const int chunk = (vocab + nblocks - 1) / nblocks;
  const int start = blockIdx.x * chunk;
  const int end = (start + chunk < vocab) ? (start + chunk) : vocab;
  double tsum = 0.0;
  for (int idx = start + tid; idx < end; idx += 256) {
    const float raw = logits[idx];
    tsum += isnan(raw) ? 0.0 : exp((double)(raw - mx) * inv_t);
  }
  ssum[tid] = tsum;
  __syncthreads();
  for (int stride = 128; stride > 0; stride >>= 1) {
    if (tid < stride) ssum[tid] += ssum[tid + stride];
    __syncthreads();
  }
  if (tid == 0) part_sum[blockIdx.x] = ssum[0];
}

extern "C" __global__ void __launch_bounds__(256)
luma_sum_exp_stage2(const double *__restrict__ part_sum, int nblocks, double *__restrict__ out_sum) {
  pdl_entry();
  __shared__ double ps[256];
  for (int b = threadIdx.x; b < nblocks && b < 256; b += 256) ps[b] = part_sum[b];
  __syncthreads();
  if (threadIdx.x == 0) {
    double s = 0.0;
    for (int b = 0; b < nblocks; b++) s += ps[b];
    out_sum[0] = s;
  }
}

#include "qwen.cuh"  // qwen4exp (Qwen3.8-Flash-Next)
#include "qwen_prefill.cuh"  // qwen4exp batched prefill (qwen/prefill.rs)
#include "qwen_moe_i8.cuh"  // qwen4exp batched prefill: routed experts on int8 tensor cores
#include "qwen_m1g.cuh"  // [qwen4-35b] batched prefill: routed EXL3 experts as grouped tensor-core products
#include "qwen_dflash2.cuh"  // [qwen35b-dflash2] the DFlash2 drafter
#include "dspark_int4.cuh"  // DeepSeek's draft model (gpumodel/dspark.rs) on GPUs without sm120a.cu's FP4 tensor cores

#include "shard.cuh"  // LUMA_SPLIT: the partial sums of a split dense half through mapped host memory
