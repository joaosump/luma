// LUMA_PF_M1_I8: prefill's EXL3 mul1 matrix products on the int8 tensor cores (cuBLAS int8 x int8 -> int32), about twice
// the f16 rate, with half the bytes per dequantized weight. A mul1 weight is 887/2^17 (A - 510) - 238/2^17 with A the sum
// of four bytes: its int8 code is that over 4, rounded (error 1.1 units, against the ~150 of a weight). The
// transformed inputs are int8 with one scale a row, 127 / the row's largest magnitude. The int32 sums are exact.

// one unit of (weight code x input code) in y is a row's input scale (which carries PFI8_W) after had128's 1 / sqrt(128)
#define PFI8_W (4.f * 887.f / 131072.f)
#define PFI8_H 0.08838834764831845f

__device__ __forceinline__ float pfi8_x(const float &v) { return v; }
__device__ __forceinline__ float pfi8_x(const __nv_bfloat16 &v) { return __bfloat162float(v); }
__device__ __forceinline__ float pfi8_x(const __half &v) { return __half2float(v); }

// the largest of the block's `m`, `mx` a word a warp
template <int W>
__device__ __forceinline__ float pfi8_blockmax(float m, float (&mx)[W]) {
#pragma unroll
  for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
  if ((threadIdx.x & 31) == 0) mx[threadIdx.x >> 5] = m;
  __syncthreads();
  m = 0.f;
#pragma unroll
  for (int i = 0; i < W; i++) m = fmaxf(m, mx[i]);
  return m;
}

// gather_t16_pre2 to int8: rows[r] of x times each suh, had128, as int8 rows at dst_g / dst_u with their scales at sg / su.
// A block a row: 20 warps of two 128-value groups (cols <= 5120). Grid n_rows, block 640.
template <class X>
__device__ __forceinline__ void pfi8_gather_pre2(const X *x, const int *rows, signed char *dst_g, signed char *dst_u, const __half *suh_g,
                                                 const __half *suh_u, float *sg, float *su, int cols) {
  pdl_entry();
  __shared__ float mg[20], mu[20];
  const int r = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5, groups = cols >> 7;
  float g[2][4], u[2][4], ag = 0.f, au = 0.f;
#pragma unroll
  for (int q = 0; q < 2; q++) {
    const int seg = warp + 20 * q, c = seg * 128 + lane;
    if (seg < groups) {
      const X *xr = x + (size_t)rows[r] * cols + c;
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const float v = pfi8_x(xr[j * 32]);
        g[q][j] = v * __half2float(suh_g[c + j * 32]), u[q][j] = v * __half2float(suh_u[c + j * 32]);
      }
      t16_had128_bfly(g[q], lane);
      t16_had128_bfly(u[q], lane);
#pragma unroll
      for (int j = 0; j < 4; j++) ag = fmaxf(ag, fabsf(g[q][j])), au = fmaxf(au, fabsf(u[q][j]));
    }
  }
  ag = pfi8_blockmax(ag, mg), au = pfi8_blockmax(au, mu);
  const float ig = ag > 0.f ? 127.f / ag : 0.f, iu = au > 0.f ? 127.f / au : 0.f;
#pragma unroll
  for (int q = 0; q < 2; q++) {
    const int seg = warp + 20 * q;
    if (seg < groups) {
      const size_t o = (size_t)r * cols + seg * 128 + lane;
#pragma unroll
      for (int j = 0; j < 4; j++) dst_g[o + j * 32] = (signed char)__float2int_rn(g[q][j] * ig), dst_u[o + j * 32] = (signed char)__float2int_rn(u[q][j] * iu);
    }
  }
  if (threadIdx.x == 0) sg[r] = ag * (PFI8_H * PFI8_W / 127.f), su[r] = au * (PFI8_H * PFI8_W / 127.f);
}
#define PFI8_GATHER(NAME, X)                                                                                                                   \
  extern "C" __global__ void __launch_bounds__(640) NAME(const X *x, const int *rows, signed char *dst_g, signed char *dst_u, const __half *suh_g, \
                                                         const __half *suh_u, float *sg, float *su, int cols) {                                \
    pfi8_gather_pre2(x, rows, dst_g, dst_u, suh_g, suh_u, sg, su, cols);                                                                       \
  }
PFI8_GATHER(gather_t16_pre2_i8, float)
PFI8_GATHER(gather_t16_pre2_xb_i8, __nv_bfloat16)
PFI8_GATHER(gather_h_t16_pre2_i8, __half)

// t16_post_gu_pre from the int32 sums of gate and up (their inputs' scales sg / su) to int8 rows h with their scales sh.
// A block a row: a warp per 128 values (cols <= 2304). Grid rows, block 576.
extern "C" __global__ void __launch_bounds__(576)
    t16_post_gu_pre_i8(const int *gate, const int *up, const float *scg, const float *scu, const __half *sg, const __half *su, const __half *sd_suh,
                       const float *w, signed char *h, float *sh, int cols, float lim) {
  pdl_entry();
  __shared__ float mx[18];
  const int r = blockIdx.x, lane = threadIdx.x & 31, seg = threadIdx.x >> 5, c = seg * 128 + lane;
  const bool on = seg < cols >> 7;
  const size_t i = (size_t)r * cols + c;
  float v[4] = {0.f, 0.f, 0.f, 0.f}, a = 0.f;
  if (on) {
    const float fg = scg[r], fu = scu[r], wt = w[r];
    float g[4], u[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) g[j] = (float)gate[i + j * 32] * fg, u[j] = (float)up[i + j * 32] * fu;
    t16_had128_bfly(g, lane);
    t16_had128_bfly(u, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float gv = fminf(g[j] * PFI8_H * __half2float(sg[c + j * 32]), lim);
      const float uv = fminf(fmaxf(u[j] * PFI8_H * __half2float(su[c + j * 32]), -lim), lim);
      v[j] = bf16r(gv / (1.f + expf(-gv)) * uv * wt) * __half2float(sd_suh[c + j * 32]);
    }
    t16_had128_bfly(v, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) a = fmaxf(a, fabsf(v[j]));
  }
  a = pfi8_blockmax(a, mx);
  const float iv = a > 0.f ? 127.f / a : 0.f;
  if (on) {
#pragma unroll
    for (int j = 0; j < 4; ++j) h[i + j * 32] = (signed char)__float2int_rn(v[j] * iv);
  }
  if (threadIdx.x == 0) sh[r] = a * (PFI8_H * PFI8_W / 127.f);
}

// t16_post_scatter_add from int32 sums, `sc` their inputs' scales; its grid and block
extern "C" __global__ void t16_post_scatter_add_i8(const int *y, const float *sc, const __half *svh, const int *rows, float *out, int cols, int n_rows) {
  pdl_entry();
  const int group = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, groups = cols >> 7, lane = threadIdx.x & 31;
  if (group >= n_rows * groups) return;
  const int r = group / groups, c = (group % groups) * 128 + lane;
  const size_t i = (size_t)r * cols + c, oi = (size_t)rows[r] * cols + c;
  const float f = sc[r];
  float v[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) v[j] = (float)y[i + j * 32] * f;
  t16_had128_bfly(v, lane);
#pragma unroll
  for (int j = 0; j < 4; ++j) out[oi + j * 32] += v[j] * PFI8_H * __half2float(svh[c + j * 32]);
}

// dequant_m1_f16_3 to int8 codes: the same grid and arguments
extern "C" __global__ void dequant_m1_i8_3(int k2g, int k2d, const unsigned char *wg, const unsigned char *wu, const unsigned char *wd, unsigned char *og,
                                           unsigned char *ou, unsigned char *od, int d, int inter, int repacked) {
  pdl_entry();
  __shared__ uint32_t sw[32 * 49];
  const int gx = (d + 511) / 512, ng = gx * (inter / 16), dx = (inter + 511) / 512;
  int b = blockIdx.x;
  if (b < 2 * ng) {
    const bool up = b >= ng;
    b -= up ? ng : 0;
    m1_dequant_f16_at(k2g, up ? wu : wg, up ? ou : og, inter, d, repacked, b % gx, b / gx, sw);
  } else {
    b -= 2 * ng;
    m1_dequant_f16_at(k2d, wd, od, d, inter, repacked, b % dx, b / dx, sw);
  }
}

// ---- the dense matrices (LUMA_PF_M1_I8 bits 2 and 4)

// a row's values before suh, as the f16 path's packs round them: f16 (0), FP8 in blocks of 32 (1), bf16 (2)
template <int KIND>
__device__ __forceinline__ float pfi8_round(float x) {
  if constexpr (KIND == 1) {
    const float s = pow2_ceil(fmaxf(warp_max(fabsf(x)), 1e-4f) / 448.f);
    return e4m3_round(fminf(fmaxf(x / s, -448.f), 448.f)) * s;
  } else if constexpr (KIND == 2) {
    return bf16r(x);
  }
  return x;
}
// pack_t16_pre to int8: a row of x (stride ldx) times suh, had128, as int8 rows [rows][cols] with their scales at sc. A block
// a row, its warps taking the row's 128-value groups in turns of up to four. Grid rows, block 32 ceil(groups / 1, 2 or 4),
// at most 640 (cols <= 10240).
template <int KIND, class X>
__device__ __forceinline__ void pfi8_pack_pre(const X *x, int ldx, signed char *dst, const __half *suh, float *sc, int cols) {
  pdl_entry();
  __shared__ float mx[20];
  const int r = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5, groups = cols >> 7;
  float v[4][4], a = 0.f;
#pragma unroll
  for (int q = 0; q < 4; q++) {
    const int seg = warp + nw * q, c = seg * 128 + lane;
    if (seg < groups) {
      const X *xr = x + (size_t)r * ldx + c;
#pragma unroll
      for (int j = 0; j < 4; j++) v[q][j] = pfi8_round<KIND>(pfi8_x(xr[j * 32])) * __half2float(suh[c + j * 32]);
      t16_had128_bfly(v[q], lane);
#pragma unroll
      for (int j = 0; j < 4; j++) a = fmaxf(a, fabsf(v[q][j]));
    }
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
  if (lane == 0) mx[warp] = a;
  __syncthreads();
  for (int i = 0; i < nw; i++) a = fmaxf(a, mx[i]);
  const float iv = a > 0.f ? 127.f / a : 0.f;
#pragma unroll
  for (int q = 0; q < 4; q++) {
    const int seg = warp + nw * q;
    if (seg < groups) {
      const size_t o = (size_t)r * cols + seg * 128 + lane;
#pragma unroll
      for (int j = 0; j < 4; j++) dst[o + j * 32] = (signed char)__float2int_rn(v[q][j] * iv);
    }
  }
  if (threadIdx.x == 0) sc[r] = a * (PFI8_H * PFI8_W / 127.f);
}
#define PFI8_PACK(NAME, KIND, X)                                                                                                                    \
  extern "C" __global__ void __launch_bounds__(640) NAME(const X *x, int ldx, signed char *dst, const __half *suh, float *sc, int cols) {           \
    pfi8_pack_pre<KIND>(x, ldx, dst, suh, sc, cols);                                                                                                \
  }
PFI8_PACK(pack_t16_pre_i8, 0, float)
PFI8_PACK(pack_t16_pre_fp8_i8, 1, float)
PFI8_PACK(pack_t16_pre_bf16_i8, 2, float)
PFI8_PACK(pack_h_t16_pre_i8, 0, __half)

// t16_post_ld_f16_v4 from int32 sums, `sc` their inputs' scales
extern "C" __global__ void t16_post_ld_i8_v4(const int *src, const float *sc, float *y, int ldy, const __half *svh, int cols, int rows) {
  pdl_entry();
  const int group = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, groups = cols >> 7, lane = threadIdx.x & 31;
  if (group >= rows * groups) return;
  const int r = group / groups, c = (group % groups) * 128 + 4 * lane;
  const int4 s = *(const int4 *)(src + (size_t)r * cols + c);
  const float f = sc[r];
  float v[4] = {(float)s.x * f, (float)s.y * f, (float)s.z * f, (float)s.w * f};
  t16_had128_warp(v, lane);
  const uint2 sv = *(const uint2 *)(svh + c);
  const __half2 h01 = *reinterpret_cast<const __half2 *>(&sv.x), h23 = *reinterpret_cast<const __half2 *>(&sv.y);
  *(float4 *)(y + (size_t)r * ldy + c) =
      make_float4(v[0] * __half2float(__low2half(h01)), v[1] * __half2float(__high2half(h01)), v[2] * __half2float(__low2half(h23)), v[3] * __half2float(__high2half(h23)));
}

// q_post_rope_bf16 from int32 sums, `sc` their inputs' scales
extern "C" __global__ void q_post_rope_i8(const int *s, const float *sc, int lds, const __half *svh, const float *freqs, const int *pos, __nv_bfloat16 *q,
                                          int rows, int cols, int ldq, int hd, int rd) {
  q_post_rope_body([&](int r, size_t i, float(&v)[4]) {
    const int4 a = *(const int4 *)(s + i);
    const float f = sc[r];
    v[0] = (float)a.x * f, v[1] = (float)a.y * f, v[2] = (float)a.z * f, v[3] = (float)a.w * f;
  }, lds, svh, freqs, pos, q, rows, cols, ldq, hd, rd);
}

// dequant_m1x_f16 / _opt to int8 codes
extern "C" __global__ void dequant_m1x_i8(int k2, const unsigned char *w, unsigned char *out, int n, int k) {
  pdl_entry();
  if (k2 == 12) m1x_dequant_k<12>(w, out, n, k);
  else if (k2 == 10) m1x_dequant_k<10>(w, out, n, k);
}
extern "C" __global__ void __launch_bounds__(512) dequant_m1x_i8_opt(int k2, const unsigned char *w, unsigned char *out, int n, int k) { m1x_dequant_opt(k2, w, out, n, k); }
