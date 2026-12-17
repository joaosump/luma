// qwen4exp (Qwen3.8-Flash-Next) decode kernels: hyper-connection mixer (fused), PLE, full attention with the QSA
// indexer, MoE router, raw-GGUF expert GEMVs (exact path) and the GPU <-> CPU expert handoff. Activations f32, one token
// per launch. Graph-friendly: per-token values come from the device parameter block `dp` (i32: [0] pos, [1] handoff
// sequence base). Included at the end of luma.cu (uses ld_h, block_sum, warp_sum, iq_group8 and
// qwen_gdn.cuh's qw_sigmoid). Math: llama.cpp src/models/qwen4exp.cpp (the port's qwen4exp-spec.md).

#define QW_NP 10  // residual sum-of-squares partials per hc stream (one per 256 of the 2560 dims)

__device__ __forceinline__ float qw_silu(float x) { return x / (1.f + expf(-x)); }

__device__ float qw_block_max(float v, float *sh) {
  v = warp_max(v);
  int w = threadIdx.x >> 5, l = threadIdx.x & 31;
  __syncthreads();
  if (l == 0) sh[w] = v;
  __syncthreads();
  int nw = (blockDim.x + 31) >> 5;
  v = (threadIdx.x < nw) ? sh[threadIdx.x] : -INFINITY;
  if (w == 0) v = warp_max(v);
  if (threadIdx.x == 0) sh[0] = v;
  __syncthreads();
  float r = sh[0];
  __syncthreads();
  return r;
}

__device__ __forceinline__ float qw_dot16(const int8_t *q, const float *x) {
  const float4 a = *(const float4 *)x, b = *(const float4 *)(x + 4), c = *(const float4 *)(x + 8), e = *(const float4 *)(x + 12);
  return q[0] * a.x + q[1] * a.y + q[2] * a.z + q[3] * a.w + q[4] * b.x + q[5] * b.y + q[6] * b.z + q[7] * b.w + q[8] * c.x +
         q[9] * c.y + q[10] * c.z + q[11] * c.w + q[12] * e.x + q[13] * e.y + q[14] * e.z + q[15] * e.w;
}
// [qwen4exp-spec2] qw_dot16 with the int8 weights converted once (exactly) for several tokens: the same expression
// (an int8 operand is promoted to float before its product), so the same bits; the conversions per token had made
// the mixer kernels I2F-bound at T = 8
__device__ __forceinline__ void qw_i8f16(const int8_t *q, float *w) {
#pragma unroll
  for (int j = 0; j < 16; j++) w[j] = (float)q[j];
}
__device__ __forceinline__ float qw_dot16v(const float *w, const float4 a, const float4 b, const float4 c, const float4 e) {
  return w[0] * a.x + w[1] * a.y + w[2] * a.z + w[3] * a.w + w[4] * b.x + w[5] * b.y + w[6] * b.z + w[7] * b.w + w[8] * c.x +
         w[9] * c.y + w[10] * c.z + w[11] * c.w + w[12] * e.x + w[13] * e.y + w[14] * e.z + w[15] * e.w;
}
__device__ __forceinline__ float qw_dot16f(const float *w, const float *x) {
  return qw_dot16v(w, *(const float4 *)x, *(const float4 *)(x + 4), *(const float4 *)(x + 8), *(const float4 *)(x + 12));
}

// ---------------------------------------------------------------- hyper-connection residual [hc][D]
// T tokens (blockIdx.z = token t): res [t][hc][D], ssq [t][hc][QW_NP], one row per token in every other buffer.
// res[c] = x0 for every stream, with the sum-of-squares partials ssq [hc][QW_NP]. grid (D / 256, hc, T), block 256;
// x0 rows of ldx floats
extern "C" __global__ void qw_hc_init(const float *x0, int ldx, float *res, float *ssq, int D) {
  pdl_entry();
  __shared__ float sh[32];
  const int i = blockIdx.x * 256 + threadIdx.x, c = blockIdx.y, t = blockIdx.z, np = D >> 8;
  res += (size_t)t * 4 * D;
  ssq += t * 4 * np;
  const float v = x0[(size_t)t * ldx + i];
  res[(size_t)c * D + i] = v;
  const float s = block_sum(v * v, sh);
  if (threadIdx.x == 0) ssq[c * np + blockIdx.x] = s;
}

// res[c][i] += 2 sigmoid(inj[c] / hc) * out[i], with the new partials. grid (D / 256, hc, T), block 256
extern "C" __global__ void qw_hc_post(float *res, const float *out, const float *inj, float *ssq, int D, int hc) {
  pdl_entry();
  __shared__ float sh[32];
  const int i = blockIdx.x * 256 + threadIdx.x, c = blockIdx.y, t = blockIdx.z, np = D >> 8;
  res += (size_t)t * hc * D;
  out += (size_t)t * D;
  inj += t * hc;
  ssq += t * hc * np;
  const float w = 2.f * qw_sigmoid(inj[c] * (1.f / hc));
  const float v = res[(size_t)c * D + i] + out[i] * w;
  res[(size_t)c * D + i] = v;
  const float s = block_sum(v * v, sh);
  if (threadIdx.x == 0) ssq[c * np + blockIdx.x] = s;
}
// [qwen4-35b] QW_PF_L2: qw_hc_post with the stream's residual value and inject weight loaded before the PDL wait (res and
// inj are written two or more launches back: the previous hc_post or qw_ple, the mixer's first half); the same values
extern "C" __global__ void qw_hc_post_pf(float *res, const float *out, const float *inj, float *ssq, int D, int hc) {
  __shared__ float sh[32];
  const int i = blockIdx.x * 256 + threadIdx.x, c = blockIdx.y, t = blockIdx.z, np = D >> 8;
  res += (size_t)t * hc * D;
  out += (size_t)t * D;
  inj += t * hc;
  ssq += t * hc * np;
  const float w = 2.f * qw_sigmoid(inj[c] * (1.f / hc));
  const float r = res[(size_t)c * D + i];
  pdl_entry();
  const float v = r + out[i] * w;
  res[(size_t)c * D + i] = v;
  const float s = block_sum(v * v, sh);
  if (threadIdx.x == 0) ssq[c * np + blockIdx.x] = s;
}
// ... and the FFN's qw_moe_out_gpu folded in: o = yg + sh sigmoid(sg) as qw_moe_out_gpu makes it, never stored. The shared
// expert's sh (its aux branch joins right before this kernel: a full dependency) and the router's gate row sg (three
// launches back) are loaded before the wait too; only the routed sum yg is the previous kernel's.
extern "C" __global__ void qw_hc_post_moe_pf(float *res, const float *yg, const float *shy, const float *sg, int ldg,
                                             const float *inj, float *ssq, int D, int hc) {
  __shared__ float sh[32];
  const int i = blockIdx.x * 256 + threadIdx.x, c = blockIdx.y, t = blockIdx.z, np = D >> 8;
  res += (size_t)t * hc * D;
  inj += t * hc;
  ssq += t * hc * np;
  const float w = 2.f * qw_sigmoid(inj[c] * (1.f / hc));
  const float r = res[(size_t)c * D + i];
  const float shv = shy[(size_t)t * D + i], sgv = qw_sigmoid(sg[(size_t)t * ldg]);
  pdl_entry();
  const float o = yg[(size_t)t * D + i] + shv * sgv;
  const float v = r + o * w;
  res[(size_t)c * D + i] = v;
  const float s = block_sum(v * v, sh);
  if (threadIdx.x == 0) ssq[c * np + blockIdx.x] = s;
}

// hc mixer, first half. rs[c] = rsqrt(mean(res_c^2) + eps) from the partials; xn = res * rs * gamma (never stored).
// Blocks [0, R): row r of the down projection (Q8_0 repacked: int8 [R][hc D], f16 scales per 32), warp c over stream c:
//   lo[r] = silu(0.25 * sum_c rs[c] * (W_r[c D ..] . (res_c * gamma_c)))
// Blocks [R, R + hc) (only with winj): inject row b (bf16 [hc][hc D]), warp c over stream c:
//   inj[b] = sum_c rs[c] * (winj_b[c D ..] . (res_c * gamma_c)).  rs goes to rs_out (block 0). block 128 (hc = 4),
// grid R (+ hc). [qwen4exp] All T (<= MAXT) tokens per block: the weight row is read once (a block per token read it T
// times); each token's arithmetic is the one-token kernel's. [qwen4exp-spec2] For verify windows (qw_mix_a4): NR = 4
// down rows per block and TB = 2 tokens per block (blockIdx.y the token pair), grid (R / 4 (+ hc), ceil(T / 2)): a
// block per row read all T tokens' streams, mostly from L2 (at T = 8 3.6x the T = 1 time), and 4 rows x 8 tokens per
// block left 8% occupancy; a row's arithmetic is unchanged.
template <int NR, int TB>
__device__ __forceinline__ void qw_mix_a_body(const float *res, const float *ssq, const float *gam, const int8_t *wq,
                                              const __half *wd, int R, const __nv_bfloat16 *winj, float *lo, float *inj,
                                              float *rs_out, int D, float eps, int T) {
  __shared__ float rs[TB][4], part[NR][TB][4];
  // this block's tokens: t0 .. t0 + T - 1
  const int t0 = blockIdx.y * TB, np = D >> 8;
  T = min(TB, T - t0);
  res += (size_t)t0 * 4 * D;
  ssq += t0 * 4 * np;
  lo += t0 * R;
  inj += t0 * 4;
  rs_out += t0 * 4;
  const int c = threadIdx.x >> 5, lane = threadIdx.x & 31, K = 4 * D, nrb = R / NR;
  if ((int)threadIdx.x < 4 * T) {
    const int t = threadIdx.x >> 2, cc = threadIdx.x & 3;
    float s = 0.f;
    for (int j = 0; j < np; j++) s += ssq[t * 4 * np + cc * np + j];
    rs[t][cc] = rsqrtf(s / D + eps);
  }
  const float *g = gam + (size_t)c * D;
  float a[NR][TB];
#pragma unroll
  for (int q = 0; q < NR; q++)
#pragma unroll
    for (int t = 0; t < TB; t++) a[q][t] = 0.f;
  const bool down = (int)blockIdx.x < nrb;
  if (down) {
    const int r0 = blockIdx.x * NR;
    for (int i = lane * 16; i < D; i += 512) {
      float wf[NR][16], dd[NR];
#pragma unroll
      for (int q = 0; q < NR; q++) {
        const int4 raw = __ldg((const int4 *)(wq + (size_t)(r0 + q) * K + (size_t)c * D + i));
        qw_i8f16((const int8_t *)&raw, wf[q]);
        dd[q] = __half2float(wd[(size_t)(r0 + q) * (K / 32) + c * (D / 32) + i / 32]);
      }
#pragma unroll
      for (int t = 0; t < TB; t++) {
        if (t >= T) break;
        const float *x = res + (size_t)t * 4 * D + (size_t)c * D;
        float xg[16];
#pragma unroll
        for (int j = 0; j < 16; j += 4) {
          const float4 xv = *(const float4 *)(x + i + j), gv = *(const float4 *)(g + i + j);
          xg[j] = xv.x * gv.x, xg[j + 1] = xv.y * gv.y, xg[j + 2] = xv.z * gv.z, xg[j + 3] = xv.w * gv.w;
        }
#pragma unroll
        for (int q = 0; q < NR; q++) a[q][t] += dd[q] * qw_dot16f(wf[q], xg);
      }
    }
  } else {
    const __nv_bfloat16 *wr = winj + (size_t)(blockIdx.x - nrb) * K + (size_t)c * D;
    for (int i = lane * 8; i < D; i += 256) {
      const uint4 raw = *(const uint4 *)(wr + i);
      const __nv_bfloat16 *hw = (const __nv_bfloat16 *)&raw;
#pragma unroll
      for (int t = 0; t < TB; t++) {
        if (t >= T) break;
        const float *x = res + (size_t)t * 4 * D + (size_t)c * D;
#pragma unroll
        for (int j = 0; j < 8; j++) a[0][t] += __bfloat162float(hw[j]) * (x[i + j] * g[i + j]);
      }
    }
  }
#pragma unroll
  for (int q = 0; q < NR; q++)
#pragma unroll
    for (int t = 0; t < TB; t++) {
      if (t >= T) break;
      a[q][t] = warp_sum(a[q][t]);
    }
  __syncthreads();
  if (lane == 0) {
#pragma unroll
    for (int q = 0; q < NR; q++)
#pragma unroll
      for (int t = 0; t < TB; t++) {
        if (t >= T) break;
        part[q][t][c] = a[q][t] * rs[t][c];
      }
  }
  __syncthreads();
  if (blockIdx.x == 0 && (int)threadIdx.x < T)
    for (int k = 0; k < 4; k++) rs_out[threadIdx.x * 4 + k] = rs[threadIdx.x][k];
  if ((int)threadIdx.x >= (down ? NR : 1) * T) return;
  const int q = threadIdx.x / T, t = threadIdx.x - q * T;
  const float v = ((part[q][t][0] + part[q][t][1]) + part[q][t][2]) + part[q][t][3];
  if (down) lo[t * R + blockIdx.x * NR + q] = qw_silu(v * 0.25f);
  else inj[t * 4 + blockIdx.x - nrb] = v;
}
extern "C" __global__ void __launch_bounds__(128) qw_mix_a(const float *res, const float *ssq, const float *gam, const int8_t *wq,
                                                          const __half *wd, int R, const __nv_bfloat16 *winj, float *lo, float *inj,
                                                          float *rs_out, int D, float eps, int T) {
  pdl_entry();
  qw_mix_a_body<1, MAXT>(res, ssq, gam, wq, wd, R, winj, lo, inj, rs_out, D, eps, T);
}
extern "C" __global__ void __launch_bounds__(128) qw_mix_a4(const float *res, const float *ssq, const float *gam, const int8_t *wq,
                                                           const __half *wd, int R, const __nv_bfloat16 *winj, float *lo, float *inj,
                                                           float *rs_out, int D, float eps, int T) {
  pdl_entry();
  qw_mix_a_body<4, 2>(res, ssq, gam, wq, wd, R, winj, lo, inj, rs_out, D, eps, T);
}

// hc mixer, second half: a warp per output i: gate_c = W_up[c D + i] . lo (Q8_0 repacked rows of R inputs), then
// h[i] = (sum_c xn_c[i] * sigmoid(gate_c)) / 4. grid D / 4, block 128; [qwen4exp] all T tokens per warp (weights read
// once), each token's arithmetic the one-token kernel's. [qwen4exp-spec2] lo [T][R] staged in shared memory (read per
// warp it came mostly from L2: at T = 8 4.8x the T = 1 time), as float4s [t][q][chunk] (chunk = 16 inputs, q its
// quarter) so a warp's reads hit distinct banks; R <= QW_RMAX.
#define QW_RMAX 320
extern "C" __global__ void __launch_bounds__(128) qw_mix_b(const float *res, const float *rs, const float *gam, const int8_t *wq,
                                                          const __half *wd, int R, const float *lo, float *h, int D, int T) {
  pdl_entry();
  __shared__ float4 los4[MAXT * QW_RMAX / 4];
  const int nch = R / 16;
  for (int e = threadIdx.x; e < T * R / 4; e += 128) {
    const int t = e / (R / 4), f = e - t * (R / 4);
    los4[(t * 4 + (f & 3)) * nch + (f >> 2)] = ((const float4 *)lo)[e];
  }
  __syncthreads();
  const int i = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (i >= D) return;
  float a[MAXT][4];
#pragma unroll
  for (int t = 0; t < MAXT; t++) a[t][0] = a[t][1] = a[t][2] = a[t][3] = 0.f;
  for (int j = lane; j < 4 * nch; j += 32) {
    const int c = j / nch, ch = j - c * nch;
    const size_t r = (size_t)c * D + i;
    const int4 raw = __ldg((const int4 *)(wq + r * R + ch * 16));
    float wf[16];
    qw_i8f16((const int8_t *)&raw, wf);
    const float dd = __half2float(wd[r * (R / 32) + ch / 2]);
#pragma unroll
    for (int t = 0; t < MAXT; t++) {
      if (t >= T) break;
      const float4 *xq = los4 + t * 4 * nch + ch;
      const float v = dd * qw_dot16v(wf, xq[0], xq[nch], xq[2 * nch], xq[3 * nch]);
      a[t][0] += c == 0 ? v : 0.f;
      a[t][1] += c == 1 ? v : 0.f;
      a[t][2] += c == 2 ? v : 0.f;
      a[t][3] += c == 3 ? v : 0.f;
    }
  }
  // the gates of token t to lane t (warp_sum leaves the sum in every lane), which writes h for it
  float g0 = 0.f, g1 = 0.f, g2 = 0.f, g3 = 0.f;
#pragma unroll
  for (int t = 0; t < MAXT; t++) {
    if (t >= T) break;
    const float s0 = warp_sum(a[t][0]), s1 = warp_sum(a[t][1]), s2 = warp_sum(a[t][2]), s3 = warp_sum(a[t][3]);
    if (lane == t) g0 = s0, g1 = s1, g2 = s2, g3 = s3;
  }
  if (lane < T) {
    const int t = lane;
    const float *rt = res + (size_t)t * 4 * D, *st = rs + t * 4;
    float m = ((rt[i] * st[0]) * gam[i]) * qw_sigmoid(g0);
    m += ((rt[D + i] * st[1]) * gam[D + i]) * qw_sigmoid(g1);
    m += ((rt[2 * D + i] * st[2]) * gam[2 * D + i]) * qw_sigmoid(g2);
    m += ((rt[3 * D + i] * st[3]) * gam[3 * D + i]) * qw_sigmoid(g3);
    h[(size_t)t * D + i] = m * 0.25f;
  }
}

// [qwen4exp-spec4] The hc mixer on fp16 tensor cores (QW_MIX_MMA, QwenGpu::set_mix_mma): both halves as mma.sync
// m16n8k16 GEMVs whose 8 columns are the T <= 8 tokens, so a verify window's rows cost about one token's (qw_mix_a4 /
// qw_mix_b read the activations per row and token: +0.33 ms per verify row on the 3090, nsys spec4 p5), and the weights
// stream near DRAM speed (qw_mix_a + qw_mix_b at T = 1: 1.78 ms per pass for 0.68 GB). Another arithmetic, the same for
// every T (plain and speculative decoding stay identical): weights f16(q d) as the dense mma GEMVs' q8r, activations
// split in two f16 parts (hi = f16(x), lo = f16(x - hi)), the stream norm rs folded into the first half's activations.
// 64-column chunks: thread (g, c) = (lane / 4, lane % 4) takes columns 16 c .. 16 c + 15 of a chunk for rows g, g + 8
// and the same columns of token g; mma s (0..3) takes columns 16 c + 4 s .. + 3 in its k slots 2c, 2c + 1, 2c + 8, 2c + 9.
// 16 int8 weights (one Q8_0 scale) -> 8 half2 f16(q d): weights 2 i, 2 i + 1 in w[i]
__device__ __forceinline__ void qw_mm_w16v(const uint4 raw, __half d, uint32_t (&w)[8]) {
  const __half2 s = __half2half2(d), off = __float2half2_rn(1152.f);
  const uint32_t v[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
  for (int p = 0; p < 4; p++) {
    const uint32_t u = v[p] ^ 0x80808080u;  // q + 128
#pragma unroll
    for (int j = 0; j < 2; j++) {
      const uint32_t h = __byte_perm(u, 0x64646464u, j ? 0x4342 : 0x4140);
      const __half2 x = __hmul2(__hsub2(*(const __half2 *)&h, off), s);
      w[2 * p + j] = *(const uint32_t *)&x;
    }
  }
}
// one chunk: 16 activations a[0..15] of token g -> the B fragments (hi, lo), then the 8 mma of rows g / g + 8
__device__ __forceinline__ void qw_mm_chunk(float (&acc)[4], const uint32_t (&wa)[8], const uint32_t (&wb)[8], const float (&a)[16]) {
  uint32_t xh[8], xl[8];
#pragma unroll
  for (int u = 0; u < 8; u++) q6m_split(a[2 * u], a[2 * u + 1], xh[u], xl[u]);
#pragma unroll
  for (int s = 0; s < 4; s++) {
    q6m_mma(acc, wa[2 * s], wb[2 * s], wa[2 * s + 1], wb[2 * s + 1], xh[2 * s], xh[2 * s + 1]);
    q6m_mma(acc, wa[2 * s], wb[2 * s], wa[2 * s + 1], wb[2 * s + 1], xl[2 * s], xl[2 * s + 1]);
  }
}
#define QW_MIXM_NW 8   // qw_mixm_a: warps per block
#define QW_MIXM_KS 4   // qw_mixm_a: blocks (k slices) per 16 down rows
#define QW_MIXM_PER 5  // qw_mixm_a: chunks per warp (hc D / 64 / (KS NW)), qw_mixm_b: chunks of the rank (R / 64)
// First half: lo[t][r] = silu(0.25 W_r . x_t), x_t[c D + i] = (res_t[c][i] gamma[c][i]) rs_t[c] (Q8_0 rows of hc D
// inputs); blocks [0, R / 16 * KS): 16 rows x one k slice (8 warps of K / 64 / (KS NW) chunks each), sums to
// part [KS][R / 16][32 lanes] float4, the slice's last block (cnt [R / 16], reset by it) adds the KS sums in order;
// blocks [R / 16 * KS, + hc) (only with winj): inject row b on CUDA cores, inj[t][b] = winj_b . x_t. rs[t][c] as
// qw_mix_a's, to rs_out. grid R / 16 * KS (+ hc), block 256; R % 16 == 0, (hc D / 64) % (KS NW) == 0.
template <int PER>
__device__ __forceinline__ void qw_mixm_a_body(const float *res, const float *ssq, const float *gam, const int8_t *wq,
                                               const __half *wd, int R, const __nv_bfloat16 *winj, float *lo, float *inj,
                                               float *rs_out, int D, float eps, int T, float4 *part, unsigned *cnt) {
  __shared__ float rs[MAXT][4], rr[QW_MIXM_NW][MAXT];
  __shared__ float4 red[QW_MIXM_NW][32];
  __shared__ int last;
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, g = lane >> 2, c = lane & 3;
  const int K = 4 * D, nrg = R / 16, np = D >> 8;
  if ((int)threadIdx.x < 4 * T) {
    const int t = threadIdx.x >> 2, cc = threadIdx.x & 3;
    float s = 0.f;
    for (int j = 0; j < np; j++) s += ssq[t * 4 * np + cc * np + j];
    rs[t][cc] = rsqrtf(s / D + eps);
    if (blockIdx.x == 0) rs_out[t * 4 + cc] = rs[t][cc];
  }
  __syncthreads();
  if ((int)blockIdx.x >= nrg * QW_MIXM_KS) {
    const int b = blockIdx.x - nrg * QW_MIXM_KS;
    const __nv_bfloat16 *wr = winj + (size_t)b * K;
    float a[MAXT];
#pragma unroll
    for (int t = 0; t < MAXT; t++) a[t] = 0.f;
    for (int i = threadIdx.x * 8; i < K; i += blockDim.x * 8) {
      const uint4 raw = *(const uint4 *)(wr + i);
      const __nv_bfloat16 *hw = (const __nv_bfloat16 *)&raw;
      const int cc = i / D;
#pragma unroll
      for (int t = 0; t < MAXT; t++) {
        if (t >= T) break;
        const float *x = res + (size_t)t * K + i;
        const float r = rs[t][cc];
        float s = 0.f;
#pragma unroll
        for (int j = 0; j < 8; j++) s += __bfloat162float(hw[j]) * ((x[j] * gam[i + j]) * r);
        a[t] += s;
      }
    }
#pragma unroll
    for (int t = 0; t < MAXT; t++) {
      if (t >= T) break;
      a[t] = warp_sum(a[t]);
      if (lane == 0) rr[w][t] = a[t];
    }
    __syncthreads();
    if ((int)threadIdx.x < T) {
      float v = 0.f;
      for (int k = 0; k < QW_MIXM_NW; k++) v += rr[k][threadIdx.x];
      inj[threadIdx.x * 4 + b] = v;
    }
    return;
  }
  const int rg = blockIdx.x / QW_MIXM_KS, ks = blockIdx.x - rg * QW_MIXM_KS;
  const int ch0 = (ks * QW_MIXM_NW + w) * PER;
  const size_t ra = (size_t)rg * 16 + g, rb = ra + 8;
  const bool tok = g < T;
  const float *xr = res + (size_t)(tok ? g : 0) * K;
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  // every chunk's weights in flight first (one memory round trip, not one per chunk)
  uint4 ua[PER], ub[PER];
  __half sa[PER], sb[PER];
#pragma unroll
  for (int u = 0; u < PER; u++) {
    const int k0 = (ch0 + u) * 64 + 16 * c;
    ua[u] = ldg_na_u4(wq + ra * K + k0), ub[u] = ldg_na_u4(wq + rb * K + k0);
    sa[u] = wd[ra * (K / 32) + k0 / 32], sb[u] = wd[rb * (K / 32) + k0 / 32];
  }
#pragma unroll
  for (int u = 0; u < PER; u++) {
    const int ch = ch0 + u, k0 = ch * 64 + 16 * c;
    uint32_t wa[8], wb[8];
    qw_mm_w16v(ua[u], sa[u], wa);
    qw_mm_w16v(ub[u], sb[u], wb);
    float a[16];
    if (tok) {
      const float r = rs[g][(ch * 64) / D];
#pragma unroll
      for (int u = 0; u < 4; u++) {
        const float4 xv = *(const float4 *)(xr + k0 + 4 * u), gv = *(const float4 *)(gam + k0 + 4 * u);
        a[4 * u] = (xv.x * gv.x) * r, a[4 * u + 1] = (xv.y * gv.y) * r, a[4 * u + 2] = (xv.z * gv.z) * r, a[4 * u + 3] = (xv.w * gv.w) * r;
      }
    } else {
#pragma unroll
      for (int u = 0; u < 16; u++) a[u] = 0.f;
    }
    qw_mm_chunk(acc, wa, wb, a);
  }
  red[w][lane] = make_float4(acc[0], acc[1], acc[2], acc[3]);
  __syncthreads();
  if (w == 0) {
    float4 v = red[0][lane];
#pragma unroll
    for (int k = 1; k < QW_MIXM_NW; k++) {
      const float4 u = red[k][lane];
      v.x += u.x, v.y += u.y, v.z += u.z, v.w += u.w;
    }
    part[((size_t)ks * nrg + rg) * 32 + lane] = v;
    __threadfence();
  }
  __syncthreads();
  if (threadIdx.x == 0) last = atomicAdd(cnt + rg, 1u) == QW_MIXM_KS - 1;
  __syncthreads();
  if (!last || w != 0) return;
  __threadfence();
  float4 v = __ldcg(part + (size_t)rg * 32 + lane);
#pragma unroll
  for (int k = 1; k < QW_MIXM_KS; k++) {
    const float4 u = __ldcg(part + ((size_t)k * nrg + rg) * 32 + lane);
    v.x += u.x, v.y += u.y, v.z += u.z, v.w += u.w;
  }
  // v.x, v.y: row ra, tokens 2c, 2c + 1; v.z, v.w: row rb
  const int t0 = 2 * c;
  if (t0 < T) lo[(size_t)t0 * R + ra] = qw_silu(v.x * 0.25f), lo[(size_t)t0 * R + rb] = qw_silu(v.z * 0.25f);
  if (t0 + 1 < T) lo[(size_t)(t0 + 1) * R + ra] = qw_silu(v.y * 0.25f), lo[(size_t)(t0 + 1) * R + rb] = qw_silu(v.w * 0.25f);
  if (lane == 0) cnt[rg] = 0u;
}
extern "C" __global__ void __launch_bounds__(32 * QW_MIXM_NW) qw_mixm_a(const float *res, const float *ssq, const float *gam, const int8_t *wq,
                                                                     const __half *wd, int R, const __nv_bfloat16 *winj, float *lo, float *inj,
                                                                     float *rs_out, int D, float eps, int T, float4 *part, unsigned *cnt) {
  pdl_entry();
  qw_mixm_a_body<5>(res, ssq, gam, wq, wd, R, winj, lo, inj, rs_out, D, eps, T, part, cnt);
}
extern "C" __global__ void __launch_bounds__(32 * QW_MIXM_NW) qw_mixm_a_p4(const float *res, const float *ssq, const float *gam, const int8_t *wq,
                                                                        const __half *wd, int R, const __nv_bfloat16 *winj, float *lo, float *inj,
                                                                        float *rs_out, int D, float eps, int T, float4 *part, unsigned *cnt) {
  pdl_entry();
  qw_mixm_a_body<4>(res, ssq, gam, wq, wd, R, winj, lo, inj, rs_out, D, eps, T, part, cnt);
}
// [Q-DEC-3] qw_mixm_a with 2 inject rows per block (grid R / 16 * KS + hc / 2 = 82 blocks = 1.00 wave on 82 SMs,
// eliminating the 2-block Wave-2 tail) and double-buffered ua[2] / ub[2] (-24 regs/thread vs ua[5] / ub[5]).
// Bit-exact to qw_mixm_a (QW_MIXM_OPT, default on; QW_MIXM_OPT=0 dispatches qw_mixm_a).
template <int PER>
__device__ __forceinline__ void qw_mixm_a_opt_body(const float *res, const float *ssq, const float *gam, const int8_t *wq,
                                                   const __half *wd, int R, const __nv_bfloat16 *winj, float *lo, float *inj,
                                                   float *rs_out, int D, float eps, int T, float4 *part, unsigned *cnt) {
  __shared__ float rs[MAXT][4], rr[2][QW_MIXM_NW][MAXT];
  __shared__ float4 red[QW_MIXM_NW][32];
  __shared__ int last;
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, g = lane >> 2, c = lane & 3;
  const int K = 4 * D, nrg = R / 16, np = D >> 8;
  if ((int)threadIdx.x < 4 * T) {
    const int t = threadIdx.x >> 2, cc = threadIdx.x & 3;
    float s = 0.f;
    for (int j = 0; j < np; j++) s += ssq[t * 4 * np + cc * np + j];
    rs[t][cc] = rsqrtf(s / D + eps);
    if (blockIdx.x == 0) rs_out[t * 4 + cc] = rs[t][cc];
  }
  __syncthreads();
  if ((int)blockIdx.x >= nrg * QW_MIXM_KS) {
    const int b0 = 2 * (blockIdx.x - nrg * QW_MIXM_KS), b1 = b0 + 1;
    const __nv_bfloat16 *wr0 = winj + (size_t)b0 * K;
    const __nv_bfloat16 *wr1 = winj + (size_t)b1 * K;
    float a0[MAXT], a1[MAXT];
#pragma unroll
    for (int t = 0; t < MAXT; t++) a0[t] = 0.f, a1[t] = 0.f;
    for (int i = threadIdx.x * 8; i < K; i += blockDim.x * 8) {
      const uint4 raw0 = ldg_na_u4(wr0 + i), raw1 = ldg_na_u4(wr1 + i);
      const __nv_bfloat16 *hw0 = (const __nv_bfloat16 *)&raw0;
      const __nv_bfloat16 *hw1 = (const __nv_bfloat16 *)&raw1;
      const int cc = i / D;
      const float4 g0 = *(const float4 *)(gam + i), g1 = *(const float4 *)(gam + i + 4);
      const float gv[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
#pragma unroll
      for (int t = 0; t < MAXT; t++) {
        if (t >= T) break;
        const float *x = res + (size_t)t * K + i;
        const float r = rs[t][cc];
        float s0 = 0.f, s1 = 0.f;
#pragma unroll
        for (int j = 0; j < 8; j++) {
          const float xv = (x[j] * gv[j]) * r;
          s0 += __bfloat162float(hw0[j]) * xv;
          s1 += __bfloat162float(hw1[j]) * xv;
        }
        a0[t] += s0;
        a1[t] += s1;
      }
    }
#pragma unroll
    for (int t = 0; t < MAXT; t++) {
      if (t >= T) break;
      a0[t] = warp_sum(a0[t]);
      a1[t] = warp_sum(a1[t]);
      if (lane == 0) rr[0][w][t] = a0[t], rr[1][w][t] = a1[t];
    }
    __syncthreads();
    if ((int)threadIdx.x < T) {
      float v0 = 0.f, v1 = 0.f;
      for (int k = 0; k < QW_MIXM_NW; k++) {
        v0 += rr[0][k][threadIdx.x];
        v1 += rr[1][k][threadIdx.x];
      }
      inj[threadIdx.x * 4 + b0] = v0;
      inj[threadIdx.x * 4 + b1] = v1;
    }
    return;
  }
  const int rg = blockIdx.x / QW_MIXM_KS, ks = blockIdx.x - rg * QW_MIXM_KS;
  const int ch0 = (ks * QW_MIXM_NW + w) * PER;
  const size_t ra = (size_t)rg * 16 + g, rb = ra + 8;
  const bool tok = g < T;
  const float *xr = res + (size_t)(tok ? g : 0) * K;
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  uint4 ua[2], ub[2];
  __half sa[2], sb[2];
  {
    const int k0 = ch0 * 64 + 16 * c;
    ua[0] = ldg_na_u4(wq + ra * K + k0), ub[0] = ldg_na_u4(wq + rb * K + k0);
    sa[0] = wd[ra * (K / 32) + k0 / 32], sb[0] = wd[rb * (K / 32) + k0 / 32];
  }
#pragma unroll
  for (int u = 0; u < PER; u++) {
    const int cur = u & 1, nxt = cur ^ 1;
    if (u + 1 < PER) {
      const int k1 = (ch0 + u + 1) * 64 + 16 * c;
      ua[nxt] = ldg_na_u4(wq + ra * K + k1), ub[nxt] = ldg_na_u4(wq + rb * K + k1);
      sa[nxt] = wd[ra * (K / 32) + k1 / 32], sb[nxt] = wd[rb * (K / 32) + k1 / 32];
    }
    const int ch = ch0 + u, k0 = ch * 64 + 16 * c;
    uint32_t wa[8], wb[8];
    qw_mm_w16v(ua[cur], sa[cur], wa);
    qw_mm_w16v(ub[cur], sb[cur], wb);
    float a[16];
    if (tok) {
      const float r = rs[g][(ch * 64) / D];
#pragma unroll
      for (int q = 0; q < 4; q++) {
        const float4 xv = *(const float4 *)(xr + k0 + 4 * q), gv = *(const float4 *)(gam + k0 + 4 * q);
        a[4 * q] = (xv.x * gv.x) * r, a[4 * q + 1] = (xv.y * gv.y) * r, a[4 * q + 2] = (xv.z * gv.z) * r, a[4 * q + 3] = (xv.w * gv.w) * r;
      }
    } else {
#pragma unroll
      for (int q = 0; q < 16; q++) a[q] = 0.f;
    }
    qw_mm_chunk(acc, wa, wb, a);
  }
  red[w][lane] = make_float4(acc[0], acc[1], acc[2], acc[3]);
  __syncthreads();
  if (w == 0) {
    float4 v = red[0][lane];
#pragma unroll
    for (int k = 1; k < QW_MIXM_NW; k++) {
      const float4 u = red[k][lane];
      v.x += u.x, v.y += u.y, v.z += u.z, v.w += u.w;
    }
    part[((size_t)ks * nrg + rg) * 32 + lane] = v;
    __threadfence();
  }
  __syncthreads();
  if (threadIdx.x == 0) last = atomicAdd(cnt + rg, 1u) == QW_MIXM_KS - 1;
  __syncthreads();
  if (!last || w != 0) return;
  __threadfence();
  float4 v = __ldcg(part + (size_t)rg * 32 + lane);
#pragma unroll
  for (int k = 1; k < QW_MIXM_KS; k++) {
    const float4 u = __ldcg(part + ((size_t)k * nrg + rg) * 32 + lane);
    v.x += u.x, v.y += u.y, v.z += u.z, v.w += u.w;
  }
  // v.x, v.y: row ra, tokens 2c, 2c + 1; v.z, v.w: row rb
  const int t0 = 2 * c;
  if (t0 < T) lo[(size_t)t0 * R + ra] = qw_silu(v.x * 0.25f), lo[(size_t)t0 * R + rb] = qw_silu(v.z * 0.25f);
  if (t0 + 1 < T) lo[(size_t)(t0 + 1) * R + ra] = qw_silu(v.y * 0.25f), lo[(size_t)(t0 + 1) * R + rb] = qw_silu(v.w * 0.25f);
  if (lane == 0) cnt[rg] = 0u;
}
extern "C" __global__ void __launch_bounds__(32 * QW_MIXM_NW) qw_mixm_a_opt(const float *res, const float *ssq, const float *gam, const int8_t *wq,
                                                                         const __half *wd, int R, const __nv_bfloat16 *winj, float *lo, float *inj,
                                                                         float *rs_out, int D, float eps, int T, float4 *part, unsigned *cnt) {
  pdl_entry();
  qw_mixm_a_opt_body<5>(res, ssq, gam, wq, wd, R, winj, lo, inj, rs_out, D, eps, T, part, cnt);
}
extern "C" __global__ void __launch_bounds__(32 * QW_MIXM_NW) qw_mixm_a_opt_p4(const float *res, const float *ssq, const float *gam, const int8_t *wq,
                                                                            const __half *wd, int R, const __nv_bfloat16 *winj, float *lo, float *inj,
                                                                            float *rs_out, int D, float eps, int T, float4 *part, unsigned *cnt) {
  pdl_entry();
  qw_mixm_a_opt_body<4>(res, ssq, gam, wq, wd, R, winj, lo, inj, rs_out, D, eps, T, part, cnt);
}
// Second half: gates W_up[c D + i] . lo_t (Q8_0 rows of R inputs), then h[t][i] as qw_mix_b. Warp w of block b takes
// outputs i0 .. i0 + 3 (i0 = 4 (4 b + w)) of every stream: mma row m = stream m / 4, output i0 + m % 4, so lanes of
// g < 4 hold streams 0 and 2 of output i0 + g and lanes of g >= 4 streams 1 and 3 (handed down 16 lanes). grid D / 16,
// block 128; R % 64 == 0.
// grid D / 16, block 128; R == 64 PER
template <int PER>
__device__ __forceinline__ void qw_mixm_b_body(const float *res, const float *rs, const float *gam, const int8_t *wq,
                                               const __half *wd, int R, const float *lo, float *h, int D, int T) {
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, g = lane >> 2, c = lane & 3;
  const int i0 = (blockIdx.x * 4 + w) * 4;
  if (i0 >= D) return;
  const size_t ra = (size_t)(g >> 2) * D + i0 + (g & 3), rb = ra + 2 * (size_t)D;
  const bool tok = g < T;
  const float *xr = lo + (size_t)(tok ? g : 0) * R;
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  uint4 ua[PER], ub[PER];
  __half sa[PER], sb[PER];
#pragma unroll
  for (int ch = 0; ch < PER; ch++) {
    const int k0 = ch * 64 + 16 * c;
    ua[ch] = ldg_na_u4(wq + ra * R + k0), ub[ch] = ldg_na_u4(wq + rb * R + k0);
    sa[ch] = wd[ra * (R / 32) + k0 / 32], sb[ch] = wd[rb * (R / 32) + k0 / 32];
  }
#pragma unroll
  for (int ch = 0; ch < PER; ch++) {
    const int k0 = ch * 64 + 16 * c;
    uint32_t wa[8], wb[8];
    qw_mm_w16v(ua[ch], sa[ch], wa);
    qw_mm_w16v(ub[ch], sb[ch], wb);
    float a[16];
    if (tok) {
#pragma unroll
      for (int u = 0; u < 4; u++) {
        const float4 xv = *(const float4 *)(xr + k0 + 4 * u);
        a[4 * u] = xv.x, a[4 * u + 1] = xv.y, a[4 * u + 2] = xv.z, a[4 * u + 3] = xv.w;
      }
    } else {
#pragma unroll
      for (int u = 0; u < 16; u++) a[u] = 0.f;
    }
    qw_mm_chunk(acc, wa, wb, a);
  }
  const float s1a = __shfl_down_sync(0xffffffffu, acc[0], 16), s1b = __shfl_down_sync(0xffffffffu, acc[1], 16);
  const float s3a = __shfl_down_sync(0xffffffffu, acc[2], 16), s3b = __shfl_down_sync(0xffffffffu, acc[3], 16);
  if (g >= 4) return;
  const int i = i0 + g;
#pragma unroll
  for (int u = 0; u < 2; u++) {
    const int t = 2 * c + u;
    if (t >= T) break;
    const float g0 = u ? acc[1] : acc[0], g1 = u ? s1b : s1a, g2 = u ? acc[3] : acc[2], g3 = u ? s3b : s3a;
    const float *rt = res + (size_t)t * 4 * D, *st = rs + t * 4;
    float m = ((rt[i] * st[0]) * gam[i]) * qw_sigmoid(g0);
    m += ((rt[D + i] * st[1]) * gam[D + i]) * qw_sigmoid(g1);
    m += ((rt[2 * D + i] * st[2]) * gam[2 * D + i]) * qw_sigmoid(g2);
    m += ((rt[3 * D + i] * st[3]) * gam[3 * D + i]) * qw_sigmoid(g3);
    h[(size_t)t * D + i] = m * 0.25f;
  }
}
extern "C" __global__ void __launch_bounds__(128) qw_mixm_b(const float *res, const float *rs, const float *gam, const int8_t *wq,
                                                          const __half *wd, int R, const float *lo, float *h, int D, int T) {
  pdl_entry();
  qw_mixm_b_body<5>(res, rs, gam, wq, wd, R, lo, h, D, T);
}
extern "C" __global__ void __launch_bounds__(128) qw_mixm_b_p4(const float *res, const float *rs, const float *gam, const int8_t *wq,
                                                             const __half *wd, int R, const float *lo, float *h, int D, int T) {
  pdl_entry();
  qw_mixm_b_body<4>(res, rs, gam, wq, wd, R, lo, h, D, T);
}

// [qwen4exp-spec4] qw_mixm_b_opt (QW_MIXM_B_OPT): double-buffered weight loads (ua[2]/ub[2]/sa[2]/sb[2] instead of
// holding all 5 chunks live simultaneously, saving ~24 regs/thread); exact identical FMA accumulation order.
template <int PER>
__device__ __forceinline__ void qw_mixm_b_opt_body(const float *res, const float *rs, const float *gam, const int8_t *wq,
                                                   const __half *wd, int R, const float *lo, float *h, int D, int T) {
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, g = lane >> 2, c = lane & 3;
  const int i0 = (blockIdx.x * 4 + w) * 4;
  if (i0 >= D) return;
  const size_t ra = (size_t)(g >> 2) * D + i0 + (g & 3), rb = ra + 2 * (size_t)D;
  const bool tok = g < T;
  const float *xr = lo + (size_t)(tok ? g : 0) * R;
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  uint4 ua[2], ub[2];
  __half sa[2], sb[2];
  {
    const int k0 = 16 * c;
    ua[0] = ldg_na_u4(wq + ra * R + k0), ub[0] = ldg_na_u4(wq + rb * R + k0);
    sa[0] = wd[ra * (R / 32) + k0 / 32], sb[0] = wd[rb * (R / 32) + k0 / 32];
  }
#pragma unroll
  for (int ch = 0; ch < PER; ch++) {
    const int cur = ch & 1, nxt = cur ^ 1;
    if (ch + 1 < PER) {
      const int k1 = (ch + 1) * 64 + 16 * c;
      ua[nxt] = ldg_na_u4(wq + ra * R + k1), ub[nxt] = ldg_na_u4(wq + rb * R + k1);
      sa[nxt] = wd[ra * (R / 32) + k1 / 32], sb[nxt] = wd[rb * (R / 32) + k1 / 32];
    }
    const int k0 = ch * 64 + 16 * c;
    uint32_t wa[8], wb[8];
    qw_mm_w16v(ua[cur], sa[cur], wa);
    qw_mm_w16v(ub[cur], sb[cur], wb);
    float a[16];
    if (tok) {
#pragma unroll
      for (int u = 0; u < 4; u++) {
        const float4 xv = *(const float4 *)(xr + k0 + 4 * u);
        a[4 * u] = xv.x, a[4 * u + 1] = xv.y, a[4 * u + 2] = xv.z, a[4 * u + 3] = xv.w;
      }
    } else {
#pragma unroll
      for (int u = 0; u < 16; u++) a[u] = 0.f;
    }
    qw_mm_chunk(acc, wa, wb, a);
  }
  const float s1a = __shfl_down_sync(0xffffffffu, acc[0], 16), s1b = __shfl_down_sync(0xffffffffu, acc[1], 16);
  const float s3a = __shfl_down_sync(0xffffffffu, acc[2], 16), s3b = __shfl_down_sync(0xffffffffu, acc[3], 16);
  if (g >= 4) return;
  const int i = i0 + g;
#pragma unroll
  for (int u = 0; u < 2; u++) {
    const int t = 2 * c + u;
    if (t >= T) break;
    const float g0 = u ? acc[1] : acc[0], g1 = u ? s1b : s1a, g2 = u ? acc[3] : acc[2], g3 = u ? s3b : s3a;
    const float *rt = res + (size_t)t * 4 * D, *st = rs + t * 4;
    float m = ((rt[i] * st[0]) * gam[i]) * qw_sigmoid(g0);
    m += ((rt[D + i] * st[1]) * gam[D + i]) * qw_sigmoid(g1);
    m += ((rt[2 * D + i] * st[2]) * gam[2 * D + i]) * qw_sigmoid(g2);
    m += ((rt[3 * D + i] * st[3]) * gam[3 * D + i]) * qw_sigmoid(g3);
    h[(size_t)t * D + i] = m * 0.25f;
  }
}
extern "C" __global__ void __launch_bounds__(128) qw_mixm_b_opt(const float *res, const float *rs, const float *gam, const int8_t *wq,
                                                              const __half *wd, int R, const float *lo, float *h, int D, int T) {
  pdl_entry();
  qw_mixm_b_opt_body<5>(res, rs, gam, wq, wd, R, lo, h, D, T);
}
extern "C" __global__ void __launch_bounds__(128) qw_mixm_b_opt_p4(const float *res, const float *rs, const float *gam, const int8_t *wq,
                                                                 const __half *wd, int R, const float *lo, float *h, int D, int T) {
  pdl_entry();
  qw_mixm_b_opt_body<4>(res, rs, gam, wq, wd, R, lo, h, D, T);
}

// [qwen4-35b] QW_PF_L2: the hc mixer halves (PER = 4 chunks) with every weight of the block in registers before the
// PDL wait (the previous kernel writes only their inputs), then qw_mixm_a_opt_body's / qw_mixm_b_opt_body's arithmetic
// in the same order (bit-identical). An inject block's two bf16 rows take K / (256 * 8) = PER loads a thread.
template <int PER>
__device__ __forceinline__ void qw_mixm_a_pf_body(const float *res, const float *ssq, const float *gam, const int8_t *wq,
                                                  const __half *wd, int R, const __nv_bfloat16 *winj, float *lo, float *inj,
                                                  float *rs_out, int D, float eps, int T, float4 *part, unsigned *cnt) {
  __shared__ float rs[MAXT][4], rr[2][QW_MIXM_NW][MAXT];
  __shared__ float4 red[QW_MIXM_NW][32];
  __shared__ int last;
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, g = lane >> 2, c = lane & 3;
  const int K = 4 * D, nrg = R / 16, np = D >> 8;
  const bool injb = (int)blockIdx.x >= nrg * QW_MIXM_KS;
  const int b0 = 2 * ((int)blockIdx.x - nrg * QW_MIXM_KS);
  const int rg = blockIdx.x / QW_MIXM_KS, ks = blockIdx.x - rg * QW_MIXM_KS;
  const int ch0 = (ks * QW_MIXM_NW + w) * PER;
  const size_t ra = (size_t)rg * 16 + g, rb = ra + 8;
  uint4 ua[PER], ub[PER];
  __half sa[PER], sb[PER];
  if (injb) {
    const __nv_bfloat16 *wr0 = winj + (size_t)b0 * K, *wr1 = wr0 + K;
#pragma unroll
    for (int u = 0; u < PER; u++) {
      const int i = threadIdx.x * 8 + u * blockDim.x * 8;
      ua[u] = ldg_na_u4(wr0 + i), ub[u] = ldg_na_u4(wr1 + i);
    }
  } else {
#pragma unroll
    for (int u = 0; u < PER; u++) {
      const int k0 = (ch0 + u) * 64 + 16 * c;
      ua[u] = ldg_na_u4(wq + ra * K + k0), ub[u] = ldg_na_u4(wq + rb * K + k0);
      sa[u] = wd[ra * (K / 32) + k0 / 32], sb[u] = wd[rb * (K / 32) + k0 / 32];
    }
  }
  pdl_entry();
  if ((int)threadIdx.x < 4 * T) {
    const int t = threadIdx.x >> 2, cc = threadIdx.x & 3;
    float s = 0.f;
    for (int j = 0; j < np; j++) s += ssq[t * 4 * np + cc * np + j];
    rs[t][cc] = rsqrtf(s / D + eps);
    if (blockIdx.x == 0) rs_out[t * 4 + cc] = rs[t][cc];
  }
  __syncthreads();
  if (injb) {
    const int b1 = b0 + 1;
    float a0[MAXT], a1[MAXT];
#pragma unroll
    for (int t = 0; t < MAXT; t++) a0[t] = 0.f, a1[t] = 0.f;
#pragma unroll
    for (int u = 0; u < PER; u++) {
      const int i = threadIdx.x * 8 + u * blockDim.x * 8;
      const __nv_bfloat16 *hw0 = (const __nv_bfloat16 *)&ua[u];
      const __nv_bfloat16 *hw1 = (const __nv_bfloat16 *)&ub[u];
      const int cc = i / D;
      const float4 g0 = *(const float4 *)(gam + i), g1 = *(const float4 *)(gam + i + 4);
      const float gv[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
#pragma unroll
      for (int t = 0; t < MAXT; t++) {
        if (t >= T) break;
        const float *x = res + (size_t)t * K + i;
        const float r = rs[t][cc];
        float s0 = 0.f, s1 = 0.f;
#pragma unroll
        for (int j = 0; j < 8; j++) {
          const float xv = (x[j] * gv[j]) * r;
          s0 += __bfloat162float(hw0[j]) * xv;
          s1 += __bfloat162float(hw1[j]) * xv;
        }
        a0[t] += s0;
        a1[t] += s1;
      }
    }
#pragma unroll
    for (int t = 0; t < MAXT; t++) {
      if (t >= T) break;
      a0[t] = warp_sum(a0[t]);
      a1[t] = warp_sum(a1[t]);
      if (lane == 0) rr[0][w][t] = a0[t], rr[1][w][t] = a1[t];
    }
    __syncthreads();
    if ((int)threadIdx.x < T) {
      float v0 = 0.f, v1 = 0.f;
      for (int k = 0; k < QW_MIXM_NW; k++) {
        v0 += rr[0][k][threadIdx.x];
        v1 += rr[1][k][threadIdx.x];
      }
      inj[threadIdx.x * 4 + b0] = v0;
      inj[threadIdx.x * 4 + b1] = v1;
    }
    return;
  }
  const bool tok = g < T;
  const float *xr = res + (size_t)(tok ? g : 0) * K;
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int u = 0; u < PER; u++) {
    const int ch = ch0 + u, k0 = ch * 64 + 16 * c;
    uint32_t wa[8], wb[8];
    qw_mm_w16v(ua[u], sa[u], wa);
    qw_mm_w16v(ub[u], sb[u], wb);
    float a[16];
    if (tok) {
      const float r = rs[g][(ch * 64) / D];
#pragma unroll
      for (int q = 0; q < 4; q++) {
        const float4 xv = *(const float4 *)(xr + k0 + 4 * q), gv = *(const float4 *)(gam + k0 + 4 * q);
        a[4 * q] = (xv.x * gv.x) * r, a[4 * q + 1] = (xv.y * gv.y) * r, a[4 * q + 2] = (xv.z * gv.z) * r, a[4 * q + 3] = (xv.w * gv.w) * r;
      }
    } else {
#pragma unroll
      for (int q = 0; q < 16; q++) a[q] = 0.f;
    }
    qw_mm_chunk(acc, wa, wb, a);
  }
  red[w][lane] = make_float4(acc[0], acc[1], acc[2], acc[3]);
  __syncthreads();
  if (w == 0) {
    float4 v = red[0][lane];
#pragma unroll
    for (int k = 1; k < QW_MIXM_NW; k++) {
      const float4 u = red[k][lane];
      v.x += u.x, v.y += u.y, v.z += u.z, v.w += u.w;
    }
    part[((size_t)ks * nrg + rg) * 32 + lane] = v;
    __threadfence();
  }
  __syncthreads();
  if (threadIdx.x == 0) last = atomicAdd(cnt + rg, 1u) == QW_MIXM_KS - 1;
  __syncthreads();
  if (!last || w != 0) return;
  __threadfence();
  float4 v = __ldcg(part + (size_t)rg * 32 + lane);
#pragma unroll
  for (int k = 1; k < QW_MIXM_KS; k++) {
    const float4 u = __ldcg(part + ((size_t)k * nrg + rg) * 32 + lane);
    v.x += u.x, v.y += u.y, v.z += u.z, v.w += u.w;
  }
  const int t0 = 2 * c;
  if (t0 < T) lo[(size_t)t0 * R + ra] = qw_silu(v.x * 0.25f), lo[(size_t)t0 * R + rb] = qw_silu(v.z * 0.25f);
  if (t0 + 1 < T) lo[(size_t)(t0 + 1) * R + ra] = qw_silu(v.y * 0.25f), lo[(size_t)(t0 + 1) * R + rb] = qw_silu(v.w * 0.25f);
  if (lane == 0) cnt[rg] = 0u;
}
extern "C" __global__ void __launch_bounds__(32 * QW_MIXM_NW) qw_mixm_a_opt_p4_pf(const float *res, const float *ssq, const float *gam, const int8_t *wq,
                                                                               const __half *wd, int R, const __nv_bfloat16 *winj, float *lo, float *inj,
                                                                               float *rs_out, int D, float eps, int T, float4 *part, unsigned *cnt) {
  qw_mixm_a_pf_body<4>(res, ssq, gam, wq, wd, R, winj, lo, inj, rs_out, D, eps, T, part, cnt);
}
// Second half: also its outputs' residual rows and norm weights before the wait (res is written two launches back,
// by hc_post or qw_ple before the first half: complete when this kernel starts)
template <int PER>
__device__ __forceinline__ void qw_mixm_b_pf_body(const float *res, const float *rs, const float *gam, const int8_t *wq,
                                                  const __half *wd, int R, const float *lo, float *h, int D, int T) {
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, g = lane >> 2, c = lane & 3;
  const int i0 = (blockIdx.x * 4 + w) * 4;
  if (i0 >= D) return;
  const size_t ra = (size_t)(g >> 2) * D + i0 + (g & 3), rb = ra + 2 * (size_t)D;
  uint4 ua[PER], ub[PER];
  __half sa[PER], sb[PER];
#pragma unroll
  for (int ch = 0; ch < PER; ch++) {
    const int k0 = ch * 64 + 16 * c;
    ua[ch] = ldg_na_u4(wq + ra * R + k0), ub[ch] = ldg_na_u4(wq + rb * R + k0);
    sa[ch] = wd[ra * (R / 32) + k0 / 32], sb[ch] = wd[rb * (R / 32) + k0 / 32];
  }
  // lanes g < 4: output i0 + g of tokens 2c, 2c + 1
  const int i = i0 + (g & 3);
  float rv[2][4], gv[4];
#pragma unroll
  for (int s = 0; s < 4; s++) gv[s] = g < 4 ? gam[(size_t)s * D + i] : 0.f;
#pragma unroll
  for (int u = 0; u < 2; u++) {
    const int t = 2 * c + u;
#pragma unroll
    for (int s = 0; s < 4; s++) rv[u][s] = g < 4 && t < T ? res[(size_t)t * 4 * D + (size_t)s * D + i] : 0.f;
  }
  pdl_entry();
  const bool tok = g < T;
  const float *xr = lo + (size_t)(tok ? g : 0) * R;
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int ch = 0; ch < PER; ch++) {
    const int k0 = ch * 64 + 16 * c;
    uint32_t wa[8], wb[8];
    qw_mm_w16v(ua[ch], sa[ch], wa);
    qw_mm_w16v(ub[ch], sb[ch], wb);
    float a[16];
    if (tok) {
#pragma unroll
      for (int u = 0; u < 4; u++) {
        const float4 xv = *(const float4 *)(xr + k0 + 4 * u);
        a[4 * u] = xv.x, a[4 * u + 1] = xv.y, a[4 * u + 2] = xv.z, a[4 * u + 3] = xv.w;
      }
    } else {
#pragma unroll
      for (int u = 0; u < 16; u++) a[u] = 0.f;
    }
    qw_mm_chunk(acc, wa, wb, a);
  }
  const float s1a = __shfl_down_sync(0xffffffffu, acc[0], 16), s1b = __shfl_down_sync(0xffffffffu, acc[1], 16);
  const float s3a = __shfl_down_sync(0xffffffffu, acc[2], 16), s3b = __shfl_down_sync(0xffffffffu, acc[3], 16);
  if (g >= 4) return;
#pragma unroll
  for (int u = 0; u < 2; u++) {
    const int t = 2 * c + u;
    if (t >= T) break;
    const float g0 = u ? acc[1] : acc[0], g1 = u ? s1b : s1a, g2 = u ? acc[3] : acc[2], g3 = u ? s3b : s3a;
    const float *st = rs + t * 4;
    float m = ((rv[u][0] * st[0]) * gv[0]) * qw_sigmoid(g0);
    m += ((rv[u][1] * st[1]) * gv[1]) * qw_sigmoid(g1);
    m += ((rv[u][2] * st[2]) * gv[2]) * qw_sigmoid(g2);
    m += ((rv[u][3] * st[3]) * gv[3]) * qw_sigmoid(g3);
    h[(size_t)t * D + i] = m * 0.25f;
  }
}
extern "C" __global__ void __launch_bounds__(128) qw_mixm_b_opt_p4_pf(const float *res, const float *rs, const float *gam, const int8_t *wq,
                                                                    const __half *wd, int R, const float *lo, float *h, int D, int T) {
  qw_mixm_b_pf_body<4>(res, rs, gam, wq, wd, R, lo, h, D, T);
}
// [qwen35b-mixcl] QW_MIXM_CL: the PER = 4 mixer halves (hc D = 2048, rank 256) bit-identical to qw_mixm_a_opt_p4_pf /
// qw_mixm_b_opt_p4_pf, with each memory dependency a single round trip after the PDL wait.
// qw_mixm_a_cl_p4 (sm_90+, launched as clusters of 4 along x, gpu.rs `launch_cluster`): cluster rg = down rows
// rg * 16 .. + 15, CTA rank ks = k slice ks = stream ks (a warp's PER chunks of 64: ks * NW * PER * 64 = ks * D). Every
// weight, gamma and inject weight is in registers before the wait; after it each lane loads its token's 16 inputs and
// its stream's 8 ssq partials at once (rs = rsqrt(sum / D + eps), the partials added in order from 0). Warp 0 of
// each CTA sums its 8 warps in order, as the slice blocks do, and st.async's the float4 into rank 0's cpart (counted
// on rank 0's mbarrier: no cluster barrier, fence, atomic or L2 round trip); rank 0 adds the 4 slices in order.
// The inject row b (clusters rg = b < 4) on the same activations: qw_mixm_a_pf_body's inject thread tid, loop step u,
// takes the 8 inputs u * D + 8 tid .. (blockDim 256: u = the stream), s_u = sum_j w_j x_j from 0. Lane (g, c) of rank u
// holds those 8 inputs of token g as a[0..7] (tid e / 8) or a[8..15] (tid e / 8 + 1), e = its chunk's first input in
// the stream; it forms s_u alike and st.async's it into sinj[u][g / 4][tid] of rank g % 4, which replays
// a = 0 + s_0 + s_1 + s_2 + s_3 per thread, the warp sums and the 8-warp sum for its tokens ks, ks + 4.
// grid R / 16 * 4, block 256; R % 16 == 0, D == 2048, hc == 4, R / 16 >= 4 with winj.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
__device__ __forceinline__ uint32_t qw_cl_smem(const void *p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ uint32_t qw_cl_map(uint32_t a, uint32_t rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank));
  return r;
}
// 8 / 16 bytes into a cluster CTA's shared memory at a, counted (complete_tx) on its mbarrier at mb
__device__ __forceinline__ void qw_cl_st2(uint32_t a, float x, float y, uint32_t mb) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];" ::"r"(a), "f"(x), "f"(y), "r"(mb) : "memory");
}
__device__ __forceinline__ void qw_cl_st4(uint32_t a, float4 v, uint32_t mb) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];" ::"r"(a), "f"(v.x), "f"(v.y), "f"(v.z),
               "f"(v.w), "r"(mb)
               : "memory");
}
__device__ __forceinline__ void qw_mb_init(uint32_t mb, uint32_t bytes) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(mb) : "memory");
  if (bytes) asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(mb), "r"(bytes) : "memory");
}
// until phase 0 of the mbarrier at mb completes (its expected bytes arrived)
__device__ __forceinline__ void qw_mb_wait0(uint32_t mb) {
  uint32_t done = 0;
  while (!done) asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], 0; selp.u32 %0, 1, 0, p; }" : "=r"(done) : "r"(mb) : "memory");
}
#endif
// pdl_entry's two halves: the next kernel may launch (early, before this kernel's wait: only when the next kernel
// reads nothing before its own wait that this kernel's predecessors write), and the wait for the previous grids
__device__ __forceinline__ void qw_pdl_trigger() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}
__device__ __forceinline__ void qw_pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}
extern "C" __global__ void __launch_bounds__(32 * QW_MIXM_NW) qw_mixm_a_cl_p4(const float *res, const float *ssq, const float *gam, const int8_t *wq,
                                                                           const __half *wd, int R, const __nv_bfloat16 *winj, float *lo, float *inj,
                                                                           float *rs_out, int D, float eps, int T) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  constexpr int PER = 4, NP = 8;  // D = 2048: 8 ssq partials a stream
  constexpr int NT = 32 * QW_MIXM_NW;
  __shared__ float4 red[QW_MIXM_NW][32], cpart[QW_MIXM_KS][32];
  __shared__ float sinj[QW_MIXM_KS][2][NT], rr[QW_MIXM_NW][2];
  __shared__ __align__(8) uint64_t mb[2];  // [0] cpart (rank 0), [1] sinj
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, g = lane >> 2, c = lane & 3;
  const int K = 4 * D;
  const int rg = blockIdx.x / QW_MIXM_KS, ks = blockIdx.x - rg * QW_MIXM_KS;
  const bool injc = winj != nullptr && rg < QW_MIXM_KS;
  const int nt = injc && T > ks ? (T - ks + 3) >> 2 : 0;  // this rank's inject tokens: ks, ks + 4 below T
  if (threadIdx.x == 0) {
    qw_mb_init(qw_cl_smem(&mb[0]), ks == 0 ? QW_MIXM_KS * 32 * 16 : 0);
    qw_mb_init(qw_cl_smem(&mb[1]), QW_MIXM_KS * nt * NT * 4);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  // the peers' st.async need this CTA running with its mbarriers initialized: arrive now, wait before the first one
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  const int ch0 = (ks * QW_MIXM_NW + w) * PER;
  const size_t ra = (size_t)rg * 16 + g, rb = ra + 8;
  uint4 ua[PER], ub[PER], iw[PER][2];
  __half sa[PER], sb[PER];
  float4 gm[PER][4];
#pragma unroll
  for (int u = 0; u < PER; u++) {
    const int k0 = (ch0 + u) * 64 + 16 * c;
    ua[u] = ldg_na_u4(wq + ra * K + k0), ub[u] = ldg_na_u4(wq + rb * K + k0);
    sa[u] = wd[ra * (K / 32) + k0 / 32], sb[u] = wd[rb * (K / 32) + k0 / 32];
#pragma unroll
    for (int q = 0; q < 4; q++) gm[u][q] = *(const float4 *)(gam + k0 + 4 * q);
    if (injc) {
      const __nv_bfloat16 *wr = winj + (size_t)rg * K + k0;
      iw[u][0] = ldg_na_u4(wr), iw[u][1] = ldg_na_u4(wr + 8);
    }
  }
  pdl_entry();
  const bool tok = g < T;
  const int tg = tok ? g : 0;
  const float *xr = res + (size_t)tg * K;
  float4 xv[PER][4];
#pragma unroll
  for (int u = 0; u < PER; u++) {
#pragma unroll
    for (int q = 0; q < 4; q++) xv[u][q] = *(const float4 *)(xr + (ch0 + u) * 64 + 16 * c + 4 * q);
  }
  const float4 *sp = (const float4 *)(ssq + (size_t)tg * 4 * NP + ks * NP);
  const float4 p0 = sp[0], p1 = sp[1];
  float s = 0.f;
  s += p0.x, s += p0.y, s += p0.z, s += p0.w, s += p1.x, s += p1.y, s += p1.z, s += p1.w;
  const float r = rsqrtf(s / D + eps);
  if (tok && rg == 0 && w == 0 && c == 0) rs_out[g * 4 + ks] = r;
  float acc[4] = {0.f, 0.f, 0.f, 0.f}, sl[PER][2];
#pragma unroll
  for (int u = 0; u < PER; u++) {
    uint32_t wa[8], wb[8];
    qw_mm_w16v(ua[u], sa[u], wa);
    qw_mm_w16v(ub[u], sb[u], wb);
    float a[16];
#pragma unroll
    for (int q = 0; q < 4; q++) {
      const float4 xq = xv[u][q], gq = gm[u][q];
      a[4 * q] = tok ? (xq.x * gq.x) * r : 0.f, a[4 * q + 1] = tok ? (xq.y * gq.y) * r : 0.f;
      a[4 * q + 2] = tok ? (xq.z * gq.z) * r : 0.f, a[4 * q + 3] = tok ? (xq.w * gq.w) * r : 0.f;
    }
    if (injc) {
      const __nv_bfloat16 *h0 = (const __nv_bfloat16 *)&iw[u][0], *h1 = (const __nv_bfloat16 *)&iw[u][1];
      float s0 = 0.f, s1 = 0.f;
#pragma unroll
      for (int j = 0; j < 8; j++) {
        s0 += __bfloat162float(h0[j]) * a[j];
        s1 += __bfloat162float(h1[j]) * a[8 + j];
      }
      sl[u][0] = s0, sl[u][1] = s1;
    }
    qw_mm_chunk(acc, wa, wb, a);
  }
  red[w][lane] = make_float4(acc[0], acc[1], acc[2], acc[3]);
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  if (injc && tok) {
    const uint32_t dr = g & 3, mbr = qw_cl_map(qw_cl_smem(&mb[1]), dr);
#pragma unroll
    for (int u = 0; u < PER; u++) {
      const int e = (w * PER + u) * 64 + 16 * c;  // the chunk's first input in stream ks: inject threads e / 8, e / 8 + 1
      qw_cl_st2(qw_cl_map(qw_cl_smem(&sinj[ks][g >> 2][e >> 3]), dr), sl[u][0], sl[u][1], mbr);
    }
  }
  __syncthreads();
  if (w == 0) {
    float4 v = red[0][lane];
#pragma unroll
    for (int k = 1; k < QW_MIXM_NW; k++) {
      const float4 u = red[k][lane];
      v.x += u.x, v.y += u.y, v.z += u.z, v.w += u.w;
    }
    qw_cl_st4(qw_cl_map(qw_cl_smem(&cpart[ks][lane]), 0), v, qw_cl_map(qw_cl_smem(&mb[0]), 0));
    if (ks == 0) {
      qw_mb_wait0(qw_cl_smem(&mb[0]));
      v = cpart[0][lane];
#pragma unroll
      for (int k = 1; k < QW_MIXM_KS; k++) {
        const float4 u = cpart[k][lane];
        v.x += u.x, v.y += u.y, v.z += u.z, v.w += u.w;
      }
      // v.x, v.y: row ra, tokens 2c, 2c + 1; v.z, v.w: row rb
      const int t0 = 2 * c;
      if (t0 < T) lo[(size_t)t0 * R + ra] = qw_silu(v.x * 0.25f), lo[(size_t)t0 * R + rb] = qw_silu(v.z * 0.25f);
      if (t0 + 1 < T) lo[(size_t)(t0 + 1) * R + ra] = qw_silu(v.y * 0.25f), lo[(size_t)(t0 + 1) * R + rb] = qw_silu(v.w * 0.25f);
    }
  }
  if (nt == 0) return;
  qw_mb_wait0(qw_cl_smem(&mb[1]));
  // slot 1 is not written when nt == 1 (its sums unused)
  float a0 = 0.f, a1 = 0.f;
#pragma unroll
  for (int u = 0; u < QW_MIXM_KS; u++) a0 += sinj[u][0][threadIdx.x];
#pragma unroll
  for (int u = 0; u < QW_MIXM_KS; u++) a1 += sinj[u][1][threadIdx.x];
  a0 = warp_sum(a0);
  a1 = warp_sum(a1);
  if (lane == 0) rr[w][0] = a0, rr[w][1] = a1;
  __syncthreads();
  if ((int)threadIdx.x < nt) {
    float v = 0.f;
    for (int k = 0; k < QW_MIXM_NW; k++) v += rr[k][threadIdx.x];
    inj[(ks + 4 * threadIdx.x) * 4 + rg] = v;
  }
#endif
}
// qw_mixm_b_w_p4: qw_mixm_b_pf_body's warps (each independent: 4 outputs x 4 streams, its own weights, sums and
// stores) blockDim / 32 to a block, so the d / 4 warps spread over more SMs; each lane's 16 lo inputs and the stream
// norms loaded at once after the wait (lo from token 0's row for the lanes past T, which multiply zeros); every lane
// evaluates the sigmoids of its own 4 accumulators and lanes g < 4 take lane g + 16's by shuffle (the same values, the
// same mix order). early 1: the next kernel may launch at once, 2: once the thread's own weights arrived (so the
// successor's weight fetch does not compete with both halves'); every successor (a GEMV, df2_tap) reads only weights
// before its wait. f0..f4 / m0..m4: byte ranges (the next hc mixer's weights, gpu.rs `hc_mix_pf`) requested into L2
// by the grid's threads, one 128-byte line each in turn, after their own weights: the next first half otherwise starts
// its weight fetch only when its predecessor (a 1-us hc_post) runs. A hint; no value changes.
// grid d / (4 * warps), block 32 * warps.
extern "C" __global__ void __launch_bounds__(128) qw_mixm_b_w_p4(const float *res, const float *rs, const float *gam, const int8_t *wq,
                                                               const __half *wd, int R, const float *lo, float *h, int D, int T, int early,
                                                               const char *f0, int m0, const char *f1, int m1, const char *f2, int m2,
                                                               const char *f3, int m3, const char *f4, int m4) {
  constexpr int PER = 4;
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, g = lane >> 2, c = lane & 3;
  const int i0 = (blockIdx.x * (blockDim.x >> 5) + w) * 4;
  if (early == 1) qw_pdl_trigger();
  if (i0 >= D) return;
  const size_t ra = (size_t)(g >> 2) * D + i0 + (g & 3), rb = ra + 2 * (size_t)D;
  uint4 ua[PER], ub[PER];
  __half sa[PER], sb[PER];
#pragma unroll
  for (int ch = 0; ch < PER; ch++) {
    const int k0 = ch * 64 + 16 * c;
    ua[ch] = ldg_na_u4(wq + ra * R + k0), ub[ch] = ldg_na_u4(wq + rb * R + k0);
    sa[ch] = wd[ra * (R / 32) + k0 / 32], sb[ch] = wd[rb * (R / 32) + k0 / 32];
  }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  {
    const int nth = gridDim.x * blockDim.x, id = blockIdx.x * blockDim.x + threadIdx.x;
    const char *pp[5] = {f0, f1, f2, f3, f4};
    const int nn[5] = {m0, m1, m2, m3, m4};
#pragma unroll
    for (int r = 0; r < 5; r++)
      for (int o = id * 128; o < nn[r]; o += nth * 128) asm volatile("prefetch.global.L2 [%0];" ::"l"(pp[r] + o));
  }
#endif
  // lanes g < 4: output i0 + g of tokens 2c, 2c + 1; res is written two launches back (hc_post / qw_ple before the
  // first half, whose wait precedes its trigger: complete when this kernel starts)
  const int i = i0 + (g & 3);
  float rv[2][4], gv[4];
#pragma unroll
  for (int s = 0; s < 4; s++) gv[s] = g < 4 ? gam[(size_t)s * D + i] : 0.f;
#pragma unroll
  for (int u = 0; u < 2; u++) {
    const int t = 2 * c + u;
#pragma unroll
    for (int s = 0; s < 4; s++) rv[u][s] = g < 4 && t < T ? res[(size_t)t * 4 * D + (size_t)s * D + i] : 0.f;
  }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  if (early == 2) {
    // the trigger's predicate depends on every weight register: it issues when they all arrived
    uint32_t z = 0;
#pragma unroll
    for (int ch = 0; ch < PER; ch++)
      z |= ua[ch].x | ua[ch].y | ua[ch].z | ua[ch].w | ub[ch].x | ub[ch].y | ub[ch].z | ub[ch].w | __half_as_ushort(sa[ch]) | __half_as_ushort(sb[ch]);
    asm volatile("{ .reg .pred p; setp.ne.u32 p, %0, 0; @p griddepcontrol.launch_dependents; @!p griddepcontrol.launch_dependents; }" ::"r"(z) : "memory");
  }
#endif
  qw_pdl_wait();
  if (!early) qw_pdl_trigger();
  const bool tok = g < T;
  const float *xr = lo + (size_t)(tok ? g : 0) * R;
  float4 xv[PER][4];
#pragma unroll
  for (int ch = 0; ch < PER; ch++) {
#pragma unroll
    for (int q = 0; q < 4; q++) xv[ch][q] = *(const float4 *)(xr + ch * 64 + 16 * c + 4 * q);
  }
  float sv[2][4];
#pragma unroll
  for (int u = 0; u < 2; u++) {
    const int t = 2 * c + u;
#pragma unroll
    for (int s = 0; s < 4; s++) sv[u][s] = g < 4 && t < T ? rs[t * 4 + s] : 0.f;
  }
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int ch = 0; ch < PER; ch++) {
    uint32_t wa[8], wb[8];
    qw_mm_w16v(ua[ch], sa[ch], wa);
    qw_mm_w16v(ub[ch], sb[ch], wb);
    float a[16];
#pragma unroll
    for (int q = 0; q < 4; q++) {
      const float4 xq = xv[ch][q];
      a[4 * q] = tok ? xq.x : 0.f, a[4 * q + 1] = tok ? xq.y : 0.f, a[4 * q + 2] = tok ? xq.z : 0.f, a[4 * q + 3] = tok ? xq.w : 0.f;
    }
    qw_mm_chunk(acc, wa, wb, a);
  }
  // lane (g, c): streams g / 4 (acc 0, 1) and g / 4 + 2 (acc 2, 3), output i0 + g % 4, tokens 2c, 2c + 1
  const float q0 = qw_sigmoid(acc[0]), q1 = qw_sigmoid(acc[1]), q2 = qw_sigmoid(acc[2]), q3 = qw_sigmoid(acc[3]);
  const float p0 = __shfl_down_sync(0xffffffffu, q0, 16), p1 = __shfl_down_sync(0xffffffffu, q1, 16);
  const float p2 = __shfl_down_sync(0xffffffffu, q2, 16), p3 = __shfl_down_sync(0xffffffffu, q3, 16);
  if (g >= 4) return;
#pragma unroll
  for (int u = 0; u < 2; u++) {
    const int t = 2 * c + u;
    if (t >= T) break;
    const float g0 = u ? q1 : q0, g1 = u ? p1 : p0, g2 = u ? q3 : q2, g3 = u ? p3 : p2;
    float m = ((rv[u][0] * sv[u][0]) * gv[0]) * g0;
    m += ((rv[u][1] * sv[u][1]) * gv[1]) * g1;
    m += ((rv[u][2] * sv[u][2]) * gv[2]) * g2;
    m += ((rv[u][3] * sv[u][3]) * gv[3]) * g3;
    h[(size_t)t * D + i] = m * 0.25f;
  }
}

// unfused pieces of the mixer for the taps (QW_TAPS): xn (normed streams) and the head's gate, as llama.cpp names them
extern "C" __global__ void qw_mix_xn(const float *res, const float *rs, const float *gam, float *xn, int D) {
  pdl_entry();
  const int i = blockIdx.x * 256 + threadIdx.x, c = blockIdx.y;
  xn[(size_t)c * D + i] = (res[(size_t)c * D + i] * rs[c]) * gam[(size_t)c * D + i];
}

// PLE (layer 1, before its attention-side mixer), one block per hc stream c, block 1024:
// gate = sigmoid(sgn(s) sqrt(max(|s|, 1e-6))), s = <rms(key_c) nk_c, rms(res_c) nq_c> / sqrt(D)
// gated = value * gate; conv over rms(gated) nc_c (kernel 4, dilation 3, history 9 per channel, f32 state [ch][9])
// res_c += gated + silu(conv) (one token, the stream of this block)
__device__ void qw_ple_tok(float *res, const float *key, const float *value, const float *nk, const float *nq, const float *nc,
                           const float *cw, float *cst, float *gate_out, float *gated_out, float *conv_out, int D, float eps,
                           float *ssq, float *nrm) {
  __shared__ float sh[32];
  const int c = blockIdx.x;
  const float *kr = key + (size_t)c * D, *rr = res + (size_t)c * D;
  float sk = 0.f, sq = 0.f;
  for (int i = threadIdx.x; i < D; i += blockDim.x) {
    sk += kr[i] * kr[i];
    sq += rr[i] * rr[i];
  }
  sk = block_sum(sk, sh);
  sq = block_sum(sq, sh);
  const float rk = rsqrtf(sk / D + eps), rq = rsqrtf(sq / D + eps);
  float dot = 0.f, sv = 0.f;
  for (int i = threadIdx.x; i < D; i += blockDim.x) {
    dot += ((kr[i] * rk) * nk[c * D + i]) * ((rr[i] * rq) * nq[c * D + i]);
    sv += value[i] * value[i];
  }
  dot = block_sum(dot, sh);
  sv = block_sum(sv, sh);
  const float s = dot * (1.f / sqrtf((float)D));
  const float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
  const float sg = s > 0.f ? 1.f : (s < 0.f ? -1.f : 0.f);
  const float gate = qw_sigmoid(sg * mag);
  if (threadIdx.x == 0 && gate_out) gate_out[c] = gate;
  // rms of gated = |gate| * rms(value), computed as llama.cpp does: over the gated values
  float sgv = 0.f;
  for (int i = threadIdx.x; i < D; i += blockDim.x) {
    const float gv = value[i] * gate;
    sgv += gv * gv;
  }
  sgv = block_sum(sgv, sh);
  const float rg = rsqrtf(sgv / D + eps);
  float s2 = 0.f;
  for (int i = threadIdx.x; i < D; i += blockDim.x) {
    const int ch = c * D + i;
    const float gv = value[i] * gate;
    const float x = (gv * rg) * nc[ch];
    if (nrm) nrm[ch] = x;
    float *st = cst + (size_t)ch * 9;
    const float *w = cw + (size_t)ch * 4;
    float h[10];
#pragma unroll
    for (int j = 0; j < 9; j++) h[j] = st[j];
    h[9] = x;
    float acc = h[0] * w[0];
    acc += h[3] * w[1];
    acc += h[6] * w[2];
    acc += h[9] * w[3];
#pragma unroll
    for (int j = 0; j < 9; j++) st[j] = h[j + 1];
    const float co = qw_silu(acc);
    if (gated_out) gated_out[ch] = gv;
    if (conv_out) conv_out[ch] = co;
    const float nv = rr[i] + (gv + co);
    res[ch] = nv;
    s2 += nv * nv;
  }
  s2 = block_sum(s2, sh);
  const int np = D >> 8;
  if (threadIdx.x < np) ssq[c * np + threadIdx.x] = threadIdx.x == 0 ? s2 : 0.f;
  __syncthreads();
}

// res_c += gated + silu(conv). T tokens one after the other (the conv history runs through them); nrm (optional) gets
// each token's conv input [T][hc D] (commit replays the history from it). Debug outputs (T = 1): gate, gated, conv.
extern "C" __global__ void qw_ple(float *res, const float *key, const float *value, const float *nk, const float *nq,
                                  const float *nc, const float *cw, float *cst, float *gate_out, float *gated_out,
                                  float *conv_out, int D, float eps, float *ssq, int T, float *nrm) {
  pdl_entry();
  const int np = D >> 8;
  for (int t = 0; t < T; t++)
    qw_ple_tok(res + (size_t)t * 4 * D, key + (size_t)t * 4 * D, value + (size_t)t * D, nk, nq, nc, cw, cst, gate_out, gated_out,
               conv_out, D, eps, ssq + t * 4 * np, nrm ? nrm + (size_t)t * 4 * D : nullptr);
}

// [qwen35b-perf] qw_ple's T > 1 tokens in parallel, the same values: qw_ple_x (grid hc x T, block 1024) each token's
// gate and rms scale (gates [T][hc][2]) and conv input x (nrm [T][hc D]) as qw_ple_tok computes them; qw_ple_conv
// (grid hc x T, block 1024) the conv over the history (the state, then the earlier tokens' x), res += gated +
// silu(conv) and the ssq partials, in qw_ple_tok's own statements (x and the gated value recomputed in registers:
// stored ones gave other bits, the compiler fusing products into the adds that follow); qw_ple_state (grid hc D / 256) the history = the last 9 of (state | x of the T tokens)
extern "C" __global__ void qw_ple_x(const float *res, const float *key, const float *value, const float *nk, const float *nq,
                                    const float *nc, float *nrm, float *gates, int D, float eps) {
  pdl_entry();
  __shared__ float sh[32];
  const int c = blockIdx.x, t = blockIdx.y;
  const float *kr = key + ((size_t)t * 4 + c) * D, *rr = res + ((size_t)t * 4 + c) * D, *value_t = value + (size_t)t * D;
  float sk = 0.f, sq = 0.f;
  for (int i = threadIdx.x; i < D; i += blockDim.x) {
    sk += kr[i] * kr[i];
    sq += rr[i] * rr[i];
  }
  sk = block_sum(sk, sh);
  sq = block_sum(sq, sh);
  const float rk = rsqrtf(sk / D + eps), rq = rsqrtf(sq / D + eps);
  float dot = 0.f, sv = 0.f;
  for (int i = threadIdx.x; i < D; i += blockDim.x) {
    dot += ((kr[i] * rk) * nk[c * D + i]) * ((rr[i] * rq) * nq[c * D + i]);
    sv += value_t[i] * value_t[i];
  }
  dot = block_sum(dot, sh);
  sv = block_sum(sv, sh);
  const float s = dot * (1.f / sqrtf((float)D));
  const float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
  const float sg = s > 0.f ? 1.f : (s < 0.f ? -1.f : 0.f);
  const float gate = qw_sigmoid(sg * mag);
  float sgv = 0.f;
  for (int i = threadIdx.x; i < D; i += blockDim.x) {
    const float gv = value_t[i] * gate;
    sgv += gv * gv;
  }
  sgv = block_sum(sgv, sh);
  const float rg = rsqrtf(sgv / D + eps);
  if (threadIdx.x == 0) gates[(t * 4 + c) * 2] = gate, gates[(t * 4 + c) * 2 + 1] = rg;
  for (int i = threadIdx.x; i < D; i += blockDim.x) {
    const float gv = value_t[i] * gate;
    nrm[(size_t)t * 4 * D + c * D + i] = (gv * rg) * nc[c * D + i];
  }
}

extern "C" __global__ void qw_ple_conv(float *res, const float *value, const float *nc, const float *nrm, const float *gates,
                                       const float *cw, const float *cst, float *gated_out, float *conv_out, float *ssq, int D) {
  pdl_entry();
  __shared__ float sh[32];
  const int c = blockIdx.x, t = blockIdx.y;
  const float gate = gates[(t * 4 + c) * 2], rg = gates[(t * 4 + c) * 2 + 1];
  const float *value_t = value + (size_t)t * D, *rr = res + ((size_t)t * 4 + c) * D;
  float s2 = 0.f;
  // qw_ple_tok's last loop statement for statement (the same expressions give the compiler's same fused products):
  // the history h[0 .. 8] from the state and the earlier tokens' x instead of the running state
  for (int i = threadIdx.x; i < D; i += blockDim.x) {
    const int ch = c * D + i;
    const float gv = value_t[i] * gate;
    const float x = (gv * rg) * nc[ch];
    const float *w = cw + (size_t)ch * 4;
    float h[10];
#pragma unroll
    for (int j = 0; j < 9; j++) {
      const int u = t - 9 + j;
      h[j] = u >= 0 ? nrm[(size_t)u * 4 * D + ch] : cst[(size_t)ch * 9 + 9 + u];
    }
    h[9] = x;
    float acc = h[0] * w[0];
    acc += h[3] * w[1];
    acc += h[6] * w[2];
    acc += h[9] * w[3];
    const float co = qw_silu(acc);
    if (gated_out) gated_out[ch] = gv;
    if (conv_out) conv_out[ch] = co;
    const float nv = rr[i] + (gv + co);
    res[(size_t)t * 4 * D + ch] = nv;
    s2 += nv * nv;
  }
  s2 = block_sum(s2, sh);
  const int np = D >> 8;
  if (threadIdx.x < np) ssq[t * 4 * np + c * np + threadIdx.x] = threadIdx.x == 0 ? s2 : 0.f;
}

extern "C" __global__ void qw_ple_state(const float *nrm, float *cst, int C, int T) {
  pdl_entry();
  const int ch = blockIdx.x * 256 + threadIdx.x;
  if (ch >= C) return;
  float *cp = cst + (size_t)ch * 9;
  float out[9];
#pragma unroll
  for (int j = 0; j < 9; j++) {
    const int k = T + j;
    out[j] = k < 9 ? cp[k] : nrm[(size_t)(k - 9) * C + ch];
  }
#pragma unroll
  for (int j = 0; j < 9; j++) cp[j] = out[j];
}

// PLE commit: the conv history after n of the last call's tokens: state = last 9 of (old state | nrm rows 0..n-1),
// old = the snapshot taken before the call. grid hc D / 256, block 256
extern "C" __global__ void qw_ple_replay(const float *snap, const float *nrm, int n, float *cst, int C) {
  pdl_entry();
  const int ch = blockIdx.x * 256 + threadIdx.x;
  if (ch >= C) return;
  float h[9 + 8];
  for (int j = 0; j < 9; j++) h[j] = snap[(size_t)ch * 9 + j];
  for (int t = 0; t < n; t++) h[9 + t] = nrm[(size_t)t * C + ch];
  for (int j = 0; j < 9; j++) cst[(size_t)ch * 9 + j] = h[n + j];
}

// gated delta net: qwen_gdn.cuh (qw_gdn_conv, qw_gdn_step)

// full attention + QSA indexer: qwen_attn.cuh

// ---------------------------------------------------------------- MoE
// softmax over the n router logits (block n threads, n multiple of 32, <= 1024), top-k (k <= 16) by probability (ties:
// lower id), the k weights renormalized by their sum (clamped below at 6.1035e-5). [qwen4exp-spec4] Each warp sorts its
// 32 (probability, id) pairs (bitonic, best first in qw_argmax's order: higher probability, then lower id), so its
// first k lanes hold the picks k rounds of warp argmax made, in their order; warp 0 then merges the warps' sorted
// lists (lane j the head of warp j's, k rounds of warp argmax over the heads). The same picks in the same order, the
// same weights (sum in pick order): bit-identical to the k-rounds kernel, in fewer dependent shuffles.
__device__ __forceinline__ void qw_argmax(float &v, int &i) {
#pragma unroll
  for (int o = 16; o; o >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffff, v, o);
    const int oi = __shfl_xor_sync(0xffffffff, i, o);
    if (ov > v || (ov == v && oi < i)) {
      v = ov;
      i = oi;
    }
  }
}
// grid T: token t's logits at logits + t * ld, its picks / weights at sel / wout + t * k
extern "C" __global__ void qw_route(const float *logits, int n, int k, int *sel, float *wout, int ld) {
  pdl_entry();
  logits += (size_t)blockIdx.x * ld;
  sel += blockIdx.x * k;
  wout += blockIdx.x * k;
  __shared__ float sh[32], cv[32 * 16];
  __shared__ int ci[32 * 16];
  const int t = threadIdx.x, w = t >> 5, lane = t & 31, nw = blockDim.x >> 5;
  const float raw_v = logits[t];
  const bool fin = isfinite(raw_v);
  const float v = fin ? raw_v : -INFINITY;
  const float m = qw_block_max(v, sh);
  const float e = (fin && isfinite(m)) ? expf(v - m) : 0.f;
  const float s = block_sum(e, sh);
  float bv = (fin && isfinite(s) && s > 0.f) ? e * (1.f / s) : 0.f;
  if (!isfinite(bv)) bv = 0.f;
  int bi = t;
#pragma unroll
  for (int size = 2; size <= 32; size <<= 1)
#pragma unroll
    for (int stride = size >> 1; stride > 0; stride >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffff, bv, stride);
      const int oi = __shfl_xor_sync(0xffffffff, bi, stride);
      const bool other_first = ov > bv || (ov == bv && oi < bi);
      // in a run of `size` sorted best first (lane & size == 0, always at size 32) the lower lane of a pair keeps the
      // first of the two, else the second
      const bool keep_first = ((lane & stride) == 0) == ((lane & size) == 0);
      if (keep_first == other_first) {
        bv = ov;
        bi = oi;
      }
    }
  if (lane < k) {
    cv[w * k + lane] = bv;
    ci[w * k + lane] = bi;
  }
  __syncthreads();
  if (w) return;
  int pos = 0;
  float hv = lane < nw ? cv[lane * k] : -INFINITY;
  int hi = lane < nw ? ci[lane * k] : 0x7fffffff;
  float pw[16], sum = 0.f;
#pragma unroll
  for (int r = 0; r < 16; r++) {
    if (r >= k) break;
    float tv = hv;
    int ti = hi;
    qw_argmax(tv, ti);
    if (hi == ti) {  // the owner lane moves to its list's next entry
      pos++;
      hv = pos < k ? cv[lane * k + pos] : -INFINITY;
      hi = pos < k ? ci[lane * k + pos] : 0x7fffffff;
    }
    pw[r] = isfinite(tv) ? tv : 0.f;
    sum += pw[r];
    if (lane == 0) sel[r] = ti < n ? ti : r;
  }
  sum = fmaxf(sum, 6.103515625e-5f);
  if (lane < k) {
    float x = 0.f;
#pragma unroll
    for (int r = 0; r < 16; r++)
      if (r == lane) x = pw[r];
    wout[lane] = x / sum;
  }
}

__constant__ int8_t qw_kv_iq4nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

__device__ __forceinline__ size_t qw_row_bytes(int t, int k) {
  switch (t) {
    case 8: return (size_t)k / 32 * 34;    // Q8_0
    case 12: return (size_t)k / 256 * 144; // Q4_K
    case 13: return (size_t)k / 256 * 176; // Q5_K
    case 14: return (size_t)k / 256 * 210; // Q6_K
    case 20: return (size_t)k / 32 * 18;   // IQ4_NL
    case 23: return (size_t)k / 256 * 136; // IQ4_XS
    case 42: return (size_t)k / 64 * 18;   // Q2_0
    case 18: return (size_t)k / 256 * 98;  // IQ3_XXS
    case 22: return (size_t)k / 256 * 82;  // IQ2_S
    default: return 0;
  }
}

// 8 consecutive weights c0..c0+7 (c0 % 8 == 0) of a raw GGUF row of type t (ggml dequantize_row_* values)
__device__ __forceinline__ void qw_dq8(int t, const uint8_t *row, int k, int c0, float (&v)[8]) {
  if (t == 8 || t == 12 || t == 13 || t == 14) {
#pragma unroll
    for (int j = 0; j < 8; j++) v[j] = dq_one(t, row, nullptr, 1, k, 0, c0 + j);
  } else if (t == 20) {
    const uint8_t *b = row + (c0 / 32) * 18;
    const int e = c0 & 31;
    const float d = ld_h(b);
#pragma unroll
    for (int j = 0; j < 8; j++) {
      const int i = e + j;
      const int q = b[2 + (i & 15)];
      v[j] = d * (float)qw_kv_iq4nl[i < 16 ? q & 15 : q >> 4];
    }
  } else if (t == 23) {
    const uint8_t *b = row + (c0 / 256) * 136;
    const int e = c0 & 255, ib = e >> 5, w = e & 31;
    const int sh = b[2] | (b[3] << 8);
    const int ls = ((b[4 + ib / 2] >> (4 * (ib & 1))) & 15) | (((sh >> (2 * ib)) & 3) << 4);
    const float dl = ld_h(b) * (float)(ls - 32);
#pragma unroll
    for (int j = 0; j < 8; j++) {
      const int i = w + j;
      const int q = b[8 + 16 * ib + (i & 15)];
      v[j] = dl * (float)qw_kv_iq4nl[i < 16 ? q & 15 : q >> 4];
    }
  } else if (t == 42) {
    const uint8_t *b = row + (c0 / 64) * 18;
    const int e = c0 & 63;
    const float d = ld_h(b);
#pragma unroll
    for (int j = 0; j < 8; j++) {
      const int i = e + j;
      v[j] = (float)(((b[2 + i / 4] >> (2 * (i & 3))) & 3) - 1) * d;
    }
  } else {
    iq_group8(t, row, 1, k, 0, c0, v);
  }
}

// warp-per-row dot of a raw row with x (k % 8 == 0)
__device__ __forceinline__ float qw_row_dot(int t, const uint8_t *row, const float *x, int k, int lane) {
  float acc = 0.f;
  for (int c0 = lane * 8; c0 < k; c0 += 256) {
    float v[8];
    qw_dq8(t, row, k, c0, v);
    const float4 a = *(const float4 *)(x + c0), b = *(const float4 *)(x + c0 + 4);
    acc += v[0] * a.x + v[1] * a.y + v[2] * a.z + v[3] * a.w + v[4] * b.x + v[5] * b.y + v[6] * b.z + v[7] * b.w;
  }
  return warp_sum(acc);
}

// expert gate / up for the K picks: grid (inter / 4, K, 2), block 128. Matrices of pick s at base + sel[s] * stride
// (bytes), raw GGUF rows. g / u [K][inter]
extern "C" __global__ void qw_moe_gu(const int *sel, const uint8_t *gbase, const uint8_t *ubase, long long stride, int t,
                                     const float *x, float *g, float *u, int inter, int k) {
  pdl_entry();
  const int r = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31, s = blockIdx.y, which = blockIdx.z;
  if (r >= inter) return;
  const uint8_t *m = (which ? ubase : gbase) + (size_t)sel[s] * stride;
  const float d = qw_row_dot(t, m + (size_t)r * qw_row_bytes(t, k), x, k, lane);
  if (lane == 0) (which ? u : g)[s * inter + r] = d;
}

// expert down for the K picks: grid (dim / 4, K), block 128; h [K][inter] -> y [K][dim]
extern "C" __global__ void qw_moe_down(const int *sel, const uint8_t *base, long long stride, int t, const float *h, float *y,
                                       int dim, int inter) {
  pdl_entry();
  const int r = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31, s = blockIdx.y;
  if (r >= dim) return;
  const uint8_t *m = base + (size_t)sel[s] * stride;
  const float d = qw_row_dot(t, m + (size_t)r * qw_row_bytes(t, inter), h + (size_t)s * inter, inter, lane);
  if (lane == 0) y[(size_t)s * dim + r] = d;
}

// h = silu(g) * u (g = gu[0..n), u = gu[off..off+n))
extern "C" __global__ void qw_swiglu(const float *g, const float *u, float *h, int n) {
  pdl_entry();
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) h[i] = qw_silu(g[i]) * u[i];
}

// h[t][i] = silu(gu[t][i]) * gu[t][n + i] (gate | up rows of one GEMV); grid (ceil(n / 256), T)
extern "C" __global__ void qw_swiglu2(const float *gu, float *h, int n) {
  pdl_entry();
  const int i = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
  if (i < n) h[(size_t)t * n + i] = qw_silu(gu[(size_t)t * 2 * n + i]) * gu[(size_t)t * 2 * n + n + i];
}

// out[i] = sum_s w[s] y[s][i] + sigmoid(sg) sh[i]
extern "C" __global__ void qw_moe_out(const float *y, const float *w, int K, const float *sh, const float *sg, float *out, int D) {
  pdl_entry();
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= D) return;
  float acc = y[i] * w[0];
  for (int s = 1; s < K; s++) acc += y[(size_t)s * D + i] * w[s];
  out[i] = acc + sh[i] * qw_sigmoid(sg[0]);
}

// ---------------------------------------------------------------- GPU <-> CPU expert handoff (qwen/hybrid.rs)
// copy h [T][n], the routes (sel, w [T][k]), T and the layer into mapped host memory, then publish seq = dp[1] + layer +
// 1 at go (after a system fence: the CPU worker sees the data once it sees the flag). One block.
extern "C" __global__ void qw_publish(const float *x, const int *sel, const float *w, int n, int k, int layer, const int *dp,
                                      float *hx, int *hsel, float *hw, unsigned *hlayer, unsigned *go, int T) {
  pdl_entry();
  for (int i = threadIdx.x; i < T * n; i += blockDim.x) hx[i] = x[i];
  if (threadIdx.x < T * k) {
    hsel[threadIdx.x] = sel[threadIdx.x];
    hw[threadIdx.x] = w[threadIdx.x];
  }
  if (threadIdx.x == 0) {
    *(volatile unsigned *)hlayer = layer;
    *(volatile unsigned *)(hlayer + 1) = T;
  }
  __threadfence_system();
  __syncthreads();
  if (threadIdx.x == 0) *(volatile unsigned *)go = (unsigned)dp[1] + layer + 1;
}

// wait until the CPU worker has answered publish (layer): *done >= dp[1] + layer + 1 (wrapping). One thread.
extern "C" __global__ void qw_wait(const unsigned *done, const int *dp, int layer) {
  pdl_entry();
  const unsigned want = (unsigned)dp[1] + layer + 1;
  while ((int)(*(volatile const unsigned *)done - want) < 0) __nanosleep(256);
  __threadfence_system();
}

// out[i] = (gpu experts[i] + cpu experts[i] (mapped host)) + sigmoid(sg) sh[i]; grid (D / 256, T), sg of token t at
// sg + t * ldg
extern "C" __global__ void qw_moe_out2(const float *yg, const float *yc, const float *sh, const float *sg, float *out, int D, int ldg) {
  pdl_entry();
  int i = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
  if (i >= D) return;
  yg += (size_t)t * D;
  yc += (size_t)t * D;
  sh += (size_t)t * D;
  sg += (size_t)t * ldg;
  out += (size_t)t * D;
  out[i] = (yg[i] + __ldcv(yc + i)) + sh[i] * qw_sigmoid(sg[0]);
}

// [qwen4-35b] all-GPU routed + shared expert combine (no CPU host memory read)
extern "C" __global__ void qw_moe_out_gpu(const float *yg, const float *sh, const float *sg, float *out, int D, int ldg) {
  pdl_entry();
  int i = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
  if (i >= D) return;
  yg += (size_t)t * D;
  sh += (size_t)t * D;
  sg += (size_t)t * ldg;
  out += (size_t)t * D;
  out[i] = yg[i] + sh[i] * qw_sigmoid(sg[0]);
}

// GDN commit: restore the snapshot of conv states [C][3] and recurrent states (n_layers buffers). Generic copy:
// dst[i] = src[i] for i < n floats. grid ceil(n / 1024), block 256 (4 per thread)
extern "C" __global__ void qw_copy(const float4 *src, float4 *dst, long long n4) {
  pdl_entry();
  const long long i = (long long)blockIdx.x * 256 + threadIdx.x;
  if (i < n4) dst[i] = src[i];
}

// verify (T > 1): split the attention GEMV rows (q|gate 12288, k 512, v 512 per row of qkv; indexer q 512, k 128 per
// row of iqk) into separate arrays of [MAXT] rows of those widths. grid (T, 5), block 256
extern "C" __global__ void qw_split_rows(const float *qkv, const float *iqk, float *qf, float *kr, float *vr, float *iq, float *ik) {
  pdl_entry();
  const int t = blockIdx.x, part = blockIdx.y;
  const int off[5] = {0, 12288, 12800, 0, 512}, w[5] = {12288, 512, 512, 512, 128};
  const float *src = (part < 3 ? qkv + (size_t)t * 13312 : iqk + (size_t)t * 640) + off[part];
  float *dst = (part == 0 ? qf : part == 1 ? kr : part == 2 ? vr : part == 3 ? iq : ik) + (size_t)t * w[part];
  for (int i = threadIdx.x; i < w[part]; i += 256) dst[i] = src[i];
}

extern "C" __global__ void qw_split_rows_hq16(const float *qkv, const float *iqk, float *qf, float *kr, float *vr, float *iq, float *ik) {
  pdl_entry();
  const int t = blockIdx.x, part = blockIdx.y;
  const int off[5] = {0, 8192, 8704, 0, 512}, w[5] = {8192, 512, 512, 512, 128};
  const float *src = (part < 3 ? qkv + (size_t)t * 9216 : iqk + (size_t)t * 640) + off[part];
  float *dst = (part == 0 ? qf : part == 1 ? kr : part == 2 ? vr : part == 3 ? iq : ik) + (size_t)t * w[part];
  for (int i = threadIdx.x; i < w[part]; i += 256) dst[i] = src[i];
}

// LUMA_ABLATE (qwen4exp): rank-k directional ablation of a residual writer's output,
// y[t] -= sum_{r=0..rank-1} (v[r] . y[t]) v[r], v[r] = sqrt(s_r) b_r (row-major [rank][d], orthonormal b_r).
// All dot products read the original y[t] before subtracting. grid T, block 1024, rows ldy floats apart.
extern "C" __global__ void qw_ablate_rows(float *y, const float *v, int d, int ldy, int rank) {
  pdl_entry();
  __shared__ float sh[32];
  __shared__ float dots[16];
  float *yt = y + (size_t)blockIdx.x * ldy;
  for (int r = 0; r < rank; ++r) {
    const float *vr = v + (size_t)r * d;
    float s = 0.f;
    for (int i = threadIdx.x; i < d; i += blockDim.x) s += vr[i] * yt[i];
    s = block_sum(s, sh);
    if (threadIdx.x == 0) dots[r] = s;
  }
  __syncthreads();
  for (int i = threadIdx.x; i < d; i += blockDim.x) {
    float o = yt[i];
    for (int r = 0; r < rank; ++r) o -= dots[r] * v[(size_t)r * d + i];
    yt[i] = o;
  }
}
