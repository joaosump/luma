// [qwen4exp] batched prefill helpers (qwen/prefill.rs): T tokens per launch, row-major [T][...] activations. The math
// is the decode path's (qwen.cuh) token by token; GEMM inputs are f16 (cuBLAS f16 x f16 -> f32), everything else f32.
// Included at the end of luma.cu, after qwen.cuh (uses block_sum, warp_sum, ld_h, iq_group8, qw_silu, qw_sigmoid).

// ---------------------------------------------------------------- hc mixer
// res[t][c][i] = x0[t][i] for the 4 streams. grid (D / 256, T), block 256
extern "C" __global__ void qwp_hc_init(const float *x0, float *res, int D) {
  pdl_entry();
  const int i = blockIdx.x * 256 + threadIdx.x, t = blockIdx.y;
  const float v = x0[(size_t)t * D + i];
#pragma unroll
  for (int c = 0; c < 4; c++) res[((size_t)t * 4 + c) * D + i] = v;
}

// per token: r_c = rsqrt(mean(res_c^2) + eps); xn16[t][c * D + i] = f16(res * r_c * gam[c * D + i]); rsc[t][c] = r_c.
// grid T, block 256
extern "C" __global__ void __launch_bounds__(256) qwp_mix_norm(const float *res, const float *gam, __half *xn, float *rsc, int D,
                                                               float eps) {
  pdl_entry();
  __shared__ float sh[32];
  const int t = blockIdx.x;
  const float *r = res + (size_t)t * 4 * D;
  __half *o = xn + (size_t)t * 4 * D;
  for (int c = 0; c < 4; c++) {
    float s = 0.f;
    for (int i = threadIdx.x; i < D; i += 256) s += r[c * D + i] * r[c * D + i];
    s = block_sum(s, sh);
    const float rc = rsqrtf(s / D + eps);
    if (threadIdx.x == 0) rsc[t * 4 + c] = rc;
    for (int i = threadIdx.x; i < D; i += 256) o[c * D + i] = __float2half((r[c * D + i] * rc) * gam[c * D + i]);
  }
}

// N block sums at once, each exactly block_sum's (warp sums, then warp 0 sums the warps' partials in the same tree): one
// barrier round for all of them. sh >= 32 N floats; every thread gets the sums in v.
template <int N>
__device__ __forceinline__ void block_sum_n(float (&v)[N], float *sh) {
  const int w = threadIdx.x >> 5, l = threadIdx.x & 31, nw = (blockDim.x + 31) >> 5;
#pragma unroll
  for (int c = 0; c < N; c++) v[c] = warp_sum(v[c]);
  __syncthreads();
  if (l == 0)
#pragma unroll
    for (int c = 0; c < N; c++) sh[32 * c + w] = v[c];
  __syncthreads();
  if (w == 0)
#pragma unroll
    for (int c = 0; c < N; c++) {
      const float x = warp_sum(l < nw ? sh[32 * c + l] : 0.f);
      if (l == 0) sh[32 * c] = x;
    }
  __syncthreads();
#pragma unroll
  for (int c = 0; c < N; c++) v[c] = sh[32 * c];
}

// qwp_hc_post then qwp_mix_norm of a token in one pass over its residual (the same expressions and summation orders):
// res[t][c][i] += 2 sigmoid(inj[t][c] / 4) * out[t][i], then xn16 / rsc as qwp_mix_norm from the updated rows (held in
// registers; the four streams' loads in flight together, their sums in one barrier round). out and inj from their row
// 0 for token 0. D <= 4096, a multiple of 256. grid T, block 256
extern "C" __global__ void __launch_bounds__(256) qwp_post_norm(float *res, const float *out, const float *inj, const float *gam,
                                                                __half *xn, float *rsc, int D, float eps) {
  pdl_entry();
  __shared__ float sh[4 * 32];
  const int t = blockIdx.x, nj = D / 256;
  float *r = res + (size_t)t * 4 * D;
  const float *ot = out + (size_t)t * D;
  __half *o = xn + (size_t)t * 4 * D;
  float ov[16], v[4][16], k[4], s[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int j = 0; j < 16; j++)
    if (j < nj) ov[j] = ot[threadIdx.x + 256 * j];
#pragma unroll
  for (int c = 0; c < 4; c++) {
    k[c] = 2.f * qw_sigmoid(inj[t * 4 + c] * 0.25f);
#pragma unroll
    for (int j = 0; j < 16; j++)
      if (j < nj) v[c][j] = r[c * D + threadIdx.x + 256 * j];
  }
#pragma unroll
  for (int c = 0; c < 4; c++)
#pragma unroll
    for (int j = 0; j < 16; j++)
      if (j < nj) {
        const int i = threadIdx.x + 256 * j;
        v[c][j] = v[c][j] + ov[j] * k[c];
        r[c * D + i] = v[c][j];
        s[c] += v[c][j] * v[c][j];
      }
  block_sum_n<4>(s, sh);
#pragma unroll
  for (int c = 0; c < 4; c++) {
    const float rc = rsqrtf(s[c] / D + eps);
    if (threadIdx.x == 0) rsc[t * 4 + c] = rc;
#pragma unroll
    for (int j = 0; j < 16; j++)
      if (j < nj) {
        const int i = threadIdx.x + 256 * j;
        o[c * D + i] = __float2half((v[c][j] * rc) * gam[c * D + i]);
      }
  }
}

// y16[i] = f16(silu(x[i] * s)), n values. grid ceil(n / 256), block 256
extern "C" __global__ void qwp_silu_f16(const float *x, __half *y, long long n, float s) {
  pdl_entry();
  const long long i = (long long)blockIdx.x * 256 + threadIdx.x;
  if (i < n) y[i] = __float2half(qw_silu(x[i] * s));
}

// h[t][i] = (1/4) sum_c xn_c[i] sigmoid(gate[t][c * D + i]) (xn_c = res_c * r_c * gam_c in f32), h16 = f16(h);
// with winj (bf16 [4][4 D]): inj[t][j] = sum_k winj[j][k] xn_flat[k]. QWP_MT tokens per block (each winj element read
// once for them; every token's sums in the same order as one token a block). grid ceil(T / QWP_MT), block 256
#define QWP_MT 4
extern "C" __global__ void __launch_bounds__(256) qwp_mix_out(const float *res, const float *rsc, const float *gam,
                                                              const float *gate, const __nv_bfloat16 *winj, float *h,
                                                              __half *h16, float *inj, int D, int T) {
  pdl_entry();
  __shared__ float sh[32];
  const int t0 = blockIdx.x * QWP_MT, nt = min(QWP_MT, T - t0);
  float rc[QWP_MT][4];
#pragma unroll
  for (int u = 0; u < QWP_MT; u++)
#pragma unroll
    for (int c = 0; c < 4; c++) rc[u][c] = u < nt ? rsc[(t0 + u) * 4 + c] : 0.f;
  float pj[QWP_MT][4] = {};
  for (int i = threadIdx.x; i < D; i += 256) {
    float acc[QWP_MT] = {}, x[QWP_MT][4];
#pragma unroll
    for (int c = 0; c < 4; c++) {
      const float gm = gam[c * D + i];
#pragma unroll
      for (int u = 0; u < QWP_MT; u++) {
        if (u >= nt) break;
        const size_t o = (size_t)(t0 + u) * 4 * D + c * D + i;
        x[u][c] = (res[o] * rc[u][c]) * gm;
        acc[u] += x[u][c] * qw_sigmoid(gate[o]);
      }
    }
    if (winj) {
#pragma unroll
      for (int c = 0; c < 4; c++)
#pragma unroll
        for (int j = 0; j < 4; j++) {
          const float wv = __bfloat162float(winj[(size_t)j * 4 * D + c * D + i]);
#pragma unroll
          for (int u = 0; u < QWP_MT; u++)
            if (u < nt) pj[u][j] += wv * x[u][c];
        }
    }
#pragma unroll
    for (int u = 0; u < QWP_MT; u++) {
      if (u >= nt) break;
      const float m = acc[u] * 0.25f;
      h[(size_t)(t0 + u) * D + i] = m;
      h16[(size_t)(t0 + u) * D + i] = __float2half(m);
    }
  }
  if (winj) {
#pragma unroll
    for (int u = 0; u < QWP_MT; u++)
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const float s = block_sum(pj[u][j], sh);
        if (threadIdx.x == 0 && u < nt) inj[(t0 + u) * 4 + j] = s;
      }
  }
}

// qwp_mix_out from f16 inputs (QW_PREFILL_MIX16): x_c[i] = xn16[t][c D + i] (the norm's GEMM input, f16(res_c r_c gam_c))
// and gate f16 (the up GEMM's f16 output) instead of res / rsc / gam and an f32 gate: half the bytes read. Same sums
// and order otherwise. grid ceil(T / QWP_MT), block 256
extern "C" __global__ void __launch_bounds__(256) qwp_mix_out16(const __half *xn, const __half *gate, const __nv_bfloat16 *winj, float *h,
                                                                __half *h16, float *inj, int D, int T) {
  pdl_entry();
  __shared__ float sh[32];
  const int t0 = blockIdx.x * QWP_MT, nt = min(QWP_MT, T - t0);
  float pj[QWP_MT][4] = {};
  for (int i = threadIdx.x; i < D; i += 256) {
    float acc[QWP_MT] = {}, x[QWP_MT][4];
#pragma unroll
    for (int c = 0; c < 4; c++) {
#pragma unroll
      for (int u = 0; u < QWP_MT; u++) {
        if (u >= nt) break;
        const size_t o = (size_t)(t0 + u) * 4 * D + c * D + i;
        x[u][c] = __half2float(xn[o]);
        acc[u] += x[u][c] * qw_sigmoid(__half2float(gate[o]));
      }
    }
    if (winj) {
#pragma unroll
      for (int c = 0; c < 4; c++)
#pragma unroll
        for (int j = 0; j < 4; j++) {
          const float wv = __bfloat162float(winj[(size_t)j * 4 * D + c * D + i]);
#pragma unroll
          for (int u = 0; u < QWP_MT; u++)
            if (u < nt) pj[u][j] += wv * x[u][c];
        }
    }
#pragma unroll
    for (int u = 0; u < QWP_MT; u++) {
      if (u >= nt) break;
      const float m = acc[u] * 0.25f;
      h[(size_t)(t0 + u) * D + i] = m;
      h16[(size_t)(t0 + u) * D + i] = __float2half(m);
    }
  }
  if (winj) {
#pragma unroll
    for (int u = 0; u < QWP_MT; u++)
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const float s = block_sum(pj[u][j], sh);
        if (threadIdx.x == 0 && u < nt) inj[(t0 + u) * 4 + j] = s;
      }
  }
}

// res[t][c][i] += 2 sigmoid(inj[t][c] / 4) * out[t][i]. grid (D / 256, T), block 256
extern "C" __global__ void qwp_hc_post(float *res, const float *out, const float *inj, int D) {
  pdl_entry();
  const int i = blockIdx.x * 256 + threadIdx.x, t = blockIdx.y;
  const float o = out[(size_t)t * D + i];
#pragma unroll
  for (int c = 0; c < 4; c++) {
    float *r = res + ((size_t)t * 4 + c) * D + i;
    *r = *r + o * (2.f * qw_sigmoid(inj[t * 4 + c] * 0.25f));
  }
}

// ---------------------------------------------------------------- conversions
// y[r][j] = f16(x[r][j]) for j < n (row strides ldx / ldy). grid (ceil(n / 256), rows), block 256
extern "C" __global__ void qwp_f32_f16(const float *x, int ldx, __half *y, int ldy, int n) {
  pdl_entry();
  const int j = blockIdx.x * 256 + threadIdx.x, r = blockIdx.y;
  if (j < n) y[(size_t)r * ldy + j] = __float2half(x[(size_t)r * ldx + j]);
}

// [QW-P23] y[r][j] = float(x[r][j]) (f16 -> f32) for j < n (row strides ldx / ldy). grid (ceil(n / 256), rows), block 256
extern "C" __global__ void qwp_f16_f32(const __half *x, int ldx, float *y, int ldy, int n) {
  pdl_entry();
  const int j = blockIdx.x * 256 + threadIdx.x, r = blockIdx.y;
  if (j < n) y[(size_t)r * ldy + j] = __half2float(x[(size_t)r * ldx + j]);
}

// y[i] = float(x[i]) (bf16 -> f32), n values. grid ceil(n / 256), block 256
extern "C" __global__ void qwp_bf16_f32(const __nv_bfloat16 *x, float *y, long long n) {
  pdl_entry();
  const long long i = (long long)blockIdx.x * 256 + threadIdx.x;
  if (i < n) y[i] = __bfloat162float(x[i]);
}

// y[r][c] = float(qs[r][c]) * float(d[r][c / 32]) (repacked Q8_0 -> f32). grid ceil(rows * cols / 256), block 256
extern "C" __global__ void qwp_q8r_f32(const int8_t *qs, const __half *d, float *y, long long n) {
  pdl_entry();
  const long long i = (long long)blockIdx.x * 256 + threadIdx.x;
  if (i < n) y[i] = (float)qs[i] * __half2float(d[i >> 5]);
}

// ---------------------------------------------------------------- MoE
// y16[r][j] = f16(silu(x[r][j]) * x[r][n + j]) (gate | up halves of a row of stride ld). grid (ceil(n / 256), rows)
extern "C" __global__ void qwp_swiglu16(const float *x, int ld, int n, __half *y) {
  pdl_entry();
  const int j = blockIdx.x * 256 + threadIdx.x, r = blockIdx.y;
  if (j >= n) return;
  const float *xr = x + (size_t)r * ld;
  y[(size_t)r * n + j] = __float2half(qw_silu(xr[j]) * xr[n + j]);
}

// A routed expert for qwen_moe_i8.cuh: gate, up, down device addresses and the type ids (ggml id, or 2000 + id when
// repacked for expert_fast.cuh) of gate / up and down
struct QwpExp {
  unsigned long long g, u, d;
  int gt, dt;
};

// the shared expert's gate: out[t][i] *= sigmoid(sg[t * ldg]). grid (D / 256, T), block 256
extern "C" __global__ void qwp_sh_gate(float *out, const float *sg, int ldg, int D) {
  pdl_entry();
  const int i = blockIdx.x * 256 + threadIdx.x, t = blockIdx.y;
  out[(size_t)t * D + i] *= qw_sigmoid(sg[(size_t)t * ldg]);
}

// ---------------------------------------------------------------- PLE (layer 1)
// per (stream c, token t): gate = sigmoid(sgn(s) sqrt(max(|s|, 1e-6))), s = <rms(key_c) nk_c, rms(res_c) nq_c> / sqrt(D);
// rg = rsqrt(mean((value * gate)^2) + eps). gr[t][c] = (gate, rg). key [T][4 D], value [T][D], res [T][4][D].
// grid (4, T), block 256
extern "C" __global__ void __launch_bounds__(256) qwp_ple_a(const float *res, const float *key, const float *value,
                                                            const float *nk, const float *nq, float *gr, int D, float eps) {
  pdl_entry();
  __shared__ float sh[32];
  const int c = blockIdx.x, t = blockIdx.y;
  const float *kr = key + ((size_t)t * 4 + c) * D, *rr = res + ((size_t)t * 4 + c) * D, *vr = value + (size_t)t * D;
  float sk = 0.f, sq = 0.f;
  for (int i = threadIdx.x; i < D; i += 256) {
    sk += kr[i] * kr[i];
    sq += rr[i] * rr[i];
  }
  sk = block_sum(sk, sh);
  sq = block_sum(sq, sh);
  const float rk = rsqrtf(sk / D + eps), rq = rsqrtf(sq / D + eps);
  float dot = 0.f;
  for (int i = threadIdx.x; i < D; i += 256) dot += ((kr[i] * rk) * nk[c * D + i]) * ((rr[i] * rq) * nq[c * D + i]);
  dot = block_sum(dot, sh);
  const float s = dot * (1.f / sqrtf((float)D));
  const float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
  const float sg = s > 0.f ? 1.f : (s < 0.f ? -1.f : 0.f);
  const float gate = qw_sigmoid(sg * mag);
  float sgv = 0.f;
  for (int i = threadIdx.x; i < D; i += 256) {
    const float gv = vr[i] * gate;
    sgv += gv * gv;
  }
  sgv = block_sum(sgv, sh);
  if (threadIdx.x == 0) {
    gr[(t * 4 + c) * 2] = gate;
    gr[(t * 4 + c) * 2 + 1] = rsqrtf(sgv / D + eps);
  }
}

// x(t) = ((value[t][i] gate[t][c]) rg[t][c]) nc[ch] (ch = c D + i), x(t < 0) from the history st [ch][9] (oldest first);
// conv = x(t-9) w0 + x(t-6) w1 + x(t-3) w2 + x(t) w3; res[t][ch] += value gate + silu(conv) (qw_ple's order).
// grid (4 D / 256, ceil(T / 64)), block 256
#define QWP_PLE_TT 64
__device__ __forceinline__ float qwp_ple_x(const float *value, const float *gr, const float *st, float ncv, int ch, int c,
                                           int i, int t, int D) {
  if (t < 0) return st[(size_t)ch * 9 + 9 + t];
  return ((value[(size_t)t * D + i] * gr[(t * 4 + c) * 2]) * gr[(t * 4 + c) * 2 + 1]) * ncv;
}
extern "C" __global__ void qwp_ple_b(float *res, const float *value, const float *gr, const float *nc, const float *cw,
                                     const float *st, int T, int D) {
  pdl_entry();
  const int ch = blockIdx.x * 256 + threadIdx.x, c = ch / D, i = ch % D;
  const int t0 = blockIdx.y * QWP_PLE_TT, t1 = min(T, t0 + QWP_PLE_TT);
  const float ncv = nc[ch];
  const float4 w = reinterpret_cast<const float4 *>(cw)[ch];
  for (int t = t0; t < t1; t++) {
    const float gv = value[(size_t)t * D + i] * gr[(t * 4 + c) * 2];
    float acc = qwp_ple_x(value, gr, st, ncv, ch, c, i, t - 9, D) * w.x;
    acc += qwp_ple_x(value, gr, st, ncv, ch, c, i, t - 6, D) * w.y;
    acc += qwp_ple_x(value, gr, st, ncv, ch, c, i, t - 3, D) * w.z;
    acc += qwp_ple_x(value, gr, st, ncv, ch, c, i, t, D) * w.w;
    float *r = res + (size_t)t * 4 * D + ch;
    *r = *r + (gv + qw_silu(acc));
  }
}

// the history after the chunk: st[ch][j] = x(T - 9 + j). grid 4 D / 256, block 256 (after qwp_ple_b)
extern "C" __global__ void qwp_ple_st(const float *value, const float *gr, const float *nc, float *st, int T, int D) {
  pdl_entry();
  const int ch = blockIdx.x * 256 + threadIdx.x, c = ch / D, i = ch % D;
  const float ncv = nc[ch];
  float nw[9];
#pragma unroll
  for (int j = 0; j < 9; j++) nw[j] = qwp_ple_x(value, gr, st, ncv, ch, c, i, T - 9 + j, D);
#pragma unroll
  for (int j = 0; j < 9; j++) st[(size_t)ch * 9 + j] = nw[j];
}
