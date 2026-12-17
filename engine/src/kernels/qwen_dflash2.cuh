// [qwen35b-dflash2] The DFlash2 drafter (RadixArk/Qwen4-35B-A3B-Dflash2; the inference path of Z Lab's
// DFlash2DraftModel, dflash/model.py at 07ebd93): 5 Qwen3-style layers over a block of 8 rows (the anchor and 7 mask
// tokens) that attend to the context's K / V, kept in a ring of the last 2048 positions (made from the target's
// features: fc, hidden_norm, each layer's k / v projection, K normed and roped); each sublayer wrapped in a grouped
// dynamic causal convolution over the block's rows; then the target's head on the 7 proposal rows, their top 16 and the
// candidate selector's greedy path. Weights BF16 as published (gemv_bf16_mma8 for the block's rows), activations f32,
// ring K / V f16. Rope: neox, theta 1e7, the frequency (pos * inv_freq) rounded to f32 as the reference's.
// ctl (device ints): [0] the anchor token, [1] the anchor's position, [2] rows to ingest, [3] their first position.

#define DF2_HD 128
#define DF2_KVH 2
#define DF2_QPK 8     // query heads per kv head
#define DF2_W 2048    // the sliding window: ring slots
#define DF2_B 8       // the block's rows
#define DF2_QKV 2560  // q 2048 | k 256 | v 256 of a block row
#define DF2_TOPK 16

// A value of a split-K GEMV's output (df2_mv): its S (<= SMAX) slices at p, st apart, every load issued first, then
// added in order as df2_sum_parts does (S == 1: the value itself, as df2_mv writes it unsplit)
template <int SMAX>
__device__ __forceinline__ float df2_sum(const float *p, int S, size_t st) {
  float pv[SMAX];
#pragma unroll
  for (int q = 0; q < SMAX; q++) pv[q] = q < S ? p[q * st] : 0.f;
  if (S == 1) return pv[0];
  float v = 0.f;
#pragma unroll
  for (int q = 0; q < SMAX; q++)
    if (q < S) v += pv[q];
  return v;
}
#define DF2_S4 4    // the slices of the GEMVs that feed the norms, attention and ring: at most 4
#define DF2_S16 16  // the convolutions' kernel projections': at most 16

// y[r][i] = x[r][i] / rms(x[r]) * w[i] (x: S <= 4 slices of 8 rows, df2_sum); grid rows, block 256, D == DF2_D. With ctl, rows past ctl[2] are left alone
// (the ingest's)
#define DF2_D 2048
extern "C" __global__ void __launch_bounds__(256) df2_rmsnorm(const float *x, int S, const float *w, float *y, int D, float eps,
                                                              const int *ctl) {
  constexpr int PER = DF2_D / 256;
  float wv[PER];  // the weights (no kernel writes them) before the wait
#pragma unroll
  for (int k = 0; k < PER; k++) wv[k] = w[threadIdx.x + 256 * k];
  pdl_entry();
  if (ctl && (int)blockIdx.x >= ctl[2]) return;
  __shared__ float sh[32];
  const float *xr = x + (size_t)blockIdx.x * DF2_D;
  float v[PER];
#pragma unroll
  for (int k = 0; k < PER; k++) v[k] = df2_sum<DF2_S4>(xr + threadIdx.x + 256 * k, S, (size_t)DF2_B * DF2_D);
  float s = 0.f;
#pragma unroll
  for (int k = 0; k < PER; k++) s += v[k] * v[k];
  s = block_sum(s, sh);
  const float r = rsqrtf(s / D + eps);
#pragma unroll
  for (int k = 0; k < PER; k++) y[(size_t)blockIdx.x * DF2_D + threadIdx.x + 256 * k] = v[k] * r * wv[k];
}

// the same into f16 rows (the batched ingest's cuBLAS input); grid rows, block 256
extern "C" __global__ void __launch_bounds__(256) df2_rmsnorm16(const float *x, const float *w, __half *y, int D, float eps) {
  pdl_entry();
  __shared__ float sh[32];
  const float *xr = x + (size_t)blockIdx.x * D;
  float s = 0.f;
  for (int i = threadIdx.x; i < D; i += 256) s += xr[i] * xr[i];
  s = block_sum(s, sh);
  const float r = rsqrtf(s / D + eps);
  for (int i = threadIdx.x; i < D; i += 256) y[(size_t)blockIdx.x * D + i] = __float2half(xr[i] * r * w[i]);
}

// GroupedDynamicCausalConv over the block's T rows, the sublayer input side: out[t][c] = sum_{o < 2} (base[o][c] +
// dyn[t][0][o][c / 16]) x[t - o][c] (x[-1] = 0); dyn [T][2 sides][2 taps][D / 16] (the kernel projection of x, Sd <= 16
// slices: df2_sum), base [2 taps][D] (base_kernel[0]); grid (D / 256, T), block 256, D % 256 == 0
extern "C" __global__ void __launch_bounds__(256) df2_conv_in(const float *x, const float *dyn, int Sd, const float *base, float *out, int D) {
  const int c = blockIdx.x * 256 + threadIdx.x, t = blockIdx.y;
  // the weights (no kernel writes them) before the wait
  const float b0 = base[c], b1 = base[D + c];
  pdl_entry();
  __shared__ float dks[2][16];
  const int G = D / 16, g0 = blockIdx.x * 16, g = c / 16 - g0;
  if (threadIdx.x < 32) {
    const int o = threadIdx.x >> 4, j = threadIdx.x & 15;
    dks[o][j] = df2_sum<DF2_S16>(dyn + (size_t)t * 4 * G + o * G + g0 + j, Sd, (size_t)DF2_B * 4 * G);
  }
  __syncthreads();
  float v = (b0 + dks[0][g]) * x[(size_t)t * D + c];
  if (t > 0) v += (b1 + dks[1][g]) * x[(size_t)(t - 1) * D + c];
  out[(size_t)t * D + c] = v;
}

// The output side, then the next sublayer's norm: h[t][c] += sum_{o < 2} (base[o][c] + dyn[t][1][o][c / 16]) y[t - o][c]
// (base: base_kernel[1]; y: Sy <= 4 slices, dyn: Sd <= 16, df2_sum), then out[t - r0] = h[t] / rms(h[t]) * w for rows
// t >= r0 (df2_rmsnorm's arithmetic). grid T, block 256, D == DF2_D
extern "C" __global__ void __launch_bounds__(256) df2_conv_out_norm(const float *y, int Sy, const float *dyn, int Sd, const float *base,
                                                                    float *h, const float *w, float *out, int r0, int D, float eps) {
  constexpr int G = DF2_D / 16, PER = DF2_D / 256;
  const int t = blockIdx.x;
  // the weights (no kernel writes them) before the wait
  float b0[PER], b1[PER], wv[PER];
#pragma unroll
  for (int k = 0; k < PER; k++) {
    const int c = threadIdx.x + 256 * k;
    b0[k] = base[c], b1[k] = base[DF2_D + c], wv[k] = w[c];
  }
  pdl_entry();
  __shared__ float sh[32];
  __shared__ float dks[2][G];
  dks[threadIdx.x / G][threadIdx.x % G] = df2_sum<DF2_S16>(dyn + (size_t)t * 4 * G + 2 * G + threadIdx.x, Sd, (size_t)DF2_B * 4 * G);
  const size_t st = (size_t)DF2_B * DF2_D;
  float y0[PER], y1[PER];
#pragma unroll
  for (int k = 0; k < PER; k++) {
    const int c = threadIdx.x + 256 * k;
    y0[k] = df2_sum<DF2_S4>(y + (size_t)t * DF2_D + c, Sy, st);
    y1[k] = t > 0 ? df2_sum<DF2_S4>(y + (size_t)(t - 1) * DF2_D + c, Sy, st) : 0.f;
  }
  __syncthreads();
  float hv[PER];
#pragma unroll
  for (int k = 0; k < PER; k++) {
    const int c = threadIdx.x + 256 * k, g = c / 16;
    float v = (b0[k] + dks[0][g]) * y0[k];
    if (t > 0) v += (b1[k] + dks[1][g]) * y1[k];
    hv[k] = h[(size_t)t * DF2_D + c] + v;
    h[(size_t)t * DF2_D + c] = hv[k];
  }
  if (t < r0) return;
  float s = 0.f;
#pragma unroll
  for (int k = 0; k < PER; k++) s += hv[k] * hv[k];
  s = block_sum(s, sh);
  const float r = rsqrtf(s / D + eps);
#pragma unroll
  for (int k = 0; k < PER; k++) {
    const int c = threadIdx.x + 256 * k;
    out[(size_t)(t - r0) * DF2_D + c] = hv[k] * r * wv[k];
  }
}

// act[t][i] = silu(gu[t][i]) gu[t][I + i] (gate | up rows of one GEMV); grid (I / 256, T), block 256
extern "C" __global__ void df2_swiglu(const float *gu, float *act, int I) {
  pdl_entry();
  const int i = blockIdx.x * 256 + threadIdx.x, t = blockIdx.y;
  if (i >= I) return;
  const float g = gu[(size_t)t * 2 * I + i], u = gu[(size_t)t * 2 * I + I + i];
  act[(size_t)t * I + i] = g / (1.f + __expf(-g)) * u;
}

// a warp's 128-vector (lane l holds dims l, l + 32, l + 64, l + 96): RMSNorm with w (lane l's: w[j] = the weight of dim
// l + 32 j), then neox rope at pos
__device__ __forceinline__ void df2_lane_w(float (&wv)[4], const float *w) {
#pragma unroll
  for (int j = 0; j < 4; j++) wv[j] = w[(threadIdx.x & 31) + 32 * j];
}
__device__ __forceinline__ void df2_norm_rope(float (&v)[4], const float (&w)[4], int pos, float eps) {
  const int l = threadIdx.x & 31;
  float s = v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3];
  s = warp_sum(s);
  const float r = rsqrtf(s / (float)DF2_HD + eps);
#pragma unroll
  for (int j = 0; j < 4; j++) v[j] = v[j] * r * w[j];
#pragma unroll
  for (int j = 0; j < 2; j++) {
    const int i = l + 32 * j;
    const float inv = 1.f / powf(1.0e7f, (float)(2 * i) / (float)DF2_HD);
    const float f = (float)pos * inv;
    double sn, cs;
    sincos((double)f, &sn, &cs);
    const float a = v[j], b = v[j + 2];
    v[j] = a * (float)cs - b * (float)sn;
    v[j + 2] = b * (float)cs + a * (float)sn;
  }
}

// Context rows' K / V into the ring: kv [n][5 layers][k 256 | v 256] (f32) of positions p0 + r; K normed (kn [5][128])
// and roped, K and V f16 into slot (p0 + r) % W of their layer (kr / vr [5][2][W][128]); rpos[slot] = the position.
// With ctl: n = ctl[2] rows from position ctl[3] (grid rows past it return). kv: S <= 4 slices of 8 rows (df2_sum; S == 1
// for any n). grid (n, 5), block 64 (a warp per kv head)
extern "C" __global__ void df2_ctx_kv(const float *kv, int S, const float *kn, __half *kr, __half *vr, int *rpos, int p0, float eps,
                                      const int *ctl) {
  float wk[4];
  df2_lane_w(wk, kn + blockIdx.y * DF2_HD);
  pdl_entry();
  if (ctl) {
    if ((int)blockIdx.x >= ctl[2]) return;
    p0 = ctl[3];
  }
  const int r = blockIdx.x, L = blockIdx.y, kh = threadIdx.x >> 5, l = threadIdx.x & 31;
  const int pos = p0 + r, slot = pos % DF2_W;
  const float *src = kv + ((size_t)r * 5 + L) * 512;
  const size_t st = (size_t)DF2_B * 5 * 512;
  float v[4], vv[4];
#pragma unroll
  for (int j = 0; j < 4; j++) v[j] = df2_sum<DF2_S4>(src + kh * DF2_HD + l + 32 * j, S, st), vv[j] = df2_sum<DF2_S4>(src + 256 + kh * DF2_HD + l + 32 * j, S, st);
  df2_norm_rope(v, wk, pos, eps);
  const size_t o = (((size_t)L * DF2_KVH + kh) * DF2_W + slot) * DF2_HD;
#pragma unroll
  for (int j = 0; j < 4; j++) {
    kr[o + l + 32 * j] = __float2half(v[j]);
    vr[o + l + 32 * j] = __float2half(vv[j]);
  }
  if (L == 0 && threadIdx.x == 0) rpos[slot] = pos;
}

// Ring slots holding a position >= from (or every slot, from = 0) emptied; grid W / 256, block 256
extern "C" __global__ void df2_ring_cut(int *rpos, int from) {
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (i < DF2_W && rpos[i] >= from) rpos[i] = -1;
}

// Block attention, split over keys (flash-decoding). df2_attn_prep: the block's queries (normed, roped at ctl[1] + t,
// scaled) qs f32 [16 heads][8 rows][128] and its own K (normed, roped) / V f16 bk / bv [2][8][128] (qkv: S <= 4 slices,
// df2_sum); grid (8 rows, 16 heads + 2 kv heads), block 32
extern "C" __global__ void df2_attn_prep(const float *qkv, int S, const float *qn, const float *kn, const int *ctl, float *qs,
                                         __half *bk, __half *bv, float eps) {
  float wn[4];
  df2_lane_w(wn, blockIdx.y < 16 ? qn : kn);
  pdl_entry();
  const int t = blockIdx.x, h = blockIdx.y, l = threadIdx.x, pos = ctl[1] + t;
  const size_t st = (size_t)DF2_B * DF2_QKV;
  float v[4];
  if (h < 16) {
    const float *qp = qkv + (size_t)t * DF2_QKV + h * DF2_HD;
#pragma unroll
    for (int j = 0; j < 4; j++) v[j] = df2_sum<DF2_S4>(qp + l + 32 * j, S, st);
    df2_norm_rope(v, wn, pos, eps);
    const float sc = rsqrtf((float)DF2_HD);
#pragma unroll
    for (int j = 0; j < 4; j++) qs[((size_t)h * DF2_B + t) * DF2_HD + l + 32 * j] = v[j] * sc;
  } else {
    const int kh = h - 16;
    const float *kp = qkv + (size_t)t * DF2_QKV + 2048 + kh * DF2_HD;
    float vv[4];
#pragma unroll
    for (int j = 0; j < 4; j++) v[j] = df2_sum<DF2_S4>(kp + l + 32 * j, S, st), vv[j] = df2_sum<DF2_S4>(qkv + (size_t)t * DF2_QKV + 2304 + kh * DF2_HD + l + 32 * j, S, st);
    df2_norm_rope(v, wn, pos, eps);
    const size_t o = ((size_t)kh * DF2_B + t) * DF2_HD;
#pragma unroll
    for (int j = 0; j < 4; j++) {
      bk[o + l + 32 * j] = __float2half(v[j]);
      bv[o + l + 32 * j] = __float2half(vv[j]);
    }
  }
}

// df2_attn_part: chunk c (blockIdx.y) of the keys for kv head kh (blockIdx.x); warp w is q head kh * 8 + w, all 8 rows.
// Chunks 0 .. 63: ring slots 32 c .. + 31 (a slot's position p seen by row t when p < pos0 and p > pos0 + t - W);
// chunk 64: the block's rows (row j seen by row t >= j). The chunk's positions, K and V staged in shared memory. Lane
// j owns key j: its 8 scores whole (no shuffles per key), the chunk's softmax per row by warp max / sum, the weights
// through shared memory, then lane l accumulates dims l + 32 e. Partials part [65][16 heads][8 rows][130] (max, sum,
// acc).
#define DF2_CH 32
#define DF2_NCH (DF2_W / DF2_CH + 1)
#define DF2_KPAD (DF2_HD + 8)
extern "C" __global__ void __launch_bounds__(256) df2_attn_part(const float *qs, const __half *kr, const __half *vr,
                                                                const int *rpos, const __half *bk, const __half *bv,
                                                                const int *ctl, float *part) {
  pdl_entry();
  __shared__ __align__(16) __half ks[DF2_CH][DF2_KPAD];
  __shared__ __align__(16) __half vs[DF2_CH][DF2_HD];
  __shared__ float pw[8][DF2_B][DF2_CH];
  __shared__ int ps[DF2_CH];
  const int kh = blockIdx.x, c = blockIdx.y, w = threadIdx.x >> 5, l = threadIdx.x & 31, h = kh * DF2_QPK + w;
  const int pos0 = ctl[1];
  const bool blk = c == DF2_NCH - 1;
  const int nk = blk ? DF2_B : DF2_CH;
  {
    // nk keys of 128 halves: 16 uint4 each
    const uint4 *ksrc = reinterpret_cast<const uint4 *>(blk ? bk + (size_t)kh * DF2_B * DF2_HD : kr + ((size_t)kh * DF2_W + c * DF2_CH) * DF2_HD);
    const uint4 *vsrc = reinterpret_cast<const uint4 *>(blk ? bv + (size_t)kh * DF2_B * DF2_HD : vr + ((size_t)kh * DF2_W + c * DF2_CH) * DF2_HD);
    uint4 *vd = reinterpret_cast<uint4 *>(&vs[0][0]);
    for (int i = threadIdx.x; i < nk * 16; i += 256) {
      *reinterpret_cast<uint4 *>(&ks[i >> 4][(i & 15) * 8]) = ksrc[i];
      vd[i] = vsrc[i];
    }
    if (threadIdx.x < DF2_CH) ps[threadIdx.x] = blk ? 0 : rpos[c * DF2_CH + threadIdx.x];
  }
  __syncthreads();
  // lane l's key: seen by rows lo .. hi
  int lo = 0, hi = DF2_B - 1;
  if (blk) {
    lo = l < DF2_B ? l : DF2_B;
  } else {
    const int p = ps[l];
    // p > pos0 + t - W  <=>  t < p - pos0 + W
    hi = (p < 0 || p >= pos0) ? -1 : min(DF2_B - 1, p - pos0 + DF2_W - 1);
  }
  float s[DF2_B];
#pragma unroll
  for (int t = 0; t < DF2_B; t++) s[t] = 0.f;
  if (lo <= hi) {
    const float4 *q4 = reinterpret_cast<const float4 *>(qs + (size_t)h * DF2_B * DF2_HD);
#pragma unroll 2
    for (int d = 0; d < DF2_HD; d += 8) {
      const uint4 kk = *reinterpret_cast<const uint4 *>(&ks[l][d]);
      const __half2 *k2 = reinterpret_cast<const __half2 *>(&kk);
      float kf[8];
#pragma unroll
      for (int u = 0; u < 4; u++) {
        const float2 f = __half22float2(k2[u]);
        kf[2 * u] = f.x, kf[2 * u + 1] = f.y;
      }
#pragma unroll
      for (int t = 0; t < DF2_B; t++) {
        const float4 a = __ldg(q4 + (t * DF2_HD + d) / 4), b = __ldg(q4 + (t * DF2_HD + d) / 4 + 1);
        s[t] += a.x * kf[0] + a.y * kf[1] + a.z * kf[2] + a.w * kf[3] + b.x * kf[4] + b.y * kf[5] + b.z * kf[6] + b.w * kf[7];
      }
    }
  }
  float m[DF2_B], den[DF2_B];
#pragma unroll
  for (int t = 0; t < DF2_B; t++) {
    const bool ok = t >= lo && t <= hi;
    m[t] = warp_max(ok ? s[t] : -INFINITY);
    const float pj = ok ? __expf(s[t] - m[t]) : 0.f;
    den[t] = warp_sum(pj);
    pw[w][t][l] = pj;
  }
  __syncwarp();
  float acc[DF2_B][4];
#pragma unroll
  for (int t = 0; t < DF2_B; t++)
#pragma unroll
    for (int e = 0; e < 4; e++) acc[t][e] = 0.f;
  for (int j = 0; j < nk; j++) {
    float vv[4];
#pragma unroll
    for (int e = 0; e < 4; e++) vv[e] = __half2float(vs[j][l + 32 * e]);
#pragma unroll
    for (int t = 0; t < DF2_B; t++) {
      const float pj = pw[w][t][j];
#pragma unroll
      for (int e = 0; e < 4; e++) acc[t][e] += pj * vv[e];
    }
  }
#pragma unroll
  for (int t = 0; t < DF2_B; t++) {
    float *o = part + (((size_t)c * 16 + h) * DF2_B + t) * 130;
    if (l == 0) o[0] = m[t], o[1] = den[t];
#pragma unroll
    for (int e = 0; e < 4; e++) o[2 + l + 32 * e] = acc[t][e];
  }
}

// df2_attn_combine: out[t][h * 128 + d] from the chunks' partials; grid (16 heads, 8 rows), block 128. Every load issued
// up front (the chunks' max / sum through shared memory), then the sums in chunk order
extern "C" __global__ void __launch_bounds__(128) df2_attn_combine(const float *part, float *out) {
  pdl_entry();
  __shared__ float ms[DF2_NCH], ds[DF2_NCH];
  const int h = blockIdx.x, t = blockIdx.y, d = threadIdx.x;
  const size_t cs = (size_t)16 * DF2_B * 130;
  const float *pb = part + ((size_t)h * DF2_B + t) * 130;
  for (int c = threadIdx.x; c < DF2_NCH; c += 128) ms[c] = pb[c * cs], ds[c] = pb[c * cs + 1];
  float pv[DF2_NCH];
#pragma unroll
  for (int c = 0; c < DF2_NCH; c++) pv[c] = pb[c * cs + 2 + d];
  __syncthreads();
  float m = -INFINITY;
#pragma unroll
  for (int c = 0; c < DF2_NCH; c++) m = fmaxf(m, ms[c]);
  float den = 0.f, acc = 0.f;
#pragma unroll
  for (int c = 0; c < DF2_NCH; c++) {
    if (ms[c] == -INFINITY) continue;
    const float s = __expf(ms[c] - m);
    den += ds[c] * s;
    acc += pv[c] * s;
  }
  out[(size_t)t * 2048 + h * DF2_HD + d] = acc / den;
}

// Split-K bf16 GEMV for the block's rows: part[s][t][r] = sum over k in [s kc, (s + 1) kc) of w[r][k] x[t][k] (w bf16
// [rows][ldw], x f32 [T][ldx]), gemv_bf16_mma8's arithmetic per slice (activations in three bf16 parts, bf16 tensor
// cores, f32 accumulate); then df2_sum_parts adds the slices in order. grid (rows / 16, S), block 256; rows % 16 == 0,
// kc % 64 == 0.
extern "C" __global__ void __launch_bounds__(256) df2_mv(const __nv_bfloat16 *__restrict__ w, int ldw, const float *__restrict__ x,
                                                         int ldx, float *__restrict__ part, int rows, int kc, int T) {
  pdl_entry();
  __shared__ float4 red[8][32];
  const int lane = threadIdx.x & 31, wi = threadIdx.x >> 5, g = lane >> 2, c = lane & 3, s = blockIdx.y;
  const size_t ra = (size_t)blockIdx.x * 16 + g, rb = ra + 8;
  const bool tok = g < T;
  const float *xr = x + (size_t)(tok ? g : 0) * ldx + (size_t)s * kc;
  const __nv_bfloat16 *wa_p = w + ra * ldw + (size_t)s * kc, *wb_p = w + rb * ldw + (size_t)s * kc;
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  for (int ch = wi; ch < kc / 64; ch += 8) {
    const int k0 = ch * 64 + 16 * c;
    const uint4 a0 = ldg_na_u4(wa_p + k0), a1 = ldg_na_u4(wa_p + k0 + 8);
    const uint4 b0 = ldg_na_u4(wb_p + k0), b1 = ldg_na_u4(wb_p + k0 + 8);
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
    for (int q = 0; q < 4; q++) {
      bf_mma(acc, wa[2 * q], wb[2 * q], wa[2 * q + 1], wb[2 * q + 1], xh[2 * q], xh[2 * q + 1]);
      bf_mma(acc, wa[2 * q], wb[2 * q], wa[2 * q + 1], wb[2 * q + 1], xm[2 * q], xm[2 * q + 1]);
      bf_mma(acc, wa[2 * q], wb[2 * q], wa[2 * q + 1], wb[2 * q + 1], xl[2 * q], xl[2 * q + 1]);
    }
  }
  red[wi][lane] = make_float4(acc[0], acc[1], acc[2], acc[3]);
  __syncthreads();
  if (wi != 0) return;
  float4 v = red[0][lane];
#pragma unroll
  for (int i = 1; i < 8; i++) {
    const float4 u = red[i][lane];
    v.x += u.x, v.y += u.y, v.z += u.z, v.w += u.w;
  }
  float *y = part + (size_t)s * DF2_B * rows;
  const int t0 = 2 * c;
  if (t0 < T) y[(size_t)t0 * rows + ra] = v.x, y[(size_t)t0 * rows + rb] = v.z;
  if (t0 + 1 < T) y[(size_t)(t0 + 1) * rows + ra] = v.y, y[(size_t)(t0 + 1) * rows + rb] = v.w;
}

// y[t][r] = sum_s part[s][t][r] (s in order); grid (rows / 256, T), block 256
extern "C" __global__ void df2_sum_parts(const float *part, float *y, int rows, int S) {
  pdl_entry();
  const int r = blockIdx.x * 256 + threadIdx.x, t = blockIdx.y;
  if (r >= rows) return;
  float v = 0.f;
  for (int s = 0; s < S; s++) v += part[((size_t)s * DF2_B + t) * rows + r];
  y[(size_t)t * rows + r] = v;
}

// The same over Q8_0 weights (QW_DF2_Q8): q int8 [rows][ldw] and scales d f16 [rows][ldw / 32] (the q8r repack); y as
// Q8_0 means it, sum over blocks b of d[r][b] (sum over b's 32 k of q[r][k] x[t][k]): each mma's 16 k inside one block (a
// lane's 8 of each of a 64-chunk's 2 blocks), the int8 values exact in bf16, the activations in three bf16 parts, each
// block's products scaled into the f32 accumulator. grid (rows / 16, S), block 256; rows % 16 == 0, kc % 64 == 0.
extern "C" __global__ void __launch_bounds__(256) df2_mv8(const int8_t *__restrict__ w, const __half *__restrict__ d, int ldw,
                                                          const float *__restrict__ x, int ldx, float *__restrict__ part, int rows,
                                                          int kc, int T) {
  pdl_entry();
  __shared__ float4 red[8][32];
  const int lane = threadIdx.x & 31, wi = threadIdx.x >> 5, g = lane >> 2, c = lane & 3, s = blockIdx.y;
  const size_t ra = (size_t)blockIdx.x * 16 + g, rb = ra + 8;
  const bool tok = g < T;
  const float *xr = x + (size_t)(tok ? g : 0) * ldx + (size_t)s * kc;
  const int8_t *wa_p = w + ra * ldw + (size_t)s * kc, *wb_p = w + rb * ldw + (size_t)s * kc;
  const __half *da_p = d + ra * (ldw / 32) + (size_t)s * kc / 32, *db_p = d + rb * (ldw / 32) + (size_t)s * kc / 32;
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  for (int ch = wi; ch < kc / 64; ch += 8) {
    const int k0 = ch * 64 + 8 * c;  // the lane's 8 of block 2 ch, then (k0 + 32) of block 2 ch + 1
    const uint2 qa0 = *reinterpret_cast<const uint2 *>(wa_p + k0), qa1 = *reinterpret_cast<const uint2 *>(wa_p + k0 + 32);
    const uint2 qb0 = *reinterpret_cast<const uint2 *>(wb_p + k0), qb1 = *reinterpret_cast<const uint2 *>(wb_p + k0 + 32);
    const float sa0 = __half2float(da_p[2 * ch]), sa1 = __half2float(da_p[2 * ch + 1]);
    const float sb0 = __half2float(db_p[2 * ch]), sb1 = __half2float(db_p[2 * ch + 1]);
    uint32_t wa[8], wb[8];
    {
      const uint32_t qa[4] = {qa0.x, qa0.y, qa1.x, qa1.y}, qb[4] = {qb0.x, qb0.y, qb1.x, qb1.y};
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const __nv_bfloat162 a01 = __floats2bfloat162_rn((float)(int8_t)(qa[i] & 0xff), (float)(int8_t)((qa[i] >> 8) & 0xff));
        const __nv_bfloat162 a23 = __floats2bfloat162_rn((float)(int8_t)((qa[i] >> 16) & 0xff), (float)(int8_t)(qa[i] >> 24));
        const __nv_bfloat162 b01 = __floats2bfloat162_rn((float)(int8_t)(qb[i] & 0xff), (float)(int8_t)((qb[i] >> 8) & 0xff));
        const __nv_bfloat162 b23 = __floats2bfloat162_rn((float)(int8_t)((qb[i] >> 16) & 0xff), (float)(int8_t)(qb[i] >> 24));
        wa[2 * i] = *reinterpret_cast<const uint32_t *>(&a01), wa[2 * i + 1] = *reinterpret_cast<const uint32_t *>(&a23);
        wb[2 * i] = *reinterpret_cast<const uint32_t *>(&b01), wb[2 * i + 1] = *reinterpret_cast<const uint32_t *>(&b23);
      }
    }
    uint32_t xh[8], xm[8], xl[8];
    if (tok) {
#pragma unroll
      for (int u = 0; u < 4; u++) {
        const float4 v = *(const float4 *)(xr + k0 + (u >> 1) * 32 + 4 * (u & 1));
        bf_split3(v.x, v.y, xh[2 * u], xm[2 * u], xl[2 * u]);
        bf_split3(v.z, v.w, xh[2 * u + 1], xm[2 * u + 1], xl[2 * u + 1]);
      }
    } else {
#pragma unroll
      for (int u = 0; u < 8; u++) xh[u] = xm[u] = xl[u] = 0u;
    }
#pragma unroll
    for (int b = 0; b < 2; b++) {
      float t[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int q = 2 * b; q < 2 * b + 2; q++) {
        bf_mma(t, wa[2 * q], wb[2 * q], wa[2 * q + 1], wb[2 * q + 1], xh[2 * q], xh[2 * q + 1]);
        bf_mma(t, wa[2 * q], wb[2 * q], wa[2 * q + 1], wb[2 * q + 1], xm[2 * q], xm[2 * q + 1]);
        bf_mma(t, wa[2 * q], wb[2 * q], wa[2 * q + 1], wb[2 * q + 1], xl[2 * q], xl[2 * q + 1]);
      }
      const float sa = b ? sa1 : sa0, sb = b ? sb1 : sb0;
      acc[0] += t[0] * sa, acc[1] += t[1] * sa, acc[2] += t[2] * sb, acc[3] += t[3] * sb;
    }
  }
  red[wi][lane] = make_float4(acc[0], acc[1], acc[2], acc[3]);
  __syncthreads();
  if (wi != 0) return;
  float4 v = red[0][lane];
#pragma unroll
  for (int i = 1; i < 8; i++) {
    const float4 u = red[i][lane];
    v.x += u.x, v.y += u.y, v.z += u.z, v.w += u.w;
  }
  float *y = part + (size_t)s * DF2_B * rows;
  const int t0 = 2 * c;
  if (t0 < T) y[(size_t)t0 * rows + ra] = v.x, y[(size_t)t0 * rows + rb] = v.z;
  if (t0 + 1 < T) y[(size_t)(t0 + 1) * rows + ra] = v.y, y[(size_t)(t0 + 1) * rows + rb] = v.w;
}

// A tap: the target's rows (src f32 when f32src, else f16; row stride lds) into dst [rows][5][D] (f32 when f32dst, else
// f16) at tap `tap`, row r0 + r; grid (D / 256, n), block 256
extern "C" __global__ void df2_tap(const void *src, int lds, int f32src, void *dst, int f32dst, int r0, int tap, int D) {
  pdl_entry();
  const int c = blockIdx.x * 256 + threadIdx.x, r = blockIdx.y;
  if (c >= D) return;
  const float v = f32src ? reinterpret_cast<const float *>(src)[(size_t)r * lds + c]
                         : __half2float(reinterpret_cast<const __half *>(src)[(size_t)r * lds + c]);
  const size_t o = ((size_t)(r0 + r) * 5 + tap) * D + c;
  if (f32dst) reinterpret_cast<float *>(dst)[o] = v;
  else reinterpret_cast<__half *>(dst)[o] = __float2half(v);
}

// The order of 16 rounds of a warp argmax (each lane its first largest value, the lanes' by value, then the lower lane)
// as a key: the value's bits made monotonic (-0 as +0: the comparisons tie them), then the lower tie = lane * N + j
__device__ __forceinline__ unsigned long long df2_key(float v, int tie) {
  unsigned u = __float_as_uint(v == 0.f ? 0.f : v);
  u = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
  return ((unsigned long long)u << 32) | (0xffffffffu - (unsigned)tie);
}

// the warp's 16 largest of the values its lanes hold (N each; at least 16 finite), in the order of 16 rounds of a warp
// argmax (ties to the lower lane, then the lower j); out ov / oi [16]. The 16th largest of the lanes' best keys bounds
// the 16 below; the values at or above it (at least 16) are ranked against each other through the warp's shared
// scratch (cap entries; past it, the argmax rounds themselves).
template <int N>
__device__ void df2_warp_top16(float (&v)[N], int (&ix)[N], float *ov, int *oi, unsigned long long *sk, float *sv, int *si,
                               int cap) {
  const int l = threadIdx.x & 31;
  unsigned long long key[N], mk = 0;
#pragma unroll
  for (int j = 0; j < N; j++) {
    key[j] = df2_key(v[j], l * N + j);
    mk = key[j] > mk ? key[j] : mk;
  }
  int c = 0;
#pragma unroll
  for (int o = 0; o < 32; o++) c += __shfl_sync(0xffffffff, mk, o) > mk;
  const unsigned long long tau = __shfl_sync(0xffffffff, mk, __ffs(__ballot_sync(0xffffffff, c == DF2_TOPK - 1)) - 1);
  int n = 0;
#pragma unroll
  for (int j = 0; j < N; j++) n += key[j] >= tau;
  int p = n;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int q = __shfl_up_sync(0xffffffff, p, o);
    if (l >= o) p += q;
  }
  const int tot = __shfl_sync(0xffffffff, p, 31);
  p -= n;
  if (tot <= cap) {
#pragma unroll
    for (int j = 0; j < N; j++)
      if (key[j] >= tau) sk[p] = key[j], sv[p] = v[j], si[p] = ix[j], p++;
    __syncwarp();
    for (int a = l; a < tot; a += 32) {
      const unsigned long long ka = sk[a];
      int r = 0;
      for (int e = 0; e < tot; e++) r += sk[e] > ka;
      if (r < DF2_TOPK) ov[r] = sv[a], oi[r] = si[a];
    }
    __syncwarp();
    return;
  }
  for (int k = 0; k < DF2_TOPK; k++) {
    float bm = -INFINITY;
    int bj = 0;
#pragma unroll
    for (int j = 0; j < N; j++)
      if (v[j] > bm) bm = v[j], bj = j;
    float m = bm;
    int ln = l;
#pragma unroll
    for (int o = 16; o; o >>= 1) {
      const float om = __shfl_xor_sync(0xffffffff, m, o);
      const int ol = __shfl_xor_sync(0xffffffff, ln, o);
      if (om > m || (om == m && ol < ln)) m = om, ln = ol;
    }
    int myi = -1;
#pragma unroll
    for (int j = 0; j < N; j++)
      if (j == bj) myi = ix[j];
    const int wi = __shfl_sync(0xffffffff, myi, ln);
    if (l == ln) {
#pragma unroll
      for (int j = 0; j < N; j++)
        if (j == bj) v[j] = -INFINITY;
    }
    if (l == 0) ov[k] = m, oi[k] = wi;
  }
  __syncwarp();
}

// top 16 of each row of x [rows][n], stage 1: block (row, split) takes a slice of n / gridDim.y, its 8 warps their top 16
// each, warp 0 the block's 16 of those 128 -> pv / pi [rows][splits][16]. block 256
#define DF2_TK_PER 16  // values per lane: slices of at most 256 * 16 = 4096
#define DF2_TK_CAP 64  // a warp's ranked candidates
extern "C" __global__ void __launch_bounds__(256) df2_topk_a(const float *x, int n, float *pv, int *pi) {
  pdl_entry();
  __shared__ float wv[8][DF2_TOPK];
  __shared__ int wi[8][DF2_TOPK];
  __shared__ unsigned long long sk[8][DF2_TK_CAP];
  __shared__ float sv[8][DF2_TK_CAP];
  __shared__ int si[8][DF2_TK_CAP];
  const int row = blockIdx.x, sp = blockIdx.y, ns = gridDim.y, w = threadIdx.x >> 5, l = threadIdx.x & 31;
  const int len = (n + ns - 1) / ns, a = sp * len, b = min(n, a + len);
  const float *xr = x + (size_t)row * n;
  float v[DF2_TK_PER];
  int ix[DF2_TK_PER];
#pragma unroll
  for (int j = 0; j < DF2_TK_PER; j++) {
    const int i = a + (j * 8 + w) * 32 + l;
    v[j] = i < b ? xr[i] : -INFINITY;
    ix[j] = i;
  }
  df2_warp_top16(v, ix, wv[w], wi[w], sk[w], sv[w], si[w], DF2_TK_CAP);
  __syncthreads();
  if (w == 0) {
    float u[4];
    int ui[4];
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const int k = j * 32 + l;
      u[j] = wv[k / DF2_TOPK][k % DF2_TOPK];
      ui[j] = wi[k / DF2_TOPK][k % DF2_TOPK];
    }
    const size_t o = ((size_t)row * ns + sp) * DF2_TOPK;
    df2_warp_top16(u, ui, pv + o, pi + o, sk[0], sv[0], si[0], DF2_TK_CAP);
  }
}

// stage 2: each row's top 16 of its splits' (<= 64) 16 each; one warp per row (grid rows, block 32)
#define DF2_TKB_CAP 256
extern "C" __global__ void __launch_bounds__(32) df2_topk_b(const float *pv, const int *pi, int ns, float *ov, int *oi) {
  pdl_entry();
  __shared__ unsigned long long sk[DF2_TKB_CAP];
  __shared__ float sv[DF2_TKB_CAP];
  __shared__ int si[DF2_TKB_CAP];
  const int row = blockIdx.x, l = threadIdx.x;
  float u[32];
  int ui[32];
#pragma unroll
  for (int j = 0; j < 32; j++) {
    const int k = j * 32 + l;
    const bool ok = k < ns * DF2_TOPK;
    u[j] = ok ? pv[(size_t)row * ns * DF2_TOPK + k] : -INFINITY;
    ui[j] = ok ? pi[(size_t)row * ns * DF2_TOPK + k] : 0;
  }
  df2_warp_top16(u, ui, ov + row * DF2_TOPK, oi + row * DF2_TOPK, sk, sv, si, DF2_TKB_CAP);
}

// DFlash2's candidate selector, greedy (CandidateSelector.select at temperature 0): row i's score of candidate k is
// unary[i][k] + sum_r pc[prev][r] hp[i][r] sc[cand[i][k]][r]; prev starts at the anchor (ctl[0]) and becomes the chosen
// candidate. cand are indices into the head's vocabulary: ids maps them to tokens (null: the identity).
// df2_sel_score: every transition's score first: block b is step i = 0 from the anchor (b = 0), else step
// i = 1 + (b - 1) / 16 from step i - 1's candidate (b - 1) % 16; S[b][k]. Candidate k = tid / 16, its 16 lanes 16 of
// the 256 ranks each, added in order, then across the lanes by xor 8, 4, 2, 1. grid 1 + (T - 1) 16, block 256
__device__ __forceinline__ int df2_tok(const int *cand, const int *ids, int i) { return ids ? ids[cand[i]] : cand[i]; }
extern "C" __global__ void __launch_bounds__(256) df2_sel_score(const float *unary, const int *cand, const int *ids, const float *hp,
                                                                const __nv_bfloat16 *pc, const __nv_bfloat16 *sc,
                                                                const int *ctl, float *S) {
  pdl_entry();
  const int b = blockIdx.x, i = b ? 1 + (b - 1) / DF2_TOPK : 0, k = threadIdx.x >> 4, sub = threadIdx.x & 15;
  const int prev = b ? df2_tok(cand, ids, (i - 1) * DF2_TOPK + (b - 1) % DF2_TOPK) : ctl[0];
  const int ck = df2_tok(cand, ids, i * DF2_TOPK + k);
  const __nv_bfloat16 *pr = pc + (size_t)prev * 256, *sr = sc + (size_t)ck * 256;
  const float *hr = hp + (size_t)i * 256;
  float s = 0.f;
#pragma unroll
  for (int r = sub * 16; r < sub * 16 + 16; r++) s += __bfloat162float(pr[r]) * hr[r] * __bfloat162float(sr[r]);
#pragma unroll
  for (int o = 8; o; o >>= 1) s += __shfl_xor_sync(0xffffffff, s, o);
  if (sub == 0) S[b * DF2_TOPK + k] = unary[i * DF2_TOPK + k] + s;
}

// df2_select: the path through S: each step's best (the first of equal scores), the next step from its row. out[i] = the
// path's token, out[T + i] = the chosen score's softmax over the 16 (f32 bits). One block of 256, T <= 7
extern "C" __global__ void __launch_bounds__(256) df2_select(const float *S, const int *cand, const int *ids, int *out, int T) {
  pdl_entry();
  __shared__ float ss[(1 + (DF2_B - 2) * DF2_TOPK) * DF2_TOPK];
  __shared__ int tk[(DF2_B - 1) * DF2_TOPK];
  const int ns = (1 + (T - 1) * DF2_TOPK) * DF2_TOPK;
  for (int j = threadIdx.x; j < ns; j += 256) ss[j] = S[j];
  for (int j = threadIdx.x; j < T * DF2_TOPK; j += 256) tk[j] = df2_tok(cand, ids, j);
  __syncthreads();
  if (threadIdx.x) return;
  int row = 0;
  for (int i = 0; i < T; i++) {
    const float *score = ss + row * DF2_TOPK;
    int bk = 0;
    for (int j = 1; j < DF2_TOPK; j++)
      if (score[j] > score[bk]) bk = j;
    float z = 0.f;
    for (int j = 0; j < DF2_TOPK; j++) z += __expf(score[j] - score[bk]);
    out[i] = tk[i * DF2_TOPK + bk];
    out[T + i] = __float_as_int(1.f / z);
    row = 1 + i * DF2_TOPK + bk;
  }
}

// ---------------------------------------------------------------- [QW-D56] QW_DF2_OPT variants
// Precomputed 1.0 / (1e7 ^ (2*i / 128)) for i in 0..63 (one coalesced 256-byte read-only table, no powf).
static __device__ __align__(128) const float DF2_INV_FREQ[64] = {
  1.000000000e+00f, 7.773650289e-01f, 6.042963862e-01f, 4.697588682e-01f,
  3.651741147e-01f, 2.838735878e-01f, 2.206734121e-01f, 1.715437919e-01f,
  1.333521456e-01f, 1.036632955e-01f, 8.058422059e-02f, 6.264335662e-02f,
  4.869675264e-02f, 3.785515204e-02f, 2.942727134e-02f, 2.287573181e-02f,
  1.778279431e-02f, 1.382372249e-02f, 1.074607857e-02f, 8.353625424e-03f,
  6.493816152e-03f, 5.048065912e-03f, 3.924189601e-03f, 3.050528001e-03f,
  2.371373819e-03f, 1.843423001e-03f, 1.433012541e-03f, 1.113973907e-03f,
  8.659643354e-04f, 6.731703761e-04f, 5.232990952e-04f, 4.067944246e-04f,
  3.162277571e-04f, 2.458243980e-04f, 1.910952997e-04f, 1.485507964e-04f,
  1.154782003e-04f, 8.976871322e-05f, 6.978306192e-05f, 5.424690971e-05f,
  4.216964953e-05f, 3.278121221e-05f, 2.548296834e-05f, 1.980956768e-05f,
  1.539926598e-05f, 1.197085021e-05f, 9.305720596e-06f, 7.233941687e-06f,
  5.623413472e-06f, 4.371444902e-06f, 3.398208264e-06f, 2.641648280e-06f,
  2.053525122e-06f, 1.596338507e-06f, 1.240937763e-06f, 9.646615808e-07f,
  7.498941841e-07f, 5.829415386e-07f, 4.531583500e-07f, 3.522694669e-07f,
  2.738419767e-07f, 2.128751646e-07f, 1.654817083e-07f, 1.286396980e-07f,
};

__device__ __forceinline__ void df2_rope_sincos(int pos, int l, float (&sn_out)[2], float (&cs_out)[2]) {
#pragma unroll
  for (int j = 0; j < 2; j++) {
    const float f = (float)pos * DF2_INV_FREQ[l + 32 * j];
    double sn, cs;
    sincos((double)f, &sn, &cs);
    sn_out[j] = (float)sn;
    cs_out[j] = (float)cs;
  }
}

__device__ __forceinline__ void df2_norm_rope_pre(float (&v)[4], const float (&w)[4], const float (&sn)[2],
                                                  const float (&cs)[2], float eps) {
  float s = v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3];
  s = warp_sum(s);
  const float r = rsqrtf(s / (float)DF2_HD + eps);
#pragma unroll
  for (int j = 0; j < 4; j++) v[j] = v[j] * r * w[j];
#pragma unroll
  for (int j = 0; j < 2; j++) {
    const float a = v[j], b = v[j + 2];
    v[j] = a * cs[j] - b * sn[j];
    v[j + 2] = b * cs[j] + a * sn[j];
  }
}

// df2_ctx_kv with ctl + precomputed inv_freq + exact FP64 sincos hoisted before pdl_entry()
extern "C" __global__ void df2_ctx_kv_opt(const float *kv, int S, const float *kn, __half *kr, __half *vr, int *rpos,
                                          int p0, float eps, const int *ctl) {
  const int r = blockIdx.x, L = blockIdx.y, kh = threadIdx.x >> 5, l = threadIdx.x & 31;
  bool active = true;
  if (ctl) {
    if (r >= ctl[2]) active = false;
    else p0 = ctl[3];
  }
  float wk[4];
  float sn[2], cs[2];
  if (active) {
    df2_lane_w(wk, kn + L * DF2_HD);
    df2_rope_sincos(p0 + r, l, sn, cs);
  }
  pdl_entry();
  if (!active) return;
  const int pos = p0 + r, slot = pos % DF2_W;
  const float *src = kv + ((size_t)r * 5 + L) * 512;
  const size_t st = (size_t)DF2_B * 5 * 512;
  float v[4], vv[4];
#pragma unroll
  for (int j = 0; j < 4; j++)
    v[j] = df2_sum<DF2_S4>(src + kh * DF2_HD + l + 32 * j, S, st),
    vv[j] = df2_sum<DF2_S4>(src + 256 + kh * DF2_HD + l + 32 * j, S, st);
  df2_norm_rope_pre(v, wk, sn, cs, eps);
  const size_t o = (((size_t)L * DF2_KVH + kh) * DF2_W + slot) * DF2_HD;
#pragma unroll
  for (int j = 0; j < 4; j++) {
    kr[o + l + 32 * j] = __float2half(v[j]);
    vr[o + l + 32 * j] = __float2half(vv[j]);
  }
  if (L == 0 && threadIdx.x == 0) rpos[slot] = pos;
}

// df2_attn_prep with wn + ctl[1] + precomputed inv_freq + exact FP64 sincos hoisted before pdl_entry()
extern "C" __global__ void df2_attn_prep_opt(const float *qkv, int S, const float *qn, const float *kn, const int *ctl,
                                             float *qs, __half *bk, __half *bv, float eps) {
  const int t = blockIdx.x, h = blockIdx.y, l = threadIdx.x;
  float wn[4];
  df2_lane_w(wn, h < 16 ? qn : kn);
  float sn[2], cs[2];
  df2_rope_sincos(ctl[1] + t, l, sn, cs);
  pdl_entry();
  const size_t st = (size_t)DF2_B * DF2_QKV;
  float v[4];
  if (h < 16) {
    const float *qp = qkv + (size_t)t * DF2_QKV + h * DF2_HD;
#pragma unroll
    for (int j = 0; j < 4; j++) v[j] = df2_sum<DF2_S4>(qp + l + 32 * j, S, st);
    df2_norm_rope_pre(v, wn, sn, cs, eps);
    const float sc = rsqrtf((float)DF2_HD);
#pragma unroll
    for (int j = 0; j < 4; j++) qs[((size_t)h * DF2_B + t) * DF2_HD + l + 32 * j] = v[j] * sc;
  } else {
    const int kh = h - 16;
    const float *kp = qkv + (size_t)t * DF2_QKV + 2048 + kh * DF2_HD;
    float vv[4];
#pragma unroll
    for (int j = 0; j < 4; j++)
      v[j] = df2_sum<DF2_S4>(kp + l + 32 * j, S, st),
      vv[j] = df2_sum<DF2_S4>(qkv + (size_t)t * DF2_QKV + 2304 + kh * DF2_HD + l + 32 * j, S, st);
    df2_norm_rope_pre(v, wn, sn, cs, eps);
    const size_t o = ((size_t)kh * DF2_B + t) * DF2_HD;
#pragma unroll
    for (int j = 0; j < 4; j++) {
      bk[o + l + 32 * j] = __float2half(v[j]);
      bv[o + l + 32 * j] = __float2half(vv[j]);
    }
  }
}

// df2_attn_part with rpos-first empty-chunk early exit (skips 16 KB K/V smem load + compute for empty ring chunks)
// and pre-PDL ring K/V staging for active ring chunks (kr/vr/rpos/ctl are settled well before df2_attn_prep).
extern "C" __global__ void __launch_bounds__(256) df2_attn_part_opt(const float *qs, const __half *kr, const __half *vr,
                                                                    const int *rpos, const __half *bk, const __half *bv,
                                                                    const int *ctl, float *part) {
  __shared__ __align__(16) __half ks[DF2_CH][DF2_KPAD];
  __shared__ __align__(16) __half vs[DF2_CH][DF2_HD];
  __shared__ float pw[8][DF2_B][DF2_CH];
  __shared__ int ps[DF2_CH];
  __shared__ int any_valid;
  const int kh = blockIdx.x, c = blockIdx.y, w = threadIdx.x >> 5, l = threadIdx.x & 31, h = kh * DF2_QPK + w;
  const int pos0 = ctl[1];
  const bool blk = c == DF2_NCH - 1;
  const int nk = blk ? DF2_B : DF2_CH;
  if (!blk) {
    if (w == 0) {
      const int p = rpos[c * DF2_CH + l];
      ps[l] = p;
      const int hi = (p < 0 || p >= pos0) ? -1 : min(DF2_B - 1, p - pos0 + DF2_W - 1);
      const unsigned mask = __ballot_sync(0xffffffffu, hi >= 0);
      if (l == 0) any_valid = (mask != 0u);
    }
    __syncthreads();
    if (!any_valid) {
      pdl_entry();
      if (l < DF2_B) {
        float *o = part + (((size_t)c * 16 + h) * DF2_B + l) * 130;
        o[0] = -INFINITY;
        o[1] = 0.f;
      }
      return;
    }
    const uint4 *ksrc = reinterpret_cast<const uint4 *>(kr + ((size_t)kh * DF2_W + c * DF2_CH) * DF2_HD);
    const uint4 *vsrc = reinterpret_cast<const uint4 *>(vr + ((size_t)kh * DF2_W + c * DF2_CH) * DF2_HD);
    uint4 *vd = reinterpret_cast<uint4 *>(&vs[0][0]);
    for (int i = threadIdx.x; i < DF2_CH * 16; i += 256) {
      *reinterpret_cast<uint4 *>(&ks[i >> 4][(i & 15) * 8]) = ksrc[i];
      vd[i] = vsrc[i];
    }
    pdl_entry();
  } else {
    if (threadIdx.x < DF2_CH) ps[threadIdx.x] = 0;
    pdl_entry();
    const uint4 *ksrc = reinterpret_cast<const uint4 *>(bk + (size_t)kh * DF2_B * DF2_HD);
    const uint4 *vsrc = reinterpret_cast<const uint4 *>(bv + (size_t)kh * DF2_B * DF2_HD);
    uint4 *vd = reinterpret_cast<uint4 *>(&vs[0][0]);
    for (int i = threadIdx.x; i < DF2_B * 16; i += 256) {
      *reinterpret_cast<uint4 *>(&ks[i >> 4][(i & 15) * 8]) = ksrc[i];
      vd[i] = vsrc[i];
    }
  }
  __syncthreads();
  int lo = 0, hi = DF2_B - 1;
  if (blk) {
    lo = l < DF2_B ? l : DF2_B;
  } else {
    const int p = ps[l];
    hi = (p < 0 || p >= pos0) ? -1 : min(DF2_B - 1, p - pos0 + DF2_W - 1);
  }
  float s[DF2_B];
#pragma unroll
  for (int t = 0; t < DF2_B; t++) s[t] = 0.f;
  if (lo <= hi) {
    const float4 *q4 = reinterpret_cast<const float4 *>(qs + (size_t)h * DF2_B * DF2_HD);
#pragma unroll 2
    for (int d = 0; d < DF2_HD; d += 8) {
      const uint4 kk = *reinterpret_cast<const uint4 *>(&ks[l][d]);
      const __half2 *k2 = reinterpret_cast<const __half2 *>(&kk);
      float kf[8];
#pragma unroll
      for (int u = 0; u < 4; u++) {
        const float2 f = __half22float2(k2[u]);
        kf[2 * u] = f.x, kf[2 * u + 1] = f.y;
      }
#pragma unroll
      for (int t = 0; t < DF2_B; t++) {
        const float4 a = __ldg(q4 + (t * DF2_HD + d) / 4), b = __ldg(q4 + (t * DF2_HD + d) / 4 + 1);
        s[t] += a.x * kf[0] + a.y * kf[1] + a.z * kf[2] + a.w * kf[3] + b.x * kf[4] + b.y * kf[5] + b.z * kf[6] + b.w * kf[7];
      }
    }
  }
  float m[DF2_B], den[DF2_B];
#pragma unroll
  for (int t = 0; t < DF2_B; t++) {
    const bool ok = t >= lo && t <= hi;
    m[t] = warp_max(ok ? s[t] : -INFINITY);
    const float pj = ok ? __expf(s[t] - m[t]) : 0.f;
    den[t] = warp_sum(pj);
    pw[w][t][l] = pj;
  }
  __syncwarp();
  float acc[DF2_B][4];
#pragma unroll
  for (int t = 0; t < DF2_B; t++)
#pragma unroll
    for (int e = 0; e < 4; e++) acc[t][e] = 0.f;
  for (int j = 0; j < nk; j++) {
    float vv[4];
#pragma unroll
    for (int e = 0; e < 4; e++) vv[e] = __half2float(vs[j][l + 32 * e]);
#pragma unroll
    for (int t = 0; t < DF2_B; t++) {
      const float pj = pw[w][t][j];
#pragma unroll
      for (int e = 0; e < 4; e++) acc[t][e] += pj * vv[e];
    }
  }
#pragma unroll
  for (int t = 0; t < DF2_B; t++) {
    float *o = part + (((size_t)c * 16 + h) * DF2_B + t) * 130;
    if (l == 0) o[0] = m[t], o[1] = den[t];
#pragma unroll
    for (int e = 0; e < 4; e++) o[2 + l + 32 * e] = acc[t][e];
  }
}

// df2_topk_a with explicit row stride `ld` (>= n) so padded df2_head rows (e.g. 40525 -> 40528) are never read.
extern "C" __global__ void __launch_bounds__(256) df2_topk_a_strided(const float *x, int n, int ld, float *pv, int *pi) {
  pdl_entry();
  __shared__ float wv[8][DF2_TOPK];
  __shared__ int wi[8][DF2_TOPK];
  __shared__ unsigned long long sk[8][DF2_TK_CAP];
  __shared__ float sv[8][DF2_TK_CAP];
  __shared__ int si[8][DF2_TK_CAP];
  const int row = blockIdx.x, sp = blockIdx.y, ns = gridDim.y, w = threadIdx.x >> 5, l = threadIdx.x & 31;
  const int len = (n + ns - 1) / ns, a = sp * len, b = min(n, a + len);
  const float *xr = x + (size_t)row * ld;
  float v[DF2_TK_PER];
  int ix[DF2_TK_PER];
#pragma unroll
  for (int j = 0; j < DF2_TK_PER; j++) {
    const int i = a + (j * 8 + w) * 32 + l;
    v[j] = i < b ? xr[i] : -INFINITY;
    ix[j] = i;
  }
  df2_warp_top16(v, ix, wv[w], wi[w], sk[w], sv[w], si[w], DF2_TK_CAP);
  __syncthreads();
  if (w == 0) {
    float u[4];
    int ui[4];
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const int k = j * 32 + l;
      u[j] = wv[k / DF2_TOPK][k % DF2_TOPK];
      ui[j] = wi[k / DF2_TOPK][k % DF2_TOPK];
    }
    const size_t o = ((size_t)row * ns + sp) * DF2_TOPK;
    df2_warp_top16(u, ui, pv + o, pi + o, sk[0], sv[0], si[0], DF2_TK_CAP);
  }
}
