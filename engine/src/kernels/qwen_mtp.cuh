// Qwen3.8-Flash-Next (qwen4exp) MTP draft layer: Strata's drafter (strata-data/mtp/rt), driven by qwen_mtp.rs.
// One layer: two input projections added (fc_hidden over the main model's 4-stream final residual, fc_embedding over
// the next token's embedding), a hyper-connection read, dense GQA attention over its own K/V ring (24 q / 2 kv heads x
// 256, q/k RMSNorm, NeoX rope on dims 0..63, sigmoid output gate), a second hyper-connection (attention write folded in),
// a 512-expert top-10 MoE (Q2_0 experts in Strata's blob layout) with a sigmoid-gated shared expert, the residual write,
// its own final mixer, and the main model's output head restricted to the draft vocabulary.
// Included by luma.cu after its helpers (pdl_entry, warp_sum, warp_max, block_sum, ld_h).
//
// Device control block `ctl` (int32): [0] the drafting row's cell, [1] the cell of row 0 of a K/V (front) batch,
// [2] the draft-vocabulary index of the last draft (the next chain step's input token), [3] the draft counter j.

#define QM_N 2560
#define QM_HCD 10240
#define QM_LR 320
#define QM_HD 256
#define QM_G 12
#define QM_FF 640
#define QM_BLOB 1382400
#define QM_GU_SC 1228800   // blob offset of the gate/up fp16 scales ([1280][40])
#define QM_DN_Q 819200     // blob offset of the down codes ([2560][10][16])
#define QM_DN_SC 1331200   // blob offset of the down fp16 scales ([2560][10])
#define QM_NB 128          // attention blocks per kv head
#define QM_CH 256          // max cells per attention block: window <= QM_NB * QM_CH
#define QM_PB 64           // qm_pick blocks

__device__ __forceinline__ float qm_sigmoid(float x) { return 1.f / (1.f + expf(-x)); }
__device__ __forceinline__ float qm_silu(float x) { return x / (1.f + expf(-x)); }

// one Q6_K weight of a 2560-wide row (10 blocks of 210 B: ql[128], qh[64], int8 scales[16], fp16 d)
__device__ __forceinline__ float qm_q6k_at(const uint8_t *row, int e) {
  const uint8_t *b = row + (e >> 8) * 210;
  int w = e & 255, h = w >> 7, j = (w >> 5) & 3, l = w & 31;
  int code = ((b[64 * h + 32 * (j & 1) + l] >> (4 * (j >> 1))) & 15) | (((b[128 + 32 * h + l] >> (2 * j)) & 3) << 4);
  return ld_h(b + 208) * (float)(int8_t)b[192 + (w >> 4)] * (float)(code - 32);
}

// out[2560] = row ctl[2] of the draft-vocabulary embedding table (Q6_K rows). Grid 10, block 256.
extern "C" __global__ void qm_emb(const uint8_t *table, const int *ctl, float *out) {
  pdl_entry();
  int e = blockIdx.x * 256 + threadIdx.x;
  out[e] = qm_q6k_at(table + (size_t)ctl[2] * 2100, e);
}

// R[t][i] += e[t][i % 2560] (every stream gets the embedding branch). Grid (40, T), block 256.
extern "C" __global__ void qm_add_bcast(float *R, const float *e) {
  pdl_entry();
  int t = blockIdx.y, i = blockIdx.x * 256 + threadIdx.x;
  R[(size_t)t * QM_HCD + i] += e[(size_t)t * QM_N + (i % QM_N)];
}

// ---------------------------------------------------------------- hyper-connection read (and write)
// Per stream c: if apply, R[c] += bo * 2 sigmoid(inj_prev[c] / 4) (written back); xn[c] = rmsnorm(R[c]) * w[c].
// Grid (4, T), block 1024 (values held in registers).
extern "C" __global__ void qm_hc_norm(float *R, const float *bo, const float *inj_prev, int apply, const float *w, float *xn,
                                      float eps) {
  pdl_entry();
  __shared__ float sh[32];
  int c = blockIdx.x, t = blockIdx.y;
  float *r = R + (size_t)t * QM_HCD + c * QM_N;
  float *o = xn + (size_t)t * QM_HCD + c * QM_N;
  const float *b = bo + (size_t)t * QM_N;
  float sc = apply ? 2.f * qm_sigmoid(inj_prev[t * 4 + c] * 0.25f) : 0.f;
  float v[3], ss = 0.f;
#pragma unroll
  for (int j = 0; j < 3; j++) {
    int i = threadIdx.x + 1024 * j;
    v[j] = 0.f;
    if (i < QM_N) {
      v[j] = r[i];
      if (apply) {
        v[j] += b[i] * sc;
        r[i] = v[j];
      }
    }
    ss += v[j] * v[j];
  }
  ss = block_sum(ss, sh);
  float rs = rsqrtf(ss / QM_N + eps);
#pragma unroll
  for (int j = 0; j < 3; j++) {
    int i = threadIdx.x + 1024 * j;
    if (i < QM_N) o[i] = v[j] * rs * w[c * QM_N + i];
  }
}

// The input norms of row t: blockIdx.x = 0: en = rmsnorm(emb) * w_e (2560); 1: hn = rmsnorm(Rin) * w_h over all 10240
// (one RMS for the four streams). Grid (2, T), block 1024.
extern "C" __global__ void qm_in_norm(const float *emb, const float *we, float *en, const float *rin, const float *wh, float *hn,
                                      float eps) {
  pdl_entry();
  __shared__ float sh[32];
  int t = blockIdx.y, n = blockIdx.x ? QM_HCD : QM_N;
  const float *x = blockIdx.x ? rin + (size_t)t * QM_HCD : emb + (size_t)t * QM_N;
  const float *w = blockIdx.x ? wh : we;
  float *o = blockIdx.x ? hn + (size_t)t * QM_HCD : en + (size_t)t * QM_N;
  float v[10], ss = 0.f;
#pragma unroll
  for (int j = 0; j < 10; j++) {
    int i = threadIdx.x + 1024 * j;
    v[j] = i < n ? x[i] : 0.f;
    ss += v[j] * v[j];
  }
  ss = block_sum(ss, sh);
  float rs = rsqrtf(ss / n + eps);
#pragma unroll
  for (int j = 0; j < 10; j++) {
    int i = threadIdx.x + 1024 * j;
    if (i < n) o[i] = v[j] * rs * w[i];
  }
}

// ---------------------------------------------------------------- Q8_0 GEMV (repacked for coalesced activations)
// Layout (qwen_mtp.rs q8_perm): per row, int8 in 512-column groups where lane l's 16 bytes are columns
// 128 j + 4 l + e (j, e < 4), so a warp's activation loads are contiguous; f16 scales [rows][k / 32] as stored.
// y[t][r] = W[r] . x[t] for T compile-time rows of x (ldx floats apart; y rows `rows` apart). A warp per row, 4 per
// block, weights streamed past L1 so x stays cached. k % 512 == 0.
__device__ __forceinline__ int4 qm_ldg_na4(const void *p) {
  int4 v;
  asm("ld.global.nc.L1::no_allocate.v4.s32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
template <int T>
__device__ __forceinline__ void qm_q8_body(const int8_t *__restrict__ qs, const __half *__restrict__ d, const float *__restrict__ x,
                                           float *__restrict__ y, int rows, int k, int ldx) {
  int r = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (r >= rows) return;
  const int8_t *qr = qs + (size_t)r * k;
  const __half *dr = d + (size_t)r * (k / 32);
  float acc[T];
#pragma unroll
  for (int t = 0; t < T; t++) acc[t] = 0.f;
#pragma unroll 2
  for (int g = 0; g < k; g += 512) {
    int4 raw = qm_ldg_na4(qr + g + lane * 16);
    const int8_t *q = (const int8_t *)&raw;
    float w[16];
#pragma unroll
    for (int j = 0; j < 4; j++) {
      float sc = __half2float(dr[(g >> 5) + 4 * j + (lane >> 3)]);
#pragma unroll
      for (int e = 0; e < 4; e++) w[4 * j + e] = (float)q[4 * j + e] * sc;
    }
#pragma unroll
    for (int t = 0; t < T; t++) {
      const float *xp = x + (size_t)t * ldx + g + lane * 4;
      float4 a = *(const float4 *)xp, b = *(const float4 *)(xp + 128), c = *(const float4 *)(xp + 256), e = *(const float4 *)(xp + 384);
      acc[t] += w[0] * a.x + w[1] * a.y + w[2] * a.z + w[3] * a.w + w[4] * b.x + w[5] * b.y + w[6] * b.z + w[7] * b.w +
                w[8] * c.x + w[9] * c.y + w[10] * c.z + w[11] * c.w + w[12] * e.x + w[13] * e.y + w[14] * e.z + w[15] * e.w;
    }
  }
#pragma unroll
  for (int t = 0; t < T; t++) {
    float v = warp_sum(acc[t]);
    if (lane == 0) y[(size_t)t * rows + r] = v;
  }
}
#define QM_Q8(T)                                                                                                             \
  extern "C" __global__ void qm_q8_##T(const int8_t *qs, const __half *d, const float *x, float *y, int rows, int k, int ldx) { \
    pdl_entry();                                                                                                             \
    qm_q8_body<T>(qs, d, x, y, rows, k, ldx);                                                                                \
  }
QM_Q8(1)
QM_Q8(2)
QM_Q8(3)
QM_Q8(4)
QM_Q8(5)
QM_Q8(6)
QM_Q8(7)
QM_Q8(8)

// Rows k < 320: lo[k] = silu((w_down[k] . xn) / 4); rows 320..323 (with an injection): inj[k - 320] = w_inj[k - 320] . xn.
// BF16 weights [rows][10240]. Grid (320 or 324, T), block 256.
extern "C" __global__ void qm_hc_down(const float *xn, const __nv_bfloat16 *wd, const __nv_bfloat16 *wi, float *lo, float *inj) {
  pdl_entry();
  __shared__ float sh[32];
  int k = blockIdx.x, t = blockIdx.y;
  const __nv_bfloat16 *row = k < QM_LR ? wd + (size_t)k * QM_HCD : wi + (size_t)(k - QM_LR) * QM_HCD;
  const float *x = xn + (size_t)t * QM_HCD;
  float acc = 0.f;
  for (int i = threadIdx.x * 8; i < QM_HCD; i += 256 * 8) {
    uint4 raw = *(const uint4 *)(row + i);
    const __nv_bfloat16 *hv = (const __nv_bfloat16 *)&raw;
    float4 a = *(const float4 *)(x + i), b = *(const float4 *)(x + i + 4);
    acc += __bfloat162float(hv[0]) * a.x + __bfloat162float(hv[1]) * a.y + __bfloat162float(hv[2]) * a.z + __bfloat162float(hv[3]) * a.w +
           __bfloat162float(hv[4]) * b.x + __bfloat162float(hv[5]) * b.y + __bfloat162float(hv[6]) * b.z + __bfloat162float(hv[7]) * b.w;
  }
  acc = block_sum(acc, sh);
  if (threadIdx.x == 0) {
    if (k < QM_LR) lo[t * QM_LR + k] = qm_silu(acc * 0.25f);
    else inj[t * 4 + k - QM_LR] = acc;
  }
}

// mixed[d] = 1/4 sum_c xn[c][d] * sigmoid(w_up[c * 2560 + d] . lo), w_up BF16 [10240][320]. Grid (320, T), block 256
// (a warp per d).
extern "C" __global__ void qm_hc_up(const float *lo, const __nv_bfloat16 *wu, const float *xn, float *mixed) {
  pdl_entry();
  int lane = threadIdx.x & 31, d = blockIdx.x * 8 + (threadIdx.x >> 5), t = blockIdx.y;
  const float2 *l2 = (const float2 *)(lo + t * QM_LR);
  float2 lv[5];
#pragma unroll
  for (int j = 0; j < 5; j++) lv[j] = l2[lane + 32 * j];
  float m = 0.f;
#pragma unroll
  for (int c = 0; c < 4; c++) {
    const __nv_bfloat162 *row = (const __nv_bfloat162 *)(wu + (size_t)(c * QM_N + d) * QM_LR);
    float acc = 0.f;
#pragma unroll
    for (int j = 0; j < 5; j++) {
      float2 w = __bfloat1622float2(row[lane + 32 * j]);
      acc += w.x * lv[j].x + w.y * lv[j].y;
    }
    acc = warp_sum(acc);
    m += xn[(size_t)t * QM_HCD + c * QM_N + d] * qm_sigmoid(acc);
  }
  if (lane == 0) mixed[(size_t)t * QM_N + d] = m * 0.25f;
}

// ---------------------------------------------------------------- attention
// NeoX rope on dims 0..63 of a 256-wide head held in shared memory `x` (thread d < 64 returns its rotated value) at cell
// `cell`: rotary position `cell`, or with `mtab` (the request's M-RoPE table, device int32 [cells][3]; qwen::image)
// pair i's position mtab[cell * 3 + i % 3] (interleaved M-RoPE, sections 11 / 11 / 10)
__device__ __forceinline__ float qm_rope(const float *x, int d, int cell, float theta, const int *mtab) {
  int i = d & 31;
  const int pos = mtab ? __ldg(mtab + (size_t)cell * 3 + i % 3) : cell;
  float ang = (float)pos * powf(theta, -(float)i / 32.f), sn, cs;
  sincosf(ang, &sn, &cs);
  float x0 = x[i], x1 = x[i + 32];
  return d < 32 ? x0 * cs - x1 * sn : x0 * sn + x1 * cs;
}

// kv [T][1024] = [k (2 x 256) | v (2 x 256)]: per kv head k = rope(rmsnorm(k) * k_norm), then (f16) K into ring slot
// s = (cellp[0] + t) % W as kc[s][kv head][256] and V transposed as vt[kv head][256][W]. Grid (2, T), block 256.
extern "C" __global__ void qm_kv_store(const float *kv, const float *knorm, const int *cellp, __half *kc, __half *vt, int W,
                                       float eps, float theta, const int *mtab) {
  pdl_entry();
  __shared__ float sh[32];
  __shared__ float kx[QM_HD];
  int h = blockIdx.x, t = blockIdx.y, d = threadIdx.x;
  int cell = cellp[0] + t, slot = cell % W;
  float x = kv[(size_t)t * 1024 + h * QM_HD + d];
  float ss = block_sum(x * x, sh);
  x = x * rsqrtf(ss / QM_HD + eps) * knorm[d];
  kx[d] = x;
  __syncthreads();
  if (d < 64) x = qm_rope(kx, d, cell, theta, mtab);
  kc[((size_t)slot * 2 + h) * QM_HD + d] = __float2half(x);
  vt[((size_t)h * QM_HD + d) * W + slot] = __float2half(kv[(size_t)t * 1024 + 512 + h * QM_HD + d]);
}

// qcur[h] = rope(rmsnorm(q_h) * q_norm) / 16 (the softmax scale), q_h = qfull[h * 512 .. + 256]. Grid 24, block 256.
extern "C" __global__ void qm_q_prep(const float *qfull, const float *qnorm, const int *ctl, float *qcur, float eps, float theta,
                                     const int *mtab) {
  pdl_entry();
  __shared__ float sh[32];
  __shared__ float qx[QM_HD];
  int h = blockIdx.x, d = threadIdx.x;
  float x = qfull[h * 512 + d];
  float ss = block_sum(x * x, sh);
  x = x * rsqrtf(ss / QM_HD + eps) * qnorm[d];
  qx[d] = x;
  __syncthreads();
  if (d < 64) x = qm_rope(qx, d, ctl[0], theta, mtab);
  qcur[h * QM_HD + d] = x * 0.0625f;
}

// The drafting row (cell ctl[0]) sees ring slots [0, n): the cells [cell + 1 - n, cell] with n = min(cell + 1, W) (attention
// is order-free once K is roped). Chunks of a multiple of 16 slots over at most QM_NB blocks.
__device__ __forceinline__ void qm_span(const int *ctl, int W, int &n, int &chunk) {
  n = min(ctl[0] + 1, W);
  chunk = max(32, ((n + QM_NB - 1) / QM_NB + 15) & ~15);
}

__device__ __forceinline__ void qm_mma(float *c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Partial attention of one kv head's G query heads (12 for Qwen3.8, 8 for Qwen4-35B; padded to 16 mma rows) over one
// chunk of slots, on tensor cores (f16 inputs, f32 accumulation). Grid (QM_NB, 2), block 256.
template <int G>
__device__ __forceinline__ void qm_attn_part_body(const float *q, const __half *kc, const __half *vt, const int *ctl, int W, float *pacc,
                                                  float *pml) {
  __shared__ __align__(16) __half qs[16][QM_HD + 8];
  __shared__ __align__(16) float sp[16][QM_CH + 4];
  __shared__ __align__(16) __half ps[16][QM_CH + 8];
  int b = blockIdx.x, kvh = blockIdx.y, lane = threadIdx.x & 31, wid = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
  int n, chunk;
  qm_span(ctl, W, n, chunk);
  int c0 = b * chunk;
  if (c0 >= n) return;
  int nc = min(chunk, n - c0), nc16 = (nc + 15) & ~15;
  for (int i = threadIdx.x; i < 16 * QM_HD; i += 256) {
    int h = i / QM_HD, d = i % QM_HD;
    qs[h][d] = __float2half(h < G ? q[(kvh * G + h) * QM_HD + d] : 0.f);
  }
  __syncthreads();
  for (int nt = wid; nt * 8 < nc; nt += 8) {
    int j = nt * 8 + g;
    const uint32_t *kr = (const uint32_t *)(kc + ((size_t)(c0 + min(j, nc - 1)) * 2 + kvh) * QM_HD);
    uint32_t bb[16][2];
#pragma unroll
    for (int s = 0; s < 16; s++) {
      bb[s][0] = __ldg(kr + 8 * s + t);
      bb[s][1] = __ldg(kr + 8 * s + 4 + t);
    }
    float c[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int s = 0; s < 16; s++)
      qm_mma(c, *(const uint32_t *)&qs[g][16 * s + 2 * t], *(const uint32_t *)&qs[g + 8][16 * s + 2 * t],
             *(const uint32_t *)&qs[g][16 * s + 8 + 2 * t], *(const uint32_t *)&qs[g + 8][16 * s + 8 + 2 * t], bb[s][0], bb[s][1]);
    int col = nt * 8 + 2 * t;
    sp[g][col] = c[0];
    sp[g][col + 1] = c[1];
    sp[g + 8][col] = c[2];
    sp[g + 8][col + 1] = c[3];
  }
  __syncthreads();
  for (int h = wid; h < 16; h += 8) {
    if (h >= G) {
      for (int j = lane; j < nc16; j += 32) ps[h][j] = __float2half(0.f);
      continue;
    }
    float m = -INFINITY;
    for (int j = lane; j < nc; j += 32) m = fmaxf(m, sp[h][j]);
    m = warp_max(m);
    float s = 0.f;
    for (int j = lane; j < nc16; j += 32) {
      float p = j < nc ? expf(sp[h][j] - m) : 0.f;
      __half ph = __float2half(p);
      ps[h][j] = ph;
      s += __half2float(ph);
    }
    s = warp_sum(s);
    if (lane == 0) {
      pml[((kvh * QM_NB + b) * G + h) * 2] = m;
      pml[((kvh * QM_NB + b) * G + h) * 2 + 1] = s;
    }
  }
  __syncthreads();
  float o[4][4];
#pragma unroll
  for (int i = 0; i < 4; i++) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
  const __half *vb = vt + (size_t)kvh * QM_HD * W + c0;
#pragma unroll 2
  for (int ks = 0; ks < nc16; ks += 16) {
    uint32_t a0 = *(const uint32_t *)&ps[g][ks + 2 * t], a1 = *(const uint32_t *)&ps[g + 8][ks + 2 * t];
    uint32_t a2 = *(const uint32_t *)&ps[g][ks + 8 + 2 * t], a3 = *(const uint32_t *)&ps[g + 8][ks + 8 + 2 * t];
    uint32_t bv[4][2];
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const __half *vr = vb + (size_t)((wid * 4 + i) * 8 + g) * W + ks;
      bv[i][0] = __ldg((const uint32_t *)(vr + 2 * t));
      bv[i][1] = __ldg((const uint32_t *)(vr + 8 + 2 * t));
    }
#pragma unroll
    for (int i = 0; i < 4; i++) qm_mma(o[i], a0, a1, a2, a3, bv[i][0], bv[i][1]);
  }
  float *pa = pacc + (size_t)(kvh * QM_NB + b) * G * QM_HD;
#pragma unroll
  for (int i = 0; i < 4; i++) {
    int d = (wid * 4 + i) * 8 + 2 * t;
    *(float2 *)&pa[g * QM_HD + d] = make_float2(o[i][0], o[i][1]);
    if (g + 8 < G) *(float2 *)&pa[(g + 8) * QM_HD + d] = make_float2(o[i][2], o[i][3]);
  }
}
extern "C" __global__ void qm_attn_part(const float *q, const __half *kc, const __half *vt, const int *ctl, int W, float *pacc, float *pml) {
  pdl_entry();
  qm_attn_part_body<QM_G>(q, kc, vt, ctl, W, pacc, pml);
}
extern "C" __global__ void qm_attn_part_g8(const float *q, const __half *kc, const __half *vt, const int *ctl, int W, float *pacc, float *pml) {
  pdl_entry();
  qm_attn_part_body<8>(q, kc, vt, ctl, W, pacc, pml);
}

// out[h][d] = (merged softmax attention) * sigmoid(gate), gate = qfull[h * 512 + 256 + d]. Grid (NH, 4), block 64.
template <int G>
__device__ __forceinline__ void qm_attn_merge_body(const float *pacc, const float *pml, const float *qfull, const int *ctl, int W, float *out) {
  __shared__ float f[QM_NB];
  __shared__ float L;
  int h = blockIdx.x, kvh = h / G, hh = h % G, d = blockIdx.y * 64 + threadIdx.x;
  int n, chunk;
  qm_span(ctl, W, n, chunk);
  int nb = (n + chunk - 1) / chunk;
  if (threadIdx.x < 32) {
    float M = -INFINITY;
    for (int b = threadIdx.x; b < nb; b += 32) M = fmaxf(M, pml[((kvh * QM_NB + b) * G + hh) * 2]);
    M = warp_max(M);
    float l = 0.f;
    for (int b = threadIdx.x; b < nb; b += 32) {
      int i = (kvh * QM_NB + b) * G + hh;
      float e = expf(pml[i * 2] - M);
      f[b] = e;
      l += pml[i * 2 + 1] * e;
    }
    l = warp_sum(l);
    if (threadIdx.x == 0) L = l;
  }
  __syncthreads();
  float acc = 0.f;
#pragma unroll 8
  for (int b = 0; b < nb; b++) acc += pacc[((size_t)(kvh * QM_NB + b) * G + hh) * QM_HD + d] * f[b];
  out[h * QM_HD + d] = acc / L * qm_sigmoid(qfull[h * 512 + 256 + d]);
}
extern "C" __global__ void qm_attn_merge(const float *pacc, const float *pml, const float *qfull, const int *ctl, int W, float *out) {
  pdl_entry();
  qm_attn_merge_body<QM_G>(pacc, pml, qfull, ctl, W, out);
}
extern "C" __global__ void qm_attn_merge_g8(const float *pacc, const float *pml, const float *qfull, const int *ctl, int W, float *out) {
  pdl_entry();
  qm_attn_merge_body<8>(pacc, pml, qfull, ctl, W, out);
}

// ---------------------------------------------------------------- MoE
// One warp: softmax over the 512 router logits, top 10 (ties to the lower id), weights p / max(sum of the 10 p, 2^-14);
// sg = sigmoid(logits[512]) (the shared expert's gate). Block 32.
extern "C" __global__ void qm_route(const float *logits, int *ids, float *w, float *sg) {
  pdl_entry();
  int lane = threadIdx.x;
  float v[16];
  float m = -INFINITY;
#pragma unroll
  for (int i = 0; i < 16; i++) {
    float x = logits[lane + 32 * i];
    v[i] = isfinite(x) ? x : -INFINITY;
    m = fmaxf(m, v[i]);
  }
  m = warp_max(m);
  float s = 0.f;
#pragma unroll
  for (int i = 0; i < 16; i++) s += (isfinite(v[i]) && isfinite(m)) ? expf(v[i] - m) : 0.f;
  s = warp_sum(s);
  unsigned taken = 0;
  float pk[10];
  int ik[10];
  float ps = 0.f;
  for (int k = 0; k < 10; k++) {
    float bv = -INFINITY;
    int bi = 1 << 30;
#pragma unroll
    for (int i = 0; i < 16; i++)
      if (!(taken >> i & 1) && v[i] > bv) {
        bv = v[i];
        bi = lane + 32 * i;
      }
#pragma unroll
    for (int o = 16; o; o >>= 1) {
      float ov = __shfl_xor_sync(0xffffffff, bv, o);
      int oi = __shfl_xor_sync(0xffffffff, bi, o);
      if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
      }
    }
    if (bi >= 512) {
      bi = k;
      bv = -INFINITY;
    }
    if ((bi & 31) == lane) taken |= 1u << (bi >> 5);
    ik[k] = bi;
    float p = (isfinite(bv) && isfinite(m) && isfinite(s) && s > 0.f) ? expf(bv - m) / s : 0.f;
    if (!isfinite(p)) p = 0.f;
    pk[k] = p;
    ps += p;
  }
  ps = fmaxf(ps, 6.103515625e-5f);
  if (lane < 10) {
    float p = 0.f;
    int id = 0;
#pragma unroll
    for (int k = 0; k < 10; k++)
      if (k == lane) {
        p = pk[k];
        id = ik[k];
      }
    ids[lane] = id;
    w[lane] = p / ps;
  }
  if (lane == 0) {
    float sgv = logits[512];
    sg[0] = isnan(sgv) ? 0.f : qm_sigmoid(sgv);
  }
}

// sum_j (code_j - 1) x[j] over the 16 2-bit codes of `q` (element j at bits 2j), given sx = sum_j x[j]
__device__ __forceinline__ float qm_q2_dot16(uint32_t q, const float *x, float sx) {
  float s = 0.f;
#pragma unroll
  for (int j = 0; j < 16; j++) s += (float)((q >> (2 * j)) & 3) * x[j];
  return s - sx;
}
__device__ __forceinline__ float qm_i8_dot16(int4 raw, const float *x) {
  const int8_t *q = (const int8_t *)&raw;
  float s = 0.f;
#pragma unroll
  for (int j = 0; j < 16; j++) s += (float)q[j] * x[j];
  return s;
}

// h[y][r] = silu(gate_r . x) * (up_r . x) for the 10 routed experts y = 0..9 (Q2_0 blob: gate/up rows interleaved, row
// 2r = gate r, 2r + 1 = up r, 160 quarter-blocks of 16 codes per row) and the shared expert y = 10 (repacked Q8_0
// [640][2560] gate and up). A warp takes 4 r (8 rows); lane l the 16-column pieces l + 32 i (i < 5), x held in
// registers. Grid (40, 11), block 128.
extern "C" __global__ void qm_moe_gu(const uint8_t *experts, const int *ids, const int8_t *sg_q, const __half *sg_d,
                                     const int8_t *su_q, const __half *su_d, const float *x, float *h) {
  pdl_entry();
  int y = blockIdx.y, lane = threadIdx.x & 31, r0 = (blockIdx.x * 4 + (threadIdx.x >> 5)) * 4;
  float xr[5][16], sx[5];
#pragma unroll
  for (int i = 0; i < 5; i++) {
    const float4 *xp = (const float4 *)(x + (lane + 32 * i) * 16);
    sx[i] = 0.f;
#pragma unroll
    for (int j = 0; j < 4; j++) {
      float4 v = xp[j];
      xr[i][4 * j] = v.x;
      xr[i][4 * j + 1] = v.y;
      xr[i][4 * j + 2] = v.z;
      xr[i][4 * j + 3] = v.w;
      sx[i] += v.x + v.y + v.z + v.w;
    }
  }
  float acc[8];
#pragma unroll
  for (int q = 0; q < 8; q++) acc[q] = 0.f;
  if (y < 10) {
    const uint8_t *blob = experts + (size_t)ids[y] * QM_BLOB;
    const uint32_t *codes = (const uint32_t *)(blob + (size_t)(2 * r0) * 640);
    const __half *sc = (const __half *)(blob + QM_GU_SC) + (size_t)(2 * r0) * 40;
    uint32_t cq[8][5];
#pragma unroll
    for (int q = 0; q < 8; q++)
#pragma unroll
      for (int i = 0; i < 5; i++) cq[q][i] = __ldg(codes + q * 160 + lane + 32 * i);
#pragma unroll
    for (int q = 0; q < 8; q++)
#pragma unroll
      for (int i = 0; i < 5; i++) acc[q] += __half2float(sc[q * 40 + (lane + 32 * i) / 4]) * qm_q2_dot16(cq[q][i], xr[i], sx[i]);
  } else {
#pragma unroll
    for (int q = 0; q < 8; q++) {
      int r = r0 + (q >> 1);
      const int8_t *qs = (q & 1 ? su_q : sg_q) + (size_t)r * QM_N;
      const __half *d = (q & 1 ? su_d : sg_d) + (size_t)r * 80;
#pragma unroll
      for (int i = 0; i < 5; i++) {
        int c = lane + 32 * i;
        acc[q] += __half2float(d[c / 2]) * qm_i8_dot16(qm_ldg_na4(qs + c * 16), xr[i]);
      }
    }
  }
#pragma unroll
  for (int q = 0; q < 8; q += 2) {
    float g = warp_sum(acc[q]), u = warp_sum(acc[q + 1]);
    if (lane == 0) h[y * QM_FF + r0 + q / 2] = qm_silu(g) * u;
  }
}

// y[d] = sum_k w[k] (down_{ids[k]}[d] . h[k]) + sg * (shared_down[d] . h[10]). Q2_0 down rows (40 quarter-blocks),
// repacked Q8_0 shared down [2560][640]; h in shared memory. A warp per 2 rows. Grid 160, block 256.
extern "C" __global__ void qm_moe_down(const uint8_t *experts, const int *ids, const float *w, const float *sg,
                                       const int8_t *sd_q, const __half *sd_d, const float *h, float *y) {
  pdl_entry();
  __shared__ __align__(16) float hs[11 * QM_FF];
  __shared__ float sxs[11 * 40];
  __shared__ float ws[11];
  __shared__ const uint8_t *bl[10];
  for (int i = threadIdx.x; i < 11 * QM_FF; i += 256) hs[i] = h[i];
  if (threadIdx.x < 10) {
    ws[threadIdx.x] = w[threadIdx.x];
    bl[threadIdx.x] = experts + (size_t)ids[threadIdx.x] * QM_BLOB;
  }
  if (threadIdx.x == 10) ws[10] = sg[0];
  __syncthreads();
  for (int i = threadIdx.x; i < 11 * 40; i += 256) {
    float s = 0.f;
#pragma unroll
    for (int j = 0; j < 16; j++) s += hs[i * 16 + j];
    sxs[i] = s;
  }
  __syncthreads();
  int lane = threadIdx.x & 31, d0 = (blockIdx.x * 8 + (threadIdx.x >> 5)) * 2;
#pragma unroll
  for (int q = 0; q < 2; q++) {
    int d = d0 + q;
    float acc = 0.f;
#pragma unroll 4
    for (int i = lane; i < 400; i += 32) {
      int k = i / 40, c = i % 40;
      const uint8_t *b = bl[k];
      uint32_t code = __ldg((const uint32_t *)(b + QM_DN_Q + (size_t)d * 160) + c);
      float sc = __half2float(((const __half *)(b + QM_DN_SC))[d * 10 + c / 4]);
      acc += ws[k] * sc * qm_q2_dot16(code, &hs[k * QM_FF + c * 16], sxs[k * 40 + c]);
    }
    for (int c = lane; c < 40; c += 32)
      acc += ws[10] * __half2float(sd_d[d * 20 + c / 2]) * qm_i8_dot16(qm_ldg_na4(sd_q + (size_t)d * QM_FF + c * 16), &hs[10 * QM_FF + c * 16]);
    acc = warp_sum(acc);
    if (lane == 0) y[d] = acc;
  }
}

// ---------------------------------------------------------------- the pick
// Greedy over the nv draft-vocabulary logits (ties to the lower index): p = 1 / sum exp(l - max). QM_PB blocks write
// (max, lowest index at the max, sum exp(l - block max)); the last block to finish merges, writes ctl[2] = index,
// out[2j + 1] = p's bits then out[2j] = vocab[index] (the host polls out[2j], mapped memory), j = ctl[3], advances the
// cell (ctl[0]) and j, and resets the arrival counter ctl[4]. Grid QM_PB, block 256.
extern "C" __global__ void qm_pick(const float *logits, int nv, const int *vocab, int *ctl, float *part, int *out) {
  pdl_entry();
  __shared__ float sv[8];
  __shared__ int si[8];
  __shared__ float sh[32];
  __shared__ int last;
  int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
  int per = (nv + QM_PB - 1) / QM_PB, i0 = blockIdx.x * per, i1 = min(nv, i0 + per);
  float bv = -INFINITY;
  int bi = 1 << 30;
  for (int i = i0 + threadIdx.x; i < i1; i += 256) {
    float v = logits[i];
    if (v > bv) {
      bv = v;
      bi = i;
    }
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) {
    float ov = __shfl_xor_sync(0xffffffff, bv, o);
    int oi = __shfl_xor_sync(0xffffffff, bi, o);
    if (ov > bv || (ov == bv && oi < bi)) {
      bv = ov;
      bi = oi;
    }
  }
  if (lane == 0) {
    sv[wid] = bv;
    si[wid] = bi;
  }
  __syncthreads();
  bv = sv[0];
  bi = si[0];
  for (int w = 1; w < 8; w++)
    if (sv[w] > bv || (sv[w] == bv && si[w] < bi)) {
      bv = sv[w];
      bi = si[w];
    }
  float s = 0.f;
  for (int i = i0 + threadIdx.x; i < i1; i += 256) s += expf(logits[i] - bv);
  s = block_sum(s, sh);
  if (threadIdx.x == 0) {
    part[blockIdx.x * 3] = bv;
    part[blockIdx.x * 3 + 1] = __int_as_float(bi);
    part[blockIdx.x * 3 + 2] = s;
    __threadfence();
    last = atomicAdd(&ctl[4], 1) == QM_PB - 1;
  }
  __syncthreads();
  if (!last || wid) return;
  __threadfence();
  float m = -INFINITY;
  int idx = 1 << 30;
  for (int b = lane; b < QM_PB; b += 32) {
    float v = ((volatile float *)part)[b * 3];
    int ii = __float_as_int(((volatile float *)part)[b * 3 + 1]);
    if (v > m || (v == m && ii < idx)) {
      m = v;
      idx = ii;
    }
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) {
    float ov = __shfl_xor_sync(0xffffffff, m, o);
    int oi = __shfl_xor_sync(0xffffffff, idx, o);
    if (ov > m || (ov == m && oi < idx)) {
      m = ov;
      idx = oi;
    }
  }
  float tot = 0.f;
  for (int b = lane; b < QM_PB; b += 32) {
    float v = ((volatile float *)part)[b * 3];
    if (v > -INFINITY) tot += ((volatile float *)part)[b * 3 + 2] * expf(v - m);
  }
  tot = warp_sum(tot);
  if (lane == 0) {
    int j = ctl[3];
    ctl[2] = idx;
    ctl[0] += 1;
    ctl[3] = j + 1;
    ctl[4] = 0;
    volatile int *vo = out;
    vo[2 * j + 1] = __float_as_int(1.f / tot);
    __threadfence_system();
    vo[2 * j] = vocab[idx];
  }
}

// [qwen4exp-spec4] Presence + frequency penalty on the drafter's logits (draft-vocabulary indices) for draft j = ctl[3],
// as the target row that verifies it (Picker::presence): the distinct indices among the last n of the reply's tokens
// (hist[0] = count, then indices, -1 off the vocabulary) followed by the round's drafts 0 .. j - 1 (dr) lose
// pp + fp * count (when fp == 0.f, exact pp). flag: an int per index, zero between calls. Block 256.
extern "C" __global__ void qm_presence(float *logits, const int *hist, const int *dr, const int *ctl, int n, float pp, float fp, int *flag) {
  pdl_entry();
  const int nb = hist[0], j = ctl[3], tot = nb + j, from = max(0, tot - n);
  if (fp == 0.f) {
    for (int i = from + (int)threadIdx.x; i < tot; i += blockDim.x) {
      const int t = i < nb ? hist[1 + i] : dr[i - nb];
      if (t >= 0 && atomicExch(flag + t, 1) == 0) logits[t] -= pp;
    }
    __syncthreads();
    for (int i = from + (int)threadIdx.x; i < tot; i += blockDim.x) {
      const int t = i < nb ? hist[1 + i] : dr[i - nb];
      if (t >= 0) flag[t] = 0;
    }
  } else {
    for (int i = from + (int)threadIdx.x; i < tot; i += blockDim.x) {
      const int t = i < nb ? hist[1 + i] : dr[i - nb];
      if (t >= 0) atomicAdd(flag + t, 1);
    }
    __syncthreads();
    for (int i = from + (int)threadIdx.x; i < tot; i += blockDim.x) {
      const int t = i < nb ? hist[1 + i] : dr[i - nb];
      if (t >= 0) {
        int c = atomicExch(flag + t, 0);
        if (c > 0) logits[t] -= pp + fp * (float)c;
      }
    }
  }
}

// The sampled (coupled) draft's bookkeeping after qs_sample picked subset index sel[0] with probability prob[0]: the same
// writes as qm_pick's merge (ctl[2] = index, out[2j + 1] = p, out[2j] = vocab[index], cell and j advanced), and the
// index into dr[j] (qm_presence's drafts so far). Block 1.
extern "C" __global__ void qm_pick_commit(const int *sel, const float *prob, const int *vocab, int *ctl, int *out, int *dr) {
  pdl_entry();
  int j = ctl[3], idx = sel[0];
  dr[j] = idx;
  ctl[2] = idx;
  ctl[0] += 1;
  ctl[3] = j + 1;
  volatile int *vo = out;
  vo[2 * j + 1] = __float_as_int(prob[0]);
  __threadfence_system();
  vo[2 * j] = vocab[idx];
}

// ---------------------------------------------------------------- Qwen4-35B-A3B embedded MTP (blk.40) kernels
// N = 2048, HCD = 8192, LR = 256, NH = 16 (G = 8), FF = 512, NE = 256, TOPK = 8, Q8_0 routed+shared experts & embeddings.
#define Q4M_N 2048
#define Q4M_HCD 8192
#define Q4M_LR 256
#define Q4M_FF 512

// out[2048] = row ctl[2] of the draft-vocabulary embedding table (Q8_0 rows: 64 * 34 = 2176 B/row). Grid 8, block 256.
extern "C" __global__ void qm_emb_q8_q4(const uint8_t *table, const int *ctl, float *out) {
  pdl_entry();
  int e = blockIdx.x * 256 + threadIdx.x;
  const uint8_t *b = table + (size_t)ctl[2] * 2176 + (e >> 5) * 34;
  out[e] = ld_h(b) * (float)(int8_t)b[2 + (e & 31)];
}

// out[2048] = row ctl[2] of Q6_K embedding table (8 * 210 = 1680 B/row). Grid 8, block 256.
extern "C" __global__ void qm_emb_q6_q4(const uint8_t *table, const int *ctl, float *out) {
  pdl_entry();
  int e = blockIdx.x * 256 + threadIdx.x;
  out[e] = qm_q6k_at(table + (size_t)ctl[2] * 1680, e);
}

// R[t][i] += e[t][i % 2048]. Grid (32, T), block 256.
extern "C" __global__ void qm_add_bcast_q4(float *R, const float *e) {
  pdl_entry();
  int t = blockIdx.y, i = blockIdx.x * 256 + threadIdx.x;
  R[(size_t)t * Q4M_HCD + i] += e[(size_t)t * Q4M_N + (i & (Q4M_N - 1))];
}

// Per-stream input norms of Qwen4-35B MTP (qwen4exp.cpp:329,642):
// blockIdx.x == 0: en = rmsnorm_2048(emb) * w_e; blockIdx.x == 1..4: hn[c] = rmsnorm_2048(rin[c]) * w_h[c]. Grid (5, T), block 1024.
extern "C" __global__ void qm_in_norm_q4(const float *emb, const float *we, float *en, const float *rin, const float *wh, float *hn, float eps) {
  pdl_entry();
  __shared__ float sh[32];
  int k = blockIdx.x, t = blockIdx.y;
  const float *x = k == 0 ? emb + (size_t)t * Q4M_N : rin + (size_t)t * Q4M_HCD + (k - 1) * Q4M_N;
  const float *w = k == 0 ? we : wh + (k - 1) * Q4M_N;
  float *o = k == 0 ? en + (size_t)t * Q4M_N : hn + (size_t)t * Q4M_HCD + (k - 1) * Q4M_N;
  float v0 = x[threadIdx.x], v1 = x[threadIdx.x + 1024];
  float ss = block_sum(v0 * v0 + v1 * v1, sh);
  float rs = rsqrtf(ss / Q4M_N + eps);
  o[threadIdx.x] = v0 * rs * w[threadIdx.x];
  o[threadIdx.x + 1024] = v1 * rs * w[threadIdx.x + 1024];
}

// Hyper-connection norm + optional writeback for N = 2048. Grid (4, T), block 1024.
extern "C" __global__ void qm_hc_norm_q4(float *R, const float *bo, const float *inj_prev, int apply, const float *w, float *xn, float eps) {
  pdl_entry();
  __shared__ float sh[32];
  int c = blockIdx.x, t = blockIdx.y;
  float *r = R + (size_t)t * Q4M_HCD + c * Q4M_N;
  float *o = xn + (size_t)t * Q4M_HCD + c * Q4M_N;
  const float *b = bo + (size_t)t * Q4M_N;
  float sc = apply ? 2.f * qm_sigmoid(inj_prev[t * 4 + c] * 0.25f) : 0.f;
  float v0 = r[threadIdx.x], v1 = r[threadIdx.x + 1024];
  if (apply) {
    v0 += b[threadIdx.x] * sc;
    v1 += b[threadIdx.x + 1024] * sc;
    r[threadIdx.x] = v0;
    r[threadIdx.x + 1024] = v1;
  }
  float ss = block_sum(v0 * v0 + v1 * v1, sh);
  float rs = rsqrtf(ss / Q4M_N + eps);
  o[threadIdx.x] = v0 * rs * w[c * Q4M_N + threadIdx.x];
  o[threadIdx.x + 1024] = v1 * rs * w[c * Q4M_N + threadIdx.x + 1024];
}

// HC down + optional inject for LR = 256, HCD = 8192. Grid (256 or 260, T), block 256.
extern "C" __global__ void qm_hc_down_q4(const float *xn, const __nv_bfloat16 *wd, const __nv_bfloat16 *wi, float *lo, float *inj) {
  pdl_entry();
  __shared__ float sh[32];
  int k = blockIdx.x, t = blockIdx.y;
  const __nv_bfloat16 *row = k < Q4M_LR ? wd + (size_t)k * Q4M_HCD : wi + (size_t)(k - Q4M_LR) * Q4M_HCD;
  const float *x = xn + (size_t)t * Q4M_HCD;
  float acc = 0.f;
  for (int i = threadIdx.x * 8; i < Q4M_HCD; i += 256 * 8) {
    uint4 raw = *(const uint4 *)(row + i);
    const __nv_bfloat16 *hv = (const __nv_bfloat16 *)&raw;
    float4 a = *(const float4 *)(x + i), b = *(const float4 *)(x + i + 4);
    acc += __bfloat162float(hv[0]) * a.x + __bfloat162float(hv[1]) * a.y + __bfloat162float(hv[2]) * a.z + __bfloat162float(hv[3]) * a.w +
           __bfloat162float(hv[4]) * b.x + __bfloat162float(hv[5]) * b.y + __bfloat162float(hv[6]) * b.z + __bfloat162float(hv[7]) * b.w;
  }
  acc = block_sum(acc, sh);
  if (threadIdx.x == 0) {
    if (k < Q4M_LR) lo[t * Q4M_LR + k] = qm_silu(acc * 0.25f);
    else inj[t * 4 + k - Q4M_LR] = acc;
  }
}

// HC up for N = 2048, LR = 256, HCD = 8192. Grid (256, T), block 256 (a warp per d).
extern "C" __global__ void qm_hc_up_q4(const float *lo, const __nv_bfloat16 *wu, const float *xn, float *mixed) {
  pdl_entry();
  int lane = threadIdx.x & 31, d = blockIdx.x * 8 + (threadIdx.x >> 5), t = blockIdx.y;
  const float2 *l2 = (const float2 *)(lo + t * Q4M_LR);
  float2 lv[4];
#pragma unroll
  for (int j = 0; j < 4; j++) lv[j] = l2[lane + 32 * j];
  float m = 0.f;
#pragma unroll
  for (int c = 0; c < 4; c++) {
    const __nv_bfloat162 *row = (const __nv_bfloat162 *)(wu + (size_t)(c * Q4M_N + d) * Q4M_LR);
    float acc = 0.f;
#pragma unroll
    for (int j = 0; j < 4; j++) {
      float2 w = __bfloat1622float2(row[lane + 32 * j]);
      acc += w.x * lv[j].x + w.y * lv[j].y;
    }
    acc = warp_sum(acc);
    m += xn[(size_t)t * Q4M_HCD + c * Q4M_N + d] * qm_sigmoid(acc);
  }
  if (lane == 0) mixed[(size_t)t * Q4M_N + d] = m * 0.25f;
}

// Softmax router over 256 experts, top-8 renormalized, sg = sigmoid(logits[256]). Block 32.
extern "C" __global__ void qm_route_256(const float *logits, int *ids, float *w, float *sg) {
  pdl_entry();
  int lane = threadIdx.x;
  float v[8];
  float m = -INFINITY;
#pragma unroll
  for (int i = 0; i < 8; i++) {
    float x = logits[lane + 32 * i];
    v[i] = isfinite(x) ? x : -INFINITY;
    m = fmaxf(m, v[i]);
  }
  m = warp_max(m);
  float s = 0.f;
#pragma unroll
  for (int i = 0; i < 8; i++) s += (isfinite(v[i]) && isfinite(m)) ? expf(v[i] - m) : 0.f;
  s = warp_sum(s);
  unsigned taken = 0;
  float pk[8];
  int ik[8];
  float ps = 0.f;
  for (int k = 0; k < 8; k++) {
    float bv = -INFINITY;
    int bi = 1 << 30;
#pragma unroll
    for (int i = 0; i < 8; i++)
      if (!(taken >> i & 1) && v[i] > bv) {
        bv = v[i];
        bi = lane + 32 * i;
      }
#pragma unroll
    for (int o = 16; o; o >>= 1) {
      float ov = __shfl_xor_sync(0xffffffff, bv, o);
      int oi = __shfl_xor_sync(0xffffffff, bi, o);
      if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
      }
    }
    if (bi >= 256) {
      bi = k;
      bv = -INFINITY;
    }
    if ((bi & 31) == lane) taken |= 1u << (bi >> 5);
    ik[k] = bi;
    float p = (isfinite(bv) && isfinite(m) && isfinite(s) && s > 0.f) ? expf(bv - m) / s : 0.f;
    if (!isfinite(p)) p = 0.f;
    pk[k] = p;
    ps += p;
  }
  ps = fmaxf(ps, 6.103515625e-5f);
  if (lane < 8) {
    float p = 0.f;
    int id = 0;
#pragma unroll
    for (int k = 0; k < 8; k++)
      if (k == lane) {
        p = pk[k];
        id = ik[k];
      }
    ids[lane] = id;
    w[lane] = p / ps;
  }
  if (lane == 0) {
    float sgv = logits[256];
    sg[0] = isnan(sgv) ? 0.f : qm_sigmoid(sgv);
  }
}

// Qwen4 blk.40 MoE gate/up: 8 routed Q8_0 experts (y = 0..7) + 1 shared Q8_0 expert (y = 8).
// N = 2048 (128 16-col pieces: 4 per lane), FF = 512. Grid (32, 9), block 128 (4 warps x 4 rows = 16 rows/block).
extern "C" __global__ void qm_moe_gu_q8_q4(const int8_t *eg_q, const __half *eg_d, const int8_t *eu_q, const __half *eu_d,
                                           const int *ids, const int8_t *sg_q, const __half *sg_d, const int8_t *su_q, const __half *su_d,
                                           const float *x, float *h) {
  pdl_entry();
  int y = blockIdx.y, lane = threadIdx.x & 31, r0 = (blockIdx.x * 4 + (threadIdx.x >> 5)) * 4;
  float xr[4][16];
#pragma unroll
  for (int i = 0; i < 4; i++) {
    const float4 *xp = (const float4 *)(x + (lane + 32 * i) * 16);
#pragma unroll
    for (int j = 0; j < 4; j++) {
      float4 v = xp[j];
      xr[i][4 * j] = v.x;
      xr[i][4 * j + 1] = v.y;
      xr[i][4 * j + 2] = v.z;
      xr[i][4 * j + 3] = v.w;
    }
  }
  const int8_t *gq = y < 8 ? eg_q + (size_t)ids[y] * Q4M_FF * Q4M_N : sg_q;
  const __half *gd = y < 8 ? eg_d + (size_t)ids[y] * Q4M_FF * (Q4M_N / 32) : sg_d;
  const int8_t *uq = y < 8 ? eu_q + (size_t)ids[y] * Q4M_FF * Q4M_N : su_q;
  const __half *ud = y < 8 ? eu_d + (size_t)ids[y] * Q4M_FF * (Q4M_N / 32) : su_d;
  float acc[8];
#pragma unroll
  for (int q = 0; q < 8; q++) acc[q] = 0.f;
#pragma unroll
  for (int q = 0; q < 8; q++) {
    int r = r0 + (q >> 1);
    const int8_t *qs = (q & 1 ? uq : gq) + (size_t)r * Q4M_N;
    const __half *d = (q & 1 ? ud : gd) + (size_t)r * (Q4M_N / 32);
#pragma unroll
    for (int i = 0; i < 4; i++) {
      int c = lane + 32 * i;
      acc[q] += __half2float(d[c >> 1]) * qm_i8_dot16(qm_ldg_na4(qs + c * 16), xr[i]);
    }
  }
#pragma unroll
  for (int q = 0; q < 8; q += 2) {
    float g = warp_sum(acc[q]), u = warp_sum(acc[q + 1]);
    if (lane == 0) h[y * Q4M_FF + r0 + (q >> 1)] = qm_silu(g) * u;
  }
}

// Qwen4 blk.40 MoE down: 8 routed Q8_0 experts + 1 shared Q8_0 expert.
// N = 2048, FF = 512 (32 16-col pieces = 1 per lane). Grid 128, block 256 (8 warps x 2 rows = 16 rows/block).
extern "C" __global__ void qm_moe_down_q8_q4(const int8_t *ed_q, const __half *ed_d, const int *ids, const float *w, const float *sg,
                                             const int8_t *sd_q, const __half *sd_d, const float *h, float *y) {
  pdl_entry();
  __shared__ __align__(16) float hs[9 * Q4M_FF];
  __shared__ float ws[9];
  __shared__ int id_s[8];
  for (int i = threadIdx.x; i < 9 * Q4M_FF; i += 256) hs[i] = h[i];
  if (threadIdx.x < 8) {
    ws[threadIdx.x] = w[threadIdx.x];
    id_s[threadIdx.x] = ids[threadIdx.x];
  }
  if (threadIdx.x == 8) ws[8] = sg[0];
  __syncthreads();
  int lane = threadIdx.x & 31, d0 = (blockIdx.x * 8 + (threadIdx.x >> 5)) * 2;
#pragma unroll
  for (int q = 0; q < 2; q++) {
    int d = d0 + q;
    float acc = 0.f;
#pragma unroll
    for (int k = 0; k < 8; k++) {
      const size_t row = (size_t)id_s[k] * Q4M_N + d;
      acc += ws[k] * __half2float(ed_d[row * (Q4M_FF / 32) + (lane >> 1)]) *
             qm_i8_dot16(qm_ldg_na4(ed_q + row * Q4M_FF + lane * 16), &hs[k * Q4M_FF + lane * 16]);
    }
    acc += ws[8] * __half2float(sd_d[(size_t)d * (Q4M_FF / 32) + (lane >> 1)]) *
           qm_i8_dot16(qm_ldg_na4(sd_q + (size_t)d * Q4M_FF + lane * 16), &hs[8 * Q4M_FF + lane * 16]);
    acc = warp_sum(acc);
    if (lane == 0) y[d] = acc;
  }
}
