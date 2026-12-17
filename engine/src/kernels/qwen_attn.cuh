// [qwen4exp] Qwen3.8-Flash-Next full-attention layers (3, 7, ..., 47) with the QSA sparse indexer (llama.cpp
// src/models/qwen4exp.cpp:488-859, llama-memory-hybrid-idx.cpp set_input_qsa). One sequence: cell = position.
// T tokens per call at positions pos0 .. pos0 + T - 1 (decode T = 1, prefill T = chunk); every kernel handles both.
//
// Geometry: 24 query heads, 2 KV heads (q head h -> kv head h / 12), head dim 256, NeoX rope on dims 0..63 (pairs i,
// i + 32, theta = pos * powf(powf(1e7, -2/64), i): ggml-cuda's rope_multi, which for text positions is plain NeoX),
// RMS norms eps 1e-6 (rsqrtf(mean + eps) * x, then * gamma: ggml-cuda's rms_norm + mul), scale 1/16.
// Indexer: 4 query heads x 128, one key head x 128, blocks of 4 cells; width 2051 = 2048 + 4 - 1 cells.
//
// Buffers (caller-owned; cap = cache capacity in cells, a multiple of 4; capb = cap / 4):
//   q      f32 [T][24][256]        normed + roped queries          gate f32 [T][24 * 256]  sigmoid(gate half of wq)
//   kc, vc f16 [2][cap][256]       K (normed + roped), V per kv head, cell-major (a cell's 256 dims contiguous); or with
//                                  the int8 KV variant (ks != null): int8 [2][cap][256] and ks, vs f32 [2][cap] row
//                                  scales (amax / 127, values rint(x / scale)): half the bytes
//   kraw   f16 [cap][128]          raw indexer keys (llama.cpp's f16 indexer cache)
//   kblk   f32 [128][capb]         pooled block keys after norm + rope, DIM-MAJOR (block b of dim d at d * capb + b)
//   iqo    f32 [T][4][128]         normed + roped indexer queries
//   score  f32 [T][lds]            block scores sum_h relu(q_h . k_b), blocks b < (pos + 1) / 4 of each token
//   idx    i32 [T][2051], nsel i32 [T]   the cells each token attends to, ascending
//   out    f32 [T][24 * 256]       attention output * sigmoid(gate) (the input of wo)
//
// Device positions (CUDA graphs): every kernel taking pos0 also takes a nullable `const int *dpos`; non-null means
// pos0 = *dpos, read on the device. qwen_idx_pool with dpos and grid 1 pools the block the token at *dpos completes
// (none unless (*dpos + 1) % 4 == 0). qwen_idx_score guards b < (pos + 1) / 4 itself, so its grid may be sized for a
// capacity bucket; qwen_attn splits nsel[t] (device) over its fixed nsplit.
//
// Call sequences. Decode (T = 1): qwen_qkv_prep, qwen_idx_prep, qwen_idx_pool (grid 1 when the token completes a
// block), qwen_idx_score(hist), qwen_idx_cand, qwen_idx_select(hist, cand), qwen_attn (nsplit ~32), qwen_attn_combine.
// Prefill (T > 1): qwen_qkv_prep, qwen_idx_prep, qwen_idx_pool (the blocks completed), then for each sub-chunk of at
// most S tokens qwen_idx_score + qwen_idx_select (hist = null) with score rows of lds >= (pos0 + T) / 4 blocks
// (S * lds * 4 bytes: S = 2048 at 262,144 cells is 512 MiB), then qwen_attn (nsplit 1). Selection of a token only
// reads its own score row, so the sub-chunks are independent; idx / nsel must hold the whole chunk (or attention
// also runs per sub-chunk).
//
// Selection (QSA, exact llama.cpp semantics, the ggml_top_k tie rule fixed to ascending cell index): a query at p sees
// cells 0..p. If p + 1 <= 2051 all of them (dense causal). Else the tail cells tc = (p + 1) % 4 (always in), then the
// top 2051 - tc cells of the complete blocks 0 .. (p + 1) / 4 - 1 by (block score desc, cell asc): whole blocks plus
// the first r = (2051 - tc) % 4 cells of the last block taken.

#pragma once

#define QA_D 256
#define QA_HQ 24
#define QA_HKV 2
#define QA_G 12
#define QI_D 128
#define QI_H 4
#define QSA_W 2051
#define QA_EPS 1e-6f

// sum over a block of blockDim.x <= 256 threads (multiple of 32); sh >= 8 floats
__device__ __forceinline__ float qa_bsum(float v, float *sh) {
  v = warp_sum(v);
  const int nw = blockDim.x >> 5;
  __syncthreads();
  if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = v;
  __syncthreads();
  float s = 0.f;
  for (int i = 0; i < nw; i++) s += sh[i];
  return s;
}

// NeoX rope of dims 0..63 of row (shared, already normed) at cell `cell`, for thread d; other dims pass through. The
// rotary position is the cell, or with `mtab` (the request's M-RoPE table, device int32 [cells][3]; qwen::image) pair
// i's mtab[cell * 3 + i % 3] (llama.cpp's interleaved M-RoPE, sections 11 / 11 / 10: an identity table rotates as none)
__device__ __forceinline__ float qa_rope(const float *row, int d, int cell, const int *mtab) {
  if (d >= 64) return row[d];
  const int i = d & 31;
  const int pos = mtab ? __ldg(mtab + (size_t)cell * 3 + i % 3) : cell;
  const float ts = powf(1e7f, -2.0f / 64.0f);
  const float th = (float)pos * powf(ts, (float)i);
  const float c = cosf(th), s = sinf(th), x0 = row[i], x1 = row[i + 32];
  return d < 32 ? x0 * c - x1 * s : x0 * s + x1 * c;
}

// block max of |v| over blockDim.x == 256 threads
__device__ __forceinline__ float qa_bmax(float v, float *sh) {
  v = warp_max(v);
  __syncthreads();
  if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = v;
  __syncthreads();
  float m = 0.f;
  for (int i = 0; i < 8; i++) m = fmaxf(m, sh[i]);
  return m;
}
// store row element d of kv head g, cell pos: f16, or int8 with the row's scale (ks != null; all 256 threads call)
__device__ __forceinline__ void qa_kv_store(void *c, float *ks, int g, int cap, int pos, int d, float y, float *sh) {
  const size_t o = ((size_t)g * cap + pos) * QA_D + d;
  if (!ks) {
    ((__half *)c)[o] = __float2half(y);
    return;
  }
  const float m = qa_bmax(fabsf(y), sh), sc = m / 127.f;
  ((int8_t *)c)[o] = (int8_t)(sc > 0.f ? rintf(y / sc) : 0.f);
  if (d == 0) ks[(size_t)g * cap + pos] = sc;
}

// ---------------------------------------------------------------- 1. q / gate / K / V
// qf [T][24][512] (per head q 256 | gate 256), k, v [T][512] (wq / wk / wv outputs); qnw, knw [256]. ks / vs null: f16
// cache (kc, vc __half); else the int8 cache (kc, vc int8_t) with row scales ks, vs.
// grid (28, T), block 256: x = 0..23 q heads (and gates), 24..25 K heads, 26..27 V heads.
template <int HQ>
__device__ __forceinline__ void qwen_qkv_prep_body(const float *qf, const float *kin, const float *vin, const float *qnw,
                                                   const float *knw, int T, int pos0, float *q, float *gate, void *kc,
                                                   void *vc, int cap, float *ks, float *vs, const int *dpos, const int *mtab) {
  constexpr int HD = HQ * QA_D, QFD = 2 * HD;
  if (dpos) pos0 = *dpos;
  __shared__ float sh[8], row[QA_D];
  const int h = blockIdx.x, t = blockIdx.y, d = threadIdx.x, pos = pos0 + t;
  if (h >= HQ + 2) {
    qa_kv_store(vc, vs, h - (HQ + 2), cap, pos, d, vin[(size_t)t * 512 + (h - (HQ + 2)) * QA_D + d], sh);
    return;
  }
  float x;
  const float *w;
  if (h < HQ) {
    x = qf[(size_t)t * QFD + h * 512 + d];
    w = qnw;
    const float gv = qf[(size_t)t * QFD + h * 512 + QA_D + d];
    gate[(size_t)t * HD + h * QA_D + d] = 1.f / (1.f + expf(-gv));
  } else {
    x = kin[(size_t)t * 512 + (h - HQ) * QA_D + d];
    w = knw;
  }
  const float ss = qa_bsum(x * x, sh);
  row[d] = rsqrtf(ss / QA_D + QA_EPS) * x * w[d];
  __syncthreads();
  const float y = qa_rope(row, d, pos, mtab);
  if (h < HQ) q[((size_t)t * HQ + h) * QA_D + d] = y;
  else qa_kv_store(kc, ks, h - HQ, cap, pos, d, y, sh);
}

extern "C" __global__ void qwen_qkv_prep(const float *qf, const float *kin, const float *vin, const float *qnw,
                                         const float *knw, int T, int pos0, float *q, float *gate, void *kc,
                                         void *vc, int cap, float *ks, float *vs, const int *dpos, const int *mtab) {
  pdl_entry();
  qwen_qkv_prep_body<24>(qf, kin, vin, qnw, knw, T, pos0, q, gate, kc, vc, cap, ks, vs, dpos, mtab);
}

extern "C" __global__ void qwen_qkv_prep_hq16(const float *qf, const float *kin, const float *vin, const float *qnw,
                                              const float *knw, int T, int pos0, float *q, float *gate, void *kc,
                                              void *vc, int cap, float *ks, float *vs, const int *dpos, const int *mtab) {
  pdl_entry();
  qwen_qkv_prep_body<16>(qf, kin, vin, qnw, knw, T, pos0, q, gate, kc, vc, cap, ks, vs, dpos, mtab);
}

// ---------------------------------------------------------------- 2. indexer query + raw key
// iq [T][4][128] (index_q_proj output), ik [T][128] (index_k_proj output), qnw [128].
// grid (5, T), block 128: x = 0..3 query heads, 4 the raw key (stored f16 at its cell).
extern "C" __global__ void qwen_idx_prep(const float *iq, const float *ik, const float *qnw, int T, int pos0,
                                         float *iqo, __half *kraw, const int *dpos, const int *mtab) {
  pdl_entry();
  if (dpos) pos0 = *dpos;
  __shared__ float sh[8], row[QI_D];
  const int h = blockIdx.x, t = blockIdx.y, d = threadIdx.x, pos = pos0 + t;
  if (h == QI_H) {
    kraw[(size_t)pos * QI_D + d] = __float2half(ik[(size_t)t * QI_D + d]);
    return;
  }
  const float x = iq[((size_t)t * QI_H + h) * QI_D + d];
  const float ss = qa_bsum(x * x, sh);
  row[d] = rsqrtf(ss / QI_D + QA_EPS) * x * qnw[d];
  __syncthreads();
  iqo[((size_t)t * QI_H + h) * QI_D + d] = qa_rope(row, d, pos, mtab);
}

// ---------------------------------------------------------------- 3. block pooling
// blocks b0 .. b0 + gridDim.x - 1 (complete: all 4 raw keys stored): mean (((k0 + k1) + k2) + k3) * 0.25, RMS norm *
// knw, rope at position 4b -> kblk [d][capb]. The caller launches it after qwen_idx_prep for the blocks the call
// completed: b0 = pos0 / 4 .. (pos0 + T) / 4 - 1. block 128.
extern "C" __global__ void qwen_idx_pool(const __half *kraw, const float *knw, int b0, float *kblk, int capb,
                                         float *pooled, const int *dpos, const int *mtab) {
  pdl_entry();
  __shared__ float sh[8], row[QI_D];
  if (dpos && gridDim.x == 1) {  // graph decode: the block this token completes, if any
    const int p1 = *dpos + 1;
    if (p1 & 3) return;
    b0 = p1 / 4 - 1;
  }
  const int b = b0 + blockIdx.x, d = threadIdx.x;
  const __half *r = kraw + (size_t)4 * b * QI_D + d;
  float s = __half2float(r[0]) + __half2float(r[QI_D]);
  s += __half2float(r[2 * QI_D]);
  s += __half2float(r[3 * QI_D]);
  s *= 0.25f;
  if (pooled) pooled[(size_t)b * QI_D + d] = s;  // optional (tests): the pre-norm mean
  const float ss = qa_bsum(s * s, sh);
  row[d] = rsqrtf(ss / QI_D + QA_EPS) * s * knw[d];
  __syncthreads();
  kblk[(size_t)d * capb + b] = qa_rope(row, d, 4 * b, mtab);
}

// ---------------------------------------------------------------- 4. block scores
__device__ __forceinline__ unsigned qa_key(float v) {  // f32 total order as u32 (-0 = +0)
  const unsigned u = __float_as_uint(v + 0.f);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
#define QA_HB 4096  // first-level histogram bins: key >> 20 (sign, exponent, 3 mantissa bits)

// ST tokens per CTA, NB blocks per thread (blocks blockIdx.x * 256 NB + 256 j + threadIdx.x: each shared query read
// feeds NB fma chains)
template <int ST, int NB = 1>
__device__ __forceinline__ void qa_score_body(const float *iqo, const float *kblk, int capb, int T, int pos0,
                                              float *score, int lds, int all, unsigned *hist) {
  __shared__ float qs[QI_D][ST * QI_H];
  __shared__ unsigned hs[ST == 1 ? QA_HB : 1];
  const int t0 = blockIdx.y * ST, nt = min(ST, T - t0);
  if (!all && pos0 + t0 + nt <= QSA_W) return;  // every token of the CTA is dense (uniform: before any barrier)
  const int bb = blockIdx.x * 256 * NB, nbt = (pos0 + t0 + nt) / 4;
  if (bb >= nbt) return;  // no block of the CTA completed for its tokens (uniform)
  for (int i = threadIdx.x; i < ST * QI_H * QI_D; i += 256) {
    const int d = i & (QI_D - 1), th = i >> 7;  // th = token * 4 + head
    qs[d][th] = th / QI_H < nt ? iqo[(size_t)(t0 * QI_H + th) * QI_D + d] : 0.f;
  }
  if (ST == 1 && hist)
    for (int i = threadIdx.x; i < QA_HB; i += 256) hs[i] = 0;
  __syncthreads();
  int b[NB];
  bool live[NB];
#pragma unroll
  for (int u = 0; u < NB; u++) {
    b[u] = bb + 256 * u + threadIdx.x;
    live[u] = b[u] < nbt;
  }
  float a[NB][ST * QI_H];
#pragma unroll
  for (int u = 0; u < NB; u++)
#pragma unroll
    for (int j = 0; j < ST * QI_H; j++) a[u][j] = 0.f;
  if (live[0])
    for (int d0 = 0; d0 < QI_D; d0 += 16) {  // 16 loads in flight, then the fma chains in d order
      float kv[NB][16];
#pragma unroll
      for (int u = 0; u < NB; u++)
#pragma unroll
        for (int i = 0; i < 16; i++) kv[u][i] = live[u] ? __ldg(kblk + (size_t)(d0 + i) * capb + b[u]) : 0.f;
#pragma unroll
      for (int i = 0; i < 16; i++) {
        const float4 *qv = (const float4 *)qs[d0 + i];
#pragma unroll
        for (int j = 0; j < ST; j++) {
          const float4 v = qv[j];
#pragma unroll
          for (int u = 0; u < NB; u++) {
            a[u][4 * j] = fmaf(v.x, kv[u][i], a[u][4 * j]);
            a[u][4 * j + 1] = fmaf(v.y, kv[u][i], a[u][4 * j + 1]);
            a[u][4 * j + 2] = fmaf(v.z, kv[u][i], a[u][4 * j + 2]);
            a[u][4 * j + 3] = fmaf(v.w, kv[u][i], a[u][4 * j + 3]);
          }
        }
      }
    }
#pragma unroll
  for (int u = 0; u < NB; u++)
#pragma unroll
    for (int j = 0; j < ST; j++)
      if (live[u] && j < nt && b[u] < (pos0 + t0 + j + 1) / 4) {
        const float sc = ((fmaxf(a[u][4 * j], 0.f) + fmaxf(a[u][4 * j + 1], 0.f)) + fmaxf(a[u][4 * j + 2], 0.f)) + fmaxf(a[u][4 * j + 3], 0.f);
        score[(size_t)(t0 + j) * lds + b[u]] = sc;
        if (ST == 1 && hist) {  // warp-aggregated shared histogram of the first-level digit
          const unsigned bin = qa_key(sc) >> 20, grp = __match_any_sync(__activemask(), bin);
          if ((threadIdx.x & 31) == __ffs(grp) - 1) atomicAdd(&hs[bin], __popc(grp));
        }
      }
  if (ST == 1 && hist) {
    __syncthreads();
    for (int i = threadIdx.x; i < QA_HB; i += 256)
      if (hs[i]) atomicAdd(&hist[i], hs[i]);
  }
}

// score[t][b] = ((relu(q0.k) + relu(q1.k)) + relu(q2.k)) + relu(q3.k), each dot a sequential fmaf chain over d =
// 0..127, for b < (pos0 + t + 1) / 4. With all == 0 tokens with pos0 + t + 1 <= 2051 (dense: qwen_idx_select ignores
// their scores) are skipped; all == 1 scores every token (tests). T == 1 (decode): a token per CTA, and with hist !=
// null (u32 [4097], zero on entry; qwen_idx_select re-zeroes it) the first-level histogram of the score keys for
// qwen_idx_select's fast path. T > 1: 8 tokens per CTA, hist must be null.
// grid (ceil(nb / 256), T == 1 ? 1 : ceil(T / 8)) with nb = (pos0 + T) / 4, block 256.
extern "C" __global__ void __launch_bounds__(256) qwen_idx_score(const float *iqo, const float *kblk, int capb, int T,
                                                                 int pos0, float *score, int lds, int all,
                                                                 unsigned *hist, const int *dpos) {
  pdl_entry();
  if (dpos) pos0 = *dpos;
  if (T == 1) qa_score_body<1>(iqo, kblk, capb, T, pos0, score, lds, all, hist);
  else qa_score_body<8>(iqo, kblk, capb, T, pos0, score, lds, all, nullptr);
}

// [prefill] qwen_idx_score with 8 tokens per CTA and 2 blocks per thread (each shared query read feeds both blocks'
// chains; the same fma chains, bit-identical scores; measured against 16 x 1, 16 x 2, 8 x 4 and 4 x 4: 119k tokens
// 1.17 s against 1.72 / 1.40 / 1.26 / 1.22). grid (ceil(nb / 512), ceil(T / 8)), block 256
extern "C" __global__ void __launch_bounds__(256) qwen_idx_score8x2(const float *iqo, const float *kblk, int capb, int T,
                                                                    int pos0, float *score, int lds, int all) {
  pdl_entry();
  qa_score_body<8, 2>(iqo, kblk, capb, T, pos0, score, lds, all, nullptr);
}

// ---------------------------------------------------------------- 5. top-2051 cell selection
// exclusive prefix sum over the block (blockDim.x a multiple of 32, <= 1024); returns the total in *tot
__device__ __forceinline__ int qa_scan1024(int v, int *sh, int *tot) {
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
  int x = v;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int y = __shfl_up_sync(0xffffffff, x, o);
    if (lane >= o) x += y;
  }
  __syncthreads();
  if (lane == 31) sh[w] = x;
  __syncthreads();
  if (w == 0) {
    int s = lane < nw ? sh[lane] : 0;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int y = __shfl_up_sync(0xffffffff, s, o);
      if (lane >= o) s += y;
    }
    sh[lane] = s;
  }
  __syncthreads();
  *tot = sh[nw - 1];
  return x - v + (w ? sh[w - 1] : 0);
}

// from the top: the bin of 256 (lanes j sum bins 255 - 8j ..) where the count of keys >= bin reaches k; warp 0
__device__ __forceinline__ void qa_find_bin(const int *hist, int k, int *sel_bin, int *sel_acc) {
  const int lane = threadIdx.x;
  int part = 0;
  for (int i = 0; i < 8; i++) part += hist[255 - 8 * lane - i];
  int incl = part;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int y = __shfl_up_sync(0xffffffff, incl, o);
    if (lane >= o) incl += y;
  }
  const unsigned hit = __ballot_sync(0xffffffff, incl >= k);
  const int j = __ffs(hit) - 1;
  if (lane == j) {
    int acc = incl - part, bin = 255 - 8 * j;
    while (acc + hist[bin] < k) acc += hist[bin--];
    *sel_bin = bin;
    *sel_acc = acc;
  }
}

// the selection budget of a query at position nvis - 1 > 2050: tail cells, complete blocks, blocks to take
#define QA_BUDGET(nvis)                                                                                          \
  const int tc = (nvis) & 3, nb = (nvis) >> 2, m = QSA_W - tc, kb = m >> 2, r = m & 3, need = kb + (r > 0); \
  (void)kb;

// the first-level threshold: the highest bin of hist [4096] (descending from the top) where the count of keys >= the
// bin reaches need; its count above in *acc. Every thread of a block of 256 or 1024 threads calls; hist from global.
__device__ __forceinline__ void qa_hist_threshold(const unsigned *hist, int need, int *scan, int *sbin, int *sacc,
                                                  bool zero) {
  const int per = QA_HB / blockDim.x, top = QA_HB - 1 - per * threadIdx.x;
  unsigned hv[16];
  int part = 0;
  for (int j = 0; j < per; j++) {
    hv[j] = hist[top - j];
    part += hv[j];
  }
  int tot;
  const int ex = qa_scan1024(part, scan, &tot);
  if (ex < need && ex + part >= need) {
    int acc = ex, j = 0;
    while (acc + (int)hv[j] < need) acc += hv[j++];
    *sbin = top - j;
    *sacc = acc;
  }
  __syncthreads();
  if (zero)
    for (int j = 0; j < per; j++) ((unsigned *)hist)[top - j] = 0;
}

#define QA_CAND 2560
#define QA_BW 2048  // bitmap words: 65,536 blocks (262,144 cells) at most
#define QA_BW4 4096  // [qwen4-35b] the _w4 kernels' bitmaps (dynamic smem): 131,072 blocks (524,288 cells)
// the ordered compaction of qwen_idx_select*: gt = blocks taken whole (key above the threshold), eq = blocks of exactly
// the threshold key, of which the k lowest-indexed are taken (the k-th with r cells when r > 0); tie ranks and cell
// offsets from two block scans over the words' popcounts; each thread emits its 64 blocks in ascending order, then
// the tail cells. Every thread of a block of 1024 calls (after the bitmaps are complete).
__device__ __forceinline__ void qa_emit(const unsigned *bgt, const unsigned *beq, int *scan, int k, int r, int tc, int nb,
                                        int *out, int *nsel_t) {
  const int tid = threadIdx.x;
  const unsigned g0 = bgt[2 * tid], g1 = bgt[2 * tid + 1], e0 = beq[2 * tid], e1 = beq[2 * tid + 1];
  int teq, tot;
  const int eb = qa_scan1024(__popc(e0) + __popc(e1), scan, &teq);
  // cells of this thread's blocks
  const int ne = __popc(e0) + __popc(e1);
  int c = 4 * (__popc(g0) + __popc(g1));
  for (int i = 0; i < ne; i++) {
    const int rk = eb + i;
    if (rk < k) c += (r > 0 && rk == k - 1) ? r : 4;
  }
  int o = qa_scan1024(c, scan, &tot);
  int rk = eb;
#pragma unroll
  for (int h = 0; h < 2; h++) {
    unsigned gw = h ? g1 : g0, ew = h ? e1 : e0, all = gw | ew;
    while (all) {
      const int bit = __ffs(all) - 1;
      all &= all - 1;
      const int bk = 64 * tid + 32 * h + bit;
      int cc = 4;
      if (!((gw >> bit) & 1)) {
        cc = rk < k ? ((r > 0 && rk == k - 1) ? r : 4) : 0;
        rk++;
      }
      for (int i = 0; i < cc; i++) out[o++] = 4 * bk + i;
    }
  }
  // the tail (always visible), after every block cell
  if (tid < tc) out[tot + tid] = 4 * nb + tid;
  if (tid == 0) *nsel_t = tot + tc;
}

// [qwen4-35b] qa_emit for bitmaps of 1024 WPT words (each thread its WPT words, 32 WPT blocks, in ascending order):
// the same selection, cells and order as qa_emit's (WPT 2)
template <int WPT>
__device__ __forceinline__ void qa_emit_w(const unsigned *bgt, const unsigned *beq, int *scan, int k, int r, int tc, int nb,
                                          int *out, int *nsel_t) {
  const int tid = threadIdx.x;
  unsigned g[WPT], e[WPT];
  int pg = 0, ne = 0;
#pragma unroll
  for (int h = 0; h < WPT; h++) {
    g[h] = bgt[WPT * tid + h];
    e[h] = beq[WPT * tid + h];
    pg += __popc(g[h]);
    ne += __popc(e[h]);
  }
  int teq, tot;
  const int eb = qa_scan1024(ne, scan, &teq);
  int c = 4 * pg;
  for (int i = 0; i < ne; i++) {
    const int rk = eb + i;
    if (rk < k) c += (r > 0 && rk == k - 1) ? r : 4;
  }
  int o = qa_scan1024(c, scan, &tot);
  int rk = eb;
#pragma unroll
  for (int h = 0; h < WPT; h++) {
    unsigned all = g[h] | e[h];
    while (all) {
      const int bit = __ffs(all) - 1;
      all &= all - 1;
      const int bk = 32 * (WPT * tid + h) + bit;
      int cc = 4;
      if (!((g[h] >> bit) & 1)) {
        cc = rk < k ? ((r > 0 && rk == k - 1) ? r : 4) : 0;
        rk++;
      }
      for (int i = 0; i < cc; i++) out[o++] = 4 * bk + i;
    }
  }
  if (tid < tc) out[tot + tid] = 4 * nb + tid;
  if (tid == 0) *nsel_t = tot + tc;
}

// the compaction's emitter for bitmaps of BW words: qa_emit's own code at QA_BW
template <int BW>
__device__ __forceinline__ void qa_emit_bw(const unsigned *bgt, const unsigned *beq, int *scan, int k, int r, int tc, int nb,
                                           int *out, int *nsel_t) {
  if constexpr (BW == QA_BW) qa_emit(bgt, beq, scan, k, r, tc, nb, out, nsel_t);
  else qa_emit_w<BW / 1024>(bgt, beq, scan, k, r, tc, nb, out, nsel_t);
}

// decode (T == 1) candidates, multi-CTA: every block whose key's first 12 bits are >= the threshold bin of the
// score kernel's histogram (the blocks above the bin plus the bin's own: usually a few hundred more than need) is
// appended to cand (keys [QA_CAND], then block ids [QA_CAND]); the count in hist[4096] (may exceed QA_CAND: then
// qwen_idx_select falls back to the scores). Between qwen_idx_score and qwen_idx_select.
// grid ceil(nb / 2048) (or a fixed bucket size), block 256.
extern "C" __global__ void __launch_bounds__(256) qwen_idx_cand(const float *score, int pos0, unsigned *hist,
                                                               unsigned *cand, const int *dpos) {
  pdl_entry();
  if (dpos) pos0 = *dpos;
  __shared__ int scan[32], sbin, sacc;
  const int nvis = pos0 + 1;
  if (nvis <= QSA_W) return;
  QA_BUDGET(nvis)
  qa_hist_threshold(hist, need, scan, &sbin, &sacc, false);
  const unsigned lo = (unsigned)sbin << 20;
  for (int b0 = blockIdx.x * 256 + threadIdx.x; b0 < nb; b0 += gridDim.x * 2048) {
    unsigned kk[8];
#pragma unroll
    for (int j = 0; j < 8; j++) kk[j] = b0 + gridDim.x * 256 * j < nb ? qa_key(__ldg(score + b0 + gridDim.x * 256 * j)) : 0u;
#pragma unroll
    for (int j = 0; j < 8; j++)
      if (b0 + gridDim.x * 256 * j < nb && kk[j] >= lo) {
        const unsigned i = atomicAdd(&hist[QA_HB], 1u);
        if (i < QA_CAND) {
          cand[i] = kk[j];
          cand[QA_CAND + i] = b0 + gridDim.x * 256 * j;
        }
      }
  }
}

// grid T, block 1024, static smem ~38 KB; nb <= 65,536 blocks (qwen_idx_select_w4: 131,072, its bitmaps 32 KB of dynamic
// smem). Finds the need-th largest block key (radix select), then the ordered
// compaction (ascending blocks) writing cells; the partial block is the last selected block of the threshold key.
// hist != null (decode, T == 1, after qwen_idx_score + qwen_idx_cand; hist u32 [4097], cand u32 [2 * QA_CAND]): the
// first 12 key bits from the histogram, the other 20 and the compaction over the candidates in shared memory (a
// global fallback when they overflow); hist is re-zeroed for the next token. hist == null: four 8-bit passes over
// the scores (prefill).
template <int BW>
__device__ __forceinline__ void qwen_idx_select_body(const float *score, int lds, int pos0, int *idx, int *nsel,
                                                     unsigned *hist, const unsigned *gcand, const int *dpos,
                                                     unsigned *bgt, unsigned *beq) {
  if (dpos) pos0 = *dpos;
  __shared__ int hb[256], scan[32], sel_bin, sel_acc, ncand;
  __shared__ unsigned cand[QA_CAND];
  __shared__ int cblk[QA_CAND];
  const int t = blockIdx.x, tid = threadIdx.x, nvis = pos0 + t + 1;
  int *out = idx + (size_t)t * QSA_W;
  if (nvis <= QSA_W) {
    for (int i = tid; i < nvis; i += 1024) out[i] = i;
    if (tid == 0) nsel[t] = nvis;
    if (hist)
      for (int i = tid; i <= QA_HB; i += 1024) hist[i] = 0;
    return;
  }
  const float *s = score + (size_t)t * lds;
  QA_BUDGET(nvis)
  unsigned prefix = 0, pmask = 0;
  int k = need, sh0 = 24;
  bool use_cand = false;
  if (hist) {
    const int cnt = (int)hist[QA_HB];
    qa_hist_threshold(hist, need, scan, &sel_bin, &sel_acc, true);
    if (tid == 0) hist[QA_HB] = 0;
    k -= sel_acc;
    prefix = (unsigned)sel_bin << 20;
    pmask = 0xFFF00000u;
    use_cand = cnt <= QA_CAND;
    if (use_cand)
      for (int i = tid; i < cnt; i += 1024) {
        cand[i] = __ldcg(gcand + i);
        cblk[i] = (int)__ldcg(gcand + QA_CAND + i);
      }
    if (tid == 0) ncand = cnt;
    __syncthreads();
    sh0 = 12;
  }
  for (int sh = sh0; sh >= 0; sh = sh > 4 ? sh - 8 : sh - 4) {
    const int bits = sh0 == 12 && sh == 0 ? 4 : 8;  // hist path digits: 19..12, 11..4, 3..0
    const unsigned dm = (1u << bits) - 1;
    if (tid < 256) hb[tid] = 0;
    __syncthreads();
    if (use_cand) {
      for (int i = tid; i < ncand; i += 1024)
        if ((cand[i] & pmask) == prefix) atomicAdd(&hb[(cand[i] >> sh) & dm], 1);
    } else {
      for (int b0 = tid; b0 < nb; b0 += 4096) {
        unsigned kk[4];
#pragma unroll
        for (int j = 0; j < 4; j++) kk[j] = b0 + 1024 * j < nb ? qa_key(__ldg(s + b0 + 1024 * j)) : 0u;
#pragma unroll
        for (int j = 0; j < 4; j++)
          if (b0 + 1024 * j < nb && (kk[j] & pmask) == prefix) atomicAdd(&hb[(kk[j] >> sh) & dm], 1);
      }
    }
    __syncthreads();
    if (tid < 32) qa_find_bin(hb, k, &sel_bin, &sel_acc);
    __syncthreads();
    k -= sel_acc;
    prefix |= (unsigned)sel_bin << sh;
    pmask |= dm << sh;
    __syncthreads();
    if (sh == 0) break;
  }
  // prefix = the threshold key; k = how many blocks of exactly that key to take (the lowest-indexed ones).
  // Fast path: the blocks with key >= prefix (need - k above it plus the ties: usually ~need) gathered to shared
  // memory, sorted ascending (bitonic, 1024), tie ranks and cell offsets by two block scans.
  // prefix = the threshold key; k = how many blocks of exactly that key to take (the lowest-indexed ones).
  // Compaction by bitmaps over the (<= 32 BW) blocks: gt = key > prefix, eq = key == prefix; tie ranks and cell
  // offsets from two block scans over the words' popcounts; each thread emits its 32 BW / 1024 blocks in ascending order.
  for (int i = tid; i < BW; i += 1024) bgt[i] = beq[i] = 0u;
  __syncthreads();
  if (use_cand) {
    for (int i = tid; i < ncand; i += 1024)
      if (cand[i] >= prefix) atomicOr((cand[i] > prefix ? bgt : beq) + (cblk[i] >> 5), 1u << (cblk[i] & 31));
  } else {
    for (int b0 = tid; b0 < nb; b0 += 8192) {
      unsigned kk[8];
#pragma unroll
      for (int j = 0; j < 8; j++) kk[j] = b0 + 1024 * j < nb ? qa_key(__ldg(s + b0 + 1024 * j)) : 0u;
#pragma unroll
      for (int j = 0; j < 8; j++) {
        const int bb = b0 + 1024 * j;
        if (bb < nb && kk[j] >= prefix) atomicOr((kk[j] > prefix ? bgt : beq) + (bb >> 5), 1u << (bb & 31));
      }
    }
  }
  __syncthreads();
  qa_emit_bw<BW>(bgt, beq, scan, k, r, tc, nb, out, nsel + t);
}

extern "C" __global__ void __launch_bounds__(1024) qwen_idx_select(const float *score, int lds, int pos0, int *idx,
                                                                  int *nsel, unsigned *hist, const unsigned *gcand,
                                                                  const int *dpos) {
  pdl_entry();
  __shared__ unsigned bgt[QA_BW], beq[QA_BW];
  qwen_idx_select_body<QA_BW>(score, lds, pos0, idx, nsel, hist, gcand, dpos, bgt, beq);
}

// [qwen4-35b] qwen_idx_select for up to 131,072 blocks: dynamic smem 2 QA_BW4 words (the host's QSA_W4_SMEM)
extern "C" __global__ void __launch_bounds__(1024) qwen_idx_select_w4(const float *score, int lds, int pos0, int *idx,
                                                                     int *nsel, unsigned *hist, const unsigned *gcand,
                                                                     const int *dpos) {
  pdl_entry();
  extern __shared__ unsigned qa_bm[];
  qwen_idx_select_body<QA_BW4>(score, lds, pos0, idx, nsel, hist, gcand, dpos, qa_bm, qa_bm + QA_BW4);
}

__device__ __forceinline__ void qa_mma(float (&c)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0,
                                       unsigned b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ unsigned qa_h2(float a, float b) {
  const __half2 h = __floats2half2_rn(a, b);
  return *(const unsigned *)&h;
}

// ---------------------------------------------------------------- 5b. [prefill] two-pass selection
// Adapted from Strata v0.2.12's STRATA_SELECT_TWO_PASS (src/kernels/cuda/qsa_select.cu, MIT): every block scored once
// on tensor cores (here f16 operands, f32 accumulation), a per-block bound eps that encloses the exact score (the fma
// chains of qwen_idx_score) around that single-pass score S1, and only the blocks whose interval reaches the query's
// cut-off scored again, exactly. The selection then is qwen_idx_select's over the exact scores, cell for cell.
// Bound (per head h, q_h the query, k the block key, qh / kh their f16 roundings, rq = q - qh, rk = k - kh):
// q.k - qh.kh = rq.kh + q.rk, so |q.k - qh.kh| <= |rq| (|k| + |rk|) + |q| |rk|; the fp32 fma chain and the MMA's
// accumulation each stay within 2^-15 |q| |k| (128 terms), relu is 1-Lipschitz and the head sums round within 2^-21:
// eps = ((P + 2^-13 Q) |k| + (P + Q) |rk|) (1 + 2^-8), P = sum_h |rq_h|, Q = sum_h |q_h|.
// Window: T1 = the need-th largest S1 lies in the 24-bit key range of two 12-bit radix passes; the exact threshold T* lies
// in [T1 - E, T1 + E] with E the largest eps (the maxima of |k|, |rk| over the call's blocks). A block whose interval is
// above the window is taken whole (exact > T*), one below it is not (exact < T*), the rest are candidates, scored
// exactly; the selection among them takes need - (blocks above) by (exact key desc, block asc). More than QA_CAND
// candidates, or a non-finite bound: the token's whole row is scored exactly (qwen_idx_select's path).
#define QS_FMAX 3.402823466e38f

// per complete block b < nb: the pooled key block-major in f32 (kbm [nb][128]) and rounded to f16 (kbh [nb][128]), its
// norms kn[b] = (|k|, |k - f16(k)|) (+inf when not finite), per CTA of 32 blocks their maxima kmx[blockIdx.x].
// grid ceil(nb / 32), block 256.
extern "C" __global__ void __launch_bounds__(256) qwen_idx_kprep(const float *kblk, int capb, int nb, float *kbm,
                                                                __half *kbh, float2 *kn, float2 *kmx) {
  pdl_entry();
  __shared__ float tile[QI_D][33];
  __shared__ float2 wmx[8];
  const int b0 = blockIdx.x * 32, tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  for (int i = tid; i < QI_D * 32; i += 256) {
    const int d = i >> 5, j = i & 31;
    tile[d][j] = b0 + j < nb ? kblk[(size_t)d * capb + b0 + j] : 0.f;
  }
  __syncthreads();
  float mk = 0.f, mr = 0.f;
  for (int j = w; j < 32 && b0 + j < nb; j += 8) {
    const size_t b = b0 + j;
    float x[4], ss = 0.f, sr = 0.f;
    __half h[4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
      x[i] = tile[4 * lane + i][j];
      h[i] = __float2half_rn(x[i]);
      const float r = x[i] - __half2float(h[i]);
      ss = fmaf(x[i], x[i], ss);
      sr = fmaf(r, r, sr);
    }
    *(float4 *)(kbm + b * QI_D + 4 * lane) = make_float4(x[0], x[1], x[2], x[3]);
    {
      __half2 p0 = __halves2half2(h[0], h[1]), p1 = __halves2half2(h[2], h[3]);
      *(uint2 *)(kbh + b * QI_D + 4 * lane) = make_uint2(*(unsigned *)&p0, *(unsigned *)&p1);
    }
    ss = warp_sum(ss);
    sr = warp_sum(sr);
    float nk = sqrtf(ss), nr = sqrtf(sr);
    if (!(nk <= QS_FMAX)) nk = INFINITY;
    if (!(nr <= QS_FMAX)) nr = INFINITY;
    if (lane == 0) kn[b] = make_float2(nk, nr);
    mk = fmaxf(mk, nk);
    mr = fmaxf(mr, nr);
  }
  if (lane == 0) wmx[w] = make_float2(mk, mr);
  __syncthreads();
  if (tid == 0) {
    float2 m = wmx[0];
    for (int i = 1; i < 8; i++) m = make_float2(fmaxf(m.x, wmx[i].x), fmaxf(m.y, wmx[i].y));
    kmx[blockIdx.x] = m;
  }
}

__device__ __forceinline__ void qs_cp16(void *smem, const void *gmem, int bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"((unsigned)__cvta_generic_to_shared(smem)), "l"(gmem), "r"(bytes));
}
__device__ __forceinline__ void qs_cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void qs_cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory"); }

#define QS_BT 64     // blocks per tile
#define QS_TILES 4   // tiles per CTA
#define QS_KP 136    // padded smem row (halves): conflict-free B fragments
// S1[t][b] = sum_h relu(f16(q_h) . f16(k_b)) on f16 tensor cores (f32 accumulation), for b < (pos0 + t + 1) / 4. A CTA:
// 32 tokens (warp w: 4 tokens, m16 rows = token x head) x QS_TILES tiles of 64 blocks (kbh, cp.async double-buffered).
// Tokens of all-dense CTAs are skipped as in qwen_idx_score. grid (ceil(T / 32), ceil(nb / 256)) (the CTAs that run
// together share key tiles), block 256.
extern "C" __global__ void __launch_bounds__(256) qwen_idx_score_h(const float *iqo, const __half *kbh, int T, int pos0,
                                                                  float *score, int lds) {
  pdl_entry();
  __shared__ __align__(16) __half sk[2][QS_BT][QS_KP];
  const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
  const int t0 = blockIdx.x * 32, nt = min(32, T - t0);
  if (pos0 + t0 + nt <= QSA_W) return;
  const int nbt = (pos0 + t0 + nt) / 4, bb = blockIdx.y * QS_BT * QS_TILES;
  if (bb >= nbt) return;
  const int nti = min(QS_TILES, (nbt - bb + QS_BT - 1) / QS_BT);
  auto stage = [&](int it) {
    const int b0 = bb + it * QS_BT;
    for (int i = tid; i < QS_BT * 16; i += 256) {
      const int r = i >> 4, c = (i & 15) * 8;
      const bool ok = b0 + r < nbt;
      qs_cp16(&sk[it & 1][r][c], kbh + (size_t)(ok ? b0 + r : 0) * QI_D + c, ok ? 16 : 0);
    }
    qs_cp_commit();
  };
  stage(0);
  // A fragments: row gid = token tl, head hh; row gid + 8 = token tl + 2, head hh
  const int tl = 4 * w + (gid >> 2), hh = gid & 3;
  const bool v0 = tl < nt, v1 = tl + 2 < nt;
  const float *q0 = iqo + ((size_t)(t0 + (v0 ? tl : 0)) * QI_H + hh) * QI_D;
  const float *q1 = iqo + ((size_t)(t0 + (v1 ? tl + 2 : 0)) * QI_H + hh) * QI_D;
  unsigned a[8][4];
#pragma unroll
  for (int ks = 0; ks < 8; ks++) {
    const int c = 16 * ks + 2 * tig;
    const float2 x0 = v0 ? *(const float2 *)(q0 + c) : make_float2(0.f, 0.f), x1 = v1 ? *(const float2 *)(q1 + c) : make_float2(0.f, 0.f);
    const float2 x2 = v0 ? *(const float2 *)(q0 + c + 8) : make_float2(0.f, 0.f), x3 = v1 ? *(const float2 *)(q1 + c + 8) : make_float2(0.f, 0.f);
    a[ks][0] = qa_h2(x0.x, x0.y);
    a[ks][1] = qa_h2(x1.x, x1.y);
    a[ks][2] = qa_h2(x2.x, x2.y);
    a[ks][3] = qa_h2(x3.x, x3.y);
  }
  const int ta = t0 + tl, tb = ta + 2, nba = (pos0 + ta + 1) / 4, nbb = (pos0 + tb + 1) / 4;
  for (int it = 0; it < nti; it++) {
    if (it + 1 < nti) {
      stage(it + 1);
      qs_cp_wait<1>();
    } else {
      qs_cp_wait<0>();
    }
    __syncthreads();
    float acc[8][4];
#pragma unroll
    for (int n = 0; n < 8; n++) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;
    const __half(*kt)[QS_KP] = sk[it & 1];
#pragma unroll
    for (int ks = 0; ks < 8; ks++)
#pragma unroll
      for (int n = 0; n < 8; n++) {
        const unsigned b0 = *(const unsigned *)&kt[8 * n + gid][16 * ks + 2 * tig];
        const unsigned b1 = *(const unsigned *)&kt[8 * n + gid][16 * ks + 2 * tig + 8];
        qa_mma(acc[n], a[ks][0], a[ks][1], a[ks][2], a[ks][3], b0, b1);
      }
    const int bt = bb + it * QS_BT;
#pragma unroll
    for (int n = 0; n < 8; n++) {
#pragma unroll
      for (int e = 0; e < 4; e++) {
        float v = fmaxf(acc[n][e], 0.f);
        v += __shfl_xor_sync(0xffffffffu, v, 4);
        v += __shfl_xor_sync(0xffffffffu, v, 8);
        acc[n][e] = v;
      }
      if (hh == 0) {
        const int c = bt + 8 * n + 2 * tig;
        if (v0) {
          if (c < nba) score[(size_t)ta * lds + c] = acc[n][0];
          if (c + 1 < nba) score[(size_t)ta * lds + c + 1] = acc[n][1];
        }
        if (v1) {
          if (c < nbb) score[(size_t)tb * lds + c] = acc[n][2];
          if (c + 1 < nbb) score[(size_t)tb * lds + c + 1] = acc[n][3];
        }
      }
    }
    __syncthreads();  // the tile's readers are done before the next stage overwrites it
  }
}

__device__ __forceinline__ float qa_key_float(unsigned k) {  // qa_key's inverse
  return __uint_as_float((k & 0x80000000u) ? (k & 0x7fffffffu) : ~k);
}
// qwen_idx_score's exact score of the block at kb (kbm row) for the query rows sq [4][128] (shared): the same fma chains
__device__ __forceinline__ float qa_exact_score(const float *sq, const float *kb) {
  float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
#pragma unroll 4
  for (int d = 0; d < QI_D; d += 4) {
    const float4 k4 = __ldg((const float4 *)(kb + d));
    const float kv[4] = {k4.x, k4.y, k4.z, k4.w};
#pragma unroll
    for (int i = 0; i < 4; i++) {
      a0 = fmaf(sq[d + i], kv[i], a0);
      a1 = fmaf(sq[QI_D + d + i], kv[i], a1);
      a2 = fmaf(sq[2 * QI_D + d + i], kv[i], a2);
      a3 = fmaf(sq[3 * QI_D + d + i], kv[i], a3);
    }
  }
  return ((fmaxf(a0, 0.f) + fmaxf(a1, 0.f)) + fmaxf(a2, 0.f)) + fmaxf(a3, 0.f);
}

// [prefill] qwen_idx_select (hist = null) from qwen_idx_score_h's S1 rows (score, lds; the token's row may be
// overwritten with exact scores) with the bound above: iqo the pass's indexer queries [T][4][128], kbm / kn / kmx
// (nkmx entries) from qwen_idx_kprep; stats (nullable, u64 [3]) += non-dense tokens, candidates, full-row fallbacks.
// grid T, block 1024, static smem ~40 KB (qwen_idx_select_tp_w4: ~24 KB and 32 KB of dynamic smem, 131,072 blocks).
template <int BW>
__device__ __forceinline__ void qwen_idx_select_tp_body(float *score, int lds, int pos0, int *idx, int *nsel, const float *iqo,
                                                        const float *kbm, const float2 *kn, const float2 *kmx, int nkmx,
                                                        unsigned long long *stats, unsigned *bgt, unsigned *beq) {
  __shared__ int hb[256], scan[32], sel_bin, sel_acc, ncand, sg;
  __shared__ unsigned cand[2 * QA_CAND];  // candidate keys, then their blocks (cblk); first the 12-bit histogram
  int *cblk = (int *)(cand + QA_CAND);
  __shared__ __align__(16) float sq[QI_H * QI_D];
  __shared__ float sn[2][32], sm[2][32], sPQE[3];
  const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, w = tid >> 5, nvis = pos0 + t + 1;
  int *out = idx + (size_t)t * QSA_W;
  if (nvis <= QSA_W) {
    for (int i = tid; i < nvis; i += 1024) out[i] = i;
    if (tid == 0) nsel[t] = nvis;
    return;
  }
  float *s = score + (size_t)t * lds;
  QA_BUDGET(nvis)
  {  // the bound's coefficients: query norms (warps 4h .. 4h + 3 hold head h) and the key maxima
    const float x = tid < QI_H * QI_D ? iqo[(size_t)t * QI_H * QI_D + tid] : 0.f;
    if (tid < QI_H * QI_D) sq[tid] = x;
    const float r = x - __half2float(__float2half_rn(x));
    const float qq = warp_sum(x * x), rr = warp_sum(r * r);
    float2 km = make_float2(0.f, 0.f);
    for (int i = tid; i < nkmx; i += 1024) km = make_float2(fmaxf(km.x, kmx[i].x), fmaxf(km.y, kmx[i].y));
    km.x = warp_max(km.x);
    km.y = warp_max(km.y);
    if (lane == 0) {
      sn[0][w] = qq;
      sn[1][w] = rr;
      sm[0][w] = km.x;
      sm[1][w] = km.y;
    }
    for (int i = tid; i < BW; i += 1024) bgt[i] = beq[i] = 0u;
    if (tid == 0) ncand = sg = 0;
    __syncthreads();
    if (tid == 0) {
      float P = 0.f, Q = 0.f, K = 0.f, R = 0.f;
      for (int h = 0; h < QI_H; h++) {
        Q += sqrtf(((sn[0][4 * h] + sn[0][4 * h + 1]) + sn[0][4 * h + 2]) + sn[0][4 * h + 3]);
        P += sqrtf(((sn[1][4 * h] + sn[1][4 * h + 1]) + sn[1][4 * h + 2]) + sn[1][4 * h + 3]);
      }
      for (int i = 0; i < 32; i++) {
        K = fmaxf(K, sm[0][i]);
        R = fmaxf(R, sm[1][i]);
      }
      const float Pp = (P + Q * (1.f / 8192.f)) * (1.f + 1.f / 256.f), Qp = (P + Q) * (1.f + 1.f / 256.f);
      sPQE[0] = Pp;
      sPQE[1] = Qp;
      sPQE[2] = __fmaf_ru(Pp, K, __fmul_ru(Qp, R));
    }
    __syncthreads();
  }
  const float Pp = sPQE[0], Qp = sPQE[1], E = sPQE[2];
  bool full = !(E <= QS_FMAX) || !(Pp <= QS_FMAX) || !(Qp <= QS_FMAX);
  unsigned prefix = 0, pmask = 0;
  int k = need;
  if (!full) {
    // T1's top 24 key bits: two 12-bit radix passes over S1 (the histogram in cand's space)
    for (int sh = 20; sh >= 8; sh -= 12) {
      for (int i = tid; i < QA_HB; i += 1024) cand[i] = 0u;
      __syncthreads();
      for (int b0 = tid; b0 < nb; b0 += 4096) {
        unsigned kk[4];
#pragma unroll
        for (int j = 0; j < 4; j++) kk[j] = b0 + 1024 * j < nb ? qa_key(__ldcg(s + b0 + 1024 * j)) : 0u;
#pragma unroll
        for (int j = 0; j < 4; j++)
          if (b0 + 1024 * j < nb && (kk[j] & pmask) == prefix) atomicAdd(&cand[(kk[j] >> sh) & 4095u], 1u);
      }
      __syncthreads();
      qa_hist_threshold(cand, k, scan, &sel_bin, &sel_acc, false);
      k -= sel_acc;
      prefix |= (unsigned)sel_bin << sh;
      pmask |= 4095u << sh;
      __syncthreads();
    }
    const float L = __fsub_rd(qa_key_float(prefix), E), U = __fadd_ru(qa_key_float(prefix | 255u), E);
    full = !(U <= QS_FMAX) || !(L <= QS_FMAX);
    if (!full) {
      // classify: above the window -> bgt (whole), inside -> candidates
      int g = 0;
      for (int b0 = 0; b0 < nb; b0 += 1024) {
        const int b = b0 + tid;
        bool in = false, cn = false;
        if (b < nb) {
          const float sv = __ldcg(s + b);
          const float2 kk = __ldg(kn + b);
          const float e = __fmaf_ru(Pp, kk.x, __fmul_ru(Qp, kk.y));
          in = __fsub_rd(sv, e) > U;
          cn = !in && !(__fadd_ru(sv, e) < L);
        }
        const unsigned bi = __ballot_sync(0xffffffffu, in), bc = __ballot_sync(0xffffffffu, cn);
        if (lane == 0 && b0 + 32 * w < nb) bgt[(b0 >> 5) + w] = bi;
        g += __popc(bi);
        if (bc) {
          int base = 0;
          if (lane == 0) base = atomicAdd(&ncand, __popc(bc));
          base = __shfl_sync(0xffffffffu, base, 0);
          const int p = base + __popc(bc & ((1u << lane) - 1u));
          if (cn && p < QA_CAND) cblk[p] = b;
        }
      }
      if (lane == 0) atomicAdd(&sg, g);
      __syncthreads();
      const int nc = ncand, kc = need - sg;
      full = nc > QA_CAND || kc < 1 || kc > nc;
      if (!full) {
        for (int i = tid; i < nc; i += 1024) cand[i] = qa_key(qa_exact_score(sq, kbm + (size_t)cblk[i] * QI_D));
        k = kc;
      }
    }
  }
  if (full) {  // the whole row exactly, then qwen_idx_select's row path
    for (int b = tid; b < nb; b += 1024) __stcg(s + b, qa_exact_score(sq, kbm + (size_t)b * QI_D));
    for (int i = tid; i < BW; i += 1024) bgt[i] = 0u;
    k = need;
  }
  if (stats && tid == 0) {
    atomicAdd(stats, 1ull);
    atomicAdd(stats + 1, (unsigned long long)(full ? 0 : ncand));
    if (full) atomicAdd(stats + 2, 1ull);
  }
  __syncthreads();
  const int nc = full ? 0 : ncand;
  prefix = 0;
  pmask = 0;
  for (int sh = 24; sh >= 0; sh -= 8) {
    if (tid < 256) hb[tid] = 0;
    __syncthreads();
    if (!full) {
      for (int i = tid; i < nc; i += 1024)
        if ((cand[i] & pmask) == prefix) atomicAdd(&hb[(cand[i] >> sh) & 255u], 1);
    } else {
      for (int b0 = tid; b0 < nb; b0 += 4096) {
        unsigned kk[4];
#pragma unroll
        for (int j = 0; j < 4; j++) kk[j] = b0 + 1024 * j < nb ? qa_key(__ldcg(s + b0 + 1024 * j)) : 0u;
#pragma unroll
        for (int j = 0; j < 4; j++)
          if (b0 + 1024 * j < nb && (kk[j] & pmask) == prefix) atomicAdd(&hb[(kk[j] >> sh) & 255u], 1);
      }
    }
    __syncthreads();
    if (tid < 32) qa_find_bin(hb, k, &sel_bin, &sel_acc);
    __syncthreads();
    k -= sel_acc;
    prefix |= (unsigned)sel_bin << sh;
    pmask |= 255u << sh;
    __syncthreads();
  }
  // prefix = the threshold key; k = how many blocks of exactly that key to take (the lowest-indexed ones)
  if (!full) {
    for (int i = tid; i < nc; i += 1024)
      if (cand[i] >= prefix) atomicOr((cand[i] > prefix ? bgt : beq) + (cblk[i] >> 5), 1u << (cblk[i] & 31));
  } else {
    for (int b = tid; b < nb; b += 1024) {
      const unsigned kk = qa_key(__ldcg(s + b));
      if (kk >= prefix) atomicOr((kk > prefix ? bgt : beq) + (b >> 5), 1u << (b & 31));
    }
  }
  __syncthreads();
  qa_emit_bw<BW>(bgt, beq, scan, k, r, tc, nb, out, nsel + t);
}

extern "C" __global__ void __launch_bounds__(1024) qwen_idx_select_tp(float *score, int lds, int pos0, int *idx, int *nsel,
                                                                     const float *iqo, const float *kbm, const float2 *kn,
                                                                     const float2 *kmx, int nkmx,
                                                                     unsigned long long *stats) {
  pdl_entry();
  __shared__ unsigned bgt[QA_BW], beq[QA_BW];
  qwen_idx_select_tp_body<QA_BW>(score, lds, pos0, idx, nsel, iqo, kbm, kn, kmx, nkmx, stats, bgt, beq);
}

// [qwen4-35b] qwen_idx_select_tp for up to 131,072 blocks: dynamic smem 2 QA_BW4 words
extern "C" __global__ void __launch_bounds__(1024) qwen_idx_select_tp_w4(float *score, int lds, int pos0, int *idx, int *nsel,
                                                                        const float *iqo, const float *kbm, const float2 *kn,
                                                                        const float2 *kmx, int nkmx,
                                                                        unsigned long long *stats) {
  pdl_entry();
  extern __shared__ unsigned qa_bm[];
  qwen_idx_select_tp_body<QA_BW4>(score, lds, pos0, idx, nsel, iqo, kbm, kn, kmx, nkmx, stats, qa_bm, qa_bm + QA_BW4);
}

// [tests] tokens whose selections differ (idx / nsel a against b, rows of QSA_W): cnt[0] += 1 per such token.
// grid T, block 256.
extern "C" __global__ void __launch_bounds__(256) qwen_idx_cmp(const int *idxa, const int *nsela, const int *idxb,
                                                              const int *nselb, unsigned long long *cnt) {
  pdl_entry();
  __shared__ int bad;
  const int t = blockIdx.x, n = nsela[t];
  if (threadIdx.x == 0) bad = n != nselb[t];
  __syncthreads();
  if (!bad) {
    int d = 0;
    for (int i = threadIdx.x; i < n; i += 256) d |= idxa[(size_t)t * QSA_W + i] != idxb[(size_t)t * QSA_W + i];
    if (__syncthreads_or(d) && threadIdx.x == 0) bad = 1;
  }
  if (threadIdx.x == 0 && bad) atomicAdd(cnt, 1ull);
}

// ---------------------------------------------------------------- 6. attention over the selected cells

#define QA_TILE 32
#define QA_KP (QA_D + 8)  // padded smem row (halves)
// One CTA per (split s, kv head g, token t): the 12 query heads of g (an m16 tile, rows 12..15 zero) against the
// split's share of the token's selected cells, in tiles of 32 gathered K / V rows (f16 tensor cores, f32
// accumulation, online softmax; P is rounded to f16 for the PV product). nsplit == 1: out = O / l * gate directly;
// else part [t][g][s][12][256] (unnormalised O), ml [t][g][s][12][2] (max, sum) for qwen_attn_combine.
// grid (nsplit, 2, T), block 256 (8 warps), static smem ~38 KB. ks != null: the int8 KV cache (kc, vc int8_t, row
// scales ks, vs), dequantized to f16 (q * scale) in the gather.
template <bool EARLY_EXIT, int HQ = 24>
__device__ __forceinline__ void qwen_attn_body(const float *q, const void *kc, const void *vc, int cap,
                                               const int *idx, const int *nsel, const float *gate,
                                               float *out, float *part, float *ml, const float *ks,
                                               const float *vs) {
  constexpr int G = HQ / QA_HKV, HD = HQ * QA_D;
  __shared__ __align__(16) __half Ks[QA_TILE][QA_KP];
  __shared__ __align__(16) __half Vs[QA_TILE][QA_KP];
  __shared__ float S[2][16][QA_TILE + 1];
  __shared__ __align__(16) __half Ps[16][QA_TILE + 8];
  __shared__ float mrow[16], lrow[16], arow[16];
  const int s = blockIdx.x, ns = gridDim.x, g = blockIdx.y, t = blockIdx.z;
  const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, gr = lane >> 2, c4 = lane & 3;
  const int n = nsel[t];
  const int ntile = (n + QA_TILE - 1) / QA_TILE, tper = (ntile + ns - 1) / ns;
  const int c0 = s * tper * QA_TILE, c1 = min(n, c0 + tper * QA_TILE);
  if constexpr (EARLY_EXIT) {
    if (ns > 1 && c0 >= c1) {
      if (tid < G) {
        float *m2 = ml + ((((size_t)t * QA_HKV + g) * ns + s) * G + tid) * 2;
        m2[0] = -INFINITY;
        m2[1] = 0.f;
      }
      return;
    }
  }
  const int *ids = idx + (size_t)t * QSA_W;
  const size_t hb0 = (size_t)g * cap;  // first row of this kv head
  // Q A-fragments for this warp's dims half (QK: warp w -> cells 8 (w & 3).., dims 128 (w >> 2)..)
  const int dh = (w >> 2) * 128, nt = (w & 3) * 8;
  unsigned qa[8][4];
  {
    const float *q0 = q + ((size_t)t * HQ + g * G) * QA_D;
#pragma unroll
    for (int kk = 0; kk < 8; kk++) {
      const int k0 = dh + 16 * kk + 2 * c4;
      const float *ra = q0 + (size_t)gr * QA_D, *rb = q0 + (size_t)(gr + 8) * QA_D;
      const bool vb8 = gr + 8 < G;
      qa[kk][0] = qa_h2(ra[k0], ra[k0 + 1]);
      qa[kk][1] = vb8 ? qa_h2(rb[k0], rb[k0 + 1]) : 0u;
      qa[kk][2] = qa_h2(ra[k0 + 8], ra[k0 + 9]);
      qa[kk][3] = vb8 ? qa_h2(rb[k0 + 8], rb[k0 + 9]) : 0u;
    }
  }
  if (tid < 16) {
    mrow[tid] = -INFINITY;
    lrow[tid] = 0.f;
  }
  float o[4][4];  // PV: warp w -> dims 32 w.., 4 n-tiles of 8
#pragma unroll
  for (int j = 0; j < 4; j++) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;
  for (int cb = c0; cb < c1; cb += QA_TILE) {
    const int nc = min(QA_TILE, c1 - cb);
    __syncthreads();
    if (!ks) {  // f16: 32 rows x 512 B of K and of V = 2 x 1024 16-byte chunks, 4 + 4 per thread
      const __half *kb = (const __half *)kc + hb0 * QA_D, *vb = (const __half *)vc + hb0 * QA_D;
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const int ch = tid + 256 * i, row = ch >> 5, col = (ch & 31) * 8;
        uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
        if (row < nc) {
          const size_t cell = (size_t)__ldg(ids + cb + row);
          kv = __ldg((const uint4 *)(kb + cell * QA_D + col));
          vv = __ldg((const uint4 *)(vb + cell * QA_D + col));
        }
        *(uint4 *)&Ks[row][col] = kv;
        *(uint4 *)&Vs[row][col] = vv;
      }
    } else {  // int8: 32 rows x 256 B = 512 16-byte chunks each, 2 + 2 per thread, 16 halves out per chunk
      const int8_t *kb = (const int8_t *)kc + hb0 * QA_D, *vb = (const int8_t *)vc + hb0 * QA_D;
#pragma unroll
      for (int i = 0; i < 2; i++) {
        const int ch = tid + 256 * i, row = ch >> 4, col = (ch & 15) * 16;
        uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
        float sk = 0.f, sv = 0.f;
        if (row < nc) {
          const size_t cell = (size_t)__ldg(ids + cb + row);
          kv = __ldg((const uint4 *)(kb + cell * QA_D + col));
          vv = __ldg((const uint4 *)(vb + cell * QA_D + col));
          sk = __ldg(ks + hb0 + cell);
          sv = __ldg(vs + hb0 + cell);
        }
        const int8_t *k8 = (const int8_t *)&kv, *v8 = (const int8_t *)&vv;
        __align__(16) __half kh[16], vh[16];
#pragma unroll
        for (int j = 0; j < 16; j++) {
          kh[j] = __float2half((float)k8[j] * sk);
          vh[j] = __float2half((float)v8[j] * sv);
        }
        *(uint4 *)&Ks[row][col] = *(const uint4 *)kh;
        *(uint4 *)&Ks[row][col + 8] = *(const uint4 *)(kh + 8);
        *(uint4 *)&Vs[row][col] = *(const uint4 *)vh;
        *(uint4 *)&Vs[row][col + 8] = *(const uint4 *)(vh + 8);
      }
    }
    __syncthreads();
    {  // S half = Q[16 x 128] K^T[128 x 8 cells]
      float c[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int kk = 0; kk < 8; kk++) {
        const int k0 = dh + 16 * kk + 2 * c4;
        const unsigned b0 = *(const unsigned *)&Ks[nt + gr][k0], b1 = *(const unsigned *)&Ks[nt + gr][k0 + 8];
        qa_mma(c, qa[kk][0], qa[kk][1], qa[kk][2], qa[kk][3], b0, b1);
      }
      S[w >> 2][gr][nt + 2 * c4] = c[0];
      S[w >> 2][gr][nt + 2 * c4 + 1] = c[1];
      S[w >> 2][gr + 8][nt + 2 * c4] = c[2];
      S[w >> 2][gr + 8][nt + 2 * c4 + 1] = c[3];
    }
    __syncthreads();
    // online softmax: warp w owns rows 2w, 2w + 1 (rows >= G are padding), lane = cell
#pragma unroll
    for (int rr = 0; rr < 2; rr++) {
      const int row = 2 * w + rr;
      if (row >= G) {
        Ps[row][lane] = __float2half(0.f);
        if (lane == 0) arow[row] = 1.f;
        continue;
      }
      const float sv = lane < nc ? (S[0][row][lane] + S[1][row][lane]) * (1.f / 16.f) : -INFINITY;
      const float mo = mrow[row], mn = fmaxf(mo, warp_max(sv));
      const float p = lane < nc ? expf(sv - mn) : 0.f;
      const float ps = warp_sum(p);
      Ps[row][lane] = __float2half(p);
      if (lane == 0) {
        const float a = expf(mo - mn);  // mo = -inf on the first tile: 0
        arow[row] = a;
        lrow[row] = lrow[row] * a + ps;
        mrow[row] = mn;
      }
    }
    __syncthreads();
    {  // O = O * alpha + P[16 x 32] V[32 x 32 dims of this warp]
      const float a0 = arow[gr], a1 = arow[gr + 8];
#pragma unroll
      for (int j = 0; j < 4; j++) {
        o[j][0] *= a0;
        o[j][1] *= a0;
        o[j][2] *= a1;
        o[j][3] *= a1;
      }
#pragma unroll
      for (int kk = 0; kk < 2; kk++) {
        const int k0 = 16 * kk + 2 * c4;
        const unsigned pa0 = *(const unsigned *)&Ps[gr][k0], pa1 = *(const unsigned *)&Ps[gr + 8][k0];
        const unsigned pa2 = *(const unsigned *)&Ps[gr][k0 + 8], pa3 = *(const unsigned *)&Ps[gr + 8][k0 + 8];
#pragma unroll
        for (int j = 0; j < 4; j++) {
          const int dn = 32 * w + 8 * j + gr;
          const __half2 b0 = __halves2half2(Vs[k0][dn], Vs[k0 + 1][dn]);
          const __half2 b1 = __halves2half2(Vs[k0 + 8][dn], Vs[k0 + 9][dn]);
          qa_mma(o[j], pa0, pa1, pa2, pa3, *(const unsigned *)&b0, *(const unsigned *)&b1);
        }
      }
    }
  }
  __syncthreads();
  // C fragment: rows gr (o[j][0..1]) and gr + 8 (o[j][2..3]), dims 32 w + 8 j + 2 c4 (+1)
#pragma unroll
  for (int hrow = 0; hrow < 2; hrow++) {
    const int row = gr + 8 * hrow;
    if (row >= G) continue;
    const int h = g * G + row;
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const int d = 32 * w + 8 * j + 2 * c4;
      const float v0 = o[j][2 * hrow], v1 = o[j][2 * hrow + 1];
      if (ns == 1) {
        const float il = lrow[row] > 0.f ? 1.f / lrow[row] : 0.f;
        const size_t oi = (size_t)t * HD + h * QA_D + d;
        out[oi] = v0 * il * gate[oi];
        out[oi + 1] = v1 * il * gate[oi + 1];
      } else {
        float *pp = part + ((((size_t)t * QA_HKV + g) * ns + s) * G + row) * QA_D + d;
        pp[0] = v0;
        pp[1] = v1;
      }
    }
  }
  if (ns > 1 && tid < G) {
    float *m2 = ml + ((((size_t)t * QA_HKV + g) * ns + s) * G + tid) * 2;
    m2[0] = mrow[tid];
    m2[1] = lrow[tid];
  }
}

extern "C" __global__ void __launch_bounds__(256) qwen_attn(const float *q, const void *kc, const void *vc, int cap,
                                                           const int *idx, const int *nsel, const float *gate,
                                                           float *out, float *part, float *ml, const float *ks,
                                                           const float *vs) {
  pdl_entry();
  qwen_attn_body<false, 24>(q, kc, vc, cap, idx, nsel, gate, out, part, ml, ks, vs);
}

extern "C" __global__ void __launch_bounds__(256) qwen_attn_hq16(const float *q, const void *kc, const void *vc, int cap,
                                                                const int *idx, const int *nsel, const float *gate,
                                                                float *out, float *part, float *ml, const float *ks,
                                                                const float *vs) {
  pdl_entry();
  qwen_attn_body<false, 16>(q, kc, vc, cap, idx, nsel, gate, out, part, ml, ks, vs);
}

// QW_ATTN_DECODE_OPT: skip Q load/convert and dead 24 KB part zero stores when a split has 0 KV tiles (c0 >= c1).
extern "C" __global__ void __launch_bounds__(256) qwen_attn_opt(const float *q, const void *kc, const void *vc, int cap,
                                                               const int *idx, const int *nsel, const float *gate,
                                                               float *out, float *part, float *ml, const float *ks,
                                                               const float *vs) {
  pdl_entry();
  qwen_attn_body<true, 24>(q, kc, vc, cap, idx, nsel, gate, out, part, ml, ks, vs);
}

extern "C" __global__ void __launch_bounds__(256) qwen_attn_opt_hq16(const float *q, const void *kc, const void *vc, int cap,
                                                                    const int *idx, const int *nsel, const float *gate,
                                                                    float *out, float *part, float *ml, const float *ks,
                                                                    const float *vs) {
  pdl_entry();
  qwen_attn_body<true, 16>(q, kc, vc, cap, idx, nsel, gate, out, part, ml, ks, vs);
}

// merge the splits of qwen_attn: out[t][h][d] = sum_s e^(m_s - M) O_s / sum_s e^(m_s - M) l_s * gate.
// grid (HQ, T), block 256, nsplit <= 64.
template <int HQ>
__device__ __forceinline__ void qwen_attn_combine_body(const float *part, const float *ml, int nsplit, const float *gate,
                                                       float *out) {
  constexpr int G = HQ / QA_HKV, HD = HQ * QA_D;
  const int h = blockIdx.x, t = blockIdx.y, d = threadIdx.x, g = h / G, row = h % G;
  const size_t base = ((size_t)t * QA_HKV + g) * nsplit;
  float M = -INFINITY;
  for (int s = 0; s < nsplit; s++) M = fmaxf(M, ml[((base + s) * G + row) * 2]);
  float L = 0.f, O = 0.f;
  for (int s = 0; s < nsplit; s++) {
    const float m = ml[((base + s) * G + row) * 2];
    if (m == -INFINITY) continue;
    const float e = expf(m - M);
    L += e * ml[((base + s) * G + row) * 2 + 1];
    O += e * part[((base + s) * G + row) * QA_D + d];
  }
  const size_t oi = (size_t)t * HD + h * QA_D + d;
  out[oi] = (L > 0.f ? O / L : 0.f) * gate[oi];
}

extern "C" __global__ void qwen_attn_combine(const float *part, const float *ml, int nsplit, const float *gate,
                                             float *out) {
  pdl_entry();
  qwen_attn_combine_body<24>(part, ml, nsplit, gate, out);
}

extern "C" __global__ void qwen_attn_combine_hq16(const float *part, const float *ml, int nsplit, const float *gate,
                                                  float *out) {
  pdl_entry();
  qwen_attn_combine_body<16>(part, ml, nsplit, gate, out);
}

// QW_ATTN_DECODE_OPT: compute M, ef[s] = expf(m_s - M), active split list, and exact sequential L once in warp 0;
// all 256 threads accumulate O in exact ascending split order and divide O / L (100% bit-exact to qwen_attn_combine).
template <int HQ>
__device__ __forceinline__ void qwen_attn_combine_opt_body(const float *part, const float *ml, int nsplit,
                                                           const float *gate, float *out) {
  constexpr int G = HQ / QA_HKV, HD = HQ * QA_D;
  __shared__ float ef[64], ls[64], aef[64], sL;
  __shared__ int act[64], snact;
  const int h = blockIdx.x, t = blockIdx.y, d = threadIdx.x, g = h / G, row = h % G;
  const size_t base = ((size_t)t * QA_HKV + g) * nsplit;
  if (d < 32) {
    float M = -INFINITY;
    for (int s = d; s < nsplit; s += 32) M = fmaxf(M, ml[((base + s) * G + row) * 2]);
    M = warp_max(M);
    for (int s = d; s < nsplit; s += 32) {
      const size_t idx = ((base + s) * G + row) * 2;
      const float m = ml[idx];
      ef[s] = (m == -INFINITY) ? -1.f : expf(m - M);
      ls[s] = (m == -INFINITY) ? 0.f : ml[idx + 1];
    }
    __syncwarp();
    if (d == 0) {
      float L = 0.f;
      int nact = 0;
      for (int s = 0; s < nsplit; s++) {
        const float e = ef[s];
        if (e < 0.f) continue;
        L += e * ls[s];
        act[nact] = s;
        aef[nact] = e;
        nact++;
      }
      sL = L;
      snact = nact;
    }
  }
  __syncthreads();
  float O = 0.f;
  const int nact = snact;
  for (int i = 0; i < nact; i++) {
    O += aef[i] * part[((base + act[i]) * G + row) * QA_D + d];
  }
  const float L = sL;
  const size_t oi = (size_t)t * HD + h * QA_D + d;
  out[oi] = (L > 0.f ? O / L : 0.f) * gate[oi];
}

extern "C" __global__ void __launch_bounds__(256) qwen_attn_combine_opt(const float *part, const float *ml, int nsplit,
                                                                        const float *gate, float *out) {
  pdl_entry();
  qwen_attn_combine_opt_body<24>(part, ml, nsplit, gate, out);
}

extern "C" __global__ void __launch_bounds__(256) qwen_attn_combine_opt_hq16(const float *part, const float *ml, int nsplit,
                                                                             const float *gate, float *out) {
  pdl_entry();
  qwen_attn_combine_opt_body<16>(part, ml, nsplit, gate, out);
}

// ---------------------------------------------------------------- 7. [prefill] attention per group of tokens
// TG consecutive tokens (a group: 8, or 4) share one pass over the union of their selected cells instead of one gather
// per token: qwen_attn_union builds the union (ascending cells) and per union cell the group's tokens that selected it
// (bit j: token t0 + j); qwen_attn_grp8 (int8 KV) / qwen_attn_grp16 (f16 KV) gather each tile of QG_CH union cells
// once for the group (int8 K as exact f16 integers, its row scale applied to S; int8 V times its f16 row scale), then
// warp j runs token t0 + j's 12 query heads of the kv head (an m16 tile, rows 12..15 zero) over the tile: S = Q K^T
// (f16 tensor cores, f32, two mma chains), the cells the token did not select at -inf, online softmax in registers (O
// rescaled only when a row maximum moved), O += P V; 16-cell column blocks of no selected cell are skipped. Groups of
// 4 (_4): two warps a token, each over one 16-cell half of every tile, merged at the end (a smaller union: 8 tokens
// make each token's MMA work ~3x its own cells at 119k tokens).
// qwen_attn's per-token math in another rounding and summation order (tiles of union cells).
#define QG_CH 32
#define QG_P (QA_D + 8)       // smem row pitch (halves): 528 bytes, ldmatrix rows on distinct banks

// grid ceil(T / gt) (gt tokens a group, <= 8), block 1024, dynamic smem 6 nw bytes with nw = ceil((pos0 + T) / 32)
// (bitmap words covering every selected cell, then per word the union cells before it as u16: at most 8 x 2051; 98,304
// bytes at 524,288 cells). ucell i32 [group][gt * 2051] the union ascending, umask u8 [group][gt * 2051] the tokens'
// bits, ucnt [group] the union's size.
extern "C" __global__ void __launch_bounds__(1024) qwen_attn_union(const int *idx, const int *nsel, int T, int nw,
                                                                  int *ucell, uint8_t *umask, int *ucnt, int gt) {
  pdl_entry();
  extern __shared__ unsigned qu_sm[];
  unsigned *bm = qu_sm;
  unsigned short *pre = (unsigned short *)(qu_sm + nw);
  __shared__ int scan[32];
  const int grp = blockIdx.x, t0 = grp * gt, nt = min(gt, T - t0), tid = threadIdx.x;
  int *uc = ucell + (size_t)grp * gt * QSA_W;
  unsigned *um = (unsigned *)(umask + (size_t)grp * gt * QSA_W);
  for (int i = tid; i < nw; i += 1024) bm[i] = 0u;
  __syncthreads();
  for (int j = 0; j < nt; j++) {
    const int *l = idx + (size_t)(t0 + j) * QSA_W, n = nsel[t0 + j];
    for (int i = tid; i < n; i += 1024) {
      const int c = __ldg(l + i);
      atomicOr(&bm[c >> 5], 1u << (c & 31));
    }
  }
  __syncthreads();
  // the union in ascending order: each thread compacts its run of words; pre[w] = union cells before word w
  const int per = (nw + 1023) / 1024, w0 = min(nw, tid * per), w1 = min(nw, w0 + per);
  int cnt = 0;
  for (int w = w0; w < w1; w++) cnt += __popc(bm[w]);
  int tot;
  int o = qa_scan1024(cnt, scan, &tot);
  for (int w = w0; w < w1; w++) {
    pre[w] = (unsigned short)o;
    unsigned b = bm[w];
    while (b) {
      const int bit = __ffs(b) - 1;
      b &= b - 1;
      uc[o++] = 32 * w + bit;
    }
  }
  for (int i = tid; i < (tot + 3) / 4; i += 1024) um[i] = 0u;
  if (tid == 0) ucnt[grp] = tot;
  __syncthreads();
  for (int j = 0; j < nt; j++) {
    const int *l = idx + (size_t)(t0 + j) * QSA_W, n = nsel[t0 + j];
    for (int i = tid; i < n; i += 1024) {
      const int c = __ldg(l + i), w = c >> 5;
      const int u = pre[w] + __popc(bm[w] & ((1u << (c & 31)) - 1u));
      atomicOr(um + (u >> 2), (1u << j) << (8 * (u & 3)));
    }
  }
}

__device__ __forceinline__ void qa_ldsm4(unsigned (&r)[4], const void *p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"((unsigned)__cvta_generic_to_shared(p))
               : "memory");
}
__device__ __forceinline__ void qa_ldsm4t(unsigned (&r)[4], const void *p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"((unsigned)__cvta_generic_to_shared(p))
               : "memory");
}

// dynamic shared memory of qwen_attn_grp* for groups of TG: the group's queries (12 rows a token) and a zero row, one K
// and one V tile (f16; int8 caches: K as the int8 values exactly, V times its row scale in f16), the tile's cell masks,
// K row scales
#define QG_SMEM(TG) (((TG) * QA_G + 1 + 2 * QG_CH) * QG_P * 2 + QG_CH * 8)

// 16 int8 values -> 16 f16 (exact: 1024 + (x + 128) by byte permutation, minus 1152)
__device__ __forceinline__ void qg_i8_h16(const uint4 &x, uint4 &lo, uint4 &hi) {
  const unsigned w[4] = {x.x ^ 0x80808080u, x.y ^ 0x80808080u, x.z ^ 0x80808080u, x.w ^ 0x80808080u};
  unsigned r[8];
  const __half2 bias = __halves2half2(__ushort_as_half(0x6480u), __ushort_as_half(0x6480u));  // 1152
#pragma unroll
  for (int i = 0; i < 4; i++) {
    unsigned a = __byte_perm(w[i], 0x64646464u, 0x4140u), b = __byte_perm(w[i], 0x64646464u, 0x4342u);
    __half2 ha = __hsub2(*(__half2 *)&a, bias), hb = __hsub2(*(__half2 *)&b, bias);
    r[2 * i] = *(unsigned *)&ha;
    r[2 * i + 1] = *(unsigned *)&hb;
  }
  lo = make_uint4(r[0], r[1], r[2], r[3]);
  hi = make_uint4(r[4], r[5], r[6], r[7]);
}

// TG tokens a group (8 or 4), 8 / TG warps a token: with 2, warp (token, half) takes the 16-cell half `half` of every
// tile (its own online softmax over those cells), and the halves merge at the end (split-K)
template <bool I8, int TG, int HQ = 24>
__device__ __forceinline__ void qg_body(const float *q, const void *kc, const void *vc, int cap, const int *ucell,
                                        const uint8_t *umask, const int *ucnt, int T, const float *gate, float *out,
                                        const float *ks, const float *vs) {
  constexpr int G = HQ / QA_HKV, HD = HQ * QA_D;
  constexpr int WPT = 8 / TG, NH = 2 / WPT;  // warps per token, 16-cell halves per warp
  extern __shared__ __align__(16) unsigned char qg_raw[];
  __half(*sq)[QG_P] = (__half(*)[QG_P])qg_raw;  // [TG * G + 1][QG_P]
  __half(*sk)[QG_P] = sq + TG * G + 1;          // [QG_CH][QG_P]
  __half(*sv)[QG_P] = sk + QG_CH;               // [QG_CH][QG_P]
  unsigned *smk = (unsigned *)(sv + QG_CH);     // [QG_CH]
  float *sks = (float *)(smk + QG_CH);          // [QG_CH] K row scales (int8; f16: 1)
  const int grp = blockIdx.x, g = blockIdx.y, tid = threadIdx.x, w = tid >> 5, lane = tid & 31, gr = lane >> 2, c4 = lane & 3;
  const int tk = w / WPT, hf = w % WPT;
  const int t0 = grp * TG, nt = min(TG, T - t0), U = ucnt[grp];
  const int *cells = ucell + (size_t)grp * TG * QSA_W;
  const uint8_t *msks = umask + (size_t)grp * TG * QSA_W;
  const size_t hb0 = (size_t)g * cap;
  for (int i = tid; i < TG * G * (QA_D / 2); i += 256) {
    const int r = i / (QA_D / 2), d = 2 * (i % (QA_D / 2)), tr = r / G;
    const float2 x = tr < nt ? *(const float2 *)(q + ((size_t)(t0 + tr) * HQ + g * G + r % G) * QA_D + d) : make_float2(0.f, 0.f);
    *(__half2 *)&sq[r][d] = __floats2half2_rn(x.x, x.y);
  }
  for (int i = tid; i < QA_D / 2; i += 256) *(__half2 *)&sq[TG * G][2 * i] = __floats2half2_rn(0.f, 0.f);
  // the next tile's rows in registers: per thread NCH 16-byte pieces of K and of V (int8: 16 values, f16: 8)
  constexpr int NCH = I8 ? 2 : 4;
  uint4 rk[NCH], rv[NCH];
  float fk[NCH], fv[NCH];
  unsigned rm = 0u;
  auto fetch = [&](int cb) {
    const int nc = min(QG_CH, U - cb);
#pragma unroll
    for (int i = 0; i < NCH; i++) {
      const int ch = tid + 256 * i, row = I8 ? ch >> 4 : ch >> 5, col = I8 ? (ch & 15) * 16 : (ch & 31) * 8;
      rk[i] = rv[i] = make_uint4(0u, 0u, 0u, 0u);
      fk[i] = fv[i] = 0.f;
      if (row < nc) {
        const size_t cell = (size_t)__ldg(cells + cb + row);
        if (I8) {
          rk[i] = __ldg((const uint4 *)((const int8_t *)kc + (hb0 + cell) * QA_D + col));
          rv[i] = __ldg((const uint4 *)((const int8_t *)vc + (hb0 + cell) * QA_D + col));
          fk[i] = __ldg(ks + hb0 + cell);
          fv[i] = __ldg(vs + hb0 + cell);
        } else {
          rk[i] = __ldg((const uint4 *)((const __half *)kc + (hb0 + cell) * QA_D + col));
          rv[i] = __ldg((const uint4 *)((const __half *)vc + (hb0 + cell) * QA_D + col));
        }
      }
    }
    if (tid < QG_CH) rm = tid < nc ? (unsigned)__ldg(msks + cb + tid) : 0u;
  };
  auto store = [&]() {
#pragma unroll
    for (int i = 0; i < NCH; i++) {
      const int ch = tid + 256 * i, row = I8 ? ch >> 4 : ch >> 5, col = I8 ? (ch & 15) * 16 : (ch & 31) * 8;
      if (I8) {
        uint4 a, b;
        qg_i8_h16(rk[i], a, b);
        *(uint4 *)&sk[row][col] = a;
        *(uint4 *)&sk[row][col + 8] = b;
        qg_i8_h16(rv[i], a, b);
        const __half2 vs2 = __float2half2_rn(fv[i]);
        unsigned *pa = (unsigned *)&a, *pb = (unsigned *)&b;
#pragma unroll
        for (int j = 0; j < 4; j++) {
          __half2 x = __hmul2(*(__half2 *)&pa[j], vs2), y = __hmul2(*(__half2 *)&pb[j], vs2);
          pa[j] = *(unsigned *)&x;
          pb[j] = *(unsigned *)&y;
        }
        *(uint4 *)&sv[row][col] = a;
        *(uint4 *)&sv[row][col + 8] = b;
        if ((ch & 15) == 0) sks[row] = fk[i];
      } else {
        *(uint4 *)&sk[row][col] = rk[i];
        *(uint4 *)&sv[row][col] = rv[i];
        if ((ch & 31) == 0) sks[row] = 1.f;
      }
    }
    if (tid < QG_CH) smk[tid] = rm;
  };
  float o[32][4];  // O: rows gr / gr + 8 of the warp's tile, dims 8 j + 2 c4 (+1)
#pragma unroll
  for (int j = 0; j < 32; j++) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;
  float mrow[2] = {-INFINITY, -INFINITY}, lrow[2] = {0.f, 0.f};
  const bool live = tk < nt;
  const int lr = lane & 7, lq = (lane >> 3) & 1, lh = lane >> 4;
  // ldmatrix rows of the A fragments: tile row lr + 8 lq (rows G..15: the zero row), k half lh
  const __half *qrow = lr + 8 * lq < G ? &sq[tk * G + lr + 8 * lq][8 * lh] : &sq[TG * G][8 * lh];
  fetch(0);
  for (int cb = 0; cb < U; cb += QG_CH) {
    __syncthreads();  // the last tile's readers are done
    store();
    __syncthreads();
    if (cb + QG_CH < U) fetch(cb + QG_CH);
    if (!live) continue;
    // bit c: the token selected tile cell c (two warps a token: only this warp's half)
    const unsigned wm = __ballot_sync(0xffffffffu, (smk[lane] >> tk) & 1u) & (WPT == 1 ? 0xFFFFFFFFu : 0xFFFFu << (16 * hf));
    if (!wm) continue;
    const int cbase = WPT == 1 ? 0 : 16 * hf;  // the first cell of s[0]
    float s[2 * NH][4], s2[2 * NH][4];  // S: n-tile n = cells cbase + 8 n.., rows gr (0, 1) / gr + 8 (2, 3), cells
                                       // cbase + 8 n + 2 c4 (+1); s2 the odd k steps' partial sums (two mma chains)
#pragma unroll
    for (int n = 0; n < 2 * NH; n++) s[n][0] = s[n][1] = s[n][2] = s[n][3] = s2[n][0] = s2[n][1] = s2[n][2] = s2[n][3] = 0.f;
#pragma unroll
    for (int kk = 0; kk < QA_D / 16; kk++) {
      unsigned a[4];
      qa_ldsm4(a, qrow + 16 * kk);
#pragma unroll
      for (int hp = 0; hp < NH; hp++) {
        const int np = cbase / 16 + hp;
        if (!((wm >> (16 * np)) & 0xFFFFu)) continue;
        unsigned b[4];
        qa_ldsm4(b, &sk[16 * np + lr + 8 * lh][16 * kk + 8 * lq]);
        qa_mma((kk & 1) ? s2[2 * hp] : s[2 * hp], a[0], a[1], a[2], a[3], b[0], b[1]);
        qa_mma((kk & 1) ? s2[2 * hp + 1] : s[2 * hp + 1], a[0], a[1], a[2], a[3], b[2], b[3]);
      }
    }
    float mx0 = -INFINITY, mx1 = -INFINITY, kv[2 * NH][2];  // kv: the K row scales / 16 of this thread's columns
#pragma unroll
    for (int n = 0; n < 2 * NH; n++) {
      kv[n][0] = sks[cbase + 8 * n + 2 * c4] * (1.f / 16.f);
      kv[n][1] = sks[cbase + 8 * n + 2 * c4 + 1] * (1.f / 16.f);
    }
#pragma unroll
    for (int n = 0; n < 2 * NH; n++)
#pragma unroll
      for (int e = 0; e < 4; e++) {
        const float x = (wm >> (cbase + 8 * n + 2 * c4 + (e & 1))) & 1u ? (s[n][e] + s2[n][e]) * kv[n][e & 1] : -INFINITY;
        s[n][e] = x;
        if (e < 2) mx0 = fmaxf(mx0, x);
        else mx1 = fmaxf(mx1, x);
      }
#pragma unroll
    for (int x = 1; x < 4; x <<= 1) {
      mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, x));
      mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, x));
    }
    // every row of the warp has a selected cell in the tile (wm != 0): the new maxima are finite
    const float mn0 = fmaxf(mrow[0], mx0), mn1 = fmaxf(mrow[1], mx1);
    const float al0 = expf(mrow[0] - mn0), al1 = expf(mrow[1] - mn1);  // the first tile: exp(-inf) = 0
    mrow[0] = mn0;
    mrow[1] = mn1;
    float ps0 = 0.f, ps1 = 0.f;
#pragma unroll
    for (int n = 0; n < 2 * NH; n++)
#pragma unroll
      for (int e = 0; e < 4; e++) {
        const float p = expf(s[n][e] - (e < 2 ? mn0 : mn1));
        s[n][e] = p;
        if (e < 2) ps0 += p;
        else ps1 += p;
      }
    lrow[0] = lrow[0] * al0 + ps0;
    lrow[1] = lrow[1] * al1 + ps1;
    if (__any_sync(0xffffffffu, al0 != 1.f || al1 != 1.f)) {  // no row's maximum moved: O unchanged (exact)
#pragma unroll
      for (int j = 0; j < 32; j++) {
        o[j][0] *= al0;
        o[j][1] *= al0;
        o[j][2] *= al1;
        o[j][3] *= al1;
      }
    }
#pragma unroll
    for (int hp = 0; hp < NH; hp++) {  // cells 16 np.. (S n-tiles 2 hp, 2 hp + 1 as the A fragment)
      const int np = cbase / 16 + hp;
      if (!((wm >> (16 * np)) & 0xFFFFu)) continue;
      const unsigned pa0 = qa_h2(s[2 * hp][0], s[2 * hp][1]), pa1 = qa_h2(s[2 * hp][2], s[2 * hp][3]);
      const unsigned pa2 = qa_h2(s[2 * hp + 1][0], s[2 * hp + 1][1]), pa3 = qa_h2(s[2 * hp + 1][2], s[2 * hp + 1][3]);
#pragma unroll
      for (int jp = 0; jp < 16; jp++) {
        unsigned b[4];
        qa_ldsm4t(b, &sv[16 * np + lr + 8 * lq][16 * jp + 8 * lh]);
        qa_mma(o[2 * jp], pa0, pa1, pa2, pa3, b[0], b[1]);
        qa_mma(o[2 * jp + 1], pa0, pa1, pa2, pa3, b[2], b[3]);
      }
    }
  }
  float l0 = lrow[0], l1 = lrow[1];
#pragma unroll
  for (int x = 1; x < 4; x <<= 1) {
    l0 += __shfl_xor_sync(0xffffffffu, l0, x);
    l1 += __shfl_xor_sync(0xffffffffu, l1, x);
  }
  if (WPT == 2) {
    // split-K merge: warp (token, 1) leaves its m, l and O in shared memory (the tiles are done), warp (token, 0) adds
    // them to its own: per token O [12][256], m [12], l [12]
    __syncthreads();
    float *mb = (float *)qg_raw + (size_t)tk * (G * QA_D + 2 * G);
    if (live && hf == 1)
#pragma unroll
      for (int hr = 0; hr < 2; hr++) {
        const int row = gr + 8 * hr;
        if (row >= G) continue;
#pragma unroll
        for (int j = 0; j < 32; j++) *(float2 *)(mb + row * QA_D + 8 * j + 2 * c4) = make_float2(o[j][2 * hr], o[j][2 * hr + 1]);
        if (c4 == 0) {
          mb[G * QA_D + row] = mrow[hr];
          mb[G * QA_D + G + row] = hr ? l1 : l0;
        }
      }
    __syncthreads();
    if (!live || hf == 1) return;
#pragma unroll
    for (int hr = 0; hr < 2; hr++) {
      const int row = gr + 8 * hr;
      if (row >= G) continue;
      const float pm = mb[G * QA_D + row], pl = mb[G * QA_D + G + row], M = fmaxf(mrow[hr], pm);
      const float fa = mrow[hr] == -INFINITY ? 0.f : expf(mrow[hr] - M), fb = pm == -INFINITY ? 0.f : expf(pm - M);
      if (hr) l1 = l1 * fa + pl * fb;
      else l0 = l0 * fa + pl * fb;
#pragma unroll
      for (int j = 0; j < 32; j++) {
        const float2 po = *(const float2 *)(mb + row * QA_D + 8 * j + 2 * c4);
        o[j][2 * hr] = o[j][2 * hr] * fa + po.x * fb;
        o[j][2 * hr + 1] = o[j][2 * hr + 1] * fa + po.y * fb;
      }
    }
  } else if (!live) {
    return;
  }
  const size_t t = t0 + tk;
#pragma unroll
  for (int hr = 0; hr < 2; hr++) {
    const int row = gr + 8 * hr;
    if (row >= G) continue;
    const float l = hr ? l1 : l0, il = l > 0.f ? 1.f / l : 0.f;
    const size_t ob = t * HD + (size_t)(g * G + row) * QA_D;
#pragma unroll
    for (int j = 0; j < 32; j++) {
      const size_t oi = ob + 8 * j + 2 * c4;
      const float2 gt = *(const float2 *)(gate + oi);
      *(float2 *)(out + oi) = make_float2(o[j][2 * hr] * il * gt.x, o[j][2 * hr + 1] * il * gt.y);
    }
  }
}

// grid (ceil(T / TG), 2), block 256, dynamic smem QG_SMEM(TG); the union from qwen_attn_union (groups of TG); out as
// qwen_attn's (nsplit 1): attention output * gate. grp8 / grp16: int8 / f16 KV, groups of 8; _4: groups of 4.
#define QG_KERNEL(NAME, I8, TG, HQ)                                                                                     \
  extern "C" __global__ void __launch_bounds__(256, 1)                                                                  \
      NAME(const float *q, const void *kc, const void *vc, int cap, const int *ucell, const uint8_t *umask,           \
           const int *ucnt, int T, const float *gate, float *out, const float *ks, const float *vs) {                  \
    pdl_entry();                                                                                                        \
    qg_body<I8, TG, HQ>(q, kc, vc, cap, ucell, umask, ucnt, T, gate, out, ks, vs);                                     \
  }
QG_KERNEL(qwen_attn_grp8, true, 8, 24)
QG_KERNEL(qwen_attn_grp16, false, 8, 24)
QG_KERNEL(qwen_attn_grp8_4, true, 4, 24)
QG_KERNEL(qwen_attn_grp16_4, false, 4, 24)
QG_KERNEL(qwen_attn_grp8_hq16, true, 8, 16)
QG_KERNEL(qwen_attn_grp16_hq16, false, 8, 16)
QG_KERNEL(qwen_attn_grp8_4_hq16, true, 4, 16)
QG_KERNEL(qwen_attn_grp16_4_hq16, false, 4, 16)

// QP-06: qg_body with fused f32 -> f16 output (__float2half, bit-identical to qwen_attn_grp* + qwp_f32_f16).
// Kept separate from qg_body so existing qwen_attn_grp* kernels have zero SASS diff.
template <bool I8, int TG, int HQ = 24>
__device__ __forceinline__ void qg_body_f16(const float *q, const void *kc, const void *vc, int cap, const int *ucell,
                                            const uint8_t *umask, const int *ucnt, int T, const float *gate, __half *out,
                                            const float *ks, const float *vs) {
  constexpr int G = HQ / QA_HKV, HD = HQ * QA_D;
  constexpr int WPT = 8 / TG, NH = 2 / WPT;  // warps per token, 16-cell halves per warp
  extern __shared__ __align__(16) unsigned char qg_raw[];
  __half(*sq)[QG_P] = (__half(*)[QG_P])qg_raw;  // [TG * G + 1][QG_P]
  __half(*sk)[QG_P] = sq + TG * G + 1;          // [QG_CH][QG_P]
  __half(*sv)[QG_P] = sk + QG_CH;               // [QG_CH][QG_P]
  unsigned *smk = (unsigned *)(sv + QG_CH);     // [QG_CH]
  float *sks = (float *)(smk + QG_CH);          // [QG_CH] K row scales (int8; f16: 1)
  const int grp = blockIdx.x, g = blockIdx.y, tid = threadIdx.x, w = tid >> 5, lane = tid & 31, gr = lane >> 2, c4 = lane & 3;
  const int tk = w / WPT, hf = w % WPT;
  const int t0 = grp * TG, nt = min(TG, T - t0), U = ucnt[grp];
  const int *cells = ucell + (size_t)grp * TG * QSA_W;
  const uint8_t *msks = umask + (size_t)grp * TG * QSA_W;
  const size_t hb0 = (size_t)g * cap;
  for (int i = tid; i < TG * G * (QA_D / 2); i += 256) {
    const int r = i / (QA_D / 2), d = 2 * (i % (QA_D / 2)), tr = r / G;
    const float2 x = tr < nt ? *(const float2 *)(q + ((size_t)(t0 + tr) * HQ + g * G + r % G) * QA_D + d) : make_float2(0.f, 0.f);
    *(__half2 *)&sq[r][d] = __floats2half2_rn(x.x, x.y);
  }
  for (int i = tid; i < QA_D / 2; i += 256) *(__half2 *)&sq[TG * G][2 * i] = __floats2half2_rn(0.f, 0.f);
  constexpr int NCH = I8 ? 2 : 4;
  uint4 rk[NCH], rv[NCH];
  float fk[NCH], fv[NCH];
  unsigned rm = 0u;
  auto fetch = [&](int cb) {
    const int nc = min(QG_CH, U - cb);
#pragma unroll
    for (int i = 0; i < NCH; i++) {
      const int ch = tid + 256 * i, row = I8 ? ch >> 4 : ch >> 5, col = I8 ? (ch & 15) * 16 : (ch & 31) * 8;
      rk[i] = rv[i] = make_uint4(0u, 0u, 0u, 0u);
      fk[i] = fv[i] = 0.f;
      if (row < nc) {
        const size_t cell = (size_t)__ldg(cells + cb + row);
        if (I8) {
          rk[i] = __ldg((const uint4 *)((const int8_t *)kc + (hb0 + cell) * QA_D + col));
          rv[i] = __ldg((const uint4 *)((const int8_t *)vc + (hb0 + cell) * QA_D + col));
          fk[i] = __ldg(ks + hb0 + cell);
          fv[i] = __ldg(vs + hb0 + cell);
        } else {
          rk[i] = __ldg((const uint4 *)((const __half *)kc + (hb0 + cell) * QA_D + col));
          rv[i] = __ldg((const uint4 *)((const __half *)vc + (hb0 + cell) * QA_D + col));
        }
      }
    }
    if (tid < QG_CH) rm = tid < nc ? (unsigned)__ldg(msks + cb + tid) : 0u;
  };
  auto store = [&]() {
#pragma unroll
    for (int i = 0; i < NCH; i++) {
      const int ch = tid + 256 * i, row = I8 ? ch >> 4 : ch >> 5, col = I8 ? (ch & 15) * 16 : (ch & 31) * 8;
      if (I8) {
        uint4 a, b;
        qg_i8_h16(rk[i], a, b);
        *(uint4 *)&sk[row][col] = a;
        *(uint4 *)&sk[row][col + 8] = b;
        qg_i8_h16(rv[i], a, b);
        const __half2 vs2 = __float2half2_rn(fv[i]);
        unsigned *pa = (unsigned *)&a, *pb = (unsigned *)&b;
#pragma unroll
        for (int j = 0; j < 4; j++) {
          __half2 x = __hmul2(*(__half2 *)&pa[j], vs2), y = __hmul2(*(__half2 *)&pb[j], vs2);
          pa[j] = *(unsigned *)&x;
          pb[j] = *(unsigned *)&y;
        }
        *(uint4 *)&sv[row][col] = a;
        *(uint4 *)&sv[row][col + 8] = b;
        if ((ch & 15) == 0) sks[row] = fk[i];
      } else {
        *(uint4 *)&sk[row][col] = rk[i];
        *(uint4 *)&sv[row][col] = rv[i];
        if ((ch & 31) == 0) sks[row] = 1.f;
      }
    }
    if (tid < QG_CH) smk[tid] = rm;
  };
  float o[32][4];
#pragma unroll
  for (int j = 0; j < 32; j++) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;
  float mrow[2] = {-INFINITY, -INFINITY}, lrow[2] = {0.f, 0.f};
  const bool live = tk < nt;
  const int lr = lane & 7, lq = (lane >> 3) & 1, lh = lane >> 4;
  const __half *qrow = lr + 8 * lq < G ? &sq[tk * G + lr + 8 * lq][8 * lh] : &sq[TG * G][8 * lh];
  fetch(0);
  for (int cb = 0; cb < U; cb += QG_CH) {
    __syncthreads();
    store();
    __syncthreads();
    if (cb + QG_CH < U) fetch(cb + QG_CH);
    if (!live) continue;
    const unsigned wm = __ballot_sync(0xffffffffu, (smk[lane] >> tk) & 1u) & (WPT == 1 ? 0xFFFFFFFFu : 0xFFFFu << (16 * hf));
    if (!wm) continue;
    const int cbase = WPT == 1 ? 0 : 16 * hf;
    float s[2 * NH][4], s2[2 * NH][4];
#pragma unroll
    for (int n = 0; n < 2 * NH; n++) s[n][0] = s[n][1] = s[n][2] = s[n][3] = s2[n][0] = s2[n][1] = s2[n][2] = s2[n][3] = 0.f;
#pragma unroll
    for (int kk = 0; kk < QA_D / 16; kk++) {
      unsigned a[4];
      qa_ldsm4(a, qrow + 16 * kk);
#pragma unroll
      for (int hp = 0; hp < NH; hp++) {
        const int np = cbase / 16 + hp;
        if (!((wm >> (16 * np)) & 0xFFFFu)) continue;
        unsigned b[4];
        qa_ldsm4(b, &sk[16 * np + lr + 8 * lh][16 * kk + 8 * lq]);
        qa_mma((kk & 1) ? s2[2 * hp] : s[2 * hp], a[0], a[1], a[2], a[3], b[0], b[1]);
        qa_mma((kk & 1) ? s2[2 * hp + 1] : s[2 * hp + 1], a[0], a[1], a[2], a[3], b[2], b[3]);
      }
    }
    float mx0 = -INFINITY, mx1 = -INFINITY, kv[2 * NH][2];
#pragma unroll
    for (int n = 0; n < 2 * NH; n++) {
      kv[n][0] = sks[cbase + 8 * n + 2 * c4] * (1.f / 16.f);
      kv[n][1] = sks[cbase + 8 * n + 2 * c4 + 1] * (1.f / 16.f);
    }
#pragma unroll
    for (int n = 0; n < 2 * NH; n++)
#pragma unroll
      for (int e = 0; e < 4; e++) {
        const float x = (wm >> (cbase + 8 * n + 2 * c4 + (e & 1))) & 1u ? (s[n][e] + s2[n][e]) * kv[n][e & 1] : -INFINITY;
        s[n][e] = x;
        if (e < 2) mx0 = fmaxf(mx0, x);
        else mx1 = fmaxf(mx1, x);
      }
#pragma unroll
    for (int x = 1; x < 4; x <<= 1) {
      mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, x));
      mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, x));
    }
    const float mn0 = fmaxf(mrow[0], mx0), mn1 = fmaxf(mrow[1], mx1);
    const float al0 = expf(mrow[0] - mn0), al1 = expf(mrow[1] - mn1);
    mrow[0] = mn0;
    mrow[1] = mn1;
    float ps0 = 0.f, ps1 = 0.f;
#pragma unroll
    for (int n = 0; n < 2 * NH; n++)
#pragma unroll
      for (int e = 0; e < 4; e++) {
        const float p = expf(s[n][e] - (e < 2 ? mn0 : mn1));
        s[n][e] = p;
        if (e < 2) ps0 += p;
        else ps1 += p;
      }
    lrow[0] = lrow[0] * al0 + ps0;
    lrow[1] = lrow[1] * al1 + ps1;
    if (__any_sync(0xffffffffu, al0 != 1.f || al1 != 1.f)) {
#pragma unroll
      for (int j = 0; j < 32; j++) {
        o[j][0] *= al0;
        o[j][1] *= al0;
        o[j][2] *= al1;
        o[j][3] *= al1;
      }
    }
#pragma unroll
    for (int hp = 0; hp < NH; hp++) {
      const int np = cbase / 16 + hp;
      if (!((wm >> (16 * np)) & 0xFFFFu)) continue;
      const unsigned pa0 = qa_h2(s[2 * hp][0], s[2 * hp][1]), pa1 = qa_h2(s[2 * hp][2], s[2 * hp][3]);
      const unsigned pa2 = qa_h2(s[2 * hp + 1][0], s[2 * hp + 1][1]), pa3 = qa_h2(s[2 * hp + 1][2], s[2 * hp + 1][3]);
#pragma unroll
      for (int jp = 0; jp < 16; jp++) {
        unsigned b[4];
        qa_ldsm4t(b, &sv[16 * np + lr + 8 * lq][16 * jp + 8 * lh]);
        qa_mma(o[2 * jp], pa0, pa1, pa2, pa3, b[0], b[1]);
        qa_mma(o[2 * jp + 1], pa0, pa1, pa2, pa3, b[2], b[3]);
      }
    }
  }
  float l0 = lrow[0], l1 = lrow[1];
#pragma unroll
  for (int x = 1; x < 4; x <<= 1) {
    l0 += __shfl_xor_sync(0xffffffffu, l0, x);
    l1 += __shfl_xor_sync(0xffffffffu, l1, x);
  }
  if (WPT == 2) {
    __syncthreads();
    float *mb = (float *)qg_raw + (size_t)tk * (G * QA_D + 2 * G);
    if (live && hf == 1)
#pragma unroll
      for (int hr = 0; hr < 2; hr++) {
        const int row = gr + 8 * hr;
        if (row >= G) continue;
#pragma unroll
        for (int j = 0; j < 32; j++) *(float2 *)(mb + row * QA_D + 8 * j + 2 * c4) = make_float2(o[j][2 * hr], o[j][2 * hr + 1]);
        if (c4 == 0) {
          mb[G * QA_D + row] = mrow[hr];
          mb[G * QA_D + G + row] = hr ? l1 : l0;
        }
      }
    __syncthreads();
    if (!live || hf == 1) return;
#pragma unroll
    for (int hr = 0; hr < 2; hr++) {
      const int row = gr + 8 * hr;
      if (row >= G) continue;
      const float pm = mb[G * QA_D + row], pl = mb[G * QA_D + G + row], M = fmaxf(mrow[hr], pm);
      const float fa = mrow[hr] == -INFINITY ? 0.f : expf(mrow[hr] - M), fb = pm == -INFINITY ? 0.f : expf(pm - M);
      if (hr) l1 = l1 * fa + pl * fb;
      else l0 = l0 * fa + pl * fb;
#pragma unroll
      for (int j = 0; j < 32; j++) {
        const float2 po = *(const float2 *)(mb + row * QA_D + 8 * j + 2 * c4);
        o[j][2 * hr] = o[j][2 * hr] * fa + po.x * fb;
        o[j][2 * hr + 1] = o[j][2 * hr + 1] * fa + po.y * fb;
      }
    }
  } else if (!live) {
    return;
  }
  const size_t t = t0 + tk;
#pragma unroll
  for (int hr = 0; hr < 2; hr++) {
    const int row = gr + 8 * hr;
    if (row >= G) continue;
    const float l = hr ? l1 : l0, il = l > 0.f ? 1.f / l : 0.f;
    const size_t ob = t * HD + (size_t)(g * G + row) * QA_D;
#pragma unroll
    for (int j = 0; j < 32; j++) {
      const size_t oi = ob + 8 * j + 2 * c4;
      const float2 gt = *(const float2 *)(gate + oi);
      *(__half2 *)(out + oi) = __halves2half2(__float2half(o[j][2 * hr] * il * gt.x), __float2half(o[j][2 * hr + 1] * il * gt.y));
    }
  }
}

#define QG_KERNEL_F16(NAME, I8, TG, HQ)                                                                                 \
  extern "C" __global__ void __launch_bounds__(256, 1)                                                                  \
      NAME(const float *q, const void *kc, const void *vc, int cap, const int *ucell, const uint8_t *umask,           \
           const int *ucnt, int T, const float *gate, __half *out, const float *ks, const float *vs) {                 \
    pdl_entry();                                                                                                        \
    qg_body_f16<I8, TG, HQ>(q, kc, vc, cap, ucell, umask, ucnt, T, gate, out, ks, vs);                                 \
  }
QG_KERNEL_F16(qwen_attn_grp8_f16, true, 8, 24)
QG_KERNEL_F16(qwen_attn_grp16_f16, false, 8, 24)
QG_KERNEL_F16(qwen_attn_grp8_4_f16, true, 4, 24)
QG_KERNEL_F16(qwen_attn_grp16_4_f16, false, 4, 24)
QG_KERNEL_F16(qwen_attn_grp8_f16_hq16, true, 8, 16)
QG_KERNEL_F16(qwen_attn_grp16_f16_hq16, false, 8, 16)
QG_KERNEL_F16(qwen_attn_grp8_4_f16_hq16, true, 4, 16)
QG_KERNEL_F16(qwen_attn_grp16_4_f16_hq16, false, 4, 16)

// ---------------------------------------------------------------- [Q-DEC-4] QW_ATTN_OPT: strided qkv/idx prep
// (eliminates qw_split_rows for T > 1), batched qwen_idx_pool_mt (1 launch instead of T), and multi-token
// histogram + candidate fast path for qwen_idx_score_mt / qwen_idx_cand_mt / qwen_idx_select_mt (T = 2..8).
// Bit-exact to the legacy path (QW_ATTN_OPT=0).

template <int HQ>
__device__ __forceinline__ void qwen_qkv_prep_strided_body(const float *qkv, const float *qnw, const float *knw, int T,
                                                           int pos0, float *q, float *gate, void *kc, void *vc, int cap,
                                                           float *ks, float *vs, const int *dpos, const int *mtab) {
  constexpr int HD = HQ * QA_D, QFD = 2 * HD, LD = QFD + 1024;
  if (dpos) pos0 = *dpos;
  __shared__ float sh[8], row[QA_D];
  const int h = blockIdx.x, t = blockIdx.y, d = threadIdx.x, pos = pos0 + t;
  const float *base = qkv + (size_t)t * LD;
  if (h >= HQ + 2) {
    qa_kv_store(vc, vs, h - (HQ + 2), cap, pos, d, base[QFD + 512 + (h - (HQ + 2)) * QA_D + d], sh);
    return;
  }
  float x;
  const float *w;
  if (h < HQ) {
    x = base[h * 512 + d];
    w = qnw;
    const float gv = base[h * 512 + QA_D + d];
    gate[(size_t)t * HD + h * QA_D + d] = 1.f / (1.f + expf(-gv));
  } else {
    x = base[QFD + (h - HQ) * QA_D + d];
    w = knw;
  }
  const float ss = qa_bsum(x * x, sh);
  row[d] = rsqrtf(ss / QA_D + QA_EPS) * x * w[d];
  __syncthreads();
  const float y = qa_rope(row, d, pos, mtab);
  if (h < HQ) q[((size_t)t * HQ + h) * QA_D + d] = y;
  else qa_kv_store(kc, ks, h - HQ, cap, pos, d, y, sh);
}

extern "C" __global__ void qwen_qkv_prep_strided(const float *qkv, const float *qnw, const float *knw, int T,
                                                 int pos0, float *q, float *gate, void *kc, void *vc, int cap,
                                                 float *ks, float *vs, const int *dpos, const int *mtab) {
  pdl_entry();
  qwen_qkv_prep_strided_body<24>(qkv, qnw, knw, T, pos0, q, gate, kc, vc, cap, ks, vs, dpos, mtab);
}

extern "C" __global__ void qwen_qkv_prep_strided_hq16(const float *qkv, const float *qnw, const float *knw, int T,
                                                      int pos0, float *q, float *gate, void *kc, void *vc, int cap,
                                                      float *ks, float *vs, const int *dpos, const int *mtab) {
  pdl_entry();
  qwen_qkv_prep_strided_body<16>(qkv, qnw, knw, T, pos0, q, gate, kc, vc, cap, ks, vs, dpos, mtab);
}

extern "C" __global__ void qwen_idx_prep_strided(const float *iqk, const float *qnw, int T, int pos0, float *iqo,
                                                 __half *kraw, const int *dpos, const int *mtab) {
  pdl_entry();
  if (dpos) pos0 = *dpos;
  __shared__ float sh[8], row[QI_D];
  const int h = blockIdx.x, t = blockIdx.y, d = threadIdx.x, pos = pos0 + t;
  const float *base = iqk + (size_t)t * 640;
  if (h == QI_H) {
    kraw[(size_t)pos * QI_D + d] = __float2half(base[512 + d]);
    return;
  }
  const float x = base[h * QI_D + d];
  const float ss = qa_bsum(x * x, sh);
  row[d] = rsqrtf(ss / QI_D + QA_EPS) * x * qnw[d];
  __syncthreads();
  iqo[((size_t)t * QI_H + h) * QI_D + d] = qa_rope(row, d, pos, mtab);
}

extern "C" __global__ void qwen_idx_pool_mt(const __half *kraw, const float *knw, float *kblk, int capb,
                                            const int *dpos, const int *mtab) {
  pdl_entry();
  __shared__ float sh[8], row[QI_D];
  const int p1 = dpos[blockIdx.x] + 1;
  if (p1 & 3) return;
  const int b = p1 / 4 - 1, d = threadIdx.x;
  const __half *r = kraw + (size_t)4 * b * QI_D + d;
  float s = __half2float(r[0]) + __half2float(r[QI_D]);
  s += __half2float(r[2 * QI_D]);
  s += __half2float(r[3 * QI_D]);
  s *= 0.25f;
  const float ss = qa_bsum(s * s, sh);
  row[d] = rsqrtf(ss / QI_D + QA_EPS) * s * knw[d];
  __syncthreads();
  kblk[(size_t)d * capb + b] = qa_rope(row, d, 4 * b, mtab);
}

extern "C" __global__ void __launch_bounds__(256) qwen_idx_score_mt(const float *iqo, const float *kblk, int capb,
                                                                    int T, int pos0, float *score, int lds, int all,
                                                                    unsigned *hist, const int *dpos) {
  pdl_entry();
  if (dpos) pos0 = *dpos;
  __shared__ float qs[QI_D][8 * QI_H];
  __shared__ unsigned hs[QA_HB];
  const int t0 = blockIdx.y * 8, nt = min(8, T - t0);
  if (!all && pos0 + t0 + nt <= QSA_W) return;
  const int bb = blockIdx.x * 256, nbt = (pos0 + t0 + nt) / 4;
  if (bb >= nbt) return;
  for (int i = threadIdx.x; i < 8 * QI_H * QI_D; i += 256) {
    const int d = i & (QI_D - 1), th = i >> 7;
    qs[d][th] = th / QI_H < nt ? iqo[(size_t)(t0 * QI_H + th) * QI_D + d] : 0.f;
  }
  __syncthreads();
  const int b = bb + threadIdx.x;
  const bool live = b < nbt;
  float a[8 * QI_H];
#pragma unroll
  for (int j = 0; j < 8 * QI_H; j++) a[j] = 0.f;
  if (live)
    for (int d0 = 0; d0 < QI_D; d0 += 16) {
      float kv[16];
#pragma unroll
      for (int i = 0; i < 16; i++) kv[i] = __ldg(kblk + (size_t)(d0 + i) * capb + b);
#pragma unroll
      for (int i = 0; i < 16; i++) {
        const float4 *qv = (const float4 *)qs[d0 + i];
#pragma unroll
        for (int j = 0; j < 8; j++) {
          const float4 v = qv[j];
          a[4 * j] = fmaf(v.x, kv[i], a[4 * j]);
          a[4 * j + 1] = fmaf(v.y, kv[i], a[4 * j + 1]);
          a[4 * j + 2] = fmaf(v.z, kv[i], a[4 * j + 2]);
          a[4 * j + 3] = fmaf(v.w, kv[i], a[4 * j + 3]);
        }
      }
    }
  float sc_v[8];
#pragma unroll
  for (int j = 0; j < 8; j++) {
    sc_v[j] = 0.f;
    if (live && j < nt && b < (pos0 + t0 + j + 1) / 4) {
      sc_v[j] = ((fmaxf(a[4 * j], 0.f) + fmaxf(a[4 * j + 1], 0.f)) + fmaxf(a[4 * j + 2], 0.f)) + fmaxf(a[4 * j + 3], 0.f);
      score[(size_t)(t0 + j) * lds + b] = sc_v[j];
    }
  }
  if (hist) {
    for (int j = 0; j < nt; j++) {
      if (!all && pos0 + t0 + j + 1 <= QSA_W) continue;
      for (int i = threadIdx.x; i < QA_HB; i += 256) hs[i] = 0;
      __syncthreads();
      if (live && b < (pos0 + t0 + j + 1) / 4) {
        const unsigned bin = qa_key(sc_v[j]) >> 20, grp = __match_any_sync(__activemask(), bin);
        if ((threadIdx.x & 31) == __ffs(grp) - 1) atomicAdd(&hs[bin], __popc(grp));
      }
      __syncthreads();
      unsigned *ht = hist + (size_t)(t0 + j) * (QA_HB + 1);
      for (int i = threadIdx.x; i < QA_HB; i += 256)
        if (hs[i]) atomicAdd(&ht[i], hs[i]);
      __syncthreads();
    }
  }
}

// QW_ATTN_DECODE_OPT: eliminate hs[4096] smem (32 -> 16 KB, 2x occupancy) and all 32K clear/scan loops + 24 barriers
// by warp-coalescing directly into L2-cached ht[bin] via __match_any_sync + atomicAdd (exact integer histogram).
extern "C" __global__ void __launch_bounds__(256) qwen_idx_score_mt_opt(const float *iqo, const float *kblk, int capb,
                                                                        int T, int pos0, float *score, int lds, int all,
                                                                        unsigned *hist, const int *dpos) {
  pdl_entry();
  if (dpos) pos0 = *dpos;
  __shared__ float qs[QI_D][8 * QI_H];
  const int t0 = blockIdx.y * 8, nt = min(8, T - t0);
  if (!all && pos0 + t0 + nt <= QSA_W) return;
  const int bb = blockIdx.x * 256, nbt = (pos0 + t0 + nt) / 4;
  if (bb >= nbt) return;
  for (int i = threadIdx.x; i < 8 * QI_H * QI_D; i += 256) {
    const int d = i & (QI_D - 1), th = i >> 7;
    qs[d][th] = th / QI_H < nt ? iqo[(size_t)(t0 * QI_H + th) * QI_D + d] : 0.f;
  }
  __syncthreads();
  const int b = bb + threadIdx.x;
  const bool live = b < nbt;
  float a[8 * QI_H];
#pragma unroll
  for (int j = 0; j < 8 * QI_H; j++) a[j] = 0.f;
  if (live)
    for (int d0 = 0; d0 < QI_D; d0 += 16) {
      float kv[16];
#pragma unroll
      for (int i = 0; i < 16; i++) kv[i] = __ldg(kblk + (size_t)(d0 + i) * capb + b);
#pragma unroll
      for (int i = 0; i < 16; i++) {
        const float4 *qv = (const float4 *)qs[d0 + i];
#pragma unroll
        for (int j = 0; j < 8; j++) {
          const float4 v = qv[j];
          a[4 * j] = fmaf(v.x, kv[i], a[4 * j]);
          a[4 * j + 1] = fmaf(v.y, kv[i], a[4 * j + 1]);
          a[4 * j + 2] = fmaf(v.z, kv[i], a[4 * j + 2]);
          a[4 * j + 3] = fmaf(v.w, kv[i], a[4 * j + 3]);
        }
      }
    }
  float sc_v[8];
#pragma unroll
  for (int j = 0; j < 8; j++) {
    sc_v[j] = 0.f;
    if (live && j < nt && b < (pos0 + t0 + j + 1) / 4) {
      sc_v[j] = ((fmaxf(a[4 * j], 0.f) + fmaxf(a[4 * j + 1], 0.f)) + fmaxf(a[4 * j + 2], 0.f)) + fmaxf(a[4 * j + 3], 0.f);
      score[(size_t)(t0 + j) * lds + b] = sc_v[j];
    }
  }
  if (hist) {
    for (int j = 0; j < nt; j++) {
      if (!all && pos0 + t0 + j + 1 <= QSA_W) continue;
      if (live && b < (pos0 + t0 + j + 1) / 4) {
        unsigned *ht = hist + (size_t)(t0 + j) * (QA_HB + 1);
        const unsigned bin = qa_key(sc_v[j]) >> 20, grp = __match_any_sync(__activemask(), bin);
        if ((threadIdx.x & 31) == __ffs(grp) - 1) atomicAdd(&ht[bin], __popc(grp));
      }
    }
  }
}

extern "C" __global__ void __launch_bounds__(256) qwen_idx_cand_mt(const float *score, int lds, int pos0,
                                                                   unsigned *hist, unsigned *cand, const int *dpos) {
  pdl_entry();
  if (dpos) pos0 = *dpos;
  __shared__ int scan[32], sbin, sacc;
  const int t = blockIdx.y, nvis = pos0 + t + 1;
  if (nvis <= QSA_W) return;
  unsigned *ht = hist + (size_t)t * (QA_HB + 1);
  unsigned *ct = cand + (size_t)t * (2 * QA_CAND);
  const float *st = score + (size_t)t * lds;
  QA_BUDGET(nvis)
  qa_hist_threshold(ht, need, scan, &sbin, &sacc, false);
  const unsigned lo = (unsigned)sbin << 20;
  for (int b0 = blockIdx.x * 256 + threadIdx.x; b0 < nb; b0 += gridDim.x * 2048) {
    unsigned kk[8];
#pragma unroll
    for (int j = 0; j < 8; j++) kk[j] = b0 + gridDim.x * 256 * j < nb ? qa_key(__ldg(st + b0 + gridDim.x * 256 * j)) : 0u;
#pragma unroll
    for (int j = 0; j < 8; j++)
      if (b0 + gridDim.x * 256 * j < nb && kk[j] >= lo) {
        const unsigned i = atomicAdd(&ht[QA_HB], 1u);
        if (i < QA_CAND) {
          ct[i] = kk[j];
          ct[QA_CAND + i] = b0 + gridDim.x * 256 * j;
        }
      }
  }
}

template <int BW>
__device__ __forceinline__ void qwen_idx_select_mt_body(const float *score, int lds, int pos0, int *idx, int *nsel,
                                                        unsigned *hist, const unsigned *gcand, const int *dpos,
                                                        unsigned *bgt, unsigned *beq) {
  if (dpos) pos0 = *dpos;
  __shared__ int hb[256], scan[32], sel_bin, sel_acc, ncand;
  __shared__ unsigned cand[QA_CAND];
  __shared__ int cblk[QA_CAND];
  const int t = blockIdx.x, tid = threadIdx.x, nvis = pos0 + t + 1;
  int *out = idx + (size_t)t * QSA_W;
  unsigned *ht = hist ? hist + (size_t)t * (QA_HB + 1) : nullptr;
  const unsigned *gc = gcand ? gcand + (size_t)t * (2 * QA_CAND) : nullptr;
  if (nvis <= QSA_W) {
    for (int i = tid; i < nvis; i += 1024) out[i] = i;
    if (tid == 0) nsel[t] = nvis;
    if (ht)
      for (int i = tid; i <= QA_HB; i += 1024) ht[i] = 0;
    return;
  }
  const float *s = score + (size_t)t * lds;
  QA_BUDGET(nvis)
  unsigned prefix = 0, pmask = 0;
  int k = need, sh0 = 24;
  bool use_cand = false;
  if (ht) {
    const int cnt = (int)ht[QA_HB];
    qa_hist_threshold(ht, need, scan, &sel_bin, &sel_acc, true);
    if (tid == 0) ht[QA_HB] = 0;
    k -= sel_acc;
    prefix = (unsigned)sel_bin << 20;
    pmask = 0xFFF00000u;
    use_cand = cnt <= QA_CAND;
    if (use_cand)
      for (int i = tid; i < cnt; i += 1024) {
        cand[i] = __ldcg(gc + i);
        cblk[i] = (int)__ldcg(gc + QA_CAND + i);
      }
    if (tid == 0) ncand = cnt;
    __syncthreads();
    sh0 = 12;
  }
  for (int sh = sh0; sh >= 0; sh = sh > 4 ? sh - 8 : sh - 4) {
    const int bits = sh0 == 12 && sh == 0 ? 4 : 8;
    const unsigned dm = (1u << bits) - 1;
    if (tid < 256) hb[tid] = 0;
    __syncthreads();
    if (use_cand) {
      for (int i = tid; i < ncand; i += 1024)
        if ((cand[i] & pmask) == prefix) atomicAdd(&hb[(cand[i] >> sh) & dm], 1);
    } else {
      for (int b0 = tid; b0 < nb; b0 += 4096) {
        unsigned kk[4];
#pragma unroll
        for (int j = 0; j < 4; j++) kk[j] = b0 + 1024 * j < nb ? qa_key(__ldg(s + b0 + 1024 * j)) : 0u;
#pragma unroll
        for (int j = 0; j < 4; j++)
          if (b0 + 1024 * j < nb && (kk[j] & pmask) == prefix) atomicAdd(&hb[(kk[j] >> sh) & dm], 1);
      }
    }
    __syncthreads();
    if (tid < 32) qa_find_bin(hb, k, &sel_bin, &sel_acc);
    __syncthreads();
    k -= sel_acc;
    prefix |= (unsigned)sel_bin << sh;
    pmask |= dm << sh;
    __syncthreads();
    if (sh == 0) break;
  }
  for (int i = tid; i < BW; i += 1024) bgt[i] = beq[i] = 0u;
  __syncthreads();
  if (use_cand) {
    for (int i = tid; i < ncand; i += 1024)
      if (cand[i] >= prefix) atomicOr((cand[i] > prefix ? bgt : beq) + (cblk[i] >> 5), 1u << (cblk[i] & 31));
  } else {
    for (int b0 = tid; b0 < nb; b0 += 8192) {
      unsigned kk[8];
#pragma unroll
      for (int j = 0; j < 8; j++) kk[j] = b0 + 1024 * j < nb ? qa_key(__ldg(s + b0 + 1024 * j)) : 0u;
#pragma unroll
      for (int j = 0; j < 8; j++) {
        const int bb = b0 + 1024 * j;
        if (bb < nb && kk[j] >= prefix) atomicOr((kk[j] > prefix ? bgt : beq) + (bb >> 5), 1u << (bb & 31));
      }
    }
  }
  __syncthreads();
  qa_emit_bw<BW>(bgt, beq, scan, k, r, tc, nb, out, nsel + t);
}

extern "C" __global__ void __launch_bounds__(1024) qwen_idx_select_mt(const float *score, int lds, int pos0, int *idx,
                                                                      int *nsel, unsigned *hist, const unsigned *gcand,
                                                                      const int *dpos) {
  pdl_entry();
  __shared__ unsigned bgt[QA_BW], beq[QA_BW];
  qwen_idx_select_mt_body<QA_BW>(score, lds, pos0, idx, nsel, hist, gcand, dpos, bgt, beq);
}

// [qwen4-35b] qwen_idx_select_mt for up to 131,072 blocks: dynamic smem 2 QA_BW4 words
extern "C" __global__ void __launch_bounds__(1024) qwen_idx_select_mt_w4(const float *score, int lds, int pos0, int *idx,
                                                                         int *nsel, unsigned *hist, const unsigned *gcand,
                                                                         const int *dpos) {
  pdl_entry();
  extern __shared__ unsigned qa_bm[];
  qwen_idx_select_mt_body<QA_BW4>(score, lds, pos0, idx, nsel, hist, gcand, dpos, qa_bm, qa_bm + QA_BW4);
}

// ---------------------------------------------------------------- [QW-S33] 32-row kraw ring + kblk pack/unpack (-1.34 GB VRAM)
// Drops full-context kraw ([cap][128] f16) in favor of a 32-row ring ([32][128] f16 = 8 KB/layer) stored in state snapshots.

extern "C" __global__ void qwen_idx_prep_ring(const float *iq, const float *ik, const float *qnw, int T, int pos0,
                                              float *iqo, __half *kraw_ring, const int *dpos, const int *mtab) {
  pdl_entry();
  if (dpos) pos0 = *dpos;
  __shared__ float sh[8], row[QI_D];
  const int h = blockIdx.x, t = blockIdx.y, d = threadIdx.x, pos = pos0 + t;
  if (h == QI_H) {
    kraw_ring[(size_t)(pos & 31) * QI_D + d] = __float2half(ik[(size_t)t * QI_D + d]);
    return;
  }
  const float x = iq[((size_t)t * QI_H + h) * QI_D + d];
  const float ss = qa_bsum(x * x, sh);
  row[d] = rsqrtf(ss / QI_D + QA_EPS) * x * qnw[d];
  __syncthreads();
  iqo[((size_t)t * QI_H + h) * QI_D + d] = qa_rope(row, d, pos, mtab);
}

extern "C" __global__ void qwen_idx_prep_strided_ring(const float *iqk, const float *qnw, int T, int pos0, float *iqo,
                                                      __half *kraw_ring, const int *dpos, const int *mtab) {
  pdl_entry();
  if (dpos) pos0 = *dpos;
  __shared__ float sh[8], row[QI_D];
  const int h = blockIdx.x, t = blockIdx.y, d = threadIdx.x, pos = pos0 + t;
  const float *base = iqk + (size_t)t * 640;
  if (h == QI_H) {
    kraw_ring[(size_t)(pos & 31) * QI_D + d] = __float2half(base[512 + d]);
    return;
  }
  const float x = base[h * QI_D + d];
  const float ss = qa_bsum(x * x, sh);
  row[d] = rsqrtf(ss / QI_D + QA_EPS) * x * qnw[d];
  __syncthreads();
  iqo[((size_t)t * QI_H + h) * QI_D + d] = qa_rope(row, d, pos, mtab);
}

extern "C" __global__ void qwen_idx_pool_ring(const __half *kraw_ring, const float *knw, int b0, float *kblk, int capb,
                                              float *pooled, const int *dpos, const int *mtab) {
  pdl_entry();
  __shared__ float sh[8], row[QI_D];
  if (dpos && gridDim.x == 1) {
    const int p1 = *dpos + 1;
    if (p1 & 3) return;
    b0 = p1 / 4 - 1;
  }
  const int b = b0 + blockIdx.x, d = threadIdx.x;
  const int p0 = 4 * b;
  float s = __half2float(kraw_ring[(size_t)(p0 & 31) * QI_D + d]) + __half2float(kraw_ring[(size_t)((p0 + 1) & 31) * QI_D + d]);
  s += __half2float(kraw_ring[(size_t)((p0 + 2) & 31) * QI_D + d]);
  s += __half2float(kraw_ring[(size_t)((p0 + 3) & 31) * QI_D + d]);
  s *= 0.25f;
  if (pooled) pooled[(size_t)b * QI_D + d] = s;
  const float ss = qa_bsum(s * s, sh);
  row[d] = rsqrtf(ss / QI_D + QA_EPS) * s * knw[d];
  __syncthreads();
  kblk[(size_t)d * capb + b] = qa_rope(row, d, p0, mtab);
}

extern "C" __global__ void qwen_idx_pool_mt_ring(const __half *kraw_ring, const float *knw, float *kblk, int capb,
                                                 const int *dpos, const int *mtab) {
  pdl_entry();
  __shared__ float sh[8], row[QI_D];
  const int p1 = dpos[blockIdx.x] + 1;
  if (p1 & 3) return;
  const int b = p1 / 4 - 1, d = threadIdx.x, p0 = 4 * b;
  float s = __half2float(kraw_ring[(size_t)(p0 & 31) * QI_D + d]) + __half2float(kraw_ring[(size_t)((p0 + 1) & 31) * QI_D + d]);
  s += __half2float(kraw_ring[(size_t)((p0 + 2) & 31) * QI_D + d]);
  s += __half2float(kraw_ring[(size_t)((p0 + 3) & 31) * QI_D + d]);
  s *= 0.25f;
  const float ss = qa_bsum(s * s, sh);
  row[d] = rsqrtf(ss / QI_D + QA_EPS) * s * knw[d];
  __syncthreads();
  kblk[(size_t)d * capb + b] = qa_rope(row, d, p0, mtab);
}

// Prefill pool BEFORE updating kraw_ring: positions < pos0 come from kraw_ring, positions >= pos0 come directly from ik
// (rounded through __float2half for bit-exact parity with full kraw).
extern "C" __global__ void qwen_idx_pool_pf_ring(const __half *kraw_ring, const float *ik, int pos0, const float *knw,
                                                 int b0, float *kblk, int capb, const int *mtab) {
  pdl_entry();
  __shared__ float sh[8], row[QI_D];
  const int b = b0 + blockIdx.x, d = threadIdx.x, pbase = 4 * b;
  float v[4];
#pragma unroll
  for (int j = 0; j < 4; j++) {
    const int p = pbase + j;
    const __half h = p < pos0 ? kraw_ring[(size_t)(p & 31) * QI_D + d] : __float2half(ik[(size_t)(p - pos0) * QI_D + d]);
    v[j] = __half2float(h);
  }
  float s = ((v[0] + v[1]) + v[2]) + v[3];
  s *= 0.25f;
  const float ss = qa_bsum(s * s, sh);
  row[d] = rsqrtf(ss / QI_D + QA_EPS) * s * knw[d];
  __syncthreads();
  kblk[(size_t)d * capb + b] = qa_rope(row, d, pbase, mtab);
}

// Prefill query prep + save ONLY the trailing open-block rows (pos >= ((pos0 + T) & ~3)) into kraw_ring.
extern "C" __global__ void qwen_idx_prep_pf_ring(const float *iq, const float *ik, const float *qnw, int T, int pos0,
                                                 float *iqo, __half *kraw_ring, const int *mtab) {
  pdl_entry();
  __shared__ float sh[8], row[QI_D];
  const int h = blockIdx.x, t = blockIdx.y, d = threadIdx.x, pos = pos0 + t;
  if (h == QI_H) {
    if (pos >= ((pos0 + T) & ~3)) kraw_ring[(size_t)(pos & 31) * QI_D + d] = __float2half(ik[(size_t)t * QI_D + d]);
    return;
  }
  const float x = iq[((size_t)t * QI_H + h) * QI_D + d];
  const float ss = qa_bsum(x * x, sh);
  row[d] = rsqrtf(ss / QI_D + QA_EPS) * x * qnw[d];
  __syncthreads();
  iqo[((size_t)t * QI_H + h) * QI_D + d] = qa_rope(row, d, pos, mtab);
}

// Pack kblk [128][capb] blocks [b0 .. b0 + nb) into contiguous dst [nb][128] f32. grid (nb, 1, 1), block 128.
extern "C" __global__ void qwen_kblk_pack(const float *kblk, int capb, int b0, float *dst) {
  pdl_entry();
  const int i = blockIdx.x, d = threadIdx.x;
  dst[(size_t)i * QI_D + d] = kblk[(size_t)d * capb + (b0 + i)];
}

// Unpack contiguous src [nb][128] f32 into kblk [128][capb] blocks [b0 .. b0 + nb). grid (nb, 1, 1), block 128.
extern "C" __global__ void qwen_kblk_unpack(const float *src, float *kblk, int capb, int b0) {
  pdl_entry();
  const int i = blockIdx.x, d = threadIdx.x;
  kblk[(size_t)d * capb + (b0 + i)] = src[(size_t)i * QI_D + d];
}
