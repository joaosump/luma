// Token picks for speculative decoding (qwen/spec.rs, qwen_mtp.rs): greedy and Strata's sampler chain (top_k -> top_p ->
// min_p -> temperature -> one Philox draw keyed by POSITION), so a seed gives the same text with or without drafts.
// Included by luma.cu after qwen_mtp.cuh.
//
// Two launches per pick, for T logit rows at a stride of `ld` floats:
//   qs_topk_part  grid (QS_NB, T), block 256: each block's slice of the row -> its top k (value desc, lower index first)
//   qs_sample     grid T, block 256: merges the QS_NB lists into the row's top k, then greedy (temperature <= 0: the
//                 first) or the chain and the draw u = philox(seed, counter + t) (counter = (*ctr or 0) + ctr_add).
// [qwen4exp-spec4] Both select in two stages: each of the 8 warps the top k of its share (no block barrier per round),
// then warp 0 the top k of their 8 lists. The same list and order as one selection over everything (one comparison,
// value desc then lower index) whenever every share holds k values: here at least 72 (slices of nv / 64 >= 583 for the
// 40,525-token draft vocabulary; 8 slices' lists per share).
// Writes out[t] = picked index (into the row) and prob[t] = its probability under the final distribution (greedy:
// 1 / sum exp(l - max) over the whole row, Strata's row_top_prob, from the parts' sums).

#define QS_NB 64
#define QS_KMAX 64
#define QS_SLICE 4096

__device__ __forceinline__ float qs_philox_uniform(uint64_t seed, uint64_t counter) {
  uint32_t c0 = (uint32_t)counter, c1 = (uint32_t)(counter >> 32), c2 = (uint32_t)seed, c3 = (uint32_t)(seed >> 32);
  for (int i = 0; i < 10; ++i) {
    uint32_t hi0 = __umulhi(0x9E3779B9u, c0), hi1 = __umulhi(0xBB67AE85u, c2);
    uint32_t lo0 = 0x9E3779B9u * c0, lo1 = 0xBB67AE85u * c2;
    uint32_t n0 = hi1 ^ c1 ^ (uint32_t)i, n2 = hi0 ^ c3;
    c0 = n0;
    c1 = lo1;
    c2 = n2;
    c3 = lo0;
  }
  return (float)(c0 >> 8) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ void qs_take(float &bv, int &bi, float ov, int oi) {
  if (ov > bv || (ov == bv && oi < bi)) {
    bv = ov;
    bi = oi;
  }
}
__device__ __forceinline__ void qs_warp_first(float &bv, int &bi) {
#pragma unroll
  for (int o = 16; o; o >>= 1) qs_take(bv, bi, __shfl_xor_sync(0xffffffff, bv, o), __shfl_xor_sync(0xffffffff, bi, o));
}
__device__ __forceinline__ bool qs_better3(float ov, int oi, int ow, float bv, int bi, int bw) {
  return ov > bv || (ov == bv && (oi < bi || (oi == bi && ow < bw)));
}

// Per block: the top k of its slice into cand[(t * QS_NB + b) * k ..] (value, index; -inf / nv when the slice runs out)
// and (slice max, sum exp(l - slice max)) into msum[(t * QS_NB + b) * 2] when msum != nullptr.
extern "C" __global__ void qs_topk_part(const float *logits, int ld, int nv, int k, float *cand_v, int *cand_i, float *msum) {
  pdl_entry();
  __shared__ float sv[QS_SLICE];
  __shared__ float wv[8];
  __shared__ int wi[8];
  __shared__ float sh[32];
  int b = blockIdx.x, t = blockIdx.y, lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
  int per = (nv + QS_NB - 1) / QS_NB, i0 = b * per, n = max(0, min(nv, i0 + per) - i0);
  const float *row = logits + (size_t)t * ld + i0;
  if (msum != nullptr) {
    float m = -INFINITY;
    for (int i = threadIdx.x; i < n; i += 256) {
      float v = row[i];
      sv[i] = v;
      m = fmaxf(m, v);
    }
    m = warp_max(m);
    if (lane == 0) wv[wid] = m;
    __syncthreads();
    m = wv[0];
    for (int w = 1; w < 8; w++) m = fmaxf(m, wv[w]);
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += 256) s += expf(sv[i] - m);
    s = block_sum(s, sh);
    if (threadIdx.x == 0) {
      msum[(t * QS_NB + b) * 2] = m;
      msum[(t * QS_NB + b) * 2 + 1] = s;
    }
  } else {
    for (int i = threadIdx.x; i < n; i += 256) sv[i] = row[i];
    __syncthreads();
  }
  (void)wi;
  // stage 1: warp wid's share, the consecutive elements [a0, a1)
  __shared__ float mv[8 * QS_KMAX];
  __shared__ int mi[8 * QS_KMAX];
  const int cw = (n + 7) / 8, a0 = wid * cw, a1 = min(n, a0 + cw);
  for (int r = 0; r < k; r++) {
    float bv = -INFINITY;
    int bi = 1 << 30;
    for (int i = a0 + lane; i < a1; i += 32) qs_take(bv, bi, sv[i], i);
    qs_warp_first(bv, bi);
    if (lane == 0) {
      mv[wid * k + r] = bv;
      mi[wid * k + r] = bi;
      if (bi < a1) sv[bi] = -INFINITY;
    }
    __syncwarp();
  }
  __syncthreads();
  if (wid) return;
  // stage 2: warp 0 over the 8 lists
  for (int r = 0; r < k; r++) {
    float bv = -INFINITY;
    int bi = 1 << 30, be = -1;
    for (int e = lane; e < 8 * k; e += 32)
      if (mv[e] > bv || (mv[e] == bv && mi[e] < bi)) {
        bv = mv[e];
        bi = mi[e];
        be = e;
      }
#pragma unroll
    for (int o = 16; o; o >>= 1) {
      float ov = __shfl_xor_sync(0xffffffff, bv, o);
      int oi = __shfl_xor_sync(0xffffffff, bi, o), oe = __shfl_xor_sync(0xffffffff, be, o);
      if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
        be = oe;
      }
    }
    if (lane == 0) {
      size_t o = (size_t)(t * QS_NB + b) * k + r;
      cand_v[o] = bv;
      cand_i[o] = bi < n ? i0 + bi : nv;
      if (be >= 0) mv[be] = -INFINITY;
    }
    __syncwarp();
  }
}

// QW_PICKER_OPT: fast variant of qs_topk_part (bit-exact to qs_topk_part for all k in 1..=QS_KMAX):
// - k == 1 && msum == nullptr: 1-pass streaming float4 register-only argmax (no sv[4096] shared copy).
// - general k (and k == 1 with msum != nullptr): exact 8-way sorted head-pointer merge in Stage 2 (O(k) vs O(k^2)).
extern "C" __global__ void qs_topk_part_opt(const float *logits, int ld, int nv, int k, float *cand_v, int *cand_i, float *msum) {
  pdl_entry();
  __shared__ float sv[QS_SLICE];
  __shared__ float wv[8];
  __shared__ int wi[8];
  __shared__ float sh[32];
  int b = blockIdx.x, t = blockIdx.y, lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
  int per = (nv + QS_NB - 1) / QS_NB, i0 = b * per, n = max(0, min(nv, i0 + per) - i0);
  const float *row = logits + (size_t)t * ld + i0;
  if (k == 1 && msum == nullptr) {
    float bv = -INFINITY;
    int bi = 1 << 30;
    if ((((uintptr_t)row) & 15u) == 0u) {
      const int n4 = n >> 2;
      const float4 *row4 = (const float4 *)row;
      for (int i4 = threadIdx.x; i4 < n4; i4 += 256) {
        float4 v4 = row4[i4];
        int base = i4 << 2;
        qs_take(bv, bi, v4.x, base);
        qs_take(bv, bi, v4.y, base + 1);
        qs_take(bv, bi, v4.z, base + 2);
        qs_take(bv, bi, v4.w, base + 3);
      }
      for (int i = (n4 << 2) + threadIdx.x; i < n; i += 256) qs_take(bv, bi, row[i], i);
    } else {
      for (int i = threadIdx.x; i < n; i += 256) qs_take(bv, bi, row[i], i);
    }
    qs_warp_first(bv, bi);
    if (lane == 0) {
      wv[wid] = bv;
      wi[wid] = bi;
    }
    __syncthreads();
    if (wid) return;
    float fv = (lane < 8) ? wv[lane] : -INFINITY;
    int fi = (lane < 8) ? wi[lane] : (1 << 30);
#pragma unroll
    for (int o = 4; o; o >>= 1) qs_take(fv, fi, __shfl_xor_sync(0xffffffff, fv, o), __shfl_xor_sync(0xffffffff, fi, o));
    if (lane == 0) {
      size_t o = (size_t)(t * QS_NB + b);
      cand_v[o] = fv;
      cand_i[o] = fi < n ? i0 + fi : nv;
    }
    return;
  }
  if (msum != nullptr) {
    float m = -INFINITY;
    for (int i = threadIdx.x; i < n; i += 256) {
      float v = row[i];
      sv[i] = v;
      m = fmaxf(m, v);
    }
    m = warp_max(m);
    if (lane == 0) wv[wid] = m;
    __syncthreads();
    m = wv[0];
    for (int w = 1; w < 8; w++) m = fmaxf(m, wv[w]);
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += 256) s += expf(sv[i] - m);
    s = block_sum(s, sh);
    if (threadIdx.x == 0) {
      msum[(t * QS_NB + b) * 2] = m;
      msum[(t * QS_NB + b) * 2 + 1] = s;
    }
  } else {
    for (int i = threadIdx.x; i < n; i += 256) sv[i] = row[i];
    __syncthreads();
  }
  // stage 1: warp wid's share, the consecutive elements [a0, a1)
  __shared__ float mv[8 * QS_KMAX];
  __shared__ int mi[8 * QS_KMAX];
  const int cw = (n + 7) / 8, a0 = wid * cw, a1 = min(n, a0 + cw);
  for (int r = 0; r < k; r++) {
    float bv = -INFINITY;
    int bi = 1 << 30;
    for (int i = a0 + lane; i < a1; i += 32) qs_take(bv, bi, sv[i], i);
    qs_warp_first(bv, bi);
    if (lane == 0) {
      mv[wid * k + r] = bv;
      mi[wid * k + r] = bi;
      if (bi < a1) sv[bi] = -INFINITY;
    }
    __syncwarp();
  }
  __syncthreads();
  if (wid) return;
  // stage 2: exact 8-way sorted head-pointer merge across the 8 warp lists
  int ptr = 0;
  float cur_v = (lane < 8) ? mv[lane * k] : -INFINITY;
  int cur_i = (lane < 8) ? mi[lane * k] : (1 << 30);
  for (int r = 0; r < k; r++) {
    float bv = cur_v;
    int bi = cur_i;
    int bw = lane;
#pragma unroll
    for (int o = 4; o; o >>= 1) {
      float ov = __shfl_xor_sync(0xffffffff, bv, o);
      int oi = __shfl_xor_sync(0xffffffff, bi, o);
      int ow = __shfl_xor_sync(0xffffffff, bw, o);
      if (qs_better3(ov, oi, ow, bv, bi, bw)) {
        bv = ov;
        bi = oi;
        bw = ow;
      }
    }
    if (lane == 0) {
      size_t o = (size_t)(t * QS_NB + b) * k + r;
      cand_v[o] = bv;
      cand_i[o] = bi < n ? i0 + bi : nv;
    }
    if (lane < 8 && lane == bw) {
      ptr++;
      if (ptr < k) {
        cur_v = mv[lane * k + ptr];
        cur_i = mi[lane * k + ptr];
      } else {
        cur_v = -INFINITY;
        cur_i = 1 << 30;
      }
    }
  }
}

// QW_PICKER_BITONIC: zero-sv 1-pass streaming float4 threshold-filtered warp-bitonic top-k for 2 <= k <= QS_KMAX
// (msum == nullptr). Bit-exact to qs_topk_part (value desc, smaller index first; preserves original logit bits).
__device__ __forceinline__ uint32_t qs_f2u(float v) {
  uint32_t u = (v == 0.f) ? 0u : __float_as_uint(v);
  uint32_t mask = (u & 0x80000000u) ? 0xffffffffu : 0x80000000u;
  return u ^ mask;
}
__device__ __forceinline__ float qs_u2f(uint32_t u) {
  uint32_t mask = (u & 0x80000000u) ? 0x80000000u : 0xffffffffu;
  return __uint_as_float(u ^ mask);
}
__device__ __forceinline__ uint64_t qs_pack(float v, int i) {
  return ((uint64_t)qs_f2u(v) << 32) | (uint64_t)(0xffffffffu - (uint32_t)i);
}
__device__ __forceinline__ uint64_t qs_cas(uint64_t v, int stride, bool asc) {
  uint64_t o = __shfl_xor_sync(0xffffffff, v, stride);
  bool hi = (threadIdx.x & stride) != 0;
  bool want_max = (hi == asc);
  return want_max ? (v > o ? v : o) : (v < o ? v : o);
}
__device__ __forceinline__ uint64_t qs_bitonic_merge32(uint64_t v, bool asc) {
  v = qs_cas(v, 16, asc);
  v = qs_cas(v, 8, asc);
  v = qs_cas(v, 4, asc);
  v = qs_cas(v, 2, asc);
  v = qs_cas(v, 1, asc);
  return v;
}
__device__ __forceinline__ uint64_t qs_bitonic_sort32_asc(uint64_t v) {
  const int lane = threadIdx.x & 31;
  v = qs_cas(v, 1, (lane & 2) == 0);
  v = qs_cas(v, 2, (lane & 4) == 0);
  v = qs_cas(v, 1, (lane & 4) == 0);
  v = qs_cas(v, 4, (lane & 8) == 0);
  v = qs_cas(v, 2, (lane & 8) == 0);
  v = qs_cas(v, 1, (lane & 8) == 0);
  v = qs_cas(v, 8, (lane & 16) == 0);
  v = qs_cas(v, 4, (lane & 16) == 0);
  v = qs_cas(v, 2, (lane & 16) == 0);
  v = qs_cas(v, 1, (lane & 16) == 0);
  return qs_bitonic_merge32(v, true);
}
__device__ __forceinline__ void qs_merge_64_asc(uint64_t &top0, uint64_t &top1, uint64_t c_asc) {
  top1 = (top1 > c_asc) ? top1 : c_asc;
  top1 = qs_bitonic_merge32(top1, false);
  uint64_t r1 = __shfl_xor_sync(0xffffffff, top1, 31);
  uint64_t hi = (top0 > r1) ? top0 : r1;
  uint64_t lo = (top0 < r1) ? top0 : r1;
  top0 = qs_bitonic_merge32(hi, false);
  top1 = qs_bitonic_merge32(lo, false);
}

extern "C" __global__ void __launch_bounds__(256) qs_topk_part_bitonic(const float *logits, int ld, int nv, int k,
                                                                       float *cand_v, int *cand_i, float *msum) {
  pdl_entry();
  (void)msum;
  __shared__ uint64_t mk[8 * QS_KMAX];
  const int b = blockIdx.x, t = blockIdx.y, lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
  const int per = (nv + QS_NB - 1) / QS_NB, i0 = b * per, n = max(0, min(nv, i0 + per) - i0);
  const float *row = logits + (size_t)t * ld + i0;
  const uint64_t SENT = qs_pack(-INFINITY, 1 << 30);
  if (k <= 32) {
    uint64_t top = SENT;
    uint64_t thresh = SENT;
    auto push32 = [&](uint64_t cand) {
      if (__any_sync(0xffffffff, cand > thresh)) {
        uint64_t c = (cand > thresh) ? cand : SENT;
        c = qs_bitonic_sort32_asc(c);
        top = (top > c) ? top : c;
        top = qs_bitonic_merge32(top, false);
        thresh = __shfl_sync(0xffffffff, top, k - 1);
      }
    };
    if ((((uintptr_t)row) & 15u) == 0u) {
      const int n4 = n >> 2;
      const float4 *row4 = (const float4 *)row;
      const int iters4 = (n4 + 255) >> 8;
      for (int it = 0; it < iters4; ++it) {
        const int i4 = (it << 8) + (wid << 5) + lane;
        uint64_t c0 = SENT, c1 = SENT, c2 = SENT, c3 = SENT;
        if (i4 < n4) {
          const float4 v4 = row4[i4];
          const int base = i4 << 2;
          if (v4.x == v4.x) c0 = qs_pack(v4.x, base);
          if (v4.y == v4.y) c1 = qs_pack(v4.y, base + 1);
          if (v4.z == v4.z) c2 = qs_pack(v4.z, base + 2);
          if (v4.w == v4.w) c3 = qs_pack(v4.w, base + 3);
        }
        if (__any_sync(0xffffffff, (c0 > thresh) || (c1 > thresh) || (c2 > thresh) || (c3 > thresh))) {
          push32(c0);
          push32(c1);
          push32(c2);
          push32(c3);
        }
      }
      const int tail0 = n4 << 2;
      if (tail0 < n) {
        const int i = tail0 + (wid << 5) + lane;
        uint64_t c = SENT;
        if (i < n) {
          const float v = row[i];
          if (v == v) c = qs_pack(v, i);
        }
        push32(c);
      }
    } else {
      const int iters = (n + 255) >> 8;
      for (int it = 0; it < iters; ++it) {
        const int i = (it << 8) + (wid << 5) + lane;
        uint64_t c = SENT;
        if (i < n) {
          const float v = row[i];
          if (v == v) c = qs_pack(v, i);
        }
        push32(c);
      }
    }
    if (lane < k) mk[wid * k + lane] = top;
    __syncthreads();
    if (wid) return;
    if (lane >= k) top = SENT;
    for (int w = 1; w < 8; ++w) {
      uint64_t c = (lane >= 32 - k) ? mk[w * k + (31 - lane)] : SENT;
      top = (top > c) ? top : c;
      top = qs_bitonic_merge32(top, false);
    }
    if (lane < k) {
      const int bi = (int)(0xffffffffu - (uint32_t)top);
      const size_t o = (size_t)(t * QS_NB + b) * k + lane;
      cand_v[o] = (bi < n) ? row[bi] : -INFINITY;
      cand_i[o] = (bi < n) ? (i0 + bi) : nv;
    }
    return;
  }
  // 33 <= k <= 64
  uint64_t top0 = SENT, top1 = SENT;
  uint64_t thresh = SENT;
  auto push64 = [&](uint64_t cand) {
    if (__any_sync(0xffffffff, cand > thresh)) {
      uint64_t c = (cand > thresh) ? cand : SENT;
      c = qs_bitonic_sort32_asc(c);
      qs_merge_64_asc(top0, top1, c);
      thresh = __shfl_sync(0xffffffff, top1, k - 33);
    }
  };
  if ((((uintptr_t)row) & 15u) == 0u) {
    const int n4 = n >> 2;
    const float4 *row4 = (const float4 *)row;
    const int iters4 = (n4 + 255) >> 8;
    for (int it = 0; it < iters4; ++it) {
      const int i4 = (it << 8) + (wid << 5) + lane;
      uint64_t c0 = SENT, c1 = SENT, c2 = SENT, c3 = SENT;
      if (i4 < n4) {
        const float4 v4 = row4[i4];
        const int base = i4 << 2;
        if (v4.x == v4.x) c0 = qs_pack(v4.x, base);
        if (v4.y == v4.y) c1 = qs_pack(v4.y, base + 1);
        if (v4.z == v4.z) c2 = qs_pack(v4.z, base + 2);
        if (v4.w == v4.w) c3 = qs_pack(v4.w, base + 3);
      }
      if (__any_sync(0xffffffff, (c0 > thresh) || (c1 > thresh) || (c2 > thresh) || (c3 > thresh))) {
        push64(c0);
        push64(c1);
        push64(c2);
        push64(c3);
      }
    }
    const int tail0 = n4 << 2;
    if (tail0 < n) {
      const int i = tail0 + (wid << 5) + lane;
      uint64_t c = SENT;
      if (i < n) {
        const float v = row[i];
        if (v == v) c = qs_pack(v, i);
      }
      push64(c);
    }
  } else {
    const int iters = (n + 255) >> 8;
    for (int it = 0; it < iters; ++it) {
      const int i = (it << 8) + (wid << 5) + lane;
      uint64_t c = SENT;
      if (i < n) {
        const float v = row[i];
        if (v == v) c = qs_pack(v, i);
      }
      push64(c);
    }
  }
  mk[wid * 64 + lane] = top0;
  mk[wid * 64 + 32 + lane] = (32 + lane < k) ? top1 : SENT;
  __syncthreads();
  if (wid) return;
  if (32 + lane >= k) top1 = SENT;
  for (int w = 1; w < 8; ++w) {
    qs_merge_64_asc(top0, top1, mk[w * 64 + (31 - lane)]);
    qs_merge_64_asc(top0, top1, mk[w * 64 + 32 + (31 - lane)]);
  }
  {
    const int bi0 = (int)(0xffffffffu - (uint32_t)top0);
    const size_t o0 = (size_t)(t * QS_NB + b) * k + lane;
    cand_v[o0] = (bi0 < n) ? row[bi0] : -INFINITY;
    cand_i[o0] = (bi0 < n) ? (i0 + bi0) : nv;
  }
  if (32 + lane < k) {
    const int bi1 = (int)(0xffffffffu - (uint32_t)top1);
    const size_t o1 = (size_t)(t * QS_NB + b) * k + 32 + lane;
    cand_v[o1] = (bi1 < n) ? row[bi1] : -INFINITY;
    cand_i[o1] = (bi1 < n) ? (i0 + bi1) : nv;
  }
}

__device__ __forceinline__ void qs_sample_tail(int t, int lane, const float *sel_v, const int *sel_i, double *ex,
                                               const float *msum, int k, float temperature, float top_p, float min_p,
                                               uint64_t seed, const int *ctr, int ctr_add, int *out, float *prob) {
  if (temperature <= 0.f) {
    if (msum != nullptr) {
      // greedy: the first; its probability over the whole row from the parts' (max, sum)
      float M = sel_v[0], tot = 0.f;
      for (int b = lane; b < QS_NB; b += 32) {
        float m = msum[(t * QS_NB + b) * 2];
        if (m > -INFINITY) tot += msum[(t * QS_NB + b) * 2 + 1] * expf(m - M);
      }
      tot = warp_sum(tot);
      if (lane == 0) {
        out[t] = sel_i[0];
        if (prob != nullptr) prob[t] = 1.f / tot;
      }
    } else if (lane == 0) {
      out[t] = sel_i[0];
      if (prob != nullptr) prob[t] = 1.f;
    }
    return;
  }
  int n_keep = k;
  float mx = sel_v[0];
  if (top_p < 1.0f) {
    for (int i = lane; i < k; i += 32) ex[i] = exp((double)sel_v[i] - (double)mx);
    __syncwarp();
    double sum = 0.0;
    if (lane == 0)
      for (int i = 0; i < k; ++i) sum += ex[i];
    sum = __shfl_sync(0xffffffff, sum, 0);
    __syncwarp();
    for (int i = lane; i < k; i += 32) ex[i] = ex[i] / sum;
    __syncwarp();
    int cut = k;
    if (lane == 0) {
      double cum = 0.0;
      for (int i = 0; i < k; ++i) {
        cum += ex[i];
        if (cum >= (double)top_p) {
          cut = i + 1;
          break;
        }
      }
    }
    n_keep = max(1, __shfl_sync(0xffffffff, cut, 0));
    __syncwarp();
  }
  if (min_p > 0.0f) {
    float thresh = sel_v[0] + logf(min_p);
    for (int i = 1; i < n_keep; ++i)
      if (sel_v[i] < thresh) {
        n_keep = i;
        break;
      }
  }
  float inv_t = 1.0f / temperature, smx = sel_v[0] * inv_t;
  for (int i = lane; i < n_keep; i += 32) ex[i] = exp((double)(sel_v[i] * inv_t) - (double)smx);
  __syncwarp();
  double sum = 0.0;
  if (lane == 0)
    for (int i = 0; i < n_keep; ++i) sum += ex[i];
  sum = __shfl_sync(0xffffffff, sum, 0);
  __syncwarp();
  for (int i = lane; i < n_keep; i += 32) ex[i] = ex[i] / sum;
  __syncwarp();
  if (lane == 0) {
    uint64_t counter = (uint64_t)((ctr ? ctr[0] : 0) + ctr_add + t);
    float u = qs_philox_uniform(seed, counter);
    int pi = n_keep - 1;
    double cum = 0.0;
    for (int i = 0; i < n_keep; ++i) {
      cum += ex[i];
      if ((double)u < cum) {
        pi = i;
        break;
      }
    }
    out[t] = sel_i[pi];
    if (prob != nullptr) prob[t] = (float)ex[pi];
  }
}

// The row's pick. temperature <= 0: greedy (prob = Strata's row_top_prob over the whole row). Otherwise Strata's
// sampled_tail_warp: top_p over softmax(top-k logits) in double (keep >= 1), min_p as a logit threshold, temperature,
// inverse CDF of u. k <= QS_KMAX.
extern "C" __global__ void qs_sample(const float *cand_v, const int *cand_i, const float *msum, int k, float temperature, float top_p,
                                     float min_p, uint64_t seed, const int *ctr, int ctr_add, int *out, float *prob) {
  pdl_entry();
  __shared__ float lv[QS_NB * QS_KMAX];
  __shared__ int li[QS_NB * QS_KMAX];
  __shared__ float mv[8 * QS_KMAX];
  __shared__ int mi[8 * QS_KMAX];
  __shared__ float sel_v[QS_KMAX];
  __shared__ int sel_i[QS_KMAX];
  __shared__ double ex[QS_KMAX];
  int t = blockIdx.x, lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
  int nc = QS_NB * k;
  for (int e = threadIdx.x; e < nc; e += 256) {
    lv[e] = cand_v[(size_t)t * nc + e];
    li[e] = cand_i[(size_t)t * nc + e];
  }
  __syncthreads();
  // two stages: warp wid's share of the QS_NB lists ([a0, a1): QS_NB / 8 lists), then warp 0 over the 8 results
  for (int stage = 0; stage < 2; stage++) {
    if (stage == 1 && wid) return;
    float *V = stage ? mv : lv;
    const int *I = stage ? mi : li;
    const int a0 = stage ? 0 : wid * (nc / 8), a1 = stage ? 8 * k : a0 + nc / 8;
    for (int r = 0; r < k; r++) {
      float bv = -INFINITY;
      int bi = 1 << 30, be = -1;
      for (int e = a0 + lane; e < a1; e += 32)
        if (V[e] > bv || (V[e] == bv && I[e] < bi)) {
          bv = V[e];
          bi = I[e];
          be = e;
        }
#pragma unroll
      for (int o = 16; o; o >>= 1) {
        float ov = __shfl_xor_sync(0xffffffff, bv, o);
        int oi = __shfl_xor_sync(0xffffffff, bi, o), oe = __shfl_xor_sync(0xffffffff, be, o);
        if (ov > bv || (ov == bv && oi < bi)) {
          bv = ov;
          bi = oi;
          be = oe;
        }
      }
      if (lane == 0) {
        if (stage) {
          sel_v[r] = bv;
          sel_i[r] = bi;
        } else {
          mv[wid * k + r] = bv;
          mi[wid * k + r] = bi;
        }
        if (be >= 0) V[be] = -INFINITY;
      }
      __syncwarp();
    }
    if (stage == 0) __syncthreads();
  }
  qs_sample_tail(t, lane, sel_v, sel_i, ex, msum, k, temperature, top_p, min_p, seed, ctr, ctr_add, out, prob);
}

// QW_PICKER_OPT: fast variant of qs_sample (bit-exact to qs_sample for all k in 1..=QS_KMAX):
// replaces both O(8 k^2) stages and the 32 KB lv/li shared copy with exact 8-way sorted head-pointer merges.
extern "C" __global__ void qs_sample_opt(const float *cand_v, const int *cand_i, const float *msum, int k, float temperature, float top_p,
                                         float min_p, uint64_t seed, const int *ctr, int ctr_add, int *out, float *prob) {
  pdl_entry();
  __shared__ float mv[8 * QS_KMAX];
  __shared__ int mi[8 * QS_KMAX];
  __shared__ float sel_v[QS_KMAX];
  __shared__ int sel_i[QS_KMAX];
  __shared__ double ex[QS_KMAX];
  int t = blockIdx.x, lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
  size_t base_t = (size_t)t * QS_NB * k;
  // stage 0: warp wid merges its 8 sorted lists (wid * 8 .. wid * 8 + 7) directly from cand_v / cand_i
  {
    int ptr = 0;
    size_t list_off = base_t + (size_t)(wid * 8 + lane) * k;
    float cur_v = (lane < 8) ? cand_v[list_off] : -INFINITY;
    int cur_i = (lane < 8) ? cand_i[list_off] : (1 << 30);
    for (int r = 0; r < k; r++) {
      float bv = cur_v;
      int bi = cur_i;
      int bw = lane;
#pragma unroll
      for (int o = 4; o; o >>= 1) {
        float ov = __shfl_xor_sync(0xffffffff, bv, o);
        int oi = __shfl_xor_sync(0xffffffff, bi, o);
        int ow = __shfl_xor_sync(0xffffffff, bw, o);
        if (qs_better3(ov, oi, ow, bv, bi, bw)) {
          bv = ov;
          bi = oi;
          bw = ow;
        }
      }
      if (lane == 0) {
        mv[wid * k + r] = bv;
        mi[wid * k + r] = bi;
      }
      if (lane < 8 && lane == bw) {
        ptr++;
        if (ptr < k) {
          cur_v = cand_v[list_off + ptr];
          cur_i = cand_i[list_off + ptr];
        } else {
          cur_v = -INFINITY;
          cur_i = 1 << 30;
        }
      }
    }
  }
  __syncthreads();
  if (wid) return;
  // stage 1: warp 0 merges the 8 warp lists into sel_v / sel_i
  {
    int ptr = 0;
    float cur_v = (lane < 8) ? mv[lane * k] : -INFINITY;
    int cur_i = (lane < 8) ? mi[lane * k] : (1 << 30);
    for (int r = 0; r < k; r++) {
      float bv = cur_v;
      int bi = cur_i;
      int bw = lane;
#pragma unroll
      for (int o = 4; o; o >>= 1) {
        float ov = __shfl_xor_sync(0xffffffff, bv, o);
        int oi = __shfl_xor_sync(0xffffffff, bi, o);
        int ow = __shfl_xor_sync(0xffffffff, bw, o);
        if (qs_better3(ov, oi, ow, bv, bi, bw)) {
          bv = ov;
          bi = oi;
          bw = ow;
        }
      }
      if (lane == 0) {
        sel_v[r] = bv;
        sel_i[r] = bi;
      }
      if (lane < 8 && lane == bw) {
        ptr++;
        if (ptr < k) {
          cur_v = mv[lane * k + ptr];
          cur_i = mi[lane * k + ptr];
        } else {
          cur_v = -INFINITY;
          cur_i = 1 << 30;
        }
      }
    }
  }
  __syncwarp();
  qs_sample_tail(t, lane, sel_v, sel_i, ex, msum, k, temperature, top_p, min_p, seed, ctr, ctr_add, out, prob);
}

// QW_PICKER_BITONIC: branchless warp-bitonic merge variant of qs_sample for 2 <= k <= QS_KMAX (msum == nullptr).
// Replaces the serial k-step 8-way head-pointer merge in both stages with 7 x 5-shuffle bitonic merges.
extern "C" __global__ void __launch_bounds__(256) qs_sample_bitonic(const float *cand_v, const int *cand_i, const float *msum,
                                                                    int k, float temperature, float top_p, float min_p,
                                                                    uint64_t seed, const int *ctr, int ctr_add, int *out,
                                                                    float *prob) {
  pdl_entry();
  (void)msum;
  __shared__ uint64_t mk[8 * QS_KMAX];
  __shared__ float sel_v[QS_KMAX];
  __shared__ int sel_i[QS_KMAX];
  __shared__ double ex[QS_KMAX];
  const int t = blockIdx.x, lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
  const size_t base_t = (size_t)t * QS_NB * k;
  const uint64_t SENT = qs_pack(-INFINITY, 1 << 30);
  if (k <= 32) {
    const size_t l0 = base_t + (size_t)(wid * 8) * k;
    uint64_t top = (lane < k) ? qs_pack(cand_v[l0 + lane], cand_i[l0 + lane]) : SENT;
    const int pos = 31 - lane;
    for (int j = 1; j < 8; ++j) {
      const size_t lj = base_t + (size_t)(wid * 8 + j) * k;
      uint64_t c = (pos < k) ? qs_pack(cand_v[lj + pos], cand_i[lj + pos]) : SENT;
      top = (top > c) ? top : c;
      top = qs_bitonic_merge32(top, false);
    }
    if (lane < k) mk[wid * k + lane] = top;
    __syncthreads();
    if (wid) return;
    if (lane >= k) top = SENT;
    for (int w = 1; w < 8; ++w) {
      uint64_t c = (pos < k) ? mk[w * k + pos] : SENT;
      top = (top > c) ? top : c;
      top = qs_bitonic_merge32(top, false);
    }
    if (lane < k) {
      sel_v[lane] = qs_u2f((uint32_t)(top >> 32));
      sel_i[lane] = (int)(0xffffffffu - (uint32_t)top);
    }
    __syncwarp();
    qs_sample_tail(t, lane, sel_v, sel_i, ex, nullptr, k, temperature, top_p, min_p, seed, ctr, ctr_add, out, prob);
    return;
  }
  // 33 <= k <= 64
  const size_t l0 = base_t + (size_t)(wid * 8) * k;
  uint64_t top0 = qs_pack(cand_v[l0 + lane], cand_i[l0 + lane]);
  uint64_t top1 = (32 + lane < k) ? qs_pack(cand_v[l0 + 32 + lane], cand_i[l0 + 32 + lane]) : SENT;
  const int pos = 31 - lane;
  for (int j = 1; j < 8; ++j) {
    const size_t lj = base_t + (size_t)(wid * 8 + j) * k;
    uint64_t c0 = qs_pack(cand_v[lj + pos], cand_i[lj + pos]);
    qs_merge_64_asc(top0, top1, c0);
    uint64_t c1 = (32 + pos < k) ? qs_pack(cand_v[lj + 32 + pos], cand_i[lj + 32 + pos]) : SENT;
    qs_merge_64_asc(top0, top1, c1);
  }
  mk[wid * 64 + lane] = top0;
  mk[wid * 64 + 32 + lane] = (32 + lane < k) ? top1 : SENT;
  __syncthreads();
  if (wid) return;
  if (32 + lane >= k) top1 = SENT;
  for (int w = 1; w < 8; ++w) {
    qs_merge_64_asc(top0, top1, mk[w * 64 + pos]);
    qs_merge_64_asc(top0, top1, mk[w * 64 + 32 + pos]);
  }
  sel_v[lane] = qs_u2f((uint32_t)(top0 >> 32));
  sel_i[lane] = (int)(0xffffffffu - (uint32_t)top0);
  if (32 + lane < k) {
    sel_v[32 + lane] = qs_u2f((uint32_t)(top1 >> 32));
    sel_i[32 + lane] = (int)(0xffffffffu - (uint32_t)top1);
  }
  __syncwarp();
  qs_sample_tail(t, lane, sel_v, sel_i, ex, nullptr, k, temperature, top_p, min_p, seed, ctr, ctr_add, out, prob);
}

// Presence + frequency penalty: row t's logits lose (pp + fp * cnts[i]) at each distinct token of
// ids[off[t] .. off[t + 1]), in place. When cnts == nullptr || fp == 0.f, subtracts exact pp. grid T, block 128.
extern "C" __global__ void qs_presence(float *logits, int ld, const int *off, const int *ids, const int *cnts, float pp, float fp) {
  pdl_entry();
  const int t = blockIdx.x;
  for (int i = off[t] + threadIdx.x; i < off[t + 1]; i += blockDim.x) {
    float pen = (cnts != nullptr && fp != 0.f) ? (pp + fp * (float)cnts[i]) : pp;
    logits[(size_t)t * ld + ids[i]] -= pen;
  }
}
