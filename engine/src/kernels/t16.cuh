// T16 routed experts, ported from dsx (lxe/dsx nvidia/src/kernels/t16.cuh; the pre-cp.async GEMV kept
// there for A/Bs and the prefill gain experiment left out). core: engine/src/t16.rs, docs/t16.md upstream.
// exllamav3's bitshift trellis with the T16 codebook.
// A matrix (k inputs, n outputs) is trellis | suh | svh: a circular stream of 128 k2 bits per 16 x 16 tile (k2 = 2K
// = 3, 4, 5); position t holds tile row (input) t % 16 and tile column (output) t / 16, and its state is the 16-bit
// window ending after its own bits; suh f16 [k], svh f16 [n]. Two trellis layouts:
//   stored (GGUF, RAM, CPU kernels; type ids 1010-1012): tile (kb, nb) at nb * k/16 + kb, bytes in stream order;
//   repacked (GPU store; 2000 + id = 3010-3012): exllamav3's own, tile (kb, nb) at kb * n/16 + nb, little-endian u32 words read
//   MSB first (repack_t16).
// y = had128(had128(x * suh) @ W_inner) * svh. Prefill computes it on the activations: t16_pre (x * suh, Hadamard),
// a GEMM with W_inner^T from dequant_t16_f16, then t16_post (Hadamard, * svh).

__device__ __forceinline__ int t16_bit_end(int k2, int t) {
  return (k2 & 1) ? (t + 1) * (k2 >> 1) + ((t + 1) >> 1) : (t + 1) * (k2 >> 1);
}

// the 16-bit state of position t of a tile (w: its u32 words, 4 k2 of them)
__device__ __forceinline__ uint32_t t16_state(const uint32_t *w, int k2, int t) {
  const int nb = 128 * k2, nw = 4 * k2;
  const int b0 = (t16_bit_end(k2, t) - 16 + nb) % nb;
  const int i0 = b0 >> 5, i1 = (i0 + 1) % nw, s = b0 & 31;
  const uint64_t v = ((uint64_t)w[i0] << 32) | w[i1];
  return (uint32_t)(v >> (48 - s)) & 0xFFFFu;
}

// exllamav3's T16 decode: fp16(fma(fp16(1024 + b), 0x20e6, 0xca1e)), b = byte sum of low16(state * 0x3A2F)
__device__ __forceinline__ __half t16_value(uint32_t st) {
  const uint32_t p = (st * 0x3A2Fu) & 0xFFFFu;
  const int b = (int)(p & 0xFF) + (int)(p >> 8);
  return __hfma(__int2half_rn(1024 + b), __ushort_as_half((unsigned short)0x20e6), __ushort_as_half((unsigned short)0xca1e));
}

__device__ __forceinline__ size_t t16_trellis_bytes(int k2, int k, int n) { return (size_t)(k / 16) * (n / 16) * 16 * k2; }

// state of position t from a stored-layout tile (bytes in stream order)
__device__ __forceinline__ uint32_t t16_state_stored(const unsigned char *tb, int k2, int t) {
  const int nb = 128 * k2, nby = 16 * k2;
  const int b0 = (t16_bit_end(k2, t) - 16 + nb) % nb, y = b0 >> 3;
  const uint32_t v = (uint32_t)tb[y] << 16 | (uint32_t)tb[(y + 1) % nby] << 8 | tb[(y + 2) % nby];
  return (v >> (8 - (b0 & 7))) & 0xFFFFu;
}

// W_inner^T as f16 [n][k] (row = output) for cuBLAS; repacked = 0 stored layout, 1 GPU layout. One thread per tile
// row: 16 consecutive stream positions t = c * 16 + r (output c of the tile, inputs r = 0..15), whose 16-bit windows
// all lie in 64 bits of the stream (16 + 16 * 2.5 bits at most), so three u32 loads give all 16 states and the thread
// writes its 16 halves (32 bytes, contiguous in the output row) as two 16-byte stores; a warp covers 32 consecutive
// tiles of one output row. grid (ceil(k / 512), n / 16), block 512 (tile ti = lane, output c = warp). (One thread per weight with a runtime-modulo
// window each wrote ~130 GB/s on an RTX 3090.) [from dsx 0bd1b17] k2 and the layout as template constants
// (the window offsets and word indices fold; integer code, the same halves).
template <int k2, bool repacked>
__device__ __forceinline__ void t16_dequant_f16(const unsigned char *w, __half *out, int n, int k) {
  const int kt = k >> 4, nt = n >> 4;
  const int ti = blockIdx.x * 32 + (threadIdx.x & 31), c = threadIdx.x >> 5, tj = blockIdx.y;
  if (ti >= kt) return;
  constexpr int nw = 4 * k2, nb = 32 * nw;
  // the tile as u32 words (every layout's tiles are 16 * k2 bytes, and matrices start 4-byte aligned)
  const uint32_t *tw = (const uint32_t *)(w + (repacked ? (size_t)ti * nt + tj : (size_t)tj * kt + ti) * 4 * nw);
  const int t0 = c * 16;
  const int s0 = t16_bit_end(k2, t0) - 16 + nb;  // unwrapped start of position t0's window (t0 = 0 wraps)
  const int i0 = (s0 >> 5) % nw;
  const int i1 = i0 + 1 == nw ? 0 : i0 + 1, i2 = i1 + 1 == nw ? 0 : i1 + 1;
  uint32_t w0 = tw[i0], w1 = tw[i1], w2 = tw[i2];
  if (!repacked) {  // stored: stream-order bytes; GPU layout: little-endian words already MSB-first
    w0 = __byte_perm(w0, 0, 0x0123), w1 = __byte_perm(w1, 0, 0x0123), w2 = __byte_perm(w2, 0, 0x0123);
  }
  const int sh = s0 & 31;
  const uint64_t hi = (uint64_t)w0 << 32 | w1;
  const uint64_t win = sh ? (hi << sh) | (w2 >> (32 - sh)) : hi;  // stream bits s0 .. s0 + 63, MSB first
  const int base = nb - s0;
  uint32_t h[8];
#pragma unroll
  for (int r = 0; r < 16; r += 2) {
    const int e0 = t16_bit_end(k2, t0 + r) + base, e1 = t16_bit_end(k2, t0 + r + 1) + base;
    const __half v0 = t16_value((uint32_t)(win >> (64 - e0)) & 0xFFFFu);
    const __half v1 = t16_value((uint32_t)(win >> (64 - e1)) & 0xFFFFu);
    h[r >> 1] = (uint32_t)__half_as_ushort(v0) | (uint32_t)__half_as_ushort(v1) << 16;
  }
  uint4 *o = (uint4 *)(out + (size_t)(tj * 16 + c) * k + ti * 16);
  o[0] = make_uint4(h[0], h[1], h[2], h[3]);
  o[1] = make_uint4(h[4], h[5], h[6], h[7]);
}
extern "C" __global__ void dequant_t16_f16(int k2, const unsigned char *w, __half *out, int n, int k, int repacked) {
  pdl_entry();
  if (repacked) {
    if (k2 == 3) t16_dequant_f16<3, true>(w, out, n, k);
    else if (k2 == 4) t16_dequant_f16<4, true>(w, out, n, k);
    else t16_dequant_f16<5, true>(w, out, n, k);
  } else {
    if (k2 == 3) t16_dequant_f16<3, false>(w, out, n, k);
    else if (k2 == 4) t16_dequant_f16<4, false>(w, out, n, k);
    else t16_dequant_f16<5, false>(w, out, n, k);
  }
}

// stored layout -> GPU layout (exllamav3's tile order, little-endian u32 words); suh / svh copied. One thread per
// 4 bytes of the matrix (trellis | suh | svh, the same size).
extern "C" __global__ void repack_t16(int k2, const unsigned char *src, unsigned char *dst, int k, int n) {
  pdl_entry();
  const size_t tbytes = t16_trellis_bytes(k2, k, n), total = tbytes + 2 * (size_t)k + 2 * (size_t)n;
  const size_t o = 4 * ((size_t)blockIdx.x * blockDim.x + threadIdx.x);
  if (o >= total) return;
  if (o >= tbytes) {
    *(uint32_t *)(dst + o) = *(const uint32_t *)(src + o);
    return;
  }
  const int tb = 16 * k2, kt = k / 16, nt = n / 16;
  const size_t tile = o / tb, in = o % tb;  // destination tile index (kb * nt + nb), byte within it
  const int kb = (int)(tile / nt), nb = (int)(tile % nt);
  const unsigned char *s = src + ((size_t)nb * kt + kb) * tb + in;
  *(uint32_t *)(dst + o) = (uint32_t)s[0] << 24 | (uint32_t)s[1] << 16 | (uint32_t)s[2] << 8 | s[3];
}

// [from dsx 0bd1b17] had128 of one 128-value group held by a warp, lane l owning values l + 32 j: stages
// h < 32 swap across lanes, h = 32 and 64 inside a lane. Each value gets the same operations in the same order as the
// block-wide butterfly (stage h: own + other below, other - own above), so the results are the same bits.
__device__ __forceinline__ void t16_had128_bfly(float (&v)[4], int lane) {
#pragma unroll
  for (int h = 1; h < 32; h <<= 1) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float other = __shfl_xor_sync(0xffffffffu, v[j], h);
      v[j] = (lane & h) ? other - v[j] : v[j] + other;
    }
  }
  const float a0 = v[0] + v[1], a1 = v[0] - v[1];
  const float a2 = v[2] + v[3], a3 = v[2] - v[3];
  v[0] = a0 + a2, v[1] = a1 + a3;
  v[2] = a0 - a2, v[3] = a1 - a3;
}

// dst = had128(src * suh) per row, f16; one warp per 128-value group: grid ceil(rows * cols / 128 / 4), block 128
// (dst may be src)
extern "C" __global__ void t16_pre(const __half *src, __half *dst, const __half *suh, int cols, int rows) {
  pdl_entry();
  const int group = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, groups = cols >> 7, lane = threadIdx.x & 31;
  if (group >= rows * groups) return;
  const int c = (group % groups) * 128 + lane;
  const size_t i = (size_t)(group / groups) * cols + c;
  float v[4];
#pragma unroll
  // __fmul_rn: the product rounded on its own, as the block kernel stored it to shared memory (no fma into stage 1)
  for (int j = 0; j < 4; ++j) v[j] = __fmul_rn(__half2float(src[i + j * 32]), __half2float(suh[c + j * 32]));
  t16_had128_bfly(v, lane);
#pragma unroll
  for (int j = 0; j < 4; ++j) dst[i + j * 32] = __float2half(v[j] * 0.08838834764831845f);
}

// y = had128(y) * svh per row, f32; grid ceil(rows * cols / 128 / 4), block 128
extern "C" __global__ void t16_post(float *y, const __half *svh, int cols, int rows) {
  pdl_entry();
  const int group = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, groups = cols >> 7, lane = threadIdx.x & 31;
  if (group >= rows * groups) return;
  const int c = (group % groups) * 128 + lane;
  const size_t i = (size_t)(group / groups) * cols + c;
  float v[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) v[j] = y[i + j * 32];
  t16_had128_bfly(v, lane);
#pragma unroll
  for (int j = 0; j < 4; ++j) y[i + j * 32] = v[j] * 0.08838834764831845f * __half2float(svh[c + j * 32]);
}

// [from dsx 0bd1b17] t16_post of gate and up, then swiglu_rows_f16, in one pass: h = bf16(silu(min(g, lim))
// * clamp(u, -lim, lim) * w[r]) with g, u the post-transformed rows kept in registers (the same arithmetic as the
// three launches). grid ceil(rows * cols / 128 / 4), block 128
extern "C" __global__ void t16_post_gu(const float *gate, const float *up, const __half *sg, const __half *su,
                                       const float *w, __half *h, int cols, int rows, float lim) {
  pdl_entry();
  const int group = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, groups = cols >> 7, lane = threadIdx.x & 31;
  if (group >= rows * groups) return;
  const int r = group / groups, c = (group % groups) * 128 + lane;
  const size_t i = (size_t)r * cols + c;
  float g[4], u[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) g[j] = gate[i + j * 32], u[j] = up[i + j * 32];
  t16_had128_bfly(g, lane);
  t16_had128_bfly(u, lane);
  const float wt = w ? w[r] : 1.f;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float gv = fminf(g[j] * 0.08838834764831845f * __half2float(sg[c + j * 32]), lim);
    const float uv = fminf(fmaxf(u[j] * 0.08838834764831845f * __half2float(su[c + j * 32]), -lim), lim);
    h[i + j * 32] = __float2half(bf16r(gv / (1.f + expf(-gv)) * uv * wt));
  }
}

// [DS-P23c] Fused routed-expert prefill prologues/epilogues (LUMA_PF_MOE_FUSE, default on; 0: legacy separate kernels).
// Bit-exact to gather_f16 + 2x t16_pre, t16_post_gu + t16_pre, and t16_post + scatter_add (explicit f16 rounding).
template <class X>
__device__ __forceinline__ void gather_t16_pre2_body(const X *x, const int *rows, __half *dst_g, __half *dst_u,
                                                     const __half *suh_g, const __half *suh_u, int cols, int n_rows) {
  pdl_entry();
  const int group = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, groups = cols >> 7, lane = threadIdx.x & 31;
  if (group >= n_rows * groups) return;
  const int r = group / groups, c = (group % groups) * 128 + lane;
  const size_t si = (size_t)rows[r] * cols + c;
  const size_t di = (size_t)r * cols + c;
  float vg[4], vu[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float xv = __half2float(__float2half(hv(x[si + j * 32])));
    vg[j] = __fmul_rn(xv, __half2float(suh_g[c + j * 32]));
    vu[j] = __fmul_rn(xv, __half2float(suh_u[c + j * 32]));
  }
  t16_had128_bfly(vg, lane);
  t16_had128_bfly(vu, lane);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    dst_g[di + j * 32] = __float2half(vg[j] * 0.08838834764831845f);
    dst_u[di + j * 32] = __float2half(vu[j] * 0.08838834764831845f);
  }
}
extern "C" __global__ void gather_t16_pre2(const float *x, const int *rows, __half *dst_g, __half *dst_u,
                                           const __half *suh_g, const __half *suh_u, int cols, int n_rows) {
  gather_t16_pre2_body(x, rows, dst_g, dst_u, suh_g, suh_u, cols, n_rows);
}
extern "C" __global__ void gather_t16_pre2_xb(const __nv_bfloat16 *x, const int *rows, __half *dst_g, __half *dst_u,
                                              const __half *suh_g, const __half *suh_u, int cols, int n_rows) {
  gather_t16_pre2_body(x, rows, dst_g, dst_u, suh_g, suh_u, cols, n_rows);
}

// Fused gather_h + 2x t16_pre from f16 input (GPU1 prefill: gp.x16 is already f16). Bit-exact to gather_h + 2x t16_pre.
extern "C" __global__ void gather_h_t16_pre2(const __half *x, const int *rows, __half *dst_g, __half *dst_u,
                                             const __half *suh_g, const __half *suh_u, int cols, int n_rows) {
  pdl_entry();
  const int group = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, groups = cols >> 7, lane = threadIdx.x & 31;
  if (group >= n_rows * groups) return;
  const int r = group / groups, c = (group % groups) * 128 + lane;
  const size_t si = (size_t)rows[r] * cols + c;
  const size_t di = (size_t)r * cols + c;
  float vg[4], vu[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float xv = __half2float(x[si + j * 32]);
    vg[j] = __fmul_rn(xv, __half2float(suh_g[c + j * 32]));
    vu[j] = __fmul_rn(xv, __half2float(suh_u[c + j * 32]));
  }
  t16_had128_bfly(vg, lane);
  t16_had128_bfly(vu, lane);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    dst_g[di + j * 32] = __float2half(vg[j] * 0.08838834764831845f);
    dst_u[di + j * 32] = __float2half(vu[j] * 0.08838834764831845f);
  }
}

extern "C" __global__ void t16_post_gu_pre(const float *gate, const float *up, const __half *sg, const __half *su,
                                           const __half *sd_suh, const float *w, __half *h, int cols, int rows,
                                           float lim) {
  pdl_entry();
  const int group = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, groups = cols >> 7, lane = threadIdx.x & 31;
  if (group >= rows * groups) return;
  const int r = group / groups, c = (group % groups) * 128 + lane;
  const size_t i = (size_t)r * cols + c;
  float g[4], u[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) g[j] = gate[i + j * 32], u[j] = up[i + j * 32];
  t16_had128_bfly(g, lane);
  t16_had128_bfly(u, lane);
  const float wt = w ? w[r] : 1.f;
  float v[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float gv = fminf(g[j] * 0.08838834764831845f * __half2float(sg[c + j * 32]), lim);
    const float uv = fminf(fmaxf(u[j] * 0.08838834764831845f * __half2float(su[c + j * 32]), -lim), lim);
    const __half hv = __float2half(bf16r(gv / (1.f + expf(-gv)) * uv * wt));
    v[j] = __fmul_rn(__half2float(hv), __half2float(sd_suh[c + j * 32]));
  }
  t16_had128_bfly(v, lane);
#pragma unroll
  for (int j = 0; j < 4; ++j) h[i + j * 32] = __float2half(v[j] * 0.08838834764831845f);
}

extern "C" __global__ void t16_post_scatter_add(const float *y, const __half *svh, const int *rows, float *out,
                                                int cols, int n_rows) {
  pdl_entry();
  const int group = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, groups = cols >> 7, lane = threadIdx.x & 31;
  if (group >= n_rows * groups) return;
  const int r = group / groups, c = (group % groups) * 128 + lane;
  const size_t i = (size_t)r * cols + c;
  const size_t oi = (size_t)rows[r] * cols + c;
  float v[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) v[j] = y[i + j * 32];
  t16_had128_bfly(v, lane);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float val = __fmul_rn(__fmul_rn(v[j], 0.08838834764831845f), __half2float(svh[c + j * 32]));
    out[oi + j * 32] = __fadd_rn(out[oi + j * 32], val);
  }
}

extern "C" __global__ void t16_post_gu_pre_f16(const __half *gate, const __half *up, const __half *sg, const __half *su,
                                               const __half *sd_suh, const float *w, __half *h, int cols, int rows,
                                               float lim) {
  pdl_entry();
  const int group = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, groups = cols >> 7, lane = threadIdx.x & 31;
  if (group >= rows * groups) return;
  const int r = group / groups, c = (group % groups) * 128 + lane;
  const size_t i = (size_t)r * cols + c;
  float g[4], u[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) g[j] = __half2float(gate[i + j * 32]), u[j] = __half2float(up[i + j * 32]);
  t16_had128_bfly(g, lane);
  t16_had128_bfly(u, lane);
  const float wt = w ? w[r] : 1.f;
  float v[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float gv = fminf(g[j] * 0.08838834764831845f * __half2float(sg[c + j * 32]), lim);
    const float uv = fminf(fmaxf(u[j] * 0.08838834764831845f * __half2float(su[c + j * 32]), -lim), lim);
    const __half hv = __float2half(bf16r(gv / (1.f + expf(-gv)) * uv * wt));
    v[j] = __fmul_rn(__half2float(hv), __half2float(sd_suh[c + j * 32]));
  }
  t16_had128_bfly(v, lane);
#pragma unroll
  for (int j = 0; j < 4; ++j) h[i + j * 32] = __float2half(v[j] * 0.08838834764831845f);
}

extern "C" __global__ void t16_post_scatter_add_f16(const __half *y, const __half *svh, const int *rows, float *out,
                                                    int cols, int n_rows) {
  pdl_entry();
  const int group = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, groups = cols >> 7, lane = threadIdx.x & 31;
  if (group >= n_rows * groups) return;
  const int r = group / groups, c = (group % groups) * 128 + lane;
  const size_t i = (size_t)r * cols + c;
  const size_t oi = (size_t)rows[r] * cols + c;
  float v[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) v[j] = __half2float(y[i + j * 32]);
  t16_had128_bfly(v, lane);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float val = __fmul_rn(__fmul_rn(v[j], 0.08838834764831845f), __half2float(svh[c + j * 32]));
    out[oi + j * 32] = __fadd_rn(out[oi + j * 32], val);
  }
}


// ---------------------------------------------------------------- decode (docs/t16.md "v4")
// Device-driven like moe_*_fast: pick j of T x K (token j / K) runs if its expert is resident here (tab entry). Per
// pick and matrix: t16d_prep (x * suh, had128, int8 per 256 written as pair words [x_k x_k x_k+1 x_k+1], group scale
// and sum), t16d_gemv (column-major tiles, one window + one IMAD per weight, two rows' products packed and dp4a'd
// with a pair word, exact affine value 0.009567260742 b - 2.4375), t16d_post_gu (had128, svh, swiglu, pick weight),
// t16d_post_down (had128, svh, sum of the token's picks in pick order).

__device__ __forceinline__ void t16_had128_warp(float (&v)[4], int lane) {
  float a0 = v[0] + v[1], a1 = v[0] - v[1], a2 = v[2] + v[3], a3 = v[2] - v[3];
  v[0] = a0 + a2, v[2] = a0 - a2, v[1] = a1 + a3, v[3] = a1 - a3;
#pragma unroll
  for (int m = 1; m < 32; m <<= 1) {
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const float o = __shfl_xor_sync(0xffffffffu, v[j], m);
      v[j] = (lane & m) ? o - v[j] : v[j] + o;
    }
  }
#pragma unroll
  for (int j = 0; j < 4; j++) v[j] *= 0.08838834764831845f;
}

__device__ __forceinline__ const unsigned char *t16_mat(const ExpSlot &s, const unsigned char *base, int role) {
  return base + (role == 0 ? s.gate : role == 1 ? s.up : s.down);
}

// x: [T][k] (per token, xpp = 0) or [T K][k] (per pick, xpp = 1). Out: xp [T K][k / 2] u32, xd / xs [T K][k / 256].
// One warp per (pick, 256-group); block 128.
extern "C" __global__ void t16d_prep(const float *__restrict__ x, int xpp, const int *__restrict__ sel, const ExpSlot *__restrict__ tab,
                                     const unsigned char *__restrict__ base, int layer, int E, int K, int T, int role, int k, int n, int k2,
                                     uint32_t *__restrict__ xp, float *__restrict__ xd, int *__restrict__ xs) {
  pdl_entry();
  const int lane = threadIdx.x & 31, wg = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, groups = k / 256;
  if (wg >= T * K * groups) return;
  const int j = wg / groups, gr = wg % groups;
  const ExpSlot s = tab[layer * E + sel[j]];
  if (s.gate == ~0ull) return;
  const __half *suh = (const __half *)(t16_mat(s, base, role) + t16_trellis_bytes(k2, k, n));
  const float *xr = x + (size_t)(xpp ? j : j / K) * k;
  float v[2][4];
#pragma unroll
  for (int h = 0; h < 2; h++) {
    const int i = 256 * gr + 128 * h + 4 * lane;
#pragma unroll
    for (int q = 0; q < 4; q++) v[h][q] = xr[i + q] * __half2float(suh[i + q]);
    t16_had128_warp(v[h], lane);
  }
  float m = 0.f;
#pragma unroll
  for (int h = 0; h < 2; h++)
#pragma unroll
    for (int q = 0; q < 4; q++) m = fmaxf(m, fabsf(v[h][q]));
  for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
  const float id = m > 0.f ? 127.f / m : 0.f;
  int sum = 0;
#pragma unroll
  for (int h = 0; h < 2; h++) {
    int q[4];
#pragma unroll
    for (int qq = 0; qq < 4; qq++) q[qq] = __float2int_rn(v[h][qq] * id), sum += q[qq];
    const size_t r = (size_t)j * k + 256 * gr + 128 * h + 4 * lane;
    const uint32_t b0 = q[0] & 255, b1 = q[1] & 255, b2 = q[2] & 255, b3 = q[3] & 255;
    xp[r / 2] = b0 | b0 << 8 | b1 << 16 | b1 << 24;
    xp[r / 2 + 1] = b2 | b2 << 8 | b3 << 16 | b3 << 24;
  }
  for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
  if (lane == 0) xd[(size_t)j * groups + gr] = m / 127.f, xs[(size_t)j * groups + gr] = sum;
}

// Fused gate + up t16d_prep: blockIdx.y = 0 (gate) / 1 (up), bit-exact to two t16d_prep launches.
extern "C" __global__ void t16d_prep_gu(const float *__restrict__ x, const int *__restrict__ sel, const ExpSlot *__restrict__ tab,
                                        const unsigned char *__restrict__ base, int layer, int E, int K, int T, int k, int n, int k2,
                                        uint32_t *__restrict__ xpg, float *__restrict__ xdg, int *__restrict__ xsg,
                                        uint32_t *__restrict__ xpu, float *__restrict__ xdu, int *__restrict__ xsu) {
  pdl_entry();
  const int role = (int)blockIdx.y;
  uint32_t *xp = role ? xpu : xpg;
  float *xd = role ? xdu : xdg;
  int *xs = role ? xsu : xsg;
  const int lane = threadIdx.x & 31, wg = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, groups = k / 256;
  if (wg >= T * K * groups) return;
  const int j = wg / groups, gr = wg % groups;
  const ExpSlot s = tab[layer * E + sel[j]];
  if (s.gate == ~0ull) return;
  const __half *suh = (const __half *)(t16_mat(s, base, role) + t16_trellis_bytes(k2, k, n));
  const float *xr = x + (size_t)(j / K) * k;
  float v[2][4];
#pragma unroll
  for (int h = 0; h < 2; h++) {
    const int i = 256 * gr + 128 * h + 4 * lane;
#pragma unroll
    for (int q = 0; q < 4; q++) v[h][q] = xr[i + q] * __half2float(suh[i + q]);
    t16_had128_warp(v[h], lane);
  }
  float m = 0.f;
#pragma unroll
  for (int h = 0; h < 2; h++)
#pragma unroll
    for (int q = 0; q < 4; q++) m = fmaxf(m, fabsf(v[h][q]));
  for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
  const float id = m > 0.f ? 127.f / m : 0.f;
  int sum = 0;
#pragma unroll
  for (int h = 0; h < 2; h++) {
    int q[4];
#pragma unroll
    for (int qq = 0; qq < 4; qq++) q[qq] = __float2int_rn(v[h][qq] * id), sum += q[qq];
    const size_t r = (size_t)j * k + 256 * gr + 128 * h + 4 * lane;
    const uint32_t b0 = q[0] & 255, b1 = q[1] & 255, b2 = q[2] & 255, b3 = q[3] & 255;
    xp[r / 2] = b0 | b0 << 8 | b1 << 16 | b1 << 24;
    xp[r / 2 + 1] = b2 | b2 << 8 | b3 << 16 | b3 << 24;
  }
  for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
  if (lane == 0) xd[(size_t)j * groups + gr] = m / 127.f, xs[(size_t)j * groups + gr] = sum;
}

__device__ __forceinline__ uint32_t t16_fsr(uint32_t lo, uint32_t hi, int s) { return (uint32_t)((((uint64_t)hi << 32) | lo) >> s); }
__host__ __device__ constexpr int t16_hend(int K2, int t) { return K2 % 2 ? (t + 1) * (K2 / 2) + (t + 1) / 2 : (t + 1) * (K2 / 2); }

// the 16 windows of tile column c (positions 16c .. 16c + 15) from three consecutive words; products * 0x3A2F
template <int K2>
__device__ __forceinline__ void t16_prod16(const uint32_t *ptr, int i0, int i1, int i2, int sh, uint32_t (&p)[16]) {
  const uint32_t a = ptr[i0], b = ptr[i1], c = ptr[i2];
  const uint32_t lo = t16_fsr(c, b, sh), hi = t16_fsr(b, a, sh);
#pragma unroll
  for (int j = 0; j < 16; j++) {
    const int o = t16_hend(K2, 15) - t16_hend(K2, j);
    const uint32_t wj = o < 32 ? __funnelshift_r(lo, hi, o) : hi >> (o - 32);
    p[j] = wj * 0x3A2Fu;
  }
}

// t16_prod16 from the three words already loaded (a = ptr[i0], b = ptr[i1], c = ptr[i2])
template <int K2>
__device__ __forceinline__ void t16_prod16w(uint32_t a, uint32_t b, uint32_t c, int sh, uint32_t (&p)[16]) {
  const uint32_t lo = t16_fsr(c, b, sh), hi = t16_fsr(b, a, sh);
#pragma unroll
  for (int j = 0; j < 16; j++) {
    const int o = t16_hend(K2, 15) - t16_hend(K2, j);
    const uint32_t wj = o < 32 ? __funnelshift_r(lo, hi, o) : hi >> (o - 32);
    p[j] = wj * 0x3A2Fu;
  }
}

__device__ __forceinline__ int t16_dp4a(uint32_t a, int b, int c) {
  int d;
  asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
  return d;
}

// part [S][T K][n]: split s of k's 256-groups. One warp per (pick, pair of tile columns, split); block 128.
template <int K2>
__device__ __forceinline__ void t16d_gemv_k(const uint4 *__restrict__ xp, const float *__restrict__ xd, const int *__restrict__ xs,
                                            const int *__restrict__ sel, const ExpSlot *__restrict__ tab, const unsigned char *__restrict__ base,
                                            int layer, int E, int K, int T, int role, int k, int n, int S, float *__restrict__ part) {
  const int lane = threadIdx.x & 31, warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int nbs = n / 16, groups = k / 256, pairs = nbs / 2, picks = T * K;
  if (warp >= picks * pairs * S) return;
  const int s = warp / (picks * pairs), r = warp % (picks * pairs), j = r / pairs, nb = 2 * (r % pairs) + lane / 16, c = lane % 16;
  const ExpSlot sl = tab[layer * E + sel[j]];
  if (sl.gate == ~0ull) return;
  const int g0 = groups * s / S, g1 = groups * (s + 1) / S;
  constexpr int WT = 4 * K2, NB = 32 * WT;
  const int e15 = t16_hend(K2, 16 * c + 15) + NB, hw = (e15 - 1) / 32;
  const int i2 = hw % WT, i1 = (hw - 1) % WT, i0 = (hw - 2) % WT, sh = (hw + 1) * 32 - e15;
  const uint32_t *tp = (const uint32_t *)t16_mat(sl, base, role) + ((size_t)16 * g0 * nbs + nb) * WT;
  const uint32_t step = (uint32_t)nbs * WT;
  const uint4 *xe = xp + (size_t)j * (k / 8) + 2 * 16 * g0;
  // the warp's two tile columns (nb0, nb0 + 1: TW words a tile row) for a whole 256-group go to shared memory with
  // cp.async, double-buffered: the next group's 16 rows stream in while this group is computed. Bytes in flight per
  // warp, not latency, bound this kernel; the arithmetic and its order are unchanged (bit-identical).
  // The group's 16 x rows (32 B each, the dp4a operand) come along: ncu's stall sampling put 47% of warp stalls on dp4a
  // waiting for its per-iteration x load from global.
  constexpr int TW = 2 * WT, CH = TW / 4;
  __shared__ __align__(16) uint32_t sm[4][2][16 * TW];
  __shared__ __align__(16) uint4 smx[4][2][32];
  uint32_t(*const buf)[16 * TW] = sm[(threadIdx.x >> 5) & 3];
  uint4(*const xbuf)[32] = smx[(threadIdx.x >> 5) & 3];
  const uint32_t *tw = (const uint32_t *)t16_mat(sl, base, role) + ((size_t)16 * g0 * nbs + (nb & ~1)) * WT;
  // each lane's NQ 16-byte chunks of a group: offsets fixed for the whole kernel, computed once
  constexpr int NQ = 16 * CH / 32;
  static_assert(16 * CH % 32 == 0, "chunks per group must split evenly over the warp");
  uint32_t goff[NQ], soff[NQ];
#pragma unroll
  for (int q = 0; q < NQ; q++) {
    const int c16 = lane + 32 * q, row = c16 / CH, ch = c16 % CH;
    goff[q] = row * step + 4 * ch, soff[q] = 4 * (row * TW + 4 * ch);
  }
  const uint32_t sb0 = (uint32_t)__cvta_generic_to_shared(&buf[0][0]), sbs = 4 * 16 * TW;
  auto issue = [&](int gr, int bi) {
    const uint32_t *src = tw + (size_t)(gr - g0) * 16 * step;
    const uint32_t db = sb0 + bi * sbs;
#pragma unroll
    for (int q = 0; q < NQ; q++) asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(db + soff[q]), "l"(src + goff[q]));
    const uint32_t dx = (uint32_t)__cvta_generic_to_shared(&xbuf[bi][lane]);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" ::"r"(dx), "l"(xe + 2 * 16 * (gr - g0) + lane));
    asm volatile("cp.async.commit_group;");
  };
  issue(g0, 0);
  const int lo = (lane / 16) * WT;
  float f = 0.f;
  for (int gr = g0, bi = 0; gr < g1; gr++, bi ^= 1) {
    if (gr + 1 < g1) issue(gr + 1, bi ^ 1);
    else asm volatile("cp.async.commit_group;");
    asm volatile("cp.async.wait_group 1;" ::: "memory");
    __syncwarp();
    // four dp4a chains (an exact integer sum in any order), so one warp's dependent dp4a latency is not the limit
    int ac[4] = {0, 0, 0, 0};
#pragma unroll 4
    for (int i = 0; i < 16; i++) {
      uint32_t p[16];
      const uint32_t *w = &buf[bi][i * TW + lo];
      t16_prod16w<K2>(w[i0], w[i1], w[i2], sh, p);
      const uint4 xa = xbuf[bi][2 * i], xb = xbuf[bi][2 * i + 1];
      const uint32_t xw[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
#pragma unroll
      for (int q = 0; q < 8; q++) ac[q & 3] = t16_dp4a(__byte_perm(p[2 * q], p[2 * q + 1], 0x5410), (int)xw[q], ac[q & 3]);
    }
    const int acc = (ac[0] + ac[1]) + (ac[2] + ac[3]);
    f += __ldg(xd + (size_t)j * groups + gr) * (0.009567260742f * (float)acc - 2.4375f * (float)__ldg(xs + (size_t)j * groups + gr));
    __syncwarp();
  }
  part[((size_t)s * picks + j) * n + 16 * nb + c] = f;
}

#define T16D_GEMV(K2)                                                                                                                   \
  extern "C" __global__ void __launch_bounds__(128) t16d_gemv_##K2(const uint4 *xp, const float *xd, const int *xs, const int *sel,   \
                                                                   const ExpSlot *tab, const unsigned char *base, int layer, int E,     \
                                                                   int K, int T, int role, int k, int n, int S, float *part) {          \
    pdl_entry();                                                                                                                       \
    t16d_gemv_k<K2>(xp, xd, xs, sel, tab, base, layer, E, K, T, role, k, n, S, part);                                                  \
  }
T16D_GEMV(3)
T16D_GEMV(4)
T16D_GEMV(5)

// h [T K][n] = bf16(silu(min(g, lim)) * clamp(u, +-lim) * w_j), g / u = had128(sum_s part) * svh. One warp per
// (pick, 128-block); block 128.
extern "C" __global__ void t16d_post_gu(const float *__restrict__ pg, const float *__restrict__ pu, int S, const int *__restrict__ sel,
                                        const float *__restrict__ wts, const ExpSlot *__restrict__ tab, const unsigned char *__restrict__ base,
                                        int layer, int E, int K, int T, int k, int n, int k2, float lim, float *__restrict__ h) {
  pdl_entry();
  const int lane = threadIdx.x & 31, wb = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, nblk = n / 128, picks = T * K;
  if (wb >= picks * nblk) return;
  const int j = wb / nblk, b = wb % nblk, i = 128 * b + 4 * lane;
  const ExpSlot s = tab[layer * E + sel[j]];
  if (s.gate == ~0ull) return;
  const size_t svo = t16_trellis_bytes(k2, k, n) + 2 * (size_t)k;
  const __half *svg = (const __half *)(base + s.gate + svo), *svu = (const __half *)(base + s.up + svo);
  float g[4] = {0, 0, 0, 0}, u[4] = {0, 0, 0, 0};
  for (int q = 0; q < S; q++)
#pragma unroll
    for (int t = 0; t < 4; t++) g[t] += pg[((size_t)q * picks + j) * n + i + t], u[t] += pu[((size_t)q * picks + j) * n + i + t];
  t16_had128_warp(g, lane);
  t16_had128_warp(u, lane);
  const float w = wts[j];
#pragma unroll
  for (int t = 0; t < 4; t++) {
    const float gv = fminf(g[t] * __half2float(svg[i + t]), lim), uv = fminf(fmaxf(u[t] * __half2float(svu[i + t]), -lim), lim);
    h[(size_t)j * n + i + t] = bf16r(gv / (1.f + expf(-gv)) * uv * w);
  }
}

// out [T][n] = sum over the token's resident picks (pick order) of had128(sum_s part) * svh; 0 if none. One warp per
// (token, 128-block); block 128.
extern "C" __global__ void t16d_post_down(const float *__restrict__ pd, int S, const int *__restrict__ sel, const ExpSlot *__restrict__ tab,
                                          const unsigned char *__restrict__ base, int layer, int E, int K, int T, int k, int n, int k2,
                                          float *__restrict__ out) {
  pdl_entry();
  const int lane = threadIdx.x & 31, wb = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, nblk = n / 128, picks = T * K;
  if (wb >= T * nblk) return;
  const int t = wb / nblk, b = wb % nblk, i = 128 * b + 4 * lane;
  const size_t svo = t16_trellis_bytes(k2, k, n) + 2 * (size_t)k;
  float o[4] = {0, 0, 0, 0};
  for (int kk = 0; kk < K; kk++) {
    const int j = t * K + kk;
    const ExpSlot s = tab[layer * E + sel[j]];
    if (s.gate == ~0ull) continue;
    float v[4] = {0, 0, 0, 0};
    for (int q = 0; q < S; q++)
#pragma unroll
      for (int r = 0; r < 4; r++) v[r] += pd[((size_t)q * picks + j) * n + i + r];
    t16_had128_warp(v, lane);
    const __half *sv = (const __half *)(base + s.down + svo);
#pragma unroll
    for (int r = 0; r < 4; r++) o[r] += v[r] * __half2float(sv[i + r]);
  }
#pragma unroll
  for (int r = 0; r < 4; r++) out[(size_t)t * n + i + r] = o[r];
}

// [qwen4-35b] t16d_post_down with a token's picks in parallel (QW_T16_PAR): warp w of the block takes pick w (K <= 16)
// of the token's 128-block, had128(sum_s part) into shared memory, then thread i of the first 128 sums the resident picks
// in pick order with svh. Every value is t16d_post_down's expression in its order (bit-identical); t16d_post_down runs
// a token's K picks one after another in one warp (16 warps a token at n = 2048). grid T n / 128, block 32 max(K, 4).
// PF (t16d_post_down_p_pf, QW_PF_L2): the picks' residency and svh values are read before the kernel's own PDL wait
// (sel / tab: written by qw_route, three launches back); only the partial sums are the previous kernel's.
template <bool PF, bool ADD>
__device__ __forceinline__ void t16d_post_down_p_body(const float *__restrict__ pd, int S, const int *__restrict__ sel, const ExpSlot *__restrict__ tab,
                                                      const unsigned char *__restrict__ base, int layer, int E, int K, int T, int k, int n, int k2,
                                                      float *__restrict__ out) {
  __shared__ float vs[16][128];
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nblk = n / 128, picks = T * K;
  const int t = blockIdx.x / nblk, b = blockIdx.x % nblk;
  const size_t svo = t16_trellis_bytes(k2, k, n) + 2 * (size_t)k;
  const bool resw = w < K && tab[layer * E + sel[t * K + (w < K ? w : 0)]].gate != ~0ull;
  float svk[16];
  uint32_t rmask = 0;
  if (threadIdx.x < 128) {
    const int i = 128 * b + threadIdx.x;
#pragma unroll
    for (int kk = 0; kk < 16; kk++) {
      svk[kk] = 0.f;
      if (kk >= K) break;
      const ExpSlot s = tab[layer * E + sel[t * K + kk]];
      if (s.gate == ~0ull) continue;
      rmask |= 1u << kk;
      svk[kk] = __half2float(((const __half *)(base + s.down + svo))[i]);
    }
  }
  if constexpr (PF) pdl_entry();
  if (resw) {
    const int j = t * K + w, i = 128 * b + 4 * lane;
    float v[4] = {0, 0, 0, 0};
    for (int q = 0; q < S; q++)
#pragma unroll
      for (int r = 0; r < 4; r++) v[r] += pd[((size_t)q * picks + j) * n + i + r];
    t16_had128_warp(v, lane);
#pragma unroll
    for (int r = 0; r < 4; r++) vs[w][4 * lane + r] = v[r];
  }
  __syncthreads();
  if (threadIdx.x >= 128) return;
  float o = 0.f;
#pragma unroll
  for (int kk = 0; kk < 16; kk++) {
    if (kk >= K) break;
    if (rmask >> kk & 1u) o += vs[kk][threadIdx.x] * svk[kk];
  }
  const size_t oi = (size_t)t * n + 128 * b + threadIdx.x;
  if constexpr (ADD) out[oi] += o;
  else out[oi] = o;
}
extern "C" __global__ void t16d_post_down_p(const float *__restrict__ pd, int S, const int *__restrict__ sel, const ExpSlot *__restrict__ tab,
                                            const unsigned char *__restrict__ base, int layer, int E, int K, int T, int k, int n, int k2,
                                            float *__restrict__ out) {
  pdl_entry();
  t16d_post_down_p_body<false, false>(pd, S, sel, tab, base, layer, E, K, T, k, n, k2, out);
}
extern "C" __global__ void t16d_post_down_p_pf(const float *__restrict__ pd, int S, const int *__restrict__ sel, const ExpSlot *__restrict__ tab,
                                               const unsigned char *__restrict__ base, int layer, int E, int K, int T, int k, int n, int k2,
                                               float *__restrict__ out) {
  t16d_post_down_p_body<true, false>(pd, S, sel, tab, base, layer, E, K, T, k, n, k2, out);
}
// Dual-K layers: the second run's post_down adds into the first run's out (the separate add_inplace, same FADD).
extern "C" __global__ void t16d_post_down_p_add(const float *__restrict__ pd, int S, const int *__restrict__ sel, const ExpSlot *__restrict__ tab,
                                                const unsigned char *__restrict__ base, int layer, int E, int K, int T, int k, int n, int k2,
                                                float *__restrict__ out) {
  pdl_entry();
  t16d_post_down_p_body<false, true>(pd, S, sel, tab, base, layer, E, K, T, k, n, k2, out);
}
extern "C" __global__ void t16d_post_down_p_pf_add(const float *__restrict__ pd, int S, const int *__restrict__ sel, const ExpSlot *__restrict__ tab,
                                                   const unsigned char *__restrict__ base, int layer, int E, int K, int T, int k, int n, int k2,
                                                   float *__restrict__ out) {
  t16d_post_down_p_body<true, true>(pd, S, sel, tab, base, layer, E, K, T, k, n, k2, out);
}

// [qwen4-35b] t16d_post_gu and the down's t16d_prep in one launch (QW_T16_PAR): warp (pick j, 128-block b of h) makes
// its four h values per lane as t16d_post_gu (sum_s part, had128, svh, swiglu, pick weight, bf16) and keeps them in
// registers for the prep of half b % 2 of 256-group b / 2 (h * suh of the down matrix, had128); the group's two warps
// (2c, 2c + 1 of the block) exchange their absolute maxima and integer sums through shared memory (a max and an int sum
// are exact in any order), so xp / xd / xs are t16d_prep's bits; h is not stored (only that prep read it). grid
// T K (n / 128) / 4, block 128; n % 256 == 0. kg / kd: the gate / up and the down matrices' K2.
// PF (t16d_post_gu_prep_pf, QW_PF_L2): the expert's scales and the pick weight before the kernel's own PDL wait (sel,
// wts, tab: written by qw_route, three launches back); only the partial sums are the previous kernel's.
template <bool PF>
__device__ __forceinline__ void t16d_post_gu_prep_body(const float *__restrict__ pg, const float *__restrict__ pu, int S, const int *__restrict__ sel,
                                                       const float *__restrict__ wts, const ExpSlot *__restrict__ tab, const unsigned char *__restrict__ base,
                                                       int layer, int E, int K, int T, int k, int n, int kg, int kd, float lim,
                                                       uint32_t *__restrict__ xp, float *__restrict__ xd, int *__restrict__ xs) {
  __shared__ float mh[4];
  __shared__ int sh[4];
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, wb = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, nblk = n / 128, picks = T * K;
  const bool live = wb < picks * nblk;
  const int j = live ? wb / nblk : 0, b = wb % nblk, i = 128 * b + 4 * lane;
  const ExpSlot s = tab[layer * E + sel[j]];
  const bool run = live && s.gate != ~0ull;
  float sgv[4] = {0, 0, 0, 0}, suv[4] = {0, 0, 0, 0}, sdv[4] = {0, 0, 0, 0}, wj = 0.f;
  if (run) {
    const size_t svo = t16_trellis_bytes(kg, k, n) + 2 * (size_t)k;
    const __half *svg = (const __half *)(base + s.gate + svo), *svu = (const __half *)(base + s.up + svo);
    const __half *suh = (const __half *)(t16_mat(s, base, 2) + t16_trellis_bytes(kd, n, k));
#pragma unroll
    for (int t = 0; t < 4; t++) sgv[t] = __half2float(svg[i + t]), suv[t] = __half2float(svu[i + t]), sdv[t] = __half2float(suh[i + t]);
    wj = wts[j];
  }
  if constexpr (PF) pdl_entry();
  float v[4] = {0, 0, 0, 0};
  float m = 0.f;
  if (run) {
    float g[4] = {0, 0, 0, 0}, u[4] = {0, 0, 0, 0};
    for (int q = 0; q < S; q++)
#pragma unroll
      for (int t = 0; t < 4; t++) g[t] += pg[((size_t)q * picks + j) * n + i + t], u[t] += pu[((size_t)q * picks + j) * n + i + t];
    t16_had128_warp(g, lane);
    t16_had128_warp(u, lane);
#pragma unroll
    for (int t = 0; t < 4; t++) {
      const float gv = fminf(g[t] * sgv[t], lim), uv = fminf(fmaxf(u[t] * suv[t], -lim), lim);
      const float hv = bf16r(gv / (1.f + expf(-gv)) * uv * wj);
      v[t] = hv * sdv[t];
    }
    t16_had128_warp(v, lane);
#pragma unroll
    for (int q = 0; q < 4; q++) m = fmaxf(m, fabsf(v[q]));
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
  }
  if (lane == 0) mh[w] = m;
  __syncthreads();
  const float mg = fmaxf(mh[w & ~1], mh[w | 1]);
  const float id = mg > 0.f ? 127.f / mg : 0.f;
  int sum = 0;
  if (run) {
    int q[4];
#pragma unroll
    for (int qq = 0; qq < 4; qq++) q[qq] = __float2int_rn(v[qq] * id), sum += q[qq];
    const size_t r = (size_t)j * n + i;
    const uint32_t b0 = q[0] & 255, b1 = q[1] & 255, b2 = q[2] & 255, b3 = q[3] & 255;
    xp[r / 2] = b0 | b0 << 8 | b1 << 16 | b1 << 24;
    xp[r / 2 + 1] = b2 | b2 << 8 | b3 << 16 | b3 << 24;
    for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
  }
  if (lane == 0) sh[w] = sum;
  __syncthreads();
  if (run && lane == 0 && (b & 1) == 0) {
    const int groups = n / 256, gr = b / 2;
    xd[(size_t)j * groups + gr] = mg / 127.f, xs[(size_t)j * groups + gr] = sh[w] + sh[w + 1];
  }
}
extern "C" __global__ void t16d_post_gu_prep(const float *__restrict__ pg, const float *__restrict__ pu, int S, const int *__restrict__ sel,
                                             const float *__restrict__ wts, const ExpSlot *__restrict__ tab, const unsigned char *__restrict__ base,
                                             int layer, int E, int K, int T, int k, int n, int kg, int kd, float lim,
                                             uint32_t *__restrict__ xp, float *__restrict__ xd, int *__restrict__ xs) {
  pdl_entry();
  t16d_post_gu_prep_body<false>(pg, pu, S, sel, wts, tab, base, layer, E, K, T, k, n, kg, kd, lim, xp, xd, xs);
}
extern "C" __global__ void t16d_post_gu_prep_pf(const float *__restrict__ pg, const float *__restrict__ pu, int S, const int *__restrict__ sel,
                                                const float *__restrict__ wts, const ExpSlot *__restrict__ tab, const unsigned char *__restrict__ base,
                                                int layer, int E, int K, int T, int k, int n, int kg, int kd, float lim,
                                                uint32_t *__restrict__ xp, float *__restrict__ xd, int *__restrict__ xs) {
  t16d_post_gu_prep_body<true>(pg, pu, S, sel, wts, tab, base, layer, E, K, T, k, n, kg, kd, lim, xp, xd, xs);
}

// ---------------------------------------------------------------- EXL3 mul1 (types 1020-1023)
// turboderp's exllamav3 quants in T16's blob and layouts (crate::t16, SPEC in quant/README.md): the same stream and
// states, exllamav3's tensor-core tile order and mul1 codebook. Input r, output c of a tile sit at position
// p = 8 (4 (c & 7) + (r & 7) / 2) + (r & 1) + 2 (r >> 3) + 4 (c >> 3); output c's 16 positions are p_min + 8 g + i
// (g, i = 0..3; input r = 2 g + (i & 1) + 8 (i >> 1)), p_min = 32 (c & 7) + 4 (c >> 3) even, so their window ends
// relative to s0 = end(p_min) - 16 are constants of (K2, g, i) (m1_rel) and lie in 97 stream bits from s0 (16 + 27 K
// at most: 84 at K 2.5, 97 at K 3), so four words hold them whatever s0's offset in its word. B = byte
// sum of state * 0x83DCD12D. Prefill (dequant_m1_f16) takes exllamav3's fp16 value fp16(fma(fp16(1024 + B), 0x1eee,
// 0xc931)); decode (m1d_gemv) the exact affine (887 (B - 510) - 238) / 2^17 with exact integer sums, the CPU kernel's
// (cpu/m1k.rs) epilogue and bits. t16d_prep / t16d_post_* / repack_t16 / t16_pre / t16_post are layout-only and shared.

__host__ __device__ constexpr int m1_rel(int K2, int g, int i) {
  return 16 + (K2 % 2 ? (8 * g + i) * (K2 / 2) + (8 * g + i + 1) / 2 : (8 * g + i) * (K2 / 2));
}

// exllamav3's mul1 decode (codebook.cuh, cb == 2): dp4a byte sum into the fp16 bits of 1024 + B, one fp16 fma
__device__ __forceinline__ __half m1_value(uint32_t st) {
  const uint32_t s = __dp4a(st * 0x83DCD12Du, 0x01010101u, 0x6400u);
  return __hfma(__ushort_as_half((unsigned short)s), __ushort_as_half((unsigned short)0x1eee), __ushort_as_half((unsigned short)0xc931));
}
// a weight as the dequant kernels store it: its f16 value, or (unsigned char) pf_m1_i8.cuh's int8 code, (A - 510 + 1) >> 2
template <class O>
__device__ __forceinline__ unsigned short m1_elem(uint32_t st) {
  if constexpr (sizeof(O) == 1) return (unsigned short)((__dp4a(st * 0x83DCD12Du, 0x01010101u, 3u) >> 2) ^ 0x80u);
  else return __half_as_ushort(m1_value(st));
}
// 16 consecutive weights of a row
__device__ __forceinline__ void m1_store16(__half *out, const unsigned short (&v)[16]) {
  uint32_t h[8];
#pragma unroll
  for (int r = 0; r < 8; r++) h[r] = (uint32_t)v[2 * r] | (uint32_t)v[2 * r + 1] << 16;
  uint4 *o = (uint4 *)out;
  o[0] = make_uint4(h[0], h[1], h[2], h[3]);
  o[1] = make_uint4(h[4], h[5], h[6], h[7]);
}
__device__ __forceinline__ void m1_store16(unsigned char *out, const unsigned short (&v)[16]) {
  uint32_t h[4];
#pragma unroll
  for (int r = 0; r < 4; r++) h[r] = (uint32_t)v[4 * r] | (uint32_t)v[4 * r + 1] << 8 | (uint32_t)v[4 * r + 2] << 16 | (uint32_t)v[4 * r + 3] << 24;
  *(uint4 *)out = make_uint4(h[0], h[1], h[2], h[3]);
}

// stream bits s0 .. s0 + 127 - sh of a tile (w: its nw MSB-first u32 words; word i0 holds bit s0 at offset sh from its
// top): hi = bits 0 .. 63, lo = bits 64 .. 127 (its last sh bits zero; sh <= 31, so bit 96 is always there)
struct M1Win {
  uint64_t hi, lo;
  __device__ __forceinline__ M1Win(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, int sh) {
    const uint64_t a = (uint64_t)w0 << 32 | w1, b = (uint64_t)w2 << 32 | w3;
    hi = sh ? (a << sh) | (b >> (64 - sh)) : a;
    lo = b << sh;
  }
  // the 16-bit window ending (exclusive) at relative bit e (16 <= e <= 97, a constant after unrolling)
  __device__ __forceinline__ uint32_t at(int e) const {
    if (e <= 64) return (uint32_t)(hi >> (64 - e)) & 0xFFFFu;
    if (e >= 80) return (uint32_t)(lo >> (128 - e)) & 0xFFFFu;
    return (uint32_t)((hi << (e - 64)) | (lo >> (128 - e))) & 0xFFFFu;
  }
};

// s0 (unwrapped start bit) of output column c's windows
__device__ __forceinline__ int m1_s0(int K2, int c) { return t16_bit_end(K2, 32 * (c & 7) + 4 * (c >> 3)) - 16 + 128 * K2; }

// W_inner^T as f16 [n][k] (row = output) for cuBLAS, exllamav3's fp16 values; layouts as dequant_t16_f16. One thread
// per (tile, output column): grid (ceil(k / 512), n / 16), block 512 (tile ti = lane, output c = warp). Repacked: the
// block's 32 tiles (n / 16 tiles apart) are read once into shared memory with coalesced word loads, instead of each of
// the 16 warps reading its column's four words of each tile (repacked K 1.5 / 2 / 2.5 32.3 / 33.4 / 33.6 -> 31.2 / 31.8
// / 33.7 us on 5120 x 2304, T16 32.1 / 32.8 / 33.5; stored tiles are contiguous and stay direct, 30.3 / 31.1 / 31.9
// vs T16 30.9 / 31.4 / 32.2; gpu_exl3 dequant_speed on the RTX 3090).
template <int K2, bool repacked, class O>
__device__ __forceinline__ void m1_dequant_f16(const unsigned char *w, O *out, int n, int k, int bx, int by, uint32_t *sw) {
  const int kt = k >> 4, nt = n >> 4;
  const int lane = threadIdx.x & 31, ti0 = bx * 32, ti = ti0 + lane, c = threadIdx.x >> 5, tj = by;
  constexpr int nw = 4 * K2, stride = nw + 1;
  const int s0 = m1_s0(K2, c), i0 = (s0 >> 5) % nw;
  if constexpr (K2 <= 6) {
    uint32_t ww[4];
    if (repacked) {
      for (int i = threadIdx.x; i < 32 * nw; i += blockDim.x) {
        const int tl = i / nw, wd = i % nw;
        if (ti0 + tl < kt) sw[tl * stride + wd] = ((const uint32_t *)(w + ((size_t)(ti0 + tl) * nt + tj) * 4 * nw))[wd];
      }
      __syncthreads();
      if (ti >= kt) return;
#pragma unroll
      for (int j = 0; j < 4; j++) ww[j] = sw[lane * stride + (i0 + j) % nw];
    } else {
      if (ti >= kt) return;
      const uint32_t *tw = (const uint32_t *)(w + ((size_t)tj * kt + ti) * 4 * nw);
#pragma unroll
      for (int j = 0; j < 4; j++) ww[j] = __byte_perm(tw[(i0 + j) % nw], 0, 0x0123);
    }
    const M1Win win(ww[0], ww[1], ww[2], ww[3], s0 & 31);
    unsigned short v[16];
#pragma unroll
    for (int g = 0; g < 4; g++)
#pragma unroll
      for (int i = 0; i < 4; i++) v[2 * g + (i & 1) + 8 * (i >> 1)] = m1_elem<O>(win.at(m1_rel(K2, g, i)));
    m1_store16(out + (size_t)(tj * 16 + c) * k + ti * 16, v);
  } else {
    // High-bit integer EXL3 mul1 (K = 4, 5, 6 -> K2 = 8, 10, 12): each g = 0..3 spans 16 + 3*K <= 34 bits with
    // sh_g + 16 + 3*K <= 64, so 2 words (one u64) hold all 4 windows of group g with zero extra registers.
    constexpr int K = K2 / 2;
    unsigned short v[16];
    if (repacked) {
      for (int i = threadIdx.x; i < 32 * nw; i += blockDim.x) {
        const int tl = i / nw, wd = i % nw;
        if (ti0 + tl < kt) sw[tl * stride + wd] = ((const uint32_t *)(w + ((size_t)(ti0 + tl) * nt + tj) * 4 * nw))[wd];
      }
      __syncthreads();
      if (ti >= kt) return;
#pragma unroll
      for (int g = 0; g < 4; g++) {
        const int b0 = s0 + 8 * g * K, wi = (b0 >> 5) % nw, wi1 = wi + 1 == nw ? 0 : wi + 1, sh = b0 & 31;
        const uint64_t v64 = ((uint64_t)sw[lane * stride + wi] << 32) | (uint64_t)sw[lane * stride + wi1];
#pragma unroll
        for (int i = 0; i < 4; i++) v[2 * g + (i & 1) + 8 * (i >> 1)] = m1_elem<O>((uint32_t)(v64 >> (48 - sh - i * K)) & 0xFFFFu);
      }
    } else {
      if (ti >= kt) return;
      const uint32_t *tw = (const uint32_t *)(w + ((size_t)tj * kt + ti) * 4 * nw);
#pragma unroll
      for (int g = 0; g < 4; g++) {
        const int b0 = s0 + 8 * g * K, wi = (b0 >> 5) % nw, wi1 = wi + 1 == nw ? 0 : wi + 1, sh = b0 & 31;
        const uint32_t w0 = __byte_perm(tw[wi], 0, 0x0123), w1 = __byte_perm(tw[wi1], 0, 0x0123);
        const uint64_t v64 = ((uint64_t)w0 << 32) | (uint64_t)w1;
#pragma unroll
        for (int i = 0; i < 4; i++) v[2 * g + (i & 1) + 8 * (i >> 1)] = m1_elem<O>((uint32_t)(v64 >> (48 - sh - i * K)) & 0xFFFFu);
      }
    }
    m1_store16(out + (size_t)(tj * 16 + c) * k + ti * 16, v);
  }
}
// dequant_m1_f16's per-block work for block (bx, by) of its grid
template <class O>
__device__ __forceinline__ void m1_dequant_f16_at(int k2, const unsigned char *w, O *out, int n, int k, int repacked, int bx, int by, uint32_t *sw) {
  if (repacked) {
    if (k2 == 3) m1_dequant_f16<3, true>(w, out, n, k, bx, by, sw);
    else if (k2 == 4) m1_dequant_f16<4, true>(w, out, n, k, bx, by, sw);
    else if (k2 == 5) m1_dequant_f16<5, true>(w, out, n, k, bx, by, sw);
    else if (k2 == 6) m1_dequant_f16<6, true>(w, out, n, k, bx, by, sw);
    else if (k2 == 8) m1_dequant_f16<8, true>(w, out, n, k, bx, by, sw);
    else if (k2 == 10) m1_dequant_f16<10, true>(w, out, n, k, bx, by, sw);
    else m1_dequant_f16<12, true>(w, out, n, k, bx, by, sw);
  } else {
    if (k2 == 3) m1_dequant_f16<3, false>(w, out, n, k, bx, by, sw);
    else if (k2 == 4) m1_dequant_f16<4, false>(w, out, n, k, bx, by, sw);
    else if (k2 == 5) m1_dequant_f16<5, false>(w, out, n, k, bx, by, sw);
    else if (k2 == 6) m1_dequant_f16<6, false>(w, out, n, k, bx, by, sw);
    else if (k2 == 8) m1_dequant_f16<8, false>(w, out, n, k, bx, by, sw);
    else if (k2 == 10) m1_dequant_f16<10, false>(w, out, n, k, bx, by, sw);
    else m1_dequant_f16<12, false>(w, out, n, k, bx, by, sw);
  }
}
extern "C" __global__ void dequant_m1_f16(int k2, const unsigned char *w, __half *out, int n, int k, int repacked) {
  pdl_entry();
  __shared__ uint32_t sw[32 * 49];
  m1_dequant_f16_at(k2, w, out, n, k, repacked, blockIdx.x, blockIdx.y, sw);
}

// [qwen4-35b] An expert's gate, up and down (an EXL3 layer's [inter][d], [inter][d] and [d][inter]) in one launch
// (QW_PF_DQ3): 1-D grid of 2 gx gy + dx dy blocks of 512, the gate's dequant_m1_f16 grid (gx = ceil(d / 512), gy =
// inter / 16), the up's, then the down's (dx = ceil(inter / 512), dy = d / 16); the same values as three launches
extern "C" __global__ void dequant_m1_f16_3(int k2g, int k2d, const unsigned char *wg, const unsigned char *wu,
                                            const unsigned char *wd, __half *og, __half *ou, __half *od, int d, int inter,
                                            int repacked) {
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

// the window ending (exclusive) at relative bit e (16 <= e <= 97, a constant after unrolling) of the MSB-first stream
// bits u[0]:u[1]:u[2]:u[3]: one shift when it is a word's top half, one mask when its bottom half, else shift + mask
__device__ __forceinline__ uint32_t m1_at(const uint32_t (&u)[4], int e) {
  const int k = (e - 1) >> 5, rs = 32 * (k + 1) - e;
  if (e - 16 >= 32 * k) return rs == 16 ? u[k] >> 16 : (u[k] >> rs) & 0xFFFFu;
  return __funnelshift_r(u[k], u[k - 1], rs) & 0xFFFFu;
}

// decode GEMV on the GPU layout: t16d_gemv's grid, k-splits and cp.async staging of the warp's two tile columns; per
// tile row one window set and IMAD per weight, then one dp4a of the four product bytes with the input's quad
// [q q q q]. part[S][T K][n] = per split the CPU kernel's sum: f += d (887/2^17 (A - 510 s) - 238/2^17 s), fused.
// The windows: each lane aligns its tile row's stream bits once (three funnel shifts to u[0..2], bits s0 .. s0 + 95;
// at K2 = 6 its last window ends at 97: u[3] = the fourth word shifted, its top bit is bit 96), then a window costs
// one shift and / or mask (K2 = 4: windows 16 bits apart share a funnel shift, both halves of it).
// The group's 256 quads are expanded once per block (the four warps share pick and split: n % 128 == 0, as every
// k / n here is a multiple of 256) from x pair words prefetched into registers one group ahead (2 KB double buffer,
// one __syncthreads per group). [exl3opt] 6-expert layer call K 1.5 / 2 / 2.5 141.6 / 138.7 / 151.1 ->
// 111.3 / 113.5 / 124.9 us (T16 96.1 / 105.5 / 117.4; gpu_t16 t16_decode_speed on the RTX 3090). Tried and slower:
// the int8 tensor cores (A = the products' bytes, k = input x byte, B = the quads; tensor-pipe bound with 32 MACs per
// weight), MMA on part of the tile rows next to dp4a, dp4a in the tensor-core lane layout with shared shifts (10%
// fewer instructions, same time); gpu_exl3 gemv_speed shows the GEMV compute-bound even L2-resident.
template <int K2, bool EF = false>
__device__ __forceinline__ void m1d_gemv_k(const uint4 *__restrict__ xp, const float *__restrict__ xd, const int *__restrict__ xs,
                                           const int *__restrict__ sel, const ExpSlot *__restrict__ tab, const unsigned char *__restrict__ base,
                                           int layer, int E, int K, int T, int role, int k, int n, int S, float *__restrict__ part) {
  const int lane = threadIdx.x & 31, warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int nbs = n / 16, groups = k / 256, pairs = nbs / 2, picks = T * K;
  if (warp >= picks * pairs * S) return;
  const int s = warp / (picks * pairs), r = warp % (picks * pairs), j = r / pairs, nb = 2 * (r % pairs) + lane / 16, c = lane % 16;
  const ExpSlot sl = tab[layer * E + sel[j]];
  if (sl.gate == ~0ull) return;
  const int g0 = groups * s / S, g1 = groups * (s + 1) / S;
  constexpr int WT = 4 * K2;
  const int s0 = m1_s0(K2, c), sh = s0 & 31, i0 = (s0 >> 5) % WT;
  const int i1 = (i0 + 1) % WT, i2 = (i0 + 2) % WT, i3 = (i0 + 3) % WT;
  const uint32_t step = (uint32_t)nbs * WT;
  const uint32_t *xe = (const uint32_t *)(xp + (size_t)j * (k / 8)) + 128 * g0;
  constexpr int TW = 2 * WT, CH = TW / 4;
  __shared__ __align__(16) uint32_t sm[4][2][16 * TW];
  __shared__ __align__(16) uint32_t smq[2][256];
  uint32_t(*const buf)[16 * TW] = sm[(threadIdx.x >> 5) & 3];
  const uint32_t *tw = (const uint32_t *)t16_mat(sl, base, role) + ((size_t)16 * g0 * nbs + (nb & ~1)) * WT;
  constexpr int NQ = 16 * CH / 32;
  static_assert(16 * CH % 32 == 0, "chunks per group must split evenly over the warp");
  uint32_t goff[NQ], soff[NQ];
#pragma unroll
  for (int q = 0; q < NQ; q++) {
    const int c16 = lane + 32 * q, row = c16 / CH, ch = c16 % CH;
    goff[q] = row * step + 4 * ch, soff[q] = 4 * (row * TW + 4 * ch);
  }
  const uint32_t sb0 = (uint32_t)__cvta_generic_to_shared(&buf[0][0]), sbs = 4 * 16 * TW;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  uint64_t l2pol = 0ull;
  if constexpr (EF) {
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(l2pol));
  }
#endif
  auto issue = [&](int gr, int bi) {
    const uint32_t *src = tw + (size_t)(gr - g0) * 16 * step;
    const uint32_t db = sb0 + bi * sbs;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    if constexpr (EF) {
#pragma unroll
      for (int q = 0; q < NQ; q++) asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;" ::"r"(db + soff[q]), "l"(src + goff[q]), "l"(l2pol));
    } else
#endif
    {
#pragma unroll
      for (int q = 0; q < NQ; q++) asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(db + soff[q]), "l"(src + goff[q]));
    }
    asm volatile("cp.async.commit_group;");
  };
  issue(g0, 0);
  const int lo = (lane / 16) * WT, tid = threadIdx.x & 127;
  uint32_t xw = __ldg(xe + tid);  // pair word tid of the group: inputs 2 tid, 2 tid + 1
  float f = 0.f;
  for (int gr = g0, bi = 0; gr < g1; gr++, bi ^= 1) {
    if (gr + 1 < g1) issue(gr + 1, bi ^ 1);
    else asm volatile("cp.async.commit_group;");
    *(uint2 *)&smq[bi][2 * tid] = make_uint2(__byte_perm(xw, 0, 0x0000), __byte_perm(xw, 0, 0x2222));
    if (gr + 1 < g1) xw = __ldg(xe + 128 * (gr + 1 - g0) + tid);
    asm volatile("cp.async.wait_group 1;" ::: "memory");
    __syncthreads();
    // four dp4a chains (window i), an exact integer sum in any order
    int ac[4] = {0, 0, 0, 0};
#pragma unroll 4
    for (int t = 0; t < 16; t++) {
      const uint32_t *w = &buf[bi][t * TW + lo];
      uint32_t qw[16];
      const uint4 *q4 = (const uint4 *)&smq[bi][16 * t];
#pragma unroll
      for (int h = 0; h < 4; h++) {
        const uint4 v = q4[h];
        qw[4 * h] = v.x, qw[4 * h + 1] = v.y, qw[4 * h + 2] = v.z, qw[4 * h + 3] = v.w;
      }
      // stream bits s0 .. s0 + 95 (K2 = 3: 64 suffice, its last window ends at 57; K2 = 6: bit 96 in u[3])
      constexpr bool w3 = m1_rel(K2, 3, 3) > 64, w4 = m1_rel(K2, 3, 3) > 96;
      const uint32_t a0 = w[i0], a1 = w[i1], a2 = w[i2], a3 = w3 ? w[i3] : 0u;
      const uint32_t u[4] = {__funnelshift_l(a1, a0, sh), __funnelshift_l(a2, a1, sh), w3 ? __funnelshift_l(a3, a2, sh) : 0u,
                             w4 ? a3 << sh : 0u};
      if (K2 == 4) {
        // window (g, i) ends at 16 + 16 g + 2 i: y0 = bits 2i .. 2i + 31 hold g = 0 (top) and 1, y1 g = 2 and 3
#pragma unroll
        for (int i = 0; i < 4; i++) {
          const uint32_t y0 = i ? __funnelshift_l(u[1], u[0], 2 * i) : u[0], y1 = i ? __funnelshift_l(u[2], u[1], 2 * i) : u[1];
          const uint32_t st[4] = {y0 >> 16, y0 & 0xFFFFu, y1 >> 16, y1 & 0xFFFFu};
#pragma unroll
          for (int g = 0; g < 4; g++) ac[i] = t16_dp4a(st[g] * 0x83DCD12Du, (int)qw[2 * g + (i & 1) + 8 * (i >> 1)], ac[i]);
        }
      } else {
#pragma unroll
        for (int g = 0; g < 4; g++)
#pragma unroll
          for (int i = 0; i < 4; i++) ac[i] = t16_dp4a(m1_at(u, m1_rel(K2, g, i)) * 0x83DCD12Du, (int)qw[2 * g + (i & 1) + 8 * (i >> 1)], ac[i]);
      }
    }
    const int sg = __ldg(xs + (size_t)j * groups + gr);
    const int iw = (ac[0] + ac[1]) + (ac[2] + ac[3]) - 510 * sg;
    f = __fmaf_rn(__ldg(xd + (size_t)j * groups + gr), __fmaf_rn(887.f / 131072.f, (float)iw, -__fmul_rn(238.f / 131072.f, (float)sg)), f);
    __syncwarp();
  }
  part[((size_t)s * picks + j) * n + 16 * nb + c] = f;
}

// High-bit integer EXL3 mul1 decode GEMV (K = 4, 5, 6 -> K2 = 8, 10, 12): half-group cp.async staging (8 tile rows
// per buffer: 16/20/24 KB smem -> high occupancy on sm_86 and sm_120) and 2-word u64 extraction per g = 0..3.
// [qwen4-35b] PF (QW_PF_L2, the _pf kernels): the kernel's own pdl_entry after the first half-group's weights are in
// flight (their expert comes from the router's picks, which every kernel two launches back has finished writing; only
// the activations need the previous kernel), so their fetch overlaps the end of that kernel; the same arithmetic.
template <int K2, bool EF = false, bool PF = false, bool OPT = false>
__device__ __forceinline__ void m1d_gemv_k_hi(const uint4 *__restrict__ xp, const float *__restrict__ xd, const int *__restrict__ xs,
                                              const int *__restrict__ sel, const ExpSlot *__restrict__ tab, const unsigned char *__restrict__ base,
                                              int layer, int E, int K, int T, int role, int k, int n, int S, float *__restrict__ part) {
  const int lane = threadIdx.x & 31, warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int nbs = n / 16, groups = k / 256, pairs = nbs / 2, picks = T * K;
  if (warp >= picks * pairs * S) return;
  const int s = warp / (picks * pairs), r = warp % (picks * pairs), j = r / pairs, nb = 2 * (r % pairs) + lane / 16, c = lane % 16;
  const ExpSlot sl = tab[layer * E + sel[j]];
  if (sl.gate == ~0ull) return;
  const int g0 = groups * s / S, g1 = groups * (s + 1) / S;
  if (g0 >= g1) {
    if constexpr (PF) pdl_entry();
    part[((size_t)s * picks + j) * n + 16 * nb + c] = 0.f;
    return;
  }
  constexpr int WT = 4 * K2, KB = K2 / 2;
  const int s0 = m1_s0(K2, c);
  int wi[4], wi1[4], shg[4];
#pragma unroll
  for (int g = 0; g < 4; g++) {
    const int b0 = s0 + 8 * g * KB;
    wi[g] = (b0 >> 5) % WT;
    wi1[g] = wi[g] + 1 == WT ? 0 : wi[g] + 1;
    shg[g] = b0 & 31;
  }
  const uint32_t step = (uint32_t)nbs * WT;
  const uint32_t *xe = (const uint32_t *)(xp + (size_t)j * (k / 8)) + 128 * g0;
  constexpr int TW = 2 * WT, CH = TW / 4, TH = 8;
  __shared__ __align__(16) uint32_t sm[4][2][TH * TW];
  __shared__ __align__(16) uint32_t smq[2][256];
  uint32_t(*const buf)[TH * TW] = sm[(threadIdx.x >> 5) & 3];
  const uint32_t *tw = (const uint32_t *)t16_mat(sl, base, role) + ((size_t)16 * g0 * nbs + (nb & ~1)) * WT;
  constexpr int NQ = TH * CH / 32;
  static_assert(TH * CH % 32 == 0, "half-group chunks must split evenly over the warp");
  uint32_t goff[NQ], soff[NQ];
#pragma unroll
  for (int q = 0; q < NQ; q++) {
    const int c16 = lane + 32 * q, row = c16 / CH, ch = c16 % CH;
    goff[q] = row * step + 4 * ch, soff[q] = 4 * (row * TW + 4 * ch);
  }
  const uint32_t sb0 = (uint32_t)__cvta_generic_to_shared(&buf[0][0]), sbs = 4 * TH * TW;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  uint64_t l2pol = 0ull;
  if constexpr (EF) {
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(l2pol));
  }
#endif
  const int h0 = 2 * g0, h1 = 2 * g1;
  auto issue = [&](int hg, int bi) {
    const uint32_t *src = tw + (size_t)(hg - h0) * TH * step;
    const uint32_t db = sb0 + bi * sbs;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    if constexpr (EF) {
#pragma unroll
      for (int q = 0; q < NQ; q++) asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;" ::"r"(db + soff[q]), "l"(src + goff[q]), "l"(l2pol));
    } else
#endif
    {
#pragma unroll
      for (int q = 0; q < NQ; q++) asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(db + soff[q]), "l"(src + goff[q]));
    }
    asm volatile("cp.async.commit_group;");
  };
  issue(h0, 0);
  if constexpr (PF) pdl_entry();
  const int lo = (lane / 16) * WT, tid = threadIdx.x & 127;
  uint32_t xw = __ldg(xe + tid);
  float f = 0.f;
  int ac[4] = {0, 0, 0, 0};
  for (int hg = h0, bi = 0; hg < h1; hg++, bi ^= 1) {
    if (hg + 1 < h1) issue(hg + 1, bi ^ 1);
    else asm volatile("cp.async.commit_group;");
    const int gr = hg >> 1, half = hg & 1, qbi = gr & 1;
    if (half == 0) {
      *(uint2 *)&smq[qbi][2 * tid] = make_uint2(__byte_perm(xw, 0, 0x0000), __byte_perm(xw, 0, 0x2222));
      if (gr + 1 < g1) xw = __ldg(xe + 128 * (gr + 1 - g0) + tid);
      ac[0] = ac[1] = ac[2] = ac[3] = 0;
    }
    asm volatile("cp.async.wait_group 1;" ::: "memory");
    if constexpr (OPT) {
      if (half == 0) __syncthreads();
      else __syncwarp();
    } else {
      __syncthreads();
    }
#pragma unroll 4
    for (int t = 0; t < TH; t++) {
      const uint32_t *w = &buf[bi][t * TW + lo];
      uint32_t qw[16];
      const uint4 *q4 = (const uint4 *)&smq[qbi][16 * (half * TH + t)];
#pragma unroll
      for (int h = 0; h < 4; h++) {
        const uint4 v = q4[h];
        qw[4 * h] = v.x, qw[4 * h + 1] = v.y, qw[4 * h + 2] = v.z, qw[4 * h + 3] = v.w;
      }
#pragma unroll
      for (int g = 0; g < 4; g++) {
        if constexpr (OPT) {
          const uint32_t wh = w[wi[g]], wl = w[wi1[g]];
          const int sh = shg[g];
          const uint32_t u = __funnelshift_l(wl, wh, sh);
          ac[0] = t16_dp4a((u >> 16) * 0x83DCD12Du, (int)qw[2 * g + 0], ac[0]);
          ac[1] = t16_dp4a(((u >> (16 - KB)) & 0xFFFFu) * 0x83DCD12Du, (int)qw[2 * g + 1], ac[1]);
          ac[2] = t16_dp4a(((u >> (16 - 2 * KB)) & 0xFFFFu) * 0x83DCD12Du, (int)qw[2 * g + 8], ac[2]);
          uint32_t st3;
          if constexpr (K2 == 12) {
            st3 = __funnelshift_r(wl, wh, 30 - sh) & 0xFFFFu;
          } else {
            st3 = (u >> (16 - 3 * KB)) & 0xFFFFu;
          }
          ac[3] = t16_dp4a(st3 * 0x83DCD12Du, (int)qw[2 * g + 9], ac[3]);
        } else {
          const uint64_t v64 = ((uint64_t)w[wi[g]] << 32) | (uint64_t)w[wi1[g]];
          const int sh = shg[g];
#pragma unroll
          for (int i = 0; i < 4; i++) {
            const uint32_t st = (uint32_t)(v64 >> (48 - sh - i * KB)) & 0xFFFFu;
            ac[i] = t16_dp4a(st * 0x83DCD12Du, (int)qw[2 * g + (i & 1) + 8 * (i >> 1)], ac[i]);
          }
        }
      }
    }
    if (half == 1) {
      const int sg = __ldg(xs + (size_t)j * groups + gr);
      const int iw = (ac[0] + ac[1]) + (ac[2] + ac[3]) - 510 * sg;
      f = __fmaf_rn(__ldg(xd + (size_t)j * groups + gr), __fmaf_rn(887.f / 131072.f, (float)iw, -__fmul_rn(238.f / 131072.f, (float)sg)), f);
    }
    __syncwarp();
  }
  part[((size_t)s * picks + j) * n + 16 * nb + c] = f;
}

#define M1D_GEMV(K2)                                                                                                                    \
  extern "C" __global__ void __launch_bounds__(128) m1d_gemv_##K2(const uint4 *xp, const float *xd, const int *xs, const int *sel,    \
                                                                  const ExpSlot *tab, const unsigned char *base, int layer, int E,      \
                                                                  int K, int T, int role, int k, int n, int S, float *part) {           \
    pdl_entry();                                                                                                                       \
    if constexpr (K2 <= 6) m1d_gemv_k<K2>(xp, xd, xs, sel, tab, base, layer, E, K, T, role, k, n, S, part);                            \
    else m1d_gemv_k_hi<K2>(xp, xd, xs, sel, tab, base, layer, E, K, T, role, k, n, S, part);                                           \
  }
M1D_GEMV(3)
M1D_GEMV(4)
M1D_GEMV(5)
M1D_GEMV(6)
M1D_GEMV(8)
M1D_GEMV(10)
M1D_GEMV(12)
// [DS-D101] sm_100+ L2::evict_first cp.async.cg weight loads for routed MoE experts (LUMA_M1D_EF=0 disables).
#define M1D_GEMV_EF(K2)                                                                                                                 \
  extern "C" __global__ void __launch_bounds__(128) m1d_gemv_##K2##_ef(const uint4 *xp, const float *xd, const int *xs, const int *sel, \
                                                                     const ExpSlot *tab, const unsigned char *base, int layer, int E, \
                                                                     int K, int T, int role, int k, int n, int S, float *part) {        \
    pdl_entry();                                                                                                                        \
    if constexpr (K2 <= 6) m1d_gemv_k<K2, true>(xp, xd, xs, sel, tab, base, layer, E, K, T, role, k, n, S, part);                      \
    else m1d_gemv_k_hi<K2, true>(xp, xd, xs, sel, tab, base, layer, E, K, T, role, k, n, S, part);                                     \
  }
M1D_GEMV_EF(3)
M1D_GEMV_EF(4)
M1D_GEMV_EF(5)
M1D_GEMV_EF(6)
M1D_GEMV_EF(8)
M1D_GEMV_EF(10)
M1D_GEMV_EF(12)

// Fused gate + up m1d_gemv: blockIdx.y = 0 (gate) / 1 (up), doubling active CTAs on wide GPUs; bit-exact to two launches.
#define M1D_GEMV_GU(K2)                                                                                                                \
  extern "C" __global__ void __launch_bounds__(128) m1d_gemv_gu_##K2(const uint4 *xpg, const float *xdg, const int *xsg,               \
                                                                     const uint4 *xpu, const float *xdu, const int *xsu,               \
                                                                     const int *sel, const ExpSlot *tab, const unsigned char *base,    \
                                                                     int layer, int E, int K, int T, int k, int n, int S,              \
                                                                     float *pg, float *pu) {                                           \
    pdl_entry();                                                                                                                       \
    const int role = (int)blockIdx.y;                                                                                                  \
    if constexpr (K2 <= 6) m1d_gemv_k<K2>(role ? xpu : xpg, role ? xdu : xdg, role ? xsu : xsg, sel, tab, base, layer, E, K, T, role, k, n, S, \
                                          role ? pu : pg);                                                                              \
    else m1d_gemv_k_hi<K2>(role ? xpu : xpg, role ? xdu : xdg, role ? xsu : xsg, sel, tab, base, layer, E, K, T, role, k, n, S,        \
                           role ? pu : pg);                                                                                             \
  }
M1D_GEMV_GU(3)
M1D_GEMV_GU(4)
M1D_GEMV_GU(5)
M1D_GEMV_GU(6)
M1D_GEMV_GU(8)
M1D_GEMV_GU(10)
M1D_GEMV_GU(12)
#define M1D_GEMV_GU_EF(K2)                                                                                                              \
  extern "C" __global__ void __launch_bounds__(128) m1d_gemv_gu_##K2##_ef(const uint4 *xpg, const float *xdg, const int *xsg,           \
                                                                        const uint4 *xpu, const float *xdu, const int *xsu,           \
                                                                        const int *sel, const ExpSlot *tab, const unsigned char *base,\
                                                                        int layer, int E, int K, int T, int k, int n, int S,          \
                                                                        float *pg, float *pu) {                                       \
    pdl_entry();                                                                                                                        \
    const int role = (int)blockIdx.y;                                                                                                   \
    if constexpr (K2 <= 6) m1d_gemv_k<K2, true>(role ? xpu : xpg, role ? xdu : xdg, role ? xsu : xsg, sel, tab, base, layer, E, K, T, role, k, n, S, \
                                                role ? pu : pg);                                                                        \
    else m1d_gemv_k_hi<K2, true>(role ? xpu : xpg, role ? xdu : xdg, role ? xsu : xsg, sel, tab, base, layer, E, K, T, role, k, n, S,  \
                                 role ? pu : pg);                                                                                       \
  }
M1D_GEMV_GU_EF(3)
M1D_GEMV_GU_EF(4)
M1D_GEMV_GU_EF(5)
M1D_GEMV_GU_EF(6)
M1D_GEMV_GU_EF(8)
M1D_GEMV_GU_EF(10)
M1D_GEMV_GU_EF(12)
// [qwen4-35b] QW_PF_L2: the high-bpw (K2 >= 8) evict-first GEMVs whose pdl_entry follows the first weight copies
// (m1d_gemv_k_hi's PF); bit-identical to m1d_gemv_*_ef / m1d_gemv_gu_*_ef
#define M1D_GEMV_EF_PF(K2)                                                                                                              \
  extern "C" __global__ void __launch_bounds__(128) m1d_gemv_##K2##_ef_pf(const uint4 *xp, const float *xd, const int *xs, const int *sel, \
                                                                        const ExpSlot *tab, const unsigned char *base, int layer, int E, \
                                                                        int K, int T, int role, int k, int n, int S, float *part) {        \
    m1d_gemv_k_hi<K2, true, true>(xp, xd, xs, sel, tab, base, layer, E, K, T, role, k, n, S, part);                                      \
  }
M1D_GEMV_EF_PF(8)
M1D_GEMV_EF_PF(10)
M1D_GEMV_EF_PF(12)
#define M1D_GEMV_GU_EF_PF(K2)                                                                                                           \
  extern "C" __global__ void __launch_bounds__(128) m1d_gemv_gu_##K2##_ef_pf(const uint4 *xpg, const float *xdg, const int *xsg,        \
                                                                           const uint4 *xpu, const float *xdu, const int *xsu,        \
                                                                           const int *sel, const ExpSlot *tab, const unsigned char *base, \
                                                                           int layer, int E, int K, int T, int k, int n, int S,       \
                                                                           float *pg, float *pu) {                                    \
    const int role = (int)blockIdx.y;                                                                                                   \
    m1d_gemv_k_hi<K2, true, true>(role ? xpu : xpg, role ? xdu : xdg, role ? xsu : xsg, sel, tab, base, layer, E, K, T, role, k, n, S,  \
                                  role ? pu : pg);                                                                                      \
  }
M1D_GEMV_GU_EF_PF(8)
M1D_GEMV_GU_EF_PF(10)
M1D_GEMV_GU_EF_PF(12)
// [QW-D58] QW_M1D_HI_OPT: high-bpw (K2 >= 8) m1d_gemv_k_hi with 32-bit funnel-shift extraction + half==1
// __syncwarp() (cuts __syncthreads() in half; bit-identical to the non-_opt kernels).
#define M1D_GEMV_HI_OPT(K2)                                                                                                                 \
  extern "C" __global__ void __launch_bounds__(128) m1d_gemv_##K2##_opt(const uint4 *xp, const float *xd, const int *xs, const int *sel,    \
                                                                        const ExpSlot *tab, const unsigned char *base, int layer, int E,    \
                                                                        int K, int T, int role, int k, int n, int S, float *part) {         \
    pdl_entry();                                                                                                                            \
    m1d_gemv_k_hi<K2, false, false, true>(xp, xd, xs, sel, tab, base, layer, E, K, T, role, k, n, S, part);                                 \
  }                                                                                                                                         \
  extern "C" __global__ void __launch_bounds__(128) m1d_gemv_##K2##_ef_opt(const uint4 *xp, const float *xd, const int *xs, const int *sel, \
                                                                           const ExpSlot *tab, const unsigned char *base, int layer, int E, \
                                                                           int K, int T, int role, int k, int n, int S, float *part) {      \
    pdl_entry();                                                                                                                            \
    m1d_gemv_k_hi<K2, true, false, true>(xp, xd, xs, sel, tab, base, layer, E, K, T, role, k, n, S, part);                                  \
  }                                                                                                                                         \
  extern "C" __global__ void __launch_bounds__(128) m1d_gemv_##K2##_ef_pf_opt(                                                              \
      const uint4 *xp, const float *xd, const int *xs, const int *sel, const ExpSlot *tab, const unsigned char *base, int layer, int E,     \
      int K, int T, int role, int k, int n, int S, float *part) {                                                                           \
    m1d_gemv_k_hi<K2, true, true, true>(xp, xd, xs, sel, tab, base, layer, E, K, T, role, k, n, S, part);                                   \
  }                                                                                                                                         \
  extern "C" __global__ void __launch_bounds__(128) m1d_gemv_gu_##K2##_opt(                                                                 \
      const uint4 *xpg, const float *xdg, const int *xsg, const uint4 *xpu, const float *xdu, const int *xsu, const int *sel,               \
      const ExpSlot *tab, const unsigned char *base, int layer, int E, int K, int T, int k, int n, int S, float *pg, float *pu) {           \
    pdl_entry();                                                                                                                            \
    const int role = (int)blockIdx.y;                                                                                                       \
    m1d_gemv_k_hi<K2, false, false, true>(role ? xpu : xpg, role ? xdu : xdg, role ? xsu : xsg, sel, tab, base, layer, E, K, T, role, k, n, \
                                          S, role ? pu : pg);                                                                               \
  }                                                                                                                                         \
  extern "C" __global__ void __launch_bounds__(128) m1d_gemv_gu_##K2##_ef_opt(                                                              \
      const uint4 *xpg, const float *xdg, const int *xsg, const uint4 *xpu, const float *xdu, const int *xsu, const int *sel,               \
      const ExpSlot *tab, const unsigned char *base, int layer, int E, int K, int T, int k, int n, int S, float *pg, float *pu) {           \
    pdl_entry();                                                                                                                            \
    const int role = (int)blockIdx.y;                                                                                                       \
    m1d_gemv_k_hi<K2, true, false, true>(role ? xpu : xpg, role ? xdu : xdg, role ? xsu : xsg, sel, tab, base, layer, E, K, T, role, k, n,  \
                                         S, role ? pu : pg);                                                                                \
  }                                                                                                                                         \
  extern "C" __global__ void __launch_bounds__(128) m1d_gemv_gu_##K2##_ef_pf_opt(                                                           \
      const uint4 *xpg, const float *xdg, const int *xsg, const uint4 *xpu, const float *xdu, const int *xsu, const int *sel,               \
      const ExpSlot *tab, const unsigned char *base, int layer, int E, int K, int T, int k, int n, int S, float *pg, float *pu) {           \
    const int role = (int)blockIdx.y;                                                                                                       \
    m1d_gemv_k_hi<K2, true, true, true>(role ? xpu : xpg, role ? xdu : xdg, role ? xsu : xsg, sel, tab, base, layer, E, K, T, role, k, n,   \
                                        S, role ? pu : pg);                                                                                 \
  }
M1D_GEMV_HI_OPT(8)
M1D_GEMV_HI_OPT(10)
M1D_GEMV_HI_OPT(12)

// ---------------------------------------------------------------- Fused dual-K EXL3 decode (LUMA_DUAL_K_FUSE)
// One 5-kernel pass over both residency tables (tab0 = primary tab16, tab1 = secondary tab0): halves dual-K launches
// and keeps wide GPUs saturated across both type pairs at once. Bit-identical to two separate run_t16 passes:
// t16d_post_down_p_dual sums tab0 picks in pick order, then tab1 picks in pick order, and writes sum0 + sum1.

extern "C" __global__ void t16d_prep_gu_dual(const float *__restrict__ x, const int *__restrict__ sel,
                                             const ExpSlot *__restrict__ tab0, const ExpSlot *__restrict__ tab1,
                                             const unsigned char *__restrict__ base, int layer, int E, int K, int T, int k, int n,
                                             int k2_0, int k2_1,
                                             uint32_t *__restrict__ xpg, float *__restrict__ xdg, int *__restrict__ xsg,
                                             uint32_t *__restrict__ xpu, float *__restrict__ xdu, int *__restrict__ xsu) {
  pdl_entry();
  const int role = (int)blockIdx.y;
  uint32_t *xp = role ? xpu : xpg;
  float *xd = role ? xdu : xdg;
  int *xs = role ? xsu : xsg;
  const int lane = threadIdx.x & 31, wg = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, groups = k / 256;
  if (wg >= T * K * groups) return;
  const int j = wg / groups, gr = wg % groups;
  const size_t idx = (size_t)layer * E + sel[j];
  const ExpSlot a0 = tab0[idx], a1 = tab1[idx];
  if ((a0.gate == ~0ull) & (a1.gate == ~0ull)) return;
  const bool first = a0.gate != ~0ull;
  const ExpSlot s = first ? a0 : a1;
  const int k2 = first ? k2_0 : k2_1;
  const __half *suh = (const __half *)(t16_mat(s, base, role) + t16_trellis_bytes(k2, k, n));
  const float *xr = x + (size_t)(j / K) * k;
  float v[2][4];
#pragma unroll
  for (int h = 0; h < 2; h++) {
    const int i = 256 * gr + 128 * h + 4 * lane;
#pragma unroll
    for (int q = 0; q < 4; q++) v[h][q] = xr[i + q] * __half2float(suh[i + q]);
    t16_had128_warp(v[h], lane);
  }
  float m = 0.f;
#pragma unroll
  for (int h = 0; h < 2; h++)
#pragma unroll
    for (int q = 0; q < 4; q++) m = fmaxf(m, fabsf(v[h][q]));
  for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
  const float id = m > 0.f ? 127.f / m : 0.f;
  int sum = 0;
#pragma unroll
  for (int h = 0; h < 2; h++) {
    int q[4];
#pragma unroll
    for (int qq = 0; qq < 4; qq++) q[qq] = __float2int_rn(v[h][qq] * id), sum += q[qq];
    const size_t r = (size_t)j * k + 256 * gr + 128 * h + 4 * lane;
    const uint32_t b0 = q[0] & 255, b1 = q[1] & 255, b2 = q[2] & 255, b3 = q[3] & 255;
    xp[r / 2] = b0 | b0 << 8 | b1 << 16 | b1 << 24;
    xp[r / 2 + 1] = b2 | b2 << 8 | b3 << 16 | b3 << 24;
  }
  for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
  if (lane == 0) xd[(size_t)j * groups + gr] = m / 127.f, xs[(size_t)j * groups + gr] = sum;
}

template <bool PF>
__device__ __forceinline__ void t16d_post_gu_prep_dual_body(const float *__restrict__ pg, const float *__restrict__ pu, int S,
                                                            const int *__restrict__ sel, const float *__restrict__ wts,
                                                            const ExpSlot *__restrict__ tab0, const ExpSlot *__restrict__ tab1,
                                                            const unsigned char *__restrict__ base, int layer, int E, int K, int T,
                                                            int k, int n, int kg0, int kd0, int kg1, int kd1, float lim,
                                                            uint32_t *__restrict__ xp, float *__restrict__ xd, int *__restrict__ xs) {
  __shared__ float mh[4];
  __shared__ int sh[4];
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, wb = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, nblk = n / 128, picks = T * K;
  const bool live = wb < picks * nblk;
  const int j = live ? wb / nblk : 0, b = wb % nblk, i = 128 * b + 4 * lane;
  const size_t idx = (size_t)layer * E + sel[j];
  const ExpSlot a0 = tab0[idx], a1 = tab1[idx];
  const bool first = a0.gate != ~0ull, run = live & (first | (a1.gate != ~0ull));
  const ExpSlot s = first ? a0 : a1;
  const int kg = first ? kg0 : kg1, kd = first ? kd0 : kd1;
  float sgv[4] = {0, 0, 0, 0}, suv[4] = {0, 0, 0, 0}, sdv[4] = {0, 0, 0, 0}, wj = 0.f;
  if (run) {
    const size_t svo = t16_trellis_bytes(kg, k, n) + 2 * (size_t)k;
    const __half *svg = (const __half *)(base + s.gate + svo), *svu = (const __half *)(base + s.up + svo);
    const __half *suh = (const __half *)(t16_mat(s, base, 2) + t16_trellis_bytes(kd, n, k));
#pragma unroll
    for (int t = 0; t < 4; t++) sgv[t] = __half2float(svg[i + t]), suv[t] = __half2float(svu[i + t]), sdv[t] = __half2float(suh[i + t]);
    wj = wts[j];
  }
  if constexpr (PF) pdl_entry();
  float v[4] = {0, 0, 0, 0};
  float m = 0.f;
  if (run) {
    float g[4] = {0, 0, 0, 0}, u[4] = {0, 0, 0, 0};
    for (int q = 0; q < S; q++)
#pragma unroll
      for (int t = 0; t < 4; t++) g[t] += pg[((size_t)q * picks + j) * n + i + t], u[t] += pu[((size_t)q * picks + j) * n + i + t];
    t16_had128_warp(g, lane);
    t16_had128_warp(u, lane);
#pragma unroll
    for (int t = 0; t < 4; t++) {
      const float gv = fminf(g[t] * sgv[t], lim), uv = fminf(fmaxf(u[t] * suv[t], -lim), lim);
      const float hv = bf16r(gv / (1.f + expf(-gv)) * uv * wj);
      v[t] = hv * sdv[t];
    }
    t16_had128_warp(v, lane);
#pragma unroll
    for (int q = 0; q < 4; q++) m = fmaxf(m, fabsf(v[q]));
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
  }
  if (lane == 0) mh[w] = m;
  __syncthreads();
  const float mg = fmaxf(mh[w & ~1], mh[w | 1]);
  const float id = mg > 0.f ? 127.f / mg : 0.f;
  int sum = 0;
  if (run) {
    int q[4];
#pragma unroll
    for (int qq = 0; qq < 4; qq++) q[qq] = __float2int_rn(v[qq] * id), sum += q[qq];
    const size_t r = (size_t)j * n + i;
    const uint32_t b0 = q[0] & 255, b1 = q[1] & 255, b2 = q[2] & 255, b3 = q[3] & 255;
    xp[r / 2] = b0 | b0 << 8 | b1 << 16 | b1 << 24;
    xp[r / 2 + 1] = b2 | b2 << 8 | b3 << 16 | b3 << 24;
    for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
  }
  if (lane == 0) sh[w] = sum;
  __syncthreads();
  if (run && lane == 0 && (b & 1) == 0) {
    const int groups = n / 256, gr = b / 2;
    xd[(size_t)j * groups + gr] = mg / 127.f, xs[(size_t)j * groups + gr] = sh[w] + sh[w + 1];
  }
}
extern "C" __global__ void t16d_post_gu_prep_dual(const float *__restrict__ pg, const float *__restrict__ pu, int S,
                                                  const int *__restrict__ sel, const float *__restrict__ wts,
                                                  const ExpSlot *__restrict__ tab0, const ExpSlot *__restrict__ tab1,
                                                  const unsigned char *__restrict__ base, int layer, int E, int K, int T,
                                                  int k, int n, int kg0, int kd0, int kg1, int kd1, float lim,
                                                  uint32_t *__restrict__ xp, float *__restrict__ xd, int *__restrict__ xs) {
  pdl_entry();
  t16d_post_gu_prep_dual_body<false>(pg, pu, S, sel, wts, tab0, tab1, base, layer, E, K, T, k, n, kg0, kd0, kg1, kd1, lim, xp, xd, xs);
}
extern "C" __global__ void t16d_post_gu_prep_dual_pf(const float *__restrict__ pg, const float *__restrict__ pu, int S,
                                                     const int *__restrict__ sel, const float *__restrict__ wts,
                                                     const ExpSlot *__restrict__ tab0, const ExpSlot *__restrict__ tab1,
                                                     const unsigned char *__restrict__ base, int layer, int E, int K, int T,
                                                     int k, int n, int kg0, int kd0, int kg1, int kd1, float lim,
                                                     uint32_t *__restrict__ xp, float *__restrict__ xd, int *__restrict__ xs) {
  t16d_post_gu_prep_dual_body<true>(pg, pu, S, sel, wts, tab0, tab1, base, layer, E, K, T, k, n, kg0, kd0, kg1, kd1, lim, xp, xd, xs);
}

template <bool PF>
__device__ __forceinline__ void t16d_post_down_p_dual_body(const float *__restrict__ pd, int S, const int *__restrict__ sel,
                                                           const ExpSlot *__restrict__ tab0, const ExpSlot *__restrict__ tab1,
                                                           const unsigned char *__restrict__ base, int layer, int E, int K, int T,
                                                           int k, int n, int kd0, int kd1, float *__restrict__ out) {
  __shared__ float vs[16][128];
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nblk = n / 128, picks = T * K;
  const int t = blockIdx.x / nblk, b = blockIdx.x % nblk;
  const size_t svo0 = t16_trellis_bytes(kd0, k, n) + 2 * (size_t)k;
  const size_t svo1 = t16_trellis_bytes(kd1, k, n) + 2 * (size_t)k;
  const size_t idxw = (size_t)layer * E + sel[t * K + (w < K ? w : 0)];
  const bool resw = w < K && (tab0[idxw].gate != ~0ull || tab1[idxw].gate != ~0ull);
  float svk[16];
  uint32_t rmask0 = 0, rmask1 = 0;
  if (threadIdx.x < 128) {
    // the token's picks, then both tables' entries of all of them, then their output scales
    const int i = 128 * b + threadIdx.x;
    size_t id[16];
    const __half *sv[16];
#pragma unroll
    for (int kk = 0; kk < 16; kk++) id[kk] = kk < K ? (size_t)layer * E + sel[t * K + kk] : 0;
#pragma unroll
    for (int kk = 0; kk < 16; kk++) {
      sv[kk] = nullptr;
      if (kk >= K) continue;
      const unsigned long long g0 = tab0[id[kk]].gate, g1 = tab1[id[kk]].gate, d0 = tab0[id[kk]].down, d1 = tab1[id[kk]].down;
      const bool a = g0 != ~0ull, c = !a & (g1 != ~0ull);
      rmask0 |= (uint32_t)a << kk, rmask1 |= (uint32_t)c << kk;
      sv[kk] = a ? (const __half *)(base + d0 + svo0) : c ? (const __half *)(base + d1 + svo1) : nullptr;
    }
#pragma unroll
    for (int kk = 0; kk < 16; kk++) svk[kk] = sv[kk] ? __half2float(sv[kk][i]) : 0.f;
  }
  if constexpr (PF) pdl_entry();
  if (resw) {
    const int j = t * K + w, i = 128 * b + 4 * lane;
    float v[4] = {0, 0, 0, 0};
    for (int q = 0; q < S; q++)
#pragma unroll
      for (int r = 0; r < 4; r++) v[r] += pd[((size_t)q * picks + j) * n + i + r];
    t16_had128_warp(v, lane);
#pragma unroll
    for (int r = 0; r < 4; r++) vs[w][4 * lane + r] = v[r];
  }
  __syncthreads();
  if (threadIdx.x >= 128) return;
  float o0 = 0.f, o1 = 0.f;
#pragma unroll
  for (int kk = 0; kk < 16; kk++) {
    if (kk >= K) break;
    if (rmask0 >> kk & 1u) o0 += vs[kk][threadIdx.x] * svk[kk];
  }
#pragma unroll
  for (int kk = 0; kk < 16; kk++) {
    if (kk >= K) break;
    if (rmask1 >> kk & 1u) o1 += vs[kk][threadIdx.x] * svk[kk];
  }
  out[(size_t)t * n + 128 * b + threadIdx.x] = o0 + o1;
}
extern "C" __global__ void t16d_post_down_p_dual(const float *__restrict__ pd, int S, const int *__restrict__ sel,
                                                 const ExpSlot *__restrict__ tab0, const ExpSlot *__restrict__ tab1,
                                                 const unsigned char *__restrict__ base, int layer, int E, int K, int T,
                                                 int k, int n, int kd0, int kd1, float *__restrict__ out) {
  pdl_entry();
  t16d_post_down_p_dual_body<false>(pd, S, sel, tab0, tab1, base, layer, E, K, T, k, n, kd0, kd1, out);
}
extern "C" __global__ void t16d_post_down_p_dual_pf(const float *__restrict__ pd, int S, const int *__restrict__ sel,
                                                    const ExpSlot *__restrict__ tab0, const ExpSlot *__restrict__ tab1,
                                                    const unsigned char *__restrict__ base, int layer, int E, int K, int T,
                                                    int k, int n, int kd0, int kd1, float *__restrict__ out) {
  t16d_post_down_p_dual_body<true>(pd, S, sel, tab0, tab1, base, layer, E, K, T, k, n, kd0, kd1, out);
}

template <int K2, bool EF>
__device__ __forceinline__ void m1d_gemv_k_slot(const uint4 *__restrict__ xp, const float *__restrict__ xd, const int *__restrict__ xs,
                                                ExpSlot sl, const unsigned char *__restrict__ base, int role, int k, int n, int S,
                                                float *__restrict__ part, uint32_t *sm_raw, uint32_t (*smq)[256],
                                                int j, int s, int nb, int c, int picks, int nbs, int groups) {
  const int lane = threadIdx.x & 31;
  const int g0 = groups * s / S, g1 = groups * (s + 1) / S;
  if (g0 >= g1) {
    part[((size_t)s * picks + j) * n + 16 * nb + c] = 0.f;
    return;
  }
  constexpr int WT = 4 * K2;
  const int s0 = m1_s0(K2, c), sh = s0 & 31, i0 = (s0 >> 5) % WT;
  const int i1 = (i0 + 1) % WT, i2 = (i0 + 2) % WT, i3 = (i0 + 3) % WT;
  const uint32_t step = (uint32_t)nbs * WT;
  const uint32_t *xe = (const uint32_t *)(xp + (size_t)j * (k / 8)) + 128 * g0;
  constexpr int TW = 2 * WT, CH = TW / 4, TH = (K2 == 4 || K2 == 6) ? 8 : 16;
  uint32_t *const buf = sm_raw + ((threadIdx.x >> 5) & 3) * (2 * TH * TW);
  const uint32_t *tw = (const uint32_t *)t16_mat(sl, base, role) + ((size_t)16 * g0 * nbs + (nb & ~1)) * WT;
  constexpr int NQ = TH * CH / 32;
  static_assert(TH * CH % 32 == 0, "chunks per stage must split evenly over the warp");
  uint32_t goff[NQ], soff[NQ];
#pragma unroll
  for (int q = 0; q < NQ; q++) {
    const int c16 = lane + 32 * q, row = c16 / CH, ch = c16 % CH;
    goff[q] = row * step + 4 * ch, soff[q] = 4 * (row * TW + 4 * ch);
  }
  const uint32_t sb0 = (uint32_t)__cvta_generic_to_shared(buf), sbs = 4 * TH * TW;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  uint64_t l2pol = 0ull;
  if constexpr (EF) {
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(l2pol));
  }
#endif
  constexpr int SUB = 16 / TH;
  const int h0 = SUB * g0, h1 = SUB * g1;
  auto issue = [&](int hg, int bi) {
    const uint32_t *src = tw + (size_t)(hg - h0) * TH * step;
    const uint32_t db = sb0 + bi * sbs;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    if constexpr (EF) {
#pragma unroll
      for (int q = 0; q < NQ; q++) asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;" ::"r"(db + soff[q]), "l"(src + goff[q]), "l"(l2pol));
    } else
#endif
    {
#pragma unroll
      for (int q = 0; q < NQ; q++) asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(db + soff[q]), "l"(src + goff[q]));
    }
    asm volatile("cp.async.commit_group;");
  };
  issue(h0, 0);
  const int lo = (lane / 16) * WT, tid = threadIdx.x & 127;
  uint32_t xw = __ldg(xe + tid);
  float f = 0.f;
  int ac[4] = {0, 0, 0, 0};
  for (int hg = h0, bi = 0; hg < h1; hg++, bi ^= 1) {
    if (hg + 1 < h1) issue(hg + 1, bi ^ 1);
    else asm volatile("cp.async.commit_group;");
    const int gr = SUB == 2 ? (hg >> 1) : hg;
    const int half = SUB == 2 ? (hg & 1) : 0;
    const int qbi = gr & 1;
    if (half == 0) {
      *(uint2 *)&smq[qbi][2 * tid] = make_uint2(__byte_perm(xw, 0, 0x0000), __byte_perm(xw, 0, 0x2222));
      if (gr + 1 < g1) xw = __ldg(xe + 128 * (gr + 1 - g0) + tid);
      ac[0] = ac[1] = ac[2] = ac[3] = 0;
    }
    asm volatile("cp.async.wait_group 1;" ::: "memory");
    if (half == 0) __syncthreads();
    else __syncwarp();
#pragma unroll 4
    for (int t = 0; t < TH; t++) {
      const uint32_t *w = &buf[bi * (TH * TW) + t * TW + lo];
      uint32_t qw[16];
      const uint4 *q4 = (const uint4 *)&smq[qbi][16 * (half * TH + t)];
#pragma unroll
      for (int h = 0; h < 4; h++) {
        const uint4 v = q4[h];
        qw[4 * h] = v.x, qw[4 * h + 1] = v.y, qw[4 * h + 2] = v.z, qw[4 * h + 3] = v.w;
      }
      constexpr bool w3 = m1_rel(K2, 3, 3) > 64, w4 = m1_rel(K2, 3, 3) > 96;
      const uint32_t a0 = w[i0], a1 = w[i1], a2 = w[i2], a3 = w3 ? w[i3] : 0u;
      const uint32_t u[4] = {__funnelshift_l(a1, a0, sh), __funnelshift_l(a2, a1, sh), w3 ? __funnelshift_l(a3, a2, sh) : 0u,
                             w4 ? a3 << sh : 0u};
      if (K2 == 4) {
#pragma unroll
        for (int i = 0; i < 4; i++) {
          const uint32_t y0 = i ? __funnelshift_l(u[1], u[0], 2 * i) : u[0], y1 = i ? __funnelshift_l(u[2], u[1], 2 * i) : u[1];
          const uint32_t st[4] = {y0 >> 16, y0 & 0xFFFFu, y1 >> 16, y1 & 0xFFFFu};
#pragma unroll
          for (int g = 0; g < 4; g++) ac[i] = t16_dp4a(st[g] * 0x83DCD12Du, (int)qw[2 * g + (i & 1) + 8 * (i >> 1)], ac[i]);
        }
      } else {
#pragma unroll
        for (int g = 0; g < 4; g++)
#pragma unroll
          for (int i = 0; i < 4; i++) ac[i] = t16_dp4a(m1_at(u, m1_rel(K2, g, i)) * 0x83DCD12Du, (int)qw[2 * g + (i & 1) + 8 * (i >> 1)], ac[i]);
      }
    }
    if (half == SUB - 1) {
      const int sg = __ldg(xs + (size_t)j * groups + gr);
      const int iw = (ac[0] + ac[1]) + (ac[2] + ac[3]) - 510 * sg;
      f = __fmaf_rn(__ldg(xd + (size_t)j * groups + gr), __fmaf_rn(887.f / 131072.f, (float)iw, -__fmul_rn(238.f / 131072.f, (float)sg)), f);
    }
    __syncwarp();
  }
  part[((size_t)s * picks + j) * n + 16 * nb + c] = f;
}

template <int A, int B, bool EF>
__device__ __forceinline__ void m1d_gemv_dual_body(const uint4 *__restrict__ xp, const float *__restrict__ xd, const int *__restrict__ xs,
                                                   const int *__restrict__ sel, const ExpSlot *__restrict__ tabA, const ExpSlot *__restrict__ tabB,
                                                   const unsigned char *__restrict__ base, int layer, int E, int K, int T, int role,
                                                   int k, int n, int S, float *__restrict__ part) {
  const int lane = threadIdx.x & 31, warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int nbs = n / 16, groups = k / 256, pairs = nbs / 2, picks = T * K;
  if (warp >= picks * pairs * S) return;
  const int s = warp / (picks * pairs), r = warp % (picks * pairs), j = r / pairs, nb = 2 * (r % pairs) + lane / 16, c = lane % 16;
  constexpr int SM_A = ((A == 4 || A == 6) ? 8 : 16) * (2 * 4 * A);
  constexpr int SM_B = ((B == 4 || B == 6) ? 8 : 16) * (2 * 4 * B);
  constexpr int SM_W = SM_A > SM_B ? SM_A : SM_B;
  __shared__ __align__(16) uint32_t sm_raw[4 * 2 * SM_W];
  __shared__ __align__(16) uint32_t smq[2][256];
  const size_t idx = (size_t)layer * E + sel[j];
  if constexpr (A == B) {
    const ExpSlot slA = tabA[idx], slB = tabB[idx];
    const ExpSlot sl = slA.gate != ~0ull ? slA : slB;
    if (sl.gate != ~0ull) m1d_gemv_k_slot<A, EF>(xp, xd, xs, sl, base, role, k, n, S, part, sm_raw, smq, j, s, nb, c, picks, nbs, groups);
  } else {
    const ExpSlot slA = tabA[idx], slB = tabB[idx];
    if ((slA.gate == ~0ull) & (slB.gate == ~0ull)) return;
    if (slA.gate != ~0ull) {
      m1d_gemv_k_slot<A, EF>(xp, xd, xs, slA, base, role, k, n, S, part, sm_raw, smq, j, s, nb, c, picks, nbs, groups);
      return;
    }
    m1d_gemv_k_slot<B, EF>(xp, xd, xs, slB, base, role, k, n, S, part, sm_raw, smq, j, s, nb, c, picks, nbs, groups);
  }
}

#define M1D_GEMV_DUAL(A, B)                                                                                                                       \
  extern "C" __global__ void __launch_bounds__(128) m1d_gemv_dual_##A##_##B(                                                                      \
      const uint4 *xp, const float *xd, const int *xs, const int *sel, const ExpSlot *tabA, const ExpSlot *tabB, const unsigned char *base,       \
      int layer, int E, int K, int T, int role, int k, int n, int S, float *part) {                                                               \
    pdl_entry();                                                                                                                                  \
    m1d_gemv_dual_body<A, B, false>(xp, xd, xs, sel, tabA, tabB, base, layer, E, K, T, role, k, n, S, part);                                      \
  }                                                                                                                                               \
  extern "C" __global__ void __launch_bounds__(128) m1d_gemv_dual_##A##_##B##_ef(                                                                 \
      const uint4 *xp, const float *xd, const int *xs, const int *sel, const ExpSlot *tabA, const ExpSlot *tabB, const unsigned char *base,       \
      int layer, int E, int K, int T, int role, int k, int n, int S, float *part) {                                                               \
    pdl_entry();                                                                                                                                  \
    m1d_gemv_dual_body<A, B, true>(xp, xd, xs, sel, tabA, tabB, base, layer, E, K, T, role, k, n, S, part);                                       \
  }                                                                                                                                               \
  extern "C" __global__ void __launch_bounds__(128) m1d_gemv_gu_dual_##A##_##B(                                                                   \
      const uint4 *xpg, const float *xdg, const int *xsg, const uint4 *xpu, const float *xdu, const int *xsu, const int *sel,                     \
      const ExpSlot *tabA, const ExpSlot *tabB, const unsigned char *base, int layer, int E, int K, int T, int k, int n, int S,                   \
      float *pg, float *pu) {                                                                                                                     \
    pdl_entry();                                                                                                                                  \
    const int role = (int)blockIdx.y;                                                                                                             \
    m1d_gemv_dual_body<A, B, false>(role ? xpu : xpg, role ? xdu : xdg, role ? xsu : xsg, sel, tabA, tabB, base, layer, E, K, T, role, k, n, S,   \
                                    role ? pu : pg);                                                                                              \
  }                                                                                                                                               \
  extern "C" __global__ void __launch_bounds__(128) m1d_gemv_gu_dual_##A##_##B##_ef(                                                              \
      const uint4 *xpg, const float *xdg, const int *xsg, const uint4 *xpu, const float *xdu, const int *xsu, const int *sel,                     \
      const ExpSlot *tabA, const ExpSlot *tabB, const unsigned char *base, int layer, int E, int K, int T, int k, int n, int S,                   \
      float *pg, float *pu) {                                                                                                                     \
    pdl_entry();                                                                                                                                  \
    const int role = (int)blockIdx.y;                                                                                                             \
    m1d_gemv_dual_body<A, B, true>(role ? xpu : xpg, role ? xdu : xdg, role ? xsu : xsg, sel, tabA, tabB, base, layer, E, K, T, role, k, n, S,    \
                                   role ? pu : pg);                                                                                               \
  }
M1D_GEMV_DUAL(3, 3)
M1D_GEMV_DUAL(3, 4)
M1D_GEMV_DUAL(3, 5)
M1D_GEMV_DUAL(3, 6)
M1D_GEMV_DUAL(4, 4)
M1D_GEMV_DUAL(4, 5)
M1D_GEMV_DUAL(4, 6)
M1D_GEMV_DUAL(5, 5)
M1D_GEMV_DUAL(5, 6)
M1D_GEMV_DUAL(6, 6)

// ---------------------------------------------------------------- GPU lane (LUMA_LANE, decode)
// GPU0 computes the gate / up raw outputs of the last blocks of h of one of the CPU's experts (its last, in the CPU's
// order), reading the expert from the pinned arena zero-copy, with the CPU kernel's bits: the CPU worker publishes the
// plan (handoff.rs LANE_PLAN), finishes those blocks (Hadamard, svh, SwiGLU, bf16, the down's prep) and adds the
// expert in its place, so the layer's sums are the CPU-only path's. Plan in mapped memory: u32 seq, nblk (0 = none),
// b0, k2 gate, k2 up, pad, u64 gate, u64 up (device addresses of the two matrices in the arena's mapping).

// one thread: wait for the plan of this layer (seq), copy it into device memory for the lane's kernels. A later layer's
// plan (or one replaced while it was copied) means this layer had none (the CPU only goes on without its lane when the
// plan said nblk 0): the lane's kernels then do nothing, so a late wait can never miss its seq and spin
extern "C" __global__ void lane_wait(const uint8_t *plan, uint32_t seq, uint32_t *dplan) {
  pdl_entry();
  const volatile uint32_t *p = (const volatile uint32_t *)plan;
  uint32_t s;
  while ((int)((s = p[0]) - seq) < 0) __nanosleep(100);
  __threadfence_system();
#pragma unroll
  for (int i = 0; i < 10; i++) dplan[i] = p[i];
  __threadfence_system();
  if (s != seq || p[0] != seq) dplan[1] = 0;
}

// [CPU-3b/3c] LUMA_LANE_DPLAN (+ LUMA_LANE_SPAN2): compute GPU0's lane dplan directly on device from sel[0..K], the
// live GPU0 residency tables (tab, tab16), and the static arena address table atab[L*E][3] = {gate_dev, up_dev, kg | (ku << 32)}.
// Slot 0 at dplan[0..16] covers the last CPU expert (up to nb blocks); Slot 1 at dplan[16..32] covers the second-to-last
// CPU expert when blocks > nb and Slot 0 took all nb blocks. Produces the exact same plan as handoff.rs with zero PCIe RTT.
extern "C" __global__ void lane_plan_gpu(const int *sel, const ExpSlot *tab, const ExpSlot *tab16,
                                         const unsigned long long *atab, const uint32_t *blocks_tab,
                                         const uint32_t *g1_mask, int layer, int E, int K, int nb, uint32_t *dplan) {
  pdl_entry();
  int n_cpu = 0, prev_e = -1, last_e = -1;
  for (int j = 0; j < K; j++) {
    const int e = sel[j];
    const size_t idx = (size_t)layer * E + e;
    const bool on_g1_tail = g1_mask && ((g1_mask[idx >> 5] >> (idx & 31)) & 1u);
    const bool on_gpu = (tab && tab[idx].gate != ~0ull) || (tab16 && tab16[idx].gate != ~0ull) || (atab[idx * 3 + 2] == 1ull) || on_g1_tail;
    if (!on_gpu) {
      n_cpu++;
      prev_e = last_e;
      last_e = e;
    }
  }
  const uint32_t blocks = blocks_tab[n_cpu < 7 ? n_cpu : 7];
  uint32_t nblk0 = 0, nblk1 = 0;
  if (blocks > 0 && last_e >= 0) {
    const size_t aidx = ((size_t)layer * E + last_e) * 3;
    const unsigned long long gdev = atab[aidx], udev = atab[aidx + 1], kk = atab[aidx + 2];
    if (gdev != 0ull) {
      nblk0 = blocks < (uint32_t)nb ? blocks : (uint32_t)nb;
      dplan[2] = (uint32_t)(nb - (int)nblk0);
      dplan[3] = (uint32_t)(kk & 0xFFFFFFFFull);
      dplan[4] = (uint32_t)(kk >> 32);
      ((unsigned long long *)(dplan + 6))[0] = gdev;
      ((unsigned long long *)(dplan + 6))[1] = udev;
      if (blocks > (uint32_t)nb && nblk0 == (uint32_t)nb && prev_e >= 0) {
        const size_t aidx1 = ((size_t)layer * E + prev_e) * 3;
        const unsigned long long gdev1 = atab[aidx1], udev1 = atab[aidx1 + 1], kk1 = atab[aidx1 + 2];
        if (gdev1 != 0ull) {
          const uint32_t rem = blocks - (uint32_t)nb;
          nblk1 = rem < (uint32_t)nb ? rem : (uint32_t)nb;
          dplan[16 + 2] = (uint32_t)(nb - (int)nblk1);
          dplan[16 + 3] = (uint32_t)(kk1 & 0xFFFFFFFFull);
          dplan[16 + 4] = (uint32_t)(kk1 >> 32);
          ((unsigned long long *)(dplan + 16 + 6))[0] = gdev1;
          ((unsigned long long *)(dplan + 16 + 6))[1] = udev1;
        }
      }
    }
  }
  dplan[1] = nblk0;
  dplan[16 + 1] = nblk1;
}

// lane_plan_gpu for a several-token pass's picks sel [T][K]: no lane where two tokens share a CPU expert (its forward
// then serves both at once); else the last two of the CPU's order (handoff.rs merge_pick: the last token's experts
// first, token 0's last, each in rank order), the token each belongs to in dplan[5] / dplan[21] for lane_prep_rows.
// One warp, a pick a lane in that order.
extern "C" __global__ void lane_plan_rows(const int *sel, const ExpSlot *tab, const ExpSlot *tab16,
                                          const unsigned long long *atab, const uint32_t *blocks_tab,
                                          const uint32_t *g1_mask, int layer, int E, int K, int nb, uint32_t *dplan, int T) {
  pdl_entry();
  const int lane = threadIdx.x, t = T - 1 - lane / K;
  const int e = t >= 0 ? sel[t * K + lane % K] : -1;
  bool cpu = false;
  if (e >= 0) {
    const size_t idx = (size_t)layer * E + e;
    const bool on_g1_tail = g1_mask && ((g1_mask[idx >> 5] >> (idx & 31)) & 1u);
    cpu = !(tab && tab[idx].gate != ~0ull) && !(tab16 && tab16[idx].gate != ~0ull) && atab[idx * 3 + 2] != 1ull && !on_g1_tail;
  }
  const unsigned mask = __ballot_sync(0xffffffffu, cpu);
  const unsigned same = __match_any_sync(0xffffffffu, e);
  const unsigned repeated = __ballot_sync(0xffffffffu, cpu && __popc(same) > 1);
  const int n = __popc(mask), last = 31 - __clz(mask | 1u);
  const int prev = 31 - __clz((mask & ~(1u << last)) | 1u);
  const int e0 = __shfl_sync(0xffffffffu, e, last), e1 = __shfl_sync(0xffffffffu, e, prev);
  if (lane != 0) return;
  const uint32_t blocks = repeated || n == 0 ? 0 : blocks_tab[n < 7 ? n : 7];
  uint32_t took[2] = {0, 0};
  for (int s = 0; s < 2 && s < n; s++) {
    // the second expert only once the first is GPU0's whole
    const uint32_t want = s == 0 ? (blocks < (uint32_t)nb ? blocks : (uint32_t)nb) : (blocks > (uint32_t)nb ? blocks - (uint32_t)nb : 0);
    const unsigned long long *a = atab + ((size_t)layer * E + (s ? e1 : e0)) * 3;
    if (want == 0 || a[0] == 0ull) break;
    uint32_t *dp = dplan + 16 * s;
    took[s] = want < (uint32_t)nb ? want : (uint32_t)nb;
    dp[2] = (uint32_t)nb - took[s];
    dp[3] = (uint32_t)(a[2] & 0xFFFFFFFFull);
    dp[4] = (uint32_t)(a[2] >> 32);
    dp[5] = (uint32_t)(T - 1 - (s ? prev : last) / K);
    ((unsigned long long *)(dp + 6))[0] = a[0];
    ((unsigned long long *)(dp + 6))[1] = a[1];
  }
  dplan[1] = took[0];
  dplan[16 + 1] = took[1];
}

// x * suh (one rounded product), Hadamard per 128, int8 (amax / 127, ties to even): t16k::prep_group's bits. One warp
// per (matrix, 256-group): xp [2][k / 2] pair words, xd / xs [2][k / 256]. Grid (k / 256 * 2 / 4), block 128.
extern "C" __global__ void lane_prep(const uint32_t *dplan, const float *__restrict__ x, int k, int n, uint32_t *__restrict__ xp,
                                     float *__restrict__ xd, int *__restrict__ xs) {
  pdl_entry();
  if (dplan[1] == 0) return;
  const int lane = threadIdx.x & 31, wg = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, groups = k / 256;
  if (wg >= 2 * groups) return;
  const int m = wg / groups, gr = wg % groups, k2 = (int)dplan[3 + m];
  const unsigned char *mat = (const unsigned char *)(((const unsigned long long *)(dplan + 6))[m]);
  const __half *suh = (const __half *)(mat + t16_trellis_bytes(k2, k, n));
  float v[2][4];
#pragma unroll
  for (int h = 0; h < 2; h++) {
    const int i = 256 * gr + 128 * h + 4 * lane;
#pragma unroll
    for (int q = 0; q < 4; q++) v[h][q] = __fmul_rn(x[i + q], __half2float(suh[i + q]));
    t16_had128_warp(v[h], lane);
  }
  float mx = 0.f;
#pragma unroll
  for (int h = 0; h < 2; h++)
#pragma unroll
    for (int q = 0; q < 4; q++) mx = fmaxf(mx, fabsf(v[h][q]));
  for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
  const float id = mx > 0.f ? __fdiv_rn(127.f, mx) : 0.f;
  int sum = 0;
#pragma unroll
  for (int h = 0; h < 2; h++) {
    int q[4];
#pragma unroll
    for (int qq = 0; qq < 4; qq++) q[qq] = __float2int_rn(__fmul_rn(v[h][qq], id)), sum += q[qq];
    const size_t r = (size_t)m * k + 256 * gr + 128 * h + 4 * lane;
    const uint32_t b0 = q[0] & 255, b1 = q[1] & 255, b2 = q[2] & 255, b3 = q[3] & 255;
    xp[r / 2] = b0 | b0 << 8 | b1 << 16 | b1 << 24;
    xp[r / 2 + 1] = b2 | b2 << 8 | b3 << 16 | b3 << 24;
  }
  for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
  if (lane == 0) xd[m * groups + gr] = __fdiv_rn(mx, 127.f), xs[m * groups + gr] = sum;
}

// raw outputs of tile columns nb0 + 2 pair + (lane / 16) of one matrix: m1d_gemv_k's windows, dp4a chains and
// epilogue with one split (every group in one chain, as the CPU kernel), the tiles read from the arena's stored layout
// (tile (kb, nb) at nb * k / 16 + kb, bytes in stream order: each word byte-swapped into the order m1d decodes)
template <int K2>
__device__ __forceinline__ void lane_gemv_k(const unsigned char *__restrict__ w, const uint32_t *__restrict__ xpw, const float *__restrict__ xd,
                                            const int *__restrict__ xs, int k, int nb0, int pair, float *__restrict__ out, uint32_t *buf, uint32_t *smq) {
  const int lane = threadIdx.x & 31, groups = k / 256, kt = k / 16, tid = threadIdx.x & 127;
  const int c = lane % 16;
  constexpr int WT = 4 * K2, TW = 2 * WT;
  const int s0 = m1_s0(K2, c), sh = s0 & 31, i0 = (s0 >> 5) % WT;
  const int i1 = (i0 + 1) % WT, i2 = (i0 + 2) % WT, i3 = (i0 + 3) % WT;
  const int lo = (lane / 16) * WT;
  const uint4 *col[2] = {(const uint4 *)(w + (size_t)(nb0 + 2 * pair) * kt * 16 * K2), (const uint4 *)(w + (size_t)(nb0 + 2 * pair + 1) * kt * 16 * K2)};
  float f = 0.f;
  for (int gr = 0; gr < groups; gr++) {
    __syncthreads();  // the previous group's tiles and quads are read
    {
      const uint32_t xw = xpw[128 * gr + tid];
      *(uint2 *)&smq[2 * tid] = make_uint2(__byte_perm(xw, 0, 0x0000), __byte_perm(xw, 0, 0x2222));
    }
    // this warp's two columns' 16 tiles of the group: 16 WT contiguous words per column
    for (int i = lane; i < 8 * WT; i += 32) {
      const int cl = i / (4 * WT), q = i % (4 * WT);
      const uint4 v = col[cl][(size_t)gr * 4 * WT + q];
      const uint32_t ws[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const int wi = 4 * q + j;
        buf[(wi / WT) * TW + cl * WT + wi % WT] = __byte_perm(ws[j], 0, 0x0123);
      }
    }
    __syncthreads();
    int ac[4] = {0, 0, 0, 0};
#pragma unroll 4
    for (int t = 0; t < 16; t++) {
      const uint32_t *wv = &buf[t * TW + lo];
      uint32_t qw[16];
      const uint4 *q4 = (const uint4 *)&smq[16 * t];
#pragma unroll
      for (int h = 0; h < 4; h++) {
        const uint4 v = q4[h];
        qw[4 * h] = v.x, qw[4 * h + 1] = v.y, qw[4 * h + 2] = v.z, qw[4 * h + 3] = v.w;
      }
      constexpr bool w3 = m1_rel(K2, 3, 3) > 64, w4 = m1_rel(K2, 3, 3) > 96;
      const uint32_t a0 = wv[i0], a1 = wv[i1], a2 = wv[i2], a3 = w3 ? wv[i3] : 0u;
      const uint32_t u[4] = {__funnelshift_l(a1, a0, sh), __funnelshift_l(a2, a1, sh), w3 ? __funnelshift_l(a3, a2, sh) : 0u, w4 ? a3 << sh : 0u};
      if (K2 == 4) {
#pragma unroll
        for (int i = 0; i < 4; i++) {
          const uint32_t y0 = i ? __funnelshift_l(u[1], u[0], 2 * i) : u[0], y1 = i ? __funnelshift_l(u[2], u[1], 2 * i) : u[1];
          const uint32_t st[4] = {y0 >> 16, y0 & 0xFFFFu, y1 >> 16, y1 & 0xFFFFu};
#pragma unroll
          for (int g = 0; g < 4; g++) ac[i] = t16_dp4a(st[g] * 0x83DCD12Du, (int)qw[2 * g + (i & 1) + 8 * (i >> 1)], ac[i]);
        }
      } else {
#pragma unroll
        for (int g = 0; g < 4; g++)
#pragma unroll
          for (int i = 0; i < 4; i++) ac[i] = t16_dp4a(m1_at(u, m1_rel(K2, g, i)) * 0x83DCD12Du, (int)qw[2 * g + (i & 1) + 8 * (i >> 1)], ac[i]);
      }
    }
    const int sg = xs[gr];
    const int iw = (ac[0] + ac[1]) + (ac[2] + ac[3]) - 510 * sg;
    f = __fmaf_rn(xd[gr], __fmaf_rn(887.f / 131072.f, (float)iw, -__fmul_rn(238.f / 131072.f, (float)sg)), f);
  }
  out[16 * (2 * pair + lane / 16) + c] = f;
}

// grid (2 nblk, 2): blockIdx.y the matrix (gate, up), 4 tile-column pairs per block (8 nblk pairs per matrix); out
// [2][256 nblk] raw outputs of columns 256 b0 .. 256 (b0 + nblk) (host memory: the CPU worker reads them)
extern "C" __global__ void __launch_bounds__(128) lane_gemv(const uint32_t *dplan, const uint32_t *__restrict__ xp, const float *__restrict__ xd,
                                                            const int *__restrict__ xs, int k, float *__restrict__ out) {
  pdl_entry();
  const int nblk = (int)dplan[1];
  if (nblk == 0 || (int)blockIdx.x >= 2 * nblk) return;
  __shared__ __align__(16) uint32_t sm[4][16 * 2 * 4 * 6];
  __shared__ __align__(16) uint32_t smq[256];
  const int m = blockIdx.y, k2 = (int)dplan[3 + m], nb0 = 16 * (int)dplan[2], pair = 4 * blockIdx.x + (threadIdx.x >> 5);
  const unsigned char *w = (const unsigned char *)(((const unsigned long long *)(dplan + 6))[m]);
  const uint32_t *xpw = xp + (size_t)m * k / 2;
  float *o = out + (size_t)m * 256 * nblk;
  uint32_t *buf = sm[threadIdx.x >> 5];
  switch (k2) {
    case 3: lane_gemv_k<3>(w, xpw, xd + m * (k / 256), xs + m * (k / 256), k, nb0, pair, o, buf, smq); break;
    case 4: lane_gemv_k<4>(w, xpw, xd + m * (k / 256), xs + m * (k / 256), k, nb0, pair, o, buf, smq); break;
    case 5: lane_gemv_k<5>(w, xpw, xd + m * (k / 256), xs + m * (k / 256), k, nb0, pair, o, buf, smq); break;
    default: lane_gemv_k<6>(w, xpw, xd + m * (k / 256), xs + m * (k / 256), k, nb0, pair, o, buf, smq); break;
  }
}

// [CPU-3a] lane_gemv_opt: 1 warp/block (grid (8 nblk, 2), block 32 -> 4x more CTAs across SMs, zero __syncthreads())
// with register-prefetched PCIe reads overlapping group gr + 1 loads behind group gr compute. Bit-exact to lane_gemv
// (LUMA_LANE_GEMV_OPT=0 dispatches legacy lane_gemv).
template <int K2>
__device__ __forceinline__ void lane_gemv_opt_k(const unsigned char *__restrict__ w, const uint32_t *__restrict__ xpw,
                                                const float *__restrict__ xd, const int *__restrict__ xs, int k,
                                                int nb0, int pair, float *__restrict__ out, uint32_t *buf,
                                                uint32_t *smq) {
  const int lane = threadIdx.x & 31, groups = k / 256, kt = k / 16;
  const int c = lane % 16;
  constexpr int WT = 4 * K2, TW = 2 * WT;
  const int s0 = m1_s0(K2, c), sh = s0 & 31, i0 = (s0 >> 5) % WT;
  const int i1 = (i0 + 1) % WT, i2 = (i0 + 2) % WT, i3 = (i0 + 3) % WT;
  const int lo = (lane / 16) * WT;
  const uint4 *col[2] = {(const uint4 *)(w + (size_t)(nb0 + 2 * pair) * kt * 16 * K2),
                         (const uint4 *)(w + (size_t)(nb0 + 2 * pair + 1) * kt * 16 * K2)};
  uint4 nxt[K2];
#pragma unroll
  for (int s = 0; s < K2; s++) {
    const int i = lane + 32 * s;
    const int cl = i / (4 * WT), q = i % (4 * WT);
    nxt[s] = col[cl][q];
  }
#pragma unroll
  for (int s = 0; s < 4; s++) {
    const int idx = lane + 32 * s;
    const uint32_t xw = xpw[idx];
    *(uint2 *)&smq[2 * idx] = make_uint2(__byte_perm(xw, 0, 0x0000), __byte_perm(xw, 0, 0x2222));
  }
  float f = 0.f;
  for (int gr = 0; gr < groups; gr++) {
#pragma unroll
    for (int s = 0; s < K2; s++) {
      const int i = lane + 32 * s;
      const int cl = i / (4 * WT), q = i % (4 * WT);
      const uint32_t ws[4] = {nxt[s].x, nxt[s].y, nxt[s].z, nxt[s].w};
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const int wi = 4 * q + j;
        buf[(wi / WT) * TW + cl * WT + wi % WT] = __byte_perm(ws[j], 0, 0x0123);
      }
    }
    __syncwarp();
    if (gr + 1 < groups) {
#pragma unroll
      for (int s = 0; s < K2; s++) {
        const int i = lane + 32 * s;
        const int cl = i / (4 * WT), q = i % (4 * WT);
        nxt[s] = col[cl][(size_t)(gr + 1) * 4 * WT + q];
      }
    }
    int ac[4] = {0, 0, 0, 0};
#pragma unroll 4
    for (int t = 0; t < 16; t++) {
      const uint32_t *wv = &buf[t * TW + lo];
      uint32_t qw[16];
      const uint4 *q4 = (const uint4 *)&smq[16 * t];
#pragma unroll
      for (int h = 0; h < 4; h++) {
        const uint4 v = q4[h];
        qw[4 * h] = v.x, qw[4 * h + 1] = v.y, qw[4 * h + 2] = v.z, qw[4 * h + 3] = v.w;
      }
      constexpr bool w3 = m1_rel(K2, 3, 3) > 64, w4 = m1_rel(K2, 3, 3) > 96;
      const uint32_t a0 = wv[i0], a1 = wv[i1], a2 = wv[i2], a3 = w3 ? wv[i3] : 0u;
      const uint32_t u[4] = {__funnelshift_l(a1, a0, sh), __funnelshift_l(a2, a1, sh),
                             w3 ? __funnelshift_l(a3, a2, sh) : 0u, w4 ? a3 << sh : 0u};
      if (K2 == 4) {
#pragma unroll
        for (int i = 0; i < 4; i++) {
          const uint32_t y0 = i ? __funnelshift_l(u[1], u[0], 2 * i) : u[0];
          const uint32_t y1 = i ? __funnelshift_l(u[2], u[1], 2 * i) : u[1];
          const uint32_t st[4] = {y0 >> 16, y0 & 0xFFFFu, y1 >> 16, y1 & 0xFFFFu};
#pragma unroll
          for (int g = 0; g < 4; g++)
            ac[i] = t16_dp4a(st[g] * 0x83DCD12Du, (int)qw[2 * g + (i & 1) + 8 * (i >> 1)], ac[i]);
        }
      } else {
#pragma unroll
        for (int g = 0; g < 4; g++)
#pragma unroll
          for (int i = 0; i < 4; i++)
            ac[i] = t16_dp4a(m1_at(u, m1_rel(K2, g, i)) * 0x83DCD12Du, (int)qw[2 * g + (i & 1) + 8 * (i >> 1)], ac[i]);
      }
    }
    const int sg = xs[gr];
    const int iw = (ac[0] + ac[1]) + (ac[2] + ac[3]) - 510 * sg;
    f = __fmaf_rn(xd[gr], __fmaf_rn(887.f / 131072.f, (float)iw, -__fmul_rn(238.f / 131072.f, (float)sg)), f);
    if (gr + 1 < groups) {
      __syncwarp();
#pragma unroll
      for (int s = 0; s < 4; s++) {
        const int idx = lane + 32 * s;
        const uint32_t xw = xpw[128 * (gr + 1) + idx];
        *(uint2 *)&smq[2 * idx] = make_uint2(__byte_perm(xw, 0, 0x0000), __byte_perm(xw, 0, 0x2222));
      }
    }
  }
  out[16 * (2 * pair + lane / 16) + c] = f;
}

extern "C" __global__ void __launch_bounds__(32) lane_gemv_opt(const uint32_t *dplan, const uint32_t *__restrict__ xp,
                                                               const float *__restrict__ xd,
                                                               const int *__restrict__ xs, int k, float *__restrict__ out) {
  pdl_entry();
  const int nblk = (int)dplan[1];
  if (nblk == 0 || (int)blockIdx.x >= 8 * nblk) return;
  __shared__ __align__(16) uint32_t sm[16 * 2 * 4 * 6];
  __shared__ __align__(16) uint32_t smq[256];
  const int m = blockIdx.y, k2 = (int)dplan[3 + m], nb0 = 16 * (int)dplan[2], pair = blockIdx.x;
  const unsigned char *w = (const unsigned char *)(((const unsigned long long *)(dplan + 6))[m]);
  const uint32_t *xpw = xp + (size_t)m * k / 2;
  float *o = out + (size_t)m * 256 * nblk;
  switch (k2) {
    case 3: lane_gemv_opt_k<3>(w, xpw, xd + m * (k / 256), xs + m * (k / 256), k, nb0, pair, o, sm, smq); break;
    case 4: lane_gemv_opt_k<4>(w, xpw, xd + m * (k / 256), xs + m * (k / 256), k, nb0, pair, o, sm, smq); break;
    case 5: lane_gemv_opt_k<5>(w, xpw, xd + m * (k / 256), xs + m * (k / 256), k, nb0, pair, o, sm, smq); break;
    default: lane_gemv_opt_k<6>(w, xpw, xd + m * (k / 256), xs + m * (k / 256), k, nb0, pair, o, sm, smq); break;
  }
}

// [CPU-3c] LUMA_LANE_SPAN2: 2-expert lane_prep (grid ((2*groups).div_ceil(4), 2, 1), block 128) and
// lane_gemv (grid (8*nb, 2, 2), block 32). Slot s = 0 at dplan[0..16] writes out[0..], slot s = 1 at
// dplan[16..32] writes out[2*256*nb..]. Bit-exact to CPU t16k::prep_group + m1k::gemv.
__device__ __forceinline__ void lane_prep_span2_body(const uint32_t *dplan, const float *__restrict__ x, int k, int n,
                                                     uint32_t *__restrict__ xp, float *__restrict__ xd, int *__restrict__ xs, bool rows) {
  const int s = blockIdx.y;
  const uint32_t *dp = dplan + 16 * s;
  if (dp[1] == 0) return;
  if (rows) x += (size_t)dp[5] * k;
  const int lane = threadIdx.x & 31, wg = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, groups = k / 256;
  if (wg >= 2 * groups) return;
  const int m = wg / groups, gr = wg % groups, k2 = (int)dp[3 + m];
  const unsigned char *mat = (const unsigned char *)(((const unsigned long long *)(dp + 6))[m]);
  const __half *suh = (const __half *)(mat + t16_trellis_bytes(k2, k, n));
  float v[2][4];
#pragma unroll
  for (int h = 0; h < 2; h++) {
    const int i = 256 * gr + 128 * h + 4 * lane;
#pragma unroll
    for (int q = 0; q < 4; q++) v[h][q] = __fmul_rn(x[i + q], __half2float(suh[i + q]));
    t16_had128_warp(v[h], lane);
  }
  float mx = 0.f;
#pragma unroll
  for (int h = 0; h < 2; h++)
#pragma unroll
    for (int q = 0; q < 4; q++) mx = fmaxf(mx, fabsf(v[h][q]));
  for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
  const float id = mx > 0.f ? __fdiv_rn(127.f, mx) : 0.f;
  int sum = 0;
  uint32_t *xps = xp + (size_t)s * k;
#pragma unroll
  for (int h = 0; h < 2; h++) {
    int q[4];
#pragma unroll
    for (int qq = 0; qq < 4; qq++) q[qq] = __float2int_rn(__fmul_rn(v[h][qq], id)), sum += q[qq];
    const size_t r = (size_t)m * k + 256 * gr + 128 * h + 4 * lane;
    const uint32_t b0 = q[0] & 255, b1 = q[1] & 255, b2 = q[2] & 255, b3 = q[3] & 255;
    xps[r / 2] = b0 | b0 << 8 | b1 << 16 | b1 << 24;
    xps[r / 2 + 1] = b2 | b2 << 8 | b3 << 16 | b3 << 24;
  }
  for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
  if (lane == 0) {
    const int base = (s * 2 + m) * groups + gr;
    xd[base] = __fdiv_rn(mx, 127.f);
    xs[base] = sum;
  }
}
extern "C" __global__ void lane_prep_span2(const uint32_t *dplan, const float *__restrict__ x, int k, int n,
                                           uint32_t *__restrict__ xp, float *__restrict__ xd, int *__restrict__ xs) {
  pdl_entry();
  lane_prep_span2_body(dplan, x, k, n, xp, xd, xs, false);
}
// each expert's input: its token's row of x (lane_plan_rows)
extern "C" __global__ void lane_prep_rows(const uint32_t *dplan, const float *__restrict__ x, int k, int n,
                                          uint32_t *__restrict__ xp, float *__restrict__ xd, int *__restrict__ xs) {
  pdl_entry();
  lane_prep_span2_body(dplan, x, k, n, xp, xd, xs, true);
}

extern "C" __global__ void __launch_bounds__(32) lane_gemv_span2(const uint32_t *dplan, const uint32_t *__restrict__ xp,
                                                                 const float *__restrict__ xd,
                                                                 const int *__restrict__ xs, int k, int nb,
                                                                 float *__restrict__ out) {
  pdl_entry();
  const int s = blockIdx.z;
  const uint32_t *dp = dplan + 16 * s;
  const int nblk = (int)dp[1];
  if (nblk == 0 || (int)blockIdx.x >= 8 * nblk) return;
  __shared__ __align__(16) uint32_t sm[16 * 2 * 4 * 6];
  __shared__ __align__(16) uint32_t smq[256];
  const int m = blockIdx.y, k2 = (int)dp[3 + m], nb0 = 16 * (int)dp[2], pair = blockIdx.x;
  const unsigned char *w = (const unsigned char *)(((const unsigned long long *)(dp + 6))[m]);
  const int groups = k / 256;
  const uint32_t *xpw = xp + (size_t)s * k + (size_t)m * k / 2;
  const float *xdm = xd + (size_t)(s * 2 + m) * groups;
  const int *xsm = xs + (size_t)(s * 2 + m) * groups;
  float *o = out + (size_t)s * 2 * 256 * nb + (size_t)m * 256 * nblk;
  switch (k2) {
    case 3: lane_gemv_opt_k<3>(w, xpw, xdm, xsm, k, nb0, pair, o, sm, smq); break;
    case 4: lane_gemv_opt_k<4>(w, xpw, xdm, xsm, k, nb0, pair, o, sm, smq); break;
    case 5: lane_gemv_opt_k<5>(w, xpw, xdm, xsm, k, nb0, pair, o, sm, smq); break;
    default: lane_gemv_opt_k<6>(w, xpw, xdm, xsm, k, nb0, pair, o, sm, smq); break;
  }
}

// ---------------------------------------------------------------- EXL3 mul1 dense matrices (LUMA_DENSE_EXL3)
// turboderp's dense half (attention, shared expert, head; K 6 = K2 12 in his quants): `trellis | suh | svh` per matrix
// with the trellis as exllamav3 stores it (tile (kb, nb) at kb * n/16 + nb, little-endian u32 words read MSB first: the
// GPU store's repacked layout), `batch` matrices of one shape back to back (wo_a's 8 groups). The windows of output
// column c lie in m1_rel(K2, 3, 3) bits from s0 (178 at K2 12): NU aligned words.

template <int NU>
__device__ __forceinline__ uint32_t m1x_at(const uint32_t (&u)[NU], int e) {
  const int k = (e - 1) >> 5, rs = 32 * (k + 1) - e;
  if (e - 16 >= 32 * k) return rs == 16 ? u[k] >> 16 : (u[k] >> rs) & 0xFFFFu;
  return __funnelshift_r(u[k], u[k - 1], rs) & 0xFFFFu;
}

// Decode GEMV, one token, f32 activations (the Q8 GEMVs' input precision): y = had128(had128(x * suh) @ W_inner) * svh
// in one launch. grid (S * n / 128, batch), block 128, dynamic shared memory 4 * 256 * ceil(k / 256 / S) bytes. Each
// block computes had128(x * suh) of its split's k-range in shared memory, its 4 warps take 2 tile columns each (128
// outputs; lanes: output c of the tile column), a weight costs one window, an IMAD and a dp4a (the byte sum B, added
// into the float bits of 2^23) and a float FMA with its input; the exact affine value (887 (B - 510) - 238) / 2^17 of
// m1d_gemv is applied once per output. Every split writes its partial sums to part [batch][S][n]; the last split block
// of a 128-output block (cnt [batch][n / 128], left zero) sums the S parts in split order, so the result does not
// depend on block timing, then had128, * svh, optionally bf16-rounded (wo_a), into y [batch][n]. Matrix b of the batch
// is at wbase + b * wstride, or w1 for b = 1 when w1 is set (the shared expert's gate and up, separate buffers); its
// input at x + b * xstride (0: one input for all, the shared expert's).
template <int K2>
__device__ __forceinline__ void m1f_gemv_k(const unsigned char *__restrict__ wbase, unsigned long long wstride, const unsigned char *__restrict__ w1,
                                           const float *__restrict__ x, int xstride, float *__restrict__ y, int k, int n, int S,
                                           float *__restrict__ part, unsigned *__restrict__ cnt, int round) {
  constexpr int WT = 4 * K2, NU = (m1_rel(K2, 3, 3) + 31) / 32;
  extern __shared__ float m1x_xh[];
  __shared__ unsigned last;
  __shared__ float wsum[4];
  const int bidx = blockIdx.y, lane = threadIdx.x & 31, wib = threadIdx.x >> 5;
  const int P = n / 128, s = blockIdx.x / P, pb = blockIdx.x % P;
  const int groups = k / 256, g0 = groups * s / S, g1 = groups * (s + 1) / S, kb0 = 256 * g0, kl = 256 * (g1 - g0);
  const unsigned char *wm = bidx == 1 && w1 ? w1 : wbase + bidx * wstride;
  const size_t tb = (size_t)(k / 16) * (n / 16) * 16 * K2;
  const __half *suh = (const __half *)(wm + tb), *svh = suh + k;
  const float *xb = x + (size_t)bidx * xstride;
  float ps = 0.f;
  for (int c0 = 128 * wib; c0 < kl; c0 += 512) {
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; j++) v[j] = xb[kb0 + c0 + 4 * lane + j] * __half2float(suh[kb0 + c0 + 4 * lane + j]);
    t16_had128_warp(v, lane);
    *(float4 *)&m1x_xh[c0 + 4 * lane] = make_float4(v[0], v[1], v[2], v[3]);
    ps += (v[0] + v[1]) + (v[2] + v[3]);
  }
  for (int m = 16; m; m >>= 1) ps += __shfl_xor_sync(0xffffffffu, ps, m);
  if (lane == 0) wsum[wib] = ps;
  __syncthreads();
  const float xs = (wsum[0] + wsum[1]) + (wsum[2] + wsum[3]);
  const int nbs = n / 16, nb = 8 * pb + 2 * wib + (lane >> 4), c = lane & 15;
  const int s0 = m1_s0(K2, c), sh = s0 & 31, i0 = (s0 >> 5) % WT;
  const uint32_t *tw = (const uint32_t *)wm + ((size_t)16 * g0 * nbs + nb) * WT;
  const size_t step = (size_t)nbs * WT;
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  const int tiles = 16 * (g1 - g0);
  // 4 tiles' loads in flight per warp (was 2: the blocks of the small, latency-bound matrices - q_a, kv -
  // stream 16 tiles each); the FMAs into acc stay in tile order
#pragma unroll 4
  for (int t = 0; t < tiles; t++) {
    const uint32_t *w = tw + t * step;
    uint32_t a[NU + 1], u[NU];
#pragma unroll
    for (int j = 0; j <= NU; j++) a[j] = __ldg(w + (i0 + j) % WT);
#pragma unroll
    for (int j = 0; j < NU; j++) u[j] = __funnelshift_l(a[j + 1], a[j], sh);
    const float *xr = m1x_xh + 16 * t;
#pragma unroll
    for (int g = 0; g < 4; g++)
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const uint32_t b = __dp4a(m1x_at<NU>(u, m1_rel(K2, g, i)) * 0x83DCD12Du, 0x01010101u, 0x4B000000u);
        acc[i] = __fmaf_rn(xr[2 * g + (i & 1) + 8 * (i >> 1)], __uint_as_float(b) - 8389118.f, acc[i]);  // B - 510, exact
      }
  }
  const float f = (887.f / 131072.f) * ((acc[0] + acc[1]) + (acc[2] + acc[3])) - (238.f / 131072.f) * xs;
  part[((size_t)bidx * S + s) * n + 16 * nb + c] = f;
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) last = atomicAdd(&cnt[bidx * P + pb], 1u) == (unsigned)(S - 1);
  __syncthreads();
  if (!last || wib) return;
  __threadfence();
  float v[4] = {0.f, 0.f, 0.f, 0.f};
  const int i = 128 * pb + 4 * lane;
  for (int q = 0; q < S; q++) {
    const float4 p = __ldcg((const float4 *)&part[((size_t)bidx * S + q) * n + i]);
    v[0] += p.x, v[1] += p.y, v[2] += p.z, v[3] += p.w;
  }
  t16_had128_warp(v, lane);
#pragma unroll
  for (int j = 0; j < 4; j++) {
    const float r = v[j] * __half2float(svh[i + j]);
    y[(size_t)bidx * n + i + j] = round ? bf16r(r) : r;
  }
  if (lane == 0) cnt[bidx * P + pb] = 0;
}
// the kernel before m1f_gemv_pipe_k (LUMA_OLD_M1F=1, for A/B)
extern "C" __global__ void __launch_bounds__(128) m1f_gemv_12_old(const unsigned char *w, unsigned long long wstride, const unsigned char *w1,
                                                                  const float *x, int xstride, float *y, int k, int n, int S, float *part,
                                                                  unsigned *cnt, int round) {
  pdl_entry();
  m1f_gemv_k<12>(w, wstride, w1, x, xstride, y, k, n, S, part, cnt, round);
}

// m1f_gemv_k on T inputs at once (a several-token pass, gpumodel/pass.rs; T 1..4): each weight is decoded once and
// multiplied into T accumulators. Per row the same values in the same order as m1f_gemv_k with the same S, so row r
// equals the one-token kernel on that row. Row r of matrix b's input at x + b * xbstride + r * ldx, its output at
// y + b * ybstride + r * ldy; part [batch][S][T][n]; dynamic shared memory T * 4 * 256 * ceil(k / 256 / S) bytes. The
// last split block of a 128-output block sums the parts, a warp per row.
template <int K2, int T>
__device__ __forceinline__ void m1f_gemv_rows_k(const unsigned char *__restrict__ wbase, unsigned long long wstride, const unsigned char *__restrict__ w1,
                                                const float *__restrict__ x, int ldx, int xbstride, float *__restrict__ y, int ldy, int ybstride,
                                                int k, int n, int S, float *__restrict__ part, unsigned *__restrict__ cnt, int round) {
  constexpr int WT = 4 * K2, NU = (m1_rel(K2, 3, 3) + 31) / 32;
  extern __shared__ float m1x_xh[];
  __shared__ unsigned last;
  __shared__ float wsum[T][4];
  const int bidx = blockIdx.y, lane = threadIdx.x & 31, wib = threadIdx.x >> 5;
  const int P = n / 128, s = blockIdx.x / P, pb = blockIdx.x % P;
  const int groups = k / 256, g0 = groups * s / S, g1 = groups * (s + 1) / S, kb0 = 256 * g0, kl = 256 * (g1 - g0);
  const int klmax = 256 * ((groups + S - 1) / S);
  const unsigned char *wm = bidx == 1 && w1 ? w1 : wbase + bidx * wstride;
  const size_t tb = (size_t)(k / 16) * (n / 16) * 16 * K2;
  const __half *suh = (const __half *)(wm + tb), *svh = suh + k;
#pragma unroll
  for (int r = 0; r < T; r++) {
    const float *xb = x + (size_t)bidx * xbstride + (size_t)r * ldx;
    float ps = 0.f;
    for (int c0 = 128 * wib; c0 < kl; c0 += 512) {
      float v[4];
#pragma unroll
      for (int j = 0; j < 4; j++) v[j] = xb[kb0 + c0 + 4 * lane + j] * __half2float(suh[kb0 + c0 + 4 * lane + j]);
      t16_had128_warp(v, lane);
      *(float4 *)&m1x_xh[r * klmax + c0 + 4 * lane] = make_float4(v[0], v[1], v[2], v[3]);
      ps += (v[0] + v[1]) + (v[2] + v[3]);
    }
    for (int m = 16; m; m >>= 1) ps += __shfl_xor_sync(0xffffffffu, ps, m);
    if (lane == 0) wsum[r][wib] = ps;
  }
  __syncthreads();
  const int nbs = n / 16, nb = 8 * pb + 2 * wib + (lane >> 4), c = lane & 15;
  const int s0 = m1_s0(K2, c), sh = s0 & 31, i0 = (s0 >> 5) % WT;
  const uint32_t *tw = (const uint32_t *)wm + ((size_t)16 * g0 * nbs + nb) * WT;
  const size_t step = (size_t)nbs * WT;
  float acc[T][4];
#pragma unroll
  for (int r = 0; r < T; r++) acc[r][0] = acc[r][1] = acc[r][2] = acc[r][3] = 0.f;
  const int tiles = 16 * (g1 - g0);
#pragma unroll 2
  for (int t = 0; t < tiles; t++) {
    const uint32_t *w = tw + t * step;
    uint32_t a[NU + 1], u[NU];
#pragma unroll
    for (int j = 0; j <= NU; j++) a[j] = __ldg(w + (i0 + j) % WT);
#pragma unroll
    for (int j = 0; j < NU; j++) u[j] = __funnelshift_l(a[j + 1], a[j], sh);
    // the tile's 16 weights first, then per row its 16 inputs in 4 vector loads and the FMAs (into acc[r][i] in g order,
    // as m1f_gemv_k: the same sums)
    float wv[4][4];
#pragma unroll
    for (int g = 0; g < 4; g++)
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const uint32_t b = __dp4a(m1x_at<NU>(u, m1_rel(K2, g, i)) * 0x83DCD12Du, 0x01010101u, 0x4B000000u);
        wv[g][i] = __uint_as_float(b) - 8389118.f;  // B - 510, exact
      }
#pragma unroll
    for (int r = 0; r < T; r++) {
      const float4 *xq = (const float4 *)&m1x_xh[r * klmax + 16 * t];
      const float4 q0 = xq[0], q1 = xq[1], q2 = xq[2], q3 = xq[3];
      const float xv[16] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w, q2.x, q2.y, q2.z, q2.w, q3.x, q3.y, q3.z, q3.w};
#pragma unroll
      for (int g = 0; g < 4; g++)
#pragma unroll
        for (int i = 0; i < 4; i++) acc[r][i] = __fmaf_rn(xv[2 * g + (i & 1) + 8 * (i >> 1)], wv[g][i], acc[r][i]);
    }
  }
#pragma unroll
  for (int r = 0; r < T; r++) {
    const float xs = (wsum[r][0] + wsum[r][1]) + (wsum[r][2] + wsum[r][3]);
    const float as = (acc[r][0] + acc[r][1]) + (acc[r][2] + acc[r][3]);
    // the product m1f_gemv_pipe_k's compiled form fuses (either choice is within the source's a * b - c * d)
    const float f = __fmaf_rn(-(238.f / 131072.f), xs, (887.f / 131072.f) * as);
    part[(((size_t)bidx * S + s) * T + r) * n + 16 * nb + c] = f;
  }
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) last = atomicAdd(&cnt[bidx * P + pb], 1u) == (unsigned)(S - 1);
  __syncthreads();
  if (!last) return;
  __threadfence();
  const int i = 128 * pb + 4 * lane;
  for (int r = wib; r < T; r += 4) {
    float v[4] = {0.f, 0.f, 0.f, 0.f};
    for (int q = 0; q < S; q++) {
      const float4 p = __ldcg((const float4 *)&part[(((size_t)bidx * S + q) * T + r) * n + i]);
      v[0] += p.x, v[1] += p.y, v[2] += p.z, v[3] += p.w;
    }
    t16_had128_warp(v, lane);
    float *yr = y + (size_t)bidx * ybstride + (size_t)r * ldy;
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const float rr = v[j] * __half2float(svh[i + j]);
      yr[i + j] = round ? bf16r(rr) : rr;
    }
  }
  if (threadIdx.x == 0) cnt[bidx * P + pb] = 0;
}
extern "C" __global__ void __launch_bounds__(128) m1f_gemv_rows_12(const unsigned char *w, unsigned long long wstride, const unsigned char *w1,
                                                                   const float *x, int ldx, int xbstride, float *y, int ldy, int ybstride, int k,
                                                                   int n, int S, int T, float *part, unsigned *cnt, int round) {
  pdl_entry();
  switch (T) {
    case 1: m1f_gemv_rows_k<12, 1>(w, wstride, w1, x, ldx, xbstride, y, ldy, ybstride, k, n, S, part, cnt, round); break;
    case 2: m1f_gemv_rows_k<12, 2>(w, wstride, w1, x, ldx, xbstride, y, ldy, ybstride, k, n, S, part, cnt, round); break;
    case 3: m1f_gemv_rows_k<12, 3>(w, wstride, w1, x, ldx, xbstride, y, ldy, ybstride, k, n, S, part, cnt, round); break;
    default: m1f_gemv_rows_k<12, 4>(w, wstride, w1, x, ldx, xbstride, y, ldy, ybstride, k, n, S, part, cnt, round); break;
  }
}

// Pipelined multi-row EXL3 dense GEMV: double-buffered weight loads (started before the prologue), optional
// sm_100+ L2::evict_first, and broadcast shared-memory FMA without wv/xv register arrays. Bit-exact to m1f_gemv_pipe_k.
template <int K2, int T, bool EF = false>
__device__ __forceinline__ void m1f_gemv_rows_pipe_k(const unsigned char *__restrict__ wbase, unsigned long long wstride, const unsigned char *__restrict__ w1,
                                                     const float *__restrict__ x, int ldx, int xbstride, float *__restrict__ y, int ldy, int ybstride,
                                                     int k, int n, int S, float *__restrict__ part, unsigned *__restrict__ cnt, int round) {
  constexpr int WT = 4 * K2, NU = (m1_rel(K2, 3, 3) + 31) / 32, B = (T <= 2 ? 2 : 1);
  extern __shared__ float m1x_xh[];
  __shared__ unsigned last;
  __shared__ float wsum[T][4];
  const int bidx = blockIdx.y, lane = threadIdx.x & 31, wib = threadIdx.x >> 5;
  const int P = n / 128, s = blockIdx.x / P, pb = blockIdx.x % P;
  const int groups = k / 256, g0 = groups * s / S, g1 = groups * (s + 1) / S, kb0 = 256 * g0, kl = 256 * (g1 - g0);
  const int klmax = 256 * ((groups + S - 1) / S);
  const unsigned char *wm = bidx == 1 && w1 ? w1 : wbase + bidx * wstride;
  const size_t tb = (size_t)(k / 16) * (n / 16) * 16 * K2;
  const __half *suh = (const __half *)(wm + tb), *svh = suh + k;
  const int nbs = n / 16, nb = 8 * pb + 2 * wib + (lane >> 4), c = lane & 15;
  const int s0 = m1_s0(K2, c), sh = s0 & 31, i0 = (s0 >> 5) % WT;
  const uint32_t *tw = (const uint32_t *)wm + ((size_t)16 * g0 * nbs + nb) * WT;
  const size_t step = (size_t)nbs * WT;
  const int tiles = 16 * (g1 - g0);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  uint64_t l2pol = 0ull;
  if constexpr (EF) {
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(l2pol));
  }
#endif
  auto ldw = [&](const uint32_t *ptr) -> uint32_t {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    if constexpr (EF) {
      uint32_t v;
      asm("ld.global.nc.L1::evict_first.L2::cache_hint.u32 %0, [%1], %2;" : "=r"(v) : "l"(ptr), "l"(l2pol));
      return v;
    }
#endif
    return __ldg(ptr);
  };
  uint32_t ra[B][NU + 1], rb[B][NU + 1];
  auto ld = [&](uint32_t(&a)[B][NU + 1], int t) {
#pragma unroll
    for (int q = 0; q < B; q++)
#pragma unroll
      for (int j = 0; j <= NU; j++) a[q][j] = ldw(tw + (size_t)(t + q) * step + (i0 + j) % WT);
  };
  ld(ra, 0);
  uint2 sv = make_uint2(0u, 0u);
  if (wib < T) sv = __ldg((const uint2 *)(svh + 128 * pb + 4 * lane));
#pragma unroll
  for (int r = 0; r < T; r++) {
    const float *xb = x + (size_t)bidx * xbstride + (size_t)r * ldx;
    float ps = 0.f;
    for (int c0 = 128 * wib; c0 < kl; c0 += 512) {
      float v[4];
#pragma unroll
      for (int j = 0; j < 4; j++) v[j] = xb[kb0 + c0 + 4 * lane + j] * __half2float(suh[kb0 + c0 + 4 * lane + j]);
      t16_had128_warp(v, lane);
      *(float4 *)&m1x_xh[r * klmax + c0 + 4 * lane] = make_float4(v[0], v[1], v[2], v[3]);
      ps += (v[0] + v[1]) + (v[2] + v[3]);
    }
    for (int m = 16; m; m >>= 1) ps += __shfl_xor_sync(0xffffffffu, ps, m);
    if (lane == 0) wsum[r][wib] = ps;
  }
  __syncthreads();
  float acc[T][4];
#pragma unroll
  for (int r = 0; r < T; r++) acc[r][0] = acc[r][1] = acc[r][2] = acc[r][3] = 0.f;
  auto mac = [&](const uint32_t(&a)[NU + 1], int t) {
    uint32_t u[NU];
#pragma unroll
    for (int j = 0; j < NU; j++) u[j] = __funnelshift_l(a[j + 1], a[j], sh);
    const float *xr = m1x_xh + 16 * t;
#pragma unroll
    for (int g = 0; g < 4; g++)
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const uint32_t b = __dp4a(m1x_at<NU>(u, m1_rel(K2, g, i)) * 0x83DCD12Du, 0x01010101u, 0x4B000000u);
        const float wv = __uint_as_float(b) - 8389118.f;
        const int off = 2 * g + (i & 1) + 8 * (i >> 1);
#pragma unroll
        for (int r = 0; r < T; r++) acc[r][i] = __fmaf_rn(xr[r * klmax + off], wv, acc[r][i]);
      }
  };
  for (int t = 0; t < tiles; t += 2 * B) {
    ld(rb, t + B);
#pragma unroll
    for (int q = 0; q < B; q++) mac(ra[q], t + q);
    if (t + 2 * B < tiles) ld(ra, t + 2 * B);
#pragma unroll
    for (int q = 0; q < B; q++) mac(rb[q], t + B + q);
  }
#pragma unroll
  for (int r = 0; r < T; r++) {
    const float xs = (wsum[r][0] + wsum[r][1]) + (wsum[r][2] + wsum[r][3]);
    const float as = (acc[r][0] + acc[r][1]) + (acc[r][2] + acc[r][3]);
    const float f = __fmaf_rn(-(238.f / 131072.f), xs, (887.f / 131072.f) * as);
    part[(((size_t)bidx * S + s) * T + r) * n + 16 * nb + c] = f;
  }
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) last = atomicAdd(&cnt[bidx * P + pb], 1u) == (unsigned)(S - 1);
  __syncthreads();
  if (!last || wib >= T) return;
  __threadfence();
  const int i = 128 * pb + 4 * lane;
  const unsigned short hv[4] = {(unsigned short)(sv.x & 0xFFFFu), (unsigned short)(sv.x >> 16), (unsigned short)(sv.y & 0xFFFFu),
                                (unsigned short)(sv.y >> 16)};
  float v[4] = {0.f, 0.f, 0.f, 0.f};
  for (int q = 0; q < S; q++) {
    const float4 p = __ldcg((const float4 *)&part[(((size_t)bidx * S + q) * T + wib) * n + i]);
    v[0] += p.x, v[1] += p.y, v[2] += p.z, v[3] += p.w;
  }
  t16_had128_warp(v, lane);
  float *yr = y + (size_t)bidx * ybstride + (size_t)wib * ldy;
#pragma unroll
  for (int j = 0; j < 4; j++) {
    const float rr = v[j] * __half2float(__ushort_as_half(hv[j]));
    yr[i + j] = round ? bf16r(rr) : rr;
  }
  if (threadIdx.x == 0) cnt[bidx * P + pb] = 0;
}
extern "C" __global__ void __launch_bounds__(128, 6) m1f_gemv_rows_12_t2(const unsigned char *w, unsigned long long wstride, const unsigned char *w1,
                                                                         const float *x, int ldx, int xbstride, float *y, int ldy, int ybstride, int k,
                                                                         int n, int S, int T, float *part, unsigned *cnt, int round) {
  pdl_entry(); (void)T;
  m1f_gemv_rows_pipe_k<12, 2, false>(w, wstride, w1, x, ldx, xbstride, y, ldy, ybstride, k, n, S, part, cnt, round);
}
extern "C" __global__ void __launch_bounds__(128, 6) m1f_gemv_rows_12_t2_ef(const unsigned char *w, unsigned long long wstride, const unsigned char *w1,
                                                                            const float *x, int ldx, int xbstride, float *y, int ldy, int ybstride, int k,
                                                                            int n, int S, int T, float *part, unsigned *cnt, int round) {
  pdl_entry(); (void)T;
  m1f_gemv_rows_pipe_k<12, 2, true>(w, wstride, w1, x, ldx, xbstride, y, ldy, ybstride, k, n, S, part, cnt, round);
}
extern "C" __global__ void __launch_bounds__(128, 4) m1f_gemv_rows_12_t3(const unsigned char *w, unsigned long long wstride, const unsigned char *w1,
                                                                         const float *x, int ldx, int xbstride, float *y, int ldy, int ybstride, int k,
                                                                         int n, int S, int T, float *part, unsigned *cnt, int round) {
  pdl_entry(); (void)T;
  m1f_gemv_rows_pipe_k<12, 3, false>(w, wstride, w1, x, ldx, xbstride, y, ldy, ybstride, k, n, S, part, cnt, round);
}
extern "C" __global__ void __launch_bounds__(128, 4) m1f_gemv_rows_12_t3_ef(const unsigned char *w, unsigned long long wstride, const unsigned char *w1,
                                                                            const float *x, int ldx, int xbstride, float *y, int ldy, int ybstride, int k,
                                                                            int n, int S, int T, float *part, unsigned *cnt, int round) {
  pdl_entry(); (void)T;
  m1f_gemv_rows_pipe_k<12, 3, true>(w, wstride, w1, x, ldx, xbstride, y, ldy, ybstride, k, n, S, part, cnt, round);
}
extern "C" __global__ void __launch_bounds__(128, 4) m1f_gemv_rows_12_t4(const unsigned char *w, unsigned long long wstride, const unsigned char *w1,
                                                                         const float *x, int ldx, int xbstride, float *y, int ldy, int ybstride, int k,
                                                                         int n, int S, int T, float *part, unsigned *cnt, int round) {
  pdl_entry(); (void)T;
  m1f_gemv_rows_pipe_k<12, 4, false>(w, wstride, w1, x, ldx, xbstride, y, ldy, ybstride, k, n, S, part, cnt, round);
}
extern "C" __global__ void __launch_bounds__(128, 4) m1f_gemv_rows_12_t4_ef(const unsigned char *w, unsigned long long wstride, const unsigned char *w1,
                                                                            const float *x, int ldx, int xbstride, float *y, int ldy, int ybstride, int k,
                                                                            int n, int S, int T, float *part, unsigned *cnt, int round) {
  pdl_entry(); (void)T;
  m1f_gemv_rows_pipe_k<12, 4, true>(w, wstride, w1, x, ldx, xbstride, y, ldy, ybstride, k, n, S, part, cnt, round);
}

// m1f_gemv_k with its weight loads pipelined (m1f_gemv_12), the same arithmetic in the same order (bit-identical
// outputs and partial sums): each warp loads its first 2 tiles into registers before the prologue, which hides behind
// them, then tiles t + 2, t + 3 while t, t + 1 compute (two register buffers); warp 0 reads its svh values up front.
// The small, latency-bound grids (q_a, kv, the shared down) gain most; 64 registers (8 blocks per SM).
template <int K2, bool EF = false>
__device__ __forceinline__ void m1f_gemv_pipe_k(const unsigned char *__restrict__ wbase, unsigned long long wstride,
                                                const unsigned char *__restrict__ w1, const float *__restrict__ x, int xstride,
                                                float *__restrict__ y, int k, int n, int S, float *__restrict__ part,
                                                unsigned *__restrict__ cnt, int round) {
  constexpr int WT = 4 * K2, NU = (m1_rel(K2, 3, 3) + 31) / 32, B = 2;
  extern __shared__ float m1x_xh[];
  __shared__ unsigned last;
  __shared__ float wsum[4];
  const int bidx = blockIdx.y, lane = threadIdx.x & 31, wib = threadIdx.x >> 5;
  const int P = n / 128, s = blockIdx.x / P, pb = blockIdx.x % P;
  const int groups = k / 256, g0 = groups * s / S, g1 = groups * (s + 1) / S, kb0 = 256 * g0, kl = 256 * (g1 - g0);
  const unsigned char *wm = bidx == 1 && w1 ? w1 : wbase + bidx * wstride;
  const size_t tb = (size_t)(k / 16) * (n / 16) * 16 * K2;
  const __half *suh = (const __half *)(wm + tb), *svh = suh + k;
  const float *xb = x + (size_t)bidx * xstride;
  const int nbs = n / 16, nb = 8 * pb + 2 * wib + (lane >> 4), c = lane & 15;
  const int s0 = m1_s0(K2, c), sh = s0 & 31, i0 = (s0 >> 5) % WT;
  const uint32_t *tw = (const uint32_t *)wm + ((size_t)16 * g0 * nbs + nb) * WT;
  const size_t step = (size_t)nbs * WT;
  const int tiles = 16 * (g1 - g0);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  uint64_t l2pol = 0ull;
  if constexpr (EF) {
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(l2pol));
  }
#endif
  auto ldw = [&](const uint32_t *ptr) -> uint32_t {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    if constexpr (EF) {
      uint32_t v;
      asm("ld.global.nc.L1::evict_first.L2::cache_hint.u32 %0, [%1], %2;" : "=r"(v) : "l"(ptr), "l"(l2pol));
      return v;
    }
#endif
    return __ldg(ptr);
  };
  uint32_t ra[B][NU + 1], rb[B][NU + 1];
  auto ld = [&](uint32_t(&a)[B][NU + 1], int t) {
#pragma unroll
    for (int q = 0; q < B; q++)
#pragma unroll
      for (int j = 0; j <= NU; j++) a[q][j] = ldw(tw + (size_t)(t + q) * step + (i0 + j) % WT);
  };
  ld(ra, 0);
  uint2 sv = make_uint2(0u, 0u);
  if (wib == 0) sv = __ldg((const uint2 *)(svh + 128 * pb + 4 * lane));
  float ps = 0.f;
  for (int c0 = 128 * wib; c0 < kl; c0 += 512) {
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; j++) v[j] = xb[kb0 + c0 + 4 * lane + j] * __half2float(suh[kb0 + c0 + 4 * lane + j]);
    t16_had128_warp(v, lane);
    *(float4 *)&m1x_xh[c0 + 4 * lane] = make_float4(v[0], v[1], v[2], v[3]);
    ps += (v[0] + v[1]) + (v[2] + v[3]);
  }
  for (int m = 16; m; m >>= 1) ps += __shfl_xor_sync(0xffffffffu, ps, m);
  if (lane == 0) wsum[wib] = ps;
  __syncthreads();
  const float xs = (wsum[0] + wsum[1]) + (wsum[2] + wsum[3]);
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  // tile t from its words a: the FMAs into acc in tile order
  auto mac = [&](const uint32_t(&a)[NU + 1], int t) {
    uint32_t u[NU];
#pragma unroll
    for (int j = 0; j < NU; j++) u[j] = __funnelshift_l(a[j + 1], a[j], sh);
    const float *xr = m1x_xh + 16 * t;
#pragma unroll
    for (int g = 0; g < 4; g++)
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const uint32_t b = __dp4a(m1x_at<NU>(u, m1_rel(K2, g, i)) * 0x83DCD12Du, 0x01010101u, 0x4B000000u);
        acc[i] = __fmaf_rn(xr[2 * g + (i & 1) + 8 * (i >> 1)], __uint_as_float(b) - 8389118.f, acc[i]);  // B - 510, exact
      }
  };
  // tiles is a multiple of 16 (2 B divides it)
  for (int t = 0; t < tiles; t += 2 * B) {
    ld(rb, t + B);
#pragma unroll
    for (int q = 0; q < B; q++) mac(ra[q], t + q);
    if (t + 2 * B < tiles) ld(ra, t + 2 * B);
#pragma unroll
    for (int q = 0; q < B; q++) mac(rb[q], t + B + q);
  }
  const float f = (887.f / 131072.f) * ((acc[0] + acc[1]) + (acc[2] + acc[3])) - (238.f / 131072.f) * xs;
  part[((size_t)bidx * S + s) * n + 16 * nb + c] = f;
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) last = atomicAdd(&cnt[bidx * P + pb], 1u) == (unsigned)(S - 1);
  __syncthreads();
  if (!last || wib) return;
  __threadfence();
  float v[4] = {0.f, 0.f, 0.f, 0.f};
  const int i = 128 * pb + 4 * lane;
  for (int q = 0; q < S; q++) {
    const float4 p = __ldcg((const float4 *)&part[((size_t)bidx * S + q) * n + i]);
    v[0] += p.x, v[1] += p.y, v[2] += p.z, v[3] += p.w;
  }
  t16_had128_warp(v, lane);
  const unsigned short hv[4] = {(unsigned short)(sv.x & 0xFFFFu), (unsigned short)(sv.x >> 16), (unsigned short)(sv.y & 0xFFFFu),
                                (unsigned short)(sv.y >> 16)};
#pragma unroll
  for (int j = 0; j < 4; j++) {
    const float r = v[j] * __half2float(__ushort_as_half(hv[j]));
    y[(size_t)bidx * n + i + j] = round ? bf16r(r) : r;
  }
  if (lane == 0) cnt[bidx * P + pb] = 0;
}
extern "C" __global__ void __launch_bounds__(128) m1f_gemv_12(const unsigned char *w, unsigned long long wstride, const unsigned char *w1,
                                                              const float *x, int xstride, float *y, int k, int n, int S, float *part,
                                                              unsigned *cnt, int round) {
  pdl_entry();
  m1f_gemv_pipe_k<12, false>(w, wstride, w1, x, xstride, y, k, n, S, part, cnt, round);
}
// [DS-D100] sm_100+ L2::evict_first EXL3 dense GEMV (bit-exact to m1f_gemv_12; LUMA_M1F_EF=0 disables).
extern "C" __global__ void __launch_bounds__(128, 6) m1f_gemv_12_ef(const unsigned char *w, unsigned long long wstride, const unsigned char *w1,
                                                                    const float *x, int xstride, float *y, int k, int n, int S, float *part,
                                                                    unsigned *cnt, int round) {
  pdl_entry();
  m1f_gemv_pipe_k<12, true>(w, wstride, w1, x, xstride, y, k, n, S, part, cnt, round);
}
// [DS-D105] 5-bit EXL3 dense GEMV (K2 = 10) for 5bpw dense checkpoints (LUMA_DENSE_EXL3)
extern "C" __global__ void __launch_bounds__(128) m1f_gemv_10(const unsigned char *w, unsigned long long wstride, const unsigned char *w1,
                                                              const float *x, int xstride, float *y, int k, int n, int S, float *part,
                                                              unsigned *cnt, int round) {
  pdl_entry();
  m1f_gemv_pipe_k<10, false>(w, wstride, w1, x, xstride, y, k, n, S, part, cnt, round);
}
extern "C" __global__ void __launch_bounds__(128, 6) m1f_gemv_10_ef(const unsigned char *w, unsigned long long wstride, const unsigned char *w1,
                                                                    const float *x, int xstride, float *y, int k, int n, int S, float *part,
                                                                    unsigned *cnt, int round) {
  pdl_entry();
  m1f_gemv_pipe_k<10, true>(w, wstride, w1, x, xstride, y, k, n, S, part, cnt, round);
}

// W_inner^T as f16 [n][k] (row = output) for cuBLAS, exllamav3's fp16 values (m1_value), from the dense layout above:
// grid (ceil(k / 512), n / 16), block 512 (tile row ti = lane of 32 consecutive tiles, output c = warp).
template <int K2, class O>
__device__ __forceinline__ void m1x_dequant_k(const unsigned char *w, O *out, int n, int k) {
  constexpr int WT = 4 * K2, NU = (m1_rel(K2, 3, 3) + 31) / 32;
  const int kt = k >> 4, nt = n >> 4;
  const int lane = threadIdx.x & 31, ti = blockIdx.x * 32 + lane, c = threadIdx.x >> 5, tj = blockIdx.y;
  if (ti >= kt) return;
  const uint32_t *tw = (const uint32_t *)w + ((size_t)ti * nt + tj) * WT;
  const int s0 = m1_s0(K2, c), sh = s0 & 31, i0 = (s0 >> 5) % WT;
  uint32_t a[NU + 1], u[NU];
#pragma unroll
  for (int j = 0; j <= NU; j++) a[j] = tw[(i0 + j) % WT];
#pragma unroll
  for (int j = 0; j < NU; j++) u[j] = __funnelshift_l(a[j + 1], a[j], sh);
  unsigned short v[16];
#pragma unroll
  for (int g = 0; g < 4; g++)
#pragma unroll
    for (int i = 0; i < 4; i++) v[2 * g + (i & 1) + 8 * (i >> 1)] = m1_elem<O>(m1x_at<NU>(u, m1_rel(K2, g, i)));
  m1_store16(out + (size_t)(tj * 16 + c) * k + ti * 16, v);
}
extern "C" __global__ void dequant_m1x_f16(int k2, const unsigned char *w, __half *out, int n, int k) {
  pdl_entry();
  if (k2 == 12) m1x_dequant_k<12>(w, out, n, k);
  else if (k2 == 10) m1x_dequant_k<10>(w, out, n, k);
}

// [DS-P23a] LUMA_PF_ONCE_DQ: coalesced shared-memory dequant_m1x_f16 for K2 = 12 (6-bit EXL3 dense).
// Collaboratively loads 32 tiles (384 uint4s = 6144 B) into sw[32][49] (bank-conflict-free) with 12-thread coalesced
// bursts instead of 16 warps x 7 redundant uncoalesced scalar reads per tile. Bit-exact to dequant_m1x_f16.
template <class O>
__device__ __forceinline__ void m1x_dequant_opt(int k2, const unsigned char *w, O *out, int n, int k) {
  pdl_entry();
  if (k2 != 12) return;
  constexpr int K2 = 12, WT = 4 * K2, NU = (m1_rel(K2, 3, 3) + 31) / 32, W4 = WT / 4;
  __shared__ uint32_t sw[32][WT + 1];
  const int kt = k >> 4, nt = n >> 4;
  const int tid = threadIdx.x, lane = tid & 31, c = tid >> 5, tj = blockIdx.y;
  const int ti0 = blockIdx.x * 32;
  if (tid < 32 * W4) {
    const int tl = tid / W4, q = tid % W4;
    if (ti0 + tl < kt) {
      const uint4 *src = (const uint4 *)(w + ((size_t)(ti0 + tl) * nt + tj) * WT * 4);
      const uint4 v = src[q];
      sw[tl][4 * q] = v.x;
      sw[tl][4 * q + 1] = v.y;
      sw[tl][4 * q + 2] = v.z;
      sw[tl][4 * q + 3] = v.w;
    }
  }
  __syncthreads();
  const int ti = ti0 + lane;
  if (ti >= kt) return;
  const uint32_t *tw = sw[lane];
  const int s0 = m1_s0(K2, c), sh = s0 & 31, i0 = (s0 >> 5) % WT;
  uint32_t a[NU + 1], u[NU];
#pragma unroll
  for (int j = 0; j <= NU; j++) a[j] = tw[(i0 + j) % WT];
#pragma unroll
  for (int j = 0; j < NU; j++) u[j] = __funnelshift_l(a[j + 1], a[j], sh);
  unsigned short v[16];
#pragma unroll
  for (int g = 0; g < 4; g++)
#pragma unroll
    for (int i = 0; i < 4; i++) v[2 * g + (i & 1) + 8 * (i >> 1)] = m1_elem<O>(m1x_at<NU>(u, m1_rel(K2, g, i)));
  m1_store16(out + (size_t)(tj * 16 + c) * k + ti * 16, v);
}
extern "C" __global__ void __launch_bounds__(512) dequant_m1x_f16_opt(int k2, const unsigned char *w, __half *out, int n, int k) { m1x_dequant_opt(k2, w, out, n, k); }

// t16_post with a row stride: y [rows][ldy] (cols 0..cols) = had128(y) * svh, a warp per 128 values of a row
extern "C" __global__ void t16_post_ld(float *y, int ldy, const __half *svh, int cols, int rows) {
  pdl_entry();
  const int group = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, groups = cols >> 7, lane = threadIdx.x & 31;
  if (group >= rows * groups) return;
  const int r = group / groups, c = (group % groups) * 128 + 4 * lane;
  float *p = y + (size_t)r * ldy + c;
  float v[4] = {p[0], p[1], p[2], p[3]};
  t16_had128_warp(v, lane);
#pragma unroll
  for (int j = 0; j < 4; j++) p[j] = v[j] * __half2float(svh[c + j]);
}

// [DS-P34] LUMA_PF_T16_FUSE: vectorized float4 load/store variant of t16_post_ld (ldy % 4 == 0, 16-byte aligned y).
// Bit-exact to t16_post_ld (same warp butterfly and scalar float multiply).
extern "C" __global__ void t16_post_ld_v4(float *y, int ldy, const __half *svh, int cols, int rows) {
  pdl_entry();
  const int group = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, groups = cols >> 7, lane = threadIdx.x & 31;
  if (group >= rows * groups) return;
  const int r = group / groups, c = (group % groups) * 128 + 4 * lane;
  float *p = y + (size_t)r * ldy + c;
  const float4 ld = *(const float4 *)p;
  float v[4] = {ld.x, ld.y, ld.z, ld.w};
  t16_had128_warp(v, lane);
  const uint2 sv = *(const uint2 *)(svh + c);
  const __half2 h01 = *reinterpret_cast<const __half2 *>(&sv.x);
  const __half2 h23 = *reinterpret_cast<const __half2 *>(&sv.y);
  *(float4 *)p = make_float4(
      __fmul_rn(v[0], __half2float(__low2half(h01))),
      __fmul_rn(v[1], __half2float(__high2half(h01))),
      __fmul_rn(v[2], __half2float(__low2half(h23))),
      __fmul_rn(v[3], __half2float(__high2half(h23))));
}

// Fused f16->f32 + t16_post_ld (reads f16 [rows][cols], writes f32 [rows][ldy]); bit-exact to qwp_f16_f32 + t16_post_ld.
extern "C" __global__ void t16_post_ld_f16(const __half *src, float *y, int ldy, const __half *svh, int cols, int rows) {
  pdl_entry();
  const int group = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, groups = cols >> 7, lane = threadIdx.x & 31;
  if (group >= rows * groups) return;
  const int r = group / groups, c = (group % groups) * 128 + 4 * lane;
  const __half *s = src + (size_t)r * cols + c;
  float *p = y + (size_t)r * ldy + c;
  float v[4] = {__half2float(s[0]), __half2float(s[1]), __half2float(s[2]), __half2float(s[3])};
  t16_had128_warp(v, lane);
#pragma unroll
  for (int j = 0; j < 4; j++) p[j] = v[j] * __half2float(svh[c + j]);
}

extern "C" __global__ void t16_post_ld_f16_v4(const __half *src, float *y, int ldy, const __half *svh, int cols, int rows) {
  pdl_entry();
  const int group = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, groups = cols >> 7, lane = threadIdx.x & 31;
  if (group >= rows * groups) return;
  const int r = group / groups, c = (group % groups) * 128 + 4 * lane;
  const uint2 ld = *(const uint2 *)(src + (size_t)r * cols + c);
  const __half2 s01 = *reinterpret_cast<const __half2 *>(&ld.x);
  const __half2 s23 = *reinterpret_cast<const __half2 *>(&ld.y);
  float v[4] = {
      __half2float(__low2half(s01)), __half2float(__high2half(s01)),
      __half2float(__low2half(s23)), __half2float(__high2half(s23))};
  t16_had128_warp(v, lane);
  const uint2 sv = *(const uint2 *)(svh + c);
  const __half2 h01 = *reinterpret_cast<const __half2 *>(&sv.x);
  const __half2 h23 = *reinterpret_cast<const __half2 *>(&sv.y);
  *(float4 *)(y + (size_t)r * ldy + c) = make_float4(
      __fmul_rn(v[0], __half2float(__low2half(h01))),
      __fmul_rn(v[1], __half2float(__high2half(h01))),
      __fmul_rn(v[2], __half2float(__low2half(h23))),
      __fmul_rn(v[3], __half2float(__high2half(h23))));
}


// [LUMA_PF_Q_BF16] Fused q_b epilogue: f16 GEMM output -> f32 (qwp_f16_f32), t16_post_ld_v4 (had128 * svh,
// __fmul_rn), forward RoPE on the last rd dims of each head (rope_pos, same arithmetic), then the bf16 rounding
// sparse_attn_tc_fast applies to q (pack_bf16: __floats2bfloat162_rn). q is [rows][ldq] bf16 (cols = heads * hd).
// Bit-exact to qwp_f16_f32 + t16_post_ld_v4 + rope_pos + sparse_attn_tc_fast's q pack. grid ceil(rows * cols/128/4), block 128.
// `load(r, i, v)`: the four products of row r at index i.
template <class L>
__device__ __forceinline__ void q_post_rope_body(L load, int lds, const __half *svh, const float *freqs, const int *pos, __nv_bfloat16 *q, int rows, int cols,
                                                 int ldq, int hd, int rd) {
  pdl_entry();
  const int group = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, groups = cols >> 7, lane = threadIdx.x & 31;
  if (group >= rows * groups) return;
  const int r = group / groups, c = (group % groups) * 128 + 4 * lane;
  float v[4];
  load(r, (size_t)r * lds + c, v);
  t16_had128_warp(v, lane);
  const uint2 sv = *(const uint2 *)(svh + c);
  const __half2 h01 = *reinterpret_cast<const __half2 *>(&sv.x);
  const __half2 h23 = *reinterpret_cast<const __half2 *>(&sv.y);
  v[0] = __fmul_rn(v[0], __half2float(__low2half(h01)));
  v[1] = __fmul_rn(v[1], __half2float(__high2half(h01)));
  v[2] = __fmul_rn(v[2], __half2float(__low2half(h23)));
  v[3] = __fmul_rn(v[3], __half2float(__high2half(h23)));
  const int dim = c % hd;
  if (dim >= hd - rd) {
    const float p = (float)pos[r];
    const int q0 = (dim - (hd - rd)) >> 1;
#pragma unroll
    for (int j = 0; j < 2; j++) {
      float sn, cs;
      sincosf(p * freqs[q0 + j], &sn, &cs);
      const float a = v[2 * j], b = v[2 * j + 1];
      // Explicit FMA grouping matches rope_pos's compiled code, which contracts a*s + b*c differently per architecture.
      const float sb = __fmul_rn(sn, b);
      v[2 * j] = __fmaf_rn(cs, a, -sb);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
      v[2 * j + 1] = __fmaf_rn(sn, a, __fmul_rn(cs, b));
#else
      v[2 * j + 1] = __fmaf_rn(cs, b, __fmul_rn(sn, a));
#endif
    }
  }
  const __nv_bfloat162 p01 = __floats2bfloat162_rn(v[0], v[1]), p23 = __floats2bfloat162_rn(v[2], v[3]);
  *(uint2 *)(q + (size_t)r * ldq + c) = make_uint2(*(const uint32_t *)&p01, *(const uint32_t *)&p23);
}
extern "C" __global__ void q_post_rope_bf16(const __half *s, int lds, const __half *svh, const float *freqs,
                                            const int *pos, __nv_bfloat16 *q, int rows, int cols, int ldq, int hd, int rd) {
  q_post_rope_body([&](int, size_t i, float(&v)[4]) {
    const uint2 rs = *(const uint2 *)(s + i);
    const __half2 s01 = *reinterpret_cast<const __half2 *>(&rs.x), s23 = *reinterpret_cast<const __half2 *>(&rs.y);
    v[0] = __half2float(__low2half(s01)), v[1] = __half2float(__high2half(s01)), v[2] = __half2float(__low2half(s23)), v[3] = __half2float(__high2half(s23));
  }, lds, svh, freqs, pos, q, rows, cols, ldq, hd, rd);
}

// [DS-P34] LUMA_PF_T16_FUSE: fused pack_f16 (strided f32 -> f16) + t16_pre (* suh, had128, -> f16) in one launch.
// Bit-exact to pack_f16 + t16_pre (explicit __float2half rounding + __fmul_rn). grid ceil(rows * cols / 128 / 4), block 128.
extern "C" __global__ void pack_t16_pre(const float *x, int ldx, __half *dst, const __half *suh, int cols, int rows) {
  pdl_entry();
  const int group = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, groups = cols >> 7, lane = threadIdx.x & 31;
  if (group >= rows * groups) return;
  const int r = group / groups, c = (group % groups) * 128 + lane;
  const size_t si = (size_t)r * ldx + c;
  const size_t di = (size_t)r * cols + c;
  float v[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float xv = __half2float(__float2half(x[si + j * 32]));
    v[j] = __fmul_rn(xv, __half2float(suh[c + j * 32]));
  }
  t16_had128_bfly(v, lane);
#pragma unroll
  for (int j = 0; j < 4; ++j) dst[di + j * 32] = __float2half(v[j] * 0.08838834764831845f);
}

// [DS-P37] LUMA_PF_ATTN_FUSE: fused fake_fp8(32-elem block) + pack_f16 + t16_pre for o_a (eliminates fake_fp8 pass over pb.o).
// Each j in 0..3 across the 32 lanes of a warp is one exact 32-element fake_fp8 block. Bit-exact to fake_fp8 + pack_f16 + t16_pre.
extern "C" __global__ void pack_t16_pre_fp8(const float *x, int ldx, __half *dst, const __half *suh, int cols, int rows) {
  pdl_entry();
  const int group = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, groups = cols >> 7, lane = threadIdx.x & 31;
  if (group >= rows * groups) return;
  const int r = group / groups, c = (group % groups) * 128 + lane;
  const size_t si = (size_t)r * ldx + c;
  const size_t di = (size_t)r * cols + c;
  float v[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float raw = x[si + j * 32];
    const float amax = fmaxf(warp_max(fabsf(raw)), 1e-4f);
    const float s = pow2_ceil(amax / 448.f);
    const float q = e4m3_round(fminf(fmaxf(raw / s, -448.f), 448.f)) * s;
    const float xv = __half2float(__float2half(q));
    v[j] = __fmul_rn(xv, __half2float(suh[c + j * 32]));
  }
  t16_had128_bfly(v, lane);
#pragma unroll
  for (int j = 0; j < 4; ++j) dst[di + j * 32] = __float2half(v[j] * 0.08838834764831845f);
}

// [DS-P37] LUMA_PF_ATTN_FUSE: fused round_bf16 + pack_f16 + t16_pre for o_b (eliminates round_bf16 pass over pb.r).
// Bit-exact to round_bf16 + pack_f16 + t16_pre.
extern "C" __global__ void pack_t16_pre_bf16(const float *x, int ldx, __half *dst, const __half *suh, int cols, int rows) {
  pdl_entry();
  const int group = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, groups = cols >> 7, lane = threadIdx.x & 31;
  if (group >= rows * groups) return;
  const int r = group / groups, c = (group % groups) * 128 + lane;
  const size_t si = (size_t)r * ldx + c;
  const size_t di = (size_t)r * cols + c;
  float v[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float xv = __half2float(__float2half(bf16r(x[si + j * 32])));
    v[j] = __fmul_rn(xv, __half2float(suh[c + j * 32]));
  }
  t16_had128_bfly(v, lane);
#pragma unroll
  for (int j = 0; j < 4; ++j) dst[di + j * 32] = __float2half(v[j] * 0.08838834764831845f);
}
