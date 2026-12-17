// [qwen4-35b] A layer's routed EXL3 mul1 experts in the batched prefill as grouped tensor-core products (QW_PF_M1G,
// qwen/prefill.rs `experts_inner`): per sub-batch of experts (their pick rows fitting the f32 rows buffer) m1g_gu,
// m1g_down and m1g_combine, instead of an f16 dequant, three cuBLAS products and three small kernels per expert (~68K
// launches for a 3,845-token prompt).
// The trellis is decoded straight into m16n8k16 B fragments: exllamav3's tile order is the tensor cores' (position
// p = 8 L + j: lane L, j = (r & 1) + 2 (r >> 3) + 4 (c >> 3) for input r, output c of the tile), so lane L's eight
// stream positions 8 L .. 8 L + 7 are its b0 / b1 of the tile's outputs 0-7 then 8-15, decoded with dequant_m1_f16's
// fp16 values (m1_value). Even K2 = 2 K only (K = 2..6 bits a weight: the 16-bit windows of the eight positions span
// 16 + 7 K <= 58 bits from an arbitrary bit, three words). Tiles: [expert in desc, first pick row, rows (<= 64), 0];
// desc per expert: gate, up, down bases and (gate type | down type << 32), a type >= 2000 the store's repacked
// layout (its tiles input-tile-major, words MSB first), else the file's (output-tile-major, bytes in stream order).
// Arithmetic: gather_h_t16_pre2's A rows, t16_post_gu_pre's epilogue, t16_post_scatter_add's epilogue into an f32 row
// per pick, each token's rows of the sub-batch added to out in pick order; the products in f32 on tensor cores.

#define M1G_BM 64
#define M1G_P 136  // A tile row pitch (halves): 128 + 8, ldmatrix rows on distinct banks
#define M1G_CP 132  // the epilogue's f32 row pitch: 128 + 4, the fragments' stores on 2-way banks
#define M1G_GU_SMEM (2 * M1G_BM * M1G_P * 2)  // 34,816 B: the gate and up A tiles (the epilogue's 33 KB of f32 rows alias them)
#define M1G_DN_SMEM (M1G_BM * M1G_CP * 4)     // 33,792 B: the epilogue's f32 rows (the A tile, 17 KB, aliases them)

// lane's two B fragments of a 16 x 16 tile (tw: its words): b[0], b[1] the tile's outputs 0-7, b[2], b[3] outputs 8-15
template <int K>
__device__ __forceinline__ void m1g_frag(const uint32_t *tw, bool rp, int lane, uint32_t (&b)[4]) {
  constexpr int NW = 8 * K, NB = 256 * K;
  const int s0 = (8 * lane + 1) * K - 16 + NB;  // unwrapped start of position 8 lane's window (lane 0 wraps)
  const int i0 = (s0 >> 5) % NW;
  const int i1 = i0 + 1 == NW ? 0 : i0 + 1, i2 = i1 + 1 == NW ? 0 : i1 + 1;
  uint32_t u0 = __ldg(tw + i0), u1 = __ldg(tw + i1), u2 = __ldg(tw + i2);
  if (!rp) {
    u0 = __byte_perm(u0, 0, 0x0123);
    u1 = __byte_perm(u1, 0, 0x0123);
    u2 = __byte_perm(u2, 0, 0x0123);
  }
  const int sh = s0 & 31;
  const uint64_t a = (uint64_t)u0 << 32 | u1, c = (uint64_t)u1 << 32 | u2;
  unsigned short v[8];
#pragma unroll
  for (int j = 0; j < 8; j++) {
    const int e = sh + 16 + j * K;  // the window's end, bits from word i0's top
    const uint32_t st = (uint32_t)(e <= 64 ? a >> (64 - e) : c >> (96 - e)) & 0xFFFFu;
    v[j] = __half_as_ushort(m1_value(st));
  }
#pragma unroll
  for (int q = 0; q < 4; q++) b[q] = (uint32_t)v[2 * q] | (uint32_t)v[2 * q + 1] << 16;
}

// tile (ti, tj) of a matrix with kt input tiles and nt output tiles (32 K bytes a tile)
template <int K>
__device__ __forceinline__ const uint32_t *m1g_tile(const unsigned char *w, bool rp, int ti, int tj, int kt, int nt) {
  return (const uint32_t *)(w + (rp ? (size_t)ti * nt + tj : (size_t)tj * kt + ti) * (32 * K));
}

// grid (inter / 128, tiles), block 256. A CTA: its tile's rows x 128 outputs of gate and up; warps 0-3 the gate's
// outputs 32 w .. 32 w + 31, warps 4-7 the up's. Per stage of 128 inputs the rows' gate and up A values
// (gather_h_t16_pre2's: f16(had128(x * suh) / sqrt(128))) go to smem, then per 16 inputs each warp decodes its two
// tiles and runs 4 m16 x 4 n8 products. Epilogue (t16_post_gu_pre's, through smem): the gate's rows had128 and svh,
// the up's, h = f16(bf16r(silu(g) u w)), times the down's suh, had128, f16 rows of h [pick row][inter].
template <int KG>
__device__ __forceinline__ void m1g_gu_body(const unsigned long long *desc, const int4 *tiles, const int *rows, const float *wrow,
                                            const __half *x, __half *h, unsigned long long tbd, int d, int inter, float lim) {
  extern __shared__ __align__(16) unsigned char m1g_sm[];
  __half(*As)[M1G_BM][M1G_P] = (__half(*)[M1G_BM][M1G_P])m1g_sm;  // [gate, up][row][input]
  float(*Cs)[M1G_CP] = (float(*)[M1G_CP])m1g_sm;
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
  const int4 tl = tiles[blockIdx.y];
  const int r0 = tl.y, nr = tl.z, n0 = blockIdx.x * 128;
  const unsigned long long *de = desc + 4 * tl.x;
  const unsigned char *wg = (const unsigned char *)de[0], *wu = (const unsigned char *)de[1], *wd = (const unsigned char *)de[2];
  const bool rp = (unsigned)de[3] >= 2000u;
  const size_t tbg = (size_t)(d / 16) * (inter / 16) * 32 * KG;
  const __half *suh_g = (const __half *)(wg + tbg), *suh_u = (const __half *)(wu + tbg);
  const int kt = d / 16, nt = inter / 16;
  const int grp = w >> 2, tj0 = (n0 + 32 * (w & 3)) / 16;
  const unsigned char *wm = grp ? wu : wg;
  float acc[4][4][4];
#pragma unroll
  for (int i = 0; i < 4; i++)
#pragma unroll
    for (int j = 0; j < 4; j++)
#pragma unroll
      for (int q = 0; q < 4; q++) acc[i][j][q] = 0.f;
  for (int k0 = 0; k0 < d; k0 += 128) {
    __syncthreads();
    // the stage's A rows: warp w rows 8 w .. 8 w + 7, gate and up
    for (int rr = 0; rr < 8; rr++) {
      const int r = 8 * w + rr;
      float vg[4], vu[4];
      if (r < nr) {
        const __half *xs = x + (size_t)rows[r0 + r] * d + k0 + lane;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float xv = __half2float(xs[j * 32]);
          vg[j] = __fmul_rn(xv, __half2float(suh_g[k0 + lane + j * 32]));
          vu[j] = __fmul_rn(xv, __half2float(suh_u[k0 + lane + j * 32]));
        }
        t16_had128_bfly(vg, lane);
        t16_had128_bfly(vu, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          As[0][r][lane + j * 32] = __float2half(vg[j] * 0.08838834764831845f);
          As[1][r][lane + j * 32] = __float2half(vu[j] * 0.08838834764831845f);
        }
      } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) As[0][r][lane + j * 32] = As[1][r][lane + j * 32] = __float2half(0.f);
      }
    }
    __syncthreads();
#pragma unroll 2
    for (int kk = 0; kk < 8; kk++) {
      const int ti = k0 / 16 + kk;
      uint32_t b0[4], b1[4];
      m1g_frag<KG>(m1g_tile<KG>(wm, rp, ti, tj0, kt, nt), rp, lane, b0);
      m1g_frag<KG>(m1g_tile<KG>(wm, rp, ti, tj0 + 1, kt, nt), rp, lane, b1);
#pragma unroll
      for (int mb = 0; mb < 4; mb++) {
        unsigned a[4];
        qa_ldsm4(a, &As[grp][16 * mb + (lane & 15)][16 * kk + 8 * (lane >> 4)]);
        qa_mma(acc[mb][0], a[0], a[1], a[2], a[3], b0[0], b0[1]);
        qa_mma(acc[mb][1], a[0], a[1], a[2], a[3], b0[2], b0[3]);
        qa_mma(acc[mb][2], a[0], a[1], a[2], a[3], b1[0], b1[1]);
        qa_mma(acc[mb][3], a[0], a[1], a[2], a[3], b1[2], b1[3]);
      }
    }
  }
  // epilogue: the gate's rows, then the up's, through Cs [row][output]
  float G[8][4];
  const __half *svh_g = suh_g + d, *svh_u = suh_u + d, *suh_d = (const __half *)(wd + tbd);
#pragma unroll
  for (int ph = 0; ph < 2; ph++) {
    __syncthreads();
    if (grp == ph) {
#pragma unroll
      for (int mb = 0; mb < 4; mb++)
#pragma unroll
        for (int nb = 0; nb < 4; nb++) {
          const int col = 32 * (w & 3) + 8 * nb + 2 * t;
          Cs[16 * mb + g][col] = acc[mb][nb][0];
          Cs[16 * mb + g][col + 1] = acc[mb][nb][1];
          Cs[16 * mb + g + 8][col] = acc[mb][nb][2];
          Cs[16 * mb + g + 8][col + 1] = acc[mb][nb][3];
        }
    }
    __syncthreads();
#pragma unroll
    for (int rr = 0; rr < 8; rr++) {
      const int r = 8 * w + rr;
      if (r >= nr) break;
      float v[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) v[j] = Cs[r][lane + j * 32];
      t16_had128_bfly(v, lane);
      if (ph == 0) {
#pragma unroll
        for (int j = 0; j < 4; ++j) G[rr][j] = fminf(v[j] * 0.08838834764831845f * __half2float(svh_g[n0 + lane + j * 32]), lim);
      } else {
        const float wt = wrow[r0 + r];
        float o[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int c = n0 + lane + j * 32;
          const float uv = fminf(fmaxf(v[j] * 0.08838834764831845f * __half2float(svh_u[c]), -lim), lim);
          const float gv = G[rr][j];
          const __half hv = __float2half(bf16r(gv / (1.f + expf(-gv)) * uv * wt));
          o[j] = __fmul_rn(__half2float(hv), __half2float(suh_d[c]));
        }
        t16_had128_bfly(o, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) h[(size_t)(r0 + r) * inter + n0 + lane + j * 32] = __float2half(o[j] * 0.08838834764831845f);
      }
    }
  }
}

// grid (d / 128, tiles), block 256. A CTA: its tile's rows x 128 outputs of the down; warp w the outputs 16 w ..
// 16 w + 15 (one tile) of the 4 m16 blocks, h rows as A in stages of 128 inputs. Epilogue (t16_post_scatter_add's,
// through smem): had128, / sqrt(128), * svh -> y [pick row - b0][d], f32 (an f16 row there moved the prefill's
// logits over 1,024 positions by KL 0.014, as much as rounding t16_post_scatter_add's values to f16 does).
template <int KD>
__device__ __forceinline__ void m1g_down_body(const unsigned long long *desc, const int4 *tiles, const __half *h, float *y,
                                              int b0, unsigned long long tbd, int d, int inter) {
  extern __shared__ __align__(16) unsigned char m1g_sm[];
  __half(*As)[M1G_P] = (__half(*)[M1G_P])m1g_sm;
  float(*Cs)[M1G_CP] = (float(*)[M1G_CP])m1g_sm;
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
  const int4 tl = tiles[blockIdx.y];
  const int r0 = tl.y, nr = tl.z, n0 = blockIdx.x * 128;
  const unsigned long long *de = desc + 4 * tl.x;
  const unsigned char *wd = (const unsigned char *)de[2];
  const bool rp = (unsigned)(de[3] >> 32) >= 2000u;
  const int kt = inter / 16, nt = d / 16, tj = n0 / 16 + w;
  float acc[4][2][4];
#pragma unroll
  for (int i = 0; i < 4; i++)
#pragma unroll
    for (int j = 0; j < 2; j++)
#pragma unroll
      for (int q = 0; q < 4; q++) acc[i][j][q] = 0.f;
  for (int k0 = 0; k0 < inter; k0 += 128) {
    __syncthreads();
    // the stage's A rows (h, already transformed): warp w rows 8 w .. 8 w + 7, 4 halves a lane
    for (int rr = 0; rr < 8; rr++) {
      const int r = 8 * w + rr;
      uint2 v = make_uint2(0u, 0u);
      if (r < nr) v = *(const uint2 *)(h + (size_t)(r0 + r) * inter + k0 + 4 * lane);
      *(uint2 *)&As[r][4 * lane] = v;
    }
    __syncthreads();
#pragma unroll 2
    for (int kk = 0; kk < 8; kk++) {
      uint32_t b[4];
      m1g_frag<KD>(m1g_tile<KD>(wd, rp, k0 / 16 + kk, tj, kt, nt), rp, lane, b);
#pragma unroll
      for (int mb = 0; mb < 4; mb++) {
        unsigned a[4];
        qa_ldsm4(a, &As[16 * mb + (lane & 15)][16 * kk + 8 * (lane >> 4)]);
        qa_mma(acc[mb][0], a[0], a[1], a[2], a[3], b[0], b[1]);
        qa_mma(acc[mb][1], a[0], a[1], a[2], a[3], b[2], b[3]);
      }
    }
  }
  __syncthreads();
#pragma unroll
  for (int mb = 0; mb < 4; mb++)
#pragma unroll
    for (int nb = 0; nb < 2; nb++) {
      const int col = 16 * w + 8 * nb + 2 * t;
      Cs[16 * mb + g][col] = acc[mb][nb][0];
      Cs[16 * mb + g][col + 1] = acc[mb][nb][1];
      Cs[16 * mb + g + 8][col] = acc[mb][nb][2];
      Cs[16 * mb + g + 8][col + 1] = acc[mb][nb][3];
    }
  __syncthreads();
  const __half *svh = (const __half *)(wd + tbd) + inter;
#pragma unroll
  for (int rr = 0; rr < 8; rr++) {
    const int r = 8 * w + rr;
    if (r >= nr) break;
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = Cs[r][lane + j * 32];
    t16_had128_bfly(v, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int c = n0 + lane + j * 32;
      y[(size_t)(r0 + r - b0) * d + c] = __fmul_rn(__fmul_rn(v[j], 0.08838834764831845f), __half2float(svh[c]));
    }
  }
}

// out[t] += the f32 rows of token t's picks in pick rows b0 .. b1 - 1 (y [pick row - b0][D]), in pick order: one
// sub-batch of a layer's grouped products (the old path added each expert's rows into out in turn). grid
// (ceil(D / 4 / 128), tokens), block 128
extern "C" __global__ void __launch_bounds__(128) m1g_combine(const float *__restrict__ y, const int *__restrict__ pos,
                                                              float *__restrict__ out, int K, int D, int b0, int b1) {
  pdl_entry();
  const int i4 = blockIdx.x * 128 + threadIdx.x;
  if (4 * i4 >= D) return;
  const int *pt = pos + (size_t)blockIdx.y * K;
  float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
  bool any = false;
  for (int k = 0; k < K; k++) {
    const int p = pt[k];
    if (p < b0 || p >= b1) continue;
    const float4 v = __ldg(reinterpret_cast<const float4 *>(y + (size_t)(p - b0) * D) + i4);
    s.x += v.x;
    s.y += v.y;
    s.z += v.z;
    s.w += v.w;
    any = true;
  }
  if (!any) return;
  float4 *o = reinterpret_cast<float4 *>(out + (size_t)blockIdx.y * D) + i4;
  float4 c = *o;
  c.x += s.x;
  c.y += s.y;
  c.z += s.z;
  c.w += s.w;
  *o = c;
}

#define M1G_K(K)                                                                                                        \
  extern "C" __global__ void __launch_bounds__(256) m1g_gu_k##K(const unsigned long long *desc, const int4 *tiles,     \
                                                               const int *rows, const float *wrow, const __half *x,   \
                                                               __half *h, unsigned long long tbd, int d, int inter,   \
                                                               float lim) {                                           \
    pdl_entry();                                                                                                        \
    m1g_gu_body<K>(desc, tiles, rows, wrow, x, h, tbd, d, inter, lim);                                                  \
  }                                                                                                                     \
  extern "C" __global__ void __launch_bounds__(256) m1g_down_k##K(const unsigned long long *desc, const int4 *tiles,   \
                                                                 const __half *h, float *y, int b0,                  \
                                                                 unsigned long long tbd, int d, int inter) {          \
    pdl_entry();                                                                                                        \
    m1g_down_body<K>(desc, tiles, h, y, b0, tbd, d, inter);                                                             \
  }
M1G_K(2)
M1G_K(3)
M1G_K(4)
M1G_K(5)
M1G_K(6)
