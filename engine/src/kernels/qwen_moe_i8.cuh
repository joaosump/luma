// [qwen4exp] batched prefill: routed experts on int8 tensor cores (qwen/prefill.rs `experts`).
//
// Adapted from Strata v0.2.12 src/prefill/moe_fused_iq.cu (MIT licence, Copyright (c) the Strata authors): the
// activation format, the load stage (raw words of a 32-value sub-block -> 32 int8 codebook values and their scales),
// the exact int32 -> float trick, the warp tiling and the epilogues. Luma additions: the store's repacked layouts
// (expert_fast.cuh) decoded to the same raw words, a tile list built on the host, f16 per-pick outputs summed per token
// in pick order (deterministic).
//
// Arithmetic. An activation block of 32 values is x = d_x a, a = round(x / d_x) in -127..127 (natural order; per 64
// values 64 codes then {d_0, d_1} f32 and 8 unused bytes: 80 bytes). A weight block of 32 (or 16) values is w = d_w q,
// q int8: the i-quants' codebook entries with their signs applied, IQ4's kvalues, Q2_0's code - 1. So
// sum w x = d_w d_x sum q a with |sum q a| < 2^22: the mma starts from 1.5 * 2^23 (its bits as C) and as_float(D) -
// 1.5 * 2^23 is the dot exactly. d_w is llama.cpp's: IQ2_S d (2 s + 1) / 8 per 16, IQ3_XXS d (2 s + 1) / 4, IQ4_XS
// d (s - 32), IQ4_NL / Q2_0 d.
//
// Tiling: 512 threads, 16 warps = 4 along 256 weight rows x 4 along 64 routed rows; warp (wf, wt): weight rows 64 wf..
// as four m16 tiles, rows 16 wt.. as two n8 tiles. Gate/up: an m16 tile is 8 features, gate rows 0-7 and up rows 8-15,
// so a lane holds gate and up of one feature (SwiGLU in registers; H to int8 per 32 features = one warp's). K in
// stages of 64: every thread decodes one 32-value sub-block of one weight row a stage (a stage ahead, double-buffered
// in shared memory); activations by cp.async four stages deep; fragments by ldmatrix.
//
// Activation modes (IM: a kernel's input, xq for gate|up, H for down; HM: the H gate|up writes; QW_PREFILL_AQ):
// 0 = int8 per 32 values (as above); 1 = per 16 values (per 64: 64 codes, then {d_0 .. d_3} f32, values 16 j ..;
// m16n8k16 pairs, each half's dot scaled by its own d_x); 2 = two planes, x = d_x a + d_r b, a as mode 0 and b the
// rounding residual x - d_x a quantized per 32 the same way into a second buffer (act2): two mmas per product.
#pragma once

namespace qi8 {
constexpr int AB = 80;
constexpr int MAGIC = 0x4B400000;
constexpr float MAGICF = 12582912.0f;
constexpr int WLD = 80;
constexpr int T_Q8_0 = 8, T_Q4_K = 12, T_Q5_K = 13, T_Q6_K = 14;
constexpr int T_IQ3_XXS = 18, T_IQ4_NL = 20, T_IQ2_S = 22, T_IQ4_XS = 23, T_Q2_0 = 42;

__host__ __device__ constexpr int qk(int t) { return (t == T_IQ4_NL || t == T_Q8_0) ? 32 : t == T_Q2_0 ? 64 : 256; }
__host__ __device__ constexpr int block_bytes(int t) {
  return t == T_Q8_0 ? 34 : t == T_Q4_K ? 144 : t == T_Q5_K ? 176 : t == T_Q6_K ? 210 :
         t == T_IQ2_S ? 82 : t == T_IQ3_XXS ? 98 : t == T_IQ4_XS ? 136 : 18;
}
__host__ __device__ constexpr bool per16(int t) { return t == T_IQ2_S || t == T_Q6_K; }
__host__ __device__ constexpr bool has_min(int t) { return t == T_Q4_K || t == T_Q5_K; }
__host__ __device__ constexpr bool has_kq(int t) { return t == T_Q8_0 || t == T_Q4_K || t == T_Q5_K || t == T_Q6_K; }
__host__ __device__ constexpr int raw_n(int t) { return has_kq(t) ? 9 : 5; }
__host__ __device__ constexpr int grid_bytes(int t) { return t == T_IQ2_S ? 1024 * 8 : t == T_IQ3_XXS ? 256 * 4 : 0; }
// tiling configs (QW_PREFILL_I8): NT threads, WW warps along WR = 64 WW weight rows (the rest along TR = 16 NT / 32 / WW
// routed rows), AST activation stages (3 for two-plane activations on 128 routed rows: shared memory). a: 512 / 4
// (256 x 64, 1 block an SM); b: 256 / 2 (128 x 64, 2 blocks an SM); c: 512 / 2 (128 x 128)
__host__ __device__ constexpr int tr_of(int nt, int ww) { return nt / 32 / ww * 16; }
__host__ __device__ constexpr int planes(int im) { return im == 2 ? 2 : 1; }
__host__ __device__ constexpr int ast_eff(int nt, int ww, int ast, int im) { return im == 2 && tr_of(nt, ww) >= 128 ? 3 : ast; }
__host__ __device__ constexpr int smem_bytes(int t, int nt, int ww, int ast, int im) {
  return 2 * 64 * ww * (WLD + 16 + (has_min(t) ? 8 : 0)) + ast_eff(nt, ww, ast, im) * tr_of(nt, ww) * AB * planes(im) + tr_of(nt, ww) * 4 + grid_bytes(t);
}

__device__ __forceinline__ void cp16(void *dst, const void *src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"((unsigned)__cvta_generic_to_shared(dst)), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
__device__ __forceinline__ void mma32(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
      : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(MAGIC));
}
__device__ __forceinline__ void mma16(int (&d)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
  asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%7,%7,%7};\n"
      : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
      : "r"(a0), "r"(a1), "r"(b0), "r"(MAGIC));
}
__device__ __forceinline__ float dotf(int d) { return __int_as_float(d) - MAGICF; }
__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], const void *p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"((unsigned)__cvta_generic_to_shared(p))
               : "memory");
}
__device__ __forceinline__ uint32_t ld16(const uint8_t *p) { return *(const uint16_t *)p; }
__device__ __forceinline__ uint32_t ld32(const uint8_t *p) { return ld16(p) | (ld16(p + 2) << 16); }
__device__ __forceinline__ float half_at(uint32_t w) { return __half2float(__ushort_as_half((unsigned short)w)); }
// 7 bits of signs, the 8th their parity
__device__ __forceinline__ uint32_t unpack_ksigns(uint32_t v) {
  v &= 0xFF;
  const uint32_t p = __popc(v) & 1;
  return (v ^ p << 7) * 0x01010101u;
}
// 8 bytes of a codebook entry with the sign byte s (broadcast) applied: bits 0-3 to qx, 4-7 to qy
__device__ __forceinline__ void signed8(uint32_t gx, uint32_t gy, uint32_t s, uint32_t &qx, uint32_t &qy) {
  const uint32_t m0 = __vcmpne4(s & 0x08040201u, 0), m1 = __vcmpne4(s & 0x80402010u, 0);
  qx = __vsub4(gx ^ m0, m0);
  qy = __vsub4(gy ^ m1, m1);
}
// 8 nibbles through the 16-entry int8 table kv (4 words): the low nibbles' values in lo, the high ones' in hi
__device__ __forceinline__ void table16(uint32_t q4, const uint32_t (&t)[4], uint32_t &lo, uint32_t &hi) {
  uint32_t tmp[2];
  const uint32_t sel = 0x32103210u | ((q4 & 0x88888888u) >> 1);
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const uint32_t sh = 16 * i;
    const uint32_t l = __byte_perm(t[0], t[1], q4 >> sh), h = __byte_perm(t[2], t[3], q4 >> sh);
    tmp[i] = __byte_perm(l, h, sel >> sh);
  }
  lo = __byte_perm(tmp[0], tmp[1], 0x6420);
  hi = __byte_perm(tmp[0], tmp[1], 0x7531);
}

// Pack 4 low-nibble bytes (each 0..15) into 16 bits (nibble i at bits 4*i..4*i+3), inverse of u4_expand.
__device__ __forceinline__ uint32_t pack4_u16(uint32_t lo4) {
  return (lo4 & 0x0Fu) | ((lo4 >> 4) & 0xF0u) | ((lo4 >> 8) & 0x0F00u) | ((lo4 >> 12) & 0xF000u);
}

// The raw words (Strata's load_unit layout) of the 32-value sub-block starting at column c0 of row r of a matrix of
// `rows` x k in format T: GGUF blocks (RP false) or the store's repacked layout (RP true, expert_fast.cuh).
template <int T, bool RP, int NW>
__device__ __forceinline__ void load_sub(const uint8_t *m, int rows, int k, int r, int c0, uint32_t (&w)[NW]) {
  if constexpr (!RP) {
    const uint8_t *bp = m + ((size_t)r * (k / qk(T)) + c0 / qk(T)) * block_bytes(T);
    const int ib = (c0 % qk(T)) / 32;
    if constexpr (T == T_Q8_0) {
#pragma unroll
      for (int i = 0; i < 8; ++i) w[i] = ld32(bp + 2 + 4 * i);
      w[8] = ld16(bp);
    } else if constexpr (T == T_Q4_K || T == T_Q5_K) {
      const uint8_t *qs_base = bp + (T == T_Q4_K ? 16 : 48) + 32 * (ib >> 1);
      const int sh = 4 * (ib & 1);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint32_t lo4 = (ld32(qs_base + 4 * j) >> sh) & 0x0F0F0F0Fu;
        const uint32_t hi4 = (ld32(qs_base + 16 + 4 * j) >> sh) & 0x0F0F0F0Fu;
        w[j] = pack4_u16(lo4) | (pack4_u16(hi4) << 16);
      }
      if constexpr (T == T_Q5_K) {
        uint32_t hb = 0u;
#pragma unroll
        for (int l = 0; l < 32; ++l) hb |= (uint32_t)((bp[16 + l] >> ib) & 1u) << l;
        w[4] = hb;
      }
      unsigned scw[3] = {ld32(bp + 4), ld32(bp + 8), ld32(bp + 12)};
      int sc, mn;
      k4_sc_mn(scw, ib, sc, mn);
      w[5] = ld32(bp);
      w[6] = (uint32_t)sc | ((uint32_t)mn << 16);
    } else if constexpr (T == T_Q6_K) {
      const int n = ib >> 2, qg = ib & 3;
      const uint8_t *ql_p = bp + 64 * n + 32 * (qg & 1);
      const uint8_t *qh_p = bp + 128 + 32 * n;
      const int ql_sh = 4 * (qg >> 1), qh_sh = 2 * qg;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint32_t lo4 = (ld32(ql_p + 4 * j) >> ql_sh) & 0x0F0F0F0Fu;
        const uint32_t hi4 = (ld32(ql_p + 16 + 4 * j) >> ql_sh) & 0x0F0F0F0Fu;
        w[j] = pack4_u16(lo4) | (pack4_u16(hi4) << 16);
      }
      uint32_t qh0 = 0u, qh1 = 0u;
#pragma unroll
      for (int l = 0; l < 16; ++l) {
        qh0 |= (uint32_t)((qh_p[l] >> qh_sh) & 3u) << (2 * l);
        qh1 |= (uint32_t)((qh_p[16 + l] >> qh_sh) & 3u) << (2 * l);
      }
      w[4] = qh0;
      w[5] = qh1;
      w[6] = ld16(bp + 208) | ((uint32_t)bp[192 + 2 * ib] << 16) | ((uint32_t)bp[192 + 2 * ib + 1] << 24);
    } else if constexpr (T == T_IQ2_S) {
      w[0] = ld32(bp + 2 + 4 * ib);
      w[1] = ld32(bp + 34 + 4 * ib);
      w[2] = ld16(bp) | ((uint32_t)bp[66 + ib] << 16) | ((uint32_t)bp[74 + ib] << 24);
    } else if constexpr (T == T_IQ3_XXS) {
      w[0] = ld32(bp + 2 + 8 * ib);
      w[1] = ld32(bp + 6 + 8 * ib);
      w[2] = ld32(bp + 66 + 4 * ib);
      w[3] = ld16(bp);
    } else if constexpr (T == T_IQ4_XS) {
#pragma unroll
      for (int q = 0; q < 4; ++q) w[q] = ld32(bp + 8 + 16 * ib + 4 * q);
      const uint32_t ls = ((bp[4 + ib / 2] >> (4 * (ib & 1))) & 15) | (((ld16(bp + 2) >> (2 * ib)) & 3) << 4);
      w[4] = ld16(bp) | (ls << 16);
    } else if constexpr (T == T_IQ4_NL) {
#pragma unroll
      for (int q = 0; q < 4; ++q) w[q] = ld32(bp + 2 + 4 * q);
      w[4] = ld16(bp);
    } else {  // Q2_0
      w[0] = ld32(bp + 2 + 8 * ib);
      w[1] = ld32(bp + 6 + 8 * ib);
      w[2] = ld16(bp);
    }
  } else {
    const int u = (c0 & 255) >> 5;
    if constexpr (T == T_Q8_0) {
      const int h = (c0 >> 5) & 1;
      const uint8_t *qs = m + ((size_t)r * (k / 64) + c0 / 64) * 64 + 8 * h;
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        w[q] = *(const uint32_t *)(qs + 16 * q);
        w[4 + q] = *(const uint32_t *)(qs + 16 * q + 4);
      }
      w[8] = ld16(m + (size_t)rows * k + ((size_t)r * (k / 32) + c0 / 32) * 2);
    } else if constexpr (T == T_Q4_K || T == T_Q5_K) {
      const size_t nb = k / 256, R = (size_t)rows * nb, bid = (size_t)r * nb + c0 / 256;
      const int ch = u >> 1, h = u & 1;
      const uint8_t *qs = m + ((size_t)r * (k / 64) + c0 / 64) * 32 + 4 * h;
#pragma unroll
      for (int q = 0; q < 4; ++q) w[q] = *(const uint32_t *)(qs + 8 * q);
      if constexpr (T == T_Q5_K) {
        uint32_t hb = 0u;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          const uint32_t qhw = *(const uint32_t *)(m + R * 128 + (bid * 4 + q) * 8 + 4 * (ch >> 1)) >> (4 * (ch & 1) + 2 * h);
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const uint32_t b = (qhw >> (8 * i)) & 3u;
            hb |= (b & 1u) << (4 * q + i);
            hb |= (b >> 1) << (16 + 4 * q + i);
          }
        }
        w[4] = hb;
      }
      const size_t ps = T == T_Q5_K ? R * 160 : R * 128;
      const size_t pd = T == T_Q5_K ? R * 172 : R * 140;
      const unsigned *scp = (const unsigned *)(m + ps + bid * 12);
      unsigned scw[3] = {scp[0], scp[1], scp[2]};
      int sc, mn;
      k4_sc_mn(scw, u, sc, mn);
      w[5] = *(const uint32_t *)(m + pd + bid * 4);
      w[6] = (uint32_t)sc | ((uint32_t)mn << 16);
    } else if constexpr (T == T_Q6_K) {
      const size_t nb = k / 256, R = (size_t)rows * nb, bid = (size_t)r * nb + c0 / 256;
      const int ch = u >> 1, h = u & 1;
      const uint8_t *qs = m + ((size_t)r * (k / 64) + c0 / 64) * 32 + 4 * h;
#pragma unroll
      for (int q = 0; q < 4; ++q) w[q] = *(const uint32_t *)(qs + 8 * q);
      uint32_t qh0 = 0u, qh1 = 0u;
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const uint32_t qhw = *(const uint32_t *)(m + R * 128 + (bid * 4 + q) * 16 + 4 * ch) >> (4 * h);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const uint32_t b = (qhw >> (8 * i)) & 15u;
          qh0 |= (b & 3u) << (2 * (4 * q + i));
          qh1 |= (b >> 2) << (2 * (4 * q + i));
        }
      }
      w[4] = qh0;
      w[5] = qh1;
      w[6] = ld16(m + R * 208 + bid * 2) | ((uint32_t)m[R * 192 + bid * 16 + 2 * u] << 16) | ((uint32_t)m[R * 192 + bid * 16 + 2 * u + 1] << 24);
    } else if constexpr (T == T_IQ2_S) {  // Q [rows][k/256][p][32 B] (4u + j: index low byte, 4u + 2 + j: signs of group p + 2j)
      const size_t nb = k / 256, R = (size_t)rows * nb, bid = (size_t)r * nb + c0 / 256;
      const uint32_t a = *(const uint32_t *)(m + bid * 64 + 4 * u), b = *(const uint32_t *)(m + bid * 64 + 32 + 4 * u);
      w[0] = __byte_perm(a, b, 0x5140);
      w[1] = __byte_perm(a, b, 0x7362);
      w[2] = ld16(m + R * 80 + bid * 2) | ((uint32_t)m[R * 64 + bid * 8 + u] << 16) | ((uint32_t)m[R * 72 + bid * 8 + u] << 24);
    } else if constexpr (T == T_IQ3_XXS) {  // I [rows][k/256][q][16 B] byte 2u + j = grid index q + 4j of sub-block u
      const size_t nb = k / 256, R = (size_t)rows * nb, bid = (size_t)r * nb + c0 / 256;
      const uint8_t *I = m + bid * 64 + 2 * u;
      const uint32_t x01 = ld16(I) | (ld16(I + 16) << 16), x23 = ld16(I + 32) | (ld16(I + 48) << 16);
      w[0] = __byte_perm(x01, x23, 0x6420);
      w[1] = __byte_perm(x01, x23, 0x7531);
      w[2] = *(const uint32_t *)(m + R * 64 + bid * 32 + 4 * u);
      w[3] = ld16(m + R * 96 + bid * 2);
    } else if constexpr (T == T_IQ4_XS || T == T_IQ4_NL) {
      // qs [rows][k/64][q][8 B]: weight 16 g + 4 q + i of a 64-chunk in byte q * 8 + 2 g + i / 2 (nibble i & 1); the
      // half h = (c0 / 32) & 1 of the chunk: bytes 4h..4h+3 of each q -> GGUF's qs word q (byte i: weight 4q + i low,
      // 16 + 4q + i high)
      const int h = (c0 >> 5) & 1;
      const uint8_t *qs = m + ((size_t)r * (k / 64) + c0 / 64) * 32 + 4 * h;
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const uint32_t x = *(const uint32_t *)(qs + 8 * q);
        const uint32_t L = x & 0x0F0F0F0Fu, H = (x >> 4) & 0x0F0F0F0Fu;
        w[q] = __byte_perm(L, H, 0x5140) | (__byte_perm(L, H, 0x7362) << 4);
      }
      if constexpr (T == T_IQ4_NL) {
        w[4] = ld16(m + (size_t)rows * k / 2 + ((size_t)r * (k / 32) + c0 / 32) * 2);
      } else {
        const uint8_t *hd = m + (size_t)rows * k / 2 + ((size_t)r * (k / 256) + c0 / 256) * 8;
        const uint32_t ls = ((hd[4 + u / 2] >> (4 * (u & 1))) & 15) | (((ld16(hd + 2) >> (2 * u)) & 3) << 4);
        w[4] = ld16(hd) | (ls << 16);
      }
    } else {  // Q2_0: codes [rows][k/256][q][4 blocks] u32 (byte i bits 2s: weight 16 s + 4 q + i), partial last x-block
      const int nb = k / 64, b = c0 / 64, h = (c0 >> 5) & 1, nt = min(4, nb - b / 4 * 4);
      const uint8_t *cb = m + (size_t)r * nb * 16 + (b / 4) * 64 + (b % 4) * 4;
      uint32_t c[8];
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const uint32_t v = *(const uint32_t *)(cb + q * 4 * nt);
        c[q] = (v >> (4 * h)) & 0x03030303u;          // weights 4q..4q+3 of the half
        c[4 + q] = (v >> (4 * h + 2)) & 0x03030303u;  // weights 16 + 4q..
      }
      // GGUF's qs bytes: byte j holds weights 4j..4j+3 at bits 2i
      uint32_t by[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const uint32_t x = c[j];
        by[j] = (x & 3) | ((x >> 6) & 0xC) | ((x >> 12) & 0x30) | ((x >> 18) & 0xC0);
      }
      w[0] = by[0] | by[1] << 8 | by[2] << 16 | by[3] << 24;
      w[1] = by[4] | by[5] << 8 | by[6] << 16 | by[7] << 24;
      w[2] = ld16(m + (size_t)rows * nb * 16 + ((size_t)r * nb + b) * 2);
    }
  }
}

// The sub-block as 32 int8 (q[0..7], natural order) and its scales (s0: values 0-15, s1: 16-31; m0 for Q4_K/Q5_K)
template <int T, int NW>
__device__ __forceinline__ void convert(const uint32_t (&w)[NW], const uint8_t *grid, const uint32_t (&kv)[4], uint32_t (&q)[8], float &s0,
                                        float &s1, float &m0) {
  m0 = 0.0f;
  if constexpr (T == T_Q8_0) {
#pragma unroll
    for (int i = 0; i < 8; ++i) q[i] = w[i];
    s0 = s1 = half_at(w[8]);
  } else if constexpr (T == T_Q4_K || T == T_Q5_K) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      uint32_t ql = u4_expand(w[j] & 0xFFFFu);
      uint32_t qh_v = u4_expand(w[j] >> 16);
      if constexpr (T == T_Q5_K) {
        ql |= ((((w[4] >> (4 * j)) & 15u) * 0x00204081u) & 0x01010101u) << 4;
        qh_v |= ((((w[4] >> (16 + 4 * j)) & 15u) * 0x00204081u) & 0x01010101u) << 4;
      }
      q[j] = ql;
      q[4 + j] = qh_v;
    }
    s0 = s1 = half_at(w[5]) * (float)(w[6] & 0xFFFFu);
    m0 = half_at(w[5] >> 16) * (float)(w[6] >> 16);
  } else if constexpr (T == T_Q6_K) {
    auto expand2 = [](uint32_t b8) -> uint32_t {
      return ((b8 & 0x03u) | ((b8 & 0x0Cu) << 6) | ((b8 & 0x30u) << 12) | ((b8 & 0xC0u) << 18)) << 4;
    };
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint32_t ql = u4_expand(w[j] & 0xFFFFu) | expand2((w[4] >> (8 * j)) & 0xFFu);
      const uint32_t qh_v = u4_expand(w[j] >> 16) | expand2((w[5] >> (8 * j)) & 0xFFu);
      q[j] = __vsub4(ql, 0x20202020u);
      q[4 + j] = __vsub4(qh_v, 0x20202020u);
    }
    const float d = half_at(w[6]);
    s0 = d * (float)(int8_t)((w[6] >> 16) & 0xFFu);
    s1 = d * (float)(int8_t)(w[6] >> 24);
  } else if constexpr (T == T_IQ2_S) {
    const uint2 *g = (const uint2 *)grid;
    const uint32_t qh = (w[2] >> 16) & 255;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
      const uint2 e = g[((w[0] >> (8 * l)) & 255) | ((qh << (8 - 2 * l)) & 0x300)];
      signed8(e.x, e.y, ((w[1] >> (8 * l)) & 255) * 0x01010101u, q[2 * l], q[2 * l + 1]);
    }
    const float d = half_at(w[2]);
    const uint32_t sc = w[2] >> 24;
    s0 = d * (float)(2 * (sc & 15) + 1) * 0.125f;
    s1 = d * (float)(2 * (sc >> 4) + 1) * 0.125f;
  } else if constexpr (T == T_IQ3_XXS) {
    const uint32_t *g = (const uint32_t *)grid;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
      const uint32_t i0 = (w[l >> 1] >> (16 * (l & 1))) & 255, i1 = (w[l >> 1] >> (16 * (l & 1) + 8)) & 255;
      signed8(g[i0], g[i1], unpack_ksigns(w[2] >> (7 * l)), q[2 * l], q[2 * l + 1]);
    }
    s0 = s1 = half_at(w[3]) * (float)(2 * (w[2] >> 28) + 1) * 0.25f;
  } else if constexpr (T == T_IQ4_XS || T == T_IQ4_NL) {
#pragma unroll
    for (int k = 0; k < 4; ++k) table16(w[k], kv, q[k], q[4 + k]);
    s0 = s1 = T == T_IQ4_XS ? half_at(w[4]) * (float)((int)(w[4] >> 16) - 32) : half_at(w[4]);
  } else {  // Q2_0: code - 1 via a byte table {-1, 0, 1, 2}
#pragma unroll
    for (int h = 0; h < 4; ++h) {
      const uint32_t c = (w[h >> 1] >> (16 * (h & 1))) & 0xFFFF;
      const uint32_t qe = __byte_perm(0x020100FFu, 0x020100FFu, c & 0x7777);
      const uint32_t qo = __byte_perm(0x020100FFu, 0x020100FFu, (c >> 2) & 0x7777);
      q[2 * h] = __byte_perm(qe, qo, 0x5140);
      q[2 * h + 1] = __byte_perm(qe, qo, 0x7362);
    }
    s0 = s1 = half_at(w[2]);
  }
}

template <int T, int NW>
__device__ __forceinline__ void convert(const uint32_t (&w)[NW], const uint8_t *grid, const uint32_t (&kv)[4], uint32_t (&q)[8], float &s0,
                                        float &s1) {
  float m0;
  convert<T>(w, grid, kv, q, s0, s1, m0);
}

// One block = (a tile of up to TR rows of one expert, WR weight rows). GU: gate / up rows of WR / 2 features against
// the rows' tokens' activations (xq [token][K / 64][AB] in mode IM, act2 its second plane), SwiGLU times the row's
// route weight, H in mode HM per 32 features into hq [row][I / 64][AB] (hq2 its second plane). !GU: down rows against
// H (mode IM), f16 (clamped) into dm [row][D].
// tiles[blockIdx.y] = (expert's descriptor, first row, rows); blockIdx.x = the weight-row block.
template <int WT, bool RP, bool GU, int NT, int WW, int AST, int IM, int HM>
__device__ __forceinline__ void moe_body(const QwpExp *__restrict__ desc, const int4 *__restrict__ tiles, const uint8_t *__restrict__ act,
                                         const uint8_t *__restrict__ act2, const int *__restrict__ src, const float *__restrict__ wrow,
                                         uint8_t *__restrict__ hq, uint8_t *__restrict__ hq2, __half *__restrict__ dm, int D, int I) {
  constexpr int WR = 64 * WW, TR = tr_of(NT, WW), ASTAGES = ast_eff(NT, WW, AST, IM), NP = planes(IM), RS = AB * NP;
  const int K = GU ? D : I;          // values per weight row
  const int NS = K / 64;             // stages
  const int ACT_LD = NS * AB;        // bytes per activation row (of a plane)
  extern __shared__ __align__(16) uint8_t smem[];
  uint8_t *wt = smem;                                         // [2][WR][WLD] decoded int8 weights
  float *ws = (float *)(smem + 2 * WR * WLD);                 // [2][WR][4] their scales per 16 values
  float *wm = has_min(WT) ? (ws + 2 * WR * 4) : nullptr;      // [2][WR][2] per-32 dmin*m for Q4_K / Q5_K
  uint8_t *stages = (uint8_t *)(ws + 2 * WR * (has_min(WT) ? 6 : 4));  // [ASTAGES][TR][RS] activations (the planes side by side)
  int *srow = (int *)(stages + ASTAGES * TR * RS);            // [TR] the activation row of each tile row
  uint8_t *sgrid = (uint8_t *)(srow + TR);                    // the codebook
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, tig = lane & 3;
  const int wf = warp % WW, nb0 = 16 * (warp / WW);
  if constexpr (grid_bytes(WT) > 0) {
    const uint32_t *gs = WT == T_IQ2_S ? (const uint32_t *)iq2s_grid : (const uint32_t *)iq3xxs_grid;
    for (int i = tid; i < grid_bytes(WT) / 4; i += NT) ((uint32_t *)sgrid)[i] = gs[i];
  }
  const uint32_t kv[4] = {IQ4_T0, IQ4_T1, IQ4_T2, IQ4_T3};
  const int4 tl = tiles[blockIdx.y];
  const QwpExp e = desc[tl.x];
  const int row0 = tl.y, nrows = tl.z, fb = blockIdx.x, rbase = fb * WR;
  const int lm = lane >> 3, l8 = lane & 7;
  const int a_off = (64 * wf + 8 * (lm & 1) + l8) * WLD + 16 * (lm >> 1);
  const int b_off = (nb0 + 8 * (lm >> 1) + l8) * RS + 16 * (lm & 1);
  // this thread's decode unit (the first 2 WR threads): local weight row ur, sub-block uj of each stage
  const bool dec = tid < 2 * WR;
  const int ur = dec ? tid >> 1 : 0, uj = tid & 1;
  const uint8_t *mat;
  int mrows, mr;
  if (GU) {  // feature (WR / 2) fb + 8 (ur >> 4) + (ur & 7); its up row when bit 3 is set
    mat = (const uint8_t *)((ur & 8) ? e.u : e.g);
    mrows = I;
    mr = fb * (WR / 2) + 8 * (ur >> 4) + (ur & 7);
  } else {
    mat = (const uint8_t *)e.d;
    mrows = D;
    mr = rbase + ur;
  }
  // GGUF blocks: from the row's first block on
  if (!RP) {
    mat += (size_t)mr * (K / qk(WT)) * block_bytes(WT);
    mr = 0;
  }
  if (tid < TR) srow[tid] = tid < nrows ? (GU ? src[row0 + tid] : row0 + tid) : -1;
  __syncthreads();  // srow, the codebook
  auto load_act = [&](int s) {
    uint8_t *st = stages + (s % ASTAGES) * TR * RS;
    for (int c = tid; c < TR * 5 * NP; c += NT) {
      const int r = c / (5 * NP), q = c % (5 * NP), pl = q / 5, qq = q % 5;
      if (r < nrows) cp16(st + r * RS + pl * AB + qq * 16, (pl ? act2 : act) + (size_t)srow[r] * ACT_LD + s * AB + qq * 16);
    }
  };
  auto put = [&](const uint32_t (&raw)[raw_n(WT)], int buf) {
    if (!dec) return;
    uint32_t q[8];
    float s0, s1, m0;
    convert<WT>(raw, sgrid, kv, q, s0, s1, m0);
    uint4 *d = (uint4 *)(wt + buf * WR * WLD + ur * WLD + 32 * uj);
    d[0] = make_uint4(q[0], q[1], q[2], q[3]);
    d[1] = make_uint4(q[4], q[5], q[6], q[7]);
    *(float2 *)(ws + buf * WR * 4 + ur * 4 + 2 * uj) = make_float2(s0, s1);
    if constexpr (has_min(WT)) wm[buf * WR * 2 + ur * 2 + uj] = m0;
  };
#pragma unroll
  for (int s = 0; s < ASTAGES - 1; ++s) {
    if (s < NS) load_act(s);
    cp_commit();
  }
  uint32_t raw[raw_n(WT)] = {};
  if (dec) load_sub<WT, RP>(mat, mrows, K, mr, 32 * uj, raw);
  put(raw, 0);
  if (dec && NS > 1) load_sub<WT, RP>(mat, mrows, K, mr, 64 + 32 * uj, raw);
  const bool on0 = nb0 < nrows, on1 = nb0 + 8 < nrows;
  float acc[4][2][4];
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int n = 0; n < 2; ++n)
#pragma unroll
      for (int q = 0; q < 4; ++q) acc[i][n][q] = 0.0f;
  for (int s = 0; s < NS; ++s) {
    cp_wait<ASTAGES - 2>();
    __syncthreads();
    if (s + ASTAGES - 1 < NS) load_act(s + ASTAGES - 1);
    cp_commit();
    if (on0) {
      const uint8_t *W = wt + (s & 1) * WR * WLD;
      const float *S = ws + (s & 1) * WR * 4;
      const uint8_t *sa = stages + (s % ASTAGES) * TR * RS;
      // [n8 tile][column 2 tig + cc]: the routed row's scales (per 16: four; else two; the second plane's two are read
      // from shared memory where used: registers)
      float4 dx[2][2];
#pragma unroll
      for (int n = 0; n < 2; ++n)
#pragma unroll
        for (int cc = 0; cc < 2; ++cc) {
          const uint8_t *rp = sa + (nb0 + 8 * n + 2 * tig + cc) * RS + 64;
          if constexpr (IM == 1) {
            dx[n][cc] = *(const float4 *)rp;
          } else {
            const float2 x = *(const float2 *)rp;
            dx[n][cc] = make_float4(x.x, x.y, 0.0f, 0.0f);
          }
        }
      // the second plane's scale of tile n, column 2 tig + cc, half h
      auto dx2 = [&](int n, int cc, int h) {
        return *(const float *)(sa + (nb0 + 8 * n + 2 * tig + cc) * RS + 64 + AB + 4 * h);
      };
#pragma unroll
      for (int h = 0; h < 2; ++h) {  // the stage's two 32-value halves
        uint32_t bq[4], bq2[4];      // {n0 bytes 0-15, n0 16-31, n1 0-15, n1 16-31} (bq2: the second plane)
        ldsm4(bq, sa + b_off + 32 * h);
        if constexpr (IM == 2) ldsm4(bq2, sa + b_off + AB + 32 * h);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          uint32_t a[4];  // {rows g, g + 8} x {bytes 0-15, 16-31}
          ldsm4(a, W + a_off + 16 * i * WLD + 32 * h);
          const float2 swa = *(const float2 *)(S + (64 * wf + 16 * i + g) * 4 + 2 * h);
          const float2 swb = *(const float2 *)(S + (64 * wf + 16 * i + 8 + g) * 4 + 2 * h);
#pragma unroll
          for (int n = 0; n < 2; ++n) {
            if (n == 1 && !on1) break;
            if constexpr (per16(WT) || IM == 1) {
              int d0[4], d1[4];
              mma16(d0, a[0], a[1], bq[2 * n]);
              mma16(d1, a[2], a[3], bq[2 * n + 1]);
#pragma unroll
              for (int q = 0; q < 4; ++q) {
                const float w0 = q < 2 ? swa.x : swb.x, w1 = q < 2 ? swa.y : swb.y;
                const float4 x = dx[n][q & 1];
                if constexpr (IM == 1) {
                  acc[i][n][q] = fmaf(w1 * (h ? x.w : x.y), dotf(d1[q]), fmaf(w0 * (h ? x.z : x.x), dotf(d0[q]), acc[i][n][q]));
                } else {
                  const float v = fmaf(w1, dotf(d1[q]), w0 * dotf(d0[q]));
                  acc[i][n][q] = fmaf(h ? x.y : x.x, v, acc[i][n][q]);
                }
              }
              if constexpr (IM == 2) {
                mma16(d0, a[0], a[1], bq2[2 * n]);
                mma16(d1, a[2], a[3], bq2[2 * n + 1]);
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                  const float v = fmaf(q < 2 ? swa.y : swb.y, dotf(d1[q]), (q < 2 ? swa.x : swb.x) * dotf(d0[q]));
                  acc[i][n][q] = fmaf(dx2(n, q & 1, h), v, acc[i][n][q]);
                }
              }
            } else {
              int d[4];
              mma32(d, a, bq[2 * n], bq[2 * n + 1]);
#pragma unroll
              for (int q = 0; q < 4; ++q) {
                const float p = (q < 2 ? swa.x : swb.x) * (h ? dx[n][q & 1].y : dx[n][q & 1].x);
                acc[i][n][q] = fmaf(p, dotf(d[q]), acc[i][n][q]);
              }
              if constexpr (has_min(WT)) {
                const float mwa = wm[(s & 1) * WR * 2 + (64 * wf + 16 * i + g) * 2 + h];
                const float mwb = wm[(s & 1) * WR * 2 + (64 * wf + 16 * i + 8 + g) * 2 + h];
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                  const float mw = q < 2 ? mwa : mwb;
                  const float sx = *(const float *)(sa + (nb0 + 8 * n + 2 * tig + (q & 1)) * RS + 72 + 4 * h);
                  acc[i][n][q] = fmaf(-mw, sx, acc[i][n][q]);
                }
              }
              if constexpr (IM == 2) {
                mma32(d, a, bq2[2 * n], bq2[2 * n + 1]);
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                  const float p = (q < 2 ? swa.x : swb.x) * dx2(n, q & 1, h);
                  acc[i][n][q] = fmaf(p, dotf(d[q]), acc[i][n][q]);
                }
              }
            }
          }
        }
      }
    }
    // the next stage's weights into the other buffer (read after the next barrier), the one after into registers
    if (s + 1 < NS) {
      put(raw, (s + 1) & 1);
      if (dec && s + 2 < NS) load_sub<WT, RP>(mat, mrows, K, mr, 64 * (s + 2) + 32 * uj, raw);
    }
  }
  if (!on0) return;
  if (GU) {
    // SwiGLU of feature (WR / 2) fb + 32 wf + 8 i + g, tile rows nb0 + 8 n + 2 tig + c, times the row's route weight;
    // H to int8 per row over the warp's 32 features (one 32-value half of a down stage) in mode HM
    const int blk = WW * fb + wf, hh = blk & 1;
#pragma unroll
    for (int n = 0; n < 2; ++n) {
      if (n == 1 && !on1) break;
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        const int r = nb0 + 8 * n + 2 * tig + c;
        const float rw = r < nrows ? wrow[row0 + r] : 0.0f;
        const size_t ro = (size_t)(row0 + r) * (I / 64 * AB) + (blk >> 1) * AB;
        float h[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float gt = acc[i][n][c], up = acc[i][n][2 + c];
          h[i] = gt / (1.0f + __expf(-gt)) * up * rw;
        }
        if constexpr (HM == 1) {  // features 0-15 of the warp's 32 are i = 0, 1; 16-31 i = 2, 3
          float a0 = fmaxf(fabsf(h[0]), fabsf(h[1])), a1 = fmaxf(fabsf(h[2]), fabsf(h[3]));
#pragma unroll
          for (int o = 4; o < 32; o <<= 1) {
            a0 = fmaxf(a0, __shfl_xor_sync(0xffffffffu, a0, o));
            a1 = fmaxf(a1, __shfl_xor_sync(0xffffffffu, a1, o));
          }
          const float i0 = a0 > 0.0f ? 127.0f / a0 : 0.0f, i1 = a1 > 0.0f ? 127.0f / a1 : 0.0f;
          if (r < nrows) {
            uint8_t *o = hq + ro;
#pragma unroll
            for (int i = 0; i < 4; ++i) o[32 * hh + 8 * i + g] = (uint8_t)(int8_t)__float2int_rn(h[i] * (i < 2 ? i0 : i1));
            if (g == 0) *(float2 *)(o + 64 + 8 * hh) = make_float2(a0 / 127.0f, a1 / 127.0f);
          }
        } else {
          float am = 0.0f;
#pragma unroll
          for (int i = 0; i < 4; ++i) am = fmaxf(am, fabsf(h[i]));
#pragma unroll
          for (int o = 4; o < 32; o <<= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
          const float inv = am > 0.0f ? 127.0f / am : 0.0f;
          int qa[4];
#pragma unroll
          for (int i = 0; i < 4; ++i) qa[i] = __float2int_rn(h[i] * inv);
          if (r < nrows) {
            uint8_t *o = hq + ro;
#pragma unroll
            for (int i = 0; i < 4; ++i) o[32 * hh + 8 * i + g] = (uint8_t)(int8_t)qa[i];
            if (g == 0) *(float *)(o + 64 + 4 * hh) = am / 127.0f;
          }
          if constexpr (has_kq(WT) && HM == 0) {
            int sq = qa[0] + qa[1] + qa[2] + qa[3];
#pragma unroll
            for (int o = 4; o < 32; o <<= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
            if (r < nrows && g == 0) *(float *)(hq + ro + 72 + 4 * hh) = (float)sq * (am / 127.0f);
          }
          if constexpr (HM == 2) {  // the rounding residual, quantized the same way into the second plane
            const float da = am / 127.0f;
            float rr[4], bm = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
              rr[i] = h[i] - (float)qa[i] * da;
              bm = fmaxf(bm, fabsf(rr[i]));
            }
#pragma unroll
            for (int o = 4; o < 32; o <<= 1) bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, o));
            const float ib = bm > 0.0f ? 127.0f / bm : 0.0f;
            if (r < nrows) {
              uint8_t *o = hq2 + ro;
#pragma unroll
              for (int i = 0; i < 4; ++i) o[32 * hh + 8 * i + g] = (uint8_t)(int8_t)__float2int_rn(rr[i] * ib);
              if (g == 0) *(float *)(o + 64 + 4 * hh) = bm / 127.0f;
            }
          }
        }
      }
    }
  } else {
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
      for (int n = 0; n < 2; ++n) {
        if (n == 1 && !on1) break;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          const int r = nb0 + 8 * n + 2 * tig + (q & 1);
          if (r < nrows)
            dm[(size_t)(row0 + r) * D + rbase + 64 * wf + 16 * i + 8 * (q >> 1) + g] = __float2half_rn(fminf(fmaxf(acc[i][n][q], -65504.0f), 65504.0f));
        }
      }
  }
}

// ---------------------------------------------------------------- QP-02 + QP-03 optimized kernels (bit-exact)
// 4-thread-per-weight-row superblock loader for GGUF IQ2_S (82 B), IQ3_XXS (98 B), and IQ4_NL (8 x 18 B = 144 B = 36 u32):
// loads all 256 weights (4 K-stages) once per superblock with contiguous 16-byte accesses across the 4 threads q4 = 0..3.
template <int T, int N>
__device__ __forceinline__ void load_sb_q4(const uint8_t *m, int sb, int q4, uint32_t (&raw)[N]) {
  if constexpr (T == T_IQ2_S) {
    const uint8_t *bp = m + (size_t)sb * 82;
    raw[0] = ld32(bp + 2 + 4 * q4);
    raw[1] = ld32(bp + 18 + 4 * q4);
    raw[2] = ld32(bp + 34 + 4 * q4);
    raw[3] = ld32(bp + 50 + 4 * q4);
    raw[4] = ld32(bp + 66 + 4 * q4);
    raw[5] = q4 == 0 ? ld16(bp) : 0u;
  } else if constexpr (T == T_IQ3_XXS) {
    const uint8_t *bp = m + (size_t)sb * 98;
    raw[0] = ld32(bp + 2 + 4 * q4);
    raw[1] = ld32(bp + 18 + 4 * q4);
    raw[2] = ld32(bp + 34 + 4 * q4);
    raw[3] = ld32(bp + 50 + 4 * q4);
    raw[4] = ld32(bp + 66 + 4 * q4);
    raw[5] = ld32(bp + 82 + 4 * q4);
    raw[6] = q4 == 0 ? ld16(bp) : 0u;
  } else if constexpr (T == T_IQ4_NL && N >= 9) {
    const uint32_t *bp32 = reinterpret_cast<const uint32_t *>(m + (size_t)sb * 144);
#pragma unroll
    for (int k = 0; k < 9; ++k) raw[k] = bp32[4 * k + q4];
  }
}

// Decode 16 int8 weights (q[0..3]) and their scale sc for quarter q4 (uj = q4 >> 1, qh_half = q4 & 1) of stage st in 0..3.
template <int T, int N>
__device__ __forceinline__ void convert_sb_q4(const uint32_t (&raw)[N], int st, int lane, int q4, const uint8_t *grid,
                                              const uint32_t (&kv)[4], uint32_t (&q)[4], float &sc) {
  const int grp4 = lane & ~3, uj = q4 >> 1, qh_half = q4 & 1;
  const int ib = 2 * st + uj;
  if constexpr (T == T_IQ2_S) {
    const int src_ib = grp4 | (ib & 3);
    const uint32_t w0 = __shfl_sync(0xffffffffu, st < 2 ? raw[0] : raw[1], src_ib);
    const uint32_t w1 = __shfl_sync(0xffffffffu, st < 2 ? raw[2] : raw[3], src_ib);
    const uint32_t qh_w = __shfl_sync(0xffffffffu, raw[4], grp4 | (st >> 1));
    const uint32_t sc_w = __shfl_sync(0xffffffffu, raw[4], grp4 | (2 + (st >> 1)));
    const uint32_t d16 = __shfl_sync(0xffffffffu, raw[5], grp4);
    const uint32_t qh_b = (qh_w >> (8 * (ib & 3))) & 0xFFu;
    const uint32_t sc_b = (sc_w >> (8 * (ib & 3))) & 0xFFu;
    const uint2 *g = (const uint2 *)grid;
    const uint32_t w0_h = w0 >> (16 * qh_half);
    const uint32_t w1_h = w1 >> (16 * qh_half);
    const uint32_t qh_h = qh_b >> (4 * qh_half);
    const uint2 e0 = g[(w0_h & 255u) | ((qh_h << 8) & 0x300u)];
    signed8(e0.x, e0.y, (w1_h & 255u) * 0x01010101u, q[0], q[1]);
    const uint2 e1 = g[((w0_h >> 8) & 255u) | ((qh_h << 6) & 0x300u)];
    signed8(e1.x, e1.y, ((w1_h >> 8) & 255u) * 0x01010101u, q[2], q[3]);
    sc = half_at(d16) * (float)(2 * ((sc_b >> (4 * qh_half)) & 15u) + 1) * 0.125f;
  } else if constexpr (T == T_IQ3_XXS) {
    const uint32_t w_idx = st == 0 ? raw[0] : (st == 1 ? raw[1] : (st == 2 ? raw[2] : raw[3]));
    const uint32_t w2 = __shfl_sync(0xffffffffu, st < 2 ? raw[4] : raw[5], grp4 | (ib & 3));
    const uint32_t d16 = __shfl_sync(0xffffffffu, raw[6], grp4);
    const uint32_t *g = (const uint32_t *)grid;
    const uint32_t sh = 14 * qh_half;
    signed8(g[w_idx & 255u], g[(w_idx >> 8) & 255u], unpack_ksigns(w2 >> sh), q[0], q[1]);
    signed8(g[(w_idx >> 16) & 255u], g[(w_idx >> 24) & 255u], unpack_ksigns(w2 >> (sh + 7)), q[2], q[3]);
    sc = half_at(d16) * (float)(2 * (w2 >> 28) + 1) * 0.25f;
  } else if constexpr (T == T_IQ4_NL && N >= 9) {
    // Stage st occupies 9 consecutive words W[9*st .. 9*st + 8] inside the 36-word superblock (144 B).
    // Since 9*st = 4*(2*st) + st, those 9 words span 3 register groups (v0, v1, v2) across the 4 lanes.
    const uint32_t v0 = st == 0 ? raw[0] : (st == 1 ? raw[2] : (st == 2 ? raw[4] : raw[6]));
    const uint32_t v1 = st == 0 ? raw[1] : (st == 1 ? raw[3] : (st == 2 ? raw[5] : raw[7]));
    const uint32_t v2 = st == 0 ? raw[2] : (st == 1 ? raw[4] : (st == 2 ? raw[6] : raw[8]));
    const int src = grp4 | ((q4 + st) & 3);
    const uint32_t s0 = __shfl_sync(0xffffffffu, v0, src);
    const uint32_t s1 = __shfl_sync(0xffffffffu, v1, src);
    const uint32_t s2 = __shfl_sync(0xffffffffu, v2, src);
    const uint32_t u0 = (q4 + st < 4) ? s0 : s1;                  // lane q4 holds W[9*st + q4] (j = 0..3)
    const uint32_t u1 = (q4 + st < 4) ? s1 : s2;                  // lane q4 holds W[9*st + 4 + q4] (j = 4..7)
    const uint32_t u2 = __shfl_sync(0xffffffffu, v2, grp4 | st);  // all lanes hold W[9*st + 8] (j = 8)
    const uint32_t j0 = __shfl_sync(0xffffffffu, u0, grp4);       // W[9*st + 0]
    const uint32_t j4 = __shfl_sync(0xffffffffu, u1, grp4);       // W[9*st + 4]
    const uint32_t a0 = __shfl_sync(0xffffffffu, u0, grp4 | (2 * qh_half + 1));  // q4=0: j=1, q4=1: j=3
    const uint32_t a1 = __shfl_sync(0xffffffffu, u0, grp4 | 2);                  // j=2
    const uint32_t b0 = __shfl_sync(0xffffffffu, u1, grp4 | (2 * qh_half + 1));  // q4=2: j=5, q4=3: j=7
    const uint32_t b1 = __shfl_sync(0xffffffffu, u1, grp4 | 2);                  // j=6
    uint32_t r0, r1;
    if (uj == 0) {
      if (qh_half == 0) {
        r0 = __byte_perm(j0, a0, 0x5432u);
        r1 = __byte_perm(a0, a1, 0x5432u);
      } else {
        r0 = __byte_perm(a1, a0, 0x5432u);
        r1 = __byte_perm(a0, j4, 0x5432u);
      }
      sc = half_at(j0);
    } else {
      r0 = b0;
      r1 = qh_half == 0 ? b1 : u2;
      sc = half_at(j4 >> 16);
    }
    uint32_t l0, h0, l1, h1;
    table16(r0, kv, l0, h0);
    table16(r1, kv, l1, h1);
    const uint32_t ex0 = __shfl_xor_sync(0xffffffffu, qh_half ? l0 : h0, 1);
    const uint32_t ex1 = __shfl_xor_sync(0xffffffffu, qh_half ? l1 : h1, 1);
    q[0] = qh_half ? ex0 : l0;
    q[1] = qh_half ? ex1 : l1;
    q[2] = qh_half ? h0 : ex0;
    q[3] = qh_half ? h1 : ex1;
  }
}

// 2-thread-per-weight-row aligned 32-bit loader for GGUF IQ4_NL (1 stage = 2 blocks = 36 B = 9 u32 words).
__device__ __forceinline__ void load_sub_u32_iq4nl(const uint8_t *m, int s, int uj, uint32_t (&raw)[5]) {
  const uint32_t *bp32 = reinterpret_cast<const uint32_t *>(m + (size_t)s * 36);
  raw[0] = bp32[0 + uj];
  raw[1] = bp32[2 + uj];
  raw[2] = bp32[4 + uj];
  raw[3] = bp32[6 + uj];
  raw[4] = uj == 0 ? bp32[8] : 0u;
}

// 4-thread-per-weight-row per-stage loader for non-SB4 types (IQ4_NL, IQ4_XS, Q2_0, and repacked IQ2_S / IQ3_XXS).
template <int T, bool RP>
__device__ __forceinline__ void load_sub_q4(const uint8_t *m, int rows, int k, int r, int c0, int q4, uint32_t (&raw)[3]) {
  const int qh_half = q4 & 1;
  if constexpr (!RP) {
    const uint8_t *bp = m + ((size_t)r * (k / qk(T)) + c0 / qk(T)) * block_bytes(T);
    const int ib = (c0 % qk(T)) / 32;
    if constexpr (T == T_IQ4_NL) {
      raw[0] = ld32(bp + 2 + 8 * qh_half);
      raw[1] = ld32(bp + 6 + 8 * qh_half);
      raw[2] = qh_half == 0 ? ld16(bp) : 0u;
    } else if constexpr (T == T_IQ4_XS) {
      raw[0] = ld32(bp + 8 + 16 * ib + 8 * qh_half);
      raw[1] = ld32(bp + 12 + 16 * ib + 8 * qh_half);
      if (qh_half == 0) {
        const uint32_t ls = ((bp[4 + ib / 2] >> (4 * (ib & 1))) & 15) | (((ld16(bp + 2) >> (2 * ib)) & 3) << 4);
        raw[2] = ld16(bp) | (ls << 16);
      }
    } else if constexpr (T == T_Q2_0) {
      raw[0] = ld32(bp + 2 + 8 * ib + 4 * qh_half);
      raw[1] = q4 == 0 ? ld16(bp) : 0u;
    }
  } else {
    const int u = (c0 & 255) >> 5;
    if constexpr (T == T_IQ2_S) {
      const size_t nb = k / 256, R = (size_t)rows * nb, bid = (size_t)r * nb + c0 / 256;
      raw[0] = *(const uint32_t *)(m + bid * 64 + 32 * qh_half + 4 * u);
      raw[1] = qh_half == 0 ? (ld16(m + R * 80 + bid * 2) | ((uint32_t)m[R * 64 + bid * 8 + u] << 16) | ((uint32_t)m[R * 72 + bid * 8 + u] << 24)) : 0u;
    } else if constexpr (T == T_IQ3_XXS) {
      const size_t nb = k / 256, R = (size_t)rows * nb, bid = (size_t)r * nb + c0 / 256;
      const uint8_t *Ip = m + bid * 64 + 2 * u + 32 * qh_half;
      raw[0] = ld16(Ip) | (ld16(Ip + 16) << 16);
      raw[1] = qh_half == 0 ? *(const uint32_t *)(m + R * 64 + bid * 32 + 4 * u) : ld16(m + R * 96 + bid * 2);
    } else if constexpr (T == T_IQ4_XS || T == T_IQ4_NL) {
      const int h = (c0 >> 5) & 1;
      const uint8_t *qs = m + ((size_t)r * (k / 64) + c0 / 64) * 32 + 4 * h;
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const uint32_t x = *(const uint32_t *)(qs + 8 * (2 * qh_half + j));
        const uint32_t L = x & 0x0F0F0F0Fu, H = (x >> 4) & 0x0F0F0F0Fu;
        raw[j] = __byte_perm(L, H, 0x5140u) | (__byte_perm(L, H, 0x7362u) << 4);
      }
      if constexpr (T == T_IQ4_NL) {
        raw[2] = qh_half == 0 ? ld16(m + (size_t)rows * k / 2 + ((size_t)r * (k / 32) + c0 / 32) * 2) : 0u;
      } else {
        if (qh_half == 0) {
          const uint8_t *hd = m + (size_t)rows * k / 2 + ((size_t)r * (k / 256) + c0 / 256) * 8;
          const uint32_t ls = ((hd[4 + u / 2] >> (4 * (u & 1))) & 15) | (((ld16(hd + 2) >> (2 * u)) & 3) << 4);
          raw[2] = ld16(hd) | (ls << 16);
        }
      }
    } else {  // Q2_0
      const int nb = k / 64, b = c0 / 64, h = (c0 >> 5) & 1, nt = min(4, nb - b / 4 * 4);
      const uint8_t *cb = m + (size_t)r * nb * 16 + (b / 4) * 64 + (b % 4) * 4;
      uint32_t by[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint32_t v = *(const uint32_t *)(cb + j * 4 * nt);
        const uint32_t x = (v >> (4 * h + 2 * qh_half)) & 0x03030303u;
        by[j] = (x & 3) | ((x >> 6) & 0xC) | ((x >> 12) & 0x30) | ((x >> 18) & 0xC0);
      }
      raw[0] = by[0] | (by[1] << 8) | (by[2] << 16) | (by[3] << 24);
      raw[1] = q4 == 0 ? ld16(m + (size_t)rows * nb * 16 + ((size_t)r * nb + b) * 2) : 0u;
    }
  }
}

template <int T, bool RP>
__device__ __forceinline__ void convert_q4(const uint32_t (&raw)[3], int lane, int q4, const uint8_t *grid,
                                           const uint32_t (&kv)[4], uint32_t (&q)[4], float &sc) {
  const int qh_half = q4 & 1;
  if constexpr (T == T_IQ2_S) {
    const uint32_t partner = __shfl_xor_sync(0xffffffffu, raw[0], 1);
    const uint32_t a = qh_half ? partner : raw[0], b = qh_half ? raw[0] : partner;
    const uint32_t w0 = __byte_perm(a, b, 0x5140u), w1 = __byte_perm(a, b, 0x7362u);
    const uint32_t w2 = __shfl_sync(0xffffffffu, raw[1], lane & ~1);
    const uint32_t qh_b = (w2 >> 16) & 255u, sc_b = w2 >> 24;
    const uint2 *g = (const uint2 *)grid;
    const uint32_t w0_h = w0 >> (16 * qh_half);
    const uint32_t w1_h = w1 >> (16 * qh_half);
    const uint32_t qh_h = qh_b >> (4 * qh_half);
    const uint2 e0 = g[(w0_h & 255u) | ((qh_h << 8) & 0x300u)];
    signed8(e0.x, e0.y, (w1_h & 255u) * 0x01010101u, q[0], q[1]);
    const uint2 e1 = g[((w0_h >> 8) & 255u) | ((qh_h << 6) & 0x300u)];
    signed8(e1.x, e1.y, ((w1_h >> 8) & 255u) * 0x01010101u, q[2], q[3]);
    sc = half_at(w2) * (float)(2 * ((sc_b >> (4 * qh_half)) & 15u) + 1) * 0.125f;
  } else if constexpr (T == T_IQ3_XXS) {
    const uint32_t p0 = __shfl_xor_sync(0xffffffffu, raw[0], 1);
    const uint32_t x01 = qh_half ? p0 : raw[0], x23 = qh_half ? raw[0] : p0;
    const uint32_t w_idx = qh_half ? __byte_perm(x01, x23, 0x7531u) : __byte_perm(x01, x23, 0x6420u);
    const uint32_t w2 = __shfl_sync(0xffffffffu, raw[1], lane & ~1);
    const uint32_t d16 = __shfl_sync(0xffffffffu, raw[1], lane | 1);
    const uint32_t *g = (const uint32_t *)grid;
    const uint32_t sh = 14 * qh_half;
    signed8(g[w_idx & 255u], g[(w_idx >> 8) & 255u], unpack_ksigns(w2 >> sh), q[0], q[1]);
    signed8(g[(w_idx >> 16) & 255u], g[(w_idx >> 24) & 255u], unpack_ksigns(w2 >> (sh + 7)), q[2], q[3]);
    sc = half_at(d16) * (float)(2 * (w2 >> 28) + 1) * 0.25f;
  } else if constexpr (T == T_IQ4_XS || T == T_IQ4_NL) {
    uint32_t l0, h0, l1, h1;
    table16(raw[0], kv, l0, h0);
    table16(raw[1], kv, l1, h1);
    const uint32_t ex0 = __shfl_xor_sync(0xffffffffu, qh_half ? l0 : h0, 1);
    const uint32_t ex1 = __shfl_xor_sync(0xffffffffu, qh_half ? l1 : h1, 1);
    q[0] = qh_half ? ex0 : l0;
    q[1] = qh_half ? ex1 : l1;
    q[2] = qh_half ? h0 : ex0;
    q[3] = qh_half ? h1 : ex1;
    const uint32_t w4 = __shfl_sync(0xffffffffu, raw[2], lane & ~1);
    sc = T == T_IQ4_XS ? half_at(w4) * (float)((int)(w4 >> 16) - 32) : half_at(w4);
  } else {  // Q2_0
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const uint32_t c = (raw[0] >> (16 * h)) & 0xFFFFu;
      const uint32_t qe = __byte_perm(0x020100FFu, 0x020100FFu, c & 0x7777u);
      const uint32_t qo = __byte_perm(0x020100FFu, 0x020100FFu, (c >> 2) & 0x7777u);
      q[2 * h] = __byte_perm(qe, qo, 0x5140u);
      q[2 * h + 1] = __byte_perm(qe, qo, 0x7362u);
    }
    sc = half_at(__shfl_sync(0xffffffffu, raw[1], lane & ~3));
  }
}

template <int WT, bool RP, bool GU, int NT, int WW, int AST, int IM, int HM, bool Q4SB = false>
__device__ __forceinline__ void moe_body_opt(const QwpExp *__restrict__ desc, const int4 *__restrict__ tiles, const uint8_t *__restrict__ act,
                                             const uint8_t *__restrict__ act2, const int *__restrict__ src, const float *__restrict__ wrow,
                                             uint8_t *__restrict__ hq, uint8_t *__restrict__ hq2, __half *__restrict__ dm, int D, int I) {
  constexpr int WR = 64 * WW, TR = tr_of(NT, WW), ASTAGES = ast_eff(NT, WW, AST, IM), NP = planes(IM), RS = AB * NP;
  constexpr int TPW = NT / WR;
  static_assert(TPW == 2 || TPW == 4, "TPW must be 2 or 4");
  static_assert(WW % 2 == 0, "WW must be even for 64-feature hq blocks");
  constexpr bool SB4 = (TPW == 4 && !RP && (WT == T_IQ2_S || WT == T_IQ3_XXS || (Q4SB && WT == T_IQ4_NL)));
  constexpr bool Q4_U32 = (Q4SB && TPW == 2 && !RP && WT == T_IQ4_NL);
  constexpr int SB_WORDS = (SB4 && WT == T_IQ4_NL) ? 9 : 7;
  const int K = GU ? D : I;
  const int NS = K / 64;
  const int ACT_LD = NS * AB;
  extern __shared__ __align__(16) uint8_t smem[];
  uint8_t *wt = smem;
  float *ws = (float *)(smem + 2 * WR * WLD);
  uint8_t *stages = (uint8_t *)(ws + 2 * WR * 4);
  int *srow = (int *)(stages + ASTAGES * TR * RS);
  uint8_t *sgrid = (uint8_t *)(srow + TR);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, tig = lane & 3;
  const int wf = warp % WW, nb0 = 16 * (warp / WW);
  if constexpr (grid_bytes(WT) > 0) {
    const uint32_t *gs = WT == T_IQ2_S ? (const uint32_t *)iq2s_grid : (const uint32_t *)iq3xxs_grid;
    for (int i = tid; i < grid_bytes(WT) / 4; i += NT) ((uint32_t *)sgrid)[i] = gs[i];
  }
  const uint32_t kv[4] = {IQ4_T0, IQ4_T1, IQ4_T2, IQ4_T3};
  const int4 tl = tiles[blockIdx.y];
  const QwpExp e = desc[tl.x];
  const int row0 = tl.y, nrows = tl.z, fb = blockIdx.x, rbase = fb * WR;
  const int lm = lane >> 3, l8 = lane & 7;
  const int a_off = (64 * wf + 8 * (lm & 1) + l8) * WLD + 16 * (lm >> 1);
  const int b_off = (nb0 + 8 * (lm >> 1) + l8) * RS + 16 * (lm & 1);
  const int ur = TPW == 4 ? (tid >> 2) : (tid >> 1);
  const int q4 = TPW == 4 ? (tid & 3) : 0;
  const int uj = TPW == 4 ? (q4 >> 1) : (tid & 1);
  const uint8_t *mat;
  int mrows, mr;
  if (GU) {
    mat = (const uint8_t *)((ur & 8) ? e.u : e.g);
    mrows = I;
    mr = fb * (WR / 2) + 8 * (ur >> 4) + (ur & 7);
  } else {
    mat = (const uint8_t *)e.d;
    mrows = D;
    mr = rbase + ur;
  }
  if (!RP) {
    mat += (size_t)mr * (K / qk(WT)) * block_bytes(WT);
    mr = 0;
  }
  if (tid < TR) srow[tid] = tid < nrows ? (GU ? src[row0 + tid] : row0 + tid) : -1;
  __syncthreads();
  auto load_act = [&](int s) {
    uint8_t *st = stages + (s % ASTAGES) * TR * RS;
    for (int c = tid; c < TR * 5 * NP; c += NT) {
      const int r = c / (5 * NP), q = c % (5 * NP), pl = q / 5, qq = q % 5;
      if (r < nrows) cp16(st + r * RS + pl * AB + qq * 16, (pl ? act2 : act) + (size_t)srow[r] * ACT_LD + s * AB + qq * 16);
    }
  };
  auto put2 = [&](const uint32_t (&raw)[5], int buf) {
    uint32_t q[8];
    float s0, s1;
    convert<WT>(raw, sgrid, kv, q, s0, s1);
    uint4 *d = (uint4 *)(wt + buf * WR * WLD + ur * WLD + 32 * uj);
    d[0] = make_uint4(q[0], q[1], q[2], q[3]);
    d[1] = make_uint4(q[4], q[5], q[6], q[7]);
    *(float2 *)(ws + buf * WR * 4 + ur * 4 + 2 * uj) = make_float2(s0, s1);
  };
  auto put2_u32_iq4nl = [&](const uint32_t (&raw)[5], int buf) {
    const uint32_t p0 = __shfl_xor_sync(0xffffffffu, uj ? raw[0] : raw[2], 1);
    const uint32_t p1 = __shfl_xor_sync(0xffffffffu, uj ? raw[1] : raw[3], 1);
    const uint32_t p2 = __shfl_xor_sync(0xffffffffu, raw[4], 1);
    uint32_t w[5];
    if (uj == 0) {
      w[0] = __byte_perm(raw[0], p0, 0x5432u);
      w[1] = __byte_perm(p0, raw[1], 0x5432u);
      w[2] = __byte_perm(raw[1], p1, 0x5432u);
      w[3] = __byte_perm(p1, raw[2], 0x5432u);
      w[4] = raw[0];
    } else {
      w[0] = raw[2];
      w[1] = p1;
      w[2] = raw[3];
      w[3] = p2;
      w[4] = p0 >> 16;
    }
    put2(w, buf);
  };
  auto put_sb = [&](const uint32_t (&sbraw)[SB_WORDS], int st, int buf) {
    uint32_t q[4];
    float sc;
    convert_sb_q4<WT>(sbraw, st, lane, q4, sgrid, kv, q, sc);
    *(uint4 *)(wt + buf * WR * WLD + ur * WLD + 16 * q4) = make_uint4(q[0], q[1], q[2], q[3]);
    ws[buf * WR * 4 + ur * 4 + q4] = sc;
  };
  auto put_q4 = [&](const uint32_t (&raw4)[3], int buf) {
    uint32_t q[4];
    float sc;
    convert_q4<WT, RP>(raw4, lane, q4, sgrid, kv, q, sc);
    *(uint4 *)(wt + buf * WR * WLD + ur * WLD + 16 * q4) = make_uint4(q[0], q[1], q[2], q[3]);
    ws[buf * WR * 4 + ur * 4 + q4] = sc;
  };
#pragma unroll
  for (int s = 0; s < ASTAGES - 1; ++s) {
    if (s < NS) load_act(s);
    cp_commit();
  }
  uint32_t raw2[5] = {0, 0, 0, 0, 0};
  uint32_t raw4[3] = {0, 0, 0};
  uint32_t sbraw[SB_WORDS] = {};
  if constexpr (SB4) {
    load_sb_q4<WT>(mat, 0, q4, sbraw);
    put_sb(sbraw, 0, 0);
  } else if constexpr (Q4_U32) {
    load_sub_u32_iq4nl(mat, 0, uj, raw2);
    put2_u32_iq4nl(raw2, 0);
    if (NS > 1) load_sub_u32_iq4nl(mat, 1, uj, raw2);
  } else if constexpr (TPW == 4) {
    load_sub_q4<WT, RP>(mat, mrows, K, mr, 32 * uj, q4, raw4);
    put_q4(raw4, 0);
    if (NS > 1) load_sub_q4<WT, RP>(mat, mrows, K, mr, 64 + 32 * uj, q4, raw4);
  } else {
    load_sub<WT, RP>(mat, mrows, K, mr, 32 * uj, raw2);
    put2(raw2, 0);
    if (NS > 1) load_sub<WT, RP>(mat, mrows, K, mr, 64 + 32 * uj, raw2);
  }
  const bool on0 = nb0 < nrows, on1 = nb0 + 8 < nrows;
  float acc[4][2][4];
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int n = 0; n < 2; ++n)
#pragma unroll
      for (int q = 0; q < 4; ++q) acc[i][n][q] = 0.0f;
  for (int s = 0; s < NS; ++s) {
    cp_wait<ASTAGES - 2>();
    __syncthreads();
    if (s + ASTAGES - 1 < NS) load_act(s + ASTAGES - 1);
    cp_commit();
    if (on0) {
      const uint8_t *W = wt + (s & 1) * WR * WLD;
      const float *S = ws + (s & 1) * WR * 4;
      const uint8_t *sa = stages + (s % ASTAGES) * TR * RS;
      float4 dx[2][2];
#pragma unroll
      for (int n = 0; n < 2; ++n)
#pragma unroll
        for (int cc = 0; cc < 2; ++cc) {
          const uint8_t *rp = sa + (nb0 + 8 * n + 2 * tig + cc) * RS + 64;
          if constexpr (IM == 1) {
            dx[n][cc] = *(const float4 *)rp;
          } else {
            const float2 x = *(const float2 *)rp;
            dx[n][cc] = make_float4(x.x, x.y, 0.0f, 0.0f);
          }
        }
      auto dx2 = [&](int n, int cc, int h) {
        return *(const float *)(sa + (nb0 + 8 * n + 2 * tig + cc) * RS + 64 + AB + 4 * h);
      };
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        uint32_t bq[4], bq2[4];
        ldsm4(bq, sa + b_off + 32 * h);
        if constexpr (IM == 2) ldsm4(bq2, sa + b_off + AB + 32 * h);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          uint32_t a[4];
          ldsm4(a, W + a_off + 16 * i * WLD + 32 * h);
          if constexpr (per16(WT) || IM == 1) {
            const float2 swa = *(const float2 *)(S + (64 * wf + 16 * i + g) * 4 + 2 * h);
            const float2 swb = *(const float2 *)(S + (64 * wf + 16 * i + 8 + g) * 4 + 2 * h);
#pragma unroll
            for (int n = 0; n < 2; ++n) {
              if (n == 1 && !on1) break;
              int d0[4], d1[4];
              mma16(d0, a[0], a[1], bq[2 * n]);
              mma16(d1, a[2], a[3], bq[2 * n + 1]);
#pragma unroll
              for (int q = 0; q < 4; ++q) {
                const float w0 = q < 2 ? swa.x : swb.x, w1 = q < 2 ? swa.y : swb.y;
                const float4 x = dx[n][q & 1];
                if constexpr (IM == 1) {
                  acc[i][n][q] = fmaf(w1 * (h ? x.w : x.y), dotf(d1[q]), fmaf(w0 * (h ? x.z : x.x), dotf(d0[q]), acc[i][n][q]));
                } else {
                  const float v = fmaf(w1, dotf(d1[q]), w0 * dotf(d0[q]));
                  acc[i][n][q] = fmaf(h ? x.y : x.x, v, acc[i][n][q]);
                }
              }
              if constexpr (IM == 2) {
                mma16(d0, a[0], a[1], bq2[2 * n]);
                mma16(d1, a[2], a[3], bq2[2 * n + 1]);
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                  const float v = fmaf(q < 2 ? swa.y : swb.y, dotf(d1[q]), (q < 2 ? swa.x : swb.x) * dotf(d0[q]));
                  acc[i][n][q] = fmaf(dx2(n, q & 1, h), v, acc[i][n][q]);
                }
              }
            }
          } else {
            const float swa = S[(64 * wf + 16 * i + g) * 4 + 2 * h];
            const float swb = S[(64 * wf + 16 * i + 8 + g) * 4 + 2 * h];
#pragma unroll
            for (int n = 0; n < 2; ++n) {
              if (n == 1 && !on1) break;
              int d[4];
              mma32(d, a, bq[2 * n], bq[2 * n + 1]);
#pragma unroll
              for (int q = 0; q < 4; ++q) {
                const float p = (q < 2 ? swa : swb) * (h ? dx[n][q & 1].y : dx[n][q & 1].x);
                acc[i][n][q] = fmaf(p, dotf(d[q]), acc[i][n][q]);
              }
              if constexpr (IM == 2) {
                mma32(d, a, bq2[2 * n], bq2[2 * n + 1]);
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                  const float p = (q < 2 ? swa : swb) * dx2(n, q & 1, h);
                  acc[i][n][q] = fmaf(p, dotf(d[q]), acc[i][n][q]);
                }
              }
            }
          }
        }
      }
    }
    if (s + 1 < NS) {
      if constexpr (SB4) {
        put_sb(sbraw, (s + 1) & 3, (s + 1) & 1);
        if (((s + 1) & 3) == 3 && s + 2 < NS) load_sb_q4<WT>(mat, (s + 2) >> 2, q4, sbraw);
      } else if constexpr (Q4_U32) {
        put2_u32_iq4nl(raw2, (s + 1) & 1);
        if (s + 2 < NS) load_sub_u32_iq4nl(mat, s + 2, uj, raw2);
      } else if constexpr (TPW == 4) {
        put_q4(raw4, (s + 1) & 1);
        if (s + 2 < NS) load_sub_q4<WT, RP>(mat, mrows, K, mr, 64 * (s + 2) + 32 * uj, q4, raw4);
      } else {
        put2(raw2, (s + 1) & 1);
        if (s + 2 < NS) load_sub<WT, RP>(mat, mrows, K, mr, 64 * (s + 2) + 32 * uj, raw2);
      }
    }
  }
  // Epilogue: stage through already-free smem for coalesced uint4 global stores (QP-02).
  // Every thread in the block participates in the __syncthreads() barriers.
  __syncthreads();
  if constexpr (GU) {
    constexpr int NB64 = WW / 2;
    static_assert(TR * NB64 * AB * (HM == 2 ? 2 : 1) <= smem_bytes(WT, NT, WW, AST, IM), "hq staging fits in smem");
    uint8_t *shq = smem;
    uint8_t *shq2 = shq + TR * NB64 * AB;
    const int lb = wf >> 1, hh = wf & 1;
    if (on0) {
#pragma unroll
      for (int n = 0; n < 2; ++n) {
        if (n == 1 && !on1) break;
#pragma unroll
        for (int c = 0; c < 2; ++c) {
          const int r = nb0 + 8 * n + 2 * tig + c;
          const float rw = r < nrows ? wrow[row0 + r] : 0.0f;
          float h[4];
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const float gt = acc[i][n][c], up = acc[i][n][2 + c];
            h[i] = gt / (1.0f + __expf(-gt)) * up * rw;
          }
          if constexpr (HM == 1) {
            float a0 = fmaxf(fabsf(h[0]), fabsf(h[1])), a1 = fmaxf(fabsf(h[2]), fabsf(h[3]));
#pragma unroll
            for (int o = 4; o < 32; o <<= 1) {
              a0 = fmaxf(a0, __shfl_xor_sync(0xffffffffu, a0, o));
              a1 = fmaxf(a1, __shfl_xor_sync(0xffffffffu, a1, o));
            }
            const float i0 = a0 > 0.0f ? 127.0f / a0 : 0.0f, i1 = a1 > 0.0f ? 127.0f / a1 : 0.0f;
            if (r < nrows) {
              uint8_t *o = shq + (r * NB64 + lb) * AB;
#pragma unroll
              for (int i = 0; i < 4; ++i) o[32 * hh + 8 * i + g] = (uint8_t)(int8_t)__float2int_rn(h[i] * (i < 2 ? i0 : i1));
              if (g == 0) *(float2 *)(o + 64 + 8 * hh) = make_float2(a0 / 127.0f, a1 / 127.0f);
            }
          } else {
            float am = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) am = fmaxf(am, fabsf(h[i]));
#pragma unroll
            for (int o = 4; o < 32; o <<= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
            const float inv = am > 0.0f ? 127.0f / am : 0.0f;
            int qa[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) qa[i] = __float2int_rn(h[i] * inv);
            if (r < nrows) {
              uint8_t *o = shq + (r * NB64 + lb) * AB;
#pragma unroll
              for (int i = 0; i < 4; ++i) o[32 * hh + 8 * i + g] = (uint8_t)(int8_t)qa[i];
              if (g == 0) {
                *(float *)(o + 64 + 4 * hh) = am / 127.0f;
                if (hh == 0) *(uint2 *)(o + 72) = make_uint2(0u, 0u);
              }
            }
            if constexpr (HM == 2) {
              const float da = am / 127.0f;
              float rr[4], bm = 0.0f;
#pragma unroll
              for (int i = 0; i < 4; ++i) {
                rr[i] = h[i] - (float)qa[i] * da;
                bm = fmaxf(bm, fabsf(rr[i]));
              }
#pragma unroll
              for (int o = 4; o < 32; o <<= 1) bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, o));
              const float ib = bm > 0.0f ? 127.0f / bm : 0.0f;
              if (r < nrows) {
                uint8_t *o = shq2 + (r * NB64 + lb) * AB;
#pragma unroll
                for (int i = 0; i < 4; ++i) o[32 * hh + 8 * i + g] = (uint8_t)(int8_t)__float2int_rn(rr[i] * ib);
                if (g == 0) {
                  *(float *)(o + 64 + 4 * hh) = bm / 127.0f;
                  if (hh == 0) *(uint2 *)(o + 72) = make_uint2(0u, 0u);
                }
              }
            }
          }
        }
      }
    }
    __syncthreads();
    const int tot5 = nrows * NB64 * 5;
    for (int idx = tid; idx < tot5; idx += NT) {
      const int rb = idx / 5, q5 = idx % 5;
      const int r = rb / NB64, b = rb % NB64;
      const size_t goff = (size_t)(row0 + r) * (I / 64 * AB) + (size_t)(fb * NB64 + b) * AB + q5 * 16;
      *reinterpret_cast<uint4 *>(hq + goff) = *reinterpret_cast<const uint4 *>(shq + rb * AB + q5 * 16);
      if constexpr (HM == 2) {
        *reinterpret_cast<uint4 *>(hq2 + goff) = *reinterpret_cast<const uint4 *>(shq2 + rb * AB + q5 * 16);
      }
    }
  } else {
    constexpr int DP = WR + 8;  // 16-byte aligned, bank-conflict-free row stride in __halfs
    static_assert(TR * DP * 2 <= smem_bytes(WT, NT, WW, AST, IM), "dm staging fits in smem");
    __half *sdm = reinterpret_cast<__half *>(smem);
    if (on0) {
#pragma unroll
      for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int n = 0; n < 2; ++n) {
          if (n == 1 && !on1) break;
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            const int r = nb0 + 8 * n + 2 * tig + (q & 1);
            if (r < nrows)
              sdm[r * DP + 64 * wf + 16 * i + 8 * (q >> 1) + g] = __float2half_rn(fminf(fmaxf(acc[i][n][q], -65504.0f), 65504.0f));
          }
        }
    }
    __syncthreads();
    constexpr int VPR = WR / 8;  // 8 __halfs = 16 B per uint4 store
    const int tot = nrows * VPR;
    for (int idx = tid; idx < tot; idx += NT) {
      const int r = idx / VPR, v = idx % VPR;
      *reinterpret_cast<uint4 *>(dm + (size_t)(row0 + r) * D + rbase + v * 8) =
          *reinterpret_cast<const uint4 *>(sdm + r * DP + v * 8);
    }
  }
}
}  // namespace qi8

// kernel names: qwp_i8_gu_<type>_<repacked>_<tiling><input mode><H mode>, qwp_i8_d_<type>_<repacked>_<tiling><H mode>
#define QI8_GU(T, RP, C, NT, WW, AST, XM, HM)                                                                              \
  extern "C" __global__ void __launch_bounds__(NT, NT == 256 ? 2 : 1)                                                      \
      qwp_i8_gu_##T##_##RP##_##C##XM##HM(const QwpExp *desc, const int4 *tiles, const uint8_t *xq, const uint8_t *xq2,     \
                                         const int *src, const float *wrow, uint8_t *hq, uint8_t *hq2, int D, int I) {     \
    pdl_entry();                                                                                                           \
    qi8::moe_body<T, RP, true, NT, WW, AST, XM, HM>(desc, tiles, xq, xq2, src, wrow, hq, hq2, nullptr, D, I);              \
  }
#define QI8_D(T, RP, C, NT, WW, AST, HM)                                                                                    \
  extern "C" __global__ void __launch_bounds__(NT, NT == 256 ? 2 : 1)                                                      \
      qwp_i8_d_##T##_##RP##_##C##HM(const QwpExp *desc, const int4 *tiles, const uint8_t *hq, const uint8_t *hq2,          \
                                    __half *dm, int D, int I) {                                                            \
    pdl_entry();                                                                                                           \
    qi8::moe_body<T, RP, false, NT, WW, AST, HM, 0>(desc, tiles, hq, hq2, nullptr, nullptr, nullptr, nullptr, dm, D, I);   \
  }
#define QI8_GU6(C, NT, WW, AST, XM, HM)  \
  QI8_GU(22, 0, C, NT, WW, AST, XM, HM) \
  QI8_GU(22, 1, C, NT, WW, AST, XM, HM) \
  QI8_GU(18, 0, C, NT, WW, AST, XM, HM) \
  QI8_GU(18, 1, C, NT, WW, AST, XM, HM) \
  QI8_GU(23, 0, C, NT, WW, AST, XM, HM) \
  QI8_GU(23, 1, C, NT, WW, AST, XM, HM)
#define QI8_D4(C, NT, WW, AST, HM)  \
  QI8_D(20, 0, C, NT, WW, AST, HM) \
  QI8_D(20, 1, C, NT, WW, AST, HM) \
  QI8_D(42, 0, C, NT, WW, AST, HM) \
  QI8_D(42, 1, C, NT, WW, AST, HM)
// activation modes (gate|up input, H): 00 01 02 10 11 20 22
#define QI8_MODES(C, NT, WW, AST) \
  QI8_GU6(C, NT, WW, AST, 0, 0)   \
  QI8_GU6(C, NT, WW, AST, 0, 1)   \
  QI8_GU6(C, NT, WW, AST, 0, 2)   \
  QI8_GU6(C, NT, WW, AST, 1, 0)   \
  QI8_GU6(C, NT, WW, AST, 1, 1)   \
  QI8_GU6(C, NT, WW, AST, 2, 0)   \
  QI8_GU6(C, NT, WW, AST, 2, 2)   \
  QI8_D4(C, NT, WW, AST, 0)       \
  QI8_D4(C, NT, WW, AST, 1)       \
  QI8_D4(C, NT, WW, AST, 2)
QI8_MODES(a, 512, 4, 4)
QI8_GU6(b, 256, 2, 3, 0, 0)
QI8_D4(b, 256, 2, 3, 0)
QI8_MODES(c, 512, 2, 4)

// [qwen4-35b] Q8_0 (8), Q4_K (12), Q5_K (13), Q6_K (14) prefill expert kernels (mode 00 / 0)
#define QI8_KQ_GU(C, NT, WW, AST) \
  QI8_GU(8, 0, C, NT, WW, AST, 0, 0) \
  QI8_GU(8, 1, C, NT, WW, AST, 0, 0) \
  QI8_GU(12, 0, C, NT, WW, AST, 0, 0) \
  QI8_GU(12, 1, C, NT, WW, AST, 0, 0) \
  QI8_GU(13, 0, C, NT, WW, AST, 0, 0) \
  QI8_GU(13, 1, C, NT, WW, AST, 0, 0) \
  QI8_GU(14, 0, C, NT, WW, AST, 0, 0) \
  QI8_GU(14, 1, C, NT, WW, AST, 0, 0)
#define QI8_KQ_D(C, NT, WW, AST) \
  QI8_D(8, 0, C, NT, WW, AST, 0) \
  QI8_D(8, 1, C, NT, WW, AST, 0) \
  QI8_D(12, 0, C, NT, WW, AST, 0) \
  QI8_D(12, 1, C, NT, WW, AST, 0) \
  QI8_D(13, 0, C, NT, WW, AST, 0) \
  QI8_D(13, 1, C, NT, WW, AST, 0) \
  QI8_D(14, 0, C, NT, WW, AST, 0) \
  QI8_D(14, 1, C, NT, WW, AST, 0)
QI8_KQ_GU(a, 512, 4, 4)
QI8_KQ_D(a, 512, 4, 4)
QI8_KQ_GU(b, 256, 2, 3)
QI8_KQ_D(b, 256, 2, 3)
QI8_KQ_GU(c, 512, 2, 4)
QI8_KQ_D(c, 512, 2, 4)

// [qwen4-35b] qwp_i8_quant (mode 0) that also populates the 8 unused bytes [72..80] with float2(sum_x0, sum_x1)
// = (d0 * sum(q[0..32]), d1 * sum(q[32..64])) for Q4_K / Q5_K min terms.
extern "C" __global__ void qwp_i8_quant_sum(const __half *x, long long nblk, uint8_t *xa) {
  pdl_entry();
  const long long w = (long long)blockIdx.x * 8 + threadIdx.x / 32;
  const int lane = threadIdx.x & 31;
  if (w >= nblk) return;
  const float v0 = __half2float(x[w * 64 + lane]), v1 = __half2float(x[w * 64 + 32 + lane]);
  float a0 = fabsf(v0), a1 = fabsf(v1);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    a0 = fmaxf(a0, __shfl_xor_sync(0xffffffffu, a0, o));
    a1 = fmaxf(a1, __shfl_xor_sync(0xffffffffu, a1, o));
  }
  uint8_t *out = xa + w * qi8::AB;
  const int q0 = a0 > 0.0f ? __float2int_rn(v0 * (127.0f / a0)) : 0;
  const int q1 = a1 > 0.0f ? __float2int_rn(v1 * (127.0f / a1)) : 0;
  out[lane] = (uint8_t)(int8_t)q0;
  out[32 + lane] = (uint8_t)(int8_t)q1;
  int s0 = q0, s1 = q1;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    s0 += __shfl_xor_sync(0xffffffffu, s0, o);
    s1 += __shfl_xor_sync(0xffffffffu, s1, o);
  }
  if (lane == 0) {
    const float d0 = a0 / 127.0f, d1 = a1 / 127.0f;
    *(float2 *)(out + 64) = make_float2(d0, d1);
    *(float2 *)(out + 72) = make_float2((float)s0 * d0, (float)s1 * d1);
  }
}

// activations to int8 blocks from f16 rows x [n][D] in mode `mode` (qi8 activation modes): per 32 values (natural
// order, per 64 values: 64 codes, {d0, d1} f32, 8 unused bytes), per 16 ({d0 .. d3}), or per 32 plus the rounding
// residual per 32 into xa2. One warp per 64 values. grid ceil(n D / 64 / 8), block 256
extern "C" __global__ void qwp_i8_quant(const __half *x, long long nblk, uint8_t *xa, int mode, uint8_t *xa2) {
  pdl_entry();
  const long long w = (long long)blockIdx.x * 8 + threadIdx.x / 32;
  const int lane = threadIdx.x & 31;
  if (w >= nblk) return;
  const float v0 = __half2float(x[w * 64 + lane]), v1 = __half2float(x[w * 64 + 32 + lane]);
  float a0 = fabsf(v0), a1 = fabsf(v1);
#pragma unroll
  for (int o = mode == 1 ? 8 : 16; o > 0; o >>= 1) {
    a0 = fmaxf(a0, __shfl_xor_sync(0xffffffffu, a0, o));
    a1 = fmaxf(a1, __shfl_xor_sync(0xffffffffu, a1, o));
  }
  uint8_t *out = xa + w * qi8::AB;
  const int q0 = a0 > 0.0f ? __float2int_rn(v0 * (127.0f / a0)) : 0, q1 = a1 > 0.0f ? __float2int_rn(v1 * (127.0f / a1)) : 0;
  out[lane] = (uint8_t)(int8_t)q0;
  out[32 + lane] = (uint8_t)(int8_t)q1;
  if (mode == 1) {  // lanes 0-15 / 16-31: groups 0 / 1 of v0, 2 / 3 of v1
    if ((lane & 15) == 0) {
      *(float *)(out + 64 + 4 * (lane >> 4)) = a0 / 127.0f;
      *(float *)(out + 72 + 4 * (lane >> 4)) = a1 / 127.0f;
    }
    return;
  }
  if (lane == 0) *(float2 *)(out + 64) = make_float2(a0 / 127.0f, a1 / 127.0f);
  if (mode == 2) {
    const float r0 = v0 - (float)q0 * (a0 / 127.0f), r1 = v1 - (float)q1 * (a1 / 127.0f);
    float b0 = fabsf(r0), b1 = fabsf(r1);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      b0 = fmaxf(b0, __shfl_xor_sync(0xffffffffu, b0, o));
      b1 = fmaxf(b1, __shfl_xor_sync(0xffffffffu, b1, o));
    }
    uint8_t *o2 = xa2 + w * qi8::AB;
    o2[lane] = (uint8_t)(int8_t)(b0 > 0.0f ? __float2int_rn(r0 * (127.0f / b0)) : 0);
    o2[32 + lane] = (uint8_t)(int8_t)(b1 > 0.0f ? __float2int_rn(r1 * (127.0f / b1)) : 0);
    if (lane == 0) *(float2 *)(o2 + 64) = make_float2(b0 / 127.0f, b1 / 127.0f);
  }
}

// out[t][i] += sum over the token's K picks, in pick order, of dm[pos[t K + k]][i] (the weighted expert outputs, f16).
// grid (D / 256, n), block 256
extern "C" __global__ void qwp_i8_combine(const __half *dm, const int *pos, float *out, int K, int D) {
  pdl_entry();
  const int i = blockIdx.x * 256 + threadIdx.x, t = blockIdx.y;
  float s = 0.0f;
  for (int k = 0; k < K; ++k) s += __half2float(dm[(size_t)pos[t * K + k] * D + i]);
  out[(size_t)t * D + i] += s;
}

// QP-02 + QP-03: optimized int8 expert kernels (QW_MOE_I8_OPT=1 default; =0 uses the original kernels above).
#define QI8_GU_OPT(T, RP, C, NT, WW, AST, XM, HM)                                                                               \
  extern "C" __global__ void __launch_bounds__(NT, NT == 256 ? 2 : 1)                                                           \
      qwp_i8_gu_opt_##T##_##RP##_##C##XM##HM(const QwpExp *desc, const int4 *tiles, const uint8_t *xq, const uint8_t *xq2,      \
                                             const int *src, const float *wrow, uint8_t *hq, uint8_t *hq2, int D, int I) {      \
    pdl_entry();                                                                                                                \
    qi8::moe_body_opt<T, RP, true, NT, WW, AST, XM, HM>(desc, tiles, xq, xq2, src, wrow, hq, hq2, nullptr, D, I);               \
  }
#define QI8_D_OPT(T, RP, C, NT, WW, AST, HM)                                                                                    \
  extern "C" __global__ void __launch_bounds__(NT, NT == 256 ? 2 : 1)                                                           \
      qwp_i8_d_opt_##T##_##RP##_##C##HM(const QwpExp *desc, const int4 *tiles, const uint8_t *hq, const uint8_t *hq2,           \
                                        __half *dm, int D, int I) {                                                             \
    pdl_entry();                                                                                                                \
    qi8::moe_body_opt<T, RP, false, NT, WW, AST, HM, 0>(desc, tiles, hq, hq2, nullptr, nullptr, nullptr, nullptr, dm, D, I);    \
  }
#define QI8_GU6_OPT(C, NT, WW, AST, XM, HM)  \
  QI8_GU_OPT(22, 0, C, NT, WW, AST, XM, HM) \
  QI8_GU_OPT(22, 1, C, NT, WW, AST, XM, HM) \
  QI8_GU_OPT(18, 0, C, NT, WW, AST, XM, HM) \
  QI8_GU_OPT(18, 1, C, NT, WW, AST, XM, HM) \
  QI8_GU_OPT(23, 0, C, NT, WW, AST, XM, HM) \
  QI8_GU_OPT(23, 1, C, NT, WW, AST, XM, HM)
#define QI8_D4_OPT(C, NT, WW, AST, HM)  \
  QI8_D_OPT(20, 0, C, NT, WW, AST, HM) \
  QI8_D_OPT(20, 1, C, NT, WW, AST, HM) \
  QI8_D_OPT(42, 0, C, NT, WW, AST, HM) \
  QI8_D_OPT(42, 1, C, NT, WW, AST, HM)
QI8_GU6_OPT(a, 512, 4, 4, 0, 0)
QI8_D4_OPT(a, 512, 4, 4, 0)
QI8_GU6_OPT(b, 256, 2, 3, 0, 0)
QI8_D4_OPT(b, 256, 2, 3, 0)
QI8_GU6_OPT(c, 512, 2, 4, 0, 0)
QI8_D4_OPT(c, 512, 2, 4, 0)

// Coalesced aligned 32-bit / SB4 loader for non-repacked IQ4_NL down-projection (QW_MOE_I8_Q4SB=1 default; =0 uses qwp_i8_d_opt_20_0_*).
#define QI8_D_SB4(T, RP, C, NT, WW, AST, HM)                                                                                      \
  extern "C" __global__ void __launch_bounds__(NT, NT == 256 ? 2 : 1)                                                             \
      qwp_i8_d_sb4_##T##_##RP##_##C##HM(const QwpExp *desc, const int4 *tiles, const uint8_t *hq, const uint8_t *hq2,             \
                                        __half *dm, int D, int I) {                                                               \
    pdl_entry();                                                                                                                  \
    qi8::moe_body_opt<T, RP, false, NT, WW, AST, HM, 0, true>(desc, tiles, hq, hq2, nullptr, nullptr, nullptr, nullptr, dm, D, I); \
  }
QI8_D_SB4(20, 0, a, 512, 4, 4, 0)
QI8_D_SB4(20, 0, b, 256, 2, 3, 0)
QI8_D_SB4(20, 0, c, 512, 2, 4, 0)

// QP-02: vectorized combine (4 elements/thread: uint2 on dm, float4 on out), 2-way k unroll, skip pos < 0 (CPU-share rows).
// Preserves exact k = 0..K-1 FP32 addition order per element. grid (ceil((D / 4) / 128), n), block 128
extern "C" __global__ void __launch_bounds__(128) qwp_i8_combine_opt(const __half *__restrict__ dm, const int *__restrict__ pos,
                                                                     float *__restrict__ out, int K, int D) {
  pdl_entry();
  const int i4 = blockIdx.x * 128 + threadIdx.x;
  const int i = i4 * 4;
  if (i >= D) return;
  const int t = blockIdx.y;
  const int *pt = pos + (size_t)t * K;
  const int d4 = D >> 2;
  const uint2 *dm4 = reinterpret_cast<const uint2 *>(dm);
  float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
  int k = 0;
  for (; k + 1 < K; k += 2) {
    const int p0 = pt[k];
    const int p1 = pt[k + 1];
    uint2 v0 = make_uint2(0u, 0u), v1 = make_uint2(0u, 0u);
    if (p0 >= 0) v0 = __ldg(dm4 + (size_t)p0 * d4 + i4);
    if (p1 >= 0) v1 = __ldg(dm4 + (size_t)p1 * d4 + i4);
    if (p0 >= 0) {
      const __half2 h0 = *reinterpret_cast<const __half2 *>(&v0.x);
      const __half2 h1 = *reinterpret_cast<const __half2 *>(&v0.y);
      const float2 f0 = __half22float2(h0);
      const float2 f1 = __half22float2(h1);
      s0 += f0.x;
      s1 += f0.y;
      s2 += f1.x;
      s3 += f1.y;
    }
    if (p1 >= 0) {
      const __half2 h0 = *reinterpret_cast<const __half2 *>(&v1.x);
      const __half2 h1 = *reinterpret_cast<const __half2 *>(&v1.y);
      const float2 f0 = __half22float2(h0);
      const float2 f1 = __half22float2(h1);
      s0 += f0.x;
      s1 += f0.y;
      s2 += f1.x;
      s3 += f1.y;
    }
  }
  if (k < K) {
    const int p0 = pt[k];
    if (p0 >= 0) {
      const uint2 v0 = __ldg(dm4 + (size_t)p0 * d4 + i4);
      const __half2 h0 = *reinterpret_cast<const __half2 *>(&v0.x);
      const __half2 h1 = *reinterpret_cast<const __half2 *>(&v0.y);
      const float2 f0 = __half22float2(h0);
      const float2 f1 = __half22float2(h1);
      s0 += f0.x;
      s1 += f0.y;
      s2 += f1.x;
      s3 += f1.y;
    }
  }
  float4 *out4 = reinterpret_cast<float4 *>(out) + (size_t)t * d4 + i4;
  float4 cur = *out4;
  cur.x += s0;
  cur.y += s1;
  cur.z += s2;
  cur.w += s3;
  *out4 = cur;
}
