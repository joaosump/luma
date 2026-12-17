// [qwen4exp] ggml IQ4_NL / IQ4_XS helpers shared by the raw expert paths (moe.cuh, dq_one) and expert_fast.cuh.
// IQ4_NL: 32 weights / 18 B (d f16, qs[16]: low nibbles = weights 0..15, high = 16..31). IQ4_XS: 256 weights / 136 B
// (d f16, scales_h u16, scales_l[4], qs[128] as eight IQ4_NL qs), sub-block u scale d (ls - 32), ls = 4 low bits of
// scales_l nibble u, 2 high bits of scales_h bits 2u. value = scale * kvalues_iq4nl[code].
#pragma once

// kvalues_iq4nl as four little-endian int8 quads (indices 0-3, 4-7, 8-11, 12-15)
#define IQ4_T0 0xBFAD9881u
#define IQ4_T1 0xF6EADDCFu
#define IQ4_T2 0x26190D01u
#define IQ4_T3 0x71594535u
__device__ __forceinline__ int iq4_kv(int n) {
  const unsigned w = n < 8 ? (n < 4 ? IQ4_T0 : IQ4_T1) : (n < 12 ? IQ4_T2 : IQ4_T3);
  return (int)(int8_t)(w >> (8 * (n & 3)));
}
// four IQ4 codes (nibbles of n, low first) -> four int8 kvalues: both table halves by byte permute, then pick by bit 3
__device__ __forceinline__ int iq4x4(unsigned n) {
  const unsigned sel = (n & 7) | ((n >> 4) & 7) << 4 | ((n >> 8) & 7) << 8 | ((n >> 12) & 7) << 12;
  const unsigned lo = __byte_perm(IQ4_T0, IQ4_T1, sel), hi = __byte_perm(IQ4_T2, IQ4_T3, sel);
  const unsigned hm = ((n >> 3) & 1) * 0xFFu | ((n >> 7) & 1) * 0xFF00u | ((n >> 11) & 1) * 0xFF0000u | ((n >> 15) & 1) * 0xFF000000u;
  return (int)((lo & ~hm) | (hi & hm));
}
// IQ4_XS sub-block u's integer scale ls - 32 from the block header h (bytes 0..8)
__device__ __forceinline__ int iq4xs_ls(const uint8_t *h, int u) {
  return (int)(((h[4 + u / 2] >> (4 * (u & 1))) & 15) | ((h[2 + u / 4] >> (2 * (u & 3))) & 3) << 4) - 32;
}
// weight (r, c) of a raw IQ4_NL (t = 20) / IQ4_XS (t = 23) matrix of k columns, formats::dequant_row's float products
__device__ __forceinline__ float iq4_raw(int t, const uint8_t *w, int k, int r, int c) {
  const int i = c & 31;
  if (t == 20) {
    const uint8_t *b = w + ((size_t)r * (k / 32) + c / 32) * 18;
    return ld_h(b) * (float)iq4_kv(i < 16 ? b[2 + i] & 15 : b[2 + i - 16] >> 4);
  }
  const uint8_t *b = w + ((size_t)r * (k / 256) + c / 256) * 136;
  const int u = (c & 255) >> 5;
  const uint8_t *qs = b + 8 + 16 * u;
  return ld_h(b) * (float)iq4xs_ls(b, u) * (float)iq4_kv(i < 16 ? qs[i] & 15 : qs[i - 16] >> 4);
}
