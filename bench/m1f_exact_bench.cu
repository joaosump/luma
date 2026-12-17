// Standalone EXL3 dense bit oracle and CUDA-event throughput probe for m1f_gemv_12 (t16.cuh); run on the measurement GPU
// only, with nothing else running on it. From this directory:
// /opt/cuda/bin/nvcc -std=c++17 -O3 --prec-div=true --prec-sqrt=true -lineinfo -arch=sm_86 \
//   -Xptxas=-v m1f_exact_bench.cu -o <scratch>/m1f_exact_bench
// <scratch>/m1f_exact_bench --bench --iters 100 --rounds 5
// compute-sanitizer --tool memcheck <scratch>/m1f_exact_bench --shape edge
// compute-sanitizer --tool racecheck <scratch>/m1f_exact_bench --shape edge
// Defaults: check all shapes; --bench additionally measures warm and 64 MiB L2-scrubbed launches (decode reads these
// weights from DRAM: the scrubbed numbers are the relevant ones) and prints a mean per shape and arm.
// --shape NAME narrows both phases; --seed N changes synthetic quantized weights/activations.
// No tolerance: all output bits, partial sums (S>1), scratch guards and counter resets must match.
// The frozen baseline below is m1f_gemv_k<12> as of 62e49f8 (unchanged since b738ee2; m1f_gemv_12_old now), the
// candidate t16.cuh's m1f_gemv_12 (pipelined loads). Shared helpers are unchanged.
// S counts are not tuned: changing the split count changes floating-point arithmetic. Timings compare
// the two kernels at the SAME shape/split count; S=1 timings are diagnostic, not a production split proposal.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

__device__ __forceinline__ float bf16r(float x) { return __bfloat162float(__float2bfloat16(x)); }
__device__ __forceinline__ void pdl_entry() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}
struct ExpSlot { unsigned long long gate, up, down; int gu, dn; };
#include "../engine/src/kernels/t16.cuh"

__global__ void __launch_bounds__(128) m1f_baseline(const unsigned char *__restrict__ wbase, unsigned long long wstride,
    const unsigned char *__restrict__ w1, const float *__restrict__ x, int xstride, float *__restrict__ y,
    int k, int n, int S, float *__restrict__ part, unsigned *__restrict__ cnt, int round) {
  constexpr int K2 = 12, WT = 4 * K2, NU = (m1_rel(K2, 3, 3) + 31) / 32;
  extern __shared__ float baseline_xh[];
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
    *(float4 *)&baseline_xh[c0 + 4 * lane] = make_float4(v[0], v[1], v[2], v[3]);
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
#pragma unroll 4
  for (int t = 0; t < tiles; t++) {
    const uint32_t *w = tw + t * step;
    uint32_t a[NU + 1], u[NU];
#pragma unroll
    for (int j = 0; j <= NU; j++) a[j] = __ldg(w + (i0 + j) % WT);
#pragma unroll
    for (int j = 0; j < NU; j++) u[j] = __funnelshift_l(a[j + 1], a[j], sh);
    const float *xr = baseline_xh + 16 * t;
#pragma unroll
    for (int g = 0; g < 4; g++)
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const uint32_t b = __dp4a(m1x_at<NU>(u, m1_rel(K2, g, i)) * 0x83DCD12Du, 0x01010101u, 0x4B000000u);
        acc[i] = __fmaf_rn(xr[2 * g + (i & 1) + 8 * (i >> 1)], __uint_as_float(b) - 8389118.f, acc[i]);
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

static void ck(cudaError_t e, const char *expr, int line) {
  if (e != cudaSuccess) { std::fprintf(stderr, "CUDA line %d %s: %s\n", line, expr, cudaGetErrorString(e)); std::exit(2); }
}
#define CK(expr) ck((expr), #expr, __LINE__)
struct Buffer {
  unsigned char *p = nullptr;
  explicit Buffer(size_t bytes) { CK(cudaMalloc((void **)&p, bytes)); }
  ~Buffer() { cudaFree(p); }
  Buffer(const Buffer &) = delete;
  Buffer &operator=(const Buffer &) = delete;
};
__device__ uint32_t hash32(uint32_t v) {
  v ^= v >> 16; v *= 0x7feb352du; v ^= v >> 15; v *= 0x846ca68bu; return v ^ (v >> 16);
}
__global__ void fill_matrix(unsigned char *w, size_t tb, int k, int n, uint32_t seed, int mode) {
  const size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  for (size_t i = tid; i < tb / 4; i += (size_t)gridDim.x * blockDim.x)
    ((uint32_t *)w)[i] = mode == 5 ? 0u : mode == 6 ? ~0u : hash32((uint32_t)i ^ seed);
  for (size_t i = tid; i < (size_t)k + n; i += (size_t)gridDim.x * blockDim.x) {
    const uint32_t h = hash32((uint32_t)i + seed);
    float v = (0.5f + (h & 1023) / 1024.f) * ((h & 1024) ? -0.03125f : 0.03125f);
    if (mode == 2) v = (i & 1) ? -0x1p-24f : 0x1p-24f;  // fp16 subnormal scale
    ((__half *)(w + tb))[i] = __float2half_rn(v);
  }
}
__global__ void fill_x(float *x, size_t count, uint32_t seed, int mode) {
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < count; i += (size_t)gridDim.x * blockDim.x) {
    const uint32_t h = hash32((uint32_t)i + seed);
    float v = ((int)(h & 65535) - 32768) / 8192.f;
    if (mode == 1) v = __uint_as_float((i & 1) ? 0x80000000u : 0u);
    if (mode == 2) v = __uint_as_float((h & 0x807fffffu) | 1u);  // signed fp32 subnormals
    if (mode == 3) v = (i & 1 ? -1.f : 1.f) * (i % 3 ? 0x1p20f : 0x1p-20f);
    if (mode == 4 && (i & 127) == 0) v = __uint_as_float((i & 128) ? 0xff800000u : 0x7f800000u);
    if (mode == 4 && (i & 255) == 3) v = __uint_as_float(0x7fc12345u);
    x[i] = v;
  }
}
__global__ void scrub_l2(uint32_t *p, size_t count) {
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < count; i += (size_t)gridDim.x * blockDim.x)
    p[i] = p[i] + 1;
}

struct Shape { const char *name; int k, n, batch, xstride, round; bool w1; };
static const Shape shapes[] = {
  {"q_a", 5120, 1280, 1, 0, 0, false}, {"kv", 5120, 512, 1, 0, 0, false},
  {"q_b", 1280, 32768, 1, 0, 0, false}, {"o_a", 4096, 1024, 8, 4096, 1, false},
  {"o_b", 8192, 5120, 1, 0, 0, false}, {"shared_gu", 5120, 2304, 2, 0, 0, true},
  {"shared_down", 2304, 5120, 1, 0, 0, false}, {"head", 5120, 129280, 1, 0, 0, false},
  {"edge", 256, 128, 1, 0, 0, false}, {"uneven", 1280, 384, 3, 1296, 0, true}
};
static int production_s(const Shape &s) {
  const int blocks = s.batch * (s.n / 128);
  return std::max(1, std::min(s.k / 256, (1280 + blocks - 1) / blocks));
}
static std::vector<uint32_t> download(const void *p, size_t words) {
  std::vector<uint32_t> v(words);
  CK(cudaMemcpy(v.data(), p, words * 4, cudaMemcpyDeviceToHost));
  return v;
}
static void equal_bits(const std::vector<uint32_t> &a, const std::vector<uint32_t> &b, const char *what,
    const Shape &s, int split, int round, int mode) {
  size_t bad = 0, first = 0;
  for (size_t i = 0; i < a.size(); i++) if (a[i] != b[i]) { if (!bad) first = i; bad++; }
  if (bad) {
    std::fprintf(stderr, "FAIL %s %s S=%d round=%d mode=%d count=%zu first=%zu baseline=%08x candidate=%08x\n",
      s.name, what, split, round, mode, bad, first, a[first], b[first]);
    std::exit(1);
  }
}
static void all_words(const void *p, size_t words, uint32_t expected, const char *what) {
  const auto v = download(p, words);
  for (size_t i = 0; i < words; i++) if (v[i] != expected) {
    std::fprintf(stderr, "FAIL %s at %zu: %08x != %08x\n", what, i, v[i], expected); std::exit(1);
  }
}
constexpr size_t guard = 32;
constexpr uint32_t poison = 0xa5a5a5a5u;
struct Case {
  Shape s;
  size_t tb, stride, xn, yn, pn, cn;
  Buffer w, second, x, y0, y1, p0, p1, c0, c1;
  Case(Shape shape) : s(shape), tb((size_t)s.k * s.n * 3 / 4), stride(tb + 2 * (size_t)(s.k + s.n)),
      xn((size_t)(s.batch - 1) * s.xstride + s.k), yn((size_t)s.batch * s.n), pn(yn * (s.k / 256)),
      cn((size_t)s.batch * (s.n / 128)), w(stride * s.batch), second(s.w1 ? stride : 1), x(xn * 4),
      y0((yn + 2 * guard) * 4), y1((yn + 2 * guard) * 4),
      p0((pn + 2 * guard) * 4), p1((pn + 2 * guard) * 4),
      c0((cn + 2 * guard) * 4), c1((cn + 2 * guard) * 4) {}
  void fill(uint32_t seed, int mode) {
    for (int b = 0; b < s.batch; b++)
      fill_matrix<<<256, 256>>>(w.p + b * stride, tb, s.k, s.n, seed + 97 * b, mode);
    if (s.w1) fill_matrix<<<256, 256>>>(second.p, tb, s.k, s.n, seed + 789, mode);
    fill_x<<<32, 256>>>((float *)x.p, xn, seed + 321, mode);
    CK(cudaGetLastError());
  }
  void reset() {
    CK(cudaMemset(y0.p, 0xa5, (yn + 2 * guard) * 4)); CK(cudaMemset(y1.p, 0xa5, (yn + 2 * guard) * 4));
    CK(cudaMemset(p0.p, 0xa5, (pn + 2 * guard) * 4)); CK(cudaMemset(p1.p, 0xa5, (pn + 2 * guard) * 4));
    CK(cudaMemset(c0.p, 0xa5, (cn + 2 * guard) * 4)); CK(cudaMemset(c1.p, 0xa5, (cn + 2 * guard) * 4));
    CK(cudaMemset(c0.p + guard * 4, 0, cn * 4)); CK(cudaMemset(c1.p + guard * 4, 0, cn * 4));
  }
  void launch(bool candidate, int split, int round) {
    const dim3 grid(split * s.n / 128, s.batch);
    const size_t smem = 4 * 256 * ((s.k / 256 + split - 1) / split);
    float *y = (float *)(candidate ? y1.p : y0.p) + guard;
    float *part = (float *)(candidate ? p1.p : p0.p) + guard;
    unsigned *cnt = (unsigned *)(candidate ? c1.p : c0.p) + guard;
    if (candidate) m1f_gemv_12<<<grid, 128, smem>>>(w.p, stride, s.w1 ? second.p : nullptr,
      (const float *)x.p, s.xstride, y, s.k, s.n, split, part, cnt, round);
    else m1f_baseline<<<grid, 128, smem>>>(w.p, stride, s.w1 ? second.p : nullptr,
      (const float *)x.p, s.xstride, y, s.k, s.n, split, part, cnt, round);
    CK(cudaGetLastError());
  }
  void guards() {
    for (auto v : {std::pair<Buffer *, size_t>(&y0, yn), {&y1, yn}, {&p0, pn}, {&p1, pn}, {&c0, cn}, {&c1, cn}}) {
      all_words(v.first->p, guard, poison, "leading guard");
      all_words(v.first->p + (guard + v.second) * 4, guard, poison, "trailing guard");
    }
    all_words(c0.p + guard * 4, cn, 0, "baseline counters");
    all_words(c1.p + guard * 4, cn, 0, "candidate counters");
  }
  void check(int split, int round, int mode) {
    reset();
    // Reuse counters and scratch without resetting: catches last-block lifecycle failures. Both kernels write their
    // partial sums and count the last block at S = 1 too.
    for (int repeat = 0; repeat < 3; repeat++) {
      launch(false, split, round); launch(true, split, round);
      CK(cudaDeviceSynchronize());
      equal_bits(download(y0.p + guard * 4, yn), download(y1.p + guard * 4, yn), "outputs", s, split, round, mode);
      equal_bits(download(p0.p + guard * 4, yn * split), download(p1.p + guard * 4, yn * split), "partials", s, split, round, mode);
    }
    guards();
  }
};
static void benchmark(Case &c, int split, Buffer &scrub, int iters, int rounds, uint32_t seed) {
  c.fill(seed, 0); c.reset();
  for (int i = 0; i < 10; i++) { c.launch(false, split, c.s.round); c.launch(true, split, c.s.round); }
  CK(cudaDeviceSynchronize());
  std::vector<cudaEvent_t> start(iters), end(iters);
  for (int i = 0; i < iters; i++) { CK(cudaEventCreate(&start[i])); CK(cudaEventCreate(&end[i])); }
  for (bool cold : {false, true}) {
    double sum[2] = {0., 0.};
    for (int r = 0; r < rounds; r++) {
      for (int arm = 0; arm < 2; arm++) {
        const bool candidate = ((r + arm) & 1) != 0;
        for (int i = 0; i < iters; i++) {
          if (cold) scrub_l2<<<1024, 256>>>((uint32_t *)scrub.p, (64u << 20) / 4);
          CK(cudaEventRecord(start[i])); c.launch(candidate, split, c.s.round); CK(cudaEventRecord(end[i]));
        }
        CK(cudaEventSynchronize(end.back()));
        double us = 0;
        for (int i = 0; i < iters; i++) { float ms; CK(cudaEventElapsedTime(&ms, start[i], end[i])); us += ms * 1000.; }
        us /= iters;
        sum[candidate] += us;
        const double bytes = (double)c.stride * c.s.batch;
        std::printf("bench,%s,%d,%d,%d,%d,%s,%s,%d,%.3f,%.3f\n", c.s.name, c.s.k, c.s.n, c.s.batch, split,
          cold ? "scrub64MiB" : "warm", candidate ? "candidate" : "baseline", r, us, bytes / us / 1000.);
      }
    }
    std::printf("mean,%s,S=%d,%s,baseline %.3f us,candidate %.3f us,delta %+.3f us\n", c.s.name, split,
      cold ? "scrub64MiB" : "warm", sum[0] / rounds, sum[1] / rounds, (sum[1] - sum[0]) / rounds);
  }
  for (int i = 0; i < iters; i++) { CK(cudaEventDestroy(start[i])); CK(cudaEventDestroy(end[i])); }
  c.guards();
}
int main(int argc, char **argv) {
  bool bench = false;
  int iters = 100, rounds = 5;
  uint32_t seed = 0x13275eab;
  std::string only;
  for (int i = 1; i < argc; i++) {
    const std::string a = argv[i];
    if (a == "--bench") bench = true;
    else if ((a == "--iters" || a == "--rounds" || a == "--shape" || a == "--seed") && i + 1 < argc) {
      const char *v = argv[++i];
      if (a == "--iters") iters = std::atoi(v);
      else if (a == "--rounds") rounds = std::atoi(v);
      else if (a == "--seed") seed = (uint32_t)std::strtoul(v, nullptr, 0);
      else only = v;
    } else { std::fprintf(stderr, "unknown/incomplete argument: %s\n", a.c_str()); return 2; }
  }
  if (iters < 1 || rounds < 1) return 2;
  cudaDeviceProp prop;
  CK(cudaGetDeviceProperties(&prop, 0));
  std::printf("device=%s cc=%d.%d seed=%u\n", prop.name, prop.major, prop.minor, seed);
  size_t checked = 0;
  for (const Shape &s : shapes) {
    if (!only.empty() && only != s.name) continue;
    Case c(s);
    std::vector<int> splits = {1, production_s(s), std::min(3, s.k / 256), s.k / 256};
    std::sort(splits.begin(), splits.end()); splits.erase(std::unique(splits.begin(), splits.end()), splits.end());
    for (int mode = 0; mode < 7; mode++) {
      c.fill(seed, mode);
      for (int split : splits) for (int round : {0, 1}) { c.check(split, round, mode); checked++; }
    }
    std::printf("PASS %s k=%d n=%d batch=%d xstride=%d w1=%d splits=", s.name, s.k, s.n, s.batch, s.xstride, (int)s.w1);
    for (int split : splits) std::printf("%d/", split);
    std::printf(" both_rounds seven_patterns repeats=3\n");
    // Also exercise shared gate/up through contiguous weights, and per-matrix inputs with padding.
    if (s.w1) {
      Shape alternate = s; alternate.w1 = false; alternate.xstride = s.k + 16;
      Case other(alternate); other.fill(seed + 19, 0);
      for (int split : splits) for (int round : {0, 1}) { other.check(split, round, 0); checked++; }
      std::printf("PASS %s contiguous_weights padded_inputs\n", s.name);
    }
  }
  if (!checked) { std::fprintf(stderr, "unknown shape: %s\n", only.c_str()); return 2; }
  std::printf("PASS bitwise_cases=%zu\n", checked);
  if (bench) {
    Buffer scrub(64u << 20); CK(cudaMemset(scrub.p, 0, 64u << 20));
    std::printf("kind,shape,k,n,batch,S,cache,arm,round,us,weight_GBps\n");
    for (const Shape &s : shapes) {
      if (!only.empty() && only != s.name) continue;
      Case c(s); benchmark(c, production_s(s), scrub, iters, rounds, seed);
      if (production_s(s) != 1) benchmark(c, 1, scrub, iters, rounds, seed);
    }
  }
  return 0;
}
