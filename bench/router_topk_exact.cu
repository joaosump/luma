// Bit oracle and CUDA-event timing for the router's top-k: LUMA_ROUTER_PAR's router_topk_par / router_publish_par
// (luma.cu router_topk_block, one thread per expert) against router_topk / router_publish (router_topk_warp, one
// warp). Both come from the engine's own luma.cu, included whole, so this checks the source the engine compiles.
// Run on the measurement GPU only, with nothing else running on it. From this directory (luma.cu is large: the
// build takes minutes):
// /opt/cuda/bin/nvcc -std=c++17 -O3 --prec-div=true --prec-sqrt=true -lineinfo -arch=sm_86 \
//   router_topk_exact.cu -o <scratch>/router_topk_exact
// <scratch>/router_topk_exact [--rows N] [--seed S] [--iters 1000] [--reps 5]
// compute-sanitizer --tool racecheck <scratch>/router_topk_exact --rows 2000 --iters 10 --reps 1
// Check: E = 384 (N rows, default 200,000) and E = 257 / 512 (N / 10 each), k = 1, 6, 8, 32, rows in batches of 1,000
// sharing a bias / bonus vector (as in the engine: one per layer): random, quantized (many exact ties), tie blocks
// straddling the k-th place, all equal, +-0, -inf, +inf, NaN, huge / tiny / denormal, the softplus branch edge at 20,
// bias all -inf or fewer than k finite (re-picks of -inf keys), with and without the bonus vector; plus fixed edge
// rows under every bias x bonus kind. Picks and weights are compared bitwise (no tolerance). router_publish_par is
// checked against router_publish on a sample of rows: picks, weights and every exchange byte but the timestamp.
// Timing: 1 row, E = 384, the production shape: router_topk k = 8 (lookahead) and 6 at their blocks (32 / 384),
// router_publish k = 6 with dim 5120 into mapped pinned host memory (block 1024); `iters` back-to-back launches per
// rep, both arms interleaved, mean us per launch per rep and the median rep.
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "../engine/src/kernels/luma.cu"

#define RB_CK(x)                                                                                    \
  do {                                                                                              \
    cudaError_t e_ = (x);                                                                           \
    if (e_ != cudaSuccess) {                                                                        \
      fprintf(stderr, "CUDA error %s at %s:%d: %s\n", cudaGetErrorString(e_), __FILE__, __LINE__, #x); \
      exit(2);                                                                                      \
    }                                                                                               \
  } while (0)

static const float RB_INF = std::numeric_limits<float>::infinity();
static const float RB_NAN = std::numeric_limits<float>::quiet_NaN();

struct Rng {
  unsigned long long s;
  unsigned long long next() {
    unsigned long long z = (s += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
  }
  double uni() { return (next() >> 11) * (1.0 / 9007199254740992.0); }
  int below(int n) { return (int)(next() % (unsigned long long)n); }
  float normal() {
    double u = std::max(uni(), 1e-300), v = uni();
    return (float)(std::sqrt(-2.0 * std::log(u)) * std::cos(6.283185307179586 * v));
  }
};

static float bits_f(uint32_t b) {
  float f;
  memcpy(&f, &b, 4);
  return f;
}

// special values: NaN, +-inf, +-0, huge, denormals, the softplus branch edge (20), expf's overflow / underflow edges
static float special(Rng &r) {
  static const float v[] = {RB_NAN, RB_INF, -RB_INF, 0.f, -0.f, 1e30f, -1e30f, 3.4028235e38f, -3.4028235e38f,
                            1e-40f, -1e-40f, 1.4e-45f, 20.f, 19.999998f, 20.000002f, 88.72f, 88.73f, -87.33f, -103.97f,
                            -104.f, -200.f, 1.17549435e-38f, bits_f(0x7fc00001u), bits_f(0xffc00000u)};
  return v[r.below(sizeof(v) / sizeof(v[0]))];
}

// one row of logits
static void gen_row(Rng &r, float *lg, int E, int k) {
  int c = r.below(100);
  if (c < 35) {  // random
    static const float sig[] = {0.5f, 1.f, 3.f, 8.f};
    float s = sig[r.below(4)], m = r.normal();
    for (int e = 0; e < E; e++) lg[e] = m + s * r.normal();
  } else if (c < 50) {  // quantized: many exact ties
    static const float q[] = {-2.f, -1.f, 0.f, 0.5f, 1.f, 1.5f, 2.f};
    int nq = 2 + r.below(6);
    for (int e = 0; e < E; e++) lg[e] = q[r.below(nq)];
  } else if (c < 62) {  // tie blocks straddling the k-th place
    for (int e = 0; e < E; e++) lg[e] = r.normal() - 6.f;
    int a = r.below(k + 1), b = 1 + r.below(2 * k + 4);
    float va = 3.f + r.below(3), vb = va - 0.5f;
    for (int i = 0; i < a; i++) lg[r.below(E)] = va;
    for (int i = 0; i < b; i++) lg[r.below(E)] = vb;
  } else if (c < 67) {  // all equal
    static const float v[] = {0.f, -0.f, 1.5f, -3.f, 25.f, -200.f};
    float x = v[r.below(6)];
    for (int e = 0; e < E; e++) lg[e] = x;
  } else if (c < 79) {  // random with special values sprinkled
    float p = r.below(2) ? 0.01f : 0.15f;
    for (int e = 0; e < E; e++) lg[e] = r.uni() < p ? special(r) : 2.f * r.normal();
  } else if (c < 84) {  // all special
    for (int e = 0; e < E; e++) lg[e] = special(r);
  } else if (c < 90) {  // all -inf / NaN / +inf / tiny
    static const float v[] = {-RB_INF, RB_NAN, RB_INF, 1e-40f, -1e-40f};
    float x = v[r.below(5)];
    for (int e = 0; e < E; e++) lg[e] = x;
  } else {  // large: both sides of the x > 20 branch
    for (int e = 0; e < E; e++) lg[e] = 15.f + 10.f * r.normal();
  }
}

static const char *BIAS_KIND[] = {"normal", "zero", "pm0", "quant", "special", "neginf", "nan", "fewfinite", "huge"};
static const int NBIAS = 9;
static void gen_bias(Rng &r, int kind, float *b, int E) {
  for (int e = 0; e < E; e++) {
    switch (kind) {
      case 0: b[e] = 0.1f * r.normal(); break;
      case 1: b[e] = 0.f; break;
      case 2: b[e] = (e & 1) ? -0.f : 0.f; break;
      case 3: { static const float q[] = {0.f, 0.125f, 0.25f, -0.125f}; b[e] = q[r.below(4)]; } break;
      case 4: b[e] = r.uni() < 0.03 ? special(r) : 0.1f * r.normal(); break;
      case 5: b[e] = -RB_INF; break;
      case 6: b[e] = RB_NAN; break;
      case 7: b[e] = -RB_INF; break;
      default: b[e] = 1e3f * r.normal(); break;
    }
  }
  if (kind == 7) {  // fewer finite keys than k: the -inf keys (picked ones included) are re-picked by index
    int n = 1 + r.below(10);
    for (int i = 0; i < n; i++) b[r.below(E)] = 0.1f * r.normal();
  }
}
static const char *BONUS_KIND[] = {"null", "zero", "normal", "quant", "special"};
static const int NBONUS = 5;
static bool gen_bonus(Rng &r, int kind, float *s, int E) {  // false: null pointer
  if (kind == 0) return false;
  for (int e = 0; e < E; e++) {
    switch (kind) {
      case 1: s[e] = 0.f; break;
      case 2: s[e] = 0.05f * r.normal(); break;
      case 3: s[e] = r.below(2) ? 0.5f : 0.f; break;
      default: s[e] = r.uni() < 0.05 ? special(r) : 0.05f * r.normal(); break;
    }
  }
  return true;
}

// fixed edge rows
static int edge_rows(std::vector<float> &out, int E) {
  std::vector<std::vector<float>> rows;
  auto all = [&](float v) { rows.push_back(std::vector<float>(E, v)); };
  all(0.f), all(-0.f), all(1.5f), all(-RB_INF), all(RB_NAN), all(RB_INF), all(1e-40f), all(20.f), all(3.4028235e38f),
      all(-200.f);
  {  // +-0 alternating, -inf / 0 alternating, NaN / -inf alternating
    std::vector<float> a(E), b(E), c(E), d(E);
    for (int e = 0; e < E; e++) {
      a[e] = (e & 1) ? -0.f : 0.f;
      b[e] = (e & 1) ? -RB_INF : 0.f;
      c[e] = (e & 1) ? RB_NAN : -RB_INF;
      d[e] = (e % 3 == 0) ? RB_NAN : (e % 3 == 1) ? RB_INF : -RB_INF;
    }
    rows.push_back(a), rows.push_back(b), rows.push_back(c), rows.push_back(d);
  }
  for (int t = 1; t <= 12; t++) {  // t equal maxima at the end of the row, the rest below: ties at every rank
    std::vector<float> a(E, -1.f);
    for (int i = 0; i < t; i++) a[E - 1 - 7 * i] = 2.f;
    rows.push_back(a);
  }
  for (int t = 0; t < 10; t++) {  // 5 distinct maxima, then t + 1 equal at the 6th..8th places
    std::vector<float> a(E, -4.f);
    for (int i = 0; i < 5; i++) a[(37 * i + 11) % E] = 10.f - i;
    for (int i = 0; i <= t; i++) a[(53 * i + 300) % E] = 4.f;
    rows.push_back(a);
  }
  {  // one NaN / +inf / -inf at the top
    std::vector<float> a(E), b(E), c(E);
    for (int e = 0; e < E; e++) a[e] = b[e] = c[e] = (float)(e % 17) * 0.25f;
    a[100] = RB_NAN, b[100] = RB_INF, c[0] = -RB_INF;
    rows.push_back(a), rows.push_back(b), rows.push_back(c);
  }
  for (auto &r : rows) out.insert(out.end(), r.begin(), r.end());
  return (int)rows.size();
}

// rows per launch <= RB_ROWS, E <= 512, k <= 32
#define RB_ROWS 1000
struct Dev {
  float *lg = nullptr, *bias = nullptr, *bonus = nullptr, *w0 = nullptr, *w1 = nullptr;
  int *i0 = nullptr, *i1 = nullptr;
  void alloc() {
    RB_CK(cudaMalloc(&lg, (size_t)RB_ROWS * 512 * 4));
    RB_CK(cudaMalloc(&bias, 512 * 4));
    RB_CK(cudaMalloc(&bonus, 512 * 4));
    RB_CK(cudaMalloc(&w0, RB_ROWS * 32 * 4));
    RB_CK(cudaMalloc(&w1, RB_ROWS * 32 * 4));
    RB_CK(cudaMalloc(&i0, RB_ROWS * 32 * 4));
    RB_CK(cudaMalloc(&i1, RB_ROWS * 32 * 4));
  }
};

struct Stats {
  long long rows = 0, idx_bad = 0, w_bad = 0;
  int printed = 0;
};

// run both kernels on `rows` rows (lg host, bias / bonus per batch), compare bitwise
static void check_batch(Dev &d, const float *lg, int rows, int E, int k, const float *bias, const float *bonus,
                        float scale, Stats &st, const char *what) {
  if (rows > RB_ROWS || E > 512 || k > 32) {
    fprintf(stderr, "check_batch: rows %d E %d k %d out of range\n", rows, E, k);
    exit(2);
  }
  RB_CK(cudaMemcpy(d.lg, lg, (size_t)rows * E * 4, cudaMemcpyHostToDevice));
  RB_CK(cudaMemcpy(d.bias, bias, E * 4, cudaMemcpyHostToDevice));
  if (bonus) RB_CK(cudaMemcpy(d.bonus, bonus, E * 4, cudaMemcpyHostToDevice));
  const float *bp = bonus ? d.bonus : nullptr;
  RB_CK(cudaMemset(d.i0, 0xa5, (size_t)rows * k * 4));
  RB_CK(cudaMemset(d.i1, 0x5a, (size_t)rows * k * 4));
  RB_CK(cudaMemset(d.w0, 0xa5, (size_t)rows * k * 4));
  RB_CK(cudaMemset(d.w1, 0x5a, (size_t)rows * k * 4));
  router_topk<<<rows, 32>>>(d.lg, d.bias, d.i0, d.w0, E, k, scale, bp);
  RB_CK(cudaGetLastError());
  router_topk_par<<<rows, (E + 31) / 32 * 32>>>(d.lg, d.bias, d.i1, d.w1, E, k, scale, bp);
  RB_CK(cudaGetLastError());
  RB_CK(cudaDeviceSynchronize());
  std::vector<int> i0((size_t)rows * k), i1((size_t)rows * k);
  std::vector<uint32_t> w0((size_t)rows * k), w1((size_t)rows * k);
  RB_CK(cudaMemcpy(i0.data(), d.i0, i0.size() * 4, cudaMemcpyDeviceToHost));
  RB_CK(cudaMemcpy(i1.data(), d.i1, i1.size() * 4, cudaMemcpyDeviceToHost));
  RB_CK(cudaMemcpy(w0.data(), d.w0, w0.size() * 4, cudaMemcpyDeviceToHost));
  RB_CK(cudaMemcpy(w1.data(), d.w1, w1.size() * 4, cudaMemcpyDeviceToHost));
  for (int t = 0; t < rows; t++) {
    bool bi = memcmp(&i0[(size_t)t * k], &i1[(size_t)t * k], k * 4) != 0;
    bool bw = memcmp(&w0[(size_t)t * k], &w1[(size_t)t * k], k * 4) != 0;
    st.rows++;
    st.idx_bad += bi;
    st.w_bad += bw;
    if ((bi || bw) && st.printed < 8) {
      st.printed++;
      printf("  MISMATCH %s E=%d k=%d row %d:\n    old:", what, E, k, t);
      for (int j = 0; j < k; j++) printf(" %d:%08x", i0[(size_t)t * k + j], w0[(size_t)t * k + j]);
      printf("\n    new:");
      for (int j = 0; j < k; j++) printf(" %d:%08x", i1[(size_t)t * k + j], w1[(size_t)t * k + j]);
      printf("\n");
    }
  }
}

int main(int argc, char **argv) {
  long long nrows = 200000;
  unsigned long long seed = 1;
  int iters = 1000, reps = 5;
  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    if (a == "--rows" && i + 1 < argc) nrows = atoll(argv[++i]);
    else if (a == "--seed" && i + 1 < argc) seed = strtoull(argv[++i], nullptr, 10);
    else if (a == "--iters" && i + 1 < argc) iters = atoi(argv[++i]);
    else if (a == "--reps" && i + 1 < argc) reps = atoi(argv[++i]);
    else {
      fprintf(stderr, "usage: %s [--rows N] [--seed S] [--iters N] [--reps N]\n", argv[0]);
      return 2;
    }
  }
  cudaDeviceProp prop;
  RB_CK(cudaGetDeviceProperties(&prop, 0));
  printf("router_topk_exact: %s (sm_%d%d), rows %lld (E = 384), seed %llu\n", prop.name, prop.major, prop.minor, nrows, seed);

  Dev d;
  d.alloc();
  const int RB_KS[] = {1, 6, 8, 32};
  const int ES[] = {384, 257, 512};
  Rng rng{seed};
  bool ok = true;
  std::vector<float> bias(512), bonus(512);

  // ---- picks and weights: router_topk_par against router_topk
  for (int E : ES) {
    long long total = E == 384 ? nrows : std::max(1000LL, nrows / 10);
    Stats st[4];
    // fixed edge rows under every bias x bonus kind
    std::vector<float> edge;
    int ne = edge_rows(edge, E);
    for (int bk = 0; bk < NBIAS; bk++)
      for (int nk = 0; nk < NBONUS; nk++) {
        gen_bias(rng, bk, bias.data(), E);
        bool hb = gen_bonus(rng, nk, bonus.data(), E);
        for (int ki = 0; ki < 4; ki++)
          check_batch(d, edge.data(), ne, E, RB_KS[ki], bias.data(), hb ? bonus.data() : nullptr, (bk & 1) ? 1.f : 2.5f,
                      st[ki], "edge");
      }
    // random batches of 1,000 rows sharing a bias / bonus vector
    const int B = RB_ROWS;
    std::vector<float> lg((size_t)B * E);
    for (long long done = 0; done < total; done += B) {
      int rows = (int)std::min<long long>(B, total - done);
      int bk = rng.below(100), nk = rng.below(100);
      bk = bk < 30 ? 0 : bk < 42 ? 1 : bk < 47 ? 2 : bk < 62 ? 3 : bk < 77 ? 4 : bk < 81 ? 5 : bk < 84 ? 6 : bk < 93 ? 7 : 8;
      nk = nk < 40 ? 0 : nk < 50 ? 1 : nk < 70 ? 2 : nk < 85 ? 3 : 4;
      gen_bias(rng, bk, bias.data(), E);
      bool hb = gen_bonus(rng, nk, bonus.data(), E);
      int kg = RB_KS[rng.below(4)];
      for (int t = 0; t < rows; t++) gen_row(rng, &lg[(size_t)t * E], E, std::max(kg, 6));
      char what[64];
      snprintf(what, sizeof what, "bias=%s bonus=%s", BIAS_KIND[bk], BONUS_KIND[nk]);
      for (int ki = 0; ki < 4; ki++)
        check_batch(d, lg.data(), rows, E, RB_KS[ki], bias.data(), hb ? bonus.data() : nullptr, rng.below(2) ? 1.f : 2.5f,
                    st[ki], what);
    }
    for (int ki = 0; ki < 4; ki++) {
      bool pass = st[ki].idx_bad == 0 && st[ki].w_bad == 0;
      ok &= pass;
      printf("topk  E=%d k=%-2d rows %8lld  idx mismatches %lld  weight mismatches %lld  %s\n", E, RB_KS[ki], st[ki].rows,
             st[ki].idx_bad, st[ki].w_bad, pass ? "PASS" : "FAIL");
    }
  }

  // ---- router_publish_par against router_publish (one row per launch, E = 384, k = 6 and 8, dim 5120)
  {
    const int E = 384, dim = 5120, xbytes = 1024 + dim * 4, nsample = (int)std::min<long long>(3000, std::max(200LL, nrows / 50));
    float *dx;
    uint8_t *x0, *x1;
    int *p0, *p1;
    RB_CK(cudaMalloc(&dx, dim * 4));
    RB_CK(cudaMalloc(&x0, xbytes));
    RB_CK(cudaMalloc(&x1, xbytes));
    RB_CK(cudaMalloc(&p0, 512));
    RB_CK(cudaMalloc(&p1, 512));
    std::vector<float> lg(E), xv(dim);
    std::vector<uint8_t> h0(xbytes), h1(xbytes);
    std::vector<uint32_t> q0(128), q1(128);
    long long bad = 0, rows = 0;
    for (int s = 0; s < nsample; s++) {
      int k = (s & 1) ? 8 : 6;
      int bk = s < NBIAS * NBONUS ? s % NBIAS : rng.below(NBIAS), nk = s < NBIAS * NBONUS ? s / NBIAS : rng.below(NBONUS);
      gen_bias(rng, bk, bias.data(), E);
      bool hb = gen_bonus(rng, nk, bonus.data(), E);
      gen_row(rng, lg.data(), E, k);
      for (int i = 0; i < dim; i++) xv[i] = rng.uni() < 0.01 ? special(rng) : rng.normal();
      RB_CK(cudaMemcpy(d.lg, lg.data(), E * 4, cudaMemcpyHostToDevice));
      RB_CK(cudaMemcpy(d.bias, bias.data(), E * 4, cudaMemcpyHostToDevice));
      RB_CK(cudaMemcpy(d.bonus, bonus.data(), E * 4, cudaMemcpyHostToDevice));
      RB_CK(cudaMemcpy(dx, xv.data(), dim * 4, cudaMemcpyHostToDevice));
      RB_CK(cudaMemset(x0, 0, xbytes));
      RB_CK(cudaMemset(x1, 0, xbytes));
      RB_CK(cudaMemset(p0, 0xa5, 512));
      RB_CK(cudaMemset(p1, 0x5a, 512));
      const float *bp = hb ? d.bonus : nullptr;
      uint32_t seq = 1000 + s;
      int tword = 1 | ((s % 3) << 29);
      router_publish<<<1, 1024>>>(d.lg, d.bias, p0, (float *)((uint8_t *)p0 + 256), E, k, 2.5f, bp, dx, dim, x0, seq, tword);
      RB_CK(cudaGetLastError());
      router_publish_par<<<1, 1024>>>(d.lg, d.bias, p1, (float *)((uint8_t *)p1 + 256), E, k, 2.5f, bp, dx, dim, x1, seq, tword);
      RB_CK(cudaGetLastError());
      RB_CK(cudaDeviceSynchronize());
      RB_CK(cudaMemcpy(q0.data(), p0, 512, cudaMemcpyDeviceToHost));
      RB_CK(cudaMemcpy(q1.data(), p1, 512, cudaMemcpyDeviceToHost));
      RB_CK(cudaMemcpy(h0.data(), x0, xbytes, cudaMemcpyDeviceToHost));
      RB_CK(cudaMemcpy(h1.data(), x1, xbytes, cudaMemcpyDeviceToHost));
      memset(&h0[8], 0, 8), memset(&h1[8], 0, 8);  // bytes 8..16: the publication's globaltimer stamp
      bool b = memcmp(q0.data(), q1.data(), k * 4) != 0 || memcmp(&q0[64], &q1[64], k * 4) != 0 || h0 != h1;
      rows++;
      bad += b;
      if (b && bad <= 4) printf("  MISMATCH publish sample %d k=%d bias=%s bonus=%s\n", s, k, BIAS_KIND[bk], BONUS_KIND[nk]);
    }
    bool pass = bad == 0;
    ok &= pass;
    printf("publish E=384 k=6/8 dim=5120 rows %lld  mismatches (picks, weights or exchange bytes) %lld  %s\n", rows, bad,
           pass ? "PASS" : "FAIL");
    cudaFree(dx), cudaFree(x0), cudaFree(x1), cudaFree(p0), cudaFree(p1);
  }
  printf("%s\n", ok ? "EXACT: PASS" : "EXACT: FAIL");

  // ---- timing at the production shape (1 row, E = 384)
  if (iters > 0 && reps > 0) {
    const int E = 384, dim = 5120, xbytes = 1024 + dim * 4;
    std::vector<float> lg(E), xv(dim);
    for (int e = 0; e < E; e++) lg[e] = 2.f * rng.normal();
    for (int e = 0; e < E; e++) bias[e] = 0.1f * rng.normal();
    for (int i = 0; i < dim; i++) xv[i] = rng.normal();
    RB_CK(cudaMemcpy(d.lg, lg.data(), E * 4, cudaMemcpyHostToDevice));
    RB_CK(cudaMemcpy(d.bias, bias.data(), E * 4, cudaMemcpyHostToDevice));
    float *dx;
    int *pk;
    uint8_t *hx, *hxd;
    RB_CK(cudaMalloc(&dx, dim * 4));
    RB_CK(cudaMalloc(&pk, 512));
    RB_CK(cudaMemcpy(dx, xv.data(), dim * 4, cudaMemcpyHostToDevice));
    RB_CK(cudaHostAlloc(&hx, xbytes, cudaHostAllocMapped));
    RB_CK(cudaHostGetDevicePointer(&hxd, hx, 0));
    cudaEvent_t e0, e1;
    RB_CK(cudaEventCreate(&e0));
    RB_CK(cudaEventCreate(&e1));
    float *pw = (float *)((uint8_t *)pk + 256);
    auto launch = [&](int arm, int k, uint32_t seq) {
      switch (arm) {
        case 0: router_topk<<<1, 32>>>(d.lg, d.bias, pk, pw, E, k, 2.5f, nullptr); break;
        case 1: router_topk_par<<<1, 384>>>(d.lg, d.bias, pk, pw, E, k, 2.5f, nullptr); break;
        case 2: router_publish<<<1, 1024>>>(d.lg, d.bias, pk, pw, E, k, 2.5f, nullptr, dx, dim, hxd, seq, 1); break;
        default: router_publish_par<<<1, 1024>>>(d.lg, d.bias, pk, pw, E, k, 2.5f, nullptr, dx, dim, hxd, seq, 1); break;
      }
    };
    static const char *ARM[] = {"router_topk (warp, block 32)", "router_topk_par (block 384)",
                                "router_publish (block 1024)", "router_publish_par (block 1024)"};
    const int cases[][2] = {{0, 8}, {1, 8}, {0, 6}, {1, 6}, {2, 6}, {3, 6}};
    printf("timing: %d launches x %d reps, mean us per launch\n", iters, reps);
    for (int c = 0; c < 6; c += 2) {
      std::vector<float> t[2];
      for (int rep = 0; rep < reps; rep++)
        for (int a = 0; a < 2; a++) {
          int arm = cases[c + a][0], k = cases[c + a][1];
          for (int i = 0; i < 50; i++) launch(arm, k, i);
          RB_CK(cudaEventRecord(e0));
          for (int i = 0; i < iters; i++) launch(arm, k, i);
          RB_CK(cudaEventRecord(e1));
          RB_CK(cudaEventSynchronize(e1));
          RB_CK(cudaGetLastError());
          float ms;
          RB_CK(cudaEventElapsedTime(&ms, e0, e1));
          t[a].push_back(ms * 1000.f / iters);
        }
      for (int a = 0; a < 2; a++) {
        std::vector<float> s = t[a];
        std::sort(s.begin(), s.end());
        printf("  %-34s k=%d  median %7.3f us  reps:", ARM[cases[c + a][0]], cases[c + a][1], s[s.size() / 2]);
        for (float v : t[a]) printf(" %.3f", v);
        printf("\n");
      }
    }
    cudaFreeHost(hx), cudaFree(dx), cudaFree(pk);
  }
  return ok ? 0 : 1;
}
