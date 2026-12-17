// [qwen4exp] Qwen3.8-Flash-Next gated delta net (GDN) layers: conv, decode step, prefill scans, output norm.
// Mirrors llama.cpp 3cf03257 src/models/qwen4exp.cpp build_layer_attn_linear and the ggml ops it runs
// (ggml/src/ggml-cpu/ops.cpp ggml_compute_forward_ssm_conv_f32, _rms_norm_f32, _gated_delta_net_one_chunk).
// tests/gpu_qwen_gdn.rs checks every kernel against an FP64 reference and a literal FP32 copy of those ggml ops, and
// shows the launch configurations.
//
// Shapes: head size S = 128, 16 key heads, 48 value heads. Value head h reads key head h % 16 (ggml_repeat_4d tiles
// the key heads; the fused op indexes iq1 = iv1 % neq1). Per token, f32 row-major:
//   qkv / y   [T][10240]  q (16 x 128) | k (16 x 128) | v (48 x 128)
//   alpha, beta logits    [T][ld_ab], value head h at column h (the ssm_alpha / ssm_beta projections)
//   dt (ssm_dt.bias), ssm_a [48]; conv_w (ssm_conv1d.weight) [10240][4], tap 3 = current token
//   conv state [10240][3] oldest first (ggml's r_l row); GDN state [48][128 (v col j)][128 (k row i)] = S[i][j],
//   ggml's s_l layout (row j contiguous over the key dimension)
//   core output o [T][6144] (head-major, = ggml's attn_output), z [T][ldz], final [T][ldo]
// Math per value head and token (ggml_compute_forward_gated_delta_net_one_chunk, K = 1):
//   g = softplus(alpha + dt) * ssm_a;  beta = sigmoid(beta_logit)
//   S *= exp(g);  delta_j = (v_j - sum_i S[i][j] k_i) * beta;  S[i][j] += k_i delta_j;  o_j = sum_i S[i][j] q_i / sqrt(128)
// then final = rms_norm(o, eps) * ssm_norm * sigmoid(z) per head (build_norm_gated).

#define QW_S 128
#define QW_HK 16
#define QW_HV 48
#define QW_CONV 10240
#define QW_KOFF 2048
#define QW_VOFF 4096
#define QW_VDIM 6144
#define QW_SCALE 0.08838834764831845f  // 1 / sqrtf(128)

// ggml-cpu unary-ops.cpp op_softplus / op_sigmoid, vec.h ggml_silu_f32
__device__ __forceinline__ float qw_softplus(float x) { return x > 20.f ? x : logf(1.f + expf(x)); }
__device__ __forceinline__ float qw_sigmoid(float x) { return 1.f / (1.f + expf(-x)); }
__device__ __forceinline__ float qw_gate(float alpha, float dt, float a) { return qw_softplus(alpha + dt) * a; }

__device__ __forceinline__ void qw_cp16(void *smem, const void *gmem) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"((unsigned)__cvta_generic_to_shared(smem)), "l"(gmem));
}
__device__ __forceinline__ void qw_cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
__device__ __forceinline__ void qw_cp_wait_all() { asm volatile("cp.async.wait_group 0;\n" ::: "memory"); }

// ---------------------------------------------------------------- depthwise causal conv + SiLU (+ q/k L2 norm)
// y[t][c] = silu(sum_k w[c][k] * xin_c(t - 3 + k)), xin_c(t < 0) from the conv state; then, when l2 != 0, every q and
// k head (channels [0, 4096)) of every token is divided by sqrt(sum x^2 + eps) (build_gdn_l2_norm: ggml_scale(
// ggml_rms_norm(x, eps / 128), 1 / sqrt(128))). The state becomes the last three inputs of [state | x].
// Any T >= 1 (decode is T = 1). x rows have stride ldx floats; y must not alias x.
// Launch: grid (80, ceil(T / 16)), block 128, no dynamic smem.
#define QW_CONV_TT 16
// Rows t0 .. t0 + n - 1 (n <= 16) of one channel: v[i] = silu(conv), the window (a0, a1, a2) the three inputs before
// row t0; then the per-head L2 norm of q / k (a block of 128 channels is one head) when l2.
__device__ __forceinline__ void qw_conv_rows(const float *__restrict__ x, int ldx, int c, float4 wc, float a0, float a1,
                                             float a2, int t0, int n, int l2, float eps, float (&v)[QW_CONV_TT],
                                             float (&sh)[4][QW_CONV_TT]) {
#pragma unroll
  for (int i = 0; i < QW_CONV_TT; ++i) {
    v[i] = 0.f;
    if (i < n) {
      const float xi = x[(size_t)(t0 + i) * ldx + c];
      float s = 0.f;  // ggml_compute_forward_ssm_conv_f32: sumf += s[i0] * c[i0], i0 = 0..3
      s += a0 * wc.x;
      s += a1 * wc.y;
      s += a2 * wc.z;
      s += xi * wc.w;
      v[i] = s / (1.f + expf(-s));
      a0 = a1, a1 = a2, a2 = xi;
    }
  }
  if (l2 && blockIdx.x < 2 * QW_HK) {  // uniform per block: a block is one q or k head
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
#pragma unroll
    for (int i = 0; i < QW_CONV_TT; ++i) {
      const float ss = warp_sum(v[i] * v[i]);
      if (lane == 0) sh[wid][i] = ss;
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < QW_CONV_TT; ++i) {
      const float mean = (sh[0][i] + sh[1][i] + sh[2][i] + sh[3][i]) / (float)QW_S;
      const float sc = 1.f / sqrtf(mean + eps / (float)QW_S);
      v[i] = v[i] * sc * QW_SCALE;
    }
  }
}

template <int HV>
__device__ __forceinline__ void qw_gdn_conv_body(const float *__restrict__ x, int ldx, const float *__restrict__ w,
                                                 float *__restrict__ cst, float *__restrict__ y, int T, int l2,
                                                 float eps) {
  constexpr int CONV = 4096 + HV * QW_S;
  __shared__ float sh[4][QW_CONV_TT];
  const int c = blockIdx.x * 128 + threadIdx.x;
  const int t0 = blockIdx.y * QW_CONV_TT;
  const int n = min(QW_CONV_TT, T - t0);
  const float4 wc = reinterpret_cast<const float4 *>(w)[c];
  float a0, a1, a2, h0 = 0.f, h1 = 0.f, h2 = 0.f;
  if (t0 == 0) {
    // only this block reads the old state, and the same thread writes the new one below: no race between blocks
    h0 = cst[c * 3 + 0], h1 = cst[c * 3 + 1], h2 = cst[c * 3 + 2];
    a0 = h0, a1 = h1, a2 = h2;
  } else {
    a0 = x[(size_t)(t0 - 3) * ldx + c], a1 = x[(size_t)(t0 - 2) * ldx + c], a2 = x[(size_t)(t0 - 1) * ldx + c];
  }
  float v[QW_CONV_TT];
  qw_conv_rows(x, ldx, c, wc, a0, a1, a2, t0, n, l2, eps, v, sh);
#pragma unroll
  for (int i = 0; i < QW_CONV_TT; ++i)
    if (i < n) y[(size_t)(t0 + i) * CONV + c] = v[i];
  if (t0 == 0) {
#pragma unroll
    for (int m = 0; m < 3; ++m) {
      const int idx = T + m;  // position in [state(3) | x(T)]
      cst[c * 3 + m] = idx < 3 ? (idx == 0 ? h0 : idx == 1 ? h1 : h2) : x[(size_t)(idx - 3) * ldx + c];
    }
  }
}

extern "C" __global__ void __launch_bounds__(128) qw_gdn_conv(const float *__restrict__ x, int ldx, const float *__restrict__ w,
                                                              float *__restrict__ cst, float *__restrict__ y, int T, int l2,
                                                              float eps) {
  pdl_entry();
  qw_gdn_conv_body<48>(x, ldx, w, cst, y, T, l2, eps);
}

extern "C" __global__ void __launch_bounds__(128) qw_gdn_conv_hv32(const float *__restrict__ x, int ldx, const float *__restrict__ w,
                                                                   float *__restrict__ cst, float *__restrict__ y, int T, int l2,
                                                                   float eps) {
  pdl_entry();
  qw_gdn_conv_body<32>(x, ldx, w, cst, y, T, l2, eps);
}

// ---------------------------------------------------------------- one token of one state column, shared by the scans
// The thread holds S[i][j] for its column j and rows i = 4 * (p + LPC * r) + e (r < 32 / LPC); LPC consecutive lanes
// hold one column. k4 / q4: the head's normalized k / q as float4. Returns o_j (scaled), the same value in every lane of
// the column (and delta_j in dout). Op order as ggml: decay, S^T k, delta, rank-1 update, S^T q.
template <int LPC>
__device__ __forceinline__ float qw_token(float4 (&s)[32 / LPC], const float4 *k4, const float4 *q4, int p, float eg,
                                          float beta, float v, float &dout) {
  constexpr int NR = 32 / LPC;
  float4 kr[NR];
  float ax = 0.f, ay = 0.f, az = 0.f, aw = 0.f;
#pragma unroll
  for (int r = 0; r < NR; ++r) {
    kr[r] = k4[p + LPC * r];
    s[r].x *= eg, s[r].y *= eg, s[r].z *= eg, s[r].w *= eg;
    ax = fmaf(s[r].x, kr[r].x, ax), ay = fmaf(s[r].y, kr[r].y, ay);
    az = fmaf(s[r].z, kr[r].z, az), aw = fmaf(s[r].w, kr[r].w, aw);
  }
  float kv = (ax + ay) + (az + aw);
#pragma unroll
  for (int o = 1; o < LPC; o <<= 1) kv += __shfl_xor_sync(0xffffffff, kv, o);
  const float d = (v - kv) * beta;
  dout = d;
  ax = ay = az = aw = 0.f;
#pragma unroll
  for (int r = 0; r < NR; ++r) {
    const float4 q = q4[p + LPC * r];
    s[r].x = fmaf(kr[r].x, d, s[r].x), s[r].y = fmaf(kr[r].y, d, s[r].y);
    s[r].z = fmaf(kr[r].z, d, s[r].z), s[r].w = fmaf(kr[r].w, d, s[r].w);
    ax = fmaf(s[r].x, q.x, ax), ay = fmaf(s[r].y, q.y, ay);
    az = fmaf(s[r].z, q.z, az), aw = fmaf(s[r].w, q.w, aw);
  }
  float o = (ax + ay) + (az + aw);
#pragma unroll
  for (int off = 1; off < LPC; off <<= 1) o += __shfl_xor_sync(0xffffffff, o, off);
  return o * QW_SCALE;
}

// ---------------------------------------------------------------- decode: one token, all 48 heads, fused
// y: qw_gdn_conv's output for the token (q / k normalized). alpha / beta: the token's logits [48]. Updates the state in
// place. z != nullptr: out[h * 128 + j] = rms_norm(o_h)[j] * norm_w[j] * sigmoid(z[h * 128 + j]) (the gated norm);
// z == nullptr: out = the raw core output o.
// Launch: grid (48, ns), block 512 / ns (ns in {1, 2, 4, 8}: column tiles a head), no dynamic smem. The fused norm needs
// the whole head in one block: ns > 1 requires z == nullptr (then qw_gdn_out_norm with T = 1).
// [qwen4-35b] PF (qw_gdn_step_pf, QW_PF_L2): the state, last written by the layer's previous step (at least two
// launches back), is loaded before the kernel's own pdl_entry, beside the previous kernel's tail; the same arithmetic.
template <bool PF>
__device__ __forceinline__ void qw_gdn_step_body(const float *__restrict__ y, const float *__restrict__ alpha,
                                                 const float *__restrict__ beta, const float *__restrict__ dt,
                                                 const float *__restrict__ ssm_a, float *__restrict__ state,
                                                 const float *__restrict__ z, const float *__restrict__ norm_w,
                                                 float *__restrict__ out, float eps) {
  __shared__ float sh[32];
  const int h = blockIdx.x, kh = h % QW_HK, p = threadIdx.x & 3, j = blockIdx.y * (blockDim.x >> 2) + (threadIdx.x >> 2);
  float4 *st = reinterpret_cast<float4 *>(state + ((size_t)h * QW_S + j) * QW_S);
  float4 s[8];
#pragma unroll
  for (int r = 0; r < 8; ++r) s[r] = st[p + 4 * r];
  if constexpr (PF) pdl_entry();
  const float eg = expf(qw_gate(alpha[h], dt[h], ssm_a[h]));
  const float b = qw_sigmoid(beta[h]);
  float d;
  const float o = qw_token<4>(s, reinterpret_cast<const float4 *>(y + QW_KOFF + kh * QW_S),
                              reinterpret_cast<const float4 *>(y + kh * QW_S), p, eg, b, y[QW_VOFF + h * QW_S + j], d);
#pragma unroll
  for (int r = 0; r < 8; ++r) st[p + 4 * r] = s[r];
  if (z == nullptr) {
    if (p == 0) out[h * QW_S + j] = o;
    return;
  }
  const float ss = block_sum(p == 0 ? o * o : 0.f, sh);
  const float sc = 1.f / sqrtf(ss / (float)QW_S + eps);
  if (p == 0) out[h * QW_S + j] = o * sc * norm_w[j] * qw_sigmoid(z[h * QW_S + j]);
}

extern "C" __global__ void __launch_bounds__(512) qw_gdn_step(const float *__restrict__ y, const float *__restrict__ alpha,
                                                              const float *__restrict__ beta, const float *__restrict__ dt,
                                                              const float *__restrict__ ssm_a, float *__restrict__ state,
                                                              const float *__restrict__ z, const float *__restrict__ norm_w,
                                                              float *__restrict__ out, float eps) {
  pdl_entry();
  qw_gdn_step_body<false>(y, alpha, beta, dt, ssm_a, state, z, norm_w, out, eps);
}

// a pass's first step of the layer only (a later token's state is its predecessor's output)
extern "C" __global__ void __launch_bounds__(512) qw_gdn_step_pf(const float *__restrict__ y, const float *__restrict__ alpha,
                                                                 const float *__restrict__ beta, const float *__restrict__ dt,
                                                                 const float *__restrict__ ssm_a, float *__restrict__ state,
                                                                 const float *__restrict__ z, const float *__restrict__ norm_w,
                                                                 float *__restrict__ out, float eps) {
  qw_gdn_step_body<true>(y, alpha, beta, dt, ssm_a, state, z, norm_w, out, eps);
}

// ---------------------------------------------------------------- speculative verify windows (T <= QW_VMAX tokens)
// A window of T draft tokens is scored in one forward, then only the first n (known after it) are kept. The window's
// state changes stay pending: the next qw_gdn_verify of the layer first commits the n pending tokens (n = *pend_n,
// one device int for all layers, written after acceptance), then runs its own T tokens from the committed state, which
// stays in registers, and records them as the new pending window. Per layer and window the recurrent state is read
// and written once (a decode step's traffic) whatever T and n are; nothing is replayed.
// Committing repeats the step's own operations on the stored per-token exp(g), k and delta (S *= exp(g);
// S += k delta^T), and the window's tokens run exactly qw_gdn_conv + qw_gdn_step's arithmetic: outputs and committed
// states are bit-identical to sequential decode steps (tests/gpu_qwen_gdn.rs verify_*).
//
// One kernel a layer: conv + SiLU + L2 norm, gates, commit, recurrence, gated norm. Block h (value head) convolves its
// key head's q / k channels (as do the 2 other value heads of that key head) and its v channels. So that no block
// reads a conv buffer another block writes, the conv state and the pending raw inputs are double-buffered: a call
// reads (cst_in, px_in) and writes (cst_out, px_out); the next call of the layer swaps them. The recurrent state and
// its pending rows are per value head and stay in place.
// Per layer: conv state 2 x [10240][3], pending inputs px 2 x [QW_VMAX][10240], pending GDN rows pend [QW_PEND]
// (per token: k [48][128] | delta [48][128] | exp(g) [48]). pend_n may be null (nothing pending: first window).
// T = 0 only commits (before going back to qw_gdn_conv / qw_gdn_step / the prefill kernels with cst_out; then
// *pend_n = 0). x: the window's raw qkv rows [T][ldx]; alpha / beta [T][ld_ab]; out [T][ldo] = the gated norm with
// z [T][ldz] (z null: the raw core output).
// Launch: grid 48, block 512, no dynamic smem.
#define QW_VMAX 16
#define QW_PEND_TOK (2 * QW_VDIM + QW_HV)
#define QW_PEND (QW_VMAX * QW_PEND_TOK)
// [qwen4-35b] PF (qw_gdn_verify_v8_hv32_pf, QW_PF_L2): the commit of the previous window (its state, pending rows and
// pend_n, all written before the pass) runs before the kernel's own pdl_entry, beside the previous kernel's tail; the
// same arithmetic
template <int V, bool OPT, int HV = 48, bool PF = false>
__device__ __forceinline__ void qw_gdn_verify_body(
    const float *__restrict__ x, int ldx, const float *__restrict__ conv_w, const float *__restrict__ cst_in,
    const float *__restrict__ px_in, float *__restrict__ cst_out, float *__restrict__ px_out, const float *__restrict__ alpha,
    const float *__restrict__ beta, int ld_ab, const float *__restrict__ dt, const float *__restrict__ ssm_a,
    float *__restrict__ state, float *__restrict__ pend, const int *__restrict__ pend_n, const float *__restrict__ z, int ldz,
    const float *__restrict__ norm_w, float *__restrict__ out, int ldo, int T, float eps) {
  constexpr int VDIM = HV * QW_S;
  constexpr int CONV = 4096 + VDIM;
  constexpr int PEND_TOK = 2 * VDIM + HV;
  __shared__ __align__(16) float sA[V][QW_S];  // pending k rows, then this window's raw outputs o
  __shared__ __align__(16) float sB[V][QW_S];  // pending deltas
  __shared__ __align__(16) float sq[V][QW_S], sk[V][QW_S], sv[V][QW_S];
  __shared__ float sg[V], sb[V], spg[V], sh[2][4][V];
  const int h = blockIdx.x, kh = h % QW_HK, tid = threadIdx.x, p = tid & 3, j = tid >> 2;
  const size_t soff = ((size_t)h * QW_S + j) * QW_S;
  float4 *st = reinterpret_cast<float4 *>(state + soff);
  float4 s[8];
#pragma unroll
  for (int r = 0; r < 8; ++r) {
    if constexpr (OPT) s[r] = __ldcs(&st[p + 4 * r]);
    else s[r] = st[p + 4 * r];
  }
  const int np = pend_n ? *pend_n : 0;
  float *pk = pend + h * QW_S, *pd = pend + VDIM + h * QW_S, *pg = pend + 2 * VDIM + h;
  for (int e = tid; e < np * 64; e += 512) {
    const int t = e >> 6, w = e & 63;
    if (w < 32) qw_cp16(&sA[t][w * 4], pk + t * PEND_TOK + w * 4);
    else qw_cp16(&sB[t][(w - 32) * 4], pd + t * PEND_TOK + (w - 32) * 4);
  }
  qw_cp_commit();
  if (tid < np) spg[tid] = pg[tid * PEND_TOK];
  if constexpr (PF) {
    qw_cp_wait_all();
    __syncthreads();  // pending rows in shared memory
    if (np > 0) {
      for (int t = 0; t < np; ++t) {
        const float eg = spg[t], d = sB[t][j];
        const float4 *k4 = reinterpret_cast<const float4 *>(sA[t]);
#pragma unroll
        for (int r = 0; r < 8; ++r) {
          const float4 k = k4[p + 4 * r];
          s[r].x *= eg, s[r].y *= eg, s[r].z *= eg, s[r].w *= eg;
          s[r].x = fmaf(k.x, d, s[r].x), s[r].y = fmaf(k.y, d, s[r].y);
          s[r].z = fmaf(k.z, d, s[r].z), s[r].w = fmaf(k.w, d, s[r].w);
        }
      }
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        if constexpr (OPT) __stcs(&st[p + 4 * r], s[r]);
        else st[p + 4 * r] = s[r];
      }
    }
    pdl_entry();
  }
  if (tid < T) {
    sg[tid] = expf(qw_gate(alpha[(size_t)tid * ld_ab + h], dt[h], ssm_a[h]));
    sb[tid] = qw_sigmoid(beta[(size_t)tid * ld_ab + h]);
  }
  // conv: thread < 384 = channel (q of kh | k of kh | v of h); the committed window, then this window's T rows
  const int kind = tid >> 7, ci = tid & 127;  // kind 0 q, 1 k, 2 v
  float v[V];
  if (kind < 3) {
    const int c = kind == 0 ? kh * QW_S + ci : kind == 1 ? QW_KOFF + kh * QW_S + ci : QW_VOFF + h * QW_S + ci;
    const bool owner = kind == 2 || h < QW_HK;  // one writer per channel
    float a0, a1, a2;
    if constexpr (OPT) {
      if (np >= 3) {
        a0 = px_in[(size_t)(np - 3) * CONV + c];
        a1 = px_in[(size_t)(np - 2) * CONV + c];
        a2 = px_in[(size_t)(np - 1) * CONV + c];
      } else if (np == 2) {
        a0 = cst_in[c * 3 + 2];
        a1 = px_in[(size_t)0 * CONV + c];
        a2 = px_in[(size_t)1 * CONV + c];
      } else if (np == 1) {
        a0 = cst_in[c * 3 + 1];
        a1 = cst_in[c * 3 + 2];
        a2 = px_in[(size_t)0 * CONV + c];
      } else {
        a0 = cst_in[c * 3 + 0];
        a1 = cst_in[c * 3 + 1];
        a2 = cst_in[c * 3 + 2];
      }
    } else {
      a0 = cst_in[c * 3 + 0], a1 = cst_in[c * 3 + 1], a2 = cst_in[c * 3 + 2];
      for (int t = 0; t < np; ++t) {
        const float xi = px_in[(size_t)t * CONV + c];
        a0 = a1, a1 = a2, a2 = xi;
      }
    }
    if (owner) cst_out[c * 3 + 0] = a0, cst_out[c * 3 + 1] = a1, cst_out[c * 3 + 2] = a2;
    const float4 wc = reinterpret_cast<const float4 *>(conv_w)[c];
#pragma unroll
    for (int i = 0; i < V; ++i) {
      if constexpr (OPT) {
        if (i >= T) break;
      }
      v[i] = 0.f;
      if (i < T) {
        const float xi = x[(size_t)i * ldx + c];
        if (owner) px_out[(size_t)i * CONV + c] = xi;
        float sum = 0.f;  // as qw_gdn_conv
        sum += a0 * wc.x;
        sum += a1 * wc.y;
        sum += a2 * wc.z;
        sum += xi * wc.w;
        v[i] = sum / (1.f + expf(-sum));
        a0 = a1, a1 = a2, a2 = xi;
      }
    }
    if (kind < 2) {
      const int wid = (tid >> 5) & 3, lane = tid & 31;
#pragma unroll
      for (int i = 0; i < V; ++i) {
        if constexpr (OPT) {
          if (i >= T) break;
        }
        const float ss = warp_sum(v[i] * v[i]);
        if (lane == 0 && i < T) sh[kind][wid][i] = ss;
      }
    }
  }
  __syncthreads();
  if (kind < 3) {
#pragma unroll
    for (int i = 0; i < V; ++i) {
      if constexpr (OPT) {
        if (i >= T) break;
      }
      if (i < T) {
        float val = v[i];
        if (kind < 2) {
          const float mean = (sh[kind][0][i] + sh[kind][1][i] + sh[kind][2][i] + sh[kind][3][i]) / (float)QW_S;
          const float sc = 1.f / sqrtf(mean + eps / (float)QW_S);
          val = val * sc * QW_SCALE;
        }
        (kind == 0 ? sq : kind == 1 ? sk : sv)[i][ci] = val;
      }
    }
  }
  if constexpr (!PF) {
    qw_cp_wait_all();
    __syncthreads();  // pending rows and this window's inputs in shared memory
    if (np > 0) {
      for (int t = 0; t < np; ++t) {
        const float eg = spg[t], d = sB[t][j];
        const float4 *k4 = reinterpret_cast<const float4 *>(sA[t]);
#pragma unroll
        for (int r = 0; r < 8; ++r) {
          const float4 k = k4[p + 4 * r];
          s[r].x *= eg, s[r].y *= eg, s[r].z *= eg, s[r].w *= eg;
          s[r].x = fmaf(k.x, d, s[r].x), s[r].y = fmaf(k.y, d, s[r].y);
          s[r].z = fmaf(k.z, d, s[r].z), s[r].w = fmaf(k.w, d, s[r].w);
        }
      }
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        if constexpr (OPT) __stcs(&st[p + 4 * r], s[r]);
        else st[p + 4 * r] = s[r];
      }
    }
  }
  if (T == 0) return;  // uniform
  __syncthreads();  // sA's pending rows are read: it takes the outputs
  for (int t = 0; t < T; ++t) {
    float d;
    const float o = qw_token<4>(s, reinterpret_cast<const float4 *>(sk[t]), reinterpret_cast<const float4 *>(sq[t]), p, sg[t],
                                sb[t], sv[t][j], d);
    if (p == 0) {
      sA[t][j] = o;
      pd[t * PEND_TOK + j] = d;
    }
  }
  for (int e = tid; e < T * 32; e += 512)
    reinterpret_cast<float4 *>(pk + (e >> 5) * PEND_TOK)[e & 31] = reinterpret_cast<const float4 *>(sk[e >> 5])[e & 31];
  if (tid < T) pg[tid * PEND_TOK] = sg[tid];
  __syncthreads();
  // gated norm, a warp per token; the sum of squares in qw_gdn_step's block_sum order (bit-identical outputs)
  const int w = tid >> 5, lane = tid & 31;
  if (w < T) {
    float part = 0.f;
    if (lane < 16) {
      const float *ov = &sA[w][8 * lane];
      float q2[8];
#pragma unroll
      for (int m = 0; m < 8; ++m) q2[m] = __fmul_rn(ov[m], ov[m]);  // no FMA contraction into the sums below
      part = ((q2[0] + q2[4]) + (q2[2] + q2[6])) + ((q2[1] + q2[5]) + (q2[3] + q2[7]));
    }
    const float ss = warp_sum(part);
    const float sc = 1.f / sqrtf(ss / (float)QW_S + eps);
#pragma unroll
    for (int m = 0; m < 4; ++m) {
      const int jj = lane + 32 * m;
      const float o = sA[w][jj];
      out[(size_t)w * ldo + h * QW_S + jj] = z ? o * sc * norm_w[jj] * qw_sigmoid(z[(size_t)w * ldz + h * QW_S + jj]) : o;
    }
  }
}

extern "C" __global__ void __launch_bounds__(512) qw_gdn_verify(
    const float *__restrict__ x, int ldx, const float *__restrict__ conv_w, const float *__restrict__ cst_in,
    const float *__restrict__ px_in, float *__restrict__ cst_out, float *__restrict__ px_out, const float *__restrict__ alpha,
    const float *__restrict__ beta, int ld_ab, const float *__restrict__ dt, const float *__restrict__ ssm_a,
    float *__restrict__ state, float *__restrict__ pend, const int *__restrict__ pend_n, const float *__restrict__ z, int ldz,
    const float *__restrict__ norm_w, float *__restrict__ out, int ldo, int T, float eps) {
  pdl_entry();
  qw_gdn_verify_body<QW_VMAX, false, 48>(x, ldx, conv_w, cst_in, px_in, cst_out, px_out, alpha, beta, ld_ab, dt, ssm_a,
                                         state, pend, pend_n, z, ldz, norm_w, out, ldo, T, eps);
}

extern "C" __global__ void __launch_bounds__(512) qw_gdn_verify_hv32(
    const float *__restrict__ x, int ldx, const float *__restrict__ conv_w, const float *__restrict__ cst_in,
    const float *__restrict__ px_in, float *__restrict__ cst_out, float *__restrict__ px_out, const float *__restrict__ alpha,
    const float *__restrict__ beta, int ld_ab, const float *__restrict__ dt, const float *__restrict__ ssm_a,
    float *__restrict__ state, float *__restrict__ pend, const int *__restrict__ pend_n, const float *__restrict__ z, int ldz,
    const float *__restrict__ norm_w, float *__restrict__ out, int ldo, int T, float eps) {
  pdl_entry();
  qw_gdn_verify_body<QW_VMAX, false, 32>(x, ldx, conv_w, cst_in, px_in, cst_out, px_out, alpha, beta, ld_ab, dt, ssm_a,
                                         state, pend, pend_n, z, ldz, norm_w, out, ldo, T, eps);
}

// QW_GDN_V8: V = 8 (MAXT <= 8): halves smem (40.5 -> 20.5 KB), cuts 8 regs/thread, breaks early on i >= T, skips
// dead conv-state loads for np >= 1, and streams the 110.6 MB state tensor with __ldcs / __stcs (100% bit-exact).
extern "C" __global__ void __launch_bounds__(512) qw_gdn_verify_v8(
    const float *__restrict__ x, int ldx, const float *__restrict__ conv_w, const float *__restrict__ cst_in,
    const float *__restrict__ px_in, float *__restrict__ cst_out, float *__restrict__ px_out, const float *__restrict__ alpha,
    const float *__restrict__ beta, int ld_ab, const float *__restrict__ dt, const float *__restrict__ ssm_a,
    float *__restrict__ state, float *__restrict__ pend, const int *__restrict__ pend_n, const float *__restrict__ z, int ldz,
    const float *__restrict__ norm_w, float *__restrict__ out, int ldo, int T, float eps) {
  pdl_entry();
  qw_gdn_verify_body<8, true, 48>(x, ldx, conv_w, cst_in, px_in, cst_out, px_out, alpha, beta, ld_ab, dt, ssm_a,
                                  state, pend, pend_n, z, ldz, norm_w, out, ldo, T, eps);
}

extern "C" __global__ void __launch_bounds__(512) qw_gdn_verify_v8_pf(
    const float *__restrict__ x, int ldx, const float *__restrict__ conv_w, const float *__restrict__ cst_in,
    const float *__restrict__ px_in, float *__restrict__ cst_out, float *__restrict__ px_out, const float *__restrict__ alpha,
    const float *__restrict__ beta, int ld_ab, const float *__restrict__ dt, const float *__restrict__ ssm_a,
    float *__restrict__ state, float *__restrict__ pend, const int *__restrict__ pend_n, const float *__restrict__ z, int ldz,
    const float *__restrict__ norm_w, float *__restrict__ out, int ldo, int T, float eps) {
  qw_gdn_verify_body<8, true, 48, true>(x, ldx, conv_w, cst_in, px_in, cst_out, px_out, alpha, beta, ld_ab, dt, ssm_a,
                                        state, pend, pend_n, z, ldz, norm_w, out, ldo, T, eps);
}

extern "C" __global__ void __launch_bounds__(512) qw_gdn_verify_v8_hv32(
    const float *__restrict__ x, int ldx, const float *__restrict__ conv_w, const float *__restrict__ cst_in,
    const float *__restrict__ px_in, float *__restrict__ cst_out, float *__restrict__ px_out, const float *__restrict__ alpha,
    const float *__restrict__ beta, int ld_ab, const float *__restrict__ dt, const float *__restrict__ ssm_a,
    float *__restrict__ state, float *__restrict__ pend, const int *__restrict__ pend_n, const float *__restrict__ z, int ldz,
    const float *__restrict__ norm_w, float *__restrict__ out, int ldo, int T, float eps) {
  pdl_entry();
  qw_gdn_verify_body<8, true, 32>(x, ldx, conv_w, cst_in, px_in, cst_out, px_out, alpha, beta, ld_ab, dt, ssm_a,
                                  state, pend, pend_n, z, ldz, norm_w, out, ldo, T, eps);
}

extern "C" __global__ void __launch_bounds__(512) qw_gdn_verify_v8_hv32_pf(
    const float *__restrict__ x, int ldx, const float *__restrict__ conv_w, const float *__restrict__ cst_in,
    const float *__restrict__ px_in, float *__restrict__ cst_out, float *__restrict__ px_out, const float *__restrict__ alpha,
    const float *__restrict__ beta, int ld_ab, const float *__restrict__ dt, const float *__restrict__ ssm_a,
    float *__restrict__ state, float *__restrict__ pend, const int *__restrict__ pend_n, const float *__restrict__ z, int ldz,
    const float *__restrict__ norm_w, float *__restrict__ out, int ldo, int T, float eps) {
  qw_gdn_verify_body<8, true, 32, true>(x, ldx, conv_w, cst_in, px_in, cst_out, px_out, alpha, beta, ld_ab, dt, ssm_a,
                                        state, pend, pend_n, z, ldz, norm_w, out, ldo, T, eps);
}

// QW_GDN_CL (sm_90+, HV = 48): split each GDN value head across CL = 2 clustered CTAs (96 CTAs x 256 threads) so
// state streaming and recurrence fill wide GPUs while Q and K conv stay parallel across warps 0..3 and 4..7 in a single
// barrier. Bit-exact to qw_gdn_verify_v8*: each rank holds COLS = 64 contiguous columns, computes its 8 eight-element
// norm partials in exact qw_gdn_verify order, exchanges them via cluster st.async + mbarrier, and runs the exact
// 16-lane warp_sum tree locally.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
__device__ __forceinline__ uint32_t qw_gdn_cl_smem(const void *p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ uint32_t qw_gdn_cl_map(uint32_t a, uint32_t rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank));
  return r;
}
__device__ __forceinline__ void qw_gdn_cl_st4(uint32_t a, float4 v, uint32_t mb) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];" ::"r"(a),
               "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(mb) : "memory");
}
__device__ __forceinline__ void qw_gdn_mb_init(uint32_t mb, uint32_t bytes) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(mb) : "memory");
  if (bytes) asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(mb), "r"(bytes) : "memory");
}
__device__ __forceinline__ void qw_gdn_mb_wait0(uint32_t mb) {
  uint32_t done = 0;
  while (!done)
    asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], 0; selp.u32 %0, 1, 0, p; }"
                 : "=r"(done) : "r"(mb) : "memory");
}
#endif

template <int V, int HV, bool PF, int CL>
__device__ __forceinline__ void qw_gdn_verify_cl_body(
    const float *__restrict__ x, int ldx, const float *__restrict__ conv_w, const float *__restrict__ cst_in,
    const float *__restrict__ px_in, float *__restrict__ cst_out, float *__restrict__ px_out, const float *__restrict__ alpha,
    const float *__restrict__ beta, int ld_ab, const float *__restrict__ dt, const float *__restrict__ ssm_a,
    float *__restrict__ state, float *__restrict__ pend, const int *__restrict__ pend_n, const float *__restrict__ z, int ldz,
    const float *__restrict__ norm_w, float *__restrict__ out, int ldo, int T, float eps) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  constexpr int VDIM = HV * QW_S;
  constexpr int CONV = 4096 + VDIM;
  constexpr int PEND_TOK = 2 * VDIM + HV;
  constexpr int NT = 512 / CL;
  constexpr int COLS = QW_S / CL;
  constexpr int G = COLS / 8;
  __shared__ __align__(16) float sA[V][QW_S];
  __shared__ __align__(16) float sB[V][COLS];
  __shared__ __align__(16) float sq[V][QW_S], sk[V][QW_S], sv[V][COLS];
  __shared__ __align__(16) float smy[V][G];
  __shared__ __align__(16) float spart[V][16];
  __shared__ float sg[V], sb[V], spg[V], sh[2][4][V];
  __shared__ __align__(8) uint64_t mb;
  const int h = blockIdx.x / CL, cr = blockIdx.x & (CL - 1), kh = h % QW_HK;
  const int tid = threadIdx.x, p = tid & 3, jl = tid >> 2, j = cr * COLS + jl;
  if (T > 0 && z != nullptr) {
    if (tid == 0) {
      qw_gdn_mb_init(qw_gdn_cl_smem(&mb), (uint32_t)(T * 64));
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  }
  const size_t soff = ((size_t)h * QW_S + j) * QW_S;
  float4 *st = reinterpret_cast<float4 *>(state + soff);
  float4 s[8];
#pragma unroll
  for (int r = 0; r < 8; ++r) s[r] = __ldcs(&st[p + 4 * r]);
  const int np = pend_n ? *pend_n : 0;
  float *pk = pend + h * QW_S, *pd = pend + VDIM + h * QW_S, *pg = pend + 2 * VDIM + h;
  for (int e = tid; e < np * 32; e += NT) {
    const int t = e >> 5, w = e & 31;
    qw_cp16(&sA[t][w * 4], pk + t * PEND_TOK + w * 4);
  }
  constexpr int C4 = COLS / 4;
  for (int e = tid; e < np * C4; e += NT) {
    const int t = e / C4, w = e % C4;
    qw_cp16(&sB[t][w * 4], pd + t * PEND_TOK + cr * COLS + w * 4);
  }
  qw_cp_commit();
  if (tid < np) spg[tid] = pg[tid * PEND_TOK];
  if constexpr (PF) {
    qw_cp_wait_all();
    __syncthreads();
    if (np > 0) {
      for (int t = 0; t < np; ++t) {
        const float eg = spg[t], d = sB[t][jl];
        const float4 *k4 = reinterpret_cast<const float4 *>(sA[t]);
#pragma unroll
        for (int r = 0; r < 8; ++r) {
          const float4 k = k4[p + 4 * r];
          s[r].x *= eg, s[r].y *= eg, s[r].z *= eg, s[r].w *= eg;
          s[r].x = fmaf(k.x, d, s[r].x), s[r].y = fmaf(k.y, d, s[r].y);
          s[r].z = fmaf(k.z, d, s[r].z), s[r].w = fmaf(k.w, d, s[r].w);
        }
      }
#pragma unroll
      for (int r = 0; r < 8; ++r) __stcs(&st[p + 4 * r], s[r]);
    }
    pdl_entry();
  }
  if (tid < T) {
    sg[tid] = expf(qw_gate(alpha[(size_t)tid * ld_ab + h], dt[h], ssm_a[h]));
    sb[tid] = qw_sigmoid(beta[(size_t)tid * ld_ab + h]);
  }
  auto conv_ch = [&](int c, bool owner, float (&v)[V]) {
    float a0, a1, a2;
    if (np >= 3) {
      a0 = px_in[(size_t)(np - 3) * CONV + c];
      a1 = px_in[(size_t)(np - 2) * CONV + c];
      a2 = px_in[(size_t)(np - 1) * CONV + c];
    } else if (np == 2) {
      a0 = cst_in[c * 3 + 2];
      a1 = px_in[(size_t)0 * CONV + c];
      a2 = px_in[(size_t)1 * CONV + c];
    } else if (np == 1) {
      a0 = cst_in[c * 3 + 1];
      a1 = cst_in[c * 3 + 2];
      a2 = px_in[(size_t)0 * CONV + c];
    } else {
      a0 = cst_in[c * 3 + 0];
      a1 = cst_in[c * 3 + 1];
      a2 = cst_in[c * 3 + 2];
    }
    if (owner) cst_out[c * 3 + 0] = a0, cst_out[c * 3 + 1] = a1, cst_out[c * 3 + 2] = a2;
    const float4 wc = reinterpret_cast<const float4 *>(conv_w)[c];
#pragma unroll
    for (int i = 0; i < V; ++i) {
      if (i >= T) break;
      const float xi = x[(size_t)i * ldx + c];
      if (owner) px_out[(size_t)i * CONV + c] = xi;
      float sum = 0.f;
      sum += a0 * wc.x;
      sum += a1 * wc.y;
      sum += a2 * wc.z;
      sum += xi * wc.w;
      v[i] = sum / (1.f + expf(-sum));
      a0 = a1, a1 = a2, a2 = xi;
    }
  };
  float v[V];
  if constexpr (CL == 4) {
    const int ci = tid, wid = tid >> 5, lane = tid & 31;
    const bool qk_owner = (cr == 0 && h < QW_HK);
    conv_ch(kh * QW_S + ci, qk_owner, v);
#pragma unroll
    for (int i = 0; i < V; ++i) {
      if (i >= T) break;
      const float ss = warp_sum(v[i] * v[i]);
      if (lane == 0) sh[0][wid][i] = ss;
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < V; ++i) {
      if (i >= T) break;
      const float mean = (sh[0][0][i] + sh[0][1][i] + sh[0][2][i] + sh[0][3][i]) / (float)QW_S;
      const float sc = 1.f / sqrtf(mean + eps / (float)QW_S);
      sq[i][ci] = v[i] * sc * QW_SCALE;
    }
    conv_ch(QW_KOFF + kh * QW_S + ci, qk_owner, v);
#pragma unroll
    for (int i = 0; i < V; ++i) {
      if (i >= T) break;
      const float ss = warp_sum(v[i] * v[i]);
      if (lane == 0) sh[1][wid][i] = ss;
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < V; ++i) {
      if (i >= T) break;
      const float mean = (sh[1][0][i] + sh[1][1][i] + sh[1][2][i] + sh[1][3][i]) / (float)QW_S;
      const float sc = 1.f / sqrtf(mean + eps / (float)QW_S);
      sk[i][ci] = v[i] * sc * QW_SCALE;
    }
    if (tid < COLS) {
      conv_ch(QW_VOFF + h * QW_S + cr * COLS + tid, true, v);
#pragma unroll
      for (int i = 0; i < V; ++i) {
        if (i >= T) break;
        sv[i][tid] = v[i];
      }
    }
    __syncthreads();
  } else {
    // CL == 2, NT == 256: warps 0..3 compute q (kind 0), warps 4..7 compute k (kind 1) in parallel
    const int kind = tid >> 7, ci = tid & 127, wid = (tid >> 5) & 3, lane = tid & 31;
    const bool qk_owner = (cr == 0 && h < QW_HK);
    conv_ch(kind == 0 ? kh * QW_S + ci : QW_KOFF + kh * QW_S + ci, qk_owner, v);
#pragma unroll
    for (int i = 0; i < V; ++i) {
      if (i >= T) break;
      const float ss = warp_sum(v[i] * v[i]);
      if (lane == 0) sh[kind][wid][i] = ss;
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < V; ++i) {
      if (i >= T) break;
      const float mean = (sh[kind][0][i] + sh[kind][1][i] + sh[kind][2][i] + sh[kind][3][i]) / (float)QW_S;
      const float sc = 1.f / sqrtf(mean + eps / (float)QW_S);
      (kind == 0 ? sq : sk)[i][ci] = v[i] * sc * QW_SCALE;
    }
    if (tid < COLS) {
      conv_ch(QW_VOFF + h * QW_S + cr * COLS + tid, true, v);
#pragma unroll
      for (int i = 0; i < V; ++i) {
        if (i >= T) break;
        sv[i][tid] = v[i];
      }
    }
    __syncthreads();
  }
  if constexpr (!PF) {
    qw_cp_wait_all();
    __syncthreads();
    if (np > 0) {
      for (int t = 0; t < np; ++t) {
        const float eg = spg[t], d = sB[t][jl];
        const float4 *k4 = reinterpret_cast<const float4 *>(sA[t]);
#pragma unroll
        for (int r = 0; r < 8; ++r) {
          const float4 k = k4[p + 4 * r];
          s[r].x *= eg, s[r].y *= eg, s[r].z *= eg, s[r].w *= eg;
          s[r].x = fmaf(k.x, d, s[r].x), s[r].y = fmaf(k.y, d, s[r].y);
          s[r].z = fmaf(k.z, d, s[r].z), s[r].w = fmaf(k.w, d, s[r].w);
        }
      }
#pragma unroll
      for (int r = 0; r < 8; ++r) __stcs(&st[p + 4 * r], s[r]);
    }
  }
  if (T == 0) return;
  __syncthreads();
  for (int t = 0; t < T; ++t) {
    float d;
    const float o = qw_token<4>(s, reinterpret_cast<const float4 *>(sk[t]), reinterpret_cast<const float4 *>(sq[t]), p, sg[t],
                                sb[t], sv[t][jl], d);
    if (p == 0) {
      sA[t][jl] = o;
      pd[t * PEND_TOK + j] = d;
    }
  }
  if (cr == 0) {
    for (int e = tid; e < T * 32; e += NT)
      reinterpret_cast<float4 *>(pk + (e >> 5) * PEND_TOK)[e & 31] = reinterpret_cast<const float4 *>(sk[e >> 5])[e & 31];
    if (tid < T) pg[tid * PEND_TOK] = sg[tid];
  }
  __syncthreads();
  const int w = tid >> 5, lane = tid & 31;
  if (z == nullptr) {
    for (int t = w; t < T; t += NT / 32) {
#pragma unroll
      for (int m = 0; m < COLS / 32; ++m) {
        const int jl2 = lane + 32 * m;
        out[(size_t)t * ldo + h * QW_S + cr * COLS + jl2] = sA[t][jl2];
      }
    }
    return;
  }
  if (tid < T * G) {
    const int t = tid / G, lg = tid % G;
    const float *ov = &sA[t][8 * lg];
    float q2[8];
#pragma unroll
    for (int m = 0; m < 8; ++m) q2[m] = __fmul_rn(ov[m], ov[m]);
    smy[t][lg] = ((q2[0] + q2[4]) + (q2[2] + q2[6])) + ((q2[1] + q2[5]) + (q2[3] + q2[7]));
  }
  __syncthreads();
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  constexpr int NF4 = G / 4;
  const int n_tx = T * NF4 * CL;
  for (int e = tid; e < n_tx; e += NT) {
    const int dr = e % CL;
    const int rem = e / CL;
    const int f4 = rem % NF4;
    const int t = rem / NF4;
    const float4 v4 = *reinterpret_cast<const float4 *>(&smy[t][f4 * 4]);
    qw_gdn_cl_st4(qw_gdn_cl_map(qw_gdn_cl_smem(&spart[t][cr * G + f4 * 4]), (uint32_t)dr), v4,
                  qw_gdn_cl_map(qw_gdn_cl_smem(&mb), (uint32_t)dr));
  }
  if (tid == 0) qw_gdn_mb_wait0(qw_gdn_cl_smem(&mb));
  __syncthreads();
  for (int t = w; t < T; t += NT / 32) {
    const float part = (lane < 16) ? spart[t][lane] : 0.f;
    const float ss = warp_sum(part);
    const float sc = 1.f / sqrtf(ss / (float)QW_S + eps);
#pragma unroll
    for (int m = 0; m < COLS / 32; ++m) {
      const int jl2 = lane + 32 * m;
      const int jj = cr * COLS + jl2;
      const float o = sA[t][jl2];
      out[(size_t)t * ldo + h * QW_S + jj] = o * sc * norm_w[jj] * qw_sigmoid(z[(size_t)t * ldz + h * QW_S + jj]);
    }
  }
#endif
}

extern "C" __global__ void __launch_bounds__(256) qw_gdn_verify_cl2_v8_hv48_pf(
    const float *__restrict__ x, int ldx, const float *__restrict__ conv_w, const float *__restrict__ cst_in,
    const float *__restrict__ px_in, float *__restrict__ cst_out, float *__restrict__ px_out, const float *__restrict__ alpha,
    const float *__restrict__ beta, int ld_ab, const float *__restrict__ dt, const float *__restrict__ ssm_a,
    float *__restrict__ state, float *__restrict__ pend, const int *__restrict__ pend_n, const float *__restrict__ z, int ldz,
    const float *__restrict__ norm_w, float *__restrict__ out, int ldo, int T, float eps) {
  qw_gdn_verify_cl_body<8, 48, true, 2>(x, ldx, conv_w, cst_in, px_in, cst_out, px_out, alpha, beta, ld_ab, dt, ssm_a,
                                        state, pend, pend_n, z, ldz, norm_w, out, ldo, T, eps);
}

// ---------------------------------------------------------------- prefill, token by token (any T >= 1)
// The same arithmetic as T qw_gdn_step launches (z == nullptr) up to the lanes-per-column split: o [T][6144] raw core
// output, the state advanced in place. A thread holds 2 columns x 16 rows (8 lanes a column); a token's o is reduced
// together with the next token's S^T k, so one shuffle chain per token is on the critical path. Inputs staged
// QW_SCAN_TB tokens ahead by cp.async.
// Launch: grid (48, 128 / cb), block cb * 4 (cb = columns per block, a multiple of 8 up to 64; 32 is fastest on the
// 3090), no dynamic smem.
#define QW_SCAN_TB 8
#define QW_SCAN_MAXC 64
template <int HV>
__device__ __forceinline__ void qw_gdn_scan_body(const float *__restrict__ y, const float *__restrict__ alpha,
                                                 const float *__restrict__ beta, int ld_ab,
                                                 const float *__restrict__ dt, const float *__restrict__ ssm_a,
                                                 float *__restrict__ state, float *__restrict__ o, int T) {
  constexpr int VDIM = HV * QW_S, CONV = 4096 + VDIM;
  constexpr int TB = QW_SCAN_TB, MC = QW_SCAN_MAXC;
  __shared__ __align__(16) float sq[2][TB][QW_S];
  __shared__ __align__(16) float sk[2][TB][QW_S];
  __shared__ __align__(16) float sv[2][TB][MC];
  __shared__ float sg[2][TB], sb[2][TB];
  const int h = blockIdx.x, kh = h % QW_HK, nt = blockDim.x, tid = threadIdx.x, cb = nt / 4;
  const int p = tid & 7, jl = (tid >> 3) * 2, c0 = blockIdx.y * cb, j = c0 + jl;
  float4 s0[4], s1[4];
  {
    const float4 *st = reinterpret_cast<const float4 *>(state + ((size_t)h * QW_S + j) * QW_S);
#pragma unroll
    for (int r = 0; r < 4; ++r) s0[r] = st[p + 8 * r], s1[r] = st[QW_S / 4 + p + 8 * r];
  }
  const float dth = dt[h], ah = ssm_a[h];
  auto stage = [&](int k) {
    const int bb = k & 1, t0 = k * TB;
    for (int e = tid; e < TB * 64; e += nt) {
      const int i = e >> 6, w = e & 63;
      if (t0 + i < T) {
        const float *row = y + (size_t)(t0 + i) * CONV + kh * QW_S;
        if (w < 32) qw_cp16(&sq[bb][i][w * 4], row + w * 4);
        else qw_cp16(&sk[bb][i][(w - 32) * 4], row + QW_KOFF + (w - 32) * 4);
      }
    }
    for (int e = tid; e < TB * cb / 4; e += nt) {
      const int i = e / (cb / 4), w = e % (cb / 4);
      if (t0 + i < T) qw_cp16(&sv[bb][i][w * 4], y + (size_t)(t0 + i) * CONV + QW_VOFF + h * QW_S + c0 + w * 4);
    }
    qw_cp_commit();
    for (int i = tid; i < TB; i += nt)
      if (t0 + i < T) {
        sg[bb][i] = expf(qw_gate(alpha[(size_t)(t0 + i) * ld_ab + h], dth, ah));
        sb[bb][i] = qw_sigmoid(beta[(size_t)(t0 + i) * ld_ab + h]);
      }
  };
  const int nst = (T + TB - 1) / TB;
  float o0 = 0.f, o1 = 0.f;  // the previous token's partial outputs, reduced with this token's kv
  int tprev = -1;
  if (nst > 0) stage(0);
  for (int k = 0; k < nst; ++k) {
    qw_cp_wait_all();
    __syncthreads();  // stage k landed; every thread is done with buffer (k + 1) & 1 (read in iteration k - 1)
    if (k + 1 < nst) stage(k + 1);
    const int bb = k & 1, n = min(TB, T - k * TB);
    for (int i = 0; i < n; ++i) {
      const float4 *k4 = reinterpret_cast<const float4 *>(sk[bb][i]);
      const float4 *q4 = reinterpret_cast<const float4 *>(sq[bb][i]);
      const float eg = sg[bb][i], bt = sb[bb][i];
      const float2 vv = *reinterpret_cast<const float2 *>(&sv[bb][i][jl]);
      float4 kr[4];
#pragma unroll
      for (int r = 0; r < 4; ++r) kr[r] = k4[p + 8 * r];
      float a0 = 0.f, a1 = 0.f, b0 = 0.f, b1 = 0.f;
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        s0[r].x *= eg, s0[r].y *= eg, s0[r].z *= eg, s0[r].w *= eg;
        s1[r].x *= eg, s1[r].y *= eg, s1[r].z *= eg, s1[r].w *= eg;
        a0 = fmaf(s0[r].x, kr[r].x, a0), a1 = fmaf(s0[r].y, kr[r].y, a1);
        a0 = fmaf(s0[r].z, kr[r].z, a0), a1 = fmaf(s0[r].w, kr[r].w, a1);
        b0 = fmaf(s1[r].x, kr[r].x, b0), b1 = fmaf(s1[r].y, kr[r].y, b1);
        b0 = fmaf(s1[r].z, kr[r].z, b0), b1 = fmaf(s1[r].w, kr[r].w, b1);
      }
      float kv0 = a0 + a1, kv1 = b0 + b1;
#pragma unroll
      for (int off = 1; off < 8; off <<= 1) {
        kv0 += __shfl_xor_sync(0xffffffff, kv0, off);
        kv1 += __shfl_xor_sync(0xffffffff, kv1, off);
        o0 += __shfl_xor_sync(0xffffffff, o0, off);
        o1 += __shfl_xor_sync(0xffffffff, o1, off);
      }
      if (tprev >= 0 && p == 0)
        *reinterpret_cast<float2 *>(o + (size_t)tprev * VDIM + h * QW_S + j) = make_float2(o0 * QW_SCALE, o1 * QW_SCALE);
      const float d0 = (vv.x - kv0) * bt, d1 = (vv.y - kv1) * bt;
      a0 = a1 = b0 = b1 = 0.f;
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const float4 q = q4[p + 8 * r];
        s0[r].x = fmaf(kr[r].x, d0, s0[r].x), s0[r].y = fmaf(kr[r].y, d0, s0[r].y);
        s0[r].z = fmaf(kr[r].z, d0, s0[r].z), s0[r].w = fmaf(kr[r].w, d0, s0[r].w);
        s1[r].x = fmaf(kr[r].x, d1, s1[r].x), s1[r].y = fmaf(kr[r].y, d1, s1[r].y);
        s1[r].z = fmaf(kr[r].z, d1, s1[r].z), s1[r].w = fmaf(kr[r].w, d1, s1[r].w);
        a0 = fmaf(s0[r].x, q.x, a0), a1 = fmaf(s0[r].y, q.y, a1);
        a0 = fmaf(s0[r].z, q.z, a0), a1 = fmaf(s0[r].w, q.w, a1);
        b0 = fmaf(s1[r].x, q.x, b0), b1 = fmaf(s1[r].y, q.y, b1);
        b0 = fmaf(s1[r].z, q.z, b0), b1 = fmaf(s1[r].w, q.w, b1);
      }
      o0 = a0 + a1, o1 = b0 + b1;
      tprev = k * TB + i;
    }
  }
#pragma unroll
  for (int off = 1; off < 8; off <<= 1) {
    o0 += __shfl_xor_sync(0xffffffff, o0, off);
    o1 += __shfl_xor_sync(0xffffffff, o1, off);
  }
  if (tprev >= 0 && p == 0)
    *reinterpret_cast<float2 *>(o + (size_t)tprev * VDIM + h * QW_S + j) = make_float2(o0 * QW_SCALE, o1 * QW_SCALE);
  float4 *st = reinterpret_cast<float4 *>(state + ((size_t)h * QW_S + j) * QW_S);
#pragma unroll
  for (int r = 0; r < 4; ++r) st[p + 8 * r] = s0[r], st[QW_S / 4 + p + 8 * r] = s1[r];
}

extern "C" __global__ void __launch_bounds__(256) qw_gdn_scan(const float *__restrict__ y, const float *__restrict__ alpha,
                                                               const float *__restrict__ beta, int ld_ab,
                                                               const float *__restrict__ dt, const float *__restrict__ ssm_a,
                                                               float *__restrict__ state, float *__restrict__ o, int T) {
  pdl_entry();
  qw_gdn_scan_body<48>(y, alpha, beta, ld_ab, dt, ssm_a, state, o, T);
}

extern "C" __global__ void __launch_bounds__(256) qw_gdn_scan_hv32(const float *__restrict__ y, const float *__restrict__ alpha,
                                                                    const float *__restrict__ beta, int ld_ab,
                                                                    const float *__restrict__ dt, const float *__restrict__ ssm_a,
                                                                    float *__restrict__ state, float *__restrict__ o, int T) {
  pdl_entry();
  qw_gdn_scan_body<32>(y, alpha, beta, ld_ab, dt, ssm_a, state, o, T);
}

template <int HV>
__device__ __forceinline__ void qw_gdn_out_norm_body(const float *o, const float *__restrict__ z, int ldz,
                                                     const float *__restrict__ norm_w, float *out, int ldo, int T,
                                                     float eps) {
  constexpr int VDIM = HV * QW_S;
  const int row = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (row >= T * HV) return;
  const int t = row / HV, h = row % HV;
  const float4 v = reinterpret_cast<const float4 *>(o + (size_t)t * VDIM + h * QW_S)[lane];
  const float ss = warp_sum(v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w);
  const float sc = 1.f / sqrtf(ss / (float)QW_S + eps);
  const float4 zz = reinterpret_cast<const float4 *>(z + (size_t)t * ldz + h * QW_S)[lane];
  const float4 w = reinterpret_cast<const float4 *>(norm_w)[lane];
  float4 r;
  r.x = v.x * sc * w.x * qw_sigmoid(zz.x);
  r.y = v.y * sc * w.y * qw_sigmoid(zz.y);
  r.z = v.z * sc * w.z * qw_sigmoid(zz.z);
  r.w = v.w * sc * w.w * qw_sigmoid(zz.w);
  reinterpret_cast<float4 *>(out + (size_t)t * ldo + h * QW_S)[lane] = r;
}

extern "C" __global__ void __launch_bounds__(256) qw_gdn_out_norm(const float *o, const float *__restrict__ z, int ldz,
                                                                  const float *__restrict__ norm_w, float *out, int ldo, int T,
                                                                  float eps) {
  pdl_entry();
  qw_gdn_out_norm_body<48>(o, z, ldz, norm_w, out, ldo, T, eps);
}

extern "C" __global__ void __launch_bounds__(256) qw_gdn_out_norm_hv32(const float *o, const float *__restrict__ z, int ldz,
                                                                       const float *__restrict__ norm_w, float *out, int ldo, int T,
                                                                       float eps) {
  pdl_entry();
  qw_gdn_out_norm_body<32>(o, z, ldz, norm_w, out, ldo, T, eps);
}

template <int HV>
__device__ __forceinline__ void qw_gdn_out_norm_f16_body(const float *__restrict__ o, const float *__restrict__ z, int ldz,
                                                         const float *__restrict__ norm_w, __half *__restrict__ out, int ldo,
                                                         int T, float eps) {
  constexpr int VDIM = HV * QW_S;
  const int row = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (row >= T * HV) return;
  const int t = row / HV, h = row % HV;
  const float4 v = reinterpret_cast<const float4 *>(o + (size_t)t * VDIM + h * QW_S)[lane];
  const float ss = warp_sum(v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w);
  const float sc = 1.f / sqrtf(ss / (float)QW_S + eps);
  const float4 zz = reinterpret_cast<const float4 *>(z + (size_t)t * ldz + h * QW_S)[lane];
  const float4 w = reinterpret_cast<const float4 *>(norm_w)[lane];
  const float rx = v.x * sc * w.x * qw_sigmoid(zz.x);
  const float ry = v.y * sc * w.y * qw_sigmoid(zz.y);
  const float rz = v.z * sc * w.z * qw_sigmoid(zz.z);
  const float rw = v.w * sc * w.w * qw_sigmoid(zz.w);
  const __half2 p0 = __halves2half2(__float2half(rx), __float2half(ry));
  const __half2 p1 = __halves2half2(__float2half(rz), __float2half(rw));
  reinterpret_cast<uint2 *>(out + (size_t)t * ldo + h * QW_S)[lane] = make_uint2(*(const unsigned *)&p0, *(const unsigned *)&p1);
}

extern "C" __global__ void __launch_bounds__(256) qw_gdn_out_norm_f16(const float *__restrict__ o, const float *__restrict__ z, int ldz,
                                                                      const float *__restrict__ norm_w, __half *__restrict__ out, int ldo,
                                                                      int T, float eps) {
  pdl_entry();
  qw_gdn_out_norm_f16_body<48>(o, z, ldz, norm_w, out, ldo, T, eps);
}

extern "C" __global__ void __launch_bounds__(256) qw_gdn_out_norm_f16_hv32(const float *__restrict__ o, const float *__restrict__ z, int ldz,
                                                                           const float *__restrict__ norm_w, __half *__restrict__ out, int ldo,
                                                                           int T, float eps) {
  pdl_entry();
  qw_gdn_out_norm_f16_body<32>(o, z, ldz, norm_w, out, ldo, T, eps);
}

// ---------------------------------------------------------------- prefill, chunked (WY form), FP32
// Per value head, chunk of C = QW_CH tokens, gamma_t = sum of the gates from the chunk start to t (FP64, so exponent
// differences keep their precision), G_t = exp(gamma_t), S0 the state before the chunk:
//   A[t][s] = beta_t exp(gamma_t - gamma_s) k_t.k_s (s < t),  Tm = (I + A)^-1,  Tb = Tm diag(beta)
//   U = Tb (V - diag(G) K S0)                                  (the per-token deltas)
//   O = scale diag(G) Q S0 + Ps U,  Ps[t][s] = scale exp(gamma_t - gamma_s) q_t.k_s (s <= t)
//   S = G_last S0 + sum_t exp(gamma_last - gamma_t) k_t u_t^T
// qw_gdn_chunk_prep builds Tb, Ps (rows padded to QW_CSP; the pad is never read), G and E = exp(gamma_last - gamma)
// per (chunk, value head) into scratch (all chunks in parallel); qw_gdn_chunk_scan walks the chunks per (value head,
// QW_CNC columns), the state slice in registers. The fastest prefill path on the 3090 (T = 16384, 48 heads: prep 0.6 ms
// + scan 7.9 ms, against 9.4 ms for qw_gdn_scan); the token scan is the bit-closer one (same order as qw_gdn_step).
// Both run on rows [0, T) of their inputs: process a long prompt in segments (offset y / alpha / beta / o by the
// segment's first row), scratch = ceil(T_seg / QW_CH) * 48 * QW_CH_SCR floats.
// Launch: prep grid (ceil(T / QW_CH), 16), block 256; scan grid (48, 128 / QW_CNC), block 2 * QW_CNC; no dynamic smem.
#define QW_CH 16
#define QW_CSP 20  // scratch row stride of Tb / Ps (16-byte rows, conflict-free reads of 4 rows 2 apart)
#define QW_CH_SCR (2 * QW_CH * QW_CSP + 2 * QW_CH)
#define QW_CNC 32  // state columns a chunk-scan block

template <int HV>
__device__ __forceinline__ void qw_gdn_chunk_prep_body(const float *__restrict__ y, const float *__restrict__ alpha,
                                                       const float *__restrict__ beta, int ld_ab,
                                                       const float *__restrict__ dt, const float *__restrict__ ssm_a,
                                                       float *__restrict__ scr, int T) {
  constexpr int VPK = HV / QW_HK, CONV = 4096 + HV * QW_S;
  constexpr int C = QW_CH, KP = QW_S + 4, CP = C + 1;
  static_assert(C * C == 256 && C <= 32, "a thread per (t, s) pair, a lane per token");
  __shared__ __align__(16) float sK[C][KP], sQ[C][KP];
  __shared__ float sKK[C][CP], sQK[C][CP], sA[VPK][C][CP], sT[VPK][C][CP];
  __shared__ double sgam[VPK][32];
  __shared__ float sbeta[VPK][32];
  const int c = blockIdx.x, kh = blockIdx.y, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int t0 = c * C, n = min(C, T - t0);
  for (int e = tid; e < C * 64; e += 256) {
    const int t = e >> 6, w = e & 63;
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    const float *row = y + (size_t)(t0 + t) * CONV + kh * QW_S;
    if (t < n) v = reinterpret_cast<const float4 *>(w < 32 ? row : row + QW_KOFF)[w & 31];
    *reinterpret_cast<float4 *>(w < 32 ? &sQ[t][w * 4] : &sK[t][(w - 32) * 4]) = v;
  }
  if (warp < VPK) {  // gates of value head kh + 16 * warp, a lane per token; padding tokens: g = 0, beta = 0
    const int h = kh + QW_HK * warp;
    float g = 0.f, bt = 0.f;
    if (lane < n) {
      g = qw_gate(alpha[(size_t)(t0 + lane) * ld_ab + h], dt[h], ssm_a[h]);
      bt = qw_sigmoid(beta[(size_t)(t0 + lane) * ld_ab + h]);
    }
    double gm = g;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const double u = __shfl_up_sync(0xffffffff, gm, o);
      if (lane >= o) gm += u;
    }
    sgam[warp][lane] = gm;
    sbeta[warp][lane] = bt;
  }
  __syncthreads();
  {  // k_t.k_s and q_t.k_s, a thread per (t, s)
    const int t = tid / C, s = tid % C;
    float kk = 0.f, qk = 0.f;
#pragma unroll 8
    for (int i = 0; i < QW_S; i += 4) {
      const float4 ks = *reinterpret_cast<const float4 *>(&sK[s][i]);
      const float4 kt = *reinterpret_cast<const float4 *>(&sK[t][i]);
      const float4 qt = *reinterpret_cast<const float4 *>(&sQ[t][i]);
      kk = fmaf(kt.x, ks.x, fmaf(kt.y, ks.y, fmaf(kt.z, ks.z, fmaf(kt.w, ks.w, kk))));
      qk = fmaf(qt.x, ks.x, fmaf(qt.y, ks.y, fmaf(qt.z, ks.z, fmaf(qt.w, ks.w, qk))));
    }
    sKK[t][s] = kk, sQK[t][s] = qk;
  }
  __syncthreads();
  for (int e = tid; e < VPK * C * C; e += 256) {
    const int m = e / (C * C), t = (e / C) % C, s = e % C;
    sA[m][t][s] = s < t ? sbeta[m][t] * expf((float)(sgam[m][t] - sgam[m][s])) * sKK[t][s] : 0.f;
  }
  __syncthreads();
  if (warp < VPK && lane < C) {  // Tm = (I + A)^-1 by forward substitution, a lane per column, the column in registers
    float x[C];
#pragma unroll
    for (int t = 0; t < C; ++t) {
      float acc = t == lane ? 1.f : 0.f;
#pragma unroll
      for (int s = 0; s < t; ++s) acc = fmaf(-sA[warp][t][s], x[s], acc);
      x[t] = t >= lane ? acc : 0.f;
      sT[warp][t][lane] = x[t];
    }
  }
  __syncthreads();
  for (int e = tid; e < VPK * C * C; e += 256) {
    const int m = e / (C * C), t = (e / C) % C, s = e % C;
    float *base = scr + ((size_t)c * HV + kh + QW_HK * m) * QW_CH_SCR;
    base[t * QW_CSP + s] = s <= t ? sT[m][t][s] * sbeta[m][s] : 0.f;
    base[C * QW_CSP + t * QW_CSP + s] = s <= t ? QW_SCALE * expf((float)(sgam[m][t] - sgam[m][s])) * sQK[t][s] : 0.f;
  }
  if (tid < VPK * C) {
    const int m = tid / C, t = tid % C;
    float *base = scr + ((size_t)c * HV + kh + QW_HK * m) * QW_CH_SCR + 2 * C * QW_CSP;
    base[t] = expf((float)sgam[m][t]);
    base[C + t] = expf((float)(sgam[m][C - 1] - sgam[m][t]));
  }
}

extern "C" __global__ void __launch_bounds__(256) qw_gdn_chunk_prep(const float *__restrict__ y, const float *__restrict__ alpha,
                                                                    const float *__restrict__ beta, int ld_ab,
                                                                    const float *__restrict__ dt, const float *__restrict__ ssm_a,
                                                                    float *__restrict__ scr, int T) {
  pdl_entry();
  qw_gdn_chunk_prep_body<48>(y, alpha, beta, ld_ab, dt, ssm_a, scr, T);
}

extern "C" __global__ void __launch_bounds__(256) qw_gdn_chunk_prep_hv32(const float *__restrict__ y, const float *__restrict__ alpha,
                                                                         const float *__restrict__ beta, int ld_ab,
                                                                         const float *__restrict__ dt, const float *__restrict__ ssm_a,
                                                                         float *__restrict__ scr, int T) {
  pdl_entry();
  qw_gdn_chunk_prep_body<32>(y, alpha, beta, ld_ab, dt, ssm_a, scr, T);
}

// One halving step of the reduce-scatter over the 8 lanes of a column group: the lane with `BIT` set keeps the upper
// HALF values, each summed with the partner's.
template <int N, int HALF, int BIT>
__device__ __forceinline__ void qw_reduce_scatter(float (&v)[N], int lane) {
  const bool hi = lane & BIT;
#pragma unroll
  for (int u = 0; u < HALF; ++u) {
    const float send = hi ? v[u] : v[u + HALF];
    const float got = __shfl_xor_sync(0xffffffff, send, BIT);
    v[u] = (hi ? v[u + HALF] : v[u]) + got;
  }
}

// Thread (rg = tid & 7, cg = tid >> 3): state columns c0 + 4 cg .. + 3, rows 4 (rg + 8 r) .. + 3 (r < 4), 64 values.
// Per chunk: P = [K; Q] S0 as partial sums over the thread's 16 rows (8 tokens at a time), reduce-scattered over the
// 8 row lanes (lanes with rg & 4 keep the Q half, in registers; the others store the K half); Y = V - G P_K;
// U = Tb Y; O = scale G P_Q + Ps U (by the Q-half lanes); S = G_last S + K^T (E U). The next chunk's k / q / v rows
// load (cp.async) while U, O and the state update run, the chunk's scratch while P runs.
__device__ __forceinline__ void qw_cp16z(void *smem, const void *gmem, bool valid) {  // zero-fills when !valid
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"((unsigned)__cvta_generic_to_shared(smem)), "l"(gmem),
               "r"(valid ? 16 : 0));
}
template <int HV, int NC = QW_CNC>
__device__ __forceinline__ void qw_gdn_chunk_scan_body(const float *__restrict__ y, const float *__restrict__ scr,
                                                       float *__restrict__ state, float *__restrict__ o, int T) {
  constexpr int VDIM = HV * QW_S, CONV = 4096 + VDIM;
  constexpr int C = QW_CH, PP = NC + 4, NT = 2 * NC, CG = NC / 4, CSP = QW_CSP;
  static_assert(C == 16 && NT / CG == 8, "U: 8 token pairs");
  __shared__ __align__(16) float sK[2][C][QW_S];
  __shared__ __align__(16) float sQ[C][QW_S];
  __shared__ __align__(16) float sV[C][NC];
  __shared__ __align__(16) float sY[C][PP];  // K S0, then Y, then U
  __shared__ __align__(16) float sS[QW_CH_SCR];  // Tb [C][CSP] | Ps [C][CSP] | G [C] | E [C]
  const float(*sTb)[CSP] = reinterpret_cast<const float(*)[CSP]>(sS);
  const float(*sPs)[CSP] = reinterpret_cast<const float(*)[CSP]>(sS + C * CSP);
  const float *sG = sS + 2 * C * CSP, *sE = sG + C;
  const int h = blockIdx.x, kh = h % QW_HK, tid = threadIdx.x, rg = tid & 7, cg = tid >> 3;
  const int c0 = blockIdx.y * NC;
  float4 s[4][4];
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    const float4 *st = reinterpret_cast<const float4 *>(state + ((size_t)h * QW_S + c0 + 4 * cg + c) * QW_S);
#pragma unroll
    for (int r = 0; r < 4; ++r) s[c][r] = st[rg + 8 * r];
  }
  const int ut = (tid / CG) * 2, uc = (tid % CG) * 4;  // Y / U: tokens ut, ut + 1, columns uc .. + 3
  const bool qhalf = rg & 4;
  const int nch = (T + C - 1) / C;
  auto load_rows = [&](int ch) {  // k (into buffer ch & 1), q, v of chunk ch; rows past T zero-filled
    const int t0 = ch * C;
    for (int e = tid; e < C * 64; e += NT) {
      const int t = e >> 6, w = e & 63;
      const bool ok = t0 + t < T;
      const float *row = y + (size_t)(ok ? t0 + t : 0) * CONV + kh * QW_S;
      if (w < 32) qw_cp16z(&sQ[t][w * 4], row + w * 4, ok);
      else qw_cp16z(&sK[ch & 1][t][(w - 32) * 4], row + QW_KOFF + (w - 32) * 4, ok);
    }
    for (int e = tid; e < C * NC / 4; e += NT) {
      const int t = e / (NC / 4), w = e % (NC / 4);
      const bool ok = t0 + t < T;
      qw_cp16z(&sV[t][w * 4], y + (size_t)(ok ? t0 + t : 0) * CONV + QW_VOFF + h * QW_S + c0 + w * 4, ok);
    }
    qw_cp_commit();
  };
  if (nch > 0) load_rows(0);
  for (int ch = 0; ch < nch; ++ch) {
    const int t0 = ch * C, n = min(C, T - t0), b = ch & 1;
    qw_cp_wait_all();
    __syncthreads();  // A: chunk ch's rows landed; every thread is past the previous chunk (scratch, sY free)
    {
      const float4 *src = reinterpret_cast<const float4 *>(scr + ((size_t)ch * HV + h) * QW_CH_SCR);
      for (int e = tid; e < QW_CH_SCR / 4; e += NT) qw_cp16(&sS[e * 4], src + e);
      qw_cp_commit();
    }
    // P = [K; Q] S0, 8 tokens at a time
    float pq[2][8];
#pragma unroll
    for (int tg = 0; tg < 2; ++tg) {
      float pv[64];  // [kind][token][col]
#pragma unroll
      for (int u = 0; u < 64; ++u) pv[u] = 0.f;
#pragma unroll
      for (int tt = 0; tt < 8; ++tt) {
        const float4 *k4 = reinterpret_cast<const float4 *>(sK[b][8 * tg + tt]);
        const float4 *q4 = reinterpret_cast<const float4 *>(sQ[8 * tg + tt]);
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          const float4 k = k4[rg + 8 * r], q = q4[rg + 8 * r];
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            float &x = pv[tt * 4 + c], &z = pv[32 + tt * 4 + c];
            x = fmaf(s[c][r].x, k.x, x), x = fmaf(s[c][r].y, k.y, x), x = fmaf(s[c][r].z, k.z, x), x = fmaf(s[c][r].w, k.w, x);
            z = fmaf(s[c][r].x, q.x, z), z = fmaf(s[c][r].y, q.y, z), z = fmaf(s[c][r].z, q.z, z), z = fmaf(s[c][r].w, q.w, z);
          }
        }
      }
      qw_reduce_scatter<64, 32, 4>(pv, rg);
      qw_reduce_scatter<64, 16, 2>(pv, rg);
      qw_reduce_scatter<64, 8, 1>(pv, rg);
      // lane rg holds flat entries [8 f, 8 f + 8), f = rg: kind rg >> 2, tokens 8 tg + 4 b1 + 2 b0 + {0, 1}, 4 columns
#pragma unroll
      for (int u = 0; u < 8; ++u) pq[tg][u] = pv[u];
      if (!qhalf) {
        const int tk = 8 * tg + 4 * ((rg >> 1) & 1) + 2 * (rg & 1);
        *reinterpret_cast<float4 *>(&sY[tk][4 * cg]) = make_float4(pv[0], pv[1], pv[2], pv[3]);
        *reinterpret_cast<float4 *>(&sY[tk + 1][4 * cg]) = make_float4(pv[4], pv[5], pv[6], pv[7]);
      }
    }
    qw_cp_wait_all();
    __syncthreads();  // B: K S0 stored, scratch landed; q rows dead
    // Y = V - G K S0, in place
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int t = ut + i;
      float4 p = *reinterpret_cast<float4 *>(&sY[t][uc]);
      const float4 v = *reinterpret_cast<const float4 *>(&sV[t][uc]);
      const float g = sG[t];
      p.x = v.x - g * p.x, p.y = v.y - g * p.y, p.z = v.z - g * p.z, p.w = v.w - g * p.w;
      *reinterpret_cast<float4 *>(&sY[t][uc]) = p;
    }
    __syncthreads();  // B2: v rows dead
    if (ch + 1 < nch) load_rows(ch + 1);
    // U = Tb Y (lower triangular)
    float4 u[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) u[i] = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int q = 0; q < C; ++q) {
      const float4 yv = *reinterpret_cast<const float4 *>(&sY[q][uc]);
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const float a = sTb[ut + i][q];
        u[i].x = fmaf(a, yv.x, u[i].x), u[i].y = fmaf(a, yv.y, u[i].y), u[i].z = fmaf(a, yv.z, u[i].z), u[i].w = fmaf(a, yv.w, u[i].w);
      }
    }
    __syncthreads();  // C: every read of Y done
#pragma unroll
    for (int i = 0; i < 2; ++i) *reinterpret_cast<float4 *>(&sY[ut + i][uc]) = u[i];
    __syncthreads();  // D: U complete
    if (qhalf) {  // O = scale G P_Q + Ps U for this lane's 2 x 2 tokens and 4 columns
#pragma unroll
      for (int tg = 0; tg < 2; ++tg)
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const int t = 8 * tg + 4 * ((rg >> 1) & 1) + 2 * (rg & 1) + i;
          const float gs = QW_SCALE * sG[t];
          float4 acc = make_float4(gs * pq[tg][4 * i], gs * pq[tg][4 * i + 1], gs * pq[tg][4 * i + 2], gs * pq[tg][4 * i + 3]);
#pragma unroll
          for (int q = 0; q < C; ++q) {
            const float a = sPs[t][q];
            const float4 uv = *reinterpret_cast<const float4 *>(&sY[q][4 * cg]);
            acc.x = fmaf(a, uv.x, acc.x), acc.y = fmaf(a, uv.y, acc.y), acc.z = fmaf(a, uv.z, acc.z), acc.w = fmaf(a, uv.w, acc.w);
          }
          if (t < n) *reinterpret_cast<float4 *>(o + (size_t)(t0 + t) * VDIM + h * QW_S + c0 + 4 * cg) = acc;
        }
    }
    // S = G_last S + K^T (E U)
    const float gl = sG[C - 1];
#pragma unroll
    for (int c = 0; c < 4; ++c)
#pragma unroll
      for (int r = 0; r < 4; ++r) s[c][r].x *= gl, s[c][r].y *= gl, s[c][r].z *= gl, s[c][r].w *= gl;
#pragma unroll 4
    for (int t = 0; t < C; ++t) {
      const float4 *k4 = reinterpret_cast<const float4 *>(sK[b][t]);
      const float4 uv = *reinterpret_cast<const float4 *>(&sY[t][4 * cg]);
      const float e = sE[t];
      const float ua[4] = {e * uv.x, e * uv.y, e * uv.z, e * uv.w};
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const float4 k = k4[rg + 8 * r];
#pragma unroll
        for (int c = 0; c < 4; ++c)
          s[c][r].x = fmaf(k.x, ua[c], s[c][r].x), s[c][r].y = fmaf(k.y, ua[c], s[c][r].y),
          s[c][r].z = fmaf(k.z, ua[c], s[c][r].z), s[c][r].w = fmaf(k.w, ua[c], s[c][r].w);
      }
    }
  }
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    float4 *st = reinterpret_cast<float4 *>(state + ((size_t)h * QW_S + c0 + 4 * cg + c) * QW_S);
#pragma unroll
    for (int r = 0; r < 4; ++r) st[rg + 8 * r] = s[c][r];
  }
}

extern "C" __global__ void __launch_bounds__(2 * QW_CNC) qw_gdn_chunk_scan(const float *__restrict__ y, const float *__restrict__ scr,
                                                                           float *__restrict__ state, float *__restrict__ o, int T) {
  pdl_entry();
  qw_gdn_chunk_scan_body<48>(y, scr, state, o, T);
}

extern "C" __global__ void __launch_bounds__(2 * QW_CNC) qw_gdn_chunk_scan_hv32(const float *__restrict__ y, const float *__restrict__ scr,
                                                                                float *__restrict__ state, float *__restrict__ o, int T) {
  pdl_entry();
  qw_gdn_chunk_scan_body<32, QW_CNC>(y, scr, state, o, T);
}

// [QW-P25] 16-column-per-block GDN chunk scan for HV=32 (256 CTAs x 32 threads: saturates sm_120's 170 SMs; bit-exact)
extern "C" __global__ void __launch_bounds__(32) qw_gdn_chunk_scan_hv32_nc16(const float *__restrict__ y, const float *__restrict__ scr,
                                                                             float *__restrict__ state, float *__restrict__ o, int T) {
  pdl_entry();
  qw_gdn_chunk_scan_body<32, 16>(y, scr, state, o, T);
}

// ---------------------------------------------------------------- [QW-P24] Chunk-16 WY GDN scan on TF32 Tensor Cores (Class A)
// Reuses qw_gdn_chunk_prep* scratch unchanged. 128 threads (4 warps) per CTA, NC = 16 state columns per CTA ->
// grid (HV, 8) = 256 CTAs for HV = 32. Each warp holds 32 x 16 of S (2 m16 x 2 n8 tiles = 16 floats/thread).
__device__ __forceinline__ uint32_t qw_tf32(float x) {
  uint32_t r;
  asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x));
  return r;
}

__device__ __forceinline__ void qw_mma_tf32(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                            uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template <int HV>
__device__ __forceinline__ void qw_gdn_chunk_scan_tc_body(const float *__restrict__ y, const float *__restrict__ scr,
                                                          float *__restrict__ state, float *__restrict__ o, int T) {
  constexpr int VDIM = HV * QW_S, CONV = 4096 + VDIM;
  constexpr int C = QW_CH, NC = 16, KP = QW_S + 4, NP = NC + 4, CSP = QW_CSP;
  __shared__ __align__(16) float sK[2][C][KP];
  __shared__ __align__(16) float sQ[C][KP];
  __shared__ __align__(16) float sV[C][NP];
  __shared__ __align__(16) float sH[QW_S][NP];   // S [128][16], aliased as warp partials sP[4][2][16][NP]
  __shared__ __align__(16) float sY[C][NP];      // Y = V - G P_K, then U = Tb Y
  __shared__ __align__(16) float sPQ[C][NP];     // scale * G * P_Q
  __shared__ __align__(16) float sEU[C][NP];     // E * U
  __shared__ __align__(16) float sS[QW_CH_SCR];  // Tb [16][20] | Ps [16][20] | G [16] | E [16]
  const float(*sTb)[CSP] = reinterpret_cast<const float(*)[CSP]>(sS);
  const float(*sPs)[CSP] = reinterpret_cast<const float(*)[CSP]>(sS + C * CSP);
  const float *sG = sS + 2 * C * CSP, *sE = sG + C;
  float(*sP)[2][C][NP] = reinterpret_cast<float(*)[2][C][NP]>(sH);

  const int h = blockIdx.x, kh = h % QW_HK, c0 = blockIdx.y * NC;
  const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  // Load warp w's 32 x 16 slice of state (rows 32*w .. +31, cols c0 .. +15) in m16n8 C-fragment layout
  float s[2][2][4];
#pragma unroll
  for (int mr = 0; mr < 2; ++mr) {
    const int r0 = 32 * w + 16 * mr;
#pragma unroll
    for (int nc = 0; nc < 2; ++nc) {
      const int col0 = c0 + 8 * nc + 2 * t;
      const float *sc0 = state + ((size_t)h * QW_S + col0) * QW_S;
      const float *sc1 = state + ((size_t)h * QW_S + col0 + 1) * QW_S;
      s[mr][nc][0] = sc0[r0 + g];
      s[mr][nc][1] = sc1[r0 + g];
      s[mr][nc][2] = sc0[r0 + g + 8];
      s[mr][nc][3] = sc1[r0 + g + 8];
    }
  }

  const int nch = (T + C - 1) / C;
  auto load_rows = [&](int ch) {
    const int t0 = ch * C;
    for (int e = tid; e < C * 64; e += 128) {
      const int tk = e >> 6, j = e & 63;
      const bool ok = t0 + tk < T;
      const float *row = y + (size_t)(ok ? t0 + tk : 0) * CONV + kh * QW_S;
      if (j < 32) qw_cp16z(&sQ[tk][j * 4], row + j * 4, ok);
      else qw_cp16z(&sK[ch & 1][tk][(j - 32) * 4], row + QW_KOFF + (j - 32) * 4, ok);
    }
    for (int e = tid; e < C * (NC / 4); e += 128) {
      const int tk = e >> 2, j = e & 3;
      const bool ok = t0 + tk < T;
      qw_cp16z(&sV[tk][j * 4], y + (size_t)(ok ? t0 + tk : 0) * CONV + QW_VOFF + h * QW_S + c0 + j * 4, ok);
    }
    qw_cp_commit();
  };

  if (nch > 0) load_rows(0);
  for (int ch = 0; ch < nch; ++ch) {
    const int t0 = ch * C, n = min(C, T - t0), b = ch & 1;
    qw_cp_wait_all();
    __syncthreads();
    // Async copy chunk scratch while computing P_K, P_Q
    {
      const float4 *src = reinterpret_cast<const float4 *>(scr + ((size_t)ch * HV + h) * QW_CH_SCR);
      for (int e = tid; e < QW_CH_SCR / 4; e += 128) qw_cp16(&sS[e * 4], src + e);
      qw_cp_commit();
    }
    // Stage warp w's S [32*w .. +31][0..15] into sH (only warp w reads its own rows)
#pragma unroll
    for (int mr = 0; mr < 2; ++mr) {
      const int r0 = 32 * w + 16 * mr;
#pragma unroll
      for (int nc = 0; nc < 2; ++nc) {
        const int col0 = 8 * nc + 2 * t;
        sH[r0 + g][col0] = s[mr][nc][0];
        sH[r0 + g][col0 + 1] = s[mr][nc][1];
        sH[r0 + g + 8][col0] = s[mr][nc][2];
        sH[r0 + g + 8][col0 + 1] = s[mr][nc][3];
      }
    }
    __syncwarp();
    // Warp w computes partial P_K = K[:, 32w..+32] @ S[32w..+32, :] and P_Q = Q[:, 32w..+32] @ S[32w..+32, :]
    float pk[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    float pq[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      const int k0 = 32 * w + 8 * kk;
      const uint32_t ak0 = qw_tf32(sK[b][g][k0 + t]), ak1 = qw_tf32(sK[b][g + 8][k0 + t]);
      const uint32_t ak2 = qw_tf32(sK[b][g][k0 + t + 4]), ak3 = qw_tf32(sK[b][g + 8][k0 + t + 4]);
      const uint32_t aq0 = qw_tf32(sQ[g][k0 + t]), aq1 = qw_tf32(sQ[g + 8][k0 + t]);
      const uint32_t aq2 = qw_tf32(sQ[g][k0 + t + 4]), aq3 = qw_tf32(sQ[g + 8][k0 + t + 4]);
#pragma unroll
      for (int nc = 0; nc < 2; ++nc) {
        const uint32_t b0 = qw_tf32(sH[k0 + t][8 * nc + g]);
        const uint32_t b1 = qw_tf32(sH[k0 + t + 4][8 * nc + g]);
        qw_mma_tf32(pk[nc], ak0, ak1, ak2, ak3, b0, b1);
        qw_mma_tf32(pq[nc], aq0, aq1, aq2, aq3, b0, b1);
      }
    }
    __syncthreads();  // sH dead -> reuse as sP[4][2][16][NP]
#pragma unroll
    for (int nc = 0; nc < 2; ++nc) {
      const int col0 = 8 * nc + 2 * t;
      sP[w][0][g][col0] = pk[nc][0];
      sP[w][0][g][col0 + 1] = pk[nc][1];
      sP[w][0][g + 8][col0] = pk[nc][2];
      sP[w][0][g + 8][col0 + 1] = pk[nc][3];
      sP[w][1][g][col0] = pq[nc][0];
      sP[w][1][g][col0 + 1] = pq[nc][1];
      sP[w][1][g + 8][col0] = pq[nc][2];
      sP[w][1][g + 8][col0 + 1] = pq[nc][3];
    }
    qw_cp_wait_all();
    __syncthreads();
    // Reduce 4 warp partials: Y = V - G * P_K, sPQ = QW_SCALE * G * P_Q (256 elems, 2 per thread)
    for (int e = tid; e < C * NC; e += 128) {
      const int r = e >> 4, c = e & 15;
      const float pk_s = (sP[0][0][r][c] + sP[1][0][r][c]) + (sP[2][0][r][c] + sP[3][0][r][c]);
      const float pq_s = (sP[0][1][r][c] + sP[1][1][r][c]) + (sP[2][1][r][c] + sP[3][1][r][c]);
      const float gv = sG[r];
      sY[r][c] = sV[r][c] - gv * pk_s;
      sPQ[r][c] = QW_SCALE * gv * pq_s;
    }
    __syncthreads();
    // Prefetch next chunk's rows into sK[!b], sQ, sV (sQ, sV are dead now)
    if (ch + 1 < nch) load_rows(ch + 1);
    // U = Tb [16 x 16] @ Y [16 x 16] (warps 0, 1 own nc = 0, 1)
    if (w < 2) {
      const int nc = w;
      float u[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        const int k0 = 8 * kk;
        const uint32_t a0 = qw_tf32(sTb[g][k0 + t]), a1 = qw_tf32(sTb[g + 8][k0 + t]);
        const uint32_t a2 = qw_tf32(sTb[g][k0 + t + 4]), a3 = qw_tf32(sTb[g + 8][k0 + t + 4]);
        const uint32_t b0 = qw_tf32(sY[k0 + t][8 * nc + g]);
        const uint32_t b1 = qw_tf32(sY[k0 + t + 4][8 * nc + g]);
        qw_mma_tf32(u, a0, a1, a2, a3, b0, b1);
      }
      const int col0 = 8 * nc + 2 * t;
      sP[0][0][g][col0] = u[0];
      sP[0][0][g][col0 + 1] = u[1];
      sP[0][0][g + 8][col0] = u[2];
      sP[0][0][g + 8][col0 + 1] = u[3];
    }
    __syncthreads();
    // Copy U into sY (for O = sPQ + Ps @ U) and E * U into sEU (for S update)
    for (int e = tid; e < C * NC; e += 128) {
      const int r = e >> 4, c = e & 15;
      const float uv = sP[0][0][r][c];
      sY[r][c] = uv;
      sEU[r][c] = sE[r] * uv;
    }
    __syncthreads();
    // O = sPQ + Ps [16 x 16] @ U [16 x 16] (warps 0, 1 own nc = 0, 1)
    if (w < 2) {
      const int nc = w;
      const int col0 = 8 * nc + 2 * t;
      float oa[4] = {sPQ[g][col0], sPQ[g][col0 + 1], sPQ[g + 8][col0], sPQ[g + 8][col0 + 1]};
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        const int k0 = 8 * kk;
        const uint32_t a0 = qw_tf32(sPs[g][k0 + t]), a1 = qw_tf32(sPs[g + 8][k0 + t]);
        const uint32_t a2 = qw_tf32(sPs[g][k0 + t + 4]), a3 = qw_tf32(sPs[g + 8][k0 + t + 4]);
        const uint32_t b0 = qw_tf32(sY[k0 + t][8 * nc + g]);
        const uint32_t b1 = qw_tf32(sY[k0 + t + 4][8 * nc + g]);
        qw_mma_tf32(oa, a0, a1, a2, a3, b0, b1);
      }
      if (g < n) {
        float *dst = o + (size_t)(t0 + g) * VDIM + h * QW_S + c0 + col0;
        dst[0] = oa[0];
        dst[1] = oa[1];
      }
      if (g + 8 < n) {
        float *dst = o + (size_t)(t0 + g + 8) * VDIM + h * QW_S + c0 + col0;
        dst[0] = oa[2];
        dst[1] = oa[3];
      }
    }
    // S = G_last * S + K^T [128 x 16] @ (E * U) [16 x 16]
    const float gl = sG[C - 1];
#pragma unroll
    for (int mr = 0; mr < 2; ++mr) {
      const int r0 = 32 * w + 16 * mr;
#pragma unroll
      for (int nc = 0; nc < 2; ++nc) {
        s[mr][nc][0] *= gl;
        s[mr][nc][1] *= gl;
        s[mr][nc][2] *= gl;
        s[mr][nc][3] *= gl;
      }
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        const int k0 = 8 * kk;
        const uint32_t ak0 = qw_tf32(sK[b][k0 + t][r0 + g]), ak1 = qw_tf32(sK[b][k0 + t][r0 + g + 8]);
        const uint32_t ak2 = qw_tf32(sK[b][k0 + t + 4][r0 + g]), ak3 = qw_tf32(sK[b][k0 + t + 4][r0 + g + 8]);
#pragma unroll
        for (int nc = 0; nc < 2; ++nc) {
          const uint32_t b0 = qw_tf32(sEU[k0 + t][8 * nc + g]);
          const uint32_t b1 = qw_tf32(sEU[k0 + t + 4][8 * nc + g]);
          qw_mma_tf32(s[mr][nc], ak0, ak1, ak2, ak3, b0, b1);
        }
      }
    }
  }

  // Write final state back to global memory
#pragma unroll
  for (int mr = 0; mr < 2; ++mr) {
    const int r0 = 32 * w + 16 * mr;
#pragma unroll
    for (int nc = 0; nc < 2; ++nc) {
      const int col0 = c0 + 8 * nc + 2 * t;
      float *sc0 = state + ((size_t)h * QW_S + col0) * QW_S;
      float *sc1 = state + ((size_t)h * QW_S + col0 + 1) * QW_S;
      sc0[r0 + g] = s[mr][nc][0];
      sc1[r0 + g] = s[mr][nc][1];
      sc0[r0 + g + 8] = s[mr][nc][2];
      sc1[r0 + g + 8] = s[mr][nc][3];
    }
  }
}

extern "C" __global__ void __launch_bounds__(128) qw_gdn_chunk_scan_tc(const float *__restrict__ y, const float *__restrict__ scr,
                                                                       float *__restrict__ state, float *__restrict__ o, int T) {
  pdl_entry();
  qw_gdn_chunk_scan_tc_body<48>(y, scr, state, o, T);
}

extern "C" __global__ void __launch_bounds__(128) qw_gdn_chunk_scan_tc_hv32(const float *__restrict__ y, const float *__restrict__ scr,
                                                                            float *__restrict__ state, float *__restrict__ o, int T) {
  pdl_entry();
  qw_gdn_chunk_scan_tc_body<32>(y, scr, state, o, T);
}
