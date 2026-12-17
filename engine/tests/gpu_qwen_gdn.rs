#![cfg(feature = "cuda")]
//! [qwen4exp] Gated delta net kernels (src/kernels/qwen_gdn.cuh) against an FP64 reference, a literal FP32 copy of the
//! ggml ops llama.cpp runs for them, and llama.cpp's own FP32 dump of layer 0 when it is on disk.
//!   cargo test --release --features cuda --test gpu_qwen_gdn -- --nocapture
//!   cargo test --release --features cuda --test gpu_qwen_gdn -- --ignored --nocapture bench   (T = 16384 timings)
//!   cargo test --release --features cuda --test gpu_qwen_gdn -- --ignored --nocapture verify_bench   (verify windows)
//! Every launch below is the configuration the kernels expect (grid, block, no dynamic shared memory).
use luma::gpu::*;

mod qwen_paths;

const S: usize = 128;
const HK: usize = 16;
const HV: usize = 48;
const CONV: usize = 10240;
const KOFF: usize = 2048;
const VOFF: usize = 4096;
const VDIM: usize = 6144;
const CH: usize = 16; // QW_CH
const CH_SCR: usize = 2 * CH * 20 + 2 * CH; // QW_CH_SCR (QW_CSP = 20)
const SCAN_CB: usize = 32; // qw_gdn_scan's columns per block (any multiple of 8 up to 64)
const CNC: usize = 32; // QW_CNC
const VMAX: usize = 16; // QW_VMAX
const PEND_TOK: usize = 2 * VDIM + HV; // QW_PEND_TOK
const PEND: usize = VMAX * PEND_TOK; // QW_PEND
const EPS: f32 = 1e-6; // qwen4exp.attention.layer_norm_rms_epsilon (9.99999997e-7 in the GGUF)

// ---------------------------------------------------------------- inputs

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    /// uniform in [lo, hi)
    fn u(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * ((self.next() >> 40) as f32 / (1u64 << 24) as f32)
    }
    fn vec(&mut self, n: usize, lo: f32, hi: f32) -> Vec<f32> {
        (0..n).map(|_| self.u(lo, hi)).collect()
    }
}

/// Per-layer weights with the model's ranges: ssm_a = -exp(A_log) from -0.03 to -81, dt bias from -7 to 0.
struct Weights {
    conv_w: Vec<f32>, // [CONV][4]
    dt: Vec<f32>,
    a: Vec<f32>,
    norm_w: Vec<f32>,
}

fn weights(r: &mut Rng) -> Weights {
    Weights {
        conv_w: r.vec(CONV * 4, -0.4, 0.4),
        dt: r.vec(HV, -7.0, 0.0),
        a: (0..HV).map(|_| -r.u(-3.5, 4.4).exp()).collect(),
        norm_w: r.vec(S, 0.8, 1.2),
    }
}

/// Conv outputs as qw_gdn_conv leaves them: q / k heads unit length, v in [-1, 1).
fn conv_out(r: &mut Rng, t: usize) -> Vec<f32> {
    let mut y = r.vec(t * CONV, -1.0, 1.0);
    for row in y.chunks_mut(CONV) {
        for hd in row[..VOFF].chunks_mut(S) {
            let n = hd.iter().map(|x| x * x).sum::<f32>().sqrt();
            hd.iter_mut().for_each(|x| *x /= n);
        }
    }
    y
}

// ---------------------------------------------------------------- FP64 reference (the model's math)

fn softplus64(x: f64) -> f64 {
    if x > 20.0 { x } else { (1.0 + x.exp()).ln() }
}
fn sigmoid64(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

/// One token's conv: x row (raw qkv), state [CONV][3] f64 in/out. Returns silu(conv), q/k heads L2-normalized when l2.
fn ref_conv(x: &[f32], w: &[f32], st: &mut [f64], l2: bool) -> Vec<f64> {
    let mut y = vec![0f64; CONV];
    for c in 0..CONV {
        let win = [st[c * 3], st[c * 3 + 1], st[c * 3 + 2], x[c] as f64];
        let s: f64 = (0..4).map(|k| win[k] * w[c * 4 + k] as f64).sum();
        y[c] = s * sigmoid64(s);
        st[c * 3] = win[1];
        st[c * 3 + 1] = win[2];
        st[c * 3 + 2] = win[3];
    }
    if l2 {
        for hd in y[..VOFF].chunks_mut(S) {
            let n = (hd.iter().map(|x| x * x).sum::<f64>() + EPS as f64).sqrt();
            hd.iter_mut().for_each(|x| *x /= n);
        }
    }
    y
}

/// One token of the recurrence, all heads: state [HV][S (col j)][S (row i)] f64 in place; returns o [VDIM].
fn ref_step(st: &mut [f64], y: &[f64], alpha: &[f32], beta: &[f32], wt: &Weights) -> Vec<f64> {
    ref_step_c(st, y, alpha, beta, wt).0
}

/// ref_step, also returning the magnitude of each output's terms c_j = sum_i |S[i][j] q_i| / sqrt(128): o_j is a sum
/// that cancels (q and the state's columns are near-orthogonal), so FP32 can only promise |error| ~ eps * c, not
/// eps * |o|. That is the bound llama.cpp's FP32 op itself meets (see decode_matches_cpu).
fn ref_step_c(st: &mut [f64], y: &[f64], alpha: &[f32], beta: &[f32], wt: &Weights) -> (Vec<f64>, Vec<f64>) {
    let mut o = vec![0f64; VDIM];
    let mut cm = vec![0f64; VDIM];
    for h in 0..HV {
        let kh = h % HK;
        let q = &y[kh * S..kh * S + S];
        let k = &y[KOFF + kh * S..KOFF + kh * S + S];
        let v = &y[VOFF + h * S..VOFF + h * S + S];
        let eg = (softplus64(alpha[h] as f64 + wt.dt[h] as f64) * wt.a[h] as f64).exp();
        let b = sigmoid64(beta[h] as f64);
        for j in 0..S {
            let m = &mut st[(h * S + j) * S..(h * S + j + 1) * S];
            m.iter_mut().for_each(|x| *x *= eg);
            let kv: f64 = (0..S).map(|i| m[i] * k[i]).sum();
            let d = (v[j] - kv) * b;
            (0..S).for_each(|i| m[i] += k[i] * d);
            o[h * S + j] = (0..S).map(|i| m[i] * q[i]).sum::<f64>() / (S as f64).sqrt();
            cm[h * S + j] = (0..S).map(|i| (m[i] * q[i]).abs()).sum::<f64>() / (S as f64).sqrt();
        }
    }
    (o, cm)
}

fn ref_norm(o: &[f64], z: &[f32], w: &[f32]) -> Vec<f64> {
    let mut r = vec![0f64; VDIM];
    for h in 0..HV {
        let hd = &o[h * S..h * S + S];
        let sc = 1.0 / (hd.iter().map(|x| x * x).sum::<f64>() / S as f64 + EPS as f64).sqrt();
        for j in 0..S {
            r[h * S + j] = hd[j] * sc * w[j] as f64 * sigmoid64(z[h * S + j] as f64);
        }
    }
    r
}

// ---------------------------------------------------------------- llama.cpp 3cf03257, literally (FP32)
// The graph is src/models/qwen4exp.cpp build_layer_attn_linear (lines 862-984) with the fused GDN op
// (src/models/delta-net-base.cpp build_delta_net_fused, 373-418). File:line below are in ggml/src/ggml-cpu/.

/// ops.cpp:9703-9754 ggml_compute_forward_ssm_conv_f32 (one sequence: s = [state | x] per row, c = the weight row),
/// then vec.h:1046 ggml_silu_f32.
fn ggml_conv_silu(x: &[f32], w: &[f32], st: &mut [f32]) -> Vec<f32> {
    let mut out = vec![0f32; CONV];
    for i1 in 0..CONV {
        let s = [st[i1 * 3], st[i1 * 3 + 1], st[i1 * 3 + 2], x[i1]];
        let c = &w[i1 * 4..i1 * 4 + 4];
        // "NOTE: not using ggml_vec_dot_f32, because its sum is in double precision"
        let mut sumf = 0.0f32;
        for i0 in 0..4 {
            sumf += s[i0] * c[i0];
        }
        out[i1] = sumf / (1.0 + (-sumf).exp());
        // delta-net-base.cpp build_conv_state: the new state is the last d_conv - 1 columns of conv_input
        st[i1 * 3..i1 * 3 + 3].copy_from_slice(&s[1..4]);
    }
    out
}

/// ops.cpp:3924-3982 ggml_compute_forward_rms_norm_f32 on one row (ggml_float sum, then float mean / scale).
fn ggml_rms_norm_row(x: &mut [f32], eps: f32) {
    let mut sum = 0f64;
    for v in x.iter() {
        sum += (v * v) as f64;
    }
    let mean = (sum / x.len() as f64) as f32;
    let scale = 1.0f32 / (mean + eps).sqrt();
    x.iter_mut().for_each(|v| *v *= scale);
}

/// models.h:14-18 build_gdn_l2_norm: ggml_scale(ggml_rms_norm(x, eps / n), 1 / sqrtf(n)) per head.
fn ggml_l2_norm(x: &mut [f32]) {
    let n = x.len() as f32;
    ggml_rms_norm_row(x, EPS / n);
    let s = 1.0f32 / n.sqrt();
    x.iter_mut().for_each(|v| *v *= s);
}

/// unary-ops.cpp:80 op_softplus, :31 op_sigmoid
fn ggml_softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { (1.0 + x.exp()).ln() }
}
fn ggml_sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// ops.cpp:10895-11046 ggml_compute_forward_gated_delta_net_one_chunk for one token (n_tokens = 1, K = 1, not KDA),
/// state [S_v, S_v, H] with s_out[j * S_v + i] = S[i][j]. Head mapping: iq1 = iv1 % neq1, ik1 = iv1 % nek1 (16 heads).
fn ggml_gdn_token(st: &mut [f32], q: &[f32], k: &[f32], v: &[f32], g: &[f32], beta: &[f32]) -> Vec<f32> {
    let s_v = S;
    let scale = 1.0f32 / (s_v as f32).sqrt();
    let mut attn = vec![0f32; VDIM];
    let mut delta = vec![0f32; s_v];
    for iv1 in 0..HV {
        let (iq1, ik1) = (iv1 % HK, iv1 % HK);
        let q_d = &q[iq1 * S..iq1 * S + S];
        let k_d = &k[ik1 * S..ik1 * S + S];
        let v_d = &v[iv1 * S..iv1 * S + S];
        let s_out = &mut st[iv1 * s_v * s_v..(iv1 + 1) * s_v * s_v];
        // ggml_vec_scale_f32(S_v * S_v, s_out, expf(g_d[0]))
        let eg = g[iv1].exp();
        s_out.iter_mut().for_each(|x| *x *= eg);
        for j in 0..s_v {
            let mut sum = 0f32; // ggml_vec_dot_f32 (SIMD: float accumulators)
            for i in 0..s_v {
                sum += s_out[j * s_v + i] * k_d[i];
            }
            delta[j] = (v_d[j] - sum) * beta[iv1];
        }
        for j in 0..s_v {
            for i in 0..s_v {
                s_out[j * s_v + i] += k_d[i] * delta[j]; // ggml_vec_mad_f32
            }
        }
        for j in 0..s_v {
            let mut sum = 0f32;
            for i in 0..s_v {
                sum += s_out[j * s_v + i] * q_d[i];
            }
            attn[iv1 * S + j] = sum * scale;
        }
    }
    attn
}

/// One decode token through llama.cpp's graph: conv + silu, q/k l2 norm, gates, the fused GDN op, build_norm_gated
/// (qwen4exp.cpp:476-485: build_norm LLM_NORM_RMS = rms_norm then mul by ssm_norm, times sigmoid(z)).
fn ggml_token(x: &[f32], alpha: &[f32], beta: &[f32], z: &[f32], wt: &Weights, cst: &mut [f32], st: &mut [f32]) -> (Vec<f32>, Vec<f32>) {
    let mut y = ggml_conv_silu(x, &wt.conv_w, cst);
    for hd in y[..VOFF].chunks_mut(S) {
        ggml_l2_norm(hd);
    }
    let g: Vec<f32> = (0..HV).map(|h| ggml_softplus(alpha[h] + wt.dt[h]) * wt.a[h]).collect();
    let b: Vec<f32> = beta.iter().map(|&x| ggml_sigmoid(x)).collect();
    let o = ggml_gdn_token(st, &y[..KOFF], &y[KOFF..VOFF], &y[VOFF..], &g, &b);
    let mut out = o.clone();
    for h in 0..HV {
        let hd = &mut out[h * S..h * S + S];
        ggml_rms_norm_row(hd, EPS);
        for j in 0..S {
            hd[j] = hd[j] * wt.norm_w[j] * ggml_sigmoid(z[h * S + j]);
        }
    }
    (o, out)
}

// ---------------------------------------------------------------- comparisons

/// max |a - b| / max |b|, per group of `group` consecutive values (heads / rows), the worst group
fn nerr<A: Copy + Into<f64>, B: Copy + Into<f64>>(a: &[A], b: &[B], group: usize) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut worst = 0f64;
    for (ga, gb) in a.chunks(group).zip(b.chunks(group)) {
        let m = gb.iter().map(|&x| x.into().abs()).fold(0f64, f64::max);
        let d = ga.iter().zip(gb).map(|(&x, &y)| (x.into() - y.into()).abs()).fold(0f64, f64::max);
        assert!(d.is_finite(), "non-finite value");
        if m > 0.0 {
            worst = worst.max(d / m);
        } else {
            worst = worst.max(d);
        }
    }
    worst
}

/// Gated outputs out = n * w * sigmoid(z) (n the normalized core output): the error of each element divided by its
/// gate w * sigmoid(z), over the largest |n| of its head. The gate is one exact-ish product per element; dividing it out
/// keeps an element whose gate is small from hiding (or a head whose largest output sits on a small gate from inflating)
/// the norm's error.
fn nerr_gated(a: &[f32], b: &[f64], z: &[f32], w: &[f32]) -> f64 {
    let gate = |i: usize| w[i % S] as f64 * sigmoid64(z[i] as f64);
    let an: Vec<f64> = a.iter().enumerate().map(|(i, &x)| x as f64 / gate(i)).collect();
    let bn: Vec<f64> = b.iter().enumerate().map(|(i, &x)| x / gate(i)).collect();
    nerr(&an, &bn, S)
}

/// Condition-scaled error per head: max |a - b| / max c (c from ref_step_c); for gated outputs (`gate` = Some((z, w)))
/// each difference is first divided by its factor rms_scale(ref o) * w * sigmoid(z), i.e. taken back to o's units.
fn cerr(a: &[f32], b: &[f64], c: &[f64], o: &[f64], gate: Option<(&[f32], &[f32])>) -> f64 {
    let mut worst = 0f64;
    for h in 0..HV {
        let r = h * S..h * S + S;
        let rs = 1.0 / (o[r.clone()].iter().map(|x| x * x).sum::<f64>() / S as f64 + EPS as f64).sqrt();
        let cmax = c[r.clone()].iter().cloned().fold(0f64, f64::max);
        for i in r {
            let f = gate.map_or(1.0, |(z, w)| rs * w[i % S] as f64 * sigmoid64(z[i] as f64));
            let d = (a[i] as f64 - b[i]).abs() / f;
            assert!(d.is_finite());
            worst = worst.max(d / cmax);
        }
    }
    worst
}

/// per value head over all tokens: o laid out [T][HV][S]
fn nerr_heads(a: &[f32], b: &[f32], t: usize) -> f64 {
    let pick = |x: &[f32], h: usize| -> Vec<f32> { (0..t).flat_map(|tt| x[tt * VDIM + h * S..tt * VDIM + h * S + S].to_vec()).collect() };
    (0..HV).map(|h| nerr(&pick(a, h), &pick(b, h), t * S)).fold(0f64, f64::max)
}

// ---------------------------------------------------------------- launches

fn off(p: u64, floats: usize) -> u64 {
    p + (floats * 4) as u64
}

fn conv(g: &Gpu, x: u64, ldx: usize, w: u64, cst: u64, y: u64, t: usize, l2: bool) {
    let k = g.kernel("qw_gdn_conv").unwrap();
    let args = [Arg::P(x), Arg::I(ldx as i32), Arg::P(w), Arg::P(cst), Arg::P(y), Arg::I(t as i32), Arg::I(l2 as i32), Arg::F(EPS)];
    g.launch(k, (80, t.div_ceil(16) as u32, 1), 128, 0, &args).unwrap();
}

/// z == 0: raw core output
#[allow(clippy::too_many_arguments)]
fn step(g: &Gpu, y: u64, alpha: u64, beta: u64, dt: u64, a: u64, st: u64, z: u64, nw: u64, out: u64) {
    let k = g.kernel("qw_gdn_step").unwrap();
    let args = [Arg::P(y), Arg::P(alpha), Arg::P(beta), Arg::P(dt), Arg::P(a), Arg::P(st), Arg::P(z), Arg::P(nw), Arg::P(out), Arg::F(EPS)];
    g.launch(k, (HV as u32, 1, 1), 512, 0, &args).unwrap();
}

#[allow(clippy::too_many_arguments)]
fn scan(g: &Gpu, y: u64, alpha: u64, beta: u64, ld_ab: usize, dt: u64, a: u64, st: u64, o: u64, t: usize) {
    let k = g.kernel("qw_gdn_scan").unwrap();
    let args = [Arg::P(y), Arg::P(alpha), Arg::P(beta), Arg::I(ld_ab as i32), Arg::P(dt), Arg::P(a), Arg::P(st), Arg::P(o), Arg::I(t as i32)];
    g.launch(k, (HV as u32, (S / SCAN_CB) as u32, 1), (SCAN_CB * 4) as u32, 0, &args).unwrap();
}

/// The chunked path over rows [0, t) in segments of at most `seg` tokens; scr holds ceil(seg / 32) * 48 * CH_SCR floats.
#[allow(clippy::too_many_arguments)]
fn chunked(g: &Gpu, y: u64, alpha: u64, beta: u64, ld_ab: usize, dt: u64, a: u64, st: u64, o: u64, scr: u64, t: usize, seg: usize) {
    let kp = g.kernel("qw_gdn_chunk_prep").unwrap();
    let ks = g.kernel("qw_gdn_chunk_scan").unwrap();
    let mut t0 = 0;
    while t0 < t {
        let n = seg.min(t - t0);
        let (ys, al, be, os) = (off(y, t0 * CONV), off(alpha, t0 * ld_ab), off(beta, t0 * ld_ab), off(o, t0 * VDIM));
        let pa = [Arg::P(ys), Arg::P(al), Arg::P(be), Arg::I(ld_ab as i32), Arg::P(dt), Arg::P(a), Arg::P(scr), Arg::I(n as i32)];
        g.launch(kp, (n.div_ceil(CH) as u32, HK as u32, 1), 256, 0, &pa).unwrap();
        let sa = [Arg::P(ys), Arg::P(scr), Arg::P(st), Arg::P(os), Arg::I(n as i32)];
        g.launch(ks, (HV as u32, (S / CNC) as u32, 1), (2 * CNC) as u32, 0, &sa).unwrap();
        t0 += n;
    }
}

#[allow(clippy::too_many_arguments)]
fn out_norm(g: &Gpu, o: u64, z: u64, ldz: usize, nw: u64, out: u64, ldo: usize, t: usize) {
    let k = g.kernel("qw_gdn_out_norm").unwrap();
    let args = [Arg::P(o), Arg::P(z), Arg::I(ldz as i32), Arg::P(nw), Arg::P(out), Arg::I(ldo as i32), Arg::I(t as i32), Arg::F(EPS)];
    g.launch(k, ((t * HV).div_ceil(8) as u32, 1, 1), 256, 0, &args).unwrap();
}

// ---------------------------------------------------------------- tests

#[test]
fn conv_matches_cpu() {
    let g = Gpu::new(0).unwrap();
    let mut r = Rng(0x9e3779b97f4a7c15);
    let wt = weights(&mut r);
    let w = g.upload(&wt.conv_w).unwrap();
    let ldx = CONV + 64;
    for &t in &[1usize, 2, 3, 5, 16, 17, 37, 100] {
        for l2 in [true, false] {
            let x = r.vec(t * ldx, -2.0, 2.0);
            let st0 = r.vec(CONV * 3, -2.0, 2.0);
            let (xb, cst, yb) = (g.upload(&x).unwrap(), g.upload(&st0).unwrap(), g.alloc(t * CONV * 4).unwrap());
            conv(&g, xb.ptr, ldx, w.ptr, cst.ptr, yb.ptr, t, l2);
            let y: Vec<f32> = g.download(yb.ptr, t * CONV).unwrap();
            let st: Vec<f32> = g.download(cst.ptr, CONV * 3).unwrap();
            let mut rst: Vec<f64> = st0.iter().map(|&v| v as f64).collect();
            let mut gst = st0.clone();
            let mut worst = 0f64;
            let mut worst_ggml = 0f64;
            for tt in 0..t {
                let xr = &x[tt * ldx..tt * ldx + CONV];
                let ry = ref_conv(xr, &wt.conv_w, &mut rst, l2);
                let mut gy = ggml_conv_silu(xr, &wt.conv_w, &mut gst);
                if l2 {
                    gy[..VOFF].chunks_mut(S).for_each(ggml_l2_norm);
                }
                worst = worst.max(nerr(&y[tt * CONV..(tt + 1) * CONV], &ry, S));
                worst_ggml = worst_ggml.max(nerr(&gy, &ry, S));
            }
            // the state is a copy of inputs: exact
            assert!(st.iter().zip(&rst).all(|(&a, &b)| a as f64 == b), "conv state T={t}");
            eprintln!("conv T={t:3} l2={l2:5}: gpu vs fp64 {worst:.2e}, ggml-f32 vs fp64 {worst_ggml:.2e}");
            assert!(worst <= 1e-5 && worst_ggml <= 1e-5);
        }
    }
}

/// 64 decode tokens: qw_gdn_conv (T = 1) then qw_gdn_step with the gated norm, against FP64 and against llama.cpp's
/// ops in FP32 (which must agree with FP64 too: that is what ties the FP64 reference to llama.cpp).
#[test]
fn decode_matches_cpu() {
    let g = Gpu::new(0).unwrap();
    let mut r = Rng(0x2545f4914f6cdd1d);
    let wt = weights(&mut r);
    let (w, dt, a, nw) = (g.upload(&wt.conv_w).unwrap(), g.upload(&wt.dt).unwrap(), g.upload(&wt.a).unwrap(), g.upload(&wt.norm_w).unwrap());
    let st0 = r.vec(HV * S * S, -0.05, 0.05);
    let cst0 = r.vec(CONV * 3, -1.0, 1.0);
    let (st, cst) = (g.upload(&st0).unwrap(), g.upload(&cst0).unwrap());
    let (xb, ab, bb, zb) = (g.alloc(CONV * 4).unwrap(), g.alloc(HV * 4).unwrap(), g.alloc(HV * 4).unwrap(), g.alloc(VDIM * 4).unwrap());
    let (yb, ob, rawb) = (g.alloc(CONV * 4).unwrap(), g.alloc(VDIM * 4).unwrap(), g.alloc(VDIM * 4).unwrap());
    let mut rst: Vec<f64> = st0.iter().map(|&v| v as f64).collect();
    let mut rcst: Vec<f64> = cst0.iter().map(|&v| v as f64).collect();
    let (mut gst, mut gcst) = (st0.clone(), cst0.clone());
    // plain: max|d| / max|ref| per head; cond: max|d| / max c per head (o's units, see ref_step_c)
    let (mut e_out, mut e_ggml, mut e_raw, mut e_ggml_raw) = (0f64, 0f64, 0f64, 0f64);
    let (mut c_out, mut c_ggml, mut c_raw, mut c_ggml_raw) = (0f64, 0f64, 0f64, 0f64);
    let cp = g.alloc(HV * S * S * 4).unwrap();
    for _ in 0..64 {
        let x = r.vec(CONV, -2.0, 2.0);
        let alpha = r.vec(HV, -3.0, 3.0);
        let beta = r.vec(HV, -4.0, 4.0);
        let z = r.vec(VDIM, -3.0, 3.0);
        g.htod_sync(xb.ptr, &x).unwrap();
        g.htod_sync(ab.ptr, &alpha).unwrap();
        g.htod_sync(bb.ptr, &beta).unwrap();
        g.htod_sync(zb.ptr, &z).unwrap();
        conv(&g, xb.ptr, CONV, w.ptr, cst.ptr, yb.ptr, 1, true);
        // the raw-output variant (z = null, 4 column tiles a head) on a copy of the state, then the real step with the
        // gated norm
        g.dtod(cp.ptr, st.ptr, HV * S * S * 4).unwrap();
        {
            // the raw variant split in 4 column tiles a head
            let args = [Arg::P(yb.ptr), Arg::P(ab.ptr), Arg::P(bb.ptr), Arg::P(dt.ptr), Arg::P(a.ptr), Arg::P(cp.ptr), Arg::P(0), Arg::P(nw.ptr), Arg::P(rawb.ptr), Arg::F(EPS)];
            g.launch(g.kernel("qw_gdn_step").unwrap(), (HV as u32, 4, 1), 128, 0, &args).unwrap();
        }
        step(&g, yb.ptr, ab.ptr, bb.ptr, dt.ptr, a.ptr, st.ptr, zb.ptr, nw.ptr, ob.ptr);
        let out: Vec<f32> = g.download(ob.ptr, VDIM).unwrap();
        let raw: Vec<f32> = g.download(rawb.ptr, VDIM).unwrap();
        let ry = ref_conv(&x, &wt.conv_w, &mut rcst, true);
        let (ro, rc) = ref_step_c(&mut rst, &ry, &alpha, &beta, &wt);
        let rout = ref_norm(&ro, &z, &wt.norm_w);
        let (graw, gout) = ggml_token(&x, &alpha, &beta, &z, &wt, &mut gcst, &mut gst);
        let zw = Some((&z[..], &wt.norm_w[..]));
        e_out = e_out.max(nerr_gated(&out, &rout, &z, &wt.norm_w));
        e_ggml = e_ggml.max(nerr_gated(&gout, &rout, &z, &wt.norm_w));
        e_raw = e_raw.max(nerr(&raw, &ro, S));
        e_ggml_raw = e_ggml_raw.max(nerr(&graw, &ro, S));
        c_out = c_out.max(cerr(&out, &rout, &rc, &ro, zw));
        c_ggml = c_ggml.max(cerr(&gout, &rout, &rc, &ro, zw));
        c_raw = c_raw.max(cerr(&raw, &ro, &rc, &ro, None));
        c_ggml_raw = c_ggml_raw.max(cerr(&graw, &ro, &rc, &ro, None));
    }
    let stg: Vec<f32> = g.download(st.ptr, HV * S * S).unwrap();
    let e_st = nerr(&stg, &rst, S * S);
    let e_st_ggml = nerr(&gst, &rst, S * S);
    eprintln!("decode 64 tokens vs fp64, worst token and head (plain max|d|/max|ref|, cond max|d|/max c):");
    eprintln!("  gpu:      state {e_st:.2e}, core plain {e_raw:.2e} cond {c_raw:.2e}, gated plain {e_out:.2e} cond {c_out:.2e}");
    eprintln!("  ggml-f32: state {e_st_ggml:.2e}, core plain {e_ggml_raw:.2e} cond {c_ggml_raw:.2e}, gated plain {e_ggml:.2e} cond {c_ggml:.2e}");
    // llama.cpp's own FP32 op sets the bar for the plain metric (the outputs cancel): the kernels must not be worse
    assert!(e_st <= 1e-5 && c_raw <= 1e-5 && c_out <= 1e-5);
    assert!(e_raw <= e_ggml_raw && e_out <= e_ggml.max(1e-5));
    assert!(e_st_ggml <= 1e-5 && c_ggml_raw <= 1e-5 && c_ggml <= 1e-5);
}

/// Prefill: qw_gdn_scan and the chunked path against T qw_gdn_step launches (and FP64 up to T = 300); final states too.
#[test]
fn prefill_matches_step() {
    let g = Gpu::new(0).unwrap();
    let mut r = Rng(0xd1b54a32d192ed03);
    let wt = weights(&mut r);
    let (dt, a, nw) = (g.upload(&wt.dt).unwrap(), g.upload(&wt.a).unwrap(), g.upload(&wt.norm_w).unwrap());
    let ld_ab = 2 * HV; // alpha | beta in one row, as one projection would leave them
    for &t in &[1usize, 7, 64, 300, 4096] {
        let y = conv_out(&mut r, t);
        let ab = r.vec(t * ld_ab, -3.0, 3.0);
        let st0 = r.vec(HV * S * S, -0.05, 0.05);
        let z = r.vec(t * VDIM, -3.0, 3.0);
        let (yb, abb, zb) = (g.upload(&y).unwrap(), g.upload(&ab).unwrap(), g.upload(&z).unwrap());
        let (alpha, beta) = (abb.ptr, off(abb.ptr, HV));
        let sts: Vec<Buf> = (0..3).map(|_| g.upload(&st0).unwrap()).collect();
        let os: Vec<Buf> = (0..3).map(|_| g.alloc(t * VDIM * 4).unwrap()).collect();
        for tt in 0..t {
            step(&g, off(yb.ptr, tt * CONV), off(alpha, tt * ld_ab), off(beta, tt * ld_ab), dt.ptr, a.ptr, sts[0].ptr, 0, nw.ptr, off(os[0].ptr, tt * VDIM));
        }
        scan(&g, yb.ptr, alpha, beta, ld_ab, dt.ptr, a.ptr, sts[1].ptr, os[1].ptr, t);
        // segments of 1000 tokens (not a multiple of the chunk) when T is long
        let seg = if t > 1000 { 1000 } else { t };
        let scr = g.alloc(seg.div_ceil(CH) * HV * CH_SCR * 4).unwrap();
        chunked(&g, yb.ptr, alpha, beta, ld_ab, dt.ptr, a.ptr, sts[2].ptr, os[2].ptr, scr.ptr, t, seg);
        let o: Vec<Vec<f32>> = os.iter().map(|b| g.download(b.ptr, t * VDIM).unwrap()).collect();
        let s: Vec<Vec<f32>> = sts.iter().map(|b| g.download(b.ptr, HV * S * S).unwrap()).collect();
        let (e_scan, e_ch) = (nerr_heads(&o[1], &o[0], t), nerr_heads(&o[2], &o[0], t));
        let (s_scan, s_ch) = (nerr(&s[1], &s[0], S * S), nerr(&s[2], &s[0], S * S));
        let mut msg = format!("T={t:4}: vs step: scan out {e_scan:.2e} state {s_scan:.2e}; chunked out {e_ch:.2e} state {s_ch:.2e}");
        if t <= 300 {
            let mut rst: Vec<f64> = st0.iter().map(|&v| v as f64).collect();
            let mut ro = vec![0f64; t * VDIM];
            for tt in 0..t {
                let yr: Vec<f64> = y[tt * CONV..(tt + 1) * CONV].iter().map(|&v| v as f64).collect();
                let abr = &ab[tt * ld_ab..(tt + 1) * ld_ab];
                ro[tt * VDIM..(tt + 1) * VDIM].copy_from_slice(&ref_step(&mut rst, &yr, &abr[..HV], &abr[HV..], &wt));
            }
            let ro32: Vec<f32> = ro.iter().map(|&v| v as f32).collect();
            let (e0, e2) = (nerr_heads(&o[0], &ro32, t), nerr_heads(&o[2], &ro32, t));
            let (s0, s2) = (nerr(&s[0], &rst, S * S), nerr(&s[2], &rst, S * S));
            msg += &format!("; vs fp64: step {e0:.2e} / {s0:.2e}, chunked {e2:.2e} / {s2:.2e}");
            assert!(e0 <= 1e-5 && s0 <= 1e-5 && e2 <= 1e-4 && s2 <= 1e-4, "{msg}");
        }
        // gated norm of the chunked output, in place (out aliases o)
        out_norm(&g, os[2].ptr, zb.ptr, VDIM, nw.ptr, os[2].ptr, VDIM, t);
        let n: Vec<f32> = g.download(os[2].ptr, t * VDIM).unwrap();
        let mut e_norm = 0f64;
        for tt in 0..t {
            let ov: Vec<f64> = o[2][tt * VDIM..(tt + 1) * VDIM].iter().map(|&v| v as f64).collect();
            let rn = ref_norm(&ov, &z[tt * VDIM..(tt + 1) * VDIM], &wt.norm_w);
            e_norm = e_norm.max(nerr_gated(&n[tt * VDIM..(tt + 1) * VDIM], &rn, &z[tt * VDIM..(tt + 1) * VDIM], &wt.norm_w));
        }
        msg += &format!("; out_norm {e_norm:.2e}");
        eprintln!("{msg}");
        assert!(e_norm <= 1e-5, "{msg}");
    }
}

/// The F32 tensor `name` from a split GGUF (header parsed per call; luma::gguf rejects the file's IQ types).
fn gguf_f32(first: &std::path::Path, name: &str) -> Option<Vec<f32>> {
    use std::io::{BufReader, Read, Seek, SeekFrom};
    let s = first.to_str()?;
    let n_split: usize = s[s.len() - 10..s.len() - 5].parse().ok()?; // "-0000N-of-0000M.gguf"
    for i in 1..=n_split {
        let path = format!("{}{:05}-of-{:05}.gguf", &s[..s.len() - 19], i, n_split);
        let mut f = BufReader::new(std::fs::File::open(&path).ok()?);
        let mut u = |n: usize| -> Vec<u8> {
            let mut b = vec![0u8; n];
            f.read_exact(&mut b).unwrap();
            b
        };
        let rd64 = |b: Vec<u8>| u64::from_le_bytes(b.try_into().unwrap());
        assert_eq!(&u(4), b"GGUF");
        u(4);
        let n_t = rd64(u(8));
        let n_kv = rd64(u(8));
        let mut align = 32u64;
        // value of GGUF type `ty`; returns it as u64 when scalar (for general.alignment)
        fn skip(u: &mut dyn FnMut(usize) -> Vec<u8>, ty: u32) -> u64 {
            let sz = [1usize, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8];
            match ty {
                8 => {
                    let n = u64::from_le_bytes(u(8).try_into().unwrap());
                    u(n as usize);
                    0
                }
                9 => {
                    let et = u32::from_le_bytes(u(4).try_into().unwrap());
                    let n = u64::from_le_bytes(u(8).try_into().unwrap());
                    for _ in 0..n {
                        skip(u, et);
                    }
                    0
                }
                _ => {
                    let b = u(sz[ty as usize]);
                    let mut v = [0u8; 8];
                    v[..b.len()].copy_from_slice(&b);
                    u64::from_le_bytes(v)
                }
            }
        }
        for _ in 0..n_kv {
            let kl = rd64(u(8));
            let key = String::from_utf8(u(kl as usize)).unwrap();
            let ty = u32::from_le_bytes(u(4).try_into().unwrap());
            let v = skip(&mut u, ty);
            if key == "general.alignment" {
                align = v;
            }
        }
        let mut hit = None;
        for _ in 0..n_t {
            let nl = rd64(u(8));
            let tn = String::from_utf8(u(nl as usize)).unwrap();
            let nd = u32::from_le_bytes(u(4).try_into().unwrap());
            let ne: u64 = (0..nd).map(|_| rd64(u(8))).product();
            let ty = u32::from_le_bytes(u(4).try_into().unwrap());
            let o = rd64(u(8));
            if tn == name {
                assert_eq!(ty, 0, "{name} is not F32");
                hit = Some((ne, o));
            }
        }
        if let Some((ne, o)) = hit {
            let data = f.stream_position().unwrap().next_multiple_of(align);
            f.seek(SeekFrom::Start(data + o)).unwrap();
            let mut b = vec![0u8; ne as usize * 4];
            f.read_exact(&mut b).unwrap();
            return Some(b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect());
        }
    }
    None
}

/// llama.cpp's FP32 dump of a real prompt (209 tokens, fresh state; layer 0 and the other dumped GDN layers) through
/// conv + chunked + norm and through the decode kernels token by token. Skipped when the dump or the GGUF is absent
/// (`QWEN_FIXTURES`, `QWEN_DATA`: tests/qwen_paths/mod.rs).
#[test]
fn llama_dump_layers() {
    let (Some(fx), Some(_)) = (qwen_paths::FIXTURES.get(), qwen_paths::DATA.get()) else {
        eprintln!("llama_dump_layers: skipped (QWEN_FIXTURES / QWEN_DATA not set)");
        return;
    };
    let dump = std::path::PathBuf::from(format!("{fx}/llamacpp/dump-f32"));
    let gguf = std::path::PathBuf::from(qwen_paths::gguf(1));
    let gguf = gguf.as_path();
    if !dump.join("index.json").exists() || !gguf.exists() {
        eprintln!("llama_dump_layers: skipped (no dump / GGUF)");
        return;
    }
    let f32s = |name: &str| -> Vec<f32> { gguf_f32(gguf, name).unwrap_or_else(|| panic!("{name} not in the GGUF")) };
    let load = |name: &str| -> Option<Vec<f32>> {
        let b = std::fs::read(dump.join(name)).ok()?;
        Some(b.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect())
    };
    let g = Gpu::new(0).unwrap();
    for il in 0..48 {
        let Some(qkv) = load(&format!("linear_attn_qkv_mixed-{il}_0.f32")) else { continue };
        let t = qkv.len() / CONV;
        let (alpha, beta, z) = (load(&format!("alpha-{il}_0.f32")).unwrap(), load(&format!("beta-{il}_0.f32")).unwrap(), load(&format!("z-{il}_0.f32")).unwrap());
        let wt = Weights {
            conv_w: f32s(&format!("blk.{il}.ssm_conv1d.weight")),
            dt: f32s(&format!("blk.{il}.ssm_dt.bias")),
            a: f32s(&format!("blk.{il}.ssm_a")),
            norm_w: f32s(&format!("blk.{il}.ssm_norm.weight")),
        };
        let (w, dt, a, nw) = (g.upload(&wt.conv_w).unwrap(), g.upload(&wt.dt).unwrap(), g.upload(&wt.a).unwrap(), g.upload(&wt.norm_w).unwrap());
        let (xb, ab, bb, zb) = (g.upload(&qkv).unwrap(), g.upload(&alpha).unwrap(), g.upload(&beta).unwrap(), g.upload(&z).unwrap());
        let cst = g.alloc_zeroed(CONV * 3 * 4).unwrap();
        let st = g.alloc_zeroed(HV * S * S * 4).unwrap();
        let (yb, ob) = (g.alloc(t * CONV * 4).unwrap(), g.alloc(t * VDIM * 4).unwrap());
        let scr = g.alloc(t.div_ceil(CH) * HV * CH_SCR * 4).unwrap();
        conv(&g, xb.ptr, CONV, w.ptr, cst.ptr, yb.ptr, t, true);
        chunked(&g, yb.ptr, ab.ptr, bb.ptr, HV, dt.ptr, a.ptr, st.ptr, ob.ptr, scr.ptr, t, t);
        let y: Vec<f32> = g.download(yb.ptr, t * CONV).unwrap();
        let o: Vec<f32> = g.download(ob.ptr, t * VDIM).unwrap();
        out_norm(&g, ob.ptr, zb.ptr, VDIM, nw.ptr, ob.ptr, VDIM, t);
        let fin: Vec<f32> = g.download(ob.ptr, t * VDIM).unwrap();
        let s: Vec<f32> = g.download(st.ptr, HV * S * S).unwrap();
        // decode kernels, token by token, from the same fresh state
        let (cst1, st1, y1, o1) = (g.alloc_zeroed(CONV * 3 * 4).unwrap(), g.alloc_zeroed(HV * S * S * 4).unwrap(), g.alloc(CONV * 4).unwrap(), g.alloc(t * VDIM * 4).unwrap());
        for tt in 0..t {
            conv(&g, off(xb.ptr, tt * CONV), CONV, w.ptr, cst1.ptr, y1.ptr, 1, true);
            step(&g, y1.ptr, off(ab.ptr, tt * HV), off(bb.ptr, tt * HV), dt.ptr, a.ptr, st1.ptr, off(zb.ptr, tt * VDIM), nw.ptr, off(o1.ptr, tt * VDIM));
        }
        let fin1: Vec<f32> = g.download(o1.ptr, t * VDIM).unwrap();
        let qk: Vec<f32> = (0..t).flat_map(|tt| y[tt * CONV..tt * CONV + VOFF].to_vec()).collect();
        let lq = load(&format!("q_conv_predelta-{il}_0.f32")).unwrap();
        let lk = load(&format!("k_conv_predelta-{il}_0.f32")).unwrap();
        // [128, 16, T] each: interleave to the [T][q | k] rows
        let lqk: Vec<f32> = (0..t).flat_map(|tt| [&lq[tt * KOFF..(tt + 1) * KOFF], &lk[tt * KOFF..(tt + 1) * KOFF]].concat()).collect();
        let lv = load(&format!("v_conv_predelta-{il}_0.f32")).unwrap();
        let v: Vec<f32> = (0..t).flat_map(|tt| y[tt * CONV + VOFF..(tt + 1) * CONV].to_vec()).collect();
        let lo = load(&format!("attn_output-{il}_0.f32")).unwrap();
        let lf = load(&format!("final_output-{il}_0.f32")).unwrap();
        let e = [nerr(&qk, &lqk, S), nerr(&v, &lv, S), nerr_heads(&o, &lo, t), nerr_heads(&fin, &lf, t), nerr_heads(&fin1, &lf, t)];
        let mut msg = format!("llama.cpp layer {il} (T={t}): q/k {:.2e} v {:.2e} core {:.2e} final {:.2e} decode-final {:.2e}", e[0], e[1], e[2], e[3], e[4]);
        if let Some(ls) = load(&format!("new_state-{il}_0.f32")) {
            let es = nerr(&s, &ls, S * S);
            msg += &format!(" state {es:.2e}");
            assert!(es <= 1e-4, "{msg}");
        }
        eprintln!("{msg}");
        assert!(e.iter().all(|&x| x <= 1e-4), "{msg}");
    }
}

/// T = 16384, all 48 heads: one layer's GDN kernels (cargo test ... -- --ignored --nocapture bench).
#[test]
#[ignore]
fn bench() {
    let g = Gpu::new(0).unwrap();
    let mut r = Rng(0x853c49e6748fea9b);
    let wt = weights(&mut r);
    let t = 16384usize;
    let (w, dt, a, nw) = (g.upload(&wt.conv_w).unwrap(), g.upload(&wt.dt).unwrap(), g.upload(&wt.a).unwrap(), g.upload(&wt.norm_w).unwrap());
    let xb = g.upload(&r.vec(t * CONV, -2.0, 2.0)).unwrap();
    let ab = g.upload(&r.vec(t * 2 * HV, -3.0, 3.0)).unwrap();
    let zb = &xb; // z: any [T][>= 6144] rows (stays under 2 GB of device memory)
    let cst = g.alloc_zeroed(CONV * 3 * 4).unwrap();
    let st = g.alloc_zeroed(HV * S * S * 4).unwrap();
    let (yb, ob) = (g.alloc(t * CONV * 4).unwrap(), g.alloc(t * VDIM * 4).unwrap());
    let scr = g.alloc(t.div_ceil(CH) * HV * CH_SCR * 4).unwrap();
    let (alpha, beta) = (ab.ptr, off(ab.ptr, HV));
    let (e0, e1) = (g.timed_event().unwrap(), g.timed_event().unwrap());
    let time = |f: &dyn Fn()| -> f64 {
        // warm the clocks up (an idle 3090 sits at 210 MHz)
        let w0 = std::time::Instant::now();
        while w0.elapsed().as_millis() < 300 {
            f();
            g.sync().unwrap();
        }
        let mut best = f64::MAX;
        for _ in 0..5 {
            g.record(e0, false).unwrap();
            f();
            g.record(e1, false).unwrap();
            g.sync().unwrap();
            best = best.min(g.elapsed_ms(e0, e1).unwrap() as f64);
        }
        best
    };
    let tps = |ms: f64| t as f64 / ms * 1e3 / 1e6;
    let ms = time(&|| conv(&g, xb.ptr, CONV, w.ptr, cst.ptr, yb.ptr, t, true));
    eprintln!("conv+silu+l2   T={t}: {ms:7.3} ms  {:6.2} Mtok/s", tps(ms));
    let kp = g.kernel("qw_gdn_chunk_prep").unwrap();
    let ks = g.kernel("qw_gdn_chunk_scan").unwrap();
    let ms = time(&|| {
        let pa = [Arg::P(yb.ptr), Arg::P(alpha), Arg::P(beta), Arg::I((2 * HV) as i32), Arg::P(dt.ptr), Arg::P(a.ptr), Arg::P(scr.ptr), Arg::I(t as i32)];
        g.launch(kp, (t.div_ceil(CH) as u32, HK as u32, 1), 256, 0, &pa).unwrap();
    });
    eprintln!("chunk prep     T={t}: {ms:7.3} ms  {:6.2} Mtok/s", tps(ms));
    let ms = time(&|| {
        let sa = [Arg::P(yb.ptr), Arg::P(scr.ptr), Arg::P(st.ptr), Arg::P(ob.ptr), Arg::I(t as i32)];
        g.launch(ks, (HV as u32, (S / CNC) as u32, 1), (2 * CNC) as u32, 0, &sa).unwrap();
    });
    eprintln!("chunk scan     T={t}: {ms:7.3} ms  {:6.2} Mtok/s", tps(ms));
    let ms = time(&|| chunked(&g, yb.ptr, alpha, beta, 2 * HV, dt.ptr, a.ptr, st.ptr, ob.ptr, scr.ptr, t, t));
    eprintln!("chunked total  T={t}: {ms:7.3} ms  {:6.2} Mtok/s", tps(ms));
    let ms = time(&|| scan(&g, yb.ptr, alpha, beta, 2 * HV, dt.ptr, a.ptr, st.ptr, ob.ptr, t));
    eprintln!("token scan     T={t}: {ms:7.3} ms  {:6.2} Mtok/s", tps(ms));
    for cb in [16usize, 32, 64] {
        let ms = time(&|| {
            let args = [Arg::P(yb.ptr), Arg::P(alpha), Arg::P(beta), Arg::I((2 * HV) as i32), Arg::P(dt.ptr), Arg::P(a.ptr), Arg::P(st.ptr), Arg::P(ob.ptr), Arg::I(t as i32)];
            g.launch(g.kernel("qw_gdn_scan").unwrap(), (HV as u32, (S / cb) as u32, 1), (cb * 4) as u32, 0, &args).unwrap();
        });
        eprintln!("token scan cb={cb:2} T={t}: {ms:7.3} ms  {:6.2} Mtok/s", tps(ms));
    }
    // decode over 36 layers' states (108 MB: from DRAM, not L2), one step (+ norm) per layer
    let states: Vec<Buf> = (0..36).map(|_| g.alloc_zeroed(HV * S * S * 4).unwrap()).collect();
    let kstep = g.kernel("qw_gdn_step").unwrap();
    for ns in [1u32, 2, 4, 8] {
        let ms = time(&|| {
            for sb in &states {
                let zz = if ns == 1 { zb.ptr } else { 0 };
                let args = [Arg::P(yb.ptr), Arg::P(alpha), Arg::P(beta), Arg::P(dt.ptr), Arg::P(a.ptr), Arg::P(sb.ptr), Arg::P(zz), Arg::P(nw.ptr), Arg::P(ob.ptr), Arg::F(EPS)];
                g.launch(kstep, (HV as u32, ns, 1), 512 / ns, 0, &args).unwrap();
                if ns > 1 {
                    out_norm(&g, ob.ptr, zb.ptr, CONV, nw.ptr, ob.ptr, VDIM, 1);
                }
            }
        }) / 36.0;
        eprintln!("decode step, 36 layer states, {ns} tile(s) a head{}: {:.2} us a layer", if ns > 1 { " + out_norm" } else { "" }, ms * 1e3);
    }
    let ms = time(&|| {
        for _ in 0..100 {
            step(&g, yb.ptr, alpha, beta, dt.ptr, a.ptr, st.ptr, zb.ptr, nw.ptr, ob.ptr);
        }
    }) / 100.0;
    eprintln!("decode step alone: {:.2} us", ms * 1e3);
    let ms = time(&|| out_norm(&g, ob.ptr, zb.ptr, CONV, nw.ptr, ob.ptr, VDIM, t));
    eprintln!("out norm       T={t}: {ms:7.3} ms  {:6.2} Mtok/s", tps(ms));
    let ms = time(&|| {
        for _ in 0..100 {
            conv(&g, xb.ptr, CONV, w.ptr, cst.ptr, yb.ptr, 1, true);
            step(&g, yb.ptr, alpha, beta, dt.ptr, a.ptr, st.ptr, zb.ptr, nw.ptr, ob.ptr);
        }
    }) / 100.0;
    eprintln!("decode conv+step (1 token): {:.2} us", ms * 1e3);
}

// ---------------------------------------------------------------- speculative verify windows

/// One layer's verify buffers: conv state and pending raw inputs double-buffered (`par` = the side read next), the
/// recurrent state and pending GDN rows in place.
struct VLayer {
    cst: [Buf; 2],
    px: [Buf; 2],
    st: Buf,
    pend: Buf,
    par: usize,
}

impl VLayer {
    fn new(g: &Gpu, cst: &[f32], st: &[f32]) -> VLayer {
        VLayer {
            cst: [g.upload(cst).unwrap(), g.alloc_zeroed(CONV * 3 * 4).unwrap()],
            px: [g.alloc_zeroed(VMAX * CONV * 4).unwrap(), g.alloc_zeroed(VMAX * CONV * 4).unwrap()],
            st: g.upload(st).unwrap(),
            pend: g.alloc_zeroed(PEND * 4).unwrap(),
            par: 0,
        }
    }
}

struct Layer {
    w: Buf,
    dt: Buf,
    a: Buf,
    nw: Buf,
    kv: Kernel,
}

fn layer(g: &Gpu, wt: &Weights) -> Layer {
    Layer {
        w: g.upload(&wt.conv_w).unwrap(),
        dt: g.upload(&wt.dt).unwrap(),
        a: g.upload(&wt.a).unwrap(),
        nw: g.upload(&wt.norm_w).unwrap(),
        kv: g.kernel("qw_gdn_verify").unwrap(),
    }
}

/// qw_gdn_verify for one layer and window (t = 0: commit only); flips the layer's conv buffers. ab: [t][alpha | beta].
#[allow(clippy::too_many_arguments)]
fn verify(g: &Gpu, l: &Layer, v: &mut VLayer, x: u64, ab: u64, pend_n: u64, z: u64, out: u64, t: usize) {
    let (i, o) = (v.par, 1 - v.par);
    let args = [
        Arg::P(x), Arg::I(CONV as i32), Arg::P(l.w.ptr), Arg::P(v.cst[i].ptr), Arg::P(v.px[i].ptr), Arg::P(v.cst[o].ptr), Arg::P(v.px[o].ptr),
        Arg::P(ab), Arg::P(off(ab, HV)), Arg::I((2 * HV) as i32), Arg::P(l.dt.ptr), Arg::P(l.a.ptr), Arg::P(v.st.ptr), Arg::P(v.pend.ptr),
        Arg::P(pend_n), Arg::P(z), Arg::I(VDIM as i32), Arg::P(l.nw.ptr), Arg::P(out), Arg::I(VDIM as i32), Arg::I(t as i32), Arg::F(EPS),
    ];
    g.launch(l.kv, (HV as u32, 1, 1), 512, 0, &args).unwrap();
    v.par = o;
}

/// Values whose bits differ: (count, largest |a - b|)
fn bitdiff(a: &[f32], b: &[f32]) -> (usize, f32) {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).fold((0, 0f32), |(n, m), (x, y)| (n + 1, m.max((x - y).abs())))
}

/// The reference: t launches of qw_gdn_conv (T = 1) + qw_gdn_step from (cst, st). Returns the outputs and the
/// (conv state, state) after every token.
#[allow(clippy::type_complexity)]
fn ref_window(g: &Gpu, l: &Layer, cst: &[f32], st: &[f32], x: &[f32], ab: &[f32], z: &[f32], t: usize) -> (Vec<f32>, Vec<(Vec<f32>, Vec<f32>)>) {
    let (cb, sb) = (g.upload(cst).unwrap(), g.upload(st).unwrap());
    let (xb, abb, zb) = (g.upload(x).unwrap(), g.upload(ab).unwrap(), g.upload(z).unwrap());
    let (yb, ob) = (g.alloc(CONV * 4).unwrap(), g.alloc(t.max(1) * VDIM * 4).unwrap());
    let mut after = Vec::new();
    for tt in 0..t {
        conv(g, off(xb.ptr, tt * CONV), CONV, l.w.ptr, cb.ptr, yb.ptr, 1, true);
        let ab_t = off(abb.ptr, tt * 2 * HV);
        step(g, yb.ptr, ab_t, off(ab_t, HV), l.dt.ptr, l.a.ptr, sb.ptr, off(zb.ptr, tt * VDIM), l.nw.ptr, off(ob.ptr, tt * VDIM));
        after.push((g.download(cb.ptr, CONV * 3).unwrap(), g.download(sb.ptr, HV * S * S).unwrap()));
    }
    (g.download(ob.ptr, t * VDIM).unwrap(), after)
}

/// Windows of T tokens with n accepted, the spine's flow: every window's outputs equal T sequential decode steps
/// (qw_gdn_conv + qw_gdn_step) from the committed state, and each commit the accepted tokens' steps, bit for bit.
#[test]
fn verify_windows_match_steps() {
    let g = Gpu::new(0).unwrap();
    let mut r = Rng(0x6a09e667f3bcc909);
    let wt = weights(&mut r);
    let l = layer(&g, &wt);
    let (mut rcst, mut rst) = (r.vec(CONV * 3, -1.0, 1.0), r.vec(HV * S * S, -0.05, 0.05));
    let mut v = VLayer::new(&g, &rcst, &rst);
    let pend_n = g.upload(&[0i32]).unwrap();
    let (xb, abb, zb) = (g.alloc(VMAX * CONV * 4).unwrap(), g.alloc(VMAX * 2 * HV * 4).unwrap(), g.alloc(VMAX * VDIM * 4).unwrap());
    let ob = g.alloc(VMAX * VDIM * 4).unwrap();
    for (t, n) in [(5usize, 3usize), (4, 2), (9, 9), (2, 0), (16, 1), (1, 1), (7, 4), (3, 3), (16, 16), (6, 5)] {
        let x = r.vec(t * CONV, -2.0, 2.0);
        let ab = r.vec(t * 2 * HV, -3.0, 3.0);
        let z = r.vec(t * VDIM, -3.0, 3.0);
        g.htod_sync(xb.ptr, &x).unwrap();
        g.htod_sync(abb.ptr, &ab).unwrap();
        g.htod_sync(zb.ptr, &z).unwrap();
        verify(&g, &l, &mut v, xb.ptr, abb.ptr, pend_n.ptr, zb.ptr, ob.ptr, t);
        let out: Vec<f32> = g.download(ob.ptr, t * VDIM).unwrap();
        // the previous window's accepted tokens were committed on the way in
        let c_now: Vec<f32> = g.download(v.cst[v.par].ptr, CONV * 3).unwrap();
        let s_now: Vec<f32> = g.download(v.st.ptr, HV * S * S).unwrap();
        assert_eq!(bitdiff(&c_now, &rcst).0, 0, "conv state committed before window T={t}");
        assert_eq!(bitdiff(&s_now, &rst).0, 0, "state committed before window T={t}");
        let (rout, after) = ref_window(&g, &l, &rcst, &rst, &x, &ab, &z, t);
        let (nd, md) = bitdiff(&out, &rout);
        eprintln!("window T={t:2} accept {n:2}: outputs vs {t} decode steps: {nd} differing values (max |d| {md:.1e})");
        assert_eq!(nd, 0);
        if n > 0 {
            (rcst, rst) = after[n - 1].clone();
        }
        g.htod_sync(pend_n.ptr, &[n as i32]).unwrap();
    }
    verify(&g, &l, &mut v, 0, 0, pend_n.ptr, 0, 0, 0); // commit only
    let c_now: Vec<f32> = g.download(v.cst[v.par].ptr, CONV * 3).unwrap();
    let s_now: Vec<f32> = g.download(v.st.ptr, HV * S * S).unwrap();
    assert_eq!(bitdiff(&c_now, &rcst).0 + bitdiff(&s_now, &rst).0, 0, "final commit");
    eprintln!("final commit (T = 0): conv state and state equal the accepted tokens' decode steps bit for bit");
}

/// Bit-exactness of qw_gdn_verify_v8_pf, qw_gdn_verify_cl2_v8_hv48_pf, and qw_gdn_verify_cl4_v8_hv32_pf against
/// qw_gdn_verify / qw_gdn_verify_v8_hv32_pf across mixed window sizes T in 1..=8, partial accepts, and T = 0 commit.
#[test]
fn verify_v8_and_cluster_bit_exact() {
    let g = Gpu::new(0).unwrap();
    let mut r = Rng(0xa54ff53a5f1d36f1);
    let wt = weights(&mut r);
    let l = layer(&g, &wt);
    let (cst0, st0) = (r.vec(CONV * 3, -1.0, 1.0), r.vec(HV * S * S, -0.05, 0.05));
    let mut v_ref = VLayer::new(&g, &cst0, &st0);
    let mut v_pf = VLayer::new(&g, &cst0, &st0);
    let mut v_cl2 = VLayer::new(&g, &cst0, &st0);
    let k_pf = g.kernel("qw_gdn_verify_v8_pf").unwrap();
    let k_cl2 = g.kernel("qw_gdn_verify_cl2_v8_hv48_pf").unwrap();
    let pend_n = g.upload(&[0i32]).unwrap();
    let (xb, abb, zb) = (g.alloc(8 * CONV * 4).unwrap(), g.alloc(8 * 2 * HV * 4).unwrap(), g.alloc(8 * VDIM * 4).unwrap());
    let (ob_ref, ob_pf, ob_cl2) = (g.alloc(8 * VDIM * 4).unwrap(), g.alloc(8 * VDIM * 4).unwrap(), g.alloc(8 * VDIM * 4).unwrap());
    let run_hv48 = |k: Kernel, cl: u32, nt: u32, v: &mut VLayer, x: u64, ab: u64, z: u64, out: u64, t: usize| {
        let (i, o) = (v.par, 1 - v.par);
        let args = [
            Arg::P(x), Arg::I(CONV as i32), Arg::P(l.w.ptr), Arg::P(v.cst[i].ptr), Arg::P(v.px[i].ptr), Arg::P(v.cst[o].ptr), Arg::P(v.px[o].ptr),
            Arg::P(ab), Arg::P(off(ab, HV)), Arg::I((2 * HV) as i32), Arg::P(l.dt.ptr), Arg::P(l.a.ptr), Arg::P(v.st.ptr), Arg::P(v.pend.ptr),
            Arg::P(pend_n.ptr), Arg::P(z), Arg::I(VDIM as i32), Arg::P(l.nw.ptr), Arg::P(out), Arg::I(VDIM as i32), Arg::I(t as i32), Arg::F(EPS),
        ];
        if cl > 1 {
            g.launch_cluster(k, (HV as u32 * cl, 1, 1), nt, 0, &args, cl).unwrap();
        } else {
            g.launch(k, (HV as u32, 1, 1), nt, 0, &args).unwrap();
        }
        v.par = o;
    };
    for (t, n) in [(5usize, 3usize), (8, 8), (2, 0), (1, 1), (7, 4), (4, 2), (8, 5)] {
        let x = r.vec(t * CONV, -2.0, 2.0);
        let ab = r.vec(t * 2 * HV, -3.0, 3.0);
        let z = r.vec(t * VDIM, -3.0, 3.0);
        g.htod_sync(xb.ptr, &x).unwrap();
        g.htod_sync(abb.ptr, &ab).unwrap();
        g.htod_sync(zb.ptr, &z).unwrap();
        verify(&g, &l, &mut v_ref, xb.ptr, abb.ptr, pend_n.ptr, zb.ptr, ob_ref.ptr, t);
        run_hv48(k_pf, 1, 512, &mut v_pf, xb.ptr, abb.ptr, zb.ptr, ob_pf.ptr, t);
        let out_ref: Vec<f32> = g.download(ob_ref.ptr, t * VDIM).unwrap();
        let out_pf: Vec<f32> = g.download(ob_pf.ptr, t * VDIM).unwrap();
        assert_eq!(bitdiff(&out_ref, &out_pf).0, 0, "v8_pf out T={t}");
        if g.arch >= 90 {
            run_hv48(k_cl2, 2, 256, &mut v_cl2, xb.ptr, abb.ptr, zb.ptr, ob_cl2.ptr, t);
            let out_cl2: Vec<f32> = g.download(ob_cl2.ptr, t * VDIM).unwrap();
            assert_eq!(bitdiff(&out_ref, &out_cl2).0, 0, "cl2_hv48 out T={t}");
        }
        g.htod_sync(pend_n.ptr, &[n as i32]).unwrap();
    }
    verify(&g, &l, &mut v_ref, 0, 0, pend_n.ptr, 0, 0, 0);
    run_hv48(k_pf, 1, 512, &mut v_pf, 0, 0, 0, 0, 0);
    assert_eq!(bitdiff(&g.download::<f32>(v_ref.cst[v_ref.par].ptr, CONV * 3).unwrap(), &g.download::<f32>(v_pf.cst[v_pf.par].ptr, CONV * 3).unwrap()).0, 0);
    assert_eq!(bitdiff(&g.download::<f32>(v_ref.st.ptr, HV * S * S).unwrap(), &g.download::<f32>(v_pf.st.ptr, HV * S * S).unwrap()).0, 0);
    if g.arch >= 90 {
        run_hv48(k_cl2, 2, 256, &mut v_cl2, 0, 0, 0, 0, 0);
        assert_eq!(bitdiff(&g.download::<f32>(v_ref.cst[v_ref.par].ptr, CONV * 3).unwrap(), &g.download::<f32>(v_cl2.cst[v_cl2.par].ptr, CONV * 3).unwrap()).0, 0);
        assert_eq!(bitdiff(&g.download::<f32>(v_ref.st.ptr, HV * S * S).unwrap(), &g.download::<f32>(v_cl2.st.ptr, HV * S * S).unwrap()).0, 0);
    }
}

/// One window of 9 tokens, then a commit of every n in 0..=9: conv state and state equal n decode steps, bit for bit.
#[test]
fn verify_commit_every_n() {
    let g = Gpu::new(0).unwrap();
    let mut r = Rng(0xbb67ae8584caa73b);
    let wt = weights(&mut r);
    let l = layer(&g, &wt);
    let t = 9usize;
    let (cst0, st0) = (r.vec(CONV * 3, -1.0, 1.0), r.vec(HV * S * S, -0.05, 0.05));
    let x = r.vec(t * CONV, -2.0, 2.0);
    let ab = r.vec(t * 2 * HV, -3.0, 3.0);
    let z = r.vec(t * VDIM, -3.0, 3.0);
    let (xb, abb, zb) = (g.upload(&x).unwrap(), g.upload(&ab).unwrap(), g.upload(&z).unwrap());
    let ob = g.alloc(t * VDIM * 4).unwrap();
    let (_, after) = ref_window(&g, &l, &cst0, &st0, &x, &ab, &z, t);
    for n in 0..=t {
        let mut v = VLayer::new(&g, &cst0, &st0);
        let pend_n = g.upload(&[0i32]).unwrap();
        verify(&g, &l, &mut v, xb.ptr, abb.ptr, pend_n.ptr, zb.ptr, ob.ptr, t);
        g.htod_sync(pend_n.ptr, &[n as i32]).unwrap();
        verify(&g, &l, &mut v, 0, 0, pend_n.ptr, 0, 0, 0);
        let (c_ref, s_ref) = if n == 0 { (cst0.clone(), st0.clone()) } else { after[n - 1].clone() };
        let dc = bitdiff(&g.download::<f32>(v.cst[v.par].ptr, CONV * 3).unwrap(), &c_ref).0;
        let ds = bitdiff(&g.download::<f32>(v.st.ptr, HV * S * S).unwrap(), &s_ref).0;
        eprintln!("T=9 accept {n}: differing values vs {n} decode steps: conv state {dc}, state {ds}");
        assert_eq!(dc + ds, 0);
    }
}

/// Verify windows over 36 layers' states (from DRAM), us a layer: qw_gdn_verify against T decode steps and against
/// conv + chunk prep + chunk scan + out norm (cargo test ... -- --ignored --nocapture verify_bench).
#[test]
#[ignore]
fn verify_bench() {
    const L: usize = 36;
    let g = Gpu::new(0).unwrap();
    let mut r = Rng(0x3c6ef372fe94f82b);
    let wt = weights(&mut r);
    let l = layer(&g, &wt);
    let st0 = r.vec(HV * S * S, -0.05, 0.05);
    let cst0 = vec![0f32; CONV * 3];
    let vl: Vec<std::cell::RefCell<VLayer>> = (0..L).map(|_| std::cell::RefCell::new(VLayer::new(&g, &cst0, &st0))).collect();
    let xb = g.upload(&r.vec(VMAX * CONV, -2.0, 2.0)).unwrap();
    let abb = g.upload(&r.vec(VMAX * 2 * HV, -3.0, 3.0)).unwrap();
    let zb = g.upload(&r.vec(VMAX * VDIM, -3.0, 3.0)).unwrap();
    let yb = g.alloc(VMAX * CONV * 4).unwrap();
    let ob = g.alloc(VMAX * VDIM * 4).unwrap();
    let scr = g.alloc(HV * CH_SCR * 4).unwrap();
    let pend_n = g.upload(&[0i32]).unwrap();
    let (e0, e1) = (g.timed_event().unwrap(), g.timed_event().unwrap());
    let time = |f: &dyn Fn()| -> f64 {
        let w0 = std::time::Instant::now();
        while w0.elapsed().as_millis() < 300 {
            f();
            g.sync().unwrap();
        }
        let mut best = f64::MAX;
        for _ in 0..10 {
            g.record(e0, false).unwrap();
            f();
            g.record(e1, false).unwrap();
            g.sync().unwrap();
            best = best.min(g.elapsed_ms(e0, e1).unwrap() as f64);
        }
        best / L as f64 * 1e3
    };
    let kp = g.kernel("qw_gdn_chunk_prep").unwrap();
    let ks = g.kernel("qw_gdn_chunk_scan").unwrap();
    let (kc, kst, kn) = (g.kernel("qw_gdn_conv").unwrap(), g.kernel("qw_gdn_step").unwrap(), g.kernel("qw_gdn_out_norm").unwrap());
    let cs: Vec<Buf> = (0..L).map(|_| g.alloc_zeroed(CONV * 3 * 4).unwrap()).collect();
    let sts: Vec<Buf> = (0..L).map(|_| g.upload(&st0).unwrap()).collect();
    eprintln!("GDN layer for a verify window, us a layer (36 layers' states cycled from DRAM), every token accepted:");
    for t in [1usize, 2, 4, 9, 16] {
        g.htod_sync(pend_n.ptr, &[t as i32]).unwrap();
        let fused = time(&|| {
            for v in &vl {
                verify(&g, &l, &mut v.borrow_mut(), xb.ptr, abb.ptr, pend_n.ptr, zb.ptr, ob.ptr, t);
            }
        });
        let steps = time(&|| {
            for i in 0..L {
                for tt in 0..t {
                    let ca = [Arg::P(off(xb.ptr, tt * CONV)), Arg::I(CONV as i32), Arg::P(l.w.ptr), Arg::P(cs[i].ptr), Arg::P(yb.ptr), Arg::I(1), Arg::I(1), Arg::F(EPS)];
                    g.launch(kc, (80, 1, 1), 128, 0, &ca).unwrap();
                    let ab_t = off(abb.ptr, tt * 2 * HV);
                    let sa = [Arg::P(yb.ptr), Arg::P(ab_t), Arg::P(off(ab_t, HV)), Arg::P(l.dt.ptr), Arg::P(l.a.ptr), Arg::P(sts[i].ptr), Arg::P(off(zb.ptr, tt * VDIM)), Arg::P(l.nw.ptr), Arg::P(off(ob.ptr, tt * VDIM)), Arg::F(EPS)];
                    g.launch(kst, (HV as u32, 1, 1), 512, 0, &sa).unwrap();
                }
            }
        });
        let chunk = time(&|| {
            for i in 0..L {
                let ca = [Arg::P(xb.ptr), Arg::I(CONV as i32), Arg::P(l.w.ptr), Arg::P(cs[i].ptr), Arg::P(yb.ptr), Arg::I(t as i32), Arg::I(1), Arg::F(EPS)];
                g.launch(kc, (80, t.div_ceil(16) as u32, 1), 128, 0, &ca).unwrap();
                let pa = [Arg::P(yb.ptr), Arg::P(abb.ptr), Arg::P(off(abb.ptr, HV)), Arg::I((2 * HV) as i32), Arg::P(l.dt.ptr), Arg::P(l.a.ptr), Arg::P(scr.ptr), Arg::I(t as i32)];
                g.launch(kp, (t.div_ceil(CH) as u32, HK as u32, 1), 256, 0, &pa).unwrap();
                let sa = [Arg::P(yb.ptr), Arg::P(scr.ptr), Arg::P(sts[i].ptr), Arg::P(ob.ptr), Arg::I(t as i32)];
                g.launch(ks, (HV as u32, (S / CNC) as u32, 1), (2 * CNC) as u32, 0, &sa).unwrap();
                let na = [Arg::P(ob.ptr), Arg::P(zb.ptr), Arg::I(VDIM as i32), Arg::P(l.nw.ptr), Arg::P(ob.ptr), Arg::I(VDIM as i32), Arg::I(t as i32), Arg::F(EPS)];
                g.launch(kn, ((t * HV).div_ceil(8) as u32, 1, 1), 256, 0, &na).unwrap();
            }
        });
        eprintln!("T={t:2}: qw_gdn_verify (commit {t} + window {t}) {fused:6.2} | conv+chunk prep+scan+norm (no commit) {chunk:6.2} | {t} x (conv + step) {steps:6.2}");
    }
}
