#![cfg(feature = "cuda")]
//! [qwen4exp] full-attention + QSA kernels (kernels/qwen_attn.cuh):
//!   - oracle: llama.cpp's layer-3 dump of a 209-token prompt (dense causal, positions < 2051): q / K / gate / indexer
//!     q, pooled keys, block scores, attention output, as a 150-token prefill chunk then 59 decode steps
//!   - synthetic long context (131,072 cells of random K / V / indexer keys): pooling, block scores (bit-exact), the
//!     top-2051 selection (exact set, ties by ascending cell) and the attention vs a CPU fp64 reference, decode and a
//!     prefill chunk, every tail length
//!   - timings: decode at 4k / 32k / 118k / 250k context, a prefill chunk at 118k depth
//! The oracle test reads `QWEN_FIXTURES` (tests/qwen_paths/mod.rs): `llamacpp/dump-f32` and `attn`; it skips without it.
use luma::gpu::*;
use half::f16;

mod qwen_paths;

const QSA_W: usize = 2051;

fn rd(path: &str) -> Option<Vec<f32>> {
    let b = std::fs::read(path).ok()?;
    Some(b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect())
}

struct Rng(u64);
impl Rng {
    fn u(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    /// roughly N(0, 1)
    fn n(&mut self) -> f32 {
        (0..4).map(|_| (self.u() % 10_000) as f32 / 10_000.0).sum::<f32>() * 1.732 - 3.464
    }
}

/// the kernels' buffers for a cache of `cap` cells and calls of up to `tmax` tokens with score rows of `lds` blocks
#[derive(Clone, Copy)]
struct B {
    cap: usize,
    lds: usize,
    q: u64,
    gate: u64,
    kc: u64,
    vc: u64,
    kraw: u64,
    kblk: u64,
    pooled: u64,
    iqo: u64,
    score: u64,
    idx: u64,
    nsel: u64,
    out: u64,
    part: u64,
    ml: u64,
    /// int8 KV row scales (0: the f16 cache)
    ks: u64,
    vs: u64,
    /// qwen_idx_score -> qwen_idx_select first-level histogram (decode)
    hist: u64,
    /// qwen_idx_cand -> qwen_idx_select candidates (decode)
    cand: u64,
}

const MAXSPLIT: usize = 32;

fn bufs(g: &Gpu, cap: usize, tmax: usize, lds: usize, int8: bool, keep: &mut Vec<Buf>) -> B {
    let mut z = |n: usize| {
        let b = g.alloc_zeroed(n).unwrap();
        let p = b.ptr;
        keep.push(b);
        p
    };
    B {
        cap,
        lds,
        q: z(tmax * 6144 * 4),
        gate: z(tmax * 6144 * 4),
        kc: z(2 * cap * 256 * if int8 { 1 } else { 2 }),
        vc: z(2 * cap * 256 * if int8 { 1 } else { 2 }),
        kraw: z(cap * 128 * 2),
        kblk: z(128 * cap / 4 * 4),
        pooled: z(cap / 4 * 128 * 4),
        iqo: z(tmax * 512 * 4),
        score: z(tmax * lds * 4),
        idx: z(tmax * QSA_W * 4),
        nsel: z(tmax * 4),
        out: z(tmax * 6144 * 4),
        part: z(MAXSPLIT * 2 * 12 * 256 * 4),
        ml: z(MAXSPLIT * 2 * 12 * 2 * 4),
        ks: if int8 { z(2 * cap * 4) } else { 0 },
        vs: if int8 { z(2 * cap * 4) } else { 0 },
        hist: z(4097 * 4),
        cand: z(2 * 4096 * 4),
    }
}

/// per-call offsets (the caller's token t of this call is row t of these buffers)
struct Io {
    qf: u64,
    k: u64,
    v: u64,
    iq: u64,
    ik: u64,
}
struct Norms {
    q: u64,
    k: u64,
    iq: u64,
    ik: u64,
}

fn prep(g: &Gpu, b: &B, io: &Io, nw: &Norms, t: usize, pos0: usize) {
    let (ti, pi) = (Arg::I(t as i32), Arg::I(pos0 as i32));
    g.launch(g.kernel("qwen_qkv_prep").unwrap(), (28, t as u32, 1), 256, 0,
        &[Arg::P(io.qf), Arg::P(io.k), Arg::P(io.v), Arg::P(nw.q), Arg::P(nw.k), ti, pi, Arg::P(b.q), Arg::P(b.gate), Arg::P(b.kc), Arg::P(b.vc), Arg::I(b.cap as i32), Arg::P(b.ks), Arg::P(b.vs), Arg::P(0), Arg::P(0)]).unwrap();
    g.launch(g.kernel("qwen_idx_prep").unwrap(), (5, t as u32, 1), 128, 0,
        &[Arg::P(io.iq), Arg::P(io.ik), Arg::P(nw.iq), ti, pi, Arg::P(b.iqo), Arg::P(b.kraw), Arg::P(0), Arg::P(0)]).unwrap();
    pool(g, b, nw.ik, pos0 / 4, (pos0 + t) / 4);
}

fn pool(g: &Gpu, b: &B, iknw: u64, b0: usize, b1: usize) {
    if b1 > b0 {
        g.launch(g.kernel("qwen_idx_pool").unwrap(), ((b1 - b0) as u32, 1, 1), 128, 0,
            &[Arg::P(b.kraw), Arg::P(iknw), Arg::I(b0 as i32), Arg::P(b.kblk), Arg::I((b.cap / 4) as i32), Arg::P(b.pooled), Arg::P(0), Arg::P(0)]).unwrap();
    }
}

/// scores, selection, attention (+ combine): the part after the prep kernels
fn attend(g: &Gpu, b: &B, t: usize, pos0: usize, nsplit: usize, all: bool) {
    select(g, b, t, pos0, all);
    attn(g, b, t, nsplit);
}

fn select(g: &Gpu, b: &B, t: usize, pos0: usize, all: bool) {
    let nb = (pos0 + t) / 4;
    assert!(nb <= b.lds);
    if nb > 0 {
        score(g, b, t, pos0, all);
    }
    select_only(g, b, t, pos0);
}

/// decode (t == 1) uses the histogram fast path
fn hist(b: &B, t: usize) -> u64 {
    if t == 1 { b.hist } else { 0 }
}

fn score(g: &Gpu, b: &B, t: usize, pos0: usize, all: bool) {
    let nb = (pos0 + t) / 4;
    let gy = if t == 1 { 1 } else { (t as u32).div_ceil(8) };
    g.launch(g.kernel("qwen_idx_score").unwrap(), ((nb as u32).div_ceil(256), gy, 1), 256, 0,
        &[Arg::P(b.iqo), Arg::P(b.kblk), Arg::I((b.cap / 4) as i32), Arg::I(t as i32), Arg::I(pos0 as i32), Arg::P(b.score), Arg::I(b.lds as i32), Arg::I(all as i32), Arg::P(hist(b, t)), Arg::P(0)]).unwrap();
}

fn select_only(g: &Gpu, b: &B, t: usize, pos0: usize) {
    if t == 1 && pos0 + 1 > QSA_W {
        let nb = (pos0 + 1) / 4;
        g.launch(g.kernel("qwen_idx_cand").unwrap(), ((nb as u32).div_ceil(2048), 1, 1), 256, 0,
            &[Arg::P(b.score), Arg::I(pos0 as i32), Arg::P(b.hist), Arg::P(b.cand), Arg::P(0)]).unwrap();
    }
    g.launch(g.kernel("qwen_idx_select").unwrap(), (t as u32, 1, 1), 1024, 0,
        &[Arg::P(b.score), Arg::I(b.lds as i32), Arg::I(pos0 as i32), Arg::P(b.idx), Arg::P(b.nsel), Arg::P(hist(b, t)), Arg::P(b.cand), Arg::P(0)]).unwrap();
}

fn attn(g: &Gpu, b: &B, t: usize, nsplit: usize) {
    assert!(nsplit == 1 || (t == 1 && nsplit <= MAXSPLIT));
    g.launch(g.kernel("qwen_attn").unwrap(), (nsplit as u32, 2, t as u32), 256, 0,
        &[Arg::P(b.q), Arg::P(b.kc), Arg::P(b.vc), Arg::I(b.cap as i32), Arg::P(b.idx), Arg::P(b.nsel), Arg::P(b.gate), Arg::P(b.out), Arg::P(b.part), Arg::P(b.ml), Arg::P(b.ks), Arg::P(b.vs)]).unwrap();
    if nsplit > 1 {
        g.launch(g.kernel("qwen_attn_combine").unwrap(), (24, t as u32, 1), 256, 0,
            &[Arg::P(b.part), Arg::P(b.ml), Arg::I(nsplit as i32), Arg::P(b.gate), Arg::P(b.out)]).unwrap();
    }
}

/// max |a - b| / max |a|
fn rel(want: &[f32], got: &[f32]) -> f64 {
    assert_eq!(want.len(), got.len());
    let m = want.iter().fold(0f64, |m, v| m.max(v.abs() as f64));
    want.iter().zip(got).map(|(a, b)| (*a as f64 - *b as f64).abs()).fold(0f64, f64::max) / m
}

#[test]
fn qwen_attn_oracle_layer3() {
    let Some(fx) = qwen_paths::FIXTURES.get() else {
        eprintln!("skipping: QWEN_FIXTURES not set");
        return;
    };
    let (dump, wdir) = (format!("{fx}/llamacpp/dump-f32"), format!("{fx}/attn"));
    let Some(qfull) = rd(&format!("{dump}/Qcur_full-3_0.f32")) else {
        eprintln!("skipping: no llama.cpp dump");
        return;
    };
    let Some(iqp) = rd(&format!("{wdir}/iq_proj.f32")) else {
        eprintln!("skipping: no indexer q projection ({wdir}/iq_proj.f32)");
        return;
    };
    let d = |n: &str| rd(&format!("{dump}/{n}.f32")).unwrap();
    let w = |n: &str| rd(&format!("{wdir}/{n}.f32")).unwrap();
    let n = 209;
    let g = Gpu::new(0).unwrap();
    let up = |v: &[f32]| g.upload(v).unwrap();
    let (dq, dk, dv, diq, dik) = (up(&qfull), up(&d("Kcur-3_0")), up(&d("Vcur-3_0")), up(&iqp), up(&d("indexer_k_raw-3_0")));
    let (nq, nk, niq, nik) = (up(&w("attn_q_norm")), up(&w("attn_k_norm")), up(&w("indexer.q_norm")), up(&w("indexer.k_norm")));
    let nw = Norms { q: nq.ptr, k: nk.ptr, iq: niq.ptr, ik: nik.ptr };
    let cap = 256;
    let lds = 64;
    let mut outs: Vec<Vec<f32>> = vec![];
    for int8 in [false, true] {
        let mut keep = vec![];
        let b = bufs(&g, cap, n, lds, int8, &mut keep);
        // a 150-token prefill chunk (one split), then one token at a time (4 splits + combine). The per-token buffers
        // are offset to the call's first token so every row lands at its position.
        let off = |base: u64, row: usize, w: usize| base + (row * w * 4) as u64;
        let mut steps = vec![(0usize, 150usize, 1usize)];
        steps.extend((150..n).map(|p| (p, 1, 4)));
        for &(p0, t, ns) in &steps {
            let io = Io { qf: off(dq.ptr, p0, 12288), k: off(dk.ptr, p0, 512), v: off(dv.ptr, p0, 512), iq: off(diq.ptr, p0, 512), ik: off(dik.ptr, p0, 128) };
            let bb = B {
                q: off(b.q, p0, 6144),
                gate: off(b.gate, p0, 6144),
                iqo: off(b.iqo, p0, 512),
                score: off(b.score, p0, lds),
                idx: b.idx + (p0 * QSA_W * 4) as u64,
                nsel: b.nsel + (p0 * 4) as u64,
                out: off(b.out, p0, 6144),
                ..b
            };
            prep(&g, &bb, &io, &nw, t, p0);
            attend(&g, &bb, t, p0, ns, true);
        }
        let dl = |p: u64, k: usize| -> Vec<f32> { g.download(p, k).unwrap() };
        let report = |name: &str, want: &[f32], got: &[f32], tol: f64| {
            let e = rel(want, got);
            eprintln!("layer 3 {name}: max |err| / max |ref| = {e:.2e}");
            assert!(e < tol, "{name}: {e}");
        };
        let out = dl(b.out, n * 6144);
        if int8 {
            report("attn_gated, int8 KV cache", &d("attn_gated-3_0"), &out, 3e-2);
            report("attn_gated, int8 KV vs our f16 KV", &outs[0], &out, 3e-2);
            break;
        }
        report("Qcur (normed + roped q)", &d("Qcur-3_0"), &dl(b.q, n * 6144), 1e-4);
        let kc: Vec<f16> = g.download(b.kc, 2 * cap * 256).unwrap();
        let kg: Vec<f32> = (0..n).flat_map(|t| (0..2).flat_map(move |h| (0..256).map(move |i| (h, t, i)))).map(|(h, t, i)| kc[(h * cap + t) * 256 + i].to_f32()).collect();
        report("Kcur (normed + roped k, f16 cache)", &d("Kcur-3_1"), &kg, 2e-3);
        report("gate_sigmoid", &d("gate_sigmoid-3_0"), &dl(b.gate, n * 6144), 1e-5);
        report("indexer_q", &d("indexer_q-3_0"), &dl(b.iqo, n * 512), 2e-2);
        let nbk = n / 4;
        // the dump ran with an f32 indexer cache; ours is f16
        report("indexer_k_pooled", &d("indexer_k_pooled-3_0")[..nbk * 128], &dl(b.pooled, nbk * 128), 1e-3);
        let kb = dl(b.kblk, 128 * cap / 4);
        let kbt: Vec<f32> = (0..nbk).flat_map(|bk| (0..128).map(move |dd| (bk, dd))).map(|(bk, dd)| kb[dd * cap / 4 + bk]).collect();
        report("indexer_k (pooled, normed, roped)", &d("indexer_k-3_0")[..nbk * 128].to_vec(), &kbt, 1e-3);
        let (sw, sg) = (d("indexer_score-3_0"), dl(b.score, n * lds));
        let (ws, gs): (Vec<f32>, Vec<f32>) = (0..n).flat_map(|t| (0..(t + 1) / 4).map(move |bk| (t, bk))).map(|(t, bk)| (sw[t * 64 + bk], sg[t * lds + bk])).unzip();
        report("indexer_score (visible complete blocks)", &ws, &gs, 3e-2);
        let ns: Vec<i32> = g.download(b.nsel, n).unwrap();
        let ids: Vec<i32> = g.download(b.idx, n * QSA_W).unwrap();
        for t in 0..n {
            assert_eq!(ns[t] as usize, t + 1, "token {t}: dense selection");
            assert!((0..=t).all(|c| ids[t * QSA_W + c] == c as i32));
        }
        report("attn_gated", &d("attn_gated-3_0"), &out, 5e-3);
        let gate = d("gate_sigmoid-3_0");
        let pre: Vec<f32> = out.iter().zip(&gate).map(|(o, s)| o / s).collect();
        report("attn_pregate", &d("attn_pregate-3_0"), &pre, 5e-3);
        outs.push(out);
    }
}

/// CPU reference of one token's selection: (score desc, cell asc) over complete blocks plus the tail
fn ref_select(scores: &[f32], pos: usize) -> Vec<i32> {
    let nvis = pos + 1;
    if nvis <= QSA_W {
        return (0..nvis as i32).collect();
    }
    let (tc, nb) = (nvis % 4, nvis / 4);
    let m = QSA_W - tc;
    let mut ord: Vec<usize> = (0..nb).collect();
    ord.sort_by(|&a, &b| scores[b].partial_cmp(&scores[a]).unwrap().then(a.cmp(&b)));
    let mut cells: Vec<i32> = vec![];
    for &bk in &ord {
        for i in 0..4 {
            if cells.len() < m {
                cells.push((4 * bk + i) as i32);
            }
        }
    }
    cells.extend((4 * nb..nvis).map(|c| c as i32));
    cells.sort();
    cells
}

#[test]
fn qwen_attn_long_context() {
    let g = Gpu::new(0).unwrap();
    let n = 131_072usize;
    let cap = n;
    let capb = cap / 4;
    let tmax = 40;
    let mut r = Rng(0x5ca1_ab1e_2026_1107);
    let kraw: Vec<f16> = (0..n * 128).map(|_| f16::from_f32(r.n())).collect();
    let knw: Vec<f32> = (0..128).map(|_| 0.5 + (r.u() % 1000) as f32 / 1000.0).collect();
    let kv: Vec<f16> = (0..2 * cap * 256).map(|_| f16::from_f32(r.n())).collect();
    let vv: Vec<f16> = (0..2 * cap * 256).map(|_| f16::from_f32(r.n())).collect();
    let mut keep = vec![];
    let b = bufs(&g, cap, tmax, capb, false, &mut keep);
    g.htod_sync(b.kraw, &kraw).unwrap();
    g.htod_sync(b.kc, &kv).unwrap();
    g.htod_sync(b.vc, &vv).unwrap();
    let dknw = g.upload(&knw).unwrap();
    pool(&g, &b, dknw.ptr, 0, capb);
    // pooling: the pre-norm mean is exact; the normed + roped keys within f32 rounding of a CPU recomputation
    let pooled: Vec<f32> = g.download(b.pooled, capb * 128).unwrap();
    let kblk: Vec<f32> = g.download(b.kblk, 128 * capb).unwrap();
    let mut bad = 0;
    let mut e_k = 0f64;
    for bk in (0..capb).step_by(97) {
        let mean: Vec<f32> = (0..128).map(|dd| (((kraw[4 * bk * 128 + dd].to_f32() + kraw[(4 * bk + 1) * 128 + dd].to_f32()) + kraw[(4 * bk + 2) * 128 + dd].to_f32()) + kraw[(4 * bk + 3) * 128 + dd].to_f32()) * 0.25).collect();
        bad += (0..128).filter(|&dd| mean[dd] != pooled[bk * 128 + dd]).count();
        let ss: f64 = mean.iter().map(|v| (*v as f64).powi(2)).sum();
        let sc = 1.0 / (ss / 128.0 + 1e-6).sqrt();
        let y: Vec<f64> = (0..128).map(|dd| mean[dd] as f64 * sc * knw[dd] as f64).collect();
        let p = (4 * bk) as f64;
        for dd in 0..128 {
            let want = if dd < 64 {
                let i = dd % 32;
                let th = p * 1e7f64.powf(-(i as f64) / 32.0);
                let (x0, x1) = (y[i], y[i + 32]);
                if dd < 32 { x0 * th.cos() - x1 * th.sin() } else { x0 * th.sin() + x1 * th.cos() }
            } else {
                y[dd]
            };
            e_k = e_k.max((want - kblk[dd * capb + bk] as f64).abs());
        }
    }
    eprintln!("pooling: {bad} pre-norm means differ; normed + roped keys max abs err {e_k:.2e} (rope at positions up to {n})");
    assert_eq!(bad, 0);
    assert!(e_k < 2e-2, "rope at large positions: f32 angle rounding");
    // queries: random indexer queries / attention queries / gates written straight into the buffers
    let iqo: Vec<f32> = (0..tmax * 512).map(|_| r.n() * 0.2).collect();
    let q: Vec<f32> = (0..tmax * 6144).map(|_| r.n() * 0.5).collect();
    let gate: Vec<f32> = (0..tmax * 6144).map(|_| (r.u() % 1000) as f32 / 1000.0).collect();
    g.htod_sync(b.iqo, &iqo).unwrap();
    g.htod_sync(b.q, &q).unwrap();
    g.htod_sync(b.gate, &gate).unwrap();
    // (pos0, T, nsplit): decode at every tail length near the end and mid-cache, a prefill chunk, a dense token
    for (pos0, t, ns) in [(n - 1, 1, 16), (n - 2, 1, 16), (n - 3, 1, 8), (n - 4, 1, 1), (20_001, 1, 16), (20_000, 40, 1), (1500, 1, 4)] {
        attend(&g, &b, t, pos0, ns, false);
        let sc: Vec<f32> = g.download(b.score, t * capb).unwrap();
        let ids: Vec<i32> = g.download(b.idx, t * QSA_W).unwrap();
        let nsel: Vec<i32> = g.download(b.nsel, t).unwrap();
        let out: Vec<f32> = g.download(b.out, t * 6144).unwrap();
        let mut worst = 0f64;
        for tt in 0..t {
            let pos = pos0 + tt;
            let nb = (pos + 1) / 4;
            // block scores, bit-exact: sequential fmaf per head, relu, heads summed in order
            let mut s = vec![0f32; nb];
            if pos + 1 > QSA_W {
                for (bk, sv) in s.iter_mut().enumerate() {
                    let mut tot = 0f32;
                    for h in 0..4 {
                        let mut a = 0f32;
                        for dd in 0..128 {
                            a = iqo[(tt * 4 + h) * 128 + dd].mul_add(kblk[dd * capb + bk], a);
                        }
                        tot = if h == 0 { a.max(0.0) } else { tot + a.max(0.0) };
                    }
                    *sv = tot;
                }
                let diff = (0..nb).filter(|&bk| s[bk].to_bits() != sc[tt * capb + bk].to_bits()).count();
                assert_eq!(diff, 0, "pos {pos}: block scores differ from the sequential-fma reference");
            }
            let want = ref_select(&s, pos);
            let got = &ids[tt * QSA_W..tt * QSA_W + nsel[tt] as usize];
            assert_eq!(nsel[tt] as usize, want.len(), "pos {pos}: selected count");
            assert_eq!(got, &want[..], "pos {pos}: selected cells");
            let o = ref_attn(&q, &kv, &vv, cap, &want, tt);
            for (i, v) in o.iter().enumerate() {
                let ix = tt * 6144 + i;
                worst = worst.max((v * gate[ix] as f64 - out[ix] as f64).abs());
            }
        }
        eprintln!("long context: pos0 {pos0} T={t} nsplit {ns}: scores bit-exact, selection exact ({} cells), attention max abs err {worst:.2e} (outputs ~0.05)", nsel[0]);
        assert!(worst < 2e-3, "pos0 {pos0}: attention");
    }
    // ties: all-zero indexer queries give every block score 0, one first-level bin holds all 32k keys (the select
    // kernel's global fallback) and the lowest blocks win
    g.htod_sync(b.iqo, &vec![0f32; 512]).unwrap();
    for pos0 in [n - 1, n - 3] {
        attend(&g, &b, 1, pos0, 16, false);
        let ids: Vec<i32> = g.download(b.idx, QSA_W).unwrap();
        let want = ref_select(&vec![0f32; (pos0 + 1) / 4], pos0);
        assert_eq!(&ids[..want.len()], &want[..], "pos {pos0}: all-tie selection");
    }
    eprintln!("long context: all-tie selection (fallback path) exact");
    g.htod_sync(b.iqo, &iqo).unwrap();
    // the int8 KV variant: the same caches quantized per row (amax / 127, rint), against the fp64 reference on the
    // f16 values and against the f16 kernel
    let quant = |x: &[f16]| -> (Vec<i8>, Vec<f32>) {
        let mut q8 = vec![0i8; x.len()];
        let mut sc = vec![0f32; x.len() / 256];
        for (r, row) in x.chunks_exact(256).enumerate() {
            let m = row.iter().fold(0f32, |m, v| m.max(v.to_f32().abs()));
            let s = m / 127.0;
            sc[r] = s;
            for (o, v) in q8[r * 256..].iter_mut().zip(row) {
                *o = if s > 0.0 { (v.to_f32() / s).round_ties_even() as i8 } else { 0 };
            }
        }
        (q8, sc)
    };
    let ((k8, ks), (v8, vs)) = (quant(&kv), quant(&vv));
    let (dk8, dv8, dks, dvs) = (g.upload(&k8).unwrap(), g.upload(&v8).unwrap(), g.upload(&ks).unwrap(), g.upload(&vs).unwrap());
    let b8 = B { kc: dk8.ptr, vc: dv8.ptr, ks: dks.ptr, vs: dvs.ptr, ..b };
    for (pos0, t, ns) in [(n - 1, 1, 16), (20_000, 40, 1)] {
        attend(&g, &b, t, pos0, ns, false);
        let o16: Vec<f32> = g.download(b.out, t * 6144).unwrap();
        attend(&g, &b8, t, pos0, ns, false);
        let o8: Vec<f32> = g.download(b8.out, t * 6144).unwrap();
        let ids: Vec<i32> = g.download(b.idx, t * QSA_W).unwrap();
        let nsel: Vec<i32> = g.download(b.nsel, t).unwrap();
        let (mut e8, mut e16, mut mx) = (0f64, 0f64, 0f64);
        for tt in 0..t {
            let cells = &ids[tt * QSA_W..tt * QSA_W + nsel[tt] as usize];
            let o = ref_attn(&q, &kv, &vv, cap, cells, tt);
            for (i, v) in o.iter().enumerate() {
                let ix = tt * 6144 + i;
                let r = v * gate[ix] as f64;
                mx = mx.max(r.abs());
                e8 = e8.max((r - o8[ix] as f64).abs());
                e16 = e16.max((r - o16[ix] as f64).abs());
            }
        }
        eprintln!("long context int8 KV: pos0 {pos0} T={t}: max abs err {e8:.2e} (f16 KV {e16:.2e}; max |out| {mx:.2e})");
        assert!(e8 < 1e-2, "int8 KV attention");
    }
}

/// [qwen4-35b] the _w4 selection kernels (bitmaps of 131,072 blocks: contexts up to 524,288 cells) over a synthetic
/// 524,288-cell index, given the score kernels' rows: past 262,144 cells against the CPU reference (decode through
/// its histogram and candidates, a prefill chunk, verify windows, the two-pass prefill selection, the all-tie
/// fallback); below it cell for cell against the original kernels too
#[test]
fn qwen_attn_select_wide() {
    let g = Gpu::new(0).unwrap();
    let n = 524_288usize;
    let capb = n / 4;
    let tmax = 40;
    let mut r = Rng(0x5ca1_ab1e_2026_1204);
    let kraw: Vec<f16> = (0..n * 128).map(|_| f16::from_f32(r.n())).collect();
    let knw: Vec<f32> = (0..128).map(|_| 0.5 + (r.u() % 1000) as f32 / 1000.0).collect();
    let mut keep = vec![];
    let b = bufs(&g, n, tmax, capb, true, &mut keep);
    g.htod_sync(b.kraw, &kraw).unwrap();
    let dknw = g.upload(&knw).unwrap();
    pool(&g, &b, dknw.ptr, 0, capb);
    let iqo: Vec<f32> = (0..tmax * 512).map(|_| r.n() * 0.2).collect();
    g.htod_sync(b.iqo, &iqo).unwrap();
    const W4_SMEM: u32 = 2 * 4096 * 4;
    for k in ["qwen_idx_select_w4", "qwen_idx_select_mt_w4", "qwen_idx_select_tp_w4"] {
        g.set_smem(g.kernel(k).unwrap(), W4_SMEM as usize).unwrap();
    }
    let z = |bytes: usize| g.alloc_zeroed(bytes).unwrap();
    // verify windows: a histogram and candidates per token
    let (hmt, cmt) = (z(tmax * 4097 * 4), z(tmax * 2 * 2560 * 4));
    // the two-pass selection's pooled keys block-major (f32, f16), norms and per-32-block maxima
    let (kbm, kbh, kn, kmx) = (z(capb * 128 * 4), z(capb * 128 * 2), z(capb * 8), z(capb.div_ceil(32) * 8));
    let sel = |name: &str, smem: u32, t: usize, pos0: usize, hist: u64, cand: u64| {
        g.launch(g.kernel(name).unwrap(), (t as u32, 1, 1), 1024, smem,
            &[Arg::P(b.score), Arg::I(b.lds as i32), Arg::I(pos0 as i32), Arg::P(b.idx), Arg::P(b.nsel), Arg::P(hist), Arg::P(cand), Arg::P(0)]).unwrap();
    };
    let got = |t: usize| -> Vec<Vec<i32>> {
        let ids: Vec<i32> = g.download(b.idx, t * QSA_W).unwrap();
        let nsel: Vec<i32> = g.download(b.nsel, t).unwrap();
        (0..t).map(|tt| ids[tt * QSA_W..tt * QSA_W + nsel[tt] as usize].to_vec()).collect()
    };
    let want = |t: usize, pos0: usize| -> Vec<Vec<i32>> {
        let sc: Vec<f32> = g.download(b.score, t * capb).unwrap();
        (0..t).map(|tt| ref_select(&sc[tt * capb..tt * capb + (pos0 + tt + 1) / 4], pos0 + tt)).collect()
    };
    // decode (T = 1): histogram and candidates, then the selection; T > 1 (a prefill chunk): the scores alone
    let one = |name: &str, smem: u32, t: usize, pos0: usize| -> Vec<Vec<i32>> {
        score(&g, &b, t, pos0, false);
        if t == 1 {
            g.launch(g.kernel("qwen_idx_cand").unwrap(), ((((pos0 + 1) / 4) as u32).div_ceil(2048), 1, 1), 256, 0,
                &[Arg::P(b.score), Arg::I(pos0 as i32), Arg::P(b.hist), Arg::P(b.cand), Arg::P(0)]).unwrap();
        }
        sel(name, smem, t, pos0, hist(&b, t), b.cand);
        got(t)
    };
    for (pos0, t) in [(n - 1, 1), (n - 2, 1), (n - 3, 1), (n - 4, 1), (300_001, 1), (300_000, tmax), (n - tmax, tmax)] {
        let g4 = one("qwen_idx_select_w4", W4_SMEM, t, pos0);
        assert_eq!(g4, want(t, pos0), "pos0 {pos0} T={t}: qwen_idx_select_w4 against the reference");
    }
    for (pos0, t) in [(200_001, 1), (262_142, 1), (100_000, tmax), (262_144 - tmax, tmax)] {
        let ga = one("qwen_idx_select", 0, t, pos0);
        let g4 = one("qwen_idx_select_w4", W4_SMEM, t, pos0);
        assert_eq!(g4, ga, "pos0 {pos0} T={t}: qwen_idx_select_w4 against qwen_idx_select");
        assert_eq!(g4, want(t, pos0), "pos0 {pos0} T={t}: against the reference");
    }
    eprintln!("wide selection: decode and prefill chunks exact to 524,288 cells, identical to qwen_idx_select below 262,144");
    // verify windows of 4: qwen_idx_score_mt's histograms, qwen_idx_cand_mt's candidates, then the selection
    let mt = |name: &str, smem: u32, t: usize, pos0: usize| -> Vec<Vec<i32>> {
        g.launch(g.kernel("qwen_idx_score_mt").unwrap(), ((capb as u32).div_ceil(256), (t as u32).div_ceil(8), 1), 256, 0,
            &[Arg::P(b.iqo), Arg::P(b.kblk), Arg::I(capb as i32), Arg::I(t as i32), Arg::I(pos0 as i32), Arg::P(b.score), Arg::I(b.lds as i32), Arg::I(0), Arg::P(hmt.ptr), Arg::P(0)]).unwrap();
        g.launch(g.kernel("qwen_idx_cand_mt").unwrap(), ((capb as u32).div_ceil(2048), t as u32, 1), 256, 0,
            &[Arg::P(b.score), Arg::I(b.lds as i32), Arg::I(pos0 as i32), Arg::P(hmt.ptr), Arg::P(cmt.ptr), Arg::P(0)]).unwrap();
        sel(name, smem, t, pos0, hmt.ptr, cmt.ptr);
        got(t)
    };
    for pos0 in [n - 4, 400_003] {
        let g4 = mt("qwen_idx_select_mt_w4", W4_SMEM, 4, pos0);
        assert_eq!(g4, want(4, pos0), "pos0 {pos0}: qwen_idx_select_mt_w4 against the reference");
    }
    let ga = mt("qwen_idx_select_mt", 0, 4, 250_001);
    let g4 = mt("qwen_idx_select_mt_w4", W4_SMEM, 4, 250_001);
    assert_eq!(g4, ga, "qwen_idx_select_mt_w4 against qwen_idx_select_mt");
    assert_eq!(g4, want(4, 250_001), "verify window at 250,001 against the reference");
    eprintln!("wide selection: verify windows exact past 262,144, identical to qwen_idx_select_mt below");
    // the two-pass prefill selection: its picks equal the exact path's (the reference on qwen_idx_score's rows)
    let tp = |name: &str, smem: u32, t: usize, pos0: usize| -> Vec<Vec<i32>> {
        let nb = (pos0 + t) / 4;
        g.launch(g.kernel("qwen_idx_kprep").unwrap(), ((nb as u32).div_ceil(32), 1, 1), 256, 0,
            &[Arg::P(b.kblk), Arg::I(capb as i32), Arg::I(nb as i32), Arg::P(kbm.ptr), Arg::P(kbh.ptr), Arg::P(kn.ptr), Arg::P(kmx.ptr)]).unwrap();
        g.launch(g.kernel("qwen_idx_score_h").unwrap(), ((t as u32).div_ceil(32), (nb as u32).div_ceil(256), 1), 256, 0,
            &[Arg::P(b.iqo), Arg::P(kbh.ptr), Arg::I(t as i32), Arg::I(pos0 as i32), Arg::P(b.score), Arg::I(b.lds as i32)]).unwrap();
        g.launch(g.kernel(name).unwrap(), (t as u32, 1, 1), 1024, smem,
            &[Arg::P(b.score), Arg::I(b.lds as i32), Arg::I(pos0 as i32), Arg::P(b.idx), Arg::P(b.nsel), Arg::P(b.iqo), Arg::P(kbm.ptr), Arg::P(kn.ptr), Arg::P(kmx.ptr), Arg::I(nb.div_ceil(32) as i32), Arg::P(0)]).unwrap();
        got(t)
    };
    for pos0 in [n - tmax, 350_000] {
        score(&g, &b, tmax, pos0, false);
        let w = want(tmax, pos0);
        assert_eq!(tp("qwen_idx_select_tp_w4", W4_SMEM, tmax, pos0), w, "pos0 {pos0}: qwen_idx_select_tp_w4 against the exact selection");
    }
    let ga = tp("qwen_idx_select_tp", 0, tmax, 150_000);
    assert_eq!(tp("qwen_idx_select_tp_w4", W4_SMEM, tmax, 150_000), ga, "qwen_idx_select_tp_w4 against qwen_idx_select_tp");
    eprintln!("wide selection: two-pass prefill selection exact past 262,144, identical to qwen_idx_select_tp below");
    // ties: all-zero queries, one first-level bin holds every key (the candidates overflow: the scores' fallback)
    g.htod_sync(b.iqo, &vec![0f32; tmax * 512]).unwrap();
    for pos0 in [n - 1, n - 3] {
        let g4 = one("qwen_idx_select_w4", W4_SMEM, 1, pos0);
        assert_eq!(g4[0], ref_select(&vec![0f32; (pos0 + 1) / 4], pos0), "pos {pos0}: all-tie selection");
    }
    eprintln!("wide selection: all-tie selection (fallback path) exact at 524,287");
}

/// fp64 attention of token tt's 24 heads over `cells` (f16 K / V cache values), before the gate: [24 * 256]
fn ref_attn(q: &[f32], kv: &[f16], vv: &[f16], cap: usize, cells: &[i32], tt: usize) -> Vec<f64> {
    let mut out = vec![0f64; 6144];
    for h in 0..24 {
        let kh = h / 12;
        let qh = &q[(tt * 24 + h) * 256..(tt * 24 + h + 1) * 256];
        let lg: Vec<f64> = cells.iter().map(|&c| (0..256).map(|i| qh[i] as f64 * kv[(kh * cap + c as usize) * 256 + i].to_f32() as f64).sum::<f64>() / 16.0).collect();
        let mx = lg.iter().cloned().fold(f64::MIN, f64::max);
        let e: Vec<f64> = lg.iter().map(|v| (v - mx).exp()).collect();
        let z: f64 = e.iter().sum();
        for i in 0..256 {
            out[h * 256 + i] = cells.iter().zip(&e).map(|(&c, w)| w * vv[(kh * cap + c as usize) * 256 + i].to_f32() as f64).sum::<f64>() / z;
        }
    }
    out
}

#[test]
fn qwen_attn_timing() {
    let g = Gpu::new(0).unwrap();
    let cap = 262_144usize;
    let capb = cap / 4;
    let tpre = 2048;
    let mut keep = vec![];
    let b = bufs(&g, cap, tpre, capb, false, &mut keep);
    // the int8 variant's cache and scales, the rest shared
    let (k8, v8, ks, vs) = (g.alloc_zeroed(2 * cap * 256).unwrap(), g.alloc_zeroed(2 * cap * 256).unwrap(), g.alloc_zeroed(2 * cap * 4).unwrap(), g.alloc_zeroed(2 * cap * 4).unwrap());
    let b8 = B { kc: k8.ptr, vc: v8.ptr, ks: ks.ptr, vs: vs.ptr, ..b };
    let mut r = Rng(7);
    let kblk: Vec<f32> = (0..128 * capb).map(|_| r.n()).collect();
    g.htod_sync(b.kblk, &kblk).unwrap();
    // per-token inputs (wq / wk / wv / indexer projections), random
    let rnd = |n: usize, r: &mut Rng| -> Buf { g.upload(&(0..n).map(|_| r.n()).collect::<Vec<f32>>()).unwrap() };
    let (qf, k, v, iq, ik) = (rnd(tpre * 12288, &mut r), rnd(tpre * 512, &mut r), rnd(tpre * 512, &mut r), rnd(tpre * 512, &mut r), rnd(tpre * 128, &mut r));
    let ones = g.upload(&vec![1f32; 256]).unwrap();
    let nw = Norms { q: ones.ptr, k: ones.ptr, iq: ones.ptr, ik: ones.ptr };
    let io = Io { qf: qf.ptr, k: k.ptr, v: v.ptr, iq: iq.ptr, ik: ik.ptr };
    let ev: Vec<Event> = (0..7).map(|_| g.timed_event().unwrap()).collect();
    for ctx in [4096usize, 32_768, 118_000, 250_000] {
        let pos0 = ctx - 1;
        let run = || {
            g.record(ev[0], false).unwrap();
            prep(&g, &b, &io, &nw, 1, pos0);
            g.record(ev[1], false).unwrap();
            score(&g, &b, 1, pos0, false);
            g.record(ev[2], false).unwrap();
            select_only(&g, &b, 1, pos0);
            g.record(ev[3], false).unwrap();
            attn(&g, &b, 1, 16);
            g.record(ev[4], false).unwrap();
            attn(&g, &b, 1, 32);
            g.record(ev[5], false).unwrap();
            attn(&g, &b8, 1, 32);
            g.record(ev[6], false).unwrap();
        };
        run();
        g.sync().unwrap();
        let it = 50;
        let mut acc = [0f32; 6];
        for _ in 0..it {
            run();
            g.sync().unwrap();
            for (i, a) in acc.iter_mut().enumerate() {
                *a += g.elapsed_ms(ev[i], ev[i + 1]).unwrap() * 1000.0 / it as f32;
            }
        }
        eprintln!("decode ctx {ctx}: prep {:.1} us, score {:.1} us, select {:.1} us (score + select {:.1}), attention f16 16 splits {:.1} us, 32 splits {:.1} us, int8 KV 32 splits {:.1} us; total (f16, 32 splits) {:.1} us",
            acc[0], acc[1], acc[2], acc[1] + acc[2], acc[3], acc[4], acc[5], acc[0] + acc[1] + acc[2] + acc[4]);
    }
    // a 16,384-token prefill chunk at depth 118,000 as 8 sub-chunks of 2,048 (the score buffer holds 2,048 rows):
    // prep, score + select, attention per sub-chunk, positions advancing
    let depth = 118_000;
    let lds = (depth + 8 * tpre) / 4;
    assert!(lds <= capb);
    let bp = B { lds, ..b };
    let mut acc = [0f32; 3];
    for c in 0..8 {
        let pos0 = depth + c * tpre;
        g.record(ev[0], false).unwrap();
        prep(&g, &bp, &io, &nw, tpre, pos0);
        g.record(ev[1], false).unwrap();
        select(&g, &bp, tpre, pos0, false);
        g.record(ev[2], false).unwrap();
        attn(&g, &bp, tpre, 1);
        g.record(ev[3], false).unwrap();
        g.sync().unwrap();
        for (i, a) in acc.iter_mut().enumerate() {
            *a += g.elapsed_ms(ev[i], ev[i + 1]).unwrap();
        }
    }
    let tot: f32 = acc.iter().sum();
    eprintln!("prefill 16,384 tokens at depth {depth} (8 x 2,048): prep {:.2} ms, score + select {:.2} ms, attention {:.2} ms, total {tot:.2} ms = {:.0} tok/s per layer", acc[0], acc[1], acc[2], 16384.0 / tot * 1000.0);
}
