#![cfg(feature = "cuda")]
//! Every row kernel of a several-token pass (gpumodel/pass.rs) against the one-token decode kernel it comes from, launched
//! once per row: the same outputs, bit for bit.
use luma::gpu::*;

const D: usize = 5120;
const T: usize = 4;

struct Rng(u64);
impl Rng {
    fn f(&mut self, scale: f32) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        let e = (self.0 >> 8) % 12;
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * scale * 0.5f32.powi(e as i32)
    }
    fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.f(scale)).collect()
    }
    fn bf16(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| half::bf16::from_f32(self.f(scale)).to_f32()).collect()
    }
}

/// a vector of LUMA_ABLATE and the range it leaves alone, in every third round none
fn ablation(r: &mut Rng, round: usize) -> Vec<f32> {
    let mut v = r.vec(D, 0.2);
    v.extend([[0.0, 0.0], [-3.0, 5.0], [2.0, 9.0]][round % 3]);
    v
}

/// u32 words of `a` and `b` that differ
fn diff(g: &Gpu, a: &Buf, b: &Buf, words: usize) -> usize {
    let (a, b): (Vec<u32>, Vec<u32>) = (g.download(a.ptr, words).unwrap(), g.download(b.ptr, words).unwrap());
    a.iter().zip(&b).filter(|(a, b)| a != b).count()
}

#[test]
#[ignore]
fn tails_match_decode() {
    let g = Gpu::new(0).unwrap();
    let mut r = Rng(0x1234_5678_9abc_def1);
    let k = |n: &str| g.kernel(n).unwrap();
    let (d, eps) = (D as i32, 1e-6f32);
    let mut prefill = [0usize; 2];
    for round in 0..600 {
        let h0 = r.bf16(T * 4 * D, 6.0);
        let (h1, h2, h3) = (g.upload(&h0).unwrap(), g.upload(&h0).unwrap(), g.upload(&h0).unwrap());
        let (a, out0, mixes, w) = (g.upload(&r.vec(T * D, 2.0)).unwrap(), g.upload(&r.vec(T * D, 2.0)).unwrap(), g.upload(&r.vec(T * 24, 1.0)).unwrap(), g.upload(&r.vec(D, 1.5)).unwrap());
        let v = g.upload(&ablation(&mut r, round)).unwrap();
        let vp = if round % 2 == 0 { v.ptr } else { 0 };
        let out = || g.alloc_zeroed(T * D * 4).unwrap();
        let (x1, x2, x3, hx1, hx2) = (out(), out(), out(), out(), out());
        // the attention's tail
        g.launch(k("ablate_post_pre_norm_rows"), (T as u32, 1, 1), 1024, 0, &[Arg::P(h1.ptr), Arg::P(a.ptr), Arg::P(vp), Arg::P(mixes.ptr), Arg::P(w.ptr), Arg::P(x1.ptr), Arg::P(hx1.ptr), Arg::I(d), Arg::F(eps)]).unwrap();
        for t in 0..T {
            let at = (t * D * 4) as u64;
            g.launch(k("ablate_post_pre_norm"), (1, 1, 1), 1024, 0, &[Arg::P(h2.ptr + 4 * at), Arg::P(a.ptr + at), Arg::P(vp), Arg::P(mixes.ptr + (t * 96) as u64), Arg::P(w.ptr), Arg::P(x2.ptr + at), Arg::P(hx2.ptr + at), Arg::I(d), Arg::F(eps)]).unwrap();
        }
        g.launch(k("attn_tail_fused"), (T as u32, 1, 1), 1024, 0, &[Arg::P(h3.ptr), Arg::P(a.ptr), Arg::P(mixes.ptr), Arg::P(vp), Arg::P(w.ptr), Arg::P(x3.ptr), Arg::I(d), Arg::F(eps)]).unwrap();
        let bad = (diff(&g, &h1, &h2, T * 4 * D), diff(&g, &x1, &x2, T * D), diff(&g, &hx1, &hx2, T * D));
        assert_eq!(bad, (0, 0, 0), "attention tail, round {round}: streams, input, handoff");
        prefill[0] += diff(&g, &h1, &h3, T * 4 * D);
        prefill[1] += diff(&g, &x1, &x3, T * D);
        // the FFN's: the handoff buffer holds the CPU's and GPU1's sums at 1024 + 32 D and 1024 + 64 D bytes
        let xch = g.upload(&r.vec(256 + 24 * D + T * D, 2.0)).unwrap();
        g.launch(k("combine_post_pre_norm_rows"), (T as u32, 1, 1), 1024, 0, &[Arg::P(a.ptr), Arg::P(out0.ptr), Arg::P(xch.ptr), Arg::I(d), Arg::I(1), Arg::I(1), Arg::P(h1.ptr), Arg::P(mixes.ptr), Arg::P(w.ptr), Arg::P(x1.ptr), Arg::F(eps), Arg::I(1), Arg::I(1)]).unwrap();
        for t in 0..T {
            let at = (t * D * 4) as u64;
            g.launch(k("combine_post_pre_norm"), (1, 1, 1), 1024, 0, &[Arg::P(a.ptr + at), Arg::P(out0.ptr + at), Arg::P(xch.ptr + at), Arg::I(d), Arg::I(1), Arg::I(1), Arg::P(h2.ptr + 4 * at), Arg::P(mixes.ptr + (t * 96) as u64), Arg::P(w.ptr), Arg::P(x2.ptr + at), Arg::F(eps), Arg::I(1)]).unwrap();
        }
        let bad = (diff(&g, &h1, &h2, T * 4 * D), diff(&g, &x1, &x2, T * D));
        assert_eq!(bad, (0, 0), "FFN tail, round {round}: streams, input");
    }
    println!("prefill's attn_tail_fused against decode's tail: {} of {} stream values, {} of {} inputs differ", prefill[0], 600 * T * 4 * D, prefill[1], 600 * T * D);
}

/// m1f_gemv_rows_12 against m1f_gemv_12_ef (decode's) on random 6-bit weights: the shapes of q_a, kv, q_b, o_b and the grouped o_a
#[test]
#[ignore]
fn dense_rows_match_decode() {
    let g = Gpu::new(0).unwrap();
    let mut r = Rng(0x0bad_5678_9abc_def1);
    let k = |n: &str| g.kernel(n).unwrap();
    for (kk, n, batch) in [(5120usize, 1536usize, 1usize), (5120, 512, 1), (1536, 32768, 1), (8192, 5120, 1), (4096, 1024, 8), (2304, 5120, 1)] {
        // a matrix: tiles of 16 x 16 at 6 bits a weight, then k input and n output scales in f16
        let tiles = kk / 16 * (n / 16) * 16 * 12;
        let stride = (tiles + (kk + n) * 2).next_multiple_of(256);
        let mut w = vec![0u8; stride * batch];
        for b in 0..batch {
            w[b * stride..b * stride + tiles].chunks_mut(8).for_each(|c| {
                r.f(1.0);
                c.copy_from_slice(&(r.0.wrapping_mul(0x2545_f491_4f6c_dd1d)).to_le_bytes()[..c.len()]);
            });
            for i in 0..kk + n {
                w[b * stride + tiles + 2 * i..][..2].copy_from_slice(&half::f16::from_f32(r.f(0.05) + 0.01).to_bits().to_le_bytes());
            }
        }
        let w = g.upload(&w).unwrap();
        let s = 1280usize.div_ceil(n / 128 * batch).clamp(1, kk / 256);
        let smem = (4 * 256 * (kk / 256).div_ceil(s)) as u32;
        let grid = ((s * n / 128) as u32, batch as u32, 1);
        let (part, cnt) = (g.alloc(batch * s * T * n * 4).unwrap(), g.alloc_zeroed(4096).unwrap());
        for t in 1..=T {
            let x = g.upload(&r.vec(t * batch * kk, 2.0)).unwrap();
            let (y1, y2) = (g.alloc_zeroed(t * batch * n * 4).unwrap(), g.alloc_zeroed(t * batch * n * 4).unwrap());
            let kn = match t {
                2 => "m1f_gemv_rows_12_t2_ef",
                3 => "m1f_gemv_rows_12_t3_ef",
                4 => "m1f_gemv_rows_12_t4_ef",
                _ => "m1f_gemv_rows_12",
            };
            g.set_smem(k(kn), 96 * 1024).unwrap();
            g.launch(k(kn), grid, 128, t as u32 * smem, &[Arg::P(w.ptr), Arg::P(stride as u64), Arg::P(0), Arg::P(x.ptr), Arg::I((batch * kk) as i32), Arg::I(kk as i32), Arg::P(y1.ptr), Arg::I((batch * n) as i32), Arg::I(n as i32), Arg::I(kk as i32), Arg::I(n as i32), Arg::I(s as i32), Arg::I(t as i32), Arg::P(part.ptr), Arg::P(cnt.ptr), Arg::I(0)]).unwrap();
            for j in 0..t {
                g.launch(k("m1f_gemv_12_ef"), grid, 128, smem, &[Arg::P(w.ptr), Arg::P(stride as u64), Arg::P(0), Arg::P(x.ptr + (j * batch * kk * 4) as u64), Arg::I(kk as i32), Arg::P(y2.ptr + (j * batch * n * 4) as u64), Arg::I(kk as i32), Arg::I(n as i32), Arg::I(s as i32), Arg::P(part.ptr), Arg::P(cnt.ptr), Arg::I(0)]).unwrap();
            }
            assert_eq!(diff(&g, &y1, &y2, t * batch * n), 0, "{kn} {batch} x {kk} x {n}, {t} rows, {s} splits: values that differ");
        }
    }
}

/// the several-row GEMVs of the indexer's and routers' f16 / bf16 matrices against their one-token kernels, and the
/// router's fused with its top-k
#[test]
#[ignore]
fn plain_rows_match_decode() {
    let g = Gpu::new(0).unwrap();
    let mut r = Rng(0x0fee_5678_9abc_def1);
    let k = |n: &str| g.kernel(n).unwrap();
    for round in 0..60 {
        for (rows_k, one_k, n, kk, per, bf) in [("gemv_f16_sk", "gemv_f16_sk1", 128usize, 512usize, 1usize, false), ("gemv_f16_sk", "gemv_f16_sk1", 32, D, 1, false), ("gemv_f16", "gemv_f16_1", 4096, 1536, 4, false), ("gemv_bf16_sk", "gemv_bf16_sk1", 384, D, 1, true), ("gemv_bf16_sk", "gemv_bf16_router_pub", 384, D, 1, true)] {
            let v = r.vec(n * kk, 0.1);
            let w = g.upload(&v.iter().map(|&v| if bf { half::bf16::from_f32(v).to_bits() } else { half::f16::from_f32(v).to_bits() }).collect::<Vec<u16>>()).unwrap();
            let x = g.upload(&r.vec(T * kk, 2.0)).unwrap();
            let (y1, y2) = (g.alloc_zeroed(T * n * 4).unwrap(), g.alloc_zeroed(T * n * 4).unwrap());
            let args = |x: u64, y: u64, t: usize| [Arg::P(w.ptr), Arg::P(x), Arg::P(y), Arg::I(n as i32), Arg::I(kk as i32), Arg::I(t as i32), Arg::I(kk as i32), Arg::I(n as i32), Arg::P(0)];
            g.launch(k(rows_k), (n.div_ceil(per) as u32, 1, 1), 128, 0, &args(x.ptr, y1.ptr, T)).unwrap();
            let (bias, sel, wts, xch, cnt) = (g.alloc_zeroed(n * 4).unwrap(), g.alloc_zeroed(256).unwrap(), g.alloc_zeroed(256).unwrap(), g.alloc_zeroed(4096).unwrap(), g.alloc_zeroed(4).unwrap());
            let (sel2, wts2, xch2) = (g.alloc_zeroed(256).unwrap(), g.alloc_zeroed(256).unwrap(), g.alloc_zeroed(4096).unwrap());
            if one_k == "gemv_bf16_router_pub" {
                g.launch(k("gemv_bf16_router_pub_rows"), (n as u32, 1, 1), 128, 0, &[Arg::P(w.ptr), Arg::P(x.ptr), Arg::P(y1.ptr), Arg::P(bias.ptr), Arg::P(sel.ptr), Arg::P(wts.ptr), Arg::I(n as i32), Arg::I(kk as i32), Arg::I(6), Arg::F(1.5), Arg::P(0), Arg::P(xch.ptr), Arg::I(7), Arg::I(T as i32), Arg::P(cnt.ptr)]).unwrap();
            }
            for t in 0..T {
                let (xt, yt) = (x.ptr + (t * kk * 4) as u64, y2.ptr + (t * n * 4) as u64);
                if one_k == "gemv_bf16_router_pub" {
                    let at = (t * 6 * 4) as u64;
                    g.launch(k(one_k), (n as u32, 1, 1), 128, 0, &[Arg::P(w.ptr), Arg::P(xt), Arg::P(yt), Arg::P(bias.ptr), Arg::P(sel2.ptr + at), Arg::P(wts2.ptr + at), Arg::I(n as i32), Arg::I(kk as i32), Arg::I(6), Arg::F(1.5), Arg::P(0), Arg::P(xch2.ptr), Arg::I(7), Arg::I(1), Arg::P(cnt.ptr)]).unwrap();
                } else {
                    g.launch(k(one_k), (n.div_ceil(per) as u32, 1, 1), 128, 0, &args(xt, yt, 1)).unwrap();
                }
            }
            assert_eq!(diff(&g, &y1, &y2, T * n), 0, "{rows_k} against {one_k}, {n} x {kk}, round {round}");
            if one_k == "gemv_bf16_router_pub" {
                assert_eq!((diff(&g, &sel, &sel2, T * 6), diff(&g, &wts, &wts2, T * 6)), (0, 0), "gemv_bf16_router_pub_rows picks/weights, round {round}");
            }
        }
    }
}

/// At wraparound each query sees both old ring slots and its own prefix of the pass.
#[test]
#[ignore]
fn staged_window_matches_contiguous() {
    let g = Gpu::new(0).unwrap();
    let (w, hd, nh) = (128usize, 512usize, 64usize);
    let mut r = Rng(0x5ca7_7e12);
    let rows: Vec<_> = r.vec((w + T) * hd, 1.0).into_iter().map(|x| half::bf16::from_f32(x).to_bits()).collect();
    let full = g.upload(&rows).unwrap();
    let old = g.upload(&rows[..w * hd]).unwrap();
    let new = g.upload(&rows[w * hd..]).unwrap();
    let q = g.upload(&r.vec(T * nh * hd, 1.0)).unwrap();
    let part = T * (w / 32) * nh * (hd + 2);
    let a = g.alloc(part * 4).unwrap();
    let b = g.alloc(part * 4).unwrap();
    for t in 2..=T {
        let idx: Vec<_> = (0..t).flat_map(|j| (j + 1..w + j + 1).map(|p| if p < w { (p + w - 1) % w } else { p })).map(|i| i as i32).collect();
        let wi = g.upload(&idx).unwrap();
        let kn = g.kernel("sparse_attn_tile_rows").unwrap();
        g.set_smem(kn, 96 * 1024).unwrap();
        for (win, out, new) in [(&full, &a, 0), (&old, &b, new.ptr)] {
            let args = [Arg::P(q.ptr), Arg::P(win.ptr), Arg::P(wi.ptr), Arg::I(w as i32), Arg::P(0), Arg::P(0), Arg::I(0), Arg::P(out.ptr), Arg::I(nh as i32), Arg::I(hd as i32), Arg::F(1.0 / (hd as f32).sqrt()), Arg::P(new)];
            g.launch(kn, (t as u32, (nh / 16) as u32, (w / 32) as u32), 512, 33280 + 2048 * 16, &args).unwrap();
        }
        assert_eq!(diff(&g, &a, &b, t * part / T), 0, "window T={t}");
    }
}

/// a pass's KV rows into the ring, then its dropped tokens' slots back: what is left is the ring with the kept rows only
/// (but for the first dropped token's slot, which its successor writes before anything reads it)
#[test]
#[ignore]
fn ring_store_and_undo() {
    let g = Gpu::new(0).unwrap();
    let (w, hd, t) = (128usize, 512usize, T);
    let i = |v: usize| Arg::I(v as i32);
    for p0 in [1024usize, 1150, 1151, 5000] {
        let rows = w + t;
        let staged = g.alloc((1 + 3) * t * hd * 2).unwrap();
        let layers: Vec<Vec<u16>> = (0..3).map(|l| (0..rows * hd).map(|k| (k * 7 + l * 131 + p0) as u16).collect()).collect();
        for keep in 1..=t {
            let bufs: Vec<Buf> = layers.iter().map(|v| g.upload(&v[..w * hd]).unwrap()).collect();
            for (l, b) in bufs.iter().enumerate() {
                g.htod_sync(staged.ptr, &layers[l][w * hd..]).unwrap();
                g.launch(g.kernel("pass_ring_store").unwrap(), (t as u32, 1, 1), 128, 0, &[Arg::P(b.ptr), Arg::P(staged.ptr), i(w), i(hd), i(p0), i((l + 1) * t)]).unwrap();
            }
            if keep + 1 < t {
                let ptrs = g.upload(&bufs.iter().map(|b| b.ptr).collect::<Vec<u64>>()).unwrap();
                g.launch(g.kernel("pass_ring_undo").unwrap(), ((t - keep - 1) as u32, 3, 1), 128, 0, &[Arg::P(ptrs.ptr), Arg::P(staged.ptr), i(w), i(hd), i(p0), i(t), i(keep + 1)]).unwrap();
            }
            for (b, old) in bufs.iter().zip(&layers) {
                let got: Vec<u16> = g.download(b.ptr, w * hd).unwrap();
                let mut want = old[..w * hd].to_vec();
                for j in 0..keep {
                    want[(p0 + j) % w * hd..][..hd].copy_from_slice(&old[(w + j) * hd..][..hd]);
                }
                let skip = (keep < t).then_some((p0 + keep) % w);
                for s in (0..w).filter(|&s| Some(s) != skip) {
                    assert!(got[s * hd..][..hd] == want[s * hd..][..hd], "slot {s}, {keep} kept from {p0}");
                }
            }
        }
    }
}

#[test]
#[ignore]
fn kv_merge_route_match_decode() {
    let g = Gpu::new(0).unwrap();
    let mut r = Rng(0x0dd0_5678_9abc_def1);
    let k = |n: &str| g.kernel(n).unwrap();
    let (hd, nh, rd, e, top) = (512usize, 64usize, 64usize, 384usize, 6usize);
    for round in 0..40 {
        let freqs = g.upload(&(0..rd / 2).map(|i| 1e4f32.powf(-2.0 * i as f32 / rd as f32)).collect::<Vec<f32>>()).unwrap();
        let pos = 1000 + round * 7919;
        let out = |n: usize| g.alloc_zeroed(n).unwrap();
        // the KV row
        let (x, w) = (g.upload(&r.vec(T * hd, 3.0)).unwrap(), g.upload(&r.vec(hd, 1.5)).unwrap());
        let (o1, o2) = (out(T * hd * 2), out(T * hd * 2));
        let kv = |name: &str, rows: u32, x: u64, p: usize, o: u64| g.launch(k(name), (rows, 1, 1), 1024, 0, &[Arg::P(x), Arg::P(w.ptr), Arg::I(hd as i32), Arg::F(1e-6), Arg::P(freqs.ptr), Arg::I(rd as i32), Arg::I(p as i32), Arg::P(o)]).unwrap();
        kv("kv_finish_rows", T as u32, x.ptr, pos, o1.ptr);
        (0..T).for_each(|t| kv("kv_finish", 1, x.ptr + (t * hd * 4) as u64, pos + t, o2.ptr + (t * hd * 2) as u64));
        assert_eq!(diff(&g, &o1, &o2, T * hd / 2), 0, "KV rows, round {round}");
        // the attention's merge: S tiles a row
        let s = [5usize, 33, 40, 64][round % 4];
        let (part, sinks) = (g.upload(&r.vec(T * s * nh * (hd + 2), 1.0)).unwrap(), g.upload(&r.vec(nh, 1.0)).unwrap());
        let (o1, o2) = (out(T * nh * hd * 4), out(T * nh * hd * 4));
        let merge = |name: &str, rows: u32, part: u64, p: usize, o: u64| {
            g.launch(k(name), (rows, nh as u32, 1), hd as u32, 0, &[Arg::P(part), Arg::I(s as i32), Arg::P(sinks.ptr), Arg::P(o), Arg::I(nh as i32), Arg::I(hd as i32), Arg::P(freqs.ptr), Arg::I(rd as i32), Arg::I(p as i32), Arg::I(1)]).unwrap()
        };
        merge("sparse_attn_merge_rf_rows", T as u32, part.ptr, pos, o1.ptr);
        (0..T).for_each(|t| merge("sparse_attn_merge_rf", 1, part.ptr + (t * s * nh * (hd + 2) * 4) as u64, pos + t, o2.ptr + (t * nh * hd * 4) as u64));
        assert_eq!(diff(&g, &o1, &o2, T * nh * hd), 0, "attention merge, round {round}, {s} tiles");
        // the route: picks at 256, weights at 512, row count (a word, one-token calls write theirs), sequence number at 0
        let (logits, bias) = (g.upload(&r.vec(T * e, 8.0)).unwrap(), g.upload(&r.vec(e, 0.2)).unwrap());
        let (s1, s2, w1, w2, x1, x2) = (out(256), out(256), out(256), out(256), out(4096), out(4096));
        let route = |name: &str, logits: u64, sel: u64, wts: u64, xch: u64, n: i32| {
            g.launch(k(name), (1, 1, 1), e as u32, 0, &[Arg::P(logits), Arg::P(bias.ptr), Arg::P(sel), Arg::P(wts), Arg::I(e as i32), Arg::I(top as i32), Arg::F(1.5), Arg::P(0), Arg::P(xch), Arg::I(7), Arg::I(n)]).unwrap()
        };
        route("router_publish_rows_nox", logits.ptr, s1.ptr, w1.ptr, x1.ptr, T as i32);
        for t in 0..T {
            let at = (t * top * 4) as u64;
            route("router_publish_par_nox", logits.ptr + (t * e * 4) as u64, s2.ptr + at, w2.ptr + at, x2.ptr, 1);
        }
        assert_eq!((diff(&g, &s1, &s2, T * top), diff(&g, &w1, &w2, T * top)), (0, 0), "route, round {round}: picks, weights");
        let (h, sel, wts): (Vec<u32>, Vec<u32>, Vec<u32>) = (g.download(x1.ptr, 1024).unwrap(), g.download(s1.ptr, T * top).unwrap(), g.download(w1.ptr, T * top).unwrap());
        assert_eq!((h[0], &h[64..64 + T * top], &h[128..128 + T * top]), (7, &sel[..], &wts[..]), "route, round {round}: the handoff");
    }
}

/// the fused router and lookahead, whose rows pick at once, against the kernels that pick a row after the other: the same
/// experts, weights and handoff with equal and non-finite scores too
#[test]
#[ignore]
fn picks_at_once_match_serial() {
    let g = Gpu::new(0).unwrap();
    let mut r = Rng(0x0b1c_5678_9abc_def1);
    let k = |n: &str| g.kernel(n).unwrap();
    let i = |v: usize| Arg::I(v as i32);
    let (e, top) = (384usize, 6usize);
    for round in 0..200 {
        let mut w = r.vec(e * D, 0.1);
        for q in 0..e {
            match (round % 4, r.f(1.0).to_bits() % 5) {
                (1, 0..=2) => w[q * D..][..D].fill(0.0),
                (2, 0) => w[q * D] = f32::NAN,
                (2, 1) => w[q * D] = f32::INFINITY,
                (3, _) if round % 8 == 3 => w[q * D] = f32::NAN,
                _ => {}
            }
        }
        let w = g.upload(&w.iter().map(|&v| half::bf16::from_f32(v).to_bits()).collect::<Vec<u16>>()).unwrap();
        let x = g.upload(&r.vec(T * D, 2.0)).unwrap();
        let bias = g.upload(&if round % 4 == 1 { vec![0.0; e] } else { r.vec(e, 0.2) }).unwrap();
        for t in 1..=T {
            let out = |n: usize| g.alloc_zeroed(n).unwrap();
            let (y, s1, s2, x1, x2, cnt) = (out(T * e * 4), out(512), out(512), out(4096), out(4096), out(4));
            // (the time of the handoff aside)
            let xw = |b: &Buf| { let mut v: Vec<u32> = g.download(b.ptr, 1024).unwrap(); v[2..4].fill(0); v };
            let kn = if t == 1 { "gemv_bf16_router_pub" } else { "gemv_bf16_router_pub_rows" };
            g.launch(k(kn), (e as u32, 1, 1), 128, 0, &[Arg::P(w.ptr), Arg::P(x.ptr), Arg::P(y.ptr), Arg::P(bias.ptr), Arg::P(s1.ptr), Arg::P(s1.ptr + 256), i(e), i(D), i(top), Arg::F(1.5), Arg::P(0), Arg::P(x1.ptr), Arg::I(7), i(t), Arg::P(cnt.ptr)]).unwrap();
            let serial = |n: usize, s: &Buf, xch: &Buf| g.launch(k("router_publish_rows_nox"), (1, 1, 1), e as u32, 0, &[Arg::P(y.ptr), Arg::P(bias.ptr), Arg::P(s.ptr), Arg::P(s.ptr + 256), i(e), i(n), Arg::F(1.5), Arg::P(0), Arg::P(xch.ptr), Arg::I(7), i(t)]).unwrap();
            serial(top, &s2, &x2);
            assert_eq!(diff(&g, &s1, &s2, 128), 0, "router picks / weights, {t} rows, round {round}");
            assert_eq!(xw(&x1), xw(&x2), "router handoff, {t} rows, round {round}");
            let (kr, x3) = (8usize, out(4096));
            let kp = (t * kr).min(32);
            serial(kr, &s2, &x3);
            let (x1, x2) = (out(4096), out(4096));
            g.launch(k("publish_pred_rows"), (1, 1, 1), 32, 0, &[Arg::P(s2.ptr), i(t), i(kr), i(kp), Arg::P(x2.ptr), Arg::I(9)]).unwrap();
            g.launch(k("lookahead_pub_rows"), (1, 1, 1), e as u32, 0, &[Arg::P(y.ptr), Arg::P(0), Arg::P(bias.ptr), i(e), i(kr), i(kp), Arg::P(0), Arg::P(x1.ptr), Arg::I(9), i(t)]).unwrap();
            assert_eq!(xw(&x1), xw(&x2), "lookahead, {t} rows, round {round}");
        }
    }
}

/// the layer tails over a cluster (the join waits for the flags itself) against the one-block kernels, a row at a time
#[test]
#[ignore]
fn clustered_tails_match() {
    let g = Gpu::new(0).unwrap();
    let mut r = Rng(0x101a_5678_9abc_def1);
    let k = |n: &str| g.kernel(n).unwrap();
    let (d, eps) = (D as i32, 1e-6f32);
    for round in 0..600 {
        let h0 = r.bf16(T * 4 * D, 6.0);
        let (h1, h2) = (g.upload(&h0).unwrap(), g.upload(&h0).unwrap());
        let (a, out0, mixes, w, v) = (g.upload(&r.vec(T * D, 2.0)).unwrap(), g.upload(&r.vec(T * D, 2.0)).unwrap(), g.upload(&r.vec(T * 24, 1.0)).unwrap(), g.upload(&r.vec(D, 1.5)).unwrap(), g.upload(&ablation(&mut r, round)).unwrap());
        let v = if round % 4 == 0 { 0 } else { v.ptr };
        let out = || g.alloc_zeroed(T * D * 4).unwrap();
        let (x1, x2, hx1, hx2) = (out(), out(), out(), out());
        for t in 0..T {
            let at = (t * D * 4) as u64;
            g.launch(k("ablate_post_pre_norm"), (1, 1, 1), 1024, 0, &[Arg::P(h2.ptr + 4 * at), Arg::P(a.ptr + at), Arg::P(v), Arg::P(mixes.ptr + (t * 96) as u64), Arg::P(w.ptr), Arg::P(x2.ptr + at), Arg::P(hx2.ptr + at), Arg::I(d), Arg::F(eps)]).unwrap();
        }
        g.launch_cluster(k("ablate_tail_cl"), (8 * T as u32, 1, 1), 128, 0, &[Arg::P(h1.ptr), Arg::P(a.ptr), Arg::P(v), Arg::P(mixes.ptr), Arg::P(w.ptr), Arg::P(x1.ptr), Arg::P(hx1.ptr), Arg::I(d), Arg::F(eps)], 8).unwrap();
        assert_eq!((diff(&g, &h1, &h2, T * 4 * D), diff(&g, &x1, &x2, T * D), diff(&g, &hx1, &hx2, T * D)), (0, 0, 0), "attention tail, round {round}: streams, input, handoff");
        // the flags are up; the CPU's and GPU1's sums at 1024 + 32 D and 1024 + 64 D bytes
        let mut x = r.vec(256 + 24 * D + T * D, 2.0);
        (x[16], x[32]) = (f32::from_bits(9), f32::from_bits(9));
        let xch = g.upload(&x).unwrap();
        for t in 0..T {
            let at = (t * D * 4) as u64;
            g.launch(k("combine_post_pre_norm"), (1, 1, 1), 1024, 0, &[Arg::P(a.ptr + at), Arg::P(out0.ptr + at), Arg::P(xch.ptr + at), Arg::I(d), Arg::I(1), Arg::I(1), Arg::P(h2.ptr + 4 * at), Arg::P(mixes.ptr + (t * 96) as u64), Arg::P(w.ptr), Arg::P(x2.ptr + at), Arg::F(eps), Arg::I(1)]).unwrap();
        }
        g.launch_cluster(k("combine_tail_cl"), (8 * T as u32, 1, 1), 128, 0, &[Arg::P(a.ptr), Arg::P(out0.ptr), Arg::P(xch.ptr), Arg::I(d), Arg::I(1), Arg::P(h1.ptr), Arg::P(mixes.ptr), Arg::P(w.ptr), Arg::P(x1.ptr), Arg::F(eps), Arg::I(1), Arg::I(1), Arg::I(9)], 8).unwrap();
        assert_eq!((diff(&g, &h1, &h2, T * 4 * D), diff(&g, &x1, &x2, T * D)), (0, 0), "join, round {round}: streams, input");
    }
}
