#![cfg(feature = "cuda")]
//! LUMA_DSPARK's kernels (sm120a.cu) against the same arithmetic on the CPU, on random weights: the products of MXFP4 and 2-bit
//! matrices with activations cut into two MXFP4 columns, the attention over the ring, the router and the picks.
use luma::gpu::*;

struct Rng(u64);
impl Rng {
    fn n(&mut self, m: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 20) % m
    }
    /// roughly normal, a tenth of the values far out
    fn f(&mut self) -> f32 {
        let u: f32 = (0..6).map(|_| self.n(1 << 16) as f32 / 65536.0 - 0.5).sum();
        if self.n(10) == 0 { 4.0 * u } else { u }
    }
    fn vec(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| self.f()).collect()
    }
    fn bytes(&mut self, n: usize) -> Vec<u8> {
        (0..n).map(|_| self.n(256) as u8).collect()
    }
}

const E2M1: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

fn ue8m0(b: u8) -> f32 {
    2f32.powi(b as i32 - 127)
}

/// nibbles (the first value low) and a scale per 32 values
fn mxfp4(q: &[u8], s: &[u8]) -> Vec<f32> {
    (0..2 * q.len()).map(|i| (q[i / 2] >> (4 * (i % 2)) & 15, s[i / 32])).map(|(c, s)| E2M1[c as usize & 7] * if c & 8 != 0 { -1.0 } else { 1.0 } * ue8m0(s)).collect()
}

/// a 2-bit matrix's bytes: 64 values in 16 bytes, the pairs and scales of its blocks of 32
fn two_bit(q: &[u8], s: &[u8]) -> Vec<f32> {
    const PAIRS: [[f32; 2]; 4] = [[1.0, 3.0], [1.5, 4.0], [1.0, 4.0], [2.0, 6.0]];
    (0..4 * q.len())
        .map(|i| {
            let (chunk, second, v) = (i / 64, i % 64 / 32, i % 32);
            let nib = q[chunk * 16 + v / 2] >> (4 * (v % 2));
            let (hi, neg) = if second == 0 { (nib & 1, nib >> 3 & 1) } else { (nib >> 1 & 1, nib >> 2 & 1) };
            let b = s[i / 32];
            PAIRS[b as usize >> 6][hi as usize] * if neg == 1 { -1.0 } else { 1.0 } * ue8m0((b & 63) + 64)
        })
        .collect()
}

/// [rows] = W [rows][k] x
fn mv(w: &[f32], x: &[f32]) -> Vec<f32> {
    w.chunks_exact(x.len()).map(|r| r.iter().zip(x).map(|(a, b)| (a * b) as f64).sum::<f64>() as f32).collect()
}

fn near(a: &[f32], b: &[f32], tol: f32, what: &str) {
    assert_eq!(a.len(), b.len(), "{what}");
    let (d, n) = a.iter().zip(b).fold((0f64, 0f64), |(d, n), (a, b)| (d + ((a - b) as f64).powi(2), n + (*b as f64).powi(2)));
    assert!((d / n).sqrt() < tol as f64, "{what}: relative error {}", (d / n).sqrt());
}

fn gpu<const N: usize>(names: [&str; N]) -> Option<(Gpu, [Kernel; N])> {
    let g = Gpu::new(0).unwrap();
    let k: Option<Vec<Kernel>> = names.iter().map(|n| g.kernel_120a(n).unwrap()).collect();
    if k.is_none() {
        eprintln!("GPU 0 is not compute capability 12.0: skipped");
    }
    Some((g, k?.try_into().ok()?))
}

fn i(v: usize) -> Arg {
    Arg::I(v as i32)
}

#[test]
fn products() {
    let Some((g, [slices, gemv, gate_up, glu, down])) = gpu(["ds_slices", "ds_gemv", "ds_gate_up", "ds_glu", "ds_down"]) else { return };
    let mut r = Rng(0x9e37_79b9_7f4a_7c15);
    let (d, inter, t, experts) = (384usize, 256usize, 3usize, 5usize);
    for k in [gemv, gate_up, down] {
        g.set_smem(k, 32 << 10).unwrap();
    }
    let (q, s) = (g.alloc_zeroed(1 << 20).unwrap(), g.alloc_zeroed(1 << 18).unwrap());
    // activations: what the two columns hold is close to them, and every product below is with that
    let x = r.vec(t * d);
    let xb = g.upload(&x).unwrap();
    let cut = |x: &Buf, k: usize| g.launch(slices, ((k as u32).div_ceil(256), t as u32, 1), 256, 0, &[Arg::P(x.ptr), i(k), i(k), Arg::P(q.ptr), Arg::P(s.ptr)]).unwrap();
    let held = |first: usize, n: usize, k: usize| -> Vec<Vec<f32>> {
        let v = mxfp4(&g.download::<u8>(q.ptr + (first * k / 2) as u64, 2 * n * k / 2).unwrap(), &g.download::<u8>(s.ptr + (first * k / 32) as u64, 2 * n * k / 32).unwrap());
        v.chunks_exact(2 * k).map(|c| (0..k).map(|i| c[i] + c[k + i]).collect()).collect()
    };
    cut(&xb, d);
    let xs = held(0, t, d);
    near(&xs.concat(), &x, 0.03, "columns");
    // an MXFP4 matrix, whole and in two groups of rows with inputs of their own
    let (rows, y) = (2 * inter, g.alloc_zeroed(1 << 20).unwrap());
    for (k, of) in [(d, d), (d / 3, d)] {
        let groups = of / k;
        let rows = if groups == 1 { rows } else { 48 * groups };
        let (wq, ws) = (r.bytes(rows * k / 2), (0..rows * k / 32).map(|_| 120 + r.n(8) as u8).collect::<Vec<_>>());
        let w = mxfp4(&wq, &ws);
        let (wq, ws) = (g.upload(&wq).unwrap(), g.upload(&ws).unwrap());
        g.launch(gemv, (rows.div_ceil(16) as u32, 1, 1), 256, (2 * t * (k / 8 + k / 128) * 4) as u32, &[Arg::P(wq.ptr), Arg::P(ws.ptr), Arg::P(q.ptr), Arg::P(s.ptr), Arg::P(y.ptr), i(rows), i(k), i(t), i(of), i(rows + 7)]).unwrap();
        for (j, x) in xs.iter().enumerate() {
            let want: Vec<f32> = (0..groups).flat_map(|h| mv(&w[h * (rows / groups) * k..(h + 1) * (rows / groups) * k], &x[h * k..(h + 1) * k])).collect();
            near(&g.download::<f32>(y.ptr + (j * (rows + 7) * 4) as u64, rows).unwrap(), &want, 1e-5, "MXFP4 product");
        }
    }
    // 2-bit experts: gate and up, SwiGLU, down
    let mut expert = |rows: usize, k: usize| (r.bytes(experts * rows * k / 4), (0..experts * rows * k / 32).map(|_| (r.n(4) << 6 | 54 + r.n(8)) as u8).collect::<Vec<u8>>());
    let ((gq, gs), (dq, ds)) = (expert(2 * inter, d), expert(d, inter));
    let (gw, dw) = (two_bit(&gq, &gs), two_bit(&dq, &ds));
    let (gq, gs, dq, ds) = (g.upload(&gq).unwrap(), g.upload(&gs).unwrap(), g.upload(&dq).unwrap(), g.upload(&ds).unwrap());
    let (sel, wts, lim) = ([4i32, 0, 2, 1, 4, 3, 3, 2, 0], r.vec(9), 1.5f32);
    let (selb, wtsb) = (g.upload(&sel).unwrap(), g.upload(&wts).unwrap());
    let gu = g.upload(&r.vec(t * 4 * rows)).unwrap(); // (the fourth of a token is the shared expert's, made elsewhere)
    let shared: Vec<f32> = g.download(gu.ptr, t * 4 * rows).unwrap();
    g.launch(gate_up, (rows.div_ceil(16) as u32, t as u32, 3), 256, (2 * (d / 8 + d / 128) * 4) as u32, &[Arg::P(gq.ptr), Arg::P(gs.ptr), Arg::P(selb.ptr), Arg::P(q.ptr), Arg::P(s.ptr), Arg::P(gu.ptr), i(rows), i(d)]).unwrap();
    let raw: Vec<f32> = g.download(gu.ptr, t * 4 * rows).unwrap();
    g.launch(glu, ((inter as u32).div_ceil(256), t as u32, 4), 256, 0, &[Arg::P(gu.ptr), Arg::P(wtsb.ptr), Arg::P(q.ptr), Arg::P(s.ptr), i(inter), Arg::F(lim), i(t)]).unwrap();
    let hs = held(0, 4 * t, inter);
    let y0 = r.vec(t * d);
    g.htod_sync(y.ptr, &y0).unwrap();
    g.launch(down, (d.div_ceil(16) as u32, t as u32, 1), 256, (6 * (inter / 8 + inter / 128) * 4) as u32, &[Arg::P(dq.ptr), Arg::P(ds.ptr), Arg::P(selb.ptr), Arg::P(q.ptr), Arg::P(s.ptr), Arg::P(y.ptr), i(d), i(inter)]).unwrap();
    let got: Vec<f32> = g.download(y.ptr, t * d).unwrap();
    for (j, x) in xs.iter().enumerate() {
        let mut want = y0[j * d..(j + 1) * d].to_vec();
        for p in 0..4 {
            let at = (j * 4 + p) * rows;
            let g1 = if p < 3 {
                let e = sel[j * 3 + p] as usize;
                let v = mv(&gw[e * rows * d..(e + 1) * rows * d], x);
                near(&raw[at..at + rows], &v, 1e-5, "2-bit gate and up");
                v
            } else {
                shared[at..at + rows].to_vec()
            };
            let h: Vec<f32> = (0..inter).map(|i| (g1[i].min(lim), g1[inter + i].clamp(-lim, lim))).map(|(g, u)| g / (1.0 + (-g).exp()) * u * if p < 3 { wts[j * 3 + p] } else { 1.0 }).collect();
            let cols = &hs[if p < 3 { j * 3 + p } else { 3 * t + j }];
            near(cols, &h, 0.03, "SwiGLU");
            if p < 3 {
                let e = sel[j * 3 + p] as usize;
                want.iter_mut().zip(mv(&dw[e * d * inter..(e + 1) * d * inter], cols)).for_each(|(w, v)| *w += v);
            }
        }
        near(&got[j * d..(j + 1) * d], &want, 1e-5, "2-bit down");
    }
}

#[test]
fn attention() {
    let Some((g, [kv, attn])) = gpu(["ds_kv", "ds_attn"]) else { return };
    const HD: usize = 512;
    const HEADS: usize = 64;
    const RING: usize = 256;
    let mut r = Rng(0x1234_5678_9abc_def1);
    let rope = |v: &mut [f32], pos: usize, dir: f32| {
        for j in 0..32 {
            let (s, c) = (pos as f32 * 10000f32.powf(-(j as f32) / 32.0)).sin_cos();
            let (a, b) = (v[448 + 2 * j], v[449 + 2 * j]);
            (v[448 + 2 * j], v[449 + 2 * j]) = (a * c - b * s * dir, b * c + a * s * dir);
        }
    };
    // before and after the ring turns, a window still growing and a full one
    for (base, ctx, t) in [(0usize, 5usize, 3usize), (170, 128, 3), (1000, 100, 4)] {
        let pos = base + ctx;
        let (x, w) = (r.vec((ctx + t) * HD), r.vec(HD));
        let ring = g.alloc_zeroed(RING * HD * 2).unwrap();
        let (xb, wb) = (g.upload(&x).unwrap(), g.upload(&w).unwrap());
        g.launch(kv, ((ctx + t) as u32, 1, 1), HD as u32, 0, &[Arg::P(xb.ptr), i(HD), Arg::P(wb.ptr), Arg::P(ring.ptr), i(RING), i(base), Arg::F(1e-20)]).unwrap();
        let mut keys = vec![];
        for (n, x) in x.chunks_exact(HD).enumerate() {
            let s = (x.iter().map(|v| v * v).sum::<f32>() / HD as f32).sqrt().recip();
            let mut v: Vec<f32> = x.iter().zip(&w).map(|(x, w)| x * s * w).collect();
            rope(&mut v, base + n, 1.0);
            let got: Vec<f32> = g.download::<u16>(ring.ptr + ((base + n) % RING * HD * 2) as u64, HD).unwrap().iter().map(|&b| half::bf16::from_bits(b).to_f32()).collect();
            near(&got, &v, 0.05, "keys");
            keys.push(got);
        }
        let (q, sinks) = (r.vec(t * HEADS * HD), r.vec(HEADS));
        let (qb, sb) = (g.upload(&q).unwrap(), g.upload(&sinks).unwrap());
        let (oq, os) = (g.alloc_zeroed(2 * t * HEADS * HD / 2).unwrap(), g.alloc_zeroed(2 * t * HEADS * HD / 32).unwrap());
        g.launch(attn, (t as u32, HEADS as u32, 1), HD as u32, 0, &[Arg::P(qb.ptr), Arg::P(ring.ptr), Arg::P(sb.ptr), Arg::P(oq.ptr), Arg::P(os.ptr), i(RING), i(pos), i(base), i(t)]).unwrap();
        let o = mxfp4(&g.download::<u8>(oq.ptr, t * HEADS * HD).unwrap(), &g.download::<u8>(os.ptr, 2 * t * HEADS * HD / 32).unwrap());
        for j in 0..t {
            let cols = &o[2 * j * HEADS * HD..2 * (j + 1) * HEADS * HD];
            for h in 0..HEADS {
                let mut q = q[(j * HEADS + h) * HD..(j * HEADS + h + 1) * HD].to_vec();
                rope(&mut q, pos + j, 1.0);
                let sc: Vec<f32> = keys.iter().map(|k| k.iter().zip(&q).map(|(a, b)| a * b).sum::<f32>() / (HD as f32).sqrt()).collect();
                let m = sc.iter().cloned().fold(sinks[h], f32::max);
                let z = sc.iter().map(|s| (s - m).exp()).sum::<f32>() + (sinks[h] - m).exp();
                let mut want = vec![0f32; HD];
                for (s, k) in sc.iter().zip(&keys) {
                    want.iter_mut().zip(k).for_each(|(w, k)| *w += (s - m).exp() / z * k);
                }
                rope(&mut want, pos + j, -1.0);
                let got: Vec<f32> = (0..HD).map(|i| cols[h * HD + i] + cols[HEADS * HD + h * HD + i]).collect();
                near(&got, &want, 0.04, "attention");
            }
        }
    }
}

#[test]
fn router_and_picks() {
    let Some((g, [gate, route, blocks, pick, below])) = gpu(["ds_gate", "ds_route", "ds_pick_blocks", "ds_pick", "ds_below"]) else { return };
    let mut r = Rng(0xfeed_beef_cafe_f00d);
    let bf = |v: &[f32]| -> Vec<half::bf16> { v.iter().map(|&x| half::bf16::from_f32(x)).collect() };
    let (e, d, t, scale) = (128usize, 5120usize, 3usize, 1.5f32);
    let (w, x, bias) = (bf(&r.vec(e * d)), r.vec(t * d), r.vec(e));
    // 20 experts kept, their matrices in another order
    let mut slot = vec![-1i32; e];
    (0..20).for_each(|s| slot[(s * 37 + 5) % e] = 19 - s as i32);
    let (wb, xb, bb, sb) = (g.upload(&w).unwrap(), g.upload(&x).unwrap(), g.upload(&bias).unwrap(), g.upload(&slot).unwrap());
    let (l, sel, wts, count) = (g.alloc_zeroed(t * e * 4).unwrap(), g.alloc_zeroed(36).unwrap(), g.alloc_zeroed(36).unwrap(), g.alloc_zeroed(e * 4).unwrap());
    g.launch(gate, (e as u32, t as u32, 1), 256, 0, &[Arg::P(wb.ptr), Arg::P(xb.ptr), Arg::P(l.ptr), i(e), i(d)]).unwrap();
    g.launch(route, (t as u32, 1, 1), 128, 0, &[Arg::P(l.ptr), Arg::P(bb.ptr), Arg::P(sb.ptr), Arg::P(sel.ptr), Arg::P(wts.ptr), Arg::P(count.ptr), i(e), Arg::F(scale)]).unwrap();
    let (logits, sel, wts) = (g.download::<f32>(l.ptr, t * e).unwrap(), g.download::<i32>(sel.ptr, 9).unwrap(), g.download::<f32>(wts.ptr, 9).unwrap());
    let w: Vec<f32> = w.iter().map(|x| x.to_f32()).collect();
    let mut counts = vec![0u32; e];
    for j in 0..t {
        let l = mv(&w, &x[j * d..(j + 1) * d]);
        near(&logits[j * e..(j + 1) * e], &l, 1e-5, "router");
        let sc: Vec<f32> = logits[j * e..(j + 1) * e].iter().map(|&v| ((-v.abs()).exp().ln_1p() + v.max(0.0)).sqrt()).collect();
        let mut order: Vec<usize> = (0..e).collect();
        order.sort_by(|&a, &b| (sc[b] + bias[b]).total_cmp(&(sc[a] + bias[a])));
        order[..3].iter().for_each(|&x| counts[x] += 1);
        let kept: Vec<usize> = order.into_iter().filter(|&x| slot[x] >= 0).take(3).collect();
        assert_eq!(sel[j * 3..j * 3 + 3], kept.iter().map(|&x| slot[x]).collect::<Vec<_>>()[..]);
        let sum: f32 = kept.iter().map(|&x| sc[x]).sum();
        near(&wts[j * 3..j * 3 + 3], &kept.iter().map(|&x| sc[x] * scale / sum).collect::<Vec<_>>(), 1e-5, "weights");
    }
    assert_eq!(g.download::<u32>(count.ptr, e).unwrap(), counts);

    // the best of a draft vocabulary, given the token before it; a last block that is not full, and equal values
    let host = HostBuf::new(64).unwrap();
    for v in [64usize, 1000, 32768] {
        let (mh, me, prev) = (bf(&r.vec(v * 256)), bf(&r.vec(7 * 256)), 4i32);
        let ids: Vec<i32> = (0..v as i32).map(|x| 3 * x + 1).collect();
        let mut logits = r.vec(v);
        let bias = mv(&mh.iter().map(|x| x.to_f32()).collect::<Vec<_>>(), &me[4 * 256..5 * 256].iter().map(|x| x.to_f32()).collect::<Vec<_>>());
        for top in [0usize, v / 2, v - 1] {
            // the best by a little
            logits[top] = logits.iter().zip(&bias).map(|(a, b)| a + b).fold(f32::MIN, f32::max) + 1.0 - bias[top];
            let all: Vec<f32> = logits.iter().zip(&bias).map(|(a, b)| a + b).collect();
            let (mb, eb, ib, lb, pb) = (g.upload(&mh).unwrap(), g.upload(&me).unwrap(), g.upload(&ids).unwrap(), g.upload(&logits).unwrap(), g.upload(&[prev]).unwrap());
            let n = v.div_ceil(64);
            let (part, val, sums) = (g.alloc_zeroed(n * 16).unwrap(), g.alloc_zeroed(v * 4).unwrap(), g.alloc_zeroed(16 * 4).unwrap());
            g.launch(blocks, (n as u32, 1, 1), 256, 0, &[Arg::P(lb.ptr), Arg::P(mb.ptr), Arg::P(eb.ptr), Arg::P(pb.ptr), Arg::P(part.ptr), i(v), Arg::P(val.ptr)]).unwrap();
            g.launch(pick, (1, 1, 1), 1024, 0, &[Arg::P(part.ptr), Arg::P(ib.ptr), i(n), Arg::P(pb.ptr), Arg::P(host.dev_ptr(&g).unwrap())]).unwrap();
            g.launch(below, (8, 1, 1), 1024, 0, &[Arg::P(val.ptr), Arg::P(ib.ptr), Arg::P(pb.ptr), i(v), Arg::P(sums.ptr)]).unwrap();
            g.sync().unwrap();
            let best = (0..v).max_by(|&a, &b| all[a].total_cmp(&all[b])).unwrap();
            let p = 1.0 / all.iter().map(|x| ((x - all[best]) as f64).exp()).sum::<f64>();
            assert_eq!((best, g.download::<i32>(pb.ptr, 1).unwrap()[0], host.as_slice::<i32>()[0]), (top, top as i32, ids[top]));
            assert!((host.as_slice::<f32>()[1] as f64 - p).abs() < 1e-4, "{} {p}", host.as_slice::<f32>()[1]);
            // every value kept; the lower ids' and the squares' sums around the token picked
            near(&g.download::<f32>(val.ptr, v).unwrap(), &all, 1e-4, "values");
            let part = g.download::<f32>(sums.ptr, 16).unwrap();
            let share = |x: f32| ((x - all[best]) as f64).exp();
            let (l, q) = (all[..best].iter().map(|&x| share(x)).sum::<f64>(), all.iter().map(|&x| share(x).powi(2)).sum::<f64>());
            for (k, want) in [l, q].into_iter().enumerate() {
                let got: f64 = (0..8).map(|b| part[2 * b + k] as f64).sum();
                assert!((got - want).abs() <= 1e-3 * want.max(1e-3), "sum {k}: {got} {want}");
            }
            logits[top] = 0.0;
        }
    }
}
