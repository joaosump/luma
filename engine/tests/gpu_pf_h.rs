#![cfg(feature = "cuda")]
//! LUMA_PF_H_BF16 exactness: every prefill kernel over bf16 hc streams (`*_hb`) against its f32 form, on streams that hold
//! bf16 values as prefill's do: the same outputs and the same streams, bit for bit.
use luma::gpu::*;

const D: usize = 5120;
const HC: usize = 4;

struct Rng(u64);
impl Rng {
    fn f(&mut self, scale: f32) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        // magnitudes over ~2^-12 .. 1 times scale, both signs
        let e = (self.0 >> 8) % 12;
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * scale * 0.5f32.powi(e as i32)
    }
    fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.f(scale)).collect()
    }
}
fn bits(v: Vec<f32>) -> Vec<u32> {
    v.into_iter().map(f32::to_bits).collect()
}
/// the streams in both forms; the values are bf16's
fn streams(g: &Gpu, r: &mut Rng, rows: usize) -> (Buf, Buf) {
    let b: Vec<half::bf16> = r.vec(rows * HC * D, 6.0).into_iter().map(half::bf16::from_f32).collect();
    (g.upload(&b.iter().map(|v| v.to_f32()).collect::<Vec<f32>>()).unwrap(), g.upload(&b.iter().map(|v| v.to_bits()).collect::<Vec<u16>>()).unwrap())
}
fn same_streams(g: &Gpu, f: &Buf, h: &Buf, n: usize, what: &str) {
    let f: Vec<f32> = g.download(f.ptr, n).unwrap();
    let h: Vec<u16> = g.download(h.ptr, n).unwrap();
    let bad = f.iter().zip(&h).filter(|(f, h)| f.to_bits() != half::bf16::from_bits(**h).to_f32().to_bits()).count();
    assert_eq!(bad, 0, "{what}: {bad} of {n} stream values differ");
}

/// the kernels' times in both forms over a pass of 2,048 rows in a 24K-row chunk (cold L2 for h)
#[test]
#[ignore]
fn bf16_streams_timing() {
    let g = Gpu::new(0).unwrap();
    let mut r = Rng(0x1234_5678_9abc_def1);
    let k = |n: &str| g.kernel(n).unwrap();
    let (n, passes) = (2048usize, 12usize);
    let rows = n * passes;
    let (hf, hb) = streams(&g, &mut r, 64);
    let (h4, h2) = (g.alloc(rows * HC * D * 4).unwrap(), g.alloc(rows * HC * D * 2).unwrap());
    for i in 0..rows / 64 {
        g.dtod(h4.ptr + (i * 64 * HC * D * 4) as u64, hf.ptr, 64 * HC * D * 4).unwrap();
        g.dtod(h2.ptr + (i * 64 * HC * D * 2) as u64, hb.ptr, 64 * HC * D * 2).unwrap();
    }
    let mixes = g.alloc_zeroed(rows * 24 * 4).unwrap();
    let w = g.upload(&r.vec(D, 1.5)).unwrap();
    let fnw = g.upload(&r.vec(24 * HC * D, 0.05)).unwrap();
    let (a, g1, x) = (g.alloc_zeroed(rows * D * 4).unwrap(), g.alloc_zeroed(n * D * 4).unwrap(), g.alloc(rows * D * 4).unwrap());
    let (t, d, eps) = (n as u32, D as i32, 1e-6f32);
    let run = |name: &str, h: &Buf, e: usize| -> f64 {
        let kn = k(name);
        let base = name.trim_end_matches("_hb").trim_end_matches("_xb");
        let pass = |p: usize| {
            let (hp, ap, xp, mp) = (h.ptr + (p * n * HC * D * e) as u64, a.ptr + (p * n * D * 4) as u64, x.ptr + (p * n * D * 4) as u64, mixes.ptr + (p * n * 96) as u64);
            match base {
                "hc_dots_t12m12" => g.launch(kn, (2, t.div_ceil(12), 1), 256, 0, &[Arg::P(fnw.ptr), Arg::P(hp), Arg::P(x.ptr), Arg::I((HC * D) as i32), Arg::F(eps), Arg::I(n as i32)]),
                "hc_pre_rms_rows" => g.launch(kn, (t, 1, 1), 1024, 0, &[Arg::P(hp), Arg::P(mp), Arg::P(w.ptr), Arg::P(xp), Arg::I(d), Arg::F(eps)]),
                "attn_tail_fused" => g.launch(kn, (t, 1, 1), 1024, 0, &[Arg::P(hp), Arg::P(ap), Arg::P(mp), Arg::P(w.ptr), Arg::P(w.ptr), Arg::P(xp), Arg::I(d), Arg::F(eps)]),
                _ => g.launch(kn, (t, 1, 1), 256, 0, &[Arg::P(hp), Arg::P(ap), Arg::P(g1.ptr), Arg::P(mp), Arg::I(d), Arg::I(1)]),
            }
            .unwrap()
        };
        (0..passes).for_each(pass);
        g.sync().unwrap();
        let s = std::time::Instant::now();
        for _ in 0..20 {
            (0..passes).for_each(pass);
        }
        g.sync().unwrap();
        s.elapsed().as_secs_f64() * 1e6 / (20 * passes) as f64
    };
    for (f, b) in [("hc_dots_t12m12", "hc_dots_t12m12_hb"), ("hc_pre_rms_rows", "hc_pre_rms_rows_hb"), ("attn_tail_fused", "attn_tail_fused_hb"), ("attn_tail_fused", "attn_tail_fused_xb"), ("moe_tail_fused_bf16", "moe_tail_fused_bf16_hb")] {
        eprintln!("{b}: f32 {:.1} us, bf16 {:.1} us a pass", run(f, &h4, 4), run(b, &h2, 2));
    }
}

#[test]
fn bf16_streams_match_f32() {
    let g = Gpu::new(0).unwrap();
    let mut r = Rng(0x9e37_79b9_7f4a_7c15);
    let k = |n: &str| g.kernel(n).unwrap();
    for rows in [1usize, 5, 12, 13, 257] {
        let n = rows * HC * D;
        let mixes = g.upload(&r.vec(rows * 24, 1.0)).unwrap();
        let w = g.upload(&r.vec(D, 1.5)).unwrap();
        let v = g.upload(&r.vec(D, 0.02)).unwrap();
        let a = g.upload(&r.vec(rows * D, 2.0)).unwrap();
        let g1v = r.vec(rows * D, 2.0);
        let g1f = g.upload(&g1v).unwrap();
        let g1b = g.upload(&g1v.iter().map(|&x| half::bf16::from_f32(x).to_bits()).collect::<Vec<u16>>()).unwrap();
        let t = rows as u32;
        // one kernel in both forms, on fresh streams; `out`: its other output (floats)
        let run = |r: &mut Rng, f32_k: &str, hb_k: &str, grid: (u32, u32, u32), block: u32, out: usize, args: &dyn Fn(u64, u64) -> Vec<Arg>| {
            let (hf, hb) = streams(&g, r, rows);
            let (of, ob) = (g.alloc(out.max(1) * 4).unwrap(), g.alloc(out.max(1) * 4).unwrap());
            g.memset(of.ptr, out * 4).unwrap();
            g.memset(ob.ptr, out * 4).unwrap();
            g.launch(k(f32_k), grid, block, 0, &args(hf.ptr, of.ptr)).unwrap();
            g.launch(k(hb_k), grid, block, 0, &args(hb.ptr, ob.ptr)).unwrap();
            if out > 0 {
                let (x, y) = (bits(g.download(of.ptr, out).unwrap()), bits(g.download(ob.ptr, out).unwrap()));
                let bad = x.iter().zip(&y).filter(|(x, y)| x != y).count();
                assert_eq!(bad, 0, "{hb_k}, {rows} rows: {bad} of {out} outputs differ");
                assert!(x.iter().any(|&b| b != 0), "{hb_k}: nothing written");
            }
            same_streams(&g, &hf, &hb, n, hb_k);
        };
        let eps = 1e-6f32;
        let fnw = g.upload(&r.vec(24 * HC * D, 0.05)).unwrap();
        run(&mut r, "hc_dots_t12m12", "hc_dots_t12m12_hb", (2, t.div_ceil(12), 1), 256, rows * 24, &|h, o| {
            vec![Arg::P(fnw.ptr), Arg::P(h), Arg::P(o), Arg::I((HC * D) as i32), Arg::F(eps), Arg::I(rows as i32)]
        });
        run(&mut r, "hc_pre", "hc_pre_hb", (t, 1, 1), 256, rows * D, &|h, o| vec![Arg::P(h), Arg::P(mixes.ptr), Arg::I(0), Arg::P(o), Arg::I(D as i32)]);
        run(&mut r, "hc_pre_rms_rows", "hc_pre_rms_rows_hb", (t, 1, 1), 1024, rows * D, &|h, o| {
            vec![Arg::P(h), Arg::P(mixes.ptr), Arg::P(w.ptr), Arg::P(o), Arg::I(D as i32), Arg::F(eps)]
        });
        run(&mut r, "hc_post", "hc_post_hb", (t, 1, 1), 256, 0, &|h, _| vec![Arg::P(h), Arg::P(a.ptr), Arg::P(mixes.ptr), Arg::I(D as i32)]);
        for abl in [0u64, v.ptr] {
            run(&mut r, "attn_tail_fused", "attn_tail_fused_hb", (t, 1, 1), 1024, rows * D, &|h, o| {
                vec![Arg::P(h), Arg::P(a.ptr), Arg::P(mixes.ptr), Arg::P(abl), Arg::P(w.ptr), Arg::P(o), Arg::I(D as i32), Arg::F(eps)]
            });
        }
        for (f32_k, hb_k, gp) in [("moe_tail_fused", "moe_tail_fused_hb", g1f.ptr), ("moe_tail_fused", "moe_tail_fused_hb", 0), ("moe_tail_fused_bf16", "moe_tail_fused_bf16_hb", g1b.ptr)] {
            for round in [0, 1] {
                run(&mut r, f32_k, hb_k, (t, 1, 1), 256, 0, &|h, _| vec![Arg::P(h), Arg::P(a.ptr), Arg::P(gp), Arg::P(mixes.ptr), Arg::I(D as i32), Arg::I(round)]);
            }
        }
        let kv = r.vec(rows * (HC + 1) * D, 1.0);
        let qk = g.upload(&r.vec(HC * D, 1.0)).unwrap();
        let kvf = g.upload(&kv).unwrap();
        let kvh = g.upload(&kv.iter().map(|&x| half::f16::from_f32(x).to_bits()).collect::<Vec<u16>>()).unwrap();
        for (f32_k, hb_k, p) in [("engram_gate_t", "engram_gate_t_hb", kvf.ptr), ("engram_gate_t_f16", "engram_gate_t_f16_hb", kvh.ptr)] {
            run(&mut r, f32_k, hb_k, (HC as u32, t, 1), 1024, 0, &|h, _| vec![Arg::P(h), Arg::P(p), Arg::P(qk.ptr), Arg::I(D as i32), Arg::F(eps)]);
        }
        // the kernels over a bf16 x: the attention tail's output, and x's readers
        let xv: Vec<half::bf16> = r.vec(rows * D, 3.0).into_iter().map(half::bf16::from_f32).collect();
        let xf = g.upload(&xv.iter().map(|v| v.to_f32()).collect::<Vec<f32>>()).unwrap();
        let xb = g.upload(&xv.iter().map(|v| v.to_bits()).collect::<Vec<u16>>()).unwrap();
        for abl in [0u64, v.ptr] {
            let (hs, h2) = (streams(&g, &mut r, rows).1, g.alloc(n * 2).unwrap());
            g.dtod(h2.ptr, hs.ptr, n * 2).unwrap();
            let (of, ob) = (g.alloc(rows * D * 4).unwrap(), g.alloc(rows * D * 2).unwrap());
            for (name, h, o) in [("attn_tail_fused_hb", hs.ptr, of.ptr), ("attn_tail_fused_xb", h2.ptr, ob.ptr)] {
                g.launch(k(name), (t, 1, 1), 1024, 0, &[Arg::P(h), Arg::P(a.ptr), Arg::P(mixes.ptr), Arg::P(abl), Arg::P(w.ptr), Arg::P(o), Arg::I(D as i32), Arg::F(eps)]).unwrap();
            }
            same_streams(&g, &of, &ob, rows * D, "attn_tail_fused_xb's x");
            let (p, q): (Vec<u16>, Vec<u16>) = (g.download(hs.ptr, n).unwrap(), g.download(h2.ptr, n).unwrap());
            assert!(p == q, "attn_tail_fused_xb: other streams");
        }
        let idx: Vec<i32> = (0..rows as i32).rev().collect();
        let ib = g.upload(&idx).unwrap();
        let suh = g.upload(&r.vec(2 * D, 1.0).iter().map(|&x| half::f16::from_f32(x).to_bits()).collect::<Vec<u16>>()).unwrap();
        let (d256, nv) = ((D as u32).div_ceil(256), rows * D);
        type Args<'a> = &'a dyn Fn(u64, u64) -> Vec<Arg>;
        let cases: [(&str, &str, (u32, u32, u32), u32, usize, Args); 4] = [
            ("to_f16", "to_f16_xb", ((nv as u32).div_ceil(256), 1, 1), 256, nv * 2, &|x, o| vec![Arg::P(x), Arg::P(o), Arg::I(nv as i32)]),
            ("gather_f16", "gather_f16_xb", (d256, t, 1), 256, nv * 2, &|x, o| vec![Arg::P(x), Arg::P(ib.ptr), Arg::P(o), Arg::I(D as i32)]),
            ("gather_rows", "gather_rows_xb", (t, d256, 1), 256, nv * 4, &|x, o| vec![Arg::P(x), Arg::P(ib.ptr), Arg::I(D as i32), Arg::P(o)]),
            ("gather_t16_pre2", "gather_t16_pre2_xb", (((D / 128 * rows) as u32).div_ceil(4), 1, 1), 128, nv * 4, &|x, o| {
                vec![Arg::P(x), Arg::P(ib.ptr), Arg::P(o), Arg::P(o + (nv * 2) as u64), Arg::P(suh.ptr), Arg::P(suh.ptr + (D * 2) as u64), Arg::I(D as i32), Arg::I(rows as i32)]
            }),
        ];
        for (f32_k, xb_k, grid, block, bytes, args) in cases {
            let (of, ob) = (g.alloc(bytes).unwrap(), g.alloc(bytes).unwrap());
            g.launch(k(f32_k), grid, block, 0, &args(xf.ptr, of.ptr)).unwrap();
            g.launch(k(xb_k), grid, block, 0, &args(xb.ptr, ob.ptr)).unwrap();
            let (p, q): (Vec<u16>, Vec<u16>) = (g.download(of.ptr, bytes / 2).unwrap(), g.download(ob.ptr, bytes / 2).unwrap());
            assert!(p == q && p.iter().any(|&b| b != 0), "{xb_k}, {rows} rows: outputs differ");
        }
        // the broadcast of bf16 rows
        let x = g.upload(&r.vec(rows * D, 1.0).into_iter().map(|v| half::bf16::from_f32(v).to_f32()).collect::<Vec<f32>>()).unwrap();
        run(&mut r, "hc_bcast", "hc_bcast_hb", ((D as u32).div_ceil(256), t, 1), 256, 0, &|h, _| vec![Arg::P(x.ptr), Arg::P(h), Arg::I(D as i32), Arg::I(HC as i32)]);
    }
}
