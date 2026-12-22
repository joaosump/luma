#![cfg(feature = "cuda")]
//! LUMA_PF_M1_I8: an EXL3 expert's prefill passes on the int8 tensor cores (kernels/pf_m1_i8.cuh) against the f32 reference,
//! next to the f16 passes; their times (ignored test).
use luma::experts::repack;
use luma::gguf::GType;
use luma::gpu::*;
use luma::t16;

const D: usize = 5120;
const I: usize = 2304;
const LIM: f32 = 10.0;

fn rng(s: &mut u64) -> u64 {
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    *s >> 8
}
fn uniform(s: &mut u64) -> f32 {
    (rng(s) % 20001) as f32 / 10000.0 - 1.0
}
/// a random matrix whose outputs are about as large as its inputs
fn random_matrix(ty: GType, k: usize, n: usize, s: &mut u64) -> Vec<u8> {
    let tb = t16::trellis_bytes(t16::k2(ty).unwrap(), k, n);
    let mut v: Vec<u8> = (0..t16::matrix_bytes(ty, k, n)).map(|_| rng(s) as u8).collect();
    for (i, c) in v[tb..].chunks_exact_mut(2).enumerate() {
        // suh about 1, svh about 1 / sqrt(k)
        let a = (0.6 + 0.8 * (rng(s) % 1000) as f32 / 1000.0) * if i < k { 1.0 } else { (k as f32).powf(-0.5) };
        c.copy_from_slice(&half::f16::from_f32(if rng(s) % 2 == 0 { a } else { -a }).to_le_bytes());
    }
    v
}
fn bf16(x: f32) -> f32 {
    half::bf16::from_f32(x).to_f32()
}
fn rel_rms(got: &[f32], want: &[f32]) -> f64 {
    let e: f64 = got.iter().zip(want).map(|(a, b)| ((a - b) as f64).powi(2)).sum();
    (e / want.iter().map(|&b| (b as f64).powi(2)).sum::<f64>()).sqrt()
}

struct Expert {
    ty: GType,
    raw: [Vec<u8>; 3],
    dev: [Buf; 3],
}
struct Bench {
    g: Gpu,
    act: Buf,
    gg: Buf,
    gu: Buf,
    h: Buf,
    go: Buf,
    w: Buf,
    sub: usize,
}
impl Bench {
    fn new(sub: usize) -> Bench {
        let g = Gpu::new(0).unwrap();
        let a = |n: usize| g.alloc_zeroed(n).unwrap();
        let (act, gg, gu, h, go, w) = (a(4 * sub * D), a(sub * I * 4), a(sub * I * 4), a(sub * I * 2), a(sub * D * 4), a(3 * I * D * 2));
        Bench { act, gg, gu, h, go, w, sub, g }
    }
    fn expert(&self, ty: GType, s: &mut u64) -> Expert {
        let raw = [random_matrix(ty, D, I, s), random_matrix(ty, D, I, s), random_matrix(ty, I, D, s)];
        let dev = [0, 1, 2].map(|i| {
            let (st, d) = (self.g.alloc(raw[i].len()).unwrap(), self.g.alloc(raw[i].len()).unwrap());
            self.g.htod_sync(st.ptr, &raw[i]).unwrap();
            let (k, n) = if i < 2 { (D, I) } else { (I, D) };
            repack(&self.g, ty, st.ptr, d.ptr, n, k).unwrap();
            self.g.sync().unwrap();
            d
        });
        Expert { ty, raw, dev }
    }
    fn dequant(&self, e: &Expert, i8: bool) {
        let k2 = Arg::I(t16::k2(e.ty).unwrap() as i32);
        let msz = (I * D * 2) as u64;
        let blocks = 2 * D.div_ceil(512) * (I / 16) + I.div_ceil(512) * (D / 16);
        let p = |b: u64| Arg::P(b);
        let k = self.g.kernel(if i8 { "dequant_m1_i8_3" } else { "dequant_m1_f16_3" }).unwrap();
        self.g.launch(k, (blocks as u32, 1, 1), 512, 0, &[k2, k2, p(e.dev[0].ptr), p(e.dev[1].ptr), p(e.dev[2].ptr), p(self.w.ptr), p(self.w.ptr + msz), p(self.w.ptr + 2 * msz), Arg::I(D as i32), Arg::I(I as i32), Arg::I(1)]).unwrap();
    }
    /// the engine's passes over `ns` rows of x (f32), as gpumodel/prefill.rs launches them
    fn pass(&self, e: &Expert, i8: bool, x: &Buf, rows: &Buf, wts: &Buf, out: &Buf, ns: usize) {
        let (g, sub, msz) = (&self.g, self.sub, (I * D * 2) as u64);
        let k = |n: &str| g.kernel(n).unwrap();
        let p = |b: u64| Arg::P(b);
        let k2 = t16::k2(e.ty).unwrap();
        let (tbg, tbd) = (t16::trellis_bytes(k2, D, I) as u64, t16::trellis_bytes(k2, I, D) as u64);
        let [gp, up, dp] = [0, 1, 2].map(|i| e.dev[i].ptr);
        let (xg, xu) = (self.act.ptr, self.act.ptr + (sub * D * 2) as u64);
        let wgrid = |c: usize| (((c / 128 * ns) as u32).div_ceil(4), 1, 1);
        let (sgv, suv, svd) = (gp + tbg + 2 * D as u64, up + tbg + 2 * D as u64, dp + tbd + 2 * I as u64);
        let (d, inter, n) = (Arg::I(D as i32), Arg::I(I as i32), Arg::I(ns as i32));
        if i8 {
            let (sg, su, sh) = (xg + (sub * D) as u64, xu + (sub * D) as u64, self.h.ptr + (sub * I) as u64);
            let n4 = ns.next_multiple_of(4);
            g.launch(k("gather_t16_pre2_i8"), (ns as u32, 1, 1), 640, 0, &[p(x.ptr), p(rows.ptr), p(xg), p(xu), p(gp + tbg), p(up + tbg), p(sg), p(su), d]).unwrap();
            g.gemm_i8(xg, self.w.ptr, self.gg.ptr, n4, D, I, I).unwrap();
            g.gemm_i8(xu, self.w.ptr + msz, self.gu.ptr, n4, D, I, I).unwrap();
            g.launch(k("t16_post_gu_pre_i8"), (ns as u32, 1, 1), 576, 0, &[p(self.gg.ptr), p(self.gu.ptr), p(sg), p(su), p(sgv), p(suv), p(dp + tbd), p(wts.ptr), p(self.h.ptr), p(sh), inter, Arg::F(LIM)]).unwrap();
            g.gemm_i8(self.h.ptr, self.w.ptr + 2 * msz, self.go.ptr, n4, I, D, D).unwrap();
            g.launch(k("t16_post_scatter_add_i8"), wgrid(D), 128, 0, &[p(self.go.ptr), p(sh), p(svd), p(rows.ptr), p(out.ptr), d, n]).unwrap();
        } else {
            g.launch(k("gather_t16_pre2"), wgrid(D), 128, 0, &[p(x.ptr), p(rows.ptr), p(xg), p(xu), p(gp + tbg), p(up + tbg), d, n]).unwrap();
            g.gemm_f16h_c16(xg, self.w.ptr, self.gg.ptr, ns, D, I, I).unwrap();
            g.gemm_f16h_c16(xu, self.w.ptr + msz, self.gu.ptr, ns, D, I, I).unwrap();
            g.launch(k("t16_post_gu_pre_f16"), wgrid(I), 128, 0, &[p(self.gg.ptr), p(self.gu.ptr), p(sgv), p(suv), p(dp + tbd), p(wts.ptr), p(self.h.ptr), inter, n, Arg::F(LIM)]).unwrap();
            g.gemm_f16h_c16(self.h.ptr, self.w.ptr + 2 * msz, self.go.ptr, ns, I, D, D).unwrap();
            g.launch(k("t16_post_scatter_add_f16"), wgrid(D), 128, 0, &[p(self.go.ptr), p(svd), p(rows.ptr), p(out.ptr), d, n]).unwrap();
        }
    }
}

#[test]
fn int8_expert_matches_reference() {
    let b = Bench::new(64);
    let mut s = 0x0e13_0000_5eed_0042u64;
    // rows: not a multiple of 4 (the int8 products run on padded rows), one row, whole
    for (ty, ns) in [(GType::Exl3M1K15, 7usize), (GType::Exl3M1K2, 1), (GType::Exl3M1K25, 12), (GType::Exl3M1K15, 64)] {
        let e = b.expert(ty, &mut s);
        let nx = ns + 5;
        // one row of zeros and one with a large value: scales 0 and wide
        let mut x: Vec<f32> = (0..nx * D).map(|_| bf16(uniform(&mut s))).collect();
        x[..D].fill(0.0);
        x[2 * D - 7] = 40.0;
        let rows: Vec<i32> = (0..ns as i32).map(|i| (i * 5) % nx as i32).collect();
        let wts: Vec<f32> = (0..ns).map(|_| 0.1 + (uniform(&mut s) + 1.0) * 0.4).collect();
        let out0: Vec<f32> = (0..nx * D).map(|_| uniform(&mut s) * 0.01).collect();
        let mut want = vec![0f32; nx * D];
        for (i, &r) in rows.iter().enumerate() {
            let xr = &x[r as usize * D..][..D];
            let (gv, uv) = (t16::forward(&e.raw[0], ty, D, I, xr), t16::forward(&e.raw[1], ty, D, I, xr));
            let h: Vec<f32> = gv.iter().zip(&uv).map(|(g, u)| (g.min(LIM), u.clamp(-LIM, LIM))).map(|(g, u)| bf16(g / (1.0 + (-g).exp()) * u * wts[i])).collect();
            for (o, y) in want[r as usize * D..][..D].iter_mut().zip(t16::forward(&e.raw[2], ty, I, D, &h)) {
                *o += y;
            }
        }
        let g = &b.g;
        let (xb, rb, wb) = (g.upload(&x).unwrap(), g.upload(&rows).unwrap(), g.upload(&wts).unwrap());
        for (i8, tol) in [(false, 1e-2), (true, 2.5e-2)] {
            let out = g.upload(&out0).unwrap();
            b.dequant(&e, i8);
            b.pass(&e, i8, &xb, &rb, &wb, &out, ns);
            let got: Vec<f32> = g.download(out.ptr, nx * D).unwrap();
            let y: Vec<f32> = got.iter().zip(&out0).map(|(a, b)| a - b).collect();
            let err = if want.iter().any(|&v| v != 0.0) { rel_rms(&y, &want) } else { y.iter().map(|v| v.abs() as f64).fold(0.0, f64::max) };
            println!("{ty:?}, {ns} rows, {}: rel rms {err:.2e}", if i8 { "int8" } else { "f16" });
            assert!(err < tol, "{ty:?}, {ns} rows, int8 {i8}: {err}");
        }
    }
}

/// a dense matrix's products (random codes in the dense layout) in int8 against the f16 path's with f32 accumulation, for every
/// input the engine packs: raw, FP8- and bf16-rounded f32 rows, f16 rows; and q's bf16 epilogue
#[test]
fn int8_dense_matches_f16() {
    let g = Gpu::new(0).unwrap();
    let k = |n: &str| g.kernel(n).unwrap();
    let p = |b: u64| Arg::P(b);
    let i = |v: usize| Arg::I(v as i32);
    let mut s = 0x0e13_0000_5eed_0099u64;
    let n = 7usize; // (the int8 product runs on 8 rows)
    let trb = |k2: usize, kk: usize, nn: usize| t16::trellis_bytes(k2, kk, nn);
    for (k2, kk, nn, pack16, pack8) in [
        (12usize, 1280usize, 4096usize, "pack_t16_pre", "pack_t16_pre_i8"),
        (12, 4096, 1024, "pack_t16_pre_fp8", "pack_t16_pre_fp8_i8"),
        (12, 8192, 5120, "pack_t16_pre_bf16", "pack_t16_pre_bf16_i8"),
        (10, 5120, 2304, "pack_t16_pre", "pack_t16_pre_i8"),
        (12, 2304, 5120, "t16_pre", "pack_h_t16_pre_i8"),
    ] {
        let mut w: Vec<u8> = (0..trb(k2, kk, nn)).map(|_| rng(&mut s) as u8).collect();
        for j in 0..kk + nn {
            let a = (0.6 + 0.8 * (rng(&mut s) % 1000) as f32 / 1000.0) * if j < kk { 1.0 } else { (kk as f32).powf(-0.5) };
            w.extend(half::f16::from_f32(if rng(&mut s) % 2 == 0 { a } else { -a }).to_le_bytes());
        }
        let ldx = if pack16 == "t16_pre" { kk } else { kk + 128 };
        let x: Vec<f32> = (0..n * ldx).map(|_| half::f16::from_f32(uniform(&mut s)).to_f32()).collect();
        let wb = g.upload(&w).unwrap();
        let (suh, svh) = (wb.ptr + trb(k2, kk, nn) as u64, wb.ptr + (trb(k2, kk, nn) + 2 * kk) as u64);
        let a = |b: usize| g.alloc_zeroed(b).unwrap();
        let (x16, x8, sc, w16, w8, t32, t16b, y0, y1) = (a(8 * kk * 2), a(8 * kk), a(32), a(kk * nn * 2), a(kk * nn), a(8 * nn * 4), a(8 * nn * 2), a(8 * nn * 4), a(8 * nn * 4));
        let wgrid = |c: usize| (((c / 128 * n) as u32).div_ceil(4), 1, 1);
        let dq = ((kk as u32).div_ceil(512), (nn / 16) as u32, 1);
        g.launch(k("dequant_m1x_f16"), dq, 512, 0, &[i(k2), p(wb.ptr), p(w16.ptr), i(nn), i(kk)]).unwrap();
        g.launch(k(if k2 == 12 { "dequant_m1x_i8_opt" } else { "dequant_m1x_i8" }), dq, 512, 0, &[i(k2), p(wb.ptr), p(w8.ptr), i(nn), i(kk)]).unwrap();
        let xb = if pack16 == "t16_pre" {
            let b = g.upload(&x.iter().map(|&v| half::f16::from_f32(v).to_bits()).collect::<Vec<u16>>()).unwrap();
            g.launch(k("t16_pre"), wgrid(kk), 128, 0, &[p(b.ptr), p(x16.ptr), p(suh), i(kk), i(n)]).unwrap();
            b
        } else {
            let b = g.upload(&x).unwrap();
            g.launch(k(pack16), wgrid(kk), 128, 0, &[p(b.ptr), i(ldx), p(x16.ptr), p(suh), i(kk), i(n)]).unwrap();
            b
        };
        let warps = [1, 2, 4].map(|t| (kk / 128usize).div_ceil(t)).into_iter().find(|&w| w <= 20).unwrap();
        g.launch(k(pack8), (n as u32, 1, 1), 32 * warps as u32, 0, &[p(xb.ptr), i(ldx), p(x8.ptr), p(suh), p(sc.ptr), i(kk)]).unwrap();
        g.gemm_f16(x16.ptr, w16.ptr, y0.ptr, n, kk, nn, nn).unwrap();
        g.launch(k("t16_post_ld"), wgrid(nn), 128, 0, &[p(y0.ptr), i(nn), p(svh), i(nn), i(n)]).unwrap();
        g.gemm_i8(x8.ptr, w8.ptr, t32.ptr, 8, kk, nn, nn).unwrap();
        g.launch(k("t16_post_ld_i8_v4"), wgrid(nn), 128, 0, &[p(t32.ptr), p(sc.ptr), p(y1.ptr), i(nn), p(svh), i(nn), i(n)]).unwrap();
        let (u, v): (Vec<f32>, Vec<f32>) = (g.download(y0.ptr, n * nn).unwrap(), g.download(y1.ptr, n * nn).unwrap());
        let e = rel_rms(&v, &u);
        println!("K2 {k2} {kk}x{nn} {pack8}: rel rms {e:.2e}");
        assert!(e < 2e-2 && u.iter().any(|&v| v != 0.0), "K2 {k2} {kk}x{nn} {pack8}: {e}");
        if nn == 4096 {
            // q's epilogue: heads of 512, RoPE on their last 64
            let freqs = g.upload(&(0..32).map(|j| 10000f32.powf(-(j as f32) / 32.0)).collect::<Vec<f32>>()).unwrap();
            let pos = g.upload(&(0..n as i32).map(|r| 1000 + 37 * r).collect::<Vec<i32>>()).unwrap();
            g.gemm_f16h_c16(x16.ptr, w16.ptr, t16b.ptr, n, kk, nn, nn).unwrap();
            g.launch(k("q_post_rope_bf16"), wgrid(nn), 128, 0, &[p(t16b.ptr), i(nn), p(svh), p(freqs.ptr), p(pos.ptr), p(y0.ptr), i(n), i(nn), i(nn), i(512), i(64)]).unwrap();
            g.launch(k("q_post_rope_i8"), wgrid(nn), 128, 0, &[p(t32.ptr), p(sc.ptr), i(nn), p(svh), p(freqs.ptr), p(pos.ptr), p(y1.ptr), i(n), i(nn), i(nn), i(512), i(64)]).unwrap();
            let q = |b: &Buf| -> Vec<f32> { g.download::<u16>(b.ptr, n * nn).unwrap().iter().map(|&h| half::bf16::from_bits(h).to_f32()).collect() };
            let e = rel_rms(&q(&y1), &q(&y0));
            println!("q epilogue: rel rms {e:.2e}");
            assert!(e < 2e-2, "q epilogue: {e}");
        }
    }
}

/// us per expert (its dequantization, its passes) at a few row counts, f16 and int8, over 16 experts in turn
#[test]
#[ignore]
fn expert_speed() {
    let b = Bench::new(2048);
    let g = &b.g;
    let mut s = 0x0e13_0000_5eed_0077u64;
    let es: Vec<Expert> = (0..16).map(|_| b.expert(GType::Exl3M1K15, &mut s)).collect();
    let x = g.upload(&(0..2048 * D).map(|_| uniform(&mut s)).collect::<Vec<f32>>()).unwrap();
    let rows = g.upload(&(0..2048).collect::<Vec<i32>>()).unwrap();
    let wts = g.upload(&vec![0.5f32; 2048]).unwrap();
    let out = g.alloc_zeroed(2048 * D * 4).unwrap();
    println!("{}", g.name);
    for ns in [0usize, 64, 128, 256, 512, 1024, 2048] {
        let mut us = [0f64; 2];
        for i8 in [false, true] {
            let run = |n: usize| {
                for i in 0..n {
                    if ns == 0 { b.dequant(&es[i % 16], i8) } else { b.pass(&es[i % 16], i8, &x, &rows, &wts, &out, ns) }
                }
            };
            run(16);
            g.sync().unwrap();
            let ev = (g.timed_event().unwrap(), g.timed_event().unwrap());
            g.record(ev.0, false).unwrap();
            run(96);
            g.record(ev.1, false).unwrap();
            g.sync().unwrap();
            us[i8 as usize] = g.elapsed_ms(ev.0, ev.1).unwrap() as f64 * 1e3 / 96.0;
        }
        println!("{}: f16 {:.1} us, int8 {:.1} us ({:.2}x)", if ns == 0 { "dequant".into() } else { format!("{ns} rows") }, us[0], us[1], us[0] / us[1]);
    }
}
