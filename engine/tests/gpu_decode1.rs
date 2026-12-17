#![cfg(feature = "cuda")]
//! The decode (one token) kernels against the general kernels they stand in for: bit-identical outputs.
use luma::gpu::*;

fn hash(i: usize) -> usize {
    (i.wrapping_add(17)).wrapping_mul(2654435761) >> 7
}

fn rnd(n: usize, seed: usize) -> Vec<f32> {
    (0..n).map(|i| (hash(i * 31 + seed) % 2001) as f32 / 1000.0 - 1.0).collect()
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn gemv_one_token_bit_identical() {
    let g = Gpu::new(0).unwrap();
    // 6-bit planes (any bytes are valid codes): split-k below 2K rows, else 2 rows per warp, as gemv_rows_on picks
    for (rows, k) in [(1024usize, 5120usize), (512, 5120), (32768, 1024), (5120, 8192)] {
        let sk = rows < 2048;
        let lo: Vec<u8> = (0..rows * k / 2).map(|i| hash(i) as u8).collect();
        let hi: Vec<u8> = (0..rows * k / 4).map(|i| hash(i + 7) as u8).collect();
        let sc: Vec<i8> = (0..rows * k / 16).map(|i| hash(i + 11) as i8).collect();
        let d: Vec<u16> = (0..rows * k / 256).map(|i| 0x1c00 + (hash(i + 13) % 1024) as u16).collect();
        let x = rnd(k, 1);
        let (dl, dh, ds, dd, dx) = (g.upload(&lo).unwrap(), g.upload(&hi).unwrap(), g.upload(&sc).unwrap(), g.upload(&d).unwrap(), g.upload(&x).unwrap());
        let (y0, y1) = (g.alloc(rows * 4).unwrap(), g.alloc(rows * 4).unwrap());
        let grid = ((rows as u32).div_ceil(if sk { 1 } else { 8 }), 1, 1);
        let (old, new) = if sk { ("gemv_q6p_sk", "gemv_q6p_sk1") } else { ("gemv_q6p", "gemv_q6p1") };
        let a = [Arg::P(dl.ptr), Arg::P(dx.ptr), Arg::P(y0.ptr), Arg::I(rows as i32), Arg::I(k as i32), Arg::I(1), Arg::I(k as i32), Arg::I(rows as i32), Arg::P(dh.ptr), Arg::P(ds.ptr), Arg::P(dd.ptr)];
        g.launch(g.kernel(old).unwrap(), grid, 128, 0, &a).unwrap();
        let b = [Arg::P(dl.ptr), Arg::P(dx.ptr), Arg::P(y1.ptr), Arg::I(rows as i32), Arg::I(k as i32), Arg::P(dh.ptr), Arg::P(ds.ptr), Arg::P(dd.ptr)];
        g.launch(g.kernel(new).unwrap(), grid, 128, 0, &b).unwrap();
        let (r0, r1): (Vec<f32>, Vec<f32>) = (g.download(y0.ptr, rows).unwrap(), g.download(y1.ptr, rows).unwrap());
        assert!(r0.iter().any(|v| *v != 0.0));
        assert_eq!(bits(&r0), bits(&r1), "{new} {rows}x{k}");
    }
    // f16 / bf16 weights: one warp per row (f16) and split-k
    for (old, new, rows, k, per_block) in [("gemv_f16", "gemv_f16_1", 8192usize, 1024usize, 4u32), ("gemv_f16_sk", "gemv_f16_sk1", 512, 5120, 1), ("gemv_bf16_sk", "gemv_bf16_sk1", 384, 5120, 1)] {
        let w: Vec<u16> = (0..rows * k).map(|i| if new.starts_with("gemv_bf16") { 0x3c00 + (hash(i) % 256) as u16 } else { 0x2c00 + (hash(i) % 2048) as u16 }).collect();
        let x = rnd(k, 2);
        let (dw, dx) = (g.upload(&w).unwrap(), g.upload(&x).unwrap());
        let (y0, y1) = (g.alloc(rows * 4).unwrap(), g.alloc(rows * 4).unwrap());
        let grid = ((rows as u32).div_ceil(per_block), 1, 1);
        g.launch(g.kernel(old).unwrap(), grid, 128, 0, &[Arg::P(dw.ptr), Arg::P(dx.ptr), Arg::P(y0.ptr), Arg::I(rows as i32), Arg::I(k as i32), Arg::I(1), Arg::I(k as i32), Arg::I(rows as i32)]).unwrap();
        g.launch(g.kernel(new).unwrap(), grid, 128, 0, &[Arg::P(dw.ptr), Arg::P(dx.ptr), Arg::P(y1.ptr), Arg::I(rows as i32), Arg::I(k as i32)]).unwrap();
        let (r0, r1): (Vec<f32>, Vec<f32>) = (g.download(y0.ptr, rows).unwrap(), g.download(y1.ptr, rows).unwrap());
        assert!(r0.iter().any(|v| *v != 0.0));
        assert_eq!(bits(&r0), bits(&r1), "{new} {rows}x{k}");
    }
}

#[test]
fn router_publish_bit_identical() {
    let g = Gpu::new(0).unwrap();
    let (e, k, dim, seq) = (384usize, 6usize, 5120usize, 77u32);
    let logits = rnd(e, 3);
    let bias: Vec<f32> = rnd(e, 5).iter().map(|v| v * 0.1).collect();
    let x = rnd(dim, 7);
    let (dl, db, dx) = (g.upload(&logits).unwrap(), g.upload(&bias).unwrap(), g.upload(&x).unwrap());
    let xbytes = 1024 + dim * 4;
    let (pick0, pick1) = (g.alloc_zeroed(512).unwrap(), g.alloc_zeroed(512).unwrap());
    let (xch0, xch1) = (g.alloc_zeroed(xbytes).unwrap(), g.alloc_zeroed(xbytes).unwrap());
    let i = |v: usize| Arg::I(v as i32);
    g.launch(g.kernel("router_topk").unwrap(), (1, 1, 1), 32, 0, &[Arg::P(dl.ptr), Arg::P(db.ptr), Arg::P(pick0.ptr), Arg::P(pick0.ptr + 256), i(e), i(k), Arg::F(2.5), Arg::P(0)]).unwrap();
    g.launch(g.kernel("publish_route").unwrap(), (1, 1, 1), 1024, 0, &[Arg::P(pick0.ptr), Arg::P(pick0.ptr + 256), i(k), Arg::P(dx.ptr), i(dim), Arg::P(xch0.ptr), Arg::I(seq as i32), i(1)]).unwrap();
    g.launch(g.kernel("router_publish").unwrap(), (1, 1, 1), 1024, 0, &[Arg::P(dl.ptr), Arg::P(db.ptr), Arg::P(pick1.ptr), Arg::P(pick1.ptr + 256), i(e), i(k), Arg::F(2.5), Arg::P(0), Arg::P(dx.ptr), i(dim), Arg::P(xch1.ptr), Arg::I(seq as i32), i(1)]).unwrap();
    let (p0, p1): (Vec<u32>, Vec<u32>) = (g.download(pick0.ptr, 128).unwrap(), g.download(pick1.ptr, 128).unwrap());
    assert_eq!(p0, p1, "picks and weights");
    let (mut x0, mut x1): (Vec<u8>, Vec<u8>) = (g.download(xch0.ptr, xbytes).unwrap(), g.download(xch1.ptr, xbytes).unwrap());
    assert_eq!(u32::from_le_bytes(x0[..4].try_into().unwrap()), seq);
    // bytes 8..16: the publication's globaltimer stamp
    x0[8..16].fill(0);
    x1[8..16].fill(0);
    assert!(x0 == x1, "exchange contents");
}

/// Q8_0 repacked weights (int8 [rows][k], f16 scales [rows][k/32]) on the device
fn q8r(g: &Gpu, rows: usize, k: usize, seed: usize) -> (Buf, Buf) {
    let qs: Vec<i8> = (0..rows * k).map(|i| hash(i + seed) as i8).collect();
    let d: Vec<u16> = (0..rows * k / 32).map(|i| 0x1800 + (hash(i + seed + 3) % 1024) as u16).collect();
    (g.upload(&qs).unwrap(), g.upload(&d).unwrap())
}

#[test]
fn q8_one_token_bit_identical() {
    let g = Gpu::new(0).unwrap();
    let i = |v: usize| Arg::I(v as i32);
    // gemv_q8r1 (one warp per row) and gemv_q8r_sk1 (split k below 2K rows), as gemv_rows_on picks them
    for (rows, k) in [(32768usize, 1024usize), (4096, 8192), (2048, 4096), (4096, 2048), (16384, 4096), (1024, 4096), (512, 4096), (256, 4096), (384, 5120)] {
        let sk = rows < 2048;
        let (qs, d) = q8r(&g, rows, k, rows + k);
        let x = g.upload(&rnd(k, 3)).unwrap();
        let (y0, y1) = (g.alloc(rows * 4).unwrap(), g.alloc(rows * 4).unwrap());
        let (old, new) = if sk { ("gemv_q8r_sk", "gemv_q8r_sk1") } else { ("gemv_q8r", "gemv_q8r1") };
        let grid = ((rows as u32).div_ceil(if sk { 1 } else { 4 }), 1, 1);
        for (kn, y) in [(old, &y0), (new, &y1)] {
            g.launch(g.kernel(kn).unwrap(), grid, 128, 0, &[Arg::P(qs.ptr), Arg::P(x.ptr), Arg::P(y.ptr), i(rows), i(k), i(1), i(k), i(rows), Arg::P(d.ptr)]).unwrap();
        }
        let (r0, r1): (Vec<f32>, Vec<f32>) = (g.download(y0.ptr, rows).unwrap(), g.download(y1.ptr, rows).unwrap());
        assert!(r0.iter().any(|v| *v != 0.0));
        assert_eq!(bits(&r0), bits(&r1), "{new} {rows}x{k}");
    }
    // wo_a: gemv_q8g + round_bf16 against gemv_q8g_bf (8 groups of 1024 rows, 4096 inputs per group)
    let (rows, k, rpg) = (8192usize, 4096usize, 1024usize);
    let (qs, d) = q8r(&g, rows, k, 5);
    let x = g.upload(&rnd(rows / rpg * k, 4)).unwrap();
    let (y0, y1) = (g.alloc(rows * 4).unwrap(), g.alloc(rows * 4).unwrap());
    for (kn, y) in [("gemv_q8g", &y0), ("gemv_q8g_bf", &y1)] {
        g.launch(g.kernel(kn).unwrap(), ((rows as u32).div_ceil(4), 1, 1), 128, 0, &[Arg::P(qs.ptr), Arg::P(x.ptr), Arg::P(y.ptr), i(rows), i(k), i(rpg), i(k), Arg::P(d.ptr)]).unwrap();
    }
    g.launch(g.kernel("round_bf16").unwrap(), ((rows as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(y0.ptr), i(rows)]).unwrap();
    let (r0, r1): (Vec<f32>, Vec<f32>) = (g.download(y0.ptr, rows).unwrap(), g.download(y1.ptr, rows).unwrap());
    assert!(r0.iter().any(|v| *v != 0.0));
    assert_eq!(bits(&r0), bits(&r1), "gemv_q8g_bf");
}

#[test]
fn attn_merge_rf_bit_identical() {
    let g = Gpu::new(0).unwrap();
    let i = |v: usize| Arg::I(v as i32);
    let (nh, hd, rd) = (64usize, 512usize, 64usize);
    for (s, pos) in [(1usize, 0usize), (5, 12345), (17, 400000)] {
        // partials [S][H][hd + 2]: values, then the tile's max and sum
        let mut part = rnd(s * nh * (hd + 2), 31 + s);
        for z in 0..s * nh {
            part[z * (hd + 2) + hd] *= 6.0;
            part[z * (hd + 2) + hd + 1] = part[z * (hd + 2) + hd + 1].abs() * 30.0 + 0.5;
        }
        let sinks = rnd(nh, 32);
        let freqs: Vec<f32> = (0..rd / 2).map(|p| 10000f32.powf(-((2 * p) as f32) / rd as f32)).collect();
        let (dp, ds, df) = (g.upload(&part).unwrap(), g.upload(&sinks).unwrap(), g.upload(&freqs).unwrap());
        let (o0, o1) = (g.alloc(nh * hd * 4).unwrap(), g.alloc(nh * hd * 4).unwrap());
        g.launch(g.kernel("sparse_attn_merge").unwrap(), (1, nh as u32, 1), 256, 0, &[Arg::P(dp.ptr), i(s), Arg::P(ds.ptr), Arg::P(o0.ptr), i(nh), i(hd)]).unwrap();
        g.launch(g.kernel("rope_fp8").unwrap(), (((nh * hd / 32) as u32).div_ceil(8), 1, 1), 256, 0, &[Arg::P(o0.ptr), Arg::P(df.ptr), i(nh), i(hd), i(rd), i(pos), i(1)]).unwrap();
        g.launch(g.kernel("sparse_attn_merge_rf").unwrap(), (1, nh as u32, 1), hd as u32, 0, &[Arg::P(dp.ptr), i(s), Arg::P(ds.ptr), Arg::P(o1.ptr), i(nh), i(hd), Arg::P(df.ptr), i(rd), i(pos), i(1)]).unwrap();
        let (r0, r1): (Vec<f32>, Vec<f32>) = (g.download(o0.ptr, nh * hd).unwrap(), g.download(o1.ptr, nh * hd).unwrap());
        assert!(r0.iter().any(|v| *v != 0.0));
        assert_eq!(bits(&r0), bits(&r1), "S {s} pos {pos}");
    }
}

/// us per launch chain, back to back (kernel time plus the gaps between dependent launches)
fn chain_us(g: &Gpu, n: usize, f: &mut dyn FnMut()) -> f64 {
    f();
    g.sync().unwrap();
    let t = std::time::Instant::now();
    for _ in 0..n {
        f();
    }
    g.sync().unwrap();
    t.elapsed().as_secs_f64() / n as f64 * 1e6
}

/// The replaced launches against the ported kernels at the model's shapes (dim 5120, 64 heads x 512, wo_a 8 x 1024
/// rows of 4096, Q8 dense): `cargo test --release --features cuda --test gpu_decode1 -- --ignored --nocapture`
#[test]
#[ignore]
fn decode_kernels_speed() {
    let g = Gpu::new(0).unwrap();
    let i = |v: usize| Arg::I(v as i32);
    let n = 2000;
    let k = |s: &str| g.kernel(s).unwrap();
    let (rows, kk, rpg) = (8192usize, 4096usize, 1024usize);
    let (qs, sc) = q8r(&g, rows, kk, 5);
    let (x, y) = (g.upload(&rnd(rows / rpg * kk, 4)).unwrap(), g.alloc(rows * 4).unwrap());
    let args = [Arg::P(qs.ptr), Arg::P(x.ptr), Arg::P(y.ptr), i(rows), i(kk), i(rpg), i(kk), Arg::P(sc.ptr)];
    let old = chain_us(&g, n, &mut || {
        g.launch(k("gemv_q8g"), ((rows as u32).div_ceil(4), 1, 1), 128, 0, &args).unwrap();
        g.launch(k("round_bf16"), ((rows as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(y.ptr), i(rows)]).unwrap();
    });
    let new = chain_us(&g, n, &mut || {
        g.launch(k("gemv_q8g_bf"), ((rows as u32).div_ceil(4), 1, 1), 128, 0, &args).unwrap();
    });
    println!("wo_a gemv_q8g + round_bf16 {old:.2} us, gemv_q8g_bf {new:.2} us");
    let (nh, hd, s) = (64usize, 512usize, 9usize);
    let (p, sk, fr, o) = (g.upload(&rnd(s * nh * (hd + 2), 5)).unwrap(), g.upload(&rnd(nh, 6)).unwrap(), g.upload(&rnd(32, 7)).unwrap(), g.alloc(nh * hd * 4).unwrap());
    let old = chain_us(&g, n, &mut || {
        g.launch(k("sparse_attn_merge"), (1, nh as u32, 1), 256, 0, &[Arg::P(p.ptr), i(s), Arg::P(sk.ptr), Arg::P(o.ptr), i(nh), i(hd)]).unwrap();
        g.launch(k("rope_fp8"), (((nh * hd / 32) as u32).div_ceil(8), 1, 1), 256, 0, &[Arg::P(o.ptr), Arg::P(fr.ptr), i(nh), i(hd), i(64), i(777), i(1)]).unwrap();
    });
    let new = chain_us(&g, n, &mut || {
        g.launch(k("sparse_attn_merge_rf"), (1, nh as u32, 1), hd as u32, 0, &[Arg::P(p.ptr), i(s), Arg::P(sk.ptr), Arg::P(o.ptr), i(nh), i(hd), Arg::P(fr.ptr), i(64), i(777), i(1)]).unwrap();
    });
    println!("sparse_attn_merge + rope_fp8 {old:.2} us, sparse_attn_merge_rf {new:.2} us");
    // Q8 GEMVs: q_b 32768 x 1024, o_b 5120 x 8192, shared down 5120 x 2304, head 129280 x 5120; split-k q_a 1024 x 5120
    for (rows, kk) in [(32768usize, 1024usize), (5120, 8192), (5120, 2304), (129280, 5120), (1024, 5120), (512, 5120)] {
        let sk = rows < 2048;
        let (qs, sc) = q8r(&g, rows, kk, 9);
        let (x, yy) = (g.upload(&rnd(kk, 8)).unwrap(), g.alloc(rows * 4).unwrap());
        let grid = ((rows as u32).div_ceil(if sk { 1 } else { 4 }), 1, 1);
        let mut t = [0f64; 2];
        for (j, kn) in (if sk { ["gemv_q8r_sk", "gemv_q8r_sk1"] } else { ["gemv_q8r", "gemv_q8r1"] }).into_iter().enumerate() {
            t[j] = chain_us(&g, n / 4, &mut || {
                g.launch(k(kn), grid, 128, 0, &[Arg::P(qs.ptr), Arg::P(x.ptr), Arg::P(yy.ptr), i(rows), i(kk), i(1), i(kk), i(rows), Arg::P(sc.ptr)]).unwrap();
            });
        }
        println!("{rows}x{kk}: T-generic {:.2} us, T = 1 {:.2} us", t[0], t[1]);
    }
}
