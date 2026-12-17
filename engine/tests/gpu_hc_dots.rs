#![cfg(feature = "cuda")]
//! hc_dots_t{T}m{M} (T tokens x M mixes per block) vs hc_dots_t (one token per block) and hc_dots (one block per
//! mix): bit-identical dots, and their times (cargo test --release --features cuda --test gpu_hc_dots -- --ignored --nocapture).
use luma::gpu::*;
use std::time::Instant;

const HCD: usize = 4 * 5120;

fn rnd(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * scale
        })
        .collect()
}

/// hc_dots_t (`t` = 0, `m` = 0), hc_dots (`t` = 0, `m` = 1) or hc_dots_t{t}m{m}
fn launch(g: &Gpu, t: u32, m: u32, fnw: u64, h: u64, out: u64, n: usize) {
    let a = [Arg::P(fnw), Arg::P(h), Arg::P(out), Arg::I(HCD as i32), Arg::F(1e-6), Arg::I(n as i32)];
    if t == 0 && m == 0 {
        g.launch(g.kernel("hc_dots_t").unwrap(), (1, n as u32, 1), 256, 0, &a[..5]).unwrap();
    } else if t == 0 {
        g.launch(g.kernel("hc_dots").unwrap(), (24, n as u32, 1), 256, 0, &a[..5]).unwrap();
    } else {
        g.launch(g.kernel(&format!("hc_dots_t{t}m{m}")).unwrap(), (24 / m, (n as u32).div_ceil(t), 1), 256, 0, &a).unwrap();
    }
}

/// the instantiated tiled kernels (luma.cu's HC_DOTS_TOK list)
const VARIANTS: [(u32, u32); 1] = [(12, 12)];

fn dots(g: &Gpu, t: u32, m: u32, fnw: u64, h: u64, out: u64, n: usize) -> Vec<u32> {
    g.memset_u32(out, f32::NAN.to_bits(), (n + 1) * 24).unwrap();
    launch(g, t, m, fnw, h, out, n);
    g.download::<f32>(out, (n + 1) * 24).unwrap().iter().map(|v| v.to_bits()).collect()
}

#[test]
#[ignore]
fn hc_dots_tiled() {
    let g = Gpu::new(0).unwrap();
    let nmax = 16384usize;
    let fnw = g.upload(&rnd(24 * HCD, 1, 0.05)).unwrap();
    let h = g.upload(&rnd(nmax * HCD, 2, 3.0)).unwrap();
    let out = g.alloc((nmax + 1) * 24 * 4).unwrap();
    for n in [1usize, 3, 4, 5, 7, 9, 11, 12, 13, 17, 23, 25, 33, 2048, 4214, 16384] {
        let want = dots(&g, 0, 0, fnw.ptr, h.ptr, out.ptr, n);
        assert!(want[..n * 24].iter().all(|&b| f32::from_bits(b).is_finite()));
        for (t, m) in [(0, 1)].into_iter().chain(VARIANTS) {
            let got = dots(&g, t, m, fnw.ptr, h.ptr, out.ptr, n);
            let bad = (0..n * 24).filter(|&k| got[k] != want[k]).count();
            assert_eq!(bad, 0, "t{t}m{m} n={n}: {bad} dots differ (first {:?})", (0..n * 24).find(|&k| got[k] != want[k]));
            // nothing past the n tokens is written
            assert_eq!(&got[n * 24..], &want[n * 24..], "t{t}m{m} n={n} wrote past n");
        }
        eprintln!("n={n}: hc_dots and all {} tiled variants bit-identical to hc_dots_t", VARIANTS.len());
    }
    for n in [2048usize, 16384] {
        let mut row = format!("n={n}:");
        for (t, m) in [(0, 0)].into_iter().chain(VARIANTS) {
            launch(&g, t, m, fnw.ptr, h.ptr, out.ptr, n);
            g.sync().unwrap();
            let s = Instant::now();
            for _ in 0..50 {
                launch(&g, t, m, fnw.ptr, h.ptr, out.ptr, n);
            }
            g.sync().unwrap();
            let name = if t == 0 { "hc_dots_t".to_string() } else { format!("t{t}m{m}") };
            row += &format!("\n  {name} {:.3} ms", s.elapsed().as_secs_f64() / 50.0 * 1e3);
        }
        eprintln!("{row}");
    }
}
