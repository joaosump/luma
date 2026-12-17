#![cfg(feature = "cuda")]
//! The PLE's token-parallel kernels (qw_ple_x, qw_ple_conv, qw_ple_state) against qw_ple's token loop on random rows:
//! residuals, ssq partials, conv inputs and the conv history bit for bit, T = 2..8 (Qwen4-35B's D = 2048, 4 streams).
//! cargo test --release --features cuda --test gpu_qwen_ple -- --nocapture
use luma::gpu::*;

fn rnd(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * scale
        })
        .collect()
}

fn first_diff(a: &[f32], b: &[f32]) -> Option<(usize, f32, f32)> {
    a.iter().zip(b).position(|(x, y)| x.to_bits() != y.to_bits()).map(|i| (i, a[i], b[i]))
}

#[test]
fn ple_parallel_matches_token_loop() {
    let Ok(g) = Gpu::new(0) else { return };
    let (d, hc, eps) = (2048usize, 4usize, 1e-6f32);
    let ch = hc * d;
    let np = d / 256;
    let (nk, nq, nc) = (g.upload(&rnd(ch, 1, 2.0)).unwrap(), g.upload(&rnd(ch, 2, 2.0)).unwrap(), g.upload(&rnd(ch, 3, 2.0)).unwrap());
    let cw = g.upload(&rnd(ch * 4, 4, 1.0)).unwrap();
    for t in 2..=8usize {
        let res0 = rnd(t * ch, 10 + t as u64, 4.0);
        let cst0 = rnd(ch * 9, 20 + t as u64, 1.0);
        let key = g.upload(&rnd(t * ch, 30 + t as u64, 3.0)).unwrap();
        let value = g.upload(&rnd(t * d, 40 + t as u64, 3.0)).unwrap();
        let run = |par: bool| -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
            let (res, cst) = (g.upload(&res0).unwrap(), g.upload(&cst0).unwrap());
            let (ssq, nrm, gates) = (g.alloc(t * hc * np * 4).unwrap(), g.alloc(t * ch * 4).unwrap(), g.alloc(t * hc * 2 * 4).unwrap());
            if par {
                let k = |n: &str| g.kernel(n).unwrap();
                g.launch(k("qw_ple_x"), (hc as u32, t as u32, 1), 1024, 0, &[Arg::P(res.ptr), Arg::P(key.ptr), Arg::P(value.ptr), Arg::P(nk.ptr), Arg::P(nq.ptr), Arg::P(nc.ptr), Arg::P(nrm.ptr), Arg::P(gates.ptr), Arg::I(d as i32), Arg::F(eps)]).unwrap();
                g.launch(k("qw_ple_conv"), (hc as u32, t as u32, 1), 1024, 0, &[Arg::P(res.ptr), Arg::P(value.ptr), Arg::P(nc.ptr), Arg::P(nrm.ptr), Arg::P(gates.ptr), Arg::P(cw.ptr), Arg::P(cst.ptr), Arg::P(0), Arg::P(0), Arg::P(ssq.ptr), Arg::I(d as i32)]).unwrap();
                g.launch(k("qw_ple_state"), ((ch as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(nrm.ptr), Arg::P(cst.ptr), Arg::I(ch as i32), Arg::I(t as i32)]).unwrap();
            } else {
                g.launch(
                    g.kernel("qw_ple").unwrap(),
                    (hc as u32, 1, 1),
                    1024,
                    0,
                    &[Arg::P(res.ptr), Arg::P(key.ptr), Arg::P(value.ptr), Arg::P(nk.ptr), Arg::P(nq.ptr), Arg::P(nc.ptr), Arg::P(cw.ptr), Arg::P(cst.ptr), Arg::P(0), Arg::P(0), Arg::P(0), Arg::I(d as i32), Arg::F(eps), Arg::P(ssq.ptr), Arg::I(t as i32), Arg::P(nrm.ptr)],
                )
                .unwrap();
            }
            g.sync().unwrap();
            (g.download(res.ptr, t * ch).unwrap(), g.download(ssq.ptr, t * hc * np).unwrap(), g.download(nrm.ptr, t * ch).unwrap(), g.download(cst.ptr, ch * 9).unwrap())
        };
        let (a, b) = (run(false), run(true));
        let diffs: Vec<String> = [("conv inputs", &a.2, &b.2), ("history", &a.3, &b.3), ("residuals", &a.0, &b.0), ("ssq", &a.1, &b.1)]
            .iter()
            .filter_map(|(name, x, y)| first_diff(x, y).map(|d| format!("{name} at {} ({} vs {})", d.0, d.1, d.2)))
            .collect();
        assert!(diffs.is_empty(), "T = {t}: {}", diffs.join("; "));
        eprintln!("T = {t}: residuals, ssq, conv inputs and history identical");
    }
}
