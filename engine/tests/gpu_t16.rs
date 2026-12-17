#![cfg(feature = "cuda")]
//! T16 experts on the GPU (kernels/t16.cuh, ported from lxe/dsx nvidia/tests/gpu_t16.rs):
//! - prefill: dequant_t16_f16 equals t16::decode_inner exactly (stored and repacked layouts), t16_pre + gemm_f16 +
//!   t16_post against t16::forward; the warp-per-128 t16_pre / t16_post equal the block-wide butterfly's bits and
//!   t16_post_gu equals t16_post x 2 + swiglu_rows_f16 (t16_warp_kernels_exact);
//! - decode (run_device_fast on a store with T16 layers): against the f32 reference, empty layer -> zeros;
//! - t16_decode_bits: one hash over 3 layouts x T = 1 / 2 / 4; dsx's kernels give 1148e32a0aaa9120 on the same inputs
//!   (its commits b9434a0 / e70c24c / 58ede8d), so equal means bit-identical to upstream;
//! - real blocks (LUMA_T16_DATA, as tests/t16_real.rs): dequant exact, decode of a layer's fetched experts against
//!   the f32 reference and the CPU kernel (CpuMoe);
//! - mixed layers (T16 + codebook experts, MXFP4 included): decode equals the two stores' sum bit for bit and the f32
//!   reference; MXFP4 prefill dequant (file and repacked layouts) equals the CPU decoder in f16;
//! - t16_decode_speed (ignored): us per 6-expert layer call, T16 against an IQ codebook mix.
use luma::experts::{ExpCfg, GpuExperts, RawExpert, repack, repacked_id};
use luma::gguf::GType;
use luma::gpu::*;
use luma::formats::dequant_row;
use luma::t16;

fn rng(seed: &mut u64) -> u64 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    *seed
}

/// a T16 matrix with random trellis bits and scales near 0.02 (the size of real suh / svh)
fn random_matrix(ty: GType, k: usize, n: usize, seed: &mut u64) -> Vec<u8> {
    let k2 = t16::k2(ty).unwrap();
    let tb = t16::trellis_bytes(k2, k, n);
    let mut v: Vec<u8> = (0..t16::matrix_bytes(ty, k, n)).map(|_| rng(seed) as u8).collect();
    for c in v[tb..].chunks_exact_mut(2) {
        let s = 0.02 * (0.5 + (rng(seed) % 1000) as f32 / 1000.0) * if rng(seed) % 2 == 0 { 1.0 } else { -1.0 };
        c.copy_from_slice(&half::f16::from_f32(s).to_le_bytes());
    }
    v
}

fn bf16r(x: f32) -> f32 {
    half::bf16::from_f32(x).to_f32()
}

fn rel_rms(got: &[f32], want: &[f32]) -> f32 {
    let rms = |v: &[f32]| (v.iter().map(|a| (*a as f64).powi(2)).sum::<f64>() / v.len() as f64).sqrt() as f32;
    let d: Vec<f32> = want.iter().zip(got).map(|(a, b)| a - b).collect();
    rms(&d) / rms(want)
}

/// dequant_t16_f16 of `w` (stored layout) and of its repack, against decode_inner: the number of differing weights
fn dequant_mismatches(g: &Gpu, ty: GType, w: &[u8], k: usize, n: usize) -> [usize; 2] {
    let k2 = t16::k2(ty).unwrap();
    let trb = t16::trellis_bytes(k2, k, n);
    let inner = t16::decode_inner(&w[..trb], ty, k, n);
    let (wb, rp, w16) = (g.alloc(w.len()).unwrap(), g.alloc(w.len()).unwrap(), g.alloc(n * k * 2).unwrap());
    g.htod_sync(wb.ptr, w).unwrap();
    g.launch(g.kernel("repack_t16").unwrap(), (((w.len() / 4) as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::I(k2 as i32), Arg::P(wb.ptr), Arg::P(rp.ptr), Arg::I(k as i32), Arg::I(n as i32)]).unwrap();
    let mut bad = [0usize; 2];
    for (src, repacked) in [(wb.ptr, 0usize), (rp.ptr, 1)] {
        g.launch(g.kernel("dequant_t16_f16").unwrap(), ((k as u32).div_ceil(512), (n / 16) as u32, 1), 512, 0, &[Arg::I(k2 as i32), Arg::P(src), Arg::P(w16.ptr), Arg::I(n as i32), Arg::I(k as i32), Arg::I(repacked as i32)]).unwrap();
        let wh: Vec<u16> = g.download(w16.ptr, n * k).unwrap();
        bad[repacked] = (0..k).flat_map(|i| (0..n).map(move |j| (i, j))).filter(|&(i, j)| half::f16::from_bits(wh[j * k + i]).to_f32() != inner[i * n + j]).count();
    }
    bad
}

#[test]
fn t16_prefill_matches_reference() {
    let g = Gpu::new(0).unwrap();
    let kern = |n: &str| g.kernel(n).unwrap();
    let mut seed = 0x1234_5678_9abc_def1u64;
    let nt = 5;
    for (ty, k, n) in [(GType::T16K15, 512, 256), (GType::T16K2, 256, 512), (GType::T16K25, 384, 256)] {
        let k2 = t16::k2(ty).unwrap();
        let w = random_matrix(ty, k, n, &mut seed);
        let x: Vec<f32> = (0..nt * k).map(|_| (rng(&mut seed) % 2001) as f32 / 1000.0 - 1.0).collect();
        let x16: Vec<u16> = x.iter().map(|&v| half::f16::from_f32(v).to_bits()).collect();
        // reference on the f16-rounded inputs
        let want: Vec<f32> = (0..nt)
            .flat_map(|r| {
                let xr: Vec<f32> = x16[r * k..(r + 1) * k].iter().map(|&h| half::f16::from_bits(h).to_f32()).collect();
                t16::forward(&w, ty, k, n, &xr)
            })
            .collect();
        assert_eq!(dequant_mismatches(&g, ty, &w, k, n), [0, 0], "{ty:?}: decoded weights differ from t16::decode_inner");
        let (wb, xb, tb, w16, yb) = (g.alloc(w.len()).unwrap(), g.alloc(nt * k * 2).unwrap(), g.alloc(nt * k * 2).unwrap(), g.alloc(n * k * 2).unwrap(), g.alloc(nt * n * 4).unwrap());
        g.htod_sync(wb.ptr, &w).unwrap();
        g.htod_sync(xb.ptr, &x16).unwrap();
        let trb = t16::trellis_bytes(k2, k, n) as u64;
        let wgrid = |cols: usize, rows: usize| (((cols / 128 * rows) as u32).div_ceil(4), 1, 1);
        g.launch(kern("t16_pre"), wgrid(k, nt), 128, 0, &[Arg::P(xb.ptr), Arg::P(tb.ptr), Arg::P(wb.ptr + trb), Arg::I(k as i32), Arg::I(nt as i32)]).unwrap();
        g.launch(kern("dequant_t16_f16"), ((k as u32).div_ceil(512), (n / 16) as u32, 1), 512, 0, &[Arg::I(k2 as i32), Arg::P(wb.ptr), Arg::P(w16.ptr), Arg::I(n as i32), Arg::I(k as i32), Arg::I(0)]).unwrap();
        g.gemm_f16(tb.ptr, w16.ptr, yb.ptr, nt, k, n, n).unwrap();
        g.launch(kern("t16_post"), wgrid(n, nt), 128, 0, &[Arg::P(yb.ptr), Arg::P(wb.ptr + trb + 2 * k as u64), Arg::I(n as i32), Arg::I(nt as i32)]).unwrap();
        let got: Vec<f32> = g.download(yb.ptr, nt * n).unwrap();
        let rms = (want.iter().map(|v| v * v).sum::<f32>() / want.len() as f32).sqrt();
        let e = want.iter().zip(&got).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max) / rms;
        println!("{ty:?} {k}x{n}: max |err| / rms = {e:.2e}");
        assert!(e < 5e-3, "{ty:?}: prefill output vs reference {e}");
    }
}

/// had128 as the block-wide butterfly computed it (fb[t] = own + other below stage bit h, other - own above), in f32
fn had128_block(v: &mut [f32]) {
    let mut h = 1;
    while h < 128 {
        let o: Vec<f32> = v.to_vec();
        for t in 0..128 {
            v[t] = if t & h != 0 { o[t ^ h] - o[t] } else { o[t] + o[t ^ h] };
        }
        h <<= 1;
    }
}

/// The warp-per-128 t16_pre / t16_post (from dsx 0bd1b17) give the block-wide butterfly's bits: against
/// a host replay of that butterfly (IEEE f32 adds and multiplies, f16 by round to nearest even), in place and not,
/// for the real expert widths and row counts that leave a partial block; t16_post_gu equals t16_post on gate and up
/// followed by swiglu_rows_f16 bit for bit (with and without routing weights, values past the clip limit).
#[test]
fn t16_warp_kernels_exact() {
    let g = Gpu::new(0).unwrap();
    let kern = |n: &str| g.kernel(n).unwrap();
    let mut seed = 0x7716_0bd1_b17a_5eedu64;
    let wgrid = |cols: usize, rows: usize| (((cols / 128 * rows) as u32).div_ceil(4), 1, 1);
    let mut cases = 0;
    for cols in [2304usize, 5120] {
        for rows in [1usize, 3, 37, 301] {
            let sc: Vec<u16> = (0..cols).map(|_| half::f16::from_f32(0.02 * ((rng(&mut seed) % 2001) as f32 / 1000.0 - 1.0)).to_bits()).collect();
            let sh: Vec<f32> = sc.iter().map(|&b| half::f16::from_bits(b).to_f32()).collect();
            // t16_pre, out of place and in place
            let x16: Vec<u16> = (0..rows * cols).map(|_| half::f16::from_f32((rng(&mut seed) % 20001) as f32 / 1000.0 - 10.0).to_bits()).collect();
            let mut want = vec![0u16; rows * cols];
            for r in 0..rows {
                for c0 in (0..cols).step_by(128) {
                    let mut v: Vec<f32> = (0..128).map(|j| half::f16::from_bits(x16[r * cols + c0 + j]).to_f32() * sh[c0 + j]).collect();
                    had128_block(&mut v);
                    for j in 0..128 {
                        want[r * cols + c0 + j] = half::f16::from_f32(v[j] * 0.08838834764831845f32).to_bits();
                    }
                }
            }
            let (xb, yb, sb) = (g.alloc(rows * cols * 2).unwrap(), g.alloc(rows * cols * 2).unwrap(), g.alloc(cols * 2).unwrap());
            g.htod_sync(sb.ptr, &sc).unwrap();
            for inplace in [false, true] {
                g.htod_sync(xb.ptr, &x16).unwrap();
                let dst = if inplace { xb.ptr } else { yb.ptr };
                g.launch(kern("t16_pre"), wgrid(cols, rows), 128, 0, &[Arg::P(xb.ptr), Arg::P(dst), Arg::P(sb.ptr), Arg::I(cols as i32), Arg::I(rows as i32)]).unwrap();
                let got: Vec<u16> = g.download(dst, rows * cols).unwrap();
                assert_eq!(got, want, "t16_pre {rows}x{cols} (in place {inplace})");
                cases += 1;
            }
            // t16_post
            let y: Vec<f32> = (0..rows * cols).map(|_| (rng(&mut seed) % 2_000_001) as f32 / 1000.0 - 1000.0).collect();
            let mut want = vec![0f32; rows * cols];
            for r in 0..rows {
                for c0 in (0..cols).step_by(128) {
                    let mut v: Vec<f32> = y[r * cols + c0..r * cols + c0 + 128].to_vec();
                    had128_block(&mut v);
                    for j in 0..128 {
                        want[r * cols + c0 + j] = v[j] * 0.08838834764831845f32 * sh[c0 + j];
                    }
                }
            }
            let pb = g.alloc(rows * cols * 4).unwrap();
            g.htod_sync(pb.ptr, &y).unwrap();
            g.launch(kern("t16_post"), wgrid(cols, rows), 128, 0, &[Arg::P(pb.ptr), Arg::P(sb.ptr), Arg::I(cols as i32), Arg::I(rows as i32)]).unwrap();
            let got: Vec<f32> = g.download(pb.ptr, rows * cols).unwrap();
            assert!(got.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()), "t16_post {rows}x{cols}");
            cases += 1;
            // t16_post_gu against t16_post (gate), t16_post (up), swiglu_rows_f16; gate / up GEMM outputs up to +-600
            // (times ~0.02 * 0.088 * 11.3: past the limit of 10 in places)
            let su: Vec<u16> = (0..cols).map(|_| half::f16::from_f32(0.02 * ((rng(&mut seed) % 2001) as f32 / 1000.0 - 1.0)).to_bits()).collect();
            let gate: Vec<f32> = (0..rows * cols).map(|_| (rng(&mut seed) % 1_200_001) as f32 / 1000.0 - 600.0).collect();
            let up: Vec<f32> = (0..rows * cols).map(|_| (rng(&mut seed) % 1_200_001) as f32 / 1000.0 - 600.0).collect();
            let wts: Vec<f32> = (0..rows).map(|_| 0.05 + (rng(&mut seed) % 100) as f32 * 0.003).collect();
            let (gb, ub, sub_, wb, h1, h2) = (g.alloc(rows * cols * 4).unwrap(), g.alloc(rows * cols * 4).unwrap(), g.alloc(cols * 2).unwrap(), g.alloc(rows * 4).unwrap(), g.alloc(rows * cols * 2).unwrap(), g.alloc(rows * cols * 2).unwrap());
            g.htod_sync(sub_.ptr, &su).unwrap();
            g.htod_sync(wb.ptr, &wts).unwrap();
            let lim = 10.0f32;
            for wp in [wb.ptr, 0] {
                g.htod_sync(gb.ptr, &gate).unwrap();
                g.htod_sync(ub.ptr, &up).unwrap();
                g.launch(kern("t16_post_gu"), wgrid(cols, rows), 128, 0, &[Arg::P(gb.ptr), Arg::P(ub.ptr), Arg::P(sb.ptr), Arg::P(sub_.ptr), Arg::P(wp), Arg::P(h1.ptr), Arg::I(cols as i32), Arg::I(rows as i32), Arg::F(lim)]).unwrap();
                g.launch(kern("t16_post"), wgrid(cols, rows), 128, 0, &[Arg::P(gb.ptr), Arg::P(sb.ptr), Arg::I(cols as i32), Arg::I(rows as i32)]).unwrap();
                g.launch(kern("t16_post"), wgrid(cols, rows), 128, 0, &[Arg::P(ub.ptr), Arg::P(sub_.ptr), Arg::I(cols as i32), Arg::I(rows as i32)]).unwrap();
                g.launch(kern("swiglu_rows_f16"), ((cols as u32).div_ceil(256), rows as u32, 1), 256, 0, &[Arg::P(gb.ptr), Arg::P(ub.ptr), Arg::P(wp), Arg::P(h2.ptr), Arg::I(cols as i32), Arg::F(lim)]).unwrap();
                let (a, b): (Vec<u16>, Vec<u16>) = (g.download(h1.ptr, rows * cols).unwrap(), g.download(h2.ptr, rows * cols).unwrap());
                let clipped = g.download::<f32>(gb.ptr, rows * cols).unwrap().iter().filter(|v| v.abs() > lim).count();
                assert!(clipped > 0, "no gate value past the limit");
                assert_eq!(a, b, "t16_post_gu {rows}x{cols} (weights {})", wp != 0);
                cases += 1;
            }
        }
    }
    println!("{cases} cases: warp t16_pre / t16_post == block butterfly, t16_post_gu == t16_post x 2 + swiglu_rows_f16");
}


/// The decode path (t16d_*) of a store with T16 experts, against the f32 reference forward. The int8 activations of
/// the GEMVs (per 256 inputs) leave ~1% RMS error; skipped picks (not resident) contribute 0.
#[test]
fn t16_decode_matches_reference() {
    let g = Gpu::new(0).unwrap();
    let mut seed = 0x0dd5_eed5_1234_5678u64;
    let c = ExpCfg { n_layers: 2, n_experts: 10, inter: 2304, dim: 5120, lim: 10.0 };
    let (gu, dn) = (GType::T16K15, GType::T16K2);
    let mats: Vec<(Vec<u8>, Vec<u8>, Vec<u8>)> = (0..8)
        .map(|_| (random_matrix(gu, c.dim, c.inter, &mut seed), random_matrix(gu, c.dim, c.inter, &mut seed), random_matrix(dn, c.inter, c.dim, &mut seed)))
        .collect();
    // experts 0..8 resident on layer 1; 8 and 9 are not
    let items: Vec<((usize, usize), RawExpert)> = mats.iter().enumerate().map(|(e, m)| ((1, e), RawExpert { gate: &m.0, up: &m.1, down: &m.2, gu, dn })).collect();
    let st = GpuExperts::build(&g, c, &items, true).unwrap();
    let k = 6;
    for t in [1usize, 2] {
        let sel: Vec<i32> = (0..t * k).map(|j| [3, 9, 0, 5, 7, 1, 2, 6, 8, 4, 1, 3][j % 12]).collect();
        let wts: Vec<f32> = (0..t * k).map(|_| 0.05 + (rng(&mut seed) % 100) as f32 * 0.003).collect();
        let x: Vec<f32> = (0..t * c.dim).map(|_| (rng(&mut seed) % 2001) as f32 / 1000.0 - 1.0).collect();
        g.htod_sync(st.sel.ptr, &sel).unwrap();
        g.htod_sync(st.wts.ptr, &wts).unwrap();
        g.htod_sync(st.x.ptr, &x).unwrap();
        st.run_device_fast(&g, 1, st.sel.ptr, st.wts.ptr, k, t, st.x.ptr, st.out.ptr).unwrap();
        let got: Vec<f32> = g.download(st.out.ptr, t * c.dim).unwrap();
        let mut want = vec![0f32; t * c.dim];
        for tt in 0..t {
            let xr = &x[tt * c.dim..(tt + 1) * c.dim];
            for j in 0..k {
                let e = sel[tt * k + j] as usize;
                if e >= mats.len() {
                    continue;
                }
                let m = &mats[e];
                let (gv, uv) = (t16::forward(&m.0, gu, c.dim, c.inter, xr), t16::forward(&m.1, gu, c.dim, c.inter, xr));
                let h: Vec<f32> = gv
                    .iter()
                    .zip(&uv)
                    .map(|(&a, &b)| {
                        let (a, b) = (a.min(c.lim), b.clamp(-c.lim, c.lim));
                        bf16r(a / (1.0 + (-a).exp()) * b * wts[tt * k + j])
                    })
                    .collect();
                let o = t16::forward(&m.2, dn, c.inter, c.dim, &h);
                for r in 0..c.dim {
                    want[tt * c.dim + r] += o[r];
                }
            }
        }
        let e = rel_rms(&got, &want);
        println!("T16 decode T={t}: rms err {e:.2e} of rms (int8 activations)");
        assert!(e < 0.03, "T16 decode vs reference: {e}");
        // a layer with nothing resident gives zeros
        st.run_device_fast(&g, 0, st.sel.ptr, st.wts.ptr, k, t, st.x.ptr, st.out.ptr).unwrap();
        let z: Vec<f32> = g.download(st.out.ptr, t * c.dim).unwrap();
        assert!(z.iter().all(|&v| v == 0.0), "empty layer");
    }
}

/// Bit pattern of the T16 decode output (run_device_fast) over three layouts and T = 1 / 2 / 4, one hash per case and
/// one over all; dsx's kernels print `all cases: 1148e32a0aaa9120` for these inputs.
/// cargo test --release --features cuda --test gpu_t16 -- --nocapture t16_decode_bits
#[test]
fn t16_decode_bits() {
    let g = Gpu::new(0).unwrap();
    let c = ExpCfg { n_layers: 1, n_experts: 8, inter: 2304, dim: 5120, lim: 10.0 };
    let mut all = 0xcbf2_9ce4_8422_2325u64;
    for (gu, dn) in [(GType::T16K15, GType::T16K2), (GType::T16K2, GType::T16K25), (GType::T16K2, GType::T16K2)] {
        let mut seed = 0x5eed_b175_0000_0001u64;
        let mats: Vec<(Vec<u8>, Vec<u8>, Vec<u8>)> = (0..8)
            .map(|_| (random_matrix(gu, c.dim, c.inter, &mut seed), random_matrix(gu, c.dim, c.inter, &mut seed), random_matrix(dn, c.inter, c.dim, &mut seed)))
            .collect();
        let items: Vec<((usize, usize), RawExpert)> = mats.iter().enumerate().map(|(e, m)| ((0, e), RawExpert { gate: &m.0, up: &m.1, down: &m.2, gu, dn })).collect();
        let st = GpuExperts::build(&g, c, &items, true).unwrap();
        let k = 6;
        for t in [1usize, 2, 4] {
            let sel: Vec<i32> = (0..t * k).map(|j| ((j * 5 + j / k) % 8) as i32).collect();
            let wts: Vec<f32> = (0..t * k).map(|_| 0.05 + (rng(&mut seed) % 100) as f32 * 0.003).collect();
            let x: Vec<f32> = (0..t * c.dim).map(|_| (rng(&mut seed) % 2001) as f32 / 1000.0 - 1.0).collect();
            g.htod_sync(st.sel.ptr, &sel).unwrap();
            g.htod_sync(st.wts.ptr, &wts).unwrap();
            g.htod_sync(st.x.ptr, &x).unwrap();
            st.run_device_fast(&g, 0, st.sel.ptr, st.wts.ptr, k, t, st.x.ptr, st.out.ptr).unwrap();
            let got: Vec<f32> = g.download(st.out.ptr, t * c.dim).unwrap();
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            for v in &got {
                h = (h ^ v.to_bits() as u64).wrapping_mul(0x100_0000_01b3);
            }
            all = (all ^ h).wrapping_mul(0x100_0000_01b3);
            assert!(got.iter().any(|&v| v != 0.0) && got.iter().all(|v| v.is_finite()));
            println!("T16 decode bits {gu:?}/{dn:?} T={t}: {h:016x}");
        }
    }
    println!("T16 decode bits, all cases: {all:016x} (dsx: 1148e32a0aaa9120)");
    assert_eq!(all, 0x1148e32a0aaa9120, "T16 decode output differs from dsx's kernels");
}

/// Real dsx-t16 matrices (LUMA_T16_DATA, see tests/t16_real.rs): dequant exact in both layouts; per fetched layer, the
/// decode path over its experts (plus two picks not resident) against the f32 reference and the CPU kernel.
#[test]
fn t16_real_blocks_gpu() {
    use luma::cpu::moe::{CpuMoe, ExpertW};
    let Ok(dir) = std::env::var("LUMA_T16_DATA") else {
        eprintln!("LUMA_T16_DATA not set: skipped");
        return;
    };
    let g = Gpu::new(0).unwrap();
    // (layer, role, expert, type, k, n, bytes)
    let mut mats: Vec<(usize, String, usize, GType, usize, usize, Vec<u8>)> = std::fs::read_dir(&dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .map(|e| e.file_name().into_string().unwrap())
        .filter(|n| n.ends_with(".bin"))
        .map(|name| {
            let f: Vec<&str> = name.trim_end_matches(".bin").split('.').collect();
            let ty = GType::from_id(f[3][1..].parse().unwrap()).unwrap();
            (f[0][1..].parse().unwrap(), f[1].to_string(), f[2][1..].parse().unwrap(), ty, f[4][1..].parse().unwrap(), f[5][1..].parse().unwrap(), std::fs::read(format!("{dir}/{name}")).unwrap())
        })
        .collect();
    mats.sort_by_key(|m| (m.0, m.2, m.1.clone()));
    for m in &mats {
        assert_eq!(dequant_mismatches(&g, m.3, &m.6, m.4, m.5), [0, 0], "l{} {} e{}: dequant_t16_f16 vs decode_inner", m.0, m.1, m.2);
    }
    println!("{} real matrices: dequant_t16_f16 == t16::decode_inner (stored and repacked)", mats.len());
    let cpus: Vec<usize> = std::env::var("LUMA_TEST_CPUS").ok().map(|v| v.split(',').filter_map(|c| c.trim().parse().ok()).collect()).unwrap_or((0..6).collect());
    let mut moe = CpuMoe::new(luma::cpu::pool::Pool::new(&cpus, std::time::Duration::from_millis(1)));
    let mut layers: Vec<usize> = mats.iter().map(|m| m.0).collect();
    layers.dedup();
    let n_layers = layers.iter().max().unwrap() + 1;
    for l in layers {
        let mut ids: Vec<usize> = mats.iter().filter(|m| m.0 == l).map(|m| m.2).collect();
        ids.dedup();
        let get = |e: usize, r: &str| mats.iter().find(|m| m.0 == l && m.2 == e && m.1 == r).unwrap();
        let (dim, inter) = (get(ids[0], "gate").4, get(ids[0], "gate").5);
        let c = ExpCfg { n_layers, n_experts: 384, inter, dim, lim: 10.0 };
        let items: Vec<((usize, usize), RawExpert)> = ids
            .iter()
            .map(|&e| ((l, e), RawExpert { gate: &get(e, "gate").6, up: &get(e, "up").6, down: &get(e, "down").6, gu: get(e, "gate").3, dn: get(e, "down").3 }))
            .collect();
        let st = GpuExperts::build(&g, c, &items, true).unwrap();
        // the fetched experts plus two that are not resident (they contribute 0)
        let k = (ids.len() + 2).min(8);
        let mut pick: Vec<i32> = ids.iter().map(|&e| e as i32).collect();
        pick.extend([2, 3]);
        for t in [1usize, 2] {
            let sel: Vec<i32> = (0..t * k).map(|j| pick[(j + j / k) % k]).collect();
            let wts: Vec<f32> = (0..t * k).map(|j| 0.1 + 0.05 * (j % 4) as f32).collect();
            let x: Vec<f32> = (0..t * dim).map(|i| ((i * 2654435761usize) % 2001) as f32 / 1000.0 * 1.7 - 1.7).collect();
            g.htod_sync(st.sel.ptr, &sel).unwrap();
            g.htod_sync(st.wts.ptr, &wts).unwrap();
            g.htod_sync(st.x.ptr, &x).unwrap();
            st.run_device_fast(&g, l, st.sel.ptr, st.wts.ptr, k, t, st.x.ptr, st.out.ptr).unwrap();
            let got: Vec<f32> = g.download(st.out.ptr, t * dim).unwrap();
            let (mut want, mut cpu) = (vec![0f32; t * dim], vec![0f32; t * dim]);
            for tt in 0..t {
                let xr = &x[tt * dim..(tt + 1) * dim];
                let mut ex = vec![];
                let mut w1 = vec![];
                for j in 0..k {
                    let e = sel[tt * k + j] as usize;
                    if !ids.contains(&e) {
                        continue;
                    }
                    let (gm, um, dm) = (get(e, "gate"), get(e, "up"), get(e, "down"));
                    let (gv, uv) = (t16::forward(&gm.6, gm.3, dim, inter, xr), t16::forward(&um.6, um.3, dim, inter, xr));
                    let h: Vec<f32> = gv.iter().zip(&uv).map(|(&a, &b)| bf16r(luma::cpu::moe::swiglu(a, b, wts[tt * k + j]))).collect();
                    for (o, v) in want[tt * dim..].iter_mut().zip(&t16::forward(&dm.6, dm.3, inter, dim, &h)) {
                        *o += v;
                    }
                    ex.push(ExpertW { gu: gm.3, gate: &gm.6, up: &um.6, dn: dm.3, down: &dm.6, tails: luma::cpu::moe::NO_TAILS });
                    w1.push(wts[tt * k + j]);
                }
                moe.forward(&ex, dim, xr, 1, &w1, &mut cpu[tt * dim..(tt + 1) * dim]);
            }
            let (er, ec) = (rel_rms(&got, &want), rel_rms(&got, &cpu));
            println!("layer {l} ({:?} / {:?}), T={t}, {k} picks: GPU vs f32 reference {er:.2e}, GPU vs CPU kernel {ec:.2e}", get(ids[0], "gate").3, get(ids[0], "down").3);
            assert!(er < 0.03 && ec < 0.02, "layer {l} T {t}: {er} / {ec}");
        }
    }
}

/// Decode speed of one layer's resident experts as run_device_fast runs them (T = 1, K = 6 distinct picks out of 64
/// experts, ~1 GB of weights so no call finds them in L2): T16 against a UD-IQ1_M-like codebook mix, interleaved with
/// pauses (power cap). T16_SPEED_K="gu,dn" bits (default 1.5,2: layers 0-19; 2,2.5: layers 20-39).
/// cargo test --release --features cuda --test gpu_t16 -- --ignored --nocapture t16_decode_speed
#[test]
#[ignore]
fn t16_decode_speed() {
    let g = Gpu::new(0).unwrap();
    let mut seed = 0xfeed_beef_1234_5678u64;
    let c = ExpCfg { n_layers: 1, n_experts: 64, inter: 2304, dim: 5120, lim: 10.0 };
    let iq = |ty: GType, rows: usize, k: usize, seed: &mut u64| -> Vec<u8> {
        let (_, b) = ty.block();
        let mut v: Vec<u8> = (0..ty.row_bytes(k) * rows).map(|_| rng(seed) as u8).collect();
        for blk in v.chunks_exact_mut(b) {
            blk[..2].copy_from_slice(&half::f16::from_f32(0.01).to_le_bytes());
        }
        v
    };
    let mix = [(GType::Iq1S, GType::Iq2Xxs), (GType::Iq2Xxs, GType::Iq2Xs), (GType::Iq1S, GType::Iq2S), (GType::Iq2Xxs, GType::Iq2Xxs)];
    let ks: Vec<f32> = std::env::var("T16_SPEED_K").unwrap_or("1.5,2".into()).split(',').map(|v| v.parse().unwrap()).collect();
    // T16_SPEED_M1=1: the EXL3 mul1 types (m1d_gemv) at the same K instead
    let m1 = std::env::var("T16_SPEED_M1").is_ok_and(|v| !v.is_empty() && v != "0");
    let kty = |k: f32| t16::m1_ty_for_k2((2.0 * k) as usize).filter(|_| m1).unwrap_or_else(|| t16::ty_for_k2((2.0 * k) as usize).unwrap());
    let (tgu, tdn) = (kty(ks[0]), kty(ks[1]));
    println!("trellis store: gate/up {tgu:?}, down {tdn:?}");
    let t16m: Vec<(Vec<u8>, Vec<u8>, Vec<u8>)> = (0..64).map(|_| (random_matrix(tgu, c.dim, c.inter, &mut seed), random_matrix(tgu, c.dim, c.inter, &mut seed), random_matrix(tdn, c.inter, c.dim, &mut seed))).collect();
    let iqm: Vec<(GType, GType, Vec<u8>, Vec<u8>, Vec<u8>)> = (0..64)
        .map(|e| {
            let (gu, dn) = mix[e % mix.len()];
            (gu, dn, iq(gu, c.inter, c.dim, &mut seed), iq(gu, c.inter, c.dim, &mut seed), iq(dn, c.dim, c.inter, &mut seed))
        })
        .collect();
    let st_t16 = GpuExperts::build(&g, c, &t16m.iter().enumerate().map(|(e, m)| ((0, e), RawExpert { gate: &m.0, up: &m.1, down: &m.2, gu: tgu, dn: tdn })).collect::<Vec<_>>(), true).unwrap();
    let st_iq = GpuExperts::build(&g, c, &iqm.iter().enumerate().map(|(e, m)| ((0, e), RawExpert { gate: &m.2, up: &m.3, down: &m.4, gu: m.0, dn: m.1 })).collect::<Vec<_>>(), true).unwrap();
    let calls = 400;
    let sels: Vec<Vec<i32>> = (0..calls).map(|i| (0..6).map(|j| ((i * 7 + j * 11) % 64) as i32).collect()).collect();
    let x: Vec<f32> = (0..c.dim).map(|i| (i % 100) as f32 * 0.01 - 0.5).collect();
    let wts = vec![1.0f32 / 6.0; 6];
    let mut res: Vec<(&str, f64)> = vec![];
    for name in ["T16", "IQ", "IQ", "T16", "T16", "IQ"] {
        std::thread::sleep(std::time::Duration::from_secs(3));
        let st = if name == "T16" { &st_t16 } else { &st_iq };
        g.htod_sync(st.x.ptr, &x).unwrap();
        g.htod_sync(st.wts.ptr, &wts).unwrap();
        let dsel: Vec<Buf> = sels.iter().map(|s| g.upload(s).unwrap()).collect();
        let ev = (g.timed_event().unwrap(), g.timed_event().unwrap());
        st.run_device_fast(&g, 0, dsel[0].ptr, st.wts.ptr, 6, 1, st.x.ptr, st.out.ptr).unwrap();
        g.sync().unwrap();
        g.record(ev.0, false).unwrap();
        for s in &dsel {
            st.run_device_fast(&g, 0, s.ptr, st.wts.ptr, 6, 1, st.x.ptr, st.out.ptr).unwrap();
        }
        g.record(ev.1, false).unwrap();
        g.sync().unwrap();
        let us = g.elapsed_ms(ev.0, ev.1).unwrap() as f64 * 1e3 / calls as f64;
        println!("{name}: {us:.1} us per layer call (6 experts, T = 1)");
        res.push((name, us));
    }
    for n in ["T16", "IQ"] {
        let v: Vec<f64> = res.iter().filter(|r| r.0 == n).map(|r| r.1).collect();
        println!("{n}: mean {:.1} us", v.iter().sum::<f64>() / v.len() as f64);
    }
}

/// A layer holding T16 and codebook experts side by side (mixed builds): its decode output equals the
/// codebook experts' store plus the T16 experts' store, bit for bit (the two paths run on split residency tables and
/// add), and the f32 reference within the int8 activations' error; the codebook half includes MXFP4 experts (the
/// hot-tier mixes: original-FP4 experts in T16 layers). Role-mixed experts are refused by the store (place() keeps
/// them off the GPU).
#[test]
fn t16_mixed_layer_decode() {
    let g = Gpu::new(0).unwrap();
    let mut seed = 0x0bad_cafe_1234_5678u64;
    let c = ExpCfg { n_layers: 1, n_experts: 8, inter: 2304, dim: 5120, lim: 10.0 };
    let iq = |ty: GType, rows: usize, k: usize, seed: &mut u64| -> Vec<u8> {
        let (_, b) = ty.block();
        let mut v: Vec<u8> = (0..ty.row_bytes(k) * rows).map(|_| rng(seed) as u8).collect();
        for blk in v.chunks_exact_mut(b) {
            if ty == GType::Mxfp4 {
                blk[0] = 118 + (rng(seed) % 5) as u8; // E8M0 2^(e - 127): the checkpoint's range
            } else {
                blk[..2].copy_from_slice(&half::f16::from_f32(0.002).to_le_bytes());
            }
        }
        v
    };
    // experts 0-3 T16 (K 2 / 2.5), 4-5 IQ2_XXS / IQ2_XS, 6-7 MXFP4
    let mats: Vec<(GType, GType, Vec<u8>, Vec<u8>, Vec<u8>)> = (0..8)
        .map(|e| {
            if e < 4 {
                (GType::T16K2, GType::T16K25, random_matrix(GType::T16K2, c.dim, c.inter, &mut seed), random_matrix(GType::T16K2, c.dim, c.inter, &mut seed), random_matrix(GType::T16K25, c.inter, c.dim, &mut seed))
            } else if e < 6 {
                (GType::Iq2Xxs, GType::Iq2Xs, iq(GType::Iq2Xxs, c.inter, c.dim, &mut seed), iq(GType::Iq2Xxs, c.inter, c.dim, &mut seed), iq(GType::Iq2Xs, c.dim, c.inter, &mut seed))
            } else {
                (GType::Mxfp4, GType::Mxfp4, iq(GType::Mxfp4, c.inter, c.dim, &mut seed), iq(GType::Mxfp4, c.inter, c.dim, &mut seed), iq(GType::Mxfp4, c.dim, c.inter, &mut seed))
            }
        })
        .collect();
    // f32 reference of one matrix: rows outputs x cols inputs
    let f32mv = |ty: GType, w: &[u8], cols: usize, rows: usize, x: &[f32]| -> Vec<f32> {
        if t16::k2(ty).is_some() {
            return t16::forward(w, ty, cols, rows, x);
        }
        let mut row = vec![0f32; cols];
        w.chunks_exact(ty.row_bytes(cols)).map(|r| {
            dequant_row(ty, r, &mut row);
            row.iter().zip(x).map(|(a, b)| a * b).sum()
        }).collect()
    };
    let items = |sel: &dyn Fn(usize) -> bool| -> Vec<((usize, usize), RawExpert)> {
        mats.iter().enumerate().filter(|(e, _)| sel(*e)).map(|(e, m)| ((0, e), RawExpert { gate: &m.2, up: &m.3, down: &m.4, gu: m.0, dn: m.1 })).collect()
    };
    let all = GpuExperts::build(&g, c, &items(&|_| true), true).unwrap();
    let t16s = GpuExperts::build(&g, c, &items(&|e| e < 4), true).unwrap();
    let iqs = GpuExperts::build(&g, c, &items(&|e| e >= 4), true).unwrap();
    let k = 6;
    for t in [1usize, 2, 4] {
        let sel: Vec<i32> = (0..t * k).map(|j| ((j * 3 + j / k) % 8) as i32).collect();
        let wts: Vec<f32> = (0..t * k).map(|_| 0.05 + (rng(&mut seed) % 100) as f32 * 0.003).collect();
        let x: Vec<f32> = (0..t * c.dim).map(|_| (rng(&mut seed) % 2001) as f32 / 1000.0 - 1.0).collect();
        let run = |st: &GpuExperts| -> Vec<f32> {
            g.htod_sync(st.sel.ptr, &sel).unwrap();
            g.htod_sync(st.wts.ptr, &wts).unwrap();
            g.htod_sync(st.x.ptr, &x).unwrap();
            st.run_device_fast(&g, 0, st.sel.ptr, st.wts.ptr, k, t, st.x.ptr, st.out.ptr).unwrap();
            g.download(st.out.ptr, t * c.dim).unwrap()
        };
        let (m, a, b) = (run(&all), run(&t16s), run(&iqs));
        let want: Vec<f32> = b.iter().zip(&a).map(|(i, t)| i + t).collect();
        assert!(a.iter().any(|&v| v != 0.0) && b.iter().any(|&v| v != 0.0));
        assert!(m.iter().zip(&want).all(|(p, q)| p.to_bits() == q.to_bits()), "T {t}: mixed layer != codebook store + T16 store");
        println!("mixed layer T={t}: codebook + T16 stores bit for bit");
        // the mixed layer (MXFP4 experts included) against the f32 reference
        let mut r = vec![0f32; t * c.dim];
        let mut fp4 = vec![0f32; t * c.dim];
        for tt in 0..t {
            let xr = &x[tt * c.dim..(tt + 1) * c.dim];
            for j in 0..k {
                let e = sel[tt * k + j] as usize;
                let mt = &mats[e];
                let (gv, uv) = (f32mv(mt.0, &mt.2, c.dim, c.inter, xr), f32mv(mt.0, &mt.3, c.dim, c.inter, xr));
                let h: Vec<f32> = gv.iter().zip(&uv).map(|(&a, &b)| bf16r(luma::cpu::moe::swiglu(a, b, wts[tt * k + j]))).collect();
                let o = f32mv(mt.1, &mt.4, c.inter, c.dim, &h);
                for (i, v) in o.iter().enumerate() {
                    r[tt * c.dim + i] += v;
                    if mt.0 == GType::Mxfp4 {
                        fp4[tt * c.dim + i] += v;
                    }
                }
            }
        }
        let e = rel_rms(&m, &r);
        println!("mixed layer T={t}: rms err {e:.2e} of rms vs the f32 reference");
        assert!(e < 0.03, "mixed layer vs reference: {e}");
        // the MXFP4 experts alone: a store of experts 6 and 7 (the others not resident give nothing)
        let f = GpuExperts::build(&g, c, &items(&|e| e >= 6), true).unwrap();
        let got = run(&f);
        let ef = rel_rms(&got, &fp4);
        println!("MXFP4 experts T={t}: rms err {ef:.2e} of rms vs the f32 reference");
        assert!(ef < 0.03, "MXFP4 experts vs reference: {ef}");
    }
    let bad = [((0usize, 0usize), RawExpert { gate: &mats[0].2, up: &mats[0].3, down: &mats[4].4, gu: GType::T16K2, dn: GType::Iq2Xs })];
    assert!(GpuExperts::build(&g, c, &bad, true).is_err(), "a role-mixed expert must be refused");
}

/// MXFP4 experts in prefill (hot-tier mixes: a T16 layer's MXFP4 experts take dequant16 + the f16 GEMM,
/// from the file layout (type 39) or the GPU store's repacked one (2039)): dequant_f16 and dequant_f16_x8 give the CPU
/// reference decoder's values in f16 exactly.
#[test]
fn mxfp4_prefill_dequant() {
    let g = Gpu::new(0).unwrap();
    let mut seed = 0x6a09_e667_f3bc_c908u64;
    let ty = GType::Mxfp4;
    for (rows, k) in [(2304usize, 5120usize), (5120, 2304)] {
        let mut w: Vec<u8> = (0..ty.row_bytes(k) * rows).map(|_| rng(&mut seed) as u8).collect();
        for blk in w.chunks_exact_mut(17) {
            blk[0] = 116 + (rng(&mut seed) % 10) as u8;
        }
        let rb = ty.row_bytes(k);
        let mut wf = vec![0f32; rows * k];
        for r in 0..rows {
            dequant_row(ty, &w[r * rb..(r + 1) * rb], &mut wf[r * k..(r + 1) * k]);
        }
        let src = g.upload(&w).unwrap();
        let rp = g.alloc(w.len()).unwrap();
        repack(&g, ty, src.ptr, rp.ptr, rows, k).unwrap();
        let out = g.alloc(rows * k * 2).unwrap();
        for (id, p) in [(ty as u32 as i32, src.ptr), (repacked_id(ty).unwrap(), rp.ptr)] {
            for (kn, grid) in [("dequant_f16", ((k as u32).div_ceil(256), rows as u32, 1)), ("dequant_f16_x8", (((k / 8) as u32).div_ceil(256), rows as u32, 1))] {
                g.launch(g.kernel(kn).unwrap(), grid, 256, 0, &[Arg::I(id), Arg::P(p), Arg::P(0), Arg::P(out.ptr), Arg::I(rows as i32), Arg::I(k as i32)]).unwrap();
                let v: Vec<u16> = g.download(out.ptr, rows * k).unwrap();
                let bad = wf.iter().zip(&v).filter(|(x, y)| half::f16::from_f32(**x).to_bits() != **y).count();
                println!("MXFP4 {rows}x{k} type {id} {kn}: {bad} values differ from the reference");
                assert_eq!(bad, 0, "MXFP4 {rows}x{k} type {id} {kn}");
            }
        }
    }
}
