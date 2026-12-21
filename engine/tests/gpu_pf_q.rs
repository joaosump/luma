#![cfg(feature = "cuda")]
//! LUMA_PF_Q_BF16 exactness: `q_post_rope_bf16` against `qwp_f16_f32 + t16_post_ld_v4 + rope_pos + bf16`, and
//! `sparse_attn_tc_fast_qbf16` against `sparse_attn_tc_fast`.
use luma::gpu::*;

fn rng(seed: &mut u64) -> u64 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    *seed
}

fn rand_f32(seed: &mut u64) -> f32 {
    (rng(seed) % 2001) as f32 / 1000.0 - 1.0
}

/// rows * cols random f16 values (bits) with magnitudes near 1
fn rand_f16(seed: &mut u64, n: usize) -> Vec<u16> {
    (0..n).map(|_| half::f16::from_f32(rand_f32(seed)).to_bits()).collect()
}

#[test]
fn q_post_rope_bf16_matches_old_chain() {
    let g = Gpu::new(0).unwrap();
    let k = |n: &str| g.kernel(n).unwrap();
    let mut seed = 0x1234_5678_9abc_def0u64;
    let (hd, rd) = (512usize, 64usize);
    let pos_vals = [0i32, 1, 7, 65536, 1_048_575];
    for (rows, heads) in [(1usize, 4usize), (5, 4), (17, 4), (3, 64), (512, 64)] {
        let cols = heads * hd;
        let n = rows * cols;
        let scratch_bits = rand_f16(&mut seed, n);
        let svh_bits: Vec<u16> = (0..cols)
            .map(|_| half::f16::from_f32(0.02 * (1.0 + (rng(&mut seed) % 1000) as f32 / 1000.0)).to_bits())
            .collect();
        // rope theta 10000 / 160000 like the two tables; frequencies in [1e-5, 1]
        let theta = if heads % 8 == 0 { 160000.0f32 } else { 10000.0f32 };
        let freqs: Vec<f32> = (0..rd / 2).map(|i| theta.powf(-2.0 * i as f32 / rd as f32)).collect();
        let pos: Vec<i32> = (0..rows).map(|r| pos_vals[r % pos_vals.len()] + (r as i32 % 97)).collect();

        let scratch = g.alloc(n * 2).unwrap();
        let svh = g.alloc(cols * 2).unwrap();
        let fb = g.alloc(freqs.len() * 4).unwrap();
        let pb = g.alloc(rows * 4).unwrap();
        g.htod_sync(scratch.ptr, &scratch_bits).unwrap();
        g.htod_sync(svh.ptr, &svh_bits).unwrap();
        g.htod_sync(fb.ptr, &freqs).unwrap();
        g.htod_sync(pb.ptr, &pos).unwrap();

        // old chain: qwp_f16_f32 -> t16_post_ld_v4 -> rope_pos, then bf16 via store_bf16
        let qf = g.alloc(n * 4).unwrap();
        g.launch(k("qwp_f16_f32"), ((cols as u32).div_ceil(256), rows as u32, 1), 256, 0,
            &[Arg::P(scratch.ptr), Arg::I(cols as i32), Arg::P(qf.ptr), Arg::I(cols as i32), Arg::I(cols as i32)]).unwrap();
        let wgrid = ((cols / 128 * rows) as u32).div_ceil(4);
        g.launch(k("t16_post_ld_v4"), (wgrid, 1, 1), 128, 0,
            &[Arg::P(qf.ptr), Arg::I(cols as i32), Arg::P(svh.ptr), Arg::I(cols as i32), Arg::I(rows as i32)]).unwrap();
        g.launch(k("rope_pos"), (rows as u32, 1, 1), 256, 0,
            &[Arg::P(qf.ptr), Arg::P(fb.ptr), Arg::I(heads as i32), Arg::I(hd as i32), Arg::I(rd as i32),
              Arg::I(cols as i32), Arg::P(pb.ptr), Arg::I(0)]).unwrap();
        let qbf_old = g.alloc(n * 2).unwrap();
        g.launch(k("store_bf16"), ((n as u32).div_ceil(256), 1, 1), 256, 0,
            &[Arg::P(qf.ptr), Arg::P(qbf_old.ptr), Arg::I(n as i32)]).unwrap();

        // fused epilogue
        let qbf_new = g.alloc(n * 2).unwrap();
        g.launch(k("q_post_rope_bf16"), (wgrid, 1, 1), 128, 0,
            &[Arg::P(scratch.ptr), Arg::I(cols as i32), Arg::P(svh.ptr), Arg::P(fb.ptr), Arg::P(pb.ptr),
              Arg::P(qbf_new.ptr), Arg::I(rows as i32), Arg::I(cols as i32), Arg::I(cols as i32),
              Arg::I(hd as i32), Arg::I(rd as i32)]).unwrap();

        let old: Vec<u16> = g.download(qbf_old.ptr, n).unwrap();
        let new: Vec<u16> = g.download(qbf_new.ptr, n).unwrap();
        let bad: Vec<usize> = old.iter().zip(&new).enumerate().filter_map(|(i, (a, b))| (a != b).then_some(i)).collect();
        if !bad.is_empty() {
            let samples: Vec<String> = bad.iter().take(8).map(|&i| {
                let (r, c) = (i / cols, i % cols);
                format!("row {r} col {c} (dim {} head {} pos {}): old {:#06x} new {:#06x}", c % hd, c / hd, pos[r], old[i], new[i])
            }).collect();
            panic!("q_post_rope_bf16 {rows}x{cols}: {} of {n} bf16 outputs differ: {}", bad.len(), samples.join("; "));
        }
    }
}

#[test]
fn sparse_attn_fast_bf16q_matches_f32q() {
    let g = Gpu::new(0).unwrap();
    let k = |n: &str| g.kernel(n).unwrap();
    let mut seed = 0xfeed_face_cafe_beefu64;
    let (t, nh, hd) = (5usize, 64usize, 512usize);
    let (w, kk) = (128usize, 32usize);
    // q in bf16-exact f32, and the same values packed as bf16 pairs
    let qbits: Vec<u16> = (0..t * nh * hd).map(|_| half::bf16::from_f32(rand_f32(&mut seed)).to_bits()).collect();
    let qf: Vec<f32> = qbits.iter().map(|&b| half::bf16::from_bits(b).to_f32()).collect();
    let qb = g.alloc(t * nh * hd * 4).unwrap();
    let qbf = g.alloc(t * nh * hd * 2).unwrap();
    let qbuf = g.upload(&qf).unwrap();
    let qbfbuf = g.upload(&qbits).unwrap();
    let _ = (qb, qbf);
    let win: Vec<u16> = (0..w * hd).map(|_| half::bf16::from_f32(rand_f32(&mut seed) * 0.5).to_bits()).collect();
    let winbuf = g.upload(&win).unwrap();
    let win_idx: Vec<i32> = (0..t * w).map(|i| if rng(&mut seed) % 11 == 0 { -1 } else { (i % w) as i32 }).collect();
    let wibuf = g.upload(&win_idx).unwrap();
    let comp: Vec<u8> = (0..kk * 288)
        .map(|i| if i % 288 >= 256 { 0x38 } else { rng(&mut seed) as u8 })
        .collect();
    let compbuf = g.upload(&comp).unwrap();
    let comp_idx: Vec<i32> = (0..t * kk).map(|i| if rng(&mut seed) % 13 == 0 { -1 } else { (i % kk) as i32 }).collect();
    let cibuf = g.upload(&comp_idx).unwrap();
    let sinks: Vec<f32> = (0..nh).map(|_| rand_f32(&mut seed)).collect();
    let sbuf = g.upload(&sinks).unwrap();
    let o_old = g.alloc(t * nh * hd * 4).unwrap();
    let o_new = g.alloc(t * nh * hd * 4).unwrap();
    let smem = 2 * 32 * 512 * 2 + 4 * 32 * (32 + 4) * 4 + 2 * 32 * (32 + 8) * 2 + 64 * 4 + 8 * 4 + (w + kk) * 4;
    let ka = k("sparse_attn_tc_fast");
    let kb = k("sparse_attn_tc_fast_qbf16");
    g.set_smem(ka, 99 * 1024).unwrap();
    g.set_smem(kb, 99 * 1024).unwrap();
    let args_common = |q: u64, o: u64| -> Vec<Arg> {
        vec![
            Arg::P(q), Arg::P(winbuf.ptr), Arg::P(wibuf.ptr), Arg::I(w as i32), Arg::P(compbuf.ptr), Arg::P(cibuf.ptr),
            Arg::I(kk as i32), Arg::P(sbuf.ptr), Arg::P(o), Arg::I(nh as i32), Arg::I(hd as i32), Arg::F(1.0 / (hd as f32).sqrt()),
        ]
    };
    g.launch(ka, (t as u32, (nh / 32) as u32, 1), 256, smem as u32, &args_common(qbuf.ptr, o_old.ptr)).unwrap();
    g.launch(kb, (t as u32, (nh / 32) as u32, 1), 256, smem as u32, &args_common(qbfbuf.ptr, o_new.ptr)).unwrap();
    let old: Vec<u32> = g.download(o_old.ptr, t * nh * hd).unwrap();
    let new: Vec<u32> = g.download(o_new.ptr, t * nh * hd).unwrap();
    let bad = old.iter().zip(&new).filter(|(a, b)| a != b).count();
    assert_eq!(bad, 0, "sparse_attn_tc_fast_qbf16: {bad} of {} outputs differ", old.len());
}


#[test]
fn sparse_attn_fast_qbf16_h64_matches_qbf16() {
    let g = Gpu::new(0).unwrap();
    if g.arch < 100 {
        eprintln!("skipping sparse_attn_tc_fast_qbf16_h64 on sm_{}", g.arch);
        return;
    }
    let k = |n: &str| g.kernel(n).unwrap();
    let kb = k("sparse_attn_tc_fast_qbf16");
    let kh = k("sparse_attn_tc_fast_qbf16_h64");
    g.set_smem(kb, luma::attn::MAX_SMEM).unwrap();
    g.set_smem(kh, luma::attn::MAX_SMEM).unwrap();
    let mut seed = 0x1357_9bdf_2468_ace0u64;
    let (nh, hd) = (64usize, 512usize);
    for (t, w, kk) in [(5usize, 128usize, 32usize), (4, 100, 37), (3, 128, 0), (3, 128, 2048)] {
        let qbits: Vec<u16> = (0..t * nh * hd).map(|_| half::bf16::from_f32(rand_f32(&mut seed)).to_bits()).collect();
        let qbfbuf = g.upload(&qbits).unwrap();
        let win: Vec<u16> = (0..w * hd).map(|_| half::bf16::from_f32(rand_f32(&mut seed) * 0.5).to_bits()).collect();
        let winbuf = g.upload(&win).unwrap();
        let win_idx: Vec<i32> = (0..t * w).map(|i| if rng(&mut seed) % 11 == 0 { -1 } else { (i % w) as i32 }).collect();
        let wibuf = g.upload(&win_idx).unwrap();
        let comp_len = kk.max(1) * 288;
        let comp: Vec<u8> = (0..comp_len).map(|i| if i % 288 >= 256 { 0x38 } else { rng(&mut seed) as u8 }).collect();
        let compbuf = g.upload(&comp).unwrap();
        let comp_idx: Vec<i32> = (0..t * kk.max(1)).map(|i| if kk == 0 || rng(&mut seed) % 13 == 0 { -1 } else { (i % kk) as i32 }).collect();
        let cibuf = g.upload(&comp_idx).unwrap();
        let sinks: Vec<f32> = (0..nh).map(|_| rand_f32(&mut seed)).collect();
        let sbuf = g.upload(&sinks).unwrap();
        let o_old = g.alloc(t * nh * hd * 4).unwrap();
        let o_new = g.alloc(t * nh * hd * 4).unwrap();
        let smem_b = luma::attn::smem_bytes(w + kk);
        let smem_h = luma::attn::smem_bytes_h64(w + kk);
        let args = |o: u64| -> Vec<Arg> {
            vec![
                Arg::P(qbfbuf.ptr), Arg::P(winbuf.ptr), Arg::P(wibuf.ptr), Arg::I(w as i32),
                Arg::P(if kk > 0 { compbuf.ptr } else { 0 }), Arg::P(cibuf.ptr), Arg::I(kk as i32),
                Arg::P(sbuf.ptr), Arg::P(o), Arg::I(nh as i32), Arg::I(hd as i32), Arg::F(1.0 / (hd as f32).sqrt()),
            ]
        };
        g.launch(kb, (t as u32, (nh / 32) as u32, 1), 256, smem_b as u32, &args(o_old.ptr)).unwrap();
        g.launch(kh, (t as u32, 1, 1), 512, smem_h as u32, &args(o_new.ptr)).unwrap();
        let old: Vec<u32> = g.download(o_old.ptr, t * nh * hd).unwrap();
        let new: Vec<u32> = g.download(o_new.ptr, t * nh * hd).unwrap();
        let bad = old.iter().zip(&new).filter(|(a, b)| a != b).count();
        assert_eq!(bad, 0, "sparse_attn_tc_fast_qbf16_h64 (t={t} w={w} k={kk}): {bad} of {} outputs differ", old.len());
    }
}

#[test]
fn t16_post_f16_direct_matches_qwp() {
    let g = Gpu::new(0).unwrap();
    let k = |n: &str| g.kernel(n).unwrap();
    let mut seed = 0xabcd_ef01_2345_6789u64;
    let (rows, inter, d) = (19usize, 1536usize, 4096usize);
    let wgrid = |cols: usize, r: usize| (((cols / 128 * r) as u32).div_ceil(4), 1, 1);

    // 1. t16_post_gu_pre_f16 vs qwp_f16_f32 + t16_post_gu_pre
    let g_h = rand_f16(&mut seed, rows * inter);
    let u_h = rand_f16(&mut seed, rows * inter);
    let sg_h = rand_f16(&mut seed, inter);
    let su_h = rand_f16(&mut seed, inter);
    let sd_h = rand_f16(&mut seed, inter);
    let w_f: Vec<f32> = (0..rows).map(|_| rand_f32(&mut seed).abs() + 0.1).collect();
    let (bg, bu, bsg, bsu, bsd, bw) = (
        g.upload(&g_h).unwrap(), g.upload(&u_h).unwrap(), g.upload(&sg_h).unwrap(),
        g.upload(&su_h).unwrap(), g.upload(&sd_h).unwrap(), g.upload(&w_f).unwrap(),
    );
    let gf = g.alloc(rows * inter * 4).unwrap();
    let uf = g.alloc(rows * inter * 4).unwrap();
    let h_old = g.alloc(rows * inter * 2).unwrap();
    let h_new = g.alloc(rows * inter * 2).unwrap();
    g.launch(k("qwp_f16_f32"), ((inter as u32).div_ceil(256), rows as u32, 1), 256, 0,
        &[Arg::P(bg.ptr), Arg::I(inter as i32), Arg::P(gf.ptr), Arg::I(inter as i32), Arg::I(inter as i32)]).unwrap();
    g.launch(k("qwp_f16_f32"), ((inter as u32).div_ceil(256), rows as u32, 1), 256, 0,
        &[Arg::P(bu.ptr), Arg::I(inter as i32), Arg::P(uf.ptr), Arg::I(inter as i32), Arg::I(inter as i32)]).unwrap();
    g.launch(k("t16_post_gu_pre"), wgrid(inter, rows), 128, 0,
        &[Arg::P(gf.ptr), Arg::P(uf.ptr), Arg::P(bsg.ptr), Arg::P(bsu.ptr), Arg::P(bsd.ptr), Arg::P(bw.ptr),
          Arg::P(h_old.ptr), Arg::I(inter as i32), Arg::I(rows as i32), Arg::F(7.0)]).unwrap();
    g.launch(k("t16_post_gu_pre_f16"), wgrid(inter, rows), 128, 0,
        &[Arg::P(bg.ptr), Arg::P(bu.ptr), Arg::P(bsg.ptr), Arg::P(bsu.ptr), Arg::P(bsd.ptr), Arg::P(bw.ptr),
          Arg::P(h_new.ptr), Arg::I(inter as i32), Arg::I(rows as i32), Arg::F(7.0)]).unwrap();
    let ho: Vec<u16> = g.download(h_old.ptr, rows * inter).unwrap();
    let hn: Vec<u16> = g.download(h_new.ptr, rows * inter).unwrap();
    assert_eq!(ho, hn, "t16_post_gu_pre_f16 mismatch");

    // 2. t16_post_scatter_add_f16 vs qwp_f16_f32 + t16_post_scatter_add
    let y_h = rand_f16(&mut seed, rows * d);
    let sv_h = rand_f16(&mut seed, d);
    let ridx: Vec<i32> = (0..rows).map(|i| (i * 2) as i32).collect();
    let init_out: Vec<f32> = (0..rows * 2 * d).map(|_| rand_f32(&mut seed)).collect();
    let (by, bsv, br) = (g.upload(&y_h).unwrap(), g.upload(&sv_h).unwrap(), g.upload(&ridx).unwrap());
    let yf = g.alloc(rows * d * 4).unwrap();
    let out_old = g.upload(&init_out).unwrap();
    let out_new = g.upload(&init_out).unwrap();
    g.launch(k("qwp_f16_f32"), ((d as u32).div_ceil(256), rows as u32, 1), 256, 0,
        &[Arg::P(by.ptr), Arg::I(d as i32), Arg::P(yf.ptr), Arg::I(d as i32), Arg::I(d as i32)]).unwrap();
    g.launch(k("t16_post_scatter_add"), wgrid(d, rows), 128, 0,
        &[Arg::P(yf.ptr), Arg::P(bsv.ptr), Arg::P(br.ptr), Arg::P(out_old.ptr), Arg::I(d as i32), Arg::I(rows as i32)]).unwrap();
    g.launch(k("t16_post_scatter_add_f16"), wgrid(d, rows), 128, 0,
        &[Arg::P(by.ptr), Arg::P(bsv.ptr), Arg::P(br.ptr), Arg::P(out_new.ptr), Arg::I(d as i32), Arg::I(rows as i32)]).unwrap();
    let oo: Vec<u32> = g.download(out_old.ptr, rows * 2 * d).unwrap();
    let on: Vec<u32> = g.download(out_new.ptr, rows * 2 * d).unwrap();
    assert_eq!(oo, on, "t16_post_scatter_add_f16 mismatch");

    // 3. t16_post_ld_f16 / t16_post_ld_f16_v4 vs qwp_f16_f32 + t16_post_ld / t16_post_ld_v4
    let ldy = d + 16;
    let ld_old = g.alloc(rows * ldy * 4).unwrap();
    let ld_new = g.alloc(rows * ldy * 4).unwrap();
    g.memset(ld_old.ptr, rows * ldy * 4).unwrap();
    g.memset(ld_new.ptr, rows * ldy * 4).unwrap();
    g.launch(k("qwp_f16_f32"), ((d as u32).div_ceil(256), rows as u32, 1), 256, 0,
        &[Arg::P(by.ptr), Arg::I(d as i32), Arg::P(ld_old.ptr), Arg::I(ldy as i32), Arg::I(d as i32)]).unwrap();
    g.launch(k("t16_post_ld_v4"), wgrid(d, rows), 128, 0,
        &[Arg::P(ld_old.ptr), Arg::I(ldy as i32), Arg::P(bsv.ptr), Arg::I(d as i32), Arg::I(rows as i32)]).unwrap();
    g.launch(k("t16_post_ld_f16_v4"), wgrid(d, rows), 128, 0,
        &[Arg::P(by.ptr), Arg::P(ld_new.ptr), Arg::I(ldy as i32), Arg::P(bsv.ptr), Arg::I(d as i32), Arg::I(rows as i32)]).unwrap();
    let lo: Vec<u32> = g.download(ld_old.ptr, rows * ldy).unwrap();
    let ln: Vec<u32> = g.download(ld_new.ptr, rows * ldy).unwrap();
    assert_eq!(lo, ln, "t16_post_ld_f16_v4 mismatch");

    let ldy_odd = d + 3;
    let ld_old2 = g.alloc(rows * ldy_odd * 4).unwrap();
    let ld_new2 = g.alloc(rows * ldy_odd * 4).unwrap();
    g.memset(ld_old2.ptr, rows * ldy_odd * 4).unwrap();
    g.memset(ld_new2.ptr, rows * ldy_odd * 4).unwrap();
    g.launch(k("qwp_f16_f32"), ((d as u32).div_ceil(256), rows as u32, 1), 256, 0,
        &[Arg::P(by.ptr), Arg::I(d as i32), Arg::P(ld_old2.ptr), Arg::I(ldy_odd as i32), Arg::I(d as i32)]).unwrap();
    g.launch(k("t16_post_ld"), wgrid(d, rows), 128, 0,
        &[Arg::P(ld_old2.ptr), Arg::I(ldy_odd as i32), Arg::P(bsv.ptr), Arg::I(d as i32), Arg::I(rows as i32)]).unwrap();
    g.launch(k("t16_post_ld_f16"), wgrid(d, rows), 128, 0,
        &[Arg::P(by.ptr), Arg::P(ld_new2.ptr), Arg::I(ldy_odd as i32), Arg::P(bsv.ptr), Arg::I(d as i32), Arg::I(rows as i32)]).unwrap();
    let lo2: Vec<u32> = g.download(ld_old2.ptr, rows * ldy_odd).unwrap();
    let ln2: Vec<u32> = g.download(ld_new2.ptr, rows * ldy_odd).unwrap();
    assert_eq!(lo2, ln2, "t16_post_ld_f16 mismatch");
}

#[test]
fn engram_gate_t_f16_matches_f32() {
    let g = Gpu::new(0).unwrap();
    let k = |n: &str| g.kernel(n).unwrap();
    let mut seed = 0x3141_5926_5358_9793u64;
    let (t, d) = (13usize, 4096usize);
    let h_init: Vec<f32> = (0..t * 4 * d).map(|_| rand_f32(&mut seed)).collect();
    let kv_f16 = rand_f16(&mut seed, t * 5 * d);
    let qk: Vec<f32> = (0..4 * d).map(|_| rand_f32(&mut seed) * 0.5 + 0.5).collect();

    let bh_old = g.upload(&h_init).unwrap();
    let bh_new = g.upload(&h_init).unwrap();
    let bkv_f16 = g.upload(&kv_f16).unwrap();
    let bkv_f32 = g.alloc(t * 5 * d * 4).unwrap();
    let bqk = g.upload(&qk).unwrap();

    g.launch(k("qwp_f16_f32"), (((5 * d) as u32).div_ceil(256), t as u32, 1), 256, 0,
        &[Arg::P(bkv_f16.ptr), Arg::I((5 * d) as i32), Arg::P(bkv_f32.ptr), Arg::I((5 * d) as i32), Arg::I((5 * d) as i32)]).unwrap();
    g.launch(k("engram_gate_t"), (4, t as u32, 1), 256, 0,
        &[Arg::P(bh_old.ptr), Arg::P(bkv_f32.ptr), Arg::P(bqk.ptr), Arg::I(d as i32), Arg::F(1e-6)]).unwrap();
    g.launch(k("engram_gate_t_f16"), (4, t as u32, 1), 256, 0,
        &[Arg::P(bh_new.ptr), Arg::P(bkv_f16.ptr), Arg::P(bqk.ptr), Arg::I(d as i32), Arg::F(1e-6)]).unwrap();

    let old: Vec<u32> = g.download(bh_old.ptr, t * 4 * d).unwrap();
    let new: Vec<u32> = g.download(bh_new.ptr, t * 4 * d).unwrap();
    let bad = old.iter().zip(&new).filter(|(a, b)| a != b).count();
    assert_eq!(bad, 0, "engram_gate_t_f16: {bad} of {} differ", old.len());
}
