#![cfg(feature = "cuda")]
//! repack_bytes (one thread per byte, experts.rs repack for IQ3_XXS / IQ2_S / IQ4_NL) writes exactly repack_expert's
//! layout: both kernels on the same random blocks, qwen4exp's expert shapes (gate/up 640 x 2560, down 2560 x 640).
use luma::gpu::*;

#[test]
fn repack_bytes_matches_repack_expert() {
    let g = Gpu::new(0).unwrap();
    let (old, new) = (g.kernel("repack_expert").unwrap(), g.kernel("repack_bytes").unwrap());
    // (ggml type, block elements, block bytes, rows, k)
    for (ty, el, by, rows, k) in [(18, 256, 98, 640, 2560), (22, 256, 82, 640, 2560), (20, 32, 18, 2560, 640), (18, 256, 98, 2560, 768)] {
        let n = rows * k / el * by;
        let mut x = 0x9e37_79b9_7f4a_7c15u64 ^ ty as u64;
        let src: Vec<u8> = (0..n)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                x as u8
            })
            .collect();
        let s = g.upload(&src).unwrap();
        let (a, b) = (g.alloc_zeroed(n).unwrap(), g.alloc_zeroed(n).unwrap());
        let args = |d: u64| [Arg::I(ty), Arg::P(s.ptr), Arg::P(d), Arg::I(rows as i32), Arg::I(k as i32)];
        let threads_old = rows * k / if ty == 20 { 32 } else { 256 };
        g.launch(old, ((threads_old as u32).div_ceil(256), 1, 1), 256, 0, &args(a.ptr)).unwrap();
        g.launch(new, ((n as u32).div_ceil(256), 1, 1), 256, 0, &args(b.ptr)).unwrap();
        g.sync().unwrap();
        let (va, vb): (Vec<u8>, Vec<u8>) = (g.download(a.ptr, n).unwrap(), g.download(b.ptr, n).unwrap());
        let diff = va.iter().zip(&vb).filter(|(p, q)| p != q).count();
        eprintln!("type {ty} {rows} x {k}: {n} bytes, {diff} differ");
        assert_eq!(diff, 0, "type {ty}: repack_bytes differs from repack_expert");
    }
}
