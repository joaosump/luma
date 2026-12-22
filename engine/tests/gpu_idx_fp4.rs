#![cfg(feature = "cuda")]
//! LUMA_PF_IDX_FP4: the indexer's scores on sm_120a's block-scaled FP4 tensor cores (sm120a.cu) against the int8 kernel's.
use luma::gpu::*;

const H: usize = 32;
const DIM: usize = 128;

struct Rng(u64);
impl Rng {
    fn n(&mut self, m: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 20) % m
    }
    /// `rows` x 128 MXFP4 codes and their blocks' units as mxfp4_codes_f32 writes them, a few blocks all zero; the units
    /// over `spread` powers of two
    fn codes(&mut self, rows: usize, spread: u64) -> (Vec<i8>, Vec<f32>) {
        const MAG: [i8; 8] = [0, 1, 2, 3, 4, 6, 8, 12];
        let (mut c, mut u) = (vec![0i8; rows * DIM], vec![0f32; rows * DIM / 32]);
        for (b, u) in c.chunks_exact_mut(32).zip(&mut u) {
            *u = 0.5f32.powi(2 + self.n(spread) as i32);
            if self.n(50) == 0 {
                *u = 2f32.powi(-126);
                continue;
            }
            for v in b.iter_mut() {
                *v = MAG[self.n(8) as usize] * if self.n(2) == 0 { 1 } else { -1 };
            }
            b[self.n(32) as usize] = 12;
        }
        (c, u)
    }
}

#[test]
fn indexer_scores_are_the_int8_kernels() {
    let g = Gpu::new(0).unwrap();
    let Some([pack, score, tree]) = ["mxfp4_pack", "indexer_score_mxfp4", "indexer_score_mxfp4_tree"].map(|n| g.kernel_120a(n).unwrap()).into_iter().collect::<Option<Vec<_>>>().map(|v| [v[0], v[1], v[2]]) else {
        eprintln!("GPU 0 is not compute capability 12.0: skipped");
        return;
    };
    let int8 = g.kernel("indexer_score_i8").unwrap();
    let mut r = Rng(0x9e37_79b9_7f4a_7c15);
    // keys and queries: whole and partial blocks, visible prefixes that end inside a block, before a block and at zero.
    // Units over 6 powers of two on both sides keep a head's sum in f32's 24 bits (13 of a block's sum, 10 of the units');
    // over 12, some scores may round otherwise
    for (n, t, step, spread) in [(1usize, 1usize, 0usize, 6u64), (63, 3, 9, 6), (64, 16, 1, 6), (1000, 17, 60, 6), (4097, 256, 1, 6), (70_001, 256, 1, 6), (20_000, 40, 500, 6), (20_000, 40, 500, 12)] {
        let ((qc, qu), (kc, ku)) = (r.codes(t * H, spread), r.codes(n, spread));
        let w: Vec<f32> = (0..t * H).map(|_| (r.n(1 << 20) as f32 / (1 << 20) as f32 - 0.3) * 0.02).collect();
        let vis: Vec<i32> = (0..t).map(|i| n.saturating_sub((t - 1 - i) * step) as i32).collect();
        let (qc, qu, kc, ku, w, vis) = (g.upload(&qc).unwrap(), g.upload(&qu).unwrap(), g.upload(&kc).unwrap(), g.upload(&ku).unwrap(), g.upload(&w).unwrap(), g.upload(&vis).unwrap());
        let out: Vec<Buf> = (0..3).map(|_| g.alloc_zeroed(t * n * 4).unwrap()).collect();
        let (q4, qs) = (g.alloc(t * H * 64).unwrap(), g.alloc(t * H * 4).unwrap());
        let (gx, qn) = ((n as u32).div_ceil(64), 16usize);
        let (nn, tt) = (Arg::I(n as i32), Arg::I(t as i32));
        g.launch(int8, (gx, (t as u32).div_ceil(16), 1), 128, 0, &[Arg::P(qc.ptr), Arg::P(qu.ptr), Arg::P(kc.ptr), Arg::P(ku.ptr), Arg::P(w.ptr), Arg::P(out[0].ptr), Arg::P(vis.ptr), nn, tt, Arg::P(0), Arg::P(0), Arg::I(8)]).unwrap();
        g.launch(pack, (((t * H) as u32).div_ceil(16), 1, 1), 256, 0, &[Arg::P(qc.ptr), Arg::P(qu.ptr), Arg::P(q4.ptr), Arg::P(qs.ptr), Arg::I((t * H) as i32)]).unwrap();
        for (k, o) in [(score, &out[1]), (tree, &out[2])] {
            g.launch(k, (gx, (t as u32).div_ceil(qn as u32), 1), 256, 0, &[Arg::P(q4.ptr), Arg::P(qs.ptr), Arg::P(kc.ptr), Arg::P(ku.ptr), Arg::P(w.ptr), Arg::P(o.ptr), Arg::P(vis.ptr), nn, tt, Arg::I(qn as i32)]).unwrap();
        }
        let o: Vec<Vec<f32>> = out.iter().map(|b| g.download(b.ptr, t * n).unwrap()).collect();
        let bad = o[0].iter().zip(&o[1]).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        assert!(bad == 0 || spread > 6, "{n} keys x {t} queries: {bad} scores differ");
        let top = o[0].iter().filter(|v| v.is_finite()).fold(0f32, |m, v| m.max(v.abs()));
        for (fp4, name) in [(&o[1], "head-order"), (&o[2], "tree")] {
            let far = fp4.iter().zip(&o[0]).filter(|(a, b)| a != b && !((*a - *b).abs() <= 1e-5 * top)).count();
            assert_eq!(far, 0, "{n} keys x {t} queries: {far} {name} scores off by more than rounding");
        }
        assert!(o[0].iter().any(|v| v.is_finite() && *v != 0.0) || n < 64);
    }
}
