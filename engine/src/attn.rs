//! Prefill attention on tensor cores: launch helper for `sparse_attn_tc` / `sparse_attn_tc_fast` (luma.cu).
//! `sparse_attn` stays for decode (T = 1) and as the reference. T = 4096 on the 5090: 22.2 -> 4.2 ms (fast: 2.6 ms).
use crate::gpu::{Arg, Gpu, Kernel};
use anyhow::{Result, ensure};

/// rows per smem tile (TC_NT in luma.cu)
const NT: usize = 32;
/// opt-in dynamic smem limit per block on sm_86 and sm_120
pub const MAX_SMEM: usize = 99 * 1024;

/// dynamic smem for `rows` = W + K candidate rows per token: 2 row tiles, partial scores, P (hi, lo), corr/l, scan, row list
pub fn smem_bytes(rows: usize) -> usize {
    2 * NT * 512 * 2 + 4 * 32 * (NT + 4) * 4 + 2 * 32 * (NT + 8) * 2 + 64 * 4 + 8 * 4 + rows * 4
}

/// dynamic smem for the 64-head single-block kernel (`sparse_attn_tc_fast_qbf16_h64`, sm_120+)
pub fn smem_bytes_h64(rows: usize) -> usize {
    NT * 512 * 2 + 2 * NT * 288 + 2 * 4 * 32 * (NT + 1) * 4 + 2 * 32 * (NT + 8) * 2 + 128 * 4 + 16 * 4 + rows * 4
}

pub struct SparseAttnTc {
    k: Kernel,
    kf: Kernel,
    /// sparse_attn_tc_fast reading a bf16 q buffer (LUMA_PF_Q_BF16)
    kfq: Kernel,
    /// single-block 64-head fast kernel on sm_120+ (LUMA_PF_ATTN_H64)
    kfq64: Kernel,
    /// use sparse_attn_tc_fast: q and p as single bf16 (2x fewer mma, ~bf16-level error on peaky softmax)
    pub fast: bool,
    /// use the 64-head single-block kernel on sm_120+ when nh == 64 and rows fit in MAX_SMEM
    h64: bool,
}

impl SparseAttnTc {
    /// looks the kernels up and raises their dynamic smem limit (once per Gpu)
    pub fn new(g: &Gpu) -> Result<Self> {
        let (k, kf) = (g.kernel("sparse_attn_tc")?, g.kernel("sparse_attn_tc_fast")?);
        let kfq = g.kernel("sparse_attn_tc_fast_qbf16")?;
        let kfq64 = g.kernel("sparse_attn_tc_fast_qbf16_h64")?;
        g.set_smem(k, MAX_SMEM)?;
        g.set_smem(kf, MAX_SMEM)?;
        g.set_smem(kfq, MAX_SMEM)?;
        g.set_smem(kfq64, MAX_SMEM)?;
        let fast = std::env::var("LUMA_PF_ATTN_FAST").is_ok_and(|v| v == "1");
        let h64 = !std::env::var("LUMA_PF_ATTN_H64").is_ok_and(|v| v == "0");
        Ok(SparseAttnTc { k, kf, kfq, kfq64, fast, h64 })
    }

    /// o[T][H][512] = sparse MQA attention of q[T][H][512] (f32) over win[win_idx[t][..W]] (bf16 rows) ++
    /// comp[comp_idx[t][..K]] (packed FP4 rows, gpumodel::comp_row_bytes), -1 = skip; comp may be 0 when K = 0;
    /// sinks[H]; same arguments as `sparse_attn`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch(&self, g: &Gpu, q: u64, win: u64, win_idx: u64, w: usize, comp: u64, comp_idx: u64, k: usize, sinks: u64, o: u64, t: usize, nh: usize, hd: usize) -> Result<()> {
        ensure!(hd == 512 && nh % 32 == 0, "sparse_attn_tc: hd must be 512 and heads a multiple of 32");
        let smem = smem_bytes(w + k);
        ensure!(smem <= MAX_SMEM, "sparse_attn_tc: {} rows per token do not fit in smem", w + k);
        g.launch(
            if self.fast { self.kf } else { self.k },
            (t as u32, (nh / 32) as u32, 1),
            256,
            smem as u32,
            &[Arg::P(q), Arg::P(win), Arg::P(win_idx), Arg::I(w as i32), Arg::P(comp), Arg::P(comp_idx), Arg::I(k as i32), Arg::P(sinks), Arg::P(o), Arg::I(nh as i32), Arg::I(hd as i32), Arg::F(1.0 / (hd as f32).sqrt())],
        )
    }

    /// the fast kernel with `q` as bf16 [T][H][512] (written by `q_post_rope_bf16`); LUMA_PF_Q_BF16
    #[allow(clippy::too_many_arguments)]
    pub fn launch_bf16q(&self, g: &Gpu, q: u64, win: u64, win_idx: u64, w: usize, comp: u64, comp_idx: u64, k: usize, sinks: u64, o: u64, t: usize, nh: usize, hd: usize) -> Result<()> {
        ensure!(self.fast, "sparse_attn_tc_fast_qbf16 requires LUMA_PF_ATTN_FAST=1");
        ensure!(hd == 512 && nh % 32 == 0, "sparse_attn_tc: hd must be 512 and heads a multiple of 32");
        let smem64 = smem_bytes_h64(w + k);
        if self.h64 && g.arch >= 100 && nh == 64 && smem64 <= MAX_SMEM {
            return g.launch(
                self.kfq64,
                (t as u32, 1, 1),
                512,
                smem64 as u32,
                &[Arg::P(q), Arg::P(win), Arg::P(win_idx), Arg::I(w as i32), Arg::P(comp), Arg::P(comp_idx), Arg::I(k as i32), Arg::P(sinks), Arg::P(o), Arg::I(nh as i32), Arg::I(hd as i32), Arg::F(1.0 / (hd as f32).sqrt())],
            );
        }
        let smem = smem_bytes(w + k);
        ensure!(smem <= MAX_SMEM, "sparse_attn_tc: {} rows per token do not fit in smem", w + k);
        g.launch(
            self.kfq,
            (t as u32, (nh / 32) as u32, 1),
            256,
            smem as u32,
            &[Arg::P(q), Arg::P(win), Arg::P(win_idx), Arg::I(w as i32), Arg::P(comp), Arg::P(comp_idx), Arg::I(k as i32), Arg::P(sinks), Arg::P(o), Arg::I(nh as i32), Arg::I(hd as i32), Arg::F(1.0 / (hd as f32).sqrt())],
        )
    }
}
