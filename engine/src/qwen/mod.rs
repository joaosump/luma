//! qwen4exp (Qwen3.8-Flash-Next, GGUF arch `qwen4exp`): hyper-connection residual (4 streams), 36 gated-delta-net
//! layers + 12 full-attention layers with the QSA block indexer, 512-expert top-10 MoE with a gated shared expert, and a
//! per-layer n-gram embedding (PLE) at layer 1. Math: llama.cpp src/models/qwen4exp.cpp.
//!
//! This module holds the config, the PLE hash and gather (CPU), and (feature `cuda`) the GPU decode path in `gpu`.

use crate::gguf::{GType, Gguf, TensorInfo};
use anyhow::{Result, ensure};

#[cfg(feature = "cuda")]
pub mod dflash2;
#[cfg(feature = "cuda")]
pub mod gpu;
#[cfg(feature = "cuda")]
pub mod hybrid;
pub mod image;
#[cfg(feature = "cuda")]
pub mod serve;
#[cfg(feature = "cuda")]
pub mod spec;

#[derive(Clone, Debug)]
pub struct Config {
    pub dim: usize,
    pub n_layers: usize,
    pub nextn_layers: usize,
    pub n_head: usize,
    pub n_kv: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub rope_base: f32,
    pub eps: f32,
    pub vocab: usize,
    pub ctx_len: usize,
    pub n_experts: usize,
    pub n_used: usize,
    pub inter: usize,
    pub sh_inter: usize,
    /// GDN: conv kernel, head dim (state size), k heads (group count), v heads (dt rank), value dim
    pub conv_k: usize,
    pub d_state: usize,
    pub k_heads: usize,
    pub v_heads: usize,
    pub d_inner: usize,
    pub fa_interval: usize,
    pub hc: usize,
    pub hc_rank: usize,
    pub idx_heads: usize,
    pub idx_dim: usize,
    pub idx_topk: usize,
    /// per layer: QSA block size (0 = dense attention or a GDN layer)
    pub compress: Vec<usize>,
    pub ple_layers: Vec<usize>,
    pub ple_ngram: usize,
    pub ple_per_gram: usize,
    pub ple_conv: usize,
    pub ple_eos: u32,
    pub ple_image: Option<u32>,
    pub ple_dim: usize,
    pub ple_mult: Vec<u64>,
    pub ple_off: Vec<u64>,
    pub ple_vocab: Vec<u64>,
}

impl Config {
    pub fn from_gguf(g: &Gguf) -> Result<Config> {
        let arch = g.kv.get("general.architecture").and_then(|v| v.as_str()).unwrap_or("");
        ensure!(arch == "qwen4exp", "general.architecture is {arch:?}, not qwen4exp");
        let k = |s: &str| format!("qwen4exp.{s}");
        let u = |s: &str| g.u64(&k(s)).map(|v| v as usize);
        let block_count = u("block_count")?;
        let nextn_layers = g.u64(&k("nextn_predict_layers")).unwrap_or(0) as usize;
        ensure!(nextn_layers < block_count, "nextn_predict_layers {nextn_layers} >= block_count {block_count}");
        let n_layers = block_count - nextn_layers;
        let compress: Vec<usize> = g.arr_u64(&k("attention.compress_ratios"))?.into_iter().map(|v| v as usize).collect();
        ensure!(
            compress.len() == block_count || compress.len() == n_layers,
            "compress_ratios has {} entries for {block_count} blocks ({n_layers} trunk + {nextn_layers} nextn)",
            compress.len()
        );
        let c = Config {
            dim: u("embedding_length")?,
            n_layers,
            nextn_layers,
            n_head: u("attention.head_count")?,
            n_kv: u("attention.head_count_kv")?,
            head_dim: u("attention.key_length")?,
            rope_dim: u("rope.dimension_count")?,
            rope_base: g.f64(&k("rope.freq_base"))? as f32,
            eps: g.f64(&k("attention.layer_norm_rms_epsilon"))? as f32,
            vocab: g.get("output.weight")?.n_rows(),
            ctx_len: u("context_length")?,
            n_experts: u("expert_count")?,
            n_used: u("expert_used_count")?,
            inter: u("expert_feed_forward_length")?,
            sh_inter: u("expert_shared_feed_forward_length")?,
            conv_k: u("ssm.conv_kernel")?,
            d_state: u("ssm.state_size")?,
            k_heads: u("ssm.group_count")?,
            v_heads: u("ssm.time_step_rank")?,
            d_inner: u("ssm.inner_size")?,
            fa_interval: u("full_attention_interval")?,
            hc: u("hyper_connection.count")?,
            hc_rank: u("hyper_connection.low_rank")?,
            idx_heads: u("attention.indexer.head_count")?,
            idx_dim: u("attention.indexer.key_length")?,
            idx_topk: u("attention.indexer.top_k")?,
            compress,
            ple_layers: g.arr_u64(&k("ple.layers"))?.into_iter().map(|v| v as usize).collect(),
            ple_ngram: u("ple.ngram_size")?,
            ple_per_gram: u("ple.heads_per_ngram")?,
            ple_conv: u("ple.conv_kernel")?,
            ple_eos: u("ple.eos_token_id")? as u32,
            ple_image: g.u64(&k("ple.image_token_id")).ok().map(|v| v as u32),
            ple_dim: u("embedding_length_per_layer_input")?,
            ple_mult: g.arr_u64(&k("ple.layer_multipliers"))?,
            ple_off: g.arr_u64(&k("ple.head_offsets"))?,
            ple_vocab: g.arr_u64(&k("ple.head_vocab_sizes"))?,
        };
        // the kernels hard-code these shapes
        ensure!(c.head_dim == 256 && c.rope_dim == 64 && c.idx_dim == 128 && c.idx_heads == 4 && c.d_state == 128 && c.conv_k == 4, "unsupported qwen4exp shapes: {c:?}");
        ensure!(c.v_heads * c.d_state == c.d_inner && c.v_heads % c.k_heads == 0 && c.n_head % c.n_kv == 0, "unsupported GDN / GQA shapes");
        ensure!(c.ple_ngram == 3 && c.ple_conv == 4 && c.ple_heads() * c.ple_dim == c.dim, "unsupported PLE shapes");
        ensure!(c.n_experts <= 1024 && c.n_used <= 32 && c.hc == 4, "unsupported MoE / hc shapes");
        Ok(c)
    }

    /// full attention (else a gated delta net)
    pub fn is_attn(&self, l: usize) -> bool {
        (l + 1) % self.fa_interval == 0
    }

    pub fn ple_heads(&self) -> usize {
        (self.ple_ngram - 1) * self.ple_per_gram
    }

    /// q|k|v channels of the GDN in-projection and conv
    pub fn conv_dim(&self) -> usize {
        2 * self.k_heads * self.d_state + self.d_inner
    }

    /// NeoX rope: theta_i = pos * theta_scale^i
    pub fn theta_scale(&self) -> f32 {
        self.rope_base.powf(-2.0 / self.rope_dim as f32)
    }

    /// QSA attends to at most this many cells (llama.cpp: indexer top_k + compress ratio - 1)
    pub fn qsa_width(&self, ratio: usize) -> usize {
        self.idx_topk + ratio - 1
    }

    /// PLE table rows of the token at the end of `hist` into `rows` (zero heap allocations when `ple_ngram <= 8`)
    pub fn ple_rows_into(&self, hist: &[u32], rows: &mut [u64]) {
        let n = self.ple_ngram;
        let i = hist.len() - 1;
        let mut ctx_arr = [hist[i] as u64; 8];
        let mut ctx_vec = Vec::new();
        let ctx: &mut [u64] = if n <= 8 {
            &mut ctx_arr[..n]
        } else {
            ctx_vec.resize(n, hist[i] as u64);
            &mut ctx_vec
        };
        let mut cut = false;
        for s in 1..n {
            let t = if cut || i < s { None } else { Some(hist[i - s]) };
            cut = cut || t.is_none_or(|t| t == self.ple_eos);
            ctx[s] = if cut { self.ple_eos as u64 } else { t.unwrap() as u64 };
        }
        for ng in 2..=n {
            let mut mixed = ctx[0].wrapping_mul(self.ple_mult[0]);
            for j in 1..ng {
                mixed ^= ctx[j].wrapping_mul(self.ple_mult[j]);
            }
            for gi in 0..self.ple_per_gram {
                let h = (ng - 2) * self.ple_per_gram + gi;
                rows[h] = mixed % self.ple_vocab[h] + self.ple_off[h];
            }
        }
    }

    /// PLE table rows of the token at the end of `hist` (hist = the sequence so far, this token last): the n-gram
    /// window walks back over the predecessors; a missing one or the EOS id cuts it (and everything older) to EOS.
    pub fn ple_rows(&self, hist: &[u32]) -> Vec<u64> {
        let mut rows = vec![0u64; self.ple_heads()];
        self.ple_rows_into(hist, &mut rows);
        rows
    }
}

/// The PLE table (`per_layer_token_embd`, rows of `ple_dim` weights) read from the mapped GGUF: one token's rows,
/// dequantized and laid out head-major ([heads][ple_dim] = dim floats).
pub struct PleTable<'a> {
    pub g: &'a Gguf,
    pub t: TensorInfo,
}

impl<'a> PleTable<'a> {
    pub fn new(g: &'a Gguf) -> Result<PleTable<'a>> {
        let t = g.get("per_layer_token_embd.weight")?.clone();
        Ok(PleTable { g, t })
    }

    /// [qwen4exp-spec4] Lock the table's pages in RAM (`threads` slices in parallel, each read ahead then mlock'd), as
    /// Strata's `--ple-io ram`: a token's rows are 16 random rows of a 26.8 GiB table, and each one not in the page cache
    /// was a page fault to the NVMe on the host's path before the token's pass (new text: ~2 ms per verify pass of 3
    /// tokens, nsys 2026-11-15). Skipped, with a warning, when MemAvailable would fall under `reserve` bytes or mlock
    /// fails (RLIMIT_MEMLOCK); the same bytes are read either way. Returns the bytes locked.
    #[cfg(feature = "cuda")]
    pub fn lock(&self, threads: usize, reserve: u64) -> usize {
        let all = self.g.bytes(&self.t);
        let avail = crate::qwen::hybrid::mem_available().unwrap_or(0);
        if avail < reserve + all.len() as u64 {
            eprintln!("qwen: PLE table not locked: {:.1} GiB available, {:.1} GiB table, keeping {:.0} GiB", avail as f64 / (1u64 << 30) as f64, all.len() as f64 / (1u64 << 30) as f64, reserve as f64 / (1u64 << 30) as f64);
            return 0;
        }
        const PG: usize = 4096;
        let a0 = all.as_ptr() as usize / PG * PG;
        let a1 = (all.as_ptr() as usize + all.len()).div_ceil(PG) * PG;
        let per = (a1 - a0).div_ceil(threads.max(1)).next_multiple_of(PG);
        let t0 = std::time::Instant::now();
        let ok = std::sync::atomic::AtomicUsize::new(0);
        std::thread::scope(|s| {
            for i in 0..threads.max(1) {
                let (b0, b1) = (a0 + i * per, (a0 + (i + 1) * per).min(a1));
                if b0 >= b1 {
                    continue;
                }
                let ok = &ok;
                s.spawn(move || {
                    // SAFETY: [b0, b1) lies within the GGUF mapping, which outlives the process's use of the table
                    unsafe {
                        libc::madvise(b0 as *mut libc::c_void, b1 - b0, libc::MADV_WILLNEED);
                        if libc::mlock(b0 as *const libc::c_void, b1 - b0) == 0 {
                            ok.fetch_add(b1 - b0, std::sync::atomic::Ordering::Relaxed);
                        }
                    }
                });
            }
        });
        let n = ok.into_inner();
        if n < a1 - a0 {
            eprintln!("qwen: PLE table: mlock locked {:.1} of {:.1} GiB (RLIMIT_MEMLOCK?); the rest is read on demand", n as f64 / (1u64 << 30) as f64, (a1 - a0) as f64 / (1u64 << 30) as f64);
        } else {
            eprintln!("qwen: PLE table locked in RAM: {:.1} GiB in {:.1} s", n as f64 / (1u64 << 30) as f64, t0.elapsed().as_secs_f64());
        }
        n
    }

    pub fn gather(&self, rows: &[u64], out: &mut [f32]) {
        let d = self.t.row_len();
        let rb = self.t.ty.row_bytes(d);
        let all = self.g.bytes(&self.t);
        for (h, &r) in rows.iter().enumerate() {
            let o = r as usize * rb;
            crate::formats::dequant_row(self.t.ty, &all[o..o + rb], &mut out[h * d..(h + 1) * d]);
        }
    }
}

/// Raw bytes of tensor `name` as f32 (F32, F16 or BF16; Qwen4 `ple_conv1d.weight` is F16).
pub fn f32_tensor(g: &Gguf, name: &str) -> Result<Vec<f32>> {
    let t = g.get(name)?;
    let b = g.bytes(t);
    match t.ty {
        GType::F32 => Ok(b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()),
        GType::F16 => Ok(b.chunks_exact(2).map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32()).collect()),
        GType::BF16 => Ok(b.chunks_exact(2).map(|c| half::bf16::from_le_bytes([c[0], c[1]]).to_f32()).collect()),
        ty => anyhow::bail!("{name}: {ty:?}, want F32 / F16 / BF16"),
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn ple_window_cuts_at_eos() {
        let c = super::Config {
            dim: 2560, n_layers: 1, nextn_layers: 0, n_head: 1, n_kv: 1, head_dim: 256, rope_dim: 64, rope_base: 1e7, eps: 1e-6, vocab: 1, ctx_len: 1,
            n_experts: 1, n_used: 1, inter: 1, sh_inter: 1, conv_k: 4, d_state: 128, k_heads: 1, v_heads: 1, d_inner: 128,
            fa_interval: 4, hc: 4, hc_rank: 1, idx_heads: 4, idx_dim: 128, idx_topk: 2048, compress: vec![0], ple_layers: vec![1],
            ple_ngram: 3, ple_per_gram: 8, ple_conv: 4, ple_eos: 7, ple_image: None, ple_dim: 160, ple_mult: vec![3, 5, 11], ple_off: vec![0; 16], ple_vocab: vec![1 << 40; 16],
        };
        // first token: both predecessors missing -> EOS
        assert_eq!(c.ple_rows(&[2])[0], 2 * 3 ^ 7 * 5);
        assert_eq!(c.ple_rows(&[2])[8], 2 * 3 ^ 7 * 5 ^ 7 * 11);
        // an EOS predecessor cuts everything older; the token's own EOS does not
        assert_eq!(c.ple_rows(&[9, 7, 2])[8], 2 * 3 ^ 7 * 5 ^ 7 * 11);
        assert_eq!(c.ple_rows(&[9, 4, 7])[8], 7 * 3 ^ 4 * 5 ^ 9 * 11);
    }
}
