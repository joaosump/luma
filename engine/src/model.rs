//! Model config, weight handles over the GGUF mmap, and the reference forward pass.
//!
//! The reference runs on the CPU, one token at a time, in f32 with weights decoded row by row. It follows
//! DeepSeek's inference/model.py step by step (including the training-time FP8/FP4 fake quantization of the
//! caches), so every faster path in this crate is checked against it.

use crate::formats::{dequant_row, dequant_row_scaled};
use crate::gguf::{GType, Gguf, TensorInfo};
use crate::numerics::*;
use crate::safetensors::SafeTensors;
use anyhow::{Context, Result, bail};
use rayon::prelude::*;
use std::path::Path;

#[derive(Debug, Clone)]
#[cfg_attr(test, derive(Default))]
pub struct Config {
    pub vocab: usize,
    pub dim: usize,
    pub inter: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub q_lora: usize,
    pub o_lora: usize,
    pub o_groups: usize,
    pub n_experts: usize,
    pub top_k: usize,
    pub window: usize,
    pub idx_heads: usize,
    pub idx_dim: usize,
    pub idx_topk: usize,
    pub cand_layer: usize,
    pub cand_blocks: usize,
    pub cand_block: usize,
    pub hc: usize,
    pub sinkhorn_iters: usize,
    pub hc_eps: f32,
    pub eps: f32,
    pub swiglu_limit: f32,
    pub route_scale: f32,
    pub rope_theta: f32,
    pub compress_rope_theta: f32,
    pub rope_factor: f32,
    pub beta_fast: f32,
    pub beta_slow: f32,
    pub original_seq_len: usize,
    pub compress_ratios: Vec<usize>,
    pub kv_sources: Vec<usize>,
    pub index_sources: Vec<usize>,
    pub engram_layers: Vec<usize>,
    pub engram_rows: Vec<u64>,
    pub engram_heads: usize,
    pub engram_dim: usize,
    pub engram_ngram: usize,
    pub engram_pad: i64,
    pub engram_token_map: Vec<u32>,
    pub engram_primes: Vec<u64>,      // [layer][ngram-1][head]
    pub engram_multipliers: Vec<u64>, // [layer][shift]
    pub dspark_targets: Vec<usize>,
}

impl Config {
    pub fn from_gguf(g: &Gguf) -> Result<Config> {
        let k = |s: &str| format!("deepseek41.{s}");
        let u = |s: &str| g.u64(&k(s)).map(|v| v as usize);
        let f = |s: &str| g.f64(&k(s)).map(|v| v as f32);
        let arr = |s: &str| g.arr_u64(&k(s)).map(|v| v.into_iter().map(|x| x as usize).collect::<Vec<_>>());
        let cfg: serde_json::Value = serde_json::from_str(
            g.kv.get("deepseek41.config").and_then(|v| v.as_str()).context("deepseek41.config")?,
        )?;
        let tc = &cfg["text_config"];
        Config {
            vocab: u("vocab_size")?,
            dim: u("hidden_size")?,
            inter: u("moe_intermediate_size")?,
            n_layers: u("num_hidden_layers")?,
            n_heads: u("num_attention_heads")?,
            head_dim: u("head_dim")?,
            rope_dim: u("qk_rope_head_dim")?,
            q_lora: u("q_lora_rank")?,
            o_lora: u("o_lora_rank")?,
            o_groups: u("o_groups")?,
            n_experts: u("n_routed_experts")?,
            top_k: u("num_experts_per_tok")?,
            window: u("sliding_window")?,
            idx_heads: u("index_n_heads")?,
            idx_dim: u("index_head_dim")?,
            idx_topk: u("index_topk")?,
            cand_layer: u("candidate_source_layer_id")?,
            cand_blocks: u("candidate_topk_blocks")?,
            cand_block: u("candidate_block_size")?,
            hc: u("hc_mult")?,
            sinkhorn_iters: u("hc_sinkhorn_iters")?,
            hc_eps: f("hc_eps")?,
            eps: f("rms_norm_eps")?,
            swiglu_limit: f("swiglu_limit")?,
            route_scale: f("routed_scaling_factor")?,
            rope_theta: f("rope_theta")?,
            compress_rope_theta: f("compress_rope_theta")?,
            rope_factor: f("rope_scaling.factor")?,
            beta_fast: f("rope_scaling.beta_fast")?,
            beta_slow: f("rope_scaling.beta_slow")?,
            original_seq_len: f("rope_scaling.original_max_position_embeddings")? as usize,
            compress_ratios: arr("compress_ratios")?,
            kv_sources: arr("kv_source_layer_ids")?,
            index_sources: arr("index_source_layer_ids")?,
            engram_layers: arr("engram.layer_ids")?,
            engram_rows: g.arr_u64(&k("engram.rows"))?,
            engram_heads: tc["engram_n_heads"].as_u64().context("engram_n_heads")? as usize,
            engram_dim: tc["engram_head_dim"].as_u64().context("engram_head_dim")? as usize,
            engram_ngram: tc["engram_max_ngram_size"].as_u64().context("engram_max_ngram_size")? as usize,
            engram_pad: u("engram.pad_id")? as i64,
            engram_token_map: g.arr_u64(&k("engram.token_map"))?.into_iter().map(|v| v as u32).collect(),
            engram_primes: g.arr_u64(&k("engram.primes"))?,
            engram_multipliers: g.arr_u64(&k("engram.multipliers"))?,
            dspark_targets: tc["dspark_target_layer_ids"].as_array().map(|a| a.iter().filter_map(|x| x.as_u64()).map(|x| x as usize).collect()).unwrap_or_default(),
        }
        .checked()
    }

    /// The metadata arrays the model indexes, against the counts it indexes them by: a short one would panic at its
    /// first use (an Engram hash, a sampled token id), a long one leave values unread.
    fn checked(self) -> Result<Config> {
        let (nl, le, ng) = (self.n_layers, self.engram_layers.len(), self.engram_ngram);
        anyhow::ensure!(self.compress_ratios.len() == nl, "compress_ratios: {} entries for {nl} layers", self.compress_ratios.len());
        anyhow::ensure!(
            self.engram_token_map.len() >= self.vocab,
            "the Engram token map has {} entries for a vocabulary of {}",
            self.engram_token_map.len(),
            self.vocab
        );
        if le > 0 {
            anyhow::ensure!(ng >= 1, "engram_max_ngram_size {ng}: at least 1");
            anyhow::ensure!(self.engram_multipliers.len() == le * ng, "Engram multipliers: {} for {le} layers x {ng}", self.engram_multipliers.len());
            let primes = le * (ng - 1) * self.engram_heads;
            anyhow::ensure!(self.engram_primes.len() == primes, "Engram primes: {} for {le} layers x {} n-gram sizes x {} heads", self.engram_primes.len(), ng - 1, self.engram_heads);
        }
        Ok(self)
    }
}

impl Config {
    /// From an HF checkpoint's config.json plus the Engram constants sidecar (ds41-engram.json, written by
    /// xolotl's v41_gguf_meta.engram_layout: tokenizer-derived token map, bucket primes, hash multipliers).
    pub fn from_hf(dir: &Path) -> Result<Config> {
        let cfg: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("config.json"))?)?;
        let t = &cfg["text_config"];
        let e: serde_json::Value = serde_json::from_slice(
            &std::fs::read(dir.join("ds41-engram.json")).context("ds41-engram.json (engram constants) missing")?,
        )?;
        let u = |v: &serde_json::Value, k: &str| -> Result<usize> { v[k].as_u64().map(|x| x as usize).with_context(|| k.to_string()) };
        let f = |v: &serde_json::Value, k: &str| -> Result<f32> { v[k].as_f64().map(|x| x as f32).with_context(|| k.to_string()) };
        let arr = |v: &serde_json::Value| -> Vec<u64> { v.as_array().map(|a| a.iter().filter_map(|x| x.as_u64()).collect()).unwrap_or_default() };
        let rs = &t["rope_scaling"];
        Config {
            vocab: u(t, "vocab_size")?,
            dim: u(t, "hidden_size")?,
            inter: u(t, "moe_intermediate_size")?,
            n_layers: u(t, "num_hidden_layers")?,
            n_heads: u(t, "num_attention_heads")?,
            head_dim: u(t, "head_dim")?,
            rope_dim: u(t, "qk_rope_head_dim")?,
            q_lora: u(t, "q_lora_rank")?,
            o_lora: u(t, "o_lora_rank")?,
            o_groups: u(t, "o_groups")?,
            n_experts: u(t, "n_routed_experts")?,
            top_k: u(t, "num_experts_per_tok")?,
            window: u(t, "sliding_window")?,
            idx_heads: u(t, "index_n_heads")?,
            idx_dim: u(t, "index_head_dim")?,
            idx_topk: u(t, "index_topk")?,
            cand_layer: u(t, "candidate_source_layer_id")?,
            cand_blocks: u(t, "candidate_topk_blocks")?,
            cand_block: u(t, "candidate_block_size")?,
            hc: u(t, "hc_mult")?,
            sinkhorn_iters: u(t, "hc_sinkhorn_iters")?,
            hc_eps: f(t, "hc_eps")?,
            eps: f(t, "rms_norm_eps")?,
            swiglu_limit: f(t, "swiglu_limit")?,
            route_scale: f(t, "routed_scaling_factor")?,
            rope_theta: f(t, "rope_theta")?,
            compress_rope_theta: f(t, "compress_rope_theta")?,
            rope_factor: f(rs, "factor")?,
            beta_fast: f(rs, "beta_fast")?,
            beta_slow: f(rs, "beta_slow")?,
            original_seq_len: u(rs, "original_max_position_embeddings")?,
            compress_ratios: arr(&t["compress_ratios"]).into_iter().map(|x| x as usize).take(u(t, "num_hidden_layers")?).collect(),
            kv_sources: arr(&t["kv_source_layer_ids"]).into_iter().map(|x| x as usize).collect(),
            index_sources: arr(&t["index_source_layer_ids"]).into_iter().map(|x| x as usize).collect(),
            engram_layers: arr(&t["engram_layer_ids"]).into_iter().map(|x| x as usize).collect(),
            engram_rows: arr(&t["engram_num_embeddings"]),
            engram_heads: u(t, "engram_n_heads")?,
            engram_dim: u(t, "engram_head_dim")?,
            engram_ngram: u(t, "engram_max_ngram_size")?,
            engram_pad: e["pad_id"].as_i64().context("pad_id")?,
            engram_token_map: arr(&e["token_map"]).into_iter().map(|x| x as u32).collect(),
            engram_primes: e["primes"].as_array().context("primes")?.iter().flat_map(arr).collect(),
            engram_multipliers: e["multipliers"].as_array().context("multipliers")?.iter().flat_map(arr).collect(),
            dspark_targets: arr(&t["dspark_target_layer_ids"]).into_iter().map(|x| x as usize).collect(),
        }
        .checked()
    }
}

/// One weight matrix: `rows` rows of `cols` weights starting at row `row0` of a tensor in an mmapped file
/// (GGUF block types, or the HF checkpoint's FP8 with 32x32-block E8M0 scales / packed FP4 with per-32 E8M0 scales).
/// Points into maps owned by the Model, which outlives every Mat.
#[derive(Clone)]
pub struct Mat {
    pub name: String,
    pub ty: GType,
    data: *const u8,
    scale: *const u8,
    pub row0: usize,
    pub rows: usize,
    pub cols: usize,
    /// FP8/FP4 checkpoint weights: DeepSeek's kernels fake-quantize the input to FP8 (block 32) first
    pub act_fp8: bool,
}

unsafe impl Send for Mat {}
unsafe impl Sync for Mat {}

impl Mat {
    pub fn from_gguf(g: &Gguf, t: &TensorInfo) -> Mat {
        Mat { name: t.name.clone(), ty: t.ty, data: g.bytes(t).as_ptr(), scale: std::ptr::null(), row0: 0, rows: t.n_rows(), cols: t.row_len(), act_fp8: false }
    }
    pub fn sub(&self, row0: usize, rows: usize) -> Mat {
        assert!(row0 + rows <= self.row0 + self.rows || self.row0 == 0, "{}: sub rows out of range", self.name);
        Mat { row0: self.row0 + row0, rows, ..self.clone() }
    }
    pub fn row_bytes(&self) -> usize {
        self.ty.row_bytes(self.cols)
    }
    /// bytes of rows [row0, row0 + rows); for T16, the whole matrix (rows x cols) starting at row0
    pub fn bytes(&self) -> &[u8] {
        if crate::t16::k2(self.ty).is_some() {
            let mb = crate::t16::matrix_bytes(self.ty, self.cols, self.rows);
            assert!(self.row0 % self.rows == 0, "{}: a T16 matrix is used whole", self.name);
            return unsafe { std::slice::from_raw_parts(self.data.add(self.row0 / self.rows * mb), mb) };
        }
        let rb = self.row_bytes();
        unsafe { std::slice::from_raw_parts(self.data.add(self.row0 * rb), self.rows * rb) }
    }
    pub fn row(&self, r: usize) -> &[u8] {
        let rb = self.row_bytes();
        unsafe { std::slice::from_raw_parts(self.data.add((self.row0 + r) * rb), rb) }
    }
    /// the E8M0 scale bytes of rows [row0, row0 + rows): FP8 = whole 32-row groups [rows/32][cols/32], FP4 = [rows][cols/32]
    pub fn scale_bytes(&self) -> &[u8] {
        let n = self.cols / 32;
        match self.ty {
            GType::Fp8B32 => unsafe { std::slice::from_raw_parts(self.scale.add(self.row0 / 32 * n), self.rows.div_ceil(32) * n) },
            GType::Fp4 => unsafe { std::slice::from_raw_parts(self.scale.add(self.row0 * n), self.rows * n) },
            _ => &[],
        }
    }
    pub fn dequant(&self, r: usize, out: &mut [f32]) {
        match self.ty {
            GType::Fp8B32 | GType::Fp4 => {
                let n = self.cols / 32;
                let sr = if self.ty == GType::Fp8B32 { (self.row0 + r) / 32 } else { self.row0 + r };
                let s = unsafe { std::slice::from_raw_parts(self.scale.add(sr * n), n) };
                dequant_row_scaled(self.ty, self.row(r), s, out);
            }
            t => dequant_row(t, self.row(r), out),
        }
    }
}

/// y = W x, rows in parallel, each decoded to f32 then dotted
pub fn matvec(w: &Mat, x: &[f32], y: &mut [f32]) {
    assert_eq!(x.len(), w.cols, "{}: input {} vs cols {}", w.name, x.len(), w.cols);
    assert_eq!(y.len(), w.rows, "{}: output", w.name);
    let xq;
    let x = if w.act_fp8 {
        let mut v = x.to_vec();
        fake_fp8(&mut v, 32);
        xq = v;
        &xq[..]
    } else {
        x
    };
    if crate::t16::k2(w.ty).is_some() {
        // no rows to decode one at a time: build the effective matrix once
        let e = crate::t16::dequant_effective(w.bytes(), w.ty, w.cols, w.rows);
        y.par_iter_mut().enumerate().for_each(|(j, yv)| *yv = dot(&e[j * w.cols..(j + 1) * w.cols], x));
        return;
    }
    y.par_chunks_mut(64).enumerate().for_each_init(
        || vec![0f32; w.cols],
        |buf, (ci, ys)| {
            for (j, yv) in ys.iter_mut().enumerate() {
                w.dequant(ci * 64 + j, buf);
                *yv = dot(buf, x);
            }
        },
    );
}

#[inline]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    // 8 independent accumulators so the compiler vectorizes
    let mut acc = [0f32; 8];
    let n = a.len() / 8 * 8;
    for i in (0..n).step_by(8) {
        for k in 0..8 {
            acc[k] += a[i + k] * b[i + k];
        }
    }
    let mut s: f32 = acc.iter().sum();
    for i in n..a.len() {
        s += a[i] * b[i];
    }
    s
}

fn mat_f32(m: &Mat) -> Vec<f32> {
    if crate::t16::k2(m.ty).is_some() {
        return crate::t16::dequant_effective(m.bytes(), m.ty, m.cols, m.rows);
    }
    let mut v = vec![0f32; m.rows * m.cols];
    for (r, chunk) in v.chunks_mut(m.cols).enumerate() {
        m.dequant(r, chunk);
    }
    v
}

/// A matrix the GPU path reads once, to upload it, and the CPU reference at every token: the file's own bytes, as f32
/// when asked for (`read`), kept once the reference has used it (as a slice)
pub struct Wide {
    mat: Mat,
    kept: std::sync::OnceLock<Vec<f32>>,
}

impl Wide {
    fn new(mat: Mat) -> Wide {
        Wide { mat, kept: std::sync::OnceLock::new() }
    }

    pub fn read(&self) -> Vec<f32> {
        mat_f32(&self.mat)
    }
}

impl std::ops::Deref for Wide {
    type Target = [f32];
    fn deref(&self) -> &[f32] {
        self.kept.get_or_init(|| self.read())
    }
}

pub struct Expert {
    pub gate: Mat,
    pub up: Mat,
    pub down: Mat,
}

pub struct Layer {
    pub id: usize,
    pub ratio: usize,
    pub attn_norm: Vec<f32>,
    pub ffn_norm: Vec<f32>,
    pub q_a: Mat,
    pub q_a_norm: Vec<f32>,
    pub q_b: Mat,
    pub kv: Mat,
    pub kv_norm: Vec<f32>,
    pub o_a: Mat,
    pub o_b: Mat,
    pub sinks: Vec<f32>,
    pub comp_kv: Option<Mat>,
    pub comp_gate: Option<Mat>,
    pub comp_norm: Option<Vec<f32>>,
    pub idx_q_b: Option<Mat>,
    pub idx_proj: Option<Mat>,
    pub idx_k: Option<Mat>,
    pub idx_k_norm: Option<Vec<f32>>,
    pub hc_attn_fn: Wide,
    pub hc_attn_base: Vec<f32>,
    pub hc_attn_scale: Vec<f32>,
    pub hc_ffn_fn: Wide,
    pub hc_ffn_base: Vec<f32>,
    pub hc_ffn_scale: Vec<f32>,
    pub gate_w: Wide,
    pub gate_bias: Vec<f32>,
    /// the selection bias for tokens inside an image span (`bias_vl`)
    pub gate_bias_vl: Option<Vec<f32>>,
    pub experts: Vec<Expert>,
    pub sh_gate: Mat,
    pub sh_up: Mat,
    pub sh_down: Mat,
    pub engram_kv: Option<Mat>,
    pub engram_qk: Option<Vec<f32>>, // q_weight * k_weight, [hc][dim]
}

/// How a table stores an Engram row of hd values: the checkpoint's FP8 (hd E4M3 bytes in one tensor, hd / 32
/// E8M0 scales in another) or a GGUF block type (Unsloth's engram/*.gguf_file tables, e.g. IQ4_NL)
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum EngramFmt {
    Fp8,
    Gguf(GType),
}

/// one stored piece of each Engram row: `bytes` per row from byte `off` (row 0) of file `file`
#[derive(Clone, Copy, Debug)]
pub struct EngramPart {
    pub file: usize,
    pub off: u64,
    pub bytes: usize,
}

/// The Engram tables, read with pread (opened POSIX_FADV_RANDOM: no readahead, a row is a few hundred bytes).
pub struct EngramTables {
    pub fmt: EngramFmt,
    pub files: Vec<std::fs::File>,
    /// O_DIRECT handles parallel to `files` (None if O_DIRECT is unsupported on the filesystem)
    pub direct_files: Vec<Option<std::fs::File>>,
    /// per engram layer: its rows' parts (FP8: the E4M3 rows, then the scale rows; GGUF: the blocks), staged back to back
    pub parts: Vec<Vec<EngramPart>>,
    /// per engram layer: rows
    pub rows: Vec<u64>,
    /// [DS-P43] per engram layer: optional read-only mmap of warmed FP8 scale tensor `(Mmap, page_offset_skip)`
    /// (`LUMA_PF_ENGRAM_MMAP`, default on; =0 off). Populated by `warm_scale` so `read_row_odirect` skips scale `pread`.
    pub scale_maps: Vec<std::sync::OnceLock<(memmap2::Mmap, usize)>>,
    /// per engram layer: its scales in RAM (LUMA_ENGRAM_SCALE_PACK), then never read from the file
    pub scales: Vec<std::sync::OnceLock<crate::engram_scales::PackedScales>>,
}

/// [DS-P43] LUMA_PF_ENGRAM_MMAP (default on; =0 off): mmap warmed FP8 scale tensor in `warm_scale` so
/// `read_row` / `read_row_odirect` read scale bytes from memory instead of issuing ~310k `pread` syscalls.
fn pf_engram_mmap() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| !std::env::var("LUMA_PF_ENGRAM_MMAP").is_ok_and(|v| v == "0"));
    *ON
}

impl EngramTables {
    /// engram layer `li`'s scales in RAM, if packed
    pub fn packed_scales(&self, li: usize) -> Option<&crate::engram_scales::PackedScales> {
        self.scales.get(li)?.get()
    }

    /// LUMA_ENGRAM_SCALE_PACK: engram layer `li`'s scales into RAM (engram_scales.rs), if MemAvailable leaves them
    /// LUMA_ENGRAM_WARM_MARGIN_GB. Returns their bytes in RAM, the rows kept whole and the seconds; None if they stay in
    /// the file.
    pub fn pack_scales(&self, li: usize) -> Result<Option<(usize, usize, f64)>> {
        let (Some(slot), Some(parts)) = (self.scales.get(li), self.parts.get(li)) else { return Ok(None) };
        if self.fmt != EngramFmt::Fp8 || parts.len() != 2 || slot.get().is_some() || !ram_for(self.rows[li] * 2) {
            return Ok(None);
        }
        let t0 = std::time::Instant::now();
        let p = parts[1];
        let direct = self.direct_files.get(p.file).and_then(|f| f.as_ref());
        let Some(s) = crate::engram_scales::PackedScales::load(&self.files[p.file], direct, p, self.rows[li], 8)? else { return Ok(None) };
        let (bytes, odd) = s.size();
        let _ = slot.set(s);
        Ok(Some((bytes, odd, t0.elapsed().as_secs_f64())))
    }

    /// bytes of one staged row (its parts back to back)
    pub fn row_bytes(&self) -> usize {
        self.parts[0].iter().map(|p| p.bytes).sum()
    }

    /// one staged row -> its values (FP8: e4m3 * 2^e8m0, exact in bf16; GGUF: ggml's dequantize)
    pub fn decode(&self, raw: &[u8], out: &mut [f32]) {
        match self.fmt {
            EngramFmt::Fp8 => {
                let (w, s) = raw.split_at(out.len());
                for (j, o) in out.iter_mut().enumerate() {
                    *o = round_bf16(fp8_e4m3_to_f32(w[j]) * e8m0_to_f32(s[j / 32]));
                }
            }
            EngramFmt::Gguf(ty) => dequant_row(ty, raw, out),
        }
    }

    /// [DS-P43] Decode one FP8 staged row directly to raw BF16 `u16` bits (exact top-16 bits of `decode`).
    pub fn decode_bf16(&self, raw: &[u8], out: &mut [u16]) {
        debug_assert_eq!(self.fmt, EngramFmt::Fp8);
        let (w, s) = raw.split_at(out.len());
        for (j, o) in out.iter_mut().enumerate() {
            *o = half::bf16::from_f32(fp8_e4m3_to_f32(w[j]) * e8m0_to_f32(s[j / 32])).to_bits();
        }
    }

    fn read_row_raw(&self, li: usize, row: u64, raw: &mut [u8]) -> Result<()> {
        use std::os::unix::fs::FileExt;
        anyhow::ensure!(row < self.rows[li], "engram row {row} out of range ({} rows)", self.rows[li]);
        let mut at = 0;
        for (pi, p) in self.parts[li].iter().enumerate() {
            if pi == 1 && let Some(s) = self.packed_scales(li) {
                raw[at..at + p.bytes].copy_from_slice(&s.row(row));
            } else if self.fmt == EngramFmt::Fp8 && pi == 1
                && let Some((map, skip)) = self.scale_maps.get(li).and_then(|c| c.get())
            {
                let so = *skip + row as usize * p.bytes;
                raw[at..at + p.bytes].copy_from_slice(&map[so..so + p.bytes]);
            } else {
                self.files[p.file].read_exact_at(&mut raw[at..at + p.bytes], p.off + row * p.bytes as u64)?;
            }
            at += p.bytes;
        }
        Ok(())
    }

    fn read_row_odirect_raw(&self, li: usize, row: u64, raw: &mut [u8], bounce: &mut [u8]) -> Result<()> {
        use std::os::unix::fs::FileExt;
        let parts = &self.parts[li];
        if self.fmt != EngramFmt::Fp8 || parts.len() != 2 {
            return self.read_row_raw(li, row, raw);
        }
        let Some(df) = self.direct_files.get(parts[0].file).and_then(|x| x.as_ref()) else {
            return self.read_row_raw(li, row, raw);
        };
        anyhow::ensure!(row < self.rows[li], "engram row {row} out of range ({} rows)", self.rows[li]);
        let pw = parts[0];
        let off = pw.off + row * pw.bytes as u64;
        let a0 = off & !4095u64;
        let skip = (off - a0) as usize;
        let len = (skip + pw.bytes).next_multiple_of(4096);
        if len <= bounce.len() && df.read_exact_at(&mut bounce[..len], a0).is_ok() {
            raw[..pw.bytes].copy_from_slice(&bounce[skip..skip + pw.bytes]);
        } else {
            self.files[pw.file].read_exact_at(&mut raw[..pw.bytes], off)?;
        }
        let ps = parts[1];
        if let Some(s) = self.packed_scales(li) {
            raw[pw.bytes..pw.bytes + ps.bytes].copy_from_slice(&s.row(row));
        } else if let Some((map, mskip)) = self.scale_maps.get(li).and_then(|c| c.get()) {
            let so = *mskip + row as usize * ps.bytes;
            raw[pw.bytes..pw.bytes + ps.bytes].copy_from_slice(&map[so..so + ps.bytes]);
        } else {
            self.files[ps.file].read_exact_at(&mut raw[pw.bytes..pw.bytes + ps.bytes], ps.off + row * ps.bytes as u64)?;
        }
        Ok(())
    }

    /// row `row` of engram layer `li` into `raw` (row_bytes()) and decoded into `out` (hd values)
    pub fn read_row(&self, li: usize, row: u64, raw: &mut [u8], out: &mut [f32]) -> Result<()> {
        self.read_row_raw(li, row, raw)?;
        self.decode(raw, out);
        Ok(())
    }

    /// [DS-P43] row `row` of FP8 engram layer `li` decoded directly to raw BF16 `u16` values.
    pub fn read_row_bf16(&self, li: usize, row: u64, raw: &mut [u8], out: &mut [u16]) -> Result<()> {
        self.read_row_raw(li, row, raw)?;
        self.decode_bf16(raw, out);
        Ok(())
    }

    /// [DS-P40] Read FP8 weight part (`parts[li][0]`) via O_DIRECT (avoiding page-cache churn) and scale part
    /// (`parts[li][1]`) from the warmed scale mmap (or buffered descriptor). `bounce` must be 4 KiB-aligned
    /// and at least 8192 bytes. Falls back to `read_row` if not a 2-part FP8 table or O_DIRECT is unavailable.
    pub fn read_row_odirect(&self, li: usize, row: u64, raw: &mut [u8], bounce: &mut [u8], out: &mut [f32]) -> Result<()> {
        self.read_row_odirect_raw(li, row, raw, bounce)?;
        self.decode(raw, out);
        Ok(())
    }

    /// [DS-P43] Same as `read_row_odirect`, decoding FP8 values directly to raw BF16 `u16` bits.
    pub fn read_row_odirect_bf16(&self, li: usize, row: u64, raw: &mut [u8], bounce: &mut [u8], out: &mut [u16]) -> Result<()> {
        self.read_row_odirect_raw(li, row, raw, bounce)?;
        self.decode_bf16(raw, out);
        Ok(())
    }

    /// [DS-P40 / DS-P43] Sequentially read FP8 engram layer `li`'s small scale tensor (`parts[li][1]`) into the OS page cache
    /// when enough free RAM is available (`MemAvailable >= scale_bytes + 6 GiB`). Uses 0 bytes of RssAnon.
    /// With `LUMA_PF_ENGRAM_MMAP` (default on), also maps the scale range read-only and populates its PTEs.
    pub fn warm_scale(&self, li: usize) -> Result<Option<(usize, f64)>> {
        use std::os::fd::AsRawFd;
        use std::os::unix::fs::FileExt;
        if self.fmt != EngramFmt::Fp8 {
            return Ok(None);
        }
        let Some(parts) = self.parts.get(li) else { return Ok(None) };
        if parts.len() != 2 {
            return Ok(None);
        }
        let ps = parts[1];
        let total = self.rows[li] as usize * ps.bytes;
        if total == 0 {
            return Ok(None);
        }
        if !ram_for(total as u64) {
            return Ok(None);
        }
        let t0 = std::time::Instant::now();
        let f = &self.files[ps.file];
        const POSIX_FADV_SEQUENTIAL: i32 = 2;
        const POSIX_FADV_RANDOM: i32 = 1;
        unsafe { posix_fadvise(f.as_raw_fd(), ps.off as i64, total as i64, POSIX_FADV_SEQUENTIAL) };
        let mut buf = vec![0u8; 4 * 1024 * 1024];
        let mut done = 0usize;
        while done < total {
            let n = (total - done).min(buf.len());
            f.read_exact_at(&mut buf[..n], ps.off + done as u64)?;
            done += n;
        }
        unsafe { posix_fadvise(f.as_raw_fd(), 0, 0, POSIX_FADV_RANDOM) };
        if pf_engram_mmap() && let Some(slot) = self.scale_maps.get(li) && slot.get().is_none() {
            let a0 = ps.off & !4095u64;
            let skip = (ps.off - a0) as usize;
            if let Ok(map) = unsafe { memmap2::MmapOptions::new().offset(a0).len(skip + total).map(f) } {
                let _ = map.advise(memmap2::Advice::Sequential);
                let mut acc = 0u8;
                for i in (skip..skip + total).step_by(4096) {
                    acc ^= map[i];
                }
                std::hint::black_box(acc);
                let _ = map.advise(memmap2::Advice::Random);
                let _ = slot.set((map, skip));
            }
        }
        Ok(Some((total, t0.elapsed().as_secs_f64())))
    }
}

/// Whether `bytes` more leave LUMA_ENGRAM_WARM_MARGIN_GB of MemAvailable, so nothing crowds out RAM or triggers swap.
/// Clean file-backed page cache is immediately reclaimable by the OS; a 3 GiB margin leaves ample room for runtime scratch
/// on tight-RAM arena configs.
fn ram_for(bytes: u64) -> bool {
    let margin_gb = std::env::var("LUMA_ENGRAM_WARM_MARGIN_GB").ok().and_then(|v| v.parse::<u64>().ok()).unwrap_or(3);
    let avail = std::fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|s| s.lines().find(|l| l.starts_with("MemAvailable:"))?.split_whitespace().nth(1)?.parse::<u64>().ok())
        .map_or(0, |kb| kb * 1024);
    avail >= bytes + (margin_gb << 30)
}

unsafe extern "C" {
    fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
}

/// a table file opened for pread gathers with no readahead (POSIX_FADV_RANDOM)
fn open_random(p: &Path) -> Result<std::fs::File> {
    use std::os::fd::AsRawFd;
    let f = std::fs::File::open(p).with_context(|| format!("open {}", p.display()))?;
    const POSIX_FADV_RANDOM: i32 = 1;
    unsafe { posix_fadvise(f.as_raw_fd(), 0, 0, POSIX_FADV_RANDOM) };
    Ok(f)
}

pub(crate) fn open_direct_opt(p: &Path) -> Option<std::fs::File> {
    use std::os::unix::fs::OpenOptionsExt;
    std::fs::OpenOptions::new().read(true).custom_flags(libc::O_DIRECT).open(p).ok()
}

/// Drop a read-only model file's pages (`drop_page_cache`): this process's page-table entries for its
/// mapping `map` if any (MADV_DONTNEED: the mapping stays valid, and a later read faults the page back in from the file,
/// unchanged: nothing writes these files or mappings), then the file's clean pages in the page cache
/// (POSIX_FADV_DONTNEED, which leaves pages that are still mapped: hence the madvise first).
pub fn drop_file_pages(file: &std::fs::File, map: Option<&memmap2::Mmap>) {
    use std::os::fd::AsRawFd;
    if let Some(m) = map {
        // SAFETY: a read-only shared file mapping; its pages repopulate from the file, which is never written
        let _ = unsafe { m.unchecked_advise(memmap2::UncheckedAdvice::DontNeed) };
    }
    const POSIX_FADV_DONTNEED: i32 = 4;
    unsafe { posix_fadvise(file.as_raw_fd(), 0, 0, POSIX_FADV_DONTNEED) };
}

/// LUMA_DROP_CACHE_DIRS: `drop_file_pages` on every regular file under the `:`-separated directories (recursively,
/// symlinks not followed); how many files
pub fn drop_dir_pages(dirs: &str) -> usize {
    fn walk(d: &Path, n: &mut usize) {
        let Ok(rd) = std::fs::read_dir(d) else { return };
        for e in rd.flatten() {
            let Ok(ft) = e.file_type() else { continue };
            if ft.is_dir() {
                walk(&e.path(), n);
            } else if ft.is_file()
                && let Ok(f) = std::fs::File::open(e.path())
            {
                drop_file_pages(&f, None);
                *n += 1;
            }
        }
    }
    let mut n = 0;
    for d in dirs.split(':').filter(|d| !d.is_empty()) {
        walk(Path::new(d), &mut n);
    }
    n
}

/// LUMA_DROP_CACHE (default on; 0 off): drop model files' pages once their bytes are where they are used
/// (`drop` runs `drop_file_pages` on each and says how many), logging the page cache, MemAvailable and this process's
/// resident file pages (RssFile) before and after; `what` names the files.
pub fn drop_page_cache(what: &str, drop: impl FnOnce() -> usize) {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| std::env::var("LUMA_DROP_CACHE").map_or(true, |v| v != "0"));
    if !*ON {
        return;
    }
    let gb = |path: &str, key: &str| {
        let kb = std::fs::read_to_string(path).ok().and_then(|s| s.lines().find(|l| l.starts_with(key))?.split_whitespace().nth(1)?.parse::<f64>().ok());
        kb.map_or(0.0, |kb| kb * 1024.0 / 1e9)
    };
    let mem = || (gb("/proc/meminfo", "Cached:"), gb("/proc/meminfo", "MemAvailable:"), gb("/proc/self/status", "RssFile:"));
    let ((c0, a0, r0), t) = (mem(), std::time::Instant::now());
    let n = drop();
    let (c1, a1, r1) = mem();
    eprintln!(
        "drop cache ({what}): {n} files in {:.1} s; page cache {c0:.1} -> {c1:.1} GB ({:.1} GB dropped), MemAvailable {a0:.1} -> {a1:.1} GB, RssFile {r0:.1} -> {r1:.1} GB",
        t.elapsed().as_secs_f64(),
        c0 - c1
    );
}

/// Where the weights live: kept alive for as long as the Mats point into them.
pub enum Source {
    Gguf(Gguf),
    Hf(SafeTensors),
}

pub struct Model {
    pub src: Source,
    pub cfg: Config,
    pub embed: Mat,
    pub out_norm: Vec<f32>,
    pub head: Mat,
    pub layers: Vec<Layer>,
    pub engram: Option<EngramTables>,
    /// RoPE for pure sliding-window layers and for compressed layers (YaRN, compress_rope_theta)
    pub ropes: (Rope, Rope),
}

fn experts_of(g: &Gguf, l: usize, cfg: &Config) -> Result<Vec<Expert>> {
    let n = cfg.n_experts;
    let types = |key: &str| -> Result<Option<Vec<u32>>> {
        match g.tensors.get(&format!("blk.{l}.{key}")) {
            None => Ok(None),
            Some(t) => {
                let b = g.bytes(t);
                anyhow::ensure!(b.len() >= 4 * n, "blk.{l}.{key}: {} bytes for {n} experts' types", b.len());
                Ok(Some((0..n).map(|i| u32::from_le_bytes(b[4 * i..4 * i + 4].try_into().unwrap())).collect()))
            }
        }
    };
    let tname = |ty: u32| match ty {
        42 => "q2_0",
        10 => "q2_k",
        11 => "q3_k",
        143 => "ptq1_0",
        39 => "mxfp4",
        16 => "iq2_xxs",
        17 => "iq2_xs",
        18 => "iq3_xxs",
        19 => "iq1_s",
        22 => "iq2_s",
        29 => "iq1_m",
        1010 => "t16k15",
        1011 => "t16k2",
        1012 => "t16k25",
        // EXL3 mul1 (harness/mix_experts.py's tensor names for per-expert mixes)
        1020 => "exl3m1k15",
        1021 => "exl3m1k2",
        1022 => "exl3m1k25",
        1023 => "exl3m1k3",
        1024 => "exl3m1k4",
        _ => "?",
    };
    let gu = types("ffn_exps_gu_type")?;
    let dn = types("ffn_exps_down_type")?;
    let pick = |role: &str, map: &Option<Vec<u32>>, e: usize, rows: usize| -> Result<Mat> {
        match map {
            None => Ok(Mat::from_gguf(g, g.get(&format!("blk.{l}.ffn_{role}_exps.weight"))?).sub(e * rows, rows)),
            Some(m) => {
                let ty = m[e];
                let t = g.get(&format!("blk.{l}.ffn_{role}_exps.{}.weight", tname(ty)))?;
                if GType::from_id(ty)? != t.ty {
                    bail!("blk.{l} expert {e}: type map {ty} vs tensor {:?}", t.ty);
                }
                // the type's experts in expert order; a typed tensor that holds every expert (a per-expert
                // mix that reflinks its majority source whole, harness/mix_experts.py --whole) is indexed by expert
                let slot = if t.dims.get(2) == Some(&(n as u64)) { e } else { m[..e].iter().filter(|&&x| x == ty).count() };
                Ok(Mat::from_gguf(g, t).sub(slot * rows, rows))
            }
        }
    };
    let ex: Vec<Expert> = (0..n)
        .map(|e| Ok(Expert { gate: pick("gate", &gu, e, cfg.inter)?, up: pick("up", &gu, e, cfg.inter)?, down: pick("down", &dn, e, cfg.dim)? }))
        .collect::<Result<_>>()?;
    // the CPU computes T16 / EXL3 experts in groups of 256 inputs (cpu::moe forward_t16); the load check is 128 (the GPU's
    // Hadamard blocks)
    let trellis = ex.iter().any(|x| crate::t16::k2(x.gate.ty).is_some() || crate::t16::k2(x.down.ty).is_some());
    anyhow::ensure!(!trellis || (cfg.dim % 256 == 0 && cfg.inter % 256 == 0), "blk.{l}: T16 / EXL3 experts need dim and inter in multiples of 256, not {} and {}", cfg.dim, cfg.inter);
    Ok(ex)
}

/// The Engram tables at `src`: an HF checkpoint dir (FP8 `layers.{l}.engram.embed.{weight,scale}`) or a
/// GGUF file whose per_layer_token_embd [hd][all engram layers' rows] holds the layers' rows concatenated in layer order
/// (llama.cpp's deepseek41 converter; Unsloth's engram/*.gguf_file, e.g. IQ4_NL).
fn engram_tables(cfg: &Config, src: &Path) -> Result<EngramTables> {
    let hd = cfg.engram_dim;
    if src.is_file() {
        let g = Gguf::open(src)?;
        let t = g.get("per_layer_token_embd.weight")?;
        let total: u64 = cfg.engram_rows.iter().sum();
        anyhow::ensure!(t.dims == [hd as u64, total], "{}: per_layer_token_embd {:?}, want [{hd}, {total}]", src.display(), t.dims);
        let rb = t.ty.row_bytes(hd);
        let mut first = 0u64;
        let parts: Vec<_> = cfg
            .engram_rows
            .iter()
            .map(|&n| {
                let p = vec![EngramPart { file: 0, off: t.offset + first * rb as u64, bytes: rb }];
                first += n;
                p
            })
            .collect();
        // the shard that holds the table (its offset is within that file): Gguf::open read every split shard
        return Ok(EngramTables { fmt: EngramFmt::Gguf(t.ty), files: vec![open_random(&g.paths[t.shard])?], direct_files: vec![None], parts, rows: cfg.engram_rows.clone(), scale_maps: vec![], scales: vec![] });
    }
    let names: Vec<(String, String)> = cfg
        .engram_layers
        .iter()
        .map(|l| (format!("layers.{l}.engram.embed.weight"), format!("layers.{l}.engram.embed.scale")))
        .collect();
    let want: Vec<&str> = names.iter().flat_map(|(a, b)| [a.as_str(), b.as_str()]).collect();
    let st = SafeTensors::open(src, &want)?;
    let (mut parts, mut rows) = (vec![], vec![]);
    for (wn, sn) in &names {
        let (w, s) = (st.get(wn)?, st.get(sn)?);
        anyhow::ensure!(w.shape.len() == 2 && w.shape[1] == hd && s.shape == [w.shape[0], hd / 32], "{wn}: shape {:?}, scales {:?}", w.shape, s.shape);
        parts.push(vec![EngramPart { file: w.file, off: w.start as u64, bytes: hd }, EngramPart { file: s.file, off: s.start as u64, bytes: hd / 32 }]);
        rows.push(w.shape[0] as u64);
    }
    let files = st.files.iter().map(|p| open_random(p)).collect::<Result<_>>()?;
    let direct_files = st.files.iter().map(|p| open_direct_opt(p)).collect();
    let scale_maps = (0..parts.len()).map(|_| std::sync::OnceLock::new()).collect();
    let scales = (0..parts.len()).map(|_| std::sync::OnceLock::new()).collect();
    Ok(EngramTables { fmt: EngramFmt::Fp8, files, direct_files, parts, rows, scale_maps, scales })
}

fn ropes(cfg: &Config) -> (Rope, Rope) {
    (
        Rope::new(cfg.rope_dim, 0, cfg.rope_theta, cfg.rope_factor, cfg.beta_fast, cfg.beta_slow),
        Rope::new(cfg.rope_dim, cfg.original_seq_len, cfg.compress_rope_theta, cfg.rope_factor, cfg.beta_fast, cfg.beta_slow),
    )
}

impl Model {
    /// A GGUF export (dense Q8_0/Q6_K/Q5_K/F16/BF16/F32, routed experts Q2_0/PTQ1_0/Q3_K/...); Engram rows from the HF
    /// checkpoint dir or a GGUF table file (engram_tables).
    pub fn load(gguf: &Path, engram_dir: Option<&Path>) -> Result<Model> {
        let g = Gguf::open(gguf)?;
        let cfg = Config::from_gguf(&g)?;
        let m = |n: &str| -> Result<Mat> { Ok(Mat::from_gguf(&g, g.get(n)?)) };
        let om = |n: &str| -> Option<Mat> { g.tensors.get(n).map(|t| Mat::from_gguf(&g, t)) };
        let v = |n: &str| -> Result<Vec<f32>> { Ok(mat_f32(&m(n)?)) };
        let ov = |n: &str| -> Result<Option<Vec<f32>>> { om(n).map(|x| Ok(mat_f32(&x))).transpose() };
        let mut layers = vec![];
        for l in 0..cfg.n_layers {
            let p = |s: &str| format!("blk.{l}.{s}");
            let engram_qk = match (ov(&p("engram_q_norm.weight"))?, ov(&p("engram_k_norm.weight"))?) {
                (Some(q), Some(k)) => Some(q.iter().zip(&k).map(|(a, b)| a * b).collect()),
                _ => None,
            };
            layers.push(Layer {
                id: l,
                ratio: cfg.compress_ratios[l],
                attn_norm: v(&p("attn_norm.weight"))?,
                ffn_norm: v(&p("ffn_norm.weight"))?,
                q_a: m(&p("attn_q_a.weight"))?,
                q_a_norm: v(&p("attn_q_a_norm.weight"))?,
                q_b: m(&p("attn_q_b.weight"))?,
                kv: m(&p("attn_kv.weight"))?,
                kv_norm: v(&p("attn_kv_a_norm.weight"))?,
                o_a: m(&p("attn_output_a.weight"))?,
                o_b: m(&p("attn_output_b.weight"))?,
                sinks: v(&p("attn_sinks.weight"))?,
                comp_kv: om(&p("attn_compressor_kv.weight")),
                comp_gate: om(&p("attn_compressor_gate.weight")),
                comp_norm: ov(&p("attn_compressor_norm.weight"))?,
                idx_q_b: om(&p("indexer.attn_q_b.weight")),
                idx_proj: om(&p("indexer.proj.weight")),
                idx_k: om(&p("indexer.attn_k.weight")),
                idx_k_norm: ov(&p("indexer.k_norm.weight"))?,
                hc_attn_fn: Wide::new(m(&p("hc_attn_fn.weight"))?),
                hc_attn_base: v(&p("hc_attn_base.weight"))?,
                hc_attn_scale: v(&p("hc_attn_scale.weight"))?,
                hc_ffn_fn: Wide::new(m(&p("hc_ffn_fn.weight"))?),
                hc_ffn_base: v(&p("hc_ffn_base.weight"))?,
                hc_ffn_scale: v(&p("hc_ffn_scale.weight"))?,
                gate_w: Wide::new(m(&p("ffn_gate_inp.weight"))?),
                gate_bias: v(&p("exp_probs_b.bias"))?,
                gate_bias_vl: ov(&p("exp_probs_b_vl.bias"))?,
                experts: experts_of(&g, l, &cfg)?,
                sh_gate: m(&p("ffn_gate_shexp.weight"))?,
                sh_up: m(&p("ffn_up_shexp.weight"))?,
                sh_down: m(&p("ffn_down_shexp.weight"))?,
                engram_kv: om(&p("engram_kv.weight")),
                engram_qk,
            });
        }
        let engram = engram_dir.map(|d| engram_tables(&cfg, d)).transpose()?;
        Ok(Model {
            embed: m("token_embd.weight")?,
            out_norm: v("output_norm.weight")?,
            head: m("output.weight")?,
            layers,
            engram,
            ropes: ropes(&cfg),
            cfg,
            src: Source::Gguf(g),
        })
    }

    /// DeepSeek's own checkpoint (FP8 dense, FP4 experts): the exact reference. Engram from the same dir.
    pub fn load_hf(dir: &Path) -> Result<Model> {
        let cfg = Config::from_hf(dir)?;
        let st = SafeTensors::open(dir, &[])?;
        let m = |n: &str| -> Result<Mat> { hf_mat(&st, n) };
        let om = |n: &str| -> Result<Option<Mat>> { if st.tensors.contains_key(n) { Ok(Some(hf_mat(&st, n)?)) } else { Ok(None) } };
        let v = |n: &str| -> Result<Vec<f32>> { Ok(mat_f32(&hf_mat(&st, n)?)) };
        let ov = |n: &str| -> Result<Option<Vec<f32>>> { om(n)?.map(|x| Ok(mat_f32(&x))).transpose() };
        let mut layers = vec![];
        for l in 0..cfg.n_layers {
            let p = |s: &str| format!("layers.{l}.{s}");
            let engram_qk = match (ov(&p("engram.q_weight"))?, ov(&p("engram.k_weight"))?) {
                (Some(q), Some(k)) => Some(q.iter().zip(&k).map(|(a, b)| a * b).collect()),
                _ => None,
            };
            let experts = (0..cfg.n_experts)
                .map(|e| {
                    Ok(Expert {
                        gate: m(&p(&format!("ffn.experts.{e}.w1.weight")))?,
                        up: m(&p(&format!("ffn.experts.{e}.w3.weight")))?,
                        down: m(&p(&format!("ffn.experts.{e}.w2.weight")))?,
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            layers.push(Layer {
                id: l,
                ratio: cfg.compress_ratios[l],
                attn_norm: v(&p("attn_norm.weight"))?,
                ffn_norm: v(&p("ffn_norm.weight"))?,
                q_a: m(&p("attn.wq_a.weight"))?,
                q_a_norm: v(&p("attn.q_norm.weight"))?,
                q_b: m(&p("attn.wq_b.weight"))?,
                kv: m(&p("attn.wkv.weight"))?,
                kv_norm: v(&p("attn.kv_norm.weight"))?,
                o_a: { let mut o = m(&p("attn.wo_a.weight"))?; o.act_fp8 = false; o }, // o is quantized explicitly before wo_a
                o_b: m(&p("attn.wo_b.weight"))?,
                sinks: v(&p("attn.attn_sink"))?,
                comp_kv: om(&p("attn.compressor.wkv.weight"))?,
                comp_gate: om(&p("attn.compressor.wgate.weight"))?,
                comp_norm: ov(&p("attn.compressor.norm.weight"))?,
                idx_q_b: om(&p("attn.indexer.wq_b.weight"))?,
                idx_proj: om(&p("attn.indexer.weights_proj.weight"))?,
                idx_k: om(&p("attn.indexer.wk.weight"))?,
                idx_k_norm: ov(&p("attn.indexer.k_norm.weight"))?,
                hc_attn_fn: Wide::new(hf_mat(&st, &p("hc_attn_fn"))?),
                hc_attn_base: v(&p("hc_attn_base"))?,
                hc_attn_scale: v(&p("hc_attn_scale"))?,
                hc_ffn_fn: Wide::new(hf_mat(&st, &p("hc_ffn_fn"))?),
                hc_ffn_base: v(&p("hc_ffn_base"))?,
                hc_ffn_scale: v(&p("hc_ffn_scale"))?,
                gate_w: Wide::new(hf_mat(&st, &p("ffn.gate.weight"))?),
                gate_bias: v(&p("ffn.gate.bias"))?,
                gate_bias_vl: ov(&p("ffn.gate.bias_vl"))?,
                experts,
                sh_gate: m(&p("ffn.shared_experts.w1.weight"))?,
                sh_up: m(&p("ffn.shared_experts.w3.weight"))?,
                sh_down: m(&p("ffn.shared_experts.w2.weight"))?,
                engram_kv: om(&p("engram.wkv.weight"))?,
                engram_qk,
            });
        }
        let engram = Some(engram_tables(&cfg, dir)?);
        Ok(Model {
            embed: m("embed.weight")?,
            out_norm: v("norm.weight")?,
            head: m("head.weight")?,
            layers,
            engram,
            ropes: ropes(&cfg),
            cfg,
            src: Source::Hf(st),
        })
    }
}

/// An HF tensor as a Mat: F8_E4M3 (+ .scale 32x32 blocks), I8 = packed FP4 (+ .scale per 32), BF16/F16/F32.
pub fn hf_mat_pub(st: &SafeTensors, name: &str) -> Result<Mat> {
    hf_mat(st, name)
}

pub fn mat_f32_pub(m: &Mat) -> Vec<f32> {
    mat_f32(m)
}

fn hf_mat(st: &SafeTensors, name: &str) -> Result<Mat> {
    let t = st.get(name)?;
    let (rows, cols) = match t.shape.len() {
        1 => (1, t.shape[0]),
        2 => (t.shape[0], t.shape[1]),
        _ => bail!("{name}: shape {:?}", t.shape),
    };
    // the E8M0 scales the matrix reads (`Mat::scale_bytes`, `Mat::dequant`): FP8 per 32 x 32 block, FP4 per 32 of a row
    let scale_of = |n: &str, need: usize| -> Result<*const u8> {
        let s = st.bytes(st.get(&(n.strip_suffix(".weight").unwrap_or(n).to_string() + ".scale"))?);
        anyhow::ensure!(s.len() >= need, "{n}: {} scale bytes, {need} needed", s.len());
        Ok(s.as_ptr())
    };
    let (ty, cols, scale, act) = match t.dtype.as_str() {
        "F8_E4M3" => (GType::Fp8B32, cols, scale_of(name, rows.div_ceil(32) * (cols / 32))?, true),
        "I8" => (GType::Fp4, cols * 2, scale_of(name, rows * (cols * 2 / 32))?, true),
        "BF16" => (GType::BF16, cols, std::ptr::null(), false),
        "F16" => (GType::F16, cols, std::ptr::null(), false),
        "F32" => (GType::F32, cols, std::ptr::null(), false),
        d => bail!("{name}: dtype {d}"),
    };
    // (the safetensors reader checked the bytes against the shape and dtype: rows x row_bytes(cols) of them)
    Ok(Mat { name: name.to_string(), ty, data: st.bytes(t).as_ptr(), scale, row0: 0, rows, cols, act_fp8: act })
}

// ------------------------------------------------------------------ reference forward state

pub struct LayerState {
    pub window: Vec<Vec<f32>>, // ring of `window` slots, head_dim each (post-RoPE, fp8 fake-quantized)
    pub comp_kv_state: Vec<Vec<f32>>,
    pub comp_score_state: Vec<Vec<f32>>,
    pub comp_cache: Vec<Vec<f32>>, // compressed latents (post-RoPE, fp4 fake-quantized)
    pub idx_k_cache: Vec<Vec<f32>>,
}

pub struct RefState {
    pub pos: usize,
    pub h: Vec<f32>, // hc x dim residual stream
    pub layers: Vec<LayerState>,
    pub engram_hist: Vec<i64>, // compressed token ids
    // shared runtime (model.py SharedAttentionRuntime)
    comp_src: usize,
    idxk_src: usize,
    topk: Vec<i32>,
    candidates: Vec<bool>,
    /// routed experts picked per token: routes[token][layer] = top-k ids
    pub routes: Vec<Vec<Vec<u16>>>,
    /// DSpark input of the newest token: mean over hc copies of the stream entering each target layer
    pub main_hidden: Vec<f32>,
}

impl RefState {
    pub fn new(m: &Model) -> RefState {
        let c = &m.cfg;
        let layers = (0..c.n_layers)
            .map(|l| {
                let r = c.compress_ratios[l].max(1);
                LayerState {
                    window: vec![vec![0f32; c.head_dim]; c.window],
                    comp_kv_state: vec![vec![0f32; c.head_dim]; r],
                    comp_score_state: vec![vec![f32::NEG_INFINITY; c.head_dim]; r],
                    comp_cache: vec![],
                    idx_k_cache: vec![],
                }
            })
            .collect();
        RefState {
            pos: 0,
            h: vec![],
            layers,
            engram_hist: vec![],
            comp_src: usize::MAX,
            idxk_src: usize::MAX,
            topk: vec![],
            candidates: vec![],
            routes: vec![],
            main_hidden: vec![],
        }
    }
}

fn lin(_m: &Model, w: &Mat, x: &[f32]) -> Vec<f32> {
    let mut y = vec![0f32; w.rows];
    matvec(w, x, &mut y);
    y
}

/// model.py Block.hc_mixes + hc_split_sinkhorn for one token -> (pre[hc], post[hc], comb[hc][hc])
pub fn hc_mixes_pub(c: &Config, h: &[f32], fn_w: &[f32], scale: &[f32], base: &[f32]) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    hc_mixes(c, h, fn_w, scale, base)
}

fn hc_mixes(c: &Config, h: &[f32], fn_w: &[f32], scale: &[f32], base: &[f32]) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let hc = c.hc;
    let n = h.len();
    let ms = h.iter().map(|v| v * v).sum::<f32>() / n as f32;
    let r = 1.0 / (ms + c.eps).sqrt();
    let mix_hc = (2 + hc) * hc;
    let mixes: Vec<f32> = (0..mix_hc).map(|i| dot(&fn_w[i * n..(i + 1) * n], h) * r).collect();
    let eps = c.hc_eps;
    let pre: Vec<f32> = (0..hc).map(|j| sigmoid(mixes[j] * scale[0] + base[j]) + eps).collect();
    let post: Vec<f32> = (0..hc).map(|j| 2.0 * sigmoid(mixes[j + hc] * scale[1] + base[j + hc])).collect();
    let mut comb = vec![0f32; hc * hc];
    for j in 0..hc {
        for k in 0..hc {
            comb[j * hc + k] = mixes[j * hc + k + 2 * hc] * scale[2] + base[j * hc + k + 2 * hc];
        }
    }
    // row softmax + eps
    for j in 0..hc {
        let row = &mut comb[j * hc..(j + 1) * hc];
        let mx = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut s = 0.0;
        for v in row.iter_mut() {
            *v = (*v - mx).exp();
            s += *v;
        }
        for v in row.iter_mut() {
            *v = *v / s + eps;
        }
    }
    let col_norm = |comb: &mut Vec<f32>| {
        for k in 0..hc {
            let s: f32 = (0..hc).map(|j| comb[j * hc + k]).sum();
            for j in 0..hc {
                comb[j * hc + k] /= s + eps;
            }
        }
    };
    col_norm(&mut comb);
    for _ in 0..c.sinkhorn_iters - 1 {
        for j in 0..hc {
            let s: f32 = comb[j * hc..(j + 1) * hc].iter().sum();
            for k in 0..hc {
                comb[j * hc + k] /= s + eps;
            }
        }
        col_norm(&mut comb);
    }
    (pre, post, comb)
}

pub fn hc_pre_pub(c: &Config, h: &[f32], mix: &[f32]) -> Vec<f32> {
    hc_pre(c, h, mix)
}

fn hc_pre(c: &Config, h: &[f32], mix: &[f32]) -> Vec<f32> {
    let d = c.dim;
    let mut y = vec![0f32; d];
    for (k, w) in mix.iter().enumerate() {
        for i in 0..d {
            y[i] += w * h[k * d + i];
        }
    }
    round_bf16_slice(&mut y);
    y
}

pub fn hc_post_pub(c: &Config, x: &[f32], res: &[f32], post: &[f32], comb: &[f32]) -> Vec<f32> {
    hc_post(c, x, res, post, comb)
}

fn hc_post(c: &Config, x: &[f32], res: &[f32], post: &[f32], comb: &[f32]) -> Vec<f32> {
    let (d, hc) = (c.dim, c.hc);
    let mut y = vec![0f32; hc * d];
    for k in 0..hc {
        for i in 0..d {
            let mut v = post[k] * x[i];
            for j in 0..hc {
                v += comb[j * hc + k] * res[j * d + i];
            }
            y[k * d + i] = round_bf16(v);
        }
    }
    y
}

impl Model {
    /// `drop_file_pages` on every file the model reads (GGUF or HF shards, Engram tables); how many.
    pub fn drop_pages(&self) -> usize {
        let n = match &self.src {
            Source::Gguf(g) => g.drop_pages(),
            Source::Hf(st) => st.drop_pages(),
        };
        let engram = self.engram.as_ref().map_or(&[][..], |e| &e.files[..]);
        engram.iter().for_each(|f| drop_file_pages(f, None));
        n + engram.len()
    }

    /// Precomputed per-head hash table offsets for engram layer `li` (`engram_hashes_into`).
    pub fn engram_layer_offsets(&self, li: usize) -> Vec<u64> {
        let c = &self.cfg;
        let per_layer = (c.engram_ngram - 1) * c.engram_heads;
        let primes = &c.engram_primes[li * per_layer..(li + 1) * per_layer];
        let mut offsets = vec![0u64; per_layer];
        for i in 1..per_layer {
            offsets[i] = offsets[i - 1] + primes[i - 1];
        }
        offsets
    }

    /// [DS-P43] Zero-allocation hash ids of the 2..max_ngram n-grams ending at position `t` of `hist` for engram layer `li`,
    /// writing `(engram_ngram - 1) * engram_heads` values into `out` (exact match to `engram_hashes_for(&hist[..=t], li)`).
    pub fn engram_hashes_into(&self, hist: &[i64], t: usize, li: usize, offsets: &[u64], out: &mut [u64]) {
        let c = &self.cfg;
        let n = c.engram_ngram;
        let mult = &c.engram_multipliers[li * n..(li + 1) * n];
        let per_layer = (n - 1) * c.engram_heads;
        let primes = &c.engram_primes[li * per_layer..(li + 1) * per_layer];
        debug_assert_eq!(offsets.len(), per_layer);
        debug_assert_eq!(out.len(), per_layer);
        let src0 = hist[t];
        let mut blocked = src0 == -1;
        let tok0 = if blocked { c.engram_pad } else { src0 };
        let mut rolling = tok0.wrapping_mul(mult[0] as i64);
        for i in 1..n {
            let src = if t >= i { hist[t - i] } else { -1 };
            blocked = blocked || t < i || src == -1;
            let toki = if blocked { c.engram_pad } else { src };
            rolling ^= toki.wrapping_mul(mult[i] as i64);
            for hd in 0..c.engram_heads {
                let col = (i - 1) * c.engram_heads + hd;
                out[col] = (rolling.rem_euclid(primes[col] as i64)) as u64 + offsets[col];
            }
        }
    }

    /// hash ids of the 2..max_ngram n-grams ending at the newest position of `hist` (compressed token ids),
    /// model.py NgramHashState, for engram layer `li`
    pub fn engram_hashes_for(&self, hist: &[i64], li: usize) -> Vec<u64> {
        let c = &self.cfg;
        let per_layer = (c.engram_ngram - 1) * c.engram_heads;
        let offsets = self.engram_layer_offsets(li);
        let mut out = vec![0u64; per_layer];
        self.engram_hashes_into(hist, hist.len() - 1, li, &offsets, &mut out);
        out
    }

    fn engram(&self, st: &mut RefState, l: &Layer) -> Result<()> {
        let c = &self.cfg;
        let li = c.engram_layers.iter().position(|&x| x == l.id).unwrap();
        let tabs = self.engram.as_ref().context("engram tables not loaded (--engram DIR or GGUF table)")?;
        let hd = c.engram_dim;
        let ids = self.engram_hashes_for(&st.engram_hist, li);
        let mut e = vec![0f32; ids.len() * hd];
        let mut raw = vec![0u8; tabs.row_bytes()];
        for (o, &row) in e.chunks_exact_mut(hd).zip(&ids) {
            tabs.read_row(li, row, &mut raw, o)?;
        }
        let kv = lin(self, l.engram_kv.as_ref().unwrap(), &e);
        let d = c.dim;
        let (key, value) = kv.split_at(c.hc * d);
        let w = l.engram_qk.as_ref().unwrap();
        for k in 0..c.hc {
            let h = &st.h[k * d..(k + 1) * d];
            let kk = &key[k * d..(k + 1) * d];
            let rh = 1.0 / (h.iter().map(|v| v * v).sum::<f32>() / d as f32 + c.eps).sqrt();
            let rk = 1.0 / (kk.iter().map(|v| v * v).sum::<f32>() / d as f32 + c.eps).sqrt();
            let dt: f32 = (0..d).map(|i| h[i] * w[k * d + i] * kk[i]).sum::<f32>() * rh * rk / (d as f32).sqrt();
            let gate = sigmoid(dt.abs().max(1e-6).sqrt().copysign(dt));
            for i in 0..d {
                st.h[k * d + i] = round_bf16(st.h[k * d + i] + gate * value[i]);
            }
        }
        Ok(())
    }

    fn attention(&self, st: &mut RefState, l: &Layer, x: &[f32]) -> Vec<f32> {
        let c = &self.cfg;
        let t = st.pos;
        let (hd, rd, nh) = (c.head_dim, c.rope_dim, c.n_heads);
        let rope = if l.ratio > 0 { &self.ropes.1 } else { &self.ropes.0 };
        let mut qr = lin(self, &l.q_a, x);
        rmsnorm_inplace(&mut qr, &l.q_a_norm, c.eps);
        round_bf16_slice(&mut qr);
        let mut q = lin(self, &l.q_b, &qr);
        for h in 0..nh {
            rope.apply(&mut q[h * hd + hd - rd..(h + 1) * hd], t, false);
        }
        let mut kv = lin(self, &l.kv, x);
        rmsnorm_inplace(&mut kv, &l.kv_norm, c.eps);
        rope.apply(&mut kv[hd - rd..], t, false);
        fake_fp8(&mut kv, 32);
        let w = c.window;
        st.layers[l.id].window[t % w] = kv;
        // window slots in ring order (oldest first), -1 = empty
        let oldest = t % w + 1;
        let mut slots: Vec<i64> = (oldest..w).chain(0..oldest).map(|i| i as i64).collect();
        for s in slots.iter_mut() {
            if *s as usize > t {
                *s = -1;
            }
        }
        // compressed rows this query reads
        let mut comp_rows: Vec<Vec<f32>> = vec![];
        if l.ratio > 0 {
            let ratio = l.ratio;
            let compress_len = (t + 1) / ratio;
            let is_kv_src = c.kv_sources.contains(&l.id);
            let mut latent: Option<Vec<f32>> = None;
            if is_kv_src {
                let ls = &mut st.layers[l.id];
                if ratio == 1 {
                    let mut v = lin(self, l.comp_kv.as_ref().unwrap(), x);
                    rmsnorm_inplace(&mut v, l.comp_norm.as_ref().unwrap(), c.eps);
                    latent = Some(v);
                } else {
                    let kvp = lin(self, l.comp_kv.as_ref().unwrap(), x);
                    let sc = lin(self, l.comp_gate.as_ref().unwrap(), x);
                    let slot = t % ratio;
                    ls.comp_kv_state[slot] = kvp;
                    ls.comp_score_state[slot] = sc;
                    if (t + 1) % ratio == 0 {
                        let mut v = vec![0f32; hd];
                        for j in 0..hd {
                            let mx = (0..ratio).map(|s| ls.comp_score_state[s][j]).fold(f32::NEG_INFINITY, f32::max);
                            let den: f32 = (0..ratio).map(|s| (ls.comp_score_state[s][j] - mx).exp()).sum();
                            v[j] = (0..ratio)
                                .map(|s| ls.comp_kv_state[s][j] * (ls.comp_score_state[s][j] - mx).exp() / den)
                                .sum();
                        }
                        round_bf16_slice(&mut v);
                        rmsnorm_inplace(&mut v, l.comp_norm.as_ref().unwrap(), c.eps);
                        latent = Some(v);
                    }
                }
                st.comp_src = l.id;
            }
            // indexer
            if c.index_sources.contains(&l.id) {
                if compress_len == 0 {
                    st.topk = vec![];
                } else {
                    st.topk = self.indexer(st, l, x, &qr, latent.as_deref(), w as i32);
                }
            }
            if let Some(mut lat) = latent {
                rope.apply(&mut lat[hd - rd..], t + 1 - ratio, false);
                fake_fp4(&mut lat, 16, true);
                st.layers[l.id].comp_cache.push(lat);
            }
            let src = &st.layers[st.comp_src].comp_cache;
            for &i in &st.topk {
                if i >= 0 {
                    comp_rows.push(src[i as usize - w].clone());
                }
            }
        }
        // sparse attention over window slots + compressed rows, MQA (one kv row is key and value), sink
        let scale = 1.0 / (hd as f32).sqrt();
        let ls = &st.layers[l.id];
        let rows: Vec<&Vec<f32>> = slots
            .iter()
            .filter(|&&s| s >= 0)
            .map(|&s| &ls.window[s as usize])
            .chain(comp_rows.iter())
            .collect();
        let mut o = vec![0f32; nh * hd];
        for h in 0..nh {
            let qh = &q[h * hd..(h + 1) * hd];
            let sc: Vec<f32> = rows.iter().map(|r| dot(qh, r) * scale).collect();
            let mx = sc.iter().cloned().fold(-1e30f32, f32::max);
            let ex: Vec<f32> = sc.iter().map(|s| (s - mx).exp()).collect();
            let den: f32 = ex.iter().sum::<f32>() + (l.sinks[h] - mx).exp();
            let oh = &mut o[h * hd..(h + 1) * hd];
            for (e, r) in ex.iter().zip(&rows) {
                let p = e / den;
                for j in 0..hd {
                    oh[j] += p * r[j];
                }
            }
            round_bf16_slice(oh);
            rope.apply(&mut oh[hd - rd..], t, true);
        }
        // grouped low-rank output projection
        let gsz = nh * hd / c.o_groups;
        let mut r = vec![0f32; c.o_groups * c.o_lora];
        for gi in 0..c.o_groups {
            let og = &mut o[gi * gsz..(gi + 1) * gsz];
            fake_fp8(og, 32);
            let wa = l.o_a.sub(gi * c.o_lora, c.o_lora);
            assert_eq!(wa.cols, gsz);
            matvec(&wa, og, &mut r[gi * c.o_lora..(gi + 1) * c.o_lora]);
        }
        round_bf16_slice(&mut r);
        lin(self, &l.o_b, &r)
    }

    fn indexer(&self, st: &mut RefState, l: &Layer, x: &[f32], qr: &[f32], latent: Option<&[f32]>, offset: i32) -> Vec<i32> {
        let c = &self.cfg;
        let t = st.pos;
        let ratio = l.ratio;
        let (id, rd, nh) = (c.idx_dim, c.rope_dim, c.idx_heads);
        let rope = &self.ropes.1;
        let owns_k = c.kv_sources.contains(&l.id);
        if owns_k {
            if let Some(lat) = latent {
                let mut k = lin(self, l.idx_k.as_ref().unwrap(), lat);
                rmsnorm_inplace(&mut k, l.idx_k_norm.as_ref().unwrap(), c.eps);
                rope.apply(&mut k[id - rd..], t + 1 - ratio, false);
                fake_fp4(&mut k, 32, false);
                st.layers[l.id].idx_k_cache.push(k);
            }
            st.idxk_src = l.id;
        }
        let mut q = lin(self, l.idx_q_b.as_ref().unwrap(), qr);
        for h in 0..nh {
            rope.apply(&mut q[h * id + id - rd..(h + 1) * id], t, false);
            fake_fp4(&mut q[h * id..(h + 1) * id], 32, false);
        }
        let wts = lin(self, l.idx_proj.as_ref().unwrap(), x);
        let wscale = (id as f32).powf(-0.5) * (nh as f32).powf(-0.5);
        let kc = &st.layers[st.idxk_src].idx_k_cache;
        let end = (t + 1) / ratio;
        let mut score: Vec<f32> = (0..end)
            .map(|s| {
                let k = &kc[s];
                (0..nh).map(|h| dot(&q[h * id..(h + 1) * id], k).max(0.0) * round_bf16(wts[h] * wscale)).sum()
            })
            .collect();
        let compress_len = end;
        if l.id == c.cand_layer {
            // level one: keep the best candidate blocks, pin the newest
            let bs = c.cand_block;
            let nb = end.div_ceil(bs);
            let mut bscore: Vec<f32> =
                (0..nb).map(|b| score[b * bs..((b + 1) * bs).min(end)].iter().cloned().fold(f32::NEG_INFINITY, f32::max)).collect();
            let last = (compress_len - 1) / bs;
            bscore[last] = f32::INFINITY;
            let mut order: Vec<usize> = (0..nb).collect();
            order.sort_by(|&a, &b| bscore[b].partial_cmp(&bscore[a]).unwrap());
            let mut keep = vec![false; end];
            for &b in order.iter().take(c.cand_blocks.min(nb)) {
                if bscore[b] > f32::NEG_INFINITY {
                    for i in b * bs..((b + 1) * bs).min(end) {
                        keep[i] = true;
                    }
                }
            }
            st.candidates = keep;
        } else if l.id > c.cand_layer {
            for (s, v) in score.iter_mut().enumerate() {
                if !st.candidates.get(s).copied().unwrap_or(false) {
                    *v = f32::NEG_INFINITY;
                }
            }
        }
        let k = c.idx_topk.min(end);
        let mut order: Vec<usize> = (0..end).collect();
        order.sort_by(|&a, &b| score[b].partial_cmp(&score[a]).unwrap().then(a.cmp(&b)));
        let mut idx: Vec<usize> = order[..k].to_vec();
        idx.sort();
        idx.iter().map(|&i| if i < compress_len && score[i] > f32::NEG_INFINITY { i as i32 + offset } else { -1 }).collect()
    }

    fn moe(&self, l: &Layer, x: &[f32], route_log: &mut Vec<u16>) -> Vec<f32> {
        let c = &self.cfg;
        let d = c.dim;
        let scores: Vec<f32> = (0..c.n_experts).map(|e| softplus(dot(&l.gate_w[e * d..(e + 1) * d], x)).sqrt()).collect();
        let mut order: Vec<usize> = (0..c.n_experts).collect();
        order.sort_by(|&a, &b| (scores[b] + l.gate_bias[b]).partial_cmp(&(scores[a] + l.gate_bias[a])).unwrap());
        let sel = &order[..c.top_k];
        route_log.extend(sel.iter().map(|&e| e as u16));
        if std::env::var_os("LUMA_ROUTES").is_some() {
            let mut sk: Vec<f32> = order.iter().take(8).map(|&e| scores[e] + l.gate_bias[e]).collect();
            sk.iter_mut().for_each(|v| *v = (*v * 1e4).round() / 1e4);
            eprintln!("ref l{} {:?} keys {:?}", l.id, sel, sk);
        }
        let wsum: f32 = sel.iter().map(|&e| scores[e]).sum::<f32>() + 1e-20;
        let mut y = vec![0f32; d];
        let mut run = |ex: (&Mat, &Mat, &Mat), wt: f32| {
            let g = lin(self, ex.0, x);
            let u = lin(self, ex.1, x);
            let lim = c.swiglu_limit;
            let hmid: Vec<f32> = g
                .iter()
                .zip(&u)
                .map(|(&g, &u)| round_bf16(silu(g.min(lim)) * u.clamp(-lim, lim) * wt))
                .collect();
            let o = lin(self, ex.2, &hmid);
            for i in 0..d {
                y[i] += o[i];
            }
        };
        for &e in sel {
            let ex = &l.experts[e];
            run((&ex.gate, &ex.up, &ex.down), scores[e] / wsum * c.route_scale);
        }
        run((&l.sh_gate, &l.sh_up, &l.sh_down), 1.0);
        round_bf16_slice(&mut y);
        y
    }

    /// Feed one token, return the logits for the next one.
    pub fn ref_step(&self, st: &mut RefState, token: u32) -> Result<Vec<f32>> {
        let c = &self.cfg;
        let d = c.dim;
        st.engram_hist.push(c.engram_token_map[token as usize] as i64);
        let mut e = vec![0f32; d];
        self.embed.dequant(token as usize, &mut e);
        st.h = (0..c.hc).flat_map(|_| e.iter().cloned()).collect();
        let mut pre_mix = vec![0f32; c.hc];
        pre_mix[0] = 1.0;
        let mut routes = vec![];
        st.main_hidden.clear();
        for l in &self.layers {
            if l.engram_kv.is_some() {
                self.engram(st, l)?;
            }
            if c.dspark_targets.contains(&l.id) {
                for i in 0..d {
                    let v: f32 = (0..c.hc).map(|k| st.h[k * d + i]).sum::<f32>() / c.hc as f32;
                    st.main_hidden.push(round_bf16(v));
                }
            }
            let res = st.h.clone();
            let (a_pre, a_post, a_comb) = hc_mixes(c, &st.h, &l.hc_attn_fn, &l.hc_attn_scale, &l.hc_attn_base);
            let mut x = hc_pre(c, &st.h, &pre_mix);
            rmsnorm_inplace(&mut x, &l.attn_norm, c.eps);
            round_bf16_slice(&mut x);
            let a = self.attention(st, l, &x);
            st.h = hc_post(c, &a, &res, &a_post, &a_comb);
            let res = st.h.clone();
            let (f_pre, f_post, f_comb) = hc_mixes(c, &st.h, &l.hc_ffn_fn, &l.hc_ffn_scale, &l.hc_ffn_base);
            let mut x = hc_pre(c, &st.h, &a_pre);
            rmsnorm_inplace(&mut x, &l.ffn_norm, c.eps);
            round_bf16_slice(&mut x);
            let mut rl = vec![];
            let f = self.moe(l, &x, &mut rl);
            routes.push(rl);
            st.h = hc_post(c, &f, &res, &f_post, &f_comb);
            pre_mix = f_pre;
            dump("ref", st.pos, l.id, &st.h);
        }
        let mut x = hc_pre(c, &st.h, &pre_mix);
        rmsnorm_inplace(&mut x, &self.out_norm, c.eps);
        st.pos += 1;
        st.routes.push(routes);
        Ok(lin(self, &self.head, &x))
    }
}

pub fn fp8_e4m3_to_f32(b: u8) -> f32 {
    let s = if b & 0x80 != 0 { -1.0 } else { 1.0 };
    let e = ((b >> 3) & 0xF) as i32;
    let m = (b & 7) as f32;
    if e == 0 {
        s * m * 2f32.powi(-9)
    } else if e == 15 && (b & 7) == 7 {
        f32::NAN
    } else {
        s * (1.0 + m / 8.0) * 2f32.powi(e - 7)
    }
}

pub fn e8m0_to_f32(b: u8) -> f32 {
    f32::from_bits((b as u32) << 23)
}

/// LUMA_DUMP=dir: write the residual stream after every layer for positions < 4 (debugging GPU vs reference)
pub fn dump(tag: &str, pos: usize, layer: usize, h: &[f32]) {
    if let Ok(dir) = std::env::var("LUMA_DUMP") {
        if pos < 4 {
            let b: Vec<u8> = h.iter().flat_map(|v| v.to_le_bytes()).collect();
            let _ = std::fs::write(format!("{dir}/{tag}_p{pos}_l{layer:02}.bin"), b);
        }
    }
}

#[cfg(test)]
mod tests {
    /// LUMA_DROP_CACHE: a mapped file reads the same after its pages are dropped (they fault back in from
    /// the file), through the mapping and through a slice borrowed before the drop.
    #[test]
    fn dropped_pages_read_back() {
        let p = std::env::temp_dir().join(format!("luma-drop-pages-{}", std::process::id()));
        let data: Vec<u8> = (0..1u32 << 20).map(|i| (i.wrapping_mul(2_654_435_761) >> 24) as u8).collect();
        std::fs::write(&p, &data).unwrap();
        let f = std::fs::File::open(&p).unwrap();
        let map = unsafe { memmap2::Mmap::map(&f).unwrap() };
        let held = &map[4096..12288];
        assert_eq!(&map[..], &data[..]);
        super::drop_file_pages(&f, Some(&map));
        assert_eq!(&map[..], &data[..]);
        assert_eq!(held, &data[4096..12288]);
        std::fs::remove_file(&p).unwrap();
    }

    #[test]
    fn engram_decode_bf16_bit_exact() {
        let hd = 64usize;
        let mut raw = vec![0u8; hd + hd / 32];
        for i in 0..hd {
            raw[i] = ((i * 37 + 11) & 0xFF) as u8;
            if raw[i] & 0x7F == 0x7F {
                raw[i] = 0x7E; // avoid FP8 NaN
            }
        }
        raw[hd] = 125;
        raw[hd + 1] = 130;
        let tabs = super::EngramTables {
            fmt: super::EngramFmt::Fp8,
            files: vec![],
            direct_files: vec![],
            parts: vec![],
            rows: vec![],
            scale_maps: vec![],
            scales: vec![],
        };
        let mut f32_out = vec![0f32; hd];
        let mut bf16_out = vec![0u16; hd];
        tabs.decode(&raw, &mut f32_out);
        tabs.decode_bf16(&raw, &mut bf16_out);
        for i in 0..hd {
            assert_eq!(f32_out[i].to_bits() & 0xFFFF, 0);
            assert_eq!((f32_out[i].to_bits() >> 16) as u16, bf16_out[i]);
            assert_eq!(half::bf16::from_bits(bf16_out[i]).to_f32().to_bits(), f32_out[i].to_bits());
        }
    }
}
