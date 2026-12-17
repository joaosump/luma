//! qwen4exp batched prefill. The prompt runs in chunks of up to `chunk` tokens, each layer over the whole chunk (in
//! passes of `sub` rows, except the routed experts: their weights go over PCIe once per chunk and layer):
//! dense projections as f16 cuBLAS GEMMs on weights dequantized per layer (Q6_K planes / Q8_0 -> f16; the router,
//! ssm alpha / beta and indexer projections exact f32; the next layer's on the aux stream under the current one's
//! experts, into a second set: QW_PREFILL_DQ_SIDE=0 on the main stream before each layer), the hc mixer as norm -> GEMM ->
//! silu -> GEMM -> gate (qwen_prefill.cuh), GDN through qw_gdn_conv + the chunked scan (qwen_gdn.cuh), attention through
//! the QSA prefill
//! sequence (qwen_attn.cuh, written straight into the decode caches), PLE as two GEMMs and the dilated conv over the
//! chunk. Routed experts: per layer the picks come to the host, sorted by expert into 64-row tiles; batches of up to
//! `EB` experts run on int8 tensor cores straight from their quantized weights (qwen_moe_i8.cuh: the VRAM store's
//! resident experts in place, the rest DMA'd on the side stream straight from the CPU arena, registered once, into a
//! device ring), each pick's output kept, then summed per token in pick order (fixed) after the gated shared expert.
//! Chunks of at least `prefetch_min` tokens stream every non-resident expert in layer order from the chunk's start,
//! as far ahead as the ring allows (the copy engine runs under the dense / attention / GDN work); smaller ones stream
//! a layer's picked experts once it is routed.
//! Defaults (each checked by gpu_qwen_prefill's prompt-set gate against Strata's prefill): expert activations
//! QW_PREFILL_AQ=00 (gate|up input and H int8 per 32; 02 = H as two planes, value + rounding residual), grouped
//! attention (groups of 8 tokens over the union of their cells; QW_PREFILL_ATTN=grp4: groups of 4, two warps a token,
//! the default until q258 / q266: KL 0.01759 against grp8's 0.01575 and v0.2.14's 0.01652, at 2% more time at 119K;
//! tok: one CTA per token), the hc mix out from f16 inputs (QW_PREFILL_MIX16=0: from the f32 residual). The
//! expert-side hc post is fused into the next norm (QW_PREFILL_HCF=0: not). QSA selection in two passes (f16
//! tensor-core block scores, the blocks near the cut-off rescored exactly: the exact scorer's cells;
//! QW_PREFILL_QSA=exact: every block exactly, QW_PREFILL_QSA_CHECK=1 compares the two).
//!
//! `Prefill::run` continues at `m.pos` (any position) and leaves positions, tokens, KV / indexer caches, GDN conv and
//! recurrent states and the PLE history as `step()` over the same tokens would: decode continues with `step()` or
//! speculative windows. LogitsMode::Last runs the head on the last token: logits in `logits_dev()` row 0 (and
//! returned), its final residual in `final_res()` row 0.

use super::{AttnW, FfnW, GdnW, HcW, Mixer, PleW, QLayer, QMat, QSA_NARROW_CELLS, QSA_W4_SMEM, QwenGpu, WKind};
use crate::gpu::{Arg, Buf, Event, Gpu, HostBuf, Kernel};
use anyhow::{Context, Result, bail, ensure};
use std::collections::HashMap;

/// what `run` computes after the last layer
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LogitsMode {
    /// states only (a prefix to continue later)
    None,
    /// the last token's logits (device row 0 of `logits_dev`, and returned)
    Last,
    /// the last token's logits on device only (row 0 of `logits_dev`, no host copy)
    LastDevice,
}

/// experts per batch of the routed-expert kernels (and half the ring's minimum)
const EB: usize = 32;

/// the int8 routed-expert kernels' tilings (qwen_moe_i8.cuh, QW_PREFILL_I8 = a / b / c): (name suffix, threads, warps
/// along the weight rows, activation stages); a block covers 64 x warps weight rows and 16 x threads / 32 / warps
/// routed rows
const I8_CFGS: [(char, u32, usize, u32); 3] = [('a', 512, 4, 4), ('b', 256, 2, 3), ('c', 512, 2, 4)];

/// the matrix types the int8 kernels take: gate|up IQ2_S / IQ3_XXS / IQ4_XS, down IQ4_NL / Q2_0
const I8_TYPES: [(bool, u32); 5] = [(true, 22), (true, 18), (true, 23), (false, 20), (false, 42)];
/// [qwen4-35b] Q8_0 (8), Q4_K (12), Q5_K (13), Q6_K (14) prefill expert kernels (mode 00 / 0)
const I8_KQ_TYPES: [(bool, u32); 8] = [(true, 8), (true, 12), (true, 13), (true, 14), (false, 8), (false, 12), (false, 13), (false, 14)];

/// shared memory of an int8 kernel: the decoded weights' double buffer (rows x (64 + 16)) and their scales (+ per-32
/// mins for Q4_K / Q5_K), the activation stages (rows x 80 per plane; 3 stages for two planes of 128 rows), the tile's
/// rows, the codebook (IQ2_S 8 KB, IQ3_XXS 1 KB); `im` the kernel's input activation mode (qwen_moe_i8.cuh smem_bytes)
fn i8_smem(t: u32, nt: u32, ww: usize, ast: u32, im: u8) -> u32 {
    let tr = nt / 32 / ww as u32 * 16;
    let (np, ast) = if im == 2 { (2, if tr >= 128 { 3 } else { ast }) } else { (1, ast) };
    let min_b = if t == 12 || t == 13 { 8 } else { 0 };
    2 * 64 * ww as u32 * (96 + min_b) + ast * tr * 80 * np + tr * 4 + if t == 22 { 8192 } else if t == 18 { 1024 } else { 0 }
}

/// the int8 kernel of tiling `cfg` for gate|up (`gu`) or down matrices of ggml type `t`, repacked or not, in activation
/// mode `am` (gate|up: input * 10 + H; down: H)
fn i8_name(cfg: usize, gu: bool, t: u32, rp: bool, am: u8) -> String {
    let m = if gu { format!("{:02}", am) } else { am.to_string() };
    format!("qwp_i8_{}_{t}_{}_{}{m}", if gu { "gu" } else { "d" }, rp as u8, I8_CFGS[cfg].0)
}

fn i8_opt_name(cfg: usize, gu: bool, t: u32, rp: bool, am: u8) -> String {
    let m = if gu { format!("{:02}", am) } else { am.to_string() };
    format!("qwp_i8_{}_opt_{t}_{}_{}{m}", if gu { "gu" } else { "d" }, rp as u8, I8_CFGS[cfg].0)
}

fn i8_q4sb_name(cfg: usize) -> String {
    format!("qwp_i8_d_sb4_20_0_{}0", I8_CFGS[cfg].0)
}

/// contiguous upload buffer bytes for the 5 per-layer routing/dispatch arrays (rows, wrow, pos, desc, tiles),
/// each 256-byte aligned so a single htod uploads all 5 at once (QW_PF_HOST_OPT)
fn up_bytes(ct: usize, kk: usize, ne: usize) -> usize {
    3 * (ct * kk * 4).next_multiple_of(ALIGN)
        + (ne * 32).next_multiple_of(ALIGN)
        + ((ct * kk / 64 + ne) * 16).next_multiple_of(ALIGN)
}

/// bytes of `xq` and `hq` (first planes): the int8 kernels' quantized inputs of the non-EXL3 layers; `hq` also holds the
/// grouped EXL3 products' h rows (f16 [pick][inter], qwen_m1g.cuh). A model whose every layer is EXL3 has no `xq`.
fn xq_hq_bytes(hy: &super::Hybrid, ct: usize, kk: usize, d: usize, inter: usize) -> (usize, usize) {
    let exl3 = |r: &[super::hybrid::ExpH; 3]| crate::t16::mul1(r[0].ty) && crate::t16::mul1(r[2].ty);
    let (any, all) = (hy.cpu_roles.iter().any(exl3), hy.cpu_roles.iter().all(exl3));
    let i8h = if all { 0 } else { ct * kk * (inter / 64 * 80) };
    (if all { ALIGN } else { ct * (d / 64 * 80) }, i8h.max(if any { ct * kk * inter * 2 } else { 0 }).max(ALIGN))
}

/// the int8 kernels' activation modes (qwen_moe_i8.cuh; 0 per 32 values, 1 per 16, 2 two planes) built, as
/// (gate|up input, H): tilings a and c all of these, b the first
const AQ_MODES: [(u8, u8); 7] = [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (2, 0), (2, 2)];
/// the default activation modes (QW_PREFILL_AQ = two digits, gate|up input then H)
const DEFAULT_AQ: (u8, u8) = (0, 0);

/// QW_PREFILL_AQ, else DEFAULT_AQ
fn aq_env() -> Result<(u8, u8)> {
    let Ok(v) = std::env::var("QW_PREFILL_AQ") else { return Ok(DEFAULT_AQ) };
    let b = v.as_bytes();
    let m = (b.first().map_or(9, |c| c.wrapping_sub(b'0')), b.get(1).map_or(9, |c| c.wrapping_sub(b'0')));
    ensure!(b.len() == 2 && AQ_MODES.contains(&m), "QW_PREFILL_AQ={v}: not one of the built modes {AQ_MODES:?}");
    Ok(m)
}

/// whether new buffers hold the second activation planes (FFN inputs, H): the modes of QW_PREFILL_AQ, or both with
/// QW_PREFILL_AQ_PLANES=1 (to switch modes between runs)
fn aq_planes() -> Result<(bool, bool)> {
    let all = std::env::var("QW_PREFILL_AQ_PLANES").is_ok_and(|v| v == "1");
    let (x, h) = aq_env()?;
    Ok((all || x == 2, all || h == 2))
}

/// the layer-weight sets new buffers hold (`Prefill::wl`): 2, the next layer dequantized beside the current one
/// (QW_PREFILL_DQ_SIDE, default 1), or 1 with QW_PREFILL_DQ_SIDE=0
fn dq_sets() -> usize {
    if std::env::var("QW_PREFILL_DQ_SIDE").is_ok_and(|v| v == "0") { 1 } else { 2 }
}

/// grouped prefill attention (qwen_attn.cuh section 7): the smallest group (the union buffers hold n / QG_MIN groups
/// of QG_MIN x 2051 cells, enough for any group size) and the attention kernel's dynamic shared memory for groups of t
/// ((t x g + 1 query rows + 2 x 32 K / V rows) x 528 B + 32 masks and K row scales)
const QG_MIN: usize = 4;
const fn qg_smem(t: usize, g: usize) -> usize {
    (t * g + 1 + 64) * 528 + 32 * 8
}

/// a queued expert no token picked, routed before its copy (not copied)
const SKIP: u32 = u32::MAX;
/// copies of experts whose layer is not routed yet in flight at most (Strata: 16 ahead of the link)
const LINK_AHEAD: u32 = 32;

/// bytes of the indexer score rows of one selection pass
const SCORE_BYTES: usize = 128 << 20;
const ALIGN: usize = 256;
/// rows per comparison of QW_PREFILL_QSA_CHECK
const QSA_CHK: usize = 1024;
/// [qwen4-35b] the grouped EXL3 products (qwen_m1g.cuh): rows a tile, dynamic smem, kernels by K (2..6 bits a weight)
const M1G_BM: usize = 64;
const M1G_GU_SMEM: u32 = 2 * 64 * 136 * 2;
const M1G_DN_SMEM: u32 = 64 * 132 * 4;
const M1G_GU: [&str; 5] = ["m1g_gu_k2", "m1g_gu_k3", "m1g_gu_k4", "m1g_gu_k5", "m1g_gu_k6"];
const M1G_DOWN: [&str; 5] = ["m1g_down_k2", "m1g_down_k3", "m1g_down_k4", "m1g_down_k5", "m1g_down_k6"];

/// [QW-P23] Opt-in Class A FP16-accumulate cuBLAS dense prefill (QW_PF_FP16_ACC=1 or dense; default off = 0).
fn pf_fp16_dense() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
        matches!(std::env::var("QW_PF_FP16_ACC").ok().as_deref(), Some("1" | "2" | "dense"))
    });
    *ON
}

/// the two-pass QSA buffers (`Prefill::kbm` ..) for capb blocks and selection width qsa
fn qsa_bytes(capb: usize, qsa: usize) -> usize {
    capb * 128 * 6 + capb * 8 + capb.div_ceil(32) * 8 + 32 + QSA_CHK * (qsa + 1) * 4 + 6 * ALIGN
}

/// default tokens per chunk: QW_PREFILL_CHUNK, else 4096
pub fn default_chunk() -> usize {
    std::env::var("QW_PREFILL_CHUNK").ok().and_then(|v| v.parse().ok()).unwrap_or(4096)
}

/// QW_PREFILL_FIRST_CHUNK (default 16384; 0: off): the first chunk's tokens of a cold prompt's feed on the long-prompt
/// plan (`QwenGpu::prefill_first_chunk`), so a mid snapshot can sit there and then every long-plan chunk on from it
pub fn first_chunk() -> usize {
    env_n("QW_PREFILL_FIRST_CHUNK", 16384)
}

/// Timings of the prefills so far (stages from CUDA events on the main stream when profiling is on).
#[derive(Clone, Debug, Default)]
pub struct Stats {
    pub tokens: usize,
    pub chunks: usize,
    pub wall_s: f64,
    /// embeddings and PLE rows on the CPU
    pub host_inputs_s: f64,
    /// host waits for the routing download (the GPU runs the shared expert meanwhile)
    pub host_route_wait_s: f64,
    /// the CPU share (QW_PREFILL_CPU): host seconds and experts computed on the CPU
    pub cpu_share_s: f64,
    pub cpu_share_experts: u64,
    pub experts_resident: u64,
    pub experts_streamed: u64,
    pub streamed_bytes: u64,
    /// queued experts dropped before their copy (their layer routed first, no token picked them)
    pub experts_skipped: u64,
    /// side-stream DMA time of the streamed experts (profiling)
    pub dma_ms: f64,
    /// main-stream time per stage (profiling)
    pub stage_ms: Vec<(&'static str, f64)>,
    /// borrowed store slots rewritten after long prompts, and the seconds that took (in `wall_s`)
    pub refilled: u64,
    pub refill_s: f64,
    /// grouped attention (profiling): union cells and token cells summed over the groups of attention layers
    pub union_cells: u64,
    pub token_cells: u64,
    /// two-pass QSA selection (QW_PREFILL_USTATS=1 when profiling, or QW_PREFILL_QSA_CHECK=1): non-dense tokens,
    /// exactly rescored candidate blocks, full-row fallbacks, tokens whose selection differs from the exact path's
    pub qsa: [u64; 4],
}

impl Stats {
    /// `o` added in (another prefill's buffers)
    pub fn add(&mut self, o: &Stats) {
        self.tokens += o.tokens;
        self.chunks += o.chunks;
        self.wall_s += o.wall_s;
        self.host_inputs_s += o.host_inputs_s;
        self.host_route_wait_s += o.host_route_wait_s;
        self.cpu_share_s += o.cpu_share_s;
        self.cpu_share_experts += o.cpu_share_experts;
        self.experts_resident += o.experts_resident;
        self.experts_streamed += o.experts_streamed;
        self.streamed_bytes += o.streamed_bytes;
        self.experts_skipped += o.experts_skipped;
        self.dma_ms += o.dma_ms;
        for &(k, v) in &o.stage_ms {
            match self.stage_ms.iter_mut().find(|x| x.0 == k) {
                Some(x) => x.1 += v,
                None => self.stage_ms.push((k, v)),
            }
        }
        self.refilled += o.refilled;
        self.refill_s += o.refill_s;
        self.union_cells += o.union_cells;
        self.token_cells += o.token_cells;
        for i in 0..4 {
            self.qsa[i] += o.qsa[i];
        }
    }

    pub fn report(&self) -> String {
        let mut s = format!(
            "prefill {} tokens in {} chunks, {:.3} s = {:.1} tok/s; host: inputs {:.3} s, route waits {:.3} s; experts {} resident / {} streamed ({:.2} GB, DMA busy {:.0} ms)",
            self.tokens,
            self.chunks,
            self.wall_s,
            self.tokens as f64 / self.wall_s.max(1e-9),
            self.host_inputs_s,
            self.host_route_wait_s,
            self.experts_resident,
            self.experts_streamed,
            self.streamed_bytes as f64 / 1e9,
            self.dma_ms
        );
        if self.experts_skipped > 0 {
            s += &format!("; {} queued experts skipped (not picked)", self.experts_skipped);
        }
        if self.refilled > 0 {
            s += &format!("; {} borrowed slots refilled in {:.0} ms", self.refilled, self.refill_s * 1e3);
        }
        if self.union_cells > 0 {
            s += &format!("; attention groups: union {:.3} x the selected cells per token", self.union_cells as f64 / self.token_cells.max(1) as f64);
        }
        if self.qsa[0] > 0 {
            let q = &self.qsa;
            s += &format!("; QSA two-pass: {} tokens, {:.1} candidates / token, {} full rows, {} differ from exact", q[0], q[1] as f64 / q[0] as f64, q[2], q[3]);
        }
        if !self.stage_ms.is_empty() {
            let tot: f64 = self.stage_ms.iter().map(|x| x.1).sum();
            s += &format!("\n  GPU stages (main stream, {tot:.0} ms):");
            for (k, v) in &self.stage_ms {
                s += &format!(" {k} {v:.0} ms ({:.1}%),", 100.0 * v / tot.max(1e-9));
            }
            s.pop();
        }
        s
    }
}

/// Main-stream segments between timed events, by label (QW_PREFILL_PROF=1 or `Prefill::prof`).
struct Prof {
    evs: Vec<Event>,
    used: usize,
    cur: Option<(&'static str, usize)>,
    segs: Vec<(&'static str, usize, usize)>,
    dma: Vec<(usize, usize)>,
}

impl Prof {
    fn ev(&mut self, g: &Gpu) -> Result<usize> {
        if self.used == self.evs.len() {
            self.evs.push(g.timed_event()?);
        }
        self.used += 1;
        Ok(self.used - 1)
    }
    /// the main stream enters stage `label` here
    fn mark(&mut self, g: &Gpu, label: &'static str) -> Result<()> {
        if self.cur.is_some_and(|c| c.0 == label) {
            return Ok(());
        }
        let i = self.ev(g)?;
        g.record(self.evs[i], false)?;
        if let Some((l, s)) = self.cur.take() {
            self.segs.push((l, s, i));
        }
        self.cur = Some((label, i));
        Ok(())
    }
    /// after a sync: add the segments (closing the current one first) into `st`
    fn collect(&mut self, g: &Gpu, st: &mut Stats) -> Result<()> {
        if let Some((l, s)) = self.cur.take() {
            let i = self.ev(g)?;
            g.record(self.evs[i], false)?;
            self.segs.push((l, s, i));
        }
        g.sync_all()?;
        for &(l, a, b) in &self.segs {
            let ms = g.elapsed_ms(self.evs[a], self.evs[b])? as f64;
            match st.stage_ms.iter_mut().find(|x| x.0 == l) {
                Some(x) => x.1 += ms,
                None => st.stage_ms.push((l, ms)),
            }
        }
        for &(a, b) in &self.dma {
            st.dma_ms += g.elapsed_ms(self.evs[a], self.evs[b])? as f64;
        }
        self.segs.clear();
        self.dma.clear();
        self.used = 0;
        Ok(())
    }
}

/// Debugging (`Prefill::dump`): per layer, every row's residual after the layer [L][n][4][D], picks and weights [L][n][K]
#[derive(Clone, Debug, Default)]
pub struct Dump {
    pub res: Vec<f32>,
    pub sel: Vec<i32>,
    pub wts: Vec<f32>,
}

/// The CPU expert arena's pages registered with CUDA (page-locked) for the side stream's DMAs and the adaptive tier's
/// copies. Lendable: the store's coldest slots, the last QW_PREFILL_LEND_GB (default 10) GiB of its buffer, which a long
/// prompt borrows (`QwenGpu::prefill`). The hybrid load leaves the resident experts' arena pages untouched (never
/// written, they cost no RAM). Not `whole` (the batched prefill's): per layer and role the runs of consecutive experts
/// that are non-resident or lendable, page-rounded (runs of one tensor are separated by at least one other expert, so
/// the rounded ranges never overlap), the lendable ones' bytes copied in. `whole` (the adaptive tier, which may evict
/// any resident expert): every layer and role whole, every resident expert copied in (+ the store's size in host RAM).
/// Made with the store as loaded.
pub struct Pinned {
    ranges: Vec<usize>,
    /// lendable[l * E + e], and the bytes of their slots (the end of the store's buffer)
    lendable: Vec<bool>,
    lend_bytes: usize,
    pub(super) whole: bool,
}

impl Pinned {
    pub(super) fn new(g: &Gpu, gg: &crate::gguf::Gguf, hy: &super::Hybrid, nl: usize, ne: usize, whole: bool) -> Result<Pinned> {
        use cudarc::driver::sys as cu;
        use rayon::prelude::*;
        g.bind();
        let t0 = std::time::Instant::now();
        let lend_gb: f64 = std::env::var("QW_PREFILL_LEND_GB").ok().and_then(|v| v.parse().ok()).unwrap_or(10.0);
        let mut lendable = vec![false; nl * ne];
        let mut lend_bytes = 0;
        if let Some(st) = hy.store.as_ref().filter(|_| lend_gb > 0.0) {
            let (_, bytes, items) = st.tail_slots((lend_gb * (1u64 << 30) as f64) as usize);
            lend_bytes = bytes;
            for &(l, e) in &items {
                lendable[l * ne + e] = true;
            }
        }
        let (file, arena) = (&hy.file_roles, &hy.cpu_roles);
        // none when the load already read every expert into the arena
        let items: Vec<(usize, usize)> = (0..nl * ne).filter(|&i| !hy.arena_whole && hy.init_res[i] && (whole || lendable[i])).map(|i| (i / ne, i % ne)).collect();
        let res_bytes: usize = items.iter().map(|&(l, _)| (0..3).map(|r| file[l][r].stride).sum::<usize>()).sum();
        super::hybrid::wait_for_ram(super::hybrid::LOAD_RESERVE + res_bytes as u64)?;
        items.par_iter().for_each(|&(l, e)| {
            for r in 0..3 {
                let (src, dst) = (file[l][r].slice(e), arena[l][r].slice(e));
                unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), dst.as_ptr() as *mut u8, src.len()) };
            }
        });
        for &(l, e) in &items {
            for r in 0..3 {
                super::hybrid::release_file(gg, file[l][r].slice(e));
            }
        }
        eprintln!(
            "qwen: {} resident experts ({:.2} GiB; {:.2} GiB of the store lendable) copied into the CPU arena in {:.1} s",
            items.len(),
            res_bytes as f64 / (1u64 << 30) as f64,
            lend_bytes as f64 / (1u64 << 30) as f64,
            t0.elapsed().as_secs_f64()
        );
        let dma = |l: usize, e: usize| whole || !hy.init_res[l * ne + e] || lendable[l * ne + e];
        let (mut ranges, mut bytes) = (vec![], 0usize);
        for l in 0..nl {
            for role in &hy.cpu_roles[l] {
                let mut e = 0;
                while e < ne {
                    if !dma(l, e) {
                        e += 1;
                        continue;
                    }
                    let e0 = e;
                    while e < ne && dma(l, e) {
                        e += 1;
                    }
                    let a = (role.host + e0 * role.stride) & !4095;
                    let b = (role.host + e * role.stride).next_multiple_of(4096);
                    // PORTABLE
                    crate::gpu::check(unsafe { cu::cuMemHostRegister_v2(a as *mut std::ffi::c_void, b - a, 1) }, "cuMemHostRegister (CPU expert arena)")?;
                    ranges.push(a);
                    bytes += b - a;
                }
            }
        }
        eprintln!("qwen: {} ranges ({:.2} GiB) of the CPU expert arena registered for DMA in {:.1} s", ranges.len(), bytes as f64 / (1u64 << 30) as f64, t0.elapsed().as_secs_f64());
        Ok(Pinned { ranges, lendable, lend_bytes, whole })
    }
}

impl Drop for Pinned {
    fn drop(&mut self) {
        for &a in &self.ranges {
            unsafe { cudarc::driver::sys::cuMemHostUnregister(a as *mut std::ffi::c_void) };
        }
    }
}

/// a 32-byte expert descriptor (QwpExp): gate, up, down addresses, then the type ids of gate / up and down
type Desc = [u64; 4];

fn desc(g: u64, u: u64, d: u64, gt: i32, dt: i32) -> Desc {
    [g, u, d, (gt as u32 as u64) | ((dt as u32 as u64) << 32)]
}

/// sub-buffers of one phase carved from the work arena: n-th byte size -> address
fn carve(base: u64, sizes: &[usize]) -> Vec<u64> {
    let mut o = 0usize;
    sizes
        .iter()
        .map(|&s| {
            let p = base + o as u64;
            o += s.next_multiple_of(ALIGN);
            p
        })
        .collect()
}

fn carved(sizes: &[usize]) -> usize {
    sizes.iter().map(|s| s.next_multiple_of(ALIGN)).sum()
}

pub struct Prefill {
    /// tokens per chunk (one pass of the routed experts' weights) and rows per pass of everything else (`sub`)
    pub chunk: usize,
    sub: usize,
    /// the pass rows the buffers hold
    sub_cap: usize,
    k: HashMap<&'static str, Kernel>,
    /// the int8 expert kernels by (tiling, gate|up, ggml type, repacked, activation mode as in `i8_name`) with their
    /// shared memory, the tiling used (QW_PREFILL_I8 read at each `run`; default c (128 x 128) for chunks of 16384+
    /// tokens, else a) and the activation modes (QW_PREFILL_AQ, read at each `run`)
    ki8: HashMap<(usize, bool, u32, bool, u8), (Kernel, u32)>,
    ki8_opt: HashMap<(usize, bool, u32, bool, u8), (Kernel, u32)>,
    ki8_q4sb: HashMap<usize, (Kernel, u32)>,
    i8cfg: usize,
    aq: (u8, u8),
    /// optimized int8 MoE kernels & combine (QW_MOE_I8_OPT = 1 default / 0, read at each `run`)
    moe_i8_opt: bool,
    /// coalesced 32-bit / SB4 loader for non-repacked IQ4_NL down-proj (QW_MOE_I8_Q4SB = 1 default / 0, read at each `run`)
    moe_i8_q4sb: bool,
    /// attention per group of `attn_gt` tokens over the union of their cells (qwen_attn_union + qwen_attn_grp*), 0: one
    /// CTA per token (qwen_attn): QW_PREFILL_ATTN = grp8 (default) / grp4 / tok, read at each `run`
    attn_gt: usize,
    /// [qwen4-35b] EXL3 routed experts as grouped products (qwen_m1g.cuh): QW_PF_M1G = 1 (default) / 0, read at each `run`
    m1g: bool,
    /// [qwen4-35b] the QSA selection kernels (exact / two-pass) and their dynamic smem: the _w4 ones past
    /// QSA_NARROW_CELLS of context (their bitmaps cover 131,072 blocks)
    sel_k: [&'static str; 2],
    sel_smem: u32,
    /// hc posts fused into the following norm (qwp_post_norm): QW_PREFILL_HCF = 1 (default) / 0, read at each `run`
    hc_fuse: bool,
    /// the hc mixers' out step from f16 inputs (QW_PREFILL_MIX16 = 1 default / 0, read at each `run`): the up GEMM
    /// writes f16 and qwp_mix_out16 reads it with the norm's f16 rows instead of the f32 residual
    mix16: bool,
    /// fuse f32 -> f16 into qw_gdn_out_norm & qwen_attn_grp* (QW_PF_F16_FUSE = 1 default / 0, read at each `run`)
    pf_f16_fuse: bool,
    /// host-side prefill opts: ev_hin_free, zero-alloc experts() + coalesced htod, [i16; 512] CPU LUT (QW_PF_HOST_OPT = 1 default / 0)
    pf_host_opt: bool,
    ne: usize,
    /// chunk rows [C]: residual [4][D], mixer input h f16 [D] (the FFN-side mixer's stays for the routed experts),
    /// FFN output [D], FFN-side inject [4], router logits [E + 1]
    res: Buf,
    h16: Buf,
    out32: Buf,
    injf: Buf,
    rl: Buf,
    /// pass rows [S]: mixer input h f32 [D], mixer output (and input staging) [D], attention-side inject [4], stream
    /// norms [4], PLE embeddings f16 [D]
    h32: Buf,
    mo: Buf,
    inj: Buf,
    rsc: Buf,
    ple16: Buf,
    /// per-phase scratch of a pass (hc mixer, PLE, GDN, attention, shared expert) or of the routed experts' groups
    work: Buf,
    /// a layer's dense weights (all but PLE's), dequantized once per chunk and layer: per set its f16 / exact f32
    /// copies and the matrix (its buffer address) -> copy map, the current layer's in set `wcur`; `w16` a scratch for
    /// the rest (PLE). Two sets unless QW_PREFILL_DQ_SIDE=0 when the buffers are made (`dq_sets`, `plan`). `dq_side`
    /// (QW_PREFILL_DQ_SIDE = 1 default / 0, read at each `run`; on with two sets only): the next layer's weights (after
    /// a chunk's last layer the next chunk's first) are dequantized into the other set on the aux stream once the
    /// current layer's picks are downloading, under its experts; the same kernels on the same inputs, so the copies are
    /// the same bytes. Per set `dq_ev` = (dequantized: aux stream, last read: main stream); `dq_next` the (layer, set)
    /// enqueued and not waited for yet. Off: each layer's into set 0 on the main stream before its passes.
    wl: Vec<(Buf, Buf)>,
    wmap: [Vec<(u64, u64)>; 2],
    wcur: usize,
    dq_side: bool,
    dq_ev: [(Event, Event); 2],
    dq_next: Option<(usize, usize)>,
    w16: Buf,
    /// contiguous device upload buffer for rows, wrow, pos, desc, tiles (256-byte aligned sub-ranges)
    up_dev: Buf,
    /// streamed experts: a device ring of `ns` slots of `slot` bytes (an expert's three matrices, 256-aligned), filled on
    /// the side stream from the registered CPU arena; per slot: DMA landed (side), released by the main stream
    ring: Buf,
    slot: usize,
    ns: usize,
    ev_ready: Vec<Event>,
    ev_free: Vec<Event>,
    /// the chunk's stream queue (layer, expert) in order; item i's copy ordinal (its slot: ordinal % ns), or SKIP (its
    /// layer was routed before the copy and no token picked it), decided for items [0, decided) in order
    q: Vec<(u32, u32)>,
    qslot: Vec<u32>,
    decided: usize,
    /// items issued (copy enqueued, or skipped), items released by the main stream; copies decided / issued /
    /// released / known landed
    dma: usize,
    used: usize,
    ncopy: u32,
    nissued: u32,
    nrel: u32,
    nland: u32,
    /// per layer of the chunk, once its picks are on the host: whether a token picked each expert (flat [nl * ne])
    routed: Vec<bool>,
    layer_routed: Vec<bool>,
    /// per layer the non-resident experts, ascending (the prefetch order), and this chunk's queue base per layer
    nonres: Vec<Vec<u32>>,
    qbase: Vec<usize>,
    /// chunks of at least this many tokens prefetch every non-resident expert (read at each `run`): on the own buffers
    /// QW_PREFILL_PREFETCH (4096: the CPU share pays up to there, q247), on lent buffers QW_PREFILL_LENT_PREFETCH (2048:
    /// their ring of 300+ experts keeps the copy engine busy under the dense work, where streaming each layer's picks
    /// after its routing left q250's 3.8K-token prompts at 1.65-1.74 s on the mid plan against 1.58 s for 4.1K ones)
    prefetch_min: usize,
    prefetch: bool,
    /// speculative copies in flight at most (QW_PREFILL_AHEAD, default ring capacity `ns` when chunk >= 2048, else LINK_AHEAD)
    link_ahead: u32,
    score: Buf,
    /// two-pass QSA selection (qwen_idx_kprep / qwen_idx_score_h / qwen_idx_select_tp; QW_PREFILL_QSA = tp default /
    /// exact: qwen_idx_score8x2 + qwen_idx_select), read at each `run`: the pooled keys block-major f32 [capb][128] and
    /// f16 [capb][128], their norms (f32 x 2) [capb] and maxima per 32 blocks; counters u64 [4] (non-dense tokens,
    /// candidates, full-row fallbacks, tokens whose selection differs from the exact path's); QW_PREFILL_QSA_CHECK=1
    /// also runs the exact path after each pass and compares (`QSA_CHK` rows at a time into qchk: idx + nsel)
    qsa_tp: bool,
    qsa_check: bool,
    kbm: Buf,
    kbh: Buf,
    kn: Buf,
    kmx: Buf,
    qstat: Buf,
    qchk: Buf,
    /// d floats of zero (the head's res += 0); zeroed by every run and by `head_logits` (carved buffers hold nothing
    /// between runs; `build` writes nothing, as a lent plan's views are store slots in use until its prompt runs)
    zero: Buf,
    /// picks and weights [C][K]
    sel: Buf,
    wts: Buf,
    /// routed experts: the FFN inputs as int8 blocks [C][D / 64][80], H per sorted pick [C K][I / 64][80] (and their
    /// second planes, if allocated: `aq_planes`), the picks' weighted outputs f16 [C K][D]. The grouped EXL3 products
    /// (QW_PF_M1G) use `hq` for their h rows f16 [C K][I] (`xq_hq_bytes`) and `dm` for a sub-batch's outputs f32 [C K / 2][D].
    xq: Buf,
    hq: Buf,
    xq2: Option<Buf>,
    hq2: Option<Buf>,
    dm: Buf,
    /// pinned: inputs x0 | PLE rows [2][C][D] f32; picks sel i32 | wts f32 [2][C * K]; uploads rows | wrow | pos |
    /// desc | tiles (256-byte aligned sub-ranges matching `up_dev`)
    hin: HostBuf,
    hsel: HostBuf,
    /// the adaptive tier's start counts [layer * E + e] and the first position counted (`QwenGpu::tier_seed_start`)
    pub(super) seed: Option<(Vec<f32>, usize)>,
    hup: HostBuf,
    ev_route: Event,
    ev_sel: Event,
    ev_hin_free: Event,
    hin_pending: bool,
    exp: ExpScratch,
    prof: Option<Prof>,
    /// debugging: every row's residual, picks and weights after each layer (`Dump`, one chunk)
    pub dump: Option<Dump>,
    /// [qwen35b-dflash2] QW_PF_TAPS=L1,L2,..: the attention-side mixer input rows (the hc mix's output, f16) of these
    /// layers in the last chunk, [tap][row][D] (DFlash drafters' context features)
    pub tap_layers: Vec<usize>,
    pub taps: Vec<u16>,
    /// rows of the last chunk (in `res`)
    last_n: usize,
    /// the next `run`'s first chunk (0 or not below `chunk`: chunks of `chunk` from the start; `run` clears it)
    first: usize,
    pub stats: Stats,
    /// lent[l * E + e]: resident experts whose store slots these buffers borrow (streamed here); empty = none
    lent: Vec<bool>,
    /// QW_PREFILL_CPU (fraction, default 0.75; 0 = off): in chunks of fewer than `prefetch_min` rows that fraction of
    /// each layer's streamed experts (those with the fewest rows) runs on the CPU instead (Strata's prefill CPU share):
    /// a 512-token tail after 60K tokens 1.30 s -> 0.58 s (q241a), the gate's KL not worse (q240); made at the first such
    /// chunk, or at a server's load (`QwenGpu::warm`)
    cpu_frac: f32,
    /// the CPU share's estimates (QW_PREFILL_CPU_US, QW_PREFILL_GPU_US, read at each `run`): CPU microseconds per entry of
    /// MAX_TOKENS rows (its weights from RAM; the worker's threads together) at a chunk of few rows, 1.6x that from 2,048
    /// rows on (the per-row work grows: q247's best balance was 25 us at 512 rows, 32 at 1,024, 40 at 2,048-3,844), GPU
    /// microseconds per streamed expert
    cpu_us: f32,
    gpu_us: f32,
    cpu: Option<CpuShare>,
}

/// Preallocated per-layer host scratch for `experts()` and `cpu_experts()` (QW_PF_HOST_OPT).
#[derive(Default)]
struct ExpScratch {
    cnt: Vec<usize>,
    order: Vec<usize>,
    streamed: Vec<usize>,
    on_cpu: Vec<usize>,
    by_rows: Vec<usize>,
    qi: Vec<usize>,
    off: Vec<usize>,
    fill: Vec<usize>,
    tile_at: Vec<usize>,
    toks: Vec<Vec<(usize, f32)>>,
}

impl ExpScratch {
    fn new(ne: usize) -> Self {
        Self {
            cnt: vec![0; ne],
            order: Vec::with_capacity(ne),
            streamed: Vec::with_capacity(ne),
            on_cpu: Vec::with_capacity(ne),
            by_rows: Vec::with_capacity(ne),
            qi: Vec::with_capacity(ne),
            off: vec![0; ne],
            fill: vec![0; ne],
            tile_at: Vec::with_capacity(ne + 1),
            toks: Vec::new(),
        }
    }
}

/// The prefill's CPU share: the decode's CPU expert kernels (cpu/moe.rs) on a pool of the CPU worker's size, the
/// chunk's expert inputs from the GPU (f16, pinned), the CPU's per-token sums uploaded (into the routed-expert rows,
/// free once the layer's combine ran) and added to the layer's output; host buffers for `rows` rows
struct CpuShare {
    moe: crate::cpu::moe::CpuMoe,
    rows: usize,
    hx: HostBuf,
    x: Vec<f32>,
    out: HostBuf,
    w: Vec<f32>,
}

/// A prefill's device buffers: rows per pass, ring slots, and their bytes
struct Plan {
    sub: usize,
    ns: usize,
    slot: usize,
    fixed: usize,
    score: usize,
    work: usize,
    wl16: usize,
    wl32: usize,
    w16: usize,
    wsets: usize,
    xb: usize,
}

fn env_n(k: &str, d: usize) -> usize {
    std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d)
}

/// QW_PREFILL_CPU, read at each `run` (`Prefill::cpu_frac`)
fn cpu_frac() -> f32 {
    std::env::var("QW_PREFILL_CPU").ok().and_then(|v| v.parse::<f32>().ok()).unwrap_or(0.75).clamp(0.0, 1.0)
}

/// a lent plan's chunk tokens, pass rows and ring MB (`LEND_PLANS`, with the environment's overrides)
fn lend_params(plan: usize) -> (usize, usize, usize) {
    let (pre, chunk, sub, ring) = LEND_PLANS[plan];
    (env_n(&format!("{pre}_CHUNK"), chunk), env_n(&format!("{pre}_SUB"), sub), env_n(&format!("{pre}_RING_MB"), ring))
}

/// The lent prefills (`QwenGpu::prefill_lent`): environment prefix, chunk tokens, pass rows, ring MB. [0] long prompts
/// (QW_PREFILL_LEND_MIN on), [1] mid-size ones (QW_PREFILL_MID_MIN up to QW_PREFILL_LEND_MIN): q245's larger own
/// buffers (passes of 2,048 rows, an 804 MB ring) took a cold 3.8K-token prompt in 1.51 s against 1.90 s.
const LEND_PLANS: [(&str, usize, usize, usize); 2] = [("QW_PREFILL_LEND", 32768, 8192, 1536), ("QW_PREFILL_MID", 8192, 2048, 768)];

impl Prefill {
    /// Buffers for chunks of up to `chunk` tokens on `m` (the hybrid expert path) in the free VRAM (256 MB kept, and what
    /// elastic caches may still claim: `kv_pending_bytes`): passes of QW_PREFILL_SUB (2048) rows and a stream ring of
    /// QW_PREFILL_RING_MB (768), less if they do not fit.
    /// The buffers of chunks of `chunk` tokens in the VRAM free now, carved from one allocation (returned: between
    /// prompts it holds the extension's experts, tier.rs `Ext`; no buffer keeps anything from one run to the next)
    pub fn new(m: &QwenGpu, chunk: usize) -> Result<(Prefill, Buf)> {
        let (free, _) = m.g.mem_info()?;
        let budget = free.saturating_sub(256 << 20).saturating_sub(m.kv_pending_bytes());
        let (sub, ring) = (env_n("QW_PREFILL_SUB", 2048), env_n("QW_PREFILL_RING_MB", 768));
        // the carve's 512-byte alignments: as prefill_lent's
        let slab = m.g.alloc(Self::plan(m, chunk, budget, sub, ring)?.fixed + (4 << 20))?;
        let pf = m.g.with_carve(slab.ptr, slab.bytes, || Self::build(m, chunk, budget, sub, ring, None))?;
        Ok((pf, slab))
    }

    /// The buffers of chunks of `chunk` tokens in `budget` bytes: pass rows sub_max, else sub_max / 2 (each with a ring
    /// of at least ring_mb / 3), else sub_max / 4 (any ring), each with the largest ring up to ring_mb that fits. The
    /// second set of layer weights (`dq_sets`) takes ring slots: the bytes (and so the borrowed slots of lent buffers)
    /// stay those of one set's plan; one set when that would leave the ring under QW_PREFILL_DQ_RING_MIN slots (1.5 EB:
    /// a short tail's own buffers then still overlap their dequant).
    fn plan(m: &QwenGpu, chunk: usize, budget: usize, sub_max: usize, ring_mb: usize) -> Result<Plan> {
        let c = &m.c;
        let hy = m.hyb.as_ref().context("batched prefill needs the hybrid expert path (not --exact)")?;
        ensure!(chunk >= 16 && chunk <= 32768, "prefill chunk {chunk} (16..=32768)");
        ensure!(
            c.hc == 4 && c.dim % 256 == 0 && ((c.conv_dim() == 10240 && c.d_inner == 6144 && c.v_heads == 48) || (c.conv_dim() == 8192 && c.d_inner == 4096 && c.v_heads == 32)),
            "prefill: unexpected shapes"
        );
        let (d, inter, kk, ne) = (c.dim, c.inter, c.n_used, c.n_experts);
        let ct = chunk;
        let has_exl3 = hy.cpu_roles.iter().any(|r| crate::t16::mul1(r[0].ty) || crate::t16::mul1(r[2].ty));
        let work_of = |s: usize| {
            let exl3_w = if has_exl3 {
                let sm = s.min(1024);
                carved(&[
                    inter * d * 2,
                    inter * d * 2,
                    d * inter * 2,
                    sm * d * 2,
                    sm * d * 2,
                    sm * inter * 4,
                    sm * inter * 4,
                    sm * inter * 2,
                    sm * d * 4,
                ])
            } else {
                0
            };
            [Self::hc_sizes(m, s), Self::ple_sizes(m, s), Self::gdn_sizes(m, s), Self::attn_sizes(m, s), Self::shared_sizes(m, s)]
                .iter()
                .map(|x| carved(x))
                .max()
                .unwrap()
                .max(exl3_w)
        };
        // a layer's cached dense weights (the largest layer; `wsets` sets of them) and the PLE scratch
        let (mut wl16, mut wl32, mut w16) = (0usize, 0usize, 0usize);
        for ly in &m.layers {
            let (m16, m32) = Self::layer_mats(ly);
            wl16 = wl16.max(m16.iter().map(|q| (q.rows * q.cols * 2).next_multiple_of(ALIGN)).sum());
            wl32 = wl32.max(m32.iter().map(|q| (q.rows * q.cols * 4).next_multiple_of(ALIGN)).sum());
            if let Some(p) = &ly.ple {
                w16 = w16.max(p.key.rows * p.key.cols * 2).max(p.value.rows * p.value.cols * 2);
            }
        }
        let mut wsets = dq_sets();
        // the ring slot: an expert's three matrices, each 256-aligned, the largest over the layers
        let slot = hy.cpu_roles.iter().map(|r| r.iter().map(|x| x.stride.next_multiple_of(ALIGN)).sum::<usize>()).max().unwrap_or(0);
        // the routed experts' per-chunk buffers: xq, hq (and their second planes), dm, tiles
        let (x2, h2) = aq_planes()?;
        let (xqb, hqb) = xq_hq_bytes(hy, ct, kk, d, inter);
        let xb = xqb + ct * (d / 64 * 80) * x2 as usize + hqb + ct * kk * (inter / 64 * 80) * h2 as usize + ct * kk * d * 2 + (ct * kk / 64 + ne) * 16;
        let capb = m.max_ctx / 4;
        let per_chunk = ct * (4 * d * 4 + d * 2 + d * 4 + 16 + (ne + 1) * 4 + 5 * kk * 4) + xb;
        let size = |s: usize, ns: usize| {
            let score = SCORE_BYTES.min(s * capb * 4).max(capb * 4);
            // + the carve's alignment slack per buffer
            (per_chunk + s * (d * 4 + d * 4 + 32 + d * 2) + work_of(s) + wl16 + wl32 + w16 + ne * 32 + ns * slot + score + qsa_bytes(capb, c.qsa_width(4)) + (64 << 10), score)
        };
        let sub_max = sub_max.min(ct);
        let ns_of = |mb: usize| ((mb << 20) / slot.max(1)).max(2 * EB);
        let fit = |s: usize, lo_mb: usize| {
            let s = s.max(512).min(ct);
            let base = size(s, 0).0;
            let ns = (budget.checked_sub(base + 1)? / slot.max(1)).min(ns_of(ring_mb));
            (ns >= ns_of(lo_mb)).then_some((s, ns))
        };
        let (sub, mut ns) = [(sub_max, ring_mb / 3), (sub_max / 2, ring_mb / 3), (sub_max / 4, 0)]
            .iter()
            .find_map(|&(s, mb)| fit(s, mb))
            .unwrap_or((512.min(ct), 2 * EB));
        let (fixed, score) = size(sub, ns);
        if wsets == 2 {
            let k = (wl16 + wl32).div_ceil(slot.max(1));
            // the ring left: QW_PREFILL_DQ_RING_MIN slots at least
            if ns >= k + env_n("QW_PREFILL_DQ_RING_MIN", EB + EB / 2) {
                ns -= k;
            } else {
                wsets = 1;
            }
        }
        ensure!(fixed < budget, "prefill chunk {chunk}: {:.2} GB of buffers, {:.2} GB of VRAM for them (QW_PREFILL_CHUNK smaller)", fixed as f64 / 1e9, budget as f64 / 1e9);
        Ok(Plan { sub, ns, slot, fixed, score, work: work_of(sub), wl16, wl32, w16, wsets, xb })
    }

    /// `plan`'s buffers (allocated, or carved when called inside `Gpu::with_carve`); `lent[l * E + e]`: resident
    /// experts whose slots the buffers borrow, streamed like the non-resident ones.
    fn build(m: &QwenGpu, chunk: usize, budget: usize, sub_max: usize, ring_mb: usize, lent: Option<Vec<bool>>) -> Result<Prefill> {
        let c = &m.c;
        let hy = m.hyb.as_ref().context("batched prefill needs the hybrid expert path (not --exact)")?;
        let g = &m.g;
        let (d, inter, kk, ne) = (c.dim, c.inter, c.n_used, c.n_experts);
        let ct = chunk;
        if hy.pinned.get().is_none() {
            let _ = hy.pinned.set(Pinned::new(g, m.gg, hy, c.n_layers, ne, false)?);
        }
        let Plan { sub, ns, slot, fixed, score, work, wl16, wl32, w16, wsets, xb } = Self::plan(m, chunk, budget, sub_max, ring_mb)?;
        let lent = lent.unwrap_or_default();
        let (x2, h2) = aq_planes()?;
        let mut k = HashMap::new();
        for n in [
            "qwp_hc_init", "qwp_mix_norm", "qwp_silu_f16", "qwp_mix_out", "qwp_hc_post", "qwp_f32_f16", "qwp_f16_f32", "qwp_bf16_f32", "qwp_q8r_f32", "qwp_swiglu16", "qwp_sh_gate",
            "qwp_ple_a", "qwp_ple_b", "qwp_ple_st", "dequant_q6p_f16", "dequant_f16_x8", "qw_gdn_conv", "qw_gdn_conv_hv32", "qw_gdn_chunk_prep", "qw_gdn_chunk_prep_hv32", "qw_gdn_chunk_scan", "qw_gdn_chunk_scan_hv32", "qw_gdn_chunk_scan_hv32_nc16", "qw_gdn_chunk_scan_tc", "qw_gdn_chunk_scan_tc_hv32",
            "qw_gdn_out_norm", "qw_gdn_out_norm_hv32", "qw_gdn_out_norm_f16", "qw_gdn_out_norm_f16_hv32", "qwen_qkv_prep", "qwen_qkv_prep_hq16", "qwen_idx_prep_pf_ring", "qwen_idx_pool_pf_ring", "qwen_idx_score8x2", "qwen_idx_select", "qwen_attn", "qwen_attn_hq16", "qw_route",
            "qwp_i8_quant", "qwp_i8_quant_sum", "qwp_i8_combine", "qwp_i8_combine_opt", "qwen_attn_union",
            "qwen_attn_grp8", "qwen_attn_grp16", "qwen_attn_grp8_4", "qwen_attn_grp16_4",
            "qwen_attn_grp8_f16", "qwen_attn_grp16_f16", "qwen_attn_grp8_4_f16", "qwen_attn_grp16_4_f16",
            "qwen_attn_grp8_hq16", "qwen_attn_grp16_hq16", "qwen_attn_grp8_4_hq16", "qwen_attn_grp16_4_hq16",
            "qwen_attn_grp8_f16_hq16", "qwen_attn_grp16_f16_hq16", "qwen_attn_grp8_4_f16_hq16", "qwen_attn_grp16_4_f16_hq16",
            "qwp_post_norm", "qwp_mix_out16",
            "qwen_idx_kprep", "qwen_idx_score_h", "qwen_idx_select_tp", "qwen_idx_cmp", "add_inplace", "qwen_idx_select_w4", "qwen_idx_select_tp_w4",
            "dequant_m1_f16", "dequant_m1_f16_3", "gather_h_t16_pre2", "t16_post_gu_pre", "t16_post_scatter_add",
            "m1g_gu_k2", "m1g_gu_k3", "m1g_gu_k4", "m1g_gu_k5", "m1g_gu_k6", "m1g_down_k2", "m1g_down_k3", "m1g_down_k4", "m1g_down_k5", "m1g_down_k6", "m1g_combine", "df2_tap",
        ] {
            k.insert(n, g.kernel(n)?);
        }
        for (n, t, gq) in [
            ("qwen_attn_grp8", 8, 12), ("qwen_attn_grp16", 8, 12), ("qwen_attn_grp8_4", 4, 12), ("qwen_attn_grp16_4", 4, 12),
            ("qwen_attn_grp8_f16", 8, 12), ("qwen_attn_grp16_f16", 8, 12), ("qwen_attn_grp8_4_f16", 4, 12), ("qwen_attn_grp16_4_f16", 4, 12),
            ("qwen_attn_grp8_hq16", 8, 8), ("qwen_attn_grp16_hq16", 8, 8), ("qwen_attn_grp8_4_hq16", 4, 8), ("qwen_attn_grp16_4_hq16", 4, 8),
            ("qwen_attn_grp8_f16_hq16", 8, 8), ("qwen_attn_grp16_f16_hq16", 8, 8), ("qwen_attn_grp8_4_f16_hq16", 4, 8), ("qwen_attn_grp16_4_f16_hq16", 4, 8),
        ] {
            g.set_smem(k[n], qg_smem(t, gq))?;
        }
        // the union's bitmap and u16 prefixes (6 bytes per 32 cells); the selection's wide bitmaps
        g.set_smem(k["qwen_attn_union"], 6 * m.max_ctx.div_ceil(32))?;
        let wide = m.max_ctx > QSA_NARROW_CELLS;
        if wide {
            g.set_smem(k["qwen_idx_select_w4"], QSA_W4_SMEM as usize)?;
            g.set_smem(k["qwen_idx_select_tp_w4"], QSA_W4_SMEM as usize)?;
        }
        let prof = std::env::var("QW_PREFILL_PROF").is_ok_and(|v| v == "1");
        let mut ki8 = HashMap::new();
        let mut ki8_opt = HashMap::new();
        let mut ki8_q4sb = HashMap::new();
        for (ci, &(_, nt, ww, ast)) in I8_CFGS.iter().enumerate() {
            let modes: &[(u8, u8)] = if I8_CFGS[ci].0 == 'b' { &AQ_MODES[..1] } else { &AQ_MODES };
            for (gu, t) in I8_TYPES {
                for rp in [false, true] {
                    // gate|up kernels per mode pair, down kernels per H mode
                    let mut ams: Vec<u8> = modes.iter().map(|&(x, h)| if gu { 10 * x + h } else { h }).collect();
                    ams.sort_unstable();
                    ams.dedup();
                    for am in ams {
                        let im = if gu { am / 10 } else { am };
                        let (kf, smem) = (g.kernel(&i8_name(ci, gu, t, rp, am))?, i8_smem(t, nt, ww, ast, im));
                        g.set_smem(kf, smem as usize)?;
                        ki8.insert((ci, gu, t, rp, am), (kf, smem));
                        if am == 0 {
                            let kfo = g.kernel(&i8_opt_name(ci, gu, t, rp, am))?;
                            g.set_smem(kfo, smem as usize)?;
                            ki8_opt.insert((ci, gu, t, rp, am), (kfo, smem));
                        }
                    }
                }
            }
            for (gu, t) in I8_KQ_TYPES {
                for rp in [false, true] {
                    let (kf, smem) = (g.kernel(&i8_name(ci, gu, t, rp, 0))?, i8_smem(t, nt, ww, ast, 0));
                    g.set_smem(kf, smem as usize)?;
                    ki8.insert((ci, gu, t, rp, 0), (kf, smem));
                }
            }
            let (kfsb, smem) = (g.kernel(&i8_q4sb_name(ci))?, i8_smem(20, nt, ww, ast, 0));
            g.set_smem(kfsb, smem as usize)?;
            ki8_q4sb.insert(ci, (kfsb, smem));
        }
        let a = |n: usize| g.alloc(n.max(ALIGN));
        let up_cap = up_bytes(ct, kk, ne);
        let pf = Prefill {
            chunk,
            sub,
            sub_cap: sub,
            k,
            res: a(ct * 4 * d * 4)?,
            h16: a(ct * d * 2)?,
            out32: a(ct * d * 4)?,
            injf: a(ct * 4 * 4)?,
            rl: a(ct * (ne + 1) * 4)?,
            h32: a(sub * d * 4)?,
            mo: a(sub * d * 4)?,
            inj: a(sub * 4 * 4)?,
            rsc: a(sub * 4 * 4)?,
            ple16: a(sub * d * 2)?,
            work: a(work)?,
            wl: (0..wsets).map(|_| Ok((a(wl16)?, a(wl32)?))).collect::<Result<_>>()?,
            wmap: [vec![], vec![]],
            wcur: 0,
            dq_side: false,
            dq_ev: [(g.event()?, g.event()?), (g.event()?, g.event()?)],
            dq_next: None,
            w16: a(w16)?,
            up_dev: a(up_cap)?,
            ring: a(ns * slot)?,
            slot,
            ns,
            ev_ready: (0..ns).map(|_| g.event()).collect::<Result<_>>()?,
            ev_free: (0..ns).map(|_| g.event()).collect::<Result<_>>()?,
            q: vec![],
            qslot: vec![],
            decided: 0,
            dma: 0,
            used: 0,
            ncopy: 0,
            nissued: 0,
            nrel: 0,
            nland: 0,
            routed: vec![false; c.n_layers * ne],
            layer_routed: vec![false; c.n_layers],
            nonres: (0..c.n_layers).map(|l| (0..ne as u32).filter(|&e| !hy.resident[l * ne + e as usize] || lent.get(l * ne + e as usize).is_some_and(|&x| x)).collect()).collect(),
            qbase: vec![0; c.n_layers + 1],
            prefetch_min: 4096,
            prefetch: false,
            link_ahead: LINK_AHEAD,
            score: a(score)?,
            qsa_tp: true,
            qsa_check: false,
            kbm: a(m.max_ctx / 4 * 128 * 4)?,
            kbh: a(m.max_ctx / 4 * 128 * 2)?,
            kn: a(m.max_ctx / 4 * 8)?,
            kmx: a((m.max_ctx / 4).div_ceil(32) * 8)?,
            qstat: a(32)?,
            qchk: a(QSA_CHK * (c.qsa_width(4) + 1) * 4)?,
            zero: a(d * 4)?,
            sel: a(ct * kk * 4)?,
            wts: a(ct * kk * 4)?,
            xq: a(xq_hq_bytes(hy, ct, kk, d, inter).0)?,
            hq: a(xq_hq_bytes(hy, ct, kk, d, inter).1)?,
            xq2: if x2 { Some(a(ct * (d / 64 * 80))?) } else { None },
            hq2: if h2 { Some(a(ct * kk * (inter / 64 * 80))?) } else { None },
            dm: a(ct * kk * d * 2)?,
            hin: HostBuf::new(2 * ct * d * 4)?,
            hsel: HostBuf::new(2 * ct * kk * 4)?,
            seed: None,
            hup: HostBuf::new(up_cap)?,
            ev_route: g.event()?,
            ev_sel: g.event()?,
            ev_hin_free: g.event()?,
            hin_pending: false,
            exp: ExpScratch::new(ne),
            prof: if prof { Some(Prof { evs: vec![], used: 0, cur: None, segs: vec![], dma: vec![] }) } else { None },
            stats: Stats::default(),
            dump: None,
            tap_layers: std::env::var("QW_PF_TAPS").map(|v| v.split(',').filter_map(|s| s.trim().parse().ok()).collect()).unwrap_or_default(),
            taps: vec![],
            last_n: 0,
            first: 0,
            lent,
            cpu_frac: 0.0,
            cpu_us: 25.0,
            gpu_us: 80.0,
            cpu: None,
            ki8,
            ki8_opt,
            ki8_q4sb,
            i8cfg: 0,
            aq: DEFAULT_AQ,
            moe_i8_opt: true,
            moe_i8_q4sb: true,
            attn_gt: 4,
            m1g: true,
            sel_k: if wide { ["qwen_idx_select_w4", "qwen_idx_select_tp_w4"] } else { ["qwen_idx_select", "qwen_idx_select_tp"] },
            sel_smem: if wide { QSA_W4_SMEM } else { 0 },
            hc_fuse: true,
            mix16: true,
            pf_f16_fuse: true,
            pf_host_opt: true,
            ne,
        };
        eprintln!(
            "qwen prefill: chunks of {chunk} tokens in passes of {sub}, {:.2} GB of device buffers (work {:.0} MB, layer weights {:.0} MB x{wsets}, routed-expert rows {:.0} MB, ring {:.0} MB ({ns} experts), scores {:.0} MB){}{}",
            fixed as f64 / 1e9,
            work as f64 / 1e6,
            (wl16 + wl32) as f64 / 1e6,
            xb as f64 / 1e6,
            (ns * slot) as f64 / 1e6,
            score as f64 / 1e6,
            if prof { ", profiling" } else { "" },
            if pf.lent.is_empty() { String::new() } else { format!(", in {} borrowed expert slots", pf.lent.iter().filter(|&&x| x).count()) }
        );
        Ok(pf)
    }

    /// rows per pass (1 ..= the buffers' pass rows): smaller passes for tests
    pub fn set_sub(&mut self, s: usize) -> Result<()> {
        ensure!(s >= 1 && s <= self.sub_cap, "prefill passes of {s} rows (buffers for {})", self.sub_cap);
        self.sub = s;
        Ok(())
    }

    /// rows per pass
    pub fn sub(&self) -> usize {
        self.sub
    }

    /// stage timing on (CUDA events per stage; a sync per chunk)
    pub fn set_prof(&mut self, on: bool) {
        if on && self.prof.is_none() {
            self.prof = Some(Prof { evs: vec![], used: 0, cur: None, segs: vec![], dma: vec![] });
        } else if !on {
            self.prof = None;
        }
    }

    fn hc_sizes(m: &QwenGpu, n: usize) -> Vec<usize> {
        let (d, r) = (m.c.dim, m.c.hc_rank);
        // xn16 [n][4D], lo32 [n][R], lo16 [n][R], gate32 [n][4D]
        vec![n * 4 * d * 2, n * r * 4, n * r * 2, n * 4 * d * 4]
    }
    fn ple_sizes(m: &QwenGpu, n: usize) -> Vec<usize> {
        let d = m.c.dim;
        // key [n][4D], value [n][D], (gate, rg) [n][4][2]
        vec![n * 4 * d * 4, n * d * 4, n * 8 * 4]
    }
    fn gdn_sizes(m: &QwenGpu, n: usize) -> Vec<usize> {
        let c = &m.c;
        let (cd, di, nv) = (c.conv_dim(), c.d_inner, c.v_heads);
        // qkvz [n][cd + di], ab [n][2 nv], conv out [n][cd], core out [n][di] f32 + f16, chunk scratch
        vec![n * (cd + di) * 4, n * 2 * nv * 4, n * cd * 4, n * di * 4, n * di * 2, n.div_ceil(16) * nv * (2 * 16 * 20 + 2 * 16) * 4]
    }
    fn attn_sizes(m: &QwenGpu, n: usize) -> Vec<usize> {
        let c = &m.c;
        let (hd, kvd, iqd) = (c.n_head * c.head_dim, c.n_kv * c.head_dim, c.idx_heads * c.idx_dim);
        // qf [n][2 hd], k, v [n][kvd], iq [n][iqd], ik [n][idx_dim], q, gate [n][hd], iqo [n][iqd], idx [n][qsa],
        // nsel [n], out f32 + f16 [n][hd], per group the union's cells i32 and token masks u8 [group size x 2051] and
        // its size
        let ng = n.div_ceil(QG_MIN);
        let uw = ng * QG_MIN * c.qsa_width(4);
        vec![n * 2 * hd * 4, n * kvd * 4, n * kvd * 4, n * iqd * 4, n * c.idx_dim * 4, n * hd * 4, n * hd * 4, n * iqd * 4, n * c.qsa_width(4) * 4, n * 4, n * hd * 4, n * hd * 2, uw * 4, uw, ng * 4]
    }
    fn shared_sizes(m: &QwenGpu, n: usize) -> Vec<usize> {
        let si = m.c.sh_inter;
        // shared expert gate|up f32 [n][2 si], h f16 [n][si]
        vec![n * 2 * si * 4, n * si * 2]
    }

    fn p(&mut self, g: &Gpu, label: &'static str) -> Result<()> {
        match self.prof.as_mut() {
            Some(p) => p.mark(g, label),
            None => Ok(()),
        }
    }

    fn launch(&self, g: &Gpu, name: &str, grid: (u32, u32, u32), block: u32, args: &[Arg]) -> Result<()> {
        self.launch_smem(g, name, grid, block, 0, args)
    }

    fn launch_smem(&self, g: &Gpu, name: &str, grid: (u32, u32, u32), block: u32, smem: u32, args: &[Arg]) -> Result<()> {
        let k = *self.k.get(name).with_context(|| format!("kernel {name} not loaded"))?;
        g.launch(k, grid, block, smem, args)
    }

    /// a layer's dense matrices cached per chunk: (f16 ones, exact f32 ones); PLE's are not (one layer, w16 scratch)
    fn layer_mats(ly: &QLayer) -> (Vec<&QMat>, Vec<&QMat>) {
        let mut m16: Vec<&QMat> = vec![&ly.hc_attn.down, &ly.hc_attn.up, &ly.hc_ffn.down, &ly.hc_ffn.up, &ly.ffn.sh_gu, &ly.ffn.sh_down];
        let mut m32: Vec<&QMat> = vec![&ly.ffn.router];
        match &ly.mixer {
            Mixer::Gdn(w) => {
                m16.extend([&w.qkvz, &w.out]);
                m32.push(&w.ab);
            }
            Mixer::Attn(w) => {
                m16.extend([&w.qkv, &w.o]);
                m32.push(&w.idx);
            }
        }
        (m16, m32)
    }

    /// Dequantize layer ly's dense weights into weight set `set` (once per chunk and layer; the passes reuse them), on
    /// the stream `launch` goes to.
    fn load_layer(&mut self, g: &Gpu, ly: &QLayer, set: usize) -> Result<()> {
        let (wl16, wl32) = (self.wl[set].0.ptr, self.wl[set].1.ptr);
        let mut map = std::mem::take(&mut self.wmap[set]);
        map.clear();
        let (m16, m32) = Self::layer_mats(ly);
        let mut o = 0usize;
        for w in m16 {
            let dst = wl16 + o as u64;
            self.dq16_into(g, w, 0, w.rows, dst)?;
            map.push((w.buf.ptr, dst));
            o += (w.rows * w.cols * 2).next_multiple_of(ALIGN);
        }
        let mut o = 0usize;
        for w in m32 {
            let dst = match &w.kind {
                WKind::Bf16 => {
                    let (dst, nv) = (wl32 + o as u64, w.rows * w.cols);
                    self.launch(g, "qwp_bf16_f32", ((nv as u32).div_ceil(256), 1, 1), 256, &[Arg::P(w.buf.ptr), Arg::P(dst), Arg::P(nv as u64)])?;
                    o += (nv * 4).next_multiple_of(ALIGN);
                    dst
                }
                WKind::Q8 { d } => {
                    let (dst, nv) = (wl32 + o as u64, w.rows * w.cols);
                    self.launch(g, "qwp_q8r_f32", ((nv as u32).div_ceil(256), 1, 1), 256, &[Arg::P(w.buf.ptr), Arg::P(d.ptr), Arg::P(dst), Arg::P(nv as u64)])?;
                    o += (nv * 4).next_multiple_of(ALIGN);
                    dst
                }
                WKind::F32 => w.buf.ptr,
                _ => bail!("prefill: {} x {} matrix is not BF16 / Q8_0 / F32 (exact f32 GEMM)", w.rows, w.cols),
            };
            map.push((w.buf.ptr, dst));
        }
        self.wmap[set] = map;
        Ok(())
    }

    /// `dq_side`: layer l's dense weights (ly) dequantized into the set the current layer does not read, on the aux
    /// stream: after the main stream's last read of that set (`dq_ev` .1), recorded as done (`dq_ev` .0, waited for by
    /// `use_layer`)
    fn dq_ahead(&mut self, g: &Gpu, l: usize, ly: &QLayer) -> Result<()> {
        ensure!(self.dq_next.is_none(), "prefill: layer {l}'s weights dequantized ahead with another layer's pending");
        let s = 1 - self.wcur;
        g.wait_aux(self.dq_ev[s].1)?;
        g.set_aux(true);
        let r = self.load_layer(g, ly, s);
        g.set_aux(false);
        // recorded on failure too: `dq_drain` orders whatever was enqueued
        g.record_aux(self.dq_ev[s].0)?;
        self.dq_next = Some((l, s));
        r
    }

    /// Layer l's dense weights for its passes (`wcur`): dequantized now on the main stream into set 0, or with
    /// `dq_side` the set `dq_ahead` filled, the main stream waiting for it
    fn use_layer(&mut self, g: &Gpu, l: usize, ly: &QLayer) -> Result<()> {
        self.p(g, "dense gemm")?;
        if !self.dq_side {
            self.wcur = 0;
            return self.load_layer(g, ly, 0);
        }
        let (dl, s) = self.dq_next.take().with_context(|| format!("prefill: layer {l}'s weights not dequantized ahead"))?;
        ensure!(dl == l, "prefill: layer {dl}'s weights dequantized ahead, layer {l} next");
        g.wait(self.dq_ev[s].0, false)?;
        self.wcur = s;
        Ok(())
    }

    /// a dequantization `dq_ahead` enqueued and nobody waited for (a run that failed): the main stream waits for it, so
    /// that later work on the buffers' VRAM comes after it
    fn dq_drain(&mut self, g: &Gpu) -> Result<()> {
        match self.dq_next.take() {
            Some((_, s)) => g.wait(self.dq_ev[s].0, false),
            None => Ok(()),
        }
    }

    /// the cached copy of w (row r0 on), if the current layer holds it
    fn cached(&self, w: &QMat, r0: usize, bytes: usize) -> Option<u64> {
        self.wmap[self.wcur].iter().find(|x| x.0 == w.buf.ptr).map(|x| x.1 + (r0 * w.cols * bytes) as u64)
    }

    /// rows [r0, r0 + rows) of w as f16 in w16
    fn dq16(&self, g: &Gpu, w: &QMat, r0: usize, rows: usize) -> Result<u64> {
        self.dq16_into(g, w, r0, rows, self.w16.ptr)?;
        Ok(self.w16.ptr)
    }

    /// rows [r0, r0 + rows) of w as f16 at out
    fn dq16_into(&self, g: &Gpu, w: &QMat, r0: usize, rows: usize, out: u64) -> Result<()> {
        let k = w.cols;
        match &w.kind {
            WKind::Q6 { hi, sc, d } => self.launch(
                g,
                "dequant_q6p_f16",
                ((k as u32).div_ceil(256), rows as u32, 1),
                256,
                &[Arg::P(w.buf.ptr + (r0 * k / 2) as u64), Arg::P(hi.ptr + (r0 * k / 4) as u64), Arg::P(sc.ptr + (r0 * k / 16) as u64), Arg::P(d.ptr + (r0 * k / 256 * 2) as u64), Arg::P(out), Arg::I(rows as i32), Arg::I(k as i32)],
            )?,
            WKind::Q8 { d } => self.launch(
                g,
                "dequant_f16_x8",
                (((k / 8) as u32).div_ceil(256), rows as u32, 1),
                256,
                &[Arg::I(1008), Arg::P(w.buf.ptr + (r0 * k) as u64), Arg::P(d.ptr + (r0 * k / 32 * 2) as u64), Arg::P(out), Arg::I(rows as i32), Arg::I(k as i32)],
            )?,
            WKind::Bf16 => self.launch(
                g,
                "dequant_f16_x8",
                (((k / 8) as u32).div_ceil(256), rows as u32, 1),
                256,
                &[Arg::I(30), Arg::P(w.buf.ptr + (r0 * k * 2) as u64), Arg::P(0), Arg::P(out), Arg::I(rows as i32), Arg::I(k as i32)],
            )?,
            WKind::F32 => self.launch(
                g,
                "dequant_f16_x8",
                (((k / 8) as u32).div_ceil(256), rows as u32, 1),
                256,
                &[Arg::I(0), Arg::P(w.buf.ptr + (r0 * k * 4) as u64), Arg::P(0), Arg::P(out), Arg::I(rows as i32), Arg::I(k as i32)],
            )?,
        }
        Ok(())
    }

    /// y [n][ldy] (cols 0..rows) = x16 [n][w.cols] . W[r0 .. r0 + rows]^T, f16 tensor cores, f32 out
    #[allow(clippy::too_many_arguments)]
    fn gemm16(&mut self, g: &Gpu, w: &QMat, r0: usize, rows: usize, x16: u64, y: u64, ldy: usize, n: usize) -> Result<()> {
        self.p(g, "dense gemm")?;
        let w16 = match self.cached(w, r0, 2) {
            Some(p) => p,
            None => self.dq16(g, w, r0, rows)?,
        };
        if pf_fp16_dense() && self.dm.bytes >= n * rows * 2 {
            g.gemm_f16h_c16(x16, w16, self.dm.ptr, n, w.cols, rows, rows)?;
            return self.launch(g, "qwp_f16_f32", ((rows as u32).div_ceil(256), n as u32, 1), 256, &[Arg::P(self.dm.ptr), Arg::I(rows as i32), Arg::P(y), Arg::I(ldy as i32), Arg::I(rows as i32)]);
        }
        g.gemm_f16(x16, w16, y, n, w.cols, rows, ldy)
    }

    /// y [n][ldy] = x32 [n][w.cols] . W[r0 .. r0 + rows]^T in exact f32 (BF16 / F32 weights)
    #[allow(clippy::too_many_arguments)]
    fn gemm32(&mut self, g: &Gpu, w: &QMat, r0: usize, rows: usize, x32: u64, y: u64, ldy: usize, n: usize) -> Result<()> {
        self.p(g, "dense gemm")?;
        let wp = self.cached(w, r0, 4).with_context(|| format!("prefill: the {} x {} f32 matrix is not in the layer cache", w.rows, w.cols))?;
        g.gemm_f32(x32, wp, y, n, w.cols, rows, ldy)
    }

    /// Prefill `toks` at positions m.pos.. (see the module doc). `on_chunk(gpu, rows, p0, n)` runs after each chunk
    /// with that chunk's final residual rows [n][4][D] f32 on the device (valid until the next chunk; enqueue only):
    /// the MTP drafter's prompt K/V.
    pub fn run(&mut self, m: &mut QwenGpu, toks: &[u32], mode: LogitsMode, on_chunk: &mut dyn FnMut(&Gpu, u64, usize, usize) -> Result<()>) -> Result<Option<Vec<f32>>> {
        ensure!(!toks.is_empty(), "prefill of no tokens");
        ensure!(m.pos + toks.len() <= m.max_ctx, "context full: {} + {} tokens > {} cells", m.pos, toks.len(), m.max_ctx);
        m.settle()?;
        ensure!(!m.pending, "prefill with a verify awaiting its commit");
        // the experts streamed rather than read in place: those not in the store now (a parked tier changes which:
        // QwenGpu::set_tier_keep) or in the slots the buffers borrow
        {
            let hy = m.hyb.as_ref().context("prefill: no hybrid experts")?;
            let ne = m.c.n_experts;
            let lent = &self.lent;
            for (l, nr) in self.nonres.iter_mut().enumerate() {
                nr.clear();
                nr.extend((0..ne as u32).filter(|&e| !hy.resident[l * ne + e as usize] || lent.get(l * ne + e as usize).is_some_and(|&x| x)));
            }
        }
        // the zero row again: on lent store slots (`prefill_lent`) the refill after the last run wrote experts over it
        m.g.memset(self.zero.ptr, self.zero.bytes)?;
        let t0 = std::time::Instant::now();
        let cfg = std::env::var("QW_PREFILL_I8").unwrap_or_default();
        self.i8cfg = I8_CFGS.iter().position(|c| cfg.starts_with(c.0)).unwrap_or(if self.chunk >= 16384 { 2 } else { 0 });
        self.aq = aq_env()?;
        self.m1g = std::env::var("QW_PF_M1G").map_or(true, |v| v != "0");
        self.attn_gt = match std::env::var("QW_PREFILL_ATTN").as_deref() {
            Ok("tok") => 0,
            Ok("grp4") => 4,
            _ => 8,
        };
        self.hc_fuse = std::env::var("QW_PREFILL_HCF").map_or(true, |v| v != "0");
        self.mix16 = std::env::var("QW_PREFILL_MIX16").map_or(true, |v| v != "0");
        self.pf_f16_fuse = std::env::var("QW_PF_F16_FUSE").map_or(true, |v| v != "0");
        self.pf_host_opt = std::env::var("QW_PF_HOST_OPT").map_or(true, |v| v != "0");
        self.moe_i8_opt = std::env::var("QW_MOE_I8_OPT").map_or(true, |v| v != "0");
        self.moe_i8_q4sb = std::env::var("QW_MOE_I8_Q4SB").map_or(true, |v| v != "0");
        self.qsa_tp = std::env::var("QW_PREFILL_QSA").map_or(true, |v| v != "exact");
        self.qsa_check = std::env::var("QW_PREFILL_QSA_CHECK").is_ok_and(|v| v == "1");
        self.cpu_frac = cpu_frac();
        self.prefetch_min = if self.lent.is_empty() { env_n("QW_PREFILL_PREFETCH", 4096) } else { env_n("QW_PREFILL_LENT_PREFETCH", 2048) };
        let us = |k: &str, d: f32| std::env::var(k).ok().and_then(|v| v.parse::<f32>().ok()).unwrap_or(d);
        (self.cpu_us, self.gpu_us) = (us("QW_PREFILL_CPU_US", 25.0), us("QW_PREFILL_GPU_US", 80.0));
        ensure!((self.aq.0 != 2 || self.xq2.is_some()) && (self.aq.1 != 2 || self.hq2.is_some()), "QW_PREFILL_AQ {:?}: the buffers have no second planes (QW_PREFILL_AQ_PLANES=1 when they are made)", self.aq);
        self.dq_side = self.wl.len() == 2 && std::env::var("QW_PREFILL_DQ_SIDE").map_or(true, |v| v != "0");
        if self.dq_side {
            // the aux stream's dequantizations come after the main stream's work so far (the last run, the decode's
            // reads of borrowed slots, the extension leaving the buffers)
            for (_, f) in self.dq_ev {
                m.g.record(f, false)?;
            }
        }
        // the chunks: `first` tokens (when set below `chunk`), then chunks of `chunk`; unset, the same cut as
        // toks.chunks(chunk)
        let first = std::mem::take(&mut self.first);
        let cut = if first > 0 && first < self.chunk { first } else { self.chunk };
        let (head, rest) = toks.split_at(cut.min(toks.len()));
        let pieces: Vec<&[u32]> = std::iter::once(head).chain(rest.chunks(self.chunk)).collect();
        let nch = pieces.len();
        let r = (|| -> Result<usize> {
            let mut last_n = 0;
            for (i, &ch) in pieces.iter().enumerate() {
                let p0 = m.pos;
                self.chunk_pass(m, ch, i + 1 < nch)?;
                on_chunk(&m.g, self.res.ptr, p0, ch.len())?;
                last_n = ch.len();
                self.last_n = last_n;
                if let Some(p) = self.prof.as_mut() {
                    p.collect(&m.g, &mut self.stats)?;
                }
            }
            Ok(last_n)
        })();
        let dr = self.dq_drain(&m.g);
        let last_n = r?;
        dr?;
        let out = if matches!(mode, LogitsMode::Last | LogitsMode::LastDevice) {
            self.p(&m.g, "head")?;
            let (d, hc) = (m.c.dim, m.c.hc);
            m.g.dtod(m.res.ptr, self.res.ptr + ((last_n - 1) * hc * d * 4) as u64, hc * d * 4)?;
            // the head mixer reads the row's sum-of-squares partials: res += 0 (inject 0) recomputes them
            m.launch("qw_hc_post", ((d / 256) as u32, hc as u32, 1), 256, &[Arg::P(m.res.ptr), Arg::P(self.zero.ptr), Arg::P(self.zero.ptr), Arg::P(m.ssq.ptr), Arg::I(d as i32), Arg::I(hc as i32)])?;
            m.hc_mix(&m.head_hc, -1, 0, 1)?;
            m.gemv(&m.head, m.h.ptr, m.logits.ptr, 1)?;
            if mode == LogitsMode::Last {
                let mut v = vec![0f32; m.c.vocab];
                m.g.dtoh(&mut v, m.logits.ptr)?;
                Some(v)
            } else {
                None
            }
        } else {
            None
        };
        m.g.sync()?;
        self.hin_pending = false;
        if let Some(p) = self.prof.as_mut() {
            p.collect(&m.g, &mut self.stats)?;
        }
        m.last_t = 1;
        self.stats.tokens += toks.len();
        self.stats.chunks += nch;
        self.stats.wall_s += t0.elapsed().as_secs_f64();
        Ok(out)
    }

    /// one chunk (<= self.chunk tokens) through every layer, in passes of `sub` rows except the routed experts (one
    /// pass of their weights per chunk); m.pos / m.toks advance; `more`: another chunk follows (with `dq_side` its first
    /// layer's weights are dequantized under this chunk's last layer)
    fn chunk_pass(&mut self, m: &mut QwenGpu, toks: &[u32], more: bool) -> Result<()> {
        use rayon::prelude::*;
        // the first layer's weights on the aux stream while the host makes the inputs (unless the last chunk's last layer
        // enqueued them)
        if self.dq_side && self.dq_next.is_none() {
            self.dq_ahead(&m.g, 0, &m.layers[0])?;
        }
        let n = toks.len();
        let (d, p0) = (m.c.dim, m.pos);
        let base = m.toks.len();
        m.toks.extend_from_slice(toks);
        if !self.tap_layers.is_empty() {
            self.taps.clear();
            self.taps.resize(self.tap_layers.len() * n * d, 0);
        }
        // inputs on the CPU: embedding rows and PLE rows (with QW_PF_HOST_OPT, wait only for ev_hin_free so the CPU
        // prepares the next chunk's embeddings + PLE while the GPU finishes the previous chunk's tail layers & on_chunk)
        let th = std::time::Instant::now();
        if self.pf_host_opt {
            if self.hin_pending {
                m.g.event_sync(self.ev_hin_free)?;
                self.hin_pending = false;
            }
        } else {
            m.g.sync()?;
            self.hin_pending = false;
        }
        {
            let et = m.gg.get("token_embd.weight")?;
            let rb = et.ty.row_bytes(d);
            let eb = m.gg.bytes(et);
            let hin = self.hin.as_mut_slice::<f32>();
            let (x0, ple) = hin.split_at_mut(self.chunk * d);
            // an image cell takes its image row (qwen::image) in place of the pad token's embedding
            let imgs = m.imgs.clone();
            let embd_abl = m.ablate_on.then_some(m.ablate_embd.as_ref()).flatten();
            x0[..n * d].par_chunks_mut(d).zip(toks.par_iter()).enumerate().for_each(|(j, (row, &t))| match crate::qwen::image::row_at(&imgs, p0 + j, d) {
                Some(r) => row.copy_from_slice(r),
                None => {
                    crate::formats::dequant_row(et.ty, &eb[t as usize * rb..(t as usize + 1) * rb], row);
                    if let Some(e) = embd_abl {
                        e.apply(row);
                    }
                }
            });
            if !m.c.ple_layers.is_empty() {
                let (c, all, pt) = (&m.c, &m.toks, &m.ple_table);
                let nh = c.ple_heads();
                ple[..n * d].par_chunks_mut(d).enumerate().for_each(|(j, row)| {
                    let mut rows = [0u64; 32];
                    c.ple_rows_into(&all[..base + j + 1], &mut rows[..nh]);
                    pt.gather(&rows[..nh], row);
                });
            }
        }
        self.stats.host_inputs_s += th.elapsed().as_secs_f64();
        {
            let mr: &QwenGpu = m;
            let g = &mr.g;
            let (kk, s) = (mr.c.n_used, self.sub);
            let hp = self.hin.host_ptr() as *const f32;
            self.stream_begin(mr, n)?;
            // the last layer's expert-side hc post deferred into this layer's first norm (QW_PREFILL_HCF; not before PLE
            // layers, nor when dumping the per-layer residuals)
            let mut pend = false;
            for (l, ly) in mr.layers.iter().enumerate() {
                self.use_layer(g, l, ly)?;
                for s0 in (0..n).step_by(s) {
                    let ns = s.min(n - s0);
                    if l == 0 {
                        self.p(g, "inputs + hc")?;
                        g.htod(self.mo.ptr, unsafe { std::slice::from_raw_parts(hp.add(s0 * d), ns * d) })?;
                        self.launch(g, "qwp_hc_init", ((d / 256) as u32, ns as u32, 1), 256, &[Arg::P(self.mo.ptr), Arg::P(self.res_rows(d, s0)), Arg::I(d as i32)])?;
                    }
                    if let Some(pw) = &ly.ple {
                        self.p(g, "ple")?;
                        g.htod(self.mo.ptr, unsafe { std::slice::from_raw_parts(hp.add((self.chunk + s0) * d), ns * d) })?;
                        self.launch(g, "qwp_f32_f16", ((d as u32).div_ceil(256), ns as u32, 1), 256, &[Arg::P(self.mo.ptr), Arg::I(d as i32), Arg::P(self.ple16.ptr), Arg::I(d as i32), Arg::I(d as i32)])?;
                        self.ple(mr, l, pw, s0, ns)?;
                    }
                    // the previous layer's expert-side hc post (rows s0 ..) fused into this mixer's norm
                    let pp = pend.then(|| (self.out32.ptr + (s0 * d * 4) as u64, self.injf.ptr + (s0 * 16) as u64));
                    self.hc_mix(mr, &ly.hc_attn, s0, ns, self.inj.ptr, pp)?;
                    if let Some(ti) = self.tap_layers.iter().position(|&t| t == l) {
                        let rows = g.download::<u16>(self.h16.ptr + (s0 * d * 2) as u64, ns * d)?;
                        self.taps[(ti * n + s0) * d..(ti * n + s0 + ns) * d].copy_from_slice(&rows);
                    }
                    if let (Some((_, tp)), Some(ti)) = (mr.df2_taps, crate::qwen::dflash2::TAPS.iter().position(|&x| x == l)) {
                        // [qwen35b-dflash2] the rows of the context's last positions (from mr.df2_pf.0) into the
                        // drafter's prefill taps
                        let a = p0 + s0;
                        let skip = mr.df2_pf.0.saturating_sub(a).min(ns);
                        if skip < ns {
                            self.launch(g, "df2_tap", ((d / 256) as u32, (ns - skip) as u32, 1), 256, &[Arg::P(self.h16.ptr + ((s0 + skip) * d * 2) as u64), Arg::I(d as i32), Arg::I(0), Arg::P(tp), Arg::I(0), Arg::I((a + skip - mr.df2_pf.0) as i32), Arg::I(ti as i32), Arg::I(d as i32)])?;
                        }
                    }
                    match &ly.mixer {
                        Mixer::Gdn(w) => self.gdn(mr, w, s0, ns)?,
                        Mixer::Attn(w) => self.attn(mr, w, s0, ns, p0 + s0)?,
                    }
                    mr.ablate_rows(l, super::ABL_ATTN, self.mo.ptr, ns, d)?;
                    if self.hc_fuse {
                        self.hc_mix(mr, &ly.hc_ffn, s0, ns, self.injf.ptr + (s0 * 16) as u64, Some((self.mo.ptr, self.inj.ptr)))?;
                    } else {
                        self.hc_post(g, d, s0, ns, self.mo.ptr, self.inj.ptr)?;
                        self.hc_mix(mr, &ly.hc_ffn, s0, ns, self.injf.ptr + (s0 * 16) as u64, None)?;
                    }
                    self.ffn_pass(mr, &ly.ffn, s0, ns)?;
                }
                if self.pf_host_opt && (l == 0 || ly.ple.is_some()) {
                    // all htod reads from self.hin for this layer are enqueued on the main stream
                    g.record(self.ev_hin_free, false)?;
                    self.hin_pending = true;
                }
                if self.dq_side {
                    // the passes were the layer's weights' only readers
                    g.record(self.dq_ev[self.wcur].1, false)?;
                }
                // the picks to the host on the aux stream (after the last pass's routing; its shared expert runs
                // meanwhile), not behind the side stream's queued expert copies; the host feeds the copy queue while it waits
                g.wait_aux(self.ev_route)?;
                {
                    let hs = self.hsel.as_mut_slice::<u32>();
                    let (hsel, hw) = hs.split_at_mut(self.chunk * kk);
                    g.dtoh_aux(&mut hsel[..n * kk], self.sel.ptr)?;
                    g.dtoh_aux(&mut hw[..n * kk], self.wts.ptr)?;
                }
                // the CPU share's inputs: only for layers it can run (QW-P20: EXL3 layers never have one, and their f16
                // rows were 640 MB of copies a 3,845-token prompt)
                if self.cpu_share_on(mr, l) {
                    let h16 = self.h16.ptr;
                    let cs = self.cpu_share(mr, n)?;
                    let hx = cs.hx.as_mut_slice::<u16>();
                    g.dtoh_aux(&mut hx[..n * d], h16)?;
                }
                g.record_aux(self.ev_sel)?;
                // the next layer's weights (the next chunk's first after the last) on the aux stream behind the picks,
                // under this layer's experts
                if self.dq_side {
                    match mr.layers.get(l + 1) {
                        Some(nl) => self.dq_ahead(g, l + 1, nl)?,
                        None if more => self.dq_ahead(g, 0, &mr.layers[0])?,
                        None => {}
                    }
                }
                self.p(g, "routed experts")?;
                let tw = std::time::Instant::now();
                while !g.done(self.ev_sel)? {
                    self.pump(mr)?;
                    std::thread::yield_now();
                }
                self.stats.host_route_wait_s += tw.elapsed().as_secs_f64();
                if let Some((cnt, from)) = self.seed.as_mut() {
                    let ne = mr.c.n_experts;
                    let hs = self.hsel.as_slice::<u32>();
                    for r in from.saturating_sub(p0).min(n)..n {
                        for &e in &hs[r * kk..(r + 1) * kk] {
                            cnt[l * ne + e as usize] += 1.0;
                        }
                    }
                }
                self.experts(mr, l, n)?;
                mr.ablate_rows(l, super::ABL_FFN, self.out32.ptr, n, d)?;
                pend = self.hc_fuse && self.dump.is_none() && mr.layers.get(l + 1).is_some_and(|x| x.ple.is_none());
                if !pend {
                    self.hc_post(g, d, 0, n, self.out32.ptr, self.injf.ptr)?;
                }
                if let Some(dm) = self.dump.as_mut() {
                    dm.res.extend(g.download::<f32>(self.res.ptr, n * 4 * d)?);
                    dm.sel.extend(g.download::<i32>(self.sel.ptr, n * kk)?);
                    dm.wts.extend(g.download::<f32>(self.wts.ptr, n * kk)?);
                }
            }
        }
        m.pos += n;
        Ok(())
    }

    /// residual rows from row r
    fn res_rows(&self, d: usize, r: usize) -> u64 {
        self.res.ptr + (r * 4 * d * 4) as u64
    }

    /// The logits [n][vocab] of rows r0 .. r0 + n of the last chunk (the head run row by row, as `run` does for the
    /// last one). Call right after `run`.
    pub fn all_logits(&mut self, m: &mut QwenGpu, r0: usize, n: usize) -> Result<Vec<f32>> {
        ensure!(r0 + n <= self.last_n, "all_logits: rows {r0} + {n}, the last chunk had {}", self.last_n);
        let (d, hc, v) = (m.c.dim, m.c.hc, m.c.vocab);
        let mut out = Vec::with_capacity(n * v);
        for r in r0..r0 + n {
            m.g.dtod(m.res.ptr, self.res.ptr + (r * hc * d * 4) as u64, hc * d * 4)?;
            out.extend(m.head_res(self.zero.ptr)?);
        }
        Ok(out)
    }

    /// res rows s0 .. s0 + ns += 2 sigmoid(inj / 4) out (out and inj from their row 0)
    fn hc_post(&mut self, g: &Gpu, d: usize, s0: usize, ns: usize, out: u64, inj: u64) -> Result<()> {
        self.p(g, "hc: post")?;
        self.launch(g, "qwp_hc_post", ((d / 256) as u32, ns as u32, 1), 256, &[Arg::P(self.res_rows(d, s0)), Arg::P(out), Arg::P(inj), Arg::I(d as i32)])
    }

    /// hc mixer of rows s0 .. s0 + ns: res -> h32 (pass rows) / h16 (chunk rows), inject weights -> inj (pass rows);
    /// `post` = (out, inj) from their row 0: `hc_post` of those rows first, fused into the norm (qwp_post_norm)
    fn hc_mix(&mut self, m: &QwenGpu, w: &HcW, s0: usize, ns: usize, inj: u64, post: Option<(u64, u64)>) -> Result<()> {
        let (g, d, r) = (&m.g, m.c.dim, m.c.hc_rank);
        let b = carve(self.work.ptr, &Self::hc_sizes(m, ns));
        let (xn16, lo32, lo16, gate) = (b[0], b[1], b[2], b[3]);
        let res = self.res_rows(d, s0);
        if let Some((out, pinj)) = post {
            self.p(g, "hc: post + norm")?;
            self.launch(g, "qwp_post_norm", (ns as u32, 1, 1), 256, &[Arg::P(res), Arg::P(out), Arg::P(pinj), Arg::P(w.norm.ptr), Arg::P(xn16), Arg::P(self.rsc.ptr), Arg::I(d as i32), Arg::F(m.c.eps)])?;
        } else {
            self.p(g, "hc: norm")?;
            self.launch(g, "qwp_mix_norm", (ns as u32, 1, 1), 256, &[Arg::P(res), Arg::P(w.norm.ptr), Arg::P(xn16), Arg::P(self.rsc.ptr), Arg::I(d as i32), Arg::F(m.c.eps)])?;
        }
        self.gemm16(g, &w.down, 0, r, xn16, lo32, r, ns)?;
        self.p(g, "hc: norm")?;
        self.launch(g, "qwp_silu_f16", (((ns * r) as u32).div_ceil(256), 1, 1), 256, &[Arg::P(lo32), Arg::P(lo16), Arg::P((ns * r) as u64), Arg::F(0.25)])?;
        let winj = match &w.inject {
            Some(q) => q.bf16()?,
            None => 0,
        };
        let h16 = self.h16.ptr + (s0 * d * 2) as u64;
        // 4 tokens a block (QWP_MT)
        if self.mix16 {
            self.p(g, "dense gemm")?;
            let wu = self.cached(&w.up, 0, 2).context("prefill: the hc up matrix is not in the layer cache")?;
            if pf_fp16_dense() {
                g.gemm_f16h_c16(lo16, wu, gate, ns, w.up.cols, 4 * d, 4 * d)?;
            } else {
                g.gemm_f16h(lo16, wu, gate, ns, w.up.cols, 4 * d, 4 * d)?;
            }
            self.p(g, "hc: mix out")?;
            self.launch(g, "qwp_mix_out16", ((ns as u32).div_ceil(4), 1, 1), 256, &[Arg::P(xn16), Arg::P(gate), Arg::P(winj), Arg::P(self.h32.ptr), Arg::P(h16), Arg::P(inj), Arg::I(d as i32), Arg::I(ns as i32)])
        } else {
            self.gemm16(g, &w.up, 0, 4 * d, lo16, gate, 4 * d, ns)?;
            self.p(g, "hc: mix out")?;
            self.launch(g, "qwp_mix_out", ((ns as u32).div_ceil(4), 1, 1), 256, &[Arg::P(res), Arg::P(self.rsc.ptr), Arg::P(w.norm.ptr), Arg::P(gate), Arg::P(winj), Arg::P(self.h32.ptr), Arg::P(h16), Arg::P(inj), Arg::I(d as i32), Arg::I(ns as i32)])
        }
    }

    /// PLE of rows s0 .. (before the layer's attention-side mixer; embeddings in ple16): res += gated value +
    /// silu(conv), conv history advanced
    fn ple(&mut self, m: &QwenGpu, l: usize, w: &PleW, s0: usize, ns: usize) -> Result<()> {
        let (g, d) = (&m.g, m.c.dim);
        let b = carve(self.work.ptr, &Self::ple_sizes(m, ns));
        let (key, value, gr) = (b[0], b[1], b[2]);
        let res = self.res_rows(d, s0);
        self.gemm16(g, &w.key, 0, w.key.rows, self.ple16.ptr, key, w.key.rows, ns)?;
        self.gemm16(g, &w.value, 0, w.value.rows, self.ple16.ptr, value, w.value.rows, ns)?;
        m.ablate_rows(l, super::ABL_PLE, value, ns, w.value.rows)?;
        self.p(g, "ple")?;
        self.launch(g, "qwp_ple_a", (4, ns as u32, 1), 256, &[Arg::P(res), Arg::P(key), Arg::P(value), Arg::P(w.nk.ptr), Arg::P(w.nq.ptr), Arg::P(gr), Arg::I(d as i32), Arg::F(m.c.eps)])?;
        self.launch(g, "qwp_ple_b", ((4 * d / 256) as u32, (ns as u32).div_ceil(64), 1), 256, &[Arg::P(res), Arg::P(value), Arg::P(gr), Arg::P(w.nc.ptr), Arg::P(w.conv.ptr), Arg::P(w.st.ptr), Arg::I(ns as i32), Arg::I(d as i32)])?;
        self.launch(g, "qwp_ple_st", ((4 * d / 256) as u32, 1, 1), 256, &[Arg::P(value), Arg::P(gr), Arg::P(w.nc.ptr), Arg::P(w.st.ptr), Arg::I(ns as i32), Arg::I(d as i32)])
    }

    /// gated delta net layer, rows s0 ..: h -> mo; conv and recurrent states advanced by ns tokens
    fn gdn(&mut self, m: &QwenGpu, w: &GdnW, s0: usize, ns: usize) -> Result<()> {
        let c = &m.c;
        let g = &m.g;
        let (cd, di, nv) = (c.conv_dim(), c.d_inner, c.v_heads);
        let ld = cd + di;
        let b = carve(self.work.ptr, &Self::gdn_sizes(m, ns));
        let (qkvz, ab, y, o, o16, scr) = (b[0], b[1], b[2], b[3], b[4], b[5]);
        let h16 = self.h16.ptr + (s0 * c.dim * 2) as u64;
        self.gemm16(g, &w.qkvz, 0, ld, h16, qkvz, ld, ns)?;
        self.gemm32(g, &w.ab, 0, 2 * nv, self.h32.ptr, ab, 2 * nv, ns)?;
        self.p(g, "gdn")?;
        let hv32 = nv == 32;
        self.launch(g, if hv32 { "qw_gdn_conv_hv32" } else { "qw_gdn_conv" }, ((cd / 128) as u32, (ns as u32).div_ceil(16), 1), 128, &[Arg::P(qkvz), Arg::I(ld as i32), Arg::P(w.conv.ptr), Arg::P(w.conv_st.ptr), Arg::P(y), Arg::I(ns as i32), Arg::I(1), Arg::F(c.eps)])?;
        self.launch(g, if hv32 { "qw_gdn_chunk_prep_hv32" } else { "qw_gdn_chunk_prep" }, ((ns as u32).div_ceil(16), c.k_heads as u32, 1), 256, &[Arg::P(y), Arg::P(ab), Arg::P(ab + (nv * 4) as u64), Arg::I((2 * nv) as i32), Arg::P(w.dt.ptr), Arg::P(w.a.ptr), Arg::P(scr), Arg::I(ns as i32)])?;
        let gdn_tc = std::env::var("QW_PF_GDN_TC").is_ok_and(|v| v == "1");
        let nc16 = hv32 && g.arch >= 90 && !std::env::var("QW_GDN_CNC16").is_ok_and(|v| v == "0");
        if gdn_tc {
            self.launch(g, if hv32 { "qw_gdn_chunk_scan_tc_hv32" } else { "qw_gdn_chunk_scan_tc" }, (nv as u32, (c.d_state / 16) as u32, 1), 128, &[Arg::P(y), Arg::P(scr), Arg::P(w.s.ptr), Arg::P(o), Arg::I(ns as i32)])?;
        } else if nc16 {
            self.launch(g, "qw_gdn_chunk_scan_hv32_nc16", (nv as u32, (c.d_state / 16) as u32, 1), 32, &[Arg::P(y), Arg::P(scr), Arg::P(w.s.ptr), Arg::P(o), Arg::I(ns as i32)])?;
        } else {
            self.launch(g, if hv32 { "qw_gdn_chunk_scan_hv32" } else { "qw_gdn_chunk_scan" }, (nv as u32, (c.d_state / 32) as u32, 1), 64, &[Arg::P(y), Arg::P(scr), Arg::P(w.s.ptr), Arg::P(o), Arg::I(ns as i32)])?;
        }
        if self.pf_f16_fuse {
            self.launch(g, if hv32 { "qw_gdn_out_norm_f16_hv32" } else { "qw_gdn_out_norm_f16" }, (((ns * nv) as u32).div_ceil(8), 1, 1), 256, &[Arg::P(o), Arg::P(qkvz + (cd * 4) as u64), Arg::I(ld as i32), Arg::P(w.norm.ptr), Arg::P(o16), Arg::I(di as i32), Arg::I(ns as i32), Arg::F(c.eps)])?;
        } else {
            self.launch(g, if hv32 { "qw_gdn_out_norm_hv32" } else { "qw_gdn_out_norm" }, (((ns * nv) as u32).div_ceil(8), 1, 1), 256, &[Arg::P(o), Arg::P(qkvz + (cd * 4) as u64), Arg::I(ld as i32), Arg::P(w.norm.ptr), Arg::P(o), Arg::I(di as i32), Arg::I(ns as i32), Arg::F(c.eps)])?;
            self.launch(g, "qwp_f32_f16", ((di as u32).div_ceil(256), ns as u32, 1), 256, &[Arg::P(o), Arg::I(di as i32), Arg::P(o16), Arg::I(di as i32), Arg::I(di as i32)])?;
        }
        self.gemm16(g, &w.out, 0, c.dim, o16, self.mo.ptr, c.dim, ns)
    }

    /// full attention + QSA for rows s0 .. at positions p0 ..: K / V / indexer caches written, h -> mo
    fn attn(&mut self, m: &QwenGpu, w: &AttnW, s0: usize, n: usize, p0: usize) -> Result<()> {
        let c = &m.c;
        let g = &m.g;
        let (hd, kvd, iqd, kd) = (c.n_head * c.head_dim, c.n_kv * c.head_dim, c.idx_heads * c.idx_dim, c.idx_dim);
        let qsa = c.qsa_width(4);
        let (cap, capb) = (m.max_ctx, m.max_ctx / 4);
        let b = carve(self.work.ptr, &Self::attn_sizes(m, n));
        let (qf, kr, vr, iq, ik, q, gate, iqo, idx, nsel, att, att16) = (b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8], b[9], b[10], b[11]);
        let (ucell, umask, ucnt) = (b[12], b[13], b[14]);
        let h16 = self.h16.ptr + (s0 * c.dim * 2) as u64;
        self.gemm16(g, &w.qkv, 0, 2 * hd, h16, qf, 2 * hd, n)?;
        self.gemm16(g, &w.qkv, 2 * hd, kvd, h16, kr, kvd, n)?;
        self.gemm16(g, &w.qkv, 2 * hd + kvd, kvd, h16, vr, kvd, n)?;
        self.gemm32(g, &w.idx, 0, iqd, self.h32.ptr, iq, iqd, n)?;
        self.gemm32(g, &w.idx, iqd, kd, self.h32.ptr, ik, kd, n)?;
        self.p(g, "attention")?;
        let (ks, vs) = (w.ks.as_ref().map_or(0, |b| b.ptr), w.vs.as_ref().map_or(0, |b| b.ptr));
        let (ti, pi) = (Arg::I(n as i32), Arg::I(p0 as i32));
        let hq16 = c.n_head == 16;
        self.launch(
            g,
            if hq16 { "qwen_qkv_prep_hq16" } else { "qwen_qkv_prep" },
            ((c.n_head + 2 * c.n_kv) as u32, n as u32, 1),
            256,
            &[Arg::P(qf), Arg::P(kr), Arg::P(vr), Arg::P(w.qn.ptr), Arg::P(w.kn.ptr), ti, pi, Arg::P(q), Arg::P(gate), Arg::P(w.kc.ptr), Arg::P(w.vc.ptr), Arg::I(cap as i32), Arg::P(ks), Arg::P(vs), Arg::P(0), Arg::P(m.mtab_ptr())],
        )?;
        let (b0, b1) = (p0 / 4, (p0 + n) / 4);
        if b1 > b0 {
            // [QW-S33] Pool completed blocks from kraw_ring (< p0) + ik (>= p0) BEFORE updating kraw_ring with trailing open rows
            self.launch(g, "qwen_idx_pool_pf_ring", ((b1 - b0) as u32, 1, 1), 128, &[Arg::P(w.kraw.ptr), Arg::P(ik), pi, Arg::P(w.ikn.ptr), Arg::I(b0 as i32), Arg::P(w.kblk.ptr), Arg::I(capb as i32), Arg::P(m.mtab_ptr())])?;
        }
        self.launch(g, "qwen_idx_prep_pf_ring", ((c.idx_heads + 1) as u32, n as u32, 1), 128, &[Arg::P(iq), Arg::P(ik), Arg::P(w.iqn.ptr), ti, pi, Arg::P(iqo), Arg::P(w.kraw.ptr), Arg::P(m.mtab_ptr())])?;
        // score + select in passes of s rows of lds blocks (each token reads its own row only)
        let lds = ((p0 + n) / 4).max(1);
        let s = (self.score.bytes / (lds * 4)).min(n).max(1);
        let qstats = self.qsa_check || (self.prof.is_some() && std::env::var("QW_PREFILL_USTATS").is_ok_and(|v| v == "1"));
        let tp = self.qsa_tp && p0 + n > qsa;
        if tp {
            self.p(g, "attention: score")?;
            let nbk = (p0 + n) / 4;
            self.launch(g, "qwen_idx_kprep", (nbk.div_ceil(32) as u32, 1, 1), 256, &[Arg::P(w.kblk.ptr), Arg::I(capb as i32), Arg::I(nbk as i32), Arg::P(self.kbm.ptr), Arg::P(self.kbh.ptr), Arg::P(self.kn.ptr), Arg::P(self.kmx.ptr)])?;
            if qstats {
                g.memset(self.qstat.ptr, 32)?;
            }
        }
        for s0 in (0..n).step_by(s) {
            let ns = s.min(n - s0);
            let pos = p0 + s0;
            let nb = (pos + ns) / 4;
            let (idx_p, nsel_p) = (idx + (s0 * qsa * 4) as u64, nsel + (s0 * 4) as u64);
            if tp {
                self.p(g, "attention: score")?;
                if pos + ns > qsa {
                    self.launch(
                        g,
                        "qwen_idx_score_h",
                        ((ns as u32).div_ceil(32), (nb as u32).div_ceil(256), 1),
                        256,
                        &[Arg::P(iqo + (s0 * iqd * 4) as u64), Arg::P(self.kbh.ptr), Arg::I(ns as i32), Arg::I(pos as i32), Arg::P(self.score.ptr), Arg::I(lds as i32)],
                    )?;
                }
                self.p(g, "attention: select")?;
                let st = if qstats { self.qstat.ptr } else { 0 };
                self.launch_smem(
                    g,
                    self.sel_k[1],
                    (ns as u32, 1, 1),
                    1024,
                    self.sel_smem,
                    &[
                        Arg::P(self.score.ptr),
                        Arg::I(lds as i32),
                        Arg::I(pos as i32),
                        Arg::P(idx_p),
                        Arg::P(nsel_p),
                        Arg::P(iqo + (s0 * iqd * 4) as u64),
                        Arg::P(self.kbm.ptr),
                        Arg::P(self.kn.ptr),
                        Arg::P(self.kmx.ptr),
                        Arg::I(((p0 + n) / 4).div_ceil(32) as i32),
                        Arg::P(st),
                    ],
                )?;
                if !self.qsa_check {
                    continue;
                }
            }
            if nb > 0 {
                self.p(g, "attention: score")?;
                self.launch(
                    g,
                    "qwen_idx_score8x2",
                    ((nb as u32).div_ceil(512), (ns as u32).div_ceil(8), 1),
                    256,
                    &[Arg::P(iqo + (s0 * iqd * 4) as u64), Arg::P(w.kblk.ptr), Arg::I(capb as i32), Arg::I(ns as i32), Arg::I(pos as i32), Arg::P(self.score.ptr), Arg::I(lds as i32), Arg::I(0)],
                )?;
            }
            self.p(g, "attention: select")?;
            if !tp {
                self.launch_smem(g, self.sel_k[0], (ns as u32, 1, 1), 1024, self.sel_smem, &[Arg::P(self.score.ptr), Arg::I(lds as i32), Arg::I(pos as i32), Arg::P(idx_p), Arg::P(nsel_p), Arg::P(0), Arg::P(0), Arg::P(0)])?;
                continue;
            }
            // QW_PREFILL_QSA_CHECK: the exact path's selection of QSA_CHK rows at a time against the two-pass one
            let (ci, cn) = (self.qchk.ptr, self.qchk.ptr + (QSA_CHK * qsa * 4) as u64);
            for j in (0..ns).step_by(QSA_CHK) {
                let nj = QSA_CHK.min(ns - j);
                self.launch_smem(g, self.sel_k[0], (nj as u32, 1, 1), 1024, self.sel_smem, &[Arg::P(self.score.ptr + (j * lds * 4) as u64), Arg::I(lds as i32), Arg::I((pos + j) as i32), Arg::P(ci), Arg::P(cn), Arg::P(0), Arg::P(0), Arg::P(0)])?;
                self.launch(g, "qwen_idx_cmp", (nj as u32, 1, 1), 256, &[Arg::P(idx_p + (j * qsa * 4) as u64), Arg::P(nsel_p + (j * 4) as u64), Arg::P(ci), Arg::P(cn), Arg::P(self.qstat.ptr + 24)])?;
            }
        }
        if tp && qstats {
            let q = g.download::<u64>(self.qstat.ptr, 4)?;
            for i in 0..4 {
                self.stats.qsa[i] += q[i];
            }
        }
        if self.attn_gt > 0 {
            // the union of each group's cells, then a CTA per (group, kv head)
            let gt = self.attn_gt;
            let ng = n.div_ceil(gt) as u32;
            let nw = (p0 + n).div_ceil(32);
            self.p(g, "attention: union")?;
            self.launch_smem(g, "qwen_attn_union", (ng, 1, 1), 1024, (6 * nw) as u32, &[Arg::P(idx), Arg::P(nsel), Arg::I(n as i32), Arg::I(nw as i32), Arg::P(ucell), Arg::P(umask), Arg::P(ucnt), Arg::I(gt as i32)])?;
            self.p(g, "attention: core")?;
            let kname = match (ks != 0, gt, self.pf_f16_fuse, hq16) {
                (true, 8, false, false) => "qwen_attn_grp8",
                (false, 8, false, false) => "qwen_attn_grp16",
                (true, _, false, false) => "qwen_attn_grp8_4",
                (false, _, false, false) => "qwen_attn_grp16_4",
                (true, 8, true, false) => "qwen_attn_grp8_f16",
                (false, 8, true, false) => "qwen_attn_grp16_f16",
                (true, _, true, false) => "qwen_attn_grp8_4_f16",
                (false, _, true, false) => "qwen_attn_grp16_4_f16",
                (true, 8, false, true) => "qwen_attn_grp8_hq16",
                (false, 8, false, true) => "qwen_attn_grp16_hq16",
                (true, _, false, true) => "qwen_attn_grp8_4_hq16",
                (false, _, false, true) => "qwen_attn_grp16_4_hq16",
                (true, 8, true, true) => "qwen_attn_grp8_f16_hq16",
                (false, 8, true, true) => "qwen_attn_grp16_f16_hq16",
                (true, _, true, true) => "qwen_attn_grp8_4_f16_hq16",
                (false, _, true, true) => "qwen_attn_grp16_4_f16_hq16",
            };
            let out_ptr = if self.pf_f16_fuse { att16 } else { att };
            self.launch_smem(
                g,
                kname,
                (ng, c.n_kv as u32, 1),
                256,
                qg_smem(gt, c.n_head / c.n_kv) as u32,
                &[Arg::P(q), Arg::P(w.kc.ptr), Arg::P(w.vc.ptr), Arg::I(cap as i32), Arg::P(ucell), Arg::P(umask), Arg::P(ucnt), Arg::I(n as i32), Arg::P(gate), Arg::P(out_ptr), Arg::P(ks), Arg::P(vs)],
            )?;
            if self.prof.is_some() && std::env::var("QW_PREFILL_USTATS").is_ok_and(|v| v == "1") {
                // union size statistics (a sync per attention layer: profiling runs with QW_PREFILL_USTATS=1 only)
                self.stats.union_cells += gt as u64 * g.download::<i32>(ucnt, ng as usize)?.iter().map(|&x| x as u64).sum::<u64>();
                self.stats.token_cells += g.download::<i32>(nsel, n)?.iter().map(|&x| x as u64).sum::<u64>();
            }
        } else {
            self.p(g, "attention: core")?;
            self.launch(
                g,
                if hq16 { "qwen_attn_hq16" } else { "qwen_attn" },
                (1, c.n_kv as u32, n as u32),
                256,
                &[Arg::P(q), Arg::P(w.kc.ptr), Arg::P(w.vc.ptr), Arg::I(cap as i32), Arg::P(idx), Arg::P(nsel), Arg::P(gate), Arg::P(att), Arg::P(m.part.ptr), Arg::P(m.ml.ptr), Arg::P(ks), Arg::P(vs)],
            )?;
        }
        if !(self.attn_gt > 0 && self.pf_f16_fuse) {
            self.launch(g, "qwp_f32_f16", ((hd as u32).div_ceil(256), n as u32, 1), 256, &[Arg::P(att), Arg::I(hd as i32), Arg::P(att16), Arg::I(hd as i32), Arg::I(hd as i32)])?;
        }
        self.gemm16(g, &w.o, 0, c.dim, att16, self.mo.ptr, c.dim, n)
    }

    /// router and shared expert of rows s0 ..: logits -> rl, picks -> sel / wts, out32 = shared out * its gate
    fn ffn_pass(&mut self, m: &QwenGpu, w: &FfnW, s0: usize, ns: usize) -> Result<()> {
        let c = &m.c;
        let g = &m.g;
        let (d, si, kk, ne) = (c.dim, c.sh_inter, c.n_used, c.n_experts);
        let ldr = ne + 1;
        let rl = self.rl.ptr + (s0 * ldr * 4) as u64;
        let b = carve(self.work.ptr, &Self::shared_sizes(m, ns));
        let (sgu, sh16) = (b[0], b[1]);
        self.gemm32(g, &w.router, 0, ldr, self.h32.ptr, rl, ldr, ns)?;
        self.p(g, "router + shared")?;
        self.launch(g, "qw_route", (ns as u32, 1, 1), ne as u32, &[Arg::P(rl), Arg::I(ne as i32), Arg::I(kk as i32), Arg::P(self.sel.ptr + (s0 * kk * 4) as u64), Arg::P(self.wts.ptr + (s0 * kk * 4) as u64), Arg::I(ldr as i32)])?;
        g.record(self.ev_route, false)?;
        let out = self.out32.ptr + (s0 * d * 4) as u64;
        self.gemm16(g, &w.sh_gu, 0, 2 * si, self.h16.ptr + (s0 * d * 2) as u64, sgu, 2 * si, ns)?;
        self.p(g, "router + shared")?;
        self.launch(g, "qwp_swiglu16", ((si as u32).div_ceil(256), ns as u32, 1), 256, &[Arg::P(sgu), Arg::I((2 * si) as i32), Arg::I(si as i32), Arg::P(sh16)])?;
        self.gemm16(g, &w.sh_down, 0, d, sh16, out, d, ns)?;
        self.p(g, "router + shared")?;
        self.launch(g, "qwp_sh_gate", ((d / 256) as u32, ns as u32, 1), 256, &[Arg::P(out), Arg::P(rl + (ne * 4) as u64), Arg::I(ldr as i32), Arg::I(d as i32)])
    }

    /// Start the chunk's expert stream: with `prefetch` every non-resident expert of every layer in order (DMA starts
    /// now, as far as the ring reaches), else nothing until a layer is routed.
    fn stream_begin(&mut self, m: &QwenGpu, n: usize) -> Result<()> {
        ensure!(self.dma == self.q.len() && self.used == self.q.len(), "prefill: expert stream of the last chunk not drained");
        self.stream_reset();
        self.prefetch = n >= self.prefetch_min;
        // QP-01: uncap speculative PCIe streaming to full ring capacity for chunks >= 2048 (nearly all 512 experts hit);
        // QW_PREFILL_AHEAD=32 restores the old LINK_AHEAD=32 cap.
        self.link_ahead = std::env::var("QW_PREFILL_AHEAD")
            .ok()
            .and_then(|v| v.parse::<u32>().ok())
            .unwrap_or(if n >= 2048 { self.ns as u32 } else { LINK_AHEAD });
        if self.prefetch {
            for l in 0..self.nonres.len() {
                self.qbase[l] = self.q.len();
                let nr = &self.nonres[l];
                self.q.extend(nr.iter().map(|&e| (l as u32, e)));
            }
            *self.qbase.last_mut().unwrap() = self.q.len();
            self.pump(m)?;
        }
        Ok(())
    }

    fn stream_reset(&mut self) {
        self.q.clear();
        self.qslot.clear();
        (self.decided, self.dma, self.used) = (0, 0, 0);
        (self.ncopy, self.nissued, self.nrel, self.nland) = (0, 0, 0, 0);
        self.layer_routed.fill(false);
    }

    /// Decide queue items up to `upto` whose layers are routed: a copy when a token picked the expert, else SKIP.
    fn decide(&mut self, upto: usize) {
        let ne = self.ne;
        while self.decided < upto.min(self.q.len()) {
            let (l, e) = (self.q[self.decided].0 as usize, self.q[self.decided].1 as usize);
            if !self.layer_routed[l] {
                break;
            }
            self.qslot.push(if self.routed[l * ne + e] {
                self.ncopy += 1;
                self.ncopy - 1
            } else {
                SKIP
            });
            self.decided += 1;
        }
    }

    /// Enqueue the DMA of queued experts on the side stream while the ring has a slot free of unreleased copies;
    /// items of a layer not routed yet are copied speculatively, at most LINK_AHEAD of them in flight (so that the
    /// layer's routing, when it lands, drops the experts no token picked before they are copied).
    fn pump(&mut self, m: &QwenGpu) -> Result<()> {
        let g = &m.g;
        let hy = m.hyb.as_ref().context("prefill: no hybrid experts")?;
        while self.dma < self.q.len() {
            let i = self.dma;
            let (l, e) = (self.q[i].0 as usize, self.q[i].1 as usize);
            if i == self.decided {
                self.decide(i + 1);
                if i == self.decided {
                    // speculative: when link_ahead < ns, throttle in-flight copies via ev_ready so routing can skip unpicked experts;
                    // when link_ahead >= ns, fill up to ring capacity directly (bounded by nrel + ns).
                    if self.link_ahead < self.ns as u32 {
                        while self.nland < self.nissued && g.done(self.ev_ready[self.nland as usize % self.ns])? {
                            self.nland += 1;
                        }
                        if self.nissued - self.nland >= self.link_ahead {
                            break;
                        }
                    }
                    if self.ncopy >= self.nrel + self.ns as u32 {
                        break;
                    }
                    self.qslot.push(self.ncopy);
                    self.ncopy += 1;
                    self.decided += 1;
                }
            }
            let k = self.qslot[i];
            if k == SKIP {
                self.dma += 1;
                self.stats.experts_skipped += 1;
                continue;
            }
            if k >= self.nrel + self.ns as u32 {
                break;
            }
            let s = k as usize % self.ns;
            let roles = &hy.cpu_roles[l];
            let (gsz, usz) = (roles[0].stride.next_multiple_of(ALIGN), roles[1].stride.next_multiple_of(ALIGN));
            // the slot's previous copy released by the main stream
            g.wait(self.ev_free[s], true)?;
            let t0 = self.prof_side_event(g)?;
            let base = self.ring.ptr + (s * self.slot) as u64;
            for (r, o) in [(0usize, 0usize), (1, gsz), (2, gsz + usz)] {
                g.htod_side(base + o as u64, roles[r].slice(e))?;
            }
            let t1 = self.prof_side_event(g)?;
            if let (Some(a), Some(b), Some(p)) = (t0, t1, self.prof.as_mut()) {
                p.dma.push((a, b));
            }
            g.record(self.ev_ready[s], true)?;
            self.stats.experts_streamed += 1;
            self.stats.streamed_bytes += (roles[0].stride + roles[1].stride + roles[2].stride) as u64;
            self.nissued = k + 1;
            self.dma += 1;
        }
        Ok(())
    }

    /// The main stream is done with queue items [used, upto) (decided): their copies' slots go back to the stream.
    fn release(&mut self, m: &QwenGpu, upto: usize) -> Result<()> {
        for i in self.used..upto {
            let k = self.qslot[i];
            if k != SKIP {
                m.g.record(self.ev_free[k as usize % self.ns], false)?;
                self.nrel += 1;
            }
        }
        self.used = self.used.max(upto);
        self.pump(m)
    }

    /// The routed experts of layer l over the chunk's n rows (picks in hsel, inputs h16) on int8 tensor cores
    /// (qwen_moe_i8.cuh): the inputs quantized per 32 values once; the picks sorted by expert (resident experts first,
    /// then the streamed ones, ascending ids) into tiles of up to 64 rows; per batch of up to EB experts (a streamed
    /// one, within one ring's reach of the oldest unreleased item, and a resident one in turn) gate|up with SwiGLU times
    /// the route weight (H to int8 per 32 features) and down into per-pick f16 rows; then out32 += each token's picks
    /// summed in pick order (deterministic).
    fn experts(&mut self, m: &QwenGpu, l: usize, n: usize) -> Result<()> {
        let mut exp = if self.pf_host_opt { std::mem::take(&mut self.exp) } else { ExpScratch::new(m.c.n_experts) };
        let res = self.experts_inner(m, l, n, &mut exp);
        if self.pf_host_opt {
            self.exp = exp;
        }
        res
    }

    fn experts_inner(&mut self, m: &QwenGpu, l: usize, n: usize, exp: &mut ExpScratch) -> Result<()> {
        let c = &m.c;
        let g = &m.g;
        let (d, inter, kk, ne) = (c.dim, c.inter, c.n_used, c.n_experts);
        let hy = m.hyb.as_ref().context("prefill: no hybrid experts")?;
        let p = n * kk;
        self.p(g, "routed experts")?;
        let nblk = n * d / 64;
        let (xq2, hq2) = (self.xq2.as_ref().map_or(0, |b| b.ptr), self.hq2.as_ref().map_or(0, |b| b.ptr));
        let gu_ty = hy.cpu_roles[l][0].ty;
        let is_exl3 = crate::t16::mul1(gu_ty);
        // [qwen4-35b] QW_PF_M1G: the layer's EXL3 experts as grouped products (qwen_m1g.cuh), for even K2 (gate / up
        // and down K bits a weight)
        let m1g_k = (crate::t16::k2(gu_ty).unwrap_or(0) / 2, crate::t16::k2(hy.cpu_roles[l][2].ty).unwrap_or(0) / 2);
        let m1g = self.m1g && is_exl3 && crate::t16::mul1(hy.cpu_roles[l][2].ty) && [gu_ty, hy.cpu_roles[l][2].ty].iter().all(|&t| crate::t16::k2(t).is_some_and(|k| k % 2 == 0 && (4..=12).contains(&k)));
        if !is_exl3 {
            if self.aq.0 == 0 && matches!(gu_ty, crate::gguf::GType::Q4K | crate::gguf::GType::Q5K) {
                self.launch(g, "qwp_i8_quant_sum", ((nblk as u32).div_ceil(8), 1, 1), 256, &[Arg::P(self.h16.ptr), Arg::P(nblk as u64), Arg::P(self.xq.ptr)])?;
            } else {
                self.launch(g, "qwp_i8_quant", ((nblk as u32).div_ceil(8), 1, 1), 256, &[Arg::P(self.h16.ptr), Arg::P(nblk as u64), Arg::P(self.xq.ptr), Arg::I(self.aq.0 as i32), Arg::P(xq2)])?;
            }
        }
        // counting sort of the picks by expert: resident experts first, then the streamed ones (ascending ids)
        let host_opt = self.pf_host_opt;
        let legacy_sel: Option<(Vec<u32>, Vec<f32>)> = if host_opt {
            None
        } else {
            let hs = self.hsel.as_slice::<u32>();
            Some((hs[..p].to_vec(), hs[self.chunk * kk..self.chunk * kk + p].iter().map(|&x| f32::from_bits(x)).collect()))
        };
        exp.cnt.resize(ne, 0);
        exp.cnt.fill(0);
        {
            let sel = match legacy_sel.as_ref() {
                Some((s, _)) => s.as_slice(),
                None => &self.hsel.as_slice::<u32>()[..p],
            };
            for &e in sel {
                ensure!((e as usize) < ne, "layer {l}: expert id {e} out of range");
                exp.cnt[e as usize] += 1;
            }
        }
        // the layer is routed: its queued experts nobody picked are skipped from here on
        for e in 0..ne {
            self.routed[l * ne + e] = exp.cnt[e] > 0;
        }
        self.layer_routed[l] = true;
        {
            let is_lent = |e: usize| !self.lent.is_empty() && self.lent[l * ne + e];
            let slot_of = |e: usize| hy.store.as_ref().filter(|_| !is_lent(e)).and_then(|s| s.slot_ptrs(l, e));
            exp.order.clear();
            exp.streamed.clear();
            for e in 0..ne {
                if exp.cnt[e] > 0 {
                    if slot_of(e).is_some() {
                        exp.order.push(e);
                    } else {
                        exp.streamed.push(e);
                    }
                }
            }
        }
        let nres = exp.order.len();
        // the CPU share: the streamed experts with the fewest rows (the CPU's cost per expert is mostly its weights
        // from RAM, read once per entry of MAX_TOKENS rows; the GPU's the same bytes over PCIe), last in the order (their
        // rows of dm one block, zeroed); as many as keep the CPU's estimated time under the GPU's streaming of the rest
        // (QW_PREFILL_CPU_US per entry, QW_PREFILL_GPU_US per expert), at most cpu_frac of them
        exp.on_cpu.clear();
        if self.cpu_share_on(m, l) {
            let cap = (exp.streamed.len() as f32 * self.cpu_frac).round() as usize;
            exp.by_rows.clear();
            exp.by_rows.extend_from_slice(&exp.streamed);
            exp.by_rows.sort_by_key(|&e| (exp.cnt[e], e));
            let (mut cpu_us, ns) = (0.0f32, exp.by_rows.len());
            let per_entry = self.cpu_us * (1.0 + 0.6 * (n as f32 / 2048.0).min(1.0));
            let mut k = 0;
            while k < cap {
                let c = cpu_us + per_entry * exp.cnt[exp.by_rows[k]].div_ceil(crate::cpu::moe::MAX_TOKENS) as f32;
                if c > self.gpu_us * (ns - k - 1) as f32 {
                    break;
                }
                cpu_us = c;
                k += 1;
            }
            exp.on_cpu.extend_from_slice(&exp.by_rows[..k]);
            exp.on_cpu.sort_unstable();
            if host_opt && ne <= 512 {
                let mut is_cpu = [false; 512];
                for &e in &exp.on_cpu {
                    is_cpu[e] = true;
                }
                exp.streamed.retain(|&e| !is_cpu[e]);
            } else {
                exp.streamed.retain(|e| exp.on_cpu.binary_search(e).is_err());
            }
        }
        exp.order.extend_from_slice(&exp.streamed);
        let ngpu = exp.order.len();
        exp.order.extend_from_slice(&exp.on_cpu);
        // queue items of the streamed ones: the layer's slice of the prefetch queue, else queued (and started) now
        exp.qi.clear();
        if self.prefetch {
            self.decide(self.qbase[l + 1]);
            let nr = &self.nonres[l];
            for &e in &exp.order[nres..ngpu] {
                exp.qi.push(self.qbase[l] + nr.binary_search(&(e as u32)).expect("a streamed expert outside the prefetch queue"));
            }
        } else {
            let q0 = self.q.len();
            self.q.extend(exp.order[nres..ngpu].iter().map(|&e| (l as u32, e as u32)));
            self.decide(self.q.len());
            self.pump(m)?;
            exp.qi.extend(q0..self.q.len());
        }
        ensure!(exp.qi.iter().all(|&q| q < self.decided && self.qslot[q] != SKIP), "layer {l}: a picked expert's copy undecided or skipped");
        let qend = if self.prefetch { self.qbase[l + 1] } else { self.q.len() };
        exp.off.resize(ne, 0);
        exp.off.fill(0);
        let mut acc = 0;
        for &e in &exp.order {
            exp.off[e] = acc;
            acc += exp.cnt[e];
        }
        // 256-byte aligned sub-ranges packed contiguously inside both `hup` and `up_dev`
        let (_, nt_i8, ww_i8, _) = I8_CFGS[self.i8cfg];
        let (tr, wr) = (if m1g { M1G_BM } else { (nt_i8 / 32) as usize / ww_i8 * 16 }, 64 * ww_i8);
        let off_rows = 0usize;
        let off_wrow = (off_rows + p * 4).next_multiple_of(ALIGN);
        let off_pos = (off_wrow + p * 4).next_multiple_of(ALIGN);
        let off_desc = (off_pos + p * 4).next_multiple_of(ALIGN);
        let off_tiles = (off_desc + ngpu * 32).next_multiple_of(ALIGN);
        let rows_ptr = self.up_dev.ptr + off_rows as u64;
        let wrow_ptr = self.up_dev.ptr + off_wrow as u64;
        let pos_ptr = self.up_dev.ptr + off_pos as u64;
        let desc_ptr = self.up_dev.ptr + off_desc as u64;
        let tiles_ptr = self.up_dev.ptr + off_tiles as u64;
        let roles = &hy.cpu_roles[l];
        let (gsz, usz) = (roles[0].stride.next_multiple_of(ALIGN), roles[1].stride.next_multiple_of(ALIGN));
        let cpu_row0 = exp.on_cpu.first().map_or(p, |&e| exp.off[e]);
        {
            let ck = self.chunk * kk;
            let hs = self.hsel.as_slice::<u32>();
            let hu_bytes = self.hup.as_mut_slice::<u8>();
            let base_ptr = hu_bytes.as_mut_ptr();
            let max_tiles = (hu_bytes.len() - off_tiles) / 16;
            let rows = unsafe { std::slice::from_raw_parts_mut(base_ptr.add(off_rows) as *mut u32, p) };
            let wrow = unsafe { std::slice::from_raw_parts_mut(base_ptr.add(off_wrow) as *mut u32, p) };
            let pos = unsafe { std::slice::from_raw_parts_mut(base_ptr.add(off_pos) as *mut u32, p) };
            let ds = unsafe { std::slice::from_raw_parts_mut(base_ptr.add(off_desc) as *mut Desc, ngpu) };
            let tl = unsafe { std::slice::from_raw_parts_mut(base_ptr.add(off_tiles) as *mut [i32; 4], max_tiles) };
            // tiles of up to tr rows of one expert, written straight into pinned hup: tile_at[i] = first of order[i]
            exp.tile_at.clear();
            let mut ntiles = 0usize;
            for (i, &e) in exp.order[..ngpu].iter().enumerate() {
                exp.tile_at.push(ntiles);
                for r in (0..exp.cnt[e]).step_by(tr) {
                    tl[ntiles] = [i as i32, (exp.off[e] + r) as i32, (exp.cnt[e] - r).min(tr) as i32, 0];
                    ntiles += 1;
                }
            }
            exp.tile_at.push(ntiles);
            exp.fill.resize(ne, 0);
            exp.fill.copy_from_slice(&exp.off);
            let moe_opt = self.moe_i8_opt;
            if let Some((sel, wsel)) = legacy_sel.as_ref() {
                for (i, &e) in sel.iter().enumerate() {
                    let e = e as usize;
                    let dst = exp.fill[e];
                    rows[dst] = (i / kk) as u32;
                    wrow[dst] = wsel[i].to_bits();
                    pos[i] = if moe_opt && dst >= cpu_row0 { u32::MAX } else { dst as u32 };
                    exp.fill[e] = dst + 1;
                }
            } else {
                let (hsel, hwt) = (&hs[..p], &hs[ck..ck + p]);
                for i in 0..p {
                    let e = hsel[i] as usize;
                    let dst = exp.fill[e];
                    rows[dst] = (i / kk) as u32;
                    wrow[dst] = hwt[i];
                    pos[i] = if moe_opt && dst >= cpu_row0 { u32::MAX } else { dst as u32 };
                    exp.fill[e] = dst + 1;
                }
            }
            for (i, &e) in exp.order[..ngpu].iter().enumerate() {
                let is_lent = !self.lent.is_empty() && self.lent[l * ne + e];
                ds[i] = match hy.store.as_ref().filter(|_| !is_lent).and_then(|s| s.slot_ptrs(l, e)) {
                    Some((gp, up, dp, gt, dt)) => desc(gp, up, dp, gt, dt),
                    None => {
                        let base = self.ring.ptr + ((self.qslot[exp.qi[i - nres]] as usize % self.ns) * self.slot) as u64;
                        desc(base, base + gsz as u64, base + (gsz + usz) as u64, roles[0].ty as u32 as i32, roles[2].ty as u32 as i32)
                    }
                };
            }
            let total_bytes = off_tiles + ntiles * 16;
            debug_assert!(total_bytes <= self.up_dev.bytes);
            if host_opt {
                g.htod(self.up_dev.ptr, &hu_bytes[..total_bytes])?;
            } else {
                g.htod(rows_ptr, rows)?;
                g.htod(wrow_ptr, wrow)?;
                g.htod(pos_ptr, pos)?;
                g.htod(desc_ptr, ds)?;
                g.htod(tiles_ptr, &tl[..ntiles])?;
            }
        }
        self.stats.experts_resident += nres as u64;
        let (gt, dt) = (roles[0].ty as u32, roles[2].ty as u32);
        // batches of up to EB experts, a streamed one (its copies within one ring's reach of the oldest unreleased one)
        // and a resident one in turn
        let (mut ir, mut is, mut turn) = (0, nres, true);
        while ir < nres || is < ngpu {
            let streamed = is < ngpu && (turn || ir >= nres);
            turn = !turn;
            let (i0, i1) = if streamed {
                // items before the batch (no token picked them) go back first
                self.release(m, exp.qi[is - nres])?;
                let mut i1 = is + 1;
                while i1 < ngpu && i1 - is < EB && self.qslot[exp.qi[i1 - nres]] < self.nrel + self.ns as u32 {
                    i1 += 1;
                }
                self.p(g, "routed experts (streamed)")?;
                self.pump(m)?;
                for &q in &exp.qi[is - nres..i1 - nres] {
                    ensure!(q < self.dma, "layer {l}: a picked expert's copy not issued");
                    g.wait(self.ev_ready[self.qslot[q] as usize % self.ns], false)?;
                }
                let r = (is, i1);
                is = i1;
                r
            } else {
                self.p(g, "routed experts (resident)")?;
                // the grouped EXL3 products take the layer's resident experts at once (one launch fills the GPU)
                let r = (ir, if m1g { nres } else { (ir + EB).min(nres) });
                ir = r.1;
                r
            };
            if m1g {
                // sub-batches of whole experts whose pick rows fit dm as f32 rows (an expert has at most a pass's rows,
                // dm holds two passes' picks as f32): gate / up, down, then each token's rows of the sub-batch into out32
                let tbd = crate::t16::trellis_bytes(2 * m1g_k.1, inter, d) as u64;
                let (kgu, kdn) = (M1G_GU[m1g_k.0 - 2], M1G_DOWN[m1g_k.1 - 2]);
                let cap = self.dm.bytes / (d * 4);
                let mut a = i0;
                while a < i1 {
                    let (mut b, mut nrow) = (a, 0usize);
                    while b < i1 && nrow + exp.cnt[exp.order[b]] <= cap {
                        nrow += exp.cnt[exp.order[b]];
                        b += 1;
                    }
                    ensure!(b > a, "layer {l}: an expert's {} rows past the grouped products' {cap}", exp.cnt[exp.order[a]]);
                    let (t0, nt) = (exp.tile_at[a], (exp.tile_at[b] - exp.tile_at[a]) as u32);
                    let b0 = exp.off[exp.order[a]];
                    let tp = Arg::P(tiles_ptr + (t0 * 16) as u64);
                    self.launch_smem(g, kgu, ((inter / 128) as u32, nt, 1), 256, M1G_GU_SMEM, &[Arg::P(desc_ptr), tp, Arg::P(rows_ptr), Arg::P(wrow_ptr), Arg::P(self.h16.ptr), Arg::P(self.hq.ptr), Arg::P(tbd), Arg::I(d as i32), Arg::I(inter as i32), Arg::F(f32::INFINITY)])?;
                    self.launch_smem(g, kdn, ((d / 128) as u32, nt, 1), 256, M1G_DN_SMEM, &[Arg::P(desc_ptr), tp, Arg::P(self.hq.ptr), Arg::P(self.dm.ptr), Arg::I(b0 as i32), Arg::P(tbd), Arg::I(d as i32), Arg::I(inter as i32)])?;
                    self.launch(g, "m1g_combine", (((d / 4) as u32).div_ceil(128), n as u32, 1), 128, &[Arg::P(self.dm.ptr), Arg::P(pos_ptr), Arg::P(self.out32.ptr), Arg::I(kk as i32), Arg::I(d as i32), Arg::I(b0 as i32), Arg::I((b0 + nrow) as i32)])?;
                    a = b;
                }
            } else if is_exl3 {
                let k2g = crate::t16::k2(roles[0].ty).unwrap();
                let k2d = crate::t16::k2(roles[2].ty).unwrap();
                let tbg = crate::t16::trellis_bytes(k2g, d, inter) as u64;
                let tbd = crate::t16::trellis_bytes(k2d, inter, d) as u64;
                let repacked = if !streamed { 1i32 } else { 0i32 };
                let s_max = self.sub.min(1024);
                let b = carve(
                    self.work.ptr,
                    &[
                        inter * d * 2,
                        inter * d * 2,
                        d * inter * 2,
                        s_max * d * 2,
                        s_max * d * 2,
                        s_max * inter * 4,
                        s_max * inter * 4,
                        s_max * inter * 2,
                        s_max * d * 4,
                    ],
                );
                let (w16_g, w16_u, w16_d, act_g, act_u, gg, gu, act_d, yd) = (b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8]);
                let wgrid = |cols: usize, rows: usize| (((rows * (cols / 128)) as u32).div_ceil(4), 1, 1);
                static DQ3: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| !std::env::var("QW_PF_DQ3").is_ok_and(|v| v == "0"));
                let dq3 = *DQ3;
                for i in i0..i1 {
                    let e = exp.order[i];
                    let cnt = exp.cnt[e];
                    let off = exp.off[e];
                    let is_lent = !self.lent.is_empty() && self.lent[l * ne + e];
                    let (gp, up, dp) = match hy.store.as_ref().filter(|_| !is_lent).and_then(|s| s.slot_ptrs(l, e)) {
                        Some((gp, up, dp, _, _)) => (gp, up, dp),
                        None => {
                            let base = self.ring.ptr + ((self.qslot[exp.qi[i - nres]] as usize % self.ns) * self.slot) as u64;
                            (base, base + gsz as u64, base + (gsz + usz) as u64)
                        }
                    };
                    if dq3 {
                        // [qwen4-35b] the three matrices in one launch (QW_PF_DQ3=0: three; the same values)
                        let nb = 2 * d.div_ceil(512) * (inter / 16) + inter.div_ceil(512) * (d / 16);
                        self.launch(g, "dequant_m1_f16_3", (nb as u32, 1, 1), 512, &[Arg::I(k2g as i32), Arg::I(k2d as i32), Arg::P(gp), Arg::P(up), Arg::P(dp), Arg::P(w16_g), Arg::P(w16_u), Arg::P(w16_d), Arg::I(d as i32), Arg::I(inter as i32), Arg::I(repacked)])?;
                    } else {
                        self.launch(g, "dequant_m1_f16", ((d as u32).div_ceil(512), (inter / 16) as u32, 1), 512, &[Arg::I(k2g as i32), Arg::P(gp), Arg::P(w16_g), Arg::I(inter as i32), Arg::I(d as i32), Arg::I(repacked)])?;
                        self.launch(g, "dequant_m1_f16", ((d as u32).div_ceil(512), (inter / 16) as u32, 1), 512, &[Arg::I(k2g as i32), Arg::P(up), Arg::P(w16_u), Arg::I(inter as i32), Arg::I(d as i32), Arg::I(repacked)])?;
                        self.launch(g, "dequant_m1_f16", ((inter as u32).div_ceil(512), (d / 16) as u32, 1), 512, &[Arg::I(k2d as i32), Arg::P(dp), Arg::P(w16_d), Arg::I(d as i32), Arg::I(inter as i32), Arg::I(repacked)])?;
                    }
                    let mut s0 = 0usize;
                    while s0 < cnt {
                        let ns = (cnt - s0).min(s_max);
                        let rp = rows_ptr + ((off + s0) * 4) as u64;
                        let wp = wrow_ptr + ((off + s0) * 4) as u64;
                        self.launch(g, "gather_h_t16_pre2", wgrid(d, ns), 128, &[Arg::P(self.h16.ptr), Arg::P(rp), Arg::P(act_g), Arg::P(act_u), Arg::P(gp + tbg), Arg::P(up + tbg), Arg::I(d as i32), Arg::I(ns as i32)])?;
                        g.gemm_f16(act_g, w16_g, gg, ns, d, inter, inter)?;
                        g.gemm_f16(act_u, w16_u, gu, ns, d, inter, inter)?;
                        self.launch(g, "t16_post_gu_pre", wgrid(inter, ns), 128, &[Arg::P(gg), Arg::P(gu), Arg::P(gp + tbg + (2 * d) as u64), Arg::P(up + tbg + (2 * d) as u64), Arg::P(dp + tbd), Arg::P(wp), Arg::P(act_d), Arg::I(inter as i32), Arg::I(ns as i32), Arg::F(f32::INFINITY)])?;
                        g.gemm_f16(act_d, w16_d, yd, ns, inter, d, d)?;
                        self.launch(g, "t16_post_scatter_add", wgrid(d, ns), 128, &[Arg::P(yd), Arg::P(dp + tbd + (2 * inter) as u64), Arg::P(rp), Arg::P(self.out32.ptr), Arg::I(d as i32), Arg::I(ns as i32)])?;
                        s0 += ns;
                    }
                }
            } else {
                let (t0, nt) = (exp.tile_at[i0], (exp.tile_at[i1] - exp.tile_at[i0]) as u32);
                let tp = Arg::P(tiles_ptr + (t0 * 16) as u64);
                let (xm, hm) = self.aq;
                let i8k = |gu: bool, t: u32| {
                    let am = if gu { 10 * xm + hm } else { hm };
                    let key = (self.i8cfg, gu, t, !streamed, am);
                    if self.moe_i8_opt {
                        if self.moe_i8_q4sb && !gu && t == 20 && streamed && am == 0 && (self.i8cfg != 2 || inter % 256 == 0) {
                            if let Some(&v) = self.ki8_q4sb.get(&self.i8cfg) {
                                return Ok(v);
                            }
                        }
                        if let Some(&v) = self.ki8_opt.get(&key) {
                            return Ok(v);
                        }
                    }
                    self.ki8.get(&key).copied().with_context(|| format!("prefill: no int8 expert kernel for type {t}, tiling {}, activation mode {am}", I8_CFGS[self.i8cfg].0))
                };
                let ((kg, sg), (kd, sd)) = (i8k(true, gt)?, i8k(false, dt)?);
                g.launch(kg, ((2 * inter / wr) as u32, nt, 1), nt_i8, sg, &[Arg::P(desc_ptr), tp, Arg::P(self.xq.ptr), Arg::P(xq2), Arg::P(rows_ptr), Arg::P(wrow_ptr), Arg::P(self.hq.ptr), Arg::P(hq2), Arg::I(d as i32), Arg::I(inter as i32)])?;
                g.launch(kd, ((d / wr) as u32, nt, 1), nt_i8, sd, &[Arg::P(desc_ptr), tp, Arg::P(self.hq.ptr), Arg::P(hq2), Arg::P(self.dm.ptr), Arg::I(d as i32), Arg::I(inter as i32)])?;
            }
            if streamed {
                // the batch's slots are free once both products ran
                self.release(m, exp.qi[i1 - 1 - nres] + 1)?;
            }
        }
        self.p(g, "routed experts")?;
        if !is_exl3 {
            if self.moe_i8_opt {
                // CPU-share picks have pos == -1 (skipped in qwp_i8_combine_opt; no dm memset needed)
                self.launch(g, "qwp_i8_combine_opt", (((d / 4) as u32).div_ceil(128), n as u32, 1), 128, &[Arg::P(self.dm.ptr), Arg::P(pos_ptr), Arg::P(self.out32.ptr), Arg::I(kk as i32), Arg::I(d as i32)])?;
            } else {
                // the CPU's experts' rows of dm: zero (their picks add nothing in the combine; the CPU's sums come after)
                if cpu_row0 < p {
                    g.memset(self.dm.ptr + (cpu_row0 * d * 2) as u64, (p - cpu_row0) * d * 2)?;
                }
                self.launch(g, "qwp_i8_combine", ((d / 256) as u32, n as u32, 1), 256, &[Arg::P(self.dm.ptr), Arg::P(pos_ptr), Arg::P(self.out32.ptr), Arg::I(kk as i32), Arg::I(d as i32)])?;
            }
        }
        if !exp.on_cpu.is_empty() {
            // the GPU runs the layer's batches meanwhile
            self.cpu_experts(m, l, n, exp, legacy_sel.as_ref())?;
        }
        // the rest of the layer's queue (prefetched experts no token picked)
        self.release(m, qend)
    }

    /// whether layer l's streamed experts may run on the CPU (the CPU share): QW_PREFILL_CPU on, no prefetching run, and
    /// experts the CPU kernels decode (not EXL3)
    fn cpu_share_on(&self, m: &QwenGpu, l: usize) -> bool {
        self.cpu_frac > 0.0 && !self.prefetch && m.hyb.as_ref().is_some_and(|h| !crate::t16::mul1(h.cpu_roles[l][0].ty))
    }

    /// the CPU share with room for n rows, made at its first use (a pool of the CPU worker's threads) and grown on demand
    /// (the pinned input and output rows)
    fn cpu_share(&mut self, m: &QwenGpu, n: usize) -> Result<&mut CpuShare> {
        let d = m.c.dim;
        if self.cpu.is_none() {
            let hy = m.hyb.as_ref().context("prefill: no hybrid experts")?;
            let cores = crate::cpu::pool::p_cores();
            let pool = crate::cpu::pool::Pool::new(&cores[..hy.cpu_threads.max(1).min(cores.len())], std::time::Duration::from_millis(2));
            self.cpu = Some(CpuShare { moe: crate::cpu::moe::CpuMoe::new(pool), rows: 0, hx: HostBuf::new(d * 2)?, x: vec![], out: HostBuf::new(d * 4)?, w: vec![] });
        }
        let cs = self.cpu.as_mut().unwrap();
        if cs.rows < n {
            let r = n.next_power_of_two();
            (cs.hx, cs.out, cs.x, cs.rows) = (HostBuf::new(r * d * 2)?, HostBuf::new(r * d * 4)?, vec![0.0; r * d], r);
        }
        Ok(cs)
    }

    /// Layer l's experts `on_cpu` for the chunk's n rows on the CPU (cpu/moe.rs, from the CPU arena; inputs: the f16 rows
    /// downloaded with the picks), their weighted sum per token uploaded and added to out32 (after the combine)
    fn cpu_experts(&mut self, m: &QwenGpu, l: usize, n: usize, exp: &mut ExpScratch, legacy_sel: Option<&(Vec<u32>, Vec<f32>)>) -> Result<()> {
        use crate::cpu::moe::{ExpertW, MAX_TOKENS, NO_TAILS};
        let t0 = std::time::Instant::now();
        let (d, kk, ne) = (m.c.dim, m.c.n_used, m.c.n_experts);
        let p = n * kk;
        let hy = m.hyb.as_ref().context("prefill: no hybrid experts")?;
        let r = &hy.cpu_roles[l];
        let on_cpu = &exp.on_cpu;
        // each expert's tokens, in entries of at most MAX_TOKENS
        if exp.toks.len() < on_cpu.len() {
            exp.toks.resize_with(on_cpu.len(), Vec::new);
        }
        for v in &mut exp.toks[..on_cpu.len()] {
            v.clear();
        }
        if self.pf_host_opt && ne <= 512 {
            let mut lut = [-1i16; 512];
            for (j, &e) in on_cpu.iter().enumerate() {
                lut[e] = j as i16;
            }
            let hs = self.hsel.as_slice::<u32>();
            let (hsel, hwt) = (&hs[..p], &hs[self.chunk * kk..self.chunk * kk + p]);
            for i in 0..p {
                let j = lut[hsel[i] as usize];
                if j >= 0 {
                    exp.toks[j as usize].push((i / kk, f32::from_bits(hwt[i])));
                }
            }
        } else if let Some((sel, wsel)) = legacy_sel {
            for (i, &e) in sel[..p].iter().enumerate() {
                if let Ok(j) = on_cpu.binary_search(&(e as usize)) {
                    exp.toks[j].push((i / kk, wsel[i]));
                }
            }
        } else {
            let hs = self.hsel.as_slice::<u32>();
            let (hsel, hwt) = (&hs[..p], &hs[self.chunk * kk..self.chunk * kk + p]);
            for i in 0..p {
                if let Ok(j) = on_cpu.binary_search(&(hsel[i] as usize)) {
                    exp.toks[j].push((i / kk, f32::from_bits(hwt[i])));
                }
            }
        }
        let mut ex: Vec<ExpertW> = Vec::with_capacity(on_cpu.len());
        let mut ent: Vec<&[(usize, f32)]> = Vec::with_capacity(on_cpu.len());
        for (j, &e) in on_cpu.iter().enumerate() {
            for part in exp.toks[j].chunks(MAX_TOKENS) {
                ex.push(ExpertW { gu: r[0].ty, gate: r[0].slice(e), up: r[1].slice(e), dn: r[2].ty, down: r[2].slice(e), tails: NO_TAILS });
                ent.push(part);
            }
        }
        let cs = self.cpu.as_mut().context("prefill: no CPU share")?;
        // the inputs to f32 and the sums zeroed on rayon's threads (on one host thread: 9.8M conversions and a 39 MB fill
        // a layer at 3,844 rows, before any expert ran)
        {
            use rayon::prelude::*;
            const ROWS: usize = 64;
            let hx = cs.hx.as_slice::<u16>();
            cs.x[..n * d].par_chunks_mut(ROWS * d).zip(hx[..n * d].par_chunks(ROWS * d)).for_each(|(o, h)| {
                for (o, &h) in o.iter_mut().zip(h) {
                    *o = half::f16::from_bits(h).to_f32();
                }
            });
            cs.out.as_mut_slice::<f32>()[..n * d].par_chunks_mut(ROWS * d).for_each(|o| o.fill(0.0));
        }
        cs.w.clear();
        cs.w.resize(ex.len() * n, 0.0);
        for (u, part) in ent.iter().enumerate() {
            for &(t, wt) in part.iter() {
                cs.w[u * n + t] = wt;
            }
        }
        let out = &mut cs.out.as_mut_slice::<f32>()[..n * d];
        cs.moe.forward(&ex, d, &cs.x[..n * d], n, &cs.w, out);
        // into the routed-expert rows (f16 [C K][D], at least n x D f32: the combine above has read them; the next
        // layer's experts write them after this on the stream)
        let (g, nn) = (&m.g, n * d);
        g.htod(self.dm.ptr, &out[..])?;
        self.launch(g, "add_inplace", ((nn as u32).div_ceil(256), 1, 1), 256, &[Arg::P(self.out32.ptr), Arg::P(self.dm.ptr), Arg::I(nn as i32)])?;
        self.stats.cpu_share_s += t0.elapsed().as_secs_f64();
        self.stats.cpu_share_experts += on_cpu.len() as u64;
        Ok(())
    }

    /// Rewrite the store slots of `items` (borrowed by a long prompt's buffers) from the CPU arena: DMA'd through this
    /// prefill's ring on the side stream, repacked into their slots on the main stream. Enqueued.
    fn refill(&mut self, m: &QwenGpu, items: &[(usize, usize)]) -> Result<()> {
        let hy = m.hyb.as_ref().context("prefill: no hybrid experts")?;
        let st = hy.store.as_ref().context("prefill refill: no expert store")?;
        // the last run synced at its end: nothing of the ring is in flight; every item a copy
        self.stream_reset();
        self.routed.fill(true);
        self.layer_routed.fill(true);
        self.q.extend(items.iter().map(|&(l, e)| (l as u32, e as u32)));
        self.decide(items.len());
        let (n0, b0) = (self.stats.experts_streamed, self.stats.streamed_bytes);
        for (i, &(l, e)) in items.iter().enumerate() {
            self.pump(m)?;
            ensure!(i < self.dma, "refill: copy {i} not issued");
            let s = self.qslot[i] as usize % self.ns;
            m.g.wait(self.ev_ready[s], false)?;
            let roles = &hy.cpu_roles[l];
            let (gsz, usz) = (roles[0].stride.next_multiple_of(ALIGN), roles[1].stride.next_multiple_of(ALIGN));
            let base = self.ring.ptr + (s * self.slot) as u64;
            st.refill_slot(&m.g, l, e, [base, base + gsz as u64, base + (gsz + usz) as u64])?;
            self.release(m, i + 1)?;
        }
        self.layer_routed.fill(false);
        (self.stats.experts_streamed, self.stats.streamed_bytes) = (n0, b0);
        self.stats.refilled += items.len() as u64;
        Ok(())
    }

    /// profiling: a timed event recorded on the side stream
    fn prof_side_event(&mut self, g: &Gpu) -> Result<Option<usize>> {
        let Some(p) = self.prof.as_mut() else { return Ok(None) };
        let i = p.ev(g)?;
        g.record(p.evs[i], true)?;
        Ok(Some(i))
    }
}

impl QwenGpu<'_> {
    /// Batched prefill of `toks` at positions pos.. (`Prefill::run` on this model's prefill buffers, made by the first
    /// call with chunks of `default_chunk()` tokens, fewer if the VRAM left is short). Prompts of at least
    /// QW_PREFILL_MID_MIN (3072) tokens borrow VRAM from the expert store instead (`prefill_lent`, `LEND_PLANS`): up to
    /// QW_PREFILL_LEND_MIN (8192) the mid-size plan (its larger ring and passes than the own buffers', in ~2.6 GB of
    /// borrowed slots: level with the own buffers at 3,072 tokens and ahead from there once a server's kept tier skips
    /// the refill, q248, q249), from there the long-prompt plan (32768-token chunks: one pass streams the non-resident experts
    /// once, where 4096-token chunks stream them per chunk; a conversation's next turn of 8.8K-15K tokens: 4.2-4.6 s
    /// against 5.2-7.9 s at 262,144 cells, q239). `force_long_prefill` puts the next call on the long-prompt plan
    /// whatever its length; `prefill_first_chunk` cuts the next call's first long-plan chunk short.
    pub fn prefill(&mut self, toks: &[u32], mode: LogitsMode, on_chunk: &mut dyn FnMut(&Gpu, u64, usize, usize) -> Result<()>) -> Result<Option<Vec<f32>>> {
        let long = std::mem::take(&mut self.pf_long);
        let first = std::mem::take(&mut self.pf_first);
        // [qwen35b-dflash2] a drafter's prefill taps take the context's last positions of this prefill
        let end = self.pos + toks.len();
        self.df2_pf = (end.saturating_sub(crate::qwen::dflash2::WINDOW).max(self.pos), end);
        // its chunks write the GDN states: after a snapshot's copy of them (`save_state`)
        self.state_fence()?;
        // the store as loaded (the lent slots and the prefill's resident experts are those; the extension out of
        // the buffers)
        self.tier_restore()?;
        self.prefill_default_buffers()?;
        let plan = self.lent_plan(toks.len(), long);
        let mut pf = self.pf.take().context("prefill: no buffers")?;
        // the adaptive tier's start counts: the last prompt positions' picks
        pf.seed = self.tier_seed_start(toks.len());
        let r = match plan {
            Some(p) => self.prefill_lent(&mut pf, p, if p == 0 { first } else { 0 }, toks, mode, on_chunk),
            None => pf.run(self, toks, mode, on_chunk),
        };
        self.tier_set_seed(pf.seed.take());
        self.ext_hint(self.pos);
        self.pf = Some(pf);
        r
    }

    /// The lent plan (`LEND_PLANS` index) a prefill of n tokens takes, `long` forcing the long-prompt one; None: the
    /// own buffers (or nothing to borrow). Known once the own buffers are made (the arena's registration says whether
    /// the store lends).
    fn lent_plan(&self, n: usize, long: bool) -> Option<usize> {
        let lendable = self.hyb.as_ref().and_then(|h| h.pinned.get()).is_some_and(|p| p.lend_bytes > 0);
        // QW-P17: with every expert resident a lent plan's borrowed slots only stream and refill experts the store
        // holds anyway, so a prompt the own buffers take in one chunk stays on them (qwen35b: 3,200 tokens -10%, 4,000
        // -7%; two own chunks lose to the mid plan's one, 5,000-7,900 tokens +18-24%, 2026-12-04)
        let own_one = self.pf.as_ref().is_some_and(|p| n <= p.chunk) && self.hyb.as_ref().is_some_and(|h| h.n_resident == self.c.n_layers * self.c.n_experts);
        match () {
            _ if !lendable => None,
            _ if long || n >= env_n("QW_PREFILL_LEND_MIN", 8192) => Some(0),
            _ if n >= env_n("QW_PREFILL_MID_MIN", 3072) && !own_one => Some(1),
            _ => None,
        }
    }

    /// Put the next `prefill` on the long-prompt plan whatever its length (`on`), or not. A prefix cache that resumes
    /// at one of a cold prefill's long-plan chunk ends continues there in the same chunks and passes, so every value
    /// equals the cold prefill's; a tail short enough for another plan would not.
    pub fn force_long_prefill(&mut self, on: bool) {
        self.pf_long = on;
    }

    /// whether the next `prefill` is put on the long-prompt plan (`force_long_prefill`)
    pub fn long_prefill_forced(&self) -> bool {
        self.pf_long
    }

    /// Cut the next `prefill`'s first chunk at `first` tokens when it takes the long-prompt plan and `first` is below
    /// that plan's chunk (then chunks of that from there); 0: chunks of the plan's from the start. A prefix cache's
    /// cold prompt does (`first_chunk`), so a mid snapshot sits that far into its feed and a prompt sharing only that
    /// much resumes there.
    pub fn prefill_first_chunk(&mut self, first: usize) {
        self.pf_first = first;
    }

    /// The long-prompt plan's tokens per chunk when a prefill of n tokens at this position takes it (n of at least
    /// QW_PREFILL_LEND_MIN, or `long`: forced), else None: its chunks end at pos + k chunk. Makes the own buffers
    /// first if there are none, as `prefill` would.
    pub fn long_prefill_chunk(&mut self, n: usize, long: bool) -> Result<Option<usize>> {
        if !self.can_prefill() {
            return Ok(None);
        }
        if self.pf.is_none() {
            self.tier_restore()?;
            self.prefill_default_buffers()?;
        }
        Ok((self.lent_plan(n, long) == Some(0)).then(|| match &self.pf_lend[0] {
            Some((p, _)) => p.chunk,
            None => env_n(&format!("{}_CHUNK", LEND_PLANS[0].0), LEND_PLANS[0].1),
        }))
    }

    /// The batched prefill's own buffers, if none yet: chunks of `default_chunk()` tokens, halved (down to 256) while
    /// they do not fit the VRAM left. A server's elastic caches make them before their expert reserve takes the rest.
    pub fn prefill_default_buffers(&mut self) -> Result<()> {
        if self.pf.is_some() {
            return Ok(());
        }
        let mut ch = default_chunk();
        loop {
            match Prefill::new(self, ch) {
                Ok((p, slab)) => {
                    self.ext_init(slab.ptr, slab.bytes)?;
                    self.pf_slab = Some(slab);
                    self.pf = Some(Box::new(p));
                    return Ok(());
                }
                Err(e) if ch > 256 => {
                    eprintln!("qwen prefill: {e:#}; trying chunks of {}", ch / 2);
                    ch /= 2;
                }
                Err(e) => return Err(e),
            }
        }
    }

    /// `LEND_PLANS[plan]`'s buffers, if none yet: views of whole loaded slots at the end of the store (made without
    /// writing them: their experts serve until a prompt on the plan runs)
    fn lent_buffers(&mut self, plan: usize) -> Result<()> {
        if self.pf_lend[plan].is_some() {
            return Ok(());
        }
        let ne = self.c.n_experts;
        let hy = self.hyb.as_ref().context("prefill: no hybrid experts")?;
        let st = hy.store.as_ref().context("prefill: no expert store to borrow from")?;
        let pn = hy.pinned.get().context("prefill: arena not registered")?;
        let (chunk, sub, ring) = lend_params(plan);
        let plan_b = Prefill::plan(self, chunk, pn.lend_bytes, sub, ring)?;
        // whole loaded slots covering the buffers (one slot is < 4 MB): from the first slot past the cut, whatever
        // holds it now (a parked tier's experts, or nothing)
        let end = st.buf_end();
        let cut = end.saturating_sub((plan_b.fixed + (4 << 20)) as u64);
        let start = hy.init_occ.iter().map(|x| x.1).filter(|&a| a >= cut).min().unwrap_or(end);
        let bytes = (end - start) as usize;
        ensure!(bytes >= plan_b.fixed, "prefill: {} borrowed bytes past the store's slots", plan_b.fixed);
        let pf = self.g.with_carve(start, bytes, || Prefill::build(self, chunk, bytes, sub, ring, Some(vec![false; self.c.n_layers * ne])))?;
        self.pf_lend[plan] = Some((Box::new(pf), (start, end)));
        Ok(())
    }

    /// [QW-P21] `LEND_PLANS[plan]`'s buffers in the elastic reserve's first granules instead of the store's end, when the
    /// reserve has them free (`reserve_carve`): the same chunk, pass rows, ring and bytes as the lent buffers, run with
    /// the same borrowed experts (streamed as before: the same order and arithmetic), but the store's slots are not
    /// written, so nothing is refilled after the prompt (qwen35b at 12,000 tokens: 2,970 slots, ~200 ms). Made at the
    /// first prompt that can use them; QW_PREFILL_RES=0: the borrowed slots always.
    fn res_buffers(&mut self, plan: usize) -> Result<bool> {
        if env_n("QW_PREFILL_RES", 1) == 0 {
            return Ok(false);
        }
        let Some((_, (s, e))) = self.pf_lend[plan].as_ref() else { return Ok(false) };
        let bytes = (e - s) as usize;
        let Some(lo) = self.reserve_carve(bytes) else { return Ok(false) };
        if self.pf_res[plan].as_ref().is_some_and(|x| x.1.0 == lo) {
            return Ok(true);
        }
        let (chunk, sub, ring) = lend_params(plan);
        let n = self.c.n_layers * self.c.n_experts;
        let pf = self.g.with_carve(lo, bytes, || Prefill::build(self, chunk, bytes, sub, ring, Some(vec![false; n])))?;
        self.pf_res[plan] = Some((Box::new(pf), (lo, lo + bytes as u64)));
        Ok(true)
    }

    /// The warm-up's prefill part (`QwenGpu::warm`, after the own buffers): the lent plans a prompt can take (host side
    /// and views: `lent_buffers`; one that does not fit is left to its first prompt, as before), every plan's CPU share
    /// (its pool; none with QW_PREFILL_CPU=0) and the GEMM library (`gemm_warm`). Appends each part's seconds.
    pub(super) fn prefill_warm(&mut self, parts: &mut Vec<(&'static str, f64)>) -> Result<()> {
        let t0 = std::time::Instant::now();
        if self.hyb.as_ref().and_then(|h| h.pinned.get()).is_some_and(|p| p.lend_bytes > 0) {
            // the mid-size plan only when some prompt length takes it (`prefill`)
            let mid = env_n("QW_PREFILL_MID_MIN", 3072) < env_n("QW_PREFILL_LEND_MIN", 8192);
            for plan in [0, 1].into_iter().filter(|&p| p == 0 || mid) {
                if let Err(e) = self.lent_buffers(plan).and_then(|_| self.res_buffers(plan)) {
                    eprintln!("qwen prefill: {e:#}; the {} plan is made at its first prompt", LEND_PLANS[plan].0);
                }
            }
        }
        parts.push(("lent plans", t0.elapsed().as_secs_f64()));
        let t0 = std::time::Instant::now();
        if cpu_frac() > 0.0 {
            let (mut own, mut lent) = (self.pf.take(), std::mem::take(&mut self.pf_lend));
            let m: &QwenGpu = self;
            let r = own.iter_mut().chain(lent.iter_mut().flatten().map(|x| &mut x.0)).try_for_each(|p| p.cpu_share(m, 0).map(|_| ()));
            (self.pf, self.pf_lend) = (own, lent);
            r?;
        }
        parts.push(("CPU shares", t0.elapsed().as_secs_f64()));
        let t0 = std::time::Instant::now();
        self.gemm_warm()?;
        parts.push(("GEMM library", t0.elapsed().as_secs_f64()));
        Ok(())
    }

    /// The GEMM library's handle and the kernels its products pick, loaded by products of every dense shape a pass runs
    /// (as `Prefill::hc_mix` .. `ffn_pass` call them) at pass rows 1, 2, 4, .. and every plan's own (a prompt's rows
    /// fall between), each whose operands fit the own buffers' VRAM: idle until a prompt, and garbage at the start of
    /// every run. Synchronous.
    fn gemm_warm(&self) -> Result<()> {
        let (Some(slab), Some(pf)) = (self.pf_slab.as_ref(), self.pf.as_ref()) else { return Ok(()) };
        let (c, g) = (&self.c, &self.g);
        let d = c.dim;
        let mix16 = std::env::var("QW_PREFILL_MIX16").map_or(true, |v| v != "0");
        // (0: f16 in, f32 out; 1: f16 in and out; 2: f32), output columns, input columns
        let mut shapes = std::collections::BTreeSet::new();
        for ly in &self.layers {
            for hw in [&ly.hc_attn, &ly.hc_ffn] {
                shapes.insert((0u8, c.hc_rank, hw.down.cols));
                shapes.insert((if mix16 { 1 } else { 0 }, 4 * d, hw.up.cols));
            }
            if let Some(p) = &ly.ple {
                shapes.insert((0, p.key.rows, p.key.cols));
                shapes.insert((0, p.value.rows, p.value.cols));
            }
            match &ly.mixer {
                Mixer::Gdn(w) => {
                    shapes.insert((0, c.conv_dim() + c.d_inner, w.qkvz.cols));
                    shapes.insert((2, 2 * c.v_heads, w.ab.cols));
                    shapes.insert((0, d, w.out.cols));
                }
                Mixer::Attn(w) => {
                    let (hd, kvd) = (c.n_head * c.head_dim, c.n_kv * c.head_dim);
                    shapes.insert((0, 2 * hd, w.qkv.cols));
                    shapes.insert((0, kvd, w.qkv.cols));
                    shapes.insert((2, c.idx_heads * c.idx_dim, w.idx.cols));
                    shapes.insert((2, c.idx_dim, w.idx.cols));
                    shapes.insert((0, d, w.o.cols));
                }
            }
            shapes.insert((2, c.n_experts + 1, ly.ffn.router.cols));
            shapes.insert((0, 2 * c.sh_inter, ly.ffn.sh_gu.cols));
            shapes.insert((0, d, ly.ffn.sh_down.cols));
        }
        let subs: Vec<usize> = std::iter::once(pf.sub).chain(self.pf_lend.iter().flatten().map(|x| x.0.sub)).collect();
        let top = subs.iter().copied().max().unwrap_or(1);
        let mut rows: std::collections::BTreeSet<usize> = (0..usize::BITS).map(|i| 1usize << i).take_while(|&n| n < top).collect();
        rows.extend(subs);
        let al = |n: usize| n.next_multiple_of(ALIGN);
        for &n in &rows {
            for &(kind, out, k) in &shapes {
                let eb = if kind == 2 { 4 } else { 2 };
                let (xb, wb, yb) = (al(n * k * eb), al(out * k * eb), n * out * if kind == 1 { 2 } else { 4 });
                if xb + wb + yb > slab.bytes {
                    continue;
                }
                let (x, w, y) = (slab.ptr, slab.ptr + xb as u64, slab.ptr + (xb + wb) as u64);
                match kind {
                    0 => g.gemm_f16(x, w, y, n, k, out, out)?,
                    1 => g.gemm_f16h(x, w, y, n, k, out, out)?,
                    _ => g.gemm_f32(x, w, y, n, k, out, out)?,
                }
            }
        }
        g.sync()
    }

    /// A long or mid-size prompt on buffers carved from the expert store's coldest slots (Strata's lent cache slots), by
    /// `LEND_PLANS[plan]`: chunks of QW_PREFILL_LEND_CHUNK (32768) tokens in passes of QW_PREFILL_LEND_SUB (8192) rows
    /// with a stream ring of QW_PREFILL_LEND_RING_MB (1536), or QW_PREFILL_MID_* (8192, 2048, 768), as many slots as
    /// those take (at most the lendable QW_PREFILL_LEND_GB); the
    /// borrowed experts stream like the non-resident ones, and their slots are refilled from the CPU arena after
    /// (through `base`'s ring; synchronous, counted in the prefill's time), or with a kept tier (`set_tier_keep`: a
    /// server) left empty: the tier's next arming takes them as free regions and fills them with the experts the
    /// prompt's last positions picked (309 ms of a refill for 3,710 slots, q242). `first`: the first chunk's tokens
    /// (`prefill_first_chunk`; 0: chunks of the plan's from the start)
    fn prefill_lent(&mut self, base: &mut Prefill, plan: usize, first: usize, toks: &[u32], mode: LogitsMode, on_chunk: &mut dyn FnMut(&Gpu, u64, usize, usize) -> Result<()>) -> Result<Option<Vec<f32>>> {
        let ne = self.c.n_experts;
        self.lent_buffers(plan)?;
        // the experts the buffers displace this time: the store as loaded holds lendable ones there; a parked tier may
        // hold any (the arena then holds every expert: `Pinned::whole`)
        let items = {
            let range = self.pf_lend[plan].as_ref().context("prefill: lent buffers missing")?.1;
            let hy = self.hyb.as_ref().context("prefill: no hybrid experts")?;
            let pn = hy.pinned.get().context("prefill: arena not registered")?;
            let items = hy.store.as_ref().context("prefill: no expert store")?.slots_in(range.0, range.1);
            ensure!(pn.whole || items.iter().all(|&(l, e)| pn.lendable[l * ne + e]), "prefill: a borrowed slot holds an expert outside the lendable ones");
            items
        };
        let in_res = self.res_buffers(plan)?;
        let (mut pl, range) = if in_res { self.pf_res[plan].take() } else { self.pf_lend[plan].take() }.context("prefill: plan buffers missing")?;
        pl.lent.fill(false);
        for &(l, e) in &items {
            pl.lent[l * ne + e] = true;
        }
        pl.set_prof(base.prof.is_some());
        // decode work queued before reads the borrowed slots on this same stream: it runs before the buffers' first writes
        pl.seed = base.seed.take();
        pl.first = first;
        let r = pl.run(self, toks, mode, on_chunk);
        base.seed = pl.seed.take();
        let t0 = std::time::Instant::now();
        let keep = self.hyb.as_ref().is_some_and(|h| h.tier_keep && h.tier.is_some());
        let rf = if in_res {
            Ok(())
        } else if keep {
            self.lent_drop(&items)
        } else {
            base.refill(self, &items).and_then(|_| self.g.sync_all())
        };
        let dt = t0.elapsed().as_secs_f64();
        if dt > 0.02 {
            eprintln!("qwen prefill: {} borrowed expert slots refilled in {:.0} ms", items.len(), dt * 1e3);
        }
        (pl.stats.wall_s, pl.stats.refill_s) = (pl.stats.wall_s + dt, pl.stats.refill_s + dt);
        base.stats.add(&pl.stats);
        pl.stats = Stats::default();
        if in_res {
            self.pf_res[plan] = Some((pl, range));
        } else {
            self.pf_lend[plan] = Some((pl, range));
        }
        rf?;
        r
    }

    /// The experts of borrowed slots out of the store (their slots hold the prefill's buffers' leftovers): back to the
    /// CPU, the slots free for the tier
    fn lent_drop(&mut self, items: &[(usize, usize)]) -> Result<()> {
        let ne = self.c.n_experts;
        let hy = self.hyb.as_mut().context("prefill: no hybrid experts")?;
        let st = hy.store.as_mut().context("prefill: no expert store")?;
        for &(l, e) in items {
            st.remove(l, e)?;
            let i = l * ne + e;
            hy.resident[i] = false;
            hy.shared.resident[i].store(false, std::sync::atomic::Ordering::SeqCst);
        }
        hy.n_resident -= items.len();
        st.upload_tables(&self.g)
    }

    /// The logits of rows r0 .. r0 + n of the last prefill's last chunk ([n][vocab], `Prefill::all_logits`)
    pub fn prefill_all_logits(&mut self, r0: usize, n: usize) -> Result<Vec<f32>> {
        ensure!(!self.ext_armed(), "prefill_all_logits: a decode pass since the prefill put experts into its buffers");
        let mut pf = self.pf.take().context("no prefill yet")?;
        let r = pf.all_logits(self, r0, n);
        self.pf = Some(pf);
        r
    }

    /// The final residual rows r0 .. r0 + n of the last prefill's last chunk ([n][hc][dim] f32, before the head)
    pub fn prefill_final_res(&self, r0: usize, n: usize) -> Result<Vec<f32>> {
        let pf = self.pf.as_ref().context("no prefill yet")?;
        ensure!(!self.ext_armed(), "prefill_final_res: a decode pass since the prefill put experts into its buffers");
        ensure!(r0 + n <= pf.last_n, "prefill_final_res: rows {r0} + {n}, the last chunk had {}", pf.last_n);
        let w = self.c.hc * self.c.dim;
        self.g.download::<f32>(pf.res.ptr + (r0 * w * 4) as u64, n * w)
    }

    /// The logits [n][vocab] of residual rows `rows` ([n][hc][dim] f32, e.g. another engine's final residual) through
    /// this model's head (as `all_logits`: hc head mixer, final norm, output gemv). Needs the prefill buffers.
    pub fn head_logits(&mut self, rows: &[f32]) -> Result<Vec<f32>> {
        let w = self.c.hc * self.c.dim;
        // the extension out of the buffers, and their zero row zeroed again
        self.tier_restore()?;
        let zb = &self.pf.as_ref().context("head_logits: no prefill buffers")?.zero;
        let zero = zb.ptr;
        self.g.memset(zero, zb.bytes)?;
        let mut out = Vec::with_capacity(rows.len() / w * self.c.vocab);
        for r in rows.chunks_exact(w) {
            self.g.htod_sync(self.res.ptr, r)?;
            out.extend(self.head_res(zero)?);
        }
        Ok(out)
    }

    /// the head on the residual row in `res` ([hc][dim]; `zero` >= dim zeros): logits [vocab]
    fn head_res(&mut self, zero: u64) -> Result<Vec<f32>> {
        let (d, hc) = (self.c.dim, self.c.hc);
        // the head mixer reads the row's sum-of-squares partials: res += 0 (inject 0) recomputes them
        self.launch("qw_hc_post", ((d / 256) as u32, hc as u32, 1), 256, &[Arg::P(self.res.ptr), Arg::P(zero), Arg::P(zero), Arg::P(self.ssq.ptr), Arg::I(d as i32), Arg::I(hc as i32)])?;
        self.hc_mix(&self.head_hc, -1, 0, 1)?;
        self.gemv(&self.head, self.h.ptr, self.logits.ptr, 1)?;
        self.g.download::<f32>(self.logits.ptr, self.c.vocab)
    }

    /// whether `prefill` works on this model (the hybrid expert path)
    pub fn can_prefill(&self) -> bool {
        self.hyb.is_some()
    }

    /// the batched prefill's statistics so far (None before the first prefill)
    pub fn prefill_stats(&self) -> Option<&Stats> {
        self.pf.as_ref().map(|p| &p.stats)
    }

    /// the batched prefill's buffers, if made (to profile it or reset its statistics)
    pub fn prefill_buffers_mut(&mut self) -> Option<&mut Prefill> {
        self.pf.as_deref_mut()
    }

    /// free the batched prefill's buffers (the next `prefill` makes them again, sized to the VRAM free then)
    pub fn prefill_release(&mut self) -> Result<()> {
        self.tier_restore()?;
        self.g.sync_all()?;
        self.pf = None;
        self.ext_drop();
        self.pf_slab = None;
        Ok(())
    }

    /// the batched prefill's buffers (made now if needed, chunks of `chunk` tokens: replaces ones of another size)
    pub fn prefill_buffers(&mut self, chunk: usize) -> Result<&mut Prefill> {
        if self.pf.as_ref().is_none_or(|p| p.chunk != chunk) {
            // every stream (the side stream's copies too) done with the old buffers before they go
            self.prefill_release()?;
            let (pf, slab) = Prefill::new(self, chunk)?;
            self.ext_init(slab.ptr, slab.bytes)?;
            self.pf_slab = Some(slab);
            self.pf = Some(Box::new(pf));
        }
        Ok(self.pf.as_mut().unwrap())
    }
}
