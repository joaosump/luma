//! qwen4exp (Qwen3.8-Flash-Next) MTP draft layer: Strata v0.2.12's drafter (`MtpDrafter`, CUDA path), GPU-resident, for
//! speculative decoding. Kernels: kernels/qwen_mtp.cuh. Weights: Strata's runtime dir `strata-data/mtp/rt` (dense.bin /
//! dense.txt: the BF16 checkpoint's `mtp.*` tensors, projections Q8_0, hyper-connections and router BF16, norms F32 with
//! the Gemma `1 + w` folded in; experts.bin: 512 Q2_0 experts in Strata's blob layout) plus the main GGUF's
//! `token_embd.weight` and `output.weight` (Q6_K; the head restricted to a draft vocabulary).
//!
//! Cell convention (Strata `mtp.hpp`): MTP cell `c` pairs the main model's final residual at position `c` (after blk.47,
//! all 4 hyper-connection streams, BEFORE the output_hc mixer: [4][2560] f32) with the token at position `c + 1`, runs
//! at rope position `c`, writes its own K/V at cell `c` and predicts the token at `c + 2`. Chained draft `j >= 1` runs at
//! cell `c + j` on the drafter's OWN post-MoE residual (pre-mixer) and its previous draft.
//!
//! Per cell: `e = fc_embedding(rmsnorm(emb) * w)`; `R_s = fc_hidden(rmsnorm_10240(Rin) * w)_s + e` (one RMS over all
//! four streams, then the same matrix per stream); attention hyper-connection read -> `mixed`, `inject`; dense
//! attention (24 q / 2 kv heads x 256, q/k RMSNorm, NeoX rope on dims 0..63 with theta 1e7, scale 1/16, sigmoid output
//! gate, o_proj) over the drafter's own K/V (the last `window` cells; Strata's default 32768); MLP hyper-connection
//! (attention write `R += o * 2 sigmoid(inject / 4)` folded in) -> `mixed2`, `inject2`; MoE (softmax router over 512,
//! top 10 renormalized, Q2_0 experts, SwiGLU; shared expert scaled by `sigmoid(shared_expert_gate . mixed2)`); residual
//! write with `inject2`; the drafter's own final mixer; main `output.weight` rows of the draft vocabulary; greedy argmax
//! with probability `1 / sum exp(l - l_max)` over the subset.
//!
//! Use (one sequence; the caller owns positions):
//! - after prefilling prompt tokens `0..n`: `prefill(R rows 0..n-1, tokens 1..n, cell 0)` writes cells `0..n-2`
//!   (row `i` = final residual at position `i`, token `i` = the prompt token at `i + 1`);
//! - every round, with the verify window at positions `p..p+T` and `a` drafts accepted: `draft(R rows 0..=a of the
//!   window, [outv[0], .., outv[a]] (the main model's picks at those rows: the accepted drafts and the bonus token), p,
//!   n_max, min_p)`. It writes cells `p..=p+a` and drafts at cells `p+a, p+a+1, ..` (the first prompt round is
//!   `p = n - 1`, `a = 0`, tokens `[first sampled token]`).
//! - no rollback: draft cells past the accepted prefix are overwritten by the next round before anything reads them
//!   (a cell only attends to cells <= itself), so rejected drafts need no truncation and a new sequence needs no reset.
//!
//! `g.launch` must target the main stream (`set_aux(false)`): copies and graph launches use `g.stream`.
#![allow(clippy::too_many_arguments)]

use crate::formats::dequant_row;
use crate::gguf::{GType, Gguf};
use crate::gpu::{Arg, Buf, Event, Gpu, HostBuf, Kernel, check};
use crate::model::Mat;
use anyhow::{Context, Result, bail, ensure};
use cudarc::driver::sys as cu;
use std::collections::HashMap;
use std::io::Read;
use std::path::Path;

pub const N: usize = 2560;
pub const HCD: usize = 4 * N;
const LR: usize = 320;
const NH: usize = 24;
const HD: usize = 256;
const FF: usize = 640;
const NE: usize = 512;
const BLOB: usize = 1_382_400;
/// rows per catch-up / prefill batch (the GEMVs' MAXT)
pub const MAX_T: usize = 8;
const NB: usize = 128;
/// the largest attention window in cells (QM_NB * QM_CH in qwen_mtp.cuh)
pub const MAX_WINDOW: usize = NB * 256;
const PB: usize = 64;
/// Strata's default `--mtp-window`
pub const DEFAULT_WINDOW: usize = 32768;
/// drafts per round at most (out slots)
pub const MAX_DRAFTS: usize = 16;
const EPS: f32 = 1e-6;
const THETA: f32 = 1e7;

const KERNELS: &[&str] = &[
    "qm_emb", "qm_add_bcast", "qm_in_norm", "qm_hc_norm", "qm_hc_down", "qm_hc_up", "qm_kv_store", "qm_q_prep", "qm_attn_part", "qm_attn_merge", "qm_route",
    "qm_moe_gu", "qm_moe_down", "qm_pick", "qm_pick_commit", "qm_presence", "qs_topk_part", "qs_sample", "qm_q8_1", "qm_q8_2", "qm_q8_3", "qm_q8_4", "qm_q8_5", "qm_q8_6", "qm_q8_7", "qm_q8_8", "gemv_bf16_sk1", "gemv_q6p1",
    "qm_attn_part_g8", "qm_attn_merge_g8", "qm_emb_q8_q4", "qm_emb_q6_q4", "qm_add_bcast_q4", "qm_in_norm_q4", "qm_hc_norm_q4", "qm_hc_down_q4", "qm_hc_up_q4", "qm_route_256", "qm_moe_gu_q8_q4", "qm_moe_down_q8_q4",
];

// host staging (one pinned, device-mapped buffer): embedding rows and ctl words in a ring of SLOTS (prefill queues
// several batches before it syncs), then the mapped draft outputs
const SLOTS: usize = 16;
const EMB_SLOT: usize = MAX_T * N * 4;
const CTL_OFF: usize = SLOTS * EMB_SLOT;
const OUT_OFF: usize = CTL_OFF + SLOTS * 16;
const HOST_BYTES: usize = OUT_OFF + MAX_DRAFTS * 8;

/// Token ids the head is restricted to (Strata's `draft_vocab.bin` / `draft_vocab_en.bin`: raw little-endian int32).
pub struct DraftVocab {
    pub ids: Vec<u32>,
}

impl DraftVocab {
    pub fn load(path: &Path) -> Result<DraftVocab> {
        let b = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
        ensure!(b.len() % 4 == 0 && !b.is_empty(), "{}: not an int32 list", path.display());
        let ids: Vec<u32> = b.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).map(|v| v as u32).collect();
        ensure!(ids.iter().all(|&v| (v as i32) >= 0), "{}: negative id", path.display());
        Ok(DraftVocab { ids })
    }
    /// the whole vocabulary (Strata's STRATA_MTP_FULL_HEAD=1)
    pub fn full(n_vocab: usize) -> DraftVocab {
        DraftVocab { ids: (0..n_vocab as u32).collect() }
    }
}

/// Strata's sampler chain (sampler.cu): presence penalty -> top_k (1..=64) -> top_p -> min_p -> temperature -> one
/// Philox(seed, counter) draw, the counter being the POSITION of the row that picks (a window's row t at position pos0
/// + t uses pos0 + t), so a seed gives the same text whatever the drafts were. temperature <= 0: greedy. The presence
/// penalty (Strata's / llama.cpp's `penalty_present`) subtracts `presence_penalty` from the raw logit of every token
/// that occurs among the last `penalty_last_n` tokens of the reply (the prompt not counted, Strata #4590), once per
/// token (a boolean, not the count): `Picker::presence`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sampling {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub min_p: f32,
    pub seed: u64,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    /// the penalty window in reply tokens (Strata's server default 64; at most PENALTY_WINDOW_CAP)
    pub penalty_last_n: usize,
}

/// Strata's kPenaltyWindowCap
pub const PENALTY_WINDOW_CAP: usize = 4096;

impl Sampling {
    pub fn greedy() -> Sampling {
        Sampling {
            temperature: 0.0,
            top_k: 1,
            top_p: 1.0,
            min_p: 0.0,
            seed: 0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            penalty_last_n: 64,
        }
    }
    pub fn is_greedy(&self) -> bool {
        self.temperature <= 0.0
    }
    /// the top-k list width the kernels use: top_k 0 (off) is their widest, 64 (clamping it to 1 made it greedy)
    pub fn k(&self) -> usize {
        match self.top_k {
            _ if self.is_greedy() => 1,
            0 => 64,
            k => k.min(64),
        }
    }
    /// whether `Picker::presence` changes anything
    pub fn has_penalty(&self) -> bool {
        (self.presence_penalty != 0.0 || self.frequency_penalty != 0.0) && self.penalty_last_n > 0
    }
}

struct PickerScratch {
    /// lazily allocated pinned, device-mapped host buffer: [out (i32 * max_t) | prob (f32 * max_t) | pen staging]
    host: Option<(HostBuf, u64)>,
    seen: Vec<(u32, i32)>,
    seen_map: HashMap<u32, usize>,
    cnts_tmp: Vec<i32>,
}

/// Picks for `t` rows of logits on the device (qs_topk_part + qs_sample): row index and probability per row.
pub struct Picker {
    k_part: Kernel,
    k_part_bitonic: Option<Kernel>,
    k_sample: Kernel,
    k_sample_bitonic: Option<Kernel>,
    k_presence: Kernel,
    opt: bool,
    cand_v: Buf,
    cand_i: Buf,
    msum: Buf,
    out: Buf,
    prob: Buf,
    /// the presence + frequency penalty's per-row token lists: offsets [max_t + 1], ids, optional counts
    pen: Buf,
    max_t: usize,
    scratch: std::cell::RefCell<PickerScratch>,
}

const QS_NB: usize = 64;

impl Picker {
    fn prob_off(max_t: usize) -> usize {
        (max_t * 4).next_multiple_of(64)
    }

    fn pen_off(max_t: usize) -> usize {
        (Self::prob_off(max_t) + max_t * 4).next_multiple_of(256)
    }

    fn pen_words(max_t: usize) -> usize {
        max_t + 1 + 2 * max_t * PENALTY_WINDOW_CAP
    }

    fn ensure_host(sc: &mut PickerScratch, g: &Gpu, max_t: usize) -> Result<(*mut u8, u64)> {
        if sc.host.is_none() {
            let bytes = Self::pen_off(max_t) + Self::pen_words(max_t) * 4;
            let hb = HostBuf::new(bytes)?;
            let dev = hb.dev_ptr(g)?;
            sc.host = Some((hb, dev));
        }
        let (hb, dev) = sc.host.as_ref().unwrap();
        Ok((hb.host_ptr(), *dev))
    }

    pub fn new(g: &Gpu, max_t: usize) -> Result<Picker> {
        let opt = !std::env::var("QW_PICKER_OPT").is_ok_and(|v| v == "0");
        let bitonic = opt && !std::env::var("QW_PICKER_BITONIC").is_ok_and(|v| v == "0");
        Ok(Picker {
            k_part: g.kernel(if opt { "qs_topk_part_opt" } else { "qs_topk_part" })?,
            k_part_bitonic: if bitonic { Some(g.kernel("qs_topk_part_bitonic")?) } else { None },
            k_sample: g.kernel(if opt { "qs_sample_opt" } else { "qs_sample" })?,
            k_sample_bitonic: if bitonic { Some(g.kernel("qs_sample_bitonic")?) } else { None },
            k_presence: g.kernel("qs_presence")?,
            opt,
            cand_v: g.alloc(max_t * QS_NB * 64 * 4)?,
            cand_i: g.alloc(max_t * QS_NB * 64 * 4)?,
            msum: g.alloc(max_t * QS_NB * 2 * 4)?,
            out: g.alloc(max_t * 4)?,
            prob: g.alloc(max_t * 4)?,
            pen: g.alloc(Self::pen_words(max_t) * 4)?,
            max_t,
            scratch: std::cell::RefCell::new(PickerScratch {
                host: None,
                seen: Vec::with_capacity(64),
                seen_map: HashMap::new(),
                cnts_tmp: Vec::new(),
            }),
        })
    }

    /// Enqueue `s`'s presence penalty on rows 0..t of logits (`ld` floats apart), in place: row r follows the reply
    /// `hist` then `ext[..r]` (a verify window's drafts before it), and loses `presence_penalty` on each distinct token
    /// of that sequence's last `penalty_last_n`. A no-op without a penalty.
    pub fn presence(&self, g: &Gpu, logits: u64, ld: usize, t: usize, s: &Sampling, hist: &[u32], ext: &[u32]) -> Result<()> {
        if !s.has_penalty() {
            return Ok(());
        }
        self.presence_with_freq(g, logits, ld, t, s.presence_penalty, s.frequency_penalty, s.penalty_last_n, hist, ext)
    }

    /// Enqueue presence (`pres_pen`) and frequency (`freq_pen`) penalties on rows 0..t of logits (`ld` floats apart),
    /// in place, over each row's last `penalty_last_n` reply tokens (`hist` then `ext[..r]`). When `freq_pen == 0.0`,
    /// subtracts exact `pres_pen` (bit-exact to legacy presence-only).
    pub fn presence_with_freq(
        &self,
        g: &Gpu,
        logits: u64,
        ld: usize,
        t: usize,
        pres_pen: f32,
        freq_pen: f32,
        penalty_last_n: usize,
        hist: &[u32],
        ext: &[u32],
    ) -> Result<()> {
        if (pres_pen == 0.0 && freq_pen == 0.0) || penalty_last_n == 0 {
            return Ok(());
        }
        ensure!((1..=self.max_t).contains(&t) && ext.len() + 1 >= t, "presence: {t} rows, {} extra tokens", ext.len());
        let n = penalty_last_n.min(PENALTY_WINDOW_CAP);
        let mut sc_guard = self.scratch.borrow_mut();
        let sc = &mut *sc_guard;
        let (host_ptr, _) = Self::ensure_host(sc, g, self.max_t)?;
        let pen_off = Self::pen_off(self.max_t);
        let buf = unsafe { std::slice::from_raw_parts_mut(host_ptr.add(pen_off) as *mut i32, Self::pen_words(self.max_t)) };
        buf[0] = 0;
        let mut total = 0usize;
        let want_freq = freq_pen != 0.0;
        if want_freq {
            sc.cnts_tmp.clear();
        }
        for r in 0..t {
            let all = hist.len() + r;
            let from = all.saturating_sub(n);
            let span = all - from;
            sc.seen.clear();
            if span <= 64 {
                for i in from..all {
                    let tok = if i < hist.len() { hist[i] } else { ext[i - hist.len()] };
                    if let Some(e) = sc.seen.iter_mut().find(|e| e.0 == tok) {
                        e.1 += 1;
                    } else {
                        sc.seen.push((tok, 1));
                    }
                }
            } else {
                sc.seen_map.clear();
                for i in from..all {
                    let tok = if i < hist.len() { hist[i] } else { ext[i - hist.len()] };
                    if let Some(&idx) = sc.seen_map.get(&tok) {
                        sc.seen[idx].1 += 1;
                    } else {
                        let idx = sc.seen.len();
                        sc.seen_map.insert(tok, idx);
                        sc.seen.push((tok, 1));
                    }
                }
            }
            for &(tok, cnt) in &sc.seen {
                buf[t + 1 + total] = tok as i32;
                if want_freq {
                    sc.cnts_tmp.push(cnt);
                }
                total += 1;
            }
            buf[r + 1] = total as i32;
        }
        let n_words = if want_freq {
            buf[t + 1 + total..t + 1 + 2 * total].copy_from_slice(&sc.cnts_tmp);
            t + 1 + 2 * total
        } else {
            t + 1 + total
        };
        g.htod(self.pen.ptr, &buf[..n_words])?;
        let ids = self.pen.ptr + ((t + 1) * 4) as u64;
        let cnts = if want_freq { self.pen.ptr + ((t + 1 + total) * 4) as u64 } else { 0 };
        g.launch(
            self.k_presence,
            (t as u32, 1, 1),
            128,
            0,
            &[Arg::P(logits), Arg::I(ld as i32), Arg::P(self.pen.ptr), Arg::P(ids), Arg::P(cnts), Arg::F(pres_pen), Arg::F(freq_pen)],
        )
    }

    fn enqueue_to(
        &self,
        g: &Gpu,
        logits: u64,
        ld: usize,
        nv: usize,
        t: usize,
        s: &Sampling,
        ctr: u64,
        ctr_add: i32,
        out_ptr: u64,
        prob_ptr: u64,
        need_prob: bool,
    ) -> Result<()> {
        ensure!((1..=self.max_t).contains(&t) && nv <= QS_NB * 4096, "picker: {t} rows of {nv}");
        let k = s.k();
        let msum_ptr = if !self.opt || (s.is_greedy() && need_prob) { self.msum.ptr } else { 0 };
        let use_bitonic = msum_ptr == 0 && (2..=64).contains(&k);
        let k_part = if use_bitonic { self.k_part_bitonic.unwrap_or(self.k_part) } else { self.k_part };
        let k_sample = if use_bitonic { self.k_sample_bitonic.unwrap_or(self.k_sample) } else { self.k_sample };
        g.launch(
            k_part,
            (QS_NB as u32, t as u32, 1),
            256,
            0,
            &[Arg::P(logits), Arg::I(ld as i32), Arg::I(nv as i32), Arg::I(k as i32), Arg::P(self.cand_v.ptr), Arg::P(self.cand_i.ptr), Arg::P(msum_ptr)],
        )?;
        g.launch(
            k_sample,
            (t as u32, 1, 1),
            256,
            0,
            &[
                Arg::P(self.cand_v.ptr),
                Arg::P(self.cand_i.ptr),
                Arg::P(msum_ptr),
                Arg::I(k as i32),
                Arg::F(s.temperature),
                Arg::F(s.top_p),
                Arg::F(s.min_p),
                Arg::P(s.seed),
                Arg::P(ctr),
                Arg::I(ctr_add),
                Arg::P(out_ptr),
                Arg::P(prob_ptr),
            ],
        )
    }

    /// Enqueue the picks of rows 0..t (`ld` floats apart, `nv` logits each; nv <= 64 * 4096): row r's draw uses counter
    /// (*ctr or 0) + ctr_add + r. Results in `out_ptr()` (i32 index) / `prob_ptr()` (f32).
    pub fn enqueue(&self, g: &Gpu, logits: u64, ld: usize, nv: usize, t: usize, s: &Sampling, ctr: u64, ctr_add: i32) -> Result<()> {
        self.enqueue_to(g, logits, ld, nv, t, s, ctr, ctr_add, self.out.ptr, self.prob.ptr, true)
    }
    pub fn out_ptr(&self) -> u64 {
        self.out.ptr
    }
    pub fn prob_ptr(&self) -> u64 {
        self.prob.ptr
    }
    /// Enqueue, wait once, and write `(index, probability)` per row into `out[..t]`. When `need_prob == false`, skips
    /// the greedy softmax-denominator `expf` pass (writing `0.0` for `.1`).
    pub fn pick_into(&self, g: &Gpu, logits: u64, ld: usize, nv: usize, t: usize, s: &Sampling, counter0: usize, out: &mut [(u32, f32)], need_prob: bool) -> Result<()> {
        ensure!(out.len() >= t, "picker: out len {} < {t}", out.len());
        if self.opt {
            let (host_ptr, host_dev) = {
                let mut sc = self.scratch.borrow_mut();
                Self::ensure_host(&mut sc, g, self.max_t)?
            };
            let prob_off = Self::prob_off(self.max_t);
            let prob_dev = if need_prob { host_dev + prob_off as u64 } else { 0 };
            self.enqueue_to(g, logits, ld, nv, t, s, 0, counter0 as i32, host_dev, prob_dev, need_prob)?;
            g.sync()?;
            let o = unsafe { std::slice::from_raw_parts(host_ptr as *const i32, t) };
            if need_prob {
                let p = unsafe { std::slice::from_raw_parts(host_ptr.add(prob_off) as *const f32, t) };
                for i in 0..t {
                    out[i] = (o[i] as u32, p[i]);
                }
            } else {
                for i in 0..t {
                    out[i] = (o[i] as u32, 0.0);
                }
            }
            return Ok(());
        }
        self.enqueue(g, logits, ld, nv, t, s, 0, counter0 as i32)?;
        let o: Vec<i32> = g.download(self.out.ptr, t)?;
        let p: Vec<f32> = g.download(self.prob.ptr, t)?;
        for i in 0..t {
            out[i] = (o[i] as u32, p[i]);
        }
        Ok(())
    }
    /// enqueue, then wait and read (index, probability) per row
    pub fn pick(&self, g: &Gpu, logits: u64, ld: usize, nv: usize, t: usize, s: &Sampling, counter0: usize) -> Result<Vec<(u32, f32)>> {
        let mut res = vec![(0u32, 0.0f32); t];
        self.pick_into(g, logits, ld, nv, t, s, counter0, &mut res, true)?;
        Ok(res)
    }
}

/// One draft: the token and its probability under the drafter (softmax over the draft vocabulary).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Draft {
    pub token: u32,
    pub prob: f32,
}

/// Intermediate buffers of the last drafted row, for tests and debugging (`QwenMtp::probe`).
#[derive(Clone, Copy, Debug)]
pub enum Probe {
    /// the drafting row's residual [4][2560]: after the last draft, its post-MoE residual (the next step's input)
    Residual,
    /// the attention block's input (attention hyper-connection read) [2560]
    Mixed,
    /// the gated attention output before o_proj [6144]
    Attn,
    /// the MoE input [2560]
    Mixed2,
    /// the MoE output (routed + shared) [2560]
    MoeOut,
    /// the final mixer's output (the head's input) [2560]
    Sample,
    /// the draft-vocabulary logits [n_vocab_draft]
    Logits,
}

/// Q8_0 repacked for gemv_q8r: int8 [rows][k], then f16 scales [rows][k / 32]
struct Q8 {
    qs: Buf,
    d: Buf,
    rows: usize,
    k: usize,
}

struct Hc {
    norm: Buf,
    down: Buf,
    up: Buf,
    inj: Option<Buf>,
}

struct Graphs {
    rest: cu::CUgraphExec,
    step: cu::CUgraphExec,
}

#[derive(Clone, Copy)]
struct MtpCfg {
    n: usize,
    hcd: usize,
    lr: usize,
    nh: usize,
    g: usize,
    ff: usize,
    ne: usize,
    topk: usize,
    eps: f32,
    theta: f32,
    is_q4: bool,
}

impl MtpCfg {
    fn qwen38() -> Self {
        Self { n: N, hcd: HCD, lr: LR, nh: NH, g: 12, ff: FF, ne: NE, topk: 10, eps: EPS, theta: THETA, is_q4: false }
    }
}

enum MtpExperts {
    Q2Blob(Buf),
    Q8 { g: Q8, u: Q8, d: Q8 },
}

enum MtpHead {
    Q6K(Buf, Buf, Buf, Buf),
    Q8(Q8),
}

/// The draft layer on one GPU. The main GGUF (`load`'s `main`) must outlive it (host embedding rows are read from its
/// map, as `Mat` does everywhere).
pub struct QwenMtp {
    k: HashMap<&'static str, Kernel>,
    cfg: MtpCfg,
    window: usize,
    // weights
    fc_emb: Q8,
    fc_hid: Q8,
    kv_w: Q8,
    q_w: Q8,
    o_w: Q8,
    sh_gate: Q8,
    sh_up: Q8,
    sh_down: Q8,
    router: Buf,
    hc_attn: Hc,
    hc_mlp: Hc,
    hc_head: Hc,
    pre_emb: Buf,
    pre_hid: Buf,
    q_norm: Buf,
    k_norm: Buf,
    experts: MtpExperts,
    head: MtpHead,
    emb_ty: GType,
    emb_tab: Buf,
    vocab_dev: Buf,
    vocab: Vec<u32>,
    embd: Mat,
    // state
    kc: Buf,
    vc: Buf,
    ctl: Buf,
    part: Buf,
    // workspace
    emb_in: Buf,
    en: Buf,
    e: Buf,
    hn: Buf,
    r: Buf,
    xn: Buf,
    lo: Buf,
    inj: Buf,
    mixed: Buf,
    kv: Buf,
    qfull: Buf,
    qcur: Buf,
    pacc: Buf,
    pml: Buf,
    attn: Buf,
    bo: Buf,
    inj2: Buf,
    mixed2: Buf,
    rl: Buf,
    ids: Buf,
    wts: Buf,
    sg: Buf,
    h: Buf,
    y: Buf,
    sample: Buf,
    logits: Buf,
    host: HostBuf,
    out_dev: u64,
    slot: usize,
    j: usize,
    graphs: Option<Graphs>,
    /// QW_MTP_GRAPH (default on, 0 off): captured front(t) + dtod + rest per t in 1..=MAX_T, keyed on res0 pointer
    begin_graphs: [Option<(u64, cu::CUgraphExec)>; MAX_T],
    use_graphs: bool,
    use_begin_graphs: bool,
    /// the target's M-RoPE table (`QwenGpu::set_images`; 0: none, the rotary position is the cell): its rope reads it
    mtab: u64,
    /// None: greedy drafts (argmax); Some: coupled sampled drafts (Strata's STRATA_SPEC_COUPLED)
    sampling: Option<Sampling>,
    freq_pen: f32,
    picker: Picker,
    vram: usize,
    /// the presence penalty of coupled sampled drafts (`set_history`, qm_presence): token -> draft-vocabulary index (-1:
    /// not in it); on the device the reply's last tokens as indices ([0] = count), the round's drafts so far
    /// (qm_pick_commit), one flag per draft-vocabulary index (zero between calls)
    tok2sub: Vec<i32>,
    pen_hist: Buf,
    pen_drafts: Buf,
    /// the batched catch-up (`prefill` of many cells)
    batch: Batch,
    pen_flag: Buf,
}

/// dense.txt: `name kind rows cols offset bytes`
struct Dense {
    bin: Vec<u8>,
    idx: HashMap<String, (String, usize, usize, usize, usize)>,
}

impl Dense {
    fn open(dir: &Path) -> Result<Dense> {
        let txt = std::fs::read_to_string(dir.join("dense.txt")).context("read dense.txt")?;
        let bin = std::fs::read(dir.join("dense.bin")).context("read dense.bin")?;
        let mut idx = HashMap::new();
        for l in txt.lines().filter(|l| !l.trim().is_empty()) {
            let f: Vec<&str> = l.split_whitespace().collect();
            ensure!(f.len() == 6, "dense.txt: bad line {l:?}");
            let n = |i: usize| -> Result<usize> { f[i].parse::<usize>().with_context(|| format!("dense.txt: {l:?}")) };
            let (rows, cols, off, bytes) = (n(2)?, n(3)?, n(4)?, n(5)?);
            ensure!(off + bytes <= bin.len(), "dense.bin: {} runs past the end", f[0]);
            idx.insert(f[0].to_string(), (f[1].to_string(), rows, cols, off, bytes));
        }
        Ok(Dense { bin, idx })
    }
    /// bytes of `name`, checked against the kind and shape this module expects
    fn get(&self, name: &str, kind: &str, rows: usize, cols: usize) -> Result<&[u8]> {
        let (k, r, c, off, bytes) = self.idx.get(name).with_context(|| format!("dense.txt: no {name}"))?;
        ensure!(k == kind && *r == rows && *c == cols, "{name}: {k} {r}x{c}, want {kind} {rows}x{cols}");
        let want = match kind {
            "q8_0" => rows * cols / 32 * 34,
            "bf16" => rows * cols * 2,
            _ => rows * cols * 4,
        };
        ensure!(*bytes == want, "{name}: {bytes} bytes, want {want}");
        Ok(&self.bin[*off..off + bytes])
    }
}

fn repack_q8(raw: &[u8], rows: usize, k: usize) -> (Vec<u8>, Vec<u8>) {
    let nb = k / 32;
    let mut qs = vec![0u8; rows * k];
    let mut d = vec![0u8; rows * nb * 2];
    for b in 0..rows * nb {
        let blk = &raw[b * 34..b * 34 + 34];
        d[2 * b..2 * b + 2].copy_from_slice(&blk[..2]);
        qs[b * 32..b * 32 + 32].copy_from_slice(&blk[2..]);
    }
    (qs, d)
}

/// raw Q8_0 blocks (f16 scale, 32 int8) as f16 [rows][k] (each weight d * q rounded once)
fn q8_f16(g: &Gpu, raw: &[u8], rows: usize, k: usize) -> Result<Buf> {
    let w: Vec<u16> = raw[..rows * k / 32 * 34]
        .chunks_exact(34)
        .flat_map(|b| {
            let d = half::f16::from_le_bytes([b[0], b[1]]).to_f32();
            b[2..].iter().map(move |&q| half::f16::from_f32(d * q as i8 as f32).to_bits())
        })
        .collect();
    g.upload(&w)
}

/// cells per tensor-core pass of the drafter's batched catch-up, and the fewest cells it takes (`QwenMtp::prefill`)
const BR: usize = 128;
const BATCH_MIN: usize = 64;

/// The batched catch-up: f16 copies of the K/V path's weights for tensor-core GEMMs, workspace for BR rows (as the
/// T-row path's, f16 activations besides), the embedding rows' pinned staging (two slots: the host fills one while a
/// pass reads the other) and the passes' first cells
struct Batch {
    w_emb: Buf,
    w_hid: Buf,
    w_kv: Buf,
    emb_h: HostBuf,
    ev: [Event; 2],
    used: [bool; 2],
    emb: Buf,
    en: Buf,
    e: Buf,
    hn: Buf,
    r: Buf,
    xn: Buf,
    lo: Buf,
    inj: Buf,
    mixed: Buf,
    kv: Buf,
    x16: Buf,
    cells_h: HostBuf,
    cells: Buf,
    f16: Kernel,
}

const CELLS_MAX: usize = 4096;

impl Batch {
    fn new(g: &Gpu, cfg: &MtpCfg, emb: &[u8], hid: &[u8], kv: &[u8]) -> Result<Batch> {
        let f = |n: usize| g.alloc(n * 4);
        let (n, hcd, lr) = (cfg.n, cfg.hcd, cfg.lr);
        Ok(Batch {
            w_emb: q8_f16(g, emb, n, n)?,
            w_hid: q8_f16(g, hid, n, n)?,
            w_kv: q8_f16(g, kv, 1024, n)?,
            emb_h: HostBuf::new(2 * BR * n * 4)?,
            ev: [g.event()?, g.event()?],
            used: [false; 2],
            emb: f(BR * n)?,
            en: f(BR * n)?,
            e: f(BR * n)?,
            hn: f(BR * hcd)?,
            r: f(BR * hcd)?,
            xn: f(BR * hcd)?,
            lo: f(BR * lr)?,
            inj: f(BR * 4)?,
            mixed: f(BR * n)?,
            kv: f(BR * 1024)?,
            x16: g.alloc(4 * BR * n * 2)?,
            cells_h: HostBuf::new(CELLS_MAX * 4)?,
            cells: f(CELLS_MAX)?,
            f16: g.kernel("qwp_f32_f16")?,
        })
    }
}

fn q8(g: &Gpu, raw: &[u8], rows: usize, k: usize) -> Result<Q8> {
    let (qs, d) = repack_q8(raw, rows, k);
    Ok(Q8 { qs: g.upload(&qs)?, d: g.upload(&d)?, rows, k })
}

/// `repack_q8` with each row's int8 permuted for qm_q8_T: in 512-column groups, bytes 16 l + 4 j + e hold column
/// 128 j + 4 l + e (lane l's 16 weights), so a warp's activation loads are contiguous
fn q8_perm(g: &Gpu, raw: &[u8], rows: usize, k: usize) -> Result<Q8> {
    ensure!(k % 512 == 0, "q8_perm: {k} columns (a multiple of 512)");
    let (qs, d) = repack_q8(raw, rows, k);
    let mut p = vec![0u8; qs.len()];
    for (src, dst) in qs.chunks_exact(512).zip(p.chunks_exact_mut(512)) {
        for l in 0..32 {
            for j in 0..4 {
                for e in 0..4 {
                    dst[16 * l + 4 * j + e] = src[128 * j + 4 * l + e];
                }
            }
        }
    }
    Ok(Q8 { qs: g.upload(&p)?, d: g.upload(&d)?, rows, k })
}

/// Parallel `q8_perm` directly from selected rows of a Q8_0 `Mat` (used for Qwen4's draft head).
fn q8_perm_rows(g: &Gpu, mat: &Mat, ids: &[u32], k: usize) -> Result<Q8> {
    use rayon::prelude::*;
    ensure!(k % 512 == 0, "q8_perm_rows: {k} columns (a multiple of 512)");
    let rows = ids.len();
    let nb = k / 32;
    let mut p = vec![0u8; rows * k];
    let mut d = vec![0u8; rows * nb * 2];
    p.par_chunks_mut(k).zip(d.par_chunks_mut(nb * 2)).zip(ids.par_iter()).for_each(|((pr, dr), &id)| {
        let raw = mat.row(id as usize);
        for b in 0..nb {
            let blk = &raw[b * 34..b * 34 + 34];
            dr[2 * b..2 * b + 2].copy_from_slice(&blk[..2]);
        }
        for grp in 0..(k / 512) {
            let mut src = [0u8; 512];
            for sb in 0..16 {
                let b = grp * 16 + sb;
                src[sb * 32..sb * 32 + 32].copy_from_slice(&raw[b * 34 + 2..b * 34 + 34]);
            }
            let dst = &mut pr[grp * 512..(grp + 1) * 512];
            for l in 0..32 {
                for j in 0..4 {
                    for e in 0..4 {
                        dst[16 * l + 4 * j + e] = src[128 * j + 4 * l + e];
                    }
                }
            }
        }
    });
    Ok(Q8 { qs: g.upload(&p)?, d: g.upload(&d)?, rows, k })
}

/// Dequantize any GGUF 1D/2D tensor into contiguous BF16 (`Vec<u16>`, length `rows * cols`).
fn tensor_to_bf16(gg: &Gguf, name: &str, rows: usize, cols: usize) -> Result<Vec<u16>> {
    let t = gg.get(name)?;
    ensure!(t.n_rows() == rows && t.row_len() == cols, "{name}: {}x{}, want {rows}x{cols}", t.n_rows(), t.row_len());
    let mat = Mat::from_gguf(gg, t);
    let mut out = vec![0u16; rows * cols];
    let mut tmp = vec![0f32; cols];
    for r in 0..rows {
        dequant_row(t.ty, mat.row(r), &mut tmp);
        let dst = &mut out[r * cols..(r + 1) * cols];
        for (o, &v) in dst.iter_mut().zip(&tmp) {
            *o = half::bf16::from_f32(v).to_bits();
        }
    }
    Ok(out)
}

fn load_head_and_emb(g: &Gpu, main: &Gguf, vocab: &DraftVocab, n: usize) -> Result<(MtpHead, GType, Buf, Mat, Buf, Vec<i32>)> {
    use rayon::prelude::*;
    let ot = main.get("output.weight")?;
    ensure!(matches!(ot.ty, GType::Q6K | GType::Q8_0) && ot.row_len() == n, "output.weight: {:?} x{}, want Q6_K/Q8_0 rows of {n}", ot.ty, ot.row_len());
    let out_w = Mat::from_gguf(main, ot);
    let et = main.get("token_embd.weight")?;
    ensure!(matches!(et.ty, GType::Q6K | GType::Q8_0) && et.row_len() == n, "token_embd.weight: {:?} x{}, want Q6_K/Q8_0 rows of {n}", et.ty, et.row_len());
    let embd = Mat::from_gguf(main, et);
    let n_vocab = out_w.rows;
    ensure!(vocab.ids.iter().all(|&v| (v as usize) < n_vocab && (v as usize) < embd.rows), "draft vocabulary id past the model's vocabulary");
    let nv = vocab.ids.len();
    let head = match ot.ty {
        GType::Q6K => {
            let (mut lo, mut hi, mut sc, mut d) = (vec![0u8; nv * n / 2], vec![0u8; nv * n / 4], vec![0i8; nv * n / 16], vec![0u16; nv * n / 256]);
            lo.par_chunks_mut(n / 2).zip(hi.par_chunks_mut(n / 4)).zip(sc.par_chunks_mut(n / 16)).zip(d.par_chunks_mut(n / 256)).zip(vocab.ids.par_iter()).for_each(
                |((((lo, hi), sc), d), &id)| crate::q6::from_q6k(out_w.row(id as usize), lo, hi, sc, d),
            );
            MtpHead::Q6K(g.upload(&lo)?, g.upload(&hi)?, g.upload(&sc)?, g.upload(&d)?)
        }
        GType::Q8_0 => MtpHead::Q8(q8_perm_rows(g, &out_w, &vocab.ids, n)?),
        _ => unreachable!(),
    };
    let emb_tab = {
        let rb = embd.row_bytes();
        let mut t = vec![0u8; nv * rb];
        t.par_chunks_mut(rb).zip(vocab.ids.par_iter()).for_each(|(o, &id)| o.copy_from_slice(embd.row(id as usize)));
        g.upload(&t)?
    };
    let vocab_dev = g.upload(&vocab.ids.iter().map(|&v| v as i32).collect::<Vec<i32>>())?;
    let mut tok2sub = vec![-1i32; embd.rows];
    for (i, &id) in vocab.ids.iter().enumerate() {
        tok2sub[id as usize] = i as i32;
    }
    Ok((head, et.ty, emb_tab, embd, vocab_dev, tok2sub))
}

impl QwenMtp {
    fn build(
        g: &Gpu,
        k: HashMap<&'static str, Kernel>,
        cfg: MtpCfg,
        window: usize,
        free0: usize,
        fc_emb: Q8,
        fc_hid: Q8,
        kv_w: Q8,
        batch: Batch,
        q_w: Q8,
        o_w: Q8,
        sh_gate: Q8,
        sh_up: Q8,
        sh_down: Q8,
        router: Buf,
        hc_attn: Hc,
        hc_mlp: Hc,
        hc_head: Hc,
        pre_emb: Buf,
        pre_hid: Buf,
        q_norm: Buf,
        k_norm: Buf,
        experts: MtpExperts,
        head: MtpHead,
        emb_ty: GType,
        emb_tab: Buf,
        vocab_dev: Buf,
        vocab: Vec<u32>,
        embd: Mat,
        tok2sub: Vec<i32>,
    ) -> Result<QwenMtp> {
        let f = |n: usize| g.alloc(n * 4);
        let nv = vocab.len();
        let kvb = window * 2 * HD * 2;
        let host = HostBuf::new(HOST_BYTES)?;
        let out_dev = host.dev_ptr(g)? + OUT_OFF as u64;
        let use_graphs = std::env::var("LUMA_MTP_GRAPHS").map_or(true, |v| v != "0");
        let use_begin_graphs = use_graphs && !std::env::var("QW_MTP_GRAPH").is_ok_and(|v| v == "0");
        let mut m = QwenMtp {
            cfg,
            window,
            fc_emb,
            fc_hid,
            kv_w,
            q_w,
            o_w,
            sh_gate,
            sh_up,
            sh_down,
            router,
            hc_attn,
            hc_mlp,
            hc_head,
            pre_emb,
            pre_hid,
            q_norm,
            k_norm,
            experts,
            head,
            emb_ty,
            emb_tab,
            vocab_dev,
            vocab,
            embd,
            kc: g.alloc_zeroed(kvb)?,
            vc: g.alloc_zeroed(kvb)?,
            ctl: g.alloc_zeroed(32)?,
            part: f(PB * 3)?,
            emb_in: f(MAX_T * cfg.n)?,
            en: f(MAX_T * cfg.n)?,
            e: f(MAX_T * cfg.n)?,
            hn: f(MAX_T * cfg.hcd)?,
            r: f(MAX_T * cfg.hcd)?,
            xn: f(MAX_T * cfg.hcd)?,
            lo: f(MAX_T * cfg.lr)?,
            inj: f(MAX_T * 4)?,
            mixed: f(MAX_T * cfg.n)?,
            kv: f(MAX_T * 1024)?,
            qfull: f(cfg.nh * 2 * HD)?,
            qcur: f(cfg.nh * HD)?,
            pacc: f(2 * NB * cfg.g * HD)?,
            pml: f(2 * NB * cfg.g * 2)?,
            attn: f(cfg.nh * HD)?,
            bo: f(cfg.n)?,
            inj2: f(4)?,
            mixed2: f(cfg.n)?,
            rl: f(cfg.ne + 1)?,
            ids: f(cfg.topk)?,
            wts: f(cfg.topk)?,
            sg: f(1)?,
            h: f((cfg.topk + 1) * cfg.ff)?,
            y: f(cfg.n)?,
            sample: f(cfg.n)?,
            logits: f(nv)?,
            host,
            out_dev,
            slot: 0,
            j: 0,
            graphs: None,
            begin_graphs: [None; MAX_T],
            use_graphs,
            use_begin_graphs,
            mtab: 0,
            sampling: None,
            freq_pen: 0.0,
            picker: Picker::new(g, 1)?,
            vram: 0,
            k,
            tok2sub,
            pen_hist: f(1 + PENALTY_WINDOW_CAP)?,
            pen_drafts: f(MAX_DRAFTS)?,
            pen_flag: g.alloc_zeroed(nv * 4)?,
            batch,
        };
        g.sync()?;
        let (free1, _) = g.mem_info()?;
        m.vram = free0.saturating_sub(free1);
        Ok(m)
    }

    /// `rt`: Strata's runtime dir (dense.txt, dense.bin, experts.bin); `main`: a reader holding the main model's
    /// `token_embd.weight` and `output.weight` (Q6_K [2560, 248320]); `window`: attention cells (<= MAX_WINDOW).
    pub fn load(g: &Gpu, rt: &Path, main: &Gguf, vocab: DraftVocab, window: usize) -> Result<QwenMtp> {
        ensure!((16..=MAX_WINDOW).contains(&window) && window % 16 == 0, "mtp window {window} (a multiple of 16 up to {MAX_WINDOW})");
        let cfg = MtpCfg::qwen38();
        let mut k = HashMap::new();
        for &n in KERNELS {
            k.insert(n, g.kernel(n)?);
        }
        let (free0, _) = g.mem_info()?;
        let dn = Dense::open(rt)?;
        let q = |name: &str, rows: usize, cols: usize| -> Result<Q8> { q8_perm(g, dn.get(name, "q8_0", rows, cols)?, rows, cols) };
        let up = |name: &str, kind: &str, rows: usize, cols: usize| -> Result<Buf> { g.upload(dn.get(name, kind, rows, cols)?) };
        let fc_emb = q("fc_embedding.weight", N, N)?;
        let fc_hid = q("fc_hidden.weight", N, N)?;
        let kv_raw = [dn.get("self_attn.k_proj.weight", "q8_0", 512, N)?, dn.get("self_attn.v_proj.weight", "q8_0", 512, N)?].concat();
        let kv_w = q8_perm(g, &kv_raw, 1024, N)?;
        let batch = Batch::new(g, &cfg, dn.get("fc_embedding.weight", "q8_0", N, N)?, dn.get("fc_hidden.weight", "q8_0", N, N)?, &kv_raw)?;
        let q_w = q("self_attn.q_proj.weight", NH * 2 * HD, N)?;
        let o_w = q("self_attn.o_proj.weight", N, NH * HD)?;
        // the shared expert keeps the plain repack (qm_moe_gu / qm_moe_down read their own way)
        let qp = |name: &str, rows: usize, cols: usize| -> Result<Q8> { q8(g, dn.get(name, "q8_0", rows, cols)?, rows, cols) };
        let sh_gate = qp("mlp.shared_expert.gate_proj.weight", FF, N)?;
        let sh_up = qp("mlp.shared_expert.up_proj.weight", FF, N)?;
        let sh_down = qp("mlp.shared_expert.down_proj.weight", N, FF)?;
        // router rows 0..511 and the shared expert's scalar gate as row 512: one GEMV
        let router_raw = [dn.get("mlp.gate.weight", "bf16", NE, N)?, dn.get("mlp.shared_expert_gate.weight", "bf16", 1, N)?].concat();
        let router = g.upload(&router_raw)?;
        let hc = |p: &str, inj: bool| -> Result<Hc> {
            Ok(Hc {
                norm: up(&format!("{p}.hc_norm.weight"), "f32", 1, HCD)?,
                down: up(&format!("{p}.input_mix_weight_down.weight"), "bf16", LR, HCD)?,
                up: up(&format!("{p}.input_mix_weight_up.weight"), "bf16", HCD, LR)?,
                inj: if inj { Some(up(&format!("{p}.block_inject_weight.weight"), "bf16", 4, HCD)?) } else { None },
            })
        };
        let hc_attn = hc("attn_hyper_connection", true)?;
        let hc_mlp = hc("mlp_hyper_connection", true)?;
        let hc_head = hc("hyper_connection_mixer", false)?;
        let pre_emb = up("pre_fc_norm_embedding.weight", "f32", 1, N)?;
        let pre_hid = up("pre_fc_norm_hidden.weight", "f32", 1, HCD)?;
        let q_norm = up("self_attn.q_norm.weight", "f32", 1, HD)?;
        let k_norm = up("self_attn.k_norm.weight", "f32", 1, HD)?;
        drop(dn);

        // the 512 routed experts, streamed to VRAM in 64 MiB pieces
        let experts = {
            let path = rt.join("experts.bin");
            let mut f = std::fs::File::open(&path).with_context(|| format!("open {}", path.display()))?;
            let len = f.metadata()?.len() as usize;
            ensure!(len == NE * BLOB, "experts.bin: {len} bytes, want {}", NE * BLOB);
            let b = g.alloc(len)?;
            let mut piece = vec![0u8; 64 << 20];
            let mut off = 0;
            while off < len {
                let n = piece.len().min(len - off);
                f.read_exact(&mut piece[..n])?;
                g.htod_sync(b.ptr + off as u64, &piece[..n])?;
                off += n;
            }
            MtpExperts::Q2Blob(b)
        };

        let (head, emb_ty, emb_tab, embd, vocab_dev, tok2sub) = load_head_and_emb(g, main, &vocab, N)?;
        Self::build(
            g, k, cfg, window, free0, fc_emb, fc_hid, kv_w, batch, q_w, o_w, sh_gate, sh_up, sh_down, router, hc_attn, hc_mlp, hc_head,
            pre_emb, pre_hid, q_norm, k_norm, experts, head, emb_ty, emb_tab, vocab_dev, vocab.ids, embd, tok2sub,
        )
    }

    /// Embedded Qwen4-35B-A3B MTP layer stored in `blk.{n_layers}.*` of the main GGUF.
    pub fn load_embedded(g: &Gpu, main: &Gguf, vocab: DraftVocab, window: usize) -> Result<QwenMtp> {
        ensure!((16..=MAX_WINDOW).contains(&window) && window % 16 == 0, "mtp window {window} (a multiple of 16 up to {MAX_WINDOW})");
        let c = crate::qwen::Config::from_gguf(main)?;
        ensure!(
            c.nextn_layers >= 1 && c.dim == 2048 && c.hc == 4 && c.hc_rank == 256 && c.n_head == 16 && c.n_kv == 2 && c.inter == 512 && c.sh_inter == 512 && c.n_experts == 256 && c.n_used == 8,
            "embedded MTP requires Qwen4-35B-A3B shapes (got nextn={} dim={} nh={} ne={} ff={})",
            c.nextn_layers, c.dim, c.n_head, c.n_experts, c.inter
        );
        let cfg = MtpCfg {
            n: c.dim,
            hcd: c.hc * c.dim,
            lr: c.hc_rank,
            nh: c.n_head,
            g: c.n_head / c.n_kv,
            ff: c.inter,
            ne: c.n_experts,
            topk: c.n_used,
            eps: c.eps,
            theta: c.rope_base,
            is_q4: true,
        };
        let mut k = HashMap::new();
        for &n in KERNELS {
            k.insert(n, g.kernel(n)?);
        }
        let (free0, _) = g.mem_info()?;
        let blk = format!("blk.{}", c.n_layers);
        let req_q8 = |sub: &str, rows: usize, cols: usize| -> Result<&[u8]> {
            let name = format!("{blk}.{sub}");
            let t = main.get(&name)?;
            ensure!(t.ty == GType::Q8_0 && t.n_rows() == rows && t.row_len() == cols, "{name}: {:?} {}x{}, want Q8_0 {rows}x{cols}", t.ty, t.n_rows(), t.row_len());
            Ok(main.bytes(t))
        };
        let req_f32 = |sub: &str, len: usize| -> Result<Buf> {
            let name = format!("{blk}.{sub}");
            let v = crate::qwen::f32_tensor(main, &name)?;
            ensure!(v.len() == len, "{name}: {} floats, want {len}", v.len());
            g.upload(&v)
        };
        // Split eh_proj [4096, 2048] Q8_0 into fc_emb (cols 0..2048) and fc_hid (cols 2048..4096).
        let eh_raw = req_q8("nextn.eh_proj.weight", cfg.n, 2 * cfg.n)?;
        let half_rb = (cfg.n / 32) * 34;
        let full_rb = 2 * half_rb;
        let mut emb_raw = vec![0u8; cfg.n * half_rb];
        let mut hid_raw = vec![0u8; cfg.n * half_rb];
        for r in 0..cfg.n {
            emb_raw[r * half_rb..(r + 1) * half_rb].copy_from_slice(&eh_raw[r * full_rb..r * full_rb + half_rb]);
            hid_raw[r * half_rb..(r + 1) * half_rb].copy_from_slice(&eh_raw[r * full_rb + half_rb..(r + 1) * full_rb]);
        }
        let fc_emb = q8_perm(g, &emb_raw, cfg.n, cfg.n)?;
        let fc_hid = q8_perm(g, &hid_raw, cfg.n, cfg.n)?;
        let kv_raw = [req_q8("attn_k.weight", 512, cfg.n)?, req_q8("attn_v.weight", 512, cfg.n)?].concat();
        let kv_w = q8_perm(g, &kv_raw, 1024, cfg.n)?;
        let batch = Batch::new(g, &cfg, &emb_raw, &hid_raw, &kv_raw)?;
        let q_w = q8_perm(g, req_q8("attn_q.weight", cfg.nh * 2 * HD, cfg.n)?, cfg.nh * 2 * HD, cfg.n)?;
        let o_w = q8_perm(g, req_q8("attn_output.weight", cfg.n, cfg.nh * HD)?, cfg.n, cfg.nh * HD)?;
        let sh_gate = q8(g, req_q8("ffn_gate_shexp.weight", cfg.ff, cfg.n)?, cfg.ff, cfg.n)?;
        let sh_up = q8(g, req_q8("ffn_up_shexp.weight", cfg.ff, cfg.n)?, cfg.ff, cfg.n)?;
        let sh_down = q8(g, req_q8("ffn_down_shexp.weight", cfg.n, cfg.ff)?, cfg.n, cfg.ff)?;

        // Router [256, 2048] + shared expert gate [1, 2048] as BF16 [257, 2048]
        let mut router_bf16 = tensor_to_bf16(main, &format!("{blk}.ffn_gate_inp.weight"), cfg.ne, cfg.n)?;
        router_bf16.extend_from_slice(&tensor_to_bf16(main, &format!("{blk}.ffn_gate_inp_shexp.weight"), 1, cfg.n)?);
        let router = g.upload(&router_bf16)?;

        let hc_fused = |prefix: &str| -> Result<Hc> {
            let norm = req_f32(&format!("{prefix}_norm.weight"), cfg.hcd)?;
            let di = tensor_to_bf16(main, &format!("{blk}.{prefix}_down_inject.weight"), cfg.lr + 4, cfg.hcd)?;
            let down = g.upload(&di[..cfg.lr * cfg.hcd])?;
            let inj = Some(g.upload(&di[cfg.lr * cfg.hcd..])?);
            let up_v = tensor_to_bf16(main, &format!("{blk}.{prefix}_up.weight"), cfg.hcd, cfg.lr)?;
            Ok(Hc { norm, down, up: g.upload(&up_v)?, inj })
        };
        let hc_attn = hc_fused("hc_attn")?;
        let hc_mlp = hc_fused("hc_ffn")?;
        let hc_head = Hc {
            norm: req_f32("nextn.hc_head_norm.weight", cfg.hcd)?,
            down: g.upload(&tensor_to_bf16(main, &format!("{blk}.nextn.hc_head_down.weight"), cfg.lr, cfg.hcd)?)?,
            up: g.upload(&tensor_to_bf16(main, &format!("{blk}.nextn.hc_head_up.weight"), cfg.hcd, cfg.lr)?)?,
            inj: None,
        };
        let pre_emb = req_f32("nextn.enorm.weight", cfg.n)?;
        let pre_hid = req_f32("nextn.hnorm.weight", cfg.hcd)?;
        let q_norm = req_f32("attn_q_norm.weight", HD)?;
        let k_norm = req_f32("attn_k_norm.weight", HD)?;

        let experts = MtpExperts::Q8 {
            g: q8(g, req_q8("ffn_gate_exps.weight", cfg.ne * cfg.ff, cfg.n)?, cfg.ne * cfg.ff, cfg.n)?,
            u: q8(g, req_q8("ffn_up_exps.weight", cfg.ne * cfg.ff, cfg.n)?, cfg.ne * cfg.ff, cfg.n)?,
            d: q8(g, req_q8("ffn_down_exps.weight", cfg.ne * cfg.n, cfg.ff)?, cfg.ne * cfg.n, cfg.ff)?,
        };
        let (head, emb_ty, emb_tab, embd, vocab_dev, tok2sub) = load_head_and_emb(g, main, &vocab, cfg.n)?;
        Self::build(
            g, k, cfg, window, free0, fc_emb, fc_hid, kv_w, batch, q_w, o_w, sh_gate, sh_up, sh_down, router, hc_attn, hc_mlp, hc_head,
            pre_emb, pre_hid, q_norm, k_norm, experts, head, emb_ty, emb_tab, vocab_dev, vocab.ids, embd, tok2sub,
        )
    }

    /// Greedy drafts (None, the default) or coupled sampled drafts: the drafter samples its own distribution with the
    /// target's chain and the uniform the target will draw for the row that verifies the draft (Strata's
    /// `--coupled-draft`); a draft's probability is then the pick's probability under that chain.
    pub fn set_sampling(&mut self, s: Option<Sampling>) {
        let next = s.filter(|s| !s.is_greedy());
        let next_fp = next.map_or(0.0, |x| x.frequency_penalty);
        if next != self.sampling || next_fp.to_bits() != self.freq_pen.to_bits() {
            self.sampling = next;
            self.freq_pen = next_fp;
            self.drop_graphs();
        }
    }

    /// Optional frequency penalty for coupled sampled drafts (0.0 disables, bit-exact to presence-only).
    pub fn set_frequency_penalty(&mut self, fp: f32) {
        if fp.to_bits() != self.freq_pen.to_bits() {
            self.freq_pen = fp;
            self.drop_graphs();
        }
    }

    fn has_any_penalty(&self, s: &Sampling) -> bool {
        (s.presence_penalty != 0.0 || self.freq_pen != 0.0) && s.penalty_last_n > 0
    }

    /// The reply so far (the presence penalty's history) before a round of coupled sampled drafts: draft j loses the
    /// penalty on the distinct tokens among the last `penalty_last_n` of the reply and the round's drafts 0 .. j, as the
    /// target row that verifies it (`Picker::presence`). A no-op without a penalty.
    pub fn set_history(&self, g: &Gpu, hist: &[u32]) -> Result<()> {
        let Some(s) = self.sampling.filter(|s| self.has_any_penalty(s)) else { return Ok(()) };
        let h = &hist[hist.len().saturating_sub(s.penalty_last_n.min(PENALTY_WINDOW_CAP))..];
        let mut buf: Vec<i32> = Vec::with_capacity(h.len() + 1);
        buf.push(h.len() as i32);
        buf.extend(h.iter().map(|&t| self.tok2sub.get(t as usize).copied().unwrap_or(-1)));
        // pageable source: the copy is staged before the call returns
        g.htod(self.pen_hist.ptr, &buf)
    }

    fn drop_graphs(&mut self) {
        if let Some(gr) = self.graphs.take() {
            unsafe {
                cu::cuGraphExecDestroy(gr.rest);
                cu::cuGraphExecDestroy(gr.step);
            }
        }
        for slot in &mut self.begin_graphs {
            if let Some((_, exec)) = slot.take() {
                unsafe { cu::cuGraphExecDestroy(exec) };
            }
        }
    }

    /// The target's M-RoPE table (image input), which the drafter's rope reads at its cells like the target's: set once
    /// after the load; the captured graphs hold the address, so a change drops them.
    pub fn set_mrope(&mut self, mtab: u64) {
        if mtab != self.mtab {
            self.drop_graphs();
            self.mtab = mtab;
        }
    }

    /// [server] What the first prompt and round would make, made at load (after the target's `QwenGpu::warm`): the
    /// drafts' graphs as the sampling stands (greedy until a request sets one) and the batched catch-up's GEMM
    /// kernels, loaded by products of its workspace (every pass writes it before reading it) at 1, 2, 4 .. BR rows.
    /// Nothing runs on the caches or the drafter's state.
    pub fn warm(&mut self, g: &Gpu) -> Result<()> {
        if self.use_graphs {
            self.ensure_graphs(g)?;
        }
        if !std::env::var("QW_MTP_BATCH").is_ok_and(|v| v == "0") {
            let b = &self.batch;
            let n = self.cfg.n;
            for t in (0..).map(|i: u32| 1usize << i).take_while(|&t| t <= BR) {
                g.gemm_f16(b.x16.ptr, b.w_emb.ptr, b.e.ptr, t, n, n, n)?;
                g.gemm_f16(b.x16.ptr, b.w_hid.ptr, b.r.ptr, 4 * t, n, n, n)?;
                g.gemm_f16(b.x16.ptr, b.w_kv.ptr, b.kv.ptr, t, n, 1024, 1024)?;
            }
        }
        g.sync()
    }

    /// VRAM taken by `load` (weights, K/V ring of `window` cells, workspace)
    pub fn vram_bytes(&self) -> usize {
        self.vram
    }

    pub fn vocab(&self) -> &[u32] {
        &self.vocab
    }

    pub fn window(&self) -> usize {
        self.window
    }

    pub fn dim(&self) -> usize {
        self.cfg.n
    }

    pub fn hcd(&self) -> usize {
        self.cfg.hcd
    }

    /// The K / V ring of the attention window (position-indexed like the main model's caches; a prefix cache parks it
    /// with a conversation)
    pub fn cache_regions(&self) -> [(u64, usize); 2] {
        [(self.kc.ptr, self.kc.bytes), (self.vc.ptr, self.vc.bytes)]
    }

    /// K/V only for cells `cell0 ..`: row `i` of `rows` (device, [n][4][dim] f32) is the main model's final residual at
    /// position `cell0 + i` and `tokens[i]` the token at `cell0 + i + 1`. Any length (batches of MAX_T; BATCH_MIN or
    /// more cells batched on tensor cores unless QW_MTP_BATCH=0).
    pub fn prefill(&mut self, g: &Gpu, rows: u64, tokens: &[u32], cell0: usize) -> Result<()> {
        ensure!(!g.on_aux(), "qwen_mtp: launches must target the main stream");
        if tokens.len() >= BATCH_MIN && !std::env::var("QW_MTP_BATCH").is_ok_and(|v| v == "0") {
            return self.prefill_batched(g, rows, tokens, cell0);
        }
        let hcd = self.cfg.hcd;
        for (ci, chunk) in tokens.chunks(MAX_T).enumerate() {
            let c0 = cell0 + ci * MAX_T;
            self.stage(g, chunk, [0, c0 as i32, 0, 0])?;
            self.front(g, rows + (ci * MAX_T * hcd * 4) as u64, chunk.len(), self.emb_in.ptr, self.ctl.ptr + 4)?;
        }
        Ok(())
    }

    /// `prefill` of many cells: the T-row front in passes of BR rows, its GEMVs as tensor-core GEMMs on f16 copies of
    /// the weights (the cells round slightly differently from the GEMV path's: drafts only), the next pass's embedding
    /// rows dequantized on the host meanwhile. ~30 us a cell by the T-row path at 262,144 cells (q242).
    fn prefill_batched(&mut self, g: &Gpu, rows: u64, tokens: &[u32], cell0: usize) -> Result<()> {
        let cfg = self.cfg;
        let (n, hcd, lr) = (cfg.n, cfg.hcd, cfg.lr);
        let emb_ty = self.emb_ty;
        let b = &mut self.batch;
        let np = tokens.len().div_ceil(BR);
        ensure!(np <= CELLS_MAX, "qwen_mtp: {} cells in one batched catch-up", tokens.len());
        // the passes' first cells (the last call's passes are done reading them: a sync)
        g.sync()?;
        b.used = [false; 2];
        let cells = b.cells_h.as_mut_slice::<i32>();
        for p in 0..np {
            cells[p] = (cell0 + p * BR) as i32;
        }
        g.htod(b.cells.ptr, &cells[..np])?;
        for p in 0..np {
            let (p0, t) = (p * BR, BR.min(tokens.len() - p * BR));
            let s = p % 2;
            if b.used[s] {
                g.event_sync(b.ev[s])?;
            }
            let emb = unsafe { std::slice::from_raw_parts_mut((b.emb_h.host_ptr() as *mut f32).add(s * BR * n), t * n) };
            {
                use rayon::prelude::*;
                let embd = &self.embd;
                ensure!(tokens[p0..p0 + t].iter().all(|&tok| (tok as usize) < embd.rows), "qwen_mtp: a token past the vocabulary");
                emb.par_chunks_mut(n).zip(&tokens[p0..p0 + t]).for_each(|(o, &tok)| dequant_row(emb_ty, embd.row(tok as usize), o));
            }
            g.htod(b.emb.ptr, &emb[..])?;
            g.record(b.ev[s], false)?;
            b.used[s] = true;
            let tt = t as u32;
            let rin = rows + (p0 * hcd * 4) as u64;
            g.launch(
                self.k[if cfg.is_q4 { "qm_in_norm_q4" } else { "qm_in_norm" }],
                (if cfg.is_q4 { 5 } else { 2 }, tt, 1),
                1024,
                0,
                &[Arg::P(b.emb.ptr), Arg::P(self.pre_emb.ptr), Arg::P(b.en.ptr), Arg::P(rin), Arg::P(self.pre_hid.ptr), Arg::P(b.hn.ptr), Arg::F(cfg.eps)],
            )?;
            let half = |x: u64, rows_n: usize| g.launch(b.f16, ((n as u32).div_ceil(256), rows_n as u32, 1), 256, 0, &[Arg::P(x), Arg::I(n as i32), Arg::P(b.x16.ptr), Arg::I(n as i32), Arg::I(n as i32)]);
            half(b.en.ptr, t)?;
            g.gemm_f16(b.x16.ptr, b.w_emb.ptr, b.e.ptr, t, n, n, n)?;
            half(b.hn.ptr, 4 * t)?;
            g.gemm_f16(b.x16.ptr, b.w_hid.ptr, b.r.ptr, 4 * t, n, n, n)?;
            g.launch(self.k[if cfg.is_q4 { "qm_add_bcast_q4" } else { "qm_add_bcast" }], ((hcd / 256) as u32, tt, 1), 256, 0, &[Arg::P(b.r.ptr), Arg::P(b.e.ptr)])?;
            let hc = &self.hc_attn;
            g.launch(self.k[if cfg.is_q4 { "qm_hc_norm_q4" } else { "qm_hc_norm" }], (4, tt, 1), 1024, 0, &[Arg::P(b.r.ptr), Arg::P(0), Arg::P(0), Arg::I(0), Arg::P(hc.norm.ptr), Arg::P(b.xn.ptr), Arg::F(cfg.eps)])?;
            let wi = hc.inj.as_ref().map_or(0, |w| w.ptr);
            let hr = lr as u32 + if wi != 0 { 4 } else { 0 };
            g.launch(self.k[if cfg.is_q4 { "qm_hc_down_q4" } else { "qm_hc_down" }], (hr, tt, 1), 256, 0, &[Arg::P(b.xn.ptr), Arg::P(hc.down.ptr), Arg::P(wi), Arg::P(b.lo.ptr), Arg::P(b.inj.ptr)])?;
            g.launch(self.k[if cfg.is_q4 { "qm_hc_up_q4" } else { "qm_hc_up" }], ((n / 8) as u32, tt, 1), 256, 0, &[Arg::P(b.lo.ptr), Arg::P(hc.up.ptr), Arg::P(b.xn.ptr), Arg::P(b.mixed.ptr)])?;
            half(b.mixed.ptr, t)?;
            g.gemm_f16(b.x16.ptr, b.w_kv.ptr, b.kv.ptr, t, n, 1024, 1024)?;
            g.launch(
                self.k["qm_kv_store"],
                (2, tt, 1),
                256,
                0,
                &[Arg::P(b.kv.ptr), Arg::P(self.k_norm.ptr), Arg::P(b.cells.ptr + (p * 4) as u64), Arg::P(self.kc.ptr), Arg::P(self.vc.ptr), Arg::I(self.window as i32), Arg::F(cfg.eps), Arg::F(cfg.theta), Arg::P(self.mtab)],
            )?;
        }
        Ok(())
    }

    fn begin_body(&self, g: &Gpu, rows: u64, t: usize) -> Result<()> {
        self.front(g, rows, t, self.emb_in.ptr, self.ctl.ptr + 4)?;
        if t > 1 {
            // the drafting row's intermediates into row 0 (the rest of the layer and the chain read row 0)
            let l = (t - 1) as u64;
            let (n, hcd) = (self.cfg.n, self.cfg.hcd);
            g.dtod(self.r.ptr, self.r.ptr + l * (hcd * 4) as u64, hcd * 4)?;
            g.dtod(self.mixed.ptr, self.mixed.ptr + l * (n * 4) as u64, n * 4)?;
            g.dtod(self.inj.ptr, self.inj.ptr + l * 16, 16)?;
        }
        self.rest(g)
    }

    /// Catch-up and the first draft of a round: K/V for cells `cell0 .. cell0 + T` (row `i` of `rows`: final residual at
    /// position `cell0 + i`; `tokens[i]`: the token at `cell0 + i + 1`), then the full layer on the last row: draft 0, the
    /// predicted token at `cell0 + T + 1`. T = tokens.len() in 1..=MAX_T.
    pub fn begin(&mut self, g: &Gpu, rows: u64, tokens: &[u32], cell0: usize) -> Result<Draft> {
        ensure!(!g.on_aux(), "qwen_mtp: launches must target the main stream");
        let t = tokens.len();
        ensure!((1..=MAX_T).contains(&t), "qwen_mtp: {t} catch-up rows (1..={MAX_T})");
        self.stage(g, tokens, [(cell0 + t - 1) as i32, cell0 as i32, 0, 0])?;
        let out = unsafe { std::slice::from_raw_parts_mut(self.host.host_ptr().add(OUT_OFF) as *mut i32, 2 * MAX_DRAFTS) };
        out.fill(-1);
        if self.use_begin_graphs {
            let exec = match self.begin_graphs[t - 1] {
                Some((r, e)) if r == rows => e,
                _ => {
                    if let Some((_, old)) = self.begin_graphs[t - 1].take() {
                        g.sync()?;
                        unsafe { cu::cuGraphExecDestroy(old) };
                    }
                    let e = self.capture(g, || self.begin_body(g, rows, t))?;
                    self.begin_graphs[t - 1] = Some((rows, e));
                    e
                }
            };
            unsafe { check(cu::cuGraphLaunch(exec, g.stream), "cuGraphLaunch")? };
        } else {
            self.front(g, rows, t, self.emb_in.ptr, self.ctl.ptr + 4)?;
            if t > 1 {
                // the drafting row's intermediates into row 0 (the rest of the layer and the chain read row 0)
                let l = (t - 1) as u64;
                let (n, hcd) = (self.cfg.n, self.cfg.hcd);
                g.dtod(self.r.ptr, self.r.ptr + l * (hcd * 4) as u64, hcd * 4)?;
                g.dtod(self.mixed.ptr, self.mixed.ptr + l * (n * 4) as u64, n * 4)?;
                g.dtod(self.inj.ptr, self.inj.ptr + l * 16, 16)?;
            }
            if self.use_graphs {
                self.ensure_graphs(g)?;
                unsafe { check(cu::cuGraphLaunch(self.graphs.as_ref().unwrap().rest, g.stream), "cuGraphLaunch")? };
            } else {
                self.rest(g)?;
            }
        }
        self.j = 1;
        let d = self.poll(g, 0)?;
        // poll() confirmed every earlier copy on g.stream (including stage()'s) has landed, so the staging ring is idle
        self.slot = 0;
        Ok(d)
    }

    /// The next chained draft (after `begin` or `next`): one cell further, on the drafter's own residual and its last
    /// draft.
    pub fn next(&mut self, g: &Gpu) -> Result<Draft> {
        ensure!(self.j >= 1 && self.j < MAX_DRAFTS, "qwen_mtp: next() needs begin() and at most {MAX_DRAFTS} drafts");
        if self.use_graphs {
            self.ensure_graphs(g)?;
            unsafe { check(cu::cuGraphLaunch(self.graphs.as_ref().unwrap().step, g.stream), "cuGraphLaunch")? };
        } else {
            self.step(g)?;
        }
        let j = self.j;
        self.j += 1;
        self.poll(g, j)
    }

    /// A round (Strata's `--spec-min-p` rule): `begin`, then chained drafts while the last one's probability is at least
    /// `min_p`, at most `n_max` drafts (>= 1). Returns every draft made; Strata verifies the leading drafts whose
    /// probability is >= min_p (`choose_window`), so the last one may fall below it.
    pub fn draft(&mut self, g: &Gpu, rows: u64, tokens: &[u32], cell0: usize, n_max: usize, min_p: f32) -> Result<Vec<Draft>> {
        ensure!((1..=MAX_DRAFTS).contains(&n_max), "qwen_mtp: n_max {n_max} (1..={MAX_DRAFTS}); K/V without drafts: prefill");
        let mut v = Vec::with_capacity(n_max);
        v.push(self.begin(g, rows, tokens, cell0)?);
        while v.len() < n_max && v[v.len() - 1].prob >= min_p {
            v.push(self.next(g)?);
        }
        Ok(v)
    }

    /// An intermediate of the last drafted row (synchronizes)
    pub fn probe(&self, g: &Gpu, p: Probe) -> Result<Vec<f32>> {
        let (b, n) = match p {
            Probe::Residual => (&self.r, self.cfg.hcd),
            Probe::Mixed => (&self.mixed, self.cfg.n),
            Probe::Attn => (&self.attn, self.cfg.nh * HD),
            Probe::Mixed2 => (&self.mixed2, self.cfg.n),
            Probe::MoeOut => (&self.y, self.cfg.n),
            Probe::Sample => (&self.sample, self.cfg.n),
            Probe::Logits => (&self.logits, self.vocab.len()),
        };
        g.download(b.ptr, n)
    }

    // ---------------------------------------------------------------- internals

    /// host embedding rows of `tokens` and the ctl words into the next staging slot, copied to emb_in / ctl
    fn stage(&mut self, g: &Gpu, tokens: &[u32], ctl: [i32; 4]) -> Result<()> {
        if self.slot == SLOTS {
            g.sync()?; // the ring's earlier copies have landed
            self.slot = 0;
        }
        let s = self.slot;
        self.slot += 1;
        let n = self.cfg.n;
        let emb = unsafe { std::slice::from_raw_parts_mut(self.host.host_ptr().add(s * EMB_SLOT) as *mut f32, tokens.len() * n) };
        for (o, &tok) in emb.chunks_exact_mut(n).zip(tokens) {
            ensure!((tok as usize) < self.embd.rows, "qwen_mtp: token {tok} past the vocabulary");
            dequant_row(self.emb_ty, self.embd.row(tok as usize), o);
        }
        let c = unsafe { std::slice::from_raw_parts_mut(self.host.host_ptr().add(CTL_OFF + s * 16) as *mut i32, 4) };
        c.copy_from_slice(&ctl);
        g.htod(self.emb_in.ptr, &emb[..])?;
        g.htod(self.ctl.ptr, &c[..])
    }

    /// y[i][rows] = W x[i] for t (1..=8) rows of x, ldx floats apart
    fn gemv(&self, g: &Gpu, w: &Q8, x: u64, y: u64, t: usize, ldx: usize) -> Result<()> {
        const NAMES: [&str; 8] = ["qm_q8_1", "qm_q8_2", "qm_q8_3", "qm_q8_4", "qm_q8_5", "qm_q8_6", "qm_q8_7", "qm_q8_8"];
        g.launch(self.k[NAMES[t - 1]], ((w.rows as u32).div_ceil(4), 1, 1), 128, 0, &[Arg::P(w.qs.ptr), Arg::P(w.d.ptr), Arg::P(x), Arg::P(y), Arg::I(w.rows as i32), Arg::I(w.k as i32), Arg::I(ldx as i32)])
    }

    /// hyper-connection read of `t` rows of `rr` (apply: first R += bo * 2 sigmoid(inj_prev / 4)) -> mixed, inject
    fn hc_read(&self, g: &Gpu, hc: &Hc, rr: u64, bo: u64, inj_prev: u64, apply: bool, t: usize, inj_out: u64, mixed: u64) -> Result<()> {
        let t = t as u32;
        let q4 = self.cfg.is_q4;
        g.launch(self.k[if q4 { "qm_hc_norm_q4" } else { "qm_hc_norm" }], (4, t, 1), 1024, 0, &[Arg::P(rr), Arg::P(bo), Arg::P(inj_prev), Arg::I(apply as i32), Arg::P(hc.norm.ptr), Arg::P(self.xn.ptr), Arg::F(self.cfg.eps)])?;
        let wi = hc.inj.as_ref().map_or(0, |b| b.ptr);
        let rows = self.cfg.lr as u32 + if wi != 0 { 4 } else { 0 };
        g.launch(self.k[if q4 { "qm_hc_down_q4" } else { "qm_hc_down" }], (rows, t, 1), 256, 0, &[Arg::P(self.xn.ptr), Arg::P(hc.down.ptr), Arg::P(wi), Arg::P(self.lo.ptr), Arg::P(inj_out)])?;
        g.launch(self.k[if q4 { "qm_hc_up_q4" } else { "qm_hc_up" }], ((self.cfg.n / 8) as u32, t, 1), 256, 0, &[Arg::P(self.lo.ptr), Arg::P(hc.up.ptr), Arg::P(self.xn.ptr), Arg::P(mixed)])
    }

    /// the layer's front for `t` rows: the two input branches, the attention hyper-connection read, K/V into the ring at
    /// cells cellp[0] + i. Leaves R, mixed, inject per row.
    fn front(&self, g: &Gpu, rin: u64, t: usize, emb: u64, cellp: u64) -> Result<()> {
        let tt = t as u32;
        let cfg = self.cfg;
        g.launch(
            self.k[if cfg.is_q4 { "qm_in_norm_q4" } else { "qm_in_norm" }],
            (if cfg.is_q4 { 5 } else { 2 }, tt, 1),
            1024,
            0,
            &[Arg::P(emb), Arg::P(self.pre_emb.ptr), Arg::P(self.en.ptr), Arg::P(rin), Arg::P(self.pre_hid.ptr), Arg::P(self.hn.ptr), Arg::F(cfg.eps)],
        )?;
        self.gemv(g, &self.fc_emb, self.en.ptr, self.e.ptr, t, cfg.n)?;
        for c in (0..4 * t).step_by(MAX_T) {
            let off = (c * cfg.n * 4) as u64;
            self.gemv(g, &self.fc_hid, self.hn.ptr + off, self.r.ptr + off, MAX_T.min(4 * t - c), cfg.n)?;
        }
        g.launch(self.k[if cfg.is_q4 { "qm_add_bcast_q4" } else { "qm_add_bcast" }], ((cfg.hcd / 256) as u32, tt, 1), 256, 0, &[Arg::P(self.r.ptr), Arg::P(self.e.ptr)])?;
        self.hc_read(g, &self.hc_attn, self.r.ptr, 0, 0, false, t, self.inj.ptr, self.mixed.ptr)?;
        self.gemv(g, &self.kv_w, self.mixed.ptr, self.kv.ptr, t, cfg.n)?;
        g.launch(
            self.k["qm_kv_store"],
            (2, tt, 1),
            256,
            0,
            &[Arg::P(self.kv.ptr), Arg::P(self.k_norm.ptr), Arg::P(cellp), Arg::P(self.kc.ptr), Arg::P(self.vc.ptr), Arg::I(self.window as i32), Arg::F(cfg.eps), Arg::F(cfg.theta), Arg::P(self.mtab)],
        )
    }

    /// the rest of the layer on row 0 at cell ctl[0]: attention, MoE, final mixer, head, pick
    fn rest(&self, g: &Gpu) -> Result<()> {
        let w = self.window as i32;
        let cfg = self.cfg;
        self.gemv(g, &self.q_w, self.mixed.ptr, self.qfull.ptr, 1, cfg.n)?;
        g.launch(self.k["qm_q_prep"], (cfg.nh as u32, 1, 1), 256, 0, &[Arg::P(self.qfull.ptr), Arg::P(self.q_norm.ptr), Arg::P(self.ctl.ptr), Arg::P(self.qcur.ptr), Arg::F(cfg.eps), Arg::F(cfg.theta), Arg::P(self.mtab)])?;
        g.launch(self.k[if cfg.is_q4 { "qm_attn_part_g8" } else { "qm_attn_part" }], (NB as u32, 2, 1), 256, 0, &[Arg::P(self.qcur.ptr), Arg::P(self.kc.ptr), Arg::P(self.vc.ptr), Arg::P(self.ctl.ptr), Arg::I(w), Arg::P(self.pacc.ptr), Arg::P(self.pml.ptr)])?;
        g.launch(self.k[if cfg.is_q4 { "qm_attn_merge_g8" } else { "qm_attn_merge" }], (cfg.nh as u32, 4, 1), 64, 0, &[Arg::P(self.pacc.ptr), Arg::P(self.pml.ptr), Arg::P(self.qfull.ptr), Arg::P(self.ctl.ptr), Arg::I(w), Arg::P(self.attn.ptr)])?;
        self.gemv(g, &self.o_w, self.attn.ptr, self.bo.ptr, 1, cfg.nh * HD)?;
        self.hc_read(g, &self.hc_mlp, self.r.ptr, self.bo.ptr, self.inj.ptr, true, 1, self.inj2.ptr, self.mixed2.ptr)?;
        g.launch(self.k["gemv_bf16_sk1"], ((cfg.ne + 1) as u32, 1, 1), 128, 0, &[Arg::P(self.router.ptr), Arg::P(self.mixed2.ptr), Arg::P(self.rl.ptr), Arg::I((cfg.ne + 1) as i32), Arg::I(cfg.n as i32)])?;
        g.launch(self.k[if cfg.is_q4 { "qm_route_256" } else { "qm_route" }], (1, 1, 1), 32, 0, &[Arg::P(self.rl.ptr), Arg::P(self.ids.ptr), Arg::P(self.wts.ptr), Arg::P(self.sg.ptr)])?;
        let (sg, su, sd) = (&self.sh_gate, &self.sh_up, &self.sh_down);
        match &self.experts {
            MtpExperts::Q2Blob(experts) => {
                g.launch(
                    self.k["qm_moe_gu"],
                    ((cfg.ff / 16) as u32, (cfg.topk + 1) as u32, 1),
                    128,
                    0,
                    &[Arg::P(experts.ptr), Arg::P(self.ids.ptr), Arg::P(sg.qs.ptr), Arg::P(sg.d.ptr), Arg::P(su.qs.ptr), Arg::P(su.d.ptr), Arg::P(self.mixed2.ptr), Arg::P(self.h.ptr)],
                )?;
                g.launch(
                    self.k["qm_moe_down"],
                    ((cfg.n / 16) as u32, 1, 1),
                    256,
                    0,
                    &[Arg::P(experts.ptr), Arg::P(self.ids.ptr), Arg::P(self.wts.ptr), Arg::P(self.sg.ptr), Arg::P(sd.qs.ptr), Arg::P(sd.d.ptr), Arg::P(self.h.ptr), Arg::P(self.y.ptr)],
                )?;
            }
            MtpExperts::Q8 { g: eg, u: eu, d: ed } => {
                g.launch(
                    self.k["qm_moe_gu_q8_q4"],
                    ((cfg.ff / 16) as u32, (cfg.topk + 1) as u32, 1),
                    128,
                    0,
                    &[
                        Arg::P(eg.qs.ptr), Arg::P(eg.d.ptr), Arg::P(eu.qs.ptr), Arg::P(eu.d.ptr),
                        Arg::P(self.ids.ptr),
                        Arg::P(sg.qs.ptr), Arg::P(sg.d.ptr), Arg::P(su.qs.ptr), Arg::P(su.d.ptr),
                        Arg::P(self.mixed2.ptr), Arg::P(self.h.ptr),
                    ],
                )?;
                g.launch(
                    self.k["qm_moe_down_q8_q4"],
                    ((cfg.n / 16) as u32, 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(ed.qs.ptr), Arg::P(ed.d.ptr),
                        Arg::P(self.ids.ptr), Arg::P(self.wts.ptr), Arg::P(self.sg.ptr),
                        Arg::P(sd.qs.ptr), Arg::P(sd.d.ptr),
                        Arg::P(self.h.ptr), Arg::P(self.y.ptr),
                    ],
                )?;
            }
        }
        self.hc_read(g, &self.hc_head, self.r.ptr, self.y.ptr, self.inj2.ptr, true, 1, 0, self.sample.ptr)?;
        let nv = self.vocab.len();
        match &self.head {
            MtpHead::Q6K(lo, hi, sc, d) => {
                g.launch(self.k["gemv_q6p1"], ((nv as u32).div_ceil(8), 1, 1), 128, 0, &[Arg::P(lo.ptr), Arg::P(self.sample.ptr), Arg::P(self.logits.ptr), Arg::I(nv as i32), Arg::I(cfg.n as i32), Arg::P(hi.ptr), Arg::P(sc.ptr), Arg::P(d.ptr)])?;
            }
            MtpHead::Q8(hq8) => {
                self.gemv(g, hq8, self.sample.ptr, self.logits.ptr, 1, cfg.n)?;
            }
        }
        match &self.sampling {
            None => g.launch(self.k["qm_pick"], (PB as u32, 1, 1), 256, 0, &[Arg::P(self.logits.ptr), Arg::I(nv as i32), Arg::P(self.vocab_dev.ptr), Arg::P(self.ctl.ptr), Arg::P(self.part.ptr), Arg::P(self.out_dev)]),
            Some(s) => {
                if self.has_any_penalty(s) {
                    let n = s.penalty_last_n.min(PENALTY_WINDOW_CAP) as i32;
                    g.launch(
                        self.k["qm_presence"],
                        (1, 1, 1),
                        256,
                        0,
                        &[
                            Arg::P(self.logits.ptr),
                            Arg::P(self.pen_hist.ptr),
                            Arg::P(self.pen_drafts.ptr),
                            Arg::P(self.ctl.ptr),
                            Arg::I(n),
                            Arg::F(s.presence_penalty),
                            Arg::F(self.freq_pen),
                            Arg::P(self.pen_flag.ptr),
                        ],
                    )?;
                }
                // the draft at cell c is verified by the target's row at position c + 1: the same uniform
                self.picker.enqueue(g, self.logits.ptr, nv, nv, 1, s, self.ctl.ptr, 1)?;
                g.launch(
                    self.k["qm_pick_commit"],
                    (1, 1, 1),
                    1,
                    0,
                    &[Arg::P(self.picker.out_ptr()), Arg::P(self.picker.prob_ptr()), Arg::P(self.vocab_dev.ptr), Arg::P(self.ctl.ptr), Arg::P(self.out_dev), Arg::P(self.pen_drafts.ptr)],
                )
            }
        }
    }

    /// a chained draft: the last draft's embedding, the front on row 0 at cell ctl[0] (from the own residual), the rest
    fn step(&self, g: &Gpu) -> Result<()> {
        let emb_k = if !self.cfg.is_q4 {
            "qm_emb"
        } else if self.emb_ty == GType::Q8_0 {
            "qm_emb_q8_q4"
        } else {
            "qm_emb_q6_q4"
        };
        g.launch(self.k[emb_k], ((self.cfg.n / 256) as u32, 1, 1), 256, 0, &[Arg::P(self.emb_tab.ptr), Arg::P(self.ctl.ptr), Arg::P(self.emb_in.ptr)])?;
        self.front(g, self.r.ptr, 1, self.emb_in.ptr, self.ctl.ptr)?;
        self.rest(g)
    }

    fn capture(&self, g: &Gpu, f: impl FnOnce() -> Result<()>) -> Result<cu::CUgraphExec> {
        unsafe {
            check(cu::cuStreamBeginCapture_v2(g.stream, cu::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL), "cuStreamBeginCapture")?;
            let r = f();
            let mut graph = std::ptr::null_mut();
            let e = cu::cuStreamEndCapture(g.stream, &mut graph);
            r?;
            check(e, "cuStreamEndCapture")?;
            let mut exec = std::ptr::null_mut();
            let ie = cu::cuGraphInstantiateWithFlags(&mut exec, graph, 0);
            cu::cuGraphDestroy(graph);
            check(ie, "cuGraphInstantiate")?;
            Ok(exec)
        }
    }

    fn ensure_graphs(&mut self, g: &Gpu) -> Result<()> {
        if self.graphs.is_none() {
            let rest = self.capture(g, || self.rest(g))?;
            let step = self.capture(g, || self.step(g))?;
            self.graphs = Some(Graphs { rest, step });
        }
        Ok(())
    }

    /// wait for draft j in the mapped outputs (spinning: one draft is ~0.1-0.3 ms)
    fn poll(&self, g: &Gpu, j: usize) -> Result<Draft> {
        let out = unsafe { self.host.host_ptr().add(OUT_OFF) as *const i32 };
        let mut spins = 0u32;
        loop {
            let tok = unsafe { std::ptr::read_volatile(out.add(2 * j)) };
            if tok >= 0 {
                std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
                let prob = f32::from_bits(unsafe { std::ptr::read_volatile(out.add(2 * j + 1)) } as u32);
                return Ok(Draft { token: tok as u32, prob });
            }
            spins = spins.wrapping_add(1);
            if spins % 4096 == 0 {
                g.bind();
                match unsafe { cu::cuStreamQuery(g.stream) } {
                    cu::CUresult::CUDA_ERROR_NOT_READY => {}
                    cu::CUresult::CUDA_SUCCESS => {
                        if unsafe { std::ptr::read_volatile(out.add(2 * j)) } < 0 {
                            bail!("qwen_mtp: the stream is idle but draft {j} was not written");
                        }
                    }
                    r => check(r, "qwen_mtp draft")?,
                }
            }
            std::hint::spin_loop();
        }
    }
}

impl Drop for QwenMtp {
    fn drop(&mut self) {
        self.drop_graphs();
    }
}

#[cfg(test)]
mod tests {
    use super::Sampling;

    /// top_k 0 is "off" (`--top-k`'s and the requests' meaning): the kernels' widest list, not a greedy pick
    #[test]
    fn top_k_zero_is_the_widest_list() {
        let s = Sampling { temperature: 1.0, top_k: 0, ..Sampling::greedy() };
        assert_eq!(s.k(), 64);
        assert_eq!(Sampling { top_k: 20, ..s }.k(), 20);
        assert_eq!(Sampling { top_k: 1000, ..s }.k(), 64);
        assert_eq!(Sampling { temperature: 0.0, ..s }.k(), 1);
    }
}
