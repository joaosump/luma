//! The adaptive VRAM tier for the hybrid experts, after Strata v0.2.12's (MIT; program/generate.cpp `adapt`, Plan v0.3
//! P6): the store follows the text. Every committed position's picks add 1 to their expert's count; at a boundary
//! the most-counted non-resident experts of each layer replace the least-counted resident ones of that layer when
//! they lead by at least `min_gain` (at most `max_swaps` per boundary, by gain), and the counts decay.
//!
//! Exactness: a GPU-resident expert rounds differently from the CPU's, so which experts serve a row must be a function
//! of the row's position alone, the same for plain decoding and every speculative window split:
//! - Boundaries are the multiples of `epoch`. The swaps of boundary B are decided from the counts of the committed
//!   positions before B - lag, when the first pass that starts at or past B - lag is staged (lag >= MAXT - 1: every
//!   pass with a row at or past B starts after that, and every position before B - lag is committed by then).
//! - An incoming expert serves the rows at positions >= B, the one it replaces the rows < B (per-row residency:
//!   experts.rs `enable_rows`, the CPU worker's `Shared::on_cpu`); within one pass both can be on the GPU.
//! - The incoming expert goes into a free region (`spares` of the coldest loaded slots are emptied when the tier arms,
//!   the replaced experts' slots return once no pass can need them: released at the first pass starting at or past B,
//!   and free for the decisions of boundaries >= B + lag only, so the pool a decision sees is the same however the
//!   positions were split into passes). No free region large enough: the swap is skipped.
//! - Its raw matrices DMA from the registered CPU arena (which holds every expert) and are repacked into the region on
//!   a background stream; a pass with a row at or past B waits for that boundary's copies (an event), usually long done.
//! `tier_restore` puts the store back as loaded (the prefill's lent slots and resident experts assume it); the tier
//! arms again at the next pass.
//!
//! The extension (`Ext`, opt-in, with or without the tier): between prompts the batched prefill's buffers (1.4 GB at chunks of
//! 4096) hold the next experts of the load's ranking, resident from a fixed position after the prompt.
use super::{QwenGpu, hybrid};
use crate::gpu::{Buf, Event};
use anyhow::{Context, Result, ensure};
use cudarc::driver::sys as cu;
use std::collections::{BTreeSet, HashMap, VecDeque};
use std::sync::atomic::Ordering;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TierCfg {
    /// positions between boundaries
    pub epoch: usize,
    /// a boundary's swaps use the counts of the positions before it minus this. Under MAXT - 1 a speculative window
    /// stops before the first boundary past p + lag (`QwenGpu::window_cap`: its counts would include the window's own
    /// rows). Before `0a56700` lag 7 (the documented minimum then) could depend on the window split: a boundary decided
    /// at the pass starting at it left its victims in the store for the next boundary's decision (tier_decide)
    pub lag: usize,
    /// copies (swaps and fills) per boundary at most
    pub max_swaps: usize,
    /// loaded slots (the coldest) emptied for incoming experts when the tier arms
    pub spares: usize,
    /// free regions kept for swaps (in transit until their victims' regions return); the ones beyond take the best
    /// candidates without a victim (fills). >= spares: no fills
    pub reserve: usize,
    /// the counts are multiplied by this after each boundary
    pub decay: f32,
    /// a candidate needs at least this count ...
    pub min_use: f32,
    /// ... and at least this much more than the resident expert it replaces
    pub min_gain: f32,
    /// the counts start from the picks of the prompt's last `seed` positions (batched prefill; 0: from zero)
    pub seed: usize,
    /// diagnostics: every swap also copies its raw matrices into a scratch buffer (1) and/or repacks them into a scratch
    /// region (2), on the background stream: the copies' own cost with the same text and residency; 4: every pass
    /// waits for all enqueued copies before it starts (the per-layer copy waits out of the picture)
    pub diag: u32,
    /// between prompts the prefill buffers' VRAM (as QW_EXT's extension, which it excludes) is free regions too: fills
    /// put the text's hottest experts there
    pub slab: bool,
    /// fills (copies without a victim) per boundary at most: the slab's first boundaries would otherwise copy
    /// max_swaps experts each (~0.7 GB) and the pass reaching that boundary waits for them (45-69 ms rounds)
    pub max_fills: usize,
    /// NOT position-exact (spec != plain while the GPU's and the CPU's expert arithmetic differ): `tier_async`. The
    /// boundaries B <= p are decided at the pass starting at p from every committed position (no lag), victims
    /// leave at once, and an incoming expert serves from the first pass after its copy landed (no pass waits); `lag`
    /// is then how long a victim stays out of the candidates.
    pub asynch: bool,
}

/// What a swap and a CPU pick cost, RTX 3090 + 9950X (14 CPU threads), 15 GiB of experts in VRAM: plain decoding with the
/// tier on and off (cmp-b1, 209- and 3,845-token prompts, all three sampling sets) fits ms per token = CPU picks x
/// PICK_MS + swaps x SWAP_MS (PICK_MS is also the CPU pool's measured time per expert, 27.5 us).
pub const PICK_MS: f32 = 0.0282;
pub const SWAP_MS: f32 = 0.144;

impl TierCfg {
    /// The tier rule: a swap must win back its own cost in CPU picks. A count is about the expert's picks over the
    /// counts' horizon (epoch / (1 - decay) positions), so a candidate needs a lead of SWAP_MS / PICK_MS (5.1) picks.
    /// The counts are the decode's own (no prompt seed: a 20,000-token document prompt's picks, even scaled to the
    /// horizon, made the tier swap in experts the reply did not use, 97 -> 129 CPU picks per token). In the trace
    /// simulator (spec2/sim3.py) the rule cut the modelled ms per token by 33% on the 209-token prompt (whose text the
    /// loaded store fits worst) and by 6% on the 3,845-token one (which it fits well: 0.9 swaps per token instead of 8).
    pub fn auto() -> TierCfg {
        TierCfg { epoch: 8, lag: 12, max_swaps: 64, spares: 192, reserve: 192, decay: 0.5, min_use: 1.0, min_gain: SWAP_MS / PICK_MS, seed: 0, diag: 0, slab: false, max_fills: 64, asynch: false }
    }

    /// "auto" (`auto()`), or "epoch[/lag[/max_swaps[/spares[/decay[/min_use[/min_gain[/seed[/reserve[/diag[/slab[/max_fills[/asynch]]]]]]]]]]]]",
    /// defaults 4 / 12 / 32 / 128 / 0.5 / 1 / SWAP_MS / PICK_MS / 4096 / spares / 0 / 0 / max_swaps / 0
    pub fn parse(s: &str) -> Result<TierCfg> {
        if s == "auto" {
            return Ok(TierCfg::auto());
        }
        let v: Vec<&str> = s.split('/').collect();
        let f = |i: usize, d: f32| -> Result<f32> { v.get(i).map_or(Ok(d), |x| x.parse::<f32>().with_context(|| format!("tier spec {s:?}"))) };
        let c = TierCfg {
            epoch: f(0, 4.0)? as usize,
            lag: f(1, 12.0)? as usize,
            max_swaps: f(2, 32.0)? as usize,
            spares: f(3, 128.0)? as usize,
            reserve: f(8, f(3, 128.0)?)? as usize,
            decay: f(4, 0.5)?,
            min_use: f(5, 1.0)?,
            min_gain: f(6, SWAP_MS / PICK_MS)?,
            seed: f(7, 4096.0)? as usize,
            diag: f(9, 0.0)? as u32,
            slab: f(10, 0.0)? != 0.0,
            max_fills: f(11, f(2, 32.0)?)? as usize,
            asynch: f(12, 0.0)? != 0.0,
        };
        ensure!(c.epoch >= 1 && (0.0..=1.0).contains(&c.decay), "tier spec {s:?}: epoch >= 1, decay in 0..1");
        Ok(c)
    }
}

impl std::fmt::Display for TierCfg {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}/{}/{}/{}/{}/{}/{}/{}", self.epoch, self.lag, self.max_swaps, self.spares, self.decay, self.min_use, self.min_gain, self.seed)?;
        // the optional fields up to the last one that differs from its default
        let n = if self.asynch {
            5
        } else if self.max_fills != self.max_swaps {
            4
        } else if self.slab {
            3
        } else if self.diag != 0 {
            2
        } else {
            (self.reserve != self.spares) as usize
        };
        let opt = [self.reserve.to_string(), self.diag.to_string(), (self.slab as u8).to_string(), self.max_fills.to_string(), (self.asynch as u8).to_string()];
        for o in &opt[..n] {
            write!(f, "/{o}")?;
        }
        Ok(())
    }
}

/// copies (swaps, and fills: without a victim), boundaries, and the host seconds the tier's bookkeeping and enqueues took
#[derive(Clone, Copy, Debug, Default)]
pub struct TierStats {
    pub swaps: u64,
    pub fills: u64,
    pub skipped: u64,
    pub boundaries: u64,
    pub secs: f64,
    /// of `secs`: the decisions (tier_decide / tier_async, the due copies enqueued) and the tables' upload before the
    /// pass, and the deferred copies enqueued after it (`tier_flush`: overlaps the pass)
    pub decide_secs: f64,
    pub upload_secs: f64,
    pub flush_secs: f64,
}

/// The prefill buffers' VRAM between prompts (`QwenGpu::prefill`'s slab): the experts that follow the resident ones
/// in the load's ranking (`Hybrid::ext_rank`) as many as fit, resident from position b0 = the prompt's end (or the
/// first pass after a reset) + EXT_LAG on, so plain and speculative decoding use them for the same rows. They upload
/// from the registered arena on the background stream, EXT_FEED per pass from the first pass after the prompt; the
/// first pass with a row at or past b0 enqueues the rest and waits for the copies. `tier_restore` (every prefill,
/// reset, `set_tier`) takes them out again. Opt-in (QW_EXT=1): it cut the verify round at the 3,845-token prompt by
/// 3.6% (CPU picks per round -25%), but its uploads cost plain and speculative decoding at 119k ~2.5% (64 tokens), and
/// the short-prompt texts it changes (GPU vs CPU rounding) moved acceptance by more than it saved (spec2 g2, v).
pub(crate) struct Ext {
    start: u64,
    bytes: usize,
    /// one expert's raw gate | up | down
    stage: Buf,
    armed: bool,
    b0: usize,
    /// the end of the last prompt (the next arming's start)
    hint: Option<usize>,
    /// in the store; still to upload (layer, expert, region)
    placed: Vec<(usize, usize)>,
    todo: VecDeque<(usize, usize, u64)>,
    /// the uploads' end on the background stream
    ready: Option<Event>,
}

/// positions between the prompt's end and the extension's experts' first row; experts uploaded per pass before that
const EXT_LAG: usize = 32;
const EXT_FEED: usize = 128;

impl Tier {
    /// [layer] the copy sequence the next pass's layer waits for (staged in dp)
    pub(super) fn need(&self) -> &[u32] {
        &self.need
    }
}

pub(crate) struct Tier {
    cfg: TierCfg,
    armed: bool,
    /// decayed counts [layer * E + e]; the prompt's counts for the next arming (`tier_set_seed`)
    usage: Vec<f32>,
    seed: Option<Vec<f32>>,
    /// (B, layer * E + e): experts that left at B, no candidates for the decisions of boundaries < B + lag (until then
    /// whether one was released yet depends on how the positions were split into passes)
    recent: Vec<(usize, usize)>,
    /// the committed positions' picks not counted yet ([layer][k] each), from position `fold`, plus recycled buffers
    fifo: VecDeque<Vec<i32>>,
    fifo_pool: Vec<Vec<i32>>,
    fold: usize,
    /// the next boundary to decide
    next_b: usize,
    /// (B, layer, e): resident experts that serve the rows before B only, still in their regions
    leaving: Vec<(usize, usize, usize)>,
    /// (B, region): regions their experts left at B, free for the decisions of boundaries >= B + lag
    limbo: Vec<(usize, u64)>,
    /// free regions (capacity, start); every region's capacity (its loaded slot's bytes)
    free: BTreeSet<(usize, u64)>,
    pub(super) caps: HashMap<u64, usize>,
    /// (B, sequence, layers): boundaries whose copies are enqueued (each layer's flagged with the sequence when it
    /// lands) and no pass has reached yet; `need` [layer]: the sequence the next pass's layer waits for (staged in dp)
    pend: Vec<(usize, u32, Vec<usize>)>,
    need: Vec<u32>,
    /// TierCfg::asynch: each decision's copies (an event after them on the background stream) and its incoming experts
    /// [layer * E + e], in stream order
    pending: Vec<(Event, Vec<usize>)>,
    /// (B, [(region, layer, e)]): copies of boundaries the staged pass does not reach, decided with it and enqueued
    /// after it (`tier_flush`)
    deferred: Vec<(usize, Vec<(u64, usize, usize)>)>,
    /// one expert's raw gate | up | down (256-byte aligned parts)
    stage: Buf,
    /// TierCfg::diag's scratch buffers (raw copy, repacked region)
    scratch: Option<(Buf, Buf)>,
    /// TierCfg::slab: the prefill buffers' VRAM [start, start + bytes) carved into regions while armed
    slab: Option<(u64, usize)>,
    /// QW_TIER_OVERLAP (default on, 0 off): decide boundaries b >= p + t inside `tier_flush` (while the pass runs)
    overlap: bool,
    /// staged pass (p, t) whose non-due boundaries `tier_flush` will decide
    flush_pos: Option<(usize, usize)>,
    /// reusable scratch for `tier_decide_upto` (zero per-boundary heap allocs)
    sc_recent: Vec<bool>,
    sc_cands: Vec<Vec<(f32, usize)>>,
    sc_victs: Vec<Vec<(f32, usize)>>,
    sc_taken: Vec<usize>,
    sc_fills: Vec<(f32, usize, usize)>,
    sc_swaps: Vec<(f32, usize, usize, Option<usize>)>,
    sc_moves: Vec<(f32, usize, usize, Option<usize>)>,
    sc_gone: Vec<(usize, usize, usize)>,
    stats: TierStats,
}

impl QwenGpu<'_> {
    /// The extension in the prefill buffers' VRAM [start, start + bytes) (`Ext`) with QW_EXT=1.
    pub(super) fn ext_init(&mut self, start: u64, bytes: usize) -> Result<()> {
        let rowpos = self.dp() + 32;
        let nl = self.c.n_layers;
        let Some(hy) = self.hyb.as_mut() else { return Ok(()) };
        hy.ext = None;
        if !std::env::var("QW_EXT").is_ok_and(|v| v == "1") || !hy.store.as_ref().is_some_and(|s| s.is_fast()) {
            return Ok(());
        }
        let fresh = hy.store.as_mut().unwrap().enable_rows(&self.g, rowpos)?;
        if hy.bg.is_none() {
            hy.bg = Some(self.g.bg_stream()?);
        }
        let stage = self.g.alloc((0..nl).map(|l| hy.need(l)).max().unwrap_or(256))?;
        hy.ext = Some(Ext { start, bytes, stage, armed: false, b0: 0, hint: None, placed: vec![], todo: VecDeque::new(), ready: None });
        if fresh {
            // the graphs captured so far launch quant_act without the row table
            self.g.sync()?;
            self.graphs.clear();
        }
        Ok(())
    }

    /// a prompt ended at `pos`: the extension's next arming counts from there
    pub(super) fn ext_hint(&mut self, pos: usize) {
        if let Some(x) = self.hyb.as_mut().and_then(|h| h.ext.as_mut()) {
            x.hint = Some(pos);
        }
    }

    /// whether the extension's or the tier's experts may be in the prefill buffers
    pub(super) fn ext_armed(&self) -> bool {
        self.hyb.as_ref().is_some_and(|h| h.ext.as_ref().is_some_and(|x| x.armed) || h.tier.as_ref().is_some_and(|t| t.slab.is_some()))
    }

    /// the extension gone (its buffers' VRAM is about to be freed; `tier_restore` first)
    pub(super) fn ext_drop(&mut self) {
        if let Some(hy) = self.hyb.as_mut() {
            hy.ext = None;
        }
    }

    /// The adaptive tier on with `cfg`, or off (None). Either way the store goes back to its loaded experts; the tier
    /// arms (spares emptied, counts from zero) at the next pass.
    pub fn set_tier(&mut self, cfg: Option<TierCfg>) -> Result<()> {
        self.tier_restore()?;
        let Some(cfg) = cfg else {
            if let Some(hy) = self.hyb.as_mut() {
                hy.tier = None;
            }
            return Ok(());
        };
        let (nl, ne) = (self.c.n_layers, self.c.n_experts);
        let rowpos = self.dp() + 32;
        let hy = self.hyb.as_mut().context("the adaptive tier needs the hybrid expert path")?;
        ensure!(hy.store.as_ref().is_some_and(|s| s.is_fast()), "the adaptive tier needs the repacked expert store");
        // the tier moves experts to the CPU worker: one it cannot decode would panic it (build_hybrid's check)
        if let Some(ty) = hy.cpu_roles.iter().flat_map(|r| [r[0].ty, r[2].ty]).find(|&t| !crate::t16::cpu_decodes(t)) {
            anyhow::bail!("the adaptive tier moves experts to the CPU, whose kernels do not decode {ty:?} (EXL3 of at most 3 bits a weight)");
        }
        if !hy.pinned.get().is_some_and(|p| p.whole) {
            // the prefill's partial registration (if any) goes first: whole roles overlap its ranges
            if hy.pinned.get().is_some() {
                self.g.sync_all()?;
                drop(hy.pinned.take());
            }
            let p = super::prefill::Pinned::new(&self.g, self.gg, hy, nl, ne, true)?;
            let _ = hy.pinned.set(p);
        }
        let mut fresh = hy.store.as_mut().unwrap().enable_rows(&self.g, rowpos)?;
        if hy.bg.is_none() {
            hy.bg = Some(self.g.bg_stream()?);
        }
        if hy.cflag.is_none() {
            hy.cflag = Some(self.g.alloc_zeroed(nl * 4)?);
        }
        let need_dev = self.dp() + (super::DP_NEED * 4) as u64;
        let hy = self.hyb.as_mut().unwrap();
        fresh |= hy.store.as_mut().unwrap().enable_copy_wait(hy.cflag.as_ref().unwrap().ptr, need_dev);
        if fresh {
            // the graphs captured so far launch quant_act without the row table / the copy flags
            self.g.sync()?;
            self.graphs.clear();
        }
        let hy = self.hyb.as_mut().unwrap();
        let max = (0..nl).map(|l| hy.need(l)).max().unwrap_or(256);
        let stage = self.g.alloc(max)?;
        let scratch = if cfg.diag & 3 != 0 { Some((self.g.alloc(max)?, self.g.alloc(max)?)) } else { None };
        let caps = hy.init_occ.iter().map(|&((l, _), a)| (a, hy.need(l))).collect();
        hy.tier = Some(Tier {
            cfg,
            armed: false,
            usage: vec![0.0; nl * ne],
            seed: None,
            recent: vec![],
            fifo: VecDeque::new(),
            fifo_pool: Vec::new(),
            fold: 0,
            next_b: 0,
            leaving: vec![],
            limbo: vec![],
            free: BTreeSet::new(),
            caps,
            pend: vec![],
            need: vec![0; nl],
            pending: vec![],
            deferred: vec![],
            stage,
            scratch,
            slab: None,
            overlap: !std::env::var("QW_TIER_OVERLAP").is_ok_and(|v| v == "0"),
            flush_pos: None,
            sc_recent: vec![false; nl * ne],
            sc_cands: (0..nl).map(|_| Vec::with_capacity(64)).collect(),
            sc_victs: (0..nl).map(|_| Vec::with_capacity(64)).collect(),
            sc_taken: vec![0; nl],
            sc_fills: Vec::with_capacity(cfg.max_swaps.max(64)),
            sc_swaps: Vec::with_capacity(cfg.max_swaps.max(64)),
            sc_moves: Vec::with_capacity(cfg.max_swaps.max(64)),
            sc_gone: Vec::with_capacity(cfg.max_swaps.max(64)),
            stats: TierStats::default(),
        });
        Ok(())
    }

    /// The most rows a speculative window starting at the next position may take: with a tier whose lag is under
    /// MAXT - 1, the rows before the first boundary past pos + lag (deciding that boundary needs the counts of positions
    /// the window itself computes); otherwise MAXT. The same whether the tier has armed yet: boundaries are the
    /// multiples of `epoch`.
    pub fn window_cap(&self) -> usize {
        let Some(c) = self.tier_cfg().filter(|c| !c.asynch && c.lag + 1 < super::MAXT) else { return super::MAXT };
        let first = ((self.pos + c.lag) / c.epoch + 1) * c.epoch;
        (first - self.pos).min(super::MAXT)
    }

    pub fn tier_cfg(&self) -> Option<TierCfg> {
        self.hyb.as_ref()?.tier.as_ref().map(|t| t.cfg)
    }

    /// the tier's totals since it was set
    pub fn tier_stats(&self) -> Option<TierStats> {
        self.hyb.as_ref()?.tier.as_ref().map(|t| t.stats)
    }

    /// Record the picks of every committed position from now on ([position][layer][k], `take_route_trace`), or stop.
    pub fn set_route_trace(&mut self, on: bool) {
        if let Some(hy) = self.hyb.as_mut() {
            hy.route_trace = on.then(Vec::new);
        }
    }

    pub fn take_route_trace(&mut self) -> Vec<i32> {
        self.hyb.as_mut().and_then(|h| h.route_trace.as_mut()).map(std::mem::take).unwrap_or_default()
    }

    /// reset(): the store as loaded; the tier arms again at the next pass
    pub(super) fn tier_reset(&mut self) -> Result<()> {
        self.tier_restore()
    }

    /// A batched prefill of `n` tokens from pos: zeroed counts and the first position whose picks seed the tier
    /// (None: no tier, or no seeding).
    pub(super) fn tier_seed_start(&self, n: usize) -> Option<(Vec<f32>, usize)> {
        let t = self.hyb.as_ref()?.tier.as_ref()?;
        (t.cfg.seed > 0).then(|| (vec![0.0; t.usage.len()], self.pos + n - t.cfg.seed.min(n)))
    }

    /// the prefill's counts (of the positions from the given one to `pos`) for the next arming, scaled to the counts'
    /// horizon: epoch / (1 - decay) positions (a long prompt's counts would outweigh the decode's for many boundaries)
    pub(super) fn tier_set_seed(&mut self, s: Option<(Vec<f32>, usize)>) {
        let pos = self.pos;
        if let Some(t) = self.hyb.as_mut().and_then(|h| h.tier.as_mut()) {
            let c = t.cfg;
            t.seed = s.map(|(mut v, from)| {
                let w = if c.decay < 1.0 { c.epoch as f32 / (1.0 - c.decay) / pos.saturating_sub(from).max(1) as f32 } else { 1.0 };
                if w < 1.0 {
                    v.iter_mut().for_each(|x| *x *= w);
                }
                v
            });
        }
    }

    /// commit(n): the first n rows' picks of the last pass (the CPU worker's copy of each layer's routes) queued for the
    /// tier's counts, and recorded when tracing
    pub(super) fn tier_count(&mut self, n: usize) -> Result<()> {
        self.tier_count_synced(n, false)
    }

    /// `tier_count` when the caller may already have synchronized `self.g.stream` (when `synced == false`, probes
    /// `cuStreamQuery` first to avoid a redundant blocking `cuStreamSynchronize` after `Picker::pick_into`).
    pub(super) fn tier_count_synced(&mut self, n: usize, synced: bool) -> Result<()> {
        let (nl, ne, k) = (self.c.n_layers, self.c.n_experts, self.c.n_used);
        let Some(hy) = self.hyb.as_mut() else { return Ok(()) };
        let armed = hy.tier.as_ref().is_some_and(|t| t.armed);
        if !armed && hy.route_trace.is_none() {
            return Ok(());
        }
        // the worker wrote them before it signalled the layer done, and the pass is over once the stream is
        if !synced {
            self.g.bind();
            if unsafe { cu::cuStreamQuery(self.g.stream) } != cu::CUresult::CUDA_SUCCESS {
                self.g.sync()?;
            } else {
                std::sync::atomic::fence(Ordering::Acquire);
            }
        }
        for r in 0..n {
            if armed {
                let tier = hy.tier.as_mut().unwrap();
                let mut v = tier.fifo_pool.pop().unwrap_or_else(|| Vec::with_capacity(nl * k));
                v.clear();
                for l in 0..nl {
                    for i in 0..k {
                        let e = hy.shared.routes[l * hybrid::XT * k + r * k + i].load(Ordering::Relaxed);
                        ensure!(e >= 0 && (e as usize) < ne, "tier: layer {l} row {r} pick {i} is {e}");
                        v.push(e);
                    }
                }
                if let Some(tr) = hy.route_trace.as_mut() {
                    tr.extend_from_slice(&v);
                }
                tier.fifo.push_back(v);
            } else if let Some(tr) = hy.route_trace.as_mut() {
                for l in 0..nl {
                    for i in 0..k {
                        let e = hy.shared.routes[l * hybrid::XT * k + r * k + i].load(Ordering::Relaxed);
                        ensure!(e >= 0 && (e as usize) < ne, "tier: layer {l} row {r} pick {i} is {e}");
                        tr.push(e);
                    }
                }
            }
        }
        Ok(())
    }

    /// stage_inputs (no pass running; the next one starts at `p` with `t` rows): arm, release, decide, wait
    pub(super) fn tier_pass(&mut self, p: usize, t: usize) -> Result<()> {
        let (nl, ne, k) = (self.c.n_layers, self.c.n_experts, self.c.n_used);
        let slab = self.pf_slab.as_ref().map(|b| (b.ptr, b.bytes));
        let g = &self.g;
        let Some(hy) = self.hyb.as_mut() else { return Ok(()) };
        hy.shared.pass_pos.store(p as i32, Ordering::SeqCst);
        hy.ext_pass(g, p, t, ne)?;
        if hy.tier.is_none() {
            return hy.store.as_mut().unwrap().upload_dirty(g);
        }
        let t0 = std::time::Instant::now();
        if !hy.tier.as_ref().unwrap().armed {
            hy.tier_arm(p, ne, slab)?;
        }
        if hy.tier.as_ref().unwrap().cfg.asynch {
            hy.tier_async(g, p, nl, ne, k)?;
        } else {
            hy.tier_release(p, ne)?;
            let overlap = hy.tier.as_ref().unwrap().overlap;
            let lag = hy.tier.as_ref().unwrap().cfg.lag;
            if overlap {
                let due_max = (p + t).saturating_sub(1).min(p + lag);
                hy.tier_decide_upto(g, p, t, nl, ne, k, due_max)?;
                hy.tier.as_mut().unwrap().flush_pos = Some((p, t));
            } else {
                hy.tier_decide_upto(g, p, t, nl, ne, k, p + lag)?;
            }
        }
        if hy.tier.as_ref().unwrap().cfg.diag & 4 != 0 {
            g.sync_bg(hy.bg.as_ref().unwrap())?;
        }
        let t1 = std::time::Instant::now();
        // the changed entries: these decisions', and those of the copies `tier_flush` enqueued after the last pass
        hy.store.as_mut().unwrap().upload_dirty(g)?;
        let t2 = std::time::Instant::now();
        // this pass's rows at or past a boundary use its copies: each layer's expert kernels wait for that layer's
        // (quant_act, the flags `copy_boundary` sets), so the copies land while the pass runs its earlier layers
        let tier = hy.tier.as_mut().unwrap();
        let need = &mut tier.need;
        tier.pend.retain(|(b, seq, layers)| {
            if *b < p + t {
                for &l in layers {
                    need[l] = need[l].max(*seq);
                }
                false
            } else {
                true
            }
        });
        tier.stats.secs += t0.elapsed().as_secs_f64();
        tier.stats.decide_secs += (t1 - t0).as_secs_f64();
        tier.stats.upload_secs += (t2 - t1).as_secs_f64();
        Ok(())
    }


    /// After the pass is enqueued: decide any non-due boundaries (`b >= p + t`, when QW_TIER_OVERLAP is on) and
    /// enqueue deferred copies, so their host work overlaps the pass; their table entries go up before the next pass
    /// (`upload_dirty`).
    pub(super) fn tier_flush(&mut self) -> Result<()> {
        let (nl, ne, k) = (self.c.n_layers, self.c.n_experts, self.c.n_used);
        let Some(hy) = self.hyb.as_mut() else { return Ok(()) };
        let Some(tier) = hy.tier.as_mut() else { return Ok(()) };
        let fp = tier.flush_pos.take();
        if fp.is_none() && tier.deferred.is_empty() {
            return Ok(());
        }
        let t0 = std::time::Instant::now();
        if let Some((p, t)) = fp {
            let lag = tier.cfg.lag;
            hy.tier_decide_upto(&self.g, p, t, nl, ne, k, p + lag)?;
        }
        let tier = hy.tier.as_mut().unwrap();
        let (todo, diag) = (std::mem::take(&mut tier.deferred), tier.cfg.diag);
        for (b, copies) in todo {
            hy.copy_boundary(&self.g, b, &copies, diag)?;
        }
        let tier = hy.tier.as_mut().unwrap();
        let dt = t0.elapsed().as_secs_f64();
        tier.stats.secs += dt;
        tier.stats.flush_secs += dt;
        Ok(())
    }

    /// A server's choice (default off): before a prefill and at reset the tier only parks (`tier_restore`): the store
    /// keeps the experts the tier swapped in, minus those in the prefill buffers' VRAM, and the next arming starts
    /// from there (Strata's cache persists across requests the same way). Off, every prompt starts from the store as
    /// loaded, which comparisons of plain and speculative decoding need (both must start from the same store).
    pub fn set_tier_keep(&mut self, on: bool) -> Result<()> {
        self.tier_restore()?;
        if let Some(hy) = self.hyb.as_mut() {
            hy.tier_keep = on;
        }
        Ok(())
    }

    /// The tier disarmed and the store ready for a prefill: back as loaded (every region whose expert is not the loaded
    /// one gets it again, in two phases: the changed regions emptied, then refilled, so an expert that moved is never
    /// in two), or with `set_tier_keep` parked: the experts in regions outside the loaded slots (the prefill buffers'
    /// VRAM) leave, the others stay where they are and serve every position.
    pub(super) fn tier_restore(&mut self) -> Result<()> {
        let ne = self.c.n_experts;
        let Some(hy) = self.hyb.as_mut() else { return Ok(()) };
        if hy.ext_restore(&self.g, ne)? {
            hy.store.as_mut().unwrap().upload_dirty(&self.g)?;
        }
        let Some(tier) = hy.tier.as_mut() else { return Ok(()) };
        tier.flush_pos = None;
        // copies decided but not enqueued yet: the bookkeeping already counts them
        let (todo, diag) = (std::mem::take(&mut tier.deferred), tier.cfg.diag);
        for (b, copies) in todo {
            hy.copy_boundary(&self.g, b, &copies, diag)?;
        }
        let tier = hy.tier.as_mut().unwrap();
        tier.seed = None;
        if !tier.armed {
            return Ok(());
        }
        tier.armed = false;
        tier.slab = None;
        tier.recent.clear();
        tier.leaving.clear();
        tier.limbo.clear();
        tier.free.clear();
        tier.fifo_pool.extend(tier.fifo.drain(..));
        tier.pend.clear();
        tier.need.fill(0);
        for (ev, _) in tier.pending.drain(..) {
            ev.destroy();
        }
        let stage = tier.stage.ptr;
        if let Some(bg) = hy.bg.as_ref() {
            self.g.sync_bg(bg)?;
        }
        self.g.sync()?;
        let now: HashMap<u64, (usize, usize)> = hy.store.as_ref().unwrap().occupancy().into_iter().map(|(k, a)| (a, k)).collect();
        // experts in regions that are no loaded slot (the prefill buffers' VRAM) leave first
        let slots: std::collections::HashSet<u64> = hy.init_occ.iter().map(|x| x.1).collect();
        for (a, &(l, e)) in &now {
            if !slots.contains(a) {
                hy.store.as_mut().unwrap().remove(l, e)?;
                hy.resident[l * ne + e] = false;
            }
        }
        if hy.tier_keep {
            let st = hy.store.as_mut().unwrap();
            for i in 0..hy.resident.len() {
                st.set_rows(i / ne, i % ne, 0, i32::MAX);
                hy.shared.from[i].store(0, Ordering::Relaxed);
                hy.shared.to[i].store(i32::MAX, Ordering::Relaxed);
                hy.shared.resident[i].store(hy.resident[i], Ordering::Relaxed);
            }
            std::sync::atomic::fence(Ordering::Release);
            return st.upload_dirty(&self.g);
        }
        let wrong: Vec<((usize, usize), u64)> = hy.init_occ.iter().filter(|(k, a)| now.get(a) != Some(k)).copied().collect();
        for (_, a) in &wrong {
            if let Some(&(l, e)) = now.get(a) {
                hy.store.as_mut().unwrap().remove(l, e)?;
                hy.resident[l * ne + e] = false;
            }
        }
        // the copies in stream order on the main stream (each repack reads the stage before the next copy overwrites
        // it); upload_tables below syncs
        let t0 = std::time::Instant::now();
        for &((l, e), a) in &wrong {
            hy.fill(&self.g, stage, false, a, l, e, (0, i32::MAX))?;
            hy.resident[l * ne + e] = true;
        }
        for (i, &r) in hy.resident.iter().enumerate() {
            ensure!(r == hy.init_res[i], "tier restore: expert {i} residency differs from the load");
        }
        let st = hy.store.as_mut().unwrap();
        for i in 0..hy.resident.len() {
            st.set_rows(i / ne, i % ne, 0, i32::MAX);
            hy.shared.resident[i].store(hy.resident[i], Ordering::SeqCst);
            hy.shared.from[i].store(0, Ordering::SeqCst);
            hy.shared.to[i].store(i32::MAX, Ordering::SeqCst);
        }
        st.upload_tables(&self.g)?;
        let dt = t0.elapsed().as_secs_f64();
        if dt > 0.02 {
            eprintln!("qwen tier: the store restored ({} experts copied back) in {:.0} ms", wrong.len(), dt * 1e3);
        }
        Ok(())
    }
}

impl super::Hybrid {
    /// The extension at a pass starting at p with t rows (no pass running): armed by the first pass after a prompt or
    /// reset (the experts that fit, resident for the CPU worker from b0 on), EXT_FEED uploads enqueued per pass, the
    /// rest by the first pass with a row at or past b0, which waits for them.
    fn ext_pass(&mut self, g: &crate::gpu::Gpu, p: usize, t: usize, ne: usize) -> Result<()> {
        let Some(mut x) = self.ext.take() else { return Ok(()) };
        let r = self.ext_step(g, &mut x, p, t, ne);
        self.ext = Some(x);
        r
    }

    fn ext_step(&mut self, g: &crate::gpu::Gpu, x: &mut Ext, p: usize, t: usize, ne: usize) -> Result<()> {
        if !x.armed {
            x.b0 = x.hint.take().unwrap_or(p) + EXT_LAG;
            let (mut at, end) = (x.start, x.start + x.bytes as u64);
            for k in 0..self.ext_rank.len() {
                let (l, e) = self.ext_rank[k];
                let i = l * ne + e;
                if self.resident[i] {
                    continue;
                }
                let (a, n) = (at.next_multiple_of(512), self.need(l) as u64);
                if a + n > end {
                    break;
                }
                at = a + n;
                x.todo.push_back((l, e, a));
                self.resident[i] = true;
                self.ext_mask[i] = true;
                self.shared.from[i].store(x.b0 as i32, Ordering::SeqCst);
                self.shared.to[i].store(i32::MAX, Ordering::SeqCst);
                self.shared.resident[i].store(true, Ordering::SeqCst);
            }
            x.armed = true;
        }
        let due = p + t > x.b0;
        let n = if due { x.todo.len() } else { EXT_FEED.min(x.todo.len()) };
        for _ in 0..n {
            let (l, e, a) = x.todo.pop_front().unwrap();
            self.fill(g, x.stage.ptr, true, a, l, e, (x.b0 as i32, i32::MAX))?;
            x.placed.push((l, e));
        }
        if n > 0 && x.todo.is_empty() {
            let ev = g.event()?;
            g.record_bg(ev, self.bg.as_ref().unwrap())?;
            x.ready = Some(ev);
        }
        if due && let Some(ev) = x.ready.take() {
            g.wait(ev, false)?;
            ev.destroy();
        }
        Ok(())
    }

    /// the extension's experts out of the store and the CPU worker's map (synchronous); whether it was armed
    fn ext_restore(&mut self, g: &crate::gpu::Gpu, ne: usize) -> Result<bool> {
        let Some(mut x) = self.ext.take() else { return Ok(false) };
        let was = x.armed;
        if was {
            if let Some(bg) = self.bg.as_ref() {
                g.sync_bg(bg)?;
            }
            g.sync()?;
            if let Some(ev) = x.ready.take() {
                ev.destroy();
            }
            for &(l, e) in &x.placed {
                self.store.as_mut().unwrap().remove(l, e)?;
            }
            for (l, e) in x.placed.drain(..).chain(x.todo.drain(..).map(|(l, e, _)| (l, e))) {
                let i = l * ne + e;
                self.resident[i] = false;
                self.ext_mask[i] = false;
                self.shared.resident[i].store(false, Ordering::SeqCst);
                self.shared.from[i].store(0, Ordering::SeqCst);
                self.shared.to[i].store(i32::MAX, Ordering::SeqCst);
            }
            x.armed = false;
        }
        self.ext = Some(x);
        Ok(was)
    }

    /// one expert of layer l: its gate, up and down matrices 256-byte aligned one after another
    pub(super) fn need(&self, l: usize) -> usize {
        self.cpu_roles[l].iter().map(|r| r.stride.next_multiple_of(256)).sum()
    }

    /// The first pass after a load / restore / park: the `spares` coldest loaded slots (the store fills in rank order:
    /// the highest addresses) emptied into the free pool, and every loaded slot no expert holds (a parked tier's released
    /// regions), with TierCfg::slab the prefill buffers' VRAM (`slab`, when no extension holds it) carved into regions
    /// of the largest expert; the counts from zero, the first boundary after `p`.
    fn tier_arm(&mut self, p: usize, ne: usize, slab: Option<(u64, usize)>) -> Result<()> {
        let c = self.tier.as_ref().unwrap().cfg;
        let mut by_addr: Vec<((usize, usize), u64)> = self.init_occ.clone();
        by_addr.sort_by_key(|x| std::cmp::Reverse(x.1));
        let now: HashMap<u64, (usize, usize)> = self.store.as_ref().unwrap().occupancy().into_iter().map(|(k, a)| (a, k)).collect();
        let mut free = BTreeSet::new();
        for (i, &((l, _), a)) in by_addr.iter().enumerate() {
            match now.get(&a) {
                Some(&(lo, eo)) if i < c.spares => {
                    self.store.as_mut().unwrap().remove(lo, eo)?;
                    self.resident[lo * ne + eo] = false;
                    self.shared.resident[lo * ne + eo].store(false, Ordering::SeqCst);
                    free.insert((self.need(l), a));
                }
                Some(_) => {}
                None => {
                    free.insert((self.need(l), a));
                }
            }
        }
        let slab = slab.filter(|_| c.slab && self.ext.is_none());
        if let Some((start, bytes)) = slab {
            let rs = (0..self.cpu_roles.len()).map(|l| self.need(l)).max().unwrap_or(256).next_multiple_of(512);
            let tier = self.tier.as_mut().unwrap();
            for i in 0..bytes / rs {
                let a = start.next_multiple_of(512) + (i * rs) as u64;
                if a + rs as u64 > start + bytes as u64 {
                    break;
                }
                tier.caps.insert(a, rs);
                free.insert((rs, a));
            }
        }
        let tier = self.tier.as_mut().unwrap();
        tier.free = free;
        tier.slab = slab;
        match tier.seed.take() {
            Some(s) => tier.usage = s,
            None => tier.usage.fill(0.0),
        }
        tier.recent.clear();
        tier.fifo_pool.extend(tier.fifo.drain(..));
        tier.fold = p;
        tier.next_b = (p / c.epoch + 1) * c.epoch;
        tier.armed = true;
        Ok(())
    }

    /// The experts that left at a boundary B <= p out of the store (no pass with a row before B can come); their
    /// regions wait in limbo.
    fn tier_release(&mut self, p: usize, ne: usize) -> Result<()> {
        self.release_where(ne, |b| b <= p)
    }

    /// The leaving experts whose boundary B satisfies `due` out of the store, their regions into limbo.
    fn release_where(&mut self, ne: usize, due: impl Fn(usize) -> bool) -> Result<()> {
        let tier = self.tier.as_mut().unwrap();
        tier.sc_gone.clear();
        let gone = &mut tier.sc_gone;
        tier.leaving.retain(|&x| {
            if due(x.0) {
                gone.push(x);
                false
            } else {
                true
            }
        });
        let n_gone = self.tier.as_ref().unwrap().sc_gone.len();
        for idx in 0..n_gone {
            let (b, l, e) = self.tier.as_ref().unwrap().sc_gone[idx];
            let a = self.store.as_mut().unwrap().remove(l, e)?;
            let i = l * ne + e;
            self.resident[i] = false;
            self.shared.resident[i].store(false, Ordering::SeqCst);
            self.shared.from[i].store(0, Ordering::SeqCst);
            self.shared.to[i].store(i32::MAX, Ordering::SeqCst);
            self.tier.as_mut().unwrap().limbo.push((b, a));
        }
        Ok(())
    }

    /// Every boundary B with B <= max_b, in order: the counts of the positions before B - lag, the regions free for
    /// it, the swaps, the decay. A boundary this pass (rows p .. p + t) reaches has its copies enqueued on the background
    /// stream now (`copy_boundary`: per-layer flags); the others' wait in `deferred` for `tier_flush`.
    fn tier_decide_upto(&mut self, g: &crate::gpu::Gpu, p: usize, t: usize, nl: usize, ne: usize, k: usize, max_b: usize) -> Result<()> {
        let c = self.tier.as_ref().unwrap().cfg;
        loop {
            let tier = self.tier.as_mut().unwrap();
            let b = tier.next_b;
            if b > max_b {
                return Ok(());
            }
            tier.next_b += c.epoch;
            let upto = b.saturating_sub(c.lag);
            while tier.fold < upto {
                let v = tier.fifo.pop_front().context("tier: a position before the boundary was not committed")?;
                for l in 0..nl {
                    for i in 0..k {
                        tier.usage[l * ne + v[l * k + i] as usize] += 1.0;
                    }
                }
                tier.fifo_pool.push(v);
                tier.fold += 1;
            }
            // the experts that left at a boundary B <= b - lag are out of the store by this decision whatever the passes
            // were: a pass starting at B releases them (`tier_release`), but B itself may be decided at that very pass
            // (lag < MAXT: plain decoding decides every boundary at B - lag, a window can reach B first), so its victims
            // were not leaving yet when the pass released. Every pass from here on starts at >= b - lag >= B.
            self.release_where(ne, |x| x + c.lag <= b)?;
            let tier = self.tier.as_mut().unwrap();
            tier.recent.retain(|x| x.0 + c.lag > b);
            let mut i_lim = 0;
            while i_lim < tier.limbo.len() {
                if tier.limbo[i_lim].0 + c.lag <= b {
                    let (_, a) = tier.limbo.swap_remove(i_lim);
                    let cap = tier.caps[&a];
                    tier.free.insert((cap, a));
                } else {
                    i_lim += 1;
                }
            }
            // candidates have no region, victims are resident with no end yet; ties by id
            tier.sc_recent.fill(false);
            for x in &tier.recent {
                tier.sc_recent[x.1] = true;
            }
            let cold_first = |a: &(f32, usize), b: &(f32, usize)| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1));
            for l in 0..nl {
                let u = &tier.usage[l * ne..(l + 1) * ne];
                let cand = &mut tier.sc_cands[l];
                cand.clear();
                for (e, &ue) in u.iter().enumerate() {
                    let i = l * ne + e;
                    if !self.resident[i] && ue >= c.min_use && !tier.sc_recent[i] {
                        cand.push((ue, e));
                    }
                }
                let vict = &mut tier.sc_victs[l];
                vict.clear();
                if cand.is_empty() {
                    continue;
                }
                cand.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
                for (e, &ue) in u.iter().enumerate() {
                    let i = l * ne + e;
                    if self.resident[i] && self.shared.to[i].load(Ordering::Relaxed) == i32::MAX && !self.ext_mask[i] {
                        vict.push((ue, e));
                    }
                }
                // a swap pairs a candidate with a victim: only the cand.len() coldest can take part (selected, then
                // sorted: the full sort's prefix, the order being total)
                if vict.len() > cand.len() {
                    vict.select_nth_unstable_by(cand.len(), cold_first);
                    vict.truncate(cand.len());
                }
                vict.sort_by(cold_first);
            }
            // (gain, layer, in, out): fills first, the best candidates of every layer into the free regions beyond
            // the reserve (no victim: the gain is the count), then swaps of each layer's next candidates with its
            // coldest victims; at most max_swaps copies
            tier.sc_moves.clear();
            let room = tier.free.len().saturating_sub(c.reserve).min(c.max_swaps).min(c.max_fills);
            tier.sc_taken.fill(0);
            if room > 0 {
                tier.sc_fills.clear();
                for l in 0..nl {
                    for a in tier.sc_cands[l].iter().take(room) {
                        if a.0 >= c.min_gain {
                            tier.sc_fills.push((a.0, l, a.1));
                        }
                    }
                }
                tier.sc_fills.sort_by(|a, b| b.0.total_cmp(&a.0).then((a.1, a.2).cmp(&(b.1, b.2))));
                for &(u, l, e) in tier.sc_fills.iter().take(room) {
                    tier.sc_moves.push((u, l, e, None));
                    tier.sc_taken[l] += 1;
                }
            }
            tier.sc_swaps.clear();
            for l in 0..nl {
                for (a, v) in tier.sc_cands[l].iter().skip(tier.sc_taken[l]).zip(tier.sc_victs[l].iter()) {
                    if a.0 < v.0 + c.min_gain {
                        break;
                    }
                    tier.sc_swaps.push((a.0 - v.0, l, a.1, Some(v.1)));
                }
            }
            tier.sc_swaps.sort_by(|a, b| b.0.total_cmp(&a.0).then((a.1, a.2).cmp(&(b.1, b.2))));
            tier.sc_swaps.truncate(c.max_swaps - tier.sc_moves.len());
            tier.sc_moves.extend_from_slice(&tier.sc_swaps);
            let n_moves = tier.sc_moves.len();
            let mut copies: Vec<(u64, usize, usize)> = Vec::with_capacity(n_moves);
            for mi in 0..n_moves {
                let (_, l, inn, out) = self.tier.as_ref().unwrap().sc_moves[mi];
                let n = self.need(l);
                let tier = self.tier.as_mut().unwrap();
                // the smallest free region that holds it
                let Some(&(cap, a)) = tier.free.range((n, 0)..).next() else {
                    tier.stats.skipped += 1;
                    continue;
                };
                tier.free.remove(&(cap, a));
                if let Some(out) = out {
                    tier.leaving.push((b, l, out));
                    tier.recent.push((b, l * ne + out));
                } else {
                    tier.stats.fills += 1;
                }
                copies.push((a, l, inn));
                if let Some(out) = out {
                    let io = l * ne + out;
                    let from_out = self.shared.from[io].load(Ordering::Relaxed);
                    self.store.as_mut().unwrap().set_rows(l, out, from_out, b as i32);
                    self.shared.to[io].store(b as i32, Ordering::Release);
                }
                let ii = l * ne + inn;
                self.resident[ii] = true;
                self.shared.from[ii].store(b as i32, Ordering::Relaxed);
                self.shared.to[ii].store(i32::MAX, Ordering::Relaxed);
                self.shared.resident[ii].store(true, Ordering::Release);
            }
            let done = copies.len() as u64;
            if done > 0 {
                if b < p + t {
                    self.copy_boundary(g, b, &copies, c.diag)?;
                } else {
                    self.tier.as_mut().unwrap().deferred.push((b, copies));
                }
            }
            let tier = self.tier.as_mut().unwrap();
            for x in tier.usage.iter_mut() {
                *x *= c.decay;
            }
            tier.stats.swaps += done;
            tier.stats.boundaries += 1;
        }
    }

    /// TierCfg::asynch at the pass starting at p (no pass running): the incoming experts of every landed batch serve
    /// from p on; then every boundary B <= p in order: the counts of the positions before B, the candidates (not
    /// resident, not a victim of the last `lag` positions) and victims (resident and serving), fills into the free
    /// regions beyond the reserve and swaps as `tier_decide` chooses them, each victim out of the store at once (its
    /// region free), each incoming expert copied on the background stream serving no row yet, an event after the
    /// batch; the decay.
    fn tier_async(&mut self, g: &crate::gpu::Gpu, p: usize, nl: usize, ne: usize, k: usize) -> Result<()> {
        let c = self.tier.as_ref().unwrap().cfg;
        loop {
            let tier = self.tier.as_mut().unwrap();
            let Some((ev, _)) = tier.pending.first() else { break };
            if !ev.done()? {
                break;
            }
            let (ev, ids) = tier.pending.remove(0);
            ev.destroy();
            for i in ids {
                if self.resident[i] && self.shared.from[i].load(Ordering::Relaxed) == i32::MAX {
                    self.store.as_mut().unwrap().set_rows(i / ne, i % ne, p as i32, i32::MAX);
                    self.shared.from[i].store(p as i32, Ordering::SeqCst);
                }
            }
        }
        loop {
            let tier = self.tier.as_mut().unwrap();
            let b = tier.next_b;
            if b > p {
                return Ok(());
            }
            tier.next_b += c.epoch;
            while tier.fold < b {
                let v = tier.fifo.pop_front().context("tier: a position before the boundary was not committed")?;
                for l in 0..nl {
                    for i in 0..k {
                        tier.usage[l * ne + v[l * k + i] as usize] += 1.0;
                    }
                }
                tier.fifo_pool.push(v);
                tier.fold += 1;
            }
            tier.recent.retain(|x| x.0 + c.lag > b);
            let mut recent = vec![false; nl * ne];
            for x in &tier.recent {
                recent[x.1] = true;
            }
            let mut cands: Vec<Vec<(f32, usize)>> = vec![vec![]; nl];
            let mut victs: Vec<Vec<(f32, usize)>> = vec![vec![]; nl];
            for l in 0..nl {
                let u = &tier.usage[l * ne..(l + 1) * ne];
                for (e, &ue) in u.iter().enumerate() {
                    let i = l * ne + e;
                    if !self.resident[i] {
                        if ue >= c.min_use && !recent[i] {
                            cands[l].push((ue, e));
                        }
                    } else if self.shared.from[i].load(Ordering::Relaxed) != i32::MAX && !self.ext_mask[i] {
                        victs[l].push((ue, e));
                    }
                }
                cands[l].sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
                victs[l].sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            }
            let mut moves: Vec<(usize, usize, Option<usize>)> = vec![];
            let room = tier.free.len().saturating_sub(c.reserve).min(c.max_swaps).min(c.max_fills);
            let mut taken = vec![0usize; nl];
            if room > 0 {
                let mut fills: Vec<(f32, usize, usize)> =
                    (0..nl).flat_map(|l| cands[l].iter().take(room).filter(|a| a.0 >= c.min_gain).map(move |a| (a.0, l, a.1))).collect();
                fills.sort_by(|a, b| b.0.total_cmp(&a.0).then((a.1, a.2).cmp(&(b.1, b.2))));
                for &(_, l, e) in fills.iter().take(room) {
                    moves.push((l, e, None));
                    taken[l] += 1;
                }
            }
            let mut swaps: Vec<(f32, usize, usize, usize)> = vec![];
            for l in 0..nl {
                for (a, v) in cands[l].iter().skip(taken[l]).zip(victs[l].iter()) {
                    if a.0 < v.0 + c.min_gain {
                        break;
                    }
                    swaps.push((a.0 - v.0, l, a.1, v.1));
                }
            }
            swaps.sort_by(|a, b| b.0.total_cmp(&a.0).then((a.1, a.2).cmp(&(b.1, b.2))));
            swaps.truncate(c.max_swaps.saturating_sub(moves.len()));
            moves.extend(swaps.into_iter().map(|(_, l, a, v)| (l, a, Some(v))));
            let mut ids = vec![];
            for (l, inn, out) in moves {
                if let Some(out) = out {
                    let io = l * ne + out;
                    let a = self.store.as_mut().unwrap().remove(l, out)?;
                    self.resident[io] = false;
                    self.shared.resident[io].store(false, Ordering::SeqCst);
                    self.shared.from[io].store(0, Ordering::SeqCst);
                    self.shared.to[io].store(i32::MAX, Ordering::SeqCst);
                    let tier = self.tier.as_mut().unwrap();
                    let cap = tier.caps[&a];
                    tier.free.insert((cap, a));
                    tier.recent.push((b, io));
                }
                let n = self.need(l);
                let tier = self.tier.as_mut().unwrap();
                let Some(&(cap, a)) = tier.free.range((n, 0)..).next() else {
                    tier.stats.skipped += 1;
                    continue;
                };
                tier.free.remove(&(cap, a));
                if out.is_none() {
                    tier.stats.fills += 1;
                }
                tier.stats.swaps += 1;
                let stage = tier.stage.ptr;
                self.fill(g, stage, true, a, l, inn, (i32::MAX, i32::MAX))?;
                let ii = l * ne + inn;
                self.resident[ii] = true;
                self.shared.from[ii].store(i32::MAX, Ordering::SeqCst);
                self.shared.to[ii].store(i32::MAX, Ordering::SeqCst);
                self.shared.resident[ii].store(true, Ordering::SeqCst);
                ids.push(ii);
            }
            if !ids.is_empty() {
                let ev = g.event()?;
                g.record_bg(ev, self.bg.as_ref().unwrap())?;
                self.tier.as_mut().unwrap().pending.push((ev, ids));
            }
            let tier = self.tier.as_mut().unwrap();
            for x in tier.usage.iter_mut() {
                *x *= c.decay;
            }
            tier.stats.boundaries += 1;
        }
    }

    /// Boundary B's copies (region, layer, expert) on the background stream, serving the rows from B on, layer by
    /// layer, each layer's followed by its flag set to the boundary's copy sequence (`pend`: a pass reaching B waits
    /// per layer, in quant_act).
    fn copy_boundary(&mut self, g: &crate::gpu::Gpu, b: usize, copies: &[(u64, usize, usize)], diag: u32) -> Result<()> {
        let stage = self.tier.as_ref().unwrap().stage.ptr;
        let flags = self.cflag.as_ref().unwrap().ptr;
        self.cseq = self.cseq.wrapping_add(1).max(1);
        let seq = self.cseq;
        let mut by_layer: Vec<(u64, usize, usize)> = copies.to_vec();
        by_layer.sort_by_key(|x| x.1);
        let mut layers: Vec<usize> = vec![];
        for (i, &(a, l, e)) in by_layer.iter().enumerate() {
            self.fill(g, stage, true, a, l, e, (b as i32, i32::MAX))?;
            if diag & 3 != 0 {
                self.fill_diag(g, l, e, diag)?;
            }
            if by_layer.get(i + 1).is_none_or(|x| x.1 != l) {
                g.write_value_bg(self.bg.as_ref().unwrap(), flags + 4 * l as u64, seq)?;
                layers.push(l);
            }
        }
        self.tier.as_mut().unwrap().pend.push((b, seq, layers));
        Ok(())
    }

    /// Expert (l, e) from the registered arena through the stage into the region at `a`, serving the rows `rows`: on the
    /// background stream (`bg`) or the main one (enqueued: the caller syncs before the store is used).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn fill(&mut self, g: &crate::gpu::Gpu, stage: u64, bg: bool, a: u64, l: usize, e: usize, rows: (i32, i32)) -> Result<()> {
        let al = |n: usize| n.next_multiple_of(256);
        let r = self.cpu_roles[l];
        let src = [stage, stage + al(r[0].stride) as u64, stage + (al(r[0].stride) + al(r[1].stride)) as u64];
        let s = if bg { self.bg.as_ref() } else { None };
        for i in 0..3 {
            // registered arena pages (Pinned): asynchronous DMAs in stream order; the repacks queued before them on the
            // same stream have read the stage
            match s {
                Some(s) => g.htod_bg(s, src[i], r[i].slice(e))?,
                None => g.htod(src[i], r[i].slice(e))?,
            }
        }
        self.store.as_mut().unwrap().insert(g, s, a, l, e, (r[0].ty, r[2].ty), [r[0].stride, r[1].stride, r[2].stride], src, rows)
    }

    /// TierCfg::diag: expert (l, e)'s raw matrices once more into the scratch buffer (1) and/or the stage repacked once
    /// more into the scratch region (2), on the background stream after the swap's own copies
    fn fill_diag(&mut self, g: &crate::gpu::Gpu, l: usize, e: usize, diag: u32) -> Result<()> {
        let al = |n: usize| n.next_multiple_of(256);
        let r = self.cpu_roles[l];
        let t = self.tier.as_ref().unwrap();
        let (raw, reg) = t.scratch.as_ref().map(|(a, b)| (a.ptr, b.ptr)).context("tier diag: no scratch")?;
        let offs = [0, al(r[0].stride) as u64, (al(r[0].stride) + al(r[1].stride)) as u64];
        let s = self.bg.as_ref().unwrap();
        if diag & 1 != 0 {
            for i in 0..3 {
                g.htod_bg(s, raw + offs[i], r[i].slice(e))?;
            }
        }
        if diag & 2 != 0 {
            let st = t.stage.ptr;
            let src = [st + offs[0], st + offs[1], st + offs[2]];
            self.store.as_ref().unwrap().repack_into(g, Some(s), reg, (r[0].ty, r[2].ty), [r[0].stride, r[1].stride, r[2].stride], src)?;
        }
        Ok(())
    }
}
