//! Routed experts resident in a GPU's memory (GPU0's spare VRAM, or GPU1 as a pure expert store), computed there
//! for one token: out = sum_e w_e * down(silu(min(gate x, L)) * clamp(up x, -L, L)).
//! By default the weights are repacked at upload (same bytes) for the fast kernels (expert_fast.cuh: int8 tensor-core
//! mma, int8 activations, up to 8 tokens per weight read); LUMA_OLD_MOE=1 keeps the GGUF blocks and moe_gu / moe_down.

use crate::gguf::GType;
use crate::gpu::{Arg, Buf, Gpu, Kernel};
use crate::model::Model;
use anyhow::{Result, bail};
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};

#[derive(Clone, Copy)]
struct Slot {
    gate: u64,
    up: u64,
    down: u64,
    gu: GType,
    dn: GType,
}

/// One expert's GGUF matrices: gate/up [inter][dim] in type `gu`, down [dim][inter] in `dn`.
pub struct RawExpert<'a> {
    pub gate: &'a [u8],
    pub up: &'a [u8],
    pub down: &'a [u8],
    pub gu: GType,
    pub dn: GType,
}

#[derive(Clone, Copy)]
pub struct ExpCfg {
    pub n_layers: usize,
    pub n_experts: usize,
    pub inter: usize,
    pub dim: usize,
    pub lim: f32,
}

/// most tokens (T) and picks per token (K) of one run_device_fast call (T * K <= 128: quant_act's plan arrays;
/// [qwen4exp] top-10 at T = 8 verify windows)
pub const MAXT: usize = 8;
pub const MAXK: usize = 16;
/// warps per block of the fast kernels (KS in expert_fast.cuh): they split a 16-row tile's x-blocks
pub const KS: u32 = 2;
/// warps per block of the specialized KS = 1 down kernels (DN_NW in expert_fast.cuh: 64 rows / block)
const DN_NW: u32 = 4;

/// per-layer uniform quant type among resident codebook slots (Empty / Mixed fall back to generic moe_*_fast)
#[derive(Clone, Copy, PartialEq, Eq)]
enum IqKind {
    Empty,
    Uniform(GType),
    Mixed,
}

impl IqKind {
    fn push(&mut self, t: GType) {
        *self = match *self {
            IqKind::Empty => IqKind::Uniform(t),
            IqKind::Uniform(p) if p == t => IqKind::Uniform(t),
            _ => IqKind::Mixed,
        };
    }
}

/// QW_EXP_FAST: specialized per-quant GPU routed expert kernels (default 1 = both gu+down; 0: generic; 2: gu only; 3: down only)
fn exp_fast_default() -> u8 {
    match std::env::var("QW_EXP_FAST").as_deref() {
        Ok("0") => 0,
        Ok("2") => 2,
        Ok("3") => 3,
        _ => 1,
    }
}

/// scratch of the fast path: x and h quantized (quant_act layout), h in f32, the call's plan, and moe_down_fast's
/// per-entry partial sums and row-tile counters; T16 layers' scratch (T16Ptrs) when the store has them
struct Fast {
    xq: Buf,
    xd: Buf,
    xs: Buf,
    h: Buf,
    hq: Buf,
    hd: Buf,
    hs: Buf,
    plan: Buf,
    part: Buf,
    cnt: Buf,
    t16: Option<Buf>,
}

impl Fast {
    fn new(g: &Gpu, dim: usize, inter: usize, t16: bool) -> Result<Fast> {
        let f = |n: usize| g.alloc_zeroed(n * 4);
        // [qwen4exp] scales and sums per vector padded to whole 256-blocks (quant_act's layout for k % 256 != 0)
        let (nx, nh, nvh) = (MAXT * dim, MAXT * MAXK * inter, MAXT * MAXK * inter.div_ceil(256));
        Ok(Fast {
            xq: g.alloc_zeroed(nx)?,
            xd: f(MAXT * dim.div_ceil(256))?,
            xs: g.alloc_zeroed(MAXT * dim.div_ceil(256) * 4 * 2)?,
            h: f(nh)?,
            hq: g.alloc_zeroed(nh)?,
            hd: f(nvh)?,
            hs: g.alloc_zeroed(nvh * 4 * 2)?,
            plan: f(1 + MAXT * MAXK * 18)?, // PLAN_W (expert_fast.cuh) per entry
            part: f(MAXT * MAXK * 8 * dim)?,
            cnt: f(dim.div_ceil(16))?,
            // T16 decode scratch, then a [MAXT][dim] output for layers that also hold codebook experts
            t16: if t16 { Some(g.alloc_zeroed(T16Ptrs::bytes(MAXT * MAXK, dim, inter) + MAXT * dim * 4)?) } else { None },
        })
    }
}

/// [from dsx] k-splits of the T16 decode GEMVs (t16.cuh t16d_gemv_*): gate / up (dim / 256 = 20 groups),
/// down (inter / 256 = 9 groups); they fix the order of the float sum over 256-groups.
/// Default (4, 3); optional `LUMA_T16_SPLIT=GU,D` (1..=10, 1..=9) for A/B experiments.
const T16_SGU: usize = 4;
const T16_SD: usize = 3;

fn parse_t16_split(v: Option<&str>) -> (usize, usize) {
    let Some(s) = v else { return (T16_SGU, T16_SD) };
    let parsed = s
        .split_once(',')
        .or_else(|| s.split_once('/'))
        .and_then(|(a, b)| Some((a.trim().parse::<usize>().ok()?, b.trim().parse::<usize>().ok()?)));
    match parsed {
        Some((gu, d)) if (1..=10).contains(&gu) && (1..=9).contains(&d) => (gu, d),
        _ => {
            tracing::warn!("ignoring invalid LUMA_T16_SPLIT={s:?} (expected GU,D with GU in 1..=10, D in 1..=9)");
            (T16_SGU, T16_SD)
        }
    }
}

fn t16_split() -> (usize, usize) {
    static SPLIT: std::sync::LazyLock<(usize, usize)> = std::sync::LazyLock::new(|| parse_t16_split(std::env::var("LUMA_T16_SPLIT").ok().as_deref()));
    *SPLIT
}

/// [DS-D104] LUMA_GPU_DUAL_K (default on; 0: one T16 / EXL3 (gu, dn) type pair per layer on GPU): allow a pure
/// T16 / EXL3 layer to place two distinct (gu, dn) type pairs on GPU side-by-side (`tab16` + unused `tab`), so
/// per-expert mixed-K quants fill 100% of GPU VRAM without starving.
pub fn gpu_dual_k() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| !std::env::var("LUMA_GPU_DUAL_K").is_ok_and(|v| v == "0"));
    *ON
}

/// [from dsx] device pointers of a T16 decode pass's scratch, carved from one buffer: per pick the int8
/// pair-word activations, group scales and sums of gate, up and down's inputs, the k-split partial outputs, and h
#[derive(Clone, Copy)]
struct T16Ptrs {
    xpg: u64,
    xpu: u64,
    xpd: u64,
    xdg: u64,
    xsg: u64,
    xdu: u64,
    xsu: u64,
    xdd: u64,
    xsd: u64,
    pg: u64,
    pu: u64,
    pd: u64,
    h: u64,
}

impl T16Ptrs {
    /// scratch bytes for `picks` (token, expert) picks, each piece 256-byte aligned
    fn bytes(picks: usize, dim: usize, inter: usize) -> usize {
        Self::layout(picks, dim, inter).1
    }
    fn layout(p: usize, d: usize, i: usize) -> ([usize; 13], usize) {
        let (sgu, sd) = t16_split();
        let (sgu_cap, sd_cap) = (sgu.max(T16_SGU), sd.max(T16_SD));
        let sizes = [p * d / 2, p * d / 2, p * i / 2, p * d / 256, p * d / 256, p * d / 256, p * d / 256, p * i / 256, p * i / 256, sgu_cap * p * i, sgu_cap * p * i, sd_cap * p * d, p * i];
        let mut offs = [0usize; 13];
        let mut o = 0;
        for (k, n) in sizes.iter().enumerate() {
            offs[k] = o;
            o += (n * 4).div_ceil(256) * 256;
        }
        (offs, o)
    }
    fn carve(base: u64, picks: usize, dim: usize, inter: usize) -> T16Ptrs {
        let (o, _) = Self::layout(picks, dim, inter);
        let at = |k: usize| base + o[k] as u64;
        T16Ptrs { xpg: at(0), xpu: at(1), xpd: at(2), xdg: at(3), xsg: at(4), xdu: at(5), xsu: at(6), xdd: at(7), xsd: at(8), pg: at(9), pu: at(10), pd: at(11), h: at(12) }
    }
}

/// The fast path's scratch for one server decode slot: slots run on their own streams at the same time
/// (`GpuExperts::swap_scratch`).
pub struct Scratch(Option<Fast>);

pub struct GpuExperts {
    buf: Buf,
    /// device residency table [layers][E] of ExpSlot (offsets into `buf`, ~0 = not here), for moe_gu / moe_down
    tab: Buf,
    /// the same for t16.cuh: only the T16 slots (`tab` has the others)
    tab16: Buf,
    /// per layer: T16 and codebook experts both resident here
    mixed: Vec<bool>,
    pub sel: Buf,
    pub wts: Buf,
    h: Buf,
    n_experts: usize,
    slots: HashMap<(usize, usize), Slot>,
    /// device buffers for one token: x in, out (sum), and scratch
    pub x: Buf,
    pub out: Buf,
    tmp_g: Buf,
    tmp_u: Buf,
    tmp_h: Buf,
    tmp_o: Buf,
    k: HashMap<&'static str, Kernel>,
    inter: usize,
    dim: usize,
    lim: f32,
    pub bytes: usize,
    /// weights repacked for the fast kernels (expert_fast.cuh); None = raw GGUF blocks (LUMA_OLD_MOE=1)
    fast: Option<Fast>,
    /// per layer: the (gate / up, down) types when the layer's experts here are T16 or EXL3 mul1 (t16.cuh
    /// t16d_* / m1d_*)
    t16: Vec<Option<(GType, GType)>>,
    /// [DS-D104] secondary T16 / EXL3 (gu, dn) type pair per layer, placed in `tab` when no codebook slots share the layer
    t16_b: Vec<Option<(GType, GType)>>,
    /// per layer: uniform codebook (gate / up, down) types for specialized moe_*_fast_* dispatch
    iq_kinds: Vec<(IqKind, IqKind)>,
    /// QW_EXP_FAST (1 = both, 2 = gu only, 3 = down only, 0 = off): dispatch specialized per-quant moe_*_fast_* kernels
    exp_fast: u8,
    /// LUMA_DUAL_K_FUSE (default on; 0 = off): fuse a dual-K EXL3 layer's two type pairs into one 5-kernel pass
    dual_k_fuse: bool,
    /// LUMA_LEND: more experts in the prefill buffers' VRAM between prompts (`tail_begin`)
    tail: Option<Tail>,
    cfg: ExpCfg,
    /// [qwen4exp-spec2] host mirror of `tab` (the adaptive tier edits it, `upload_tables` sends it); per-row residency
    /// (`enable_rows`): device and host [layers * E] (from, to) position ranges, and the device i32 row positions
    tab_host: Vec<u8>,
    rows: Option<(Buf, Vec<i32>, u64)>,
    /// [qwen4exp-spec4] `enable_copy_wait`: quant_act's plan waits for the adaptive tier's copies into the layer
    /// (device u32 flags [layers], device u32 targets [layers])
    cwait: Option<(u64, u64)>,
    /// [qwen4exp-spec4] the entries changed since the last upload (`upload_dirty`), and the pinned records it writes
    /// for `tab_patch` (allocated at the first use)
    dirty: Vec<u32>,
    dirty_on: Vec<bool>,
    patch: Option<(crate::gpu::HostBuf, u64)>,
    /// `Trade`: `tab` / `tab16` and the kinds are from before one (the tail's are up to date): made again at `tail_end`
    stale: bool,
}

/// LUMA_TRADE: an expert of the store and one of the same types from RAM that takes its slot, with a re-pick of the tail
/// (`tail_swap_begin`): `out` leaves the tables at once, `inn` enters them with the re-pick's experts
pub struct Trade {
    pub out: (usize, usize),
    pub inn: (usize, usize),
}

/// [qwen4exp-spec4] `upload_dirty`: entries per patch at most (more: the whole tables), u32 words per record
const PATCH_MAX: usize = 8192;
const PATCH_W: usize = 11;

/// LUMA_LEND's lent store: experts uploaded (from the arena, on a background stream) into the VRAM the
/// prefill buffers free between prompts, and residency tables / layer kinds of the base store plus them. Used once
/// `active` (the upload done and switched on at a token boundary); dropped before the next prompt's prefill.
struct Tail {
    /// the tail's experts and the upload's stage (owned here: freed with the tail)
    _buf: Buf,
    _stage: Buf,
    tab: Buf,
    tab16: Buf,
    mixed: Vec<bool>,
    t16: Vec<Option<(GType, GType)>>,
    t16_b: Vec<Option<(GType, GType)>>,
    iq_kinds: Vec<(IqKind, IqKind)>,
    ready: crate::gpu::Event,
    /// the upload still to enqueue, one entry per matrix: (arena bytes, type, slot, rows, k); `tail_feed`
    /// enqueues them in order and records `ready` after the last (`fed` == len)
    work: Vec<(&'static [u8], GType, u64, usize, usize)>,
    fed: usize,
    stage: u64,
    kr: (Kernel, Kernel, Kernel),
    active: bool,
    n: usize,
    bytes: usize,
    /// [wild] the tail's slots and their regions (start, bytes) in `_buf`: what an incremental re-pick frees and reuses
    slots: HashMap<(usize, usize), Slot>,
    regions: HashMap<(usize, usize), (u64, usize)>,
    /// [wild] LUMA_LEND_SWAP: a re-pick in flight (`tail_swap_begin` .. `tail_swap_poll`)
    swap: Option<Swap>,
}

/// [wild] an incremental re-pick of the active tail: the experts that left are already out of the tables in use; the
/// entering ones are uploaded into the regions they freed and these tables (with them) replace the ones in use when the
/// upload is done
struct Swap {
    tab: Buf,
    tab16: Buf,
    mixed: Vec<bool>,
    t16: Vec<Option<(GType, GType)>>,
    t16_b: Vec<Option<(GType, GType)>>,
    iq_kinds: Vec<(IqKind, IqKind)>,
    slots: HashMap<(usize, usize), Slot>,
    regions: HashMap<(usize, usize), (u64, usize)>,
    entering: Vec<(usize, usize)>,
    work: Vec<(&'static [u8], GType, u64, usize, usize)>,
    fed: usize,
    ready: crate::gpu::Event,
    bytes: usize,
    /// the store's slots with the trades' entering experts
    base: Option<HashMap<(usize, usize), Slot>>,
}

impl Drop for Swap {
    fn drop(&mut self) {
        self.ready.destroy();
    }
}

impl Drop for Tail {
    fn drop(&mut self) {
        self.ready.destroy();
    }
}

/// ExpSlot {u64 gate, up, down; i32 gu, dn} = 32 bytes per (layer, expert), offsets relative to `base` (wrapping: a
/// slot in another allocation, below `base`, still lands where it is), ~0 = not here. Two tables: `tab`
/// for the codebook kernels without the T16 slots, `tab16` for t16.cuh with only them (a layer of one kind has the same
/// entries in its table as one table of every slot).
fn slot_tables(c: &ExpCfg, maps: &[&HashMap<(usize, usize), Slot>], base: u64, fast: bool, t16: &[Option<(GType, GType)>], t16_b: &[Option<(GType, GType)>]) -> [Vec<u8>; 2] {
    let id = |t: GType| if fast { 2000 + t as u32 } else { t as u32 };
    let table = |want16: bool| -> Vec<u8> {
        let mut tab = vec![0u8; c.n_layers * c.n_experts * 32];
        for l in 0..c.n_layers {
            for e in 0..c.n_experts {
                let o = (l * c.n_experts + e) * 32;
                let keep = |sl: &&Slot| {
                    if want16 {
                        crate::t16::k2(sl.gu).is_some() && t16[l] == Some((sl.gu, sl.dn))
                    } else {
                        crate::t16::k2(sl.gu).is_none() || t16_b[l] == Some((sl.gu, sl.dn))
                    }
                };
                match maps.iter().find_map(|s| s.get(&(l, e))).filter(keep) {
                    Some(sl) => {
                        tab[o..o + 8].copy_from_slice(&sl.gate.wrapping_sub(base).to_le_bytes());
                        tab[o + 8..o + 16].copy_from_slice(&sl.up.wrapping_sub(base).to_le_bytes());
                        tab[o + 16..o + 24].copy_from_slice(&sl.down.wrapping_sub(base).to_le_bytes());
                        tab[o + 24..o + 28].copy_from_slice(&id(sl.gu).to_le_bytes());
                        tab[o + 28..o + 32].copy_from_slice(&id(sl.dn).to_le_bytes());
                    }
                    None => tab[o..o + 8].copy_from_slice(&u64::MAX.to_le_bytes()),
                }
            }
        }
        tab
    };
    [table(false), table(true)]
}

/// per layer: primary and optional secondary T16 / EXL3 mul1 (gate / up, down) types of `maps`' trellis slots,
/// whether codebook slots share the layer, and the uniform codebook (gate / up, down) types for specialized dispatch
#[allow(clippy::type_complexity)]
fn slot_kinds(c: &ExpCfg, maps: &[&HashMap<(usize, usize), Slot>]) -> Result<(Vec<Option<(GType, GType)>>, Vec<Option<(GType, GType)>>, Vec<bool>, Vec<(IqKind, IqKind)>)> {
    let mut kinds: Vec<Vec<(GType, GType)>> = vec![vec![]; c.n_layers];
    let mut iq = vec![false; c.n_layers];
    let mut iq_kinds = vec![(IqKind::Empty, IqKind::Empty); c.n_layers];
    for ((l, _), sl) in maps.iter().flat_map(|m| m.iter()) {
        match (crate::t16::k2(sl.gu), crate::t16::k2(sl.dn)) {
            (Some(_), Some(_)) => {
                let p = (sl.gu, sl.dn);
                if !kinds[*l].contains(&p) {
                    kinds[*l].push(p);
                }
            }
            _ => {
                iq[*l] = true;
                iq_kinds[*l].0.push(sl.gu);
                iq_kinds[*l].1.push(sl.dn);
            }
        }
    }
    let dual = gpu_dual_k();
    let mut t16 = vec![None; c.n_layers];
    let mut t16_b = vec![None; c.n_layers];
    for l in 0..c.n_layers {
        kinds[l].sort_by(|a, b| (b.0 as u32, b.1 as u32).cmp(&(a.0 as u32, a.1 as u32)));
        let max_k = if dual && !iq[l] { 2 } else { 1 };
        anyhow::ensure!(kinds[l].len() <= max_k, "layer {l}: {} distinct T16 / EXL3 types (max {max_k})", kinds[l].len());
        t16[l] = kinds[l].first().copied();
        t16_b[l] = kinds[l].get(1).copied();
    }
    let mixed = (0..c.n_layers).map(|l| iq[l] && t16[l].is_some()).collect();
    Ok((t16, t16_b, mixed, iq_kinds))
}

/// the T16-family kernels the stores load: T16's (t16d_gemv_*) and EXL3 mul1's (m1d_gemv_*) decode
const T16_KERNELS: &[&str] = &[
    "t16d_prep", "t16d_prep_gu", "t16d_prep_gu_dual",
    "t16d_gemv_3", "t16d_gemv_4", "t16d_gemv_5",
    "m1d_gemv_3", "m1d_gemv_4", "m1d_gemv_5", "m1d_gemv_6", "m1d_gemv_8", "m1d_gemv_10", "m1d_gemv_12",
    "m1d_gemv_3_ef", "m1d_gemv_4_ef", "m1d_gemv_5_ef", "m1d_gemv_6_ef", "m1d_gemv_8_ef", "m1d_gemv_10_ef", "m1d_gemv_12_ef",
    "m1d_gemv_gu_3", "m1d_gemv_gu_4", "m1d_gemv_gu_5", "m1d_gemv_gu_6", "m1d_gemv_gu_8", "m1d_gemv_gu_10", "m1d_gemv_gu_12",
    "m1d_gemv_gu_3_ef", "m1d_gemv_gu_4_ef", "m1d_gemv_gu_5_ef", "m1d_gemv_gu_6_ef", "m1d_gemv_gu_8_ef", "m1d_gemv_gu_10_ef", "m1d_gemv_gu_12_ef",
    "t16d_post_gu", "t16d_post_down", "t16d_post_down_p", "t16d_post_gu_prep",
    "t16d_post_gu_prep_dual", "t16d_post_gu_prep_dual_pf", "t16d_post_down_p_dual", "t16d_post_down_p_dual_pf",
    "m1d_gemv_dual_3_3", "m1d_gemv_dual_3_4", "m1d_gemv_dual_3_5", "m1d_gemv_dual_3_6", "m1d_gemv_dual_4_4",
    "m1d_gemv_dual_4_5", "m1d_gemv_dual_4_6", "m1d_gemv_dual_5_5", "m1d_gemv_dual_5_6", "m1d_gemv_dual_6_6",
    "m1d_gemv_dual_3_3_ef", "m1d_gemv_dual_3_4_ef", "m1d_gemv_dual_3_5_ef", "m1d_gemv_dual_3_6_ef", "m1d_gemv_dual_4_4_ef",
    "m1d_gemv_dual_4_5_ef", "m1d_gemv_dual_4_6_ef", "m1d_gemv_dual_5_5_ef", "m1d_gemv_dual_5_6_ef", "m1d_gemv_dual_6_6_ef",
    "m1d_gemv_gu_dual_3_3", "m1d_gemv_gu_dual_3_4", "m1d_gemv_gu_dual_3_5", "m1d_gemv_gu_dual_3_6", "m1d_gemv_gu_dual_4_4",
    "m1d_gemv_gu_dual_4_5", "m1d_gemv_gu_dual_4_6", "m1d_gemv_gu_dual_5_5", "m1d_gemv_gu_dual_5_6", "m1d_gemv_gu_dual_6_6",
    "m1d_gemv_gu_dual_3_3_ef", "m1d_gemv_gu_dual_3_4_ef", "m1d_gemv_gu_dual_3_5_ef", "m1d_gemv_gu_dual_3_6_ef", "m1d_gemv_gu_dual_4_4_ef",
    "m1d_gemv_gu_dual_4_5_ef", "m1d_gemv_gu_dual_4_6_ef", "m1d_gemv_gu_dual_5_5_ef", "m1d_gemv_gu_dual_5_6_ef", "m1d_gemv_gu_dual_6_6_ef",
    "m1d_gemv_8_ef_pf", "m1d_gemv_10_ef_pf", "m1d_gemv_12_ef_pf", "m1d_gemv_gu_8_ef_pf", "m1d_gemv_gu_10_ef_pf", "m1d_gemv_gu_12_ef_pf",
    "m1d_gemv_8_opt", "m1d_gemv_10_opt", "m1d_gemv_12_opt",
    "m1d_gemv_8_ef_opt", "m1d_gemv_10_ef_opt", "m1d_gemv_12_ef_opt",
    "m1d_gemv_8_ef_pf_opt", "m1d_gemv_10_ef_pf_opt", "m1d_gemv_12_ef_pf_opt",
    "m1d_gemv_gu_8_opt", "m1d_gemv_gu_10_opt", "m1d_gemv_gu_12_opt",
    "m1d_gemv_gu_8_ef_opt", "m1d_gemv_gu_10_ef_opt", "m1d_gemv_gu_12_ef_opt",
    "m1d_gemv_gu_8_ef_pf_opt", "m1d_gemv_gu_10_ef_pf_opt", "m1d_gemv_gu_12_ef_pf_opt",
    "t16d_post_gu_prep_pf", "t16d_post_down_p_pf",
    "t16d_post_down_p_add", "t16d_post_down_p_pf_add",
];

/// LUMA_DUAL_K_FUSE: default on; `0` disables fused single-pass dual-K EXL3 decode.
pub(crate) fn dual_k_fuse_on() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| !std::env::var("LUMA_DUAL_K_FUSE").is_ok_and(|v| v == "0"));
    *ON
}

fn dual_k_gemv_name(a: usize, b: usize, ef: bool, gu: bool) -> &'static str {
    match (gu, ef, a, b) {
        (false, false, 3, 3) => "m1d_gemv_dual_3_3",
        (false, false, 3, 4) => "m1d_gemv_dual_3_4",
        (false, false, 3, 5) => "m1d_gemv_dual_3_5",
        (false, false, 3, 6) => "m1d_gemv_dual_3_6",
        (false, false, 4, 4) => "m1d_gemv_dual_4_4",
        (false, false, 4, 5) => "m1d_gemv_dual_4_5",
        (false, false, 4, 6) => "m1d_gemv_dual_4_6",
        (false, false, 5, 5) => "m1d_gemv_dual_5_5",
        (false, false, 5, 6) => "m1d_gemv_dual_5_6",
        (false, false, 6, 6) => "m1d_gemv_dual_6_6",
        (false, true, 3, 3) => "m1d_gemv_dual_3_3_ef",
        (false, true, 3, 4) => "m1d_gemv_dual_3_4_ef",
        (false, true, 3, 5) => "m1d_gemv_dual_3_5_ef",
        (false, true, 3, 6) => "m1d_gemv_dual_3_6_ef",
        (false, true, 4, 4) => "m1d_gemv_dual_4_4_ef",
        (false, true, 4, 5) => "m1d_gemv_dual_4_5_ef",
        (false, true, 4, 6) => "m1d_gemv_dual_4_6_ef",
        (false, true, 5, 5) => "m1d_gemv_dual_5_5_ef",
        (false, true, 5, 6) => "m1d_gemv_dual_5_6_ef",
        (false, true, 6, 6) => "m1d_gemv_dual_6_6_ef",
        (true, false, 3, 3) => "m1d_gemv_gu_dual_3_3",
        (true, false, 3, 4) => "m1d_gemv_gu_dual_3_4",
        (true, false, 3, 5) => "m1d_gemv_gu_dual_3_5",
        (true, false, 3, 6) => "m1d_gemv_gu_dual_3_6",
        (true, false, 4, 4) => "m1d_gemv_gu_dual_4_4",
        (true, false, 4, 5) => "m1d_gemv_gu_dual_4_5",
        (true, false, 4, 6) => "m1d_gemv_gu_dual_4_6",
        (true, false, 5, 5) => "m1d_gemv_gu_dual_5_5",
        (true, false, 5, 6) => "m1d_gemv_gu_dual_5_6",
        (true, false, 6, 6) => "m1d_gemv_gu_dual_6_6",
        (true, true, 3, 3) => "m1d_gemv_gu_dual_3_3_ef",
        (true, true, 3, 4) => "m1d_gemv_gu_dual_3_4_ef",
        (true, true, 3, 5) => "m1d_gemv_gu_dual_3_5_ef",
        (true, true, 3, 6) => "m1d_gemv_gu_dual_3_6_ef",
        (true, true, 4, 4) => "m1d_gemv_gu_dual_4_4_ef",
        (true, true, 4, 5) => "m1d_gemv_gu_dual_4_5_ef",
        (true, true, 4, 6) => "m1d_gemv_gu_dual_4_6_ef",
        (true, true, 5, 5) => "m1d_gemv_gu_dual_5_5_ef",
        (true, true, 5, 6) => "m1d_gemv_gu_dual_5_6_ef",
        (true, true, 6, 6) => "m1d_gemv_gu_dual_6_6_ef",
        _ => unreachable!("dual_k_gemv_name: unsupported pair ({a}, {b})"),
    }
}

fn gemv_name(t: GType) -> Result<&'static str> {
    Ok(match t {
        GType::Q2_0 => "gemv_q2_0",
        GType::Ptq1_0 => "gemv_ptq1_0",
        GType::Q2K => "gemv_q2_k",
        GType::Q4K => "gemv_q4_k",
        GType::Q5K => "gemv_q5_k",
        GType::Q6K => "gemv_q6_k",
        GType::Iq3Xxs => "gemv_iq3_xxs",
        GType::Iq4Nl => "gemv_iq4_nl",
        GType::Iq4Xs => "gemv_iq4_xs",
        GType::Q3K => "gemv_q3_k",
        GType::Q8_0 => "gemv_q8_0",
        t => bail!("no GPU expert kernel for {t:?}"),
    })
}

/// Type id of `t` repacked for the fast kernels (expert_fast.cuh), the same bytes per weight; T16 (3010-3012):
/// exllamav3's tile order for t16.cuh.
pub fn repacked_id(t: GType) -> Result<i32> {
    match t {
        GType::Q2_0 | GType::Ptq1_0 | GType::Q2K | GType::Q3K | GType::Q4K | GType::Q5K | GType::Q6K | GType::Q8_0 | GType::Mxfp4 | GType::Iq2Xxs | GType::Iq2Xs | GType::Iq3Xxs | GType::Iq2S | GType::Iq1S | GType::Iq1M | GType::Iq4Nl | GType::Iq4Xs => {
            Ok(2000 + t as u32 as i32)
        }
        GType::T16K15
        | GType::T16K2
        | GType::T16K25
        | GType::Exl3M1K15
        | GType::Exl3M1K2
        | GType::Exl3M1K25
        | GType::Exl3M1K3
        | GType::Exl3M1K4
        | GType::Exl3M1K5
        | GType::Exl3M1K6 => Ok(2000 + t as u32 as i32),
        t => bail!("no fast GPU expert kernel for {t:?}"),
    }
}

/// [qwen4exp] whether the fast kernels take a repacked type-`t` matrix of `k` inputs: k % 256 == 0 for every type;
/// Q2_0 and IQ4_NL also k % 64 == 0 (a partial last x-block, e.g. qwen4exp's down projection, k = 640)
pub fn fast_k_ok(t: GType, k: usize) -> bool {
    k % 256 == 0 || (k % 64 == 0 && matches!(t, GType::Q2_0 | GType::Iq4Nl))
}

/// Enqueue: dst (a matrix of rows x k, same size as src) = src (raw GGUF blocks of type t) repacked; T16:
/// a matrix of `rows` outputs x `k` inputs, stored layout -> exllamav3's order (repack_t16), suh / svh copied.
pub fn repack(g: &Gpu, t: GType, src: u64, dst: u64, rows: usize, k: usize) -> Result<()> {
    repack_launch(g, None, (g.kernel("repack_t16")?, g.kernel("repack_expert")?, g.kernel("repack_bytes")?), t, src, dst, rows, k)
}

/// `repack` on the main stream (None) or on `s`, with the (repack_t16, repack_expert, repack_bytes) kernels looked up
#[allow(clippy::too_many_arguments)]
fn repack_launch(g: &Gpu, s: Option<&crate::gpu::BgStream>, kr: (Kernel, Kernel, Kernel), t: GType, src: u64, dst: u64, rows: usize, k: usize) -> Result<()> {
    repacked_id(t)?;
    let launch = |k: Kernel, grid, args: &[Arg]| match s {
        Some(s) => g.launch_bg(s, k, grid, 256, 0, args),
        None => g.launch(k, grid, 256, 0, args),
    };
    if let Some(k2) = crate::t16::k2(t) {
        let words = crate::t16::matrix_bytes(t, k, rows) / 4;
        return launch(kr.0, ((words as u32).div_ceil(256), 1, 1), &[Arg::I(k2 as i32), Arg::P(src), Arg::P(dst), Arg::I(k as i32), Arg::I(rows as i32)]);
    }
    // [qwen4exp-spec3] IQ3_XXS, IQ2_S, IQ4_NL: one thread per byte (repack_bytes, the same layout)
    if matches!(t, GType::Iq3Xxs | GType::Iq2S | GType::Iq4Nl) {
        let (el, by) = t.block();
        let n = rows * k / el * by;
        return launch(kr.2, ((n as u32).div_ceil(256), 1, 1), &[Arg::I(t as u32 as i32), Arg::P(src), Arg::P(dst), Arg::I(rows as i32), Arg::I(k as i32)]);
    }
    // threads: one per block ([qwen4exp] IQ4_XS: one per 32 weights, as IQ4_NL)
    let blocks = rows * k / if t == GType::Iq4Xs { 32 } else { t.block().0 };
    launch(kr.1, ((blocks as u32).div_ceil(256), 1, 1), &[Arg::I(t as u32 as i32), Arg::P(src), Arg::P(dst), Arg::I(rows as i32), Arg::I(k as i32)])
}

impl GpuExperts {
    /// Upload `which` (layer, expert) pairs into one device buffer on `g`, repacked for the fast kernels unless
    /// LUMA_OLD_MOE is set.
    pub fn new(g: &Gpu, m: &Model, which: &[(usize, usize)]) -> Result<GpuExperts> {
        let c = &m.cfg;
        let cfg = ExpCfg { n_layers: c.n_layers, n_experts: c.n_experts, inter: c.inter, dim: c.dim, lim: c.swiglu_limit };
        let items: Vec<((usize, usize), RawExpert)> = which
            .iter()
            .map(|&(l, e)| {
                let x = &m.layers[l].experts[e];
                ((l, e), RawExpert { gate: x.gate.bytes(), up: x.up.bytes(), down: x.down.bytes(), gu: x.gate.ty, dn: x.down.ty })
            })
            .collect();
        // read by O_DIRECT in pinned batches (Staged) unless LUMA_LOAD_SERIAL=1
        let direct = match &m.src {
            crate::model::Source::Gguf(gg) if !load_serial() => Some(Direct::open(gg)?),
            _ => None,
        };
        Self::build_from(g, cfg, &items, std::env::var_os("LUMA_OLD_MOE").is_none(), direct)
    }

    /// Upload experts given as raw GGUF bytes; `fast` = repacked for the fast kernels (else raw, for moe_gu / moe_down).
    pub fn build(g: &Gpu, c: ExpCfg, items: &[((usize, usize), RawExpert)], fast: bool) -> Result<GpuExperts> {
        Self::build_from(g, c, items, fast, None)
    }

    /// `build`, the bytes read through `direct` (the items' slices are its model's) in pinned batches (Staged) if
    /// given, else copied from the slices one matrix at a time.
    fn build_from(g: &Gpu, c: ExpCfg, items: &[((usize, usize), RawExpert)], fast: bool, direct: Option<Direct>) -> Result<GpuExperts> {
        if fast && (c.dim % 256 != 0 || c.inter % 64 != 0) {
            bail!("fast expert kernels need dim a multiple of 256 and inter of 64");
        }
        if fast && let Some(((l, e), x)) = items.iter().find(|(_, x)| crate::t16::k2(x.gu).is_none() && !fast_k_ok(x.dn, c.inter)) {
            bail!("layer {l} expert {e}: fast down kernel for {:?} needs inter ({}) a multiple of 256", x.dn, c.inter);
        }
        // matrices 256-byte aligned (the fast kernels load 16-byte vectors)
        let al = |n: usize| n.next_multiple_of(256);
        let total: usize = items.iter().map(|(_, x)| al(x.gate.len()) + al(x.up.len()) + al(x.down.len())).sum();
        let buf = g.alloc(total.max(1))?;
        let stage = if fast { Some(g.alloc(items.iter().map(|(_, x)| x.gate.len().max(x.down.len())).max().unwrap_or(1))?) } else { None };
        let mut slots = HashMap::new();
        // t16 / t16_b / mixed / iq_kinds computed deterministically via slot_kinds after collecting slots
        let mut off = 0u64;
        let staged = direct.map(|d| Staged::new(g, d, items)).transpose()?;
        // pinned batches: copies queued (the batch's buffer is reused after its event); slices: pageable memory,
        // each copy waited for
        let copy = |dst: u64, b: &[u8]| if staged.is_some() { g.htod(dst, b) } else { g.htod_sync(dst, b) };
        let batches = staged.as_ref().map_or_else(|| vec![0..items.len()], |s| s.batches.clone());
        for (bi, r) in batches.into_iter().enumerate() {
            // each item's gate, up, down bytes
            let host: Vec<&[u8]> = match &staged {
                Some(s) => s.load(bi, items)?,
                None => items[r.clone()].iter().flat_map(|(_, x)| [x.gate, x.up, x.down]).collect(),
            };
            for (i, ((l, e), x)) in items[r].iter().enumerate() {
                let mut put = |b: &[u8], t: GType, rows: usize, k: usize| -> Result<u64> {
                    let p = buf.ptr + off;
                    match &stage {
                        Some(s) => {
                            copy(s.ptr, b)?;
                            repack(g, t, s.ptr, p, rows, k)?;
                        }
                        None => copy(p, b)?,
                    }
                    off += al(b.len()) as u64;
                    Ok(p)
                };
                // T16 only through the fast store; an expert's roles both T16 or neither (role-mixed experts
                // stay off the GPU stores: place() skips them); a layer may hold T16 and codebook experts side by side
                let is_t16 = |t: GType| crate::t16::k2(t).is_some();
                anyhow::ensure!(is_t16(x.gu) == is_t16(x.dn), "layer {l} expert {e}: T16 gate/up with a codebook down or back");
                anyhow::ensure!(fast || !is_t16(x.gu), "T16 experts need the fast store (unset LUMA_OLD_MOE)");
                // type-count validation runs in slot_kinds below
                for t in [x.gu, x.dn] {
                    if fast { repacked_id(t)?; } else { gemv_name(t)?; }
                }
                let (gp, up, dp) = (put(host[3 * i], x.gu, c.inter, c.dim)?, put(host[3 * i + 1], x.gu, c.inter, c.dim)?, put(host[3 * i + 2], x.dn, c.dim, c.inter)?);
                slots.insert((*l, *e), Slot { gate: gp, up, down: dp, gu: x.gu, dn: x.dn });
            }
            if let Some(s) = &staged {
                s.queued(bi)?;
            }
        }
        let (t16, t16_b, mixed, iq_kinds) = slot_kinds(&c, &[&slots])?;
        g.sync()?;
        drop(staged);
        drop(stage);
        let [t0, t1] = slot_tables(&c, &[&slots], buf.ptr, fast, &t16, &t16_b);
        let (tab, tab16) = (g.upload(&t0)?, g.upload(&t1)?);
        let tab_host = t0;
        let mut k = HashMap::new();
        for n in [
            "gemv_q2_0", "gemv_ptq1_0", "gemv_q2_k", "gemv_q3_k", "gemv_q4_k", "gemv_q5_k", "gemv_q6_k", "gemv_iq3_xxs", "gemv_iq4_nl", "gemv_iq4_xs", "gemv_q8_0",
            "swiglu_s", "add_inplace", "moe_gu", "moe_down", "quant_act", "moe_gu_fast", "moe_down_fast",
            "moe_gu_fast_i2s", "moe_gu_fast_i3xxs", "moe_gu_fast_i4xs", "moe_down_fast_i4nl", "moe_down_fast_q2",
            "tab_patch", "repack_t16", "repack_expert", "repack_bytes",
        ] {
            k.insert(n, g.kernel(n)?);
        }
        let has_t16 = t16.iter().any(|v| v.is_some());
        if has_t16 {
            for n in T16_KERNELS {
                k.insert(n, g.kernel(n)?);
            }
        }
        let f = |n: usize| g.alloc_zeroed(n * 4);
        let fast = if fast { Some(Fast::new(g, c.dim, c.inter, has_t16)?) } else { None };
        Ok(GpuExperts {
            buf,
            tab,
            tab16,
            mixed,
            sel: g.alloc_zeroed(4 * MAXT * MAXK)?,
            wts: g.alloc_zeroed(4 * MAXT * MAXK)?,
            h: f(16 * c.inter)?,
            n_experts: c.n_experts,
            slots,
            x: f(MAXT * c.dim)?,
            out: f(MAXT * c.dim)?,
            tmp_g: f(c.inter)?,
            tmp_u: f(c.inter)?,
            tmp_h: f(c.inter)?,
            tmp_o: f(c.dim)?,
            k,
            inter: c.inter,
            dim: c.dim,
            lim: c.lim,
            bytes: total,
            fast,
            t16,
            t16_b,
            iq_kinds,
            exp_fast: exp_fast_default(),
            dual_k_fuse: dual_k_fuse_on(),
            tail: None,
            cfg: c,
            tab_host,
            rows: None,
            cwait: None,
            dirty: vec![],
            dirty_on: vec![false; c.n_layers * c.n_experts],
            patch: None,
            stale: false,
        })
    }

    fn mark(&mut self, i: usize) {
        if !self.dirty_on[i] {
            self.dirty_on[i] = true;
            self.dirty.push(i as u32);
        }
    }

    /// [qwen4exp-spec2] The adaptive tier (qwen/gpu/tier.rs): (l, e) leaves the store; returns its region (the slot's
    /// start). The tables change in their host mirrors only (`upload_tables` sends them).
    pub fn remove(&mut self, l: usize, e: usize) -> Result<u64> {
        anyhow::ensure!(self.tail.is_none() && self.fast.is_some(), "remove: needs the repacked store without a lent tail");
        let s = self.slots.remove(&(l, e)).ok_or_else(|| anyhow::anyhow!("remove: layer {l} expert {e} is not in the store"))?;
        let i = l * self.n_experts + e;
        self.tab_host[i * 32..i * 32 + 8].copy_from_slice(&u64::MAX.to_le_bytes());
        self.mark(i);
        self.set_rows(l, e, 0, i32::MAX);
        Ok(s.gate)
    }

    /// [qwen4exp-spec2] (l, e) into the free region at `at`: its gate, up and down matrices (`bytes`, as the GGUF holds
    /// them; the repacked ones are as long) one after another, 256-byte aligned (the caller sized the region),
    /// repacked from the raw matrices at device addresses `src` on `s` (None: the main stream); resident for the rows
    /// at positions from .. to (`enable_rows`).
    #[allow(clippy::too_many_arguments)]
    pub fn insert(&mut self, g: &Gpu, s: Option<&crate::gpu::BgStream>, at: u64, l: usize, e: usize, ty: (GType, GType), bytes: [usize; 3], src: [u64; 3], rows: (i32, i32)) -> Result<()> {
        anyhow::ensure!(self.tail.is_none() && self.fast.is_some(), "insert: needs the repacked store without a lent tail");
        anyhow::ensure!(!self.slots.contains_key(&(l, e)), "insert: layer {l} expert {e} is in the store already");
        // insert / upload_dirty patch `tab` only: a T16 expert would be missing from `tab16` (build places those)
        anyhow::ensure!(crate::t16::k2(ty.0).is_none() && crate::t16::k2(ty.1).is_none(), "insert: layer {l} expert {e}: T16 experts only through build");
        let sl = self.repack_slot(g, s, at, ty, bytes, src)?;
        self.slots.insert((l, e), sl);
        self.iq_kinds[l].0.push(sl.gu);
        self.iq_kinds[l].1.push(sl.dn);
        let (o, b) = ((l * self.n_experts + e) * 32, self.buf.ptr);
        let t = &mut self.tab_host[o..o + 32];
        t[0..8].copy_from_slice(&sl.gate.wrapping_sub(b).to_le_bytes());
        t[8..16].copy_from_slice(&sl.up.wrapping_sub(b).to_le_bytes());
        t[16..24].copy_from_slice(&sl.down.wrapping_sub(b).to_le_bytes());
        t[24..28].copy_from_slice(&(2000 + sl.gu as u32).to_le_bytes());
        t[28..32].copy_from_slice(&(2000 + sl.dn as u32).to_le_bytes());
        self.mark(l * self.n_experts + e);
        self.set_rows(l, e, rows.0, rows.1);
        Ok(())
    }

    /// [qwen4exp-spec3] Enqueue on `s` (None: the main stream): the raw matrices at `src` repacked into the region at
    /// `at` as `insert` lays them out; the tables unchanged.
    pub fn repack_into(&self, g: &Gpu, s: Option<&crate::gpu::BgStream>, at: u64, ty: (GType, GType), bytes: [usize; 3], src: [u64; 3]) -> Result<()> {
        self.repack_slot(g, s, at, ty, bytes, src).map(|_| ())
    }

    fn repack_slot(&self, g: &Gpu, s: Option<&crate::gpu::BgStream>, at: u64, ty: (GType, GType), bytes: [usize; 3], src: [u64; 3]) -> Result<Slot> {
        let al = |n: usize| n.next_multiple_of(256) as u64;
        let sl = Slot { gate: at, up: at + al(bytes[0]), down: at + al(bytes[0]) + al(bytes[1]), gu: ty.0, dn: ty.1 };
        let (i, d) = (self.cfg.inter, self.cfg.dim);
        let kr = (self.k["repack_t16"], self.k["repack_expert"], self.k["repack_bytes"]);
        repack_launch(g, s, kr, sl.gu, src[0], sl.gate, i, d)?;
        repack_launch(g, s, kr, sl.gu, src[1], sl.up, i, d)?;
        repack_launch(g, s, kr, sl.dn, src[2], sl.down, d, i)?;
        Ok(sl)
    }

    /// [qwen4exp-spec2] a resident expert serves the rows at positions from .. to (host mirror; needs `enable_rows`
    /// to matter)
    pub fn set_rows(&mut self, l: usize, e: usize, from: i32, to: i32) {
        let i = l * self.n_experts + e;
        if let Some(w) = self.rows.as_mut() {
            w.1[2 * i] = from;
            w.1[2 * i + 1] = to;
            self.mark(i);
        }
    }

    /// [qwen4exp-spec2] Per-row residency: a resident expert serves a row only when the row's position (device i32
    /// `rowpos[t]`, row t of the call) is in its from .. to (`insert` / `set_rows`; default every position). Returns
    /// true when it was off: launches captured before (CUDA graphs) lack the table and must be captured again.
    pub fn enable_rows(&mut self, g: &Gpu, rowpos: u64) -> Result<bool> {
        if self.rows.is_some() {
            return Ok(false);
        }
        let n = self.cfg.n_layers * self.n_experts;
        let host: Vec<i32> = (0..2 * n).map(|i| if i % 2 == 0 { 0 } else { i32::MAX }).collect();
        self.rows = Some((g.upload(&host)?, host, rowpos));
        Ok(true)
    }

    /// [qwen4exp-spec4] Each layer's expert kernels wait until the u32 at flag + 4 * layer is >= the one at need + 4 *
    /// layer (quant_act's plan, before any weight is read). Returns true when it was off: launches captured before (CUDA
    /// graphs) lack the flags and must be captured again.
    pub fn enable_copy_wait(&mut self, flag: u64, need: u64) -> bool {
        let fresh = self.cwait.is_none();
        self.cwait = Some((flag, need));
        fresh
    }

    /// [qwen4exp-spec2] every resident expert and its slot (gate address)
    pub fn occupancy(&self) -> HashMap<(usize, usize), u64> {
        self.slots.iter().map(|(k, s)| (*k, s.gate)).collect()
    }

    /// [qwen4exp-spec2] the residency tables' host mirrors to the device (in stream order; waits)
    pub fn upload_tables(&mut self, g: &Gpu) -> Result<()> {
        g.htod_sync(self.tab.ptr, &self.tab_host)?;
        if let Some((b, h, _)) = &self.rows {
            g.htod_sync(b.ptr, h)?;
        }
        self.clear_dirty();
        Ok(())
    }

    fn clear_dirty(&mut self) {
        for &i in &self.dirty {
            self.dirty_on[i as usize] = false;
        }
        self.dirty.clear();
    }

    /// [qwen4exp-spec4] The entries changed since the last upload to the device, in stream order without waiting: their
    /// records into pinned host memory, read by `tab_patch` (no other patch may be in flight: the caller's stream has
    /// finished the last one). Over PATCH_MAX entries: `upload_tables`.
    pub fn upload_dirty(&mut self, g: &Gpu) -> Result<()> {
        let n = self.dirty.len();
        if n == 0 {
            return Ok(());
        }
        if n > PATCH_MAX {
            return self.upload_tables(g);
        }
        if self.patch.is_none() {
            let hb = crate::gpu::HostBuf::new(PATCH_MAX * PATCH_W * 4)?;
            let dev = hb.dev_ptr(g)?;
            self.patch = Some((hb, dev));
        }
        let (hb, dev) = self.patch.as_mut().unwrap();
        let rec = hb.as_mut_slice::<u32>();
        for (j, &i) in self.dirty.iter().enumerate() {
            let (i, r) = (i as usize, &mut rec[j * PATCH_W..(j + 1) * PATCH_W]);
            r[0] = i as u32;
            for w in 0..8 {
                r[1 + w] = u32::from_le_bytes(self.tab_host[i * 32 + 4 * w..i * 32 + 4 * w + 4].try_into().unwrap());
            }
            let (from, to) = self.rows.as_ref().map_or((0, i32::MAX), |w| (w.1[2 * i], w.1[2 * i + 1]));
            r[9] = from as u32;
            r[10] = to as u32;
        }
        let rows = self.rows.as_ref().map_or(0, |w| w.0.ptr);
        let dev = *dev;
        g.launch(self.k["tab_patch"], ((n as u32).div_ceil(128), 1, 1), 128, 0, &[Arg::I(n as i32), Arg::P(dev), Arg::P(self.tab.ptr), Arg::P(rows)])?;
        self.clear_dirty();
        Ok(())
    }

    /// device pointers (gate, up, down) of a resident expert and the type ids of gate/up and down as dequant_f16
    /// takes them (ggml id, or 2000 + id when repacked)
    pub fn slot_ptrs(&self, l: usize, e: usize) -> Option<(u64, u64, u64, i32, i32)> {
        let off = if self.fast.is_some() { 2000 } else { 0 };
        self.slots.get(&(l, e)).map(|s| (s.gate, s.up, s.down, off + s.gu as u32 as i32, off + s.dn as u32 as i32))
    }

    /// `slot_ptrs`, or the active tail's (LUMA_LEND_KEEP: a short prompt's prefill runs with the tail on;
    /// its experts are repacked as the store's fast ones are)
    pub fn slot_ptrs_live(&self, l: usize, e: usize) -> Option<(u64, u64, u64, i32, i32)> {
        self.slot_ptrs(l, e).or_else(|| match &self.tail {
            Some(t) if t.active => t.slots.get(&(l, e)).map(|s| (s.gate, s.up, s.down, 2000 + s.gu as u32 as i32, 2000 + s.dn as u32 as i32)),
            _ => None,
        })
    }

    /// LUMA_ARENA_HASH's check of the store: SHA-256 of every expert's (repacked) gate, up, down bytes, in
    /// (layer, expert) order (the alignment padding between them never written, so left out)
    pub fn sha256(&self, g: &Gpu, m: &Model) -> Result<sha2::digest::Output<sha2::Sha256>> {
        use sha2::Digest;
        let mut keys: Vec<&(usize, usize)> = self.slots.keys().collect();
        keys.sort_unstable();
        let mut h = sha2::Sha256::new();
        for &(l, e) in keys {
            let (s, x) = (&self.slots[&(l, e)], &m.layers[l].experts[e]);
            for (p, n) in [(s.gate, x.gate.bytes().len()), (s.up, x.up.bytes().len()), (s.down, x.down.bytes().len())] {
                h.update(g.download::<u8>(p, n)?);
            }
        }
        Ok(h.finalize())
    }

    pub fn has(&self, l: usize, e: usize) -> bool {
        self.slots.contains_key(&(l, e))
    }

    /// `has`, or in the active tail
    pub fn has_live(&self, l: usize, e: usize) -> bool {
        self.has(l, e) || self.tail.as_ref().is_some_and(|t| t.active && t.slots.contains_key(&(l, e)))
    }

    /// [qwen4exp] the slots in the last `bytes` of the store's buffer (the store is filled in rank order, so these are
    /// its coldest experts): (start of the first such slot, bytes from there to the buffer's end, their (layer, expert)
    /// pairs ascending). The batched prefill borrows that VRAM for a long prompt and refills the slots after.
    pub fn tail_slots(&self, bytes: usize) -> (u64, usize, Vec<(usize, usize)>) {
        let end = self.buf.ptr + self.buf.bytes as u64;
        let cut = end.saturating_sub(bytes as u64).max(self.buf.ptr);
        let mut items: Vec<(usize, usize)> = self.slots.iter().filter(|(_, s)| s.gate >= cut).map(|(k, _)| *k).collect();
        items.sort_unstable();
        let start = items.iter().map(|k| self.slots[k].gate).min().unwrap_or(end);
        (start, (end - start) as usize, items)
    }

    /// [qwen4exp-spec4] the resident experts whose slot starts in [start, end), ascending (layer, expert)
    pub fn slots_in(&self, start: u64, end: u64) -> Vec<(usize, usize)> {
        let mut items: Vec<(usize, usize)> = self.slots.iter().filter(|(_, s)| s.gate >= start && s.gate < end).map(|(k, _)| *k).collect();
        items.sort_unstable();
        items
    }

    /// [qwen4exp-spec4] the end of the store's buffer
    pub fn buf_end(&self) -> u64 {
        self.buf.ptr + self.buf.bytes as u64
    }

    /// [qwen4exp] Enqueue on the main stream: resident expert (l, e)'s slot rewritten from its raw GGUF matrices at
    /// device addresses `src` (gate, up, down), repacked as the store holds them (the prefill's refill of lent slots).
    pub fn refill_slot(&self, g: &Gpu, l: usize, e: usize, src: [u64; 3]) -> Result<()> {
        let s = *self.slots.get(&(l, e)).ok_or_else(|| anyhow::anyhow!("refill_slot: layer {l} expert {e} is not in the store"))?;
        anyhow::ensure!(self.fast.is_some(), "refill_slot: the store is not repacked");
        let (i, d) = (self.cfg.inter, self.cfg.dim);
        repack(g, s.gu, src[0], s.gate, i, d)?;
        repack(g, s.gu, src[1], s.up, i, d)?;
        repack(g, s.dn, src[2], s.down, d, i)
    }

    /// true when the weights are in the fast-kernel layout
    pub fn is_fast(&self) -> bool {
        self.fast.is_some()
    }

    /// QW_EXP_FAST toggle: specialized per-quant moe_*_fast_* kernels (true) vs generic moe_gu_fast / moe_down_fast
    pub fn set_exp_fast(&mut self, on: bool) {
        self.exp_fast = if on { 1 } else { 0 };
    }

    /// LUMA_DUAL_K_FUSE toggle (for testing fused vs unfused dual-K EXL3 decode)
    pub fn set_dual_k_fuse(&mut self, on: bool) {
        self.dual_k_fuse = on;
    }

    /// LUMA_LEND: enqueue on `s` the upload of `items` (raw GGUF bytes in page-locked memory: the arena's)
    /// into a new device buffer, repacked as this store's (fast) are, after uploading the residency tables of this store
    /// plus them; they take part from `tail_poll` / `tail_wait` on (`tail_end` drops them). Nothing here waits for the
    /// upload: decode goes on beside it. `cap` (0 = tight sum of `items`) sets the tail buffer's byte span for
    /// `LUMA_LEND_DEFRAG=1` and allocates `stage`/`tab`/`tab16` first so the top of the buffer can shrink cleanly.
    pub fn tail_begin(&mut self, g: &Gpu, s: &crate::gpu::BgStream, items: &[((usize, usize), RawExpert)], cap: usize, defrag: bool) -> Result<()> {
        anyhow::ensure!(self.fast.is_some() && self.tail.is_none(), "tail_begin: needs the repacked store and no tail");
        let c = self.cfg;
        let al = |n: usize| n.next_multiple_of(256);
        let total: usize = items.iter().map(|(_, x)| al(x.gate.len()) + al(x.up.len()) + al(x.down.len())).sum();
        let span = if defrag { cap.max(total).max(1) } else { total.max(1) };
        // allocate stage and tables before buf so with `with_carve` (and elastic KV) they sit at the permanent low end of the slab
        let stage = g.alloc(items.iter().map(|(_, x)| x.gate.len().max(x.down.len())).max().unwrap_or(1))?;
        let tab_len = c.n_layers * c.n_experts * 32;
        let (tab, tab16) = (g.alloc(tab_len)?, g.alloc(tab_len)?);
        let buf = g.alloc(span)?;
        // the layout first: the tables go up before the experts (a copy from pageable memory waits for the stream)
        let mut order: Vec<usize> = (0..items.len()).collect();
        if defrag {
            order.sort_by(|&a, &b| {
                let sa = al(items[a].1.gate.len()) + al(items[a].1.up.len()) + al(items[a].1.down.len());
                let sb = al(items[b].1.gate.len()) + al(items[b].1.up.len()) + al(items[b].1.down.len());
                sb.cmp(&sa).then(a.cmp(&b))
            });
        }
        let mut slots = HashMap::new();
        let mut regions = HashMap::new();
        let mut off = buf.ptr;
        for &idx in &order {
            let ((l, e), x) = &items[idx];
            anyhow::ensure!(!self.slots.contains_key(&(*l, *e)), "tail_begin: layer {l} expert {e} is in the store already");
            for t in [x.gu, x.dn] {
                repacked_id(t)?;
            }
            let start = off;
            let mut at = |n: usize| {
                let p = off;
                off += al(n) as u64;
                p
            };
            let (gate, up, down) = (at(x.gate.len()), at(x.up.len()), at(x.down.len()));
            slots.insert((*l, *e), Slot { gate, up, down, gu: x.gu, dn: x.dn });
            regions.insert((*l, *e), (start, (off - start) as usize));
        }
        let (t16, t16_b, mixed, iq_kinds) = slot_kinds(&c, &[&self.slots, &slots])?;
        let [a, b] = slot_tables(&c, &[&self.slots, &slots], self.buf.ptr, true, &t16, &t16_b);
        g.htod_bg(s, tab.ptr, &a)?;
        g.htod_bg(s, tab16.ptr, &b)?;
        // T16 layers the store did not have: their kernels and scratch
        if t16.iter().any(|v| v.is_some()) && !self.k.contains_key("t16d_prep") {
            for n in T16_KERNELS {
                self.k.insert(n, g.kernel(n)?);
            }
        }
        if t16.iter().any(|v| v.is_some()) && self.fast.as_ref().is_some_and(|f| f.t16.is_none()) {
            self.fast = Some(Fast::new(g, c.dim, c.inter, true)?);
        }
        // each matrix through the stage (the stream orders the reuse), repacked into its slot: listed here, enqueued by
        // `tail_feed` (a few hundred per decode step, while the step runs) or all at once by `tail_wait`
        let kr = (self.k["repack_t16"], self.k["repack_expert"], self.k["repack_bytes"]);
        let mut work = Vec::with_capacity(3 * items.len());
        for &idx in &order {
            let ((l, e), x) = &items[idx];
            let sl = &slots[&(*l, *e)];
            for (b, t, p, rows, k) in [(x.gate, x.gu, sl.gate, c.inter, c.dim), (x.up, x.gu, sl.up, c.inter, c.dim), (x.down, x.dn, sl.down, c.dim, c.inter)] {
                // the arena outlives every tail (it is the process' pinned host memory)
                work.push((unsafe { std::mem::transmute::<&[u8], &'static [u8]>(b) }, t, p, rows, k));
            }
        }
        let ready = g.event()?;
        let stage_ptr = stage.ptr;
        self.tail = Some(Tail { _buf: buf, _stage: stage, tab, tab16, mixed, t16, t16_b, iq_kinds, ready, work, fed: 0, stage: stage_ptr, kr, active: false, n: items.len(), bytes: span, slots, regions, swap: None });
        Ok(())
    }

    /// Enqueue up to `n` more of the tail's matrix uploads on `s` (`ready` recorded after the last one).
    /// Between steps, or while a step runs on the other streams.
    pub fn tail_feed(&mut self, g: &Gpu, s: &crate::gpu::BgStream, n: usize) -> Result<()> {
        let Some(t) = self.tail.as_mut() else { return Ok(()) };
        if t.fed == t.work.len() {
            // [wild] then an incremental re-pick's uploads, the same way
            if let Some(sw) = t.swap.as_mut().filter(|sw| sw.fed < sw.work.len()) {
                let end = sw.work.len().min(sw.fed.saturating_add(n));
                for &(b, ty, p, rows, k) in &sw.work[sw.fed..end] {
                    g.htod_bg(s, t.stage, b)?;
                    repack_launch(g, Some(s), t.kr, ty, t.stage, p, rows, k)?;
                }
                sw.fed = end;
                if sw.fed == sw.work.len() {
                    g.record_bg(sw.ready, s)?;
                }
            }
            return Ok(());
        }
        let end = t.work.len().min(t.fed.saturating_add(n));
        for &(b, ty, p, rows, k) in &t.work[t.fed..end] {
            g.htod_bg(s, t.stage, b)?;
            repack_launch(g, Some(s), t.kr, ty, t.stage, p, rows, k)?;
        }
        t.fed = end;
        if t.fed == t.work.len() {
            g.record_bg(t.ready, s)?;
        }
        Ok(())
    }

    /// [wild] LUMA_LEND_SWAP: begin an incremental re-pick of the active tail. `leaving` go out of the tables in use now
    /// (the CPU computes them from the next step on); `entering` (in priority order) are placed best-fit into the regions
    /// the leaving ones free and their uploads listed (`tail_feed` enqueues them); `tail_swap_poll` switches to the tables
    /// with them once the upload is done. Returns the entering experts placed. Between steps only, with no upload pending.
    /// `extra`: free regions of the tail's buffer besides the leaving ones (LUMA_LEND_KEEP: where a short
    /// prompt's prefill buffers were), each split among as many entering experts as it holds.
    #[allow(clippy::type_complexity)]
    pub fn tail_swap_begin(&mut self, g: &Gpu, s: &crate::gpu::BgStream, leaving: &[(usize, usize)], entering: &[((usize, usize), RawExpert)], extra: &[(u64, usize)], defrag: bool, scores: Option<&HashMap<(usize, usize), f64>>, trades: &[(Trade, RawExpert)]) -> Result<(Vec<(usize, usize)>, Vec<(usize, usize)>)> {
        let c = self.cfg;
        let al = |n: usize| n.next_multiple_of(256);
        let (mut base_a, mut base_b, mut trade_work) = (HashMap::new(), HashMap::new(), vec![]);
        if !trades.is_empty() {
            base_a = self.slots.clone();
            for (t, _) in trades {
                anyhow::ensure!(base_a.remove(&t.out).is_some(), "trade: {:?} is not in the store", t.out);
            }
            base_b = base_a.clone();
            for (t, x) in trades {
                let sl = self.slots[&t.out];
                anyhow::ensure!((sl.gu, sl.dn) == (x.gu, x.dn), "trade: {:?} and {:?} differ in their types", t.out, t.inn);
                anyhow::ensure!(base_b.insert(t.inn, sl).is_none(), "trade: {:?} is in the store already", t.inn);
                for (b, ty, p, rows, kk) in [(x.gate, x.gu, sl.gate, c.inter, c.dim), (x.up, x.gu, sl.up, c.inter, c.dim), (x.down, x.dn, sl.down, c.dim, c.inter)] {
                    trade_work.push((unsafe { std::mem::transmute::<&[u8], &'static [u8]>(b) }, ty, p, rows, kk));
                }
            }
        }
        let (base, base_in) = if trades.is_empty() { (&self.slots, &self.slots) } else { (&base_a, &base_b) };
        let Some(t) = self.tail.as_mut() else { bail!("tail_swap_begin: no tail") };
        anyhow::ensure!(t.active && t.fed == t.work.len() && t.swap.is_none(), "tail_swap_begin: the tail must be on and idle");
        let (mut slots_a, mut regions) = (t.slots.clone(), t.regions.clone());
        let mut slots_b = slots_a.clone();
        let mut bytes: usize = trade_work.iter().map(|w| w.0.len()).sum();
        let (mut placed, mut extra_leaving, mut work) = (vec![], vec![], trade_work);
        if defrag {
            for k in leaving {
                slots_a.remove(k);
                slots_b.remove(k);
                regions.remove(k);
            }
            let buf_lo = t._buf.ptr;
            let buf_hi = buf_lo + t.bytes as u64;
            let mut occ: Vec<(u64, usize)> = regions.values().copied().collect();
            occ.sort_unstable_by_key(|r| r.0);
            let mut free: Vec<(u64, usize)> = vec![];
            let mut cur_p = buf_lo;
            for (st, ln) in occ {
                if st > cur_p {
                    free.push((cur_p, (st - cur_p) as usize));
                }
                cur_p = cur_p.max(st + ln as u64);
            }
            if cur_p < buf_hi {
                free.push((cur_p, (buf_hi - cur_p) as usize));
            }
            // descending size, then priority (First/Best-Fit Decreasing prevents small experts from splitting 13 MB holes)
            let mut ord: Vec<(usize, usize)> = entering
                .iter()
                .enumerate()
                .filter(|(_, (k, _))| !base_in.contains_key(k) && !slots_b.contains_key(k))
                .map(|(i, (_, x))| (i, al(x.gate.len()) + al(x.up.len()) + al(x.down.len())))
                .collect();
            ord.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
            let mut placed_set = std::collections::HashSet::new();
            let mut unplaced: Vec<(usize, usize)> = vec![];
            for (idx, need) in ord {
                let (k, x) = &entering[idx];
                let best = free.iter().enumerate().filter(|(_, r)| r.1 >= need).min_by_key(|(_, r)| r.1).map(|(i, _)| i);
                if let Some(i) = best {
                    let (start, len) = free.remove(i);
                    if len - need >= 256 {
                        free.push((start + need as u64, len - need));
                    }
                    let sl = Slot { gate: start, up: start + al(x.gate.len()) as u64, down: start + (al(x.gate.len()) + al(x.up.len())) as u64, gu: x.gu, dn: x.dn };
                    for (b, ty, p, rows, kk) in [(x.gate, x.gu, sl.gate, c.inter, c.dim), (x.up, x.gu, sl.up, c.inter, c.dim), (x.down, x.dn, sl.down, c.dim, c.inter)] {
                        work.push((unsafe { std::mem::transmute::<&[u8], &'static [u8]>(b) }, ty, p, rows, kk));
                    }
                    slots_b.insert(*k, sl);
                    regions.insert(*k, (start, need));
                    placed.push(*k);
                    placed_set.insert(*k);
                    bytes += need;
                } else {
                    unplaced.push((idx, need));
                }
            }
            // Adjacent-cold-evict: if a hot entering expert could not fit due to external fragmentation, displace at most
            // 2 colder surviving neighbors (total score < entering score) to create a contiguous span >= need.
            if let Some(sc) = scores && !unplaced.is_empty() {
                unplaced.sort_by_key(|&(idx, _)| idx); // hottest first
                for (idx, need) in unplaced {
                    let (k, x) = &entering[idx];
                    let k_sc = sc.get(k).copied().unwrap_or(0.0);
                    let mut items_s: Vec<((usize, usize), (u64, usize))> = regions.iter().map(|(&ek, &r)| (ek, r)).collect();
                    items_s.sort_unstable_by_key(|&(_, r)| r.0);
                    let mut runs: Vec<(u64, usize, Option<(usize, usize)>)> = Vec::with_capacity(items_s.len() * 2 + 1);
                    let mut pos = buf_lo;
                    for (ek, (est, eln)) in items_s {
                        if est > pos {
                            runs.push((pos, (est - pos) as usize, None));
                        }
                        runs.push((est, eln, Some(ek)));
                        pos = pos.max(est + eln as u64);
                    }
                    if pos < buf_hi {
                        runs.push((pos, (buf_hi - pos) as usize, None));
                    }
                    let mut best: Option<(f64, usize, Vec<(usize, usize)>, u64)> = None;
                    for i in 0..runs.len() {
                        let st = runs[i].0;
                        let mut acc = 0usize;
                        let mut victims: Vec<(usize, usize)> = vec![];
                        let mut vscore = 0.0f64;
                        for &( _, rln, rek) in &runs[i..] {
                            if let Some(ek) = rek {
                                if placed_set.contains(&ek) {
                                    break;
                                }
                                victims.push(ek);
                                vscore += sc.get(&ek).copied().unwrap_or(0.0);
                                if victims.len() > 2 || vscore >= k_sc {
                                    break;
                                }
                            }
                            acc += rln;
                            if acc >= need {
                                let better = match &best {
                                    None => true,
                                    Some((bs, bn, _, _)) => vscore < *bs || (vscore == *bs && victims.len() < *bn),
                                };
                                if better {
                                    best = Some((vscore, victims.len(), victims, st));
                                }
                                break;
                            }
                        }
                    }
                    if let Some((_, _, victims, start)) = best {
                        for vk in victims {
                            slots_a.remove(&vk);
                            slots_b.remove(&vk);
                            regions.remove(&vk);
                            extra_leaving.push(vk);
                        }
                        let sl = Slot { gate: start, up: start + al(x.gate.len()) as u64, down: start + (al(x.gate.len()) + al(x.up.len())) as u64, gu: x.gu, dn: x.dn };
                        for (b, ty, p, rows, kk) in [(x.gate, x.gu, sl.gate, c.inter, c.dim), (x.up, x.gu, sl.up, c.inter, c.dim), (x.down, x.dn, sl.down, c.dim, c.inter)] {
                            work.push((unsafe { std::mem::transmute::<&[u8], &'static [u8]>(b) }, ty, p, rows, kk));
                        }
                        slots_b.insert(*k, sl);
                        regions.insert(*k, (start, need));
                        placed.push(*k);
                        placed_set.insert(*k);
                        bytes += need;
                    }
                }
            }
        } else {
            // (start, bytes, split): a leaving expert's region goes whole to one entering expert, as it always has
            let mut free: Vec<(u64, usize, bool)> = vec![];
            for k in leaving {
                if let (Some(_), Some(r)) = (slots_a.remove(k), regions.remove(k)) {
                    slots_b.remove(k);
                    free.push((r.0, r.1, false));
                }
            }
            free.extend(extra.iter().map(|&(p, n)| (p, n, true)));
            free.sort_by_key(|r| r.1);
            for ((l, e), x) in entering {
                let k = (*l, *e);
                if base_in.contains_key(&k) || slots_b.contains_key(&k) {
                    continue;
                }
                let need = al(x.gate.len()) + al(x.up.len()) + al(x.down.len());
                let Some(i) = free.iter().position(|r| r.1 >= need) else { continue };
                let (start, mut len, split) = free.remove(i);
                if split {
                    if len - need >= 256 {
                        let rest = (start + need as u64, len - need, true);
                        let at = free.partition_point(|r| r.1 < rest.1);
                        free.insert(at, rest);
                    }
                    len = need;
                }
                let sl = Slot { gate: start, up: start + al(x.gate.len()) as u64, down: start + (al(x.gate.len()) + al(x.up.len())) as u64, gu: x.gu, dn: x.dn };
                for (b, ty, p, rows, kk) in [(x.gate, x.gu, sl.gate, c.inter, c.dim), (x.up, x.gu, sl.up, c.inter, c.dim), (x.down, x.dn, sl.down, c.dim, c.inter)] {
                    work.push((unsafe { std::mem::transmute::<&[u8], &'static [u8]>(b) }, ty, p, rows, kk));
                }
                slots_b.insert(k, sl);
                regions.insert(k, (start, len));
                placed.push(k);
                bytes += need;
            }
        }
        // the stage must hold the largest entering matrix (the first tail may have had only smaller ones)
        let need_stage = work.iter().map(|w| w.0.len()).max().unwrap_or(0);
        if need_stage > t._stage.bytes {
            t._stage = g.alloc(need_stage)?;
            t.stage = t._stage.ptr;
        }
        // tables without the leaving and the entering experts: in use from the next step
        let (t16a, t16a_b, mixa, iqa) = slot_kinds(&c, &[base, &slots_a])?;
        let [a1, a2] = slot_tables(&c, &[base, &slots_a], self.buf.ptr, true, &t16a, &t16a_b);
        let (taba, taba16) = (g.alloc(a1.len())?, g.alloc(a2.len())?);
        g.htod_bg(s, taba.ptr, &a1)?;
        g.htod_bg(s, taba16.ptr, &a2)?;
        // and with the entering ones, after their upload
        let (t16b, t16b_b, mixb, iqb) = slot_kinds(&c, &[base_in, &slots_b])?;
        let [b1, b2] = slot_tables(&c, &[base_in, &slots_b], self.buf.ptr, true, &t16b, &t16b_b);
        let (tabb, tabb16) = (g.alloc(b1.len())?, g.alloc(b2.len())?);
        g.htod_bg(s, tabb.ptr, &b1)?;
        g.htod_bg(s, tabb16.ptr, &b2)?;
        g.sync_bg(s)?;
        // the fallible event first, the commit last: an error leaves the tables and the caller's mask as they were
        let ready = g.event()?;
        if work.is_empty()
            && let Err(e) = g.record_bg(ready, s)
        {
            ready.destroy();
            return Err(e);
        }
        t.tab = taba;
        t.tab16 = taba16;
        t.mixed = mixa;
        t.t16 = t16a;
        t.t16_b = t16a_b;
        t.iq_kinds = iqa;
        t.n = slots_a.len();
        t.slots = slots_a;
        t.swap = Some(Swap { tab: tabb, tab16: tabb16, mixed: mixb, t16: t16b, t16_b: t16b_b, iq_kinds: iqb, slots: slots_b, regions, entering: placed.clone(), work, fed: 0, ready, bytes, base: (!trades.is_empty()).then_some(base_b) });
        if !trades.is_empty() {
            self.slots = base_a;
            self.stale = true;
        }
        Ok((placed, extra_leaving))
    }

    /// [wild] Switch to the re-picked tail's tables if its upload is done: the entering experts (the CPU worker's mask
    /// takes them now), and the bytes uploaded. Between steps only.
    pub fn tail_swap_poll(&mut self, g: &Gpu) -> Result<Option<(Vec<(usize, usize)>, usize)>> {
        let Some(t) = self.tail.as_mut() else { return Ok(None) };
        let done = match t.swap.as_ref() {
            Some(sw) => sw.fed == sw.work.len() && g.done(sw.ready)?,
            None => false,
        };
        if !done {
            return Ok(None);
        }
        let mut sw = t.swap.take().expect("swap");
        t.tab = std::mem::replace(&mut sw.tab, g.alloc(1)?);
        t.tab16 = std::mem::replace(&mut sw.tab16, g.alloc(1)?);
        t.mixed = std::mem::take(&mut sw.mixed);
        t.t16 = std::mem::take(&mut sw.t16);
        t.t16_b = std::mem::take(&mut sw.t16_b);
        t.iq_kinds = std::mem::take(&mut sw.iq_kinds);
        t.slots = std::mem::take(&mut sw.slots);
        t.regions = std::mem::take(&mut sw.regions);
        t.n = t.slots.len();
        if let Some(b) = sw.base.take() {
            self.slots = b;
        }
        Ok(Some((std::mem::take(&mut sw.entering), sw.bytes)))
    }

    /// [wild] the experts in the tail's tables in use
    pub fn tail_items(&self) -> Vec<(usize, usize)> {
        self.tail.as_ref().map(|t| t.slots.keys().copied().collect()).unwrap_or_default()
    }

    /// [wild] an incremental re-pick in flight
    pub fn tail_swapping(&self) -> bool {
        self.tail.as_ref().is_some_and(|t| t.swap.is_some())
    }

    /// LUMA_TRADE: a trade's entering experts are on their way
    pub fn trading(&self) -> bool {
        self.tail.as_ref().and_then(|t| t.swap.as_ref()).is_some_and(|s| s.base.is_some())
    }

    /// LUMA_LEND_KEEP: the tail's expert buffer (start, bytes)
    pub fn tail_span(&self) -> Option<(u64, usize)> {
        self.tail.as_ref().map(|t| (t._buf.ptr, t.bytes))
    }

    /// LUMA_KV_ELASTIC: update the usable byte span of the tail's buffer after granules are unmapped/mapped at the top
    pub fn tail_set_span(&mut self, bytes: usize) {
        if let Some(t) = self.tail.as_mut() {
            t.bytes = bytes;
        }
    }

    /// LUMA_LEND_KEEP: take the active tail's experts with a byte in [lo, hi) out of the tables in use (the
    /// CPU computes them from the next step on). Returns them and the lowest start of their regions: from there to `hi`
    /// the buffer is the caller's until `tail_swap_begin` gets it back as `extra`. Between steps, the tail on, nothing
    /// uploading.
    pub fn tail_evict(&mut self, g: &Gpu, s: &crate::gpu::BgStream, lo: u64, hi: u64) -> Result<(Vec<(usize, usize)>, u64)> {
        let c = self.cfg;
        let base = &self.slots;
        let Some(t) = self.tail.as_mut() else { bail!("tail_evict: no tail") };
        anyhow::ensure!(t.active && t.fed == t.work.len() && t.swap.is_none(), "tail_evict: the tail must be on and idle");
        let gone: Vec<((usize, usize), u64)> = t.regions.iter().filter(|(_, r)| r.0 < hi && r.0 + r.1 as u64 > lo).map(|(k, r)| (*k, r.0)).collect();
        let low = gone.iter().map(|g| g.1).min().unwrap_or(lo).min(lo);
        if gone.is_empty() {
            return Ok((vec![], low));
        }
        for (k, _) in &gone {
            t.slots.remove(k);
            t.regions.remove(k);
        }
        let (t16, t16_b, mixed, iq_kinds) = slot_kinds(&c, &[base, &t.slots])?;
        let [a, b] = slot_tables(&c, &[base, &t.slots], self.buf.ptr, true, &t16, &t16_b);
        let (tab, tab16) = (g.alloc(a.len())?, g.alloc(b.len())?);
        g.htod_bg(s, tab.ptr, &a)?;
        g.htod_bg(s, tab16.ptr, &b)?;
        g.sync_bg(s)?;
        (t.tab, t.tab16, t.mixed, t.t16, t.t16_b, t.iq_kinds, t.n) = (tab, tab16, mixed, t16, t16_b, iq_kinds, t.slots.len());
        Ok((gone.into_iter().map(|g| g.0).collect(), low))
    }

    /// Switch the tail on if its upload is done (true: switched now). Between steps only.
    pub fn tail_poll(&mut self, g: &Gpu) -> Result<bool> {
        match self.tail.as_mut() {
            Some(t) if !t.active && t.fed == t.work.len() && g.done(t.ready)? => {
                t.active = true;
                Ok(true)
            }
            _ => Ok(false),
        }
    }

    /// Wait for the tail's upload and switch it on. Between steps only.
    pub fn tail_wait(&mut self, g: &Gpu, s: &crate::gpu::BgStream) -> Result<()> {
        self.tail_feed(g, s, usize::MAX)?;
        if let Some(t) = self.tail.as_mut() {
            g.sync_bg(s)?;
            t.active = true;
        }
        Ok(())
    }

    /// Drop the tail (an upload in flight finished first): its VRAM back. Between steps only.
    pub fn tail_end(&mut self, g: &Gpu, s: &crate::gpu::BgStream) -> Result<()> {
        // a trade's experts are the store's: their upload finished whole
        if self.trading() {
            self.tail_feed(g, s, usize::MAX)?;
        }
        if self.tail.as_ref().is_some_and(|t| !t.active || t.swap.is_some()) {
            g.sync_bg(s)?;
        }
        if let Some(b) = self.tail.take().and_then(|mut t| t.swap.take()).and_then(|mut s| s.base.take()) {
            self.slots = b;
        }
        if std::mem::take(&mut self.stale) {
            let c = self.cfg;
            (self.t16, self.t16_b, self.mixed, self.iq_kinds) = slot_kinds(&c, &[&self.slots])?;
            let [a, b] = slot_tables(&c, &[&self.slots], self.buf.ptr, true, &self.t16, &self.t16_b);
            g.htod_sync(self.tab.ptr, &a)?;
            g.htod_sync(self.tab16.ptr, &b)?;
            self.tab_host = a;
        }
        Ok(())
    }

    /// the tail's (experts, bytes, switched on)
    pub fn tail_info(&self) -> Option<(usize, usize, bool)> {
        self.tail.as_ref().map(|t| (t.n, t.bytes, t.active))
    }

    /// residency tables (codebook, T16) and per-layer kinds in use: the base store's, or with the active tail
    #[allow(clippy::type_complexity)]
    #[allow(clippy::type_complexity)]
    fn cur(&self) -> (u64, u64, &[bool], &[Option<(GType, GType)>], &[Option<(GType, GType)>], &[(IqKind, IqKind)]) {
        match &self.tail {
            Some(t) if t.active => (t.tab.ptr, t.tab16.ptr, &t.mixed, &t.t16, &t.t16_b, &t.iq_kinds),
            _ => (self.tab.ptr, self.tab16.ptr, &self.mixed, &self.t16, &self.t16_b, &self.iq_kinds),
        }
    }

    /// [DS-D104] whether layer `l` is a dual-K layer on the fast path (two T16 / EXL3 type pairs run one after the other,
    /// the second's down adding into the first's output)
    pub fn is_dual(&self, l: usize) -> bool {
        let (.., t16, t16_b, _) = self.cur();
        self.fast.is_some() && t16[l].is_some() && t16_b[l].is_some()
    }

    /// LUMA_G1_SPLIT: one of a dual-K layer's two type pairs for one token (`second`: tab0's pair, else tab16's) on the
    /// GPU's current stream, its sum written (not added) to `out`, on its own half of the T16 scratch, so the two pairs
    /// can run on two streams at once; the caller adds the two sums in the second pair's order (first + second).
    #[allow(clippy::too_many_arguments)]
    pub fn run_pair(&self, g: &Gpu, l: usize, second: bool, sel: u64, wts: u64, k: usize, x: u64, out: u64) -> Result<()> {
        let Some(f) = self.fast.as_ref() else { bail!("run_pair: expert store is not repacked") };
        let (tab0, tab16, _, t16, t16_b, _) = self.cur();
        let (Some((kg, kd)), Some((kg2, kd2))) = (t16[l], t16_b[l]) else { bail!("run_pair: layer {l} is not dual-K") };
        anyhow::ensure!(2 * T16Ptrs::bytes(k, self.dim, self.inter) <= T16Ptrs::bytes(MAXT * MAXK, self.dim, self.inter), "run_pair: {k} picks");
        if second {
            self.run_t16_at(g, l, sel, wts, k, 1, x, out, kg2, kd2, tab0, f, 0, T16Ptrs::bytes(k, self.dim, self.inter) as u64)
        } else {
            self.run_t16_at(g, l, sel, wts, k, 1, x, out, kg, kd, tab16, f, 0, 0)
        }
    }

    /// Device pointers to the active residency tables `(tab, tab16)` (includes active lent tail / swaps).
    pub fn cur_tabs(&self) -> (u64, u64) {
        let (t0, t1, ..) = self.cur();
        (t0, t1)
    }

    /// Scratch for another server decode slot (the fast path's; None without it).
    pub fn new_scratch(&self, g: &Gpu) -> Result<Scratch> {
        Ok(Scratch(match &self.fast {
            Some(f) => Some(Fast::new(g, self.dim, self.inter, f.t16.is_some())?),
            None => None,
        }))
    }

    /// Exchange the fast path's scratch with `s`: the next calls use the other slot's.
    pub fn swap_scratch(&mut self, s: &mut Scratch) {
        std::mem::swap(&mut self.fast, &mut s.0);
    }

    fn gemv(&self, g: &Gpu, ty: GType, w: u64, x: u64, y: u64, rows: usize, cols: usize) -> Result<()> {
        g.launch(
            self.k[gemv_name(ty)?],
            ((rows as u32).div_ceil(4), 1, 1),
            128,
            0,
            &[Arg::P(w), Arg::P(x), Arg::P(y), Arg::I(rows as i32), Arg::I(cols as i32), Arg::I(1), Arg::I(cols as i32), Arg::I(rows as i32)],
        )
    }

    /// Enqueue on g's stream: out (if `accumulate` is false it is zeroed first) += experts of layer `l`, input `x`
    /// (a device pointer on g).
    pub fn run(&self, g: &Gpu, l: usize, list: &[(usize, f32)], x: u64, out: u64) -> Result<()> {
        if self.fast.is_some() || std::env::var_os("LUMA_MOE_DEVICE").is_some() {
            let sel: Vec<i32> = list.iter().map(|&(e, _)| e as i32).collect();
            let w: Vec<f32> = list.iter().map(|&(_, w)| w).collect();
            g.htod_sync(self.sel.ptr, &sel)?;
            g.htod_sync(self.wts.ptr, &w)?;
            return self.run_device(g, l, self.sel.ptr, self.wts.ptr, list.len(), x, out);
        }
        g.memset(out, self.dim * 4)?;
        for &(e, w) in list {
            let s = &self.slots[&(l, e)];
            self.gemv(g, s.gu, s.gate, x, self.tmp_g.ptr, self.inter, self.dim)?;
            self.gemv(g, s.gu, s.up, x, self.tmp_u.ptr, self.inter, self.dim)?;
            g.launch(
                self.k["swiglu_s"],
                ((self.inter as u32).div_ceil(256), 1, 1),
                256,
                0,
                &[Arg::P(self.tmp_g.ptr), Arg::P(self.tmp_u.ptr), Arg::P(self.tmp_h.ptr), Arg::I(self.inter as i32), Arg::F(self.lim), Arg::F(w)],
            )?;
            self.gemv(g, s.dn, s.down, self.tmp_h.ptr, self.tmp_o.ptr, self.dim, self.inter)?;
            g.launch(self.k["add_inplace"], ((self.dim as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(out), Arg::P(self.tmp_o.ptr), Arg::I(self.dim as i32)])?;
        }
        Ok(())
    }
}

impl GpuExperts {
    /// Enqueue the resident picks of layer `l` (sel/wts device pointers, K picks) for one token: out = their
    /// weighted sum. Fast kernels when the store is repacked, else moe_gu / moe_down.
    pub fn run_device(&self, g: &Gpu, l: usize, sel: u64, wts: u64, k: usize, x: u64, out: u64) -> Result<()> {
        if self.fast.is_some() {
            return self.run_device_fast(g, l, sel, wts, k, 1, x, out);
        }
        g.launch(
            self.k["moe_gu"],
            ((self.inter as u32).div_ceil(4), k as u32, 1),
            128,
            0,
            &[Arg::P(self.tab.ptr), Arg::I(l as i32), Arg::I(self.n_experts as i32), Arg::P(sel), Arg::P(wts), Arg::I(k as i32), Arg::P(self.buf.ptr), Arg::P(x), Arg::P(self.h.ptr), Arg::I(self.inter as i32), Arg::I(self.dim as i32), Arg::F(self.lim)],
        )?;
        g.launch(
            self.k["moe_down"],
            ((self.dim as u32).div_ceil(4), 1, 1),
            128,
            0,
            &[Arg::P(self.tab.ptr), Arg::I(l as i32), Arg::I(self.n_experts as i32), Arg::P(sel), Arg::I(k as i32), Arg::P(self.buf.ptr), Arg::P(self.h.ptr), Arg::P(out), Arg::I(self.inter as i32), Arg::I(self.dim as i32)],
        )
    }

    /// Enqueue T tokens' resident picks of layer `l` on the repacked store: sel/wts [T][K] and x [T][dim] device
    /// pointers (mapped host memory too: each is read once, by the first launch), out [T][dim] = per token the
    /// weighted sum of its resident picks (0 if none). An expert picked by several tokens is read once. Four
    /// launches: quantize x (+ plan), gate/up, quantize h, down.
    #[allow(clippy::too_many_arguments)]
    pub fn run_device_fast(&self, g: &Gpu, l: usize, sel: u64, wts: u64, k: usize, t: usize, x: u64, out: u64) -> Result<()> {
        let Some(f) = self.fast.as_ref() else { bail!("expert store is not repacked (LUMA_OLD_MOE)") };
        // [qwen4exp] the kernels hold T * K <= MAXT * MAXK = 128 picks (quant_act's plan, h, part)
        if t == 0 || t > MAXT || k == 0 || t * k > MAXT * MAXK {
            bail!("run_device_fast: T = {t}, K = {k} (max {MAXT} tokens, {} picks)", MAXT * MAXK);
        }
        let (tab0, tab16, mixed, t16, t16_b, _) = self.cur();
        match (t16[l], t16_b[l]) {
            // [DS-D104] Dual-K pure T16 / EXL3 layer: fused single 5-kernel pass when supported (LUMA_DUAL_K_FUSE),
            // else primary pair in tab16 -> out, secondary pair in tab0 -> o2, out += o2
            (Some((kg, kd)), Some((kg2, kd2))) => {
                if self.dual_k_fuse && self.can_dual_fuse_types(kg, kd, kg2, kd2, k) {
                    return self.run_t16_dual(g, l, sel, wts, k, t, x, out, kg, kd, kg2, kd2, tab16, tab0, f);
                }
                self.run_t16(g, l, sel, wts, k, t, x, out, kg, kd, tab16, f, 0)?;
                let o2 = f.t16.as_ref().unwrap().ptr + T16Ptrs::bytes(MAXT * MAXK, self.dim, self.inter) as u64;
                self.run_t16(g, l, sel, wts, k, t, x, o2, kg2, kd2, tab0, f, out)?;
                Ok(())
            }
            // a layer of T16 and codebook experts: the codebook kernels into out, t16.cuh into the T16
            // scratch's tail (both write every token's row), then out += that
            (Some((kg, kd)), None) if mixed[l] => {
                self.run_iq(g, l, sel, wts, k, t, x, out, f)?;
                let o2 = f.t16.as_ref().unwrap().ptr + T16Ptrs::bytes(MAXT * MAXK, self.dim, self.inter) as u64;
                self.run_t16(g, l, sel, wts, k, t, x, o2, kg, kd, tab16, f, 0)?;
                let n = t * self.dim;
                g.launch(self.k["add_inplace"], ((n as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(out), Arg::P(o2), Arg::I(n as i32)])
            }
            (Some((kg, kd)), None) => self.run_t16(g, l, sel, wts, k, t, x, out, kg, kd, tab16, f, 0),
            (None, _) => self.run_iq(g, l, sel, wts, k, t, x, out, f),
        }
    }

    /// run_device_fast's codebook (expert_fast.cuh) path over `tab`'s slots
    #[allow(clippy::too_many_arguments)]
    fn run_iq(&self, g: &Gpu, l: usize, sel: u64, wts: u64, k: usize, t: usize, x: u64, out: u64, f: &Fast) -> Result<()> {
        let (dim, inter) = (self.dim, self.inter);
        let (tab_ptr, _, _, _, _, iq_kinds) = self.cur();
        let (tab, e) = (Arg::P(tab_ptr), Arg::I(self.n_experts as i32));
        let (gu_kind, dn_kind) = iq_kinds[l];
        // [qwen4exp-spec2] per-row residency (the adaptive tier), base tables only
        let (win, rowpos) = match (&self.rows, &self.tail) {
            (Some((b, _, rp)), None) => (b.ptr, *rp),
            _ => (0, 0),
        };
        let (cflag, cneed) = if self.tail.is_none() { self.cwait.unwrap_or((0, 0)) } else { (0, 0) };
        g.launch(
            self.k["quant_act"],
            ((dim.div_ceil(256)) as u32, t as u32, 1),
            256,
            0,
            &[Arg::P(x), Arg::I(dim as i32), Arg::P(f.xq.ptr), Arg::P(f.xd.ptr), Arg::P(f.xs.ptr), Arg::P(sel), Arg::P(wts), tab, Arg::I(l as i32), e, Arg::I(k as i32), Arg::I(t as i32), Arg::P(f.plan.ptr), Arg::P(win), Arg::P(rowpos), Arg::P(cflag), Arg::P(cneed)],
        )?;
        let gu_k = if self.exp_fast == 1 || self.exp_fast == 2 {
            match gu_kind {
                IqKind::Uniform(GType::Iq2S) => "moe_gu_fast_i2s",
                IqKind::Uniform(GType::Iq3Xxs) => "moe_gu_fast_i3xxs",
                IqKind::Uniform(GType::Iq4Xs) => "moe_gu_fast_i4xs",
                _ => "moe_gu_fast",
            }
        } else {
            "moe_gu_fast"
        };
        g.launch(
            self.k[gu_k],
            ((inter as u32).div_ceil(16), (t * k) as u32, 1),
            64 * KS, // gate and up in separate warp groups
            0,
            &[tab, Arg::I(l as i32), e, Arg::P(f.plan.ptr), Arg::I(k as i32), Arg::P(self.buf.ptr), Arg::P(f.xq.ptr), Arg::P(f.xd.ptr), Arg::P(f.xs.ptr), Arg::P(f.h.ptr), Arg::I(inter as i32), Arg::I(dim as i32), Arg::F(self.lim)],
        )?;
        g.launch(
            self.k["quant_act"],
            ((inter.div_ceil(256)) as u32, (t * k) as u32, 1),
            256,
            0,
            &[Arg::P(f.h.ptr), Arg::I(inter as i32), Arg::P(f.hq.ptr), Arg::P(f.hd.ptr), Arg::P(f.hs.ptr), Arg::P(0), Arg::P(0), tab, Arg::I(0), e, Arg::I(0), Arg::I(0), Arg::P(0), Arg::P(0), Arg::P(0), Arg::P(0), Arg::P(0)],
        )?;
        let (dn_k, dn_gx, dn_blk) = if self.exp_fast == 1 || self.exp_fast == 3 {
            match dn_kind {
                IqKind::Uniform(GType::Iq4Nl) => ("moe_down_fast_i4nl", (dim as u32).div_ceil(16 * DN_NW), 32 * DN_NW),
                IqKind::Uniform(GType::Q2_0) => ("moe_down_fast_q2", (dim as u32).div_ceil(16 * DN_NW), 32 * DN_NW),
                _ => ("moe_down_fast", (dim as u32).div_ceil(16), 32 * KS),
            }
        } else {
            ("moe_down_fast", (dim as u32).div_ceil(16), 32 * KS)
        };
        g.launch(
            self.k[dn_k],
            (dn_gx, (t * k) as u32, 1),
            dn_blk,
            0,
            &[tab, Arg::I(l as i32), e, Arg::P(f.plan.ptr), Arg::I(k as i32), Arg::P(self.buf.ptr), Arg::P(f.hq.ptr), Arg::P(f.hd.ptr), Arg::P(f.hs.ptr), Arg::P(out), Arg::I(inter as i32), Arg::I(dim as i32), Arg::I(t as i32), Arg::P(f.part.ptr), Arg::P(f.cnt.ptr)],
        )
    }
}

impl GpuExperts {
    /// [from dsx] T16 layer (t16.cuh t16d_*): per pick, prepare x for gate and up (x * suh, had128, int8
    /// pair words), two GEMVs (k-split partials), swiglu (had128, svh, pick weight, bf16), prepare h, the down GEMV,
    /// then each token's sum (had128, svh) written to out. Eight launches, no host round trip. sel / wts / x are read by
    /// several launches (the IQ path reads them once). EXL3 mul1 types (tg / td) take the m1d_gemv_*
    /// GEMVs, the rest is layout-only and shared.
    #[allow(clippy::too_many_arguments)]
    fn run_t16(&self, g: &Gpu, l: usize, sel: u64, wts: u64, k: usize, t: usize, x: u64, out: u64, tg: GType, td: GType, tab_ptr: u64, f: &Fast, add: u64) -> Result<()> {
        self.run_t16_at(g, l, sel, wts, k, t, x, out, tg, td, tab_ptr, f, add, 0)
    }

    /// run_t16 on the T16 scratch from byte `soff` on
    #[allow(clippy::too_many_arguments)]
    fn run_t16_at(&self, g: &Gpu, l: usize, sel: u64, wts: u64, k: usize, t: usize, x: u64, out: u64, tg: GType, td: GType, tab_ptr: u64, f: &Fast, add: u64, soff: u64) -> Result<()> {
        let Some(sb) = f.t16.as_ref() else { bail!("T16 layer {l} without T16 scratch") };
        let (dim, inter, picks) = (self.dim, self.inter, t * k);
        let b = T16Ptrs::carve(sb.ptr + soff, picks, dim, inter);
        let (tab, base, e) = (Arg::P(tab_ptr), Arg::P(self.buf.ptr), Arg::I(self.n_experts as i32));
        let (li, ki, ti) = (Arg::I(l as i32), Arg::I(k as i32), Arg::I(t as i32));
        let blocks = |warps: usize| ((warps as u32).div_ceil(4), 1, 1);
        let (kg, kd) = (crate::t16::k2(tg).unwrap(), crate::t16::k2(td).unwrap());
        static M1D_EF_ENV: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| !std::env::var("LUMA_M1D_EF").is_ok_and(|v| v == "0"));
        let m1d_ef = g.arch >= 100 && *M1D_EF_ENV;
        // [qwen4-35b] QW_PF_L2 (default on): the high-bpw evict-first GEMVs as their _pf kernels (the first weight copies
        // before the PDL wait; the same bits)
        static PF_L2: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| !std::env::var("QW_PF_L2").is_ok_and(|v| v == "0"));
        let pf = m1d_ef && *PF_L2;
        static HI_OPT: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| !std::env::var("QW_M1D_HI_OPT").is_ok_and(|v| v == "0"));
        let hi_opt = *HI_OPT;
        let gemv = |ty: GType, k2: usize| -> Kernel {
            let name = if crate::t16::mul1(ty) {
                match (m1d_ef, k2) {
                    (true, 8) if pf && hi_opt => "m1d_gemv_8_ef_pf_opt",
                    (true, 10) if pf && hi_opt => "m1d_gemv_10_ef_pf_opt",
                    (true, 12) if pf && hi_opt => "m1d_gemv_12_ef_pf_opt",
                    (true, 8) if pf => "m1d_gemv_8_ef_pf",
                    (true, 10) if pf => "m1d_gemv_10_ef_pf",
                    (true, 12) if pf => "m1d_gemv_12_ef_pf",
                    (true, 3) => "m1d_gemv_3_ef",
                    (true, 4) => "m1d_gemv_4_ef",
                    (true, 5) => "m1d_gemv_5_ef",
                    (true, 6) => "m1d_gemv_6_ef",
                    (true, 8) if hi_opt => "m1d_gemv_8_ef_opt",
                    (true, 10) if hi_opt => "m1d_gemv_10_ef_opt",
                    (true, 12) if hi_opt => "m1d_gemv_12_ef_opt",
                    (true, 8) => "m1d_gemv_8_ef",
                    (true, 10) => "m1d_gemv_10_ef",
                    (true, 12) => "m1d_gemv_12_ef",
                    (false, 3) => "m1d_gemv_3",
                    (false, 4) => "m1d_gemv_4",
                    (false, 5) => "m1d_gemv_5",
                    (false, 6) => "m1d_gemv_6",
                    (false, 8) if hi_opt => "m1d_gemv_8_opt",
                    (false, 10) if hi_opt => "m1d_gemv_10_opt",
                    (false, 12) if hi_opt => "m1d_gemv_12_opt",
                    (false, 8) => "m1d_gemv_8",
                    (false, 10) => "m1d_gemv_10",
                    (false, 12) => "m1d_gemv_12",
                    _ => unreachable!("unsupported EXL3 mul1 k2={k2}"),
                }
            } else {
                match k2 {
                    3 => "t16d_gemv_3",
                    4 => "t16d_gemv_4",
                    5 => "t16d_gemv_5",
                    _ => unreachable!("unsupported T16 k2={k2}"),
                }
            };
            self.k[name]
        };
        static T16_GU_FUSE: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| !std::env::var("LUMA_T16_GU_FUSE").is_ok_and(|v| v == "0"));
        let gu_fuse = *T16_GU_FUSE;
        let (sgu_raw, sd_raw) = t16_split();
        let sgu = sgu_raw.min(dim / 256).max(1);
        let sd = sd_raw.min(inter / 256).max(1);
        if gu_fuse {
            let bp = blocks(picks * dim / 256);
            g.launch(self.k["t16d_prep_gu"], (bp.0, 2, 1), 128, 0, &[Arg::P(x), Arg::P(sel), tab, base, li, e, ki, ti, Arg::I(dim as i32), Arg::I(inter as i32), Arg::I(kg as i32), Arg::P(b.xpg), Arg::P(b.xdg), Arg::P(b.xsg), Arg::P(b.xpu), Arg::P(b.xdu), Arg::P(b.xsu)])?;
        } else {
            for (role, xp, xd, xs) in [(0, b.xpg, b.xdg, b.xsg), (1, b.xpu, b.xdu, b.xsu)] {
                g.launch(self.k["t16d_prep"], blocks(picks * dim / 256), 128, 0, &[Arg::P(x), Arg::I(0), Arg::P(sel), tab, base, li, e, ki, ti, Arg::I(role), Arg::I(dim as i32), Arg::I(inter as i32), Arg::I(kg as i32), Arg::P(xp), Arg::P(xd), Arg::P(xs)])?;
            }
        }
        if gu_fuse && crate::t16::mul1(tg) {
            let gu_name = match (m1d_ef, kg) {
                (true, 8) if pf && hi_opt => "m1d_gemv_gu_8_ef_pf_opt",
                (true, 10) if pf && hi_opt => "m1d_gemv_gu_10_ef_pf_opt",
                (true, 12) if pf && hi_opt => "m1d_gemv_gu_12_ef_pf_opt",
                (true, 8) if pf => "m1d_gemv_gu_8_ef_pf",
                (true, 10) if pf => "m1d_gemv_gu_10_ef_pf",
                (true, 12) if pf => "m1d_gemv_gu_12_ef_pf",
                (true, 3) => "m1d_gemv_gu_3_ef",
                (true, 4) => "m1d_gemv_gu_4_ef",
                (true, 5) => "m1d_gemv_gu_5_ef",
                (true, 6) => "m1d_gemv_gu_6_ef",
                (true, 8) if hi_opt => "m1d_gemv_gu_8_ef_opt",
                (true, 10) if hi_opt => "m1d_gemv_gu_10_ef_opt",
                (true, 12) if hi_opt => "m1d_gemv_gu_12_ef_opt",
                (true, 8) => "m1d_gemv_gu_8_ef",
                (true, 10) => "m1d_gemv_gu_10_ef",
                (true, 12) => "m1d_gemv_gu_12_ef",
                (false, 3) => "m1d_gemv_gu_3",
                (false, 4) => "m1d_gemv_gu_4",
                (false, 5) => "m1d_gemv_gu_5",
                (false, 6) => "m1d_gemv_gu_6",
                (false, 8) if hi_opt => "m1d_gemv_gu_8_opt",
                (false, 10) if hi_opt => "m1d_gemv_gu_10_opt",
                (false, 12) if hi_opt => "m1d_gemv_gu_12_opt",
                (false, 8) => "m1d_gemv_gu_8",
                (false, 10) => "m1d_gemv_gu_10",
                (false, 12) => "m1d_gemv_gu_12",
                _ => unreachable!("unsupported EXL3 mul1 k2={kg}"),
            };
            let bg = blocks(picks * inter / 32 * sgu);
            g.launch(self.k[gu_name], (bg.0, 2, 1), 128, 0, &[Arg::P(b.xpg), Arg::P(b.xdg), Arg::P(b.xsg), Arg::P(b.xpu), Arg::P(b.xdu), Arg::P(b.xsu), Arg::P(sel), tab, base, li, e, ki, ti, Arg::I(dim as i32), Arg::I(inter as i32), Arg::I(sgu as i32), Arg::P(b.pg), Arg::P(b.pu)])?;
        } else {
            for (role, xp, xd, xs, part) in [(0, b.xpg, b.xdg, b.xsg, b.pg), (1, b.xpu, b.xdu, b.xsu, b.pu)] {
                g.launch(gemv(tg, kg), blocks(picks * inter / 32 * sgu), 128, 0, &[Arg::P(xp), Arg::P(xd), Arg::P(xs), Arg::P(sel), tab, base, li, e, ki, ti, Arg::I(role), Arg::I(dim as i32), Arg::I(inter as i32), Arg::I(sgu as i32), Arg::P(part)])?;
            }
        }
        // [qwen4-35b] the high-bpw EXL3 layers (K2 >= 8: Qwen4-35B's K = 4..6 bits): swiglu and the down's prep in one
        // launch, the token's picks summed in parallel (QW_T16_PAR=0: the separate kernels; the same bits either way)
        static T16_PAR: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| !std::env::var("QW_T16_PAR").is_ok_and(|v| v == "0"));
        static T16_PAR_ALL: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| !std::env::var("LUMA_T16_PAR_ALL").is_ok_and(|v| v == "0"));
        let par = *T16_PAR && (kg >= 8 && kd >= 8 || (*T16_PAR_ALL && kg >= 3 && kd >= 3)) && inter % 256 == 0 && k <= 16;
        if par {
            g.launch(
                self.k[if pf { "t16d_post_gu_prep_pf" } else { "t16d_post_gu_prep" }],
                blocks(picks * inter / 128),
                128,
                0,
                &[Arg::P(b.pg), Arg::P(b.pu), Arg::I(sgu as i32), Arg::P(sel), Arg::P(wts), tab, base, li, e, ki, ti, Arg::I(dim as i32), Arg::I(inter as i32), Arg::I(kg as i32), Arg::I(kd as i32), Arg::F(self.lim), Arg::P(b.xpd), Arg::P(b.xdd), Arg::P(b.xsd)],
            )?;
        } else {
            g.launch(self.k["t16d_post_gu"], blocks(picks * inter / 128), 128, 0, &[Arg::P(b.pg), Arg::P(b.pu), Arg::I(sgu as i32), Arg::P(sel), Arg::P(wts), tab, base, li, e, ki, ti, Arg::I(dim as i32), Arg::I(inter as i32), Arg::I(kg as i32), Arg::F(self.lim), Arg::P(b.h)])?;
            g.launch(self.k["t16d_prep"], blocks(picks * inter / 256), 128, 0, &[Arg::P(b.h), Arg::I(1), Arg::P(sel), tab, base, li, e, ki, ti, Arg::I(2), Arg::I(inter as i32), Arg::I(dim as i32), Arg::I(kd as i32), Arg::P(b.xpd), Arg::P(b.xdd), Arg::P(b.xsd)])?;
        }
        g.launch(gemv(td, kd), blocks(picks * dim / 32 * sd), 128, 0, &[Arg::P(b.xpd), Arg::P(b.xdd), Arg::P(b.xsd), Arg::P(sel), tab, base, li, e, ki, ti, Arg::I(2), Arg::I(inter as i32), Arg::I(dim as i32), Arg::I(sd as i32), Arg::P(b.pd)])?;
        if par {
            let kn = match (pf, add != 0) {
                (true, true) => "t16d_post_down_p_pf_add",
                (false, true) => "t16d_post_down_p_add",
                (true, false) => "t16d_post_down_p_pf",
                (false, false) => "t16d_post_down_p",
            };
            let dst = if add != 0 { add } else { out };
            g.launch(self.k[kn], ((t * dim / 128) as u32, 1, 1), 32 * k.max(4) as u32, 0, &[Arg::P(b.pd), Arg::I(sd as i32), Arg::P(sel), tab, base, li, e, ki, ti, Arg::I(inter as i32), Arg::I(dim as i32), Arg::I(kd as i32), Arg::P(dst)])?;
        } else {
            g.launch(self.k["t16d_post_down"], blocks(t * dim / 128), 128, 0, &[Arg::P(b.pd), Arg::I(sd as i32), Arg::P(sel), tab, base, li, e, ki, ti, Arg::I(inter as i32), Arg::I(dim as i32), Arg::I(kd as i32), Arg::P(out)])?;
            if add != 0 {
                let n = t * dim;
                g.launch(self.k["add_inplace"], ((n as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(add), Arg::P(out), Arg::I(n as i32)])?;
            }
        }
        Ok(())
    }

    fn can_dual_fuse_types(&self, kg1: GType, kd1: GType, kg2: GType, kd2: GType, k: usize) -> bool {
        let ok = |ty: GType| crate::t16::mul1(ty) && crate::t16::k2(ty).is_some_and(|v| (3..=6).contains(&v));
        self.dim % 128 == 0 && self.inter % 256 == 0 && k > 0 && k <= 16 && ok(kg1) && ok(kd1) && ok(kg2) && ok(kd2)
    }

    /// True when layer `l` will run the fused single-pass dual-K EXL3 decode path (`LUMA_DUAL_K_FUSE`).
    pub fn can_dual_fuse(&self, l: usize, k: usize) -> bool {
        if !self.dual_k_fuse || self.fast.is_none() {
            return false;
        }
        let (_, _, _, t16, t16_b, _) = self.cur();
        let (Some((kg1, kd1)), Some((kg2, kd2))) = (t16[l], t16_b[l]) else { return false };
        self.can_dual_fuse_types(kg1, kd1, kg2, kd2, k)
    }

    /// Fused dual-K EXL3 decode (`LUMA_DUAL_K_FUSE`): one 5-kernel pass over both `tab16` (primary) and `tab0` (secondary).
    #[allow(clippy::too_many_arguments)]
    fn run_t16_dual(
        &self, g: &Gpu, l: usize, sel: u64, wts: u64, k: usize, t: usize, x: u64, out: u64,
        tg1: GType, td1: GType, tg2: GType, td2: GType, tab16: u64, tab0: u64, f: &Fast,
    ) -> Result<()> {
        let Some(sb) = f.t16.as_ref() else { bail!("T16 layer {l} without T16 scratch") };
        let (dim, inter, picks) = (self.dim, self.inter, t * k);
        let b = T16Ptrs::carve(sb.ptr, picks, dim, inter);
        let (base, e) = (Arg::P(self.buf.ptr), Arg::I(self.n_experts as i32));
        let (li, ki, ti) = (Arg::I(l as i32), Arg::I(k as i32), Arg::I(t as i32));
        let blocks = |warps: usize| ((warps as u32).div_ceil(4), 1, 1);
        let (kg1, kd1) = (crate::t16::k2(tg1).unwrap(), crate::t16::k2(td1).unwrap());
        let (kg2, kd2) = (crate::t16::k2(tg2).unwrap(), crate::t16::k2(td2).unwrap());
        static M1D_EF_ENV: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| !std::env::var("LUMA_M1D_EF").is_ok_and(|v| v == "0"));
        let m1d_ef = g.arch >= 100 && *M1D_EF_ENV;
        static PF_L2: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| !std::env::var("QW_PF_L2").is_ok_and(|v| v == "0"));
        let pf = m1d_ef && *PF_L2;
        let (sgu_raw, sd_raw) = t16_split();
        let sgu = sgu_raw.min(dim / 256).max(1);
        let sd = sd_raw.min(inter / 256).max(1);
        let bp = blocks(picks * dim / 256);
        g.launch(
            self.k["t16d_prep_gu_dual"],
            (bp.0, 2, 1),
            128,
            0,
            &[
                Arg::P(x), Arg::P(sel), Arg::P(tab16), Arg::P(tab0), base, li, e, ki, ti,
                Arg::I(dim as i32), Arg::I(inter as i32), Arg::I(kg1 as i32), Arg::I(kg2 as i32),
                Arg::P(b.xpg), Arg::P(b.xdg), Arg::P(b.xsg), Arg::P(b.xpu), Arg::P(b.xdu), Arg::P(b.xsu),
            ],
        )?;
        let (ga, gb, gta, gtb) = if kg1 <= kg2 { (kg1, kg2, tab16, tab0) } else { (kg2, kg1, tab0, tab16) };
        let bg = blocks(picks * inter / 32 * sgu);
        g.launch(
            self.k[dual_k_gemv_name(ga, gb, m1d_ef, true)],
            (bg.0, 2, 1),
            128,
            0,
            &[
                Arg::P(b.xpg), Arg::P(b.xdg), Arg::P(b.xsg), Arg::P(b.xpu), Arg::P(b.xdu), Arg::P(b.xsu),
                Arg::P(sel), Arg::P(gta), Arg::P(gtb), base, li, e, ki, ti,
                Arg::I(dim as i32), Arg::I(inter as i32), Arg::I(sgu as i32), Arg::P(b.pg), Arg::P(b.pu),
            ],
        )?;
        g.launch(
            self.k[if pf { "t16d_post_gu_prep_dual_pf" } else { "t16d_post_gu_prep_dual" }],
            blocks(picks * inter / 128),
            128,
            0,
            &[
                Arg::P(b.pg), Arg::P(b.pu), Arg::I(sgu as i32), Arg::P(sel), Arg::P(wts),
                Arg::P(tab16), Arg::P(tab0), base, li, e, ki, ti,
                Arg::I(dim as i32), Arg::I(inter as i32),
                Arg::I(kg1 as i32), Arg::I(kd1 as i32), Arg::I(kg2 as i32), Arg::I(kd2 as i32),
                Arg::F(self.lim), Arg::P(b.xpd), Arg::P(b.xdd), Arg::P(b.xsd),
            ],
        )?;
        let (da, db, dta, dtb) = if kd1 <= kd2 { (kd1, kd2, tab16, tab0) } else { (kd2, kd1, tab0, tab16) };
        g.launch(
            self.k[dual_k_gemv_name(da, db, m1d_ef, false)],
            blocks(picks * dim / 32 * sd),
            128,
            0,
            &[
                Arg::P(b.xpd), Arg::P(b.xdd), Arg::P(b.xsd), Arg::P(sel),
                Arg::P(dta), Arg::P(dtb), base, li, e, ki, ti, Arg::I(2),
                Arg::I(inter as i32), Arg::I(dim as i32), Arg::I(sd as i32), Arg::P(b.pd),
            ],
        )?;
        g.launch(
            self.k[if pf { "t16d_post_down_p_dual_pf" } else { "t16d_post_down_p_dual" }],
            ((t * dim / 128) as u32, 1, 1),
            32 * k.max(4) as u32,
            0,
            &[
                Arg::P(b.pd), Arg::I(sd as i32), Arg::P(sel), Arg::P(tab16), Arg::P(tab0), base,
                li, e, ki, ti, Arg::I(inter as i32), Arg::I(dim as i32),
                Arg::I(kd1 as i32), Arg::I(kd2 as i32), Arg::P(out),
            ],
        )
    }
}

/// Spread experts over the stores: layer-major round robin from expert 0, `cap0` bytes on GPU0 and `cap1` on GPU1
/// (or a ranking from routing statistics when given: hottest first).

enum PlaceOrder {
    Gpu1First,
    Gpu0First,
    Ratio(usize, usize),
}

fn place_order_mode() -> PlaceOrder {
    match std::env::var("LUMA_PLACE_ORDER").as_deref() {
        Ok("gpu0") => PlaceOrder::Gpu0First,
        Ok("interleave") => PlaceOrder::Ratio(1, 1),
        Ok(v) if v.starts_with("ratio:") => {
            let mut it = v["ratio:".len()..].split(':');
            let g0 = it.next().and_then(|x| x.parse::<usize>().ok()).unwrap_or(1).max(1);
            let g1 = it.next().and_then(|x| x.parse::<usize>().ok()).unwrap_or(1).max(1);
            PlaceOrder::Ratio(g0, g1)
        }
        _ => PlaceOrder::Gpu1First,
    }
}

#[allow(clippy::too_many_arguments)]
fn place_choose(
    mode: &PlaceOrder,
    a: &mut Vec<(usize, usize)>,
    b: &mut Vec<(usize, usize)>,
    ua: &mut usize,
    ub: &mut usize,
    cap0: usize,
    cap1: usize,
    l: usize,
    e: usize,
    s: usize,
    step: &mut usize,
) -> bool {
    let want_g0 = match *mode {
        PlaceOrder::Gpu1First => false,
        PlaceOrder::Gpu0First => true,
        PlaceOrder::Ratio(g0, g1) => {
            let cyc = g0 + g1;
            let k = *step % cyc;
            *step += 1;
            k < g0
        }
    };
    if want_g0 {
        if *ua + s <= cap0 {
            a.push((l, e));
            *ua += s;
            true
        } else if *ub + s <= cap1 {
            b.push((l, e));
            *ub += s;
            true
        } else {
            false
        }
    } else if *ub + s <= cap1 {
        b.push((l, e));
        *ub += s;
        true
    } else if *ua + s <= cap0 {
        a.push((l, e));
        *ua += s;
        true
    } else {
        false
    }
}

pub fn place(m: &Model, rank: Option<&[(usize, usize)]>, cap0: usize, cap1: usize) -> (Vec<(usize, usize)>, Vec<(usize, usize)>) {
    let c = &m.cfg;
    let order: Vec<(usize, usize)> = match rank {
        Some(r) => r.to_vec(),
        None => (0..c.n_experts).flat_map(|e| (0..c.n_layers).map(move |l| (l, e))).collect(),
    };
    let size = |l: usize, e: usize| {
        let x = &m.layers[l].experts[e];
        x.gate.bytes().len() + x.up.bytes().len() + x.down.bytes().len()
    };
    let (mut a, mut b, mut ua, mut ub) = (vec![], vec![], 0usize, 0usize);
    let order_mode = place_order_mode();
    let mut step = 0usize;
    // the GPU stores run one T16 / EXL3 (gate/up, down) type pair per layer (slot_kinds): in a layer whose
    // experts mix types (a per-expert mix: cold experts at fewer bits) the first placed expert, the hottest, sets the
    // pair and experts of other types stay on the CPU. The lent tail's candidates follow the same per-layer kind
    let dual = gpu_dual_k();
    let mut kind: Vec<Vec<(GType, GType)>> = vec![vec![]; c.n_layers];
    let mut has_iq: Vec<bool> = vec![false; c.n_layers];
    for (l, e) in order {
        // an expert whose gate/up and down are one T16 and one codebook type has no GPU kernel: it stays
        // in RAM / the file (CPU decode, prefill's streamed path)
        let x = &m.layers[l].experts[e];
        let trellis = crate::t16::k2(x.gate.ty).is_some();
        if trellis != crate::t16::k2(x.down.ty).is_some() {
            continue;
        }
        let max_k = if dual && !has_iq[l] { 2 } else { 1 };
        let pair = (x.gate.ty, x.down.ty);
        if trellis && !kind[l].contains(&pair) && kind[l].len() >= max_k {
            continue;
        }
        if !trellis && kind[l].len() > 1 {
            continue;
        }
        let s = size(l, e);
        let placed = place_choose(&order_mode, &mut a, &mut b, &mut ua, &mut ub, cap0, cap1, l, e, s, &mut step);
        if placed {
            if trellis {
                if !kind[l].contains(&pair) {
                    kind[l].push(pair);
                }
            } else {
                has_iq[l] = true;
            }
        }
    }
    (a, b)
}

/// Ask the kernel to read these file-mapped byte ranges into the page cache now (MADV_WILLNEED readahead), off the
/// caller's thread: callers about to touch cold experts in the GGUF mapping get deep-queue NVMe reads that overlap
/// other work instead of serial page faults.
/// Each range goes to the cold readahead helpers (cold_io); LUMA_COLD_THREADS=0 restores the old path,
/// one spawned thread per call.
/// LUMA_COLD_CHUNK_KB=N (default 0 = whole ranges): each range is sent in N KiB pieces, so one matrix's
/// readahead is submitted by several helpers at once
pub fn prefetch_file<'a>(ranges: impl IntoIterator<Item = &'a [u8]>) {
    static CHUNK: std::sync::LazyLock<usize> = std::sync::LazyLock::new(|| std::env::var("LUMA_COLD_CHUNK_KB").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(0) * 1024);
    let ch = *CHUNK;
    let r: Vec<(usize, usize)> = ranges
        .into_iter()
        .filter(|b| !b.is_empty())
        .flat_map(|b| {
            let (a, n) = (b.as_ptr() as usize, b.len());
            let step = if ch == 0 { n } else { ch };
            (0..n).step_by(step).map(move |o| (a + o, step.min(n - o)))
        })
        .collect();
    if r.is_empty() {
        return;
    }
    match cold_io() {
        Some(tx) => {
            for x in r {
                let _ = tx.send(x);
            }
        }
        None => {
            std::thread::spawn(move || {
                for (a, n) in r {
                    will_need(unsafe { std::slice::from_raw_parts(a as *const u8, n) });
                }
            });
        }
    }
}

/// LUMA_COLD_THREADS (default 3) persistent threads on LUMA_COLD_CPUS (default: the aux CPUs), fed one
/// range per message through a shared channel: each MADV_WILLNEED (~0.7 ms of submission per 3.7 MB matrix) runs on
/// whichever helper is free, so a layer's cold matrices are queued in parallel. A thread spawned per call inherited
/// its caller's CPU (the decode worker's, where it spins until the pool is done) and waited there for a time slice
/// before queueing anything. None with LUMA_COLD_THREADS=0.
fn cold_io() -> Option<&'static std::sync::mpsc::Sender<(usize, usize)>> {
    static TX: std::sync::LazyLock<Option<std::sync::mpsc::Sender<(usize, usize)>>> = std::sync::LazyLock::new(|| {
        let n = std::env::var("LUMA_COLD_THREADS").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(3);
        if n == 0 {
            return None;
        }
        let (tx, rx) = std::sync::mpsc::channel::<(usize, usize)>();
        let rx = std::sync::Arc::new(std::sync::Mutex::new(rx));
        for i in 0..n {
            let rx = rx.clone();
            std::thread::Builder::new()
                .name(format!("cold-io{i}"))
                .spawn(move || {
                    crate::cpu::pool::pin_to_set(crate::cpu::pool::cold_cpus());
                    loop {
                        let next = rx.lock().map_or(None, |r| r.recv().ok());
                        let Some((a, n)) = next else { return };
                        will_need(unsafe { std::slice::from_raw_parts(a as *const u8, n) });
                    }
                })
                .expect("spawn cold-io");
        }
        Some(tx)
    });
    TX.as_ref()
}

/// MADV_WILLNEED on the pages of a file-mapped range: queues their reads (the kernel's readahead, without
/// waiting for it), so many small ranges become one deep NVMe queue instead of one page fault (and read-around) each.
pub fn will_need(b: &[u8]) {
    const PAGE: usize = 4096;
    const MADV_WILLNEED: i32 = 3;
    unsafe extern "C" {
        fn madvise(addr: *mut std::ffi::c_void, len: usize, advice: i32) -> i32;
    }
    if b.is_empty() {
        return;
    }
    let a = b.as_ptr() as usize;
    let (lo, hi) = (a / PAGE * PAGE, (a + b.len()).div_ceil(PAGE) * PAGE);
    unsafe { madvise(lo as *mut std::ffi::c_void, hi - lo, MADV_WILLNEED) };
}

/// GB of this process's anonymous memory on transparent huge pages (/proc/self/smaps_rollup), for the load log.
pub fn anon_huge_gb() -> f64 {
    std::fs::read_to_string("/proc/self/smaps_rollup")
        .ok()
        .and_then(|s| s.lines().find(|l| l.starts_with("AnonHugePages:")).and_then(|l| l.split_whitespace().nth(1)?.parse::<f64>().ok()))
        .map_or(0.0, |kb| kb * 1024.0 / 1e9)
}

/// LUMA_LOAD_SERIAL=1: the old load order, for A/B (the arena pinned before its reads, the GPU expert store copied
/// one matrix at a time from the file mapping).
pub(crate) fn load_serial() -> bool {
    std::env::var("LUMA_LOAD_SERIAL").is_ok_and(|v| v == "1")
}

/// O_DIRECT reader threads of the arena and GPU expert store loaders (LUMA_DIRECT_THREADS, default 16).
fn direct_threads() -> usize {
    std::env::var("LUMA_DIRECT_THREADS").ok().and_then(|v| v.parse().ok()).filter(|&n| n > 0).unwrap_or(16)
}

/// A GGUF model's shards opened O_DIRECT: a tensor's bytes (a slice of the shard mappings) read straight from the
/// file, past the page cache.
pub(crate) struct Direct<'a> {
    g: &'a crate::gguf::Gguf,
    files: Vec<std::fs::File>,
}

impl<'a> Direct<'a> {
    const AL: usize = 4096;

    pub(crate) fn open(g: &'a crate::gguf::Gguf) -> Result<Direct<'a>> {
        use std::os::unix::fs::OpenOptionsExt;
        let files = g.paths.iter().map(|p| std::fs::OpenOptions::new().read(true).custom_flags(0o40000).open(p)).collect::<std::io::Result<Vec<_>>>()?; // O_DIRECT
        Ok(Direct { g, files })
    }

    /// The bytes `read` puts in its buffer for `src`: its 4 KiB-aligned file range (the mappings start on a page, so
    /// the address's offset in a page is the file offset's).
    pub(crate) fn span(src: &[u8]) -> usize {
        (src.as_ptr() as usize % Self::AL + src.len()).div_ceil(Self::AL) * Self::AL
    }

    /// Read `src`'s aligned file range into `buf` (4 KiB-aligned, at least `span(src)` bytes); returns where `src`'s
    /// first byte is in `buf`.
    pub(crate) fn read(&self, src: &[u8], buf: &mut [u8]) -> std::io::Result<usize> {
        use std::os::unix::fs::FileExt;
        let (addr, end) = (src.as_ptr() as usize, src.as_ptr() as usize + src.len());
        let shard = self.g.maps.iter().position(|map| {
            let base = map.as_ptr() as usize;
            addr >= base && end <= base + map.len()
        }).expect("expert matrix outside GGUF mappings");
        let fo = addr - self.g.maps[shard].as_ptr() as usize;
        let a0 = fo / Self::AL * Self::AL;
        let a1 = (fo + src.len()).div_ceil(Self::AL) * Self::AL;
        assert!(a1 - a0 <= buf.len() && buf.as_ptr() as usize % Self::AL == 0, "O_DIRECT buffer too small or unaligned");
        let b = &mut buf[..a1 - a0];
        let mut done = 0;
        while done < b.len() {
            match self.files[shard].read_at(&mut b[done..], (a0 + done) as u64) {
                Ok(0) => break, // end of file: the tail past it is never used
                Ok(k) => done += k,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e),
            }
        }
        Ok(fo - a0)
    }
}

/// The GPU expert store's reader (GpuExperts::new, unless LUMA_LOAD_SERIAL=1): the experts in batches of up to
/// STAGE bytes, each read by O_DIRECT (`direct_threads`) into one of two pinned buffers in turn; a batch's copies and
/// repacks are queued on the stream while the next batch is read. The file mapping's page faults had read ~30 GB
/// through readahead for the 11.2 GB store, one matrix at a time (7 s).
struct Staged<'a> {
    g: &'a Gpu,
    d: Direct<'a>,
    pool: rayon::ThreadPool,
    bufs: [crate::gpu::HostBuf; 2],
    /// recorded after each batch's copies from bufs[b % 2]
    ev: [crate::gpu::Event; 2],
    /// the batches' item ranges
    batches: Vec<std::ops::Range<usize>>,
    /// each item's gate, up, down offsets in its batch's buffer
    offs: Vec<[usize; 3]>,
}

impl<'a> Staged<'a> {
    const STAGE: usize = 512 << 20;

    fn new(g: &'a Gpu, d: Direct<'a>, items: &[((usize, usize), RawExpert)]) -> Result<Staged<'a>> {
        let (mut batches, mut offs) = (vec![], Vec::with_capacity(items.len()));
        let (mut start, mut used, mut cap) = (0, 0, 0);
        for (i, (_, x)) in items.iter().enumerate() {
            let ms = [x.gate, x.up, x.down];
            if used > 0 && used + ms.iter().map(|m| Direct::span(m)).sum::<usize>() > Self::STAGE {
                batches.push(start..i);
                (start, used) = (i, 0);
            }
            let mut o = [0; 3];
            for (k, m) in ms.iter().enumerate() {
                o[k] = used;
                used += Direct::span(m);
            }
            offs.push(o);
            cap = cap.max(used);
        }
        if start < items.len() {
            batches.push(start..items.len());
        }
        let bufs = [crate::gpu::HostBuf::new(cap.max(1))?, crate::gpu::HostBuf::new(cap.max(1))?];
        let ev = [g.event()?, g.event()?];
        let pool = rayon::ThreadPoolBuilder::new().num_threads(direct_threads()).build()?;
        Ok(Staged { g, d, pool, bufs, ev, batches, offs })
    }

    /// Read batch `b` into bufs[b % 2] (once the copies of batch b - 2 from there are done): each item's gate, up,
    /// down bytes in turn.
    fn load(&self, b: usize, items: &[((usize, usize), RawExpert)]) -> Result<Vec<&[u8]>> {
        let k = b % 2;
        if b >= 2 {
            self.g.event_sync(self.ev[k])?;
        }
        let base = self.bufs[k].host_ptr() as usize;
        let r = self.batches[b].clone();
        let (d, offs) = (&self.d, &self.offs); // the reader threads' share (the Gpu is not Sync)
        use rayon::prelude::*;
        let got: Vec<std::io::Result<&[u8]>> = self.pool.install(|| {
            (r.start * 3..r.end * 3)
                .into_par_iter()
                .map(|q| {
                    let x = &items[q / 3].1;
                    let m = [x.gate, x.up, x.down][q % 3];
                    let o = base + offs[q / 3][q % 3];
                    let p = d.read(m, unsafe { std::slice::from_raw_parts_mut(o as *mut u8, Direct::span(m)) })?;
                    Ok(unsafe { std::slice::from_raw_parts((o + p) as *const u8, m.len()) })
                })
                .collect()
        });
        got.into_iter().collect::<std::io::Result<_>>().map_err(|er| anyhow::anyhow!("GPU expert store O_DIRECT read: {er}"))
    }

    /// batch `b`'s copies are queued: its buffer is free again once they are done
    fn queued(&self, b: usize) -> Result<()> {
        self.g.record(self.ev[b % 2], false)
    }
}

impl Drop for Staged<'_> {
    fn drop(&mut self) {
        // no copy from the pinned buffers left in flight when they are freed
        let _ = self.g.sync();
        for e in self.ev {
            e.destroy();
        }
    }
}

/// The arena loader's 32 MiB 4K-aligned O_DIRECT bounce buffer, one per loader thread (indexed by its pool thread),
/// made and written (its pages faulted in) before the reads start.
struct Bounce(std::ptr::NonNull<u8>);

// each used by one loader thread only
unsafe impl Send for Bounce {}
unsafe impl Sync for Bounce {}

impl Bounce {
    const LAYOUT: std::alloc::Layout = match std::alloc::Layout::from_size_align(32 << 20, 4096) {
        Ok(l) => l,
        Err(_) => panic!("bounce buffer layout"),
    };

    fn new() -> Bounce {
        let p = unsafe { std::alloc::alloc(Self::LAYOUT) };
        let p = std::ptr::NonNull::new(p).unwrap_or_else(|| std::alloc::handle_alloc_error(Self::LAYOUT));
        unsafe { std::ptr::write_bytes(p.as_ptr(), 0, Self::LAYOUT.size()) };
        Bounce(p)
    }
}

impl Drop for Bounce {
    fn drop(&mut self) {
        unsafe { std::alloc::dealloc(self.0.as_ptr(), Self::LAYOUT) };
    }
}

/// Experts copied out of the mmapped file into one hugepage-backed, CUDA-registered host buffer: the CPU reads them
/// at RAM speed and prefill DMAs them to GPU0 at full PCIe speed (24.7 GB/s on .102 vs 13 from 4 KB pages).
pub struct Arena {
    pub buf: crate::gpu::HostBuf,
    /// [layer * n_experts + expert] where the expert's gate, up and down start in buf (the gate at NOT_HERE: not in the arena).
    /// Changed between steps only (LUMA_TRADE)
    at: Vec<[AtomicUsize; 3]>,
    /// the lengths of its matrices
    len: Vec<[usize; 3]>,
    n_experts: usize,
    /// the experts' bytes; room for LUMA_TRADE behind them
    pub bytes: usize,
}

const NOT_HERE: usize = usize::MAX;

impl Arena {
    /// Copy `which` experts (in that order) until `cap` bytes; returns the arena and the experts that did not fit. `spare`:
    /// bytes more behind them, left empty.
    pub fn new(m: &Model, which: &[(usize, usize)], cap: usize, spare: usize) -> Result<(Arena, Vec<(usize, usize)>)> {
        let size = |l: usize, e: usize| {
            let x = &m.layers[l].experts[e];
            x.gate.bytes().len() + x.up.bytes().len() + x.down.bytes().len()
        };
        let mut take = vec![];
        let mut rest = vec![];
        let mut tot = 0usize;
        for &(l, e) in which {
            let s = size(l, e);
            if tot + s <= cap {
                take.push((l, e, tot));
                tot += s;
            } else {
                rest.push((l, e));
            }
        }
        let buf = crate::gpu::HostBuf::reserve((tot + spare).max(1))?;
        // populated and pinned on a helper thread while the readers fill the buffer (LUMA_LOAD_SERIAL=1: before
        // they start, as before): 110 GB took 3.1-4.8 s to populate and 0.6-1.7 s to pin, now under the 16.5 s of reads
        let serial = load_serial();
        if serial {
            buf.pin()?;
        }
        let base = buf.host_ptr() as usize;
        let ne = m.cfg.n_experts;
        let len: Vec<[usize; 3]> = m.layers.iter().flat_map(|l| l.experts.iter().map(|x| [x.gate.bytes().len(), x.up.bytes().len(), x.down.bytes().len()])).collect();
        let at: Vec<[AtomicUsize; 3]> = len.iter().map(|_| std::array::from_fn(|_| AtomicUsize::new(NOT_HERE))).collect();
        for &(l, e, off) in &take {
            let n = len[l * ne + e];
            for (a, o) in at[l * ne + e].iter().zip([off, off + n[0], off + n[0] + n[1]]) {
                a.store(o, Ordering::Relaxed);
            }
        }
        // O_DIRECT reads from each GGUF shard (aligned bounce buffer per thread, then one memcpy):
        // no duplicate page cache to fill and evict while the pinned arena occupies most of RAM.
        // LUMA_ARENA_MMAP=1 keeps the original mmap copy (any other value: O_DIRECT, as unset).
        let direct = match &m.src {
            crate::model::Source::Gguf(g) if !std::env::var("LUMA_ARENA_MMAP").is_ok_and(|v| v == "1") => Some(Direct::open(g)?),
            _ => None,
        };
        use rayon::prelude::*;
        // the reader threads and their bounce buffers made before the pinning thread starts: a new mapping (a
        // thread's stack, a buffer, its first page faults) waits for the mmap lock, which populating holds
        let pool = direct.as_ref().map(|_| rayon::ThreadPoolBuilder::new().num_threads(direct_threads()).build()).transpose()?;
        let bounces: Vec<Bounce> = (0..pool.as_ref().map_or(0, |p| p.current_num_threads())).map(|_| Bounce::new()).collect();
        let fill = || -> Result<()> {
            if let (Some(d), Some(pool)) = (&direct, &pool) {
                let mut order: Vec<&(usize, usize, usize)> = take.iter().collect();
                order.sort_by_key(|&&(l, e, _)| m.layers[l].experts[e].gate.bytes().as_ptr() as usize);
                let err = std::sync::Mutex::new(None::<String>);
                pool.install(|| {
                    order.par_iter().for_each(|&&(l, e, off)| {
                        let bounce = &bounces[rayon::current_thread_index().expect("arena reader thread")];
                        let b = unsafe { std::slice::from_raw_parts_mut(bounce.0.as_ptr(), Bounce::LAYOUT.size()) };
                        let x = &m.layers[l].experts[e];
                        let mut o = off;
                        for mm in [&x.gate, &x.up, &x.down] {
                            let src = mm.bytes();
                            match d.read(src, b) {
                                Ok(p) => unsafe { std::ptr::copy_nonoverlapping(b.as_ptr().add(p), (base + o) as *mut u8, src.len()) },
                                Err(er) => {
                                    *err.lock().unwrap() = Some(er.to_string());
                                    return;
                                }
                            }
                            o += src.len();
                        }
                    });
                });
                if let Some(er) = err.into_inner().unwrap() {
                    bail!("arena O_DIRECT read: {er}");
                }
            } else {
                // parallel copy (page faults on the source dominate; 16 threads keep the NVMe queue deep)
                take.par_iter().for_each(|&(l, e, off)| {
                    let x = &m.layers[l].experts[e];
                    let mut o = off;
                    for mm in [&x.gate, &x.up, &x.down] {
                        let src = mm.bytes();
                        unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), (base + o) as *mut u8, src.len()) };
                        o += src.len();
                    }
                });
            }
            Ok(())
        };
        if serial {
            fill()?;
        } else {
            std::thread::scope(|s| {
                let pin = buf.pin_in(s);
                let filled = fill();
                let pinned = pin.join().expect("arena pin thread");
                filled.and(pinned)
            })?;
        }
        Ok((Arena { buf, at, len, n_experts: ne, bytes: tot }, rest))
    }

    /// hash every arena byte to compare direct and mmap loading without dumping the arena.
    pub fn sha256(&self) -> sha2::digest::Output<sha2::Sha256> {
        use sha2::Digest;
        sha2::Sha256::digest(&self.buf.as_slice::<u8>()[..self.bytes])
    }

    pub fn get(&self, l: usize, e: usize) -> Option<[&[u8]; 3]> {
        let (at, len) = (self.place(l, e)?, &self.len[l * self.n_experts + e]);
        let b = self.buf.as_slice::<u8>();
        Some(std::array::from_fn(|i| &b[at[i]..at[i] + len[i]]))
    }

    /// where expert e of layer l has its gate, up and down in `buf`
    pub fn place(&self, l: usize, e: usize) -> Option<[usize; 3]> {
        let a = &self.at[l * self.n_experts + e];
        let gate = a[0].load(Ordering::Acquire);
        (gate != NOT_HERE).then(|| [gate, a[1].load(Ordering::Relaxed), a[2].load(Ordering::Relaxed)])
    }

    /// expert e of layer l is at `at` from now on (None: no longer in the arena). Between steps only.
    pub fn set(&self, l: usize, e: usize, at: Option<[usize; 3]>) {
        let (a, at) = (&self.at[l * self.n_experts + e], at.unwrap_or([NOT_HERE; 3]));
        a[1].store(at[1], Ordering::Relaxed);
        a[2].store(at[2], Ordering::Relaxed);
        a[0].store(at[0], Ordering::Release);
    }

    /// the experts in it
    pub fn count(&self) -> usize {
        self.at.iter().filter(|a| a[0].load(Ordering::Relaxed) != NOT_HERE).count()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn t16_split_parsing() {
        assert_eq!(parse_t16_split(None), (4, 3));
        assert_eq!(parse_t16_split(Some("3,1")), (3, 1));
        assert_eq!(parse_t16_split(Some(" 10 / 9 ")), (10, 9));
        assert_eq!(parse_t16_split(Some("0,1")), (4, 3));
        assert_eq!(parse_t16_split(Some("11,3")), (4, 3));
        assert_eq!(parse_t16_split(Some("3,10")), (4, 3));
        assert_eq!(parse_t16_split(Some("bogus")), (4, 3));
    }
}
