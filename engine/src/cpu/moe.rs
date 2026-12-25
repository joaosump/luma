//! Routed experts on the CPU: out[t] += down(silu(min(gate x, L)) * clamp(up x, -L, L) * weight), L = swiglu_limit.
//! The routing weight scales the SwiGLU output before down (model.py Expert.forward); h is re-quantized
//! to 256-blocks for the down projection.

use super::pool::{Ctx, Pool};
use super::qdot::{QAct, QActRaw, QK, dot_rows, dot_rows_sel};
use crate::gguf::GType;
use crate::numerics::silu;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering::*};

pub const SWIGLU_LIMIT: f32 = 10.0;
/// tokens per call (verify batch)
pub const MAX_TOKENS: usize = 16;
const RU: usize = 64; // gate/up rows per work unit (4 units per 256-block of h)
const RD: usize = 64; // down rows per work unit

/// One expert's weights: gate/up [inter][dim] in `gu`, down [dim][inter] in `dn`, rows contiguous.
/// `tails`: resident copies of the T16-layout matrices' suh | svh tails (gate, up, down), or empty slices
/// (NO_TAILS: read them from the matrices). Experts read from the GGUF mapping get copies, so the activation prep and
/// the post steps never wait on their pages (handoff.rs).
#[derive(Clone, Copy)]
pub struct ExpertW<'a> {
    pub gu: GType,
    pub gate: &'a [u8],
    pub up: &'a [u8],
    pub dn: GType,
    pub down: &'a [u8],
    pub tails: [&'a [u8]; 3],
}

pub const NO_TAILS: [&[u8]; 3] = [&[], &[], &[]];

impl<'a> ExpertW<'a> {
    pub fn inter(&self, dim: usize) -> usize {
        if let Some(k2) = crate::t16::k2(self.gu) {
            // T16: trellis | suh | svh, dim * inter * k2 / 16 + 2 dim + 2 inter bytes
            return (self.gate.len() - 2 * dim) / (dim * k2 / 16 + 2);
        }
        self.gate.len() / self.gu.row_bytes(dim)
    }
    pub fn bytes(&self) -> usize {
        self.gate.len() + self.up.len() + self.down.len()
    }
    /// suh / svh of matrix r (0 gate, 1 up, 2 down; T16 layout, K2 k2, k inputs, n outputs): the resident
    /// copy if there is one, else the matrix's own tail (t16k::scales)
    pub fn scales(&self, r: usize, k2: usize, k: usize, n: usize) -> (&'a [u8], &'a [u8]) {
        let t = self.tails[r];
        if t.is_empty() {
            return super::t16k::scales([self.gate, self.up, self.down][r], k2, k, n);
        }
        (&t[..2 * k], &t[2 * k..2 * k + 2 * n])
    }
}

/// the clamp `swiglu` applies (f32 bits): SWIGLU_LIMIT unless the model has none (qwen4exp: infinity)
static LIMIT: AtomicU32 = AtomicU32::new(0x4120_0000);

/// [qwen4exp] set the SwiGLU clamp of every CPU expert call in this process (f32::INFINITY: none)
pub fn set_swiglu_limit(l: f32) {
    LIMIT.store(l.to_bits(), Relaxed);
}

#[inline]
pub fn swiglu(g: f32, u: f32, w: f32) -> f32 {
    let l = f32::from_bits(LIMIT.load(Relaxed));
    silu(g.min(l)) * u.clamp(-l, l) * w
}

/// Single-threaded: x [t][dim], w [t], out [t][dim] +=.
pub fn expert_forward(e: &ExpertW, dim: usize, x: &[f32], t: usize, w: &[f32], out: &mut [f32]) {
    let inter = e.inter(dim);
    let xa = QAct::new(x, t, dim, &[e.gu]);
    let (mut g, mut u) = (vec![0f32; t * inter], vec![0f32; t * inter]);
    dot_rows(e.gu, e.gate, dim, &xa, &mut g);
    dot_rows(e.gu, e.up, dim, &xa, &mut u);
    let h: Vec<f32> = (0..t * inter).map(|i| swiglu(g[i], u[i], w[i / inter])).collect();
    let ha = QAct::new(&h, t, inter, &[e.dn]);
    let mut y = vec![0f32; t * dim];
    dot_rows(e.dn, e.down, inter, &ha, &mut y);
    for (o, y) in out.iter_mut().zip(&y) {
        *o += y;
    }
}

#[derive(Clone, Copy)]
struct PtrF32(*mut f32);
unsafe impl Send for PtrF32 {}
unsafe impl Sync for PtrF32 {}

/// One layer's CPU experts on a pool: x quantized across workers, barrier, gate+up rows split across workers
/// (h quantized per 256-block by whoever finishes its last rows), then down rows (each worker owns its output rows;
/// after a barrier, or with `pool_dep` as each expert's h is ready). The caller spins until done, so it should not sit
/// on one of the pool's CPUs.
pub struct CpuMoe {
    pub pool: Pool,
    xa: QAct,
    xa_valid: bool,
    ha: Vec<QAct>,
    h: Vec<Vec<f32>>,
    gu_tys: Vec<GType>,
    ha_raw: Vec<QActRaw>,
    h_ptrs: Vec<PtrF32>,
    toks: Vec<Vec<usize>>,
    cnt: Vec<AtomicU32>,
    claim: Vec<AtomicBool>,
    t16: T16Scratch,
    /// forward_t16's schedule (T16Sched::from_env at new)
    pub t16_sched: T16Sched,
    /// LUMA_T16_MIX (read at new; default on, 0 off): each worker takes its owned gate / up units
    /// alternately from experts its last prefetch loaded whole (in its caches) and from the others, starting with an
    /// uncached one, so the DRAM streams while workers compute on cached units (they took the cached ones first: the
    /// predicted experts lead the route order). Units are independent: same outputs. xa150 agent text +1.1% in a pair.
    pub t16_mix: bool,
    /// per pool worker, what its prefetches loaded for the next forward (PfState); forward_t16 takes it
    /// (t16_mix's cached units, the accounting), LUMA_PF_EARLY's idle workers start the next one
    pf: Vec<std::sync::Mutex<PfState>>,
    pf_dirty: bool,
    /// LUMA_LANE (handoff.rs): the next forward_t16 call leaves the last blocks of h of its last expert to GPU0's lane
    pub lane: Option<Lane>,
    /// LUMA_POOL_DEP (read at new; default on, 0 off): the codebook path (Job) has no barrier between gate / up and
    /// down: a down unit takes the experts in order, each once all blocks of its h are quantized. Same outputs.
    pub pool_dep: bool,
}

/// LUMA_LANE: GPU0 computes the gate / up raw outputs of blocks b0.. of the last expert of a one-token forward_t16
/// call (its gate / up units are not run here); once `*flag >= seq` they are at `out` ([gate | up] x 256 per block),
/// and the calling thread (or a worker waiting for one) finishes each block as forward_t16 finishes its own (Hadamard,
/// svh, SwiGLU, bf16, the down's input); the expert's down runs after the others': the same bits, added in its place
#[derive(Clone, Copy)]
pub struct Lane {
    pub flag: *const AtomicU32,
    pub seq: u32,
    pub b0: usize,
    /// LUMA_LANE_SPAN2: optional start block of the second-to-last CPU expert (nb = none)
    pub b0_2: usize,
    pub out: *const f32,
    /// LUMA_LANE_CHECK=1: the CPU computes the lane's blocks too, uses its own values and compares GPU0's with them
    /// bit for bit (lane_check::ACC)
    pub check: bool,
}
unsafe impl Send for Lane {}
unsafe impl Sync for Lane {}

/// LUMA_LANE_CHECK's counts (process-wide): [raw values compared, values whose bits differ]
pub mod lane_check {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    pub static ACC: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
    pub fn snapshot() -> [u64; 2] {
        std::array::from_fn(|i| ACC[i].load(Relaxed))
    }
}

/// one worker's prefetch progress for the next forward: the experts (gate pointers) whose share it loaded
/// whole, and the one it stopped inside with the bytes of its share loaded. A later pass of any plan skips the former
/// and resumes the latter.
#[derive(Default)]
pub struct PfState {
    have: Vec<usize>,
    part: Option<(usize, usize)>,
}

/// the next layer's predicted CPU experts as prefetch() takes them: [gate, up, down] slices (arena),
/// per expert whether its gate / up and its down are T16, and whether that layer's calls run forward_t16
pub type PfPlan<'a> = (Vec<[&'a [u8]; 3]>, Vec<(bool, bool)>, bool);
/// LUMA_PF_EARLY: what forward_t16's idle workers call for the next layer's plan (None until the GPU
/// published its prediction)
pub type EarlyFn<'a, 'p> = dyn Fn() -> Option<PfPlan<'p>> + Sync + 'a;

/// LUMA_PF_EARLY=1 (read once; default off): a forward_t16 worker that runs out of units of its layer
/// loads its share of the next layer's predicted experts until the last worker is done, instead of idling; the
/// window prefetch after the call resumes where it stopped. Loads only: the same outputs.
pub fn pf_early() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| std::env::var("LUMA_PF_EARLY").is_ok_and(|v| v == "1"));
    *ON
}

/// lookahead prefetch accounting (process-wide sums, bytes): [loaded as whole experts (each worker's
/// owned units of the experts it got through), of those the next forward read (the expert was picked), loaded early
/// (LUMA_PF_EARLY, during the previous forward)]
pub mod pf_stats {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    pub(super) static ACC: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
    pub fn snapshot() -> [u64; 3] {
        std::array::from_fn(|i| ACC[i].load(Relaxed))
    }
}

/// worker `id` of `n`'s share of one expert ([gate, up, down]) as prefetch() loads it, in order: its
/// owned gate / up units (each the gate then the up slice), then its owned down units (`upe` / `dpe` units per matrix;
/// `t16`: whether gate / up and down are T16, whose suh / svh tails follow the trellis)
#[allow(clippy::too_many_arguments)]
fn owned_ranges<'a>(e: [&'a [u8]; 3], t16: (bool, bool), upe: usize, dpe: usize, dim: usize, inter: usize, id: usize, n: usize) -> impl Iterator<Item = &'a [u8]> + 'a {
    let scales = |is16: bool| if is16 { 2 * (dim + inter) } else { 0 };
    let [g, u, dn] = e;
    let (gs, ds) = ((g.len() - scales(t16.0)) / upe, (dn.len() - scales(t16.1)) / dpe);
    let gu = (0..upe).filter(move |&k| owner_gu(g.as_ptr(), k, n) == id).flat_map(move |k| [&g[k * gs..][..gs], &u[k * gs..][..gs]]);
    let down = (0..dpe).filter(move |&i| owner_dn(i, n) == id).map(move |i| &dn[i * ds..][..ds]);
    gu.chain(down)
}

/// gate / up and down units per matrix of a prefetch: 64 outputs either way for gate / up (RU rows, or
/// forward_t16's 4 tile columns / 64 codebook rows); down 128 outputs in forward_t16's calls, else RD rows
fn pf_units(dim: usize, inter: usize, t16_call: bool) -> (usize, usize) {
    (inter / RU, if t16_call { dim / 128 } else { dim / RD })
}

/// load this worker's share (`id` of `n`) of `experts` with real loads (one per 64-byte line), until
/// `stop()` (checked every 2 KiB), skipping the experts `st` has whole and resuming the one it stopped inside; `st`
/// is updated. Returns (bytes of the experts got through whole now, bytes loaded now).
#[allow(clippy::too_many_arguments)]
fn pf_load(experts: &[[&[u8]; 3]], t16: &[(bool, bool)], t16_call: bool, dim: usize, inter: usize, id: usize, n: usize, st: &mut PfState, stop: &dyn Fn() -> bool) -> (u64, u64) {
    let (upe, dpe) = pf_units(dim, inter, t16_call);
    let (mut sink, mut whole_b, mut now) = (0u64, 0u64, 0u64);
    for (&e, &k) in experts.iter().zip(t16) {
        let gate = e[0].as_ptr() as usize;
        if st.have.contains(&gate) {
            continue;
        }
        // a resumed expert starts at the line the earlier pass stopped at (ranges are multiples of 64 bytes)
        let mut skip = match st.part {
            Some((g, b)) if g == gate => b,
            _ => 0,
        };
        let (mut pos, mut eb) = (0usize, 0u64);
        for r in owned_ranges(e, k, upe, dpe, dim, inter, id, n) {
            eb += r.len() as u64;
            if skip >= r.len() {
                skip -= r.len();
                pos += r.len();
                continue;
            }
            let mut o = std::mem::take(&mut skip);
            while o < r.len() {
                if o % 2048 == 0 && stop() {
                    st.part = Some((gate, pos + o));
                    std::hint::black_box(sink);
                    return (whole_b, now);
                }
                sink ^= unsafe { std::ptr::read_volatile(r.as_ptr().add(o) as *const u64) };
                now += 64;
                o += 64;
            }
            pos += r.len();
        }
        st.have.push(gate);
        whole_b += eb;
    }
    std::hint::black_box(sink);
    (whole_b, now)
}

/// [from dsx] forward_t16's work schedule (bit-exact outputs whichever it is): each expert's last gate /
/// up columns as a guided tail of `tw`-column units, about `tper` per worker (0: none, every unit 4 columns), and down
/// without a barrier (`pipe`: each down unit takes an expert's h blocks as they become ready). dsx's default: 2 tail
/// units of 1 column per worker, and pipe. From LUMA_T16_TAIL=TPER[,TW] (0 = none) and LUMA_T16_PIPE=0|1.
/// `dsplit` (LUMA_T16_DNSPLIT=1; one-token calls): down work items are (unit, expert) pairs instead of whole units, so
/// idle workers take single experts' slices at the end; the worker finishing a unit's last expert adds them all in call
/// order (the same sums).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct T16Sched {
    pub tper: usize,
    pub tw: usize,
    pub pipe: bool,
    pub dsplit: bool,
}

impl T16Sched {
    pub const BARRIER: T16Sched = T16Sched { tper: 0, tw: 1, pipe: false, dsplit: false };
    pub fn from_env() -> T16Sched {
        let t: Vec<usize> = std::env::var("LUMA_T16_TAIL").unwrap_or_default().split(',').filter_map(|v| v.trim().parse().ok()).collect();
        T16Sched {
            tper: t.first().copied().unwrap_or(2),
            tw: t.get(1).copied().unwrap_or(1).clamp(1, 2),
            pipe: std::env::var("LUMA_T16_PIPE").map_or(true, |v| v != "0"),
            dsplit: std::env::var("LUMA_T16_DNSPLIT").is_ok_and(|v| v == "1"),
        }
    }
}

/// T16 calls (t16k): per (expert, token) the int8 activations of gate, up and down, the raw gate / up
/// outputs and h
#[derive(Default)]
struct T16Scratch {
    ag: Vec<super::t16k::Act>,
    au: Vec<super::t16k::Act>,
    ad: Vec<super::t16k::Act>,
    g: Vec<Vec<f32>>,
    u: Vec<Vec<f32>>,
    h: Vec<Vec<f32>>,
    cnt: Vec<AtomicU32>,
    /// gate / up units of 4 tile columns, then down units: taken
    claim: Vec<AtomicBool>,
    /// per (expert, 256-block of h): 1 once the block's down input is prepared (phase 3 waits on it)
    ready: Vec<AtomicU32>,
    next: [Padded; 2],
    /// T16Sched::dsplit: per (down unit, expert) its 128 outputs (one token), taken flags, and per unit
    /// the experts done
    dslot: Vec<[f32; 128]>,
    dclaim: Vec<AtomicBool>,
    ddone: Vec<AtomicU32>,
}

#[repr(align(128))]
#[derive(Default)]
struct Padded(AtomicUsize);

/// LUMA_T16_PROF=1 (read once): forward_t16 times its phases on every worker, summed over workers and
/// calls in ns: [dispatch (call start -> worker start), x prep, barrier, gate/up kernel, gate/up post (post_block,
/// SwiGLU, h prep), down waits for h blocks, down kernel, down post + accumulate, end imbalance (worker done -> call
/// done), call wall time (once per call), calls]
pub mod t16_prof {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    pub const N: usize = 11;
    pub const NAMES: [&str; 9] = ["dispatch", "x prep", "barrier", "gate/up kernel", "gate/up post", "down h wait", "down kernel", "down post", "end imbalance"];
    pub(super) static ACC: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];
    pub fn on() -> bool {
        static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| std::env::var("LUMA_T16_PROF").is_ok_and(|v| v == "1"));
        *ON
    }
    /// the sums so far (ns; the last entry: calls)
    pub fn snapshot() -> [u64; N] {
        std::array::from_fn(|i| ACC[i].load(Relaxed))
    }
}

/// the pool thread that prefetches, and then first computes, gate/up unit u of the expert whose gate rows
/// start at `gate` (keyed by address: prefetch gets the arena's slices, forward the same) / down unit i: the lines it
/// prefetched are in its own L2 or its CCD's L3, not on any of the pool's cores on either CCD
fn owner_gu(gate: *const u8, u: usize, n: usize) -> usize {
    (((gate as usize >> 12).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40) + u) % n
}
fn owner_dn(i: usize, n: usize) -> usize {
    i % n
}

/// LUMA_COLD_LAST (read once; default on, 0 off): forward_t16 runs the experts that carry resident tails
/// (read from the GGUF mapping) after the others
fn cold_last() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| std::env::var("LUMA_COLD_LAST").map_or(true, |v| v != "0"));
    *ON
}

/// LUMA_T16_KEEP_SCRATCH (read once; default on, 0 off): forward_t16's per-(expert, token) scratch (activations,
/// g / u / h, down slots) only grows, to the largest call so far, instead of following every call's expert count:
/// no frees, allocations or zero fills between calls whose expert count changes. Every slot a call reads is written
/// by that call first (prep writes the activations, the gate / up kernels start each g / u at their first group,
/// down slots likewise), so the outputs are bit-identical
fn keep_scratch_on() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| !std::env::var("LUMA_T16_KEEP_SCRATCH").is_ok_and(|v| v == "0"));
    *ON
}

/// LUMA_LANE_DSPLIT (read once; default on, 0 off): fine (unit, expert) Pass 1 + 64-output half-unit Pass 2 for
/// LUMA_LANE with zero ddone spin; bit-exact to legacy two-pass whole-unit down
fn lane_dsplit_on() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| !std::env::var("LUMA_LANE_DSPLIT").is_ok_and(|v| v == "0"));
    *ON
}

/// `forward_sparse`'s inputs, [t][dim]: f32, or values that bf16 holds as bf16 (T16-layout experts only)
#[derive(Clone, Copy)]
pub enum Rows<'a> {
    F32(&'a [f32]),
    Bf16(&'a [u16]),
}

impl Rows<'_> {
    fn len(&self) -> usize {
        match self {
            Rows::F32(x) => x.len(),
            Rows::Bf16(x) => x.len(),
        }
    }
}

/// the T16-layout kernels of a matrix type: EXL3 mul1 (m1k) or T16 (t16k); the same Act, units and order
fn t16_prep(ty: GType, x: &[f32], suh: &[u8], gr: usize, a: &mut super::t16k::Act, n_toks: usize) {
    if crate::t16::mul1(ty) { super::m1k::prep_group_for(x, suh, gr, a, n_toks) } else { super::t16k::prep_group(x, suh, gr, a) }
}

#[allow(clippy::too_many_arguments)]
fn t16_gemv(ty: GType, m: &[u8], k2: usize, k: usize, n: usize, acts: &[&super::t16k::Act], nb0: usize, nb1: usize, outs: &mut [&mut [f32]], g0: usize, g1: usize) {
    if crate::t16::mul1(ty) {
        super::m1k::gemv_multi_groups(m, k2, k, n, acts, nb0, nb1, outs, g0, g1)
    } else {
        super::t16k::gemv_multi_groups(m, k2, k, n, acts, nb0, nb1, outs, g0, g1)
    }
}

struct Job<'a> {
    ex: &'a [ExpertW<'a>],
    dim: usize,
    inter: usize,
    x: &'a [f32],
    xa: *const QAct,
    xa_raw: QActRaw,
    ha: *const QAct,
    ha_raw: &'a [QActRaw],
    h: &'a [PtrF32],
    toks: &'a [Vec<usize>],
    w: &'a [f32],
    t: usize,
    cnt: &'a [AtomicU32],
    claim: &'a [AtomicBool],
    out: *mut f32,
    dep: bool,
    overwrite: bool,
}
unsafe impl Sync for Job<'_> {}

impl CpuMoe {
    pub fn new(pool: Pool) -> CpuMoe {
        CpuMoe {
            pool,
            xa: QAct::default(),
            xa_valid: false,
            ha: vec![],
            h: vec![],
            gu_tys: vec![],
            ha_raw: vec![],
            h_ptrs: vec![],
            toks: vec![],
            cnt: vec![],
            claim: vec![],
            t16: T16Scratch::default(),
            t16_sched: T16Sched::from_env(),
            t16_mix: std::env::var("LUMA_T16_MIX").map_or(true, |v| v != "0"),
            pf: vec![],
            pf_dirty: false,
            lane: None,
            pool_dep: std::env::var("LUMA_POOL_DEP").map_or(true, |v| v != "0"),
        }
    }

    /// Last codebook forward's quantized input activations (private CPU RAM, valid while `xa_ready(t, dim)`).
    pub fn xa(&self) -> &QAct {
        &self.xa
    }

    /// Whether `xa()` holds `t` quantized vectors of length `dim` from the immediately preceding forward / `quantize_x`.
    pub fn xa_ready(&self, t: usize, dim: usize) -> bool {
        self.xa_valid && self.xa.t == t && self.xa.n == dim
    }

    /// Quantize `x` ([t][dim]) into `self.xa` in parallel (natural i8 layout, for prefetch router when no CPU experts ran).
    pub fn quantize_x(&mut self, x: &[f32], t: usize, dim: usize) {
        assert_eq!(x.len(), t * dim);
        assert_eq!(dim % QK, 0);
        self.xa.reset(t, dim, &[GType::Q8_0]);
        let xa_raw = self.xa.raw();
        let xb = dim / QK;
        self.pool.run(&|c: &Ctx| {
            for i in (c.id..t * xb).step_by(c.n) {
                unsafe { xa_raw.quantize_block(i / xb, i % xb, &x[i * QK..(i + 1) * QK]) };
            }
        });
        self.xa_valid = true;
    }

    /// Load `experts` ([gate, up, down] slices) into the caches (64-byte lines) in the given order, each
    /// work unit by its owner (owner_gu / owner_dn, units as in forward for `dim` / `inter`), until `stop()` (the next
    /// layer's route is published, or another server slot's; checked every 2 KiB): the bytes the next forward() will
    /// most likely read, fetched while the CPU would otherwise wait for the GPU. `t16`: per expert, whether its gate/up
    /// and its down are T16 (their units span the trellis bytes before suh / svh); `t16_call`: the layer's calls run
    /// forward_t16 (any T16 expert in the layer), whose down units are 128 outputs (64 rows in the codebook path's).
    /// Returns the bytes loaded and whether every worker got through its share before `stop()`. Each
    /// worker skips the experts an earlier pass for the same forward (LUMA_PF_EARLY's, or a prefetch of another plan)
    /// loaded whole and resumes the one it stopped inside (PfState).
    pub fn prefetch(&mut self, experts: &[[&[u8]; 3]], t16: &[(bool, bool)], t16_call: bool, dim: usize, inter: usize, stop: &(dyn Fn() -> bool + Sync)) -> (u64, bool) {
        let (loaded, stopped) = (AtomicUsize::new(0), AtomicBool::new(false));
        let th = self.pool.threads();
        self.pf.resize_with(th, Default::default);
        self.pf_dirty = true;
        let pf = &self.pf;
        self.pool.run(&|c: &Ctx| {
            // real loads, one per 64-byte line: prefetch hints (prefetcht1) are dropped once the miss buffers fill, and
            // gave a third of the gain (2026-10-19: decode +1-2% with hints, +6-7% with loads)
            let mut st = pf[c.id].lock().unwrap();
            let (whole_b, now) = pf_load(experts, t16, t16_call, dim, inter, c.id, c.n, &mut st, stop);
            if experts.iter().any(|e| !st.have.contains(&(e[0].as_ptr() as usize))) {
                stopped.store(true, Relaxed);
            }
            loaded.fetch_add(now as usize, Relaxed);
            pf_stats::ACC[0].fetch_add(whole_b, Relaxed);
        });
        (loaded.into_inner() as u64, !stopped.into_inner())
    }

    /// x [t][dim]; w [expert][t] routing weights (0 = token not routed there); out [t][dim] +=. Any t (prefill's
    /// hybrid path passes a whole turn), but at most MAX_TOKENS routed tokens per entry of `ex` (an expert may appear
    /// more than once, with disjoint tokens).
    pub fn forward(&mut self, ex: &[ExpertW], dim: usize, x: &[f32], t: usize, w: &[f32], out: &mut [f32]) {
        self.forward_impl(ex, dim, x, t, w, out, None, false)
    }

    /// Same as `forward`, but overwrites `out` (bit-exact to `out.fill(0.0); self.forward(...)`, parallelizing the
    /// zeroing and writing mapped output memory once per float).
    pub fn forward_overwrite(&mut self, ex: &[ExpertW], dim: usize, x: &[f32], t: usize, w: &[f32], out: &mut [f32]) {
        self.forward_impl(ex, dim, x, t, w, out, None, true)
    }

    /// [DS-P45] Zero a float slice in parallel across the worker pool (hides 60-335 MB `h.out` zeroing behind DMA).
    pub fn zero_slice(&self, out: &mut [f32]) {
        let len = out.len();
        if len == 0 {
            return;
        }
        struct Ptr(*mut f32);
        unsafe impl Sync for Ptr {}
        unsafe impl Send for Ptr {}
        let p = Ptr(out.as_mut_ptr());
        self.pool.run(&|c: &Ctx| unsafe {
            let p = &p;
            let s0 = len * c.id / c.n;
            let s1 = len * (c.id + 1) / c.n;
            if s1 > s0 {
                std::ptr::write_bytes(p.0.add(s0), 0, s1 - s0);
            }
        });
    }

    /// [DS-P45] Prefill hybrid forward taking sparse `(row, weight)` lists per expert entry and L3-batching `forward_t16`
    /// in strict `0..ex.len()` order (`batch == 0`: unbatched). Bit-identical to `forward` on dense `w`.
    pub fn forward_sparse(&mut self, ex: &[ExpertW], dim: usize, x: Rows, t: usize, sparse: &[Vec<(usize, f32)>], out: &mut [f32], batch: usize) {
        assert!(x.len() == t * dim && sparse.len() == ex.len() && out.len() == t * dim);
        self.xa_valid = false;
        if ex.is_empty() {
            return;
        }
        let any_t16 = ex.iter().any(|e| crate::t16::k2(e.gu).is_some() || crate::t16::k2(e.dn).is_some());
        if !any_t16 {
            let Rows::F32(x) = x else { panic!("bf16 inputs for codebook experts") };
            let mut w = vec![0.0f32; ex.len() * t];
            for (e, tk) in sparse.iter().enumerate() {
                for &(r, wt) in tk {
                    w[e * t + r] = wt;
                }
            }
            return self.forward_impl(ex, dim, x, t, &w, out, None, false);
        }
        let inter = ex[0].inter(dim);
        if batch > 0 && t > 1 && ex.len() > batch {
            for b0 in (0..ex.len()).step_by(batch) {
                let b1 = (b0 + batch).min(ex.len());
                self.forward_t16_inner(&ex[b0..b1], dim, inter, x, t, &[], Some(&sparse[b0..b1]), out, None);
            }
        } else {
            self.forward_t16_inner(ex, dim, inter, x, t, &[], Some(sparse), out, None);
        }
    }

    /// forward(), and with `early` (LUMA_PF_EARLY, forward_t16 calls only) its idle workers start on the
    /// next layer's prefetch (`early` gives its plan once the GPU published it; see pf_early)
    #[allow(clippy::too_many_arguments)]
    pub fn forward_early(&mut self, ex: &[ExpertW], dim: usize, x: &[f32], t: usize, w: &[f32], out: &mut [f32], early: Option<&EarlyFn<'_, '_>>) {
        self.forward_impl(ex, dim, x, t, w, out, early, false)
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_impl(&mut self, ex: &[ExpertW], dim: usize, x: &[f32], t: usize, w: &[f32], out: &mut [f32], early: Option<&EarlyFn<'_, '_>>, overwrite: bool) {
        assert!(x.len() == t * dim && w.len() == ex.len() * t && out.len() == t * dim);
        self.xa_valid = false;
        let any_t16 = ex.iter().any(|e| crate::t16::k2(e.gu).is_some() || crate::t16::k2(e.dn).is_some());
        // prefetch state is for the forward that follows it: this one takes it (forward_t16) or drops it
        if !any_t16 && self.pf_dirty {
            for s in &mut self.pf {
                let st = s.get_mut().unwrap();
                st.have.clear();
                st.part = None;
            }
            self.pf_dirty = false;
        }
        if ex.is_empty() {
            if overwrite {
                out.fill(0.0);
            }
            return;
        }
        let inter = ex[0].inter(dim);
        // any T16 matrix in the call: forward_t16, which also runs codebook roles (mixed layers / experts)
        if any_t16 {
            if overwrite {
                out.fill(0.0);
            }
            if early.is_some() {
                self.pf_dirty = true;
            }
            return self.forward_t16(ex, dim, inter, x, t, w, out, early);
        }
        // [qwen4exp] inter % 256 != 0 (640): h's last 256-block is partial (QAct pads it), fewer gate / up units fill it
        assert!(inter % RU == 0 && dim % RD == 0);
        let ne = ex.len();
        self.gu_tys.clear();
        self.gu_tys.extend(ex.iter().map(|e| e.gu));
        self.xa.reset(t, dim, &self.gu_tys);
        self.toks.resize_with(ne, Vec::new);
        self.ha.resize_with(ne, QAct::default);
        self.h.resize_with(ne, Vec::new);
        let mut active_ne = 0usize;
        for (e, xe) in ex.iter().enumerate() {
            assert_eq!(xe.inter(dim), inter);
            let tk = &mut self.toks[e];
            tk.clear();
            tk.extend((0..t).filter(|&j| w[e * t + j] != 0.0));
            assert!(tk.len() <= MAX_TOKENS, "{} tokens routed to one expert entry", tk.len());
            if !tk.is_empty() {
                active_ne += 1;
            }
            self.ha[e].reset(tk.len(), inter, &[xe.dn]);
            if self.h[e].len() < tk.len() * inter {
                self.h[e].resize(tk.len() * inter, 0.0);
            }
        }
        if active_ne == 0 {
            if overwrite {
                out.fill(0.0);
            }
            return;
        }
        let nb = inter.div_ceil(QK);
        self.cnt.resize_with(ne * nb, || AtomicU32::new(0));
        for c in &self.cnt[..ne * nb] {
            c.store(0, Relaxed);
        }
        let nd = dim / RD;
        let units = ne * (inter / RU) + nd;
        self.claim.resize_with(units, || AtomicBool::new(false));
        for c in &self.claim[..units] {
            c.store(false, Relaxed);
        }
        self.ha_raw.clear();
        self.ha_raw.extend(self.ha[..ne].iter_mut().map(|a| a.raw()));
        self.h_ptrs.clear();
        self.h_ptrs.extend(self.h[..ne].iter_mut().map(|v| PtrF32(v.as_mut_ptr())));
        let job = Job {
            ex,
            dim,
            inter,
            x,
            xa_raw: self.xa.raw(),
            xa: &self.xa,
            ha: self.ha.as_ptr(),
            ha_raw: &self.ha_raw,
            h: &self.h_ptrs,
            toks: &self.toks,
            w,
            t,
            cnt: &self.cnt,
            claim: &self.claim,
            out: out.as_mut_ptr(),
            dep: self.pool_dep,
            overwrite,
        };
        self.pool.run(&|c: &Ctx| job.work(c));
        self.xa_valid = true;
    }

    /// [from dsx] T16 experts (t16k): workers prepare x per (expert, token, 256-group) for gate and up;
    /// barrier; gate / up in units of 4 tile columns and a finer tail (T16Sched), and whoever finishes a 256-block of
    /// an expert's outputs applies the output Hadamard, svh and SwiGLU (h rounded to bf16, as the GPU's t16d_post_gu)
    /// and prepares that block of h for down; barrier (none with T16Sched::pipe); down in units of 128 outputs (8 tile
    /// columns), each worker owning its outputs.
    /// Mixed calls: any role of any expert may be a codebook type instead (qdot's kernels on the same
    /// units): x is then also quantized to QAct blocks in phase 1, a codebook gate / up skips the Hadamard / svh step,
    /// a codebook down gets its h unrounded (as the codebook path's Job) quantized per 256-block and waits for all of
    /// them. Pure codebook experts in such a call give the codebook path's per-expert results bit for bit.
    #[allow(clippy::too_many_arguments)]
    fn forward_t16(&mut self, ex: &[ExpertW], dim: usize, inter: usize, x: &[f32], t: usize, w: &[f32], out: &mut [f32], early: Option<&EarlyFn<'_, '_>>) {
        self.forward_t16_inner(ex, dim, inter, Rows::F32(x), t, w, None, out, early)
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_t16_inner(
        &mut self,
        ex: &[ExpertW],
        dim: usize,
        inter: usize,
        x: Rows,
        t: usize,
        w: &[f32],
        sparse: Option<&[Vec<(usize, f32)>]>,
        out: &mut [f32],
        early: Option<&EarlyFn<'_, '_>>,
    ) {
        let ne = ex.len();
        // LUMA_LANE: the lane's expert is the last of `ex`. Only where every expert has one token at most (below), which
        // the caller sees to
        let lane = self.lane.take().filter(|_| ne >= 1);
        assert!(inter % 256 == 0 && dim % 256 == 0 && QK == 256);
        for e in ex {
            assert_eq!(e.inter(dim), inter);
        }
        let is16 = |ty: GType| crate::t16::k2(ty).is_some();
        let (toks, tok_w): (Vec<Vec<usize>>, Vec<Vec<f32>>) = if let Some(sp) = sparse {
            (
                sp.iter().map(|tk| tk.iter().map(|&(r, _)| r).collect()).collect(),
                sp.iter().map(|tk| tk.iter().map(|&(_, wt)| wt).collect()).collect(),
            )
        } else {
            let tk: Vec<Vec<usize>> = (0..ne).map(|e| (0..t).filter(|&j| w[e * t + j] != 0.0).collect()).collect();
            let tw: Vec<Vec<f32>> = (0..ne).map(|e| tk[e].iter().map(|&j| w[e * t + j]).collect()).collect();
            (tk, tw)
        };
        assert!(toks.iter().all(|tk| tk.len() <= MAX_TOKENS), "more than {MAX_TOKENS} tokens routed to one expert entry");
        // no expert shared between tokens (always so for one token): the down's finer items, which keep one row an expert
        let single = toks.iter().all(|tk| tk.len() <= 1);
        assert!(single || lane.is_none(), "LUMA_LANE beside an expert of several tokens");
        // codebook roles: x as QAct blocks (all tokens) for codebook gate / up, h per expert for codebook down
        let cb_gu: Vec<GType> = ex.iter().map(|e| e.gu).filter(|&ty| !is16(ty)).collect();
        let xq = !cb_gu.is_empty();
        if xq {
            self.xa.reset(t, dim, &cb_gu);
        }
        self.ha.resize_with(ne, QAct::default);
        for (e, xe) in ex.iter().enumerate() {
            if !is16(xe.dn) {
                self.ha[e].reset(toks[e].len(), inter, &[xe.dn]);
            }
        }
        #[derive(Clone, Copy)]
        struct R(QActRaw);
        unsafe impl Sync for R {}
        unsafe impl Send for R {}
        let xa_raw = R(self.xa.raw());
        let ha_raw: Vec<R> = self.ha.iter_mut().map(|a| R(a.raw())).collect();
        struct C(*const QAct);
        unsafe impl Sync for C {}
        unsafe impl Send for C {}
        let (xa_p, ha_p) = (C(&self.xa), C(self.ha.as_ptr()));
        // LUMA_PF_EARLY (the caller passes `early` only then): workers through with their units, and the
        // next layer's plan once one of them got it
        let fin = AtomicUsize::new(0);
        let plan: std::sync::OnceLock<PfPlan> = std::sync::OnceLock::new();
        let th0 = self.pool.threads();
        self.pf.resize_with(th0, Default::default);
        let pf = &self.pf;
        let mix = self.t16_mix;
        let s = &mut self.t16;
        let slots = ne * MAX_TOKENS;
        let keep = keep_scratch_on();
        for v in [&mut s.ag, &mut s.au, &mut s.ad] {
            if !keep || v.len() < slots {
                v.resize_with(slots, Default::default);
            }
        }
        for (e, tk) in toks.iter().enumerate() {
            for j in 0..tk.len() {
                let i = e * MAX_TOKENS + j;
                let (gu1, dn1) = (crate::t16::mul1(ex[e].gu), crate::t16::mul1(ex[e].dn));
                for (a, k, m1) in [(&mut s.ag[i], dim, gu1), (&mut s.au[i], dim, gu1), (&mut s.ad[i], inter, dn1)] {
                    a.x4.resize(k / 2, 0);
                    if m1 {
                        a.x1.resize(k, 0);
                        a.x2.resize(k / 2, 0);
                    }
                    a.d.resize(k / 256, 0.0);
                    a.s.resize(k / 256, 0);
                }
            }
        }
        for v in [&mut s.g, &mut s.u, &mut s.h] {
            if !keep || v.len() < slots {
                v.resize_with(slots, Vec::new);
            }
            for b in v[..slots].iter_mut() {
                b.resize(inter, 0.0);
            }
        }
        let nb = inter / 256;
        s.cnt.resize_with(ne * nb, || AtomicU32::new(0));
        s.ready.resize_with(ne * nb, || AtomicU32::new(0));
        for c in s.cnt[..ne * nb].iter().chain(&s.ready[..ne * nb]) {
            c.store(0, Relaxed);
        }
        for n in &s.next {
            n.0.store(0, Relaxed);
        }
        // gate / up units of 4 tile columns, then down units of 8 (128 outputs): claimed (owner first, see below)
        let cols = inter / 16;
        let T16Sched { tw, tper, pipe, dsplit } = self.t16_sched;
        let th = self.pool.threads();
        let tail = if tper == 0 { 0 } else { ((tper * th * tw).div_ceil(ne).div_ceil(4) * 4).clamp(4, cols) };
        let (big, nbig) = ((cols - tail) / 4, ne * (cols - tail) / 4);
        let ndn = dim / 128;
        s.claim.resize_with(nbig + ndn, || AtomicBool::new(false));
        for c in &s.claim[..nbig + ndn] {
            c.store(false, Relaxed);
        }
        let claim = &s.claim;
        // LUMA_LANE: the lane's blocks (the last expert's lb0..nb, and with LUMA_LANE_SPAN2 optionally the
        // second-to-last expert's lb0_2..nb) are GPU0's: their gate / up units claimed here (their tail units are
        // filtered below); `lane_fin[16 * slot + k]` is taken by the thread that finishes block b0 + k
        let (el, lb0) = (ne.saturating_sub(1), lane.map_or(nb, |l| l.b0.min(nb)));
        let (el2, lb0_2) = (el.saturating_sub(1), lane.filter(|_| ne >= 2).map_or(nb, |l| l.b0_2.min(nb)));
        // the lane's blocks are left out here unless LUMA_LANE_CHECK computes them on both sides
        let skip = lane.filter(|l| !l.check);
        if skip.is_some() {
            for i in el * big..(el + 1) * big {
                if 4 * (i % big) / 16 >= lb0 {
                    claim[i].store(true, Relaxed);
                }
            }
            if lb0_2 < nb {
                for i in el2 * big..(el2 + 1) * big {
                    if 4 * (i % big) / 16 >= lb0_2 {
                        claim[i].store(true, Relaxed);
                    }
                }
            }
        }
        let lane_fin: [AtomicBool; 32] = std::array::from_fn(|_| AtomicBool::new(false));
        // T16Sched::dsplit (one-token calls): (down unit, expert) items (not with LUMA_LANE, below)
        let lane_dsplit = skip.is_some() && lane_dsplit_on();
        let split = dsplit && single && skip.is_none();
        if split {
            if !keep || s.dslot.len() < ndn * ne {
                s.dslot.resize(ndn * ne, [0f32; 128]);
            }
            s.dclaim.resize_with(ndn * ne, || AtomicBool::new(false));
            s.ddone.resize_with(ndn, || AtomicU32::new(0));
            for c in &s.dclaim[..ndn * ne] {
                c.store(false, Relaxed);
            }
            for c in &s.ddone[..ndn] {
                c.store(0, Relaxed);
            }
        }
        // LUMA_LANE: the lane's expert has its own down pass after the others. With LUMA_LANE_DSPLIT (default on),
        // Pass 1 uses fine (unit, expert) items and Pass 2 splits the lane expert into 64-output half-units (80 items
        // instead of 40) with zero ddone spin, summing dslot in strict 0..ne order once a unit's last expert finishes.
        if lane_dsplit {
            if !keep || s.dslot.len() < ndn * ne {
                s.dslot.resize(ndn * ne, [0f32; 128]);
            }
            let nc = ndn * ne + 2 * ndn;
            if s.dclaim.len() < nc {
                s.dclaim.resize_with(nc, || AtomicBool::new(false));
            }
            if s.ddone.len() < 2 * ndn {
                s.ddone.resize_with(2 * ndn, || AtomicU32::new(0));
            }
            for c in &s.dclaim[..nc] {
                c.store(false, Relaxed);
            }
            for c in &s.ddone[..2 * ndn] {
                c.store(0, Relaxed);
            }
        } else if skip.is_some() {
            if s.dclaim.len() < ndn {
                s.dclaim.resize_with(ndn, || AtomicBool::new(false));
            }
            if s.ddone.len() < ndn {
                s.ddone.resize_with(ndn, || AtomicU32::new(0));
            }
            for c in &s.dclaim[..ndn] {
                c.store(false, Relaxed);
            }
            for c in &s.ddone[..ndn] {
                c.store(0, Relaxed);
            }
        }
        let (dclaim, ddone) = (&s.dclaim, &s.ddone);
        struct P<T>(*mut T);
        unsafe impl<T> Sync for P<T> {}
        unsafe impl<T> Send for P<T> {}
        let (ag, au, ad) = (P(s.ag.as_mut_ptr()), P(s.au.as_mut_ptr()), P(s.ad.as_mut_ptr()));
        let (gb, ub, hb) = (P(s.g.as_mut_ptr()), P(s.u.as_mut_ptr()), P(s.h.as_mut_ptr()));
        let outp = P(out.as_mut_ptr());
        let dslot = P(s.dslot.as_mut_ptr());
        let (cnt, ready, next) = (&s.cnt, &s.ready, &s.next);
        let groups = dim / 256;
        // gate / up units: 4 tile columns (64 outputs), then (T16Sched) each expert's last columns in units of `tw`, about
        // `tper` per worker: workers finish within one unit of each other
        let ntail = tail / tw;
        // LUMA_COLD_LAST (default on): experts with resident tails are read from the GGUF mapping (handoff.rs);
        // their gate / up units and their share of each down unit come after every other expert's, so the pool works on
        // RAM-resident experts while their pages arrive. Each down unit still adds the experts' outputs in `ex` order
        // (same sums). `order`: hot experts, then cold ones, each in `ex` order.
        let cold: Vec<bool> = ex.iter().map(|e| e.tails.iter().any(|t| !t.is_empty())).collect();
        let any_cold = cold_last() && cold.iter().any(|&c| c);
        let order: Vec<usize> = (0..ne).filter(|&e| !any_cold || !cold[e]).chain((0..ne).filter(|&e| any_cold && cold[e])).collect();
        let prof = t16_prof::on();
        let t_call = std::time::Instant::now();
        let ends: Vec<AtomicUsize> = if prof { (0..th).map(|_| AtomicUsize::new(0)).collect() } else { vec![] };
        // a 256-output block of expert e whose raw gate / up outputs are in gb / ub (all its tokens): the output
        // Hadamard and svh, SwiGLU (h rounded to bf16) and the down's input for the block, then ready (any thread: the
        // pool's workers, or for LUMA_LANE's blocks also the caller)
        let finish = |e: usize, b: usize| unsafe {
            use super::t16k::post_block;
            // the wrappers captured (Sync), not their raw pointer fields
            let (ad, gb, ub, hb, ha_raw) = (&ad, &gb, &ub, &hb, &ha_raw);
            // LUMA_LANE_CHECK: the CPU's own raw outputs of a lane block against GPU0's, bit for bit (one token)
            if let Some(l) = lane.filter(|l| l.check && ((e == el && b >= lb0) || (lb0_2 < nb && e == el2 && b >= lb0_2))) {
                while (*l.flag).load(Acquire) < l.seq {
                    std::hint::spin_loop();
                }
                let (slot, b0_s) = if e == el && b >= lb0 { (0usize, lb0) } else { (1usize, lb0_2) };
                let (nblk, k, si) = (nb - b0_s, b - b0_s, e * MAX_TOKENS);
                let src = std::slice::from_raw_parts(l.out.add(slot * 2 * 256 * nb), 2 * 256 * nblk);
                let (g, u) = (&*gb.0.add(si), &*ub.0.add(si));
                let bad = (0..256).filter(|&r| g[256 * b + r].to_bits() != src[256 * k + r].to_bits()).count()
                    + (0..256).filter(|&r| u[256 * b + r].to_bits() != src[256 * (nblk + k) + r].to_bits()).count();
                lane_check::ACC[0].fetch_add(512, Relaxed);
                lane_check::ACC[1].fetch_add(bad as u64, Relaxed);
            }
            for (j, &_tok) in toks[e].iter().enumerate() {
                let si = e * MAX_TOKENS + j;
                let (g, u, h) = (&mut *gb.0.add(si), &mut *ub.0.add(si), &mut *hb.0.add(si));
                if let Some(k2) = crate::t16::k2(ex[e].gu) {
                    let (svg, svu) = (ex[e].scales(0, k2, dim, inter).1, ex[e].scales(1, k2, dim, inter).1);
                    for o in [256 * b, 256 * b + 128] {
                        post_block(&mut g[o..], svg, o);
                        post_block(&mut u[o..], svu, o);
                    }
                }
                let wt = tok_w[e][j];
                match crate::t16::k2(ex[e].dn) {
                    Some(k2d) => {
                        for r in 256 * b..256 * b + 256 {
                            h[r] = crate::numerics::round_bf16(swiglu(g[r], u[r], wt));
                        }
                        t16_prep(ex[e].dn, &h[256 * b..], ex[e].scales(2, k2d, inter, dim).0, b, &mut *ad.0.add(si), toks[e].len());
                    }
                    None => {
                        for r in 256 * b..256 * b + 256 {
                            h[r] = swiglu(g[r], u[r], wt);
                        }
                        ha_raw[e].0.quantize_block(j, b, &h[256 * b..256 * b + 256]);
                    }
                }
            }
            ready[e * nb + b].store(1, Release);
        };
        // LUMA_LANE: once GPU0's lane is done, every lane block no thread has taken yet, starting at `(first_slot, from)`:
        // GPU0's raw outputs copied into gb / ub, then finished (threads that get here at once finish different blocks)
        let lane_help = |first_slot: usize, from: usize| unsafe {
            let Some(l) = skip else { return };
            let (gb, ub) = (&gb, &ub);
            if (*l.flag).load(Acquire) < l.seq {
                return;
            }
            let slots: [(usize, usize, usize); 2] = if first_slot == 1 {
                [(1, el2, lb0_2), (0, el, lb0)]
            } else {
                [(0, el, lb0), (1, el2, lb0_2)]
            };
            for (idx, (slot, es, b0_s)) in slots.into_iter().enumerate() {
                if b0_s >= nb {
                    continue;
                }
                let (nblk, si) = (nb - b0_s, es * MAX_TOKENS);
                let src = std::slice::from_raw_parts(l.out.add(slot * 2 * 256 * nb), 2 * 256 * nblk);
                let start = if idx == 0 { from } else { 0 };
                for i in 0..nblk {
                    let k = (start + i) % nblk;
                    if !lane_fin[16 * slot + k].swap(true, AcqRel) {
                        let b = b0_s + k;
                        (&mut *gb.0.add(si))[256 * b..256 * b + 256].copy_from_slice(&src[256 * k..256 * (k + 1)]);
                        (&mut *ub.0.add(si))[256 * b..256 * b + 256].copy_from_slice(&src[256 * (nblk + k)..256 * (nblk + k + 1)]);
                        finish(es, b);
                    }
                }
            }
        };
        let prep_opt = super::m1k::prep_opt();
        let units_shared: Vec<(usize, usize)> = toks.iter().enumerate().flat_map(|(e, tk)| (0..tk.len()).map(move |j| (e, j))).collect();
        let work = |c: &Ctx| unsafe {
            use super::t16k::{Act, post_block};
            let (ag, au, ad, gb, ub, outp, dslot) = (&ag, &au, &ad, &gb, &ub, &outp, &dslot);
            let (xa_raw, xa_p, ha_p) = (&xa_raw, &xa_p, &ha_p);
            // LUMA_T16_PROF: ns per phase on this worker (t16_prof)
            let mut ph = [0u64; 8];
            let mut last = if prof { std::time::Instant::now() } else { t_call };
            if prof {
                ph[0] = (last - t_call).as_nanos() as u64;
            }
            let mut lap = |k: usize| {
                if prof {
                    let n = std::time::Instant::now();
                    ph[k] += (n - last).as_nanos() as u64;
                    last = n;
                }
            };
            // 1. x for gate and up: T16 roles' pair words per (expert, token, group), then codebook roles' QAct blocks
            let units = &units_shared;
            let (n16, xb) = (units.len() * groups, if xq { t * (dim / QK) } else { 0 });
            let run_prep_item = |i: usize| {
                if i >= n16 {
                    let b = i - n16;
                    let Rows::F32(x) = x else { panic!("bf16 inputs for codebook experts") };
                    xa_raw.0.quantize_block(b / (dim / QK), b % (dim / QK), &x[b * QK..(b + 1) * QK]);
                    return;
                }
                let ((e, j), gr) = (units[i / groups], i % groups);
                // LUMA_LANE: an expert whose gate / up are all the lane's needs no input here
                if skip.is_some() && ((e == el && lb0 == 0) || (lb0_2 < nb && e == el2 && lb0_2 == 0)) {
                    return;
                }
                let Some(k2) = crate::t16::k2(ex[e].gu) else { return };
                let at = toks[e][j] * dim + 256 * gr;
                let mut wide = [0f32; 256];
                let xg = match x {
                    Rows::F32(x) => &x[at..at + 256],
                    Rows::Bf16(x) => {
                        wide.iter_mut().zip(&x[at..at + 256]).for_each(|(w, &v)| *w = f32::from_bits((v as u32) << 16));
                        &wide
                    }
                };
                let si = e * MAX_TOKENS + j;
                let nt_e = toks[e].len();
                t16_prep(ex[e].gu, xg, ex[e].scales(0, k2, dim, inter).0, gr, &mut *ag.0.add(si), nt_e);
                t16_prep(ex[e].gu, xg, ex[e].scales(1, k2, dim, inter).0, gr, &mut *au.0.add(si), nt_e);
            };
            if prep_opt {
                for i in (c.id..n16 + xb).step_by(c.n) {
                    run_prep_item(i);
                }
            } else {
                loop {
                    let i = next[0].0.fetch_add(1, Relaxed);
                    if i >= n16 + xb {
                        break;
                    }
                    run_prep_item(i);
                }
            }
            lap(1);
            c.barrier();
            lap(2);
            // 2. gate / up: units 0..nbig of 4 tile columns, then ne * tail of `tw` (column c0 .. c0 + wc). A worker first
            // takes the units it owns (owner_gu: the ones it prefetched, in its L2 / its CCD's L3), then any unclaimed
            // ones from its share on, then tail units in order; all of that for the hot experts first, then
            // for the cold ones (`order`; the same sequence when there are none)
            let take = |i: usize| !claim[i].load(Relaxed) && !claim[i].swap(true, Relaxed);
            let cold = &cold;
            // the experts this worker's prefetches loaded whole (t16_mix: its cached units); taken, so the
            // early pass below (and the prefetch after this call) start the next forward's state
            let have = std::mem::take(&mut *pf[c.id].lock().unwrap()).have;
            let mut cached_arr = [false; 16];
            let cached_vec: Vec<bool>;
            let cached: &[bool] = if ne <= 16 {
                for (e, xe) in ex.iter().enumerate() {
                    cached_arr[e] = have.contains(&(xe.gate.as_ptr() as usize));
                }
                &cached_arr[..ne]
            } else {
                cached_vec = ex.iter().map(|e| have.contains(&(e.gate.as_ptr() as usize))).collect();
                &cached_vec
            };
            // lookahead accounting: this worker's share of the picked experts it loaded whole
            {
                let (upe, dpe) = pf_units(dim, inter, true);
                let used: u64 = ex
                    .iter()
                    .zip(cached)
                    .filter(|&(_, &hit)| hit)
                    .map(|(e, _)| owned_ranges([e.gate, e.up, e.down], (is16(e.gu), is16(e.dn)), upe, dpe, dim, inter, c.id, c.n).map(|r| r.len() as u64).sum::<u64>())
                    .sum();
                pf_stats::ACC[1].fetch_add(used, Relaxed);
            }
            let mix = mix && cached.iter().any(|&h| h);
            let pass = |hot: bool| {
                let lim = if hot || any_cold { nbig } else { 0 };
                let keep = move |i: &usize| !any_cold || cold[*i / big] != hot;
                let mut own: Vec<usize> = (0..lim).filter(|&i| owner_gu(ex[i / big].gate.as_ptr(), i % big, c.n) == c.id).filter(keep).collect();
                if mix {
                    let (u, k): (Vec<usize>, Vec<usize>) = own.iter().partition(|&&i| !cached[i / big]);
                    own.clear();
                    let (mut u, mut k) = (u.into_iter(), k.into_iter());
                    loop {
                        match (u.next(), k.next()) {
                            (None, None) => break,
                            (a, b) => own.extend(a.into_iter().chain(b)),
                        }
                    }
                }
                let rest = (0..lim).map(move |k| (k + c.id * nbig / c.n) % nbig).filter(keep);
                own.into_iter().chain(rest)
            };
            let tails = std::iter::from_fn(|| {
                let j = next[1].0.fetch_add(1, Relaxed);
                (j < ne * ntail).then(|| nbig + order[j / ntail] * ntail + j % ntail)
            });
            // LUMA_LANE: the lane's tail units are GPU0's too
            let lane_tail = |i: &usize| {
                if skip.is_none() {
                    return true;
                }
                let e = (*i - nbig) / ntail;
                let b = (cols - tail + tw * ((*i - nbig) % ntail)) / 16;
                if e == el && b >= lb0 {
                    return false;
                }
                if lb0_2 < nb && e == el2 && b >= lb0_2 {
                    return false;
                }
                true
            };
            for i in pass(true).chain(pass(false)).filter(|&i| take(i)).chain(tails.filter(lane_tail)) {
                let (e, c0, wc) = if i < nbig { (i / big, 4 * (i % big), 4) } else { ((i - nbig) / ntail, cols - tail + tw * ((i - nbig) % ntail), tw) };
                let tk = &toks[e];
                if tk.is_empty() {
                    continue;
                }
                let nt = tk.len();
                let si = |j: usize| e * MAX_TOKENS + j.min(nt - 1);
                match crate::t16::k2(ex[e].gu) {
                    Some(k2) => {
                        // all of the expert's tokens per call: each tile decoded once per up to 8 tokens
                        for (acts, outs, mat) in [(ag, gb, ex[e].gate), (au, ub, ex[e].up)] {
                            let a: [&Act; MAX_TOKENS] = std::array::from_fn(|j| &*acts.0.add(si(j)));
                            let mut o: [&mut [f32]; MAX_TOKENS] =
                                std::array::from_fn(|j| if j < nt { &mut (&mut *outs.0.add(si(j)))[16 * c0..] } else { Default::default() });
                            t16_gemv(ex[e].gu, mat, k2, dim, inter, &a[..nt], c0, c0 + wc, &mut o[..nt], 0, groups);
                        }
                    }
                    None => {
                        // codebook gate / up: rows 16 c0 .. 16 (c0 + wc) for the expert's tokens
                        let (rb, nr) = (ex[e].gu.row_bytes(dim), 16 * wc);
                        let mut tmp = [0f32; MAX_TOKENS * 64];
                        for (outs, mat) in [(gb, ex[e].gate), (ub, ex[e].up)] {
                            dot_rows_sel(ex[e].gu, &mat[16 * c0 * rb..(16 * c0 + nr) * rb], dim, &*xa_p.0, tk, &mut tmp, nr);
                            for j in 0..nt {
                                (&mut *outs.0.add(si(j)))[16 * c0..16 * c0 + nr].copy_from_slice(&tmp[j * nr..(j + 1) * nr]);
                            }
                        }
                    }
                }
                lap(3);
                // the worker completing a 256-output block's 16 columns finishes it
                let b = c0 / 16;
                if cnt[e * nb + b].fetch_add(wc as u32, AcqRel) == 16 - wc as u32 {
                    finish(e, b);
                    lap(4);
                }
            }
            if !pipe {
                c.barrier();
                lap(5);
            }
            // 3. down, 128 outputs per unit. With T16Sched::pipe there is no barrier before it: a unit takes each expert's
            // input groups (h blocks) in order as they become ready, so it overlaps the end of gate / up; every gate / up
            // unit is claimed before any down unit, so a down unit only waits on blocks in progress
            // (owned units first, as gate / up)
            // LUMA_LANE: block b of a lane expert: ready once some thread finished it (lane_help, which
            // this worker joins once GPU0's outputs are in)
            let lane_ready = |slot: usize, es: usize, b0_s: usize, b: usize| -> bool {
                if ready[es * nb + b].load(Acquire) == 1 {
                    return true;
                }
                lane_help(slot, b - b0_s);
                ready[es * nb + b].load(Acquire) == 1
            };
            let rdy = |e: usize, b: usize| {
                if skip.is_some() && e == el && b >= lb0 {
                    lane_ready(0, el, lb0, b)
                } else if skip.is_some() && lb0_2 < nb && e == el2 && b >= lb0_2 {
                    lane_ready(1, el2, lb0_2, b)
                } else {
                    ready[e * nb + b].load(Acquire) == 1
                }
            };
            let mut ys = [[0f32; 128]; MAX_TOKENS];
            // with cold experts: each expert's rows in its own slot, the experts taken in `order` (cold
            // last), then all added in `ex` order: the values and sums of adding each expert's rows as it is done
            let mut ybuf: Vec<[[f32; 128]; MAX_TOKENS]> = if any_cold { vec![[[0f32; 128]; MAX_TOKENS]; ne] } else { vec![] };
            let add = |e: usize, i: usize, y: &[[f32; 128]; MAX_TOKENS]| {
                for (j, &tok) in toks[e].iter().enumerate() {
                    for (r, v) in y[j].iter().enumerate() {
                        *outp.0.add(tok * dim + 128 * i + r) += v;
                    }
                }
            };
            // expert e's rows 128 i .. 128 i + 128 for its tokens into ys (post_block applied); `lap` times the phases
            let down_one = |e: usize, i: usize, ys: &mut [[f32; 128]; MAX_TOKENS], lap: &mut dyn FnMut(usize)| {
                let nt = toks[e].len();
                let Some(k2d) = crate::t16::k2(ex[e].dn) else {
                    // codebook down: all of h's blocks, then rows 128 i .. 128 i + 128 for the expert's tokens
                    (0..nb).for_each(|b| while !rdy(e, b) { std::hint::spin_loop() });
                    let rb = ex[e].dn.row_bytes(inter);
                    let all: [usize; MAX_TOKENS] = std::array::from_fn(|j| j);
                    let ysf = std::slice::from_raw_parts_mut(ys.as_mut_ptr() as *mut f32, MAX_TOKENS * 128);
                    dot_rows_sel(ex[e].dn, &ex[e].down[128 * i * rb..(128 * i + 128) * rb], inter, &*ha_p.0.add(e), &all[..nt], ysf, 128);
                    return;
                };
                let svd = ex[e].scales(2, k2d, inter, dim).1;
                let a: [&Act; MAX_TOKENS] = std::array::from_fn(|j| &*ad.0.add(e * MAX_TOKENS + j.min(nt - 1)));
                {
                    let mut o: [&mut [f32]; MAX_TOKENS] = std::array::from_fn(|_| Default::default());
                    for (oj, y) in o.iter_mut().zip(ys.iter_mut()).take(nt) {
                        *oj = &mut y[..];
                    }
                    let mut g0 = 0;
                    while g0 < nb {
                        while !rdy(e, g0) {
                            std::hint::spin_loop();
                        }
                        let mut g1 = g0 + 1;
                        while g1 < nb && rdy(e, g1) {
                            g1 += 1;
                        }
                        lap(5);
                        t16_gemv(ex[e].dn, ex[e].down, k2d, inter, dim, &a[..nt], 8 * i, 8 * i + 8, &mut o[..nt], g0, g1);
                        lap(6);
                        g0 = g1;
                    }
                }
                for y in ys.iter_mut().take(nt) {
                    post_block(y, svd, 128 * i);
                }
            };
            if split {
                // T16Sched::dsplit: (unit, expert) items, this worker's units first (their experts in `order`),
                // then any, hot experts first, from its share of the units on; the worker completing a unit's last live
                // expert adds the unit's outputs in `ex` order (each expert's rows as the whole-unit path adds them)
                let nlive = toks.iter().filter(|tk| !tk.is_empty()).count() as u32;
                let dtake = |i: usize, e: usize| !dclaim[i * ne + e].load(Relaxed) && !dclaim[i * ne + e].swap(true, Relaxed);
                let own = (0..ndn).filter(|&i| owner_dn(i, c.n) == c.id).flat_map(|i| order.iter().map(move |&e| (i, e)));
                let rest = (0..ndn * ne).map(|k| ((k % ndn + c.id * ndn / c.n) % ndn, order[k / ndn]));
                for (i, e) in own.chain(rest).filter(|&(i, e)| dtake(i, e)) {
                    if toks[e].is_empty() {
                        continue;
                    }
                    down_one(e, i, &mut ys, &mut lap);
                    *dslot.0.add(i * ne + e) = ys[0];
                    if ddone[i].fetch_add(1, AcqRel) + 1 == nlive {
                        for (e2, tk) in toks.iter().enumerate() {
                            if let Some(&tok) = tk.first() {
                                for (r, v) in (*dslot.0.add(i * ne + e2)).iter().enumerate() {
                                    *outp.0.add(tok * dim + 128 * i + r) += v;
                                }
                            }
                        }
                    }
                    lap(7);
                }
            } else if lane_dsplit {
                // CPU-2 (LUMA_LANE_DSPLIT): Pass 1 takes (unit, expert) items for all non-lane experts; Pass 2 takes
                // 64-output half-units (4 tile cols) of the lane expert `el`. Whichever worker completes a unit's last
                // live expert sums dslot[i * ne + 0..ne] in strict `ex` order — zero ddone spin, 2x finer tail.
                let nlive = toks.iter().filter(|tk| !tk.is_empty()).count() as u32;
                let finish_unit = |i: usize| {
                    if ddone[i].fetch_add(1, AcqRel) + 1 == nlive {
                        for (e2, tk) in toks.iter().enumerate() {
                            if let Some(&tok) = tk.first() {
                                for (r, v) in (*dslot.0.add(i * ne + e2)).iter().enumerate() {
                                    *outp.0.add(tok * dim + 128 * i + r) += v;
                                }
                            }
                        }
                    }
                };
                let dtake = |idx: usize| !dclaim[idx].load(Relaxed) && !dclaim[idx].swap(true, Relaxed);
                let own_u = (0..ndn).filter(|&i| owner_dn(i, c.n) == c.id);
                let rest_u = (0..ndn).map(|k| (k + c.id * ndn / c.n) % ndn);
                // Pass 1: all pure-CPU (non-lane) experts
                let is_lane_e = |e: usize| e == el || (lb0_2 < nb && e == el2);
                let p1_own = own_u.clone().flat_map(|i| order.iter().copied().filter(move |&e| !is_lane_e(e)).map(move |e| (i, e)));
                let p1_rest = (0..ndn * ne).filter_map(|k| {
                    let e = order[k / ndn];
                    (!is_lane_e(e)).then_some(((k % ndn + c.id * ndn / c.n) % ndn, e))
                });
                for (i, e) in p1_own.chain(p1_rest).filter(|&(i, e)| dtake(i * ne + e)) {
                    if toks[e].is_empty() {
                        continue;
                    }
                    down_one(e, i, &mut ys, &mut lap);
                    *dslot.0.add(i * ne + e) = ys[0];
                    finish_unit(i);
                    lap(7);
                }
                // Pass 2a (LUMA_LANE_SPAN2): second lane expert `el2` once pure-CPU experts are done
                if lb0_2 < nb && !toks[el2].is_empty() {
                    for i in own_u.clone().chain(rest_u.clone()).filter(|&i| dtake(i * ne + el2)) {
                        down_one(el2, i, &mut ys, &mut lap);
                        *dslot.0.add(i * ne + el2) = ys[0];
                        finish_unit(i);
                        lap(7);
                    }
                }
                // Pass 2b: lane expert `el` in 64-output half-units (or whole unit for non-T16 down)
                if !toks[el].is_empty() {
                    if let Some(k2d) = crate::t16::k2(ex[el].dn) {
                        let svd = ex[el].scales(2, k2d, inter, dim).1;
                        let a_el = &*ad.0.add(el * MAX_TOKENS);
                        let p2_own = own_u.flat_map(|i| [(i, 0usize), (i, 1)]);
                        let p2_rest = rest_u.flat_map(|i| [(i, 0usize), (i, 1)]);
                        for (i, h) in p2_own.chain(p2_rest).filter(|&(i, h)| dtake(ndn * ne + 2 * i + h)) {
                            let dst: &mut [f32] = std::slice::from_raw_parts_mut((dslot.0.add(i * ne + el) as *mut f32).add(64 * h), 64);
                            let mut g0 = 0;
                            while g0 < nb {
                                while !rdy(el, g0) {
                                    std::hint::spin_loop();
                                }
                                let mut g1 = g0 + 1;
                                while g1 < nb && rdy(el, g1) {
                                    g1 += 1;
                                }
                                lap(5);
                                t16_gemv(ex[el].dn, ex[el].down, k2d, inter, dim, &[a_el], 8 * i + 4 * h, 8 * i + 4 * h + 4, &mut [dst], g0, g1);
                                lap(6);
                                g0 = g1;
                            }
                            if ddone[ndn + i].fetch_add(1, AcqRel) == 1 {
                                post_block(&mut *dslot.0.add(i * ne + el), svd, 128 * i);
                                finish_unit(i);
                            }
                            lap(7);
                        }
                    } else {
                        for i in own_u.chain(rest_u).filter(|&i| dtake(i * ne + el)) {
                            down_one(el, i, &mut ys, &mut lap);
                            *dslot.0.add(i * ne + el) = ys[0];
                            finish_unit(i);
                            lap(7);
                        }
                    }
                }
            } else {
                let own = (0..ndn).filter(|&i| owner_dn(i, c.n) == c.id);
                let rest = (0..ndn).map(|k| (k + c.id * ndn / c.n) % ndn);
                // LUMA_LANE: the lane's expert (the last in `ex` order) left to a second pass over the units, after
                // every other expert's rows, so GPU0's lane has the whole first pass; each unit still adds its experts
                // in `ex` order (the lane's once the unit's first pass is done)
                let lane_e = skip.map(|_| el);
                for i in own.clone().chain(rest.clone()).filter(|&i| take(nbig + i)) {
                    for &e in &order {
                        if toks[e].is_empty() || lane_e == Some(e) {
                            continue;
                        }
                        let ys = if any_cold { &mut ybuf[e] } else { &mut ys };
                        down_one(e, i, ys, &mut lap);
                        if !any_cold {
                            add(e, i, ys);
                        }
                        lap(7);
                    }
                    if any_cold {
                        for (e, y) in ybuf.iter().enumerate() {
                            if lane_e != Some(e) {
                                add(e, i, y);
                            }
                        }
                        lap(7);
                    }
                    if lane_e.is_some() {
                        ddone[i].store(1, Release);
                    }
                }
                if let Some(e) = lane_e {
                    for i in own.chain(rest).filter(|&i| !dclaim[i].load(Relaxed) && !dclaim[i].swap(true, Relaxed)) {
                        down_one(e, i, &mut ys, &mut lap);
                        while ddone[i].load(Acquire) == 0 {
                            std::hint::spin_loop();
                        }
                        add(e, i, &ys);
                        lap(7);
                    }
                }
            }
            if prof {
                for (k, v) in ph.iter().enumerate() {
                    t16_prof::ACC[k].fetch_add(*v, Relaxed);
                }
                ends[c.id].store((last - t_call).as_nanos() as usize, Relaxed);
            }
            // LUMA_PF_EARLY: every unit is claimed and this worker's are done; until the last worker is
            // through, load this worker's share of the next layer's predicted experts (the window prefetch resumes there)
            if let Some(f) = early {
                if fin.fetch_add(1, AcqRel) + 1 < c.n {
                    let p = loop {
                        if let Some(p) = plan.get() {
                            break Some(p);
                        }
                        if fin.load(Acquire) >= c.n {
                            break None;
                        }
                        if let Some(p) = f() {
                            break Some(plan.get_or_init(|| p));
                        }
                        std::hint::spin_loop();
                    };
                    if let Some((pe, pk, pc)) = p {
                        let mut st = pf[c.id].lock().unwrap();
                        let (_, now) = pf_load(pe, pk, *pc, dim, inter, c.id, c.n, &mut st, &|| fin.load(Relaxed) >= c.n);
                        pf_stats::ACC[2].fetch_add(now, Relaxed);
                    }
                }
            }
        };
        // LUMA_LANE: the calling thread, idle while the pool works, finishes the lane's blocks as soon as GPU0's outputs
        // are in (the workers' down needs every one of them; any worker already waiting joins in)
        self.pool.run_beside(&work, || unsafe {
            if let Some(l) = skip {
                while (*l.flag).load(Acquire) < l.seq {
                    std::hint::spin_loop();
                }
                lane_help(if lb0_2 < nb { 1 } else { 0 }, 0);
            }
        });
        if prof {
            let wall = t_call.elapsed().as_nanos() as u64;
            let imb: u64 = ends.iter().map(|e| wall.saturating_sub(e.load(Relaxed) as u64)).sum();
            t16_prof::ACC[8].fetch_add(imb, Relaxed);
            t16_prof::ACC[9].fetch_add(wall, Relaxed);
            t16_prof::ACC[10].fetch_add(1, Relaxed);
        }
    }
}

impl Job<'_> {
    /// claim unit i; workers take their own units (owner_gu / owner_dn: what they prefetched) first, then
    /// any still unclaimed, starting at their share
    fn take(&self, i: usize) -> bool {
        !self.claim[i].load(Relaxed) && !self.claim[i].swap(true, Relaxed)
    }

    fn work(&self, c: &Ctx) {
        let (dim, inter) = (self.dim, self.inter);
        let upe = inter / RU; // units per expert
        let ne = self.ex.len();
        let mut g = [0f32; MAX_TOKENS * RU];
        let mut u = [0f32; MAX_TOKENS * RU];
        // x quantized in parallel, block i by worker i % n
        let xb = dim / QK;
        for i in (c.id..self.t * xb).step_by(c.n) {
            unsafe {
                self.xa_raw
                    .quantize_block(i / xb, i % xb, &self.x[i * QK..(i + 1) * QK])
            };
        }
        c.barrier();
        let xa = unsafe { &*self.xa };
        let ngu = ne * upe;
        let own = (0..ngu).filter(|&i| owner_gu(self.ex[i / upe].gate.as_ptr(), i % upe, c.n) == c.id);
        for i in own.chain((0..ngu).map(|k| (k + c.id * ngu / c.n) % ngu)).filter(|&i| self.take(i)) {
            let (e, r0) = (i / upe, i % upe * RU);
            let (ex, tk) = (&self.ex[e], &self.toks[e]);
            if tk.is_empty() {
                continue;
            }
            let rb = ex.gu.row_bytes(dim);
            let rows = r0 * rb..(r0 + RU) * rb;
            dot_rows_sel(ex.gu, &ex.gate[rows.clone()], dim, xa, tk, &mut g, RU);
            dot_rows_sel(ex.gu, &ex.up[rows], dim, xa, tk, &mut u, RU);
            let h = self.h[e].0;
            for (j, &tok) in tk.iter().enumerate() {
                let wt = self.w[e * self.t + tok];
                for k in 0..RU {
                    unsafe { *h.add(j * inter + r0 + k) = swiglu(g[j * RU + k], u[j * RU + k], wt) };
                }
            }
            let b = r0 / QK;
            let (bn, nbk) = ((inter - b * QK).min(QK), inter.div_ceil(QK));
            if self.cnt[e * nbk + b].fetch_add(1, AcqRel) as usize == bn / RU - 1 {
                for j in 0..tk.len() {
                    unsafe {
                        let hb = std::slice::from_raw_parts(h.add(j * inter + b * QK), bn);
                        self.ha_raw[e].quantize_block(j, b, hb);
                    }
                }
                // LUMA_POOL_DEP: one past the block's unit count once the block is quantized (no unit adds to it after
                // its last one)
                if self.dep {
                    self.cnt[e * nbk + b].store((bn / RU + 1) as u32, Release);
                }
            }
        }
        // LUMA_POOL_DEP: no barrier. This worker's loop above went through every gate / up unit, so each is claimed and
        // its worker finishes it without waiting on anything: a down unit only waits on blocks in progress
        if !self.dep {
            c.barrier();
        }
        let ha = unsafe { std::slice::from_raw_parts(self.ha, ne) };
        let nd = dim / RD;
        let nbk = inter.div_ceil(QK);
        let all: [usize; MAX_TOKENS] = std::array::from_fn(|j| j);
        let y = &mut g;
        // LUMA_POOL_DEP: block b of an expert's h is quantized once its counter is one past its unit count
        let qdone = |e: usize, b: usize| self.cnt[e * nbk + b].load(Acquire) as usize == (inter - b * QK).min(QK) / RU + 1;
        // LUMA_POOL_DEP: experts 0..known with tokens have their h quantized (seen by this worker)
        let mut known = if self.dep { 0 } else { ne };
        let own = (0..nd).filter(|&i| owner_dn(i, c.n) == c.id);
        for i in own.chain((0..nd).map(|k| (k + c.id * nd / c.n) % nd)).filter(|&i| self.take(ngu + i)) {
            let r0 = i * RD;
            let use_acc = self.overwrite && self.t <= MAX_TOKENS;
            let mut acc = [0f32; MAX_TOKENS * RD];
            if self.overwrite && !use_acc {
                for tok in 0..self.t {
                    unsafe { std::ptr::write_bytes(self.out.add(tok * dim + r0), 0, RD) };
                }
            }
            // the experts in index order: each output's sum adds them in the barrier path's order
            for (e, ex) in self.ex.iter().enumerate() {
                let tk = &self.toks[e];
                if tk.is_empty() {
                    continue;
                }
                if e >= known {
                    for b in 0..nbk {
                        while !qdone(e, b) {
                            std::hint::spin_loop();
                        }
                    }
                    known = e + 1;
                }
                let rb = ex.dn.row_bytes(inter);
                dot_rows_sel(
                    ex.dn,
                    &ex.down[r0 * rb..(r0 + RD) * rb],
                    inter,
                    &ha[e],
                    &all[..tk.len()],
                    y,
                    RD,
                );
                if use_acc {
                    for (j, &tok) in tk.iter().enumerate() {
                        for k in 0..RD {
                            acc[tok * RD + k] += y[j * RD + k];
                        }
                    }
                } else {
                    for (j, &tok) in tk.iter().enumerate() {
                        for k in 0..RD {
                            unsafe { *self.out.add(tok * dim + r0 + k) += y[j * RD + k] };
                        }
                    }
                }
            }
            if use_acc {
                for tok in 0..self.t {
                    unsafe { std::ptr::copy_nonoverlapping(acc.as_ptr().add(tok * RD), self.out.add(tok * dim + r0), RD) };
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::pool::Pool;
    use super::super::qdot::tests::{Rng, rand_rows};
    use super::*;
    use crate::formats::dequant_row;
    use std::time::Duration;

    fn f32_matvec(ty: GType, rows: &[u8], cols: usize, x: &[f32]) -> Vec<f32> {
        let mut w = vec![0f32; cols];
        rows.chunks_exact(ty.row_bytes(cols))
            .map(|r| {
                dequant_row(ty, r, &mut w);
                w.iter().zip(x).map(|(&a, &b)| a as f64 * b as f64).sum::<f64>() as f32
            })
            .collect()
    }

    fn f32_expert(e: &ExpertW, dim: usize, x: &[f32], w: f32) -> Vec<f32> {
        let g = f32_matvec(e.gu, e.gate, dim, x);
        let u = f32_matvec(e.gu, e.up, dim, x);
        let h: Vec<f32> = g.iter().zip(&u).map(|(&g, &u)| swiglu(g, u, w)).collect();
        f32_matvec(e.dn, e.down, e.inter(dim), &h)
    }

    fn rel(a: &[f32], b: &[f32]) -> f64 {
        let num: f64 = a.iter().zip(b).map(|(&x, &y)| ((x - y) as f64).powi(2)).sum();
        let den: f64 = b.iter().map(|&y| (y as f64).powi(2)).sum();
        (num / den).sqrt()
    }

    struct Ex {
        gu: GType,
        dn: GType,
        gate: Vec<u8>,
        up: Vec<u8>,
        down: Vec<u8>,
    }
    impl Ex {
        fn w(&self) -> ExpertW<'_> {
            ExpertW {
                gu: self.gu,
                gate: &self.gate,
                up: &self.up,
                dn: self.dn,
                down: &self.down,
                tails: NO_TAILS,
            }
        }
    }

    // reduced inter keeps the f32 reference quick; dim is the model's
    const DIM: usize = 5120;
    const INTER: usize = 768;

    fn experts(rng: &mut Rng) -> Vec<Ex> {
        use GType::*;
        [
            (Q2_0, Q3K),
            (Ptq1_0, Q2_0),
            (Q3K, Ptq1_0),
            (Q2_0, Q2_0),
            (Ptq1_0, Ptq1_0),
            (Q8_0, Q8_0),
            (Q2K, Iq3Xxs),
            (Iq3Xxs, Q2K),
        ]
        .iter()
        .map(|&(gu, dn)| Ex {
            gu,
            dn,
            gate: rand_rows(gu, INTER, DIM, rng),
            up: rand_rows(gu, INTER, DIM, rng),
            down: rand_rows(dn, DIM, INTER, rng),
        })
        .collect()
    }

    /// f32 weights, activations rounded through the same int8 quantization at both stages
    fn mirrored_expert(e: &ExpertW, dim: usize, x: &[f32], w: f32, qx: bool, qh: bool) -> Vec<f32> {
        let xq = if qx {
            QAct::new(x, 1, dim, &[e.gu]).dequant(0)
        } else {
            x.to_vec()
        };
        let g = f32_matvec(e.gu, e.gate, dim, &xq);
        let u = f32_matvec(e.gu, e.up, dim, &xq);
        let h: Vec<f32> = g.iter().zip(&u).map(|(&g, &u)| swiglu(g, u, w)).collect();
        let hq = if qh {
            QAct::new(&h, 1, h.len(), &[e.dn]).dequant(0)
        } else {
            h
        };
        f32_matvec(e.dn, e.down, e.inter(dim), &hq)
    }

    #[test]
    fn expert_vs_f32() {
        let mut rng = Rng(42);
        let exs = experts(&mut rng);
        let t = 3;
        // |gate x| ~ 1-2 with these random weights, like the model's
        let x: Vec<f32> = (0..t * DIM).map(|_| 0.3 * rng.normal()).collect();
        let w = [0.7f32, 1.3, 0.2];
        for ex in &exs {
            let e = ex.w();
            let mut out = vec![0f32; t * DIM];
            expert_forward(&e, DIM, &x, t, &w, &mut out);
            for j in 0..t {
                let xj = &x[j * DIM..(j + 1) * DIM];
                let o = &out[j * DIM..(j + 1) * DIM];
                let r = f32_expert(&e, DIM, xj, w[j]);
                let (em, ef) = (rel(o, &mirrored_expert(&e, DIM, xj, w[j], true, true)), rel(o, &r));
                if j == 0 {
                    let ex = rel(&mirrored_expert(&e, DIM, xj, w[j], true, false), &r);
                    let eh = rel(&mirrored_expert(&e, DIM, xj, w[j], false, true), &r);
                    println!(
                        "expert {:?}/{:?}: vs int8-mirrored f32 {em:.2e}, vs pure f32 {ef:.2e} (x quant alone {ex:.2e}, h quant alone {eh:.2e})",
                        e.gu, e.dn
                    );
                }
                assert!(em < 2e-3, "{:?}/{:?} token {j}: mirrored {em}", e.gu, e.dn);
                assert!(ef < 5e-2, "{:?}/{:?} token {j}: f32 {ef}", e.gu, e.dn);
            }
        }
    }

    #[test]
    fn pooled_matches_single() {
        let mut rng = Rng(5);
        let exs = experts(&mut rng);
        let ew: Vec<ExpertW> = exs.iter().map(|e| e.w()).collect();
        let mut moe = CpuMoe::new(Pool::new(&[0, 1, 2, 3, 4, 5], Duration::from_millis(1)));
        for t in [1usize, 4, 11] {
            let x: Vec<f32> = (0..t * DIM).map(|_| rng.normal()).collect();
            // sparse routing: some tokens skip some experts
            let w: Vec<f32> = (0..ew.len() * t)
                .map(|i| if i % 3 == 1 { 0.0 } else { 0.1 + rng.f32() })
                .collect();
            let mut want = vec![0.5f32; t * DIM];
            for (e, ex) in ew.iter().enumerate() {
                for j in 0..t {
                    let wt = w[e * t + j];
                    if wt != 0.0 {
                        expert_forward(
                            ex,
                            DIM,
                            &x[j * DIM..(j + 1) * DIM],
                            1,
                            &[wt],
                            &mut want[j * DIM..(j + 1) * DIM],
                        );
                    }
                }
            }
            for _ in 0..3 {
                let mut got = vec![0.5f32; t * DIM];
                moe.forward(&ew, DIM, &x, t, &w, &mut got);
                let err = rel(&got, &want);
                assert!(err < 1e-5, "T {t}: pooled vs single {err}");
            }
        }
    }

    /// [qwen4exp] qwen4exp's expert shapes (dim 2560, inter 640: h's last 256-block partial) and type pairs, single
    /// expert vs the int8-mirrored f32 reference, and the pool vs single experts
    #[test]
    fn qwen4exp_shapes() {
        use GType::*;
        let (dim, inter) = (2560usize, 640usize);
        let mut rng = Rng(77);
        let exs: Vec<Ex> = [(Iq2S, Iq4Nl), (Iq3Xxs, Q2_0), (Iq4Xs, Iq4Nl), (Iq2S, Q2_0)]
            .iter()
            .map(|&(gu, dn)| Ex { gu, dn, gate: rand_rows(gu, inter, dim, &mut rng), up: rand_rows(gu, inter, dim, &mut rng), down: rand_rows(dn, dim, inter, &mut rng) })
            .collect();
        let ew: Vec<ExpertW> = exs.iter().map(|e| e.w()).collect();
        let x: Vec<f32> = (0..3 * dim).map(|_| 0.3 * rng.normal()).collect();
        let w = [0.7f32, 1.3, 0.2];
        for e in &ew {
            assert_eq!(e.inter(dim), inter);
            let mut out = vec![0f32; 3 * dim];
            expert_forward(e, dim, &x, 3, &w, &mut out);
            for j in 0..3 {
                let xj = &x[j * dim..(j + 1) * dim];
                let em = rel(&out[j * dim..(j + 1) * dim], &mirrored_expert(e, dim, xj, w[j], true, true));
                let ef = rel(&out[j * dim..(j + 1) * dim], &f32_expert(e, dim, xj, w[j]));
                if j == 0 {
                    println!("qwen4exp expert {:?}/{:?}: vs int8-mirrored f32 {em:.2e}, vs pure f32 {ef:.2e}", e.gu, e.dn);
                }
                assert!(em < 2e-3 && ef < 5e-2, "{:?}/{:?} token {j}: mirrored {em}, f32 {ef}", e.gu, e.dn);
            }
        }
        let mut moe = CpuMoe::new(Pool::new(&[0, 1, 2, 3, 4, 5], Duration::from_millis(1)));
        for t in [1usize, 3] {
            let x: Vec<f32> = (0..t * dim).map(|_| rng.normal()).collect();
            let w: Vec<f32> = (0..ew.len() * t).map(|i| if i % 3 == 1 { 0.0 } else { 0.1 + rng.f32() }).collect();
            let mut want = vec![0.5f32; t * dim];
            for (e, ex) in ew.iter().enumerate() {
                for j in 0..t {
                    if w[e * t + j] != 0.0 {
                        expert_forward(ex, dim, &x[j * dim..(j + 1) * dim], 1, &[w[e * t + j]], &mut want[j * dim..(j + 1) * dim]);
                    }
                }
            }
            let mut got = vec![0.5f32; t * dim];
            moe.forward(&ew, dim, &x, t, &w, &mut got);
            let err = rel(&got, &want);
            assert!(err < 1e-5, "T {t}: pooled vs single {err}");
        }
    }

    /// LUMA_POOL_DEP: the codebook path without the gate / up -> down barrier gives the barrier path's outputs bit for
    /// bit (sparse routing, an expert without tokens, h's last 256-block partial in the second shape). Holds qdot's
    /// KERNEL_CHOICE (as mixed_call_matches_parts: qdot's tests switch the IQ kernels while they run)
    #[test]
    fn pool_dep_matches_barrier() {
        let _choice = super::super::qdot::tests::kernel_choice();
        use GType::*;
        let mut rng = Rng(91);
        let exs = experts(&mut rng);
        let (dim2, inter2) = (2560usize, 640usize);
        let exs2: Vec<Ex> = [(Iq2S, Iq4Nl), (Iq3Xxs, Q2_0), (Iq4Xs, Iq4Nl), (Iq2S, Q2_0), (Iq3Xxs, Iq4Nl)]
            .iter()
            .map(|&(gu, dn)| Ex { gu, dn, gate: rand_rows(gu, inter2, dim2, &mut rng), up: rand_rows(gu, inter2, dim2, &mut rng), down: rand_rows(dn, dim2, inter2, &mut rng) })
            .collect();
        let mut moe = CpuMoe::new(t16_pool());
        for (exs, dim) in [(&exs, DIM), (&exs2, dim2)] {
            let ew: Vec<ExpertW> = exs.iter().map(|e| e.w()).collect();
            for t in [1usize, 4, 11, 16] {
                let x: Vec<f32> = (0..t * dim).map(|_| rng.normal()).collect();
                // sparse routing; expert 2 gets no token
                let w: Vec<f32> = (0..ew.len() * t).map(|i| if i % 3 == 1 || i / t == 2 { 0.0 } else { 0.1 + rng.f32() }).collect();
                let init: Vec<f32> = (0..t * dim).map(|_| rng.normal()).collect();
                moe.pool_dep = false;
                let mut want = init.clone();
                moe.forward(&ew, dim, &x, t, &w, &mut want);
                moe.pool_dep = true;
                for rep in 0..8 {
                    let mut got = init.clone();
                    moe.forward(&ew, dim, &x, t, &w, &mut got);
                    let bad = got.iter().zip(&want).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
                    assert_eq!(bad, 0, "dim {dim} T {t} rep {rep}: {bad} outputs differ from the barrier path");
                }
            }
        }
    }

    /// CPUs for the T16 pool tests: LUMA_TEST_CPUS=a,b,.. (default 0-5); the box runs them on 16+
    fn t16_pool() -> Pool {
        let cpus: Vec<usize> = std::env::var("LUMA_TEST_CPUS").ok().map(|v| v.split(',').filter_map(|c| c.trim().parse().ok()).collect()).unwrap_or((0..6).collect());
        Pool::new(&cpus, Duration::from_millis(1))
    }

    /// random T16 matrices with suh / svh ~ +-0.01..0.03 (dsx's moe tests)
    struct T16Rng(u64);
    impl T16Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn mat(&mut self, ty: GType, k: usize, n: usize) -> Vec<u8> {
            use crate::t16;
            let tb = t16::trellis_bytes(t16::k2(ty).unwrap(), k, n);
            let mut m: Vec<u8> = (0..t16::matrix_bytes(ty, k, n)).map(|_| self.next() as u8).collect();
            for c in m[tb..].chunks_exact_mut(2) {
                let v = 0.02 * (0.5 + (self.next() % 1000) as f32 / 1000.0) * if self.next() % 2 == 0 { 1.0 } else { -1.0 };
                c.copy_from_slice(&half::f16::from_f32(v).to_le_bytes());
            }
            m
        }
        fn x(&mut self, n: usize) -> Vec<f32> {
            (0..n).map(|_| (self.next() % 2001) as f32 / 1000.0 - 1.0).collect()
        }
    }

    /// [from dsx] T16 experts on the pool against the f32 reference (t16::forward), sparse routing;
    /// the same for EXL3 mul1 experts (m1k), K 1.5 / 2 / 2.5, and experts mixing T16 and EXL3 roles
    #[test]
    fn t16_pooled_matches_reference() {
        use crate::t16;
        let (dim, inter) = (1024usize, 512usize);
        let mut r = T16Rng(0x1357_9bdf_2468_ace0);
        let mut moe = CpuMoe::new(t16_pool());
        for (gu, dn) in [(GType::T16K15, GType::T16K25), (GType::Exl3M1K15, GType::Exl3M1K2), (GType::Exl3M1K2, GType::Exl3M1K25), (GType::T16K2, GType::Exl3M1K15), (GType::Exl3M1K15, GType::T16K25)] {
            let mats: Vec<(Vec<u8>, Vec<u8>, Vec<u8>)> = (0..4).map(|_| (r.mat(gu, dim, inter), r.mat(gu, dim, inter), r.mat(dn, inter, dim))).collect();
            let ew: Vec<ExpertW> = mats.iter().map(|m| ExpertW { gu, gate: &m.0, up: &m.1, dn, down: &m.2, tails: NO_TAILS }).collect();
            assert_eq!(ew[0].inter(dim), inter);
            for t in [1usize, 3] {
                let x = r.x(t * dim);
                let w: Vec<f32> = (0..ew.len() * t).map(|i| if i % 3 == 1 { 0.0 } else { 0.2 + 0.1 * (i % 5) as f32 }).collect();
                let mut want = vec![0f32; t * dim];
                for (e, m) in mats.iter().enumerate() {
                    for j in 0..t {
                        let wt = w[e * t + j];
                        if wt == 0.0 {
                            continue;
                        }
                        let xr = &x[j * dim..(j + 1) * dim];
                        let (g, u) = (t16::forward(&m.0, gu, dim, inter, xr), t16::forward(&m.1, gu, dim, inter, xr));
                        let h: Vec<f32> = g.iter().zip(&u).map(|(&g, &u)| swiglu(g, u, wt)).collect();
                        for (o, v) in want[j * dim..].iter_mut().zip(&t16::forward(&m.2, dn, inter, dim, &h)) {
                            *o += v;
                        }
                    }
                }
                let mut got = vec![0f32; t * dim];
                moe.forward(&ew, dim, &x, t, &w, &mut got);
                let err = rel(&got, &want);
                println!("{gu:?}/{dn:?} pooled T {t}: rel err {err:.2e} (int8 activations)");
                assert!(err < 0.03, "{gu:?}/{dn:?} T {t}: pooled vs reference {err}");
            }
        }
    }

    /// bf16 inputs give what the same values as f32 give
    #[test]
    fn bf16_rows_match_f32() {
        let (dim, inter, t) = (1024usize, 512usize, 5usize);
        let mut r = T16Rng(0x7531_eca8_6420_1357);
        let mut moe = CpuMoe::new(t16_pool());
        for ty in [GType::T16K2, GType::Exl3M1K15] {
            let mats: Vec<_> = (0..3).map(|_| (r.mat(ty, dim, inter), r.mat(ty, dim, inter), r.mat(ty, inter, dim))).collect();
            let ew: Vec<ExpertW> = mats.iter().map(|m| ExpertW { gu: ty, gate: &m.0, up: &m.1, dn: ty, down: &m.2, tails: NO_TAILS }).collect();
            let b: Vec<u16> = r.x(t * dim).iter().map(|v| half::bf16::from_f32(*v).to_bits()).collect();
            let x: Vec<f32> = b.iter().map(|&v| half::bf16::from_bits(v).to_f32()).collect();
            let sp = vec![vec![(0, 0.5), (3, 0.25)], vec![(1, 0.1), (2, 0.7), (4, 0.3)], vec![(4, 1.0)]];
            let (mut want, mut got) = (vec![0f32; t * dim], vec![0f32; t * dim]);
            moe.forward_sparse(&ew, dim, Rows::F32(&x), t, &sp, &mut want, 2);
            moe.forward_sparse(&ew, dim, Rows::Bf16(&b), t, &sp, &mut got, 2);
            assert!(want.iter().any(|v| *v != 0.0) && want.iter().zip(&got).all(|(a, b)| a.to_bits() == b.to_bits()));
        }
    }

    /// [from dsx] a window of t tokens (experts with 1..=t of them: every gemv_multi chunk size) equals t
    /// one-token calls bit for bit
    #[test]
    fn t16_window_matches_single_tokens() {
        let (dim, inter) = (1024usize, 512usize);
        let mut r = T16Rng(0x1357_9bdf_2468_ace0);
        let mut moe = CpuMoe::new(t16_pool());
        for (t, gu, dn) in [(16usize, GType::T16K15, GType::T16K25), (7, GType::T16K2, GType::T16K2), (5, GType::T16K25, GType::T16K15), (16, GType::Exl3M1K15, GType::Exl3M1K2), (5, GType::Exl3M1K25, GType::Exl3M1K15), (7, GType::Exl3M1K2, GType::T16K25), (6, GType::T16K15, GType::Exl3M1K2)] {
            let mats: Vec<(Vec<u8>, Vec<u8>, Vec<u8>)> = (0..4).map(|_| (r.mat(gu, dim, inter), r.mat(gu, dim, inter), r.mat(dn, inter, dim))).collect();
            let ew: Vec<ExpertW> = mats.iter().map(|m| ExpertW { gu, gate: &m.0, up: &m.1, dn, down: &m.2, tails: NO_TAILS }).collect();
            let x = r.x(t * dim);
            // expert e takes every (e + 1)-th token from token e % 2: 16, 8, 6 and 4 tokens at t = 16
            let w: Vec<f32> = (0..ew.len() * t)
                .map(|i| {
                    let (e, j) = (i / t, i % t);
                    if j >= e % 2 && (j - e % 2) % (e + 1) == 0 { 0.2 + 0.1 * (i % 5) as f32 } else { 0.0 }
                })
                .collect();
            let mut got = vec![0f32; t * dim];
            moe.forward(&ew, dim, &x, t, &w, &mut got);
            for j in 0..t {
                let wj: Vec<f32> = (0..ew.len()).map(|e| w[e * t + j]).collect();
                let mut one = vec![0f32; dim];
                moe.forward(&ew, dim, &x[j * dim..(j + 1) * dim], 1, &wj, &mut one);
                assert!(one.iter().zip(&got[j * dim..(j + 1) * dim]).all(|(a, b)| a.to_bits() == b.to_bits()), "t {t} {gu:?}/{dn:?}: token {j}");
            }
        }
    }

    /// LUMA_T16_KEEP_SCRATCH: calls whose expert and token counts change (the scratch kept at its largest size, with
    /// earlier calls' values in it) give a fresh engine's outputs bit for bit
    #[test]
    fn t16_scratch_history_independent() {
        let (dim, inter) = (1024usize, 512usize);
        let mut r = T16Rng(0x0f1e_2d3c_4b5a_6978);
        let mut hist = CpuMoe::new(t16_pool());
        for (gu, dn) in [(GType::Exl3M1K2, GType::Exl3M1K15), (GType::T16K15, GType::T16K25)] {
            let mats: Vec<[Vec<u8>; 3]> = (0..6).map(|_| [r.mat(gu, dim, inter), r.mat(gu, dim, inter), r.mat(dn, inter, dim)]).collect();
            let all: Vec<ExpertW> = mats.iter().map(|m| ExpertW { gu, gate: &m[0], up: &m[1], dn, down: &m[2], tails: NO_TAILS }).collect();
            for (ne, t) in [(1usize, 1usize), (6, 1), (2, 3), (5, 1), (3, 16), (1, 1), (4, 1)] {
                let ew = &all[..ne];
                let x = r.x(t * dim);
                let w: Vec<f32> = (0..ne * t).map(|i| 0.2 + 0.1 * (i % 5) as f32).collect();
                let (mut got, mut want) = (vec![0f32; t * dim], vec![0f32; t * dim]);
                hist.forward(ew, dim, &x, t, &w, &mut got);
                CpuMoe::new(t16_pool()).forward(ew, dim, &x, t, &w, &mut want);
                assert!(got.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()), "{gu:?}/{dn:?} ne {ne} t {t}");
            }
        }
    }

    /// t16_mix after a prefetch (cached and uncached owned units interleaved, the prefetch stopped part way
    /// for some workers) gives the plain forward's outputs bit for bit
    #[test]
    fn t16_mix_matches() {
        let (dim, inter) = (1024usize, 512usize);
        let mut r = T16Rng(0x2b7e_1516_28ae_d2a6);
        let mut plain = CpuMoe::new(t16_pool());
        plain.t16_mix = false;
        let mut mix = CpuMoe::new(t16_pool());
        mix.t16_mix = true;
        for (ne, gu, dn) in [(6usize, GType::Exl3M1K25, GType::Exl3M1K25), (4, GType::T16K2, GType::Exl3M1K15)] {
            let mats: Vec<[Vec<u8>; 3]> = (0..ne).map(|_| [r.mat(gu, dim, inter), r.mat(gu, dim, inter), r.mat(dn, inter, dim)]).collect();
            let ew: Vec<ExpertW> = mats.iter().map(|m| ExpertW { gu, gate: &m[0], up: &m[1], dn, down: &m[2], tails: NO_TAILS }).collect();
            let x = r.x(dim);
            let w: Vec<f32> = (0..ne).map(|i| 0.2 + 0.1 * (i % 5) as f32).collect();
            let mut want = vec![0f32; dim];
            plain.forward(&ew, dim, &x, 1, &w, &mut want);
            // prefetch the last experts first (not the call's order), stopping after a few KiB on some workers
            let pf: Vec<[&[u8]; 3]> = mats.iter().rev().take(ne - 1).map(|m| [&m[0][..], &m[1][..], &m[2][..]]).collect();
            let kinds = vec![(true, true); pf.len()];
            let polls = AtomicUsize::new(0);
            mix.prefetch(&pf, &kinds, true, dim, inter, &|| polls.fetch_add(1, Relaxed) > 40 * ne);
            let mut got = vec![0f32; dim];
            mix.forward(&ew, dim, &x, 1, &w, &mut got);
            assert!(got.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()), "ne {ne} {gu:?} / {dn:?}");
        }
    }

    /// a prefetch stopped part way, then a pass of the same experts in another order (a newer plan), loads
    /// every line of the share exactly once and gets through the same experts as one uninterrupted pass
    #[test]
    fn pf_load_resumes_exactly() {
        let (dim, inter) = (1024usize, 512usize);
        let mut r = T16Rng(0x3c6e_f372_fe94_f82b);
        let mats: Vec<[Vec<u8>; 3]> = (0..5).map(|_| [r.mat(GType::Exl3M1K25, dim, inter), r.mat(GType::Exl3M1K25, dim, inter), r.mat(GType::Exl3M1K2, inter, dim)]).collect();
        let pf: Vec<[&[u8]; 3]> = mats.iter().map(|m| [&m[0][..], &m[1][..], &m[2][..]]).collect();
        let rev: Vec<[&[u8]; 3]> = pf.iter().rev().copied().collect();
        let kinds = vec![(true, true); pf.len()];
        for (id, n) in [(0usize, 14usize), (5, 14), (13, 14), (0, 1)] {
            let mut all = PfState::default();
            let (wb_all, now_all) = pf_load(&pf, &kinds, true, dim, inter, id, n, &mut all, &|| false);
            assert_eq!(all.have.len(), pf.len());
            for stop_at in [1usize, 3, 17, 40, 400] {
                let polls = AtomicUsize::new(0);
                let mut st = PfState::default();
                let (wb1, now1) = pf_load(&pf, &kinds, true, dim, inter, id, n, &mut st, &|| polls.fetch_add(1, Relaxed) >= stop_at);
                let (wb2, now2) = pf_load(&rev, &kinds, true, dim, inter, id, n, &mut st, &|| false);
                assert_eq!(st.have.len(), pf.len(), "worker {id}/{n}, stop at poll {stop_at}");
                assert_eq!(wb1 + wb2, wb_all, "worker {id}/{n}, stop at poll {stop_at}");
                assert_eq!(now1 + now2, now_all, "worker {id}/{n}, stop at poll {stop_at}: lines loaded twice or skipped");
            }
        }
    }

    /// LUMA_PF_EARLY: a forward whose idle workers load the next layer's plan, and the next forward after
    /// a prefetch resumed from them (of the same plan, or of a newer one: LUMA_LOOKAHEAD2=2), give the plain forward's
    /// outputs bit for bit
    #[test]
    fn t16_early_matches() {
        let (dim, inter) = (1024usize, 512usize);
        let mut r = T16Rng(0x0f1e_2d3c_4b5a_6978);
        let mut plain = CpuMoe::new(t16_pool());
        plain.t16_mix = false;
        let mut early = CpuMoe::new(t16_pool());
        early.t16_mix = true;
        let (gu, dn) = (GType::Exl3M1K25, GType::Exl3M1K25);
        let mats: Vec<[Vec<u8>; 3]> = (0..10).map(|_| [r.mat(gu, dim, inter), r.mat(gu, dim, inter), r.mat(dn, inter, dim)]).collect();
        let ew: Vec<ExpertW> = mats.iter().map(|m| ExpertW { gu, gate: &m[0], up: &m[1], dn, down: &m[2], tails: NO_TAILS }).collect();
        let (a, b) = (&ew[..5], &ew[5..]);
        let (xa, xb) = (r.x(dim), r.x(dim));
        let w: Vec<f32> = (0..5).map(|i| 0.2 + 0.1 * i as f32).collect();
        let (mut want_a, mut want_b) = (vec![0f32; dim], vec![0f32; dim]);
        plain.forward(a, dim, &xa, 1, &w, &mut want_a);
        plain.forward(b, dim, &xb, 1, &w, &mut want_b);
        // the "next layer" plan: four of b's experts, in another order
        let plan: Vec<[&[u8]; 3]> = [3usize, 0, 4, 1].iter().map(|&i| [&mats[5 + i][0][..], &mats[5 + i][1][..], &mats[5 + i][2][..]]).collect();
        // a newer plan: two of those, one of b's experts the first lacked, and one not in b at all
        let plan2: Vec<[&[u8]; 3]> = [7usize, 4, 2, 9].iter().map(|&i| [&mats[i][0][..], &mats[i][1][..], &mats[i][2][..]]).collect();
        let kinds = vec![(true, true); plan.len()];
        for (polls_ready, newer) in [(0usize, false), (5, false), (usize::MAX, false), (0, true), (5, true)] {
            // the plan is published after `polls_ready` polls (never, for MAX)
            let polls = AtomicUsize::new(0);
            let f = || (polls.fetch_add(1, Relaxed) >= polls_ready).then(|| (plan.clone(), kinds.clone(), true));
            let mut got_a = vec![0f32; dim];
            early.forward_early(a, dim, &xa, 1, &w, &mut got_a, Some(&f));
            assert!(got_a.iter().zip(&want_a).all(|(p, q)| p.to_bits() == q.to_bits()), "early forward, plan after {polls_ready} polls");
            early.prefetch(if newer { &plan2 } else { &plan }, &kinds, true, dim, inter, &|| false);
            let mut got_b = vec![0f32; dim];
            early.forward(b, dim, &xb, 1, &w, &mut got_b);
            assert!(got_b.iter().zip(&want_b).all(|(p, q)| p.to_bits() == q.to_bits()), "forward after a resumed prefetch, plan after {polls_ready} polls, newer {newer}");
        }
    }

    /// [from dsx] every schedule gives the barrier schedule's outputs bit for bit
    #[test]
    fn t16_schedules_match() {
        let (dim, inter) = (1024usize, 512usize);
        let mut r = T16Rng(0x1357_9bdf_2468_ace0);
        let mut moe = CpuMoe::new(t16_pool());
        let mut base = CpuMoe::new(t16_pool());
        base.t16_sched = T16Sched::BARRIER;
        for (t, ne, gu, dn) in [(1usize, 1usize, GType::T16K15, GType::T16K2), (1, 3, GType::T16K2, GType::T16K25), (1, 6, GType::T16K15, GType::T16K25), (5, 4, GType::T16K25, GType::T16K15), (1, 6, GType::Exl3M1K15, GType::Exl3M1K15), (5, 4, GType::Exl3M1K2, GType::Exl3M1K25), (1, 6, GType::T16K2, GType::Exl3M1K15), (3, 4, GType::Exl3M1K15, GType::T16K2)] {
            let mats: Vec<(Vec<u8>, Vec<u8>, Vec<u8>)> = (0..ne).map(|_| (r.mat(gu, dim, inter), r.mat(gu, dim, inter), r.mat(dn, inter, dim))).collect();
            let ew: Vec<ExpertW> = mats.iter().map(|m| ExpertW { gu, gate: &m.0, up: &m.1, dn, down: &m.2, tails: NO_TAILS }).collect();
            let x = r.x(t * dim);
            let w: Vec<f32> = (0..ne * t).map(|i| if i % 4 == 3 && t > 1 { 0.0 } else { 0.2 + 0.1 * (i % 5) as f32 }).collect();
            let mut want = vec![0f32; t * dim];
            base.forward(&ew, dim, &x, t, &w, &mut want);
            for sched in [T16Sched { tper: 2, tw: 1, pipe: true, dsplit: false }, T16Sched { tper: 1, tw: 2, pipe: false, dsplit: false }, T16Sched { tper: 0, tw: 1, pipe: true, dsplit: false }, T16Sched { tper: 3, tw: 1, pipe: true, dsplit: false }, T16Sched { tper: 2, tw: 1, pipe: true, dsplit: true }, T16Sched { tper: 0, tw: 1, pipe: false, dsplit: true }] {
                moe.t16_sched = sched;
                let mut got = vec![0f32; t * dim];
                moe.forward(&ew, dim, &x, t, &w, &mut got);
                assert!(got.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()), "{sched:?}, t {t} ne {ne}");
            }
        }
    }

    /// experts whose suh / svh come from resident `tails` (handoff's copies for experts read from the GGUF
    /// mapping) give the matrices' own outputs bit for bit, and the copies are what the forward reads: the matrices'
    /// own tails are zeroed here
    #[test]
    fn t16_resident_tails_match() {
        let (dim, inter) = (1024usize, 512usize);
        let tl = 2 * (dim + inter);
        let mut r = T16Rng(0x0f1e_2d3c_4b5a_6978);
        let mut moe = CpuMoe::new(t16_pool());
        for (t, ne, gu, dn) in [(1usize, 6usize, GType::Exl3M1K25, GType::Exl3M1K25), (1, 4, GType::T16K2, GType::Exl3M1K15), (3, 4, GType::Exl3M1K15, GType::T16K25)] {
            let mats: Vec<[Vec<u8>; 3]> = (0..ne).map(|_| [r.mat(gu, dim, inter), r.mat(gu, dim, inter), r.mat(dn, inter, dim)]).collect();
            let x = r.x(t * dim);
            let w: Vec<f32> = (0..ne * t).map(|i| 0.2 + 0.1 * (i % 5) as f32).collect();
            let ew: Vec<ExpertW> = mats.iter().map(|m| ExpertW { gu, gate: &m[0], up: &m[1], dn, down: &m[2], tails: NO_TAILS }).collect();
            let mut want = vec![0f32; t * dim];
            moe.forward(&ew, dim, &x, t, &w, &mut want);
            // even experts: tails copied out, the matrices' own zeroed; odd ones as they were
            let tails: Vec<Vec<u8>> = mats.iter().map(|m| m.iter().flat_map(|b| b[b.len() - tl..].to_vec()).collect()).collect();
            let blanked: Vec<[Vec<u8>; 3]> = mats
                .iter()
                .enumerate()
                .map(|(e, m)| {
                    std::array::from_fn(|i| {
                        let mut b = m[i].clone();
                        if e % 2 == 0 {
                            let n = b.len();
                            b[n - tl..].fill(0);
                        }
                        b
                    })
                })
                .collect();
            let ew: Vec<ExpertW> = blanked
                .iter()
                .enumerate()
                .map(|(e, m)| ExpertW {
                    gu,
                    gate: &m[0],
                    up: &m[1],
                    dn,
                    down: &m[2],
                    tails: if e % 2 == 0 { std::array::from_fn(|i| &tails[e][i * tl..(i + 1) * tl]) } else { NO_TAILS },
                })
                .collect();
            let mut got = vec![0f32; t * dim];
            moe.forward(&ew, dim, &x, t, &w, &mut got);
            assert!(got.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()), "t {t} ne {ne} {gu:?} / {dn:?}");
        }
    }

    #[test]
    fn forward_overwrite_bit_exact_codebook() {
        use GType::*;
        let _choice = super::super::qdot::tests::kernel_choice();
        let mut rng = Rng(0xDEAD_BEEF_CAFE_1234);
        let cpus: Vec<usize> = (0..std::thread::available_parallelism().map_or(4, |n| n.get()).min(8)).collect();
        let mut moe = CpuMoe::new(Pool::new(&cpus, Duration::from_millis(1)));
        let cases: &[(usize, usize, &[(GType, GType)])] = &[
            (2560, 640, &[(Iq3Xxs, Iq4Nl), (Iq2S, Iq4Nl), (Iq4Nl, Iq4Nl), (Iq3Xxs, Q2_0), (Iq2S, Q8_0)]),
            (2560, 768, &[(Iq3Xxs, Iq3Xxs), (Iq2S, Iq2S), (Iq4Nl, Iq4Nl), (Iq3Xxs, Iq2S), (Iq2S, Iq3Xxs)]),
        ];
        for &(dim, inter, specs) in cases {
            let all_ex: Vec<Ex> = specs
                .iter()
                .map(|&(gu, dn)| Ex {
                    gu,
                    dn,
                    gate: rand_rows(gu, inter, dim, &mut rng),
                    up: rand_rows(gu, inter, dim, &mut rng),
                    down: rand_rows(dn, dim, inter, &mut rng),
                })
                .collect();
            for dep in [true, false] {
                moe.pool_dep = dep;
                for t in [1usize, 4, 8] {
                    let x: Vec<f32> = (0..t * dim).map(|_| rng.normal()).collect();
                    let ne = all_ex.len();
                    let ew: Vec<ExpertW> = all_ex.iter().map(Ex::w).collect();
                    let mut w = vec![0f32; ne * t];
                    for e in 0..ne {
                        for j in 0..t {
                            if (e * 7 + j * 3) % 3 != 0 || (e == 0 && j == 0) {
                                w[e * t + j] = 0.05 + 0.1 * ((e + j) % 5) as f32;
                            }
                        }
                    }
                    let mut ref_z = vec![0f32; t * dim];
                    moe.forward(&ew, dim, &x, t, &w, &mut ref_z);
                    let mut ov = vec![f32::NAN; t * dim];
                    moe.forward_overwrite(&ew, dim, &x, t, &w, &mut ov);
                    for i in 0..t * dim {
                        assert_eq!(ov[i].to_bits(), ref_z[i].to_bits(), "overwrite mismatch inter={inter} dep={dep} t={t} i={i}");
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod mixed_tests {
    use super::super::pool::Pool;
    use super::super::qdot::tests::{Rng, kernel_choice, rand_rows};
    use super::*;
    use crate::formats::dequant_row;

    /// one call over T16 experts, codebook experts and role-mixed experts (T16 gate/up + IQ2_XS down, IQ2_XXS
    /// gate/up + T16 down, MXFP4 gate/up + T16 down): every pure expert's contribution (MXFP4 ones included: the hot-tier
    /// mixes' original-FP4 experts in T16 layers) equals its own one-expert call bit for bit (summed in the same order),
    /// and the role-mixed ones match the f32 reference within the int8 activations' error. Holds qdot's KERNEL_CHOICE:
    /// its tests switch the IQ kernels to AVX2 (FORCE_AVX2) while they run, which changed the codebook experts' bits
    /// between this test's calls when the lib tests ran in parallel (a flaky failure on the box, 1 of 2 full runs)
    #[test]
    fn mixed_call_matches_parts() {
        let _choice = kernel_choice();
        use crate::t16;
        let (dim, inter) = (1024usize, 512usize);
        let cpus: Vec<usize> = std::env::var("LUMA_TEST_CPUS").ok().map(|v| v.split(',').filter_map(|c| c.trim().parse().ok()).collect()).unwrap_or((0..6).collect());
        let mut moe = CpuMoe::new(Pool::new(&cpus, std::time::Duration::from_millis(1)));
        let mut rng = Rng(0x7a5e_11ed_c0de_0001);
        let mut s = 0x2545_f491_4f6c_dd1du64;
        let mut t16m = |ty: GType, k: usize, n: usize| -> Vec<u8> {
            let tb = t16::trellis_bytes(t16::k2(ty).unwrap(), k, n);
            let mut m: Vec<u8> = (0..t16::matrix_bytes(ty, k, n)).map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                s as u8
            }).collect();
            for (i, c) in m[tb..].chunks_exact_mut(2).enumerate() {
                c.copy_from_slice(&half::f16::from_f32(0.01 + 0.002 * (i % 7) as f32).to_le_bytes());
            }
            m
        };
        let (a, b) = (GType::T16K15, GType::T16K2);
        let (p, q, m) = (GType::Iq2Xxs, GType::Iq2Xs, GType::Mxfp4);
        // (gu type, dn type)
        let kinds = [(a, b), (p, q), (a, q), (p, b), (b, b), (q, p), (m, m), (m, b), (m, m)];
        let mats: Vec<(GType, GType, Vec<u8>, Vec<u8>, Vec<u8>)> = kinds
            .iter()
            .map(|&(gu, dn)| {
                let mk = |ty: GType, k: usize, n: usize, rng: &mut Rng, t16m: &mut dyn FnMut(GType, usize, usize) -> Vec<u8>| if t16::k2(ty).is_some() { t16m(ty, k, n) } else { rand_rows(ty, n, k, rng) };
                (gu, dn, mk(gu, dim, inter, &mut rng, &mut t16m), mk(gu, dim, inter, &mut rng, &mut t16m), mk(dn, inter, dim, &mut rng, &mut t16m))
            })
            .collect();
        let ew: Vec<ExpertW> = mats.iter().map(|m| ExpertW { gu: m.0, gate: &m.2, up: &m.3, dn: m.1, down: &m.4, tails: NO_TAILS }).collect();
        let f32mv = |ty: GType, m: &[u8], k: usize, n: usize, x: &[f32]| -> Vec<f32> {
            if t16::k2(ty).is_some() {
                return t16::forward(m, ty, k, n, x);
            }
            let mut row = vec![0f32; k];
            m.chunks_exact(ty.row_bytes(k)).map(|r| {
                dequant_row(ty, r, &mut row);
                row.iter().zip(x).map(|(a, b)| a * b).sum()
            }).collect()
        };
        for t in [1usize, 3] {
            let x: Vec<f32> = (0..t * dim).map(|i| ((i * 37 % 101) as f32 - 50.0) / 25.0).collect();
            let w: Vec<f32> = (0..ew.len() * t).map(|i| 0.1 + 0.03 * (i % 5) as f32).collect();
            let mut got = vec![0f32; t * dim];
            moe.forward(&ew, dim, &x, t, &w, &mut got);
            // the T16-layout roles' suh / svh as resident tails (those experts count as read from the GGUF
            // mapping: run after the codebook ones, sums still in order): the same output bit for bit
            let tl = 2 * (dim + inter);
            let tails: Vec<Vec<u8>> = mats.iter().map(|m| [(m.0, &m.2), (m.0, &m.3), (m.1, &m.4)].iter().flat_map(|&(ty, b)| if t16::k2(ty).is_some() { b[b.len() - tl..].to_vec() } else { vec![0; tl] }).collect()).collect();
            let ewc: Vec<ExpertW> = ew.iter().zip(&tails).map(|(x1, tb)| ExpertW { tails: std::array::from_fn(|i| if t16::k2(if i < 2 { x1.gu } else { x1.dn }).is_some() { &tb[i * tl..(i + 1) * tl] } else { &[] }), ..*x1 }).collect();
            let mut cold = vec![0f32; t * dim];
            moe.forward(&ewc, dim, &x, t, &w, &mut cold);
            assert!(cold.iter().zip(&got).all(|(a, b)| a.to_bits() == b.to_bits()), "T {t}: resident tails / cold-last order changed the call's output");
            let mut parts = vec![0f32; t * dim];
            for (e, x1) in ew.iter().enumerate() {
                let mixed = t16::k2(x1.gu).is_some() != t16::k2(x1.dn).is_some();
                let mut one = vec![0f32; t * dim];
                if mixed {
                    for j in 0..t {
                        let xr = &x[j * dim..(j + 1) * dim];
                        let (g, u) = (f32mv(x1.gu, x1.gate, dim, inter, xr), f32mv(x1.gu, x1.up, dim, inter, xr));
                        let h: Vec<f32> = g.iter().zip(&u).map(|(&g, &u)| swiglu(g, u, w[e * t + j])).collect();
                        one[j * dim..(j + 1) * dim].copy_from_slice(&f32mv(x1.dn, x1.down, inter, dim, &h));
                    }
                } else {
                    let mut solo = CpuMoe::new(Pool::new(&cpus, std::time::Duration::from_millis(1)));
                    solo.forward(std::slice::from_ref(x1), dim, &x, t, &w[e * t..(e + 1) * t], &mut one);
                }
                for (o, v) in parts.iter_mut().zip(&one) {
                    *o += v;
                }
                if !mixed {
                    continue;
                }
                // the role-mixed expert alone against its f32 reference
                let mut solo = vec![0f32; t * dim];
                moe.forward(std::slice::from_ref(x1), dim, &x, t, &w[e * t..(e + 1) * t], &mut solo);
                let err = (solo.iter().zip(&one).map(|(a, b)| (a - b).powi(2)).sum::<f32>() / one.iter().map(|b| b * b).sum::<f32>()).sqrt();
                println!("role-mixed {:?}/{:?} T {t}: rel rms {err:.2e} vs f32", x1.gu, x1.dn);
                assert!(err < 0.05, "{:?}/{:?}: {err}", x1.gu, x1.dn);
            }
            // pure experts: bit for bit their own calls; the call as a whole close to the sum
            let err = (got.iter().zip(&parts).map(|(a, b)| (a - b).powi(2)).sum::<f32>() / parts.iter().map(|b| b * b).sum::<f32>()).sqrt();
            println!("mixed call T {t}: rel rms {err:.2e} vs per-expert parts");
            assert!(err < 0.05);
            let pure: Vec<ExpertW> = ew.iter().copied().filter(|x1| t16::k2(x1.gu).is_some() == t16::k2(x1.dn).is_some()).collect();
            let wp: Vec<f32> = ew.iter().enumerate().filter(|(_, x1)| t16::k2(x1.gu).is_some() == t16::k2(x1.dn).is_some()).flat_map(|(e, _)| w[e * t..(e + 1) * t].to_vec()).collect();
            let mut all = vec![0f32; t * dim];
            moe.forward(&pure, dim, &x, t, &wp, &mut all);
            let mut seq = vec![0f32; t * dim];
            for (i, x1) in pure.iter().enumerate() {
                let mut solo = CpuMoe::new(Pool::new(&cpus, std::time::Duration::from_millis(1)));
                solo.forward(std::slice::from_ref(x1), dim, &x, t, &wp[i * t..(i + 1) * t], &mut seq);
            }
            assert!(all.iter().zip(&seq).all(|(a, b)| a.to_bits() == b.to_bits()), "T {t}: pure experts in a mixed call differ from their own calls");
        }
    }
}
