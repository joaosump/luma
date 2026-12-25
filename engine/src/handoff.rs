//! Per-layer expert handoff through mapped host memory, with no host round trips inside a token.
//!
//! GPU0 publishes each layer's picks and expert input (`publish_route`) and raises `route`. The CPU worker thread
//! (spinning on core 16) computes the RAM-resident experts and raises `cpu`. GPU1's stream waits on `route`
//! (a spinning kernel that also copies the picks and the input over, `route_fetch`, else cuStreamWaitValue32), runs its resident experts and raises `gpu1`
//! (with `LUMA_G1_SPLIT`, a dual-K layer's second type pair runs on GPU1's aux stream and raises `GPU1B`). GPU0 waits
//! on all of them and adds everything (`combine_experts`). Flags are sequence numbers: token k, layer l ->
//! k * n_layers + l + 1.

use crate::cpu::moe::{CpuMoe, ExpertW};
use crate::cpu::pool::{Pool, p_cores, pin_to};
use crate::gpu::HostBuf;
use crate::model::Model;
use anyhow::Result;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::thread::JoinHandle;
use std::time::Duration;

pub const ROUTE: usize = 0;
pub const CPU: usize = 64;
pub const GPU1: usize = 128;
pub const NTOK: usize = 192;
pub const SEL: usize = 256;
pub const WTS: usize = 512;
/// lookahead: flag (= the publishing layer's seq) and lookahead_k() predicted expert ids of the next layer
pub const PRED: usize = 768;
/// predicted ids published per layer for the CPU's prefetch: LUMA_LOOKAHEAD_K, default 8, at most 32
/// (publish_pred's block; the PRED slot has room for 48)
static LOOKAHEAD_K: std::sync::LazyLock<usize> =
    std::sync::LazyLock::new(|| std::env::var("LUMA_LOOKAHEAD_K").ok().and_then(|v| v.parse().ok()).unwrap_or(8).clamp(1, 32));
pub fn lookahead_k() -> usize {
    *LOOKAHEAD_K
}
/// LUMA_LOOKAHEAD2=1|2 (read once; default 0 = off; one decode slot): a second, later prediction of the
/// next layer's experts, its router on the next layer's attention input (this layer's experts added), computed on the
/// side stream after this layer and published at PRED2 as PRED is (flag = the publishing layer's seq, then the ids at
/// + 64; only where that input is collapsed, i.e. the next layer has no Engram). 1: diagnostic, the worker counts per
/// rank of each prediction's CPU-computed experts how many the route picked. 2: also the window prefetch after the
/// forward switches to it when it arrives (the experts already loaded whole are skipped, a partial one resumed).
pub const PRED2: usize = DIAG - 512;
pub fn lookahead2() -> u8 {
    static M: std::sync::LazyLock<u8> = std::sync::LazyLock::new(|| std::env::var("LUMA_LOOKAHEAD2").ok().and_then(|v| v.parse().ok()).unwrap_or(0).min(2));
    *M
}
/// LUMA_L0_PRED=1 (read once; default off; one decode slot): after a step's last layer the worker waits
/// for layer 0's prediction, which GPU0 computes from the next token's embedding (GpuModel::l0_predict) and publishes
/// at PRED with that last layer's seq, and prefetches layer 0's predicted CPU experts during its attention
pub fn l0_pred() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| std::env::var("LUMA_L0_PRED").is_ok_and(|v| v == "1"));
    *ON
}
/// LUMA_LOOKAHEAD2's counters: [prediction (0 PRED, 1 PRED2)][rank 0..8][predicted, picked]
pub type La2 = [[[std::sync::atomic::AtomicU64; 2]; 8]; 2];
/// LUMA_COLD_PRED_K (default 6, at most lookahead_k()): how many of the next layer's predicted ids (best
/// first) the cold predictor reads: the 7th and 8th were mostly misses (xa150: 23 instead of 41 MB/token read from
/// storage, the same decode speed)
fn cold_pred_k() -> usize {
    static K: std::sync::LazyLock<usize> = std::sync::LazyLock::new(|| std::env::var("LUMA_COLD_PRED_K").ok().and_then(|v| v.parse().ok()).unwrap_or(6).clamp(1, lookahead_k()));
    *K
}
pub const X: usize = 1024;
/// predicted ids a several-token pass publishes at PRED + 64 (room up to X: 48)
pub const PRED_ROWS_K: usize = 32;
/// tokens per handoff (several-token passes, gpumodel/pass.rs)
pub const MAXT: usize = 8;

/// LUMA_DEFER=R (off by default; server --defer-rank R): in one-token decode passes, the CPU's experts the
/// router ranked R or lower (0 = best of top_k) are computed after the layer's immediate ones and enter the residual one
/// layer later, with their own layer's output weights (combine_defer), so GPU0 does not wait for them inside the layer;
/// the last layer waits for everything. After lxe/dsx's DSX_DEFER (expert deferral as in KTransformers, SOSP '25).
/// Changes outputs.
pub fn defer() -> Option<usize> {
    static D: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *D.get_or_init(|| std::env::var("LUMA_DEFER").ok().filter(|v| !v.is_empty()).and_then(|v| v.parse().ok()))
}
/// LUMA_DEFER: router_publish's token-count word of a deferred pass is 1 | NTOK_DEFER
pub const NTOK_DEFER: i32 = 0x100;
/// LUMA_LANE: router_publish's token-count word has NTOK_LANE when GPU0 launched the lane's kernels for this layer:
/// the worker then publishes the lane's plan (they wait for it)
pub const NTOK_LANE: i32 = 0x200;
/// LUMA_DEFER: the CPU raises this to a layer's sequence number once the layer's deferred experts are in their slot
pub const CPUD: usize = DIAG - 128;
/// LUMA_DEFER: byte offset of the deferred experts' sum [dim] f32 of a layer with parity `parity` (after GPU1's slot)
pub fn y_def_off(parity: usize, dim: usize) -> usize {
    X + (96 + 32 * parity) * dim
}

/// LUMA_LANE=1 (read once; default off; one-token decode with one slot): GPU0 computes, beside the CPU's forward,
/// the gate / up raw outputs of the last few 256-blocks of h of the last expert the CPU computes (its lowest-ranked
/// pick), reading it from the pinned arena zero-copy with the CPU kernel's bits (t16.cuh lane_*), when that expert is
/// in the arena. The CPU finishes those blocks itself (Hadamard, svh, SwiGLU, bf16, the down's input) and adds the
/// expert in its place: the same outputs bit for bit. GPU0 reads at PCIe speed (~27 GB/s, ~31 us a block), so the
/// number of blocks follows the CPU's work: LUMA_LANE_BLOCKS, a list (any separator: `0,0,2,4,7,9` or `0:0:2:4:7:9`)
/// indexed by the call's CPU expert count (the last entry for any larger count; 0 = no lane; each 0-9), default
/// 0,0,2,4,7,9.
/// LUMA_LANE_DPLAN (default on; 0 = legacy lane_wait): compute GPU0's lane dplan directly on GPU0
pub fn lane_dplan_on() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| !std::env::var("LUMA_LANE_DPLAN").is_ok_and(|v| v == "0"));
    *ON
}
/// LUMA_LANE_SPAN2 (default on when LUMA_LANE_DPLAN is on; 0 = single-expert lane): allow LUMA_LANE to span a second
/// arena expert when blocks > nb (for n_cpu = 5, 6 layers)
pub fn lane_span2_on() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| lane_dplan_on() && !std::env::var("LUMA_LANE_SPAN2").is_ok_and(|v| v == "0"));
    *ON
}
/// Set by GpuModel when GPU0 has lane_tab + span2 active (single-GPU EXL3 lane)
pub static LANE_SPAN2_ACTIVE: AtomicBool = AtomicBool::new(false);

pub fn lane() -> Option<[usize; 8]> {
    static L: std::sync::LazyLock<Option<[usize; 8]>> = std::sync::LazyLock::new(|| {
        std::env::var("LUMA_LANE").is_ok_and(|v| v == "1").then(|| {
            let max_b = if lane_span2_on() { 18 } else { 9 };
            let def = if lane_span2_on() { "0,0,2,4,7,11,14" } else { "0,0,2,4,7,9" };
            let s = std::env::var("LUMA_LANE_BLOCKS").unwrap_or_else(|_| def.into());
            let v: Vec<usize> = s.split(|c: char| !c.is_ascii_digit()).filter(|x| !x.is_empty()).map(|x| x.parse::<usize>().unwrap_or(max_b).min(max_b)).collect();
            assert!(!v.is_empty(), "LUMA_LANE_BLOCKS: a list of block counts, got {s:?}");
            std::array::from_fn(|n| v[n.min(v.len() - 1)])
        })
    });
    *L
}
/// LUMA_LANE: the plan the CPU worker publishes for each one-token layer (u32 seq, nblk (0 = none), b0, k2 gate,
/// k2 up, pad, u64 gate, u64 up: the two matrices' device addresses), the lane's done flag (= seq), and its raw outputs
/// [2][256 nblk] f32 (gate, then up)
pub const LANE_PLAN: usize = DIAG - 320;
/// LUMA_LANE_CHECK=1 (read once): the lane's blocks computed on the CPU as well, its own values used and GPU0's
/// compared with them bit for bit (cpu::moe::lane_check), a test mode
pub fn lane_check() -> bool {
    static C: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| std::env::var("LUMA_LANE_CHECK").is_ok_and(|v| v == "1"));
    *C
}
pub const LANE: usize = DIAG - 256;
/// LUMA_G1_SPLIT: GPU1's flag for the second type pair of a dual-K layer (its sum in row 1 of GPU1's slot)
pub const GPU1B: usize = DIAG - 192;
pub fn lane_out_off(dim: usize) -> usize {
    X + 5 * MAXT * 4 * dim
}
/// LUMA_LANE: the arena's device address (GpuModel sets it when it builds the lane), for the plans' pointers
pub static LANE_ARENA_DEV: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub struct Xch {
    pub buf: HostBuf,
    pub dim: usize,
}

impl Xch {
    pub fn new(dim: usize) -> Result<Xch> {
        anyhow::ensure!(y_def_off(1, dim) + MAXT * 4 * dim <= PRED2, "exchange: dim {dim} too large");
        // LUMA_LANE's raw outputs (up to two experts x two matrices x 9 blocks of 256) below PRED2 as well
        anyhow::ensure!(lane_out_off(dim) + 2 * 18 * 256 * 4 <= PRED2, "exchange: dim {dim} too large for the lane");
        Ok(Xch { buf: HostBuf::new((X + 5 * MAXT * 4 * dim).max(DIAG + 16 * 64))?, dim })
    }
    pub fn at<T>(&self, off: usize) -> *mut T {
        unsafe { self.buf.host_ptr().add(off) as *mut T }
    }
    pub fn flag(&self, off: usize) -> &AtomicU32 {
        unsafe { &*(self.at::<AtomicU32>(off)) }
    }
    /// tokens in the current handoff
    pub fn ntok(&self) -> usize {
        unsafe { (std::ptr::read_volatile(self.at::<i32>(NTOK)) & 0xff) as usize }
    }
    /// LUMA_DEFER: GPU0 runs the current handoff deferred (adds the deferred experts one layer later)
    pub fn deferred(&self) -> bool {
        unsafe { std::ptr::read_volatile(self.at::<i32>(NTOK)) & NTOK_DEFER != 0 }
    }
    /// LUMA_LANE: GPU0 launched the lane for the current handoff (the worker must publish a plan for it)
    pub fn lane_job(&self) -> bool {
        unsafe { std::ptr::read_volatile(self.at::<i32>(NTOK)) & NTOK_LANE != 0 }
    }
    /// [t][k] picks / weights of `n` tokens
    pub fn sel(&self, n: usize) -> &[i32] {
        unsafe { std::slice::from_raw_parts(self.at(SEL), n) }
    }
    pub fn wts(&self, n: usize) -> &[f32] {
        unsafe { std::slice::from_raw_parts(self.at(WTS), n) }
    }
    pub fn x(&self, t: usize) -> &[f32] {
        unsafe { std::slice::from_raw_parts(self.at(X), t * self.dim) }
    }
    #[allow(clippy::mut_from_ref)]
    pub fn y_cpu(&self, t: usize) -> &mut [f32] {
        unsafe { std::slice::from_raw_parts_mut(self.at(X + 32 * self.dim), t * self.dim) }
    }
    /// byte offset of GPU1's sums [t][dim]: its down kernel writes them there, combine_experts reads them
    pub fn y_gpu1_off(&self) -> usize {
        X + 64 * self.dim
    }
}

pub struct CpuWorker {
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
    pub busy_ns: Arc<std::sync::atomic::AtomicU64>,
    /// expert bytes the CPU forward read (decode diagnostics)
    pub fwd_bytes: Arc<std::sync::atomic::AtomicU64>,
    /// [idle between layers, prep (copy + union), forward] in ns, summed
    pub split_ns: Arc<[std::sync::atomic::AtomicU64; 3]>,
    /// per layer: [sum of (CPU wall clock when the picks were seen - GPU globaltimer at publish) ns, count]
    pub leg1_ns: Arc<Vec<[std::sync::atomic::AtomicU64; 2]>>,
    /// lookahead: [prefetch calls, calls that got through all their experts, bytes loaded, bytes of the predicted CPU
    /// experts, CPU picks of one-token layers that had a prefetch, of those the prefetched ones]; file
    /// tier: [layer calls with a pick outside the arena, such picks, forward ns of those calls, forward ns of the
    /// others, predicted next-layer experts outside the arena whose pages the cold predictor requested]
    pub la: Arc<[std::sync::atomic::AtomicU64; 11]>,
    /// LUMA_LOOKAHEAD2's per-rank counters (La2)
    pub la2: Arc<La2>,
    /// the server dashboard's per-layer served-from counters: decode picks of layer l by where they were
    /// computed, four wrapping u16 lanes of `served[l]` (lane i at bits 16 i): [GPU-resident, lent tail, CPU from RAM
    /// (arena or file cache), CPU from the file mapping]. Counted locally, one relaxed store per layer job; readers take
    /// lane-wise wrapping deltas at least every 10 s (a lane wraps after 65,536 picks of one layer).
    pub served: Arc<Vec<std::sync::atomic::AtomicU64>>,
}

/// u64 slots next to the flags: GPU publish time (ROUTE + 8), CPU store time (CPU + 8); per-layer GPU-side
/// handoff sums at DIAG + 16 * layer
pub const DIAG: usize = 1 << 20;

pub fn wall_ns() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos() as u64)
}

/// LUMA_LEND: experts GPU0 holds in the prefill buffers' VRAM between prompts (`mask[l][e]`), resident
/// while `on`: the CPU worker skips them then. The GPU side switches them on / off between steps only, with this, and
/// changes `mask` only while `on` is false (the worker reads it only after an Acquire load of `on` that saw true).
pub struct Lent {
    pub on: AtomicBool,
    pub mask: Vec<Vec<AtomicBool>>,
    /// LUMA_G1_LEND: GPU1's lent tail switch and residency mask (independent of GPU0's so short prompts can unpark GPU1 alone)
    pub on1: AtomicBool,
    pub mask1: Vec<Vec<AtomicBool>>,
    /// LUMA_LEND_ADAPT: recent picks per (layer, expert) ([layer * n_experts + e]): every decode pick
    /// (counted here by the worker) and every prefill pass's tokens per expert (prefill_moe; not with LUMA_LEND_PREFILL=0); the GPU side picks the
    /// next tail from them and halves them at each pick. Empty without LUMA_LEND_ADAPT.
    pub recent: Vec<std::sync::atomic::AtomicU32>,
    /// LUMA_TRADE: the same, since the last trades were chosen. Empty without it.
    pub decoded: Vec<std::sync::atomic::AtomicU32>,
}

/// The experts the CPU computes: those in neither GPU's store. LUMA_TRADE changes it, between steps only.
pub struct OnCpu {
    n_experts: usize,
    on: Vec<AtomicBool>,
}

impl OnCpu {
    pub fn new(n_layers: usize, n_experts: usize, on: impl Fn(usize, usize) -> bool) -> OnCpu {
        OnCpu { n_experts, on: (0..n_layers * n_experts).map(|i| AtomicBool::new(on(i / n_experts, i % n_experts))).collect() }
    }
    pub fn get(&self, l: usize, e: usize) -> bool {
        e < self.n_experts && self.on[l * self.n_experts + e].load(Ordering::Relaxed)
    }
    pub fn set(&self, l: usize, e: usize, on: bool) {
        self.on[l * self.n_experts + e].store(on, Ordering::Release);
    }
}

impl Lent {
    /// expert index `i` (layer * n_experts + expert) picked by a decoded token, or one of a prompt's last
    pub fn picked(&self, i: usize) {
        for v in [&self.recent, &self.decoded] {
            if let Some(c) = v.get(i) {
                c.fetch_add(1, Ordering::Relaxed);
            }
        }
    }
    pub fn has(&self, l: usize, e: usize) -> bool {
        self.mask[l][e].load(Ordering::Relaxed)
    }
}

/// A several-token pass's picks. The worker only notes them: which of the pass's tokens are kept is known once it is over,
/// and the picks of the others must not count (`keep`), as if they had never been fed.
pub struct PassPicks {
    top_k: usize,
    n_experts: usize,
    /// [layer][MAXT][top_k] the last pass's
    sel: Vec<AtomicU32>,
    /// [layer * n_experts + expert] kept picks the worker has yet to add to LUMA_ROUTE_COUNTS' (empty without it)
    counts: Vec<AtomicU32>,
}

impl PassPicks {
    pub fn new(n_layers: usize, n_experts: usize, top_k: usize) -> PassPicks {
        let zeros = |n: usize| (0..n).map(|_| AtomicU32::new(0)).collect();
        PassPicks { top_k, n_experts, sel: zeros(n_layers * MAXT * top_k), counts: zeros(if route_counts_file().is_some() { n_layers * n_experts } else { 0 }) }
    }
    fn note(&self, l: usize, sel: &[i32]) {
        for (a, &e) in self.sel[l * MAXT * self.top_k..].iter().zip(sel) {
            a.store(e as u32, Ordering::Relaxed);
        }
    }
    /// Counts the picks of the last pass's first `keep` tokens, in `lent`'s counts and LUMA_ROUTE_COUNTS
    pub fn keep(&self, keep: usize, lent: Option<&Lent>) {
        for (l, sel) in self.sel.chunks(MAXT * self.top_k).enumerate() {
            for e in sel[..keep * self.top_k].iter().map(|e| l * self.n_experts + e.load(Ordering::Relaxed) as usize) {
                if let Some(x) = lent {
                    x.picked(e);
                }
                if let Some(c) = self.counts.get(e) {
                    c.fetch_add(1, Ordering::Relaxed);
                }
            }
        }
    }
}

/// LUMA_ROUTE_COUNTS=<file>: count every decode pick per (layer, expert) and rewrite <file> every
/// 512 tokens as [[layer, expert, picks], ...] hottest first (the expert-rank.json format)
fn route_counts_file() -> Option<std::path::PathBuf> {
    std::env::var_os("LUMA_ROUTE_COUNTS").filter(|v| !v.is_empty()).map(std::path::PathBuf::from)
}

impl CpuWorker {
    /// `on_cpu`: the CPU computes expert e of layer l (not resident on a GPU), unless `lent` has it on GPU0.
    /// One exchange per server decode slot, each with its own sequence: whichever slot's layer is
    /// published next is served (round robin).
    #[allow(clippy::too_many_arguments)]
    pub fn spawn(m: &'static Model, xchs: Vec<Arc<Xch>>, on_cpu: Arc<OnCpu>, lent: Option<Arc<Lent>>, picks: Arc<PassPicks>, top_k: usize, arena: Option<&'static crate::experts::Arena>, fcache: Option<&'static crate::fcache::FileCache>) -> CpuWorker {
        let stop = Arc::new(AtomicBool::new(false));
        let busy_ns = Arc::new(std::sync::atomic::AtomicU64::new(0));
        let fwd_bytes = Arc::new(std::sync::atomic::AtomicU64::new(0));
        let split_ns: Arc<[std::sync::atomic::AtomicU64; 3]> = Arc::new(Default::default());
        let leg1_ns: Arc<Vec<[std::sync::atomic::AtomicU64; 2]>> = Arc::new((0..m.cfg.n_layers).map(|_| Default::default()).collect());
        let la: Arc<[std::sync::atomic::AtomicU64; 11]> = Arc::new(Default::default());
        let la_w = la.clone();
        let la2: Arc<La2> = Arc::new(Default::default());
        let la2_w = la2.clone();
        let served: Arc<Vec<std::sync::atomic::AtomicU64>> = Arc::new((0..m.cfg.n_layers).map(|_| Default::default()).collect());
        let served_w = served.clone();
        let fwd_bytes_w = fwd_bytes.clone();
        let (st, busy, split, leg1) = (stop.clone(), busy_ns.clone(), split_ns.clone(), leg1_ns.clone());
        // LUMA_COLD_PRED (default on with the lookahead and an arena; 0 off): a helper thread requests the
        // pages of the next layer's predicted CPU experts that are outside the arena (the first cold_pred_k() predicted)
        // as soon as GPU0 publishes the prediction (right after this layer's route), so their NVMe reads run during this
        // layer's forward instead of starting when their own route arrives (they still are then, for the picks it
        // missed: prefetch_file below)
        let has_cold = (0..m.cfg.n_layers).any(|l| (0..m.cfg.n_experts).any(|e| on_cpu.get(l, e) && arena.is_some_and(|a| a.get(l, e).is_none())));
        let cold_pred = arena.is_some()
            && has_cold
            && std::env::var("LUMA_LOOKAHEAD").map_or(true, |v| v != "0")
            && std::env::var("LUMA_COLD_PRED").map_or(true, |v| v != "0");
        let pred_tx = cold_pred.then(|| {
            let (tx, rx) = std::sync::mpsc::channel::<(usize, u32, usize, usize)>();
            let (xchs, on_cpu, lent, st, la) = (xchs.clone(), on_cpu.clone(), lent.clone(), stop.clone(), la.clone());
            std::thread::Builder::new()
                .name("cold-pred".into())
                .spawn(move || {
                    crate::cpu::pool::pin_to_set(crate::cpu::pool::cold_cpus());
                    // (slot, the layer's seq, layer): wait for the prediction GPU0 publishes at that seq, unless the slot's
                    // next route comes first (nothing to gain then)
                    while let Ok((k, seq, l, nt)) = rx.recv() {
                        let xch: &Xch = &xchs[k];
                        let ok = loop {
                            if xch.flag(PRED).load(Ordering::Acquire) == seq {
                                break true;
                            }
                            if xch.flag(ROUTE).load(Ordering::Relaxed) > seq || st.load(Ordering::Relaxed) {
                                break false;
                            }
                            std::hint::spin_loop();
                        };
                        if !ok {
                            continue;
                        }
                        let kread = if nt > 1 { (nt * cold_pred_k()).min(PRED_ROWS_K) } else { cold_pred_k() };
                        let ids: Vec<i32> = unsafe { std::slice::from_raw_parts(xch.at::<i32>(PRED + 64), kread) }.iter().copied().filter(|&e| e >= 0).collect();
                        let lent_n = lent.as_ref().filter(|x| x.on.load(Ordering::Acquire)).map(|x| &x.mask[l + 1]);
                        let cold: Vec<usize> = ids
                            .iter()
                            .map(|&e| e as usize)
                            .filter(|&e| on_cpu.get(l + 1, e) && !lent_n.is_some_and(|mk| mk[e].load(Ordering::Relaxed)))
                            .filter(|&e| arena.is_some_and(|a| a.get(l + 1, e).is_none()) && !fcache.is_some_and(|f| f.get(l + 1, e).is_some()))
                            .collect();
                        la[10].fetch_add(cold.len() as u64, Ordering::Relaxed);
                        crate::experts::prefetch_file(cold.iter().flat_map(|&e| {
                            let x = &m.layers[l + 1].experts[e];
                            [x.gate.bytes(), x.up.bytes(), x.down.bytes()]
                        }));
                    }
                })
                .expect("spawn cold-pred");
            tx
        });
        // spawn returns once the worker has its resident tails: their reads belong to the model load, not to
        // the first prefill (in a luma gen on a 70K prompt they overlapped it: 34-47 s against 33-35 s without them)
        let (ready_tx, ready_rx) = std::sync::mpsc::channel::<()>();
        let handle = std::thread::Builder::new()
            .name("cpu-experts".into())
            .spawn(move || {
                // a panic here would leave the GPU waiting on the CPU flag forever: abort instead, as cpu/pool.rs's workers do
                struct AbortOnPanic;
                impl Drop for AbortOnPanic {
                    fn drop(&mut self) {
                        if std::thread::panicking() {
                            eprintln!("cpu-experts worker panicked");
                            std::process::abort();
                        }
                    }
                }
                let _abort = AbortOnPanic;
                pin_to(crate::cpu::pool::worker_cpu());
                // 14 threads on CPUs 0-13 (P-cores 0-6): 24 ms/token of CPU experts vs 30 with 8 threads (measured on the
                // 1017 quant); CPUs 14-15 stay for the thread issuing GPU work and helpers. LUMA_CPU_THREADS overrides.
                // Spin 50 ms between jobs (decode layers come every ~1 ms), then sleep so prefill gets the cores.
                let n = std::env::var("LUMA_CPU_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(p_cores().len()).min(p_cores().len());
                let mut cm = CpuMoe::new(Pool::new(&p_cores()[..n], Duration::from_millis(50)));
                let nl = m.cfg.n_layers;
                let d = m.cfg.dim;
                // LUMA_COLD_TAILS (default on with an arena; 0 off): resident copies of the suh | svh tails of
                // the T16-layout matrices of every CPU expert outside the arena ([gate | up | down], 2 (dim + inter) bytes
                // each), read here once: the forward's activation prep and post steps never wait on the GGUF mapping for
                // them (each sits after its matrix's trellis, the last part a readahead of the matrix reaches). Every
                // tail's pages are requested first (MADV_WILLNEED of just their range: one deep queue of ~15 KB reads),
                // then copied; touching them cold would fault one at a time, each with a 128 KB read-around.
                let ne = m.cfg.n_experts;
                let tl = 2 * (d + m.cfg.inter);
                let tail_of = |r: usize, mat: &'static crate::model::Mat| -> Option<&'static [u8]> {
                    let k2 = crate::t16::k2(mat.ty)?;
                    let (k, n) = if r < 2 { (d, m.cfg.inter) } else { (m.cfg.inter, d) };
                    Some(&mat.bytes()[crate::t16::trellis_bytes(k2, k, n)..][..tl])
                };
                let t_tails = std::time::Instant::now();
                let tails: Vec<Option<Box<[u8]>>> = match arena.filter(|_| std::env::var("LUMA_COLD_TAILS").map_or(true, |v| v != "0")) {
                    None => vec![],
                    Some(a) => {
                        let cold = |i: usize| on_cpu.get(i / ne, i % ne) && a.get(i / ne, i % ne).is_none();
                        for i in (0..nl * ne).filter(|&i| cold(i)) {
                            let x = &m.layers[i / ne].experts[i % ne];
                            for (r, mat) in [&x.gate, &x.up, &x.down].into_iter().enumerate() {
                                if let Some(t) = tail_of(r, mat) {
                                    crate::experts::will_need(t);
                                }
                            }
                        }
                        (0..nl * ne)
                            .map(|i| {
                                let x = &m.layers[i / ne].experts[i % ne];
                                cold(i).then(|| {
                                    let mut b = vec![0u8; 3 * tl];
                                    for (r, mat) in [&x.gate, &x.up, &x.down].into_iter().enumerate() {
                                        if let Some(t) = tail_of(r, mat) {
                                            b[r * tl..(r + 1) * tl].copy_from_slice(t);
                                        }
                                    }
                                    b.into_boxed_slice()
                                })
                            })
                            .collect()
                    }
                };
                let ntails = tails.iter().flatten().count();
                if ntails > 0 {
                    eprintln!("cold tails: {ntails} experts outside the arena, {:.1} MB resident, read in {:.1} s", (ntails * 3 * tl) as f64 / 1e6, t_tails.elapsed().as_secs_f64());
                }
                let _ = ready_tx.send(());
                let mut seqs = vec![0u32; xchs.len()];
                let mut next = 0usize;
                // LUMA_XCH_ZCOPY (default; =0 old copies): read x / sel / wts directly from mapped HostBuf and
                // accumulate directly into xch.y_cpu(nt) when neither LUMA_DEFER nor LUMA_XCAP is active.
                let zcopy = std::env::var("LUMA_XCH_ZCOPY").map_or(true, |v| v != "0");
                let mut x = vec![0f32; d];
                let mut y = vec![0f32; d];
                let mut sel_buf: Vec<i32> = Vec::with_capacity(MAXT * top_k);
                let mut wts_buf: Vec<f32> = Vec::with_capacity(MAXT * top_k);
                let mut experts: Vec<usize> = Vec::with_capacity(MAXT * top_k);
                let mut w: Vec<f32> = Vec::with_capacity(MAXT * top_k * MAXT);
                let mut dexperts: Vec<usize> = Vec::with_capacity(top_k);
                let mut dw: Vec<f32> = Vec::with_capacity(top_k);
                let mut slot_buf: Vec<Option<[&'static [u8]; 3]>> = Vec::with_capacity(MAXT * top_k);
                let mut ex_buf: Vec<ExpertW<'_>> = Vec::with_capacity(MAXT * top_k);
                let mut t_done = std::time::Instant::now();
                // profiling only (LUMA_CPU_NOOP=1, nothing else): skip the CPU experts to time the bare handoff (wrong output)
                let noop = std::env::var("LUMA_CPU_NOOP").is_ok_and(|v| v == "1");
                if noop {
                    eprintln!("warning: LUMA_CPU_NOOP=1: CPU experts skipped (profiling only, wrong output)");
                }
                // lookahead (default; LUMA_LOOKAHEAD=0 off): after a layer, prefetch the next layer's predicted CPU experts (published by
                // the GPU at PRED) into L2/L3 until that layer's real route arrives
                let lookahead = std::env::var("LUMA_LOOKAHEAD").map_or(true, |v| v != "0");
                // (slot, sequence number) of the layer the last prefetch was for, and its experts
                let mut pred: (usize, u32, Vec<usize>) = (usize::MAX, 0, vec![]);
                // layers whose CPU calls run forward_t16 (any T16 matrix among their experts): the prefetch's unit sizes
                let t16_layer: Vec<bool> = m.layers.iter().map(|ly| ly.experts.iter().any(|x| crate::t16::k2(x.gate.ty).is_some() || crate::t16::k2(x.down.ty).is_some())).collect();
                let route_counts = route_counts_file();
                let ne = m.cfg.n_experts;
                let mut counts = vec![0u64; if route_counts.is_some() { nl * ne } else { 0 }];
                // `served`'s lanes, per layer (the worker's own copy: stored, never read back)
                let mut served_l = vec![[0u16; 4]; nl];
                // LUMA_ROUTE_TRACE=<prefix>: every decode handoff appended to <prefix>.dec as
                // [u64 unix ns][u8 layer][u8 tokens][tokens * top_k u16 picks] (prefill counts: <prefix>.pre, prefill.rs)
                let mut trace = std::env::var_os("LUMA_ROUTE_TRACE").filter(|v| !v.is_empty()).and_then(|p| {
                    std::fs::OpenOptions::new().create(true).append(true).open(format!("{}.dec", p.to_string_lossy())).ok().map(std::io::BufWriter::new)
                });
                // [pred] LUMA_XCAP=<file>: every layer job's picks and CPU-expert input (the layer's FFN input), appended as
                // [u8 layer][u8 tokens][tokens * top_k u16 picks][tokens * dim f16]: the lookahead predictor study's data
                let mut xcap = std::env::var_os("LUMA_XCAP").filter(|v| !v.is_empty()).and_then(|p| std::fs::OpenOptions::new().create(true).append(true).open(p).ok().map(std::io::BufWriter::new));
                // an existing file is the history so far: counting continues from it (rankings follow the usage)
                if let Some(v) = route_counts.as_ref().and_then(|p| std::fs::read(p).ok()).and_then(|b| serde_json::from_slice::<Vec<(usize, usize, u64)>>(&b).ok()) {
                    for (l, e, n) in v {
                        if l < nl && e < ne {
                            counts[l * ne + e] = n;
                        }
                    }
                }
                let spin_for = Duration::from_millis(std::env::var("LUMA_WORKER_SPIN_MS").ok().and_then(|v| v.parse().ok()).unwrap_or(50));
                loop {
                    // the first slot, from `next` on, whose next layer is published
                    let n = xchs.len();
                    // spin for the next layer (they come every ~0.6 ms in decode); after LUMA_WORKER_SPIN_MS
                    // (default 50) with none, poll every millisecond instead: the idle server no longer holds a core at
                    // 100%, and the first layer after a pause starts at most ~1 ms late
                    let (mut spins, mut sleeping, idle0) = (0u32, false, std::time::Instant::now());
                    let k = loop {
                        if let Some(k) = (0..n).map(|i| (next + i) % n).find(|&k| xchs[k].flag(ROUTE).load(Ordering::Acquire) > seqs[k]) {
                            break k;
                        }
                        if st.load(Ordering::Relaxed) {
                            return;
                        }
                        if sleeping {
                            std::thread::sleep(Duration::from_millis(1));
                        } else {
                            std::hint::spin_loop();
                            spins = spins.wrapping_add(1);
                            sleeping = spins % 4096 == 0 && idle0.elapsed() >= spin_for;
                        }
                    };
                    next = (k + 1) % n;
                    let xch: &Xch = &xchs[k];
                    seqs[k] += 1;
                    let seq = seqs[k];
                    let l = (seq as usize - 1) % nl;
                    let t0 = std::time::Instant::now();
                    let gp = unsafe { std::ptr::read_volatile(xch.at::<u64>(ROUTE + 8)) };
                    leg1[l][0].fetch_add(wall_ns().wrapping_sub(gp), Ordering::Relaxed);
                    leg1[l][1].fetch_add(1, Ordering::Relaxed);
                    split[0].fetch_add((t0 - t_done).as_nanos() as u64, Ordering::Relaxed);
                    let nt = xch.ntok().clamp(1, MAXT);
                    if let Some(tx) = pred_tx.as_ref().filter(|_| l + 1 < nl) {
                        let _ = tx.send((k, seq, l, nt));
                    }
                    // LUMA_DEFER: a one-token pass GPU0 runs deferred (it published 1 | NTOK_DEFER)
                    let defer_rank = if nt == 1 && xch.deferred() { defer() } else { None };
                    let use_zcopy = zcopy && defer_rank.is_none() && xcap.is_none();
                    let (xin, sel, wts): (&[f32], &[i32], &[f32]) = if use_zcopy {
                        (xch.x(nt), xch.sel(nt * top_k), xch.wts(nt * top_k))
                    } else {
                        x.resize(nt * d, 0.0);
                        y.resize(nt * d, 0.0);
                        x.copy_from_slice(xch.x(nt));
                        sel_buf.clear();
                        sel_buf.extend_from_slice(xch.sel(nt * top_k));
                        wts_buf.clear();
                        wts_buf.extend_from_slice(xch.wts(nt * top_k));
                        (&x, &sel_buf, &wts_buf)
                    };
                    if let Some(f) = xcap.as_mut() {
                        use std::io::Write;
                        let mut rec = Vec::with_capacity(2 + 2 * sel.len() + 2 * xin.len());
                        rec.extend_from_slice(&[l as u8, nt as u8]);
                        for &e in sel {
                            rec.extend_from_slice(&(e as u16).to_le_bytes());
                        }
                        for &v in xin.iter() {
                            rec.extend_from_slice(&half::f16::from_f32(v).to_le_bytes());
                        }
                        let _ = f.write_all(&rec);
                    }
                    if let Some(f) = trace.as_mut() {
                        use std::io::Write;
                        let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos() as u64);
                        let mut rec = Vec::with_capacity(10 + 2 * sel.len());
                        rec.extend_from_slice(&now.to_le_bytes());
                        rec.extend_from_slice(&[l as u8, nt as u8]);
                        for &e in sel {
                            rec.extend_from_slice(&(e as u16).to_le_bytes());
                        }
                        let _ = f.write_all(&rec);
                        if l == nl - 1 {
                            let _ = f.flush();
                        }
                    }
                    // (a several-token pass's are counted once it is known which of its tokens are kept)
                    if nt > 1 {
                        picks.note(l, sel);
                    }
                    if let Some(path) = &route_counts {
                        for &e in sel.iter().filter(|_| nt == 1) {
                            counts[l * ne + e as usize] += 1;
                        }
                        for (n, c) in counts[l * ne..(l + 1) * ne].iter_mut().zip(&picks.counts[l * ne..]) {
                            *n += c.swap(0, Ordering::Relaxed) as u64;
                        }
                        if l == nl - 1 && seq as usize % (512 * nl) == 0 {
                            let mut v: Vec<(usize, usize, u64)> = (0..nl * ne).map(|i| (i / ne, i % ne, counts[i])).collect();
                            v.sort_by(|a, b| b.2.cmp(&a.2));
                            // written whole, then renamed over the file: a crash mid-write leaves the previous counts
                            // (a truncated file would not parse, and the next run would count from zero)
                            let mut tmp = path.clone().into_os_string();
                            tmp.push(".tmp");
                            if std::fs::write(&tmp, serde_json::to_vec(&v).unwrap_or_default()).is_ok() {
                                let _ = std::fs::rename(&tmp, path);
                            }
                        }
                    }
                    // distinct CPU-side experts over the tokens, with per-token weights (0 = not routed there)
                    experts.clear();
                    w.clear();
                    dexperts.clear();
                    dw.clear();
                    // LUMA_LEND / LUMA_G1_LEND: the lent experts are GPU0's / GPU1's while switched on (read once per layer job)
                    let lent_l = lent.as_ref().filter(|x| x.on.load(Ordering::Acquire)).map(|x| &x.mask[l]);
                    let lent1_l = lent.as_ref().filter(|x| x.on1.load(Ordering::Acquire)).map(|x| &x.mask1[l]);
                    // LUMA_LEND_ADAPT: every pick of this layer counted for the next tail
                    if let Some(x) = lent.as_ref().filter(|_| nt == 1) {
                        for &e in sel {
                            x.picked(l * ne + e as usize);
                        }
                    }
                    // the dashboard's served-from count of this job: GPU-resident, lent, CPU picks
                    let mut tier = [0u16; 3];
                    for t in 0..nt {
                        let mut at = 0;
                        for j in 0..top_k {
                            let e = sel[t * top_k + j] as usize;
                            if !on_cpu.get(l, e) {
                                tier[0] += 1;
                                continue;
                            }
                            if lent_l.is_some_and(|m| m[e].load(Ordering::Relaxed)) || lent1_l.is_some_and(|m| m[e].load(Ordering::Relaxed)) {
                                tier[1] += 1;
                                continue;
                            }
                            tier[2] += 1;
                            // LUMA_FCACHE_GB: a file-tier pick counts toward the cache's next re-pick
                            if let Some(f) = fcache {
                                f.count(l, e);
                            }
                            // picks are in router rank order (router_topk_warp); nt == 1 here: each expert once
                            if defer_rank.is_some_and(|r| j >= r) {
                                dexperts.push(e);
                                dw.push(wts[j]);
                                continue;
                            }
                            merge_pick(&mut experts, &mut w, nt, t, &mut at, e, wts[t * top_k + j]);
                        }
                    }
                    // LUMA_LANE: this layer's plan for GPU0's lane, published for every one-token layer (the lane's
                    // kernels wait for it): the last expert in the CPU's order, as many blocks as the table gives this
                    // expert count, if it is an EXL3 expert in the arena; else none. A several-token pass: none either
                    // where two tokens picked the same CPU expert (lane_plan_rows)
                    let mut lane_job: Option<crate::cpu::moe::Lane> = None;
                    if let Some(table) = lane().filter(|_| xch.lane_job()) {
                        let pl = xch.at::<u32>(LANE_PLAN);
                        let nb = m.cfg.inter / 256;
                        let span2 = LANE_SPAN2_ACTIVE.load(Ordering::Relaxed);
                        let shared = nt > 1 && (experts.len() < tier[2] as usize || experts.iter().enumerate().any(|(i, e)| experts[..i].contains(e)));
                        let blocks = if shared { 0 } else { table[experts.len().min(7)] };
                        let pick = (blocks > 0).then(|| *experts.last().unwrap()).and_then(|e| arena.and_then(|a| a.get(l, e)).map(|s| (e, s)));
                        let mut nblk = 0;
                        if let Some((e, [g, u, _])) = pick {
                            let x = &m.layers[l].experts[e];
                            let k2s = (crate::t16::k2(x.gate.ty), crate::t16::k2(x.up.ty));
                            if let (Some(kg @ 3..=6), Some(ku @ 3..=6), true, true) = (k2s.0, k2s.1, crate::t16::mul1(x.gate.ty), crate::t16::mul1(x.up.ty)) {
                                let (dev, host) = (LANE_ARENA_DEV.load(Ordering::Relaxed), arena.unwrap().buf.host_ptr() as u64);
                                if dev != 0 {
                                    nblk = blocks.min(nb);
                                    let mut b0_2 = nb;
                                    if span2 && blocks > nb && nblk == nb && experts.len() >= 2 {
                                        let e2 = experts[experts.len() - 2];
                                        if arena.and_then(|a| a.get(l, e2)).is_some() {
                                            let x2 = &m.layers[l].experts[e2];
                                            let k2s2 = (crate::t16::k2(x2.gate.ty), crate::t16::k2(x2.up.ty));
                                            if let (Some(3..=6), Some(3..=6), true, true) = (k2s2.0, k2s2.1, crate::t16::mul1(x2.gate.ty), crate::t16::mul1(x2.up.ty)) {
                                                let nblk2 = (blocks - nb).min(nb);
                                                b0_2 = nb - nblk2;
                                            }
                                        }
                                    }
                                    unsafe {
                                        std::ptr::write_volatile(pl.add(2), (nb - nblk) as u32);
                                        std::ptr::write_volatile(pl.add(3), kg as u32);
                                        std::ptr::write_volatile(pl.add(4), ku as u32);
                                        std::ptr::write_volatile(pl.add(6) as *mut u64, dev + (g.as_ptr() as u64 - host));
                                        std::ptr::write_volatile(pl.add(8) as *mut u64, dev + (u.as_ptr() as u64 - host));
                                    }
                                    lane_job = Some(crate::cpu::moe::Lane { flag: xch.flag(LANE) as *const AtomicU32, seq, b0: nb - nblk, b0_2, out: xch.at::<f32>(lane_out_off(d)) as *const f32, check: lane_check() });
                                }
                            }
                        }
                        unsafe { std::ptr::write_volatile(pl.add(1), nblk as u32) };
                        xch.flag(LANE_PLAN).store(seq, Ordering::Release);
                    }
                    if nt == 1 && pred.0 == k && pred.1 == seq {
                        let picks = experts.iter().chain(&dexperts);
                        la_w[4].fetch_add(picks.clone().count() as u64, Ordering::Relaxed);
                        la_w[5].fetch_add(picks.filter(|e| pred.2.contains(e)).count() as u64, Ordering::Relaxed);
                        // LUMA_LOOKAHEAD2: both predictions' CPU-computed experts (the prefetch's filter), rank
                        // by rank, against this route's CPU picks
                        if lookahead2() > 0 && xch.flag(PRED2).load(Ordering::Acquire) == seq - 1 {
                            let lent_l = lent.as_ref().filter(|x| x.on.load(Ordering::Acquire)).map(|x| &x.mask[l]);
                            let lent1_l = lent.as_ref().filter(|x| x.on1.load(Ordering::Acquire)).map(|x| &x.mask1[l]);
                            let p2: Vec<usize> = unsafe { std::slice::from_raw_parts(xch.at::<i32>(PRED2 + 64), lookahead_k()) }
                                .iter()
                                .map(|&e| e as usize)
                                .filter(|&e| on_cpu.get(l, e) && !lent_l.is_some_and(|m| m[e].load(Ordering::Relaxed)) && !lent1_l.is_some_and(|m| m[e].load(Ordering::Relaxed)) && arena.is_some_and(|a| a.get(l, e).is_some()))
                                .collect();
                            for (j, p) in [&pred.2, &p2].into_iter().enumerate() {
                                for (r, e) in p.iter().take(8).enumerate() {
                                    la2_w[j][r][0].fetch_add(1, Ordering::Relaxed);
                                    la2_w[j][r][1].fetch_add(experts.iter().chain(&dexperts).any(|x| x == e) as u64, Ordering::Relaxed);
                                }
                            }
                        }
                    }
                    if use_zcopy {
                        xch.y_cpu(nt).fill(0.0);
                    } else {
                        y.fill(0.0);
                    }
                    let tf = std::time::Instant::now();
                    split[1].fetch_add((tf - t0).as_nanos() as u64, Ordering::Relaxed);
                    // the next layer's prefetch plan from its published prediction: the predicted experts the
                    // CPU computes (not GPU0's, not lent, in the arena) as (ids, [gate, up, down], T16 kinds, forward_t16 call)
                    let is16 = |ty| crate::t16::k2(ty).is_some();
                    // the predicted layer: the next one, or after the last layer (LUMA_L0_PRED) the next step's layer 0
                    let ln = (l + 1) % nl;
                    let plan_of = |ids: &[i32]| -> (Vec<usize>, crate::cpu::moe::PfPlan<'static>) {
                        let lent_n = lent.as_ref().filter(|x| x.on.load(Ordering::Acquire)).map(|x| &x.mask[ln]);
                        let lent1_n = lent.as_ref().filter(|x| x.on1.load(Ordering::Acquire)).map(|x| &x.mask1[ln]);
                        let ids: Vec<usize> = ids
                            .iter()
                            .map(|&e| e as usize)
                            .filter(|&e| on_cpu.get(ln, e) && !lent_n.is_some_and(|m| m[e].load(Ordering::Relaxed)) && !lent1_n.is_some_and(|m| m[e].load(Ordering::Relaxed)) && (arena.is_some_and(|a| a.get(ln, e).is_some()) || fcache.is_some_and(|f| f.get(ln, e).is_some())))
                            .collect();
                        // LUMA_FCACHE_GB: cached file-tier experts are prefetched from their slots like arena ones
                        let (exps, kinds): (Vec<[&'static [u8]; 3]>, Vec<(bool, bool)>) = ids
                            .iter()
                            .filter_map(|&e| arena.and_then(|a| a.get(ln, e)).or_else(|| fcache.and_then(|f| f.get(ln, e))).map(|s| (s, (is16(m.layers[ln].experts[e].gate.ty), is16(m.layers[ln].experts[e].down.ty)))))
                            .unzip();
                        (ids, (exps, kinds, t16_layer[ln]))
                    };
                    // LUMA_PF_EARLY: the plan as soon as GPU0 published this layer's prediction (forward_t16's idle
                    // workers poll it)
                    let early_fn = || -> Option<crate::cpu::moe::PfPlan<'static>> {
                        (xch.flag(PRED).load(Ordering::Acquire) == seq).then(|| plan_of(unsafe { std::slice::from_raw_parts(xch.at::<i32>(PRED + 64), lookahead_k()) }).1)
                    };
                    let early: Option<&crate::cpu::moe::EarlyFn<'_, 'static>> = (lookahead && nt == 1 && l + 1 < nl && crate::cpu::moe::pf_early()).then_some(&early_fn);
                    // y = the experts' weighted sum (y zeroed by the caller); returns how many were read from the file mapping
                    let run = |cm: &mut CpuMoe, experts: &[usize], w: &[f32], xin: &[f32], yout: &mut [f32], early: Option<&crate::cpu::moe::EarlyFn<'_, 'static>>, slot_buf: &mut Vec<Option<[&'static [u8]; 3]>>, ex_buf: &mut Vec<_>| -> usize {
                        if experts.is_empty() || noop {
                            return 0;
                        }
                        // experts outside the arena are read from the GGUF mapping: request all their pages at once
                        // LUMA_FCACHE_GB: an expert in the file cache is read from its slot (its tails too)
                        slot_buf.clear();
                        slot_buf.extend(experts.iter().map(|&e| {
                            arena.and_then(|a| a.get(l, e)).or_else(|| {
                                let f = fcache?;
                                let s = f.get(l, e);
                                f.served(s.is_some());
                                s
                            })
                        }));
                        let cold = slot_buf.iter().filter(|s| s.is_none()).count();
                        crate::experts::prefetch_file(experts.iter().zip(slot_buf.iter()).filter(|(_, s)| s.is_none()).map(|(&e, _)| e).flat_map(|e| {
                            let x = &m.layers[l].experts[e];
                            [x.gate.bytes(), x.up.bytes(), x.down.bytes()]
                        }));
                        ex_buf.clear();
                        ex_buf.extend(experts.iter().zip(slot_buf.iter()).map(|(&e, slot)| {
                            let x = &m.layers[l].experts[e];
                            match *slot {
                                Some([g, u, dn]) => ExpertW { gu: x.gate.ty, gate: g, up: u, dn: x.down.ty, down: dn, tails: crate::cpu::moe::NO_TAILS },
                                None => {
                                    let t: [&[u8]; 3] = match tails.get(l * ne + e).and_then(|t| t.as_deref()) {
                                        Some(b) => std::array::from_fn(|r| {
                                            let ty = if r < 2 { x.gate.ty } else { x.down.ty };
                                            if crate::t16::k2(ty).is_some() { &b[r * tl..(r + 1) * tl] } else { &[] }
                                        }),
                                        None => crate::cpu::moe::NO_TAILS,
                                    };
                                    ExpertW { gu: x.gate.ty, gate: x.gate.bytes(), up: x.up.bytes(), dn: x.down.ty, down: x.down.bytes(), tails: t }
                                }
                            }
                        }));
                        let tf = std::time::Instant::now();
                        cm.forward_early(ex_buf, d, xin, nt, w, yout, early);
                        fwd_bytes_w.fetch_add(ex_buf.iter().map(|e| e.bytes() as u64).sum::<u64>(), Ordering::Relaxed);
                        let ns = tf.elapsed().as_nanos() as u64;
                        split[2].fetch_add(ns, Ordering::Relaxed);
                        if cold > 0 {
                            la_w[6].fetch_add(1, Ordering::Relaxed);
                            la_w[7].fetch_add(cold as u64, Ordering::Relaxed);
                            la_w[8].fetch_add(ns, Ordering::Relaxed);
                        } else {
                            la_w[9].fetch_add(ns, Ordering::Relaxed);
                        }
                        cold
                    };
                    // LUMA_LANE: the forward leaves the plan's blocks of its last expert to GPU0 and finishes them
                    cm.lane = lane_job;
                    let mut cold = if use_zcopy {
                        run(&mut cm, &experts, &w, xin, xch.y_cpu(nt), early, &mut slot_buf, &mut ex_buf)
                    } else {
                        let c = run(&mut cm, &experts, &w, xin, &mut y, early, &mut slot_buf, &mut ex_buf);
                        xch.y_cpu(nt).copy_from_slice(&y);
                        c
                    };
                    cm.lane = None;
                    unsafe { std::ptr::write_volatile(xch.at::<u64>(CPU + 8), wall_ns()) };
                    xch.flag(CPU).store(seq, Ordering::Release);
                    if defer_rank.is_some() {
                        // the deferred experts, while GPU0 goes on with the next layer (combine_defer adds them there)
                        y.fill(0.0);
                        cold += run(&mut cm, &dexperts, &dw, &x, &mut y, None, &mut slot_buf, &mut ex_buf);
                        let off = y_def_off(l % 2, d);
                        unsafe { std::slice::from_raw_parts_mut(xch.at::<f32>(off), d) }.copy_from_slice(&y);
                        xch.flag(CPUD).store(seq, Ordering::Release);
                    }
                    // the dashboard's served-from lanes of this layer (file picks: experts read from the mapping)
                    let sl = &mut served_l[l];
                    let file = cold.min(tier[2] as usize) as u16;
                    for (i, add) in [tier[0], tier[1], tier[2] - file, file].into_iter().enumerate() {
                        sl[i] = sl[i].wrapping_add(add);
                    }
                    served_w[l].store(sl.iter().enumerate().fold(0u64, |a, (i, &v)| a | (v as u64) << (16 * i)), Ordering::Relaxed);
                    // if this forward ended before the GPU published the next layer's prediction, wait for it
                    // (or for the next route, which ends the window anyway); the wait counts as idle, not busy
                    let tw = std::time::Instant::now();
                    let pred_out = lookahead
                        && (l + 1 < nl || l0_pred())
                        && loop {
                            if xch.flag(PRED).load(Ordering::Acquire) == seq {
                                break true;
                            }
                            if xch.flag(ROUTE).load(Ordering::Relaxed) > seq || (0..n).any(|j| j != k && xchs[j].flag(ROUTE).load(Ordering::Relaxed) > seqs[j]) || st.load(Ordering::Relaxed) {
                                break false;
                            }
                            std::hint::spin_loop();
                        };
                    let waited = tw.elapsed();
                    if pred_out {
                        let kread = if nt > 1 { PRED_ROWS_K } else { lookahead_k() };
                        let ids: Vec<i32> = unsafe { std::slice::from_raw_parts(xch.at::<i32>(PRED + 64), kread) }.iter().copied().filter(|&e| e >= 0).collect();
                        let (ids, (exps, kinds, t16_call)) = plan_of(&ids);
                        // LUMA_LOOKAHEAD2=2: the later prediction, where the GPU publishes one for this layer
                        let use2 = lookahead2() == 2 && !m.cfg.engram_layers.contains(&(l + 1));
                        let pred2_in = || xch.flag(PRED2).load(Ordering::Acquire) == seq;
                        // until this slot's next layer is published, or another slot's (it waits on us)
                        let seqs = &seqs;
                        let busy = || xch.flag(ROUTE).load(Ordering::Relaxed) > seq || (0..n).any(|j| j != k && xchs[j].flag(ROUTE).load(Ordering::Relaxed) > seqs[j]);
                        let (mut used_ids, mut bytes) = (ids, exps.iter().map(|s| s.iter().map(|b| b.len() as u64).sum::<u64>()).sum::<u64>());
                        let (mut got, mut done) = (0, true);
                        if !exps.is_empty() && !(use2 && pred2_in()) {
                            let stop = || busy() || (use2 && pred2_in());
                            (got, done) = cm.prefetch(&exps, &kinds, t16_call, d, m.cfg.inter, &stop);
                        }
                        if use2 && !busy() {
                            // the first pass stopped for it (or ran out): wait for it while the window lasts, then go on with it
                            while !pred2_in() && !busy() && !st.load(Ordering::Relaxed) {
                                std::hint::spin_loop();
                            }
                            if pred2_in() {
                                let ids2: Vec<i32> = unsafe { std::slice::from_raw_parts(xch.at::<i32>(PRED2 + 64), lookahead_k()) }.to_vec();
                                let (ids2, (exps2, kinds2, t16_call2)) = plan_of(&ids2);
                                if !exps2.is_empty() {
                                    let (g2, d2) = cm.prefetch(&exps2, &kinds2, t16_call2, d, m.cfg.inter, &busy);
                                    (got, done) = (got + g2, d2);
                                    bytes = exps2.iter().map(|s| s.iter().map(|b| b.len() as u64).sum::<u64>()).sum();
                                }
                                used_ids = ids2;
                            }
                        }
                        if bytes > 0 {
                            la_w[0].fetch_add(1, Ordering::Relaxed);
                            la_w[1].fetch_add(done as u64, Ordering::Relaxed);
                            la_w[2].fetch_add(got, Ordering::Relaxed);
                            la_w[3].fetch_add(bytes, Ordering::Relaxed);
                            pred = (k, seq + 1, used_ids);
                        }
                    }
                    t_done = std::time::Instant::now();
                    // LUMA_FCACHE_GB: this job (and anything it read from the cache) is done
                    if let Some(f) = fcache {
                        f.jobs.fetch_add(1, Ordering::Release);
                    }
                    busy.fetch_add((t_done - t0).saturating_sub(waited).as_nanos() as u64, Ordering::Relaxed);
                    split[0].fetch_add(waited.as_nanos() as u64, Ordering::Relaxed);
                }
            })
            .expect("spawn cpu-experts");
        let _ = ready_rx.recv();
        CpuWorker { stop, handle: Some(handle), busy_ns, split_ns, leg1_ns, fwd_bytes, la, la2, served }
    }
}

/// Row `t`'s next pick `e` (its picks come in router rank order) into the CPU's list for `nt` rows, `w` [expert][row]:
/// the forward sums the experts in list order, so each row's experts stay in its own rank order, as in its one-token step
/// (the same bits). `at`: past the row's previous pick (0 to begin with). An expert listed before `at` for another row is
/// listed again.
fn merge_pick(experts: &mut Vec<usize>, w: &mut Vec<f32>, nt: usize, t: usize, at: &mut usize, e: usize, weight: f32) {
    let i = match experts[*at..].iter().position(|&x| x == e) {
        Some(i) => *at + i,
        None => {
            experts.insert(*at, e);
            w.splice(*at * nt..*at * nt, std::iter::repeat_n(0.0, nt));
            *at
        }
    };
    w[i * nt + t] = weight;
    *at = i + 1;
}

#[cfg(test)]
mod tests {
    use super::merge_pick;

    fn merged(rows: &[&[usize]]) -> (Vec<usize>, Vec<f32>) {
        let (mut ex, mut w) = (vec![], vec![]);
        for (t, r) in rows.iter().enumerate() {
            let mut at = 0;
            for (j, &e) in r.iter().enumerate() {
                merge_pick(&mut ex, &mut w, rows.len(), t, &mut at, e, (10 * t + j + 1) as f32);
            }
        }
        (ex, w)
    }

    #[test]
    fn rows_keep_their_rank_order() {
        let cases: [&[&[usize]]; 7] = [&[&[5, 2, 9]], &[&[1, 2], &[3, 4]], &[&[1, 2, 3], &[4, 2, 5]], &[&[1, 2], &[2, 1]], &[&[], &[7]], &[&[3], &[3], &[3]], &[&[1, 2, 3], &[3, 1], &[2, 3, 1, 8]]];
        for rows in cases {
            let (ex, w) = merged(rows);
            for (t, r) in rows.iter().enumerate() {
                let got: Vec<(usize, f32)> = ex.iter().enumerate().map(|(i, &e)| (e, w[i * rows.len() + t])).filter(|x| x.1 != 0.0).collect();
                let want: Vec<(usize, f32)> = r.iter().enumerate().map(|(j, &e)| (e, (10 * t + j + 1) as f32)).collect();
                assert_eq!(got, want, "row {t} of {rows:?} in {ex:?}");
            }
        }
        // shared experts are read once wherever one order suits every row
        assert_eq!(merged(&[&[1, 2, 3], &[4, 2, 5]]).0.iter().filter(|&&e| e == 2).count(), 1);
        assert_eq!(merged(&[&[3], &[3], &[3]]).0, [3]);
    }
}

impl Drop for CpuWorker {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}
