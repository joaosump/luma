//! [qwen4exp] The qwen4exp model behind luma-server: `impl Engine` over `gpu::QwenGpu`, with the batched prefill and
//! speculative decoding of the benchmarks (spec::generate_stream: MTP drafts, Strata's cost rule, the optional
//! adaptive expert tier) and a prefix cache for multi-turn conversations.
//!
//! The model state of a sequence is the attention caches (indexed by position, so a shorter sequence is a prefix of
//! them as they are) plus the recurrent state, which cannot be rewound: every gated-delta-net layer's conv and
//! delta-rule state and the PLE conv history (`QwenGpu::state_regions`, ~118 MB). So the cache keeps whole snapshots of
//! that state, each tagged with the tokens it has seen, taken at the prompt's last message boundary (before the
//! generation prompt `<|im_start|>assistant ...` opens: the next turn of an agent conversation re-sends the prompt up to
//! there, then the reply as the template renders a past message, and new messages), or at the end of a prompt without
//! message boundaries (a raw completion). The snapshots live in pinned host memory (the expert store fills the VRAM; a
//! copy each way is ~6 ms, the one after a feed beside the next pass: `save`). A request resumes from the longest
//! snapshot (or the live state) its prompt extends, else
//! from an empty sequence. A cold prompt whose first message (a chat's system prompt and tool schemas) ends HEAD_MIN or
//! more tokens in also leaves a head snapshot there, so another conversation opening the same way skips it.
//! A prompt read on the batched prefill's long-prompt plan (`QwenGpu::prefill`) also leaves mid snapshots at its chunk
//! ends (the last MID_MAX of those QW_MID_SNAP_MIN or more before its end), so a conversation that shares the prompt
//! only that far (the same document, another question) resumes there. A cold prompt's feed cuts its first chunk at
//! QW_PREFILL_FIRST_CHUNK tokens (`QwenGpu::prefill_first_chunk`) when QW_MID_SNAP_MIN or more follow, then the
//! plan's chunks from there, so the first mid snapshot sits that far in (`QwenEngine::cold_first`). Every value of such
//! a resume equals the cold prefill's: only a snapshot whose state a cold prefill of the new prompt also has is taken
//! (`Snapshot::cuts`, and a chunk end of that prefill's layout), and the rest of its feed goes on in the same chunks and
//! passes (`QwenGpu::force_long_prefill`). Mid snapshots are replaced before any other and take only free slots or each
//! other's (QW_MID_SNAP=0: none).
//! A snapshot needs the attention caches to hold its tokens' rows. When another conversation is about to overwrite
//! them (an agent's subagents take turns with it), the longest snapshot of each line parks the rows it would lose, and
//! the drafter's window, in a pinned host arena (`--park-gb`; ~17 KB a position, ~50 ms a copy for 64K positions); a
//! later prompt that extends it writes them back (Strata keeps other conversations' checkpoints the same way). The
//! line's shorter snapshots whose rows those are (its mid snapshots, earlier turns) share them (`Tail::owner`,
//! QW_PARK_SHARE): a prompt resumes from one by writing back the first of them, the very rows it was taken over.
//! The MTP drafter's caches are position-indexed too; a resumed prompt's first cell may pair an old token (drafts
//! only, which verification catches).
//! With elastic caches (`--kv-floor`, gpu/elastic.rs) a request first maps the cells it can reach (VRAM from the
//! expert reserve), and one that reaches far fewer than are mapped gives the rest back after its resume.

use std::cell::RefCell;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, ensure};
use cudarc::driver::sys as cu;

use super::gpu::tier::TierCfg;
use super::gpu::{Opts, QwenGpu};
use super::image;
use super::spec::{Cancelled, MAX_WINDOW, SpecCfg, generate_stream};
use crate::gguf::Gguf;
use crate::gpu::{Gpu, HostBuf};
use crate::qwen_mtp::{DEFAULT_WINDOW, DraftVocab, Picker, QwenMtp, Sampling};
use crate::server::engine::{Emit, Engine, Finish, GenParams, GenStats};
use crate::server::metrics::{self, CacheEntry, CacheView, DiskCacheView, EngineView, ExpertHomes, Metrics, WorkerCounters};
use crate::server::qwen_kvdisk::{
    self, FingerprintInputs, FoundLine, KIND_BOUNDARY, KIND_HEAD, KIND_MID, LineMeta, MTP_SLOT_BYTES, MTP_V_ROWS,
    QwenDims, QwenDiskConfig, QwenKvDisk, SnapMeta,
};

/// Pinned bounce buffer size for streaming KV / MTP rows between GPU and `.qkc` disk cache (16 MiB).
const DISK_BOUNCE_BYTES: usize = 16 << 20;

pub struct ServeOpts {
    pub gpu: Opts,
    /// state snapshots kept in pinned host memory (~118 MB each), one per prompt and its mid snapshots; when full, a mid
    /// snapshot is replaced first, then one that another extends, else the least recently used
    pub snapshots: usize,
    /// bytes of pinned host memory for parked attention-cache rows (0: a snapshot whose rows are overwritten is dropped)
    pub park_bytes: usize,
    /// the MTP draft layer (Strata's mtp/rt dir, or `"embedded"` for Qwen4's blk.40) and optional draft vocabulary; None: no drafts
    pub mtp: Option<(PathBuf, Option<PathBuf>)>,
    /// [qwen35b-dflash2] a DFlash2 drafter (its model.safetensors or directory) instead of the MTP layer, and an optional
    /// draft vocabulary its head is restricted to
    pub dflash: Option<(PathBuf, Option<PathBuf>)>,
    /// the adaptive expert tier (gpu::tier::TierCfg::parse); None: the loaded store
    pub tier: Option<String>,
    /// the token that opens a message (`<|im_start|>`): the state before a prompt's last one is snapshotted
    pub turn_start: Option<u32>,
    /// optional separate PLE/Engram GGUF shard (`--ple`) supplying `per_layer_token_embd.weight`
    pub ple: Option<PathBuf>,
}

struct Snapshot {
    toks: Vec<u32>,
    /// `toks` as the prefix cache compares them (`image::keyed`: an image's cells carry its identity, not the pad id)
    keys: Vec<u32>,
    buf: HostBuf,
    /// LRU clock of its last write or restore
    used: u64,
    /// the clock of its write: what a snapshot sharing its parked rows names it by (`Tail::owner`)
    id: u64,
    /// parked: its rows from `from` on are in the park arena (its own, or a longer snapshot's it shares); None: the
    /// live caches hold them all
    tail: Option<Tail>,
    kind: Kind,
    /// where the prefill feeds that computed its state began, 0 first (`run`: a request's first feed at its resume
    /// point, unless it goes on in a mid snapshot's chunks, the others at the prompt's message boundaries): a cold
    /// prefill of a prompt whose feeds split at the same positions below its end (`cold_cuts`) has the same state there
    /// when its chunks end there too. None: not a prefill's state (decoded tokens, a stopped prefill)
    cuts: Option<Vec<usize>>,
}

/// What a snapshot was taken for: the order in which they are replaced (mid snapshots first)
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    /// a prompt's last message boundary, or the end of one without message boundaries
    Boundary,
    /// a prompt's first message boundary (`head_min`): the system prompt and tool schemas other conversations may open
    /// with. Kept and parked like a conversation's last snapshot, though conversations extend it
    Head,
    /// a chunk end of a prompt's long-prompt prefill (`QwenEngine::mid_targets`)
    Mid,
}

impl Kind {
    fn to_u8(self) -> u8 {
        match self {
            Kind::Boundary => KIND_BOUNDARY,
            Kind::Head => KIND_HEAD,
            Kind::Mid => KIND_MID,
        }
    }

    fn from_u8(v: u8) -> Self {
        match v {
            KIND_HEAD => Kind::Head,
            KIND_MID => Kind::Mid,
            _ => Kind::Boundary,
        }
    }
}

/// A parked snapshot's rows of positions [from, span) (`QwenGpu::cache_rows` order) and the drafter's window, at `off`
/// in the park arena. A snapshot whose rows a longer one of its line parked when both lost them (`park_from`) shares
/// that one's (`owner`: its id; its rows [from, its end) are the first of each range's [from, span)); it owns no bytes
/// and goes when the owner's rows move or go (`QwenEngine::orphans`)
struct Tail {
    from: usize,
    off: usize,
    bytes: usize,
    /// the end of the rows at `off`: the parked snapshot's length (the owner's when shared)
    span: usize,
    /// the snapshot that owns the rows (`Snapshot::id`); None: its own
    owner: Option<u64>,
    /// MTP ring slots stored at the end of this tail (`0` if MTP off or shared; `pos.min(window)` when `QW_PARK_MTP_TRIM` is on)
    mtp_slots: usize,
}

/// Copy `n_rows` channel rows starting at `row0` of transposed MTP `vc` (`[512, window]` f16) for slots `[0..slots)`
/// from device to compact pinned host layout (`[n_rows, slots]` f16).
fn mtp_vc_dtoh_rows(g: &Gpu, vc_ptr: u64, window: usize, dst: &mut [u8], slots: usize, row0: usize, n_rows: usize) -> Result<()> {
    if slots == 0 || n_rows == 0 {
        return Ok(());
    }
    if slots == window {
        return g.dtoh(&mut dst[..n_rows * window * 2], vc_ptr + (row0 * window * 2) as u64);
    }
    g.bind();
    // SAFETY: `dst` has at least `n_rows * slots * 2` bytes; `vc_ptr` is a valid device buffer of `[512, window]` f16.
    let cp = cu::CUDA_MEMCPY2D {
        srcXInBytes: 0,
        srcY: 0,
        srcMemoryType: cu::CUmemorytype::CU_MEMORYTYPE_DEVICE,
        srcHost: std::ptr::null(),
        srcDevice: vc_ptr + (row0 * window * 2) as u64,
        srcArray: std::ptr::null_mut(),
        srcPitch: window * 2,
        dstXInBytes: 0,
        dstY: 0,
        dstMemoryType: cu::CUmemorytype::CU_MEMORYTYPE_HOST,
        dstHost: dst.as_mut_ptr().cast(),
        dstDevice: 0,
        dstArray: std::ptr::null_mut(),
        dstPitch: slots * 2,
        WidthInBytes: slots * 2,
        Height: n_rows,
    };
    unsafe { crate::gpu::check(cu::cuMemcpy2DAsync_v2(&cp, g.stream), "cuMemcpy2DAsync (mtp vc dtoh)") }
}

/// Copy `n_rows` channel rows starting at `row0` from compact pinned host layout (`[n_rows, slots]` f16) into
/// transposed MTP `vc` (`[512, window]` f16) slots `[0..slots)` on device.
fn mtp_vc_htod_rows(g: &Gpu, vc_ptr: u64, window: usize, src: &[u8], slots: usize, row0: usize, n_rows: usize) -> Result<()> {
    if slots == 0 || n_rows == 0 {
        return Ok(());
    }
    if slots == window {
        return g.htod(vc_ptr + (row0 * window * 2) as u64, &src[..n_rows * window * 2]);
    }
    g.bind();
    // SAFETY: `src` has at least `n_rows * slots * 2` bytes; `vc_ptr` is a valid device buffer of `[512, window]` f16.
    let cp = cu::CUDA_MEMCPY2D {
        srcXInBytes: 0,
        srcY: 0,
        srcMemoryType: cu::CUmemorytype::CU_MEMORYTYPE_HOST,
        srcHost: src.as_ptr().cast(),
        srcDevice: 0,
        srcArray: std::ptr::null_mut(),
        srcPitch: slots * 2,
        dstXInBytes: 0,
        dstY: 0,
        dstMemoryType: cu::CUmemorytype::CU_MEMORYTYPE_DEVICE,
        dstHost: std::ptr::null_mut(),
        dstDevice: vc_ptr + (row0 * window * 2) as u64,
        dstArray: std::ptr::null_mut(),
        dstPitch: window * 2,
        WidthInBytes: slots * 2,
        Height: n_rows,
    };
    unsafe { crate::gpu::check(cu::cuMemcpy2DAsync_v2(&cp, g.stream), "cuMemcpy2DAsync (mtp vc htod)") }
}

impl Snapshot {
    /// the live caches hold its rows below this position
    fn live_to(&self) -> usize {
        self.tail.as_ref().map_or(self.toks.len(), |t| t.from)
    }

    /// its rows are parked in its own space in the park arena
    fn owns_park(&self) -> bool {
        self.tail.as_ref().is_some_and(|t| t.owner.is_none())
    }
}

/// a snapshot is parked only when prefilling the rows it would lose again would take this many positions or more.
/// A park costs ~17 KB a position plus the drafter's window (~67 MB, copied whole) and comes back in ~7 ms; prefilling
/// even a 26-token prompt again took 0.16 s. Was 4096, then 256: the q265 / q269 image follow-up's conversation holds
/// ~226 positions and was read again (0.52 s against Strata's 0.17). `park_one` evicts only conversations no longer
/// than the one it parks, so short ones never push out a long one.
const PARK_MIN: usize = 32;

/// a prompt's first message boundary gets a snapshot when it is this far in (QW_HEAD_SNAP=0: never): ~0.5 s of prefill
/// for a snapshot's ~6 ms copy and one of the `--snapshots`
const HEAD_MIN: usize = 2048;

/// mid snapshots are taken this many tokens or more before a prompt's end (QW_MID_SNAP_MIN; QW_MID_SNAP=0: none), and
/// a cold feed's first chunk is cut short only when this many follow it (`QwenEngine::cold_first`): a prompt's own last
/// turn takes the boundary snapshot, and a resume this close to the end saves little. Was 16384: a prompt of twice
/// QW_PREFILL_FIRST_CHUNK kept no snapshot at its first chunk end, though one costs only a state copy and a slot
/// that mid snapshots give up first.
const MID_MIN: usize = 4096;

/// mid snapshots of one prompt at most (the last ones)
const MID_MAX: usize = 3;

/// elastic caches shrink for a request that reaches this many positions fewer than are mapped
const KV_SLACK: usize = 32768;

/// whether another snapshot extends snapshot i (an earlier turn of a kept conversation)
fn covered(snaps: &[Snapshot], i: usize) -> bool {
    let t = &snaps[i].keys;
    snaps.iter().any(|s| s.keys.len() > t.len() && s.keys.starts_with(t))
}

/// The cuts (`Snapshot::cuts`) of a cold prefill's state below position x, for a prompt whose cold feeds split at
/// `splits` (`QwenEngine::feeds` from 0)
fn cold_cuts(splits: &[usize], x: usize) -> Vec<usize> {
    std::iter::once(0).chain(splits.iter().copied().filter(|&s| s < x)).collect()
}

/// whether offset d from a cold feed's start is one of its chunk ends: a first chunk of f tokens, then chunks of c
fn on_grid(d: usize, f: usize, c: usize) -> bool {
    d >= f && (d - f) % c == 0
}

/// the first offset with `bytes` free in a park arena of `cap` bytes, between the tails of the snapshots not `dead`
fn fit(snaps: &[Snapshot], dead: &[bool], cap: usize, bytes: usize) -> Option<usize> {
    let mut used: Vec<(usize, usize)> = snaps.iter().zip(dead).filter(|(s, d)| !**d && s.owns_park()).filter_map(|(s, _)| s.tail.as_ref().map(|t| (t.off, t.bytes))).collect();
    used.sort_unstable();
    let mut at = 0;
    for (o, b) in used {
        if o >= at + bytes {
            return Some(at);
        }
        at = at.max(o + b);
    }
    (at + bytes <= cap).then_some(at)
}

/// The snapshots not `dead` that share parked rows (`Tail::owner`) no longer there: their owner gone (dead, replaced:
/// a new id) or its rows moved or back in the live caches. Marked dead.
fn orphans(snaps: &[Snapshot], dead: &mut [bool]) {
    for j in 0..snaps.len() {
        let Some(t) = snaps[j].tail.as_ref().filter(|t| t.owner.is_some()) else { continue };
        let held = (0..snaps.len()).any(|k| {
            !dead[k] && Some(snaps[k].id) == t.owner && snaps[k].toks.len() == t.span && snaps[k].tail.as_ref().is_some_and(|o| o.owner.is_none() && o.off == t.off && o.from == t.from)
        });
        dead[j] |= !held;
    }
}

pub struct QwenEngine {
    m: QwenGpu<'static>,
    mtp: Option<QwenMtp>,
    /// [qwen35b-dflash2] the DFlash2 drafter (`--dflash`; the target's taps on its buffers)
    df2: Option<super::dflash2::DFlash2>,
    picker: Picker,
    regions: Vec<(u64, usize)>,
    state_bytes: usize,
    kv_row_bytes: Vec<usize>,
    snaps: Vec<Snapshot>,
    /// snapshot buffers made at load (QW_WARM), taken by the first snapshots `store` adds
    spare: Vec<HostBuf>,
    /// what each attention-cache position holds, as the prefix cache compares it (keys; see drop_stale)
    kv: Vec<u32>,
    /// the live sequence (`m.toks`) as keys
    live_keys: Vec<u32>,
    /// pinned host memory for parked snapshots' rows (`Tail`)
    park: Option<HostBuf>,
    /// QW_PARK_MTP_TRIM (on; 0: off): park/restore only `pos.min(window)` MTP ring slots for short conversations
    park_mtp_trim: bool,
    max_snaps: usize,
    /// HEAD_MIN, or 0 with QW_HEAD_SNAP=0: the first message boundary's snapshot
    head_min: usize,
    /// MID_MIN (QW_MID_SNAP_MIN), or None with QW_MID_SNAP=0: mid snapshots this far or more before a prompt's end
    mid_min: Option<usize>,
    /// QW_PARK_SHARE (on; 0: off): a snapshot whose rows a longer one of its line parks shares them (`park_from`)
    share: bool,
    /// QW_PREFILL_FIRST_CHUNK (0: off): a cold feed's first long-plan chunk (`cold_first`)
    first: usize,
    /// the live state's cuts (`Snapshot::cuts`)
    live_cuts: Option<Vec<usize>>,
    turn_start: Option<u32>,
    clock: u64,
    stats: GenStats,
    metrics: Arc<Metrics>,
    /// Persistent SSD conversation cache (`.qkc`, `QW_KV_DISK_DIR` / `LUMA_KV_DISK_DIR`), oldest-LRU-first lines
    disk: Option<QwenKvDisk>,
    disk_lines: Vec<FoundLine>,
    disk_idle: Option<Duration>,
    disk_retry: Option<Instant>,
    /// QW_COST_LEARN (on; 0: off): the speculative cost rule's round ms as the requests so far measured them, by
    /// context bucket and window size (index T - 1; 0: not measured yet); a bucket with any seeds the next request's
    /// rule in place of `SpecCfg::COST_SEED`, the fixed times of one machine
    cost_learned: Option<[[f32; MAX_WINDOW]; 3]>,
    /// with LUMA_ABLATE loaded, whether a request without `ablate` applies it (LUMA_ABLATE_DEFAULT, default 1)
    ablate_default: Option<bool>,
}

// QwenGpu holds the CUDA context and raw device / host pointers; it is built on and only used by the engine thread
unsafe impl Send for QwenEngine {}

/// The served model's GGUF mapping: `QwenGpu` borrows it for the life of the process (one model per server).
static GGUF: std::sync::OnceLock<Gguf> = std::sync::OnceLock::new();

/// Load the model on the engine thread.
pub fn qwen_engine(gguf: &Path, o: &ServeOpts, metrics: &Arc<Metrics>) -> Result<Box<dyn Engine>> {
    qwen_engine_with_inputs(gguf, o, None, None, metrics)
}

/// Load the model on the engine thread, passing optional `--mmproj` and `--chat-template` paths into the disk-cache fingerprint.
pub fn qwen_engine_with_inputs(
    gguf: &Path,
    o: &ServeOpts,
    mmproj: Option<&Path>,
    chat_template: Option<&Path>,
    metrics: &Arc<Metrics>,
) -> Result<Box<dyn Engine>> {
    GGUF.set(Gguf::open_with_ple(gguf, o.ple.as_deref())?).map_err(|_| anyhow::anyhow!("a qwen4exp model is already loaded in this process"))?;
    let gg = GGUF.get().expect("set above");
    let mut m = QwenGpu::new(gg, 0, &o.gpu, false)?;
    if let Some(t) = &o.tier {
        m.set_tier(Some(TierCfg::parse(t).with_context(|| format!("--tier {t}"))?))?;
        // the tier's residency carries from one request to the next (a conversation's turns share their experts)
        m.set_tier_keep(true)?;
    }
    let free_before_mtp = m.g.mem_info().ok().map(|(f, _)| f);
    let mut mtp = match &o.mtp {
        Some((rt, vocab)) if rt == Path::new("embedded") => {
            let dv = match vocab {
                Some(v) => DraftVocab::load(v)?,
                None => DraftVocab::full(m.c.vocab),
            };
            Some(QwenMtp::load_embedded(&m.g, gg, dv, DEFAULT_WINDOW)?)
        }
        Some((rt, Some(vocab))) => Some(QwenMtp::load(&m.g, rt, gg, DraftVocab::load(vocab)?, DEFAULT_WINDOW)?),
        Some((_, None)) => anyhow::bail!("standalone --mtp requires --mtp-draft-vocab"),
        None => None,
    };
    // [qwen35b-dflash2] or the DFlash2 drafter, its taps on the target's passes and prefill
    let mut df2 = match &o.dflash {
        Some((p, vocab)) => {
            anyhow::ensure!(mtp.is_none(), "--dflash and --mtp both given: one drafter");
            let dv = match vocab {
                Some(v) => Some(DraftVocab::load(v)?.ids),
                None => None,
            };
            if let Some(ids) = &dv {
                m.set_draft_head(ids)?;
            }
            let d = super::dflash2::DFlash2::load(&m, p, m.c.vocab, super::gpu::MAXT, dv.as_deref())?;
            m.set_dflash_taps(d.taps_v.ptr, d.taps_p.ptr)?;
            Some(d)
        }
        None => None,
    };
    let free_after_mtp = m.g.mem_info().ok().map(|(f, _)| f);
    let mtp_bytes = if mtp.is_some() || df2.is_some() { free_before_mtp.zip(free_after_mtp).map_or(0, |(a, b)| a.saturating_sub(b)) } else { 0 };
    // with image input the drafter's rope reads the target's M-RoPE table too
    if let Some(d) = mtp.as_mut() {
        d.set_mrope(m.mtab_ptr());
    }
    let picker = Picker::new(&m.g, 8)?;
    let regions = m.state_regions();
    let bytes: usize = regions.iter().map(|r| r.1).sum();
    let (free, total) = m.g.mem_info()?;
    let park = if o.park_bytes > 0 && o.snapshots > 0 { Some(HostBuf::new(o.park_bytes)?) } else { None };
    tracing::info!(
        "qwen4exp: context {} tokens, MTP drafts {}, tier {}, state snapshots {:.0} MB x {} and a {:.1} GB park arena in host memory (VRAM free {:.1} of {:.1} GB)",
        m.max_ctx,
        if mtp.is_some() { "on" } else if df2.is_some() { "DFlash2" } else { "off" },
        o.tier.as_deref().unwrap_or("off"),
        bytes as f64 / 1e6,
        o.snapshots,
        park.as_ref().map_or(0, |p| p.bytes) as f64 / 1e9,
        free as f64 / 1e9,
        total as f64 / 1e9
    );
    // the dashboard: where the routed experts live (at load), the CPU expert worker's busy time, VRAM by
    // part (device-wide: the vision encoder's share, when it runs on this GPU, is in the rest)
    metrics::set_cpu_pool_threads(o.gpu.cpu_threads);
    let (nl, ne) = (m.c.n_layers, m.c.n_experts);
    let (resident, cpu_bytes, store_bytes, busy_ns) = m.dashboard_experts();
    let gpu = resident.map_or(0, |r| r.iter().filter(|&&x| x).count());
    let tiers: Vec<u8> = (0..nl * ne).map(|i| if resident.is_some_and(|r| r[i]) { 0 } else { 3 }).collect();
    let kv_positions = m.kv_mapped().map_or(m.max_ctx, |(mapped, _)| mapped);
    let kv_bytes: usize = m.cache_rows(0, kv_positions).iter().map(|r| r.1).sum();
    let kv_gdn_bytes = kv_bytes + bytes;
    let nextn_prefix = format!("blk.{nl}.");
    let dense_est: usize = gg
        .tensors
        .values()
        .filter(|t| {
            let n = t.name.as_str();
            !n.contains("_exps.") && n != "token_embd.weight" && !n.starts_with("per_layer_") && !n.starts_with("mtp.") && !n.starts_with(&nextn_prefix)
        })
        .map(|t| {
            let b = t.bytes as usize;
            if matches!(t.ty, crate::gguf::GType::F32) && t.dims.len() >= 2 { b / 2 } else { b }
        })
        .sum();
    let used = total.saturating_sub(free);
    let store_b = store_bytes.min(used);
    let rem1 = used.saturating_sub(store_b);
    let kv_b = kv_gdn_bytes.min(rem1);
    let rem2 = rem1.saturating_sub(kv_b);
    let mtp_b = mtp_bytes.min(rem2);
    let rem3 = rem2.saturating_sub(mtp_b);
    let dense_b = dense_est.min(rem3);
    let rest_b = rem3.saturating_sub(dense_b);
    let mut vram_parts = vec![
        ("dense weights", dense_b),
        ("KV / GDN caches", kv_b),
    ];
    if mtp_b > 0 {
        vram_parts.push((if df2.is_some() { "DFlash2 drafter" } else { "MTP drafter" }, mtp_b));
    }
    vram_parts.push(("GPU expert store", store_b));
    vram_parts.push(("rest (buffers, other processes)", rest_b));
    vram_parts.push(("free", free));

    let mut extras = vec![
        ("MTP drafter".to_string(), if mtp.is_some() { format!("on (window {DEFAULT_WINDOW})") } else if df2.is_some() { "DFlash2".to_string() } else { "off".to_string() }),
        ("Dynamic tier".to_string(), o.tier.clone().unwrap_or_else(|| "off".to_string())),
        (
            "Elastic KV".to_string(),
            match o.gpu.kv_elastic {
                Some(floor) => format!("on (floor {floor} tok)"),
                None => "fixed".to_string(),
            },
        ),
        (
            "Park arena".to_string(),
            if let Some(p) = &park {
                format!("{:.1} GB · {} snapshots", p.bytes as f64 / 1e9, o.snapshots)
            } else if o.snapshots > 0 {
                format!("off · {} snapshots", o.snapshots)
            } else {
                "off".to_string()
            },
        ),
        ("KV precision".to_string(), if o.gpu.kv_int8 { "int8".to_string() } else { "fp16".to_string() }),
    ];
    let kv_row_bytes: Vec<usize> = m.cache_rows(0, 1).iter().map(|r| r.1).collect();
    let mut disk_lines = vec![];
    let mut disk_idle = None;
    let disk = QwenDiskConfig::from_env().and_then(|cfg| {
        let t = Instant::now();
        let dims = QwenDims {
            ctx: m.max_ctx,
            n_layers: m.c.n_layers,
            kv_int8: o.gpu.kv_int8,
            state_bytes: bytes,
            kv_row_bytes: kv_row_bytes.clone(),
            kblk_layers: m.kblk_layers(),
            mtp_window: mtp.as_ref().map_or(0, |d| d.window()),
        };
        let inputs = FingerprintInputs {
            profile: o.gpu.profile.as_deref(),
            mmproj,
            chat_template,
            mtp: o.mtp.as_ref().map(|(rt, v)| (rt.as_path(), v.as_deref())),
            ple: o.ple.as_deref(),
        };
        let r = m
            .g
            .identity()
            .and_then(|device| qwen_kvdisk::fingerprint(gguf, &inputs, &dims, &device))
            .and_then(|fp| QwenKvDisk::open(&cfg.dir, cfg.budget_bytes, fp, dims));
        match r {
            Ok((mut d, mut found)) => {
                let fp = d.fingerprint[..16].to_string();
                d.make_room(&mut found, 0);
                let used_mb: u64 = found.iter().map(|l| l.disk.bytes).sum::<u64>() / 1_000_000;
                tracing::info!(
                    dir = %cfg.dir.display(),
                    gb = cfg.budget_bytes as f64 / 1e9,
                    idle_s = cfg.idle_wait.map_or(0.0, |w| w.as_secs_f64()),
                    lines = found.len(),
                    mb = used_mb,
                    other_mb = d.foreign_bytes() / 1_000_000,
                    fingerprint = fp,
                    ms = t.elapsed().as_millis() as u64,
                    "qwen4exp: conversation cache on disk"
                );
                disk_lines = found;
                disk_idle = cfg.idle_wait;
                Some(d)
            }
            Err(e) => {
                tracing::warn!(dir = %cfg.dir.display(), "qwen4exp: conversation cache disk tier off: {e:#}");
                None
            }
        }
    });
    if o.gpu.images {
        extras.push(("Vision".to_string(), "M-RoPE enabled".to_string()));
    }
    if let Some(d) = disk.as_ref() {
        extras.push(("Disk KV tier".to_string(), format!("{:.0} GB (.qkc)", d.budget as f64 / 1e9)));
    }
    metrics.set_extras(extras);
    let ablate_default = m.has_ablate().then(|| std::env::var("LUMA_ABLATE_DEFAULT").ok().and_then(|v| v.parse::<f64>().ok()).unwrap_or(1.0) != 0.0);
    if let Some(d) = ablate_default {
        tracing::info!(default = d, "qwen4exp: LUMA_ABLATE per request (\"ablate\": true / false)");
        m.set_ablate(d);
    }
    metrics.set_ablate(ablate_default.is_some(), ablate_default);
    metrics.set_engine(EngineView {
        homes: ExpertHomes { gpu0: gpu, gpu1: 0, arena: nl * ne - gpu, file: 0, arena_bytes: cpu_bytes },
        cpu: busy_ns.map(|busy_ns| WorkerCounters { busy_ns, detail: None }),
        prefill_at: None,
        prefill_chunk: 0,
        wide_layers: 0,
        layers: nl,
        n_experts: ne,
        tiers,
        lent: None,
        vram_parts,
        vram_parts_gpu1: vec![],
        // the dashboard reads this GPU's NVML readings (NVML sees every GPU of the box)
        gpu_uuids: m.g.uuid().map(|u| vec![u]).unwrap_or_else(|e| {
            tracing::warn!("dashboard GPU UUID (NVML's GPUs in its order instead): {e:#}");
            vec![]
        }),
        max_context: m.max_ctx,
        expert_order: o
            .gpu
            .profile
            .as_ref()
            .map(|p| p.file_name().map_or_else(|| p.display().to_string(), |f| f.to_string_lossy().into_owned()))
            .unwrap_or_else(|| "default".to_string()),
        placement_fnv: 0,
    });
    let head_min = if std::env::var("QW_HEAD_SNAP").is_ok_and(|v| v == "0") { 0 } else { HEAD_MIN };
    // the first requests' one-time costs paid now (QW_WARM=0: at their first use, as before)
    let mut spare = vec![];
    if !std::env::var("QW_WARM").is_ok_and(|v| v == "0") {
        let t0 = Instant::now();
        let mut parts = m.warm().unwrap_or_else(|e| {
            tracing::warn!("qwen4exp warm-up: {e:#}; the rest at first use");
            vec![]
        });
        // the drafter's after the target's (a first request makes them in that order; with fixed caches the target
        // makes none here and a first prompt's length decides it)
        if let (Some(d), false) = (mtp.as_mut(), parts.is_empty()) {
            let t = Instant::now();
            match d.warm(&m.g) {
                Ok(()) => parts.push(("drafter", t.elapsed().as_secs_f64())),
                Err(e) => tracing::warn!("qwen4exp warm-up, drafter: {e:#}; at first use"),
            }
        }
        if let Some(d) = df2.as_mut() {
            let t = Instant::now();
            match d.warm(&m) {
                Ok(()) => parts.push(("dflash2", t.elapsed().as_secs_f64())),
                Err(e) => tracing::warn!("qwen4exp warm-up, dflash2: {e:#}; at first use"),
            }
        }
        // a first request's snapshots (`store`): its first message boundary's and its last one's
        let t = Instant::now();
        match (0..o.snapshots.min(if head_min > 0 { 2 } else { 1 })).map(|_| HostBuf::new(bytes)).collect::<Result<Vec<_>>>() {
            Ok(b) => spare = b,
            Err(e) => tracing::warn!("qwen4exp warm-up, snapshot buffers: {e:#}; at first use"),
        }
        parts.push(("snapshot buffers", t.elapsed().as_secs_f64()));
        let parts: Vec<String> = parts.iter().map(|(n, s)| format!("{n} {s:.2} s")).collect();
        tracing::info!("qwen4exp: warm-up at load in {:.2} s ({}; QW_WARM=0: at first use)", t0.elapsed().as_secs_f64(), parts.join(", "));
    }
    let eng = QwenEngine {
        m,
        mtp,
        df2,
        picker,
        regions,
        state_bytes: bytes,
        kv_row_bytes,
        snaps: vec![],
        spare,
        kv: vec![],
        live_keys: vec![],
        park,
        park_mtp_trim: !std::env::var("QW_PARK_MTP_TRIM").is_ok_and(|v| v == "0"),
        max_snaps: o.snapshots,
        head_min,
        mid_min: (!std::env::var("QW_MID_SNAP").is_ok_and(|v| v == "0")).then(|| std::env::var("QW_MID_SNAP_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(MID_MIN)),
        first: super::gpu::prefill::first_chunk(),
        share: !std::env::var("QW_PARK_SHARE").is_ok_and(|v| v == "0"),
        live_cuts: None,
        ablate_default,
        turn_start: o.turn_start,
        clock: 0,
        stats: GenStats::default(),
        metrics: metrics.clone(),
        disk,
        disk_lines,
        disk_idle,
        disk_retry: None,
        cost_learned: (!std::env::var("QW_COST_LEARN").is_ok_and(|v| v == "0")).then_some([[0.0; MAX_WINDOW]; 3]),
    };
    eng.publish_cache();
    Ok(Box::new(eng))
}

/// The request's sampler: greedy at temperature 0, else temperature / top-k / top-p / presence penalty (Strata's
/// window of 64 reply tokens), seeded by the request or the clock
fn sampling(p: &GenParams) -> Sampling {
    if p.temperature <= 0.0 {
        return Sampling::greedy();
    }
    let seed = p.seed.unwrap_or_else(|| std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(1, |d| d.as_nanos() as u64));
    Sampling {
        temperature: p.temperature,
        top_k: p.top_k,
        top_p: p.top_p,
        min_p: 0.0,
        seed,
        presence_penalty: p.presence_penalty,
        frequency_penalty: p.frequency_penalty,
        penalty_last_n: 64,
    }
}

/// Copy the live (settled) state into a snapshot of `kind`, tagged with its tokens, their keys (`keys`: the live
/// sequence's) and its cuts (`store`): the GDN states on a copy stream beside the next pass, which only reads them
/// (`QwenGpu::save_state`; QW_SNAP_ASYNC=0: every copy on the stream before it). True: a kept snapshot was replaced (the
/// dashboard's evictions).
#[allow(clippy::too_many_arguments)]
fn save(m: &mut QwenGpu, keys: &[u32], regions: &[(u64, usize)], snaps: &mut Vec<Snapshot>, spare: &mut Vec<HostBuf>, max_snaps: usize, clock: &mut u64, kind: Kind, cuts: Option<Vec<usize>>) -> Result<bool> {
    if max_snaps == 0 {
        return Ok(false);
    }
    m.settle()?;
    let side = !std::env::var("QW_SNAP_ASYNC").is_ok_and(|v| v == "0");
    let toks = m.toks.clone();
    store(&toks, keys, regions, snaps, spare, max_snaps, clock, kind, cuts, &mut |host| m.save_state(host, side))
}

/// The state regions into `host` on the stream (the state the work queued so far leaves: a batched prefill's chunk end)
fn copy_regions(g: &Gpu, regions: &[(u64, usize)], host: &mut [u8]) -> Result<()> {
    let mut off = 0;
    for &(ptr, n) in regions {
        g.dtoh(&mut host[off..off + n], ptr)?;
        off += n;
    }
    Ok(())
}

/// Copy the state regions (`copy`: into the snapshot's buffer, their total size) into a free or the least recently
/// used snapshot, of `kind`, tagged with `toks`, their keys and `cuts`. When full, a mid snapshot is replaced first, then
/// one that another extends (an earlier turn of a kept conversation; never a head), else the least recently used; a mid
/// snapshot replaces only another (none: it is not taken). The same keys again only touch the kept one (a head stays
/// one; a mid one takes the other kind). A new snapshot takes a `spare` buffer if any. True: a kept snapshot was
/// replaced (the dashboard's evictions).
#[allow(clippy::too_many_arguments)]
fn store(
    toks: &[u32],
    keys: &[u32],
    regions: &[(u64, usize)],
    snaps: &mut Vec<Snapshot>,
    spare: &mut Vec<HostBuf>,
    max_snaps: usize,
    clock: &mut u64,
    kind: Kind,
    cuts: Option<Vec<usize>>,
    copy: &mut dyn FnMut(&mut [u8]) -> Result<()>,
) -> Result<bool> {
    if max_snaps == 0 {
        return Ok(false);
    }
    *clock += 1;
    let (i, evicted) = match snaps.iter().position(|s| s.keys == keys) {
        Some(i) => {
            snaps[i].used = *clock;
            if kind != Kind::Mid && snaps[i].kind != Kind::Head {
                snaps[i].kind = kind;
            }
            return Ok(false);
        }
        None if snaps.len() < max_snaps => {
            let buf = match spare.pop() {
                Some(b) => b,
                None => HostBuf::new(regions.iter().map(|r| r.1).sum())?,
            };
            snaps.push(Snapshot { toks: vec![], keys: vec![], buf, used: 0, id: 0, tail: None, kind, cuts: None });
            (snaps.len() - 1, false)
        }
        None => {
            let lru = (0..snaps.len())
                .filter(|&i| kind != Kind::Mid || snaps[i].kind == Kind::Mid)
                .min_by_key(|&i| (snaps[i].kind != Kind::Mid, !covered(snaps, i) || snaps[i].kind == Kind::Head, snaps[i].used));
            match lru {
                Some(i) => (i, true),
                None => return Ok(false),
            }
        }
    };
    let s = &mut snaps[i];
    s.tail = None;
    s.kind = kind;
    s.cuts = cuts;
    let total = regions.iter().map(|r| r.1).sum();
    copy(&mut s.buf.as_mut_slice::<u8>()[..total])?;
    s.toks = toks.to_vec();
    s.keys = keys.to_vec();
    s.used = *clock;
    s.id = *clock;
    if kind == Kind::Mid {
        tracing::info!("qwen4exp: mid snapshot at position {}", toks.len());
    }
    Ok(evicted)
}

impl QwenEngine {
    /// An empty sequence, then snapshot `i`'s state and tokens in place (and its parked rows, if any: its own, then the
    /// drafter's window, or the first of a longer snapshot's it shares). The snapshots sharing its own parked rows
    /// find them live again.
    fn restore(&mut self, i: usize) -> Result<()> {
        self.m.reset_for_restore()?;
        self.clock += 1;
        self.metrics.restores.fetch_add(1, Ordering::Relaxed);
        let mut off = 0;
        let host = self.snaps[i].buf.as_slice::<u8>();
        for &(ptr, n) in &self.regions {
            self.m.g.htod(ptr, &host[off..off + n])?;
            off += n;
        }
        let len = self.snaps[i].toks.len();
        if let Some(t) = self.snaps[i].tail.take() {
            let t0 = Instant::now();
            let host = &self.park.as_ref().context("a parked snapshot without a park arena")?.as_slice::<u8>()[t.off..];
            let (mut o, mut copied) = (0, 0);
            for (ptr, n) in self.m.cache_rows(t.from, len) {
                self.m.g.htod(ptr, &host[o..o + n])?;
                // each range's rows [from, span) at the tail: the first len - from of them this snapshot's
                o += n / (len - t.from) * (t.span - t.from);
                copied += n;
            }
            // [QW-S33] restore packed kblk blocks [from/4 .. len/4) directly (no repool needed)
            let (b0, blen, bspan) = (t.from / 4, len / 4, t.span / 4);
            let (nb_need, nb_span) = (blen - b0, bspan - b0);
            for ai in 0..self.m.kblk_layers() {
                if nb_need > 0 {
                    let nb_bytes = nb_need * 512;
                    self.m.kblk_htod_layer(ai, b0, nb_need, &host[o..o + nb_bytes])?;
                    copied += nb_bytes;
                }
                o += nb_span * 512;
            }
            // the drafter's window is the owner's (a shared tail's drafts start from whatever the window holds)
            if let (Some(mtp), None) = (&self.mtp, t.owner) {
                if t.mtp_slots > 0 {
                    let [(kc_ptr, _), (vc_ptr, _)] = mtp.cache_regions();
                    let half = t.mtp_slots * MTP_SLOT_BYTES;
                    self.m.g.htod(kc_ptr, &host[o..o + half])?;
                    mtp_vc_htod_rows(&self.m.g, vc_ptr, mtp.window(), &host[o + half..o + 2 * half], t.mtp_slots, 0, MTP_V_ROWS)?;
                    copied += 2 * half;
                }
            }
            self.m.repool(t.from, len)?;
            // the arena space is free again once the copies land
            self.m.g.sync()?;
            if self.kv.len() < len {
                self.kv.resize(len, 0);
            }
            self.kv[t.from..len].copy_from_slice(&self.snaps[i].keys[t.from..len]);
            if t.owner.is_none() {
                let id = self.snaps[i].id;
                for s in &mut self.snaps {
                    if s.tail.as_ref().is_some_and(|x| x.owner == Some(id)) {
                        s.tail = None;
                    }
                }
            }
            let shared = if t.owner.is_some() { " (shared)" } else { "" };
            tracing::info!("qwen4exp: a parked {len}-token conversation back{shared} (positions {} .. {len}, {:.0} MB) in {:.0} ms", t.from, copied as f64 / 1e6, t0.elapsed().as_secs_f64() * 1e3);
        }
        let s = &mut self.snaps[i];
        s.used = self.clock;
        self.m.toks.clone_from(&s.toks);
        self.live_keys.clone_from(&s.keys);
        self.m.pos = len;
        Ok(())
    }

    /// Before the caches' rows from position w0 on are rewritten for the prompt `pk` (its keys): every snapshot but
    /// `keep` (the one being restored) that holds live rows past w0 and is not a prefix of the prompt loses them. The
    /// longest of each line (no other snapshot extends it) and every head park them, if prefilling them again would take
    /// PARK_MIN positions or more and the arena has room (the least recently used parked snapshots evicted); the others
    /// share the parked rows of a longer snapshot of their line parked now when those hold theirs (QW_PARK_SHARE: the
    /// same rows, from the live caches both read or from that one's parked rows they shared), else are dropped. Returns
    /// the dropped (removed after the restore).
    fn park_from(&mut self, pk: &[u32], w0: usize, keep: Option<usize>) -> Result<Vec<bool>> {
        let ns = self.snaps.len();
        let mut dead = vec![false; ns];
        let lost: Vec<usize> = (0..ns)
            .filter(|&i| {
                let to = self.snaps[i].live_to();
                Some(i) != keep && to > w0 && !(to <= pk.len() && pk[..to] == self.snaps[i].keys[..to])
            })
            .collect();
        let mut todo = vec![];
        for &i in &lost {
            let s = &self.snaps[i];
            let shares = s.tail.as_ref().is_some_and(|t| t.owner.is_some());
            if self.park.is_some() && !shares && s.toks.len() >= w0 + PARK_MIN && (!covered(&self.snaps, i) || s.kind == Kind::Head) {
                todo.push(i);
            } else {
                dead[i] = true;
            }
        }
        todo.sort_by_key(|&i| std::cmp::Reverse(self.snaps[i].toks.len()));
        // where each one's live rows ended before parking
        let to: Vec<usize> = self.snaps.iter().map(Snapshot::live_to).collect();
        let mut parked = vec![];
        for i in todo {
            // (an earlier one may have evicted it)
            if dead[i] {
                continue;
            }
            if self.park_one(i, w0, keep, &mut dead)? {
                parked.push(i);
            } else {
                dead[i] = true;
            }
        }
        if self.share {
            for &j in &lost {
                let sj = &self.snaps[j];
                let owner = parked.iter().copied().find(|&k| {
                    let sk = &self.snaps[k];
                    !dead[k]
                        && sk.keys.len() > sj.keys.len()
                        && sk.keys.starts_with(&sj.keys)
                        && match &sj.tail {
                            None => sj.toks.len() <= to[k],
                            Some(t) => t.owner == Some(sk.id) && t.from == to[k],
                        }
                });
                if let (true, Some(k)) = (dead[j], owner) {
                    let t = self.snaps[k].tail.as_ref().context("a parked owner")?;
                    let tail = Tail { from: w0, off: t.off, bytes: 0, span: self.snaps[k].toks.len(), owner: Some(self.snaps[k].id), mtp_slots: 0 };
                    self.snaps[j].tail = Some(tail);
                    dead[j] = false;
                }
            }
        }
        Ok(dead)
    }

    /// Snapshot i's live rows [w0, live_to) into the park arena, ahead of its parked ones if any, and the drafter's
    /// window when it had none (else its parked one). false: no room, even with every parked snapshot no longer than
    /// this one evicted.
    fn park_one(&mut self, i: usize, w0: usize, keep: Option<usize>, dead: &mut [bool]) -> Result<bool> {
        let t0 = Instant::now();
        let (len, to) = (self.snaps[i].toks.len(), self.snaps[i].live_to());
        // the parked rows the snapshot being restored shares stay
        let keep_owner = keep.and_then(|k| self.snaps[k].tail.as_ref().and_then(|t| t.owner));
        let rows = self.m.cache_rows(w0, len);
        let kblk_bytes = self.m.kblk_bytes(w0, len);
        let mtp_slots = self.mtp.as_ref().map_or(0, |m| if self.park_mtp_trim { len.min(m.window()) } else { m.window() });
        let mtp_bytes = mtp_slots * 2 * MTP_SLOT_BYTES;
        let bytes = (rows.iter().map(|r| r.1).sum::<usize>() + kblk_bytes + mtp_bytes).next_multiple_of(4096);
        let cap = self.park.as_ref().map_or(0, |p| p.bytes);
        let off = loop {
            if let Some(o) = fit(&self.snaps, dead, cap, bytes) {
                break o;
            }
            // the least recently used parked snapshot no longer than this one, mid snapshots first (a long conversation
            // costs the most to prefill again; a short one is dropped rather than evict it)
            let lru = (0..self.snaps.len())
                .filter(|&j| j != i && Some(j) != keep && Some(self.snaps[j].id) != keep_owner && !dead[j] && self.snaps[j].owns_park() && self.snaps[j].toks.len() <= len)
                .min_by_key(|&j| (self.snaps[j].kind != Kind::Mid, self.snaps[j].used));
            match lru {
                Some(j) => dead[j] = true,
                None => return Ok(false),
            }
        };
        let old = self.snaps[i].tail.take();
        let host = self.park.as_mut().context("parking without an arena")?.as_mut_slice::<u8>();
        let (mut o, mut oo) = (off, old.as_ref().map_or(0, |t| t.off));
        for &(ptr, n) in &rows {
            // per range: the live rows [w0, to), then the parked rows [to, len)
            let per = n / (len - w0);
            self.m.g.dtoh(&mut host[o..o + per * (to - w0)], ptr)?;
            if old.is_some() {
                let k = per * (len - to);
                host.copy_within(oo..oo + k, o + per * (to - w0));
                oo += k;
            }
            o += n;
        }
        // [QW-S33] pack kblk blocks [w0/4 .. to/4) live + [to/4 .. len/4) parked per attention layer
        let (b0, bt, b1) = (w0 / 4, to / 4, len / 4);
        let (nb_live, nb_old, nb_tot) = (bt - b0, b1 - bt, b1 - b0);
        for ai in 0..self.m.kblk_layers() {
            if nb_live > 0 {
                self.m.kblk_dtoh_layer(ai, b0, nb_live, &mut host[o..o + nb_live * 512])?;
            }
            if old.is_some() && nb_old > 0 {
                let k = nb_old * 512;
                host.copy_within(oo..oo + k, o + nb_live * 512);
                oo += k;
            }
            o += nb_tot * 512;
        }
        if mtp_slots > 0 {
            if let Some(old_t) = &old {
                debug_assert_eq!(old_t.mtp_slots, mtp_slots);
                host.copy_within(oo..oo + mtp_bytes, o);
            } else if let Some(mtp) = &self.mtp {
                let [(kc_ptr, _), (vc_ptr, _)] = mtp.cache_regions();
                let half = mtp_slots * MTP_SLOT_BYTES;
                self.m.g.dtoh(&mut host[o..o + half], kc_ptr)?;
                mtp_vc_dtoh_rows(&self.m.g, vc_ptr, mtp.window(), &mut host[o + half..o + 2 * half], mtp_slots, 0, MTP_V_ROWS)?;
            }
        }
        self.snaps[i].tail = Some(Tail { from: w0, off, bytes, span: len, owner: None, mtp_slots });
        self.metrics.parks.fetch_add(1, Ordering::Relaxed);
        tracing::info!("qwen4exp: parked a {len}-token conversation (positions {w0} .. {to} of {len}, {:.1} MB, mtp {mtp_slots} slots) in {:.0} ms", bytes as f64 / 1e6, t0.elapsed().as_secs_f64() * 1e3);
        Ok(true)
    }

    /// Bring the model to the longest kept prefix of the prompt shorter than it, the live sequence (the last prompt and
    /// the reply tokens committed after it) or a snapshot (the rest is prefilled, the last token for the logits),
    /// compared as keys (`pk`, image::keyed: a cached image matches only the same image); a mid snapshot only where it
    /// holds the state a cold prefill of this prompt (its feeds split at `splits`) has (`mid_resume`). Returns that
    /// prefix's length, where it came from as the dashboard names it (live, snapshot, mid, parked, none) and the cuts of
    /// the state the first feed starts from (`Snapshot::cuts`).
    fn resume(&mut self, pk: &[u32], splits: &[usize]) -> Result<(usize, &'static str, Option<Vec<usize>>)> {
        let n = pk.len();
        let fits = |t: &[u32]| t.len() < n && pk.starts_with(t);
        self.m.force_long_prefill(false);
        // the last request's asynchronous snapshot copy has landed (the snapshots are read, parked or freed below)
        self.m.save_state_wait()?;
        self.m.prefill_first_chunk(0);
        // shared parked rows whose owner was replaced since
        self.prune();
        // the reply's committed tokens folded into the recurrent state (a no-op when settled)
        self.m.settle()?;
        debug_assert_eq!(self.live_keys.len(), self.m.toks.len(), "the live keys follow the live sequence");
        loop {
            let live = fits(&self.live_keys).then_some(self.live_keys.len());
            let mut mid = vec![None; self.snaps.len()];
            for (i, x) in mid.iter_mut().enumerate() {
                if self.snaps[i].kind == Kind::Mid && fits(&self.snaps[i].keys) {
                    *x = self.mid_resume(i, splits, n)?;
                }
            }
            let snap = (0..self.snaps.len())
                .filter(|&i| fits(&self.snaps[i].keys) && (self.snaps[i].kind != Kind::Mid || mid[i].is_some()))
                .max_by_key(|&i| self.snaps[i].keys.len());
            let snap_len = snap.map(|i| self.snaps[i].keys.len());
            let ram_best = live.into_iter().chain(snap_len).max().unwrap_or(0);

            // Check on-disk `.qkc` lines for a strictly longer prefix than RAM holds (RAM wins ties).
            let mut disk_best: Option<(usize, usize, usize, Option<bool>, bool)> = None;
            if self.disk.is_some() {
                let n_lines = self.disk_lines.len();
                for li in 0..n_lines {
                    let n_snaps = self.disk_lines[li].snaps.len();
                    for si in 0..n_snaps {
                        let (pos, kind, cuts) = {
                            let sm = &self.disk_lines[li].snaps[si];
                            (sm.pos, sm.kind, sm.cuts.clone())
                        };
                        if pos <= ram_best || pos >= n || !pk.starts_with(&self.disk_lines[li].keys[..pos]) {
                            continue;
                        }
                        let is_mid = kind == KIND_MID;
                        let mid_ok = if is_mid {
                            let m = self.mid_resume_meta(pos, cuts.as_deref(), splits, n)?;
                            if m.is_none() {
                                continue;
                            }
                            m
                        } else {
                            None
                        };
                        let better = match disk_best {
                            None => true,
                            Some((bl, _, bpos, _, bmid)) => (pos, !is_mid, li) > (bpos, !bmid, bl),
                        };
                        if better {
                            disk_best = Some((li, si, pos, mid_ok, is_mid));
                        }
                    }
                }
            }

            if let Some((li, si, _dpos, mid_ok, _)) = disk_best {
                let mut dead = self.park_from(pk, 0, None)?;
                orphans(&self.snaps, &mut dead);
                let inside = mid_ok == Some(true);
                match self.restore_from_disk(li, si, inside) {
                    Ok((pos_m, cuts, restored_snap)) => {
                        self.metrics.evictions.fetch_add(dead.iter().filter(|&&d| d).count() as u64, Ordering::Relaxed);
                        let mut k = 0;
                        self.snaps.retain(|_| {
                            k += 1;
                            !dead[k - 1]
                        });
                        if let Some(rs) = restored_snap {
                            self.insert_restored_snap(rs);
                        }
                        self.m.force_long_prefill(inside);
                        return Ok((pos_m, "disk", cuts));
                    }
                    Err(e) => {
                        let bad = self.disk_lines.remove(li);
                        tracing::warn!(file = %bad.disk.path.display(), "qwen4exp: disk cache file rejected and deleted: {e:#}");
                        if let Some(d) = &self.disk {
                            d.remove(&bad.disk);
                        }
                        // Partial GPU writes from the rejected file must not pollute subsequent matching.
                        self.m.reset()?;
                        self.live_keys.clear();
                        self.live_cuts = None;
                        self.kv.clear();
                        self.drop_stale();
                        continue;
                    }
                }
            }

            // the source, and the first cache row it changes
            let (src, w0) = match (live, snap, snap_len) {
                (Some(l), _, s) if s.is_none_or(|s| l >= s) => (None, l),
                (_, Some(i), Some(_)) => (Some(i), self.snaps[i].live_to()),
                _ => (None, 0),
            };
            let mut dead = self.park_from(pk, w0, src)?;
            orphans(&self.snaps, &mut dead);
            let (start, from, cuts) = match (src, live) {
                (Some(i), _) => {
                    let s = &self.snaps[i];
                    let from = if s.tail.is_some() {
                        "parked"
                    } else if s.kind == Kind::Mid {
                        "mid"
                    } else {
                        "snapshot"
                    };
                    // inside one of this prompt's feeds (a mid snapshot): its chunks go on from here; else a feed starts here
                    let inside = mid[i] == Some(true);
                    let mut cuts = s.cuts.clone();
                    if let (false, Some(k)) = (inside, cuts.as_mut()) {
                        k.push(s.toks.len());
                    }
                    self.restore(i)?;
                    self.m.force_long_prefill(inside);
                    (self.snaps[i].toks.len(), from, cuts)
                }
                (None, Some(l)) if l == w0 && l > 0 => (l, "live", self.live_cuts.clone().map(|mut k| {
                    k.push(l);
                    k
                })),
                (None, Some(0)) if w0 == 0 => (0, "none", Some(vec![0])),
                _ => {
                    self.m.reset()?;
                    self.live_keys.clear();
                    (0, "none", Some(vec![0]))
                }
            };
            self.metrics.evictions.fetch_add(dead.iter().filter(|&&d| d).count() as u64, Ordering::Relaxed);
            let mut k = 0;
            self.snaps.retain(|_| {
                k += 1;
                !dead[k - 1]
            });
            return Ok((start, from, cuts));
        }
    }

    /// Whether mid snapshot i holds the state a cold prefill of an n-token prompt whose feeds split at `splits` has at
    /// its position x: the same cuts below x, and the cold feed over x, from the last of them, on the long-prompt plan
    /// with a chunk end at x (its layout: `cold_first`). Some(true): x is inside that feed (which goes on from x in the
    /// plan's chunks), Some(false): the feed ends at x; None: not that state.
    fn mid_resume(&mut self, i: usize, splits: &[usize], n: usize) -> Result<Option<bool>> {
        let x = self.snaps[i].keys.len();
        let cuts = self.snaps[i].cuts.clone();
        self.mid_resume_meta(x, cuts.as_deref(), splits, n)
    }

    fn mid_resume_meta(&mut self, x: usize, cuts: Option<&[usize]>, splits: &[usize], n: usize) -> Result<Option<bool>> {
        let Some(o) = cuts.filter(|k| *k == cold_cuts(splits, x).as_slice()).and_then(|k| k.last().copied()) else {
            return Ok(None);
        };
        let e = splits.iter().copied().find(|&s| s >= x).unwrap_or(n);
        let c = self.m.long_prefill_chunk(e - o, false)?;
        Ok(c.filter(|&c| on_grid(x - o, self.cold_first(o, e, c), c)).map(|_| x < e))
    }

    /// Restore snapshot `snap_idx` of `self.disk_lines[line_idx]` from `.qkc` to GPU, verifying all checksums.
    fn restore_from_disk(&mut self, line_idx: usize, snap_idx: usize, inside: bool) -> Result<(usize, Option<Vec<usize>>, Option<Snapshot>)> {
        let t0 = Instant::now();
        let disk_ref = self.disk_lines[line_idx].disk.clone();
        let mut state_buf = HostBuf::new(self.state_bytes)?;
        let bounce = RefCell::new(HostBuf::new(DISK_BOUNCE_BYTES)?);
        let copied_bytes = std::cell::Cell::new(self.state_bytes);

        let (hdr, toks, keys) = {
            let Self { m, mtp, regions, disk, state_bytes, .. } = self;
            let d = disk.as_ref().context("disk cache disabled")?;
            m.reset_for_restore()?;
            d.read_line_streaming(
                &disk_ref,
                snap_idx,
                |src| {
                    let host = &mut state_buf.as_mut_slice::<u8>()[..*state_bytes];
                    src.read_exact(host)?;
                    let mut off = 0;
                    for &(ptr, nb) in regions.iter() {
                        m.g.htod(ptr, &host[off..off + nb])?;
                        off += nb;
                    }
                    Ok(())
                },
                |_seg_i, seg_a, seg_b, src| {
                    let mut bounce = bounce.borrow_mut();
                    let b = bounce.as_mut_slice::<u8>();
                    for (dev_ptr, range_bytes) in m.cache_rows(seg_a, seg_b) {
                        let mut off = 0;
                        while off < range_bytes {
                            let chunk = b.len().min(range_bytes - off);
                            src.read_exact(&mut b[..chunk])?;
                            m.g.htod(dev_ptr + off as u64, &b[..chunk])?;
                            m.g.sync()?;
                            off += chunk;
                        }
                        copied_bytes.set(copied_bytes.get() + range_bytes);
                    }
                    // [QW-S33] stream packed kblk blocks [seg_a/4 .. seg_b/4) per attention layer
                    let (b0, nb) = (seg_a / 4, seg_b / 4 - seg_a / 4);
                    if nb > 0 {
                        let max_blks = (b.len() / 512).max(1);
                        for ai in 0..m.kblk_layers() {
                            let mut bo = 0;
                            while bo < nb {
                                let cblks = max_blks.min(nb - bo);
                                let cb = cblks * 512;
                                src.read_exact(&mut b[..cb])?;
                                m.kblk_htod_layer(ai, b0 + bo, cblks, &b[..cb])?;
                                m.g.sync()?;
                                bo += cblks;
                            }
                            copied_bytes.set(copied_bytes.get() + nb * 512);
                        }
                    }
                    Ok(())
                },
                |mtp_slots, src| {
                    let mut bounce = bounce.borrow_mut();
                    let b = bounce.as_mut_slice::<u8>();
                    let kc_bytes = mtp_slots * MTP_SLOT_BYTES;
                    if let Some(mtp) = mtp.as_ref() {
                        let [(kc_ptr, _), (vc_ptr, _)] = mtp.cache_regions();
                        let mut off = 0;
                        while off < kc_bytes {
                            let chunk = b.len().min(kc_bytes - off);
                            src.read_exact(&mut b[..chunk])?;
                            m.g.htod(kc_ptr + off as u64, &b[..chunk])?;
                            m.g.sync()?;
                            off += chunk;
                        }
                        let row_bytes = mtp_slots * 2;
                        let strip_rows = (b.len() / row_bytes).clamp(1, MTP_V_ROWS);
                        let mut row0 = 0;
                        while row0 < MTP_V_ROWS {
                            let nr = strip_rows.min(MTP_V_ROWS - row0);
                            let nb = nr * row_bytes;
                            src.read_exact(&mut b[..nb])?;
                            mtp_vc_htod_rows(&m.g, vc_ptr, mtp.window(), &b[..nb], mtp_slots, row0, nr)?;
                            m.g.sync()?;
                            row0 += nr;
                        }
                        copied_bytes.set(copied_bytes.get() + 2 * kc_bytes);
                    } else {
                        let mut rem = src.remaining() as usize;
                        while rem > 0 {
                            let chunk = b.len().min(rem);
                            src.read_exact(&mut b[..chunk])?;
                            rem -= chunk;
                        }
                    }
                    Ok(())
                },
            )?
        };

        let sm = &hdr.snaps[snap_idx];
        let pos_m = sm.pos;
        self.m.repool(0, pos_m)?;
        self.m.g.sync()?;

        self.clock += 1;
        self.metrics.restores.fetch_add(1, Ordering::Relaxed);
        self.m.toks = toks[..pos_m].to_vec();
        self.live_keys = keys[..pos_m].to_vec();
        self.m.pos = pos_m;
        if self.kv.len() < pos_m {
            self.kv.resize(pos_m, 0);
        }
        self.kv[..pos_m].copy_from_slice(&keys[..pos_m]);

        // Refresh mtime and move line to MRU (back of `self.disk_lines`)
        if let Some(d) = &self.disk {
            d.touch(&disk_ref);
        }
        let line = self.disk_lines.remove(line_idx);
        self.disk_lines.push(line);

        let mut cuts = sm.cuts.clone();
        if let (false, Some(k)) = (inside, cuts.as_mut()) {
            k.push(pos_m);
        }
        let restored = (self.max_snaps > 0).then(|| Snapshot {
            toks: self.m.toks.clone(),
            keys: self.live_keys.clone(),
            buf: state_buf,
            used: self.clock,
            id: self.clock,
            tail: None,
            kind: Kind::from_u8(sm.kind),
            cuts: sm.cuts.clone(),
        });
        tracing::info!(
            "qwen4exp: restored {pos_m}-token conversation from disk ({:.1} MB, mtp {} slots) in {:.0} ms",
            copied_bytes.get() as f64 / 1e6,
            hdr.mtp_slots,
            t0.elapsed().as_secs_f64() * 1e3
        );
        Ok((pos_m, cuts, restored))
    }

    /// Cache a disk-restored snapshot in `self.snaps` so follow-up turns hit RAM directly.
    fn insert_restored_snap(&mut self, s: Snapshot) {
        if self.max_snaps == 0 || self.snaps.iter().any(|x| x.keys == s.keys) {
            return;
        }
        if self.snaps.len() < self.max_snaps {
            self.snaps.push(s);
            return;
        }
        let lru = (0..self.snaps.len())
            .filter(|&i| s.kind != Kind::Mid || self.snaps[i].kind == Kind::Mid)
            .min_by_key(|&i| (self.snaps[i].kind != Kind::Mid, !covered(&self.snaps, i) || self.snaps[i].kind == Kind::Head, self.snaps[i].used));
        if let Some(i) = lru {
            self.snaps[i] = s;
            self.metrics.evictions.fetch_add(1, Ordering::Relaxed);
        }
    }

    fn disk_bytes(&self) -> u64 {
        self.disk_lines.iter().map(|l| l.disk.bytes).sum()
    }

    /// Group in-RAM snapshots into persistable conversation lines (top uncovered snapshots with their prefix chain,
    /// plus standalone `Head` snapshots so system prompts outlive individual conversations), newest first.
    fn collect_disk_lines(&self) -> Vec<(u64, Vec<usize>, bool)> {
        let mut lines: Vec<(u64, Vec<usize>, bool)> = vec![];
        for top in 0..self.snaps.len() {
            if covered(&self.snaps, top) || self.snaps[top].toks.len() < PARK_MIN {
                continue;
            }
            let top_keys = &self.snaps[top].keys;
            let mut chain: Vec<usize> = (0..self.snaps.len())
                .filter(|&j| top_keys.starts_with(&self.snaps[j].keys))
                .collect();
            chain.sort_by_key(|&j| self.snaps[j].toks.len());
            chain.dedup_by_key(|&mut j| self.snaps[j].toks.len());
            let standalone_head = chain.len() == 1 && self.snaps[chain[0]].kind == Kind::Head;
            lines.push((self.snaps[top].used, chain, standalone_head));
        }
        for h in 0..self.snaps.len() {
            if self.snaps[h].kind != Kind::Head || self.snaps[h].toks.len() < PARK_MIN {
                continue;
            }
            let already = lines.iter().any(|(_, c, _)| c.len() == 1 && c[0] == h);
            if !already {
                lines.push((self.snaps[h].used, vec![h], true));
            }
        }
        lines.sort_by_key(|(used, _, _)| std::cmp::Reverse(*used));
        lines
    }

    fn disk_line_clean(&self, top_keys: &[u32], metas: &[SnapMeta]) -> bool {
        self.disk_lines.iter().any(|l| {
            l.keys == top_keys
                && l.snaps.len() == metas.len()
                && l.snaps.iter().zip(metas).all(|(a, b)| a.pos == b.pos && a.kind == b.kind && a.cuts == b.cuts)
        })
    }

    /// Flush all dirty in-RAM conversation lines to `.qkc` files on disk.
    /// Returns `false` if interrupted by `busy()` or a write error occurred.
    fn flush_disk(&mut self, busy: &dyn Fn() -> bool) -> bool {
        if self.disk.is_none() {
            return true;
        }
        if let Err(e) = self.m.save_state_wait() {
            tracing::warn!("qwen4exp: disk flush save_state_wait: {e:#}");
            return false;
        }
        if let Err(e) = self.m.settle() {
            tracing::warn!("qwen4exp: disk flush settle: {e:#}");
            return false;
        }
        self.prune();
        let candidates = self.collect_disk_lines();
        let mut bounce: Option<HostBuf> = None;

        for (_used, chain, standalone_head) in candidates {
            if busy() {
                return false;
            }
            let top = *chain.last().expect("non-empty line");
            let metas: Vec<SnapMeta> = chain
                .iter()
                .map(|&idx| {
                    let s = &self.snaps[idx];
                    SnapMeta { pos: s.toks.len(), kind: s.kind.to_u8(), used: s.used, cuts: s.cuts.clone() }
                })
                .collect();
            if self.disk_line_clean(&self.snaps[top].keys, &metas) {
                continue;
            }
            // Verify live rows are still valid and mapped before reading GPU memory
            let live_to = self.snaps[top].live_to();
            if live_to > 0 {
                if live_to > self.kv.len() || self.snaps[top].keys[..live_to] != self.kv[..live_to] {
                    continue;
                }
                if self.m.kv_mapped().is_some_and(|(mapped, _)| live_to > mapped) {
                    continue;
                }
            }
            let max_pos = self.snaps[top].toks.len();
            let mtp_slots = match (&self.mtp, &self.snaps[top].tail) {
                (None, _) => 0,
                (Some(_), Some(t)) if t.owner.is_some() => 0,
                (Some(_), Some(t)) => max_pos.min(t.mtp_slots),
                (Some(mtp), None) => max_pos.min(mtp.window()),
            };
            let est = self.disk.as_ref().unwrap().estimate_bytes(max_pos, chain.len(), mtp_slots);
            let has_room = {
                let Self { disk, disk_lines, .. } = self;
                disk.as_mut().unwrap().make_room(disk_lines, est)
            };
            if !has_room {
                tracing::warn!(mb = est / 1_000_000, "qwen4exp: no room on disk (QW_KV_DISK_GB, free space)");
                self.disk_retry = Some(Instant::now() + Duration::from_secs(60));
                return false;
            }
            if bounce.is_none() {
                match HostBuf::new(DISK_BOUNCE_BYTES) {
                    Ok(b) => bounce = Some(b),
                    Err(e) => {
                        tracing::warn!("qwen4exp: disk flush bounce alloc: {e:#}");
                        self.disk_retry = Some(Instant::now() + Duration::from_secs(60));
                        return false;
                    }
                }
            }
            let t0 = Instant::now();
            let write_res = self.write_disk_line(&chain, &metas, mtp_slots, bounce.as_mut().unwrap(), busy);
            match write_res {
                Ok(Some(f)) => {
                    let top_toks = self.snaps[top].toks.clone();
                    let top_keys = self.snaps[top].keys.clone();
                    tracing::info!(
                        tokens = max_pos,
                        snaps = chain.len(),
                        mtp_slots,
                        mb = f.bytes / 1_000_000,
                        ms = t0.elapsed().as_millis() as u64,
                        "qwen4exp: conversation line written to disk"
                    );
                    // Supersede older shorter non-Head lines this line extends (or an older identical standalone Head).
                    let d = self.disk.as_ref().unwrap();
                    self.disk_lines.retain(|old| {
                        let old_is_head = old.snaps.len() == 1 && old.snaps[0].kind == KIND_HEAD;
                        let supersede = if standalone_head {
                            old_is_head && old.keys == top_keys
                        } else {
                            !old_is_head && old.keys.len() <= top_keys.len() && top_keys.starts_with(&old.keys)
                        };
                        if supersede {
                            d.remove(&old.disk);
                        }
                        !supersede
                    });
                    self.disk_lines.push(FoundLine { disk: f, toks: top_toks, keys: top_keys, snaps: metas, mtp_slots });
                }
                Ok(None) => return false,
                Err(e) => {
                    tracing::warn!("qwen4exp: disk cache write failed: {e:#}");
                    self.disk_retry = Some(Instant::now() + Duration::from_secs(60));
                    return false;
                }
            }
        }
        true
    }

    fn write_disk_line(
        &self,
        chain: &[usize],
        metas: &[SnapMeta],
        mtp_slots: usize,
        bounce: &mut HostBuf,
        busy: &dyn Fn() -> bool,
    ) -> Result<Option<qwen_kvdisk::QwenDiskRef>> {
        let top = *chain.last().expect("non-empty line");
        let top_snap = &self.snaps[top];
        let live_to = top_snap.live_to();
        let meta = LineMeta { toks: &top_snap.toks, keys: &top_snap.keys, snaps: metas, mtp_slots };
        let d = self.disk.as_ref().context("disk cache disabled")?;

        // Precompute per-range byte offsets inside `ParkArena` if `top_snap` has a parked tail.
        let (park_range_offs, park_kblk_off, park_kv_total) = match &top_snap.tail {
            Some(t) => {
                let span_len = t.span - t.from;
                let mut offs = Vec::with_capacity(self.kv_row_bytes.len());
                let mut acc = 0usize;
                for &r in &self.kv_row_bytes {
                    offs.push(acc);
                    acc += r * span_len;
                }
                let kblk_off = acc;
                acc += self.m.kblk_bytes(t.from, t.span);
                (offs, kblk_off, acc)
            }
            None => (vec![], 0, 0),
        };

        let bounce = RefCell::new(bounce);
        d.write_line_streaming(
            &meta,
            busy,
            |i, sink| {
                let s = &self.snaps[chain[i]];
                sink.write(&s.buf.as_slice::<u8>()[..self.state_bytes])
            },
            |_seg_i, seg_a, seg_b, sink| {
                let split = live_to.clamp(seg_a, seg_b);
                let live_rows = if split > seg_a { self.m.cache_rows(seg_a, split) } else { vec![] };
                let park_host = top_snap.tail.as_ref().map(|_| self.park.as_ref().expect("park arena").as_slice::<u8>());
                let mut bounce_guard = bounce.borrow_mut();
                let b = bounce_guard.as_mut_slice::<u8>();

                for (r, &per) in self.kv_row_bytes.iter().enumerate() {
                    if split > seg_a {
                        let (dev_ptr, range_bytes) = live_rows[r];
                        let mut off = 0;
                        while off < range_bytes {
                            if busy() {
                                return Ok(false);
                            }
                            let chunk = b.len().min(range_bytes - off);
                            self.m.g.dtoh(&mut b[..chunk], dev_ptr + off as u64)?;
                            self.m.g.sync()?;
                            if !sink.write(&b[..chunk])? {
                                return Ok(false);
                            }
                            off += chunk;
                        }
                    }
                    if seg_b > split {
                        let t = top_snap.tail.as_ref().context("missing parked tail")?;
                        let ph = park_host.expect("park arena");
                        let start = t.off + park_range_offs[r] + (split - t.from) * per;
                        let len = (seg_b - split) * per;
                        if !sink.write(&ph[start..start + len])? {
                            return Ok(false);
                        }
                    }
                }
                // [QW-S33] stream packed kblk blocks [seg_a/4 .. seg_b/4) per attention layer
                let (b_a, b_s, b_b) = (seg_a / 4, split / 4, seg_b / 4);
                let max_blks = (b.len() / 512).max(1);
                for ai in 0..self.m.kblk_layers() {
                    if b_s > b_a {
                        let nb = b_s - b_a;
                        let mut bo = 0;
                        while bo < nb {
                            if busy() {
                                return Ok(false);
                            }
                            let cblks = max_blks.min(nb - bo);
                            let cb = cblks * 512;
                            self.m.kblk_dtoh_layer(ai, b_a + bo, cblks, &mut b[..cb])?;
                            self.m.g.sync()?;
                            if !sink.write(&b[..cb])? {
                                return Ok(false);
                            }
                            bo += cblks;
                        }
                    }
                    if b_b > b_s {
                        let t = top_snap.tail.as_ref().context("missing parked tail")?;
                        let ph = park_host.expect("park arena");
                        let span_blks = t.span / 4 - t.from / 4;
                        let start = t.off + park_kblk_off + (ai * span_blks + (b_s - t.from / 4)) * 512;
                        let len = (b_b - b_s) * 512;
                        if !sink.write(&ph[start..start + len])? {
                            return Ok(false);
                        }
                    }
                }
                Ok(true)
            },
            |sink| {
                if mtp_slots == 0 {
                    return Ok(true);
                }
                let kc_bytes = mtp_slots * MTP_SLOT_BYTES;
                if let Some(t) = &top_snap.tail {
                    let ph = self.park.as_ref().context("park arena")?.as_slice::<u8>();
                    let kc_off = t.off + park_kv_total;
                    let vc_off = kc_off + t.mtp_slots * MTP_SLOT_BYTES;
                    if !sink.write(&ph[kc_off..kc_off + kc_bytes])? {
                        return Ok(false);
                    }
                    if mtp_slots == t.mtp_slots {
                        if !sink.write(&ph[vc_off..vc_off + kc_bytes])? {
                            return Ok(false);
                        }
                    } else {
                        let src_stride = t.mtp_slots * 2;
                        let row_w = mtp_slots * 2;
                        for row in 0..MTP_V_ROWS {
                            let s = vc_off + row * src_stride;
                            if !sink.write(&ph[s..s + row_w])? {
                                return Ok(false);
                            }
                        }
                    }
                } else if let Some(mtp) = &self.mtp {
                    let [(kc_ptr, _), (vc_ptr, _)] = mtp.cache_regions();
                    let mut bounce_guard = bounce.borrow_mut();
                    let b = bounce_guard.as_mut_slice::<u8>();
                    let mut off = 0;
                    while off < kc_bytes {
                        if busy() {
                            return Ok(false);
                        }
                        let chunk = b.len().min(kc_bytes - off);
                        self.m.g.dtoh(&mut b[..chunk], kc_ptr + off as u64)?;
                        self.m.g.sync()?;
                        if !sink.write(&b[..chunk])? {
                            return Ok(false);
                        }
                        off += chunk;
                    }
                    let row_w = mtp_slots * 2;
                    let strip_rows = (b.len() / row_w).clamp(1, MTP_V_ROWS);
                    let mut row0 = 0;
                    while row0 < MTP_V_ROWS {
                        if busy() {
                            return Ok(false);
                        }
                        let nr = strip_rows.min(MTP_V_ROWS - row0);
                        let nb = nr * row_w;
                        mtp_vc_dtoh_rows(&self.m.g, vc_ptr, mtp.window(), &mut b[..nb], mtp_slots, row0, nr)?;
                        self.m.g.sync()?;
                        if !sink.write(&b[..nb])? {
                            return Ok(false);
                        }
                        row0 += nr;
                    }
                }
                Ok(true)
            },
        )
    }

    /// The first chunk of a cold prefill's feed over [o, e) on the long-prompt plan (chunks of c): QW_PREFILL_FIRST_CHUNK
    /// tokens when mid snapshots are on and `mid_min` or more follow them (a chunk end there, a mid snapshot's place),
    /// else c. A function of the feed alone, so a prompt that resumes from a mid snapshot knows its own cold layout.
    fn cold_first(&self, o: usize, e: usize, c: usize) -> usize {
        match self.mid_min.filter(|_| self.max_snaps > 0) {
            Some(min) if self.first > 0 && self.first < c && e - o >= self.first + min => self.first,
            _ => c,
        }
    }

    /// The cold layout request feed j follows (`segs`: positions [a, e) and the cuts of the state at a), as (o, f, c):
    /// its state is a cold prefill's (its cuts are the prompt's cold ones, `splits`; o the last of them), it takes the
    /// long-prompt plan (chunks of c; forced: the first feed's, `resume`), and its chunk ends are the cold feed's over
    /// [o, e) (a first chunk of f, `cold_first`, then chunks of c): it starts at o (`run` cuts its first chunk at f) or
    /// at one of those ends.
    fn cold_grid(&mut self, splits: &[usize], segs: &[(usize, usize, Option<Vec<usize>>)], j: usize) -> Result<Option<(usize, usize, usize)>> {
        let (a, e) = (segs[j].0, segs[j].1);
        let Some(o) = segs[j].2.as_ref().filter(|k| **k == cold_cuts(splits, a + 1)).map(|k| k[k.len() - 1]) else {
            return Ok(None);
        };
        let forced = j == 0 && self.m.long_prefill_forced();
        let Some(c) = self.m.long_prefill_chunk(e - a, forced)? else { return Ok(None) };
        let f = self.cold_first(o, e, c);
        Ok((a == o || on_grid(a - o, f, c)).then_some((o, f, c)))
    }

    /// How a prompt resumed at `start` is fed (`run`): to its first message boundary after the first message when that
    /// takes a head snapshot, to its last message boundary (a snapshot there), then the rest; and whether its end takes
    /// a snapshot (a prompt without message boundaries). From 0: where a cold prefill of it splits.
    fn feeds(&self, prompt: &[u32], start: usize) -> (Option<usize>, Option<usize>, bool) {
        // the prompt to its last message boundary, and a snapshot there: the next turn shares the prompt up to it (and
        // a reply's continuation resumes from the live state). Only a prompt without message boundaries (a raw
        // completion) gets a snapshot at its end: in a chat one would be the longest of its conversation's line, the
        // one parked, but no later prompt extends it (q240: the parked end snapshot left the boundary's dropped)
        let last = self.turn_start.and_then(|ts| prompt.iter().rposition(|&x| x == ts));
        let boundary = last.filter(|&b| b > start && self.max_snaps > 0);
        // [2026-11-18] and first to its first message boundary after the first message (a chat's system prompt and tool
        // schemas, ~19K tokens for an omp agent), with a head snapshot there: another conversation that opens the same
        // way (a new session, another subagent of the same kind) resumes after it, as DeepSeek's system prompt
        // checkpoint lets it (QW_HEAD_SNAP=0: off). A prompt resumed past it (a later turn) takes none.
        let head = self
            .turn_start
            .and_then(|ts| prompt.iter().skip(1).position(|&x| x == ts).map(|i| i + 1))
            .filter(|&h| self.head_min > 0 && h >= self.head_min && h > start && boundary.is_some_and(|b| h < b));
        (head, boundary, last.is_none())
    }

    /// The chunk ends of a request's feeds (`segs`: positions [a, e) and the cuts of the state at a) that take a mid
    /// snapshot, each with its cuts: in a feed on a cold prefill's layout (`cold_grid`), `mid_min` or more before the
    /// prompt's end, where no snapshot is; the last MID_MAX of them.
    fn mid_targets(&mut self, pk: &[u32], splits: &[usize], segs: &[(usize, usize, Option<Vec<usize>>)]) -> Result<Vec<(usize, Vec<usize>)>> {
        let n = pk.len();
        let mut at = vec![];
        let Some(min) = self.mid_min.filter(|_| self.max_snaps > 0) else { return Ok(at) };
        for (j, (a, e, cuts)) in segs.iter().enumerate() {
            let (a, e) = (*a, *e);
            if a + min >= n {
                continue;
            }
            let Some((o, f, c)) = self.cold_grid(splits, segs, j)? else { continue };
            let k = cuts.as_ref().context("a cold feed's cuts")?;
            at.extend((o + f..e).step_by(c).filter(|&p| p > a && p + min <= n && !self.snaps.iter().any(|s| s.keys == pk[..p])).map(|p| (p, k.clone())));
        }
        Ok(at.split_off(at.len().saturating_sub(MID_MAX)))
    }

    /// The first chunk each of a request's feeds (`segs`) is cut at (`QwenGpu::prefill_first_chunk`; 0: none): a feed
    /// from the start of a cold prefill's segment whose layout cuts it short (`cold_grid`)
    fn firsts(&mut self, splits: &[usize], segs: &[(usize, usize, Option<Vec<usize>>)]) -> Result<Vec<usize>> {
        (0..segs.len())
            .map(|j| {
                Ok(match self.cold_grid(splits, segs, j)? {
                    Some((o, f, c)) if segs[j].0 == o && f < c => f,
                    _ => 0,
                })
            })
            .collect()
    }

    /// The prefix cache as the dashboard shows it (after a request's resume and at its end): one entry per
    /// parked conversation (its snapshot's tokens; its earlier turns' snapshots, whose rows the live caches hold, as its
    /// checkpoints; its rows' bytes in the park arena), and the live caches' sequence with the other snapshots.
    fn publish_cache(&self) {
        let parked: Vec<usize> = (0..self.snaps.len()).filter(|&i| self.snaps[i].owns_park()).collect();
        let mut marks = vec![0usize; parked.len()];
        let mut live_marks = 0;
        // the others: live, or sharing a parked one's rows (one of its checkpoints)
        for s in self.snaps.iter().filter(|s| !s.owns_park()) {
            match parked.iter().position(|&p| self.snaps[p].keys.len() > s.keys.len() && self.snaps[p].keys.starts_with(&s.keys)) {
                Some(j) => marks[j] += 1,
                None => live_marks += 1,
            }
        }
        let mut entries: Vec<(u64, CacheEntry)> = parked
            .iter()
            .zip(marks)
            .map(|(&p, marks)| {
                let s = &self.snaps[p];
                (s.used, CacheEntry { tokens: s.toks.len(), marks, bytes: s.tail.as_ref().map_or(0, |t| t.bytes) })
            })
            .collect();
        entries.sort_by_key(|e| e.0);
        self.metrics.set_cache(CacheView {
            enabled: self.max_snaps > 0,
            slots: self.max_snaps,
            budget_bytes: self.park.as_ref().map_or(0, |p| p.bytes),
            bytes: entries.iter().map(|e| e.1.bytes).sum(),
            entries: entries.into_iter().map(|e| e.1).collect(),
            live_tokens: self.m.toks.len(),
            live_marks,
        });
        self.metrics.set_disk_cache(DiskCacheView {
            disk_enabled: self.disk.is_some(),
            disk_bytes: self.disk_bytes() as usize,
            disk_budget_bytes: self.disk.as_ref().map_or(0, |d| d.budget as usize),
            disk_parked: self.disk_lines.len(),
        });
    }

    /// The attention caches are one buffer, indexed by position, so a snapshot (the recurrent state only) is good
    /// while the cached positions below its length still hold its tokens. `kv` is what every position holds (the live
    /// sequence over what longer sequences left past its end), as keys; after feeding, a snapshot that disagrees with
    /// it is dropped.
    fn drop_stale(&mut self) {
        // a snapshot is freed only once its asynchronous copy has landed (a failed wait: the context is gone, no copy runs)
        if let Err(e) = self.m.save_state_wait() {
            tracing::error!("qwen4exp: waiting for a snapshot's copy: {e:#}");
        }
        let live = &self.live_keys;
        if self.kv.len() < live.len() {
            self.kv.resize(live.len(), 0);
        }
        self.kv[..live.len()].copy_from_slice(live);
        let kv = &self.kv;
        let before = self.snaps.len();
        self.snaps.retain(|s| {
            let to = s.live_to();
            to <= kv.len() && s.keys[..to] == kv[..to]
        });
        self.metrics.evictions.fetch_add((before - self.snaps.len()) as u64, Ordering::Relaxed);
        self.prune();
    }

    /// Drop the snapshots whose shared parked rows are gone (`orphans`).
    fn prune(&mut self) {
        let mut dead = vec![false; self.snaps.len()];
        orphans(&self.snaps, &mut dead);
        let mut k = 0;
        self.snaps.retain(|_| {
            k += 1;
            !dead[k - 1]
        });
        self.metrics.evictions.fetch_add(dead.iter().filter(|&&d| d).count() as u64, Ordering::Relaxed);
    }

    fn run(&mut self, prompt: &[u32], p: &GenParams, out: &mut dyn Emit) -> Result<Finish> {
        let n = prompt.len();
        ensure!(n > 0, "empty prompt");
        ensure!(p.images.is_empty(), "the qwen4exp engine has no vision encoder");
        let max_ctx = self.m.max_ctx;
        // a verify window writes up to 8 cells past the position
        ensure!(n + 9 < max_ctx, "the prompt is {n} tokens; the model's context holds {max_ctx}");
        let t0 = Instant::now();
        // the request's images: their positions in the M-RoPE table before anything runs (a restore re-pools keys at
        // them), and the prompt as the prefix cache compares it
        self.m.set_images(prompt, &p.qwen_images)?;
        let mut pk = image::keyed(prompt, &p.qwen_images);
        let ablate = self.ablate_default.map(|d| p.ablate.unwrap_or(d));
        if ablate == Some(false) {
            crate::server::prefix::tag_unablated(&mut pk);
        }
        if let Some(on) = ablate {
            self.m.set_ablate(on);
        }
        // elastic caches: the cells this request can reach mapped first (a restored conversation's rows land in them);
        // after the resume (whose parking saved what other conversations need) a much shorter one gives VRAM back
        let n_new = p.max_new.min(max_ctx - n - 9);
        let reach = n + n_new + 9;
        self.m.kv_grow(reach)?;
        // where a cold prefill of this prompt splits its feeds (the mid snapshots it may resume from hold that one's state)
        let splits: Vec<usize> = {
            let (h, b, _) = self.feeds(prompt, 0);
            h.into_iter().chain(b).collect()
        };
        let (start, from, cuts) = self.resume(&pk, &splits)?;
        if self.m.kv_mapped().is_some_and(|(mapped, _)| mapped >= reach + KV_SLACK) {
            self.m.kv_shrink(reach)?;
        }
        // the dashboard: where the prompt resumed and its conversation tag (one slot), the cache after the
        // resume; the worker's admission (the usage's cached tokens)
        self.metrics.prefill_begin(start, from, metrics::conv_tag(prompt), 0);
        self.publish_cache();
        out.admitted(start);
        // the feeds: to the head and the boundary (a snapshot after each), then the rest (generate_stream); each with
        // the cuts of the state it starts from, a feed after the first starting at a message boundary
        let (head, boundary, save_end) = self.feeds(prompt, start);
        let ends: Vec<usize> = head.into_iter().chain(boundary).chain([n]).collect();
        let mut segs = Vec::with_capacity(ends.len());
        let (mut a, mut cuts) = (start, cuts);
        for &e in &ends {
            if let (true, Some(k)) = (a > start, cuts.as_mut()) {
                k.push(a);
            }
            segs.push((a, e, cuts.clone()));
            a = e;
        }
        let mids = self.mid_targets(&pk, &splits, &segs)?;
        let firsts = self.firsts(&splits, &segs)?;
        self.stats = GenStats { cached_prompt_tokens: start, ..GenStats::default() };
        let s = sampling(p);
        // with prompt lookup, as Strata's server drafts (exact either way: drafts only)
        let mut cfg = SpecCfg { lookup: true, ..SpecCfg::auto(&s) };
        if self.df2.is_some() {
            // [qwen35b-dflash2] its rounds' times, not the MTP's
            cfg.cost_seed[0] = SpecCfg::DF2_COST_SEED;
        }
        // the round times the earlier requests measured replace the fixed seed, a context bucket at a time (its sizes
        // not measured yet then scale from the measured ones); which windows run changes, the tokens do not
        if let Some(l) = &self.cost_learned {
            for (seed, row) in cfg.cost_seed.iter_mut().zip(l) {
                if row.iter().any(|&ms| ms > 0.0) {
                    *seed = *row;
                }
            }
        }
        let mut fin = Finish::Length;
        let mut t1 = None;
        let Self { m, mtp, df2, picker, regions, snaps, spare, max_snaps, clock, metrics, .. } = self;
        let (regions, max_snaps, metrics): (&[(u64, usize)], usize, &Metrics) = (regions, *max_snaps, metrics);
        let c0 = m.expert_stats().map(|x| x.2);
        // the snapshots and their clock: the chunk callback's mid snapshots and the saves after the feeds
        let cache = RefCell::new((snaps, spare, clock));
        // between the batched prefill's chunks: a mid snapshot at the chunk ends chosen (the state there on the stream),
        // then whether to go on (the worker stops a prefill nobody needs any more: its client left and the next request
        // does not continue it, or the drain deadline); the token callback shares `out`
        let out = RefCell::new(out);
        let last_done = std::cell::Cell::new(start);
        let mut keep = |g: &Gpu, done: usize| -> Result<bool> {
            let prev = last_done.get();
            if done > prev {
                metrics.prefilled.fetch_add((done - prev) as u64, Ordering::Relaxed);
                last_done.set(done);
            }
            if let Some((_, k)) = mids.iter().find(|x| x.0 == done) {
                let mut c = cache.borrow_mut();
                let (snaps, spare, clock) = &mut *c;
                if store(&prompt[..done], &pk[..done], regions, snaps, spare, max_snaps, clock, Kind::Mid, Some(k.clone()), &mut |host| copy_regions(g, regions, host))? {
                    metrics.evictions.fetch_add(1, Ordering::Relaxed);
                }
            }
            Ok(out.borrow_mut().prefill_chunk(done))
        };
        for (j, &end) in ends[..ends.len() - 1].iter().enumerate() {
            m.prefill_first_chunk(firsts[j]);
            match super::spec::feed(m, mtp.as_mut(), df2.as_mut(), prompt, end, &mut keep) {
                Err(e) if e.is::<Cancelled>() => return Ok(self.stopped(&pk, start, t0)),
                r => r?,
            }
            let kind = if Some(end) == head { Kind::Head } else { Kind::Boundary };
            let mut c = cache.borrow_mut();
            let (snaps, spare, clock) = &mut *c;
            if save(m, &pk[..end], regions, snaps, spare, max_snaps, clock, kind, segs[j].2.clone())? {
                metrics.evictions.fetch_add(1, Ordering::Relaxed);
            }
        }
        let last_cuts = segs[segs.len() - 1].2.clone();
        m.prefill_first_chunk(firsts[segs.len() - 1]);
        let st = generate_stream(
            m,
            mtp.as_mut(),
            df2.as_mut(),
            picker,
            prompt,
            n_new,
            &s,
            &cfg,
            &mut keep,
            &mut |m| {
                let prev = last_done.get();
                if n > prev {
                    metrics.prefilled.fetch_add((n - prev) as u64, Ordering::Relaxed);
                    last_done.set(n);
                }
                let mut c = cache.borrow_mut();
                let (snaps, spare, clock) = &mut *c;
                if save_end && save(m, &pk[..m.toks.len()], regions, snaps, spare, max_snaps, clock, Kind::Boundary, last_cuts.clone())? {
                    metrics.evictions.fetch_add(1, Ordering::Relaxed);
                }
                t1 = Some(Instant::now());
                Ok(())
            },
            &mut |tok| {
                if out.borrow_mut().token(tok, None) {
                    true
                } else {
                    fin = Finish::Stop;
                    false
                }
            },
        );
        let st = match st {
            Err(e) if e.is::<Cancelled>() => return Ok(self.stopped(&pk, start, t0)),
            r => r?,
        };
        if let Some(l) = self.cost_learned.as_mut() {
            for (row, got) in l.iter_mut().zip(&st.cost_table) {
                for (ms, &g) in row.iter_mut().zip(got) {
                    if g > 0.0 {
                        *ms = g;
                    }
                }
            }
        }
        let t1 = t1.unwrap_or_else(Instant::now);
        self.stats.prefill = Some(t1 - t0);
        self.stats.decode = Some(t1.elapsed());
        self.stats.cpu_busy = match (c0, self.m.expert_stats()) {
            (Some(a), Some(b)) => Some(std::time::Duration::from_secs_f64(b.2 - a)),
            _ => None,
        };
        tracing::info!(
            prompt = n,
            resumed = start,
            from,
            fed = n - start,
            rounds = st.rounds,
            accepted = st.accepted,
            verified = st.verified,
            lookup_rounds = st.lookup_rounds,
            lookup_accepted = st.lookup_acc,
            cpu_picks = st.cpu_picks,
            "qwen4exp prompt in {:.2} s, {:.1} tok/s decode",
            (t1 - t0).as_secs_f64(),
            (st.accepted + st.rounds) as f64 / st.decode_s.max(1e-9)
        );
        // the live sequence as keys: the prompt's, then the reply's tokens; a prefill's state only without the reply's
        let live = &self.m.toks;
        self.live_keys = if live.len() >= n { pk.iter().chain(&live[n..]).copied().collect() } else { pk[..live.len()].to_vec() };
        self.live_cuts = if live.len() == n { last_cuts } else { None };
        self.drop_stale();
        Ok(fin)
    }

    /// A prefill stopped between its chunks (`Cancelled`): the live state holds the prompt's chunks done, a prefix of
    /// it that a later request (the same prompt retried) resumes from; the snapshots it overwrote are dropped.
    fn stopped(&mut self, pk: &[u32], start: usize, t0: Instant) -> Finish {
        let fed = self.m.toks.len();
        self.live_keys = pk[..fed].to_vec();
        self.live_cuts = None;
        self.drop_stale();
        self.stats = GenStats { prefill: Some(t0.elapsed()), cached_prompt_tokens: start, ..GenStats::default() };
        tracing::info!(prompt = pk.len(), resumed = start, fed = fed - start, "qwen4exp prefill stopped between chunks");
        Finish::Cancelled
    }
}

impl Engine for QwenEngine {
    fn generate(&mut self, prompt: &[u32], p: &GenParams, out: &mut dyn Emit) -> Result<Finish> {
        // a request that fails reports its own (empty) stats, not the previous request's
        self.stats = GenStats::default();
        let r = self.run(prompt, p, out);
        if r.is_err() {
            // a pass that failed half way leaves the state unknown: drain every side stream before freeing
            // snapshots and resetting so async copies/kernels cannot touch freed buffers
            if let Err(e) = self.m.g.sync_all() {
                tracing::error!("qwen4exp: sync_all after failed request: {e:#}");
            }
            if let Err(e) = self.m.save_state_wait() {
                tracing::error!("qwen4exp: waiting for a snapshot's copy: {e:#}");
            }
            self.snaps.clear();
            self.kv.clear();
            self.live_keys.clear();
            self.live_cuts = None;
            if let Err(e) = self.m.reset() {
                tracing::error!("qwen4exp reset after a failed request: {e:#}");
            }
        }
        self.publish_cache();
        r
    }

    fn last_stats(&self) -> GenStats {
        self.stats
    }

    fn idle(&mut self, idle: Duration, busy: &dyn Fn() -> bool) {
        let Some(wait) = self.disk_idle else { return };
        if self.disk.is_none() || idle < wait || self.disk_retry.is_some_and(|t| Instant::now() < t) {
            return;
        }
        self.disk_retry = None;
        self.flush_disk(busy);
        self.publish_cache();
    }

    fn shutdown(&mut self) {
        if self.disk.is_some() {
            let t = Instant::now();
            let ok = self.flush_disk(&|| false);
            self.publish_cache();
            tracing::info!(
                ok,
                ms = t.elapsed().as_millis() as u64,
                lines = self.disk_lines.len(),
                mb = self.disk_bytes() / 1_000_000,
                "qwen4exp: conversation cache flushed to disk"
            );
        }
    }
}
