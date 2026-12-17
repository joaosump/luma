//! The live dashboard: `GET /`, also `GET /dashboard` (dashboard/index.html, its files under `/assets/`)
//! and the JSON behind it. `GET /metrics`
//! is the whole state in one object; top-level keys follow Strata's `/metrics` (engine, live, requests, totals,
//! conversation_cache, hardware, hardware_static, history, time). The page polls the smaller pieces instead:
//! `GET /metrics/live` every second (no request records, no history), `GET /metrics/requests?after=<seq>` for the
//! records it has not seen, `GET /metrics/history?since=<unix s>` for the 24-hour history (one row per 10 s) and
//! `GET /metrics/experts` when the expert map's version changes.
//!
//! The engine thread writes request state with a few relaxed atomics (two adds per generated token, one per prefill
//! layer) and takes the `live` / `requests` locks only at a request's start, prefill start, first token and end; with
//! `--slots` several requests are live at once. GPU (NVML, opened with dlopen; absent = no GPU fields), host (/proc,
//! /sys) and speed readings come from a sampler thread on the aux CPUs. It runs from load on (the mock engine: from the
//! first poll) and never stops: once a second while someone polled in the last 10 s, else once per 10 s with the
//! cheap readings only (no NVML PCIe throughput). Health checks and the 24-hour history therefore cover the time
//! nobody watched. No prompt or answer text is kept: a request's conversation tag is a hash of its first prompt
//! token ids.

use std::collections::VecDeque;
use std::ffi::{c_char, c_int, c_uint, c_void};
use std::path::PathBuf;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize};
use std::sync::{Arc, LazyLock, Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use axum::extract::{Query, State};
use axum::http::{HeaderValue, header};
use axum::response::{IntoResponse, Response};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use super::AppState;

/// requests kept (the table and the timeline: ~250 B each); `/metrics` carries the newest REQUESTS_IN_METRICS
const KEEP: usize = 2000;
const REQUESTS_IN_METRICS: usize = 200;
/// sparkline length: one sample per second
const HISTORY: usize = 60;
/// the sampler reads once a second while someone polled this recently, else once per SLOW_STEP
const IDLE_AFTER: Duration = Duration::from_secs(10);
/// the hour-scale history: one row per SLOW_STEP seconds for 24 hours
const SLOW_STEP: f64 = 10.0;
const SLOW_ROWS: usize = 8640;
/// the conversation tag hashes this many prompt token ids from the start
const CONV_BLOCK: usize = 1024;
/// health events kept
const EVENTS: usize = 50;

const PREFILL: u8 = 1;
const DECODE: u8 = 2;

fn unix_now() -> f64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64())
}

/// Recover from a poisoned mutex so a panic on another thread never cascades into `/metrics`.
fn lock_or_recover<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// One finished request, as the engine worker's "done" log line reports it.
#[derive(Debug, Clone, Serialize)]
pub struct Record {
    pub id: String,
    /// unix seconds at the end
    pub time: f64,
    pub finish: String,
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
    pub generated: usize,
    pub queue_ms: u64,
    pub ttft_ms: u64,
    pub prefill_ms: u64,
    pub decode_ms: u64,
    /// new (uncached) prompt tokens per prefill second
    pub prefill_tok_s: f64,
    pub decode_tok_s: f64,
    /// CPU expert worker busy time per generated token (0 when the engine has no worker)
    pub cpu_busy_ms_per_tok: f64,
}

/// A kept record with what the dashboard's timeline adds to it.
#[derive(Debug, Clone, Serialize)]
struct Rec {
    /// 1, 2, ... in finishing order (`/metrics/requests?after=`)
    seq: u64,
    #[serde(flatten)]
    r: Record,
    /// unix seconds when it was queued, and when it left the queue
    start: f64,
    begin: f64,
    /// where its prompt resumed in the conversation cache (`prefix::Resume::name()`; "" when the engine did not say)
    from: &'static str,
    /// conversation tag (`conv_tag`, six hex digits; "" when the engine did not say) and the decode slot
    conv: String,
    slot: usize,
}

#[derive(Default, Serialize)]
struct Totals {
    requests: u64,
    prompt_tokens: u64,
    cached_tokens: u64,
    generated: u64,
    prefill_ms: u64,
    decode_ms: u64,
    /// decode speed since start (requests with at least BENCH_MIN_TOKENS generated)
    decode: Bench,
    /// prefill speed since start by new (uncached) prompt tokens: < 1K, 1K-8K, 8K-32K, >= 32K (at least
    /// BENCH_MIN_TOKENS new): prefill speed depends on the prompt's size
    prefill: [Bench; 4],
}

/// fewer tokens than this time mostly overhead: not counted in the speed statistics
const BENCH_MIN_TOKENS: usize = 16;
/// upper bounds of the prefill buckets (new tokens)
const PREFILL_BUCKETS: [usize; 3] = [1024, 8192, 32768];
/// upper bounds of the context buckets the slow-decode check compares within (prompt + generated tokens)
const CTX_BUCKETS: [usize; 3] = [32768, 131072, 524288];

fn prefill_bucket(new: usize) -> usize {
    PREFILL_BUCKETS.iter().take_while(|&&b| new >= b).count()
}

fn ctx_bucket(ctx: usize) -> usize {
    CTX_BUCKETS.iter().take_while(|&&b| ctx >= b).count()
}

/// One speed statistic: requests, tokens and time (the token-weighted average), the best and the last.
#[derive(Default, Serialize)]
struct Bench {
    requests: u64,
    tokens: u64,
    ms: u64,
    best: f64,
    last: f64,
}

impl Bench {
    fn add(&mut self, tokens: usize, ms: u64) {
        let tps = tokens as f64 / (ms.max(1) as f64 / 1e3);
        self.requests += 1;
        self.tokens += tokens as u64;
        self.ms += ms;
        self.best = self.best.max(tps);
        self.last = tps;
    }

    fn avg(&self) -> Option<f64> {
        (self.ms > 0).then(|| self.tokens as f64 / (self.ms as f64 / 1e3))
    }
}

#[derive(Default)]
struct Requests {
    /// newest first
    ring: VecDeque<Rec>,
    totals: Totals,
    seq: u64,
}

/// A parked conversation, as the dashboard shows it.
#[derive(Debug, Clone, Serialize)]
pub struct CacheEntry {
    pub tokens: usize,
    pub marks: usize,
    pub bytes: usize,
}

/// The engine's conversation cache after its last change (the real engine publishes it; the mock has none).
#[derive(Debug, Clone, Default, Serialize)]
pub struct CacheView {
    pub enabled: bool,
    pub slots: usize,
    pub budget_bytes: usize,
    pub bytes: usize,
    /// oldest first
    pub entries: Vec<CacheEntry>,
    /// tokens in the live KV state and its checkpoints
    pub live_tokens: usize,
    pub live_marks: usize,
}

/// Optional disk-backed KV tier state (`LUMA_KV_DISK_DIR`), published separately via `Metrics::set_disk_cache`.
#[derive(Debug, Clone, Default, Serialize)]
pub struct DiskCacheView {
    pub disk_enabled: bool,
    pub disk_bytes: usize,
    pub disk_budget_bytes: usize,
    pub disk_parked: usize,
}

/// Where the routed experts live (load time).
#[derive(Debug, Clone, Copy, Default, Serialize)]
pub struct ExpertHomes {
    pub gpu0: usize,
    pub gpu1: usize,
    pub arena: usize,
    pub file: usize,
    pub arena_bytes: usize,
}

/// The CPU expert worker's counters (handoff.rs `CpuWorker`), shared: the sampler only loads them.
pub struct WorkerCounters {
    pub busy_ns: Arc<AtomicU64>,
    /// the decode budget's counters; None: the worker counts only its busy time (the Qwen engine's)
    pub detail: Option<WorkerDetail>,
}

/// The DeepSeek CPU expert worker's decode budget counters.
pub struct WorkerDetail {
    /// expert bytes the CPU forward read
    pub fwd_bytes: Arc<AtomicU64>,
    /// [idle between layers, prep, forward] ns
    pub split_ns: Arc<[AtomicU64; 3]>,
    /// lookahead and file-tier counters (`CpuWorker::la`): [4] CPU picks of one-token layers that had a prefetch, [5]
    /// of those the prefetched ones, [7] picks read from the file mapping
    pub la: Arc<[AtomicU64; 11]>,
    /// per layer, four wrapping u16 lanes of decode picks by where they were computed: [GPU-resident, lent tail, CPU
    /// from RAM, CPU from the file mapping]
    pub served: Arc<Vec<AtomicU64>>,
}

/// LUMA_LEND's tail as the sampler sees it: fills `mask[layer * n_experts + e]` and returns whether the
/// tail is switched on
pub type LentFn = Box<dyn Fn(&mut Vec<bool>) -> bool + Send + Sync>;

/// What the real engine tells the dashboard at load (`Metrics::set_engine`); the mock engine has none.
pub struct EngineView {
    pub homes: ExpertHomes,
    pub cpu: Option<WorkerCounters>,
    /// gpumodel's PREFILL_AT: [this pass's word (first position << 32 | tokens << 8 | layer), its unix start ns, the
    /// previous pass's word, the previous pass's ns from its start to this one's]
    pub prefill_at: Option<&'static [AtomicU64; 4]>,
    /// prompt tokens per prefill pass, the layers every pass runs over all its tokens, layers
    pub prefill_chunk: usize,
    pub wide_layers: usize,
    pub layers: usize,
    pub n_experts: usize,
    /// per (layer, expert): 0 GPU0, 1 GPU1, 3 CPU arena, 4 file mapping
    pub tiers: Vec<u8>,
    pub lent: Option<LentFn>,
    /// GPU0's memory by part at load (bytes), the last entries the rest of what is used, then free
    pub vram_parts: Vec<(&'static str, usize)>,
    /// GPU1's, the same way (empty: one GPU)
    pub vram_parts_gpu1: Vec<(&'static str, usize)>,
    /// the engine's GPUs as NVML names them ("GPU-<uuid>"), GPU0 first: the sampler reads these, in this order (NVML
    /// sees every GPU of the box, whatever CUDA_VISIBLE_DEVICES hides); empty: every GPU NVML sees, in its order
    pub gpu_uuids: Vec<String>,
    pub max_context: usize,
    /// the expert order's count files (LUMA_RANK_COUNTS, file names; empty: the --rank file's order) and
    /// the placement fnv it gave
    pub expert_order: String,
    pub placement_fnv: u64,
}

/// A request between its `begin` and `finish`.
struct Live {
    id: String,
    /// PREFILL until its first token, then DECODE
    phase: u8,
    t0: Option<Instant>,
    /// unix s at `begin`, and when its first token came
    begin_unix: f64,
    decode_t0: Option<Instant>,
    prompt_total: usize,
    max_tokens: usize,
    cached: usize,
    /// tokens generated so far (`Metrics::token`)
    generated: Arc<AtomicU64>,
    /// `prefilled` at the prefill's start, and when it started
    read_base: u64,
    prefill_t0: Option<Instant>,
    /// unix ns at the prefill's start (a prefill pass before it is another request's)
    prefill_ns: u64,
    /// the cache source, conversation tag and slot (`prefill_begin`)
    from: &'static str,
    conv: Option<u32>,
    slot: usize,
}

impl Live {
    /// prompt tokens in the KV state so far, and this prefill's mean speed (new tokens / seconds)
    fn read(&self, prefilled: u64) -> (usize, f64) {
        let done = prefilled.saturating_sub(self.read_base) as usize;
        let tps = self.prefill_t0.map_or(0.0, |t| done as f64 / t.elapsed().as_secs_f64().max(1e-3));
        ((self.cached + done).min(self.prompt_total), tps)
    }

    /// tokens in its context now
    fn context(&self, prefilled: u64) -> usize {
        let base = if self.phase == DECODE { self.prompt_total } else { self.read(prefilled).0 };
        base + self.generated.load(Relaxed) as usize
    }
}

#[derive(Debug, Clone, Default, Serialize)]
struct GpuSample {
    /// the engine's GPU number (GPU0, GPU1: `EngineView::gpu_uuids`), else NVML's index
    index: usize,
    name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    util: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    mem_used: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    mem_total: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    temp: Option<u32>,
    /// watts
    #[serde(skip_serializing_if = "Option::is_none")]
    power: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    power_limit: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pcie_gen: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pcie_width: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pcie_max_gen: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pcie_max_width: Option<u32>,
    /// (only while someone polls: NVML takes ~20 ms for it)
    #[serde(skip_serializing_if = "Option::is_none")]
    pcie_rx_mb: Option<f64>,
    /// SM clock (MHz) and NVML's clock event (throttle) reasons, as names
    #[serde(skip_serializing_if = "Option::is_none")]
    sm_clock: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    throttle: Option<Vec<&'static str>>,
    #[serde(skip)]
    throttle_mask: Option<u64>,
}

/// One sampler reading.
#[derive(Debug, Clone, Default, Serialize)]
struct Sample {
    /// unix s of the reading
    t: f64,
    tok_s: f64,
    prefill_tok_s: f64,
    /// CPU expert worker busy share of wall time, and busy ms per decoded token (None: no worker / no tokens)
    #[serde(skip_serializing_if = "Option::is_none")]
    cpu_busy_frac: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    cpu_busy_ms_per_tok: Option<f64>,
    /// the decode budget over the last ~2 s (None: no tokens then): the CPU worker's [idle, prep, forward]
    /// ms per token, wall ms per token, expert bytes read per second of forward (GB/s), file-tier picks per token,
    /// the lookahead's hit rate, and the share of routed picks served from VRAM (GPU-resident or lent)
    #[serde(skip_serializing_if = "Option::is_none")]
    cpu_split_ms_per_tok: Option<[f64; 3]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    step_ms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    cpu_fwd_gbs: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    file_picks_per_tok: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    lookahead_hit: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    vram_served: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    cpu: Option<f64>,
    /// busy % per logical CPU
    #[serde(skip_serializing_if = "Option::is_none")]
    cores: Option<Vec<f32>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    ram_used: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    ram_total: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    ram_available: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    ram_free: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    page_cache: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    swap_used: Option<u64>,
    /// MB/s read back from swap over the last window of at least 10 s (/proc/vmstat pswpin)
    #[serde(skip_serializing_if = "Option::is_none")]
    swap_in_mb: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    anon_huge: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    hugepages_total: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    hugepages_free: Option<u64>,
    /// /proc/pressure "some avg10" (%)
    #[serde(skip_serializing_if = "Option::is_none")]
    psi_mem_some10: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    psi_io_some10: Option<f64>,
    /// the CPU's Tctl (hwmon k10temp), °C
    #[serde(skip_serializing_if = "Option::is_none")]
    cpu_temp: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    disk_read_mb: Option<f64>,
    #[serde(skip)]
    gpus: Vec<GpuSample>,
}

/// Counter readings at one instant; two of them give the rates (`rates`).
#[derive(Debug, Clone, Copy, Default)]
struct Counters {
    t: f64,
    tokens: u64,
    busy: Option<u64>,
    prefilled: u64,
    fwd: u64,
    split: [u64; 3],
    la_picks: u64,
    la_hits: u64,
    file_picks: u64,
    /// decode picks served so far: [GPU-resident, lent, CPU RAM, file]
    served: [u64; 4],
    disk_sectors: Option<u64>,
    /// /proc/stat aggregate (total, idle) jiffies
    cpu: Option<(u64, u64)>,
    /// the worker reports its busy time only (no `WorkerDetail`): no decode budget
    busy_only: bool,
}

/// Rates between two counter readings (the 2-s window and the 10-s history rows).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct Rates {
    tok_s: f64,
    prefill_tok_s: f64,
    busy_frac: Option<f64>,
    busy_ms_per_tok: Option<f64>,
    split_ms_per_tok: Option<[f64; 3]>,
    step_ms: Option<f64>,
    fwd_gbs: Option<f64>,
    file_picks_per_tok: Option<f64>,
    lookahead_hit: Option<f64>,
    vram_served: Option<f64>,
    disk_mb: Option<f64>,
    cpu: Option<f64>,
}

fn rates(a: &Counters, b: &Counters) -> Rates {
    let dt = (b.t - a.t).max(1e-3);
    let dk = b.tokens.saturating_sub(a.tokens);
    let per_tok = |v: u64| (dk > 0).then(|| v as f64 / dk as f64);
    let busy = a.busy.zip(b.busy).map(|(x, y)| y.saturating_sub(x));
    let mut split: [u64; 3] = std::array::from_fn(|i| b.split[i].saturating_sub(a.split[i]));
    // the worker counts the wait before a decode's first layer job (an idle server, a prefill) as idle too: no more of
    // it than the window's wall time leaves
    split[0] = split[0].min(((dt * 1e9) as u64).saturating_sub(split[1] + split[2]));
    let fwd_ns = split[2];
    let (picks, hits) = (b.la_picks.saturating_sub(a.la_picks), b.la_hits.saturating_sub(a.la_hits));
    let served: [u64; 4] = std::array::from_fn(|i| b.served[i].saturating_sub(a.served[i]));
    let all: u64 = served.iter().sum();
    let worker = busy.is_some() && !b.busy_only;
    Rates {
        tok_s: dk as f64 / dt,
        prefill_tok_s: b.prefilled.saturating_sub(a.prefilled) as f64 / dt,
        busy_frac: busy.map(|v| v as f64 * 1e-9 / dt),
        busy_ms_per_tok: busy.and_then(|v| per_tok(v).map(|x| x * 1e-6)),
        split_ms_per_tok: (worker && dk > 0).then(|| split.map(|v| v as f64 * 1e-6 / dk as f64)),
        step_ms: (dk > 0).then(|| dt * 1e3 / dk as f64),
        fwd_gbs: (worker && fwd_ns > 0).then(|| b.fwd.saturating_sub(a.fwd) as f64 / fwd_ns as f64),
        file_picks_per_tok: if worker { per_tok(b.file_picks.saturating_sub(a.file_picks)) } else { None },
        lookahead_hit: (picks > 0).then(|| hits as f64 / picks as f64),
        vram_served: (all > 0).then(|| (served[0] + served[1]) as f64 / all as f64),
        disk_mb: a.disk_sectors.zip(b.disk_sectors).map(|(x, y)| y.saturating_sub(x) as f64 * 512.0 / 1e6 / dt),
        cpu: a.cpu.zip(b.cpu).and_then(|((t0, i0), (t1, i1))| {
            let (dt, di) = (t1.saturating_sub(t0), i1.saturating_sub(i0));
            (dt > 0).then(|| 100.0 * (dt - di.min(dt)) as f64 / dt as f64)
        }),
    }
}

/// Lane-wise wrapping deltas of a `served` word (four u16 lanes) since `prev`.
fn lane_delta(prev: u64, cur: u64) -> [u64; 4] {
    std::array::from_fn(|i| ((cur >> (16 * i)) as u16).wrapping_sub((prev >> (16 * i)) as u16) as u64)
}

/// The hour-scale history's series, one f32 each per row (NaN: no reading; JSON null)
const SLOW_NAMES: [&str; 14] =
    ["tok_s", "prefill_tok_s", "cpu_busy_frac", "cpu_fwd_gbs", "cpu", "gpu_util", "gpu_temp", "gpu_power", "gpu_mem_used_gb", "ram_available_gb", "disk_read_mb", "cpu_temp", "psi_mem", "psi_io"];

/// GPU1's series in the hour-scale history (GPU0's are SLOW_NAMES' gpu_*); sent only when a row has a GPU1 reading
const SLOW_GPU1: [&str; 4] = ["gpu1_util", "gpu1_temp", "gpu1_power", "gpu1_mem_used_gb"];

struct SlowRow {
    t: f64,
    v: [f32; SLOW_NAMES.len()],
    g1: [f32; SLOW_GPU1.len()],
}

fn slow_row(t: f64, r: &Rates, s: &Sample) -> SlowRow {
    let o = |v: Option<f64>| v.map_or(f32::NAN, |v| v as f32);
    let gpu = |i: usize| {
        let g = s.gpus.get(i);
        [
            o(g.and_then(|g| g.util).map(f64::from)),
            o(g.and_then(|g| g.temp).map(f64::from)),
            o(g.and_then(|g| g.power)),
            o(g.and_then(|g| g.mem_used).map(|v| v as f64 / 1e9)),
        ]
    };
    let [util, temp, power, mem] = gpu(0);
    SlowRow {
        t,
        v: [
            r.tok_s as f32,
            r.prefill_tok_s as f32,
            o(r.busy_frac),
            o(r.fwd_gbs),
            o(r.cpu),
            util,
            temp,
            power,
            mem,
            o(s.ram_available.map(|v| v as f64 / 1e9)),
            o(r.disk_mb),
            o(s.cpu_temp),
            o(s.psi_mem_some10),
            o(s.psi_io_some10),
        ],
        g1: gpu(1),
    }
}

/// One health check: what the strip shows, and its level (0 ok, 1 warn, 2 critical; None: no reading).
/// `limit`: the thresholds in words, for the page.
#[derive(Debug, Clone, Serialize, PartialEq)]
struct Check {
    kind: &'static str,
    label: &'static str,
    value: String,
    level: Option<u8>,
    limit: &'static str,
}

/// One GPU's health inputs (None: no reading).
#[derive(Debug, Default, Clone, Copy)]
struct GpuIn {
    temp: Option<u32>,
    throttle: Option<u64>,
    sm_clock: Option<u32>,
}

/// The inputs of the health checks (None: no reading).
#[derive(Debug, Default, Clone)]
struct HealthIn {
    /// the engine's GPUs, GPU0 first (more than one: each GPU's checks are named by its number)
    gpus: Vec<GpuIn>,
    cpu_temp: Option<f64>,
    mem_available: Option<u64>,
    psi_mem: Option<f64>,
    psi_io: Option<f64>,
    swap_used: Option<u64>,
    /// MB/s read back from swap, last >= 10 s
    swap_in: Option<f64>,
    /// the fullest live context, (tokens, max)
    ctx: Option<(usize, usize)>,
    /// disk reads (MB/s) over the last 10-s row when it was all decode (None otherwise)
    decode_disk: Option<f64>,
    /// the bytes of the routed experts the engine reads from the model file (its file tier), estimated from the arena's
    /// mean expert size; None: no file tier
    file_tier_bytes: Option<u64>,
    /// the last 10-s row's decode speed and the median of recent requests in its context bucket (one request decoding)
    decode_vs_median: Option<(f64, f64)>,
}

/// NVML clock event reasons: (bit, name, level). GPU idle and application clock settings are left out.
const THROTTLE: [(u64, &str, u8); 7] =
    [(0x4, "power cap", 0), (0x8, "HW slowdown", 2), (0x10, "sync boost", 0), (0x20, "SW thermal", 1), (0x40, "HW thermal", 2), (0x80, "power brake", 2), (0x100, "display clock", 0)];

fn throttle_names(mask: u64) -> Vec<&'static str> {
    THROTTLE.iter().filter(|t| mask & t.0 != 0).map(|t| t.1).collect()
}

fn level(v: f64, warn: f64, crit: f64) -> u8 {
    if v >= crit {
        2
    } else if v >= warn {
        1
    } else {
        0
    }
}

fn health(h: &HealthIn) -> Vec<Check> {
    let gbs = |b: u64| format!("{:.1} GB", b as f64 / 1e9);
    let mut v = vec![];
    let mut add = |kind, label, limit, value: Option<String>, lv: Option<u8>| v.push(Check { kind, label, value: value.unwrap_or_else(|| "–".into()), level: lv, limit });
    // the RTX 3090 slows down past ~83 °C (target) and hard at ~90; every GPU is held to these. One GPU keeps the
    // plain names; with two, each GPU's pair is named by its number (GPU1's kinds: gpu1_*)
    const NAMES: [[(&str, &str); 2]; 2] = [[("gpu_temp", "GPU 0"), ("gpu_throttle", "GPU 0 clock")], [("gpu1_temp", "GPU 1"), ("gpu1_throttle", "GPU 1 clock")]];
    let one = [[("gpu_temp", "GPU"), ("gpu_throttle", "GPU clock")]];
    let names: &[[(&str, &str); 2]] = if h.gpus.len() > 1 { &NAMES } else { &one };
    // no GPU reading at all: the two checks still show, without a value
    let none = [GpuIn::default()];
    let gpus = if h.gpus.is_empty() { &none[..] } else { &h.gpus[..] };
    for (g, [(tk, tl), (ck, cl)]) in gpus.iter().zip(names) {
        add(tk, tl, "warn at 83 °C, critical at 90 °C", g.temp.map(|t| format!("{t} °C")), g.temp.map(|t| level(t as f64, 83.0, 90.0)));
        let clock = g.sm_clock.map(|c| format!("{c} MHz"));
        add(
            ck,
            cl,
            "warn on SW thermal slowdown; critical on HW slowdown, HW thermal or power brake",
            g.throttle.map(|m| {
                let n = throttle_names(m);
                [clock.unwrap_or_default(), if n.is_empty() { "no throttle".into() } else { n.join(", ") }].into_iter().filter(|s| !s.is_empty()).collect::<Vec<_>>().join(" · ")
            }),
            g.throttle.map(|m| THROTTLE.iter().filter(|t| m & t.0 != 0).map(|t| t.2).max().unwrap_or(0)),
        );
    }
    // Zen 5 holds Tctl at 95 °C at most
    add("cpu_temp", "CPU Tctl", "warn at 90 °C, critical at 95 °C", h.cpu_temp.map(|t| format!("{t:.0} °C")), h.cpu_temp.map(|t| level(t, 90.0, 95.0)));
    // the 2026-10-22 freezes were direct reclaim with most of RAM pinned
    add("mem_available", "RAM available", "warn under 4 GB, critical under 1.5 GB", h.mem_available.map(gbs), h.mem_available.map(|b| level(-(b as f64), -4e9, -1.5e9)));
    add("psi_mem", "PSI memory", "share of time tasks stalled on memory, last 10 s: warn at 5%, critical at 25%", h.psi_mem.map(|p| format!("{p:.1}%")), h.psi_mem.map(|p| level(p, 5.0, 25.0)));
    add("psi_io", "PSI I/O", "share of time tasks stalled on I/O, last 10 s: warn at 30%, critical at 70%", h.psi_io.map(|p| format!("{p:.1}%")), h.psi_io.map(|p| level(p, 30.0, 70.0)));
    // Swap that is written and never read back (cold pages: idle services, freed heap, parked conversations) costs
    // nothing; pages read back while requests run stall them. On a box whose RAM is mostly a pinned expert arena, the
    // kernel keeps some swap in use all the time, so the amount alone is no alarm.
    add(
        "swap",
        "Swap read back",
        "pages read back from swap over the last 10 s: warn at 5 MB/s, critical at 50 MB/s (swap held but not read costs nothing)",
        h.swap_in.map(|r| {
            let held = h.swap_used.filter(|&b| b > 0).map_or("none held".into(), |b| format!("{} held", gbs(b)));
            format!("{r:.1} MB/s · {held}")
        }),
        h.swap_in.map(|r| level(r, 5.0, 50.0)),
    );
    add(
        "context",
        "Context",
        "the fullest live context: warn at 90%, critical at 98%",
        h.ctx.map(|(n, m)| format!("{:.0}%", 100.0 * n as f64 / m.max(1) as f64)),
        h.ctx.map(|(n, m)| level(n as f64 / m.max(1) as f64, 0.9, 0.98)),
    );
    // decode reads its file-tier experts through the page cache: disk reads mean the cache lost them. A file tier larger
    // than the RAM left for the page cache is read from disk on every pick, by design: the reading stays, never a level.
    let outgrown = h.file_tier_bytes.is_some_and(|b| h.mem_available.is_none_or(|a| b > a));
    let (disk_limit, disk_level) = if outgrown {
        ("disk reads over a 10-s window of decode: expected, the file-tier experts outgrow the RAM left for the page cache (informational)", Some(0))
    } else {
        (
            "disk reads over a 10-s window of decode (the page cache lost file-tier experts): warn at 50 MB/s, critical at 300 MB/s",
            Some(h.decode_disk.map_or(0, |d| level(d, 50.0, 300.0))),
        )
    };
    add("decode_disk", "Disk in decode", disk_limit, h.decode_disk.map(|d| format!("{d:.0} MB/s")), disk_level);
    add(
        "slow_decode",
        "Decode vs median",
        "a 10-s window of decode against the median of recent requests at that context: warn under 0.8×",
        h.decode_vs_median.map(|(r, m)| format!("{r:.1} / {m:.1} tok/s")),
        Some(h.decode_vs_median.map_or(0, |(r, m)| u8::from(r < 0.8 * m))),
    );
    v
}

/// A check that is not ok, since when (unix s).
#[derive(Debug, Clone, Serialize)]
struct Alert {
    kind: &'static str,
    label: &'static str,
    level: u8,
    value: String,
    since: f64,
}

/// A check changing level (0: back to ok).
#[derive(Debug, Clone, Serialize)]
struct HealthEvent {
    time: f64,
    kind: &'static str,
    label: &'static str,
    level: u8,
    value: String,
}

#[derive(Default)]
struct HealthState {
    checks: Vec<Check>,
    alerts: Vec<Alert>,
    /// newest last
    events: VecDeque<HealthEvent>,
}

impl HealthState {
    /// Take the new checks: alerts keep their start while their level holds; every level change is an event.
    fn update(&mut self, checks: Vec<Check>, now: f64) {
        let mut alerts = vec![];
        for c in &checks {
            let lv = c.level.unwrap_or(0);
            let old = self.alerts.iter().find(|a| a.kind == c.kind);
            if lv != old.map_or(0, |a| a.level) {
                if self.events.len() == EVENTS {
                    self.events.pop_front();
                }
                self.events.push_back(HealthEvent { time: now, kind: c.kind, label: c.label, level: lv, value: c.value.clone() });
            }
            if lv > 0 {
                let since = old.filter(|a| a.level == lv).map_or(now, |a| a.since);
                alerts.push(Alert { kind: c.kind, label: c.label, level: lv, value: c.value.clone(), since });
            }
        }
        self.alerts = alerts;
        self.checks = checks;
    }
}

/// What the sampler derives besides the samples.
#[derive(Default)]
struct Derived {
    /// decode picks per layer since start: [GPU-resident, lent, CPU RAM, file]
    served: Vec<[u64; 4]>,
    /// the expert map's version (bumped when LUMA_LEND's tail changes) and whether the tail is switched on
    experts_version: u64,
    lent_on: bool,
    /// the 10-s window checks' inputs, kept until the next row
    decode_disk: Option<f64>,
    decode_vs_median: Option<(f64, f64)>,
}

/// Dashboard state shared by the engine thread, the sampler and the HTTP handlers.
pub struct Metrics {
    since: f64,
    born: Instant,
    /// tokens generated since start: the decode loop's one add per token
    tokens: AtomicU64,
    /// prompt tokens prefilled since start (`GpuModel::progress`)
    pub prefilled: Arc<AtomicU64>,
    pub parks: AtomicU64,
    pub restores: AtomicU64,
    pub evictions: AtomicU64,
    /// the requests in progress, oldest first (several with `--slots`)
    live: Mutex<Vec<Live>>,
    requests: Mutex<Requests>,
    cache: Mutex<CacheView>,
    disk_cache: Mutex<DiskCacheView>,
    engine: OnceLock<EngineView>,
    /// model-specific key/value facts shown in the Engine card (`engine.extras`)
    extras: Mutex<Vec<(String, String)>>,
    /// explicit ablation status `(loaded, default_on)` when published by the engine
    ablate: Mutex<Option<(bool, Option<bool>)>>,
    /// the server's context (the first poll sets it when the engine did not)
    max_context: AtomicUsize,
    /// ms since `born` of the last poll
    last_poll: AtomicU64,
    /// the sampler thread, once started (`touch` wakes it when it reads slowly)
    sampler: OnceLock<std::thread::Thread>,
    sampling: AtomicBool,
    history: Mutex<VecDeque<Sample>>,
    /// the newest sample (the 1-s history only fills while someone polls)
    last: Mutex<Sample>,
    slow: Mutex<VecDeque<SlowRow>>,
    derived: Mutex<Derived>,
    health: Mutex<HealthState>,
}

impl Default for Metrics {
    fn default() -> Self {
        Self {
            since: unix_now(),
            born: Instant::now(),
            tokens: AtomicU64::new(0),
            prefilled: Arc::new(AtomicU64::new(0)),
            parks: AtomicU64::new(0),
            restores: AtomicU64::new(0),
            evictions: AtomicU64::new(0),
            live: Mutex::default(),
            requests: Mutex::default(),
            cache: Mutex::default(),
            disk_cache: Mutex::default(),
            engine: OnceLock::new(),
            extras: Mutex::default(),
            ablate: Mutex::default(),
            max_context: AtomicUsize::new(0),
            last_poll: AtomicU64::new(0),
            sampler: OnceLock::new(),
            sampling: AtomicBool::new(false),
            history: Mutex::default(),
            last: Mutex::default(),
            slow: Mutex::default(),
            derived: Mutex::default(),
            health: Mutex::default(),
        }
    }
}

/// A conversation's tag for the timeline: FNV-1a over its first CONV_BLOCK prompt token ids (no text),
/// 24 bits. Turns of one conversation share it once their prompts pass CONV_BLOCK tokens (so do sub-agents with the
/// same system prompt).
pub fn conv_tag(prompt: &[u32]) -> u32 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &t in prompt.iter().take(CONV_BLOCK) {
        for b in t.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    ((h ^ (h >> 32)) & 0xff_ffff) as u32
}

impl Metrics {
    // ---- engine thread

    /// A request leaves the queue: prefill starts. Returns its generated-token counter (`token`).
    pub fn begin(&self, id: &str, prompt_tokens: usize, max_tokens: usize) -> Arc<AtomicU64> {
        let generated = Arc::new(AtomicU64::new(0));
        lock_or_recover(&self.live).push(Live {
            id: id.to_string(),
            phase: PREFILL,
            t0: Some(Instant::now()),
            begin_unix: unix_now(),
            decode_t0: None,
            prompt_total: prompt_tokens,
            max_tokens,
            cached: 0,
            generated: generated.clone(),
            read_base: self.prefilled.load(Relaxed),
            prefill_t0: None,
            prefill_ns: 0,
            from: "",
            conv: None,
            slot: 0,
        });
        generated
    }

    /// The engine chose its cache source: `cached` prompt tokens are already in the KV state (resumed `from`, a
    /// `prefix::Resume::name()`), the rest is prefilled, in decode slot `slot`; `conv` is the conversation's tag
    /// (`conv_tag`). (The newest request's: one prompt is prefilled at a time, right after its `begin`.)
    pub fn prefill_begin(&self, cached: usize, from: &'static str, conv: u32, slot: usize) {
        let mut g = lock_or_recover(&self.live);
        if let Some(l) = g.last_mut() {
            l.cached = cached;
            l.read_base = self.prefilled.load(Relaxed);
            l.prefill_t0 = Some(Instant::now());
            l.prefill_ns = (unix_now() * 1e9) as u64;
            l.from = from;
            l.conv = Some(conv);
            l.slot = slot;
        }
    }

    /// The request's first token was sampled.
    pub fn decoding(&self, id: &str) {
        if let Some(l) = lock_or_recover(&self.live).iter_mut().find(|l| l.id == id) {
            l.phase = DECODE;
            l.decode_t0 = Some(Instant::now());
        }
    }

    /// One generated token (the per-token path: relaxed adds), counted on the request's counter from `begin`.
    #[inline]
    pub fn token(&self, generated: &AtomicU64) {
        self.tokens.fetch_add(1, Relaxed);
        generated.fetch_add(1, Relaxed);
    }

    pub fn finish(&self, r: Record) {
        let live = {
            let mut g = lock_or_recover(&self.live);
            let i = g.iter().position(|l| l.id == r.id);
            i.map(|i| g.remove(i))
        };
        let mut g = lock_or_recover(&self.requests);
        let Requests { ring, totals: t, seq } = &mut *g;
        t.requests += 1;
        t.prompt_tokens += r.prompt_tokens as u64;
        t.cached_tokens += r.cached_tokens as u64;
        t.generated += r.generated as u64;
        t.prefill_ms += r.prefill_ms;
        t.decode_ms += r.decode_ms;
        // decode speed over the tokens after the first (the first comes with the prefill), as the request rows show it
        if r.generated >= BENCH_MIN_TOKENS && r.decode_ms > 0 {
            t.decode.add(r.generated - 1, r.decode_ms);
        }
        let new = r.prompt_tokens.saturating_sub(r.cached_tokens);
        if new >= BENCH_MIN_TOKENS && r.prefill_ms > 0 {
            t.prefill[prefill_bucket(new)].add(new, r.prefill_ms);
        }
        if ring.len() == KEEP {
            ring.pop_back();
        }
        *seq += 1;
        let begin = live.as_ref().map_or(r.time - (r.prefill_ms + r.decode_ms) as f64 / 1e3, |l| l.begin_unix);
        ring.push_front(Rec {
            seq: *seq,
            start: begin - r.queue_ms as f64 / 1e3,
            begin,
            from: live.as_ref().map_or("", |l| l.from),
            conv: live.as_ref().and_then(|l| l.conv).map_or_else(String::new, |c| format!("{c:06x}")),
            slot: live.as_ref().map_or(0, |l| l.slot),
            r,
        });
    }

    pub fn set_cache(&self, v: CacheView) {
        *lock_or_recover(&self.cache) = v;
    }

    pub fn set_disk_cache(&self, v: DiskCacheView) {
        *lock_or_recover(&self.disk_cache) = v;
    }

    pub fn set_extras(&self, extras: Vec<(String, String)>) {
        *lock_or_recover(&self.extras) = extras;
    }

    pub fn set_ablate(&self, loaded: bool, default_on: Option<bool>) {
        *lock_or_recover(&self.ablate) = Some((loaded, default_on));
    }

    /// Load time: the engine's view (expert placement, the CPU worker's counters, prefill progress, VRAM parts); the
    /// sampler starts here and runs from now on.
    pub fn set_engine(self: &Arc<Self>, v: EngineView) {
        if v.max_context > 0 {
            self.max_context.store(v.max_context, Relaxed);
        }
        let _ = self.engine.set(v);
        self.start_sampler();
    }

    // ---- sampler

    fn start_sampler(self: &Arc<Self>) {
        if self.sampling.swap(true, Relaxed) {
            return;
        }
        let me = self.clone();
        match std::thread::Builder::new().name("luma-metrics".into()).spawn(move || me.sample_loop()) {
            Ok(h) => {
                let _ = self.sampler.set(h.thread().clone());
            }
            Err(e) => {
                tracing::warn!("dashboard sampler thread: {e}");
                self.sampling.store(false, Relaxed);
            }
        }
    }

    fn polled(&self) -> bool {
        let polled = Duration::from_millis(self.last_poll.load(Relaxed));
        self.last_poll.load(Relaxed) > 0 && self.born.elapsed().saturating_sub(polled) <= IDLE_AFTER
    }

    /// A poll: the sampler reads once a second from now on (started if needed, woken if it reads slowly).
    fn touch(self: &Arc<Self>, ctx: usize) {
        let was = self.polled();
        self.last_poll.store(self.born.elapsed().as_millis().max(1) as u64, Relaxed);
        if self.max_context.load(Relaxed) == 0 {
            self.max_context.store(ctx, Relaxed);
        }
        self.start_sampler();
        if !was {
            if let Some(t) = self.sampler.get() {
                t.unpark();
            }
        }
    }

    /// The counters now; `served` (per layer, the previous words) turns the workers' lanes into totals.
    fn counters(&self, prev_words: &mut Vec<u64>) -> Counters {
        let mut c = Counters { t: unix_now(), tokens: self.tokens.load(Relaxed), prefilled: self.prefilled.load(Relaxed), ..Default::default() };
        let Some(w) = self.engine.get().and_then(|e| e.cpu.as_ref()) else { return c };
        c.busy = Some(w.busy_ns.load(Relaxed));
        let Some(w) = &w.detail else {
            c.busy_only = true;
            return c;
        };
        c.fwd = w.fwd_bytes.load(Relaxed);
        c.split = std::array::from_fn(|i| w.split_ns[i].load(Relaxed));
        (c.la_picks, c.la_hits, c.file_picks) = (w.la[4].load(Relaxed), w.la[5].load(Relaxed), w.la[7].load(Relaxed));
        let mut d = lock_or_recover(&self.derived);
        prev_words.resize(w.served.len(), 0);
        d.served.resize(w.served.len(), [0; 4]);
        for (l, word) in w.served.iter().enumerate() {
            let cur = word.load(Relaxed);
            let dl = lane_delta(prev_words[l], cur);
            prev_words[l] = cur;
            for i in 0..4 {
                d.served[l][i] += dl[i];
            }
        }
        c.served = std::array::from_fn(|i| d.served.iter().map(|s| s[i]).sum());
        c
    }

    /// LUMA_LEND's tail now: bump the map's version when its mask changed.
    fn check_lent(&self, mask: &mut Vec<bool>, print: &mut u64) {
        let Some(f) = self.engine.get().and_then(|e| e.lent.as_ref()) else { return };
        let on = f(mask);
        let h = mask.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| (h ^ b as u64).wrapping_mul(0x0000_0100_0000_01b3));
        let mut d = lock_or_recover(&self.derived);
        d.lent_on = on;
        if h != *print {
            *print = h;
            d.experts_version += 1;
        }
    }

    fn sample_loop(&self) {
        crate::cpu::pool::pin_to_set(crate::cpu::pool::aux_cpus());
        let mut host = HostReader::default();
        // counter readings: the last three (the ~2 s window, as Strata does) and the last history row's
        let mut win: VecDeque<Counters> = VecDeque::new();
        let mut row0: Option<Counters> = None;
        let (mut words, mut mask, mut print) = (vec![], vec![], 0u64);
        // (the mock engine has no expert map: version 0)
        if self.engine.get().is_some() {
            lock_or_recover(&self.derived).experts_version = 1;
        }
        let mut was_polled = false;
        loop {
            let polled = self.polled();
            if polled != was_polled {
                // a 1-s window and sparkline would mix in 10-s steps
                win.clear();
                if polled {
                    lock_or_recover(&self.history).clear();
                }
                was_polled = polled;
            }
            let t_read = Instant::now();
            let mut s = Sample::default();
            let (cpu, disk) = host.read(&mut s);
            let mut c = self.counters(&mut words);
            (c.cpu, c.disk_sectors) = (cpu, disk);
            s.t = c.t;
            // NVML's PCIe throughput costs ~20 ms per GPU: only while someone looks. The engine's GPUs, GPU0 first
            // (NVML lists every GPU of the box, also those CUDA_VISIBLE_DEVICES hides from the engine)
            let uuids = self.engine.get().map_or(&[][..], |e| &e.gpu_uuids[..]);
            s.gpus = NVML.as_ref().map_or_else(Vec::new, |n| n.sample(polled, uuids));
            win.push_back(c);
            while win.len() > 3 {
                win.pop_front();
            }
            if let (Some(a), true) = (win.front(), win.len() > 1) {
                let r = rates(a, &c);
                s.tok_s = r.tok_s;
                // from the prefilled-token counter (added layer by layer), like decode's
                s.prefill_tok_s = r.prefill_tok_s;
                s.cpu_busy_frac = r.busy_frac;
                s.cpu_busy_ms_per_tok = r.busy_ms_per_tok;
                s.cpu_split_ms_per_tok = r.split_ms_per_tok;
                s.step_ms = r.step_ms;
                s.cpu_fwd_gbs = r.fwd_gbs;
                s.file_picks_per_tok = r.file_picks_per_tok;
                s.lookahead_hit = r.lookahead_hit;
                s.vram_served = r.vram_served;
            }
            // the history row: every SLOW_STEP seconds of wall time
            match row0 {
                None => row0 = Some(c),
                Some(a) if (c.t / SLOW_STEP).floor() > (a.t / SLOW_STEP).floor() => {
                    let r = rates(&a, &c);
                    self.window_checks(&r);
                    let mut h = lock_or_recover(&self.slow);
                    if h.len() == SLOW_ROWS {
                        h.pop_front();
                    }
                    // (whole seconds: the page asks for the rows after the last one it has)
                    h.push_back(slow_row(c.t.round(), &r, &s));
                    row0 = Some(c);
                }
                Some(_) => {}
            }
            self.check_lent(&mut mask, &mut print);
            self.check_health(&s);
            if polled {
                let mut h = lock_or_recover(&self.history);
                if h.len() == HISTORY {
                    h.pop_front();
                }
                h.push_back(s.clone());
            }
            *lock_or_recover(&self.last) = s;
            let wait = if polled {
                Duration::from_secs(1).saturating_sub(t_read.elapsed())
            } else {
                let now = unix_now();
                Duration::from_secs_f64(((now / SLOW_STEP).floor() + 1.0) * SLOW_STEP - now + 0.05)
            };
            std::thread::park_timeout(wait);
        }
    }

    /// The checks over one history row: disk reads while only decode ran, and decode speed against recent requests in
    /// the same context bucket (one request decoding through the whole row).
    fn window_checks(&self, r: &Rates) {
        let decode_only = r.tok_s > 0.0 && r.prefill_tok_s == 0.0;
        let one = {
            let g = lock_or_recover(&self.live);
            let prefilled = self.prefilled.load(Relaxed);
            match g.as_slice() {
                [l] if l.phase == DECODE && l.decode_t0.is_some_and(|t| t.elapsed().as_secs_f64() > SLOW_STEP) => Some(l.context(prefilled)),
                _ => None,
            }
        };
        let median = one.filter(|_| decode_only).and_then(|ctx| {
            let g = lock_or_recover(&self.requests);
            let b = ctx_bucket(ctx);
            let mut v: Vec<f64> = g
                .ring
                .iter()
                .filter(|x| x.r.generated >= BENCH_MIN_TOKENS && x.r.decode_tok_s > 0.0 && ctx_bucket(x.r.prompt_tokens + x.r.generated) == b)
                .take(50)
                .map(|x| x.r.decode_tok_s)
                .collect();
            (v.len() >= 5).then(|| {
                v.sort_by(f64::total_cmp);
                v[v.len() / 2]
            })
        });
        let mut d = lock_or_recover(&self.derived);
        d.decode_disk = if decode_only { r.disk_mb } else { None };
        d.decode_vs_median = median.map(|m| (r.tok_s, m));
    }

    fn check_health(&self, s: &Sample) {
        let max = self.max_context.load(Relaxed);
        let ctx = {
            let g = lock_or_recover(&self.live);
            let prefilled = self.prefilled.load(Relaxed);
            g.iter().map(|l| l.context(prefilled)).max()
        };
        let (decode_disk, decode_vs_median) = {
            let d = lock_or_recover(&self.derived);
            (d.decode_disk, d.decode_vs_median)
        };
        let h = HealthIn {
            gpus: s.gpus.iter().map(|g| GpuIn { temp: g.temp, throttle: g.throttle_mask, sm_clock: g.sm_clock }).collect(),
            cpu_temp: s.cpu_temp,
            mem_available: s.ram_available,
            psi_mem: s.psi_mem_some10,
            psi_io: s.psi_io_some10,
            swap_used: s.swap_used,
            swap_in: s.swap_in_mb,
            ctx: ctx.filter(|_| max > 0).map(|n| (n, max)),
            decode_disk,
            file_tier_bytes: self.engine.get().map(|e| e.homes).filter(|h| h.file > 0).map(|h| {
                if h.arena > 0 { (h.arena_bytes / h.arena * h.file) as u64 } else { u64::MAX }
            }),
            decode_vs_median,
        };
        lock_or_recover(&self.health).update(health(&h), s.t);
    }

    // ---- /metrics

    /// Where the prefill of `l` is: chunk and layer of its pass, the last finished pass's speed, and ETAs.
    fn prefill_pos(&self, l: &Live, read: usize, mean_tps: f64) -> Map<String, Value> {
        let mut v = Map::new();
        let Some(e) = self.engine.get() else { return v };
        let chunk = e.prefill_chunk.max(1);
        let new = l.prompt_total.saturating_sub(l.cached);
        let remaining = l.prompt_total.saturating_sub(read);
        let mut chunks = new.div_ceil(chunk).max(1);
        if let Some(at) = e.prefill_at.filter(|at| at[1].load(Relaxed) >= l.prefill_ns && l.prefill_ns > 0) {
            let w = at[0].load(Relaxed);
            let (p0, tn, li) = ((w >> 32) as usize, ((w >> 8) & 0xff_ffff) as usize, (w & 0xff) as usize);
            let i = p0.saturating_sub(l.cached).div_ceil(chunk) + 1;
            chunks = chunks.max(i);
            let last = p0 + tn >= l.prompt_total;
            v.insert("chunk".into(), json!(i));
            v.insert("layer".into(), json!(li + 1));
            v.insert("layers".into(), json!(if last { e.layers } else { e.wide_layers }));
            v.insert("pass_tokens".into(), json!(tn));
            // the previous pass, when it was this request's
            let (pw, pns, start) = (at[2].load(Relaxed), at[3].load(Relaxed), at[1].load(Relaxed));
            let (pp0, ptn) = ((pw >> 32) as usize, ((pw >> 8) & 0xff_ffff) as usize);
            if pns > 0 && pp0 >= l.cached && pp0 < p0 && start.saturating_sub(pns) >= l.prefill_ns {
                let rate = ptn as f64 / (pns as f64 * 1e-9);
                v.insert("last_chunk_tok_s".into(), json!(rate));
                // attention cost grows with position: the last pass's speed bounds the rest from below
                v.insert("eta_s".into(), json!(remaining as f64 / rate.max(1e-3)));
            }
        }
        v.insert("chunks".into(), json!(chunks));
        if mean_tps > 0.0 && read > l.cached {
            v.insert("eta_optimistic_s".into(), json!(remaining as f64 / mean_tps));
        }
        // before a pass finished: this server's average for prompts of the size
        if let Some(avg) = lock_or_recover(&self.requests).totals.prefill[prefill_bucket(new)].avg() {
            v.insert("eta_prior_s".into(), json!(remaining as f64 / avg.max(1e-3)));
        }
        v
    }

    /// `full`: the whole state (`/metrics`); else the live object (`/metrics/live`), with the 60-s sparkline series
    /// when `spark`.
    fn snapshot(&self, st: &AppState, full: bool, spark: bool) -> Value {
        let last = lock_or_recover(&self.last).clone();

        // the request being prefilled, else the oldest decoding one; with --slots all of them under "active"
        let live = {
            let g = lock_or_recover(&self.live);
            let prefilled = self.prefilled.load(Relaxed);
            let row = |l: &Live| {
                let (read, prefill_tps) = l.read(prefilled);
                let ttft_s = l.t0.zip(l.decode_t0).map(|(t0, dt0)| dt0.saturating_duration_since(t0).as_secs_f64());
                let mut v = json!({
                    "id": l.id,
                    "state": if l.phase == PREFILL { "prefill" } else { "decode" },
                    "prompt_tokens": l.prompt_total,
                    "prompt_total": l.prompt_total,
                    "prompt_read": if l.phase == DECODE { l.prompt_total } else { read },
                    "cached_tokens": l.cached,
                    "generated": l.generated.load(Relaxed),
                    "max_tokens": l.max_tokens,
                    "elapsed_s": l.t0.map_or(0.0, |t| t.elapsed().as_secs_f64()),
                    "prefill_tok_s": if l.phase == PREFILL { prefill_tps } else { 0.0 },
                    "from": l.from,
                    "conv": l.conv.map(|c| format!("{c:06x}")),
                    "slot": l.slot,
                    "begin": l.begin_unix,
                    "decode_s": l.decode_t0.map(|t| t.elapsed().as_secs_f64()),
                    "ttft_s": ttft_s,
                });
                if l.phase == PREFILL && l.prefill_t0.is_some() {
                    v.as_object_mut().unwrap().extend(self.prefill_pos(l, read, prefill_tps));
                }
                v
            };
            let main = g.iter().find(|l| l.phase == PREFILL).or_else(|| g.first());
            let mut v = main.map_or_else(
                || json!({"state": "idle", "id": "", "prompt_tokens": 0, "prompt_total": 0, "prompt_read": 0, "cached_tokens": 0, "generated": 0, "max_tokens": 0, "elapsed_s": 0.0, "prefill_tok_s": 0.0}),
                row,
            );
            let decoding = g.iter().any(|l| l.phase == DECODE);
            v["queued"] = json!(st.engine.pending().saturating_sub(g.len()));
            v["tok_s"] = json!(if decoding { last.tok_s } else { 0.0 });
            v["cpu_busy_ms_per_tok"] = json!(if decoding { last.cpu_busy_ms_per_tok.unwrap_or(0.0) } else { 0.0 });
            v["slots"] = json!(st.engine.slots);
            v["active"] = Value::from(g.iter().map(row).collect::<Vec<_>>());
            v
        };

        let (requests, totals, seq) = {
            let g = lock_or_recover(&self.requests);
            let mut t = serde_json::to_value(&g.totals).unwrap_or_default();
            t["since"] = json!(self.since);
            let req = full.then(|| Value::from(g.ring.iter().take(REQUESTS_IN_METRICS).map(|r| serde_json::to_value(r).unwrap_or_default()).collect::<Vec<_>>()));
            (req, t, g.seq)
        };

        let cache_view = lock_or_recover(&self.cache).clone();
        let disk_cache = lock_or_recover(&self.disk_cache).clone();
        let mut cache = serde_json::to_value(&cache_view).unwrap_or_default();
        cache["parked"] = json!(cache_view.entries.len());
        cache["parks"] = json!(self.parks.load(Relaxed));
        cache["restores"] = json!(self.restores.load(Relaxed));
        cache["evictions"] = json!(self.evictions.load(Relaxed));
        cache["disk_enabled"] = json!(disk_cache.disk_enabled);
        cache["disk_bytes"] = json!(disk_cache.disk_bytes);
        cache["disk_budget_bytes"] = json!(disk_cache.disk_budget_bytes);
        cache["disk_parked"] = json!(disk_cache.disk_parked);

        // hardware: the latest sample, `gpus` the engine's GPUs (GPU0 first); GPU 0's readings also under Strata's flat
        // gpu_* names
        let mut hw = match serde_json::to_value(&last) {
            Ok(Value::Object(m)) => m,
            _ => Map::new(),
        };
        if let Some(g0) = last.gpus.first() {
            if let Ok(Value::Object(m)) = serde_json::to_value(g0) {
                for (k, v) in m.into_iter().filter(|(k, _)| k != "index") {
                    hw.insert(format!("gpu_{k}"), v);
                }
            }
        }
        hw.insert("gpus".into(), serde_json::to_value(&last.gpus).unwrap_or_default());
        hw.insert("cpu_busy_ms_per_tok".into(), json!(last.cpu_busy_ms_per_tok.unwrap_or(0.0)));
        hw.insert("cpu_busy_frac".into(), json!(last.cpu_busy_frac.unwrap_or(0.0)));

        let ev = self.engine.get();
        let homes = ev.map(|e| e.homes).unwrap_or_default();
        let ram_parts = ram_parts_value(&last, homes, cache_view.bytes as u64);

        let (cpu_name, threads) = &*CPU_INFO;
        let mut hs = json!({"cpu_name": cpu_name, "threads": threads, "core_roles": CORE_ROLES.0, "core_group": CORE_ROLES.1});
        if let Some(g) = last.gpus.first() {
            hs["gpu_name"] = json!(g.name);
            hs["gpu_names"] = json!(last.gpus.iter().map(|g| &g.name).collect::<Vec<_>>());
        }

        let (experts_version, lent_on) = {
            let d = lock_or_recover(&self.derived);
            (d.experts_version, d.lent_on)
        };
        let health = {
            let h = lock_or_recover(&self.health);
            json!({"checks": h.checks, "alerts": h.alerts, "events": h.events})
        };

        let (life_str, life_error) = match st.engine.life.state() {
            super::engine::LifeState::Loading => ("loading", None),
            super::engine::LifeState::Ready if st.engine.life.draining() => ("draining", None),
            super::engine::LifeState::Ready => ("ready", None),
            super::engine::LifeState::Failed(msg) => ("failed", Some(msg)),
            super::engine::LifeState::Stopped => ("draining", None),
        };
        let (ablate, ablate_default) = match *lock_or_recover(&self.ablate) {
            Some(v) => v,
            None if ev.is_some() && st.qwen.is_none() => {
                let loaded = std::env::var_os("LUMA_ABLATE").is_some();
                let def = loaded.then(|| std::env::var("LUMA_ABLATE_DEFAULT").ok().and_then(|v| v.parse::<f64>().ok()).unwrap_or(1.0) != 0.0);
                (loaded, def)
            }
            None => (false, None),
        };
        let extras = lock_or_recover(&self.extras).clone();

        let mut engine_obj = json!({
            "model": st.cfg.model_name,
            "max_context": st.cfg.ctx,
            "life": life_str,
            "ablate": ablate,
            "ablate_default": ablate_default,
            "extras": extras,
            // the Qwen engine takes images through its own encoder (--vision-encoder), not the DeepSeek tower
            "images": st.cfg.vision || st.qwen.as_ref().is_some_and(|q| q.vision.is_some()),
            "experts": homes,
            "experts_version": experts_version,
            "lent_tail": ev.is_some_and(|e| e.lent.is_some()),
            // the CPU worker's decode budget (idle / prep / forward, reads, lookahead, picks served per layer):
            // the DeepSeek worker counts it; the Qwen worker counts only its busy time
            "budget": ev.and_then(|e| e.cpu.as_ref()).is_some_and(|c| c.detail.is_some()),
            "lent_on": lent_on,
            "vram_parts": ev.map_or_else(Vec::new, |e| e.vram_parts.iter().map(|(n, b)| json!({"name": n, "bytes": b})).collect()),
            "vram_parts_gpu1": ev.map_or_else(Vec::new, |e| e.vram_parts_gpu1.iter().map(|(n, b)| json!({"name": n, "bytes": b})).collect()),
            "prefill_chunk": ev.map_or(0, |e| e.prefill_chunk),
            "expert_order": ev.map(|e| e.expert_order.clone()),
            "placement_fnv": ev.filter(|e| e.placement_fnv != 0).map(|e| format!("{:016x}", e.placement_fnv)),
            "playground": playground_on(),
            // the build, as the dashboard's Engine card and the header mark's title show it
            "version": crate::VERSION,
            "commit": crate::COMMIT,
        });
        if let Some(err) = life_error {
            engine_obj["life_error"] = json!(err);
        }

        let mut out = json!({
            "time": unix_now(),
            "engine": engine_obj,
            "live": live,
            "requests_kept": KEEP,
            "requests_seq": seq,
            "history_step": SLOW_STEP,
            "history_last": lock_or_recover(&self.slow).back().map_or(0.0, |r| r.t),
            "totals": totals,
            "conversation_cache": cache,
            "hardware": hw,
            "hardware_static": hs,
            "memory": {"ram_parts": ram_parts},
            "health": health,
        });
        if let Some(r) = requests {
            out["requests"] = r;
        }
        if full || spark {
            let hist = lock_or_recover(&self.history);
            let series = |f: &dyn Fn(&Sample) -> Option<f64>| Value::from(hist.iter().map(|s| f(s).map_or(Value::Null, Value::from)).collect::<Vec<_>>());
            fn gpu(s: &Sample, i: usize) -> Option<&GpuSample> {
                s.gpus.get(i)
            }
            let mut h = json!({
                "t": series(&|s| Some(s.t)),
                "tok_s": series(&|s| Some(s.tok_s)),
                "prefill_tok_s": series(&|s| Some(s.prefill_tok_s)),
                "cpu_busy_frac": series(&|s| Some(s.cpu_busy_frac.unwrap_or(0.0))),
                "cpu_fwd_gbs": series(&|s| s.cpu_fwd_gbs),
                "cpu": series(&|s| s.cpu),
                "ram_used": series(&|s| s.ram_used.map(|v| v as f64)),
                "disk_read_mb": series(&|s| s.disk_read_mb),
            });
            // GPU 0's under gpu_*, GPU 1's (when there is one) under gpu1_*
            let n = if hist.iter().any(|s| s.gpus.len() > 1) { 2 } else { 1 };
            for (i, p) in ["gpu", "gpu1"].into_iter().enumerate().take(n) {
                h[format!("{p}_util")] = series(&|s| gpu(s, i).and_then(|g| g.util).map(f64::from));
                h[format!("{p}_mem_used")] = series(&|s| gpu(s, i).and_then(|g| g.mem_used).map(|v| v as f64));
                h[format!("{p}_temp")] = series(&|s| gpu(s, i).and_then(|g| g.temp).map(f64::from));
                h[format!("{p}_power")] = series(&|s| gpu(s, i).and_then(|g| g.power));
                h[format!("{p}_pcie_rx_mb")] = series(&|s| gpu(s, i).and_then(|g| g.pcie_rx_mb));
            }
            out["history"] = h;
        }
        out
    }

    /// `/metrics/requests`: records after `after` (oldest first)
    fn requests_after(&self, after: u64) -> Value {
        let g = lock_or_recover(&self.requests);
        let v: Vec<Value> = g.ring.iter().take_while(|r| r.seq > after).map(|r| serde_json::to_value(r).unwrap_or_default()).collect();
        json!({"seq": g.seq, "kept": KEEP, "requests": v.into_iter().rev().collect::<Vec<_>>()})
    }

    /// `/metrics/history`: the rows after `since`, one array per series
    fn history_since(&self, since: f64) -> Value {
        let g = lock_or_recover(&self.slow);
        let rows: Vec<&SlowRow> = g.iter().filter(|r| r.t > since).collect();
        let mut m = Map::new();
        m.insert("step".into(), json!(SLOW_STEP));
        m.insert("t".into(), json!(rows.iter().map(|r| r.t).collect::<Vec<_>>()));
        for (i, n) in SLOW_NAMES.iter().enumerate() {
            // f32 NaN serializes as null
            m.insert((*n).into(), json!(rows.iter().map(|r| r.v[i]).collect::<Vec<_>>()));
        }
        // GPU1's series when the server has read a GPU1 (any kept row: every fetch then carries them, aligned with t)
        if g.iter().any(|r| r.g1.iter().any(|v| !v.is_nan())) {
            for (i, n) in SLOW_GPU1.iter().enumerate() {
                m.insert((*n).into(), json!(rows.iter().map(|r| r.g1[i]).collect::<Vec<_>>()));
            }
        }
        Value::Object(m)
    }

    /// `/metrics/experts`: one tier code per (layer, expert), base64: 0 GPU0, 1 GPU1, 2 LUMA_LEND's tail, 3 CPU arena,
    /// 4 file mapping; and decode picks per layer since start by where they were served
    fn experts(&self) -> Value {
        use base64::Engine as _;
        let Some(e) = self.engine.get() else { return json!({"version": 0, "layers": 0, "experts": 0, "codes": "", "served": []}) };
        let mut codes = e.tiers.clone();
        let mut on = false;
        if let Some(f) = &e.lent {
            let mut mask = vec![];
            on = f(&mut mask);
            for (c, &m) in codes.iter_mut().zip(&mask) {
                if m {
                    *c = 2;
                }
            }
        }
        let d = lock_or_recover(&self.derived);
        json!({
            "version": d.experts_version,
            "layers": e.layers,
            "experts": e.n_experts,
            "codes": base64::engine::general_purpose::STANDARD.encode(&codes),
            "lent_on": on,
            "served": d.served,
        })
    }
}

/// RAM by use: the arena and parked conversations (anonymous, pinned) from the engine, the rest from `/proc/meminfo`.
fn ram_parts_value(last: &Sample, homes: ExpertHomes, parked: u64) -> Option<Value> {
    last.ram_total.map(|total| {
        let (free, cached) = (last.ram_free.unwrap_or(0), last.page_cache.unwrap_or(0));
        let arena = homes.arena_bytes as u64;
        let other = total.saturating_sub(free + cached + arena + parked);
        let page_cache_label = if homes.file > 0 { "page cache (file-tier experts, Engram tables)" } else { "page cache" };
        json!([
            {"name": "CPU expert arena", "bytes": arena},
            {"name": "parked conversations", "bytes": parked},
            {"name": "other (processes, kernel, pinned buffers)", "bytes": other},
            {"name": page_cache_label, "bytes": cached},
            {"name": "free", "bytes": free},
        ])
    })
}

/// `GET /` and `GET /dashboard`
pub async fn page() -> Response {
    html(include_str!("dashboard/index.html"))
}

/// The dashboard's files, embedded: name, content type, bytes. Scripts and styles are revalidated on every load (a
/// new binary may change them); fonts and images keep for a day.
const ASSETS: &[(&str, &str, &[u8])] = &[
    ("app.js", "text/javascript; charset=utf-8", include_bytes!("dashboard/app.js")),
    ("blocks.js", "text/javascript; charset=utf-8", include_bytes!("dashboard/blocks.js")),
    ("core.js", "text/javascript; charset=utf-8", include_bytes!("dashboard/core.js")),
    ("widgets.js", "text/javascript; charset=utf-8", include_bytes!("dashboard/widgets.js")),
    ("markdown.js", "text/javascript; charset=utf-8", include_bytes!("dashboard/markdown.js")),
    ("playground.js", "text/javascript; charset=utf-8", include_bytes!("dashboard/playground.js")),
    ("theme.css", "text/css; charset=utf-8", include_bytes!("dashboard/theme.css")),
    ("blocks.css", "text/css; charset=utf-8", include_bytes!("dashboard/blocks.css")),
    ("icons.svg", "image/svg+xml", include_bytes!("dashboard/icons.svg")),
    ("GeistMono-latin.woff2", "font/woff2", include_bytes!("dashboard/GeistMono-latin.woff2")),
    ("JetBrainsMono-latin.woff2", "font/woff2", include_bytes!("dashboard/JetBrainsMono-latin.woff2")),
    ("luma-mark-64.png", "image/png", include_bytes!("dashboard/luma-mark-64.png")),
    ("luma-mark-180.png", "image/png", include_bytes!("dashboard/luma-mark-180.png")),
];

/// `GET /assets/{name}`: one of the dashboard's embedded files, 404 for any other name
pub async fn asset(axum::extract::Path(name): axum::extract::Path<String>) -> Response {
    match ASSETS.iter().find(|(n, ..)| *n == name) {
        Some((_, ty, body)) => {
            let cache = if ty.starts_with("text/") { "no-cache" } else { "public, max-age=86400" };
            let mut res = ([(header::CONTENT_TYPE, *ty)], *body).into_response();
            res.headers_mut().insert(header::CACHE_CONTROL, HeaderValue::from_static(cache));
            res
        }
        None => axum::http::StatusCode::NOT_FOUND.into_response(),
    }
}

/// `GET /favicon.ico`: Luma's mark at 16, 32 and 48 px
pub async fn favicon() -> Response {
    let mut res = ([(header::CONTENT_TYPE, "image/x-icon")], include_bytes!("dashboard/favicon.ico").as_slice()).into_response();
    res.headers_mut().insert(header::CACHE_CONTROL, HeaderValue::from_static("public, max-age=86400"));
    res
}

/// LUMA_PLAYGROUND=0 turns the playground page off
pub fn playground_on() -> bool {
    static ON: LazyLock<bool> = LazyLock::new(|| std::env::var("LUMA_PLAYGROUND").map_or(true, |v| v != "0"));
    *ON
}

/// `GET /playground`: a chat page over /v1/chat/completions (playground.html)
pub async fn playground() -> Response {
    html(include_str!("playground.html"))
}

fn html(body: &'static str) -> Response {
    let mut res = ([(header::CONTENT_TYPE, "text/html; charset=utf-8")], body).into_response();
    res.headers_mut().insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    res
}

fn json_no_store(v: Value) -> Response {
    let mut res = axum::Json(v).into_response();
    res.headers_mut().insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    res
}

/// `GET /metrics`
pub async fn metrics(State(st): State<Arc<AppState>>) -> Response {
    let m = &st.engine.metrics;
    m.touch(st.cfg.ctx);
    json_no_store(m.snapshot(&st, true, false))
}

#[derive(Deserialize)]
pub struct LiveQuery {
    spark: Option<u8>,
}

/// `GET /metrics/live[?spark=1]`
pub async fn live(State(st): State<Arc<AppState>>, Query(q): Query<LiveQuery>) -> Response {
    let m = &st.engine.metrics;
    m.touch(st.cfg.ctx);
    json_no_store(m.snapshot(&st, false, q.spark.unwrap_or(0) != 0))
}

#[derive(Deserialize)]
pub struct AfterQuery {
    after: Option<u64>,
}

/// `GET /metrics/requests?after=<seq>`
pub async fn requests(State(st): State<Arc<AppState>>, Query(q): Query<AfterQuery>) -> Response {
    json_no_store(st.engine.metrics.requests_after(q.after.unwrap_or(0)))
}

#[derive(Deserialize)]
pub struct SinceQuery {
    since: Option<f64>,
}

/// `GET /metrics/history?since=<unix s>`
pub async fn history(State(st): State<Arc<AppState>>, Query(q): Query<SinceQuery>) -> Response {
    json_no_store(st.engine.metrics.history_since(q.since.unwrap_or(0.0)))
}

/// `GET /metrics/experts`
pub async fn experts(State(st): State<Arc<AppState>>) -> Response {
    json_no_store(st.engine.metrics.experts())
}

// ---- host readings (/proc, /sys)

/// model name and logical CPUs
static CPU_INFO: LazyLock<(String, usize)> = LazyLock::new(|| {
    let s = std::fs::read_to_string("/proc/cpuinfo").unwrap_or_default();
    let name = s.lines().find_map(|l| l.strip_prefix("model name")?.split_once(':').map(|(_, v)| v.trim().to_string()));
    (name.unwrap_or_default(), std::thread::available_parallelism().map_or(0, |n| n.get()))
});

/// Optional pool thread count configured by the engine at startup (e.g. Qwen's `--threads`).
static POOL_THREADS: AtomicUsize = AtomicUsize::new(0);

pub fn set_cpu_pool_threads(n: usize) {
    POOL_THREADS.store(n, Relaxed);
}

/// Per logical CPU: its role in this process (the cpu::pool pin sets) and its L3 group (a CCD on Zen).
static CORE_ROLES: LazyLock<(Vec<&'static str>, Vec<usize>)> = LazyLock::new(|| {
    use crate::cpu::pool;
    let n = proc_cpu().1.len();
    let mut roles = vec!["other"; n];
    let configured = POOL_THREADS.load(Relaxed);
    let pool_n = if configured > 0 {
        configured
    } else {
        std::env::var("LUMA_CPU_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(pool::p_cores().len())
    }
    .min(pool::p_cores().len());
    let sets: [(&[usize], &str); 6] = [
        (pool::sample_cpus(), "sampler"),
        (pool::pin_cpus(), "prefill staging"),
        (pool::aux_cpus(), "aux"),
        (&pool::p_cores()[..pool_n], "expert pool"),
        (&[pool::main_cpu()], "main"),
        (&[pool::worker_cpu()], "expert worker"),
    ];
    for (cpus, r) in sets {
        for &c in cpus.iter().filter(|&&c| c < n) {
            roles[c] = r;
        }
    }
    let group = (0..n)
        .map(|c| std::fs::read_to_string(format!("/sys/devices/system/cpu/cpu{c}/cache/index3/id")).ok().and_then(|s| s.trim().parse().ok()).unwrap_or(0))
        .collect();
    (roles, group)
});

/// CPU temperature sysfs path: prefers hwmon k10temp / zenpower (Tctl/Tdie), then coretemp (Package id),
/// falling back to `/sys/class/thermal` `x86_pkg_temp`.
static TCTL: LazyLock<Option<PathBuf>> = LazyLock::new(|| {
    let mut k10 = None;
    let mut zen = None;
    let mut core = None;
    if let Ok(entries) = std::fs::read_dir("/sys/class/hwmon") {
        for e in entries.flatten() {
            let p = e.path();
            let name = std::fs::read_to_string(p.join("name")).ok().map(|n| n.trim().to_string());
            match name.as_deref() {
                Some("k10temp") | Some("zenpower") => {
                    let idx = (1..=8)
                        .find(|i| std::fs::read_to_string(p.join(format!("temp{i}_label"))).is_ok_and(|l| matches!(l.trim(), "Tctl" | "Tdie")))
                        .unwrap_or(1);
                    let cand = p.join(format!("temp{idx}_input"));
                    if cand.exists() {
                        if name.as_deref() == Some("k10temp") {
                            k10.get_or_insert(cand);
                        } else {
                            zen.get_or_insert(cand);
                        }
                    }
                }
                Some("coretemp") => {
                    let idx = (1..=16)
                        .find(|i| std::fs::read_to_string(p.join(format!("temp{i}_label"))).is_ok_and(|l| l.trim().starts_with("Package id")))
                        .unwrap_or(1);
                    let cand = p.join(format!("temp{idx}_input"));
                    if cand.exists() {
                        core.get_or_insert(cand);
                    }
                }
                _ => {}
            }
        }
    }
    if let Some(p) = k10.or(zen).or(core) {
        return Some(p);
    }
    if let Ok(entries) = std::fs::read_dir("/sys/class/thermal") {
        for e in entries.flatten() {
            let p = e.path();
            if std::fs::read_to_string(p.join("type")).is_ok_and(|t| t.trim() == "x86_pkg_temp") {
                let cand = p.join("temp");
                if cand.exists() {
                    return Some(cand);
                }
            }
        }
    }
    None
});

/// Previous counters, for the per-second rates.
#[derive(Default)]
struct HostReader {
    /// /proc/stat cpu line: (total, idle) jiffies
    cpu: Option<(u64, u64)>,
    /// per logical CPU
    cores: Vec<(u64, u64)>,
    /// sectors read by whole disks, and when
    disk: Option<(u64, Instant)>,
    /// pages read back from swap (/proc/vmstat pswpin) at the start of the current window, and when
    swap_in: Option<(u64, Instant)>,
    /// MB/s read back from swap over the last finished window (at least SWAP_WINDOW)
    swap_rate: Option<f64>,
}

/// The swap read-back rate is taken over windows of at least 10 s, as the 10-s history rows, so one page fault burst
/// does not flip the health check every second.
const SWAP_WINDOW: Duration = Duration::from_secs(10);

impl HostReader {
    /// Fill `s`'s host fields; returns the raw (CPU jiffies, disk sectors) for the history rows.
    fn read(&mut self, s: &mut Sample) -> (Option<(u64, u64)>, Option<u64>) {
        let (cur, cores) = proc_cpu();
        if let Some(cur) = cur {
            if let Some((t0, i0)) = self.cpu {
                let (dt, di) = (cur.0.saturating_sub(t0), cur.1.saturating_sub(i0));
                s.cpu = (dt > 0).then(|| 100.0 * (dt - di.min(dt)) as f64 / dt as f64);
            }
            self.cpu = Some(cur);
        }
        if cores.len() == self.cores.len() {
            s.cores = Some(
                cores
                    .iter()
                    .zip(&self.cores)
                    .map(|(&(t1, i1), &(t0, i0))| {
                        let (dt, di) = (t1.saturating_sub(t0), i1.saturating_sub(i0));
                        if dt == 0 { 0.0 } else { (100.0 * (dt - di.min(dt)) as f64 / dt as f64) as f32 }
                    })
                    .collect(),
            );
        }
        self.cores = cores;
        if let Ok(mi) = std::fs::read_to_string("/proc/meminfo") {
            let num = |k: &str| mi.lines().find_map(|l| l.strip_prefix(k)?.trim().trim_end_matches("kB").trim().parse::<u64>().ok());
            let kb = |k: &str| num(k).map(|v| v * 1024);
            s.ram_total = kb("MemTotal:");
            s.ram_available = kb("MemAvailable:");
            s.ram_free = kb("MemFree:");
            s.page_cache = kb("Cached:");
            s.ram_used = s.ram_total.zip(s.ram_available).map(|(t, a)| t.saturating_sub(a));
            s.swap_used = kb("SwapTotal:").zip(kb("SwapFree:")).map(|(t, f)| t.saturating_sub(f));
            s.anon_huge = kb("AnonHugePages:");
            let page = kb("Hugepagesize:").unwrap_or(0);
            s.hugepages_total = num("HugePages_Total:").map(|n| n * page);
            s.hugepages_free = num("HugePages_Free:").map(|n| n * page);
        }
        s.psi_mem_some10 = psi_some10("/proc/pressure/memory");
        s.psi_io_some10 = psi_some10("/proc/pressure/io");
        s.cpu_temp = TCTL.as_ref().and_then(|p| std::fs::read_to_string(p).ok()).and_then(|v| v.trim().parse::<f64>().ok()).map(|m| m / 1e3);
        let sec = disk_sectors_read();
        if let Some(sec) = sec {
            let now = Instant::now();
            if let Some((s0, t0)) = self.disk {
                s.disk_read_mb = Some(sec.saturating_sub(s0) as f64 * 512.0 / 1e6 / (now - t0).as_secs_f64().max(1e-3));
            }
            self.disk = Some((sec, now));
        }
        if let Some(pages) = vmstat("pswpin") {
            let now = Instant::now();
            match self.swap_in {
                Some((p0, t0)) if now - t0 >= SWAP_WINDOW => {
                    let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) }.max(4096) as f64;
                    self.swap_rate = Some(pages.saturating_sub(p0) as f64 * page / 1e6 / (now - t0).as_secs_f64());
                    self.swap_in = Some((pages, now));
                }
                Some(_) => {}
                None => self.swap_in = Some((pages, now)),
            }
        }
        s.swap_in_mb = self.swap_rate;
        (cur, sec)
    }
}

/// (total, idle + iowait) jiffies of the aggregate cpu line, and of each cpuN line (by N)
fn proc_cpu() -> (Option<(u64, u64)>, Vec<(u64, u64)>) {
    let Ok(s) = std::fs::read_to_string("/proc/stat") else { return (None, vec![]) };
    let parse = |rest: &str| {
        let v: Vec<u64> = rest.split_whitespace().take(8).filter_map(|x| x.parse().ok()).collect();
        (v.len() >= 5).then(|| (v.iter().sum(), v[3] + v[4]))
    };
    let mut all = None;
    let mut cores = vec![];
    for l in s.lines() {
        if let Some(rest) = l.strip_prefix("cpu ") {
            all = parse(rest);
        } else if let Some((n, rest)) = l.strip_prefix("cpu").and_then(|r| r.split_once(' ')) {
            if let (Ok(n), Some(c)) = (n.parse::<usize>(), parse(rest)) {
                if cores.len() <= n {
                    cores.resize(n + 1, (0, 0));
                }
                cores[n] = c;
            }
        } else if !l.starts_with("cpu") {
            break;
        }
    }
    (all, cores)
}

/// PSI "some avg10" (%) of a /proc/pressure file
fn psi_some10(path: &str) -> Option<f64> {
    let s = std::fs::read_to_string(path).ok()?;
    s.lines().find(|l| l.starts_with("some "))?.split_whitespace().find_map(|f| f.strip_prefix("avg10="))?.parse().ok()
}

/// A counter of /proc/vmstat (e.g. pswpin: pages read back from swap since boot)
fn vmstat(key: &str) -> Option<u64> {
    let s = std::fs::read_to_string("/proc/vmstat").ok()?;
    s.lines().find_map(|l| l.strip_prefix(key)?.strip_prefix(' ')?.trim().parse().ok())
}

/// Sectors (512 B) read by whole block devices: partitions, loop, ram, zram and device-mapper/md stacks are left out
/// so nothing counts twice.
fn disk_sectors_read() -> Option<u64> {
    let s = std::fs::read_to_string("/proc/diskstats").ok()?;
    let skip = ["loop", "ram", "zram", "dm-", "md", "sr"];
    Some(
        s.lines()
            .filter_map(|l| {
                let f: Vec<&str> = l.split_whitespace().collect();
                let name = *f.get(2)?;
                let whole = std::path::Path::new("/sys/block").join(name).exists();
                (whole && !skip.iter().any(|p| name.starts_with(p))).then(|| f.get(5)?.parse::<u64>().ok()).flatten()
            })
            .sum(),
    )
}

// ---- NVML, opened at runtime (the driver's libnvidia-ml.so.1; no crate, like cpu/pool.rs's FFI)

/// opened by the sampler's first reading
static NVML: LazyLock<Option<Nvml>> = LazyLock::new(|| {
    let n = Nvml::open();
    if n.is_none() {
        tracing::info!("dashboard: NVML (libnvidia-ml.so.1) not available, no GPU readings");
    }
    n
});

unsafe extern "C" {
    fn dlopen(file: *const c_char, mode: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
}
const RTLD_NOW: c_int = 2;

type Dev = *mut c_void;
type GetU = unsafe extern "C" fn(Dev, *mut c_uint) -> c_int;
type GetU0 = unsafe extern "C" fn(*mut c_uint) -> c_int;
type GetU64 = unsafe extern "C" fn(Dev, *mut u64) -> c_int;
type GetClock = unsafe extern "C" fn(Dev, c_int, *mut c_uint) -> c_int;

#[repr(C)]
struct NvUtil {
    gpu: c_uint,
    memory: c_uint,
}

#[repr(C)]
struct NvMem {
    total: u64,
    free: u64,
    used: u64,
}

struct Nvml {
    /// handle, name, UUID ("GPU-...", empty if NVML would not say)
    devs: Vec<(Dev, String, String)>,
    util: unsafe extern "C" fn(Dev, *mut NvUtil) -> c_int,
    mem: unsafe extern "C" fn(Dev, *mut NvMem) -> c_int,
    temp: unsafe extern "C" fn(Dev, c_int, *mut c_uint) -> c_int,
    power: GetU,
    limit: GetU,
    link_gen: GetU,
    link_width: GetU,
    max_gen: GetU,
    max_width: GetU,
    pcie: unsafe extern "C" fn(Dev, c_int, *mut c_uint) -> c_int,
    /// clock event reasons (the older drivers' name: ...ThrottleReasons) and clocks; None if missing
    reasons: Option<GetU64>,
    clock: Option<GetClock>,
}

// NVML device handles are process-wide and NVML is thread-safe.
unsafe impl Send for Nvml {}
unsafe impl Sync for Nvml {}

impl Nvml {
    fn open() -> Option<Nvml> {
        unsafe {
            let h = dlopen(c"libnvidia-ml.so.1".as_ptr(), RTLD_NOW);
            if h.is_null() {
                return None;
            }
            macro_rules! sym {
                ($n:literal) => {{
                    let p = dlsym(h, $n.as_ptr());
                    if p.is_null() {
                        return None;
                    }
                    std::mem::transmute::<*mut c_void, _>(p)
                }};
            }
            let init: unsafe extern "C" fn() -> c_int = sym!(c"nvmlInit_v2");
            let count: GetU0 = sym!(c"nvmlDeviceGetCount_v2");
            let handle: unsafe extern "C" fn(c_uint, *mut Dev) -> c_int = sym!(c"nvmlDeviceGetHandleByIndex_v2");
            let name: unsafe extern "C" fn(Dev, *mut c_char, c_uint) -> c_int = sym!(c"nvmlDeviceGetName");
            if init() != 0 {
                return None;
            }
            let mut n: c_uint = 0;
            if count(&mut n) != 0 {
                return None;
            }
            // (a missing UUID query: no device matches the engine's, and the sampler reads them all)
            let uuid: Option<unsafe extern "C" fn(Dev, *mut c_char, c_uint) -> c_int> = {
                let p = dlsym(h, c"nvmlDeviceGetUUID".as_ptr());
                (!p.is_null()).then(|| std::mem::transmute::<*mut c_void, _>(p))
            };
            let text = |f: unsafe extern "C" fn(Dev, *mut c_char, c_uint) -> c_int, d: Dev| {
                let mut buf = [0 as c_char; 96];
                (f(d, buf.as_mut_ptr(), buf.len() as c_uint) == 0).then(|| std::ffi::CStr::from_ptr(buf.as_ptr()).to_string_lossy().into_owned())
            };
            let mut devs = vec![];
            for i in 0..n {
                let mut d: Dev = std::ptr::null_mut();
                if handle(i, &mut d) != 0 {
                    continue;
                }
                let nm = text(name, d).unwrap_or_else(|| format!("GPU {i}"));
                devs.push((d, nm, uuid.and_then(|f| text(f, d)).unwrap_or_default()));
            }
            let opt = |names: &[&std::ffi::CStr]| names.iter().map(|n| dlsym(h, n.as_ptr())).find(|p| !p.is_null());
            Some(Nvml {
                devs,
                util: sym!(c"nvmlDeviceGetUtilizationRates"),
                mem: sym!(c"nvmlDeviceGetMemoryInfo"),
                temp: sym!(c"nvmlDeviceGetTemperature"),
                power: sym!(c"nvmlDeviceGetPowerUsage"),
                limit: sym!(c"nvmlDeviceGetEnforcedPowerLimit"),
                link_gen: sym!(c"nvmlDeviceGetCurrPcieLinkGeneration"),
                link_width: sym!(c"nvmlDeviceGetCurrPcieLinkWidth"),
                max_gen: sym!(c"nvmlDeviceGetMaxPcieLinkGeneration"),
                max_width: sym!(c"nvmlDeviceGetMaxPcieLinkWidth"),
                pcie: sym!(c"nvmlDeviceGetPcieThroughput"),
                reasons: opt(&[c"nvmlDeviceGetCurrentClocksEventReasons", c"nvmlDeviceGetCurrentClocksThrottleReasons"]).map(|p| std::mem::transmute::<*mut c_void, GetU64>(p)),
                clock: opt(&[c"nvmlDeviceGetClockInfo"]).map(|p| std::mem::transmute::<*mut c_void, GetClock>(p)),
            })
        }
    }

    /// One reading per GPU: the GPUs of `uuids` in that order (the engine's GPU0, GPU1), or, when none of them is found
    /// (or none is given), every GPU in NVML's order; a failed query leaves its field out. PCIe throughput takes NVML
    /// ~20 ms per GPU, so this runs on the sampler thread only, and reads it only when `pcie`.
    fn sample(&self, pcie: bool, uuids: &[String]) -> Vec<GpuSample> {
        let u = |f: GetU, d: Dev| {
            let mut v: c_uint = 0;
            (unsafe { f(d, &mut v) } == 0).then_some(v)
        };
        let mut devs: Vec<(usize, &(Dev, String, String))> = uuids.iter().enumerate().filter_map(|(i, id)| self.devs.iter().find(|d| d.2 == *id).map(|d| (i, d))).collect();
        if devs.is_empty() {
            devs = self.devs.iter().enumerate().collect();
        }
        devs.into_iter()
            .map(|(index, &(d, ref name, _))| unsafe {
                let mut ut = NvUtil { gpu: 0, memory: 0 };
                let mut mm = NvMem { total: 0, free: 0, used: 0 };
                let (mut t, mut rx, mut clk, mut why): (c_uint, c_uint, c_uint, u64) = (0, 0, 0, 0);
                let mem_ok = (self.mem)(d, &mut mm) == 0;
                let throttle_mask = self.reasons.filter(|f| f(d, &mut why) == 0).map(|_| why);
                GpuSample {
                    index,
                    name: name.clone(),
                    util: ((self.util)(d, &mut ut) == 0).then_some(ut.gpu),
                    mem_used: mem_ok.then_some(mm.used),
                    mem_total: mem_ok.then_some(mm.total),
                    // NVML_TEMPERATURE_GPU
                    temp: ((self.temp)(d, 0, &mut t) == 0).then_some(t),
                    power: u(self.power, d).map(|mw| mw as f64 / 1e3),
                    power_limit: u(self.limit, d).map(|mw| mw as f64 / 1e3),
                    pcie_gen: u(self.link_gen, d),
                    pcie_width: u(self.link_width, d),
                    pcie_max_gen: u(self.max_gen, d),
                    pcie_max_width: u(self.max_width, d),
                    // NVML_PCIE_UTIL_RX_BYTES, KB/s
                    pcie_rx_mb: (pcie && (self.pcie)(d, 1, &mut rx) == 0).then(|| rx as f64 * 1024.0 / 1e6),
                    // NVML_CLOCK_SM
                    sm_clock: self.clock.filter(|f| f(d, 1, &mut clk) == 0).map(|_| clk),
                    throttle: throttle_mask.map(throttle_names),
                    throttle_mask,
                }
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn served_lanes_wrap() {
        let word = |l: [u16; 4]| l.iter().enumerate().fold(0u64, |a, (i, &v)| a | (v as u64) << (16 * i));
        assert_eq!(lane_delta(word([1, 2, 3, 4]), word([11, 2, 5, 4])), [10, 0, 2, 0]);
        assert_eq!(lane_delta(word([65530, 0, 65535, 7]), word([4, 1, 2, 7])), [10, 1, 3, 0]);
    }

    #[test]
    fn rates_per_token() {
        let a = Counters { t: 100.0, tokens: 10, busy: Some(0), split: [0, 0, 0], fwd: 0, served: [0; 4], disk_sectors: Some(0), ..Default::default() };
        let b = Counters {
            t: 102.0,
            tokens: 80,
            busy: Some(1_400_000_000),
            prefilled: 0,
            fwd: 90_000_000_000,
            split: [70_000_000, 140_000_000, 1_000_000_000],
            la_picks: 100,
            la_hits: 90,
            file_picks: 35,
            served: [300, 120, 400, 20],
            disk_sectors: Some(2_000_000),
            ..Default::default()
        };
        let r = rates(&a, &b);
        let near = |x: Option<f64>, y: f64| x.is_some_and(|x| (x - y).abs() < 1e-9);
        assert_eq!(r.tok_s, 35.0);
        assert!(near(r.step_ms, 2000.0 / 70.0));
        let s = r.split_ms_per_tok.unwrap();
        assert!(near(Some(s[0]), 1.0) && near(Some(s[1]), 2.0) && near(Some(s[2]), 1000.0 / 70.0), "{s:?}");
        assert!(near(r.fwd_gbs, 90.0));
        assert!(near(r.file_picks_per_tok, 0.5));
        assert!(near(r.lookahead_hit, 0.9));
        assert!(near(r.vram_served, 0.5));
        assert!(near(r.disk_mb, 512.0));
        assert!(near(r.busy_frac, 0.7));
        // no worker: no budget
        let r = rates(&Counters { busy: None, ..a }, &Counters { busy: None, ..b });
        assert_eq!((r.split_ms_per_tok, r.fwd_gbs, r.file_picks_per_tok), (None, None, None));
    }

    #[test]
    fn health_levels_and_alerts() {
        let h = HealthIn {
            gpus: vec![GpuIn { temp: Some(70), throttle: Some(0x1 | 0x4), sm_clock: Some(1695) }],
            cpu_temp: Some(91.0),
            mem_available: Some(1_000_000_000),
            ctx: Some((950_000, 1_048_576)),
            decode_vs_median: Some((28.0, 37.0)),
            ..Default::default()
        };
        let c = health(&h);
        let lv = |k: &str| c.iter().find(|c| c.kind == k).unwrap().level;
        assert_eq!(lv("gpu_temp"), Some(0));
        assert_eq!(lv("gpu_throttle"), Some(0));
        assert_eq!(c.iter().find(|c| c.kind == "gpu_throttle").unwrap().value, "1695 MHz · power cap");
        assert_eq!(lv("cpu_temp"), Some(1));
        assert_eq!(lv("mem_available"), Some(2));
        assert_eq!(lv("psi_mem"), None);
        assert_eq!(lv("context"), Some(1));
        assert_eq!(lv("decode_disk"), Some(0));
        assert_eq!(lv("slow_decode"), Some(1));
        let mut st = HealthState::default();
        st.update(c.clone(), 10.0);
        assert_eq!(st.alerts.len(), 4);
        assert_eq!(st.events.len(), 4);
        // a held level keeps its start; a cleared one is an event
        let mut c2 = c;
        c2.iter_mut().find(|c| c.kind == "slow_decode").unwrap().level = Some(0);
        st.update(c2.clone(), 20.0);
        assert!(st.alerts.iter().all(|a| a.since == 10.0));
        assert_eq!(st.alerts.len(), 3);
        assert_eq!(st.events.back().map(|e| (e.kind, e.level, e.time)), Some(("slow_decode", 0, 20.0)));
        // a level change restarts the alert
        c2.iter_mut().find(|c| c.kind == "cpu_temp").unwrap().level = Some(2);
        st.update(c2, 30.0);
        assert_eq!(st.alerts.iter().find(|a| a.kind == "cpu_temp").map(|a| (a.level, a.since)), Some((2, 30.0)));
        assert_eq!(st.events.len(), 6);
    }

    /// Two GPUs: each is checked (a hot GPU1 is a warning), each check named by its GPU; one GPU keeps the plain names
    #[test]
    fn health_per_gpu() {
        let g = |temp, throttle| GpuIn { temp: Some(temp), throttle: Some(throttle), sm_clock: Some(1500) };
        let c = health(&HealthIn { gpus: vec![g(60, 0x4), g(85, 0x40)], ..Default::default() });
        let at = |k: &str| c.iter().find(|c| c.kind == k).map(|c| (c.label, c.level));
        assert_eq!(c.iter().take(4).map(|c| c.kind).collect::<Vec<_>>(), ["gpu_temp", "gpu_throttle", "gpu1_temp", "gpu1_throttle"]);
        assert_eq!(at("gpu_temp"), Some(("GPU 0", Some(0))));
        assert_eq!(at("gpu1_temp"), Some(("GPU 1", Some(1))));
        assert_eq!(at("gpu1_throttle"), Some(("GPU 1 clock", Some(2))));
        let one = health(&HealthIn { gpus: vec![g(60, 0)], ..Default::default() });
        assert_eq!(one.iter().take(3).map(|c| (c.kind, c.label)).collect::<Vec<_>>(), [("gpu_temp", "GPU"), ("gpu_throttle", "GPU clock"), ("cpu_temp", "CPU Tctl")]);
        // no GPU readings: the two checks, without a level
        let none = health(&HealthIn::default());
        assert_eq!(none.iter().take(2).map(|c| (c.kind, c.level)).collect::<Vec<_>>(), [("gpu_temp", None), ("gpu_throttle", None)]);
    }

    /// Swap held but not read back is no alarm (a box whose RAM is a pinned arena keeps cold pages in swap; the old
    /// check went critical at 4 GB of them); swap read back while requests run is. Disk reads in decode are expected
    /// when the file tier outgrows the RAM left for the page cache, an alarm when it fits.
    #[test]
    fn swap_and_decode_disk_levels() {
        let lv = |h: &HealthIn, k: &str| health(h).into_iter().find(|c| c.kind == k).unwrap().level;
        let held = HealthIn { swap_used: Some(8_000_000_000), swap_in: Some(0.1), ..Default::default() };
        assert_eq!(lv(&held, "swap"), Some(0));
        assert_eq!(lv(&HealthIn { swap_in: Some(60.0), ..held }, "swap"), Some(2));
        let decode = HealthIn { decode_disk: Some(500.0), mem_available: Some(6_000_000_000), ..Default::default() };
        assert_eq!(lv(&decode, "decode_disk"), Some(2));
        assert_eq!(lv(&HealthIn { file_tier_bytes: Some(33_000_000_000), ..decode.clone() }, "decode_disk"), Some(0));
        assert_eq!(lv(&HealthIn { file_tier_bytes: Some(2_000_000_000), ..decode }, "decode_disk"), Some(2));
    }

    #[test]
    fn conv_tags() {
        let a: Vec<u32> = (0..3000).collect();
        assert_eq!(conv_tag(&a), conv_tag(&a[..CONV_BLOCK]));
        assert_ne!(conv_tag(&a[..10]), conv_tag(&a[..11]));
        assert!(conv_tag(&a) <= 0xff_ffff);
    }

    #[test]
    fn records_incremental() {
        let m = Metrics::default();
        let rec = |id: &str| Record {
            id: id.into(),
            time: 1000.0,
            finish: "Stop".into(),
            prompt_tokens: 100,
            cached_tokens: 0,
            generated: 20,
            queue_ms: 500,
            ttft_ms: 0,
            prefill_ms: 1000,
            decode_ms: 2000,
            prefill_tok_s: 0.0,
            decode_tok_s: 10.0,
            cpu_busy_ms_per_tok: 0.0,
        };
        m.begin("a", 100, 20);
        m.prefill_begin(0, "none", 0xabc, 1);
        m.finish(rec("a"));
        m.finish(rec("b"));
        let v = m.requests_after(0);
        assert_eq!(v["seq"], 2);
        let r = v["requests"].as_array().unwrap();
        assert_eq!((r[0]["id"].as_str(), r[0]["from"].as_str(), r[0]["conv"].as_str(), r[0]["slot"].as_u64()), (Some("a"), Some("none"), Some("000abc"), Some(1)));
        // without a live entry: the start from the record's own timings
        assert_eq!(r[1]["begin"], 997.0);
        assert_eq!(r[1]["start"], 996.5);
        assert_eq!(m.requests_after(1)["requests"].as_array().unwrap().len(), 1);
        assert_eq!(m.requests_after(2)["requests"].as_array().unwrap().len(), 0);
    }

    #[test]
    fn history_rows() {
        let m = Metrics::default();
        let s = Sample { ram_available: Some(6_000_000_000), ..Default::default() };
        let r = Rates { tok_s: 37.0, ..Default::default() };
        m.slow.lock().unwrap().extend([slow_row(10.0, &r, &s), slow_row(20.0, &r, &s)]);
        let h = m.history_since(10.0);
        assert_eq!(h["t"], json!([20.0]));
        assert_eq!(h["tok_s"], json!([37.0]));
        assert_eq!(h["ram_available_gb"], json!([6.0]));
        assert_eq!(h["gpu_temp"], json!([null]));
        // one GPU: no GPU 1 series
        assert!(h.get("gpu1_temp").is_none());
        // two GPUs: GPU 1's series, aligned with t, in every fetch once a kept row has a GPU 1 reading
        let g = |index, temp| GpuSample { index, temp: Some(temp), ..Default::default() };
        let two = Sample { gpus: vec![g(0, 60), g(1, 52)], ..Default::default() };
        m.slow.lock().unwrap().push_back(slow_row(30.0, &r, &two));
        let h = m.history_since(10.0);
        assert_eq!((&h["gpu_temp"], &h["gpu1_temp"]), (&json!([null, 60.0]), &json!([null, 52.0])));
        assert_eq!(m.history_since(30.0)["gpu1_temp"], json!([]));
    }

    #[test]
    fn ram_parts_page_cache_label_depends_on_file_tier() {
        let s = Sample { ram_total: Some(100), ram_free: Some(20), page_cache: Some(30), ..Default::default() };
        let qwen = ram_parts_value(&s, ExpertHomes { arena_bytes: 10, file: 0, ..Default::default() }, 5).unwrap();
        assert_eq!(qwen[3]["name"], "page cache");
        let ds = ram_parts_value(&s, ExpertHomes { arena_bytes: 10, file: 12, ..Default::default() }, 5).unwrap();
        assert_eq!(ds[3]["name"], "page cache (file-tier experts, Engram tables)");
    }

    #[test]
    fn additive_metrics_setters_and_poison_recovery() {
        let m = Metrics::default();
        m.set_extras(vec![("MTP drafter".into(), "on".into())]);
        m.set_ablate(true, Some(false));
        m.set_disk_cache(DiskCacheView { disk_enabled: true, disk_bytes: 4096, disk_budget_bytes: 8192, disk_parked: 2 });
        assert_eq!(lock_or_recover(&m.extras).as_slice(), &[("MTP drafter".to_string(), "on".to_string())]);
        assert_eq!(*lock_or_recover(&m.ablate), Some((true, Some(false))));
        let dc = lock_or_recover(&m.disk_cache);
        assert!(dc.disk_enabled && dc.disk_bytes == 4096 && dc.disk_budget_bytes == 8192 && dc.disk_parked == 2);
        drop(dc);

        // Poisoning a mutex does not panic lock_or_recover
        let mu = Mutex::new(42u32);
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _g = mu.lock().unwrap();
            panic!("boom");
        }));
        assert_eq!(*lock_or_recover(&mu), 42);
    }

    #[test]
    fn live_ttft_recorded_on_decode() {
        let m = Metrics::default();
        m.begin("r1", 100, 32);
        m.decoding("r1");
        let g = lock_or_recover(&m.live);
        let l = &g[0];
        assert_eq!(l.phase, DECODE);
        assert!(l.t0.zip(l.decode_t0).is_some());
    }
}
