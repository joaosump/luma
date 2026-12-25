//! The GPU engine behind the server: GpuModel with prefix reuse.
//!
//! The KV state of the last conversation (prompt + generated ids) stays on the GPU. A request reuses the longest
//! common token prefix: if the new prompt extends everything cached, it just continues; if it diverges inside the
//! generated part (clients often re-send the assistant turn differently), it rewinds to the snapshot taken at the
//! end of the previous prompt; otherwise it starts over. Prompts are compared as cache keys (`vision::cache_key`):
//! image positions are keyed by the image's content, so a different image never reuses a cached prefix.
//!
//! Other conversations are parked in host RAM, and every conversation keeps checkpoints (marks): its
//! earlier prompt ends (the snapshot each request ends its prefill with, kept when at least `LUMA_MARK_GAP`, default
//! 8192, tokens past the previous checkpoint, and the newest `LUMA_MARK_RECENT`, default 8, regardless) and the end of
//! its system prompt. A prompt that diverges inside a conversation, live or parked, resumes at the last checkpoint
//! before the divergence instead of re-reading everything. Prompt-end snapshots and checkpoints keep their next-token
//! logits: a prompt equal to one (a retry) restores it and samples from them without prefilling anything, as the
//! original request did after its prefill.
//!
//! With `--slots N` each slot holds a live conversation (its own KV state on the GPU) and N requests
//! decode at the same time (`Engine::slot_*`, driven by `engine::serve_slots`). A request goes to the free slot holding
//! the longest prefix of its prompt, else the least recently used one; it may also start from a checkpoint of another
//! slot's conversation, copied on the device (an agent's sub-agents share its system prompt).

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

use anyhow::Result;

use super::draft::Drafter;
use super::engine::{Engine, Finish, GenParams, GenStats};
use super::metrics::{CacheEntry, CacheView, DiskCacheView, EngineView, ExpertHomes, Metrics, WorkerCounters, WorkerDetail};
use super::prefix::{self, Grid, Point, Resume, View};
use super::sample::Picker;
use crate::gpumodel::{GpuModel, Mark, PASS_T, Parked, Placement, RowPost, Snapshot, VisionWeights, dspark};
use crate::model::Model;
// the generate callback (engine.rs) and the disk tier
use super::engine::Emit;
use super::kvdisk::{self, Disk, DiskRef, Entry, Shelf};

/// Mirrors the `gen` command's flags.
#[derive(Debug, Clone)]
pub struct RealEngineArgs {
    pub model: PathBuf,
    pub engram: Option<PathBuf>,
    pub ctx: usize,
    pub chunk: usize,
    pub gpu0_gb: f64,
    pub gpu1_gb: f64,
    pub arena_gb: f64,
    pub rank: Option<PathBuf>,
    /// vision weights: `vision.safetensors` or the official checkpoint directory (None = text only)
    pub vision: Option<PathBuf>,
    /// `<｜User｜>`, which starts every turn: checkpoints go before it (None = no checkpoints)
    pub turn_token: Option<u32>,
    /// the tokenizer file (part of the disk tier's fingerprint)
    pub tokenizer: PathBuf,
    /// sequences decoded at the same time (`--slots`); 1 = one request at a time (`Engine::generate`)
    pub slots: usize,
}

/// A parked conversation in RAM: its state at its snapshot and its checkpoints. The shelf (`Real::parked`)
/// keeps its prompt tokens (keyed like `Real::cached`), and its file when it is also on disk (kvdisk.rs).
struct Ram {
    state: Parked,
    marks: Vec<Arc<Mark>>,
}

impl Ram {
    fn bytes(&self) -> usize {
        self.state.bytes() + self.marks.iter().map(|m| m.bytes()).sum::<usize>()
    }

    fn into_entry(self, toks: Vec<u32>, disk: Option<DiskRef>) -> Entry<Ram> {
        let b = self.bytes();
        Entry { toks, pos: self.state.pos, logits: !self.state.logits.is_empty(), id: self.state.id, marks: self.marks.iter().map(|m| point(m)).collect(), ram: Some((self, b)), disk }
    }
}

/// Room for a file's header and section padding besides its state's bytes.
const FILE_OVERHEAD: u64 = 4 << 20;

/// A checkpoint as `prefix` sees it.
fn point(m: &Mark) -> Point {
    Point { pos: m.pos, logits: !m.logits.is_empty(), id: m.id, grid: m.grid }
}

/// LUMA_MID_CKPT (default on; 0 off): mid-prompt checkpoints at chunk ends of a long prefill (`Real::mid_targets`), so a
/// later prompt that shares the prompt only that far resumes there, and a stopped prefill keeps its finished chunks
/// (`Real::fall_back`). One is used only where the new prompt's own prefill would cut a chunk (`prefix::resume_mid`), or
/// anywhere when chunks are sized to each prompt.
#[derive(Clone, Copy)]
struct MidCfg {
    /// the prefill's chunk (tokens): a prefill's chunk ends lie on its start plus multiples of it. None: chunks are sized
    /// to each prompt (`GpuModel::chunks_vary`)
    tmax: Option<usize>,
    /// the decoder cone (`GpuModel::cone`): a chunk end with fewer tokens after it in its prefill part is not a full chunk
    cone: usize,
    /// a resume needs this many tokens after the checkpoint in its prefill's first part: the cone, and more than
    /// LUMA_LEND_KEEP's limit, so the rest takes the buffers the cold prefill takes
    rest: usize,
    /// taken this many tokens or more before the prompt's end (LUMA_MID_CKPT_MIN; at least the cone)
    min: usize,
    /// per conversation at most (LUMA_MID_CKPT_MAX), the newest
    max: usize,
}

/// A slot's live conversation while another slot is current (`Real::use_slot` swaps it in).
#[derive(Default)]
struct Conv {
    cached: Vec<u32>,
    snap: Option<Snapshot>,
    marks: Vec<Arc<Mark>>,
}

/// The request in a slot: its prompt, prefill progress and timings.
struct SlotReq {
    prompt: Vec<u32>,
    key: Vec<u32>,
    /// prompt ranges to prefill, a checkpoint after each but the last (the system prompt's)
    segs: Vec<(usize, usize)>,
    seg: usize,
    /// tokens of segs[seg] prefilled
    off: usize,
    /// prompt tokens reused from a cache
    start: usize,
    t0: Instant,
    prefill: Option<Duration>,
    decode_t0: Option<Instant>,
    /// an exact retry's stored logits (`Real::admit`): nothing to prefill, `slot_prefill` hands them on
    ready: Option<Vec<f32>>,
    /// its prefill was stopped (`slot_cancel`): the state is back at a restore point
    stopped: bool,
    /// where its prefill cuts chunks, from which restore point (None: from the live state), and the chunk ends it keeps
    /// as mid-prompt checkpoints (`Real::mid_targets`)
    grid: Option<Grid>,
    mids: Vec<usize>,
}

struct Real {
    gm: GpuModel<'static>,
    /// cache keys (`vision::cache_key`) of the tokens in the live KV state
    cached: Vec<u32>,
    snap: Option<Snapshot>,
    /// the live conversation's checkpoints, by position (all below `snap`)
    marks: Vec<Arc<Mark>>,
    stats: GenStats,
    /// other conversations in host RAM, oldest first: an agent and its sub-agents / side requests
    /// alternate without re-reading each other's prompts. With the disk tier also the ones on disk only.
    parked: Shelf<Ram>,
    park_bytes: usize,
    park_slots: usize,
    /// the disk tier (LUMA_KV_DISK_DIR), how long the engine idles before writing to it
    /// (LUMA_KV_IDLE_S), and when to try again after a failed write
    disk: Option<Disk>,
    idle_wait: Duration,
    disk_retry: Option<Instant>,
    vision: Option<VisionWeights>,
    turn_token: Option<u32>,
    mark_gap: usize,
    /// prompt ends kept as checkpoints regardless of `mark_gap` (LUMA_MARK_RECENT, at most what
    /// LUMA_PARK_GB holds), the newest ones
    mark_recent: usize,
    /// with LUMA_ABLATE loaded, whether a request without `ablate` applies it (LUMA_ABLATE_DEFAULT,
    /// default 1); None without LUMA_ABLATE (the field is ignored)
    ablate_default: Option<bool>,
    /// the dashboard's state (server/metrics.rs), and the CPU expert worker's busy-ns counter
    metrics: Arc<Metrics>,
    cpu_busy_ns: Option<Arc<AtomicU64>>,
    /// the other slots' conversations (None at the current slot's index; empty with one slot), the
    /// current slot, each slot's request, and when each slot's last request ended (the least recently used is reused)
    convs: Vec<Option<Conv>>,
    cur: usize,
    reqs: Vec<Option<SlotReq>>,
    used: Vec<Instant>,
    /// LUMA_MID_CKPT (None: off)
    mid: Option<MidCfg>,
    /// LUMA_DRAFT: drafts for several-token passes (None: steps only)
    drafter: Option<Drafter>,
}

impl Real {
    /// Park the live conversation (its snapshot) before another one overwrites the caches. Conversations under 512
    /// prompt tokens are cheaper to re-read than to keep. With LUMA_PARK_SLOTS 0 and the disk tier on,
    /// parking goes straight to disk (`trim`).
    fn park_current(&mut self) -> Result<()> {
        let Some(s) = self.snap.take() else { return Ok(()) };
        if s.pos < 512 || (self.park_slots == 0 && self.disk.is_none()) {
            return Ok(());
        }
        if s.pos > self.cached.len() {
            // the snapshot must be a prefix of the live tokens; if not, drop it rather than park a mismatched pair
            tracing::warn!(snapshot = s.pos, tokens = self.cached.len(), "snapshot past the live tokens, not parked");
            return Ok(());
        }
        let toks = self.cached[..s.pos].to_vec();
        let marks: Vec<Arc<Mark>> = self.marks.iter().filter(|m| m.pos < s.pos).cloned().collect();
        let p = self.gm.park(s)?;
        tracing::info!(tokens = toks.len(), mb = p.bytes() / 1_000_000, "parked conversation");
        // an older entry this one extends is superseded; a file of this very state (the live
        // conversation written while idle) becomes this entry's (with LUMA_MID_CKPT the same identity too: mid-prompt
        // checkpoints name the state they were taken from by it)
        let pts: Vec<Point> = marks.iter().map(|m| point(m)).collect();
        let same = |e: &Entry<Ram>| self.mid.is_none() || e.id == p.id;
        let mut file = None;
        for e in self.parked.supersede(&toks) {
            match e.disk {
                Some(f) if file.is_none() && e.pos == toks.len() && e.marks == pts && e.logits == !p.logits.is_empty() && same(&e) => file = Some(f),
                Some(f) => self.disk.as_ref().expect("disk tier").remove(&f),
                None => {}
            }
        }
        self.parked.entries.push(Ram { state: p, marks }.into_entry(toks, file));
        self.metrics.parks.fetch_add(1, Relaxed);
        self.trim();
        Ok(())
    }

    /// Evict the oldest parked conversations past the slot and byte limits. With the disk tier they
    /// move to disk instead (written now unless they already are). Past the byte limit, the mid-prompt checkpoints of
    /// entries only in RAM go first, the oldest entry's first.
    fn trim(&mut self) {
        while self.parked.ram_bytes() > self.park_bytes {
            let Some(e) = self.parked.entries.iter_mut().find(|e| e.disk.is_none() && e.marks.iter().any(|m| m.grid.is_some())) else { break };
            let (ram, b) = e.ram.as_mut().expect("in RAM");
            ram.marks.retain(|m| m.grid.is_none());
            e.marks.retain(|m| m.grid.is_none());
            *b = ram.bytes();
        }
        while let Some(k) = self.parked.ram_victim(self.park_slots, self.park_bytes) {
            if self.parked.entries[k].disk.is_none() {
                self.write_entry(k, &|| false);
            }
            // (write_entry may have dropped disk-only entries: find it again, the oldest in RAM still)
            let k = self.parked.entries.iter().position(|e| e.ram.is_some()).expect("an entry in RAM");
            let e = &mut self.parked.entries[k];
            if e.disk.is_some() {
                e.ram = None;
                tracing::info!(tokens = e.pos, "parked conversation now on disk only");
                continue;
            }
            self.parked.entries.remove(k);
            self.metrics.evictions.fetch_add(1, Relaxed);
        }
    }

    /// Write parked entry `k` (in RAM) to the disk tier, making room first: whether it is there now.
    /// `busy`: give up when a request comes in (the idle flush).
    fn write_entry(&mut self, k: usize, busy: &dyn Fn() -> bool) -> bool {
        let Some(d) = self.disk.as_mut() else { return false };
        let Some((_, b)) = self.parked.entries[k].ram else { return false };
        // make_room drops disk-only entries, never RAM ones: this entry is the same one among those in RAM after it
        let rank = self.parked.entries[..k].iter().filter(|e| e.ram.is_some()).count();
        if !kvdisk::make_room(d, &mut self.parked, b as u64 + FILE_OVERHEAD) {
            tracing::warn!(mb = b / 1_000_000, "conversation cache: no room on disk (LUMA_KV_DISK_GB, free space)");
            self.disk_retry = Some(Instant::now() + Duration::from_secs(60));
            return false;
        }
        let k = self.parked.entries.iter().enumerate().filter(|(_, e)| e.ram.is_some()).nth(rank).expect("the entry").0;
        let e = &self.parked.entries[k];
        let ram = &e.ram.as_ref().expect("in RAM").0;
        let marks: Vec<_> = ram.marks.iter().map(|m| m.disk()).collect();
        let t = Instant::now();
        match d.write(&e.toks, &ram.state.disk(), &marks, busy) {
            Ok(Some(f)) => {
                tracing::info!(tokens = e.pos, marks = marks.len(), mb = f.bytes / 1_000_000, ms = t.elapsed().as_millis() as u64, "conversation written to disk");
                self.parked.entries[k].disk = Some(f);
                true
            }
            Ok(None) => false,
            Err(err) => {
                tracing::warn!("conversation cache: write failed: {err:#}");
                self.disk_retry = Some(Instant::now() + Duration::from_secs(60));
                false
            }
        }
    }

    /// Write the current slot's live conversation (its snapshot) to the disk tier unless a file of it is
    /// there: a disk-only entry, which `park_current` adopts when it parks the same state. False: interrupted
    /// (`busy`) or failed.
    fn persist_live(&mut self, busy: &dyn Fn() -> bool) -> bool {
        let Some(s) = self.snap.as_ref() else { return true };
        if s.pos < 512 || s.pos > self.cached.len() {
            return true;
        }
        let toks = &self.cached[..s.pos];
        let marks: Vec<Arc<Mark>> = self.marks.iter().filter(|m| m.pos < s.pos).cloned().collect();
        let pts: Vec<Point> = marks.iter().map(|m| point(m)).collect();
        let logits = !s.logits.is_empty();
        let same = |e: &Entry<Ram>| self.mid.is_none() || e.id == s.id;
        if self.parked.entries.iter().any(|e| e.disk.is_some() && e.pos == s.pos && e.logits == logits && e.marks == pts && e.toks[..] == toks[..] && same(e)) {
            return true;
        }
        let Some(d) = self.disk.as_mut() else { return true };
        let p = match self.gm.park_copy(s) {
            Ok(p) => p,
            Err(e) => {
                tracing::warn!("conversation cache: live state not copied: {e:#}");
                return false;
            }
        };
        let ram = Ram { state: p, marks };
        if !kvdisk::make_room(d, &mut self.parked, ram.bytes() as u64 + FILE_OVERHEAD) {
            tracing::warn!(mb = ram.bytes() / 1_000_000, "conversation cache: no room on disk for the live conversation");
            self.disk_retry = Some(Instant::now() + Duration::from_secs(60));
            return false;
        }
        let toks = toks.to_vec();
        let mrefs: Vec<_> = ram.marks.iter().map(|m| m.disk()).collect();
        let t = Instant::now();
        match d.write(&toks, &ram.state.disk(), &mrefs, busy) {
            Ok(Some(f)) => {
                tracing::info!(tokens = toks.len(), marks = mrefs.len(), mb = f.bytes / 1_000_000, ms = t.elapsed().as_millis() as u64, "live conversation written to disk");
                drop(mrefs);
                for e in self.parked.supersede(&toks) {
                    if let Some(old) = e.disk {
                        d.remove(&old);
                    }
                }
                let mut e = ram.into_entry(toks, Some(f));
                e.ram = None;
                self.parked.entries.push(e);
                true
            }
            Ok(None) => false,
            Err(err) => {
                tracing::warn!("conversation cache: write failed: {err:#}");
                self.disk_retry = Some(Instant::now() + Duration::from_secs(60));
                false
            }
        }
    }

    /// Bring the disk tier up to date: every slot's live conversation, then the parked conversations
    /// only in RAM, newest first. False: interrupted or failed (tried again at the next idle tick).
    fn flush(&mut self, busy: &dyn Fn() -> bool) -> bool {
        let cur = self.cur;
        let n = self.convs.len().max(1);
        for s in std::iter::once(cur).chain((0..n).filter(|&s| s != cur)) {
            if n > 1 {
                self.use_slot(s);
            }
            if !self.persist_live(busy) {
                self.use_slot(cur);
                return false;
            }
        }
        self.use_slot(cur);
        while let Some(k) = self.parked.entries.iter().rposition(|e| e.ram.is_some() && e.disk.is_none()) {
            if !self.write_entry(k, busy) {
                return false;
            }
        }
        true
    }

    /// Read parked entry `i`'s file into RAM; a file that fails its checks is deleted and the entry
    /// dropped (false).
    fn load(&mut self, i: usize) -> bool {
        let (d, e) = (self.disk.as_ref().expect("disk tier"), &mut self.parked.entries[i]);
        let f = e.disk.clone().expect("on disk");
        let t = Instant::now();
        let r = d.read(&f).and_then(|(toks, c, marks)| {
            anyhow::ensure!(toks == e.toks && c.pos == e.pos && marks.len() == e.marks.len(), "the file changed since the scan");
            Ok(Ram { state: Parked::from_disk(c), marks: marks.into_iter().map(|m| Arc::new(Mark::from_disk(m))).collect() })
        });
        match r {
            Ok(ram) => {
                tracing::info!(tokens = e.pos, mb = f.bytes / 1_000_000, ms = t.elapsed().as_millis() as u64, "parked conversation read from disk");
                let b = ram.bytes();
                e.ram = Some((ram, b));
                true
            }
            Err(err) => {
                tracing::warn!(file = %f.path.display(), "conversation cache file rejected and deleted: {err:#}");
                d.remove(&f);
                self.parked.entries.remove(i);
                false
            }
        }
    }

    /// Where to stop the prefill of prompt[start..] for a checkpoint at the end of the system prompt and
    /// tools (before the first turn token), which an agent's sub-agents share: when that is at least 512 tokens in and
    /// at most 4,096 tokens remain after it. Passes of up to 4,096 tokens run cold experts on the CPU (the hybrid
    /// prefill) instead of streaming every expert, so the split costs little; a longer remainder would add a full pass.
    fn system_cut(&self, start: usize, prompt: &[u32]) -> Option<usize> {
        let tt = self.turn_token?;
        let first = prompt.iter().skip(1).position(|&t| t == tt)? + 1;
        (first > start && first >= 512 && prompt.len() - first <= 4096).then_some(first)
    }

    /// Show the conversation cache on the dashboard (once or twice per request).
    fn publish_cache(&self) {
        let others = self.convs.iter().flatten();
        self.metrics.set_cache(CacheView {
            enabled: self.park_slots > 0,
            slots: self.park_slots,
            budget_bytes: self.park_bytes,
            bytes: self.parked.ram_bytes(),
            entries: self.parked.entries.iter().filter_map(|e| Some(CacheEntry { tokens: e.pos, marks: e.marks.len(), bytes: e.ram.as_ref()?.1 })).collect(),
            live_tokens: self.cached.len() + others.clone().map(|c| c.cached.len()).sum::<usize>(),
            live_marks: self.marks.len() + others.map(|c| c.marks.len()).sum::<usize>(),
        });
        self.metrics.set_disk_cache(DiskCacheView {
            disk_enabled: self.disk.is_some(),
            disk_bytes: self.parked.disk_bytes() as usize,
            disk_budget_bytes: self.disk.as_ref().map_or(0, |d| d.budget as usize),
            disk_parked: self.parked.entries.iter().filter(|e| e.disk.is_some()).count(),
        });
    }

    /// Make slot `s` current: its conversation here, its sequence state in the model.
    fn use_slot(&mut self, s: usize) {
        if s == self.cur {
            return;
        }
        let mut c = self.convs[s].take().expect("slot conversation");
        std::mem::swap(&mut self.cached, &mut c.cached);
        std::mem::swap(&mut self.snap, &mut c.snap);
        std::mem::swap(&mut self.marks, &mut c.marks);
        self.convs[self.cur] = Some(c);
        self.cur = s;
        self.gm.set_lane(s);
    }

    /// The prompt's cache keys (`vision::cache_key`: image positions keyed by the image's content), tagged
    /// when LUMA_ABLATE is loaded and off for this request (`prefix::tag_unablated`: the cache never resumes a state
    /// computed the other way), and whether the request applies LUMA_ABLATE (None: not loaded).
    fn key(&self, prompt: &[u32], p: &GenParams) -> (Vec<u32>, Option<bool>) {
        let mut key = crate::vision::cache_key(prompt, &p.images);
        let ablate = self.ablate_default.map(|d| p.ablate.unwrap_or(d));
        if ablate == Some(false) {
            prefix::tag_unablated(&mut key);
        }
        (key, ablate)
    }

    /// Bring the live state to the longest reusable prefix of `prompt` (the live conversation, a parked one, a
    /// checkpoint of either, or a checkpoint of another slot's: `prefix::resume` picks; then a mid-prompt checkpoint
    /// further on where the prefill from there would cut a chunk, `prefix::resume_mid`) and encode the images past it:
    /// the prompt tokens reused, the prompt's cache keys, the next-token logits stored with the state reached when
    /// that is the prompt's end (an exact retry: nothing is left to prefill), and where the prefill cuts its chunks
    /// from (None: from the live state, which no restore point names).
    fn admit(&mut self, prompt: &[u32], p: &GenParams) -> Result<(usize, Vec<u32>, Option<Vec<f32>>, Option<Grid>)> {
        anyhow::ensure!(!prompt.is_empty(), "empty prompt");
        // the live prefix and the parked conversations are matched on cache keys
        let (key, ablate) = self.key(prompt, p);
        // this slot's prefill and decode apply LUMA_ABLATE as the request asks (the slot keeps the setting)
        if let Some(on) = ablate {
            self.gm.set_ablate(on);
        }
        let (from, start, grid, mid) = loop {
            let (from, start, grid, mid) = {
                let pts = |ms: &[Arc<Mark>]| -> Vec<Point> { ms.iter().map(|m| point(m)).collect() };
                let (live_marks, other_marks) = (pts(&self.marks), self.convs.iter().map(|c| c.as_ref().map(|c| pts(&c.marks))).collect::<Vec<_>>());
                let live = View { toks: &self.cached, snap: self.snap.as_ref().map(|s| Point { pos: s.pos, logits: !s.logits.is_empty(), id: s.id, grid: None }), marks: &live_marks };
                // the parked conversations in RAM and on disk alike
                let parked = self.parked.views();
                let others: Vec<Option<View>> = self.convs.iter().zip(&other_marks).map(|(c, m)| Some(View { toks: &c.as_ref()?.cached, snap: None, marks: m.as_ref()? })).collect();
                let (from, start) = prefix::resume(&key, &live, self.gm.pos, &parked, &others);
                // the restore point the prefill starts from (0: token 0); the live state has none, except when it is
                // empty: `resume` extends an empty live state (a fresh engine, or one reset by `drop_live` / `fall_back`)
                // at position 0, which is the reset state a cold prefill starts from
                let base = match from {
                    Resume::Cold => Some(0),
                    Resume::Live => (start == 0).then_some(0),
                    Resume::Snap => live.snap.map(|s| s.id),
                    Resume::Mark(j) => Some(live.marks[j].id),
                    Resume::Parked(i, None) => parked[i].snap.map(|s| s.id),
                    Resume::Parked(i, Some(j)) => Some(parked[i].marks[j].id),
                    Resume::Fork(s, j) => others[s].as_ref().map(|v| v.marks[j].id),
                };
                let grid = match self.mid {
                    Some(MidCfg { tmax: None, .. }) => Some(Grid { base: Grid::ANY, at: start }),
                    _ => base.map(|base| Grid { base, at: start }),
                };
                let mid = match (self.mid, grid) {
                    (Some(c), Some(g)) if start < key.len() => {
                        let hi = self.system_cut(start, prompt).unwrap_or(prompt.len());
                        prefix::resume_mid(&key, &live, &parked, &others, g, hi, c.tmax, c.rest)
                    }
                    _ => None,
                };
                match mid {
                    Some((f, n)) => (f, n, grid, true),
                    None => (from, start, grid, false),
                }
            };
            // a conversation only on disk is read back first; a file that fails its checks is dropped and
            // the choice made again without it
            if let Resume::Parked(i, _) = from {
                if self.parked.entries[i].ram.is_none() && !self.load(i) {
                    continue;
                }
            }
            break (from, start, grid, mid);
        };
        if mid {
            tracing::info!(tokens = start, chunk_grid_from = grid.map_or(0, |g| g.at), "resuming at a mid-prompt checkpoint");
        }
        self.gm.mid_prompt = mid;
        let exact = start == prompt.len();
        let mut logits = None;
        match from {
            Resume::Fork(j, i) => {
                let c = self.convs[j].as_ref().expect("slot conversation");
                let (m, cached, marks) = (c.marks[i].clone(), c.cached[..start].to_vec(), c.marks[..=i].to_vec());
                self.park_current()?;
                self.gm.fork_mark(j, &m).or_else(|e| self.failed(e))?;
                tracing::info!(tokens = start, slot = j, "started from another slot's checkpoint");
                self.metrics.restores.fetch_add(1, Relaxed);
                self.cached = cached;
                self.marks = marks;
                logits = exact.then(|| m.logits.clone());
            }
            Resume::Parked(i, None) => {
                // take the entry out before parking the live conversation: park_current pushes and may evict or
                // supersede entries, which shifts the indices (with a full list this resumed the wrong conversation)
                let e = self.parked.entries.remove(i);
                let bad = {
                    let ram = &e.ram.as_ref().expect("read in").0;
                    (e.toks.len() != start || ram.state.pos != start).then(|| {
                        anyhow::anyhow!("parked entry: {} tokens, state at {}, expected {start}", e.toks.len(), ram.state.pos)
                    })
                };
                if let Some(err) = bad {
                    self.parked.entries.push(e);
                    return Err(err);
                }
                if let Err(err) = self.park_current() {
                    self.parked.entries.push(e);
                    return Err(err);
                }
                if let Err(err) = self.gm.unpark(&e.ram.as_ref().expect("read in").0.state).or_else(|e| self.failed(e)) {
                    self.parked.entries.push(e);
                    return Err(err);
                }
                let (ram, _) = e.ram.expect("read in");
                tracing::info!(tokens = start, "resumed parked conversation");
                self.metrics.restores.fetch_add(1, Relaxed);
                // its file stays, a disk copy of the live conversation until a later state of it is written
                // or parked (which supersedes it); the live state wins ties with it in `prefix::resume`
                if let Some(f) = e.disk {
                    self.disk.as_ref().expect("disk tier").touch(&f);
                    self.parked.entries.push(Entry { toks: e.toks.clone(), pos: e.pos, logits: e.logits, id: e.id, marks: e.marks, ram: None, disk: Some(f) });
                }
                self.cached = e.toks;
                self.marks = ram.marks;
                logits = exact.then_some(ram.state.logits);
            }
            Resume::Parked(i, Some(j)) => {
                // the entry stays parked (the prompt diverges from it), most recent now
                let e = self.parked.entries.remove(i);
                if let Err(err) = self.park_current() {
                    self.parked.entries.push(e);
                    return Err(err);
                }
                if let Err(err) = {
                    let ram = &e.ram.as_ref().expect("read in").0;
                    self.gm.unpark_at(&ram.state, Some(&ram.marks[j]))
                }
                .or_else(|e| self.failed(e))
                {
                    self.parked.entries.push(e);
                    return Err(err);
                }
                let ram = &e.ram.as_ref().expect("read in").0;
                tracing::info!(tokens = start, of = e.toks.len(), "resumed parked conversation at a checkpoint");
                self.metrics.restores.fetch_add(1, Relaxed);
                self.cached = e.toks[..start].to_vec();
                self.marks = ram.marks[..=j].to_vec();
                logits = exact.then(|| ram.marks[j].logits.clone());
                if let (Some(d), Some(f)) = (&self.disk, &e.disk) {
                    d.touch(f);
                }
                self.parked.entries.push(e);
                self.trim();
            }
            Resume::Mark(j) => {
                // park the conversation first: the rows past the checkpoint get overwritten
                let m = self.marks[j].clone();
                self.park_current()?;
                self.gm.restore_mark(&m).or_else(|e| self.failed(e))?;
                tracing::info!(tokens = m.pos, of = self.cached.len(), "rewound to a checkpoint");
                self.cached.truncate(m.pos);
                self.marks.truncate(j + 1);
                logits = exact.then(|| m.logits.clone());
            }
            Resume::Live => {}
            Resume::Snap => {
                let s = self.snap.as_ref().expect("live snapshot");
                // a stopped prefill's mid-prompt checkpoint past it (`fall_back`): this prompt leaves that one's tokens before
                // it (`resume_mid` would have taken it) and overwrites its rows
                self.marks.retain(|m| m.pos <= s.pos);
                let r = self.gm.restore(s);
                logits = exact.then(|| s.logits.clone());
                r.or_else(|e| self.failed(e))?;
            }
            Resume::Cold => {
                self.park_current()?;
                self.gm.reset();
                self.marks.clear();
            }
        }
        // one line per request: what was reused, from where, and whether the prompt needs no prefill
        let ablate = ablate.map_or("default", |a| if a { "on" } else { "off" });
        tracing::info!(prompt = prompt.len(), reused = start, from = from.name(), exact, ablate, "prompt cache");
        // and the dashboard's record of it: the source, a tag of the conversation (a hash of its first token
        // ids), the slot
        self.metrics.prefill_begin(start, from.name(), super::metrics::conv_tag(prompt), self.cur);
        // images not already in the KV cache go through the vision tower; their span rows replace the embeddings
        self.gm.images.clear();
        for im in p.images.iter().filter(|im| im.start + im.len() > start) {
            let vw = self.vision.as_ref().ok_or_else(|| anyhow::anyhow!("image input needs the vision weights (--vision)"))?;
            let tv = Instant::now();
            let rows = self.gm.encode_image(vw, im)?;
            tracing::info!(patches = im.n_vit_h * im.n_vit_w, tokens = im.len(), ms = tv.elapsed().as_millis() as u64, "image encoded");
            self.gm.images.push((im.start, rows));
        }
        Ok((start, key, logits, grid))
    }

    /// A resume, prefill or decode step that failed part way: the caches hold part of a state, so the current slot's
    /// conversation is dropped (its caches may hold part of a prompt or of a step: a failed decode step leaves the
    /// compressed-row counters and the Engram history moved on, `pos` not) and the error passed on.
    fn failed<T>(&mut self, e: anyhow::Error) -> Result<T> {
        self.drop_live();
        self.publish_cache();
        Err(e)
    }

    /// The current slot's conversation dropped after an error (`failed`).
    fn drop_live(&mut self) {
        self.cached.clear();
        self.snap = None;
        self.marks.clear();
        self.gm.reset();
        self.gm.images.clear();
    }

    /// A prefill of the prompt keyed `key` stopped at a chunk boundary: the earlier chunks skipped the
    /// decoder half, so the state is not valid there for every continuation. With LUMA_MID_CKPT, a stop on the
    /// prefill's grid (`grid`, a full chunk's end) keeps its chunks as a mid-prompt checkpoint, which a later prompt
    /// whose own prefill cuts a chunk there (a retry) resumes at. Then back to the furthest restore point, all of which
    /// are prefixes of the prompt: the last checkpoint other than a mid-prompt one (the system prompt's taken in this
    /// prefill, or one at or before where the prompt resumed) or the live snapshot (the previous prompt end, at or
    /// before it), else nothing. Rows below a restore point's counters were not touched (the prefill appended above
    /// them). The conversation's tokens reach its last checkpoint.
    fn fall_back(&mut self, key: &[u32], grid: Option<Grid>) -> Result<()> {
        if let (Some(c), Some(g)) = (self.mid, grid) {
            let p = self.gm.pos;
            if p > g.at && c.tmax.is_none_or(|t| (p - g.at) % t == 0) && p + c.rest <= key.len() && !self.marks.iter().any(|m| m.pos >= p) {
                self.push_mid(g)?;
                tracing::info!(tokens = p, "prefill stopped: its chunks kept as a mid-prompt checkpoint");
            }
        }
        // the checkpoints past the point it goes back to keep the history the state there no longer has
        let hist = self.marks.iter().any(|m| m.grid.is_some()).then(|| self.gm.history());
        let snap_pos = self.snap.as_ref().map(|s| s.pos);
        if let Some(m) = self.marks.iter().rev().find(|m| m.grid.is_none()).filter(|m| snap_pos.is_none_or(|s| m.pos >= s)).cloned() {
            self.gm.restore_mark(&m)?;
            tracing::info!(tokens = m.pos, "prefill stopped: back to a checkpoint");
        } else if let Some(s) = &self.snap {
            self.gm.restore(s)?;
            tracing::info!(tokens = s.pos, "prefill stopped: back to the snapshot");
        } else {
            // (the kept chunks' rows stay: their checkpoint is only the state over them)
            self.gm.reset_keeping(self.marks.last().map_or(0, |m| m.pos));
            tracing::info!("prefill stopped: no restore point, the state is empty");
        }
        if let Some(h) = hist {
            self.marks.iter().filter(|m| m.pos > self.gm.pos).for_each(|m| m.keep_history(&h));
        }
        self.cached = key[..self.gm.pos.max(self.marks.last().map_or(0, |m| m.pos))].to_vec();
        Ok(())
    }

    /// A mid-prompt checkpoint at the current position, a chunk end of a prefill cutting chunks on `grid`; the
    /// conversation's oldest ones go past LUMA_MID_CKPT_MAX.
    fn push_mid(&mut self, grid: Grid) -> Result<()> {
        let mut m = self.gm.take_mark()?;
        m.grid = Some(grid);
        self.marks.push(Arc::new(m));
        let max = self.mid.map_or(0, |c| c.max);
        while self.marks.iter().filter(|m| m.grid.is_some()).count() > max {
            let k = self.marks.iter().position(|m| m.grid.is_some()).expect("a mid-prompt checkpoint");
            self.marks.remove(k);
        }
        Ok(())
    }

    /// The chunk ends a prefill keeps as mid-prompt checkpoints (LUMA_MID_CKPT): in its first part (`segs[0]`), on its
    /// grid, each a full chunk's end (at least the decoder cone before the part's end: the same chunk end a cold
    /// prefill from the grid's base cuts), LUMA_MID_CKPT_MIN or more before the prompt's end; the last
    /// LUMA_MID_CKPT_MAX of them. When chunks are sized to each prompt, the ends `pb`'s chunks have, that many spread over
    /// them (`prefix::spread`).
    fn mid_targets(&mut self, grid: Option<Grid>, segs: &[(usize, usize)], len: usize, pb: Option<&crate::gpumodel::PrefillBufs>) -> Result<Vec<usize>> {
        let (Some(c), Some(g), Some(&(lo, hi))) = (self.mid, grid, segs.first()) else { return Ok(vec![]) };
        let Some(tmax) = c.tmax else {
            let Some(pb) = pb else { return Ok(vec![]) };
            let ends = self.gm.chunk_ends(pb, lo, hi - lo)?;
            let ends: Vec<usize> = ends.iter().filter(|&&e| e < hi - lo).map(|e| lo + e).filter(|&p| p + c.min <= len).collect();
            return Ok(prefix::spread(&ends, c.max));
        };
        if lo < g.at || (lo - g.at) % tmax != 0 {
            return Ok(vec![]);
        }
        let mut v: Vec<usize> = (1..).map(|k| lo + k * tmax).take_while(|&p| p + c.cone <= hi).filter(|&p| p + c.min <= len).collect();
        v.drain(..v.len().saturating_sub(c.max));
        Ok(v)
    }

    /// One line per request on where its time to the first token went: the admission (restoring a cached
    /// state), the prefill buffers (LUMA_LEND_KEEP's carve, or the lent tail given back), the host's waits inside the
    /// prefill (file-tier expert reads, Engram rows), the CPU experts' compute beside the GPU's, the slowest layer's MoE
    /// call, and the prompt-end checkpoint. Always on; host clocks only, nothing synchronizes.
    fn log_timing(&mut self, n: usize, total: Duration, admit: Duration, pb: Duration, done: Duration) {
        let t = std::mem::take(&mut self.gm.ptimes);
        let ms = |d: Duration| d.as_secs_f64() * 1e3;
        tracing::info!(
            tokens = n,
            total_ms = %format_args!("{:.0}", ms(total)),
            admit_ms = %format_args!("{:.1}", ms(admit)),
            buffers_ms = %format_args!("{:.1}", ms(pb)),
            moe_ms = %format_args!("{:.0}", ms(t.moe_total)),
            slowest_layer = t.moe_max_layer,
            slowest_ms = %format_args!("{:.1}", ms(t.moe_max)),
            file_wait_ms = %format_args!("{:.0}", ms(t.file_wait)),
            file_experts = t.file_jobs,
            from_cache = t.cache_hits,
            engram_wait_ms = %format_args!("{:.1}", ms(t.engram_wait)),
            cpu_experts_ms = %format_args!("{:.0}", ms(t.cpu_experts)),
            prompt_end_ms = %format_args!("{:.1}", ms(done)),
            "prefill timing"
        );
    }

    /// LUMA_PROF on the server: the sections GpuModel timed since the last call (seconds, synchronizing
    /// after each, so slower than unprofiled) logged as one line for the request's `what` (prefill / decode) of `n` tokens
    fn log_prof(&mut self, what: &str, n: usize) {
        if let Some(p) = self.gm.prof.as_mut().filter(|p| !p.is_empty()) {
            let s: Vec<String> = p.iter().map(|(k, v)| format!("{k} {v:.3}")).collect();
            tracing::info!(tokens = n, "{what} profile: {}", s.join(", "));
            p.clear();
        }
    }

    /// The whole prompt is in, `logits` after it (raw, before any sampling penalty): the previous prompt
    /// end becomes a checkpoint (when far enough past the last one, or among the newest), a snapshot here keeps the
    /// logits, the conversation's tokens are the prompt's keys.
    fn prompt_done(&mut self, key: Vec<u32>, logits: &[f32]) -> Result<()> {
        // an exact retry of the live prompt end restored its snapshot, which stays the snapshot here
        if !self.snap.as_ref().is_some_and(|s| s.pos == self.gm.pos) {
            // a snapshot still here is the live conversation's previous prompt end, which this prompt
            // continues (the other branches of `admit` took it): a checkpoint now if `prefix::keep_marks` keeps it, which
            // may drop the oldest recent one instead
            // (mid-prompt checkpoints apart: they stay, and the rule spaces the others)
            let last = self.marks.iter().rev().find(|m| m.grid.is_none()).map_or(0, |m| m.pos);
            if let Some(old) = self.snap.take().filter(|s| self.mark_gap > 0 && s.pos > last) {
                let mut pts: Vec<Point> = self.marks.iter().filter(|m| m.grid.is_none()).map(|m| point(m)).collect();
                pts.push(Point { pos: old.pos, logits: !old.logits.is_empty(), id: old.id, grid: None });
                let keep = prefix::keep_marks(&pts, self.mark_gap, self.mark_recent);
                let mut k = keep.iter();
                self.marks.retain(|m| m.grid.is_some() || *k.next().expect("a flag per checkpoint"));
                if keep.last() == Some(&true) {
                    let at = self.marks.partition_point(|m| m.pos < old.pos);
                    self.marks.insert(at, Arc::new(self.gm.mark_of(old)?));
                }
            }
            let mut s = self.gm.snapshot()?;
            s.logits = logits.to_vec();
            self.snap = Some(s);
        }
        self.cached = key;
        self.publish_cache();
        Ok(())
    }
}

// GPU state is created and used only on the engine thread (EngineHandle::spawn builds us there).
unsafe impl Send for Real {}

/// Runs on the engine thread (`EngineHandle::spawn`), so GPU contexts are created there.
pub fn real_engine(args: &RealEngineArgs, metrics: &Arc<Metrics>) -> Result<Box<dyn Engine>> {
    let m: &'static Model = Box::leak(Box::new(if args.model.is_dir() {
        Model::load_hf(&args.model)?
    } else {
        Model::load(&args.model, args.engram.as_deref())?
    }));
    let pl = Placement { gpu0_gb: args.gpu0_gb, gpu1_gb: args.gpu1_gb, arena_gb: args.arena_gb, prefill_chunk: args.chunk, rank: args.rank.clone(), slots: args.slots };
    let vision = args.vision.as_deref().map(VisionWeights::load).transpose()?;
    let mut gm = GpuModel::with_placement(m, 0, args.ctx, pl)?;
    // the dashboard: prefill progress, expert placement, the CPU worker's counters, VRAM by part
    gm.progress = Some(metrics.prefilled.clone());
    let ([gpu0, gpu1, arena, file], arena_bytes) = gm.expert_homes();
    let cpu_busy_ns = gm.cpu_busy_counter();
    let [chunk, wide_layers, layers] = gm.prefill_geometry();
    let vram_parts = gm.vram_breakdown().unwrap_or_else(|e| {
        tracing::warn!("dashboard VRAM breakdown: {e:#}");
        vec![]
    });
    let vram_parts_gpu1 = gm.vram_breakdown_gpu1().unwrap_or_else(|e| {
        tracing::warn!("dashboard GPU1 VRAM breakdown: {e:#}");
        vec![]
    });
    let gpu_uuids = gm.gpu_uuids().unwrap_or_else(|e| {
        tracing::warn!("dashboard GPU UUIDs (NVML's GPUs in its order instead): {e:#}");
        vec![]
    });
    metrics.set_engine(EngineView {
        homes: ExpertHomes { gpu0, gpu1, arena, file, arena_bytes },
        cpu: gm.cpu_worker().map(|w| WorkerCounters {
            busy_ns: w.busy_ns.clone(),
            detail: Some(WorkerDetail { fwd_bytes: w.fwd_bytes.clone(), split_ns: w.split_ns.clone(), la: w.la.clone(), served: w.served.clone() }),
        }),
        prefill_at: Some(&crate::gpumodel::PREFILL_AT),
        prefill_chunk: if chunk > 0 { chunk } else { args.chunk },
        wide_layers,
        layers,
        n_experts: m.cfg.n_experts,
        tiers: gm.expert_tiers(),
        lent: gm.lent_tail().map(|t| -> super::metrics::LentFn {
            Box::new(move |mask: &mut Vec<bool>| {
                mask.clear();
                mask.extend(t.mask.iter().flatten().map(|b| b.load(Relaxed)));
                t.on.load(Relaxed)
            })
        }),
        vram_parts,
        vram_parts_gpu1,
        gpu_uuids,
        max_context: args.ctx,
        expert_order: std::env::var("LUMA_RANK_COUNTS")
            .map(|v| v.split(':').filter(|f| !f.is_empty()).map(|f| f.rsplit('/').next().unwrap_or(f)).collect::<Vec<_>>().join(" + "))
            .unwrap_or_default(),
        placement_fnv: gm.placement_fnv,
    });
    let env = |k: &str, d: f64| std::env::var(k).ok().and_then(|v| v.parse::<f64>().ok()).unwrap_or(d);
    let (park_bytes, park_slots) = ((env("LUMA_PARK_GB", 4.0) * 1e9) as usize, env("LUMA_PARK_SLOTS", 8.0) as usize);
    // checkpoint spacing, LUMA_MARK_GAP tokens (0 = no checkpoints), and the newest LUMA_MARK_RECENT prompt
    // ends kept regardless of it (as many as LUMA_PARK_GB holds)
    let mark_gap = env("LUMA_MARK_GAP", 8192.0) as usize;
    let mark_recent = (env("LUMA_MARK_RECENT", 8.0) as usize).min(park_bytes / gm.mark_bytes());
    tracing::info!(gap = mark_gap, recent = mark_recent, "prompt-cache checkpoints");
    // LUMA_MID_CKPT (default on, with checkpoints on and a prefill chunk; 0 off): mid-prompt checkpoints
    let mid = (mark_gap > 0 && chunk > 0 && std::env::var("LUMA_MID_CKPT").map_or(true, |v| v != "0")).then(|| {
        let cone = gm.cone();
        MidCfg { tmax: (!gm.chunks_vary()).then_some(chunk), cone, rest: cone.max(gm.lend_keep_max() + 1), min: (env("LUMA_MID_CKPT_MIN", 0.0) as usize).max(cone), max: env("LUMA_MID_CKPT_MAX", 3.0) as usize }
    });
    if let Some(c) = mid {
        tracing::info!(chunk = c.tmax.map_or("sized to the prompt".into(), |t| t.to_string()), min = c.min, max = c.max, "mid-prompt checkpoints");
    }
    // LUMA_ABLATE per request: the `ablate` field, else LUMA_ABLATE_DEFAULT (default 1: on)
    let ablate_default = gm.has_ablate().then(|| env("LUMA_ABLATE_DEFAULT", 1.0) != 0.0);
    if let Some(d) = ablate_default {
        tracing::info!(default = d, "LUMA_ABLATE per request (\"ablate\": true / false)");
    }
    metrics.set_ablate(gm.has_ablate(), ablate_default);
    let turn_token = args.turn_token.filter(|_| mark_gap > 0);
    let n = gm.slots();
    let mut parked = Shelf::default();
    let disk = std::env::var("LUMA_KV_DISK_DIR").ok().filter(|d| !d.is_empty()).and_then(|dir| {
        // the disk tier: off unless LUMA_KV_DISK_DIR is set; a failure here leaves it off
        let t = Instant::now();
        let budget = (env("LUMA_KV_DISK_GB", 64.0) * 1e9) as u64;
        let extra: Vec<&std::path::Path> = args.vision.iter().chain(&args.rank).map(PathBuf::as_path).collect();
        let r = gm
            .device_identity()
            .and_then(|device| kvdisk::fingerprint(&args.model, args.engram.as_deref(), &args.tokenizer, &extra, &device))
            .and_then(|fp| Disk::open(std::path::Path::new(&dir), budget, fp, gm.kv_dims()));
        match r {
            Ok((mut d, found)) => {
                let fp = d.fingerprint[..16].to_string();
                parked.entries = found.into_iter().map(|f| Entry { toks: f.toks, pos: f.pos, logits: f.logits, id: f.id, marks: f.marks, ram: None, disk: Some(f.disk) }).collect();
                kvdisk::make_room(&mut d, &mut parked, 0);
                tracing::info!(dir, gb = budget as f64 / 1e9, conversations = parked.entries.len(), mb = parked.disk_bytes() / 1_000_000, other_mb = d.foreign_bytes() / 1_000_000, fingerprint = fp, ms = t.elapsed().as_millis() as u64, "conversation cache on disk");
                Some(d)
            }
            Err(e) => {
                tracing::warn!(dir, "conversation cache disk tier off: {e:#}");
                None
            }
        }
    });
    {
        let mut extras: Vec<(String, String)> = Vec::new();
        let lane_on = std::env::var("LUMA_LANE").map_or(false, |v| !v.is_empty() && v != "0");
        extras.push(("GPU lane".into(), if lane_on { "on".into() } else { "off".into() }));
        if let Some(d) = ablate_default {
            extras.push(("Ablation".into(), if d { "loaded (default on)".into() } else { "loaded (default off)".into() }));
        }
        if let Some(d) = disk.as_ref() {
            extras.push(("Disk KV tier".into(), format!("{:.0} GB", d.budget as f64 / 1e9)));
        }
        if gm.gpu_topk_enabled() {
            extras.push(("GPU top-K".into(), format!("on (K={})", crate::gpumodel::GPU_TOPK_K)));
        }
        extras.push(("Drafts".into(), if !gm.drafts() { "off".into() } else if gm.has_dspark() { "copied from the conversation, DSpark".into() } else { "copied from the conversation".into() }));
        metrics.set_extras(extras);
    }
    let drafter = gm.drafts().then(Drafter::default);
    let r = Real {
        gm,
        cached: vec![],
        snap: None,
        marks: vec![],
        stats: GenStats::default(),
        parked,
        park_bytes,
        park_slots,
        disk,
        idle_wait: Duration::from_secs_f64(env("LUMA_KV_IDLE_S", 5.0).max(0.0)),
        disk_retry: None,
        vision,
        turn_token,
        mark_gap,
        mark_recent,
        ablate_default,
        metrics: metrics.clone(),
        cpu_busy_ns,
        convs: if n > 1 { (0..n).map(|s| (s > 0).then(Conv::default)).collect() } else { vec![] },
        cur: 0,
        reqs: (0..n).map(|_| None).collect(),
        used: vec![Instant::now(); n],
        mid,
        drafter,
    };
    r.publish_cache();
    Ok(Box::new(r))
}

impl Engine for Real {
    fn generate(&mut self, prompt: &[u32], p: &GenParams, out: &mut dyn Emit) -> Result<Finish> {
        let t0 = Instant::now();
        // a request that fails reports its own (empty) stats, not the previous request's
        self.stats = GenStats::default();
        self.gm.ptimes = Default::default();
        let (start, key, ready, grid) = self.admit(prompt, p)?;
        let t_admit = t0.elapsed();
        let mut t_pb = Duration::ZERO;
        out.admitted(start);
        let mut logits = match ready {
            // an exact retry: the logits stored with the state, nothing to prefill
            Some(l) => l,
            None => {
                // the system prompt's checkpoint, then the rest
                let cut = self.system_cut(start, prompt);
                let segs = match cut {
                    Some(c) => vec![(start, c), (c, prompt.len())],
                    None => vec![(start, prompt.len())],
                };
                // LUMA_LEND_KEEP: a short prompt keeps the lent tail on
                let tb = Instant::now();
                let mut pb = self.gm.take_pb_for(prompt.len() - start)?;
                t_pb = tb.elapsed();
                let mids = self.mid_targets(grid, &segs, prompt.len(), Some(&pb))?;
                // `GpuModel::prefill`'s chunk loop, run here so that between chunks the worker may stop a
                // prefill nobody needs any more (None)
                let r = (|| -> Result<Option<Vec<f32>>> {
                    for (i, &(lo, hi)) in segs.iter().enumerate() {
                        let (mut off, mut logits) = (0, None);
                        while off < hi - lo {
                            if (i > 0 || off > 0) && !out.prefill_chunk(lo + off) {
                                return Ok(None);
                            }
                            (off, logits) = self.gm.prefill_step(&mut pb, &prompt[lo..hi], off)?;
                            if let Some(g) = grid.filter(|_| i == 0 && off < hi - lo && mids.contains(&(lo + off))) {
                                self.push_mid(g)?;
                            }
                        }
                        if i + 1 < segs.len() {
                            self.marks.push(Arc::new(self.gm.take_mark()?));
                        } else {
                            return logits.ok_or_else(|| anyhow::anyhow!("empty prompt")).map(Some);
                        }
                    }
                    unreachable!("the last segment returns")
                })();
                self.gm.pb = Some(pb);
                self.gm.images.clear();
                match r.or_else(|e| self.failed(e))? {
                    Some(l) => l,
                    None => {
                        self.fall_back(&key, grid).or_else(|e| self.failed(e))?;
                        self.stats = GenStats { prefill: Some(t0.elapsed()), decode: None, cached_prompt_tokens: start, cpu_busy: None };
                        self.publish_cache();
                        return Ok(Finish::Cancelled);
                    }
                }
            }
        };
        let tp = Instant::now();
        self.prompt_done(key, &logits).or_else(|e| self.failed(e))?;
        let prefill = t0.elapsed();
        self.log_timing(prompt.len() - start, prefill, t_admit, t_pb, tp.elapsed());
        self.log_prof("prefill", prompt.len() - start);
        let td = Instant::now();
        let busy0 = self.cpu_busy_ns.as_ref().map(|b| b.load(Relaxed));
        let mut pick = Picker::new(p);
        let mut fin = Finish::Length;
        // logprobs read a copy of the logits taken before the sampler's penalties (only when asked)
        let want = out.wants_logits();
        if self.gm.step_opt() {
            // LUMA_GPU_TOPK: extract top-128 logits on GPU (1 KB D2H vs 517 KB) when no penalties/logprobs/hesitation
            let use_topk = self.gm.gpu_topk_enabled() && !want && pick.can_use_topk(crate::gpumodel::GPU_TOPK_K);
            // LUMA_GPU_SAMPLE: GPU full categorical (8 B D2H) or GPU top-128 + exp-sum nucleus (1,040 B D2H) for top_k == 0
            let use_sample_full = self.gm.gpu_sample_enabled() && !want && pick.can_use_gpu_sample_full();
            let use_topk_nucleus = self.gm.gpu_sample_enabled() && !want && pick.can_use_gpu_topk_nucleus(crate::gpumodel::GPU_TOPK_K);
            let inv_t = 1.0 / pick.temperature() as f64;
            // LUMA_STEP_OPT: borrow pinned step_host[..vocab] via step_slice instead of allocating a 517 KB Vec each step
            let mut step_tok: Option<u32> = None;
            // LUMA_DRAFT: where the text repeats, the last token with the drafts of what follows in one pass. Every row goes
            // through the pick a step's logits would (the same draws, penalties and stops), and the pass keeps the tokens
            // up to the first draft the pick differs from: the reply is the one steps give.
            if let Some(d) = self.drafter.as_mut() {
                d.sync(prompt);
                if let Err(e) = self.gm.draft_words(prompt) {
                    return self.failed(e);
                }
            }
            let post = if use_sample_full {
                RowPost::Sample { inv_t }
            } else if use_topk || use_topk_nucleus {
                RowPost::TopK { inv_t: use_topk_nucleus.then_some(inv_t) }
            } else {
                RowPost::Logits
            };
            // passes, tokens drafted, drafts that were right; LUMA_DSPARK: calls
            let (mut passes, mut drafted, mut right, mut asked) = (0usize, 0usize, 0usize, 0usize);
            let mut left = p.max_new;
            while left > 0 {
                let mut t_it = Instant::now();
                let most = self.gm.pass_most().min(left);
                // the last token and the drafts behind it
                let (mut toks, mut n) = ([0; PASS_T], 1);
                if let (Some(prev), Some(d)) = (step_tok, self.drafter.as_mut()) {
                    d.draft(most);
                    if self.gm.has_dspark() && most > 1 && d.ask() {
                        match self.gm.guess(prev) {
                            Ok(Some(g)) => {
                                asked += 1;
                                // the request's next draws are known: they tell more than the draft model's probabilities alone
                                let u = (use_sample_full && inv_t == 1.0).then(|| pick.coming_draws::<{ dspark::GUESSES }>());
                                let g: [_; dspark::GUESSES] = std::array::from_fn(|j| (g[j].tok, u.map_or(g[j].p, |u| g[j].drawn(j, u[j]))));
                                d.guessed(most, &g, t_it.elapsed().as_secs_f32() * 1e3);
                                t_it = Instant::now();
                            }
                            Ok(None) => {}
                            Err(e) => return self.failed(e),
                        }
                    }
                    let drafts = d.drafts();
                    n += drafts.len();
                    toks[0] = prev;
                    toks[1..n].copy_from_slice(drafts);
                }
                if n > 1 {
                    let pos = self.gm.pos;
                    let fed = match self.gm.pass(&toks[..n], post, &pick.coming_draws::<PASS_T>()) {
                        Ok(n) => n,
                        Err(e) => return self.failed(e),
                    };
                    let (mut keep, mut stop) = (0, false);
                    let next = loop {
                        let (tok, raw) = match post {
                            RowPost::Sample { .. } => {
                                pick.next_f64();
                                (self.gm.pass_sampled(keep), None)
                            }
                            RowPost::TopK { inv_t: None } => {
                                let tk = self.gm.pass_topk(keep);
                                (pick.pick_topk(&tk.vals, &tk.ids), None)
                            }
                            RowPost::TopK { inv_t: Some(_) } => {
                                let tk = self.gm.pass_topk_sum(keep);
                                let tok = match pick.pick_topk_nucleus(&tk.vals, &tk.ids, tk.sum_exp) {
                                    Some(t) => t,
                                    None => match self.gm.pass_copy_logits(keep) {
                                        Ok(l) => pick.pick(l),
                                        Err(e) => return self.failed(e),
                                    },
                                };
                                (tok, None)
                            }
                            RowPost::Logits => {
                                let l = self.gm.pass_row(keep);
                                let raw = want.then(|| l.to_vec());
                                (pick.pick(l), raw)
                            }
                        };
                        self.cached.push(toks[keep]);
                        (keep, left) = (keep + 1, left - 1);
                        self.drafter.as_mut().unwrap().push(tok);
                        if !out.token(tok, raw.as_deref()) {
                            fin = Finish::Cancelled;
                            stop = true;
                        }
                        stop |= pos + keep + 1 >= self.gm.max_ctx();
                        if stop || keep == fed || left == 0 || toks[keep] != tok {
                            break tok;
                        }
                    };
                    if let Err(e) = self.gm.pass_commit(keep, next) {
                        return self.failed(e);
                    }
                    self.drafter.as_mut().unwrap().timed(fed, t_it.elapsed().as_secs_f32() * 1e3);
                    (passes, drafted, right) = (passes + 1, drafted + fed - 1, right + keep - 1);
                    if stop {
                        step_tok = None;
                        break;
                    }
                    step_tok = Some(next);
                    continue;
                }
                left -= 1;
                let stepped = step_tok.is_some();
                let (tok, raw) = match step_tok.take() {
                    None => {
                        let raw = want.then(|| logits.clone());
                        (pick.pick(&mut logits), raw)
                    }
                    Some(prev) if use_topk => {
                        let tk = match self.gm.step_topk(prev) {
                            Ok(t) => t,
                            Err(e) => return self.failed(e),
                        };
                        self.cached.push(prev);
                        (pick.pick_topk(&tk.vals, &tk.ids), None)
                    }
                    Some(prev) if use_sample_full => {
                        let u = pick.next_f64();
                        let (tok, _nf) = match self.gm.step_sample_full(prev, inv_t, u) {
                            Ok(r) => r,
                            Err(e) => return self.failed(e),
                        };
                        self.cached.push(prev);
                        (tok, None)
                    }
                    Some(prev) if use_topk_nucleus => {
                        let tk = match self.gm.step_topk_sum(prev, inv_t) {
                            Ok(t) => t,
                            Err(e) => return self.failed(e),
                        };
                        self.cached.push(prev);
                        let tok = match pick.pick_topk_nucleus(&tk.vals, &tk.ids, tk.sum_exp) {
                            Some(t) => t,
                            None => {
                                let sl = match self.gm.copy_logits_host() {
                                    Ok(l) => l,
                                    Err(e) => return self.failed(e),
                                };
                                pick.pick(sl)
                            }
                        };
                        (tok, None)
                    }
                    Some(prev) => {
                        let sl = match self.gm.step_slice(prev) {
                            Ok(l) => l,
                            Err(e) => return self.failed(e),
                        };
                        self.cached.push(prev);
                        let raw = want.then(|| sl.to_vec());
                        (pick.pick(sl), raw)
                    }
                };
                if let Some(d) = self.drafter.as_mut() {
                    d.push(tok);
                }
                if !out.token(tok, raw.as_deref()) {
                    fin = Finish::Cancelled;
                    break;
                }
                if self.gm.pos + 1 >= self.gm.max_ctx() {
                    break;
                }
                step_tok = Some(tok);
                if let Some(d) = self.drafter.as_mut().filter(|_| stepped) {
                    d.timed(1, t_it.elapsed().as_secs_f32() * 1e3);
                }
            }
            if passes > 0 {
                tracing::info!(passes, drafted, right, asked, "drafts");
            }
            if let Some(last) = step_tok {
                if use_topk {
                    if let Err(e) = self.gm.step_topk(last) {
                        return self.failed(e);
                    }
                } else if use_sample_full || use_topk_nucleus {
                    if let Err(e) = self.gm.step_sample_full(last, 1.0, 0.0) {
                        return self.failed(e);
                    }
                } else if let Err(e) = self.gm.step_slice(last) {
                    return self.failed(e);
                }
                self.cached.push(last);
            }
        } else {
            for _ in 0..p.max_new {
                let raw = want.then(|| logits.clone());
                let tok = pick.pick(&mut logits);
                if !out.token(tok, raw.as_deref()) {
                    fin = Finish::Cancelled;
                    break;
                }
                if self.gm.pos + 1 >= self.gm.max_ctx() {
                    break;
                }
                logits = match self.gm.step(tok) {
                    Ok(l) => l,
                    Err(e) => return self.failed(e),
                };
                self.cached.push(tok);
            }
        }
        self.log_prof("decode", self.cached.len().saturating_sub(prompt.len()));
        let cpu_busy = self.cpu_busy_ns.as_ref().zip(busy0).map(|(b, b0)| Duration::from_nanos(b.load(Relaxed).saturating_sub(b0)));
        self.stats = GenStats { prefill: Some(prefill), decode: Some(td.elapsed()), cached_prompt_tokens: start, cpu_busy };
        self.publish_cache();
        Ok(fin)
    }

    fn last_stats(&self) -> GenStats {
        self.stats
    }

    fn slots(&self) -> usize {
        self.gm.slots()
    }

    /// The free slot holding the longest prefix of the prompt (512 tokens or more), else the least recently used.
    fn slot_pick(&mut self, prompt: &[u32], p: &GenParams, free: &[usize]) -> usize {
        let (key, _) = self.key(prompt, p);
        let reuse = |s: usize| {
            let c = if s == self.cur { &self.cached } else { &self.convs[s].as_ref().expect("slot conversation").cached };
            let n = key.iter().zip(c).take_while(|(a, b)| a == b).count();
            if n >= 512 { n } else { 0 }
        };
        free.iter().copied().max_by_key(|&s| (reuse(s), std::cmp::Reverse(self.used[s]))).expect("a free slot")
    }

    fn slot_begin(&mut self, s: usize, prompt: &[u32], p: &GenParams) -> Result<usize> {
        let t0 = Instant::now();
        self.use_slot(s);
        let (start, key, ready, grid) = self.admit(prompt, p)?;
        let segs = match self.system_cut(start, prompt) {
            Some(c) => vec![(start, c), (c, prompt.len())],
            None => vec![(start, prompt.len())],
        };
        let mids = if ready.is_some() { vec![] } else { self.mid_targets(grid, &segs, prompt.len(), None)? };
        self.reqs[s] = Some(SlotReq { prompt: prompt.to_vec(), key, segs, seg: 0, off: 0, start, t0, prefill: None, decode_t0: None, ready, stopped: false, grid, mids });
        Ok(start)
    }

    fn slot_prefill(&mut self, s: usize) -> Result<Option<Vec<f32>>> {
        self.use_slot(s);
        let q = self.reqs[s].as_mut().expect("request in slot");
        let logits = match q.ready.take() {
            // an exact retry: the logits stored with the state, nothing to prefill
            Some(l) => l,
            None => {
                let (lo, hi) = q.segs[q.seg];
                let mut pb = self.gm.take_pb()?;
                let r = self.gm.prefill_step(&mut pb, &q.prompt[lo..hi], q.off);
                self.gm.pb = Some(pb);
                let (e, logits) = r?;
                // the chunk done before other slots' steps take the GPU
                self.gm.g.sync()?;
                q.off = e;
                // a mid-prompt checkpoint here (`mid_targets`)
                if let Some(g) = q.grid.filter(|_| q.seg == 0 && e < hi - lo && q.mids.contains(&(lo + e))) {
                    self.push_mid(g)?;
                }
                let q = self.reqs[s].as_mut().expect("request in slot");
                if e < hi - lo {
                    return Ok(None);
                }
                if q.seg + 1 < q.segs.len() {
                    // the system prompt's checkpoint, then the rest
                    (q.seg, q.off) = (q.seg + 1, 0);
                    self.marks.push(Arc::new(self.gm.take_mark()?));
                    return Ok(None);
                }
                logits.ok_or_else(|| anyhow::anyhow!("no logits after the last prefill chunk"))?
            }
        };
        let q = self.reqs[s].as_mut().expect("request in slot");
        q.prefill = Some(q.t0.elapsed());
        q.decode_t0 = Some(Instant::now());
        let key = std::mem::take(&mut q.key);
        self.gm.images.clear();
        self.prompt_done(key, &logits)?;
        Ok(Some(logits))
    }

    fn slot_done(&self, s: usize) -> usize {
        self.reqs[s].as_ref().map_or(0, |q| q.segs[q.seg].0 + q.off)
    }

    fn slot_cancel(&mut self, s: usize) {
        self.use_slot(s);
        let Some(q) = self.reqs[s].as_mut() else { return };
        let key = std::mem::take(&mut q.key);
        q.stopped = true;
        let grid = q.grid;
        self.gm.images.clear();
        if let Err(e) = self.fall_back(&key, grid) {
            // as after an error: slot_end empties the slot
            tracing::error!("prefill stop: {e:#}");
            self.reqs[s].as_mut().expect("request in slot").stopped = false;
        }
    }

    fn slot_step(&mut self, toks: &[(usize, u32)]) -> Result<Vec<Option<Vec<f32>>>> {
        // a full context takes no more tokens
        let room: Vec<bool> = toks
            .iter()
            .map(|&(s, _)| {
                self.use_slot(s);
                self.gm.pos + 1 < self.gm.max_ctx()
            })
            .collect();
        let go: Vec<(usize, u32)> = toks.iter().zip(&room).filter(|(_, r)| **r).map(|(t, _)| *t).collect();
        let r = self.gm.step_lanes(&go);
        // step_lanes leaves the model on its last slot
        self.gm.set_lane(self.cur);
        let mut out = match r {
            Ok(out) => out.into_iter(),
            Err(e) => {
                for &(s, _) in &go {
                    self.use_slot(s);
                    self.drop_live();
                }
                return Err(e);
            }
        };
        for &(s, tok) in &go {
            self.use_slot(s);
            self.cached.push(tok);
        }
        Ok(room.into_iter().map(|r| if r { out.next() } else { None }).collect())
    }

    /// The disk tier catches up once the engine has idled LUMA_KV_IDLE_S: the live conversations, then the
    /// parked ones only in RAM; a request coming in stops the write (it is redone at the next idle stretch).
    fn idle(&mut self, idle: Duration, busy: &dyn Fn() -> bool) {
        if self.disk.is_none() || idle < self.idle_wait || self.disk_retry.is_some_and(|t| Instant::now() < t) {
            return;
        }
        self.disk_retry = None;
        self.flush(busy);
    }

    /// At shutdown the disk tier gets everything: the live conversations and the parked ones.
    fn shutdown(&mut self) {
        if self.disk.is_some() {
            let t = Instant::now();
            let ok = self.flush(&|| false);
            tracing::info!(ok, ms = t.elapsed().as_millis() as u64, conversations = self.parked.entries.iter().filter(|e| e.disk.is_some()).count(), "conversation cache flushed to disk");
        }
    }

    fn slot_end(&mut self, s: usize) -> GenStats {
        self.used[s] = Instant::now();
        let Some(q) = self.reqs[s].take() else { return GenStats::default() };
        if q.prefill.is_none() && !q.stopped {
            // the prompt never got in (an error): the slot's caches hold part of it
            self.use_slot(s);
            self.drop_live();
        }
        self.publish_cache();
        GenStats { prefill: q.prefill, decode: q.decode_t0.map(|t| t.elapsed()), cached_prompt_tokens: q.start, cpu_busy: None }
    }
}
