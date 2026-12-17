//! Persistent SSD conversation cache for Qwen3.8-Flash-Next (`QW_KV_DISK_DIR`, falling back to `LUMA_KV_DISK_DIR`).
//!
//! Coexists safely with DeepSeek's `.kvc` files (`kvdisk.rs`) in the same directory: Qwen files use magic `QW38KVC1`,
//! extension `.qkc`, and temp files `.qkc.tmp.<pid>.<n>`. Only `.qkc` files are scanned, counted against the Qwen
//! budget, or evicted; non-`.qkc` files (including DeepSeek `.kvc` and `.tmp` files) are never touched.
//!
//! File format v1, little-endian, every section 4096-aligned (`O_DIRECT` via `kvdisk::{Writer, Reader}`):
//! ```text
//! Offset 0:
//!   "QW38KVC1" (8 B) | u32 header_bytes | u32 FORMAT (1) | u64 sum64(header_json) | header JSON (`QwenHeader`) | pad
//! Section 0 (metadata):
//!   toks u32[max_pos] | keys u32[max_pos]
//! Sections 1 .. 1 + N (per snapshot i in 0..N, sorted ascending by pos):
//!   recurrent state regions (dims.state_bytes, all 73 GDN + PLE regions)
//! Sections 1 + N .. 1 + 2*N (KV segments: segment i holds positions [prev_pos, snaps[i].pos)):
//!   range-major full-attention KV rows (`QwenGpu::cache_rows(prev_pos, pos_i)`)
//! Optional Section 1 + 2*N (present iff mtp_slots > 0):
//!   MTP K ring slots [0..mtp_slots) ([mtp_slots, 2, 256] f16) |
//!   MTP V ring slots [0..mtp_slots) transposed ([512, mtp_slots] f16)
//! ```
//!
//! Because KV rows are segmented by snapshot boundaries and every section has a fixed-width 16-hex-char `sum64` in the
//! header, writers stream GPU/ParkArena rows directly through a small bounce buffer without holding multi-GB copies in
//! RAM, and partial-prefix restores (`snap_idx < N - 1`) read and checksum only `[0..snaps[snap_idx].pos)`.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime};

use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};

use super::kvdisk::{
    self, ALIGN, Aligned, BUF, PREFIX, Reader, Sum64, Writer, align_up, atomic_rename, bytes, bytes_mut, digest_exe,
    digest_gguf_or_dir, digest_input, digest_path, fs_bytes, mtime, put, sum64,
};

pub const MAGIC: &[u8; 8] = b"QW38KVC1";
pub const FORMAT: u32 = 2;
pub const EXT: &str = "qkc";
pub const KBLK_BLOCK_BYTES: usize = 512;
/// Bytes per MTP ring slot in `kc` (`2 * 256 * 2`) and across the 512 rows of `vc` (`512 * 2`).
pub const MTP_SLOT_BYTES: usize = 1024;
/// Number of transposed channel rows in MTP `vc` (`2 * 256`).
pub const MTP_V_ROWS: usize = 512;

pub const KIND_BOUNDARY: u8 = 0;
pub const KIND_HEAD: u8 = 1;
pub const KIND_MID: u8 = 2;

const PLACEHOLDER_SUM: &str = "0000000000000000";
static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Disk-tier configuration parsed from `QW_KV_*` env vars (falling back to `LUMA_KV_*`).
#[derive(Debug, Clone)]
pub struct QwenDiskConfig {
    pub dir: PathBuf,
    pub budget_bytes: u64,
    /// Idle delay before background writeback; `None` means shutdown-only (`QW_KV_IDLE_S=0`).
    pub idle_wait: Option<Duration>,
}

impl QwenDiskConfig {
    pub fn from_env() -> Option<Self> {
        let dir = env_nonempty("QW_KV_DISK_DIR").or_else(|| env_nonempty("LUMA_KV_DISK_DIR"))?;
        let budget_gb = env_f64("QW_KV_DISK_GB").or_else(|| env_f64("LUMA_KV_DISK_GB")).unwrap_or(64.0).max(0.0);
        let idle_s = env_f64("QW_KV_IDLE_S").or_else(|| env_f64("LUMA_KV_IDLE_S")).unwrap_or(300.0);
        let idle_wait = (idle_s > 0.0).then(|| Duration::from_secs_f64(idle_s));
        Some(Self { dir: PathBuf::from(dir), budget_bytes: (budget_gb * 1e9) as u64, idle_wait })
    }
}

fn env_nonempty(k: &str) -> Option<String> {
    std::env::var(k).ok().filter(|v| !v.is_empty())
}

fn env_f64(k: &str) -> Option<f64> {
    std::env::var(k).ok().and_then(|v| v.parse::<f64>().ok())
}

/// Qwen model and cache geometry verified on every `.qkc` scan and restore.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QwenDims {
    pub ctx: usize,
    pub n_layers: usize,
    pub kv_int8: bool,
    pub state_bytes: usize,
    /// Per `QwenGpu::cache_rows(0, 1)` range: bytes per position.
    pub kv_row_bytes: Vec<usize>,
    /// [QW-S33] Number of full-attention layers carrying packed `kblk` blocks (512 B per 4-token block per layer).
    pub kblk_layers: usize,
    /// MTP ring capacity in cells (`0` when MTP is disabled).
    pub mtp_window: usize,
}

impl QwenDims {
    pub fn kv_bytes_per_pos(&self) -> usize {
        self.kv_row_bytes.iter().sum()
    }

    pub fn seg_bytes(&self, a: usize, b: usize) -> u64 {
        let kv = ((b - a) as u64) * (self.kv_bytes_per_pos() as u64);
        let kblk = ((b / 4 - a / 4) as u64) * (self.kblk_layers as u64) * (KBLK_BLOCK_BYTES as u64);
        kv + kblk
    }
}

/// Metadata for one snapshot in a conversation line.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SnapMeta {
    pub pos: usize,
    /// `KIND_BOUNDARY` (0), `KIND_HEAD` (1), or `KIND_MID` (2).
    pub kind: u8,
    pub used: u64,
    #[serde(default)]
    pub cuts: Option<Vec<usize>>,
}

/// One 4096-aligned file section and its fixed-width 16-hex-char `sum64`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Section {
    pub off: u64,
    pub len: u64,
    pub sum: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QwenHeader {
    pub fingerprint: String,
    pub max_pos: usize,
    pub kv_int8: bool,
    pub n_layers: usize,
    pub state_bytes: usize,
    pub kv_row_bytes: Vec<usize>,
    pub kblk_layers: usize,
    pub mtp_window: usize,
    pub mtp_slots: usize,
    pub snaps: Vec<SnapMeta>,
    pub sections: Vec<Section>,
}

/// A `.qkc` file tracked by `QwenKvDisk`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QwenDiskRef {
    pub path: PathBuf,
    pub bytes: u64,
}

/// A conversation line discovered on disk at startup (or just written).
#[derive(Debug, Clone)]
pub struct FoundLine {
    pub disk: QwenDiskRef,
    pub toks: Vec<u32>,
    pub keys: Vec<u32>,
    pub snaps: Vec<SnapMeta>,
    pub mtp_slots: usize,
}

/// What a startup scan found in one `.qkc` file.
pub enum Scanned {
    Ours(FoundLine),
    Foreign(String),
}

/// Metadata supplied when writing a conversation line.
pub struct LineMeta<'a> {
    pub toks: &'a [u32],
    pub keys: &'a [u32],
    pub snaps: &'a [SnapMeta],
    pub mtp_slots: usize,
}

/// Input files hashed into the Qwen disk-cache fingerprint.
#[derive(Default)]
pub struct FingerprintInputs<'a> {
    pub profile: Option<&'a Path>,
    pub mmproj: Option<&'a Path>,
    pub chat_template: Option<&'a Path>,
    pub mtp: Option<(&'a Path, Option<&'a Path>)>,
    pub ple: Option<&'a Path>,
}

/// Operational env vars excluded from the fingerprint because they do not alter computed model states.
const ALLOW_ENV: &[&str] = &[
    "LUMA_KV_DISK_DIR",
    "LUMA_KV_DISK_GB",
    "LUMA_KV_IDLE_S",
    "QW_KV_DISK_DIR",
    "QW_KV_DISK_GB",
    "QW_KV_IDLE_S",
    "LUMA_DRAIN_S",
    "LUMA_TRIM_IDLE_S",
    "LUMA_DROP_CACHE_DIRS",
    "LUMA_ROUTE_LOG",
];

/// Compute a strict SHA-256 fingerprint for Qwen3.8 `.qkc` cache files.
pub fn fingerprint(gguf: &Path, inputs: &FingerprintInputs<'_>, dims: &QwenDims, device: &str) -> Result<String> {
    use sha2::Digest;
    let mut h = sha2::Sha256::new();
    put(&mut h, "magic", MAGIC);
    put(&mut h, "format", &FORMAT.to_le_bytes());
    put(&mut h, "device", device.as_bytes());
    digest_exe(&mut h)?;
    let args: Vec<String> = std::env::args().collect();
    put(&mut h, "args", args.join("\0").as_bytes());

    let mut vars: Vec<(String, String)> = std::env::vars()
        .filter(|(k, _)| (k.starts_with("QW_") || k.starts_with("LUMA_")) && !ALLOW_ENV.contains(&k.as_str()))
        .collect();
    vars.sort();
    for (k, v) in &vars {
        put(&mut h, k, v.as_bytes());
        if !matches!(k.as_str(), "LUMA_ROUTE_COUNTS" | "LUMA_ROUTE_TRACE") && v.contains('/') && Path::new(v).try_exists()? {
            digest_path(&mut h, Path::new(v))?;
        }
    }

    digest_gguf_or_dir(&mut h, gguf)?;
    if let Some(p) = inputs.profile {
        put(&mut h, "expert-profile", p.as_os_str().as_encoded_bytes());
        digest_input(&mut h, p)?;
    }
    if let Some(p) = inputs.mmproj {
        put(&mut h, "mmproj", p.as_os_str().as_encoded_bytes());
        digest_input(&mut h, p)?;
    }
    if let Some(p) = inputs.chat_template {
        put(&mut h, "chat-template", p.as_os_str().as_encoded_bytes());
        digest_input(&mut h, p)?;
    }
    if let Some((rt, vocab)) = inputs.mtp {
        put(&mut h, "mtp-rt", rt.as_os_str().as_encoded_bytes());
        if rt != Path::new("embedded") {
            digest_input(&mut h, rt)?;
        }
        if let Some(vocab) = vocab {
            put(&mut h, "mtp-vocab", vocab.as_os_str().as_encoded_bytes());
            digest_input(&mut h, vocab)?;
        }
    }
    if let Some(p) = inputs.ple {
        put(&mut h, "ple", p.as_os_str().as_encoded_bytes());
        digest_input(&mut h, p)?;
    }

    put(&mut h, "kv-int8", &[u8::from(dims.kv_int8)]);
    put(&mut h, "mtp-window", &(dims.mtp_window as u64).to_le_bytes());
    put(&mut h, "n-layers", &(dims.n_layers as u64).to_le_bytes());
    put(&mut h, "state-bytes", &(dims.state_bytes as u64).to_le_bytes());
    let row_bytes: Vec<u64> = dims.kv_row_bytes.iter().map(|&r| r as u64).collect();
    put(&mut h, "kv-row-bytes", bytes(&row_bytes));
    put(&mut h, "kblk-layers", &(dims.kblk_layers as u64).to_le_bytes());

    Ok(h.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

fn parse_sum(s: &str) -> Result<u64> {
    ensure!(s.len() == 16, "section checksum {s:?} must be 16 hex chars");
    u64::from_str_radix(s, 16).with_context(|| format!("invalid section checksum {s:?}"))
}

/// Validate header invariants against `dims` and return the expected section byte lengths in file order.
fn expected_sections(h: &QwenHeader, d: &QwenDims) -> Result<Vec<u64>> {
    ensure!(h.kv_int8 == d.kv_int8, "kv_int8 mismatch");
    ensure!(h.n_layers == d.n_layers, "n_layers {} != {}", h.n_layers, d.n_layers);
    ensure!(h.state_bytes == d.state_bytes, "state_bytes {} != {}", h.state_bytes, d.state_bytes);
    ensure!(h.kv_row_bytes == d.kv_row_bytes, "kv_row_bytes mismatch");
    ensure!(h.kblk_layers == d.kblk_layers, "kblk_layers {} != {}", h.kblk_layers, d.kblk_layers);
    ensure!(h.mtp_window == d.mtp_window, "mtp_window {} != {}", h.mtp_window, d.mtp_window);
    ensure!(h.max_pos > 0 && h.max_pos <= d.ctx, "max_pos {} outside 1..={}", h.max_pos, d.ctx);
    ensure!(!h.snaps.is_empty(), "empty snapshot list");
    ensure!(
        h.mtp_slots <= h.mtp_window && (h.mtp_window > 0 || h.mtp_slots == 0),
        "mtp_slots {} invalid for window {}",
        h.mtp_slots,
        h.mtp_window
    );

    let mut prev = 0usize;
    for (i, s) in h.snaps.iter().enumerate() {
        ensure!(s.pos > prev && s.pos <= h.max_pos, "snapshot {i} pos {} out of order (prev={prev}, max={})", s.pos, h.max_pos);
        ensure!(matches!(s.kind, KIND_BOUNDARY | KIND_HEAD | KIND_MID), "snapshot {i} unknown kind {}", s.kind);
        prev = s.pos;
    }
    ensure!(prev == h.max_pos, "last snapshot pos {prev} != max_pos {}", h.max_pos);

    let mut lens = Vec::with_capacity(1 + 2 * h.snaps.len() + usize::from(h.mtp_slots > 0));
    // Section 0: toks u32[max_pos] + keys u32[max_pos]
    lens.push((h.max_pos as u64).checked_mul(8).context("metadata length overflows")?);
    // Sections 1..1+N: recurrent states
    for _ in &h.snaps {
        lens.push(d.state_bytes as u64);
    }
    // Sections 1+N..1+2N: KV segments (+ packed kblk blocks)
    let mut p0 = 0usize;
    for s in &h.snaps {
        lens.push(d.seg_bytes(p0, s.pos));
        p0 = s.pos;
    }
    // Optional MTP section
    if h.mtp_slots > 0 {
        let mtp_bytes = (h.mtp_slots as u64).checked_mul((2 * MTP_SLOT_BYTES) as u64).context("mtp length overflows")?;
        lens.push(mtp_bytes);
    }

    ensure!(h.sections.len() == lens.len(), "{} sections, expected {}", h.sections.len(), lens.len());
    for (i, (sec, &want)) in h.sections.iter().zip(&lens).enumerate() {
        ensure!(sec.len == want, "section {i}: {} bytes, expected {want}", sec.len);
        ensure!(sec.off % ALIGN as u64 == 0 && sec.off.checked_add(sec.len).is_some(), "section {i} unaligned or overflows");
        parse_sum(&sec.sum)?;
        if i > 0 {
            let prev_sec = &h.sections[i - 1];
            ensure!(sec.off >= prev_sec.off + prev_sec.len, "section {i} overlaps previous section");
        }
    }
    Ok(lens)
}

fn read_header(r: &mut Reader) -> Result<QwenHeader> {
    let mut pre = [0u8; PREFIX];
    r.seek(0);
    r.read(&mut pre).context("no header")?;
    ensure!(&pre[..8] == MAGIC, "not a Qwen3.8 conversation cache file");
    let hlen = u32::from_le_bytes(pre[8..12].try_into().unwrap()) as usize;
    let format = u32::from_le_bytes(pre[12..16].try_into().unwrap());
    ensure!(format == FORMAT, "format {format}, this build reads {FORMAT}");
    ensure!(hlen < 64 << 20, "header of {hlen} bytes");
    let mut js = vec![0u8; hlen];
    r.read(&mut js).context("truncated header")?;
    ensure!(sum64(&js) == u64::from_le_bytes(pre[16..24].try_into().unwrap()), "header checksum mismatch");
    Ok(serde_json::from_slice(&js)?)
}

fn read_toks_keys(r: &mut Reader, h: &QwenHeader) -> Result<(Vec<u32>, Vec<u32>)> {
    let sec = &h.sections[0];
    let want_sum = parse_sum(&sec.sum)?;
    let mut toks = vec![0u32; h.max_pos];
    let mut keys = vec![0u32; h.max_pos];
    r.seek(sec.off);
    r.read(bytes_mut(&mut toks)).context("truncated toks")?;
    r.read(bytes_mut(&mut keys)).context("truncated keys")?;
    let mut s = Sum64::new();
    s.update(bytes(&toks));
    s.update(bytes(&keys));
    ensure!(s.finish() == want_sum, "section 0 (toks/keys): checksum mismatch");
    Ok((toks, keys))
}

/// Streaming writer sink for one section, computing its `Sum64` on the fly.
pub struct SectionSink<'a, 'b> {
    w: &'a mut Writer<'b>,
    sum: Sum64,
    written: u64,
    expected: u64,
}

impl SectionSink<'_, '_> {
    /// Write bytes into the current section; `Ok(false)` means `busy()` interrupted the write.
    pub fn write(&mut self, data: &[u8]) -> Result<bool> {
        ensure!(self.written + data.len() as u64 <= self.expected, "section write overflow ({} + {} > {})", self.written, data.len(), self.expected);
        if !self.w.put(data)? {
            return Ok(false);
        }
        self.sum.update(data);
        self.written += data.len() as u64;
        Ok(true)
    }

    fn finish(self, label: &str) -> Result<Option<u64>> {
        ensure!(self.written == self.expected, "{label}: wrote {} bytes, expected {}", self.written, self.expected);
        if !self.w.pad()? {
            return Ok(None);
        }
        Ok(Some(self.sum.finish()))
    }
}

/// Streaming reader source for one section, verifying its `Sum64` on `finish`.
pub struct SectionSource<'a> {
    r: &'a mut Reader,
    sum: Sum64,
    rem: u64,
    expected_sum: u64,
}

impl SectionSource<'_> {
    pub fn remaining(&self) -> u64 {
        self.rem
    }

    pub fn read_exact(&mut self, dst: &mut [u8]) -> Result<()> {
        ensure!(dst.len() as u64 <= self.rem, "read past end of section ({} > {})", dst.len(), self.rem);
        self.r.read(dst)?;
        self.sum.update(dst);
        self.rem -= dst.len() as u64;
        Ok(())
    }

    fn finish(self, label: &str) -> Result<()> {
        ensure!(self.rem == 0, "{label}: {} unread bytes", self.rem);
        ensure!(self.sum.finish() == self.expected_sum, "{label}: checksum mismatch (a torn or corrupted write)");
        Ok(())
    }
}

/// Qwen3.8 persistent `.qkc` conversation cache directory.
pub struct QwenKvDisk {
    pub dir: PathBuf,
    pub fingerprint: String,
    pub budget: u64,
    pub min_free: u64,
    pub dims: QwenDims,
    /// `.qkc` files of another fingerprint / format / longer `--ctx`, oldest first: evicted before ours.
    foreign: Vec<(PathBuf, u64, SystemTime)>,
}

fn is_qkc_tmp(path: &Path) -> bool {
    path.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.contains(".qkc.tmp."))
}

impl QwenKvDisk {
    /// Open (create) `dir`, clean stale `.qkc.tmp.*` files, and scan `.qkc` files (oldest use first).
    /// Non-`.qkc` files (e.g. DeepSeek `.kvc` or `.tmp`) are ignored completely.
    pub fn open(dir: &Path, budget: u64, fingerprint: String, dims: QwenDims) -> Result<(Self, Vec<FoundLine>)> {
        fs::create_dir_all(dir).with_context(|| format!("{}", dir.display()))?;
        let total = fs_bytes(dir).map_or(0, |(_, t)| t);
        let min_free = (total / 50).min(16 << 30);
        let mut d = Self { dir: dir.to_path_buf(), fingerprint, budget, min_free, dims, foreign: vec![] };
        let mut found = vec![];
        let mut unused: std::collections::BTreeMap<String, (usize, u64)> = Default::default();

        for ent in fs::read_dir(dir)? {
            let path = ent?.path();
            if is_qkc_tmp(&path) {
                let _ = fs::remove_file(&path);
                continue;
            }
            if path.extension().and_then(|e| e.to_str()) != Some(EXT) {
                continue;
            }
            let Ok(meta) = fs::metadata(&path) else { continue };
            match d.scan(&path, meta.len()) {
                Ok(Scanned::Ours(line)) => found.push((mtime(&meta), line)),
                Ok(Scanned::Foreign(why)) => {
                    tracing::debug!(file = %path.display(), why, "qwen conversation cache file not used");
                    let n = unused.entry(why).or_default();
                    (n.0, n.1) = (n.0 + 1, n.1 + meta.len());
                    d.foreign.push((path, meta.len(), mtime(&meta)));
                }
                Err(e) => {
                    tracing::warn!(file = %path.display(), "qwen conversation cache file rejected and deleted: {e:#}");
                    let _ = fs::remove_file(&path);
                }
            }
        }
        found.sort_by_key(|(t, _)| *t);
        d.foreign.sort_by_key(|f| f.2);
        for (why, (files, bytes)) in unused {
            tracing::info!(files, mb = bytes >> 20, why, "qwen conversation cache files not used, kept until the budget needs their room");
        }
        Ok((d, found.into_iter().map(|(_, f)| f).collect()))
    }

    /// Scan and validate one `.qkc` file's header, dimensions, length, and Section 0 (`toks` + `keys`).
    pub fn scan(&self, path: &Path, size: u64) -> Result<Scanned> {
        let mut r = Reader::open(path, 1 << 20)?;
        let h = match read_header(&mut r) {
            Ok(h) => h,
            Err(e) if e.to_string().starts_with("format ") => return Ok(Scanned::Foreign(e.to_string())),
            Err(e) => return Err(e),
        };
        if h.fingerprint != self.fingerprint {
            return Ok(Scanned::Foreign("another binary, model or configuration (fingerprint)".into()));
        }
        if h.max_pos > self.dims.ctx {
            return Ok(Scanned::Foreign(format!("{} tokens, longer than --ctx {}", h.max_pos, self.dims.ctx)));
        }
        expected_sections(&h, &self.dims)?;
        let end = h.sections.last().map_or(0, |s| s.off + s.len);
        ensure!(size >= end, "truncated: {size} bytes, sections end at {end}");
        let (toks, keys) = read_toks_keys(&mut r, &h)?;
        Ok(Scanned::Ours(FoundLine {
            disk: QwenDiskRef { path: path.to_path_buf(), bytes: size },
            toks,
            keys,
            snaps: h.snaps,
            mtp_slots: h.mtp_slots,
        }))
    }

    /// Estimate on-disk bytes for a line (used for `make_room` before streaming begins).
    pub fn estimate_bytes(&self, max_pos: usize, n_snaps: usize, mtp_slots: usize) -> u64 {
        let meta = align_up((max_pos as u64) * 8);
        let states = (n_snaps as u64) * align_up(self.dims.state_bytes as u64);
        let kv = align_up(self.dims.seg_bytes(0, max_pos)) + (n_snaps as u64) * (ALIGN as u64);
        let mtp = if mtp_slots > 0 { align_up((mtp_slots as u64) * (2 * MTP_SLOT_BYTES) as u64) } else { 0 };
        let header_pad = 64 * 1024;
        header_pad + meta + states + kv + mtp
    }

    /// Stream-write a conversation line to a new `.qkc` file atomically.
    /// Returns `Ok(None)` if `busy()` interrupted the write (temp file is cleaned up).
    pub fn write_line_streaming(
        &self,
        meta: &LineMeta<'_>,
        busy: &dyn Fn() -> bool,
        mut write_state: impl FnMut(usize, &mut SectionSink<'_, '_>) -> Result<bool>,
        mut write_kv_seg: impl FnMut(usize, usize, usize, &mut SectionSink<'_, '_>) -> Result<bool>,
        mut write_mtp: impl FnMut(&mut SectionSink<'_, '_>) -> Result<bool>,
    ) -> Result<Option<QwenDiskRef>> {
        let max_pos = meta.toks.len();
        ensure!(meta.keys.len() == max_pos, "keys len {} != toks len {max_pos}", meta.keys.len());
        ensure!(!meta.snaps.is_empty(), "cannot write empty snapshot line");
        ensure!(meta.snaps.last().unwrap().pos == max_pos, "last snapshot pos != max_pos");

        let mut h = QwenHeader {
            fingerprint: self.fingerprint.clone(),
            max_pos,
            kv_int8: self.dims.kv_int8,
            n_layers: self.dims.n_layers,
            state_bytes: self.dims.state_bytes,
            kv_row_bytes: self.dims.kv_row_bytes.clone(),
            kblk_layers: self.dims.kblk_layers,
            mtp_window: self.dims.mtp_window,
            mtp_slots: meta.mtp_slots,
            snaps: meta.snaps.to_vec(),
            sections: vec![],
        };

        // Pre-compute exact section lengths before settling header offsets.
        let mut sec_lens: Vec<u64> = Vec::with_capacity(1 + 2 * h.snaps.len() + usize::from(h.mtp_slots > 0));
        sec_lens.push((max_pos as u64) * 8);
        for _ in &h.snaps {
            sec_lens.push(self.dims.state_bytes as u64);
        }
        let mut p0 = 0usize;
        for s in &h.snaps {
            sec_lens.push(self.dims.seg_bytes(p0, s.pos));
            p0 = s.pos;
        }
        if h.mtp_slots > 0 {
            sec_lens.push((h.mtp_slots as u64) * (2 * MTP_SLOT_BYTES) as u64);
        }

        // Settle aligned header area size `data`; fixed-width 16-char sums guarantee JSON length is invariant.
        let mut data = ALIGN as u64;
        let placeholder_js = loop {
            let mut off = data;
            h.sections = sec_lens
                .iter()
                .map(|&len| {
                    let o = off;
                    off = align_up(off + len);
                    Section { off: o, len, sum: PLACEHOLDER_SUM.to_string() }
                })
                .collect();
            let js = serde_json::to_vec(&h)?;
            let need = align_up((PREFIX + js.len()) as u64);
            if need <= data {
                break js;
            }
            data = need;
        };
        expected_sections(&h, &self.dims).context("refusing to write inconsistent Qwen cache line")?;
        let total = h.sections.last().map_or(data, |s| align_up(s.off + s.len));

        let keys_hash = sum64(bytes(meta.keys));
        let now_ns = SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).map_or(0, |d| d.as_nanos() as u64);
        let name = format!("{now_ns:016x}-{keys_hash:016x}");
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp = self.dir.join(format!("{name}.{EXT}.tmp.{}.{seq}", std::process::id()));
        let path = self.dir.join(format!("{name}.{EXT}"));

        let mut w = Writer::open(&tmp, busy).with_context(|| format!("opening {}", tmp.display()))?;
        let res: Result<bool> = (|| {
            // Write placeholder header area so sequential data starts at `data`.
            let pre_zero = [0u8; PREFIX];
            if !w.put(&pre_zero)? || !w.put(&placeholder_js)? || !w.pad()? {
                return Ok(false);
            }
            let mut sums = Vec::with_capacity(sec_lens.len());

            // Section 0: toks + keys
            {
                let mut sink = SectionSink { w: &mut w, sum: Sum64::new(), written: 0, expected: sec_lens[0] };
                if !sink.write(bytes(meta.toks))? || !sink.write(bytes(meta.keys))? {
                    return Ok(false);
                }
                let Some(s) = sink.finish("section 0 (toks/keys)")? else { return Ok(false) };
                sums.push(s);
            }

            // Sections 1..1+N: recurrent states
            let n_snaps = h.snaps.len();
            for i in 0..n_snaps {
                let mut sink = SectionSink { w: &mut w, sum: Sum64::new(), written: 0, expected: sec_lens[1 + i] };
                if !write_state(i, &mut sink)? {
                    return Ok(false);
                }
                let Some(s) = sink.finish("state section")? else { return Ok(false) };
                sums.push(s);
            }

            // Sections 1+N..1+2N: KV segments
            let mut seg_start = 0usize;
            for i in 0..n_snaps {
                let seg_end = h.snaps[i].pos;
                let mut sink = SectionSink { w: &mut w, sum: Sum64::new(), written: 0, expected: sec_lens[1 + n_snaps + i] };
                if !write_kv_seg(i, seg_start, seg_end, &mut sink)? {
                    return Ok(false);
                }
                let Some(s) = sink.finish("kv segment")? else { return Ok(false) };
                sums.push(s);
                seg_start = seg_end;
            }

            // Optional MTP section
            if h.mtp_slots > 0 {
                let idx = 1 + 2 * n_snaps;
                let mut sink = SectionSink { w: &mut w, sum: Sum64::new(), written: 0, expected: sec_lens[idx] };
                if !write_mtp(&mut sink)? {
                    return Ok(false);
                }
                let Some(s) = sink.finish("mtp section")? else { return Ok(false) };
                sums.push(s);
            }

            if !w.flush_aligned()? {
                return Ok(false);
            }

            // Finalize header with exact section sums and overwrite offset 0 with an ALIGN-aligned buffer.
            for (sec, &sum) in h.sections.iter_mut().zip(&sums) {
                sec.sum = format!("{sum:016x}");
            }
            let final_js = serde_json::to_vec(&h)?;
            ensure!(
                final_js.len() == placeholder_js.len(),
                "finalized header length changed ({} != {})",
                final_js.len(),
                placeholder_js.len()
            );
            let mut pre = [0u8; PREFIX];
            pre[..8].copy_from_slice(MAGIC);
            pre[8..12].copy_from_slice(&(final_js.len() as u32).to_le_bytes());
            pre[12..16].copy_from_slice(&FORMAT.to_le_bytes());
            pre[16..24].copy_from_slice(&sum64(&final_js).to_le_bytes());

            let mut hdr_buf = Aligned::new(data as usize);
            hdr_buf[..PREFIX].copy_from_slice(&pre);
            hdr_buf[PREFIX..PREFIX + final_js.len()].copy_from_slice(&final_js);
            w.pwrite_aligned(0, &hdr_buf)?;

            Ok(w.finish()?)
        })();

        match res {
            Ok(true) => {}
            Ok(false) => {
                let _ = fs::remove_file(&tmp);
                return Ok(None);
            }
            Err(e) => {
                let _ = fs::remove_file(&tmp);
                return Err(e).with_context(|| format!("writing {}", tmp.display()));
            }
        }
        atomic_rename(&tmp, &path, &self.dir)?;
        Ok(Some(QwenDiskRef { path, bytes: total }))
    }

    /// Stream-read snapshot `snap_idx` of a `.qkc` file, verifying checksums on header, metadata, state,
    /// KV segments `[0..=snap_idx]`, and optional MTP window.
    pub fn read_line_streaming(
        &self,
        disk: &QwenDiskRef,
        snap_idx: usize,
        mut read_state: impl FnMut(&mut SectionSource<'_>) -> Result<()>,
        mut read_kv_seg: impl FnMut(usize, usize, usize, &mut SectionSource<'_>) -> Result<()>,
        mut read_mtp: impl FnMut(usize, &mut SectionSource<'_>) -> Result<()>,
    ) -> Result<(QwenHeader, Vec<u32>, Vec<u32>)> {
        let mut r = Reader::open(&disk.path, BUF)?;
        let h = read_header(&mut r)?;
        ensure!(h.fingerprint == self.fingerprint, "fingerprint changed");
        expected_sections(&h, &self.dims)?;
        let size = r.file_len()?;
        let end = h.sections.last().map_or(0, |s| s.off + s.len);
        ensure!(size >= end, "truncated: {size} bytes, sections end at {end}");
        ensure!(snap_idx < h.snaps.len(), "snap_idx {snap_idx} out of range ({})", h.snaps.len());

        let (toks, keys) = read_toks_keys(&mut r, &h)?;

        // State section for `snap_idx`
        {
            let sec = &h.sections[1 + snap_idx];
            r.seek(sec.off);
            let mut src = SectionSource { r: &mut r, sum: Sum64::new(), rem: sec.len, expected_sum: parse_sum(&sec.sum)? };
            read_state(&mut src)?;
            src.finish("state section")?;
        }

        // KV segments 0..=snap_idx
        let n_snaps = h.snaps.len();
        let mut seg_start = 0usize;
        for i in 0..=snap_idx {
            let seg_end = h.snaps[i].pos;
            let sec = &h.sections[1 + n_snaps + i];
            r.seek(sec.off);
            let mut src = SectionSource { r: &mut r, sum: Sum64::new(), rem: sec.len, expected_sum: parse_sum(&sec.sum)? };
            read_kv_seg(i, seg_start, seg_end, &mut src)?;
            src.finish(&format!("kv segment {i}"))?;
            seg_start = seg_end;
        }

        // Optional MTP window
        if h.mtp_slots > 0 {
            let sec = &h.sections[1 + 2 * n_snaps];
            r.seek(sec.off);
            let mut src = SectionSource { r: &mut r, sum: Sum64::new(), rem: sec.len, expected_sum: parse_sum(&sec.sum)? };
            read_mtp(h.mtp_slots, &mut src)?;
            src.finish("mtp section")?;
        }

        Ok((h, toks, keys))
    }

    pub fn remove(&self, f: &QwenDiskRef) {
        if let Err(e) = fs::remove_file(&f.path) {
            tracing::warn!(file = %f.path.display(), "qwen conversation cache file not deleted: {e}");
        }
    }

    pub fn touch(&self, f: &QwenDiskRef) {
        if let Ok(h) = fs::OpenOptions::new().write(true).open(&f.path) {
            let _ = h.set_modified(SystemTime::now());
        }
    }

    pub fn foreign_bytes(&self) -> u64 {
        self.foreign.iter().map(|f| f.1).sum()
    }

    fn evict_foreign(&mut self) -> bool {
        if self.foreign.is_empty() {
            return false;
        }
        let (p, _, _) = self.foreign.remove(0);
        tracing::info!(file = %p.display(), "qwen conversation cache: evicted a file of another fingerprint");
        let _ = fs::remove_file(p);
        true
    }

    pub fn free_bytes(&self) -> Option<u64> {
        fs_bytes(&self.dir).map(|(f, _)| f)
    }

    /// Bring `.qkc` usage within `budget` with room for `need` additional bytes, evicting foreign `.qkc` files first,
    /// then the oldest (LRU) lines in `lines`. Never touches non-`.qkc` files.
    pub fn make_room(&mut self, lines: &mut Vec<FoundLine>, need: u64) -> bool {
        loop {
            let used: u64 = lines.iter().map(|l| l.disk.bytes).sum::<u64>() + self.foreign_bytes();
            let low = self.free_bytes().is_some_and(|f| f < need + self.min_free);
            if used + need <= self.budget && !low {
                return true;
            }
            if self.evict_foreign() {
                continue;
            }
            if lines.is_empty() {
                return false;
            }
            let old = lines.remove(0);
            tracing::info!(tokens = old.toks.len(), mb = old.disk.bytes / 1_000_000, "qwen conversation cache: evicted from disk");
            self.remove(&old.disk);
        }
    }
}

/// Silence unused import lint when `kvdisk` is only referenced via its re-exports.
#[allow(dead_code)]
fn _use_kvdisk() {
    let _ = kvdisk::FORMAT;
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("luma-qwen-kvdisk-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        fs::create_dir_all(&d).unwrap();
        d
    }

    fn test_dims(mtp_window: usize) -> QwenDims {
        QwenDims {
            ctx: 65536,
            n_layers: 48,
            kv_int8: true,
            state_bytes: 4096 + 137,
            // 3 synthetic KV ranges (e.g. kc, vc, scales)
            kv_row_bytes: vec![16, 16, 8],
            kblk_layers: 2,
            mtp_window,
        }
    }

    fn synth_bytes(seed: u64, len: usize) -> Vec<u8> {
        let mut rng = crate::server::sample::Rng::new(seed);
        (0..len).map(|_| rng.next_u64() as u8).collect()
    }

    struct MockLine {
        toks: Vec<u32>,
        keys: Vec<u32>,
        snaps: Vec<SnapMeta>,
        states: Vec<Vec<u8>>,
        /// Per-segment KV bytes in range-major order
        kv_segs: Vec<Vec<u8>>,
        mtp_slots: usize,
        mtp: Vec<u8>,
    }

    fn build_line(dims: &QwenDims, snaps: Vec<SnapMeta>, mtp_slots: usize, seed: u64) -> MockLine {
        let max_pos = snaps.last().unwrap().pos;
        let toks: Vec<u32> = (0..max_pos as u32).map(|i| i.wrapping_mul(1103515245) % 248_320).collect();
        let keys: Vec<u32> = toks.iter().enumerate().map(|(i, &t)| if i % 17 == 0 { t ^ 0x8000_0000 } else { t }).collect();
        let states: Vec<Vec<u8>> = snaps.iter().enumerate().map(|(i, _)| synth_bytes(seed + 10 + i as u64, dims.state_bytes)).collect();
        let mut kv_segs = vec![];
        let mut p0 = 0;
        for (i, s) in snaps.iter().enumerate() {
            kv_segs.push(synth_bytes(seed + 100 + i as u64, dims.seg_bytes(p0, s.pos) as usize));
            p0 = s.pos;
        }
        let mtp = synth_bytes(seed + 999, mtp_slots * 2 * MTP_SLOT_BYTES);
        MockLine { toks, keys, snaps, states, kv_segs, mtp_slots, mtp }
    }

    fn write_mock(disk: &QwenKvDisk, line: &MockLine, busy: &dyn Fn() -> bool) -> Result<Option<QwenDiskRef>> {
        let meta = LineMeta { toks: &line.toks, keys: &line.keys, snaps: &line.snaps, mtp_slots: line.mtp_slots };
        disk.write_line_streaming(
            &meta,
            busy,
            |i, sink| sink.write(&line.states[i]),
            |i, _a, _b, sink| sink.write(&line.kv_segs[i]),
            |sink| sink.write(&line.mtp),
        )
    }

    fn read_mock(disk: &QwenKvDisk, f: &QwenDiskRef, snap_idx: usize) -> Result<(QwenHeader, Vec<u32>, Vec<u32>, Vec<u8>, Vec<Vec<u8>>, Vec<u8>)> {
        let mut state = vec![];
        let mut kv_segs = vec![];
        let mut mtp = vec![];
        let (h, toks, keys) = disk.read_line_streaming(
            f,
            snap_idx,
            |src| {
                state = vec![0u8; src.remaining() as usize];
                src.read_exact(&mut state)
            },
            |_i, _a, _b, src| {
                let mut seg = vec![0u8; src.remaining() as usize];
                src.read_exact(&mut seg)?;
                kv_segs.push(seg);
                Ok(())
            },
            |_slots, src| {
                mtp = vec![0u8; src.remaining() as usize];
                src.read_exact(&mut mtp)
            },
        )?;
        Ok((h, toks, keys, state, kv_segs, mtp))
    }

    /// Roundtrip single Boundary, multi-snapshot Head+Mid+Boundary with cuts, standalone Head,
    /// partial-prefix restore (pos_m < max_pos), and both short-trim (< window) and wrapped (>= window) MTP rings.
    #[test]
    fn roundtrip_lines_partial_prefix_and_mtp_modes() {
        let dir = scratch("rt");
        let dims = test_dims(64);
        let (disk, found) = QwenKvDisk::open(&dir, 1 << 30, "fp-qwen".into(), dims.clone()).unwrap();
        assert!(found.is_empty());

        // 1. Single Boundary with trimmed MTP (pos=20 < window=64)
        let single = build_line(
            &dims,
            vec![SnapMeta { pos: 20, kind: KIND_BOUNDARY, used: 1, cuts: Some(vec![0]) }],
            20,
            1,
        );
        let f1 = write_mock(&disk, &single, &|| false).unwrap().expect("written");
        assert_eq!(f1.bytes % ALIGN as u64, 0);
        assert_eq!(fs::metadata(&f1.path).unwrap().len(), f1.bytes);
        let (h, toks, keys, st, kvs, mtp) = read_mock(&disk, &f1, 0).unwrap();
        assert_eq!((h.max_pos, h.mtp_slots), (20, 20));
        assert_eq!((&toks, &keys, &st, &kvs, &mtp), (&single.toks, &single.keys, &single.states[0], &single.kv_segs, &single.mtp));

        // 2. Multi-snapshot line (Head + Mid with cuts + Boundary) with wrapped MTP (pos=120 > window=64 -> mtp_slots=64)
        let multi = build_line(
            &dims,
            vec![
                SnapMeta { pos: 30, kind: KIND_HEAD, used: 2, cuts: Some(vec![0]) },
                SnapMeta { pos: 75, kind: KIND_MID, used: 3, cuts: Some(vec![0, 30]) },
                SnapMeta { pos: 120, kind: KIND_BOUNDARY, used: 4, cuts: Some(vec![0, 30]) },
            ],
            64,
            2,
        );
        let f2 = write_mock(&disk, &multi, &|| false).unwrap().expect("written");
        // Full restore (snap_idx=2)
        let (h2, t2, k2, st2, kvs2, mtp2) = read_mock(&disk, &f2, 2).unwrap();
        assert_eq!((h2.max_pos, h2.mtp_slots), (120, 64));
        assert_eq!(h2.snaps, multi.snaps);
        assert_eq!((&t2, &k2, &st2, &kvs2, &mtp2), (&multi.toks, &multi.keys, &multi.states[2], &multi.kv_segs, &multi.mtp));

        // Partial-prefix restore (Mid snapshot at snap_idx=1, pos=75 < max_pos=120)
        let (_, _, _, st_mid, kvs_mid, mtp_mid) = read_mock(&disk, &f2, 1).unwrap();
        assert_eq!(st_mid, multi.states[1]);
        assert_eq!(kvs_mid.len(), 2, "only segments 0 and 1 read for partial prefix");
        assert_eq!(kvs_mid, multi.kv_segs[..2]);
        assert_eq!(mtp_mid, multi.mtp);

        // 3. Standalone Head snapshot without MTP
        let dims_no_mtp = test_dims(0);
        let (disk_nm, _) = QwenKvDisk::open(&dir, 1 << 30, "fp-nomtp".into(), dims_no_mtp.clone()).unwrap();
        let head = build_line(&dims_no_mtp, vec![SnapMeta { pos: 40, kind: KIND_HEAD, used: 5, cuts: Some(vec![0]) }], 0, 3);
        let f3 = write_mock(&disk_nm, &head, &|| false).unwrap().expect("written");
        let (h3, t3, k3, st3, kvs3, mtp3) = read_mock(&disk_nm, &f3, 0).unwrap();
        assert_eq!((h3.max_pos, h3.mtp_slots, mtp3.len()), (40, 0, 0));
        assert_eq!((&t3, &k3, &st3, &kvs3), (&head.toks, &head.keys, &head.states[0], &head.kv_segs));

        // Rescan recovers our 2 files for "fp-qwen" and leaves "fp-nomtp" as foreign
        let (d_scan, lines) = QwenKvDisk::open(&dir, 1 << 30, "fp-qwen".into(), dims).unwrap();
        assert_eq!(lines.len(), 2);
        assert_eq!(d_scan.foreign_bytes(), f3.bytes);

        let _ = fs::remove_dir_all(&dir);
    }

    /// Cooperative interruption via `busy()` aborts cleanly and unlinks the `.qkc.tmp.*` file.
    #[test]
    fn busy_interrupt_cleans_temp_file() {
        let dir = scratch("busy");
        let dims = test_dims(32);
        let (disk, _) = QwenKvDisk::open(&dir, 1 << 30, "fp".into(), dims.clone()).unwrap();
        let line = build_line(&dims, vec![SnapMeta { pos: 25, kind: KIND_BOUNDARY, used: 1, cuts: None }], 25, 7);
        assert!(write_mock(&disk, &line, &|| true).unwrap().is_none());
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 0, "interrupted write left temp file behind");
        let _ = fs::remove_dir_all(&dir);
    }

    /// Fingerprint mismatch is ignored/foreign; flipped bytes in header, metadata, state, KV, or MTP fail checksum.
    #[test]
    fn fingerprint_mismatch_and_corruption_rejected() {
        let dir = scratch("corrupt");
        let dims = test_dims(32);
        let (disk, _) = QwenKvDisk::open(&dir, 1 << 30, "fp-a".into(), dims.clone()).unwrap();
        let line = build_line(
            &dims,
            vec![
                SnapMeta { pos: 16, kind: KIND_HEAD, used: 1, cuts: Some(vec![0]) },
                SnapMeta { pos: 32, kind: KIND_BOUNDARY, used: 2, cuts: Some(vec![0]) },
            ],
            32,
            11,
        );
        let f = write_mock(&disk, &line, &|| false).unwrap().unwrap();
        let good = fs::read(&f.path).unwrap();

        // Fingerprint mismatch -> foreign on scan, error on read
        let (disk_b, found_b) = QwenKvDisk::open(&dir, 1 << 30, "fp-b".into(), dims.clone()).unwrap();
        assert!(found_b.is_empty());
        assert_eq!(disk_b.foreign_bytes(), f.bytes);
        assert!(read_mock(&disk_b, &f, 1).is_err());

        // Corrupt every section one by one and confirm read catches it
        let mut r = Reader::open(&f.path, 1 << 20).unwrap();
        let h = read_header(&mut r).unwrap();
        drop(r);
        for (i, sec) in h.sections.iter().enumerate() {
            let mut bad = good.clone();
            bad[(sec.off + sec.len / 2) as usize] ^= 0x40;
            fs::write(&f.path, &bad).unwrap();
            // Section 1 is snap 0 state, Section 2 is snap 1 state
            let idx = if i == 1 { 0 } else { 1 };
            assert!(read_mock(&disk, &f, idx).is_err(), "section {i} corruption not caught");
        }

        // Corrupt header and metadata -> startup scan rejects and deletes the corrupt `.qkc`
        for at in [20usize, PREFIX + 4, h.sections[0].off as usize + 2] {
            let mut bad = good.clone();
            bad[at] ^= 0x01;
            fs::write(&f.path, &bad).unwrap();
            let (_, found) = QwenKvDisk::open(&dir, 1 << 30, "fp-a".into(), dims.clone()).unwrap();
            assert!(found.is_empty(), "damage at {at} not caught on scan");
            assert!(!f.path.exists(), "corrupt file not deleted on scan");
            fs::write(&f.path, &good).unwrap();
        }
        let _ = fs::remove_dir_all(&dir);
    }

    /// DeepSeek `.kvc` and `.tmp` files in the same directory are never touched by Qwen scan or eviction,
    /// while stale `.qkc.tmp.*` files are cleaned up on startup and oldest `.qkc` files are evicted by budget.
    #[test]
    fn coexistence_with_deepseek_kvc_and_lru_budget_eviction() {
        let dir = scratch("coexist");
        let dims = test_dims(16);

        // Seed DeepSeek files and a stale Qwen temp file
        let ds_kvc = dir.join("00000001-deadbeef.kvc");
        let ds_tmp = dir.join("00000002-cafebabe.tmp");
        let stale_qkc_tmp = dir.join("00000003-12345678.qkc.tmp.99999.0");
        fs::write(&ds_kvc, b"DS41KVC1-deepseek-untouched").unwrap();
        fs::write(&ds_tmp, b"deepseek-in-flight").unwrap();
        fs::write(&stale_qkc_tmp, b"stale-qwen-temp").unwrap();

        let (mut disk, found) = QwenKvDisk::open(&dir, 1 << 30, "fp-q".into(), dims.clone()).unwrap();
        assert!(found.is_empty());
        assert!(ds_kvc.exists(), "DeepSeek .kvc must not be touched");
        assert!(ds_tmp.exists(), "DeepSeek .tmp must not be touched");
        assert!(!stale_qkc_tmp.exists(), "stale .qkc.tmp.* must be cleaned up");

        // Write 3 Qwen lines with distinct mtimes
        let mut lines = vec![];
        for (i, pos) in [12usize, 14, 16].into_iter().enumerate() {
            let l = build_line(&dims, vec![SnapMeta { pos, kind: KIND_BOUNDARY, used: i as u64 + 1, cuts: None }], pos, 20 + i as u64);
            let f = write_mock(&disk, &l, &|| false).unwrap().unwrap();
            // Space out mtimes so LRU order is deterministic
            let t = SystemTime::UNIX_EPOCH + Duration::from_secs(1_700_000_000 + i as u64 * 10);
            fs::File::options().write(true).open(&f.path).unwrap().set_modified(t).unwrap();
            lines.push(FoundLine { disk: f, toks: l.toks, keys: l.keys, snaps: l.snaps, mtp_slots: l.mtp_slots });
        }

        // Re-open and check oldest-first order
        let (mut disk2, mut scanned) = QwenKvDisk::open(&dir, 1 << 30, "fp-q".into(), dims).unwrap();
        assert_eq!(scanned.iter().map(|l| l.toks.len()).collect::<Vec<_>>(), vec![12, 14, 16]);

        // Set budget to hold only 2 of the 3 files (ignore fs free space)
        let each = scanned[0].disk.bytes;
        disk2.budget = each * 2 + each / 2;
        disk2.min_free = 0;
        assert!(disk2.make_room(&mut scanned, 0));
        assert_eq!(scanned.iter().map(|l| l.toks.len()).collect::<Vec<_>>(), vec![14, 16], "oldest LRU .qkc evicted");
        assert!(!lines[0].disk.path.exists());
        assert!(lines[1].disk.path.exists() && lines[2].disk.path.exists());

        // DeepSeek files STILL untouched even when Qwen evicts everything to satisfy a huge need
        disk2.budget = 100;
        assert!(!disk2.make_room(&mut scanned, 200));
        assert!(scanned.is_empty());
        assert!(ds_kvc.exists(), "DeepSeek .kvc must survive Qwen eviction");
        assert!(ds_tmp.exists(), "DeepSeek .tmp must survive Qwen eviction");
        disk.min_free = 0;
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn fingerprint_tracks_qwen_inputs_and_dims() {
        let dir = scratch("fp");
        let gguf = dir.join("qwen.gguf");
        let prof = dir.join("expert-profile.bin");
        let mmproj = dir.join("mmproj.gguf");
        let tpl = dir.join("chat.jinja");
        let mtp_dir = dir.join("mtp");
        let mtp_vocab = dir.join("draft_vocab.bin");
        fs::create_dir_all(&mtp_dir).unwrap();
        fs::write(&gguf, b"gguf-v1").unwrap();
        fs::write(&prof, b"prof-v1").unwrap();
        fs::write(&mmproj, b"mm-v1").unwrap();
        fs::write(&tpl, b"tpl-v1").unwrap();
        fs::write(mtp_dir.join("dense.bin"), b"mtp-v1").unwrap();
        fs::write(&mtp_vocab, b"vocab-v1").unwrap();

        let dims = test_dims(32768);
        let inp = FingerprintInputs {
            profile: Some(&prof),
            mmproj: Some(&mmproj),
            chat_template: Some(&tpl),
            mtp: Some((&mtp_dir, Some(&mtp_vocab))),
            ple: None,
        };
        let a = fingerprint(&gguf, &inp, &dims, "RTX 3090 sm_86 cuBLAS 12.8.0").unwrap();
        assert_eq!(a, fingerprint(&gguf, &inp, &dims, "RTX 3090 sm_86 cuBLAS 12.8.0").unwrap());
        assert_ne!(a, fingerprint(&gguf, &inp, &dims, "RTX 5090 sm_120 cuBLAS 12.8.0").unwrap());
        assert_ne!(a, fingerprint(&gguf, &inp, &QwenDims { kv_int8: false, ..dims.clone() }, "RTX 3090 sm_86 cuBLAS 12.8.0").unwrap());

        fs::write(&prof, b"prof-v2").unwrap();
        assert_ne!(a, fingerprint(&gguf, &inp, &dims, "RTX 3090 sm_86 cuBLAS 12.8.0").unwrap());

        let _ = fs::remove_dir_all(&dir);
    }
}
