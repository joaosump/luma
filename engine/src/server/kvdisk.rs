//! The conversation cache's disk tier (`LUMA_KV_DISK_DIR`; unset = off): parked conversations and their
//! checkpoints in one self-describing file each, so they survive restarts and outgrow host RAM. RAM stays the first
//! tier (`LUMA_PARK_GB`, `LUMA_PARK_SLOTS`); `Real::trim` demotes the oldest RAM entries to disk instead of dropping
//! them, `Real::admit` reads a disk entry back before unparking it, and the live conversation's snapshot is written
//! when the engine has been idle `LUMA_KV_IDLE_S` (default 5) seconds and at shutdown. The disk budget is
//! `LUMA_KV_DISK_GB` (default 64), least recently used first (a file's mtime is its last use, so the order survives
//! restarts), and writes keep at least 2% of the file system (at most 16 GB) free.
//!
//! Exactness: a file is used only when its fingerprint equals this process's (`fingerprint`: the version of the states
//! (`STATES`), the arguments and LUMA_* variables that can change one, the GPUs and cuBLAS release, and the model,
//! Engram, tokenizer and other input files), so the bytes restored are ones this process could have parked in RAM.
//! Other files are ignored and evicted first. Cache keys fold an image's 64-bit content hash into 28 bits per position (`vision::cache_key`),
//! as the RAM tier does: two different images collide with probability 2^-28 per pair, now also across restarts.
//!
//! File format v1, little-endian, every section 4096-aligned (O_DIRECT):
//! ```text
//! "DS41KVC1" | u32 header bytes | u32 FORMAT | u64 sum64(header) | header JSON (`Header`) | pad
//! | keys u32[pos] | rings | states | comp[l] for each layer | idx[l] for each layer | engram i64[] | logits f32[]
//! | per checkpoint: rings | states | logits
//! ```
//! Each section has its length and `sum64` in the header; lengths are checked against the counters and the model's
//! dimensions (`Dims`) before anything is read, sums as it is read. Files are written to `<name>.tmp`, fsynced and
//! renamed; I/O bypasses the page cache (O_DIRECT through an aligned bounce buffer, else `POSIX_FADV_DONTNEED`), so
//! the cache does not evict the mmapped GGUF experts and Engram rows decode reads from the same drive.

use std::fs::{self, File};
use std::io::{self, Write};
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};

use super::prefix::{Grid, Point, View};

pub const MAGIC: &[u8; 8] = b"DS41KVC1";
/// Bumped whenever the file layout or the meaning of a parked state's bytes changes.
pub const FORMAT: u32 = 1;
/// Raise it in any change after which the same tokens and settings give a state another value: a kernel that rounds
/// differently, a quantization, a default. It stands for the build in `fingerprint`, so a build that computes the same
/// states reads the files of the one before.
const STATES: u32 = 1;
pub(crate) const ALIGN: usize = 4096;
/// the bounce buffer: I/O in 8 MiB pieces (a multiple of ALIGN)
pub(crate) const BUF: usize = 8 << 20;
pub(crate) const PREFIX: usize = 24;
const EXT: &str = "kvc";

/// The model's state dimensions a file is checked against.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Dims {
    /// window ring bytes per layer
    pub ring_bytes: usize,
    /// compressor state bytes per layer
    pub state_bytes: usize,
    /// per layer: bytes per compressed KV row (0: no compressed cache)
    pub comp_row: Vec<usize>,
    /// per layer: bytes per index-key row, codes and units (0: no index keys)
    pub idx_row: Vec<usize>,
    /// next-token logits stored with a state: none or `vocab` floats
    pub vocab: usize,
    /// the server's context (`--ctx`): longer entries are not loaded
    pub ctx: usize,
}

impl Dims {
    fn layers(&self) -> usize {
        self.comp_row.len()
    }
}

/// A parked conversation's state, borrowed for writing (`gpumodel::Parked::disk`).
pub struct ConvRef<'a> {
    pub pos: usize,
    pub rings: &'a [u8],
    pub states: &'a [u8],
    pub counters: &'a [(usize, usize)],
    pub engram: &'a [i64],
    pub comp: &'a [Vec<u8>],
    pub idx: &'a [Vec<u8>],
    pub logits: &'a [f32],
    /// the state's identity (`gpumodel::Parked::id`)
    pub id: u64,
}

/// A checkpoint's own state, borrowed for writing (`gpumodel::Mark::disk`); its rows are the conversation's.
pub struct MarkRef<'a> {
    pub pos: usize,
    pub rings: &'a [u8],
    pub states: &'a [u8],
    pub counters: &'a [(usize, usize)],
    pub engram_len: usize,
    pub logits: &'a [f32],
    pub id: u64,
    /// a mid-prompt checkpoint's grid
    pub grid: Option<Grid>,
}

/// A conversation read back (`gpumodel::Parked::from_disk`).
#[derive(Debug, PartialEq)]
pub struct ConvData {
    pub pos: usize,
    pub rings: Vec<u8>,
    pub states: Vec<u8>,
    pub counters: Vec<(usize, usize)>,
    pub engram: Vec<i64>,
    pub comp: Vec<Vec<u8>>,
    pub idx: Vec<Vec<u8>>,
    pub logits: Vec<f32>,
    pub id: u64,
}

/// A checkpoint read back (`gpumodel::Mark::from_disk`).
#[derive(Debug, PartialEq)]
pub struct MarkData {
    pub pos: usize,
    pub rings: Vec<u8>,
    pub states: Vec<u8>,
    pub counters: Vec<(usize, usize)>,
    pub engram_len: usize,
    pub logits: Vec<f32>,
    pub id: u64,
    pub grid: Option<Grid>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MarkHeader {
    pub pos: usize,
    pub counters: Vec<(usize, usize)>,
    pub engram_len: usize,
    /// logits floats stored (0 or vocab)
    pub logits: usize,
    #[serde(default)]
    pub id: u64,
    #[serde(default)]
    pub grid: Option<Grid>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Header {
    pub fingerprint: String,
    /// the state's position: the conversation's tokens (keys) up to it
    pub pos: usize,
    pub counters: Vec<(usize, usize)>,
    pub engram_len: usize,
    pub logits: usize,
    #[serde(default)]
    pub id: u64,
    pub marks: Vec<MarkHeader>,
    /// per section, in file order: (offset, bytes, sum64)
    pub sections: Vec<(u64, u64, u64)>,
}

/// A file of the tier.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiskRef {
    pub path: PathBuf,
    /// on disk, padding included
    pub bytes: u64,
}

const SUM_P1: u64 = 0x9E37_79B1_85EB_CA87;
const SUM_P2: u64 = 0xC2B2_AE3D_27D4_EB4F;
const SUM_P3: u64 = 0x1656_67B1_9E37_79F9;

#[inline]
fn sum64_lane(a: u64, w: u64) -> u64 {
    (a ^ w.wrapping_mul(SUM_P2)).rotate_left(31).wrapping_mul(SUM_P1)
}

/// Streaming 64-bit checksum identical to `sum64(&whole)` for any chunking.
pub(crate) struct Sum64 {
    acc: [u64; 4],
    tail: [u8; 32],
    tail_len: usize,
    total: u64,
}

impl Sum64 {
    pub(crate) fn new() -> Self {
        Self {
            acc: [SUM_P1.wrapping_add(SUM_P2), SUM_P2, 0, SUM_P1.wrapping_neg()],
            tail: [0; 32],
            tail_len: 0,
            total: 0,
        }
    }

    #[inline]
    fn block(&mut self, blk: &[u8; 32]) {
        for (i, a) in self.acc.iter_mut().enumerate() {
            *a = sum64_lane(*a, u64::from_le_bytes(blk[i * 8..i * 8 + 8].try_into().unwrap()));
        }
    }

    pub(crate) fn update(&mut self, mut b: &[u8]) {
        self.total = self.total.wrapping_add(b.len() as u64);
        if self.tail_len > 0 {
            let need = 32 - self.tail_len;
            if b.len() < need {
                self.tail[self.tail_len..self.tail_len + b.len()].copy_from_slice(b);
                self.tail_len += b.len();
                return;
            }
            self.tail[self.tail_len..32].copy_from_slice(&b[..need]);
            let blk = self.tail;
            self.block(&blk);
            self.tail_len = 0;
            b = &b[need..];
        }
        let mut blocks = b.chunks_exact(32);
        for blk in &mut blocks {
            let arr: &[u8; 32] = blk.try_into().unwrap();
            self.block(arr);
        }
        let rem = blocks.remainder();
        if !rem.is_empty() {
            self.tail[..rem.len()].copy_from_slice(rem);
            self.tail_len = rem.len();
        }
    }

    pub(crate) fn finish(mut self) -> u64 {
        let rest = &self.tail[..self.tail_len];
        let mut words = rest.chunks_exact(8);
        for w in &mut words {
            self.acc[0] = sum64_lane(self.acc[0], u64::from_le_bytes(w.try_into().unwrap()));
        }
        for &x in words.remainder() {
            self.acc[1] = sum64_lane(self.acc[1], x as u64 ^ SUM_P3);
        }
        let mut h = self.total.wrapping_mul(SUM_P3);
        for a in self.acc {
            h = (h ^ sum64_lane(0, a)).rotate_left(27).wrapping_mul(SUM_P1).wrapping_add(SUM_P3);
        }
        h ^= h >> 33;
        h = h.wrapping_mul(SUM_P2);
        h ^= h >> 29;
        h = h.wrapping_mul(SUM_P3);
        h ^ (h >> 32)
    }
}

/// 64-bit checksum of a section: four independent multiply-rotate lanes over 8-byte words (several GB/s), folded
/// with the length. It catches torn, truncated and zero-filled writes; it is not a cryptographic hash.
pub fn sum64(b: &[u8]) -> u64 {
    let mut s = Sum64::new();
    s.update(b);
    s.finish()
}

/// Plain numbers whose every bit pattern is valid, viewed as bytes (the format is little-endian; so is x86-64).
pub(crate) trait Pod: Copy {}
impl Pod for u8 {}
impl Pod for u32 {}
impl Pod for u64 {}
impl Pod for i64 {}
impl Pod for f32 {}

pub(crate) fn bytes<T: Pod>(v: &[T]) -> &[u8] {
    // SAFETY: T is a plain number type (Pod), so its memory is initialized bytes
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), std::mem::size_of_val(v)) }
}

pub(crate) fn bytes_mut<T: Pod>(v: &mut [T]) -> &mut [u8] {
    // SAFETY: as `bytes`; any byte pattern is a valid T
    unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr().cast::<u8>(), std::mem::size_of_val(v)) }
}

pub(crate) fn align_up(n: u64) -> u64 {
    n.div_ceil(ALIGN as u64) * ALIGN as u64
}

/// The section lengths a header implies, in file order, after checking it against the model.
fn expected(h: &Header, d: &Dims) -> Result<Vec<u64>> {
    let nl = d.layers();
    ensure!(h.pos > 0 && h.pos <= d.ctx, "{} tokens; this server's context is {}", h.pos, d.ctx);
    ensure!(h.counters.len() == nl, "{} layers' counters for {nl} layers", h.counters.len());
    ensure!(h.counters.iter().all(|c| c.0 <= d.ctx && c.1 <= d.ctx), "counters past the context {}", d.ctx);
    ensure!(h.engram_len <= h.pos, "Engram history {} past the position {}", h.engram_len, h.pos);
    ensure!(h.logits == 0 || h.logits == d.vocab, "{} logits for a vocabulary of {}", h.logits, d.vocab);
    let mut v = vec![h.pos as u64 * 4, (nl * d.ring_bytes) as u64, (nl * d.state_bytes) as u64];
    let rows = |n: usize, r: &usize| n.checked_mul(*r).map(|b| b as u64).context("section length overflows");
    for (c, r) in h.counters.iter().zip(&d.comp_row) {
        v.push(rows(c.0, r)?);
    }
    for (c, r) in h.counters.iter().zip(&d.idx_row) {
        v.push(rows(c.1, r)?);
    }
    v.push(h.engram_len as u64 * 8);
    v.push(h.logits as u64 * 4);
    for m in &h.marks {
        ensure!(m.pos > 0 && m.pos <= h.pos, "checkpoint at {} of {}", m.pos, h.pos);
        ensure!(m.counters.len() == nl && m.counters.iter().zip(&h.counters).all(|(a, b)| a.0 <= b.0 && a.1 <= b.1), "checkpoint counters past the conversation's");
        ensure!(m.engram_len <= h.engram_len, "checkpoint Engram history past the conversation's");
        ensure!(m.logits == 0 || m.logits == d.vocab, "checkpoint with {} logits", m.logits);
        v.extend([(nl * d.ring_bytes) as u64, (nl * d.state_bytes) as u64, m.logits as u64 * 4]);
    }
    ensure!(h.sections.len() == v.len(), "{} sections, expected {}", h.sections.len(), v.len());
    for (i, (&(off, len, _), &want)) in h.sections.iter().zip(&v).enumerate() {
        ensure!(len == want, "section {i}: {len} bytes, expected {want}");
        ensure!(off % ALIGN as u64 == 0 && off.checked_add(len).is_some(), "section {i} unaligned or past 2^64");
        if i > 0 {
            let (po, pl, _) = h.sections[i - 1];
            ensure!(off >= po + pl, "section {i} overlaps the previous one");
        }
    }
    Ok(v)
}

/// A heap buffer aligned for O_DIRECT.
pub(crate) struct Aligned {
    ptr: *mut u8,
    len: usize,
}

impl Aligned {
    pub(crate) fn new(len: usize) -> Self {
        let layout = std::alloc::Layout::from_size_align(len, ALIGN).expect("buffer layout");
        // SAFETY: non-zero size
        let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
        if ptr.is_null() {
            std::alloc::handle_alloc_error(layout);
        }
        Self { ptr, len }
    }
}

impl std::ops::Deref for Aligned {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        // SAFETY: allocated and zero-initialized in `new`
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

impl std::ops::DerefMut for Aligned {
    fn deref_mut(&mut self) -> &mut [u8] {
        // SAFETY: as Deref, uniquely borrowed
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

impl Drop for Aligned {
    fn drop(&mut self) {
        // SAFETY: allocated in `new` with this layout
        unsafe { std::alloc::dealloc(self.ptr, std::alloc::Layout::from_size_align(self.len, ALIGN).unwrap()) }
    }
}

/// Open for O_DIRECT I/O, else plain (a file system without it: tmpfs); whether it is direct.
pub(crate) fn open_direct(path: &Path, write: bool) -> io::Result<(File, bool)> {
    let opts = |direct: bool| {
        let mut o = fs::OpenOptions::new();
        if write {
            o.write(true).create_new(true);
        } else {
            o.read(true);
        }
        if direct {
            o.custom_flags(libc::O_DIRECT);
        }
        o
    };
    match opts(true).open(path) {
        Ok(f) => Ok((f, true)),
        Err(e) if e.raw_os_error() == Some(libc::EINVAL) => Ok((opts(false).open(path)?, false)),
        Err(e) => Err(e),
    }
}

/// Drop a file's cached pages (buffered I/O only; O_DIRECT never cached them).
pub(crate) fn drop_cache(f: &File) {
    use std::os::fd::AsRawFd;
    // SAFETY: a valid descriptor; advice only
    unsafe { libc::posix_fadvise(f.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED) };
}

/// Drop a file's cached pages only for the byte range `[off, off + len)`.
/// A zero length is a no-op (unlike `posix_fadvise(..., 0, 0, ...)`, which drops the entire file).
pub(crate) fn drop_range(f: &File, off: u64, len: u64) {
    if len == 0 {
        return;
    }
    use std::os::fd::AsRawFd;
    // SAFETY: a valid descriptor; advice only
    unsafe { libc::posix_fadvise(f.as_raw_fd(), off as libc::off_t, len as libc::off_t, libc::POSIX_FADV_DONTNEED) };
}

/// Fsync a directory so renames / unlinks inside it are durable.
pub(crate) fn fsync_dir(dir: &Path) {
    if let Ok(d) = File::open(dir) {
        let _ = d.sync_all();
    }
}

/// Atomically publish `tmp` as `path` and fsync `dir`.
pub(crate) fn atomic_rename(tmp: &Path, path: &Path, dir: &Path) -> io::Result<()> {
    fs::rename(tmp, path)?;
    fsync_dir(dir);
    Ok(())
}

/// Sequential writer through the bounce buffer; `busy()` is asked before each piece goes out (false from `put`/`pad`:
/// interrupted, a request came in).
pub(crate) struct Writer<'a> {
    f: File,
    direct: bool,
    buf: Aligned,
    fill: usize,
    done: u64,
    busy: &'a dyn Fn() -> bool,
}

impl<'a> Writer<'a> {
    pub(crate) fn open(path: &Path, busy: &'a dyn Fn() -> bool) -> io::Result<Self> {
        let (f, direct) = open_direct(path, true)?;
        Ok(Self { f, direct, buf: Aligned::new(BUF), fill: 0, done: 0, busy })
    }

    fn flush(&mut self) -> io::Result<bool> {
        if (self.busy)() {
            return Ok(false);
        }
        self.f.write_all(&self.buf[..self.fill])?;
        self.done += self.fill as u64;
        self.fill = 0;
        Ok(true)
    }

    pub(crate) fn put(&mut self, mut d: &[u8]) -> io::Result<bool> {
        while !d.is_empty() {
            let n = (BUF - self.fill).min(d.len());
            self.buf[self.fill..self.fill + n].copy_from_slice(&d[..n]);
            self.fill += n;
            d = &d[n..];
            if self.fill == BUF && !self.flush()? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// zeros up to the next ALIGN boundary
    pub(crate) fn pad(&mut self) -> io::Result<bool> {
        let at = self.done + self.fill as u64;
        let n = (align_up(at) - at) as usize;
        self.put(&[0u8; ALIGN][..n])
    }

    /// Pad to ALIGN and flush all buffered bytes to disk (required before `pwrite_aligned`).
    pub(crate) fn flush_aligned(&mut self) -> io::Result<bool> {
        if !self.pad()? {
            return Ok(false);
        }
        if self.fill > 0 && !self.flush()? {
            return Ok(false);
        }
        Ok(true)
    }

    /// Overwrite an ALIGN-aligned range using an ALIGN-aligned buffer (`O_DIRECT`-safe), retrying on `EINTR`.
    pub(crate) fn pwrite_aligned(&self, offset: u64, data: &Aligned) -> io::Result<()> {
        debug_assert_eq!(offset % ALIGN as u64, 0);
        debug_assert_eq!(data.len() % ALIGN, 0);
        let mut off = 0usize;
        while off < data.len() {
            let n = match self.f.write_at(&data[off..], offset + off as u64) {
                Ok(0) => return Err(io::ErrorKind::WriteZero.into()),
                Ok(n) => n,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e),
            };
            off += n;
        }
        Ok(())
    }

    pub(crate) fn finish(mut self) -> io::Result<bool> {
        if !self.flush_aligned()? {
            return Ok(false);
        }
        self.f.sync_all()?;
        if !self.direct {
            drop_cache(&self.f);
        }
        Ok(true)
    }
}

/// Sequential reader through the bounce buffer, at any offset.
pub(crate) struct Reader {
    f: File,
    direct: bool,
    buf: Aligned,
    start: u64,
    len: usize,
    at: u64,
}

impl Reader {
    pub(crate) fn open(path: &Path, buf: usize) -> io::Result<Self> {
        let (f, direct) = open_direct(path, false)?;
        Ok(Self { f, direct, buf: Aligned::new(buf), start: 0, len: 0, at: 0 })
    }

    pub(crate) fn seek(&mut self, at: u64) {
        self.at = at;
    }

    pub(crate) fn file_len(&self) -> io::Result<u64> {
        Ok(self.f.metadata()?.len())
    }

    pub(crate) fn read(&mut self, mut dst: &mut [u8]) -> io::Result<()> {
        while !dst.is_empty() {
            if self.at < self.start || self.at >= self.start + self.len as u64 {
                self.start = self.at / ALIGN as u64 * ALIGN as u64;
                self.len = 0;
                // pread until the buffer is full or the file ends (retrying on EINTR)
                while self.len < self.buf.len() {
                    let n = match self.f.read_at(&mut self.buf[self.len..], self.start + self.len as u64) {
                        Ok(n) => n,
                        Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                        Err(e) => return Err(e),
                    };
                    if n == 0 {
                        break;
                    }
                    self.len += n;
                    if n % ALIGN != 0 {
                        break;
                    }
                }
                if self.at >= self.start + self.len as u64 {
                    return Err(io::ErrorKind::UnexpectedEof.into());
                }
            }
            let o = (self.at - self.start) as usize;
            let n = (self.len - o).min(dst.len());
            dst[..n].copy_from_slice(&self.buf[o..o + n]);
            self.at += n as u64;
            dst = &mut dst[n..];
        }
        Ok(())
    }

    /// read section `i` of `h` into `dst` (its exact length) and check its sum
    fn section(&mut self, h: &Header, i: usize, dst: &mut [u8]) -> Result<()> {
        let (off, len, sum) = h.sections[i];
        debug_assert_eq!(len as usize, dst.len());
        self.at = off;
        self.read(dst).with_context(|| format!("section {i} at {off}: truncated"))?;
        ensure!(sum64(dst) == sum, "section {i}: checksum mismatch (a torn or corrupted write)");
        Ok(())
    }

    fn header(&mut self) -> Result<Header> {
        let mut pre = [0u8; PREFIX];
        self.at = 0;
        self.read(&mut pre).context("no header")?;
        ensure!(&pre[..8] == MAGIC, "not a Luma conversation cache file");
        let hlen = u32::from_le_bytes(pre[8..12].try_into().unwrap()) as usize;
        let format = u32::from_le_bytes(pre[12..16].try_into().unwrap());
        ensure!(format == FORMAT, "format {format}, this build reads {FORMAT}");
        ensure!(hlen < 64 << 20, "header of {hlen} bytes");
        let mut js = vec![0u8; hlen];
        self.read(&mut js).context("truncated header")?;
        ensure!(sum64(&js) == u64::from_le_bytes(pre[16..24].try_into().unwrap()), "header checksum mismatch");
        Ok(serde_json::from_slice(&js)?)
    }
}

impl Drop for Reader {
    fn drop(&mut self) {
        if !self.direct {
            drop_cache(&self.f);
        }
    }
}

/// What a startup scan found in a file.
pub enum Scanned {
    /// usable: its tokens and header
    Ours(Vec<u32>, Header),
    /// another fingerprint or format, or longer than --ctx: left alone, evicted first
    Foreign(String),
}

/// A file found at startup that this process can use, oldest use first.
pub struct Found {
    pub disk: DiskRef,
    pub toks: Vec<u32>,
    pub pos: usize,
    pub logits: bool,
    pub id: u64,
    pub marks: Vec<Point>,
}

/// The tier's directory: this process's fingerprint, the budget, and the files it does not use.
pub struct Disk {
    pub dir: PathBuf,
    pub fingerprint: String,
    pub budget: u64,
    pub min_free: u64,
    pub dims: Dims,
    /// files of another fingerprint / format, oldest first: evicted before this process's
    foreign: Vec<(PathBuf, u64, SystemTime)>,
}

pub(crate) fn mtime(m: &fs::Metadata) -> SystemTime {
    m.modified().unwrap_or(SystemTime::UNIX_EPOCH)
}

impl Disk {
    /// Open (create) the directory and scan it: this process's usable files, oldest use first. Leftover `.tmp` files
    /// (a write cut short) and corrupt files are deleted; other fingerprints are kept for the budget to evict.
    pub fn open(dir: &Path, budget: u64, fingerprint: String, dims: Dims) -> Result<(Self, Vec<Found>)> {
        fs::create_dir_all(dir).with_context(|| format!("{}", dir.display()))?;
        let total = fs_bytes(dir).map_or(0, |(_, t)| t);
        let min_free = (total / 50).min(16 << 30);
        let mut d = Self { dir: dir.to_path_buf(), fingerprint, budget, min_free, dims, foreign: vec![] };
        let mut found = vec![];
        // the files not used, by reason: one log line each (a rebuilt binary leaves every earlier file behind)
        let mut unused: std::collections::BTreeMap<String, (usize, u64)> = Default::default();
        for ent in fs::read_dir(dir)? {
            let path = ent?.path();
            let Some(ext) = path.extension().and_then(|e| e.to_str()) else { continue };
            if ext == "tmp" {
                let _ = fs::remove_file(&path);
                continue;
            }
            if ext != EXT {
                continue;
            }
            let Ok(meta) = fs::metadata(&path) else { continue };
            match d.scan(&path, meta.len()) {
                Ok(Scanned::Ours(toks, h)) => found.push((mtime(&meta), Found {
                    disk: DiskRef { path, bytes: meta.len() },
                    toks,
                    pos: h.pos,
                    logits: h.logits > 0,
                    id: h.id,
                    marks: h.marks.iter().map(|m| Point { pos: m.pos, logits: m.logits > 0, id: m.id, grid: m.grid }).collect(),
                })),
                Ok(Scanned::Foreign(why)) => {
                    tracing::debug!(file = %path.display(), why, "conversation cache file not used");
                    let n = unused.entry(why).or_default();
                    (n.0, n.1) = (n.0 + 1, n.1 + meta.len());
                    d.foreign.push((path, meta.len(), mtime(&meta)));
                }
                Err(e) => {
                    tracing::warn!(file = %path.display(), "conversation cache file rejected and deleted: {e:#}");
                    let _ = fs::remove_file(&path);
                }
            }
        }
        found.sort_by_key(|(t, _)| *t);
        d.foreign.sort_by_key(|f| f.2);
        for (why, (files, bytes)) in unused {
            tracing::info!(files, mb = bytes >> 20, why, "conversation cache files not used, kept until the budget needs their room");
        }
        Ok((d, found.into_iter().map(|(_, f)| f).collect()))
    }

    /// Header and tokens of a file, structure checked (lengths against counters and the model; sections inside the
    /// file); the tokens' checksum too. The other sections are checked when the file is read (`read`).
    pub fn scan(&self, path: &Path, size: u64) -> Result<Scanned> {
        let mut r = Reader::open(path, 1 << 20)?;
        let h = match r.header() {
            Ok(h) => h,
            Err(e) if e.to_string().starts_with("format ") => return Ok(Scanned::Foreign(e.to_string())),
            Err(e) => return Err(e),
        };
        if h.fingerprint != self.fingerprint {
            return Ok(Scanned::Foreign("another model, configuration or version of the states (fingerprint)".into()));
        }
        if h.pos > self.dims.ctx {
            return Ok(Scanned::Foreign(format!("{} tokens, longer than --ctx {}", h.pos, self.dims.ctx)));
        }
        expected(&h, &self.dims)?;
        let end = h.sections.last().map_or(0, |&(o, l, _)| o + l);
        ensure!(size >= end, "truncated: {size} bytes, sections end at {end}");
        let mut toks = vec![0u32; h.pos];
        r.section(&h, 0, bytes_mut(&mut toks))?;
        Ok(Scanned::Ours(toks, h))
    }

    /// Write a conversation (`toks`: its cache keys up to `c.pos`) and its checkpoints to a new file. Ok(None): a
    /// request came in (`busy`) and the write was abandoned.
    pub fn write(&self, toks: &[u32], c: &ConvRef, marks: &[MarkRef], busy: &dyn Fn() -> bool) -> Result<Option<DiskRef>> {
        ensure!(toks.len() == c.pos, "{} tokens for a state at {}", toks.len(), c.pos);
        let mut secs: Vec<&[u8]> = vec![bytes(toks), c.rings, c.states];
        secs.extend(c.comp.iter().map(|v| v.as_slice()));
        secs.extend(c.idx.iter().map(|v| v.as_slice()));
        secs.extend([bytes(c.engram), bytes(c.logits)]);
        for m in marks {
            secs.extend([m.rings, m.states, bytes(m.logits)]);
        }
        let mut h = Header {
            fingerprint: self.fingerprint.clone(),
            pos: c.pos,
            counters: c.counters.to_vec(),
            engram_len: c.engram.len(),
            logits: c.logits.len(),
            id: c.id,
            marks: marks.iter().map(|m| MarkHeader { pos: m.pos, counters: m.counters.to_vec(), engram_len: m.engram_len, logits: m.logits.len(), id: m.id, grid: m.grid }).collect(),
            sections: vec![],
        };
        let sums: Vec<u64> = secs.iter().map(|s| sum64(s)).collect();
        // the offsets depend on the header's length, which depends on the offsets: settle it
        let mut data = ALIGN as u64;
        let js = loop {
            let mut off = data;
            h.sections = secs
                .iter()
                .zip(&sums)
                .map(|(s, &sum)| {
                    let o = off;
                    off = align_up(off + s.len() as u64);
                    (o, s.len() as u64, sum)
                })
                .collect();
            let js = serde_json::to_vec(&h)?;
            let need = align_up((PREFIX + js.len()) as u64);
            if need <= data {
                break js;
            }
            data = need;
        };
        expected(&h, &self.dims).context("refusing to write an inconsistent state")?;
        let total = h.sections.last().map_or(data, |&(o, l, _)| align_up(o + l));
        let name = format!("{:016x}-{:016x}", SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).map_or(0, |d| d.as_nanos() as u64), sums[0]);
        let (tmp, path) = (self.dir.join(format!("{name}.tmp")), self.dir.join(format!("{name}.{EXT}")));
        let (f, direct) = open_direct(&tmp, true).with_context(|| format!("{}", tmp.display()))?;
        let mut w = Writer { f, direct, buf: Aligned::new(BUF), fill: 0, done: 0, busy };
        let r = (|| -> io::Result<bool> {
            let mut pre = [0u8; PREFIX];
            pre[..8].copy_from_slice(MAGIC);
            pre[8..12].copy_from_slice(&(js.len() as u32).to_le_bytes());
            pre[12..16].copy_from_slice(&FORMAT.to_le_bytes());
            pre[16..24].copy_from_slice(&sum64(&js).to_le_bytes());
            if !w.put(&pre)? || !w.put(&js)? || !w.pad()? {
                return Ok(false);
            }
            let mut at = data;
            for (s, &(off, _, _)) in secs.iter().zip(&h.sections) {
                debug_assert_eq!(at, off);
                if !w.put(s)? || !w.pad()? {
                    return Ok(false);
                }
                at = align_up(off + s.len() as u64);
            }
            w.finish()
        })();
        match r {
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
        Ok(Some(DiskRef { path, bytes: total }))
    }

    /// Read a file back whole: the conversation and its checkpoints, every section's length and sum checked.
    pub fn read(&self, f: &DiskRef) -> Result<(Vec<u32>, ConvData, Vec<MarkData>)> {
        let mut r = Reader::open(&f.path, BUF)?;
        let h = r.header()?;
        ensure!(h.fingerprint == self.fingerprint, "fingerprint changed");
        let len = expected(&h, &self.dims)?;
        let size = r.f.metadata()?.len();
        let end = h.sections.last().map_or(0, |&(o, l, _)| o + l);
        ensure!(size >= end, "truncated: {size} bytes, sections end at {end}");
        let nl = self.dims.layers();
        let mut i = 0;
        let mut next = |r: &mut Reader, dst: &mut [u8]| -> Result<()> {
            r.section(&h, i, dst)?;
            i += 1;
            Ok(())
        };
        let mut toks = vec![0u32; h.pos];
        next(&mut r, bytes_mut(&mut toks))?;
        let mut rings = vec![0u8; len[1] as usize];
        next(&mut r, &mut rings)?;
        let mut states = vec![0u8; len[2] as usize];
        next(&mut r, &mut states)?;
        let mut comp = Vec::with_capacity(nl);
        for l in 0..nl {
            let mut v = vec![0u8; len[3 + l] as usize];
            next(&mut r, &mut v)?;
            comp.push(v);
        }
        let mut idx = Vec::with_capacity(nl);
        for l in 0..nl {
            let mut v = vec![0u8; len[3 + nl + l] as usize];
            next(&mut r, &mut v)?;
            idx.push(v);
        }
        let mut engram = vec![0i64; h.engram_len];
        next(&mut r, bytes_mut(&mut engram))?;
        let mut logits = vec![0f32; h.logits];
        next(&mut r, bytes_mut(&mut logits))?;
        let mut marks = Vec::with_capacity(h.marks.len());
        for m in &h.marks {
            let (mut mr, mut ms, mut ml) = (vec![0u8; len[1] as usize], vec![0u8; len[2] as usize], vec![0f32; m.logits]);
            next(&mut r, &mut mr)?;
            next(&mut r, &mut ms)?;
            next(&mut r, bytes_mut(&mut ml))?;
            marks.push(MarkData { pos: m.pos, rings: mr, states: ms, counters: m.counters.clone(), engram_len: m.engram_len, logits: ml, id: m.id, grid: m.grid });
        }
        let c = ConvData { pos: h.pos, rings, states, counters: h.counters.clone(), engram, comp, idx, logits, id: h.id };
        Ok((toks, c, marks))
    }

    /// Delete a file of the tier.
    pub fn remove(&self, f: &DiskRef) {
        if let Err(e) = fs::remove_file(&f.path) {
            tracing::warn!(file = %f.path.display(), "conversation cache file not deleted: {e}");
        }
    }

    /// Record a use (the file's mtime: least recently used goes first, across restarts too).
    pub fn touch(&self, f: &DiskRef) {
        if let Ok(h) = fs::OpenOptions::new().write(true).open(&f.path) {
            let _ = h.set_modified(SystemTime::now());
        }
    }

    pub fn foreign_bytes(&self) -> u64 {
        self.foreign.iter().map(|f| f.1).sum()
    }

    /// Delete the oldest file of another fingerprint; false when there is none.
    fn evict_foreign(&mut self) -> bool {
        if self.foreign.is_empty() {
            return false;
        }
        let (p, _, _) = self.foreign.remove(0);
        tracing::info!(file = %p.display(), "conversation cache: evicted a file of another fingerprint");
        let _ = fs::remove_file(p);
        true
    }

    /// Free bytes on the directory's file system (None: unknown).
    pub fn free_bytes(&self) -> Option<u64> {
        fs_bytes(&self.dir).map(|(f, _)| f)
    }
}

/// (available, total) bytes of the file system holding `p`.
pub(crate) fn fs_bytes(p: &Path) -> Option<(u64, u64)> {
    use std::os::unix::ffi::OsStrExt;
    let c = std::ffi::CString::new(p.as_os_str().as_bytes()).ok()?;
    let mut s: libc::statvfs = unsafe { std::mem::zeroed() };
    // SAFETY: a NUL-terminated path and a statvfs to fill
    if unsafe { libc::statvfs(c.as_ptr(), &mut s) } != 0 {
        return None;
    }
    Some((s.f_bavail as u64 * s.f_frsize as u64, s.f_blocks as u64 * s.f_frsize as u64))
}

/// A parked conversation in the two tiers: its state in RAM (`ram`, with its size) and/or its file (`disk`).
pub struct Entry<T> {
    /// cache keys up to `pos`
    pub toks: Vec<u32>,
    pub pos: usize,
    /// next-token logits stored with the state
    pub logits: bool,
    /// the state's identity (`Point::id`)
    pub id: u64,
    /// its checkpoints as `prefix` sees them
    pub marks: Vec<Point>,
    pub ram: Option<(T, usize)>,
    pub disk: Option<DiskRef>,
}

impl<T> Entry<T> {
    pub fn view(&self) -> View<'_> {
        View { toks: &self.toks, snap: Some(Point { pos: self.pos, logits: self.logits, id: self.id, grid: None }), marks: &self.marks }
    }
}

/// The parked conversations, least recently used first, in RAM, on disk or both.
pub struct Shelf<T> {
    pub entries: Vec<Entry<T>>,
}

impl<T> Default for Shelf<T> {
    fn default() -> Self {
        Self { entries: vec![] }
    }
}

impl<T> Shelf<T> {
    pub fn ram_bytes(&self) -> usize {
        self.entries.iter().filter_map(|e| e.ram.as_ref().map(|r| r.1)).sum()
    }

    pub fn disk_bytes(&self) -> u64 {
        self.entries.iter().filter_map(|e| e.disk.as_ref().map(|d| d.bytes)).sum()
    }

    /// The entry RAM gives up next: the least recently used one in RAM while more than `slots` entries or `bytes`
    /// bytes are.
    pub fn ram_victim(&self, slots: usize, bytes: usize) -> Option<usize> {
        let n = self.entries.iter().filter(|e| e.ram.is_some()).count();
        (n > slots || self.ram_bytes() > bytes).then(|| self.entries.iter().position(|e| e.ram.is_some())).flatten()
    }

    /// Take out the entries `toks` extends (superseded: the new state holds everything they held).
    pub fn supersede(&mut self, toks: &[u32]) -> Vec<Entry<T>> {
        let (gone, keep) = std::mem::take(&mut self.entries).into_iter().partition(|e| e.toks.len() <= toks.len() && toks[..e.toks.len()] == e.toks[..]);
        self.entries = keep;
        gone
    }

    pub fn views(&self) -> Vec<View<'_>> {
        self.entries.iter().map(Entry::view).collect()
    }
}

/// Bring the tier within its budget with room for `need` more bytes: files of other fingerprints first, then the
/// least recently used entries' files (an entry only on disk goes; one also in RAM stays there). False: not enough
/// room even then (the budget, or the file system's free space).
pub fn make_room<T>(disk: &mut Disk, shelf: &mut Shelf<T>, need: u64) -> bool {
    loop {
        let used = shelf.disk_bytes() + disk.foreign_bytes();
        let low = disk.free_bytes().is_some_and(|f| f < need + disk.min_free);
        if used + need <= disk.budget && !low {
            return true;
        }
        if disk.evict_foreign() {
            continue;
        }
        let Some(k) = shelf.entries.iter().position(|e| e.disk.is_some()) else { return false };
        let e = &mut shelf.entries[k];
        let f = e.disk.take().expect("on disk");
        tracing::info!(tokens = e.pos, mb = f.bytes / 1_000_000, "conversation cache: evicted from disk");
        disk.remove(&f);
        if e.ram.is_none() {
            shelf.entries.remove(k);
        }
    }
}

/// The cache's identity: everything that could change the bytes of a parked state. Two processes with the same
/// fingerprint compute the same states, so a file of one is exact for the other: `FORMAT` and `STATES` (not the binary:
/// most builds compute what the last one did), the arguments but the server's address and the sampling defaults
/// (`state_args`), every LUMA_* variable but the disk tier's own, the drain time and the heap trim's, the GPUs and the
/// cuBLAS release (`device`, `GpuModel::device_identity`: another architecture or cuBLAS can round differently), the model (each GGUF shard's size, header and sampled blocks; an HF directory's files likewise), the
/// Engram directory, the tokenizer, `extra` files (vision weights, expert ranking) and files named by environment
/// inputs. Output paths, the cache-eviction directories and the expert order's count files (LUMA_RANK_COUNTS: also which
/// of them exist) contribute their configuration strings, not contents.
pub fn fingerprint(model: &Path, engram: Option<&Path>, tokenizer: &Path, extra: &[&Path], device: &str) -> Result<String> {
    use sha2::Digest;
    let mut h = sha2::Sha256::new();
    put(&mut h, "format", &FORMAT.to_le_bytes());
    put(&mut h, "device", device.as_bytes());
    put(&mut h, "states", &STATES.to_le_bytes());
    put(&mut h, "args", state_args(std::env::args().skip(1)).join("\0").as_bytes());
    const OWN: [&str; 5] = ["LUMA_KV_DISK_DIR", "LUMA_KV_DISK_GB", "LUMA_KV_IDLE_S", "LUMA_DRAIN_S", "LUMA_TRIM_IDLE_S"];
    let mut vars: Vec<(String, String)> = std::env::vars().filter(|(k, _)| k.starts_with("LUMA_") && !OWN.contains(&k.as_str())).collect();
    vars.sort();
    // Reuse one scratch buffer (grows up to 16 MiB) across all input files to avoid ~50 × 16 MiB
    // transient zero-filled allocations during startup fingerprinting.
    let mut buf = Vec::new();
    for (k, v) in &vars {
        digest_var_with_buf(&mut h, k, v, &mut buf)?;
    }
    // Both the model and a standalone Engram table may be split GGUF exports. Use exactly the
    // paths opened by the loader (not just the table's first shard, nor unrelated siblings).
    for first in std::iter::once(model).chain(engram) {
        digest_gguf_or_dir_with_buf(&mut h, first, &mut buf)?;
    }
    for p in std::iter::once(tokenizer).chain(extra.iter().copied()) {
        put(&mut h, "path", p.as_os_str().as_encoded_bytes());
        digest_input_with_buf(&mut h, p, &mut buf)?;
    }
    Ok(h.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

/// The arguments (without the program's name) that can change a state: all but where the server listens, the model's
/// name in replies and what a request's missing sampling fields default to.
fn state_args(args: impl Iterator<Item = String>) -> Vec<String> {
    const NOT: [&str; 8] = ["--host", "--port", "--model-name", "--max-tokens", "--temperature", "--top-p", "--top-k", "--hesitation-penalty"];
    let (mut out, mut value) = (vec![], false);
    for a in args {
        if std::mem::take(&mut value) {
            continue;
        }
        let name = a.split('=').next().unwrap_or(&a);
        if NOT.contains(&name) {
            value = name.len() == a.len();
        } else {
            out.push(a);
        }
    }
    out
}

pub(crate) fn digest_exe(h: &mut sha2::Sha256) -> Result<()> {
    use sha2::Digest;
    use std::io::Read;
    let mut f = File::open("/proc/self/exe").context("/proc/self/exe")?;
    let mut buf = vec![0u8; BUF];
    h.update(b"exe");
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(())
}

pub(crate) fn digest_gguf_or_dir(h: &mut sha2::Sha256, first: &Path) -> Result<()> {
    let mut buf = Vec::new();
    digest_gguf_or_dir_with_buf(h, first, &mut buf)
}

fn digest_gguf_or_dir_with_buf(h: &mut sha2::Sha256, first: &Path, buf: &mut Vec<u8>) -> Result<()> {
    if first.is_dir() {
        put(h, "path", first.as_os_str().as_encoded_bytes());
        digest_input_with_buf(h, first, buf)?;
    } else {
        for shard in crate::gguf::split_paths(first) {
            put(h, "path", shard.as_os_str().as_encoded_bytes());
            digest_path_with_buf(h, &shard, buf)?;
        }
    }
    Ok(())
}

pub(crate) fn put(h: &mut sha2::Sha256, tag: &str, b: &[u8]) {
    use sha2::Digest;
    h.update((tag.len() as u64).to_le_bytes());
    h.update(tag.as_bytes());
    h.update((b.len() as u64).to_le_bytes());
    h.update(b);
}

#[cfg(test)]
fn digest_var(h: &mut sha2::Sha256, k: &str, v: &str) -> Result<()> {
    let mut buf = Vec::new();
    digest_var_with_buf(h, k, v, &mut buf)
}

fn digest_var_with_buf(h: &mut sha2::Sha256, k: &str, v: &str, buf: &mut Vec<u8>) -> Result<()> {
    put(h, k, v.as_bytes());
    match k {
        // Neither output files nor page-cache eviction targets supply model data. If a served file is
        // also under an eviction root, its actual input path still contributes its usual digest.
        // The draft model's guesses never reach the KV.
        "LUMA_ROUTE_COUNTS" | "LUMA_ROUTE_TRACE" | "LUMA_DROP_CACHE_DIRS" | "LUMA_DSPARK" | "LUMA_DSPARK_COUNTS" => {}
        "LUMA_RANK_COUNTS" => {
            // Which of them exist (missing ones are skipped), not what they hold: a server that also writes one
            // (LUMA_ROUTE_COUNTS) would refuse its own conversations at the next start. Other counts only place the
            // experts elsewhere, as happens within a running conversation too.
            for f in v.split(':').filter(|f| !f.is_empty()) {
                if Path::new(f).try_exists()? {
                    put(h, "rank-counts-file", f.as_bytes());
                }
            }
        }
        "LUMA_DENSE_EXL3" if !v.is_empty() => digest_input_with_buf(h, Path::new(v), buf)?,
        "LUMA_ABLATE" | "LUMA_LOOKAHEAD_P" if !v.is_empty() && Path::new(v).try_exists()? => digest_path_with_buf(h, Path::new(v), buf)?,
        // Keep the conservative fallback for other variables naming paths; do not treat flags like
        // "1" as files in the current directory.
        _ if v.contains('/') && Path::new(v).try_exists()? => digest_path_with_buf(h, Path::new(v), buf)?,
        _ => {}
    }
    Ok(())
}

/// A checkpoint normally keeps its safetensors shards under its own directory, which digest_path
/// already walks (including symlinks). The HF loader also accepts absolute or parent-relative shard
/// names in weight_map: these must not depend on digesting an unrelated cache-eviction root.
pub(crate) fn digest_input(h: &mut sha2::Sha256, p: &Path) -> Result<()> {
    let mut buf = Vec::new();
    digest_input_with_buf(h, p, &mut buf)
}

fn digest_input_with_buf(h: &mut sha2::Sha256, p: &Path, buf: &mut Vec<u8>) -> Result<()> {
    digest_path_with_buf(h, p, buf)?;
    if p.is_dir() {
        let index = p.join("model.safetensors.index.json");
        if index.try_exists()? {
            let index: serde_json::Value = serde_json::from_reader(File::open(index)?)?;
            let mut external = std::collections::BTreeSet::new();
            for value in index["weight_map"].as_object().context("weight_map")?.values() {
                let path = Path::new(value.as_str().context("safetensors shard name")?);
                if path.is_absolute() || path.components().any(|c| c == std::path::Component::ParentDir) {
                    external.insert(path);
                }
            }
            for path in external {
                let file = p.join(path);
                // A partial Engram/vision checkpoint need only contain the shards the loader uses.
                if file.try_exists()? {
                    put(h, "indexed-shard", path.as_os_str().as_encoded_bytes());
                    digest_path_with_buf(h, &file, buf)?;
                }
            }
        }
    }
    Ok(())
}

/// A file's identity: small files whole; large ones by size, their first 16 MiB (a GGUF header and tensor table) and
/// eight 64 KiB blocks spread over the rest (a requantization at the same size has other bytes there). Directories:
/// every file under them in name order.
pub(crate) fn digest_path(h: &mut sha2::Sha256, p: &Path) -> Result<()> {
    let mut buf = Vec::new();
    digest_path_with_buf(h, p, &mut buf)
}

fn digest_path_with_buf(h: &mut sha2::Sha256, p: &Path, buf: &mut Vec<u8>) -> Result<()> {
    use sha2::Digest;
    let meta = fs::metadata(p).with_context(|| format!("{}", p.display()))?;
    if meta.is_dir() {
        let mut v: Vec<PathBuf> = fs::read_dir(p)?.map(|e| e.map(|entry| entry.path())).collect::<io::Result<_>>()?;
        v.sort();
        for c in v {
            h.update(c.file_name().map_or(&[][..], |n| n.as_encoded_bytes()));
            digest_path_with_buf(h, &c, buf)?;
        }
        return Ok(());
    }
    let n = meta.len();
    h.update(n.to_le_bytes());
    let f = File::open(p).with_context(|| format!("{}", p.display()))?;
    const HEAD: u64 = 16 << 20;
    const BLK: u64 = 64 << 10;
    let head_len = HEAD.min(n) as usize;
    if buf.len() < head_len {
        buf.resize(head_len, 0);
    }
    f.read_exact_at(&mut buf[..head_len], 0)?;
    h.update(&buf[..head_len]);
    // Drop only the byte ranges we actually read so previously warmed tensors in the middle/tail
    // of a large shard (e.g. DS-P40's Engram L0 scale tensor) stay resident in the page cache.
    drop_range(&f, 0, head_len as u64);
    if n > HEAD {
        let blk = BLK as usize;
        for i in 1..=8u64 {
            let off = (HEAD + (n - HEAD) * i / 8).min(n - BLK);
            f.read_exact_at(&mut buf[..blk], off)?;
            h.update(&buf[..blk]);
            drop_range(&f, off, BLK);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::server::prefix::{Resume, resume};

    /// ctx admits `round_trip`'s big state (its ~1.9M compressed rows)
    fn dims() -> Dims {
        Dims { ring_bytes: 96, state_bytes: 40, comp_row: vec![18, 0, 18], idx_row: vec![12, 12, 0], vocab: 50, ctx: 1 << 21 }
    }

    /// a scratch directory under the system temp dir (TMPDIR)
    fn scratch(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("luma-kvdisk-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        fs::create_dir_all(&d).unwrap();
        d
    }

    struct Conv {
        toks: Vec<u32>,
        c: ConvData,
        marks: Vec<MarkData>,
    }

    fn conv(pos: usize, seed: u64) -> Conv {
        let d = dims();
        let mut rng = crate::server::sample::Rng::new(seed);
        let mut bytes = |n: usize| (0..n).map(|_| rng.next_u64() as u8).collect::<Vec<u8>>();
        let counters = vec![(pos / 4, pos / 64), (0, pos / 64), (pos / 4, 0)];
        let comp = counters.iter().zip(&d.comp_row).map(|(c, r)| bytes(c.0 * r)).collect();
        let idx = counters.iter().zip(&d.idx_row).map(|(c, r)| bytes(c.1 * r)).collect();
        let (rings, states) = (bytes(3 * d.ring_bytes), bytes(3 * d.state_bytes));
        let toks: Vec<u32> = (0..pos as u32).map(|t| t.wrapping_mul(2654435761) % 129_280).collect();
        let engram: Vec<i64> = (0..pos as i64).map(|t| t * 7 - 3).collect();
        let logits: Vec<f32> = (0..d.vocab).map(|i| i as f32 * 0.25 - 3.0).collect();
        let mk = |p: usize, l: bool, b: &mut dyn FnMut(usize) -> Vec<u8>| MarkData {
            pos: p,
            rings: b(3 * d.ring_bytes),
            states: b(3 * d.state_bytes),
            counters: vec![(p / 4, p / 64), (0, p / 64), (p / 4, 0)],
            engram_len: p,
            logits: if l { (0..d.vocab).map(|i| -(i as f32)).collect() } else { vec![] },
            id: p as u64 + 1,
            grid: (!l).then_some(Grid { base: 9, at: 0 }),
        };
        let marks = vec![mk(pos / 3, false, &mut bytes), mk(pos * 2 / 3, true, &mut bytes)];
        Conv { toks, c: ConvData { pos, rings, states, counters, engram, comp, idx, logits, id: 77 }, marks }
    }

    fn write(disk: &Disk, v: &Conv) -> DiskRef {
        let c = &v.c;
        let cr = ConvRef { pos: c.pos, rings: &c.rings, states: &c.states, counters: &c.counters, engram: &c.engram, comp: &c.comp, idx: &c.idx, logits: &c.logits, id: c.id };
        let mr: Vec<MarkRef> =
            v.marks.iter().map(|m| MarkRef { pos: m.pos, rings: &m.rings, states: &m.states, counters: &m.counters, engram_len: m.engram_len, logits: &m.logits, id: m.id, grid: m.grid }).collect();
        disk.write(&v.toks, &cr, &mr, &|| false).unwrap().expect("not interrupted")
    }

    /// Written and read back bit for bit; a rescan finds the conversation's tokens and checkpoints; a write that a
    /// request interrupts leaves nothing behind.
    #[test]
    fn round_trip() {
        let dir = scratch("rt");
        let (disk, found) = Disk::open(&dir, 1 << 30, "fp".into(), dims()).unwrap();
        assert!(found.is_empty());
        let v = conv(1500, 1);
        let f = write(&disk, &v);
        assert_eq!(f.bytes % ALIGN as u64, 0);
        assert_eq!(fs::metadata(&f.path).unwrap().len(), f.bytes);
        let (toks, c, marks) = disk.read(&f).unwrap();
        assert_eq!((toks, c, marks), (v.toks.clone(), v.c, v.marks));
        let (_, found) = Disk::open(&dir, 1 << 30, "fp".into(), dims()).unwrap();
        assert_eq!(found.len(), 1);
        assert_eq!((found[0].pos, found[0].logits, &found[0].toks, &found[0].disk), (1500, true, &v.toks, &f));
        assert_eq!(found[0].id, 77);
        assert_eq!(found[0].marks, [Point { pos: 500, logits: false, id: 501, grid: Some(Grid { base: 9, at: 0 }) }, Point { pos: 1000, logits: true, id: 1001, grid: None }]);
        // a big state goes through the bounce buffer in several pieces; interrupted, it leaves no file
        let mut big = conv(1500, 2);
        big.c.comp[0] = vec![7u8; (BUF * 2 + 100) / 18 * 18];
        big.c.counters[0].0 = big.c.comp[0].len() / 18;
        let f2 = write(&disk, &big);
        assert_eq!(disk.read(&f2).unwrap().1.comp[0], big.c.comp[0]);
        let n = std::cell::Cell::new(0);
        let c = &big.c;
        let cr = ConvRef { pos: c.pos, rings: &c.rings, states: &c.states, counters: &c.counters, engram: &c.engram, comp: &c.comp, idx: &c.idx, logits: &c.logits, id: c.id };
        let busy = || {
            n.set(n.get() + 1);
            n.get() > 1
        };
        assert!(disk.write(&big.toks, &cr, &[], &busy).unwrap().is_none());
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 2, "the interrupted write left a file");
        let _ = fs::remove_dir_all(&dir);
    }

    /// A flipped byte in any section, a zero-filled range (power loss after the rename) or a truncated file is
    /// rejected: by the scan for the header and tokens (and the file deleted), by `read` for the rest.
    #[test]
    fn corruption_rejected() {
        let dir = scratch("bad");
        let (disk, _) = Disk::open(&dir, 1 << 30, "fp".into(), dims()).unwrap();
        let v = conv(1200, 3);
        let f = write(&disk, &v);
        let good = fs::read(&f.path).unwrap();
        let mut r = Reader::open(&f.path, 1 << 20).unwrap();
        let h = r.header().unwrap();
        drop(r);
        let damage = |edit: &dyn Fn(&mut Vec<u8>)| {
            let mut b = good.clone();
            edit(&mut b);
            fs::write(&f.path, &b).unwrap();
        };
        // every section: one flipped byte fails `read`
        for (i, &(off, len, _)) in h.sections.iter().enumerate().filter(|(_, s)| s.1 > 0) {
            damage(&|b| b[(off + len / 2) as usize] ^= 0x10);
            assert!(disk.read(&f).is_err(), "section {i} corruption not caught");
        }
        // a zero-filled tail (the rename landed, the data did not)
        let (off, _, _) = h.sections[3];
        damage(&|b| b[off as usize..].fill(0));
        assert!(disk.read(&f).is_err());
        // truncated
        damage(&|b| b.truncate(b.len() - ALIGN));
        assert!(disk.read(&f).is_err());
        assert!(disk.scan(&f.path, (good.len() - ALIGN) as u64).is_err());
        // header damage and token damage are caught by the startup scan, which deletes the file
        for at in [20usize, PREFIX + 5, h.sections[0].0 as usize + 3] {
            damage(&|b| b[at] ^= 1);
            let (_, found) = Disk::open(&dir, 1 << 30, "fp".into(), dims()).unwrap();
            assert!(found.is_empty(), "damage at {at} not caught");
            assert!(!f.path.exists(), "corrupt file kept");
            fs::write(&f.path, &good).unwrap();
        }
        let _ = fs::remove_dir_all(&dir);
    }

    /// Another fingerprint (model, configuration, version of the states), another format, other model dimensions or an entry longer
    /// than --ctx: never used; the foreign files are evicted before this process's own.
    #[test]
    fn fingerprint_and_dims_mismatch() {
        let dir = scratch("fp");
        let (old, _) = Disk::open(&dir, 1 << 30, "old".into(), dims()).unwrap();
        let fa = write(&old, &conv(1000, 4));
        let (mut disk, found) = Disk::open(&dir, 1 << 30, "new".into(), dims()).unwrap();
        assert!(found.is_empty());
        assert_eq!(disk.foreign_bytes(), fa.bytes);
        assert!(disk.read(&fa).is_err());
        assert!(fa.path.exists(), "a foreign file is left for the budget");
        // too long for this --ctx: not used, kept
        let short = Dims { ctx: 999, ..dims() };
        let (d2, found) = Disk::open(&dir, 1 << 30, "old".into(), short).unwrap();
        assert!(found.is_empty() && d2.foreign_bytes() == fa.bytes);
        // other dimensions under the same fingerprint: rejected as inconsistent
        let other = Dims { ring_bytes: 97, ..dims() };
        let (d3, _) = Disk::open(&dir, 1 << 30, "old".into(), other.clone()).unwrap();
        assert!(d3.read(&fa).is_err());
        // the budget takes the foreign file first
        let fb = write(&disk, &conv(1000, 5));
        let mut shelf: Shelf<()> = Shelf::default();
        shelf.entries.push(Entry { toks: vec![], pos: 1000, logits: true, id: 0, marks: vec![], ram: None, disk: Some(fb.clone()) });
        disk.budget = fb.bytes + fa.bytes / 2;
        disk.min_free = 0;
        assert!(make_room(&mut disk, &mut shelf, 0));
        assert!(!fa.path.exists() && fb.path.exists());
        let _ = fs::remove_dir_all(&dir);
    }

    fn entry(n: usize, ram: Option<usize>, disk: Option<u64>) -> Entry<()> {
        Entry {
            toks: (0..n as u32).collect(),
            pos: n,
            logits: true,
            id: n as u64,
            marks: vec![],
            ram: ram.map(|b| ((), b)),
            disk: disk.map(|b| DiskRef { path: PathBuf::from(format!("/nonexistent/{n}.kvc")), bytes: b }),
        }
    }

    /// RAM gives up its least recently used entry past either limit; the disk budget evicts the least recently used
    /// files, dropping entries that were only on disk and keeping RAM copies.
    #[test]
    fn lru_budgets() {
        let mut shelf = Shelf { entries: vec![entry(10, None, Some(100)), entry(20, Some(50), Some(100)), entry(30, Some(50), None), entry(40, Some(50), Some(100))] };
        assert_eq!(shelf.ram_victim(3, 1000), None);
        assert_eq!(shelf.ram_victim(2, 1000), Some(1));
        assert_eq!(shelf.ram_victim(3, 149), Some(1));
        let dir = scratch("lru");
        let (mut disk, _) = Disk::open(&dir, 250, "fp".into(), dims()).unwrap();
        disk.min_free = 0;
        assert!(make_room(&mut disk, &mut shelf, 0));
        // 300 > 250: the oldest file went, and its entry (disk only) with it
        assert_eq!(shelf.entries.iter().map(|e| e.pos).collect::<Vec<_>>(), [20, 30, 40]);
        // room for a 150-byte file: the next oldest file goes, its entry stays in RAM
        assert!(make_room(&mut disk, &mut shelf, 150));
        assert_eq!(shelf.entries.iter().map(|e| (e.pos, e.ram.is_some(), e.disk.is_some())).collect::<Vec<_>>(), [(20, true, false), (30, true, false), (40, true, true)]);
        // more than the whole budget: no room
        assert!(!make_room(&mut disk, &mut shelf, 300));
        assert_eq!(shelf.disk_bytes(), 0);
        // superseding: a longer conversation takes out the entries it extends
        let mut shelf = Shelf { entries: vec![entry(10, Some(1), None), entry(20, None, Some(1)), entry(5, Some(1), None)] };
        let mut other = entry(15, None, None);
        other.toks[3] = 999;
        shelf.entries.push(other);
        let gone = shelf.supersede(&(0..20).collect::<Vec<u32>>());
        assert_eq!(gone.iter().map(|e| e.pos).collect::<Vec<_>>(), [10, 20, 5]);
        assert_eq!(shelf.entries.len(), 1);
        let _ = fs::remove_dir_all(&dir);
    }

    /// A conversation only on disk resumes like one in RAM (a parked view, checkpoints included); the live state still
    /// wins ties, so a disk copy of the live conversation never displaces it.
    #[test]
    fn resume_with_disk_entries() {
        let conv: Vec<u32> = (0..9000).collect();
        let mut on_disk = entry(8000, None, Some(1));
        on_disk.toks = conv[..8000].to_vec();
        on_disk.marks = vec![Point { pos: 3000, logits: false, id: 0, grid: None }, Point { pos: 6000, logits: true, id: 0, grid: None }];
        let shelf = Shelf { entries: vec![entry(600, Some(1), None), on_disk] };
        let other: Vec<u32> = (100_000..100_700).collect();
        let cur = View { toks: &other, snap: None, marks: &[] };
        let views = shelf.views();
        assert_eq!(resume(&conv, &cur, 700, &views, &[]), (Resume::Parked(1, None), 8000));
        assert_eq!(resume(&conv[..6000], &cur, 700, &views, &[]), (Resume::Parked(1, Some(1)), 6000));
        let mut edit = conv.clone();
        edit[5000] = 7;
        assert_eq!(resume(&edit, &cur, 700, &views, &[]), (Resume::Parked(1, Some(0)), 3000));
        // the live conversation is the one on disk: live, snapshot and checkpoint win the ties
        let marks = shelf.entries[1].marks.clone();
        let live = View { toks: &conv[..8500], snap: Some(Point { pos: 8000, logits: true, id: 0, grid: None }), marks: &marks };
        assert_eq!(resume(&conv, &live, 8500, &views, &[]), (Resume::Live, 8500));
        assert_eq!(resume(&conv[..8000], &live, 8500, &views, &[]), (Resume::Snap, 8000));
        assert_eq!(resume(&edit, &live, 8500, &views, &[]), (Resume::Mark(0), 3000));
    }

    /// Fingerprints still depend on each served input, including the other shards of split GGUFs.
    #[test]
    fn fingerprint_tracks_inputs() {
        let dir = scratch("fpin");
        let (m, t) = (dir.join("model-00001-of-00002.gguf"), dir.join("tokenizer.json"));
        fs::write(&m, vec![1u8; 1000]).unwrap();
        fs::write(dir.join("model-00002-of-00002.gguf"), vec![2u8; 1000]).unwrap();
        fs::write(&t, b"{}").unwrap();
        let e1 = dir.join("engram-00001-of-00002.gguf");
        let e2 = dir.join("engram-00002-of-00002.gguf");
        let vision = dir.join("vision.safetensors");
        let rank = dir.join("rank.json");
        for p in [&e1, &e2, &vision, &rank] {
            fs::write(p, b"1").unwrap();
        }
        let fp = |device| fingerprint(&m, Some(&e1), &t, &[&vision, &rank], device).unwrap();
        let a = fp("gpu");
        assert_eq!(a, fp("gpu"));
        // another GPU or cuBLAS release
        assert_ne!(a, fp("gpu2"));
        // the second shard is part of the model
        fs::write(dir.join("model-00002-of-00002.gguf"), vec![3u8; 1000]).unwrap();
        let mut previous = fp("gpu");
        assert_ne!(a, previous);
        for p in [&m, &e1, &e2, &vision, &t, &rank] {
            fs::write(p, b"2").unwrap();
            let current = fp("gpu");
            assert_ne!(current, previous, "{}", p.display());
            previous = current;
        }
        let _ = fs::remove_dir_all(&dir);
    }

    /// An installed update changes the program's path and perhaps its port, never the states; an option of the engine may.
    #[test]
    fn fingerprint_arguments_are_the_engines() {
        let of = |s: &str| state_args(s.split(' ').map(String::from));
        let a = of("--model m.gguf --host 0.0.0.0 --port 8080 --chunk 4096 --gpu0-gb=-0.5");
        assert_eq!(a, ["--model", "m.gguf", "--chunk", "4096", "--gpu0-gb=-0.5"]);
        assert_eq!(a, of("--port=9000 --model m.gguf --temperature 0.6 --chunk 4096 --gpu0-gb=-0.5 --model-name x"));
        assert_ne!(a, of("--model m.gguf --chunk 8192 --gpu0-gb=-0.5"));
    }

    #[test]
    fn fingerprint_eviction_roots_are_not_inputs() {
        use sha2::Digest;
        let dir = scratch("fp-eviction");
        let counts = [dir.join("a.json"), dir.join("b.json")];
        let list = format!("{}::{}", counts[0].display(), counts[1].display());
        let exl3 = dir.join("dense");
        fs::create_dir(&exl3).unwrap();
        fs::write(exl3.join("model.safetensors.index.json"), br#"{"weight_map":{"w":"../outside.st"}}"#).unwrap();
        let outside = dir.join("outside.st");
        fs::write(&outside, b"A").unwrap();
        for p in &counts {
            fs::write(p, b"A").unwrap();
        }
        let digest = |root: &Path| {
            let mut h = sha2::Sha256::new();
            digest_var(&mut h, "LUMA_DROP_CACHE_DIRS", root.to_str().unwrap()).unwrap();
            digest_var(&mut h, "LUMA_DENSE_EXL3", exl3.to_str().unwrap()).unwrap();
            digest_var(&mut h, "LUMA_RANK_COUNTS", &list).unwrap();
            h.finalize()
        };
        let initial = digest(&dir);
        fs::write(dir.join("unserved.gguf"), b"A").unwrap();
        assert_eq!(initial, digest(&dir));
        assert_ne!(initial, digest(&exl3), "the configured eviction path still counts");
        fs::write(&outside, b"B").unwrap();
        assert_ne!(initial, digest(&dir), "a file the weights come from");
        fs::write(&outside, b"A").unwrap();
        for p in &counts {
            fs::write(p, b"B").unwrap();
            assert_eq!(initial, digest(&dir), "counts change as the server runs: {}", p.display());
        }
        fs::remove_file(&counts[0]).unwrap();
        let only_second = digest(&dir);
        fs::rename(&counts[1], &counts[0]).unwrap();
        assert_ne!(only_second, digest(&dir), "another set of count files present");
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn checksum_sees_small_changes() {
        let a = vec![0u8; 4096];
        let mut b = a.clone();
        b[4095] = 1;
        assert_ne!(sum64(&a), sum64(&b));
        assert_ne!(sum64(&a), sum64(&a[..4088]));
        assert_ne!(sum64(&[]), sum64(&[0]));
        let mut c = a.clone();
        c.swap(0, 8);
        c[0] = 5;
        let mut d = a.clone();
        d[8] = 5;
        assert_ne!(sum64(&c), sum64(&d), "position-sensitive");
    }

    #[test]
    fn digest_path_exact_with_reused_buf_and_large_files() {
        use sha2::Digest;
        let dir = scratch("digest-exact");
        const HEAD: usize = 16 << 20;
        const BLK: usize = 64 << 10;
        let fill = |len: usize, seed: u8| -> Vec<u8> {
            (0..len).map(|i| seed.wrapping_add((i.wrapping_mul(31) ^ (i >> 7)) as u8)).collect()
        };
        let reference = |data: &[u8]| {
            let mut h = sha2::Sha256::new();
            let n = data.len() as u64;
            h.update(n.to_le_bytes());
            h.update(&data[..HEAD.min(data.len())]);
            if data.len() > HEAD {
                for i in 1..=8u64 {
                    let off = (HEAD as u64 + (n - HEAD as u64) * i / 8).min(n - BLK as u64) as usize;
                    h.update(&data[off..off + BLK]);
                }
            }
            h.finalize()
        };
        let cases: [(&str, usize, u8); 5] = [
            ("0_empty.bin", 0, 1),
            ("1_small.bin", 1234, 2),
            ("2_exact_head.bin", HEAD, 3),
            ("3_large_a.bin", HEAD + 17 * 65536 + 77, 4),
            ("4_small_after_large.bin", 513, 5),
        ];
        let mut buf = Vec::new();
        for (name, len, seed) in cases {
            let p = dir.join(name);
            let data = fill(len, seed);
            fs::write(&p, &data).unwrap();
            let mut h_reused = sha2::Sha256::new();
            digest_path_with_buf(&mut h_reused, &p, &mut buf).unwrap();
            assert_eq!(h_reused.finalize(), reference(&data), "reused buf mismatch for {name}");
            let mut h_fresh = sha2::Sha256::new();
            digest_path(&mut h_fresh, &p).unwrap();
            assert_eq!(h_fresh.finalize(), reference(&data), "fresh buf mismatch for {name}");
        }
        assert_eq!(buf.len(), HEAD, "reused buffer caps at HEAD (16 MiB)");
        // Directory recursion reuses one buffer and matches individual file digests in name order.
        let mut h_dir = sha2::Sha256::new();
        digest_path(&mut h_dir, &dir).unwrap();
        let mut h_manual = sha2::Sha256::new();
        for (name, _, _) in cases {
            h_manual.update(name.as_bytes());
            digest_path(&mut h_manual, &dir.join(name)).unwrap();
        }
        assert_eq!(h_dir.finalize(), h_manual.finalize());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn streaming_sum64_matches_oneshot() {
        let data: Vec<u8> = (0..4117u32).map(|i| (i.wrapping_mul(37) ^ (i >> 3)) as u8).collect();
        for len in [0usize, 1, 7, 8, 15, 31, 32, 33, 63, 64, 65, 500, 4117] {
            let slice = &data[..len];
            let expected = sum64(slice);
            for step in [1usize, 3, 7, 8, 13, 31, 32, 33, 100, 4096] {
                let mut s = Sum64::new();
                for ch in slice.chunks(step) {
                    s.update(ch);
                }
                assert_eq!(s.finish(), expected, "len={len} step={step}");
            }
        }
    }
}
