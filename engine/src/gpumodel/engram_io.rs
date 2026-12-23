//! Decode's Engram rows. One persistent thread owns an io_uring: a step hands it the history's n-gram
//! tail, it hashes every engram layer's rows, submits their reads (buffered reads: rows that recur stay in the page
//! cache; the files are POSIX_FADV_RANDOM, so no readahead), dequantizes each layer's rows into the pinned staging buffer
//! as soon as they are in and publishes that layer. Before, every step spawned a thread per engram layer and each of
//! those 8 more, which faulted the rows in through the mapping.
//!
//! LUMA_ENGRAM_SPLIT (default on; =0 submits every layer's reads in one call): the first engram layer's reads are
//! submitted alone, and that layer is reaped, dequantized and published before the later layers' reads are queued.
//! io_uring issues a submit's reads inline (page-cache insertion, extent and checksum lookups, the bio), so in one submit
//! the first layer's rows, the only ones the GPU waits for, were reaped only after the later layers' reads had been
//! issued too. The same reads land in the same places and are decoded alike: only when they are issued changes.
//!
//! A step also names the likeliest next token once its logits are in (`speculate`): that token's rows of the first
//! engram layer (the only one the GPU can wait for: the later ones have the layers before them to arrive) are read into
//! a scratch buffer, i.e. into the page cache, while the caller samples, so the next step's reads of them usually hit.
//! Speculating all layers cost a sampled server ~5% on a cold page cache: misses doubled the reads, and the second
//! table's zstd-compressed extents cost ~25 us of kernel CPU per read.
//!
//! LUMA_ENGRAM_SPECUSE (default on; =0 reads the speculated rows again): when the request's tail is the speculated one
//! and all of its speculative reads came back whole, the first engram layer is decoded from those bytes (the tables are
//! read-only: the same file bytes), once they are all in, and only the later layers are read. A failed or short
//! speculative read, or a set skipped while an older one was in flight, falls back to reading the layer.
//!
//! LUMA_ENGRAM_DIRECT=1 (default off): the first engram layer's reads go through O_DIRECT handles of its
//! files instead, each the 4 KiB-aligned span holding a row part, into an aligned bounce buffer, then copied into place.
//! An uncached buffered read is completed by an io-wq worker thread on the aux CPUs (page lock, btrfs checksum lookup,
//! then the device); a direct read is issued from the submitting thread, all of them in flight at once. The bytes are
//! the same. No page cache is involved, so there is nothing to speculate into: `speculate` does nothing.

use crate::model::{EngramTables, Model};
use anyhow::{Context, Result, bail};
use io_uring::{IoUring, opcode, types};
use std::os::fd::AsRawFd;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::*};
use std::sync::{Arc, Mutex};

struct Shared {
    /// the next request: its sequence number and the history's last engram_ngram ids
    req: Mutex<Option<(u64, Vec<i64>)>>,
    /// the history's tail if the likeliest next token follows: its rows are only read (into the page cache)
    spec: Mutex<Option<Vec<i64>>>,
    /// per engram layer: the sequence number whose rows are staged (or whose read failed)
    done: Vec<AtomicU64>,
    /// a failed request: (sequence number, error)
    err: Mutex<Option<(u64, String)>>,
    stop: AtomicBool,
}

pub(crate) struct EngramReader {
    sh: Arc<Shared>,
    seq: u64,
    handle: Option<std::thread::JoinHandle<()>>,
    /// LUMA_ENGRAM_DIRECT: the first engram layer is read by O_DIRECT (no speculation)
    direct: bool,
}

/// LUMA_ENGRAM_DIRECT's handles and buffer: per table file an O_DIRECT descriptor (None where the first
/// engram layer reads nothing), and a 4 KiB-aligned bounce buffer of two blocks per read of that layer.
struct Direct {
    fds: Vec<Option<std::fs::File>>,
    buf: *mut u8,
    lay: std::alloc::Layout,
}

/// a direct read's span: the aligned file offset, its length, and where the part starts in it
fn direct_span(off: u64, bytes: usize) -> (u64, usize, usize) {
    let start = off & !(AL as u64 - 1);
    let skip = (off - start) as usize;
    (start, (skip + bytes).next_multiple_of(AL), skip)
}

const AL: usize = 4096;

// SAFETY: the buffer is owned by the Direct, which moves into the reader thread and is only used there
unsafe impl Send for Direct {}

impl Drop for Direct {
    fn drop(&mut self) {
        unsafe { std::alloc::dealloc(self.buf, self.lay) };
    }
}

impl EngramReader {
    /// `out`: the pinned [engram layer][rows][dim] f32 staging buffer the steps copy to the GPU (eng_host), `out_len`
    /// f32s; it must outlive the reader
    pub(crate) fn new(m: &'static Model, out: *mut f32, out_len: usize) -> Result<EngramReader> {
        let c = &m.cfg;
        let tabs = m.engram.as_ref().context("engram tables not loaded")?;
        let (hd, per, nl) = (c.engram_dim, (c.engram_ngram - 1) * c.engram_heads, c.engram_layers.len());
        anyhow::ensure!(nl * per * hd <= out_len, "engram staging holds {out_len} values, {} needed", nl * per * hd);
        // room for a request's reads and a speculative read set still in flight
        let ring = IoUring::new((2 * tabs.parts[0].len() * nl * per).next_power_of_two() as u32).context("io_uring setup")?;
        // reads of uncached pages complete on io_uring's io-wq worker threads, by default free to run on every CPU,
        // i.e. to preempt the pinned CPU-expert workers: kept on the aux CPUs with this thread
        let mut cpus: libc::cpu_set_t = unsafe { std::mem::zeroed() };
        for &c in crate::cpu::pool::aux_cpus() {
            unsafe { libc::CPU_SET(c, &mut cpus) };
        }
        ring.submitter().register_iowq_aff(&cpus).context("io_uring io-wq affinity")?;
        let sh = Arc::new(Shared { req: Mutex::new(None), spec: Mutex::new(None), done: (0..nl).map(|_| AtomicU64::new(0)).collect(), err: Mutex::new(None), stop: AtomicBool::new(false) });
        let direct = std::env::var("LUMA_ENGRAM_DIRECT").is_ok_and(|v| v == "1");
        let split = !std::env::var("LUMA_ENGRAM_SPLIT").is_ok_and(|v| v == "0");
        let specuse = !std::env::var("LUMA_ENGRAM_SPECUSE").is_ok_and(|v| v == "0");
        let dio = if direct {
            use std::os::unix::fs::OpenOptionsExt;
            let mut fds: Vec<Option<std::fs::File>> = (0..tabs.files.len()).map(|_| None).collect();
            for p in &tabs.parts[0] {
                if fds[p.file].is_none() {
                    // the same file again, through /proc, with O_DIRECT
                    let path = format!("/proc/self/fd/{}", tabs.files[p.file].as_raw_fd());
                    fds[p.file] = Some(std::fs::OpenOptions::new().read(true).custom_flags(libc::O_DIRECT).open(&path).with_context(|| format!("O_DIRECT open of {path}"))?);
                }
            }
            let lay = std::alloc::Layout::from_size_align(per * tabs.parts[0].len() * 2 * AL, AL)?;
            let buf = unsafe { std::alloc::alloc(lay) };
            anyhow::ensure!(!buf.is_null(), "engram O_DIRECT buffer");
            eprintln!("engram: the first engram layer's rows by O_DIRECT (LUMA_ENGRAM_DIRECT)");
            Some(Direct { fds, buf, lay })
        } else {
            None
        };
        let (shr, out) = (sh.clone(), out as usize);
        let handle = std::thread::Builder::new().name("engram-io".into()).spawn(move || {
            crate::cpu::pool::pin_to_set(crate::cpu::pool::aux_cpus());
            let out = unsafe { std::slice::from_raw_parts_mut(out as *mut f32, nl * per * hd) };
            let mut ring = ring;
            let dio = dio;
            // per row: its parts back to back (tabs.row_bytes)
            let mut raw = vec![0u8; nl * per * tabs.row_bytes()];
            // the speculative reads' target (laid out as raw's first engram layer), and their bookkeeping
            let mut spec_raw = vec![0u8; raw.len()];
            let mut sp = Spec { left: 0, tail: None, bad: false };
            let mut broken = None;
            loop {
                let (spec, req) = loop {
                    if shr.stop.load(Acquire) {
                        // speculative reads still in flight write into spec_raw: reap them first (or leave it allocated)
                        while sp.left > 0 && ring.submit_and_wait(1).is_ok() {
                            for c in ring.completion() {
                                if c.user_data() & SPEC != 0 {
                                    sp.reaped(tabs, &c);
                                }
                            }
                        }
                        if sp.left > 0 {
                            std::mem::forget(spec_raw);
                        }
                        // a failed submission (`broken`) may leave a request's reads queued or in flight into raw and
                        // the direct buffer (gather bails without reaping them): both stay allocated
                        if broken.is_some() {
                            std::mem::forget(raw);
                            std::mem::forget(dio);
                        }
                        return;
                    }
                    let (spec, req) = (shr.spec.lock().unwrap().take(), shr.req.lock().unwrap().take());
                    if spec.is_some() || req.is_some() {
                        break (spec, req);
                    }
                    std::thread::park();
                };
                if let (Some(tail), None) = (spec, &broken) {
                    // a previous set still in flight keeps spec_raw (and its tail): this one is skipped
                    for c in ring.completion() {
                        if c.user_data() & SPEC != 0 {
                            sp.reaped(tabs, &c);
                        }
                    }
                    // (a row out of range queues nothing; the request reports it)
                    if sp.left == 0 {
                        if let Ok(ids) = rows(m, tabs, 1, &tail) {
                            // spec_raw is overwritten from here: it holds no tail until the new set is submitted
                            sp.tail = None;
                            let n = queue(m, tabs, &ids, 0..1, &mut ring, &mut spec_raw, SPEC, None);
                            match ring.submit() {
                                Ok(_) => sp = Spec { left: n, tail: Some(tail), bad: false },
                                Err(e) => broken = Some(format!("io_uring submit: {e}")),
                            }
                        }
                    }
                }
                let Some((seq, hist)) = req else { continue };
                let r = match broken.clone() {
                    Some(e) => Err(anyhow::anyhow!("{e}")),
                    None => gather(m, tabs, &hist, &mut ring, &mut raw, out, &mut broken, &mut sp, &spec_raw, (split, specuse), dio.as_ref(), |e| shr.done[e].store(seq, Release)),
                };
                if let Err(e) = r {
                    *shr.err.lock().unwrap() = Some((seq, format!("{e:#}")));
                    for d in &shr.done {
                        d.store(seq, Release);
                    }
                }
            }
        })?;
        Ok(EngramReader { sh, seq: 0, handle: Some(handle), direct })
    }

    /// Start reading the rows for the history ending in `tail` (its last engram_ngram ids).
    pub(crate) fn request(&mut self, tail: &[i64]) {
        self.seq += 1;
        *self.sh.req.lock().unwrap() = Some((self.seq, tail.to_vec()));
        self.handle.as_ref().unwrap().thread().unpark();
    }

    /// Read the first engram layer's rows of the history ending in `tail` (the likeliest next step's request) into the
    /// page cache and a scratch buffer, which that request then decodes (LUMA_ENGRAM_SPECUSE).
    pub(crate) fn speculate(&self, tail: &[i64]) {
        if self.direct {
            return;
        }
        *self.sh.spec.lock().unwrap() = Some(tail.to_vec());
        self.handle.as_ref().unwrap().thread().unpark();
    }

    /// Wait until engram layer `eidx`'s rows of the last request are staged (spinning: the caller's core is its own).
    pub(crate) fn wait(&self, eidx: usize) -> Result<()> {
        let mut i = 0u32;
        while self.sh.done[eidx].load(Acquire) < self.seq {
            std::hint::spin_loop();
            i = i.wrapping_add(1);
            if i % 4096 == 0 && self.handle.as_ref().unwrap().is_finished() {
                bail!("engram reader thread exited");
            }
        }
        match &*self.sh.err.lock().unwrap() {
            Some((s, e)) if *s == self.seq => bail!("engram rows: {e}"),
            _ => Ok(()),
        }
    }
}

impl Drop for EngramReader {
    fn drop(&mut self) {
        self.sh.stop.store(true, Release);
        if let Some(h) = self.handle.take() {
            h.thread().unpark();
            let _ = h.join();
        }
    }
}

/// user_data bit of the speculative reads
const SPEC: u64 = 1 << 63;

/// The speculative reads into spec_raw: how many are in flight, the tail they read (None from the moment a new set is
/// queued until it is submitted), and whether one of them failed or came back short.
struct Spec {
    left: usize,
    tail: Option<Vec<i64>>,
    bad: bool,
}

impl Spec {
    /// a speculative read's completion
    fn reaped(&mut self, tabs: &EngramTables, cqe: &io_uring::cqueue::Entry) {
        let pi = ((cqe.user_data() & !SPEC) % tabs.parts[0].len() as u64) as usize;
        self.left -= 1;
        self.bad |= cqe.result() < tabs.parts[0][pi].bytes as i32;
    }
}

/// The first `nl` engram layers' rows for the history ending in `hist`, each checked against its table.
fn rows(m: &Model, tabs: &EngramTables, nl: usize, hist: &[i64]) -> Result<Vec<Vec<u64>>> {
    let c = &m.cfg;
    let per = (c.engram_ngram - 1) * c.engram_heads;
    let ids: Vec<Vec<u64>> = (0..nl).map(|e| m.engram_hashes_for(hist, e)).collect();
    for (e, ids) in ids.iter().enumerate() {
        anyhow::ensure!(ids.len() == per, "{} engram rows, {per} expected", ids.len());
        for &row in ids {
            anyhow::ensure!(row < tabs.rows[e], "engram row {row} out of range");
        }
    }
    Ok(ids)
}

/// Queue the reads of the engram layers `layers`' rows (`ids`, from `rows`) into `raw` (per row: its parts back to back),
/// user_data `tag | parts * row slot + part`; returns how many. Scales held in RAM (LUMA_ENGRAM_SCALE_PACK) are copied
/// into `raw` here instead of read. With `dio`, layer 0's parts are read by O_DIRECT into its bounce buffer (two blocks per
/// read, slot `parts * row + part`), for `gather` to copy into `raw`.
#[allow(clippy::too_many_arguments)]
fn queue(m: &Model, tabs: &EngramTables, ids: &[Vec<u64>], layers: std::ops::Range<usize>, ring: &mut IoUring, raw: &mut [u8], tag: u64, dio: Option<&Direct>) -> usize {
    let c = &m.cfg;
    let per = (c.engram_ngram - 1) * c.engram_heads;
    let (rb, np) = (tabs.row_bytes(), tabs.parts[0].len());
    let mut n = 0;
    let mut sq = ring.submission();
    for e in layers {
        for (k, &row) in ids[e].iter().enumerate() {
            let i = (e * per + k) as u64;
            let mut at = (e * per + k) * rb;
            for (pi, p) in tabs.parts[e].iter().enumerate() {
                if pi == 1 && let Some(s) = tabs.packed_scales(e) {
                    raw[at..at + p.bytes].copy_from_slice(&s.row(row));
                    at += p.bytes;
                    continue;
                }
                let off = p.off + row * p.bytes as u64;
                let ud = tag | (np as u64 * i + pi as u64);
                let read = match dio.filter(|_| e == 0) {
                    Some(d) => {
                        let (start, len, _) = direct_span(off, p.bytes);
                        let fd = d.fds[p.file].as_ref().expect("O_DIRECT handle of a first-layer file").as_raw_fd();
                        // SAFETY: slot np * k + pi of 2 * AL bytes lies in the buffer (per * np slots); len <= 2 * AL
                        // as a part is at most AL bytes
                        let dst = unsafe { d.buf.add((np * k + pi) * 2 * AL) };
                        opcode::Read::new(types::Fd(fd), dst, len as u32).offset(start).build().user_data(ud)
                    }
                    None => opcode::Read::new(types::Fd(tabs.files[p.file].as_raw_fd()), raw[at..].as_mut_ptr(), p.bytes as u32).offset(off).build().user_data(ud),
                };
                // the ring holds a request's reads and one speculative set, and each request reaps all of its own
                unsafe { sq.push(&read) }.expect("io_uring queue sized for a request and a speculative set");
                n += 1;
                at += p.bytes;
            }
        }
    }
    n
}

/// engram layer `e`'s staged rows `src` (per row: its parts back to back) dequantized into its slice of `out`
fn decode(tabs: &EngramTables, per: usize, hd: usize, e: usize, src: &[u8], out: &mut [f32]) {
    for (o, r) in out[e * per * hd..(e + 1) * per * hd].chunks_exact_mut(hd).zip(src.chunks_exact(tabs.row_bytes())) {
        tabs.decode(r, o);
    }
}

/// a failed submission: the ring's state is unknown from here
fn submit_wait(ring: &mut IoUring, broken: &mut Option<String>) -> Result<()> {
    if let Err(e) = ring.submit_and_wait(1) {
        let e = format!("io_uring submit: {e}");
        *broken = Some(e.clone());
        bail!(e);
    }
    Ok(())
}

/// One request, each layer dequantized and published (`publish(layer)`) once all of its reads are in. Every layer's rows
/// are checked before any is read. `split` (LUMA_ENGRAM_SPLIT): the first engram layer's reads are submitted and reaped
/// alone, the later layers' queued only after it is published; else every layer's reads go in one submit. `specuse`
/// (LUMA_ENGRAM_SPECUSE): for the speculated tail, once its speculative reads are all in and whole, the first layer is
/// decoded from `spec_raw` and only the later layers are read. Speculative completions on the way are counted off `sp`.
/// Every submitted read is reaped before returning, also after a failed read (they write into `raw`; the later layers'
/// reads are then not queued); a failed submission leaves the ring's state unknown and sets `broken`, which fails every
/// later request.
#[allow(clippy::too_many_arguments)]
fn gather(m: &Model, tabs: &EngramTables, hist: &[i64], ring: &mut IoUring, raw: &mut [u8], out: &mut [f32], broken: &mut Option<String>, sp: &mut Spec, spec_raw: &[u8], (split, specuse): (bool, bool), dio: Option<&Direct>, publish: impl Fn(usize)) -> Result<()> {
    let c = &m.cfg;
    let (hd, per, nl) = (c.engram_dim, (c.engram_ngram - 1) * c.engram_heads, c.engram_layers.len());
    let (rb, np) = (tabs.row_bytes(), tabs.parts[0].len());
    let ids = rows(m, tabs, nl, hist)?;
    // the first layer read here: 1 once layer 0 came from the speculative reads (the same rows of the same read-only
    // files, so the same bytes)
    let mut first = 0;
    if specuse && nl > 0 && sp.tail.as_deref() == Some(hist) {
        while sp.left > 0 {
            submit_wait(ring, broken)?;
            // none of this request's reads is queued yet: only speculative ones complete
            for cqe in ring.completion() {
                if cqe.user_data() & SPEC != 0 {
                    sp.reaped(tabs, &cqe);
                }
            }
        }
        if !sp.bad {
            decode(tabs, per, hd, 0, spec_raw, out);
            publish(0);
            first = 1;
        }
    }
    // the layers read: [first, cut) submitted and reaped before [cut, nl) is queued
    let cut = if split && first == 0 { nl.min(1) } else { first };
    let (mut left, mut err): (Vec<usize>, _) = ((0..nl).map(|e| per * (np - tabs.packed_scales(e).is_some() as usize)).collect(), None);
    for layers in [first..cut, cut..nl] {
        // a failed read fails the request: the later layers are not read
        if layers.is_empty() || err.is_some() {
            continue;
        }
        let mut queued = queue(m, tabs, &ids, layers, ring, raw, 0, dio);
        while queued > 0 {
            submit_wait(ring, broken)?;
            for cqe in ring.completion() {
                if cqe.user_data() & SPEC != 0 {
                    sp.reaped(tabs, &cqe);
                    continue;
                }
                queued -= 1;
                let (i, pi) = ((cqe.user_data() / np as u64) as usize, (cqe.user_data() % np as u64) as usize);
                let e = i / per;
                let p = &tabs.parts[e][pi];
                let direct = dio.filter(|_| e == 0);
                // a direct read covers the aligned span (its end may lie past the file's end), the part from `skip` on
                let (want, skip) = match direct {
                    Some(_) => {
                        let (_, _, skip) = direct_span(p.off + ids[0][i] * p.bytes as u64, p.bytes);
                        ((skip + p.bytes) as i32, skip)
                    }
                    None => (p.bytes as i32, 0),
                };
                if cqe.result() < want {
                    err.get_or_insert(if cqe.result() < 0 { format!("read: {}", std::io::Error::from_raw_os_error(-cqe.result())) } else { format!("short read: {} of {want} bytes", cqe.result()) });
                } else if let Some(d) = direct {
                    let at = i * rb + tabs.parts[e][..pi].iter().map(|q| q.bytes).sum::<usize>();
                    // SAFETY: the completed read wrote slot np * i + pi (i < per for layer 0) up to `want` bytes
                    let src = unsafe { std::slice::from_raw_parts(d.buf.add((np * i + pi) * 2 * AL + skip), p.bytes) };
                    raw[at..at + p.bytes].copy_from_slice(src);
                }
                left[e] -= 1;
                if left[e] == 0 && err.is_none() {
                    decode(tabs, per, hd, e, &raw[e * per * rb..], out);
                    publish(e);
                }
            }
        }
    }
    match err {
        Some(e) => bail!("{e}"),
        None => Ok(()),
    }
}
