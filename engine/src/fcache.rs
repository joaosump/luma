//! LUMA_FCACHE_GB=N: an adaptive cache of the conversation's hot file-tier experts, in N GB of huge-page
//! memory (taken beside the arena: lower --arena-gb by as much). Experts outside the arena are read from the GGUF
//! mapping, through the page cache (4 KiB pages, minor faults, and NVMe reads for the ones not cached), at about twice
//! an arena expert's cost per decode call (LUMA_PROF's file-tier line). The decode worker counts every file-tier pick
//! (`count`); every LUMA_FCACHE_EVERY (default 128) decode tokens a helper thread on the aux CPUs makes the cache hold
//! the most-picked ones (counts halved at each re-pick): it unpublishes the leaving experts' slots, waits until the
//! worker has finished every layer job that could still read them (`jobs`), and copies the entering ones from the
//! mapping into the freed slots before publishing them. The worker reads a cached expert from its slot as it reads an
//! arena expert (the same bytes, and the suh / svh tails from them): the same outputs.
//! Fixed slots of the largest file-tier expert's size; the GPU, prefill and the lent tail never see the cache.

use crate::model::Model;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

pub struct FileCache {
    buf: crate::gpu::HostBuf,
    slot: usize,
    nslots: usize,
    ne: usize,
    /// [layer * n_experts + e]: slot + 1 holding the expert, or 0
    map: Vec<AtomicU32>,
    /// [layer * n_experts + e]: the expert's file-tier picks since the last re-pick halved them
    cnt: Vec<AtomicU32>,
    /// the worker's finished layer jobs (decode and verify passes)
    pub jobs: AtomicU64,
    /// [layer * n_experts + e]: (gate, up, down) byte lengths, laid out back to back in a slot; empty for experts that
    /// are not file-tier
    lens: Vec<[usize; 3]>,
    stop: AtomicBool,
    /// decode tokens between re-picks (in layer jobs: tokens * n_layers)
    every: u64,
    /// (experts copied in, bytes copied, re-picks, CPU picks read from the cache, file-tier picks read from the mapping)
    pub stats: [AtomicU64; 5],
}

unsafe impl Sync for FileCache {}
unsafe impl Send for FileCache {}

/// LUMA_FCACHE_GB (default 0 = off)
pub fn gb() -> f64 {
    std::env::var("LUMA_FCACHE_GB").ok().and_then(|v| v.parse().ok()).unwrap_or(0.0)
}

impl FileCache {
    /// `file`: the (layer, expert) pairs the CPU reads from the GGUF mapping (outside GPU0's store and the arena)
    pub fn new(m: &Model, file: &[(usize, usize)], gb: f64) -> anyhow::Result<FileCache> {
        let c = &m.cfg;
        let (nl, ne) = (c.n_layers, c.n_experts);
        let mut lens = vec![[0usize; 3]; nl * ne];
        let mut slot = 0usize;
        for &(l, e) in file {
            let x = &m.layers[l].experts[e];
            let ls = [x.gate.bytes().len(), x.up.bytes().len(), x.down.bytes().len()];
            slot = slot.max(ls.iter().map(|&b| b.next_multiple_of(64)).sum());
            lens[l * ne + e] = ls;
        }
        anyhow::ensure!(slot > 0, "LUMA_FCACHE_GB: no file-tier experts");
        let slot = slot.next_multiple_of(4096);
        let nslots = ((gb * 1e9) as usize / slot).max(1);
        let buf = crate::gpu::HostBuf::new(nslots * slot)?;
        let every = std::env::var("LUMA_FCACHE_EVERY").ok().and_then(|v| v.parse().ok()).unwrap_or(128u64).max(1) * nl as u64;
        Ok(FileCache {
            buf,
            slot,
            nslots,
            ne,
            map: (0..nl * ne).map(|_| AtomicU32::new(0)).collect(),
            cnt: (0..nl * ne).map(|_| AtomicU32::new(0)).collect(),
            jobs: AtomicU64::new(0),
            lens,
            stop: AtomicBool::new(false),
            every,
            stats: [const { AtomicU64::new(0) }; 5],
        })
    }

    pub fn slots(&self) -> (usize, usize) {
        (self.nslots, self.slot)
    }

    fn at(&self, s: usize, l: usize, e: usize) -> [&[u8]; 3] {
        let ls = self.lens[l * self.ne + e];
        let base = unsafe { self.buf.host_ptr().add(s * self.slot) };
        let (o1, o2) = (ls[0].next_multiple_of(64), ls[0].next_multiple_of(64) + ls[1].next_multiple_of(64));
        unsafe { [std::slice::from_raw_parts(base, ls[0]), std::slice::from_raw_parts(base.add(o1), ls[1]), std::slice::from_raw_parts(base.add(o2), ls[2])] }
    }

    /// The expert's (gate, up, down) bytes in the cache, if it is there now. The slices stay valid until the worker's
    /// layer job count has advanced twice past this call (the caller is that worker, between two of its jobs).
    pub fn get(&self, l: usize, e: usize) -> Option<[&[u8]; 3]> {
        let s = self.map[l * self.ne + e].load(Ordering::Acquire);
        (s > 0).then(|| self.at(s as usize - 1, l, e))
    }

    /// One file-tier pick of (l, e) (the worker, per decode pick outside GPU0's experts and the arena)
    pub fn count(&self, l: usize, e: usize) {
        if self.lens[l * self.ne + e][0] > 0 {
            self.cnt[l * self.ne + e].fetch_add(1, Ordering::Relaxed);
        }
    }

    /// The worker's accounting: a file-tier expert computed from the cache (true) or from the mapping
    pub fn served(&self, hit: bool) {
        self.stats[if hit { 3 } else { 4 }].fetch_add(1, Ordering::Relaxed);
    }

    /// The helper thread: re-picks every `every` layer jobs, until the process ends.
    pub fn spawn(me: &'static FileCache, m: &'static Model) {
        let r = std::thread::Builder::new().name("fcache".into()).spawn(move || {
            crate::cpu::pool::pin_to_set(crate::cpu::pool::aux_cpus());
            let (nl, ne) = (m.cfg.n_layers, me.ne);
            // slot -> (l * ne + e) + 1 it holds, 0 free
            let mut owner = vec![0usize; me.nslots];
            let mut next = me.every;
            let log = std::env::var("LUMA_FCACHE_LOG").is_ok_and(|v| v == "1");
            while !me.stop.load(Ordering::Relaxed) {
                if me.jobs.load(Ordering::Relaxed) < next {
                    std::thread::sleep(std::time::Duration::from_millis(2));
                    continue;
                }
                next = me.jobs.load(Ordering::Relaxed) + me.every;
                // the most-picked file-tier experts, as many as there are slots (counts halved after)
                let mut cand: Vec<(u32, usize)> = (0..nl * ne).filter(|&i| me.lens[i][0] > 0).map(|i| (me.cnt[i].load(Ordering::Relaxed), i)).filter(|&(n, _)| n > 0).collect();
                cand.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
                cand.truncate(me.nslots);
                for c in &me.cnt {
                    let v = c.load(Ordering::Relaxed);
                    c.store(v / 2, Ordering::Relaxed);
                }
                let want: std::collections::HashSet<usize> = cand.iter().map(|&(_, i)| i).collect();
                // leaving experts: unpublished, then their slots free once the worker is past every job that may read them
                let mut freed = vec![];
                for (s, o) in owner.iter_mut().enumerate() {
                    if *o > 0 && !want.contains(&(*o - 1)) {
                        me.map[*o - 1].store(0, Ordering::Release);
                        *o = 0;
                        freed.push(s);
                    }
                }
                if !freed.is_empty() {
                    let j0 = me.jobs.load(Ordering::Acquire);
                    while me.jobs.load(Ordering::Acquire) < j0 + 2 && !me.stop.load(Ordering::Relaxed) {
                        std::thread::sleep(std::time::Duration::from_micros(200));
                    }
                }
                let mut free: Vec<usize> = (0..me.nslots).filter(|&s| owner[s] == 0).collect();
                free.reverse();
                // entering experts, most-picked first: copied from the mapping, then published
                for &(_, i) in &cand {
                    if me.map[i].load(Ordering::Relaxed) > 0 {
                        continue;
                    }
                    let Some(s) = free.pop() else { break };
                    let (l, e) = (i / ne, i % ne);
                    let x = &m.layers[l].experts[e];
                    let dst = me.at(s, l, e);
                    let mut bytes = 0;
                    for (d, src) in dst.iter().zip([x.gate.bytes(), x.up.bytes(), x.down.bytes()]) {
                        // SAFETY: slot s is unpublished (free, and no job reads it), and only this thread writes slots
                        unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), d.as_ptr() as *mut u8, src.len()) };
                        bytes += src.len();
                    }
                    owner[s] = i + 1;
                    me.map[i].store(s as u32 + 1, Ordering::Release);
                    me.stats[0].fetch_add(1, Ordering::Relaxed);
                    me.stats[1].fetch_add(bytes as u64, Ordering::Relaxed);
                }
                me.stats[2].fetch_add(1, Ordering::Relaxed);
                if log {
                    let v: Vec<u64> = me.stats.iter().map(|x| x.load(Ordering::Relaxed)).collect();
                    let held = owner.iter().filter(|&&o| o > 0).count();
                    eprintln!("fcache: re-pick {}: {held} of {} slots held, {} experts / {:.0} MB copied in so far; file-tier picks {} from the cache, {} from the mapping", v[2], me.nslots, v[0], v[1] as f64 / 1e6, v[3], v[4]);
                }
            }
        });
        if let Err(e) = r {
            eprintln!("fcache: helper thread: {e}");
        }
    }
}

impl Drop for FileCache {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
    }
}

