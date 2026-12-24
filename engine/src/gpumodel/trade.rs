//! LUMA_TRADE=N: up to N experts a GPU's store holds change places with experts of the same types in RAM at every re-pick of the
//! lent tail, those a conversation has stopped using for those it uses. The tail follows a conversation with copies; the
//! store holds six times as many experts that RAM does not have a second time, so both halves of a trade move:
//!
//! 1. chosen, and the leaving experts read from the model file into spare room behind the arena, beside decode;
//! 2. at the next re-pick the CPU takes them from there, and the entering ones are uploaded into their slots with the tail's
//!    new experts (`GpuExperts::tail_swap_begin`);
//! 3. switched in with those: the entering experts' places in the arena are free, and the leaving ones are copied into them;
//! 4. `SPARE_AFTER` tokens later the CPU reads them there, and the spare room is free for the next trades.
//!
//! Every expert is on a GPU or in RAM at every step, and each change of place is at a counted token, so the same tokens give the
//! same outputs from run to run. A prompt may come at any point: stages 1, 3 and 4 do not touch what it reads, stage 2 is
//! finished first (`GpuModel::trade_land`).
use super::*;
use crate::experts::{Arena, Direct, GpuExperts, Trade};
use crate::handoff::{Lent, OnCpu};
use std::sync::atomic::Ordering::Relaxed;
use std::sync::{Arc, Condvar, Mutex, mpsc};

/// tokens the copies of stage 3 have before the CPU reads them
const SPARE_AFTER: usize = 16;
/// the picks' halving time, in tokens
const HALF_LIFE: f64 = 1024.0;
/// an expert enters for one with fewer than 1 / GAIN of its picks
const GAIN: f64 = 1.5;
const PAGE: usize = 4096;

/// LUMA_TRADE
pub(super) fn trades() -> usize {
    std::env::var("LUMA_TRADE").ok().and_then(|v| v.parse().ok()).unwrap_or(0)
}

type Id = (usize, usize);
type Types = (GType, GType);

struct Pair {
    gpu: usize,
    out: Id,
    inn: Id,
    /// where `out` is read into, and `inn`'s place, its own afterwards
    spare: [usize; 3],
    home: [usize; 3],
    landed: bool,
}

enum Stage {
    Idle,
    Reading(Vec<Pair>),
    Uploading(Vec<Pair>),
    /// tokens since
    Copying(Vec<Pair>, usize),
    /// a read failed: no more trades
    Off,
}

enum Job {
    Read(&'static [u8], usize),
    Copy { from: usize, to: usize, len: usize },
}

/// The helper thread's work left, and its first error
#[derive(Default)]
struct Left {
    n: Mutex<(usize, Option<String>)>,
    done: Condvar,
}

/// The file reads and copies, on a thread of their own
struct Helper {
    tx: mpsc::Sender<Job>,
    left: Arc<Left>,
}

impl Helper {
    fn new(m: &'static Model, arena: &'static Arena) -> Result<Helper> {
        let crate::model::Source::Gguf(gg) = &m.src else { bail!("LUMA_TRADE needs a GGUF model") };
        let file = Direct::open(gg)?;
        let (tx, rx) = mpsc::channel();
        let left = Arc::new(Left::default());
        let l = left.clone();
        std::thread::Builder::new().name("trade".into()).spawn(move || {
            crate::cpu::pool::pin_to_set(crate::cpu::pool::cold_cpus());
            let base = arena.buf.host_ptr() as usize;
            for job in rx {
                let r = match job {
                    // SAFETY: `Trader` gives each job room of its own that nothing reads until the job is waited for, and the
                    // arena is never freed
                    Job::Read(src, to) => {
                        let (at, n) = (to - src.as_ptr() as usize % PAGE, Direct::span(src));
                        file.read(src, unsafe { std::slice::from_raw_parts_mut((base + at) as *mut u8, n) }).err()
                    }
                    Job::Copy { from, to, len } => {
                        unsafe { std::ptr::copy_nonoverlapping((base + from) as *const u8, (base + to) as *mut u8, len) };
                        None
                    }
                };
                let mut n = l.n.lock().unwrap();
                n.0 -= 1;
                n.1 = n.1.take().or(r.map(|e| e.to_string()));
                l.done.notify_all();
            }
        })?;
        Ok(Helper { tx, left })
    }

    fn send(&self, job: Job) {
        self.left.n.lock().unwrap().0 += 1;
        self.tx.send(job).expect("the trade thread");
    }

    /// until everything sent is done
    fn wait(&self) -> Result<()> {
        let n = self.left.done.wait_while(self.left.n.lock().unwrap(), |n| n.0 > 0).unwrap();
        n.1.as_ref().map_or(Ok(()), |e| bail!("LUMA_TRADE: reading an expert: {e}"))
    }
}

pub(super) struct Trader {
    most: usize,
    m: &'static Model,
    arena: &'static Arena,
    on_cpu: Arc<OnCpu>,
    lent: Arc<Lent>,
    helper: Helper,
    stage: Stage,
    /// room for `most` experts behind the arena's: the first one's matrices, and from one to the next
    room: [usize; 3],
    step: usize,
    /// the pairs of types there are, and every expert's
    pairs: Vec<Types>,
    pair: Vec<u8>,
    /// a GPU's kernels take these types in a layer: [GPU][layer]
    kinds: [Vec<Vec<Types>>; 2],
    /// decode picks, halved every `HALF_LIFE` tokens
    used: Vec<f64>,
    /// the lane's table (`lane_entry`), its device copy and the arena's device address
    lane: Option<(Vec<u64>, u64, u64)>,
    /// stage 2's leaving experts, not in the lane's table yet
    left: Vec<Id>,
}

/// the types of expert (l, e)
fn types(m: &Model, (l, e): Id) -> Types {
    let x = &m.layers[l].experts[e];
    (x.gate.ty, x.down.ty)
}

/// an expert's words in the lane's table (`lane_plan_gpu`): its gate and up on the device and their widths; GPU1's: a sentinel
pub(super) fn lane_entry(m: &Model, arena: &Arena, dev: u64, on_gpu1: bool, (l, e): Id) -> [u64; 3] {
    if on_gpu1 {
        return [0, 0, 1];
    }
    let x = &m.layers[l].experts[e];
    match (arena.place(l, e), crate::t16::k2(x.gate.ty), crate::t16::k2(x.up.ty)) {
        (Some([g, u, _]), Some(kg @ 3..=6), Some(ku @ 3..=6)) if crate::t16::mul1(x.gate.ty) && crate::t16::mul1(x.up.ty) => [dev + g as u64, dev + u as u64, kg as u64 | (ku as u64) << 32],
        _ => [0; 3],
    }
}

/// the largest read of each matrix with its pages' slack
fn rooms(m: &Model) -> [usize; 3] {
    let most = |f: &dyn Fn(&crate::model::Expert) -> usize| m.layers.iter().flat_map(|l| &l.experts).map(f).max().unwrap_or(0).next_multiple_of(PAGE) + PAGE;
    [most(&|x| x.gate.bytes().len()), most(&|x| x.up.bytes().len()), most(&|x| x.down.bytes().len())]
}

/// the arena's bytes more for `n` trades at once
pub(super) fn spare_bytes(m: &Model, n: usize) -> usize {
    if n == 0 { 0 } else { n * rooms(m).iter().sum::<usize>() + PAGE }
}

/// The trades: of `inn` (RAM's experts, most used first) and `out` (the stores', least used first) of one pair of types, the
/// next of each while the entering one is used `GAIN` times as much; `fits`: the entering expert's layer takes the types on that GPU
fn match_up(inn: &[(f64, Id)], out: &[(f64, Id, usize)], fits: impl Fn(Id, usize) -> bool) -> Vec<(f64, Id, Id, usize)> {
    let (mut taken, mut from, mut v) = (vec![false; out.len()], 0, vec![]);
    for &(used, n) in inn {
        while from < out.len() && taken[from] {
            from += 1;
        }
        let Some(i) = (from..out.len()).find(|&i| !taken[i] && fits(n, out[i].2)) else { continue };
        if used <= out[i].0 * GAIN {
            // (a colder one it may not replace is no reason for the next to be better)
            break;
        }
        taken[i] = true;
        v.push((used - out[i].0, out[i].1, n, out[i].2));
    }
    v
}

impl Trader {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(most: usize, m: &'static Model, arena: &'static Arena, on_cpu: Arc<OnCpu>, lent: Arc<Lent>, kinds: [Vec<Vec<Types>>; 2], order: &[Id], lane: Option<(Vec<u64>, u64, u64)>) -> Result<Trader> {
        let (nl, ne) = (m.cfg.n_layers, m.cfg.n_experts);
        let r = rooms(m);
        let first = arena.bytes.next_multiple_of(PAGE);
        // the placement order's picks before any are seen, as many as the average comes to hold
        let mut used = vec![0f64; nl * ne];
        for (i, &(l, e)) in order.iter().enumerate() {
            used[l * ne + e] = 1.0 / (i as f64 + 200.0);
        }
        for l in used.chunks_mut(ne) {
            let s = m.cfg.top_k as f64 * HALF_LIFE / std::f64::consts::LN_2 / l.iter().sum::<f64>().max(1e-9);
            l.iter_mut().for_each(|x| *x *= s);
        }
        let (mut pairs, mut pair) = (vec![], Vec::with_capacity(nl * ne));
        for id in (0..nl).flat_map(|l| (0..ne).map(move |e| (l, e))) {
            let t = types(m, id);
            pair.push(pairs.iter().position(|&p| p == t).unwrap_or(pairs.len()) as u8);
            if pair[pair.len() - 1] as usize == pairs.len() {
                pairs.push(t);
            }
        }
        Ok(Trader { most, m, arena, on_cpu, lent, helper: Helper::new(m, arena)?, stage: Stage::Idle, room: [first, first + r[0], first + r[0] + r[1]], step: r.iter().sum(), pairs, pair, kinds, used, lane, left: vec![] })
    }

    /// The next trades, and their reads begun
    fn choose(&mut self, stores: [Option<&GpuExperts>; 2]) {
        let (nl, ne) = (self.m.cfg.n_layers, self.m.cfg.n_experts);
        let new: Vec<f64> = self.lent.decoded.iter().map(|c| c.swap(0, Relaxed) as f64).collect();
        let tokens = new[..ne].iter().sum::<f64>() / self.m.cfg.top_k as f64;
        let keep = 0.5f64.powf(tokens / HALF_LIFE);
        self.used.iter_mut().zip(&new).for_each(|(u, n)| *u = *u * keep + n);
        // by pair of types: RAM's experts, the stores'
        let mut by: Vec<(Vec<(f64, Id)>, Vec<(f64, Id, usize)>)> = vec![Default::default(); self.pairs.len()];
        for id in (0..nl).flat_map(|l| (0..ne).map(move |e| (l, e))) {
            let i = id.0 * ne + id.1;
            let (u, v) = (self.used[i], &mut by[self.pair[i] as usize]);
            if self.on_cpu.get(id.0, id.1) {
                v.0.push((u, id));
            } else if let Some(g) = (0..2).find(|&g| stores[g].is_some_and(|s| s.has(id.0, id.1))) {
                v.1.push((u, id, g));
            }
        }
        let mut all = vec![];
        for (inn, out) in &mut by {
            // (one that is used too little for any of them)
            let least = out.iter().map(|o| o.0).fold(f64::INFINITY, f64::min);
            inn.retain(|n| n.0 > least * GAIN);
            inn.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            out.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            all.extend(match_up(inn, out, |n, g| self.kinds[g][n.0].contains(&types(self.m, n))));
        }
        all.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        let mut pairs = vec![];
        for (i, &(_, out, inn, gpu)) in all.iter().take(self.most).enumerate() {
            let x = &self.m.layers[out.0].experts[out.1];
            let src: [&'static [u8]; 3] = [x.gate.bytes(), x.up.bytes(), x.down.bytes()];
            let spare = std::array::from_fn(|j| self.room[j] + i * self.step + src[j].as_ptr() as usize % PAGE);
            src.iter().zip(spare).for_each(|(s, to)| self.helper.send(Job::Read(s, to)));
            let home = self.arena.place(inn.0, inn.1).expect("the CPU's expert in the arena");
            pairs.push(Pair { gpu, out, inn, spare, home, landed: false });
        }
        self.stage = if pairs.is_empty() { Stage::Idle } else { Stage::Reading(pairs) };
    }

    /// Before a decode step's lending: whether stage 4 is due (`settle`)
    pub(super) fn tick(&mut self) -> bool {
        let Stage::Copying(_, n) = &mut self.stage else { return false };
        *n += 1;
        *n >= SPARE_AFTER
    }

    /// Stage 4, and the next trades chosen. No tail's upload may be reading the spare room.
    pub(super) fn settle(&mut self, g: &Gpu, stores: [Option<&GpuExperts>; 2]) -> Result<()> {
        self.helper.wait()?;
        let Stage::Copying(pairs, _) = &self.stage else { return Ok(()) };
        let ids: Vec<Id> = pairs.iter().map(|p| p.out).collect();
        pairs.iter().for_each(|p| self.arena.set(p.out.0, p.out.1, Some(p.home)));
        self.relane(g, &ids, stores)?;
        self.choose(stores);
        Ok(())
    }

    /// A prompt has come, its buffers are taken and no tail's upload runs: the time for what a step would wait with
    pub(super) fn prompt(&mut self, g: &Gpu, stores: [Option<&GpuExperts>; 2]) -> Result<()> {
        match self.stage {
            Stage::Copying(..) => self.settle(g, stores),
            Stage::Idle => {
                self.choose(stores);
                Ok(())
            }
            _ => Ok(()),
        }
    }

    /// tokens until `tick` would do something, as `GpuModel::lend_quiet` counts them
    pub(super) fn quiet(&self) -> usize {
        match &self.stage {
            Stage::Copying(_, n) => SPARE_AFTER.saturating_sub(n + 1),
            _ => usize::MAX,
        }
    }

    pub(super) fn advance(&mut self, tokens: usize) {
        if let Stage::Copying(_, n) = &mut self.stage {
            *n += tokens;
        }
    }

    /// At a re-pick of the tails: stage 2's trades by GPU, their leaving experts the CPU's from now on; `ready`: both tails can
    /// take them. None were chosen: they are now, for the next one.
    pub(super) fn begin(&mut self, stores: [Option<&GpuExperts>; 2], ready: bool) -> Result<[Vec<(Trade, crate::experts::RawExpert<'static>)>; 2]> {
        let mut out = [vec![], vec![]];
        match std::mem::replace(&mut self.stage, Stage::Idle) {
            Stage::Idle => self.choose(stores),
            Stage::Reading(pairs) if ready => {
                if let Err(e) = self.helper.wait() {
                    eprintln!("warning: {e}: no more trades");
                    self.stage = Stage::Off;
                    return Ok(out);
                }
                for p in &pairs {
                    self.arena.set(p.out.0, p.out.1, Some(p.spare));
                    self.on_cpu.set(p.out.0, p.out.1, true);
                    let ([gate, up, down], (gu, dn)) = (self.arena.get(p.inn.0, p.inn.1).expect("the entering expert in the arena"), types(self.m, p.inn));
                    out[p.gpu].push((Trade { out: p.out, inn: p.inn }, crate::experts::RawExpert { gate, up, down, gu, dn }));
                }
                self.left = pairs.iter().map(|p| p.out).collect();
                if std::env::var_os("LUMA_VRAM_LOG").is_some() {
                    eprintln!("trades: {} experts of GPU0 and {} of GPU1 for the CPU's", out[0].len(), out[1].len());
                }
                self.stage = Stage::Uploading(pairs);
            }
            s => self.stage = s,
        }
        Ok(out)
    }

    /// the entering experts of a trade under way: no tail's
    pub(super) fn entering(&self) -> Vec<Id> {
        match &self.stage {
            Stage::Uploading(p) => p.iter().map(|p| p.inn).collect(),
            _ => vec![],
        }
    }

    /// Stage 2's leaving experts to the lane, once; stage 3 for the GPUs whose store has its entering experts now
    pub(super) fn land(&mut self, g: &Gpu, stores: [Option<&GpuExperts>; 2]) -> Result<()> {
        let Stage::Uploading(pairs) = &mut self.stage else { return Ok(()) };
        let mut ids = std::mem::take(&mut self.left);
        for p in pairs.iter_mut().filter(|p| !p.landed && stores[p.gpu].is_some_and(|s| s.has(p.inn.0, p.inn.1))) {
            self.on_cpu.set(p.inn.0, p.inn.1, false);
            self.arena.set(p.inn.0, p.inn.1, None);
            p.landed = true;
            ids.push(p.inn);
            let x = &self.m.layers[p.out.0].experts[p.out.1];
            for ((from, to), len) in p.spare.into_iter().zip(p.home).zip([x.gate.bytes().len(), x.up.bytes().len(), x.down.bytes().len()]) {
                self.helper.send(Job::Copy { from, to, len });
            }
        }
        let all = pairs.iter().all(|p| p.landed);
        if !ids.is_empty() {
            self.relane(g, &ids, stores)?;
        }
        if all && let Stage::Uploading(pairs) = std::mem::replace(&mut self.stage, Stage::Idle) {
            self.stage = Stage::Copying(pairs, 0);
        }
        Ok(())
    }

    /// the lane's table for `ids`, whose places changed
    fn relane(&mut self, g: &Gpu, ids: &[Id], stores: [Option<&GpuExperts>; 2]) -> Result<()> {
        let Some((tab, at, dev)) = self.lane.as_mut() else { return Ok(()) };
        for &(l, e) in ids {
            let i = (l * self.m.cfg.n_experts + e) * 3;
            tab[i..i + 3].copy_from_slice(&lane_entry(self.m, self.arena, *dev, stores[1].is_some_and(|s| s.has(l, e)), (l, e)));
        }
        g.htod_sync(*at, tab)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trades_pair_the_most_used_with_the_least() {
        let inn = [(9.0, (0, 1)), (8.0, (1, 1)), (3.0, (2, 1)), (0.1, (3, 1))];
        let out = [(1.0, (0, 9), 0), (2.0, (1, 9), 1), (2.5, (2, 9), 0)];
        let v = match_up(&inn, &out, |_, _| true);
        // 3.0 is not 1.5 times 2.5
        assert_eq!(v, vec![(8.0, (0, 9), (0, 1), 0), (6.0, (1, 9), (1, 1), 1)]);
        // layer 0 takes these types on GPU1 only
        let v = match_up(&inn, &out, |n, g| n.0 != 0 || g == 1);
        assert_eq!(v, vec![(7.0, (1, 9), (0, 1), 1), (7.0, (0, 9), (1, 1), 0)]);
        assert!(match_up(&inn, &out, |_, _| false).is_empty());
    }
}
