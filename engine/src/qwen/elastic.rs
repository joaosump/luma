//! [qwen4exp] Elastic attention caches (`Opts::kv_elastic`): the full-attention layers' K / V cells and raw indexer
//! keys (kc, vc, kraw: 15 of the 17 KB a position takes) are reserved virtual addresses with only the positions in use
//! mapped, and the VRAM of the rest holds more experts (the reserve: the ranking past the store's budget). A sequence
//! that needs more cells takes granules from the reserve's coldest end (those experts go back to the CPU); `kv_shrink`
//! gives them back (the experts refilled from the arena). At 262,144 cells the store's budget is what the full caches
//! leave, so a short sequence runs with ~3.3 GB more experts and a full one exactly as before.
//!
//! Granules move only between passes (the caller's request boundaries): the tier is parked first (its regions are the
//! loaded slots, the reserve's included, `Hybrid::init_occ`), and every expert in a granule that leaves is evicted.
use super::QwenGpu;
use crate::gpu::{Buf, Gpu, VmGranule, VmRange};
use anyhow::{Context, Result, bail, ensure};
use std::sync::atomic::Ordering;

pub(crate) struct Elastic {
    /// per array: its range, its heads ([heads][cap][row] blocks) and row bytes
    arrays: Vec<(VmRange, usize, usize)>,
    cap: usize,
    /// positions mapped in every array, and the fewest kept
    mapped: usize,
    floor: usize,
    gran: usize,
    /// the reserve (made at the first `kv_grow`, or by a server's warm-up): its range and per granule the experts
    /// planned there (layer, expert, address), placed in the load's ranking past the budget
    reserve: Option<VmRange>,
    plan: Vec<Vec<(usize, usize, u64)>>,
    stage: Option<Buf>,
}

impl Elastic {
    pub(crate) fn new(g: &Gpu, cap: usize, floor: usize) -> Result<Elastic> {
        Ok(Elastic { arrays: vec![], cap, mapped: floor.min(cap), floor: floor.min(cap), gran: g.vm_granule()?, reserve: None, plan: vec![], stage: None })
    }

    /// A position-indexed array of `heads` blocks of cap rows of `row` bytes, the first `mapped` positions of each mapped
    /// (zeroed): a view for the kernels
    pub(crate) fn array(&mut self, g: &Gpu, heads: usize, row: usize) -> Result<Buf> {
        ensure!((self.cap * row).is_multiple_of(self.gran) && self.gran.is_multiple_of(row), "elastic KV: {} cells of {row} bytes are not whole {} byte granules", self.cap, self.gran);
        let mut r = g.vm_reserve(heads * self.cap * row)?;
        for i in Self::granules(heads, self.cap, row, self.gran, 0, self.mapped) {
            let gr = g.vm_create(self.gran)?.context("elastic KV: no VRAM for the first cells")?;
            r.map(i, gr)?;
            g.memset(r.ptr + (i * self.gran) as u64, self.gran)?;
        }
        let b = Buf::view(r.ptr, r.bytes);
        self.arrays.push((r, heads, row));
        Ok(b)
    }

    /// the granule offsets that hold positions [a, b) of every head
    fn granules(heads: usize, cap: usize, row: usize, gran: usize, a: usize, b: usize) -> Vec<usize> {
        let per = gran / row;
        (0..heads).flat_map(|h| (a / per..b.div_ceil(per)).map(move |i| h * cap * row / gran + i)).collect()
    }

    /// positions mapped, and the capacity
    pub(crate) fn mapped(&self) -> (usize, usize) {
        (self.mapped, self.cap)
    }

    /// positions per granule step: a whole granule of every array. Rows are powers of two dividing the granule (`array`),
    /// so the largest count is a multiple of every other, and a shrink to a step never unmaps a granule that still holds
    /// cells below it (the smallest count did: with f16 K / V rows of 512 bytes, the 256-byte indexer keys' granules of
    /// 8,192 positions were cut at 4,096, live cells and all)
    fn step(&self) -> usize {
        step_of(self.gran, self.arrays.iter().map(|a| a.2))
    }
}

fn step_of(gran: usize, rows: impl Iterator<Item = usize>) -> usize {
    rows.map(|row| gran / row).max().unwrap_or(gran / 256)
}

impl QwenGpu<'_> {
    /// [server] The elastic caches' positions mapped and capacity (None: fixed caches)
    pub fn kv_mapped(&self) -> Option<(usize, usize)> {
        self.elastic.as_ref().map(|e| e.mapped())
    }

    /// VRAM the elastic caches may still claim beyond their reserve's granules (0: fixed caches): what other buffers
    /// must leave free (the batched prefill's are sized without it, `Prefill::new`)
    pub fn kv_pending_bytes(&self) -> usize {
        let Some(el) = self.elastic.as_ref() else { return 0 };
        let unmapped: usize = el.arrays.iter().map(|(r, _, _)| r.len() - r.mapped()).sum();
        unmapped.saturating_sub(el.reserve.as_ref().map_or(0, |r| r.mapped())) * el.gran
    }

    /// [server] Every elastic cache mapped for at least `positions` cells (granules taken from the reserve's coldest end,
    /// its experts evicted); the reserve made and filled at the first call. No pass may be running.
    pub fn kv_grow(&mut self, positions: usize) -> Result<()> {
        if self.elastic.is_none() {
            return Ok(());
        }
        self.kv_reserve()?;
        let el = self.elastic.as_ref().unwrap();
        let step = el.step();
        let target = positions.max(el.floor).min(el.cap).next_multiple_of(step).min(el.cap);
        if target <= el.mapped {
            return Ok(());
        }
        let t0 = std::time::Instant::now();
        let need: Vec<(usize, usize)> = el
            .arrays
            .iter()
            .enumerate()
            .flat_map(|(a, (r, heads, row))| Elastic::granules(*heads, el.cap, *row, el.gran, el.mapped, target).into_iter().filter(|&i| !r.is_mapped(i)).map(move |i| (a, i)))
            .collect();
        self.tier_restore()?;
        self.g.sync_all()?;
        let (grans, evicted) = self.reserve_take(need.len())?;
        let el = self.elastic.as_mut().unwrap();
        for (&(a, i), gr) in need.iter().zip(grans) {
            let r = &mut el.arrays[a].0;
            r.map(i, gr)?;
            self.g.memset(r.ptr + (i * el.gran) as u64, el.gran)?;
        }
        let from = el.mapped;
        el.mapped = target;
        self.g.sync()?;
        eprintln!(
            "qwen: KV cells {from} -> {target} of {} ({} granules from the reserve, {evicted} experts to the CPU) in {:.0} ms",
            el.cap,
            need.len(),
            t0.elapsed().as_secs_f64() * 1e3
        );
        Ok(())
    }

    /// The reserve and the batched prefill's own buffers, if not made yet (`kv_grow`'s first call, or a server's
    /// warm-up at load: `QwenGpu::warm`). No pass may be running.
    pub(super) fn kv_reserve(&mut self) -> Result<()> {
        if self.elastic.as_ref().is_some_and(|e| e.reserve.is_none()) {
            self.tier_restore()?;
            self.g.sync_all()?;
            self.reserve_init()?;
        }
        Ok(())
    }

    /// [server] The elastic caches mapped for `positions` cells (at least the floor) if more are: the granules past them
    /// back to the reserve and its experts refilled. Cells past `positions` lose what they held. No pass may be running.
    pub fn kv_shrink(&mut self, positions: usize) -> Result<()> {
        let Some(el) = self.elastic.as_ref() else { return Ok(()) };
        if el.reserve.is_none() {
            return Ok(());
        }
        let step = el.step();
        let target = positions.max(el.floor).min(el.cap).next_multiple_of(step).min(el.cap);
        if target >= el.mapped {
            return Ok(());
        }
        let t0 = std::time::Instant::now();
        self.tier_restore()?;
        self.g.sync_all()?;
        let el = self.elastic.as_mut().unwrap();
        let mut grans = vec![];
        for (r, heads, row) in el.arrays.iter_mut() {
            for i in Elastic::granules(*heads, el.cap, *row, el.gran, target, el.mapped) {
                if r.is_mapped(i) {
                    grans.push(r.unmap(i)?);
                }
            }
        }
        let (from, n) = (el.mapped, grans.len());
        el.mapped = target;
        let placed = self.reserve_give(grans)?;
        eprintln!("qwen: KV cells {from} -> {target} ({n} granules to the reserve, {placed} experts back) in {:.0} ms", t0.elapsed().as_secs_f64() * 1e3);
        Ok(())
    }

    /// The reserve: exactly the granules the unmapped cells take (so `kv_grow` never needs fresh VRAM), made after the
    /// batched prefill's own buffers (sized as if the caches were mapped: q245's buffers grew into the cells' VRAM and
    /// left the reserve 479 granules short, so 205K-token requests failed); the load's ranking past the store's budget
    /// placed in them (each expert inside one granule) from the registered arena, resident like the store's own.
    fn reserve_init(&mut self) -> Result<()> {
        let t0 = std::time::Instant::now();
        self.prefill_default_buffers()?;
        if self.hyb.as_ref().is_some_and(|h| h.pinned.get().is_none_or(|p| !p.whole)) {
            // the fills read the arena by DMA: register it whole, as the tier does
            let (nl, ne) = (self.c.n_layers, self.c.n_experts);
            let hy = self.hyb.as_mut().unwrap();
            if hy.pinned.get().is_some() {
                self.g.sync_all()?;
                drop(hy.pinned.take());
            }
            let p = super::prefill::Pinned::new(&self.g, self.gg, hy, nl, ne, true)?;
            let _ = hy.pinned.set(p);
        }
        let has_cpu = self.hyb.as_ref().is_some_and(|h| h.n_resident < self.c.n_layers * self.c.n_experts);
        let n_attn = self.kblk_layers();
        let el = self.elastic.as_mut().unwrap();
        let mut n: usize = el.arrays.iter().map(|(r, _, _)| r.len() - r.mapped()).sum();
        // [QW-S33] Dropping per-position `kraw` frees VRAM for all-resident models (Qwen4-35B-A3B: +1.15 GiB at
        // 524K). On hybrid models that still have CPU experts (Qwen3.8-Flash-Next), keep the freed `kraw` granules in
        // the reserve so low-context expert placement stays identical and full-context retains those extra GPU experts.
        if has_cpu {
            n += n_attn * ((el.cap - el.mapped) * self.c.idx_dim * 2 / el.gran);
        }
        let mut res = self.g.vm_reserve(n * el.gran)?;
        for k in 0..n {
            let gr = self.g.vm_create(el.gran)?.with_context(|| format!("elastic KV: no VRAM for granule {k} of the {n} the caches can grow into"))?;
            res.map(k, gr)?;
        }
        let made = n;
        let ne = self.c.n_experts;
        let hy = self.hyb.as_mut().context("elastic KV: needs the hybrid expert path")?;
        let mut plan: Vec<Vec<(usize, usize, u64)>> = vec![vec![]; res.len()];
        let (mut k, mut used) = (0, 0usize);
        for &(l, e) in &hy.ext_rank {
            if k >= made {
                break;
            }
            let nb = hy.need(l).next_multiple_of(512);
            if hy.resident[l * ne + e] || nb > el.gran {
                continue;
            }
            if used + nb > el.gran {
                k += 1;
                used = 0;
                if k >= made {
                    break;
                }
            }
            plan[k].push((l, e, res.ptr + (k * el.gran + used) as u64));
            used += nb;
        }
        let max = (0..self.c.n_layers).map(|l| hy.need(l)).max().unwrap_or(256);
        let stage = self.g.alloc(max)?;
        el.reserve = Some(res);
        el.plan = plan;
        let placed = Self::reserve_fill(&self.g, hy, &stage, ne, &el.plan, 0..made)?;
        el.stage = Some(stage);
        eprintln!(
            "qwen: elastic KV: {} of {} cells mapped; the reserve's {made} granules ({:.2} GiB) hold {placed} more experts ({:.1} s)",
            el.mapped,
            el.cap,
            (made * el.gran) as f64 / (1u64 << 30) as f64,
            t0.elapsed().as_secs_f64()
        );
        Ok(())
    }

    /// The planned experts of reserve granules `ks` that are not resident (the tier may have put one elsewhere) filled
    /// into their slots and made resident (loaded slots for the tier); the tables uploaded. Returns how many.
    fn reserve_fill(g: &Gpu, hy: &mut super::Hybrid, stage: &Buf, ne: usize, plan: &[Vec<(usize, usize, u64)>], ks: std::ops::Range<usize>) -> Result<usize> {
        let mut placed = 0;
        for k in ks {
            for &(l, e, a) in &plan[k] {
                let i = l * ne + e;
                if hy.resident[i] {
                    continue;
                }
                hy.fill(g, stage.ptr, false, a, l, e, (0, i32::MAX))?;
                hy.resident[i] = true;
                hy.init_res[i] = true;
                hy.shared.resident[i].store(true, Ordering::SeqCst);
                hy.shared.from[i].store(0, Ordering::SeqCst);
                hy.shared.to[i].store(i32::MAX, Ordering::SeqCst);
                hy.init_occ.push(((l, e), a));
                let nb = hy.need(l);
                if let Some(t) = hy.tier.as_mut() {
                    t.caps.insert(a, nb);
                }
                hy.n_resident += 1;
                placed += 1;
            }
        }
        hy.init_occ.sort_unstable();
        hy.store.as_mut().context("elastic KV: no expert store")?.upload_tables(g)?;
        Ok(placed)
    }

    /// n granules for the caches: the reserve's highest mapped ones, every expert in them evicted (fresh VRAM once the
    /// reserve is empty). Returns them and how many experts left.
    fn reserve_take(&mut self, n: usize) -> Result<(Vec<VmGranule>, usize)> {
        let ne = self.c.n_experts;
        let el = self.elastic.as_mut().unwrap();
        let hy = self.hyb.as_mut().context("elastic KV: needs the hybrid expert path")?;
        let res = el.reserve.as_mut().context("elastic KV: no reserve")?;
        let (mut out, mut evicted) = (vec![], 0);
        let occ: Vec<((usize, usize), u64)> = hy.store.as_ref().map(|s| s.occupancy().into_iter().collect()).unwrap_or_default();
        while out.len() < n {
            let Some(k) = (0..res.len()).rev().find(|&k| res.is_mapped(k)) else {
                match self.g.vm_create(el.gran)? {
                    Some(gr) => {
                        out.push(gr);
                        continue;
                    }
                    None => bail!("elastic KV: no VRAM for {n} more granules of cells"),
                }
            };
            let (lo, hi) = (res.ptr + (k * el.gran) as u64, res.ptr + ((k + 1) * el.gran) as u64);
            // whatever the store holds there (the plan's experts, or ones the tier put in their slots)
            for &((l, e), a) in &occ {
                if a < hi && a + hy.need(l) as u64 > lo && hy.store.as_ref().unwrap().has(l, e) {
                    hy.store.as_mut().unwrap().remove(l, e)?;
                    let i = l * ne + e;
                    hy.resident[i] = false;
                    hy.shared.resident[i].store(false, Ordering::SeqCst);
                    hy.n_resident -= 1;
                    evicted += 1;
                }
            }
            for &(l, e, a) in &el.plan[k] {
                hy.init_res[l * ne + e] = false;
                if let Some(t) = hy.tier.as_mut() {
                    t.caps.remove(&a);
                }
            }
            hy.init_occ.retain(|&(_, a)| a < lo || a >= hi);
            out.push(res.unmap(k)?);
        }
        hy.store.as_mut().context("elastic KV: no expert store")?.upload_tables(&self.g)?;
        Ok((out, evicted))
    }

    /// [QW-P21] The reserve's first `bytes` (whole granules from its start) as a carve for the batched prefill's
    /// buffers, if they are all mapped (no cells took them: `reserve_take` takes from the top) and hold nothing: no
    /// expert planned there and none the store or the tier put there. None otherwise. Granules move only between
    /// passes, so the answer holds for the next prefill.
    pub(super) fn reserve_carve(&self, bytes: usize) -> Option<u64> {
        let el = self.elastic.as_ref()?;
        let res = el.reserve.as_ref()?;
        let n = bytes.div_ceil(el.gran);
        if n > res.len() || !(0..n).all(|k| res.is_mapped(k) && el.plan[k].is_empty()) {
            return None;
        }
        let (lo, hi) = (res.ptr, res.ptr + (n * el.gran) as u64);
        let hy = self.hyb.as_ref()?;
        if let Some(st) = hy.store.as_ref() {
            if st.occupancy().iter().any(|(&(l, _), &a)| a < hi && a + hy.need(l) as u64 > lo) {
                return None;
            }
        }
        if hy.tier.as_ref().is_some_and(|t| t.caps.keys().any(|&a| a >= lo && a < hi)) {
            return None;
        }
        Some(lo)
    }

    /// granules back to the reserve's lowest unmapped offsets (extras released), their planned experts refilled
    fn reserve_give(&mut self, grans: Vec<VmGranule>) -> Result<usize> {
        let ne = self.c.n_experts;
        let el = self.elastic.as_mut().unwrap();
        let res = el.reserve.as_mut().context("elastic KV: no reserve")?;
        let (mut lo, mut hi) = (usize::MAX, 0);
        let mut it = grans.into_iter();
        for k in 0..res.len() {
            if res.is_mapped(k) {
                continue;
            }
            let Some(gr) = it.next() else { break };
            res.map(k, gr)?;
            (lo, hi) = (lo.min(k), hi.max(k + 1));
        }
        if lo >= hi {
            return Ok(0);
        }
        let hy = self.hyb.as_mut().context("elastic KV: needs the hybrid expert path")?;
        let stage = el.stage.as_ref().context("elastic KV: no stage")?;
        let placed = Self::reserve_fill(&self.g, hy, stage, ne, &el.plan, lo..hi)?;
        self.g.sync()?;
        Ok(placed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every shrink target leaves mapped each granule that holds a cell in use, K / V rows int8 (256 bytes) or f16 (512)
    /// beside the indexer keys' 256.
    #[test]
    fn shrink_keeps_the_cells_in_use() {
        let (gran, cap): (usize, usize) = (2 << 20, 262_144);
        for kv_row in [256, 512] {
            let rows = [kv_row, kv_row, 256];
            let step = step_of(gran, rows.iter().copied());
            for positions in (1..cap).step_by(1021) {
                let target = positions.next_multiple_of(step).min(cap);
                for row in rows {
                    let first = Elastic::granules(1, cap, row, gran, target, cap).first().map_or(cap, |&i| i * (gran / row));
                    assert!(first >= positions, "{kv_row}-byte K / V: {positions} cells in use, the {row}-byte array unmapped from {first}");
                    // and frees what lies a step beyond them
                    assert!(first < positions + step, "{kv_row}-byte K / V: {positions} cells in use, the {row}-byte array kept up to {first} (step {step})");
                }
            }
        }
    }
}
