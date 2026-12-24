//! LUMA_PF_CHUNK_ADAPT: where a long prompt is cut into chunks, and buffers carved for them from the prefill slab.
//!
//! A chunk streams every expert that is not on a GPU once, so fewer chunks are faster. The slab decides how long one may be,
//! and both of its other users grow with the context a chunk reaches: the KV cache takes its memory from the slab's end
//! (LUMA_KV_ELASTIC), the indexer's scores from the buffers' share. So the buffers are carved for a stretch of chunks, for the
//! context at its end, and carved again where the next chunks need others.
use super::*;

/// the chunk sizes from `base` (`--chunk`) to `adapt`, ascending: every multiple of 8,192 rows between them
fn ladder(base: usize, adapt: usize) -> impl DoubleEndedIterator<Item = usize> + Clone {
    std::iter::once(base).chain((base / 8192 + 1..adapt.div_ceil(8192)).map(|i| i * 8192)).chain((adapt > base).then_some(adapt))
}

/// Chunk ends for `total` tokens: the fewest chunks when the one ending at `e` may have up to `cap(e)` rows, the first of them
/// as short as the count allows from `first` on (in steps of `sub`): it alone waits for its Engram rows, the later chunks' are
/// read meanwhile. The last holds the decoder cone or all.
fn cut(total: usize, first: usize, sub: usize, cone: usize, cap: &mut dyn FnMut(usize) -> Result<usize>) -> Result<Vec<usize>> {
    let mut fill = |mut at: usize| -> Result<Vec<usize>> {
        let mut ends = vec![];
        while at < total {
            let mut t = cap((at + 1).min(total))?;
            loop {
                let c = cap((at + t).min(total))?;
                if c >= t {
                    break;
                }
                t = c;
            }
            let e = (at + t).min(total);
            at = if e < total && total - e < cone { total.saturating_sub(cone).max(at + 1) } else { e };
            ends.push(at);
        }
        Ok(ends)
    };
    let most = fill(0)?;
    if most.len() > 1 {
        for f in (first.max(1)..most[0]).step_by(sub.max(1)) {
            let rest = fill(f)?;
            if rest.len() < most.len() {
                return Ok([vec![f], rest].concat());
            }
        }
    }
    Ok(most)
}

/// LUMA_PF_FIRST: the shortest first chunk of a prompt that takes several (default 16,384 rows)
fn first_rows() -> usize {
    static V: std::sync::LazyLock<usize> = std::sync::LazyLock::new(|| std::env::var("LUMA_PF_FIRST").ok().and_then(|v| v.parse().ok()).unwrap_or(16384));
    *V
}

/// a part of a prompt and its chunks' ends (`GpuModel::chunk_ends`)
#[derive(Default)]
pub(super) struct Plan {
    base: usize,
    ends: Vec<usize>,
}

impl GpuModel<'_> {
    /// Whether prompts' chunks are sized to the prompt (LUMA_PF_CHUNK_ADAPT), so that two prompts sharing a prefix may cut
    /// it at different places
    pub fn chunks_vary(&self) -> bool {
        self.lanes.is_empty() && self.pb_slab.is_some() && self.lend.as_ref().is_some_and(|l| pf_chunk_adapt() > l.tmax)
    }

    /// a text prompt's rows as bf16: about twice the chunk in the same memory
    fn chunk_narrow(&self) -> bool {
        prefill::pf_narrow() && self.images.is_empty() && self.embed_bf16
    }

    /// the prefill slab's bytes once the KV cache holds `pos` positions
    fn slab_at(&self, pos: usize) -> usize {
        match self.elastic_kv.as_ref() {
            None => self.pb_slab.as_ref().map_or(0, |b| b.bytes),
            Some(ek) => {
                let all = ek.pb_vm.mapped() + ek.kv.iter().map(|b| b.mapped).sum::<usize>();
                (all - ek.kv.iter().map(|b| b.granules(pos, ek.gran).max(b.mapped)).sum::<usize>()) * ek.gran
            }
        }
    }

    /// the positions the indexer's buffers of a chunk that ends at `pos` hold
    fn score_ctx(&self, pos: usize) -> usize {
        pos.next_multiple_of(1 << 16).min(self.max_ctx).max(1 << 16)
    }

    /// the most rows (of `ladder`) a chunk that ends at position `pos` may have; `--chunk` always fits
    fn chunk_cap(&mut self, pos: usize) -> Result<usize> {
        let (slab, ctx, narrow) = (self.slab_at(pos), self.score_ctx(pos), self.chunk_narrow());
        let Some(base) = self.lend.as_ref().map(|l| l.tmax) else { bail!("chunks sized to the prompt need LUMA_LEND") };
        for t in ladder(base, pf_chunk_adapt()).rev().filter(|&t| t > base) {
            let need = match self.chunk_bytes.get(&(t, ctx, narrow)) {
                Some(&b) => b,
                None => {
                    let b = PrefillBufs::extent(&self.g, self.m, t, self.max_ctx, ctx, narrow)?;
                    self.chunk_bytes.insert((t, ctx, narrow), b);
                    b
                }
            };
            if need <= slab {
                return Ok(t);
            }
        }
        Ok(base)
    }

    /// The ends (offsets from position `base`) of the chunks a part of `total` tokens from there is prefilled in, buffers `pb`
    pub fn chunk_ends(&mut self, pb: &PrefillBufs, base: usize, total: usize) -> Result<&[usize]> {
        if self.chunk_plan.base != base || self.chunk_plan.ends.last() != Some(&total) {
            let (cone, sized, t) = (self.cone(), self.sized(), pb.tmax);
            let first = if sized { first_rows() } else { usize::MAX };
            let ends = cut(total, first, pb.sub, cone, &mut |e| if sized { self.chunk_cap(base + e) } else { Ok(t) })?;
            self.chunk_plan = Plan { base, ends };
        }
        Ok(&self.chunk_plan.ends)
    }

    /// whether the prompt being read has buffers of `size_pb` (`take_pb_for`)
    fn sized(&self) -> bool {
        self.lend.as_ref().is_some_and(|l| l.adapt_saved.is_some())
    }

    /// LUMA_PF_CHUNK_ADAPT: `pb` (`take_pb`'s), or in its place buffers sized to a prompt of `n` tokens when that may have
    /// longer chunks than `--chunk`
    pub(super) fn size_pb(&mut self, pb: PrefillBufs, n: usize) -> Result<PrefillBufs> {
        self.chunk_plan = Plan::default();
        // (what fits only shrinks with the position)
        if !self.chunks_vary() || n <= pb.tmax || self.chunk_cap(self.pos + n.min(pb.tmax + 8192))? <= pb.tmax {
            self.ensure_kv(self.pos + n)?;
            return Ok(pb);
        }
        let (base, cone, sub) = (self.pos, self.cone(), pb.sub);
        self.lend.as_mut().expect("chunks_vary").adapt_saved = Some(pb);
        let ends = cut(n, first_rows(), sub, cone, &mut |e| self.chunk_cap(base + e))?;
        self.chunk_plan = Plan { base, ends };
        self.carve(0)
    }

    /// buffers for the planned chunk `i` and as many after it as the same ones serve, and the KV memory those reach
    fn carve(&mut self, i: usize) -> Result<PrefillBufs> {
        let base_rows = self.lend.as_ref().expect("size_pb").tmax;
        let (base, ends) = (self.chunk_plan.base, self.chunk_plan.ends.clone());
        let (mut rows, mut pos) = (0, 0);
        for j in i..ends.len() {
            let n = ends[j] - if j > 0 { ends[j - 1] } else { 0 };
            let t = ladder(base_rows, pf_chunk_adapt()).find(|&t| t >= n).unwrap_or(n).max(rows);
            if j > i && self.chunk_cap(base + ends[j])? < t {
                break;
            }
            (rows, pos) = (t, base + ends[j]);
        }
        self.g.sync_all()?;
        self.ensure_kv(pos)?;
        let (slab_ptr, slab_bytes) = self.pb_slab.as_ref().map(|s| (s.ptr, s.bytes)).expect("chunks_vary");
        let (ctx, narrow) = (self.score_ctx(pos), self.chunk_narrow());
        let pb = self.g.with_carve(slab_ptr, slab_bytes, || {
            let mut p = PrefillBufs::new(&self.g, self.m, rows, self.max_ctx, ctx, narrow)?;
            p.slab_end = self.g.alloc(1).map(|b| b.ptr).unwrap_or(slab_ptr + slab_bytes as u64);
            Ok(p)
        })?;
        if std::env::var_os("LUMA_VRAM_LOG").is_some() {
            eprintln!("prefill buffers: {rows} rows to position {pos}, {:.2} of {:.2} GB", (pb.slab_end - slab_ptr) as f64 / 1e9, slab_bytes as f64 / 1e9);
        }
        Ok(pb)
    }

    /// Before the chunk [s0, e) of the part from `base`: `pb` carved again when it is too small for it
    pub(super) fn fit_pb(&mut self, pb: &mut PrefillBufs, base: usize, s0: usize, e: usize) -> Result<()> {
        if self.sized() && (pb.tmax < e - s0 || pb.score_ctx < self.score_ctx(base + e)) {
            let i = self.chunk_plan.ends.iter().position(|&x| x == e).unwrap_or(0);
            *pb = self.carve(i)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const K: usize = 1024;

    fn plan(total: usize, first: usize, cap: impl Fn(usize) -> usize) -> Vec<usize> {
        let ends = cut(total, first, 2 * K, 2432, &mut |e| Ok(cap(e))).unwrap();
        assert_eq!(ends.last(), Some(&total));
        let mut s = 0;
        for (i, &e) in ends.iter().enumerate() {
            assert!(e > s && e - s <= cap(e), "chunk {i} of {ends:?}");
            s = e;
        }
        assert!(ends.len() == 1 || total - ends[ends.len() - 2] >= 2432, "the cone in one chunk: {ends:?}");
        ends
    }

    #[test]
    fn sizes() {
        assert_eq!(ladder(16 * K, 48 * K).collect::<Vec<_>>(), [16 * K, 24 * K, 32 * K, 40 * K, 48 * K]);
        assert_eq!(ladder(16 * K, 0).collect::<Vec<_>>(), [16 * K]);
        assert_eq!(ladder(10_000, 20_000).collect::<Vec<_>>(), [10_000, 16_384, 20_000]);
    }

    #[test]
    fn one_chunk_when_it_fits() {
        assert_eq!(plan(48 * K, 16 * K, |_| 48 * K), [48 * K]);
        assert_eq!(plan(5, 16 * K, |_| 48 * K), [5]);
    }

    #[test]
    fn a_short_first_chunk() {
        // two chunks either way: the first as short as allowed, on the pass grid
        assert_eq!(plan(57_820, 16 * K, |_| 48 * K), [16 * K, 57_820]);
        // the second would be too long behind 16K: the shortest that keeps two
        assert_eq!(plan(90_000, 16 * K, |_| 48 * K), [40 * K, 90_000]);
        // no room to shorten: as many as filled ones
        assert_eq!(plan(3 * 48 * K, 16 * K, |_| 48 * K), [48 * K, 96 * K, 144 * K]);
        assert_eq!(plan(57_820, usize::MAX, |_| 48 * K), [48 * K, 57_820]);
    }

    #[test]
    fn chunks_shrink_with_the_context() {
        let cap = |e: usize| if e <= 400 * K { 48 * K } else if e <= 700 * K { 40 * K } else { 24 * K };
        let ends = plan(1000 * K, 16 * K, cap);
        assert!(ends.len() <= 29, "{} chunks", ends.len());
        assert!(ends[0] < 48 * K);
    }

    #[test]
    fn the_cone_stays_whole() {
        // 100 tokens behind the last full chunk: it gives rows to the last one
        assert_eq!(plan(32 * K + 100, usize::MAX, |_| 16 * K), [16 * K, 32 * K + 100 - 2432, 32 * K + 100]);
    }
}
