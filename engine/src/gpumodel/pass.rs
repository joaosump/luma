//! Several decode tokens in one pass: `pass` feeds a token and the drafts behind it at once, `pass_commit` keeps the ones
//! that turned out right, as if only they had been fed. Every row is computed as its own one-token step computes it (the
//! same values summed in the same order: the same bits), but each weight matrix, and each expert the rows share, is read
//! once for all of them. The server drafts from text that repeats (server/draft.rs).
//!
//! What a layer writes for tokens that may be dropped again: the KV ring (staged separately, `pass_ring_store`),
//! compressed rows and index keys (past the counts, which `pass_commit` sets), a pair compressor's carried half (kept in
//! `ck` / `cs` until then), the picks the adaptive tail and LUMA_ROUTE_COUNTS count (`handoff::PassPicks`). The schedule
//! of the tail's switch-ins and KV growth counts tokens: a pass never runs past the next one (`lend_quiet`).
use super::*;
use crate::handoff;

pub use crate::server::draft::PASS_T;

/// LUMA_DRAFT (read once; default on, 0 off): buffers for several-token passes, and the server's drafts. `idle`: the
/// buffers alone, so replies can be compared on the same expert placement
pub fn draft_on() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| !std::env::var("LUMA_DRAFT").is_ok_and(|v| v == "0"));
    *ON
}

/// What a pass leaves on the host for each row
#[derive(Clone, Copy)]
pub enum RowPost {
    /// its logits (`pass_row`)
    Logits,
    /// a token sampled from the whole vocabulary on the GPU, as `step_sample_full` does (`pass_sampled`)
    Sample { inv_t: f64 },
    /// top 128, optionally with the full-vocabulary exponent sum for nucleus sampling
    TopK { inv_t: Option<f64> },
}

/// where the last pass started, for `pass_commit`
pub(super) struct Undo {
    p0: usize,
    t: usize,
    hist: usize,
    /// every layer's compressed rows and index keys
    counts: Vec<(usize, usize)>,
}

/// Disjoint tail of `GpuModel::eng_host`, pinned for the lifetime of the model (including the readers).
struct Staging {
    ptr: *mut u8,
    bytes: usize,
}

pub(super) struct Pass {
    /// one Engram reader per token
    readers: Vec<engram_io::EngramReader>,
    /// pinned f32s: every token's Engram rows, embedding rows, layer 0's mixes, the window table (i32), logits
    host: Staging,
    /// f32s of one token's Engram rows
    eng_n: usize,
    // [PASS_T] rows of what a step has one of
    h: Buf,
    x: Buf,
    a: Buf,
    mix_a: Buf,
    mix_f: Buf,
    qr: Buf,
    q: Buf,
    kv: Buf,
    o: Buf,
    r: Buf,
    lat: Buf,
    /// new index keys, f32
    ik: Buf,
    /// the pair compressors' kv and score rows, [layer in `pairs`][1 + PASS_T][hd]: row 0 the half carried into the pass
    ck: Buf,
    cs: Buf,
    pairs: Vec<usize>,
    iq: Buf,
    iq_codes: (Buf, Buf),
    iw: Buf,
    score: Buf,
    keep: Buf,
    scratch: Buf,
    comp_idx: Buf,
    logits: Buf,
    /// i32 [PASS_T][W] window rows, then the rows' compressed-row counts at ratio 1, then at ratio 2
    tab: Buf,
    /// Engram rows [Engram layer][PASS_T][..] and their projections
    eng: Buf,
    eng_kv: Buf,
    /// the lookahead's router logits
    la: Buf,
    /// Current layer's new KV rows [PASS_T][hd], then each layer's undo rows [layers][PASS_T][hd].
    /// The FFN join waits for pass_ring_store before the next layer reuses the first PASS_T rows.
    win: Buf,
    /// device address of every layer's window buffer (pass_ring_undo)
    rings: Buf,
}

impl Pass {
    /// All device buffers are views of single-slot decode storage. `tiles` is the prefix of attn_part
    /// needed for the pass's sparse attention; small prefills use up to eight rows instead of PASS_T.
    fn new(gm: &mut GpuModel<'_>, m: &'static Model, tiles: usize, logits: Buf) -> Result<Pass> {
        let (g, layers, max_ctx) = (&gm.g, &gm.layers, gm.max_ctx);
        let c = &m.cfg;
        let (t, d, hd) = (PASS_T, c.dim, c.head_dim);
        // Keep the address table at the very end, past even prefill's tiles. The indexer can overlap
        // attention (candidate blocks on aux) so its scores, mask and top-k scratch go *after* the
        // pass's tiles. Prefill may overwrite all three, never the table.
        let part = &gm.attn_part;
        let end = part.bytes - (layers.len() * 8).next_multiple_of(512);
        let rings = g.with_carve(part.ptr + end as u64, part.bytes - end, || g.upload(&layers.iter().map(|l| l.window.ptr).collect::<Vec<_>>()))?;
        let (score, keep, scratch) = g.with_carve(part.ptr + tiles as u64, end - tiles, || {
            Ok((g.alloc(t * max_ctx * 4)?, g.alloc(t * max_ctx.div_ceil(c.cand_block))?, g.alloc(topk_scratch_bytes(c, max_ctx, t))?))
        })?;
        // At long contexts the one-token score buffer holds the pass's activations; at short ones
        // there is more room just past the indexer. A pass never overlaps a step or a prefill.
        let start = scratch.ptr + scratch.bytes as u64;
        let left = (part.ptr + end as u64 - start) as usize;
        let (base, capacity) = if left > gm.score.bytes { (start, left) } else { (gm.score.ptr, gm.score.bytes) };
        let f = |n: usize| g.alloc(n * 4);
        let n_eng = if m.engram.is_some() { c.engram_layers.len() } else { 0 };
        let eng_w = (c.engram_ngram.max(1) - 1) * c.engram_heads * c.engram_dim;
        let eng_n = n_eng * eng_w;
        // The step's reader only writes the first eng_n values. Limit the step's slices to that
        // prefix too; eng_host still owns and unregisters the entire pinned mapping.
        let bytes = t * (eng_n + d + 24 + c.window + 2 + c.vocab) * 4;
        anyhow::ensure!(eng_n * 4 + bytes <= gm.eng_host.bytes, "pass staging exceeds the Engram buffer");
        gm.eng_host.bytes = eng_n * 4;
        let host = Staging { ptr: unsafe { gm.eng_host.host_ptr().add(gm.eng_host.bytes) }, bytes };
        let readers = if n_eng == 0 {
            vec![]
        } else {
            (0..t).map(|j| engram_io::EngramReader::new(m, unsafe { (host.ptr as *mut f32).add(j * eng_n) }, eng_n)).collect::<Result<_>>()?
        };
        let pairs: Vec<usize> = (0..c.n_layers).filter(|&l| layers[l].comp_state.is_some()).collect();
        g.with_carve(base, capacity, || Ok(Pass {
            readers,
            host,
            eng_n,
            h: f(t * c.hc * d)?,
            x: f(t * d)?,
            a: f(t * d)?,
            mix_a: f(t * 24)?,
            mix_f: f(t * 24)?,
            qr: f(t * c.q_lora)?,
            q: f(t * c.n_heads * hd)?,
            kv: f(t * hd)?,
            o: f(t * c.n_heads * hd)?,
            r: f(t * c.o_groups * c.o_lora)?,
            lat: f(t * hd)?,
            ik: f(t * c.idx_dim)?,
            ck: f(pairs.len().max(1) * (t + 1) * hd)?,
            cs: f(pairs.len().max(1) * (t + 1) * hd)?,
            pairs,
            iq: f(t * c.idx_heads * c.idx_dim)?,
            iq_codes: (g.alloc(t * c.idx_heads * c.idx_dim)?, f(t * c.idx_heads * c.idx_dim / 32)?),
            iw: f(t * c.idx_heads)?,
            score,
            keep,
            scratch,
            comp_idx: f(t * c.idx_topk)?,
            logits,
            tab: f(t * (c.window + 2))?,
            eng: f((t * eng_n).max(1))?,
            eng_kv: f((n_eng * t * (c.hc + 1) * d).max(1))?,
            la: f(t * c.n_experts)?,
            win: g.alloc((1 + c.n_layers) * t * hd * 2)?,
            rings,
        }))
    }

    /// `n` pinned 4-byte values from `at`
    #[allow(clippy::mut_from_ref)]
    fn host<T: Copy>(&self, at: usize, n: usize) -> &mut [T] {
        assert!(std::mem::size_of::<T>() == 4 && (at + n) * 4 <= self.host.bytes);
        unsafe { std::slice::from_raw_parts_mut((self.host.ptr as *mut T).add(at), n) }
    }
}

fn i(v: usize) -> Arg {
    Arg::I(v as i32)
}

impl GpuModel<'_> {
    /// At load: the buffers of several-token passes and of their GEMVs, or why this setup runs without them
    pub(super) fn pass_setup(&mut self) -> Result<Option<&'static str>> {
        let (c, max_ctx) = (&self.m.cfg, self.max_ctx);
        let m1s = |l: &DLayer| [&l.q_a, &l.q_b, &l.kv, &l.o_a, &l.o_b, &l.sh_gate, &l.sh_up, &l.sh_down].map(|w| w.m1.as_ref().map(|m| (m.k2, m.batch)));
        // sparse_attn_tile writes [T][ceil((W+K)/32)][heads][hd+2] f32, K <= idx_topk.
        let row = (c.window + c.idx_topk).div_ceil(32) * c.n_heads * (c.head_dim + 2) * 4;
        let tiles = PASS_T * row;
        let aligned = |n: usize| n.next_multiple_of(512);
        let index = aligned(4 * PASS_T * max_ctx) + aligned(PASS_T * max_ctx.div_ceil(c.cand_block)) + topk_scratch_bytes(c, max_ctx, PASS_T);
        let why = if self.m1s.is_empty() || self.head.m1.as_ref().is_none_or(|m| m.k2 != 12) || !self.layers.iter().all(|l| m1s(l).iter().zip([1, 1, 1, c.o_groups, 1, 1, 1, 1]).all(|(m, b)| *m == Some((12, b)))) {
            "the dense half is not EXL3 6-bit (LUMA_DENSE_EXL3)"
        } else if !self.step_opt || !self.fuse_tail || !self.router_par || self.defer || self.skip_experts || std::env::var_os("LUMA_OLD_ATTN").is_some() {
            "a decode option steps alone support is set"
        } else if self.ablate.iter().any(|a| a[ABL_FFN].is_some()) {
            "LUMA_ABLATE has FFN sites"
        } else if c.hc != 4 || c.dim > 8192 || c.head_dim > 512 || c.window < 2 * PASS_T || c.cand_block != 8 || c.top_k * PASS_T > 32 || self.m.layers.iter().any(|l| l.ratio > 2) {
            "the model's shape"
        } else if (8 * row).max(aligned(tiles) + index) + aligned(c.n_layers * 8) > self.attn_part.bytes
            || PASS_T * (2 * M1_PART + c.vocab * 4) > tiles
        {
            "the model or context needs more than the slot's decode scratch"
        } else {
            // The sparse attention prefix is idle for GEMVs. Main launches are ordered with the tiles;
            // aux GEMVs finish before ev_kv, which the tiles wait for. Both streams' partials must be
            // distinct; each reuses its own step counters (the last split resets them). Logits are
            // written after the last attention, alongside the head's partials.
            let (m1r, logits) = self.g.with_carve(self.attn_part.ptr, tiles, || {
                let buf = |cnt: &Buf| Ok::<_, anyhow::Error>((self.g.alloc(PASS_T * M1_PART)?, Buf::view(cnt.ptr, cnt.bytes)));
                Ok(([buf(&self.m1s[0].1)?, buf(&self.m1s[1].1)?], self.g.alloc(PASS_T * c.vocab * 4)?))
            })?;
            // the model outlives the GpuModel and so the readers
            let ms: &'static Model = unsafe { std::mem::transmute::<&Model, &'static Model>(self.m) };
            self.pass = Some(Pass::new(self, ms, tiles, logits)?);
            self.m1r = Some(m1r);
            return Ok(None);
        };
        Ok(Some(why))
    }

    /// whether the server drafts
    pub fn drafts(&self) -> bool {
        self.pass.is_some() && !std::env::var("LUMA_DRAFT").is_ok_and(|v| v == "idle")
    }

    /// Most tokens `pass` takes at this position (1: steps only). It may still feed fewer (`pass`).
    pub fn pass_most(&self) -> usize {
        match &self.pass {
            Some(_) if self.worker.is_some() && self.exp0.is_some() => PASS_T.min(self.max_ctx - self.pos).max(1),
            _ => 1,
        }
    }

    /// Feeds `tokens[0]` and as many of the drafts after it as may share its pass (up to the next switch-in of the lent
    /// tail or growth of the KV caches, which must fall between the same two tokens as step by step), and returns how
    /// many tokens that was. Row j's result, after tokens[..=j], is logits, a sample or top-K according to `post`;
    /// `us[j]` is the uniform draw it samples with. `pass_commit` must follow. After an error the state is lost.
    pub fn pass(&mut self, tokens: &[u32], post: RowPost, us: &[f64]) -> Result<usize> {
        self.lend_poll()?;
        let t = tokens.len().min(self.pass_most()).min(self.lend_quiet() + 1);
        self.pass_rows = t;
        if t == 1 {
            self.step_enqueue_mode(tokens[0], match post {
                RowPost::Logits => StepPost::FullLogits,
                RowPost::Sample { inv_t } => StepPost::SampleFull { inv_t, u: us[0] },
                RowPost::TopK { inv_t: None } => StepPost::TopK128,
                RowPost::TopK { inv_t: Some(inv_t) } => StepPost::TopK128Sum { inv_t },
            })?;
            self.lend_feed()?;
            match post {
                RowPost::Logits => self.step_finish_sync(tokens[0])?,
                RowPost::Sample { .. } => self.step_finish_sample_full_sync(tokens[0]).map(|_| ())?,
                RowPost::TopK { inv_t: None } => self.step_finish_topk_sync(tokens[0]).map(|_| ())?,
                RowPost::TopK { inv_t: Some(_) } => self.step_finish_topk_sum_sync(tokens[0]).map(|_| ())?,
            }
            return Ok(1);
        }
        let mut p = self.pass.take().expect("pass_most");
        self.pass_undo = Some(Undo { p0: self.pos, t, hist: self.engram_hist.len(), counts: self.layers.iter().map(|l| (l.n_comp, l.n_idx)).collect() });
        let r = self.pass_run(&mut p, &tokens[..t], post, us);
        self.pass = Some(p);
        match r {
            Ok(()) => Ok(t),
            Err(e) => {
                self.pass_undo = None;
                self.step_failed();
                Err(e)
            }
        }
    }

    /// The logits after the last pass's token `j` (RowPost::Logits)
    pub fn pass_row(&mut self, j: usize) -> &mut [f32] {
        let v = self.m.cfg.vocab;
        assert!(j < self.pass_rows);
        if self.pass_rows == 1 {
            return &mut self.step_host.as_mut_slice::<f32>()[..v];
        }
        let p = self.pass.as_ref().unwrap();
        p.host(p.host.bytes / 4 - (PASS_T - j) * v, v)
    }

    /// The token sampled after the last pass's token `j` (RowPost::Sample)
    pub fn pass_sampled(&self, j: usize) -> u32 {
        assert!(j < self.pass_rows);
        self.topk_host.as_slice::<i32>()[2 * j] as u32
    }

    /// As with logits, a pass clipped to a single step uses the step's own result buffer.
    fn pass_topk_words(&self, j: usize, n: usize) -> &[u32] {
        assert!(j < self.pass_rows);
        if self.pass_rows == 1 {
            return &self.topk_host.as_slice()[..n];
        }
        let p = self.pass.as_ref().unwrap();
        p.host(p.host.bytes / 4 - (PASS_T - j) * self.m.cfg.vocab, n)
    }

    pub(crate) fn pass_topk(&self, j: usize) -> TopKOut {
        TopKOut::unpack(self.pass_topk_words(j, 2 * GPU_TOPK_K + 1))
    }

    pub(crate) fn pass_topk_sum(&self, j: usize) -> TopKSumOut {
        TopKSumOut::unpack(self.pass_topk_words(j, 2 * GPU_TOPK_K + 4))
    }

    /// The nucleus spills past the top 128 or contains a tie. Fetch only this row.
    pub(crate) fn pass_copy_logits(&mut self, j: usize) -> Result<&mut [f32]> {
        assert!(j < self.pass_rows);
        if self.pass_rows == 1 {
            return self.copy_logits_host();
        }
        let v = self.m.cfg.vocab;
        let ptr = self.pass.as_ref().unwrap().logits.ptr + (j * v * 4) as u64;
        let row = &mut self.step_host.as_mut_slice::<f32>()[..v];
        self.g.dtoh(row, ptr)?;
        self.g.sync()?;
        Ok(row)
    }

    /// Keeps the first `keep` (>= 1) tokens of the last pass, as if only they had been fed. `next`: the token that
    /// follows them, whose Engram rows are read ahead while the caller goes on
    pub fn pass_commit(&mut self, keep: usize, next: u32) -> Result<()> {
        anyhow::ensure!((1..=self.pass_rows).contains(&keep), "pass_commit: {keep} of {} tokens", self.pass_rows);
        let Some(u) = self.pass_undo.take() else { return Ok(()) };
        let c = &self.m.cfg;
        let p = self.pass.as_ref().unwrap();
        let (w, hd, q) = (c.window, c.head_dim, u.p0 + keep);
        // the ring slots of the dropped tokens; the first one's is written again before anything reads it
        if keep + 1 < u.t {
            self.g.launch(self.k["pass_ring_undo"], ((u.t - keep - 1) as u32, c.n_layers as u32, 1), 128, 0, &[Arg::P(p.rings.ptr), Arg::P(p.win.ptr), i(w), i(hd), i(u.p0), i(PASS_T), i(keep + 1)])?;
        }
        if q % 2 == 1 {
            // the kept last token is the first half of a pair
            for (n, &li) in p.pairs.iter().enumerate() {
                let (ks, ss) = self.layers[li].comp_state.as_ref().unwrap();
                let at = ((n * (PASS_T + 1) + keep) * hd * 4) as u64;
                self.g.dtod(ks.ptr, p.ck.ptr + at, hd * 4)?;
                self.g.dtod(ss.ptr, p.cs.ptr + at, hd * 4)?;
            }
        }
        for (li, l) in self.layers.iter_mut().enumerate() {
            let ratio = self.m.layers[li].ratio.max(1);
            let new = q / ratio - u.p0 / ratio;
            l.n_comp = u.counts[li].0 + if l.comp_cache.is_some() { new } else { 0 };
            l.n_idx = u.counts[li].1 + if l.idx_codes.is_some() { new } else { 0 };
        }
        self.pos = q;
        self.engram_hist.truncate(u.hist + keep);
        if let Some(n) = self.ds.as_mut() {
            n.keep(keep, u.t);
        }
        self.pass_picks.keep(keep, self.lend.as_ref().map(|l| &*l.flag));
        self.lend_advance(keep - 1);
        self.engram_speculate_tok(next);
        Ok(())
    }

    fn pass_run(&mut self, p: &mut Pass, tokens: &[u32], post: RowPost, us: &[f64]) -> Result<()> {
        let m = self.m;
        let c = &m.cfg;
        let (t, p0, d, w) = (tokens.len(), self.pos, c.dim, c.window);
        self.g.bind();
        self.tokp_ready_pos = usize::MAX;
        if let Some(n) = self.ds.as_mut() {
            n.room(&self.g, p0, t)?;
        }
        let n0 = self.engram_hist.len();
        self.engram_hist.extend(tokens.iter().map(|&tk| c.engram_token_map[tk as usize] as i64));
        for (j, r) in p.readers.iter_mut().take(t).enumerate() {
            let e = n0 + j + 1;
            r.request(&self.engram_hist[e.saturating_sub(c.engram_ngram)..e]);
        }
        let p = &*p;
        // each token's window rows, oldest first: the ring's slots before the pass, the pass's own rows behind the ring
        let at = PASS_T * (p.eng_n + d + 24);
        let tab: &mut [i32] = p.host(at, PASS_T * (w + 2));
        for (j, row) in tab.chunks_mut(w).take(t).enumerate() {
            for (k, v) in row.iter_mut().enumerate() {
                let pos = p0 + j + 1 + k;
                *v = if pos < w { -1 } else if pos - w >= p0 { (w + pos - w - p0) as i32 } else { ((pos - w) % w) as i32 };
            }
        }
        for j in 0..t {
            tab[PASS_T * w + j] = (p0 + j + 1) as i32;
            tab[PASS_T * (w + 1) + j] = ((p0 + j + 1) / 2) as i32;
        }
        self.g.htod(p.tab.ptr, tab)?;
        let emb: &mut [f32] = p.host(PASS_T * p.eng_n, t * d);
        emb.chunks_mut(d).zip(tokens).for_each(|(e, &tk)| m.embed.dequant(tk as usize, e));
        self.g.htod(p.x.ptr, emb)?;
        self.g.launch(self.k["hc_bcast"], ((d as u32).div_ceil(256), t as u32, 1), 256, 0, &[Arg::P(p.x.ptr), Arg::P(p.h.ptr), i(d), i(c.hc)])?;
        let mix: &mut [f32] = p.host(PASS_T * (p.eng_n + d), t * 24);
        mix.iter_mut().enumerate().for_each(|(k, v)| *v = if k % 24 == 0 { 1.0 } else { 0.0 });
        self.g.htod(p.mix_f.ptr, mix)?;
        let mut collapsed = false;
        for li in 0..c.n_layers {
            self.ds_feature(li, p.h.ptr, t)?;
            collapsed = self.pass_layer(p, li, t, collapsed)?;
        }
        if let Some(n) = self.ds.as_mut() {
            n.read(t);
        }
        self.gemv_t(&self.head, p.x.ptr, p.logits.ptr, t)?;
        let v = c.vocab;
        match post {
            RowPost::Logits => self.g.dtoh(p.host::<f32>(p.host.bytes / 4 - PASS_T * v, t * v), p.logits.ptr)?,
            RowPost::Sample { inv_t } => {
                for (j, &u) in us[..t].iter().enumerate() {
                    self.post_sample_full(p.logits.ptr + (j * v * 4) as u64, inv_t, u, j)?;
                }
            }
            RowPost::TopK { inv_t } => {
                for j in 0..t {
                    let (ptr, words) = self.post_topk(p.logits.ptr + (j * v * 4) as u64, inv_t)?;
                    self.g.dtoh(p.host::<u32>(p.host.bytes / 4 - (PASS_T - j) * v, words), ptr)?;
                }
            }
        }
        self.seq_base += c.n_layers as u32;
        // LUMA_LEND: the next batch of the tail's upload, while the pass runs
        self.lend_feed()?;
        self.g.sync()?;
        if !self.warned_nan {
            let nf = |j: usize| match post {
                RowPost::Logits => has_non_finite(p.host(p.host.bytes / 4 - (PASS_T - j) * v, v)),
                RowPost::Sample { .. } => self.topk_host.as_slice::<i32>()[2 * j + 1] != 0,
                RowPost::TopK { .. } => p.host::<u32>(p.host.bytes / 4 - (PASS_T - j) * v + 2 * GPU_TOPK_K, 1)[0] != 0,
            };
            if let Some(j) = (0..t).find(|&j| nf(j)) {
                self.warned_nan = true;
                eprintln!("warning: non-finite logits at position {} (token {}); the routers fall back to valid experts", p0 + j + 1, tokens[j]);
            }
        }
        Ok(())
    }

    /// Layer `li` of a pass, as `step_layer`. `collapsed`: x already holds the layer's normed input; returns the next one's
    fn pass_layer(&mut self, p: &Pass, li: usize, t: usize, collapsed: bool) -> Result<bool> {
        let c = &self.m.cfg;
        let (d, w, hd) = (c.dim, c.window, c.head_dim);
        if let Some(e) = c.engram_layers.iter().position(|&x| x == li).filter(|_| !p.readers.is_empty()) {
            // as `engram`: rows and projection on the side stream beside the layers before
            let (n, kvn) = (p.eng_n / c.engram_layers.len(), (c.hc + 1) * d);
            let (rows, kv) = (p.eng.ptr + (e * PASS_T * n * 4) as u64, p.eng_kv.ptr + (e * PASS_T * kvn * 4) as u64);
            for (j, r) in p.readers.iter().take(t).enumerate() {
                r.wait(e)?;
                self.g.htod_side(rows + (j * n * 4) as u64, p.host::<f32>(j * p.eng_n + e * n, n))?;
            }
            let l = &self.layers[li];
            let kw = l.engram_kv.as_ref().unwrap();
            anyhow::ensure!(kw.rows == kvn, "Engram projection with {} rows, {kvn} expected", kw.rows);
            self.gemv_rows_on(true, kw, 0, kvn, rows, kv, t)?;
            self.g.record(self.eng_ev[e], true)?;
            self.g.wait(self.eng_ev[e], false)?;
            self.ablate_rows(li, ABL_ENGRAM, kv + (c.hc * d * 4) as u64, t, kvn, false, false)?;
            self.g.launch(self.k["engram_gate_t"], (c.hc as u32, t as u32, 1), 1024, 0, &[Arg::P(p.h.ptr), Arg::P(kv), Arg::P(l.engram_qk.as_ref().unwrap().ptr), i(d), Arg::F(c.eps)])?;
        }
        if !collapsed {
            self.g.launch(self.k["hc_pre_rms_rows"], (t as u32, 1, 1), 1024, 0, &[Arg::P(p.h.ptr), Arg::P(p.mix_f.ptr), Arg::P(self.layers[li].attn_norm.ptr), Arg::P(p.x.ptr), i(d), Arg::F(c.eps)])?;
        }
        self.pass_attention(p, li, t)?;
        let l = &self.layers[li];
        let v = self.ablate.get(li).and_then(|s| s[ABL_ATTN].as_ref()).filter(|_| self.ablate_on).map_or(0, |b| b.ptr);
        let hx = self.xch_dev.0 + handoff::X as u64;
        let cl = self.tail_cl();
        self.g.launch_cluster(self.k[if cl { "ablate_tail_cl" } else { "ablate_post_pre_norm_rows" }], (if cl { 8 * t as u32 } else { t as u32 }, 1, 1), if cl { 128 } else { 1024 }, 0, &[Arg::P(p.h.ptr), Arg::P(p.a.ptr), Arg::P(v), Arg::P(p.mix_a.ptr), Arg::P(l.ffn_norm.ptr), Arg::P(p.x.ptr), Arg::P(hx), i(d), Arg::F(c.eps)], if cl { 8 } else { 1 })?;
        self.aux_fork()?;
        self.on_aux(|s| {
            let win = s.layers[li].window.ptr;
            s.g.launch(s.k["pass_ring_store"], (t as u32, 1, 1), 128, 0, &[Arg::P(win), Arg::P(p.win.ptr), i(w), i(hd), i(s.pos), i((li + 1) * PASS_T)])?;
            s.pass_mixes(p, li, true, t)
        })?;
        self.enqueue_gpu1_layer(li, t)?;
        self.g.bind();
        let collapse = li + 1 == c.n_layers || !c.engram_layers.contains(&(li + 1));
        self.pass_moe(p, li, t, collapse)?;
        Ok(collapse)
    }

    /// (aux stream) as `hc_mixes`
    fn pass_mixes(&self, p: &Pass, li: usize, ffn: bool, t: usize) -> Result<()> {
        let c = &self.m.cfg;
        let l = &self.layers[li];
        let (fnw, out) = if ffn { (&l.hc_ffn, p.mix_f.ptr) } else { (&l.hc_attn, p.mix_a.ptr) };
        let (part, hcd) = (self.tmp2.ptr + HC_PART_OFF, c.hc * c.dim);
        self.g.launch(self.k["hc_part"], (25, t as u32, 8), 256, 0, &[Arg::P(fnw.0.buf.ptr), Arg::P(p.h.ptr), Arg::P(part), i(hcd), Arg::I(8)])?;
        self.g.launch(self.k["hc_reduce_finish"], (t as u32, 1, 1), 32, 0, &[Arg::P(part), Arg::P(out), Arg::P(fnw.1.ptr), Arg::P(fnw.2.ptr), i(hcd), Arg::I(8), Arg::F(c.eps), Arg::F(c.hc_eps), i(c.sinkhorn_iters)])?;
        self.g.record_aux(self.ev_mix)
    }

    /// as `attention`: the same launches on the same streams, each for all rows
    fn pass_attention(&mut self, p: &Pass, li: usize, t: usize) -> Result<()> {
        let c = &self.m.cfg;
        let (hd, nh, w, p0) = (c.head_dim, c.n_heads, c.window, self.pos);
        let compressed = self.m.layers[li].ratio > 0;
        let long = compressed && c.index_sources.contains(&li);
        self.aux_fork()?;
        if !long {
            self.on_aux(|s| s.pass_mixes(p, li, false, t))?;
        }
        let l = &self.layers[li];
        self.gemv_t(&l.q_a, p.x.ptr, p.qr.ptr, t)?;
        self.rms_rows(p.qr.ptr, &l.q_a_norm, p.qr.ptr, c.q_lora, t, true)?;
        if long {
            // the indexer's queries, a launch per row as a step's
            let (id, ih) = (c.idx_dim, c.idx_heads);
            self.gemv_t(l.idx_q_b.as_ref().unwrap(), p.qr.ptr, p.iq.ptr, t)?;
            let nb = ih * (id / 32);
            for j in 0..t {
                self.g.launch(self.k["rope_mxfp4_codes"], ((nb as u32).div_ceil(8), 1, 1), 256, 0, &[Arg::P(p.iq.ptr + (j * ih * id * 4) as u64), Arg::P(self.freqs.1.ptr), i(ih), i(id), i(c.rope_dim), i(p0 + j), Arg::P(p.iq_codes.0.ptr + (j * ih * id) as u64), Arg::P(p.iq_codes.1.ptr + (j * nb * 4) as u64)])?;
            }
            self.g.record(self.ev_iq, false)?;
        }
        let kcomp = self.on_aux(|s| s.pass_kv(p, li, t, !long))?;
        self.g.record_aux(self.ev_kv)?;
        if long {
            self.on_aux(|s| {
                if li == c.cand_layer {
                    let (rows, nb) = s.pass_scores(p, li, t);
                    s.topk.blocks(&s.g, &rows, c.cand_block, c.cand_blocks, p.keep.ptr, nb, p.scratch.ptr)?;
                }
                s.pass_mixes(p, li, false, t)
            })?;
        }
        let l = &self.layers[li];
        let f = if compressed { self.freqs.1.ptr } else { self.freqs.0.ptr };
        self.gemv_t(&l.q_b, p.qr.ptr, p.q.ptr, t)?;
        self.g.launch(self.k["rope"], (((nh * c.rope_dim / 2) as u32).div_ceil(256), t as u32, 1), 256, 0, &[Arg::P(p.q.ptr), Arg::P(f), i(nh), i(hd), i(c.rope_dim), i(nh * hd), i(p0), Arg::I(0)])?;
        if long {
            self.pass_kv_rows(p, li, t)?;
        }
        self.g.wait(self.ev_kv, false)?;
        let comp = if kcomp > 0 { self.layers[self.comp_src].comp_cache.as_ref().unwrap().ptr } else { 0 };
        let s = self.sparse_attn_tiles(t, p.q.ptr, l.window.ptr, p.tab.ptr, w, comp, p.comp_idx.ptr, kcomp, p.win.ptr)?;
        self.g.launch(self.k["sparse_attn_merge_rf_rows"], (t as u32, nh as u32, 1), hd as u32, 0, &[Arg::P(self.attn_part.ptr), i(s), Arg::P(l.sinks.ptr), Arg::P(p.o.ptr), i(nh), i(hd), Arg::P(f), i(c.rope_dim), i(p0), Arg::I(1)])?;
        let (m1, gsz) = (l.o_a.m1.as_ref().unwrap(), nh * hd / c.o_groups);
        anyhow::ensure!(m1.k == gsz && m1.n == c.o_lora, "EXL3 wo_a: {} x {} x {}", m1.batch, m1.k, m1.n);
        self.m1_gemv_rows(l.o_a.buf.ptr, m1, m1.batch, 0, p.o.ptr, nh * hd, gsz, p.r.ptr, c.o_groups * c.o_lora, c.o_lora, t, true)?;
        self.gemv_t(&l.o_b, p.r.ptr, p.a.ptr, t)?;
        self.hc_join()
    }

    /// Stage the current layer's rows separately; the original window is still needed for attention.
    fn pass_kv_rows(&self, p: &Pass, li: usize, t: usize) -> Result<()> {
        let c = &self.m.cfg;
        let l = &self.layers[li];
        let f = if self.m.layers[li].ratio > 0 { self.freqs.1.ptr } else { self.freqs.0.ptr };
        self.gemv_t(&l.kv, p.x.ptr, p.kv.ptr, t)?;
        self.g.launch(self.k["kv_finish_rows"], (t as u32, 1, 1), 1024, 0, &[Arg::P(p.kv.ptr), Arg::P(l.kv_norm.ptr), i(c.head_dim), Arg::F(c.eps), Arg::P(f), i(c.rope_dim), i(self.pos), Arg::P(p.win.ptr)])
    }

    /// (aux stream) as `attn_kv`: the KV rows (`kv`), the compressor and the indexer; the compressed rows each row reads
    fn pass_kv(&mut self, p: &Pass, li: usize, t: usize, kv: bool) -> Result<usize> {
        let c = &self.m.cfg;
        if kv {
            self.pass_kv_rows(p, li, t)?;
        }
        let ratio = self.m.layers[li].ratio;
        if ratio == 0 {
            return Ok(0);
        }
        let (hd, p0) = (c.head_dim, self.pos);
        let row = (hd * 4) as u64;
        // new compressed rows, the first at position `at`
        let (mut new, at) = (0, p0 / ratio * ratio);
        if c.kv_sources.contains(&li) {
            let l = &self.layers[li];
            let norm = l.comp_norm.as_ref().unwrap();
            if ratio == 1 {
                self.gemv_t(l.comp_kv.as_ref().unwrap(), p.x.ptr, p.lat.ptr, t)?;
                self.rms_rows(p.lat.ptr, norm, p.lat.ptr, hd, t, false)?;
                new = t;
            } else {
                let n = p.pairs.iter().position(|&x| x == li).unwrap();
                let at = (n * (PASS_T + 1)) as u64 * row;
                let (ck, cs) = (p.ck.ptr + at, p.cs.ptr + at);
                self.gemv_t(l.comp_kv.as_ref().unwrap(), p.x.ptr, ck + row, t)?;
                self.gemv_t(l.comp_gate.as_ref().unwrap(), p.x.ptr, cs + row, t)?;
                let half = p0 % 2;
                if half == 1 {
                    let (ks, ss) = l.comp_state.as_ref().unwrap();
                    self.g.dtod(ck, ks.ptr, hd * 4)?;
                    self.g.dtod(cs, ss.ptr, hd * 4)?;
                }
                new = (half + t) / 2;
                for g in 0..new {
                    let o = (1 - half + 2 * g) as u64 * row;
                    self.g.launch(self.k["compress_pool_norm"], (1, 1, 1), hd as u32, 0, &[Arg::P(ck + o), Arg::P(cs + o), Arg::P(norm.ptr), Arg::P(p.lat.ptr + g as u64 * row), Arg::I(2), i(hd), Arg::F(c.eps)])?;
                }
            }
            self.comp_src = li;
        }
        if c.index_sources.contains(&li) {
            self.pass_indexer(p, li, t, new, at)?;
        }
        for g in 0..new {
            let l = &mut self.layers[li];
            let dst = l.comp_cache.as_ref().unwrap().ptr + (l.n_comp * comp_row_bytes(hd)) as u64;
            l.n_comp += 1;
            self.g.launch(self.k["rope_store_fp4_e4m3"], (1, 1, 1), hd as u32, 0, &[Arg::P(p.lat.ptr + g as u64 * row), Arg::P(self.freqs.1.ptr), Arg::P(dst), i(hd), i(c.rope_dim), i(at + g * ratio)])?;
        }
        Ok(self.topk_k)
    }

    /// layer `li`'s score rows and candidate blocks a row
    fn pass_scores(&self, p: &Pass, li: usize, t: usize) -> (crate::topk::Rows, usize) {
        let c = &self.m.cfg;
        let ratio = self.m.layers[li].ratio;
        let n = (self.pos + t) / ratio;
        let ns = p.tab.ptr + (4 * PASS_T * (c.window + ratio - 1)) as u64;
        (crate::topk::Rows { scores: p.score.ptr, lds: n, rows: t, ns, n_max: n }, n.div_ceil(c.cand_block))
    }

    /// (aux stream) as `indexer`; `new` index keys, the first at position `at`
    fn pass_indexer(&mut self, p: &Pass, li: usize, t: usize, new: usize, at: usize) -> Result<()> {
        let c = &self.m.cfg;
        let (id, ih, ratio) = (c.idx_dim, c.idx_heads, self.m.layers[li].ratio);
        if c.kv_sources.contains(&li) {
            if new > 0 {
                self.gemv_t(self.layers[li].idx_k.as_ref().unwrap(), p.lat.ptr, p.ik.ptr, new)?;
            }
            for g in 0..new {
                let l = &mut self.layers[li];
                let (n, norm, (kc, ku)) = (l.n_idx, l.idx_k_norm.as_ref().unwrap().ptr, l.idx_codes.as_ref().map(|(a, b)| (a.ptr, b.ptr)).unwrap());
                l.n_idx += 1;
                self.g.launch(self.k["idx_k_finish"], (1, 1, 1), id as u32, 0, &[Arg::P(p.ik.ptr + (g * id * 4) as u64), Arg::P(norm), Arg::P(self.freqs.1.ptr), i(id), i(c.rope_dim), Arg::F(c.eps), i(at + g * ratio), Arg::P(kc + (n * id) as u64), Arg::P(ku + (n * id / 32 * 4) as u64)])?;
            }
            self.idxk_src = li;
        }
        self.gemv_t(self.layers[li].idx_proj.as_ref().unwrap(), p.x.ptr, p.iw.ptr, t)?;
        let scale = (id as f32).powf(-0.5) * (ih as f32).powf(-0.5);
        self.g.launch(self.k["scale_bf16"], (((t * ih) as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(p.iw.ptr), i(t * ih), Arg::F(scale)])?;
        self.g.wait_aux(self.ev_iq)?;
        let (rows, nb) = self.pass_scores(p, li, t);
        let (n, qc, qu) = (rows.n_max, p.iq_codes.0.ptr, p.iq_codes.1.ptr);
        // past the candidate layer only the kept blocks' keys (the others count as -inf either way)
        let mask = if li > c.cand_layer { p.keep.ptr } else { 0 };
        if mask != 0 && nb > c.cand_blocks {
            self.idx_score_i8_mask(qc, qu, self.idxk_src, p.iw.ptr, p.score.ptr, rows.ns, n, t, mask, nb)?;
        } else {
            self.idx_score_i8(qc, qu, self.idxk_src, p.iw.ptr, p.score.ptr, rows.ns, n, t)?;
        }
        // Attention takes its row stride from k. Before the index fills, use the last row's width
        // and let topk pad the shorter rows with -1, just like missing slots in the window.
        let k = c.idx_topk.min(n);
        self.topk.topk(&self.g, &rows, k, mask, nb, c.cand_block, p.comp_idx.ptr, k, p.scratch.ptr)?;
        self.topk_k = k;
        Ok(())
    }

    /// as `moe_fast` and the layer's tail; `collapse`: x becomes the next layer's normed input (or the head's)
    fn pass_moe(&mut self, p: &Pass, li: usize, t: usize, collapse: bool) -> Result<()> {
        let c = &self.m.cfg;
        let (d, inter, ne) = (c.dim, c.inter, c.n_experts);
        let seq = self.seq_base + li as u32 + 1;
        let (sel, wts) = (self.tmp2.ptr, self.tmp2.ptr + 256);
        let d0 = self.xch_dev.0;
        let l = &self.layers[li];
        let nthr = ((ne + 31) & !31) as u32;
        let lane = self.gpu_lane.is_some() && self.lane_tab.is_some() && handoff::lane_dplan_on() && handoff::lane_span2_on();
        let tword = t as i32 | if lane { handoff::NTOK_LANE } else { 0 };
        static ROUTER_FUSE: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| !std::env::var("LUMA_ROUTER_FUSE").is_ok_and(|v| v == "0"));
        let fuse_gate = *ROUTER_FUSE && l.gate_w.ty == GType::BF16 && l.gate_w.m1.is_none() && !l.gate_w.q8r && l.gate_w.q6.is_none() && ne <= 512 && d % 4 == 0 && t <= 4;
        if fuse_gate {
            self.g.launch(self.k["gemv_bf16_router_pub_rows"], (ne as u32, 1, 1), 128, 0, &[Arg::P(l.gate_w.buf.ptr), Arg::P(p.x.ptr), Arg::P(self.tmp.ptr), Arg::P(l.gate_bias.ptr), Arg::P(sel), Arg::P(wts), i(ne), i(d), i(c.top_k), Arg::F(c.route_scale), Arg::P(self.bonus_ptr(li)), Arg::P(d0), Arg::I(seq as i32), Arg::I(tword), Arg::P(self.router_cnt.ptr)])?;
        } else {
            self.gemv_t(&l.gate_w, p.x.ptr, self.tmp.ptr, t)?;
            self.g.launch(self.k["router_publish_rows_nox"], (1, 1, 1), nthr, 0, &[Arg::P(self.tmp.ptr), Arg::P(l.gate_bias.ptr), Arg::P(sel), Arg::P(wts), i(ne), i(c.top_k), Arg::F(c.route_scale), Arg::P(self.bonus_ptr(li)), Arg::P(d0), Arg::I(seq as i32), Arg::I(tword)])?;
        }
        if lane {
            self.pass_lane(p, li, t, sel, seq)?;
        }
        // the lookahead: every row's guesses at layer li + 1's picks, merged
        if self.lookahead && li + 1 < c.n_layers {
            let k = handoff::lookahead_k().min(64 / t);
            let ln = &self.layers[li + 1];
            let kpub = (t * k).min(handoff::PRED_ROWS_K);
            let la_bf16 = *ROUTER_FUSE && ln.gate_w.ty == GType::BF16 && ln.gate_w.m1.is_none() && !ln.gate_w.q8r && ln.gate_w.q6.is_none() && d % 4 == 0 && t <= 4 && ne <= 512;
            let lp_ok = self.la_pred.as_ref().is_none_or(|lp| lp.v[li].ty == GType::BF16 && lp.v[li].m1.is_none());
            if la_bf16 && lp_ok {
                let corr = if let Some(lp) = self.la_pred.as_ref() {
                    let (t1, t2) = (lp.scratch.ptr, lp.scratch.ptr + (4 * lp.r * t) as u64);
                    self.g.launch(self.k["gemv_bf16_pair_rows"], ((ne + lp.r) as u32, 1, 1), 128, 0, &[Arg::P(ln.gate_w.buf.ptr), Arg::P(lp.v[li].buf.ptr), Arg::P(p.x.ptr), Arg::P(p.la.ptr), Arg::P(t1), i(ne), i(lp.r), i(d), i(t)])?;
                    self.gemv_t(&lp.u[li], t1, t2, t)?;
                    t2
                } else {
                    self.gemv_t(&ln.gate_w, p.x.ptr, p.la.ptr, t)?;
                    0u64
                };
                self.g.launch(self.k["lookahead_pub_rows"], (1, 1, 1), nthr, 0, &[Arg::P(p.la.ptr), Arg::P(corr), Arg::P(ln.gate_bias.ptr), i(ne), i(k), i(kpub), Arg::P(self.bonus_ptr(li + 1)), Arg::P(d0), Arg::I(seq as i32), i(t)])?;
            } else {
                let pidx = self.tmp2.ptr + 2048;
                self.gemv_t(&ln.gate_w, p.x.ptr, p.la.ptr, t)?;
                if let Some(lp) = self.la_pred.as_ref() {
                    let (t1, t2) = (lp.scratch.ptr, lp.scratch.ptr + (4 * lp.r * t) as u64);
                    self.gemv_t(&lp.v[li], p.x.ptr, t1, t)?;
                    self.gemv_t(&lp.u[li], t1, t2, t)?;
                    self.g.launch(self.k["add_inplace"], (((t * ne) as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(p.la.ptr), Arg::P(t2), i(t * ne)])?;
                }
                self.route_topk(t, p.la.ptr, ln.gate_bias.ptr, pidx, pidx + 256, k, self.bonus_ptr(li + 1))?;
                self.g.launch(self.k["publish_pred_rows"], (1, 1, 1), 32, 0, &[Arg::P(pidx), i(t), i(k), i(kpub), Arg::P(d0), Arg::I(seq as i32)])?;
            }
        }
        self.exp0.as_ref().unwrap().run_device_fast(&self.g, li, sel, wts, c.top_k, t, p.x.ptr, self.out0.ptr)?;
        let (l2pf, early) = self.l2pf_when(li);
        if l2pf && early {
            self.l2_prefetch_attn(li + 1)?;
        }
        let l = &self.layers[li];
        let (g, u, hm) = (self.tmp.ptr, self.tmp.ptr + (t * inter * 4) as u64, self.tmp.ptr + (2 * t * inter * 4) as u64);
        self.shared_gate_up(l, p.x.ptr, g, u, t)?;
        self.g.launch(self.k["swiglu"], ((inter as u32).div_ceil(256), t as u32, 1), 256, 0, &[Arg::P(g), Arg::P(u), i(inter), Arg::P(0), Arg::P(hm), i(inter), Arg::F(c.swiglu_limit)])?;
        self.gemv_t(&l.sh_down, hm, p.a.ptr, t)?;
        if l2pf && !early {
            self.l2_prefetch_attn(li + 1)?;
        }
        self.hc_join()?;
        let use1 = self.exp1.is_some();
        let (nw, round) = if li + 1 < c.n_layers { (self.layers[li + 1].attn_norm.ptr, 1) } else { (self.out_norm.ptr, 0) };
        if self.tail_cl() {
            // (waits for both flags in its kernel)
            return self.g.launch_cluster(self.k["combine_tail_cl"], (8 * t as u32, 1, 1), 128, 0, &[Arg::P(p.a.ptr), Arg::P(self.out0.ptr), Arg::P(d0), i(d), Arg::I(use1 as i32), Arg::P(p.h.ptr), Arg::P(p.mix_f.ptr), Arg::P(nw), Arg::P(p.x.ptr), Arg::F(c.eps), Arg::I(round), Arg::I(collapse as i32), Arg::I(seq as i32)], 8);
        }
        if use1 {
            self.flag_wait(d0 + handoff::GPU1 as u64, seq)?;
        }
        self.flag_wait(d0 + handoff::CPU as u64, seq)?;
        self.g.launch(self.k["combine_post_pre_norm_rows"], (t as u32, 1, 1), 1024, 0, &[Arg::P(p.a.ptr), Arg::P(self.out0.ptr), Arg::P(d0), i(d), Arg::I(1), Arg::I(use1 as i32), Arg::P(p.h.ptr), Arg::P(p.mix_f.ptr), Arg::P(nw), Arg::P(p.x.ptr), Arg::F(c.eps), Arg::I(round), Arg::I(collapse as i32)])
    }

    /// LUMA_LANE beside a pass's CPU experts: as a step's with two experts, each on its own token's input
    fn pass_lane(&mut self, p: &Pass, li: usize, t: usize, sel: u64, seq: u32) -> Result<()> {
        let c = &self.m.cfg;
        let (d, inter, nb) = (c.dim, c.inter, c.inter / 256);
        let plan = self.gpu_lane.as_ref().unwrap().ptr;
        let xp = plan + 256;
        let (xd, xs) = (xp + (8 * d) as u64, xp + (8 * d + 16 * (d / 256)) as u64);
        let (atab, btab) = self.lane_tab.as_ref().map(|(a, b)| (a.ptr, b.ptr)).unwrap();
        let (t0, t1) = self.exp0.as_ref().unwrap().cur_tabs();
        let g1m = self.g1_lend.as_ref().filter(|x| x.mask_active).map_or(0, |x| x.g0_mask_buf.ptr);
        let d0 = self.xch_dev.0;
        self.aux_fork()?;
        self.on_aux(|s| {
            s.g.launch(s.k["lane_plan_rows"], (1, 1, 1), 32, 0, &[Arg::P(sel), Arg::P(t0), Arg::P(t1), Arg::P(atab), Arg::P(btab), Arg::P(g1m), i(li), i(c.n_experts), i(c.top_k), i(nb), Arg::P(plan), i(t)])?;
            s.g.launch(s.k["lane_prep_rows"], ((2 * (d / 256)).div_ceil(4) as u32, 2, 1), 128, 0, &[Arg::P(plan), Arg::P(p.x.ptr), i(d), i(inter), Arg::P(xp), Arg::P(xd), Arg::P(xs)])?;
            s.g.launch(s.k["lane_gemv_span2"], ((8 * nb) as u32, 2, 2), 32, 0, &[Arg::P(plan), Arg::P(xp), Arg::P(xd), Arg::P(xs), i(d), i(nb), Arg::P(d0 + handoff::lane_out_off(d) as u64)])?;
            s.g.launch(s.k["lane_publish"], (1, 1, 1), 1, 0, &[Arg::P(d0), i(handoff::LANE), Arg::I(seq as i32)])
        })
    }
}
