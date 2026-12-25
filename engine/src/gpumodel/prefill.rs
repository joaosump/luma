//! Prefill: a chunk of prompt tokens through the encoder half (layers 0..=20) for every token, and through the
//! decoder half only for the last `tail` tokens of the prompt. Decoder layers keep just a 128-token window of their
//! own; their long-range KV and index keys come from layer 20 (model.py kv_source_layers / SWA bounded replay), so
//! skipping the decoder for older prompt tokens gives the same caches as decoding token by token.
//!
//! Dense weights are dequantized to f16 per layer and multiplied with cuBLAS (f32 accumulation). Routed experts
//! run as one grouped GEMM per expert over the tokens routed to it; experts not resident on GPU0 are copied in
//! from the RAM arena (hugepage, full PCIe speed) or the mmapped file.

use super::*;
use crate::gguf::GType;

/// Chunk-wide buffers (one row per chunk token: residual stream, window rows, routing) are sized by `tmax`;
/// scratch (attention projections, indexer queries, engram rows, one expert's token slice) by `sub`, the rows
/// per attention / expert pass. Only the expert weights must be streamed once per chunk, so a long chunk
/// (fewer weight streams per prompt) costs ~127 KB of VRAM per token instead of ~690 KB.
pub struct PrefillBufs {
    pub tmax: usize,
    /// rows per attention / engram / expert pass (LUMA_PREFILL_SUB, default 2048, at most tmax)
    pub sub: usize,
    /// `h` and `x` hold bf16 (LUMA_PF_CHUNK_ADAPT's larger chunks, for prompts LUMA_PF_H_BF16 covers): the values are bf16's
    /// already, so the kernels read and write the same numbers in half the bytes. The attention's own input is then one
    /// pass of f32 rows (`xp`), and the candidate masks are sized by the prompt's context like the score rows
    pub(crate) narrow: bool,
    xp: Option<Buf>,
    /// the candidate masks' row stride (blocks)
    nbmax: usize,
    // chunk-wide
    h: Buf,
    x: Buf,
    a: Buf,
    mix_a: Buf,
    mix_f: Buf,
    wins: Buf,
    winidx: Buf,
    pos: Buf,
    compidx: Buf,
    sel: Buf,
    wts: Buf,
    rows: Buf,
    wrow: Buf,
    // per pass of `sub` rows
    qr: Buf,
    q: Buf,
    kv: Buf,
    o: Buf,
    r: Buf,
    act16: Buf,
    lat: Buf,
    ckv: Buf,
    csc: Buf,
    iq: Buf,
    /// iq as MXFP4 codes + units (the int8 indexer)
    iq_codes: (Buf, Buf),
    iw: Buf,
    ns: Buf,
    tmp: Buf,
    gx16: Buf,
    gg: Buf,
    gu: Buf,
    h16: Buf,
    go: Buf,
    /// int8 prefill scales: weight rows (gate [inter], up [inter], down [dim]), then tokens (x [sub], h [sub])
    i8s: Buf,
    /// dense int8 GEMM scales: weight rows [32768], then tokens [sub]
    i8d: Buf,
    // fixed
    w16: Buf,
    score: Buf,
    keep: Buf,
    keep_tail: Buf,
    /// the indexer's top-k scratch for SUB query rows (was slot 0's decode buffer: here the lent tail
    /// borrows it between prompts)
    topk_scratch: Buf,
    /// streamed experts' staging: two buffers sized for a Q8_0 expert, cut into slots with `o` (stage_slots)
    estage: [Buf; 2],
    /// per staging slot: copied in (side stream), done with (main stream)
    ev_ready: Vec<crate::gpu::Event>,
    ev_free: Vec<crate::gpu::Event>,
    /// a layer's experts done on the main stream; each pass of its MoE tail done on the side stream (moe_tail)
    ev_moe: crate::gpu::Event,
    ev_tail: Vec<crate::gpu::Event>,
    /// LUMA_PREFILL_PRESTAGE: per prestaged expert, copied in (prestage stream); the prestage region free
    /// again (main stream, after the layer's experts)
    ev_pre: Vec<crate::gpu::Event>,
    ev_pre_free: crate::gpu::Event,
    /// LUMA_PREFILL_DQ_AHEAD: per half of w16, its expert's weights dequantized (dequant stream) / done
    /// with (main stream, after the expert's passes)
    ev_dq: [crate::gpu::Event; 2],
    ev_w16free: [crate::gpu::Event; 2],
    /// LUMA_PREFILL_GU_PAR: a pass's gathered rows ready (main stream) / its up GEMM done (up stream)
    ev_gx: crate::gpu::Event,
    ev_gu: crate::gpu::Event,
    /// [DS-P20] LUMA_PF_ENGRAM_RING: 2-slot pinned ring copy-done events (recorded right after async htod)
    ev_eng: [crate::gpu::Event; 2],
    logits: Buf,
    attn_tc: crate::attn::SparseAttnTc,
    /// the positions `score` and `topk_scratch` hold, the queries scored at once
    pub(super) score_ctx: usize,
    qrows: usize,
    /// End address of this PrefillBufs inside `pb_slab` (0 if not slab-carved); used by `prestage` for slab tail.
    pub(crate) slab_end: u64,
}

type Pinned = std::sync::Arc<crate::gpu::HostBuf>;

/// GPU1's share of prefill: its resident experts run there on activations shipped over its x4 link
/// (moving ~42 MB of activations per layer beats moving its ~0.6 GB of weights per layer).
pub struct Gpu1Prefill {
    x16: Buf,
    rows: Buf,
    wrow: Buf,
    gx16: Buf,
    act16: Buf,
    gg: Buf,
    gu: Buf,
    h16: Buf,
    go: Buf,
    /// two slots of an expert's three matrices in f16 (gate, up, down): GPU1's side stream dequantizes the
    /// next expert into one while the main stream multiplies with the other
    w16: Buf,
    ev_wready: [crate::gpu::Event; 2],
    ev_wfree: [crate::gpu::Event; 2],
    gu_stream: Option<crate::gpu::BgStream>,
    ev_gx: crate::gpu::Event,
    ev_gu: crate::gpu::Event,
    out: Buf,
    /// chunk rows of one batch at most (LUMA_PF_G1_ROWS): a longer chunk runs in several. x16 then has two slots of as many
    /// (`slots`), so a batch's rows go up (`xin`) and the one before's sums come down (`xout`) while this one's experts run
    pub(crate) batch: usize,
    slots: usize,
    /// the slot of the next layer's first batch (batches take them in turn, across layers)
    slot: std::cell::Cell<usize>,
    xin: crate::gpu::BgStream,
    xout: crate::gpu::BgStream,
    /// GPU0's stream for the rows' copies to the host
    ship: crate::gpu::BgStream,
    /// GPU1 events per slot: its rows are up, its sum is in it, the slot is free again
    ev_in: [crate::gpu::Event; 2],
    ev_sum: [crate::gpu::Event; 2],
    ev_free: [crate::gpu::Event; 2],
    /// GPU1 events per batch: its rows of `x_host` are read
    ev_up: Vec<crate::gpu::Event>,
    /// GPU0 events per batch: its routing is on the host (LUMA_PF_G1_EARLY)
    ev_route: Vec<crate::gpu::Event>,
    x_host: Pinned,
    out_host: Pinned,
    /// out_host as GPU0 addresses it (mapped): GPU0's MoE tail adds GPU1's sum straight from host memory
    out_dev: u64,
    /// the token rows and weights of GPU1's experts (pinned, so they upload without a host sync)
    idx_host: Pinned,
    /// GPU0 events: x as f16 in GPU0's gx16, gx16 copied out (side stream; GPU1's upload waits for it)
    ev_x16: crate::gpu::Event,
    ev_xout: crate::gpu::Event,
    /// GPU1 events, one per pass of `sub` output rows: copied out (GPU0's add waits for it)
    ev_out: Vec<crate::gpu::Event>,
    sub: usize,
    k: std::collections::HashMap<&'static str, crate::gpu::Kernel>,
    /// LUMA_PROF: timed events on GPU1's stream (layer start, inputs in, experts done, output out)
    ev: Option<[crate::gpu::Event; 4]>,
    /// [DS-P38] LUMA_G1_STREAM: staging slot events and dedicated copy stream for arena experts streamed to GPU1
    ev_sready: Vec<crate::gpu::Event>,
    ev_sfree: Vec<crate::gpu::Event>,
    g1_stage: Option<Buf>,
    copy_stream: Option<crate::gpu::BgStream>,
}

impl Gpu1Prefill {
    /// `g` is GPU0 and `sub` its prefill rows per pass (PrefillBufs::sub); `batch` rows on GPU1 at once (a multiple of
    /// `sub`, or `tmax`) in `slots` slots, `tmax` in a chunk (the pinned host copies)
    /// `host`: a larger one whose streams and pinned memory these buffers use, never at the same time
    #[allow(clippy::too_many_arguments)]
    pub fn new(g: &Gpu, g1: &Gpu, m: &Model, (batch, slots): (usize, usize), tmax: usize, sub: usize, has_any_ffn_abl: bool, host: Option<&Gpu1Prefill>) -> Result<Gpu1Prefill> {
        let c = &m.cfg;
        let (d, inter) = (c.dim, c.inter);
        let mut k = std::collections::HashMap::new();
        for n in [
            "gather_h", "gather_h_t16_pre2", "dequant_f16", "dequant_iq_f16_x8", "dequant_t16_f16", "dequant_m1_f16", "dequant_m1_f16_3",
            "t16_pre", "t16_post", "t16_post_gu", "t16_post_gu_pre", "t16_post_scatter_add", "t16_post_gu_pre_f16", "t16_post_scatter_add_f16",
            "swiglu_rows_f16", "scatter_add", "store_bf16", "gather_h_t16_pre2_i8", "t16_post_gu_pre_i8", "t16_post_scatter_add_i8", "dequant_m1_i8_3",
        ] {
            k.insert(n, g1.kernel(n)?);
        }
        let out_elem = if g1_out_bf16() && pf_tail_dma() && !has_any_ffn_abl { 2 } else { 4 };
        let pinned = |of: fn(&Gpu1Prefill) -> &Pinned, n: usize| host.map_or_else(|| crate::gpu::HostBuf::new(n).map(Pinned::new), |h| Ok(of(h).clone()));
        let stream = |of: fn(&Gpu1Prefill) -> Option<&crate::gpu::BgStream>, new: &dyn Fn() -> Result<crate::gpu::BgStream>| host.and_then(of).map_or_else(new, |s| Ok(s.clone()));
        let out_host = pinned(|h| &h.out_host, tmax * d * out_elem)?;
        let out_dev = out_host.dev_ptr(g)?;
        let ev_n = tmax.div_ceil(sub.min(1024));
        let g1s = g1_stream_on();
        let nsev = if g1s { 8 } else { 0 };
        let ev_sready = (0..nsev).map(|_| g1.event()).collect::<Result<_>>()?;
        let ev_sfree = (0..nsev).map(|_| g1.event()).collect::<Result<_>>()?;
        let g1_stage = if g1s { Some(g1.alloc(64 << 20)?) } else { None };
        let copy_stream = if g1s { Some(stream(|h| h.copy_stream.as_ref(), &|| g1.bg_stream())?) } else { None };
        Ok(Gpu1Prefill {
            batch,
            slots,
            slot: Default::default(),
            xin: stream(|h| Some(&h.xin), &|| g1.bg_stream())?,
            xout: stream(|h| Some(&h.xout), &|| g1.bg_stream())?,
            ship: stream(|h| Some(&h.ship), &|| g.hi_stream())?,
            ev_in: [g1.event()?, g1.event()?],
            ev_sum: [g1.event()?, g1.event()?],
            ev_free: [g1.event()?, g1.event()?],
            ev_up: (0..tmax.div_ceil(sub)).map(|_| g1.event()).collect::<Result<_>>()?,
            ev_route: (0..tmax.div_ceil(sub)).map(|_| g.event()).collect::<Result<_>>()?,
            x16: g1.alloc(slots * batch * d * 2)?,
            rows: g1.alloc(tmax * 8 * 4)?,
            wrow: g1.alloc(tmax * 8 * 4)?,
            gx16: g1.alloc(sub * d * 2)?,
            act16: g1.alloc(2 * sub * d * 2)?,
            gg: g1.alloc(sub * inter * 4)?,
            gu: g1.alloc(sub * inter * 4)?,
            h16: g1.alloc(sub * inter * 2)?,
            go: g1.alloc(sub * d * 4)?,
            w16: g1.alloc(2 * 3 * inter * d * 2)?,
            ev_wready: [g1.event()?, g1.event()?],
            ev_wfree: [g1.event()?, g1.event()?],
            gu_stream: if gu_par_on() { Some(stream(|h| h.gu_stream.as_ref(), &|| g1.hi_stream())?) } else { None },
            ev_gx: g1.event()?,
            ev_gu: g1.event()?,
            out: g1.alloc(batch * d * 4)?,
            x_host: pinned(|h| &h.x_host, tmax * d * 2)?,
            out_host,
            out_dev,
            idx_host: pinned(|h| &h.idx_host, tmax * 8 * 4 * 2)?,
            ev_x16: g.event()?,
            ev_xout: g.event()?,
            ev_out: (0..ev_n).map(|_| g1.event()).collect::<Result<_>>()?,
            sub,
            k,
            ev: if std::env::var_os("LUMA_PROF").is_some() { Some([g1.timed_event()?, g1.timed_event()?, g1.timed_event()?, g1.timed_event()?]) } else { None },
            ev_sready,
            ev_sfree,
            g1_stage,
            copy_stream,
        })
    }

    /// [DS-P38] Staging slots of `eb` bytes on GPU1 from `g1_stage` (64 MiB).
    fn stage_slots(&self, eb: usize) -> Vec<u64> {
        let eb = eb.div_ceil(256) * 256;
        if eb == 0 || self.ev_sready.is_empty() {
            return vec![];
        }
        let Some(st) = self.g1_stage.as_ref() else { return vec![] };
        (0..st.bytes / eb).map(|i| st.ptr + (i * eb) as u64).take(self.ev_sready.len()).collect()
    }

    /// GPU1's device memory these buffers hold (the dashboard's VRAM breakdown)
    pub(crate) fn vram_bytes(&self) -> usize {
        let base: usize = [&self.x16, &self.rows, &self.wrow, &self.gx16, &self.act16, &self.gg, &self.gu, &self.h16, &self.go, &self.w16, &self.out].iter().map(|b| b.bytes).sum();
        base + self.g1_stage.as_ref().map_or(0, |b| b.bytes)
    }
}

pub(crate) const SUB: usize = 256; // indexer queries per pass (bounds the [queries][positions] score matrix)
/// the same in buffers sized to the prompt: as fast, and half the scores' memory lets a chunk be longer
const SUB_SIZED: usize = SUB / 2;

/// The bytes `new`'s allocations take from a slab on `g` (`Gpu::with_carve`), one more behind them included: the same ones
/// carved at an address nothing reads. Free VRAM before and after real ones would count the driver's 2 MiB blocks too, which
/// depend on every allocation made earlier.
pub(super) fn extent<T>(g: &Gpu, new: impl FnOnce() -> Result<T>) -> Result<usize> {
    const DRY: u64 = 1 << 44;
    g.with_carve(DRY, 1 << 40, || {
        let bufs = new()?;
        let end = g.alloc(1)?.ptr;
        drop(bufs);
        Ok((end - DRY) as usize + 4096)
    })
}

/// LUMA_PF_RUN_AHEAD (read once; default 14336, 0 = off): of a prompt's first chunk, so many rows (whole passes) go ahead through
/// the first layers while the Engram rows of the others are still being read: that read takes longer than the layers before the
/// first engram layer from about 22,000 rows on. Gives the rows and the layer both parts are together again at. How far they go
/// follows the chunk's size (a run of the same prompt cuts alike): the read takes 22 ms per 1,024 rows, the rows ahead 70 ms a
/// layer, on the reference machine; at most to the second engram layer, whose rows come in one piece.
fn run_ahead(c: &crate::model::Config, sub: usize, tn: usize) -> Option<(usize, usize)> {
    static ROWS: std::sync::LazyLock<usize> = std::sync::LazyLock::new(|| std::env::var("LUMA_PF_RUN_AHEAD").ok().and_then(|v| v.parse().ok()).unwrap_or(14336));
    let (rows, first) = (*ROWS / sub * sub, *c.engram_layers.first()?);
    let upto = (tn / 3072).saturating_sub(4).min(c.engram_layers.get(1).copied().unwrap_or(c.cand_layer));
    (rows > 0 && first > 0 && upto > first && tn >= rows + 8192).then_some((rows, upto))
}

/// Rows of a chunk: the first one's position, how many, whether they end the prompt and whether each gives logits
#[derive(Clone, Copy)]
struct Span {
    p0: usize,
    tn: usize,
    last: bool,
    all_logits: bool,
}

impl PrefillBufs {
    /// The buffers as a chunk of the rows lo..hi alone has them: what holds a row each starts at `lo`, the passes' own are shared.
    ///
    /// # Safety
    /// The view shares the buffers and events of `self`, which must outlive it, and is never dropped as one of its own.
    unsafe fn view(&self, c: &crate::model::Config, lo: usize, hi: usize, h_elem: usize) -> std::mem::ManuallyDrop<PrefillBufs> {
        let mut v = std::mem::ManuallyDrop::new(unsafe { std::ptr::read(self) });
        let x = if self.narrow { 2 } else { 4 };
        let b = &mut *v;
        for (b, row) in [
            (&mut b.h, c.hc * c.dim * h_elem),
            (&mut b.x, c.dim * x),
            (&mut b.a, c.dim * 4),
            (&mut b.mix_a, 24 * 4),
            (&mut b.mix_f, 24 * 4),
            (&mut b.winidx, c.window * 4),
            (&mut b.pos, 4),
            (&mut b.compidx, c.idx_topk * 4),
            (&mut b.sel, 8 * 4),
            (&mut b.wts, 8 * 4),
            (&mut b.rows, 8 * 4),
            (&mut b.wrow, 8 * 4),
        ] {
            (b.ptr, b.bytes) = (b.ptr + (lo * row) as u64, (hi - lo) * row);
        }
        v.tmax = hi - lo;
        v
    }

    /// `extent` of the buffers `new` makes
    pub(super) fn extent(g: &Gpu, m: &Model, tmax: usize, score_ctx: usize, narrow: bool) -> Result<usize> {
        extent(g, || PrefillBufs::new(g, m, tmax, score_ctx, narrow))
    }

    /// `score_ctx`: the positions the indexer's score rows, candidate masks and top-k scratch hold (the whole context, or
    /// what the prompt reaches)
    pub fn new(g: &Gpu, m: &Model, tmax: usize, score_ctx: usize, narrow: bool) -> Result<PrefillBufs> {
        let c = &m.cfg;
        let tmax = tmax.max(1);
        let sub = std::env::var("LUMA_PREFILL_SUB").ok().and_then(|v| v.parse().ok()).unwrap_or(2048usize).clamp(1, tmax);
        let f = |n: usize| g.alloc(n * 4);
        let hq = c.n_heads * c.head_dim;
        let max_in = hq.max(c.hc * c.dim).max(6144);
        // the widest dense matrix; where a chunk is one pass the Engram projection's rows go in groups that fit
        let max_w = (32768 * 1280).max(c.dim * 8192).max(c.n_experts * c.dim).max(if tmax > sub { 25600 * 6144 } else { 0 });
        anyhow::ensure!(c.idx_heads == 32 && c.idx_dim == 128, "indexer_score_i8 is built for 32 heads x 128");
        anyhow::ensure!(3 * c.inter * c.dim <= max_w && c.top_k <= 8, "prefill buffers: unexpected expert shape");
        // two Q8_0 experts; half as large again where a chunk is one pass (`prestage` fills them)
        let stage = 3 * c.inter * c.dim / 32 * 34 + 4096;
        let stage = if tmax > sub { stage } else { stage / 2 * 3 };
        let nb = score_ctx / c.cand_block + 1;
        let qrows = if narrow { SUB_SIZED } else { SUB };
        let e = if narrow { 2 } else { 4 };
        anyhow::ensure!((!prefill_i8() && pf_m1_i8() == 0) || sub % 4 == 0, "LUMA_PREFILL_I8 / LUMA_PF_M1_I8 need LUMA_PREFILL_SUB % 4 == 0 (int8 GEMM rows)");
        Ok(PrefillBufs {
            tmax,
            sub,
            narrow,
            xp: if narrow { Some(f(sub * c.dim)?) } else { None },
            nbmax: nb,
            h: g.alloc(tmax * c.hc * c.dim * e)?,
            x: g.alloc(tmax * c.dim * e)?,
            a: f(tmax * c.dim)?,
            mix_a: f(tmax * 24)?,
            mix_f: f(tmax * 24)?,
            wins: g.alloc((c.window + tmax) * c.head_dim * 2)?,
            winidx: g.alloc(tmax * c.window * 4)?,
            pos: g.alloc(tmax * 4)?,
            compidx: g.alloc(tmax * c.idx_topk * 4)?,
            sel: g.alloc(tmax * 8 * 4)?,
            wts: f(tmax * 8)?,
            rows: g.alloc(tmax * 8 * 4)?,
            wrow: f(tmax * 8)?,
            qr: f(sub * c.q_lora)?,
            q: f(sub * hq)?,
            kv: f(sub * c.head_dim)?,
            o: f(sub * hq)?,
            r: f(sub * c.o_groups * c.o_lora)?,
            act16: g.alloc(sub * max_in * 2)?,
            lat: f(sub * c.head_dim)?,
            ckv: f(sub * c.head_dim)?,
            csc: f(sub * c.head_dim)?,
            iq: f(sub * c.idx_heads * c.idx_dim)?,
            iq_codes: (g.alloc(sub * c.idx_heads * c.idx_dim)?, g.alloc(sub * c.idx_heads * c.idx_dim / 32 * 4)?),
            iw: f(sub * c.idx_heads)?,
            ns: g.alloc(sub.max(SUB) * 4)?,
            tmp: f(sub * 25600.max(c.n_experts))?,
            gx16: g.alloc(sub * c.dim * 2)?,
            gg: f(sub * c.inter)?,
            gu: f(sub * c.inter)?,
            h16: g.alloc(sub * c.inter * 2)?,
            go: f(sub * c.dim)?,
            i8s: f(2 * c.inter + c.dim + 2 * (sub + 4))?,
            i8d: f(32768 + sub)?,
            w16: g.alloc(max_w * 2)?,
            score: f(if tmax > 4096 { (qrows * score_ctx).max(4096 * c.dim) } else { qrows * score_ctx })?,
            keep: g.alloc(qrows * nb)?,
            keep_tail: g.alloc((c.n_layers - 1 - c.cand_layer) * c.window * nb)?,
            topk_scratch: g.alloc(crate::gpumodel::topk_scratch_bytes(c, score_ctx, qrows))?,
            estage: [g.alloc(stage)?, g.alloc(stage)?],
            ev_ready: (0..MAX_STAGES).map(|_| g.event()).collect::<Result<_>>()?,
            ev_free: (0..MAX_STAGES).map(|_| g.event()).collect::<Result<_>>()?,
            ev_moe: g.event()?,
            ev_tail: (0..tmax.div_ceil(sub)).map(|_| g.event()).collect::<Result<_>>()?,
            ev_pre: (0..if prestage_on() || pf_prestage_slab() { MAX_PRESTAGE } else { 0 }).map(|_| g.event()).collect::<Result<_>>()?,
            ev_pre_free: {
                let ev = g.event()?;
                g.record(ev, false)?;
                ev
            },
            ev_dq: [g.event()?, g.event()?],
            ev_w16free: [g.event()?, g.event()?],
            ev_gx: g.event()?,
            ev_gu: g.event()?,
            ev_eng: [g.event()?, g.event()?],
            logits: f(c.vocab)?,
            attn_tc: crate::attn::SparseAttnTc::new(g)?,
            score_ctx,
            qrows,
            slab_end: 0,
        })
    }

    /// Staging slots of `eb` bytes for a layer's streamed experts: the two staging buffers and `o` (the
    /// attention output, dead from the layer's routed experts on until the next layer's attention) cut into slots, at
    /// most LUMA_PREFILL_STAGES (default and cap MAX_STAGES). With two slots the copy of the expert after next waited
    /// for the current one's kernels, so each few-token expert stalled the main stream on its copy even when the
    /// layer's kernels took longer than its copies; a deeper ring lets the side stream copy ahead through them.
    ///
    /// `o_only`: the two buffers hold the layer's prestaged experts (`prestage`)
    fn stage_slots(&self, eb: usize, o_only: bool) -> Vec<u64> {
        static N: std::sync::LazyLock<usize> =
            std::sync::LazyLock::new(|| std::env::var("LUMA_PREFILL_STAGES").ok().and_then(|v| v.parse().ok()).unwrap_or(MAX_STAGES).clamp(2, MAX_STAGES));
        let n = *N;
        let eb = eb.div_ceil(256) * 256;
        [&self.estage[0], &self.estage[1], &self.o].iter().skip(if o_only { 2 } else { 0 }).flat_map(|b| (0..b.bytes / eb).map(move |i| b.ptr + (i * eb) as u64)).take(n).collect()
    }

    /// chunk row `t` of `x`, and the attention's f32 input rows of the pass starting there
    fn x_row(&self, t: usize, dim: usize) -> u64 {
        self.x.ptr + (t * dim * if self.narrow { 2 } else { 4 }) as u64
    }
    fn attn_x(&self, r0: usize, dim: usize) -> u64 {
        self.xp.as_ref().map_or_else(|| self.x_row(r0, dim), |b| b.ptr)
    }
    /// kernel name `f32_x`, or its form for a bf16 `x`
    fn xk(&self, f32_x: &'static str, bf16_x: &'static str) -> &'static str {
        if self.narrow { bf16_x } else { f32_x }
    }

    /// LUMA_VRAM_LOG's breakdown: (group, bytes)
    pub(crate) fn vram_parts(&self) -> Vec<(&'static str, usize)> {
        let s = |b: &[&Buf]| b.iter().map(|b| b.bytes).sum::<usize>();
        vec![
            ("chunk h", self.h.bytes),
            ("chunk x / a / mixes / window / tables", s(&[&self.x, &self.a, &self.mix_a, &self.mix_f, &self.wins, &self.winidx, &self.pos, &self.compidx, &self.sel, &self.wts, &self.rows, &self.wrow])),
            ("pass tmp", self.tmp.bytes),
            ("pass act16", self.act16.bytes),
            ("pass q / o", s(&[&self.q, &self.o])),
            ("pass other", s(&[&self.qr, &self.kv, &self.r, &self.lat, &self.ckv, &self.csc, &self.iq, &self.iq_codes.0, &self.iq_codes.1, &self.iw, &self.ns, &self.gx16, &self.gg, &self.gu, &self.h16, &self.go, &self.i8s, &self.i8d])),
            ("w16", self.w16.bytes),
            ("indexer score / keep / top-k", s(&[&self.score, &self.keep, &self.keep_tail, &self.topk_scratch])),
            ("expert staging", s(&[&self.estage[0], &self.estage[1]])),
        ]
    }
}

/// staging slots at most (PrefillBufs::stage_slots)
const MAX_STAGES: usize = 16;
/// prestaged experts per layer at most (GpuModel::prestage)
const MAX_PRESTAGE: usize = 192;
/// LUMA_PF_EXACT_CONE (read once; default on, 0 off): from layer 20 on, a prompt's last chunk runs each layer in full only on
/// the rows the next layer reads (the last layer: the row of the logits). The rows before them leave what later tokens read
/// of the layer, its window KV. 0: one window of rows more, and layer 20 from a pass border on
fn pf_exact_cone() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| !std::env::var("LUMA_PF_EXACT_CONE").is_ok_and(|v| v == "0"));
    *ON
}
/// LUMA_PF_PRESTAGE_AHEAD (read once; default 16384, 0 = off): a pass of at most so many rows prestages the experts the next
/// layer's router picks for this layer's FFN input (`route_ahead`)
fn pf_prestage_ahead() -> usize {
    static N: std::sync::LazyLock<usize> = std::sync::LazyLock::new(|| std::env::var("LUMA_PF_PRESTAGE_AHEAD").ok().and_then(|v| v.parse().ok()).unwrap_or(16384));
    *N
}
/// The bytes `prestage` copies for a pass of `n` rows it has a guess for: about what GPU0's link carries until the layer's
/// first expert copy (0.7 ms and 2.9 us a row to the picks on an RTX 5090, 28 GB/s; past 2,048 rows 45 KB a row, the best of 45, 60 and 80)
fn ahead_bytes(n: usize) -> usize {
    30_000_000 + 80_000 * n.min(2048) + 45_000 * n.saturating_sub(2048)
}
/// the (sampled) rows an expert must be guessed for: one or two are often wrong
const AHEAD_ROWS: u32 = 3;
/// LUMA_PF_G0_FIRST (read once; default 4, 0 = off): so many of GPU0's expert copies are issued before GPU1's experts, whose
/// few hundred calls keep the host for up to a millisecond a layer
fn pf_g0_first() -> usize {
    static V: std::sync::LazyLock<usize> = std::sync::LazyLock::new(|| std::env::var("LUMA_PF_G0_FIRST").ok().and_then(|v| v.parse().ok()).unwrap_or(4));
    *V
}
/// LUMA_PREFILL_PRESTAGE=1 (read once; default off): legacy single-GPU prestage into pb.h tail
pub(crate) fn prestage_on() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| std::env::var("LUMA_PREFILL_PRESTAGE").is_ok_and(|v| v == "1"));
    *ON
}
/// LUMA_PF_PRESTAGE_SLAB (default on, 0 = off): pre-stage hottest non-resident arena experts into unused pb_slab
/// (and pb.h tail) on pre_stream during each layer's attention pass (works on single- and dual-GPU, bit-exact).
pub(crate) fn pf_prestage_slab() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| !std::env::var("LUMA_PF_PRESTAGE_SLAB").is_ok_and(|v| v == "0"));
    *ON
}
/// LUMA_PF_ENGRAM_FP16_ACC (Class A, default off, 1 = on): use CUBLAS_COMPUTE_16F + engram_gate_t_f16 for engram_kv.
fn pf_engram_fp16_acc() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| std::env::var("LUMA_PF_ENGRAM_FP16_ACC").is_ok_and(|v| v == "1"));
    *ON
}
/// [DS-P23e] LUMA_PREFILL_DQ_AHEAD: 0 = off, 1 = always on, 2 (default) = adaptive (on when layer n > 4096)
pub(crate) fn dq_ahead_mode() -> u8 {
    static M: std::sync::LazyLock<u8> = std::sync::LazyLock::new(|| match std::env::var("LUMA_PREFILL_DQ_AHEAD").ok().as_deref() {
        Some("0") => 0,
        Some("1") => 1,
        _ => 2,
    });
    *M
}
/// [DS-P23e] LUMA_PREFILL_GU_PAR (default on, 0 = off): overlap up GEMM on gu_stream beside gate GEMM
pub(crate) fn gu_par_on() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| !std::env::var("LUMA_PREFILL_GU_PAR").is_ok_and(|v| v == "0"));
    *ON
}
/// [DS-P20] LUMA_PF_ENGRAM_RING (read once; default on, 0 off): compact `(idx, ubuf)` from `engram_rows` and
/// parallel pass-by-pass expand into a 2-slot pinned ring carved from `PinStage::buf` (+0 MB RssAnon), bit-exact.
fn pf_engram_ring() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| !std::env::var("LUMA_PF_ENGRAM_RING").is_ok_and(|v| v == "0"));
    *ON
}
/// [DS-P22] LUMA_PF_IDX_CLEAN (read once; default on, 0 off): GPU-filled `lat_pos`/`ns` (no `htod_sync`), fused
/// `topk_blockmax` on `cand_layer` (`indexer_score_i8_bmax`), and SUB=256 `keep_tail` block-skipping on decoder
/// index layers (`indexer_score_i8_mask`), bit-exact.
fn pf_idx_clean() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| !std::env::var("LUMA_PF_IDX_CLEAN").is_ok_and(|v| v == "0"));
    *ON
}
/// [DS-P33] LUMA_PF_TAIL_DMA (read once; default on, 0 off): DMA GPU1/CPU partial sums into VRAM (`pb.go`/`pb.score`)
/// via Copy Engine instead of SM-blocking zero-copy PCIe `add_inplace`, and fuse `add_inplace + round_bf16 + hc_post`
/// into `moe_tail_fused`, bit-exact.
fn pf_tail_dma() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| !std::env::var("LUMA_PF_TAIL_DMA").is_ok_and(|v| v == "0"));
    *ON
}
/// [DS-P34] LUMA_PF_T16_FUSE (read once; default on, 0 off): fuse `pack_f16 + t16_pre` into `pack_t16_pre` and use
/// vectorized `t16_post_ld_v4` on EXL3 dense prefill GEMMs, bit-exact.
fn pf_t16_fuse() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| !std::env::var("LUMA_PF_T16_FUSE").is_ok_and(|v| v == "0"));
    *ON
}
/// LUMA_PF_Q_BF16 (read once; default on, 0 off): q_b's GEMM epilogue (f16 -> f32, t16 post, forward RoPE, bf16)
/// in one kernel into a bf16 q buffer that `sparse_attn_tc_fast_qbf16` reads directly, bit-exact.
fn pf_q_bf16() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| !std::env::var("LUMA_PF_Q_BF16").is_ok_and(|v| v == "0"));
    *ON
}
/// LUMA_PF_H_BF16 (read once; default on, 0 off): a chunk's hyper-connection streams `pb.h` stored as bf16. Every kernel
/// that writes them rounds to bf16 first, and a text chunk's embedding rows are bf16 values (`embed_bf16`), so the narrow
/// store is bit-exact and halves both `h`'s bytes per token and the VRAM traffic of the hc kernels. Off for a prompt with
/// image rows (f32 values) and under the legacy hc-dot kernels (LUMA_HC_OLD, LUMA_HC_DOTS_T).
pub(crate) fn pf_h_bf16() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
        !std::env::var("LUMA_PF_H_BF16").is_ok_and(|v| v == "0") && std::env::var_os("LUMA_HC_OLD").is_none() && std::env::var_os("LUMA_HC_DOTS_T").is_none()
    });
    *ON
}
/// LUMA_PF_G1_ROWS (read once; default 18432): the most chunk rows GPU1's prefill buffers take at once; a longer chunk's
/// rows go through GPU1 in batches (g1_batch), so LUMA_PF_CHUNK_ADAPT past it takes no VRAM from GPU1's experts
pub(crate) fn pf_g1_rows() -> usize {
    static N: std::sync::LazyLock<usize> = std::sync::LazyLock::new(|| std::env::var("LUMA_PF_G1_ROWS").ok().and_then(|v| v.parse().ok()).filter(|&n: &usize| n >= 1024).unwrap_or(18432));
    *N
}
/// LUMA_PF_G1_EARLY (read once; default on, 0 off): of a chunk that takes GPU1 several batches of rows (LUMA_PF_G1_ROWS),
/// each batch starts once its rows are routed, so all but the last run beside GPU0's attention over the later rows. GPU1's
/// share of the arena experts is settled before the routing (g1_streams).
pub(crate) fn pf_g1_early() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| !std::env::var("LUMA_PF_G1_EARLY").is_ok_and(|v| v == "0"));
    *ON
}
/// LUMA_PF_G1_STREAMS (read once; default 16): under LUMA_PF_G1_EARLY, the arena experts of a layer GPU1 streams beside its
/// resident ones, the hottest of the ranking. Each costs GPU1 its copy once per batch (PCIe bounds GPU1 here, whatever
/// the expert's rows), so the ones with the most rows spare GPU0 the most
fn pf_g1_streams() -> usize {
    static N: std::sync::LazyLock<usize> = std::sync::LazyLock::new(|| std::env::var("LUMA_PF_G1_STREAMS").ok().and_then(|v| v.parse().ok()).unwrap_or(16));
    *N
}
/// Whether the current switches allow PrefillBufs::narrow: the fused attention tail and the fused MoE tail write bf16 rows,
/// the CPU's rows are gathered (LUMA_HYBRID_ROWS), and the f16 GEMM path reads them
pub(crate) fn pf_narrow() -> bool {
    pf_h_bf16() && pf_attn_fuse() && pf_ship_overlap() && !prefill_i8() && std::env::var("LUMA_HYBRID_ROWS").map_or(true, |v| v != "0")
}
/// whether an f16 value has a bf16 equal to it (at most 8 significant bits; f16's subnormals are bf16 normals)
fn f16_is_bf16(b: u16) -> bool {
    let m = b & 0x3ff;
    if b & 0x7c00 != 0 { m & 7 == 0 } else { m < 256 || (m < 512 && m & 1 == 0) || m & 3 == 0 }
}
/// LUMA_PF_F16_DIRECT (read once; default on, 0 off): feed f16-acc GEMM outputs directly into fused T16 epilogues
/// (`t16_post_gu_pre_f16`, `t16_post_scatter_add_f16`, `t16_post_ld_f16*`) instead of staging via `qwp_f16_f32`, bit-exact.
fn pf_f16_direct() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| !std::env::var("LUMA_PF_F16_DIRECT").is_ok_and(|v| v == "0"));
    *ON
}
/// [DS-P35] LUMA_PF_ENGRAM_SMT (read once; default on, 0 off): pin `engram_pool` to SMT siblings (`engram_cpus`, 16..31)
/// instead of `all_cpus` (0..31) so background engram gather does not preempt `CpuMoe` on P-cores 0..13, bit-exact.
fn pf_engram_smt() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| !std::env::var("LUMA_PF_ENGRAM_SMT").is_ok_and(|v| v == "0"));
    *ON
}

/// LUMA_ENGRAM_SCALE_PACK=N (default 1; 0 off): the first N Engram layers' FP8 scales in RAM (engram_scales.rs). Decode's
/// first Engram layer waits for its rows, and a scale that has left the page cache is one more read of the storage.
fn engram_scale_pack() -> usize {
    static N: std::sync::LazyLock<usize> = std::sync::LazyLock::new(|| std::env::var("LUMA_ENGRAM_SCALE_PACK").ok().and_then(|v| v.parse().ok()).unwrap_or(1));
    *N
}

/// [DS-P40] LUMA_PF_ENGRAM_SCALE_WARM (default on; =0 off): warm engram_layers[0]'s FP8 scale tensor into OS page cache at load.
fn pf_engram_scale_warm() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| !std::env::var("LUMA_PF_ENGRAM_SCALE_WARM").is_ok_and(|v| v == "0"));
    *ON
}

/// [DS-P40] LUMA_PF_ENGRAM_ODIRECT (default on; =0 off): read engram_layers[0]'s FP8 weight part via O_DIRECT in prefill so weight churn never evicts warmed scales.
fn pf_engram_odirect() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| !std::env::var("LUMA_PF_ENGRAM_ODIRECT").is_ok_and(|v| v == "0"));
    *ON
}

/// [DS-P41] LUMA_PF_ENGRAM_NOZERO (default on; =0 off): avoid single-thread zero-fill of engram `ubuf` before parallel first-touch writes.
fn pf_engram_nozero() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| !std::env::var("LUMA_PF_ENGRAM_NOZERO").is_ok_and(|v| v == "0"));
    *ON
}

/// [DS-P43] LUMA_PF_ENGRAM_BF16 (default on; =0 off): store FP8 engram `ubuf` and pinned ring expansion as raw `u16` BF16
/// bits (bit-exact to `round_bf16` f32), halving RAM, expand writes, and PCIe H2D traffic.
fn pf_engram_bf16() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| !std::env::var("LUMA_PF_ENGRAM_BF16").is_ok_and(|v| v == "0"));
    *ON
}
/// [DS-P36] LUMA_PF_MOE_SCHED (read once; default on, 0 off): fused 3-matrix `dequant_m1_f16_3` on GPU0+GPU1, zero-alloc
/// counting sort, early GPU0 `rows/wrow` + compact `gather_rows/dtoh_side` + `CpuMoe` kickoff before GPU1 enqueue, and
/// `ev_moe.sync()` inside `cpu_fn`, bit-exact.
fn pf_moe_sched() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| !std::env::var("LUMA_PF_MOE_SCHED").is_ok_and(|v| v == "0"));
    *ON
}
/// [DS-P37] LUMA_PF_ATTN_FUSE (read once; default on, 0 off): fuse `hc_pre + rmsnorm` (`hc_pre_rms_rows`),
/// `ablate_rows + hc_post + hc_pre + rmsnorm` (`attn_tail_fused`), `fake_fp8 + pack_t16_pre` on `o_a`
/// (`pack_t16_pre_fp8`), and `round_bf16 + pack_t16_pre` on `o_b` (`pack_t16_pre_bf16`), bit-exact.
fn pf_attn_fuse() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| !std::env::var("LUMA_PF_ATTN_FUSE").is_ok_and(|v| v == "0"));
    *ON
}
/// [DS-P44] LUMA_PF_SHIP_OVERLAP (default on): ship x rows to GPU1 on GPU0's side stream right after each attention
/// pass's `attn_tail_fused`, overlapping `to_f16` + D2H + GPU1 H2D behind remaining attention passes (zero main-stream
/// wait on `ev_xout`, +0 B VRAM, bit-exact).
fn pf_ship_overlap() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| !std::env::var("LUMA_PF_SHIP_OVERLAP").is_ok_and(|v| v == "0"));
    *ON
}
/// [DS-P45] LUMA_PF_CPU_BATCH (default 12; 0 off): parallel `h.out` zeroing behind `dtoh_side(h.x)`, sparse `(row, weight)`
/// lists instead of dense `cpu_w`, and L3-resident expert batching in `forward_t16` in strict `0..ne` order (bit-exact).
fn pf_cpu_batch() -> usize {
    static V: std::sync::LazyLock<usize> = std::sync::LazyLock::new(|| {
        std::env::var("LUMA_PF_CPU_BATCH").ok().and_then(|v| v.parse().ok()).unwrap_or(12)
    });
    *V
}
/// [DS-P38] LUMA_G1_STREAM (Class A, default off, 1 on): 3-way hybrid split streaming medium-token arena experts
/// to GPU1 (RTX 3090) over PCIe 4.0 x8 via a 64 MiB staging ring + dedicated copy stream.
fn g1_stream_on() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| std::env::var("LUMA_G1_STREAM").is_ok_and(|v| v == "1"));
    *ON
}
fn g1_stream_bps() -> f64 {
    static V: std::sync::LazyLock<f64> =
        std::sync::LazyLock::new(|| std::env::var("LUMA_HYBRID_G1_GBS").ok().and_then(|v| v.parse::<f64>().ok()).unwrap_or(11.5) * 1e9);
    *V
}
fn g1_res_s_per_exp() -> f64 {
    static V: std::sync::LazyLock<f64> =
        std::sync::LazyLock::new(|| std::env::var("LUMA_HYBRID_G1_RES_MS").ok().and_then(|v| v.parse::<f64>().ok()).unwrap_or(0.18) * 1e-3);
    *V
}
fn g1_tok_s() -> f64 {
    static V: std::sync::LazyLock<f64> =
        std::sync::LazyLock::new(|| std::env::var("LUMA_HYBRID_G1_TOK_US").ok().and_then(|v| v.parse::<f64>().ok()).unwrap_or(1.5) * 1e-6);
    *V
}
/// [DS-P39] LUMA_G1_OUT_BF16 (Class A, default off, 1 on): transfer GPU1's partial MoE sum back to GPU0 as bf16
/// instead of f32 (halves GPU1 D2H and GPU0 moe_tail H2D traffic; +0 MB VRAM).
fn g1_out_bf16() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| std::env::var("LUMA_G1_OUT_BF16").is_ok_and(|v| v == "1"));
    *ON
}

/// [DS-P46] LUMA_DS_PF_FP16_ACC (Class A, default off):
///   0 = off (default, FP32-acc cuBLAS, bit-exact)
///   1 = GPU0 (RTX 5090 sm_120) routed experts only (gate/up/down via CUBLAS_COMPUTE_16F)
///   2 = GPU0 routed experts + dense attention/MLA + shared expert
/// LUMA_G1_PF_FP16_ACC (Class A, default off, 1 on): use CUBLAS_COMPUTE_16F + direct f16 T16 epilogues on GPU1
/// routed experts (doubles Ampere FP16 tensor throughput).
fn g1_pf_fp16_acc() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| std::env::var("LUMA_G1_PF_FP16_ACC").is_ok_and(|v| v == "1"));
    *ON
}

fn ds_pf_fp16_acc() -> u8 {
    static M: std::sync::LazyLock<u8> = std::sync::LazyLock::new(|| match std::env::var("LUMA_DS_PF_FP16_ACC").ok().as_deref() {
        Some("1") => 1,
        Some("2") => 2,
        _ => 0,
    });
    *M
}

/// LUMA_PREFILL_PIN (default on; 0 turns it off): the file-tier experts a prefill layer streams (on neither
/// GPU0 nor the arena) are brought by helper threads (LUMA_PREFILL_PIN_THREADS, default 8, on LUMA_PREFILL_PIN_CPUS) into
/// a ring of pinned huge-page host slots (LUMA_PREFILL_PIN_MB, default 512) as soon as the layer is routed (pin_alloc,
/// LUMA_PREFILL_PIN_IO: O_DIRECT reads, or copies from the mapping), and DMA'd from there into the usual device staging
/// slots.
/// Without it the driver stages the pageable file mapping itself, which ran at 14.0 GB/s in the 7K-token nsys trace
/// (2026-11-12, 14.6 GB of the prefill's 63 GB of copies) against 26.4 GB/s from the pinned arena, and blocks the
/// enqueueing thread for each copy. 98b6214 copied the mapping into 8 slots (7K second turn 5.81 -> 5.22 s); the page
/// faults behind it read the NVMe at ~3.3 GB/s and the enqueueing thread still waited 1.98 s of a 5.5 s 7K prefill for
/// them. The same bytes reach the same device slots: the same outputs.
pub(crate) struct PinStage {
    buf: crate::gpu::HostBuf,
    /// bytes per slot: the largest file-tier expert's three 4 KiB-aligned file ranges
    slot: usize,
    /// per slot: recorded on the side stream after its last DMA
    ev: Vec<crate::gpu::Event>,
    /// the GGUF shards opened with O_DIRECT (None: LUMA_PREFILL_PIN_IO=mapping), and the mappings' (base address,
    /// length), to find a matrix's file range
    files: Option<Vec<std::fs::File>>,
    bases: Vec<(usize, usize)>,
}

/// where a matrix of the mapped GGUF lies: (shard, 4 KiB-aligned file range [a0, a1), the matrix's offset
/// in that range)
fn file_range(bases: &[(usize, usize)], src: &[u8]) -> (usize, usize, usize, usize) {
    const AL: usize = 4096;
    let (addr, end) = (src.as_ptr() as usize, src.as_ptr() as usize + src.len());
    let shard = bases.iter().position(|&(b, len)| addr >= b && end <= b + len).expect("expert matrix outside the GGUF mappings");
    let fo = addr - bases[shard].0;
    let (a0, a1) = (fo / AL * AL, (fo + src.len()).div_ceil(AL) * AL);
    (shard, a0, a1, fo - a0)
}

/// LUMA_PREFILL_PIN (read once; default on, 0 off): PinStage
pub(crate) fn pin_on() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| !std::env::var("LUMA_PREFILL_PIN").is_ok_and(|v| v == "0"));
    *ON
}
/// LUMA_ROUTE_EARLY (read once; default on, 0 off): prefill_moe runs every router pass, copies the routing to pinned host
/// memory, then runs the shared expert's passes, and the host plans the routed experts while the GPU runs the shared
/// expert (else router and shared expert pass by pass, then the routing's download, which waited for both)
pub(crate) fn route_early() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| !std::env::var("LUMA_ROUTE_EARLY").is_ok_and(|v| v == "0"));
    *ON
}
/// LUMA_EMBED_PIN (read once; default on, 0 off): prefill_pass's chunk inputs through ChunkIn
pub(crate) fn embed_pin() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| !std::env::var("LUMA_EMBED_PIN").is_ok_and(|v| v == "0"));
    *ON
}

/// LUMA_EMBED_PIN: a prefill chunk's embedding rows on their way up, pinned and kept across chunks (prefill_pass): the distinct
/// tokens' f16 rows, or [cap][dim] f32; `ev` follows the last chunk's copies out of them
pub(crate) struct ChunkIn {
    /// EMB_ROWS f32 rows at most: a longer chunk's go up in halves of the buffer, in turn (`ev_emb`)
    emb: crate::gpu::HostBuf,
    ev: crate::gpu::Event,
    ev_emb: [crate::gpu::Event; 2],
    cap: usize,
}
// Two 4K slabs suffice for the f32 path. F16 uploads keep their distinct-row gather
// even when all tokens of a long chunk differ: send the table in slices.
const EMB_ROWS: usize = 8192;

impl ChunkIn {
    fn new(g: &Gpu, cap: usize, dim: usize) -> Result<ChunkIn> {
        let bytes = cap * 4 + cap.min(EMB_ROWS) * dim * 4;
        Ok(ChunkIn { emb: crate::gpu::HostBuf::new(bytes)?, ev: g.event()?, ev_emb: [g.event()?, g.event()?], cap })
    }
}
/// A prefill's host-side times and counts since the server last took them (always on: a few Instants per
/// layer), for its per-request timing line: the waits on the file-tier reader threads and on the Engram row gather,
/// the CPU experts' compute (beside the GPU's), and the slowest layer's MoE call on the host (a stall anywhere in a
/// layer's MoE shows there, since each call waits for the layer's routing)
#[derive(Clone, Debug, Default)]
pub struct PrefillTimes {
    pub file_wait: std::time::Duration,
    pub engram_wait: std::time::Duration,
    pub cpu_experts: std::time::Duration,
    pub file_jobs: usize,
    pub cache_hits: usize,
    pub moe_total: std::time::Duration,
    pub moe_max: std::time::Duration,
    pub moe_max_layer: usize,
}

/// LUMA_PREFILL_PIN_CACHE (read once; default on, 0 off): a file-tier expert whose pages are all in the
/// page cache is copied from the mapping instead of read again with O_DIRECT, which bypasses the page cache. Decode reads
/// the file tier through the mapping, so the experts it used last stay cached, and a short agent turn's prefill routes
/// to many of them. The same bytes either way.
fn pin_cache_on() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| !std::env::var("LUMA_PREFILL_PIN_CACHE").is_ok_and(|v| v == "0"));
    *ON
}

/// LUMA_PREFILL_PIN_CACHE: whether every page of `m`, a slice of a file mapping, is in the page cache
fn mapped_resident(m: &[u8]) -> bool {
    const PG: usize = 4096;
    let a0 = m.as_ptr() as usize / PG * PG;
    let a1 = (m.as_ptr() as usize + m.len()).div_ceil(PG) * PG;
    let mut v = vec![0u8; (a1 - a0) / PG];
    // SAFETY: [a0, a1) lies in a live GGUF shard mapping (mappings are page-aligned); mincore only reports residency
    let r = unsafe { libc::mincore(a0 as *mut libc::c_void, a1 - a0, v.as_mut_ptr()) };
    r == 0 && v.iter().all(|&b| b & 1 == 1)
}

/// LUMA_SLOW_LAYER_MS (read once; default 1000): a prefill layer that waits longer than this for its
/// file-tier experts logs a warning with the reader threads' timings
fn slow_layer_ms() -> u64 {
    static N: std::sync::LazyLock<u64> = std::sync::LazyLock::new(|| std::env::var("LUMA_SLOW_LAYER_MS").ok().and_then(|v| v.parse().ok()).unwrap_or(1000));
    *N
}

/// prefill's persistent helper threads, made once and parked between uses (cpu::pool::Pool), each pool
/// behind a lock (one prefill uses it at a time): the file-tier readers (LUMA_PREFILL_PIN_THREADS on
/// LUMA_PREFILL_PIN_CPUS; they also decode a chunk's embedding rows), the hybrid's CPU-expert caller (on the first
/// LUMA_AUX_CPUS), and the Engram row gather (128 on every CPU, parked as soon as idle). Spawning them per layer and per
/// chunk (~500 threads in a small turn) put thread creation, which waits for the process's mmap lock, on the time to
/// the first token.
fn pool_lock(p: &'static std::sync::LazyLock<std::sync::Mutex<crate::cpu::pool::Pool>>) -> std::sync::MutexGuard<'static, crate::cpu::pool::Pool> {
    p.lock().unwrap_or_else(|e| e.into_inner())
}
fn reader_pool() -> std::sync::MutexGuard<'static, crate::cpu::pool::Pool> {
    static P: std::sync::LazyLock<std::sync::Mutex<crate::cpu::pool::Pool>> = std::sync::LazyLock::new(|| {
        let c = if crate::cpu::pool::pin_cpus().is_empty() { crate::cpu::pool::all_cpus() } else { crate::cpu::pool::pin_cpus() };
        let cpus: Vec<usize> = (0..pin_threads()).map(|t| c[t % c.len()]).collect();
        std::sync::Mutex::new(crate::cpu::pool::Pool::new(&cpus, std::time::Duration::from_millis(1)))
    });
    pool_lock(&P)
}
fn caller_pool() -> std::sync::MutexGuard<'static, crate::cpu::pool::Pool> {
    static P: std::sync::LazyLock<std::sync::Mutex<crate::cpu::pool::Pool>> = std::sync::LazyLock::new(|| {
        let cpu = crate::cpu::pool::aux_cpus().first().copied().unwrap_or(crate::cpu::pool::all_cpus()[0]);
        std::sync::Mutex::new(crate::cpu::pool::Pool::new(&[cpu], std::time::Duration::from_millis(1)))
    });
    pool_lock(&P)
}
/// make the helper pools (at model load; the readers only with LUMA_PREFILL_PIN, the Engram gather only with
/// Engram tables)
pub(crate) fn warm_helpers(engram: bool) {
    if pin_on() {
        drop(reader_pool());
    }
    drop(caller_pool());
    if engram {
        drop(engram_pool());
    }
}
/// LUMA_WARM (read once; default on, 0 off): `GpuModel::warm` at load
pub(crate) fn warm_on() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| !std::env::var("LUMA_WARM").is_ok_and(|v| v == "0"));
    *ON
}

/// [DS-P23a] LUMA_PF_ONCE_DQ (default on; 0 = off): coalesced smem dequant_m1x_f16_opt + dequant dense attention,
/// shared expert, and Engram matrices once per layer into disjoint slices of pb.w16 when a layer runs multiple sub-passes.
fn pf_once_dq() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| !std::env::var("LUMA_PF_ONCE_DQ").is_ok_and(|v| v == "0"));
    *ON
}

/// Pre-dequantized F16 pointers inside pb.w16 for all dense matrices of one layer's prefill_attention passes.
struct AttnW16 {
    q_a: u64,
    q_b: u64,
    kv: u64,
    o_a: Vec<u64>,
    o_b: u64,
    comp_kv: u64,
    comp_gate: u64,
    idx_k: u64,
    idx_q_b: u64,
    idx_proj: u64,
}

/// Whether every embedding value is a bf16 value (LUMA_PF_H_BF16 needs it): a BF16 table is; an F16 one converted from a
/// bf16 checkpoint is too, checked value by value. Run at the start of the load, whose page cache drop then takes the
/// table's pages again (read later they pushed out the Engram scales warmed for the first prompt)
pub(super) fn embed_is_bf16(e: &crate::model::Mat) -> bool {
    match e.ty {
        GType::BF16 => true,
        GType::F16 => {
            let b = e.bytes();
            let per = b.len().div_ceil(16).next_multiple_of(4096);
            std::thread::scope(|s| {
                let h: Vec<_> = b
                    .chunks(per)
                    .map(|p| s.spawn(move || p.chunks(8192).all(|q| q.chunks_exact(2).fold(true, |ok, v| ok & f16_is_bf16(u16::from_le_bytes([v[0], v[1]]))))))
                    .collect();
                h.into_iter().all(|t| t.join().expect("embedding check thread"))
            })
        }
        _ => false,
    }
}

impl GpuModel<'_> {
    /// bytes of one value of `pb.h` in the current pass (LUMA_PF_H_BF16)
    fn h_elem(&self) -> usize {
        if self.pf_hb { 2 } else { 4 }
    }
    /// chunk row `t` of `pb.h`
    fn h_row(&self, pb: &PrefillBufs, t: usize) -> u64 {
        pb.h.ptr + (t * self.m.cfg.hc * self.m.cfg.dim * self.h_elem()) as u64
    }
    /// kernel `f32_h`, or its form for a bf16 `pb.h`
    fn hk(&self, f32_h: &'static str, bf16_h: &'static str) -> crate::gpu::Kernel {
        self.k[if self.pf_hb { bf16_h } else { f32_h }]
    }

    /// LUMA_WARM: the first prompt's one-time costs paid at load, without running the model (no token goes through it,
    /// so no state, pick count, lookahead statistic or cache moves): LUMA_PREFILL_PIN's pinned staging (`pin_alloc`, as
    /// the first prefill makes it), LUMA_EMBED_PIN's pinned chunk inputs at the prefill buffers' rows (a first chunk
    /// makes them at most that size, so none is made later), and the GEMM library (`warm_gemm`). Logs one line.
    pub(crate) fn warm(&mut self) -> Result<()> {
        let t0 = std::time::Instant::now();
        self.g.sync_all()?;
        if pin_on() && self.pin.is_none() {
            self.pin_alloc()?;
        }
        let t_pin = t0.elapsed();
        let t1 = std::time::Instant::now();
        let tmax = self.pb.as_ref().map_or(0, |p| p.tmax);
        if embed_pin() && tmax >= 1024 && self.chunk_in.is_none() {
            let c = &self.m.cfg;
            self.chunk_in = Some(ChunkIn::new(&self.g, tmax.max(pf_chunk_adapt()), c.dim)?);
        }
        let t_in = t1.elapsed();
        let (shapes, t_gemm, eng_note) = std::thread::scope(|s| -> Result<_> {
            let eng_h = self.m.engram.as_ref().map(|tabs| {
                s.spawn(move || -> Result<String> {
                    let mut note = String::new();
                    for li in 0..engram_scale_pack() {
                        if let Some((bytes, odd, secs)) = tabs.pack_scales(li)? {
                            note += &format!(", engram L{li} scales packed {secs:.2} s ({:.2} GB in RAM, {odd} rows whole)", bytes as f64 / 1e9);
                        }
                    }
                    if tabs.packed_scales(0).is_none() && pf_engram_scale_warm() && let Some((bytes, secs)) = tabs.warm_scale(0)? {
                        note += &format!(", engram L0 scales {secs:.2} s ({:.2} GB)", bytes as f64 / 1e9);
                    }
                    Ok(note)
                })
            });
            let t2 = std::time::Instant::now();
            let shapes = self.warm_gemm()?;
            let t_gemm = t2.elapsed();
            let eng_note = eng_h.map_or(Ok(String::new()), |h| h.join().expect("engram scales thread"))?;
            Ok((shapes, t_gemm, eng_note))
        })?;
        let s = |d: std::time::Duration| d.as_secs_f64();
        eprintln!(
            "warm-up at load: {:.2} s (pinned staging {:.2} s, chunk inputs {:.2} s, GEMM library {:.2} s over {shapes} products{eng_note}; LUMA_WARM=0: at first use)",
            s(t0.elapsed()),
            s(t_pin),
            s(t_in),
            s(t_gemm)
        );
        Ok(())
    }

    /// The GEMM library's handle (and LUMA_PREFILL_GU_PAR's second one on its stream) and the kernels it picks, loaded
    /// by products of every shape a prefill pass multiplies (the layers' dense matrices, the grouped output projection,
    /// the router, the routed experts; their int8 forms under LUMA_PREFILL_I8) at pass rows 1, 2, 4, .. and
    /// LUMA_PREFILL_SUB (a pass's rows fall between). Operands and outputs are prefill buffers that every pass or chunk
    /// writes before it reads them (act16, w16, and tmp or the chunk's residual rows h, whichever is larger), idle
    /// until the first prompt; the library picks a kernel from the shape, types and device alone, so no later product
    /// changes. Synchronous; the products run.
    fn warm_gemm(&self) -> Result<usize> {
        let Some(pb) = self.pb.as_ref() else { return Ok(0) };
        let (c, g) = (&self.m.cfg, &self.g);
        // (0: f16, 1: bf16, 2: int8; inputs, outputs, output row stride)
        let mut shapes = std::collections::BTreeSet::new();
        let i8 = prefill_i8();
        for l in &self.layers {
            let dense = [Some(&l.q_a), Some(&l.q_b), Some(&l.kv), Some(&l.o_b), l.comp_kv.as_ref(), l.comp_gate.as_ref(), l.idx_q_b.as_ref(), l.idx_proj.as_ref(), l.idx_k.as_ref(), Some(&l.sh_gate), Some(&l.sh_up), Some(&l.sh_down), l.engram_kv.as_ref()];
            for w in dense.into_iter().flatten() {
                let (k, out) = w.m1.as_ref().map_or((w.cols, w.rows), |m| (m.k, m.n));
                shapes.insert((0u8, k, out, out));
            }
            for w in [Some(&l.q_b), Some(&l.o_b), l.engram_kv.as_ref()].into_iter().flatten().filter(|w| i8 && w.m1.is_none() && !w.act_fp8) {
                shapes.insert((2, w.cols, w.rows, w.rows));
            }
        }
        shapes.insert((0, c.n_heads * c.head_dim / c.o_groups, c.o_lora, c.o_groups * c.o_lora));
        shapes.insert((1, c.dim, c.n_experts, c.n_experts));
        for (k, out) in [(c.dim, c.inter), (c.inter, c.dim)] {
            shapes.insert((0, k, out, out));
            if i8 || pf_m1_i8() & 1 != 0 {
                shapes.insert((2, k, out, out));
            }
        }
        for l in &self.layers {
            for w in [(&l.q_b, I8_QOB), (&l.o_b, I8_QOB), (&l.o_a, I8_OSH), (&l.sh_gate, I8_OSH), (&l.sh_down, I8_OSH)].into_iter().filter(|w| dense_i8(w.0, w.1)) {
                let m = w.0.m1.as_ref().unwrap();
                shapes.insert((2, m.k, m.n, m.n));
            }
        }
        let mut rows: std::collections::BTreeSet<usize> = (0..usize::BITS).map(|i| 1usize << i).take_while(|&n| n < pb.sub).collect();
        rows.insert(pb.sub);
        // (the int8 products' kernels change with the row count more often)
        let i8_rows: std::collections::BTreeSet<usize> = rows.iter().filter(|&&n| pf_m1_i8() >= 1 && n >= 16 && n < pb.sub).flat_map(|&n| [n / 4 * 5, n / 4 * 6, n / 4 * 7]).collect();
        let (y, ybytes) = if pb.h.bytes > pb.tmp.bytes { (pb.h.ptr, pb.h.bytes) } else { (pb.tmp.ptr, pb.tmp.bytes) };
        let fits = |n: usize, k: usize, out: usize, ldy: usize, eb: usize| n * k * eb <= pb.act16.bytes && out * k * eb <= pb.w16.bytes && n * ldy * 4 <= ybytes;
        let (x, w) = (pb.act16.ptr, pb.w16.ptr);
        let mut done = 0;
        for &n in rows.union(&i8_rows) {
            for &(kind, k, out, ldy) in shapes.iter().filter(|s| s.0 == 2 || rows.contains(&n)) {
                let eb = if kind == 2 { 1 } else { 2 };
                if !fits(n, k, out, ldy, eb) || (kind == 2 && (n % 4 != 0 || k % 4 != 0 || out % 4 != 0 || ldy % 4 != 0)) {
                    continue;
                }
                match kind {
                    0 => {
                        if ds_pf_fp16_acc() >= 2 || (ds_pf_fp16_acc() == 1 && ((k == c.dim && out == c.inter) || (k == c.inter && out == c.dim))) {
                            g.gemm_f16h_c16(x, w, y, n, k, out, out)?;
                        } else {
                            g.gemm_f16(x, w, y, n, k, out, ldy)?;
                        }
                    }
                    1 => g.gemm_bf16(x, w, y, n, k, out, ldy)?,
                    _ => g.gemm_i8(x, w, y, n, k, out, ldy)?,
                }
                done += 1;
            }
        }
        g.sync()?;
        // LUMA_PREFILL_GU_PAR: the up product on its own stream, through the second handle
        if let Some(s) = self.gu_stream.as_ref() {
            for &n in rows.union(&i8_rows).filter(|&&n| fits(n, c.dim, c.inter, c.inter, 2)) {
                if pf_m1_i8() & 1 != 0 && n % 4 == 0 {
                    g.gemm_i8_bg(s, x, w, y, n, c.dim, c.inter, c.inter)?;
                }
                if !rows.contains(&n) {
                    continue;
                }
                if ds_pf_fp16_acc() >= 1 {
                    g.gemm_f16h_c16_bg(s, x, w, y, n, c.dim, c.inter, c.inter)?;
                } else {
                    g.gemm_f16_bg(s, x, w, y, n, c.dim, c.inter, c.inter)?;
                }
                done += 1;
            }
            g.sync_bg(s)?;
        }
        Ok(done)
    }
}

const ENGRAM_THREADS: usize = 128;
fn engram_pool() -> std::sync::MutexGuard<'static, crate::cpu::pool::Pool> {
    static P: std::sync::LazyLock<std::sync::Mutex<crate::cpu::pool::Pool>> = std::sync::LazyLock::new(|| {
        let c = if pf_engram_smt() { crate::cpu::pool::engram_cpus() } else { crate::cpu::pool::all_cpus() };
        let cpus: Vec<usize> = (0..ENGRAM_THREADS).map(|t| c[t % c.len()]).collect();
        std::sync::Mutex::new(crate::cpu::pool::Pool::new(&cpus, std::time::Duration::ZERO))
    });
    pool_lock(&P)
}

/// PinStage's reader threads (LUMA_PREFILL_PIN_THREADS, default 8)
fn pin_threads() -> usize {
    static N: std::sync::LazyLock<usize> =
        std::sync::LazyLock::new(|| std::env::var("LUMA_PREFILL_PIN_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(8).clamp(1, 32));
    *N
}
/// LUMA_LEND drops and allocates the buffers again for every prompt: their events go with them
impl Drop for PrefillBufs {
    fn drop(&mut self) {
        let one = [&self.ev_moe, &self.ev_pre_free, &self.ev_gx, &self.ev_gu];
        for e in self.ev_ready.iter().chain(&self.ev_free).chain(&self.ev_tail).chain(&self.ev_pre).chain(&self.ev_dq).chain(&self.ev_w16free).chain(&self.ev_eng).chain(one) {
            e.destroy();
        }
    }
}

/// Engram gather payload: flat `[tn][per][hd]` f32 (`LUMA_PF_ENGRAM_RING=0`), compact f32 `(idx, ubuf)`
/// (`LUMA_PF_ENGRAM_RING=1`, `LUMA_PF_ENGRAM_BF16=0` or GGUF engram), or compact raw BF16 `u16` `(idx, ubuf)`
/// (`LUMA_PF_ENGRAM_RING=1`, `LUMA_PF_ENGRAM_BF16=1`, FP8 engram).
enum EngramData {
    Flat(Vec<f32>),
    Compact { idx: Vec<u32>, ubuf: Vec<f32> },
    CompactBf16 { idx: Vec<u32>, ubuf: Vec<u16> },
}

/// Expand `idx` (`nrows` row indices into `ubuf`, each `hd` elements) into `dst` (`nrows * hd` elements) in parallel
/// on `reader_pool` (single-threaded for tiny slices).
fn expand_engram_slice<T: Copy + Send + Sync>(idx: &[u32], ubuf: &[T], hd: usize, dst: &mut [T]) {
    let nrows = idx.len();
    if nrows == 0 {
        return;
    }
    if nrows <= 256 {
        for (o, &u) in dst.chunks_exact_mut(hd).zip(idx.iter()) {
            let off = u as usize * hd;
            o.copy_from_slice(&ubuf[off..off + hd]);
        }
        return;
    }
    let per_thr = nrows.div_ceil(pin_threads()).max(64);
    let parts: Vec<std::sync::Mutex<(&mut [T], &[u32])>> = dst.chunks_mut(per_thr * hd).zip(idx.chunks(per_thr)).map(std::sync::Mutex::new).collect();
    reader_pool().run(&|ctx: &crate::cpu::pool::Ctx| {
        for ci in (ctx.id..parts.len()).step_by(ctx.n) {
            let mut g = parts[ci].lock().unwrap();
            let (out, idxs) = &mut *g;
            for (o, &u) in out.chunks_exact_mut(hd).zip(idxs.iter()) {
                let off = u as usize * hd;
                o.copy_from_slice(&ubuf[off..off + hd]);
            }
        }
    });
}

/// A chunk's Engram rows for engram layer `eidx` ([tn][per][hd]): the chunk is hist[base..base + tn].
/// Hashes per token, distinct rows read with pread/O_DIRECT by engram_pool's 128 threads (no page faults on the mapping, so the NVMe
/// queue stays deep: 2.7x the reads per second of 32 threads faulting the mapping; rayon's pool shares cores with the
/// spinning CPU-expert workers). With `LUMA_PF_ENGRAM_RING` (default on) returns compact `(idx, ubuf)` so the 402 MB
/// per-layer expansion is skipped and `prefill_engram` expands pass-by-pass into a 2-slot pinned ring.
fn engram_rows(m: &Model, hist: &[i64], base: usize, tn: usize, eidx: usize) -> Result<EngramData> {
    let c = &m.cfg;
    let tabs = m.engram.as_ref().ok_or_else(|| anyhow::anyhow!("engram tables not loaded"))?;
    let hd = c.engram_dim;
    let per = (c.engram_ngram - 1) * c.engram_heads;
    let t_h = std::time::Instant::now();
    let ring = pf_engram_ring();
    let ids: Vec<u64> = if ring && tn > 0 {
        let offsets = m.engram_layer_offsets(eidx);
        let mut ids = vec![0u64; tn * per];
        if tn >= 512 {
            let n_chunks = 16usize.min(tn.div_ceil(256));
            let per_chunk = tn.div_ceil(n_chunks);
            let parts: Vec<std::sync::Mutex<(usize, &mut [u64])>> =
                ids.chunks_mut(per_chunk * per).enumerate().map(|(ci, ch)| std::sync::Mutex::new((ci * per_chunk, ch))).collect();
            engram_pool().run(&|ctx: &crate::cpu::pool::Ctx| {
                let Some(part) = parts.get(ctx.id) else { return };
                let mut g = part.lock().unwrap();
                let (t0, ch) = &mut *g;
                for (j, out) in ch.chunks_exact_mut(per).enumerate() {
                    m.engram_hashes_into(hist, base + *t0 + j, eidx, &offsets, out);
                }
            });
        } else {
            for (t, out) in ids.chunks_exact_mut(per).enumerate() {
                m.engram_hashes_into(hist, base + t, eidx, &offsets, out);
            }
        }
        ids
    } else {
        (0..tn).flat_map(|t| m.engram_hashes_for(&hist[..base + t + 1], eidx)).collect()
    };
    let t_hash = t_h.elapsed().as_secs_f64();
    let compact = ring && ids.len() <= u32::MAX as usize;
    let (uniq, compact_idx): (Vec<u64>, Vec<u32>) = if compact {
        let (uniq, idx) = if ids.len() >= 4096 {
            const B: usize = 16;
            let max_id = tabs.rows[eidx].max(1) as u128;
            let mut buckets: Vec<Vec<(u64, u32)>> = (0..B).map(|_| Vec::with_capacity(ids.len() / B + 64)).collect();
            for (i, &id) in ids.iter().enumerate() {
                let b = (((id as u128) * (B as u128)) / max_id).min((B - 1) as u128) as usize;
                buckets[b].push((id, i as u32));
            }
            let b_mut: Vec<std::sync::Mutex<&mut Vec<(u64, u32)>>> = buckets.iter_mut().map(std::sync::Mutex::new).collect();
            engram_pool().run(&|ctx: &crate::cpu::pool::Ctx| {
                if let Some(bm) = b_mut.get(ctx.id) {
                    bm.lock().unwrap().sort_unstable_by_key(|&(id, _)| id);
                }
            });
            drop(b_mut);
            let mut uniq: Vec<u64> = Vec::with_capacity(ids.len());
            let mut idx: Vec<u32> = vec![0u32; ids.len()];
            for b in &buckets {
                for &(id, pos) in b {
                    if uniq.last() != Some(&id) {
                        uniq.push(id);
                    }
                    idx[pos as usize] = (uniq.len() - 1) as u32;
                }
            }
            (uniq, idx)
        } else {
            let mut order: Vec<(u64, u32)> = ids.iter().enumerate().map(|(i, &id)| (id, i as u32)).collect();
            order.sort_unstable_by_key(|&(id, _)| id);
            let mut uniq: Vec<u64> = Vec::with_capacity(ids.len());
            let mut idx: Vec<u32> = vec![0u32; ids.len()];
            for &(id, pos) in &order {
                if uniq.last() != Some(&id) {
                    uniq.push(id);
                }
                idx[pos as usize] = (uniq.len() - 1) as u32;
            }
            (uniq, idx)
        };
        (uniq, idx)
    } else {
        let mut uniq: Vec<u64> = ids.clone();
        uniq.sort_unstable();
        uniq.dedup();
        (uniq, Vec::new())
    };
    let n_elem = uniq.len() * hd;
    let use_odirect = eidx == 0 && pf_engram_odirect();
    let use_bf16 = compact && pf_engram_bf16() && tabs.fmt == crate::model::EngramFmt::Fp8;
    let per_thread = uniq.len().div_ceil(ENGRAM_THREADS).max(1);
    struct FreeAligned(*mut u8, std::alloc::Layout);
    impl Drop for FreeAligned {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe { std::alloc::dealloc(self.0, self.1) };
            }
        }
    }
    let out = if use_bf16 {
        let mut ubuf: Vec<u16> = if pf_engram_nozero() {
            let mut v = Vec::with_capacity(n_elem);
            // SAFETY: every element in 0..n_elem is written by tabs.decode_bf16() before being read; on error we bail without reading `ubuf`.
            unsafe { v.set_len(n_elem) };
            v
        } else {
            vec![0u16; n_elem]
        };
        let parts: Vec<std::sync::Mutex<(&mut [u16], &[u64])>> = ubuf.chunks_mut(per_thread * hd).zip(uniq.chunks(per_thread)).map(std::sync::Mutex::new).collect();
        let err = std::sync::Mutex::new(None::<anyhow::Error>);
        engram_pool().run(&|ctx: &crate::cpu::pool::Ctx| {
            let Some(part) = parts.get(ctx.id) else { return };
            let mut g = part.lock().unwrap();
            let (chunk, idc) = &mut *g;
            let mut raw = vec![0u8; tabs.row_bytes()];
            if use_odirect {
                let lay = std::alloc::Layout::from_size_align(8192, 4096).unwrap();
                let ptr = unsafe { std::alloc::alloc(lay) };
                let _guard = FreeAligned(ptr, lay);
                let mut bounce = if ptr.is_null() {
                    None
                } else {
                    Some(unsafe { std::slice::from_raw_parts_mut(ptr, 8192) })
                };
                for (o, &row) in chunk.chunks_mut(hd).zip(idc.iter()) {
                    let r = match bounce.as_deref_mut() {
                        Some(b) => tabs.read_row_odirect_bf16(eidx, row, &mut raw, b, o),
                        None => tabs.read_row_bf16(eidx, row, &mut raw, o),
                    };
                    if let Err(e) = r {
                        *err.lock().unwrap() = Some(e);
                        return;
                    }
                }
            } else {
                for (o, &row) in chunk.chunks_mut(hd).zip(idc.iter()) {
                    if let Err(e) = tabs.read_row_bf16(eidx, row, &mut raw, o) {
                        *err.lock().unwrap() = Some(e);
                        return;
                    }
                }
            }
        });
        if let Some(e) = err.into_inner().unwrap_or_else(|e| e.into_inner()) {
            return Err(e);
        }
        EngramData::CompactBf16 { idx: compact_idx, ubuf }
    } else {
        let mut ubuf: Vec<f32> = if pf_engram_nozero() {
            let mut v = Vec::with_capacity(n_elem);
            // SAFETY: every element in 0..n_elem is written by tabs.decode() before being read; on error we bail without reading `ubuf`.
            unsafe { v.set_len(n_elem) };
            v
        } else {
            vec![0f32; n_elem]
        };
        // on engram_pool's persistent threads (it spawned 128 per call), each its share of the rows
        let parts: Vec<std::sync::Mutex<(&mut [f32], &[u64])>> = ubuf.chunks_mut(per_thread * hd).zip(uniq.chunks(per_thread)).map(std::sync::Mutex::new).collect();
        let err = std::sync::Mutex::new(None::<anyhow::Error>);
        engram_pool().run(&|ctx: &crate::cpu::pool::Ctx| {
            let Some(part) = parts.get(ctx.id) else { return };
            let mut g = part.lock().unwrap();
            let (chunk, idc) = &mut *g;
            let mut raw = vec![0u8; tabs.row_bytes()];
            if use_odirect {
                let lay = std::alloc::Layout::from_size_align(8192, 4096).unwrap();
                let ptr = unsafe { std::alloc::alloc(lay) };
                let _guard = FreeAligned(ptr, lay);
                let mut bounce = if ptr.is_null() {
                    None
                } else {
                    Some(unsafe { std::slice::from_raw_parts_mut(ptr, 8192) })
                };
                for (o, &row) in chunk.chunks_mut(hd).zip(idc.iter()) {
                    let r = match bounce.as_deref_mut() {
                        Some(b) => tabs.read_row_odirect(eidx, row, &mut raw, b, o),
                        None => tabs.read_row(eidx, row, &mut raw, o),
                    };
                    if let Err(e) = r {
                        *err.lock().unwrap() = Some(e);
                        return;
                    }
                }
            } else {
                for (o, &row) in chunk.chunks_mut(hd).zip(idc.iter()) {
                    if let Err(e) = tabs.read_row(eidx, row, &mut raw, o) {
                        *err.lock().unwrap() = Some(e);
                        return;
                    }
                }
            }
        });
        if let Some(e) = err.into_inner().unwrap_or_else(|e| e.into_inner()) {
            return Err(e);
        }
        if compact {
            EngramData::Compact { idx: compact_idx, ubuf }
        } else {
            let mut ebuf = vec![0f32; tn * per * hd];
            for (o, id) in ebuf.chunks_mut(hd).zip(&ids) {
                let u = uniq.binary_search(id).unwrap();
                o.copy_from_slice(&ubuf[u * hd..(u + 1) * hd]);
            }
            EngramData::Flat(ebuf)
        }
    };
    if std::env::var_os("LUMA_PROF").is_some() {
        eprintln!("engram L{}: {} rows, {} distinct; hash {:.0} ms, gather {:.0} ms", c.engram_layers[eidx], ids.len(), uniq.len(), t_hash * 1e3, (t_h.elapsed().as_secs_f64() - t_hash) * 1e3);
    }
    Ok(out)
}

/// A chunk's Engram rows being gathered on a helper thread, one message per engram layer (or part of one) in layer order:
/// prefill receives each at its layer, so the later layers' reads overlap the layers before them.
pub(crate) struct EngramRows {
    rx: std::sync::mpsc::Receiver<Result<EngramData>>,
    /// disconnects once the thread is done: the next chunk's gather waits for it rather than share the NVMe queue
    done: Option<std::sync::mpsc::Receiver<()>>,
    h: std::thread::JoinHandle<()>,
}

impl EngramRows {
    /// stop after the rows being gathered and wait for the thread
    fn discard(self) {
        drop(self.rx);
        let _ = self.h.join();
    }
}

/// The next chunk's EngramRows: that chunk starts at history index `start` with `toks`.
pub struct EngramJob {
    start: usize,
    toks: Vec<u32>,
    rows: EngramRows,
}

/// Gather a chunk's Engram rows on a helper thread, starting once `after` (another gather's `done`) disconnects. With `ahead`
/// the first engram layer's rows come in two messages, those of the chunk's first `ahead` tokens before the others'.
fn spawn_engram(m: &Model, hist: Vec<i64>, base: usize, tn: usize, after: Option<std::sync::mpsc::Receiver<()>>, ahead: Option<usize>) -> EngramRows {
    let ms: &'static Model = unsafe { std::mem::transmute::<&Model, &'static Model>(m) };
    let (tx, rx) = std::sync::mpsc::channel();
    let (done_tx, done) = std::sync::mpsc::channel::<()>();
    let h = std::thread::spawn(move || {
        let _done = done_tx;
        if let Some(a) = after {
            let _ = a.recv();
        }
        for eidx in 0..ms.cfg.engram_layers.len() {
            let mid = ahead.filter(|_| eidx == 0).unwrap_or(0);
            for (lo, hi) in [(0, mid), (mid, tn)] {
                if lo < hi && tx.send(engram_rows(ms, &hist, base + lo, hi - lo, eidx)).is_err() {
                    return; // discarded
                }
            }
        }
    });
    EngramRows { rx, done: Some(done), h }
}

impl GpuModel<'_> {
    /// Drop a pending Engram prefetch (another prompt, a rewind): wait for its thread, discard its rows.
    pub(crate) fn engram_job_discard(&mut self) {
        if let Some(j) = self.engram_job.take() {
            j.rows.discard();
        }
        self.engram_lookahead.clear();
    }

    /// The span row ([dim] f32) for prompt position `p` when it lies inside an image of the current prompt.
    fn image_row(&self, p: usize) -> Option<&[f32]> {
        let d = self.m.cfg.dim;
        self.images.iter().find(|(s, r)| p >= *s && p < s + r.len() / d).map(|(s, r)| &r[(p - s) * d..(p - s + 1) * d])
    }

    /// Engram history entry for `tk` at position `p`: image positions take no part in an n-gram (model.py: DEAD).
    fn engram_id(&self, p: usize, tk: u32) -> i64 {
        if self.image_row(p).is_some() { -1 } else { self.m.cfg.engram_token_map[tk as usize] as i64 }
    }
}

/// distinct rows the CPU's experts of one pass may read (Hybrid::cap): its pinned buffers' size. They hold the experts with
/// the fewest tokens, about 2,000 rows of a 24K chunk
const HYBRID_ROWS: usize = 24576;
/// Hybrid small-turn prefill. With few tokens per expert, prefill streams the experts that are neither
/// on the GPU nor needed from the file over PCIe (~21 GB/s), with the GPU mostly waiting on the copies. The CPU reads
/// the arena at ~3x that, so for each layer it takes the arena experts with the fewest tokens until its estimated time
/// (bytes / cpu_bps + tokens * tok_s) would pass the GPU's remaining copy time, and runs them with decode's int8
/// kernels (CpuMoe, its own pool on the decode pool's cores, idle during prefill) on a helper thread while the GPU
/// streams the rest; the sum is added after the GPU's experts. Results differ from the all-GPU path at the level of
/// decode's CPU experts (int8 activations). LUMA_HYBRID=0 off; LUMA_HYBRID_MAX (tokens per prefill pass, default
/// 4096), LUMA_HYBRID_TOK_US (CPU cost per token and expert, default 20), LUMA_HYBRID_LOG=1 per-layer timings.
pub(crate) struct Hybrid {
    cm: crate::cpu::moe::CpuMoe,
    /// the pass's FFN input (bf16 under `x16`) and the CPU's sum, [max_n][dim] f32 each, pinned: all rows (LUMA_HYBRID_ROWS=0: x arrives
    /// by an async copy during the router passes), else the CPU's rows only, in order (`rows`); the sum is added by
    /// GPU0 straight from host memory (out_dev)
    x: crate::gpu::HostBuf,
    out: crate::gpu::HostBuf,
    out_dev: u64,
    /// LUMA_HYBRID_ROWS (default on; 0 off): the rows the CPU's experts read and write, [max_n] u32 pinned (rows_dev as
    /// GPU0 addresses it): x is gathered for them after the routing and copied while the GPU runs the shared expert,
    /// the CPU works on them alone, and its sum is added back to them (a token with no CPU pick has a zero sum, which
    /// the full add read over PCIe for nothing)
    rows: crate::gpu::HostBuf,
    rows_dev: u64,
    compact: bool,
    /// `x` holds bf16 rows (`compact`, every expert in a T16 layout): the FFN input's values are bf16 ones (the router
    /// reads them so too), and the CPU widens 256 of them at a time
    x16: bool,
    max_n: usize,
    /// the rows x, out and rows hold (HYBRID_ROWS at most): the CPU's experts of a longer pass touch no more
    cap: usize,
    cpu_bps: f64,
    gpu_bps: f64,
    tok_s: f64,
    log: bool,
}

impl Hybrid {
    pub(crate) fn new(g: &Gpu, m: &Model) -> Result<Hybrid> {
        use crate::cpu::pool::{Pool, p_cores};
        let env = |k: &str, d: f64| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
        let n = std::env::var("LUMA_CPU_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(p_cores().len()).min(p_cores().len());
        let max_n = env("LUMA_HYBRID_MAX", 4096.0) as usize;
        let cap = max_n.min(HYBRID_ROWS);
        let dim = m.cfg.dim;
        let compact = std::env::var("LUMA_HYBRID_ROWS").map_or(true, |v| v != "0");
        let t16 = |ty: GType| crate::t16::k2(ty).is_some();
        let x16 = compact && pf_cpu_batch() > 0 && m.layers.iter().flat_map(|l| &l.experts).all(|x| t16(x.gate.ty) && t16(x.down.ty));
        let out = crate::gpu::HostBuf::new(cap * dim * 4)?;
        let out_dev = out.dev_ptr(g)?;
        let rows = crate::gpu::HostBuf::new(cap * 4)?;
        let rows_dev = rows.dev_ptr(g)?;
        Ok(Hybrid {
            // a short spin: the workers park between layers and right after the prefill, before decode's pool needs the cores
            cm: crate::cpu::moe::CpuMoe::new(Pool::new(&p_cores()[..n], std::time::Duration::from_millis(2))),
            x: crate::gpu::HostBuf::new(cap * dim * if x16 { 2 } else { 4 })?,
            cap,
            out,
            out_dev,
            rows,
            rows_dev,
            compact,
            x16,
            max_n,
            cpu_bps: env("LUMA_HYBRID_CPU_GBS", 50.0) * 1e9,
            gpu_bps: env("LUMA_HYBRID_GPU_GBS", 21.0) * 1e9,
            tok_s: env("LUMA_HYBRID_TOK_US", 20.0) * 1e-6,
            log: std::env::var_os("LUMA_HYBRID_LOG").is_some(),
        })
    }
}

/// int8 prefill GEMMs (default; LUMA_PREFILL_I8=0: f16): the routed experts and q_b / o_b / the Engram
/// projection (kernels/luma.cu, dequant_i8_rows ff.). 2026-10-19: 64K prompt 44.5 -> 38 s, held-out KL unchanged.
fn prefill_i8() -> bool {
    static M: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *M.get_or_init(|| std::env::var("LUMA_PREFILL_I8").map_or(true, |v| v != "0"))
}

/// gemm8's matrices, for LUMA_PREFILL_I8_SKIP (comma list of qb, ob, eng): those stay f16, the rest int8
const I8_QB: u8 = 1;
const I8_OB: u8 = 2;
const I8_ENG: u8 = 4;

/// LUMA_PREFILL_I8_SKIP's matrices as `I8_*` bits; an unknown name is an error naming it
fn parse_i8_skip(v: &str) -> Result<u8> {
    v.split(',').map(str::trim).filter(|t| !t.is_empty()).try_fold(0, |m, t| {
        Ok(m | match t {
            "qb" => I8_QB,
            "ob" => I8_OB,
            "eng" => I8_ENG,
            _ => bail!("LUMA_PREFILL_I8_SKIP: unknown matrix {t:?} (qb, ob, eng)"),
        })
    })
}

/// The prefill's settings a typo could break, checked when the model loads (a bad value is a load error, not a failed
/// prompt)
pub(super) fn check_env() -> Result<()> {
    parse_i8_skip(&std::env::var("LUMA_PREFILL_I8_SKIP").unwrap_or_default()).map(|_| ())
}

fn prefill_i8_skip() -> u8 {
    // valid: `check_env` passed at load
    static M: std::sync::LazyLock<u8> = std::sync::LazyLock::new(|| parse_i8_skip(&std::env::var("LUMA_PREFILL_I8_SKIP").unwrap_or_default()).unwrap_or(0));
    *M
}

fn type_id(t: GType) -> i32 {
    match t {
        GType::Fp8B32 => 1000,
        t => t as u32 as i32,
    }
}

/// T16 / EXL3 mul1 type ids as the prefill kernels take them: 1010-1012 / 1020-1023 stored layout (streamed
/// from the arena or the file), 3010-3012 / 3020-3023 repacked (GPU store, 2000 + id)
fn is_t16(ty: i32) -> bool {
    [1010..=1012, 1020..=1026, 3010..=3012, 3020..=3026].iter().any(|r| r.contains(&ty))
}

fn t16_k2(ty: i32) -> Result<usize> {
    crate::t16::k2(GType::from_id((ty % 2000) as u32)?).ok_or_else(|| anyhow::anyhow!("type {ty} is not T16"))
}

/// LUMA_PF_M1_I8's bits for the dense matrices: q_b and o_b; o_a and the shared expert
const I8_QOB: u8 = 2;
const I8_OSH: u8 = 4;
/// LUMA_PF_M1_I8 (read once; default 0): prefill's EXL3 mul1 products on int8 tensor cores (kernels/pf_m1_i8.cuh), a sum of
/// 1: the routed experts, on both GPUs; I8_QOB; I8_OSH. Class A
pub(crate) fn pf_m1_i8() -> u8 {
    static M: std::sync::LazyLock<u8> = std::sync::LazyLock::new(|| std::env::var("LUMA_PF_M1_I8").ok().and_then(|v| v.parse().ok()).unwrap_or(0));
    *M
}
/// Whether LUMA_PF_M1_I8 runs experts of types `gt` (gate, up) and `dt` (down) in int8: both EXL3 mul1 in one layout, of a
/// shape the int8 kernels' blocks hold
fn expert_i8(gt: i32, dt: i32, d: usize, inter: usize) -> bool {
    let m1 = |t: i32| is_t16(t) && t16_dequant_kernel(t).is_ok_and(|k| k == "dequant_m1_f16");
    pf_m1_i8() & 1 != 0 && m1(gt) && m1(dt) && (gt >= 2000) == (dt >= 2000) && d <= 5120 && inter <= 2304 && d % 128 == 0 && inter % 128 == 0
}
/// Whether LUMA_PF_M1_I8's `bit` runs the dense matrix `w` in int8: EXL3 of a type and shape its kernels hold
fn dense_i8(w: &DMat, bit: u8) -> bool {
    pf_m1_i8() & bit != 0 && w.m1.as_ref().is_some_and(|m| matches!(m.k2, 10 | 12) && m.k % 128 == 0 && m.k <= 10240 && m.n % 128 == 0)
}
/// Where gemm_m1_i8's products go: f32 rows, or q's bf16 rows with the forward RoPE (LUMA_PF_Q_BF16)
enum DenseOut {
    F32 { y: u64, ldy: usize },
    Q { y: u64, ldy: usize, pos: u64, compressed: bool },
}
/// One GPU's prefill expert buffers for the int8 passes (LUMA_PF_M1_I8): act16, gg, gu, h16 and go as the f16 passes use them
struct ExpertI8<'a> {
    g: &'a Gpu,
    k: &'a std::collections::HashMap<&'static str, crate::gpu::Kernel>,
    /// the gather kernel for x's type
    gather: &'static str,
    /// the up product's stream beside the gate's, with the events that order them
    gu: Option<(&'a crate::gpu::BgStream, crate::gpu::Event, crate::gpu::Event)>,
    act: u64,
    gg: u64,
    gup: u64,
    h: u64,
    go: u64,
    sub: usize,
    d: usize,
    inter: usize,
    lim: f32,
}
impl ExpertI8<'_> {
    /// An expert's rows `rows` (`ns`, weights `wts`) of x, its sums added into `out`: weights dequantized to int8 at `w`
    /// (gate, up, down), as stored at `src`, `tb` the trellis bytes of the gate / up and of the down
    #[allow(clippy::too_many_arguments)]
    fn pass(&self, x: u64, rows: u64, wts: u64, out: u64, w: [u64; 3], src: [u64; 3], tb: (u64, u64), ns: usize) -> Result<()> {
        let (g, k, d, inter) = (self.g, self.k, self.d, self.inter);
        let p = |a: u64| Arg::P(a);
        // the int8 rows take half of the f16 ones' place, their scales the other half
        let (xg, xu) = (self.act, self.act + (self.sub * d * 2) as u64);
        let (sg, su, sh) = (xg + (self.sub * d) as u64, xu + (self.sub * d) as u64, self.h + (self.sub * inter) as u64);
        // gemm_i8 takes multiples of 4 rows: the ones past ns multiply what the buffer holds, into rows nobody reads
        let n4 = ns.next_multiple_of(4);
        g.launch(k[self.gather], (ns as u32, 1, 1), 640, 0, &[p(x), p(rows), p(xg), p(xu), p(src[0] + tb.0), p(src[1] + tb.0), p(sg), p(su), Arg::I(d as i32)])?;
        if let Some((s, ev_gx, ev_gu)) = self.gu {
            g.record(ev_gx, false)?;
            g.wait_bg(ev_gx, s)?;
            g.gemm_i8_bg(s, xu, w[1], self.gup, n4, d, inter, inter)?;
            g.record_bg(ev_gu, s)?;
            g.gemm_i8(xg, w[0], self.gg, n4, d, inter, inter)?;
            g.wait(ev_gu, false)?;
        } else {
            g.gemm_i8(xg, w[0], self.gg, n4, d, inter, inter)?;
            g.gemm_i8(xu, w[1], self.gup, n4, d, inter, inter)?;
        }
        let svh = 2 * d as u64;
        g.launch(
            k["t16_post_gu_pre_i8"],
            (ns as u32, 1, 1),
            576,
            0,
            &[p(self.gg), p(self.gup), p(sg), p(su), p(src[0] + tb.0 + svh), p(src[1] + tb.0 + svh), p(src[2] + tb.1), p(wts), p(self.h), p(sh), Arg::I(inter as i32), Arg::F(self.lim)],
        )?;
        g.gemm_i8(self.h, w[2], self.go, n4, inter, d, d)?;
        g.launch(k["t16_post_scatter_add_i8"], (((d / 128 * ns) as u32).div_ceil(4), 1, 1), 128, 0, &[p(self.go), p(sh), p(src[2] + tb.1 + 2 * inter as u64), p(rows), p(out), Arg::I(d as i32), Arg::I(ns as i32)])
    }
}
/// the prefill dequant kernel of a T16-family type id: EXL3 mul1's or T16's
fn t16_dequant_kernel(ty: i32) -> Result<&'static str> {
    Ok(if crate::t16::mul1(GType::from_id((ty % 2000) as u32)?) { "dequant_m1_f16" } else { "dequant_t16_f16" })
}

impl GpuModel<'_> {
    /// The rows of each of GPU1's batches for a pass of `n` expert rows: all of them where `gp.batch` holds them, else whole
    /// passes of `sub` up to two thirds of it (the first batch starts, and the last one after the attention ends, sooner)
    fn g1_batch(&self, n: usize) -> usize {
        let gp = self.g1p.as_ref().unwrap();
        if n <= gp.batch { gp.batch } else { n.div_ceil(n.div_ceil(gp.batch * 2 / 3)).next_multiple_of(gp.sub).min(gp.batch) }
    }

    /// Enqueue GPU1's experts of layer `li` for batch `b` of the pass's `n` rows (`rows` a batch; x is on its way: ship_x_gpu1)
    /// and return without waiting: moe_tail makes GPU0's side stream wait for each pass of the output. `sel` / `wts` are the
    /// pass's routing, valid for this batch's rows. GPU1 runs its resident experts, then the arena experts `streams`.
    #[allow(clippy::too_many_arguments)]
    fn gpu1_rows(&self, li: usize, n: usize, b: usize, rows: usize, pb_sub: usize, sel: &[i32], wts: &[f32], streams: &[usize]) -> Result<()> {
        let c = &self.m.cfg;
        let k = c.top_k;
        let (g1, gp, s1) = (self.g1.as_ref().unwrap(), self.g1p.as_ref().unwrap(), self.exp1.as_ref().unwrap());
        let lo = b * rows;
        let nb = rows.min(n - lo);
        if b >= 2 {
            // (the first two went up during the attention passes; this one's slot is batch b - 2's, enqueued by now)
            self.x_to_gpu1(lo, nb, rows)?;
        }
        // grouped by expert, rows ascending: the counts, then each expert's place
        const NONE: usize = usize::MAX;
        let sel = &sel[lo * k..(lo + nb) * k];
        let mut at = vec![NONE; c.n_experts];
        let order: Vec<usize> = (0..c.n_experts).filter(|&e| s1.has_live(li, e)).chain(streams.iter().copied()).collect();
        for (i, &e) in order.iter().enumerate() {
            at[e] = i;
        }
        let mut cnt = vec![0usize; order.len()];
        for &e in sel {
            if at[e as usize] != NONE {
                cnt[at[e as usize]] += 1;
            }
        }
        let mut off: Vec<usize> = cnt.iter().scan(lo * k, |s, &n| Some(std::mem::replace(s, *s + n))).collect();
        let span = |i: usize| (cnt[i] > 0).then(|| (order[i], off[i], cnt[i]));
        let nres = order.len() - streams.len();
        let (spans, stream_spans): (Vec<_>, Vec<_>) = ((0..nres).filter_map(span).collect(), (nres..order.len()).filter_map(span).collect());
        // rows and weights through pinned memory: no host sync (the previous layer's copies out of this batch's part of
        // idx_host are done: GPU0's rows of this layer came after its sums of that one)
        let half = gp.idx_host.bytes / 8;
        let ih = unsafe { std::slice::from_raw_parts_mut(gp.idx_host.host_ptr() as *mut i32, 2 * half) };
        for (j, (&e, &w)) in sel.iter().zip(&wts[lo * k..(lo + nb) * k]).enumerate() {
            let i = at[e as usize];
            if i != NONE {
                ih[off[i]] = (j / k) as i32;
                ih[half + off[i]] = w.to_bits() as i32;
                off[i] += 1;
            }
        }
        let (i0, total) = (lo * k, cnt.iter().sum::<usize>());
        g1.bind();
        if total > 0 {
            g1.htod(gp.rows.ptr + (i0 * 4) as u64, &ih[i0..i0 + total])?;
            g1.htod(gp.wrow.ptr + (i0 * 4) as u64, &ih[half + i0..half + i0 + total])?;
        }
        self.gpu1_batch(li, lo, nb, (gp.slot.get() + b) % gp.slots, pb_sub, &spans, &stream_spans)?;
        if lo + nb == n {
            gp.slot.set((gp.slot.get() + b + 1) % gp.slots);
            if let Some(e) = &gp.ev {
                g1.record(e[3], false)?;
            }
        }
        self.g.bind();
        Ok(())
    }

    /// GPU1's experts of layer `li` on the chunk rows lo..lo + n, in slot `slot` of gp.x16; their sum to the host
    #[allow(clippy::too_many_arguments)]
    fn gpu1_batch(&self, li: usize, lo: usize, n: usize, slot: usize, pb_sub: usize, spans: &[(usize, usize, usize)], stream_spans: &[(usize, usize, usize)]) -> Result<()> {
        let c = &self.m.cfg;
        let (d, inter) = (c.dim, c.inter);
        let (g1, gp, s1) = (self.g1.as_ref().unwrap(), self.g1p.as_ref().unwrap(), self.exp1.as_ref().unwrap());
        let ml = &self.m.layers[li];
        let x16 = gp.x16.ptr + (slot * gp.batch * d * 2) as u64;
        g1.wait(gp.ev_in[slot], false)?;
        g1.memset(gp.out.ptr, n * d * 4)?;
        if let Some(e) = gp.ev.as_ref().filter(|_| lo == 0) {
            g1.record(e[1], false)?;
        }
        static PF_MOE_FUSE: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| !std::env::var("LUMA_PF_MOE_FUSE").is_ok_and(|v| v == "0"));
        let pf_moe_fuse = *PF_MOE_FUSE;
        let wgrid = |cols: usize, rows: usize| (((cols / 128 * rows) as u32).div_ceil(4), 1, 1);
        // [DS-P38] 3-stage pipeline for GPU1 streamed arena experts: copy_stream -> side stream dequant -> main stream GEMM
        let eb = stream_spans
            .iter()
            .filter_map(|&(e, _, _)| self.arena.and_then(|a| a.get(li, e)))
            .map(|[g, u, dn]| g.len() + u.len() + dn.len())
            .max()
            .unwrap_or(0);
        let slots = if eb > 0 { gp.stage_slots(eb) } else { vec![] };
        let nslots = slots.len();
        let cs = gp.copy_stream.as_ref();
        let mut s_issued = 0usize;
        if !stream_spans.is_empty() {
            anyhow::ensure!(nslots >= 2 && cs.is_some(), "GPU1 streaming needs >= 2 staging slots and copy_stream");
            for ev in &gp.ev_sfree[..nslots] {
                g1.record(*ev, false)?;
            }
        }
        let mut pump_g1 = |target: usize| -> Result<()> {
            let Some(cs) = cs else { return Ok(()) };
            let target = target.min(stream_spans.len());
            while s_issued < target {
                let e = stream_spans[s_issued].0;
                let [gb, ub, db] = self.arena.unwrap().get(li, e).unwrap();
                let s = s_issued % nslots;
                let base = slots[s];
                g1.wait_bg(gp.ev_sfree[s], cs)?;
                g1.htod_bg(cs, base, gb)?;
                g1.htod_bg(cs, base + gb.len() as u64, ub)?;
                g1.htod_bg(cs, base + (gb.len() + ub.len()) as u64, db)?;
                g1.record_bg(gp.ev_sready[s], cs)?;
                s_issued += 1;
            }
            Ok(())
        };
        if !stream_spans.is_empty() {
            pump_g1(nslots)?;
        }
        let nres = spans.len();
        // the side stream dequantizes expert i into slot i % 2 while the main stream multiplies expert i - 1
        // (the same values and the same main-stream order of GEMMs and scatter_adds as dequantizing in line)
        let msz = (inter * d * 2) as u64;
        for (i, &(e, off, nt)) in spans.iter().chain(stream_spans.iter()).enumerate() {
            let (wg, wu, wd, gt, dt, staged) = if i < nres {
                let (wg, wu, wd, gt, dt) = s1.slot_ptrs_live(li, e).unwrap();
                (wg, wu, wd, gt, dt, None)
            } else {
                let si = i - nres;
                pump_g1(si + nslots)?;
                let s = si % nslots;
                let base = slots[s];
                let [gb, ub, _] = self.arena.unwrap().get(li, e).unwrap();
                let ex = &ml.experts[e];
                g1.wait(gp.ev_sready[s], true)?;
                (base, base + gb.len() as u64, base + (gb.len() + ub.len()) as u64, type_id(ex.gate.ty), type_id(ex.down.ty), Some(s))
            };
            let (t16g, t16d) = (is_t16(gt), is_t16(dt));
            let tbg = if t16g { crate::t16::trellis_bytes(t16_k2(gt)?, d, inter) as u64 } else { 0 };
            let tbd = if t16d { crate::t16::trellis_bytes(t16_k2(dt)?, inter, d) as u64 } else { 0 };
            let b = i % 2;
            let slot = gp.w16.ptr + b as u64 * 3 * msz;
            g1.wait(gp.ev_wfree[b], true)?;
            let i8e = expert_i8(gt, dt, d, inter);
            let dq3_ok = i8e
                || pf_moe_sched()
                    && t16g
                    && t16d
                    && (gt >= 2000) == (dt >= 2000)
                    && t16_dequant_kernel(gt)? == "dequant_m1_f16"
                    && t16_dequant_kernel(dt)? == "dequant_m1_f16";
            if dq3_ok {
                let gx = d.div_ceil(512);
                let ng = gx * (inter / 16);
                let dx = inter.div_ceil(512);
                let blocks = (2 * ng + dx * (d / 16)) as u32;
                g1.launch_side(
                    gp.k[if i8e { "dequant_m1_i8_3" } else { "dequant_m1_f16_3" }],
                    (blocks, 1, 1),
                    512,
                    0,
                    &[
                        Arg::I(t16_k2(gt)? as i32),
                        Arg::I(t16_k2(dt)? as i32),
                        Arg::P(wg),
                        Arg::P(wu),
                        Arg::P(wd),
                        Arg::P(slot),
                        Arg::P(slot + msz),
                        Arg::P(slot + 2 * msz),
                        Arg::I(d as i32),
                        Arg::I(inter as i32),
                        Arg::I((gt >= 2000) as i32),
                    ],
                )?;
            } else {
                self.dequant16_g1(gt, wg, slot, inter, d)?;
                self.dequant16_g1(gt, wu, slot + msz, inter, d)?;
                self.dequant16_g1(dt, wd, slot + 2 * msz, d, inter)?;
            }
            g1.record(gp.ev_wready[b], true)?;
            g1.wait(gp.ev_wready[b], false)?;
            for s0 in (0..nt).step_by(gp.sub) {
                let ns = gp.sub.min(nt - s0);
                let rows_p = gp.rows.ptr + ((off + s0) * 4) as u64;
                let w_p = gp.wrow.ptr + ((off + s0) * 4) as u64;
                if i8e {
                    let gu = gp.gu_stream.as_ref().map(|s| (s, gp.ev_gx, gp.ev_gu));
                    let e = ExpertI8 { g: g1, k: &gp.k, gather: "gather_h_t16_pre2_i8", gu, act: gp.act16.ptr, gg: gp.gg.ptr, gup: gp.gu.ptr, h: gp.h16.ptr, go: gp.go.ptr, sub: gp.sub, d, inter, lim: c.swiglu_limit };
                    e.pass(x16, rows_p, w_p, gp.out.ptr, [slot, slot + msz, slot + 2 * msz], [wg, wu, wd], (tbg, tbd), ns)?;
                    continue;
                }
                static G1_PF_FUSE: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| !std::env::var("LUMA_G1_PF_FUSE").is_ok_and(|v| v == "0"));
                let g1_f16 = g1_pf_fp16_acc() && *G1_PF_FUSE && pf_moe_fuse && t16g && t16d;
                if *G1_PF_FUSE && pf_moe_fuse && t16g {
                    let act_u = gp.act16.ptr + (gp.sub * d * 2) as u64;
                    g1.launch(gp.k["gather_h_t16_pre2"], wgrid(d, ns), 128, 0, &[Arg::P(x16), Arg::P(rows_p), Arg::P(gp.act16.ptr), Arg::P(act_u), Arg::P(wg + tbg), Arg::P(wu + tbg), Arg::I(d as i32), Arg::I(ns as i32)])?;
                    if let Some(gs) = gp.gu_stream.as_ref() {
                        g1.record(gp.ev_gx, false)?;
                        g1.wait_bg(gp.ev_gx, gs)?;
                        if g1_f16 {
                            g1.gemm_f16h_c16_bg(gs, act_u, slot + msz, gp.gu.ptr, ns, d, inter, inter)?;
                        } else {
                            g1.gemm_f16_bg(gs, act_u, slot + msz, gp.gu.ptr, ns, d, inter, inter)?;
                        }
                        g1.record_bg(gp.ev_gu, gs)?;
                        if g1_f16 {
                            g1.gemm_f16h_c16(gp.act16.ptr, slot, gp.gg.ptr, ns, d, inter, inter)?;
                        } else {
                            g1.gemm_f16(gp.act16.ptr, slot, gp.gg.ptr, ns, d, inter, inter)?;
                        }
                        g1.wait(gp.ev_gu, false)?;
                    } else if g1_f16 {
                        g1.gemm_f16h_c16(gp.act16.ptr, slot, gp.gg.ptr, ns, d, inter, inter)?;
                        g1.gemm_f16h_c16(act_u, slot + msz, gp.gu.ptr, ns, d, inter, inter)?;
                    } else {
                        g1.gemm_f16(gp.act16.ptr, slot, gp.gg.ptr, ns, d, inter, inter)?;
                        g1.gemm_f16(act_u, slot + msz, gp.gu.ptr, ns, d, inter, inter)?;
                    }
                } else {
                    g1.launch(gp.k["gather_h"], ((d as u32).div_ceil(256), ns as u32, 1), 256, 0, &[Arg::P(x16), Arg::P(rows_p), Arg::P(gp.gx16.ptr), Arg::I(d as i32)])?;
                    if t16g {
                        g1.launch(gp.k["t16_pre"], wgrid(d, ns), 128, 0, &[Arg::P(gp.gx16.ptr), Arg::P(gp.act16.ptr), Arg::P(wg + tbg), Arg::I(d as i32), Arg::I(ns as i32)])?;
                        g1.gemm_f16(gp.act16.ptr, slot, gp.gg.ptr, ns, d, inter, inter)?;
                        g1.launch(gp.k["t16_pre"], wgrid(d, ns), 128, 0, &[Arg::P(gp.gx16.ptr), Arg::P(gp.act16.ptr), Arg::P(wu + tbg), Arg::I(d as i32), Arg::I(ns as i32)])?;
                        g1.gemm_f16(gp.act16.ptr, slot + msz, gp.gu.ptr, ns, d, inter, inter)?;
                    } else {
                        g1.gemm_f16(gp.gx16.ptr, slot, gp.gg.ptr, ns, d, inter, inter)?;
                        g1.gemm_f16(gp.gx16.ptr, slot + msz, gp.gu.ptr, ns, d, inter, inter)?;
                    }
                }
                if g1_f16 {
                    let (sg, su) = (wg + tbg + 2 * d as u64, wu + tbg + 2 * d as u64);
                    g1.launch(gp.k["t16_post_gu_pre_f16"], wgrid(inter, ns), 128, 0, &[Arg::P(gp.gg.ptr), Arg::P(gp.gu.ptr), Arg::P(sg), Arg::P(su), Arg::P(wd + tbd), Arg::P(w_p), Arg::P(gp.h16.ptr), Arg::I(inter as i32), Arg::I(ns as i32), Arg::F(c.swiglu_limit)])?;
                } else if pf_moe_fuse && t16g && t16d {
                    let (sg, su) = (wg + tbg + 2 * d as u64, wu + tbg + 2 * d as u64);
                    g1.launch(gp.k["t16_post_gu_pre"], wgrid(inter, ns), 128, 0, &[Arg::P(gp.gg.ptr), Arg::P(gp.gu.ptr), Arg::P(sg), Arg::P(su), Arg::P(wd + tbd), Arg::P(w_p), Arg::P(gp.h16.ptr), Arg::I(inter as i32), Arg::I(ns as i32), Arg::F(c.swiglu_limit)])?;
                } else {
                    if t16g {
                        let (sg, su) = (wg + tbg + 2 * d as u64, wu + tbg + 2 * d as u64);
                        g1.launch(gp.k["t16_post_gu"], wgrid(inter, ns), 128, 0, &[Arg::P(gp.gg.ptr), Arg::P(gp.gu.ptr), Arg::P(sg), Arg::P(su), Arg::P(w_p), Arg::P(gp.h16.ptr), Arg::I(inter as i32), Arg::I(ns as i32), Arg::F(c.swiglu_limit)])?;
                    } else {
                        g1.launch(gp.k["swiglu_rows_f16"], ((inter as u32).div_ceil(256), ns as u32, 1), 256, 0, &[Arg::P(gp.gg.ptr), Arg::P(gp.gu.ptr), Arg::P(w_p), Arg::P(gp.h16.ptr), Arg::I(inter as i32), Arg::F(c.swiglu_limit)])?;
                    }
                    if t16d {
                        g1.launch(gp.k["t16_pre"], wgrid(inter, ns), 128, 0, &[Arg::P(gp.h16.ptr), Arg::P(gp.h16.ptr), Arg::P(wd + tbd), Arg::I(inter as i32), Arg::I(ns as i32)])?;
                    }
                }
                if g1_f16 {
                    g1.gemm_f16h_c16(gp.h16.ptr, slot + 2 * msz, gp.go.ptr, ns, inter, d, d)?;
                    g1.launch(gp.k["t16_post_scatter_add_f16"], wgrid(d, ns), 128, 0, &[Arg::P(gp.go.ptr), Arg::P(wd + tbd + 2 * inter as u64), Arg::P(rows_p), Arg::P(gp.out.ptr), Arg::I(d as i32), Arg::I(ns as i32)])?;
                } else {
                    g1.gemm_f16(gp.h16.ptr, slot + 2 * msz, gp.go.ptr, ns, inter, d, d)?;
                    if pf_moe_fuse && t16d {
                        g1.launch(gp.k["t16_post_scatter_add"], wgrid(d, ns), 128, 0, &[Arg::P(gp.go.ptr), Arg::P(wd + tbd + 2 * inter as u64), Arg::P(rows_p), Arg::P(gp.out.ptr), Arg::I(d as i32), Arg::I(ns as i32)])?;
                } else {
                    if t16d {
                        g1.launch(gp.k["t16_post"], wgrid(d, ns), 128, 0, &[Arg::P(gp.go.ptr), Arg::P(wd + tbd + 2 * inter as u64), Arg::I(d as i32), Arg::I(ns as i32)])?;
                    }
                        g1.launch(gp.k["scatter_add"], ((d as u32).div_ceil(256), ns as u32, 1), 256, 0, &[Arg::P(gp.go.ptr), Arg::P(rows_p), Arg::P(gp.out.ptr), Arg::I(d as i32)])?;
                    }
                }
            }
            g1.record(gp.ev_wfree[b], false)?;
            if let Some(s) = staged {
                g1.record(gp.ev_sfree[s], false)?;
            }
        }
        if let Some(e) = &gp.ev {
            g1.record(e[2], false)?;
        }
        // the output in passes of `pb_sub` rows, each signalled to GPU0's stream (moe_tail adds them)
        let has_ffn_abl = self.ablate.get(li).and_then(|s| s[ABL_FFN].as_ref()).filter(|_| self.ablate_on).is_some();
        let use_g1_bf16 = g1_out_bf16() && pf_tail_dma() && !has_ffn_abl;
        if use_g1_bf16 {
            g1.launch(gp.k["store_bf16"], (((n * d) as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(gp.out.ptr), Arg::P(x16), Arg::I((n * d) as i32)])?;
            g1.record(gp.ev_sum[slot], false)?;
            g1.wait_bg(gp.ev_sum[slot], &gp.xout)?;
            let oh = unsafe { std::slice::from_raw_parts_mut((gp.out_host.host_ptr() as *mut u16).add(lo * d), n * d) };
            for (i, s0) in (0..n).step_by(pb_sub).enumerate() {
                let nr = pb_sub.min(n - s0) * d;
                g1.dtoh_bg(&gp.xout, &mut oh[s0 * d..s0 * d + nr], x16 + (s0 * d * 2) as u64)?;
                g1.record_bg(gp.ev_out[lo / pb_sub + i], &gp.xout)?;
            }
            g1.record_bg(gp.ev_free[slot], &gp.xout)?;
        } else {
            let oh = unsafe { std::slice::from_raw_parts_mut((gp.out_host.host_ptr() as *mut f32).add(lo * d), n * d) };
            for (i, s0) in (0..n).step_by(pb_sub).enumerate() {
                let nr = pb_sub.min(n - s0) * d;
                g1.dtoh(&mut oh[s0 * d..s0 * d + nr], gp.out.ptr + (s0 * d * 4) as u64)?;
                g1.record(gp.ev_out[lo / pb_sub + i], false)?;
            }
            g1.record(gp.ev_free[slot], false)?;
        }
        Ok(())
    }

    /// The FFN input rows s0..s0 + ns (at `xs`) of a pass of `n` to GPU1 as f16 for its experts, `rows` a batch (`g1_batch`):
    /// right after the attention pass that wrote them (LUMA_PF_SHIP_OVERLAP), else before the router. f16 into GPU0's gx16
    /// (free until the routed experts) and copied out to pinned memory on a stream of their own, strictly in order, so
    /// GPU0's main stream does not wait; the first two batches then go up on GPU1.
    fn ship_x_gpu1(&self, pb: &PrefillBufs, xs: u64, n: usize, rows: usize, s0: usize, ns: usize) -> Result<()> {
        let d = self.m.cfg.dim;
        let gp = self.g1p.as_ref().unwrap();
        let xh = unsafe { std::slice::from_raw_parts_mut((gp.x_host.host_ptr() as *mut u16).add(s0 * d), ns * d) };
        let g = &self.g;
        g.record(gp.ev_x16, false)?;
        g.wait_bg(gp.ev_x16, &gp.ship)?;
        if s0 == 0 {
            // GPU1 has read the previous layer's rows out of x_host
            for ev in &gp.ev_up {
                g.wait_bg(*ev, &gp.ship)?;
            }
        }
        g.launch_bg(&gp.ship, self.k[pb.xk("to_f16", "to_f16_xb")], (((ns * d) as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(xs), Arg::P(pb.gx16.ptr), Arg::I((ns * d) as i32)])?;
        g.dtoh_bg(&gp.ship, xh, pb.gx16.ptr)?;
        g.record_bg(gp.ev_xout, &gp.ship)?;
        debug_assert!(s0 + ns <= n && s0 / rows == (s0 + ns - 1) / rows);
        if s0 / rows < 2 {
            self.x_to_gpu1(s0, ns, rows)?;
        }
        g.bind();
        Ok(())
    }

    /// GPU1's upload of the shipped rows s0..s0 + ns (of one batch of `rows`) into their batch's slot, once GPU0 has copied
    /// them out and the slot's last sum is on the host
    fn x_to_gpu1(&self, s0: usize, ns: usize, rows: usize) -> Result<()> {
        let d = self.m.cfg.dim;
        let (g1, gp) = (self.g1.as_ref().unwrap(), self.g1p.as_ref().unwrap());
        let xh = unsafe { std::slice::from_raw_parts((gp.x_host.host_ptr() as *const u16).add(s0 * d), ns * d) };
        let b = s0 / rows;
        let slot = (gp.slot.get() + b) % gp.slots;
        g1.bind();
        if s0 == 0 {
            if let Some(e) = &gp.ev {
                g1.record_bg(e[0], &gp.xin)?;
            }
        }
        if s0 % rows == 0 {
            g1.wait_bg(gp.ev_free[slot], &gp.xin)?;
        }
        g1.wait_bg(gp.ev_xout, &gp.xin)?;
        g1.htod_bg(&gp.xin, gp.x16.ptr + ((slot * gp.batch + s0 % rows) * d * 2) as u64, xh)?;
        g1.record_bg(gp.ev_in[slot], &gp.xin)?;
        g1.record_bg(gp.ev_up[b], &gp.xin)
    }

    /// The router over expert rows s0..s0 + ns of layer `li`'s pass (chunk rows from r0 on): picks and weights into pb.sel / wts
    fn route_rows(&self, pb: &PrefillBufs, li: usize, r0: usize, s0: usize, ns: usize) -> Result<()> {
        let c = &self.m.cfg;
        let (d, l) = (c.dim, &self.layers[li]);
        let xs = pb.x_row(r0 + s0, d);
        // inputs are bf16-rounded, so bf16 x bf16 with f32 accumulation is exact
        let xb = if pb.narrow {
            xs
        } else {
            self.g.launch(self.k["to_bf16"], (((ns * d) as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(xs), Arg::P(pb.act16.ptr), Arg::I((ns * d) as i32)])?;
            pb.act16.ptr
        };
        self.g.gemm_bf16(xb, l.gate_w.buf.ptr, pb.tmp.ptr, ns, d, c.n_experts, c.n_experts)?;
        let topk = |bias: u64, lg: usize, at: usize, rows: usize| {
            let (lg, k4) = ((lg * c.n_experts * 4) as u64, (at * c.top_k * 4) as u64);
            self.g.launch(self.k["router_topk"], (rows as u32, 1, 1), 32, 0, &[Arg::P(pb.tmp.ptr + lg), Arg::P(bias), Arg::P(pb.sel.ptr + k4), Arg::P(pb.wts.ptr + k4), Arg::I(c.n_experts as i32), Arg::I(c.top_k as i32), Arg::F(c.route_scale), Arg::P(self.bonus_ptr(li))])
        };
        topk(l.gate_bias.ptr, 0, s0, ns)?;
        // tokens inside an image span select with the vision bias (model.py Gate: bias_vl)
        if let Some(bvl) = &l.gate_bias_vl {
            for &(lo, hi) in &self.img_rows {
                let (a, b) = (lo.max(r0 + s0), hi.min(r0 + s0 + ns));
                if a < b {
                    topk(bvl.ptr, a - r0 - s0, a - r0, b - a)?;
                }
            }
        }
        Ok(())
    }

    /// The `n` rows of layer `li`'s FFN input that `route_rows` just routed (chunk rows from r0 on) through layer `li + 1`'s
    /// router too, with the decode lookahead's correction (LaPred): a guess of its picks, copied behind this layer's own in
    /// `route_host` for `prestage` to count. More rows than a pass: as many as one from four places of the last `next`, those
    /// the next layer will route.
    fn route_ahead(&self, pb: &PrefillBufs, li: usize, r0: usize, n: usize, next: usize) -> Result<()> {
        let c = &self.m.cfg;
        let (d, ne) = (c.dim, c.n_experts);
        let ln = &self.layers[li + 1];
        let (m, parts, span) = if n <= pb.sub { (n, 1, n) } else { (next.min(pb.sub), if next > pb.sub { 4 } else { 1 }, next) };
        let ns = m / parts;
        for i in 0..parts {
            // x as bf16, the logits, V x behind them, and U (V x)
            let xs = pb.x_row(r0 + n - span + (i + 1) * span / parts - ns, d);
            let xb = if pb.narrow { xs } else { pb.act16.ptr };
            if !pb.narrow && n > pb.sub {
                self.g.launch(self.k["to_bf16"], (((ns * d) as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(xs), Arg::P(xb), Arg::I((ns * d) as i32)])?;
            }
            let lg = pb.tmp.ptr;
            self.g.gemm_bf16(xb, ln.gate_w.buf.ptr, lg, ns, d, ne, ne)?;
            if let Some(lp) = self.la_pred.as_ref() {
                let (vx, uvx) = (lg + (ns * ne * 4) as u64, lg + (ns * (ne + lp.r) * 4) as u64);
                // (h16 is free until the shared expert)
                self.g.gemm_bf16(xb, lp.v[li].buf.ptr, vx, ns, d, lp.r, lp.r)?;
                self.g.launch(self.k["to_bf16"], (((ns * lp.r) as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(vx), Arg::P(pb.h16.ptr), Arg::I((ns * lp.r) as i32)])?;
                self.g.gemm_bf16(pb.h16.ptr, lp.u[li].buf.ptr, uvx, ns, lp.r, ne, ne)?;
                self.g.launch(self.k["add_inplace"], (((ns * ne) as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(lg), Arg::P(uvx), Arg::I((ns * ne) as i32)])?;
            }
            // (rows and wrow are free until the host has grouped this layer's picks)
            let at = (i * ns * c.top_k * 4) as u64;
            self.g.launch(self.k["router_topk"], (ns as u32, 1, 1), 32, 0, &[Arg::P(lg), Arg::P(ln.gate_bias.ptr), Arg::P(pb.rows.ptr + at), Arg::P(pb.wrow.ptr + at), Arg::I(ne as i32), Arg::I(c.top_k as i32), Arg::F(c.route_scale), Arg::P(self.bonus_ptr(li + 1))])?;
        }
        let (s, _, _) = self.route_host.as_ref().expect("route_host_for");
        let (at, k) = (n * c.top_k, parts * ns * c.top_k);
        // SAFETY: at + k values (route_host_for), written by this copy and read after the event
        let sh = unsafe { std::slice::from_raw_parts_mut((s.host_ptr() as *mut i32).add(at), k) };
        self.g.dtoh(sh, pb.rows.ptr)?;
        self.g.record(self.ev_ahead, false)?;
        self.ahead.set(Some((li + 1, at, k)));
        Ok(())
    }

    /// `route_ahead`'s guess for layer `li`: the picks of its rows
    fn ahead_picks(&self, li: usize) -> Result<Option<&[i32]>> {
        let Some((_, at, k)) = self.ahead.get().filter(|a| a.0 == li) else { return Ok(None) };
        self.g.event_sync(self.ev_ahead)?;
        // SAFETY: `route_ahead`'s copy, done
        Ok(Some(unsafe { std::slice::from_raw_parts((self.route_host.as_ref().expect("route_host_for").0.host_ptr() as *const i32).add(at), k) }))
    }

    /// `ahead_picks`: rows per expert over the last `n` of its rows, or over all of them where it is a sample of more
    fn ahead_counts(&self, li: usize, n: usize) -> Result<Option<Vec<u32>>> {
        let n = n * self.m.cfg.top_k;
        let Some(picks) = self.ahead_picks(li)? else { return Ok(None) };
        let mut cnt = vec![0; self.m.cfg.n_experts];
        picks[picks.len().saturating_sub(n)..].iter().for_each(|&e| cnt[e as usize] += 1);
        Ok(Some(cnt))
    }

    /// LUMA_LEND_PREFILL_TAIL's rows of a layer that routes only its last `n` of `rows` (pf_exact_cone): the others are
    /// counted by their guessed picks, or the last layers would weigh less in the lent tail
    fn lend_ahead(&self, li: usize, rows: usize, n: usize) -> Result<()> {
        let c = &self.m.cfg;
        let want = lend_prefill_tail().min(rows);
        if want <= n || lend_prefill_counts() || self.lend_recent().is_none_or(|r| r.is_empty()) {
            return Ok(());
        }
        if let Some(picks) = self.ahead_picks(li)? {
            let back = |rows: usize| picks.len().saturating_sub(rows * c.top_k);
            picks[back(want)..back(n)].iter().for_each(|&e| self.lend_prompt_pick(li * c.n_experts + e as usize));
        }
        Ok(())
    }

    /// The routing's pinned host copy (sel, wts) and its event, kept across layers; grown here to `k` values, only at a
    /// prompt's first layer, when the buffers' size changes with the prefill buffers
    fn route_host_for(&mut self, pb: &PrefillBufs, k: usize) -> Result<()> {
        if self.route_host.as_ref().is_none_or(|r| r.0.bytes < k * 4) {
            if let Some((_, _, e)) = self.route_host.as_ref() {
                self.g.sync()?; // nothing copies into or out of the old buffers any more
                e.destroy();
                self.route_host = None;
            }
            let cap = (k * 4).max(pb.tmax * self.m.cfg.top_k * 4);
            self.route_host = Some((crate::gpu::HostBuf::new(cap)?, crate::gpu::HostBuf::new(cap)?, self.g.event()?));
        }
        Ok(())
    }

    /// The routing of rows lo..hi copied to its pinned host buffers, `ev` recorded behind it
    fn route_to_host(&self, pb: &PrefillBufs, lo: usize, hi: usize, ev: crate::gpu::Event) -> Result<()> {
        let k = self.m.cfg.top_k;
        let (s, w, _) = self.route_host.as_ref().expect("route_host_for");
        // SAFETY: at least hi * k values each (route_host_for), written by these copies and read after the event
        let (sh, wh) = unsafe { (std::slice::from_raw_parts_mut((s.host_ptr() as *mut i32).add(lo * k), (hi - lo) * k), std::slice::from_raw_parts_mut((w.host_ptr() as *mut f32).add(lo * k), (hi - lo) * k)) };
        let off = (lo * k * 4) as u64;
        self.g.dtoh(sh, pb.sel.ptr + off)?;
        self.g.dtoh(wh, pb.wts.ptr + off)?;
        self.g.record(ev, false)
    }

    /// LUMA_PF_G1_EARLY: the arena experts GPU1 streams for layer `li`: the hottest of the ranking on neither GPU
    /// (LUMA_PF_G1_STREAMS), known before the layer is routed, so `prestage` leaves them out
    fn g1_streams(&self, li: usize) -> Vec<usize> {
        let (Some(arena), Some(s1)) = (self.arena, self.exp1.as_ref()) else { return vec![] };
        if !g1_stream_on() || self.g1p.as_ref().is_none_or(|gp| gp.g1_stage.is_none()) {
            return vec![];
        }
        let order = self.pre_order.get(li).map_or(&[][..], |v| &v[..]);
        order.iter().copied().filter(|&e| !s1.has_live(li, e) && self.exp0.as_ref().and_then(|s| s.slot_ptrs_live(li, e)).is_none() && arena.get(li, e).is_some()).take(pf_g1_streams()).collect()
    }

    /// out f16 [rows][cols] (on GPU1's side stream) = a GPU1-resident expert matrix of type `ty`: the IQ
    /// types eight values per codebook entry (dequant_iq_f16_x8), the others dequant_f16; both dq_one's values.
    fn dequant16_g1(&self, ty: i32, w: u64, out: u64, rows: usize, cols: usize) -> Result<()> {
        let (g1, gp) = (self.g1.as_ref().unwrap(), self.g1p.as_ref().unwrap());
        if is_t16(ty) {
            return g1.launch_side(
                gp.k[t16_dequant_kernel(ty)?],
                ((cols as u32).div_ceil(512), (rows / 16) as u32, 1),
                512,
                0,
                &[Arg::I(t16_k2(ty)? as i32), Arg::P(w), Arg::P(out), Arg::I(rows as i32), Arg::I(cols as i32), Arg::I((ty >= 2000) as i32)],
            );
        }
        if (matches!(ty, 16 | 17 | 18 | 19 | 22 | 2016 | 2017 | 2018 | 2019 | 2022) && cols % 256 == 0) || (matches!(ty, 20 | 23 | 2020 | 2023) && cols % 8 == 0) {
            g1.launch_side(gp.k["dequant_iq_f16_x8"], (((cols / 8) as u32).div_ceil(256), rows as u32, 1), 256, 0, &[Arg::I(ty), Arg::P(w), Arg::P(out), Arg::I(rows as i32), Arg::I(cols as i32)])
        } else {
            g1.launch_side(gp.k["dequant_f16"], ((cols as u32).div_ceil(256), rows as u32, 1), 256, 0, &[Arg::I(ty), Arg::P(w), Arg::P(0), Arg::P(out), Arg::I(rows as i32), Arg::I(cols as i32)])
        }
    }

    /// out f16 [rows][cols] = a weight of type `ty` (dequant_f16's ids): eight values per thread and 16-byte stores
    /// (dequant_f16_x8, the same per-element code, so identical values); LUMA_DQ_OLD=1: one value per thread.
    fn dequant16(&self, ty: i32, w: u64, scale: u64, out: u64, rows: usize, cols: usize) -> Result<()> {
        static OLD: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let args = [Arg::I(ty), Arg::P(w), Arg::P(scale), Arg::P(out), Arg::I(rows as i32), Arg::I(cols as i32)];
        let grid = (((cols / 8) as u32).div_ceil(256), rows as u32, 1);
        let short = [Arg::P(w), Arg::P(out), Arg::I(rows as i32), Arg::I(cols as i32)];
        if *OLD.get_or_init(|| std::env::var_os("LUMA_DQ_OLD").is_some()) {
            self.g.launch(self.k["dequant_f16"], ((cols as u32).div_ceil(256), rows as u32, 1), 256, 0, &args)
        } else if ty == GType::Q2_0 as u32 as i32 && cols % 64 == 0 {
            self.g.launch(self.k["dequant_q2_0_x8"], grid, 256, 0, &short)
        } else if ty == GType::Ptq1_0 as u32 as i32 && cols % 128 == 0 {
            self.g.launch(self.k["dequant_ptq1_0_x8"], grid, 256, 0, &short)
        } else if cols % 8 == 0 {
            self.g.launch(self.k["dequant_f16_x8"], grid, 256, 0, &args)
        } else {
            self.g.launch(self.k["dequant_f16"], ((cols as u32).div_ceil(256), rows as u32, 1), 256, 0, &args)
        }
    }

    /// y[n][w.rows] = x[n][w.cols] . W^T through f16 tensor cores (W dequantized into pb.w16 first)
    fn gemm(&self, pb: &PrefillBufs, w: &DMat, x: u64, y: u64, n: usize) -> Result<()> {
        if let Some(m1) = &w.m1 {
            anyhow::ensure!(m1.batch == 1, "EXL3 dense: gemm on a batch of {}", m1.batch);
            return self.gemm_m1(pb, w, m1, 0, x, w.cols, y, w.rows, n);
        }
        if w.q6.is_some() {
            return self.gemm_q6(pb, w, 0, w.rows, w.cols, x, w.cols, y, w.rows, n);
        }
        let (wp, sp, id) = w.ptrs(0);
        self.gemm_raw(pb, id, wp, sp, w.rows, w.cols, w.act_fp8, x, y, n)
    }

    /// [DS-P46] GPU0 prefill GEMM: uses CUBLAS_COMPUTE_16F into `scratch` + `qwp_f16_f32` when `use_f16` is true
    /// and `scratch` does not alias `y` and fits `n * out * 2` bytes; otherwise standard FP32-acc `gemm_f16`.
    #[allow(clippy::too_many_arguments)]
    fn gemm_pf_f16(&self, pb: &PrefillBufs, use_f16: bool, scratch: u64, x: u64, w: u64, y: u64, n: usize, k: usize, out: usize, ldy: usize) -> Result<()> {
        if use_f16 && y != pb.tmp.ptr && n * out * 2 <= pb.tmp.bytes {
            self.g.gemm_f16h_c16(x, w, scratch, n, k, out, out)?;
            self.g.launch(self.k["qwp_f16_f32"], ((out as u32).div_ceil(256), n as u32, 1), 256, 0, &[Arg::P(scratch), Arg::I(out as i32), Arg::P(y), Arg::I(ldy as i32), Arg::I(out as i32)])
        } else {
            self.g.gemm_f16(x, w, y, n, k, out, ldy)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn gemm_pf_f16_bg(&self, s: &crate::gpu::BgStream, use_f16: bool, scratch: u64, x: u64, w: u64, y: u64, n: usize, k: usize, out: usize, ldy: usize) -> Result<()> {
        if use_f16 {
            self.g.gemm_f16h_c16_bg(s, x, w, scratch, n, k, out, out)?;
            self.g.launch_bg(s, self.k["qwp_f16_f32"], ((out as u32).div_ceil(256), n as u32, 1), 256, 0, &[Arg::P(scratch), Arg::I(out as i32), Arg::P(y), Arg::I(ldy as i32), Arg::I(out as i32)])
        } else {
            self.g.gemm_f16_bg(s, x, w, y, n, k, out, ldy)
        }
    }


    /// Fused f16-acc GEMM + T16 post-Hadamard epilogue: skips `qwp_f16_f32` when `use_f16 && pf_f16_direct()`.
    /// Bit-exact to `gemm_pf_f16` + `t16_post_ld[_v4]`.
    #[allow(clippy::too_many_arguments)]
    fn gemm_pf_t16_post(&self, pb: &PrefillBufs, use_f16: bool, x: u64, w: u64, y: u64, ldy: usize, svh: u64, n: usize, k: usize, nn: usize, v4_ok: bool) -> Result<()> {
        let wgrid = (((nn / 128 * n) as u32).div_ceil(4), 1, 1);
        if use_f16 && pf_f16_direct() && y != pb.tmp.ptr && n * nn * 2 <= pb.tmp.bytes {
            self.g.gemm_f16h_c16(x, w, pb.tmp.ptr, n, k, nn, nn)?;
            let post_k = if v4_ok && ldy % 4 == 0 && y % 16 == 0 { "t16_post_ld_f16_v4" } else { "t16_post_ld_f16" };
            return self.g.launch(self.k[post_k], wgrid, 128, 0, &[Arg::P(pb.tmp.ptr), Arg::P(y), Arg::I(ldy as i32), Arg::P(svh), Arg::I(nn as i32), Arg::I(n as i32)]);
        }
        self.gemm_pf_f16(pb, use_f16, pb.tmp.ptr, x, w, y, n, k, nn, ldy)?;
        let post_k = if v4_ok && ldy % 4 == 0 && y % 16 == 0 { "t16_post_ld_v4" } else { "t16_post_ld" };
        self.g.launch(self.k[post_k], wgrid, 128, 0, &[Arg::P(y), Arg::I(ldy as i32), Arg::P(svh), Arg::I(nn as i32), Arg::I(n as i32)])
    }

    /// EXL3 dense matrix `idx` of w's batch: y[n][ldy] = x[n][ldx] (cols 0..k) . W^T (f16 inputs, as the
    /// f16 path). `pack_k`: "pack_t16_pre" (raw), "pack_t16_pre_fp8" (fused fake_fp8), or "pack_t16_pre_bf16" (fused round_bf16).
    #[allow(clippy::too_many_arguments)]
    fn gemm_m1_pack(&self, pb: &PrefillBufs, w: &DMat, m1: &M1Dense, idx: usize, x: u64, ldx: usize, y: u64, ldy: usize, n: usize, pack_k: &str) -> Result<()> {
        let k = m1.k;
        let g = &self.g;
        let nn = m1.n;
        let base = w.buf.ptr + (idx * m1.stride()) as u64;
        let tb = crate::t16::trellis_bytes(m1.k2, k, nn) as u64;
        let wgrid = |cols: usize| (((cols / 128 * n) as u32).div_ceil(4), 1, 1);
        g.launch(self.k[pack_k], wgrid(k), 128, 0, &[Arg::P(x), Arg::I(ldx as i32), Arg::P(pb.act16.ptr), Arg::P(base + tb), Arg::I(k as i32), Arg::I(n as i32)])?;
        let kn = if pf_once_dq() && m1.k2 == 12 { "dequant_m1x_f16_opt" } else { "dequant_m1x_f16" };
        g.launch(self.k[kn], ((k as u32).div_ceil(512), (nn / 16) as u32, 1), 512, 0, &[Arg::I(m1.k2 as i32), Arg::P(base), Arg::P(pb.w16.ptr), Arg::I(nn as i32), Arg::I(k as i32)])?;
        self.gemm_pf_t16_post(pb, ds_pf_fp16_acc() >= 2, pb.act16.ptr, pb.w16.ptr, y, ldy, base + tb + 2 * k as u64, n, k, nn, true)
    }

    #[allow(clippy::too_many_arguments)]
    fn gemm_m1(&self, pb: &PrefillBufs, w: &DMat, m1: &M1Dense, idx: usize, x: u64, ldx: usize, y: u64, ldy: usize, n: usize) -> Result<()> {
        let k = m1.k;
        if pf_t16_fuse() && k % 128 == 0 {
            return self.gemm_m1_pack(pb, w, m1, idx, x, ldx, y, ldy, n, "pack_t16_pre");
        }
        self.g.launch(self.k["pack_f16"], ((k as u32).div_ceil(256), n as u32, 1), 256, 0, &[Arg::P(x), Arg::I(ldx as i32), Arg::P(pb.act16.ptr), Arg::I(k as i32)])?;
        self.gemm_m1_f16(pb, w, m1, idx, pb.act16.ptr, y, ldy, n)
    }

    /// Pre-dequantized EXL3 dense GEMM with explicit fused pack kernel (`pack_t16_pre_fp8` / `pack_t16_pre_bf16`).
    #[allow(clippy::too_many_arguments)]
    fn gemm_w16_m1_pack(&self, pb: &PrefillBufs, w: &DMat, m1: &M1Dense, idx: usize, w16: u64, x: u64, ldx: usize, y: u64, ldy: usize, n: usize, pack_k: &str) -> Result<()> {
        let g = &self.g;
        let (k, nn) = (m1.k, m1.n);
        let base = w.buf.ptr + (idx * m1.stride()) as u64;
        let tb = crate::t16::trellis_bytes(m1.k2, k, nn) as u64;
        let wgrid = |cols: usize| (((cols / 128 * n) as u32).div_ceil(4), 1, 1);
        g.launch(self.k[pack_k], wgrid(k), 128, 0, &[Arg::P(x), Arg::I(ldx as i32), Arg::P(pb.act16.ptr), Arg::P(base + tb), Arg::I(k as i32), Arg::I(n as i32)])?;
        self.gemm_pf_t16_post(pb, ds_pf_fp16_acc() >= 2, pb.act16.ptr, w16, y, ldy, base + tb + 2 * k as u64, n, k, nn, true)
    }

    /// Dequantize an EXL3 dense matrix (batch entry `idx`) to int8 codes at `dst`
    fn dequant_dmat_i8(&self, w: &DMat, idx: usize, dst: u64) -> Result<()> {
        let m1 = w.m1.as_ref().unwrap();
        let base = w.buf.ptr + (idx * m1.stride()) as u64;
        let kn = if m1.k2 == 12 { "dequant_m1x_i8_opt" } else { "dequant_m1x_i8" };
        self.g.launch(self.k[kn], ((m1.k as u32).div_ceil(512), (m1.n / 16) as u32, 1), 512, 0, &[Arg::I(m1.k2 as i32), Arg::P(base), Arg::P(dst), Arg::I(m1.n as i32), Arg::I(m1.k as i32)])
    }

    /// As `dequant_dmat_f16`, or to int8 codes where `dense_i8` runs the matrix in int8
    fn dequant_dmat(&self, w: &DMat, idx: usize, dst: u64, bit: u8) -> Result<()> {
        if dense_i8(w, bit) { self.dequant_dmat_i8(w, idx, dst) } else { self.dequant_dmat_f16(w, idx, dst) }
    }

    /// LUMA_PF_M1_I8: x[n][ldx] times the EXL3 dense matrix `idx` of w's batch on the int8 tensor cores: `w8` its int8 codes
    /// (dequant_dmat_i8; None: dequantized into pb.w16 here), `pack` the kernel that makes x int8 (its rounding and type).
    /// The int32 products pass through pb.tmp in slices of rows that stay in L2.
    #[allow(clippy::too_many_arguments)]
    fn gemm_m1_i8(&self, pb: &PrefillBufs, w: &DMat, idx: usize, w8: Option<u64>, pack: &str, x: u64, ldx: usize, out: DenseOut, n: usize) -> Result<()> {
        let g = &self.g;
        let m1 = w.m1.as_ref().unwrap();
        let (k, nn) = (m1.k, m1.n);
        let base = w.buf.ptr + (idx * m1.stride()) as u64;
        let suh = base + crate::t16::trellis_bytes(m1.k2, k, nn) as u64;
        let svh = suh + 2 * k as u64;
        let w8 = match w8 {
            Some(p) => p,
            None => {
                self.dequant_dmat_i8(w, idx, pb.w16.ptr)?;
                pb.w16.ptr
            }
        };
        let (xq, sc) = (pb.act16.ptr, pb.act16.ptr + (pb.sub * k) as u64);
        let warps = [1, 2, 4].map(|t| (k / 128).div_ceil(t)).into_iter().find(|&w| w <= 20).unwrap();
        g.launch(self.k[pack], (n as u32, 1, 1), 32 * warps as u32, 0, &[Arg::P(x), Arg::I(ldx as i32), Arg::P(xq), Arg::P(suh), Arg::P(sc), Arg::I(k as i32)])?;
        const SLICE: usize = 72 << 20;
        let rows = (SLICE.min(pb.tmp.bytes) / (nn * 4)).max(4);
        let rows = 1usize << rows.ilog2();
        for r0 in (0..n).step_by(rows) {
            let nr = rows.min(n - r0);
            // (gemm_i8 takes multiples of 4 rows: those past n multiply what act16 holds, and nobody reads them)
            g.gemm_i8(xq + (r0 * k) as u64, w8, pb.tmp.ptr, nr.next_multiple_of(4), k, nn, nn)?;
            let grid = (((nn / 128 * nr) as u32).div_ceil(4), 1, 1);
            let scr = sc + (r0 * 4) as u64;
            match out {
                DenseOut::F32 { y, ldy } => {
                    g.launch(self.k["t16_post_ld_i8_v4"], grid, 128, 0, &[Arg::P(pb.tmp.ptr), Arg::P(scr), Arg::P(y + (r0 * ldy * 4) as u64), Arg::I(ldy as i32), Arg::P(svh), Arg::I(nn as i32), Arg::I(nr as i32)])?;
                }
                DenseOut::Q { y, ldy, pos, compressed } => {
                    let (f, c) = (if compressed { &self.freqs.1 } else { &self.freqs.0 }, &self.m.cfg);
                    g.launch(
                        self.k["q_post_rope_i8"],
                        grid,
                        128,
                        0,
                        &[Arg::P(pb.tmp.ptr), Arg::P(scr), Arg::I(nn as i32), Arg::P(svh), Arg::P(f.ptr), Arg::P(pos + (r0 * 4) as u64), Arg::P(y + (r0 * ldy * 2) as u64), Arg::I(nr as i32), Arg::I(nn as i32), Arg::I(ldy as i32), Arg::I(c.head_dim as i32), Arg::I(c.rope_dim as i32)],
                    )?;
                }
            }
        }
        Ok(())
    }

    /// Dequantize one DMat (or batch entry `idx` of an EXL3 dense batch) to F16 at `dst`.
    fn dequant_dmat_f16(&self, w: &DMat, idx: usize, dst: u64) -> Result<()> {
        let g = &self.g;
        if let Some(m1) = &w.m1 {
            let (k, nn) = (m1.k, m1.n);
            let base = w.buf.ptr + (idx * m1.stride()) as u64;
            let kn = if pf_once_dq() && m1.k2 == 12 { "dequant_m1x_f16_opt" } else { "dequant_m1x_f16" };
            return g.launch(self.k[kn], ((k as u32).div_ceil(512), (nn / 16) as u32, 1), 512, 0, &[Arg::I(m1.k2 as i32), Arg::P(base), Arg::P(dst), Arg::I(nn as i32), Arg::I(k as i32)]);
        }
        if let Some((hi, sc, d)) = &w.q6 {
            let kk = w.cols;
            return g.launch(self.k["dequant_q6p_f16"], ((kk as u32).div_ceil(256), w.rows as u32, 1), 256, 0, &[Arg::P(w.buf.ptr), Arg::P(hi.ptr), Arg::P(sc.ptr), Arg::P(d.ptr), Arg::P(dst), Arg::I(w.rows as i32), Arg::I(kk as i32)]);
        }
        let (wp, sp, id) = w.ptrs(0);
        self.dequant16(id, wp, sp, dst, w.rows, w.cols)
    }

    /// GEMM using a pre-dequantized F16 weight matrix at `w16` (does not touch pb.w16).
    #[allow(clippy::too_many_arguments)]
    fn gemm_w16(&self, pb: &PrefillBufs, w: &DMat, idx: usize, w16: u64, x: u64, ldx: usize, y: u64, ldy: usize, n: usize) -> Result<()> {
        let g = &self.g;
        if let Some(m1) = &w.m1 {
            let (k, nn) = (m1.k, m1.n);
            let base = w.buf.ptr + (idx * m1.stride()) as u64;
            let tb = crate::t16::trellis_bytes(m1.k2, k, nn) as u64;
            let wgrid = |cols: usize| (((cols / 128 * n) as u32).div_ceil(4), 1, 1);
            if pf_t16_fuse() && k % 128 == 0 {
                g.launch(self.k["pack_t16_pre"], wgrid(k), 128, 0, &[Arg::P(x), Arg::I(ldx as i32), Arg::P(pb.act16.ptr), Arg::P(base + tb), Arg::I(k as i32), Arg::I(n as i32)])?;
            } else {
                g.launch(self.k["pack_f16"], ((k as u32).div_ceil(256), n as u32, 1), 256, 0, &[Arg::P(x), Arg::I(ldx as i32), Arg::P(pb.act16.ptr), Arg::I(k as i32)])?;
                g.launch(self.k["t16_pre"], wgrid(k), 128, 0, &[Arg::P(pb.act16.ptr), Arg::P(pb.act16.ptr), Arg::P(base + tb), Arg::I(k as i32), Arg::I(n as i32)])?;
            }
            return self.gemm_pf_t16_post(pb, ds_pf_fp16_acc() >= 2, pb.act16.ptr, w16, y, ldy, base + tb + 2 * k as u64, n, k, nn, pf_t16_fuse());
        }
        let mut xin = x;
        if w.act_fp8 {
            let nx = n * w.cols;
            g.launch(self.k["fake_fp8_copy"], ((nx as u32 / 32).div_ceil(8), 1, 1), 256, 0, &[Arg::P(x), Arg::P(pb.tmp.ptr), Arg::I(nx as i32)])?;
            xin = pb.tmp.ptr;
        }
        if ldx == w.cols {
            let nx = n * w.cols;
            g.launch(self.k["to_f16"], ((nx as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(xin), Arg::P(pb.act16.ptr), Arg::I(nx as i32)])?;
        } else {
            g.launch(self.k["pack_f16"], ((w.cols as u32).div_ceil(256), n as u32, 1), 256, 0, &[Arg::P(xin), Arg::I(ldx as i32), Arg::P(pb.act16.ptr), Arg::I(w.cols as i32)])?;
        }
        self.gemm_pf_f16(pb, ds_pf_fp16_acc() >= 2, pb.tmp.ptr, pb.act16.ptr, w16, y, n, w.cols, w.rows, ldy)
    }

    /// LUMA_PF_Q_BF16: q_b's GEMM from a pre-dequantized f16 weight (`w16`) with the fused q epilogue (f16 output ->
    /// t16 post -> forward RoPE -> bf16 q). Same pack_t16_pre and GEMM as `gemm_w16`, same bits.
    #[allow(clippy::too_many_arguments)]
    fn gemm_w16_q_bf16(&self, pb: &PrefillBufs, w: &DMat, m1: &M1Dense, w16: u64, x: u64, ldx: usize, y: u64, ldy: usize, n: usize, pos: u64, compressed: bool) -> Result<()> {
        let g = &self.g;
        let (k, nn) = (m1.k, m1.n);
        let base = w.buf.ptr;
        let tb = crate::t16::trellis_bytes(m1.k2, k, nn) as u64;
        let wgrid = |cols: usize| (((cols / 128 * n) as u32).div_ceil(4), 1, 1);
        g.launch(self.k["pack_t16_pre"], wgrid(k), 128, 0, &[Arg::P(x), Arg::I(ldx as i32), Arg::P(pb.act16.ptr), Arg::P(base + tb), Arg::I(k as i32), Arg::I(n as i32)])?;
        g.gemm_f16h_c16(pb.act16.ptr, w16, pb.tmp.ptr, n, k, nn, nn)?;
        self.q_post_rope_bf16(w, m1, pb.tmp.ptr, y, ldy, n, pos, compressed)
    }

    /// LUMA_PF_Q_BF16: q_b's GEMM without `LUMA_PF_ONCE_DQ` (dequantizes the layer's matrix into pb.w16 first), with
    /// the same fused q epilogue. Same sequence as `gemm_m1_pack`.
    #[allow(clippy::too_many_arguments)]
    fn gemm_m1_q_bf16(&self, pb: &PrefillBufs, w: &DMat, m1: &M1Dense, x: u64, ldx: usize, y: u64, ldy: usize, n: usize, pos: u64, compressed: bool) -> Result<()> {
        let g = &self.g;
        let (k, nn) = (m1.k, m1.n);
        let base = w.buf.ptr;
        let tb = crate::t16::trellis_bytes(m1.k2, k, nn) as u64;
        let wgrid = |cols: usize| (((cols / 128 * n) as u32).div_ceil(4), 1, 1);
        g.launch(self.k["pack_t16_pre"], wgrid(k), 128, 0, &[Arg::P(x), Arg::I(ldx as i32), Arg::P(pb.act16.ptr), Arg::P(base + tb), Arg::I(k as i32), Arg::I(n as i32)])?;
        let kn = if pf_once_dq() && m1.k2 == 12 { "dequant_m1x_f16_opt" } else { "dequant_m1x_f16" };
        g.launch(self.k[kn], ((k as u32).div_ceil(512), (nn / 16) as u32, 1), 512, 0, &[Arg::I(m1.k2 as i32), Arg::P(base), Arg::P(pb.w16.ptr), Arg::I(nn as i32), Arg::I(k as i32)])?;
        g.gemm_f16h_c16(pb.act16.ptr, pb.w16.ptr, pb.tmp.ptr, n, k, nn, nn)?;
        self.q_post_rope_bf16(w, m1, pb.tmp.ptr, y, ldy, n, pos, compressed)
    }

    /// LUMA_PF_Q_BF16: `qwp_f16_f32` + `t16_post_ld_v4` + forward `rope_pos` + bf16 pack in one kernel.
    #[allow(clippy::too_many_arguments)]
    fn q_post_rope_bf16(&self, w: &DMat, m1: &M1Dense, scratch: u64, y: u64, ldy: usize, n: usize, pos: u64, compressed: bool) -> Result<()> {
        let (k, nn) = (m1.k, m1.n);
        let svh = w.buf.ptr + crate::t16::trellis_bytes(m1.k2, k, nn) as u64 + 2 * k as u64;
        let f = if compressed { &self.freqs.1 } else { &self.freqs.0 };
        let c = &self.m.cfg;
        let grid = ((n * (nn >> 7)) as u32).div_ceil(4);
        self.g.launch(self.k["q_post_rope_bf16"], (grid, 1, 1), 128, 0, &[
            Arg::P(scratch), Arg::I(nn as i32), Arg::P(svh), Arg::P(f.ptr), Arg::P(pos),
            Arg::P(y), Arg::I(n as i32), Arg::I(nn as i32), Arg::I(ldy as i32), Arg::I(c.head_dim as i32), Arg::I(c.rope_dim as i32),
        ])
    }

    /// Pre-dequantize all dense matrices needed for layer `li`'s attention passes into pb.w16 (returns None if
    /// disabled, single-pass, i8-prefill active on non-EXL3 q_b/o_b, or total exceeds pb.w16).
    fn build_attn_w16(&self, pb: &PrefillBufs, li: usize, kv_end: usize, tn: usize) -> Result<Option<AttnW16>> {
        if !pf_once_dq() {
            return Ok(None);
        }
        let c = &self.m.cfg;
        let l = &self.layers[li];
        let need_full = kv_end < tn;
        if need_full {
            let i8_on = prefill_i8();
            if i8_on && ((prefill_i8_skip() & I8_QB == 0 && l.q_b.m1.is_none()) || (prefill_i8_skip() & I8_OB == 0 && l.o_b.m1.is_none())) {
                return Ok(None);
            }
            if l.o_a.m1.is_none() {
                return Ok(None);
            }
        }
        let ratio = self.m.layers[li].ratio;
        let compressed = ratio > 0;
        let is_src = compressed && c.kv_sources.contains(&li);
        let is_idx = compressed && c.index_sources.contains(&li);
        let mut off = 0usize;
        let mut alloc = |bytes: usize| -> Option<u64> {
            let b = bytes.div_ceil(256) * 256;
            if off + b > pb.w16.bytes {
                return None;
            }
            let p = pb.w16.ptr + off as u64;
            off += b;
            Some(p)
        };
        let dmat_bytes = |w: &DMat| if let Some(m1) = &w.m1 { m1.k * m1.n * 2 } else { w.rows * w.cols * 2 };
        let Some(kv) = alloc(dmat_bytes(&l.kv)) else { return Ok(None) };
        let (mut q_a, mut q_b, mut o_b) = (0u64, 0u64, 0u64);
        let mut o_a = vec![];
        if need_full {
            let (Some(p_qa), Some(p_qb), Some(p_ob)) = (alloc(dmat_bytes(&l.q_a)), alloc(dmat_bytes(&l.q_b)), alloc(dmat_bytes(&l.o_b))) else {
                return Ok(None);
            };
            (q_a, q_b, o_b) = (p_qa, p_qb, p_ob);
            let m1 = l.o_a.m1.as_ref().unwrap();
            for _ in 0..c.o_groups {
                let Some(p) = alloc(m1.k * m1.n * 2) else { return Ok(None) };
                o_a.push(p);
            }
        }
        let (mut comp_kv, mut comp_gate, mut idx_k, mut idx_q_b, mut idx_proj) = (0u64, 0u64, 0u64, 0u64, 0u64);
        if is_src {
            let Some(p) = alloc(dmat_bytes(l.comp_kv.as_ref().unwrap())) else { return Ok(None) };
            comp_kv = p;
            if ratio > 1 {
                let Some(p) = alloc(dmat_bytes(l.comp_gate.as_ref().unwrap())) else { return Ok(None) };
                comp_gate = p;
            }
            if is_idx {
                let Some(p) = alloc(dmat_bytes(l.idx_k.as_ref().unwrap())) else { return Ok(None) };
                idx_k = p;
            }
        }
        if is_idx && need_full {
            let (Some(p_iq), Some(p_ip)) = (alloc(dmat_bytes(l.idx_q_b.as_ref().unwrap())), alloc(dmat_bytes(l.idx_proj.as_ref().unwrap()))) else {
                return Ok(None);
            };
            (idx_q_b, idx_proj) = (p_iq, p_ip);
        }
        // All matrices fit in pb.w16 — dequantize each once!
        self.dequant_dmat_f16(&l.kv, 0, kv)?;
        if need_full {
            self.dequant_dmat_f16(&l.q_a, 0, q_a)?;
            self.dequant_dmat(&l.q_b, 0, q_b, I8_QOB)?;
            self.dequant_dmat(&l.o_b, 0, o_b, I8_QOB)?;
            for (gi, &p) in o_a.iter().enumerate() {
                self.dequant_dmat(&l.o_a, gi, p, I8_OSH)?;
            }
        }
        if comp_kv != 0 {
            self.dequant_dmat_f16(l.comp_kv.as_ref().unwrap(), 0, comp_kv)?;
        }
        if comp_gate != 0 {
            self.dequant_dmat_f16(l.comp_gate.as_ref().unwrap(), 0, comp_gate)?;
        }
        if idx_k != 0 {
            self.dequant_dmat_f16(l.idx_k.as_ref().unwrap(), 0, idx_k)?;
        }
        if idx_q_b != 0 {
            self.dequant_dmat_f16(l.idx_q_b.as_ref().unwrap(), 0, idx_q_b)?;
        }
        if idx_proj != 0 {
            self.dequant_dmat_f16(l.idx_proj.as_ref().unwrap(), 0, idx_proj)?;
        }
        Ok(Some(AttnW16 { q_a, q_b, kv, o_a, o_b, comp_kv, comp_gate, idx_k, idx_q_b, idx_proj }))
    }

    /// EXL3 dense matrix `idx` of w's batch on f16 inputs a16 [n][k] (transformed in place):
    /// y = had128(had128(a16 * suh) @ W_inner) * svh as T16's prefill does it (t16_pre, gemm_f16 on W_inner^T from
    /// dequant_m1x_f16, t16_post with y's row stride)
    #[allow(clippy::too_many_arguments)]
    fn gemm_m1_f16(&self, pb: &PrefillBufs, w: &DMat, m1: &M1Dense, idx: usize, a16: u64, y: u64, ldy: usize, n: usize) -> Result<()> {
        let g = &self.g;
        let (k, nn) = (m1.k, m1.n);
        let base = w.buf.ptr + (idx * m1.stride()) as u64;
        let tb = crate::t16::trellis_bytes(m1.k2, k, nn) as u64;
        let wgrid = |cols: usize| (((cols / 128 * n) as u32).div_ceil(4), 1, 1);
        g.launch(self.k["t16_pre"], wgrid(k), 128, 0, &[Arg::P(a16), Arg::P(a16), Arg::P(base + tb), Arg::I(k as i32), Arg::I(n as i32)])?;
        let kn = if pf_once_dq() && m1.k2 == 12 { "dequant_m1x_f16_opt" } else { "dequant_m1x_f16" };
        g.launch(self.k[kn], ((k as u32).div_ceil(512), (nn / 16) as u32, 1), 512, 0, &[Arg::I(m1.k2 as i32), Arg::P(base), Arg::P(pb.w16.ptr), Arg::I(nn as i32), Arg::I(k as i32)])?;
        self.gemm_pf_t16_post(pb, ds_pf_fp16_acc() >= 2, a16, pb.w16.ptr, y, ldy, base + tb + 2 * k as u64, n, k, nn, pf_t16_fuse())
    }

    /// y[n][ldy] = x[n][ldx] (cols 0..k) . W[r0..r0+rows]^T in int8 (LUMA_PREFILL_I8): x per token and W
    /// per row on int8 levels, s8 x s8 -> s32 (cuBLAS), scaled in place. Only for q_b, o_b and the Engram projection,
    /// where that measured free (held-out KL unchanged); the shared expert, o_a and the small attention / indexer
    /// matrices cost +0.005-0.007 KL and stay f16. f16 (gemm_group) when a dimension is not a multiple of 4 or `which`
    /// (I8_QB / I8_OB / I8_ENG) is in LUMA_PREFILL_I8_SKIP.
    #[allow(clippy::too_many_arguments)]
    fn gemm8(&self, pb: &PrefillBufs, which: u8, w: &DMat, r0: usize, rows: usize, k: usize, x: u64, ldx: usize, y: u64, ldy: usize, n: usize) -> Result<()> {
        if !prefill_i8() || prefill_i8_skip() & which != 0 || n % 4 != 0 || k % 4 != 0 || rows % 4 != 0 || ldy % 4 != 0 || w.act_fp8 || rows > 32768 || n > pb.sub || w.m1.is_some() {
            // whole matrices through gemm (it applies act_fp8's activation rounding; gemm_group does not)
            return if r0 == 0 && rows == w.rows && k == w.cols && ldx == w.cols && ldy == w.rows {
                self.gemm(pb, w, x, y, n)
            } else {
                self.gemm_group(pb, w, r0, rows, k, x, ldx, y, ldy, n)
            };
        }
        let g = &self.g;
        let (act, wq) = (pb.act16.ptr, pb.w16.ptr);
        let (sw, sx) = (pb.i8d.ptr, pb.i8d.ptr + 32768 * 4);
        g.launch(self.k["quant_rows_i8"], (n as u32, 1, 1), 256, 0, &[Arg::P(x), Arg::I(ldx as i32), Arg::P(act), Arg::P(sx), Arg::I(k as i32)])?;
        match w.q6.as_ref() {
            Some((hi, sc, d)) => {
                let kk = w.cols;
                g.launch(self.k["dequant_q6p_i8_rows"], (rows as u32, 1, 1), 256, 0, &[Arg::P(w.buf.ptr + (r0 * kk / 2) as u64), Arg::P(hi.ptr + (r0 * kk / 4) as u64), Arg::P(sc.ptr + (r0 * kk / 16) as u64), Arg::P(d.ptr + (r0 * kk / 256 * 2) as u64), Arg::P(wq), Arg::P(sw), Arg::I(kk as i32)])?;
            }
            None => {
                let (wp, sp, id) = w.ptrs(r0);
                g.launch(self.k["dequant_i8_rows"], (rows as u32, 1, 1), 256, 0, &[Arg::I(id), Arg::P(wp), Arg::P(sp), Arg::P(wq), Arg::P(sw), Arg::I(rows as i32), Arg::I(k as i32)])?;
            }
        }
        g.gemm_i8(act, wq, y, n, k, rows, ldy)?;
        g.launch(self.k["scale_i32_rows"], ((rows as u32).div_ceil(256), n as u32, 1), 256, 0, &[Arg::P(y), Arg::I(ldy as i32), Arg::I(rows as i32), Arg::P(sx), Arg::P(sw)])
    }

    #[allow(clippy::too_many_arguments)]
    fn gemm_raw(&self, pb: &PrefillBufs, ty: i32, wp: u64, sp: u64, rows: usize, cols: usize, act_fp8: bool, x: u64, y: u64, n: usize) -> Result<()> {
        let g = &self.g;
        let nx = n * cols;
        let mut xin = x;
        if act_fp8 {
            g.launch(self.k["fake_fp8_copy"], ((nx as u32 / 32).div_ceil(8), 1, 1), 256, 0, &[Arg::P(x), Arg::P(pb.tmp.ptr), Arg::I(nx as i32)])?;
            xin = pb.tmp.ptr;
        }
        g.launch(self.k["to_f16"], ((nx as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(xin), Arg::P(pb.act16.ptr), Arg::I(nx as i32)])?;
        self.dequant16(ty, wp, sp, pb.w16.ptr, rows, cols)?;
        self.gemm_pf_f16(pb, ds_pf_fp16_acc() >= 2, pb.tmp.ptr, pb.act16.ptr, pb.w16.ptr, y, n, cols, rows, rows)
    }

    fn hc_mixes_rows(&self, fnw: &(DMat, Buf, Buf), h: u64, out: u64, n: usize) -> Result<()> {
        let c = &self.m.cfg;
        // 12 tokens x 12 mixes per block (hc_dots_t12m12: fn read from L2 once per 12 tokens, identical dots);
        // LUMA_HC_DOTS_T=1: one token per block (hc_dots_t); LUMA_HC_OLD=1: one block per mix
        static OLD: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| std::env::var_os("LUMA_HC_OLD").is_some());
        static ONE: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| std::env::var_os("LUMA_HC_DOTS_T").is_some());
        let args = [Arg::P(fnw.0.buf.ptr), Arg::P(h), Arg::P(out), Arg::I((c.hc * c.dim) as i32), Arg::F(c.eps), Arg::I(n as i32)];
        if *OLD {
            self.g.launch(self.k["hc_dots"], (24, n as u32, 1), 256, 0, &args[..5])?;
        } else if *ONE {
            self.g.launch(self.k["hc_dots_t"], (1, n as u32, 1), 256, 0, &args[..5])?;
        } else {
            self.g.launch(self.hk("hc_dots_t12m12", "hc_dots_t12m12_hb"), (2, (n as u32).div_ceil(12), 1), 256, 0, &args)?;
        }
        self.g.launch(self.k["hc_finish_w"], ((n as u32).div_ceil(4), 1, 1), 128, 0, &[Arg::P(out), Arg::P(fnw.1.ptr), Arg::P(fnw.2.ptr), Arg::F(c.hc_eps), Arg::I(c.sinkhorn_iters as i32), Arg::I(n as i32)])
    }

    pub(super) fn rms_rows(&self, x: u64, w: &Buf, out: u64, n: usize, rows: usize, round: bool) -> Result<()> {
        self.g.launch(self.k["rmsnorm"], (rows as u32, 1, 1), 1024, 0, &[Arg::P(x), Arg::P(w.ptr), Arg::P(out), Arg::I(n as i32), Arg::I(n as i32), Arg::I(n as i32), Arg::F(self.m.cfg.eps), Arg::I(round as i32)])
    }

    fn rope_rows(&self, x: u64, heads: usize, hd: usize, compressed: bool, pos: u64, rows: usize, inverse: bool) -> Result<()> {
        let f = if compressed { &self.freqs.1 } else { &self.freqs.0 };
        self.g.launch(self.k["rope_pos"], (rows as u32, 1, 1), 256, 0, &[Arg::P(x), Arg::P(f.ptr), Arg::I(heads as i32), Arg::I(hd as i32), Arg::I(self.m.cfg.rope_dim as i32), Arg::I((heads * hd) as i32), Arg::P(pos), Arg::I(inverse as i32)])
    }

    /// Prefill `tokens` at positions self.pos.. ; `last` = this chunk ends the prompt (run the decoder tail and
    /// return the logits of the final token).
    pub fn prefill_chunk(&mut self, pb: &PrefillBufs, tokens: &[u32], last: bool) -> Result<Option<Vec<f32>>> {
        Ok(self.prefill_pass(pb, tokens, last, false)?.map(|mut v| v.pop().unwrap()))
    }

    pub(super) fn prefill_pass(&mut self, pb: &PrefillBufs, tokens: &[u32], last: bool, all_logits: bool) -> Result<Option<Vec<Vec<f32>>>> {
        self.ensure_kv(self.pos + tokens.len())?;
        // Keep ownership outside all fallible layer work. Kernels/copies can still reference these pinned
        // buffers on an early return, including returns before the CPU caller starts or after it joins.
        let mut hybrid = self.hybrid.take();
        let mut erows = None;
        let r = self.prefill_pass_inner(pb, tokens, last, all_logits, hybrid.as_deref_mut(), &mut erows);
        self.hybrid = hybrid;
        if let Err(e) = &r {
            if let Some(rows) = erows {
                rows.discard();
            }
            self.engram_job_discard();
            // All prefill streams (not just the main stream) must finish before callers can reuse pb,
            // pinned routing/reader buffers or the mapped CPU sum.
            for g in std::iter::once(&self.g).chain(self.g1.as_ref()) {
                if let Err(drain) = g.sync_all() {
                    // Returning Err (or unwinding) would allow pb to be freed before DMA completion.
                    // Exit without unwinding or producing a core containing the pinned model arena.
                    eprintln!("fatal: prefill failed ({e:#}); GPU {} drain failed ({drain:#}); engine unusable, terminating before buffer reuse", g.ordinal);
                    std::process::exit(1);
                }
            }
            self.g.bind();
        }
        r
    }

    fn prefill_pass_inner(&mut self, pb: &PrefillBufs, tokens: &[u32], last: bool, all_logits: bool,
                          mut hybrid: Option<&mut Hybrid>, erows: &mut Option<EngramRows>) -> Result<Option<Vec<Vec<f32>>>> {
        let m = self.m;
        let c = &m.cfg;
        let (d, hc, nh, w) = (c.dim, c.hc, c.n_heads, c.window);
        let tn = tokens.len();
        assert!(tn <= pb.tmax);
        self.pre_plan.clear();
        let p0 = self.pos;
        // LUMA_PREFILL_PIN: its ring (once)
        if pin_on() && self.pin.is_none() {
            self.pin_alloc()?;
        }
        let g = &self.g;
        g.bind();
        // LUMA_EMBED_PIN (default on; 0 off): a chunk of at least 1,024 tokens takes its host-side inputs (positions,
        // window rows, embedding rows, first mix) through pinned buffers kept across chunks, each copied by a
        // stream-ordered DMA with no stream sync, so the host prepares the next chunk while the GPU finishes this one
        // (each upload used to synchronize the stream, and the embedding rows went through a fresh pageable buffer:
        // ~95 ms of a 16K chunk's start with the GPU idle). The buffers' previous copies are waited for first.
        let pinned = embed_pin() && tn >= 1024;
        if pinned && self.chunk_in.as_ref().is_none_or(|x| x.cap < tn) {
            if let Some(old) = self.chunk_in.as_ref() {
                g.event_sync(old.ev)?;
                old.ev.destroy();
                old.ev_emb.iter().for_each(|e| e.destroy());
                self.chunk_in = None;
            }
            self.chunk_in = Some(ChunkIn::new(g, tn.max(pb.tmax), d)?);
        }
        // the pinned buffers stay the model's (an error below cannot free them under a DMA); this chunk writes them only
        // here, after their previous copies are done
        let cin = if pinned { self.chunk_in.as_ref().map(|x| (x.emb.host_ptr(), x.emb.bytes, x.ev, x.ev_emb)) } else { None };
        if let Some(x) = cin {
            g.event_sync(x.2)?;
        }
        // ---- the chunk's tables, made on the GPU: positions, window rows (ring slot or W + chunk row), the first hc mix
        g.launch(self.k["prefill_tables"], (((tn * w.max(24)) as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(pb.pos.ptr), Arg::P(pb.winidx.ptr), Arg::P(pb.mix_f.ptr), Arg::I(p0 as i32), Arg::I(tn as i32), Arg::I(w as i32)])?;
        // ---- image rows of this chunk (chunk-local ranges), embedding + engram history
        self.img_rows.clear();
        for (start, rows) in &self.images {
            let (lo, hi) = ((*start).max(p0), (start + rows.len() / d).min(p0 + tn));
            if lo < hi {
                self.img_rows.push((lo - p0, hi - p0));
            }
        }
        for (t, &tk) in tokens.iter().enumerate() {
            let id = self.engram_id(p0 + t, tk);
            self.engram_hist.push(id);
        }
        let t_setup = std::time::Instant::now();
        // the embedding rows' pages requested at once, before the Engram gather queues its reads (a cold
        // table otherwise faults row by row, with read-around); decoded below
        let mut emb: Vec<u32> = (0..tn).filter(|&t| self.image_row(p0 + t).is_none()).map(|t| tokens[t]).collect();
        emb.sort_unstable();
        emb.dedup();
        for &r in &emb {
            crate::experts::will_need(m.embed.row(r as usize));
        }
        // Engram rows: prefetched during the previous chunk when the caller set engram_lookahead, else gathered from now
        // on a helper thread (each engram layer's rows received at that layer); then start the next chunk's, which waits
        // until this chunk's gather is done
        let (first, mut ahead) = (std::mem::take(&mut self.first_chunk), None);
        if m.engram.is_some() && !c.engram_layers.is_empty() {
            let ebase = self.engram_hist.len() - tn;
            let pre = match self.engram_job.take() {
                Some(j) if j.start == ebase && j.toks.as_slice() == tokens => Some(j.rows),
                Some(j) => {
                    j.rows.discard();
                    None
                }
                None => None,
            };
            // engram_hashes_into looks back at most n-1 positions. Keep the global
            // start on EngramJob for matching, but give each gather a local history.
            let lookback = c.engram_ngram - 1;
            let mut cur = pre.unwrap_or_else(|| {
                let prior = ebase.min(lookback);
                if first && self.images.is_empty() {
                    ahead = run_ahead(c, pb.sub, tn);
                }
                spawn_engram(m, self.engram_hist[ebase - prior..].to_vec(), prior, tn, None, ahead.map(|x| x.0))
            });
            let la = std::mem::take(&mut self.engram_lookahead);
            if !la.is_empty() {
                let start = self.engram_hist.len();
                let prior = start.min(lookback);
                let mut h2 = Vec::with_capacity(prior + la.len());
                h2.extend_from_slice(&self.engram_hist[start - prior..]);
                // the lookahead chunk starts right after this one, at position p0 + tn
                h2.extend(la.iter().enumerate().map(|(i, &t)| self.engram_id(p0 + tn + i, t)));
                let rows = spawn_engram(m, h2, prior, la.len(), cur.done.take(), None);
                self.engram_job = Some(EngramJob { start, toks: la, rows });
            }
            *erows = Some(cur);
        }
        // LUMA_PF_H_BF16: this chunk's h as bf16 (no image in the prompt)
        self.pf_hb = self.embed_bf16 && self.images.is_empty();
        anyhow::ensure!(!pb.narrow || self.pf_hb, "prefill: bf16 rows need a text prompt and a bf16 embedding table");
        anyhow::ensure!(tn * hc * d * self.h_elem() <= pb.h.bytes, "prefill: {tn} rows of {}-byte hc streams exceed the buffer", self.h_elem());
        let g = &self.g;
        // embedding rows ([tn][dim], decoded on threads; image positions take their span row instead) into
        // pb.x (free until layer 0's hc_pre), broadcast to the hc streams of h on the GPU: the same values as building
        // [tn][hc][dim] on the host, without a host buffer hc times the size
        // f32 rows on the GPU: x, or the MoE sums' buffer where x holds bf16 (both free until layer 0)
        let dst = if pb.narrow { pb.a.ptr } else { pb.x.ptr };
        if let Some(x) = cin.filter(|_| m.embed.ty == GType::F16 && self.img_rows.is_empty()) {
            // a text prompt's f16 table: each distinct token's row as it is stored, expanded on the GPU to the same values
            let mut at = vec![0i32; m.embed.rows];
            emb.iter().enumerate().for_each(|(i, &r)| at[r as usize] = i as i32);
            // SAFETY: ChunkIn reserves the index prefix and at least one full f16 row.
            // Wait before reusing the pinned payload, not before using the device table.
            let idx = unsafe { std::slice::from_raw_parts_mut(x.0 as *mut i32, tn) };
            idx.iter_mut().zip(tokens).for_each(|(i, &t)| *i = at[t as usize]);
            let stride = d * 2;
            let capacity = (x.1 - tn * 4) / stride;
            for (batch, ids) in emb.chunks(capacity).enumerate() {
                if batch != 0 {
                    g.event_sync(x.2)?;
                }
                let base = unsafe { (x.0 as *mut u8).add(tn * 4) };
                let rows = unsafe { std::slice::from_raw_parts_mut(base, ids.len() * stride) };
                let per = ids.len().div_ceil(16).max(64);
                let parts: Vec<_> = rows.chunks_mut(per * stride).map(std::sync::Mutex::new).collect();
                reader_pool().run(&|ctx: &crate::cpu::pool::Ctx| {
                    for ci in (ctx.id..parts.len()).step_by(ctx.n) {
                        parts[ci].lock().unwrap().chunks_mut(stride).zip(&ids[ci * per..]).for_each(|(o, &r)| o.copy_from_slice(m.embed.row(r as usize)));
                    }
                });
                let written = (batch * capacity + ids.len()) * stride;
                if batch == 0 {
                    g.htod(dst, unsafe { std::slice::from_raw_parts(x.0 as *const u8, tn * 4 + written) })?;
                } else {
                    g.htod(dst + (tn * 4 + batch * capacity * stride) as u64, rows)?;
                }
                if written < emb.len() * stride {
                    g.record(x.2, false)?;
                }
            }
            g.launch(self.hk("embed_gather", "embed_gather_hb"), ((d as u32).div_ceil(256), tn as u32, 1), 256, 0, &[Arg::P(dst + (tn * 4) as u64), Arg::P(dst), Arg::P(pb.h.ptr), Arg::I(d as i32), Arg::I(hc as i32)])?;
        } else {
            let src: Vec<Option<&[f32]>> = (0..tn).map(|t| self.image_row(p0 + t)).collect();
            let mut own_emb: Vec<f32>;
            let ebuf: &mut [f32] = match cin {
                // SAFETY: pinned rows (ChunkIn::new), used by nothing else until the event
                Some(x) => unsafe { std::slice::from_raw_parts_mut(x.0 as *mut f32, tn.min(EMB_ROWS) * d) },
                None => {
                    own_emb = vec![0f32; tn * d];
                    &mut own_emb[..]
                }
            };
            let fill = |at: usize, buf: &mut [f32]| {
                let per = (buf.len() / d).div_ceil(16).max(64);
                // on reader_pool's persistent threads (idle before layer 0), not 16 new ones per chunk
                let parts: Vec<std::sync::Mutex<&mut [f32]>> = buf.chunks_mut(per * d).map(std::sync::Mutex::new).collect();
                reader_pool().run(&|ctx: &crate::cpu::pool::Ctx| {
                    for ci in (ctx.id..parts.len()).step_by(ctx.n) {
                        let mut ch = parts[ci].lock().unwrap();
                        for (j, e) in ch.chunks_mut(d).enumerate() {
                            let t = at + ci * per + j;
                            match src[t] {
                                Some(r) => e.copy_from_slice(r),
                                None => m.embed.dequant(tokens[t] as usize, e),
                            }
                        }
                    }
                });
            };
            match cin {
                Some(x) if tn > EMB_ROWS => {
                    // halves of the pinned rows in turn, each refilled once its last copy is done
                    let half = EMB_ROWS / 2;
                    let (lo, hi) = ebuf.split_at_mut(half * d);
                    let halves = [lo, hi];
                    for (i, t0) in (0..tn).step_by(half).enumerate() {
                        let n = half.min(tn - t0);
                        if i >= 2 {
                            g.event_sync(x.3[i % 2])?;
                        }
                        let buf = &mut halves[i % 2][..n * d];
                        fill(t0, buf);
                        g.htod(dst + (t0 * d * 4) as u64, buf)?;
                        g.record(x.3[i % 2], false)?;
                    }
                }
                Some(_) => {
                    fill(0, ebuf);
                    g.htod(dst, ebuf)?;
                }
                None => {
                    fill(0, ebuf);
                    g.htod_sync(dst, ebuf)?;
                }
            }
            g.launch(self.hk("hc_bcast", "hc_bcast_hb"), ((d as u32).div_ceil(256), tn as u32, 1), 256, 0, &[Arg::P(dst), Arg::P(pb.h.ptr), Arg::I(d as i32), Arg::I(hc as i32)])?;
        }
        if let Some(x) = cin {
            g.record(x.2, false)?;
        }
        if let Some(p) = self.prof.as_mut() {
            *p.entry("prefill setup (engram start, embedding)").or_default() += t_setup.elapsed().as_secs_f64();
        }
        // the dashboard's prefill progress (`progress`), layer by layer over the full-width layers 0..=20
        // (the decoder layers after them redo only the cone): a one-chunk prompt shows its speed while it is read
        let (progress, wide) = (self.progress.clone(), c.cand_layer + 1);
        let mut reported = 0u64;
        let mut report = |layers: usize| {
            if let Some(p) = &progress {
                let t = (tn * layers.min(wide) / wide) as u64;
                p.fetch_add(t - reported, std::sync::atomic::Ordering::Relaxed);
                reported = t;
            }
        };
        let whole = Span { p0, tn, last, all_logits };
        let inputs = cin.map(|x| x.2);
        if let Some((mid, upto)) = ahead {
            // up to layer `upto` the chunk runs as two, its first `mid` rows while the others' Engram rows are read; each
            // layer has both before the next whole one, so its caches are what one pass over the chunk leaves
            let e = c.engram_layers[0];
            self.prefill_layers(pb, 0..e, whole, &mut hybrid, erows, inputs, &mut report)?;
            // SAFETY: the views go before `pb`; the rows of each are its own
            let (head, rest) = unsafe { (pb.view(c, 0, mid, self.h_elem()), pb.view(c, mid, tn, self.h_elem())) };
            // positions and window rows as the rows' own chunk has them (the mixes hold the layers' by now: made in a scratch)
            let tables = |s: &Self, pb: &PrefillBufs, p0: usize, tn: usize| {
                s.g.launch(s.k["prefill_tables"], (((tn * w.max(24)) as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(pb.pos.ptr), Arg::P(pb.winidx.ptr), Arg::P(pb.tmp.ptr), Arg::I(p0 as i32), Arg::I(tn as i32), Arg::I(w as i32)])
            };
            let src = self.comp_src;
            self.prefill_layers(&head, e..upto, Span { tn: mid, last: false, ..whole }, &mut hybrid, erows, None, &mut |_| {})?;
            self.comp_src = src;
            tables(self, &rest, p0 + mid, tn - mid)?;
            self.prefill_layers(&rest, e..upto, Span { p0: p0 + mid, tn: tn - mid, ..whole }, &mut hybrid, erows, None, &mut |_| {})?;
            tables(self, pb, p0, tn)?;
            self.prefill_layers(pb, upto..c.n_layers, whole, &mut hybrid, erows, None, &mut report)?;
        } else {
            self.prefill_layers(pb, 0..c.n_layers, whole, &mut hybrid, erows, inputs, &mut report)?;
        }
        if let Some(ps) = self.pre_stream.as_ref() {
            self.g.sync_bg(ps)?;
        }
        report(wide);
        let _ = nh;
        self.pos += tn;
        if !last {
            self.g.sync()?;
            return Ok(None);
        }
        if let Some(n) = self.ds.as_mut() {
            let t = n.window().min(tn);
            n.prompt(&self.g, p0 + tn - t, t)?;
        }
        let _ = all_logits;
        // logits of the final token (or of every token, `eval_logits`)
        let rows: Vec<usize> = if all_logits { (0..tn).collect() } else { vec![tn - 1] };
        let mut out = vec![];
        for t in rows {
            let (mix, x) = (pb.mix_f.ptr + (t * 24 * 4) as u64, pb.attn_x(t, d));
            self.g.launch(self.hk("hc_pre", "hc_pre_hb"), (1, 1, 1), 256, 0, &[Arg::P(self.h_row(pb, t)), Arg::P(mix), Arg::I(0), Arg::P(x), Arg::I(d as i32)])?;
            self.rms_rows(x, &self.out_norm, x, d, 1, false)?;
            self.gemv(&self.head, x, pb.logits.ptr)?;
            out.push(self.g.download(pb.logits.ptr, c.vocab)?);
        }
        Ok(Some(out))
    }

    /// `layers` over the chunk rows `span`, which `pb`'s row buffers start with. `inputs`: the event behind layer 0's inputs.
    #[allow(clippy::too_many_arguments)]
    fn prefill_layers(&mut self, pb: &PrefillBufs, layers: std::ops::Range<usize>, Span { p0, tn, last, all_logits }: Span, hybrid: &mut Option<&mut Hybrid>,
                      erows: &mut Option<EngramRows>, inputs: Option<crate::gpu::Event>, report: &mut dyn FnMut(usize)) -> Result<()> {
        let c = &self.m.cfg;
        let (d, hc, w) = (c.dim, c.hc, c.window);
        // (a guess is for the rows it was made from)
        self.ahead.set(None);
        // decoder layer L recomputes the last (n_layers - L) * W tokens: exactly the cone the final token and the
        // decode windows depend on (each layer's window reaches one window further back than the next layer's)
        let mut tail: Option<MoeTail> = None; // the previous layer's MoE rows still to finish (moe_tail)
        // the rows, up to the chunk's end, that layer `li` runs in full: from layer 20 on none in a chunk that does not end the
        // prompt, else those the next layer reads (pf_exact_cone)
        let full = |li: usize| {
            let cone = |layers: usize| tn.min((layers * w).max(1));
            if li < c.cand_layer || all_logits {
                tn
            } else if !last {
                0
            } else if pf_exact_cone() {
                cone(c.n_layers - 1 - li)
            } else if li == c.cand_layer {
                tn - (tn - cone(c.n_layers - li)) / pb.sub * pb.sub
            } else {
                cone(c.n_layers - li)
            }
        };
        let end = layers.end;
        for li in layers {
            report(li);
            // and where the pass is (the dashboard's chunk, layer and pass timing): two relaxed stores
            if self.progress.is_some() {
                super::note_prefill_layer(p0, tn, li);
            }
            let enc = li <= c.cand_layer; // layers 0..=20 see every token
            if !enc && !last {
                break;
            }
            // eval (logits at every position) needs the decoder on every row
            let n = if enc || all_logits { tn } else { tn.min((c.n_layers - li) * w) };
            let r0 = tn - n;
            // rows r0..kv_end leave only what later layers and tokens read of them: window KV, and layer 20's (cand_layer)
            // compressed latents and index keys (after project-maya 9bfebb5)
            let kv_end = tn - full(li);
            // the attention's passes, pb.sub rows at most: one pass may hold rows of both kinds, else the full rows start a
            // pass of their own (GPU1 and the MoE tail count passes from kv_end)
            let passes: Vec<(usize, usize)> = if tn - r0 <= pb.sub {
                vec![(r0, tn - r0)]
            } else {
                let cut = |lo: usize, hi: usize| (lo..hi).step_by(pb.sub).map(move |a| (a, pb.sub.min(hi - a)));
                cut(r0, kv_end).chain(cut(kv_end, tn)).collect()
            };
            if let Some(eidx) = c.engram_layers.iter().position(|&x| x == li) {
                if let Some(mut t) = tail.take() {
                    self.moe_tail(pb, &mut t, tn)?;
                }
                let tq = std::time::Instant::now();
                // the gather thread sends the engram layers in order, and the layers run in order
                let rows = erows
                    .as_ref()
                    .ok_or_else(|| anyhow::anyhow!("engram rows: no gather job"))?
                    .rx
                    .recv()
                    .map_err(|_| anyhow::anyhow!("engram gather thread ended early (layer {li}, engram {eidx})"))??;
                self.ptimes.engram_wait += tq.elapsed();
                if let Some(p) = self.prof.as_mut() {
                    *p.entry("prefill engram . rows wait").or_default() += tq.elapsed().as_secs_f64();
                }
                // image rows pass through untouched (model.py: the gate is shut on image tokens). kept on
                // the host around the layer rather than in extra VRAM, which the expert cache has taken
                let row = hc * d;
                let saved: Vec<(usize, Vec<f32>)> = self
                    .img_rows
                    .iter()
                    .map(|&(lo, hi)| Ok((lo, self.g.download::<f32>(pb.h.ptr + (lo * row * 4) as u64, (hi - lo) * row)?)))
                    .collect::<Result<_>>()?;
                self.prefill_engram(pb, li, tn, &rows, hybrid.as_deref().map(|h| &h.x))?;
                for (lo, v) in &saved {
                    self.g.htod_sync(pb.h.ptr + (lo * row * 4) as u64, v)?;
                }
                if self.prof.is_some() {
                    self.g.sync()?;
                    *self.prof.as_mut().unwrap().entry("prefill engram").or_default() += tq.elapsed().as_secs_f64();
                }
            }
            // Queue the previous layer's MoE tail on `side` BEFORE pre-staging on `pre_stream`, and wait for its
            // last slice (`pb.ev_tail[last]`) on `pre_stream` so pre-staging never sits ahead of `moe_tail`'s
            // GPU1-output H2D copy in GPU0's copy engine queue.
            let tail_done_ev = if let Some(t) = tail.as_mut() {
                self.moe_tail(pb, t, 0)?;
                (t.lead > 0).then(|| pb.ev_tail[t.lead.div_ceil(pb.sub) - 1])
            } else {
                // the chunk's inputs first: layer 0 waits for their last small copy, which queued behind the pre-staged experts
                inputs.filter(|_| li == 0)
            };
            // GPU1's batches of this layer's expert rows; LUMA_PF_G1_EARLY: with several, the router runs behind each
            // attention pass and its picks go to the host batch by batch (prefill_moe starts GPU1 on them)
            let fuse_hc = pf_attn_fuse() && d <= 6144;
            let fuse_ffn_in = fuse_hc && tn > kv_end;
            let ship_in_attn = pf_ship_overlap() && fuse_ffn_in && self.g1p.is_some();
            let g1_rows = if self.g1p.is_some() && tn > kv_end { self.g1_batch(tn - kv_end) } else { 0 };
            let routed = ship_in_attn && pf_g1_early() && route_early() && g1_rows < tn - kv_end;
            self.g1_pick = if routed { self.g1_streams(li) } else { vec![] };
            // LUMA_PREFILL_PRESTAGE / LUMA_PF_PRESTAGE_SLAB: copy top arena experts during attention
            if tn > kv_end {
                self.prestage(pb, li, tn, tn - kv_end, p0, tail_done_ev)?;
                if last && !all_logits {
                    self.lend_ahead(li, tn - r0, tn - kv_end)?;
                }
            }
            // attention half, pb.sub rows per pass: a pass reads the earlier passes' rows only through the
            // window rows (pb.wins) and the compressed caches, which every pass appends to in row order
            let tq = std::time::Instant::now();
            let attn_w16 = if tn - r0 > pb.sub { self.build_attn_w16(pb, li, kv_end, tn)? } else { None };
            if routed {
                self.route_host_for(pb, (tn - kv_end) * c.top_k)?;
            }
            anyhow::ensure!(!pb.narrow || fuse_ffn_in || tn == kv_end, "prefill: bf16 rows need the fused attention tail");
            for (a0, na) in passes {
                if let Some(t) = tail.as_mut() {
                    self.moe_tail(pb, t, a0 + na)?;
                }
                let arow = |base: u64, width: usize| base + (a0 * width * 4) as u64;
                let l = &self.layers[li];
                // the pass's full rows: f0..f0 + nf
                let f0 = kv_end.clamp(a0, a0 + na);
                let nf = a0 + na - f0;
                let frow = |base: u64, width: usize| base + (f0 * width * 4) as u64;
                if let Some((n, i)) = self.ds.as_ref().filter(|_| last).and_then(|n| Some((n, n.layers.iter().position(|&x| x == li)?))) {
                    // LUMA_DSPARK: the rows of the draft model's window
                    let from = tn - n.window().min(tn);
                    let at = from.max(a0);
                    if at < a0 + na {
                        n.feature(&self.g, self.h_row(pb, at), self.pf_hb, i, a0 + na - at, n.tail(at - from))?;
                    }
                }
                if nf > 0 {
                    self.hc_mixes_rows(&l.hc_attn, self.h_row(pb, f0), frow(pb.mix_a.ptr, 24), nf)?;
                }
                if fuse_hc {
                    self.g.launch(
                        self.hk("hc_pre_rms_rows", "hc_pre_rms_rows_hb"),
                        (na as u32, 1, 1),
                        1024,
                        0,
                        &[Arg::P(self.h_row(pb, a0)), Arg::P(arow(pb.mix_f.ptr, 24)), Arg::P(l.attn_norm.ptr), Arg::P(pb.attn_x(a0, d)), Arg::I(d as i32), Arg::F(c.eps)],
                    )?;
                } else {
                    self.g.launch(self.hk("hc_pre", "hc_pre_hb"), (na as u32, 1, 1), 256, 0, &[Arg::P(self.h_row(pb, a0)), Arg::P(arow(pb.mix_f.ptr, 24)), Arg::I(0), Arg::P(arow(pb.x.ptr, d)), Arg::I(d as i32)])?;
                    self.rms_rows(arow(pb.x.ptr, d), &l.attn_norm, arow(pb.x.ptr, d), d, na, true)?;
                }
                self.prefill_attention(pb, li, a0, na, tn, p0, a0 == r0, f0, attn_w16.as_ref())?;
                if nf > 0 {
                    if fuse_ffn_in {
                        let abl_ptr = self.ablate.get(li).and_then(|s| s[ABL_ATTN].as_ref()).filter(|_| self.ablate_on).map_or(0u64, |v| v.ptr);
                        let l = &self.layers[li];
                        self.g.launch(
                            self.hk("attn_tail_fused", pb.xk("attn_tail_fused_hb", "attn_tail_fused_xb")),
                            (nf as u32, 1, 1),
                            1024,
                            0,
                            &[
                                Arg::P(self.h_row(pb, f0)),
                                Arg::P(frow(pb.a.ptr, d)),
                                Arg::P(frow(pb.mix_a.ptr, 24)),
                                Arg::P(abl_ptr),
                                Arg::P(l.ffn_norm.ptr),
                                Arg::P(pb.x_row(f0, d)),
                                Arg::I(d as i32),
                                Arg::F(c.eps),
                            ],
                        )?;
                        let (s0, n) = (f0 - kv_end, tn - kv_end);
                        if ship_in_attn {
                            self.ship_x_gpu1(pb, pb.x_row(f0, d), n, g1_rows, s0, nf)?;
                        }
                        if routed {
                            self.route_rows(pb, li, kv_end, s0, nf)?;
                            // (the last batch's picks end the pass: prefill_moe copies them)
                            if (s0 + nf) % g1_rows == 0 && s0 + nf < n {
                                self.route_to_host(pb, s0 + nf - g1_rows, s0 + nf, self.g1p.as_ref().unwrap().ev_route[s0 / g1_rows])?;
                            }
                        }
                    } else {
                        self.ablate_rows(li, ABL_ATTN, frow(pb.a.ptr, d), nf, d, false, false)?;
                        self.g.launch(self.hk("hc_post", "hc_post_hb"), (nf as u32, 1, 1), 256, 0, &[Arg::P(self.h_row(pb, f0)), Arg::P(frow(pb.a.ptr, d)), Arg::P(frow(pb.mix_a.ptr, 24)), Arg::I(d as i32)])?;
                    }
                }
            }
            if let Some(mut t) = tail.take() {
                self.moe_tail(pb, &mut t, tn)?;
            }
            if self.prof.is_some() {
                self.g.sync()?;
                *self.prof.as_mut().unwrap().entry("prefill attention+indexer").or_default() += tq.elapsed().as_secs_f64();
            }
            // ffn half, the rows past kv_end (the hybrid decides on the untrimmed row count)
            let untrimmed = n;
            let (r0, n) = (kv_end, tn - kv_end);
            if n == 0 {
                continue;
            }
            let hrow = |base: u64, width: usize| base + (r0 * width * 4) as u64;
            let l = &self.layers[li];
            if !fuse_ffn_in {
                self.g.launch(self.hk("hc_pre", "hc_pre_hb"), (n as u32, 1, 1), 256, 0, &[Arg::P(self.h_row(pb, r0)), Arg::P(hrow(pb.mix_a.ptr, 24)), Arg::I(0), Arg::P(hrow(pb.x.ptr, d)), Arg::I(d as i32)])?;
            }
            self.hc_mixes_rows(&l.hc_ffn, self.h_row(pb, r0), hrow(pb.mix_f.ptr, 24), n)?;
            if !fuse_ffn_in {
                self.rms_rows(hrow(pb.x.ptr, d), &l.ffn_norm, hrow(pb.x.ptr, d), d, n, true)?;
            }
            let tq = std::time::Instant::now();
            let tail_n = if last { lend_prefill_tail() } else { 0 };
            let tail_from = if tail_n > 0 { Some(n.saturating_sub(tail_n)) } else { None };
            tail = Some(self.prefill_moe(pb, li, r0, n, untrimmed, hybrid.as_deref_mut(), ship_in_attn, routed.then_some(g1_rows), tail_from, if li + 1 < end { full(li + 1) } else { 0 })?);
            let dt = tq.elapsed();
            self.ptimes.moe_total += dt;
            if dt > self.ptimes.moe_max {
                (self.ptimes.moe_max, self.ptimes.moe_max_layer) = (dt, li);
            }
            if self.prof.is_some() {
                self.g.sync()?;
                *self.prof.as_mut().unwrap().entry("prefill moe").or_default() += tq.elapsed().as_secs_f64();
            }
        }
        if let Some(mut t) = tail.take() {
            self.moe_tail(pb, &mut t, tn)?;
        }
        Ok(())
    }

    /// Rows of one engram layer for this chunk (`data`, from `engram_rows`) -> kv projection -> gate into h.
    /// With `EngramData::Compact` / `CompactBf16` (`LUMA_PF_ENGRAM_RING`), expands each pass in parallel on `reader_pool`
    /// into a 2-slot pinned ring carved from `self.pin.buf` or borrowed from `hybrid.x` (+0 MB RssAnon), overlapping
    /// pass `s+1`'s CPU expand with pass `s`'s async `htod` + GEMM + gate.
    fn prefill_engram(&mut self, pb: &PrefillBufs, li: usize, tn: usize, data: &EngramData, hybrid_x: Option<&crate::gpu::HostBuf>) -> Result<()> {
        let c = &self.m.cfg;
        let (hd, per) = (c.engram_dim, (c.engram_ngram - 1) * c.engram_heads);
        // rows -> o, kv projection -> tmp, gate into h: pb.sub rows per pass (stream-ordered reuse of o / tmp)
        let l = &self.layers[li];
        let kvw = l.engram_kv.as_ref().unwrap();
        let w = per * hd;
        let use_i8 = prefill_i8() && prefill_i8_skip() & I8_ENG == 0 && kvw.cols % 4 == 0 && kvw.rows % 4 == 0 && !kvw.act_fp8 && kvw.rows <= 32768 && kvw.m1.is_none();
        let eng_cached = pf_once_dq() && tn > pb.sub && !use_i8 && kvw.m1.is_none() && !kvw.act_fp8 && kvw.rows * kvw.cols * 2 <= pb.w16.bytes;
        if eng_cached {
            self.dequant_dmat_f16(kvw, 0, pb.w16.ptr)?;
        }
        let run_pass = |s: &Self, s0: usize, ns: usize| -> Result<()> {
            let l = &s.layers[li];
            let kvw = l.engram_kv.as_ref().unwrap();
            let fit = pb.w16.bytes / (kvw.cols * 2);
            if eng_cached {
                s.gemm_w16(pb, kvw, 0, pb.w16.ptr, pb.o.ptr, kvw.cols, pb.tmp.ptr, kvw.rows, ns)?;
            } else if fit < kvw.rows && kvw.m1.is_none() {
                // the matrix's rows in groups (not `gemm_group`: its scratch is tmp, which their output fills)
                let (step, nx) = (fit / 1024 * 1024, ns * kvw.cols);
                let mut xin = pb.o.ptr;
                if kvw.act_fp8 {
                    s.g.launch(s.k["fake_fp8_copy"], ((nx as u32 / 32).div_ceil(8), 1, 1), 256, 0, &[Arg::P(xin), Arg::P(pb.q.ptr), Arg::I(nx as i32)])?;
                    xin = pb.q.ptr;
                }
                if !use_i8 {
                    s.g.launch(s.k["to_f16"], ((nx as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(xin), Arg::P(pb.act16.ptr), Arg::I(nx as i32)])?;
                }
                for r0 in (0..kvw.rows).step_by(step) {
                    let (nr, y) = (step.min(kvw.rows - r0), pb.tmp.ptr + (r0 * 4) as u64);
                    if use_i8 {
                        s.gemm8(pb, I8_ENG, kvw, r0, nr, kvw.cols, pb.o.ptr, kvw.cols, y, kvw.rows, ns)?;
                        continue;
                    }
                    s.dequant_rows_f16(kvw, r0, nr, pb.w16.ptr)?;
                    s.g.gemm_f16(pb.act16.ptr, pb.w16.ptr, y, ns, kvw.cols, nr, kvw.rows)?;
                }
            } else {
                s.gemm8(pb, I8_ENG, kvw, 0, kvw.rows, kvw.cols, pb.o.ptr, kvw.cols, pb.tmp.ptr, kvw.rows, ns)?;
            }
            let hs = s.h_row(pb, s0);
            s.ablate_rows(li, ABL_ENGRAM, pb.tmp.ptr + (c.hc * c.dim * 4) as u64, ns, kvw.rows, false, false)?;
            s.g.launch(s.hk("engram_gate_t", "engram_gate_t_hb"), (c.hc as u32, ns as u32, 1), 1024, 0, &[Arg::P(hs), Arg::P(pb.tmp.ptr), Arg::P(l.engram_qk.as_ref().unwrap().ptr), Arg::I(c.dim as i32), Arg::F(c.eps)])
        };
        // Helper to borrow a 2-slot pinned ring of `need_bytes` from `self.pin.buf` or idle `hybrid.x`.
        let borrow_ring = |s: &Self, need_bytes: usize| -> Result<Option<*mut u8>> {
            if let Some(p) = s.pin.as_ref().filter(|p| p.buf.bytes >= need_bytes) {
                for &ev in &p.ev {
                    s.g.event_sync(ev)?;
                }
                return Ok(Some(p.buf.host_ptr()));
            }
            if let Some(hx) = hybrid_x.filter(|hx| hx.bytes >= need_bytes) {
                return Ok(Some(hx.host_ptr()));
            }
            Ok(None)
        };
        match data {
            EngramData::Flat(ebuf) => {
                for s0 in (0..tn).step_by(pb.sub) {
                    let ns = pb.sub.min(tn - s0);
                    self.g.htod_sync(pb.o.ptr, &ebuf[s0 * w..(s0 + ns) * w])?;
                    run_pass(self, s0, ns)?;
                }
            }
            EngramData::Compact { idx, ubuf } => {
                let max_ns = pb.sub.min(tn);
                let slot_stride = (max_ns * w).div_ceil(64) * 64; // 256-byte aligned slot stride in f32s
                let need_bytes = 2 * slot_stride * 4;
                if let Some(base) = borrow_ring(self, need_bytes)?.map(|p| p as *mut f32) {
                    let mut last_slot = None;
                    for (pi, s0) in (0..tn).step_by(pb.sub).enumerate() {
                        let ns = pb.sub.min(tn - s0);
                        let slot = pi & 1;
                        if pi >= 2 {
                            self.g.event_sync(pb.ev_eng[slot])?;
                        }
                        // SAFETY: borrowed buffer is pinned and >= 2 * slot_stride * 4 bytes; previous DMA on this slot
                        // completed, and buffer stays owned by self.pin or hybrid.x for the duration of prefill_engram.
                        let dst = unsafe { std::slice::from_raw_parts_mut(base.add(slot * slot_stride), ns * w) };
                        expand_engram_slice(&idx[s0 * per..(s0 + ns) * per], ubuf, hd, dst);
                        self.g.htod(pb.o.ptr, dst)?;
                        self.g.record(pb.ev_eng[slot], false)?;
                        run_pass(self, s0, ns)?;
                        last_slot = Some(slot);
                    }
                    // Sync the final main-stream htod before returning so self.pin.buf / hybrid.x is 100% idle for prefill_moe.
                    if let Some(slot) = last_slot {
                        self.g.event_sync(pb.ev_eng[slot])?;
                    }
                } else {
                    let mut tmp = vec![0f32; max_ns * w];
                    for s0 in (0..tn).step_by(pb.sub) {
                        let ns = pb.sub.min(tn - s0);
                        let dst = &mut tmp[..ns * w];
                        expand_engram_slice(&idx[s0 * per..(s0 + ns) * per], ubuf, hd, dst);
                        self.g.htod_sync(pb.o.ptr, dst)?;
                        run_pass(self, s0, ns)?;
                    }
                }
            }
            EngramData::CompactBf16 { idx, ubuf } => {
                let max_ns = pb.sub.min(tn);
                let slot_stride = (max_ns * w).div_ceil(128) * 128; // 256-byte aligned slot stride in u16s
                let need_bytes = 2 * slot_stride * 2;
                let ring = borrow_ring(self, need_bytes)?;
                // When eng_cached: the distinct rows and `idx` go up whole into pb.a (free until the attention writes it:
                // the previous layer's sums are in h), and the GPU puts each pass's rows in place as f16 in pb.act16.
                let on_gpu = ring.is_some() && eng_cached && hd % 8 == 0 && ubuf.len() * 2 + idx.len() * 4 <= pb.a.bytes;
                // Else H2D bf16 -> pb.o, bf16 -> f16 into pb.act16 via dequant16(BF16), or (use_i8 / single-pass / act_fp8 / m1)
                // H2D bf16 -> pb.q (idle during engram), widen bf16 -> f32 into pb.o.
                let htod_dst = if eng_cached { pb.o.ptr } else { pb.q.ptr };
                let run_pass_bf16 = |s: &Self, s0: usize, ns: usize| -> Result<()> {
                    if eng_cached {
                        let l = &s.layers[li];
                        let kvw = l.engram_kv.as_ref().unwrap();
                        if on_gpu {
                            let at = pb.a.ptr + (ubuf.len() * 2 + s0 * per * 4) as u64;
                            s.g.launch(s.k["engram_gather"], (((w / 8) as u32).div_ceil(256), ns as u32, 1), 256, 0, &[Arg::P(pb.a.ptr), Arg::P(at), Arg::P(pb.act16.ptr), Arg::I(per as i32), Arg::I(hd as i32)])?;
                        } else {
                            s.dequant16(GType::BF16 as u32 as i32, pb.o.ptr, 0, pb.act16.ptr, ns, w)?;
                        }
                        let hs = s.h_row(pb, s0);
                        let has_eng_abl = s.ablate.get(li).and_then(|v| v[ABL_ENGRAM].as_ref()).filter(|_| s.ablate_on).is_some();
                        if pf_engram_fp16_acc() && !has_eng_abl && ns * kvw.rows * 2 <= pb.tmp.bytes {
                            s.g.gemm_f16h_c16(pb.act16.ptr, pb.w16.ptr, pb.tmp.ptr, ns, kvw.cols, kvw.rows, kvw.rows)?;
                            s.g.launch(s.hk("engram_gate_t_f16", "engram_gate_t_f16_hb"), (c.hc as u32, ns as u32, 1), 1024, 0, &[Arg::P(hs), Arg::P(pb.tmp.ptr), Arg::P(l.engram_qk.as_ref().unwrap().ptr), Arg::I(c.dim as i32), Arg::F(c.eps)])
                        } else {
                            s.g.gemm_f16(pb.act16.ptr, pb.w16.ptr, pb.tmp.ptr, ns, kvw.cols, kvw.rows, kvw.rows)?;
                            s.ablate_rows(li, ABL_ENGRAM, pb.tmp.ptr + (c.hc * c.dim * 4) as u64, ns, kvw.rows, false, false)?;
                            s.g.launch(s.hk("engram_gate_t", "engram_gate_t_hb"), (c.hc as u32, ns as u32, 1), 1024, 0, &[Arg::P(hs), Arg::P(pb.tmp.ptr), Arg::P(l.engram_qk.as_ref().unwrap().ptr), Arg::I(c.dim as i32), Arg::F(c.eps)])
                        }
                    } else {
                        let nv = ns * w;
                        s.g.launch(s.k["qwp_bf16_f32"], ((nv as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(pb.q.ptr), Arg::P(pb.o.ptr), Arg::P(nv as u64)])?;
                        run_pass(s, s0, ns)
                    }
                };
                if let Some(ring) = ring.filter(|_| on_gpu) {
                    // SAFETY: plain values as bytes
                    let bytes = unsafe { [std::slice::from_raw_parts(ubuf.as_ptr() as *const u8, ubuf.len() * 2), std::slice::from_raw_parts(idx.as_ptr() as *const u8, idx.len() * 4)] };
                    let (stride, mut dst, mut i) = (slot_stride * 2, pb.a.ptr, 0);
                    for part in bytes.iter().flat_map(|b| b.chunks(stride)) {
                        if i >= 2 {
                            self.g.event_sync(pb.ev_eng[i & 1])?;
                        }
                        // SAFETY: a slot of the pinned ring (`stride` bytes each), whose last copy is done
                        let slot = unsafe { std::slice::from_raw_parts_mut(ring.add((i & 1) * stride), part.len()) };
                        let per_thr = part.len().div_ceil(pin_threads()).next_multiple_of(4096);
                        let parts: Vec<std::sync::Mutex<(&mut [u8], &[u8])>> = slot.chunks_mut(per_thr).zip(part.chunks(per_thr)).map(std::sync::Mutex::new).collect();
                        reader_pool().run(&|ctx: &crate::cpu::pool::Ctx| {
                            for ci in (ctx.id..parts.len()).step_by(ctx.n) {
                                let mut g = parts[ci].lock().unwrap();
                                let (o, s) = &mut *g;
                                o.copy_from_slice(s);
                            }
                        });
                        self.g.htod(dst, slot)?;
                        self.g.record(pb.ev_eng[i & 1], false)?;
                        (dst, i) = (dst + part.len() as u64, i + 1);
                    }
                    for s0 in (0..tn).step_by(pb.sub) {
                        run_pass_bf16(self, s0, pb.sub.min(tn - s0))?;
                    }
                    // (the ring goes back to its owner)
                    for ev in &pb.ev_eng[..i.min(2)] {
                        self.g.event_sync(*ev)?;
                    }
                } else if let Some(base) = ring.map(|p| p as *mut u16) {
                    let mut last_slot = None;
                    for (pi, s0) in (0..tn).step_by(pb.sub).enumerate() {
                        let ns = pb.sub.min(tn - s0);
                        let slot = pi & 1;
                        if pi >= 2 {
                            self.g.event_sync(pb.ev_eng[slot])?;
                        }
                        // SAFETY: borrowed buffer is pinned and >= 2 * slot_stride * 2 bytes; previous DMA on this slot
                        // completed, and buffer stays owned by self.pin or hybrid.x for the duration of prefill_engram.
                        let dst = unsafe { std::slice::from_raw_parts_mut(base.add(slot * slot_stride), ns * w) };
                        expand_engram_slice(&idx[s0 * per..(s0 + ns) * per], ubuf, hd, dst);
                        self.g.htod(htod_dst, dst)?;
                        self.g.record(pb.ev_eng[slot], false)?;
                        run_pass_bf16(self, s0, ns)?;
                        last_slot = Some(slot);
                    }
                    // Sync the final main-stream htod before returning so self.pin.buf / hybrid.x is 100% idle for prefill_moe.
                    if let Some(slot) = last_slot {
                        self.g.event_sync(pb.ev_eng[slot])?;
                    }
                } else {
                    let mut tmp = vec![0u16; max_ns * w];
                    for s0 in (0..tn).step_by(pb.sub) {
                        let ns = pb.sub.min(tn - s0);
                        let dst = &mut tmp[..ns * w];
                        expand_engram_slice(&idx[s0 * per..(s0 + ns) * per], ubuf, hd, dst);
                        self.g.htod_sync(htod_dst, dst)?;
                        run_pass_bf16(self, s0, ns)?;
                    }
                }
            }
        }
        Ok(())
    }

    /// Chunk rows r0..r0+n of layer `li` (`first`: the layer's first pass in this chunk).
    /// The rows before `f0` get just what later layers and tokens read of them (window KV, compressed latents, index keys);
    /// the rows from it on, which may be none, the attention too
    #[allow(clippy::too_many_arguments)]
    fn prefill_attention(&mut self, pb: &PrefillBufs, li: usize, r0: usize, n: usize, tn: usize, p0: usize, first: bool, f0: usize, aw: Option<&AttnW16>) -> Result<()> {
        let m = self.m;
        let c = &m.cfg;
        let (d, hd, nh, w) = (c.dim, c.head_dim, c.n_heads, c.window);
        let ratio = m.layers[li].ratio;
        let compressed = ratio > 0;
        let nf = r0 + n - f0;
        let rowf = |base: u64, width: usize| base + (f0 * width * 4) as u64;
        let x = pb.attn_x(r0, d);
        let xf = x + ((f0 - r0) * d * 4) as u64;
        let (posr, posf) = (pb.pos.ptr + (r0 * 4) as u64, rowf(pb.pos.ptr, 1));
        let l = &self.layers[li];
        // LUMA_PF_Q_BF16: q_b output stays bf16 when the fast attention kernel (single bf16 q) will read it.
        let q_bf16 = nf > 8
            && pf_q_bf16()
            && pf_t16_fuse()
            && pb.attn_tc.fast
            && ds_pf_fp16_acc() >= 2
            && l.q_b.m1.as_ref().is_some_and(|m1| {
                m1.batch == 1
                    && m1.k == l.q_b.cols
                    && m1.k % 128 == 0
                    && m1.n == l.q_b.rows
                    && m1.n == nh * hd
                    && m1.n % 128 == 0
                    && hd % 4 == 0
                    && c.rope_dim % 4 == 0
                    && c.rope_dim <= hd
                    && (hd - c.rope_dim) % 4 == 0
                    && nf * m1.n * 2 <= pb.tmp.bytes
            });
        if nf > 0 {
            if let Some(wc) = aw {
                self.gemm_w16(pb, &l.q_a, 0, wc.q_a, xf, l.q_a.cols, pb.qr.ptr, l.q_a.rows, nf)?;
            } else {
                self.gemm(pb, &l.q_a, xf, pb.qr.ptr, nf)?;
            }
            self.rms_rows(pb.qr.ptr, &l.q_a_norm, pb.qr.ptr, c.q_lora, nf, true)?;
            if dense_i8(&l.q_b, I8_QOB) {
                let (y, ldy) = (pb.q.ptr, l.q_b.rows);
                let out = if q_bf16 { DenseOut::Q { y, ldy, pos: posf, compressed } } else { DenseOut::F32 { y, ldy } };
                self.gemm_m1_i8(pb, &l.q_b, 0, aw.map(|a| a.q_b), "pack_t16_pre_i8", pb.qr.ptr, l.q_b.cols, out, nf)?;
                if !q_bf16 {
                    self.rope_rows(y, nh, hd, compressed, posf, nf, false)?;
                }
            } else if q_bf16 {
                let m1 = l.q_b.m1.as_ref().unwrap();
                if let Some(wc) = aw {
                    self.gemm_w16_q_bf16(pb, &l.q_b, m1, wc.q_b, pb.qr.ptr, l.q_b.cols, pb.q.ptr, l.q_b.rows, nf, posf, compressed)?;
                } else {
                    self.gemm_m1_q_bf16(pb, &l.q_b, m1, pb.qr.ptr, l.q_b.cols, pb.q.ptr, l.q_b.rows, nf, posf, compressed)?;
                }
            } else {
                if let Some(wc) = aw {
                    self.gemm_w16(pb, &l.q_b, 0, wc.q_b, pb.qr.ptr, l.q_b.cols, pb.q.ptr, l.q_b.rows, nf)?;
                } else {
                    self.gemm8(pb, I8_QB, &l.q_b, 0, l.q_b.rows, l.q_b.cols, pb.qr.ptr, l.q_b.cols, pb.q.ptr, l.q_b.rows, nf)?;
                }
                self.rope_rows(pb.q.ptr, nh, hd, compressed, posf, nf, false)?;
            }
        }
        let l = &self.layers[li];
        if let Some(wc) = aw {
            self.gemm_w16(pb, &l.kv, 0, wc.kv, x, l.kv.cols, pb.kv.ptr, l.kv.rows, n)?;
        } else {
            self.gemm(pb, &l.kv, x, pb.kv.ptr, n)?;
        }
        self.rms_rows(pb.kv.ptr, &l.kv_norm, pb.kv.ptr, hd, n, false)?;
        self.rope_rows(pb.kv.ptr, 1, hd, compressed, posr, n, false)?;
        self.fake_fp8(pb.kv.ptr, n * hd)?;
        // combined window rows: [ring (W) | chunk rows]; this pass covers chunk rows r0..r0+n. The ring part is the
        // ring as it was before the chunk: copied on the first pass only (ring_scatter below updates the ring)
        if first {
            self.g.dtod(pb.wins.ptr, l.window.ptr, w * hd * 2)?;
        }
        self.store_bf16(pb.kv.ptr, pb.wins.ptr + ((w + r0) * hd * 2) as u64, n * hd)?;
        // the ring keeps the newest W positions for decode
        self.g.launch(self.k["ring_scatter"], (n as u32, 1, 1), 128, 0, &[Arg::P(pb.wins.ptr + ((w + r0) * hd * 2) as u64), Arg::P(l.window.ptr), Arg::I((p0 + r0) as i32), Arg::I(n as i32), Arg::I(w as i32), Arg::I(hd as i32)])?;
        let mut kcomp = 0usize;
        if compressed {
            let is_src = c.kv_sources.contains(&li);
            let mut new_lat = 0usize; // latents appended by this chunk (pre-RoPE copies in pb.lat)
            let mut lat_pos: Vec<i32> = vec![];
            let mut lat_lin: (i32, i32) = (0, 1);
            if is_src {
                let l = &self.layers[li];
                let ck = l.comp_kv.as_ref().unwrap();
                if ratio == 1 {
                    if let Some(wc) = aw {
                        self.gemm_w16(pb, ck, 0, wc.comp_kv, x, ck.cols, pb.lat.ptr, ck.rows, n)?;
                    } else {
                        self.gemm(pb, ck, x, pb.lat.ptr, n)?;
                    }
                    self.rms_rows(pb.lat.ptr, l.comp_norm.as_ref().unwrap(), pb.lat.ptr, hd, n, false)?;
                    new_lat = n;
                    lat_lin = ((p0 + r0) as i32, 1);
                    if !pf_idx_clean() {
                        lat_pos = (0..n).map(|t| (p0 + r0 + t) as i32).collect();
                    }
                } else {
                    let cg = l.comp_gate.as_ref().unwrap();
                    if let Some(wc) = aw {
                        self.gemm_w16(pb, ck, 0, wc.comp_kv, x, ck.cols, pb.ckv.ptr, ck.rows, n)?;
                        self.gemm_w16(pb, cg, 0, wc.comp_gate, x, cg.cols, pb.csc.ptr, cg.rows, n)?;
                    } else {
                        self.gemm(pb, ck, x, pb.ckv.ptr, n)?;
                        self.gemm(pb, cg, x, pb.csc.ptr, n)?;
                    }
                    let (ks, ss) = l.comp_state.as_ref().unwrap();
                    let off = (p0 + r0) % 2; // 1: the first group's first token is in the carried state
                    let total = off + n;
                    let groups = total / 2;
                    if groups > 0 {
                        self.g.launch(self.k["compress_pairs"], (groups as u32, 1, 1), 512, 0, &[Arg::P(pb.ckv.ptr), Arg::P(pb.csc.ptr), Arg::P(ks.ptr), Arg::P(ss.ptr), Arg::I(off as i32), Arg::P(pb.lat.ptr), Arg::I(hd as i32)])?;
                        self.rms_rows(pb.lat.ptr, l.comp_norm.as_ref().unwrap(), pb.lat.ptr, hd, groups, false)?;
                    }
                    // a trailing half group waits in the state (slot 0 = position with p % 2 == 0)
                    if total % 2 == 1 {
                        let last = n - 1;
                        self.g.dtod(ks.ptr, pb.ckv.ptr + (last * hd * 4) as u64, hd * 4)?;
                        self.g.dtod(ss.ptr, pb.csc.ptr + (last * hd * 4) as u64, hd * 4)?;
                    }
                    new_lat = groups;
                    // group g ends at chunk row 2g + 1 - off: position p_end; the latent sits at p_end + 1 - ratio
                    lat_lin = ((p0 + r0 - off) as i32, 2);
                    if !pf_idx_clean() {
                        lat_pos = (0..groups).map(|gi| (p0 + r0 + 2 * gi + 1 - off + 1 - 2) as i32).collect();
                    }
                }
                self.comp_src = li;
            }
            // index keys from this chunk's latents (owners), then queries for the full rows
            if c.index_sources.contains(&li) {
                let tq = std::time::Instant::now();
                if nf == 0 {
                    self.prefill_index_keys(pb, li, new_lat, lat_lin, &lat_pos, aw)?;
                } else {
                    self.prefill_indexer(pb, li, xf, f0, nf, tn, p0, new_lat, lat_lin, &lat_pos, aw)?;
                }
                if self.prof.is_some() {
                    self.g.sync()?;
                    *self.prof.as_mut().unwrap().entry("prefill . indexer").or_default() += tq.elapsed().as_secs_f64();
                }
            }
            if new_lat > 0 {
                self.fill_lat_pos(pb, new_lat, lat_lin, &lat_pos)?;
                self.rope_rows(pb.lat.ptr, 1, hd, true, pb.ns.ptr, new_lat, false)?;
                self.comp_append(li, pb.lat.ptr, new_lat)?;
            }
            kcomp = c.idx_topk;
        }
        if nf == 0 {
            return Ok(());
        }
        let l = &self.layers[li];
        let comp_ptr = if kcomp > 0 { self.layers[self.comp_src].comp_cache.as_ref().unwrap().ptr } else { 0 };
        let cidx = rowf(pb.compidx.ptr, c.idx_topk);
        if self.prof.is_some() {
            self.g.sync()?;
        }
        let tq = std::time::Instant::now();
        if nf > 8 {
            // many queries: tensor-core kernel (5x the CUDA-core one at 4K tokens, same results to a bf16 step)
            if q_bf16 {
                pb.attn_tc.launch_bf16q(&self.g, pb.q.ptr, pb.wins.ptr, rowf(pb.winidx.ptr, w), w, comp_ptr, cidx, kcomp, l.sinks.ptr, pb.o.ptr, nf, nh, hd)?;
            } else {
                pb.attn_tc.launch(&self.g, pb.q.ptr, pb.wins.ptr, rowf(pb.winidx.ptr, w), w, comp_ptr, cidx, kcomp, l.sinks.ptr, pb.o.ptr, nf, nh, hd)?;
            }
        } else {
            self.sparse_attn_small(nf, pb.q.ptr, pb.wins.ptr, rowf(pb.winidx.ptr, w), w, comp_ptr, cidx, kcomp, l.sinks.ptr, pb.o.ptr)?;
        }
        if self.prof.is_some() {
            self.g.sync()?;
            *self.prof.as_mut().unwrap().entry("prefill . sparse_attn kernel").or_default() += tq.elapsed().as_secs_f64();
        }
        let gsz = nh * hd / c.o_groups;
        let fuse_oa_fp8 = pf_attn_fuse() && pf_t16_fuse() && l.o_a.m1.as_ref().is_some_and(|m1| m1.k == gsz && gsz % 128 == 0);
        self.rope_rows(pb.o.ptr, nh, hd, compressed, posf, nf, true)?;
        if !fuse_oa_fp8 {
            self.fake_fp8(pb.o.ptr, nf * nh * hd)?;
        }
        // grouped output projection: group gi takes o[:, gi*gsz..] -> r[:, gi*olora..]; done as per-group GEMMs
        for gi in 0..c.o_groups {
            let (xin, yout) = (pb.o.ptr + (gi * gsz * 4) as u64, pb.r.ptr + (gi * c.o_lora * 4) as u64);
            if dense_i8(&l.o_a, I8_OSH) {
                let pack = if fuse_oa_fp8 { "pack_t16_pre_fp8_i8" } else { "pack_t16_pre_i8" };
                self.gemm_m1_i8(pb, &l.o_a, gi, aw.map(|a| a.o_a[gi]), pack, xin, nh * hd, DenseOut::F32 { y: yout, ldy: c.o_groups * c.o_lora }, nf)?;
            } else if fuse_oa_fp8 {
                let m1 = l.o_a.m1.as_ref().unwrap();
                if let Some(wc) = aw {
                    self.gemm_w16_m1_pack(pb, &l.o_a, m1, gi, wc.o_a[gi], xin, nh * hd, yout, c.o_groups * c.o_lora, nf, "pack_t16_pre_fp8")?;
                } else {
                    self.gemm_m1_pack(pb, &l.o_a, m1, gi, xin, nh * hd, yout, c.o_groups * c.o_lora, nf, "pack_t16_pre_fp8")?;
                }
            } else if let Some(wc) = aw {
                self.gemm_w16(pb, &l.o_a, gi, wc.o_a[gi], xin, nh * hd, yout, c.o_groups * c.o_lora, nf)?;
            } else {
                // gather the group's columns: o is [n][nh*hd]; GEMM with ld = nh*hd needs a strided input -> copy via to_f16 per row block
                self.gemm_group(pb, &l.o_a, gi * c.o_lora, c.o_lora, gsz, xin, nh * hd, yout, c.o_groups * c.o_lora, nf)?;
            }
        }
        let fuse_ob_bf16 = pf_attn_fuse() && pf_t16_fuse() && l.o_b.m1.as_ref().is_some_and(|m1| m1.k % 128 == 0);
        if dense_i8(&l.o_b, I8_QOB) {
            self.gemm_m1_i8(pb, &l.o_b, 0, aw.map(|a| a.o_b), "pack_t16_pre_bf16_i8", pb.r.ptr, l.o_b.cols, DenseOut::F32 { y: rowf(pb.a.ptr, d), ldy: l.o_b.rows }, nf)
        } else if fuse_ob_bf16 {
            let m1 = l.o_b.m1.as_ref().unwrap();
            if let Some(wc) = aw {
                self.gemm_w16_m1_pack(pb, &l.o_b, m1, 0, wc.o_b, pb.r.ptr, l.o_b.cols, rowf(pb.a.ptr, d), l.o_b.rows, nf, "pack_t16_pre_bf16")
            } else {
                self.gemm_m1_pack(pb, &l.o_b, m1, 0, pb.r.ptr, l.o_b.cols, rowf(pb.a.ptr, d), l.o_b.rows, nf, "pack_t16_pre_bf16")
            }
        } else {
            let nr = nf * c.o_groups * c.o_lora;
            self.g.launch(self.k["round_bf16"], ((nr as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(pb.r.ptr), Arg::I(nr as i32)])?;
            if let Some(wc) = aw {
                self.gemm_w16(pb, &l.o_b, 0, wc.o_b, pb.r.ptr, l.o_b.cols, rowf(pb.a.ptr, d), l.o_b.rows, nf)
            } else {
                self.gemm8(pb, I8_OB, &l.o_b, 0, l.o_b.rows, l.o_b.cols, pb.r.ptr, l.o_b.cols, rowf(pb.a.ptr, d), l.o_b.rows, nf)
            }
        }
    }

    /// rows r0..r0 + rows of a dense matrix that is not EXL3, as f16 [rows][cols] at `out`
    fn dequant_rows_f16(&self, w: &DMat, r0: usize, rows: usize, out: u64) -> Result<()> {
        if let Some((hi, sc, d)) = w.q6.as_ref() {
            let kk = w.cols;
            return self.g.launch(self.k["dequant_q6p_f16"], ((kk as u32).div_ceil(256), rows as u32, 1), 256, 0, &[Arg::P(w.buf.ptr + (r0 * kk / 2) as u64), Arg::P(hi.ptr + (r0 * kk / 4) as u64), Arg::P(sc.ptr + (r0 * kk / 16) as u64), Arg::P(d.ptr + (r0 * kk / 256 * 2) as u64), Arg::P(out), Arg::I(rows as i32), Arg::I(kk as i32)]);
        }
        let (wp, sp, id) = w.ptrs(r0);
        self.dequant16(id, wp, sp, out, rows, w.cols)
    }

    /// q6-plane weights: rows [r0, r0 + rows) dequantized to f16, x packed from stride ldx, y with stride ldy
    #[allow(clippy::too_many_arguments)]
    fn gemm_q6(&self, pb: &PrefillBufs, w: &DMat, r0: usize, rows: usize, k: usize, x: u64, ldx: usize, y: u64, ldy: usize, n: usize) -> Result<()> {
        self.g.launch(self.k["pack_f16"], ((k as u32).div_ceil(256), n as u32, 1), 256, 0, &[Arg::P(x), Arg::I(ldx as i32), Arg::P(pb.act16.ptr), Arg::I(k as i32)])?;
        self.dequant_rows_f16(w, r0, rows, pb.w16.ptr)?;
        self.gemm_pf_f16(pb, ds_pf_fp16_acc() >= 2, pb.tmp.ptr, pb.act16.ptr, pb.w16.ptr, y, n, k, rows, ldy)
    }

    /// y[n][ldy] (cols y0..) = x[n][ldx] (cols x0..x0+k) . W[r0..r0+rows]^T  (strided operands for the grouped wo_a)
    #[allow(clippy::too_many_arguments)]
    fn gemm_group(&self, pb: &PrefillBufs, w: &DMat, r0: usize, rows: usize, k: usize, x: u64, ldx: usize, y: u64, ldy: usize, n: usize) -> Result<()> {
        if let Some(m1) = &w.m1 {
            anyhow::ensure!(r0 % m1.n == 0 && rows == m1.n && k == m1.k, "EXL3 dense: rows {r0}+{rows} x {k} of a {} x {} batch", m1.k, m1.n);
            return self.gemm_m1(pb, w, m1, r0 / m1.n, x, ldx, y, ldy, n);
        }
        if w.q6.is_some() {
            return self.gemm_q6(pb, w, r0, rows, k, x, ldx, y, ldy, n);
        }
        // pack x columns into act16 [n][k]
        self.g.launch(self.k["pack_f16"], ((k as u32).div_ceil(256), n as u32, 1), 256, 0, &[Arg::P(x), Arg::I(ldx as i32), Arg::P(pb.act16.ptr), Arg::I(k as i32)])?;
        self.dequant_rows_f16(w, r0, rows, pb.w16.ptr)?;
        self.gemm_pf_f16(pb, ds_pf_fp16_acc() >= 2, pb.tmp.ptr, pb.act16.ptr, pb.w16.ptr, y, n, k, rows, ldy)
    }

    /// Write `new_lat` latent RoPE positions into `pb.ns`: GPU `fill_linear_i32` when `LUMA_PF_IDX_CLEAN` is on,
    /// else `htod_sync(lat_pos)`.
    fn fill_lat_pos(&self, pb: &PrefillBufs, new_lat: usize, lat_lin: (i32, i32), lat_pos: &[i32]) -> Result<()> {
        if pf_idx_clean() {
            self.g.launch(self.k["fill_linear_i32"], ((new_lat as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(pb.ns.ptr), Arg::I(lat_lin.0), Arg::I(lat_lin.1), Arg::I(new_lat as i32)])
        } else {
            self.g.htod_sync(pb.ns.ptr, lat_pos)
        }
    }

    /// The index keys of this chunk's latents (the key-owning layers).
    fn prefill_index_keys(&mut self, pb: &PrefillBufs, li: usize, new_lat: usize, lat_lin: (i32, i32), lat_pos: &[i32], aw: Option<&AttnW16>) -> Result<()> {
        let c = &self.m.cfg;
        let id = c.idx_dim;
        if c.kv_sources.contains(&li) {
            if new_lat > 0 {
                let l = &self.layers[li];
                // keys from the pre-RoPE latents
                let ik = l.idx_k.as_ref().unwrap();
                if let Some(wc) = aw {
                    self.gemm_w16(pb, ik, 0, wc.idx_k, pb.lat.ptr, ik.cols, pb.ckv.ptr, ik.rows, new_lat)?;
                } else {
                    self.gemm(pb, ik, pb.lat.ptr, pb.ckv.ptr, new_lat)?;
                }
                self.rms_rows(pb.ckv.ptr, l.idx_k_norm.as_ref().unwrap(), pb.ckv.ptr, id, new_lat, false)?;
                self.fill_lat_pos(pb, new_lat, lat_lin, lat_pos)?;
                self.rope_rows(pb.ckv.ptr, 1, id, true, pb.ns.ptr, new_lat, false)?;
                self.fake_fp4(pb.ckv.ptr, new_lat * id, 32, false)?;
                self.idx_keys_append(li, pb.ckv.ptr, new_lat)?;
            }
            self.idxk_src = li;
        }
        Ok(())
    }

    /// `x`: the attention's input rows r0..r0 + n, the queries (`new_lat`: the latents of the whole pass, which may start earlier)
    #[allow(clippy::too_many_arguments)]
    fn prefill_indexer(&mut self, pb: &PrefillBufs, li: usize, x: u64, r0: usize, n: usize, tn: usize, p0: usize, new_lat: usize, lat_lin: (i32, i32), lat_pos: &[i32], aw: Option<&AttnW16>) -> Result<()> {
        let m = self.m;
        let c = &m.cfg;
        let ratio = m.layers[li].ratio;
        let (id, nhh) = (c.idx_dim, c.idx_heads);
        self.prefill_index_keys(pb, li, new_lat, lat_lin, lat_pos, aw)?;
        let l = &self.layers[li];
        let iqb = l.idx_q_b.as_ref().unwrap();
        if let Some(wc) = aw {
            self.gemm_w16(pb, iqb, 0, wc.idx_q_b, pb.qr.ptr, iqb.cols, pb.iq.ptr, iqb.rows, n)?;
        } else {
            self.gemm(pb, iqb, pb.qr.ptr, pb.iq.ptr, n)?;
        }
        self.rope_rows(pb.iq.ptr, nhh, id, true, pb.pos.ptr + (r0 * 4) as u64, n, false)?;
        self.fake_fp4(pb.iq.ptr, n * nhh * id, 32, false)?;
        self.idx_codes_q(pb.iq.ptr, n, pb.iq_codes.0.ptr, pb.iq_codes.1.ptr)?;
        // LUMA_PF_IDX_FP4: before the candidate layer (every key scored for every query: nearly all of the indexer's time) the
        // queries packed as FP4 over their f32 values, 64 bytes a head, then a word of scales a head
        let fp4 = self.idx_fp4.filter(|_| li < c.cand_layer);
        let (q4, qs) = (pb.iq.ptr, pb.iq.ptr + (n * nhh * id / 2) as u64);
        if let Some((pack, _)) = fp4 {
            let q = n * nhh;
            self.g.launch(pack, ((q as u32).div_ceil(16), 1, 1), 256, 0, &[Arg::P(pb.iq_codes.0.ptr), Arg::P(pb.iq_codes.1.ptr), Arg::P(q4), Arg::P(qs), Arg::I(q as i32)])?;
        }
        let l = &self.layers[li];
        let ip = l.idx_proj.as_ref().unwrap();
        if let Some(wc) = aw {
            self.gemm_w16(pb, ip, 0, wc.idx_proj, x, ip.cols, pb.iw.ptr, ip.rows, n)?;
        } else {
            self.gemm(pb, ip, x, pb.iw.ptr, n)?;
        }
        let wscale = (id as f32).powf(-0.5) * (nhh as f32).powf(-0.5);
        self.g.launch(self.k["scale_bf16"], (((n * nhh) as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(pb.iw.ptr), Arg::I((n * nhh) as i32), Arg::F(wscale)])?;
        let nbmax = pb.nbmax;
        let cone = (c.n_layers - 1 - c.cand_layer) * c.window; // decoder queries whose candidate masks layer 20 keeps
        let keep0 = tn.saturating_sub(cone); // chunk row of keep_tail row 0 (tn = chunk length; this pass may end earlier)
        let tail_start = if li == c.cand_layer { keep0 } else { usize::MAX };
        let clean = pf_idx_clean();
        for s0 in (0..n).step_by(pb.qrows) {
            let rows = pb.qrows.min(n - s0);
            let base = p0 + r0 + s0 + 1;
            let n_max = (base + rows - 1) / ratio;
            if n_max == 0 {
                // nothing visible yet: no compressed rows for these queries
                let dst = pb.compidx.ptr + ((r0 + s0) * c.idx_topk * 4) as u64;
                if clean {
                    self.g.memset_u32(dst, u32::MAX, rows * c.idx_topk)?;
                } else {
                    let neg = vec![-1i32; rows * c.idx_topk];
                    self.g.htod_sync(dst, &neg)?;
                }
                continue;
            }
            if clean {
                self.g.launch(self.k["fill_div_i32"], ((rows as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(pb.ns.ptr), Arg::I(base as i32), Arg::I(ratio as i32), Arg::I(rows as i32)])?;
            } else {
                let ns: Vec<i32> = (0..rows).map(|t| ((base + t) / ratio) as i32).collect();
                self.g.htod_sync(pb.ns.ptr, &ns)?;
            }
            let (qc, qu) = (pb.iq_codes.0.ptr + (s0 * nhh * id) as u64, pb.iq_codes.1.ptr + (s0 * nhh * id / 32 * 4) as u64);
            let iw = pb.iw.ptr + (s0 * nhh * 4) as u64;
            let rr = crate::topk::Rows { scores: pb.score.ptr, lds: n_max, rows, ns: pb.ns.ptr, n_max };
            let out = pb.compidx.ptr + ((r0 + s0) * c.idx_topk * 4) as u64;
            if li == c.cand_layer {
                let nb_cur = n_max.div_ceil(c.cand_block);
                let fused_bmax = clean && c.cand_block == 8 && pb.topk_scratch.bytes >= crate::topk::TopK::blocks_from_bmax_scratch(n_max, c.cand_block, c.cand_blocks, rows);
                if fused_bmax {
                    self.idx_score_i8_bmax(qc, qu, self.idxk_src, iw, pb.score.ptr, pb.topk_scratch.ptr, pb.ns.ptr, n_max, rows, nb_cur)?;
                    self.topk.blocks_from_bmax(&self.g, &rr, c.cand_block, c.cand_blocks, pb.keep.ptr, nbmax, pb.topk_scratch.ptr)?;
                } else {
                    self.idx_score_i8(qc, qu, self.idxk_src, iw, pb.score.ptr, pb.ns.ptr, n_max, rows)?;
                    self.topk.blocks(&self.g, &rr, c.cand_block, c.cand_blocks, pb.keep.ptr, nbmax, pb.topk_scratch.ptr)?;
                }
                self.topk.topk(&self.g, &rr, c.idx_topk, 0, nbmax, c.cand_block, out, c.idx_topk, pb.topk_scratch.ptr)?;
                // keep the candidate masks of the decoder tail's queries for layers 24..36
                if clean {
                    let t0 = tail_start.saturating_sub(r0 + s0);
                    if t0 < rows {
                        self.g.dtod(pb.keep_tail.ptr + ((r0 + s0 + t0 - tail_start) * nbmax) as u64, pb.keep.ptr + (t0 * nbmax) as u64, (rows - t0) * nbmax)?;
                    }
                } else {
                    for t in 0..rows {
                        let q = r0 + s0 + t; // chunk row
                        if q >= tail_start {
                            self.g.dtod(pb.keep_tail.ptr + ((q - tail_start) * nbmax) as u64, pb.keep.ptr + (t * nbmax) as u64, nbmax)?;
                        }
                    }
                }
            } else if li > c.cand_layer {
                // decoder index layers: queries are the tail rows, masks saved by layer 20
                let mask = pb.keep_tail.ptr + ((r0 + s0 - keep0) * nbmax) as u64;
                if clean && c.cand_block == 8 && ratio == m.layers[c.cand_layer].ratio {
                    self.idx_score_i8_mask(qc, qu, self.idxk_src, iw, pb.score.ptr, pb.ns.ptr, n_max, rows, mask, nbmax)?;
                } else {
                    self.idx_score_i8(qc, qu, self.idxk_src, iw, pb.score.ptr, pb.ns.ptr, n_max, rows)?;
                }
                self.topk.topk(&self.g, &rr, c.idx_topk, mask, nbmax, c.cand_block, out, c.idx_topk, pb.topk_scratch.ptr)?;
            } else {
                if let Some((_, score)) = fp4 {
                    const QN: usize = 16; // queries a block scores over the keys it staged
                    let (kc, ku) = self.layers[self.idxk_src].idx_codes.as_ref().unwrap();
                    let (q4, qs) = (q4 + (s0 * nhh * id / 2) as u64, qs + (s0 * nhh * 4) as u64);
                    self.g.launch(
                        score,
                        ((n_max as u32).div_ceil(64), rows.div_ceil(QN) as u32, 1),
                        256,
                        0,
                        &[Arg::P(q4), Arg::P(qs), Arg::P(kc.ptr), Arg::P(ku.ptr), Arg::P(iw), Arg::P(pb.score.ptr), Arg::P(pb.ns.ptr), Arg::I(n_max as i32), Arg::I(rows as i32), Arg::I(QN as i32)],
                    )?;
                } else {
                    self.idx_score_i8(qc, qu, self.idxk_src, iw, pb.score.ptr, pb.ns.ptr, n_max, rows)?;
                }
                self.topk.topk(&self.g, &rr, c.idx_topk, 0, nbmax, c.cand_block, out, c.idx_topk, pb.topk_scratch.ptr)?;
            }
        }
        Ok(())
    }

    /// LUMA_PREFILL_PIN: PinStage (once): the GGUF shards opened for pread, slots sized for the largest
    /// file-tier expert's three aligned file ranges, as many as LUMA_PREFILL_PIN_MB (default 512) holds, at least 8.
    /// None for a model not read from GGUF shards.
    fn pin_alloc(&mut self) -> Result<()> {
        if !self.has_file_experts() {
            return Ok(());
        }
        use std::os::unix::fs::OpenOptionsExt;
        let crate::model::Source::Gguf(g) = &self.m.src else { return Ok(()) };
        let bases: Vec<(usize, usize)> = g.maps.iter().map(|m| (m.as_ptr() as usize, m.len())).collect();
        let mut slot = 0;
        for (li, l) in self.m.layers.iter().enumerate() {
            for (e, x) in l.experts.iter().enumerate() {
                if self.arena.and_then(|a| a.get(li, e)).is_none() {
                    let s: usize = [x.gate.bytes(), x.up.bytes(), x.down.bytes()].iter().map(|b| file_range(&bases, b)).map(|(_, a0, a1, _)| a1 - a0).sum();
                    slot = slot.max(s);
                }
            }
        }
        if slot == 0 {
            return Ok(());
        }
        let mb = std::env::var("LUMA_PREFILL_PIN_MB").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(512);
        let n = (mb << 20).div_euclid(slot).max(8);
        // LUMA_PREFILL_PIN_IO: by default O_DIRECT reads, which bypass the page cache: ~6.6 GB/s from the
        // NVMe against ~3.3 through it, and they leave the page cache to decode's own file-tier experts. In an agent
        // session through the server (10 turns of ~750 new tokens and ~71 generated)
        // turns 2-10 prefilled in 12.30 / 12.49 s against 13.71 / 13.81 s copying from the mapping, and decoded at
        // 34.29 / 33.35 against 32.91 tok/s. (A first prompt after load decodes slower after it, ~1K: 37.6 against 39.1
        // tok/s, because then the page cache is empty and nothing the prompt read lands in it.) `mapping`: the threads
        // copy from the mapping after MADV_WILLNEED readahead, through the page cache.
        let mapping = std::env::var("LUMA_PREFILL_PIN_IO").is_ok_and(|v| v == "mapping");
        let files = if mapping {
            None
        } else {
            Some(g.paths.iter().map(|p| std::fs::OpenOptions::new().read(true).custom_flags(libc::O_DIRECT).open(p)).collect::<std::io::Result<Vec<_>>>()?)
        };
        let buf = crate::gpu::HostBuf::new(n * slot)?;
        let ev = (0..n).map(|_| self.g.event()).collect::<Result<_>>()?;
        eprintln!("prefill pinned staging: {n} slots of {:.1} MB, {}", slot as f64 / 1e6, if mapping { "copies from the mapping" } else { "O_DIRECT reads" });
        self.pin = Some(PinStage { buf, slot, ev, files, bases });
        Ok(())
    }

    /// LUMA_PF_PRESTAGE_SLAB (default on) / LUMA_PREFILL_PRESTAGE=1: before layer `li`'s attention, copy hottest
    /// non-resident arena experts into the unused `pb_slab` tail (and `pb.h` tail when `tn < pb.tmax`) on `pre_stream`
    /// so the PCIe H2D Copy Engine works during attention instead of idling until routing. Bit-exact (Class E):
    /// prefill_moe runs the exact same experts in the exact same order, reading pre-staged ones straight from VRAM.
    /// A pass with a guess (LUMA_PF_PRESTAGE_AHEAD) takes the experts `route_ahead` guessed, those of the most rows first (as prefill_moe's
    /// split gives them to GPU0), into the staging buffers too: the ring then has `o` alone.
    fn prestage(&mut self, pb: &PrefillBufs, li: usize, tn: usize, n_active: usize, p0: usize, tail_done_ev: Option<crate::gpu::Event>) -> Result<()> {
        self.pre_plan.clear();
        (self.pre_estage, self.pre_guess) = (false, false);
        let (Some(s), Some(arena)) = (self.pre_stream.as_ref(), self.arena) else { return Ok(()) };
        if self.skip_experts || pb.ev_pre.is_empty() {
            return Ok(());
        }
        let c = &self.m.cfg;
        let slab_mode = pf_prestage_slab();
        if !slab_mode && (tn >= pb.tmax || self.g1p.is_some()) {
            return Ok(());
        }
        let counts = self.ahead_counts(li, n_active)?;
        self.pre_guess = counts.is_some();
        if slab_mode && n_active < 1024 && counts.is_none() {
            return Ok(());
        }
        // Build up to two free VRAM regions: (1) unused pb_slab tail (when not in LUMA_LEND_KEEP sub-carve),
        // (2) unused pb.h tail (when tn < pb.tmax).
        let mut regions: Vec<(u64, usize)> = Vec::with_capacity(2);
        if slab_mode
            && self.lend.as_ref().is_none_or(|l| l.kept.is_none())
            && let Some(sl) = self.pb_slab.as_ref()
            && pb.slab_end > sl.ptr
            && pb.slab_end < sl.ptr + sl.bytes as u64
        {
            let base = pb.slab_end.next_multiple_of(256);
            let lim = sl.ptr + sl.bytes as u64;
            if lim > base + (16 << 20) {
                regions.push((base, (lim - base) as usize));
            }
        }
        let h_used = tn * c.hc * c.dim * self.h_elem();
        if h_used < pb.h.bytes {
            let base = (pb.h.ptr + h_used as u64).next_multiple_of(256);
            let end = pb.h.ptr + pb.h.bytes as u64;
            if end > base + (16 << 20) {
                regions.push((base, (end - base) as usize));
            }
        }
        let size = |x: &[&[u8]; 3]| x.iter().map(|b| b.len()).sum::<usize>().next_multiple_of(256);
        if counts.is_some() && regions.iter().map(|r| r.1).sum::<usize>() < 2 * ahead_bytes(n_active) {
            let most = (0..c.n_experts).filter_map(|e| arena.get(li, e)).map(|x| size(&x)).max().unwrap_or(0);
            if pb.o.bytes >= 4 * most {
                let [a, b] = pb.estage.each_ref().map(|b| (b.ptr, b.ptr + b.bytes as u64));
                if a.1.next_multiple_of(512) == b.0 {
                    regions.push((a.0, (b.1 - a.0) as usize)); // carved side by side
                } else {
                    regions.extend([a, b].map(|r| (r.0, (r.1 - r.0) as usize)));
                }
                self.pre_estage = true;
            }
        }
        if regions.is_empty() {
            return Ok(());
        }
        // Cap pre-staged bytes to the layer's idle H2D window during attention (chunk 0 has no compressed KV yet so
        // attention is ~2.5x shorter than later chunks). Override via LUMA_PF_PRESTAGE_MAX_MB.
        let env_cap = std::env::var("LUMA_PF_PRESTAGE_MAX_MB").ok().and_then(|v| v.parse::<usize>().ok()).map(|mb| mb << 20);
        let budget = env_cap.unwrap_or_else(|| {
            if counts.is_some() {
                ahead_bytes(n_active)
            } else if slab_mode {
                let bpt = if p0 == 0 { 16_000 } else { 42_000 };
                n_active.saturating_mul(bpt)
            } else {
                usize::MAX
            }
        });
        let mut rem_budget = budget;
        // Order candidates: by guessed rows, else hottest-first from pre_order[li] (non-GPU0/non-GPU1 arena experts), else by
        // expert index
        let order: Vec<usize> = match (counts, self.pre_order.get(li)) {
            (Some(n), _) => {
                let mut v: Vec<usize> = (0..c.n_experts).filter(|&e| n[e] >= AHEAD_ROWS).collect();
                v.sort_by_key(|&e| std::cmp::Reverse(n[e]));
                v
            }
            (None, Some(v)) if slab_mode && !v.is_empty() => v.clone(),
            _ => (0..c.n_experts).collect(),
        };
        let cand: Vec<(usize, [&[u8]; 3])> = order
            .into_iter()
            .filter(|&e| {
                !self.g1_pick.contains(&e)
                    && self.exp0.as_ref().and_then(|s0| s0.slot_ptrs_live(li, e)).is_none()
                    && !self.exp1.as_ref().is_some_and(|s1| s1.has_live(li, e))
            })
            .filter_map(|e| Some((e, arena.get(li, e)?)))
            .collect();
        if cand.is_empty() {
            return Ok(());
        }
        let mut reg_i = 0usize;
        let mut cur = regions[0].0;
        let mut cur_end = regions[0].0 + regions[0].1 as u64;
        let mut queued_any = false;
        let max_k = pb.ev_pre.len();
        for (e, [g, u, dn]) in cand {
            if self.pre_plan.len() >= max_k {
                break;
            }
            let sz = size(&[g, u, dn]);
            if sz == 0 || sz > rem_budget {
                break;
            }
            while cur + sz as u64 > cur_end {
                reg_i += 1;
                if reg_i >= regions.len() {
                    return Ok(());
                }
                cur = regions[reg_i].0;
                cur_end = regions[reg_i].0 + regions[reg_i].1 as u64;
            }
            if !queued_any {
                self.g.wait_bg(pb.ev_pre_free, s)?;
                if let Some(ev) = tail_done_ev {
                    self.g.wait_bg(ev, s)?;
                }
                queued_any = true;
            }
            let j = self.pre_plan.len();
            self.g.htod_bg(s, cur, g)?;
            self.g.htod_bg(s, cur + g.len() as u64, u)?;
            self.g.htod_bg(s, cur + (g.len() + u.len()) as u64, dn)?;
            self.g.record_bg(pb.ev_pre[j], s)?;
            self.pre_plan.push((e, cur, j));
            cur += sz as u64;
            rem_budget = rem_budget.saturating_sub(sz);
        }
        Ok(())
    }

    /// `untrimmed`: the layer's row count before layer 20's cone trim, which decides the hybrid (as it did untrimmed)
    /// `shipped_g1`: x is on its way to GPU1; `routed`: the router has run (LUMA_PF_G1_EARLY), the picks of all but the last
    /// batch of so many rows are on their way to the host; `next`: the rows the next layer will route
    #[allow(clippy::too_many_arguments)]
    fn prefill_moe(&mut self, pb: &PrefillBufs, li: usize, r0: usize, n: usize, untrimmed: usize, hybrid: Option<&mut Hybrid>, shipped_g1: bool, routed: Option<usize>, tail_from: Option<usize>, next: usize) -> Result<MoeTail> {
        let m = self.m;
        let c = &m.cfg;
        let (d, inter) = (c.dim, c.inter);
        let (x, xe) = (pb.x_row(r0, d), if pb.narrow { 2 } else { 4 });
        if pin_on() && self.pin.is_none() {
            self.pin_alloc()?;
        }
        // the next layer's picks are guessed too
        let ahead = if self.pre_stream.is_some() && route_early() && routed.is_none() && n <= pf_prestage_ahead() { next } else { 0 };
        if route_early() && routed.is_none() {
            self.route_host_for(pb, (n + if ahead > 0 { n.min(pb.sub) } else { 0 }) * c.top_k)?;
        }
        let t_moe = std::time::Instant::now();
        let l = &self.layers[li];
        let a = pb.a.ptr + (r0 * d * 4) as u64; // the layer's ffn output accumulates here (attention's `a` is consumed)
        let sub = pb.sub;
        let (sel_buf, wts_buf) = (pb.sel.ptr, pb.wts.ptr); // [n][k] each
        let sd = &l.sh_down;
        if sd.act_fp8 {
            // FP8 checkpoint: the down input is fake-quantized to FP8 first (bf16 h -> f32 -> fp8 -> f16)
            bail!("prefill with the FP8 checkpoint's shared expert is not wired (use a GGUF export)");
        }
        // the hybrid's x on the host. LUMA_HYBRID_ROWS=0: every row, copied on the side stream beside the router passes.
        // Default (`compact`): after the routing, only the rows the CPU's experts read, gathered into the score scratch
        // (free from the router to the next layer's attention) and copied while the GPU runs the shared expert; the CPU
        // then works on those rows alone, in order (below)
        let hyb_ok = self.arena.is_some() && hybrid.as_deref().is_some_and(|h| untrimmed <= h.max_n);
        let compact = hyb_ok && hybrid.as_deref().is_some_and(|h| h.compact) && pb.score.bytes >= d * 4;
        let hx = hyb_ok && !compact;
        anyhow::ensure!(!hx || (!pb.narrow && hybrid.as_deref().is_some_and(|h| n <= h.cap)), "prefill: LUMA_HYBRID_ROWS=0 holds every row of the pass on the host");
        if hx {
            let xh = unsafe { std::slice::from_raw_parts_mut(hybrid.as_deref().unwrap().x.host_ptr() as *mut f32, n * d) };
            self.g.record(pb.ev_moe, false)?;
            self.g.wait(pb.ev_moe, true)?;
            self.g.dtoh_side(xh, x)?;
            self.g.record(pb.ev_moe, true)?;
        }
        // the router (exact f32) and the shared expert, pb.sub rows per pass. LUMA_ROUTE_EARLY: every router pass, the
        // routing's copy into pinned host memory, then the shared expert's passes, so that the host plans the routed
        // experts below while the GPU runs the shared expert. The same kernels on the same inputs (the router reads x
        // and writes sel / wts, the shared expert reads x and writes a; the scratch they share is used in stream order).
        let early = route_early();
        let sh_msz = (inter * d * 2).div_ceil(256) * 256;
        let sh_cached = pf_once_dq() && early && n > sub && 3 * sh_msz <= pb.w16.bytes;
        let shared_pass = |s: &Self, s0: usize, ns: usize, cached: bool| -> Result<()> {
            let (mut xs, as_) = (x + (s0 * d * xe) as u64, a + (s0 * d * 4) as u64);
            if let Some(xp) = pb.xp.as_ref() {
                let nv = ns * d;
                s.g.launch(s.k["qwp_bf16_f32"], ((nv as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(xs), Arg::P(xp.ptr), Arg::P(nv as u64)])?;
                xs = xp.ptr;
            }
            if dense_i8(&l.sh_gate, I8_OSH) && dense_i8(&l.sh_up, I8_OSH) && dense_i8(sd, I8_OSH) {
                let w = |i: usize| cached.then_some(pb.w16.ptr + (i * sh_msz) as u64);
                s.gemm_m1_i8(pb, &l.sh_gate, 0, w(0), "pack_t16_pre_i8", xs, d, DenseOut::F32 { y: pb.gg.ptr, ldy: inter }, ns)?;
                s.gemm_m1_i8(pb, &l.sh_up, 0, w(1), "pack_t16_pre_i8", xs, d, DenseOut::F32 { y: pb.gu.ptr, ldy: inter }, ns)?;
                s.g.launch(s.k["swiglu_rows_f16"], ((inter as u32).div_ceil(256), ns as u32, 1), 256, 0, &[Arg::P(pb.gg.ptr), Arg::P(pb.gu.ptr), Arg::P(0), Arg::P(pb.h16.ptr), Arg::I(inter as i32), Arg::F(c.swiglu_limit)])?;
                return s.gemm_m1_i8(pb, sd, 0, w(2), "pack_h_t16_pre_i8", pb.h16.ptr, inter, DenseOut::F32 { y: as_, ldy: d }, ns);
            }
            if cached {
                let (wg, wu, wd) = (pb.w16.ptr, pb.w16.ptr + sh_msz as u64, pb.w16.ptr + (2 * sh_msz) as u64);
                s.gemm_w16(pb, &l.sh_gate, 0, wg, xs, d, pb.gg.ptr, inter, ns)?;
                s.gemm_w16(pb, &l.sh_up, 0, wu, xs, d, pb.gu.ptr, inter, ns)?;
                s.g.launch(s.k["swiglu_rows_f16"], ((inter as u32).div_ceil(256), ns as u32, 1), 256, 0, &[Arg::P(pb.gg.ptr), Arg::P(pb.gu.ptr), Arg::P(0), Arg::P(pb.h16.ptr), Arg::I(inter as i32), Arg::F(c.swiglu_limit)])?;
                if let Some(m1) = &sd.m1 {
                    let (k, nn) = (m1.k, m1.n);
                    let base = sd.buf.ptr;
                    let tb = crate::t16::trellis_bytes(m1.k2, k, nn) as u64;
                    let wgrid = |cols: usize| (((cols / 128 * ns) as u32).div_ceil(4), 1, 1);
                    s.g.launch(s.k["t16_pre"], wgrid(k), 128, 0, &[Arg::P(pb.h16.ptr), Arg::P(pb.h16.ptr), Arg::P(base + tb), Arg::I(k as i32), Arg::I(ns as i32)])?;
                    s.gemm_pf_t16_post(pb, ds_pf_fp16_acc() >= 2, pb.h16.ptr, wd, as_, d, base + tb + 2 * k as u64, ns, k, nn, pf_t16_fuse())?;
                } else {
                    s.gemm_pf_f16(pb, ds_pf_fp16_acc() >= 2, pb.tmp.ptr, pb.h16.ptr, wd, as_, ns, inter, d, d)?;
                }
                return Ok(());
            }
            s.gemm(pb, &l.sh_gate, xs, pb.gg.ptr, ns)?;
            s.gemm(pb, &l.sh_up, xs, pb.gu.ptr, ns)?;
            s.g.launch(s.k["swiglu_rows_f16"], ((inter as u32).div_ceil(256), ns as u32, 1), 256, 0, &[Arg::P(pb.gg.ptr), Arg::P(pb.gu.ptr), Arg::P(0), Arg::P(pb.h16.ptr), Arg::I(inter as i32), Arg::F(c.swiglu_limit)])?;
            // h16 is already f16: dequant (w16 was reused by the gate / up GEMMs) + GEMM directly
            if let Some(m1) = &sd.m1 {
                s.gemm_m1_f16(pb, sd, m1, 0, pb.h16.ptr, as_, d, ns)?;
            } else {
                if let Some((hi, sc, dd)) = sd.q6.as_ref() {
                    let kk = sd.cols;
                    s.g.launch(s.k["dequant_q6p_f16"], ((kk as u32).div_ceil(256), sd.rows as u32, 1), 256, 0, &[Arg::P(sd.buf.ptr), Arg::P(hi.ptr), Arg::P(sc.ptr), Arg::P(dd.ptr), Arg::P(pb.w16.ptr), Arg::I(sd.rows as i32), Arg::I(kk as i32)])?;
                } else {
                    let (sdw, sds, sdid) = sd.ptrs(0);
                    s.dequant16(sdid, sdw, sds, pb.w16.ptr, sd.rows, sd.cols)?;
                }
                s.gemm_pf_f16(pb, ds_pf_fp16_acc() >= 2, pb.tmp.ptr, pb.h16.ptr, pb.w16.ptr, as_, ns, inter, d, d)?;
            }
            Ok(())
        };
        let k = n * c.top_k;
        let g1_rows = if self.g1p.is_some() { self.g1_batch(n) } else { 0 };
        // the buffers stay the model's (an error below cannot free them under a copy)
        let rh = if early { self.route_host.as_ref().map(|r| (r.0.host_ptr() as *mut i32, r.1.host_ptr() as *mut f32, r.2)) } else { None };
        for s0 in (0..n).step_by(sub) {
            let ns = sub.min(n - s0);
            if self.g1p.is_some() && !shipped_g1 {
                self.ship_x_gpu1(pb, x + (s0 * d * xe) as u64, n, g1_rows, s0, ns)?;
            }
            if routed.is_none() {
                self.route_rows(pb, li, r0, s0, ns)?;
            }
            if !early {
                shared_pass(self, s0, ns, false)?;
            }
        }
        // GPU1's arena experts under LUMA_PF_G1_EARLY, and the batches it has been given
        let (mut g1_early_streams, mut g1_done): (Vec<usize>, usize) = (std::mem::take(&mut self.g1_pick), 0);
        // the hybrid's full x copy on the host: once the routing is downloaded (the main stream waits for it), or with
        // LUMA_ROUTE_EARLY before the CPU's experts start (the host waits for it below: the routing's copy and the shared
        // expert do not)
        if hx && rh.is_none() {
            self.g.wait(pb.ev_moe, false)?;
        }
        let (sel, wts): (Vec<i32>, Vec<f32>) = match rh {
            Some((sp, wp, ev)) => {
                // SAFETY: pinned buffers of at least k values (above), written by these copies and read after the event;
                // the routed rows go back through them below, after this layer's last read
                let (sh, wh) = unsafe { (std::slice::from_raw_parts_mut(sp, k), std::slice::from_raw_parts_mut(wp, k)) };
                // (under `routed` the batches before the last are on their way already)
                self.route_to_host(pb, routed.map_or(0, |b| (n - 1) / b * b), n, ev)?;
                if ahead > 0 {
                    self.route_ahead(pb, li, r0, n, ahead)?;
                }
                if sh_cached {
                    let bit = if dense_i8(&l.sh_gate, I8_OSH) && dense_i8(&l.sh_up, I8_OSH) && dense_i8(sd, I8_OSH) { I8_OSH } else { 0 };
                    self.dequant_dmat(&l.sh_gate, 0, pb.w16.ptr, bit)?;
                    self.dequant_dmat(&l.sh_up, 0, pb.w16.ptr + sh_msz as u64, bit)?;
                    self.dequant_dmat(sd, 0, pb.w16.ptr + (2 * sh_msz) as u64, bit)?;
                }
                for s0 in (0..n).step_by(sub) {
                    shared_pass(self, s0, sub.min(n - s0), sh_cached)?;
                }
                // the routed experts after the hybrid's full x copy, as before (it reads the rows later layers overwrite)
                if hx {
                    self.g.wait(pb.ev_moe, false)?;
                }
                // GPU0 has the layer's attention and shared expert queued: GPU1 starts on each batch as its picks arrive
                if let Some(rows) = routed {
                    for b in 0..(n - 1) / rows {
                        self.g.event_sync(self.g1p.as_ref().unwrap().ev_route[b])?;
                        self.gpu1_rows(li, n, b, rows, sub, sh, wh, &g1_early_streams)?;
                        g1_done = b + 1;
                    }
                }
                self.g.event_sync(ev)?;
                (sh.to_vec(), wh.to_vec())
            }
            None => (self.g.download(sel_buf, k)?, self.g.download(wts_buf, k)?),
        };
        let mut tp = std::time::Instant::now();
        if let Some(p) = self.prof.as_mut() {
            *p.entry("prefill moe . router+shared").or_default() += t_moe.elapsed().as_secs_f64();
        }
        if self.skip_experts {
            // profiling only: shared expert alone
            return Ok(MoeTail { li, r0, n, g1: false, round: false, queued: false, done: 0, lead: n });
        }
        // routed experts grouped by expert
        let sched = pf_moe_sched();
        let (all_rows, all_w, spans) = if sched {
            let mut counts = vec![0usize; c.n_experts];
            for &e in &sel {
                counts[e as usize] += 1;
            }
            if let Some(r) = self.lend_recent().filter(|r| !r.is_empty()) {
                if lend_prefill_counts() {
                    for (e, &cnt) in counts.iter().enumerate() {
                        if cnt > 0 {
                            r[li * c.n_experts + e].fetch_add(cnt as u32, std::sync::atomic::Ordering::Relaxed);
                        }
                    }
                } else if let Some(tf) = tail_from {
                    for &e in &sel[tf * c.top_k..] {
                        self.lend_prompt_pick(li * c.n_experts + e as usize);
                    }
                }
            }
            if let Some(p) = std::env::var_os("LUMA_ROUTE_TRACE").filter(|v| !v.is_empty()) {
                use std::io::Write;
                let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos() as u64);
                let mut rec = Vec::with_capacity(11 + 2 * c.n_experts);
                rec.extend_from_slice(&now.to_le_bytes());
                rec.push(li as u8);
                rec.extend_from_slice(&(n.min(65535) as u16).to_le_bytes());
                for &cnt in &counts {
                    rec.extend_from_slice(&(cnt.min(65535) as u16).to_le_bytes());
                }
                if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(format!("{}.pre", p.to_string_lossy())) {
                    let _ = f.write_all(&rec);
                }
            }
            let mut offs = vec![0usize; c.n_experts];
            let mut spans = Vec::with_capacity(c.n_experts);
            let mut total = 0usize;
            for (e, &cnt) in counts.iter().enumerate() {
                offs[e] = total;
                if cnt > 0 {
                    spans.push((e, total, cnt));
                    total += cnt;
                }
            }
            let mut all_rows = vec![0i32; total];
            let mut all_w = vec![0f32; total];
            for t in 0..n {
                let base = t * c.top_k;
                for j in 0..c.top_k {
                    let e = sel[base + j] as usize;
                    let idx = offs[e];
                    offs[e] = idx + 1;
                    all_rows[idx] = t as i32;
                    all_w[idx] = wts[base + j];
                }
            }
            (all_rows, all_w, spans)
        } else {
            let mut by: Vec<Vec<(i32, f32)>> = vec![vec![]; c.n_experts];
            for t in 0..n {
                for j in 0..c.top_k {
                    by[sel[t * c.top_k + j] as usize].push((t as i32, wts[t * c.top_k + j]));
                }
            }
            // LUMA_LEND_ADAPT: this pass's tokens per expert counted for the next lent tail, unless
            // LUMA_LEND_PREFILL=0 (the tail then follows decode picks only: a prompt, tool output mostly, routes unlike the
            // text decode writes, and a long one's counts outweighed a response's decode picks for its whole length)
            if let Some(r) = self.lend_recent().filter(|r| !r.is_empty()) {
                if lend_prefill_counts() {
                    for (e, b) in by.iter().enumerate() {
                        if !b.is_empty() {
                            r[li * c.n_experts + e].fetch_add(b.len() as u32, std::sync::atomic::Ordering::Relaxed);
                        }
                    }
                } else if let Some(tf) = tail_from {
                    for &e in &sel[tf * c.top_k..] {
                        self.lend_prompt_pick(li * c.n_experts + e as usize);
                    }
                }
            }
            // LUMA_ROUTE_TRACE=<prefix>: this pass's tokens per expert appended to <prefix>.pre as
            // [u64 unix ns][u8 layer][u16 tokens][n_experts u16 counts]
            if let Some(p) = std::env::var_os("LUMA_ROUTE_TRACE").filter(|v| !v.is_empty()) {
                use std::io::Write;
                let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos() as u64);
                let mut rec = Vec::with_capacity(11 + 2 * c.n_experts);
                rec.extend_from_slice(&now.to_le_bytes());
                rec.push(li as u8);
                rec.extend_from_slice(&(n.min(65535) as u16).to_le_bytes());
                for b in &by {
                    rec.extend_from_slice(&(b.len().min(65535) as u16).to_le_bytes());
                }
                if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(format!("{}.pre", p.to_string_lossy())) {
                    let _ = f.write_all(&rec);
                }
            }
            // one upload of every expert's token rows and weights, then the per-expert kernels run without host syncs
            let mut all_rows: Vec<i32> = Vec::with_capacity(n * c.top_k);
            let mut all_w: Vec<f32> = Vec::with_capacity(n * c.top_k);
            let mut spans = vec![];
            for (e, toks) in by.iter().enumerate() {
                if !toks.is_empty() {
                    spans.push((e, all_rows.len(), toks.len()));
                    all_rows.extend(toks.iter().map(|x| x.0));
                    all_w.extend(toks.iter().map(|x| x.1));
                }
            }
            (all_rows, all_w, spans)
        };
        let ml = &m.layers[li];
        // GPU1's resident experts: run them concurrently (x was shipped during the router passes), add their sum at the end
        let g1_spans: Vec<(usize, usize, usize)> =
            spans.iter().cloned().filter(|&(e, _, _)| self.exp1.as_ref().is_some_and(|s1| s1.has_live(li, e))).collect();
        let use_g1 = (!g1_spans.is_empty() || routed.is_some()) && self.g1p.is_some();
        if let Some(gp) = self.g1p.as_ref() {
            self.g.wait(gp.ev_xout, false)?; // gx16's last copy out to GPU1 is done before the experts reuse it
        }
        // with LUMA_ROUTE_EARLY the routing's pinned buffers (read above) carry the rows and weights back in stream order:
        // no host sync, so the host goes on while the GPU still runs the shared expert (the next layer's routing copy
        // into them is ordered after these copies on the same stream)
        match rh {
            Some((sp, wp, _)) => {
                // SAFETY: the routing's buffers (k = all_rows.len() values each), done with above
                let (rs, ws) = unsafe { (std::slice::from_raw_parts_mut(sp, all_rows.len()), std::slice::from_raw_parts_mut(wp, all_w.len())) };
                rs.copy_from_slice(&all_rows);
                ws.copy_from_slice(&all_w);
                self.g.htod(pb.rows.ptr, rs)?;
                self.g.htod(pb.wrow.ptr, ws)?;
            }
            None => {
                self.g.htod_sync(pb.rows.ptr, &all_rows)?;
                self.g.htod_sync(pb.wrow.ptr, &all_w)?;
            }
        }
        if let Some(p) = self.prof.as_mut() {
            *p.entry("prefill moe . host group + gpu1 ship").or_default() += tp.elapsed().as_secs_f64();
            tp = std::time::Instant::now();
        }
        let spans: Vec<(usize, usize, usize)> = if use_g1 {
            spans.into_iter().filter(|&(e, _, _)| !self.exp1.as_ref().unwrap().has_live(li, e) && !g1_early_streams.contains(&e)).collect()
        } else {
            spans
        };
        // cold experts (on neither GPU0 nor the arena: read from the file) go last, with their file pages requested
        // now: the NVMe reads overlap the copies of the other experts instead of stalling the host in page faults
        let is_cold = |e: usize| self.exp0.as_ref().and_then(|s| s.slot_ptrs_live(li, e)).is_none() && self.arena.and_then(|a| a.get(li, e)).is_none();
        let (mut spans, cold): (Vec<_>, Vec<_>) = spans.into_iter().partition(|&(e, _, _)| !is_cold(e));
        if !cold.is_empty() {
            // LUMA_PREFILL_PIN's O_DIRECT reads start right away (readahead would read them twice)
            if self.pin.as_ref().is_none_or(|p| p.files.is_none()) {
                crate::experts::prefetch_file(cold.iter().flat_map(|&(e, _, _)| {
                    let x = &ml.experts[e];
                    [x.gate.bytes(), x.up.bytes(), x.down.bytes()]
                }));
            }
            spans.extend(cold);
        }
        // hybrid small-turn prefill (Hybrid above): the CPU's share (and optional GPU1 streamed share under LUMA_G1_STREAM=1)
        let mut cpu_part: Vec<(usize, usize, usize)> = vec![];
        let mut g1_stream_spans: Vec<(usize, usize, usize)> = vec![];
        let mut est = (0.0, 0.0);
        let can_g1_stream = g1_stream_on()
            && use_g1
            && self.arena.is_some()
            && self.g1p.as_ref().is_some_and(|gp| !gp.ev_sready.is_empty() && gp.copy_stream.is_some() && gp.g1_stage.is_some());
        if let Some(arena) = self.arena {
            let do_cpu = hybrid.as_deref().is_some_and(|h| untrimmed <= h.max_n);
            if do_cpu || can_g1_stream {
                let bytes = |e: usize| {
                    let x = &ml.experts[e];
                    (x.gate.bytes().len() + x.up.bytes().len() + x.down.bytes().len()) as f64
                };
                // (the prestaged experts of a pass with a guess are GPU0's too: its link has carried them by now)
                let resident = |e: usize| self.exp0.as_ref().and_then(|s| s.slot_ptrs_live(li, e)).is_some() || (n <= sub || self.pre_guess) && self.pre_plan.iter().any(|p| p.0 == e);
                let gpu_bps = hybrid.as_deref().map_or(21.0e9, |h| h.gpu_bps);
                let mut rem_bytes: f64 = spans.iter().filter(|s| !resident(s.0)).map(|s| bytes(s.0)).sum::<f64>();
                let mut cand: Vec<(usize, usize, usize)> = spans.iter().cloned().filter(|s| !resident(s.0) && arena.get(li, s.0).is_some()).collect();
                cand.sort_by_key(|s| s.2);
                let mut cpu_s = 0.0;
                if can_g1_stream {
                    // 3-way balance: CPU takes smallest-token experts, GPU1 takes next medium-token experts, GPU0 keeps largest.
                    let g1_bps = g1_stream_bps();
                    let g1_io_s = (n as f64 * d as f64 * (if g1_out_bf16() { 4.0 } else { 6.0 })) / g1_bps;
                    let g1_res_s = g1_io_s + g1_spans.len() as f64 * g1_res_s_per_exp();
                    let g1_ts = g1_tok_s();
                    // several batches: GPU1 streams an expert again for each
                    let g1_runs = n.div_ceil(g1_rows.max(1)) as f64;
                    // the CPU's distinct rows, at most what its pinned buffers hold
                    let (cap, mut mine, mut nmine) = (hybrid.as_deref().map_or(0, |h| h.cap), vec![false; n], 0usize);
                    // (GPU1's share is settled under LUMA_PF_G1_EARLY: the CPU balances GPU0 alone)
                    let t_gpu_comb = |rb: f64| -> f64 {
                        let t0 = rb / gpu_bps;
                        if t0 <= g1_res_s || routed.is_some() { t0 } else { g1_res_s + (rb - g1_res_s * gpu_bps) / (gpu_bps + g1_bps) }
                    };
                    let (cpu_bps, tok_s) = hybrid.as_deref().map_or((50.0e9, 20.0e-6), |h| (h.cpu_bps, h.tok_s));
                    let mut idx = 0usize;
                    if do_cpu {
                        while idx < cand.len() {
                            let s = cand[idx];
                            let b = bytes(s.0);
                            let reads = s.2.div_ceil(crate::cpu::moe::MAX_TOKENS) as f64;
                            let cc = reads * b / cpu_bps + s.2 as f64 * tok_s;
                            if cpu_s + cc > t_gpu_comb((rem_bytes - b).max(0.0)) {
                                break;
                            }
                            if n > cap {
                                let new = |mine: &[bool]| all_rows[s.1..s.1 + s.2].iter().filter(|&&r| !mine[r as usize]).count();
                                let add = new(&mine);
                                if nmine + add > cap {
                                    break;
                                }
                                nmine += add;
                                all_rows[s.1..s.1 + s.2].iter().for_each(|&r| mine[r as usize] = true);
                            }
                            cpu_s += cc;
                            rem_bytes -= b;
                            cpu_part.push(s);
                            idx += 1;
                        }
                    }
                    let mut g1_s = g1_res_s;
                    let mut gpu0_s = rem_bytes / gpu_bps;
                    while idx < cand.len() && routed.is_none() {
                        let s = cand[idx];
                        let b = bytes(s.0);
                        let g1c = (g1_runs * b / g1_bps).max(s.2 as f64 * g1_ts);
                        let gc = b / gpu_bps;
                        if g1_s + g1c > gpu0_s - gc {
                            break;
                        }
                        g1_s += g1c;
                        gpu0_s -= gc;
                        g1_stream_spans.push(s);
                        idx += 1;
                    }
                    if !g1_stream_spans.is_empty() {
                        let mut on_g1s = vec![false; c.n_experts];
                        for &(e, _, _) in &g1_stream_spans {
                            on_g1s[e] = true;
                        }
                        spans.retain(|s| !on_g1s[s.0]);
                    }
                    est = (cpu_s, gpu0_s);
                } else if let Some(h) = hybrid.as_deref() {
                    anyhow::ensure!(n <= h.cap, "prefill: a {n}-row pass needs LUMA_G1_STREAM=1 past {} rows of hybrid prefill", h.cap);
                    let mut gpu_s = rem_bytes / gpu_bps;
                    for s in cand {
                        let reads = s.2.div_ceil(crate::cpu::moe::MAX_TOKENS) as f64;
                        let (cc, gc) = (reads * bytes(s.0) / h.cpu_bps + s.2 as f64 * h.tok_s, bytes(s.0) / h.gpu_bps);
                        if cpu_s + cc > gpu_s - gc {
                            break;
                        }
                        cpu_s += cc;
                        gpu_s -= gc;
                        cpu_part.push(s);
                    }
                    est = (cpu_s, gpu_s);
                }
            }
        }
        let mut hy = hybrid.filter(|_| !cpu_part.is_empty());
        // If LUMA_HYBRID_ROWS=0 issued dtoh_side into hybrid.x but no CPU experts ran, ensure the DMA completes
        // before hybrid.x can be borrowed by a later layer's prefill_engram.
        if hx && hy.is_none() {
            self.g.event_sync(pb.ev_moe)?;
        }
        // `compact`: the rows the CPU's experts read and write (ascending, listed in hy.rows); the CPU's x, weights and
        // sum hold those rows only, in that order (each token's arithmetic is the same: its experts and their order are)
        let cpu_batch = pf_cpu_batch();
        let mut cpu_rows = 0usize;
        let mut cpu_ex: Vec<crate::cpu::moe::ExpertW> = vec![];
        let mut cpu_w: Vec<f32> = vec![]; // [entry][the CPU's rows] (only when cpu_batch == 0)
        let mut cpu_sp: Vec<Vec<(usize, f32)>> = vec![]; // sparse (row, weight) per entry (when cpu_batch > 0)
        if let Some(h) = hy.as_mut() {
            // a pass row's index among the CPU's rows (compact), else the row itself
            let mut at: Vec<u32> = (0..n as u32).collect();
            if compact {
                let mut mine = vec![false; n];
                for &(_, off, nt) in &cpu_part {
                    for &r in &all_rows[off..off + nt] {
                        mine[r as usize] = true;
                    }
                }
                let rows = h.rows.as_mut_slice::<u32>();
                for (r, _) in mine.iter().enumerate().filter(|m| *m.1) {
                    rows[cpu_rows] = r as u32;
                    at[r] = cpu_rows as u32;
                    cpu_rows += 1;
                }
                // the CPU's rows of x: gathered on the side stream (x is final once the router has run: the routing's
                // event with LUMA_ROUTE_EARLY, else its download synchronized the stream) into the score scratch, which
                // nothing reads until the next layer's attention, and copied to the host while the host goes on below;
                // waited for before the CPU starts
                if let Some((_, _, ev)) = rh {
                    self.g.wait(ev, true)?;
                }
                let row = d * if h.x16 { 2 } else { 4 };
                let gather = if h.x16 { pb.xk("gather_rows_b", "gather_rows_xb_b") } else { pb.xk("gather_rows", "gather_rows_xb") };
                let chunk_r = (pb.score.bytes / row).max(1);
                let xh_all = unsafe { std::slice::from_raw_parts_mut(h.x.host_ptr() as *mut u8, cpu_rows * row) };
                for c0 in (0..cpu_rows).step_by(chunk_r) {
                    let cn = chunk_r.min(cpu_rows - c0);
                    self.g.launch_side(self.k[gather], (cn as u32, (d as u32).div_ceil(256), 1), 256, 0, &[Arg::P(x), Arg::P(h.rows_dev + (c0 * 4) as u64), Arg::I(d as i32), Arg::P(pb.score.ptr)])?;
                    self.g.dtoh_side(&mut xh_all[c0 * row..(c0 + cn) * row], pb.score.ptr)?;
                }
                self.g.record(pb.ev_moe, true)?;
            } else {
                cpu_rows = n;
            }
            let mut on_cpu = vec![false; c.n_experts];
            for &(e, off, nt) in &cpu_part {
                on_cpu[e] = true;
                let (x, [g, u, dn]) = (&ml.experts[e], self.arena.unwrap().get(li, e).unwrap());
                let w = crate::cpu::moe::ExpertW { gu: x.gate.ty, gate: g, up: u, dn: x.down.ty, down: dn, tails: crate::cpu::moe::NO_TAILS };
                for c0 in (off..off + nt).step_by(crate::cpu::moe::MAX_TOKENS) {
                    let c1 = (c0 + crate::cpu::moe::MAX_TOKENS).min(off + nt);
                    if cpu_batch > 0 {
                        let mut tk = Vec::with_capacity(c1 - c0);
                        for j in c0..c1 {
                            let wt = all_w[j];
                            if wt != 0.0 {
                                tk.push((at[all_rows[j] as usize] as usize, wt));
                            }
                        }
                        cpu_sp.push(tk);
                    } else {
                        let r0 = cpu_w.len();
                        cpu_w.resize(r0 + cpu_rows, 0.0);
                        for j in c0..c1 {
                            cpu_w[r0 + at[all_rows[j] as usize] as usize] = all_w[j];
                        }
                    }
                    cpu_ex.push(w);
                }
            }
            spans.retain(|s| !on_cpu[s.0]);
            if cpu_batch == 0 {
                h.out.as_mut_slice::<f32>()[..cpu_rows * d].fill(0.0);
            }
        }
        // an expert's three matrices dequantized side by side in w16, then its tokens in passes of pb.sub rows
        let wsz = (inter * d * 2) as u64;
        let (wg16, wu16, wd16) = (pb.w16.ptr, pb.w16.ptr + wsz, pb.w16.ptr + 2 * wsz);
        // streamed experts' weights: arena (else file) bytes, copied into a ring of staging slots
        let src = |e: usize| {
            let ex = &ml.experts[e];
            match self.arena.and_then(|a| a.get(li, e)) {
                Some([g, u, dn]) => (g, u, dn),
                None => (ex.gate.bytes(), ex.up.bytes(), ex.down.bytes()),
            }
        };
        let resident = |e: usize| self.exp0.as_ref().and_then(|s| s.slot_ptrs_live(li, e)).is_some();
        let eb = spans.iter().filter(|s| !resident(s.0)).map(|s| src(s.0)).map(|(g, u, dn)| g.len() + u.len() + dn.len()).max().unwrap_or(0);
        let slots = if eb > 0 { pb.stage_slots(eb, self.pre_estage) } else { vec![] };
        anyhow::ensure!(eb == 0 || slots.len() >= 2, "prefill staging: {eb}-byte experts need two slots");
        let mut nstaged = 0usize;
        // LUMA_PREFILL_PIN: this layer's file-tier streamed experts in `place` order (the cold ones go last,
        // spans above), their bytes, and the reader threads' progress: per job 0 (pending), 1 (read) or 2 (failed), the
        // jobs whose DMA finished (in order: slot j % slots takes job j + slots after job j's), stop on early exit
        let pin = self.pin.as_ref();
        let file_jobs: Vec<usize> = if pin.is_some() {
            spans.iter().map(|s| s.0).filter(|&e| !resident(e) && !self.pre_plan.iter().any(|p| p.0 == e) && self.arena.and_then(|a| a.get(li, e)).is_none()).collect()
        } else {
            vec![]
        };
        let pin = pin.filter(|_| !file_jobs.is_empty());
        let pin_src: Vec<[&[u8]; 3]> = file_jobs.iter().map(|&e| [ml.experts[e].gate.bytes(), ml.experts[e].up.bytes(), ml.experts[e].down.bytes()]).collect();
        let pin_ready: Vec<std::sync::atomic::AtomicU8> = file_jobs.iter().map(|_| Default::default()).collect();
        let pin_freed = std::sync::atomic::AtomicUsize::new(0);
        let pin_stop = std::sync::atomic::AtomicBool::new(false);
        let pin_err = std::sync::Mutex::new(None::<String>);
        // LUMA_PREFILL_PIN_CACHE: jobs copied from the page cache
        let pin_hits = std::sync::atomic::AtomicUsize::new(0);
        // per job: microseconds waiting for a free slot, then reading or copying it; per reader thread: its
        // start's delay after the layer's routing (for the slow-layer warning below)
        let job_slot_us: Vec<std::sync::atomic::AtomicU64> = file_jobs.iter().map(|_| Default::default()).collect();
        let job_read_us: Vec<std::sync::atomic::AtomicU64> = file_jobs.iter().map(|_| Default::default()).collect();
        let job_cached: Vec<std::sync::atomic::AtomicBool> = file_jobs.iter().map(|_| Default::default()).collect();
        let thr_start_us: Vec<std::sync::atomic::AtomicU64> = (0..pin_threads()).map(|_| Default::default()).collect();
        let nthr = if pin.is_some() { pin_threads() } else { 0 };
        let (mut nfile, mut issued, mut retired) = (0usize, 0usize, 0usize);
        let mut pin_wait = std::time::Duration::ZERO;
        let mut cpu_time = std::time::Duration::ZERO;
        if let Some(p) = pin {
            // the slots' DMAs of the previous layer (done: its routing download waited for the main stream, which waited
            // for them)
            for &ev in &p.ev {
                while !self.g.done(ev)? {
                    std::hint::spin_loop();
                }
            }
        }
        // the side stream must not start copying before the main stream reaches this layer's experts
        for ev in &pb.ev_free[..slots.len()] {
            self.g.record(*ev, false)?;
        }
        let t_gpu = std::time::Instant::now();
        let hy_log = hy.as_ref().is_some_and(|h| h.log);
        // the CPU experts' caller and the file-tier readers run on persistent helper threads
        // (reader_pool, caller_pool). Prefill used to spawn nine threads per layer, and a spawn needs the process's mmap
        // lock: on the loaded box a layer waited up to 5.8 s for its readers to start (2026-11-14).
        let has_cpu = hy.is_some();
        if has_cpu && !sched {
            // the CPU's x on the host (its compact gather, or with LUMA_ROUTE_EARLY the full copy the main stream did not
            // wait for); already done otherwise
            self.g.event_sync(pb.ev_moe)?;
        }
        let cpu_ev = if has_cpu && sched { Some(pb.ev_moe) } else { None };
        use crate::cpu::moe::Rows;
        let cpu_slot = std::sync::Mutex::new(hy.as_deref_mut().map(|h| (&mut h.cm, if h.x16 { Rows::Bf16(&h.x.as_slice::<u16>()[..cpu_rows * d]) } else { Rows::F32(&h.x.as_slice::<f32>()[..cpu_rows * d]) }, &mut h.out.as_mut_slice::<f32>()[..cpu_rows * d], &cpu_ex, &cpu_w, &cpu_sp)));
        let cpu_dur = std::sync::Mutex::new(None::<std::time::Duration>);
        let cpu_fn = |_: &crate::cpu::pool::Ctx| {
            if let Some((cm, xh, out, ex, w, sp)) = cpu_slot.lock().unwrap().take() {
                if cpu_batch > 0 {
                    cm.zero_slice(out);
                }
                if let Some(ev) = cpu_ev {
                    let _ = ev.sync();
                }
                let t0 = std::time::Instant::now();
                if cpu_batch > 0 {
                    cm.forward_sparse(ex, d, xh, cpu_rows, sp, out, cpu_batch);
                } else if let Rows::F32(xh) = xh {
                    cm.forward(ex, d, xh, cpu_rows, w, out);
                }
                *cpu_dur.lock().unwrap() = Some(t0.elapsed());
            }
        };
        // LUMA_PREFILL_PIN: reader t reads jobs t, t + nthr, ...: each of the expert's three matrices as its
        // 4 KiB-aligned file range (as O_DIRECT needs), into consecutive regions of the job's slot, once the slot's previous DMA
        // is done
        let reader_env = pin.map(|p| (p.files.as_ref(), &p.bases, p.buf.host_ptr() as usize, p.slot, p.ev.len()));
        let reader_fn = |ctx: &crate::cpu::pool::Ctx| {
            use std::os::unix::fs::FileExt;
            use std::sync::atomic::Ordering::Relaxed;
            let t = ctx.id;
            let Some((files, bases, base, slot, nslot)) = reader_env else { return };
            if t >= nthr.min(file_jobs.len()) {
                return;
            }
            let (src, ready, freed, stop, err, hits) = (&pin_src, &pin_ready, &pin_freed, &pin_stop, &pin_err, &pin_hits);
            let (slot_us, read_us, was_cached, started) = (&job_slot_us, &job_read_us, &job_cached, &thr_start_us);
            started[t].store(t_gpu.elapsed().as_micros() as u64, Relaxed);
            for j in (t..src.len()).step_by(nthr) {
                let tw = std::time::Instant::now();
                while freed.load(std::sync::atomic::Ordering::Acquire) + nslot <= j {
                    if stop.load(std::sync::atomic::Ordering::Relaxed) {
                        return;
                    }
                    std::thread::yield_now();
                }
                slot_us[j].store(tw.elapsed().as_micros() as u64, Relaxed);
                let tr = std::time::Instant::now();
                let mut dst = base + j % nslot * slot;
                let mut ok = true;
                // LUMA_PREFILL_PIN_CACHE: all three matrices cached: copied from the mapping
                let cached = files.is_some() && pin_cache_on() && src[j].iter().all(|m| mapped_resident(m));
                if cached {
                    hits.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    was_cached[j].store(true, Relaxed);
                }
                for m in src[j] {
                    let (shard, a0, a1, off) = file_range(bases, m);
                    // SAFETY: the slot holds the job's three aligned ranges (pin_alloc sized it); it is this
                    // thread's alone until `ready` says so, and its previous DMA is done (`freed`)
                    let b = unsafe { std::slice::from_raw_parts_mut(dst as *mut u8, a1 - a0) };
                    let Some(files) = files.filter(|_| !cached) else {
                        // LUMA_PREFILL_PIN_IO=mapping: from the mapping (readahead asked for at the routing)
                        b[off..off + m.len()].copy_from_slice(m);
                        dst += a1 - a0;
                        continue;
                    };
                    let mut done = 0;
                    let mut fallback = false;
                    while done < b.len() {
                        match files[shard].read_at(&mut b[done..], (a0 + done) as u64) {
                            Ok(0) => break, // end of the file: the aligned tail past it is never used
                            Ok(k) => done += k,
                            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                            Err(e) if matches!(e.raw_os_error(), Some(libc::EINVAL | libc::EFAULT | libc::EOPNOTSUPP)) => {
                                static WARNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
                                if !WARNED.swap(true, Relaxed) {
                                    tracing::warn!(shard, offset = a0 + done, len = b.len() - done, error = %e, "prefill O_DIRECT read refused; falling back to mmap");
                                }
                                fallback = true;
                                break;
                            }
                            Err(e) => {
                                *err.lock().unwrap() = Some(format!("prefill pinned staging read: {e}"));
                                ok = false;
                                break;
                            }
                        }
                    }
                    if fallback {
                        b[off..off + m.len()].copy_from_slice(m);
                    }
                    dst += a1 - a0;
                    if !ok {
                        break;
                    }
                }
                read_us[j].store(tr.elapsed().as_micros() as u64, Relaxed);
                ready[j].store(if ok { 1 } else { 2 }, std::sync::atomic::Ordering::Release);
            }
        };
        let readers = (nthr > 0).then(reader_pool);
        let caller = has_cpu.then(caller_pool);
        let mut body = || -> Result<()> {
        // the copy threads give up waiting once this scope's body returns (an error before their last job)
        struct Stop<'a>(&'a std::sync::atomic::AtomicBool);
        impl Drop for Stop<'_> {
            fn drop(&mut self) {
                self.0.store(true, std::sync::atomic::Ordering::Relaxed);
            }
        }
        let _stop = Stop(&pin_stop);
        // an expert's weights on the device (gate, up, down pointers, their type ids, its staging slot):
        // GPU0 store, the prestage region, else copied on the side stream into the next staging slot while the main
        // stream computes the experts before it. Last: the event the stream that uses them waits for
        type Placed = (u64, u64, u64, i32, i32, Option<usize>, Option<crate::gpu::Event>);
        let mut place = |e: usize| -> Result<Placed> {
            let ex = &ml.experts[e];
            let pre = self.pre_plan.iter().find(|p| p.0 == e).map(|p| (p.1, p.2));
            // LUMA_PREFILL_PIN: finished DMAs free their slots for the reader threads
            if let Some(p) = pin {
                while retired < issued && self.g.done(p.ev[retired % p.ev.len()])? {
                    retired += 1;
                    pin_freed.store(retired, std::sync::atomic::Ordering::Release);
                }
            }
            Ok(match self.exp0.as_ref().and_then(|s| s.slot_ptrs_live(li, e)) {
                Some((gp, up, dp, gt, dt)) => (gp, up, dp, gt, dt, None, None),
                // LUMA_PREFILL_PRESTAGE: copied during the attention, into the prestage region
                None if pre.is_some() => {
                    let (base, j) = pre.unwrap();
                    let (gb, ub, _) = src(e);
                    (base, base + gb.len() as u64, base + (gb.len() + ub.len()) as u64, type_id(ex.gate.ty), type_id(ex.down.ty), None, Some(pb.ev_pre[j]))
                }
                None => {
                    let (gb, ub, db) = src(e);
                    let b = nstaged % slots.len();
                    nstaged += 1;
                    let base = slots[b];
                    self.g.wait(pb.ev_free[b], true)?; // the main stream is done with this slot's previous expert
                    if let Some(p) = pin.filter(|_| file_jobs.get(nfile) == Some(&e)) {
                        // LUMA_PREFILL_PIN: the reader thread's slot once it is read, its three matrices
                        // from their aligned regions to where the unpinned path puts them
                        let j = nfile;
                        nfile += 1;
                        let t0 = std::time::Instant::now();
                        let st = loop {
                            match pin_ready[j].load(std::sync::atomic::Ordering::Acquire) {
                                0 => {}
                                s => break s,
                            }
                            while retired < issued && self.g.done(p.ev[retired % p.ev.len()])? {
                                retired += 1;
                                pin_freed.store(retired, std::sync::atomic::Ordering::Release);
                            }
                            std::hint::spin_loop();
                        };
                        if st == 2 {
                            anyhow::bail!(pin_err.lock().unwrap().take().unwrap_or_else(|| "prefill O_DIRECT read failed".into()));
                        }
                        pin_wait += t0.elapsed();
                        let host = p.buf.as_slice::<u8>();
                        let (mut region, mut dev) = (j % p.ev.len() * p.slot, base);
                        for m in [gb, ub, db] {
                            let (_, a0, a1, off) = file_range(&p.bases, m);
                            self.g.htod_side(dev, &host[region + off..][..m.len()])?;
                            region += a1 - a0;
                            dev += m.len() as u64;
                        }
                        self.g.record(p.ev[j % p.ev.len()], true)?;
                        issued += 1;
                    } else {
                        self.g.htod_side(base, gb)?;
                        self.g.htod_side(base + gb.len() as u64, ub)?;
                        self.g.htod_side(base + (gb.len() + ub.len()) as u64, db)?;
                    }
                    self.g.record(pb.ev_ready[b], true)?;
                    (base, base + gb.len() as u64, base + (gb.len() + ub.len()) as u64, type_id(ex.gate.ty), type_id(ex.down.ty), Some(b), Some(pb.ev_ready[b]))
                }
            })
        };
        // LUMA_PF_G0_FIRST: up to so many copies into the ring (which the main stream has not freed a slot of yet) come first
        let mut first = std::collections::VecDeque::new();
        let mut left = pf_g0_first().min(slots.len().saturating_sub(2));
        for &(e, _, _) in &spans {
            if is_cold(e) || left == 0 {
                break;
            }
            let p = place(e)?;
            left -= p.5.is_some() as usize;
            first.push_back(p);
        }
        // [DS-P36 / DS-P38] enqueue GPU1 (its last batch under LUMA_PF_G1_EARLY) after CPU MoE + GPU0 rows/compact gather are in flight
        if use_g1 {
            let streams: Vec<usize> = if routed.is_some() { std::mem::take(&mut g1_early_streams) } else { g1_stream_spans.iter().map(|s| s.0).collect() };
            for b in g1_done..n.div_ceil(g1_rows) {
                self.gpu1_rows(li, n, b, g1_rows, pb.sub, &sel, &wts, &streams)?;
            }
        }
        let mut place = |e: usize| first.pop_front().map_or_else(|| place(e), Ok);
        // [from dsx] T16: y = had128(had128(x * suh) @ W_inner) * svh on the activations around one f16
        // GEMM per matrix (t16_pre, gemm_f16 on W_inner^T from dequant_t16_f16, t16_post), in both prefill modes.
        // suh / svh are read from the weight bytes, so a staging buffer is released after the expert's last pass;
        // pb.act16 (free while the routed experts run) holds the transformed inputs. A codebook role
        // of a mixed expert takes the f16 path's dequant16 and plain GEMM.
        let t16 = |gt: i32, dt: i32| is_t16(gt) || is_t16(dt);
        // the three matrices' W_inner^T as f16 at w, w + wsz, w + 2 wsz, on the current launch stream
        let act2 = pb.act16.bytes >= 2 * sub * d * 2; // act16 holds two transformed inputs
        let dq3 = |gp: u64, up: u64, dp: u64, gt: i32, dt: i32, w: u64| -> Result<()> {
            let i8e = act2 && expert_i8(gt, dt, d, inter);
            if i8e
                || sched
                    && is_t16(gt)
                    && is_t16(dt)
                    && (gt >= 2000) == (dt >= 2000)
                    && t16_dequant_kernel(gt)? == "dequant_m1_f16"
                    && t16_dequant_kernel(dt)? == "dequant_m1_f16"
            {
                let gx = d.div_ceil(512);
                let ng = gx * (inter / 16);
                let dx = inter.div_ceil(512);
                let blocks = (2 * ng + dx * (d / 16)) as u32;
                return self.g.launch(
                    self.k[if i8e { "dequant_m1_i8_3" } else { "dequant_m1_f16_3" }],
                    (blocks, 1, 1),
                    512,
                    0,
                    &[
                        Arg::I(t16_k2(gt)? as i32),
                        Arg::I(t16_k2(dt)? as i32),
                        Arg::P(gp),
                        Arg::P(up),
                        Arg::P(dp),
                        Arg::P(w),
                        Arg::P(w + wsz),
                        Arg::P(w + 2 * wsz),
                        Arg::I(d as i32),
                        Arg::I(inter as i32),
                        Arg::I((gt >= 2000) as i32),
                    ],
                );
            }
            let dq = |ty: i32, src: u64, out: u64, nout: usize, kin: usize| -> Result<()> {
                if !is_t16(ty) {
                    return self.dequant16(ty, src, 0, out, nout, kin);
                }
                self.g.launch(self.k[t16_dequant_kernel(ty)?], ((kin as u32).div_ceil(512), (nout / 16) as u32, 1), 512, 0, &[Arg::I(t16_k2(ty)? as i32), Arg::P(src), Arg::P(out), Arg::I(nout as i32), Arg::I(kin as i32), Arg::I((ty >= 2000) as i32)])
            };
            dq(gt, gp, w, inter, d)?;
            dq(gt, up, w + wsz, inter, d)?;
            dq(dt, dp, w + 2 * wsz, d, inter)
        };
        // LUMA_PREFILL_GU_PAR (below), when act16 holds two transformed inputs
        let gu_par = self.gu_stream.as_ref().filter(|_| act2);
        // an expert's tokens, pb.sub rows per pass, on the main stream, its weights dequantized at w
        #[allow(clippy::too_many_arguments)]
        let passes = |gp: u64, up: u64, dp: u64, gt: i32, dt: i32, w: u64, off: usize, nt: usize| -> Result<()> {
            let (wg16, wu16, wd16) = (w, w + wsz, w + 2 * wsz);
            let (t16g, t16d) = (is_t16(gt), is_t16(dt));
            let tbg = if t16g { crate::t16::trellis_bytes(t16_k2(gt)?, d, inter) as u64 } else { 0 };
            let tbd = if t16d { crate::t16::trellis_bytes(t16_k2(dt)?, inter, d) as u64 } else { 0 };
            let tx16 = pb.act16.ptr;
            // t16_pre / t16_post / t16_post_gu: a warp per 128 values of a row, 4 warps per block
            let wgrid = |cols: usize, rows: usize| (((cols / 128 * rows) as u32).div_ceil(4), 1, 1);
            static PF_MOE_FUSE: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| !std::env::var("LUMA_PF_MOE_FUSE").is_ok_and(|v| v == "0"));
            let pf_moe_fuse = *PF_MOE_FUSE;
            let can_fuse_g = pf_moe_fuse && t16g && pb.act16.bytes >= 2 * sub * d * 2;
            let f16_e = ds_pf_fp16_acc() >= 1 && (2 * sub * inter * 2) <= pb.tmp.bytes;
            let f16_direct = pf_f16_direct() && pf_moe_fuse && t16g && t16d && ds_pf_fp16_acc() >= 1;
            let (tmp_g, tmp_u) = (pb.tmp.ptr, pb.tmp.ptr + (sub * inter * 2) as u64);
            let i8e = (act2 && expert_i8(gt, dt, d, inter)).then(|| {
                let gu = gu_par.map(|s| (s, pb.ev_gx, pb.ev_gu));
                ExpertI8 { g: &self.g, k: &self.k, gather: pb.xk("gather_t16_pre2_i8", "gather_t16_pre2_xb_i8"), gu, act: tx16, gg: pb.gg.ptr, gup: pb.gu.ptr, h: pb.h16.ptr, go: pb.go.ptr, sub, d, inter, lim: c.swiglu_limit }
            });
            for s0 in (0..nt).step_by(sub) {
                let ns = sub.min(nt - s0);
                let rows_p = pb.rows.ptr + ((off + s0) * 4) as u64;
                let w_p = pb.wrow.ptr + ((off + s0) * 4) as u64;
                if let Some(e) = &i8e {
                    e.pass(x, rows_p, w_p, a, [wg16, wu16, wd16], [gp, up, dp], (tbg, tbd), ns)?;
                    continue;
                }
                if can_fuse_g {
                    let tx16u = tx16 + (sub * d * 2) as u64;
                    self.g.launch(self.k[pb.xk("gather_t16_pre2", "gather_t16_pre2_xb")], wgrid(d, ns), 128, 0, &[Arg::P(x), Arg::P(rows_p), Arg::P(tx16), Arg::P(tx16u), Arg::P(gp + tbg), Arg::P(up + tbg), Arg::I(d as i32), Arg::I(ns as i32)])?;
                    if let Some(gs) = gu_par {
                        self.g.record(pb.ev_gx, false)?;
                        self.g.wait_bg(pb.ev_gx, gs)?;
                        if f16_direct {
                            self.g.gemm_f16h_c16_bg(gs, tx16u, wu16, pb.gu.ptr, ns, d, inter, inter)?;
                        } else {
                            self.gemm_pf_f16_bg(gs, f16_e, tmp_u, tx16u, wu16, pb.gu.ptr, ns, d, inter, inter)?;
                        }
                        self.g.record_bg(pb.ev_gu, gs)?;
                        if f16_direct {
                            self.g.gemm_f16h_c16(tx16, wg16, pb.gg.ptr, ns, d, inter, inter)?;
                        } else {
                            self.gemm_pf_f16(pb, f16_e, tmp_g, tx16, wg16, pb.gg.ptr, ns, d, inter, inter)?;
                        }
                        self.g.wait(pb.ev_gu, false)?;
                    } else if f16_direct {
                        self.g.gemm_f16h_c16(tx16, wg16, pb.gg.ptr, ns, d, inter, inter)?;
                        self.g.gemm_f16h_c16(tx16u, wu16, pb.gu.ptr, ns, d, inter, inter)?;
                    } else {
                        self.gemm_pf_f16(pb, f16_e, tmp_g, tx16, wg16, pb.gg.ptr, ns, d, inter, inter)?;
                        self.gemm_pf_f16(pb, f16_e, tmp_u, tx16u, wu16, pb.gu.ptr, ns, d, inter, inter)?;
                    }
                } else {
                    self.g.launch(self.k[pb.xk("gather_f16", "gather_f16_xb")], ((d as u32).div_ceil(256), ns as u32, 1), 256, 0, &[Arg::P(x), Arg::P(rows_p), Arg::P(pb.gx16.ptr), Arg::I(d as i32)])?;
                    // LUMA_PREFILL_GU_PAR=1: the up matrix's input transform and GEMM on a stream of their own
                    // (its own cuBLAS handle, its own transformed input past the gate's in act16), beside the gate's on the
                    // main stream, which waits for them before the swiglu: two small-M GEMMs at once on the SMs one leaves
                    // idle. The same kernels on the same data: the same outputs.
                    if let Some(gs) = gu_par {
                        self.g.record(pb.ev_gx, false)?;
                        self.g.wait_bg(pb.ev_gx, gs)?;
                        let tx16u = tx16 + (sub * d * 2) as u64;
                        if t16g {
                            self.g.launch_bg(gs, self.k["t16_pre"], wgrid(d, ns), 128, 0, &[Arg::P(pb.gx16.ptr), Arg::P(tx16u), Arg::P(up + tbg), Arg::I(d as i32), Arg::I(ns as i32)])?;
                            self.gemm_pf_f16_bg(gs, f16_e, tmp_u, tx16u, wu16, pb.gu.ptr, ns, d, inter, inter)?;
                        } else {
                            self.gemm_pf_f16_bg(gs, f16_e, tmp_u, pb.gx16.ptr, wu16, pb.gu.ptr, ns, d, inter, inter)?;
                        }
                        self.g.record_bg(pb.ev_gu, gs)?;
                        if t16g {
                            self.g.launch(self.k["t16_pre"], wgrid(d, ns), 128, 0, &[Arg::P(pb.gx16.ptr), Arg::P(tx16), Arg::P(gp + tbg), Arg::I(d as i32), Arg::I(ns as i32)])?;
                            self.gemm_pf_f16(pb, f16_e, tmp_g, tx16, wg16, pb.gg.ptr, ns, d, inter, inter)?;
                        } else {
                            self.gemm_pf_f16(pb, f16_e, tmp_g, pb.gx16.ptr, wg16, pb.gg.ptr, ns, d, inter, inter)?;
                        }
                        self.g.wait(pb.ev_gu, false)?;
                    } else {
                        for (wp, w16, y, sc) in [(gp, wg16, pb.gg.ptr, tmp_g), (up, wu16, pb.gu.ptr, tmp_u)] {
                            if !t16g {
                                self.gemm_pf_f16(pb, f16_e, sc, pb.gx16.ptr, w16, y, ns, d, inter, inter)?;
                                continue;
                            }
                            self.g.launch(self.k["t16_pre"], wgrid(d, ns), 128, 0, &[Arg::P(pb.gx16.ptr), Arg::P(tx16), Arg::P(wp + tbg), Arg::I(d as i32), Arg::I(ns as i32)])?;
                            self.gemm_pf_f16(pb, f16_e, sc, tx16, w16, y, ns, d, inter, inter)?;
                        }
                    }
                }
                if f16_direct && can_fuse_g {
                    let (sg, su) = (gp + tbg + 2 * d as u64, up + tbg + 2 * d as u64);
                    self.g.launch(self.k["t16_post_gu_pre_f16"], wgrid(inter, ns), 128, 0, &[Arg::P(pb.gg.ptr), Arg::P(pb.gu.ptr), Arg::P(sg), Arg::P(su), Arg::P(dp + tbd), Arg::P(w_p), Arg::P(pb.h16.ptr), Arg::I(inter as i32), Arg::I(ns as i32), Arg::F(c.swiglu_limit)])?;
                } else if pf_moe_fuse && t16g && t16d {
                    let (sg, su) = (gp + tbg + 2 * d as u64, up + tbg + 2 * d as u64);
                    self.g.launch(self.k["t16_post_gu_pre"], wgrid(inter, ns), 128, 0, &[Arg::P(pb.gg.ptr), Arg::P(pb.gu.ptr), Arg::P(sg), Arg::P(su), Arg::P(dp + tbd), Arg::P(w_p), Arg::P(pb.h16.ptr), Arg::I(inter as i32), Arg::I(ns as i32), Arg::F(c.swiglu_limit)])?;
                } else {
                    if t16g {
                        // [from dsx 0bd1b17] both t16_posts and the swiglu in one launch (same values)
                        let (sg, su) = (gp + tbg + 2 * d as u64, up + tbg + 2 * d as u64);
                        self.g.launch(self.k["t16_post_gu"], wgrid(inter, ns), 128, 0, &[Arg::P(pb.gg.ptr), Arg::P(pb.gu.ptr), Arg::P(sg), Arg::P(su), Arg::P(w_p), Arg::P(pb.h16.ptr), Arg::I(inter as i32), Arg::I(ns as i32), Arg::F(c.swiglu_limit)])?;
                    } else {
                        self.g.launch(self.k["swiglu_rows_f16"], ((inter as u32).div_ceil(256), ns as u32, 1), 256, 0, &[Arg::P(pb.gg.ptr), Arg::P(pb.gu.ptr), Arg::P(w_p), Arg::P(pb.h16.ptr), Arg::I(inter as i32), Arg::F(c.swiglu_limit)])?;
                    }
                    if t16d {
                        self.g.launch(self.k["t16_pre"], wgrid(inter, ns), 128, 0, &[Arg::P(pb.h16.ptr), Arg::P(pb.h16.ptr), Arg::P(dp + tbd), Arg::I(inter as i32), Arg::I(ns as i32)])?;
                    }
                }
                if f16_direct {
                    self.g.gemm_f16h_c16(pb.h16.ptr, wd16, pb.go.ptr, ns, inter, d, d)?;
                    self.g.launch(self.k["t16_post_scatter_add_f16"], wgrid(d, ns), 128, 0, &[Arg::P(pb.go.ptr), Arg::P(dp + tbd + 2 * inter as u64), Arg::P(rows_p), Arg::P(a), Arg::I(d as i32), Arg::I(ns as i32)])?;
                } else {
                    self.gemm_pf_f16(pb, f16_e, pb.tmp.ptr, pb.h16.ptr, wd16, pb.go.ptr, ns, inter, d, d)?;
                    if pf_moe_fuse && t16d {
                        self.g.launch(self.k["t16_post_scatter_add"], wgrid(d, ns), 128, 0, &[Arg::P(pb.go.ptr), Arg::P(dp + tbd + 2 * inter as u64), Arg::P(rows_p), Arg::P(a), Arg::I(d as i32), Arg::I(ns as i32)])?;
                } else {
                    if t16d {
                        self.g.launch(self.k["t16_post"], wgrid(d, ns), 128, 0, &[Arg::P(pb.go.ptr), Arg::P(dp + tbd + 2 * inter as u64), Arg::I(d as i32), Arg::I(ns as i32)])?;
                    }
                        self.g.launch(self.k["scatter_add"], ((d as u32).div_ceil(256), ns as u32, 1), 256, 0, &[Arg::P(pb.go.ptr), Arg::P(rows_p), Arg::P(a), Arg::I(d as i32)])?;
                    }
                }
            }
            Ok(())
        };
        // LUMA_PREFILL_DQ_AHEAD=1 (every expert of the layer T16): the next expert's three dequantizations
        // run on a stream of their own (low priority) into the other half of w16 while the main stream runs this
        // expert's passes, whose small-M GEMMs leave most SMs idle (54-81 CTAs on 82 SMs at 7K tokens). The same
        // kernels on the same data in the same order per stream: the same outputs.
        let ahead = self.dq_stream.as_ref().filter(|_| {
            (dq_ahead_mode() == 1 || n > 4096)
                && pb.w16.bytes as u64 >= 6 * wsz
                && spans.iter().all(|&(e, _, _)| {
                    let x = &ml.experts[e];
                    t16(type_id(x.gate.ty), type_id(x.down.ty))
                })
        });
        if let Some(ds) = ahead {
            let w = |i: usize| pb.w16.ptr + (i % 2 * 3) as u64 * wsz;
            // the dequant stream starts after the main stream's earlier use of w16 (the shared expert, the attention)
            for ev in &pb.ev_w16free {
                self.g.record(*ev, false)?;
            }
            let mut prep = |i: usize| -> Result<Placed> {
                let p = place(spans[i].0)?;
                if let Some(ev) = p.6 {
                    self.g.wait_bg(ev, ds)?;
                }
                self.g.wait_bg(pb.ev_w16free[i % 2], ds)?;
                self.g.set_bg(Some(ds));
                let r = dq3(p.0, p.1, p.2, p.3, p.4, w(i));
                self.g.set_bg(None);
                r?;
                self.g.record_bg(pb.ev_dq[i % 2], ds)?;
                Ok(p)
            };
            let mut next = if spans.is_empty() { None } else { Some(prep(0)?) };
            for i in 0..spans.len() {
                let (gp, up, dp, gt, dt, staged, _) = next.take().expect("the expert's dequantization was enqueued");
                if i + 1 < spans.len() {
                    next = Some(prep(i + 1)?);
                }
                self.g.wait(pb.ev_dq[i % 2], false)?;
                let (_, off, nt) = spans[i];
                passes(gp, up, dp, gt, dt, w(i), off, nt)?;
                self.g.record(pb.ev_w16free[i % 2], false)?;
                if let Some(b) = staged {
                    self.g.record(pb.ev_free[b], false)?;
                }
            }
        }
        let loop_spans: &[(usize, usize, usize)] = if ahead.is_some() { &[] } else { &spans };
        for &(e, off, nt) in loop_spans {
            let (gp, up, dp, gt, dt, staged, ready) = place(e)?;
            if let Some(ev) = ready {
                self.g.wait(ev, false)?;
            }
            if t16(gt, dt) {
                dq3(gp, up, dp, gt, dt, wg16)?;
                passes(gp, up, dp, gt, dt, wg16, off, nt)?;
                if let Some(b) = staged {
                    self.g.record(pb.ev_free[b], false)?;
                }
                continue;
            }
            if prefill_i8() {
                // int8 path (prefill_i8): weights -> int8 rows in w16's space, scales in i8s
                let (wg8, wu8, wd8) = (pb.w16.ptr, pb.w16.ptr + (inter * d) as u64, pb.w16.ptr + (2 * inter * d) as u64);
                let (sg, su, sd) = (pb.i8s.ptr, pb.i8s.ptr + (inter * 4) as u64, pb.i8s.ptr + (2 * inter * 4) as u64);
                let (sxp, shp) = (pb.i8s.ptr + ((2 * inter + d) * 4) as u64, pb.i8s.ptr + ((2 * inter + d + sub + 4) * 4) as u64);
                for (t, wp, out, rs, rows, cols) in [(gt, gp, wg8, sg, inter, d), (gt, up, wu8, su, inter, d), (dt, dp, wd8, sd, d, inter)] {
                    // the streamed types from their block headers; the GPU-resident repacks generic
                    match t {
                        143 => self.g.launch(self.k["dequant_i8_ptq1_rows"], (rows as u32, 1, 1), 256, 0, &[Arg::P(wp), Arg::P(out), Arg::P(rs), Arg::I(cols as i32)])?,
                        42 => self.g.launch(self.k["dequant_i8_q2_rows"], (rows as u32, 1, 1), 256, 0, &[Arg::P(wp), Arg::P(out), Arg::P(rs), Arg::I(cols as i32)])?,
                        11 => self.g.launch(self.k["dequant_i8_q3k_rows"], (rows as u32, 1, 1), 256, 0, &[Arg::P(wp), Arg::P(out), Arg::P(rs), Arg::I(cols as i32)])?,
                        10 | 2010 => self.g.launch(self.k["dequant_i8_q2k_rows"], (rows as u32, 1, 1), 256, 0, &[Arg::I(t), Arg::P(wp), Arg::P(out), Arg::P(rs), Arg::I(rows as i32), Arg::I(cols as i32)])?,
                        // the IQ types, raw or repacked: each codebook entry decoded once
                        16 | 17 | 18 | 19 | 20 | 22 | 23 | 29 | 2016 | 2017 | 2018 | 2019 | 2020 | 2022 | 2023 | 2029 if cols <= 8192 => {
                            self.g.launch(self.k["dequant_i8_iq_rows"], (rows as u32, 1, 1), 256, 0, &[Arg::I(t), Arg::P(wp), Arg::P(out), Arg::P(rs), Arg::I(rows as i32), Arg::I(cols as i32)])?
                        }
                        _ => self.g.launch(self.k["dequant_i8_rows"], (rows as u32, 1, 1), 256, 0, &[Arg::I(t), Arg::P(wp), Arg::P(0), Arg::P(out), Arg::P(rs), Arg::I(rows as i32), Arg::I(cols as i32)])?,
                    }
                }
                if let Some(b) = staged {
                    self.g.record(pb.ev_free[b], false)?;
                }
                for s0 in (0..nt).step_by(sub) {
                    let ns = sub.min(nt - s0);
                    let rp = ns.div_ceil(4) * 4; // the int8 GEMMs want row counts in multiples of 4: zero rows pad
                    let rows_p = pb.rows.ptr + ((off + s0) * 4) as u64;
                    let w_p = pb.wrow.ptr + ((off + s0) * 4) as u64;
                    let (xq, hq) = (pb.gx16.ptr, pb.h16.ptr);
                    self.g.launch(self.k["gather_q8"], (rp as u32, 1, 1), 256, 0, &[Arg::P(x), Arg::P(rows_p), Arg::I(ns as i32), Arg::P(xq), Arg::P(sxp), Arg::I(d as i32)])?;
                    self.g.gemm_i8(xq, wg8, pb.gg.ptr, rp, d, inter, inter)?;
                    self.g.gemm_i8(xq, wu8, pb.gu.ptr, rp, d, inter, inter)?;
                    self.g.launch(self.k["swiglu_q8"], (rp as u32, 1, 1), 256, 0, &[Arg::P(pb.gg.ptr), Arg::P(pb.gu.ptr), Arg::P(sxp), Arg::P(sg), Arg::P(su), Arg::P(w_p), Arg::I(ns as i32), Arg::P(hq), Arg::P(shp), Arg::I(inter as i32), Arg::F(c.swiglu_limit)])?;
                    self.g.gemm_i8(hq, wd8, pb.go.ptr, rp, inter, d, d)?;
                    self.g.launch(self.k["scatter_add_q8"], ((d as u32).div_ceil(256), ns as u32, 1), 256, 0, &[Arg::P(pb.go.ptr), Arg::P(shp), Arg::P(sd), Arg::P(rows_p), Arg::P(a), Arg::I(d as i32)])?;
                }
                continue;
            }
            for (wp, w16) in [(gp, wg16), (up, wu16)] {
                self.dequant16(gt, wp, 0, w16, inter, d)?;
            }
            self.dequant16(dt, dp, 0, wd16, d, inter)?;
            // the staging buffer is free once the weights are dequantized
            if let Some(b) = staged {
                self.g.record(pb.ev_free[b], false)?;
            }
            let f16_e = ds_pf_fp16_acc() >= 1 && (sub * d * 2) <= pb.tmp.bytes;
            for s0 in (0..nt).step_by(sub) {
                let ns = sub.min(nt - s0);
                let rows_p = pb.rows.ptr + ((off + s0) * 4) as u64;
                let w_p = pb.wrow.ptr + ((off + s0) * 4) as u64;
                self.g.launch(self.k[pb.xk("gather_f16", "gather_f16_xb")], ((d as u32).div_ceil(256), ns as u32, 1), 256, 0, &[Arg::P(x), Arg::P(rows_p), Arg::P(pb.gx16.ptr), Arg::I(d as i32)])?;
                self.gemm_pf_f16(pb, f16_e, pb.tmp.ptr, pb.gx16.ptr, wg16, pb.gg.ptr, ns, d, inter, inter)?;
                self.gemm_pf_f16(pb, f16_e, pb.tmp.ptr, pb.gx16.ptr, wu16, pb.gu.ptr, ns, d, inter, inter)?;
                self.g.launch(self.k["swiglu_rows_f16"], ((inter as u32).div_ceil(256), ns as u32, 1), 256, 0, &[Arg::P(pb.gg.ptr), Arg::P(pb.gu.ptr), Arg::P(w_p), Arg::P(pb.h16.ptr), Arg::I(inter as i32), Arg::F(c.swiglu_limit)])?;
                self.gemm_pf_f16(pb, f16_e, pb.tmp.ptr, pb.h16.ptr, wd16, pb.go.ptr, ns, inter, d, d)?;
                self.g.launch(self.k["scatter_add"], ((d as u32).div_ceil(256), ns as u32, 1), 256, 0, &[Arg::P(pb.go.ptr), Arg::P(rows_p), Arg::P(a), Arg::I(d as i32)])?;
            }
        }
        // LUMA_PREFILL_PRESTAGE: the region is free once the main stream is past this layer's experts
        if self.pre_stream.is_some() {
            self.g.record(pb.ev_pre_free, false)?;
        }
        Ok(())
        };
        let with_cpu = || match caller.as_ref() {
            Some(c) => c.run_beside(&cpu_fn, body),
            None => body(),
        };
        let r = match readers.as_ref() {
            Some(rp) => rp.run_beside(&reader_fn, with_cpu),
            None => with_cpu(),
        };
        drop((readers, caller));
        let pre_hits = spans.iter().filter(|s| self.pre_plan.iter().any(|p| p.0 == s.0)).count();
        let pre_tot = self.pre_plan.len();
        self.pre_plan.clear();
        r?;
        let enq = t_gpu.elapsed();
        if let Some(cpu_t) = cpu_dur.lock().unwrap().take() {
            cpu_time = cpu_t;
            if hy_log {
                self.g.sync()?;
                eprintln!(
                    "hybrid layer {li}: n {n}, CPU {} experts on {cpu_rows} rows {:.1} ms (est {:.1}), GPU {} experts (pre {pre_hits}/{pre_tot}) enqueued {:.1} ms, done {:.1} ms (est {:.1})",
                    cpu_part.len(), cpu_t.as_secs_f64() * 1e3, est.0 * 1e3, spans.len(), enq.as_secs_f64() * 1e3, t_gpu.elapsed().as_secs_f64() * 1e3, est.1 * 1e3
                );
            }
        }
        // a layer that waited over LUMA_SLOW_LAYER_MS (default 1000) for its file-tier experts: what the
        // reader threads did (their start delay, the slowest slot wait and read or cache copy) and the system's memory
        // pressure, so a rare multi-second time to first token can be explained from the server log
        if pin_wait.as_millis() as u64 > slow_layer_ms() {
            use std::sync::atomic::Ordering::Relaxed;
            let slowest = |v: &[std::sync::atomic::AtomicU64]| v.iter().enumerate().map(|(j, x)| (x.load(Relaxed), j)).max().unwrap_or((0, 0));
            let (rd, rj) = slowest(&job_read_us);
            let (sw, sj) = slowest(&job_slot_us);
            let (st, _) = slowest(&thr_start_us);
            let n_slow = job_read_us.iter().filter(|x| x.load(Relaxed) > 100_000).count();
            let psi = std::fs::read_to_string("/proc/pressure/memory").unwrap_or_default().replace('\n', " ");
            tracing::warn!(
                layer = li,
                tokens = n,
                file_experts = file_jobs.len(),
                from_cache = pin_hits.load(Relaxed),
                wait_ms = pin_wait.as_millis() as u64,
                slowest_read_ms = rd / 1000,
                slowest_read_expert = file_jobs.get(rj).copied().unwrap_or(0),
                slowest_read_cached = job_cached.get(rj).is_some_and(|x| x.load(Relaxed)),
                reads_over_100ms = n_slow,
                slowest_slot_wait_ms = sw / 1000,
                slowest_slot_job = sj,
                reader_start_ms = st / 1000,
                memory_pressure = psi.trim(),
                "slow layer: waited for file-tier experts"
            );
        }
        self.ptimes.file_wait += pin_wait;
        self.ptimes.cpu_experts += cpu_time;
        self.ptimes.file_jobs += file_jobs.len();
        self.ptimes.cache_hits += pin_hits.load(std::sync::atomic::Ordering::Relaxed);
        if self.prof.is_some() {
            self.g.sync()?;
            let p = self.prof.as_mut().unwrap();
            *p.entry("prefill moe . gpu0 experts + cpu").or_default() += tp.elapsed().as_secs_f64();
            if pin_on() {
                // LUMA_PREFILL_PIN: the enqueueing thread's waits for the copy threads
                *p.entry("prefill moe . pinned staging wait").or_default() += pin_wait.as_secs_f64();
                // counts, not seconds: file-tier experts streamed, and those copied from the page cache
                *p.entry("prefill moe . file-tier experts streamed (count)").or_default() += file_jobs.len() as f64;
                *p.entry("prefill moe . file-tier experts from the page cache (count)").or_default() += pin_hits.load(std::sync::atomic::Ordering::Relaxed) as f64;
            }
            tp = std::time::Instant::now();
        }
        if let Some(h) = hy {
            // the CPU's sum, added after the GPU's experts: with LUMA_PF_TAIL_DMA, DMA into free pb.score then add
            // VRAM-to-VRAM instead of reading zero-copy host memory from SMs
            if compact {
                if pf_tail_dma() && pb.score.bytes >= d * 4 {
                    let chunk_r = pb.score.bytes / (d * 4);
                    let ho_all = &h.out.as_slice::<f32>()[..cpu_rows * d];
                    for c0 in (0..cpu_rows).step_by(chunk_r) {
                        let cn = chunk_r.min(cpu_rows - c0);
                        self.g.htod(pb.score.ptr, &ho_all[c0 * d..(c0 + cn) * d])?;
                        self.g.launch(self.k["add_rows"], (cn as u32, (d as u32).div_ceil(256), 1), 256, 0, &[Arg::P(a), Arg::P(pb.score.ptr), Arg::P(h.rows_dev + (c0 * 4) as u64), Arg::I(d as i32)])?;
                    }
                } else {
                    self.g.launch(self.k["add_rows"], (cpu_rows as u32, (d as u32).div_ceil(256), 1), 256, 0, &[Arg::P(a), Arg::P(h.out_dev), Arg::P(h.rows_dev), Arg::I(d as i32)])?;
                }
            } else {
                let src_ptr = if pf_tail_dma() && n * d * 4 <= pb.score.bytes {
                    self.g.htod(pb.score.ptr, &h.out.as_slice::<f32>()[..n * d])?;
                    pb.score.ptr
                } else {
                    h.out_dev
                };
                self.g.launch(self.k["add_inplace"], (((n * d) as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(a), Arg::P(src_ptr), Arg::I((n * d) as i32)])?;
            }
        }
        if use_g1 && self.prof.is_some() {
            let (g1, gp) = (self.g1.as_ref().unwrap(), self.g1p.as_ref().unwrap());
            g1.sync()?;
            let p = self.prof.as_mut().unwrap();
            *p.entry("prefill moe . gpu1 extra wait").or_default() += tp.elapsed().as_secs_f64();
            if let Some(e) = &gp.ev {
                for (i, k) in ["prefill moe . gpu1 inputs", "prefill moe . gpu1 experts", "prefill moe . gpu1 out"].into_iter().enumerate() {
                    *p.entry(k).or_default() += g1.elapsed_ms(e[i], e[i + 1])? as f64 * 1e-3;
                }
            }
            self.g.bind();
        }
        // GPU1's sum, the bf16 rounding and hc_post follow in moe_tail, pass by pass
        Ok(MoeTail { li, r0, n, g1: use_g1, round: true, queued: false, done: 0, lead: routed.map_or(n, |rows| (n - 1) / rows * rows) })
    }

    /// Finish a layer's MoE rows (GPU1's sum, a = bf16(a), hc_post) up to row `end`. The first call enqueues
    /// every pass of pb.sub rows on GPU0's side stream, after the layer's experts on the main stream: GPU1's sum is added
    /// straight from pinned host memory once GPU1 has copied that pass out. The main stream then waits only for the passes
    /// below `end`: prefill_pass calls this before each of the next layer's attention passes, which read only rows up to
    /// their own, so GPU1's copies and the tail run beside that attention. Row-wise kernels on the same rows, so the same
    /// values as one call over all rows.
    fn moe_tail(&self, pb: &PrefillBufs, t: &mut MoeTail, end: usize) -> Result<()> {
        let (d, g) = (self.m.cfg.dim, &self.g);
        if !t.queued {
            let tail_dma = pf_tail_dma();
            let has_ffn_abl = self.ablate.get(t.li).and_then(|s| s[ABL_FFN].as_ref()).filter(|_| self.ablate_on).is_some();
            g.record(pb.ev_moe, false)?;
            g.wait(pb.ev_moe, true)?;
            for (i, s0) in (0..t.n).step_by(pb.sub).enumerate() {
                let (nr, row) = (pb.sub.min(t.n - s0), t.r0 + s0);
                let a = pb.a.ptr + (row * d * 4) as u64;
                if tail_dma && nr * d * 4 <= pb.go.bytes {
                    let g1_bf16 = g1_out_bf16() && !has_ffn_abl;
                    let g1_ptr = if t.g1 {
                        let gp = self.g1p.as_ref().unwrap();
                        g.wait(gp.ev_out[i], true)?;
                        if g1_bf16 {
                            let oh = unsafe { std::slice::from_raw_parts((gp.out_host.host_ptr() as *const u16).add(s0 * d), nr * d) };
                            g.htod_side(pb.go.ptr, oh)?;
                        } else {
                            let oh = unsafe { std::slice::from_raw_parts((gp.out_host.host_ptr() as *const f32).add(s0 * d), nr * d) };
                            g.htod_side(pb.go.ptr, oh)?;
                        }
                        pb.go.ptr
                    } else {
                        0u64
                    };
                    if !has_ffn_abl {
                        let tk = if g1_bf16 && g1_ptr != 0 { self.hk("moe_tail_fused_bf16", "moe_tail_fused_bf16_hb") } else { self.hk("moe_tail_fused", "moe_tail_fused_hb") };
                        g.launch_side(
                            tk,
                            (nr as u32, 1, 1),
                            256,
                            0,
                            &[Arg::P(self.h_row(pb, row)), Arg::P(a), Arg::P(g1_ptr), Arg::P(pb.mix_f.ptr + (row * 24 * 4) as u64), Arg::I(d as i32), Arg::I(t.round as i32)],
                        )?;
                    } else {
                        if g1_ptr != 0 {
                            g.launch_side(self.k["add_inplace"], (((nr * d) as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(a), Arg::P(g1_ptr), Arg::I((nr * d) as i32)])?;
                        }
                        self.ablate_rows(t.li, ABL_FFN, a, nr, d, !t.round, true)?;
                        if t.round {
                            g.launch_side(self.k["round_bf16"], (((nr * d) as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(a), Arg::I((nr * d) as i32)])?;
                        }
                        g.launch_side(self.hk("hc_post", "hc_post_hb"), (nr as u32, 1, 1), 256, 0, &[Arg::P(self.h_row(pb, row)), Arg::P(a), Arg::P(pb.mix_f.ptr + (row * 24 * 4) as u64), Arg::I(d as i32)])?;
                    }
                } else {
                    if t.g1 {
                        let gp = self.g1p.as_ref().unwrap();
                        g.wait(gp.ev_out[i], true)?;
                        g.launch_side(self.k["add_inplace"], (((nr * d) as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(a), Arg::P(gp.out_dev + (s0 * d * 4) as u64), Arg::I((nr * d) as i32)])?;
                    }
                    // LUMA_ABLATE on the full sum, before its bf16 rounding (already rounded without `round`: re-rounded)
                    self.ablate_rows(t.li, ABL_FFN, a, nr, d, !t.round, true)?;
                    if t.round {
                        g.launch_side(self.k["round_bf16"], (((nr * d) as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(a), Arg::I((nr * d) as i32)])?;
                    }
                    g.launch_side(self.hk("hc_post", "hc_post_hb"), (nr as u32, 1, 1), 256, 0, &[Arg::P(self.h_row(pb, row)), Arg::P(a), Arg::P(pb.mix_f.ptr + (row * 24 * 4) as u64), Arg::I(d as i32)])?;
                }
                g.record(pb.ev_tail[i], true)?;
            }
            t.queued = true;
        }
        while t.done < t.n && t.r0 + t.done < end {
            g.wait(pb.ev_tail[t.done / pb.sub], false)?;
            t.done += pb.sub.min(t.n - t.done);
        }
        Ok(())
    }
}

/// A layer's MoE output still to finish (moe_tail): layer `li`'s rows r0..r0 + n, `done` of them waited for
/// by the main stream; `g1`: GPU1's sum to add, `round`: the bf16 rounding (the verify path's experts round their own
/// sum), `queued`: on the side stream
pub(crate) struct MoeTail {
    li: usize,
    r0: usize,
    n: usize,
    g1: bool,
    round: bool,
    queued: bool,
    done: usize,
    /// rows whose sums are due before the next layer's attention begins: all but GPU1's last batch under LUMA_PF_G1_EARLY
    lead: usize,
}

/// LUMA_LEND_PREFILL (read once; default 1): prefill passes add their tokens per expert to the lent tail's
/// recent counts; 0: only decode picks do
fn lend_prefill_counts() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| std::env::var("LUMA_LEND_PREFILL").map_or(true, |v| v != "0"));
    *ON
}

/// LUMA_LEND_PREFILL_TAIL (read once; default 0): when LUMA_LEND_PREFILL=0, count only the last N tokens of the
/// final prefill chunk into the lent tail's recent counts to seed the initial tail without letting long prompts dominate
fn lend_prefill_tail() -> usize {
    static N: std::sync::LazyLock<usize> = std::sync::LazyLock::new(|| std::env::var("LUMA_LEND_PREFILL_TAIL").ok().and_then(|v| v.parse().ok()).unwrap_or(0));
    *N
}
