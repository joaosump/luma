//! Decode on GPU0: the dense half of every layer on the GPU, routed experts on the CPU.
//! Step for step the same math as model.rs's reference (`ref_step`), so the two can be compared per token.

use crate::gguf::GType;
use crate::gpu::{Arg, Buf, Gpu, Kernel};
use crate::model::{Mat, Model, dot, matvec};
use crate::numerics::{round_bf16, silu};
use anyhow::{Result, bail};

mod chunks;
pub mod dspark;
mod engram_io;
mod pass;
mod prefill;
mod trade;
mod vision;
pub use pass::{PASS_T, RowPost, draft_on};
pub use prefill::PrefillBufs;
pub use vision::{VisionWeights, encode_image};
use std::collections::HashMap;

struct DMat {
    buf: Buf,
    scale: Option<Buf>,
    ty: GType,
    rows: usize,
    cols: usize,
    act_fp8: bool,
    /// Q8_0 repacked at upload: buf = int8 [rows][cols], scale = f16 [rows][cols/32] (coalesced 16-byte loads)
    q8r: bool,
    /// 6-bit dense (default; LUMA_DENSE_Q6=0 off): requantized to 6 bits (q6.rs planes): buf = lo nibbles, q6 = (hi codes, sub-scales, super-scales)
    q6: Option<(Buf, Buf, Buf)>,
    /// EXL3 mul1 dense (LUMA_DENSE_EXL3): buf = `batch` matrices of `trellis | suh | svh` (m1f_gemv_12)
    m1: Option<M1Dense>,
}

/// an EXL3 mul1 matrix of turboderp's dense half (LUMA_DENSE_EXL3=DIR, his EXL3 checkpoint): `batch`
/// matrices of `k` inputs and `n` outputs (wo_a: its 8 groups), each `trellis | suh f16 [k] | svh f16 [n]` with the
/// trellis as stored there (tile (kb, nb) at kb * n/16 + nb, little-endian u32 words)
struct M1Dense {
    k2: usize,
    batch: usize,
    k: usize,
    n: usize,
}

impl M1Dense {
    /// bytes of one matrix of the batch
    fn stride(&self) -> usize {
        crate::t16::trellis_bytes(self.k2, self.k, self.n) + 2 * self.k + 2 * self.n
    }

    /// k-splits of a launch of `batch` such matrices: about M1_BLOCKS blocks in all (LUMA_DENSE_EXL3_BLOCKS), at most
    /// one per 256 inputs
    fn splits(&self, batch: usize) -> usize {
        static TARGET: std::sync::LazyLock<usize> =
            std::sync::LazyLock::new(|| std::env::var("LUMA_DENSE_EXL3_BLOCKS").ok().and_then(|s| s.parse().ok()).unwrap_or(M1_BLOCKS));
        TARGET.div_ceil(self.n / 128 * batch).clamp(1, self.k / 256)
    }
}

/// the EXL3 dense GEMV's blocks per launch (m1f_bench on the RTX 3090)
const M1_BLOCKS: usize = 1280;
/// m1f_gemv scratch per stream: partial sums (bytes of f32) and per-block counters (u32 count)
const M1_PART: usize = 1 << 20;
const M1_CNT: usize = 1024;

/// the EXL3 tensors (turboderp's names) holding a GGUF dense matrix, for LUMA_DENSE_EXL3
fn exl3_dense_keys(name: &str) -> Option<Vec<String>> {
    if name == "output.weight" {
        return Some(vec!["head".into()]);
    }
    let rest = name.strip_prefix("blk.")?;
    let (l, t) = rest.split_once('.')?;
    let p = format!("layers.{l}.");
    let one = |s: &str| Some(vec![format!("{p}{s}")]);
    match t {
        "attn_q_a.weight" => one("attn.wq_a"),
        "attn_q_b.weight" => one("attn.wq_b"),
        "attn_kv.weight" => one("attn.wkv"),
        "attn_output_a.weight" => Some((0..8).map(|g| format!("{p}attn.wo_a.slice.{g}")).collect()),
        "attn_output_b.weight" => one("attn.wo_b"),
        "ffn_gate_shexp.weight" => one("ffn.shared_experts.w1"),
        "ffn_up_shexp.weight" => one("ffn.shared_experts.w3"),
        "ffn_down_shexp.weight" => one("ffn.shared_experts.w2"),
        _ => None,
    }
}

/// upload the EXL3 matrices `keys` of `st` in place of the GGUF matrix `w` (same inputs, outputs batched)
fn up_m1(g: &Gpu, st: &crate::safetensors::SafeTensors, keys: &[String], w: &Mat) -> Result<DMat> {
    let mut blob: Vec<u8> = vec![];
    let (mut k2, mut kk, mut nn) = (0, 0, 0);
    for key in keys {
        let tr = st.get(&format!("{key}.trellis"))?;
        anyhow::ensure!(tr.dtype == "I16" && tr.shape.len() == 3 && tr.shape[2] % 8 == 0, "{key}: trellis {} {:?}", tr.dtype, tr.shape);
        let (k, n, kb2) = (16 * tr.shape[0], 16 * tr.shape[1], tr.shape[2] / 8);
        let mul1 = st.bytes(st.get(&format!("{key}.mul1"))?);
        anyhow::ensure!(mul1.len() == 4 && u32::from_le_bytes(mul1.try_into()?) == crate::t16::MUL1, "{key}: not the mul1 codebook");
        let (suh, svh) = (st.bytes(st.get(&format!("{key}.suh"))?), st.bytes(st.get(&format!("{key}.svh"))?));
        anyhow::ensure!(suh.len() == 2 * k && svh.len() == 2 * n, "{key}: suh / svh sizes");
        anyhow::ensure!(kb2 == 10 || kb2 == 12, "{key}: K2 {kb2} (only 5-bit K2=10 and 6-bit K2=12 EXL3 dense halves are supported)");
        anyhow::ensure!(blob.is_empty() || (k, n, kb2) == (kk, nn, k2), "{key}: the batch's shapes differ");
        (k2, kk, nn) = (kb2, k, n);
        blob.extend_from_slice(st.bytes(tr));
        blob.extend_from_slice(suh);
        blob.extend_from_slice(svh);
    }
    let batch = keys.len();
    anyhow::ensure!(kk == w.cols && nn * batch == w.rows, "{}: EXL3 {kk} x {nn} x {batch} for GGUF {} x {}", w.name, w.cols, w.rows);
    anyhow::ensure!(kk % 256 == 0 && nn % 128 == 0, "{}: {kk} x {nn} is not a multiple of 256 x 128", w.name);
    Ok(DMat { buf: g.upload(&blob)?, scale: None, ty: w.ty, rows: w.rows, cols: w.cols, act_fp8: false, q8r: false, q6: None, m1: Some(M1Dense { k2, batch, k: kk, n: nn }) })
}

impl DMat {
    /// (weight pointer, scale pointer, dequant type id) for rows starting at r0
    fn ptrs(&self, r0: usize) -> (u64, u64, i32) {
        if self.q8r {
            return (self.buf.ptr + (r0 * self.cols) as u64, self.scale.as_ref().unwrap().ptr + (r0 * (self.cols / 32) * 2) as u64, 1008);
        }
        let rb = self.ty.row_bytes(self.cols);
        let sp = self.scale.as_ref().map_or(0, |s| s.ptr + (r0 / 32 * (self.cols / 32)) as u64);
        let id = if self.ty == GType::Fp8B32 { 1000 } else { self.ty as u32 as i32 };
        (self.buf.ptr + (r0 * rb) as u64, sp, id)
    }

    /// the device regions the GEMV reads: (pointer, bytes)
    fn regions(&self) -> impl Iterator<Item = (u64, usize)> + '_ {
        let q6 = self.q6.as_ref().map(|(a, b, c)| [a, b, c]);
        std::iter::once(&self.buf).chain(self.scale.as_ref()).chain(q6.into_iter().flatten()).map(|b| (b.ptr, b.bytes))
    }
}

/// LUMA_VRAM_LOG=1: the device memory each load stage takes (cuMemGetInfo deltas, allocator rounding
/// included), with the named buffers' bytes inside it
struct VramLog {
    on: bool,
    used: usize,
}

impl VramLog {
    fn new(g: &Gpu) -> Result<VramLog> {
        let mut v = VramLog { on: std::env::var_os("LUMA_VRAM_LOG").is_some(), used: 0 };
        v.stage(g, "CUDA context + kernels", &[])?;
        Ok(v)
    }

    fn stage(&mut self, g: &Gpu, what: &str, parts: &[(&str, usize)]) -> Result<()> {
        if !self.on {
            return Ok(());
        }
        let (free, total) = g.mem_info()?;
        let used = total - free;
        let delta = used as i64 - self.used as i64;
        self.used = used;
        let mut s = format!("vram: {what}: {:.1} MB", delta as f64 / 1e6);
        if !parts.is_empty() {
            let named: usize = parts.iter().map(|p| p.1).sum();
            s += " =";
            for (n, b) in parts {
                s += &format!(" {n} {:.1} +", *b as f64 / 1e6);
            }
            s += &format!(" rest {:.1}", (delta - named as i64) as f64 / 1e6);
        }
        eprintln!("{s} (used {:.3} GB, free {:.3} GB)", used as f64 / 1e9, free as f64 / 1e9);
        Ok(())
    }
}

/// Q8_0 blocks -> (int8 [rows][k], f16 bits [rows][k/32])
fn repack_q8(raw: &[u8], rows: usize, k: usize) -> (Vec<u8>, Vec<u8>) {
    let nb = k / 32;
    let mut qs = vec![0u8; rows * k];
    let mut d = vec![0u8; rows * nb * 2];
    for b in 0..rows * nb {
        let blk = &raw[b * 34..b * 34 + 34];
        d[2 * b..2 * b + 2].copy_from_slice(&blk[..2]);
        qs[b * 32..b * 32 + 32].copy_from_slice(&blk[2..]);
    }
    (qs, d)
}

struct DLayer {
    q_a: DMat,
    q_a_norm: Buf,
    q_b: DMat,
    kv: DMat,
    kv_norm: Buf,
    o_a: DMat,
    o_b: DMat,
    sinks: Buf,
    attn_norm: Buf,
    ffn_norm: Buf,
    comp_kv: Option<DMat>,
    comp_gate: Option<DMat>,
    comp_norm: Option<Buf>,
    idx_q_b: Option<DMat>,
    idx_proj: Option<DMat>,
    idx_k: Option<DMat>,
    idx_k_norm: Option<Buf>,
    hc_attn: (DMat, Buf, Buf), // fn (f16), scale, base
    hc_ffn: (DMat, Buf, Buf),
    gate_w: DMat,
    gate_bias: Buf,
    gate_bias_vl: Option<Buf>,
    sh_gate: DMat,
    sh_up: DMat,
    sh_down: DMat,
    engram_kv: Option<DMat>,
    engram_qk: Option<Buf>,
    // caches
    window: Buf,       // bf16 [W][hd]
    /// packed FP4 rows [max/ratio][comp_row_bytes(hd)] (kv source layers): E2M1 codes + E4M3 scales per 16,
    /// written by store_fp4_e4m3, the exact fake_fp4(16, E4M3) values (bf16 [max/ratio][hd] before: 3.6x the bytes)
    comp_cache: Option<Buf>,
    /// index keys (kv source layers) for the int8 tensor-core indexer: MXFP4 codes [max/ratio][idx_dim] i8 + units
    /// [..][idx_dim/32] f32, written as each key is stored (no bf16 key cache)
    idx_codes: Option<(Buf, Buf)>,
    comp_state: Option<(Buf, Buf)>, // kv_state, score_state f32 [ratio][hd]
    n_comp: usize,
    n_idx: usize,
}

pub struct GpuModel<'m> {
    pub m: &'m Model,
    pub g: Gpu,
    k: HashMap<&'static str, Kernel>,
    layers: Vec<DLayer>,
    head: DMat,
    out_norm: Buf,
    freqs: (Buf, Buf),
    /// EXL3 dense (LUMA_DENSE_EXL3): m1f_gemv scratch (partial sums, zeroed counters) for the main and the
    /// aux stream; empty without it
    m1s: Vec<(Buf, Buf)>,
    /// several-row EXL3 GEMV scratch: views of `attn_part` for the partial sums and `m1s` for the counters (`pass_setup`)
    m1r: Option<[(Buf, Buf); 2]>,
    /// several-token passes (pass.rs): their buffers, None without them; the last one until its `pass_commit`; its
    /// tokens; its picks, which the CPU worker leaves for `pass_commit` to count
    pass: Option<pass::Pass>,
    pass_undo: Option<pass::Undo>,
    pass_rows: usize,
    pass_picks: std::sync::Arc<crate::handoff::PassPicks>,
    /// LUMA_DSPARK (gpumodel/dspark.rs)
    ds: Option<dspark::Dspark>,
    // work buffers (T = 1)
    h: Buf,
    x: Buf,
    a: Buf,
    qr: Buf,
    q: Buf,
    kvv: Buf,
    o: Buf,
    r: Buf,
    mix_a: Buf,
    mix_f: Buf,
    /// LUMA_DEFER: each layer's ffn output weights (mix_f[4..8]) by layer parity ([2][4] f32), for its deferred experts'
    /// injection one layer later (combine_defer)
    dpost: Buf,
    router_cnt: Buf,
    tmp: Buf,
    tmp2: Buf,
    iq: Buf,
    /// iq as MXFP4 codes + units (the int8 indexer)
    iq_codes: (Buf, Buf),
    iw: Buf,
    score: Buf,
    /// split-K attention partials [8 tokens][ATTN_SPLITS tiles][heads][head_dim + 2] f32; also backs `pass` (`pass_setup`)
    attn_part: Buf,
    comp_idx: Buf,
    logits: Buf,
    lat: Buf,
    actq: Buf,
    pub pos: usize,
    max_ctx: usize,
    comp_src: usize,
    idxk_src: usize,
    candidates: Vec<bool>,
    engram_hist: Vec<i64>,
    /// the next prompt chunk's Engram rows, gathering on a helper thread (prefill.rs)
    pub(crate) engram_job: Option<prefill::EngramJob>,
    /// LUMA_PF_CHUNK_ADAPT: the part of a prompt being read, and the slab bytes of prefill buffers by (rows, score positions,
    /// bf16 rows)
    chunk_plan: chunks::Plan,
    /// LUMA_TRADE
    trade: Option<trade::Trader>,
    chunk_bytes: HashMap<(usize, usize, bool), usize>,
    /// the tokens of the chunk after the next prefill_chunk call: its Engram rows are gathered during that call
    pub engram_lookahead: Vec<u32>,
    /// the next chunk is its prompt's first, whose rows may run ahead of their Engram reads (`prefill::run_ahead`)
    first_chunk: bool,
    /// The next prefill resumes at a chunk end of another prompt's (a mid-prompt checkpoint): its first chunk then runs as the
    /// later chunk it was there, in one piece
    pub mid_prompt: bool,
    /// routed experts on the CPU pool (GSQ block types); None = reference matvec (FP4 checkpoint)
    cpu_moe: Option<crate::cpu::moe::CpuMoe>,
    /// seconds spent in CPU experts / everything else, for profiling
    pub t_experts: f64,
    /// experts resident on GPU0 / on GPU1 (its own context)
    exp0: Option<crate::experts::GpuExperts>,
    g1: Option<Gpu>,
    exp1: Option<crate::experts::GpuExperts>,
    /// LUMA_G1_SPLIT (one-token decode): this layer's two GPU1 type pairs run on GPU1's two streams, each sum in its own
    /// row of GPU1's slot (set by step_layer for the layer it enqueues)
    g1_split_layer: bool,
    /// LUMA_G1_SPIN: GPU1's spin_wait kernel (None: cuStreamWaitValue32)
    g1_spin: Option<crate::gpu::Kernel>,
    /// LUMA_G1_SPIN: `route_fetch`, and GPU1's copy of a layer's picks, weights and expert inputs
    g1_fetch: Option<(crate::gpu::Kernel, Buf)>,
    out0: Buf,
    /// per-token constants (window slots, visible compressed rows per ratio), uploaded once per token
    tokp: Buf,
    tokp_host: crate::gpu::HostBuf,
    /// pinned per-step staging: the logits ([vocab] f32, downloaded by DMA), then the token's h rows
    /// ([hc][dim]) and layer 0's pre mix ([24]), uploaded in stream order
    step_host: crate::gpu::HostBuf,
    /// pinned staging for `step_topk` / `step_topk_sum` / `step_sample_full` (LUMA_GPU_TOPK / LUMA_GPU_SAMPLE):
    /// 128 vals (f32), 128 ids (i32), 1 non_finite flag (i32), 4 B pad, 1 sum_exp (f64) = 1,040 B
    topk_host: crate::gpu::HostBuf,
    topk: crate::topk::TopK,
    /// the decode indexer's top-k scratch (one row; prefill's SUB-row one is in PrefillBufs, so the lent
    /// tail borrows it between prompts)
    step_scratch: Buf,
    keep: Buf,
    /// the other server decode slots' state (None at the current slot's index; empty with one slot), and
    /// the current slot
    lanes: Vec<Option<Lane>>,
    lane: usize,
    topk_k: usize,
    /// sync-free expert handoff (GGUF models): mapped exchange buffer, CPU worker thread, sequence base
    xch: Option<std::sync::Arc<crate::handoff::Xch>>,
    worker: Option<crate::handoff::CpuWorker>,
    arena: Option<&'static crate::experts::Arena>,
    /// LUMA_LANE (handoff::lane): the lane's device scratch: its plan's copy (64 B), then the activations' pair words
    /// [2][dim / 2], scales [2][dim / 256] and sums [2][dim / 256]
    gpu_lane: Option<Buf>,
    /// LUMA_LANE_DPLAN: static arena address table [L*E*3] u64 and blocks table [8] u32 on GPU0
    lane_tab: Option<(Buf, Buf)>,
    /// reads each step's Engram rows into eng_host (declared first: dropped, i.e. stopped, before it)
    eng_io: Option<engram_io::EngramReader>,
    /// pinned staging for this token's Engram rows ([engram layer][rows][dim] f32); the pass, dropped
    /// before this mapping, takes the unused tail at load
    eng_host: crate::gpu::HostBuf,
    /// per engram layer: its rows on the device, their projection, and the side-stream event behind it
    eng_rows: Buf,
    eng_kv: Buf,
    eng_ev: Vec<crate::gpu::Event>,
    /// decode work on the aux stream: it waits for the main stream (fork), the main stream for the hc
    /// mixes (mix) and the attention's KV branch (kv), which waits for the main stream's qr (qr), or on the index
    /// layers with LUMA_IDX_QFIRST for the indexer's query codes the main stream computed from qr (iq)
    ev_fork: crate::gpu::Event,
    ev_mix: crate::gpu::Event,
    ev_qr: crate::gpu::Event,
    ev_iq: crate::gpu::Event,
    ev_kv: crate::gpu::Event,
    /// LUMA_ROUTE_BIAS=x: per-layer selection bonus x for GPU-resident experts ([layers][E] f32), off by default
    bonus: Option<Buf>,
    /// the prefill buffers while no prompt runs (callers take them: `take_pb`); None while LUMA_LEND has
    /// lent their VRAM to the expert tail
    pub pb: Option<PrefillBufs>,
    /// LUMA_LEND: the slab `pb` (and then the lent tail) is carved from (Gpu::with_carve), so handing the
    /// VRAM back and forth frees and allocates nothing; None without LUMA_LEND (or with LUMA_LEND_SLAB=0)
    pb_slab: Option<Buf>,
    /// LUMA_LEND's state (None: off)
    lend: Option<Lend>,
    /// LUMA_KV_ELASTIC=1: VmRange-backed KV caches + prefill slab sharing physical granules (dropped after views)
    elastic_kv: Option<ElasticKv>,
    /// LUMA_G1_LEND: GPU1's idle prefill buffer slab lent to GPU1 experts between prompts
    g1_lend: Option<G1Lend>,
    /// image spans of the current prompt: (first position, span rows [len][dim] f32)
    pub images: Vec<(usize, Vec<f32>)>,
    /// image rows of the chunk being prefilled, chunk-local [lo, hi)
    img_rows: Vec<(usize, usize)>,
    /// LUMA_PF_H_BF16: the current prefill pass keeps `pb.h` as bf16; and whether it is on and the embedding table allows it
    pf_hb: bool,
    embed_bf16: bool,
    /// LUMA_PF_G1_EARLY: the arena experts GPU1 streams for the prefill layer under way
    g1_pick: Vec<usize>,
    /// LUMA_PF_IDX_FP4 on a GPU of compute capability 12.0: mxfp4_pack and the prefill indexer's kernel (sm120a.cu)
    idx_fp4: Option<(crate::gpu::Kernel, crate::gpu::Kernel)>,
    skip_experts: bool,
    prof_host: bool,
    /// a non-finite logit was reported once (step)
    warned_nan: bool,
    /// hybrid small-turn prefill (prefill.rs prefill_moe); None without an arena or with LUMA_HYBRID=0
    hybrid: Option<Box<prefill::Hybrid>>,
    /// LUMA_ROUTE_EARLY: the prefill routing's pinned host copy (sel, wts) and the event after its copy (prefill.rs
    /// prefill_moe; made at the first prefill, grown with the chunk)
    route_host: Option<(crate::gpu::HostBuf, crate::gpu::HostBuf, crate::gpu::Event)>,
    /// LUMA_EMBED_PIN: a prefill chunk's pinned host-side inputs (prefill.rs ChunkIn; made at the first chunk of 1,024
    /// tokens or more)
    chunk_in: Option<prefill::ChunkIn>,
    /// LUMA_PREFILL_PRESTAGE=1: the copy stream of prefill's prestaged experts, and the current layer's
    /// prestage plan (expert, device base, event slot) that prefill_moe takes them from (prefill.rs prestage)
    pre_stream: Option<crate::gpu::BgStream>,
    /// LUMA_PREFILL_DQ_AHEAD=1: the stream prefill_moe dequantizes the next expert on (prefill.rs)
    dq_stream: Option<crate::gpu::BgStream>,
    /// LUMA_PREFILL_GU_PAR=1: the stream prefill's up GEMM runs on beside the gate's (prefill.rs)
    gu_stream: Option<crate::gpu::BgStream>,
    pre_plan: Vec<(usize, u64, usize)>,
    /// some of them are in the staging buffers
    pre_estage: bool,
    /// they were chosen by `route_ahead`'s guess
    pre_guess: bool,
    /// the layer `route_ahead` guessed picks of, where they are in `route_host` and how many, and the event behind their copy
    ahead: std::cell::Cell<Option<(usize, usize, usize)>>,
    ev_ahead: crate::gpu::Event,
    /// Per-layer non-GPU0/non-GPU1 arena expert order (hottest first from --rank), used by prestage_slab.
    pre_order: Vec<Vec<usize>>,
    /// LUMA_PREFILL_PIN (default on): pinned host slots the file-tier experts of a prefill layer are staged through
    pin: Option<prefill::PinStage>,
    g1p: Option<prefill::Gpu1Prefill>,
    xch_dev: (u64, u64),
    seq_base: u32,
    pub n_routed: [usize; 3], // routed expert evaluations served by GPU0, GPU1, CPU
    /// LUMA_EVPROF=1: timed events per decode layer on GPU0 ([layer][EV_N]) and GPU1 ([layer][2]); ms sums per stage
    ev0: Vec<crate::gpu::Event>,
    ev1: Vec<crate::gpu::Event>,
    pub evprof: Option<std::collections::BTreeMap<&'static str, f64>>,
    spin_wait: bool,
    /// lookahead (default; LUMA_LOOKAHEAD=0 off): publish the next layer's predicted picks for the CPU worker's prefetch (handoff.rs)
    lookahead: bool,
    /// LUMA_ROUTER_PAR (default; =0 off): the router's top-k on one thread per expert (router_topk_par /
    /// router_publish_par) instead of one warp (router_topk / router_publish); the same picks and weights, bit for bit
    router_par: bool,
    /// LUMA_FUSE_TAIL (default; =0 off): fused decode tail kernels (`ablate_post_pre_norm`, `router_publish_par_nox`,
    /// `combine_post_pre_mb`, `combine_defer_post_pre_mb`), bit-exact
    fuse_tail: bool,
    /// LUMA_STEP_OPT (default; =0 off): step-boundary host cuts (single-pass argmax+non-finite, zero-copy step_slice
    /// in server/real.rs, pre-uploaded next-step tokp & mix_f), bit-exact
    step_opt: bool,
    /// LUMA_GPU_TOPK (default; =0 off): GPU top-128 logits + non-finite flag (`step_topk`), avoiding the 517 KiB
    /// full-vocab D2H + host scan when no per-token penalties or logprobs are active (bit-exact)
    gpu_topk: bool,
    /// LUMA_GPU_SAMPLE (default; =0 off): GPU full-vocab categorical sampling (`step_sample_full`) and GPU top-128
    /// + full-vocab exp-sum nucleus sampling (`step_topk_sum`) for `top_k == 0, temperature > 0`
    gpu_sample: bool,
    /// position for which `tokp` and layer-0 `mix_f` are already uploaded on the GPU (usize::MAX = none)
    tokp_ready_pos: usize,
    /// LUMA_DEFER=R set: one-token decode passes defer the CPU's experts ranked R or lower by one layer (handoff::defer)
    defer: bool,
    /// LUMA_ABLATE=FILE: per layer, the ablation vectors v = sqrt(s) r of the attention output, the FFN output
    /// (shared + routed experts) and the Engram value (ABL_ATTN / ABL_FFN / ABL_ENGRAM); empty without it (`load_ablate`)
    ablate: Vec<[Option<Buf>; 3]>,
    /// LUMA_LOOKAHEAD2 (handoff::lookahead2, one slot): scratch for the second prediction
    /// (the next layer's input copy, its router logits, its picks), the event its stream waits on (the copy) and
    /// the one the main stream waits on before the next copy (the scratch read), on a stream of its own
    la2: Option<(Buf, crate::gpu::Event, crate::gpu::Event, crate::gpu::BgStream)>,
    /// [pred] LUMA_LOOKAHEAD_P: the lookahead's low-rank router correction (LaPred)
    la_pred: Option<LaPred>,
    /// LUMA_L0_PRED (handoff::l0_pred, one slot): the same for layer 0's prediction from the token's
    /// embedding (`l0_predict`)
    l0p: Option<(Buf, crate::gpu::Event, crate::gpu::Event, crate::gpu::BgStream)>,
    /// LUMA_L2PF_LD (default on; 0: the cp.async.bulk hints on the aux stream): `l2_prefetch_attn` reads the next
    /// layer's attention weights with real loads (l2_prefetch_ld) on this low-priority stream, ordered after the main
    /// stream's work by the event; nothing waits for it
    l2pf_ld: Option<(crate::gpu::Event, crate::gpu::BgStream)>,
    /// this slot's prefill and decode apply `ablate` (`set_ablate`, the server's per-request switch; default
    /// on); off, `ablate_rows` launches nothing, as without LUMA_ABLATE
    ablate_on: bool,
    /// LUMA_PROF=1: seconds per section (synchronizing after each), summed over steps
    pub prof: Option<std::collections::BTreeMap<&'static str, f64>>,
    /// prompt tokens prefilled, summed over every `prefill` call (the server dashboard's progress and
    /// prefill speed); added layer by layer over each pass's full-width layers
    pub progress: Option<std::sync::Arc<std::sync::atomic::AtomicU64>>,
    /// the placement fnv printed at load (0 without GPU experts), for the server dashboard
    pub placement_fnv: u64,
    /// the prefill's host-side times since the server last took them (its per-request timing line)
    pub ptimes: prefill::PrefillTimes,
}

/// Where routed experts live besides the CPU.
#[derive(Clone, Debug)]
pub struct Placement {
    /// < 0: everything GPU0 has free after the dense half, caches and prefill buffers, minus `-gpu0_gb` GB of headroom
    pub gpu0_gb: f64,
    pub gpu1_gb: f64,
    /// CPU experts copied into a hugepage RAM arena (the rest stay in the mmapped file)
    pub arena_gb: f64,
    /// prefill chunk (tokens per pass); 0 = one-token passes (the buffers are still made, their indexer rows as long as
    /// the context)
    pub prefill_chunk: usize,
    /// expert hotness ranking (rank.json: [[layer, expert, tokens], ...] hottest first); GPUs take the hottest,
    /// then the arena, the coldest stay in the file. None = layer-major round robin.
    pub rank: Option<std::path::PathBuf>,
    /// server decode slots (`luma-server --slots`): sequences that decode at the same time, each with its own
    /// caches and step state (`Lane`), allocated before the experts take the rest of VRAM; 1 = the single sequence
    pub slots: usize,
}

/// LUMA_LEND=1 (=sync: wait for the upload): between prompts the prefill buffers' VRAM (~4.3 GB at a
/// 16K chunk, 512K context) holds more routed experts for decode, the next ones in placement order after the GPU0 store
/// (also in the arena, which they are uploaded from on a background stream; the arena and the file set stay as without
/// it). A prompt takes the buffers back first (`take_pb`): its prefill runs at the placement without the tail, the
/// first decode step after it lends them again and decode switches the tail on once its upload is done.
/// LUMA_PF_CHUNK_ADAPT (Class A, default 0 = off): when > --chunk and a prompt has more than --chunk tokens,
/// dynamically carve larger prefill buffers (up to this many tokens) inside the existing elastic-KV `pb_slab`
/// using a prompt-sized `score_ctx`, keeping all static GPU0 experts and zero-NVMe placement intact while falling
/// back to --chunk automatically whenever the slab cannot fit.
pub(crate) fn pf_chunk_adapt() -> usize {
    static V: std::sync::LazyLock<usize> = std::sync::LazyLock::new(|| {
        std::env::var("LUMA_PF_CHUNK_ADAPT").ok().and_then(|v| v.parse().ok()).unwrap_or(0)
    });
    *V
}

/// GPU1's prefill batches (Gpu1Prefill::batch, slots) for chunks of up to `tmax` rows: the whole chunk of `--chunk` rows
/// (`base`) in one slot; with LUMA_PF_CHUNK_ADAPT's longer ones at most LUMA_PF_G1_ROWS, and three quarters of a chunk (two
/// slots of f16 rows and one of f32 sums: as much VRAM as a whole chunk's rows and sums)
fn g1_batch_rows(tmax: usize, base: usize, sub: usize) -> (usize, usize) {
    if tmax <= base { (tmax, 1) } else { ((tmax * 3 / 4).min(prefill::pf_g1_rows()).next_multiple_of(sub), 2) }
}

struct Lend {
    /// LUMA_LEND_DECAY=F (default 0.5): the share of the recent picks left at every re-pick
    decay: f64,
    /// whose experts a tail may take: a candidate that LUMA_TRADE put into a store is none
    on_cpu: std::sync::Arc<crate::handoff::OnCpu>,
    /// the tail: (layer, expert) in placement order
    items: Vec<(usize, usize)>,
    flag: std::sync::Arc<crate::handoff::Lent>,
    bg: crate::gpu::BgStream,
    sync: bool,
    /// PrefillBufs::new's chunk, to allocate them again
    tmax: usize,
    /// the prefill buffers (views of GpuModel::pb_slab) while the tail holds their VRAM: given back as they are by
    /// `take_pb`
    parked: Option<PrefillBufs>,
    /// original base-chunk PrefillBufs parked while an adaptive larger chunk is carved in pb_slab
    adapt_saved: Option<PrefillBufs>,
    /// when the current tail's upload was enqueued (for LUMA_VRAM_LOG)
    t0: Option<std::time::Instant>,
    /// LUMA_LEND_ON=N (default 16; 0 = as soon as the upload is done, timing-dependent): the tail switches
    /// on before the N-th decode step after the one that began its upload, waiting for the upload if it is not done, so
    /// the same tokens give the same outputs run to run
    on_after: usize,
    /// decode steps since the tail's upload began
    steps: usize,
    /// LUMA_LEND_FEED=N (default 256): tail matrices enqueued per decode step, after the step itself is
    /// enqueued (the host waits for the step then anyway), so the ~1,500 copy / repack enqueues stay off the step's path
    feed: usize,
    /// LUMA_LEND_ADAPT: every expert the tail could hold, in placement order, with its bytes; the tail's
    /// VRAM budget
    cands: Vec<((usize, usize), usize)>,
    cap: usize,
    /// LUMA_LEND_RESELECT=N (default 0 = off; needs the slab): after N decode steps with the tail on, the
    /// tail is dropped and picked again (from the picks since, under LUMA_LEND_ADAPT): long generations and evals
    reselect: usize,
    /// decode steps since the tail switched on
    on_steps: usize,
    /// [wild] LUMA_LEND_SWAP=1: RESELECT re-picks incrementally (`tail_swap_begin`): the tail stays on, only the experts
    /// that change are uploaded (into the regions the leaving ones free), switched in at LUMA_LEND_ON's step (`post`)
    swap: bool,
    /// LUMA_LEND_KEEP=N (default 0 = off): a prompt of at most N new tokens (no image) keeps the tail on
    /// (`take_pb_for`)
    keep_max: usize,
    /// the tail-buffer region (start, bytes) a short prompt's prefill buffers took: given back by the next `lend_poll`
    kept: Option<(u64, usize)>,
    /// decode steps since an incremental re-pick began (after a short prompt, or LUMA_LEND_SWAP's RESELECT): switched in
    /// at LUMA_LEND_ON's step, as the whole tail is after a long prompt
    post: Option<usize>,
    /// LUMA_LEND_DEFRAG=1: coalesced best-fit decreasing allocator with adjacent-cold eviction on swap
    defrag: bool,
    /// LUMA_LEND_FIRST=N: initial reselect interval after a cold prompt (doubles toward `reselect` after each swap)
    first_reselect: usize,
    /// active reselect interval for the current generation
    cur_reselect: usize,
    /// LUMA_LEND_HYST=X: score multiplier for experts already resident in the tail (reduces churn)
    hyst: f64,
    /// LUMA_LEND_SWAP_ON=N: switch incremental swap in at step N (0 = use `on_after`)
    swap_on: usize,
}

struct KvVmBuf {
    ratio: usize,
    row_bytes: usize,
    vm: crate::gpu::VmRange,
    mapped: usize,
}

impl KvVmBuf {
    /// granules that hold `pos` positions
    fn granules(&self, pos: usize, gran: usize) -> usize {
        let rows = (pos / self.ratio + 1).min(self.vm.bytes / self.row_bytes);
        (rows * self.row_bytes).div_ceil(gran).min(self.vm.len())
    }
}

/// LUMA_KV_ELASTIC=1: slot-0 compressed KV and indexer key buffers (`comp_cache`, `idx_codes`) backed by reserved
/// `VmRange`s whose unused physical granules are mapped onto the top of `pb_slab` (also a `VmRange`), lending ~1.05 GB
/// of unused 1M KV capacity to the expert tail at short/medium contexts while preserving full `max_ctx`.
struct ElasticKv {
    gran: usize,
    pb_base_grans: usize,
    pb_vm: crate::gpu::VmRange,
    kv: Vec<KvVmBuf>,
    next_grow_pos: usize,
    margin: usize,
}

/// LUMA_G1_LEND: GPU1's idle prefill buffers (~870 MB) carved from `slab` and lent to GPU1 experts between prompts.
struct G1Lend {
    on_cpu: std::sync::Arc<crate::handoff::OnCpu>,
    slab: Buf,
    parked: Option<prefill::Gpu1Prefill>,
    bg: crate::gpu::BgStream,
    cands: Vec<((usize, usize), usize)>,
    cap: usize,
    adapt: bool,
    defrag: bool,
    hyst: f64,
    /// GPU0 device bitmask (`(n_layers * n_experts).div_ceil(32)` u32s) read by `lane_plan_gpu` when `mask_active`
    g0_mask_buf: Buf,
    g0_mask_host: Vec<u32>,
    mask_active: bool,
    on_after: usize,
    swap_on: usize,
    steps: usize,
    post: Option<usize>,
    /// LUMA_LEND_KEEP: buffers for short prompts (rows ascending) at the slab's end, each with its first address, and which
    /// of them is `g1p` now: only the tail's experts there leave for such a prompt
    short: Vec<(Option<prefill::Gpu1Prefill>, u64)>,
    used: Option<usize>,
}

impl G1Lend {
    fn sync_mask(&mut self, g0: &Gpu, ne: usize, items: &[(usize, usize)], flag: &crate::handoff::Lent) -> Result<()> {
        use std::sync::atomic::Ordering::Relaxed;
        for row in &flag.mask1 {
            for v in row {
                v.store(false, Relaxed);
            }
        }
        self.g0_mask_host.fill(0);
        for &(l, e) in items {
            flag.mask1[l][e].store(true, Relaxed);
            let idx = l * ne + e;
            self.g0_mask_host[idx >> 5] |= 1u32 << (idx & 31);
        }
        g0.htod_sync(self.g0_mask_buf.ptr, &self.g0_mask_host)
    }

    fn patch_mask(&mut self, g0: &Gpu, ne: usize, set: &[(usize, usize)], clear: &[(usize, usize)], flag: &crate::handoff::Lent) -> Result<()> {
        use std::sync::atomic::Ordering::{Relaxed, SeqCst};
        let was_on = flag.on1.load(Relaxed);
        flag.on1.store(false, SeqCst);
        for &(l, e) in clear {
            flag.mask1[l][e].store(false, Relaxed);
            let idx = l * ne + e;
            self.g0_mask_host[idx >> 5] &= !(1u32 << (idx & 31));
        }
        for &(l, e) in set {
            flag.mask1[l][e].store(true, Relaxed);
            let idx = l * ne + e;
            self.g0_mask_host[idx >> 5] |= 1u32 << (idx & 31);
        }
        g0.htod_sync(self.g0_mask_buf.ptr, &self.g0_mask_host)?;
        if was_on {
            flag.on1.store(true, SeqCst);
        }
        Ok(())
    }

    #[allow(clippy::type_complexity)]
    fn choose(&self, n_layers: usize, n_experts: usize, recent: &[std::sync::atomic::AtomicU32], cur: Option<&std::collections::HashSet<(usize, usize)>>, exclude: &std::collections::HashSet<(usize, usize)>) -> (Vec<(usize, usize)>, Vec<f64>) {
        let recent = if self.adapt { recent } else { &[] };
        choose_tail(&self.cands, self.cap, recent, (n_layers, n_experts), self.hyst, cur, |k| !exclude.contains(&k) && self.on_cpu.get(k.0, k.1))
    }
}

impl Lend {
    /// LUMA_LEND_ADAPT: the next tail, the experts with the largest share of their layer's recent picks
    /// (decode picks and, unless LUMA_LEND_PREFILL=0, prefill tokens since the last pick, halved at every pick), ties
    /// and the rest in placement order, as many as fit the budget; without counts (or adapt off) the static tail. Clears
    /// and sets `mask`; the tail must be off.
    fn pick(&mut self, n_layers: usize, n_experts: usize, decay: bool) -> Vec<(usize, usize)> {
        use std::sync::atomic::Ordering::Relaxed;
        let (items, _) = self.choose_inner(n_layers, n_experts, None, None, decay);
        for row in &self.flag.mask {
            for v in row {
                v.store(false, Relaxed);
            }
        }
        for &(l, e) in &items {
            self.flag.mask[l][e].store(true, Relaxed);
        }
        items
    }

    fn decay_recent(&self) {
        use std::sync::atomic::Ordering::Relaxed;
        for v in self.flag.recent.iter() {
            v.store((v.load(Relaxed) as f64 * self.decay) as u32, Relaxed);
        }
    }

    /// [wild] the next tail in priority order (`pick` without the mask), and `choose_tail`'s scores
    fn choose_inner(&mut self, n_layers: usize, n_experts: usize, cur: Option<&std::collections::HashSet<(usize, usize)>>, exclude: Option<&std::collections::HashSet<(usize, usize)>>, decay: bool) -> (Vec<(usize, usize)>, Vec<f64>) {
        if self.flag.recent.is_empty() {
            return (self.items.clone(), vec![0.0; n_layers * n_experts]);
        }
        let r = choose_tail(&self.cands, self.cap, &self.flag.recent, (n_layers, n_experts), self.hyst, cur, |k| !exclude.is_some_and(|ex| ex.contains(&k)) && self.on_cpu.get(k.0, k.1));
        if decay {
            self.decay_recent();
        }
        r
    }
}

/// The experts of a lent tail in order of priority: those of `cands` with the largest share of their layer's `recent` picks, times
/// `hyst` for those in it now (`cur`), then the others in their order, as many as `may` be taken and fit `cap` bytes. And the
/// scores, [layer * n_experts + expert].
fn choose_tail(cands: &[((usize, usize), usize)], cap: usize, recent: &[std::sync::atomic::AtomicU32], (n_layers, n_experts): (usize, usize), hyst: f64, cur: Option<&std::collections::HashSet<(usize, usize)>>, may: impl Fn((usize, usize)) -> bool) -> (Vec<(usize, usize)>, Vec<f64>) {
    use std::sync::atomic::Ordering::Relaxed;
    let mut scores = vec![0f64; n_layers * n_experts];
    for (row, picks) in scores.chunks_mut(n_experts).zip(recent.chunks(n_experts)) {
        let total: f64 = picks.iter().map(|c| c.load(Relaxed) as f64).sum();
        if total > 0.0 {
            row.iter_mut().zip(picks).for_each(|(s, c)| *s = c.load(Relaxed) as f64 / total);
        }
    }
    if hyst > 1.0 {
        cur.into_iter().flatten().for_each(|&(l, e)| scores[l * n_experts + e] *= hyst);
    }
    let score = |i: u32| scores[cands[i as usize].0.0 * n_experts + cands[i as usize].0.1];
    let (mut used, rest): (Vec<u32>, Vec<u32>) = (0..cands.len() as u32).partition(|&i| score(i) > 0.0);
    used.sort_unstable_by(|&a, &b| score(b).total_cmp(&score(a)).then(a.cmp(&b)));
    let (mut items, mut bytes) = (vec![], 0);
    for i in used.into_iter().chain(rest) {
        let (k, sz) = cands[i as usize];
        if bytes + sz <= cap && may(k) {
            items.push(k);
            bytes += sz;
        }
    }
    (items, scores)
}

/// [wild] LUMA_LEND_SWAP's incremental re-pick of the active tail (and LUMA_LEND_KEEP's after a short
/// prompt, with `extra` free regions): the next tail chosen, the experts leaving it the CPU's from the next step, the
/// entering ones placed into the regions that frees and uploaded beside decode (`lend_poll` switches them in at
/// LUMA_LEND_ON's step). Returns (leaving, entering placed, entering wanted).
#[allow(clippy::too_many_arguments)]
fn swap_repick(ld: &mut Lend, e0: &mut crate::experts::GpuExperts, g: &Gpu, m: &Model, a: &crate::experts::Arena, extra: &[(u64, usize)], exclude: Option<&std::collections::HashSet<(usize, usize)>>, decay: bool, trades: &[(crate::experts::Trade, crate::experts::RawExpert)]) -> Result<(Vec<(usize, usize)>, Vec<(usize, usize)>, usize)> {
    let (nl, ne) = (m.cfg.n_layers, m.cfg.n_experts);
    let cur: std::collections::HashSet<(usize, usize)> = e0.tail_items().into_iter().collect();
    let (want, scores) = ld.choose_inner(nl, ne, Some(&cur), exclude, decay);
    let wset: std::collections::HashSet<(usize, usize)> = want.iter().copied().collect();
    let mut leaving: Vec<(usize, usize)> = cur.iter().filter(|k| !wset.contains(k)).copied().collect();
    let entering: Vec<((usize, usize), crate::experts::RawExpert)> = want
        .iter()
        .filter(|k| !cur.contains(k))
        .map(|&(l, e)| {
            let [gate, up, down] = a.get(l, e).expect("tail expert in the arena");
            let x = &m.layers[l].experts[e];
            ((l, e), crate::experts::RawExpert { gate, up, down, gu: x.gate.ty, dn: x.down.ty })
        })
        .collect();
    let (placed, extra_leaving) = e0.tail_swap_begin(g, &ld.bg, &leaving, &entering, extra, ld.defrag, if ld.defrag { Some(&scores) } else { None }, trades)?;
    leaving.extend(extra_leaving);
    ld.flag.on.store(false, std::sync::atomic::Ordering::SeqCst);
    for &(l, e) in &leaving {
        ld.flag.mask[l][e].store(false, std::sync::atomic::Ordering::Relaxed);
    }
    ld.flag.on.store(true, std::sync::atomic::Ordering::SeqCst);
    Ok((leaving, placed, entering.len()))
}

/// [pred] LUMA_LOOKAHEAD_P: the decode lookahead guesses layer l + 1's experts with layer l + 1's router applied to
/// layer l's FFN input; this adds a low-rank correction fitted offline on decode captures (LUMA_XCAP, pred_fit.py):
/// logits += U_l (V_l x). It only changes which experts the CPU prefetches into its caches, never a pick or an output.
/// File (little-endian): b"DSLP", u32 version 1, u32 layers, u32 experts, u32 dim, u32 rank r, then for each layer l
/// below the last V_l [r][dim] f32 and U_l [experts][r] f32 (bf16 on the GPU), r a multiple of 8.
struct LaPred {
    r: usize,
    v: Vec<DMat>,
    u: Vec<DMat>,
    /// V x [r] then U (V x) [experts], f32
    scratch: Buf,
}

impl LaPred {
    fn load(g: &Gpu, m: &Model, path: &std::path::Path, pass_part: Option<&Buf>) -> Result<LaPred> {
        let c = &m.cfg;
        let b = std::fs::read(path).map_err(|e| anyhow::anyhow!("LUMA_LOOKAHEAD_P {}: {e}", path.display()))?;
        let u32at = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap()) as usize;
        anyhow::ensure!(b.len() >= 24 && &b[..4] == b"DSLP" && u32at(4) == 1, "LUMA_LOOKAHEAD_P {}: not a version 1 DSLP file", path.display());
        let (nl, ne, d, r) = (u32at(8), u32at(12), u32at(16), u32at(20));
        anyhow::ensure!((nl, ne, d) == (c.n_layers, c.n_experts, c.dim) && r > 0 && r % 8 == 0, "LUMA_LOOKAHEAD_P: {nl} layers x {ne} experts x {d} rank {r} does not fit the model");
        anyhow::ensure!(b.len() == 24 + (nl - 1) * 4 * r * (d + ne), "LUMA_LOOKAHEAD_P: {} bytes, expected {}", b.len(), 24 + (nl - 1) * 4 * r * (d + ne));
        let f32s = |o: usize, n: usize| -> Vec<f32> { b[o..o + 4 * n].chunks_exact(4).map(|w| f32::from_le_bytes(w.try_into().unwrap())).collect() };
        // bf16 on the GPU (half the VRAM; a guess, not a pick: rounding does not matter)
        let mat = |v: Vec<f32>, rows: usize| -> Result<DMat> {
            let h: Vec<half::bf16> = v.iter().map(|&x| half::bf16::from_f32(x)).collect();
            Ok(DMat { buf: g.upload(&h)?, scale: None, ty: GType::BF16, rows, cols: v.len() / rows, act_fp8: false, q8r: false, q6: None, m1: None })
        };
        let (mut v, mut u, mut o) = (vec![], vec![], 24);
        for _ in 0..nl - 1 {
            v.push(mat(f32s(o, r * d), r)?);
            o += 4 * r * d;
            u.push(mat(f32s(o, ne * r), ne)?);
            o += 4 * ne * r;
        }
        eprintln!("lookahead predictor: rank {r} correction for {} layers from {}", nl - 1, path.display());
        // Lookahead runs on the main stream between attention and the shared expert, outside both uses
        // of the pass's main GEMV partials. The correction's two projections are bf16, not EXL3.
        let scratch = if let Some(part) = pass_part {
            g.with_carve(part.ptr, part.bytes, || g.alloc(4 * PASS_T * (r + ne)))?
        } else {
            g.alloc_zeroed(4 * (r + ne))?
        };
        Ok(LaPred { r, v, u, scratch })
    }
}

/// A server decode slot's sequence state. The model's own fields hold the current slot's; `set_lane`
/// swaps another slot's in. Each slot has its own KV caches, step buffers, pinned staging, streams, expert exchange,
/// Engram reader and GPU-expert scratch, so the slots' steps run at the same time (`step_lanes`): one's attention while
/// the CPU computes another's experts.
struct Lane {
    caches: Vec<Caches>,
    h: Buf,
    x: Buf,
    a: Buf,
    qr: Buf,
    q: Buf,
    kvv: Buf,
    o: Buf,
    r: Buf,
    mix_a: Buf,
    mix_f: Buf,
    dpost: Buf,
    router_cnt: Buf,
    tmp: Buf,
    tmp2: Buf,
    iq: Buf,
    iq_codes: (Buf, Buf),
    iw: Buf,
    score: Buf,
    attn_part: Buf,
    comp_idx: Buf,
    logits: Buf,
    lat: Buf,
    actq: Buf,
    out0: Buf,
    tokp: Buf,
    tokp_host: crate::gpu::HostBuf,
    step_host: crate::gpu::HostBuf,
    topk_host: crate::gpu::HostBuf,
    step_scratch: Buf,
    keep: Buf,
    /// declared before eng_host: dropped (stopped) before the staging it writes
    eng_io: Option<engram_io::EngramReader>,
    eng_host: crate::gpu::HostBuf,
    eng_rows: Buf,
    eng_kv: Buf,
    pos: usize,
    tokp_ready_pos: usize,
    engram_hist: Vec<i64>,
    xch: Option<std::sync::Arc<crate::handoff::Xch>>,
    xch_dev: (u64, u64),
    seq_base: u32,
    /// the step's carried indexer state (see `swap_lane`)
    topk_k: usize,
    comp_src: usize,
    idxk_src: usize,
    /// the slot's `GpuModel::ablate_on`
    ablate_on: bool,
    /// None for the slot built into the `Gpu` until it is first swapped out
    streams: Option<crate::gpu::Streams>,
    exp_scratch: Option<crate::experts::Scratch>,
}

/// One layer's KV state in a `Lane` (the same fields in `DLayer`).
struct Caches {
    window: Buf,
    comp_cache: Option<Buf>,
    idx_codes: Option<(Buf, Buf)>,
    comp_state: Option<(Buf, Buf)>,
    n_comp: usize,
    n_idx: usize,
}

impl Caches {
    /// One layer's caches for another slot (slot 0's are allocated with its weights, by the same helpers).
    fn new(g: &Gpu, m: &Model, l: &crate::model::Layer, max_ctx: usize) -> Result<Caches> {
        Ok(Caches {
            window: Self::window(g, m)?,
            comp_cache: Self::comp_cache(g, m, l, max_ctx)?,
            idx_codes: Self::idx_codes(g, m, l, max_ctx)?,
            comp_state: Self::comp_state(g, m, l)?,
            n_comp: 0,
            n_idx: 0,
        })
    }

    /// bf16 [W][hd]
    fn window(g: &Gpu, m: &Model) -> Result<Buf> {
        g.alloc_zeroed(m.cfg.window * m.cfg.head_dim * 2)
    }

    fn comp_cache(g: &Gpu, m: &Model, l: &crate::model::Layer, max_ctx: usize) -> Result<Option<Buf>> {
        let c = &m.cfg;
        c.kv_sources.contains(&l.id).then(|| g.alloc_zeroed(max_ctx / l.ratio.max(1) * comp_row_bytes(c.head_dim))).transpose()
    }

    fn idx_codes(g: &Gpu, m: &Model, l: &crate::model::Layer, max_ctx: usize) -> Result<Option<(Buf, Buf)>> {
        let c = &m.cfg;
        let rows = max_ctx / l.ratio.max(1);
        c.kv_sources.contains(&l.id).then(|| Ok((g.alloc_zeroed(rows * c.idx_dim)?, g.alloc_zeroed(rows * c.idx_dim / 32 * 4)?))).transpose()
    }

    fn comp_state(g: &Gpu, m: &Model, l: &crate::model::Layer) -> Result<Option<(Buf, Buf)>> {
        let c = &m.cfg;
        let ratio = l.ratio.max(1);
        (c.kv_sources.contains(&l.id) && ratio > 1).then(|| Ok((g.alloc_zeroed(ratio * c.head_dim * 4)?, g.alloc_zeroed(ratio * c.head_dim * 4)?))).transpose()
    }
}

/// top-k scratch bytes for `rows` indexer rows over up to `max_ctx` positions (the indexer's top-k and
/// the candidate layer's block top-k share it)
pub(crate) fn topk_scratch_bytes(c: &crate::model::Config, max_ctx: usize, rows: usize) -> usize {
    crate::topk::TopK::topk_scratch(max_ctx, c.idx_topk, rows).max(crate::topk::TopK::blocks_scratch(max_ctx, c.cand_block, c.cand_blocks, rows)).max(64)
}

impl Lane {
    /// The step buffers and staging in the order slot 0 has always allocated them (VRAM packing decides the GPU
    /// expert count); streams, exchange, Engram reader and expert scratch are set later. Every slot's
    /// decode top-k scratch is one row (slot 0's was prefill's SUB rows, now in PrefillBufs).
    fn new(g: &Gpu, m: &Model, max_ctx: usize, caches: Vec<Caches>) -> Result<Lane> {
        let c = &m.cfg;
        let d = c.dim;
        let fz = |n: usize| g.alloc_zeroed(n * 4);
        let mut step_host = crate::gpu::HostBuf::new((c.vocab + c.hc * d + 24) * 4)?;
        {
            let pre = &mut step_host.as_mut_slice::<f32>()[c.vocab + c.hc * d..c.vocab + c.hc * d + 24];
            pre.fill(0.0);
            pre[0] = 1.0;
        }
        Ok(Lane {
            caches,
            h: fz(c.hc * d)?,
            x: fz(d)?,
            a: fz(d)?,
            qr: fz(c.q_lora)?,
            q: fz(c.n_heads * c.head_dim)?,
            kvv: fz(c.head_dim)?,
            o: fz(c.n_heads * c.head_dim)?,
            r: fz(c.o_groups * c.o_lora)?,
            mix_a: fz(24)?,
            mix_f: fz(24)?,
            dpost: fz(8)?,
            router_cnt: fz(1)?,
            tmp: fz(1 << 18)?,
            tmp2: fz(32768)?,
            iq: fz(c.idx_heads * c.idx_dim)?,
            iq_codes: (g.alloc_zeroed(c.idx_heads * c.idx_dim)?, g.alloc_zeroed(c.idx_heads * c.idx_dim / 32 * 4)?),
            iw: fz(c.idx_heads)?,
            score: fz(max_ctx)?,
            attn_part: fz(8 * ATTN_SPLITS * c.n_heads * (c.head_dim + 2))?,
            comp_idx: g.alloc_zeroed(4 * c.idx_topk)?,
            logits: fz(c.vocab)?,
            lat: fz(c.head_dim)?,
            actq: fz(8 * 32768)?,
            out0: fz(crate::handoff::MAXT * c.dim)?, // [t][dim]: a several-token pass's rows
            tokp: g.alloc_zeroed(4 * 256)?,
            tokp_host: crate::gpu::HostBuf::new(1 << 20)?,
            step_host,
            topk_host: crate::gpu::HostBuf::new((2 * GPU_TOPK_K + 4) * 4)?,
            step_scratch: g.alloc_zeroed(topk_scratch_bytes(c, max_ctx, 1))?,
            // + the kept blocks as a list (cand_list_off) for the candidate-only scoring
            keep: g.alloc_zeroed(cand_list_off(max_ctx, c.cand_block) + 4 * (c.cand_blocks + 4))?,
            eng_host: crate::gpu::HostBuf::new(4 << 20)?,
            eng_rows: fz(c.engram_layers.len() * c.engram_ngram.saturating_sub(1) * c.engram_heads * c.engram_dim)?,
            eng_kv: fz(c.engram_layers.len() * (c.hc + 1) * d)?,
            eng_io: None,
            pos: 0,
            tokp_ready_pos: usize::MAX,
            engram_hist: vec![],
            xch: None,
            xch_dev: (0, 0),
            seq_base: 0,
            topk_k: 0,
            comp_src: usize::MAX,
            idxk_src: usize::MAX,
            ablate_on: true,
            streams: None,
            exp_scratch: None,
        })
    }
}

pub const KERNELS: &[&str] = &[
    "gemv_q8_0", "gemv_f16", "gemv_f32", "rmsnorm", "round_bf16", "rope", "fake_fp8", "fake_fp4", "hc_mixes", "hc_pre",
    "hc_post", "sparse_attn", "sparse_attn_tile", "sparse_attn_merge", "store_bf16", "store_fp4_e4m3", "compress_pool", "router_topk", "swiglu", "add_inplace",
    "engram_gate", "scale_bf16", "gemv_fp8b32", "gemv_bf16", "fake_fp8_copy", "gemv_q2_0", "gemv_ptq1_0", "gemv_q3_k", "combine_experts", "spin_wait", "rope_pos", "compress_pairs", "gather_f16", "swiglu_rows_f16", "scatter_add", "engram_gate_t", "engram_gate_t_f16", "dequant_f16", "to_f16", "qwp_f16_f32", "ring_scatter", "pack_f16", "gemv_q8r", "gemv_q8r4", "hc_dots", "hc_finish", "hc_finish_w", "gemv_q8g", "hc_pre_mb", "hc_post_mb", "to_bf16", "gemv_q8r_sk", "gemv_f16_sk", "gemv_bf16_sk", "gemv_f32_sk", "hc_part", "hc_reduce", "gemv_q6p", "gemv_q6p_sk", "gemv_q6g", "dequant_i8_rows", "gather_q8", "swiglu_q8", "scatter_add_q8", "quant_rows_i8", "dequant_q6p_i8_rows", "scale_i32_rows", "dequant_i8_ptq1_rows", "dequant_i8_q2_rows", "dequant_i8_q3k_rows", "dequant_q6p_f16",
    "mxfp4_codes_f32", "indexer_score_i8", "publish_pred", "dequant_f16_x8", "hc_dots_t", "hc_dots_t12m12", "dequant_q2_0_x8", "dequant_ptq1_0_x8",
    "dequant_i8_iq_rows", "hc_bcast", "embed_gather", "embed_gather_hb", "prefill_tables", "engram_gather", "hc_post_pre_mb", "kv_finish", "rope_fp8", "l2_prefetch", "l2_prefetch_ld", "gemv_q6p1", "gemv_q6p_sk1", "gemv_f16_1",
    "gemv_f16_sk1", "gemv_bf16_sk1", "router_publish", "combine_defer", "gemv_fp8b32_o", "gemv_fp8b32_o1", "ablate_rows",
    "gemv_bf16_pair",
    // LUMA_ROUTER_PAR (luma.cu router_topk_block)
    "router_topk_par", "router_publish_par",
    // decode hc mixes + lookahead top-k/publish fusions
    "hc_reduce_finish",
    // LUMA_LANE (t16.cuh, luma.cu)
    "lane_wait", "lane_plan_gpu", "lane_prep", "lane_gemv", "lane_gemv_opt", "lane_prep_span2", "lane_gemv_span2", "lane_publish",
    // one-token decode kernels ported from lxe/dsx
    "gemv_q8r1", "gemv_q8r_sk1", "gemv_q8g_bf", "sparse_attn_merge_rf",
    // the decoder index layers' candidate-only scoring (indexer)
    "keep_compact", "pos_remap",
    "gemv_q2_k", "gemv_iq3_xxs", "gemv_iq4_nl", "gemv_iq4_xs", "dequant_i8_q2k_rows", "gemv_q5_k",
    // T16 / EXL3 mul1 experts in prefill (t16.cuh)
    "dequant_t16_f16", "dequant_m1_f16", "dequant_m1_f16_3", "t16_pre", "t16_post", "t16_post_gu",
    "gather_t16_pre2", "t16_post_gu_pre", "t16_post_scatter_add", "t16_post_gu_pre_f16", "t16_post_scatter_add_f16",
    // their int8 forms (LUMA_PF_M1_I8, pf_m1_i8.cuh)
    "gather_t16_pre2_i8", "gather_t16_pre2_xb_i8", "t16_post_gu_pre_i8", "t16_post_scatter_add_i8", "dequant_m1_i8_3",
    "pack_t16_pre_i8", "pack_t16_pre_fp8_i8", "pack_t16_pre_bf16_i8", "pack_h_t16_pre_i8", "t16_post_ld_i8_v4", "q_post_rope_i8", "dequant_m1x_i8", "dequant_m1x_i8_opt",
    // dual-K second run accumulates into out in t16d_post_down_p_*_add
    "t16d_post_down_p_add", "t16d_post_down_p_pf_add",
    // EXL3 mul1 dense matrices (LUMA_DENSE_EXL3, t16.cuh)
    "m1f_gemv_10", "m1f_gemv_10_ef", "m1f_gemv_12", "m1f_gemv_12_ef", "m1f_gemv_12_old", "dequant_m1x_f16", "dequant_m1x_f16_opt", "t16_post_ld",
    "t16_post_ld_v4", "t16_post_ld_f16", "t16_post_ld_f16_v4", "pack_t16_pre", "pack_t16_pre_fp8", "pack_t16_pre_bf16", "q_post_rope_bf16",
    // [DS-P33 / DS-P37 / DS-P39 / DS-P43] LUMA_PF_TAIL_DMA + LUMA_PF_ATTN_FUSE + LUMA_G1_OUT_BF16 + LUMA_PF_ENGRAM_BF16
    "moe_tail_fused", "moe_tail_fused_bf16", "hc_pre_rms_rows", "attn_tail_fused", "qwp_bf16_f32",
    // LUMA_PF_H_BF16: the prefill kernels over bf16 hc streams
    "hc_bcast_hb", "hc_dots_t12m12_hb", "hc_pre_hb", "hc_post_hb", "hc_pre_rms_rows_hb", "attn_tail_fused_hb", "moe_tail_fused_hb", "moe_tail_fused_bf16_hb",
    "engram_gate_t_hb", "engram_gate_t_f16_hb", "attn_tail_fused_xb", "to_f16_xb", "gather_rows_xb", "gather_f16_xb", "gather_t16_pre2_xb",
    "vit_rmsnorm", "vit_bias_add", "vit_rope_split", "vit_softmax", "vit_heads_merge", "vit_swiglu", "vit_unfold3", "vit_gelu_bias",
    // the hybrid prefill's CPU rows, compact (LUMA_HYBRID_ROWS): x gathered for the host, the CPU's sum added back
    "add_rows", "gather_rows", "gather_rows_b", "gather_rows_xb_b",
    // LUMA_FUSE_TAIL (T1 + D-ABL): fused decode tail kernels
    "combine_post_pre_mb", "combine_post_pre_norm", "combine_defer_post_pre_mb", "ablate_post_pre_norm", "router_publish_par_nox",
    // LUMA_G1_SPLIT: the fused combines with GPU1's sum in two rows
    "combine_post_pre_mb_s", "combine_post_pre_norm_s",
    // LUMA_ROUTER_FUSE (R2): vectorized BF16 router GEMV fused with router_publish_par_nox
    "gemv_bf16_router_pub",
    // LUMA_IDX_OPT (IDX-1) + LUMA_IDX_FUSE (B1-waits micro-fusions)
    "indexer_score_i8_1",
    // several-token passes (pass.rs)
    "sparse_attn_merge_rf_rows", "kv_finish_rows", "combine_post_pre_norm_rows", "ablate_tail_cl", "combine_tail_cl", "ablate_post_pre_norm_rows", "router_publish_rows_nox",
    "publish_pred_rows", "gemv_bf16_router_pub_rows", "gemv_bf16_pair_rows", "lookahead_pub_rows",
    "m1f_gemv_rows_12", "m1f_gemv_rows_12_t2", "m1f_gemv_rows_12_t2_ef", "m1f_gemv_rows_12_t3", "m1f_gemv_rows_12_t3_ef", "m1f_gemv_rows_12_t4", "m1f_gemv_rows_12_t4_ef",
    "sparse_attn_tile_rows", "pass_ring_store", "pass_ring_undo", "lane_plan_rows", "lane_prep_rows",
    "rope_mxfp4_codes", "idx_k_finish", "compress_pool_norm", "rope_store_fp4_e4m3",
    // [DS-P22] LUMA_PF_IDX_CLEAN: GPU-filled ns/lat_pos + fused cand_layer bmax + masked decoder indexer
    "fill_linear_i32", "fill_div_i32", "indexer_score_i8_bmax", "indexer_score_i8_mask",
    // [DS-D33 / Strata #6779] LUMA_GPU_TOPK: GPU top-128 logits extraction + non-finite flag
    "luma_topk128_stage1", "luma_topk128_stage2",
    // LUMA_GPU_SAMPLE: GPU full categorical sampling + full-vocab exp-sum for top-p nucleus sampling
    "luma_sample_full_stage1", "luma_sample_full_stage2", "luma_sample_full_stage3", "luma_sample_full_stage4",
    "luma_sum_exp_stage1", "luma_sum_exp_stage2",
];

/// Number of top logits extracted on GPU by `GpuModel::step_topk` (LUMA_GPU_TOPK).
pub const GPU_TOPK_K: usize = 128;

/// Output of `GpuModel::step_topk`: the `GPU_TOPK_K` (128) largest logits in descending `(val, -id)` order
/// (NaN canonicalized to `-inf`, unused sentinel slots have `id == i32::MAX`), plus whether any logit in the
/// full vocabulary was non-finite.
#[derive(Debug, Clone, Copy)]
pub struct TopKOut {
    pub vals: [f32; GPU_TOPK_K],
    pub ids: [i32; GPU_TOPK_K],
    pub non_finite: bool,
}

impl TopKOut {
    fn unpack(raw: &[u32]) -> Self {
        Self {
            vals: std::array::from_fn(|i| f32::from_bits(raw[i])),
            ids: std::array::from_fn(|i| raw[GPU_TOPK_K + i] as i32),
            non_finite: raw[2 * GPU_TOPK_K] != 0,
        }
    }

    /// Exact argmax matching `sample::argmax` (first largest non-NaN; 0 if all NaN / -inf).
    #[inline]
    pub fn argmax(&self) -> u32 {
        if self.vals[0] > f32::NEG_INFINITY { self.ids[0] as u32 } else { 0 }
    }
}

/// Output of `GpuModel::step_topk_sum`: the `GPU_TOPK_K` (128) largest logits in descending `(val, -id)` order,
/// whether any logit in the full vocabulary was non-finite, and the full-vocabulary `sum_i exp((l_i - max) * inv_t)`.
#[derive(Debug, Clone, Copy)]
pub struct TopKSumOut {
    pub vals: [f32; GPU_TOPK_K],
    pub ids: [i32; GPU_TOPK_K],
    pub non_finite: bool,
    pub sum_exp: f64,
}

impl TopKSumOut {
    fn unpack(raw: &[u32]) -> Self {
        let TopKOut { vals, ids, non_finite } = TopKOut::unpack(raw);
        let at = 2 * GPU_TOPK_K + 2;
        // The aligned f64 follows the flag and a pad word in the GPU's little-endian result.
        let sum_exp = f64::from_bits(raw[at] as u64 | (raw[at + 1] as u64) << 32);
        Self { vals, ids, non_finite, sum_exp }
    }

    /// Exact argmax matching `sample::argmax` (first largest non-NaN; 0 if all NaN / -inf).
    #[inline]
    pub fn argmax(&self) -> u32 {
        if self.vals[0] > f32::NEG_INFINITY { self.ids[0] as u32 } else { 0 }
    }
}

#[derive(Clone, Copy)]
enum StepPost {
    FullLogits,
    TopK128,
    TopK128Sum { inv_t: f64 },
    SampleFull { inv_t: f64, u: f64 },
}

fn f32buf(g: &Gpu, v: &[f32]) -> Result<Buf> {
    g.upload(v)
}

/// LUMA_LANE: bytes of the lane's device scratch (gpu_lane) for model width `dim` (up to 2 experts for LUMA_LANE_SPAN2)
fn lane_scratch_bytes(dim: usize) -> usize {
    256 + 8 * dim + 32 * (dim / 256)
}

/// LUMA_ABLATE sites: a layer's attention output, FFN output, Engram value
const ABL_ATTN: usize = 0;
const ABL_FFN: usize = 1;
const ABL_ENGRAM: usize = 2;

/// LUMA_ABLATE=FILE: a safetensors file of F32 [dim] vectors `blk.{L}.attn`, `blk.{L}.ffn`, `blk.{L}.engram`,
/// each v = sqrt(s) r for a unit direction r and strength s; the engine subtracts (v . y) v from that writer's output y,
/// which equals the weight edit W - s r r^T W (abliteration) on every matrix writing y (for the FFN: the shared
/// expert's and all routed experts' down projections). `NAME.range`, F32 [low, high]: v . y within it is left alone, beyond it only
/// what is past the nearer end counts. Missing names leave a site unchanged. Empty without the variable.
fn load_ablate(g: &Gpu, c: &crate::model::Config) -> Result<Vec<[Option<Buf>; 3]>> {
    let Some(path) = std::env::var_os("LUMA_ABLATE") else { return Ok(vec![]) };
    anyhow::ensure!(crate::handoff::defer().is_none(), "LUMA_ABLATE: not with LUMA_DEFER (its deferred experts bypass the FFN output)");
    let st = crate::safetensors::SafeTensors::open_file(std::path::Path::new(&path))?;
    let mut out = Vec::with_capacity(c.n_layers);
    let (mut used, mut ranges) = (0, 0);
    for li in 0..c.n_layers {
        let mut sites: [Option<Buf>; 3] = [None, None, None];
        for (si, name) in ["attn", "ffn", "engram"].into_iter().enumerate() {
            let Some(t) = st.tensors.get(&format!("blk.{li}.{name}")) else { continue };
            anyhow::ensure!(t.dtype == "F32" && t.shape == [c.dim], "LUMA_ABLATE: blk.{li}.{name} is {} {:?}, F32 [{}] expected", t.dtype, t.shape, c.dim);
            anyhow::ensure!(si != ABL_ENGRAM || c.engram_layers.contains(&li), "LUMA_ABLATE: blk.{li}.engram on a layer without Engram");
            let f32s = |t| st.bytes(t).chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect::<Vec<f32>>();
            let mut v = f32s(t);
            // the range left alone, behind the vector
            v.extend(match st.tensors.get(&format!("blk.{li}.{name}.range")) {
                Some(t) => {
                    let r = f32s(t);
                    anyhow::ensure!(t.dtype == "F32" && r.len() == 2 && r[0] <= r[1], "LUMA_ABLATE: blk.{li}.{name}.range is {} {:?} {r:?}, F32 [low, high] expected", t.dtype, t.shape);
                    (used, ranges) = (used + 1, ranges + 1);
                    r
                }
                None => vec![0.0; 2],
            });
            sites[si] = Some(g.upload(&v)?);
            used += 1;
        }
        out.push(sites);
    }
    anyhow::ensure!(used == st.tensors.len(), "LUMA_ABLATE: {used} of {} tensors in {} name a site", st.tensors.len(), path.to_string_lossy());
    eprintln!("LUMA_ABLATE: {} writer sites ({ranges} with a range left alone) from {}", used - ranges, path.to_string_lossy());
    Ok(out)
}

impl<'m> GpuModel<'m> {
    pub fn new(m: &'m Model, ordinal: i32, max_ctx: usize) -> Result<GpuModel<'m>> {
        Self::with_placement(m, ordinal, max_ctx, Placement { gpu0_gb: 0.0, gpu1_gb: 0.0, arena_gb: 0.0, prefill_chunk: 0, rank: None, slots: 1 })
    }

    pub fn with_placement(m: &'m Model, ordinal: i32, max_ctx: usize, pl: Placement) -> Result<GpuModel<'m>> {
        prefill::check_env()?;
        // LUMA_DENSE_EXL3=DIR: attention, shared expert and head from turboderp's EXL3 checkpoint in DIR (its
        // 6-bit dense half) instead of the GGUF's
        let exl3 = match std::env::var_os("LUMA_DENSE_EXL3") {
            Some(d) => Some(crate::safetensors::SafeTensors::open(std::path::Path::new(&d), &[])?),
            None => None,
        };
        // its files' pages read ahead on the cold-io helpers (deep NVMe queue) from now on, during the CUDA set-up and
        // the layers' uploads (LUMA_LOAD_SERIAL=1: page faults alone, as before)
        if let Some(st) = exl3.as_ref().filter(|_| !crate::experts::load_serial()) {
            st.prefetch();
        }
        let g = Gpu::new(ordinal)?;
        let embed_bf16 = prefill::pf_h_bf16() && prefill::embed_is_bf16(&m.embed);
        // LUMA_PF_IDX_FP4 (default on): 0 int8 (indexer_score_i8), tree the heads summed as a tree (other last bits, faster)
        let idx_fp4 = match std::env::var("LUMA_PF_IDX_FP4").as_deref() {
            Ok("0") => None,
            v => g.kernel_120a("mxfp4_pack")?.zip(g.kernel_120a(if v == Ok("tree") { "indexer_score_mxfp4_tree" } else { "indexer_score_mxfp4" })?),
        };
        let mut k = HashMap::new();
        for &n in KERNELS {
            k.insert(n, g.kernel(n)?);
        }
        for kn in ["m1f_gemv_rows_12", "m1f_gemv_rows_12_t2", "m1f_gemv_rows_12_t2_ef", "m1f_gemv_rows_12_t3", "m1f_gemv_rows_12_t3_ef", "m1f_gemv_rows_12_t4", "m1f_gemv_rows_12_t4_ef", "sparse_attn_tile", "sparse_attn_tile_rows"] {
            g.set_smem(k[kn], 96 * 1024)?;
        }
        let mut vlog = VramLog::new(&g)?;
        let c = &m.cfg;
        // router_topk_warp: 16 experts per lane (sc[512]), one pick per lane; [t][top_k] picks and weights at +0 / +256
        // bytes of tmp2 and the exchange's SEL / WTS (handoff.rs), t <= MAXT
        use crate::handoff::{MAXT, PRED, SEL, WTS};
        anyhow::ensure!(c.n_experts <= 512 && c.top_k <= 32, "router: {} experts, top-{} (at most 512, 32)", c.n_experts, c.top_k);
        // without the tables the Engram layers would add zero rows: a different model, not an error anyone sees
        anyhow::ensure!(
            m.engram.is_some() || c.engram_layers.is_empty(),
            "this model's layers {:?} use Engram: --engram is required (the official checkpoint dir with its FP8 tables, or a GGUF Engram table)",
            c.engram_layers
        );
        anyhow::ensure!(MAXT * c.top_k * 4 <= (WTS - SEL).min(PRED - WTS).min(256), "top-{} picks of {MAXT} tokens overflow the exchange", c.top_k);
        // the Q8_0 dense half requantized to 6 bits by default (LUMA_DENSE_Q6=0: Q8 as shipped): ~1.5 GB of
        // VRAM back for ~145 more experts and fewer bytes per GEMV; 2026-10-18: decode +4-14%, held-out KL 0.4595 -> 0.4664
        let dense_q6 = std::env::var("LUMA_DENSE_Q6").map_or(true, |v| v != "0");
        let up = |w: &Mat| -> Result<DMat> {
            if let (Some(st), Some(keys)) = (&exl3, exl3_dense_keys(&w.name)) {
                return up_m1(&g, st, &keys, w);
            }
            if w.ty == GType::Q8_0 && dense_q6 && w.cols % 256 == 0 {
                // decode the Q8_0 rows, requantize to 6 bits (ggml's Q6_K algorithm), upload as planes
                let (rows, k) = (w.rows, w.cols);
                let (mut lo, mut hi, mut sc, mut d) = (vec![0u8; rows * k / 2], vec![0u8; rows * k / 4], vec![0i8; rows * k / 16], vec![0u16; rows * k / 256]);
                use rayon::prelude::*;
                lo.par_chunks_mut(k / 2).zip(hi.par_chunks_mut(k / 4)).zip(sc.par_chunks_mut(k / 16)).zip(d.par_chunks_mut(k / 256)).enumerate().for_each(|(r, (((lo, hi), sc), d))| {
                    let mut x = vec![0f32; k];
                    w.dequant(r, &mut x);
                    crate::q6::quantize_row(&x, lo, hi, sc, d);
                });
                return Ok(DMat { buf: g.upload(&lo)?, scale: None, ty: w.ty, rows, cols: k, act_fp8: w.act_fp8, q8r: false, q6: Some((g.upload(&hi)?, g.upload(&sc)?, g.upload(&d)?)), m1: None });
            }
            if w.ty == GType::Q6K {
                // Q6_K as shipped (Unsloth's dense half): its codes and scales regrouped into the planes, the
                // same values (q6.rs from_q6k), independent of LUMA_DENSE_Q6
                let (rows, k) = (w.rows, w.cols);
                let (mut lo, mut hi, mut sc, mut d) = (vec![0u8; rows * k / 2], vec![0u8; rows * k / 4], vec![0i8; rows * k / 16], vec![0u16; rows * k / 256]);
                use rayon::prelude::*;
                lo.par_chunks_mut(k / 2).zip(hi.par_chunks_mut(k / 4)).zip(sc.par_chunks_mut(k / 16)).zip(d.par_chunks_mut(k / 256)).enumerate().for_each(|(r, (((lo, hi), sc), d))| {
                    crate::q6::from_q6k(w.row(r), lo, hi, sc, d);
                });
                return Ok(DMat { buf: g.upload(&lo)?, scale: None, ty: w.ty, rows, cols: k, act_fp8: w.act_fp8, q8r: false, q6: Some((g.upload(&hi)?, g.upload(&sc)?, g.upload(&d)?)), m1: None });
            }
            if w.ty == GType::Q8_0 {
                let (qs, d) = repack_q8(w.bytes(), w.rows, w.cols);
                return Ok(DMat { buf: g.upload(&qs)?, scale: Some(g.upload(&d)?), ty: w.ty, rows: w.rows, cols: w.cols, act_fp8: w.act_fp8, q8r: true, q6: None, m1: None });
            }
            let scale = if w.scale_bytes().is_empty() { None } else { Some(g.upload(w.scale_bytes())?) };
            Ok(DMat { buf: g.upload(w.bytes())?, scale, ty: w.ty, rows: w.rows, cols: w.cols, act_fp8: w.act_fp8, q8r: false, q6: None, m1: None })
        };
        let upo = |w: &Option<Mat>| -> Result<Option<DMat>> { w.as_ref().map(up).transpose() };
        // [from lxe/dsx cf73b39] an F16 Engram projection goes up as FP8 + 32x32 E8M0 scales (the
        // checkpoint's layout; LUMA_ENGRAM_FP8=0: F16 as shipped) when that conversion is exact (the F16 came from that
        // FP8): half the VRAM (~315 MB per projection) and bytes per decode GEMV, the same values (gemv_fp8b32_o is
        // gemv_f16's arithmetic; prefill's dequant_f16 / dequant_i8_rows see the same floats)
        let engram_fp8 = std::env::var("LUMA_ENGRAM_FP8").map_or(true, |v| v != "0");
        let up_engram = |w: &Option<Mat>| -> Result<Option<DMat>> {
            let Some(w) = w else { return Ok(None) };
            if engram_fp8 && w.ty == GType::F16 && !w.act_fp8 && w.rows >= 2048 {
                let h: &[half::f16] = unsafe { std::slice::from_raw_parts(w.bytes().as_ptr().cast(), w.rows * w.cols) };
                if let Some((q, sc)) = crate::numerics::f16_to_fp8b32(h, w.rows, w.cols) {
                    return Ok(Some(DMat { buf: g.upload(&q)?, scale: Some(g.upload(&sc)?), ty: GType::Fp8B32, rows: w.rows, cols: w.cols, act_fp8: false, q8r: false, q6: None, m1: None }));
                }
                eprintln!("engram: {} is not exactly FP8, kept F16", w.name);
            }
            up(w).map(Some)
        };
        let upv = |v: &Option<Vec<f32>>| -> Result<Option<Buf>> { v.as_ref().map(|v| f32buf(&g, v)).transpose() };
        let f32mat = |v: &[f32], rows: usize| -> Result<DMat> {
            Ok(DMat { buf: g.upload(v)?, scale: None, ty: GType::F32, rows, cols: v.len() / rows, act_fp8: false, q8r: false, q6: None, m1: None })
        };
        let bf16mat = |v: &[f32], rows: usize| -> Result<DMat> {
            let h: Vec<half::bf16> = v.iter().map(|&x| half::bf16::from_f32(x)).collect();
            debug_assert!(v.iter().zip(&h).all(|(a, b)| b.to_f32() == *a), "router weights are not exact bf16");
            Ok(DMat { buf: g.upload(&h)?, scale: None, ty: GType::BF16, rows, cols: v.len() / rows, act_fp8: false, q8r: false, q6: None, m1: None })
        };
        let f16mat = f32mat; // hc fn matrices: kept f32 (exact for both F16 GGUF and F32 checkpoint values)
        let elastic_kv_on = std::env::var("LUMA_KV_ELASTIC").is_ok_and(|v| v == "1")
            && pl.slots <= 1
            && std::env::var("LUMA_LEND").is_ok_and(|v| !v.is_empty() && v != "0")
            && std::env::var("LUMA_LEND_SLAB").map_or(true, |v| v != "0");
        let elastic_gran = if elastic_kv_on { g.vm_granule()? } else { 0 };
        let mut elastic_kv_vms: Vec<KvVmBuf> = vec![];
        let mut layers = vec![];
        for l in &m.layers {
            layers.push(DLayer {
                q_a: up(&l.q_a)?,
                q_a_norm: f32buf(&g, &l.q_a_norm)?,
                q_b: up(&l.q_b)?,
                kv: up(&l.kv)?,
                kv_norm: f32buf(&g, &l.kv_norm)?,
                o_a: up(&l.o_a)?,
                o_b: up(&l.o_b)?,
                sinks: f32buf(&g, &l.sinks)?,
                attn_norm: f32buf(&g, &l.attn_norm)?,
                ffn_norm: f32buf(&g, &l.ffn_norm)?,
                comp_kv: upo(&l.comp_kv)?,
                comp_gate: upo(&l.comp_gate)?,
                comp_norm: upv(&l.comp_norm)?,
                idx_q_b: upo(&l.idx_q_b)?,
                idx_proj: upo(&l.idx_proj)?,
                idx_k: upo(&l.idx_k)?,
                idx_k_norm: upv(&l.idx_k_norm)?,
                // the hc fn matrices are F16 in the GGUF; the reference keeps them as f32 copies of those f16 values
                hc_attn: (f16mat(&l.hc_attn_fn.read(), 24)?, f32buf(&g, &l.hc_attn_scale)?, f32buf(&g, &l.hc_attn_base)?),
                hc_ffn: (f16mat(&l.hc_ffn_fn.read(), 24)?, f32buf(&g, &l.hc_ffn_scale)?, f32buf(&g, &l.hc_ffn_base)?),
                gate_w: bf16mat(&l.gate_w.read(), c.n_experts)?,
                gate_bias: f32buf(&g, &l.gate_bias)?,
                gate_bias_vl: l.gate_bias_vl.as_ref().map(|b| f32buf(&g, b)).transpose()?,
                sh_gate: up(&l.sh_gate)?,
                sh_up: up(&l.sh_up)?,
                sh_down: up(&l.sh_down)?,
                engram_kv: up_engram(&l.engram_kv)?,
                engram_qk: upv(&l.engram_qk)?,
                // slot 0's caches (`Caches` builds the other slots' with the same helpers)
                window: Caches::window(&g, m)?,
                comp_cache: if elastic_kv_on && c.kv_sources.contains(&l.id) {
                    let ratio = l.ratio.max(1);
                    let row_bytes = comp_row_bytes(c.head_dim);
                    let bytes = max_ctx / ratio * row_bytes;
                    let vm = g.vm_reserve(bytes)?;
                    let view = Buf::view(vm.ptr, bytes);
                    elastic_kv_vms.push(KvVmBuf { ratio, row_bytes, vm, mapped: 0 });
                    Some(view)
                } else {
                    Caches::comp_cache(&g, m, l, max_ctx)?
                },
                idx_codes: if elastic_kv_on && c.kv_sources.contains(&l.id) {
                    let ratio = l.ratio.max(1);
                    let rows = max_ctx / ratio;
                    let b0 = rows * c.idx_dim;
                    let b1 = rows * c.idx_dim / 32 * 4;
                    let vm0 = g.vm_reserve(b0)?;
                    let vm1 = g.vm_reserve(b1)?;
                    let v0 = Buf::view(vm0.ptr, b0);
                    let v1 = Buf::view(vm1.ptr, b1);
                    elastic_kv_vms.push(KvVmBuf { ratio, row_bytes: c.idx_dim, vm: vm0, mapped: 0 });
                    elastic_kv_vms.push(KvVmBuf { ratio, row_bytes: c.idx_dim / 32 * 4, vm: vm1, mapped: 0 });
                    Some((v0, v1))
                } else {
                    Caches::idx_codes(&g, m, l, max_ctx)?
                },
                comp_state: Caches::comp_state(&g, m, l)?,
                n_comp: 0,
                n_idx: 0,
            });
        }
        // LUMA_KV_ELASTIC: reserve all physical KV granules upfront so VRAM accounting and full max_ctx headroom are invariant
        let mut elastic_kv_pool: Vec<crate::gpu::VmGranule> = vec![];
        if elastic_kv_on {
            let need: usize = elastic_kv_vms.iter().map(|b| b.vm.len()).sum();
            elastic_kv_pool.reserve(need);
            for _ in 0..need {
                let Some(gr) = g.vm_create(elastic_gran)? else { bail!("elastic kv: out of VRAM reserving {need} KV granules") };
                elastic_kv_pool.push(gr);
            }
        }
        if vlog.on {
            let dm = |d: &DMat| d.regions().map(|r| r.1).sum::<usize>();
            let odm = |d: &Option<DMat>| d.as_ref().map_or(0, dm);
            let pair = |p: &Option<(Buf, Buf)>| p.as_ref().map_or(0, |(a, b)| a.bytes + b.bytes);
            let (mut eng, mut win, mut comp, mut idx, mut idxw, mut cmpw) = (0, 0, 0, 0, 0, 0);
            for l in &layers {
                eng += odm(&l.engram_kv);
                win += l.window.bytes;
                comp += l.comp_cache.as_ref().map_or(0, |b| b.bytes) + pair(&l.comp_state);
                idx += pair(&l.idx_codes);
                idxw += odm(&l.idx_q_b) + odm(&l.idx_proj) + odm(&l.idx_k);
                cmpw += odm(&l.comp_kv) + odm(&l.comp_gate);
            }
            let parts = [("Engram projections", eng), ("window KV", win), ("compressed KV + states", comp), ("index keys", idx), ("indexer weights", idxw), ("compressor weights", cmpw)];
            vlog.stage(&g, "layers (rest: attention / shared expert / router / hc weights)", &parts)?;
        }
        let ablate = load_ablate(&g, c)?;
        let (head, out_norm, freqs) = (up(&m.head)?, f32buf(&g, &m.out_norm)?, (f32buf(&g, &m.ropes.0.freqs)?, f32buf(&g, &m.ropes.1.freqs)?));
        let m1s = if exl3.is_some() { (0..2).map(|_| Ok((g.alloc(M1_PART)?, g.upload(&vec![0u32; M1_CNT])?))).collect::<Result<Vec<_>>>()? } else { vec![] };
        vlog.stage(&g, "head, out_norm, rope", &[])?;
        // slot 0's step buffers and staging (a server slot's, `Lane::new`)
        let Lane { h, x, a, qr, q, kvv, o, r, mix_a, mix_f, dpost, router_cnt, tmp, tmp2, iq, iq_codes, iw, score, attn_part, comp_idx, logits, lat, actq, out0, tokp, tokp_host, step_host, topk_host, step_scratch, keep, eng_host, eng_rows, eng_kv, .. } =
            Lane::new(&g, m, max_ctx, vec![])?;
        vlog.stage(&g, "decode step buffers (slot 0)", &[("top-k scratch", step_scratch.bytes), ("score", score.bytes)])?;
        // profiling only, wrong output: on with "1" alone, and said so
        let skip_experts = std::env::var("LUMA_SKIP_EXPERTS").is_ok_and(|v| v == "1");
        if skip_experts {
            eprintln!("warning: LUMA_SKIP_EXPERTS=1: routed experts skipped (profiling only, wrong output)");
        }
        let gm = GpuModel {
            head,
            out_norm,
            freqs,
            m1s,
            h,
            x,
            a,
            qr,
            q,
            kvv,
            o,
            r,
            mix_a,
            mix_f,
            dpost,
            router_cnt,
            tmp,
            tmp2,
            iq,
            iq_codes,
            iw,
            score,
            attn_part,
            comp_idx,
            logits,
            lat,
            actq,
            out0,
            tokp,
            tokp_host,
            step_host,
            topk_host,
            topk: crate::topk::TopK::new(&g)?,
            step_scratch,
            keep,
            lanes: vec![],
            lane: 0,
            topk_k: 0,
            xch: None,
            worker: None,
            arena: None,
            gpu_lane: None,
            lane_tab: None,
            eng_io: None,
            eng_host,
            eng_rows,
            eng_kv,
            eng_ev: c.engram_layers.iter().map(|_| g.event()).collect::<Result<_>>()?,
            ev_fork: g.event()?,
            ev_mix: g.event()?,
            ev_qr: g.event()?,
            ev_iq: g.event()?,
            ev_kv: g.event()?,
            bonus: None,
            pb: None,
            m1r: None,
            pass: None,
            pass_undo: None,
            pass_rows: 0,
            pass_picks: std::sync::Arc::new(crate::handoff::PassPicks::new(c.n_layers, c.n_experts, c.top_k)),
            ds: None,
            skip_experts,
            hybrid: None,
            route_host: None,
            chunk_in: None,
            pre_stream: if prefill::prestage_on() || prefill::pf_prestage_slab() { Some(g.bg_stream()?) } else { None },
            dq_stream: if prefill::dq_ahead_mode() != 0 { Some(g.bg_stream()?) } else { None },
            gu_stream: if prefill::gu_par_on() { Some(g.hi_stream()?) } else { None },
            pre_plan: Vec::new(),
            pre_estage: false,
            pre_guess: false,
            ahead: Default::default(),
            ev_ahead: g.event()?,
            pre_order: Vec::new(),
            pin: None,
            prof_host: std::env::var("LUMA_PROF").is_ok_and(|v| v == "host"),
            warned_nan: false,
            g1p: None,
            images: Vec::new(),
            img_rows: Vec::new(),
            pf_hb: false,
            embed_bf16,
            g1_pick: vec![],
            idx_fp4,
            xch_dev: (0, 0),
            seq_base: 0,
            layers,
            k,
            g,
            m,
            pos: 0,
            max_ctx,
            comp_src: usize::MAX,
            idxk_src: usize::MAX,
            candidates: vec![],
            engram_hist: vec![],
            engram_job: None,
            chunk_plan: Default::default(),
            trade: None,
            chunk_bytes: HashMap::new(),
            engram_lookahead: vec![],
            first_chunk: false,
            mid_prompt: false,
            cpu_moe: if matches!(m.src, crate::model::Source::Gguf(_)) {
                crate::cpu::pool::pin_to(crate::cpu::pool::main_cpu()); // the caller spins too; keep it off the workers' cores
                Some(crate::cpu::moe::CpuMoe::new(crate::cpu::pool::Pool::new(
                    crate::cpu::pool::p_cores(),
                    std::time::Duration::from_millis(200),
                )))
            } else {
                None
            },
            t_experts: 0.0,
            exp0: None,
            g1: None,
            exp1: None,
            g1_split_layer: false,
            g1_spin: None,
            g1_fetch: None,
            n_routed: [0; 3],
            ev0: vec![],
            ev1: vec![],
            evprof: None,
            spin_wait: std::env::var_os("LUMA_SPIN_WAIT").is_some(),
            lookahead: std::env::var("LUMA_LOOKAHEAD").map_or(true, |v| v != "0"),
            router_par: std::env::var("LUMA_ROUTER_PAR").map_or(true, |v| v != "0"),
            fuse_tail: std::env::var("LUMA_FUSE_TAIL").map_or(true, |v| v != "0"),
            step_opt: std::env::var("LUMA_STEP_OPT").map_or(true, |v| v != "0"),
            gpu_topk: std::env::var("LUMA_GPU_TOPK").map_or(true, |v| v != "0"),
            gpu_sample: std::env::var("LUMA_GPU_SAMPLE").map_or(true, |v| v != "0"),
            tokp_ready_pos: usize::MAX,
            defer: crate::handoff::defer().is_some(),
            ablate,
            la2: None,
            la_pred: None,
            l0p: None,
            l2pf_ld: None,
            ablate_on: true,
            prof: std::env::var_os("LUMA_PROF").map(|_| Default::default()),
            progress: None,
            placement_fnv: 0,
            ptimes: Default::default(),
            lend: None,
            elastic_kv: None,
            g1_lend: None,
            pb_slab: None,
        };
        let mut gm = gm;
        if m.engram.is_some() && !c.engram_layers.is_empty() {
            // the model outlives the GpuModel and so the reader (dropped with it)
            let ms: &'static Model = unsafe { std::mem::transmute::<&Model, &'static Model>(m) };
            gm.eng_io = Some(engram_io::EngramReader::new(ms, gm.eng_host.host_ptr() as *mut f32, gm.eng_host.bytes / 4)?);
        }
        vlog.stage(&gm.g, "top-k, events, Engram reader", &[])?;
        // prefill buffers before the experts take the rest of VRAM (the device memory they take: LUMA_LEND's
        // budget for the tail)
        // LUMA_LEND (LUMA_LEND_SLAB=0: the old free / allocate per prompt): the buffers carved from one slab of
        // exactly their size, which the tail then borrows; LUMA_LEND_EXTRA_MB=N makes the slab N MB larger (taken from
        // GPU0's base expert store, placed after it), so the tail holds more experts between prompts
        let lend_slab = std::env::var("LUMA_LEND").is_ok_and(|v| !v.is_empty() && v != "0") && std::env::var("LUMA_LEND_SLAB").map_or(true, |v| v != "0");
        let pb_vram = if lend_slab {
            PrefillBufs::extent(&gm.g, m, pl.prefill_chunk, max_ctx, false)?
        } else {
            let free_pre = gm.g.mem_info()?.0;
            gm.pb = Some(PrefillBufs::new(&gm.g, m, pl.prefill_chunk, max_ctx, false)?);
            free_pre.saturating_sub(gm.g.mem_info()?.0)
        };
        if lend_slab {
            let extra = std::env::var("LUMA_LEND_EXTRA_MB").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(0) << 20;
            if elastic_kv_on {
                let gran = elastic_gran;
                let pb_base_bytes = (pb_vram + extra).next_multiple_of(gran);
                let pb_base_grans = pb_base_bytes / gran;
                let total_kv_grans = elastic_kv_pool.len();
                let mut pb_vm = gm.g.vm_reserve((pb_base_grans + total_kv_grans) * gran)?;
                for i in 0..pb_base_grans {
                    let Some(gr) = gm.g.vm_create(gran)? else { bail!("elastic kv: out of VRAM creating prefill slab granule {i}/{pb_base_grans}") };
                    pb_vm.map(i, gr)?;
                }
                for (i, gr) in elastic_kv_pool.into_iter().enumerate() {
                    pb_vm.map(pb_base_grans + i, gr)?;
                }
                let slab_bytes = pb_vm.mapped() * gran;
                let pb = gm.g.with_carve(pb_vm.ptr, pb_base_bytes, || {
                    let mut p = PrefillBufs::new(&gm.g, m, pl.prefill_chunk, max_ctx, false)?;
                    p.slab_end = gm.g.alloc(1).map(|b| b.ptr).unwrap_or(pb_vm.ptr + pb_base_bytes as u64);
                    Ok(p)
                })?;
                gm.pb = Some(pb);
                gm.pb_slab = Some(Buf::view(pb_vm.ptr, slab_bytes));
                let margin = std::env::var("LUMA_LEND_MARGIN_MB").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(64) << 20;
                eprintln!("elastic kv: {} KV granules ({:.2} GB) lent to prefill slab ({pb_base_grans} of its own, total {:.2} GB)", total_kv_grans, (total_kv_grans * gran) as f64 / 1e9, slab_bytes as f64 / 1e9);
                gm.elastic_kv = Some(ElasticKv { gran, pb_base_grans, pb_vm, kv: elastic_kv_vms, next_grow_pos: 0, margin });
            } else {
                let slab = gm.g.alloc(pb_vram + extra)?;
                gm.pb = Some(gm.g.with_carve(slab.ptr, slab.bytes, || {
                    let mut p = PrefillBufs::new(&gm.g, m, pl.prefill_chunk, max_ctx, false)?;
                    p.slab_end = gm.g.alloc(1).map(|b| b.ptr).unwrap_or(slab.ptr + slab.bytes as u64);
                    Ok(p)
                })?);
                gm.pb_slab = Some(slab);
            }
        }
        // LUMA_LOOKAHEAD2's scratch: x [dim] f32, logits [n_experts] f32, picks (router_topk: ids, then weights
        // at + 256)
        if crate::handoff::lookahead2() > 0 && pl.slots <= 1 {
            gm.la2 = Some((gm.g.alloc_zeroed(4 * c.dim + 4 * c.n_experts.next_multiple_of(64) + 1024)?, gm.g.event()?, gm.g.event()?, gm.g.hi_stream()?));
        }
        if crate::handoff::l0_pred() && pl.slots <= 1 {
            gm.l0p = Some((gm.g.alloc_zeroed(4 * c.dim + 4 * c.n_experts.next_multiple_of(64) + 1024)?, gm.g.event()?, gm.g.event()?, gm.g.hi_stream()?));
        }
        // LUMA_L2PF_LD (default on where the L2 holds a layer's attention weights, >= 64 MB: the RTX 5090, not the
        // 3090's 6 MB; 0 off): l2_prefetch_attn's real loads on a low-priority stream of their own
        if l2pf_mode() != L2pf::Off && gm.g.l2 >= 64 << 20 && std::env::var("LUMA_L2PF_LD").map_or(true, |v| v != "0") {
            gm.l2pf_ld = Some((gm.g.event()?, gm.g.bg_stream()?));
        }
        if pl.slots > 1 && (crate::handoff::lookahead2() > 0 || crate::handoff::l0_pred()) {
            eprintln!("warning: LUMA_LOOKAHEAD2 and LUMA_L0_PRED run with one slot: off with --slots {}", pl.slots);
        }
        vlog.stage(&gm.g, "prefill buffers", &gm.pb.as_ref().unwrap().vram_parts())?;
        // Several-token passes reuse the slot's decode scratch, never the prefill / lent expert slab.
        if draft_on() && pl.slots <= 1 {
            if let Some(why) = gm.pass_setup()? {
                eprintln!("drafts: off, one token at a time ({why})");
            }
            if let Some(dir) = std::env::var_os("LUMA_DSPARK").filter(|d| !d.is_empty() && gm.pass.is_some()) {
                gm.ds = dspark::Dspark::load(&gm.g, c, std::path::Path::new(&dir), |t, x| gm.m.embed.dequant(t, x))?;
                if gm.ds.is_none() {
                    eprintln!("LUMA_DSPARK: off, GPU {} has no FP4 tensor cores", gm.g.name);
                }
            }
            vlog.stage(&gm.g, "several-token passes", &[])?;
        }
        // the other server decode slots, also before the experts take the rest of VRAM
        if pl.slots > 1 {
            anyhow::ensure!(pl.gpu1_gb == 0.0, "--slots above 1 runs on one GPU (--gpu1-gb 0)");
            gm.lanes.push(None);
            for _ in 1..pl.slots {
                let caches = m.layers.iter().map(|l| Caches::new(&gm.g, m, l, max_ctx)).collect::<Result<_>>()?;
                let mut ln = Lane::new(&gm.g, m, max_ctx, caches)?;
                ln.streams = Some(gm.g.new_streams()?);
                if gm.eng_io.is_some() {
                    let ms: &'static Model = unsafe { std::mem::transmute::<&Model, &'static Model>(m) };
                    ln.eng_io = Some(engram_io::EngramReader::new(ms, ln.eng_host.host_ptr() as *mut f32, ln.eng_host.bytes / 4)?);
                }
                gm.lanes.push(Some(ln));
            }
        }
        vlog.stage(&gm.g, "other server slots", &[])?;
        let gpu0_bytes = if pl.gpu0_gb < 0.0 {
            let (free, _) = gm.g.mem_info()?;
            free.saturating_sub((-pl.gpu0_gb * 1e9) as usize)
        } else {
            (pl.gpu0_gb * 1e9) as usize
        };
        let mut g1_probe: Option<Gpu> = None;
        let gpu1_bytes = if pl.gpu1_gb < 0.0 {
            // GPU1 holds nothing else: its free memory minus headroom and the kernels' scratch.
            // Keep g1 alive across expert placement so GPU1's context & PTX module are only loaded once.
            let g1 = Gpu::new(ordinal + 1)?;
            let (free, _) = g1.mem_info()?;
            gm.g.bind();
            g1_probe = Some(g1);
            // leave room for GPU1's prefill buffers (x16, out, rows/wrow at tmax; scratch at sub; double-buffered w16)
            let g1_chunk = pl.prefill_chunk.max(pf_chunk_adapt());
            let pre1 = if pl.prefill_chunk > 0 {
                let sub = std::env::var("LUMA_PREFILL_SUB").ok().and_then(|v| v.parse().ok()).unwrap_or(2048usize).clamp(1, g1_chunk);
                let (batch, slots) = g1_batch_rows(g1_chunk, pl.prefill_chunk, sub);
                batch * c.dim * (4 + 2 * slots) + g1_chunk * 64 + sub * (c.dim * 10 + c.inter * 10) + 6 * c.inter * c.dim * 2 + (192 << 20)
            } else {
                0
            };
            let budget = free.saturating_sub((-pl.gpu1_gb * 1e9) as usize + pre1);
            if vlog.on {
                eprintln!("vram: GPU1 expert budget {:.1} MB (free {:.3} GB, prefill {:.1} MB, reserve {:.3} GB)", budget as f64 / 1e6, free as f64 / 1e9, pre1 as f64 / 1e6, -pl.gpu1_gb);
            }
            budget
        } else {
            (pl.gpu1_gb * 1e9) as usize
        };
        let rank: Option<Vec<(usize, usize)>> = match &pl.rank {
            None => None,
            Some(p) => {
                let v: Vec<(usize, usize, u64)> = serde_json::from_slice(&std::fs::read(p)?)?;
                // a ranking of another model would index past this one's layers or experts
                if let Some(&(l, e, _)) = v.iter().find(|&&(l, e, _)| l >= c.n_layers || e >= c.n_experts) {
                    bail!("--rank {}: layer {l} expert {e} is outside this model ({} layers x {} experts)", p.display(), c.n_layers, c.n_experts);
                }
                let mut seen = std::collections::HashSet::new();
                let mut r: Vec<(usize, usize)> = v.into_iter().map(|(l, e, _)| (l, e)).filter(|x| seen.insert(*x)).collect();
                // experts the ranking does not cover go last, layer-major
                for e in 0..c.n_experts {
                    for l in 0..c.n_layers {
                        if seen.insert((l, e)) {
                            r.push((l, e));
                        }
                    }
                }
                // LUMA_RANK_COUNTS=a.json:b.json:...: decode pick counts (LUMA_ROUTE_COUNTS files, missing ones
                // skipped) summed and used as the order, ties in --rank's: the placement follows measured usage
                if let Ok(files) = std::env::var("LUMA_RANK_COUNTS") {
                    let mut cnt: std::collections::HashMap<(usize, usize), u64> = Default::default();
                    for f in files.split(':').filter(|f| !f.is_empty()) {
                        if let Some(v) = std::fs::read(f).ok().and_then(|b| serde_json::from_slice::<Vec<(usize, usize, u64)>>(&b).ok()) {
                            for (l, e, n) in v {
                                *cnt.entry((l, e)).or_default() += n;
                            }
                        }
                    }
                    let picks: u64 = cnt.values().sum();
                    r.sort_by_key(|k| std::cmp::Reverse(cnt.get(k).copied().unwrap_or(0))); // stable: ties keep --rank order
                    eprintln!("expert order: {picks} counted decode picks ({files})");
                }
                Some(r)
            }
        };
        // LUMA_DROP_CACHE before the arena (the model files' pages, LUMA_DROP_CACHE_DIRS'): the dense half and Engram
        // projections are uploaded by now; the arena reads by O_DIRECT, and so does GPU0's store (unless
        // LUMA_LOAD_SERIAL=1), alongside which the drops then run (0.4-0.6 s). What is read later (the file tier, cold
        // tails, embedding rows, Engram rows) faults back in from the files
        let arena_next = gm.cpu_moe.is_some() && std::env::var_os("LUMA_SYNC_MOE").is_none() && pl.arena_gb > 0.0;
        let drop_files = || {
            crate::model::drop_page_cache("model files, before the arena", || m.drop_pages() + exl3.as_ref().map_or(0, |st| st.drop_pages()));
            // LUMA_DROP_CACHE_DIRS=DIR:...: also every file's pages under these (another model's, cached while it ran):
            // the arena then comes from free memory instead of reclaiming them, on huge pages and sooner
            if let Some(dirs) = std::env::var("LUMA_DROP_CACHE_DIRS").ok().filter(|d| !d.is_empty()) {
                crate::model::drop_page_cache("LUMA_DROP_CACHE_DIRS, before the arena", || crate::model::drop_dir_pages(&dirs));
            }
        };
        let mut dropped = false;
        let mut g1_slab_init: Option<Buf> = None;
        let g1_lend_mode = std::env::var("LUMA_G1_LEND").ok().filter(|v| !v.is_empty() && v != "0");
        if gpu0_bytes > 0 || gpu1_bytes > 0 {
            let (mut a, b) = crate::experts::place(m, rank.as_deref(), gpu0_bytes, gpu1_bytes);
            // LUMA_GPU0_EXPERTS=N: at most the first N placed GPU0 experts (A/B runs at a fixed placement)
            if let Some(n) = std::env::var("LUMA_GPU0_EXPERTS").ok().and_then(|v| v.parse::<usize>().ok()) {
                a.truncate(n);
            }
            if !a.is_empty() {
                // (a GGUF model's store: read by O_DIRECT, so the drops do not take its pages from under it)
                dropped = arena_next && !crate::experts::load_serial() && matches!(m.src, crate::model::Source::Gguf(_));
                gm.exp0 = Some(std::thread::scope(|s| {
                    let d = dropped.then(|| s.spawn(drop_files));
                    let st = crate::experts::GpuExperts::new(&gm.g, m, &a);
                    if let Some(d) = d {
                        d.join().expect("page cache drop thread");
                    }
                    st
                })?);
            }
            if !b.is_empty() {
                let g1 = match g1_probe.take() {
                    Some(g1) => {
                        g1.bind();
                        g1
                    }
                    None => Gpu::new(ordinal + 1)?,
                };
                gm.exp1 = Some(crate::experts::GpuExperts::new(&g1, m, &b)?);
                if pl.prefill_chunk > 0 {
                    let g1_tmax = pl.prefill_chunk.max(pf_chunk_adapt());
                    let g1_batch = g1_batch_rows(g1_tmax, pl.prefill_chunk, gm.pb.as_ref().unwrap().sub);
                    let has_any_ffn_abl = gm.ablate.iter().any(|s| s[ABL_FFN].is_some());
                    let new = || prefill::Gpu1Prefill::new(&gm.g, &g1, m, g1_batch, g1_tmax, gm.pb.as_ref().unwrap().sub, has_any_ffn_abl, None);
                    gm.g1p = Some(if g1_lend_mode.is_some() && pl.slots <= 1 && std::env::var("LUMA_LEND").is_ok_and(|v| !v.is_empty() && v != "0") && pl.arena_gb > 0.0 {
                        // the slab is exactly the buffers' size, so the tail it lends to holds the same experts at every start
                        let slab = g1.alloc(prefill::extent(&g1, new)?.next_multiple_of(2 << 20))?;
                        let g1p = g1.with_carve(slab.ptr, slab.bytes, new)?;
                        g1_slab_init = Some(slab);
                        g1p
                    } else {
                        new()?
                    });
                }
                // LUMA_G1_SPIN (default on; 0 off): GPU1 waits for the route in a kernel that spins on it and brings over
                // the picks and the experts' input (route_fetch; a layer in two streams: spin_wait) instead of
                // cuStreamWaitValue32, whose polling of host memory starts GPU1's experts a few us later
                if !std::env::var("LUMA_G1_SPIN").is_ok_and(|v| v == "0") {
                    gm.g1_spin = Some(g1.kernel("spin_wait")?);
                    if c.dim % 4 == 0 && c.top_k * pass::PASS_T <= 64 {
                        gm.g1_fetch = Some((g1.kernel("route_fetch")?, g1.alloc(512 + pass::PASS_T * c.dim * 4)?));
                    }
                }
                gm.g1 = Some(g1);
            }
            drop(g1_probe);
            gm.g.bind();
            // placement fnv: one hash of GPU0's (layer, expert) set, so A/B runs can check they compared the
            // same placement (after Strata's DS4_PLACE_HASH)
            let mut ps: Vec<(usize, usize)> = a.clone();
            ps.sort_unstable();
            let mut ph = ps.iter().fold(0xcbf29ce484222325u64, |h, &(l, e)| (h ^ (l * 1024 + e) as u64).wrapping_mul(0x100000001b3));
            if !b.is_empty() {
                let mut ps1: Vec<(usize, usize)> = b.clone();
                ps1.sort_unstable();
                ph = (ph ^ 0x51a7_0001u64).wrapping_mul(0x100000001b3);
                ph = ps1.iter().fold(ph, |h, &(l, e)| (h ^ (l * 1024 + e) as u64).wrapping_mul(0x100000001b3));
            }
            eprintln!("experts resident: GPU0 {} ({:.1} GB), GPU1 {} ({:.1} GB); placement fnv {ph:016x}", a.len(), gm.exp0.as_ref().map_or(0, |x| x.bytes) as f64 / 1e9, b.len(), gm.exp1.as_ref().map_or(0, |x| x.bytes) as f64 / 1e9);
            gm.placement_fnv = ph;
            // LUMA_ARENA_HASH: GPU0's store too (exactness of its loader)
            if std::env::var_os("LUMA_ARENA_HASH").is_some() && let Some(s) = gm.exp0.as_ref() {
                eprintln!("GPU0 store sha256 {}", s.sha256(&gm.g, m)?.iter().map(|b| format!("{b:02x}")).collect::<String>());
            }
        }
        vlog.stage(&gm.g, &format!("GPU experts (budget {:.1} MB)", gpu0_bytes as f64 / 1e6), &[("expert store", gm.exp0.as_ref().map_or(0, |x| x.bytes))])?;
        // the other slots' GPU-expert scratch
        if let Some(e) = gm.exp0.as_ref() {
            anyhow::ensure!(pl.slots <= 1 || e.is_fast(), "--slots above 1 needs the fast expert kernels (no LUMA_OLD_MOE)");
            for ln in gm.lanes.iter_mut().flatten() {
                ln.exp_scratch = Some(e.new_scratch(&gm.g)?);
            }
        }
        if gm.cpu_moe.is_some() && std::env::var_os("LUMA_SYNC_MOE").is_none() {
            // the CPU worker owns the pool from here on
            gm.cpu_moe = None;
            // one exchange per server decode slot
            let xchs: Vec<std::sync::Arc<crate::handoff::Xch>> = (0..pl.slots.max(1)).map(|_| crate::handoff::Xch::new(c.dim).map(std::sync::Arc::new)).collect::<Result<_>>()?;
            let xch = xchs[0].clone();
            let on_cpu = std::sync::Arc::new(crate::handoff::OnCpu::new(c.n_layers, c.n_experts, |l, e| !gm.exp0.as_ref().is_some_and(|s| s.has(l, e)) && !gm.exp1.as_ref().is_some_and(|s| s.has(l, e))));
            let trades = if pl.slots <= 1 { trade::trades() } else { 0 };
            let ms: &'static Model = unsafe { std::mem::transmute::<&Model, &'static Model>(m) };
            let mut fcache: Option<&'static crate::fcache::FileCache> = None;
            let mut rest_empty = false;
            let rank_order: Vec<(usize, usize)> = if trades > 0 { rank.clone().unwrap_or_else(|| (0..c.n_experts).flat_map(|e| (0..c.n_layers).map(move |l| (l, e))).collect()) } else { vec![] };
            let arena: Option<&'static crate::experts::Arena> = if pl.arena_gb > 0.0 {
                let order: Vec<(usize, usize)> = rank.clone().unwrap_or_else(|| (0..c.n_experts).flat_map(|e| (0..c.n_layers).map(move |l| (l, e))).collect());
                let cpu: Vec<(usize, usize)> = order.into_iter().filter(|&(l, e)| on_cpu.get(l, e)).collect();
                // the page cache drops (drop_files), unless they ran alongside GPU0's store upload
                if !dropped {
                    drop_files();
                }
                let t = std::time::Instant::now();
                let (a, rest) = crate::experts::Arena::new(m, &cpu, (pl.arena_gb * 1e9) as usize, trade::spare_bytes(m, trades))?;
                eprintln!("arena: {} experts, {:.1} GB in {:.0} s; {} left in the file; {:.1} GB of the process on huge pages", a.count(), a.bytes as f64 / 1e9, t.elapsed().as_secs_f64(), rest.len(), crate::experts::anon_huge_gb());
                // explicit exactness diagnostic, excluded from the arena load timer.
                if std::env::var_os("LUMA_ARENA_HASH").is_some() {
                    let hash = a.sha256();
                    let mut hex = [0u8; 64];
                    let digits = b"0123456789abcdef";
                    for (i, &b) in hash.iter().enumerate() {
                        hex[2 * i] = digits[(b >> 4) as usize];
                        hex[2 * i + 1] = digits[(b & 15) as usize];
                    }
                    eprintln!("arena sha256 {} ({} bytes)", std::str::from_utf8(&hex).unwrap(), a.bytes);
                }
                // LUMA_FCACHE_GB: the adaptive cache of the file-tier experts (the CPU's that missed the arena)
                if crate::fcache::gb() > 0.0 && !rest.is_empty() {
                    let fc = crate::fcache::FileCache::new(m, &rest, crate::fcache::gb())?;
                    let (n, sz) = fc.slots();
                    eprintln!("fcache: {n} slots of {:.1} MB ({:.2} GB) for the {} file-tier experts", sz as f64 / 1e6, (n * sz) as f64 / 1e9, rest.len());
                    let fc: &'static crate::fcache::FileCache = Box::leak(Box::new(fc));
                    crate::fcache::FileCache::spawn(fc, ms);
                    fcache = Some(fc);
                }
                rest_empty = rest.is_empty();
                Some(Box::leak(Box::new(a)))
            } else {
                None
            };
            gm.arena = arena;
            if let Some(a) = arena {
                let mut po = vec![Vec::new(); c.n_layers];
                let order: Vec<(usize, usize)> = rank.clone().unwrap_or_else(|| (0..c.n_experts).flat_map(|e| (0..c.n_layers).map(move |l| (l, e))).collect());
                for (l, e) in order {
                    // (its users skip what is on a GPU: LUMA_TRADE changes that)
                    if trades > 0 || on_cpu.get(l, e) && a.get(l, e).is_some() {
                        po[l].push(e);
                    }
                }
                gm.pre_order = po;
            }
            let mut lane_host = None;
            // LUMA_LANE: the arena's device address for the CPU worker's plans, and the lane's scratch (one slot only)
            if let (Some(a), Some(table), true) = (arena, crate::handoff::lane(), pl.slots <= 1) {
                let dev = a.buf.dev_ptr(&gm.g)?;
                crate::handoff::LANE_ARENA_DEV.store(dev, std::sync::atomic::Ordering::Relaxed);
                gm.gpu_lane = Some(gm.g.alloc(lane_scratch_bytes(c.dim))?);
                if gm.exp0.is_some() {
                    let atab: Vec<u64> = (0..c.n_layers).flat_map(|l| (0..c.n_experts).map(move |e| (l, e))).flat_map(|x| trade::lane_entry(m, a, dev, gm.exp1.as_ref().is_some_and(|s1| s1.has(x.0, x.1)), x)).collect();
                    let btab: [u32; 8] = std::array::from_fn(|i| table[i] as u32);
                    gm.lane_tab = Some((gm.g.upload(&atab)?, gm.g.upload(&btab)?));
                    lane_host = Some((atab, gm.lane_tab.as_ref().map_or(0, |t| t.0.ptr), dev));
                    if crate::handoff::lane_span2_on() {
                        crate::handoff::LANE_SPAN2_ACTIVE.store(true, std::sync::atomic::Ordering::Relaxed);
                    }
                }
                eprintln!("lane: GPU0 computes the last CPU expert's last h blocks, by CPU expert count {:?} (LUMA_LANE)", table);
            }
            if arena.is_some() && std::env::var("LUMA_HYBRID").map_or(true, |v| v != "0") {
                gm.hybrid = Some(Box::new(prefill::Hybrid::new(&gm.g, m)?));
            }
            // LUMA_LEND: the tail that takes the prefill buffers' VRAM between prompts (struct Lend): the next
            // experts in placement order that are in the arena and fit, each layer's T16 ones of one K as the store needs
            let mut lent = None;
            if let Some(mode) = std::env::var("LUMA_LEND").ok().filter(|v| !v.is_empty() && v != "0") {
                anyhow::ensure!(
                    pl.slots <= 1 && gm.exp0.as_ref().is_some_and(|e| e.is_fast()) && arena.is_some() && gm.pb.is_some(),
                    "LUMA_LEND needs one slot, GPU0's fast expert store, an arena and prefill buffers"
                );
                let a = arena.unwrap();
                let margin = std::env::var("LUMA_LEND_MARGIN_MB").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(64) << 20;
                let cap = gm.pb_slab.as_ref().map_or(pb_vram, |s| s.bytes).saturating_sub(margin);
                let al = |n: usize| n.next_multiple_of(256);
                // the trellis (T16 / EXL3 mul1) types of an expert's gate / up and down, None for codebook ones
                let k2 = |l: usize, e: usize| {
                    let x = &m.layers[l].experts[e];
                    let tr = |ty: crate::gguf::GType| crate::t16::k2(ty).map(|_| ty);
                    (tr(x.gate.ty), tr(x.down.ty))
                };
                let dual_k = crate::experts::gpu_dual_k();
                let mut layer_k: Vec<Vec<(crate::gguf::GType, crate::gguf::GType)>> = vec![vec![]; c.n_layers];
                let mut layer_iq: Vec<bool> = vec![false; c.n_layers];
                for l in 0..c.n_layers {
                    for e in (0..c.n_experts).filter(|&e| gm.exp0.as_ref().is_some_and(|s| s.has(l, e))) {
                        match k2(l, e) {
                            (Some(ga), Some(gb)) => {
                                if !layer_k[l].contains(&(ga, gb)) {
                                    layer_k[l].push((ga, gb));
                                }
                            }
                            (None, None) => layer_iq[l] = true,
                            _ => {}
                        }
                    }
                }
                let order: Vec<(usize, usize)> = rank.clone().unwrap_or_else(|| (0..c.n_experts).flat_map(|e| (0..c.n_layers).map(move |l| (l, e))).collect());
                let (mut items, mut used) = (vec![], 0usize);
                // LUMA_LEND_ADAPT: every expert the tail could hold (in the arena, computed by the CPU, of its
                // layer's T16 kind(s)), in placement order, with its bytes
                let mut cands: Vec<((usize, usize), usize)> = vec![];
                let mask: Vec<Vec<std::sync::atomic::AtomicBool>> = (0..c.n_layers).map(|_| (0..c.n_experts).map(|_| std::sync::atomic::AtomicBool::new(false)).collect()).collect();
                for (l, e) in order {
                    let Some(s) = a.get(l, e).filter(|_| on_cpu.get(l, e)) else { continue };
                    let max_k = if dual_k && !layer_iq[l] { 2 } else { 1 };
                    let ok = match k2(l, e) {
                        (Some(ga), Some(gb)) => layer_k[l].contains(&(ga, gb)) || layer_k[l].len() < max_k,
                        (None, None) => layer_k[l].len() <= 1,
                        _ => false,
                    };
                    let sz: usize = s.iter().map(|b| al(b.len())).sum();
                    if ok {
                        match k2(l, e) {
                            (Some(ga), Some(gb)) => {
                                if !layer_k[l].contains(&(ga, gb)) {
                                    layer_k[l].push((ga, gb));
                                }
                            }
                            (None, None) => layer_iq[l] = true,
                            _ => {}
                        }
                        cands.push(((l, e), sz));
                    }
                    if ok && used + sz <= cap {
                        items.push((l, e));
                        used += sz;
                        mask[l][e].store(true, std::sync::atomic::Ordering::Relaxed);
                    }
                }
                // the stores' own, should LUMA_TRADE put them into RAM
                let size = |l: usize, e: usize| {
                    let x = &m.layers[l].experts[e];
                    al(x.gate.bytes().len()) + al(x.up.bytes().len()) + al(x.down.bytes().len())
                };
                let stored: Vec<((usize, usize), usize)> = (0..if trades > 0 { c.n_layers } else { 0 }).flat_map(|l| (0..c.n_experts).map(move |e| (l, e))).filter(|&(l, e)| !on_cpu.get(l, e)).map(|(l, e)| ((l, e), size(l, e))).collect();
                let fits = |k: &[Vec<(crate::gguf::GType, crate::gguf::GType)>], (l, e): (usize, usize)| matches!(k2(l, e), (Some(a), Some(b)) if k[l].contains(&(a, b)));
                cands.extend(stored.iter().filter(|x| fits(&layer_k, x.0)));
                eprintln!("lend: {} more GPU0 experts ({:.2} GB) in the prefill buffers' {:.2} GB between prompts", items.len(), used as f64 / 1e9, pb_vram as f64 / 1e9);
                let adapt = std::env::var("LUMA_LEND_ADAPT").is_ok_and(|v| !v.is_empty() && v != "0");
                let recent = if adapt { (0..c.n_layers * c.n_experts).map(|_| std::sync::atomic::AtomicU32::new(0)).collect() } else { vec![] };
                let mask1: Vec<Vec<std::sync::atomic::AtomicBool>> = (0..c.n_layers).map(|_| (0..c.n_experts).map(|_| std::sync::atomic::AtomicBool::new(false)).collect()).collect();
                let flag = std::sync::Arc::new(crate::handoff::Lent { on: std::sync::atomic::AtomicBool::new(false), mask, on1: std::sync::atomic::AtomicBool::new(false), mask1, recent, decoded: (0..if trades > 0 { c.n_layers * c.n_experts } else { 0 }).map(|_| std::sync::atomic::AtomicU32::new(0)).collect() });
                lent = Some(flag.clone());
                let mut kinds1 = vec![vec![]; c.n_layers];
                let on_after = std::env::var("LUMA_LEND_ON").ok().and_then(|v| v.parse().ok()).unwrap_or(16);
                let feed = std::env::var("LUMA_LEND_FEED").ok().and_then(|v| v.parse().ok()).unwrap_or(256);
                let reselect = std::env::var("LUMA_LEND_RESELECT").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
                let swap = std::env::var("LUMA_LEND_SWAP").is_ok_and(|v| v == "1");
                let keep_max = std::env::var("LUMA_LEND_KEEP").ok().and_then(|v| v.parse().ok()).unwrap_or(0usize).min(pl.prefill_chunk);
                let defrag = std::env::var("LUMA_LEND_DEFRAG").is_ok_and(|v| v == "1");
                let first_reselect = std::env::var("LUMA_LEND_FIRST").ok().and_then(|v| v.parse().ok()).unwrap_or(0usize);
                let cur_reselect = if first_reselect > 0 && reselect > 0 { first_reselect.min(reselect) } else { reselect };
                let decay = std::env::var("LUMA_LEND_DECAY").ok().and_then(|v| v.parse::<f64>().ok()).unwrap_or(0.5).clamp(0.0, 1.0);
                let hyst = std::env::var("LUMA_LEND_HYST").ok().and_then(|v| v.parse::<f64>().ok()).unwrap_or(1.0);
                let swap_on = std::env::var("LUMA_LEND_SWAP_ON").ok().and_then(|v| v.parse().ok()).unwrap_or(0usize);
                if let (Some(g1_slab), Some(g1), Some(e1)) = (g1_slab_init.take(), gm.g1.as_ref(), gm.exp1.as_ref()) {
                    if e1.is_fast() {
                        let g1_cap = g1_slab.bytes.saturating_sub(32 << 20);
                        let mut g1_k: Vec<Vec<(crate::gguf::GType, crate::gguf::GType)>> = vec![vec![]; c.n_layers];
                        let mut g1_iq: Vec<bool> = vec![false; c.n_layers];
                        for l in 0..c.n_layers {
                            for e in (0..c.n_experts).filter(|&e| e1.has(l, e)) {
                                match k2(l, e) {
                                    (Some(ga), Some(gb)) => if !g1_k[l].contains(&(ga, gb)) { g1_k[l].push((ga, gb)); },
                                    (None, None) => g1_iq[l] = true,
                                    _ => {}
                                }
                            }
                        }
                        let g0_init: std::collections::HashSet<(usize, usize)> = items.iter().copied().collect();
                        let order1: Vec<(usize, usize)> = rank.clone().unwrap_or_else(|| (0..c.n_experts).flat_map(|e| (0..c.n_layers).map(move |l| (l, e))).collect());
                        let (mut items1, mut cands1, mut u1) = (vec![], vec![], 0usize);
                        for (l, e) in order1 {
                            let Some(s) = a.get(l, e).filter(|_| on_cpu.get(l, e)) else { continue };
                            let max_k = if dual_k && !g1_iq[l] { 2 } else { 1 };
                            let ok = match k2(l, e) {
                                (Some(ga), Some(gb)) => g1_k[l].contains(&(ga, gb)) || g1_k[l].len() < max_k,
                                (None, None) => g1_k[l].len() <= 1,
                                _ => false,
                            };
                            if ok {
                                match k2(l, e) {
                                    (Some(ga), Some(gb)) => if !g1_k[l].contains(&(ga, gb)) { g1_k[l].push((ga, gb)); },
                                    (None, None) => g1_iq[l] = true,
                                    _ => {}
                                }
                                let sz: usize = s.iter().map(|b| al(b.len())).sum();
                                cands1.push(((l, e), sz));
                                if !g0_init.contains(&(l, e)) && u1 + sz <= g1_cap {
                                    items1.push((l, e));
                                    u1 += sz;
                                }
                            }
                        }
                        cands1.extend(stored.iter().filter(|x| fits(&g1_k, x.0)));
                        kinds1 = g1_k;
                        let nwords = (c.n_layers * c.n_experts).div_ceil(32);
                        let g0_mask_buf = gm.g.alloc_zeroed(nwords * 4)?;
                        let g1_bg = g1.bg_stream()?;
                        gm.g.bind();
                        // LUMA_G1_KEEP (default on; 0 off: a short prompt takes the whole slab as any other)
                        let mut short = vec![];
                        if let Some(full) = gm.g1p.as_ref().filter(|_| keep_max > 0 && !std::env::var("LUMA_G1_KEEP").is_ok_and(|v| v == "0")) {
                            let end = g1_slab.ptr + g1_slab.bytes as u64;
                            for rows in [512, 1024, 2048].into_iter().filter(|&n| n < 2 * keep_max && n <= full.batch) {
                                let new = || prefill::Gpu1Prefill::new(&gm.g, g1, m, (rows, 1), rows, rows, gm.ablate.iter().any(|s| s[ABL_FFN].is_some()), Some(full));
                                let need = prefill::extent(g1, new)?;
                                let at = (end - need as u64) & !4095;
                                short.push((Some(g1.with_carve(at, (end - at) as usize, new)?), at));
                            }
                            gm.g.bind();
                        }
                        let g1_adapt = adapt && g1_lend_mode.as_deref() != Some("static");
                        eprintln!("g1 lend: {} more GPU1 experts ({:.2} GB, {}) in GPU1 prefill buffers' {:.2} GB", items1.len(), u1 as f64 / 1e9, if g1_adapt { "adaptive" } else { "static" }, g1_slab.bytes as f64 / 1e9);
                        gm.g1_lend = Some(G1Lend { on_cpu: on_cpu.clone(), slab: g1_slab, parked: None, bg: g1_bg, cands: cands1, cap: g1_cap, adapt: g1_adapt, defrag, hyst, g0_mask_buf, g0_mask_host: vec![0u32; nwords], mask_active: false, on_after, swap_on, steps: 0, post: None, short, used: None });
                    }
                }
                if trades > 0 {
                    // (every expert's place is a store or the arena, and both tails are picked again by use)
                    let ok = swap && adapt && reselect > 0 && rest_empty && fcache.is_none() && gm.exp1.is_none() == gm.g1_lend.is_none() && gm.g1_lend.as_ref().is_none_or(|x| x.adapt) && std::env::var("LUMA_ROUTE_BIAS").map_or(true, |v| v.parse() == Ok(0f32));
                    if ok {
                        gm.trade = Some(trade::Trader::new(trades, ms, a, on_cpu.clone(), flag.clone(), [layer_k, kinds1], &rank_order, lane_host.take())?);
                        eprintln!("trades: up to {trades} experts of the GPU stores for RAM's at a re-pick, {:.0} MB of spare room", trade::spare_bytes(m, trades) as f64 / 1e6);
                    } else {
                        eprintln!("warning: LUMA_TRADE needs LUMA_LEND with LUMA_LEND_ADAPT, _SWAP and _RESELECT, on every GPU (LUMA_G1_LEND), no route bias and no expert left in the file: off");
                    }
                }
                gm.lend = Some(Lend { decay, on_cpu: on_cpu.clone(), items, flag, bg: gm.g.bg_stream()?, sync: mode == "sync", tmax: pl.prefill_chunk, parked: None, adapt_saved: None, t0: None, on_after, steps: 0, feed, cands, cap, reselect, on_steps: 0, swap, keep_max, kept: None, post: None, defrag, first_reselect, cur_reselect, hyst, swap_on });
            }
            gm.worker = Some(crate::handoff::CpuWorker::spawn(ms, xchs.clone(), on_cpu, lent, gm.pass_picks.clone(), c.top_k, arena, fcache));
            let d0 = xch.buf.dev_ptr(&gm.g)?;
            let d1 = match gm.g1.as_ref() { Some(g1) => xch.buf.dev_ptr(g1)?, None => 0 };
            for (ln, x) in gm.lanes.iter_mut().skip(1).zip(&xchs[1..]) {
                let ln = ln.as_mut().expect("slot state");
                (ln.xch_dev, ln.xch) = ((x.buf.dev_ptr(&gm.g)?, 0), Some(x.clone()));
            }
            gm.g.bind();
            gm.xch = Some(xch);
            gm.xch_dev = (d0, d1);
        }
        if let Some(x) = std::env::var("LUMA_ROUTE_BIAS").ok().and_then(|v| v.parse::<f32>().ok()) {
            let mut b = vec![0f32; c.n_layers * c.n_experts];
            for l in 0..c.n_layers {
                for e in 0..c.n_experts {
                    if gm.exp0.as_ref().is_some_and(|s| s.has(l, e)) || gm.exp1.as_ref().is_some_and(|s| s.has(l, e)) {
                        b[l * c.n_experts + e] = x;
                    }
                }
            }
            gm.bonus = Some(gm.g.upload(&b)?);
            eprintln!("route bias {x} toward GPU-resident experts (changes the model's routing)");
        }
        if std::env::var_os("LUMA_EVPROF").is_some() {
            for _ in 0..c.n_layers * EV_N {
                gm.ev0.push(gm.g.timed_event()?);
            }
            if let Some(g1) = gm.g1.as_ref() {
                for _ in 0..c.n_layers * 2 {
                    gm.ev1.push(g1.timed_event()?);
                }
                gm.g.bind();
            }
            gm.evprof = Some(Default::default());
        }
        vlog.stage(&gm.g, "expert scratch, exchange, hybrid prefill, route bias", &[])?;
        // [pred] LUMA_LOOKAHEAD_P=<file>: after placement (from the headroom), so the GPU experts are the same
        if let Some(p) = std::env::var_os("LUMA_LOOKAHEAD_P").filter(|v| !v.is_empty()) {
            if gm.lookahead && pl.slots <= 1 {
                gm.la_pred = Some(LaPred::load(&gm.g, m, std::path::Path::new(&p), gm.m1r.as_ref().map(|r| &r[0].0))?);
                vlog.stage(&gm.g, "lookahead predictor", &[])?;
            } else {
                eprintln!("warning: LUMA_LOOKAHEAD_P not loaded: the decode lookahead runs with one slot and LUMA_LOOKAHEAD on (--slots {})", pl.slots);
            }
        }
        anyhow::ensure!(pl.slots <= 1 || gm.worker.is_some(), "--slots above 1 needs the CPU expert worker (GGUF model, no LUMA_SYNC_MOE)");
        // prefill's helper threads made now, not inside the first prompt's time to first token (made
        // lazily, the 137 threads added 1-5 s to the first turn on the loaded box)
        prefill::warm_helpers(m.engram.is_some());
        // LUMA_WARM (default on; 0 off): the first prompt's GEMM library loading and pinned buffers paid now (models
        // made for prefill: a prefill chunk set)
        if prefill::warm_on() && pl.prefill_chunk > 0 {
            gm.warm()?;
        }
        Ok(gm)
    }

    /// LUMA_VRAM_LOG=1: device memory in use now (after a prefill / decode: the lazily created cuBLAS
    /// handles and workspaces included)
    pub fn vram_note(&self, what: &str) -> Result<()> {
        if std::env::var_os("LUMA_VRAM_LOG").is_some() {
            let (free, total) = self.g.mem_info()?;
            eprintln!("vram: after {what}: used {:.3} GB, free {:.3} GB", (total - free) as f64 / 1e9, free as f64 / 1e9);
        }
        Ok(())
    }

    /// True when at least one routed expert is on neither GPU store nor the RAM arena (lives in the GGUF file tier).
    pub(crate) fn has_file_experts(&self) -> bool {
        let c = &self.m.cfg;
        let Some(arena) = self.arena else { return true };
        for l in 0..c.n_layers {
            for e in 0..c.n_experts {
                if !self.exp0.as_ref().is_some_and(|s| s.has(l, e))
                    && !self.exp1.as_ref().is_some_and(|s| s.has(l, e))
                    && arena.get(l, e).is_none()
                {
                    return true;
                }
            }
        }
        false
    }

    /// LUMA_LEND_ADAPT's recent pick counts (prefill adds its tokens per expert)
    pub(crate) fn lend_recent(&self) -> Option<&[std::sync::atomic::AtomicU32]> {
        self.lend.as_ref().map(|l| l.flag.recent.as_slice())
    }

    /// LUMA_G1_LEND: drop GPU1's lent tail and restore `g1p` before a prefill pass.
    fn g1_unpark(&mut self) -> Result<()> {
        let (Some(g1l), Some(g1), Some(e1)) = (self.g1_lend.as_mut(), self.g1.as_ref(), self.exp1.as_mut()) else { return Ok(()) };
        if let Some(i) = g1l.used.take() {
            g1l.short[i].0 = self.g1p.take();
        }
        if self.g1p.is_some() {
            return Ok(());
        }
        g1.sync_all()?;
        if let Some(ld) = self.lend.as_ref() {
            ld.flag.on1.store(false, std::sync::atomic::Ordering::SeqCst);
        }
        g1l.mask_active = false;
        g1l.post = None;
        e1.tail_end(g1, &g1l.bg)?;
        self.g1p = g1l.parked.take();
        self.g.bind();
        Ok(())
    }

    /// GPU1's buffers for a prompt of `n` tokens that keeps GPU0's tail on: the short ones, GPU1's tail on but for its experts
    /// there; else `g1_unpark`
    fn g1_keep(&mut self, n: usize) -> Result<()> {
        let (Some(g1l), Some(g1), Some(e1), Some(ld)) = (self.g1_lend.as_mut(), self.g1.as_ref(), self.exp1.as_mut(), self.lend.as_ref()) else { return Ok(()) };
        let fit = g1l.short.iter().position(|(p, _)| p.as_ref().is_some_and(|p| p.batch >= n));
        let (Some(i), None, Some((start, bytes))) = (fit.filter(|_| e1.tail_info().is_some_and(|t| t.2)), self.g1p.as_ref(), e1.tail_span()) else { return self.g1_unpark() };
        let at = g1l.short[i].1;
        if at <= start {
            return self.g1_unpark();
        }
        g1.sync_all()?;
        let ne = self.m.cfg.n_experts;
        // a re-pick in flight: finished first
        if e1.tail_swapping() {
            e1.tail_feed(g1, &g1l.bg, usize::MAX)?;
            g1.sync_bg(&g1l.bg)?;
            if let Some((entering, _)) = e1.tail_swap_poll(g1)? {
                self.g.bind();
                g1l.patch_mask(&self.g, ne, &entering, &[], &ld.flag)?;
            }
        }
        g1l.post = None;
        let (gone, _) = e1.tail_evict(g1, &g1l.bg, at, (start + bytes as u64).max(at))?;
        self.g.bind();
        g1l.patch_mask(&self.g, ne, &[], &gone, &ld.flag)?;
        self.g1p = g1l.short[i].0.take();
        g1l.used = Some(i);
        if std::env::var_os("LUMA_VRAM_LOG").is_some() {
            eprintln!("g1 lend: {n}-token prompt keeps the tail, {} of {} experts left", gone.len(), gone.len() + e1.tail_items().len());
        }
        Ok(())
    }

    /// Enqueue the next batch of background lent-tail uploads on GPU0 (and GPU1 under LUMA_G1_LEND) while a step runs.
    fn lend_feed(&mut self) -> Result<()> {
        let Some(ld) = self.lend.as_ref() else { return Ok(()) };
        let feed = ld.feed;
        if let Some(e0) = self.exp0.as_mut() {
            e0.tail_feed(&self.g, &ld.bg, feed)?;
        }
        if let (Some(g1l), Some(g1), Some(e1)) = (self.g1_lend.as_ref(), self.g1.as_ref(), self.exp1.as_mut()) {
            e1.tail_feed(g1, &g1l.bg, feed)?;
            self.g.bind();
        }
        Ok(())
    }

    /// LUMA_TRADE: a trade's two halves told to the CPU and the lane: what left the stores, what they have now. After whatever
    /// begins or finishes a re-pick.
    fn trade_land(&mut self) -> Result<()> {
        self.trade.as_mut().map_or(Ok(()), |t| t.land(&self.g, [self.exp0.as_ref(), self.exp1.as_ref()]))
    }

    /// The prefill buffers for a prompt; callers put them back in `pb` when it is done. Under LUMA_LEND
    /// the expert tail is switched off and dropped first and the buffers allocated again in its VRAM (between steps).
    pub fn take_pb(&mut self) -> Result<PrefillBufs> {
        let pb = self.take_pb_now()?;
        self.trade_land()?;
        self.trade_prompt()?;
        Ok(pb)
    }

    fn take_pb_now(&mut self) -> Result<PrefillBufs> {
        self.g1_unpark()?;
        // LUMA_LEND_KEEP: a short prompt's buffers still here (no decode step since): dropped, the full set
        // goes where the tail is
        if let Some(ld) = self.lend.as_mut().filter(|l| l.adapt_saved.is_some()) {
            self.g.sync_all()?;
            self.pb = ld.adapt_saved.take();
        }
        if let Some(ld) = self.lend.as_mut().filter(|l| l.kept.is_some()) {
            anyhow::ensure!(self.pb.is_some(), "take_pb: a short prompt's prefill buffers are still in use");
            self.g.sync_all()?;
            self.pb = None;
            (ld.kept, ld.post) = (None, None);
        }
        if let Some(pb) = self.pb.take() {
            return Ok(pb);
        }
        let Some(ld) = self.lend.as_mut() else { bail!("the prefill buffers are in use") };
        let t = std::time::Instant::now();
        // with a slab the buffers come back from `parked` (carved there): new ones would be a second set beside it
        anyhow::ensure!(self.pb_slab.is_none() || ld.parked.is_some(), "take_pb: the prefill buffers were not given back (LUMA_LEND slab)");
        self.g.sync_all()?;
        ld.flag.on.store(false, std::sync::atomic::Ordering::SeqCst);
        self.exp0.as_mut().expect("GPU0 store").tail_end(&self.g, &ld.bg)?;
        // a re-pick still waiting for its switch-in step goes with the tail
        ld.post = None;
        if ld.first_reselect > 0 && ld.reselect > 0 {
            ld.cur_reselect = ld.first_reselect.min(ld.reselect);
        }
        let pb = match ld.parked.take() {
            Some(pb) => pb,
            None => PrefillBufs::new(&self.g, self.m, ld.tmax, self.max_ctx, false)?,
        };
        if std::env::var_os("LUMA_VRAM_LOG").is_some() {
            let (free, _) = self.g.mem_info()?;
            eprintln!("lend: prefill buffers back in {:.1} ms (free {:.3} GB)", t.elapsed().as_secs_f64() * 1e3, free as f64 / 1e9);
        }
        Ok(pb)
    }

    /// LUMA_KV_ELASTIC: ensure all compressed KV and indexer buffers have physical granules mapped through `need_pos`.
    /// When growth is needed, evicts top lent-tail experts cleanly, unmaps top granules from `pb_vm`, maps them into
    /// the KV `VmRange`s, and zero-initializes them. Fast path (no growth) is a single integer comparison.
    pub(crate) fn ensure_kv(&mut self, need_pos: usize) -> Result<()> {
        if need_pos == 0 {
            return Ok(());
        }
        let Some(ek) = self.elastic_kv.as_ref() else { return Ok(()) };
        if need_pos < ek.next_grow_pos {
            return Ok(());
        }
        let gran = ek.gran;
        let need_g: Vec<usize> = ek.kv.iter().map(|b| b.granules(need_pos, gran)).collect();
        let delta: usize = ek.kv.iter().zip(&need_g).map(|(b, &ng)| ng.saturating_sub(b.mapped)).sum();
        if delta > 0 {
            let cur_pb_grans = ek.pb_vm.mapped();
            anyhow::ensure!(cur_pb_grans >= ek.pb_base_grans + delta, "elastic kv: granule deficit ({cur_pb_grans} < {} + {delta})", ek.pb_base_grans);
            let new_pb_grans = cur_pb_grans - delta;
            let new_pb_bytes = new_pb_grans * gran;
            let cut_addr = ek.pb_vm.ptr + new_pb_bytes as u64;
            let margin = ek.margin;
            let pb_ptr = ek.pb_vm.ptr;
            // Evict any lent tail experts overlapping [cut_addr, old_hi)
            if let (Some(ld), Some(e0)) = (self.lend.as_mut(), self.exp0.as_mut()) {
                if e0.tail_info().is_some_and(|i| !i.2) {
                    e0.tail_wait(&self.g, &ld.bg)?;
                    ld.flag.on.store(true, std::sync::atomic::Ordering::SeqCst);
                }
                if e0.tail_swapping() {
                    e0.tail_feed(&self.g, &ld.bg, usize::MAX)?;
                    self.g.sync_bg(&ld.bg)?;
                    if let Some((entering, _)) = e0.tail_swap_poll(&self.g)? {
                        ld.flag.on.store(false, std::sync::atomic::Ordering::SeqCst);
                        for &(l, e) in &entering {
                            ld.flag.mask[l][e].store(true, std::sync::atomic::Ordering::Relaxed);
                        }
                        ld.flag.on.store(true, std::sync::atomic::Ordering::SeqCst);
                    }
                    ld.post = None;
                    if let Some(t) = self.trade.as_mut() {
                        t.land(&self.g, [Some(&*e0), self.exp1.as_ref()])?;
                    }
                }
                if let Some((start, span)) = e0.tail_span() {
                    let hi = start + span as u64;
                    if hi > cut_addr {
                        self.g.sync_all()?;
                        if cut_addr <= start {
                            ld.flag.on.store(false, std::sync::atomic::Ordering::SeqCst);
                            e0.tail_end(&self.g, &ld.bg)?;
                            self.pb = ld.parked.take();
                        } else {
                            let (gone, _) = e0.tail_evict(&self.g, &ld.bg, cut_addr, hi)?;
                            ld.flag.on.store(false, std::sync::atomic::Ordering::SeqCst);
                            for &(l, e) in &gone {
                                ld.flag.mask[l][e].store(false, std::sync::atomic::Ordering::Relaxed);
                            }
                            ld.flag.on.store(true, std::sync::atomic::Ordering::SeqCst);
                            e0.tail_set_span((cut_addr - start) as usize);
                        }
                    }
                }
                ld.cap = new_pb_bytes.saturating_sub(margin);
            }
            self.pb_slab = Some(Buf::view(pb_ptr, new_pb_bytes));
            self.g.sync_all()?;
            let ek = self.elastic_kv.as_mut().unwrap();
            let mut top = cur_pb_grans;
            for (b, &ng) in ek.kv.iter_mut().zip(&need_g) {
                if ng > b.mapped {
                    let old = b.mapped;
                    for i in old..ng {
                        top -= 1;
                        let gr = ek.pb_vm.unmap(top)?;
                        b.vm.map(i, gr)?;
                    }
                    self.g.memset(b.vm.ptr + (old * gran) as u64, (ng - old) * gran)?;
                    b.mapped = ng;
                }
            }
            self.g.sync()?;
            if std::env::var_os("LUMA_VRAM_LOG").is_some() {
                let kv_mb: usize = ek.kv.iter().map(|b| b.mapped * gran).sum::<usize>() / 1_000_000;
                eprintln!("elastic kv: pos {need_pos} -> KV {kv_mb} MB mapped, lend slab {:.2} GB", new_pb_bytes as f64 / 1e9);
            }
        }
        let ek = self.elastic_kv.as_mut().unwrap();
        ek.next_grow_pos = ek
            .kv
            .iter()
            .map(|b| {
                if b.mapped >= b.vm.len() {
                    usize::MAX
                } else {
                    let cap_rows = (b.mapped * gran) / b.row_bytes;
                    cap_rows.saturating_sub(1).saturating_mul(b.ratio)
                }
            })
            .min()
            .unwrap_or(usize::MAX);
        Ok(())
    }

    /// LUMA_KV_ELASTIC: unmap KV granules above `keep_pos` and return them to the top of `pb_vm`.
    fn shrink_kv(&mut self, keep_pos: usize) -> Result<()> {
        let Some(ek) = self.elastic_kv.as_ref() else { return Ok(()) };
        let gran = ek.gran;
        let need_g: Vec<usize> = ek.kv.iter().map(|b| if keep_pos == 0 { 0 } else { b.granules(keep_pos, gran) }).collect();
        let freed: usize = ek.kv.iter().zip(&need_g).map(|(b, &ng)| b.mapped.saturating_sub(ng)).sum();
        if freed == 0 {
            return Ok(());
        }
        self.g.sync_all()?;
        let ek = self.elastic_kv.as_mut().unwrap();
        let mut top = ek.pb_vm.mapped();
        for (b, &ng) in ek.kv.iter_mut().zip(&need_g) {
            while b.mapped > ng {
                b.mapped -= 1;
                let gr = b.vm.unmap(b.mapped)?;
                ek.pb_vm.map(top, gr)?;
                top += 1;
            }
        }
        let new_pb_bytes = top * gran;
        let pb_ptr = ek.pb_vm.ptr;
        let margin = ek.margin;
        ek.next_grow_pos = ek
            .kv
            .iter()
            .map(|b| {
                if b.mapped >= b.vm.len() {
                    usize::MAX
                } else {
                    let cap_rows = (b.mapped * gran) / b.row_bytes;
                    cap_rows.saturating_sub(1).saturating_mul(b.ratio)
                }
            })
            .min()
            .unwrap_or(usize::MAX);
        self.pb_slab = Some(Buf::view(pb_ptr, new_pb_bytes));
        if let Some(ld) = self.lend.as_mut() {
            ld.cap = new_pb_bytes.saturating_sub(margin);
            if ld.defrag && ld.kept.is_none() && let Some(e0) = self.exp0.as_mut() && let Some((start, _)) = e0.tail_span() {
                let new_hi = pb_ptr + new_pb_bytes as u64;
                if new_hi > start {
                    e0.tail_set_span((new_hi - start) as usize);
                }
            }
        }
        Ok(())
    }

    /// LUMA_LEND_KEEP=N: the prefill buffers for a prompt of `n` new tokens. Up to N tokens, with no image
    /// and the tail on, they are sized to the prompt and to the context it reaches, and carved from the end of the tail's
    /// buffer (GPU1's likewise, `g1_keep`): only the tail experts there leave, the rest stay on the GPU through the prefill
    /// (which uses them in place) and the decode after it. Otherwise (and on the first prompt) `take_pb`: the whole tail is dropped, and uploaded again
    /// (5.3 GB, ~0.55 s of DMA from the DRAM the CPU experts read) beside the turn's first LUMA_LEND_ON (16) decode steps. A
    /// prompt of at most `pb.tmax` rows runs as one chunk and one pass either way.
    pub fn take_pb_for(&mut self, n: usize) -> Result<PrefillBufs> {
        let on = self.exp0.as_ref().and_then(|e| e.tail_info()).is_some_and(|i| i.2);
        let want = self.lend.as_ref().is_some_and(|l| l.keep_max > 0 && n <= l.keep_max && l.kept.is_none());
        if !(want && on && self.images.is_empty() && self.pb_slab.is_some() && self.pb.is_none() && n > 0) {
            let pb = self.take_pb()?;
            return self.size_pb(pb, n);
        }
        self.ensure_kv(self.pos + n)?;
        let t = std::time::Instant::now();
        let log = std::env::var_os("LUMA_VRAM_LOG").is_some();
        self.g.sync_all()?;
        let (tmax, ctx) = (n.next_multiple_of(256).max(512), (self.pos + n).next_multiple_of(1 << 13).min(self.max_ctx));
        let need = PrefillBufs::extent(&self.g, self.m, tmax, ctx, false)?;
        let (Some(ld), Some(e0)) = (self.lend.as_mut(), self.exp0.as_mut()) else { unreachable!("checked above") };
        // a re-pick in flight: finished first
        if e0.tail_swapping() {
            e0.tail_feed(&self.g, &ld.bg, usize::MAX)?;
            self.g.sync_bg(&ld.bg)?;
            if let Some((entering, _)) = e0.tail_swap_poll(&self.g)? {
                ld.flag.on.store(false, std::sync::atomic::Ordering::SeqCst);
                for &(l, e) in &entering {
                    ld.flag.mask[l][e].store(true, std::sync::atomic::Ordering::Relaxed);
                }
                ld.flag.on.store(true, std::sync::atomic::Ordering::SeqCst);
            }
            ld.post = None;
        }
        let (start, total) = e0.tail_span().expect("tail");
        if need + (256 << 20) > total {
            return self.take_pb();
        }
        let hi = start + total as u64;
        let (gone, lo) = e0.tail_evict(&self.g, &ld.bg, (hi - need as u64) & !4095, hi)?;
        ld.flag.on.store(false, std::sync::atomic::Ordering::SeqCst);
        for &(l, e) in &gone {
            ld.flag.mask[l][e].store(false, std::sync::atomic::Ordering::Relaxed);
        }
        ld.flag.on.store(true, std::sync::atomic::Ordering::SeqCst);
        let region = (lo, (hi - lo) as usize);
        let pb = self.g.with_carve(region.0, region.1, || PrefillBufs::new(&self.g, self.m, tmax, ctx, false))?;
        self.g1_keep(n)?;
        self.trade_land()?;
        self.trade_prompt()?;
        let ld = self.lend.as_mut().expect("lend");
        ld.kept = Some(region);
        if log {
            eprintln!("lend: {n}-token prompt keeps the tail: buffers for {tmax} rows / {ctx} positions in {:.0} MB, {} experts left, {:.1} ms", region.1 as f64 / 1e6, gone.len(), t.elapsed().as_secs_f64() * 1e3);
        }
        Ok(pb)
    }

    /// LUMA_LEND, before a single-slot decode step: the idle prefill buffers' VRAM lent to the expert tail
    /// (its upload from the arena enqueued on the background stream, or waited for under LUMA_LEND=sync), and the tail
    /// switched on (GPU0's tables and the CPU worker's flag together) at LUMA_LEND_ON's step (or, at 0, once its upload
    /// is done).
    fn lend_poll(&mut self) -> Result<()> {
        self.ensure_kv(self.pos + 1)?;
        self.trade_poll()?;
        let Some(ld) = self.lend.as_mut() else { return Ok(()) };
        let e0 = self.exp0.as_mut().expect("GPU0 store");
        let log = std::env::var_os("LUMA_VRAM_LOG").is_some();
        // LUMA_LEND_KEEP: a short prompt done: its buffers' region back to the tail, which is picked again
        // (from the picks and the prompt's tokens) incrementally, into that region and the leaving experts'
        let mut g0_placed_now: Vec<(usize, usize)> = vec![];
        // (GPU1's short buffers go back likewise, its tail picked again after GPU0's)
        let mut g1_do_swap = false;
        let mut g1_trades = vec![];
        if let Some(g1l) = self.g1_lend.as_mut() && let Some(i) = g1l.used.take() {
            g1l.short[i].0 = self.g1p.take();
            g1_do_swap = true;
        }
        if let Some(region) = ld.kept.take() {
            self.g.sync_all()?;
            self.pb = None;
            let a = self.arena.expect("arena");
            let mut trades = vec![];
            if let Some(t) = self.trade.as_mut() {
                let ready = self.exp1.as_ref().is_none_or(|e1| g1_do_swap && e1.tail_info().is_some_and(|i| i.2) && !e1.tail_swapping());
                [trades, g1_trades] = t.begin([Some(&*e0), self.exp1.as_ref()], ready)?;
            }
            let excl = self.trade.as_ref().map(|t| t.entering().into_iter().collect());
            let (leaving, placed, n_in) = swap_repick(ld, e0, &self.g, self.m, a, &[region], excl.as_ref(), !g1_do_swap, &trades)?;
            g0_placed_now = placed;
            ld.post = Some(0);
            ld.on_steps = 0;
            if log {
                eprintln!("lend: re-pick after the prompt at position {}: {} leave, {} of {} entering placed", self.pos, leaving.len(), g0_placed_now.len(), n_in);
            }
        }
        // an incremental re-pick (after a short prompt, or LUMA_LEND_SWAP's RESELECT) switched in at LUMA_LEND_ON's step
        // (or LUMA_LEND_SWAP_ON when set; its upload waited for if not done), so the same tokens give the same outputs run to run
        if let Some(k) = ld.post.as_mut() {
            *k += 1;
            let target = if ld.swap_on > 0 { ld.swap_on } else { ld.on_after.max(1) };
            if *k >= target {
                e0.tail_feed(&self.g, &ld.bg, usize::MAX)?;
                self.g.sync_bg(&ld.bg)?;
                let r = e0.tail_swap_poll(&self.g)?;
                anyhow::ensure!(r.is_some() || !e0.tail_swapping(), "lend: the re-pick's upload is done but not switched in");
                if let Some((entering, bytes)) = r {
                    ld.flag.on.store(false, std::sync::atomic::Ordering::SeqCst);
                    for &(l, e) in &entering {
                        ld.flag.mask[l][e].store(true, std::sync::atomic::Ordering::Relaxed);
                    }
                    ld.flag.on.store(true, std::sync::atomic::Ordering::SeqCst);
                    if log {
                        eprintln!("lend: re-pick in at position {}: {} experts ({:.0} MB)", self.pos, entering.len(), bytes as f64 / 1e6);
                    }
                }
                ld.post = None;
            }
        }
        // LUMA_LEND_RESELECT: the tail on for N steps: dropped here and picked again below
        if ld.reselect > 0 && self.pb_slab.is_some() && e0.tail_info().is_some_and(|i| i.2) && !e0.tail_swapping() {
            ld.on_steps += 1;
            if ld.on_steps > ld.cur_reselect {
                self.g.sync_all()?;
                if ld.swap {
                    // [wild] incremental: the leaving experts are the CPU's from the next step, the entering ones are
                    // uploaded into their regions beside decode and switched in at LUMA_LEND_ON's step (above)
                    let a = self.arena.expect("arena");
                    let defer_decay = self.g1_lend.as_ref().is_some_and(|x| x.adapt);
                    let mut excl: std::collections::HashSet<(usize, usize)> = self.g1_lend.as_ref().filter(|x| !x.adapt).and(self.exp1.as_ref()).map_or_else(Default::default, |e1| e1.tail_items().into_iter().collect());
                    let mut trades = vec![];
                    if let Some(t) = self.trade.as_mut() {
                        let ready = self.exp1.as_ref().is_none_or(|e1| e1.tail_info().is_some_and(|i| i.2) && !e1.tail_swapping());
                        [trades, g1_trades] = t.begin([Some(&*e0), self.exp1.as_ref()], ready)?;
                        excl.extend(t.entering());
                    }
                    let (leaving, placed, n_in) = swap_repick(ld, e0, &self.g, self.m, a, &[], Some(&excl), !defer_decay, &trades)?;
                    g0_placed_now = placed;
                    g1_do_swap = defer_decay;
                    ld.on_steps = 0;
                    ld.cur_reselect = (ld.cur_reselect.saturating_mul(2)).min(ld.reselect);
                    ld.post = Some(0);
                    if log {
                        eprintln!("lend: swap out at position {}: {} leave, {} of {} entering placed", self.pos, leaving.len(), g0_placed_now.len(), n_in);
                    }
                } else {
                    ld.flag.on.store(false, std::sync::atomic::Ordering::SeqCst);
                    e0.tail_end(&self.g, &ld.bg)?;
                    self.pb = ld.parked.take();
                    ld.cur_reselect = (ld.cur_reselect.saturating_mul(2)).min(ld.reselect);
                }
            }
        }
        if ld.adapt_saved.is_some() && self.pb.is_some() {
            self.g.sync_all()?;
            self.pb = ld.adapt_saved.take();
        }
        let mut g0_started = false;
        match e0.tail_info() {
            None if self.pb.is_some() => {
                self.g.sync_all()?;
                // with a slab the buffers wait as they are (their memory goes to the tail), else they are freed
                if self.pb_slab.is_some() {
                    ld.parked = self.pb.take();
                } else {
                    self.pb = None;
                }
                let a = self.arena.expect("arena");
                let (nl, ne) = (self.m.cfg.n_layers, self.m.cfg.n_experts);
                let defer_decay = self.g1_lend.as_ref().is_some_and(|x| x.adapt) && self.g1p.is_some();
                let picked = ld.pick(nl, ne, !defer_decay);
                g0_started = defer_decay;
                if log && !ld.flag.recent.is_empty() {
                    let st: std::collections::HashSet<&(usize, usize)> = ld.items.iter().collect();
                    eprintln!("lend: adaptive tail at position {}: {} experts, {} of them in the static tail", self.pos, picked.len(), picked.iter().filter(|k| st.contains(k)).count());
                }
                let items: Vec<((usize, usize), crate::experts::RawExpert)> = picked
                    .iter()
                    .map(|&(l, e)| {
                        let [gate, up, down] = a.get(l, e).expect("tail expert in the arena");
                        let x = &self.m.layers[l].experts[e];
                        ((l, e), crate::experts::RawExpert { gate, up, down, gu: x.gate.ty, dn: x.down.ty })
                    })
                    .collect();
                let t = std::time::Instant::now();
                let cap = ld.cap;
                let defrag = ld.defrag;
                match self.pb_slab.as_ref() {
                    Some(s) => self.g.with_carve(s.ptr, s.bytes, || e0.tail_begin(&self.g, &ld.bg, &items, cap, defrag))?,
                    None => e0.tail_begin(&self.g, &ld.bg, &items, cap, defrag)?,
                }
                if log {
                    eprintln!("lend: tail upload enqueued in {:.1} ms", t.elapsed().as_secs_f64() * 1e3);
                }
                ld.t0 = Some(t);
                ld.steps = 0;
                ld.on_steps = 0;
                if ld.sync {
                    e0.tail_wait(&self.g, &ld.bg)?;
                }
            }
            // the buffers taken by a caller and not given back (no prompt between steps would take them)
            None => return Ok(()),
            Some((_, _, false)) => {
                ld.steps += 1;
                if ld.on_after == 0 {
                    e0.tail_poll(&self.g)?;
                } else if ld.steps >= ld.on_after {
                    e0.tail_wait(&self.g, &ld.bg)?;
                }
            }
            Some(_) => {}
        }
        if let Some((n, bytes, true)) = e0.tail_info() {
            if !ld.flag.on.load(std::sync::atomic::Ordering::Relaxed) {
                ld.flag.on.store(true, std::sync::atomic::Ordering::SeqCst);
                if log {
                    let (free, _) = self.g.mem_info()?;
                    eprintln!("lend: {n} tail experts ({:.2} GB) on at position {}, {:.0} ms after the upload began (free {:.3} GB)", bytes as f64 / 1e9, self.pos, ld.t0.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1e3), free as f64 / 1e9);
                }
            }
        }
        // LUMA_G1_LEND: GPU1's idle prefill buffers lent to GPU1 experts (always disjoint from GPU0's active/pending tail)
        if let (Some(g1l), Some(g1), Some(e1)) = (self.g1_lend.as_mut(), self.g1.as_ref(), self.exp1.as_mut()) {
            let (nl, ne) = (self.m.cfg.n_layers, self.m.cfg.n_experts);
            let a = self.arena.expect("arena");
            // 1. Switch in a GPU1 swap in flight
            if let Some(k) = g1l.post.as_mut() {
                *k += 1;
                let target = if g1l.swap_on > 0 { g1l.swap_on } else { g1l.on_after.max(1) };
                if *k >= target {
                    e1.tail_feed(g1, &g1l.bg, usize::MAX)?;
                    g1.sync_bg(&g1l.bg)?;
                    if let Some((entering, bytes)) = e1.tail_swap_poll(g1)? {
                        self.g.bind();
                        g1l.patch_mask(&self.g, ne, &entering, &[], &ld.flag)?;
                        if log {
                            eprintln!("g1 lend: re-pick in at position {}: {} experts ({:.0} MB)", self.pos, entering.len(), bytes as f64 / 1e6);
                        }
                    }
                    g1l.post = None;
                }
            }
            // 2. Start GPU1 adaptive swap in lockstep with GPU0's reselect
            if g1_do_swap && e1.tail_info().is_some_and(|i| i.2) && !e1.tail_swapping() {
                g1.sync_all()?;
                let mut excl: std::collections::HashSet<(usize, usize)> = e0.tail_items().into_iter().collect();
                excl.extend(g0_placed_now.iter().copied());
                excl.extend(self.trade.iter().flat_map(|t| t.entering()));
                let cur1: std::collections::HashSet<(usize, usize)> = e1.tail_items().into_iter().collect();
                let (want1, scores1) = g1l.choose(nl, ne, &ld.flag.recent, Some(&cur1), &excl);
                let wset1: std::collections::HashSet<(usize, usize)> = want1.iter().copied().collect();
                let mut leaving1: Vec<(usize, usize)> = cur1.iter().filter(|k| !wset1.contains(k)).copied().collect();
                let entering1: Vec<((usize, usize), crate::experts::RawExpert)> = want1
                    .iter()
                    .filter(|k| !cur1.contains(k))
                    .map(|&(l, e)| {
                        let [gate, up, down] = a.get(l, e).expect("g1 tail expert in arena");
                        let x = &self.m.layers[l].experts[e];
                        ((l, e), crate::experts::RawExpert { gate, up, down, gu: x.gate.ty, dn: x.down.ty })
                    })
                    .collect();
                let (placed1, extra_lv1) = e1.tail_swap_begin(g1, &g1l.bg, &leaving1, &entering1, &[], g1l.defrag, if g1l.defrag { Some(&scores1) } else { None }, &g1_trades)?;
                leaving1.extend(extra_lv1);
                self.g.bind();
                g1l.patch_mask(&self.g, ne, &[], &leaving1, &ld.flag)?;
                g1l.post = Some(0);
                if log {
                    eprintln!("g1 lend: swap out at position {}: {} leave, {} of {} entering placed", self.pos, leaving1.len(), placed1.len(), entering1.len());
                }
            }
            // 3. Initial GPU1 tail start / poll / switch-on
            match e1.tail_info() {
                None if self.g1p.is_some() => {
                    g1.sync_all()?;
                    g1l.parked = self.g1p.take();
                    let mut excl: std::collections::HashSet<(usize, usize)> = e0.tail_items().into_iter().collect();
                    excl.extend(g0_placed_now.iter().copied());
                    let (picked1, _) = g1l.choose(nl, ne, &ld.flag.recent, None, &excl);
                    self.g.bind();
                    g1l.sync_mask(&self.g, ne, &picked1, &ld.flag)?;
                    let items1: Vec<((usize, usize), crate::experts::RawExpert)> = picked1
                        .iter()
                        .map(|&(l, e)| {
                            let [gate, up, down] = a.get(l, e).expect("g1 tail expert in arena");
                            let x = &self.m.layers[l].experts[e];
                            ((l, e), crate::experts::RawExpert { gate, up, down, gu: x.gate.ty, dn: x.down.ty })
                        })
                        .collect();
                    let cap1 = g1l.cap;
                    let defrag1 = g1l.defrag;
                    g1.with_carve(g1l.slab.ptr, g1l.slab.bytes, || e1.tail_begin(g1, &g1l.bg, &items1, cap1, defrag1))?;
                    g1l.steps = 0;
                    if ld.sync {
                        e1.tail_wait(g1, &g1l.bg)?;
                    }
                }
                Some((_, _, false)) => {
                    g1l.steps += 1;
                    if g1l.on_after == 0 {
                        e1.tail_poll(g1)?;
                    } else if g1l.steps >= g1l.on_after {
                        e1.tail_wait(g1, &g1l.bg)?;
                    }
                }
                _ => {}
            }
            if let Some((n1, bytes1, true)) = e1.tail_info() {
                if !ld.flag.on1.load(std::sync::atomic::Ordering::Relaxed) {
                    ld.flag.on1.store(true, std::sync::atomic::Ordering::SeqCst);
                    g1l.mask_active = true;
                    if log {
                        eprintln!("g1 lend: {n1} GPU1 tail experts ({:.2} GB) on at position {}", bytes1 as f64 / 1e9, self.pos);
                    }
                }
            }
            self.g.bind();
        }
        if g1_do_swap || g0_started {
            ld.decay_recent();
        }
        self.trade_land()
    }

    /// LUMA_TRADE: at a prompt, its buffers just taken
    fn trade_prompt(&mut self) -> Result<()> {
        self.trade.as_mut().map_or(Ok(()), |t| t.prompt(&self.g, [self.exp0.as_ref(), self.exp1.as_ref()]))
    }

    /// LUMA_LEND_ADAPT: expert `i` (layer * n_experts + expert) took one of a prompt's last tokens
    pub(crate) fn lend_prompt_pick(&self, i: usize) {
        let Some(l) = self.lend.as_ref() else { return };
        l.flag.picked(i);
    }

    /// LUMA_TRADE, before a decode step's lending: a trade's spare room taken back once its experts have their places
    fn trade_poll(&mut self) -> Result<()> {
        if !self.trade.as_mut().is_some_and(|t| t.tick()) {
            return Ok(());
        }
        // a tail that is being uploaded may take one of them from there
        if let (Some(ld), Some(e0)) = (self.lend.as_ref(), self.exp0.as_mut()) {
            e0.tail_feed(&self.g, &ld.bg, usize::MAX)?;
            self.g.sync_bg(&ld.bg)?;
        }
        if let (Some(g1l), Some(g1), Some(e1)) = (self.g1_lend.as_ref(), self.g1.as_ref(), self.exp1.as_mut()) {
            e1.tail_feed(g1, &g1l.bg, usize::MAX)?;
            g1.sync_bg(&g1l.bg)?;
            self.g.bind();
        }
        self.trade.as_mut().map_or(Ok(()), |t| t.settle(&self.g, [self.exp0.as_ref(), self.exp1.as_ref()]))
    }

    /// How many more tokens may be fed after this `lend_poll` before one of them would do something: switch a tail or
    /// re-pick in, re-pick, grow the KV caches. A pass feeds no more than these behind its first token.
    fn lend_quiet(&self) -> usize {
        // (the token at pos + n polls with pos + n + 1 positions needed)
        let grow = self.elastic_kv.as_ref().map_or(usize::MAX, |ek| ek.next_grow_pos.saturating_sub(self.pos + 2));
        let Some(ld) = self.lend.as_ref() else { return grow };
        if ld.kept.is_some() || ld.adapt_saved.is_some() {
            return 0;
        }
        let before = |target: usize, at: usize| target.saturating_sub(at + 1);
        let target = |swap_on: usize, on_after: usize| if swap_on > 0 { swap_on } else { on_after.max(1) };
        let grow = grow.min(self.trade.as_ref().map_or(usize::MAX, |t| t.quiet()));
        let mut q = grow.min(ld.post.map_or(usize::MAX, |k| before(target(ld.swap_on, ld.on_after), k)));
        let e0 = self.exp0.as_ref().expect("GPU0 store");
        match e0.tail_info() {
            None if self.pb.is_some() => return 0,
            // the buffers are a caller's: no schedule runs
            None => return q,
            Some((_, _, false)) => q = q.min(before(ld.on_after, ld.steps)),
            Some((_, _, true)) if ld.reselect > 0 && self.pb_slab.is_some() && !e0.tail_swapping() => q = q.min(ld.cur_reselect.saturating_sub(ld.on_steps)),
            Some(_) => {}
        }
        if let (Some(g1l), Some(e1)) = (self.g1_lend.as_ref(), self.exp1.as_ref()) {
            q = q.min(g1l.post.map_or(usize::MAX, |k| before(target(g1l.swap_on, g1l.on_after), k)));
            match e1.tail_info() {
                None if self.g1p.is_some() => return 0,
                Some((_, _, false)) => q = q.min(before(g1l.on_after, g1l.steps)),
                _ => {}
            }
        }
        q
    }

    /// The `lend_poll`s of `n` more tokens fed since the last one (at most `lend_quiet`): only their counting is left
    fn lend_advance(&mut self, n: usize) {
        if let Some(t) = self.trade.as_mut() {
            t.advance(n);
        }
        let Some(ld) = self.lend.as_mut() else { return };
        let e0 = self.exp0.as_ref().expect("GPU0 store");
        if let Some(k) = ld.post.as_mut() {
            *k += n;
        }
        match e0.tail_info() {
            None => return,
            Some((_, _, false)) => ld.steps += n,
            Some((_, _, true)) if ld.reselect > 0 && self.pb_slab.is_some() && !e0.tail_swapping() => ld.on_steps += n,
            Some(_) => {}
        }
        if let (Some(g1l), Some(e1)) = (self.g1_lend.as_mut(), self.exp1.as_ref()) {
            if let Some(k) = g1l.post.as_mut() {
                *k += n;
            }
            if let Some((_, _, false)) = e1.tail_info() {
                g1l.steps += n;
            }
        }
    }

    /// GPU1's part of layer `li` (`t` tokens): wait for GPU0's picks, run the resident ones, hand the sum back.
    fn enqueue_gpu1_layer(&self, li: usize, t: usize) -> Result<()> {
        let (Some(g1), Some(s1), Some(xch)) = (self.g1.as_ref(), self.exp1.as_ref(), self.xch.as_deref()) else { return Ok(()) };
        let c = &self.m.cfg;
        let d1 = self.xch_dev.1;
        let seq = self.seq_base + li as u32 + 1;
        let spin = self.g1_spin.filter(|_| t == 1);
        let route = d1 + crate::handoff::ROUTE as u64;
        let wait_route = |g1: &Gpu| -> Result<()> {
            match spin {
                Some(k) => g1.launch(k, (1, 1, 1), 1, 0, &[Arg::P(route), Arg::I(seq as i32), Arg::P(0)]),
                None => g1.wait_value_cur(route, seq),
            }
        };
        use crate::handoff::{SEL, WTS, X};
        // (a layer in two streams reads the exchange itself)
        let fetch = self.g1_fetch.as_ref().filter(|_| t <= pass::PASS_T && !(t == 1 && self.g1_split_layer));
        match fetch {
            Some((k, b)) => g1.launch(*k, (t as u32, 1, 1), 640, 0, &[Arg::P(d1), Arg::I(seq as i32), Arg::I(X as i32), Arg::I((c.dim / 4) as i32), Arg::I((t * c.top_k) as i32), Arg::P(b.ptr)])?,
            None => wait_route(g1)?,
        }
        let ev = |k: usize| if self.ev1.is_empty() { Ok(()) } else { g1.record(self.ev1[li * 2 + k], false) };
        ev(0)?;
        // picks, weights and x from route_fetch's one read of them, or where GPU0 published them, and the sum written where
        // GPU0 reads it (mapped host memory): no copies around the experts (an htod + dtoh cost ~16 us per layer)
        let out = d1 + xch.y_gpu1_off() as u64;
        let (sel, wts, xin) = match fetch {
            Some((_, b)) => (b.ptr, b.ptr + 256, b.ptr + 512),
            None => (d1 + SEL as u64, d1 + WTS as u64, d1 + X as u64),
        };
        if t == 1 && self.g1_split_layer {
            // LUMA_G1_SPLIT: the first type pair here into row 0, the second on GPU1's aux stream (its own route wait
            // and flag) into row 1; GPU0 waits for both flags and adds the rows (combine_*_s)
            s1.run_pair(g1, li, false, sel, wts, c.top_k, xin, out)?;
            ev(1)?;
            g1.write_value(d1 + crate::handoff::GPU1 as u64, seq)?;
            g1.set_aux(true);
            let r = (|| {
                wait_route(g1)?;
                s1.run_pair(g1, li, true, sel, wts, c.top_k, xin, out + (4 * c.dim) as u64)?;
                g1.write_value_cur(d1 + crate::handoff::GPU1B as u64, seq)
            })();
            g1.set_aux(false);
            return r;
        }
        if t == 1 {
            s1.run_device(g1, li, sel, wts, c.top_k, xin, out)?;
        } else {
            s1.run_device_fast(g1, li, sel, wts, c.top_k, t, xin, out)?;
        }
        ev(1)?;
        g1.write_value(d1 + crate::handoff::GPU1 as u64, seq)
    }

    /// Router, shared expert and GPU0's resident experts here; CPU and GPU1 through the exchange; no host sync.
    fn moe_fast(&mut self, li: usize, x_published: bool, fuse_hc: Option<bool>, combine_norm: Option<(u64, bool)>) -> Result<()> {
        let (x, a) = (self.x.ptr, self.a.ptr);
        let m = self.m;
        let c = &m.cfg;
        let d = c.dim;
        let seq = self.seq_base + li as u32 + 1;
        let l = &self.layers[li];
        self.ev(li, 1)?;
        let idx_buf = self.tmp2.ptr; // [k] i32 then [k] f32 at +256
        let d0 = self.xch_dev.0;
        // the picks and their publication in one launch (router_publish)
        let fused = !self.skip_experts;
        // LUMA_DEFER: told to the CPU worker in the token-count word. The CPU's flag of the previous layer (waited for
        // there) also means it copied that layer's picks and input, so publishing over them is safe.
        let deferred = self.defer && fused;
        // LUMA_LANE (not deferred) with the lane's scratch: told to the CPU worker in the token-count word, which then
        // always publishes a plan (the lane's kernels wait for it). Its PCIe reads
        // only move uploads in time: every lent-tail switch-in waits for a fixed step (`lend_poll`).
        let lane_go = fused && !deferred && self.gpu_lane.is_some();
        static ROUTER_FUSE: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| !std::env::var("LUMA_ROUTER_FUSE").is_ok_and(|v| v == "0"));
        let fuse_gate_pub = fused
            && *ROUTER_FUSE
            && x_published
            && self.router_par
            && !deferred
            && l.gate_w.ty == GType::BF16
            && l.gate_w.m1.is_none()
            && !l.gate_w.q8r
            && l.gate_w.q6.is_none()
            && c.n_experts <= 512
            && d % 4 == 0;
        if fuse_gate_pub {
            let tword = 1 | if lane_go { crate::handoff::NTOK_LANE } else { 0 };
            self.g.launch(
                self.k["gemv_bf16_router_pub"],
                (c.n_experts as u32, 1, 1),
                128,
                0,
                &[
                    Arg::P(l.gate_w.buf.ptr),
                    Arg::P(x),
                    Arg::P(self.tmp.ptr),
                    Arg::P(l.gate_bias.ptr),
                    Arg::P(idx_buf),
                    Arg::P(idx_buf + 256),
                    Arg::I(c.n_experts as i32),
                    Arg::I(d as i32),
                    Arg::I(c.top_k as i32),
                    Arg::F(c.route_scale),
                    Arg::P(self.bonus_ptr(li)),
                    Arg::P(d0),
                    Arg::I(seq as i32),
                    Arg::I(tword),
                    Arg::P(self.router_cnt.ptr),
                ],
            )?;
        } else {
            self.gemv(&l.gate_w, x, self.tmp.ptr)?;
            if fused {
                let tword = if deferred { 1 | crate::handoff::NTOK_DEFER } else { 1 } | if lane_go { crate::handoff::NTOK_LANE } else { 0 };
                if x_published && self.router_par && !deferred {
                    let nthr = ((c.n_experts + 31) & !31) as u32;
                    self.g.launch(self.k["router_publish_par_nox"], (1, 1, 1), nthr, 0, &[Arg::P(self.tmp.ptr), Arg::P(l.gate_bias.ptr), Arg::P(idx_buf), Arg::P(idx_buf + 256), Arg::I(c.n_experts as i32), Arg::I(c.top_k as i32), Arg::F(c.route_scale), Arg::P(self.bonus_ptr(li)), Arg::P(d0), Arg::I(seq as i32), Arg::I(tword)])?;
                } else {
                    let name = if self.router_par { "router_publish_par" } else { "router_publish" };
                    self.g.launch(self.k[name], (1, 1, 1), 1024, 0, &[Arg::P(self.tmp.ptr), Arg::P(l.gate_bias.ptr), Arg::P(idx_buf), Arg::P(idx_buf + 256), Arg::I(c.n_experts as i32), Arg::I(c.top_k as i32), Arg::F(c.route_scale), Arg::P(self.bonus_ptr(li)), Arg::P(x), Arg::I(d as i32), Arg::P(d0), Arg::I(seq as i32), Arg::I(tword)])?;
                }
            } else {
                self.route_topk(1, self.tmp.ptr, l.gate_bias.ptr, idx_buf, idx_buf + 256, c.top_k, self.bonus_ptr(li))?;
            }
        }
        self.ev(li, 2)?;
        if lane_go {
            // the lane on the aux stream once the route is out: wait for the CPU's plan, the input's prep, the
            // GEMV, then its flag (the CPU's forward waits for it before the down of those blocks)
            let lb = self.gpu_lane.as_ref().unwrap().ptr;
            let (dplan, xp) = (lb, lb + 256);
            let (xd, xs) = (xp + (8 * d) as u64, xp + (8 * d + 16 * (d / 256)) as u64);
            let (inter, nb) = (c.inter, c.inter / 256);
            let out = d0 + crate::handoff::lane_out_off(d) as u64;
            let dplan_gpu = if crate::handoff::lane_dplan_on() {
                self.exp0.as_ref().zip(self.lane_tab.as_ref()).map(|(e0, (at, bt))| {
                    let (t0, t1) = e0.cur_tabs();
                    (t0, t1, at.ptr, bt.ptr)
                })
            } else {
                None
            };
            let span2 = dplan_gpu.is_some() && crate::handoff::lane_span2_on();
            self.aux_fork()?;
            self.on_aux(|s| {
                if let Some((t0, t1, atp, btp)) = dplan_gpu {
                    let g1m = s.g1_lend.as_ref().filter(|x| x.mask_active).map_or(0, |x| x.g0_mask_buf.ptr);
                    s.g.launch(s.k["lane_plan_gpu"], (1, 1, 1), 1, 0, &[
                        Arg::P(idx_buf), Arg::P(t0), Arg::P(t1), Arg::P(atp), Arg::P(btp), Arg::P(g1m),
                        Arg::I(li as i32), Arg::I(c.n_experts as i32), Arg::I(c.top_k as i32), Arg::I(nb as i32), Arg::P(dplan),
                    ])?;
                } else {
                    s.g.launch(s.k["lane_wait"], (1, 1, 1), 1, 0, &[Arg::P(d0 + crate::handoff::LANE_PLAN as u64), Arg::I(seq as i32), Arg::P(dplan)])?;
                }
                if span2 {
                    s.g.launch(s.k["lane_prep_span2"], ((2 * (d / 256)).div_ceil(4) as u32, 2, 1), 128, 0, &[Arg::P(dplan), Arg::P(x), Arg::I(d as i32), Arg::I(inter as i32), Arg::P(xp), Arg::P(xd), Arg::P(xs)])?;
                    s.g.launch(s.k["lane_gemv_span2"], ((8 * nb) as u32, 2, 2), 32, 0, &[Arg::P(dplan), Arg::P(xp), Arg::P(xd), Arg::P(xs), Arg::I(d as i32), Arg::I(nb as i32), Arg::P(out)])?;
                } else {
                    s.g.launch(s.k["lane_prep"], ((2 * (d / 256)).div_ceil(4) as u32, 1, 1), 128, 0, &[Arg::P(dplan), Arg::P(x), Arg::I(d as i32), Arg::I(inter as i32), Arg::P(xp), Arg::P(xd), Arg::P(xs)])?;
                    static LANE_GEMV_OPT: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| !std::env::var("LUMA_LANE_GEMV_OPT").is_ok_and(|v| v == "0"));
                    if *LANE_GEMV_OPT {
                        s.g.launch(s.k["lane_gemv_opt"], ((8 * nb) as u32, 2, 1), 32, 0, &[Arg::P(dplan), Arg::P(xp), Arg::P(xd), Arg::P(xs), Arg::I(d as i32), Arg::P(out)])?;
                    } else {
                        s.g.launch(s.k["lane_gemv"], ((2 * nb) as u32, 2, 1), 128, 0, &[Arg::P(dplan), Arg::P(xp), Arg::P(xd), Arg::P(xs), Arg::I(d as i32), Arg::P(out)])?;
                    }
                }
                s.g.launch(s.k["lane_publish"], (1, 1, 1), 1, 0, &[Arg::P(d0), Arg::I(crate::handoff::LANE as i32), Arg::I(seq as i32)])
            })?;
        }
        if self.skip_experts {
            // profiling only (LUMA_SKIP_EXPERTS=1): the dense half without routed experts (wrong output)
            let l = &self.layers[li];
            let inter = c.inter;
            let (g_ptr, u_ptr, hm) = (self.tmp.ptr, self.tmp.ptr + (inter * 4) as u64, self.tmp.ptr + (2 * inter * 4) as u64);
            self.shared_gate_up(l, x, g_ptr, u_ptr, 1)?;
            self.g.launch(self.k["swiglu"], ((inter as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(g_ptr), Arg::P(u_ptr), Arg::I(inter as i32), Arg::P(0), Arg::P(hm), Arg::I(inter as i32), Arg::F(c.swiglu_limit)])?;
            return self.gemv(&l.sh_down, hm, a);
        }
        // lookahead (LUMA_LOOKAHEAD=0 turns it off): layer li + 1's router on this layer's FFN input (covers
        // ~70% of its top-6 picks with 6 guesses, ~78% with 8), published for the CPU worker's prefetch right after this
        // layer's route, before GPU0's experts and the shared expert (the GPU waits for the CPU after them anyway), so the
        // worker finds it when its forward ends
        if self.lookahead && li + 1 < c.n_layers {
            // LUMA_L0_PRED: layer 0's own prediction (l0_predict) is out of the slot first
            if li == 0 {
                if let Some((_, _, done, _)) = self.l0p.as_ref() {
                    self.g.wait(*done, false)?;
                }
            }
            let k = crate::handoff::lookahead_k();
            let ln = &self.layers[li + 1];
            let (logits, pidx) = (self.tmp.ptr, self.tmp2.ptr + 2048);
            // [pred] LUMA_LOOKAHEAD_P: logits += U (V x), layer li's correction of layer li + 1's router on this input
            let corr = if let Some(lp) = self.la_pred.as_ref() {
                let (t1, t2) = (lp.scratch.ptr, lp.scratch.ptr + (4 * lp.r) as u64);
                self.g.launch(
                    self.k["gemv_bf16_pair"],
                    ((c.n_experts + lp.r) as u32, 1, 1),
                    128,
                    0,
                    &[Arg::P(ln.gate_w.buf.ptr), Arg::P(lp.v[li].buf.ptr), Arg::P(x), Arg::P(logits), Arg::P(t1), Arg::I(c.n_experts as i32), Arg::I(lp.r as i32), Arg::I(c.dim as i32)],
                )?;
                self.gemv_t(&lp.u[li], t1, t2, 1)?;
                t2
            } else {
                self.gemv_t(&ln.gate_w, x, logits, 1)?;
                0
            };
            if self.router_par {
                let nthr = (((c.n_experts as u32) + 31) & !31).max(128);
                self.g.launch(
                    self.k["lookahead_pub_rows"],
                    (1, 1, 1),
                    nthr,
                    0,
                    &[Arg::P(logits), Arg::P(corr), Arg::P(ln.gate_bias.ptr), Arg::I(c.n_experts as i32), Arg::I(k as i32), Arg::I(k as i32), Arg::P(self.bonus_ptr(li + 1)), Arg::P(d0), Arg::I(seq as i32), Arg::I(1)],
                )?;
            } else {
                if corr != 0 {
                    self.g.launch(self.k["add_inplace"], ((c.n_experts as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(logits), Arg::P(corr), Arg::I(c.n_experts as i32)])?;
                }
                self.route_topk(1, logits, ln.gate_bias.ptr, pidx, pidx + 256, k, self.bonus_ptr(li + 1))?;
                self.g.launch(self.k["publish_pred"], (1, 1, 1), 32, 0, &[Arg::P(pidx), Arg::I(k as i32), Arg::P(d0), Arg::I(seq as i32)])?;
            }
        }
        match self.exp0.as_ref() {
            Some(s0) => s0.run_device(&self.g, li, idx_buf, idx_buf + 256, c.top_k, x, self.out0.ptr)?,
            None => self.g.memset(self.out0.ptr, d * 4)?,
        }
        self.ev(li, 3)?;
        let (want_l2pf, l2pf_early) = self.l2pf_when(li);
        if want_l2pf && l2pf_early {
            self.l2_prefetch_attn(li + 1)?;
        }
        let inter = c.inter;
        let (g_ptr, u_ptr, hm) = (self.tmp.ptr, self.tmp.ptr + (inter * 4) as u64, self.tmp.ptr + (2 * inter * 4) as u64);
        let l = &self.layers[li];
        self.shared_gate_up(l, x, g_ptr, u_ptr, 1)?;
        self.g.launch(self.k["swiglu"], ((inter as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(g_ptr), Arg::P(u_ptr), Arg::I(inter as i32), Arg::P(0), Arg::P(hm), Arg::I(inter as i32), Arg::F(c.swiglu_limit)])?;
        self.gemv(&l.sh_down, hm, a)?;
        // layer li + 1's attention weights into L2 while GPU0 waits for the CPU's experts (LUMA_L2PF)
        if want_l2pf && !l2pf_early {
            self.l2_prefetch_attn(li + 1)?;
        }
        if li + 1 == c.n_layers {
            self.ds_ahead(1)?;
        }
        self.ev(li, 4)?;
        let use1 = self.exp1.is_some();
        let split1 = use1 && self.g1_split_layer;
        // LUMA_WAIT_EARLY (default on; 0 off): the waits the CPU's flag nearly always follows go first (each stream
        // wait costs the front end a few us even when satisfied): the decode FFN half's hc mixes (aux stream), then
        // GPU1's flags, the CPU's last. Stream order only: the same bits.
        static WAIT_EARLY: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| !std::env::var("LUMA_WAIT_EARLY").is_ok_and(|v| v == "0"));
        // (the join waits for GPU1's flag and the CPU's in its kernel)
        if let (true, Some((nw, round))) = (*WAIT_EARLY && fuse_hc == Some(true) && !deferred && !split1 && self.tail_cl(), combine_norm) {
            self.hc_join()?;
            self.ev(li, 5)?;
            self.ev(li, 6)?;
            self.g.launch_cluster(self.k["combine_tail_cl"], (8, 1, 1), 128, 0, &[Arg::P(a), Arg::P(self.out0.ptr), Arg::P(d0), Arg::I(d as i32), Arg::I(use1 as i32), Arg::P(self.h.ptr), Arg::P(self.mix_f.ptr), Arg::P(nw), Arg::P(self.x.ptr), Arg::F(c.eps), Arg::I(round as i32), Arg::I(1), Arg::I(seq as i32)], 8)?;
            return self.ev(li, 7);
        }
        if *WAIT_EARLY {
            self.hc_join()?;
            if use1 {
                self.flag_wait(d0 + crate::handoff::GPU1 as u64, seq)?;
            }
            if split1 {
                self.flag_wait(d0 + crate::handoff::GPU1B as u64, seq)?;
            }
        }
        self.flag_wait(d0 + crate::handoff::CPU as u64, seq)?;
        self.ev(li, 5)?;
        if !*WAIT_EARLY {
            if use1 {
                self.flag_wait(d0 + crate::handoff::GPU1 as u64, seq)?;
            }
            if split1 {
                self.flag_wait(d0 + crate::handoff::GPU1B as u64, seq)?;
            }
            // the decode FFN half's hc mixes (aux stream), joined where the stream waits anyway
            self.hc_join()?;
        }
        self.ev(li, 6)?;
        if deferred {
            // the previous layer's deferred experts (injected into h here), and the last layer's own (added to a)
            let last = li + 1 == c.n_layers;
            if li > 0 {
                self.flag_wait(d0 + crate::handoff::CPUD as u64, seq - 1)?;
            }
            if last {
                self.flag_wait(d0 + crate::handoff::CPUD as u64, seq)?;
            }
            let own = if last { crate::handoff::y_def_off(li % 2, d) as i32 } else { -1 };
            let inj = if li > 0 { crate::handoff::y_def_off((li - 1) % 2, d) as i32 } else { -1 };
            let (cur, prev) = (self.dpost.ptr + ((li % 2) * 16) as u64, self.dpost.ptr + (((li + 1) % 2) * 16) as u64);
            if let Some(collapse) = fuse_hc {
                self.g.launch(self.k["combine_defer_post_pre_mb"], ((d as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(a), Arg::P(self.out0.ptr), Arg::P(d0), Arg::I(d as i32), Arg::I(use1 as i32), Arg::I(own), Arg::P(self.h.ptr), Arg::I(inj), Arg::P(prev), Arg::P(cur), Arg::P(self.mix_f.ptr), Arg::P(self.x.ptr), Arg::I(collapse as i32)])?;
            } else {
                self.g.launch(self.k["combine_defer"], ((d as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(a), Arg::P(self.out0.ptr), Arg::P(d0), Arg::I(d as i32), Arg::I(use1 as i32), Arg::I(own), Arg::P(self.h.ptr), Arg::I(inj), Arg::P(prev), Arg::P(cur), Arg::P(self.mix_f.ptr)])?;
            }
        } else if let Some(collapse) = fuse_hc {
            if let (true, Some((nw, round))) = (collapse, combine_norm) {
                let kn = if split1 { "combine_post_pre_norm_s" } else { "combine_post_pre_norm" };
                self.g.launch(self.k[kn], (1, 1, 1), 1024, 0, &[Arg::P(a), Arg::P(self.out0.ptr), Arg::P(d0), Arg::I(d as i32), Arg::I(1), Arg::I(use1 as i32), Arg::P(self.h.ptr), Arg::P(self.mix_f.ptr), Arg::P(nw), Arg::P(self.x.ptr), Arg::F(c.eps), Arg::I(round as i32)])?;
            } else {
                let kn = if split1 { "combine_post_pre_mb_s" } else { "combine_post_pre_mb" };
                self.g.launch(self.k[kn], ((d as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(a), Arg::P(self.out0.ptr), Arg::P(d0), Arg::I(d as i32), Arg::I(1), Arg::I(use1 as i32), Arg::P(self.h.ptr), Arg::P(self.mix_f.ptr), Arg::P(self.x.ptr), Arg::I(collapse as i32)])?;
            }
        } else {
            self.g.launch(self.k["combine_experts"], ((d as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(a), Arg::P(self.out0.ptr), Arg::P(d0), Arg::I(d as i32), Arg::I(1), Arg::I(use1 as i32), Arg::I(1)])?;
        }
        self.ev(li, 7)
    }

    /// Layer li + 1's attention weights into L2 during layer `li`: whether, and whether right after GPU0's routed experts
    /// (LUMA_L2PF_EARLY) while the shared expert's launches run with L2::evict_first. Default on for single-K layers, off
    /// when GPU0 fuses a dual-K layer in one pass (where GPU0 routed experts finish earlier and early prefetch contends
    /// with the shared expert). Explicit 1 / 0 overrides.
    fn l2pf_when(&self, li: usize) -> (bool, bool) {
        static EARLY: std::sync::LazyLock<Option<bool>> = std::sync::LazyLock::new(|| match std::env::var("LUMA_L2PF_EARLY").as_deref() {
            Ok("0") => Some(false),
            Ok("1") => Some(true),
            _ => None,
        });
        let c = &self.m.cfg;
        let dual_fused = || self.exp0.as_ref().is_some_and(|e| e.can_dual_fuse(li, c.top_k));
        (li + 1 < c.n_layers && l2pf_mode() != L2pf::Off, EARLY.unwrap_or_else(|| !dual_fused()) && self.l2pf_ld.is_some())
    }

    /// attention for t <= 8 queries (sparse_attn's contract): split-K partials, then the merge with the sink.
    /// LUMA_OLD_ATTN=1 runs the serial single-kernel version.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn sparse_attn_small(&self, t: usize, q: u64, win: u64, win_idx: u64, w: usize, comp: u64, comp_idx: u64, k: usize, sinks: u64, o: u64) -> Result<()> {
        let c = &self.m.cfg;
        let (nh, hd) = (c.n_heads, c.head_dim);
        let scale = 1.0 / (hd as f32).sqrt();
        if std::env::var_os("LUMA_OLD_ATTN").is_some() {
            return self.g.launch(self.k["sparse_attn"], (t as u32, (nh / 8) as u32, 1), 256, 0, &[Arg::P(q), Arg::P(win), Arg::P(win_idx), Arg::I(w as i32), Arg::P(comp), Arg::P(comp_idx), Arg::I(k as i32), Arg::P(sinks), Arg::P(o), Arg::I(nh as i32), Arg::I(hd as i32), Arg::F(scale)]);
        }
        let s = self.sparse_attn_tiles(t, q, win, win_idx, w, comp, comp_idx, k, 0)?;
        self.g.launch(self.k["sparse_attn_merge"], (t as u32, nh as u32, 1), 256, 0, &[Arg::P(self.attn_part.ptr), Arg::I(s as i32), Arg::P(sinks), Arg::P(o), Arg::I(nh as i32), Arg::I(hd as i32)])
    }

    /// `sparse_attn_small`'s split-K partials into attn_part; the number of splits. A pass has
    /// extra window rows in `new_rows`, addressed by indices starting at `w`.
    #[allow(clippy::too_many_arguments)]
    fn sparse_attn_tiles(&self, t: usize, q: u64, win: u64, win_idx: u64, w: usize, comp: u64, comp_idx: u64, k: usize, new_rows: u64) -> Result<usize> {
        let c = &self.m.cfg;
        let (nh, hd) = (c.n_heads, c.head_dim);
        let scale = 1.0 / (hd as f32).sqrt();
        let s = (w + k).div_ceil(32);
        anyhow::ensure!(s <= ATTN_SPLITS, "attention over {} rows: more than {ATTN_SPLITS} tiles", w + k);
        let args = [Arg::P(q), Arg::P(win), Arg::P(win_idx), Arg::I(w as i32), Arg::P(comp), Arg::P(comp_idx), Arg::I(k as i32), Arg::P(self.attn_part.ptr), Arg::I(nh as i32), Arg::I(hd as i32), Arg::F(scale), Arg::P(new_rows)];
        let (kn, heads) = if t == 1 { ("sparse_attn_tile", 8) } else { ("sparse_attn_tile_rows", 16) };
        self.g.launch(self.k[kn], (t as u32, (nh / heads) as u32, s as u32), 32 * heads as u32, (33280 + 2048 * heads) as u32, &args)?;
        Ok(s)
    }

    /// LUMA_PROF=host: add host time since `t0` under `name`
    fn hmark(&mut self, t0: std::time::Instant, name: &'static str) {
        if self.prof_host {
            *self.prof.as_mut().unwrap().entry(name).or_default() += t0.elapsed().as_secs_f64();
        }
    }

    /// GPU0's stream waits for a handoff flag: a spinning kernel (LUMA_SPIN_WAIT) or cuStreamWaitValue32
    fn flag_wait(&self, addr: u64, seq: u32) -> Result<()> {
        if self.spin_wait {
            // the CPU flag's spin records GPU-side handoff time per layer
            let d0 = self.xch_dev.0;
            let diag = if addr == d0 + crate::handoff::CPU as u64 { d0 + (crate::handoff::DIAG + 16 * ((seq - 1) as usize % self.m.cfg.n_layers)) as u64 } else { 0 };
            self.g.launch(self.k["spin_wait"], (1, 1, 1), 1, 0, &[Arg::P(addr), Arg::I(seq as i32), Arg::P(diag)])
        } else {
            self.g.wait_value(addr, seq)
        }
    }

    /// LUMA_EVPROF: record stage `k` of layer `li` on GPU0's stream
    fn ev(&self, li: usize, k: usize) -> Result<()> {
        if self.ev0.is_empty() { Ok(()) } else { self.g.record(self.ev0[li * EV_N + k], false) }
    }

    /// LUMA_EVPROF: add this step's per-stage GPU times (events are complete once the logits are downloaded)
    fn ev_collect(&mut self) -> Result<()> {
        if self.ev0.is_empty() {
            return Ok(());
        }
        const N0: [&str; 7] = ["0 layer start -> moe (attn, engram, hc)", "1 router", "2 publish + GPU0 experts", "3 shared expert", "4 wait CPU experts", "5 wait GPU1", "6 combine"];
        // (from, to, name) inside stage 0; attention parts split encoder (0-19) / decoder
        const SUB: [(usize, usize, &str); 8] = [(0, 8, "0a engram"), (8, 9, "0b hc+norm"), (9, 11, "0c q"), (11, 12, "0d kv"), (12, 13, "0e compress+indexer"), (13, 14, "0f sparse_attn"), (14, 10, "0g o proj"), (10, 1, "0h hc post/pre+norm")];
        let mut acc = std::collections::BTreeMap::new();
        for li in 0..self.m.cfg.n_layers {
            for &(a, b, name) in &SUB {
                let v = self.g.elapsed_ms(self.ev0[li * EV_N + a], self.ev0[li * EV_N + b])? as f64;
                *acc.entry(name).or_insert(0f64) += v;
                if (12..=14).contains(&a) {
                    let tag: &'static str = match (a, li < 20) { (12, true) => "   enc compress+indexer", (12, false) => "   dec compress+indexer", (13, true) => "   enc sparse_attn", (13, false) => "   dec sparse_attn", (_, true) => "   enc o proj", (_, false) => "   dec o proj" };
                    *acc.entry(tag).or_insert(0f64) += v;
                }
            }
            for k in 0..7 {
                *acc.entry(N0[k]).or_insert(0f64) += self.g.elapsed_ms(self.ev0[li * EV_N + k], self.ev0[li * EV_N + k + 1])? as f64;
            }
            const LW: [&str; 40] = ["w00", "w01", "w02", "w03", "w04", "w05", "w06", "w07", "w08", "w09", "w10", "w11", "w12", "w13", "w14", "w15", "w16", "w17", "w18", "w19", "w20", "w21", "w22", "w23", "w24", "w25", "w26", "w27", "w28", "w29", "w30", "w31", "w32", "w33", "w34", "w35", "w36", "w37", "w38", "w39"];
            if li < 40 {
                *acc.entry(LW[li]).or_insert(0f64) += self.g.elapsed_ms(self.ev0[li * EV_N + 4], self.ev0[li * EV_N + 5])? as f64;
            }
            if li + 1 < self.m.cfg.n_layers {
                *acc.entry("7 combine -> next layer").or_insert(0f64) += self.g.elapsed_ms(self.ev0[li * EV_N + 7], self.ev0[(li + 1) * EV_N])? as f64;
            }
        }
        if let Some(g1) = self.g1.as_ref() {
            for li in 0..self.m.cfg.n_layers {
                *acc.entry("gpu1: experts").or_insert(0f64) += g1.elapsed_ms(self.ev1[li * 2], self.ev1[li * 2 + 1])? as f64;
                if li + 1 < self.m.cfg.n_layers {
                    *acc.entry("gpu1: experts -> next route").or_insert(0f64) += g1.elapsed_ms(self.ev1[li * 2 + 1], self.ev1[(li + 1) * 2])? as f64;
                }
            }
            self.g.bind();
        }
        let p = self.evprof.as_mut().unwrap();
        for (k, v) in acc {
            *p.entry(k).or_default() += v;
        }
        *p.entry("steps").or_default() += 1.0;
        Ok(())
    }

    /// y[t][w.rows] = W x[t] for t <= 8 rows of x (row stride w.cols)
    fn gemv_t(&self, w: &DMat, x: u64, y: u64, t: usize) -> Result<()> {
        self.gemv_rows_t(w, 0, w.rows, x, y, t)
    }

    /// seconds the CPU expert worker has spent computing (0 without a worker)
    pub fn cpu_busy_s(&self) -> f64 {
        self.worker.as_ref().map_or(0.0, |w| w.busy_ns.load(std::sync::atomic::Ordering::Relaxed) as f64 * 1e-9)
    }

    /// the CPU expert worker's busy-ns counter, for the server dashboard's sampler (None without a worker)
    pub fn cpu_busy_counter(&self) -> Option<std::sync::Arc<std::sync::atomic::AtomicU64>> {
        self.worker.as_ref().map(|w| w.busy_ns.clone())
    }

    /// routed experts by home: [GPU0, GPU1, CPU arena, page-cached file], and the arena's bytes
    pub fn expert_homes(&self) -> ([usize; 4], usize) {
        let c = &self.m.cfg;
        let count = |s: &Option<crate::experts::GpuExperts>| {
            s.as_ref().map_or(0, |s| (0..c.n_layers).flat_map(|l| (0..c.n_experts).map(move |e| (l, e))).filter(|&(l, e)| s.has(l, e)).count())
        };
        let (g0, g1, a) = (count(&self.exp0), count(&self.exp1), self.arena.map_or(0, |a| a.count()));
        ([g0, g1, a, (c.n_layers * c.n_experts).saturating_sub(g0 + g1 + a)], self.arena.map_or(0, |a| a.bytes))
    }

    /// per layer (GPU publish -> CPU sees picks, CPU flag store -> GPU sees it) in microseconds, averaged; the two
    /// clocks (GPU globaltimer, CPU wall clock) may be offset, which shifts the legs in opposite directions
    pub fn handoff_legs_us(&self) -> Vec<(f64, f64)> {
        let (Some(w), Some(x)) = (self.worker.as_ref(), self.xch.as_deref()) else { return vec![] };
        (0..self.m.cfg.n_layers)
            .map(|l| {
                let a = &w.leg1_ns[l];
                let (s1, n1) = (a[0].load(std::sync::atomic::Ordering::Relaxed) as i64, a[1].load(std::sync::atomic::Ordering::Relaxed).max(1) as f64);
                let d = unsafe { std::slice::from_raw_parts(x.at::<u64>(crate::handoff::DIAG + 16 * l), 2) };
                (s1 as f64 / n1 / 1e3, d[0] as i64 as f64 / (d[1].max(1) as f64) / 1e3)
            })
            .collect()
    }

    /// expert bytes the CPU worker's forward has read
    pub fn cpu_fwd_bytes(&self) -> u64 {
        self.worker.as_ref().map_or(0, |w| w.fwd_bytes.load(std::sync::atomic::Ordering::Relaxed))
    }

    /// the CPU worker's lookahead counters (CpuWorker::la)
    pub fn cpu_lookahead(&self) -> [u64; 11] {
        self.worker.as_ref().map_or([0; 11], |w| std::array::from_fn(|i| w.la[i].load(std::sync::atomic::Ordering::Relaxed)))
    }

    /// LUMA_LOOKAHEAD2's counters: [PRED, PRED2][rank][predicted, picked] (handoff::La2)
    pub fn cpu_lookahead2(&self) -> [[[u64; 2]; 8]; 2] {
        self.worker.as_ref().map_or([[[0; 2]; 8]; 2], |w| std::array::from_fn(|j| std::array::from_fn(|r| std::array::from_fn(|i| w.la2[j][r][i].load(std::sync::atomic::Ordering::Relaxed)))))
    }

    /// CPU worker [idle, prep, forward] seconds
    pub fn cpu_split_s(&self) -> [f64; 3] {
        self.worker.as_ref().map_or([0.0; 3], |w| std::array::from_fn(|i| w.split_ns[i].load(std::sync::atomic::Ordering::Relaxed) as f64 * 1e-9))
    }

    fn bonus_ptr(&self, li: usize) -> u64 {
        self.bonus.as_ref().map_or(0, |b| b.ptr + (li * self.m.cfg.n_experts * 4) as u64)
    }

    /// the router's top-k over `t` rows of logits [t][n_experts] (picks [t][k] i32 at `idx`, weights [t][k] f32 at
    /// `wts`): router_topk_par, one thread per expert, or with LUMA_ROUTER_PAR=0 router_topk, one warp per row
    fn route_topk(&self, t: usize, logits: u64, bias: u64, idx: u64, wts: u64, k: usize, bonus: u64) -> Result<()> {
        let c = &self.m.cfg;
        let (name, block) = if self.router_par { ("router_topk_par", (c.n_experts as u32).div_ceil(32) * 32) } else { ("router_topk", 32) };
        self.g.launch(self.k[name], (t as u32, 1, 1), block, 0, &[Arg::P(logits), Arg::P(bias), Arg::P(idx), Arg::P(wts), Arg::I(c.n_experts as i32), Arg::I(k as i32), Arg::F(c.route_scale), Arg::P(bonus)])
    }

    fn gemv(&self, w: &DMat, x: u64, y: u64) -> Result<()> {
        self.gemv_rows(w, 0, w.rows, x, y)
    }

    /// rows [r0, r0 + n) of w
    fn gemv_rows(&self, w: &DMat, r0: usize, n: usize, x: u64, y: u64) -> Result<()> {
        self.gemv_rows_t(w, r0, n, x, y, 1)
    }

    fn gemv_rows_t(&self, w: &DMat, r0: usize, n: usize, x: u64, y: u64, t: usize) -> Result<()> {
        self.gemv_rows_on(false, w, r0, n, x, y, t)
    }

    /// `gemv_rows_t` on the main or (`side`) the side stream
    #[allow(clippy::too_many_arguments)]
    fn gemv_rows_on(&self, side: bool, w: &DMat, r0: usize, n: usize, x: u64, y: u64, t: usize) -> Result<()> {
        if let Some(m1) = &w.m1 {
            anyhow::ensure!(r0 == 0 && n == w.rows && m1.batch == 1 && !side, "EXL3 dense: whole single matrices on main / aux only (rows {r0}+{n} of {})", w.rows);
            if t > 1 {
                return self.m1_gemv_rows(w.buf.ptr, m1, 1, 0, x, m1.k, 0, y, m1.n, 0, t, false);
            }
            return self.m1_gemv(w, m1, 1, 0, x, 0, y, false);
        }
        let launch = |k: Kernel, grid: (u32, u32, u32), block: u32, args: &[Arg]| if side { self.g.launch_side(k, grid, block, 0, args) } else { self.g.launch(k, grid, block, 0, args) };
        if let Some((hi, sc, d)) = &w.q6 {
            let k = w.cols;
            let sk = n < 2048;
            let (lo, hi, sc, d) = (w.buf.ptr + (r0 * k / 2) as u64, hi.ptr + (r0 * k / 4) as u64, sc.ptr + (r0 * k / 16) as u64, d.ptr + (r0 * k / 256 * 2) as u64);
            // below 2K rows one block per row (split k), as for Q8; else 4 warps of 2 rows
            let grid = ((n as u32).div_ceil(if sk { 1 } else { 8 }), 1, 1);
            if t == 1 {
                // one token: the T = 1 kernels (fewer registers, same arithmetic)
                let kn = if sk { "gemv_q6p_sk1" } else { "gemv_q6p1" };
                return launch(self.k[kn], grid, 128, &[Arg::P(lo), Arg::P(x), Arg::P(y), Arg::I(n as i32), Arg::I(k as i32), Arg::P(hi), Arg::P(sc), Arg::P(d)]);
            }
            return launch(
                self.k[if sk { "gemv_q6p_sk" } else { "gemv_q6p" }],
                grid,
                128,
                &[Arg::P(lo), Arg::P(x), Arg::P(y), Arg::I(n as i32), Arg::I(k as i32), Arg::I(t as i32), Arg::I(k as i32), Arg::I(n as i32), Arg::P(hi), Arg::P(sc), Arg::P(d)],
            );
        }
        let kname = match w.ty {
            GType::Q8_0 if w.q8r => "gemv_q8r",
            GType::Q8_0 => "gemv_q8_0",
            GType::F16 => "gemv_f16",
            GType::BF16 => "gemv_bf16",
            GType::F32 => "gemv_f32",
            // [from lxe/dsx 75581c5] converted from an F16 copy (the Engram projections; checkpoint FP8
            // quantizes activations): gemv_f16's exact arithmetic (bit-identical to the F16 path, which takes its
            // 4-rows-per-block kernel from 2048 rows up)
            GType::Fp8B32 if !w.act_fp8 => {
                anyhow::ensure!(n >= 2048, "gemv_fp8b32_o: {n} rows (gemv_f16 would split k below 2048)");
                "gemv_fp8b32_o"
            }
            GType::Fp8B32 => "gemv_fp8b32",
            GType::Q2_0 => "gemv_q2_0",
            GType::Ptq1_0 => "gemv_ptq1_0",
            GType::Q2K => "gemv_q2_k",
            GType::Iq3Xxs => "gemv_iq3_xxs",
            GType::Iq4Nl => "gemv_iq4_nl",
            GType::Iq4Xs => "gemv_iq4_xs",
            GType::Q3K => "gemv_q3_k",
            GType::Q5K => "gemv_q5_k",
            t => bail!("no GPU gemv for {t:?}"),
        };
        let (wp, sp, _) = w.ptrs(r0);
        let x = if w.act_fp8 {
            // actq is main-stream scratch
            anyhow::ensure!(!side && !self.g.on_aux(), "FP8-activation gemv off the main stream");
            self.g.launch(self.k["fake_fp8_copy"], ((((t * w.cols) / 32) as u32).div_ceil(8), 1, 1), 256, 0, &[Arg::P(x), Arg::P(self.actq.ptr), Arg::I((t * w.cols) as i32)])?;
            self.actq.ptr
        } else {
            x
        };
        let cols = w.cols as i32;
        // few rows: one block per row with the warps splitting k (measured faster below ~2K rows)
        let sk = n < 2048 && matches!(kname, "gemv_q8r" | "gemv_f16" | "gemv_bf16" | "gemv_f32");
        let kname = if sk { match kname { "gemv_q8r" => "gemv_q8r_sk", "gemv_f16" => "gemv_f16_sk", "gemv_bf16" => "gemv_bf16_sk", _ => "gemv_f32_sk" } } else { kname };
        let per_block = if sk { 1 } else if kname == "gemv_q8r4" { 16 } else { 4 };
        // one token: the T = 1 kernels (fewer registers, same arithmetic)
        let kname = match kname {
            "gemv_f16" if t == 1 => "gemv_f16_1",
            "gemv_fp8b32_o" if t == 1 => "gemv_fp8b32_o1",
            "gemv_f16_sk" if t == 1 => "gemv_f16_sk1",
            "gemv_bf16_sk" if t == 1 => "gemv_bf16_sk1",
            // (one warp per row: measured slower than gemv_q8r for o_b's 8192 inputs, faster up to 5120)
            "gemv_q8r" if t == 1 && cols <= 5120 => "gemv_q8r1",
            "gemv_q8r_sk" if t == 1 => "gemv_q8r_sk1",
            _ => kname,
        };
        launch(
            self.k[kname],
            ((n as u32).div_ceil(per_block), 1, 1),
            128,
            &[Arg::P(wp), Arg::P(x), Arg::P(y), Arg::I(n as i32), Arg::I(cols), Arg::I(t as i32), Arg::I(cols), Arg::I(n as i32), Arg::P(sp)],
        )
    }

    /// EXL3 dense, one token: y [batch][n] = matrix b on x + b * xstride (f32 elements), b < batch, in one
    /// launch (m1f_gemv_12): matrix b at w.buf + b * stride, or `w1` (a second DMat's buffer) for b = 1 when nonzero;
    /// `round`: bf16-rounded outputs (wo_a's)
    #[allow(clippy::too_many_arguments)]
    fn m1_gemv(&self, w: &DMat, m1: &M1Dense, batch: usize, w1: u64, x: u64, xstride: usize, y: u64, round: bool) -> Result<()> {
        let (s, groups) = (m1.splits(batch), m1.k / 256);
        let (part, cnt) = &self.m1s[self.g.on_aux() as usize];
        anyhow::ensure!(batch * s * m1.n * 4 <= M1_PART && batch * m1.n / 128 <= M1_CNT, "EXL3 dense scratch: {batch} x {s} x {}", m1.n);
        let smem = (4 * 256 * groups.div_ceil(s)) as u32;
        let grid = ((s * m1.n / 128) as u32, batch as u32, 1);
        let args = [
            Arg::P(w.buf.ptr),
            Arg::P(m1.stride() as u64),
            Arg::P(w1),
            Arg::P(x),
            Arg::I(xstride as i32),
            Arg::P(y),
            Arg::I(m1.k as i32),
            Arg::I(m1.n as i32),
            Arg::I(s as i32),
            Arg::P(part.ptr),
            Arg::P(cnt.ptr),
            Arg::I(round as i32),
        ];
        // LUMA_OLD_M1F=1: the unpipelined kernel; LUMA_M1F_EF=0 disables sm_100+ L2::evict_first (m1f_gemv_12_ef)
        static OLD: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| std::env::var_os("LUMA_OLD_M1F").is_some());
        static EF_ENV: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| !std::env::var("LUMA_M1F_EF").is_ok_and(|v| v == "0"));
        let kn = match (m1.k2, *OLD, self.g.arch >= 100 && *EF_ENV) {
            (10, _, true) => "m1f_gemv_10_ef",
            (10, _, false) => "m1f_gemv_10",
            (12, true, _) => "m1f_gemv_12_old",
            (12, false, true) => "m1f_gemv_12_ef",
            (12, false, false) => "m1f_gemv_12",
            _ => unreachable!("m1_gemv: unsupported dense k2={}", m1.k2),
        };
        self.g.launch(self.k[kn], grid, 128, smem, &args)
    }

    /// `m1_gemv` on `t` (<= PASS_T) input rows at once (m1f_gemv_rows_12): each weight is decoded once; each row's output
    /// equals `m1_gemv` on that row (the same splits, the same sums in the same order). Row r of matrix b: input at
    /// x + b * xbstride + r * ldx, output at y + b * ybstride + r * ldy (f32 elements)
    #[allow(clippy::too_many_arguments)]
    fn m1_gemv_rows(&self, wbase: u64, m1: &M1Dense, batch: usize, w1: u64, x: u64, ldx: usize, xbstride: usize, y: u64, ldy: usize, ybstride: usize, t: usize, round: bool) -> Result<()> {
        let Some((part, cnt)) = self.m1r.as_ref().map(|r| &r[self.g.on_aux() as usize]) else { bail!("EXL3 dense rows: no scratch") };
        let (s, groups) = (m1.splits(batch), m1.k / 256);
        anyhow::ensure!((1..=PASS_T).contains(&t) && m1.k2 == 12 && batch * s * t * m1.n * 4 <= part.bytes && batch * m1.n / 128 <= M1_CNT, "EXL3 dense rows: {batch} x {s} x {t} x {}, K2 {}", m1.n, m1.k2);
        let smem = (t * 4 * 256 * groups.div_ceil(s)) as u32;
        let i = |v: usize| Arg::I(v as i32);
        let args = [Arg::P(wbase), Arg::P(m1.stride() as u64), Arg::P(w1), Arg::P(x), i(ldx), i(xbstride), Arg::P(y), i(ldy), i(ybstride), i(m1.k), i(m1.n), i(s), i(t), Arg::P(part.ptr), Arg::P(cnt.ptr), Arg::I(round as i32)];
        static OLD: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| std::env::var_os("LUMA_OLD_M1F").is_some());
        static EF_ENV: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| !std::env::var("LUMA_M1F_EF").is_ok_and(|v| v == "0"));
        let kn = if *OLD {
            "m1f_gemv_rows_12"
        } else {
            match (t, self.g.arch >= 100 && *EF_ENV) {
                (2, true) => "m1f_gemv_rows_12_t2_ef",
                (2, false) => "m1f_gemv_rows_12_t2",
                (3, true) => "m1f_gemv_rows_12_t3_ef",
                (3, false) => "m1f_gemv_rows_12_t3",
                (4, true) => "m1f_gemv_rows_12_t4_ef",
                (4, false) => "m1f_gemv_rows_12_t4",
                _ => "m1f_gemv_rows_12",
            }
        };
        self.g.launch(self.k[kn], ((s * m1.n / 128) as u32, batch as u32, 1), 128, smem, &args)
    }

    /// the shared expert's gate and up for `t` tokens into g / u (u = g + t * inter floats): with the EXL3 dense
    /// half one launch for both (the same input), else two GEMVs
    fn shared_gate_up(&self, l: &DLayer, x: u64, g_ptr: u64, u_ptr: u64, t: usize) -> Result<()> {
        if let (Some(mg), Some(mu)) = (&l.sh_gate.m1, &l.sh_up.m1) {
            anyhow::ensure!(u_ptr == g_ptr + (t * mg.n * 4) as u64 && (mg.k, mg.n, mg.k2) == (mu.k, mu.n, mu.k2), "EXL3 shared expert: gate / up layout");
            if t > 1 {
                return self.m1_gemv_rows(l.sh_gate.buf.ptr, mg, 2, l.sh_up.buf.ptr, x, mg.k, 0, g_ptr, mg.n, t * mg.n, t, false);
            }
            return self.m1_gemv(&l.sh_gate, mg, 2, l.sh_up.buf.ptr, x, 0, g_ptr, false);
        }
        self.gemv_t(&l.sh_gate, x, g_ptr, t)?;
        self.gemv_t(&l.sh_up, x, u_ptr, t)
    }

    fn rmsnorm(&self, x: u64, w: &Buf, out: u64, n: usize, round: bool) -> Result<()> {
        let eps = self.m.cfg.eps;
        self.g.launch(
            self.k["rmsnorm"],
            (1, 1, 1),
            1024,
            0,
            &[Arg::P(x), Arg::P(w.ptr), Arg::P(out), Arg::I(n as i32), Arg::I(n as i32), Arg::I(n as i32), Arg::F(eps), Arg::I(round as i32)],
        )
    }

    fn rope(&self, x: u64, heads: usize, hd: usize, compressed: bool, pos: usize, inverse: bool) -> Result<()> {
        let c = &self.m.cfg;
        let f = if compressed { &self.freqs.1 } else { &self.freqs.0 };
        self.g.launch(
            self.k["rope"],
            (((heads * c.rope_dim / 2) as u32).div_ceil(256), 1, 1),
            256,
            0,
            &[Arg::P(x), Arg::P(f.ptr), Arg::I(heads as i32), Arg::I(hd as i32), Arg::I(c.rope_dim as i32), Arg::I((heads * hd) as i32), Arg::I(pos as i32), Arg::I(inverse as i32)],
        )
    }

    fn fake_fp8(&self, x: u64, n: usize) -> Result<()> {
        self.g.launch(self.k["fake_fp8"], ((n as u32 / 32).div_ceil(8), 1, 1), 256, 0, &[Arg::P(x), Arg::I(n as i32)])
    }

    fn fake_fp4(&self, x: u64, n: usize, block: usize, e4m3s: bool) -> Result<()> {
        self.g.launch(
            self.k["fake_fp4"],
            ((n as u32 / 32).div_ceil(8), 1, 1),
            256,
            0,
            &[Arg::P(x), Arg::I(n as i32), Arg::I(block as i32), Arg::I(e4m3s as i32)],
        )
    }

    fn store_bf16(&self, x: u64, dst: u64, n: usize) -> Result<()> {
        self.g.launch(self.k["store_bf16"], ((n as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(x), Arg::P(dst), Arg::I(n as i32)])
    }

    /// LUMA_ABLATE: `rows` rows of `ld` floats at `y`, layer `li`'s writer `site` (ABL_*), ablated in place
    /// (`round`: to bf16) on the main stream, or the side stream (`side`); nothing without a vector there or with the
    /// slot's ablation off (`set_ablate`)
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn ablate_rows(&self, li: usize, site: usize, y: u64, rows: usize, ld: usize, round: bool, side: bool) -> Result<()> {
        let Some(v) = self.ablate.get(li).and_then(|s| s[site].as_ref()).filter(|_| self.ablate_on) else { return Ok(()) };
        let args = [Arg::P(y), Arg::P(v.ptr), Arg::I(self.m.cfg.dim as i32), Arg::I(ld as i32), Arg::I(round as i32)];
        if side {
            self.g.launch_side(self.k["ablate_rows"], (rows as u32, 1, 1), 1024, 0, &args)
        } else {
            self.g.launch(self.k["ablate_rows"], (rows as u32, 1, 1), 1024, 0, &args)
        }
    }

    /// LUMA_ABLATE vectors are loaded.
    pub fn has_ablate(&self) -> bool {
        !self.ablate.is_empty()
    }

    /// Whether the current slot's prefill and decode apply LUMA_ABLATE from here on (the slot keeps it).
    pub fn set_ablate(&mut self, on: bool) {
        self.ablate_on = on;
    }

    fn engram(&mut self, li: usize, eidx: usize) -> Result<()> {
        // rows were staged by the engram reader (waited for before this layer). Copied and projected on the side
        // stream into this layer's own buffers (that needs nothing GPU0 computes in the step, and the 315 MB projection
        // then overlaps the layers before); only engram_gate, which updates h, waits for it in stream order
        let c = &self.m.cfg;
        let n = (c.engram_ngram - 1) * c.engram_heads * c.engram_dim;
        let kvn = (c.hc + 1) * c.dim;
        let hb = self.eng_host.as_mut_slice::<f32>();
        let off = eidx * n;
        let (rows, kv) = (self.eng_rows.ptr + (eidx * n * 4) as u64, self.eng_kv.ptr + (eidx * kvn * 4) as u64);
        self.g.htod_side(rows, &hb[off..off + n])?;
        let l = &self.layers[li];
        let w = l.engram_kv.as_ref().unwrap();
        anyhow::ensure!(w.rows == kvn, "Engram projection with {} rows, {kvn} expected", w.rows);
        self.gemv_rows_on(true, w, 0, w.rows, rows, kv, 1)?;
        self.g.record(self.eng_ev[eidx], true)?;
        self.g.wait(self.eng_ev[eidx], false)?;
        self.ablate_rows(li, ABL_ENGRAM, kv + (c.hc * c.dim * 4) as u64, 1, kvn, false, false)?;
        self.g.launch(
            self.k["engram_gate"],
            (c.hc as u32, 1, 1),
            1024,
            0,
            &[Arg::P(self.h.ptr), Arg::P(kv), Arg::P(l.engram_qk.as_ref().unwrap().ptr), Arg::I(c.dim as i32), Arg::F(c.eps)],
        )
    }

    /// The two layer tails of decode run over clusters of eight blocks a token (`ablate_tail_cl`, `combine_tail_cl`)
    fn tail_cl(&self) -> bool {
        self.m.cfg.dim <= 5120 && self.g.arch >= 90
    }

    /// the aux stream waits for the main stream's work so far
    fn aux_fork(&self) -> Result<()> {
        self.g.record(self.ev_fork, false)?;
        self.g.wait_aux(self.ev_fork)
    }

    /// `f`'s launches on the aux stream
    fn on_aux<R>(&mut self, f: impl FnOnce(&mut Self) -> Result<R>) -> Result<R> {
        self.g.set_aux(true);
        let r = f(self);
        self.g.set_aux(false);
        r
    }

    /// A sublayer's mixes are first read by its hc_post (its input x is collapsed with the previous
    /// sublayer's pre), so they are computed on the aux stream (after an `aux_fork` where h is final) beside the
    /// sublayer; `hc_join` makes the main stream wait for them. Scratch: tmp2 past the router's picks.
    fn hc_mixes(&mut self, ffn: bool, li: usize) -> Result<()> {
        self.on_aux(|s| {
            let c = &s.m.cfg;
            let l = &s.layers[li];
            let (fnw, out) = if ffn { (&l.hc_ffn, &s.mix_f) } else { (&l.hc_attn, &s.mix_a) };
            // dots split 8 ways for more blocks, then the per-token reduction
            let part = s.tmp2.ptr + HC_PART_OFF;
            s.g.launch(s.k["hc_part"], (25, 1, 8), 256, 0, &[Arg::P(fnw.0.buf.ptr), Arg::P(s.h.ptr), Arg::P(part), Arg::I((c.hc * c.dim) as i32), Arg::I(8)])?;
            s.g.launch(s.k["hc_reduce_finish"], (1, 1, 1), 32, 0, &[Arg::P(part), Arg::P(out.ptr), Arg::P(fnw.1.ptr), Arg::P(fnw.2.ptr), Arg::I((c.hc * c.dim) as i32), Arg::I(8), Arg::F(c.eps), Arg::F(c.hc_eps), Arg::I(c.sinkhorn_iters as i32)])
        })?;
        self.g.record_aux(self.ev_mix)
    }

    /// the main stream waits for the last `hc_mixes`
    fn hc_join(&self) -> Result<()> {
        self.g.wait(self.ev_mix, false)
    }

    /// Layer `li`'s attention weights prefetched into L2 once the main stream gets here (while GPU0 waits for the
    /// CPU's experts), so its GEMVs read them from L2 (the same values). LUMA_L2PF picks the set (l2pf_mode): the
    /// RTX 5090 this was written for has 96 MB of L2, the 3090 6 MB, which the ~97 MB of a whole layer flushes before
    /// the next layer's first GEMV (q_a) runs. LUMA_L2PF_LD (default; `l2pf_ld`): real loads (l2_prefetch_ld) on a
    /// low-priority stream of their own, so the next layer's aux branch (kv, compressor, indexer, hc mixes) is not
    /// queued behind them and its main-stream kernels win the SMs, on a grid of about two blocks per seven SMs
    /// (l2pf_blocks); `=0`: the cp.async.bulk prefetch hints (l2_prefetch) on the aux stream, most of which the 5090
    /// drops.
    fn l2_prefetch_attn(&mut self, li: usize) -> Result<()> {
        if let Some((ev, s)) = self.l2pf_ld.as_ref() {
            // after GPU0's work so far (this layer's experts and shared expert), on its own stream; nothing waits
            // for it. Up to 8 regions per launch, in order; unused pairs (null, 0); the 17th argument, the kernel's
            // `sink`, stays null (nothing is written)
            self.g.record(*ev, false)?;
            self.g.wait_bg(*ev, s)?;
            let blocks = l2pf_blocks(self.g.sms);
            let (mut args, mut n) = ([Arg::I(0); 17], 0);
            for (p, bytes) in l2pf_mats(&self.layers[li]).into_iter().flatten().flat_map(|m| m.regions()) {
                (args[2 * n], args[2 * n + 1]) = (Arg::P(p), Arg::I((bytes & !15) as i32));
                n += 1;
                if n == 8 {
                    self.g.launch_bg(s, self.k["l2_prefetch_ld"], (blocks, 1, 1), 256, 0, &args)?;
                    (args, n) = ([Arg::I(0); 17], 0);
                }
            }
            if n > 0 {
                self.g.launch_bg(s, self.k["l2_prefetch_ld"], (blocks, 1, 1), 256, 0, &args)?;
            }
            return Ok(());
        }
        self.aux_fork()?;
        self.on_aux(|s| {
            // up to 8 regions per launch: (pointer, bytes) pairs
            let (mut args, mut n, mut most) = ([Arg::I(0); 16], 0, 0);
            for (p, bytes) in l2pf_mats(&s.layers[li]).into_iter().flatten().flat_map(|m| m.regions()) {
                (args[2 * n], args[2 * n + 1]) = (Arg::P(p), Arg::I((bytes & !15) as i32));
                (n, most) = (n + 1, most.max(bytes));
                if n == 8 {
                    s.g.launch(s.k["l2_prefetch"], (most.div_ceil(262144) as u32, 8, 1), 32, 0, &args)?;
                    (n, most) = (0, 0);
                }
            }
            if n > 0 {
                s.g.launch(s.k["l2_prefetch"], (most.div_ceil(262144) as u32, n as u32, 1), 32, 0, &args)?;
            }
            Ok(())
        })
    }

    fn attention(&mut self, li: usize) -> Result<()> {
        let m = self.m;
        let c = &m.cfg;
        let t = self.pos;
        let (hd, nh) = (c.head_dim, c.n_heads);
        let ratio = m.layers[li].ratio;
        let compressed = ratio > 0;
        // the new KV row, the compressor and the indexer read only x (the indexer also qr): they run on the
        // aux stream beside the queries and are joined before the attention, as are the attention half's hc mixes (h is
        // final here), queued first; behind the indexer's longer branch the mixes come last and are joined after o_b
        // (each join costs the main stream its overlapped launch, ~2 us)
        let long = compressed && c.index_sources.contains(&li);
        // LUMA_IDX_QFIRST: the indexer's queries (they read only qr) here, before q_b, on the layers whose attn_kv
        // runs `indexer` (an index layer with a compressed row)
        let has_idx = long && (t + 1) / ratio > 0;
        let qfirst = has_idx && idx_qfirst();
        // [DS-D95] LUMA_KV_ON_MAIN (default on; 0 off): run wkv + kv_finish on main stream after q_b + rope on index layers
        static KV_ON_MAIN: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| !std::env::var("LUMA_KV_ON_MAIN").is_ok_and(|v| v == "0"));
        // [DS-D96] LUMA_CAND_LATE (default on; 0 off): defer cand_layer topk.blocks + keep_compact past ev_kv behind attn + o_proj
        static CAND_LATE: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| !std::env::var("LUMA_CAND_LATE").is_ok_and(|v| v == "0"));
        let kv_on_main = has_idx && *KV_ON_MAIN;
        let cand_late = has_idx && *CAND_LATE && li == c.cand_layer;
        self.aux_fork()?;
        if !long {
            self.hc_mixes(false, li)?;
        }
        let l = &self.layers[li];
        self.gemv(&l.q_a, self.x.ptr, self.qr.ptr)?;
        self.rmsnorm(self.qr.ptr, &l.q_a_norm, self.qr.ptr, c.q_lora, true)?;
        if qfirst {
            // their codes, which the aux branch's scoring waits for (ev_iq)
            self.idx_queries(li)?;
            self.g.record(self.ev_iq, false)?;
        } else {
            self.g.record(self.ev_qr, false)?;
        }
        let n_comp_rows = self.on_aux(|s| s.attn_kv(li, qfirst, kv_on_main, cand_late))?;
        self.g.record_aux(self.ev_kv)?;
        if cand_late {
            self.on_aux(|s| {
                let c = &s.m.cfg;
                let end = (s.pos + 1) / s.m.layers[li].ratio;
                let nb = end.div_ceil(c.cand_block);
                let rows = crate::topk::Rows { scores: s.score.ptr, lds: end, rows: 1, ns: 0, n_max: end };
                let scratch = s.step_scratch.ptr;
                s.topk.blocks(&s.g, &rows, c.cand_block, c.cand_blocks, s.keep.ptr, nb, scratch)?;
                if nb > c.cand_blocks && idx_cand() && c.cand_block == 8 {
                    let (list, cnt) = (s.keep.ptr + cand_list_off(s.max_ctx, c.cand_block) as u64, s.keep.ptr + (cand_list_off(s.max_ctx, c.cand_block) + 4 * c.cand_blocks) as u64);
                    s.g.launch(s.k["keep_compact"], (1, 1, 1), 1024, 0, &[Arg::P(s.keep.ptr), Arg::I(nb as i32), Arg::P(list), Arg::P(cnt)])?;
                }
                Ok(())
            })?;
        }
        if long {
            self.hc_mixes(false, li)?;
        }
        let l = &self.layers[li];
        self.gemv(&l.q_b, self.qr.ptr, self.q.ptr)?;
        self.rope(self.q.ptr, nh, hd, compressed, t, false)?;
        self.ev(li, 11)?;
        if kv_on_main {
            let l = &self.layers[li];
            self.gemv(&l.kv, self.x.ptr, self.kvv.ptr)?;
            let w = c.window;
            let f = if compressed { &self.freqs.1 } else { &self.freqs.0 };
            self.g.launch(self.k["kv_finish"], (1, 1, 1), 1024, 0, &[Arg::P(self.kvv.ptr), Arg::P(l.kv_norm.ptr), Arg::I(hd as i32), Arg::F(c.eps), Arg::P(f.ptr), Arg::I(c.rope_dim as i32), Arg::I(t as i32), Arg::P(l.window.ptr + ((t % w) * hd * 2) as u64)])?;
            self.ev(li, 12)?;
        }
        self.g.wait(self.ev_kv, false)?;
        self.ev(li, 13)?;
        let w = c.window;
        let l = &self.layers[li];
        let comp_ptr = if n_comp_rows > 0 { self.layers[self.comp_src].comp_cache.as_ref().unwrap().ptr } else { 0 };
        let f = if compressed { &self.freqs.1 } else { &self.freqs.0 };
        if std::env::var_os("LUMA_OLD_ATTN").is_none() && hd <= 1024 && hd % 32 == 0 && c.rope_dim % 32 == 0 {
            // the merge, inverse rope and fake_fp8 in one launch (sparse_attn_merge_rf)
            static IDX_OPT: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| !std::env::var("LUMA_IDX_OPT").is_ok_and(|v| v == "0"));
            let s = self.sparse_attn_tiles(1, self.q.ptr, l.window.ptr, self.tokp.ptr, w, comp_ptr, self.comp_idx.ptr, n_comp_rows, 0)?;
            let kname = if *IDX_OPT { "sparse_attn_merge_rf_rows" } else { "sparse_attn_merge_rf" };
            self.g.launch(self.k[kname], (1, nh as u32, 1), hd as u32, 0, &[Arg::P(self.attn_part.ptr), Arg::I(s as i32), Arg::P(l.sinks.ptr), Arg::P(self.o.ptr), Arg::I(nh as i32), Arg::I(hd as i32), Arg::P(f.ptr), Arg::I(c.rope_dim as i32), Arg::I(t as i32), Arg::I(1)])?;
            self.ev(li, 14)?;
        } else {
            self.sparse_attn_small(1, self.q.ptr, l.window.ptr, self.tokp.ptr, w, comp_ptr, self.comp_idx.ptr, n_comp_rows, l.sinks.ptr, self.o.ptr)?;
            self.ev(li, 14)?;
            // inverse rope + fake_fp8 in one launch
            self.g.launch(self.k["rope_fp8"], (((nh * hd / 32) as u32).div_ceil(8), 1, 1), 256, 0, &[Arg::P(self.o.ptr), Arg::P(f.ptr), Arg::I(nh as i32), Arg::I(hd as i32), Arg::I(c.rope_dim as i32), Arg::I(t as i32), Arg::I(1)])?;
        }
        let gsz = nh * hd / c.o_groups;
        // o_a's output bf16-rounded: by gemv_q6g / gemv_q8g_bf itself, else a round_bf16 pass
        let rounded = if let Some(m1) = &l.o_a.m1 {
            // EXL3 dense: the 8 groups in one launch, bf16-rounded by the kernel
            anyhow::ensure!(m1.batch == c.o_groups && m1.k == gsz && m1.n == c.o_lora, "EXL3 wo_a: {} x {} x {}", m1.batch, m1.k, m1.n);
            self.m1_gemv(&l.o_a, m1, m1.batch, 0, self.o.ptr, m1.k, self.r.ptr, true)?;
            true
        } else if l.o_a.q8r {
            let (wp, sp, _) = l.o_a.ptrs(0);
            self.g.launch(self.k["gemv_q8g_bf"], (((c.o_groups * c.o_lora) as u32).div_ceil(4), 1, 1), 128, 0, &[Arg::P(wp), Arg::P(self.o.ptr), Arg::P(self.r.ptr), Arg::I((c.o_groups * c.o_lora) as i32), Arg::I(gsz as i32), Arg::I(c.o_lora as i32), Arg::I(gsz as i32), Arg::P(sp)])?;
            true
        } else if let (Some((hi, sc, d)), true) = (&l.o_a.q6, l.o_a.cols == gsz) {
            // 6-bit dense: all groups in one launch (8 per-group launches before)
            let rows = c.o_groups * c.o_lora;
            self.g.launch(self.k["gemv_q6g"], ((rows as u32).div_ceil(8), 1, 1), 128, 0, &[Arg::P(l.o_a.buf.ptr), Arg::P(self.o.ptr), Arg::P(self.r.ptr), Arg::I(rows as i32), Arg::I(gsz as i32), Arg::I(c.o_lora as i32), Arg::P(hi.ptr), Arg::P(sc.ptr), Arg::P(d.ptr)])?;
            true
        } else {
            for gi in 0..c.o_groups {
                self.gemv_rows(&l.o_a, gi * c.o_lora, c.o_lora, self.o.ptr + (gi * gsz * 4) as u64, self.r.ptr + (gi * c.o_lora * 4) as u64)?;
            }
            false
        };
        if !rounded {
            self.g.launch(self.k["round_bf16"], (((c.o_groups * c.o_lora) as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(self.r.ptr), Arg::I((c.o_groups * c.o_lora) as i32)])?;
        }
        self.gemv(&l.o_b, self.r.ptr, self.a.ptr)?;
        if long {
            self.hc_join()?;
        }
        Ok(())
    }

    /// the attention's x-side branch (aux stream): the new KV row into the window, the compressor and the
    /// indexer; the number of compressed rows the attention reads. `qfirst`: `attention` queued the indexer's
    /// queries on the main stream (LUMA_IDX_QFIRST)
    fn attn_kv(&mut self, li: usize, qfirst: bool, skip_kv: bool, cand_late: bool) -> Result<usize> {
        let m = self.m;
        let c = &m.cfg;
        let t = self.pos;
        let hd = c.head_dim;
        let ratio = m.layers[li].ratio;
        let compressed = ratio > 0;
        if !skip_kv {
            let l = &self.layers[li];
            self.gemv(&l.kv, self.x.ptr, self.kvv.ptr)?;
            // rmsnorm + rope + fake_fp8 + bf16 store of the new KV row in one launch
            let w = c.window;
            let f = if compressed { &self.freqs.1 } else { &self.freqs.0 };
            self.g.launch(self.k["kv_finish"], (1, 1, 1), 1024, 0, &[Arg::P(self.kvv.ptr), Arg::P(l.kv_norm.ptr), Arg::I(hd as i32), Arg::F(c.eps), Arg::P(f.ptr), Arg::I(c.rope_dim as i32), Arg::I(t as i32), Arg::P(l.window.ptr + ((t % w) * hd * 2) as u64)])?;
            self.ev(li, 12)?;
        }
        let mut n_comp_rows = 0usize;
        if compressed {
            let compress_len = (t + 1) / ratio;
            let is_src = c.kv_sources.contains(&li);
            let mut have_latent = false;
            if is_src {
                let l = &self.layers[li];
                if ratio == 1 {
                    self.gemv(l.comp_kv.as_ref().unwrap(), self.x.ptr, self.lat.ptr)?;
                    self.rmsnorm(self.lat.ptr, l.comp_norm.as_ref().unwrap(), self.lat.ptr, hd, false)?;
                    have_latent = true;
                } else {
                    let (ks, ss) = l.comp_state.as_ref().unwrap();
                    let slot = t % ratio;
                    self.gemv(l.comp_kv.as_ref().unwrap(), self.x.ptr, ks.ptr + (slot * hd * 4) as u64)?;
                    self.gemv(l.comp_gate.as_ref().unwrap(), self.x.ptr, ss.ptr + (slot * hd * 4) as u64)?;
                    if (t + 1) % ratio == 0 {
                        static IDX_FUSE: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| !std::env::var("LUMA_IDX_FUSE").is_ok_and(|v| v == "0"));
                        if *IDX_FUSE && hd <= 1024 {
                            self.g.launch(self.k["compress_pool_norm"], (1, 1, 1), hd as u32, 0, &[Arg::P(ks.ptr), Arg::P(ss.ptr), Arg::P(l.comp_norm.as_ref().unwrap().ptr), Arg::P(self.lat.ptr), Arg::I(ratio as i32), Arg::I(hd as i32), Arg::F(c.eps)])?;
                        } else {
                            self.g.launch(self.k["compress_pool"], (1, 1, 1), 512, 0, &[Arg::P(ks.ptr), Arg::P(ss.ptr), Arg::P(self.lat.ptr), Arg::I(ratio as i32), Arg::I(hd as i32)])?;
                            self.rmsnorm(self.lat.ptr, l.comp_norm.as_ref().unwrap(), self.lat.ptr, hd, false)?;
                        }
                        have_latent = true;
                    }
                }
                self.comp_src = li;
            }
            if c.index_sources.contains(&li) {
                if compress_len == 0 {
                    self.topk_k = 0;
                } else {
                    self.indexer(li, have_latent, qfirst, cand_late)?;
                }
            }
            if have_latent {
                static IDX_FUSE: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| !std::env::var("LUMA_IDX_FUSE").is_ok_and(|v| v == "0"));
                if *IDX_FUSE && hd <= 1024 && hd % 32 == 0 && c.rope_dim % 32 == 0 {
                    let l = &self.layers[li];
                    let dst = l.comp_cache.as_ref().unwrap().ptr + (l.n_comp * comp_row_bytes(hd)) as u64;
                    self.g.launch(self.k["rope_store_fp4_e4m3"], (1, 1, 1), hd as u32, 0, &[Arg::P(self.lat.ptr), Arg::P(self.freqs.1.ptr), Arg::P(dst), Arg::I(hd as i32), Arg::I(c.rope_dim as i32), Arg::I((t + 1 - ratio) as i32)])?;
                    self.layers[li].n_comp += 1;
                } else {
                    self.rope(self.lat.ptr, 1, hd, true, t + 1 - ratio, false)?;
                    self.comp_append(li, self.lat.ptr, 1)?;
                }
            }
            n_comp_rows = self.topk_k;
        }
        Ok(n_comp_rows)
    }

    /// The indexer's query for this token on the current stream (it reads only qr): idx_q_b, rope and fake_fp4
    /// into iq, then its MXFP4 codes + units into iq_codes
    fn idx_queries(&self, li: usize) -> Result<()> {
        let c = &self.m.cfg;
        let (id, nh) = (c.idx_dim, c.idx_heads);
        let l = &self.layers[li];
        self.gemv(l.idx_q_b.as_ref().unwrap(), self.qr.ptr, self.iq.ptr)?;
        static IDX_FUSE: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| !std::env::var("LUMA_IDX_FUSE").is_ok_and(|v| v == "0"));
        if *IDX_FUSE && id % 32 == 0 && c.rope_dim % 32 == 0 {
            let nb = nh * (id / 32);
            self.g.launch(self.k["rope_mxfp4_codes"], ((nb as u32).div_ceil(8), 1, 1), 256, 0, &[Arg::P(self.iq.ptr), Arg::P(self.freqs.1.ptr), Arg::I(nh as i32), Arg::I(id as i32), Arg::I(c.rope_dim as i32), Arg::I(self.pos as i32), Arg::P(self.iq_codes.0.ptr), Arg::P(self.iq_codes.1.ptr)])
        } else {
            self.rope(self.iq.ptr, nh, id, true, self.pos, false)?;
            self.fake_fp4(self.iq.ptr, nh * id, 32, false)?;
            self.idx_codes_q(self.iq.ptr, 1, self.iq_codes.0.ptr, self.iq_codes.1.ptr)
        }
    }

    /// (aux stream) `qfirst`: the queries' codes come from the main stream (`attention`, LUMA_IDX_QFIRST)
    fn indexer(&mut self, li: usize, have_latent: bool, qfirst: bool, cand_late: bool) -> Result<()> {
        let m = self.m;
        let c = &m.cfg;
        let t = self.pos;
        let ratio = m.layers[li].ratio;
        let (id, nh) = (c.idx_dim, c.idx_heads);
        let owns_k = c.kv_sources.contains(&li);
        if owns_k {
            if have_latent {
                let l = &self.layers[li];
                self.gemv(l.idx_k.as_ref().unwrap(), self.lat.ptr, self.tmp.ptr)?;
                static IDX_FUSE: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| !std::env::var("LUMA_IDX_FUSE").is_ok_and(|v| v == "0"));
                if *IDX_FUSE && id <= 1024 && id % 32 == 0 && c.rope_dim % 32 == 0 {
                    let (kc, ku) = l.idx_codes.as_ref().unwrap();
                    let n = l.n_idx;
                    self.g.launch(self.k["idx_k_finish"], (1, 1, 1), id as u32, 0, &[Arg::P(self.tmp.ptr), Arg::P(l.idx_k_norm.as_ref().unwrap().ptr), Arg::P(self.freqs.1.ptr), Arg::I(id as i32), Arg::I(c.rope_dim as i32), Arg::F(c.eps), Arg::I((t + 1 - ratio) as i32), Arg::P(kc.ptr + (n * id) as u64), Arg::P(ku.ptr + (n * id / 32 * 4) as u64)])?;
                    self.layers[li].n_idx += 1;
                } else {
                    self.rmsnorm(self.tmp.ptr, l.idx_k_norm.as_ref().unwrap(), self.tmp.ptr, id, false)?;
                    self.rope(self.tmp.ptr, 1, id, true, t + 1 - ratio, false)?;
                    self.fake_fp4(self.tmp.ptr, id, 32, false)?;
                    self.idx_keys_append(li, self.tmp.ptr, 1)?;
                }
            }
            self.idxk_src = li;
        }
        let l = &self.layers[li];
        self.gemv(l.idx_proj.as_ref().unwrap(), self.x.ptr, self.iw.ptr)?;
        let wscale = (id as f32).powf(-0.5) * (nh as f32).powf(-0.5);
        self.g.launch(self.k["scale_bf16"], (1, 1, 1), 32, 0, &[Arg::P(self.iw.ptr), Arg::I(nh as i32), Arg::F(wscale)])?;
        if qfirst {
            // (aux stream, attn_kv) the queries' codes from the main stream
            self.g.wait_aux(self.ev_iq)?;
        } else {
            // (aux stream, attn_kv) the queries need qr from the main stream
            self.g.wait_aux(self.ev_qr)?;
            self.idx_queries(li)?;
        }
        let end = (t + 1) / ratio;
        let nvis = self.tokp.ptr + 4 * (c.window + if ratio == 1 { 0 } else { 1 }) as u64;
        let (qc, qu) = (self.iq_codes.0.ptr, self.iq_codes.1.ptr);
        let scratch = self.step_scratch.ptr;
        // layers past cand_layer with more blocks than it keeps: score only the kept blocks' keys (the
        // compact list keep_compact wrote at cand_layer) and select from that row (idx_cand)
        let nb = end.div_ceil(c.cand_block);
        let (list, cnt) = (self.keep.ptr + cand_list_off(self.max_ctx, c.cand_block) as u64, self.keep.ptr + (cand_list_off(self.max_ctx, c.cand_block) + 4 * c.cand_blocks) as u64);
        if li > c.cand_layer && nb > c.cand_blocks && idx_cand() && c.cand_block == 8 {
            let nc = c.cand_blocks * c.cand_block;
            let (kc, ku) = self.layers[self.idxk_src].idx_codes.as_ref().unwrap();
            static IDX_OPT: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| !std::env::var("LUMA_IDX_OPT").is_ok_and(|v| v == "0"));
            if *IDX_OPT {
                self.g.launch(self.k["indexer_score_i8_1"], (nc.div_ceil(64) as u32, 1, 1), 128, 0, &[Arg::P(qc), Arg::P(qu), Arg::P(kc.ptr), Arg::P(ku.ptr), Arg::P(self.iw.ptr), Arg::P(self.score.ptr), Arg::P(nvis), Arg::I(end as i32), Arg::P(list), Arg::P(cnt + 4)])?;
            } else {
                self.g.launch(self.k["indexer_score_i8"], (nc.div_ceil(64) as u32, 1, 1), 128, 0, &[Arg::P(qc), Arg::P(qu), Arg::P(kc.ptr), Arg::P(ku.ptr), Arg::P(self.iw.ptr), Arg::P(self.score.ptr), Arg::P(nvis), Arg::I(end as i32), Arg::I(1), Arg::P(list), Arg::P(cnt + 4), Arg::I(1)])?;
            }
            // the row's length, 8 * the kept blocks, from the device (cnt + 4); the grid is sized for the most
            let rows = crate::topk::Rows { scores: self.score.ptr, lds: nc, rows: 1, ns: cnt + 4, n_max: nc };
            self.topk.topk(&self.g, &rows, c.idx_topk, 0, 0, c.cand_block, self.comp_idx.ptr, c.idx_topk, scratch)?;
            self.g.launch(self.k["pos_remap"], (1, 1, 1), 1024, 0, &[Arg::P(self.comp_idx.ptr), Arg::P(list), Arg::I(c.idx_topk as i32)])?;
            self.topk_k = c.idx_topk.min(end);
            if !idx_cand_check() {
                return Ok(());
            }
            // LUMA_IDX_CAND=check: the dense selection too (kept, so outputs are the dense path's), compared
            self.g.sync_all()?;
            let got: Vec<i32> = self.g.download(self.comp_idx.ptr, c.idx_topk)?;
            let cs: Vec<f32> = self.g.download(self.score.ptr, nc)?;
            let lst: Vec<i32> = self.g.download(list, c.cand_blocks + 2)?;
            self.idx_score_i8(qc, qu, self.idxk_src, self.iw.ptr, self.score.ptr, nvis, end, 1)?;
            let rows = crate::topk::Rows { scores: self.score.ptr, lds: end, rows: 1, ns: 0, n_max: end };
            self.topk.topk(&self.g, &rows, c.idx_topk, self.keep.ptr, nb, c.cand_block, self.comp_idx.ptr, c.idx_topk, scratch)?;
            self.g.sync_all()?;
            let want: Vec<i32> = self.g.download(self.comp_idx.ptr, c.idx_topk)?;
            let ds: Vec<f32> = self.g.download(self.score.ptr, end)?;
            let keep: Vec<u8> = self.g.download(self.keep.ptr, nb)?;
            let n_c = lst[c.cand_blocks] as usize;
            let kept: Vec<usize> = (0..nb).filter(|&b| keep[b] != 0).collect();
            let list_ok = kept.len() == n_c && kept.iter().zip(&lst).all(|(&a, &b)| a == b as usize);
            let mut bad_scores = 0;
            for e in 0..8 * n_c {
                let k = lst[e / 8] as usize * 8 + e % 8;
                let d = if k < end { ds[k] } else { f32::NEG_INFINITY };
                if cs[e].to_bits() != d.to_bits() {
                    bad_scores += 1;
                }
            }
            let diff = got.iter().zip(&want).filter(|(a, b)| a != b).count();
            if diff > 0 || !list_ok || bad_scores > 0 {
                let i = got.iter().zip(&want).position(|(a, b)| a != b).unwrap_or(0);
                eprintln!(
                    "idx_cand check: pos {} layer {li}: {diff} of {} picks differ (first at {i}: got {} want {}), list {} ({} kept, count {n_c}), {bad_scores} scores differ",
                    self.pos, c.idx_topk, got[i], want[i], if list_ok { "ok" } else { "WRONG" }, kept.len()
                );
            }
            return Ok(());
        }
        self.idx_score_i8(qc, qu, self.idxk_src, self.iw.ptr, self.score.ptr, nvis, end, 1)?;
        let rows = crate::topk::Rows { scores: self.score.ptr, lds: end, rows: 1, ns: 0, n_max: end };
        if li == c.cand_layer && !cand_late {
            self.topk.blocks(&self.g, &rows, c.cand_block, c.cand_blocks, self.keep.ptr, nb, scratch)?;
            if nb > c.cand_blocks && idx_cand() && c.cand_block == 8 {
                self.g.launch(self.k["keep_compact"], (1, 1, 1), 1024, 0, &[Arg::P(self.keep.ptr), Arg::I(nb as i32), Arg::P(list), Arg::P(cnt)])?;
            }
        }
        let mask = if li > c.cand_layer { self.keep.ptr } else { 0 };
        self.topk.topk(&self.g, &rows, c.idx_topk, mask, nb, c.cand_block, self.comp_idx.ptr, c.idx_topk, scratch)?;
        self.topk_k = c.idx_topk.min(end);
        Ok(())
    }

    /// Append `rows` compressed latents (f32 [rows][hd], post-RoPE) to layer `li`'s comp_cache, FP4-rounded
    /// (fake_fp4 block 16, E4M3 scales) and packed in one pass.
    pub(crate) fn comp_append(&mut self, li: usize, x: u64, rows: usize) -> Result<()> {
        let hd = self.m.cfg.head_dim;
        let l = &self.layers[li];
        let dst = l.comp_cache.as_ref().unwrap().ptr + (l.n_comp * comp_row_bytes(hd)) as u64;
        self.g.launch(self.k["store_fp4_e4m3"], (((rows * hd / 32) as u32).div_ceil(8), 1, 1), 256, 0, &[Arg::P(x), Arg::P(dst), Arg::I((rows * hd) as i32), Arg::I(hd as i32)])?;
        self.layers[li].n_comp += rows;
        Ok(())
    }

    /// Append `rows` index keys (f32 [rows][idx_dim], MXFP4-rounded) to layer `li`'s key codes.
    pub(crate) fn idx_keys_append(&mut self, li: usize, k: u64, rows: usize) -> Result<()> {
        let id = self.m.cfg.idx_dim;
        let l = &self.layers[li];
        let (kc, ku) = l.idx_codes.as_ref().unwrap();
        let (n, nb) = (l.n_idx, rows * id / 32);
        self.g.launch(self.k["mxfp4_codes_f32"], ((nb as u32).div_ceil(8), 1, 1), 256, 0, &[Arg::P(k), Arg::P(kc.ptr + (n * id) as u64), Arg::P(ku.ptr + (n * id / 32 * 4) as u64), Arg::I(nb as i32)])?;
        self.layers[li].n_idx += rows;
        Ok(())
    }

    /// `rows` indexer queries (f32 [rows][heads][idx_dim], MXFP4-rounded) -> codes + units
    pub(crate) fn idx_codes_q(&self, q: u64, rows: usize, codes: u64, units: u64) -> Result<()> {
        let c = &self.m.cfg;
        let nb = rows * c.idx_heads * c.idx_dim / 32;
        self.g.launch(self.k["mxfp4_codes_f32"], ((nb as u32).div_ceil(8), 1, 1), 256, 0, &[Arg::P(q), Arg::P(codes), Arg::P(units), Arg::I(nb as i32)])
    }

    /// indexer_score on int8 tensor cores: `rows` query rows (codes / units) against the first `n` keys of `src`.
    /// LUMA_IDX_QP (default 8) query pairs per block share its staged keys (idx_qp)
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn idx_score_i8(&self, qc: u64, qu: u64, src: usize, w: u64, score: u64, nvis: u64, n: usize, rows: usize) -> Result<()> {
        let (kc, ku) = self.layers[src].idx_codes.as_ref().unwrap();
        static IDX_OPT: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| !std::env::var("LUMA_IDX_OPT").is_ok_and(|v| v == "0"));
        if rows == 1 && *IDX_OPT {
            return self.g.launch(self.k["indexer_score_i8_1"], ((n as u32).div_ceil(64), 1, 1), 128, 0, &[Arg::P(qc), Arg::P(qu), Arg::P(kc.ptr), Arg::P(ku.ptr), Arg::P(w), Arg::P(score), Arg::P(nvis), Arg::I(n as i32), Arg::P(0), Arg::P(0)]);
        }
        let qp = idx_qp().min(rows.div_ceil(2)).max(1);
        self.g.launch(self.k["indexer_score_i8"], ((n as u32).div_ceil(64), (rows.div_ceil(2 * qp)) as u32, 1), 128, 0, &[Arg::P(qc), Arg::P(qu), Arg::P(kc.ptr), Arg::P(ku.ptr), Arg::P(w), Arg::P(score), Arg::P(nvis), Arg::I(n as i32), Arg::I(rows as i32), Arg::P(0), Arg::P(0), Arg::I(qp as i32)])
    }

    /// [DS-P22] LUMA_PF_IDX_CLEAN: dense prefill indexer_score_i8 fused with cand_block=8 topk_blockmax on cand_layer.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn idx_score_i8_bmax(&self, qc: u64, qu: u64, src: usize, w: u64, score: u64, bmax: u64, nvis: u64, n: usize, rows: usize, nb_max: usize) -> Result<()> {
        let (kc, ku) = self.layers[src].idx_codes.as_ref().unwrap();
        let qp = idx_qp().min(rows.div_ceil(2)).max(1);
        self.g.launch(
            self.k["indexer_score_i8_bmax"],
            ((n as u32).div_ceil(64), (rows.div_ceil(2 * qp)) as u32, 1),
            128,
            0,
            &[Arg::P(qc), Arg::P(qu), Arg::P(kc.ptr), Arg::P(ku.ptr), Arg::P(w), Arg::P(score), Arg::P(bmax), Arg::P(nvis), Arg::I(n as i32), Arg::I(rows as i32), Arg::I(nb_max as i32), Arg::I(qp as i32)],
        )
    }

    /// [DS-P22] LUMA_PF_IDX_CLEAN: dense prefill indexer_score_i8 with cand_block=8 keep_mask block skipping for decoder index layers.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn idx_score_i8_mask(&self, qc: u64, qu: u64, src: usize, w: u64, score: u64, nvis: u64, n: usize, rows: usize, keep_mask: u64, nbmax: usize) -> Result<()> {
        let (kc, ku) = self.layers[src].idx_codes.as_ref().unwrap();
        let qp = idx_qp().min(rows.div_ceil(2)).max(1);
        self.g.launch(
            self.k["indexer_score_i8_mask"],
            ((n as u32).div_ceil(64), (rows.div_ceil(2 * qp)) as u32, 1),
            128,
            0,
            &[Arg::P(qc), Arg::P(qu), Arg::P(kc.ptr), Arg::P(ku.ptr), Arg::P(w), Arg::P(score), Arg::P(nvis), Arg::I(n as i32), Arg::I(rows as i32), Arg::P(keep_mask), Arg::I(nbmax as i32), Arg::I(qp as i32)],
        )
    }

    #[allow(dead_code)]
    fn indexer_cpu_topk(&mut self, li: usize, end: usize) -> Result<()> {
        let c = &self.m.cfg;
        let mut score: Vec<f32> = self.g.download(self.score.ptr, end)?;
        // top-k on the CPU for now (the same selection as the reference)
        if li == c.cand_layer {
            let bs = c.cand_block;
            let nb = end.div_ceil(bs);
            let mut bscore: Vec<f32> = (0..nb).map(|b| score[b * bs..((b + 1) * bs).min(end)].iter().cloned().fold(f32::NEG_INFINITY, f32::max)).collect();
            bscore[(end - 1) / bs] = f32::INFINITY;
            let mut order: Vec<usize> = (0..nb).collect();
            order.sort_by(|&a, &b| bscore[b].partial_cmp(&bscore[a]).unwrap());
            let mut keep = vec![false; end];
            for &b in order.iter().take(c.cand_blocks.min(nb)) {
                if bscore[b] > f32::NEG_INFINITY {
                    for i in b * bs..((b + 1) * bs).min(end) {
                        keep[i] = true;
                    }
                }
            }
            self.candidates = keep;
        } else if li > c.cand_layer {
            for (s, v) in score.iter_mut().enumerate() {
                if !self.candidates.get(s).copied().unwrap_or(false) {
                    *v = f32::NEG_INFINITY;
                }
            }
        }
        let k = c.idx_topk.min(end);
        let mut order: Vec<usize> = (0..end).collect();
        order.sort_by(|&a, &b| score[b].partial_cmp(&score[a]).unwrap().then(a.cmp(&b)));
        let mut idx: Vec<usize> = order[..k].to_vec();
        idx.sort();
        let rows: Vec<i32> = idx.iter().map(|&i| if score[i] > f32::NEG_INFINITY { i as i32 } else { -1 }).collect();
        self.g.htod_sync(self.comp_idx.ptr, &rows)?;
        self.topk_k = rows.len();
        Ok(())
    }

    fn moe(&mut self, li: usize) -> Result<()> {
        // router + shared expert on the GPU; routed experts on the CPU (reference matvec for now)
        let m = self.m;
        let c = &m.cfg;
        let d = c.dim;
        let l = &self.layers[li];
        self.gemv(&l.gate_w, self.x.ptr, self.tmp.ptr)?;
        let idx_buf = self.tmp2.ptr; // [k] i32 then [k] f32
        self.route_topk(1, self.tmp.ptr, l.gate_bias.ptr, idx_buf, idx_buf + 64, c.top_k, self.bonus_ptr(li))?;
        // shared expert
        let inter = c.inter;
        let (g_ptr, u_ptr, hm) = (self.tmp.ptr, self.tmp.ptr + (inter * 4) as u64, self.tmp.ptr + (2 * inter * 4) as u64);
        self.shared_gate_up(l, self.x.ptr, g_ptr, u_ptr, 1)?;
        self.g.launch(self.k["swiglu"], ((inter as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(g_ptr), Arg::P(u_ptr), Arg::I(inter as i32), Arg::P(0), Arg::P(hm), Arg::I(inter as i32), Arg::F(c.swiglu_limit)])?;
        self.gemv(&l.sh_down, hm, self.a.ptr)?;
        // routed experts on the CPU
        let sel: Vec<i32> = self.g.download(idx_buf, c.top_k)?;
        if std::env::var_os("LUMA_ROUTES").is_some() && self.pos < 4 {
            eprintln!("gpu p{} l{li} {:?}", self.pos, sel);
        }
        if let Ok(path) = std::env::var("LUMA_LOG_ROUTES") {
            // one line per (position, layer): the picks, for offline expert-overlap / hotness statistics
            use std::io::Write;
            let mut f = std::fs::OpenOptions::new().create(true).append(true).open(path)?;
            writeln!(f, "{} {} {:?}", self.pos, li, sel)?;
        }
        let wts: Vec<f32> = self.g.download(idx_buf + 64, c.top_k)?;
        let x: Vec<f32> = self.g.download(self.x.ptr, d)?;
        let ml = &m.layers[li];
        // split the picks: GPU1 store, GPU0 store, CPU
        let (mut l0, mut l1, mut lc) = (vec![], vec![], vec![]);
        for (j, &e) in sel.iter().enumerate() {
            let e = e as usize;
            if self.exp1.as_ref().is_some_and(|s| s.has(li, e)) {
                l1.push((e, wts[j]));
            } else if self.exp0.as_ref().is_some_and(|s| s.has(li, e)) {
                l0.push((e, wts[j]));
            } else {
                lc.push((e, wts[j]));
            }
        }
        self.n_routed[0] += l0.len();
        self.n_routed[1] += l1.len();
        self.n_routed[2] += lc.len();
        let mut out1 = vec![0f32; d];
        if !l1.is_empty() {
            let (g1, s1) = (self.g1.as_ref().unwrap(), self.exp1.as_ref().unwrap());
            g1.htod(s1.x.ptr, &x)?;
            s1.run(g1, li, &l1, s1.x.ptr, s1.out.ptr)?;
            g1.dtoh(&mut out1, s1.out.ptr)?;
        }
        if !l0.is_empty() {
            self.exp0.as_ref().unwrap().run(&self.g, li, &l0, self.x.ptr, self.out0.ptr)?;
        }
        let mut y = vec![0f32; d];
        let te = std::time::Instant::now();
        if let Some(cm) = self.cpu_moe.as_mut() {
            let ex: Vec<crate::cpu::moe::ExpertW> = lc
                .iter()
                .map(|&(e, _)| {
                    let x = &ml.experts[e];
                    crate::cpu::moe::ExpertW { gu: x.gate.ty, gate: x.gate.bytes(), up: x.up.bytes(), dn: x.down.ty, down: x.down.bytes(), tails: crate::cpu::moe::NO_TAILS }
                })
                .collect();
            let w: Vec<f32> = lc.iter().map(|&(_, w)| w).collect();
            cm.forward(&ex, d, &x, 1, &w, &mut y);
        } else {
            for &(e, wt) in &lc {
                let ex = &ml.experts[e];
                let mut gv = vec![0f32; inter];
                let mut uv = vec![0f32; inter];
                matvec(&ex.gate, &x, &mut gv);
                matvec(&ex.up, &x, &mut uv);
                let lim = c.swiglu_limit;
                let hmid: Vec<f32> = gv.iter().zip(&uv).map(|(&g, &u)| round_bf16(silu(g.min(lim)) * u.clamp(-lim, lim) * wt)).collect();
                let mut o = vec![0f32; d];
                matvec(&ex.down, &hmid, &mut o);
                for i in 0..d {
                    y[i] += o[i];
                }
            }
        }
        self.t_experts += te.elapsed().as_secs_f64();
        if let Some(g1) = self.g1.as_ref() {
            if !l1.is_empty() {
                g1.sync()?;
            }
        }
        // shared + GPU0 experts are on the device; add the host parts, then bf16 like the reference
        let sh: Vec<f32> = self.g.download(self.a.ptr, d)?;
        let o0: Vec<f32> = if l0.is_empty() { vec![0f32; d] } else { self.g.download(self.out0.ptr, d)? };
        let out: Vec<f32> = (0..d).map(|i| round_bf16(y[i] + sh[i] + o0[i] + out1[i])).collect();
        self.g.htod_sync(self.a.ptr, &out)?;
        let _ = dot;
        Ok(())
    }

    fn mark(&mut self, t: &mut std::time::Instant, name: &'static str) -> Result<()> {
        if self.prof.is_some() && !self.prof_host {
            self.g.sync()?;
            let e = t.elapsed().as_secs_f64();
            *self.prof.as_mut().unwrap().entry(name).or_default() += e;
            *t = std::time::Instant::now();
        }
        Ok(())
    }

    pub fn step_opt(&self) -> bool {
        self.step_opt
    }

    /// Whether `LUMA_GPU_TOPK` is enabled (default on; `LUMA_GPU_TOPK=0` disables for A/B).
    pub fn gpu_topk_enabled(&self) -> bool {
        self.gpu_topk
    }

    /// Whether `LUMA_GPU_SAMPLE` is enabled (default on; `LUMA_GPU_SAMPLE=0` disables for A/B).
    pub fn gpu_sample_enabled(&self) -> bool {
        self.gpu_sample
    }

    pub fn step(&mut self, token: u32) -> Result<Vec<f32>> {
        self.step_slice(token).map(|s| s.to_vec())
    }

    /// One decode step extracting the top-128 logits and non-finite flag on GPU (`luma_topk128_stage1/2`),
    /// downloading only 1,028 bytes instead of the full 517 KiB vocabulary and avoiding the host scan.
    /// Bit-exact with `step_slice` + `argmax_and_non_finite` / `Picker::pick` whenever `Picker::can_use_topk(GPU_TOPK_K)`.
    pub fn step_topk(&mut self, token: u32) -> Result<TopKOut> {
        let t_step = std::time::Instant::now();
        self.lend_poll()?;
        let r = self.step_enqueue_mode(token, StepPost::TopK128).and_then(|()| {
            // LUMA_LEND: the next batch of the tail's upload, while the step runs
            self.lend_feed()?;
            self.step_finish_topk_sync(token)
        });
        if let Some(p) = self.prof.as_mut() {
            *p.entry("step total").or_default() += t_step.elapsed().as_secs_f64();
        }
        r
    }

    /// One decode step performing full-vocabulary categorical sampling on GPU (`sample_rows`),
    /// downloading only 8 bytes (`[picked_tok, non_finite]`) instead of the full 517 KiB logits.
    pub fn step_sample_full(&mut self, token: u32, inv_t: f64, u: f64) -> Result<(u32, bool)> {
        let t_step = std::time::Instant::now();
        self.lend_poll()?;
        let r = self.step_enqueue_mode(token, StepPost::SampleFull { inv_t, u }).and_then(|()| {
            // LUMA_LEND: the next batch of the tail's upload, while the step runs
            self.lend_feed()?;
            self.step_finish_sample_full_sync(token)
        });
        if let Some(p) = self.prof.as_mut() {
            *p.entry("step total").or_default() += t_step.elapsed().as_secs_f64();
        }
        r
    }

    /// One decode step extracting the top-128 logits, non-finite flag, and full-vocab `sum_exp` on GPU
    /// (`luma_topk128_stage1/2` + `luma_sum_exp_stage1/2`), downloading only 1,040 bytes.
    pub fn step_topk_sum(&mut self, token: u32, inv_t: f64) -> Result<TopKSumOut> {
        let t_step = std::time::Instant::now();
        self.lend_poll()?;
        let r = self.step_enqueue_mode(token, StepPost::TopK128Sum { inv_t }).and_then(|()| {
            // LUMA_LEND: the next batch of the tail's upload, while the step runs
            self.lend_feed()?;
            self.step_finish_topk_sum_sync(token)
        });
        if let Some(p) = self.prof.as_mut() {
            *p.entry("step total").or_default() += t_step.elapsed().as_secs_f64();
        }
        r
    }

    /// Download the current step's full `logits` buffer (already computed on GPU) into pinned `step_host[..vocab]`
    /// synchronously. Used as the rare fallback when GPU top-K nucleus sampling needs more than `GPU_TOPK_K` tokens.
    pub fn copy_logits_host(&mut self) -> Result<&mut [f32]> {
        let vocab = self.m.cfg.vocab;
        self.g.dtoh(&mut self.step_host.as_mut_slice::<f32>()[..vocab], self.logits.ptr)?;
        self.g.sync()?;
        Ok(&mut self.step_host.as_mut_slice::<f32>()[..vocab])
    }

    /// One decode step returning a mutable slice into pinned `step_host[..vocab]` (no 517 KB copy);
    /// valid until the next `step` / `step_slice` / `step_lanes` call on this slot.
    pub fn step_slice(&mut self, token: u32) -> Result<&mut [f32]> {
        let t_step = std::time::Instant::now();
        self.lend_poll()?;
        let r = self.step_enqueue(token).and_then(|()| {
            // LUMA_LEND: the next batch of the tail's upload, while the step runs
            self.lend_feed()?;
            self.step_finish_sync(token)
        });
        if let Some(p) = self.prof.as_mut() {
            *p.entry("step total").or_default() += t_step.elapsed().as_secs_f64();
        }
        r?;
        Ok(&mut self.step_host.as_mut_slice::<f32>()[..self.m.cfg.vocab])
    }

    /// One decode step on each (slot, token), all enqueued before any is waited for, layer by layer in turn
    /// (a whole step is ~1,600 launches: enqueued slot after slot, the host blocked in the first slot's queue while it
    /// waited for the CPU experts, and the slots ran one after the other). Each slot runs on its own streams, so one
    /// slot's attention overlaps another's wait for the CPU experts. The logits per entry, in order.
    pub fn step_lanes(&mut self, toks: &[(usize, u32)]) -> Result<Vec<Vec<f32>>> {
        let t_enq = std::time::Instant::now();
        // slots whose step_end ran: the others' failed steps move their sequence numbers on (step_failed)
        let mut ended = 0;
        let r = (|| -> Result<()> {
            for &(s, t) in toks {
                self.set_lane(s);
                self.step_begin(t)?;
            }
            let mut st: Vec<(u8, std::time::Instant)> = vec![(0u8, std::time::Instant::now()); toks.len()];
            for li in 0..self.m.cfg.n_layers {
                for (&(s, _), (collapsed, tm)) in toks.iter().zip(st.iter_mut()) {
                    self.set_lane(s);
                    *collapsed = self.step_layer(li, *collapsed, tm)?;
                }
            }
            for (&(s, _), &(collapsed, _)) in toks.iter().zip(&st) {
                self.set_lane(s);
                self.step_end_mode(t_enq, StepPost::FullLogits, collapsed == 2)?;
                ended += 1;
            }
            Ok(())
        })();
        if let Err(e) = r {
            for &(s, _) in &toks[ended..] {
                self.set_lane(s);
                self.step_failed();
            }
            return Err(e);
        }
        toks.iter()
            .map(|&(s, t)| {
                self.set_lane(s);
                self.step_finish(t)
            })
            .collect()
    }

    /// The second half of `step`: wait for this slot's enqueued step; its logits, left in pinned memory by
    /// DMA, copied out here.
    fn step_finish(&mut self, token: u32) -> Result<Vec<f32>> {
        self.step_finish_sync(token)?;
        Ok(self.step_host.as_slice::<f32>()[..self.m.cfg.vocab].to_vec())
    }

    /// Wait for this slot's enqueued step, run Engram speculation / NaN check on `step_host[..vocab]`,
    /// and collect `evprof` timings.
    fn step_finish_sync(&mut self, token: u32) -> Result<()> {
        self.g.sync()?;
        let vocab = self.m.cfg.vocab;
        {
            let l = &self.step_host.as_slice::<f32>()[..vocab];
            if self.step_opt {
                if self.eng_io.is_some() || !self.warned_nan {
                    let (am, nf) = argmax_and_non_finite(l);
                    if let Some(io) = &self.eng_io {
                        let c = &self.m.cfg;
                        let h = &self.engram_hist;
                        let tail_src = &h[h.len().saturating_sub(c.engram_ngram - 1)..];
                        let next_tok = c.engram_token_map[am as usize] as i64;
                        if tail_src.len() < 8 {
                            let mut buf = [0i64; 8];
                            buf[..tail_src.len()].copy_from_slice(tail_src);
                            buf[tail_src.len()] = next_tok;
                            io.speculate(&buf[..tail_src.len() + 1]);
                        } else {
                            let mut tail = tail_src.to_vec();
                            tail.push(next_tok);
                            io.speculate(&tail);
                        }
                    }
                    if !self.warned_nan && nf {
                        self.warned_nan = true;
                        eprintln!("warning: non-finite logits at position {} (token {token}); the routers fall back to valid experts", self.pos);
                    }
                }
            } else {
                // the likeliest next token's first-engram-layer rows read while the caller samples: when that token
                // follows (always under greedy decoding), the next step decodes them without reading them again
                // (LUMA_ENGRAM_SPECUSE=0: re-reads them, mostly from the page cache).
                if let Some(io) = &self.eng_io {
                    let c = &self.m.cfg;
                    let h = &self.engram_hist;
                    let mut tail = h[h.len().saturating_sub(c.engram_ngram - 1)..].to_vec();
                    tail.push(c.engram_token_map[crate::server::sample::argmax(l) as usize] as i64);
                    io.speculate(&tail);
                }
                if !self.warned_nan && has_non_finite(l) {
                    self.warned_nan = true;
                    eprintln!("warning: non-finite logits at position {} (token {token}); the routers fall back to valid experts", self.pos);
                }
            }
        }
        self.ev_collect()
    }

    fn engram_speculate_tok(&self, tok: u32) {
        if let Some(io) = &self.eng_io {
            let c = &self.m.cfg;
            let Some(&mapped) = c.engram_token_map.get(tok as usize) else { return };
            let h = &self.engram_hist;
            let tail_src = &h[h.len().saturating_sub(c.engram_ngram - 1)..];
            let next_tok = mapped as i64;
            if tail_src.len() < 8 {
                let mut buf = [0i64; 8];
                buf[..tail_src.len()].copy_from_slice(tail_src);
                buf[tail_src.len()] = next_tok;
                io.speculate(&buf[..tail_src.len() + 1]);
            } else {
                let mut tail = tail_src.to_vec();
                tail.push(next_tok);
                io.speculate(&tail);
            }
        }
    }

    /// Wait for this slot's enqueued top-K step, trigger Engram speculation from GPU argmax, report
    /// any non-finite logit, collect `evprof` timings, and return the sorted top-128 `(vals, ids)`.
    fn step_finish_topk_sync(&mut self, token: u32) -> Result<TopKOut> {
        self.g.sync()?;
        let out = TopKOut::unpack(self.topk_host.as_slice());
        self.engram_speculate_tok(out.argmax());
        if !self.warned_nan && out.non_finite {
            self.warned_nan = true;
            eprintln!("warning: non-finite logits at position {} (token {token}); the routers fall back to valid experts", self.pos);
        }
        self.ev_collect()?;
        Ok(out)
    }

    /// Wait for this slot's enqueued GPU full-categorical sampling step, trigger Engram speculation on the
    /// sampled token, report any non-finite logit, collect `evprof` timings, and return `(tok, non_finite)`.
    fn step_finish_sample_full_sync(&mut self, token: u32) -> Result<(u32, bool)> {
        self.g.sync()?;
        let (tok, non_finite) = {
            let raw = &self.topk_host.as_slice::<i32>()[..2];
            (raw[0] as u32, raw[1] != 0)
        };
        self.engram_speculate_tok(tok);
        if !self.warned_nan && non_finite {
            self.warned_nan = true;
            eprintln!("warning: non-finite logits at position {} (token {token}); the routers fall back to valid experts", self.pos);
        }
        self.ev_collect()?;
        Ok((tok, non_finite))
    }

    /// Wait for this slot's enqueued top-K + full-vocab exp-sum step, trigger Engram speculation from GPU argmax,
    /// report any non-finite logit, collect `evprof` timings, and return `TopKSumOut`.
    fn step_finish_topk_sum_sync(&mut self, token: u32) -> Result<TopKSumOut> {
        self.g.sync()?;
        let out = TopKSumOut::unpack(self.topk_host.as_slice());
        self.engram_speculate_tok(out.argmax());
        if !self.warned_nan && out.non_finite {
            self.warned_nan = true;
            eprintln!("warning: non-finite logits at position {} (token {token}); the routers fall back to valid experts", self.pos);
        }
        self.ev_collect()?;
        Ok(out)
    }

    /// The first half of `step`: the whole step enqueued on this slot's streams, the logits' download last.
    fn step_enqueue(&mut self, token: u32) -> Result<()> {
        self.step_enqueue_mode(token, StepPost::FullLogits)
    }

    fn step_enqueue_mode(&mut self, token: u32, post: StepPost) -> Result<()> {
        let t_enq = std::time::Instant::now();
        let r = (|| -> Result<()> {
            self.step_begin(token)?;
            if let Some(n) = self.ds.as_mut() {
                n.room(&self.g, self.pos, 1)?;
            }
            let (mut collapsed, mut tm) = (0u8, std::time::Instant::now());
            for li in 0..self.m.cfg.n_layers {
                self.ds_feature(li, self.h.ptr, 1)?;
                collapsed = self.step_layer(li, collapsed, &mut tm)?;
            }
            self.step_end_mode(t_enq, post, collapsed == 2)?;
            if let Some(n) = self.ds.as_mut() {
                n.read(1);
            }
            Ok(())
        })();
        if r.is_err() {
            self.step_failed();
        }
        r
    }

    /// LUMA_DSPARK: what the draft model reads of `t` tokens where layer `li` is one it watches: h [t][4][dim], the layer's input
    fn ds_feature(&self, li: usize, h: u64, t: usize) -> Result<()> {
        let Some(n) = self.ds.as_ref() else { return Ok(()) };
        n.layers.iter().position(|&l| l == li).map_or(Ok(()), |i| n.feature(&self.g, h, false, i, t, n.dst()))
    }

    /// LUMA_DSPARK: what the draft model takes from the `t` tokens, beside the last layer's wait for the CPU (`Dspark::ahead`)
    fn ds_ahead(&mut self, t: usize) -> Result<()> {
        let (Some(n), Some((ev, s))) = (self.ds.as_mut(), self.l2pf_ld.as_ref()) else { return Ok(()) };
        self.g.record(*ev, false)?;
        self.g.wait_bg(*ev, s)?;
        n.ahead(&self.g, s, t)
    }

    pub fn has_dspark(&self) -> bool {
        self.ds.is_some()
    }

    /// LUMA_DSPARK: the conversation whose words the draft model should know (`Dspark::words`)
    pub fn draft_words(&mut self, text: &[u32]) -> Result<()> {
        self.g.bind();
        self.ds.as_mut().map_or(Ok(()), |n| n.words(&self.g, text))
    }

    /// LUMA_DSPARK: guesses at the tokens after `next`, the one picked last (`Dspark::draft`)
    pub fn guess(&mut self, next: u32) -> Result<Option<[dspark::Guess; dspark::GUESSES]>> {
        let (m, pos) = (self.m, self.pos);
        self.g.bind();
        self.ds.as_mut().map_or(Ok(None), |n| n.draft(&self.g, pos, next, |x| m.embed.dequant(next as usize, x)))
    }

    /// A step that failed before its step_end: the CPU worker counts every route the step published (its own
    /// sequence, handoff.rs), so the next step's would pass the CPU's flag waits on stale outputs. Its numbers start a
    /// whole step on instead: the worker serves the next route until its count reaches the route's
    /// number, the last time as the right layer. The caller drops the slot's state (n_comp, engram_hist moved on too).
    fn step_failed(&mut self) {
        self.seq_base += self.m.cfg.n_layers as u32;
        self.tokp_ready_pos = usize::MAX;
    }

    /// `step_enqueue` before the layers: the token's Engram request, per-token constants and h rows.
    fn step_begin(&mut self, token: u32) -> Result<()> {
        let m = self.m;
        let c = &m.cfg;
        let d = c.dim;
        self.g.bind();
        if self.pos + 1 > self.max_ctx {
            bail!("context full");
        }
        self.ensure_kv(self.pos + 1)?;
        self.engram_hist.push(c.engram_token_map[token as usize] as i64);
        // Engram rows read while layer 0 (no engram) is enqueued and runs; each engram layer waits only for its own rows
        // (disjoint ranges of eng_host). Requested first thing in the step, with only the history's last
        // engram_ngram ids, from the persistent reader (engram_io.rs; was a thread per engram layer, each spawning 8)
        if let Some(r) = self.eng_io.as_mut() {
            r.request(&self.engram_hist[self.engram_hist.len().saturating_sub(c.engram_ngram)..]);
        }
        let pre_uploaded = self.step_opt && self.tokp_ready_pos == self.pos;
        self.tokp_ready_pos = usize::MAX;
        if !pre_uploaded {
            let t = self.pos;
            let w = c.window;
            let off = if self.step_opt && w + 2 <= 256 { (t & 1) * 256 } else { 0 };
            let hp = &mut self.tokp_host.as_mut_slice::<i32>()[off..off + w + 2];
            let oldest = t % w + 1;
            for (j, i) in (oldest..w).chain(0..oldest).enumerate() {
                hp[j] = if i > t { -1 } else { i as i32 };
            }
            hp[w] = ((t + 1) / 1) as i32;
            hp[w + 1] = ((t + 1) / 2) as i32;
            self.g.htod(self.tokp.ptr, hp)?;
        }
        // the token's h rows and layer 0's pre mix (one-hot; kept in mix_f[0..4] as the "previous ffn pre")
        // staged in pinned memory and copied in stream order (were two synchronous copies from pageable memory)
        let (v, hd) = (c.vocab, c.hc * d);
        let (h, pre) = self.step_host.as_mut_slice::<f32>()[v..v + hd + 24].split_at_mut(hd);
        m.embed.dequant(token as usize, &mut h[..d]);
        for k in 1..c.hc {
            h.copy_within(..d, k * d);
        }
        self.g.htod(self.h.ptr, h)?;
        if !pre_uploaded {
            pre.fill(0.0);
            pre[0] = 1.0;
            self.g.htod(self.mix_f.ptr, pre)?;
        }
        self.l0_predict()
    }

    /// LUMA_L0_PRED=1: layer 0's routing predicted from the token's embedding (h's first row, uploaded just
    /// before): copied on the main stream, then on its own stream layer 0's ffn_norm, router and top lookahead_k(),
    /// published at handoff::PRED with the previous step's last layer's sequence number (seq_base), so the CPU worker,
    /// waiting after that layer's forward, prefetches layer 0's predicted CPU experts during its attention as it does
    /// for every other layer (whose predictions come from the layer before). Loads only: the same outputs. The main
    /// stream waits for it before layer 0 publishes layer 1's prediction into the same slot (moe_fast).
    fn l0_predict(&mut self) -> Result<()> {
        let c = &self.m.cfg;
        let d = c.dim;
        let Some((buf, ev, done, s)) = self.l0p.as_ref() else { return Ok(()) };
        if !self.lookahead || self.worker.is_none() || self.seq_base == 0 {
            return Ok(());
        }
        let (xr, ev, done) = (buf.ptr, *ev, *done);
        let logits = xr + (4 * d) as u64;
        let pidx = logits + (4 * c.n_experts.next_multiple_of(64)) as u64;
        // (the last prediction has read the scratch: a step ago)
        self.g.wait(done, false)?;
        self.g.dtod(xr, self.h.ptr, 4 * d)?;
        self.g.record(ev, false)?;
        self.g.wait_bg(ev, s)?;
        let seq = self.seq_base;
        let k = crate::handoff::lookahead_k();
        let d0 = self.xch_dev.0;
        self.g.set_bg(Some(s));
        let r = (|| {
            let ln = &self.layers[0];
            self.rmsnorm(xr, &ln.ffn_norm, xr, d, true)?;
            self.gemv_t(&ln.gate_w, xr, logits, 1)?;
            self.route_topk(1, logits, ln.gate_bias.ptr, pidx, pidx + 256, k, self.bonus_ptr(0))?;
            self.g.launch(self.k["publish_pred"], (1, 1, 1), 32, 0, &[Arg::P(pidx), Arg::I(k as i32), Arg::P(d0), Arg::I(seq as i32)])?;
            self.g.record_bg(done, s)
        })();
        self.g.set_bg(None);
        r
    }

    /// The previous sublayer's hc_post and this one's hc_pre in one launch (hc_post_pre_mb).
    fn hc_post_pre(&self, mix: u64) -> Result<()> {
        let d = self.m.cfg.dim;
        self.g.launch(self.k["hc_post_pre_mb"], ((d as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(self.h.ptr), Arg::P(self.a.ptr), Arg::P(mix), Arg::P(self.x.ptr), Arg::I(d as i32)])
    }

    /// Layer `li` of the step `step_begin` started. `collapsed`: x already holds this layer's input (the
    /// previous layer's hc_post and this one's hc_pre in one launch, wherever no Engram update of h sits between
    /// them); returns the next layer's. `tm`: LUMA_PROF's section clock.
    fn step_layer(&mut self, li: usize, collapsed: u8, tm: &mut std::time::Instant) -> Result<u8> {
        let m = self.m;
        let c = &m.cfg;
        let d = c.dim;
        self.ev(li, 0)?;
        if let Some(eidx) = c.engram_layers.iter().position(|&x| x == li) {
            if let Some(r) = &self.eng_io {
                let tpe = std::time::Instant::now();
                r.wait(eidx)?;
                if let Some(p) = self.prof.as_mut() {
                    *p.entry(["host: engram rows wait, 1st engram layer", "host: engram rows wait, later engram layers"][eidx.min(1)]).or_default() += tpe.elapsed().as_secs_f64();
                }
            }
            self.engram(li, eidx)?;
            self.mark(tm, "engram")?;
        }
        self.ev(li, 8)?;
        // attention half (its hc mixes on the aux stream, attention()); input collapsed with the previous FFN's pre
        if collapsed == 0 {
            self.g.launch(self.k["hc_pre_mb"], ((d as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(self.h.ptr), Arg::P(self.mix_f.ptr), Arg::I(0), Arg::P(self.x.ptr), Arg::I(d as i32)])?;
        }
        if collapsed < 2 {
            self.rmsnorm(self.x.ptr, &self.layers[li].attn_norm, self.x.ptr, d, true)?;
        }
        self.mark(tm, "hc+norm")?;
        self.ev(li, 9)?;
        let th = std::time::Instant::now();
        self.attention(li)?;
        self.ev(li, 10)?;
        self.hmark(th, if li < 20 { "host: attention enc" } else { "host: attention dec" });
        self.mark(tm, "attention")?;
        // ffn half (attention() joined its hc mixes)
        let mut x_published = false;
        if self.fuse_tail && c.hc == 4 && d <= 8192 {
            let v_ptr = self.ablate.get(li).and_then(|s| s[ABL_ATTN].as_ref()).filter(|_| self.ablate_on).map_or(0u64, |b| b.ptr);
            let pub_x = self.worker.is_some() && !self.skip_experts && !self.defer && self.router_par;
            let hx_ptr = if pub_x { self.xch_dev.0 + crate::handoff::X as u64 } else { 0u64 };
            let cl = self.tail_cl();
            self.g.launch_cluster(
                self.k[if cl { "ablate_tail_cl" } else { "ablate_post_pre_norm" }],
                (if cl { 8 } else { 1 }, 1, 1),
                if cl { 128 } else { 1024 },
                0,
                &[
                    Arg::P(self.h.ptr),
                    Arg::P(self.a.ptr),
                    Arg::P(v_ptr),
                    Arg::P(self.mix_a.ptr),
                    Arg::P(self.layers[li].ffn_norm.ptr),
                    Arg::P(self.x.ptr),
                    Arg::P(hx_ptr),
                    Arg::I(d as i32),
                    Arg::F(c.eps),
                ],
                if cl { 8 } else { 1 },
            )?;
            x_published = pub_x;
            self.aux_fork()?;
            self.hc_mixes(true, li)?;
        } else {
            self.ablate_rows(li, ABL_ATTN, self.a.ptr, 1, d, false, false)?;
            self.hc_post_pre(self.mix_a.ptr)?;
            self.aux_fork()?;
            self.hc_mixes(true, li)?;
            self.rmsnorm(self.x.ptr, &self.layers[li].ffn_norm, self.x.ptr, d, true)?;
        }
        self.mark(tm, "hc+norm")?;
        let collapsed = li + 1 == c.n_layers || !c.engram_layers.contains(&(li + 1));
        let has_ffn_abl = self.ablate_on && self.ablate.get(li).and_then(|s| s[ABL_FFN].as_ref()).is_some();
        let fuse_hc = self.fuse_tail && c.hc == 4 && self.worker.is_some() && !self.skip_experts && !has_ffn_abl;
        // LUMA_G1_SPLIT (default on; 0 off): with the fused combines, a dual-K GPU1 layer's two type pairs run on GPU1's
        // two streams at once instead of one after the other (skipped when GPU1 fuses both pairs in one pass via LUMA_DUAL_K_FUSE)
        static G1_SPLIT: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| !std::env::var("LUMA_G1_SPLIT").is_ok_and(|v| v == "0"));
        self.g1_split_layer = *G1_SPLIT && fuse_hc && !self.defer && self.exp1.as_ref().is_some_and(|s| s.is_dual(li) && !s.can_dual_fuse(li, c.top_k));
        // GPU1's layer enqueued here, not all 40 before layer 0's first launch (that cost GPU0 ~0.4 ms
        // per token of idle start); the host stays far ahead of both GPUs
        if self.worker.is_some() && !self.skip_experts {
            self.enqueue_gpu1_layer(li, 1)?;
            self.g.bind();
        }
        static COMBINE_NORM: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| !std::env::var("LUMA_COMBINE_NORM").is_ok_and(|v| v == "0"));
        let do_combine_norm = *COMBINE_NORM && fuse_hc && collapsed && d <= 8192 && !self.defer && self.la2.is_none();
        let norm_arg = do_combine_norm.then(|| {
            if li + 1 < c.n_layers { (self.layers[li + 1].attn_norm.ptr, true) } else { (self.out_norm.ptr, false) }
        });
        let th = std::time::Instant::now();
        let r = if self.worker.is_some() { self.moe_fast(li, x_published, fuse_hc.then_some(collapsed), norm_arg) } else { self.moe(li) };
        self.g1_split_layer = false;
        r?;
        if self.worker.is_none() || self.skip_experts {
            // (else moe_fast joined the FFN half's hc mixes behind its expert waits)
            self.hc_join()?;
        }
        self.hmark(th, if li < 20 { "host: moe enc" } else { "host: moe dec" });
        self.mark(tm, "moe")?;
        if !fuse_hc {
            // (combine_experts rounded a to bf16; so does the ablation)
            self.ablate_rows(li, ABL_FFN, self.a.ptr, 1, d, true, false)?;
            if collapsed {
                self.hc_post_pre(self.mix_f.ptr)?;
            } else {
                self.g.launch(self.k["hc_post_mb"], ((d as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(self.h.ptr), Arg::P(self.a.ptr), Arg::P(self.mix_f.ptr), Arg::I(d as i32)])?;
            }
        }
        if collapsed {
            // LUMA_LOOKAHEAD2: the next layer's router on its (collapsed) input, beside its attention
            if self.la2.is_some() && self.lookahead && li + 1 < c.n_layers && self.worker.is_some() {
                self.lookahead2(li)?;
            }
        }
        if std::env::var_os("LUMA_DUMP").is_some() && self.pos < 4 {
            let h: Vec<f32> = self.g.download(self.h.ptr, c.hc * d)?;
            crate::model::dump("gpu", self.pos, li, &h);
        }
        Ok(if do_combine_norm { 2 } else if collapsed { 1 } else { 0 })
    }

    /// LUMA_LOOKAHEAD2 after layer `li`: x (layer li + 1's collapsed input) copied on the main stream, then
    /// on la2's own stream its ffn_norm, layer li + 1's router and top lookahead_k(), published at handoff::PRED2 with
    /// layer li's sequence number. Nothing on the main stream reads it.
    fn lookahead2(&mut self, li: usize) -> Result<()> {
        let c = &self.m.cfg;
        let d = c.dim;
        let Some((buf, ev, done, s)) = self.la2.as_ref() else { return Ok(()) };
        let (xr, ev, done) = (buf.ptr, *ev, *done);
        let logits = xr + (4 * d) as u64;
        let pidx = logits + (4 * c.n_experts.next_multiple_of(64)) as u64;
        // (the last prediction has read the scratch: long done, a layer ago)
        self.g.wait(done, false)?;
        self.g.dtod(xr, self.x.ptr, 4 * d)?;
        self.g.record(ev, false)?;
        self.g.wait_bg(ev, s)?;
        let seq = self.seq_base + li as u32 + 1;
        let k = crate::handoff::lookahead_k();
        let d0 = self.xch_dev.0 + (crate::handoff::PRED2 - crate::handoff::PRED) as u64;
        self.g.set_bg(Some(s));
        let r = (|| {
            let ln = &self.layers[li + 1];
            self.rmsnorm(xr, &ln.ffn_norm, xr, d, true)?;
            self.gemv_t(&ln.gate_w, xr, logits, 1)?;
            self.route_topk(1, logits, ln.gate_bias.ptr, pidx, pidx + 256, k, self.bonus_ptr(li + 1))?;
            self.g.launch(self.k["publish_pred"], (1, 1, 1), 32, 0, &[Arg::P(pidx), Arg::I(k as i32), Arg::P(d0), Arg::I(seq as i32)])?;
            self.g.record_bg(done, s)
        })();
        self.g.set_bg(None);
        r
    }

    /// One row's sorted top 128 and non-finite flag, optionally followed by the exp-sum for
    /// nucleus sampling. The caller downloads the result before the next row reuses `tmp`.
    fn post_topk(&self, logits: u64, inv_t: Option<f64>) -> Result<(u64, usize)> {
        const BLOCKS: usize = 32;
        let v = self.m.cfg.vocab;
        let blocks = v.div_ceil(256).clamp(1, BLOCKS) as u32;
        let vals = self.tmp.ptr;
        let ids = vals + (BLOCKS * GPU_TOPK_K * 4) as u64;
        let nf = ids + (BLOCKS * GPU_TOPK_K * 4) as u64;
        let out = nf + (BLOCKS * 4) as u64;
        let out_ids = out + (GPU_TOPK_K * 4) as u64;
        let out_nf = out_ids + (GPU_TOPK_K * 4) as u64;
        self.g.launch(
            self.k["luma_topk128_stage1"], (blocks, 1, 1), 256, 0,
            &[Arg::P(logits), Arg::I(v as i32), Arg::P(vals), Arg::P(ids), Arg::P(nf)],
        )?;
        self.g.launch(
            self.k["luma_topk128_stage2"], (1, 1, 1), 256, 0,
            &[Arg::P(vals), Arg::P(ids), Arg::P(nf), Arg::I(blocks as i32), Arg::P(out), Arg::P(out_ids), Arg::P(out_nf)],
        )?;
        let Some(inv_t) = inv_t else { return Ok((out, 2 * GPU_TOPK_K + 1)) };
        let sum_blocks = v.div_ceil(2048).clamp(1, 256) as u32;
        let sum = out_nf + 8;
        let partial = sum + 8;
        self.g.launch(
            self.k["luma_sum_exp_stage1"], (sum_blocks, 1, 1), 256, 0,
            &[Arg::P(logits), Arg::I(v as i32), Arg::P(out), Arg::D(inv_t), Arg::P(partial)],
        )?;
        self.g.launch(
            self.k["luma_sum_exp_stage2"], (1, 1, 1), 256, 0,
            &[Arg::P(partial), Arg::I(sum_blocks as i32), Arg::P(sum)],
        )?;
        Ok((out, 2 * GPU_TOPK_K + 4))
    }

    /// `step_enqueue` after the layers: the output head, the logits' download.
    fn step_end_mode(&mut self, t_enq: std::time::Instant, post: StepPost, normed: bool) -> Result<()> {
        let c = &self.m.cfg;
        let d = c.dim;
        // the last layer's hc_post_pre_mb collapsed the streams into x
        if !normed {
            self.rmsnorm(self.x.ptr, &self.out_norm, self.x.ptr, d, false)?;
        }
        self.gemv(&self.head, self.x.ptr, self.logits.ptr)?;
        if let Some(p) = self.prof.as_mut() {
            *p.entry("host: enqueue (no-prof only)").or_default() += t_enq.elapsed().as_secs_f64();
        }
        match post {
            StepPost::FullLogits => {
                // by DMA into pinned memory (step_finish copies them out); was a synchronous copy to pageable memory
                self.g.dtoh(&mut self.step_host.as_mut_slice::<f32>()[..c.vocab], self.logits.ptr)?;
            }
            StepPost::TopK128 | StepPost::TopK128Sum { .. } => {
                let inv_t = if let StepPost::TopK128Sum { inv_t } = post { Some(inv_t) } else { None };
                let (ptr, words) = self.post_topk(self.logits.ptr, inv_t)?;
                self.g.dtoh(&mut self.topk_host.as_mut_slice::<u32>()[..words], ptr)?;
            }
            StepPost::SampleFull { inv_t, u } => self.post_sample_full(self.logits.ptr, inv_t, &[u])?,
        }
        let c = &self.m.cfg;
        // the counters last: a step_end that fails leaves them for step_failed
        self.pos += 1;
        self.seq_base += c.n_layers as u32;
        // LUMA_STEP_OPT: pre-upload next step's tokp (double-buffered in tokp_host) and constant layer-0 mix_f
        // while this step runs on the GPU (both buffers are idle after the last layer).
        let w = c.window;
        if self.step_opt && self.pos < self.max_ctx && w + 2 <= 256 {
            let t = self.pos;
            let off = (t & 1) * 256;
            let hp = &mut self.tokp_host.as_mut_slice::<i32>()[off..off + w + 2];
            let oldest = t % w + 1;
            for (j, i) in (oldest..w).chain(0..oldest).enumerate() {
                hp[j] = if i > t { -1 } else { i as i32 };
            }
            hp[w] = ((t + 1) / 1) as i32;
            hp[w + 1] = ((t + 1) / 2) as i32;
            self.g.htod(self.tokp.ptr, hp)?;
            let pre_off = c.vocab + c.hc * d;
            self.g.htod(self.mix_f.ptr, &self.step_host.as_slice::<f32>()[pre_off..pre_off + 24])?;
            self.tokp_ready_pos = t;
        }
        Ok(())
    }

    /// LUMA_GPU_SAMPLE: full-vocab categorical sampling of the `us.len()` rows at `logits`, each row's `[tok, nf]` (8 B D2H)
    /// into its pair of topk_host; scratch: the idle `self.tmp` (1 MiB)
    fn post_sample_full(&mut self, logits: u64, inv_t: f64, us: &[f64]) -> Result<()> {
        let res = sample_rows(&self.g, |n| self.k[n], logits, self.m.cfg.vocab, inv_t, us, self.tmp.ptr)?;
        self.g.dtoh(&mut self.topk_host.as_mut_slice::<i32>()[..2 * us.len()], res)
    }
}

/// `sample_rows`' scratch: per row the vocabulary's blocks [256] (sums f64, then maxima, their ids, non-finite marks and last ids
/// with a weight), one block's weights [2048] f64; then per row maximum, its id, non-finite mark, the draw's block (24 bytes), result
const SF: (usize, usize, usize) = (256, 2048, pass::PASS_T);

/// Draws a token from each of `us.len()` (<= PASS_T) rows of logits [vocab] at once, the weights exp(logit * inv_t), row r with
/// us[r] in [0, 1): the device address of [rows][token, any logit not finite] i32
fn sample_rows(g: &Gpu, k: impl Fn(&'static str) -> Kernel, logits: u64, vocab: usize, inv_t: f64, us: &[f64], scratch: u64) -> Result<u64> {
    let (blks, chunk, t) = SF;
    let (rows, n) = (us.len() as u32, vocab.div_ceil(chunk).max(1));
    anyhow::ensure!((1..=t).contains(&us.len()) && n <= blks, "sampling {} rows of {vocab} logits", us.len());
    let (l, v, nb) = (Arg::P(logits), Arg::I(vocab as i32), Arg::I(n as i32));
    let sum = scratch;
    let max = sum + (t * blks * 8) as u64;
    let [id, nf, last, wts] = [1, 2, 3, 4].map(|i| Arg::P(max + (i * t * blks * 4) as u64));
    let out = max + (4 * t * blks * 4 + t * chunk * 8) as u64;
    let [mx, mid, mnf, pick] = [0, 1, 2, 4].map(|i| Arg::P(out + (i * t * 4) as u64));
    let res = out + (4 * t * 4 + t * 24) as u64;
    let u = |r: usize| Arg::D(us.get(r).copied().unwrap_or(0.0));
    let (sum, max) = (Arg::P(sum), Arg::P(max));
    g.launch(k("luma_sample_full_stage1"), (n as u32, rows, 1), 256, 0, &[l, v, max, id, nf])?;
    g.launch(k("luma_sample_full_stage2"), (n as u32, rows, 1), 256, 0, &[l, v, max, id, nf, nb, Arg::D(inv_t), sum, last, mx, mid, mnf])?;
    g.launch(k("luma_sample_full_stage3"), (vocab.div_ceil(n).div_ceil(256) as u32, rows, 1), 256, 0, &[l, v, sum, mx, nb, Arg::D(inv_t), u(0), u(1), u(2), u(3), wts, pick])?;
    g.launch(k("luma_sample_full_stage4"), (rows, 1, 1), 256, 0, &[l, v, sum, last, mx, mid, mnf, nb, Arg::D(inv_t), u(0), u(1), u(2), u(3), wts, pick, Arg::P(res)])?;
    Ok(res)
}

/// any NaN or infinity, checked in 1024-value chunks whose OR-reduction the compiler vectorizes (`any`
/// over the whole slice stayed a scalar early-exit loop)
fn has_non_finite(v: &[f32]) -> bool {
    v.chunks(1024).any(|c| c.iter().fold(false, |a, x| a | !x.is_finite()))
}

/// Single-pass 16-lane scan computing both `(argmax(v), has_non_finite(v))` with identical tie-breaking
/// (first strictly larger non-NaN value; 0 if all NaN / -inf / empty; ±0 compare equal).
fn argmax_and_non_finite(v: &[f32]) -> (u32, bool) {
    let mut m = [f32::NEG_INFINITY; 16];
    let mut idx = [0u32; 16];
    let mut nf = [0u32; 16];
    let mut base = 0u32;
    let mut it = v.chunks_exact(16);
    for c in &mut it {
        for j in 0..16 {
            let x = c[j];
            if x > m[j] {
                m[j] = x;
                idx[j] = base + j as u32;
            }
            nf[j] |= ((x.to_bits() & 0x7f80_0000) == 0x7f80_0000) as u32;
        }
        base += 16;
    }
    let mut any_nf = nf.iter().fold(0u32, |a, &b| a | b) != 0;
    let mut mx = f32::NEG_INFINITY;
    for j in 0..16 {
        if m[j] > mx {
            mx = m[j];
        }
    }
    let rem = it.remainder();
    for &x in rem {
        if x > mx {
            mx = x;
        }
        any_nf |= !x.is_finite();
    }
    if !(mx > f32::NEG_INFINITY) {
        return (0, any_nf);
    }
    let mut best = u32::MAX;
    for j in 0..16 {
        if m[j] == mx && idx[j] < best {
            best = idx[j];
        }
    }
    if best == u32::MAX {
        for (k, &x) in rem.iter().enumerate() {
            if x == mx {
                best = base + k as u32;
                break;
            }
        }
    }
    (best, any_nf)
}

/// byte offset of the decode hc dots' partials in tmp2 (past the router's and the lookahead's picks)
const HC_PART_OFF: u64 = 65536;

/// most 32-row tiles of the small-T attention (window 128 + top-512 = 20)
const ATTN_SPLITS: usize = 32;

/// bytes per packed comp_cache row: hd / 2 E2M1 code bytes, hd / 16 E4M3 scale bytes (288 for hd 512)
pub(crate) const fn comp_row_bytes(hd: usize) -> usize {
    hd / 2 + hd / 16
}

/// timed events per decode layer on GPU0 (LUMA_EVPROF)
const EV_N: usize = 16;

/// Byte offset in a lane's `keep` (candidate-block bytes, max_ctx / bs + 64 of them) of the kept blocks'
/// list (i32 [cand_blocks]) and then its count and length (two i32), written by keep_compact at cand_layer.
fn cand_list_off(max_ctx: usize, bs: usize) -> usize {
    (max_ctx / bs + 64).next_multiple_of(256)
}

/// LUMA_IDX_CAND (default on; 0 off): decode's index layers past cand_layer score only the keys of the
/// candidate blocks cand_layer kept (2,048 blocks of 8) instead of every key and masking all but those: at 1M context
/// 4 layers x 1.05M keys x 144 B (~600 MB/token) of reads become 4 x 16K keys. Each key's score is the same
/// arithmetic, the compact row lists the kept keys in position order (ties keep going to the lower position), and the
/// selected entries map back to their positions, so the top-k positions are the same. vLLM's DeepSeek-V4.1 indexer
/// (candidate_logits_top_k) does the same.
fn idx_cand() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| !std::env::var("LUMA_IDX_CAND").is_ok_and(|v| v == "0"));
    *ON
}

/// LUMA_IDX_QP (default 8): query pairs per indexer_score_i8 block, which score them one after the other
/// against the 64 keys it staged: prefill's index layers read each key once per 2 qp query rows instead of once per 2
/// (at 600K context the indexer took 56.5 s of a 296 s prefill, most of it re-reading keys from DRAM). The same
/// arithmetic per score; 1 is the old launch.
fn idx_qp() -> usize {
    static N: std::sync::LazyLock<usize> = std::sync::LazyLock::new(|| std::env::var("LUMA_IDX_QP").ok().and_then(|v| v.parse().ok()).unwrap_or(8).clamp(1, 64));
    *N
}

/// LUMA_IDX_CAND=check: each candidate-only selection also done the dense way and compared (stderr);
/// the dense one is used
fn idx_cand_check() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| std::env::var("LUMA_IDX_CAND").is_ok_and(|v| v == "check"));
    *ON
}

/// LUMA_IDX_QFIRST (default on; 0 off): on decode's index layers the indexer's query chain (idx_q_b, rope,
/// fake_fp4, MXFP4 codes: it reads only qr) runs on the main stream right after qr, before q_b, instead of on the
/// aux stream behind the KV row, the compressor, the index keys and idx_proj, whose scoring then waits for the codes
/// (ev_iq) rather than for qr. The same launches on the same buffers; only their stream and order change.
fn idx_qfirst() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| !std::env::var("LUMA_IDX_QFIRST").is_ok_and(|v| v == "0"));
    *ON
}

/// LUMA_L2PF: which of the next layer's attention weights `l2_prefetch_attn` pulls into L2 during the CPU
/// wait: `all` (default; the whole layer, ~97 MB), `qakv` (q_a and kv only, the two latency-bound GEMVs that run first,
/// ~7.5 MB), `off`. The values read are the same either way.
#[derive(Clone, Copy, PartialEq)]
enum L2pf {
    All,
    QaKv,
    Off,
}

fn l2pf_mode() -> L2pf {
    static M: std::sync::LazyLock<L2pf> = std::sync::LazyLock::new(|| match std::env::var("LUMA_L2PF").as_deref() {
        Ok("off") => L2pf::Off,
        Ok("qakv") => L2pf::QaKv,
        _ => L2pf::All,
    });
    *M
}

/// The matrices `l2_prefetch_attn` pulls into L2 for layer `l`, in the order its decode step reads them
/// (l2pf_mode's set)
fn l2pf_mats(l: &DLayer) -> [Option<&DMat>; 10] {
    match l2pf_mode() {
        L2pf::QaKv => [Some(&l.q_a), Some(&l.kv), None, None, None, None, None, None, None, None],
        _ => [Some(&l.q_a), Some(&l.q_b), Some(&l.kv), l.comp_kv.as_ref(), l.comp_gate.as_ref(), l.idx_k.as_ref(), l.idx_proj.as_ref(), l.idx_q_b.as_ref(), Some(&l.o_a), Some(&l.o_b)],
    }
}

/// LUMA_L2PF_BLOCKS=n (read once): the grid of LUMA_L2PF_LD's prefetch kernel. Default about two blocks per seven SMs:
/// on the RTX 5090 (170 SMs, 36.7K-token teacher-forced decode, 3 rounds each) 32 / 48 / 64 / 85 / 112 blocks gave
/// 78.59 / 78.89 / 78.64 / 78.38 / 77.70 tok/s, one block per SM 77.27 in the run before (presumably a slower prefetch
/// takes less from the kernels beside it, the lane and the next attention, and still lands in time).
fn l2pf_blocks(sms: usize) -> u32 {
    static N: std::sync::LazyLock<Option<u32>> = std::sync::LazyLock::new(|| std::env::var("LUMA_L2PF_BLOCKS").ok().and_then(|v| v.parse().ok()).filter(|&n| n > 0));
    N.unwrap_or((sms * 2 / 7).max(1) as u32)
}

/// A fresh state identity for a snapshot or mark (`Snapshot::id`): random per process, then counting, so identities
/// written to the server's disk tier by an earlier process do not collide with this one's. Never 0 (0 names token 0
/// as a mid-prompt checkpoint's base).
fn state_id() -> u64 {
    use std::hash::{BuildHasher, Hasher};
    static NEXT: std::sync::LazyLock<std::sync::atomic::AtomicU64> =
        std::sync::LazyLock::new(|| std::sync::atomic::AtomicU64::new(std::collections::hash_map::RandomState::new().build_hasher().finish()));
    loop {
        let id = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if id != 0 {
            return id;
        }
    }
}

/// Decode state at a prompt boundary: enough to rewind there. Compressed KV and index-key caches are append-only,
/// so their row counters suffice; the window rings and the compressor's half groups are copied.
pub struct Snapshot {
    pub pos: usize,
    rings: Buf,
    states: Buf,
    counters: Vec<(usize, usize)>,
    engram_len: usize,
    /// the next-token logits at `pos` when the caller stored them (the server's prompt ends: an exact
    /// retry restores the state and samples from these), else empty; kept by `park` and `mark_of`
    pub logits: Vec<f32>,
    /// this state's identity (`state_id`), kept by `park` and `mark_of`: the server's mid-prompt checkpoints name the
    /// restore point their prefill started from by it
    pub id: u64,
}

/// A conversation's state at its snapshot, copied to host RAM (the server's multi-slot cache): the
/// snapshot's rings and compressor states, the position-indexed cache rows below its counters (packed comp rows;
/// index-key codes then their units), its Engram history.
pub struct Parked {
    pub pos: usize,
    rings: Vec<u8>,
    states: Vec<u8>,
    counters: Vec<(usize, usize)>,
    engram: Vec<i64>,
    comp: Vec<Vec<u8>>,
    idx: Vec<Vec<u8>>,
    /// its snapshot's `logits`
    pub logits: Vec<f32>,
    /// its snapshot's `id`
    pub id: u64,
}

impl Parked {
    pub fn bytes(&self) -> usize {
        self.rings.len() + self.states.len() + self.engram.len() * 8 + self.comp.iter().chain(&self.idx).map(Vec::len).sum::<usize>() + self.logits.len() * 4
    }
}

/// A restore point inside a conversation (the server's prompt-cache checkpoints): a snapshot's rings,
/// compressor states and counters, on the host, and at a prompt end its next-token logits. The cache rows below its
/// counters stay with the conversation it was taken in: the live caches while that conversation is live, its `Parked`
/// copy after.
pub struct Mark {
    pub pos: usize,
    rings: Vec<u8>,
    states: Vec<u8>,
    counters: Vec<(usize, usize)>,
    engram_len: usize,
    /// the snapshot's `logits` (`mark_of`); empty for `take_mark`'s
    pub logits: Vec<f32>,
    /// the snapshot's `id` (`mark_of`), else a fresh one
    pub id: u64,
    /// the server's mid-prompt checkpoints (LUMA_MID_CKPT): where the prefill it was taken in cuts its chunks
    pub grid: Option<crate::server::prefix::Grid>,
    /// the Engram history up to here or past it, once its conversation went back to an earlier point (`keep_history`): the
    /// live history then ends there
    hist: std::sync::OnceLock<std::sync::Arc<Vec<i64>>>,
}

impl Mark {
    /// The conversation goes back to a point before this mark, which stays: `h` is its Engram history until now
    pub fn keep_history(&self, h: &std::sync::Arc<Vec<i64>>) {
        let _ = self.hist.set(h.clone());
    }

    /// The Engram history at this mark, `live` its conversation's
    fn history<'a>(&'a self, live: &'a [i64]) -> Result<&'a [i64]> {
        live.get(..self.engram_len)
            .or_else(|| self.hist.get()?.get(..self.engram_len))
            .ok_or_else(|| anyhow::anyhow!("checkpoint at {}: the conversation's token history ends at {}", self.pos, live.len()))
    }
    pub fn bytes(&self) -> usize {
        self.rings.len() + self.states.len() + self.logits.len() * 4
    }
}

/// The server's disk tier (server/kvdisk.rs) writes a parked conversation and its checkpoints as these
/// plain sections and reads them back into the same structures, byte for byte.
impl Parked {
    pub fn disk(&self) -> crate::server::kvdisk::ConvRef<'_> {
        crate::server::kvdisk::ConvRef {
            pos: self.pos,
            rings: &self.rings,
            states: &self.states,
            counters: &self.counters,
            engram: &self.engram,
            comp: &self.comp,
            idx: &self.idx,
            logits: &self.logits,
            id: self.id,
        }
    }

    pub fn from_disk(d: crate::server::kvdisk::ConvData) -> Self {
        Self { pos: d.pos, rings: d.rings, states: d.states, counters: d.counters, engram: d.engram, comp: d.comp, idx: d.idx, logits: d.logits, id: d.id }
    }
}

impl Mark {
    pub fn disk(&self) -> crate::server::kvdisk::MarkRef<'_> {
        crate::server::kvdisk::MarkRef { pos: self.pos, rings: &self.rings, states: &self.states, counters: &self.counters, engram_len: self.engram_len, logits: &self.logits, id: self.id, grid: self.grid }
    }

    pub fn from_disk(d: crate::server::kvdisk::MarkData) -> Self {
        Self { pos: d.pos, rings: d.rings, states: d.states, counters: d.counters, engram_len: d.engram_len, logits: d.logits, id: d.id, grid: d.grid, hist: Default::default() }
    }
}

impl GpuModel<'_> {
    /// Server decode slots (`Placement::slots`).
    pub fn slots(&self) -> usize {
        self.lanes.len().max(1)
    }

    /// Make slot `i` current: steps, prefills, snapshots, marks, parks and restores act on its sequence
    /// from here on. Only swaps handles; nothing is copied or waited for.
    pub fn set_lane(&mut self, i: usize) {
        if i == self.lane {
            return;
        }
        let mut ln = self.lanes[i].take().expect("slot state");
        self.swap_lane(&mut ln);
        self.lanes[self.lane] = Some(ln);
        self.lane = i;
    }

    /// Exchange the current slot's state with `ln`'s.
    fn swap_lane(&mut self, ln: &mut Lane) {
        use std::mem::swap;
        for (l, c) in self.layers.iter_mut().zip(&mut ln.caches) {
            swap(&mut l.window, &mut c.window);
            swap(&mut l.comp_cache, &mut c.comp_cache);
            swap(&mut l.idx_codes, &mut c.idx_codes);
            swap(&mut l.comp_state, &mut c.comp_state);
            swap(&mut l.n_comp, &mut c.n_comp);
            swap(&mut l.n_idx, &mut c.n_idx);
        }
        swap(&mut self.h, &mut ln.h);
        swap(&mut self.x, &mut ln.x);
        swap(&mut self.a, &mut ln.a);
        swap(&mut self.qr, &mut ln.qr);
        swap(&mut self.q, &mut ln.q);
        swap(&mut self.kvv, &mut ln.kvv);
        swap(&mut self.o, &mut ln.o);
        swap(&mut self.r, &mut ln.r);
        swap(&mut self.mix_a, &mut ln.mix_a);
        swap(&mut self.mix_f, &mut ln.mix_f);
        swap(&mut self.dpost, &mut ln.dpost);
        swap(&mut self.tmp, &mut ln.tmp);
        swap(&mut self.tmp2, &mut ln.tmp2);
        swap(&mut self.iq, &mut ln.iq);
        swap(&mut self.iq_codes, &mut ln.iq_codes);
        swap(&mut self.iw, &mut ln.iw);
        swap(&mut self.score, &mut ln.score);
        swap(&mut self.attn_part, &mut ln.attn_part);
        swap(&mut self.comp_idx, &mut ln.comp_idx);
        swap(&mut self.logits, &mut ln.logits);
        swap(&mut self.lat, &mut ln.lat);
        swap(&mut self.actq, &mut ln.actq);
        swap(&mut self.out0, &mut ln.out0);
        swap(&mut self.tokp, &mut ln.tokp);
        swap(&mut self.tokp_host, &mut ln.tokp_host);
        swap(&mut self.step_host, &mut ln.step_host);
        swap(&mut self.topk_host, &mut ln.topk_host);
        swap(&mut self.step_scratch, &mut ln.step_scratch);
        swap(&mut self.keep, &mut ln.keep);
        swap(&mut self.eng_io, &mut ln.eng_io);
        swap(&mut self.eng_host, &mut ln.eng_host);
        swap(&mut self.eng_rows, &mut ln.eng_rows);
        swap(&mut self.eng_kv, &mut ln.eng_kv);
        swap(&mut self.pos, &mut ln.pos);
        swap(&mut self.tokp_ready_pos, &mut ln.tokp_ready_pos);
        swap(&mut self.engram_hist, &mut ln.engram_hist);
        swap(&mut self.xch, &mut ln.xch);
        swap(&mut self.xch_dev, &mut ln.xch_dev);
        swap(&mut self.seq_base, &mut ln.seq_base);
        swap(&mut self.ablate_on, &mut ln.ablate_on);
        // carried from layer to layer within a step (the latest indexer's top-k count, KV / index-key source layers):
        // `step_lanes` interleaves the slots' layers
        swap(&mut self.topk_k, &mut ln.topk_k);
        swap(&mut self.comp_src, &mut ln.comp_src);
        swap(&mut self.idxk_src, &mut ln.idxk_src);
        self.g.swap_streams(ln.streams.as_mut().expect("slot streams"));
        if let (Some(e), Some(s)) = (self.exp0.as_mut(), ln.exp_scratch.as_mut()) {
            e.swap_scratch(s);
        }
    }

    /// Make slot `src`'s checkpoint `m` this slot's live state: the cache rows below m's counters copied
    /// on the device from `src`'s caches (a checkpoint's rows stay as they are: caches only grow past it), m's rings
    /// and states, `src`'s Engram history up to m. The server starts a request this way from a busy slot's
    /// conversation (an agent's sub-agents share its system prompt).
    pub fn fork_mark(&mut self, src: usize, m: &Mark) -> Result<()> {
        anyhow::ensure!(src != self.lane, "a checkpoint of the current slot (restore_mark)");
        let (rb, sb, id) = (self.ring_bytes(), self.state_bytes(), self.m.cfg.idx_dim);
        let crb = comp_row_bytes(self.m.cfg.head_dim);
        self.engram_job_discard();
        let s = self.lanes[src].as_ref().expect("slot state");
        let g = &self.g;
        for (i, (l, c)) in self.layers.iter_mut().zip(&s.caches).enumerate() {
            g.htod_sync(l.window.ptr, &m.rings[i * rb..(i + 1) * rb])?;
            if let Some((k, st)) = &l.comp_state {
                g.htod_sync(k.ptr, &m.states[i * sb..i * sb + sb / 2])?;
                g.htod_sync(st.ptr, &m.states[i * sb + sb / 2..(i + 1) * sb])?;
            }
            let (nc, ni) = m.counters[i];
            if let (Some(d), Some(sc), true) = (&l.comp_cache, &c.comp_cache, nc > 0) {
                g.dtod(d.ptr, sc.ptr, nc * crb)?;
            }
            if let (Some((dk, du)), Some((sk, su)), true) = (&l.idx_codes, &c.idx_codes, ni > 0) {
                g.dtod(dk.ptr, sk.ptr, ni * id)?;
                g.dtod(du.ptr, su.ptr, ni * id / 32 * 4)?;
            }
            (l.n_comp, l.n_idx) = (nc, ni);
        }
        self.engram_hist = m.history(&s.engram_hist)?.to_vec();
        self.pos = m.pos;
        self.tokp_ready_pos = usize::MAX;
        self.g.sync()
    }

    /// Copy the conversation that `s` was taken from to host RAM. Valid while the caches still hold its rows: before
    /// any other conversation is prefilled (decoding past the snapshot only writes rows above its counters).
    pub fn park(&self, s: Snapshot) -> Result<Parked> {
        self.park_copy(&s)
    }

    /// `park` that leaves the snapshot in place (the server writes the live conversation to its disk tier
    /// while idle and keeps serving it).
    pub fn park_copy(&self, s: &Snapshot) -> Result<Parked> {
        let (rb, sb, c) = (self.ring_bytes(), self.state_bytes(), &self.m.cfg);
        let nl = self.layers.len();
        let rings = self.g.download::<u8>(s.rings.ptr, rb * nl)?;
        let states = self.g.download::<u8>(s.states.ptr, sb * nl)?;
        let (mut comp, mut idx) = (Vec::with_capacity(nl), Vec::with_capacity(nl));
        for (i, l) in self.layers.iter().enumerate() {
            let (nc, ni) = s.counters[i];
            comp.push(match &l.comp_cache {
                Some(b) if nc > 0 => self.g.download::<u8>(b.ptr, nc * comp_row_bytes(c.head_dim))?,
                _ => vec![],
            });
            idx.push(match &l.idx_codes {
                Some((kc, ku)) if ni > 0 => {
                    let mut v = self.g.download::<u8>(kc.ptr, ni * c.idx_dim)?;
                    v.extend(self.g.download::<u8>(ku.ptr, ni * c.idx_dim / 32 * 4)?);
                    v
                }
                _ => vec![],
            });
        }
        Ok(Parked { pos: s.pos, rings, states, counters: s.counters.clone(), engram: self.engram_hist[..s.engram_len].to_vec(), comp, idx, logits: s.logits.clone(), id: s.id })
    }

    /// Make a parked conversation the live state, at its snapshot position.
    pub fn unpark(&mut self, p: &Parked) -> Result<()> {
        self.unpark_at(p, None)
    }

    /// Make a parked conversation the live state at `m`, one of its marks (None = its snapshot): the rows
    /// below m's counters, m's rings and states.
    pub fn unpark_at(&mut self, p: &Parked, m: Option<&Mark>) -> Result<()> {
        let (rb, sb, id) = (self.ring_bytes(), self.state_bytes(), self.m.cfg.idx_dim);
        let crb = comp_row_bytes(self.m.cfg.head_dim);
        let (rings, states, counters, engram_len, pos) = match m {
            Some(m) => (&m.rings, &m.states, &m.counters, m.engram_len, m.pos),
            None => (&p.rings, &p.states, &p.counters, p.engram.len(), p.pos),
        };
        self.engram_job_discard();
        self.shrink_kv(pos)?;
        self.ensure_kv(pos)?;
        let g = &self.g;
        for (i, l) in self.layers.iter_mut().enumerate() {
            g.htod_sync(l.window.ptr, &rings[i * rb..(i + 1) * rb])?;
            if let Some((k, st)) = &l.comp_state {
                g.htod_sync(k.ptr, &states[i * sb..i * sb + sb / 2])?;
                g.htod_sync(st.ptr, &states[i * sb + sb / 2..(i + 1) * sb])?;
            }
            let (nc, ni) = counters[i];
            if let (Some(b), true) = (&l.comp_cache, nc > 0) {
                g.htod_sync(b.ptr, &p.comp[i][..nc * crb])?;
            }
            if let (Some((kc, ku)), true) = (&l.idx_codes, ni > 0) {
                let (codes, units) = p.idx[i].split_at(p.counters[i].1 * id);
                g.htod_sync(kc.ptr, &codes[..ni * id])?;
                g.htod_sync(ku.ptr, &units[..ni * id / 32 * 4])?;
            }
            (l.n_comp, l.n_idx) = (nc, ni);
        }
        self.engram_hist = p.engram[..engram_len].to_vec();
        self.pos = pos;
        self.tokp_ready_pos = usize::MAX;
        self.g.sync()
    }

    /// A mark of the live conversation at the current position (taken at a prefill pass's end, where the
    /// decoder half has run).
    pub fn take_mark(&self) -> Result<Mark> {
        let (rb, sb) = (self.ring_bytes(), self.state_bytes());
        let nl = self.layers.len();
        let (mut rings, mut states) = (Vec::with_capacity(rb * nl), Vec::with_capacity(sb * nl));
        for l in &self.layers {
            rings.extend(self.g.download::<u8>(l.window.ptr, rb)?);
            match &l.comp_state {
                Some((k, s)) => {
                    states.extend(self.g.download::<u8>(k.ptr, sb / 2)?);
                    states.extend(self.g.download::<u8>(s.ptr, sb / 2)?);
                }
                None => states.resize(states.len() + sb, 0),
            }
        }
        Ok(Mark { pos: self.pos, rings, states, counters: self.layers.iter().map(|l| (l.n_comp, l.n_idx)).collect(), engram_len: self.engram_hist.len(), logits: vec![], id: state_id(), grid: None, hist: Default::default() })
    }

    /// The live conversation's Engram history, for `Mark::keep_history`
    pub fn history(&self) -> std::sync::Arc<Vec<i64>> {
        std::sync::Arc::new(self.engram_hist.clone())
    }

    /// A mark at a snapshot of the live conversation (its rows below the snapshot's counters are still in
    /// the caches), with its logits: the server keeps earlier prompt ends this way.
    pub fn mark_of(&self, s: Snapshot) -> Result<Mark> {
        let nl = self.layers.len();
        let rings = self.g.download::<u8>(s.rings.ptr, self.ring_bytes() * nl)?;
        let states = self.g.download::<u8>(s.states.ptr, self.state_bytes() * nl)?;
        Ok(Mark { pos: s.pos, rings, states, counters: s.counters, engram_len: s.engram_len, logits: s.logits, id: s.id, grid: None, hist: Default::default() })
    }

    /// Rewind the live conversation to its mark `m` (its rows below m's counters are still in the caches).
    pub fn restore_mark(&mut self, m: &Mark) -> Result<()> {
        let (rb, sb) = (self.ring_bytes(), self.state_bytes());
        self.engram_job_discard();
        if self.engram_hist.len() < m.engram_len {
            self.engram_hist = m.history(&self.engram_hist)?.to_vec();
        }
        for (i, l) in self.layers.iter_mut().enumerate() {
            self.g.htod_sync(l.window.ptr, &m.rings[i * rb..(i + 1) * rb])?;
            if let Some((k, st)) = &l.comp_state {
                self.g.htod_sync(k.ptr, &m.states[i * sb..i * sb + sb / 2])?;
                self.g.htod_sync(st.ptr, &m.states[i * sb + sb / 2..(i + 1) * sb])?;
            }
            (l.n_comp, l.n_idx) = m.counters[i];
        }
        self.engram_hist.truncate(m.engram_len);
        self.pos = m.pos;
        self.tokp_ready_pos = usize::MAX;
        self.g.sync()
    }

    /// The GPUs' device and cuBLAS identity (`Gpu::identity`; GPU1's too when it serves experts), for the disk tier's
    /// fingerprint.
    pub fn device_identity(&self) -> Result<String> {
        let mut s = self.g.identity()?;
        if let Some(g1) = &self.g1 {
            s += &format!(" + {}", g1.identity()?);
        }
        Ok(s)
    }

    /// The state dimensions the server's disk tier checks its files against (`server::kvdisk::Dims`).
    pub fn kv_dims(&self) -> crate::server::kvdisk::Dims {
        let (c, id) = (&self.m.cfg, self.m.cfg.idx_dim);
        crate::server::kvdisk::Dims {
            ring_bytes: self.ring_bytes(),
            state_bytes: self.state_bytes(),
            comp_row: self.layers.iter().map(|l| if l.comp_cache.is_some() { comp_row_bytes(c.head_dim) } else { 0 }).collect(),
            idx_row: self.layers.iter().map(|l| if l.idx_codes.is_some() { id + id / 32 * 4 } else { 0 }).collect(),
            vocab: c.vocab,
            ctx: self.max_ctx,
        }
    }

    /// The decoder cone (`prefill_step`): a prefill's last chunk covers at least this many tokens unless the whole call
    /// fits in one chunk, and it recomputes the decoder half over them.
    pub fn cone(&self) -> usize {
        let c = &self.m.cfg;
        (c.n_layers - 1 - c.cand_layer) * c.window
    }

    /// LUMA_LEND_KEEP's limit (`take_pb_for`): prompts of at most this many new tokens may run on buffers carved from
    /// the lent tail (0 without LUMA_LEND or LUMA_LEND_KEEP)
    pub fn lend_keep_max(&self) -> usize {
        self.lend.as_ref().map_or(0, |l| l.keep_max)
    }

    /// Host bytes of a prompt-end `Mark` (`mark_of`: rings, states, logits), for the server's budget.
    pub fn mark_bytes(&self) -> usize {
        (self.ring_bytes() + self.state_bytes()) * self.layers.len() + self.m.cfg.vocab * 4
    }

    fn ring_bytes(&self) -> usize {
        self.m.cfg.window * self.m.cfg.head_dim * 2
    }

    fn state_bytes(&self) -> usize {
        2 * self.m.cfg.head_dim * 4 * 2 // kv + score, ratio 2
    }

    pub fn max_ctx(&self) -> usize {
        self.max_ctx
    }

    pub fn snapshot(&self) -> Result<Snapshot> {
        let rb = self.ring_bytes();
        let sb = self.state_bytes();
        let rings = self.g.alloc(rb * self.layers.len())?;
        let states = self.g.alloc(sb * self.layers.len())?;
        for (i, l) in self.layers.iter().enumerate() {
            self.g.dtod(rings.ptr + (i * rb) as u64, l.window.ptr, rb)?;
            if let Some((k, s)) = &l.comp_state {
                self.g.dtod(states.ptr + (i * sb) as u64, k.ptr, sb / 2)?;
                self.g.dtod(states.ptr + (i * sb + sb / 2) as u64, s.ptr, sb / 2)?;
            }
        }
        self.g.sync()?;
        Ok(Snapshot { pos: self.pos, rings, states, counters: self.layers.iter().map(|l| (l.n_comp, l.n_idx)).collect(), engram_len: self.engram_hist.len(), logits: vec![], id: state_id() })
    }

    pub fn restore(&mut self, s: &Snapshot) -> Result<()> {
        let rb = self.ring_bytes();
        let sb = self.state_bytes();
        for (i, l) in self.layers.iter_mut().enumerate() {
            self.g.dtod(l.window.ptr, s.rings.ptr + (i * rb) as u64, rb)?;
            if let Some((k, st)) = &l.comp_state {
                self.g.dtod(k.ptr, s.states.ptr + (i * sb) as u64, sb / 2)?;
                self.g.dtod(st.ptr, s.states.ptr + (i * sb + sb / 2) as u64, sb / 2)?;
            }
            (l.n_comp, l.n_idx) = s.counters[i];
        }
        self.engram_hist.truncate(s.engram_len);
        self.pos = s.pos;
        self.tokp_ready_pos = usize::MAX;
        self.g.sync()
    }

    /// Forget the sequence (caches are overwritten as positions are refilled; stale window slots are masked).
    pub fn reset(&mut self) {
        self.reset_keeping(0)
    }

    /// `reset`, the caches' rows below position `keep` left in place for a mark there (LUMA_KV_ELASTIC gives the memory of
    /// the rows above it back)
    pub fn reset_keeping(&mut self, keep: usize) {
        for l in self.layers.iter_mut() {
            l.n_comp = 0;
            l.n_idx = 0;
        }
        self.engram_hist.clear();
        self.pos = 0;
        self.tokp_ready_pos = usize::MAX;
        self.topk_k = 0;
        let _ = self.shrink_kv(keep);
    }

    /// Logits after every token of `tokens` (one pass, decoder on every row): quality evaluation. At most
    /// the decoder cone's rows ((n_layers - 1 - cand_layer) * window, 2,432): layer 20 keeps candidate masks for that
    /// many trailing queries (keep_tail), and the decoder index layers of earlier rows read below it (an 8,192-token
    /// sequence scored perplexity ~36 where 1,024 / 4,096-token ones of the same text scored 3.6-4.1). Longer sequences:
    /// `luma eval --prefill`, the serving path.
    pub fn eval_logits(&mut self, tokens: &[u32]) -> Result<Vec<Vec<f32>>> {
        let c = &self.m.cfg;
        let cone = (c.n_layers - 1 - c.cand_layer) * c.window;
        anyhow::ensure!(tokens.len() <= cone, "one-pass eval of {} tokens: at most {cone} (the decoder cone); use --prefill for longer sequences", tokens.len());
        let pb = self.take_pb()?;
        anyhow::ensure!(tokens.len() <= pb.tmax, "eval sequence longer than the prefill chunk");
        let r = self.prefill_pass(&pb, tokens, true, true);
        self.pb = Some(pb);
        Ok(r?.unwrap())
    }

    /// Prefill `tokens` (continuing at self.pos) in chunks (`chunk_ends`); returns the last token's logits.
    /// Earlier chunks skip the decoder half, so the final chunk must cover the decoder cone (19 windows) unless the
    /// whole call fits in one chunk.
    pub fn prefill(&mut self, pb: &mut PrefillBufs, tokens: &[u32]) -> Result<Vec<f32>> {
        let mut s0 = 0;
        let mut logits = None;
        while s0 < tokens.len() {
            (s0, logits) = self.prefill_step(pb, tokens, s0)?;
        }
        logits.ok_or_else(|| anyhow::anyhow!("empty prompt"))
    }

    /// One chunk of `prefill(pb, tokens)`, from `s0` (0 = the call's start): where it ended, and the last
    /// token's logits after the final chunk. The server runs other slots' decode steps between chunks.
    pub fn prefill_step(&mut self, pb: &mut PrefillBufs, tokens: &[u32], s0: usize) -> Result<(usize, Option<Vec<f32>>)> {
        let total = tokens.len();
        if s0 == 0 {
            self.engram_job_discard();
        }
        self.first_chunk = s0 == 0 && !std::mem::take(&mut self.mid_prompt);
        let base = self.pos - s0;
        let mut ends = self.chunk_ends(pb, base, total)?.iter().copied().skip_while(|&e| e <= s0);
        let (e, next) = (ends.next().unwrap_or(total), ends.next());
        if let Some(n) = next {
            self.engram_lookahead = tokens[e..n].to_vec();
        }
        self.fit_pb(pb, base, s0, e)?;
        // (prefill_pass reports the dashboard's progress layer by layer)
        let logits = self.prefill_chunk(pb, &tokens[s0..e], e == total)?;
        Ok((e, logits))
    }
}

/// The server dashboard's view of the prefill pass running now (server/metrics.rs): [this pass's word,
/// unix ns when it began, the previous pass's word, the previous pass's ns from its start to this one's]; a pass's word
/// is (its first position << 32) | (its tokens << 8) | the layer it is at. `prefill_pass` updates them layer by layer
/// beside its progress report, only when the server set `progress`.
pub static PREFILL_AT: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// `PREFILL_AT` at layer `li` of the pass over positions [p0, p0 + tn): one relaxed store per layer, and at
/// layer 0 the previous pass's word and time (relaxed loads and stores; nothing waits on them)
pub(crate) fn note_prefill_layer(p0: usize, tn: usize, li: usize) {
    use std::sync::atomic::Ordering::Relaxed;
    if li == 0 {
        let now = crate::handoff::wall_ns();
        PREFILL_AT[2].store(PREFILL_AT[0].load(Relaxed), Relaxed);
        PREFILL_AT[3].store(now.saturating_sub(PREFILL_AT[1].load(Relaxed)), Relaxed);
        PREFILL_AT[1].store(now, Relaxed);
    }
    PREFILL_AT[0].store(((p0 as u64) << 32) | ((tn as u64 & 0xff_ffff) << 8) | (li as u64 & 0xff), Relaxed);
}

/// Read-only views for the server dashboard (server/metrics.rs), taken once at load.
impl GpuModel<'_> {
    /// the CPU expert worker, whose counters the dashboard samples (shared handles: reading them costs the worker
    /// nothing; None without a worker)
    pub fn cpu_worker(&self) -> Option<&crate::handoff::CpuWorker> {
        self.worker.as_ref()
    }

    /// prefill passes: [tokens per pass, the layers every pass runs over all its tokens (0..=cand_layer), layers (the
    /// last pass)]
    pub fn prefill_geometry(&self) -> [usize; 3] {
        let c = &self.m.cfg;
        let tmax = self.pb.as_ref().map(|p| p.tmax).or(self.lend.as_ref().map(|l| l.tmax)).unwrap_or(0);
        [tmax, c.cand_layer + 1, c.n_layers]
    }

    /// where each routed expert lives, [layer * n_experts + e]: 0 GPU0, 1 GPU1, 3 the CPU's RAM arena, 4 the file
    /// mapping (LUMA_LEND's tail, uploaded from the arena, is `lent_tail`)
    pub fn expert_tiers(&self) -> Vec<u8> {
        let c = &self.m.cfg;
        let has = |s: &Option<crate::experts::GpuExperts>, l, e| s.as_ref().is_some_and(|s| s.has(l, e));
        (0..c.n_layers * c.n_experts)
            .map(|i| {
                let (l, e) = (i / c.n_experts, i % c.n_experts);
                if has(&self.exp0, l, e) {
                    0
                } else if has(&self.exp1, l, e) {
                    1
                } else if self.arena.is_some_and(|a| a.get(l, e).is_some()) {
                    3
                } else {
                    4
                }
            })
            .collect()
    }

    /// LUMA_LEND's switch and mask (None: off)
    pub fn lent_tail(&self) -> Option<std::sync::Arc<crate::handoff::Lent>> {
        self.lend.as_ref().map(|l| l.flag.clone())
    }

    /// GPU0's device memory by part now (bytes), LUMA_VRAM_LOG's groups from the buffers' sizes; the last entry is the
    /// rest of what the device reports used (dense weights' small tensors, step buffers, the CUDA context, cuBLAS), then
    /// the free memory
    pub fn vram_breakdown(&self) -> Result<Vec<(&'static str, usize)>> {
        let dm = |d: &DMat| d.regions().map(|r| r.1).sum::<usize>();
        let odm = |d: &Option<DMat>| d.as_ref().map_or(0, dm);
        let pair = |p: &Option<(Buf, Buf)>| p.as_ref().map_or(0, |(a, b)| a.bytes + b.bytes);
        let kv = |window: &Buf, comp: &Option<Buf>, idx: &Option<(Buf, Buf)>, st: &Option<(Buf, Buf)>| window.bytes + comp.as_ref().map_or(0, |b| b.bytes) + pair(idx) + pair(st);
        let (mut dense, mut kvb, mut eng, mut idxw) = (dm(&self.head), 0, 0, 0);
        for l in &self.layers {
            dense += [&l.q_a, &l.q_b, &l.kv, &l.o_a, &l.o_b, &l.hc_attn.0, &l.hc_ffn.0, &l.gate_w, &l.sh_gate, &l.sh_up, &l.sh_down].into_iter().map(dm).sum::<usize>();
            kvb += kv(&l.window, &l.comp_cache, &l.idx_codes, &l.comp_state);
            eng += odm(&l.engram_kv);
            idxw += odm(&l.idx_q_b) + odm(&l.idx_proj) + odm(&l.idx_k) + odm(&l.comp_kv) + odm(&l.comp_gate);
        }
        let other_slots: usize = self.lanes.iter().flatten().flat_map(|ln| &ln.caches).map(|c| kv(&c.window, &c.comp_cache, &c.idx_codes, &c.comp_state)).sum();
        let prefill = match (&self.pb_slab, &self.pb) {
            (Some(s), _) => s.bytes,
            (None, Some(pb)) => pb.vram_parts().iter().map(|p| p.1).sum(),
            (None, None) => 0,
        };
        let experts = self.exp0.as_ref().map_or(0, |x| x.bytes);
        let mut v = vec![
            ("dense weights", dense),
            ("KV cache (window, compressed, index keys)", kvb),
            ("other slots' KV caches", other_slots),
            ("Engram projections", eng),
            ("indexer + compressor weights", idxw),
            (if self.pb_slab.is_some() { "prefill buffers (lent tail between prompts)" } else { "prefill buffers" }, prefill),
            ("GPU expert store", experts),
        ];
        let (free, total) = self.g.mem_info()?;
        let named: usize = v.iter().map(|p| p.1).sum();
        v.push(("rest (step buffers, context, scratch)", (total - free).saturating_sub(named)));
        v.push(("free", free));
        Ok(v)
    }

    /// GPU1's device memory by part now (bytes), as `vram_breakdown`: its expert store, its prefill buffers, the rest
    /// of what the device reports used, then free; empty with one GPU
    pub fn vram_breakdown_gpu1(&self) -> Result<Vec<(&'static str, usize)>> {
        let Some(g1) = self.g1.as_ref() else { return Ok(vec![]) };
        let info = g1.mem_info();
        self.g.bind();
        let (free, total) = info?;
        let mut v = vec![("GPU expert store", self.exp1.as_ref().map_or(0, |x| x.bytes)), ("prefill buffers", self.g1p.as_ref().map_or(0, |p| p.vram_bytes()))];
        let named: usize = v.iter().map(|p| p.1).sum();
        v.push(("rest (context, scratch)", (total - free).saturating_sub(named)));
        v.push(("free", free));
        Ok(v)
    }

    /// The UUIDs of the GPUs this model runs on, GPU0 first (`Gpu::uuid`)
    pub fn gpu_uuids(&self) -> Result<Vec<String>> {
        std::iter::once(&self.g).chain(self.g1.as_ref()).map(Gpu::uuid).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::server::sample::argmax;

    #[test]
    fn argmax_and_non_finite_exact() {
        let cases: Vec<Vec<f32>> = vec![
            vec![],
            vec![f32::NAN],
            vec![f32::NEG_INFINITY; 35],
            vec![f32::NAN, f32::NEG_INFINITY, f32::NAN],
            vec![-0.0, 0.0, -1.0],
            vec![0.0, -0.0, -1.0],
            vec![-1.0, 2.5, 2.5, 1.0],
            vec![f32::NAN, 1.0, 2.0, -1.0],
            vec![1.0, f32::INFINITY, 5.0, f32::INFINITY],
            (0..37).map(|i| if i == 35 || i == 36 { 9.0 } else { i as f32 * 0.1 }).collect(),
            (0..37).map(|i| if i == 15 || i == 31 || i == 36 { 9.0 } else { -1.0 }).collect(),
            (0..1050).map(|i| if i == 777 { f32::NAN } else if i == 500 || i == 1040 { 42.0 } else { (i % 19) as f32 }).collect(),
            (0..1050).map(|i| if i == 1049 { f32::NEG_INFINITY } else { -(i as f32) }).collect(),
        ];
        for v in &cases {
            assert_eq!(argmax_and_non_finite(v), (argmax(v), has_non_finite(v)), "len={}", v.len());
        }
    }

    #[test]
    fn gpu_sample_kernels_exact() {
        use crate::server::engine::GenParams;
        use crate::server::sample::{Picker, Rng, Sampler};

        let Ok(g) = Gpu::new(0) else {
            // No CUDA device or stub fatbin (e.g. laptop check); hardware test runs on GPU hosts.
            return;
        };
        let k_tk1 = g.kernel("luma_topk128_stage1").unwrap();
        let k_tk2 = g.kernel("luma_topk128_stage2").unwrap();
        let k_sum1 = g.kernel("luma_sum_exp_stage1").unwrap();
        let k_sum2 = g.kernel("luma_sum_exp_stage2").unwrap();

        let scratch = g.alloc_zeroed(1 << 20).unwrap();

        let run_sample_full = |logits: &[f32], inv_t: f64, u: f64| -> (u32, bool) {
            let d_logits = g.upload(logits).unwrap();
            let out_res = sample_rows(&g, |n| g.kernel(n).unwrap(), d_logits.ptr, logits.len(), inv_t, &[u], scratch.ptr).unwrap();
            let res: Vec<i32> = g.download(out_res, 2).unwrap();
            (res[0] as u32, res[1] != 0)
        };

        let run_topk_sum = |logits: &[f32], inv_t: f64| -> TopKSumOut {
            let vocab = logits.len();
            let d_logits = g.upload(logits).unwrap();
            const MAX_TOPK_BLKS: usize = 32;
            const MAX_SUM_BLKS: usize = 256;
            let topk_blocks = vocab.div_ceil(256).clamp(1, MAX_TOPK_BLKS) as u32;
            let sum_blocks = vocab.div_ceil(2048).clamp(1, MAX_SUM_BLKS) as u32;
            let part_vals = scratch.ptr;
            let part_ids = part_vals + (MAX_TOPK_BLKS * GPU_TOPK_K * 4) as u64;
            let part_nf = part_ids + (MAX_TOPK_BLKS * GPU_TOPK_K * 4) as u64;
            let out_vals = part_nf + (MAX_TOPK_BLKS * 4) as u64;
            let out_ids = out_vals + (GPU_TOPK_K * 4) as u64;
            let out_nf = out_ids + (GPU_TOPK_K * 4) as u64;
            let out_sum = out_nf + 8;
            let sum_part = out_sum + 8;
            g.launch(k_tk1, (topk_blocks, 1, 1), 256, 0, &[Arg::P(d_logits.ptr), Arg::I(vocab as i32), Arg::P(part_vals), Arg::P(part_ids), Arg::P(part_nf)])
                .unwrap();
            g.launch(
                k_tk2,
                (1, 1, 1),
                256,
                0,
                &[Arg::P(part_vals), Arg::P(part_ids), Arg::P(part_nf), Arg::I(topk_blocks as i32), Arg::P(out_vals), Arg::P(out_ids), Arg::P(out_nf)],
            )
            .unwrap();
            g.launch(
                k_sum1,
                (sum_blocks, 1, 1),
                256,
                0,
                &[Arg::P(d_logits.ptr), Arg::I(vocab as i32), Arg::P(out_vals), Arg::D(inv_t), Arg::P(sum_part)],
            )
            .unwrap();
            g.launch(k_sum2, (1, 1, 1), 256, 0, &[Arg::P(sum_part), Arg::I(sum_blocks as i32), Arg::P(out_sum)]).unwrap();
            let raw: Vec<u32> = g.download(out_vals, 2 * GPU_TOPK_K + 4).unwrap();
            let mut vals = [f32::NEG_INFINITY; GPU_TOPK_K];
            let mut ids = [i32::MAX; GPU_TOPK_K];
            for i in 0..GPU_TOPK_K {
                vals[i] = f32::from_bits(raw[i]);
                ids[i] = raw[GPU_TOPK_K + i] as i32;
            }
            let sum_bits = (raw[2 * GPU_TOPK_K + 2] as u64) | ((raw[2 * GPU_TOPK_K + 3] as u64) << 32);
            TopKSumOut { vals, ids, non_finite: raw[2 * GPU_TOPK_K] != 0, sum_exp: f64::from_bits(sum_bits) }
        };

        // 1. Realistic vocab=129,280 distribution
        const VOCAB: usize = 129_280;
        let mut rng = Rng::new(0xdead_beef_cafe_1234);
        let mut base = Vec::with_capacity(VOCAB);
        for i in 0..VOCAB {
            let u = (rng.next_u64() >> 40) as f32 / (1u64 << 24) as f32;
            let mut v = (u - 0.5) * 18.0;
            if i % 1021 == 0 {
                v += 12.0;
            }
            base.push(v);
        }
        let cpu_mx = base.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        for &temp in &[0.3f32, 0.7, 1.0, 1.5] {
            let inv_t = 1.0 / temp as f64;
            let cpu_sum: f64 = base.iter().map(|&x| ((x - cpu_mx) as f64 * inv_t).exp()).sum();
            let tk = run_topk_sum(&base, inv_t);
            assert!(!tk.non_finite);
            let rel_err = (tk.sum_exp - cpu_sum).abs() / cpu_sum;
            assert!(rel_err < 1e-11, "temp={temp}: sum_exp rel_err={rel_err} ({} vs {})", tk.sum_exp, cpu_sum);

            for &seed in &[1u64, 42, 999_999] {
                let mut cpu_s = Sampler::new(temp, 1.0, Some(seed));
                let mut r_gpu = Rng::new(seed);
                for step in 0..5 {
                    let want = cpu_s.sample(&base);
                    let (got, nf) = run_sample_full(&base, inv_t, r_gpu.next_f64());
                    assert!(!nf);
                    assert_eq!(got, want, "sample_full temp={temp} seed={seed} step={step}");
                }
            }

            for &top_p in &[0.5f32, 0.9, 0.95] {
                for &seed in &[7u64, 123] {
                    let p = GenParams {
                        max_new: 16,
                        temperature: temp,
                        top_p,
                        top_k: 0,
                        presence_penalty: 0.0,
                        frequency_penalty: 0.0,
                        seed: Some(seed),
                        stop_token_ids: vec![],
                        hesitation: None,
                        ablate: None,
                        images: Default::default(),
                        logprobs: None,
                        progress: false,
                        qwen_images: Default::default(),
                        think_stop: None,
                        text_stop: None,
                    };
                    let mut p_cpu = Picker::new(&p);
                    let mut p_gpu = Picker::new(&p);
                    for step in 0..5 {
                        let want = p_cpu.pick(&mut base.clone());
                        let got = p_gpu.pick_topk_nucleus(&tk.vals, &tk.ids, tk.sum_exp).unwrap_or_else(|| p_gpu.pick(&mut base.clone()));
                        assert_eq!(got, want, "topk_nucleus temp={temp} top_p={top_p} seed={seed} step={step}");
                    }
                }
            }
        }

        // 2. Edge cases: NaN, +INF, -INF, all-NaN, ties, u=0.0, u=1.0-1e-16
        let mut with_nan = base.clone();
        with_nan[123] = f32::NAN;
        with_nan[90_000] = f32::NEG_INFINITY;
        let mut s_nan = Sampler::new(0.8, 1.0, Some(55));
        let mut r_nan = Rng::new(55);
        let (got, nf) = run_sample_full(&with_nan, 1.0 / 0.8f64, r_nan.next_f64());
        assert!(nf);
        assert_eq!(got, s_nan.sample(&with_nan));
        let tk_nan = run_topk_sum(&with_nan, 1.0 / 0.8f64);
        assert!(tk_nan.non_finite);
        let cpu_nan_sum: f64 = with_nan.iter().map(|&x| if x.is_nan() { 0.0 } else { ((x - cpu_mx) as f64 / 0.8).exp() }).sum();
        assert!((tk_nan.sum_exp - cpu_nan_sum).abs() / cpu_nan_sum < 1e-11);

        let edge_cases: Vec<(Vec<f32>, bool, u32)> = vec![
            (vec![f32::NAN; 5000], true, 0),
            (vec![f32::NEG_INFINITY; 5000], true, 0),
            (
                {
                    let mut v = vec![1.0f32; 5000];
                    v[2050] = f32::INFINITY;
                    v[4000] = f32::INFINITY;
                    v
                },
                true,
                2050,
            ),
            (vec![-0.0, 0.0, -100.0, 0.0], false, 0),
        ];
        for (ci, (v, exp_nf, exp_argmax)) in edge_cases.iter().enumerate() {
            let (got, nf) = run_sample_full(v, 1.0, 0.0);
            assert_eq!(nf, *exp_nf, "edge {ci} nf");
            assert_eq!(got, *exp_argmax, "edge {ci} tok");
            let tk = run_topk_sum(v, 1.0);
            assert_eq!(tk.non_finite, *exp_nf, "edge {ci} topk_sum nf");
            assert_eq!(tk.argmax(), *exp_argmax, "edge {ci} topk_sum argmax");
        }

        // u very close to 1.0 must land on a valid token without out-of-bounds
        let (tok_hi, nf_hi) = run_sample_full(&base, 1.0, 1.0 - 1e-16);
        assert!(!nf_hi);
        assert!((tok_hi as usize) < VOCAB);

        // 3. Four rows at once: the draw by prefix sums against the one that goes id after id, which stage 4 takes when stage 3 names
        // no block; draws on the blocks' and ids' boundaries and flat, peaked and mostly weightless rows included
        let mut r = Rng::new(77);
        let (blks, chunk, t) = SF;
        let n = VOCAB.div_ceil(chunk);
        for round in 0..150 {
            let scale = [4.0f32, 0.0, 30.0, 1.0, 0.01][round % 5];
            let l: Vec<f32> = (0..t * VOCAB).map(|i| if round % 7 == 3 && i % 50 != 0 { f32::NEG_INFINITY } else { (r.next_f64() as f32).ln() * -scale }).collect();
            let d = g.upload(&l).unwrap();
            let us: Vec<f64> = (0..t).map(|i| match round % 6 { 4 => (i * 16 + round / 6) as f64 / 64.0, 5 => (i * 1000 + round) as f64 / VOCAB as f64, _ => r.next_f64() }).collect();
            let inv_t = [1.0, 1.0 / 0.7, 2.5][round % 3];
            let res = sample_rows(&g, |n| g.kernel(n).unwrap(), d.ptr, VOCAB, inv_t, &us, scratch.ptr).unwrap();
            let got: Vec<i32> = g.download(res, 2 * t).unwrap();
            let pick = res - (t * 24) as u64;
            for row in 0..t {
                g.htod_sync(pick + (row * 24 + 16) as u64, &[-1i32]).unwrap();
            }
            let max = scratch.ptr + (t * blks * 8) as u64;
            let at = |i: usize| Arg::P(max + (i * t * blks * 4) as u64);
            let out = |i: usize| Arg::P(pick - ((4 - i) * t * 4) as u64);
            let u = |r: usize| Arg::D(us[r]);
            g.launch(g.kernel("luma_sample_full_stage4").unwrap(), (t as u32, 1, 1), 256, 0, &[Arg::P(d.ptr), Arg::I(VOCAB as i32), Arg::P(scratch.ptr), at(3), out(0), out(1), out(2), Arg::I(n as i32), Arg::D(inv_t), u(0), u(1), u(2), u(3), at(4), Arg::P(pick), Arg::P(res)]).unwrap();
            assert_eq!(got, g.download::<i32>(res, 2 * t).unwrap(), "round {round}, draws {us:?}");
        }
        let d = g.upload(&(0..t * VOCAB).map(|_| (r.next_f64() as f32).ln() * -2.0).collect::<Vec<f32>>()).unwrap();
        for rows in [1, t] {
            let t0 = std::time::Instant::now();
            for i in 0..500 {
                sample_rows(&g, |n| g.kernel(n).unwrap(), d.ptr, VOCAB, 1.0, &[i as f64 / 500.0; 4][..rows], scratch.ptr).unwrap();
                g.sync().unwrap();
            }
            println!("{rows} rows drawn: {:.1} us", t0.elapsed().as_secs_f64() * 2e3);
        }
    }
}
