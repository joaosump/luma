//! [qwen35b-dflash2] The DFlash2 speculative drafter for Qwen4-35B-A3B (RadixArk/Qwen4-35B-A3B-Dflash2; the inference
//! path of Z Lab's DFlash2DraftModel, dflash/model.py at 07ebd93; kernels in kernels/qwen_dflash2.cuh).
//!
//! One forward over a block of 8 rows proposes the 7 tokens after the anchor (the last emitted token, not yet through
//! the target): the rows are the anchor's embedding and 7 mask tokens' (the target's embedding table). 5 Qwen3 layers
//! (16 query / 2 KV heads of 128, a sliding window of 2048 positions, causal over the block) attend to the context's K
//! / V: each context position's features (the attention-side mixer inputs of the target layers `TAPS`: the config's
//! target_layer_ids [19, 23, 27, 31, 35] plus one, as llama.cpp's DFlash converter) through fc, hidden_norm and each
//! layer's k / v projections (K normed and roped), kept in a ring of the last `WINDOW` positions. Each sublayer is
//! wrapped in a grouped dynamic causal convolution over the block's rows. Then the target's head on the 7 proposal
//! rows, their 16 best logits, and the candidate selector's greedy path through them: from the anchor, each position
//! takes the candidate with the best logit plus a low-rank transition score from the token chosen before it.
//!
//! A round's draft is one CUDA graph: the last round's committed rows into the ring, then the forward. The drafts are
//! verified as any drafter's: the output equals plain decoding whatever the drafts are. The ring follows the target's
//! token history (`align`, `record`): entries of positions whose context changed are dropped.
use crate::gpu::{Arg, Buf, Event, Gpu, HostBuf, Kernel, check};
use super::gpu::DraftQ8;
use anyhow::{Context, Result, ensure};
use cudarc::driver::sys as cu;
use std::collections::HashMap;
use std::path::Path;

/// the target layers whose attention-side mixer inputs are the drafter's features
pub const TAPS: [usize; 5] = [20, 24, 28, 32, 36];
/// the drafter attention's sliding window: context positions a block row can see
pub const WINDOW: usize = 2048;
/// the block: the anchor and the proposals
pub const BLOCK: usize = 8;
/// proposals a forward makes
pub const DRAFTS: usize = BLOCK - 1;
const D: usize = 2048;
const NL: usize = 5;
const INTER: usize = 6144;
const RANK: usize = 256;
const TOPK: usize = 16;
const QKV: usize = 2560;
const KV: usize = NL * 512;
const SPLITS: usize = 64;
/// split-K GEMVs: at least this many blocks, at most this many slices
const MV_BLOCKS: usize = 512;
const MV_SMAX: usize = 16;
/// the attention's key chunks: 32 slots each, then the block's rows (DF2_NCH)
const ACH: usize = WINDOW / 32 + 1;
/// context rows per batched ingest pass (its scratch)
const ING: usize = 256;
const EPS: f32 = 1e-6;
/// `<|MASK|>` (dflash_config.mask_token_id)
pub const MASK: u32 = 248077;

/// QW_DF2_Q8=1 (default): the drafter's large matrices (q | k | v, o, gate | up, down, fc, the context's k | v) as
/// Q8_0 (`DraftTarget::draft_q8`; drafts may differ from the BF16 weights', the output cannot), run split over k as the
/// BF16 ones (`df2_mv8`); QW_DF2_Q8=gemv: through the target's tensor-core q8r GEMV instead; QW_DF2_Q8=0 / bf16: BF16
/// as published. 0: BF16, 1: df2_mv8, 2: the target's GEMV
pub fn q8_mode() -> u8 {
    match std::env::var("QW_DF2_Q8").as_deref() {
        Ok("0" | "bf16") => 0,
        Ok("gemv") => 2,
        _ => 1,
    }
}

/// QW_DF2_OPT=1 (default): DFlash2 quick-win bundle (precomputed inv_freq + pre-PDL sincos in df2_ctx_kv_opt /
/// df2_attn_prep_opt, empty-chunk early exit in df2_attn_part_opt, padded df2_head via QW_DF2_HEAD_PAD, DFlash2::warm).
pub fn df2_opt() -> bool {
    !std::env::var("QW_DF2_OPT").is_ok_and(|v| v == "0")
}

/// QW_DF2_HOST_CB=1 (opt-in, default off): DFlash2 selector codebooks (pcb, scb: 254.3 MB total) in pinned host RAM
/// accessed via zero-copy device pointer. Default off keeps codebooks in VRAM (~3-4% faster decode).
pub fn df2_host_cb() -> bool {
    std::env::var("QW_DF2_HOST_CB").is_ok_and(|v| v == "1")
}

/// What the drafter needs from the target model (implemented by `QwenGpu`)
pub trait DraftTarget {
    fn gpu(&self) -> &Gpu;
    /// token embedding rows f32 [toks][dim]
    fn embed_rows(&self, toks: &[u32], out: &mut [f32]) -> Result<()>;
    /// the output head on f32 rows [rows][dim] at x into f32 logits [rows][head_stride] at y (on the stream; capturable)
    fn head_rows(&self, x: u64, y: u64, rows: usize) -> Result<()>;
    /// row stride (in floats) written by `head_rows` (>= logical vocab)
    fn head_stride(&self, fallback: usize) -> usize {
        fallback
    }
    /// a BF16 matrix (bits [rows][cols]) as Q8_0 with the target's GEMV for it
    fn draft_q8(&self, w: &[u16], rows: usize, cols: usize, label: &str) -> Result<DraftQ8>;
}

impl DraftTarget for super::gpu::QwenGpu<'_> {
    fn gpu(&self) -> &Gpu {
        &self.g
    }
    fn embed_rows(&self, toks: &[u32], out: &mut [f32]) -> Result<()> {
        super::gpu::QwenGpu::embed_rows(self, toks, out)
    }
    fn head_rows(&self, x: u64, y: u64, rows: usize) -> Result<()> {
        super::gpu::QwenGpu::head_rows(self, x, y, rows)
    }
    fn head_stride(&self, _fallback: usize) -> usize {
        super::gpu::QwenGpu::head_rows_stride(self)
    }
    fn draft_q8(&self, w: &[u16], rows: usize, cols: usize, label: &str) -> Result<DraftQ8> {
        super::gpu::QwenGpu::draft_q8(self, w, rows, cols, label)
    }
}

/// a large matrix: BF16 (df2_mv, split over k) or Q8_0 (`q8_mode`: df2_mv8 split over k, or the target's GEMV)
enum Mat {
    Bf(Buf),
    Q8(DraftQ8, bool),
}

/// selector codebook storage: device VRAM or pinned host RAM via zero-copy device pointer (QW_DF2_HOST_CB)
enum Cb {
    Gpu(Buf),
    Host(#[allow(dead_code)] HostBuf, u64),
}

impl Cb {
    fn ptr(&self) -> u64 {
        match self {
            Cb::Gpu(b) => b.ptr,
            Cb::Host(_, p) => *p,
        }
    }
}

struct Layer {
    in_norm: Buf,
    post_norm: Buf,
    /// the convolutions' kernel projections bf16 [512][D] and base kernels f32 [2 sides][2 taps][D]
    akp: Buf,
    abase: Buf,
    mkp: Buf,
    mbase: Buf,
    /// q | k | v [2560][D]; the head norms f32 [128]
    qkv: Mat,
    qn: Buf,
    kn: Buf,
    o: Mat,
    /// gate | up [12288][D]; down [D][6144]
    gu: Mat,
    down: Mat,
}

pub struct DFlash2 {
    k: HashMap<&'static str, Kernel>,
    layers: Vec<Layer>,
    /// fc [D][5 D] and f16 (the batched ingest's cuBLAS); hidden_norm, norm f32
    fc: Mat,
    fc16: Buf,
    hnorm: Buf,
    norm: Buf,
    /// every layer's k | v projection [5][512][D] and f16 (the context's K / V in one product), their k norms
    kv_all: Mat,
    kv16: Buf,
    kn_all: Buf,
    hproj: Buf,
    pcb: Cb,
    scb: Cb,
    /// the head's rows (the draft vocabulary's, or the whole vocabulary) and their token ids (None: the identity)
    vocab: usize,
    /// row stride (in floats) written by `t.head_rows` (>= vocab; padded to a multiple of 16 when QW_DF2_HEAD_PAD != 0)
    head_ld: usize,
    /// QW_DF2_OPT: dispatch optimized df2_{ctx_kv,attn_prep,attn_part}_opt kernels and warm-up
    opt: bool,
    ids: Option<Buf>,
    /// the ring: K / V f16 [5 layers][2][WINDOW][128] (K normed and roped), the position of each slot (-1: empty)
    kr: Buf,
    vr: Buf,
    rpos: Buf,
    /// [anchor, its position, rows to ingest, their first position]: the graph's (`draft`) and the flush's
    ctl: Buf,
    ctl2: Buf,
    /// the block's rows f32 [8][D] (row 0 the anchor's embedding; rows 1..7 the mask's, from `mask`)
    h: Buf,
    mask: Buf,
    x: Buf,
    xc: Buf,
    dynk: Buf,
    qkv_o: Buf,
    att: Buf,
    y: Buf,
    gu_o: Buf,
    act: Buf,
    hid: Buf,
    logits: Buf,
    tkv: Buf,
    tki: Buf,
    uv: Buf,
    ui: Buf,
    hp: Buf,
    /// the selector's transition scores f32 [1 + 6 * 16][16] (df2_sel_score)
    sels: Buf,
    out_dev: Buf,
    /// the attention's queries f32 [16][8][128], the block's own K / V f16 [2][8][128], the key chunks' partials
    qs: Buf,
    bkb: Buf,
    bvb: Buf,
    apart: Buf,
    /// the selector projection's split-K slices f32 [16][8][256] (the other GEMVs' slices go to their outputs, which the
    /// consumers add in order)
    mvp: Buf,
    /// the selector projection's branch: fork, join
    ev: [Event; 2],
    fc_o: Buf,
    th: Buf,
    th16: Buf,
    kv_o: Buf,
    /// the target's taps: the last verify window's rows f32 [MAXT][5][D] and the last prefill's rows f16 [WINDOW][5][D]
    pub taps_v: Buf,
    pub taps_p: Buf,
    /// pinned: ctl ints then the anchor's embedding row; the drafts (tokens, then probabilities' bits)
    host: HostBuf,
    hout: HostBuf,
    graph: Option<cu::CUgraphExec>,
    /// the committed rows of taps_v not yet in the ring (first position, rows): the next draft's graph takes them
    pending: Option<(usize, usize)>,
    /// the token history the ring follows: every ring entry's position q < hist.len(), made from hist[..=q]
    hist: Vec<u32>,
    out: [(u32, f32); DRAFTS],
    vram: usize,
    /// a debug record of every draft (qwen-gen QW_DF2_DUMP): per round the anchor, its position, the 7 tokens and the 7
    /// probabilities' bits, u32 little-endian
    pub dump: Option<std::io::BufWriter<std::fs::File>>,
}

/// A safetensors file's tensors (dtype, shape, offset, bytes), memory-mapped to avoid a full-file copy
struct St {
    data: memmap2::Mmap,
    idx: HashMap<String, (String, Vec<usize>, usize, usize)>,
}

impl St {
    fn open(path: &Path) -> Result<St> {
        let f = std::fs::File::open(path).with_context(|| format!("open {}", path.display()))?;
        let data = unsafe { memmap2::Mmap::map(&f) }.with_context(|| format!("mmap {}", path.display()))?;
        ensure!(data.len() > 8, "{}: not a safetensors file", path.display());
        let n = u64::from_le_bytes(data[..8].try_into().unwrap()) as usize;
        ensure!(8 + n <= data.len(), "{}: truncated safetensors header", path.display());
        let h: serde_json::Value = serde_json::from_slice(&data[8..8 + n]).context("safetensors header")?;
        let mut idx = HashMap::new();
        for (k, v) in h.as_object().context("safetensors header: not an object")? {
            if k == "__metadata__" {
                continue;
            }
            let dt = v["dtype"].as_str().context("dtype")?.to_string();
            let shape: Vec<usize> = v["shape"].as_array().context("shape")?.iter().map(|x| x.as_u64().unwrap_or(0) as usize).collect();
            let off = v["data_offsets"].as_array().context("data_offsets")?;
            let (a, b) = (off[0].as_u64().unwrap_or(0) as usize, off[1].as_u64().unwrap_or(0) as usize);
            idx.insert(k.clone(), (dt, shape, 8 + n + a, b - a));
        }
        Ok(St { data, idx })
    }

    /// a BF16 tensor's bits, checking its element count (the file's offsets need not be 2-aligned)
    fn bf16(&self, name: &str, elems: usize) -> Result<Vec<u16>> {
        let (dt, shape, off, len) = self.idx.get(name).with_context(|| format!("drafter: no tensor {name}"))?;
        ensure!(dt == "BF16", "drafter: {name} is {dt}, not BF16");
        ensure!(shape.iter().product::<usize>() == elems && *len == 2 * elems, "drafter: {name} has shape {shape:?}, {elems} values expected");
        Ok(self.data[*off..*off + *len].chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect())
    }

    fn f32(&self, name: &str, elems: usize) -> Result<Vec<f32>> {
        Ok(self.bf16(name, elems)?.into_iter().map(|b| half::bf16::from_bits(b).to_f32()).collect())
    }
}

/// bf16 bits to f16 bits (parallelized across rayon pool)
fn to_f16(v: &[u16]) -> Vec<u16> {
    use rayon::prelude::*;
    v.par_iter().map(|&b| half::f16::from_f32(half::bf16::from_bits(b).to_f32()).to_bits()).collect()
}

impl DFlash2 {
    /// The drafter of `path` (its model.safetensors, or a directory holding it) for a target of `vocab` tokens and
    /// verify windows of at most `maxt` rows; `ids`: the draft vocabulary the target's `head_rows` gives (its
    /// `set_draft_head`), None: the whole vocabulary
    pub fn load(t: &impl DraftTarget, path: &Path, vocab: usize, maxt: usize, ids: Option<&[u32]>) -> Result<DFlash2> {
        let g = t.gpu();
        let file = if path.is_dir() { path.join("model.safetensors") } else { path.to_path_buf() };
        let st = St::open(&file)?;
        let mut vram = 0usize;
        let mut up = |bytes: &[u8]| -> Result<Buf> {
            vram += bytes.len();
            g.upload(bytes)
        };
        let b16 = |v: &[u16]| unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 2) }.to_vec();
        let q8 = q8_mode();
        let mut vq = 0usize;
        let mut mat = |v: &[u16], rows: usize, cols: usize, label: &str| -> Result<Mat> {
            if q8 > 0 {
                let m = t.draft_q8(v, rows, cols, label)?;
                vq += m.bytes();
                Ok(Mat::Q8(m, q8 == 2))
            } else {
                vq += v.len() * 2;
                Ok(Mat::Bf(g.upload(&b16(v))?))
            }
        };
        let b32 = |v: &[f32]| unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }.to_vec();
        let mut layers = Vec::with_capacity(NL);
        let mut kv_all: Vec<u16> = Vec::with_capacity(KV * D);
        let mut kn_all: Vec<f32> = Vec::with_capacity(NL * 128);
        for l in 0..NL {
            let p = |s: &str| format!("layers.{l}.{s}");
            let mut qkv = st.bf16(&p("self_attn.q_proj.weight"), D * D)?;
            let kw = st.bf16(&p("self_attn.k_proj.weight"), 256 * D)?;
            let vw = st.bf16(&p("self_attn.v_proj.weight"), 256 * D)?;
            kv_all.extend_from_slice(&kw);
            kv_all.extend_from_slice(&vw);
            qkv.extend(kw);
            qkv.extend(vw);
            let mut gu = st.bf16(&p("mlp.gate_proj.weight"), INTER * D)?;
            gu.extend(st.bf16(&p("mlp.up_proj.weight"), INTER * D)?);
            let kn = st.f32(&p("self_attn.k_norm.weight"), 128)?;
            kn_all.extend_from_slice(&kn);
            layers.push(Layer {
                in_norm: up(&b32(&st.f32(&p("input_layernorm.weight"), D)?))?,
                post_norm: up(&b32(&st.f32(&p("post_attention_layernorm.weight"), D)?))?,
                akp: up(&b16(&st.bf16(&p("attention_conv.kernel_projection.weight"), 512 * D)?))?,
                abase: up(&b32(&st.f32(&p("attention_conv.base_kernel"), 4 * D)?))?,
                mkp: up(&b16(&st.bf16(&p("mlp_conv.kernel_projection.weight"), 512 * D)?))?,
                mbase: up(&b32(&st.f32(&p("mlp_conv.base_kernel"), 4 * D)?))?,
                qkv: mat(&qkv, QKV, D, "dflash2 qkv")?,
                qn: up(&b32(&st.f32(&p("self_attn.q_norm.weight"), 128)?))?,
                kn: up(&b32(&kn))?,
                o: mat(&st.bf16(&p("self_attn.o_proj.weight"), D * D)?, D, D, "dflash2 o_proj")?,
                gu: mat(&gu, 2 * INTER, D, "dflash2 gate | up")?,
                down: mat(&st.bf16(&p("mlp.down_proj.weight"), D * INTER)?, D, INTER, "dflash2 down_proj")?,
            });
        }
        let fcw = st.bf16("fc.weight", D * NL * D)?;
        let fc = mat(&fcw, D, NL * D, "dflash2 fc")?;
        let fc16 = up(&b16(&to_f16(&fcw)))?;
        let kv = mat(&kv_all, KV, D, "dflash2 k | v")?;
        let kv16 = up(&b16(&to_f16(&kv_all)))?;
        let kn_all = up(&b32(&kn_all))?;
        let hproj = up(&b16(&st.bf16("candidate_selector.hidden_projection.weight", RANK * D)?))?;
        let host_cb = df2_host_cb();
        let mut load_cb = |name: &str| -> Result<Cb> {
            let v = st.bf16(name, vocab * RANK)?;
            let bytes = b16(&v);
            if host_cb {
                let mut hb = HostBuf::new(bytes.len())?;
                hb.as_mut_slice::<u8>()[..bytes.len()].copy_from_slice(&bytes);
                let ptr = hb.dev_ptr(g)?;
                Ok(Cb::Host(hb, ptr))
            } else {
                Ok(Cb::Gpu(up(&bytes)?))
            }
        };
        let pcb = load_cb("candidate_selector.predecessor_codebook")?;
        let scb = load_cb("candidate_selector.successor_codebook")?;
        let hnorm = up(&b32(&st.f32("hidden_norm.weight", D)?))?;
        let norm = up(&b32(&st.f32("norm.weight", D)?))?;
        drop(st);
        vram += vq;
        let mut alloc = |bytes: usize| -> Result<Buf> {
            vram += bytes;
            g.alloc(bytes)
        };
        let kr = alloc(NL * 2 * WINDOW * 128 * 2)?;
        let vr = alloc(NL * 2 * WINDOW * 128 * 2)?;
        let rpos = alloc(WINDOW * 4)?;
        let ctl = alloc(16)?;
        let ctl2 = alloc(16)?;
        let h = alloc(BLOCK * D * 4)?;
        let mask = alloc(DRAFTS * D * 4)?;
        let x = alloc(BLOCK * D * 4)?;
        let xc = alloc(BLOCK * D * 4)?;
        let dynk = alloc(MV_SMAX * BLOCK * 512 * 4)?;
        let qkv_o = alloc(MV_SMAX * BLOCK * QKV * 4)?;
        let att = alloc(BLOCK * D * 4)?;
        let y = alloc(MV_SMAX * BLOCK * D * 4)?;
        let gu_o = alloc(BLOCK * 2 * INTER * 4)?;
        let act = alloc(BLOCK * INTER * 4)?;
        let hid = alloc(DRAFTS * D * 4)?;
        let nh = ids.map_or(vocab, |v| v.len());
        let head_ld = t.head_stride(nh);
        ensure!(head_ld >= nh, "dflash2: head stride {head_ld} < vocab {nh}");
        let logits = alloc(DRAFTS * head_ld * 4)?;
        let tkv = alloc(DRAFTS * SPLITS * TOPK * 4)?;
        let tki = alloc(DRAFTS * SPLITS * TOPK * 4)?;
        let uv = alloc(DRAFTS * TOPK * 4)?;
        let ui = alloc(DRAFTS * TOPK * 4)?;
        let hp = alloc(DRAFTS * RANK * 4)?;
        let sels = alloc((1 + (DRAFTS - 1) * TOPK) * TOPK * 4)?;
        let out_dev = alloc(2 * DRAFTS * 4)?;
        let qs = alloc(16 * BLOCK * 128 * 4)?;
        let bkb = alloc(2 * BLOCK * 128 * 2)?;
        let bvb = alloc(2 * BLOCK * 128 * 2)?;
        let apart = alloc(ACH * 16 * BLOCK * 130 * 4)?;
        let mvp = alloc(MV_SMAX * BLOCK * RANK * 4)?;
        let fc_o = alloc(ING * D * 4)?;
        let th = alloc(BLOCK * D * 4)?;
        let th16 = alloc(ING * D * 2)?;
        let kv_o = alloc(ING * KV * 4)?;
        let taps_v = alloc(maxt.max(BLOCK) * NL * D * 4)?;
        let taps_p = alloc(WINDOW * NL * D * 2)?;
        let mut k = HashMap::new();
        for n in [
            "df2_rmsnorm", "df2_rmsnorm16", "df2_conv_in", "df2_conv_out_norm", "df2_swiglu", "df2_ctx_kv", "df2_ctx_kv_opt",
            "df2_ring_cut", "df2_attn_prep", "df2_attn_prep_opt", "df2_attn_part", "df2_attn_part_opt", "df2_attn_combine",
            "df2_topk_a", "df2_topk_a_strided", "df2_topk_b", "df2_sel_score", "df2_select", "df2_mv", "df2_mv8", "df2_sum_parts",
        ] {
            k.insert(n, g.kernel(n)?);
        }
        let opt = df2_opt();
        // the mask rows, once
        let mut mrow = vec![0f32; D];
        t.embed_rows(&[MASK], &mut mrow)?;
        let mrows: Vec<f32> = (0..DRAFTS).flat_map(|_| mrow.iter().copied()).collect();
        g.htod_sync(mask.ptr, &mrows)?;
        g.memset_u32(rpos.ptr, u32::MAX, WINDOW)?;
        g.sync()?;
        Ok(DFlash2 {
            k,
            layers,
            fc,
            fc16,
            hnorm,
            norm,
            kv_all: kv,
            kv16,
            kn_all,
            hproj,
            pcb,
            scb,
            vocab: nh,
            head_ld,
            opt,
            ids: match ids {
                Some(v) => Some(g.upload(v)?),
                None => None,
            },
            kr,
            vr,
            rpos,
            ctl,
            ctl2,
            h,
            mask,
            x,
            xc,
            dynk,
            qkv_o,
            att,
            y,
            gu_o,
            act,
            hid,
            logits,
            tkv,
            tki,
            uv,
            ui,
            hp,
            sels,
            out_dev,
            qs,
            bkb,
            bvb,
            apart,
            mvp,
            ev: [g.event()?, g.event()?],
            fc_o,
            th,
            th16,
            kv_o,
            taps_v,
            taps_p,
            host: HostBuf::new(16 + D * 4)?,
            hout: HostBuf::new(2 * DRAFTS * 4)?,
            graph: None,
            pending: None,
            hist: Vec::new(),
            out: [(0, 0.0); DRAFTS],
            vram,
            dump: None,
        })
    }

    pub fn vram_bytes(&self) -> usize {
        self.vram
    }

    fn launch(&self, g: &Gpu, name: &str, grid: (u32, u32, u32), block: u32, args: &[Arg]) -> Result<()> {
        g.launch(*self.k.get(name).with_context(|| format!("kernel {name} not loaded"))?, grid, block, 0, args)
    }

    /// x [t][k] f32 . w [rows][k]^T (bf16), t <= 8, split over k into S slices (the fewest giving at least MV_BLOCKS
    /// blocks): slice s's [t][rows] at part + s [8][rows] (S = 1: the product). Returns S; the consumers add the slices
    /// in order (df2_sum)
    /// the slices of a split-K GEMV of `rows` x `k` (the fewest giving at least MV_BLOCKS blocks), checked against its
    /// output buffer and its consumers
    fn splits(rows: usize, k: usize, part: &Buf) -> Result<usize> {
        let valid = || [1usize, 2, 4, 8, MV_SMAX].into_iter().filter(|&s| k % (64 * s) == 0);
        let sp = valid().find(|&s| rows / 16 * s >= MV_BLOCKS).or_else(|| valid().last()).unwrap_or(1);
        ensure!(sp * BLOCK * rows * 4 <= part.bytes, "dflash2: a {rows}-row GEMV in {sp} slices past its buffer");
        // the consumers' df2_sum: at most DF2_S4 slices but of the convolutions' kernel projections (512 rows; DF2_S16) and
        // the selector projection (df2_sum_parts)
        ensure!(sp <= 4 || rows == 512 || rows == RANK, "dflash2: a {rows}-row GEMV in {sp} slices, past its consumer's");
        Ok(sp)
    }

    /// x [t][k] f32 . w [rows][k]^T (bf16), t <= 8, split over k into S slices (`splits`): slice s's [t][rows] at part +
    /// s [8][rows] (S = 1: the product). Returns S; the consumers add the slices in order (df2_sum)
    fn mv(&self, g: &Gpu, w: u64, x: u64, part: &Buf, rows: usize, k: usize, t: usize) -> Result<i32> {
        let sp = Self::splits(rows, k, part)?;
        self.launch(g, "df2_mv", ((rows / 16) as u32, sp as u32, 1), 256, &[Arg::P(w), Arg::I(k as i32), Arg::P(x), Arg::I(k as i32), Arg::P(part.ptr), Arg::I(rows as i32), Arg::I((k / sp) as i32), Arg::I(t as i32)])?;
        Ok(sp as i32)
    }

    /// `mv` through a large matrix of either kind (Q8_0: df2_mv8 the same way, or the target's GEMV in one slice)
    fn mm(&self, g: &Gpu, w: &Mat, x: u64, part: &Buf, rows: usize, k: usize, t: usize) -> Result<i32> {
        match w {
            Mat::Bf(b) => self.mv(g, b.ptr, x, part, rows, k, t),
            Mat::Q8(q, true) => {
                q.launch(g, x, part.ptr, t)?;
                Ok(1)
            }
            Mat::Q8(q, false) => {
                let sp = Self::splits(rows, k, part)?;
                let (qp, dp) = q.ptrs()?;
                self.launch(g, "df2_mv8", ((rows / 16) as u32, sp as u32, 1), 256, &[Arg::P(qp), Arg::P(dp), Arg::I(k as i32), Arg::P(x), Arg::I(k as i32), Arg::P(part.ptr), Arg::I(rows as i32), Arg::I((k / sp) as i32), Arg::I(t as i32)])?;
                Ok(sp as i32)
            }
        }
    }

    fn ring_cut(&self, g: &Gpu, from: usize) -> Result<()> {
        self.launch(g, "df2_ring_cut", ((WINDOW / 256) as u32, 1, 1), 256, &[Arg::P(self.rpos.ptr), Arg::I(from as i32)])
    }

    /// The target holds the context `ctx[..pos]` (a new prompt, or a conversation resumed from a snapshot): ring entries
    /// of positions from the first that differs from the history, or from `pos` on (the feed makes them again), go
    pub fn align(&mut self, g: &Gpu, ctx: &[u32], pos: usize) -> Result<()> {
        let n = self.hist.len().min(pos).min(ctx.len());
        let f = self.hist[..n].iter().zip(&ctx[..n]).position(|(a, b)| a != b).unwrap_or(n);
        if f < self.hist.len() {
            self.flush(g)?;
            self.hist.truncate(f);
            self.ring_cut(g, f)?;
        }
        Ok(())
    }

    /// The history for rows at positions p0 .. p0 + toks.len() about to enter the ring: positions between the history's
    /// end and p0 (not fed through the drafter) are taken from `ctx`; rows of positions already in it replace them
    fn record(&mut self, g: &Gpu, p0: usize, toks: &[u32], ctx: Option<&[u32]>) -> Result<()> {
        if p0 < self.hist.len() {
            self.hist.truncate(p0);
            self.ring_cut(g, p0)?;
        } else if p0 > self.hist.len() {
            let c = ctx.context("dflash2: rows past the history's end and no context for the gap")?;
            ensure!(c.len() >= p0, "dflash2: a context of {} tokens for rows at {p0}", c.len());
            self.hist.extend_from_slice(&c[self.hist.len()..p0]);
        }
        self.hist.extend_from_slice(toks);
        Ok(())
    }

    /// The last verify window's first `toks.len()` rows (positions p0 ..; their tokens `toks`) go into the ring with the
    /// next draft (or `flush`)
    pub fn commit_rows(&mut self, g: &Gpu, p0: usize, toks: &[u32], ctx: Option<&[u32]>) -> Result<()> {
        ensure!(self.pending.is_none(), "dflash2: rows already pending");
        self.record(g, p0, toks, ctx)?;
        self.pending = Some((p0, toks.len()));
        Ok(())
    }

    /// the ingest of `n` (<= 8) rows of taps_v as ctl's [2], [3] say (graph or flush)
    fn ingest_small(&self, g: &Gpu, ctl: u64) -> Result<()> {
        let s = self.mm(g, &self.fc, self.taps_v.ptr, &self.fc_o, D, NL * D, BLOCK)?;
        self.launch(g, "df2_rmsnorm", (BLOCK as u32, 1, 1), 256, &[Arg::P(self.fc_o.ptr), Arg::I(s), Arg::P(self.hnorm.ptr), Arg::P(self.th.ptr), Arg::I(D as i32), Arg::F(EPS), Arg::P(ctl)])?;
        let s = self.mm(g, &self.kv_all, self.th.ptr, &self.kv_o, KV, D, BLOCK)?;
        let k_kv = if self.opt { "df2_ctx_kv_opt" } else { "df2_ctx_kv" };
        self.launch(g, k_kv, (BLOCK as u32, NL as u32, 1), 64, &[Arg::P(self.kv_o.ptr), Arg::I(s), Arg::P(self.kn_all.ptr), Arg::P(self.kr.ptr), Arg::P(self.vr.ptr), Arg::P(self.rpos.ptr), Arg::I(0), Arg::F(EPS), Arg::P(ctl)])
    }

    /// The pending rows into the ring now (before the verify that would overwrite them)
    pub fn flush(&mut self, g: &Gpu) -> Result<()> {
        if let Some((p0, n)) = self.pending.take() {
            g.htod_sync(self.ctl2.ptr, &[0i32, 0, n as i32, p0 as i32])?;
            self.ingest_small(g, self.ctl2.ptr)?;
        }
        Ok(())
    }

    /// The last batched prefill's tap rows (taps_p: positions p0 .. p0 + rows, the prefill's last ones; `ctx` the
    /// context from position 0) into the ring
    pub fn ingest_prefill(&mut self, g: &Gpu, rows: usize, p0: usize, ctx: &[u32]) -> Result<()> {
        self.flush(g)?;
        ensure!(rows <= WINDOW && ctx.len() >= p0 + rows, "dflash2: {rows} prefill rows at {p0} of a {}-token context", ctx.len());
        self.record(g, p0, &ctx[p0..p0 + rows], Some(ctx))?;
        let k_kv = if self.opt { "df2_ctx_kv_opt" } else { "df2_ctx_kv" };
        let mut r = 0;
        while r < rows {
            let n = ING.min(rows - r);
            g.gemm_f16(self.taps_p.ptr + (r * NL * D * 2) as u64, self.fc16.ptr, self.fc_o.ptr, n, NL * D, D, D)?;
            self.launch(g, "df2_rmsnorm16", (n as u32, 1, 1), 256, &[Arg::P(self.fc_o.ptr), Arg::P(self.hnorm.ptr), Arg::P(self.th16.ptr), Arg::I(D as i32), Arg::F(EPS)])?;
            g.gemm_f16(self.th16.ptr, self.kv16.ptr, self.kv_o.ptr, n, D, KV, KV)?;
            self.launch(g, k_kv, (n as u32, NL as u32, 1), 64, &[Arg::P(self.kv_o.ptr), Arg::I(1), Arg::P(self.kn_all.ptr), Arg::P(self.kr.ptr), Arg::P(self.vr.ptr), Arg::P(self.rpos.ptr), Arg::I((p0 + r) as i32), Arg::F(EPS), Arg::P(0)])?;
            r += n;
        }
        Ok(())
    }

    /// the graph's work: the pending rows into the ring, the forward, the head, the top 16, the selector
    fn body(&self, t: &dyn DraftTarget) -> Result<()> {
        let g = t.gpu();
        let (b, d) = (BLOCK as u32, D as i32);
        let dg = (D / 256) as u32;
        self.ingest_small(g, self.ctl.ptr)?;
        g.dtod(self.h.ptr + (D * 4) as u64, self.mask.ptr, DRAFTS * D * 4)?;
        self.launch(g, "df2_rmsnorm", (b, 1, 1), 256, &[Arg::P(self.h.ptr), Arg::I(1), Arg::P(self.layers[0].in_norm.ptr), Arg::P(self.x.ptr), Arg::I(d), Arg::F(EPS), Arg::P(0)])?;
        for (l, ly) in self.layers.iter().enumerate() {
            let ring = (l * 2 * WINDOW * 128 * 2) as u64;
            // attention (its input normed in x): the input convolution, q | k | v, the block attention, o, the output
            // convolution and the MLP's norm
            let sd = self.mv(g, ly.akp.ptr, self.x.ptr, &self.dynk, 512, D, BLOCK)?;
            self.launch(g, "df2_conv_in", (dg, b, 1), 256, &[Arg::P(self.x.ptr), Arg::P(self.dynk.ptr), Arg::I(sd), Arg::P(ly.abase.ptr), Arg::P(self.xc.ptr), Arg::I(d)])?;
            let s = self.mm(g, &ly.qkv, self.xc.ptr, &self.qkv_o, QKV, D, BLOCK)?;
            let k_prep = if self.opt { "df2_attn_prep_opt" } else { "df2_attn_prep" };
            let k_part = if self.opt { "df2_attn_part_opt" } else { "df2_attn_part" };
            self.launch(g, k_prep, (b, 18, 1), 32, &[Arg::P(self.qkv_o.ptr), Arg::I(s), Arg::P(ly.qn.ptr), Arg::P(ly.kn.ptr), Arg::P(self.ctl.ptr), Arg::P(self.qs.ptr), Arg::P(self.bkb.ptr), Arg::P(self.bvb.ptr), Arg::F(EPS)])?;
            self.launch(g, k_part, (2, ACH as u32, 1), 256, &[Arg::P(self.qs.ptr), Arg::P(self.kr.ptr + ring), Arg::P(self.vr.ptr + ring), Arg::P(self.rpos.ptr), Arg::P(self.bkb.ptr), Arg::P(self.bvb.ptr), Arg::P(self.ctl.ptr), Arg::P(self.apart.ptr)])?;
            self.launch(g, "df2_attn_combine", (16, b, 1), 128, &[Arg::P(self.apart.ptr), Arg::P(self.att.ptr)])?;
            let s = self.mm(g, &ly.o, self.att.ptr, &self.y, D, D, BLOCK)?;
            self.launch(g, "df2_conv_out_norm", (b, 1, 1), 256, &[Arg::P(self.y.ptr), Arg::I(s), Arg::P(self.dynk.ptr), Arg::I(sd), Arg::P(ly.abase.ptr + (2 * D * 4) as u64), Arg::P(self.h.ptr), Arg::P(ly.post_norm.ptr), Arg::P(self.x.ptr), Arg::I(0), Arg::I(d), Arg::F(EPS)])?;
            // MLP the same way; its output convolution then the next layer's norm, or the final norm of the proposal
            // rows (into hid)
            let sd = self.mv(g, ly.mkp.ptr, self.x.ptr, &self.dynk, 512, D, BLOCK)?;
            self.launch(g, "df2_conv_in", (dg, b, 1), 256, &[Arg::P(self.x.ptr), Arg::P(self.dynk.ptr), Arg::I(sd), Arg::P(ly.mbase.ptr), Arg::P(self.xc.ptr), Arg::I(d)])?;
            ensure!(self.mm(g, &ly.gu, self.xc.ptr, &self.gu_o, 2 * INTER, D, BLOCK)? == 1, "dflash2: the gate | up GEMV split");
            self.launch(g, "df2_swiglu", ((INTER / 256) as u32, b, 1), 256, &[Arg::P(self.gu_o.ptr), Arg::P(self.act.ptr), Arg::I(INTER as i32)])?;
            let s = self.mm(g, &ly.down, self.act.ptr, &self.y, D, INTER, BLOCK)?;
            let (nw, out, r0) = match self.layers.get(l + 1) {
                Some(nx) => (nx.in_norm.ptr, self.x.ptr, 0),
                None => (self.norm.ptr, self.hid.ptr, 1),
            };
            self.launch(g, "df2_conv_out_norm", (b, 1, 1), 256, &[Arg::P(self.y.ptr), Arg::I(s), Arg::P(self.dynk.ptr), Arg::I(sd), Arg::P(ly.mbase.ptr + (2 * D * 4) as u64), Arg::P(self.h.ptr), Arg::P(nw), Arg::P(out), Arg::I(r0), Arg::I(d), Arg::F(EPS)])?;
        }
        // the proposal rows: the selector's projection on a branch beside the target's head and the 16 best logits;
        // then every transition score and the selector's path
        g.record(self.ev[0], false)?;
        g.wait_aux(self.ev[0])?;
        g.set_aux(true);
        let r = (|| {
            let s = self.mv(g, self.hproj.ptr, self.hid.ptr, &self.mvp, RANK, D, DRAFTS)?;
            self.launch(g, "df2_sum_parts", (RANK.div_ceil(256) as u32, DRAFTS as u32, 1), 256, &[Arg::P(self.mvp.ptr), Arg::P(self.hp.ptr), Arg::I(RANK as i32), Arg::I(s)])
        })();
        g.set_aux(false);
        r?;
        g.record_aux(self.ev[1])?;
        t.head_rows(self.hid.ptr, self.logits.ptr, DRAFTS)?;
        if self.head_ld == self.vocab {
            self.launch(g, "df2_topk_a", (DRAFTS as u32, SPLITS as u32, 1), 256, &[Arg::P(self.logits.ptr), Arg::I(self.vocab as i32), Arg::P(self.tkv.ptr), Arg::P(self.tki.ptr)])?;
        } else {
            self.launch(g, "df2_topk_a_strided", (DRAFTS as u32, SPLITS as u32, 1), 256, &[Arg::P(self.logits.ptr), Arg::I(self.vocab as i32), Arg::I(self.head_ld as i32), Arg::P(self.tkv.ptr), Arg::P(self.tki.ptr)])?;
        }
        self.launch(g, "df2_topk_b", (DRAFTS as u32, 1, 1), 32, &[Arg::P(self.tkv.ptr), Arg::P(self.tki.ptr), Arg::I(SPLITS as i32), Arg::P(self.uv.ptr), Arg::P(self.ui.ptr)])?;
        g.wait(self.ev[1], false)?;
        let ids = self.ids.as_ref().map_or(0, |b| b.ptr);
        self.launch(g, "df2_sel_score", ((1 + (DRAFTS - 1) * TOPK) as u32, 1, 1), 256, &[Arg::P(self.uv.ptr), Arg::P(self.ui.ptr), Arg::P(ids), Arg::P(self.hp.ptr), Arg::P(self.pcb.ptr()), Arg::P(self.scb.ptr()), Arg::P(self.ctl.ptr), Arg::P(self.sels.ptr)])?;
        self.launch(g, "df2_select", (1, 1, 1), 256, &[Arg::P(self.sels.ptr), Arg::P(self.ui.ptr), Arg::P(ids), Arg::P(self.out_dev.ptr), Arg::I(DRAFTS as i32)])
    }

    /// Pre-capture the DFlash2 CUDA graph and warm cuBLAS ingest GEMMs at server load (`QW_WARM`), leaving the KV ring
    /// empty and identical to freshly-loaded state.
    pub fn warm(&mut self, t: &dyn DraftTarget) -> Result<()> {
        if !self.opt {
            return Ok(());
        }
        let g = t.gpu();
        if self.graph.is_none() {
            self.graph = Some(capture(g, || self.body(t))?);
        }
        // Warm cuBLAS f16 ingest GEMM heuristics on zeroed scratch rows, then reset the ring cleanly.
        g.memset(self.taps_p.ptr, ING * NL * D * 2)?;
        g.memset(self.th16.ptr, ING * D * 2)?;
        g.gemm_f16(self.taps_p.ptr, self.fc16.ptr, self.fc_o.ptr, ING, NL * D, D, D)?;
        g.gemm_f16(self.th16.ptr, self.kv16.ptr, self.kv_o.ptr, ING, D, KV, KV)?;
        g.memset_u32(self.rpos.ptr, u32::MAX, WINDOW)?;
        self.hist.clear();
        self.pending = None;
        g.sync()
    }

    /// The 7 proposals after the anchor `anchor` at position `pos` (the context: the ring's positions < pos, after the
    /// pending rows), each with the selector's probability of it among its 16 candidates. Synchronous.
    pub fn draft(&mut self, t: &dyn DraftTarget, anchor: u32, pos: usize) -> Result<&[(u32, f32); DRAFTS]> {
        let g = t.gpu();
        ensure!(pos == self.hist.len() || self.pending.is_some_and(|(p0, n)| p0 + n == pos), "dflash2: a draft at {pos}, the history ends at {}", self.hist.len());
        let (p0, n) = self.pending.take().unwrap_or((pos, 0));
        {
            let hs = self.host.as_mut_slice::<f32>();
            let (c, e) = hs.split_at_mut(4);
            for (i, v) in [anchor as i32, pos as i32, n as i32, p0 as i32].into_iter().enumerate() {
                c[i] = f32::from_bits(v as u32);
            }
            t.embed_rows(&[anchor], &mut e[..D])?;
        }
        let hs = self.host.as_slice::<f32>();
        g.htod(self.ctl.ptr, &hs[..4])?;
        g.htod(self.h.ptr, &hs[4..4 + D])?;
        if self.graph.is_none() {
            self.graph = Some(capture(g, || self.body(t))?);
        }
        g.bind();
        unsafe { check(cu::cuGraphLaunch(self.graph.unwrap(), g.stream), "cuGraphLaunch")? };
        g.dtoh(&mut self.hout.as_mut_slice::<u32>()[..2 * DRAFTS], self.out_dev.ptr)?;
        g.sync()?;
        let ho = self.hout.as_slice::<u32>();
        for i in 0..DRAFTS {
            self.out[i] = (ho[i], f32::from_bits(ho[DRAFTS + i]));
        }
        if let Some(w) = &mut self.dump {
            use std::io::Write;
            let rec: Vec<u8> = [anchor, pos as u32].iter().chain(&ho[..2 * DRAFTS]).flat_map(|v| v.to_le_bytes()).collect();
            w.write_all(&rec)?;
        }
        Ok(&self.out)
    }
}

fn capture(g: &Gpu, f: impl FnOnce() -> Result<()>) -> Result<cu::CUgraphExec> {
    g.bind();
    unsafe {
        check(cu::cuStreamBeginCapture_v2(g.stream, cu::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL), "cuStreamBeginCapture")?;
        let r = f();
        let mut graph = std::ptr::null_mut();
        let e = cu::cuStreamEndCapture(g.stream, &mut graph);
        r?;
        check(e, "cuStreamEndCapture")?;
        let mut exec = std::ptr::null_mut();
        let ie = cu::cuGraphInstantiateWithFlags(&mut exec, graph, 0);
        cu::cuGraphDestroy(graph);
        check(ie, "cuGraphInstantiate")?;
        Ok(exec)
    }
}

impl Drop for DFlash2 {
    fn drop(&mut self) {
        if let Some(e) = self.graph.take() {
            unsafe {
                cu::cuGraphExecDestroy(e);
            }
        }
    }
}
