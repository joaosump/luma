//! qwen4exp decode on one GPU. Dense weights in VRAM: Q6_K as q6.rs planes (lossless), Q8_0 repacked (int8 + f16
//! scales), F32 as BF16 when exactly representable (every F32 matrix of this GGUF is), BF16 as shipped; matrices that
//! share an input are concatenated into one GEMV (GDN qkv|z, attention q|k|v, indexer q|k, router|shared gate,
//! shared gate|up, ssm alpha|beta). Routed experts: a pinned host arena (all of them), the hottest in a VRAM store
//! (experts.rs fast kernels) and the rest on the CPU pool (hybrid.rs), or every one read zero-copy by exact f32
//! kernels (`Opts::exact`, the oracle path). PLE rows hashed and gathered on the CPU. Each token is one CUDA graph
//! (per-token values in the device parameter block `dp`), captured per attention mode (dense / QSA size bucket).

use super::hybrid::{self, ExpH};
use super::image::{self, QwenImage};
use super::{Config, PleTable, f32_tensor};
use crate::gguf::{GType, Gguf};
use crate::gpu::{Arg, Buf, Gpu, HostBuf, Kernel, check};
use anyhow::{Context, Result, bail, ensure};
use cudarc::driver::sys as cu;
use std::cell::RefCell;
use std::collections::HashMap;
use std::io::Write;
use std::sync::Arc;

enum WKind {
    /// q6.rs planes: buf = lo nibbles; (hi codes, sub-scales, super-scales)
    Q6 { hi: Buf, sc: Buf, d: Buf },
    /// Q8_0 repacked: buf = int8 [rows][cols]; d = f16 [rows][cols / 32]
    Q8 { d: Buf },
    F32,
    Bf16,
}

/// A dense matrix on the device: `rows` outputs of `cols` inputs.
pub struct QMat {
    buf: Buf,
    kind: WKind,
    pub rows: usize,
    pub cols: usize,
}

impl QMat {
    fn q8(&self) -> Result<(u64, u64)> {
        match &self.kind {
            WKind::Q8 { d } => Ok((self.buf.ptr, d.ptr)),
            _ => bail!("not a Q8_0 matrix"),
        }
    }
    fn bf16(&self) -> Result<u64> {
        match &self.kind {
            WKind::Bf16 => Ok(self.buf.ptr),
            _ => bail!("not a BF16 matrix"),
        }
    }
}

fn upload_raw(g: &Gpu, raw: &[u8], ty: GType, rows: usize, k: usize, label: &str) -> Result<QMat> {
    use rayon::prelude::*;
    let (buf, kind) = match ty {
        GType::Q6K => {
            let (mut lo, mut hi, mut sc, mut d) = (vec![0u8; rows * k / 2], vec![0u8; rows * k / 4], vec![0i8; rows * k / 16], vec![0u16; rows * k / 256]);
            let rb = ty.row_bytes(k);
            lo.par_chunks_mut(k / 2).zip(hi.par_chunks_mut(k / 4)).zip(sc.par_chunks_mut(k / 16)).zip(d.par_chunks_mut(k / 256)).enumerate().for_each(|(r, (((lo, hi), sc), d))| {
                crate::q6::from_q6k(&raw[r * rb..(r + 1) * rb], lo, hi, sc, d);
            });
            (g.upload(&lo)?, WKind::Q6 { hi: g.upload(&hi)?, sc: g.upload(&sc)?, d: g.upload(&d)? })
        }
        GType::Q8_0 => {
            let nb = rows * k / 32;
            let mut qs = vec![0u8; rows * k];
            let mut d = vec![0u8; nb * 2];
            for b in 0..nb {
                let blk = &raw[b * 34..b * 34 + 34];
                d[2 * b..2 * b + 2].copy_from_slice(&blk[..2]);
                qs[b * 32..b * 32 + 32].copy_from_slice(&blk[2..]);
            }
            (g.upload(&qs)?, WKind::Q8 { d: g.upload(&d)? })
        }
        GType::F32 => {
            let f: Vec<f32> = raw.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
            let h: Vec<half::bf16> = f.iter().map(|&x| half::bf16::from_f32(x)).collect();
            if f.iter().zip(&h).all(|(a, b)| b.to_f32() == *a) && k % 8 == 0 {
                (g.upload(&h)?, WKind::Bf16)
            } else {
                (g.upload(&f)?, WKind::F32)
            }
        }
        GType::BF16 => (g.upload(raw)?, WKind::Bf16),
        ty => bail!("{label}: no dense GPU path for {ty:?}"),
    };
    Ok(QMat { buf, kind, rows, cols: k })
}

/// [qwen35b-df2fast] A drafter's BF16 matrix as Q8_0 (`QwenGpu::draft_q8`) and the target's tensor-core q8r GEMV for
/// it: `launch` gives y [t][rows] f32 = W x [t][cols] f32 (t <= MAXT) on the current stream
pub struct DraftQ8 {
    m: QMat,
    k: Kernel,
    nks: u32,
}

impl DraftQ8 {
    /// device bytes (int8 values and f16 scales)
    pub fn bytes(&self) -> usize {
        self.m.rows * self.m.cols * 34 / 32
    }

    /// (int8 values [rows][cols], f16 scales [rows][cols / 32]) on the device
    pub fn ptrs(&self) -> Result<(u64, u64)> {
        self.m.q8()
    }

    pub fn launch(&self, g: &Gpu, x: u64, y: u64, t: usize) -> Result<()> {
        let (q, d) = self.m.q8()?;
        let (n, k) = (self.m.rows as i32, self.m.cols as i32);
        g.launch(self.k, ((self.m.rows / 16) as u32, 1, 1), 32 * self.nks, 0, &[Arg::P(q), Arg::P(x), Arg::P(y), Arg::I(n), Arg::I(k), Arg::I(t as i32), Arg::I(k), Arg::I(n), Arg::P(d)])
    }
}

/// Upload the row-wise concatenation of `names` (same type and input width): the first's rows, then the next's, ...
/// F32 goes up as BF16 when every value is exact in BF16.
fn upload_cat(g: &Gpu, gg: &Gguf, names: &[String]) -> Result<QMat> {
    let ts: Vec<_> = names.iter().map(|n| gg.get(n)).collect::<Result<_>>()?;
    let (ty, k) = (ts[0].ty, ts[0].row_len());
    for t in &ts {
        ensure!(t.ty == ty && t.row_len() == k, "{}: {:?} x {} does not concatenate with {} ({ty:?} x {k})", t.name, t.ty, t.row_len(), names[0]);
    }
    let rows: usize = ts.iter().map(|t| t.n_rows()).sum();
    let raw: Vec<u8> = if ts.len() == 1 { gg.bytes(ts[0]).to_vec() } else { ts.iter().flat_map(|t| gg.bytes(t).iter().copied()).collect() };
    for t in &ts {
        hybrid::release_file(gg, gg.bytes(t));
    }
    upload_raw(g, &raw, ty, rows, k, &names[0])
}

/// Upload a fused `ssm_beta_alpha.weight` (rows [beta | alpha]) swapped into Luma's [alpha | beta] order.
fn upload_beta_alpha_swapped(g: &Gpu, gg: &Gguf, name: &str, v_heads: usize) -> Result<QMat> {
    let t = gg.get(name)?;
    let (ty, k, rows) = (t.ty, t.row_len(), t.n_rows());
    ensure!(rows == 2 * v_heads, "{name}: expected {} rows, got {rows}", 2 * v_heads);
    let half = v_heads * ty.row_bytes(k);
    let src = gg.bytes(t);
    let mut raw = Vec::with_capacity(2 * half);
    raw.extend_from_slice(&src[half..2 * half]); // alpha first
    raw.extend_from_slice(&src[..half]);         // beta second
    hybrid::release_file(gg, src);
    upload_raw(g, &raw, ty, rows, k, name)
}

fn upload_mat(g: &Gpu, gg: &Gguf, name: &str) -> Result<QMat> {
    upload_cat(g, gg, &[name.to_string()])
}

fn upload_f32(g: &Gpu, gg: &Gguf, name: &str) -> Result<Buf> {
    let b = g.upload(&f32_tensor(gg, name)?)?;
    if let Ok(t) = gg.get(name) {
        hybrid::release_file(gg, gg.bytes(t));
    }
    Ok(b)
}

/// the hc mixer of one side of a layer (or the head's)
struct HcW {
    norm: Buf,
    /// Q8_0 [rank][hc dim] and [hc dim][rank]
    down: QMat,
    up: QMat,
    /// bf16 [hc][hc dim]
    inject: Option<QMat>,
}

impl HcW {
    fn load(g: &Gpu, gg: &Gguf, p: &str, inject: bool) -> Result<HcW> {
        let fused_name = format!("{p}_down_inject.weight");
        let (down, inj) = if inject && gg.tensors.contains_key(&fused_name) {
            let t = gg.get(&fused_name)?;
            let (ty, k, rows) = (t.ty, t.dims[0] as usize, t.n_rows());
            ensure!(rows > 4, "{fused_name}: expected >4 rows, got {rows}");
            let r_down = rows - 4;
            let rb = ty.row_bytes(k);
            let src = gg.bytes(t);
            let down = upload_raw(g, &src[..r_down * rb], ty, r_down, k, &fused_name)?;
            let mut inj_f32 = vec![0f32; 4 * k];
            for r in 0..4 {
                let row_raw = &src[(r_down + r) * rb..(r_down + r + 1) * rb];
                crate::formats::dequant_row(ty, row_raw, &mut inj_f32[r * k..(r + 1) * k]);
            }
            let inj_bf16: Vec<half::bf16> = inj_f32.iter().map(|&v| half::bf16::from_f32(v)).collect();
            hybrid::release_file(gg, src);
            let inj = QMat { buf: g.upload(&inj_bf16)?, kind: WKind::Bf16, rows: 4, cols: k };
            (down, Some(inj))
        } else {
            let down = upload_mat(g, gg, &format!("{p}_down.weight"))?;
            let inj = if inject { Some(upload_mat(g, gg, &format!("{p}_inject.weight"))?) } else { None };
            (down, inj)
        };
        let w = HcW {
            norm: upload_f32(g, gg, &format!("{p}_norm.weight"))?,
            down,
            up: upload_mat(g, gg, &format!("{p}_up.weight"))?,
            inject: inj,
        };
        w.down.q8()?;
        w.up.q8()?;
        if let Some(i) = &w.inject {
            i.bf16()?;
        }
        Ok(w)
    }
}

struct GdnW {
    /// attn_qkv | attn_gate (z)
    qkvz: QMat,
    /// ssm_alpha | ssm_beta
    ab: QMat,
    conv: Buf,
    dt: Buf,
    a: Buf,
    norm: Buf,
    out: QMat,
    /// state: conv [conv_dim][3], recurrent [v_heads][128][128]
    conv_st: Buf,
    s: Buf,
}

/// qw_gdn_verify's per-layer window buffers (the first conv state buffer is the layer's conv_st)
struct VGdn {
    cst1: Buf,
    /// pending raw inputs [QW_VMAX][conv_dim], double-buffered
    px: [Buf; 2],
    /// pending rows [QW_VMAX][k | delta | exp(g)]
    pend: Buf,
}

/// qwen_gdn.cuh QW_VMAX / per-token pending row width (k [d_inner] | delta [d_inner] | exp(g) [v_heads])
const QW_VMAX: usize = 16;
fn pend_tok(c: &Config) -> usize {
    2 * c.d_inner + c.v_heads
}

struct AttnW {
    /// attn_q | attn_k | attn_v
    qkv: QMat,
    /// indexer q_proj | k_proj
    idx: QMat,
    o: QMat,
    qn: Buf,
    kn: Buf,
    iqn: Buf,
    ikn: Buf,
    /// caches (qwen_attn.cuh layout): K, V [n_kv][cap][256] f16, or int8 with row scales ks, vs [n_kv][cap]; raw
    /// indexer keys f16 [cap][128]; block keys (pooled, normed, roped) f32 [128][cap / 4]
    kc: Buf,
    vc: Buf,
    ks: Option<Buf>,
    vs: Option<Buf>,
    kraw: Buf,
    kblk: Buf,
}

enum Mixer {
    Gdn(GdnW),
    Attn(AttnW),
}

/// routed expert matrices of one role: device address of expert 0, bytes per expert, type
#[derive(Clone, Copy)]
struct ExpT {
    base: u64,
    stride: usize,
    ty: GType,
}

struct FfnW {
    /// ffn_gate_inp (512 rows) | ffn_gate_inp_shexp (1 row)
    router: QMat,
    /// ffn_gate_shexp | ffn_up_shexp
    sh_gu: QMat,
    sh_down: QMat,
    gate: ExpT,
    up: ExpT,
    down: ExpT,
}

struct PleW {
    key: QMat,
    value: QMat,
    nk: Buf,
    nq: Buf,
    nc: Buf,
    conv: Buf,
    /// conv history [hc * dim][9]
    st: Buf,
}

struct QLayer {
    hc_attn: HcW,
    hc_ffn: HcW,
    mixer: Mixer,
    ffn: FfnW,
    ple: Option<PleW>,
}

/// QW_TAPS=l0,l1,..: QW_TAP_DIR/<oracle key>.f32 gets this node's values appended per step for those layers (no graphs)
struct Taps {
    layers: Vec<usize>,
    dir: std::path::PathBuf,
    files: RefCell<HashMap<String, std::fs::File>>,
}

/// The most cells the sparse attention holds: the _w4 selection kernels mark at most 131,072 index blocks of 4 cells
/// (qwen_attn.cuh QA_BW4) and qwen_attn_union's bitmap and prefixes take 6 bytes of shared memory per 32 cells (98,304
/// bytes here, of 99 KB). Qwen4-35B-A3B at --ctx 1048576 failed every request (2026-12-04).
pub const QSA_MAX_CELLS: usize = 524_288;
/// Contexts up to this many cells select with the original kernels (QA_BW: 65,536 blocks, Qwen3.8's native 262,144),
/// longer ones with the _w4 kernels (QSA_W4_SMEM bytes of dynamic shared memory for their bitmaps)
pub const QSA_NARROW_CELLS: usize = 262_144;
pub const QSA_W4_SMEM: u32 = 2 * 4096 * 4;

/// How a QwenGpu runs its routed experts.
#[derive(Clone, Debug)]
pub struct Opts {
    pub max_ctx: usize,
    /// exact (M1) path: every expert read zero-copy from the pinned arena by qw_moe_gu / qw_moe_down (f32
    /// activations, the oracle's numbers), no CPU experts
    pub exact: bool,
    /// GB of VRAM for resident experts (hybrid path); the rest run on the CPU
    pub expert_gb: f64,
    /// expert ranking for the VRAM store (Strata 'STRP' profile); None: layer-major order
    pub profile: Option<std::path::PathBuf>,
    pub cpu_threads: usize,
    /// one CUDA graph per token (default); false: launch kernel by kernel
    pub graphs: bool,
    /// int8 KV cache (row scales) instead of f16: half the bytes
    pub kv_int8: bool,
    /// threads of the parallel load phases (QW_LOAD_THREADS, default 8: memory-bound copies)
    pub load_threads: usize,
    /// elastic attention caches (elastic.rs): the fewest positions mapped (None: the caches fixed at max_ctx)
    pub kv_elastic: Option<usize>,
    /// image input (qwen::image): every rope kernel reads an M-RoPE table of max_ctx cells (the identity for text, so
    /// text decodes exactly as without), and the batched prefill takes a request's image rows at their cells
    pub images: bool,
    /// the CPU expert arena will be made whole (the adaptive tier): the load reads every expert into it and uploads
    /// the resident ones from there (QW_FAST_LOAD=0: the store from the mapping, the arena only the CPU experts)
    pub whole_arena: bool,
}

/// an environment override of a thread count, else `def`
pub fn env_threads(key: &str, def: usize) -> usize {
    std::env::var(key).ok().and_then(|v| v.parse().ok()).unwrap_or(def)
}

impl Default for Opts {
    fn default() -> Opts {
        Opts {
            max_ctx: 4096,
            exact: false,
            expert_gb: 15.0,
            profile: None,
            cpu_threads: env_threads("QW_CPU_THREADS", 12),
            graphs: true,
            kv_int8: false,
            load_threads: env_threads("QW_LOAD_THREADS", 8),
            kv_elastic: None,
            images: false,
            whole_arena: false,
        }
    }
}

/// hybrid experts: the VRAM store, the CPU worker and their exchange buffer
pub(crate) struct Hybrid {
    store: Option<crate::experts::GpuExperts>,
    /// declared before `xch`: stopped before the buffer goes
    worker: hybrid::Worker,
    #[allow(dead_code)]
    xch: HostBuf,
    xch_dev: u64,
    ygpu: Buf,
    n_resident: usize,
    /// the CPU arena's expert matrices per layer (gate, up, down) and the residency map [layer * E + e] (the CPU
    /// worker reads its copy in `shared`; the adaptive tier changes both)
    pub(crate) cpu_roles: Vec<[ExpH; 3]>,
    pub(crate) resident: Vec<bool>,
    shared: std::sync::Arc<hybrid::Shared>,
    /// the experts' matrices per layer in the GGUF mapping (the source of the arena's copies)
    pub(crate) file_roles: Vec<[ExpH; 3]>,
    /// the arena registered for DMA by the first batched prefill or adaptive tier, every resident expert copied into
    /// it then
    pub(crate) pinned: std::cell::OnceCell<prefill::Pinned>,
    /// the adaptive VRAM tier (tier.rs), when on; the committed positions' picks when tracing
    tier: Option<tier::Tier>,
    route_trace: Option<Vec<i32>>,
    /// the tier's background stream for its copies
    bg: Option<crate::gpu::BgStream>,
    /// the store's experts by slot as loaded (the tier puts them back before a prefill / reset), the load's residency
    init_occ: Vec<((usize, usize), u64)>,
    init_res: Vec<bool>,
    /// the load put every expert into the arena (the resident ones too)
    pub(crate) arena_whole: bool,
    /// the prefill buffers' VRAM between prompts (tier.rs `Ext`): the load's ranking past the resident experts, and
    /// which experts the extension holds now
    ext: Option<tier::Ext>,
    ext_rank: Vec<(usize, usize)>,
    ext_mask: Vec<bool>,
    /// the adaptive tier's copy flags (device u32 [layers]: the last copy sequence whose copies into the layer have
    /// landed, written by the background stream) and the last sequence handed out; both outlive any one tier
    cflag: Option<Buf>,
    cseq: u32,
    /// `QwenGpu::set_tier_keep`: a prefill or reset parks the tier (its residency kept) instead of restoring the store
    tier_keep: bool,
    /// the CPU expert worker's threads (also the prefill's CPU share, prefill.rs `CpuShare`)
    pub(crate) cpu_threads: usize,
}

struct Graph(cu::CUgraphExec);

impl Drop for Graph {
    fn drop(&mut self) {
        unsafe { cu::cuGraphExecDestroy(self.0) };
    }
}

/// device parameter block (i32): [0] pos, [1] handoff sequence base, [8 + t] pos + t (token t of a verify pass),
/// [DP_NEED + l] the adaptive tier's copy sequence layer l waits for (tier.rs `copy_boundary`; 0: none)
const DP_N: usize = 64;
pub(super) const DP_NEED: usize = 16;
/// most tokens of one forward pass (verify): the dense GEMVs and Luma's fast expert kernels (one 8-column mma tile of
/// tokens) take T <= 8; dp holds 8 + T positions in DP_N
pub const MAXT: usize = 8;

/// QW_DENSE_MMA: the dense q6p / q8r GEMVs on fp16 tensor cores, 1 (the default since 2026-11-15) with the activations
/// split in two f16 parts, 2 as f16, 0 the f32 CUDA-core kernels (`QwenGpu::set_dense_mma`)
pub fn dense_mma_default() -> u8 {
    std::env::var("QW_DENSE_MMA").ok().and_then(|v| v.parse().ok()).filter(|&m| m <= 2).unwrap_or(1)
}

/// QW_MIX_MMA: the hc mixers on fp16 tensor cores (qw_mixm_a / qw_mixm_b, `QwenGpu::set_mix_mma`), the default since
/// 2026-11-15; 0 the f32 CUDA-core kernels (qw_mix_a / qw_mix_a4 / qw_mix_b)
pub fn mix_mma_default() -> bool {
    !std::env::var("QW_MIX_MMA").is_ok_and(|v| v == "0")
}
/// QW_MIXM_OPT: qw_mixm_a_opt (2 inject rows/block = 82 blocks on 82 SMs, double-buffered weights; bit-exact to
/// qw_mixm_a), default on; 0 dispatches qw_mixm_a
pub fn mixm_opt_default() -> bool {
    !std::env::var("QW_MIXM_OPT").is_ok_and(|v| v == "0")
}
/// QW_MIXM_B_OPT: qw_mixm_b_opt (double-buffered weight loads ua[2]/ub[2]/sa[2]/sb[2]; bit-exact to qw_mixm_b),
/// default on; 0 dispatches qw_mixm_b
pub fn mixm_b_opt_default() -> bool {
    !std::env::var("QW_MIXM_B_OPT").is_ok_and(|v| v == "0")
}
/// QW_MIXM_CL: the PER = 4 hc mixer halves as qw_mixm_a_cl_p4 (sm_90+ clusters of 4: DSMEM slice sums, the inject
/// rows on the slices' own activations) and qw_mixm_b_w_p4 (`mixm_b_nw` warps a block); bit-exact to
/// qw_mixm_a_opt_p4(_pf) / qw_mixm_b_opt_p4(_pf), default on; 0 dispatches those
pub fn mixm_cl_default() -> bool {
    !std::env::var("QW_MIXM_CL").is_ok_and(|v| v == "0")
}
/// QW_MMA_NO_OVLD: gemv_{q6p,q8r}_{mma,mmh}{4,5,8}_opt (skip discarded final-tile weight load; bit-exact), default
/// on; 0 dispatches original kernels
pub fn mma_no_ovld_default() -> bool {
    !std::env::var("QW_MMA_NO_OVLD").is_ok_and(|v| v == "0")
}
/// QW_ATTN_DECODE_OPT: qwen_attn_opt (empty-split early-exit), qwen_attn_combine_opt (warp-0 shared M/ef/L), and
/// qwen_idx_score_mt_opt (direct L2 warp-coalesced histogram without hs[4096] smem); bit-exact, default on; 0 disables
pub fn attn_decode_opt_default() -> bool {
    !std::env::var("QW_ATTN_DECODE_OPT").is_ok_and(|v| v == "0")
}
/// QW_GDN_V8: qw_gdn_verify_v8 (V = 8 for MAXT <= 8: halves smem, early-breaks i >= T, skips dead conv-state loads,
/// streaming __ldcs/__stcs on state; keeps vgdn VRAM footprint unchanged for exact prefill-plan parity); bit-exact,
/// default on; 0 disables
pub fn gdn_v8_default() -> bool {
    !std::env::var("QW_GDN_V8").is_ok_and(|v| v == "0")
}
/// QW_GDN_CL: sm_90+ clustered qw_gdn_verify_cl2_v8_hv48_pf (96 CTAs x 256 threads, parallel Q+K conv,
/// DSMEM norm-partial exchange); bit-exact to qw_gdn_verify_v8*, default on; 0 disables
pub fn gdn_cl_default() -> bool {
    !std::env::var("QW_GDN_CL").is_ok_and(|v| v == "0")
}
/// QW_STAGE_ASYNC: 2-slot ping-pong host staging buffer + per-slot completion event instead of full g.sync() in
/// stage_inputs; bit-exact, default on; 0 keeps g.sync()
pub fn stage_async_default() -> bool {
    !std::env::var("QW_STAGE_ASYNC").is_ok_and(|v| v == "0")
}
/// QW_ATTN_OPT: strided qkv/idx prep (no qw_split_rows), batched qwen_idx_pool_mt, and multi-token histogram +
/// candidate fast path for qwen_idx_select_mt (T = 2..8); bit-exact to legacy path, default on; 0 disables
pub fn attn_opt_default() -> bool {
    !std::env::var("QW_ATTN_OPT").is_ok_and(|v| v == "0")
}
/// QW_FEW_MMA: the GEMVs of fewer than 2048 rows on tensor cores too (q6p: gemv_q6p_mma*, BF16: gemv_bf16_mma8;
/// `QwenGpu::set_few_mma`), the default since 2026-11-15; 0 the CUDA-core kernels (gemv_q6p_sk / _sk4, gemv_bf16_sk / _sk4)
pub fn few_mma_default() -> bool {
    !std::env::var("QW_FEW_MMA").is_ok_and(|v| v == "0")
}
/// qw_mixm_a's k slices per 16 rows and warps per block (QW_MIXM_KS, QW_MIXM_NW in qwen.cuh)
const MIXM_KS: usize = 4;
const MIXM_NW: usize = 8;
/// qw_mixm_a's chunks of 64 columns per warp and qw_mixm_b's per row: 5 (D=2560, rank 320) or 4 (D=2048, rank 256)
fn mixm_per(c: &Config) -> usize {
    c.hc_rank / 64
}

/// gemv_{q6p,q8r}_{mma,mmh}{4,5,8} [q8][dense_mma - 1][k slices 4, 5, 8]
const MMA_KERNELS: [[[&str; 3]; 2]; 2] = [
    [["gemv_q6p_mma4", "gemv_q6p_mma5", "gemv_q6p_mma8"], ["gemv_q6p_mmh4", "gemv_q6p_mmh5", "gemv_q6p_mmh8"]],
    [["gemv_q8r_mma4", "gemv_q8r_mma5", "gemv_q8r_mma8"], ["gemv_q8r_mmh4", "gemv_q8r_mmh5", "gemv_q8r_mmh8"]],
];
/// QW_MMA_NO_OVLD: NO_OVLD = true variants (skip discarded final-tile dmm_load)
const MMA_KERNELS_OPT: [[[&str; 3]; 2]; 2] = [
    [["gemv_q6p_mma4_opt", "gemv_q6p_mma5_opt", "gemv_q6p_mma8_opt"], ["gemv_q6p_mmh4_opt", "gemv_q6p_mmh5_opt", "gemv_q6p_mmh8_opt"]],
    [["gemv_q8r_mma4_opt", "gemv_q8r_mma5_opt", "gemv_q8r_mma8_opt"], ["gemv_q8r_mmh4_opt", "gemv_q8r_mmh5_opt", "gemv_q8r_mmh8_opt"]],
];

const ATTN_SPLITS: usize = 32;

/// batched prefill (prefill.rs): a child module, so it reads the weights and states below directly
#[path = "prefill.rs"]
pub mod prefill;

/// the adaptive VRAM tier (tier.rs): a child module, as prefill
#[path = "tier.rs"]
pub mod tier;

/// elastic attention caches and the expert reserve (elastic.rs): a child module, as prefill
#[path = "elastic.rs"]
pub mod elastic;

/// LUMA_ABLATE sites for qwen4exp: mixer output (GDN ssm_out / QSA attn_output), FFN output (shared + routed), PLE value
pub(crate) const ABL_ATTN: usize = 0;
pub(crate) const ABL_FFN: usize = 1;
pub(crate) const ABL_PLE: usize = 2;
const ABL_MAX_RANK: usize = 16;

pub(crate) struct AblateSite {
    buf: Buf,
    rank: usize,
}

pub(crate) struct AblateEmbd {
    v: Vec<f32>,
    rank: usize,
}

impl AblateEmbd {
    pub(crate) fn apply(&self, row: &mut [f32]) {
        let d = row.len();
        let mut dots = [0.0f32; ABL_MAX_RANK];
        for r in 0..self.rank {
            let vr = &self.v[r * d..(r + 1) * d];
            let mut s = 0.0f32;
            for i in 0..d {
                s += vr[i] * row[i];
            }
            dots[r] = s;
        }
        for i in 0..d {
            let mut o = row[i];
            for r in 0..self.rank {
                o -= dots[r] * self.v[r * d + i];
            }
            row[i] = o;
        }
    }
}

fn parse_ablate_tensor(st: &crate::safetensors::SafeTensors, name: &str, dim: usize) -> Result<(Vec<f32>, usize)> {
    let t = st.tensors.get(name).with_context(|| format!("missing {name}"))?;
    let rank = match t.shape.as_slice() {
        [d] if *d == dim => 1,
        [r, d] if *d == dim && (1..=ABL_MAX_RANK).contains(r) => *r,
        _ => anyhow::bail!("LUMA_ABLATE: {name} is {} {:?}, F32 [{dim}] or [1..={ABL_MAX_RANK}, {dim}] expected", t.dtype, t.shape),
    };
    ensure!(t.dtype == "F32", "LUMA_ABLATE: {name} is {} {:?}, F32 expected", t.dtype, t.shape);
    let v: Vec<f32> = st.bytes(t).chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
    Ok((v, rank))
}

/// LUMA_ABLATE=FILE: safetensors of F32 [dim] or [rank, dim] basis vectors `blk.{L}.attn`, `blk.{L}.ffn`,
/// `blk.{L}.ple`, and optional `token_embd`, each row v_r = sqrt(s_r) b_r for orthonormal b_r. Subtracts
/// sum_r (v_r . y) v_r from each writer's output y at runtime (= W - sum_r s_r b_r b_r^T W). Empty without the var.
fn load_ablate(g: &Gpu, c: &Config) -> Result<(Vec<[Option<AblateSite>; 3]>, Option<AblateEmbd>)> {
    let Some(path) = std::env::var_os("LUMA_ABLATE").filter(|v| !v.is_empty()) else {
        return Ok((vec![], None));
    };
    let st = crate::safetensors::SafeTensors::open_file(std::path::Path::new(&path))?;
    let mut used = 0usize;
    let mut max_rank = 0usize;
    let embd = if st.tensors.contains_key("token_embd") {
        let (v, rank) = parse_ablate_tensor(&st, "token_embd", c.dim)?;
        used += 1;
        max_rank = max_rank.max(rank);
        Some(AblateEmbd { v, rank })
    } else {
        None
    };
    let mut out = Vec::with_capacity(c.n_layers);
    for li in 0..c.n_layers {
        let mut sites: [Option<AblateSite>; 3] = [None, None, None];
        for (si, name) in ["attn", "ffn", "ple"].into_iter().enumerate() {
            let key = format!("blk.{li}.{name}");
            if !st.tensors.contains_key(&key) {
                continue;
            }
            ensure!(si != ABL_PLE || c.ple_layers.contains(&li), "LUMA_ABLATE: {key} on a layer without PLE");
            let (v, rank) = parse_ablate_tensor(&st, &key, c.dim)?;
            sites[si] = Some(AblateSite { buf: g.upload(&v)?, rank });
            used += 1;
            max_rank = max_rank.max(rank);
        }
        out.push(sites);
    }
    ensure!(used == st.tensors.len(), "LUMA_ABLATE: {used} of {} tensors in {} name a site", st.tensors.len(), path.to_string_lossy());
    eprintln!("qwen LUMA_ABLATE: {used} writer sites (max rank {max_rank}) from {}", path.to_string_lossy());
    Ok((out, embd))
}

pub struct QwenGpu<'a> {
    pub c: Config,
    pub gg: &'a Gguf,
    pub g: Gpu,
    k: HashMap<&'static str, Kernel>,
    layers: Vec<QLayer>,
    head_hc: HcW,
    head: QMat,
    ple_table: PleTable<'a>,
    /// declared before the arena it reads
    hyb: Option<Hybrid>,
    _arena: hybrid::Arena,
    /// the batched prefill's buffers, made by the first `prefill` (declared before the device buffers it frees)
    pf: Option<Box<prefill::Prefill>>,
    /// the lent prefills (prefill.rs `LEND_PLANS`: the long-prompt and the mid-size one): buffers carved from VRAM
    /// borrowed from the expert store's coldest slots (whatever they hold is refilled after each such prompt, or left
    /// to a kept tier), and that VRAM's range [start, end); made at a plan's first use or by `warm`
    pf_lend: [Option<(Box<prefill::Prefill>, (u64, u64))>; 2],
    /// [QW-P21] the lent plans' buffers carved from the elastic reserve's first granules instead (`res_buffers`)
    pf_res: [Option<(Box<prefill::Prefill>, (u64, u64))>; 2],
    /// the next `prefill` takes the long-prompt plan whatever its length (`force_long_prefill`); that prefill and
    /// `reset` clear it
    pf_long: bool,
    /// the next `prefill`'s first long-plan chunk, 0: none (`prefill_first_chunk`); that prefill and `reset` clear it
    pf_first: usize,
    /// the VRAM `pf`'s buffers are carved from (between prompts the extension's experts: tier.rs `Ext`)
    pf_slab: Option<Buf>,
    /// one graph per pass shape: (T, None, ablate) the T = 1 / prompt kernels, (T, Some(parity), ablate) a verify
    /// window; None: no VRAM for it. Captured at a shape's first pass, or by `warm`
    graphs: HashMap<(usize, Option<usize>, bool), Option<Graph>>,
    use_graphs: bool,
    /// `all_gpu()` when `graphs` were captured: a pass whose experts are all resident leaves the CPU worker's publish
    /// and wait out of its graph, so a residency change across that line (elastic caches evicting experts, the
    /// reserve's refill) recaptures them (`run`, `warm`)
    graphs_all_gpu: Option<bool>,
    /// [qwen35b-dflash2] a DFlash2 drafter's tap buffers (`set_dflash_taps`): (verify rows [MAXT][5][dim] f16, prefill
    /// rows [window][5][dim] f16), the attention-side mixer inputs of the layers in `dflash2::TAPS`; and the last
    /// prefill's tapped positions [from, end) (`dflash_prefill_taps`)
    pub(crate) df2_taps: Option<(u64, u64)>,
    pub(crate) df2_pf: (usize, usize),
    /// [qwen35b-dflash2] the output head's rows of a draft vocabulary (`set_draft_head`), which `head_rows` uses
    df2_head: Option<QMat>,
    /// QW_BRANCH (default: on in passes whose experts are all on the GPU): the shared expert beside the routed experts,
    /// the GDN alpha / beta GEMV beside qkvz and the indexer projection beside q / k / v run on the aux stream (graph
    /// branches; the same kernels on the same buffers), joined through `ev` (fork, join). None: the default
    branch: Option<bool>,
    /// QW_PF_L2 (default: on in passes whose experts are all on the GPU): the q8r tensor-core GEMVs and the hc mixer
    /// halves as their `_pf` kernels, which request their block's weights into L2 before the PDL wait (the same
    /// arithmetic). None: the default
    pf_l2: Option<bool>,
    ev: [crate::gpu::Event; 2],
    /// the dense q6p / q8r GEMVs of every pass on fp16 tensor cores (gemv_*_mma / mmh: a verify row costs about nothing
    /// more than one token) instead of the f32 CUDA-core kernels: 0 off, 1 activations hi + lo, 2 f16 activations;
    /// `dense_mma_default`, `set_dense_mma`
    dense_mma: u8,
    /// the hc mixers on tensor cores (`mix_mma_default`, `set_mix_mma`), and qw_mixm_a's per-slice sums and counters
    mix_mma: bool,
    /// qw_mixm_a_opt (`mixm_opt_default`, `set_mixm_opt`): 2 inject rows/block + double-buffered weights
    mixm_opt: bool,
    /// qw_mixm_b_opt (`mixm_b_opt_default`): double-buffered weight loads ua[2]/ub[2]/sa[2]/sb[2]
    mixm_b_opt: bool,
    /// qw_mixm_a_cl_p4 + qw_mixm_b_w_p4 (`mixm_cl_default`, `set_mixm_cl`), qw_mixm_b_w_p4's warps a block
    /// (QW_MIXM_B_NW), its early PDL trigger (QW_MIXM_PDL) and its L2 requests of the next mixer's weights (QW_MIXM_L2PF)
    mixm_cl: bool,
    mixm_b_nw: usize,
    mixm_pdl: u8,
    mixm_l2pf: bool,
    /// gemv_{q6p,q8r}_{mma,mmh}{4,5,8}_opt (`mma_no_ovld_default`): skip discarded final-tile dmm_load
    mma_no_ovld: bool,
    /// multi-token attention/indexer fast path (`attn_opt_default`)
    attn_opt: bool,
    /// decode attention opts (`attn_decode_opt_default`): qwen_attn_opt, qwen_attn_combine_opt, qwen_idx_score_mt_opt
    attn_decode_opt: bool,
    /// qw_gdn_verify_v8 (`gdn_v8_default`, MAXT <= 8): V = 8 smem/regs + smaller vgdn + streaming state
    gdn_v8: bool,
    /// sm_90+ clustered qw_gdn_verify_cl{4,2}_v8_hv{32,48}_pf (`gdn_cl_default`)
    gdn_cl: bool,
    /// async double-buffered host staging (`stage_async_default`): per-slot event wait instead of full g.sync()
    stage_async: bool,
    /// the GEMVs of fewer than 2048 rows on tensor cores (`few_mma_default`, `set_few_mma`)
    few_mma: bool,
    mix_part: Buf,
    mix_cnt: Buf,
    /// pinned staging: dp [DP_N] i32, x0 [MAXT][dim], PLE embeddings [MAXT][dim]; 2-slot ping-pong when `stage_async`
    /// (`ev_stage[slot]` recorded right after `htod`, `ev_pass` after `run`); mirrored on the device (`stage`)
    host: [HostBuf; 2],
    ev_stage: [crate::gpu::Event; 2],
    stage_armed: [bool; 2],
    stage_slot: usize,
    ev_pass: crate::gpu::Event,
    pass_armed: bool,
    stage: Buf,
    /// pinned logits [vocab] (step)
    host_logits: HostBuf,
    /// forward passes so far (the handoff sequence numbers advance by n_layers per pass)
    passes: u32,
    /// tokens of the last pass, and whether it was a verify awaiting its commit
    last_t: usize,
    pending: bool,
    /// verify windows run the GDN layers through qw_gdn_verify (deferred commit, qwen_gdn.cuh): per GDN layer its
    /// second conv state buffer, pending raw inputs and pending rows; `pend_n` (device i32) = tokens of the last
    /// window kept (commit writes it, the next window or `settle` folds them into the states)
    vgdn: Vec<VGdn>,
    pend_n: Buf,
    /// conv buffer parity of the next window (every layer flips together) and whether windows are not settled yet
    /// (the T = 1 kernels read conv_st / s only after `settle`)
    vpar: usize,
    vpend: bool,
    /// [server] `save_state`'s asynchronous copy: its stream (made at the first one), the events before (the main
    /// stream's work so far) and after it; `snap_fence`: the main stream has yet to wait for it before work that writes
    /// the GDN states (`state_fence`); `snap_busy`: the host has yet to wait for it before the snapshot is read or freed
    /// (`save_state_wait`)
    snap_copy: Option<(crate::gpu::BgStream, crate::gpu::Event, crate::gpu::Event)>,
    snap_fence: bool,
    snap_busy: bool,
    /// the PLE conv history before the last verify, and that pass's conv inputs: commit rebuilds the history
    snap_ple: Buf,
    ple_nrm: Buf,
    /// [qwen35b-perf] the PLE's gates and rms scales [MAXT][hc][2] (qw_ple_x for qw_ple_conv)
    ple_gates: Buf,
    /// verify: the attention GEMV rows split into the kernels' strides (q|gate, k, v, indexer q, indexer k) [MAXT] each
    split: Buf,
    // work buffers ([MAXT] rows)
    res: Buf,
    ssq: Buf,
    rs: Buf,
    xn: Buf,
    lo: Buf,
    inj: Buf,
    h: Buf,
    o: Buf,
    qkvz: Buf,
    ab: Buf,
    cy: Buf,
    gout: Buf,
    core: Buf,
    core_s: Buf,
    qkv: Buf,
    iqk: Buf,
    q: Buf,
    ag: Buf,
    #[allow(dead_code)]
    att: Buf,
    part: Buf,
    ml: Buf,
    iqo: Buf,
    score: Buf,
    idxc: Buf,
    nsel: Buf,
    hist: Buf,
    cand: Buf,
    rl: Buf,
    sel: Buf,
    wts: Buf,
    eg: Buf,
    eu: Buf,
    eh: Buf,
    ey: Buf,
    sgu: Buf,
    sh: Buf,
    shy: Buf,
    pk: Buf,
    pv: Buf,
    ple_dbg: (Buf, Buf, Buf),
    logits: Buf,
    /// per layer of the last step (dump only): residual after the layer [L][hc][dim], picks [L][n_used] i32, weights f32
    pub l_last: Option<Buf>,
    pub l_sel: Buf,
    pub l_wts: Buf,
    pub pos: usize,
    pub toks: Vec<u32>,
    pub max_ctx: usize,
    /// [qwen4-35b] the decode's QSA selection kernels (T = 1, verify windows) and their dynamic smem: the _w4 ones past
    /// QSA_NARROW_CELLS of context
    qsa_sel: [&'static str; 2],
    qsa_smem: u32,
    taps: Option<Taps>,
    /// `Opts::kv_elastic`: the caches' mapping and the expert reserve
    elastic: Option<elastic::Elastic>,
    /// `Opts::images`: the M-RoPE table every rope kernel reads, device int32 [max_ctx][3] (qwen::image), plus a
    /// persistent reusable host scratch buffer, dirty high-water mark (non-identity cells), and active image request
    /// `(filled_cells, delta)` for lazy extension past initial headroom
    mtab: Option<Buf>,
    mtab_host: Vec<i32>,
    mtab_dirty: usize,
    mtab_img: Option<(usize, i64)>,
    /// the current request's images (`set_images`): the batched prefill feeds their rows at their cells
    imgs: Arc<Vec<QwenImage>>,
    /// LUMA_ABLATE=FILE: per-layer runtime directional ablation vectors (ABL_ATTN / ABL_FFN / ABL_PLE)
    pub(crate) ablate: Vec<[Option<AblateSite>; 3]>,
    pub(crate) ablate_embd: Option<AblateEmbd>,
    pub(crate) ablate_on: bool,
}

impl Drop for QwenGpu<'_> {
    fn drop(&mut self) {
        self.g.bind();
        self.ev_stage[0].destroy();
        self.ev_stage[1].destroy();
        self.ev_pass.destroy();
        self.ev[0].destroy();
        self.ev[1].destroy();
    }
}

impl<'a> QwenGpu<'a> {
    /// `dump`: keep every layer's residual (l_last) per step
    /// Every parallel load phase (arena copy, weight conversion) runs on at most `Opts::load_threads` threads: on this
    /// box all-core memory-bound phases next to GPU work have tripped hard resets (2026-11-08).
    pub fn new(gg: &'a Gguf, ordinal: i32, o: &Opts, dump: bool) -> Result<QwenGpu<'a>> {
        // the global rayon pool (first caller wins: a pool built earlier keeps its size)
        if rayon::ThreadPoolBuilder::new().num_threads(o.load_threads.max(1)).build_global().is_err() {
            eprintln!("qwen: rayon pool already built ({} threads)", rayon::current_num_threads());
        }
        let max_ctx = o.max_ctx.next_multiple_of(4);
        ensure!(max_ctx <= QSA_MAX_CELLS, "a context of {} cells: the sparse attention kernels hold at most {QSA_MAX_CELLS}", o.max_ctx);
        let c = Config::from_gguf(gg)?;
        // qw_route (decode and prefill): one thread per expert in whole warps (at most 1024), top-k at most 16 (pw[16], cv[32 * 16])
        ensure!(c.n_experts % 32 == 0 && c.n_experts <= 1024 && c.n_used <= 16, "qw_route: {} experts, top-{}", c.n_experts, c.n_used);
        let g = Gpu::new(ordinal)?;
        let t0 = std::time::Instant::now();
        // the routed experts as mapped in the GGUF (host views); the exact path copies all of them into a pinned arena
        let file_role = |name: &str| -> Result<ExpH> {
            let t = gg.get(name)?;
            Ok(ExpH { host: gg.bytes(t).as_ptr() as usize, stride: t.bytes as usize / t.dims[2] as usize, ty: t.ty })
        };
        let (pinned, exp_dev) = if o.exact {
            let (a, f) = map_experts(&g, gg, &c)?;
            eprintln!("qwen: experts in the pinned arena in {:.1} s", t0.elapsed().as_secs_f64());
            (Some(a), Some(f))
        } else {
            (None, None)
        };
        let no_dev = ExpT { base: 0, stride: 0, ty: GType::F32 };
        let dev_role = |name: &str| -> Result<ExpT> { exp_dev.as_ref().map_or(Ok(no_dev), |f| f(name).map(|v| v.0)) };
        let f = |n: usize| g.alloc_zeroed(n * 4);
        // the position-indexed caches: fixed, or elastic (only the cells in use mapped)
        let mut elastic = match o.kv_elastic {
            Some(floor) if !o.exact => Some(elastic::Elastic::new(&g, max_ctx, floor)?),
            _ => None,
        };
        let mut cache = |heads: usize, row: usize| -> Result<Buf> {
            match elastic.as_mut() {
                Some(el) => el.array(&g, heads, row),
                None => g.alloc_zeroed(heads * max_ctx * row),
            }
        };
        let mut roles: Vec<[ExpH; 3]> = vec![];
        let mut layers = vec![];
        for l in 0..c.n_layers {
            let p = format!("blk.{l}");
            let n = |s: &str| format!("{p}.{s}");
            let mixer = if c.is_attn(l) {
                let ratio = c.compress[l];
                ensure!(ratio == 4, "layer {l}: QSA block size {ratio} (qwen_attn.cuh assumes 4)");
                let row = c.head_dim * if o.kv_int8 { 1 } else { 2 };
                Mixer::Attn(AttnW {
                    qkv: upload_cat(&g, gg, &[n("attn_q.weight"), n("attn_k.weight"), n("attn_v.weight")])?,
                    idx: upload_cat(&g, gg, &[n("indexer.q_proj.weight"), n("indexer.k_proj.weight")])?,
                    o: upload_mat(&g, gg, &n("attn_output.weight"))?,
                    qn: upload_f32(&g, gg, &n("attn_q_norm.weight"))?,
                    kn: upload_f32(&g, gg, &n("attn_k_norm.weight"))?,
                    iqn: upload_f32(&g, gg, &n("indexer.q_norm.weight"))?,
                    ikn: upload_f32(&g, gg, &n("indexer.k_norm.weight"))?,
                    kc: cache(c.n_kv, row)?,
                    vc: cache(c.n_kv, row)?,
                    ks: if o.kv_int8 { Some(f(c.n_kv * max_ctx)?) } else { None },
                    vs: if o.kv_int8 { Some(f(c.n_kv * max_ctx)?) } else { None },
                    kraw: f(32 * c.idx_dim / 2)?, // [QW-S33] 32-row ring (8 KB/layer instead of 1.34 GB elastic)
                    kblk: f(max_ctx / 4 * c.idx_dim)?,
                })
            } else {
                let qkvz_fused = n("attn_qkv_gate.weight");
                let qkvz = if gg.tensors.contains_key(&qkvz_fused) {
                    upload_mat(&g, gg, &qkvz_fused)?
                } else {
                    upload_cat(&g, gg, &[n("attn_qkv.weight"), n("attn_gate.weight")])?
                };
                let ba_fused = n("ssm_beta_alpha.weight");
                let ab = if gg.tensors.contains_key(&ba_fused) {
                    upload_beta_alpha_swapped(&g, gg, &ba_fused, c.v_heads)?
                } else {
                    upload_cat(&g, gg, &[n("ssm_alpha.weight"), n("ssm_beta.weight")])?
                };
                Mixer::Gdn(GdnW {
                    qkvz,
                    ab,
                    conv: upload_f32(&g, gg, &n("ssm_conv1d.weight"))?,
                    dt: upload_f32(&g, gg, &n("ssm_dt.bias"))?,
                    a: upload_f32(&g, gg, &n("ssm_a"))?,
                    norm: upload_f32(&g, gg, &n("ssm_norm.weight"))?,
                    out: upload_mat(&g, gg, &n("ssm_out.weight"))?,
                    conv_st: f(c.conv_dim() * (c.conv_k - 1))?,
                    s: f(c.v_heads * c.d_state * c.d_state)?,
                })
            };
            let ple = if c.ple_layers.contains(&l) {
                Some(PleW {
                    key: upload_mat(&g, gg, &n("ple_key.weight"))?,
                    value: upload_mat(&g, gg, &n("ple_value.weight"))?,
                    nk: upload_f32(&g, gg, &n("ple_norm_key.weight"))?,
                    nq: upload_f32(&g, gg, &n("ple_norm_query.weight"))?,
                    nc: upload_f32(&g, gg, &n("ple_norm_conv.weight"))?,
                    conv: upload_f32(&g, gg, &n("ple_conv1d.weight"))?,
                    st: f(c.hc * c.dim * (c.ple_conv - 1) * c.ple_ngram)?,
                })
            } else {
                None
            };
            let ffn = FfnW {
                router: upload_cat(&g, gg, &[n("ffn_gate_inp.weight"), n("ffn_gate_inp_shexp.weight")])?,
                sh_gu: upload_cat(&g, gg, &[n("ffn_gate_shexp.weight"), n("ffn_up_shexp.weight")])?,
                sh_down: upload_mat(&g, gg, &n("ffn_down_shexp.weight"))?,
                gate: dev_role(&n("ffn_gate_exps.weight"))?,
                up: dev_role(&n("ffn_up_exps.weight"))?,
                down: dev_role(&n("ffn_down_exps.weight"))?,
            };
            roles.push([file_role(&n("ffn_gate_exps.weight"))?, file_role(&n("ffn_up_exps.weight"))?, file_role(&n("ffn_down_exps.weight"))?]);
            ensure!(roles[l][0].ty == roles[l][1].ty, "layer {l}: gate / up expert types differ");
            layers.push(QLayer { hc_attn: HcW::load(&g, gg, &n("hc_attn"), true)?, hc_ffn: HcW::load(&g, gg, &n("hc_ffn"), true)?, mixer, ffn, ple });
        }
        let head_hc = HcW::load(&g, gg, "output_hc", false)?;
        let head = upload_mat(&g, gg, "output.weight")?;
        let (free, _) = g.mem_info()?;
        eprintln!("qwen: dense weights + caches up in {:.1} s ({:.2} GB VRAM free)", t0.elapsed().as_secs_f64(), free as f64 / 1e9);
        let mut k = HashMap::new();
        for n in [
            "qw_hc_init", "qw_hc_post", "qw_mix_a", "qw_mix_b", "qw_mix_xn", "qw_ple", "qw_ple_x", "qw_ple_conv", "qw_ple_state", "qw_gdn_conv", "qw_gdn_conv_hv32", "qw_gdn_step", "qwen_qkv_prep", "qwen_qkv_prep_hq16", "qwen_idx_prep",
            "qwen_idx_pool", "qwen_idx_score", "qwen_idx_cand", "qwen_idx_select", "qwen_attn", "qwen_attn_hq16", "qwen_attn_opt", "qwen_attn_opt_hq16", "qwen_attn_combine", "qwen_attn_combine_hq16", "qwen_attn_combine_opt", "qwen_attn_combine_opt_hq16",
            "qwen_idx_prep_ring", "qwen_idx_prep_strided_ring", "qwen_idx_pool_ring", "qwen_idx_pool_mt_ring", "qwen_kblk_pack", "qwen_kblk_unpack",
            "qw_route", "qw_moe_gu", "qw_moe_down", "qw_swiglu", "qw_swiglu2", "qw_ple_replay", "qw_split_rows", "qw_split_rows_hq16", "gemv_q6p", "gemv_q6p_sk", "gemv_q6p_xs", "gemv_q6p_sk4", "gemv_bf16_sk4", "gemv_bf16_sk2", "qw_mix_a4", "gemv_q8r_sk", "gemv_bf16_sk",
            "qw_moe_out", "qw_publish", "qw_wait", "qw_moe_out2", "qw_moe_out_gpu", "gemv_q6p1", "gemv_q6p_sk1", "gemv_q8r", "gemv_q8r1", "gemv_q8r_sk1", "gemv_f32",
            "gemv_f32_sk", "gemv_bf16", "gemv_bf16_sk1", "qw_gdn_verify", "qw_gdn_verify_hv32", "qw_gdn_verify_v8", "qw_gdn_verify_v8_hv32", "gemv_q8r_xs", "qw_mixm_a", "qw_mixm_a_p4", "qw_mixm_a_opt", "qw_mixm_a_opt_p4", "qw_mixm_b", "qw_mixm_b_p4", "qw_mixm_b_opt", "qw_mixm_b_opt_p4", "gemv_bf16_mma8",
            "qwen_qkv_prep_strided", "qwen_qkv_prep_strided_hq16", "qwen_idx_prep_strided", "qwen_idx_pool_mt", "qwen_idx_score_mt", "qwen_idx_score_mt_opt", "qwen_idx_cand_mt", "qwen_idx_select_mt",
            "gemv_q8r_mma4_opt_pf", "gemv_q8r_mma5_opt_pf", "gemv_q8r_mma8_opt_pf", "qw_mixm_a_opt_p4_pf", "qw_mixm_b_opt_p4_pf", "qw_gdn_step_pf", "qw_gdn_verify_v8_pf", "qw_gdn_verify_v8_hv32_pf",
            "qw_gdn_verify_cl2_v8_hv48_pf",
            "qw_hc_post_pf", "qw_hc_post_moe_pf", "qwen_idx_select_w4", "qwen_idx_select_mt_w4", "qw_mixm_a_cl_p4", "qw_mixm_b_w_p4",
            "df2_tap", "qw_ablate_rows",
        ] {
            k.insert(n, g.kernel(n)?);
        }
        let qsa_wide = max_ctx > QSA_NARROW_CELLS;
        if qsa_wide {
            g.set_smem(k["qwen_idx_select_w4"], QSA_W4_SMEM as usize)?;
            g.set_smem(k["qwen_idx_select_mt_w4"], QSA_W4_SMEM as usize)?;
        }
        for n in MMA_KERNELS.iter().flatten().flatten() {
            k.insert(*n, g.kernel(n)?);
        }
        for n in MMA_KERNELS_OPT.iter().flatten().flatten() {
            k.insert(*n, g.kernel(n)?);
        }
        let taps = std::env::var("QW_TAPS").ok().map(|s| Taps {
            layers: s.split(',').filter_map(|v| v.trim().parse().ok()).collect(),
            dir: std::env::var("QW_TAP_DIR").unwrap_or_else(|_| ".".into()).into(),
            files: RefCell::new(HashMap::new()),
        });
        let _ = dev_role;
        let (hyb, arena) = match pinned {
            Some(a) => (None, hybrid::Arena::Pinned(a)),
            None => {
                let (h, a) = build_hybrid(&g, gg, &c, &roles, o)?;
                (Some(h), hybrid::Arena::Anon(a))
            }
        };
        let (d, hc) = (c.dim, c.hc);
        let per = mixm_per(&c);
        ensure!(d % 256 == 0 && (d == 2560 || d == 2048) && c.hc_rank % 32 == 0, "the hc kernels assume dim 2560 or 2048 and a rank multiple of 32");
        ensure!((per == 5 || per == 4) && c.hc_rank == 64 * per && hc * d / 64 == per * MIXM_KS * MIXM_NW, "qw_mixm_a / qw_mixm_b: rank {} and hc dim {} for {per} chunks", c.hc_rank, hc * d);
        let max_blocks = max_ctx / 4;
        let host = [HostBuf::new((DP_N + 2 * MAXT * d) * 4)?, HostBuf::new((DP_N + 2 * MAXT * d) * 4)?];
        let ev_stage = [g.event()?, g.event()?];
        let ev_pass = g.event()?;
        let ev = [g.event()?, g.event()?];
        let mt = MAXT;
        let n_gdn = layers.iter().filter(|l| matches!(l.mixer, Mixer::Gdn(_))).count();
        ensure!(c.ple_layers.len() <= 1, "verify keeps one PLE conv history snapshot ({} PLE layers)", c.ple_layers.len());
        ensure!(((c.conv_dim() == 10240 && c.v_heads == 48) || (c.conv_dim() == 8192 && c.v_heads == 32)) && c.k_heads == 16 && c.d_state == 128, "qw_gdn_verify's pending-row layout");
        let conv_n = c.conv_dim() * (c.conv_k - 1);
        let ptok = pend_tok(&c);
        // the identity: text rotates as without the table; allocated before any graph is captured (they hold its address)
        let mtab = if o.images { Some(g.upload(&(0..max_ctx as i32).flat_map(|p| [p, p, p]).collect::<Vec<i32>>())?) } else { None };
        let attn_opt = attn_opt_default();
        let gdn_v8 = gdn_v8_default() && MAXT <= 8;
        // Keep vgdn sized at QW_VMAX so VRAM free at prefill-plan construction is identical to baseline
        // (changing free VRAM by 38 MB can flip the short-prompt plan's `sub` / `dq_side` layout).
        let vmax = QW_VMAX;
        let (ablate, ablate_embd) = load_ablate(&g, &c)?;
        let m = QwenGpu {
            pf: None,
            pf_lend: [None, None],
            pf_res: [None, None],
            pf_long: false,
            pf_first: 0,
            pf_slab: None,
            graphs: HashMap::new(),
            use_graphs: o.graphs && taps.is_none(),
            graphs_all_gpu: None,
            df2_taps: None,
            df2_pf: (0, 0),
            df2_head: None,
            branch: std::env::var("QW_BRANCH").ok().map(|v| v != "0"),
            pf_l2: std::env::var("QW_PF_L2").ok().map(|v| v != "0"),
            ev,
            dense_mma: dense_mma_default(),
            mix_mma: mix_mma_default(),
            mixm_opt: mixm_opt_default(),
            mixm_b_opt: mixm_b_opt_default(),
            mixm_cl: mixm_cl_default(),
            mixm_b_nw: std::env::var("QW_MIXM_B_NW").ok().and_then(|v| v.parse().ok()).filter(|&n: &usize| (1..=4).contains(&n)).unwrap_or(2),
            mixm_pdl: std::env::var("QW_MIXM_PDL").ok().and_then(|v| v.parse().ok()).filter(|&n: &u8| n <= 2).unwrap_or(1),
            mixm_l2pf: !std::env::var("QW_MIXM_L2PF").is_ok_and(|v| v == "0"),
            mma_no_ovld: mma_no_ovld_default(),
            attn_opt,
            attn_decode_opt: attn_decode_opt_default(),
            gdn_v8,
            gdn_cl: gdn_cl_default(),
            stage_async: stage_async_default(),
            few_mma: few_mma_default(),
            mix_part: f(MIXM_KS * c.hc_rank / 16 * 32 * 4)?,
            mix_cnt: f(c.hc_rank / 16)?,
            stage: f(DP_N + 2 * mt * d)?,
            passes: 0,
            last_t: 1,
            pending: false,
            vgdn: (0..n_gdn)
                .map(|_| Ok(VGdn { cst1: f(conv_n)?, px: [f(vmax * c.conv_dim())?, f(vmax * c.conv_dim())?], pend: f(vmax * ptok)? }))
                .collect::<Result<_>>()?,
            pend_n: f(1)?,
            vpar: 0,
            vpend: false,
            snap_copy: None,
            snap_fence: false,
            snap_busy: false,
            snap_ple: f(hc * d * 9)?,
            ple_nrm: f(mt * hc * d)?,
            ple_gates: f(mt * hc * 2)?,
            split: f(if attn_opt && taps.is_none() { 1 } else { mt * (2 * c.n_head * c.head_dim + 2 * c.n_kv * c.head_dim + c.idx_heads * c.idx_dim + c.idx_dim) })?,
            host,
            ev_stage,
            stage_armed: [false, false],
            stage_slot: 0,
            ev_pass,
            pass_armed: false,
            host_logits: HostBuf::new(c.vocab * 4)?,
            res: f(mt * hc * d)?,
            ssq: f(mt * hc * (d / 256))?,
            rs: f(mt * hc)?,
            xn: f(hc * d)?,
            lo: f(mt * c.hc_rank)?,
            inj: f(mt * hc)?,
            h: f(mt * d)?,
            o: f(mt * d)?,
            qkvz: f(mt * (c.conv_dim() + c.d_inner))?,
            ab: f(mt * 2 * c.v_heads)?,
            cy: f(mt * c.conv_dim())?,
            gout: f(mt * c.d_inner)?,
            core: f(c.d_inner)?,
            core_s: f(if taps.is_some() { c.v_heads * c.d_state * c.d_state } else { 1 })?,
            qkv: f(mt * (2 * c.n_head * c.head_dim + 2 * c.n_kv * c.head_dim))?,
            iqk: f(mt * (c.idx_heads * c.idx_dim + c.idx_dim))?,
            q: f(mt * c.n_head * c.head_dim)?,
            ag: f(mt * c.n_head * c.head_dim)?,
            att: f(mt * c.n_head * c.head_dim)?,
            part: f(mt * ATTN_SPLITS * c.n_head * c.head_dim)?,
            ml: f(mt * ATTN_SPLITS * c.n_head * 2)?,
            iqo: f(mt * c.idx_heads * c.idx_dim)?,
            score: f(mt * max_blocks.max(1))?,
            idxc: f(mt * c.qsa_width(4))?,
            nsel: f(mt)?,
            hist: f(mt * 4097)?,
            cand: f(mt * 2 * 2560)?,
            rl: f(mt * (c.n_experts + 1))?,
            sel: f(mt * c.n_used)?,
            wts: f(mt * c.n_used)?,
            eg: f(c.n_used * c.inter)?,
            eu: f(c.n_used * c.inter)?,
            eh: f(c.n_used * c.inter)?,
            ey: f(c.n_used * d)?,
            sgu: f(mt * 2 * c.sh_inter)?,
            sh: f(mt * c.sh_inter)?,
            shy: f(mt * d)?,
            pk: f(mt * hc * d)?,
            pv: f(mt * d)?,
            ple_dbg: (f(hc)?, f(hc * d)?, f(hc * d)?),
            logits: f(mt * c.vocab)?,
            l_last: if dump { Some(f(c.n_layers * hc * d)?) } else { None },
            l_sel: f(c.n_layers * c.n_used)?,
            l_wts: f(c.n_layers * c.n_used)?,
            pos: 0,
            toks: vec![],
            max_ctx,
            qsa_sel: if qsa_wide { ["qwen_idx_select_w4", "qwen_idx_select_mt_w4"] } else { ["qwen_idx_select", "qwen_idx_select_mt"] },
            qsa_smem: if qsa_wide { QSA_W4_SMEM } else { 0 },
            taps,
            elastic,
            mtab,
            mtab_host: Vec::new(),
            mtab_dirty: 0,
            mtab_img: None,
            imgs: Arc::new(vec![]),
            ablate,
            ablate_embd,
            ablate_on: true,
            ple_table: {
                let t = PleTable::new(gg)?;
                // QW_PLE_LOCK=0: read the table through the page cache on demand
                if !c.ple_layers.is_empty() && !std::env::var("QW_PLE_LOCK").is_ok_and(|v| v == "0") {
                    t.lock(o.load_threads, hybrid::LOAD_RESERVE);
                }
                t
            },
            layers,
            head_hc,
            head,
            k,
            hyb,
            _arena: arena,
            c,
            gg,
            g,
        };
        m.g.sync()?;
        eprintln!("qwen: ready in {:.1} s", t0.elapsed().as_secs_f64());
        Ok(m)
    }

    fn launch(&self, name: &str, grid: (u32, u32, u32), block: u32, args: &[Arg]) -> Result<()> {
        self.launch_smem(name, grid, block, 0, args)
    }

    fn launch_smem(&self, name: &str, grid: (u32, u32, u32), block: u32, smem: u32, args: &[Arg]) -> Result<()> {
        let k = *self.k.get(name).with_context(|| format!("kernel {name} not loaded"))?;
        self.g.launch(k, grid, block, smem, args)
    }

    fn dp(&self) -> u64 {
        self.stage.ptr
    }

    /// the M-RoPE table's address for the rope kernels and the drafter's (`QwenMtp::set_mrope`; 0: no image input, the
    /// rotary position is the cell)
    pub fn mtab_ptr(&self) -> u64 {
        self.mtab.as_ref().map_or(0, |b| b.ptr)
    }

    /// Extend the active image request's M-RoPE table on demand before any kernel reads cells up to `need_cells`.
    fn ensure_mtab(&mut self, need_cells: usize) -> Result<()> {
        let Some((filled, delta)) = self.mtab_img else { return Ok(()) };
        let want = need_cells.min(self.max_ctx);
        if want <= filled {
            return Ok(());
        }
        let b = self.mtab.as_ref().expect("a table holding positions");
        let new_end = (want + 4096).min(self.max_ctx);
        self.mtab_host.clear();
        self.mtab_host.reserve((new_end - filled) * 3);
        for c in filled..new_end {
            let p = (c as i64 + delta) as i32;
            self.mtab_host.extend_from_slice(&[p, p, p]);
        }
        self.g.htod_sync(b.ptr + (filled * 3 * 4) as u64, &self.mtab_host)?;
        self.mtab_img = Some((new_end, delta));
        self.mtab_dirty = self.mtab_dirty.max(new_end);
        Ok(())
    }

    /// The images of the request about to run over `ids` (its whole prompt), or none: their positions into the M-RoPE
    /// table (the cells of `ids` as `image::plan` lays them out, every later cell at cell + delta) and their rows for
    /// the batched prefill. Before anything of the request runs: a snapshot's restore re-pools keys at these positions.
    /// Synchronous.
    pub fn set_images(&mut self, ids: &[u32], imgs: &Arc<Vec<QwenImage>>) -> Result<()> {
        if imgs.is_empty() {
            self.mtab_img = None;
            if self.mtab_dirty > 0 {
                let b = self.mtab.as_ref().expect("a table holding positions");
                let n = self.mtab_dirty;
                self.mtab_host.clear();
                self.mtab_host.reserve(n * 3);
                for p in 0..n as i32 {
                    self.mtab_host.extend_from_slice(&[p, p, p]);
                }
                self.g.htod_sync(b.ptr, &self.mtab_host)?;
                self.mtab_dirty = 0;
            }
            self.imgs = Arc::new(vec![]);
            return Ok(());
        }
        let b = self.mtab.as_ref().context("a request with images: the engine was loaded without image input (Opts::images)")?;
        ensure!(ids.len() <= self.max_ctx, "a prompt of {} tokens in a context of {}", ids.len(), self.max_ctx);
        let plan = image::plan(ids, imgs, self.c.dim)?;
        if plan.delta == 0 {
            let upload_end = ids.len().max(self.mtab_dirty);
            if upload_end > 0 {
                self.mtab_host.clear();
                self.mtab_host.reserve(upload_end * 3);
                self.mtab_host.extend_from_slice(&plan.mrope);
                for c in ids.len()..upload_end {
                    let p = c as i32;
                    self.mtab_host.extend_from_slice(&[p, p, p]);
                }
                self.g.htod_sync(b.ptr, &self.mtab_host)?;
            }
            self.mtab_dirty = ids.len();
            self.mtab_img = None;
        } else {
            let reach = (ids.len() + 4096).min(self.max_ctx);
            self.mtab_host.clear();
            self.mtab_host.reserve(reach * 3);
            self.mtab_host.extend_from_slice(&plan.mrope);
            for c in ids.len()..reach {
                let p = (c as i64 + plan.delta) as i32;
                self.mtab_host.extend_from_slice(&[p, p, p]);
            }
            if !self.mtab_host.is_empty() {
                self.g.htod_sync(b.ptr, &self.mtab_host)?;
            }
            self.mtab_dirty = self.mtab_dirty.max(reach);
            self.mtab_img = Some((reach, plan.delta));
        }
        self.imgs = imgs.clone();
        Ok(())
    }

    /// whether cells [a, b) hold the current request's image rows (those go through the batched prefill only)
    pub fn image_cells_in(&self, a: usize, b: usize) -> bool {
        image::any_in(&self.imgs, a, b)
    }

    /// The dense GEMVs' kernels (`dense_mma`; another arithmetic, so plain and speculative decoding compare within one
    /// setting); drops the captured graphs when it changes. Synchronous.
    pub fn set_dense_mma(&mut self, mode: u8) -> Result<()> {
        ensure!(mode <= 2, "dense_mma {mode}: 0, 1 or 2");
        if mode != self.dense_mma {
            self.g.sync()?;
            self.graphs.clear();
            self.dense_mma = mode;
        }
        Ok(())
    }

    /// The hc mixers' kernels (`mix_mma`; another arithmetic, as `set_dense_mma`); drops the captured graphs when it
    /// changes. Synchronous.
    pub fn set_mix_mma(&mut self, on: bool) -> Result<()> {
        if on != self.mix_mma {
            self.g.sync()?;
            self.graphs.clear();
            self.mix_mma = on;
        }
        Ok(())
    }

    /// QW_MIXM_OPT toggle (`qw_mixm_a_opt` vs `qw_mixm_a`, bit-exact); drops captured graphs when it changes.
    pub fn set_mixm_opt(&mut self, on: bool) -> Result<()> {
        if on != self.mixm_opt {
            self.g.sync()?;
            self.graphs.clear();
            self.mixm_opt = on;
        }
        Ok(())
    }

    /// QW_MIXM_CL toggle (`qw_mixm_a_cl_p4` + `qw_mixm_b_w_p4` vs the opt kernels, bit-exact); drops captured graphs
    /// when it changes. Synchronous.
    pub fn set_mixm_cl(&mut self, on: bool) -> Result<()> {
        if on != self.mixm_cl {
            self.g.sync()?;
            self.graphs.clear();
            self.mixm_cl = on;
        }
        Ok(())
    }

    /// The kernels of the GEMVs of fewer than 2048 rows (`few_mma`; another arithmetic, as `set_dense_mma`); drops the
    /// captured graphs when it changes. Synchronous.
    pub fn set_few_mma(&mut self, on: bool) -> Result<()> {
        if on != self.few_mma {
            self.g.sync()?;
            self.graphs.clear();
            self.few_mma = on;
        }
        Ok(())
    }

    /// Kernel benchmark (tests/gpu_qwen_mix.rs): `iters` hc mixers of layer `l` (side 0: attention, 1: FFN) over `t`
    /// rows of the current residual, timed by events (microseconds per mixer), and its outputs after the last: h
    /// [t][dim], lo [t][rank], inj [t][hc] (empty without inject rows), rs [t][hc].
    pub fn bench_hc_mix(&mut self, l: usize, side: usize, t: usize, iters: usize) -> Result<(f64, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>)> {
        ensure!(t >= 1 && t <= MAXT && l < self.layers.len(), "bench_hc_mix: t {t}, layer {l}");
        let w = if side == 0 { &self.layers[l].hc_attn } else { &self.layers[l].hc_ffn };
        let (d, r, hc) = (self.c.dim, self.c.hc_rank, self.c.hc);
        self.g.sync()?;
        // outputs poisoned (NaN) first: a kernel that leaves one unwritten cannot pass for its predecessor's
        for (p, n) in [(self.h.ptr, t * d), (self.lo.ptr, t * r), (self.inj.ptr, t * hc), (self.rs.ptr, t * hc)] {
            self.g.memset_u32(p, 0x7fc0_dead, n)?;
        }
        let (a, b) = (self.g.timed_event()?, self.g.timed_event()?);
        self.g.record(a, false)?;
        for _ in 0..iters {
            self.hc_mix(w, -2, side, t)?;
        }
        self.g.record(b, false)?;
        self.g.sync()?;
        let us = self.g.elapsed_ms(a, b)? as f64 * 1000.0 / iters as f64;
        let inj = if w.inject.is_some() { self.g.download(self.inj.ptr, t * hc)? } else { vec![] };
        Ok((us, self.g.download(self.h.ptr, t * d)?, self.g.download(self.lo.ptr, t * r)?, inj, self.g.download(self.rs.ptr, t * hc)?))
    }

    /// The tensor-core GEMV of an n x k q6p (q8r) matrix under `dense_mma` and its k slices (warps per 16 rows): 4 for
    /// tall matrices, else 8 or 5 (more warps per SM); None: the CUDA-core kernels
    fn mma_kernel(&self, q8: bool, n: usize, k: usize, few: bool) -> Option<(&'static str, u32)> {
        if self.dense_mma == 0 || (few && !self.few_mma) || n % 16 != 0 {
            return None;
        }
        const NKS: [usize; 3] = [4, 5, 8];
        let order: [usize; 3] = if n < 8192 { [2, 1, 0] } else { [0, 1, 2] };
        let i = order.into_iter().find(|&i| k % (128 * NKS[i]) == 0)?;
        let table = if self.mma_no_ovld { &MMA_KERNELS_OPT } else { &MMA_KERNELS };
        Some((table[q8 as usize][self.dense_mma as usize - 1][i], NKS[i] as u32))
    }

    /// y [t][rows] = W x [t][cols] (one weight read for the t tokens)
    fn gemv(&self, w: &QMat, x: u64, y: u64, t: usize) -> Result<()> {
        let (n, k) = (w.rows, w.cols);
        let (ni, ki, ti) = (Arg::I(n as i32), Arg::I(k as i32), Arg::I(t as i32));
        let few = n < 2048;
        // the T-generic kernels for every T: a verify row then has exactly step()'s arithmetic (the T = 1 variants
        // differ in the last bits, which 48 layers amplify to ~0.3 logits)
        let one = false;
        match &w.kind {
            WKind::Q6 { hi, sc, d } => {
                if one {
                    let args = [Arg::P(w.buf.ptr), Arg::P(x), Arg::P(y), ni, ki, Arg::P(hi.ptr), Arg::P(sc.ptr), Arg::P(d.ptr)];
                    if few { self.launch("gemv_q6p_sk1", (n as u32, 1, 1), 128, &args) } else { self.launch("gemv_q6p1", ((n as u32).div_ceil(8), 1, 1), 128, &args) }
                } else {
                    let args = [Arg::P(w.buf.ptr), Arg::P(x), Arg::P(y), ni, ki, ti, ki, ni, Arg::P(hi.ptr), Arg::P(sc.ptr), Arg::P(d.ptr)];
                    if let Some((name, nks)) = self.mma_kernel(false, n, k, few) {
                        // every T on tensor cores: the same kernel for plain and verify passes (exact), a window's
                        // rows cost little more than one
                        self.launch(name, ((n / 16) as u32, 1, 1), 32 * nks, &args)
                    } else if few && t >= 2 {
                        // verify windows: 4 rows per block (same arithmetic)
                        self.launch("gemv_q6p_sk4", ((n as u32).div_ceil(4), 1, 1), 128, &args)
                    } else if few {
                        self.launch("gemv_q6p_sk", (n as u32, 1, 1), 128, &args)
                    } else if t >= 2 {
                        // verify windows: the activation rows staged per block of 32 rows (same arithmetic)
                        let kx = *self.k.get("gemv_q6p_xs").context("kernel gemv_q6p_xs not loaded")?;
                        self.g.launch(kx, ((n as u32).div_ceil(32), 1, 1), 256, (2 * t * 2048) as u32, &args)
                    } else {
                        self.launch("gemv_q6p", ((n as u32).div_ceil(8), 1, 1), 128, &args)
                    }
                }
            }
            WKind::Q8 { d } => {
                let args = [Arg::P(w.buf.ptr), Arg::P(x), Arg::P(y), ni, ki, ti, ki, ni, Arg::P(d.ptr)];
                if let Some((name, nks)) = self.mma_kernel(true, n, k, few) {
                    self.launch(self.pf_name(name), ((n / 16) as u32, 1, 1), 32 * nks, &args)
                } else if few {
                    self.launch(if one { "gemv_q8r_sk1" } else { "gemv_q8r_sk" }, (n as u32, 1, 1), 128, &args)
                } else if one && k <= 5120 {
                    self.launch("gemv_q8r1", ((n as u32).div_ceil(4), 1, 1), 128, &args)
                } else if t >= 2 {
                    let kx = *self.k.get("gemv_q8r_xs").context("kernel gemv_q8r_xs not loaded")?;
                    self.g.launch(kx, ((n as u32).div_ceil(32), 1, 1), 256, (2 * t * 2048) as u32, &args)
                } else {
                    self.launch("gemv_q8r", ((n as u32).div_ceil(4), 1, 1), 128, &args)
                }
            }
            WKind::F32 => {
                let args = [Arg::P(w.buf.ptr), Arg::P(x), Arg::P(y), ni, ki, ti, ki, ni];
                if few { self.launch("gemv_f32_sk", (n as u32, 1, 1), 128, &args) } else { self.launch("gemv_f32", ((n as u32).div_ceil(4), 1, 1), 128, &args) }
            }
            WKind::Bf16 if self.few_mma && n % 16 == 0 && k % 64 == 0 => {
                // tensor cores, every T (the same kernel for plain and verify passes)
                self.launch("gemv_bf16_mma8", ((n / 16) as u32, 1, 1), 256, &[Arg::P(w.buf.ptr), Arg::P(x), Arg::P(y), ni, ki, ti, ki, ni])
            }
            WKind::Bf16 => {
                if few && one {
                    self.launch("gemv_bf16_sk1", (n as u32, 1, 1), 128, &[Arg::P(w.buf.ptr), Arg::P(x), Arg::P(y), ni, ki])
                } else if few && t >= 2 {
                    // [qwen35b-perf] 2 rows a block when 4 leave most SMs idle (the router: 257 rows), the same arithmetic
                    let rb = if n < 4 * 256 && !std::env::var("QW_SK2").is_ok_and(|v| v == "0") { 2 } else { 4 };
                    self.launch(if rb == 2 { "gemv_bf16_sk2" } else { "gemv_bf16_sk4" }, ((n as u32).div_ceil(rb), 1, 1), 128, &[Arg::P(w.buf.ptr), Arg::P(x), Arg::P(y), ni, ki, ti, ki, ni])
                } else if few {
                    self.launch("gemv_bf16_sk", (n as u32, 1, 1), 128, &[Arg::P(w.buf.ptr), Arg::P(x), Arg::P(y), ni, ki, ti, ki, ni])
                } else {
                    self.launch("gemv_bf16", ((n as u32).div_ceil(4), 1, 1), 128, &[Arg::P(w.buf.ptr), Arg::P(x), Arg::P(y), ni, ki, ti, ki, ni])
                }
            }
        }
    }

    /// QW_TAPS: append n floats at ptr to <key>.f32 when `layer` is tapped (layer < 0: always)
    fn tap(&self, key: &str, layer: i64, ptr: u64, n: usize) -> Result<()> {
        let Some(t) = &self.taps else { return Ok(()) };
        if layer >= 0 && !t.layers.contains(&(layer as usize)) {
            return Ok(());
        }
        let v: Vec<f32> = self.g.download(ptr, n)?;
        let mut files = t.files.borrow_mut();
        let f = match files.entry(key.to_string()) {
            std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
            std::collections::hash_map::Entry::Vacant(e) => e.insert(std::fs::File::create(t.dir.join(format!("{key}.f32")))?),
        };
        f.write_all(unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) })?;
        Ok(())
    }

    /// hc mixer of t tokens: res -> self.h (and the inject weights in self.inj)
    fn hc_mix(&self, w: &HcW, l: i64, side: usize, t: usize) -> Result<()> {
        self.hc_mix_pf(w, l, side, t, None)
    }

    /// `hc_mix`; `next`: the pass's next hc mixer, whose weights qw_mixm_b_w_p4 requests into L2 (a hint)
    fn hc_mix_pf(&self, w: &HcW, l: i64, side: usize, t: usize, next: Option<&HcW>) -> Result<()> {
        let (d, eps) = (self.c.dim, self.c.eps);
        let r = self.c.hc_rank;
        ensure!(r <= 320 && r % 4 == 0, "qw_mix_b stages lo [T][{r}] in QW_RMAX = 320 columns of float4s");
        let (dq, dd) = w.down.q8()?;
        let (uq, ud) = w.up.q8()?;
        let (inj, ni) = match &w.inject {
            Some(m) => (m.bf16()?, self.c.hc),
            None => (0, 0),
        };
        let a_args = [Arg::P(self.res.ptr), Arg::P(self.ssq.ptr), Arg::P(w.norm.ptr), Arg::P(dq), Arg::P(dd), Arg::I(r as i32), Arg::P(inj), Arg::P(self.lo.ptr), Arg::P(self.inj.ptr), Arg::P(self.rs.ptr), Arg::I(d as i32), Arg::F(eps), Arg::I(t as i32)];
        let b_args = [Arg::P(self.res.ptr), Arg::P(self.rs.ptr), Arg::P(w.norm.ptr), Arg::P(uq), Arg::P(ud), Arg::I(r as i32), Arg::P(self.lo.ptr), Arg::P(self.h.ptr), Arg::I(d as i32), Arg::I(t as i32)];
        if self.mix_mma {
            // tensor cores, every T: 16 down rows x k slices per block (the slice's last block finishes them), then 16
            // outputs of every stream per block
            let mut a = a_args.to_vec();
            a.extend([Arg::P(self.mix_part.ptr), Arg::P(self.mix_cnt.ptr)]);
            let p4 = mixm_per(&self.c) == 4;
            if self.mixm_cl && p4 && d == 2048 && self.g.arch >= 90 && (ni == 0 || (ni == MIXM_KS && r / 16 >= ni)) {
                // clusters of 4 (rank = k slice = stream): 16 down rows a cluster, inject row b in cluster b
                let k = *self.k.get("qw_mixm_a_cl_p4").context("kernel qw_mixm_a_cl_p4 not loaded")?;
                self.g.launch_cluster(k, ((r / 16 * MIXM_KS) as u32, 1, 1), (32 * MIXM_NW) as u32, 0, &a_args, MIXM_KS as u32)?;
            } else if self.mixm_opt && ni.is_multiple_of(2) {
                let name = if p4 { "qw_mixm_a_opt_p4" } else { "qw_mixm_a_opt" };
                self.launch(self.pf_name(name), ((r / 16 * MIXM_KS + ni / 2) as u32, 1, 1), (32 * MIXM_NW) as u32, &a)?;
            } else {
                let name = if p4 { "qw_mixm_a_p4" } else { "qw_mixm_a" };
                self.launch(name, ((r / 16 * MIXM_KS + ni) as u32, 1, 1), (32 * MIXM_NW) as u32, &a)?;
            }
            if self.mixm_cl && p4 {
                // 4 outputs of every stream a warp, mixm_b_nw warps a block; mixm_pdl: the next kernel launches early;
                // mixm_l2pf: the next mixer's weights (Q8_0 down + scales, inject rows, up + scales) into L2
                let nw = self.mixm_b_nw;
                let mut b = b_args.to_vec();
                b.push(Arg::I(self.mixm_pdl as i32));
                let mut pf = [(0u64, 0usize); 5];
                if let Some(nx) = next.filter(|_| self.mixm_l2pf) {
                    let ((nq, nd), (mq, md)) = (nx.down.q8()?, nx.up.q8()?);
                    let (dn, un) = (nx.down.rows * nx.down.cols, nx.up.rows * nx.up.cols);
                    pf[0] = (nq, dn);
                    pf[1] = (nd, dn / 16);
                    pf[2] = match &nx.inject {
                        Some(m) => (m.bf16()?, m.rows * m.cols * 2),
                        None => (0, 0),
                    };
                    pf[3] = (mq, un);
                    pf[4] = (md, un / 16);
                }
                for (p, n) in pf {
                    b.extend([Arg::P(p), Arg::I(n as i32)]);
                }
                self.launch("qw_mixm_b_w_p4", ((d / (4 * nw)) as u32, 1, 1), (32 * nw) as u32, &b)?;
            } else {
                let b_name = match (self.mixm_b_opt, p4) {
                    (true, true) => "qw_mixm_b_opt_p4",
                    (true, false) => "qw_mixm_b_opt",
                    (false, true) => "qw_mixm_b_p4",
                    (false, false) => "qw_mixm_b",
                };
                self.launch(self.pf_name(b_name), ((d / 16) as u32, 1, 1), 128, &b_args)?;
            }
        } else {
            // one launch for all t tokens (each weight row read once); verify windows: 4 down rows and 2 tokens per
            // block (same arithmetic)
            let (name, nb, ng) = if t >= 2 && r % 4 == 0 { ("qw_mix_a4", r / 4 + ni, t.div_ceil(2)) } else { ("qw_mix_a", r + ni, 1) };
            self.launch(name, (nb as u32, ng as u32, 1), 128, &a_args)?;
            self.launch("qw_mix_b", ((d as u32).div_ceil(4), 1, 1), 128, &b_args)?;
        }
        if l >= 0 {
            self.tap(&format!("hc_mixed-{l}#{side}"), l, self.h.ptr, d)?;
            if w.inject.is_some() {
                self.tap(&format!("hc_inject-{l}#{side}"), l, self.inj.ptr, self.c.hc)?;
            }
            if self.taps.as_ref().is_some_and(|t| t.layers.contains(&(l as usize))) {
                self.launch("qw_mix_xn", ((d / 256) as u32, self.c.hc as u32, 1), 256, &[Arg::P(self.res.ptr), Arg::P(self.rs.ptr), Arg::P(w.norm.ptr), Arg::P(self.xn.ptr), Arg::I(d as i32)])?;
                self.tap(&format!("hc_norm-{l}#{side}"), l, self.xn.ptr, self.c.hc * d)?;
            }
        } else {
            self.tap("result_norm#0", -1, self.h.ptr, d)?;
        }
        Ok(())
    }

    /// LUMA_ABLATE vectors are loaded.
    pub fn has_ablate(&self) -> bool {
        !self.ablate.is_empty() || self.ablate_embd.is_some()
    }

    /// Whether LUMA_ABLATE is loaded and enabled for the current request.
    pub fn ablate_active(&self) -> bool {
        self.ablate_on && self.has_ablate()
    }

    /// Enable or disable LUMA_ABLATE for subsequent prefill and decode passes.
    pub fn set_ablate(&mut self, on: bool) {
        self.ablate_on = on;
    }

    pub(crate) fn has_ablate_site(&self, l: usize, site: usize) -> bool {
        self.ablate_on && self.ablate.get(l).and_then(|s| s[site].as_ref()).is_some()
    }

    /// LUMA_ABLATE: project out layer `l`'s `site` (ABL_*) basis from `rows` rows of `ld` floats at `y` in place.
    pub(crate) fn ablate_rows(&self, l: usize, site: usize, y: u64, rows: usize, ld: usize) -> Result<()> {
        if !self.ablate_on || rows == 0 {
            return Ok(());
        }
        let Some(s) = self.ablate.get(l).and_then(|x| x[site].as_ref()) else {
            return Ok(());
        };
        self.launch(
            "qw_ablate_rows",
            (rows as u32, 1, 1),
            1024,
            &[Arg::P(y), Arg::P(s.buf.ptr), Arg::I(self.c.dim as i32), Arg::I(ld as i32), Arg::I(s.rank as i32)],
        )
    }

    fn hc_post(&self, out: u64, t: usize) -> Result<()> {
        let (d, hc) = (self.c.dim, self.c.hc);
        self.launch(self.pf_name("qw_hc_post"), ((d / 256) as u32, hc as u32, t as u32), 256, &[Arg::P(self.res.ptr), Arg::P(out), Arg::P(self.inj.ptr), Arg::P(self.ssq.ptr), Arg::I(d as i32), Arg::I(hc as i32)])
    }

    /// [qwen4-35b] whether the FFN's routed + shared combine folds into its hc_post (`qw_hc_post_moe_pf`): the all-GPU
    /// passes with QW_PF_L2, not with the taps (they read the FFN output)
    fn fuse_moe_post(&self) -> bool {
        self.taps.is_none() && self.hyb.is_some() && self.all_gpu() && self.pf_l2.unwrap_or_else(|| self.all_gpu())
    }

    /// the FFN's hc_post with qw_moe_out_gpu's combine of the routed sum and the gated shared expert folded in
    fn hc_post_moe(&self, t: usize) -> Result<()> {
        let c = &self.c;
        let (d, hc) = (c.dim, c.hc);
        let hy = self.hyb.as_ref().context("the fused FFN hc_post needs the hybrid expert store")?;
        let sgate = self.rl.ptr + (c.n_experts * 4) as u64;
        self.launch(
            "qw_hc_post_moe_pf",
            ((d / 256) as u32, hc as u32, t as u32),
            256,
            &[Arg::P(self.res.ptr), Arg::P(hy.ygpu.ptr), Arg::P(self.shy.ptr), Arg::P(sgate), Arg::I((c.n_experts + 1) as i32), Arg::P(self.inj.ptr), Arg::P(self.ssq.ptr), Arg::I(d as i32), Arg::I(hc as i32)],
        )
    }

    /// `verify`: snapshot the conv history first (commit rebuilds it for fewer kept tokens)
    fn ple(&self, l: usize, w: &PleW, t: usize, verify: bool) -> Result<()> {
        let c = &self.c;
        let emb = self.stage.ptr + ((DP_N + MAXT * c.dim) * 4) as u64;
        self.tap("ple_embd#0", -1, emb, c.dim)?;
        if self.use_branch() {
            // [qwen35b-perf] the value GEMV on the aux stream beside the key's
            self.on_branch(|| self.gemv(&w.value, emb, self.pv.ptr, t))?;
            self.gemv(&w.key, emb, self.pk.ptr, t)?;
            self.join()?;
        } else {
            self.gemv(&w.key, emb, self.pk.ptr, t)?;
            self.gemv(&w.value, emb, self.pv.ptr, t)?;
        }
        self.ablate_rows(l, ABL_PLE, self.pv.ptr, t, c.dim)?;
        if verify && t > 1 {
            self.g.dtod(self.snap_ple.ptr, w.st.ptr, w.st.bytes)?;
        }
        let (gd, gv, co) = &self.ple_dbg;
        let dbg = |b: &Buf| if t == 1 { b.ptr } else { 0 };
        if t > 1 && self.taps.is_none() && !std::env::var("QW_PLE_PAR").is_ok_and(|v| v == "0") {
            // [qwen35b-perf] the tokens in parallel (qw_ple's T-long loop took 140 us at T = 8); QW_PLE_PAR=0: qw_ple
            let (hc, d) = (c.hc as u32, c.dim);
            self.launch("qw_ple_x", (hc, t as u32, 1), 1024, &[Arg::P(self.res.ptr), Arg::P(self.pk.ptr), Arg::P(self.pv.ptr), Arg::P(w.nk.ptr), Arg::P(w.nq.ptr), Arg::P(w.nc.ptr), Arg::P(self.ple_nrm.ptr), Arg::P(self.ple_gates.ptr), Arg::I(d as i32), Arg::F(c.eps)])?;
            self.launch("qw_ple_conv", (hc, t as u32, 1), 1024, &[Arg::P(self.res.ptr), Arg::P(self.pv.ptr), Arg::P(w.nc.ptr), Arg::P(self.ple_nrm.ptr), Arg::P(self.ple_gates.ptr), Arg::P(w.conv.ptr), Arg::P(w.st.ptr), Arg::P(0), Arg::P(0), Arg::P(self.ssq.ptr), Arg::I(d as i32)])?;
            let ch = c.hc * d;
            return self.launch("qw_ple_state", ((ch as u32).div_ceil(256), 1, 1), 256, &[Arg::P(self.ple_nrm.ptr), Arg::P(w.st.ptr), Arg::I(ch as i32), Arg::I(t as i32)]);
        }
        self.launch(
            "qw_ple",
            (c.hc as u32, 1, 1),
            1024,
            &[Arg::P(self.res.ptr), Arg::P(self.pk.ptr), Arg::P(self.pv.ptr), Arg::P(w.nk.ptr), Arg::P(w.nq.ptr), Arg::P(w.nc.ptr), Arg::P(w.conv.ptr), Arg::P(w.st.ptr), Arg::P(dbg(gd)), Arg::P(dbg(gv)), Arg::P(dbg(co)), Arg::I(c.dim as i32), Arg::F(c.eps), Arg::P(self.ssq.ptr), Arg::I(t as i32), Arg::P(self.ple_nrm.ptr)],
        )?;
        let li = l as i64;
        self.tap(&format!("ple_gate-{l}#0"), li, gd.ptr, c.hc)?;
        self.tap(&format!("ple_gated_value-{l}#0"), li, gv.ptr, c.hc * c.dim)?;
        self.tap(&format!("ple_conv_out-{l}#0"), li, co.ptr, c.hc * c.dim)?;
        Ok(())
    }

    /// GDN layer `l` (its index among the GDN layers: gi) for t tokens: `par` = None the T = 1 / prompt kernels on the
    /// settled states, Some(parity) a verify window through qw_gdn_verify (deferred commit)
    fn gdn(&self, l: usize, gi: usize, w: &GdnW, t: usize, par: Option<usize>) -> Result<()> {
        let c = &self.c;
        let li = l as i64;
        let cd = c.conv_dim();
        let ld = cd + c.d_inner;
        let nv = c.v_heads;
        ensure!(((cd == 80 * 128 && nv == 48) || (cd == 64 * 128 && nv == 32)) && c.k_heads == 16, "qwen_gdn.cuh is built for 10240/48 or 8192/32 conv channels / v_heads");
        let (qkvz, ab) = (self.qkvz.ptr, self.ab.ptr);
        if self.use_branch() {
            // alpha / beta (a few blocks) on the aux stream beside qkvz's
            self.on_branch(|| self.gemv(&w.ab, self.h.ptr, ab, t))?;
            self.gemv(&w.qkvz, self.h.ptr, qkvz, t)?;
            self.join()?;
        } else {
            self.gemv(&w.qkvz, self.h.ptr, qkvz, t)?;
            self.gemv(&w.ab, self.h.ptr, ab, t)?;
        }
        if let Some(p) = par {
            self.gdn_verify(gi, w, p, qkvz, ab, t)?;
            return self.gemv(&w.out, self.gout.ptr, self.o.ptr, t);
        }
        let conv_k = if nv == 32 { "qw_gdn_conv_hv32" } else { "qw_gdn_conv" };
        self.launch(conv_k, ((cd / 128) as u32, t.div_ceil(16) as u32, 1), 128, &[Arg::P(qkvz), Arg::I(ld as i32), Arg::P(w.conv.ptr), Arg::P(w.conv_st.ptr), Arg::P(self.cy.ptr), Arg::I(t as i32), Arg::I(1), Arg::F(c.eps)])?;
        if self.taps.is_some() {
            // the raw core output (llama.cpp attn_output) for the taps: a copy of the state, stepped without the norm
            self.g.dtod(self.core_s.ptr, w.s.ptr, w.s.bytes)?;
            self.launch("qw_gdn_step", (nv as u32, 1, 1), 512, &[Arg::P(self.cy.ptr), Arg::P(ab), Arg::P(ab + (nv * 4) as u64), Arg::P(w.dt.ptr), Arg::P(w.a.ptr), Arg::P(self.core_s.ptr), Arg::P(0), Arg::P(w.norm.ptr), Arg::P(self.core.ptr), Arg::F(c.eps)])?;
        }
        for j in 0..t {
            let (y, a, z) = (self.cy.ptr + (j * cd * 4) as u64, ab + (j * 2 * nv * 4) as u64, qkvz + ((j * ld + cd) * 4) as u64);
            // the pass's first step of the layer may load its state before the PDL wait (QW_PF_L2)
            self.launch(
                if j == 0 { self.pf_name("qw_gdn_step") } else { "qw_gdn_step" },
                (nv as u32, 1, 1),
                512,
                &[Arg::P(y), Arg::P(a), Arg::P(a + (nv * 4) as u64), Arg::P(w.dt.ptr), Arg::P(w.a.ptr), Arg::P(w.s.ptr), Arg::P(z), Arg::P(w.norm.ptr), Arg::P(self.gout.ptr + (j * c.d_inner * 4) as u64), Arg::F(c.eps)],
            )?;
        }
        self.gemv(&w.out, self.gout.ptr, self.o.ptr, t)?;
        self.tap(&format!("linear_attn_qkv_mixed-{l}#0"), li, qkvz, cd)?;
        self.tap(&format!("z-{l}#0"), li, qkvz + (cd * 4) as u64, c.d_inner)?;
        self.tap(&format!("alpha-{l}#0"), li, ab, nv)?;
        self.tap(&format!("attn_output-{l}#0"), li, self.core.ptr, c.d_inner)?;
        self.tap(&format!("final_output-{l}#0"), li, self.gout.ptr, c.d_inner)?;
        self.tap(&format!("linear_attn_out-{l}#0"), li, self.o.ptr, c.dim)?;
        Ok(())
    }

    /// qw_gdn_verify of GDN layer gi: commit the last window's pend_n kept tokens, then run this window's t tokens
    /// (t = 0: commit only; qkvz / ab unused) from conv buffer `par` into 1 - par; outputs (gated norm) into gout
    fn gdn_verify(&self, gi: usize, w: &GdnW, par: usize, qkvz: u64, ab: u64, t: usize) -> Result<()> {
        let c = &self.c;
        let (cd, nv) = (c.conv_dim(), c.v_heads);
        let ld = cd + c.d_inner;
        let v = &self.vgdn[gi];
        let cst = [w.conv_st.ptr, v.cst1.ptr];
        let (z, ab_b, out) = if t == 0 { (0, 0, 0) } else { (qkvz + (cd * 4) as u64, ab + (nv * 4) as u64, self.gout.ptr) };
        let args = [
            Arg::P(if t == 0 { 0 } else { qkvz }),
            Arg::I(ld as i32),
            Arg::P(w.conv.ptr),
            Arg::P(cst[par]),
            Arg::P(v.px[par].ptr),
            Arg::P(cst[1 - par]),
            Arg::P(v.px[1 - par].ptr),
            Arg::P(if t == 0 { 0 } else { ab }),
            Arg::P(ab_b),
            Arg::I((2 * nv) as i32),
            Arg::P(w.dt.ptr),
            Arg::P(w.a.ptr),
            Arg::P(w.s.ptr),
            Arg::P(v.pend.ptr),
            Arg::P(self.pend_n.ptr),
            Arg::P(z),
            Arg::I(ld as i32),
            Arg::P(w.norm.ptr),
            Arg::P(out),
            Arg::I(c.d_inner as i32),
            Arg::I(t as i32),
            Arg::F(c.eps),
        ];
        if self.gdn_v8 && self.gdn_cl && self.g.arch >= 90 && nv == 48 {
            let k = *self.k.get("qw_gdn_verify_cl2_v8_hv48_pf").context("kernel qw_gdn_verify_cl2_v8_hv48_pf not loaded")?;
            return self.g.launch_cluster(k, (nv as u32 * 2, 1, 1), 256, 0, &args, 2);
        }
        let kname = match (self.gdn_v8, nv == 32) {
            (true, true) => self.pf_name("qw_gdn_verify_v8_hv32"),
            (true, false) => self.pf_name("qw_gdn_verify_v8"),
            (false, true) => "qw_gdn_verify_hv32",
            (false, false) => "qw_gdn_verify",
        };
        self.launch(kname, (nv as u32, 1, 1), 512, &args)
    }

    /// full attention + QSA (qwen_attn.cuh) for t tokens at positions dp[0]..: the selection runs every token (dense,
    /// all visible cells, up to 2051)
    fn attn(&self, l: usize, w: &AttnW, t: usize) -> Result<()> {
        let c = &self.c;
        let li = l as i64;
        let (hd, kvd) = (c.n_head * c.head_dim, c.n_kv * c.head_dim);
        let (cap, capb) = (self.max_ctx, self.max_ctx / 4);
        let (ldq, ldi) = (2 * hd + 2 * kvd, c.idx_heads * c.idx_dim + c.idx_dim);
        let hq16 = c.n_head == 16;
        ensure!(t == 1 || (((ldq == 13312 && !hq16) || (ldq == 9216 && hq16)) && ldi == 640), "unexpected attention widths");
        let (ks, vs) = (w.ks.as_ref().map_or(0, |b| b.ptr), w.vs.as_ref().map_or(0, |b| b.ptr));
        let dp = Arg::P(self.dp());
        let (ti, zero) = (Arg::I(t as i32), Arg::I(0));
        let (qo, go) = (self.q.ptr, self.ag.ptr);
        let iqo = self.iqo.ptr;
        let strided = self.attn_opt && self.taps.is_none() && t > 1;
        // q / k / v's prep (from the qkv rows at qf, kr, vr) and the indexer's chain (from iq, ik: its prep, pool, block
        // scores, candidates, selection), independent of each other until the attention
        let qkv_prep = |qf: u64, kr: u64, vr: u64| -> Result<()> {
            if strided {
                let qkv_k = if hq16 { "qwen_qkv_prep_strided_hq16" } else { "qwen_qkv_prep_strided" };
                self.launch(
                    qkv_k,
                    ((c.n_head + 2 * c.n_kv) as u32, t as u32, 1),
                    256,
                    &[Arg::P(self.qkv.ptr), Arg::P(w.qn.ptr), Arg::P(w.kn.ptr), ti, zero, Arg::P(qo), Arg::P(go), Arg::P(w.kc.ptr), Arg::P(w.vc.ptr), Arg::I(cap as i32), Arg::P(ks), Arg::P(vs), dp, Arg::P(self.mtab_ptr())],
                )
            } else {
                let qkv_k = if hq16 { "qwen_qkv_prep_hq16" } else { "qwen_qkv_prep" };
                self.launch(
                    qkv_k,
                    ((c.n_head + 2 * c.n_kv) as u32, t as u32, 1),
                    256,
                    &[Arg::P(qf), Arg::P(kr), Arg::P(vr), Arg::P(w.qn.ptr), Arg::P(w.kn.ptr), ti, zero, Arg::P(qo), Arg::P(go), Arg::P(w.kc.ptr), Arg::P(w.vc.ptr), Arg::I(cap as i32), Arg::P(ks), Arg::P(vs), dp, Arg::P(self.mtab_ptr())],
                )
            }
        };
        let indexer = |iq: u64, ik: u64| -> Result<()> {
            if strided {
                self.launch("qwen_idx_prep_strided_ring", ((c.idx_heads + 1) as u32, t as u32, 1), 128, &[Arg::P(self.iqk.ptr), Arg::P(w.iqn.ptr), ti, zero, Arg::P(iqo), Arg::P(w.kraw.ptr), dp, Arg::P(self.mtab_ptr())])?;
                self.launch("qwen_idx_pool_mt_ring", (t as u32, 1, 1), 128, &[Arg::P(w.kraw.ptr), Arg::P(w.ikn.ptr), Arg::P(w.kblk.ptr), Arg::I(capb as i32), Arg::P(self.dp() + (8 * 4) as u64), Arg::P(self.mtab_ptr())])?;
                let (hist, cand) = (self.hist.ptr, self.cand.ptr);
                let score_mt = if self.attn_decode_opt { "qwen_idx_score_mt_opt" } else { "qwen_idx_score_mt" };
                self.launch(
                    score_mt,
                    ((capb as u32).div_ceil(256), t.div_ceil(8) as u32, 1),
                    256,
                    &[Arg::P(iqo), Arg::P(w.kblk.ptr), Arg::I(capb as i32), ti, zero, Arg::P(self.score.ptr), Arg::I(capb as i32), zero, Arg::P(hist), dp],
                )?;
                self.launch("qwen_idx_cand_mt", ((capb as u32).div_ceil(2048), t as u32, 1), 256, &[Arg::P(self.score.ptr), Arg::I(capb as i32), zero, Arg::P(hist), Arg::P(cand), dp])?;
                self.launch_smem(self.qsa_sel[1], (t as u32, 1, 1), 1024, self.qsa_smem, &[Arg::P(self.score.ptr), Arg::I(capb as i32), zero, Arg::P(self.idxc.ptr), Arg::P(self.nsel.ptr), Arg::P(hist), Arg::P(cand), dp])
            } else {
                self.launch("qwen_idx_prep_ring", ((c.idx_heads + 1) as u32, t as u32, 1), 128, &[Arg::P(iq), Arg::P(ik), Arg::P(w.iqn.ptr), ti, zero, Arg::P(iqo), Arg::P(w.kraw.ptr), dp, Arg::P(self.mtab_ptr())])?;
                for j in 0..t {
                    // the block token j completes, if any (dpos = pos + j)
                    self.launch("qwen_idx_pool_ring", (1, 1, 1), 128, &[Arg::P(w.kraw.ptr), Arg::P(w.ikn.ptr), zero, Arg::P(w.kblk.ptr), Arg::I(capb as i32), Arg::P(0), Arg::P(self.dp() + ((8 + j) * 4) as u64), Arg::P(self.mtab_ptr())])?;
                }
                let (hist, cand) = if t == 1 { (self.hist.ptr, self.cand.ptr) } else { (0, 0) };
                self.launch(
                    "qwen_idx_score",
                    ((capb as u32).div_ceil(256), t.div_ceil(8) as u32, 1),
                    256,
                    &[Arg::P(iqo), Arg::P(w.kblk.ptr), Arg::I(capb as i32), ti, zero, Arg::P(self.score.ptr), Arg::I(capb as i32), zero, Arg::P(hist), dp],
                )?;
                if t == 1 {
                    self.launch("qwen_idx_cand", ((capb as u32).div_ceil(2048), 1, 1), 256, &[Arg::P(self.score.ptr), zero, Arg::P(hist), Arg::P(cand), dp])?;
                }
                self.launch_smem(self.qsa_sel[0], (t as u32, 1, 1), 1024, self.qsa_smem, &[Arg::P(self.score.ptr), Arg::I(capb as i32), zero, Arg::P(self.idxc.ptr), Arg::P(self.nsel.ptr), Arg::P(hist), Arg::P(cand), dp])
            }
        };
        // the rows of q | gate, k, v and iq, ik: the GEMVs' own (strided kernels, or t = 1), else split by copies first
        let (qrow, krow, vrow) = (self.qkv.ptr, self.qkv.ptr + (2 * hd * 4) as u64, self.qkv.ptr + ((2 * hd + kvd) * 4) as u64);
        let (iqrow, ikrow) = (self.iqk.ptr, self.iqk.ptr + (c.idx_heads * c.idx_dim * 4) as u64);
        let (qf, vr);
        if self.use_branch() && (strided || t == 1) {
            // [qwen35b-perf] the indexer's projection and whole chain on the aux stream beside q / k / v's GEMV and prep
            // (qwengine runs its indexer there): the same kernels on the same inputs, so the same bits
            self.on_branch(|| {
                self.gemv(&w.idx, self.h.ptr, self.iqk.ptr, t)?;
                indexer(iqrow, ikrow)
            })?;
            self.gemv(&w.qkv, self.h.ptr, self.qkv.ptr, t)?;
            qkv_prep(qrow, krow, vrow)?;
            self.join()?;
            (qf, vr) = if strided { (0, 0) } else { (qrow, vrow) };
        } else {
            if self.use_branch() {
                // the indexer projection on the aux stream beside q / k / v's
                self.on_branch(|| self.gemv(&w.idx, self.h.ptr, self.iqk.ptr, t))?;
                self.gemv(&w.qkv, self.h.ptr, self.qkv.ptr, t)?;
                self.join()?;
            } else {
                self.gemv(&w.qkv, self.h.ptr, self.qkv.ptr, t)?;
                self.gemv(&w.idx, self.h.ptr, self.iqk.ptr, t)?;
            }
            if strided {
                qkv_prep(0, 0, 0)?;
                indexer(0, 0)?;
                (qf, vr) = (0, 0);
            } else {
                let (qf0, kr, vr0, iq, ik) = if t == 1 {
                    (qrow, krow, vrow, iqrow, ikrow)
                } else {
                    let sp = self.split.ptr;
                    let at = |floats: usize| sp + (MAXT * floats * 4) as u64;
                    let (qf0, kr, vr0, iq, ik) = (sp, at(2 * hd), at(2 * hd + kvd), at(2 * hd + 2 * kvd), at(2 * hd + 2 * kvd + c.idx_heads * c.idx_dim));
                    let sp_k = if hq16 { "qw_split_rows_hq16" } else { "qw_split_rows" };
                    self.launch(sp_k, (t as u32, 5, 1), 256, &[Arg::P(self.qkv.ptr), Arg::P(self.iqk.ptr), Arg::P(qf0), Arg::P(kr), Arg::P(vr0), Arg::P(iq), Arg::P(ik)])?;
                    (qf0, kr, vr0, iq, ik)
                };
                qkv_prep(qf0, kr, vr0)?;
                indexer(iq, ik)?;
                (qf, vr) = (qf0, vr0);
            }
        }
        // the same split for every T: a verify row gets step()'s arithmetic
        let ns = ATTN_SPLITS;
        let attn_k = match (self.attn_decode_opt, hq16) {
            (true, true) => "qwen_attn_opt_hq16",
            (true, false) => "qwen_attn_opt",
            (false, true) => "qwen_attn_hq16",
            (false, false) => "qwen_attn",
        };
        self.launch(
            attn_k,
            (ns as u32, c.n_kv as u32, t as u32),
            256,
            &[Arg::P(qo), Arg::P(w.kc.ptr), Arg::P(w.vc.ptr), Arg::I(cap as i32), Arg::P(self.idxc.ptr), Arg::P(self.nsel.ptr), Arg::P(go), Arg::P(self.gout.ptr), Arg::P(self.part.ptr), Arg::P(self.ml.ptr), Arg::P(ks), Arg::P(vs)],
        )?;
        if ns > 1 {
            let combine_k = match (self.attn_decode_opt, hq16) {
                (true, true) => "qwen_attn_combine_opt_hq16",
                (true, false) => "qwen_attn_combine_opt",
                (false, true) => "qwen_attn_combine_hq16",
                (false, false) => "qwen_attn_combine",
            };
            self.launch(combine_k, (c.n_head as u32, t as u32, 1), 256, &[Arg::P(self.part.ptr), Arg::P(self.ml.ptr), Arg::I(ATTN_SPLITS as i32), Arg::P(go), Arg::P(self.gout.ptr)])?;
        }
        self.gemv(&w.o, self.gout.ptr, self.o.ptr, t)?;
        if self.taps.is_some() {
            self.tap(&format!("Qcur_full-{l}#0"), li, qf, 2 * hd)?;
            self.tap(&format!("Qcur-{l}#0"), li, qo, hd)?;
            self.tap(&format!("Vcur-{l}#0"), li, vr, kvd)?;
            self.tap(&format!("indexer_q-{l}#0"), li, iqo, c.idx_heads * c.idx_dim)?;
            self.tap(&format!("attn_gated-{l}#0"), li, self.gout.ptr, hd)?;
            self.tap(&format!("attn_output-{l}#0"), li, self.o.ptr, c.dim)?;
        }
        Ok(())
    }

    /// `fuse`: the all-GPU combine is left to `hc_post_moe` (`fuse_moe_post`)
    fn ffn(&self, l: usize, w: &FfnW, out: u64, t: usize, fuse: bool) -> Result<()> {
        let c = &self.c;
        let li = l as i64;
        let (d, inter, ku, si) = (c.dim, c.inter, c.n_used, c.sh_inter);
        let ldr = c.n_experts + 1;
        ensure!(c.n_experts % 32 == 0 && ku <= 16, "qw_route: {} experts, top-{ku}", c.n_experts);
        // the shared expert (gated by sigmoid(ffn_gate_inp_shexp . h), the router GEMV's last row) reads h only: with
        // QW_BRANCH it runs on the aux stream beside the router and the routed experts
        let branch = self.use_branch();
        let shared = || -> Result<()> {
            self.gemv(&w.sh_gu, self.h.ptr, self.sgu.ptr, t)?;
            self.launch("qw_swiglu2", ((si as u32).div_ceil(256), t as u32, 1), 256, &[Arg::P(self.sgu.ptr), Arg::P(self.sh.ptr), Arg::I(si as i32)])?;
            self.gemv(&w.sh_down, self.sh.ptr, self.shy.ptr, t)
        };
        if branch {
            self.on_branch(shared)?;
        }
        self.gemv(&w.router, self.h.ptr, self.rl.ptr, t)?;
        let sgate = self.rl.ptr + (c.n_experts * 4) as u64;
        self.launch("qw_route", (t as u32, 1, 1), c.n_experts as u32, &[Arg::P(self.rl.ptr), Arg::I(c.n_experts as i32), Arg::I(ku as i32), Arg::P(self.sel.ptr), Arg::P(self.wts.ptr), Arg::I(ldr as i32)])?;
        let all_gpu = self.all_gpu();
        if let Some(hy) = &self.hyb {
            if !all_gpu {
                // publish h + routes for the CPU worker, then the resident picks here
                let x = hy.xch_dev;
                self.launch(
                    "qw_publish",
                    (1, 1, 1),
                    1024,
                    &[Arg::P(self.h.ptr), Arg::P(self.sel.ptr), Arg::P(self.wts.ptr), Arg::I(d as i32), Arg::I(ku as i32), Arg::I(l as i32), Arg::P(self.dp()), Arg::P(x + hybrid::X as u64), Arg::P(x + hybrid::SEL as u64), Arg::P(x + hybrid::WTS as u64), Arg::P(x + hybrid::LAYER as u64), Arg::P(x + hybrid::GO as u64), Arg::I(t as i32)],
                )?;
            }
            match &hy.store {
                Some(st) => st.run_device_fast(&self.g, l, self.sel.ptr, self.wts.ptr, ku, t, self.h.ptr, hy.ygpu.ptr)?,
                None => self.g.memset(hy.ygpu.ptr, t * d * 4)?,
            }
        } else {
            ensure!(t == 1, "the exact expert path runs one token at a time");
            self.launch(
                "qw_moe_gu",
                ((inter as u32).div_ceil(4), ku as u32, 2),
                128,
                &[Arg::P(self.sel.ptr), Arg::P(w.gate.base), Arg::P(w.up.base), Arg::P(w.gate.stride as u64), Arg::I(w.gate.ty as u32 as i32), Arg::P(self.h.ptr), Arg::P(self.eg.ptr), Arg::P(self.eu.ptr), Arg::I(inter as i32), Arg::I(d as i32)],
            )?;
            let n = ku * inter;
            self.launch("qw_swiglu", ((n as u32).div_ceil(256), 1, 1), 256, &[Arg::P(self.eg.ptr), Arg::P(self.eu.ptr), Arg::P(self.eh.ptr), Arg::I(n as i32)])?;
            self.launch(
                "qw_moe_down",
                ((d as u32).div_ceil(4), ku as u32, 1),
                128,
                &[Arg::P(self.sel.ptr), Arg::P(w.down.base), Arg::P(w.down.stride as u64), Arg::I(w.down.ty as u32 as i32), Arg::P(self.eh.ptr), Arg::P(self.ey.ptr), Arg::I(d as i32), Arg::I(inter as i32)],
            )?;
        }
        if branch {
            self.join()?;
        } else {
            shared()?;
        }
        if let Some(hy) = &self.hyb {
            if all_gpu {
                if !fuse {
                    self.launch("qw_moe_out_gpu", ((d as u32).div_ceil(256), t as u32, 1), 256, &[Arg::P(hy.ygpu.ptr), Arg::P(self.shy.ptr), Arg::P(sgate), Arg::P(out), Arg::I(d as i32), Arg::I(ldr as i32)])?;
                }
            } else {
                self.launch("qw_wait", (1, 1, 1), 32, &[Arg::P(hy.xch_dev + hybrid::DONE as u64), Arg::P(self.dp()), Arg::I(l as i32)])?;
                let yc = hy.xch_dev + hybrid::y_off(d) as u64;
                self.launch("qw_moe_out2", ((d as u32).div_ceil(256), t as u32, 1), 256, &[Arg::P(hy.ygpu.ptr), Arg::P(yc), Arg::P(self.shy.ptr), Arg::P(sgate), Arg::P(out), Arg::I(d as i32), Arg::I(ldr as i32)])?;
            }
        } else {
            self.launch("qw_moe_out", ((d as u32).div_ceil(256), 1, 1), 256, &[Arg::P(self.ey.ptr), Arg::P(self.wts.ptr), Arg::I(ku as i32), Arg::P(self.shy.ptr), Arg::P(sgate), Arg::P(out), Arg::I(d as i32)])?;
        }
        // the per-layer picks and weights for `luma qwen-tf`'s dump (with l_last); nothing else reads them, and in a
        // decode graph they were 2 copies a layer
        if t == 1 && self.l_last.is_some() {
            self.g.dtod(self.l_sel.ptr + (l * ku * 4) as u64, self.sel.ptr, ku * 4)?;
            self.g.dtod(self.l_wts.ptr + (l * ku * 4) as u64, self.wts.ptr, ku * 4)?;
        }
        if self.taps.is_some() {
            self.tap(&format!("ffn_moe_logits-{l}#0"), li, self.rl.ptr, c.n_experts)?;
            self.tap(&format!("ffn_moe_weights_norm-{l}#0"), li, self.wts.ptr, ku)?;
            if self.hyb.is_none() {
                self.tap(&format!("ffn_moe_gate-{l}#0"), li, self.eg.ptr, ku * inter)?;
                self.tap(&format!("ffn_moe_down-{l}#0"), li, self.ey.ptr, ku * d)?;
            }
            self.tap(&format!("ffn_shexp-{l}#0"), li, self.shy.ptr, d)?;
            self.tap(&format!("ffn_out-{l}#0"), li, out, d)?;
        }
        Ok(())
    }

    /// every routed expert resident on the GPU and no adaptive tier: the passes leave the CPU worker out
    /// (`qw_moe_out_gpu`)
    fn all_gpu(&self) -> bool {
        self.hyb.as_ref().is_some_and(|hy| hy.n_resident == self.c.n_layers * self.c.n_experts && hy.tier.is_none())
    }

    /// QW_BRANCH's setting for the pass being enqueued (not with the taps, which read buffers between launches).
    /// Default on when all-GPU or on sm_90+ (overlaps shared expert, GDN alpha/beta, and full-attention indexer on the
    /// aux stream without racing hybrid CPU handoff).
    fn use_branch(&self) -> bool {
        self.taps.is_none() && self.branch.unwrap_or_else(|| self.all_gpu() || self.g.arch >= 90)
    }

    /// `name`'s L2-prefetching twin (`_pf`) when QW_PF_L2 holds for the pass being enqueued, else `name`.
    /// Default on when all-GPU or on sm_90+ (PDL weight/state preload before griddepcontrol.wait).
    fn pf_name(&self, name: &'static str) -> &'static str {
        if !self.pf_l2.unwrap_or_else(|| self.all_gpu() || self.g.arch >= 90) {
            return name;
        }
        match name {
            "gemv_q8r_mma4_opt" => "gemv_q8r_mma4_opt_pf",
            "gemv_q8r_mma5_opt" => "gemv_q8r_mma5_opt_pf",
            "gemv_q8r_mma8_opt" => "gemv_q8r_mma8_opt_pf",
            "qw_mixm_a_opt_p4" => "qw_mixm_a_opt_p4_pf",
            "qw_mixm_b_opt_p4" => "qw_mixm_b_opt_p4_pf",
            "qw_gdn_step" => "qw_gdn_step_pf",
            "qw_gdn_verify_v8" => "qw_gdn_verify_v8_pf",
            "qw_gdn_verify_v8_hv32" => "qw_gdn_verify_v8_hv32_pf",
            "qw_hc_post" => "qw_hc_post_pf",
            n => n,
        }
    }

    /// `f`'s launches on the aux stream after everything enqueued on the main stream so far; `join` makes the main
    /// stream wait for them. In a captured pass the two become graph branches.
    fn on_branch(&self, f: impl FnOnce() -> Result<()>) -> Result<()> {
        self.g.record(self.ev[0], false)?;
        self.g.wait_aux(self.ev[0])?;
        self.g.set_aux(true);
        let r = f();
        self.g.set_aux(false);
        r?;
        self.g.record_aux(self.ev[1])
    }

    fn join(&self) -> Result<()> {
        self.g.wait(self.ev[1], false)
    }

    /// (resident experts, CPU picks so far, CPU busy seconds so far) of the hybrid path
    pub fn expert_stats(&self) -> Option<(usize, u64, f64)> {
        self.hyb.as_ref().map(|h| (h.n_resident, h.worker.picks.load(std::sync::atomic::Ordering::Relaxed), h.worker.busy_ns.load(std::sync::atomic::Ordering::Relaxed) as f64 * 1e-9))
    }

    /// (routed row entries, those computed on the CPU) so far: the decode expert-cache lookups and misses
    pub fn expert_lookups(&self) -> Option<(u64, u64)> {
        self.hyb.as_ref().map(|h| (h.worker.lookups.load(std::sync::atomic::Ordering::Relaxed), h.worker.misses.load(std::sync::atomic::Ordering::Relaxed)))
    }

    /// The dashboard's expert view at load: per (layer, expert) whether the VRAM store holds it (None on
    /// the exact path, every expert read from the pinned arena), the bytes of the experts the CPU arena holds (the
    /// exact path: the whole pinned arena), the VRAM store's bytes, and the CPU expert worker's busy-ns counter.
    pub fn dashboard_experts(&self) -> (Option<&[bool]>, usize, usize, Option<Arc<std::sync::atomic::AtomicU64>>) {
        match &self.hyb {
            Some(h) => {
                let ne = self.c.n_experts;
                let cpu: usize = (0..h.resident.len()).filter(|&i| !h.init_res[i]).map(|i| h.file_roles[i / ne].iter().map(|r| r.stride).sum::<usize>()).sum();
                (Some(&h.init_res), cpu, h.store.as_ref().map_or(0, |s| s.bytes), Some(h.worker.busy_ns.clone()))
            }
            None => {
                let bytes = match &self._arena {
                    hybrid::Arena::Pinned(a) => a.bytes,
                    hybrid::Arena::Anon(_) => 0,
                };
                (None, bytes, 0, None)
            }
        }
    }

    /// device logits [T][vocab] f32 of the last step / verify (valid until the next call)
    pub fn logits_dev(&self) -> u64 {
        self.logits.ptr
    }

    /// device residual after the last layer, before the output mixer: [T][hc][dim] f32 of the last step / verify (commit
    /// leaves it alone; valid until the next step / verify)
    pub fn final_res(&self) -> u64 {
        self.res.ptr
    }

    /// [qwen35b-dflash2] The passes and the batched prefill write the attention-side mixer inputs of the layers in
    /// `dflash2::TAPS` into a DFlash2 drafter's buffers: every verify / step row into `verify` ([MAXT][5][dim] f16), the
    /// prefill's rows of the context's last `dflash2::WINDOW` positions into `prefill` ([WINDOW][5][dim] f16, row 0 the
    /// first such position). Drops the captured graphs. Synchronous.
    pub fn set_dflash_taps(&mut self, verify: u64, prefill: u64) -> Result<()> {
        self.g.sync()?;
        self.graphs.clear();
        self.df2_taps = Some((verify, prefill));
        Ok(())
    }

    /// [qwen35b-dflash2] the last batched prefill's tapped positions [from, end) (rows 0 .. end - from of the prefill
    /// tap buffer)
    pub fn dflash_prefill_taps(&self) -> (usize, usize) {
        self.df2_pf
    }

    /// [qwen35b-dflash2] the output head on `rows` f32 rows [rows][dim] at `x` into logits `y` [rows][head_stride] f32
    /// (the verify passes' head GEMV, no mixer or norm); with `set_draft_head`, the draft vocabulary's rows (padded to a
    /// multiple of 16 when QW_DF2_HEAD_PAD != 0 so `gemv_q8r_mma4_opt_pf` runs)
    pub fn head_rows(&self, x: u64, y: u64, rows: usize) -> Result<()> {
        ensure!(rows <= MAXT, "head_rows: {rows} rows (at most {MAXT})");
        self.gemv(self.df2_head.as_ref().unwrap_or(&self.head), x, y, rows)
    }

    /// [qwen35b-dflash2] row stride (in floats) written by `head_rows` (padded row count of `df2_head` or `head`)
    pub fn head_rows_stride(&self) -> usize {
        self.df2_head.as_ref().unwrap_or(&self.head).rows
    }

    /// [qwen35b-dflash2] `head_rows` on the output head's rows of `ids` (a draft vocabulary) only; pads to a multiple of
    /// 16 zero rows by default (`QW_DF2_HEAD_PAD` / `QW_DF2_OPT`, default on) so `head_rows` hits tensor-core GEMV
    pub fn set_draft_head(&mut self, ids: &[u32]) -> Result<()> {
        let t = self.gg.get("output.weight")?;
        let (ty, k) = (t.ty, t.dims[0] as usize);
        let rb = ty.row_bytes(k);
        let src = self.gg.bytes(t);
        let pad_on = !std::env::var("QW_DF2_OPT").is_ok_and(|v| v == "0") && !std::env::var("QW_DF2_HEAD_PAD").is_ok_and(|v| v == "0");
        let n_rows = if pad_on { ids.len().next_multiple_of(16) } else { ids.len() };
        let mut raw = Vec::with_capacity(n_rows * rb);
        for &id in ids {
            ensure!((id as usize) < t.n_rows(), "set_draft_head: token {id} past the head's {} rows", t.n_rows());
            raw.extend_from_slice(&src[id as usize * rb..(id as usize + 1) * rb]);
        }
        if n_rows > ids.len() {
            raw.resize(n_rows * rb, 0);
        }
        self.df2_head = Some(upload_raw(&self.g, &raw, ty, n_rows, k, "output.weight (draft vocabulary)")?);
        Ok(())
    }

    /// [qwen35b-df2fast] A drafter's BF16 matrix (bits, [rows][cols]) quantized to Q8_0 (per block of 32: d = max |x| /
    /// 127 stored f16, q = round(x / d), as ggml's quantize_row_q8_0) for `DraftQ8::launch`
    pub fn draft_q8(&self, w: &[u16], rows: usize, cols: usize, label: &str) -> Result<DraftQ8> {
        use rayon::prelude::*;
        ensure!(w.len() == rows * cols && cols % 32 == 0, "{label}: {} values for {rows} x {cols}", w.len());
        let (name, nks) = self.mma_kernel(true, rows, cols, rows < 2048).with_context(|| format!("{label}: no tensor-core q8r GEMV for {rows} x {cols}"))?;
        let k = *self.k.get(self.pf_name(name)).with_context(|| format!("kernel {name} not loaded"))?;
        let mut raw = vec![0u8; rows * cols / 32 * 34];
        raw.par_chunks_mut(34).zip(w.par_chunks(32)).for_each(|(o, x)| {
            let x: [f32; 32] = std::array::from_fn(|i| half::bf16::from_bits(x[i]).to_f32());
            let d = x.iter().fold(0f32, |m, v| m.max(v.abs())) / 127.0;
            let id = if d != 0.0 { 1.0 / d } else { 0.0 };
            o[..2].copy_from_slice(&half::f16::from_f32(d).to_le_bytes());
            for (q, v) in o[2..].iter_mut().zip(&x) {
                *q = (v * id).round() as i8 as u8;
            }
        });
        Ok(DraftQ8 { m: upload_raw(&self.g, &raw, GType::Q8_0, rows, cols, label)?, k, nks })
    }

    /// [qwen35b-dflash2] token embedding rows (f32 [toks][dim]) into `out`
    pub fn embed_rows(&self, toks: &[u32], out: &mut [f32]) -> Result<()> {
        let d = self.c.dim;
        ensure!(out.len() >= toks.len() * d, "embed_rows: {} floats for {} rows", out.len(), toks.len());
        let et = self.gg.get("token_embd.weight")?;
        let rb = et.ty.row_bytes(d);
        for (j, &tok) in toks.iter().enumerate() {
            crate::formats::dequant_row(et.ty, &self.gg.bytes(et)[tok as usize * rb..(tok as usize + 1) * rb], &mut out[j * d..(j + 1) * d]);
        }
        Ok(())
    }

    /// state buffers a prefix cache snapshots: every GDN layer's conv and recurrent state and the PLE conv history
    /// (current only when settled: after `settle` or a step)
    pub fn state_regions(&self) -> Vec<(u64, usize)> {
        self.state_parts().into_iter().map(|(p, n, _)| (p, n)).collect()
    }

    /// `state_regions`, each with whether every pass writes it (the PLE conv history; a GDN layer's states are written
    /// by the T = 1 kernels, the prefill, `settle`, and verify windows but the first after a settled state, which reads
    /// them and leaves its own rows pending)
    fn state_parts(&self) -> Vec<(u64, usize, bool)> {
        let mut v = vec![];
        for l in &self.layers {
            match &l.mixer {
                Mixer::Gdn(w) => {
                    v.push((w.conv_st.ptr, w.conv_st.bytes, false));
                    v.push((w.s.ptr, w.s.bytes, false));
                }
                Mixer::Attn(w) => {
                    // [QW-S33] 32-row open-block raw indexer key ring (8 KB/layer)
                    v.push((w.kraw.ptr, w.kraw.bytes, true));
                }
            }
            if let Some(p) = &l.ple {
                v.push((p.st.ptr, p.st.bytes, true));
            }
        }
        v
    }

    /// [server] The settled state (`state_regions`, one after another) into `host` (page-locked, their total size), as
    /// the work queued so far leaves it. `side` false: copies on the stream, before whatever is queued after them.
    /// `side` true: the PLE history so (every pass writes it), the GDN states on a copy stream of their own, so the next
    /// pass (a verify window: it only reads them) runs meanwhile; the stream waits for those copies before its first
    /// work that writes the GDN states (`state_fence`), and the host must wait for them (`save_state_wait`) before
    /// `host` is read or freed. The same bytes either way.
    pub fn save_state(&mut self, host: &mut [u8], side: bool) -> Result<()> {
        self.settle()?;
        // the last asynchronous copy has landed before another starts (one pair of events)
        self.save_state_wait()?;
        let parts = self.state_parts();
        ensure!(host.len() == parts.iter().map(|r| r.1).sum::<usize>(), "save_state: a {}-byte buffer", host.len());
        if side && self.snap_copy.is_none() {
            self.snap_copy = Some((self.g.bg_stream()?, self.g.event()?, self.g.event()?));
        }
        let copy = self.snap_copy.as_ref().filter(|_| side);
        if let Some((s, before, _)) = copy {
            self.g.record(*before, false)?;
            self.g.wait_bg(*before, s)?;
        }
        let mut off = 0;
        for (ptr, n, every) in parts {
            match copy {
                Some((s, _, _)) if !every => self.g.dtoh_bg(s, &mut host[off..off + n], ptr)?,
                _ => self.g.dtoh(&mut host[off..off + n], ptr)?,
            }
            off += n;
        }
        if let Some((s, _, after)) = copy {
            self.g.record_bg(*after, s)?;
            (self.snap_fence, self.snap_busy) = (true, true);
        }
        Ok(())
    }

    /// The host waits for `save_state`'s asynchronous copy, if one is under way (its snapshot may be read or freed after)
    pub fn save_state_wait(&mut self) -> Result<()> {
        if let (true, Some((_, _, after))) = (self.snap_busy, self.snap_copy.as_ref()) {
            self.g.event_sync(*after)?;
        }
        (self.snap_fence, self.snap_busy) = (false, false);
        Ok(())
    }

    /// Before work that writes the GDN states: the stream waits for `save_state`'s asynchronous copy of them, if it has
    /// not yet
    fn state_fence(&mut self) -> Result<()> {
        if let (true, Some((_, _, after))) = (self.snap_fence, self.snap_copy.as_ref()) {
            self.g.wait(*after, false)?;
        }
        self.snap_fence = false;
        Ok(())
    }

    /// The attention caches' rows of the positions [a, b) as (device address, bytes) ranges in a fixed order: per
    /// full-attention layer each kv head's K and V cells, their int8 row scales, the indexer's raw keys (its pooled
    /// blocks derive from those: `repool`). A prefix cache parks a conversation's rows in host memory with them.
    pub fn cache_rows(&self, a: usize, b: usize) -> Vec<(u64, usize)> {
        let (c, cap, n) = (&self.c, self.max_ctx, b - a);
        let mut v = vec![];
        for l in &self.layers {
            if let Mixer::Attn(w) = &l.mixer {
                let row = c.head_dim * if w.ks.is_some() { 1 } else { 2 };
                for buf in [&w.kc, &w.vc] {
                    v.extend((0..c.n_kv).map(|h| (buf.ptr + ((h * cap + a) * row) as u64, n * row)));
                }
                for sc in [&w.ks, &w.vs].into_iter().flatten() {
                    v.extend((0..c.n_kv).map(|h| (sc.ptr + ((h * cap + a) * 4) as u64, n * 4)));
                }
            }
        }
        v
    }

    /// [QW-S33] Number of full-attention layers (each holds one `kblk` array of 512 bytes per 4-token block).
    pub fn kblk_layers(&self) -> usize {
        self.layers.iter().filter(|l| matches!(l.mixer, Mixer::Attn(_))).count()
    }

    /// [QW-S33] Total packed `kblk` bytes for positions `[a, b)` across all full-attention layers.
    pub fn kblk_bytes(&self, a: usize, b: usize) -> usize {
        self.kblk_layers() * (b / 4 - a / 4) * self.c.idx_dim * 4
    }

    /// [QW-S33] Pack `nb` blocks `[b0 .. b0 + nb)` of attention layer `attn_idx`'s `kblk` into `dst` (`nb * 512` B).
    pub fn kblk_dtoh_layer(&self, attn_idx: usize, b0: usize, nb: usize, dst: &mut [u8]) -> Result<()> {
        if nb == 0 {
            return Ok(());
        }
        let w = self.layers.iter().filter_map(|l| match &l.mixer { Mixer::Attn(w) => Some(w), _ => None }).nth(attn_idx).context("kblk_dtoh_layer: bad attn_idx")?;
        let capb = self.max_ctx / 4;
        let blk_b = self.c.idx_dim * 4;
        ensure!(dst.len() == nb * blk_b, "kblk_dtoh_layer: expected {} bytes, got {}", nb * blk_b, dst.len());
        let max_nb = (self.score.bytes / blk_b).max(1);
        let mut off = 0;
        while off < nb {
            let chunk = max_nb.min(nb - off);
            self.launch("qwen_kblk_pack", (chunk as u32, 1, 1), 128, &[Arg::P(w.kblk.ptr), Arg::I(capb as i32), Arg::I((b0 + off) as i32), Arg::P(self.score.ptr)])?;
            self.g.dtoh(&mut dst[off * blk_b..(off + chunk) * blk_b], self.score.ptr)?;
            if off + chunk < nb {
                self.g.sync()?;
            }
            off += chunk;
        }
        Ok(())
    }

    /// [QW-S33] Unpack `nb` blocks `[b0 .. b0 + nb)` from `src` (`nb * 512` B) into attention layer `attn_idx`'s `kblk`.
    pub fn kblk_htod_layer(&self, attn_idx: usize, b0: usize, nb: usize, src: &[u8]) -> Result<()> {
        if nb == 0 {
            return Ok(());
        }
        let w = self.layers.iter().filter_map(|l| match &l.mixer { Mixer::Attn(w) => Some(w), _ => None }).nth(attn_idx).context("kblk_htod_layer: bad attn_idx")?;
        let capb = self.max_ctx / 4;
        let blk_b = self.c.idx_dim * 4;
        ensure!(src.len() == nb * blk_b, "kblk_htod_layer: expected {} bytes, got {}", nb * blk_b, src.len());
        let max_nb = (self.score.bytes / blk_b).max(1);
        let mut off = 0;
        while off < nb {
            let chunk = max_nb.min(nb - off);
            self.g.htod(self.score.ptr, &src[off * blk_b..(off + chunk) * blk_b])?;
            self.launch("qwen_kblk_unpack", (chunk as u32, 1, 1), 128, &[Arg::P(self.score.ptr), Arg::P(w.kblk.ptr), Arg::I(capb as i32), Arg::I((b0 + off) as i32)])?;
            if off + chunk < nb {
                self.g.sync()?;
            }
            off += chunk;
        }
        Ok(())
    }

    /// [QW-S33] `kblk` is restored directly by `kblk_htod_layer`; `repool` is now a no-op.
    pub fn repool(&self, _a: usize, _b: usize) -> Result<()> {
        Ok(())
    }

    /// Back to an empty sequence: position 0, GDN / PLE states zeroed, no window pending (KV and indexer cells are
    /// overwritten as the next sequence advances), no long-prompt plan forced, the adaptive tier's experts back to the
    /// loaded ones and its counts cleared. Synchronous.
    /// Reset sequence state before `restore()` immediately overwrites every byte of `state_regions()` via `htod`:
    /// skips the redundant 118 MB memset and blocking `g.sync()` (bit-exact to `reset()` followed by full `htod`).
    pub fn reset_for_restore(&mut self) -> Result<()> {
        self.state_fence()?;
        self.g.memset_u32(self.pend_n.ptr, 0, 1)?;
        self.pos = 0;
        self.toks.clear();
        self.pending = false;
        self.vpar = 0;
        self.vpend = false;
        self.last_t = 1;
        self.pf_long = false;
        self.pf_first = 0;
        self.tier_reset()
    }

    pub fn reset(&mut self) -> Result<()> {
        self.state_fence()?;
        for (p, n) in self.state_regions() {
            self.g.memset(p, n)?;
        }
        self.g.memset_u32(self.pend_n.ptr, 0, 1)?;
        self.g.sync()?;
        self.pos = 0;
        self.toks.clear();
        self.pending = false;
        self.vpar = 0;
        self.vpend = false;
        self.last_t = 1;
        self.pf_long = false;
        self.pf_first = 0;
        self.tier_reset()
    }

    /// Fold the committed tokens of the verify windows into the GDN states the T = 1 kernels read (conv_st, s), so
    /// that `step` and `state_regions` see them. Enqueued; a no-op when settled.
    pub fn settle(&mut self) -> Result<()> {
        if !self.vpend {
            return Ok(());
        }
        ensure!(!self.pending, "settle before the commit of a verify");
        self.state_fence()?;
        let p = self.vpar;
        let mut gi = 0;
        for ly in &self.layers {
            if let Mixer::Gdn(w) = &ly.mixer {
                self.gdn_verify(gi, w, p, 0, 0, 0)?;
                if p == 0 {
                    // the folded conv state went to the second buffer
                    self.g.dtod(w.conv_st.ptr, self.vgdn[gi].cst1.ptr, w.conv_st.bytes)?;
                }
                gi += 1;
            }
        }
        self.g.memset_u32(self.pend_n.ptr, 0, 1)?;
        self.vpar = 0;
        self.vpend = false;
        Ok(())
    }

    /// stage the per-pass inputs of `toks` at positions self.pos..: parameters, embedding rows, PLE rows
    fn stage_inputs(&mut self, toks: &[u32]) -> Result<()> {
        let (d, pos, nl) = (self.c.dim, self.pos, self.c.n_layers);
        ensure!(!toks.is_empty() && toks.len() <= MAXT, "{} tokens in one pass (1..={MAXT})", toks.len());
        ensure!(pos + toks.len() <= self.max_ctx, "context full ({} cells)", self.max_ctx);
        ensure!(!self.pending, "verify without commit");
        // extend active image M-RoPE table on demand before kernels/MTP read cells near pos + MAXT
        self.ensure_mtab(pos + toks.len() + 32)?;
        let base = self.toks.len();
        self.toks.extend_from_slice(toks);
        let et = self.gg.get("token_embd.weight")?;
        let rb = et.ty.row_bytes(d);
        let slot = if self.stage_async {
            let s = self.stage_slot;
            if self.stage_armed[s] {
                self.g.event_sync(self.ev_stage[s])?;
                self.stage_armed[s] = false;
            }
            // tier_pass mutates shared residency / pass_pos / patch records when adaptive tier or ext is active:
            // wait only for the previous pass's end event (not commit()'s kernels or a full stream sync)
            if self.pass_armed && self.hyb.as_ref().is_some_and(|h| h.tier.is_some() || h.ext.is_some()) {
                self.g.event_sync(self.ev_pass)?;
                self.pass_armed = false;
            }
            s
        } else {
            // the previous pass's graph copies this pinned buffer when it starts on the GPU: with two passes enqueued
            // back to back (verify windows) its copy may not have run yet
            self.g.sync()?;
            0
        };
        // the adaptive tier's bookkeeping for this pass (no pass runs now): the CPU worker's row positions, swaps
        self.tier_pass(pos, toks.len())?;
        let hs = self.host[slot].as_mut_slice::<f32>();
        let dp = unsafe { std::slice::from_raw_parts_mut(hs.as_mut_ptr() as *mut i32, DP_N) };
        dp[0] = pos as i32;
        dp[1] = self.passes.wrapping_mul(nl as u32) as i32;
        for j in 0..MAXT {
            dp[8 + j] = (pos + j) as i32;
        }
        let need = self.hyb.as_ref().and_then(|h| h.tier.as_ref()).map(|t| t.need());
        ensure!(DP_NEED + nl <= DP_N, "{nl} layers: the parameter block holds {}", DP_N - DP_NEED);
        for l in 0..nl {
            dp[DP_NEED + l] = need.map_or(0, |n| n[l]) as i32;
        }
        let embd_abl = self.ablate_on.then_some(self.ablate_embd.as_ref()).flatten();
        for (j, &tok) in toks.iter().enumerate() {
            let row = &mut hs[DP_N + j * d..DP_N + (j + 1) * d];
            crate::formats::dequant_row(et.ty, &self.gg.bytes(et)[tok as usize * rb..(tok as usize + 1) * rb], row);
            if let Some(e) = embd_abl {
                e.apply(row);
            }
            if !self.c.ple_layers.is_empty() {
                let mut rows = [0u64; 32];
                let nh = self.c.ple_heads();
                self.c.ple_rows_into(&self.toks[..base + j + 1], &mut rows[..nh]);
                self.ple_table.gather(&rows[..nh], &mut hs[DP_N + (MAXT + j) * d..DP_N + (MAXT + j + 1) * d]);
            }
        }
        if self.stage_async {
            self.g.htod(self.stage.ptr, &self.host[slot].as_slice::<f32>()[..DP_N + 2 * MAXT * d])?;
            self.g.record(self.ev_stage[slot], false)?;
            self.stage_armed[slot] = true;
            self.stage_slot ^= 1;
        }
        self.passes = self.passes.wrapping_add(1);
        Ok(())
    }

    /// Drop the captured graphs when `all_gpu()` changed since they were captured: a graph of an all-resident pass
    /// has no CPU worker's publish and wait, so after the elastic caches evicted experts it would leave their picks
    /// out; one of the hybrid path would wait for a worker with nothing to do. Waits for the stream first.
    fn graphs_for_residency(&mut self) -> Result<()> {
        let ag = self.all_gpu();
        if self.graphs_all_gpu != Some(ag) {
            if !self.graphs.is_empty() {
                self.g.sync()?;
                self.graphs.clear();
            }
            self.graphs_all_gpu = Some(ag);
        }
        Ok(())
    }

    fn run(&mut self, t: usize, par: Option<usize>) -> Result<()> {
        if self.use_graphs {
            self.graphs_for_residency()?;
        }
        let gk = (t, par, self.ablate_active());
        if self.use_graphs && !self.graphs.contains_key(&gk) {
            let gr = self.capture(t, |m| m.enqueue(t, par))?;
            self.graphs.insert(gk, gr);
        }
        // None: no VRAM was left for this shape's graph (a long context with the VRAM spent on experts and KV), its
        // passes run without one (the same kernels)
        match self.graphs.get(&gk) {
            Some(Some(gr)) if self.use_graphs => {
                self.g.bind();
                unsafe { check(cu::cuGraphLaunch(gr.0, self.g.stream), "cuGraphLaunch")? }
            }
            _ => self.enqueue(t, par)?,
        }
        if self.stage_async {
            self.g.record(self.ev_pass, false)?;
            self.pass_armed = true;
        }
        // the adaptive tier's copies for later boundaries, enqueued while this pass runs
        self.tier_flush()
    }

    /// One token through every layer at position `pos`; returns the logits (host).
    pub fn step(&mut self, tok: u32) -> Result<&[f32]> {
        self.state_fence()?;
        self.settle()?;
        self.stage_inputs(&[tok])?;
        self.run(1, None)?;
        self.g.bind();
        unsafe { check(cu::cuMemcpyDtoHAsync_v2(self.host_logits.host_ptr() as *mut std::ffi::c_void, self.logits.ptr, self.c.vocab * 4, self.g.stream), "cuMemcpyDtoHAsync")? };
        self.g.sync()?;
        self.pos += 1;
        self.last_t = 1;
        Ok(&self.host_logits.as_slice::<f32>()[..self.c.vocab])
    }

    /// Run `toks` (1..=MAXT) at positions pos.. as one pass: logits [T][vocab] stay on the device (logits_dev); the
    /// GDN layers keep the window pending (qw_gdn_verify) and the PLE history is snapshotted; commit(n) keeps the
    /// first n tokens. Enqueued on the stream (no sync).
    pub fn verify(&mut self, toks: &[u32]) -> Result<()> {
        ensure!(self.hyb.is_some() || toks.len() == 1, "verify needs the hybrid expert path");
        // the first window after a settled state reads the GDN states (its rows stay pending); a later one folds the
        // last window's kept rows into them
        if self.vpend {
            self.state_fence()?;
        }
        self.stage_inputs(toks)?;
        self.run(toks.len(), Some(self.vpar))?;
        self.vpar ^= 1;
        self.vpend = true;
        self.last_t = toks.len();
        self.pending = true;
        Ok(())
    }

    /// Keep the first n (1..=T) tokens of the last verify: position advances by n; the GDN layers fold the n tokens in
    /// at the next window (or `settle`), the PLE history is rebuilt from its snapshot when n < T (the KV / indexer
    /// cells past them are garbage that later tokens overwrite: attention only sees cells <= its position).
    pub fn commit(&mut self, n: usize) -> Result<()> {
        let t = self.last_t;
        ensure!(self.pending, "commit({n}) without a pending verify");
        ensure!(n >= 1 && n <= t, "commit({n}) of a {t}-token verify");
        // the adaptive tier counts the kept rows' picks
        self.tier_count(n)?;
        self.g.memset_u32(self.pend_n.ptr, n as u32, 1)?;
        if n < t {
            let c = &self.c;
            for ly in &self.layers {
                if let Some(p) = &ly.ple {
                    let ch = c.hc * c.dim;
                    self.launch("qw_ple_replay", ((ch as u32).div_ceil(256), 1, 1), 256, &[Arg::P(self.snap_ple.ptr), Arg::P(self.ple_nrm.ptr), Arg::I(n as i32), Arg::P(p.st.ptr), Arg::I(ch as i32)])?;
                }
            }
            self.toks.truncate(self.toks.len() - (t - n));
        }
        self.pos += n;
        self.pending = false;
        Ok(())
    }

    /// the pass `f` enqueues as a graph; None when instantiating it ran out of VRAM (nothing ran)
    fn capture(&self, t: usize, f: impl FnOnce(&Self) -> Result<()>) -> Result<Option<Graph>> {
        let t0 = std::time::Instant::now();
        self.g.bind();
        let s = self.g.stream;
        unsafe { check(cu::cuStreamBeginCapture_v2(s, cu::CUstreamCaptureMode_enum::CU_STREAM_CAPTURE_MODE_RELAXED), "cuStreamBeginCapture")? };
        let r = f(self);
        let mut graph = std::ptr::null_mut();
        let e = unsafe { cu::cuStreamEndCapture(s, &mut graph) };
        r?;
        check(e, "cuStreamEndCapture")?;
        let mut exec = std::ptr::null_mut();
        let ri = unsafe { cu::cuGraphInstantiateWithFlags(&mut exec, graph, 0) };
        unsafe { cu::cuGraphDestroy(graph) };
        if ri == cu::CUresult::CUDA_ERROR_OUT_OF_MEMORY {
            eprintln!("qwen: no VRAM for a graph of {t} tokens: such passes run without one");
            return Ok(None);
        }
        check(ri, "cuGraphInstantiate")?;
        eprintln!("qwen: captured a graph ({t} tokens) in {:.0} ms", t0.elapsed().as_secs_f64() * 1e3);
        Ok(Some(Graph(exec)))
    }

    /// [server] The one-time costs of a server's first requests paid now, none of which runs the model or changes what
    /// a pass computes: with elastic caches the expert reserve and the batched prefill's own buffers (`kv_grow`'s first
    /// call, on the same VRAM: the load allocates nothing after this), the lent plans, CPU shares and GEMM library
    /// (`prefill_warm`), and every verify window's graph (`capture` records the launches; nothing runs). With fixed
    /// caches nothing: whether the own buffers come before the first pass (its graphs, the tier's arming) depends on
    /// the first prompt's length there. Returns each part's seconds.
    pub fn warm(&mut self) -> Result<Vec<(&'static str, f64)>> {
        let mut parts = vec![];
        if self.elastic.is_none() || self.hyb.is_none() {
            return Ok(parts);
        }
        let t0 = std::time::Instant::now();
        self.kv_reserve()?;
        parts.push(("expert reserve and prefill buffers", t0.elapsed().as_secs_f64()));
        self.prefill_warm(&mut parts)?;
        let t0 = std::time::Instant::now();
        if self.use_graphs {
            self.graphs_for_residency()?;
            let ab = self.ablate_active();
            for t in 1..=MAXT {
                for par in [0, 1] {
                    if !self.graphs.contains_key(&(t, Some(par), ab)) {
                        let gr = self.capture(t, |m| m.enqueue(t, Some(par)))?;
                        self.graphs.insert((t, Some(par), ab), gr);
                    }
                }
            }
        }
        parts.push(("verify graphs", t0.elapsed().as_secs_f64()));
        Ok(parts)
    }

    /// Everything of one pass of t tokens on the stream: inputs up, the layers, the head (logits stay on the device).
    /// `par`: a verify window (GDN through qw_gdn_verify from conv buffer par).
    fn enqueue(&self, t: usize, par: Option<usize>) -> Result<()> {
        let c = &self.c;
        let (d, hc) = (c.dim, c.hc);
        if !self.stage_async {
            self.g.htod(self.stage.ptr, &self.host[0].as_slice::<f32>()[..DP_N + 2 * MAXT * d])?;
        }
        let x0 = self.stage.ptr + (DP_N * 4) as u64;
        self.launch("qw_hc_init", ((d / 256) as u32, hc as u32, t as u32), 256, &[Arg::P(x0), Arg::I(d as i32), Arg::P(self.res.ptr), Arg::P(self.ssq.ptr), Arg::I(d as i32)])?;
        let mut gi = 0;
        for (l, ly) in self.layers.iter().enumerate() {
            let li = l as i64;
            if let Some(p) = &ly.ple {
                self.ple(l, p, t, par.is_some())?;
            }
            self.hc_mix_pf(&ly.hc_attn, li, 0, t, Some(&ly.hc_ffn))?;
            if let (Some((tv, _)), Some(ti)) = (self.df2_taps, crate::qwen::dflash2::TAPS.iter().position(|&x| x == l)) {
                // [qwen35b-dflash2] the mixer input rows (h, f32 [t][dim]) into the drafter's verify taps
                self.launch("df2_tap", ((d / 256) as u32, t as u32, 1), 256, &[Arg::P(self.h.ptr), Arg::I(d as i32), Arg::I(1), Arg::P(tv), Arg::I(1), Arg::I(0), Arg::I(ti as i32), Arg::I(d as i32)])?;
            }
            match &ly.mixer {
                Mixer::Gdn(w) => {
                    self.gdn(l, gi, w, t, par)?;
                    gi += 1;
                }
                Mixer::Attn(w) => self.attn(l, w, t)?,
            }
            self.ablate_rows(l, ABL_ATTN, self.o.ptr, t, d)?;
            self.hc_post(self.o.ptr, t)?;
            self.tap(&format!("hc_combine-{l}#0"), li, self.res.ptr, hc * d)?;
            self.hc_mix_pf(&ly.hc_ffn, li, 1, t, Some(self.layers.get(l + 1).map_or(&self.head_hc, |n| &n.hc_attn)))?;
            let fuse = self.fuse_moe_post() && !self.has_ablate_site(l, ABL_FFN);
            self.ffn(l, &ly.ffn, self.o.ptr, t, fuse)?;
            if fuse {
                self.hc_post_moe(t)?;
            } else {
                self.ablate_rows(l, ABL_FFN, self.o.ptr, t, d)?;
                self.hc_post(self.o.ptr, t)?;
            }
            if let Some(ll) = &self.l_last {
                self.g.dtod(ll.ptr + (l * hc * d * 4) as u64, self.res.ptr, hc * d * 4)?;
            }
        }
        // the head mixer must not overwrite res (final_res): its rs / lo / h scratch only
        self.hc_mix(&self.head_hc, -1, 0, t)?;
        self.gemv(&self.head, self.h.ptr, self.logits.ptr, t)
    }
}

/// Copy every routed-expert tensor into one pinned, mapped host arena (registering the GGUF mapping in place is not
/// supported for this file-backed memory: CUDA_ERROR_NOT_SUPPORTED). Returns the arena and a lookup of a tensor's
/// placement: (device view for the zero-copy kernels, host view for the CPU worker).
#[allow(clippy::type_complexity)]
fn map_experts<'g>(g: &Gpu, gg: &'g Gguf, c: &Config) -> Result<(HostBuf, Box<dyn Fn(&str) -> Result<(ExpT, ExpH)> + 'g>)> {
    let names: Vec<&String> = gg
        .order
        .iter()
        .filter(|n| {
            n.contains("_exps.")
                && n.strip_prefix("blk.")
                    .and_then(|s| s.split('.').next())
                    .and_then(|s| s.parse::<usize>().ok())
                    .is_some_and(|l| l < c.n_layers)
        })
        .collect();
    let total: u64 = names.iter().map(|n| gg.tensors[*n].bytes.next_multiple_of(4096)).sum();
    let mut hb = HostBuf::new(total as usize)?;
    let mut off: HashMap<String, u64> = HashMap::new();
    {
        use rayon::prelude::*;
        let mut o = 0u64;
        let mut jobs = vec![];
        for n in &names {
            let t = &gg.tensors[*n];
            off.insert((*n).clone(), o);
            jobs.push((o as usize, t));
            o += t.bytes.next_multiple_of(4096);
        }
        let base = hb.as_mut_slice::<u8>().as_mut_ptr() as usize;
        jobs.par_iter().for_each(|&(o, t)| {
            let dst = unsafe { std::slice::from_raw_parts_mut((base + o) as *mut u8, t.bytes as usize) };
            dst.copy_from_slice(gg.bytes(t));
        });
    }
    let (dev, host) = (hb.dev_ptr(g)?, hb.host_ptr() as usize);
    let lookup = move |name: &str| -> Result<(ExpT, ExpH)> {
        let t = gg.get(name)?;
        let ne = t.dims[2] as usize;
        let o = *off.get(name).context("not an expert tensor")?;
        let stride = t.bytes as usize / ne;
        Ok((ExpT { base: dev + o, stride, ty: t.ty }, ExpH { host: host + o as usize, stride, ty: t.ty }))
    };
    Ok((hb, Box::new(lookup)))
}

/// The VRAM expert store (the profile's top experts that fit `expert_gb`) and the CPU worker for the rest, which reads
/// them from an unpinned transparent-huge-page arena (same per-layer layout as the GGUF tensors). With `whole_arena`
/// (and QW_FAST_LOAD not 0) every expert is read into the arena from the shard files and the store uploaded from
/// there; else the store is uploaded from the GGUF mapping and the arena holds only the CPU experts (the resident
/// experts' pages are never touched, so never committed).
fn build_hybrid(g: &Gpu, gg: &Gguf, c: &Config, file: &[[ExpH; 3]], o: &Opts) -> Result<(Hybrid, hybrid::AnonBuf)> {
    let (nl, ne) = (c.n_layers, c.n_experts);
    let rank: Vec<(usize, usize)> = match &o.profile {
        Some(p) => hybrid::read_profile(p, nl, ne)?,
        None => (0..nl).flat_map(|l| (0..ne).map(move |e| (l, e))).collect(),
    };
    let budget = (o.expert_gb * (1u64 << 30) as f64) as usize;
    let mut used = 0usize;
    let mut resident = vec![false; nl * ne];
    let mut items = vec![];
    // the ranking past the budget (the extension's order), from the first expert that did not fit
    let (mut full, mut ext_rank, mut seen) = (false, vec![], vec![false; nl * ne]);
    for &(l, e) in &rank {
        if resident[l * ne + e] || seen[l * ne + e] {
            continue;
        }
        let r = &file[l];
        let al = |n: usize| n.next_multiple_of(256);
        let b = al(r[0].stride) + al(r[1].stride) + al(r[2].stride);
        // the fast kernels' inputs: gate / up k = dim, down k = inter
        let fast = crate::experts::fast_k_ok(r[0].ty, c.dim) && crate::experts::fast_k_ok(r[2].ty, c.inter);
        if full || used + b > budget {
            full = true;
            seen[l * ne + e] = true;
            if fast {
                ext_rank.push((l, e));
            }
            continue;
        }
        if !fast {
            continue;
        }
        used += b;
        resident[l * ne + e] = true;
        items.push(((l, e), crate::experts::RawExpert { gate: r[0].slice(e), up: r[1].slice(e), down: r[2].slice(e), gu: r[0].ty, dn: r[2].ty }));
    }
    // an expert the CPU worker cannot decode (t16::cpu_decodes) left off the GPU panicked the worker at the first pass
    // that picked it (Qwen4-35B-A3B's 6-bit EXL3 at --expert-gb 12.2, 2026-12-04): refuse the placement
    if let Some(l) = (0..nl).find(|&l| !(crate::t16::cpu_decodes(file[l][0].ty) && crate::t16::cpu_decodes(file[l][2].ty)) && (0..ne).any(|e| !resident[l * ne + e])) {
        let all: usize = file.iter().map(|r| ne * r.iter().map(|x| x.stride.next_multiple_of(256)).sum::<usize>()).sum();
        bail!(
            "layer {l}: experts of type {:?} would run on the CPU, whose kernels decode EXL3 of at most 3 bits a weight; --expert-gb {} must hold every expert ({:.2} GiB)",
            file[l][0].ty,
            o.expert_gb,
            all as f64 / (1u64 << 30) as f64
        );
    }
    // CPU arena: per layer and role the GGUF tensor's layout, 2 MiB aligned
    let mut offs = vec![[0usize; 3]; nl];
    let mut total = 0usize;
    for l in 0..nl {
        for r in 0..3 {
            offs[l][r] = total;
            total += (file[l][r].stride * ne).next_multiple_of(2 << 20);
        }
    }
    let arena = hybrid::AnonBuf::new(total)?;
    let roles: Vec<[ExpH; 3]> = (0..nl).map(|l| std::array::from_fn(|r| ExpH { host: arena.ptr() + offs[l][r], ..file[l][r] })).collect();
    let cfg = crate::experts::ExpCfg { n_layers: nl, n_experts: ne, inter: c.inter, dim: c.dim, lim: f32::INFINITY };
    let gib = |b: usize| b as f64 / (1u64 << 30) as f64;
    let arena_whole = o.whole_arena && hybrid::fast_load();
    let store = if arena_whole {
        // every tensor whole into the arena (one read per byte of the file), then the store uploaded from the arena
        let t0 = std::time::Instant::now();
        let readers = env_threads("QW_LOAD_READERS", 16);
        let layers: Vec<Vec<(usize, usize, usize)>> = (0..nl).map(|l| (0..3).map(|r| (file[l][r].host, roles[l][r].host, file[l][r].stride * ne)).collect()).collect();
        hybrid::read_layers(gg, &layers, readers)?;
        let all: usize = layers.iter().flatten().map(|j| j.2).sum();
        eprintln!("qwen: {} experts ({:.2} GiB) read into the CPU arena by {readers} readers in {:.1} s", nl * ne, gib(all), t0.elapsed().as_secs_f64());
        for ((l, e), x) in items.iter_mut() {
            (x.gate, x.up, x.down) = (roles[*l][0].slice(*e), roles[*l][1].slice(*e), roles[*l][2].slice(*e));
        }
        let t0 = std::time::Instant::now();
        let store = if items.is_empty() { None } else { Some(crate::experts::GpuExperts::build(g, cfg, &items, true)?) };
        eprintln!("qwen: {} experts ({:.2} GiB) resident on the GPU (upload from the arena {:.1} s)", items.len(), gib(used), t0.elapsed().as_secs_f64());
        store
    } else {
        let t0 = std::time::Instant::now();
        let store = if items.is_empty() { None } else { Some(crate::experts::GpuExperts::build(g, cfg, &items, true)?) };
        let t_up = t0.elapsed().as_secs_f64();
        // the upload read the resident experts through the page cache: drop those pages before the arena grows
        let tensor = |l: usize, r: usize| unsafe { std::slice::from_raw_parts(file[l][r].host as *const u8, file[l][r].stride * ne) };
        for l in 0..nl {
            for r in 0..3 {
                hybrid::release_file(gg, tensor(l, r));
            }
        }
        // Strata's gentle fill: one layer (<= 1 GiB) at a time, only while MemAvailable stays above the reserve, and the
        // layer's source pages released from the mapping and the page cache right after
        for l in 0..nl {
            hybrid::wait_for_ram(hybrid::LOAD_RESERVE)?;
            use rayon::prelude::*;
            (0..ne).into_par_iter().filter(|&e| !resident[l * ne + e]).for_each(|e| {
                for r in 0..3 {
                    let (src, dst) = (file[l][r].slice(e), roles[l][r].slice(e));
                    unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), dst.as_ptr() as *mut u8, src.len()) };
                }
            });
            for r in 0..3 {
                hybrid::release_file(gg, tensor(l, r));
            }
        }
        let cpu_bytes: usize = (0..nl * ne).filter(|&i| !resident[i]).map(|i| (0..3).map(|r| file[i / ne][r].stride).sum::<usize>()).sum();
        eprintln!(
            "qwen: {} experts ({:.2} GiB) resident on the GPU (upload {t_up:.1} s), {} ({:.2} GiB) in the CPU arena ({:.1} s)",
            items.len(),
            gib(used),
            nl * ne - items.len(),
            gib(cpu_bytes),
            t0.elapsed().as_secs_f64() - t_up
        );
        store
    };
    let xch = HostBuf::new(hybrid::xch_bytes(c.dim))?;
    let xch_dev = xch.dev_ptr(g)?;
    let shared = hybrid::Shared::new(&resident, nl, c.n_used);
    let la = hybrid::Lookahead::load(gg, nl, ne, c.dim)?;
    if let Some(la) = &la {
        eprintln!("qwen: CPU expert prefetch on: the next layer's top {} a row by its router, at most {} experts a layer (QW_PREFETCH=0: off)", la.top, la.max);
    }
    let worker = hybrid::Worker::spawn(&xch, roles.clone(), shared.clone(), ne, c.n_used, c.dim, o.cpu_threads, la)?;
    let mut init_occ: Vec<((usize, usize), u64)> = store.as_ref().map(|s| s.occupancy().into_iter().collect()).unwrap_or_default();
    init_occ.sort_unstable();
    Ok((
        Hybrid {
            n_resident: items.len(),
            store,
            worker,
            xch,
            xch_dev,
            ygpu: g.alloc_zeroed(MAXT * c.dim * 4)?,
            cpu_roles: roles,
            init_res: resident.clone(),
            arena_whole,
            resident,
            shared,
            file_roles: file.to_vec(),
            pinned: std::cell::OnceCell::new(),
            tier: None,
            route_trace: None,
            bg: None,
            init_occ,
            ext: None,
            ext_rank,
            ext_mask: vec![false; nl * ne],
            cflag: None,
            cseq: 0,
            tier_keep: false,
            cpu_threads: o.cpu_threads,
        },
        arena,
    ))
}
