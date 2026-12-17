//! qwen4exp routed experts split between the GPU and the CPU: the hottest experts (Strata's expert-profile.bin ranking,
//! or a given list) live in VRAM in Luma's repacked store (experts.rs, expert_fast.cuh), the rest are computed by a CPU
//! worker thread on Luma's expert pool (cpu/moe.rs) from the pinned arena. Per layer the GPU publishes h and the route
//! into mapped host memory (qw_publish: data, then the GO sequence number), runs its resident picks and the shared
//! expert, then waits (cuStreamWaitValue32) for the worker's DONE sequence number before the combine. No host sync.
//! Between layers (QW_PREFETCH, default on) the worker predicts the next layer's experts by applying that layer's
//! router to this layer's h, and loads the predicted ones the CPU would compute into the pool's caches until the next
//! GO (`CpuMoe::prefetch`: each worker the units it computes first): the CPU otherwise idles while the GPU runs the
//! next layer's attention. Only cache contents change, never what is computed.

use crate::cpu::moe::{CpuMoe, ExpertW, NO_TAILS};
use crate::cpu::pool::{Ctx, Pool, p_cores, pin_to, worker_cpu};
use crate::cpu::qdot::{QAct, QK};
use crate::gguf::GType;
use crate::gpu::HostBuf;
use anyhow::{Result, bail, ensure};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU64, Ordering};
use std::thread::JoinHandle;

/// A layer's router (ffn_gate_inp [n_experts][dim]) as the predictor reads it: BF16 bits, or int8 with a scale a row
/// (half the bytes to read inside the GPU's window; the ranking is what matters)
pub enum RouterW {
    Bf16(Vec<u16>),
    I8(Vec<i8>, Vec<f32>),
}

/// The worker's next-layer prefetch (QW_PREFETCH=0 turns it off): every layer's router (QW_PREFETCH_ROUTER=8, the
/// default, int8 a row; 16: BF16), the predicted experts a row (QW_PREFETCH_TOP, default 16) and the most loaded a
/// layer (QW_PREFETCH_MAX, default 12)
pub struct Lookahead {
    pub routers: Vec<RouterW>,
    pub top: usize,
    pub max: usize,
}

impl Lookahead {
    pub fn load(gg: &crate::gguf::Gguf, n_layers: usize, n_experts: usize, dim: usize) -> Result<Option<Lookahead>> {
        if std::env::var("QW_PREFETCH").is_ok_and(|v| v == "0") {
            return Ok(None);
        }
        let env = |k: &str, d: usize| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
        let i8w = env("QW_PREFETCH_ROUTER", 8) == 8;
        let mut routers = Vec::with_capacity(n_layers);
        for l in 0..n_layers {
            let t = gg.get(&format!("blk.{l}.ffn_gate_inp.weight"))?;
            ensure!(t.n_rows() == n_experts && t.row_len() == dim, "{}: {} x {}", t.name, t.n_rows(), t.row_len());
            let b = gg.bytes(t);
            let bits = |f: f32| (f.to_bits() >> 16) as u16;
            let w: Vec<u16> = match t.ty {
                GType::BF16 => b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect(),
                GType::F32 => b.chunks_exact(4).map(|c| bits(f32::from_le_bytes([c[0], c[1], c[2], c[3]]))).collect(),
                GType::F16 => b.chunks_exact(2).map(|c| bits(half::f16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())).collect(),
                ty => {
                    eprintln!("qwen: no CPU expert prefetch (router type {ty:?})");
                    return Ok(None);
                }
            };
            routers.push(if i8w {
                let f = |u: u16| f32::from_bits((u as u32) << 16);
                let mut q = vec![0i8; n_experts * dim];
                let mut s = vec![0f32; n_experts];
                for e in 0..n_experts {
                    let row = &w[e * dim..(e + 1) * dim];
                    let m = row.iter().map(|&u| f(u).abs()).fold(0f32, f32::max);
                    s[e] = m / 127.0;
                    let inv = if m > 0.0 { 127.0 / m } else { 0.0 };
                    for (o, &u) in q[e * dim..(e + 1) * dim].iter_mut().zip(row) {
                        *o = (f(u) * inv).round() as i8;
                    }
                }
                RouterW::I8(q, s)
            } else {
                RouterW::Bf16(w)
            });
        }
        Ok(Some(Lookahead { routers, top: env("QW_PREFETCH_TOP", 16).clamp(1, n_experts), max: env("QW_PREFETCH_MAX", 12) }))
    }
}

/// x [dim] . w [dim] (BF16 bits), 16 lanes
fn dot_bf16(w: &[u16], x: &[f32]) -> f32 {
    let mut acc = [0f32; 16];
    for (wc, xc) in w.chunks_exact(16).zip(x.chunks_exact(16)) {
        for k in 0..16 {
            acc[k] += f32::from_bits((wc[k] as u32) << 16) * xc[k];
        }
    }
    acc.iter().sum()
}

/// x [dim] . w [dim] (int8), 16 lanes
fn dot_i8(w: &[i8], x: &[f32]) -> f32 {
    let mut acc = [0f32; 16];
    for (wc, xc) in w.chunks_exact(16).zip(x.chunks_exact(16)) {
        for k in 0..16 {
            acc[k] += wc[k] as f32 * xc[k];
        }
    }
    acc.iter().sum()
}

struct OutPtr(*mut f32);
unsafe impl Sync for OutPtr {}
impl OutPtr {
    fn at(&self, i: usize) -> *mut f32 {
        unsafe { self.0.add(i) }
    }
}

/// logits [t][ne] = router [ne][dim] . x [t][dim], each pool worker a contiguous share of the router's rows
fn router_logits(pool: &Pool, router: &RouterW, x: &[f32], t: usize, dim: usize, ne: usize, logits: &mut [f32]) {
    let o = OutPtr(logits.as_mut_ptr());
    pool.run(&|c: &Ctx| {
        for e in c.id * ne / c.n..(c.id + 1) * ne / c.n {
            for j in 0..t {
                let xj = &x[j * dim..(j + 1) * dim];
                let v = match router {
                    RouterW::Bf16(w) => dot_bf16(&w[e * dim..(e + 1) * dim], xj),
                    RouterW::I8(q, s) => s[e] * dot_i8(&q[e * dim..(e + 1) * dim], xj),
                };
                unsafe { *o.at(j * ne + e) = v };
            }
        }
    });
}

#[derive(Clone, Copy)]
struct ConstI8Ptr(*const i8);
unsafe impl Sync for ConstI8Ptr {}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
unsafe fn router_row_vnni_t<const T: usize>(
    w_row: *const i8,
    x_ptrs: &[ConstI8Ptr; XT],
    x_bias: &[i32],
    x_scales: &[f32],
    nb: usize,
    scale: f32,
    out: &mut [f32; XT],
) {
    use std::arch::x86_64::*;
    let bias80 = _mm512_set1_epi8(-128i8);
    let mut facc = [0f32; T];
    for b in 0..nb {
        let mut acc = [_mm512_setzero_si512(); T];
        let boff = b * QK;
        for k in 0..4 {
            let off = boff + k * 64;
            let wv = unsafe { _mm512_loadu_si512(w_row.add(off) as *const __m512i) };
            let wu = _mm512_xor_si512(wv, bias80);
            for j in 0..T {
                let xv = unsafe { _mm512_loadu_si512(x_ptrs[j].0.add(off) as *const __m512i) };
                acc[j] = _mm512_dpbusd_epi32(acc[j], wu, xv);
            }
        }
        for j in 0..T {
            let dot = _mm512_reduce_add_epi32(acc[j]) - x_bias[j * nb + b];
            facc[j] += (dot as f32) * x_scales[j * nb + b];
        }
    }
    for j in 0..T {
        out[j] = scale * facc[j];
    }
}

/// Scalar multi-token i8 x QAct row dot product (exact same integer identity as AVX-512 VNNI path).
fn router_row_scalar(w_row: &[i8], x_ptrs: &[ConstI8Ptr; XT], x_scales: &[f32], t: usize, nb: usize, scale: f32, out: &mut [f32; XT]) {
    let mut facc = [0f32; XT];
    for b in 0..nb {
        let mut acc = [0i32; XT];
        let boff = b * QK;
        let wb = &w_row[boff..boff + QK];
        for j in 0..t {
            let xb = unsafe { std::slice::from_raw_parts(x_ptrs[j].0.add(boff), QK) };
            let mut s = 0i32;
            for i in 0..QK {
                s += wb[i] as i32 * xb[i] as i32;
            }
            acc[j] = s;
        }
        for j in 0..t {
            facc[j] += (acc[j] as f32) * x_scales[j * nb + b];
        }
    }
    for j in 0..t {
        out[j] = scale * facc[j];
    }
}

/// QW_PREFETCH_VNNI: logits [t][ne] = router_i8 [ne][dim] . xa [t][dim], loading each router row once across all t
/// tokens using AVX-512 VNNI (with scalar fallback) on CpuMoe's already-quantized QAct activations.
fn router_logits_i8_xa(pool: &Pool, q: &[i8], s: &[f32], xa: &QAct, t: usize, dim: usize, ne: usize, logits: &mut [f32]) {
    debug_assert!((1..=XT).contains(&t) && dim % QK == 0);
    let nb = dim / QK;
    let mut x_ptrs = [ConstI8Ptr(std::ptr::null()); XT];
    let mut x_scales = [0f32; XT * 64]; // supports dim up to 16384
    let mut x_bias = [0i32; XT * 64];
    let (scales_slice, bias_slice): (&[f32], &[i32]);
    let mut scales_vec = Vec::new();
    let mut bias_vec = Vec::new();
    if nb <= 64 {
        for j in 0..t {
            let qs = xa.qs(j);
            x_ptrs[j] = ConstI8Ptr(qs.as_ptr());
            for b in 0..nb {
                x_scales[j * nb + b] = xa.scale(j, b);
                let sum: i32 = qs[b * QK..(b + 1) * QK].iter().map(|&v| v as i32).sum();
                x_bias[j * nb + b] = 128 * sum;
            }
        }
        scales_slice = &x_scales[..t * nb];
        bias_slice = &x_bias[..t * nb];
    } else {
        scales_vec.resize(t * nb, 0.0);
        bias_vec.resize(t * nb, 0);
        for j in 0..t {
            let qs = xa.qs(j);
            x_ptrs[j] = ConstI8Ptr(qs.as_ptr());
            for b in 0..nb {
                scales_vec[j * nb + b] = xa.scale(j, b);
                let sum: i32 = qs[b * QK..(b + 1) * QK].iter().map(|&v| v as i32).sum();
                bias_vec[j * nb + b] = 128 * sum;
            }
        }
        scales_slice = &scales_vec;
        bias_slice = &bias_vec;
    }
    #[cfg(target_arch = "x86_64")]
    let use_avx512 = is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw") && is_x86_feature_detected!("avx512vnni");
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx512 = false;
    let o = OutPtr(logits.as_mut_ptr());
    pool.run(&|c: &Ctx| {
        let mut out = [0f32; XT];
        for e in c.id * ne / c.n..(c.id + 1) * ne / c.n {
            let w_row = &q[e * dim..(e + 1) * dim];
            #[cfg(target_arch = "x86_64")]
            if use_avx512 {
                unsafe {
                    match t {
                        1 => router_row_vnni_t::<1>(w_row.as_ptr(), &x_ptrs, bias_slice, scales_slice, nb, s[e], &mut out),
                        2 => router_row_vnni_t::<2>(w_row.as_ptr(), &x_ptrs, bias_slice, scales_slice, nb, s[e], &mut out),
                        3 => router_row_vnni_t::<3>(w_row.as_ptr(), &x_ptrs, bias_slice, scales_slice, nb, s[e], &mut out),
                        4 => router_row_vnni_t::<4>(w_row.as_ptr(), &x_ptrs, bias_slice, scales_slice, nb, s[e], &mut out),
                        5 => router_row_vnni_t::<5>(w_row.as_ptr(), &x_ptrs, bias_slice, scales_slice, nb, s[e], &mut out),
                        6 => router_row_vnni_t::<6>(w_row.as_ptr(), &x_ptrs, bias_slice, scales_slice, nb, s[e], &mut out),
                        7 => router_row_vnni_t::<7>(w_row.as_ptr(), &x_ptrs, bias_slice, scales_slice, nb, s[e], &mut out),
                        _ => router_row_vnni_t::<8>(w_row.as_ptr(), &x_ptrs, bias_slice, scales_slice, nb, s[e], &mut out),
                    }
                }
            } else {
                router_row_scalar(w_row, &x_ptrs, scales_slice, t, nb, s[e], &mut out);
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                let _ = (use_avx512, bias_slice);
                router_row_scalar(w_row, &x_ptrs, scales_slice, t, nb, s[e], &mut out);
            }
            for j in 0..t {
                unsafe { *o.at(j * ne + e) = out[j] };
            }
        }
    });
}

/// exchange buffer layout (bytes)
pub const GO: usize = 0;
pub const DONE: usize = 64;
pub const LAYER: usize = 128;
pub const SEL: usize = 256;
pub const WTS: usize = 640;
pub const X: usize = 1024;

/// rows of one pass the exchange buffer holds (verify windows up to qwen::gpu::MAXT tokens); sel / wts [XT][k <= 12]
pub const XT: usize = 8;

/// the CPU's results y [XT][dim] follow x [XT][dim]
pub fn y_off(dim: usize) -> usize {
    (X + XT * dim * 4).next_multiple_of(256)
}

pub fn xch_bytes(dim: usize) -> usize {
    y_off(dim) + XT * dim * 4
}

/// MemAvailable the load keeps (Strata's arena fill: proceed only while the host keeps this much)
pub const LOAD_RESERVE: u64 = 12 << 30;

/// MemAvailable in bytes (/proc/meminfo)
pub fn mem_available() -> Result<u64> {
    let s = std::fs::read_to_string("/proc/meminfo")?;
    let kb = s.lines().find_map(|l| l.strip_prefix("MemAvailable:")).and_then(|v| v.split_whitespace().next()?.parse::<u64>().ok());
    kb.map(|k| k << 10).ok_or_else(|| anyhow::anyhow!("no MemAvailable in /proc/meminfo"))
}

/// Block while MemAvailable < reserve (checks every 100 ms; gives up after 120 s rather than pushing the host)
pub fn wait_for_ram(reserve: u64) -> Result<()> {
    let t0 = std::time::Instant::now();
    let mut said = false;
    loop {
        let a = mem_available()?;
        if a >= reserve {
            return Ok(());
        }
        if !said {
            eprintln!("qwen: load waits for RAM ({:.1} GiB available, keeping {:.0} GiB)", a as f64 / (1u64 << 30) as f64, reserve as f64 / (1u64 << 30) as f64);
            said = true;
        }
        ensure!(t0.elapsed().as_secs() < 120, "load: MemAvailable stayed below {} GiB for 120 s", reserve >> 30);
        std::thread::sleep(std::time::Duration::from_millis(100));
    }
}

/// Drop a range of the GGUF mapping from this process (MADV_DONTNEED) and then from the page cache
/// (POSIX_FADV_DONTNEED on its file), so copied weights do not pile up as cache next to the arena. Best effort.
pub fn release_file(gg: &crate::gguf::Gguf, bytes: &[u8]) {
    let (p, n) = (bytes.as_ptr() as usize, bytes.len());
    let Some(shard) = gg.maps.iter().position(|m| p >= m.as_ptr() as usize && p + n <= m.as_ptr() as usize + m.len()) else { return };
    let base = gg.maps[shard].as_ptr() as usize;
    let pg = 4096;
    let (a, b) = ((p - base).next_multiple_of(pg), (p + n - base) / pg * pg);
    if b <= a {
        return;
    }
    unsafe { libc::madvise((base + a) as *mut libc::c_void, b - a, libc::MADV_DONTNEED) };
    if let Ok(f) = std::fs::File::open(&gg.paths[shard]) {
        use std::os::fd::AsRawFd;
        unsafe { libc::posix_fadvise(f.as_raw_fd(), a as libc::off_t, (b - a) as libc::off_t, libc::POSIX_FADV_DONTNEED) };
    }
}

/// The fast load (QW_FAST_LOAD, on by default; 0: every expert copied from the mapping as before)
pub fn fast_load() -> bool {
    std::env::var("QW_FAST_LOAD").map_or(true, |v| v != "0")
}

/// Copy whole GGUF ranges into host memory by `pread` from the shard files on `readers` threads, in chunks, each
/// chunk's file pages dropped from the page cache once read. `layers[l]` holds (source in the mapping, destination,
/// bytes); a layer starts once MemAvailable is above `LOAD_RESERVE`.
pub fn read_layers(gg: &crate::gguf::Gguf, layers: &[Vec<(usize, usize, usize)>], readers: usize) -> Result<()> {
    use std::os::fd::AsRawFd;
    use std::os::unix::fs::FileExt;
    const CHUNK: usize = 8 << 20;
    let files: Vec<std::fs::File> = gg.paths.iter().map(std::fs::File::open).collect::<std::io::Result<_>>()?;
    let spans: Vec<(usize, usize)> = gg.maps.iter().map(|m| (m.as_ptr() as usize, m.len())).collect();
    for jobs in layers {
        wait_for_ram(LOAD_RESERVE)?;
        // (shard, file offset, destination, bytes) per chunk
        let mut chunks = vec![];
        for &(src, dst, n) in jobs {
            let Some(shard) = spans.iter().position(|&(b, len)| src >= b && src + n <= b + len) else { bail!("load: a range outside the GGUF mapping") };
            let off = src - spans[shard].0;
            for c in (0..n).step_by(CHUNK) {
                chunks.push((shard, off + c, dst + c, CHUNK.min(n - c)));
            }
        }
        let next = AtomicU64::new(0);
        let err = std::sync::Mutex::new(None);
        std::thread::scope(|s| {
            for _ in 0..readers.clamp(1, chunks.len().max(1)) {
                s.spawn(|| {
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed) as usize;
                        let Some(&(shard, off, dst, n)) = chunks.get(i) else { return };
                        let buf = unsafe { std::slice::from_raw_parts_mut(dst as *mut u8, n) };
                        if let Err(e) = files[shard].read_exact_at(buf, off as u64) {
                            *err.lock().unwrap() = Some(e);
                            return;
                        }
                        unsafe { libc::posix_fadvise(files[shard].as_raw_fd(), off as libc::off_t, n as libc::off_t, libc::POSIX_FADV_DONTNEED) };
                    }
                });
            }
        });
        if let Some(e) = err.into_inner().unwrap() {
            bail!("load: reading the GGUF: {e}");
        }
    }
    Ok(())
}

/// one routed matrix role of one layer in the host arena: expert e at `host + e * stride`
#[derive(Clone, Copy)]
pub struct ExpH {
    pub host: usize,
    pub stride: usize,
    pub ty: GType,
}

impl ExpH {
    pub fn slice(&self, e: usize) -> &'static [u8] {
        unsafe { std::slice::from_raw_parts((self.host + e * self.stride) as *const u8, self.stride) }
    }
}

/// Anonymous memory with transparent huge pages, not pinned (MAP_NORESERVE: pages never written cost nothing)
pub struct AnonBuf {
    map: *mut libc::c_void,
    len: usize,
}

unsafe impl Send for AnonBuf {}
unsafe impl Sync for AnonBuf {}

impl AnonBuf {
    pub fn new(len: usize) -> Result<AnonBuf> {
        let al = 2 << 20;
        let map_len = len.next_multiple_of(al) + al;
        let map = unsafe { libc::mmap(std::ptr::null_mut(), map_len, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE, -1, 0) };
        ensure!(map != libc::MAP_FAILED, "mmap of {len} bytes failed");
        let start = (map as usize).next_multiple_of(al);
        unsafe { libc::madvise(start as *mut libc::c_void, len.next_multiple_of(al), libc::MADV_HUGEPAGE) };
        Ok(AnonBuf { map, len: map_len })
    }
    /// the 2 MiB aligned start
    pub fn ptr(&self) -> usize {
        (self.map as usize).next_multiple_of(2 << 20)
    }
}

impl Drop for AnonBuf {
    fn drop(&mut self) {
        unsafe { libc::munmap(self.map, self.len) };
    }
}

/// where the routed experts live on the host: all of them pinned (exact path) or the CPU's share unpinned (hybrid)
pub enum Arena {
    Pinned(HostBuf),
    Anon(AnonBuf),
}

/// Strata's expert profile ('STRP' v1: u32 version, layers, experts, slots, ranked; then ranked x (u16 layer, u16 expert))
pub fn read_profile(path: &std::path::Path, n_layers: usize, n_experts: usize) -> Result<Vec<(usize, usize)>> {
    let b = std::fs::read(path)?;
    ensure!(b.len() >= 24 && &b[..4] == b"STRP", "{}: not a STRP expert profile", path.display());
    let u = |i: usize| u32::from_le_bytes(b[4 + 4 * i..8 + 4 * i].try_into().unwrap()) as usize;
    ensure!(u(0) == 1 && u(1) == n_layers && u(2) == n_experts, "{}: version {} for {}x{} experts", path.display(), u(0), u(1), u(2));
    let n = u(4);
    ensure!(b.len() >= 24 + 4 * n, "{}: truncated", path.display());
    let r = (0..n)
        .map(|i| {
            let o = 24 + 4 * i;
            (u16::from_le_bytes([b[o], b[o + 1]]) as usize, u16::from_le_bytes([b[o + 2], b[o + 3]]) as usize)
        })
        .filter(|&(l, e)| l < n_layers && e < n_experts)
        .collect();
    Ok(r)
}

/// What the host and the CPU worker share (the adaptive tier in gpu/tier.rs changes it between passes, never while one
/// runs): the residency map [layer * E + e] with each resident expert's row positions from .. to (it serves the rows at
/// those positions, the CPU the others), the first row's position of the pass, and the picks of the last pass
/// [layer][XT][k] as the worker read them (the tier counts the committed rows' picks).
pub struct Shared {
    pub resident: Vec<AtomicBool>,
    pub from: Vec<AtomicI32>,
    pub to: Vec<AtomicI32>,
    pub pass_pos: AtomicI32,
    pub routes: Vec<AtomicI32>,
}

impl Shared {
    pub fn new(resident: &[bool], n_layers: usize, k: usize) -> Arc<Shared> {
        Arc::new(Shared {
            resident: resident.iter().map(|&r| AtomicBool::new(r)).collect(),
            from: resident.iter().map(|_| AtomicI32::new(0)).collect(),
            to: resident.iter().map(|_| AtomicI32::new(i32::MAX)).collect(),
            pass_pos: AtomicI32::new(0),
            routes: (0..n_layers * XT * k).map(|_| AtomicI32::new(-1)).collect(),
        })
    }

    /// whether the CPU computes expert i (= layer * E + e) for the row at `pos`
    pub fn on_cpu(&self, i: usize, pos: i32) -> bool {
        !self.resident[i].load(Ordering::Acquire) || pos < self.from[i].load(Ordering::Relaxed) || pos >= self.to[i].load(Ordering::Relaxed)
    }
}

/// The next-layer prefetch's counters (QW_PREFETCH): layer calls that prefetched, experts loaded, bytes, calls the next
/// GO cut short, and in the layers after a prefetch the CPU's experts and those of them it had loaded (`hits`)
#[derive(Default)]
pub struct PrefetchStats {
    pub calls: AtomicU64,
    pub experts: AtomicU64,
    pub bytes: AtomicU64,
    pub cut: AtomicU64,
    pub cpu_experts: AtomicU64,
    pub hits: AtomicU64,
    pub ns: AtomicU64,
}

/// The CPU side: a thread pinned to LUMA_WORKER_CPU driving the expert pool, woken by GO, answering with DONE.
pub struct Worker {
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
    /// nanoseconds spent computing (not waiting, not prefetching), for the decode breakdown
    pub busy_ns: Arc<std::sync::atomic::AtomicU64>,
    pub picks: Arc<std::sync::atomic::AtomicU64>,
    /// routed (row, pick) entries seen, and those the CPU computed (Strata's decode expert-cache lookups and misses)
    pub lookups: Arc<std::sync::atomic::AtomicU64>,
    pub misses: Arc<std::sync::atomic::AtomicU64>,
    pub prefetch: Arc<PrefetchStats>,
}

impl Worker {
    /// `xch`: the mapped exchange buffer (outlives the worker); `roles[l]` = [gate, up, down]; `sh.resident[l * E + e]`:
    /// on the GPU (skipped here); `k` picks per token; `dim` model width; `la`: the next-layer prefetch (None: off).
    #[allow(clippy::too_many_arguments)]
    pub fn spawn(
        xch: &HostBuf,
        roles: Vec<[ExpH; 3]>,
        sh: Arc<Shared>,
        n_experts: usize,
        k: usize,
        dim: usize,
        threads: usize,
        la: Option<Lookahead>,
    ) -> Result<Worker> {
        if threads == 0 {
            bail!("no CPU expert threads");
        }
        ensure!(XT * k * 4 <= WTS - SEL && XT * k * 4 <= X - WTS, "exchange buffer: {XT} x {k} routes do not fit");
        crate::cpu::moe::set_swiglu_limit(f32::INFINITY);
        let base = xch.host_ptr() as usize;
        let stop = Arc::new(AtomicBool::new(false));
        let busy_ns = Arc::new(std::sync::atomic::AtomicU64::new(0));
        let picks = Arc::new(std::sync::atomic::AtomicU64::new(0));
        let lookups = Arc::new(std::sync::atomic::AtomicU64::new(0));
        let misses = Arc::new(std::sync::atomic::AtomicU64::new(0));
        let prefetch = Arc::new(PrefetchStats::default());
        let (st, bn, pk, lk, ms, pf) = (stop.clone(), busy_ns.clone(), picks.clone(), lookups.clone(), misses.clone(), prefetch.clone());
        let handle = std::thread::Builder::new().name("qwen-cpu-experts".into()).spawn(move || {
            pin_to(worker_cpu());
            let cores = p_cores();
            let mut cm = CpuMoe::new(Pool::new(&cores[..threads.min(cores.len())], std::time::Duration::from_millis(50)));
            let at = |o: usize| (base + o) as *mut u8;
            let go = unsafe { &*(at(GO) as *const AtomicU32) };
            let done = unsafe { &*(at(DONE) as *const AtomicU32) };
            let mut seq = done.load(Ordering::Acquire);
            let mut ex: Vec<ExpertW> = Vec::with_capacity(XT * k);
            let mut ids: Vec<usize> = Vec::with_capacity(XT * k);
            let mut is_cpu: Vec<bool> = vec![false; XT * k];
            let mut w: Vec<f32> = Vec::with_capacity(XT * k * XT);
            let mut mats: Vec<[&[u8]; 3]> = Vec::with_capacity(32);
            let mut kinds: Vec<(bool, bool)> = Vec::with_capacity(32);
            let prefetch_vnni = !std::env::var("QW_PREFETCH_VNNI").is_ok_and(|v| v == "0");
            let n_layers = roles.len();
            // gate rows [inter][dim]: the units prefetch() splits each matrix into
            let inter = roles[0][0].stride / roles[0][0].ty.row_bytes(dim);
            // the last layer's inputs (the GPU writes the next layer's over them after DONE), its next-layer logits, the
            // experts loaded for the coming layer and which layer that is
            let mut xp = vec![0f32; XT * dim];
            let mut logits = vec![0f32; XT * n_experts];
            let mut rank: Vec<usize> = (0..n_experts).collect();
            let mut tops: Vec<Vec<usize>> = vec![vec![]; XT];
            let mut pred: Vec<usize> = Vec::new();
            let mut pred_layer = usize::MAX;
            loop {
                seq = seq.wrapping_add(1);
                let mut spins = 0u64;
                while go.load(Ordering::Acquire).wrapping_sub(seq) as i32 <= -1 {
                    if st.load(Ordering::Relaxed) {
                        return;
                    }
                    spins += 1;
                    if spins < 1 << 22 {
                        std::hint::spin_loop();
                    } else {
                        std::thread::sleep(std::time::Duration::from_micros(50));
                    }
                }
                let t0 = std::time::Instant::now();
                let l = unsafe { *(at(LAYER) as *const u32) } as usize;
                let t = (unsafe { *(at(LAYER + 4) as *const u32) } as usize).clamp(1, XT);
                let sel = unsafe { std::slice::from_raw_parts(at(SEL) as *const i32, t * k) };
                for (j, &e) in sel.iter().enumerate() {
                    sh.routes[(l * XT) * k + j].store(e, Ordering::Relaxed);
                }
                let wts = unsafe { std::slice::from_raw_parts(at(WTS) as *const f32, t * k) };
                let x = unsafe { std::slice::from_raw_parts(at(X) as *const f32, t * dim) };
                let y = unsafe { std::slice::from_raw_parts_mut(at(y_off(dim)) as *mut f32, t * dim) };
                // the distinct experts the CPU computes for some row (non-resident, or resident for other positions),
                // each with its weight per token (0: not routed, or on the GPU for that row)
                ids.clear();
                let r = &roles[l];
                let pos0 = sh.pass_pos.load(Ordering::Relaxed);
                let mut miss = 0u64;
                for (j, &e) in sel.iter().enumerate() {
                    let e = e as usize;
                    let on_cpu = sh.on_cpu(l * n_experts + e, pos0 + (j / k) as i32);
                    is_cpu[j] = on_cpu;
                    if on_cpu {
                        miss += 1;
                        if !ids.contains(&e) {
                            ids.push(e);
                        }
                    }
                }
                // ascending expert ids: every token's output sums its experts in the same order whatever the window
                // (a verify row then has step()'s arithmetic)
                ids.sort_unstable();
                ex.clear();
                ex.extend(ids.iter().map(|&e| ExpertW { gu: r[0].ty, gate: r[0].slice(e), up: r[1].slice(e), dn: r[2].ty, down: r[2].slice(e), tails: NO_TAILS }));
                if pred_layer == l {
                    pf.cpu_experts.fetch_add(ids.len() as u64, Ordering::Relaxed);
                    pf.hits.fetch_add(ids.iter().filter(|e| pred.contains(e)).count() as u64, Ordering::Relaxed);
                }
                w.clear();
                w.resize(ids.len() * t, 0.0);
                for j in 0..t {
                    for i in 0..k {
                        let idx = j * k + i;
                        if !is_cpu[idx] {
                            continue;
                        }
                        if let Ok(u) = ids.binary_search(&(sel[idx] as usize)) {
                            w[u * t + j] = wts[idx];
                        }
                    }
                }
                if ex.is_empty() {
                    y.fill(0.0);
                } else {
                    cm.forward_overwrite(&ex, dim, x, t, &w, y);
                }
                pk.fetch_add(ex.len() as u64, Ordering::Relaxed);
                lk.fetch_add((t * k) as u64, Ordering::Relaxed);
                ms.fetch_add(miss, Ordering::Relaxed);
                bn.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                let next = la.as_ref().filter(|_| l + 1 < n_layers);
                let use_vnni = prefetch_vnni && dim % QK == 0 && matches!(next, Some(la) if matches!(la.routers[l + 1], RouterW::I8(_, _)));
                let use_xa = use_vnni && !ex.is_empty() && cm.xa_ready(t, dim);
                if next.is_some() && !use_xa {
                    xp[..t * dim].copy_from_slice(x);
                }
                done.store(seq, Ordering::Release);
                pred_layer = usize::MAX;
                if let Some(la) = next {
                    let tp = std::time::Instant::now();
                    let l1 = l + 1;
                    match (&la.routers[l1], use_vnni) {
                        (RouterW::I8(q, s), true) => {
                            if !use_xa {
                                cm.quantize_x(&xp[..t * dim], t, dim);
                            }
                            router_logits_i8_xa(&cm.pool, q, s, cm.xa(), t, dim, n_experts, &mut logits);
                        }
                        _ => router_logits(&cm.pool, &la.routers[l1], &xp[..t * dim], t, dim, n_experts, &mut logits),
                    }
                    // each row's top experts, best first; then rank by rank across the rows, the ones the CPU would
                    // compute for that row, at most `max`
                    for j in 0..t {
                        let lg = &logits[j * n_experts..(j + 1) * n_experts];
                        let by = |a: &usize, b: &usize| lg[*b].total_cmp(&lg[*a]);
                        rank.select_nth_unstable_by(la.top - 1, by);
                        rank[..la.top].sort_unstable_by(by);
                        tops[j].clear();
                        tops[j].extend_from_slice(&rank[..la.top]);
                    }
                    pred.clear();
                    'rank: for i in 0..la.top {
                        for j in 0..t {
                            let e = tops[j][i];
                            if !pred.contains(&e) && sh.on_cpu(l1 * n_experts + e, pos0 + j as i32) {
                                pred.push(e);
                                if pred.len() >= la.max {
                                    break 'rank;
                                }
                            }
                        }
                    }
                    let r1 = &roles[l1];
                    mats.clear();
                    mats.extend(pred.iter().map(|&e| [r1[0].slice(e), r1[1].slice(e), r1[2].slice(e)]));
                    kinds.clear();
                    kinds.resize(mats.len(), (false, false));
                    let next_go = seq.wrapping_add(1);
                    let arrived = || go.load(Ordering::Acquire).wrapping_sub(next_go) as i32 >= 0;
                    let (bytes, whole) = cm.prefetch(&mats, &kinds, false, dim, inter, &arrived);
                    pred_layer = l1;
                    pf.experts.fetch_add(pred.len() as u64, Ordering::Relaxed);
                    pf.bytes.fetch_add(bytes, Ordering::Relaxed);
                    pf.cut.fetch_add(!whole as u64, Ordering::Relaxed);
                    pf.ns.fetch_add(tp.elapsed().as_nanos() as u64, Ordering::Relaxed);
                    let calls = pf.calls.fetch_add(1, Ordering::Relaxed) + 1;
                    if calls % 200_000 == 0 {
                        let g = |a: &AtomicU64| a.load(Ordering::Relaxed);
                        eprintln!(
                            "qwen: CPU expert prefetch: {calls} layer calls, {:.1} experts and {:.1} MB a call, {:.0} us, {:.1}% cut by the next layer; {:.1}% of the next layers' {} CPU experts loaded",
                            g(&pf.experts) as f64 / calls as f64,
                            g(&pf.bytes) as f64 / calls as f64 / 1e6,
                            g(&pf.ns) as f64 / calls as f64 / 1e3,
                            100.0 * g(&pf.cut) as f64 / calls as f64,
                            100.0 * g(&pf.hits) as f64 / g(&pf.cpu_experts).max(1) as f64,
                            g(&pf.cpu_experts)
                        );
                    }
                }
            }
        })?;
        Ok(Worker { stop, handle: Some(handle), busy_ns, picks, lookups, misses, prefetch })
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn router_logits_vnni_matches_scalar_on_qact() {
        let (dim, ne) = (2560usize, 64usize);
        let mut seed = 0x1234_5678_9ABC_DEF0u64;
        let mut next = || -> u64 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            seed
        };
        let q: Vec<i8> = (0..ne * dim).map(|_| ((next() >> 56) as i8).clamp(-127, 127)).collect();
        let s: Vec<f32> = (0..ne).map(|i| 0.01 + 0.002 * (i % 13) as f32).collect();
        let cpus: Vec<usize> = (0..std::thread::available_parallelism().map_or(4, |n| n.get()).min(4)).collect();
        let pool = Pool::new(&cpus, std::time::Duration::from_millis(1));
        for t in [1usize, 2, 5, 8] {
            let x: Vec<f32> = (0..t * dim).map(|_| (((next() >> 48) as i16) as f32) / 16384.0).collect();
            let xa = QAct::new(&x, t, dim, &[GType::Q8_0]);
            let mut got = vec![0f32; t * ne];
            router_logits_i8_xa(&pool, &q, &s, &xa, t, dim, ne, &mut got);
            // Reference: exact scalar i8 dot against xa.dequant() (same block quantization, exact integer identity)
            let nb = dim / QK;
            let mut x_ptrs = [ConstI8Ptr(std::ptr::null()); XT];
            let mut x_scales = vec![0f32; t * nb];
            for j in 0..t {
                x_ptrs[j] = ConstI8Ptr(xa.qs(j).as_ptr());
                for b in 0..nb {
                    x_scales[j * nb + b] = xa.scale(j, b);
                }
            }
            let mut sc_out = [0f32; XT];
            for e in 0..ne {
                router_row_scalar(&q[e * dim..(e + 1) * dim], &x_ptrs, &x_scales, t, nb, s[e], &mut sc_out);
                for j in 0..t {
                    assert_eq!(got[j * ne + e].to_bits(), sc_out[j].to_bits(), "t={t} e={e} j={j}");
                }
            }
            // Also verify close relative agreement with f32 dot_i8 on unquantized x (prefetch accuracy)
            let mut f32_ref = vec![0f32; t * ne];
            let router = RouterW::I8(q.clone(), s.clone());
            router_logits(&pool, &router, &x, t, dim, ne, &mut f32_ref);
            let num: f64 = got.iter().zip(&f32_ref).map(|(&a, &b)| ((a - b) as f64).powi(2)).sum();
            let den: f64 = f32_ref.iter().map(|&b| (b as f64).powi(2)).sum();
            let rel = (num / den).sqrt();
            assert!(rel < 0.01, "t={t}: rel_rms={rel}");
        }
    }
}
