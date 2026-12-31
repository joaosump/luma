//! The CUDA boundary: one context + stream per device, device buffers, host-registered memory,
//! kernel launches, events and CUDA graphs. Driven from the thread that created it.
#![allow(clippy::missing_safety_doc)]

use anyhow::{Result, bail};
use cudarc::cublas::sys as cb;
use cudarc::driver::sys as cu;
use std::cell::Cell;
use std::ffi::{CStr, CString, c_void};

/// A CUDA driver API error returned by `check`. `fatal` marks sticky context-poisoning errors
/// (e.g. `CUDA_ERROR_LAUNCH_FAILED`, `CUDA_ERROR_ILLEGAL_ADDRESS`) from which the process cannot recover.
#[derive(Debug)]
pub struct CudaError {
    pub code: cu::CUresult,
    pub fatal: bool,
    text: String,
}

impl std::fmt::Display for CudaError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.text)
    }
}

impl std::error::Error for CudaError {}

pub fn is_fatal_code(r: cu::CUresult) -> bool {
    use cu::CUresult::*;
    matches!(
        r,
        CUDA_ERROR_LAUNCH_FAILED
            | CUDA_ERROR_ILLEGAL_ADDRESS
            | CUDA_ERROR_ILLEGAL_INSTRUCTION
            | CUDA_ERROR_HARDWARE_STACK_ERROR
            | CUDA_ERROR_MISALIGNED_ADDRESS
            | CUDA_ERROR_INVALID_ADDRESS_SPACE
            | CUDA_ERROR_INVALID_PC
            | CUDA_ERROR_ASSERT
            | CUDA_ERROR_ECC_UNCORRECTABLE
            | CUDA_ERROR_CONTEXT_IS_DESTROYED
            | CUDA_ERROR_UNKNOWN
    )
}

/// True if any cause in `err`'s chain is a fatal CUDA context error.
pub fn is_fatal_error(err: &anyhow::Error) -> bool {
    err.chain().any(|c| c.downcast_ref::<CudaError>().is_some_and(|e| e.fatal))
}

pub fn check(r: cu::CUresult, what: &str) -> Result<()> {
    if r == cu::CUresult::CUDA_SUCCESS {
        return Ok(());
    }
    let mut msg: *const std::ffi::c_char = std::ptr::null();
    unsafe { cu::cuGetErrorString(r, &mut msg) };
    let text = if msg.is_null() { format!("{r:?}") } else { unsafe { CStr::from_ptr(msg) }.to_string_lossy().into_owned() };
    Err(anyhow::Error::new(CudaError { code: r, fatal: is_fatal_code(r), text: format!("{what}: {text}") }))
}

const KERNEL_IMAGE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/luma.fatbin"));
/// `sm120a.cu`, for compute capability 12.0 only (empty when CUDA_ARCHS leaves 120 out)
const KERNEL_IMAGE_120A: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/sm120a.fatbin"));

/// [qwen4exp] One physical granule of device memory (CUDA's virtual memory management: `Gpu::vm_granule` bytes), mapped
/// into a `VmRange` or waiting for one; released on drop.
pub struct VmGranule(cu::CUmemGenericAllocationHandle);

impl Drop for VmGranule {
    fn drop(&mut self) {
        unsafe { cu::cuMemRelease(self.0) };
    }
}

/// [qwen4exp] Reserved device virtual addresses, granules mapped at granule-sized offsets on demand: an array that
/// grows and shrinks in place (kernels and CUDA graphs keep its address), and VRAM that moves between such ranges.
/// Unmapped and freed on drop.
pub struct VmRange {
    pub ptr: u64,
    pub bytes: usize,
    gran: usize,
    ctx: cu::CUcontext,
    ordinal: i32,
    map: Vec<Option<VmGranule>>,
}

impl VmRange {
    /// granule bytes
    pub fn granule(&self) -> usize {
        self.gran
    }

    /// granule-sized offsets
    pub fn len(&self) -> usize {
        self.map.len()
    }

    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    pub fn is_mapped(&self, i: usize) -> bool {
        self.map[i].is_some()
    }

    /// granules mapped
    pub fn mapped(&self) -> usize {
        self.map.iter().filter(|m| m.is_some()).count()
    }

    /// `g` at offset i, read-write for the device
    pub fn map(&mut self, i: usize, g: VmGranule) -> Result<()> {
        anyhow::ensure!(self.map[i].is_none(), "vm map: offset {i} is mapped already");
        let a = self.ptr + (i * self.gran) as u64;
        unsafe {
            cu::cuCtxSetCurrent(self.ctx);
            check(cu::cuMemMap(a, self.gran, 0, g.0, 0), "cuMemMap")?;
            let mut d: cu::CUmemAccessDesc = std::mem::zeroed();
            d.location.type_ = cu::CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE;
            d.location.id = self.ordinal;
            d.flags = cu::CUmemAccess_flags::CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
            check(cu::cuMemSetAccess(a, self.gran, &d, 1), "cuMemSetAccess")?;
        }
        self.map[i] = Some(g);
        Ok(())
    }

    /// offset i unmapped (no work may be using it): its granule
    pub fn unmap(&mut self, i: usize) -> Result<VmGranule> {
        let g = self.map[i].take().ok_or_else(|| anyhow::anyhow!("vm unmap: offset {i} is not mapped"))?;
        unsafe {
            cu::cuCtxSetCurrent(self.ctx);
            check(cu::cuMemUnmap(self.ptr + (i * self.gran) as u64, self.gran), "cuMemUnmap")?;
        }
        Ok(g)
    }
}

impl Drop for VmRange {
    fn drop(&mut self) {
        unsafe {
            cu::cuCtxSetCurrent(self.ctx);
            for i in 0..self.map.len() {
                if self.map[i].take().is_some() {
                    cu::cuMemUnmap(self.ptr + (i * self.gran) as u64, self.gran);
                }
            }
            cu::cuMemAddressFree(self.ptr, self.bytes);
        }
    }
}

/// Device memory, freed on drop.
pub struct Buf {
    pub ptr: u64,
    pub bytes: usize,
    /// null for a view carved from another buffer (`Gpu::with_carve`): not freed here
    ctx: cu::CUcontext,
}

impl Buf {
    /// [qwen4exp] a view of device memory owned elsewhere (a `VmRange`'s): not freed here
    pub fn view(ptr: u64, bytes: usize) -> Buf {
        Buf { ptr, bytes, ctx: std::ptr::null_mut() }
    }
}

impl Drop for Buf {
    fn drop(&mut self) {
        if self.ptr != 0 && !self.ctx.is_null() {
            unsafe {
                cu::cuCtxSetCurrent(self.ctx);
                cu::cuMemFree_v2(self.ptr);
            }
        }
    }
}

#[derive(Clone, Copy)]
pub struct Kernel(cu::CUfunction);
unsafe impl Send for Kernel {}

#[derive(Clone, Copy, Debug)]
pub enum Arg {
    P(u64),
    I(i32),
    F(f32),
    D(f64),
}

pub struct Gpu {
    pub ordinal: i32,
    pub name: String,
    pub sms: usize,
    /// L2 cache bytes (CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE)
    pub l2: usize,
    pub arch: u32,
    ctx: cu::CUcontext,
    pub stream: cu::CUstream,
    /// second stream for copies that overlap the main stream (prefill expert streaming)
    pub side: cu::CUstream,
    /// high-priority third stream: GPU0's decode work beside the main stream's (hc mixes, the attention's
    /// KV / compressor / indexer branch, L2 prefetches)
    aux: cu::CUstream,
    /// where `launch` goes: the main stream, or the aux stream between `set_aux(true)` and `set_aux(false)`
    cur: Cell<cu::CUstream>,
    module: cu::CUmodule,
    /// KERNEL_IMAGE_120A on a GPU of compute capability 12.0, else null
    module_120a: cu::CUmodule,
    blas: Cell<cb::cublasHandle_t>,
    /// a second cuBLAS handle and the stream it is bound to (`gemm_f16_bg`)
    blas_bg: Cell<(cb::cublasHandle_t, cu::CUstream)>,
    /// (next, end) of the range `alloc` carves views from inside `with_carve`; (0, 0) = cuMemAlloc
    carve: Cell<(u64, u64)>,
}

/// A main + aux stream pair outside the `Gpu` (`Gpu::new_streams`, `Gpu::swap_streams`).
pub struct Streams {
    main: cu::CUstream,
    aux: cu::CUstream,
}

unsafe impl Send for Streams {}

/// A low-priority stream for background uploads (`Gpu::bg_stream`); lives as long as the process' context
#[derive(Clone)]
pub struct BgStream(cu::CUstream);

unsafe impl Send for BgStream {}

#[derive(Clone, Copy)]
pub struct Event(cu::CUevent);

impl Event {
    /// release the event (no use of it, or of a copy, afterwards); work it was recorded behind may still run
    pub fn destroy(self) {
        unsafe { cu::cuEventDestroy_v2(self.0) };
    }

    /// [qwen4exp-spec4] whether the work `e` was recorded behind has completed (cuEventQuery: no wait)
    pub fn done(&self) -> Result<bool> {
        match unsafe { cu::cuEventQuery(self.0) } {
            cu::CUresult::CUDA_SUCCESS => Ok(true),
            cu::CUresult::CUDA_ERROR_NOT_READY => Ok(false),
            e => check(e, "cuEventQuery").map(|()| false),
        }
    }

    /// block the calling host thread until the work `e` was recorded behind has completed (thread-safe, no ctx bind)
    pub fn sync(&self) -> Result<()> {
        unsafe { check(cu::cuEventSynchronize(self.0), "cuEventSynchronize") }
    }
}

unsafe impl Send for Event {}
unsafe impl Sync for Event {}

unsafe impl Send for Gpu {}

impl Gpu {
    pub fn new(ordinal: i32) -> Result<Gpu> {
        if KERNEL_IMAGE.is_empty() {
            bail!("built without the `cuda` feature: no kernels");
        }
        unsafe {
            check(cu::cuInit(0), "cuInit")?;
            let mut dev = 0;
            check(cu::cuDeviceGet(&mut dev, ordinal), "cuDeviceGet")?;
            let mut ctx = std::ptr::null_mut();
            check(cu::cuDevicePrimaryCtxRetain(&mut ctx, dev), "cuDevicePrimaryCtxRetain")?;
            check(cu::cuCtxSetCurrent(ctx), "cuCtxSetCurrent")?;
            let mut name = [0 as std::ffi::c_char; 256];
            check(cu::cuDeviceGetName(name.as_mut_ptr(), 256, dev), "cuDeviceGetName")?;
            let name = CStr::from_ptr(name.as_ptr()).to_string_lossy().into_owned();
            let attr = |a| -> Result<i32> {
                let mut v = 0;
                check(cu::cuDeviceGetAttribute(&mut v, a, dev), "cuDeviceGetAttribute")?;
                Ok(v)
            };
            use cu::CUdevice_attribute::*;
            let major = attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)?;
            let minor = attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)?;
            let sms = attr(CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)? as usize;
            let l2 = attr(CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE)? as usize;
            let mut stream = std::ptr::null_mut();
            check(cu::cuStreamCreate(&mut stream, cu::CUstream_flags::CU_STREAM_NON_BLOCKING as u32), "cuStreamCreate")?;
            let mut side = std::ptr::null_mut();
            check(cu::cuStreamCreate(&mut side, cu::CUstream_flags::CU_STREAM_NON_BLOCKING as u32), "cuStreamCreate")?;
            let (mut lo, mut hi) = (0, 0);
            check(cu::cuCtxGetStreamPriorityRange(&mut lo, &mut hi), "cuCtxGetStreamPriorityRange")?;
            let mut aux = std::ptr::null_mut();
            check(cu::cuStreamCreateWithPriority(&mut aux, cu::CUstream_flags::CU_STREAM_NON_BLOCKING as u32, hi), "cuStreamCreateWithPriority")?;
            // (8-byte aligned)
            let aligned = |image: &[u8]| {
                let mut v = vec![0u64; image.len().div_ceil(8)];
                std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, image.len()).copy_from_slice(image);
                v
            };
            let image = aligned(KERNEL_IMAGE);
            let mut module = std::ptr::null_mut();
            // CUDA_ARCHS as build.rs read it (its default when unset): SASS only, so the device's arch must be listed
            let archs = option_env!("CUDA_ARCHS").unwrap_or("86,120");
            check(cu::cuModuleLoadData(&mut module, image.as_ptr() as *const c_void), "cuModuleLoadData").map_err(|e| {
                anyhow::anyhow!("{e} ({name}: compute capability {major}.{minor}; kernels built for CUDA_ARCHS={archs}, which must list {major}{minor})")
            })?;
            let mut module_120a = std::ptr::null_mut();
            if (major, minor) == (12, 0) && !KERNEL_IMAGE_120A.is_empty() {
                let image = aligned(KERNEL_IMAGE_120A);
                check(cu::cuModuleLoadData(&mut module_120a, image.as_ptr() as *const c_void), "cuModuleLoadData (sm_120a)")?;
            }
            Ok(Gpu { ordinal, name, sms, l2, arch: (major * 10 + minor) as u32, ctx, stream, side, aux, cur: Cell::new(stream), module, module_120a, blas: Cell::new(std::ptr::null_mut()), blas_bg: Cell::new((std::ptr::null_mut(), std::ptr::null_mut())), carve: Cell::new((0, 0)) })
        }
    }

    /// The device and the cuBLAS release this GPU's work runs on, as text: rows computed on another architecture or by
    /// another cuBLAS may differ in their last bits (the conversation cache's disk fingerprint)
    pub fn identity(&self) -> Result<String> {
        let prop = |p: cb::libraryPropertyType_t| -> Result<i32> {
            let mut v = 0;
            let st = unsafe { cb::cublasGetProperty(p, &mut v) };
            if st != cb::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
                bail!("cublasGetProperty: {st:?}");
            }
            Ok(v)
        };
        use cb::libraryPropertyType_t::*;
        Ok(format!("{} sm_{} cuBLAS {}.{}.{}", self.name, self.arch, prop(MAJOR_VERSION)?, prop(MINOR_VERSION)?, prop(PATCH_LEVEL)?))
    }

    /// The device's UUID as NVML and nvidia-smi write it ("GPU-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx"): the dashboard
    /// finds this device among NVML's (which ignores CUDA_VISIBLE_DEVICES) by it
    pub fn uuid(&self) -> Result<String> {
        let mut dev = 0;
        let mut u = cu::CUuuid { bytes: [0; 16] };
        unsafe {
            check(cu::cuDeviceGet(&mut dev, self.ordinal), "cuDeviceGet")?;
            check(cu::cuDeviceGetUuid_v2(&mut u, dev), "cuDeviceGetUuid")?;
        }
        let h: String = u.bytes.iter().map(|&b| format!("{:02x}", b as u8)).collect();
        Ok(format!("GPU-{}-{}-{}-{}-{}", &h[..8], &h[8..12], &h[12..16], &h[16..20], &h[20..]))
    }

    pub fn bind(&self) {
        unsafe { cu::cuCtxSetCurrent(self.ctx) };
    }

    fn blas(&self) -> Result<cb::cublasHandle_t> {
        if self.blas.get().is_null() {
            self.bind();
            let mut h = std::ptr::null_mut();
            unsafe {
                let st = cb::cublasCreate_v2(&mut h);
                if st != cb::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
                    bail!("cublasCreate: {st:?}");
                }
                cb::cublasSetStream_v2(h, self.stream.cast());
            }
            self.blas.set(h);
        }
        Ok(self.blas.get())
    }

    /// a second handle bound to `s` (created once, rebound when `s` changes)
    fn blas_bg(&self, s: &BgStream) -> Result<cb::cublasHandle_t> {
        let (mut h, bound) = self.blas_bg.get();
        self.bind();
        if h.is_null() {
            let st = unsafe { cb::cublasCreate_v2(&mut h) };
            if st != cb::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
                bail!("cublasCreate: {st:?}");
            }
        }
        if bound != s.0 {
            unsafe { cb::cublasSetStream_v2(h, s.0.cast()) };
        }
        self.blas_bg.set((h, s.0));
        Ok(h)
    }

    /// y[rows][ldy] (f32) = x[rows][inp] (f16) . w[out][inp]^T (f16), f32 accumulation (tensor cores)
    pub fn gemm_f16(&self, x: u64, w: u64, y: u64, rows: usize, inp: usize, out: usize, ldy: usize) -> Result<()> {
        self.gemm_f16_to(x, w, y, cb::cudaDataType_t::CUDA_R_32F, rows, inp, out, ldy)
    }

    /// as `gemm_f16` with y f16 (rounded from the f32 accumulation)
    pub fn gemm_f16h(&self, x: u64, w: u64, y: u64, rows: usize, inp: usize, out: usize, ldy: usize) -> Result<()> {
        self.gemm_f16_to(x, w, y, cb::cudaDataType_t::CUDA_R_16F, rows, inp, out, ldy)
    }

    /// [QW-P23 / DS-P46] Class A: y[rows][ldy] (f16) = x[rows][inp] (f16) . w[out][inp]^T (f16), FP16 accumulation
    /// (CUBLAS_COMPUTE_16F: 2x tensor-core rate on RTX 5090 sm_120 where FP32-acc is half-rate).
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_f16h_c16(&self, x: u64, w: u64, y: u64, rows: usize, inp: usize, out: usize, ldy: usize) -> Result<()> {
        let h = self.blas()?;
        self.gemm_f16h_c16_h(h, x, w, y, rows, inp, out, ldy)
    }

    /// [DS-P46] `gemm_f16h_c16` on background stream `s` (for `gu_par` FP16-acc up GEMM beside gate GEMM)
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_f16h_c16_bg(&self, s: &BgStream, x: u64, w: u64, y: u64, rows: usize, inp: usize, out: usize, ldy: usize) -> Result<()> {
        let h = self.blas_bg(s)?;
        self.gemm_f16h_c16_h(h, x, w, y, rows, inp, out, ldy)
    }

    #[allow(clippy::too_many_arguments)]
    fn gemm_f16h_c16_h(&self, h: cb::cublasHandle_t, x: u64, w: u64, y: u64, rows: usize, inp: usize, out: usize, ldy: usize) -> Result<()> {
        self.bind();
        let (alpha, beta): (u16, u16) = (0x3C00u16, 0x0000u16); // f16 1.0, 0.0
        let st = unsafe {
            cb::cublasGemmEx(
                h,
                cb::cublasOperation_t::CUBLAS_OP_T,
                cb::cublasOperation_t::CUBLAS_OP_N,
                out as i32,
                rows as i32,
                inp as i32,
                (&alpha as *const u16).cast(),
                w as *const c_void,
                cb::cudaDataType_t::CUDA_R_16F,
                inp as i32,
                x as *const c_void,
                cb::cudaDataType_t::CUDA_R_16F,
                inp as i32,
                (&beta as *const u16).cast(),
                y as *mut c_void,
                cb::cudaDataType_t::CUDA_R_16F,
                ldy as i32,
                cb::cublasComputeType_t::CUBLAS_COMPUTE_16F,
                cb::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
            )
        };
        if st != cb::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
            bail!("cublasGemmEx (f16 acc): {st:?}");
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn gemm_f16_to(&self, x: u64, w: u64, y: u64, yt: cb::cudaDataType_t, rows: usize, inp: usize, out: usize, ldy: usize) -> Result<()> {
        let h = self.blas()?;
        self.gemm_f16_h(h, x, w, y, yt, rows, inp, out, ldy)
    }

    /// `gemm_f16` on `s` through the second handle: the same call (LUMA_PREFILL_GU_PAR's up GEMM beside
    /// the main stream's gate GEMM)
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_f16_bg(&self, s: &BgStream, x: u64, w: u64, y: u64, rows: usize, inp: usize, out: usize, ldy: usize) -> Result<()> {
        let h = self.blas_bg(s)?;
        self.gemm_f16_h(h, x, w, y, cb::cudaDataType_t::CUDA_R_32F, rows, inp, out, ldy)
    }

    #[allow(clippy::too_many_arguments)]
    fn gemm_f16_h(&self, h: cb::cublasHandle_t, x: u64, w: u64, y: u64, yt: cb::cudaDataType_t, rows: usize, inp: usize, out: usize, ldy: usize) -> Result<()> {
        self.bind();
        let (alpha, beta) = (1f32, 0f32);
        // column-major view: y^T (out x rows) = W (out x inp) . x^T (inp x rows)
        let st = unsafe {
            cb::cublasGemmEx(
                h,
                cb::cublasOperation_t::CUBLAS_OP_T,
                cb::cublasOperation_t::CUBLAS_OP_N,
                out as i32,
                rows as i32,
                inp as i32,
                (&alpha as *const f32).cast(),
                w as *const c_void,
                cb::cudaDataType_t::CUDA_R_16F,
                inp as i32,
                x as *const c_void,
                cb::cudaDataType_t::CUDA_R_16F,
                inp as i32,
                (&beta as *const f32).cast(),
                y as *mut c_void,
                yt,
                ldy as i32,
                cb::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                cb::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
            )
        };
        if st != cb::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
            bail!("cublasGemmEx: {st:?}");
        }
        Ok(())
    }

    /// y[rows][ldy] (i32) = x[rows][inp] (i8) . w[out][inp]^T (i8), exact i32 accumulation (IMMA tensor
    /// cores); rows, inp, out and ldy multiples of 4
    pub fn gemm_i8(&self, x: u64, w: u64, y: u64, rows: usize, inp: usize, out: usize, ldy: usize) -> Result<()> {
        self.gemm_i8_h(self.blas()?, x, w, y, rows, inp, out, ldy)
    }

    /// `gemm_i8` on `s` through the second handle
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_i8_bg(&self, s: &BgStream, x: u64, w: u64, y: u64, rows: usize, inp: usize, out: usize, ldy: usize) -> Result<()> {
        self.gemm_i8_h(self.blas_bg(s)?, x, w, y, rows, inp, out, ldy)
    }

    #[allow(clippy::too_many_arguments)]
    fn gemm_i8_h(&self, h: cb::cublasHandle_t, x: u64, w: u64, y: u64, rows: usize, inp: usize, out: usize, ldy: usize) -> Result<()> {
        self.bind();
        let (alpha, beta) = (1i32, 0i32);
        let st = unsafe {
            cb::cublasGemmEx(
                h,
                cb::cublasOperation_t::CUBLAS_OP_T,
                cb::cublasOperation_t::CUBLAS_OP_N,
                out as i32,
                rows as i32,
                inp as i32,
                (&alpha as *const i32).cast(),
                w as *const c_void,
                cb::cudaDataType_t::CUDA_R_8I,
                inp as i32,
                x as *const c_void,
                cb::cudaDataType_t::CUDA_R_8I,
                inp as i32,
                (&beta as *const i32).cast(),
                y as *mut c_void,
                cb::cudaDataType_t::CUDA_R_32I,
                ldy as i32,
                cb::cublasComputeType_t::CUBLAS_COMPUTE_32I,
                cb::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
            )
        };
        if st != cb::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
            bail!("cublasGemmEx (int8): {st:?}");
        }
        Ok(())
    }

    /// y[rows][ldy] (f32) = x[rows][inp] (bf16) . w[out][inp]^T (bf16), f32 accumulation
    pub fn gemm_bf16(&self, x: u64, w: u64, y: u64, rows: usize, inp: usize, out: usize, ldy: usize) -> Result<()> {
        let h = self.blas()?;
        self.bind();
        let (alpha, beta) = (1f32, 0f32);
        // column-major view: y^T (out x rows) = W (out x inp) . x^T (inp x rows)
        let st = unsafe {
            cb::cublasGemmEx(
                h,
                cb::cublasOperation_t::CUBLAS_OP_T,
                cb::cublasOperation_t::CUBLAS_OP_N,
                out as i32,
                rows as i32,
                inp as i32,
                (&alpha as *const f32).cast(),
                w as *const c_void,
                cb::cudaDataType_t::CUDA_R_16BF,
                inp as i32,
                x as *const c_void,
                cb::cudaDataType_t::CUDA_R_16BF,
                inp as i32,
                (&beta as *const f32).cast(),
                y as *mut c_void,
                cb::cudaDataType_t::CUDA_R_32F,
                ldy as i32,
                cb::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                cb::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
            )
        };
        if st != cb::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
            bail!("cublasGemmEx: {st:?}");
        }
        Ok(())
    }

    /// Batched bf16 GEMM, f32 out, `batch` problems at fixed strides (elements):
    /// y[rows][ldy] = x[rows][ldx] . op(w), with op(w) = w[out][ldw]^T (`w_t`) or w[inp][ldw] (not `w_t`)
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_bf16_sb(&self, w_t: bool, x: u64, w: u64, y: u64, rows: usize, inp: usize, out: usize, ldx: usize, ldw: usize, ldy: usize,
                        sx: usize, sw: usize, sy: usize, batch: usize) -> Result<()> {
        let h = self.blas()?;
        self.bind();
        let (alpha, beta) = (1f32, 0f32);
        // column-major view: y^T (out x rows) = op(W) (out x inp) . x^T (inp x rows)
        let st = unsafe {
            cb::cublasGemmStridedBatchedEx(
                h,
                if w_t { cb::cublasOperation_t::CUBLAS_OP_T } else { cb::cublasOperation_t::CUBLAS_OP_N },
                cb::cublasOperation_t::CUBLAS_OP_N,
                out as i32,
                rows as i32,
                inp as i32,
                (&alpha as *const f32).cast(),
                w as *const c_void,
                cb::cudaDataType_t::CUDA_R_16BF,
                ldw as i32,
                sw as i64,
                x as *const c_void,
                cb::cudaDataType_t::CUDA_R_16BF,
                ldx as i32,
                sx as i64,
                (&beta as *const f32).cast(),
                y as *mut c_void,
                cb::cudaDataType_t::CUDA_R_32F,
                ldy as i32,
                sy as i64,
                batch as i32,
                cb::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                cb::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
            )
        };
        if st != cb::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
            bail!("cublasGemmStridedBatchedEx: {st:?}");
        }
        Ok(())
    }

    /// y[rows][ldy] (f32) = x[rows][inp] (f32) . w[out][inp]^T (f32), exact f32 (no TF32)
    pub fn gemm_f32(&self, x: u64, w: u64, y: u64, rows: usize, inp: usize, out: usize, ldy: usize) -> Result<()> {
        let h = self.blas()?;
        self.bind();
        let (alpha, beta) = (1f32, 0f32);
        let st = unsafe {
            cb::cublasSgemm_v2(
                h,
                cb::cublasOperation_t::CUBLAS_OP_T,
                cb::cublasOperation_t::CUBLAS_OP_N,
                out as i32,
                rows as i32,
                inp as i32,
                &alpha,
                w as *const f32,
                inp as i32,
                x as *const f32,
                inp as i32,
                &beta,
                y as *mut f32,
                ldy as i32,
            )
        };
        if st != cb::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
            bail!("cublasSgemm: {st:?}");
        }
        Ok(())
    }

    pub fn dtod(&self, dst: u64, src: u64, bytes: usize) -> Result<()> {
        self.bind();
        unsafe { check(cu::cuMemcpyDtoDAsync_v2(dst, src, bytes, self.cur.get()), "cuMemcpyDtoDAsync") }
    }

    pub fn kernel(&self, name: &str) -> Result<Kernel> {
        let c = CString::new(name)?;
        let mut f = std::ptr::null_mut();
        unsafe { check(cu::cuModuleGetFunction(&mut f, self.module, c.as_ptr()), name)? };
        Ok(Kernel(f))
    }

    /// A kernel of `sm120a.cu`; None on a GPU of another compute capability than 12.0
    pub fn kernel_120a(&self, name: &str) -> Result<Option<Kernel>> {
        if self.module_120a.is_null() {
            return Ok(None);
        }
        let c = CString::new(name)?;
        let mut f = std::ptr::null_mut();
        unsafe { check(cu::cuModuleGetFunction(&mut f, self.module_120a, c.as_ptr()), name)? };
        Ok(Some(Kernel(f)))
    }

    pub fn set_smem(&self, k: Kernel, bytes: usize) -> Result<()> {
        unsafe {
            check(
                cu::cuFuncSetAttribute(
                    k.0,
                    cu::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                    bytes as i32,
                ),
                "cuFuncSetAttribute",
            )
        }
    }

    pub fn alloc(&self, bytes: usize) -> Result<Buf> {
        let (next, end) = self.carve.get();
        if end != 0 {
            // a view of the carve range (`with_carve`): no allocation, nothing freed with it
            let p = next.next_multiple_of(512);
            anyhow::ensure!(p + bytes.max(1) as u64 <= end, "carve: {bytes} bytes do not fit in the {} left", end.saturating_sub(p));
            self.carve.set((p + bytes.max(1) as u64, end));
            return Ok(Buf { ptr: p, bytes, ctx: std::ptr::null_mut() });
        }
        self.bind();
        let mut p = 0;
        unsafe { check(cu::cuMemAlloc_v2(&mut p, bytes.max(1)), "cuMemAlloc")? };
        Ok(Buf { ptr: p, bytes, ctx: self.ctx })
    }

    /// Run `f` with `alloc` handing out views of slab[0..bytes] (bump order, 512-byte aligned) instead
    /// of allocating: the views live as long as the slab's memory, which must outlive them. LUMA_LEND carves the
    /// prefill buffers and the expert tail from one slab, so handing the VRAM back and forth frees nothing.
    pub fn with_carve<T>(&self, slab: u64, bytes: usize, f: impl FnOnce() -> Result<T>) -> Result<T> {
        anyhow::ensure!(self.carve.get().1 == 0, "with_carve: already carving");
        // reset on return and on unwind: a panic in `f` must not leave `alloc` handing out slab views
        struct Reset<'a>(&'a Cell<(u64, u64)>);
        impl Drop for Reset<'_> {
            fn drop(&mut self) {
                self.0.set((0, 0));
            }
        }
        self.carve.set((slab, slab + bytes as u64));
        let _reset = Reset(&self.carve);
        f()
    }

    fn vm_prop(&self) -> cu::CUmemAllocationProp {
        let mut p: cu::CUmemAllocationProp = unsafe { std::mem::zeroed() };
        p.type_ = cu::CUmemAllocationType::CU_MEM_ALLOCATION_TYPE_PINNED;
        p.location.type_ = cu::CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE;
        p.location.id = self.ordinal;
        p
    }

    /// [qwen4exp] the granule of the virtual memory calls (bytes)
    pub fn vm_granule(&self) -> Result<usize> {
        self.bind();
        let (mut g, p) = (0usize, self.vm_prop());
        unsafe { check(cu::cuMemGetAllocationGranularity(&mut g, &p, cu::CUmemAllocationGranularity_flags::CU_MEM_ALLOC_GRANULARITY_MINIMUM), "cuMemGetAllocationGranularity")? };
        Ok(g)
    }

    /// [qwen4exp] `bytes` (granules) of reserved virtual addresses, none mapped
    pub fn vm_reserve(&self, bytes: usize) -> Result<VmRange> {
        let gran = self.vm_granule()?;
        let n = bytes.div_ceil(gran);
        let mut ptr = 0;
        unsafe { check(cu::cuMemAddressReserve(&mut ptr, n * gran, gran, 0, 0), "cuMemAddressReserve")? };
        Ok(VmRange { ptr, bytes: n * gran, gran, ctx: self.ctx, ordinal: self.ordinal, map: (0..n).map(|_| None).collect() })
    }

    /// [qwen4exp] a fresh physical granule of `gran` bytes (None: no VRAM left)
    pub fn vm_create(&self, gran: usize) -> Result<Option<VmGranule>> {
        self.bind();
        let (mut h, p) = (0, self.vm_prop());
        let r = unsafe { cu::cuMemCreate(&mut h, gran, &p, 0) };
        if r == cu::CUresult::CUDA_ERROR_OUT_OF_MEMORY {
            return Ok(None);
        }
        check(r, "cuMemCreate")?;
        Ok(Some(VmGranule(h)))
    }

    pub fn alloc_zeroed(&self, bytes: usize) -> Result<Buf> {
        let b = self.alloc(bytes)?;
        self.memset(b.ptr, bytes)?;
        Ok(b)
    }

    pub fn memset(&self, ptr: u64, bytes: usize) -> Result<()> {
        self.bind();
        unsafe { check(cu::cuMemsetD8Async(ptr, 0, bytes, self.stream), "cuMemsetD8Async") }
    }

    /// `n` u32 words at `ptr` set to `v`, in stream order (a device counter written without host staging)
    pub fn memset_u32(&self, ptr: u64, v: u32, n: usize) -> Result<()> {
        self.bind();
        unsafe { check(cu::cuMemsetD32Async(ptr, v, n, self.stream), "cuMemsetD32Async") }
    }

    /// New buffer holding `data`, in stream order (a NULL-stream cuMemcpyHtoD from pageable memory can return before
    /// its DMA lands, and our non-blocking stream does not wait for it: kernels read stale tails).
    pub fn upload<T: Copy>(&self, data: &[T]) -> Result<Buf> {
        let b = self.alloc(std::mem::size_of_val(data))?;
        self.htod_sync(b.ptr, data)?;
        Ok(b)
    }

    /// synchronous copy host -> device (any host memory)
    /// Copy in stream order (after everything already queued) and wait: `src` may be reused on return.
    /// (A plain cuMemcpyHtoD runs on the NULL stream, which does not order against our non-blocking stream.)
    pub fn htod_sync<T: Copy>(&self, dst: u64, src: &[T]) -> Result<()> {
        self.bind();
        unsafe {
            check(cu::cuMemcpyHtoDAsync_v2(dst, src.as_ptr() as *const c_void, std::mem::size_of_val(src), self.stream), "cuMemcpyHtoDAsync")?;
            check(cu::cuStreamSynchronize(self.stream), "cuStreamSynchronize")
        }
    }

    /// async copy on the stream; `src` must be page-locked (registered) for real asynchrony
    pub fn htod<T: Copy>(&self, dst: u64, src: &[T]) -> Result<()> {
        self.bind();
        unsafe {
            check(
                cu::cuMemcpyHtoDAsync_v2(dst, src.as_ptr() as *const c_void, std::mem::size_of_val(src), self.stream),
                "cuMemcpyHtoDAsync",
            )
        }
    }

    pub fn dtoh<T: Copy>(&self, dst: &mut [T], src: u64) -> Result<()> {
        self.bind();
        unsafe {
            check(
                cu::cuMemcpyDtoHAsync_v2(dst.as_mut_ptr() as *mut c_void, src, std::mem::size_of_val(dst), self.stream),
                "cuMemcpyDtoHAsync",
            )
        }
    }

    pub fn download<T: Copy + Default>(&self, src: u64, n: usize) -> Result<Vec<T>> {
        let mut v = vec![T::default(); n];
        self.sync()?;
        unsafe { check(cu::cuMemcpyDtoH_v2(v.as_mut_ptr() as *mut c_void, src, n * std::mem::size_of::<T>()), "cuMemcpyDtoH")? };
        Ok(v)
    }

    pub fn sync(&self) -> Result<()> {
        self.bind();
        unsafe { check(cu::cuStreamSynchronize(self.stream), "cuStreamSynchronize") }
    }

    /// wait for every stream of the context (before freeing buffers several streams used)
    pub fn sync_all(&self) -> Result<()> {
        self.bind();
        unsafe { check(cu::cuCtxSynchronize(), "cuCtxSynchronize") }
    }

    pub fn mem_info(&self) -> Result<(usize, usize)> {
        self.bind();
        let (mut free, mut total) = (0, 0);
        unsafe { check(cu::cuMemGetInfo_v2(&mut free, &mut total), "cuMemGetInfo")? };
        Ok((free, total))
    }

    pub fn event(&self) -> Result<Event> {
        self.bind();
        let mut e = std::ptr::null_mut();
        unsafe { check(cu::cuEventCreate(&mut e, cu::CUevent_flags::CU_EVENT_DISABLE_TIMING as u32), "cuEventCreate")? };
        Ok(Event(e))
    }

    /// an event with timing enabled (for `elapsed_ms`)
    pub fn timed_event(&self) -> Result<Event> {
        self.bind();
        let mut e = std::ptr::null_mut();
        unsafe { check(cu::cuEventCreate(&mut e, 0), "cuEventCreate")? };
        Ok(Event(e))
    }

    /// milliseconds between two completed timed events
    pub fn elapsed_ms(&self, a: Event, b: Event) -> Result<f32> {
        let mut ms = 0f32;
        unsafe { check(cu::cuEventElapsedTime_v2(&mut ms, a.0, b.0), "cuEventElapsedTime")? };
        Ok(ms)
    }

    /// record `e` on the main (side = false) or side stream
    pub fn record(&self, e: Event, side: bool) -> Result<()> {
        unsafe { check(cu::cuEventRecord(e.0, if side { self.side } else { self.stream }), "cuEventRecord") }
    }

    /// make the main (side = false) or side stream wait for `e`
    pub fn wait(&self, e: Event, side: bool) -> Result<()> {
        unsafe { check(cu::cuStreamWaitEvent(if side { self.side } else { self.stream }, e.0, 0), "cuStreamWaitEvent") }
    }

    /// record `e` on the aux stream
    pub fn record_aux(&self, e: Event) -> Result<()> {
        unsafe { check(cu::cuEventRecord(e.0, self.aux), "cuEventRecord") }
    }

    /// make the aux stream wait for `e`
    pub fn wait_aux(&self, e: Event) -> Result<()> {
        unsafe { check(cu::cuStreamWaitEvent(self.aux, e.0, 0), "cuStreamWaitEvent") }
    }

    /// async host->device copy on the side stream (`src` should be page-locked to overlap)
    pub fn htod_side<T: Copy>(&self, dst: u64, src: &[T]) -> Result<()> {
        self.bind();
        unsafe {
            check(
                cu::cuMemcpyHtoDAsync_v2(dst, src.as_ptr() as *const c_void, std::mem::size_of_val(src), self.side),
                "cuMemcpyHtoDAsync",
            )
        }
    }

    /// async device->host copy on the side stream (`dst` should be page-locked to overlap)
    pub fn dtoh_side<T: Copy>(&self, dst: &mut [T], src: u64) -> Result<()> {
        self.bind();
        unsafe {
            check(
                cu::cuMemcpyDtoHAsync_v2(dst.as_mut_ptr() as *mut c_void, src, std::mem::size_of_val(dst), self.side),
                "cuMemcpyDtoHAsync",
            )
        }
    }

    /// [qwen4exp] async device->host copy on the aux stream (`dst` should be page-locked): beside the side stream's
    /// host->device queue
    pub fn dtoh_aux<T: Copy>(&self, dst: &mut [T], src: u64) -> Result<()> {
        self.bind();
        unsafe {
            check(
                cu::cuMemcpyDtoHAsync_v2(dst.as_mut_ptr() as *mut c_void, src, std::mem::size_of_val(dst), self.aux),
                "cuMemcpyDtoHAsync",
            )
        }
    }

    /// Stream waits until the u32 at `addr` (device-visible, e.g. mapped host memory) is >= `value`.
    pub fn wait_value(&self, addr: u64, value: u32) -> Result<()> {
        unsafe {
            check(
                cu::cuStreamWaitValue32_v2(self.stream, addr, value, cu::CUstreamWaitValue_flags::CU_STREAM_WAIT_VALUE_GEQ as u32),
                "cuStreamWaitValue32",
            )
        }
    }

    /// Stream writes `value` to the u32 at `addr` once prior work on the stream is done.
    pub fn write_value(&self, addr: u64, value: u32) -> Result<()> {
        unsafe { check(cu::cuStreamWriteValue32_v2(self.stream, addr, value, 0), "cuStreamWriteValue32") }
    }

    /// `wait_value` and `write_value` on the side stream
    pub fn wait_value_side(&self, addr: u64, value: u32) -> Result<()> {
        unsafe { check(cu::cuStreamWaitValue32_v2(self.side, addr, value, cu::CUstreamWaitValue_flags::CU_STREAM_WAIT_VALUE_GEQ as u32), "cuStreamWaitValue32") }
    }
    pub fn write_value_side(&self, addr: u64, value: u32) -> Result<()> {
        unsafe { check(cu::cuStreamWriteValue32_v2(self.side, addr, value, 0), "cuStreamWriteValue32") }
    }

    /// `wait_value` on the stream `launch` goes to (the aux stream between `set_aux(true)` and `set_aux(false)`)
    pub fn wait_value_cur(&self, addr: u64, value: u32) -> Result<()> {
        unsafe {
            check(
                cu::cuStreamWaitValue32_v2(self.cur.get(), addr, value, cu::CUstreamWaitValue_flags::CU_STREAM_WAIT_VALUE_GEQ as u32),
                "cuStreamWaitValue32",
            )
        }
    }

    /// `write_value` on the stream `launch` goes to
    pub fn write_value_cur(&self, addr: u64, value: u32) -> Result<()> {
        unsafe { check(cu::cuStreamWriteValue32_v2(self.cur.get(), addr, value, 0), "cuStreamWriteValue32") }
    }

    /// on the main stream, or on the aux stream while `set_aux(true)` holds
    pub fn launch(&self, k: Kernel, grid: (u32, u32, u32), block: u32, smem: u32, args: &[Arg]) -> Result<()> {
        self.launch_on(self.cur.get(), k, grid, block, smem, args, 1)
    }

    /// `launch` as thread block clusters of `cluster` blocks along x (sm_90+; grid.0 a multiple of it)
    pub fn launch_cluster(&self, k: Kernel, grid: (u32, u32, u32), block: u32, smem: u32, args: &[Arg], cluster: u32) -> Result<()> {
        self.launch_on(self.cur.get(), k, grid, block, smem, args, cluster)
    }

    /// send `launch` to the aux stream (true) or back to the main stream (false)
    pub fn set_aux(&self, on: bool) {
        self.cur.set(if on { self.aux } else { self.stream });
    }

    /// `launch` goes to the aux stream
    pub fn on_aux(&self) -> bool {
        self.cur.get() == self.aux
    }

    /// send `launch` to `s` (Some) or back to the main stream (None)
    pub fn set_bg(&self, s: Option<&BgStream>) {
        self.cur.set(s.map_or(self.stream, |s| s.0));
    }

    /// A new main + aux stream pair (aux at the highest priority, as `new` makes it): a server decode
    /// slot's own streams (`swap_streams`).
    pub fn new_streams(&self) -> Result<Streams> {
        self.bind();
        unsafe {
            let mut main = std::ptr::null_mut();
            check(cu::cuStreamCreate(&mut main, cu::CUstream_flags::CU_STREAM_NON_BLOCKING as u32), "cuStreamCreate")?;
            let (mut lo, mut hi) = (0, 0);
            check(cu::cuCtxGetStreamPriorityRange(&mut lo, &mut hi), "cuCtxGetStreamPriorityRange")?;
            let mut aux = std::ptr::null_mut();
            check(cu::cuStreamCreateWithPriority(&mut aux, cu::CUstream_flags::CU_STREAM_NON_BLOCKING as u32, hi), "cuStreamCreateWithPriority")?;
            Ok(Streams { main, aux })
        }
    }

    /// Exchange the main and aux streams with `s`: launches, copies, waits and cuBLAS go to the other pair
    /// from here on (the side stream stays).
    pub fn swap_streams(&mut self, s: &mut Streams) {
        std::mem::swap(&mut self.stream, &mut s.main);
        std::mem::swap(&mut self.aux, &mut s.aux);
        self.cur.set(self.stream);
        let h = self.blas.get();
        if !h.is_null() {
            unsafe { cb::cublasSetStream_v2(h, self.stream.cast()) };
        }
    }

    /// `launch` on the side stream
    pub fn launch_side(&self, k: Kernel, grid: (u32, u32, u32), block: u32, smem: u32, args: &[Arg]) -> Result<()> {
        self.launch_on(self.side, k, grid, block, smem, args, 1)
    }

    /// A stream of its own at the lowest priority (LUMA_LEND's expert upload beside decode)
    pub fn bg_stream(&self) -> Result<BgStream> {
        self.bind();
        unsafe {
            let (mut lo, mut hi) = (0, 0);
            check(cu::cuCtxGetStreamPriorityRange(&mut lo, &mut hi), "cuCtxGetStreamPriorityRange")?;
            let mut s = std::ptr::null_mut();
            check(cu::cuStreamCreateWithPriority(&mut s, cu::CUstream_flags::CU_STREAM_NON_BLOCKING as u32, lo), "cuStreamCreateWithPriority")?;
            Ok(BgStream(s))
        }
    }

    /// A stream of its own at the highest priority, not ordered with any other (LUMA_LOOKAHEAD2)
    pub fn hi_stream(&self) -> Result<BgStream> {
        self.bind();
        unsafe {
            let (mut lo, mut hi) = (0, 0);
            check(cu::cuCtxGetStreamPriorityRange(&mut lo, &mut hi), "cuCtxGetStreamPriorityRange")?;
            let mut s = std::ptr::null_mut();
            check(cu::cuStreamCreateWithPriority(&mut s, cu::CUstream_flags::CU_STREAM_NON_BLOCKING as u32, hi), "cuStreamCreateWithPriority")?;
            Ok(BgStream(s))
        }
    }

    /// make `s` wait for `e`
    pub fn wait_bg(&self, e: Event, s: &BgStream) -> Result<()> {
        unsafe { check(cu::cuStreamWaitEvent(s.0, e.0, 0), "cuStreamWaitEvent") }
    }

    /// async host -> device copy on `s` (`src` page-locked to overlap)
    /// [qwen4exp-spec4] `s` writes `value` to the u32 at `addr` once its prior work is done (with a memory fence
    /// before the write)
    pub fn write_value_bg(&self, s: &BgStream, addr: u64, value: u32) -> Result<()> {
        unsafe { check(cu::cuStreamWriteValue32_v2(s.0, addr, value, 0), "cuStreamWriteValue32") }
    }

    pub fn htod_bg<T: Copy>(&self, s: &BgStream, dst: u64, src: &[T]) -> Result<()> {
        self.bind();
        unsafe { check(cu::cuMemcpyHtoDAsync_v2(dst, src.as_ptr() as *const c_void, std::mem::size_of_val(src), s.0), "cuMemcpyHtoDAsync") }
    }

    /// async device -> host copy on `s` (`dst` page-locked to overlap)
    pub fn dtoh_bg<T: Copy>(&self, s: &BgStream, dst: &mut [T], src: u64) -> Result<()> {
        self.bind();
        unsafe { check(cu::cuMemcpyDtoHAsync_v2(dst.as_mut_ptr() as *mut c_void, src, std::mem::size_of_val(dst), s.0), "cuMemcpyDtoHAsync") }
    }

    /// `launch` on `s`
    pub fn launch_bg(&self, s: &BgStream, k: Kernel, grid: (u32, u32, u32), block: u32, smem: u32, args: &[Arg]) -> Result<()> {
        self.launch_on(s.0, k, grid, block, smem, args, 1)
    }

    /// `f`'s launches go to `s`
    pub fn on_bg<R>(&self, s: &BgStream, f: impl FnOnce() -> R) -> R {
        let was = self.cur.replace(s.0);
        let r = f();
        self.cur.set(was);
        r
    }

    /// record `e` on `s`
    pub fn record_bg(&self, e: Event, s: &BgStream) -> Result<()> {
        unsafe { check(cu::cuEventRecord(e.0, s.0), "cuEventRecord") }
    }

    /// wait for everything enqueued on `s`
    pub fn sync_bg(&self, s: &BgStream) -> Result<()> {
        self.bind();
        unsafe { check(cu::cuStreamSynchronize(s.0), "cuStreamSynchronize") }
    }

    /// whether the work before `e`'s last record is done (cuEventQuery, no wait)
    pub fn done(&self, e: Event) -> Result<bool> {
        self.bind();
        match unsafe { cu::cuEventQuery(e.0) } {
            cu::CUresult::CUDA_SUCCESS => Ok(true),
            cu::CUresult::CUDA_ERROR_NOT_READY => Ok(false),
            r => check(r, "cuEventQuery").map(|()| false),
        }
    }

    /// [qwen4exp] block the host until the work before `e`'s last record is done (cuEventSynchronize)
    pub fn event_sync(&self, e: Event) -> Result<()> {
        self.bind();
        unsafe { check(cu::cuEventSynchronize(e.0), "cuEventSynchronize") }
    }

    fn launch_on(&self, stream: cu::CUstream, k: Kernel, grid: (u32, u32, u32), block: u32, smem: u32, args: &[Arg], cluster: u32) -> Result<()> {
        let mut vals = [0u64; 32];
        let mut ptrs = [std::ptr::null_mut::<c_void>(); 32];
        for (i, a) in args.iter().enumerate() {
            vals[i] = match *a {
                Arg::P(p) => p,
                Arg::I(v) => v as u32 as u64,
                Arg::F(v) => v.to_bits() as u64,
                Arg::D(v) => v.to_bits(),
            };
        }
        for i in 0..args.len() {
            ptrs[i] = (&mut vals[i] as *mut u64).cast();
        }
        self.bind();
        // sm_90+: programmatic dependent launch. Every kernel begins with pdl_entry (luma.cu), which waits for
        // the stream's previous grids, so this launch may be scheduled before the previous kernel completes.
        let mut attrs: [cu::CUlaunchAttribute; 2] = unsafe { std::mem::zeroed() };
        attrs[0].id = cu::CUlaunchAttributeID::CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION;
        attrs[0].value.programmaticStreamSerializationAllowed = 1;
        attrs[1].id = cu::CUlaunchAttributeID::CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION;
        attrs[1].value.clusterDim = cu::CUlaunchAttributeValue_union__bindgen_ty_1 { x: cluster, y: 1, z: 1 };
        let cfg = cu::CUlaunchConfig {
            gridDimX: grid.0,
            gridDimY: grid.1,
            gridDimZ: grid.2,
            blockDimX: block,
            blockDimY: 1,
            blockDimZ: 1,
            sharedMemBytes: smem,
            hStream: stream,
            attrs: attrs.as_mut_ptr(),
            numAttrs: if self.arch < 90 { 0 } else if cluster > 1 { 2 } else { 1 },
        };
        unsafe { check(cu::cuLaunchKernelEx(&cfg, k.0, ptrs.as_mut_ptr(), std::ptr::null_mut()), "cuLaunchKernelEx") }
    }
}

/// Host memory registered with CUDA (page-locked, DMA-able). Allocated 2 MB-aligned with transparent huge pages:
/// on .102 the IOMMU halves DMA bandwidth from 4 KB-page memory (13 vs 24.7 GB/s measured).
pub struct HostBuf {
    ptr: *mut u8,
    pub bytes: usize,
    /// the whole anonymous mapping (ptr is its first 2 MiB boundary)
    map: *mut u8,
    map_len: usize,
}

unsafe impl Send for HostBuf {}
unsafe impl Sync for HostBuf {}

impl HostBuf {
    pub fn new(bytes: usize) -> Result<HostBuf> {
        let b = Self::reserve(bytes)?;
        b.pin()?; // on error dropped: unmapped
        Ok(b)
    }

    /// The mapping alone, nothing populated or pinned yet: `pin` (or `pin_in`) must finish before any DMA from it.
    pub fn reserve(bytes: usize) -> Result<HostBuf> {
        let align = 2 << 20;
        let size = bytes.div_ceil(align) * align;
        unsafe {
            // anonymous mmap, MADV_HUGEPAGE before the first touch, then (pin) MADV_POPULATE_WRITE: the faults may
            // compact memory for 2 MiB pages (THP defrag \"defer+madvise\"). alloc_zeroed wrote every 4 KiB page before the
            // madvise: 24 of the 100 GB arena got huge pages, ~50 GB this way (decode did not change between the two).
            // Over-mapped by one huge page so the buffer starts on a 2 MiB boundary.
            let map_len = size + align;
            let map = mmap(std::ptr::null_mut(), map_len, 1 | 2, 0x02 | 0x20 | 0x4000, -1, 0); // RW, PRIVATE|ANON|NORESERVE
            if map as usize == usize::MAX {
                bail!("host mmap of {size} bytes failed");
            }
            let ptr = (map as usize).next_multiple_of(align) as *mut u8;
            libc_madvise(ptr, size);
            Ok(HostBuf { ptr, bytes: size, map: map as *mut u8, map_len })
        }
    }

    /// Populate the pages (those not touched yet) and register them with CUDA, in the calling thread's current
    /// context. Other threads may write into the buffer meanwhile (their first touch faults a page in, which the
    /// populate then skips): no byte written is lost or zeroed.
    pub fn pin(&self) -> Result<()> {
        self.populate();
        self.register()
    }

    /// MADV_POPULATE_WRITE of the pages not touched yet, 256 MiB at a time: each call holds the mmap lock
    /// (read) throughout, which a thread making a mapping (a stack, a malloc arena) waits for, and readers queue
    /// behind it. One thread is enough: 16 took as long (3.1 s for 110 GB, the zeroing bound by memory bandwidth).
    fn populate(&self) {
        const MADV_POPULATE_WRITE: i32 = 23;
        const STEP: usize = 256 << 20;
        let (p, size) = (self.ptr as usize, self.bytes);
        for o in (0..size).step_by(STEP) {
            // pre-5.14 kernels: pages fault on first touch instead
            unsafe { madvise((p + o) as *mut c_void, STEP.min(size - o), MADV_POPULATE_WRITE) };
        }
    }

    /// cuMemHostRegister of the (populated) buffer in the calling thread's current context
    fn register(&self) -> Result<()> {
        let (ptr, size) = (self.ptr, self.bytes);
        unsafe {
            // PORTABLE | DEVICEMAP: usable from every context, and addressable by kernels (zero-copy). Pinning
            // ~100 GB right after populating it can fail (CUDA_ERROR_OPERATING_SYSTEM) while the kernel is short of memory
            // for the IOMMU page tables, which two GPUs need twice: retry while reclaim catches up.
            let mut tries = 1;
            loop {
                let r = cu::cuMemHostRegister_v2(ptr as *mut c_void, size, 1 | 2);
                if r == cu::CUresult::CUDA_SUCCESS {
                    return Ok(());
                }
                if tries == 5 {
                    check(r, "cuMemHostRegister")?;
                }
                eprintln!("warning: pinning {:.1} GB of host memory failed ({r:?}, try {tries} of 5); retrying in 2 s", size as f64 / 1e9);
                std::thread::sleep(std::time::Duration::from_secs(2));
                tries += 1;
            }
        }
    }

    /// `pin` on a thread of `s` (in this thread's current CUDA context), while this one fills the buffer.
    pub fn pin_in<'s>(&'s self, s: &'s std::thread::Scope<'s, '_>) -> std::thread::ScopedJoinHandle<'s, Result<()>> {
        let mut ctx = std::ptr::null_mut();
        unsafe { cu::cuCtxGetCurrent(&mut ctx) };
        let ctx = ctx as usize; // a raw pointer is not Send
        s.spawn(move || {
            unsafe { cu::cuCtxSetCurrent(ctx as cu::CUcontext) };
            self.pin()
        })
    }

    pub fn host_ptr(&self) -> *mut u8 {
        self.ptr
    }
    /// The device address of this memory in `gpu`'s context (zero-copy access from kernels).
    pub fn dev_ptr(&self, gpu: &Gpu) -> Result<u64> {
        gpu.bind();
        let mut d = 0;
        unsafe { check(cu::cuMemHostGetDevicePointer_v2(&mut d, self.ptr as *mut c_void, 0), "cuMemHostGetDevicePointer")? };
        Ok(d)
    }
    pub fn as_slice<T: Copy>(&self) -> &[T] {
        unsafe { std::slice::from_raw_parts(self.ptr as *const T, self.bytes / std::mem::size_of::<T>()) }
    }
    pub fn as_mut_slice<T: Copy>(&mut self) -> &mut [T] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr as *mut T, self.bytes / std::mem::size_of::<T>()) }
    }
}

impl Drop for HostBuf {
    fn drop(&mut self) {
        unsafe {
            cu::cuMemHostUnregister(self.ptr as *mut c_void);
            munmap(self.map as *mut c_void, self.map_len);
        }
    }
}

unsafe extern "C" {
    fn madvise(addr: *mut c_void, len: usize, advice: i32) -> i32;
    fn mmap(addr: *mut c_void, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut c_void;
    fn munmap(addr: *mut c_void, len: usize) -> i32;
}

unsafe fn libc_madvise(p: *mut u8, len: usize) {
    const MADV_HUGEPAGE: i32 = 14;
    unsafe { madvise(p as *mut c_void, len, MADV_HUGEPAGE) };
}
