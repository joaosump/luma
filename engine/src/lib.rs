//! Luma: frontier mixture-of-experts models on one GPU, with tiered expert offloading (GPU memory, a pinned RAM arena
//! computed by CPU kernels, NVMe). Serves DeepSeek V4.1 Flash and Qwen3.8-Flash-Next.

/// The crate version.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
/// The commit the binary was built from (build.rs: `git rev-parse`, or the `LUMA_COMMIT` variable), else "unknown".
pub const COMMIT: &str = env!("LUMA_COMMIT");
/// `VERSION (COMMIT)`, as `--version`, the startup log, `/props` and the dashboard show it.
pub const BUILD: &str = concat!(env!("CARGO_PKG_VERSION"), " (", env!("LUMA_COMMIT"), ")");

#[cfg(feature = "cuda")]
pub mod attn;
pub mod cpu;
#[cfg(feature = "cuda")]
pub mod gpu;
pub mod dspark;
pub mod engram_scales;
#[cfg(feature = "cuda")]
pub mod experts;
// LUMA_FCACHE_GB: the adaptive cache of hot file-tier experts
#[cfg(feature = "cuda")]
pub mod fcache;
pub mod formats;
pub mod gguf;
pub mod iq_tables;
#[cfg(feature = "cuda")]
pub mod handoff;
#[cfg(feature = "cuda")]
pub mod gpumodel;
pub mod model;
pub mod numerics;
pub mod q6;
pub mod qwen;
#[cfg(feature = "cuda")]
pub mod qwen_mtp;
pub mod safetensors;
pub mod t16;
pub mod server;
#[cfg(feature = "cuda")]
pub mod topk;
pub mod vision;
