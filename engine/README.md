# The `luma` crate

The engine and API server: model loaders, block decoders, CPU and CUDA kernels, expert placement, the DeepSeek V4.1
Flash and Qwen engines, the HTTP server and the dashboard. Rust + CUDA (cudarc driver API, one nvcc fatbin for the
architectures in `CUDA_ARCHS`). Luma began as a fork of [dsx](https://github.com/lxe/dsx).

```bash
cargo build --release --features cuda
cargo test --release
```

Build options, tests, the command-line tools and the release checks are in [development](../docs/development.md).
How the engine works is in [architecture](../docs/architecture.md), the weight formats in
[formats](../docs/formats.md), the HTTP API in [api](../docs/api.md) and every option and variable in
[settings](../docs/settings.md). The documentation index is [docs/README.md](../docs/README.md).

## Source layout

Paths relative to `src/`.

| File | |
|---|---|
| `lib.rs` | crate root; `VERSION`, `COMMIT`, `BUILD` |
| `bin/server.rs` | `luma-server`: options, model family detection, engine start-up, signals |
| `main.rs` | `luma`: the command-line tools |
| `bin/cpubench.rs` | `cpubench`: CPU expert kernel benchmark |
| `gguf.rs`, `safetensors.rs` | mmap readers (GGUF splits, HF shards) |
| `formats.rs`, `numerics.rs`, `iq_tables.rs` | block decoders (Q8_0, Q2_0, Q2_K, PTQ1_0, Q3_K, Q5_K, Q6_K, IQ1_S, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ4_NL, MXFP4, FP8 32x32, FP4), FP8/FP4 fake quant, RoPE + YaRN |
| `q6.rs` | the 6-bit dense planes |
| `t16.rs` | T16 and EXL3 mul1 blobs, decoders and repacking |
| `model.rs` | config, weight handles (`Mat`), the CPU reference forward |
| `dspark.rs` | DSpark draft stack (reference) |
| `attn.rs` | prefill attention on tensor cores (launch helpers) |
| `cpu/` | AVX2 + AVX-VNNI and AVX-512 expert kernels (`qdot.rs` ggml types, `t16k.rs` T16, `m1k.rs` EXL3), pinned thread pool (`pool.rs`), per-layer CPU MoE (`moe.rs`) |
| `gpu.rs` | CUDA boundary: contexts, buffers, hugepage host memory, launches, cuBLAS, stream flag ops |
| `kernels/` | `luma.cu` (dense path, attention, compressor, indexer, router, prefill helpers), `moe.cuh`, `expert_fast.cuh` (repacked VRAM experts, int8 mma, T tokens), `t16.cuh` (T16 and EXL3), `topk.cuh`, `iq4.cuh`, `iq_tables.cuh`; the Qwen kernels `qwen.cuh` (decode), `qwen_attn.cuh` (full attention, QSA indexer), `qwen_gdn.cuh` (gated delta net), `qwen_prefill.cuh`, `qwen_moe_i8.cuh` (prefill experts, int8 tensor cores), `qwen_m1g.cuh` (prefill EXL3 experts), `qwen_mtp.cuh`, `qwen_dflash2.cuh`, `qwen_spec.cuh` (token picks) |
| `gpumodel.rs` | DeepSeek GPU decode: dense half on GPU0, experts on GPU0 / GPU1 / CPU, sync-free per-layer handoff |
| `gpumodel/prefill.rs` | DeepSeek prefill: encoder for every token, decoder dependency cone, grouped expert GEMMs, hybrid CPU share |
| `gpumodel/dspark.rs` | DSpark on the GPU: guesses for several-token passes |
| `gpumodel/engram_io.rs` | decode's Engram row reads on one io_uring thread |
| `gpumodel/vision.rs` | DeepSeek V4.1 Flash's vision tower on GPU0 |
| `experts.rs` | VRAM expert stores (residency table), the hugepage RAM arena, file-tier read-ahead |
| `fcache.rs` | the optional file-tier expert cache (`LUMA_FCACHE_GB`) |
| `handoff.rs` | mapped-memory exchange, CPU expert worker thread, lookahead |
| `topk.rs` | GPU radix top-k / candidate blocks for the sparse indexer |
| `vision.rs` | DeepSeek V4.1 Flash's image input: preprocessing into patches and the token grid |
| `qwen/mod.rs` | `qwen4exp` (Qwen3.8-Flash-Next, Qwen4-35B-A3B): config, PLE hash and gather |
| `qwen/gpu.rs` | Qwen GPU decode: dense weights, CUDA graph per token, ablation |
| `qwen/hybrid.rs` | Qwen routed experts split between the VRAM store and the CPU worker, lookahead prefetch |
| `qwen/tier.rs` | the adaptive VRAM expert tier |
| `qwen/elastic.rs` | elastic attention caches (`--kv-floor`) |
| `qwen/prefill.rs` | Qwen batched prefill and its buffer plans |
| `qwen/spec.rs` | speculative decoding: rounds, window rule, prompt lookup |
| `qwen_mtp.rs` | the MTP draft layer (Strata's format, or the GGUF's own) |
| `qwen/dflash2.rs` | the DFlash2 block drafter for Qwen4-35B-A3B |
| `qwen/image.rs` | Qwen image input: image rows and their rotary positions |
| `qwen/serve.rs` | the Qwen serving engine: prefix cache, snapshots, parking |
| `server/mod.rs` | HTTP API and routes |
| `server/engine.rs` | the engine abstraction and its thread |
| `server/real.rs`, `server/prefix.rs` | DeepSeek engine and conversation cache, and its resume choice |
| `server/kvdisk.rs` | DeepSeek's conversation cache on disk (`.kvc`) |
| `server/qwen_kvdisk.rs` | the Qwen conversation cache on disk (`.qkc`) |
| `server/compat.rs` | llama.cpp-compatible endpoints |
| `server/metrics.rs`, `server/dashboard/`, `server/playground.html` | dashboard, metrics and playground |
| `server/sample.rs` | CPU token sampling |
| `server/mock.rs` | deterministic mock engine for tests and client bring-up |
| `server/qwen/` | the Qwen family's tokenizer (`tokenizer.rs`), chat template (`template.rs`, `pyjson.rs`), request conversion (`request.rs`), output parser (`parser.rs`), chat completions (`chat.rs`), Messages (`messages.rs`) and image encoder (`vision.rs`) |

Tests are in `tests/` (fixtures in `tests/data/`); see [development](../docs/development.md#tests).
