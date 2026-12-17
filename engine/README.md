# Luma engine reference

Internals of the `luma` crate: weight formats, kernels, expert placement, the server and its tuning variables. Rust +
CUDA (cudarc driver API, one nvcc fatbin for the architectures in `CUDA_ARCHS`). For installation and usage see the
[project README](../README.md). Luma began as a fork of [dsx](https://github.com/lxe/dsx).

## Build and test

```bash
cargo build --release --features cuda          # CUDA_ARCHS=86 or 86,120 (default 86,120); NVCC=/path/to/nvcc
cargo test --release                            # CPU tests (formats, numerics, CPU expert kernels, server)
cargo test --release --features cuda            # + GPU kernel tests (gemv vs CPU decoders, top-k, lent tail, T16)
cargo test --release --features cuda --test handshake -- --ignored   # an #[ignore]d one: benchmarks, model-data tests
```

`.cargo/config.toml` builds with `-C target-cpu=native`: the binaries target the build host's CPU (LLVM may use any
instruction it has, AVX-512 included, outside the runtime-dispatched kernels) and can fail with SIGILL on an older
one. For a portable binary override it, e.g. `RUSTFLAGS="-C target-cpu=x86-64-v3" cargo build --release --features
cuda` (`RUSTFLAGS` replaces the config's flags). `CUDA_ARCHS` (`build.rs`) lists the compute capabilities compiled,
as SASS only (no PTX): the default `86,120` runs on 8.6-8.9 and 12.x GPUs; add others to the list (e.g.
`CUDA_ARCHS=86,90,120` for an H100).

The build produces `luma-server` (the API server), `luma` (command-line tools) and `cpubench` (CPU kernel benchmarks:
`cpubench t16`, `LUMA_BENCH_CPUS`). `luma-server --version` and
`luma --version` print the build (`1.0.0 (abc1234)`: `luma::VERSION` and the short git hash `luma::COMMIT`, "unknown"
outside a git checkout); the server's first startup log line names it. `luma-server --help` groups its options under
Model, Server, Sampling defaults, DeepSeek V4.1 Flash, Qwen3.8-Flash-Next, Images (Qwen3.8-Flash-Next) and Testing.

Tests that need real model data skip unless their variable names it (they print `<VARIABLE> not set: skipped` and
count as passed):

| Test | Variables / fixtures | Checks |
|---|---|---|
| `formats::tests::unsloth_iq3_q2_reference_bit_exact` | fixtures `tests/data/ud-iq2xxs-q2k.*`, `ud-iq2xxs-iq3xxs.*` (provenance: `ud-iq2xxs-reference.json`) | UD-IQ2_XXS blocks against gguf-py's float32 dequantization, byte for byte |
| `formats::tests::unsloth_q6k_q5k_iq4nl_reference_bit_exact`, `q6::tests::q6k_planes_bit_exact` | fixtures `tests/data/ud-q6k.*`, `ud-q5k.*`, `ud-iq4nl.*` (provenance: `ud-iq1m-reference.json`), `gsq-iq1m.*`, `ud-iq4xs.*`, `ud-iq4nl-down.*` | UD-IQ1_M, GSQ IQ1_M and Qwen3.8 UD-IQ3_XXS blocks against gguf-py |
| `tests/t16_real.rs` | `LUMA_T16_DATA`, `LUMA_T16_EXPECT` | real T16 blocks against dsx's own results |
| `tests/t16_gguf.rs` | `LUMA_T16_GGUF` | a T16 GGUF through the loader |
| `tests/gpu_t16.rs` | | T16 GPU decode and prefill; `t16_decode_speed` (with `T16_SPEED_M1=1` for EXL3), `t16_mixed_layer_decode`, `mxfp4_prefill_dequant` |
| `tests/exl3_real.rs`, `tests/gpu_exl3.rs` | `LUMA_EXL3_DATA` (written by `quant/exl3_oracle.py`) | real EXL3 matrices against exllamav3's own `reconstruct`, bit for bit |
| `tests/gpu_lend.rs` | | the lent tail, including mixed T16 / EXL3 layers (layers 3 / 4) |
| `tests/qwen_strata.rs` | fixture `tests/data/qwen38-strata-reference.json.gz` (written by `tests/qwen_strata_reference.py`) | Qwen3.8 tokenizer (584 strings), rendered prompts (22 request shapes, text and ids) and output parser (123 delta streams) against Strata's code |
| `tests/qwen_server.rs`, `tests/server.rs` | | the HTTP API with mock engines (an engine panic included) |
| `tests/qwen_prompt_prefix.rs` (`#[ignore]`) | `QWEN_GGUF`, `QWEN_PREFIX_REQS` | consecutive agent turns' prompts share their tokens up to the prefix cache's boundary |
| `tests/gpu_qwen_*.rs` | `QWEN_DATA` (the model, Strata's layout), `QWEN_SHARED` (expert profile, draft vocabulary), `QWEN_FIXTURES` (reference dumps and prompts): `tests/qwen_paths/mod.rs`; `LUMA_QWEN_GGUF` for the expert-type tests | Qwen3.8 kernels against reference dumps (skipped without them); `#[ignore]`d: prefill, MTP, speculative decoding, timings, the prefix cache's mid snapshots (`gpu_qwen_midsnap`: a resumed prefill against a cold one, byte for byte) |

The `.blocks` fixtures are raw blocks of the named tensors, the `.f32` ones gguf-py's dequantization of them; the two
provenance JSONs record their tensors, shards, block offsets and SHA-256s (no test reads them). The `cpu::qdot` SIMD
tests skip (with a printed line) on a CPU without AVX-VNNI or without the AVX-512 IQ set. CPU and GPU kernel tests
compare the quantized-activation integer sums with the scalar reference. `cpubench t16` benchmarks the CPU T16 / EXL3
kernels.

## Source layout

| file | |
|---|---|
| `lib.rs` | crate root; `VERSION`, `COMMIT`, `BUILD` |
| `gguf.rs`, `safetensors.rs` | mmap readers (GGUF splits, HF shards) |
| `formats.rs`, `numerics.rs`, `iq_tables.rs` | block decoders (Q8_0, Q2_0, Q2_K, PTQ1_0, Q3_K, Q5_K, Q6_K, IQ1_S, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ4_NL, MXFP4, FP8 32x32, FP4), FP8/FP4 fake quant, RoPE + YaRN |
| `q6.rs` | the 6-bit dense planes |
| `t16.rs` | T16 and EXL3 mul1 blobs, decoders and repacking |
| `model.rs` | config, weight handles (`Mat`), the CPU reference forward |
| `dspark.rs` | DSpark draft stack (reference) |
| `attn.rs` | attention helpers |
| `cpu/` | AVX2 + AVX-VNNI and AVX-512 expert kernels (`t16k.rs`, `m1k.rs`, ...), pinned thread pool (`pool.rs`), per-layer CPU MoE (`moe.rs`) |
| `gpu.rs` | CUDA boundary: contexts, buffers, hugepage host memory, launches, cuBLAS, stream flag ops |
| `kernels/` | `luma.cu` (dense path, attention, compressor, indexer, router, prefill helpers), `moe.cuh`, `expert_fast.cuh` (repacked VRAM experts, int8 mma, T tokens), `t16.cuh`, `topk.cuh` |
| `gpumodel.rs` | GPU decode: dense half on GPU0, experts on GPU0 / GPU1 / CPU, sync-free per-layer handoff |
| `gpumodel/prefill.rs` | prefill: encoder for every token, decoder dependency cone, grouped expert GEMMs, hybrid CPU share |
| `experts.rs` | VRAM expert stores (residency table), the hugepage RAM arena, file-tier read-ahead |
| `fcache.rs` | the optional file-tier expert cache (`LUMA_FCACHE_GB`) |
| `handoff.rs` | mapped-memory exchange, CPU expert worker thread, lookahead |
| `topk.rs` | GPU radix top-k / candidate blocks for the sparse indexer |
| `vision.rs` | DeepSeek V4.1 Flash's vision tower |
| `qwen/`, `qwen_mtp.rs` | Qwen3.8-Flash-Next: GPU model, prefill, hybrid experts, adaptive tier, speculative decoding, MTP drafter, images, serving engine (`serve.rs`) |
| `server/` | HTTP API (`mod.rs`), engine thread (`engine.rs`), DeepSeek engine and conversation cache (`real.rs`, `prefix.rs`), disk tier (`kvdisk.rs`), llama.cpp-compatible endpoints (`compat.rs`), dashboard and metrics (`metrics.rs`, `dashboard/`), sampling (`sample.rs`), mock engine; `server/qwen/` the Qwen3.8 family: tokenizer, chat template, request conversion, output parser, chat route |

## Weight formats (DeepSeek V4.1 Flash)

### ggml routed experts

Routed experts support ggml Q2_0, PTQ1_0, Q2_K, Q3_K, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS and MXFP4
(Q8_0, IQ4_NL and IQ4_XS too, the kernels Qwen's experts brought), including mixed gate/up/down formats. IQ3_XXS and
Q2_K retain their GGUF bytes on the CPU, use AVX-512 VNNI integer dot products where available, and are repacked for
int8-MMA GPU decode on both sm_86 and sm_120. Prefill accepts raw or repacked blocks. The CPU pool's down units start
without waiting for all of gate / up: each takes the experts in index order, an expert once all blocks of its h are
quantized (`LUMA_POOL_DEP`, default on, 0 keeps the barrier between the two phases), the same sums in the same order.

### Dense types

The dense half loads Q8_0, Q6_K, Q5_K, BF16 and F32. Q8_0 is requantized to 6-bit planes by default
(`LUMA_DENSE_Q6=0` keeps Q8 as shipped): ~1.5 GB of VRAM back for ~145 more resident experts and fewer bytes per
GEMV (measured: decode +4-14%, held-out KL 0.4595 -> 0.4664). Q6_K is regrouped into the 6-bit planes as is
(`q6::from_q6k`, the same values, whatever `LUMA_DENSE_Q6`), Q5_K runs its own GEMV (`gemv_q5_k`) and prefill
dequantization, BF16 and F32 use the existing kernels. `LUMA_DENSE_EXL3=DIR` takes attention, shared expert and head
from turboderp's EXL3 checkpoint in DIR (its 6-bit dense half) instead of the GGUF's; `LUMA_DENSE_EXL3_BLOCKS`
(default 1280) is the blocks per launch its GEMVs aim for, which sets their k-splits (so the order of the partial sums).
The decode GEMV (`m1f_gemv_12`) starts each warp's first weight tiles before its Hadamard prologue and keeps the next
two tiles loading while two compute (bit-identical to the unpipelined `m1f_gemv_12_old`, `LUMA_OLD_M1F=1`).

### Engram

`--engram` is required: the model's Engram layers have no rows without it, and the engine refuses to load. It takes the
checkpoint dir (FP8 rows) or a GGUF Engram table file, e.g. Unsloth's
`engram/DeepSeek-V4.1-Flash-1017-engram-IQ4_NL.gguf_file` (`per_layer_token_embd`, the engram layers' rows concatenated
in layer order), decoded with ggml's dequantize; `--engram MODEL.gguf` reads a table embedded in the model GGUF (in
whichever split file holds it), which is not needed when `--engram` points at the FP8 tables. An F16 Engram projection
is stored on the GPU as FP8 in the checkpoint's layout when that conversion is exact (the F16 came from that FP8): half
the VRAM (~315 MB per projection), the same values; `LUMA_ENGRAM_FP8=0` keeps F16.

Decode reads each step's rows through one io_uring thread (`gpumodel/engram_io.rs`). The first Engram layer's reads
are submitted alone and that layer is published before the later layer's reads go out (`LUMA_ENGRAM_SPLIT`, default
on, 0 one submit for all), and when the step's token is the one the previous step speculated, the first layer is
decoded from the speculative reads instead of being read again (`LUMA_ENGRAM_SPECUSE`, default on, 0 reads it). The
same bytes either way: only when the reads are issued changes.

### T16 routed experts

T16 is dsx's trellis format: GGUF types 1010-1012 = 1.5 / 2 / 2.5 bits, e.g. `lxe/DeepSeek-V4.1-Flash-1017-dsx-t16`
(1.5 / 1.5 / 2 bits gate / up / down in layers 0-19, 2 / 2 / 2.5 in 20-39). Each expert matrix is one blob
`trellis | suh | svh` (`t16.rs`, decoder ported from dsx; `y = svh * had128(had128(x * suh) @ W_inner)`, output gains
already in svh), so expert sizes differ per layer; the arena, the GPU store and prefill's staging take each matrix
whole.

- CPU: `cpu/t16k.rs` (AVX-VNNI / AVX-512 VNNI ymm kernels ported from dsx, plus a zmm kernel that is the default with
  AVX-512 BW; `LUMA_T16_ISA=scalar|vnni|vnni512|zmm` picks T16's kernel, `scalar` EXL3's too), `CpuMoe::forward_t16`
  (dsx's schedule; `LUMA_T16_TAIL`, `LUMA_T16_PIPE`). `forward_t16` takes each pool worker's own units first
  (`owner_gu` / `owner_dn`, the ones the lookahead prefetched into that core's L2 / its CCD's L3; the prefetch cuts T16
  experts into those units), bit-identical to any other order. `LUMA_T16_PROF=1`: `luma gen` prints `forward_t16`'s
  per-phase worker times.
- GPU: `kernels/t16.cuh` (`t16d_*` decode GEMVs on the repacked store, ported from dsx; `dequant_t16_f16` + `t16_pre`
  / `t16_post` around prefill's f16 GEMM, in both prefill modes). The Hadamards run a warp per 128 values, gate and
  up's `t16_post` and the swiglu are one launch (`t16_post_gu`) and the dequant is specialized per bit width, all
  bit-identical.

### EXL3 mul1 routed experts

turboderp's exllamav3 quants, GGUF types 1020-1023 = K 1.5 / 2 / 2.5 / 3 (GPU store 3020-3023; spec and converter in
[quant/README.md](../quant/README.md)). They are T16's blob and layouts with exllamav3's tensor-core tile order and
mul1 codebook (`t16::mul1`, `t16::m1_pos`), so every T16 path (arena, lookahead units, GPU store and lent tail,
`repack_t16`, `t16d_prep` / `t16d_post_*`, prefill's `t16_pre` / `t16_post`) carries them; only the decoders differ:

- CPU `cpu/m1k.rs` (AVX-512 VBMI + VNNI: per tile four vpermb, then per weight-lane vpmultishiftqb, vpmulld 0x83DCD12D
  and one vpdpbusd per token; from 4 tokens per two weight-lanes one vpdpwssd per token on packed byte sums; scalar
  fallback with the same bits).
- GPU `m1d_gemv_*` (decode) and `dequant_m1_f16` (prefill, exllamav3's fp16 values).

Decode uses the exact affine value (887 (B - 510) - 238) / 2^17 of the byte sum B with exact integer sums (exllamav3
rounds it to fp16, |difference| <= 2^-10). Tests: `t16::tests::m1_*` / `from_exl3_states_match_exllamav3_unpack`,
`cpu::m1k::tests`, the `t16_*` CpuMoe tests' EXL3 cases, `tests/exl3_real.rs`, `tests/gpu_exl3.rs`.

### Mixes

T16 and EXL3 types mix per role (e.g. T16 gate / up with an EXL3 down; one (gate / up, down) type pair per layer on the
GPU), on the CPU, in the GPU store and lent tail and in prefill.

Mixed builds (made by a `mix_experts.py` script outside this repository; `quant/splice_exl3m1.py --layers` writes its EXL3 sources): a layer may hold T16 and codebook experts, and an expert's gate/up and down may
be one of each. The CPU runs any mix in one call (`CpuMoe::forward_t16`), prefill per role; the GPU store holds T16 and
codebook experts of one layer side by side (two residency tables, the two paths' sums added), and role-mixed experts
stay off the GPU (`experts::place`). MXFP4 counts as a codebook type here: hot-tier mixes (the most-picked experts as
DeepSeek's original FP4, range-fetched from Unsloth's UD-Q4_K_XL, the rest T16) run on the same paths. Tests:
`mixed_call_matches_parts` (CPU), `gpu_t16` `t16_mixed_layer_decode` and `mxfp4_prefill_dequant`.

## Expert placement and tiers

### Ranking and placement

`--rank FILE` (an `expert-rank.json`: `[[layer, expert, picks], ...]`, hottest first) orders the experts; GPU0's store
(`--gpu0-gb`), GPU1's (`--gpu1-gb`) and the pinned hugepage arena (`--arena-gb`) are filled in rank order. A negative
GB value means all free memory except that many GB. `LUMA_GPU0_EXPERTS=N` keeps at most the first N placed GPU0
experts (A/B runs at a fixed placement). The load log's `experts resident` line ends with a placement fnv (GPU0's
(layer, expert) set), so A/B runs can check they compared one placement.

`LUMA_ROUTE_COUNTS=FILE` counts every decode pick per (layer, expert) and rewrites FILE every 512 tokens in the
`expert-rank.json` format, for building a ranking from live traffic. An existing FILE is continued, so its counts add
up over runs; the picks since the last 512-token boundary are not written, and each write replaces the file whole
(a temporary file renamed over it). `LUMA_RANK_COUNTS=A.json:B.json:...` (with `--rank`) orders the experts by such
files' counts summed (unreadable files skipped; ties keep `--rank`'s order), so
the placement follows measured usage; the load log's `expert order` line gives the picks counted. A different placement
can change outputs at rounding level (an expert's GPU and CPU kernels differ). `LUMA_ROUTE_TRACE=PREFIX` appends every
decode handoff to `PREFIX.dec` (`[u64 unix ns][u8 layer][u8 tokens][tokens * top_k u16 picks]`) and every prefill
pass's tokens per expert to `PREFIX.pre` (`[u64 unix ns][u8 layer][u16 tokens][n_experts u16 counts]`).

### Arena loading

The arena is loaded with O_DIRECT by default, which handles every GGUF shard without duplicating the arena's bytes in
the page cache; `LUMA_ARENA_MMAP=1` restores mmap loading. `LUMA_ARENA_HASH=1` prints the whole arena's SHA-256 after
loading (outside the reported load time) to compare the two loaders. Before the arena is allocated the model files'
pages are dropped (the GGUF / HF shards and Engram tables, the `LUMA_DENSE_EXL3` checkpoint; the vision checkpoint
once copied out): MADV_DONTNEED on the read-only mappings, then POSIX_FADV_DONTNEED; later reads fault them back in
from the files. The load log's `drop cache` lines give the page cache, MemAvailable and RssFile before and after;
`LUMA_DROP_CACHE=0` keeps the pages. `LUMA_DROP_CACHE_DIRS=DIR[:DIR...]` also drops the pages of every file under those
directories (POSIX_FADV_DONTNEED, no root needed): another model's files, cached while it ran, otherwise fill the RAM
the arena needs, and reclaiming them while it is populated costs time and most of its huge pages (measured after a
Qwen run: 7-44 of 110 GB on huge pages, the arena in 36-37 s instead of 25).

The load overlaps its steps: the `LUMA_DENSE_EXL3` checkpoint is read ahead (on the read-ahead helpers below) from
before the CUDA set-up; GPU0's expert store is read by O_DIRECT in 512 MiB pinned batches (`LUMA_DIRECT_THREADS`
readers, default 16, as the arena's), each batch's copies and repacks queued while the next is read; the page cache
drops run during that upload; the arena's memory is populated and pinned on a helper thread while its reads fill it.
The bytes loaded are the same (`LUMA_ARENA_HASH=1` also prints GPU0's store SHA-256). `LUMA_LOAD_SERIAL=1` restores
the serial order (store copied from the mapping one matrix at a time, arena pinned before its reads). Deepseekablated,
2026-11-17: the arena done 30-31 s after start before, 21 s after (store 6.6 -> 2.0 s, arena 20.7 -> 17.0 s).

### File tier and read-ahead

Experts in neither the GPU stores nor the arena are read from the GGUF mapping through the page cache, at about twice
an arena expert's cost per decode call. Read-ahead helper threads (`LUMA_COLD_THREADS`, default 3, 0 = none; on
`LUMA_COLD_CPUS`) bring the picked and predicted file-tier experts in; `LUMA_COLD_CHUNK_KB=N` (default 0 = whole
ranges) splits each range into N KiB pieces so several helpers submit one matrix. The cold predictor
(`LUMA_COLD_PRED`, default on with the lookahead) starts read-ahead for the next layer's predicted file-tier experts,
the first `LUMA_COLD_PRED_K` (default 6, at most `LUMA_LOOKAHEAD_K`) of each prediction. T16 file-tier experts keep
their suh / svh tails resident in RAM (`LUMA_COLD_TAILS`, default on), and `forward_t16` runs the experts read from the
mapping after the others (`LUMA_COLD_LAST`, default on).

`LUMA_FCACHE_GB=N` (default 0 = off) adds an adaptive cache of the conversation's hot file-tier experts in N GB of
hugepage memory (taken beside the arena: lower `--arena-gb` by as much). Every `LUMA_FCACHE_EVERY` (default 128)
decode tokens a helper on the aux CPUs makes it hold the most-picked file-tier experts (counts halved at each re-pick);
the worker reads a cached expert as it reads an arena expert, so outputs are unchanged. `LUMA_FCACHE_LOG=1` logs each
re-pick.

### Lookahead

After each layer the GPU publishes the next layer's predicted experts (that layer's router applied to this layer's FFN
input) and the CPU worker prefetches its predicted experts into L2 / L3 until the real route arrives
(`LUMA_LOOKAHEAD`, default on, 0 off; `LUMA_LOOKAHEAD_K` ids per layer, default 8, at most 32). It only changes what
is prefetched, never a pick or an output. The router's and the lookahead's top-k run one thread per expert
(`router_publish_par`, `router_topk_par`; `LUMA_ROUTER_PAR=0` keeps the one-warp kernels): the same picks and weights
bit for bit. Options:

- `LUMA_LOOKAHEAD_P=FILE` (one slot): a low-rank correction of the prediction fitted offline on decode captures
  (`LUMA_XCAP`): logits += U_l (V_l x). File (little-endian): `b"DSLP"`, u32 version 1, u32 layers, u32 experts, u32
  dim, u32 rank r, then for each layer below the last V_l [r][dim] f32 and U_l [experts][r] f32; r a multiple of 8.
- `LUMA_LOOKAHEAD2=1|2` (default 0; one slot): a second, later prediction from the next layer's attention input,
  where the next layer has no Engram. 1 counts its hits (diagnostic); 2 also switches the prefetch to it when it
  arrives.
- `LUMA_L0_PRED=1`: layer 0's experts predicted from the next token's embedding and prefetched during its attention.

### Lent and adaptive tail

Opt-in (`LUMA_LEND=1`; off by default, and then bit-identical; needs one slot, GPU0's fast store alone, an arena and
prefill buffers). Between prompts the prefill buffers' VRAM (4.3 GB at 512K context / 16K chunk) holds more routed
experts for decode: GPU0's store gets a tail of ~506 experts, uploaded from the pinned arena on a low-priority stream
while decode runs and switched on at a fixed decode step (`LUMA_LEND_ON`, default 16), so the same tokens give the
same outputs. The buffers and the tail are carved from one slab (`Gpu::with_carve`; `LUMA_LEND_SLAB=0` frees and
allocates the buffers per prompt instead), so a prompt takes the VRAM back in ~0.1 ms; the upload's enqueues are fed
`LUMA_LEND_FEED` (256) per step behind the step; `LUMA_LEND_MARGIN_MB` (64) of the slab stays free.

- `LUMA_LEND_ADAPT=1` picks each turn's tail from the conversation's recent routing: every decode pick (counted by the
  CPU worker) and every prefill pass's tokens per expert (`LUMA_LEND_PREFILL=0`: decode picks only), by each expert's
  share of its layer's recent picks, halved at every pick.
- `LUMA_LEND_RESELECT=N` (default 0 = never) re-picks it after N decode steps with it on (long generations).
- `LUMA_LEND_EXTRA_MB=N` grows the slab by N MB taken from the base store (measured: no gain at 2,048 / 4,096).
- `LUMA_LEND_SWAP=1` (experimental): a re-pick uploads only the experts that change, with the tail kept on; they are
  switched in at `LUMA_LEND_ON`'s step after the re-pick (the upload waited for if not done), as after a short prompt,
  so the outputs do not depend on how fast the upload went.
- `LUMA_LEND_KEEP=N` (default 0 = off, at most the prefill chunk): a prompt of at most N new tokens (no image) keeps
  the tail on, taking its prefill buffers from the end of the tail's region only.

Measured on one RTX 3090 with the dsx-t16 model (decode tok/s; KL / top-1 on the decode path):

| | off | `LUMA_LEND=1` | `+ LUMA_LEND_ADAPT=1 LUMA_LEND_RESELECT=256` |
|---|---:|---:|---:|
| agentic text (16 x 1,024 tokens) | 35.0 | 36.6 | 41.7 |
| evaluation set (8 x 1,024) | 30.0, KL 0.1918 / 81.71% | 31.8, 0.1923 / 81.23% | 38.9, 0.1879 / 81.68% |
| 512 tokens after a 70K prompt | 30.2 | | 40.2 |

A ranking blended from agent-session route counts (`LUMA_ROUTE_COUNTS`) and the calibration ranking, plus the
adaptive tail, measured a further 2-5% on agent traffic.

### Expert deferral

Opt-in (`LUMA_DEFER=R` or `luma-server --defer-rank R`; off by default, and then bit-identical): in one-token decode
passes the CPU's experts the router ranked R or lower (0 = best of 6) run after the layer's immediate ones and enter
the residual one layer later with their own layer's output weights (`combine_defer`), so GPU0 does not wait for them;
the last layer waits for everything; verify passes and prefill stay immediate. After dsx's `DSX_DEFER`
(KTransformers, SOSP '25). Changes outputs. Measured on one RTX 3090 with the dsx-t16 model (KL / top-1 / perplexity
on the decode path; decode tok/s):

| R | KL / top-1 / ppl | agentic decode | 3K-prompt decode |
|---|---|---:|---:|
| off | 0.1889 / 81.43% / 9.59 | 32.4 | 40.5 |
| 3 | 0.2221 / 79.74% / 9.61 | 37.9 | 46.8 |
| 2 | 0.2588 / 78.18% / 9.78 | 37.8 | 48.7 |

### GPU lane

Opt-in (`LUMA_LANE=1`; off by default, and then the old path; one-token decode, one slot, an arena; not with
`LUMA_DEFER`): beside the CPU's forward, GPU0 computes the gate / up of the last few 256-blocks of h of the CPU's last
expert (its lowest-ranked pick, if it is an EXL3 expert in the arena), reading the weights from the pinned arena over
PCIe with the CPU kernel's arithmetic (`t16.cuh` `lane_*`: the same input Hadamard and int8 rounding, the same
tile order and int32 sums, round-to-nearest float ops in the CPU's order). The CPU worker publishes the plan once it
has the route; the CPU skips those blocks' gate / up, finishes them from GPU0's raw outputs (output Hadamard, svh,
SwiGLU, bf16, the down's input) and does that expert's down in a second pass after the other experts', each unit
still adding the experts in their order: the same outputs bit for bit. `LUMA_LANE_CHECK=1` computes the blocks on both
sides, uses the CPU's and prints how many of GPU0's raw outputs differ.

GPU0 reads at PCIe speed (~27 GB/s on the 3090's Gen4 link, ~31 us a block) and its reads take DRAM bandwidth from the
CPU (88 GB/s together against 79 for the CPU alone), so the lane stays small: `LUMA_LANE_BLOCKS` (default
`0,0,2,4,7,9`) gives the blocks by the call's CPU expert count, the last entry for larger counts.

### Route bias

`LUMA_ROUTE_BIAS=X` adds a selection bonus X to GPU-resident experts in the router's top-k, steering picks toward VRAM. It changes the
model's routing (logged at load); off by default.

## Prefill

Prompts are prefilled in chunks (`--chunk`, default 4096): the encoder for every token, the decoder's dependency cone,
grouped expert GEMMs, in passes of `LUMA_PREFILL_SUB` rows (default 2048, at most the chunk; the buffers are sized by
it; a multiple of 4 with int8 prefill on). The dense projections run on int8 rows by default (`LUMA_PREFILL_I8=0` off;
measured: a 64K prompt 44.5 -> 38 s, held-out KL unchanged); `LUMA_PREFILL_I8_SKIP=qb,ob,eng` keeps those of q_b, o_b
and the Engram projection (any of them) in f16, which changes outputs.

- Streamed experts are copied into a ring of up to 16 staging slots (the two staging buffers and the attention output
  buffer, dead while the experts run; no extra VRAM; `LUMA_PREFILL_STAGES`, 2..16, default 16), so the copies run ahead
  through few-token experts. Pinned staging helpers (`LUMA_PREFILL_PIN`, default on; on `LUMA_PREFILL_PIN_CPUS`) feed
  them.
- Hybrid prefill (default on with an arena; `LUMA_HYBRID=0` off): for passes of up to `LUMA_HYBRID_MAX` (4096) tokens
  the CPU takes the arena experts with the fewest tokens while the GPU streams the rest over PCIe, balanced with
  `LUMA_HYBRID_CPU_GBS` (50), `LUMA_HYBRID_GPU_GBS` (21) and `LUMA_HYBRID_TOK_US` (CPU cost per token and expert, 20);
  `LUMA_HYBRID_LOG=1` prints per-layer timings. Results differ from the all-GPU path at the level of decode's CPU
  experts (int8 activations). The CPU works on its own rows only (`LUMA_HYBRID_ROWS`, default on): x is gathered for
  them after the routing and their sum is added back to them, instead of every row both ways over PCIe.
- Host stalls are kept off the GPU's path, with the same outputs: the router runs before the shared expert and its
  routing comes back through pinned memory while the shared expert runs, so the host plans the experts meanwhile
  (`LUMA_ROUTE_EARLY`, default on); a chunk's inputs (positions, window rows, embedding rows) go up through pinned
  buffers with no stream syncs (`LUMA_EMBED_PIN`, default on, chunks of at least 1,024 tokens). The hc mixes' dots
  run 12 tokens x 12 mixes per block (`hc_dots_t12m12`; `LUMA_HC_DOTS_T=1` one token per block, as before).
- The first prompt's one-time costs are paid at load (`LUMA_WARM`, default on; 0 at first use, as before), without
  running the model on any token, so no state, pick count or statistic moves: the pinned staging and the pinned chunk
  inputs (at the full chunk's size) are made, and the GEMM library's handles and kernels are loaded by a product of
  every shape a pass multiplies, at pass rows 1, 2, 4, .. and `LUMA_PREFILL_SUB`, on prefill buffers every pass writes
  before reading. The load log has one `warm-up at load` line with its cost.

## DeepSeek serving

### Conversation cache

`server/real.rs`, choices in `server/prefix.rs`: up to `LUMA_PARK_SLOTS` (8) other conversations parked in
`LUMA_PARK_GB` (4) of host RAM, and per conversation checkpoints at the end of its system prompt, at earlier prompt
ends `LUMA_MARK_GAP` (8192; 0 = no checkpoints) tokens apart, and at its newest `LUMA_MARK_RECENT` (8; 0 = gap-spaced
only) prompt ends. A prompt resumes at the furthest state its tokens reach; one equal to a stored prompt end (a retry)
prefills nothing and samples from the logits stored with it. Each request logs a `prompt cache` line: `reused` tokens,
`from` (live, snapshot, checkpoint, parked, parked checkpoint, slot checkpoint, none), `exact` and `ablate`.

Mid-prompt checkpoints (`LUMA_MID_CKPT`, default on; 0 off): a prefill of several chunks also keeps checkpoints at its
own chunk ends, the last `LUMA_MID_CKPT_MAX` (3) of those at least `LUMA_MID_CKPT_MIN` (default and minimum: the
decoder cone, 19 windows) tokens before the prompt's end; a conversation keeps that many at most, and they leave the
`LUMA_PARK_GB` budget before any other checkpoint. A later prompt that shares the prompt only that far (the same
document, another question) resumes at one only where its own prefill would cut a chunk there: from the same restore
point (each state has an identity; token 0 for a cold prompt), on the same chunk grid, with at least the decoder cone
(and more than `LUMA_LEND_KEEP`) left in its first part, so every value equals its cold prefill's. A prefill stopped
between chunks (the client left, the drain deadline) keeps its finished chunks the same way for a retry. A resume logs
`resuming at a mid-prompt checkpoint`.

With `--slots N` several requests decode together; while a prompt is prefilled, the decode rounds between its chunks
take `LUMA_DECODE_SHARE` (default 0.5) of the chunk's time, so a long prompt slows the other conversations instead of
stopping them.

### Disk tier

Off unless `LUMA_KV_DISK_DIR` is set (`server/kvdisk.rs`): parked conversations and their checkpoints also live on
disk, one checksummed file each, and survive restarts. RAM stays the first tier: conversations past
`LUMA_PARK_SLOTS` / `LUMA_PARK_GB` move to disk instead of being dropped, and a prompt that resumes one reads it back.
After `LUMA_KV_IDLE_S` (5) idle seconds, and at shutdown, the live conversation and the parked ones only in RAM are
written (a request arriving stops the write). `LUMA_KV_DISK_GB` (64) is the budget, least recently used first, keeping
2% of the file system (at most 16 GB) free. Files are used only by a process with the same fingerprint (the binary,
its arguments, the LUMA_* variables and the files they name, the GPUs and cuBLAS release, the model, Engram,
tokenizer, vision and rank files): a rebuilt binary or changed flag starts cold and the old files are evicted first;
the startup log summarizes such files in one line. I/O uses O_DIRECT, so the files do not evict the model's page
cache.

### Lifecycle

The listener is bound before the model loads. Until it is ready chat completions, messages and responses answer 503
with `Retry-After` (llama.cpp's `unavailable_error`; Anthropic's `overloaded_error`), and `/health` answers 503
`{"status": "loading"}` (200 `ok` once ready, so `curl -f` health checks wait); token counting, `/tokenize`,
`/detokenize` and `/apply-template` work meanwhile. SIGTERM / SIGINT stop admitting (503, `/health` `draining`; queued
requests are refused), let the running request finish for up to `LUMA_DRAIN_S` (30) seconds (past it it ends with an
error), then write the conversation cache to disk and exit; a second signal exits at once. A prefill whose client left
stops at the next chunk when the next queued request does not continue its prompt past the tokens done (with nothing
queued it goes on: a retry resumes from its end), and so does any prefill at the drain deadline. DeepSeek V4.1's state
goes back to the last checkpoint or snapshot; Qwen3.8's keeps the chunks done as its live state (`--snapshots` the
prompt overwrote are dropped).

A streamed request whose generation fails mid-stream ends with an error event instead of looking finished (no finish
reason, no `timings`): chat completions send `data: {"error": {...}}` and then `[DONE]`, as the Qwen3.8 family does;
Anthropic Messages and Responses send `event: error`. A panic on the engine thread (loading or serving) is such a
failure: the request it ran in and those queued get its message, `/health` turns `error`, and `luma-server` exits a
second later (an engine's state is unknown after one).

`LUMA_TRIM_IDLE_S` (60; 0 = never) after the last request, once per idle stretch, the engine thread gives the heap's
free memory back to the kernel (`malloc_trim`) and logs the process's resident and swapped size before and after.
glibc keeps what each of the server's hundreds of threads frees in that thread's arena; with most of RAM pinned for the
expert arena, that memory is swapped out cold and read back from swap when a later request is handed it. Outputs do
not change.

### Ablation

`LUMA_ABLATE=FILE`: a safetensors file of F32 [dim] vectors `blk.{L}.attn`, `blk.{L}.ffn`, `blk.{L}.engram`, each
v = sqrt(s) r for a unit direction r and strength s; the engine subtracts (v . y) v from that writer's output y, which
equals the weight edit W - s r r^T W on every matrix writing y. Missing names leave a site unchanged. A request body's
`"ablate": true | false` (chat completions, messages, responses) turns it on or off for that request's prefill and
decode; without the field `LUMA_ABLATE_DEFAULT` (1 = on) decides. Off, no ablation kernel runs: the unablated model's
outputs. The cache keeps the two apart (an unablated request's cache key is tagged at token 0, so a state computed the
other way is never resumed). Without `LUMA_ABLATE` the field is ignored. It does not combine with `LUMA_DEFER` (the
deferred experts' sums bypass the FFN output it ablates): the engine refuses the pair.

### Usage

Usage reports the prompt tokens reused from the conversation cache: OpenAI `prompt_tokens_details.cached_tokens` and
DeepSeek `prompt_cache_hit_tokens`; Anthropic `cache_read_input_tokens`, with `input_tokens` the rest of the prompt
(`cache_creation_input_tokens` stays 0). The start of a response waits for the engine to pick its cache source.

### llama.cpp-compatible endpoints and extras

`server/compat.rs` serves llama.cpp's shapes for existing clients: `GET /props`, `GET /slots`, `POST /tokenize`
`{content, add_special, with_pieces}` -> `{tokens}`, `POST /detokenize` `{tokens}` -> `{content}`, `POST
/apply-template` (a chat completions body) -> `{prompt}`.

- Streamed chat completions end with llama.cpp's `timings`: `prompt_n` the prompt tokens processed (not reused from
  the conversation cache), `cache_n` the reused ones, `prompt_ms`, `prompt_per_second` = prompt_n / prompt_ms, and
  the decode figures.
- With `return_progress: true`, streamed chat completions send `prompt_progress` `{total, cache, processed, time_ms}`
  chunks during the prefill.
- Chat completions `logprobs: true` with `top_logprobs` (0-20): each token's log-softmax under the raw logits (before
  the hesitation penalty and sampling, which they do not change). The array covers every generated token in order,
  the thinking's included (not the stop token): it does not follow the `reasoning_content` / `content` split.
  Streamed, a chunk carries the tokens generated since the previous chunk, whichever field their text went to.

## Qwen3.8-Flash-Next serving

`luma-server --model <Qwen3.8 GGUF, first shard>` serves a Qwen3.8 model when the GGUF's `general.architecture` is
`qwen4exp` (`--family qwen` forces it, `--family deepseek` the DeepSeek path). The tokenizer (`tokenizer.ggml.*`,
llama.cpp's `qwen35` pre-tokenizer) and the chat template (`tokenizer.chat_template`; `--chat-template FILE` overrides
it) come from the GGUF, so no `--tokenizer`. `--model-name` sets the id `/v1/models` reports (default
`qwen3.8-flash-next`); default sampling is temperature 1.0, top_p 0.95, top_k 20 (`--temperature`, `--top-p`,
`--top-k`; the sampler keeps at most 64 tokens, so top_k 0, off, means 64). `--mock` serves it with a scripted engine.

### Request handling

Requests are converted as Strata's `serve/server.py` does for this model: the request's messages, tools and effort
become the template's input exactly as Strata builds them (`reasoning_effort` none/minimal/low/medium/high/xhigh/max,
`reasoning.effort`, `chat_template_kwargs` and `template_vars` `enable_thinking: false`; tool-call arguments,
tool-result order, late system messages, empty assistant turns, the stable tool order), a `<think>`, `<|im_end|>` or
`<tool_call>` written inside a message stays text, and the reply's `<think>...</think>` becomes `reasoning_content`
and its `<tool_call>`s OpenAI `tool_calls` (streamed while written), with Strata's repairs of calls written next to
the template's form.

- `max_tokens` counts the thinking: from 1,024 tokens on, the thinking is closed (a wrap-up and `</think>`) early
  enough to leave the answer a quarter of it, or at `reasoning_budget_tokens`. Without `max_tokens` the reply may use
  the rest of the context.
- A forced `tool_choice` opens its call after the thinking; a token repeated 256 times ends the reply; `stop` cuts the
  answer (`content`) only, as in Strata: a stop string written while thinking stays in `reasoning_content`.
- `temperature` must be in [0, 2], `top_p` in (0, 1], `presence_penalty` in [-2, 2] (deepseek-recipe's ranges for the
  DeepSeek path), else 400.
- The context check keeps the engine's 9-token margin: a prompt that leaves 9 or fewer free positions is refused up
  front (the engine needs prompt + 9 < context).
- `/v1/chat/completions`, `/v1/messages` (Anthropic Messages API, streaming and non-streaming, including `thinking` blocks, tool use, vision, `stop_sequences`, and `cache_read_input_tokens`) and `/v1/messages/count_tokens` are served for this family; `/v1/responses` answers 400. `response_format` supports `text` and `json_object` (constrained `json_schema` answers 400). Images need `--mmproj` and `--vision-encoder` (else 400); `--vision-devices` sets the encoder process's `CUDA_VISIBLE_DEVICES`, so it can run on another GPU and leave the model's VRAM to experts.
- Not ported from Strata: logprobs, logit_bias, constrained JSON schema grammar, reasoning-loop recovery.

### Engine

The engine is `qwen::serve` (`src/qwen/serve.rs`, `impl Engine` over `qwen::gpu::QwenGpu`, built by `qwen_engine()` in
`src/bin/server.rs`): batched prefill, then decode with the request's `Picker` (temperature, top_p, top_k,
presence_penalty, seed), with speculative decoding when `--mtp` and `--mtp-draft-vocab` give an MTP draft layer (Strata's
format; the output equals plain decoding).

| Option / variable | Default | Meaning |
|---|---|---|
| `--ctx` | 32768 | KV cache size |
| `--expert-gb` | 15 | VRAM expert store |
| `--expert-profile FILE` | layer-major order | expert ranking for the store (Strata's `data/expert-profile.bin`) |
| `--cpu-threads` | 8 | CPU expert worker (and the prefill's CPU share) |
| `--load-threads` | 8 | threads of the load's parallel copies |
| `--kv-int8` | off | int8 KV cache (row scales) instead of f16 |
| `--kv-floor` | 16384 | elastic attention caches: the fewest positions mapped; the VRAM of the rest holds experts until a request needs the cells (0: fixed at `--ctx`) |
| `--tier` | the loaded store | the adaptive expert tier, `gpu::tier::TierCfg`'s field list |
| `--no-graphs` | off | launch decode kernel by kernel instead of one CUDA graph per token |
| `--exact` | off | the oracle path: all experts zero-copy from pinned RAM, f32 activations |
| `--snapshots` | 16 | prefix-cache state snapshots in pinned host memory (~118 MB each) |
| `--park-gb` | 8 | pinned host memory for parked conversations' attention rows |
| `QW_PREFILL_CHUNK` | 4096 | prefill tokens per chunk |
| `QW_PREFILL=0` | | token-by-token prompts instead of the batched prefill (`luma` tools) |
| `QW_PREFETCH=0` | | no expert lookahead prefetch |
| `QW_EXT=1` | off | between prompts, the prefill buffers' VRAM holds the next-ranked experts (measured: verify rounds 3.6% faster at a 3.8K prompt, decode ~2.5% slower at 119K) |
| `QW_MTP_BATCH=0` | | MTP prefill without tensor-core batching |
| `QW_PREFETCH_TOP` / `_MAX` / `_ROUTER` | 16 / 12 / 8 | the lookahead: predicted experts a row, at most loaded a layer, router precision (8: int8 rows, 16: BF16) |
| `QW_PLE_LOCK=0` | | read the PLE table through the page cache instead of locking it in RAM |
| `QW_DENSE_MMA` | 1 | dense GEMVs on fp16 tensor cores, activations in two f16 parts (2: one part; 0: f32 on CUDA cores); changes outputs |
| `QW_FEW_MMA=0`, `QW_MIX_MMA=0` | | GEMVs under 2,048 rows, the hc mixers, on CUDA cores instead of tensor cores |
| `QW_HEAD_SNAP=0` | | no head snapshots (below) |
| `QW_WARM=0` | | the first requests' one-time costs at their first use instead of at load (with `--kv-floor`: the expert reserve and the prefill buffers and plans, the CPU shares' pools, the GEMM library's kernels, every verify window's graph and the drafter's; two snapshot buffers); the same outputs |
| `QW_MID_SNAP=0` | | no mid snapshots, and no short first chunk (below) |
| `QW_MID_SNAP_MIN` | 4096 | mid snapshots only this many tokens or more before a prompt's end; a cold feed's first chunk is cut short only when this many follow it (16384 with `QW_PREFILL_FIRST_CHUNK=0`: the snapshots taken before it) |
| `QW_PREFILL_FIRST_CHUNK` | 16384 | a cold prompt's feed on the long-prompt plan runs its first chunk this long, then chunks of `QW_PREFILL_LEND_CHUNK` from there (below); 0: chunks of `QW_PREFILL_LEND_CHUNK` from its start. Changes the values of the prompts it cuts, as any chunking does, and costs one more pass of the streamed experts |
| `QW_PARK_SHARE=0` | | a snapshot whose rows a longer one of its conversation parks is dropped instead of sharing them (below) |
| `QW_SNAP_ASYNC=0` | | a prompt's snapshot copied to host memory on the stream before the next pass instead of its GDN states on a copy stream of their own beside the next pass (a verify window that only reads them; the first pass that writes them waits for the copy); the same snapshot bytes |
| `QW_FIRST_EARLY=0` | | the drafter's cells of the prompt's last verify window enqueued before the first pick instead of after it, and the first token streamed after the prompt's end-of-prompt work (a raw completion's snapshot) instead of before it; the same tokens |
| `QW_COST_LEARN=0` | | each request's speculative cost rule starts from the fixed round times (`SpecCfg::COST_SEED`) instead of the ones the server's earlier requests measured, per context bucket; the same tokens |
| `QW_FEED_HEAD=1` | | the batched prefill of a prompt's part up to its message boundary also runs the head on its last token (whose logits nothing reads) |
| `QW_TOK_CACHE_MB` | 64 | text of earlier prompts' stretches between special tokens kept with their ids, so a conversation's next turn tokenizes only its new messages (0: every prompt tokenized whole); the same ids |
| `QW_PREFILL_AQ` | `00` | prefill activation quantization of the gate / up input and of H (0: int8 per 32, 1: per 16, 2: two planes; `QW_PREFILL_AQ_PLANES=1` allocates both planes); changes outputs |
| `QW_PREFILL_I8` | `c` from 16,384-token chunks, else `a` | the int8 expert kernels' tiling (`a`, `b`, `c`) |
| `QW_PREFILL_ATTN` | `grp8` | prefill attention per group of 8 tokens over their cells' union (`grp4`; `tok`: a block per token) |
| `QW_PREFILL_HCF=0`, `QW_PREFILL_MIX16=0` | | the expert-side hc post not fused into the next norm; the mixers' out step from the f32 residual instead of f16 inputs (changes outputs) |
| `QW_PREFILL_QSA=exact` | two passes | QSA selection's exact path; changes outputs |
| `QW_PREFILL_CPU` | 0.75 | the CPU's largest share of the prefill's experts, split by the costs `QW_PREFILL_CPU_US` / `_GPU_US` (25 / 80 µs) |
| `QW_PREFILL_DQ_SIDE=0` | | the prefill's dense weights dequantized on the main stream before each layer instead of the next layer's on the aux stream under the current one's experts (a second set of layer weights in place of ring slots: the prefill buffers' bytes and borrowed slots unchanged; 0 when the buffers are made leaves the ring whole) |
| `QW_PREFILL_DQ_RING_MIN` | 48 | the fewest ring slots a plan keeps beside that second set (fewer: one set) |
| `QW_EXP_FAST=0`, `QW_MIXM_OPT=0`, `QW_ATTN_OPT=0` | | disable specialized GPU routed-expert kernels, 2-row mixer kernel, or strided/batched attention & index prep; bit-exact |
| `QW_MMA_NO_OVLD=0`, `QW_ATTN_DECODE_OPT=0`, `QW_GDN_V8=0`, `QW_MIXM_B_OPT=0` | | disable final-tile dense MMA over-load guard, decode attention empty-split early-exit / shared combine / direct index histogram, 8-row GDN verify specialization, or double-buffered `qw_mixm_b`; bit-exact |
| `QW_PREFETCH_VNNI=0`, `QW_PICKER_OPT=0`, `QW_MTP_GRAPH=0`, `QW_STAGE_ASYNC=0` | | disable AVX-512 VNNI multi-token CPU router prefetch, fast GPU top-k / mapped-host `Picker`, MTP begin CUDA graphs, or double-buffered async decode input staging; bit-exact |
| `QW_TIER_OVERLAP=0` | | disable overlapped non-due tier selection and zero-alloc tier scratch; bit-exact |
| `QW_PREFILL_AHEAD=0`, `QW_PF_F16_FUSE=0`, `QW_MOE_I8_OPT=0`, `QW_PF_DEV_LOGITS=0` | | disable ring-uncapped prefill expert streaming, fused f32->f16 outputs, optimized int8 MoE epilogue/combine, or device-only prefill logits; bit-exact |
| `QW_PF_HOST_OPT=0`, `QW_MOE_I8_Q4SB=0` | | disable prefill `ev_hin_free` host overlap / coalesced routing uploads / direct CPU LUT, or coalesced `IQ4_NL` superblock loader; bit-exact |
| `QW_PARK_MTP_TRIM=0` | | park and restore the full MTP ring instead of trimming short conversations to `pos.min(window)` slots; bit-exact |
| `QW_KV_DISK_DIR` / `QW_KV_DISK_GB` / `QW_KV_IDLE_S` | fallback `LUMA_KV_DISK_*` (off / 64 / 300 s) | persistent SSD conversation cache for Qwen3.8 (`.qkc` files, `O_DIRECT` + `sum64` checksums + strict SHA-256 fingerprint; coexists safely with DeepSeek `.kvc` files in the same directory) |

Prefix cache: the recurrent state (GDN conv and delta-rule states, PLE conv history, ~118 MB) cannot be rewound, so
the cache keeps whole snapshots of it, each tagged with the tokens it has seen, taken at the prompt's last message
boundary (or the end of a raw completion prompt). A cold prompt whose first message (a chat's system prompt and tool
schemas) ends 2,048 or more tokens in also leaves a head snapshot there, kept and parked like a conversation's last, so
another conversation that opens the same way (a new agent session, another subagent of the same kind) resumes after it
instead of reading the system prompt again; such a prompt's prefill splits at that boundary, as a later turn's does at
its own. A prompt read on the batched prefill's long-prompt plan (`QW_PREFILL_LEND_MIN` tokens or more, in chunks of
`QW_PREFILL_LEND_CHUNK`) also leaves mid snapshots at up to three of its chunk ends (the last ones `QW_MID_SNAP_MIN`
or more before its end), so a conversation that shares only that much of it (the same document, another question)
resumes there. A feed that starts a cold prompt's segment (from its start, or from its head snapshot) runs its first
chunk `QW_PREFILL_FIRST_CHUNK` tokens long when `QW_MID_SNAP_MIN` or more follow it, then chunks of
`QW_PREFILL_LEND_CHUNK` from there, so its chunk ends (and mid snapshots) sit at 16,384, 49,152, 81,920, ... tokens
into it by default, and a new conversation that shares as little as the first 16K of a long prompt resumes. Such a
resume gives the same values as a cold prefill, bit for bit: a mid snapshot is used only when a
cold prefill of the new prompt splits its feeds at the same positions below it and reaches it at a chunk end of the
same layout, and the rest of that feed then goes on in the same chunks and passes on that plan, however short. Mid
snapshots take free `--snapshots` slots or each other's, and are the first replaced. A request resumes from the longest
snapshot (or the live state) its prompt extends, else from an empty sequence, and the reported `cached_tokens` is that
length. When another
conversation is about to overwrite a kept one's attention-cache rows, they are parked in the `--park-gb` arena (~17 KB
a position) and written back when it resumes. The conversation's shorter snapshots whose rows those hold (its mid
snapshots, earlier turns) share them: a later prompt resumes from one by writing back the first of them, so a short
unrelated request between two prompts on the same document leaves its mid snapshots usable. A thinking-budget wrap-up or a forced call sends a second `generate`
whose prompt is the first one plus everything generated plus the closing text, so it resumes from the live state.

The dashboard (`/`, `/metrics/*`) and the compatibility endpoints serve this family too (`/v1/chat/completions` with `presence_penalty` and `frequency_penalty`, and `/v1/messages`): the request records carry
where each prompt resumed (`live`, `snapshot`, `mid`, `parked`, `disk`, `none`), its conversation tag and timings; prefill
progress updates per chunk; the expert map shows the VRAM store (code 0) and the CPU arena (3) as loaded (the adaptive
tier's later moves are not shown); the decode budget has the CPU expert worker's busy time only; VRAM by part breaks
out dense weights, KV/GDN cache, MTP drafter, GPU expert store, rest and free; the conversation cache lists the parked
conversations against `--snapshots` and `--park-gb` and (when `QW_KV_DISK_DIR` or `LUMA_KV_DISK_DIR` is set) the `.qkc`
conversation lines persisted on disk across restarts.

```bash
luma-server --model Qwen3.8-Flash-Next-UD-IQ3_XXS-00001-of-00004.gguf \
  --host 0.0.0.0 --port 8090 --ctx 32768 --expert-gb 15 --expert-profile expert-profile.bin
```

## Dashboard and metrics

`luma-server` serves a live dashboard at `/` (also `/dashboard`; startup log: `dashboard: http://<host>:<port>/`). While
its tab is visible it polls `/metrics/live` every second (a hidden tab stops, and catches up when shown) and fetches the
rest incrementally:

| Endpoint | Contents |
|---|---|
| `/metrics/live` | the current state, polled every second |
| `/metrics/requests?after=<seq>` | the last 2,000 requests: queue / prefill / decode times, where each prompt resumed in the conversation cache, a conversation tag (a hash of the first 1,024 prompt token ids), the slot |
| `/metrics/history?since=<unix s>` | 24 h at 10 s per row |
| `/metrics/experts` | the 40 x 384 expert map and decode picks per layer by where they were served |
| `/metrics` | everything in one object (the newest 200 requests, the 60 s sparklines, the engine's `version` and `commit`) |

The page shows: a health strip computed by the server (each GPU's temperature, NVML throttle reasons and SM clock, CPU Tctl
from hwmon `k10temp`, MemAvailable, PSI memory and I/O, swap read back over the last 10 s (swap merely held is no
alarm), context fill, disk reads while only decode runs (informational when the file tier outgrows the RAM left for the
page cache), decode speed against the median of recent requests of the same context size); the current request (prefill
chunk, layer, last chunk's speed and an ETA range); the decode budget per token (the CPU expert worker's forward / prep /
idle ms, its expert read GB/s while in forward, file-tier picks per token, lookahead hits, the share of picks served
from VRAM); 60 s sparklines (with two GPUs, each GPU's under its number and name); per-core CPU load by role; a session
timeline; a 24 h history chart (each GPU's series); decode and prefill speed against prompt size; the expert placement
heatmap; VRAM by use on each GPU and RAM by use; the conversation cache; the NVML readings of the GPUs the engine runs on
(matched by UUID: NVML also lists the GPUs `CUDA_VISIBLE_DEVICES` hides); the request
table and session benchmarks. Its sampler thread runs on the aux CPUs from load on: once a second while someone polled
in the last 10 s, else once per 10 s without NVML's PCIe throughput. The engine thread adds one relaxed atomic per
token and a few per prefill layer, the CPU expert worker one relaxed store per layer job. No prompt or answer text is
stored.

`/playground` is a chat page over `/v1/chat/completions` on the dashboard's design (`playground.html`,
`dashboard/playground.js`, `dashboard/markdown.js`): streamed replies with safe DOM-built Markdown (incremental block
updates, headings, lists, tables, blockquotes, `http:`/`https:` links, fenced code with Copy), live prefill progress
and reasoning timer, tool calls, model-aware defaults from `/props`, context-window fill bar, per-message actions
(edit & re-run, regenerate, branch, retry, delete, copy), multi-conversation `localStorage` persistence with
JSON/Markdown export and import, and pasted/dropped/attached images when vision is enabled. All text is set as text,
never as HTML. `LUMA_PLAYGROUND=0` turns `/playground` off; `LUMA_WEB_UI=0` disables `/`, `/dashboard`, `/playground`
and `/assets/*`.

## Command-line tools

| | |
|---|---|
| `luma ref --model DIR --ids ...` | CPU reference forward, token by token, exact model.py semantics (FP8/FP4 checkpoint dir with `ds41-engram.json`, the Engram constants: token map, bucket primes, hash multipliers; or a GGUF + `--engram DIR\|TABLE`) |
| `luma cmp --model M --ids ...` | GPU decode next to the CPU reference, per-token logit diff; `--no-ref -n N` decodes greedily; `--gpu0-gb/--gpu1-gb/--arena-gb` place experts |
| `luma gen --model GGUF --engram DIR\|TABLE --ids @file -n N` | chunked prefill, then decode; `--check` reruns the prompt token by token and compares |
| `luma eval` | quality against teacher log-probabilities: KL divergence, top-1 agreement, perplexity |
| `luma spec --model DIR --ids ...` | DSpark (the checkpoint's draft stack) acceptance on the CPU reference |
| `luma qwen-gen`, `luma qwen-tf` | Qwen3.8-Flash-Next decoding and teacher-forced dumps |
| `luma vision-extract`, `luma vision-check` | copy DeepSeek V4.1 Flash's vision tower into `vision.safetensors`; run it on one image |

## Debug and tuning variables

### Debug

| Variable | Meaning |
|---|---|
| `LUMA_DUMP=dir` | per-layer residual streams, reference vs GPU |
| `LUMA_ROUTES=1` | print expert picks |
| `LUMA_PROF=1` | time per section (including the file tier) |
| `LUMA_T16_PROF=1` | `forward_t16`'s per-phase worker times in `luma gen` |
| `LUMA_VRAM_LOG=1` | device memory per load stage and after prefill / decode |
| `LUMA_ARENA_HASH=1` | SHA-256 of the whole arena and of GPU0's expert store after loading |
| `LUMA_SYNC_MOE=1` | old host-synchronous expert path |
| `LUMA_MOE_DEVICE=1` | device-driven expert kernels in the sync path |
| `LUMA_OLD_MOE=1` | VRAM experts keep their GGUF blocks and run moe_gu / moe_down instead of the repacked int8-mma kernels |
| `LUMA_OLD_M1F=1` | EXL3 dense decode GEMVs run the unpipelined `m1f_gemv_12_old` (the same outputs) |

### CPU placement

The CPU expert pool, the thread issuing GPU work and the helpers are pinned to fixed CPUs. Defaults suit a 16-core /
32-thread CPU and automatically fall back within the process's `sched_getaffinity` mask on smaller or cgroup-restricted
hosts; set the variables explicitly to override them.

| Variable | Default | Meaning |
|---|---|---|
| `LUMA_POOL_CPUS` | 0-13 | candidate CPUs of the CPU expert pool |
| `LUMA_CPU_THREADS` | all of `LUMA_POOL_CPUS` | expert pool threads (the first N of them) |
| `LUMA_MAIN_CPU` | 15 | the thread issuing GPU work |
| `LUMA_WORKER_CPU` | 14 | the CPU expert worker's coordinator |
| `LUMA_AUX_CPUS` | 29,30,31 | helpers (dashboard sampler, file cache) |
| `LUMA_COLD_CPUS` | `LUMA_AUX_CPUS` | file-tier read-ahead helpers |
| `LUMA_PREFILL_PIN_CPUS` | 24-27 | prefill's pinned-staging helpers |
| `LUMA_SAMPLE_CPUS` | 16-23 | the server sampler's helper threads |
| `LUMA_ALL_CPUS` | 0-31 | every CPU the engine may use |

### Defaults at a glance

| Variable | Default | Section |
|---|---|---|
| `LUMA_DENSE_Q6` | on | Dense types |
| `LUMA_ENGRAM_FP8` / `LUMA_ENGRAM_SPLIT` / `_SPECUSE` | on / on / on | Engram |
| `LUMA_T16_ISA` | best available | T16 |
| `LUMA_T16_KEEP_SCRATCH` | on | T16 (`forward_t16`'s per-call scratch only grows; `=0` resizes it to each call's expert count; bit-exact) |
| `LUMA_DROP_CACHE` / `_DIRS` | on / none | Arena loading |
| `LUMA_ARENA_MMAP` | off (O_DIRECT) | Arena loading |
| `LUMA_LOAD_SERIAL` / `LUMA_DIRECT_THREADS` | off / 16 | Arena loading (overlapped load; O_DIRECT readers) |
| `LUMA_COLD_THREADS` / `_CHUNK_KB` / `_PRED` / `_PRED_K` / `_TAILS` / `_LAST` | 3 / 0 / on / 6 / on / on | File tier |
| `LUMA_FCACHE_GB` / `_EVERY` | 0 / 128 | File tier |
| `LUMA_LOOKAHEAD` / `_K` / `LUMA_LOOKAHEAD2` / `LUMA_L0_PRED` | on / 8 / 0 / off | Lookahead |
| `LUMA_ROUTER_PAR` | on | Lookahead (the router's top-k one thread per expert) |
| `LUMA_LEND` / `_ON` / `_FEED` / `_RESELECT` / `_MARGIN_MB` | off / 16 / 256 / 0 / 64 | Lent tail |
| `LUMA_DEFER` | off | Deferral |
| `LUMA_LANE` / `_BLOCKS` / `_CHECK` | off / 0,0,2,4,7,11,14 / off | GPU lane (with `LUMA_LANE_SPAN2` spanning a second arena expert when blocks exceed one expert; `LUMA_LANE_DPLAN=0`, `LUMA_LANE_SPAN2=0`, `LUMA_LANE_GEMV_OPT=0`, `LUMA_LANE_DSPLIT=0` restore the earlier lane path; bit-exact) |
| `LUMA_FUSE_TAIL` / `LUMA_ROUTER_FUSE` / `LUMA_XCH_ZCOPY` / `LUMA_STEP_OPT` / `LUMA_M1K_PREP` | on | Decode tail/router fusions, zero-copy exchange, single-pass argmax/step slice, direct AVX-512 activation prep (`=0` disables each; bit-exact) |
| `LUMA_IDX_OPT` / `LUMA_IDX_FUSE` | on | Dedicated single-token indexer scoring, warp-shared merge scales, and fused indexer/compressor micro-kernels (`=0` disables each; bit-exact) |
| `LUMA_PF_MOE_FUSE` / `LUMA_PF_ONCE_DQ` | on | Fused routed-expert prefill prologues/epilogues and once-per-layer dense dequantization into `w16` (`=0` disables each; bit-exact) |
| `LUMA_PF_ENGRAM_RING` / `LUMA_PF_IDX_CLEAN` | on | Prefill Engram 2-slot pinned ring reusing `PinStage` and GPU-filled indexer positions with fused candidate block-max / masked decoder scoring (`=0` disables each; bit-exact) |
| `LUMA_PF_ENGRAM_SCALE_WARM` / `_ODIRECT` / `_NOZERO` / `_BF16` / `_MMAP` | on | Warm first Engram layer's FP8 scale tensor into the page cache at load (overlapped with GEMM warm-up), read weights via `O_DIRECT` + mmap scale lookup, transport rows as BF16 via a borrowed pinned ring, and skip serial gather-buffer zero-fill (`=0` disables each; bit-exact) |
| `LUMA_PF_SHIP_OVERLAP` / `LUMA_PF_CPU_BATCH` | on / 12 | Overlap GPU1 prefill input transfers on GPU0's side stream behind attention passes; parallel CPU MoE output zeroing and L3-resident expert batching (`=0` disables each; bit-exact) |
| `QW_M1D_HI_OPT` / `QW_DF2_OPT` / `QW_DF2_HEAD_PAD` / `QW_PICKER_BITONIC` / `QW_GDN_CL` | on | High-bpw EXL3 decode extraction + warp sync, DFlash2 pre-PDL RoPE / empty-chunk skip / padded head, warp-bitonic top-k + sample merge, and `sm_90+` 2-CTA clustered HV=48 GDN verify (`=0` disables each; bit-exact) |
| `LUMA_PREFILL_DQ_AHEAD` / `LUMA_PREFILL_GU_PAR` | 2 / on | Prefill next-expert dequantization ahead (`2`: adaptive on layers with `n > 4096`, `1`: always on, `0`: off) and parallel gate/up GEMM streams (`=0` disables; bit-exact) |
| `LUMA_ROUTE_BIAS` | off | Route bias |
| `LUMA_PREFILL_I8` / `_I8_SKIP` / `_SUB` / `_STAGES` / `_PIN` | on / none / 2048 / 16 / on | Prefill |
| `LUMA_PREFILL_PIN_CACHE` / `_PIN_MB` / `_PIN_THREADS` / `_PIN_IO` | on / 512 / 8 / O_DIRECT | Prefill (file-tier experts through pinned slots; cached pages copied from the mapping) |
| `LUMA_SLOW_LAYER_MS` | 1000 | Prefill (a layer waiting longer for its file-tier experts logs a warning) |
| `LUMA_IDX_CAND` / `LUMA_IDX_QP` / `LUMA_IDX_QFIRST` | on / 8 / on | Indexer (decode's index layers score only the candidate blocks' keys; query pairs per scoring block; the query chain on the main stream right after qr) |
| `LUMA_WORKER_SPIN_MS` | 50 | CPU expert worker (spins this long for the next layer, then polls every millisecond) |
| `LUMA_POOL_DEP` | on | ggml routed experts (the CPU pool's down units wait per expert instead of on a barrier) |
| `LUMA_HYBRID` / `_MAX` / `_CPU_GBS` / `_GPU_GBS` / `_TOK_US` / `_ROWS` | on / 4096 / 50 / 21 / 20 / on | Prefill |
| `LUMA_ROUTE_EARLY` / `LUMA_EMBED_PIN` | on / on | Prefill (host stalls) |
| `LUMA_WARM` | on | Prefill (the first prompt's one-time costs at load) |
| `LUMA_PARK_SLOTS` / `_GB`, `LUMA_MARK_GAP` / `_RECENT` | 8 / 4, 8192 / 8 | Conversation cache |
| `LUMA_MID_CKPT` / `_MIN` / `_MAX` | on / the decoder cone / 3 | Conversation cache (mid-prompt checkpoints) |
| `LUMA_DECODE_SHARE` | 0.5 | Conversation cache |
| `LUMA_KV_DISK_DIR` / `_GB`, `LUMA_KV_IDLE_S` | off / 64, 5 | Disk tier |
| `LUMA_DRAIN_S` | 30 | Lifecycle |
| `LUMA_TRIM_IDLE_S` | 60 | Lifecycle |
| `LUMA_ABLATE` / `_DEFAULT` | off / 1 | Ablation |
| `LUMA_PLAYGROUND` / `LUMA_WEB_UI` | on / on | Dashboard (`=0` disables `/playground` or all web UI routes) |
| `LUMA_GPU_TOPK` | on | DeepSeek decode: GPU top-128 logits extraction for sampled `top_k <= 128` without penalties/logprobs (`=0` disables; bit-exact) |
| `LUMA_GPU_SAMPLE` | on | DeepSeek decode: GPU full-vocabulary categorical (`top_p >= 1`) and top-128 + `sum_exp` nucleus (`top_p < 1`, exact fallback) sampling for `top_k = 0` without penalties/logprobs (`=0` disables) |
| `LUMA_L2PF_LD` / `_BLOCKS` | on (L2 >= 64 MB) / 2 per 7 SMs | DeepSeek decode: the next layer's attention weights pulled into L2 during the CPU wait with real loads on a low-priority stream of their own, on a grid of `_BLOCKS` blocks (`=0`: `cp.async.bulk` prefetch hints on the aux stream; bit-exact) |
| `LUMA_QACT_512` | on | AVX-512 activation quantization in `cpu/qdot.rs` (`=0` uses AVX2; bit-exact) |
| `LUMA_THINK_RECOVER` | on | DeepSeek: continue with `</think>` if a turn stops inside `<think>` with empty content and no tool calls (`=0` disables); `thinking.budget_tokens` uses the same 1-pass `</think>` wrap-up |
| `LUMA_T16_SPLIT` | `4,3` | T16 / EXL3 decode GPU k-splits `GU,D` (changes reduction order) |
| `LUMA_GPU_DUAL_K` | `1` | allow up to two T16 / EXL3 `(gu, down)` type pairs per pure-trellis layer on GPU (`tab16` + `tab`; `0` limits each layer to one pair) |
| `LUMA_MTP_GRAPHS` | on | Qwen3.8 MTP drafter on CUDA graphs |
| `QW_PREFILL_LEND_GB` | 10 | Qwen3.8: GiB of the GPU expert store a long prompt's prefill may borrow; their experts are also copied into the pinned arena at load (RAM) |
