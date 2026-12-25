# Development

Building Luma, running its tests, the command-line tools, the microbenchmarks and quantization tools, and the checks a
change must pass. How to contribute is in [CONTRIBUTING](../CONTRIBUTING.md); the source files are listed in the
[engine source layout](../engine/README.md#source-layout).

## Repository layout

| Path | Contents |
|---|---|
| [`engine/`](../engine/README.md) | The `luma` crate: server, model engines, CUDA and CPU kernels, dashboard |
| [`quant/`](../quant/README.md) | Quantization and conversion tools |
| [`bench/`](../bench/README.md) | Memory, PCIe and kernel microbenchmarks |
| [`docs/`](README.md) | This documentation, the logo and the dashboard screenshot (`docs/media/`) |
| [`tools/`](../tools/) | `check_docs.py`, the documentation checker |

## Build

Luma is Rust + CUDA (cudarc driver API, one nvcc fatbin for the architectures in `CUDA_ARCHS` and a small one for
`sm_120a`). It began as a fork of [dsx](https://github.com/lxe/dsx). Requirements are in the [README](../README.md).

```bash
cd engine
cargo build --release --features cuda          # CUDA_ARCHS=86 or 86,120 (default 86,120); NVCC=/path/to/nvcc
```

- **GPU architectures.** `CUDA_ARCHS` (`build.rs`) lists the compute capabilities compiled, as SASS only (no PTX): the
  default `86,120` runs on 8.6-8.9 and 12.x GPUs; add others to the list (e.g. `CUDA_ARCHS=86,90,120` for an H100).
  With 120 in it, `src/kernels/sm120a.cu` is compiled as well, for the tensor-core features only compute capability 12.0
  has; `Gpu::kernel_120a` gives nothing on any other GPU, whose callers keep the `luma.cu` form.
- **nvcc.** The build finds `nvcc` in `/usr/local/cuda-13/bin`, `/opt/cuda/bin`, `/usr/local/cuda/bin`, then `PATH`;
  `NVCC=/path/to/nvcc` overrides that.
- **CPU target.** `.cargo/config.toml` builds with `-C target-cpu=native`: the binaries target the build host's CPU
  (LLVM may use any instruction it has, AVX-512 included, outside the runtime-dispatched kernels) and can fail with
  SIGILL on an older one. For a portable binary override it, e.g.
  `RUSTFLAGS="-C target-cpu=x86-64-v3" cargo build --release --features cuda` (`RUSTFLAGS` replaces the config's
  flags).
- **Without CUDA.** Without `--features cuda` the build has no GPU code: `luma ref`, `luma spec` and
  `luma vision-extract` work, `luma-server` runs only with `--mock` (which still reads the family's tokenizer:
  `--tokenizer` for DeepSeek V4.1, the GGUF given as `--model` for Qwen), and the other `luma` commands are absent.

The build produces `luma-server` (the API server), `luma` (command-line tools) and `cpubench` (CPU kernel benchmarks).
`luma-server --version` and `luma --version` print the build (`1.0.0 (abc1234)`: `luma::VERSION` and the short git hash
`luma::COMMIT`, "unknown" outside a git checkout); the server's first startup log line names it. `luma-server --help`
groups its options under Model, Server, Sampling defaults, DeepSeek V4.1 Flash, Qwen3.8-Flash-Next, Images
(Qwen3.8-Flash-Next) and Testing.

Releases are tagged `vMAJOR.MINOR.PATCH`; `main` is the latest release.

## Tests

```bash
cargo test --release                            # CPU tests (formats, numerics, CPU expert kernels, server)
cargo test --release --features cuda            # + GPU kernel tests (gemv vs CPU decoders, top-k, lent tail, T16)
cargo test --release --features cuda --test handshake -- --ignored   # an #[ignore]d one: benchmarks, model-data tests
```

- **Unit and CPU tests** run without a GPU or model files: block decoders against gguf-py fixtures, the CPU expert
  kernels against their scalar references, the conversation cache's choices, the HTTP API against mock engines.
- **GPU kernel tests** (`--features cuda`) compare each kernel with the CPU decoder or an f32 / f64 reference, mostly
  bit for bit; they need a GPU but no model.
- **`#[ignore]`d tests** are benchmarks and tests on real model data; run them by name with `-- --ignored
  --nocapture`. The GPU-heavy ones build a model each, so run them with `--test-threads=1`.

CPU and GPU kernel tests compare the quantized-activation integer sums with the scalar reference. The `cpu::qdot` SIMD
tests skip (with a printed line) on a CPU without AVX-VNNI or without the AVX-512 IQ set.

### Fixtures and model data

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
provenance JSONs record their tensors, shards, block offsets and SHA-256s (no test reads them).

### Test-only variables

These variables are read by the tests only (each test file's header comment gives their meaning and defaults); the
engine's own variables are in [settings](settings.md#environment-variables). Some tests also set engine variables
(`QW_CPU_THREADS`, `QW_LOAD_THREADS`, `QW_PREFILL_*`, `QW_MID_SNAP_MIN`, `QW_HEAD_SNAP`, `LUMA_MID_CKPT`,
`LUMA_PARK_SLOTS`, `LUMA_KV_DISK_DIR`) for the case they run.

| Test | Inputs | Knobs |
|---|---|---|
| `t16_real`, `t16_gguf`, `gpu_t16` | `LUMA_T16_DATA` (range-fetched dsx-t16 matrices), `LUMA_T16_EXPECT` (dsx's hashes), `LUMA_T16_GGUF` | `LUMA_TEST_CPUS` (the CPUs of the T16 pool tests, default 0-5; also read by `cpu::moe`'s unit tests), `T16_SPEED_K`, `T16_SPEED_M1` |
| `exl3_real`, `gpu_exl3` | `LUMA_EXL3_DATA` | `GEMV_SPEED_E` |
| `gpu_engram_fp8` | `LUMA_MODEL` (optional: real projections, else random) | |
| `gpu_ds_midckpt` | `LUMA_MODEL` (required), `LUMA_ENGRAM`, `DS_MC_RANK`, `DS_MC_IDS` | `DS_MC_PREFIX`, `DS_MC_SUFFIX`, `DS_MC_CHUNK`, `DS_MC_N`, `DS_MC_CTX`, `DS_MC_GPU0_GB`, `DS_MC_GPU1_GB`, `DS_MC_ARENA_GB` |
| `gpu_qwen_quant`, `gpu_qwen_moe` | `LUMA_QWEN_GGUF` (else `QWEN_DATA`) | `LUMA_MOE_NE`, `LUMA_MOE_THREADS` |
| `gpu_qwen_attn`, `gpu_qwen_mix` | `QWEN_DATA`, `QWEN_SHARED`, `QWEN_FIXTURES`; `hc_mix_cl_exact` reads a Qwen4-35B-A3B GGUF and PLE shard (variables in its doc comment) | `QWEN_MIX_LAYER`, `QWEN_MIX_ITERS`, `QWEN_MIX_EXPERT_GB` |
| `gpu_qwen_mtp` | `QWEN_MTP_RT`, `QWEN_GGUF`, `QWEN_MTP_VOCAB`, `QWEN_MTP_DATA` (default under the three directories) | `QWEN_MTP_CTX`, `QWEN_MTP_DUMP` |
| `gpu_qwen4_mtp` | `QWEN4_GGUF`, `QWEN4_PLE`, `QWEN4_TF` (a `luma qwen-tf` dump), `QWEN4_TOKENS` | `QWEN4_N`, `QWEN4_CHAIN`, `QWEN4_PREFILL`, `QWEN4_PROBE_CELL` |
| `gpu_qwen_prefill` | `QWEN_DATA`, `QWEN_SHARED`, `QWEN_FIXTURES`; `QWEN_PF_GATE_SET`, `QWEN_PF_LONG`, `QWEN_PF_STRATA209` | `QWEN_PF_CTX`, `QWEN_PF_KV8`, `QWEN_PF_EXPERT_GB`, `QWEN_PF_CHUNKS`, `QWEN_PF_N`, `QWEN_PF_SPEC`, `QWEN_PF_DEBUG`, `QWEN_PF_TIMING`, `QWEN_PF_TIMING_ONLY`, `QWEN_PF_KL_SMOKE`, `QWEN_PF_GATE`, `QWEN_PF_GATE_OUT`, `QWEN_PF_QENVS`, `QWEN_PF_ENVS` |
| `gpu_qwen_spec` | `QWEN_SPEC_PROMPT`, `QWEN_SPEC_PROFILE`, `QWEN_SPEC_IMAGE`, `QWEN_SPEC_IMAGES`, `QWEN_TRACE_PROMPTS` | `QWEN_SPEC_N`, `QWEN_SPEC_RUNS`, `QWEN_SPEC_POLICY`, `QWEN_SPEC_TIER`, `QWEN_SPEC_MINP`, `QWEN_SPEC_DRAFTS`, `QWEN_SPEC_NOPLAIN`, `QWEN_SPEC_STOP`, `QWEN_SPEC_EXPERT_GB`, `QWEN_SPEC_COST_TABLE`, `QWEN_SPEC_PROF`, `QWEN_SPEC_VPROF`, `QWEN_VPROF_T`, `QWEN_SPEC_TRACE`, `QWEN_TRACE_N`, `QWEN_TRACE_MAXCTX` |
| `gpu_qwen_longdecode` | `QWEN_LD_PROMPT` | `QWEN_LD_N`, `QWEN_LD_CTX`, `QWEN_LD_EXPERT_GB`, `QWEN_LD_MINP`, `QWEN_LD_AUTO`, `QWEN_LD_TIER`, `QWEN_LD_RUNS`, `QWEN_LD_LENS` |
| `gpu_qwen_midsnap` | `QWEN_DATA`, `QWEN_SHARED`, `QWEN_FIXTURES` | `QWEN_MS_PREFIX`, `QWEN_MS_SUFFIX`, `QWEN_MS_N`, `QWEN_MS_CTX`, `QWEN_MS_EXPERT_GB`, `QWEN_MS_PARK_GB`, `QWEN_MS_TAILS`, `QWEN_MS_DTAIL`, `QWEN_MS_ETAIL` |
| `gpu_qwen_tail` | `QWEN_TAIL_PROMPT` | `QWEN_TAIL_DEPTH`, `QWEN_TAIL_K`, `QWEN_TAIL_CASES`, `QWEN_TAIL_CTX`, `QWEN_TAIL_EXPERT_GB`, `QWEN_TAIL_NOCELLS`, `QWEN_TAIL_PROF`, `QWEN_TAIL_REBUILD`, `QWEN_TAIL_REPS`, `QWEN_TAIL_WIN_MAX` |
| `gpu_qwen_tfgate` | `QWEN_TF_SET` | `QWEN_TF_T`, `QWEN_TF_VARIANTS`, `QWEN_TF_SEQS`, `QWEN_TF_OUT`, `QWEN_TF_EXPERT_GB` |
| `gpu_qwen_ttft` | `QWEN_DATA`, `QWEN_SHARED`, `QWEN_FIXTURES` | `QWEN_TT_PREFIX`, `QWEN_TT_N`, `QWEN_TT_CTX`, `QWEN_TT_STEP`, `QWEN_TT_EXPERT_GB` |
| `qwen_strata` | `QWEN38_GGUF` (rewrites the tokenizer fixture) | |
| `qwen_prompt_prefix` | `QWEN_GGUF`, `QWEN_PREFIX_REQS` | |
| `server::qwen::template` unit tests | `QWEN4_JINJA` (Qwen4-35B-A3B's chat template file; without it the real-template case is skipped) | |

The Qwen GPU tests' three directories (`tests/qwen_paths/mod.rs`) have no defaults: `QWEN_DATA` holds the model in
Strata's layout (`models/unsloth-UD-IQ3_XXS/...`, the MTP layer `mtp/rt`), `QWEN_SHARED` the expert ranking
`expert-profile.bin` and the draft vocabulary `draft_vocab_en.bin`, `QWEN_FIXTURES` the reference dumps and prompts
(`llamacpp/dump-f32`, `attn`, `mtp/data`, `spec`, `prefill`). A test that needs an unset one stops with its name.

### Key GPU tests

| Test | Checks |
|---|---|
| `gpu_qwen_spec` | speculative output equals plain decoding (greedy, and seeded sampling with coupled drafts), with tok/s, tokens per round and acceptance |
| `gpu_qwen_prefill` | the batched prefill against token-by-token decoding and the FP32 llama.cpp oracle; the quality gate `(q)`: on the set in `QWEN_PF_GATE_SET` (default `prefill/gate/set.txt` under `QWEN_FIXTURES`: per line a prompt's ids, the oracle's logits and Strata's prefill of the same ids), every case must not be statistically worse than Strata's prefill (95% lower bound of the cluster-bootstrap mean of the per-position KL difference <= 0) |
| `gpu_qwen_midsnap`, `gpu_ds_midckpt` | a prompt resumed at a mid-prompt snapshot or checkpoint gets every value its cold prefill gets, byte for byte |
| `gpu_qwen_ttft` | a follow-up turn's way to its first token against the old path, byte for byte |
| `gpu_pass_rows` | every row kernel of a several-token pass against the one-token kernel it stands for, bit for bit; the KV window's undo |
| `gpu_t16`, `gpu_exl3`, `gpu_lend` | T16 and EXL3 decode and prefill against the CPU decoders and exllamav3; the lent tail computes what one store with all its experts computes |

## Command-line tools

| Command | Purpose |
|---|---|
| `luma ref --model DIR --ids ...` | CPU reference forward, token by token, exact model.py semantics (FP8/FP4 checkpoint dir with `ds41-engram.json`, the Engram constants: token map, bucket primes, hash multipliers; or a GGUF + `--engram DIR\|TABLE`); prints the top-5 after every prompt token, then decodes greedily |
| `luma cmp --model M --ids ...` | GPU decode next to the CPU reference, per-token logit diff; `--no-ref -n N` decodes greedily; `--gpu0-gb/--gpu1-gb/--arena-gb` place experts |
| `luma gen --model GGUF --engram DIR\|TABLE --ids @file -n N` | chunked prefill, then decode greedily, with timings and a logits fnv; `--check` reruns the prompt token by token and compares; `--bench-pass T` times several-token passes of T tokens against steps; `--drafts FILE` decodes in such passes with drafts from an earlier run's tokens, some made wrong: the same tokens and fnv |
| `luma eval` | quality against teacher log-probabilities: KL divergence, top-1 agreement, perplexity (`--prefill N` scores the serving path; `--dump DIR` writes this model's log-probs as a teacher) |
| `luma spec --model DIR --ids ...` | DSpark (the checkpoint's draft stack) acceptance on the CPU reference |
| `luma qwen-gen`, `luma qwen-tf` | Qwen decoding (tok/s; `--verify-t` checks the verify / commit path) and teacher-forced dumps of logits, residuals and routed experts |
| `luma vision-extract` | copy DeepSeek V4.1 Flash's vision tower, aligner and image delimiter embeddings into `vision.safetensors` |
| `luma vision-check` | run the vision tower alone on one image, timed |

`luma <command> --help` lists each command's options. `cpubench` (`src/bin/cpubench.rs`) benchmarks the CPU expert
kernels: weight GB/s per format and thread count over 64 experts, ms per layer for 6 mixed-type experts, and the pool's
fixed per-call overhead (`cargo run --release --bin cpubench [-- quick] [fmt=Q2_0] [t16]`; `cpubench t16` the T16 /
EXL3 kernels only). `LUMA_BENCH_CPUS=a,b,..` sets the CPUs it runs on.

## Microbenchmarks and quantization tools

- [`bench/`](../bench/README.md): standalone programs that measure the hardware limits the design depends on (RAM and
  PCIe bandwidth, CPU matvec throughput) and exactness benchmarks of single kernels.
- [`quant/`](../quant/README.md): the EXL3 mul1 splice and its verifier, and the exllamav3 oracle that writes the
  EXL3 test data.

## Release checks

A change keeps these invariants unless it is meant to alter them, and says so when it does:

- **Greedy outputs are bit-identical.** `luma gen` prints a `decode logits fnv`, a hash of its greedy decode's logits
  after a chunked prefill; the same model, prompt and placement must give the same fnv before and after (the load
  log's placement fnv confirms the placement). Most optimizations in this engine are stated as bit-exact; one that
  changes outputs must say so and be measured for quality (`luma eval`, or the Qwen quality gate).
- **The conversation cache's version.** A change that gives the same tokens another DeepSeek V4.1 Flash state (rounding,
  quantization, a default) raises `STATES` in `engine/src/server/kvdisk.rs`: a new build reads the files of the last one.
- **No new register spills.** `cuobjdump --dump-resource-usage` on the built binary shows no new stack frame or local
  memory spills in the kernels the change touches.
- **The GPU tests pass**: the kernel tests (`cargo test --release --features cuda`), and for the paths a change
  touches the model-data tests above (`gpu_t16`, `gpu_exl3`, `gpu_lend`, `gpu_qwen_spec`, `gpu_qwen_prefill`,
  `gpu_qwen_midsnap`, `gpu_ds_midckpt`).
- **The documentation checker passes**: `python3 tools/check_docs.py` (the engine's variables against
  [settings](settings.md), and every relative link and anchor in the repository's markdown).
