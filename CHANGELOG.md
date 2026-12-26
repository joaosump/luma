# Changelog

Every release is published on [GitHub Releases](https://github.com/joaosump/luma/releases) with the notes below as
its description, and tagged `vMAJOR.MINOR.PATCH` on `main`. After 1.9.0 most releases raise PATCH, whatever they hold:
fixes, speedups, new options, changed defaults. MINOR is for a big improvement or change, such as another model family.
A MAJOR release may change or remove options, endpoints or file formats.

To update a source checkout to the latest `main` and rebuild:

```bash
cd luma
git pull
cd engine
cargo build --release --features cuda
```

To build a given release instead, check out its tag (`git checkout v1.0.1`) before building. `luma-server --version`
prints the version and commit a binary was built from.

## v1.9.1 - 2026-12-26

DeepSeek V4.1 Flash decodes faster with the same outputs, reads prompts sooner, and keeps its conversations on disk through restarts
and updates. On the reference machine (RTX 3090 24 GB + RTX 5090 32 GB, a 16-core desktop CPU, 128 GB DDR5):

| | v1.9.0 | v1.9.1 | |
|---|---:|---:|---:|
| Replies in agentic coding conversations, 28,877 tokens, the same in both | 110.2 tok/s | 119.3 tok/s | +8.3% |
| First token of a turn with 100 to 1,000 new tokens (35 turns) | 512 ms | 501 ms | -2.1% |
| First token of a turn with 2,049 to 16,384 new tokens (8 turns) | 1,679 ms | 1,546 ms | -7.9% |
| A prompt of 57,820 tokens | 6.49 s | 6.10 s | -6.0% |

Measured with `LUMA_PF_CHUNK_ADAPT=61440 LUMA_HYBRID_MAX=61440` and a draft vocabulary that follows the conversation.

- DeepSeek decode, the same outputs:
  - GPU1 reads each layer's picks, weights and expert input from host memory once, in the kernel that waits for the route, in
    passes of several tokens too.
  - The kernels between a layer's experts and the next layer's attention run over a cluster of blocks, and the sum of the experts is
    launched while they still run (compute capability 9.0 and later).
  - A sampled token is drawn from prefix sums instead of by a walk over the vocabulary, for all tokens of a pass at once. The same
    seed gives the same tokens.
  - A draft call reads the target's tokens ahead, beside the last layer's wait for the CPU.
  - The experts of all tokens of a pass are picked at once. Attention and the fused experts' kernels ask for all their inputs before
    they use one.
- DeepSeek: the draft model's vocabulary follows the conversation where a pack has `words.safetensors` (418 MB, made by
  `quant/dspark_pack.py`): words of the conversation replace the least frequent of its own. Drafts change no reply.
- DeepSeek: a request that samples at temperature 1 over the whole vocabulary has its next draws known, and the draft model's guesses
  are judged by them: more of those sent are right.
- DeepSeek: `LUMA_ABLATE` files may give each projection a range that is left alone. Files without one work as before.
- DeepSeek prompts, outputs equal up to rounding:
  - From the candidate layer on, a prompt's last chunk runs in full only the rows the next layer reads (`LUMA_PF_EXACT_CONE`, on by
    default).
  - Prompts of up to 16,384 new tokens copy the experts the next layer will probably pick during its attention, not only those of up
    to 2,048 (`LUMA_PF_PRESTAGE_AHEAD=16384`).
  - The first rows of a long first chunk go ahead through the first layers while the Engram rows of the others are still being read
    (`LUMA_PF_RUN_AHEAD`, on by default).
  - The buffer of the CPU experts' input takes half the pinned memory.
- DeepSeek: conversations on disk survive a restart after use. The counts a running server adds to were part of their fingerprint, so
  every restart after use lost them. They survive an update of the engine too, unless it computes the states differently, and a change
  of the address, the port, the model's name or the sampling defaults. Conversations saved by earlier versions are read again once.
- DeepSeek: a text stop ends the reply at the token that completes it. At least one more token was read behind it, which moved the
  points where experts change places in the requests after it.
- Version numbers go up in smaller steps from here on: see the top of this file.

## v1.9.0 - 2026-12-25

DeepSeek V4.1 Flash follows the conversation with the experts its GPUs hold, reads short prompts sooner and spends less of a very
long prompt on fixed chunk sizes. On the reference machine (RTX 3090 24 GB + RTX 5090 32 GB, a 16-core desktop CPU, 128 GB DDR5):

| | v1.8.0 | v1.9.0 | |
|---|---:|---:|---:|
| Replies in agentic coding conversations, 30,928 tokens, the same in both | 100.3 tok/s | 109.1 tok/s | +8.8% |
| First token of a turn with 100 to 1,000 new tokens (35 turns) | 577 ms | 511 ms | -11.5% |
| A prompt of 1,032,192 tokens | 135.6 s | 123.8 s | -8.7% |

Measured with `LUMA_TRADE=16 LUMA_LEND_RESELECT=64 LUMA_LEND_HYST=2 LUMA_LEND_DECAY=0.7`; without trades and with the old values of
the other three the gain in replies is smaller.

- DeepSeek: `LUMA_TRADE=N` (off by default). At each re-pick of the lent tail up to N experts of the GPU stores, those the
  conversation has stopped using, change places with experts of the same types in RAM that it uses. Needs one slot, the lent tail
  with `LUMA_LEND_ADAPT`, `LUMA_LEND_SWAP=1` and `LUMA_LEND_RESELECT`, and room for N more experts in RAM. Which experts are on
  a GPU changes outputs at rounding level, as the lent tail already does; the same requests give the same outputs.
- DeepSeek: a re-pick of the lent tail costs the decode loop 2 ms instead of about 19, with the same picks.
  `LUMA_LEND_DECAY` (default 0.5, as before) sets how much of the recent picks each one leaves.
- DeepSeek: drafts copied from the conversation and the draft model's guesses (`LUMA_DSPARK`) are judged together: a token both
  name is sent sooner, one the other source contradicts later. The draft model is asked by what that brought after the same
  token before. Drafts change no reply.
- DeepSeek: during each layer's attention, prompts of up to 2,048 new tokens copy the experts the next layer will probably pick
  (`LUMA_PF_PRESTAGE_AHEAD`, `LUMA_PF_G0_FIRST`, on by default, the same outputs).
- DeepSeek: with `LUMA_LEND_KEEP`, a short prompt's buffers are sized to its rows and context, and GPU1 keeps its lent experts too
  (`LUMA_G1_KEEP`), so more of them stay for the reply behind it.
- DeepSeek: with `LUMA_PF_CHUNK_ADAPT`, a long prompt's chunks follow the context each one reaches where that saves a chunk.
  Prompts that gain none keep their cuts, and with them their outputs.
- DeepSeek: the token ids of earlier prompts' text are kept between requests, as for the Qwen models: 1.3 ms instead of 112 at
  192,000 tokens.
- Images a conversation sends again with every turn are no longer decoded each time. DeepSeek decodes and resizes only new ones
  and those the KV cache does not hold; the Qwen models only those whose encoded rows are not cached.

## v1.8.0 - 2026-12-24

DeepSeek V4.1 Flash decodes several tokens at once where it can guess them. On the reference machine (RTX 3090 24 GB + RTX
5090 32 GB, a 16-core desktop CPU, 128 GB DDR5), 27,605 tokens of replies in agentic coding conversations, the same tokens in
every run:

| | Tokens/s | |
|---|---:|---:|
| One token at a time (as v1.7.0) | 91.5 | |
| Drafts copied from the conversation | 100.5 | +9.9% |
| With the checkpoint's draft model as well | 106.8 | +16.8% |

- DeepSeek: drafts copied from the conversation (`LUMA_DRAFT`, on by default; one slot, the EXL3 6-bit dense half). Where a
  reply's last tokens occurred earlier, what followed them there is checked with the next token, up to 4 tokens in one pass.
  Every row is computed as its own step computes it and goes through the request's own sampling, so replies are the ones
  single steps give. Needs no memory of its own.
- DeepSeek: `LUMA_DSPARK=DIR` adds the checkpoint's own draft model (DSpark, the `mtp.*` layers) on an RTX 50 GPU. It guesses
  the next 3 tokens in 0.7 ms on the FP4 tensor cores, and is asked where that has paid lately. Drafts never change a reply,
  but the model's 1.1 GB of VRAM comes out of the experts, and another placement can change outputs at rounding level.
  `quant/dspark_pack.py` makes the pack from the checkpoint; `LUMA_DSPARK_COUNTS` records which of its experts are worth
  keeping.
- DeepSeek: 1.5 GB less RAM. The image encoder's weights, the routers and the hyper-connection matrices have no copy in host
  memory any more (the first image after a start takes about 0.05 s longer), and prefill stages less.
- DeepSeek: the memory lent to experts between prompts is sized by the buffers in it, on both GPUs, instead of by free VRAM
  before and after a trial allocation. Its size, and with it the outputs' last digits, could differ from one start to the
  next. This moves the placement slightly against v1.7.0.

## v1.7.0 - 2026-12-23

- DeepSeek: the first Engram layer's scales are held in RAM at 2 bits per value (`LUMA_ENGRAM_SCALE_PACK`, on by
  default): 0.77 GB of locked memory for V4.1 Flash instead of 3.07 GB of page cache, the same values, so outputs do not
  change. A long prompt's row reads used to push them out of the page cache, and every decode step then waited for the
  storage: on the reference machine (RTX 3090 24 GB + RTX 5090 32 GB, a 16-core desktop CPU, 128 GB DDR5), replies after a
  45K-token conversation go from 83.8 to 86.7 tokens/s and after a 138K-token one from 81.0 to 84.3, and their speed
  varies less from one start to the next. Needs an FP8 Engram table and `LUMA_ENGRAM_WARM_MARGIN_GB` of RAM left at
  load; otherwise the scales are warmed in the page cache as before.

## v1.6.1 - 2026-12-22

- DeepSeek prompt cache:
  - With `LUMA_PF_CHUNK_ADAPT`, a long prompt that changes partway now resumes at the last checkpoint before the change.
    Checkpoints were planned where its chunks rarely ended, so most such prompts were read again from the start. They are
    now taken at the real chunk ends, spread over the prompt (`LUMA_MID_CKPT_MAX`).
  - Fixed wrong output after a prompt was cancelled while being read. Sent again, with `LUMA_KV_ELASTIC=1` it could resume
    on cleared cache rows, and with any setting it lost the token history of the Engram lookups. A different prompt sent
    in between could leave a checkpoint over rows it had overwritten.

## v1.6.0 - 2026-12-22

On an RTX 5090 + RTX 3090 machine with a 1M context, the opt-in settings below together take a 70K-token DeepSeek
prefill from 9.23 to 7.36 s, 237K from 30.3 to 23.1 s and a full 1M context from 180 to 140 s. Decode is unchanged.

- DeepSeek prefill (same outputs, on by default):
  - A chunk's hyper-connection streams and activations are stored as bf16, the precision every kernel already rounds them
    to (`LUMA_PF_H_BF16`), in about half the VRAM per token, when `LUMA_PF_CHUNK_ADAPT` is set.
  - On a GPU of compute capability 12.0, the indexer scores run on the block-scaled FP4 tensor cores
    (`LUMA_PF_IDX_FP4`; 5% off a 1M prefill). `tree` sums in another order: faster, other last bits.
  - A chunk's position and window tables are made on the GPU, its embedding rows are sent once per distinct token, and
    the GPU puts its Engram rows in place. Pre-staged experts no longer queue ahead of a chunk's own inputs.
- DeepSeek prefill (opt-in, changes outputs):
  - `LUMA_PF_CHUNK_ADAPT` up to 49152: the second GPU takes a longer chunk in batches of rows (`LUMA_PF_G1_ROWS`), so its
    buffers do not grow, and starts each beside the first GPU's attention (`LUMA_PF_G1_EARLY`,
    `LUMA_PF_G1_STREAMS`). The first chunk now takes the remainder. With this setting, outputs differ from v1.5.0's for
    prompts longer than `--chunk`.
  - `LUMA_PF_M1_I8`: EXL3 matrices multiplied on the int8 tensor cores. `1`, the routed experts on both GPUs, showed no
    quality loss in our tests. `2` and `4` add the dense matrices; all of them together raised the loss on long prose.
- The build compiles a second, small kernel image for `sm_120a` when `CUDA_ARCHS` lists 120.

## v1.5.0 - 2026-12-21

- DeepSeek prefill (bit-exact):
  - Elastic-slab expert pre-staging (`LUMA_PF_PRESTAGE_SLAB`, on by default; `=0` disables; optional cap
    `LUMA_PF_PRESTAGE_MAX_MB`): pre-stages the hottest non-resident arena experts into unused prefill-slab VRAM (and
    unused activation-buffer tail on partial chunks) on a low-priority background stream during attention, ordered
    after the previous layer's MoE-tail H2D copy so GPU0's copy engine stays busy without delaying attention start.
  - Reduced prefill memory footprint and Engram scale warm-up margin (`LUMA_ENGRAM_WARM_MARGIN_GB`, default `3` GiB):
    allocates GPU1's pinned prefill output buffer at bf16 width (`-251 MB` pinned host RAM at 24K chunks) when
    `LUMA_G1_OUT_BF16=1`, shrinks the indexer score scratch from `max(SUB * score_ctx, tmax * dim)` to
    `max(SUB * score_ctx, 4096 * dim)` with chunked CPU-row gather/add (`-369 MB` inside the prefill slab at 64K),
    and lowers the clean-page-cache warm-up headroom from 6 GiB to 3 GiB so large-chunk configurations consistently
    warm the first Engram layer's scale tensor at load.
- DeepSeek prefill (experimental, opt-in, off by default):
  - `LUMA_PF_ENGRAM_FP16_ACC=1`: cuBLAS FP16 accumulation paired with a zero-spill direct-FP16 gating kernel
    (`engram_gate_t_f16`) for multi-pass Engram KV projections in prefill.

## v1.4.0 - 2026-12-21

- DeepSeek prefill (bit-exact):
  - Single-block 64-head fast sparse attention on `sm_120+` (`LUMA_PF_ATTN_H64`, on by default with
    `LUMA_PF_ATTN_FAST=1` and `LUMA_PF_Q_BF16=1`; `=0` disables): processes all 64 query heads in one 512-thread block
    over a single shared KV tile with double-buffered raw compressed KV staging, halving KV global loads and FP4
    dequantization work (`~30%` faster attention kernel on RTX 5090, zero register spills on `sm_86` and `sm_120`).
  - Direct FP16 T16 prefill epilogues (`LUMA_PF_F16_DIRECT`, on by default with `LUMA_DS_PF_FP16_ACC`; `=0` disables):
    reads FP16-accumulated cuBLAS GEMM outputs directly in `t16_post_gu_pre_f16`, `t16_post_scatter_add_f16`, and
    `t16_post_ld_f16` / `t16_post_ld_f16_v4`, eliminating intermediate `qwp_f16_f32` conversion launches and buffer
    traffic across routed MoE and EXL3 dense prefill projections.
  - Unified shared-memory staging buffer in `dequant_m1_f16` / `dequant_m1_f16_3` (`25.5 KB -> 6.3 KB` static shared
    memory per block across all bit widths).
- DeepSeek prefill (experimental, opt-in, off by default):
  - `LUMA_G1_PF_FP16_ACC=1`: cuBLAS FP16 accumulation with direct FP16 T16 epilogues on GPU1 routed experts.
  - `LUMA_PF_CHUNK_ADAPT=N`: dynamically carves larger prefill buffers (up to `N` tokens) inside the existing elastic-KV
    prefill slab for prompts longer than `--chunk`, using a prompt-sized indexer score buffer so static GPU0 expert
    placement is preserved and long contexts automatically fall back to `--chunk`.

## v1.3.0 - 2026-12-20

- DeepSeek decode (bit-exact):
  - Fused single-pass dual-K EXL3 decode (`LUMA_DUAL_K_FUSE`, on by default; `=0` disables): runs both
    quantization-type pairs of a dual-K EXL3 layer (`1.5`–`3`-bit) in a single 5-kernel pass per GPU instead of two
    separate passes, with half-group shared-memory staging for `2`- and `3`-bit experts (`2×` SM occupancy, zero
    register spills on `sm_86` and `sm_120`). Skips `LUMA_G1_SPLIT` on fused layers, removing GPU1's second stream,
    its extra flag wait, and one zero-copy combine read.
  - Defer next-layer L2 attention prefetch (`LUMA_L2PF_EARLY`) until after the shared expert by default on dual-K
    fused layers, avoiding bandwidth contention with `shared_expert` now that GPU0's routed experts finish earlier.

## v1.2.0 - 2026-12-20

- DeepSeek decode (all opt-in, off by default; default behaviour is bit-identical to v1.1.2):
  - Zero-fragmentation adaptive lent-tail allocator and swap policy (`LUMA_LEND_DEFRAG`, `LUMA_LEND_FIRST`,
    `LUMA_LEND_HYST`, `LUMA_LEND_SWAP_ON`, `LUMA_LEND_PREFILL_TAIL`): coalesces freed mixed-width EXL3 expert holes
    with Best-Fit Decreasing placement and adjacent cold eviction, adds a geometric cold-start reselect ramp and
    resident-score hysteresis, and optionally seeds the initial tail from the final tokens of the last prefill chunk.
  - GPU0 elastic 1M KV cache (`LUMA_KV_ELASTIC`): reserves CUDA virtual-memory KV granules upfront (invariant VRAM
    footprint) and maps unused granules contiguously onto the prefill/lent-tail slab during decode, reclaiming and
    growing back on demand up to full 1M context.
  - GPU1 idle prefill buffer lending (`LUMA_G1_LEND`): lends GPU1's idle prefill buffer between prompts to disjoint
    adaptive (or static) GPU1 experts and updates a GPU0 residency bitmask for `LUMA_LANE`.

## v1.1.2 - 2026-12-18

- DeepSeek decode: on the second GPU, a dual-K layer's two quantization-type pairs run on two streams at once
  (`LUMA_G1_SPLIT`) and each layer's route is awaited by a spinning kernel instead of a stream wait
  (`LUMA_G1_SPIN`); GPU0 queues its waits for the hyper-connection mixes and the second GPU ahead of the CPU's
  (`LUMA_WAIT_EARLY`). About 2% faster decode with two GPUs. Bit-identical outputs.

## v1.1.1 - 2026-12-17

- Decode: fuse the hyper-connection reduce/finish pair, the lookahead routing GEMVs, its top-k/prediction publication
  and the dual-K expert down-projection accumulation into five kernels, removing about 240 kernel launches per token.
  Bit-identical outputs.

## v1.1.0 - 2026-12-17

- DeepSeek prefill: fuse the `q_b` GEMM epilogue (f16 to f32, T16 post-transform, forward RoPE and bf16 packing) into one
  kernel writing bf16 `q`, read directly by the fast tensor-core attention kernel (`LUMA_PF_Q_BF16`, on; `0` restores
  the separate f32 passes). Bit-identical outputs.

## v1.0.2 - 2026-12-17

Documentation and repository release, no change to the CUDA build or to model outputs.

- Documentation restructured: a short README, a [documentation index](docs/README.md), a guide per model with files,
  download, run, memory, quality and speed sections, one [settings page](docs/settings.md) for every server option and
  environment variable, reference pages split out of `engine/README.md` (architecture, weight formats, API,
  development) and a [benchmarks page](docs/benchmarks.md).
- README: a link to the author's EXL3 2.25 bpw quants of DeepSeek V4.1 Flash 1214 on
  [Hugging Face](https://huggingface.co/joaosump).
- `tools/check_docs.py`: every `LUMA_*` / `QW_*` variable the engine reads is documented in `docs/settings.md` and
  every documented one is read, and every relative link and anchor in the Markdown files resolves.
- Continuous integration on GitHub Actions: the build and library tests without CUDA, the documentation check, and a
  compile-only build of the CUDA kernels for sm_86 and sm_120 (no GPU needed).
- Builds without the `cuda` feature compile again (`cargo build` and `cargo test --lib` failed on a CUDA-only call in
  `safetensors.rs`).
- `AGENTS.md`, `CONTRIBUTING.md`, `SECURITY.md`, issue templates for bugs and speed reports, and a pull request
  template.
- `luma-server --help` points to `docs/settings.md` and names Qwen4-35B-A3B; the Qwen4-35B-A3B chat template test
  reads the template from `QWEN4_JINJA` instead of a fixed path.

## v1.0.1 - 2026-12-17

Documentation release, no engine change.

- README: Qwen4-35B-A3B (Unsloth GGUF with its per-layer embedding table, the embedded MTP layer or RadixArk's DFlash2
  drafter), download and quick start.
- README: the DeepSeek V4.1 Flash 1214 release beside 1017; the Messages API for the Qwen models; the Qwen
  conversation cache on disk is no longer listed as missing.

## v1.0.0 - 2026-12-17

First public release of Luma: an inference engine and OpenAI / Anthropic compatible server for large
mixture-of-experts models on one or two consumer GPUs.

- **Tiered expert offloading:** frequently routed experts in GPU memory, most of the rest in a pinned RAM arena run
  by SIMD CPU kernels, the least used read from NVMe on demand; a second GPU can hold more experts.
- **Exact routing** by default; options that change which experts run are opt-in.
- **DeepSeek V4.1 Flash** (up to 1M tokens of context; EXL3, T16 and ggml expert formats mixed per expert) and
  **Qwen3.8-Flash-Next** (multi-token-prediction drafts with prompt lookup), detected from the model file.
- **Built for agents:** prompt caching across turns, conversations parked in host memory or on disk, tool calling,
  reasoning controls and image input; a live dashboard, a JSON metrics API and a chat playground.

Build from source with the CUDA Toolkit 13 and Rust; see the README. Development history before this release is not
part of this repository.
