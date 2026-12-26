# Architecture

How Luma runs a mixture-of-experts model on one workstation: where each expert lives, how decode and prefill use the
tiers, and how the server keeps conversations. Every tuning variable named here is listed with its default in
[settings](settings.md); the weight formats are in [formats](formats.md), the HTTP API in [api](api.md).

- [Overview](#overview)
- [DeepSeek V4.1 Flash: expert placement and tiers](#deepseek-v41-flash-expert-placement-and-tiers)
- [DeepSeek V4.1 Flash: prefill](#deepseek-v41-flash-prefill)
- [DeepSeek V4.1 Flash: serving](#deepseek-v41-flash-serving)
- [Qwen engine](#qwen-engine)

## Overview

```mermaid
flowchart TB
    client["OpenAI and Anthropic clients"] -->|HTTP| server["luma-server: scheduling and prompt cache"]
    server --> gpu["GPU: dense layers, routers, hot experts"]
    gpu -->|routing decisions| cpu["CPU: expert arena in pinned RAM"]
    cpu -->|read-ahead| nvme[("NVMe: cold experts")]
```

| Tier | Holds | Computed by |
|---|---|---|
| GPU memory | Dense layers, routers, the most frequently routed experts, the KV cache | CUDA kernels |
| Pinned RAM arena | Most of the remaining experts | SIMD CPU kernels |
| NVMe, through the page cache | DeepSeek V4.1 Flash's least used experts and its Engram tables | Read on demand, computed on the CPU |

- **Placement.** Experts are ranked by how often the router selects them on calibration traffic, and each tier is
  filled in rank order.
- **No host round trip per layer.** The GPU writes each layer's routing decisions to mapped host memory. CPU workers
  pick them up at once and return their results the same way.
- **Prefetching.** While the GPU computes a layer, the CPU predicts the next layer's experts and loads them into its
  caches, and read-ahead threads bring cold experts in from NVMe.
- **Adaptive placement.** Optionally (`LUMA_LEND`), GPU memory reserved for prefill is lent to experts between
  prompts; with `LUMA_LEND_ADAPT=1` they are picked from the conversation's recent routing, and `LUMA_LEND_RESELECT`
  picks them again every N decode steps (otherwise the lent set follows the expert ranking).
- **Long prompts.** Prefill runs in chunks. Shorter passes split the expert work between the GPU and the CPU, and
  experts that are not resident on the GPU are streamed through pinned staging buffers.
- **Conversation reuse.** Checkpoints along each prompt let a follow-up request resume from the longest shared
  prefix. Conversations displaced by others are parked in host memory, optionally on disk, and restored when they
  return.

DeepSeek V4.1 Flash decodes with the dense half on GPU0 and the routed experts on GPU0, GPU1 or the CPU, with a
sync-free per-layer handoff (`gpumodel.rs`, `handoff.rs`). The Qwen models run on one GPU with the same expert store,
CPU expert pool and handoff ([Qwen engine](#qwen-engine)). The source files named on this page are listed in the
[engine source layout](../engine/README.md#source-layout).

## DeepSeek V4.1 Flash: expert placement and tiers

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
files' counts summed (unreadable files skipped; ties keep `--rank`'s order), so the placement follows measured usage;
the load log's `expert order` line gives the picks counted. A different placement can change outputs at rounding level
(an expert's GPU and CPU kernels differ). `LUMA_ROUTE_TRACE=PREFIX` appends every decode handoff to `PREFIX.dec`
(`[u64 unix ns][u8 layer][u8 tokens][tokens * top_k u16 picks]`) and every prefill pass's tokens per expert to
`PREFIX.pre` (`[u64 unix ns][u8 layer][u16 tokens][n_experts u16 counts]`).

### Arena loading

The arena is loaded with O_DIRECT by default, which handles every GGUF shard without duplicating the arena's bytes in
the page cache; `LUMA_ARENA_MMAP=1` restores mmap loading. `LUMA_ARENA_HASH=1` prints the whole arena's SHA-256 after
loading (outside the reported load time) to compare the two loaders. Before the arena is allocated the model files'
pages are dropped (the GGUF / HF shards and Engram tables, the `LUMA_DENSE_EXL3` checkpoint): MADV_DONTNEED on the
read-only mappings, then POSIX_FADV_DONTNEED; later reads fault them back in from the files. Weights only the GPU
computes with have no copy in RAM either: the routers and hyper-connection matrices are read once, to be uploaded, and
the image encoder's (0.9 GB) come from the page cache, or the disk, when an image arrives. The load log's `drop cache` lines give the page cache, MemAvailable and RssFile before and after;
`LUMA_DROP_CACHE=0` keeps the pages. `LUMA_DROP_CACHE_DIRS=DIR[:DIR...]` also drops the pages of every file under those
directories (POSIX_FADV_DONTNEED, no root needed): another model's files, cached while it ran, otherwise fill the RAM
the arena needs, and reclaiming them while it is populated costs time and most of its huge pages (measured after a
Qwen run: 7-44 of 110 GB on huge pages, the arena in 36-37 s instead of 25).

The load overlaps its steps: the `LUMA_DENSE_EXL3` checkpoint is read ahead (on the read-ahead helpers below) from
before the CUDA set-up; GPU0's expert store is read by O_DIRECT in 512 MiB pinned batches (`LUMA_DIRECT_THREADS`
readers, default 16, as the arena's), each batch's copies and repacks queued while the next is read; the page cache
drops run during that upload; the arena's memory is populated and pinned on a helper thread while its reads fill it.
The bytes loaded are the same (`LUMA_ARENA_HASH=1` also prints GPU0's store SHA-256). `LUMA_LOAD_SERIAL=1` restores
the serial order (store copied from the mapping one matrix at a time, arena pinned before its reads). Measured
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
same outputs. The buffers and the tail are carved from one slab, sized by a dry run of the same allocations
(`Gpu::with_carve`; `LUMA_LEND_SLAB=0` frees and allocates the buffers per prompt instead), so a prompt takes the VRAM
back in ~0.1 ms; the upload's enqueues are fed
`LUMA_LEND_FEED` (256) per step behind the step; `LUMA_LEND_MARGIN_MB` (64) of the slab stays free. The prefill
buffers include the indexer's top-k scratch for a pass's rows, which grows with the context (largest at 1M tokens);
decode keeps its own one-row scratch, so the tail borrows prefill's between prompts. An image's vision tower is carved
from the same slab: the tail is switched off and the prefill buffers taken back first, so an image needs no VRAM beyond
the expert budget.

- `LUMA_LEND_ADAPT=1` picks each turn's tail from the conversation's recent routing: every decode pick (counted by the
  CPU worker) and every prefill pass's tokens per expert (`LUMA_LEND_PREFILL=0`: decode picks only), by each expert's
  share of its layer's recent picks, halved at every pick.
- `LUMA_LEND_RESELECT=N` (default 0 = never) re-picks it after N decode steps with it on (long generations).
- `LUMA_LEND_EXTRA_MB=N` grows the slab by N MB taken from the base store (measured: no gain at 2,048 / 4,096).
- `LUMA_LEND_SWAP=1` (experimental): a re-pick uploads only the experts that change, with the tail kept on; they are
  switched in at `LUMA_LEND_ON`'s step after the re-pick (the upload waited for if not done), as after a short prompt,
  so the outputs do not depend on how fast the upload went.
- `LUMA_TRADE=N` (default 0 = off): at each of these re-picks up to N experts of the GPU stores change places with
  experts of the same types in RAM, by a long average of the decode picks (half-life 1,024 tokens). The store's experts
  have no second copy in RAM: the leaving one is read from the model file into spare room behind the arena first, and
  copied into the entering one's place once that is on the GPU (`gpumodel/trade.rs`). Counted in tokens, so the same
  requests give the same outputs.
- `LUMA_LEND_KEEP=N` (default 0 = off, at most the prefill chunk): a prompt of at most N new tokens (no image) keeps
  the tail on, taking its prefill buffers, sized to its rows and context, from the end of the tail's region only (on
  GPU1 too, `LUMA_G1_KEEP`).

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
the last layer waits for everything; prefill stays immediate. After dsx's `DSX_DEFER`
(KTransformers, SOSP '25). Changes outputs. Measured on one RTX 3090 with the dsx-t16 model (KL / top-1 / perplexity
on the decode path; decode tok/s):

| R | KL / top-1 / ppl | agentic decode | 3K-prompt decode |
|---|---|---:|---:|
| off | 0.1889 / 81.43% / 9.59 | 32.4 | 40.5 |
| 3 | 0.2221 / 79.74% / 9.61 | 37.9 | 46.8 |
| 2 | 0.2588 / 78.18% / 9.78 | 37.8 | 48.7 |

### GPU lane

Opt-in (`LUMA_LANE=1`; off by default, and then the old path; decode, one slot, an arena; not with
`LUMA_DEFER`): beside the CPU's forward, GPU0 computes the gate / up of the last few 256-blocks of h of the CPU's last
expert (its lowest-ranked pick, if it is an EXL3 expert in the arena), reading the weights from the pinned arena over
PCIe with the CPU kernel's arithmetic (`t16.cuh` `lane_*`: the same input Hadamard and int8 rounding, the same
tile order and int32 sums, round-to-nearest float ops in the CPU's order). The CPU worker publishes the plan once it
has the route; the CPU skips those blocks' gate / up, finishes them from GPU0's raw outputs (output Hadamard, svh,
SwiGLU, bf16, the down's input) and does that expert's down in a second pass after the other experts', each unit
still adding the experts in their order: the same outputs bit for bit. `LUMA_LANE_CHECK=1` computes the blocks on both
sides, uses the CPU's and prints how many of GPU0's raw outputs differ.

GPU0 reads at PCIe speed (~27 GB/s on the 3090's Gen4 link, ~31 us a block) and its reads take DRAM bandwidth from the
CPU (88 GB/s together against 79 for the CPU alone), so the lane stays small: `LUMA_LANE_BLOCKS` gives the blocks by
the call's CPU expert count, the last entry for larger counts (default `0,0,2,4,7,11,14`; `0,0,2,4,7,9` without
`LUMA_LANE_SPAN2`). When the blocks exceed one expert, `LUMA_LANE_SPAN2` spans a second arena expert. The lane's later
refinements (`LUMA_LANE_DPLAN`, `LUMA_LANE_SPAN2`, `LUMA_LANE_GEMV_OPT`, `LUMA_LANE_DSPLIT`) each have a `=0` that
restores the earlier lane path, bit-exact.

### Drafts from the conversation

Agents repeat themselves: code they edit, names, tool output they quote. Where the last tokens of a reply occurred
earlier in the conversation, the server drafts what followed them there (`server/draft.rs`) and feeds up to 4 tokens, the
last one and the drafts, in one pass (`gpumodel/pass.rs`) instead of one step each (`LUMA_DRAFT`, default on; one slot,
the EXL3 6-bit dense half). Even a short prompt can use drafts: each row attends only to its own prefix.

- **Exact.** Every row of a pass is computed as its own step computes it: the same values summed in the same order, so
  the same bits; the weights are read once for all rows, as is a CPU expert two tokens share. Each row's logits go through
  the request's own sampling (the same random draws, penalties and stop conditions), and the pass keeps the tokens up to
  the first draft that differs from the token picked: a reply is the one that single steps give, right drafts or wrong.
  With GPU top-k or nucleus sampling each row runs the step's extraction kernels. A tie or a nucleus too large
  for the shortlist downloads just that row's logits and samples without spending an extra random draw.
- **Memory.** A pass uses the slot's decode scratch, not the prefill buffers lent to experts. Its four rows of sparse
  attention need at most 20 tiles each. The EXL3 partial sums and final logits reuse those tiles at different times;
  the indexer's scores, candidate masks and top-k scratch go after them because selection can overlap attention.
  Activations and temporary KV rows use the space left there or the one-token score buffer, whichever is larger.
  The pass's host staging shares the pinned Engram allocation.
- **Undo.** What the dropped tokens wrote is taken back: the KV window's slots (saved in scratch), the compressed rows
  and index keys (counts), a pair compressor's half, the Engram history. Their picks do not count toward the adaptive tail,
  whose switch-ins and re-picks follow tokens, not passes: a pass ends before the next one.
- **Which drafts.** The server looks back from previous occurrences of the newest token and copies the longest match.
  A one-token match votes only if no longer match is found. Each
  drafted token is judged by its match length and by how many of those places agree on it; how often such drafts were
  right, and what a pass costs next to a step, are learned while serving, and only drafts that pay are sent.

### Drafts from the model's draft layers

DeepSeek's checkpoint has a draft model of its own, DSpark (`mtp.*`; `dspark.rs` is its CPU reference): three stages with a
window of 128 tokens and 128 experts each, which read what layers 37-39 take in and guess several tokens at once. With
`LUMA_DSPARK` the server runs it (`gpumodel/dspark.rs`, `kernels/sm120a.cu`) beside the drafts copied from the
conversation.

- **Only guesses.** The passes above check them, so replies stay the ones single steps give, whatever the draft model
  computes. It can therefore be cut down freely: a pack keeps the experts and the tokens that matter most, its experts at 2
  bits, the rest at 4 ([formats](formats.md#dspark-draft-model)). The tokens it can guess follow the conversation: at each
  request, words of the prompt it does not know replace the least frequent of those it does.
- **The request's draws.** A request that samples from the whole vocabulary at temperature 1 takes the token whose stretch of
  [0, 1), in the order of token ids, holds its next random number, and that number is known beforehand. Where it falls within the
  draft model's own stretches tells how likely the guess is far better than the guess's probability, so fewer wrong and more right
  guesses are sent (`Guess::drawn`).
- **Tensor cores on both sides.** Activations are cut into two MXFP4 columns, the values and what the first cut leaves of
  them, and multiplied on the FP4 tensor cores of compute capability 12.0; the 2-bit weights are expanded to MXFP4 in
  registers. A call takes 0.7 ms on an RTX 5090.
- **When it is asked.** Before each pass the copied drafts are looked up. The draft model is asked as well where that has
  paid lately, by how likely the first copied token is and by the conversation's last token, and now and then where it has
  not. How often a guess is right is learned by its place and the probability it came with. The two sources are judged
  together: a token both name is surer than either makes it, one the other contradicts less sure. The drafts that promise
  the most tokens for the time are sent.
- **What it reads** is kept from every step, pass and prompt end (the last 128 rows), and enters its key and value rings
  when it is next asked, or when 8 rows wait.

### Route bias

`LUMA_ROUTE_BIAS=X` adds a selection bonus X to GPU-resident experts in the router's top-k, steering picks toward
VRAM. It changes the model's routing (logged at load); off by default.

### Decode details

- **CPU worker.** The CPU expert worker spins `LUMA_WORKER_SPIN_MS` (50) for the next layer's route, then polls every
  millisecond. Its activations are quantized with AVX-512 where available (`LUMA_QACT_512`), and EXL3 activations are
  prepared directly in AVX-512 (`LUMA_M1K_PREP`).
- **CPU placement.** The CPU expert pool (`LUMA_POOL_CPUS`, `LUMA_CPU_THREADS`), the thread issuing GPU work
  (`LUMA_MAIN_CPU`), the worker's coordinator (`LUMA_WORKER_CPU`), the helpers (`LUMA_AUX_CPUS`, `LUMA_COLD_CPUS`,
  `LUMA_PREFILL_PIN_CPUS`, `LUMA_SAMPLE_CPUS`) and the whole set (`LUMA_ALL_CPUS`) are pinned to fixed CPUs. The
  defaults suit a 16-core / 32-thread CPU and fall back within the process's `sched_getaffinity` mask on smaller or
  cgroup-restricted hosts ([settings](settings.md#cpu-placement)).
- **Exchange and step.** The decode tail and router are fused, the expert exchange is zero-copy, and the argmax and
  step slice run in one pass (`LUMA_FUSE_TAIL`, `LUMA_ROUTER_FUSE`, `LUMA_XCH_ZCOPY`, `LUMA_STEP_OPT`; bit-exact).
  On sm_90 and later the two layer tails (the streams' update after the attention, and after the experts) run over a
  cluster of eight blocks a token, and the second is launched while the experts still run: it holds all it needs but
  their sums, waits for GPU1's flag and the CPU's itself, and reads the sums the moment they are there.
- **Indexer.** Decode's index layers score only the candidate blocks' keys (`LUMA_IDX_CAND`), `LUMA_IDX_QP` query
  pairs per scoring block, with the query chain on the main stream right after qr (`LUMA_IDX_QFIRST`); dedicated
  single-token scoring and fused indexer / compressor kernels (`LUMA_IDX_OPT`, `LUMA_IDX_FUSE`) are bit-exact.
- **GPU1's experts.** GPU1 waits for each layer's route in a kernel spinning on the handoff flag (`LUMA_G1_SPIN`)
  rather than a stream wait. The kernel copies the picks and the experts' input over, so that the expert kernels behind
  it read nothing from host memory. On dual-K EXL3 layers (`1.5`–`3`-bit),
  `LUMA_DUAL_K_FUSE` fuses both quantization-type pairs into a single 5-kernel pass on both GPU0 and GPU1 (accumulating
  primary and secondary sums in the two-pass order, bit-exact), removing the second GPU1 stream, its `GPU1B` wait and
  one host-memory row read.
  When dual-K fusion is disabled or a layer uses unsupported types, the two type pairs run on GPU1's two streams at
  once, each summed into its own row of the exchange slot and raising its own flag; GPU0's combine adds the two rows
  in the order the one-stream path adds them (`LUMA_G1_SPLIT`). GPU0 queues its waits for the hyper-connection mixes
  and GPU1 ahead of the CPU's (`LUMA_WAIT_EARLY`). All are bit-exact.
- **L2 prefetch.** While GPU0 waits for the CPU, the next layer's attention weights are pulled into L2 with real loads
  on a low-priority stream of their own (`LUMA_L2PF_LD`, on GPUs with at least 64 MB of L2; `=0` uses `cp.async.bulk`
  prefetch hints); bit-exact.
- **Sampling on the GPU.** With sampled `top_k` up to 128 and no penalties or logprobs, the top-128 logits are taken on
  the GPU (`LUMA_GPU_TOPK`); with `top_k = 0`, full-vocabulary and nucleus sampling run there too (`LUMA_GPU_SAMPLE`).
- **Old paths.** `LUMA_SYNC_MOE`, `LUMA_MOE_DEVICE` and `LUMA_OLD_MOE` restore the host-synchronous and GGUF-block
  expert paths, for comparison ([settings](settings.md#debug)).

## DeepSeek V4.1 Flash: prefill

Prompts are prefilled in chunks (`--chunk`, default 4096): the encoder for every token, the decoder's dependency cone,
grouped expert GEMMs, in passes of `LUMA_PREFILL_SUB` rows (default 2048, at most the chunk; the buffers are sized by
it; a multiple of 4 with int8 prefill on). The decoder layers keep only a 128-token window of their own and take their
long-range KV and index keys from layer 20, so skipping the decoder for older prompt tokens gives the same caches as
decoding token by token (`gpumodel/prefill.rs`). The dense projections run on int8 rows by default
(`LUMA_PREFILL_I8=0` off; measured: a 64K prompt 44.5 -> 38 s, held-out KL unchanged); `LUMA_PREFILL_I8_SKIP=qb,ob,eng`
keeps those of q_b, o_b and the Engram projection (any of them) in f16, which changes outputs.

- Streamed experts are copied into a ring of up to 16 staging slots (the two staging buffers and the attention output
  buffer, dead while the experts run; no extra VRAM; `LUMA_PREFILL_STAGES`, 2..16, default 16), so the copies run ahead
  through few-token experts. Pinned staging helpers (`LUMA_PREFILL_PIN`, default on; on `LUMA_PREFILL_PIN_CPUS`) feed
  them. File-tier experts go through pinned slots (`LUMA_PREFILL_PIN_CACHE`, `_PIN_MB`, `_PIN_THREADS`, `_PIN_IO`);
  pages already cached are copied from the mapping. A layer that waits longer than `LUMA_SLOW_LAYER_MS` for its
  file-tier experts logs a warning.
- Hybrid prefill (default on with an arena; `LUMA_HYBRID=0` off): for passes of up to `LUMA_HYBRID_MAX` (4096) tokens
  the CPU takes the arena experts with the fewest tokens while the GPU streams the rest over PCIe, balanced with
  `LUMA_HYBRID_CPU_GBS` (50), `LUMA_HYBRID_GPU_GBS` (21) and `LUMA_HYBRID_TOK_US` (CPU cost per token and expert, 20);
  `LUMA_HYBRID_LOG=1` prints per-layer timings. Results differ from the all-GPU path at the level of decode's CPU
  experts (int8 activations). The CPU works on its own rows only (`LUMA_HYBRID_ROWS`, default on): x is gathered for
  them after the routing and their sum is added back to them, instead of every row both ways over PCIe.
- Host stalls are kept off the GPU's path, with the same outputs: the router runs before the shared expert and its
  routing comes back through pinned memory while the shared expert runs, so the host plans the experts meanwhile
  (`LUMA_ROUTE_EARLY`, default on); a chunk's position and window tables are made on the GPU, and its embedding rows (each
  distinct token's once, as stored, for a text prompt and an f16 table) go up through pinned buffers with no stream syncs
  (`LUMA_EMBED_PIN`, default on, chunks of at least 1,024 tokens). The pinned buffer holds the index and up to
  8,192 f32 or 16,384 f16 rows. Larger transfers refill it in slices. An Engram gather carries only the preceding
  n-gram overlap into a new chunk, without copying the entire context. The hc mixes' dots
  run 12 tokens x 12 mixes per block (`hc_dots_t12m12`; `LUMA_HC_DOTS_T=1` one token per block, as before).
- Longer chunks (`LUMA_PF_CHUNK_ADAPT`, off by default) amortize the streamed experts over more tokens. They fit in the same
  VRAM because a text chunk's streams are kept as bf16 (`LUMA_PF_H_BF16`) and the second GPU takes the chunk in batches of
  rows (`LUMA_PF_G1_ROWS`), each started once the router has seen it, beside the first GPU's attention over later rows
  (`LUMA_PF_G1_EARLY`). How long a chunk may be depends on the position it reaches, as the KV cache and the indexer's scores
  take VRAM with the context: chunks are planned for it, and their buffers carved again where it changes
  (`gpumodel/chunks.rs`). GPU0's arithmetic is then the limit rather than PCIe, which is what `LUMA_PF_M1_I8` addresses:
  EXL3 products on the int8 tensor cores (`kernels/pf_m1_i8.cuh`).
- A long first chunk's Engram rows take longer to read than the layers before the first Engram layer to compute, and only the
  first chunk waits for them (a later chunk's are read during the one before it). So its first 14,336 rows run ahead
  (`LUMA_PF_RUN_AHEAD`): their Engram rows are read first, and they go through the next layers alone while the others' are
  read. The other rows then follow through the same layers, and from there on the chunk is one again. A prompt resumed at a
  mid-prompt checkpoint starts with a chunk in one piece, as the prompt that left the checkpoint ran it.
- The first prompt's one-time costs are paid at load (`LUMA_WARM`, default on; 0 at first use, as before), without
  running the model on any token, so no state, pick count or statistic moves: the pinned staging and the pinned chunk
  inputs are made, and the GEMM library's handles and kernels are loaded by a product of
  every shape a pass multiplies, at pass rows 1, 2, 4, .. and `LUMA_PREFILL_SUB`, on prefill buffers every pass writes
  before reading. The load log has one `warm-up at load` line with its cost.
- Further prefill fusions are on by default and bit-exact, each with a `=0` switch listed in
  [settings](settings.md#deepseek-v41-flash): fused routed-expert prologues and epilogues and once-per-layer dense
  dequantization (`LUMA_PF_MOE_FUSE`, `LUMA_PF_ONCE_DQ`), a two-slot pinned Engram ring and GPU-filled indexer
  positions (`LUMA_PF_ENGRAM_RING`, `LUMA_PF_IDX_CLEAN`), the first Engram layer's scales packed in RAM at load
  (`LUMA_ENGRAM_SCALE_PACK`) and Engram rows read by O_DIRECT and sent as BF16 (`LUMA_PF_ENGRAM_ODIRECT`, `LUMA_PF_ENGRAM_BF16`), GPU1 input transfers overlapped
  and CPU MoE batching (`LUMA_PF_SHIP_OVERLAP`, `LUMA_PF_CPU_BATCH`), the next expert dequantized ahead and parallel
  gate / up streams (`LUMA_PREFILL_DQ_AHEAD`, `LUMA_PREFILL_GU_PAR`).

## DeepSeek V4.1 Flash: serving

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

With chunks sized to each prompt (`LUMA_PF_CHUNK_ADAPT`), two prompts cut a shared document at different places, and that
guarantee cannot hold. A prefill then keeps `LUMA_MID_CKPT_MAX` of its real chunk ends spread over the prompt, and a later
prompt resumes at the furthest one it shares, whatever its own chunks would be. Its values differ from a cold prefill's by
rounding, as after any resume at an earlier prompt's end.

With `--slots N` several requests decode together; while a prompt is prefilled, the decode rounds between its chunks
take `LUMA_DECODE_SHARE` (default 0.5) of the chunk's time, so a long prompt slows the other conversations instead of
stopping them.

### Disk tier

Off unless `LUMA_KV_DISK_DIR` is set (`server/kvdisk.rs`): parked conversations and their checkpoints also live on
disk, one checksummed file each, and survive restarts. RAM stays the first tier: conversations past
`LUMA_PARK_SLOTS` / `LUMA_PARK_GB` move to disk instead of being dropped, and a prompt that resumes one reads it back.
After `LUMA_KV_IDLE_S` (5) idle seconds, and at shutdown, the live conversation and the parked ones only in RAM are
written (a request arriving stops the write). `LUMA_KV_DISK_GB` (64) is the budget, least recently used first, keeping
2% of the file system (at most 16 GB) free. Files are used only by a process with the same fingerprint (a version of
the states, `STATES`, the arguments and LUMA_* variables that can change one, the files those name, the GPUs and cuBLAS
release, the model, Engram, tokenizer, vision and rank files): a changed option starts cold and the old files are evicted
first; the startup log summarizes such files in one line. A new build reads the last one's files, so a change after which
the same tokens give another state (a kernel that rounds differently, a default) has to raise `STATES`. I/O uses O_DIRECT, so the files do not evict the model's page
cache.

### Lifecycle

This applies to both model families. The listener is bound before the model loads. Until it is ready chat
completions, messages and responses answer 503 with `Retry-After` (llama.cpp's `unavailable_error`; Anthropic's
`overloaded_error`), and `/health` answers 503 `{"status": "loading"}` (200 `ok` once ready, so `curl -f` health
checks wait); token counting, `/tokenize`, `/detokenize` and `/apply-template` work meanwhile. SIGTERM / SIGINT stop
admitting (503, `/health` `draining`; queued requests are refused), let the running request finish for up to
`LUMA_DRAIN_S` (30) seconds (past it it ends with an error), then write the conversation cache to disk and exit; a
second signal exits at once. A prefill whose client left stops at the next chunk when the next queued request does not
continue its prompt past the tokens done (with nothing queued it goes on: a retry resumes from its end), and so does
any prefill at the drain deadline. DeepSeek V4.1's state goes back to the last checkpoint or snapshot; Qwen3.8's keeps
the chunks done as its live state (`--snapshots` the prompt overwrote are dropped).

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
equals the weight edit W - s r r^T W on every matrix writing y. Missing names leave a site unchanged. An optional
`NAME.range`, F32 [low, high], is a range of v . y left alone (`ablate_part`): with x = v . y, x - clamp(x, low, high) takes
the place of x, so a range of [0, 0] is the plain edit. A request body's
`"ablate": true | false` ([api](api.md#request-extras)) turns it on or off for that request's prefill and decode;
without the field `LUMA_ABLATE_DEFAULT` (1 = on) decides. Off, no ablation kernel runs: the unablated model's outputs.
The cache keeps the two apart (an unablated request's cache key is tagged at token 0, so a state computed the other way
is never resumed). Without `LUMA_ABLATE` the field is ignored. It does not combine with `LUMA_DEFER` (the deferred
experts' sums bypass the FFN output it ablates): the engine refuses the pair. The Qwen engine's form is described
[below](#ablation-1).

## Qwen engine

Qwen3.8-Flash-Next and Qwen4-35B-A3B are both GGUF architecture `qwen4exp`: a hyper-connection residual (4 streams),
gated-delta-net (GDN) layers and full-attention layers with the QSA block indexer, a 512-expert MoE with a gated
shared expert, and a per-layer n-gram embedding (PLE). The math follows llama.cpp's `qwen4exp`. Model guides:
[Qwen3.8-Flash-Next](models/qwen3.8-flash-next.md), [Qwen4-35B-A3B](models/qwen4-35b-a3b.md).

`luma-server --model <Qwen GGUF, first shard>` serves the Qwen family when the GGUF's `general.architecture` is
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
  the rest of the context. A thinking-budget wrap-up or a forced call sends a second `generate` whose prompt is the
  first one plus everything generated plus the closing text, so it resumes from the live state.
- A forced `tool_choice` opens its call after the thinking; a token repeated 256 times ends the reply; `stop` cuts the
  answer (`content`) only, as in Strata: a stop string written while thinking stays in `reasoning_content`.
- `temperature` must be in [0, 2], `top_p` in (0, 1], `presence_penalty` in [-2, 2] (deepseek-recipe's ranges for the
  DeepSeek path), else 400.
- The context check keeps the engine's 9-token margin: a prompt that leaves 9 or fewer free positions is refused up
  front (the engine needs prompt + 9 < context).
- `/v1/chat/completions`, `/v1/messages` (Anthropic Messages API, streaming and non-streaming, including `thinking`
  blocks, tool use, vision, `stop_sequences`, and `cache_read_input_tokens`) and `/v1/messages/count_tokens` are served
  for this family; `/v1/responses` answers 400. `response_format` supports `text` and `json_object` (constrained
  `json_schema` answers 400).
- Images need `--mmproj` and `--vision-encoder` (else 400). The encoder (Strata's `strata-vision`) runs as a separate
  process; an image (a data URL or base64) is normalized (JPEG, PNG, BMP and GIF pass through, anything else becomes
  PNG), hashed, encoded, and its rows cached by that hash, so a conversation that sends its pictures again with every
  turn encodes each once. `--vision-devices` sets the encoder process's `CUDA_VISIBLE_DEVICES`, so it can run on
  another GPU and leave the model's VRAM to experts.
- Not ported from Strata: logprobs, logit_bias, constrained JSON schema grammar, reasoning-loop recovery.
- The tokenizer keeps the text of earlier prompts' stretches between special tokens with their ids
  (`QW_TOK_CACHE_MB`; DeepSeek: `LUMA_TOK_CACHE_MB`), so a conversation's next turn tokenizes only its new messages; the same ids.

### Decode

The engine is `qwen::serve` (`src/qwen/serve.rs`, `impl Engine` over `qwen::gpu::QwenGpu`, built by `qwen_engine()` in
`src/bin/server.rs`): batched prefill, then decode with the request's `Picker` (temperature, top_p, top_k,
presence_penalty, seed), with speculative decoding when a drafter is loaded (below; the output equals plain decoding).

- **Dense weights** stay in VRAM: Q6_K as 6-bit planes, Q8_0 repacked, F32 as BF16 when exactly representable, BF16
  as shipped; matrices that share an input are concatenated into one GEMV ([formats](formats.md#qwen-models)). The
  dense GEMVs run on fp16 tensor cores by default (`QW_DENSE_MMA`; changes outputs against the f32 CUDA-core kernels);
  `QW_FEW_MMA` and `QW_MIX_MMA` cover the GEMVs under 2,048 rows and the hc mixers.
- **Each token is one CUDA graph** (`--no-graphs`: kernel by kernel), captured per attention mode.
- **Routed experts** (`qwen/hybrid.rs`): every expert in a pinned host arena, the hottest in a VRAM store
  (`--expert-gb`, ranked by `--expert-profile`, Strata's `expert-profile.bin`), the rest computed by a CPU worker on
  the CPU expert pool (`--cpu-threads`). Per layer the GPU publishes h and the route into mapped host memory, runs its
  resident picks and the shared expert, then waits on the worker's sequence number before the combine: no host sync.
  `--exact` is the oracle path: every expert read zero-copy from pinned RAM by exact f32 kernels.
- **Lookahead** (`QW_PREFETCH`, default on): between layers the CPU worker applies the next layer's router to this
  layer's h and loads the predicted experts it would compute into the pool's caches while the GPU runs the next
  layer's attention. Only cache contents change (`QW_PREFETCH_TOP`, `_MAX`, `_ROUTER`).
- **Adaptive expert tier** (`--tier`, `qwen/tier.rs`, after Strata's): the store follows the text. Every committed
  position's picks count for their expert; at each boundary (a multiple of the epoch) the most-counted non-resident
  experts of a layer replace its least-counted resident ones when they lead by enough, and the counts decay. Which
  experts serve a row is a function of the row's position alone, the same for plain decoding and every speculative
  window split, so the tier does not make speculative output differ from plain output. The incoming experts are copied
  from the arena on a background stream.
- **Elastic attention caches** (`--kv-floor`, `qwen/elastic.rs`): the full-attention layers' K / V cells and indexer
  keys are reserved address space with only the positions in use mapped; the VRAM of the rest holds more experts. A
  sequence that needs more cells takes granules from the reserve's coldest end (those experts go back to the CPU) and
  gives them back later. At the full context the store's budget is what the full caches leave, so a short sequence
  runs with more experts and a full one exactly as before. `--kv-int8` stores the KV cache in int8 with row scales.
- **Prefill-buffer extension** (`QW_EXT=1`, off by default): between prompts the batched prefill's buffers hold the
  next experts of the load's ranking (measured: verify rounds 3.6% faster at a 3.8K prompt, decode ~2.5% slower at
  119K).
- **Loading.** The load's parallel copies use `--load-threads` threads.
- **Kernel switches.** Most decode kernel optimizations (expert kernels, mixer kernels, attention, top-k and picker,
  input staging, tier selection) have a `=0` switch that restores the earlier kernel with the same outputs; they are
  listed in [settings](settings.md#qwen).

### Speculative decoding

A round (`qwen/spec.rs`, Strata v0.2.12's): the drafter proposes tokens from the main model's last rows; the window
`[x, d_0 .. d_{T-2}]` goes through the main model in one T-row verify forward; row t's pick (greedy, or Strata's
sampler chain with the draw keyed by the row's position) is the token at p + t + 1; the longest prefix of drafts equal
to the picks is accepted, so the text equals non-speculative decoding with the same sampling. The window size comes from
Strata's cost rule: the window of the best expected tokens per millisecond of measured round time. Each request's rule
starts from the round times the server's earlier requests measured, per context bucket (`QW_COST_LEARN=0`: fixed
times). Prompt lookup adds windows drafted from where the context's last tokens repeat earlier.

| Drafter | Option | Model |
|---|---|---|
| MTP draft layer in Strata's format (`mtp/rt`), on a draft vocabulary | `--mtp DIR --mtp-draft-vocab FILE` | Qwen3.8-Flash-Next |
| The model's own MTP layer (`blk.40` of the GGUF) | `--mtp embedded` | Qwen4-35B-A3B |
| RadixArk's DFlash2 block drafter | `--dflash DIR` | Qwen4-35B-A3B |

DFlash2 (`qwen/dflash2.rs`): one forward over a block of 8 rows proposes the 7 tokens after the last emitted token.
Its 5 layers attend to features taken from 5 of the target's layers, kept in a ring of the last 2,048 positions;
the target's head scores the proposal rows and a candidate selector picks the draft path. A round's draft is one CUDA
graph. Its large matrices are quantized to Q8_0 at load (`QW_DF2_Q8`; `0` keeps BF16). The MTP drafter runs on CUDA
graphs (`LUMA_MTP_GRAPHS`), and its prefill batches on tensor cores (`QW_MTP_BATCH`).

### Prefill

The batched prefill (`qwen/prefill.rs`) runs the prompt in chunks of up to `QW_PREFILL_CHUNK` tokens, each layer over
the whole chunk in passes of rows; the routed experts' weights go over PCIe once per chunk and layer, and part of them
run on the CPU (`QW_PREFILL_CPU`, split by measured costs). Dense projections are f16 cuBLAS GEMMs on weights
dequantized per layer; the next layer's are dequantized on an aux stream under the current layer's experts
(`QW_PREFILL_DQ_SIDE`, keeping at least `QW_PREFILL_DQ_RING_MIN` ring slots beside that second set). Activation
quantization, int8 tiling and attention grouping are set by `QW_PREFILL_AQ`, `QW_PREFILL_I8` and `QW_PREFILL_ATTN`;
`QW_PREFILL_HCF`, `QW_PREFILL_MIX16` and `QW_PREFILL_QSA` select fused or exact variants of the hc posts, the mixers'
out step and the QSA selection. `QW_FEED_HEAD=1` also runs the head on the last token of a prompt part that ends at
a message boundary (whose logits nothing reads).

Prompts take one of three plans by length: short ones run in the prefill's own buffers; mid-size ones
(`QW_PREFILL_MID_MIN`, 3,072 tokens, up to `QW_PREFILL_LEND_MIN`, 8,192) and long ones borrow VRAM from the expert
store's coldest slots (`QW_PREFILL_LEND_GB` of it, whose experts are also kept in the arena), in larger chunks and
passes (the long plan: chunks of 32,768 tokens). With elastic caches, a long prompt carves its buffers from free
reserve granules first (`QW_PREFILL_RES`), so no expert slot is borrowed. Qwen4-35B-A3B's EXL3 routed experts run as
grouped tensor-core products (`QW_PF_M1G`, default on; `0` the per-expert path, other rounding). `QW_PREFILL=0` feeds
prompts token by token (the `luma` tools).

The first requests' one-time costs are paid at load (`QW_WARM`, default on): the expert reserve, the prefill buffers
and plans, the CPU shares' pools, the GEMM library's kernels, every verify window's graph and the drafter's; the same
outputs.

### Prefix cache

The recurrent state (GDN conv and delta-rule states, PLE conv history, ~118 MB) cannot be rewound, so the cache keeps
whole snapshots of it, each tagged with the tokens it has seen, taken at the prompt's last message boundary (or the end
of a raw completion prompt). Snapshots live in pinned host memory (`--snapshots`, ~118 MB each). A cold prompt whose
first message (a chat's system prompt and tool schemas) ends 2,048 or more tokens in also leaves a head snapshot there
(`QW_HEAD_SNAP`), kept and parked like a conversation's last, so another conversation that opens the same way (a new
agent session, another subagent of the same kind) resumes after it instead of reading the system prompt again; such a
prompt's prefill splits at that boundary, as a later turn's does at its own.

A prompt read on the batched prefill's long-prompt plan (`QW_PREFILL_LEND_MIN` tokens or more, in chunks of
`QW_PREFILL_LEND_CHUNK`) also leaves mid snapshots (`QW_MID_SNAP`) at up to three of its chunk ends (the last ones
`QW_MID_SNAP_MIN` or more before its end), so a conversation that shares only that much of it (the same document,
another question) resumes there. A feed that starts a cold prompt's segment (from its start, or from its head
snapshot) runs its first chunk `QW_PREFILL_FIRST_CHUNK` tokens long when `QW_MID_SNAP_MIN` or more follow it, then
chunks of `QW_PREFILL_LEND_CHUNK` from there, so its chunk ends (and mid snapshots) sit at 16,384, 49,152, 81,920, ...
tokens into it by default, and a new conversation that shares as little as the first 16K of a long prompt resumes.
Such a resume gives the same values as a cold prefill, bit for bit: a mid snapshot is used only when a cold prefill of
the new prompt splits its feeds at the same positions below it and reaches it at a chunk end of the same layout, and
the rest of that feed then goes on in the same chunks and passes on that plan, however short. Mid snapshots take free
`--snapshots` slots or each other's, and are the first replaced.

A request resumes from the longest snapshot (or the live state) its prompt extends, else from an empty sequence, and
the reported `cached_tokens` is that length. When another conversation is about to overwrite a kept one's
attention-cache rows, they are parked in the `--park-gb` arena (~17 KB a position) and written back when it resumes.
The conversation's shorter snapshots whose rows those hold (its mid snapshots, earlier turns) share them
(`QW_PARK_SHARE`): a later prompt resumes from one by writing back the first of them, so a short unrelated request
between two prompts on the same document leaves its mid snapshots usable. The MTP drafter's ring is parked with them
(`QW_PARK_MTP_TRIM` trims short conversations' share). A snapshot's GDN states are copied to host memory on a copy
stream beside the next pass (`QW_SNAP_ASYNC`), and the first token of a reply is streamed before the end-of-prompt
work (`QW_FIRST_EARLY`); both keep the same bytes and tokens.

### Disk cache

`QW_KV_DISK_DIR` (falling back to `LUMA_KV_DISK_DIR`; `QW_KV_DISK_GB`, `QW_KV_IDLE_S`) persists conversations and
snapshots to disk as `.qkc` files (`server/qwen_kvdisk.rs`): O_DIRECT I/O, checksums, and a strict SHA-256
fingerprint of the binary, model and options, as DeepSeek's [disk tier](#disk-tier). Only `.qkc` files are scanned,
counted against the budget or evicted, so they coexist with DeepSeek's `.kvc` files in one directory.

### Qwen4-35B-A3B

- **PLE table.** `--ple` takes the per-layer embedding table from Unsloth's `engram/` folder (a separate GGUF shard
  with `per_layer_token_embd.weight`); it is read into host memory and locked there (`QW_PLE_LOCK=0`: read through
  the page cache). The PLE rows are hashed and gathered on the CPU.
- **Drafters.** `--mtp embedded` (the GGUF's `blk.40` MTP layer) or `--dflash` (DFlash2), above.
- **EXL3 routed experts.** A Qwen GGUF may carry EXL3 experts (types 1020-1023). The CPU kernels decode EXL3 of at most
  3 bits a weight, so `--expert-gb` must hold every expert of a wider type: the load refuses a placement that would
  leave one on the CPU, and the adaptive tier (`--tier`) refuses to arm when the CPU holds a type it cannot decode.
- **All-resident decode passes.** When every expert of a pass is on the GPU, the shared expert, the GDN gates and the
  QSA indexer chain run on CUDA graph branches (`QW_BRANCH`), kernels request their weights into L2 before their
  programmatic-dependent-launch wait (`QW_PF_L2`), the hc mixers run as 4-CTA clusters on sm_90 and newer
  (`QW_MIXM_CL`), the PLE runs token-parallel (`QW_PLE_PAR`), and small router GEMVs run 2 rows per block (`QW_SK2`);
  each is bit-exact and has a `=0` switch.

### Ablation

`LUMA_ABLATE=FILE` works for the Qwen family too: F32 [dim] or [rank, dim] basis vectors `blk.{L}.attn`, `blk.{L}.ffn`,
`blk.{L}.ple` and an optional `token_embd`, each row v_r = sqrt(s_r) b_r for orthonormal b_r; the engine subtracts
sum_r (v_r . y) v_r from each writer's output y (= W - sum_r s_r b_r b_r^T W). The request field `"ablate"` and
`LUMA_ABLATE_DEFAULT` work as for DeepSeek, and an unablated request's cache key is tagged the same way.
