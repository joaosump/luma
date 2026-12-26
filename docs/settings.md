# Settings

Every `luma-server` command-line option and every `LUMA_*` and `QW_*` environment variable the engine reads, with its
default and effect. `luma-server --help` prints the options grouped by topic. The model guides (listed in the
[documentation index](README.md)) show which settings each model is run with.

Options and variables may change between versions; this page matches the code it ships with (`tools/check_docs.py`
checks that every variable the code reads is listed here and that every variable listed here is read).

## Setting variables

Variables are read from the environment of the `luma-server` (or `luma`) process, most of them once, at load or at
their first use. Set them on the command line or export them before starting the server:

```bash
LUMA_LEND=1 LUMA_LEND_ADAPT=1 ./target/release/luma-server --model ... --engram ... --tokenizer ...
```

There is no common parser; each variable reads its value in one of these ways, given in its row:

- **On by default.** Only the exact value `0` turns the switch off; any other value leaves it on.
- **Off by default, on with `1`.** Only the exact value `1` turns it on; any other value leaves it off.
- **Set (any value).** The switch is on whenever the variable exists, even as `LUMA_HYBRID_LOG=0` or empty; unset it
  to turn it off.
- **Numbers** are parsed as integers or decimals; a value that does not parse falls back to the default. Ranges given
  in a row are enforced by clamping.
- **CPU lists** (CPU placement) take `0-13`, `0,1,2` or a mix (`0-3,8`); a value that is not a list stops the process
  with the variable named.

Log verbosity follows `RUST_LOG` (default `info`), as for any program using the `tracing` crate.

Variables marked *experimental* are opt-in paths that are not the tested default; variables marked *diagnostic* exist
for measurements and debugging, and some of them produce wrong output on purpose (said so in their row).

The conversation disk cache (`LUMA_KV_DISK_DIR`) keys its files on a fingerprint that includes every `LUMA_*` variable
(and, for the Qwen models, every `QW_*` variable) set at startup, so changing a variable starts with an empty disk
cache. The variables that cannot change a computed state are left out of it: the disk cache's own, `LUMA_DRAIN_S`,
`LUMA_TRIM_IDLE_S` and `LUMA_DROP_CACHE_DIRS` (and, for DeepSeek V4.1 Flash, the contents of the files that
`LUMA_ROUTE_COUNTS` and `LUMA_ROUTE_TRACE` write and `LUMA_RANK_COUNTS` reads: the counts a running server adds to do not
cost it its conversations at the next start).

## Server options

These apply to every model.

| Option | Default | Description |
|---|---|---|
| `--model PATH` | | A GGUF file (the first shard of a split GGUF), or a Hugging Face checkpoint directory (DeepSeek V4.1 Flash: with `ds41-engram.json`, the Engram constants a GGUF export carries in its metadata). Required, except with `--mock` for DeepSeek V4.1 Flash, which reads only `--tokenizer` |
| `--family auto\|deepseek\|qwen` | `auto` | Model family: chat template, tokenizer and output parser. `auto` picks the Qwen family when `--model` is a GGUF whose `general.architecture` is `qwen4exp`, else DeepSeek V4.1 Flash |
| `--model-name NAME` | `deepseek-v4.1-flash`, `qwen3.8-flash-next` or `qwen4-35b-a3b` | The model id `/v1/models` reports |
| `--ctx N` | `32768` | Context window in tokens: the prompt plus the generated tokens |
| `--host ADDR` | `127.0.0.1` | Address to listen on |
| `--port N` | `8090` | Port to listen on |
| `--max-tokens N` | `8192` | Output limit of a request that sets none (DeepSeek V4.1 Flash; a Qwen request without one may use the rest of the context) |
| `--temperature X` | `1.0` | Temperature of a request that sets none |
| `--top-p X` | `1.0`; Qwen: `0.95` | `top_p` of a request that sets none |
| `--top-k N` | off; Qwen: `20` | `top_k` of a request that sets none, `0` = off. The Qwen sampler keeps at most 64 tokens, so off means 64 there |
| `--mock` | off | Serve a deterministic scripted engine instead of the model (no GPU needed). The family's tokenizer is still read: `--tokenizer` for DeepSeek V4.1 Flash, the GGUF given as `--model` for Qwen |
| `--mock-echo` | off | With `--mock`: echo the prompt's tokens instead of the scripted replies |
| `--mock-delay-ms N` | `0` | With `--mock`: delay per generated token, in ms |
| `--version`, `--help` | | Print the build (version and git commit) or the option list |

A server started with an option of the other family logs that the option is not used.

## DeepSeek V4.1 Flash options

| Option | Default | Description |
|---|---|---|
| `--tokenizer FILE` | | `tokenizer.json` of the official checkpoint; required |
| `--engram PATH` | | The Engram tables: the official checkpoint's directory (FP8 rows), a GGUF Engram table file, or the model GGUF when it embeds the table; required |
| `--rank FILE` | | Expert ranking (`expert-rank.json`: `[[layer, expert, picks], ...]`, hottest first); the most routed experts take the fastest tiers. Without it experts are placed layer-major from expert 0 |
| `--gpu0-gb X` | `0` | GPU memory for experts on the first GPU, in GB; negative: all free memory except that many GB |
| `--gpu1-gb X` | `0` | GPU memory for experts on a second GPU, in GB; negative as for `--gpu0-gb` |
| `--arena-gb X` | `0` | Pinned RAM arena for experts the CPU computes, in GB; experts in neither the GPU stores nor the arena are read from the model file |
| `--chunk N` | `4096` | Prefill chunk, in tokens |
| `--slots N` | `1` | Requests decoded at the same time, each in its own KV slot; `1` = one at a time, the rest queued |
| `--defer-rank R` | off | Expert deferral, the same as `LUMA_DEFER=R` (see [DeepSeek V4.1 Flash](#deepseek-v41-flash)). Changes outputs |
| `--hesitation-penalty X` | `0` | Logit penalty on hesitation tokens ("Wait", "But", "Alternatively", ...) while reasoning, `0` = off; a request's `hesitation_penalty` field overrides it |
| `--vision PATH` | `vision.safetensors` beside the model, when present | Vision weights (`vision.safetensors`, or the official checkpoint directory) for image input |
| `--no-vision` | off | Text only: no vision weights, even with `vision.safetensors` beside the model |

## Qwen options

The Models column says which Qwen family an option applies to: Qwen3.8-Flash-Next, Qwen4-35B-A3B, or both.

| Option | Default | Models | Description |
|---|---|---|---|
| `--chat-template FILE` | the GGUF's `tokenizer.chat_template` | both | A Jinja chat template to use instead of the GGUF's |
| `--expert-gb X` | `15` | both | GPU memory for resident routed experts, in GB; the rest run on the CPU |
| `--expert-profile FILE` | layer-major order | both | Expert ranking for the GPU store (a Strata `expert-profile.bin`) |
| `--cpu-threads N` | `8` | both | CPU expert threads, also the prefill's CPU share |
| `--load-threads N` | `8` | both | Threads of the load's parallel copies and of the rayon pool |
| `--exact` | off | both | The reference path: every expert zero-copy from pinned RAM, f32 activations, no CPU experts |
| `--kv-int8` | off | both | int8 KV cache (row scales) instead of f16: half the memory |
| `--kv-floor N` | `16384` | both | Elastic attention caches: the positions always mapped; the GPU memory of the rest holds experts until a request needs the cells. `0` = caches fixed at `--ctx` |
| `--no-graphs` | off | both | Launch decode kernel by kernel instead of one CUDA graph per token |
| `--snapshots N` | `16` | both | Prefix-cache state snapshots kept in pinned host memory (~118 MB each; `0` = only the live state): one per conversation turn |
| `--park-gb X` | `8` | both | Pinned host memory for parked conversations, in GB: attention-cache rows (~17 KB a position) that another conversation would overwrite move here and come back when it resumes (`0` = dropped) |
| `--tier SPEC` | the store as loaded | both | The adaptive expert tier: the fields of `qwen::tier::TierCfg` joined by `/` (for example `4/8/384/0/0.7/1/1.5/256/128/0/1`) |
| `--mtp DIR` | off | both | MTP draft layer for speculative decoding: a directory in Strata's `mtp/rt` format (with `--mtp-draft-vocab`), or `embedded` for the MTP layer inside the model GGUF (Qwen4-35B-A3B) |
| `--mtp-draft-vocab FILE` | | both | The draft vocabulary (Strata's `draft_vocab_*.bin`); required with `--mtp DIR`, optional with `--mtp embedded` and `--dflash`, where it restricts the drafter's head to those rows |
| `--dflash PATH` | off | Qwen4-35B-A3B | A DFlash2 drafter (its `model.safetensors` or directory) instead of `--mtp` |
| `--ple FILE` | the split model's final shard | Qwen4-35B-A3B | The per-layer embedding table (a GGUF holding `per_layer_token_embd.weight`), read into host memory |
| `--mmproj FILE` | off | both | The vision encoder's mmproj GGUF (for example `mmproj-BF16.gguf`): enables image input, run by `--vision-encoder` |
| `--vision-encoder PATH` | | both | The vision encoder executable (Strata's `strata-vision`), started before the model loads; required with `--mmproj` |
| `--vision-max-tokens N` | `1024`; with `--vision-cpu`: `300` | both | Image tokens one picture may become, `0` = no limit |
| `--vision-cpu` | off | both | Run the vision encoder on the CPU |
| `--vision-devices LIST` | the server's own | both | `CUDA_VISIBLE_DEVICES` for the vision encoder's process, so it can run on another GPU than the model (numbered in the server's `CUDA_DEVICE_ORDER`) |

`--vision-encoder`, `--vision-max-tokens`, `--vision-cpu` and `--vision-devices` need `--mmproj`. `--mtp` and
`--dflash` exclude each other.

## Environment variables

### General

#### Server and lifecycle

These apply to every model.

| Variable | Default | Meaning |
|---|---|---|
| `LUMA_DRAIN_S` | `30` | Seconds a running request may finish after SIGTERM / SIGINT / SIGHUP before it ends with an error; then the conversation cache is written to disk (when on) and the process exits. A second SIGTERM or SIGINT exits at once |
| `LUMA_TRIM_IDLE_S` | `60` | Seconds after the last request before the engine thread, once per idle stretch, gives the heap's free memory back to the kernel (`malloc_trim`) and logs the process's resident and swapped size before and after. `0` = never. With most RAM pinned for the expert arena, memory freed by the server's many threads is otherwise swapped out and read back when reused. Outputs do not change |
| `LUMA_PLAYGROUND` | on | `0` disables `/playground` |
| `LUMA_WEB_UI` | on | `0` disables every web page: `/`, `/dashboard`, `/playground`, `/assets/*` and `/favicon.ico`. The JSON metrics endpoints stay |

#### Conversation disk cache

Parked conversations and their checkpoints also kept on disk, one checksummed file each, so they survive a restart with
the same options, variables, GPUs and model files. For DeepSeek V4.1 Flash they also survive an update of the engine,
unless the new version computes the cached states differently, and a change of the address, the port, the model's name or
the sampling defaults; for the Qwen models the binary has to be the same. RAM stays the first tier: conversations that no longer fit
in RAM move to disk instead of being dropped, and a prompt that resumes one reads it back. Files are written while the
server is idle and at shutdown, with O_DIRECT so they do not evict the model's page cache; the budget is kept least
recently used first, leaving 2% of the file system (at most 16 GB) free. Files of another fingerprint (a changed
option or model) are evicted first. DeepSeek V4.1 Flash writes `.kvc` files, the Qwen models `.qkc` files;
both can share a directory.

| Variable | Default | Meaning |
|---|---|---|
| `LUMA_KV_DISK_DIR` | off | Directory of the disk cache; setting it turns the cache on. The Qwen models read `QW_KV_DISK_DIR` first |
| `LUMA_KV_DISK_GB` | `64` | Disk budget in GB. The Qwen models read `QW_KV_DISK_GB` first |
| `LUMA_KV_IDLE_S` | DeepSeek: `5`; Qwen: `300` | Idle seconds before the live conversation and the conversations only in RAM are written (a request arriving stops the write). Qwen: `0` = write at shutdown only. The Qwen models read `QW_KV_IDLE_S` first |
| `QW_KV_DISK_DIR` | `LUMA_KV_DISK_DIR` | The Qwen models' disk cache directory |
| `QW_KV_DISK_GB` | `LUMA_KV_DISK_GB`, else `64` | The Qwen models' disk budget in GB |
| `QW_KV_IDLE_S` | `LUMA_KV_IDLE_S`, else `300` | The Qwen models' idle seconds before writing; `0` = at shutdown only |

#### Ablation

`LUMA_ABLATE=FILE` applies rank-1 (DeepSeek V4.1 Flash) or low-rank (Qwen) directional ablations at run time. The file
is safetensors of F32 vectors named after the sites whose output they edit: `blk.{L}.attn`, `blk.{L}.ffn` and, on
DeepSeek V4.1 Flash's Engram layers, `blk.{L}.engram`; on the Qwen models `blk.{L}.attn`, `blk.{L}.ffn`, `blk.{L}.ple`
(layers with a per-layer embedding) and an optional `token_embd`. Each row is v = sqrt(s) r for a unit direction r and
strength s (DeepSeek: shape `[dim]`; Qwen: `[dim]` or `[rank, dim]` with up to 16 orthonormal rows), and the engine
subtracts (v . y) v from that site's output y, which equals the weight edit W - s r r^T W on every matrix writing y.
Names that match no site stop the load; missing names leave a site unchanged.

DeepSeek V4.1 Flash's file may also hold `NAME.range` beside a vector, F32 `[low, high]`: a projection v . y within that range is left
alone, and beyond it only the part past the nearer end counts. With the range that ordinary text shows at each site, the ablation
acts only where the component stands out, and the rest of the model's behaviour changes less.

| Variable | Default | Meaning |
|---|---|---|
| `LUMA_ABLATE` | off | The ablation file. A request body's `"ablate": true` or `false` (chat completions, messages, responses) turns it on or off for that request; the conversation cache keeps ablated and unablated states apart. Without `LUMA_ABLATE` the field is ignored. DeepSeek V4.1 Flash refuses it together with `LUMA_DEFER` |
| `LUMA_ABLATE_DEFAULT` | `1` | Whether a request without the `ablate` field is ablated: any number other than `0` = yes. Off, no ablation kernel runs and outputs are the unablated model's |

#### Expert kernels (both families)

The CPU and GPU expert kernels are shared: these switches apply to whichever model runs T16, EXL3 or ggml experts on
that path. All of them leave outputs bit-identical unless the row says otherwise.

| Variable | Default | Meaning |
|---|---|---|
| `LUMA_QACT_512` | on | AVX-512 activation quantization for the CPU experts (`cpu/qdot.rs`); `0` uses the AVX2 version |
| `LUMA_POOL_DEP` | on | ggml routed experts on the CPU: each down unit starts once all blocks of its expert's h are quantized instead of waiting on a barrier after gate / up; `0` keeps the barrier |
| `LUMA_T16_ISA` | best available | CPU kernel for T16 experts: `scalar`, `vnni` (AVX-VNNI), `vnni512` or `zmm` (the default with AVX-512 BW). `scalar` also selects the scalar EXL3 kernel |
| `LUMA_T16_KEEP_SCRATCH` | on | `forward_t16`'s per-call scratch only grows; `0` resizes it to each call's expert count |
| `LUMA_T16_MIX` | on | Each CPU worker alternates its gate / up units between experts its last prefetch loaded into its caches and the others, so DRAM streams while it computes; `0` takes them in order |
| `LUMA_T16_MULTI` | on | Multi-token T16 GEMVs on the CPU; `0` runs one GEMV per token (a baseline for benchmarks) |
| `LUMA_T16_TAIL` | `2,1` | `forward_t16`'s schedule as `TPER[,TW]`: each expert's last gate / up columns as a tail of `TW`-column units (1-2), about `TPER` per worker; `0` = no tail, every unit 4 columns |
| `LUMA_T16_PIPE` | on | Down units take an expert's h blocks as they become ready instead of after a barrier; `0` keeps the barrier |
| `LUMA_T16_DNSPLIT` | off | *Experimental.* `1`: in one-token calls the down work items are (unit, expert) pairs, so idle workers take single experts' slices at the end |
| `LUMA_M1K_PREP` | on | Direct AVX-512 activation preparation for the EXL3 CPU kernel; `0` uses the previous preparation |
| `LUMA_T16_SPLIT` | `4,3` | k-splits `GU,D` of the T16 / EXL3 decode GEMVs on the GPU (gate / up 1-10, down 1-9). Sets the order of the partial sums, so other values change outputs at rounding level |
| `LUMA_GPU_DUAL_K` | on | A pure T16 / EXL3 layer may hold two distinct (gate / up, down) type pairs in the GPU store, so per-expert mixed quantizations fill it; `0` limits each layer to one pair |
| `LUMA_T16_GU_FUSE` | on | T16 / EXL3 decode on the GPU prepares and runs gate and up in one launch each; `0` launches them separately |
| `LUMA_M1D_EF` | on | On compute capability 10.0 and newer, EXL3 decode GEMVs load routed-expert weights with an L2 evict-first hint; `0` disables it |
| `LUMA_T16_PAR_ALL` | on | Extends the parallel SwiGLU / down preparation of `QW_T16_PAR` from EXL3 layers of K >= 8 to those of K >= 3; `0` restricts it to K >= 8 |

#### Build

| Variable | Default | Meaning |
|---|---|---|
| `LUMA_COMMIT` | `git rev-parse --short=7 HEAD`, else `unknown` | Read by the build, not at run time: when set and non-empty, the commit string compiled into the binary (`--version`, the startup log, `/props`, the dashboard) instead of the git hash. For builds outside a git checkout |

The build also reads `CUDA_ARCHS` and `NVCC`; see [development](development.md).

### DeepSeek V4.1 Flash

#### Loading and weights

| Variable | Default | Meaning |
|---|---|---|
| `LUMA_DENSE_Q6` | on | The Q8_0 dense layers are requantized to 6-bit planes: about 1.5 GB of GPU memory back for more resident experts and fewer bytes per GEMV. Changes outputs slightly; `0` keeps Q8_0 as shipped. Q6_K dense layers use the 6-bit planes either way |
| `LUMA_DENSE_EXL3` | off | `DIR`: attention, shared expert and head from an EXL3 checkpoint in DIR (its 6-bit dense half) instead of the GGUF's |
| `LUMA_DENSE_EXL3_BLOCKS` | `1280` | Blocks per launch the EXL3 dense GEMVs aim for; sets their k-splits, so the order of the partial sums |
| `LUMA_ENGRAM_FP8` | on | An F16 Engram projection is stored on the GPU as FP8 in the checkpoint's layout when that conversion is exact: half the memory, the same values. `0` keeps F16 |
| `LUMA_ENGRAM_SPLIT` | on | Decode submits the first Engram layer's row reads alone and publishes that layer before the later layers' reads go out; `0` submits all at once. The same bytes |
| `LUMA_ENGRAM_SPECUSE` | on | When a step's token is the one the previous step speculated, the first Engram layer is decoded from the speculative reads instead of being read again; `0` reads it again |
| `LUMA_ENGRAM_DIRECT` | off | *Experimental.* `1`: the first Engram layer's rows are read with O_DIRECT, without speculative reads |
| `LUMA_ARENA_MMAP` | off | The arena is loaded with O_DIRECT; `1` loads it through the file mapping instead |
| `LUMA_DIRECT_THREADS` | `16` | O_DIRECT reader threads of the arena and of GPU0's expert store |
| `LUMA_LOAD_SERIAL` | off | The load overlaps its steps (store read in pinned batches while the previous batch is uploaded, arena pinned while it is read); `1` restores the serial order. The same bytes |
| `LUMA_DROP_CACHE` | on | Before the arena is allocated, the model files' pages are dropped from the page cache (they fault back in when read later); `0` keeps them |
| `LUMA_DROP_CACHE_DIRS` | none | `DIR[:DIR...]`: also drop the cached pages of every file under these directories (another model's files, for example), so the arena gets free memory and huge pages instead of reclaiming them. No root needed |

#### Expert placement

| Variable | Default | Meaning |
|---|---|---|
| `LUMA_PLACE_ORDER` | GPU1 first | With two GPUs, which store an expert goes to in rank order: by default GPU1's while it has room, then GPU0's; `gpu0` fills GPU0 first; `interleave` alternates; `ratio:A:B` sends A experts to GPU0 for every B to GPU1. An expert that does not fit its turn's store goes to the other |
| `LUMA_GPU0_EXPERTS` | all | `N`: keep at most the first N experts placed on GPU0 (A/B runs at a fixed placement) |
| `LUMA_RANK_COUNTS` | off | `A.json:B.json:...` (with `--rank`): order the experts by the decode pick counts of these `LUMA_ROUTE_COUNTS` files summed, ties in `--rank`'s order, so placement follows measured usage. Unreadable files are skipped; the load log's `expert order` line gives the picks counted. A different placement can change outputs at rounding level (an expert's GPU and CPU kernels differ) |
| `LUMA_ROUTE_COUNTS` | off | `FILE`: count every decode pick per (layer, expert) and rewrite FILE every 512 tokens in the `expert-rank.json` format, for building a ranking from live traffic. An existing FILE is continued, so counts add up over runs; picks since the last 512-token boundary are not written; each write replaces the file whole |
| `LUMA_ROUTE_TRACE` | off | `PREFIX`: append every decode handoff to `PREFIX.dec` (`[u64 unix ns][u8 layer][u8 tokens][tokens * top_k u16 picks]`) and every prefill pass's tokens per expert to `PREFIX.pre` (`[u64 unix ns][u8 layer][u16 tokens][n_experts u16 counts]`) |
| `LUMA_ROUTE_BIAS` | off | `X`: add X to the router scores of GPU-resident experts in the top-k selection, steering picks toward GPU memory. Changes the model's routing (logged at load) |

#### File tier

Experts in neither GPU store nor the arena are read from the model file through the page cache.

| Variable | Default | Meaning |
|---|---|---|
| `LUMA_COLD_THREADS` | `3` | Read-ahead helper threads that bring picked and predicted file-tier experts in; `0` = none |
| `LUMA_COLD_CHUNK_KB` | `0` | `N`: split each read-ahead range into N KiB pieces so several helpers share one matrix; `0` = whole ranges |
| `LUMA_COLD_PRED` | on (with the lookahead) | Start read-ahead for the next layer's predicted file-tier experts; `0` = only picked ones |
| `LUMA_COLD_PRED_K` | `6` | Predicted experts per layer the read-ahead takes, at most `LUMA_LOOKAHEAD_K` |
| `LUMA_COLD_TAILS` | on | T16 file-tier experts keep their suh / svh tails resident in RAM; `0` reads them from the file too |
| `LUMA_COLD_LAST` | on | `forward_t16` runs the experts read from the file after the others; `0` keeps the route order |
| `LUMA_FCACHE_GB` | `0` | `N`: an adaptive cache of the conversation's most-picked file-tier experts in N GB of huge-page memory, taken beside the arena (lower `--arena-gb` by as much). `0` = off. Outputs are unchanged |
| `LUMA_FCACHE_EVERY` | `128` | Decode tokens between the cache's re-picks (counts halved at each) |
| `LUMA_FCACHE_LOG` | off | `1`: log each re-pick |

#### Lookahead

After each layer the GPU publishes the next layer's predicted experts (that layer's router applied to this layer's FFN
input), and the CPU worker prefetches them into L2 / L3 until the real route arrives. It changes what is prefetched,
never a pick or an output.

| Variable | Default | Meaning |
|---|---|---|
| `LUMA_LOOKAHEAD` | on | `0` turns the lookahead off |
| `LUMA_LOOKAHEAD_K` | `8` | Predicted experts per layer, 1-32 |
| `LUMA_LOOKAHEAD_P` | off | `FILE` (one slot): a low-rank correction of the prediction fitted offline on `LUMA_XCAP` captures: logits += U_l (V_l x). Little-endian: `DSLP`, u32 version 1, u32 layers, u32 experts, u32 dim, u32 rank r (a multiple of 8), then for each layer below the last V_l `[r][dim]` f32 and U_l `[experts][r]` f32 |
| `LUMA_LOOKAHEAD2` | `0` | One slot: a second, later prediction from the next layer's attention input where that layer has no Engram. `1` counts its hits (diagnostic); `2` also switches the prefetch to it when it arrives |
| `LUMA_L0_PRED` | off | `1`: layer 0's experts predicted from the next token's embedding and prefetched during its attention |
| `LUMA_ROUTER_PAR` | on | The router's and the lookahead's top-k run one thread per expert (the same picks and weights); `0` keeps the one-warp kernels |
| `LUMA_PF_EARLY` | off | *Experimental.* `1`: a `forward_t16` worker that runs out of units loads its share of the next layer's predicted experts instead of idling. Loads only |
| `LUMA_XCAP` | off | *Diagnostic.* `FILE`: append every layer job's picks and CPU-expert input as `[u8 layer][u8 tokens][tokens * top_k u16 picks][tokens * dim f16]`, the data for fitting `LUMA_LOOKAHEAD_P` |

#### Lent tail

Opt-in: between prompts the prefill buffers' GPU memory holds more routed experts for decode, as a tail of GPU0's
expert store uploaded from the pinned arena on a low-priority stream while decode runs and switched on at a fixed decode
step, so the same tokens give the same outputs. Off, the path is bit-identical to a build without it. It needs one slot,
GPU0's fast expert store alone, an arena and prefill buffers.

| Variable | Default | Meaning |
|---|---|---|
| `LUMA_LEND` | off | Any non-empty value other than `0` turns it on; `sync` also waits for the tail's upload instead of overlapping it with decode |
| `LUMA_LEND_SLAB` | on | The prefill buffers and the tail are carved from one slab, so a prompt takes the memory back in about 0.1 ms; `0` frees and allocates the buffers per prompt |
| `LUMA_LEND_ON` | `16` | Decode step at which the tail is switched on |
| `LUMA_LEND_FEED` | `256` | Upload copies enqueued per decode step |
| `LUMA_LEND_MARGIN_MB` | `64` | MB of the slab kept free |
| `LUMA_LEND_EXTRA_MB` | `0` | `N`: grow the slab by N MB taken from GPU0's base expert store, so the tail holds more experts |
| `LUMA_LEND_ADAPT` | off | Any non-empty value other than `0`: pick each turn's tail from the conversation's recent routing (every decode pick and every prefill pass's tokens per expert, by each expert's share of its layer's recent picks, decayed at every pick (`LUMA_LEND_DECAY`)) instead of the expert ranking |
| `LUMA_LEND_PREFILL` | on | With `LUMA_LEND_ADAPT`: count prefill passes' tokens per expert too; `0` = decode picks only |
| `LUMA_LEND_PREFILL_TAIL` | `0` | With `LUMA_LEND_ADAPT` and `LUMA_LEND_PREFILL=0`: count only the last N tokens of the final prefill chunk to seed the initial tail without letting long prompts dominate |
| `LUMA_LEND_RESELECT` | `0` | `N`: pick the tail again after N decode steps with it on (long generations); `0` = never |
| `LUMA_LEND_FIRST` | `0` | `N`: initial reselect interval after a cold prompt, doubling toward `LUMA_LEND_RESELECT` after each swap; `0` = use `LUMA_LEND_RESELECT` |
| `LUMA_LEND_SWAP` | off | *Experimental.* `1`: a re-pick uploads only the experts that change, with the tail kept on; they switch in `LUMA_LEND_ON` steps after the re-pick |
| `LUMA_LEND_SWAP_ON` | `0` | `N`: switch an incremental re-pick in at step N instead of `LUMA_LEND_ON`; `0` = use `LUMA_LEND_ON` |
| `LUMA_LEND_DEFRAG` | off | *Experimental.* `1`: coalesced best-fit decreasing slab allocator with adjacent-cold eviction for `LUMA_LEND_SWAP` |
| `LUMA_LEND_DECAY` | `0.5` | With `LUMA_LEND_ADAPT`: the share of the recent picks left at every re-pick. With a short `LUMA_LEND_RESELECT` a larger one keeps the tail's memory as long |
| `LUMA_TRADE` | `0` | `N`: at each re-pick of the lent tail up to N experts of the GPU stores, those the conversation has stopped using, change places with experts of the same types in RAM that it uses. Takes one expert more of RAM for each (N x 13 MB with 384 experts of 8-10 MB). Needs `LUMA_LEND_ADAPT`, `LUMA_LEND_SWAP=1` and `LUMA_LEND_RESELECT` (and `LUMA_G1_LEND=1` with a second GPU), one slot, every expert in RAM or on a GPU, and no `LUMA_ROUTE_BIAS` |
| `LUMA_LEND_HYST` | `1.0` | Score multiplier for experts already resident in the lent tail during adaptive re-picks to reduce churn |
| `LUMA_KV_ELASTIC` | off | *Experimental.* `1`: back slot-0 compressed KV and indexer key buffers with CUDA virtual-memory granules lent to the prefill/tail slab when unused, preserving full `--max-ctx` |
| `LUMA_G1_LEND` | off | *Experimental.* `1`: carve GPU1's prefill buffers from a slab and lend them to GPU1 experts between prompts (adaptive with `LUMA_LEND_ADAPT`, `static` for fixed placement) |
| `LUMA_G1_KEEP` | on | A prompt that keeps GPU0's tail on (`LUMA_LEND_KEEP`) keeps GPU1's too, its buffers at the end of GPU1's slab; `0`: GPU1's whole tail leaves for every prompt |
| `LUMA_LEND_KEEP` | `0` | `N` (at most `--chunk`): a prompt of at most N new tokens and no image keeps the tail on, taking its prefill buffers from the end of the tail's region only. `0` = off |

#### Deferral, GPU lane

| Variable | Default | Meaning |
|---|---|---|
| `LUMA_DEFER` | off | `R` (also `--defer-rank R`): in one-token decode passes the CPU's experts the router ranked R or lower (0 = best of 6) enter the residual one layer later, so GPU0 does not wait for them; the last layer waits for everything, prefill stays immediate. Changes outputs. Not with drafts (`LUMA_DRAFT`), which it turns off. Not with `LUMA_ABLATE` |
| `LUMA_LANE` | off | `1`: beside the CPU's forward, GPU0 computes the gate / up of the last few 256-blocks of the CPU's last EXL3 expert, reading its weights from the pinned arena over PCIe with the CPU kernel's arithmetic: the same outputs bit for bit. Decode, one slot, an arena; not with `LUMA_DEFER` |
| `LUMA_LANE_BLOCKS` | `0,0,2,4,7,11,14`; with `LUMA_LANE_SPAN2=0`: `0,0,2,4,7,9` | Blocks the lane takes by the call's CPU expert count, the last entry for larger counts (at most 18, or 9 without `LUMA_LANE_SPAN2`) |
| `LUMA_LANE_DPLAN` | on | The lane's plan as the current version; `0` restores the earlier lane path (and turns `LUMA_LANE_SPAN2` off) |
| `LUMA_LANE_SPAN2` | on | The lane may span a second arena expert when its blocks exceed one expert; `0` restores the one-expert lane |
| `LUMA_LANE_GEMV_OPT` | on | The lane's optimized GPU GEMV; `0` uses the earlier kernel |
| `LUMA_LANE_DSPLIT` | on | The CPU's down work around the lane split per expert; `0` restores the earlier split |

#### Drafts

| Variable | Default | Meaning |
|---|---|---|
| `LUMA_DRAFT` | on | Where a reply's last tokens occurred earlier in the conversation, the tokens that followed there are drafted and checked together, up to 4 tokens a pass: the same replies, faster on text that repeats. Uses one slot, the EXL3 6-bit dense half (`LUMA_DENSE_EXL3`) and the slot's existing decode memory, including at 1M context. `0` = off; `idle` = the same buffer layout but no drafts, to compare replies |
| `LUMA_DSPARK` | off | `DIR`, written by [`quant/dspark_pack.py`](../quant/README.md#deepseeks-draft-model): the checkpoint's own draft model guesses the next 3 tokens where copying from the conversation (`LUMA_DRAFT`, which it needs) is not good enough. The same replies at the same placement; its 1.1 GB (64 experts) come out of the first GPU's experts. Compute capability 12.0 (RTX 50), otherwise ignored with a message |
| `LUMA_DSPARK_COUNTS` | off | `FILE`: counts which experts the draft model's routers pick, those left out of the pack included, and rewrites FILE every 512 guesses (`[[stage, expert, picks], ...]`, most first; an existing file is continued), for `quant/dspark_pack.py --counts` |

#### Decode

| Variable | Default | Meaning |
|---|---|---|
| `LUMA_FUSE_TAIL` | on | Fused decode layer tail; `0` runs the separate kernels |
| `LUMA_COMBINE_NORM` | on | The expert combine and the next layer's RMSNorm in one kernel (with the fused tail, at layers without a following Engram layer); `0` separates them |
| `LUMA_ROUTER_FUSE` | on | The router fused with the gate publish; `0` separates them |
| `LUMA_XCH_ZCOPY` | on | The CPU worker reads its inputs from and adds its outputs into mapped host memory directly (not with `LUMA_DEFER` or `LUMA_XCAP`); `0` copies them |
| `LUMA_STEP_OPT` | on | Single-pass argmax and step slice; `0` uses the previous kernels |
| `LUMA_GPU_TOPK` | on | Sampled requests with `top_k` <= 128 and no penalties or logprobs take the top 128 logits on the GPU; `0` disables it |
| `LUMA_GPU_SAMPLE` | on | Requests with `top_k` = 0 and no penalties or logprobs sample on the GPU: full-vocabulary categorical for `top_p` >= 1, top-128 plus the exponent sum for `top_p` < 1 (with an exact fallback); `0` disables it |
| `LUMA_IDX_CAND` | on | Decode's index layers past the candidate layer score only the keys of the candidate blocks it kept (2,048 blocks of 8) instead of every key: the same top-k positions, far fewer reads at long context. `0` scores every key; `check` also does every selection the dense way, compares on stderr and uses the dense one |
| `LUMA_IDX_QP` | `8` | Query pairs per indexer scoring block, 1-64: prefill's index layers read each key once per 2 x N query rows. `1` is the old launch. The same arithmetic per score |
| `LUMA_IDX_QFIRST` | on | On decode's index layers the indexer's query chain runs on the main stream right after qr instead of on the aux stream; only stream and order change |
| `LUMA_IDX_OPT` | on | Dedicated single-token indexer scoring and attention merge; `0` uses the general kernels |
| `LUMA_IDX_FUSE` | on | Fused indexer and compressor micro-kernels; `0` runs them separately |
| `LUMA_KV_ON_MAIN` | on | On index layers the KV row (wkv and its finish) runs on the main stream after q_b and RoPE; `0` restores the earlier stream order |
| `LUMA_CAND_LATE` | on | The candidate layer's block top-k and compaction are deferred behind attention and the output projection; `0` restores the earlier order |
| `LUMA_DUAL_K_FUSE` | on | In one-token decode, fuse a dual-K EXL3 layer's two quantization-type pairs (`1.5`–`3`-bit) into one 5-kernel pass per GPU (preserving the two-pass accumulation order, bit-identical); `0` runs the two type pairs as separate passes |
| `LUMA_G1_SPLIT` | on | In one-token decode with the fused tail, a dual-K layer's two quantization-type pairs on GPU1 run on GPU1's two streams at once, each sum in its own row of the exchange slot, added by GPU0's combine in the one-stream order (the same bits); `0` runs them one after the other. Skipped automatically on layers fused by `LUMA_DUAL_K_FUSE` |
| `LUMA_G1_SPIN` | on | GPU1 waits for each layer's route in a spinning kernel that also copies the picks and the experts' input over, once; `0` uses `cuStreamWaitValue32`, and each expert kernel reads them from host memory |
| `LUMA_WAIT_EARLY` | on | GPU0's stream waits for the decode FFN half's hyper-connection mixes and GPU1's flags before the CPU's flag instead of after it; `0` restores the earlier order |
| `LUMA_L2PF` | `all` | Which of the next layer's attention weights are pulled into L2 during the CPU wait: `all` (the whole layer, about 97 MB), `qakv` (q_a and kv only, about 7.5 MB) or `off`. The values read are the same |
| `LUMA_L2PF_LD` | on with an L2 of 64 MB or more | The L2 prefetch with real loads on a low-priority stream of its own; `0` uses `cp.async.bulk` prefetch hints on the aux stream |
| `LUMA_L2PF_BLOCKS` | about 2 per 7 SMs | Grid of the `LUMA_L2PF_LD` prefetch kernel |
| `LUMA_L2PF_EARLY` | on for single-K layers, off for `LUMA_DUAL_K_FUSE` layers (with `LUMA_L2PF_LD`) | Start the next layer's L2 prefetch right after GPU0's routed experts; `0` always starts it after the shared expert and `1` always starts it right after GPU0's routed experts |
| `LUMA_M1F_EF` | on | On compute capability 10.0 and newer, the EXL3 dense GEMVs load weights with an L2 evict-first hint; `0` disables it |
| `LUMA_WORKER_SPIN_MS` | `50` | The CPU expert worker spins this long waiting for the next layer, then polls every millisecond |
| `LUMA_SPIN_WAIT` | off | *Experimental. Set (any value).* GPU0's stream waits for the CPU's handoff flag with a spinning kernel instead of `cuStreamWaitValue32`; `luma gen` then also prints the handoff legs |
| `LUMA_THINK_RECOVER` | on | A turn that stops inside `<think>` with empty content and no tool calls continues with `</think>`; `0` disables it |

#### Prefill

Prompts are prefilled in chunks of `--chunk` tokens, in passes of `LUMA_PREFILL_SUB` rows. Unless a row says it changes
outputs, a switch leaves them bit-identical.

| Variable | Default | Meaning |
|---|---|---|
| `LUMA_PREFILL_SUB` | `2048` | Rows per pass, at most the chunk (the buffers are sized by it); a multiple of 4 with `LUMA_PREFILL_I8` on |
| `LUMA_PREFILL_I8` | on | The dense projections run on int8 rows; `0` = f16 |
| `LUMA_PREFILL_I8_SKIP` | none | Comma list of `qb`, `ob`, `eng`: keep q_b, o_b or the Engram projection in f16. Changes outputs |
| `LUMA_PREFILL_STAGES` | `16` | Staging slots (2-16) streamed experts are copied into, in buffers that are idle while the experts run |
| `LUMA_PREFILL_PIN` | on | Pinned staging helper threads feed the streamed experts; `0` copies them without |
| `LUMA_PREFILL_PIN_CACHE` | on | A file-tier expert whose pages are all in the page cache is copied from the mapping instead of read again with O_DIRECT |
| `LUMA_PREFILL_PIN_MB` | `512` | MB of pinned staging slots |
| `LUMA_PREFILL_PIN_THREADS` | `8` | Pinned staging reader threads, 1-32 |
| `LUMA_PREFILL_PIN_IO` | O_DIRECT | `mapping`: the staging threads copy file-tier experts from the mapping after `MADV_WILLNEED`, through the page cache, instead of O_DIRECT reads |
| `LUMA_PREFILL_PRESTAGE` | off | *Experimental.* `1`: before a layer's attention, copy its first streamed arena experts into the idle tail of a buffer, so the copy engine works during attention |
| `LUMA_PF_PRESTAGE_SLAB` | on | Pre-stage the hottest non-resident arena experts into the unused elastic-KV prefill slab tail (and `pb.h` tail on partial chunks) on a background stream during attention, after the previous layer's MoE tail H2D finishes (bit-exact); `0` = off |
| `LUMA_PF_EXACT_CONE` | on | From the candidate layer on, a prompt's last chunk runs each layer in full only on the rows the next layer reads, and the last layer on the row of the logits; the rows before them leave their keys and values. `0` = one window of rows more a layer |
| `LUMA_PF_PRESTAGE_AHEAD` | `16384` | A prefill pass of at most so many rows copies experts to GPU0 before each layer is routed: those the layer's router picks for the previous layer's input (up to `LUMA_PREFILL_SUB` rows of it), corrected by `LUMA_LOOKAHEAD_P`; the CPU / GPU split leaves them out. `0` = off |
| `LUMA_PF_G0_FIRST` | `4` | GPU0's expert copies issued before GPU1's experts of a layer are enqueued. The same outputs; `0` = none |
| `LUMA_PF_PRESTAGE_MAX_MB` | auto | Cap on pre-staged expert bytes per layer in MiB (default: `16 KB/token` on chunk 0, `42 KB/token` on later chunks) |
| `LUMA_PREFILL_DQ_AHEAD` | `2` | Dequantize the next expert ahead on a background stream: `2` on layers with more than 4,096 tokens, `1` always, `0` off |
| `LUMA_PREFILL_GU_PAR` | on | The up GEMM runs on its own stream beside the gate GEMM |
| `LUMA_HYBRID` | on (with an arena) | Hybrid prefill: for passes of up to `LUMA_HYBRID_MAX` tokens the CPU takes the arena experts with the fewest tokens while the GPU streams the rest. Results differ from the all-GPU path at the level of decode's CPU experts. `0` = all on the GPU |
| `LUMA_HYBRID_MAX` | `4096` | Largest pass, in tokens, that splits experts between CPU and GPU; also sizes the CPU share's output buffer |
| `LUMA_HYBRID_CPU_GBS` | `50` | CPU expert bandwidth, GB/s, in the split's cost model |
| `LUMA_HYBRID_GPU_GBS` | `21` | GPU streaming bandwidth, GB/s, in the split's cost model |
| `LUMA_HYBRID_TOK_US` | `20` | CPU cost per token and expert, microseconds, in the split's cost model |
| `LUMA_HYBRID_ROWS` | on | The CPU works on its own rows only (gathered after routing, sums added back) instead of every row both ways over PCIe |
| `LUMA_HYBRID_LOG` | off | *Set (any value).* Print per-layer timings of the hybrid split |
| `LUMA_ROUTE_EARLY` | on | The router runs before the shared expert and its routing comes back through pinned memory while the shared expert runs, so the host plans the experts meanwhile |
| `LUMA_EMBED_PIN` | on | A chunk's embedding rows go up through pinned buffers kept across chunks, with no stream syncs |
| `LUMA_WARM` | on | The first prompt's one-time costs (pinned staging, chunk inputs, the GEMM library's kernels for every shape) are paid at load, without running the model on any token; `0` pays them at the first prompt |
| `LUMA_SLOW_LAYER_MS` | `1000` | A layer waiting longer than this for its file-tier experts logs a warning with the readers' timings |
| `LUMA_PF_MOE_FUSE` | on | Fused routed-expert prologues and epilogues |
| `LUMA_PF_ONCE_DQ` | on | Dense attention, shared expert and Engram matrices dequantized once per layer when a layer runs several passes |
| `LUMA_PF_MOE_SCHED` | on | Fused three-matrix EXL3 dequantization, allocation-free counting sort, and the CPU share started before GPU1's work is enqueued |
| `LUMA_PF_M1_I8` | `0` | *Experimental.* Prefill multiplies EXL3 matrices on the int8 tensor cores (about twice the f16 rate): weights as int8 codes, inputs as int8 with one scale a row, exact int32 sums. A sum of `1` (the routed experts, on both GPUs), `2` (`q_b` and `o_b`) and `4` (`o_a` and the shared expert). Changes outputs |
| `LUMA_PF_ATTN_FUSE` | on | Fused norm, ablation and packing kernels around attention |
| `LUMA_PF_ATTN_FAST` | off | *Experimental.* `1`: the tensor-core attention rounds q and p to one bf16 instead of two (about 1.6x faster attention kernel). Changes outputs |
| `LUMA_PF_G1_EARLY` | on | When a chunk takes the second GPU several batches of rows (`LUMA_PF_G1_ROWS`), each batch starts as soon as its rows are routed, beside the first GPU's attention over the later rows. Changes outputs at the level of a different split. `0`: all of them after the whole chunk's attention |
| `LUMA_PF_G1_ROWS` | `18432` | With `LUMA_PF_CHUNK_ADAPT`: most chunk rows the second GPU takes at once (at most three quarters of the largest chunk). A longer chunk goes through in batches of up to two thirds of that, without more of that GPU's VRAM |
| `LUMA_PF_G1_STREAMS` | `16` | With `LUMA_PF_G1_EARLY`: how many RAM experts a layer the second GPU streams beside its resident ones, the hottest of the ranking. Its PCIe link bounds the useful number |
| `LUMA_PF_H_BF16` | on | Store a prefill chunk's hyper-connection streams as bf16, the precision every kernel already rounds them to (bit-exact, half the VRAM and traffic); used for prompts without images when the embedding table holds bf16 values. `0` keeps f32 |
| `LUMA_PF_Q_BF16` | on | Fuse q_b's prefill epilogue (f16 output, t16 post, forward RoPE, bf16 packing) into bf16 q for the fast tensor-core attention kernel; `0` restores the separate f32 passes |
| `LUMA_PF_ATTN_H64` | on | On `sm_120+` with `LUMA_PF_ATTN_FAST=1`, `LUMA_PF_Q_BF16=1`, and 64 attention heads, run all 64 heads of a query token in one 512-thread block over a shared KV tile (`sparse_attn_tc_fast_qbf16_h64`, bit-exact); `0` uses two 32-head blocks |
| `LUMA_PF_F16_DIRECT` | on | Feed FP16-accumulated prefill GEMM outputs (`LUMA_DS_PF_FP16_ACC`) directly into fused EXL3 post-Hadamard epilogues without an intermediate `qwp_f16_f32` conversion pass (bit-exact); `0` restores `qwp_f16_f32` |
| `LUMA_PF_T16_FUSE` | on | Fused packing and pre-Hadamard, vectorized post-processing on EXL3 dense prefill GEMMs |
| `LUMA_PF_TAIL_DMA` | on | GPU1 and CPU partial sums copied into GPU memory by the copy engine and added in one fused tail kernel, instead of zero-copy adds over PCIe |
| `LUMA_PF_IDX_CLEAN` | on | GPU-filled indexer positions, fused candidate block-max and masked decoder scoring |
| `LUMA_PF_IDX_FP4` | on | On a GPU of compute capability 12.0 (sm_120a), prefill's indexer scores run on the block-scaled FP4 tensor cores, with the int8 kernel's results (a head's sum too wide for f32 may round differently). `tree` sums the heads in another order (faster, other last bits). `0` keeps the int8 kernel |
| `LUMA_PF_ENGRAM_RING` | on | Engram rows go up through a two-slot pinned ring that reuses the staging memory: the distinct rows, put in place by the GPU, in a chunk of several passes; else expanded pass by pass |
| `LUMA_PF_ENGRAM_BF16` | on | Engram rows kept and sent as BF16 bits (exact for these values): half the RAM and PCIe traffic |
| `LUMA_PF_ENGRAM_SMT` | on | The Engram gather threads run on `LUMA_ENGRAM_CPUS` instead of `LUMA_ALL_CPUS`, so they do not preempt the CPU expert pool |
| `LUMA_ENGRAM_SCALE_PACK` | `1` | `N`: the first N Engram layers' FP8 scales are held in locked RAM at 2 bits per value (0.77 GB each for V4.1 Flash, a quarter of the tensor, the same values), so neither decode nor prefill reads them from storage. In the page cache they are evicted by a long prompt's row reads, and every decode step then waits for them. Needs an FP8 table and `LUMA_ENGRAM_WARM_MARGIN_GB` of RAM left; `0` turns it off |
| `LUMA_PF_ENGRAM_SCALE_WARM` | on | The first Engram layer's FP8 scale tensor is read into the page cache at load, when it is not packed (`LUMA_ENGRAM_SCALE_PACK`) |
| `LUMA_ENGRAM_WARM_MARGIN_GB` | `3` | Available host RAM (GiB) that must remain to pack or warm an Engram layer's FP8 scales at load |
| `LUMA_PF_ENGRAM_FP16_ACC` | off | *Experimental.* `1`: use cuBLAS FP16 accumulation with `engram_gate_t_f16` for the multi-pass Engram KV projection in prefill. Changes outputs |
| `LUMA_PF_ENGRAM_ODIRECT` | on | The first Engram layer's FP8 weights are read with O_DIRECT in prefill, so they do not evict the warmed scales |
| `LUMA_PF_ENGRAM_MMAP` | on | The warmed scale tensor is read from a memory mapping instead of one `pread` per row |
| `LUMA_PF_ENGRAM_NOZERO` | on | Skips the single-threaded zero fill of the Engram row buffer before its parallel writes |
| `LUMA_PF_SHIP_OVERLAP` | on | Rows for GPU1 are shipped on GPU0's side stream right after each attention pass, behind the remaining passes |
| `LUMA_PF_CPU_BATCH` | `12` | Parallel output zeroing, sparse row lists and L3-resident expert batching in the CPU share; `0` = off |
| `LUMA_DS_PF_FP16_ACC` | `0` | *Experimental.* cuBLAS GEMMs with FP16 accumulation: `1` GPU0's routed experts, `2` also dense attention and the shared expert. Changes outputs |
| `LUMA_PF_CHUNK_ADAPT` | `0` | When set above `--chunk`: a prompt of more than `--chunk` tokens is read in longer chunks, multiples of 8,192 tokens up to this many, on buffers carved from the memory lent between prompts. A chunk may be as long as fits beside the KV cache at the position it reaches, so a very long prompt starts with longer chunks than it ends with; the plan is the one with the fewest. The first chunk takes the remainder. A text prompt's chunk takes about half the VRAM per token (`LUMA_PF_H_BF16`). Static GPU0 experts stay in place. Changes outputs |
| `LUMA_PF_RUN_AHEAD` | `14336` | With an Engram table, a prompt's first chunk of 22,528 rows or more: this many of its rows go ahead through the first layers while the Engram rows of the others are still being read, how far depending on the chunk's size. Not for prompts with images. `0` = off. With it a first chunk of 61,440 tokens (`LUMA_PF_CHUNK_ADAPT`, `LUMA_HYBRID_MAX`) pays, without it 49,152 is the better limit. Changes outputs |

#### Second GPU in prefill

| Variable | Default | Meaning |
|---|---|---|
| `LUMA_G1_STREAM` | off | *Experimental.* `1`: a three-way hybrid split in which GPU1 also takes arena experts with a medium token count, streamed over PCIe through a 64 MiB staging ring |
| `LUMA_HYBRID_G1_GBS` | `11.5` | GPU1 streaming bandwidth, GB/s, in that split's cost model |
| `LUMA_HYBRID_G1_RES_MS` | `0.18` | GPU1's time per resident expert, ms, in that split's cost model |
| `LUMA_HYBRID_G1_TOK_US` | `1.5` | GPU1 cost per token, microseconds, in that split's cost model |
| `LUMA_G1_OUT_BF16` | off | *Experimental.* `1`: GPU1's partial expert sums go back to GPU0 as bf16 instead of f32 (half the transfer). Changes outputs |
| `LUMA_G1_PF_FUSE` | on | On GPU1, the row gather and the T16 pre-processing of gate and up in one kernel |
| `LUMA_G1_PF_FP16_ACC` | off | *Experimental.* `1`: use cuBLAS FP16 accumulation with direct FP16 EXL3 epilogues on GPU1 routed experts during prefill. Changes outputs |

#### Conversation cache

Each conversation keeps checkpoints at the end of its system prompt, at earlier prompt ends `LUMA_MARK_GAP` tokens
apart and at its newest `LUMA_MARK_RECENT` prompt ends; a prompt resumes from the furthest state its tokens reach.
Conversations displaced by others are parked in host memory.

| Variable | Default | Meaning |
|---|---|---|
| `LUMA_PARK_SLOTS` | `8` | Other conversations parked in host memory at most |
| `LUMA_PARK_GB` | `4` | Host memory, GB, for parked conversations and checkpoints |
| `LUMA_MARK_GAP` | `8192` | Tokens between checkpoints at earlier prompt ends; `0` = no checkpoints |
| `LUMA_TOK_CACHE_MB` | `16` | MB of earlier prompts' text between special tokens, with its token ids, kept so that a conversation's next turn tokenizes only its new messages; `0` tokenizes every prompt whole. The same ids |
| `LUMA_MARK_RECENT` | `8` | Newest prompt ends kept as checkpoints whatever the gap (as many as `LUMA_PARK_GB` holds); `0` = gap-spaced only |
| `LUMA_MID_CKPT` | on | A prefill of several chunks also keeps checkpoints at its own chunk ends, so a prompt that shares only part of it resumes there, with the same values as a cold prefill unless `LUMA_PF_CHUNK_ADAPT` sizes the chunks; `0` = off |
| `LUMA_MID_CKPT_MIN` | the decoder cone (19 windows) | Mid-prompt checkpoints at least this many tokens before the prompt's end (never less than the cone) |
| `LUMA_MID_CKPT_MAX` | `3` | Mid-prompt checkpoints kept per conversation |
| `LUMA_DECODE_SHARE` | `0.5` | With `--slots` above 1: while a prompt is prefilled, the decode rounds between its chunks take this share of the chunk's time |

### Qwen

These apply to both Qwen families unless a row names one.

#### Loading and memory

| Variable | Default | Meaning |
|---|---|---|
| `QW_FAST_LOAD` | on | With `--tier` (the whole expert arena): every expert is read once into the arena by `QW_LOAD_READERS` threads and the GPU store uploaded from there; `0` copies the store from the mapping and the arena holds only the CPU experts |
| `QW_LOAD_READERS` | `16` | Reader threads of that load |
| `QW_PLE_LOCK` | on | Qwen4-35B-A3B: the per-layer embedding table is locked in RAM; `0` reads it through the page cache on demand |
| `QW_EXT` | off | `1`: between prompts the prefill buffers' GPU memory holds the next-ranked experts |
| `QW_PREFILL_LEND_GB` | `10` | GiB of the GPU expert store a long prompt's prefill may borrow; those experts are also copied into the pinned arena at load (RAM) |

#### Prefix cache and requests

The recurrent state cannot be rewound, so the cache keeps whole snapshots of it (`--snapshots`), taken at the prompt's
last message boundary.

| Variable | Default | Meaning |
|---|---|---|
| `QW_HEAD_SNAP` | on | A cold prompt whose first message (a chat's system prompt and tool schemas) ends 2,048 or more tokens in also leaves a head snapshot there, so another conversation that opens the same way resumes after it; `0` = no head snapshots |
| `QW_MID_SNAP` | on | A prompt read on the long-prompt prefill plan also leaves snapshots at up to three of its chunk ends, so a conversation that shares only that much resumes there with the same values as a cold prefill; `0` = no mid snapshots and no short first chunk |
| `QW_MID_SNAP_MIN` | `4096` | Mid snapshots only this many tokens or more before a prompt's end; a cold feed's first chunk is cut short only when this many follow it |
| `QW_PARK_SHARE` | on | A snapshot whose attention rows a longer snapshot of its conversation parks shares them; `0` drops it instead |
| `QW_PARK_MTP_TRIM` | on | Parking trims a short conversation's MTP ring to the positions it holds; `0` parks and restores the full ring |
| `QW_SNAP_ASYNC` | on | A prompt's snapshot copies its recurrent states on a copy stream of their own beside the next pass; `0` copies on the main stream before the next pass. The same snapshot bytes |
| `QW_WARM` | on | The first requests' one-time costs (with `--kv-floor`: the expert reserve, the prefill buffers and plans, the CPU shares' pools, the GEMM library's kernels, every verify window's graph and the drafter's, two snapshot buffers) are paid at load; `0` pays them at first use. The same outputs |
| `QW_TOK_CACHE_MB` | `64` | MB of earlier prompts' text between special tokens, with its token ids, kept so that a conversation's next turn tokenizes only its new messages; `0` tokenizes every prompt whole. The same ids |
| `QW_COST_LEARN` | on | Each request's speculative cost rule starts from the round times earlier requests measured, per context bucket; `0` starts from the fixed seed times. The same tokens |
| `QW_FIRST_EARLY` | on | The first token is streamed before the prompt's end-of-prompt work, and the drafter's cells of the last verify window are enqueued after the first pick; `0` restores the earlier order. The same tokens |

#### Prompt prefill

Prompts run on the batched prefill. Short prompts use the prefill's own buffers in chunks of `QW_PREFILL_CHUNK`; from
`QW_PREFILL_MID_MIN` tokens a prompt borrows GPU memory from the expert store for the mid-size plan, and from
`QW_PREFILL_LEND_MIN` for the long-prompt plan. Unless a row says it changes outputs, a switch leaves them
bit-identical.

| Variable | Default | Meaning |
|---|---|---|
| `QW_PREFILL` | on | `0`: prompts token by token instead of the batched prefill |
| `QW_PREFILL_CHUNK` | `4096` | Tokens per chunk on the prefill's own buffers |
| `QW_PREFILL_SUB` | `2048` | Rows per pass on the own buffers (fewer if memory is short) |
| `QW_PREFILL_RING_MB` | `768` | MB of the own buffers' expert streaming ring (less if memory is short) |
| `QW_PREFILL_MID_MIN` | `3072` | Prompts of at least this many tokens use the mid-size lent plan (below `QW_PREFILL_LEND_MIN`) |
| `QW_PREFILL_MID_CHUNK` | `8192` | Chunk tokens of the mid-size plan |
| `QW_PREFILL_MID_SUB` | `2048` | Rows per pass of the mid-size plan |
| `QW_PREFILL_MID_RING_MB` | `768` | Streaming ring MB of the mid-size plan |
| `QW_PREFILL_LEND_MIN` | `8192` | Prompts of at least this many tokens use the long-prompt plan |
| `QW_PREFILL_LEND_CHUNK` | `32768` | Chunk tokens of the long-prompt plan |
| `QW_PREFILL_LEND_SUB` | `8192` | Rows per pass of the long-prompt plan |
| `QW_PREFILL_LEND_RING_MB` | `1536` | Streaming ring MB of the long-prompt plan |
| `QW_PREFILL_FIRST_CHUNK` | `16384` | A cold prompt's feed on the long-prompt plan runs its first chunk this long, then chunks of `QW_PREFILL_LEND_CHUNK`, so mid snapshots sit at 16,384, 49,152, ... tokens. `0` = chunks of `QW_PREFILL_LEND_CHUNK` from the start. Changes the values of the prompts it cuts, as any chunking does |
| `QW_PREFILL_RES` | `1` | A lent plan's buffers are placed in the elastic cache reserve when it has them free, so the store's slots are not written and nothing is refilled after the prompt; `0` borrows store slots always |
| `QW_PREFILL_PREFETCH` | `4096` | On the own buffers, chunks of at least this many tokens prefetch every non-resident expert |
| `QW_PREFILL_LENT_PREFETCH` | `2048` | The same threshold on lent buffers |
| `QW_PREFILL_AHEAD` | ring capacity from 2,048-token chunks, else `32` | Speculative expert copies in flight at most |
| `QW_PREFILL_CPU` | `0.75` | The CPU's largest share of the prefill's experts, 0-1 |
| `QW_PREFILL_CPU_US` | `25` | CPU cost per expert, microseconds, in the split's cost model |
| `QW_PREFILL_GPU_US` | `80` | GPU cost per expert, microseconds, in the split's cost model |
| `QW_PREFILL_DQ_SIDE` | on | The next layer's dense weights are dequantized on the aux stream under the current layer's experts (a second set of layer weights in place of ring slots); `0` dequantizes each layer's on the main stream before it |
| `QW_PREFILL_DQ_RING_MIN` | `48` | Fewest ring slots a plan keeps beside that second set (fewer: one set) |
| `QW_PREFILL_AQ` | `00` | Activation quantization of the gate / up input (first digit) and of H (second): `0` int8 per 32, `1` per 16, `2` two planes. Built pairs: `00`, `01`, `02`, `10`, `11`, `20`, `22`. Changes outputs |
| `QW_PREFILL_AQ_PLANES` | off | `1`: allocate both second planes when the buffers are made, so any `QW_PREFILL_AQ` works later |
| `QW_PREFILL_I8` | `c` from 16,384-token chunks, else `a` | Tiling of the int8 expert kernels: `a`, `b` or `c` |
| `QW_PREFILL_ATTN` | `grp8` | Attention per group of 8 tokens over the union of their cells; `grp4`; `tok` = one block per token |
| `QW_PREFILL_HCF` | on | The expert-side hc post fused into the next norm |
| `QW_PREFILL_MIX16` | on | The mixers' out step from f16 inputs; `0` from the f32 residual. Changes outputs |
| `QW_PREFILL_QSA` | two-pass | `exact`: the exact QSA selection path. Changes outputs |
| `QW_PF_M1G` | on | EXL3 routed experts as grouped products (`qwen_m1g.cuh`); `0` uses the other expert path |
| `QW_PF_DQ3` | on | The three EXL3 expert matrices dequantized in one launch; `0` = three launches. The same values |
| `QW_PF_F16_FUSE` | on | f32 to f16 conversion fused into the GDN output norm and the grouped attention |
| `QW_PF_HOST_OPT` | on | Host-side overlap, allocation-free expert lists with coalesced uploads, and a direct CPU lookup table |
| `QW_PF_DEV_LOGITS` | on | Prefill logits stay on the device; `0` downloads the last ones |
| `QW_MOE_I8_OPT` | on | Optimized int8 expert kernels and combine |
| `QW_MOE_I8_Q4SB` | on | Coalesced loader for non-repacked IQ4_NL down projections |
| `QW_GDN_CNC16` | on | On compute capability 9.0 and newer with 32 value heads, the GDN chunk scan's 16-wide variant; `0` uses the general scan |
| `QW_PF_GDN_TC` | off | *Experimental.* `1`: the GDN chunk scan on tensor cores |
| `QW_PF_FP16_ACC` | off | *Experimental.* `1`, `2` or `dense`: dense prefill GEMMs with FP16 accumulation in cuBLAS. Changes outputs |
| `QW_FEED_HEAD` | off | `1`: the batched prefill of a prompt's part up to its message boundary also runs the head on its last token (whose logits nothing reads) |

#### Decode

Unless a row says otherwise, these switches choose between kernels with bit-identical results.

| Variable | Default | Meaning |
|---|---|---|
| `QW_CPU_THREADS` | `12` | CPU expert threads of the `luma` Qwen tools when `--cpu-threads` is not given (the server uses `--cpu-threads`) |
| `QW_LOAD_THREADS` | `8` | Load threads of the `luma` Qwen tools (the server uses `--load-threads`) |
| `QW_PREFETCH` | on | Expert lookahead: each layer's next experts predicted on the CPU and loaded into its caches; `0` = off |
| `QW_PREFETCH_TOP` | `16` | Predicted experts per row |
| `QW_PREFETCH_MAX` | `12` | Experts loaded per layer at most |
| `QW_PREFETCH_ROUTER` | `8` | The lookahead router's precision: `8` int8 rows, any other value BF16 |
| `QW_PREFETCH_VNNI` | on | AVX-512 VNNI multi-token router for the prefetch |
| `QW_DENSE_MMA` | `1` | Dense GEMVs on fp16 tensor cores with activations in two f16 parts; `2` one part; `0` f32 on CUDA cores. Changes outputs |
| `QW_FEW_MMA` | on | GEMVs of fewer than 2,048 rows on tensor cores too; `0` on CUDA cores |
| `QW_MIX_MMA` | on | The hc mixers on tensor cores; `0` on CUDA cores |
| `QW_SK2` | on | BF16 GEMVs of fewer than 1,024 rows (the router: 257) run 2 rows a block instead of 4, so more SMs work; the same arithmetic |
| `QW_PLE_PAR` | on | Qwen4-35B-A3B: the per-layer embedding step processes the tokens of a multi-token pass in parallel; `0` = the sequential kernel |
| `QW_BRANCH` | on in passes whose experts are all on the GPU | The shared expert beside the routed experts, the GDN alpha / beta GEMV beside qkvz and the indexer projection beside q / k / v run on the aux stream as graph branches. `0` = never; any other value = always |
| `QW_PF_L2` | on in passes whose experts are all on the GPU | Kernels that request their weights into L2 before the programmatic-dependent-launch wait: the q8r tensor-core GEMVs and the hc mixer halves, and the high-bit EXL3 expert GEMVs. `0` = never; any other value = always (for the GEMVs and mixers) |
| `QW_EXP_FAST` | `1` | Specialized per-quantization GPU expert kernels: `1` gate / up and down, `2` gate / up only, `3` down only, `0` the generic kernels |
| `QW_M1D_HI_OPT` | on | High-bit EXL3 decode extraction with warp synchronization |
| `QW_T16_PAR` | on | EXL3 layers of K >= 8: SwiGLU and the down's preparation in one launch, the token's picks summed in parallel; `0` = the separate kernels |
| `QW_MIXM_OPT` | on | The 2-row hc mixer kernel |
| `QW_MIXM_B_OPT` | on | The double-buffered second mixer half |
| `QW_MIXM_CL` | on | On compute capability 9.0 and newer, the hc mixer halves as clusters of 4 thread blocks sharing slice sums; `0` uses the non-cluster kernels |
| `QW_MIXM_B_NW` | `2` | Warps per block of the cluster mixer's second half, 1-4 |
| `QW_MIXM_PDL` | `1` | Early launch of the kernel after the cluster mixer's second half: `0` none, `1` at once, `2` once each thread's weights have arrived |
| `QW_MIXM_L2PF` | on | The cluster mixer requests the next mixer's weights into L2 |
| `QW_MMA_NO_OVLD` | on | Dense MMA GEMVs skip the discarded final-tile weight load |
| `QW_ATTN_OPT` | on | Strided q / k / v and index preparation, batched index pooling, multi-token histogram |
| `QW_ATTN_DECODE_OPT` | on | Decode attention's empty-split early exit, shared combine and direct index histogram |
| `QW_GDN_V8` | on | The 8-row GDN verify kernel for windows of up to 8 tokens |
| `QW_GDN_CL` | on | On compute capability 9.0 and newer, the clustered GDN verify kernel for 48 value heads |
| `QW_PICKER_OPT` | on | Fast GPU top-k and mapped-host sampler |
| `QW_PICKER_BITONIC` | on | Warp-bitonic top-k and sample merge (with `QW_PICKER_OPT`) |
| `QW_STAGE_ASYNC` | on | Double-buffered asynchronous decode input staging |
| `QW_TIER_OVERLAP` | on | The adaptive tier's selection overlapped with decode, with allocation-free scratch |
| `LUMA_MTP_GRAPHS` | on | The MTP drafter on CUDA graphs; `0` launches it kernel by kernel |
| `QW_MTP_GRAPH` | on | CUDA graphs for the MTP drafter's begin step (with `LUMA_MTP_GRAPHS`) |
| `QW_MTP_BATCH` | on | The MTP drafter's prefill of 64 or more tokens batched on tensor cores; `0` = token by token |

#### Speculative decoding

| Variable | Default | Meaning |
|---|---|---|
| `QW_LOOKUP_FAST` | on | When the context holds a long exact repeat and prompt-lookup acceptance is high, the DFlash2 forward is skipped and the copied window verified directly (exact) |
| `QW_LOOKUP_FAST_MIN` | `12` | Repeat length, in tokens, that takes that path |
| `QW_DF2_Q8` | `1` | Qwen4-35B-A3B with `--dflash`: the drafter's large matrices as Q8_0 (drafts may differ from the BF16 weights'; the output cannot); `gemv` runs them through the target's tensor-core GEMV; `0` or `bf16` keeps BF16 as published |
| `QW_DF2_OPT` | on | DFlash2 optimizations: RoPE before the dependency wait, empty-chunk skip, padded head |
| `QW_DF2_HEAD_PAD` | on | The DFlash2 head's rows padded to a multiple of 16 (with `QW_DF2_OPT`) |
| `QW_DF2_HOST_CB` | off | `1`: the DFlash2 selector codebooks (254 MB) in pinned host RAM read through zero-copy instead of GPU memory (slower decode, more GPU memory for experts) |

### Debug

All of these are diagnostic.

#### Logs and profiles

| Variable | Default | Meaning |
|---|---|---|
| `LUMA_PROF` | off | *Set (any value).* Time per section (the file tier included), printed by `luma gen` per token; prefill also prints Engram gather times. `host` also adds host time per section |
| `LUMA_EVPROF` | off | *Set (any value).* Timed GPU events per decode layer and stage on both GPUs; `luma gen` prints ms per token for each stage |
| `LUMA_T16_PROF` | off | `1`: `forward_t16`'s per-phase worker times, printed by `luma gen` |
| `LUMA_VRAM_LOG` | off | *Set (any value).* Device memory per load stage and after prefill and decode |
| `LUMA_ARENA_HASH` | off | *Set (any value).* SHA-256 of the whole arena and of GPU0's expert store after loading (outside the load timer), to compare loaders |
| `LUMA_ROUTES` | off | *Set (any value).* Print expert picks of the first 4 positions (GPU path and CPU reference) |
| `LUMA_LOG_ROUTES` | off | `FILE`: append one line `position layer [picks]` per decode layer in the host-synchronous expert path (`LUMA_SYNC_MOE`) |
| `LUMA_ROUTE_LOG` | | Not read by the engine; only listed among the variables the Qwen disk cache's fingerprint ignores |
| `LUMA_DUMP` | off | `DIR`: per-layer residual streams of the first 4 positions, CPU reference and GPU, for comparison |
| `LUMA_LANE_CHECK` | off | `1`: the GPU lane's blocks computed on both sides; the CPU's are used and the count of GPU0's raw outputs that differ is printed |
| `QW_TAPS` | off | `L0,L1,...`: every step appends named intermediate values of those layers to `QW_TAP_DIR/<key>.f32` (CUDA graphs off) |
| `QW_TAP_DIR` | `.` | Directory of the `QW_TAPS` files |
| `QW_PF_TAPS` | none | `L1,L2,...`: the prefill keeps the attention-side mixer input rows of these layers in the last chunk (the DFlash drafter's context features) |
| `QW_PREFILL_PROF` | off | `1`: timed events between prefill stages on the main stream |
| `QW_PREFILL_USTATS` | off | `1` (with `QW_PREFILL_PROF`): attention union-size statistics; syncs once per attention layer |
| `QW_PREFILL_QSA_CHECK` | off | `1`: after each pass also run the exact QSA selection and count the tokens whose selection differs |

#### Old code paths and wrong-output switches

| Variable | Default | Meaning |
|---|---|---|
| `LUMA_SYNC_MOE` | off | *Set (any value).* The old host-synchronous expert path |
| `LUMA_MOE_DEVICE` | off | *Set (any value).* Device-driven expert kernels in the synchronous path |
| `LUMA_OLD_MOE` | off | *Set (any value).* GPU experts keep their GGUF blocks and run the old kernels instead of the repacked int8-mma ones |
| `LUMA_OLD_M1F` | off | *Set (any value).* EXL3 dense decode GEMVs run the unpipelined kernel (the same outputs) |
| `LUMA_OLD_ATTN` | off | *Set (any value).* Decode attention for up to 8 queries runs the serial single-kernel version |
| `LUMA_DQ_OLD` | off | *Set (any value).* Prefill dequantization one value per thread instead of eight (identical values) |
| `LUMA_HC_OLD` | off | *Set (any value).* Prefill hc mix dots one block per mix |
| `LUMA_HC_DOTS_T` | off | *Set (any value).* Prefill hc mix dots one token per block instead of 12 tokens x 12 mixes |
| `LUMA_CPU_NOOP` | off | `1`: skip the CPU experts to time the bare handoff. Wrong output |
| `LUMA_SKIP_EXPERTS` | off | `1`: skip the routed experts. Wrong output |

#### Command-line tools and tests

| Variable | Default | Meaning |
|---|---|---|
| `LUMA_GEN_TURN2` | off | `luma gen`: `N` runs a second turn as a server conversation would, the prompt's first N tokens again then 32 decode steps, and reports its timing and logits hash |
| `QW_KV_ELASTIC` | off | `luma qwen-gen` / `qwen-tf`: `FLOOR` maps the server's elastic caches with that floor for the run |
| `QW_MTP_ONLY` | off | `luma qwen-gen` with `--mtp`: `1` skips the plain run and runs only the speculative one |
| `QW_SPEC_CFG` | the tool's rule | `luma qwen-gen`: `server` uses the server's speculative window rule (the cost rule with the fixed seed, prompt lookup) |
| `QW_DFLASH` | off | `luma qwen-gen`: `PATH` of a DFlash2 drafter; the same greedy tokens with DFlash2 drafts, checked against plain decoding |
| `QW_DF2_MINP` | off | With `QW_DFLASH`: take the leading drafts of selector probability at least this, instead of the cost rule |
| `QW_DF2_VOCAB` | off | With `QW_DFLASH`: a draft vocabulary file restricting the drafter's head |
| `QW_DF2_DUMP` | off | With `QW_DFLASH`: `FILE` gets every draft's anchor, position, tokens and probability bits |
| `QW_PF_DUMP` | off | `luma qwen-gen`: `FILE` gets the prefill's last logits and every recurrent state region (f32), for byte comparisons |
| `QW_VERIFY_AT` | `0` | `luma qwen-gen --verify-t`: prompt position of the verify window checked against step-by-step decoding |
| `QW_PREFIX_WIN` | off | *Set (any value).* With `--verify-t`: the prompt before `QW_VERIFY_AT` runs in verify windows instead of token by token |
| `QW_TF_T` | `1` | `luma qwen-tf`: `k` >= 2 runs the tokens in verify windows of k, each kept whole, and writes every row's logits and final residual |
| `QW_TF_PREFILL` | off | `luma qwen-tf`: `1` runs the tokens through the batched prefill (one chunk) and takes every position's logits from it |
| `LUMA_TEST_CPUS` | `0-5` | CPU list (`a,b,...`) of the T16 pool tests |
| `LUMA_BENCH_CPUS` | | `cpubench`: at least 3 comma-separated CPUs: the single-thread CPU, the pool's, the caller's |

Tests that need model data read further variables; see [development](development.md).

### CPU placement

The CPU expert pool, the thread issuing GPU work and the helpers are pinned to fixed CPUs. The defaults suit a
16-core / 32-thread CPU; on a host or cgroup whose allowed CPUs (`sched_getaffinity`) do not include a default, the
engine falls back within the allowed set (given in parentheses). Set the variables to override them.

| Variable | Default | Meaning |
|---|---|---|
| `LUMA_POOL_CPUS` | `0-13` (the allowed CPUs except the main and worker CPUs) | Candidate CPUs of the CPU expert pool |
| `LUMA_CPU_THREADS` | all of `LUMA_POOL_CPUS` | Expert pool threads (the first N of them); also the hybrid prefill's CPU share |
| `LUMA_MAIN_CPU` | `15` (the last allowed CPU) | The thread issuing GPU work |
| `LUMA_WORKER_CPU` | `14` (the last allowed CPU other than the main one) | The CPU expert worker's coordinator |
| `LUMA_AUX_CPUS` | `29,30,31` (the last 3 allowed) | Helpers: dashboard sampler, file cache, Engram reads |
| `LUMA_COLD_CPUS` | `LUMA_AUX_CPUS` | File-tier read-ahead helpers |
| `LUMA_PREFILL_PIN_CPUS` | `24-27` (the last 4 allowed) | Prefill's pinned-staging helpers |
| `LUMA_SAMPLE_CPUS` | `16-23` (the first 8 allowed) | The server sampler's helper threads |
| `LUMA_ENGRAM_CPUS` | `16-31` (all allowed) | Prefill's Engram gather threads (with `LUMA_PF_ENGRAM_SMT`) |
| `LUMA_ALL_CPUS` | `0-31` (all allowed) | Every CPU the engine may use |
