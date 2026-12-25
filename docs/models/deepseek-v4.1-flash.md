# DeepSeek V4.1 Flash

[Documentation index](../README.md) · [Back to the README](../../README.md)

Luma serves both releases of DeepSeek V4.1 Flash, [1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017)
and [1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214): one architecture, detected from the model
file. Context up to 1,048,576 tokens, image input, and the Chat Completions, Responses and Messages APIs. It is the
family Luma was built for: experts in up to four tiers (GPU0, an optional second GPU, a pinned RAM arena and NVMe),
several requests decoded together (`--slots`), and conversations parked in RAM and optionally on disk.

## Files

| File | Option | Notes |
|---|---|---|
| A GGUF of the routed experts and the dense layers (the first shard of a split set) | `--model` | Or a Hugging Face checkpoint directory with `ds41-engram.json`, the Engram constants a GGUF export carries in its metadata |
| The official checkpoint's Engram tables (`model-00047-of-00048.safetensors`, `model-00048-of-00048.safetensors` and `model.safetensors.index.json`), or a GGUF Engram table | `--engram` | Required: the engine refuses to load without it. The FP8 tables stay on NVMe and are read per token |
| `tokenizer.json` of the official checkpoint | `--tokenizer` | |
| An expert ranking, `expert-rank.json` | `--rank` | Orders experts by how often the router picks them, so the most used land in the fastest tier |
| `vision.safetensors` next to the model | `--vision`, `--no-vision` | Image input. `luma vision-extract CHECKPOINT OUT` copies the vision tower out of the official checkpoint |
| An EXL3 checkpoint's dense half | `LUMA_DENSE_EXL3=DIR` | Attention, shared expert and head in 6-bit EXL3 instead of the GGUF's Q8_0: about 2 GB of VRAM back for experts |

Weight formats:

- **Routed experts:** T16 trellis experts (1.5, 2 and 2.5 bits), EXL3 `mul1` experts (1.5, 2, 2.5 and 3 bits)
  converted from exllamav3 checkpoints, and the ggml types Q2_0, PTQ1_0, Q2_K, Q3_K, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS,
  IQ2_S, IQ3_XXS and MXFP4. Formats can be mixed per expert and per projection.
- **Dense layers:** Q8_0, Q6_K, Q5_K, BF16 and F32, or an EXL3 dense checkpoint (`LUMA_DENSE_EXL3`).
- **Engram:** the FP8 tables of the official checkpoint, or a GGUF Engram table.

Details: [formats](../formats.md).

### Published quants of 1214

Three EXL3 quants of 1214, sized so every routed expert fits in 56 GB of VRAM (two GPUs) plus a 110 GB RAM arena,
with no expert read from NVMe at 1M context. They hold the experts and the dense half (attention, shared experts and
head at 6 bits, embedding, router, norms, BF16 vision tower); the Engram tables stay in the official checkpoint.

| Repository | Size | Routed experts | Lucebox KL | Status |
|---|---:|---|---:|---|
| [`joaosump/DeepSeek-V4.1-Flash-1214-EXL3-2.25bpw-v3`](https://huggingface.co/joaosump/DeepSeek-V4.1-Flash-1214-EXL3-2.25bpw-v3) | 161.15 GB | 152.5 GB, 2.244 bpw: 1.5 / 2 / 3 bits per expert | 0.0768 | recommended |
| [`joaosump/DeepSeek-V4.1-Flash-1214-EXL3-2.25bpw-v2`](https://huggingface.co/joaosump/DeepSeek-V4.1-Flash-1214-EXL3-2.25bpw-v2) | 161.15 GB | 152.5 GB, 2.244 bpw: 1.5 / 2 / 3 bits per expert | 0.0816 | |
| [`joaosump/DeepSeek-V4.1-Flash-1214-EXL3-2.25bpw`](https://huggingface.co/joaosump/DeepSeek-V4.1-Flash-1214-EXL3-2.25bpw) (v1) | | 145.4 GB: 2.0 / 2.5 bits per expert | 0.1316 ¹ | |

Lucebox KL: top-256 KL divergence against the lossless 1214 model (its official MXFP4 experts) on 8 x 1,024 tokens of
Lucebox's evaluation set, the mean of two expert placements; lower is closer to the original. ¹ v1 was measured in an
earlier run of the same evaluation, on an earlier Luma build.

What changed between them:

- **v1:** quantized with exllamav3 (trellis, `mul1` codebook) with affinity-weighted Hessians on 262,144 calibration
  tokens; each expert's width (2.0 or 2.5 bits) set from how often the router picks it. Its 6-bit dense half is
  shared by v2 and v3 byte for byte.
- **v2:** new routed experts from exllamav3 1.7.4's quantizer with its default MoE calibration on 229,264 tokens
  (exllamav3's default calibration mix plus agentic coding conversations). Per expert, 2-bit error is 26% below v1's.
  A budgeted planner picks each expert's width from its routing share, the layer's measured sensitivity and each
  candidate's error, at most two width pairs per layer: 9,752 experts at 2 bits, 4,003 at 3, 809 at 1.5, and 796
  2-bit experts of layers 18-22 from lucataco's
  [2.9 bpw quant](https://huggingface.co/lucataco/DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw).
- **v3:** 3,315 more experts at 1.5 bits in the 19 layers where the planner gained most, the least routed first. The
  bytes they free go to 3-bit gate / up and down on the most routed experts: 6,190 experts have a 3-bit down
  projection (v2: 4,003). 6% lower KL than v2, decode 3-4% slower (fewer of the larger experts fit in VRAM).

Each repository's `expert_map.json` lists every expert matrix's width and source.

> [!IMPORTANT]
> Luma reads EXL3 experts from a GGUF. Running these quants needs two things that are not in this repository yet: a
> per-expert mix step that writes their experts into Luma's GGUF types (`quant/splice_exl3m1.py` takes one width per
> layer and projection, and these quants mix widths within a layer), and a 1214 dense-half GGUF to put them in. The
> measurements on this page were made with such conversions. The 1017 path below runs with public files only.

## Download

DeepSeek V4.1 Flash 1017 with dsx's T16 experts (130.9 GB of routed experts), the expert ranking and the vision
weights, plus the Engram tables and tokenizer of the official checkpoint:

```bash
pip install -U huggingface_hub

hf download lxe/DeepSeek-V4.1-Flash-1017-dsx-t16 --local-dir dsx-t16

hf download deepseek-ai/DeepSeek-V4.1-Flash-1017 --local-dir DeepSeek-V4.1-Flash-1017 \
  --include model.safetensors.index.json tokenizer.json \
            model-00047-of-00048.safetensors model-00048-of-00048.safetensors
```

Other 1017 expert sets, such as turboderp's [EXL3](https://huggingface.co/turboderp/DeepSeek-V4.1-Flash-1017-exl3)
quants (one width per layer), are converted with [`quant/splice_exl3m1.py`](../../quant/README.md).

For 1214, the Engram tables and tokenizer come from the 1214 checkpoint the same way, and the published quants
download whole:

```bash
hf download deepseek-ai/DeepSeek-V4.1-Flash-1214 --local-dir DeepSeek-V4.1-Flash-1214 \
  --include model.safetensors.index.json tokenizer.json \
            model-00047-of-00048.safetensors model-00048-of-00048.safetensors
hf download joaosump/DeepSeek-V4.1-Flash-1214-EXL3-2.25bpw-v3 --local-dir DeepSeek-V4.1-Flash-1214-EXL3-v3
```

## Run

One GPU, 128K context:

```bash
./target/release/luma-server \
  --model dsx-t16/DeepSeek-V4.1-Flash-1017-dsx-t16.gguf \
  --engram DeepSeek-V4.1-Flash-1017 \
  --tokenizer DeepSeek-V4.1-Flash-1017/tokenizer.json \
  --rank dsx-t16/expert-rank.json \
  --ctx 131072 --gpu0-gb=-1.5 --arena-gb 100 \
  --host 0.0.0.0 --port 8090
```

- `--gpu0-gb` sets the GPU memory for experts; a negative value means all free memory except that many GB.
- `--arena-gb` sets the pinned RAM arena; experts that fit in neither tier are read from the model file.
- A `vision.safetensors` next to the model enables image input; `--no-vision` turns it off.

The full window on two GPUs, as on the [benchmarks](../benchmarks.md)' reference machine (RTX 5090 as the first
GPU, RTX 3090 as the second):

```bash
LUMA_DENSE_EXL3=/models/exl3-dense \
./target/release/luma-server \
  --model /models/deepseek-1214/mix-00001-of-00005.gguf \
  --engram /models/DeepSeek-V4.1-Flash-1214 \
  --tokenizer /models/DeepSeek-V4.1-Flash-1214/tokenizer.json \
  --rank /models/expert-rank.json \
  --ctx 1048576 --chunk 16384 --gpu0-gb=-0.6 --gpu1-gb=-0.4 --arena-gb 110 \
  --host 0.0.0.0 --port 8090
```

- `--gpu1-gb` gives the second GPU's memory to experts. The dense half, the KV cache and the hot experts stay on
  the first GPU.
- `--chunk` is the prefill chunk in tokens (default 4,096); the prefill buffers grow with it.
- The server answers `503` while it loads; `/health` returns `200` once the model is in.
- Thinking is on by default: `"reasoning_effort"` selects the effort, `"none"` (or Anthropic's
  `"thinking": {"type": "disabled"}`) turns it off.
- `LUMA_KV_DISK_DIR` keeps parked conversations on disk across restarts with the same model and options, engine updates included.

Request fields and endpoints: [API](../api.md).

## Memory

- **GPU.** The first GPU holds the dense layers, routers, the KV cache, the prefill buffers and the most used
  experts. At 1M context on the reference machine: attention, shared expert, router and their caches 7.28 GB (the
  compressed KV cache and states 0.76 GB, the index keys 0.38 GB), the head 0.50 GB, prefill buffers 5.36 GB and
  19.33 GB of experts, 0.12 GB free after a prompt. Between prompts the prefill buffers can hold about 500 more
  experts (`LUMA_LEND`). A second GPU holds experts only.
- **RAM.** The arena is pinned memory: plan about 128 GB of RAM for a 2 to 3 bit model. On the reference machine
  (128 GB) a 110 GB arena leaves enough for the rest; at 112 GB the server paged its own memory through swap.
- **NVMe.** Experts in neither tier are read through the page cache, at about twice an arena expert's cost per
  decode call, with read-ahead of the predicted ones. The Engram tables (about 200 GB of FP8 rows) are read per
  token from the same disk.

The v3 quant on the reference machine at 1M context: 3,719 experts in VRAM (+488 lent between prompts), 11,641 in a
109.5 GB arena, none on NVMe.

## Quality and speed

The published 1214 quants on the reference machine, Luma 1.0.0, 1M context, the same boot for v2 and v3:

| | v2 | v3 |
|---|---:|---:|
| Lucebox KL (top-256, two placements) | 0.0816 | **0.0768** |
| Perplexity, held-out agentic coding conversations (64 x 2,048 tokens) | 9.672 | **9.549** |
| Perplexity, agentic set (16 x 1,024 tokens) | **5.200** | 5.265 |
| Decode, warm agentic text, teacher-forced | **77.2 tok/s** | 74.1 tok/s |
| Decode, agentic coding conversations after 15K-token prompts, teacher-forced | **77.4 tok/s** | 74.7 tok/s |
| Agentic task suite through the server (12 tasks) | **64.5 tok/s** | 62.4 tok/s |

dsx-t16 (1017) on one RTX 3090 (from the engine's measurements of the lent tail): agentic text (16 x 1,024 tokens)
35.0 tok/s, Lucebox's set 30.0 tok/s at KL 0.1918 and 81.71% top-1 agreement; with `LUMA_LEND=1 LUMA_LEND_ADAPT=1
LUMA_LEND_RESELECT=256`, 41.7 and 38.9 tok/s at KL 0.1879.

Prefill and long-context numbers: [benchmarks](../benchmarks.md). `luma eval` measures a model's KL, top-1 agreement
and perplexity against teacher log-probabilities ([development](../development.md)).

## Options

DeepSeek V4.1 Flash's options are in [Settings](../settings.md#deepseek-v41-flash-options), its environment variables
in [Settings: DeepSeek V4.1 Flash](../settings.md#deepseek-v41-flash); the server options all families share in
[Server options](../settings.md#server-options). The ones most often changed:

- Placement: `--gpu0-gb`, `--gpu1-gb`, `--arena-gb`, `--rank`; `LUMA_RANK_COUNTS` orders experts by counts of live
  traffic (`LUMA_ROUTE_COUNTS` records them).
- Lent prefill memory: `LUMA_LEND`, `LUMA_LEND_ADAPT`, `LUMA_LEND_RESELECT`: more experts on the GPU between
  prompts, faster decode; outputs change at rounding level, as with any placement change.
- Draft model: `LUMA_DSPARK`, on an RTX 50: the checkpoint's own draft layers, packed by
  [`quant/dspark_pack.py`](../../quant/README.md#deepseeks-draft-model); the same replies at the same placement.
- Throughput: `--slots`, `--chunk`.
- Conversation cache: `LUMA_PARK_SLOTS`, `LUMA_PARK_GB`, `LUMA_KV_DISK_DIR`, `LUMA_KV_DISK_GB`.
- Options that change outputs, off by default: `LUMA_DEFER` (expert deferral), `LUMA_ROUTE_BIAS`, `LUMA_ABLATE`
  (run-time directional ablation, switchable per request with `"ablate"`).

Placement, prefill and kernel tuning variables: [Settings: Debug](../settings.md#debug) and
[CPU placement](../settings.md#cpu-placement); how the tiers work: [architecture](../architecture.md).
