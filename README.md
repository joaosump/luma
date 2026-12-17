<p align="center">
  <img src="docs/luma-icon.png" width="168" alt="Luma">
</p>

<p align="center">
  <strong>Frontier mixture-of-experts models on a single GPU.</strong><br>
  A Rust and CUDA inference engine and API server with tiered expert offloading.
</p>

<p align="center">
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-blue"></a>
  <img alt="Rust" src="https://img.shields.io/badge/rust-stable-b7410e?logo=rust&logoColor=white">
  <img alt="CUDA 13" src="https://img.shields.io/badge/CUDA-13-76b900?logo=nvidia&logoColor=white">
  <img alt="Linux x86-64" src="https://img.shields.io/badge/platform-Linux%20x86--64-lightgrey?logo=linux&logoColor=white">
</p>

<p align="center">
  <a href="#features">Features</a> ·
  <a href="#supported-models">Models</a> ·
  <a href="#installation">Installation</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#api">API</a> ·
  <a href="#dashboard">Dashboard</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#configuration">Configuration</a> ·
  <a href="#acknowledgements">Acknowledgements</a>
</p>

Luma runs very large mixture-of-experts (MoE) language models on a single workstation: one NVIDIA GPU, a large
pool of system memory and fast NVMe storage. Every routed expert is placed in one of three tiers by how often it is
used: GPU memory, a pinned RAM arena executed by CPU kernels, or NVMe through the page cache. The model is served
through OpenAI- and Anthropic-compatible APIs with a built-in monitoring dashboard.

> [!NOTE]
> Luma is under active development. Command-line options, environment variables and file formats may change
> between versions.

## Features

- **Tiered expert offloading.** Frequently routed experts live in GPU memory, most of the rest in a pinned RAM arena
  computed in place by SIMD CPU kernels, and the least used are read from NVMe on demand.
- **Exact routing.** Every token runs the experts the router selected. Options that change which experts run are
  opt-in.
- **Three models, one server.** DeepSeek V4.1 Flash (the 1017 and 1214 releases), Qwen3.8-Flash-Next and
  Qwen4-35B-A3B, detected from the model file.
- **Long context.** Up to 1M tokens for DeepSeek V4.1 Flash, with attention caches kept in the model's own compact
  encodings.
- **Many weight formats.** ggml IQ and K-quants, T16 trellis experts and EXL3 experts, mixed per expert and per
  projection, with decoders tested bit-exact against their reference implementations.
- **Built for agents.** Prompt caching across turns, conversations parked in host memory (and optionally on disk)
  and resumed, tool calling, reasoning controls and image input.
- **Speculative decoding.** Multi-token-prediction drafts with prompt lookup for Qwen3.8-Flash-Next and
  Qwen4-35B-A3B, or a DFlash2 block drafter for Qwen4-35B-A3B, producing the
  same output as plain decoding.
- **Observability.** A live dashboard, a JSON metrics API and a chat playground, served by the engine itself.

## Supported models

| Model | Weights | Context | Images | APIs |
|---|---|---|:---:|---|
| DeepSeek V4.1 Flash ([1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017), [1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)) | GGUF export of the experts and dense layers; Engram tables from the official FP8 checkpoint | 1,048,576 | ✓ | Chat Completions, Responses, Messages |
| [Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) | GGUF (`qwen4exp` architecture) | 262,144 | ✓ | Chat Completions, Messages |
| [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) | GGUF (`qwen4exp` architecture) with a per-layer embedding table | 524,288 | ✓ | Chat Completions, Messages |

<details>
<summary>Weight formats</summary>

**DeepSeek V4.1 Flash**

- Routed experts: T16 trellis experts (1.5, 2 and 2.5 bits), EXL3 experts converted from exllamav3 checkpoints, and
  the ggml types Q2_0, PTQ1_0, Q2_K, Q3_K, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS and MXFP4. Formats can be
  mixed per expert and per projection.
- Dense layers: Q8_0, Q6_K, Q5_K, BF16 and F32, or an EXL3 dense checkpoint (`LUMA_DENSE_EXL3`).
- Engram: the FP8 tables of the official checkpoint, or a GGUF Engram table (required).

**Qwen3.8-Flash-Next**

- Unsloth's dynamic GGUF quantizations; development and testing use `UD-IQ3_XXS`.

**Qwen4-35B-A3B**

- Unsloth's GGUF quantizations, with the per-layer embedding table from Unsloth's `engram/` folder (`--ple`; the BF16
  one is lossless); development and testing use `Q8_0`.
- Drafts: the model's own MTP layer, part of Unsloth's GGUF (`--mtp embedded`), or RadixArk's
  [DFlash2 drafter](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) (`--dflash`).

</details>

## Installation

### Requirements

- **OS and CPU:** Linux on x86-64 with AVX2 and FMA. AVX-512 kernels (BW, VNNI, VBMI) are used when available; the
  CPU kernels of the ggml types (IQ*, Q2_K, Q8_0, MXFP4, ...) also need AVX-VNNI, and without it run a scalar fallback.
- **GPU:** an NVIDIA GPU with at least 24 GB of memory whose compute capability the build includes: the default
  `CUDA_ARCHS=86,120` runs on 8.6-8.9 (e.g. RTX 3090, RTX 4090) and 12.x (RTX 5090); add others to `CUDA_ARCHS` (see
  below). DeepSeek V4.1 Flash can use a second GPU as an additional expert store.
- **Toolchain:** the CUDA Toolkit 13 with a matching driver, and a recent stable Rust toolchain (edition 2024 needs
  1.85 or newer; built and tested with 1.100).
- **Memory:** enough system RAM for the experts that do not fit in GPU memory. About 128 GB for DeepSeek V4.1 Flash at
  2 to 3 bits per weight; with less, more experts are read from NVMe. Qwen3.8-Flash-Next keeps its experts in pinned
  RAM: plan for about 96 GB with the default caches.
- **Storage:** a fast NVMe SSD with room for the weights.

### Build from source

```bash
git clone https://github.com/joaosump/luma.git
cd luma/engine
cargo build --release --features cuda
```

Releases are tagged `vMAJOR.MINOR.PATCH` (semantic versioning) and listed on the
[releases page](https://github.com/joaosump/luma/releases); `main` is the latest release. To build a given release,
check out its tag (`git checkout v1.0.0`) before building.

The build produces `target/release/luma-server` (the API server), `target/release/luma` (command-line tools) and
`target/release/cpubench` (CPU kernel benchmarks, see the [engine reference](engine/README.md)); `--version` prints the
version and the git commit it was built from.
`CUDA_ARCHS` selects the GPU compute capabilities to compile for (SASS only, no PTX), for example `CUDA_ARCHS=86` or
`CUDA_ARCHS=86,90,120` (default `86,120`). The build finds `nvcc` in `/usr/local/cuda-13/bin`, `/opt/cuda/bin`,
`/usr/local/cuda/bin`, then `PATH`; `NVCC=/path/to/nvcc` overrides that.

`engine/.cargo/config.toml` compiles for the build host's CPU (`-C target-cpu=native`), so a binary built on an
AVX-512 machine may not run on an AVX2-only one. For a portable binary set `RUSTFLAGS`, which replaces that flag:
`RUSTFLAGS="-C target-cpu=x86-64-v3" cargo build --release --features cuda`.

Without `--features cuda` the build has no GPU code: `luma ref`, `luma spec` and `luma vision-extract` work,
`luma-server` runs only with `--mock` (which still reads the family's tokenizer: `--tokenizer` for DeepSeek V4.1, the
GGUF given as `--model` for Qwen3.8), and the other `luma` commands are absent.

```bash
cargo test --release                    # formats, numerics, CPU kernels and the server
cargo test --release --features cuda    # adds the GPU kernel tests
```

### Download a model

**DeepSeek V4.1 Flash** needs a GGUF export of the experts and dense layers, and the two shards of the official
checkpoint that hold the Engram tables:

```bash
pip install -U huggingface_hub

# experts and dense layers (T16), the expert ranking and the vision weights
hf download lxe/DeepSeek-V4.1-Flash-1017-dsx-t16 --local-dir dsx-t16

# Engram tables and tokenizer from the official checkpoint
hf download deepseek-ai/DeepSeek-V4.1-Flash-1017 --local-dir DeepSeek-V4.1-Flash-1017 \
  --include model.safetensors.index.json tokenizer.json \
            model-00047-of-00048.safetensors model-00048-of-00048.safetensors
```

Other expert sets, such as [EXL3](https://huggingface.co/turboderp/DeepSeek-V4.1-Flash-1017-exl3) or per-expert
mixes, are built with the tools in [`quant/`](quant/README.md).

**Qwen3.8-Flash-Next** loads Unsloth's GGUF directly:

```bash
hf download unsloth/Qwen3.8-Flash-Next-GGUF --local-dir Qwen3.8-Flash-Next-GGUF \
  --include "UD-IQ3_XXS/*" mmproj-BF16.gguf
```

**Qwen4-35B-A3B** loads Unsloth's GGUF and its per-layer embedding table:

```bash
hf download unsloth/Qwen4-35B-A3B-GGUF --local-dir Qwen4-35B-A3B-GGUF \
  --include "Q8_0/*" engram/Qwen4-35B-A3B-engram-BF16.gguf_file mmproj-BF16.gguf
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir Qwen4-35B-A3B-Dflash2   # optional drafter
```

## Quick start

### DeepSeek V4.1 Flash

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
- `--rank` orders experts by how often they are routed, so the most used land in the fastest tier.
- A `vision.safetensors` next to the model enables image input; `--no-vision` turns it off.

### Qwen3.8-Flash-Next

```bash
./target/release/luma-server \
  --model Qwen3.8-Flash-Next-GGUF/UD-IQ3_XXS/Qwen3.8-Flash-Next-UD-IQ3_XXS-00001-of-00004.gguf \
  --ctx 262144 --kv-int8 --expert-gb 12 \
  --host 0.0.0.0 --port 8090
```

- `--expert-gb` sets the GPU memory for resident experts; the rest run on the CPU (`--cpu-threads`, default 8).
- Image input: add `--mmproj Qwen3.8-Flash-Next-GGUF/mmproj-BF16.gguf` and `--vision-encoder` with the path to
  [Strata](https://github.com/Niko1221/Strata)'s `strata-vision` encoder.
- Speculative decoding: add `--mtp` and `--mtp-draft-vocab` with an MTP draft layer and draft vocabulary in Strata's
  format.

### Qwen4-35B-A3B

```bash
./target/release/luma-server \
  --model Qwen4-35B-A3B-GGUF/Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf \
  --ple Qwen4-35B-A3B-GGUF/engram/Qwen4-35B-A3B-engram-BF16.gguf_file \
  --ctx 262144 --kv-int8 --expert-gb 20 \
  --mtp embedded \
  --host 0.0.0.0 --port 8090
```

- `--ple` takes the per-layer embedding table; it is read into host memory.
- Speculative decoding: `--mtp embedded` uses the model's own MTP layer; `--dflash Qwen4-35B-A3B-Dflash2` uses
  the DFlash2 drafter instead (faster on code and math).
- Image input works as for Qwen3.8-Flash-Next, with `Qwen4-35B-A3B-GGUF/mmproj-BF16.gguf`.

### Send a request

```bash
curl http://localhost:8090/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
        "model": "deepseek-v4.1-flash",
        "messages": [{"role": "user", "content": "Explain mixture-of-experts routing in two sentences."}],
        "stream": true
      }'
```

Any OpenAI-compatible client works with base URL `http://localhost:8090/v1`:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8090/v1", api_key="unused")
reply = client.chat.completions.create(
    model="deepseek-v4.1-flash",
    messages=[{"role": "user", "content": "Write a haiku about sparse experts."}],
)
print(reply.choices[0].message.content)
```

The Anthropic SDK works too, with base URL `http://localhost:8090` (DeepSeek V4.1 Flash).

## API

| Endpoint | Description |
|---|---|
| `POST /v1/chat/completions` | OpenAI Chat Completions: streaming, tool calls, image input and reasoning |
| `POST /v1/responses` | OpenAI Responses (DeepSeek V4.1 Flash) |
| `POST /v1/messages` | Anthropic Messages, and `POST /v1/messages/count_tokens` (DeepSeek V4.1 Flash) |
| `GET /v1/models` | The served model |
| `GET /props` | Server properties in llama.cpp's format (context size and modalities), for existing llama.cpp clients |
| `GET /health` | `200` once the model is loaded, `503` while it loads |
| `POST /tokenize`, `/detokenize`, `/apply-template` | Tokenizer and chat-template utilities, in llama.cpp's format |
| `GET /slots` | Request slots and their state, in llama.cpp's format |
| `GET /` | The dashboard |
| `GET /playground` | A chat page |
| `GET /metrics`, `/metrics/live`, `/metrics/requests`, `/metrics/history`, `/metrics/experts` | Metrics as JSON |

**Reasoning.** DeepSeek V4.1 Flash thinks by default: `"reasoning_effort"` selects the effort, and `"none"` (or
Anthropic's `"thinking": {"type": "disabled"}`) turns thinking off. Qwen3.8-Flash-Next takes the same
`"reasoning_effort"` values, or `"chat_template_kwargs": {"enable_thinking": false}`.

**Sampling.** Requests may set `temperature`, `top_p`, `top_k`, `presence_penalty` and `max_tokens`; the server's
defaults apply otherwise.

## Dashboard

The server hosts a live dashboard at `/`: the request in progress, health checks, a request timeline and history,
hardware use, expert placement, memory and the conversation cache. `/playground` is a minimal chat client.

<p align="center">
  <img src="docs/dashboard.png" width="900" alt="The Luma dashboard: expert placement across GPU, RAM and NVMe, and where decoding found the experts it picked">
</p>

## How it works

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

## Configuration

`luma-server --help` lists every option, grouped by topic. The most common ones:

<details>
<summary>Server options</summary>

| Option | Default | Description |
|---|---|---|
| `--model PATH` | | A GGUF file (the first shard of a split GGUF), or a Hugging Face checkpoint directory (DeepSeek V4.1 Flash: with `ds41-engram.json`, the Engram constants a GGUF export carries in its metadata) |
| `--family` | `auto` | `deepseek` or `qwen`; detected from the model by default |
| `--ctx N` | `32768` | Context window: prompt plus generated tokens |
| `--host`, `--port` | `127.0.0.1`, `8090` | Listen address |
| `--model-name NAME` | per family | The model id reported by `/v1/models` |
| `--max-tokens N` | `8192` | Output limit when a request sets none (DeepSeek V4.1 Flash; a Qwen3.8 request without one may use the rest of the context) |
| `--temperature`, `--top-p`, `--top-k` | model defaults | Default sampling |

</details>

<details>
<summary>DeepSeek V4.1 Flash options</summary>

| Option | Default | Description |
|---|---|---|
| `--engram DIR` | | The official checkpoint directory (FP8 Engram tables), or a GGUF Engram table; required for DeepSeek |
| `--tokenizer FILE` | | `tokenizer.json` of the official checkpoint |
| `--rank FILE` | | Expert ranking used for placement |
| `--gpu0-gb`, `--gpu1-gb` | `0` | GPU memory for experts on the first and second GPU; negative: all free memory except that much |
| `--arena-gb` | `0` | Pinned RAM arena for experts computed on the CPU |
| `--chunk N` | `4096` | Prefill chunk size in tokens |
| `--slots N` | `1` | Requests decoded at the same time, each with its own KV cache |
| `--vision PATH`, `--no-vision` | | Vision weights; by default `vision.safetensors` next to the model |

</details>

<details>
<summary>Qwen3.8-Flash-Next options</summary>

| Option | Default | Description |
|---|---|---|
| `--expert-gb` | `15` | GPU memory for resident experts |
| `--expert-profile FILE` | | Expert ranking for the GPU store |
| `--cpu-threads N` | `8` | CPU expert threads |
| `--kv-int8` | | Store the KV cache in int8 instead of f16 |
| `--kv-floor N` | `16384` | Positions always mapped; GPU memory beyond them holds experts until a request needs it |
| `--snapshots N` | `16` | Prompt-cache snapshots kept in host memory |
| `--park-gb` | `8` | Host memory for parked conversations |
| `--mtp DIR`, `--mtp-draft-vocab FILE` | | MTP draft layer and draft vocabulary for speculative decoding |
| `--mmproj FILE`, `--vision-encoder PATH` | | Image input through an external vision encoder |

</details>

<details>
<summary>Environment variables</summary>

| Variable | Description |
|---|---|
| `LUMA_KV_DISK_DIR`, `LUMA_KV_DISK_GB` | Keep DeepSeek V4.1 Flash's parked conversations on disk, so they survive a restart with the same binary, GPU, model and options (a rebuilt binary starts with an empty cache; other builds' files are evicted first) |
| `LUMA_DENSE_EXL3` | Load DeepSeek V4.1 Flash's dense layers from an EXL3 checkpoint directory |
| `LUMA_LEND` | Lend prefill's GPU memory to DeepSeek V4.1 Flash's experts between prompts |
| `LUMA_ABLATE` | Apply rank-1 directional ablations from a safetensors file to DeepSeek V4.1 Flash at run time |
| `LUMA_PLAYGROUND=0` | Disable `/playground` |
| `LUMA_DRAIN_S` | Seconds a running request may finish after a shutdown signal (default `30`) |

Placement and kernel tuning variables are documented in the [engine reference](engine/README.md).

</details>

## Limitations

- One model per server process, and one serving process per GPU.
- The Qwen models serve one request at a time (`--slots` is DeepSeek V4.1 Flash's), without `logprobs` or prompt
  progress.
- An engine panic fails the request it happened in and ends the server process; restart it.
- Linux on x86-64 with NVIDIA GPUs only.

## Command-line tools

| Command | Purpose |
|---|---|
| `luma gen` | Prefill a prompt in chunks and decode greedily, with timings |
| `luma eval` | Quality against teacher log-probabilities: KL divergence, top-1 agreement and perplexity |
| `luma ref` | CPU reference forward pass, token by token |
| `luma cmp` | GPU decoding compared with the CPU reference, token by token |
| `luma spec` | Speculative-decoding acceptance on the CPU reference |
| `luma qwen-gen`, `luma qwen-tf` | Qwen3.8-Flash-Next decoding and teacher-forced dumps |
| `luma vision-extract` | Copy DeepSeek V4.1 Flash's vision tower into `vision.safetensors` |
| `luma vision-check` | Run the vision tower on one image |

## Repository layout

| Path | Contents |
|---|---|
| [`engine/`](engine/) | The `luma` crate: server, model engines, CUDA and CPU kernels, dashboard ([engine reference](engine/README.md)) |
| [`quant/`](quant/) | Quantization and conversion tools |
| [`bench/`](bench/) | Memory, PCIe and CPU kernel microbenchmarks ([README](bench/README.md)) |
| [`docs/`](docs/) | The logo and the dashboard screenshot |

## Acknowledgements

Luma began as a fork of [dsx](https://github.com/lxe/dsx) by Aleksey Smolenchuk. It also builds on:

- [DeepSeek V4.1 Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) by DeepSeek,
  [Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) and
  [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) by the Qwen team.
- [RadixArk](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2): the DFlash2 drafter for Qwen4-35B-A3B.
- [exllamav3](https://github.com/turboderp-org/exllamav3) by turboderp: the EXL3 format and quantized experts.
- [Unsloth](https://huggingface.co/unsloth): GGUF quantizations.
- [Strata](https://github.com/Niko1221/Strata): the Qwen3.8-Flash-Next reference engine, the MTP draft format and the
  vision encoder.
- [Xolotl](https://github.com/Indras-Mirror/Xolotl): quantization tools and the DeepSeek V4.1 GGUF layout.
- [llama.cpp](https://github.com/ggml-org/llama.cpp) and ggml: quantization formats and reference dequantization.
- [KTransformers](https://github.com/kvcache-ai/ktransformers): expert deferral.
- Lucebox for the evaluation set, and antirez for the agentic calibration prompts.

## License

Luma is released under the [MIT License](LICENSE). Model weights are distributed under their own licenses.
