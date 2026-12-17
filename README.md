<p align="center">
  <img src="docs/media/luma-icon.png" width="168" alt="Luma">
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
  <a href="https://huggingface.co/joaosump"><img alt="Quants on Hugging Face" src="https://img.shields.io/badge/%F0%9F%A4%97%20quants-joaosump-ffd21e"></a>
</p>

<p align="center">
  <a href="#models">Models</a> ·
  <a href="#install">Install</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#api">API</a> ·
  <a href="#documentation">Documentation</a> ·
  <a href="docs/benchmarks.md">Benchmarks</a> ·
  <a href="CHANGELOG.md">Changelog</a>
</p>

Luma runs very large mixture-of-experts (MoE) language models on a single workstation: one NVIDIA GPU, a large
pool of system memory and fast NVMe storage. Every routed expert is placed in one of three tiers by how often it is
used: GPU memory, a pinned RAM arena executed by CPU kernels, or NVMe through the page cache. The model is served
through OpenAI- and Anthropic-compatible APIs with a built-in monitoring dashboard.

> [!NOTE]
> Luma is under active development. Command-line options, environment variables and file formats may change
> between versions.

- **Tiered expert offloading:** hot experts in GPU memory, most of the rest in a pinned RAM arena computed by SIMD
  CPU kernels, the least used read from NVMe on demand; a second GPU can hold more experts.
- **Exact routing:** every token runs the experts the router selected; options that change this are opt-in.
- **Long context:** up to 1,048,576 tokens for DeepSeek V4.1 Flash and 524,288 for Qwen4-35B-A3B.
- **Many weight formats:** ggml IQ and K-quants, T16 and EXL3 trellis experts, mixed per expert and per projection,
  with decoders tested bit-exact against their reference implementations.
- **Built for agents:** prompt caching across turns, conversations parked in host memory or on disk, tool calling,
  reasoning controls, image input, and lossless speculative decoding for the Qwen models.
- **Observability:** a live dashboard, a JSON metrics API and a chat playground, served by the engine itself.

## Models

| Model | Recommended weights | Context | Guide |
|---|---|---:|---|
| DeepSeek V4.1 Flash 1214 | [joaosump/DeepSeek-V4.1-Flash-1214-EXL3-2.25bpw-v3](https://huggingface.co/joaosump/DeepSeek-V4.1-Flash-1214-EXL3-2.25bpw-v3) (needs a conversion step, see the guide) | 1,048,576 | [guide](docs/models/deepseek-v4.1-flash.md) |
| DeepSeek V4.1 Flash 1017 | [lxe/DeepSeek-V4.1-Flash-1017-dsx-t16](https://huggingface.co/lxe/DeepSeek-V4.1-Flash-1017-dsx-t16) | 1,048,576 | [guide](docs/models/deepseek-v4.1-flash.md) |
| [Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) | [unsloth/Qwen3.8-Flash-Next-GGUF](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF) `UD-IQ3_XXS` | 262,144 | [guide](docs/models/qwen3.8-flash-next.md) |
| [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) | [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) `Q8_0` with its BF16 per-layer embedding table | 524,288 | [guide](docs/models/qwen4-35b-a3b.md) |

The family is detected from the model file. All serve images, Chat Completions and Messages; DeepSeek also Responses.

## Install

- Linux on x86-64 with AVX2 and FMA; AVX-512 and AVX-VNNI kernels are used when the CPU has them.
- An NVIDIA GPU with at least 24 GB of memory (the default build covers compute capability 8.6-8.9 and 12.x), the
  CUDA Toolkit 13 with a matching driver, and Rust 1.85 or newer.
- System RAM for the experts that do not fit on the GPU: about 128 GB for DeepSeek V4.1 Flash at 2 to 3 bits per
  weight, about 96 GB for Qwen3.8-Flash-Next. A fast NVMe SSD with room for the weights.

```bash
git clone https://github.com/joaosump/luma.git
cd luma/engine
cargo build --release --features cuda
```

This builds `luma-server` (the API server), `luma` (command-line tools) and `cpubench` in `target/release/`. Releases
are tagged `vMAJOR.MINOR.PATCH`. GPU architectures and tests: [docs/development.md](docs/development.md).

## Quick start

DeepSeek V4.1 Flash 1017 with the T16 experts and the official Engram tables:

```bash
hf download lxe/DeepSeek-V4.1-Flash-1017-dsx-t16 --local-dir dsx-t16   # pip install -U huggingface_hub
hf download deepseek-ai/DeepSeek-V4.1-Flash-1017 --local-dir DeepSeek-V4.1-Flash-1017 \
  --include model.safetensors.index.json tokenizer.json \
            model-00047-of-00048.safetensors model-00048-of-00048.safetensors

./target/release/luma-server \
  --model dsx-t16/DeepSeek-V4.1-Flash-1017-dsx-t16.gguf \
  --engram DeepSeek-V4.1-Flash-1017 \
  --tokenizer DeepSeek-V4.1-Flash-1017/tokenizer.json \
  --rank dsx-t16/expert-rank.json \
  --ctx 131072 --gpu0-gb=-1.5 --arena-gb 100 \
  --host 0.0.0.0 --port 8090
```

`--gpu0-gb=-1.5` gives experts all free GPU memory but 1.5 GB, `--arena-gb` sets the pinned RAM arena, and the
remaining experts are read from the model file. More in each guide's Run section:
[DeepSeek V4.1 Flash](docs/models/deepseek-v4.1-flash.md#run),
[Qwen3.8-Flash-Next](docs/models/qwen3.8-flash-next.md#run), [Qwen4-35B-A3B](docs/models/qwen4-35b-a3b.md#run).

## API

```bash
curl http://localhost:8090/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "deepseek-v4.1-flash", "stream": true,
       "messages": [{"role": "user", "content": "Explain mixture-of-experts routing in two sentences."}]}'
```

Any OpenAI client works with base URL `http://localhost:8090/v1`, the Anthropic SDK with `http://localhost:8090`.
Endpoints, request fields and the metrics API: [docs/api.md](docs/api.md). The dashboard is served at `/`:

<p align="center">
  <img src="docs/media/dashboard.png" width="900" alt="The Luma dashboard: expert placement across GPU, RAM and NVMe, and where decoding found the experts it picked">
</p>

## Documentation

- [Documentation index](docs/README.md): every page, by topic.
- [Settings](docs/settings.md): server options and environment variables.
- [Architecture](docs/architecture.md): tiers, placement, prefill and the conversation cache.
- [Benchmarks](docs/benchmarks.md): speed and quality per release on a reference machine.
- [Changelog](CHANGELOG.md).

## Limitations

- One model per server process, and one serving process per GPU.
- The Qwen models serve one request at a time (`--slots` is DeepSeek V4.1 Flash's), without `logprobs` or prompt
  progress.
- An engine panic fails the request it happened in and ends the server process; restart it.
- Linux on x86-64 with NVIDIA GPUs only.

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
