# Luma documentation

[Back to the README](../README.md)

## Start here

- [README](../README.md): what Luma is, the supported models, installation and a quick start.
- [Changelog](../CHANGELOG.md): what changed in each release.
- [Benchmarks](benchmarks.md): speed and quality per release on the reference machine, and how to measure your own.

## Models

- [DeepSeek V4.1 Flash](models/deepseek-v4.1-flash.md): the 1017 and 1214 releases, their files, the published
  EXL3 quants, memory and options.
- [Qwen3.8-Flash-Next](models/qwen3.8-flash-next.md): Unsloth's GGUF, MTP drafts, image input, memory and options.
- [Qwen4-35B-A3B](models/qwen4-35b-a3b.md): Unsloth's GGUF with its per-layer embedding table, MTP and DFlash2
  drafts, 524,288-token context, memory and options.

## Use it

- [Settings](settings.md): every server option and environment variable, by model family.
- [API](api.md): endpoints, request extras, llama.cpp-compatible endpoints, the dashboard and metrics.

## Engineering

- [Architecture](architecture.md): expert tiers and placement, decode, prefill and the conversation cache.
- [Formats](formats.md): the weight formats the engine reads and how they are decoded.
- [Development](development.md): building, tests, command-line tools and release checks.
- [Engine source layout](../engine/README.md): the `luma` crate's files.
- [Benchmark programs](../bench/README.md): memory, PCIe and kernel microbenchmarks.
- [Quantization tools](../quant/README.md): converting EXL3 experts into Luma's GGUF types.
- [Contributing](../CONTRIBUTING.md): how to report problems and propose changes.
- [Agent guide](../AGENTS.md): conventions for coding agents working in this repository.
- [Security](../SECURITY.md): how to report a vulnerability.
