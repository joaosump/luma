# AGENTS.md

Instructions for coding agents and contributors working in this repository. Human-oriented contribution steps are in
[CONTRIBUTING.md](CONTRIBUTING.md); build and test details are in [docs/development.md](docs/development.md).

## What Luma is

Luma is an inference engine and OpenAI / Anthropic compatible API server for large mixture-of-experts models on one or
two consumer GPUs, written in Rust and CUDA. Frequently routed experts stay in GPU memory, most of the rest in a pinned
RAM arena computed by SIMD CPU kernels, and the least used are read from NVMe on demand. It serves DeepSeek V4.1 Flash
and the Qwen models (Qwen3.8-Flash-Next, Qwen4-35B-A3B), detected from the model file.

## Repository map

| Path | Contents |
|---|---|
| `README.md` | Landing page: what Luma is, requirements, install, quick start |
| `CHANGELOG.md` | One section per release; the GitHub Release notes are that section |
| `docs/README.md` | Documentation index |
| `docs/models/` | A guide per model: files, download, run, memory, quality and speed, options |
| `docs/settings.md` | Every server option and environment variable |
| `docs/architecture.md`, `docs/formats.md`, `docs/api.md` | Internals, weight formats, HTTP API, dashboard and metrics |
| `docs/development.md` | Build, tests, fixtures, command-line tools, release checks |
| `docs/benchmarks.md` | Speed and quality per release on the reference machine |
| `docs/media/` | Logo and dashboard screenshot |
| `engine/` | The `luma` crate (Cargo project root); source layout in [engine/README.md](engine/README.md) |
| `engine/src/kernels/` | CUDA kernels, compiled by `engine/build.rs` into one fatbin |
| `engine/tests/` | Integration and GPU tests; `tests/data/` holds the small fixtures |
| `bench/` | Standalone hardware and kernel microbenchmarks |
| `quant/` | Quantization and conversion tools (EXL3 mul1 splice, verifier, oracle; the draft model's packer) |
| `tools/check_docs.py` | Documentation checker (variables and links) |
| `.github/` | Issue and pull request templates, CI workflow |

## Build and test

All Cargo commands run in `engine/`.

```bash
cargo build --release --features cuda   # needs nvcc from the CUDA Toolkit 13; CUDA_ARCHS=86,120 by default
cargo build                             # without CUDA: no GPU code, no nvcc needed
cargo test --lib                        # unit tests, no GPU or model files needed
cargo test --release --features cuda    # + GPU kernel tests (needs an NVIDIA GPU)
python3 tools/check_docs.py             # from the repository root
```

CI (`.github/workflows/ci.yml`) runs the build and library tests without CUDA, the documentation checker, and a
compile-only CUDA build for sm_86 and sm_120. It has no GPU: GPU tests are run by hand before a release.

GPU tests that need model data skip unless their environment variable names the files (they print
`<VARIABLE> not set: skipped` and count as passed). A green run without those variables has not tested the model
paths; the variables are listed in [docs/development.md](docs/development.md#fixtures-and-model-data).

## Where documentation goes

- A new or changed `LUMA_*` / `QW_*` environment variable, or a server option: [docs/settings.md](docs/settings.md),
  in the section of its model family. `tools/check_docs.py` fails when a variable read in `engine/src` is missing from
  that page, or when the page names one the code no longer reads.
- A new endpoint or request field: [docs/api.md](docs/api.md). A new weight format: [docs/formats.md](docs/formats.md).
- A user-visible change: an entry in the `unreleased` section of [CHANGELOG.md](CHANGELOG.md).
- Links between Markdown files are relative and must resolve, anchors included; the checker verifies them.

## Invariants

- **Greedy outputs are bit-identical** unless a change is meant to alter them. `luma gen` prints a `decode logits fnv`;
  the same model, prompt and placement give the same value before and after. A change that alters outputs says so and
  is measured for quality (`luma eval`, or the Qwen quality gate).
- **No new register spills** in the CUDA kernels: compare `cuobjdump --dump-resource-usage` on the built binary before
  and after for the kernels a change touches.
- **GPU tests need model fixtures.** Run the model-data tests for the paths a change touches, with their variables set.
- **The build without CUDA compiles.** Code that uses a CUDA-only module (`gpu`, `gpumodel`, `experts`, `attn`, ...;
  see the `#[cfg(feature = "cuda")]` gates in `engine/src/lib.rs`) is gated the same way.

## Versioning and releases

- Versions are tagged `vX.Y.Z` on `main`; `engine/Cargo.toml`'s `version` matches the tag. A release raises Z. Only a
  big improvement or change (another model family, a new way of working) raises Y, and incompatible options, endpoints
  or file formats raise X.
- Every release has a `## vX.Y.Z - YYYY-MM-DD` section in [CHANGELOG.md](CHANGELOG.md), and the GitHub Release notes
  are exactly that section's body.
- Before a release: the checks in [docs/development.md](docs/development.md#release-checks).

## Privacy

The repository is public. Do not commit personal data (names, e-mail addresses, locations), machine-specific paths
(home directories, mount points), host names, network addresses, credentials or tokens. Examples use generic paths such
as `/models/...` and `localhost`.
