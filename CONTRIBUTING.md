# Contributing

Bug reports, speed reports, fixes and new features are welcome.

## Issues first

- **Bugs:** open an issue with the [bug report](https://github.com/joaosump/luma/issues/new?template=bug_report.yml)
  form. The Luma version, GPUs, driver and CUDA version, model and quant, the exact command and the server log are what
  make a bug reproducible.
- **Speed reports:** the [speed report](https://github.com/joaosump/luma/issues/new?template=speed_report.yml) form
  records your machine and numbers, so they can be compared with [docs/benchmarks.md](docs/benchmarks.md).
- **Large changes** (a new model family, weight format, endpoint, kernel rewrite, or anything that changes outputs):
  open an issue describing the change before writing it, so the design can be agreed first. Small fixes and
  documentation changes can go straight to a pull request.
- **Security vulnerabilities:** do not open a public issue; see [SECURITY.md](SECURITY.md).

## Build and test

Requirements and the full details are in [docs/development.md](docs/development.md). In short, from `engine/`:

```bash
cargo build --release --features cuda   # the real build: needs the CUDA Toolkit 13 (nvcc)
cargo build                             # without CUDA: compiles everything but the GPU code
cargo test --lib                        # unit tests: no GPU or model files needed
cargo test --release --features cuda    # GPU kernel tests: needs an NVIDIA GPU
```

and from the repository root:

```bash
python3 tools/check_docs.py             # environment variables documented, Markdown links resolve
```

Tests on real model data skip unless their environment variables name the files; run the ones for the code you
changed (see [Fixtures and model data](docs/development.md#fixtures-and-model-data)). CI runs the build and unit tests
without CUDA, the documentation checker and a compile-only CUDA build; it has no GPU, so state in the pull request
which GPU tests you ran and on which GPUs.

## Pull requests

Keep a pull request to one change, based on `main`. The [pull request template](.github/pull_request_template.md)
has the checklist:

- The tests for the code you changed pass, GPU and model-data tests included when you touched those paths.
- Greedy outputs are unchanged (`luma gen`'s `decode logits fnv` is the same before and after), or the change in
  outputs is intended, explained and measured for quality (`luma eval`).
- No new register spills in the kernels you touched (`cuobjdump --dump-resource-usage`).
- Every new or changed option and `LUMA_*` / `QW_*` variable is in [docs/settings.md](docs/settings.md).
- A user-visible change has an entry in the `unreleased` section of [CHANGELOG.md](CHANGELOG.md).
- No personal data or machine-specific paths in code, docs or examples.

The invariants behind this list are in [AGENTS.md](AGENTS.md) and
[docs/development.md](docs/development.md#release-checks).

## License

By contributing you agree that your contribution is licensed under the repository's [license](LICENSE).
