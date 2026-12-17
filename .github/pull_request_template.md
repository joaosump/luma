## What and why

<!-- What the change does and why. Link the issue for a large change. -->

## Testing

<!-- The tests you ran, and on which GPUs for the GPU and model-data tests. -->

## Checklist

- [ ] The tests for the code I changed pass (`cargo test --lib`; GPU and model-data tests when I touched those paths).
- [ ] Greedy outputs are unchanged (same `decode logits fnv` from `luma gen` before and after), or the change in
      outputs is intended and explained above, with its quality measured.
- [ ] No new register spills in the kernels I touched (`cuobjdump --dump-resource-usage`), or no kernel change.
- [ ] New or changed options and `LUMA_*` / `QW_*` variables are in `docs/settings.md`; `python3 tools/check_docs.py`
      passes.
- [ ] A user-visible change has an entry in the `unreleased` section of `CHANGELOG.md`.
- [ ] No personal data or machine-specific paths in code, docs or examples.
