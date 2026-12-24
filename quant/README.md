# Quantization tools

## EXL3 mul1 routed experts

turboderp's exllamav3 quants (e.g. `turboderp/DeepSeek-V4.1-Flash-1017-exl3`, branch `1.68bpw`: exl3 1.6.5, mul1
codebook, routed experts at K = 2 in layers 0-5 / 35-39 and 1.5 in 6-34) next to dsx-t16's dense half, router, shared
experts, Engram and tokenizer. Only the routed experts come from the EXL3 checkpoint, every bit of them kept.

| File | |
|---|---|
| `splice_exl3m1.py` | dsx-t16's GGUF minus its routed experts (byte for byte; copy_file_range, so reflinks on btrfs) + the EXL3 `layers.L.ffn.experts.E.{w1,w3,w2}` as GGUF types 1020-1023 |
| `verify_exl3m1.py` | every metadata key, dense tensor and expert matrix (trellis, suh, svh, mul1 marker) against both sources |
| `exl3_oracle.py` | JIT-builds exllamav3's own `reconstruct` and writes sampled matrices + its decode for `tests/exl3_real.rs` / `tests/gpu_exl3.rs` (`LUMA_EXL3_DATA`) |

```bash
python quant/splice_exl3m1.py --dense models/dsx-t16/DeepSeek-V4.1-Flash-1017-dsx-t16.gguf \
  --exl3 /path/to/DeepSeek-V4.1-Flash-1017-exl3-1.68bpw --out model/DeepSeek-V4.1-Flash-1017-dsx-exl3m1 --expert-shards 4
python quant/verify_exl3m1.py --dense models/dsx-t16/DeepSeek-V4.1-Flash-1017-dsx-t16.gguf \
  --exl3 /path/to/DeepSeek-V4.1-Flash-1017-exl3-1.68bpw --model model/DeepSeek-V4.1-Flash-1017-dsx-exl3m1-00001-of-00005.gguf
luma eval --model model/DeepSeek-V4.1-Flash-1017-dsx-exl3m1-00001-of-00005.gguf --engram DeepSeek-V4.1-Flash-1017 ...
```

Format (types 1020 / 1021 / 1022 / 1023 = K 1.5 / 2 / 2.5 / 3, GPU store 3020-3023). The EXL3 fork that made T16
differs from exllamav3 in two places only: the codebook (T16: low 16 bits of state x 0x3A2F, 2-byte sum; mul1: state x
0x83DCD12D, 4-byte sum) and the order of a tile's 256 positions (T16 column-major; exllamav3 its tensor-core
permutation). The bit stream (16-bit windows ending after each position's own bits, MSB-first u32 words, K = KA + 0.5
as KA / KA + 1 bits on even / odd positions), the `[in/16][out/16][16 K]` tile array, suh / svh and the 128-wide
Hadamards are the same. So the types keep T16's blob (`trellis | suh f16[in] | svh f16[out]`, tiles by output column,
each tile's bytes in stream order: the EXL3 tile with every little-endian u32 word byte-reversed) and every T16 code
path; position
`p = 8 (4 (c & 7) + (r & 7) / 2) + (r & 1) + 2 (r >> 3) + 4 (c >> 3)` holds input r, output c of a tile, and a weight is
exllamav3's `fp16(fma(fp16(1024 + B), 0x1eee, 0xc931))` = (887 B - 452608) / 2^17 rounded to fp16. Prefill dequantizes
to exactly those fp16 values; decode (CPU `m1k`, GPU `m1d_gemv`) uses the unrounded (887 (B - 510) - 238) / 2^17 with
exact integer sums per 256 inputs and one f32 epilogue, CPU and GPU bit for bit. A matrix of the 1.68bpw quant is
2,211,840 (K 1.5) or 2,949,120 (K 2) trellis bytes plus 14,848 bytes of scales; its routed experts total 111.9 GB
(dsx-t16's 130.9 GB).

Exactness: on 24 real matrices (layers 0 / 6 / 34 / 39, two experts, all roles, both K) the CPU decoder and the GPU
prefill dequant (both layouts) equal exllamav3's `reconstruct` bit for bit, and the CPU and GPU GEMVs equal a GEMV built
from exllamav3's decoded values alone bit for bit. dsx-t16 itself is unchanged: `luma gen` gives the 085f2c5 logits fnv.

## DeepSeek's draft model

`dspark_pack.py` writes the draft model of a DeepSeek V4.1 Flash checkpoint (`mtp.*`) as `LUMA_DSPARK` reads it
([format](../docs/formats.md#dspark-draft-model)). It needs numpy, the shards that hold `mtp.*` and `head.weight`, and a file
of token ids from text like what will be generated:

```bash
python quant/dspark_pack.py /path/to/DeepSeek-V4.1-Flash drafter-all --tokens tokens.txt
```

That keeps all 384 experts, 4.3 GB of VRAM. Most are hardly used: serve a while with `LUMA_DSPARK=drafter-all` and
`LUMA_DSPARK_COUNTS=counts.json`, then keep the ones that were picked. 64 of them take 1.1 GB and guess nearly as well on
the same kind of work; on another kind, count again.

```bash
python quant/dspark_pack.py /path/to/DeepSeek-V4.1-Flash drafter --tokens tokens.txt --counts counts.json --experts 32,20,12
```
