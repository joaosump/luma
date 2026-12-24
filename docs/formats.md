# Weight formats

The weight types Luma loads, how each is stored in memory and which kernels compute it. The quantization and
conversion scripts are in [`quant/`](../quant/README.md); the variables named here are listed in
[settings](settings.md).

## Summary

**DeepSeek V4.1 Flash**

- Routed experts: T16 trellis experts (1.5, 2 and 2.5 bits), EXL3 experts converted from exllamav3 checkpoints, and
  the ggml types Q2_0, PTQ1_0, Q2_K, Q3_K, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS and MXFP4. Formats can be
  mixed per expert and per projection.
- Dense layers: Q8_0, Q6_K, Q5_K, BF16 and F32, or an EXL3 dense checkpoint (`LUMA_DENSE_EXL3`).
- Engram: the FP8 tables of the official checkpoint, or a GGUF Engram table (required).

**Qwen3.8-Flash-Next and Qwen4-35B-A3B**

- Unsloth's GGUF quantizations (GGUF architecture `qwen4exp`); routed experts may also be EXL3 (types 1020-1023).
- Qwen4-35B-A3B's per-layer embedding table, a separate GGUF from Unsloth's `engram/` folder (`--ple`).

The block decoders (Q8_0, Q2_0, Q2_K, PTQ1_0, Q3_K, Q5_K, Q6_K, IQ1_S, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ4_NL, MXFP4,
FP8 32x32, FP4) are in `formats.rs`, `numerics.rs` and `iq_tables.rs`, tested against gguf-py's dequantization byte for
byte ([development](development.md#tests)).

## ggml routed experts

Routed experts support ggml Q2_0, PTQ1_0, Q2_K, Q3_K, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS and MXFP4
(Q8_0, IQ4_NL and IQ4_XS too, the kernels Qwen's experts brought), including mixed gate/up/down formats. IQ3_XXS and
Q2_K retain their GGUF bytes on the CPU, use AVX-512 VNNI integer dot products where available, and are repacked for
int8-MMA GPU decode on both sm_86 and sm_120. Prefill accepts raw or repacked blocks. The CPU pool's down units start
without waiting for all of gate / up: each takes the experts in index order, an expert once all blocks of its h are
quantized (`LUMA_POOL_DEP`, default on, 0 keeps the barrier between the two phases), the same sums in the same order.

The CPU kernels (`cpu/qdot.rs`) multiply int8 activations in 256-blocks with the GGUF weight rows (AVX2 + AVX-VNNI,
AVX-512 where available), reading each row once for up to 8 token vectors (verify batches). Without AVX-VNNI they run a
scalar fallback.

## Dense types

The dense half loads Q8_0, Q6_K, Q5_K, BF16 and F32. Q8_0 is requantized to 6-bit planes by default
(`LUMA_DENSE_Q6=0` keeps Q8 as shipped): ~1.5 GB of VRAM back for ~145 more resident experts and fewer bytes per
GEMV (measured: decode +4-14%, held-out KL 0.4595 -> 0.4664). Q6_K is regrouped into the 6-bit planes as is
(`q6::from_q6k`, the same values, whatever `LUMA_DENSE_Q6`), Q5_K runs its own GEMV (`gemv_q5_k`) and prefill
dequantization, BF16 and F32 use the existing kernels. `LUMA_DENSE_EXL3=DIR` takes attention, shared expert and head
from turboderp's EXL3 checkpoint in DIR (its 6-bit dense half) instead of the GGUF's; `LUMA_DENSE_EXL3_BLOCKS`
(default 1280) is the blocks per launch its GEMVs aim for, which sets their k-splits (so the order of the partial sums).
The decode GEMV (`m1f_gemv_12`) starts each warp's first weight tiles before its Hadamard prologue and keeps the next
two tiles loading while two compute (bit-identical to the unpipelined `m1f_gemv_12_old`, `LUMA_OLD_M1F=1`; the
[benchmark](../bench/README.md) `m1f_exact_bench.cu` checks every output bit).

## Engram

`--engram` is required: the model's Engram layers have no rows without it, and the engine refuses to load. It takes the
checkpoint dir (FP8 rows) or a GGUF Engram table file, e.g. Unsloth's
`engram/DeepSeek-V4.1-Flash-1017-engram-IQ4_NL.gguf_file` (`per_layer_token_embd`, the engram layers' rows concatenated
in layer order), decoded with ggml's dequantize; `--engram MODEL.gguf` reads a table embedded in the model GGUF (in
whichever split file holds it), which is not needed when `--engram` points at the FP8 tables. An F16 Engram projection
is stored on the GPU as FP8 in the checkpoint's layout when that conversion is exact (the F16 came from that FP8): half
the VRAM (~315 MB per projection), the same values; `LUMA_ENGRAM_FP8=0` keeps F16.

Decode reads each step's rows through one io_uring thread (`gpumodel/engram_io.rs`). The first Engram layer's reads
are submitted alone and that layer is published before the later layer's reads go out (`LUMA_ENGRAM_SPLIT`, default
on, 0 one submit for all), and when the step's token is the one the previous step speculated, the first layer is
decoded from the speculative reads instead of being read again (`LUMA_ENGRAM_SPECUSE`, default on, 0 reads it). The
same bytes either way: only when the reads are issued changes.

## T16 routed experts

T16 is dsx's trellis format: GGUF types 1010-1012 = 1.5 / 2 / 2.5 bits, e.g. `lxe/DeepSeek-V4.1-Flash-1017-dsx-t16`
(1.5 / 1.5 / 2 bits gate / up / down in layers 0-19, 2 / 2 / 2.5 in 20-39). Each expert matrix is one blob
`trellis | suh | svh` (`t16.rs`, decoder ported from dsx; `y = svh * had128(had128(x * suh) @ W_inner)`, output gains
already in svh), so expert sizes differ per layer; the arena, the GPU store and prefill's staging take each matrix
whole.

- CPU: `cpu/t16k.rs` (AVX-VNNI / AVX-512 VNNI ymm kernels ported from dsx, plus a zmm kernel that is the default with
  AVX-512 BW; `LUMA_T16_ISA=scalar|vnni|vnni512|zmm` picks T16's kernel, `scalar` EXL3's too), `CpuMoe::forward_t16`
  (dsx's schedule; `LUMA_T16_TAIL`, `LUMA_T16_PIPE`). `forward_t16` takes each pool worker's own units first
  (`owner_gu` / `owner_dn`, the ones the lookahead prefetched into that core's L2 / its CCD's L3; the prefetch cuts T16
  experts into those units), bit-identical to any other order. `LUMA_T16_PROF=1`: `luma gen` prints `forward_t16`'s
  per-phase worker times. `forward_t16`'s per-call scratch only grows (`LUMA_T16_KEEP_SCRATCH=0` resizes it to each
  call's expert count; bit-exact).
- GPU: `kernels/t16.cuh` (`t16d_*` decode GEMVs on the repacked store, ported from dsx; `dequant_t16_f16` + `t16_pre`
  / `t16_post` around prefill's f16 GEMM, in both prefill modes). The Hadamards run a warp per 128 values, gate and
  up's `t16_post` and the swiglu are one launch (`t16_post_gu`) and the dequant is specialized per bit width, all
  bit-identical. The decode GEMVs' k-splits are `LUMA_T16_SPLIT` (gate / up, down; changes the reduction order), and
  `LUMA_GPU_DUAL_K` allows up to two T16 / EXL3 (gate / up, down) type pairs per layer on the GPU.

## EXL3 mul1 routed experts

turboderp's exllamav3 quants, GGUF types 1020-1023 = K 1.5 / 2 / 2.5 / 3 (GPU store 3020-3023; spec and converter in
[quant/README.md](../quant/README.md)). They are T16's blob and layouts with exllamav3's tensor-core tile order and
mul1 codebook (`t16::mul1`, `t16::m1_pos`), so every T16 path (arena, lookahead units, GPU store and lent tail,
`repack_t16`, `t16d_prep` / `t16d_post_*`, prefill's `t16_pre` / `t16_post`) carries them; only the decoders differ:

- CPU `cpu/m1k.rs` (AVX-512 VBMI + VNNI: per tile four vpermb, then per weight-lane vpmultishiftqb, vpmulld 0x83DCD12D
  and one vpdpbusd per token; from 4 tokens per two weight-lanes one vpdpwssd per token on packed byte sums; scalar
  fallback with the same bits).
- GPU `m1d_gemv_*` (decode) and `dequant_m1_f16` (prefill, exllamav3's fp16 values).

Decode uses the exact affine value (887 (B - 510) - 238) / 2^17 of the byte sum B with exact integer sums (exllamav3
rounds it to fp16, |difference| <= 2^-10). Tests: `t16::tests::m1_*` / `from_exl3_states_match_exllamav3_unpack`,
`cpu::m1k::tests`, the `t16_*` CpuMoe tests' EXL3 cases, `tests/exl3_real.rs`, `tests/gpu_exl3.rs`.

The CPU kernels decode EXL3 of at most 3 bits a weight; wider EXL3 experts (Qwen4-35B-A3B quants) run on the GPU only
([architecture](architecture.md#qwen4-35b-a3b)).

## Mixes

T16 and EXL3 types mix per role (e.g. T16 gate / up with an EXL3 down; one (gate / up, down) type pair per layer on the
GPU), on the CPU, in the GPU store and lent tail and in prefill.

Mixed builds (made by a `mix_experts.py` script outside this repository; `quant/splice_exl3m1.py --layers` writes its
EXL3 sources): a layer may hold T16 and codebook experts, and an expert's gate/up and down may be one of each. The CPU
runs any mix in one call (`CpuMoe::forward_t16`), prefill per role; the GPU store holds T16 and codebook experts of one
layer side by side (two residency tables, the two paths' sums added), and role-mixed experts stay off the GPU
(`experts::place`). MXFP4 counts as a codebook type here: hot-tier mixes (the most-picked experts as DeepSeek's
original FP4, range-fetched from Unsloth's UD-Q4_K_XL, the rest T16) run on the same paths. Tests:
`mixed_call_matches_parts` (CPU), `gpu_t16` `t16_mixed_layer_decode` and `mxfp4_prefill_dequant`.

## DSpark draft model

`LUMA_DSPARK` names a directory with `config.json` and `drafter.safetensors`, written by
[`quant/dspark_pack.py`](../quant/README.md#deepseeks-draft-model) from the checkpoint's `mtp.*` tensors and output head.
Every matrix has a power-of-two scale per 32 inputs, chosen for the least squared error:

- **MXFP4** (`NAME.q`, `NAME.s`; everything but the routed experts): E2M1 nibbles, the first value low, and UE8M0 scale
  bytes.
- **2-bit** (`Z.gu`, `Z.dn`: a stage's experts, gate and up in one matrix, down in the other): a value is plus or minus one of
  two E2M1 magnitudes. A block's byte names the pair in bits 6-7 (1 and 3, 1.5 and 4, 1 and 4, 2 and 6) and the scale's
  exponent, less 64, in bits 0-5. 64 values are four 32-bit words; nibble `i` of word `w` holds value `8 w + i` of the first
  32 in bits 0 (the larger magnitude) and 3 (negative), and that of the second 32 in bits 1 and 2.

`words.safetensors` beside it holds the rows of `head` and `markov_head` for every token and, in `order`, all tokens by how often
text has them. With it the words of each conversation replace the least frequent ones in `ids` while it is served; its rows are
read from the file as needed. Without it the tokens in `ids` stay.

`Z.qkv` is `wq_a` above `wkv`, `ctx_kv` the three stages' `wkv`, `head` and `markov_head` the rows of the tokens in `ids`;
`config.json`'s `experts` lists the experts of each stage in the order of `Z.gu` and `Z.dn`. Routers are whole (BF16).

## Qwen models

The `qwen4exp` engine (`qwen/gpu.rs`) keeps the dense weights in VRAM: Q6_K as the 6-bit planes (lossless), Q8_0
repacked (int8 + f16 scales), F32 as BF16 when exactly representable, BF16 as shipped. Matrices that share an input are
concatenated into one GEMV (GDN qkv|z, attention q|k|v, indexer q|k, router|shared gate, shared gate|up, ssm
alpha|beta). Routed experts (Qwen3.8-Flash-Next's UD-IQ3_XXS uses IQ2_S, IQ3_XXS and IQ4_XS for gate / up and
IQ4_NL or Q2_0 for down; Qwen4-35B-A3B's Q8_0 uses Q8_0) are repacked for the GPU store's int8 kernels and kept as GGUF
blocks in the CPU arena; prefill dequantizes them per layer.

- **PLE table.** Qwen4-35B-A3B's `per_layer_token_embd.weight`, given with `--ple` (Unsloth's BF16 table is
  lossless); its rows are hashed and gathered on the CPU.
- **MTP drafters.** Strata's runtime directory (`mtp/rt`: the BF16 checkpoint's `mtp.*` tensors with Q8_0 projections,
  BF16 hyper-connections and router, F32 norms, 512 Q2_0 experts) plus the main GGUF's `token_embd.weight` and
  `output.weight`, the head restricted to a draft vocabulary (`--mtp-draft-vocab`, an int32 binary); or the GGUF's own
  `blk.40` layer (`--mtp embedded`).
- **DFlash2 drafter.** RadixArk's checkpoint directory (`--dflash`); its large matrices are quantized BF16 -> Q8_0 at
  load (`QW_DF2_Q8=0` keeps BF16).
- **Images.** The vision projector is Unsloth's `mmproj` GGUF (`--mmproj`), run by the external encoder.
