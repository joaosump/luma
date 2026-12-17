# Qwen4-35B-A3B

[Documentation index](../README.md) · [Back to the README](../../README.md)

Luma serves [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) on the engine of Qwen3.8-Flash-Next (GGUF
architecture `qwen4exp`, plus a per-layer embedding table), with up to 524,288 tokens of context, image input, and
the Chat Completions and Messages APIs. Speculative decoding uses either the model's own MTP layer or RadixArk's
[DFlash2 drafter](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2), with prompt lookup; either way the output
equals plain decoding. Request handling (thinking, tools, images, the conversation cache) is as for
[Qwen3.8-Flash-Next](qwen3.8-flash-next.md#run).

## Files

| File | Option | Notes |
|---|---|---|
| Unsloth's GGUF, the first of its shards | `--model` | Includes the MTP layer (`blk.40`) |
| The per-layer embedding (PLE) table from Unsloth's `engram/` folder | `--ple` | Read into host memory; the BF16 table (41 GB) is lossless |
| `mmproj-BF16.gguf` from Unsloth's repository | `--mmproj` | Image input, with Strata's `strata-vision` encoder (`--vision-encoder`) |
| RadixArk's DFlash2 drafter (790 MB, BF16) | `--dflash` | Optional, instead of `--mtp embedded` |
| A draft vocabulary in Strata's format | `--mtp-draft-vocab` | Optional: the drafter's head on fewer rows. Qwen3.8's English draft vocabulary works, as Qwen4's token list is the same |

Quantizations measured against a teacher of Q8_0 run on the exact path with the BF16 PLE table (KL over code, math,
agent text and prose, 4 x 256 tokens; lower is closer):

| Experts and PLE table | Mean KL | Top-1 agreement | Expert memory |
|---|---:|---:|---:|
| Q8_0 + Q8_0 PLE table, run on the exact path | 0.0157 | 94.24% | 31.88 GiB |
| Q8_0 + Q8_0 PLE table, the fast kernels | 0.0237 | 93.46% | 31.88 GiB |
| EXL3 6.05 bpw experts + BF16 PLE table, int8 KV | 0.0231 | 93.65% | 22.65 GiB |
| EXL3 5.05 bpw experts + BF16 PLE table | 0.0285 | 93.36% | 18.90 GiB |
| UD-Q6_K_XL + BF16 PLE table, f16 KV | 0.0281 | 93.36% | 24.61 GiB |

The EXL3 rows are [ProCreations](https://huggingface.co/ProCreations/Qwen4-35B-A3B-EXL3-5.05bpw)' EXL3 experts
spliced onto Unsloth's Q8_0 dense layers and MTP layer in one GGUF; the tool that makes that splice is not in this
repository yet. The CPU kernels decode EXL3 experts of at most 3 bits a weight, so with these quants every expert must
fit on the GPU: the server refuses a placement that leaves them off it.

## Download

```bash
pip install -U huggingface_hub
hf download unsloth/Qwen4-35B-A3B-GGUF --local-dir Qwen4-35B-A3B-GGUF \
  --include "Q8_0/*" engram/Qwen4-35B-A3B-engram-BF16.gguf_file mmproj-BF16.gguf
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir Qwen4-35B-A3B-Dflash2   # optional drafter
```

## Run

```bash
./target/release/luma-server \
  --model Qwen4-35B-A3B-GGUF/Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf \
  --ple Qwen4-35B-A3B-GGUF/engram/Qwen4-35B-A3B-engram-BF16.gguf_file \
  --ctx 262144 --kv-int8 --expert-gb 20 \
  --mtp embedded \
  --host 0.0.0.0 --port 8090
```

- `--expert-gb` sets the GPU memory for resident experts; the Q8_0 experts that do not fit run on the CPU.
- `--mtp embedded` drafts with the model's MTP layer; `--dflash Qwen4-35B-A3B-Dflash2` uses the DFlash2 drafter
  instead (faster on code and math, see below). Add `--mtp-draft-vocab` with a draft vocabulary to either.
- Image input: add `--mmproj Qwen4-35B-A3B-GGUF/mmproj-BF16.gguf` and `--vision-encoder`, as for
  [Qwen3.8-Flash-Next](qwen3.8-flash-next.md#run).
- Context: up to 524,288 tokens (`--ctx` above it is refused: the sparse attention kernels hold at most that many
  cells; the model's own window is 1,048,576).
- Thinking: `"reasoning_effort"` (`none`, `low`, `medium`, `high`, `max`) or
  `"chat_template_kwargs": {"enable_thinking": false}`; the default sampling is the model card's.

The [benchmarks](../benchmarks.md)' reference configuration: the EXL3 5.05 bpw splice with every expert on a 32 GB
RTX 5090 (CUDA device 0), the image encoder on the second GPU:

```bash
QW_PF_FP16_ACC=dense QW_PF_GDN_TC=1 \
./target/release/luma-server \
  --model /models/Qwen4-35B-A3B-Q8dense-EXL3-5.05bpw.gguf \
  --ple /models/Qwen4-35B-A3B-engram-BF16.gguf_file \
  --dflash /models/Qwen4-35B-A3B-Dflash2 --mtp-draft-vocab /models/draft_vocab_en.bin \
  --mmproj /models/mmproj-BF16.gguf --vision-encoder /opt/strata-vision --vision-devices 1 \
  --ctx 524288 --kv-int8 --kv-floor 16384 --expert-gb 23.5 \
  --host 0.0.0.0 --port 8090
```

`QW_PF_FP16_ACC=dense` and `QW_PF_GDN_TC=1` are opt-in prefill options that change outputs (see
[Quality and speed](#quality-and-speed)).

## Memory

- **GPU.** On the reference configuration: all 10,240 experts (18.90 GiB), the dense layers, the DFlash2 drafter
  (0.68 GB: its large matrices are quantized to Q8_0 at load, `QW_DF2_Q8=0` keeps BF16 at 0.92 GB) and the int8
  attention caches. The caches are elastic (`--kv-floor`): they grow into a reserve as a conversation needs cells.
  Peak 30,936 MiB of 32,172 through a 524,288-token prompt, 1,236 MiB free. The Q8_0 experts (31.88 GiB) do not fit
  in a 32 GB card next to the rest, so part of them run on the CPU.
- **RAM.** The BF16 PLE table (41 GB) is locked in RAM (`QW_PLE_LOCK=0` reads it through the page cache instead).
  Experts not on the GPU live in pinned memory for the CPU threads. Prompt-cache snapshots (`--snapshots`) and parked
  conversations (`--park-gb`) are pinned as for Qwen3.8-Flash-Next.

## Quality and speed

Quality of each quantization: the table in [Files](#files). Turning on `QW_PF_FP16_ACC=dense QW_PF_GDN_TC=1` moved
the prefill's KL against the same teacher from 0.0306 to 0.0286 (top-1 93.07% to 93.36%), with prefill 21% faster
at 4K tokens, 10% at 16K and 9% at 32K.

Drafters, greedy 512-token generations on the reference machine (a development build before 1.0.0; every text equal
to plain decoding):

| Prompt | MTP layer | DFlash2 | Tokens accepted a round (DFlash2) |
|---|---:|---:|---:|
| Python code | 455.9 tok/s | 648.6 tok/s | 4.37 |
| Math | 467.6 tok/s | 742.8 tok/s | 5.28 |
| Agent text | 447.3 tok/s | 514.6 tok/s | 3.16 |
| Prose | 412.9 tok/s | 405.9 tok/s | 2.38 |
| Rust code | 404.3 tok/s | 402.5 tok/s | 2.34 |

DFlash2 drafts 8 positions in one forward and gains where the text is predictable; on prose and Rust it is as fast as
the MTP layer. With the MTP layer, a draft vocabulary made decode 6.7% faster and cut the drafter's memory from
2,122 to 1,216 MB.

Through the server on the reference configuration, Luma 1.0.0, greedy, one run each: a short coding answer 652.1
tok/s, an answer after a 7.9K-token document 532.2 tok/s, a tool call 582.5 tok/s, an image description 512.2 tok/s.
Prefill and the full 524,288-token window: [benchmarks](../benchmarks.md).

## Options

Qwen options are in [Settings](../settings.md#qwen-options), the `QW_*` environment variables in
[Settings: Qwen](../settings.md#qwen), the options all families share in
[Server options](../settings.md#server-options).
For this model in particular: `--ple`, `--mtp embedded`, `--dflash`, `--mtp-draft-vocab`, `--kv-int8`, `--kv-floor`,
`--expert-gb`; `QW_DF2_Q8`, `QW_PLE_LOCK`, `QW_LOOKUP_FAST` (skips DFlash2 drafts on long exact repeats that prompt
lookup covers); `QW_PF_FP16_ACC` and `QW_PF_GDN_TC` (opt-in, change outputs). `LUMA_ABLATE` applies run-time
directional ablations as for DeepSeek V4.1 Flash, switchable per request with `"ablate"`.
