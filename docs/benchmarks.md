# Benchmarks

[Documentation index](README.md) · [Back to the README](../README.md)

Speed and quality per Luma release on one reference machine, and how to measure your own. The numbers show what the
engine does on this hardware with these files; other machines, quants and placements give other numbers.

## Reference machine

An RTX 3090 24 GB and an RTX 5090 32 GB, a 16-core desktop CPU and 128 GB of DDR5. DeepSeek V4.1 Flash uses both GPUs
(the RTX 5090 first); the Qwen models run on the RTX 5090, with the image encoder on the RTX 3090.

## Releases

| Release | Engine | Measured |
|---|---|---|
| 1.0.1 | the same as 1.0.0 (documentation only) | the 1.0.0 numbers apply |
| 1.0.0 | first public release | the tables below |

Rows marked ¹ were measured on a development build before 1.0.0. The changes from that build to 1.0.0 were checked to
give identical outputs on these models; speed can differ slightly.

## DeepSeek V4.1 Flash 1214

Models: the published EXL3 quants [v2](https://huggingface.co/joaosump/DeepSeek-V4.1-Flash-1214-EXL3-2.25bpw-v2) and
[v3](https://huggingface.co/joaosump/DeepSeek-V4.1-Flash-1214-EXL3-2.25bpw-v3) (152.5 GB of routed experts each,
converted to Luma's GGUF types; see the [model guide](models/deepseek-v4.1-flash.md#published-quants-of-1214)), their
6-bit EXL3 dense half (`LUMA_DENSE_EXL3`), the official FP8 Engram tables. Options: `--ctx 1048576 --chunk 16384
--gpu0-gb=-0.6 --gpu1-gb=-0.4 --arena-gb 110`, every expert in VRAM or the arena (none read from NVMe), the lent tail
on (`LUMA_LEND`).

| Release | Model / quant | Context | Metric | Value |
|---|---|---|---|---:|
| 1.0.0 | v2 | 2.8K-token prompt | decode, 128 tokens | 60.75 tok/s |
| 1.0.0 | v2 | 64K-token prompt | decode, 128 tokens | 59.64 tok/s |
| 1.0.0 | v2 | 2.8K-token prompt | prefill, cold | 1.74 s |
| 1.0.0 | v2 | 64K-token prompt | prefill, cold | 11.28 s |
| 1.0.0 | v2 | 1,048,231-token prompt | prefill and 6-token reply | 193.0 s |
| 1.0.0 | v3 | 1,048,231-token prompt | prefill and 6-token reply | 194.4 s |
| 1.0.0 | v2 / v3 | 2.8K-token prompt | decode, 128 tokens | 60.2 / 54.3 tok/s |
| 1.0.0 | v2 / v3 | 8 x 1,024 tokens of agentic text | decode, teacher-forced, warm | 77.2 / 74.1 tok/s |
| 1.0.0 | v2 / v3 | 15,360-token prompts of agentic coding conversations | decode, 1,024 teacher-forced steps | 77.4 / 74.7 tok/s |
| 1.0.0 | v2 / v3 | 12 agentic tasks through the server | completion tokens per second | 64.5 / 62.4 tok/s |
| 1.0.0 | v2 | the same tasks after a 65K-token prefix | completion tokens per second | 33.3 tok/s |
| 1.0.0 | v2 | the same tasks after a 253K-token prefix | completion tokens per second | 14.9 tok/s |
| 1.0.0 | v2 / v3 | Lucebox set, 8 x 1,024 tokens | top-256 KL vs the lossless model | 0.0816 / 0.0768 |
| 1.0.0 | v2 / v3 | 64 x 2,048 tokens of agentic coding conversations | perplexity | 9.672 / 9.549 |
| 1.0.0 | v2 / v3 | agentic set, 16 x 1,024 tokens | perplexity | 5.200 / 5.265 |

The first block (decode at 2.8K and 64K, prefill) is a same-boot A/B with the expert placement and lent tail fixed:
4 rounds at 2.8K, 3 at 64K, standard deviations of 0.03-0.35 tok/s. The v2 / v3 rows were measured on one boot
with the same placement ranking; teacher-forced and 2.8K rows are means of 2 runs (v3) and 7 runs (v2). The task suite
is 12 agentic tasks (tool use, file edits, stopping) through the server with its default sampling; its rate is the
completion tokens of all model requests over their time, prefill of each turn's new tokens included, 48-84 task runs
per arm; v3 passed 48 of 48 runs, v2 80 of 84.

## Qwen4-35B-A3B

Model: [ProCreations](https://huggingface.co/ProCreations/Qwen4-35B-A3B-EXL3-5.05bpw)' EXL3 5.05 bpw experts spliced
onto Unsloth's Q8_0 dense and MTP layers, the BF16 PLE table, RadixArk's DFlash2 drafter with a draft vocabulary.
Options: `--ctx 524288 --kv-int8 --kv-floor 16384 --expert-gb 23.5` (every expert on the RTX 5090), and the opt-in
prefill options `QW_PF_FP16_ACC=dense QW_PF_GDN_TC=1` where noted.

| Release | Model / quant | Context | Metric | Value |
|---|---|---|---|---:|
| 1.0.0 | EXL3 5.05 bpw | 44-token prompt, 208-token reply | decode, greedy | 652.1 tok/s |
| 1.0.0 | EXL3 5.05 bpw | 7,942-token document, 180-token reply | decode, greedy | 532.2 tok/s |
| 1.0.0 | EXL3 5.05 bpw | 189-token prompt, tool call | decode, greedy | 582.5 tok/s |
| 1.0.0 | EXL3 5.05 bpw | image, 120-token reply | decode, greedy | 512.2 tok/s |
| 1.0.0 ¹ | EXL3 5.05 bpw | agentic file edit | decode, greedy, 3 rounds | 1,008.6 tok/s |
| 1.0.0 ¹ | EXL3 5.05 bpw | agentic bug analysis | decode, greedy, 3 rounds | 669.4 tok/s |
| 1.0.0 ¹ | EXL3 5.05 bpw | code | decode, greedy, 3 rounds | 746.6 tok/s |
| 1.0.0 ¹ | EXL3 5.05 bpw | 16K-token prompt | prefill, cold | 10,469 tok/s |
| 1.0.0 ¹ | EXL3 5.05 bpw | 32K-token prompt | prefill, cold | 11,513 tok/s |
| 1.0.0 ¹ | EXL3 5.05 bpw, opt-in prefill | 4K / 16K / 32K-token prompt | prefill, cold | 12,546 / 11,382 / 12,357 tok/s |
| 1.0.0 ¹ | EXL3 5.05 bpw | 523,955-token prompt | prefill and reply | 48.8 s |
| 1.0.0 ¹ | EXL3 5.05 bpw, opt-in prefill | 523,955-token prompt | prefill and reply | 46.9 s |
| 1.0.0 ¹ | EXL3 5.05 bpw | 4 x 256 tokens (code, math, agent text, prose) | decode KL vs Q8_0 + BF16 PLE teacher | 0.0291, top-1 92.19% |
| 1.0.0 ¹ | EXL3 5.05 bpw / opt-in prefill | the same | prefill KL vs the same teacher | 0.0306 / 0.0286 |

The decode rows are single greedy requests, the speculative drafts included (the output equals plain decoding).
Prefill rows: 2 rotated rounds of cold prompts (default rows: spreads under 0.1%). The 524K prompt is a
needle-in-a-haystack request over the full window. KL: the teacher is the Q8_0 model on the exact path with the BF16
PLE table, int8 KV cache for the candidate. Other quantizations: the [model guide](models/qwen4-35b-a3b.md#files).

## Qwen3.8-Flash-Next

Model: Unsloth's `UD-IQ3_XXS` with Strata's MTP draft layer, draft vocabulary and expert profile. Options:
`--ctx 262144 --kv-int8 --expert-gb 19.0 --cpu-threads 14 --tier 4/8/384/0/0.85/1/1.5/256/128/0/1` on the RTX 5090;
experts that do not fit run on the CPU.

| Release | Model / quant | Context | Metric | Value |
|---|---|---|---|---:|
| 1.0.0 | UD-IQ3_XXS | 33-token prompt, 149-token reply | decode, greedy | 238.5 tok/s |
| 1.0.0 | UD-IQ3_XXS | 7,931-token document, 180-token reply | decode, greedy | 311.6 tok/s |
| 1.0.0 | UD-IQ3_XXS | 283-token prompt, tool call | decode, greedy | 215.3 tok/s |
| 1.0.0 | UD-IQ3_XXS | image, 120-token reply | decode, greedy | 251.0 tok/s |
| 1.0.0 ¹ | UD-IQ3_XXS | 261,802-token prompt | prefill and reply | 35.9 s |

Decode rows are single greedy requests with MTP drafts and prompt lookup. Time to first token for conversations that
share a prefix with an earlier one: the [model guide](models/qwen3.8-flash-next.md#quality-and-speed).

## Method

- **Greedy and exact.** Speed runs decode greedily (temperature 0, thinking off unless the request says otherwise), so
  the same build gives the same tokens and runs compare like with like.
- **Cold and warm.** "Cold" prompts share no prefix with anything the server has cached; "warm" runs repeat a
  workload after a first pass. Teacher-forced runs feed a fixed text and time each decode step, so every arm decodes
  the same tokens.
- **Same boot.** Comparisons between builds or quants run on one boot, with the arms' order rotated between rounds:
  a reboot or a memory-timing change moved warm decode by up to 5% on this machine.
- **Quality.** KL is the mean KL divergence of the candidate's next-token distribution from a teacher's: for
  DeepSeek V4.1 Flash 1214 the official MXFP4 experts over the teacher's top 256 tokens, for Qwen4-35B-A3B the Q8_0
  model on the exact path. Top-1 is how often both pick the same token.

## Measure your own

- **`luma gen`** prefills a prompt in chunks and decodes greedily with the server's placement options, then prints
  `prefill N tokens in S s (R tok/s)` and `decode N tokens in S s (R tok/s)`:

  ```bash
  ./target/release/luma gen --model MODEL.gguf --engram ENGRAM_DIR --rank expert-rank.json \
    --ids @prompt.ids -n 128 --ctx 131072 --gpu0-gb=-1.5 --arena-gb 100
  ```

  `--ids` takes comma-separated token ids or `@file`. `luma qwen-gen` reports decode speed for the Qwen models.
- **`luma eval`** measures KL, top-1 agreement and perplexity against teacher log-probabilities.
- **Through the server**, each request logs a `done` line with `prompt_tokens`, `cached_prompt_tokens`,
  `prefill_ms`, `decode_ms`, `prefill_tps` and `decode_tps`. Streamed chat completions end with llama.cpp's
  `timings` object: `prompt_n` (prompt tokens processed), `cache_n` (reused from the conversation cache),
  `prompt_ms`, `prompt_per_second`, `predicted_n`, `predicted_ms` and `predicted_per_second`. Decode speed counts the
  tokens after the first, which comes with the prefill. `/metrics/requests` keeps the same figures per request
  ([API](api.md)).

Tool details: [development](development.md).
