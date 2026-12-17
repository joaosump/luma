# Qwen3.8-Flash-Next

[Documentation index](../README.md) · [Back to the README](../../README.md)

Luma serves [Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) from Unsloth's GGUF (architecture
`qwen4exp`) with up to 262,144 tokens of context, image input through an external encoder, multi-token-prediction
(MTP) drafts with prompt lookup, and the Chat Completions and Messages APIs. Requests are converted as
[Strata](https://github.com/Niko1221/Strata)'s server does for this model: the same chat template input, the same
reasoning and tool-call handling, checked against Strata's code by the tests.

## Files

| File | Option | Notes |
|---|---|---|
| Unsloth's GGUF, the first of its shards | `--model` | Tokenizer and chat template come from the GGUF (`--chat-template FILE` overrides the template) |
| An expert ranking (Strata's `data/expert-profile.bin`) | `--expert-profile` | Which experts the GPU store holds; without it, layer-major order |
| `mmproj-BF16.gguf` from Unsloth's repository | `--mmproj` | Image input, with the encoder below |
| Strata's `strata-vision` encoder | `--vision-encoder` | Started by the server before the model loads |
| An MTP draft layer and draft vocabulary in Strata's format | `--mtp`, `--mtp-draft-vocab` | Speculative decoding; the output equals plain decoding |

Development and testing use `UD-IQ3_XXS`; Unsloth's other dynamic quantizations load the same way.

## Download

```bash
pip install -U huggingface_hub
hf download unsloth/Qwen3.8-Flash-Next-GGUF --local-dir Qwen3.8-Flash-Next-GGUF \
  --include "UD-IQ3_XXS/*" mmproj-BF16.gguf
```

## Run

```bash
./target/release/luma-server \
  --model Qwen3.8-Flash-Next-GGUF/UD-IQ3_XXS/Qwen3.8-Flash-Next-UD-IQ3_XXS-00001-of-00004.gguf \
  --ctx 262144 --kv-int8 --expert-gb 12 \
  --host 0.0.0.0 --port 8090
```

- `--expert-gb` sets the GPU memory for resident experts; the rest run on the CPU (`--cpu-threads`, default 8).
- `--kv-int8` stores the attention caches in int8: half the memory of f16.
- Image input: add `--mmproj Qwen3.8-Flash-Next-GGUF/mmproj-BF16.gguf` and `--vision-encoder` with the path to
  Strata's `strata-vision`. `--vision-devices` runs the encoder on another GPU, so its memory stays with experts.
- Speculative decoding: add `--mtp` and `--mtp-draft-vocab` with an MTP draft layer and draft vocabulary in Strata's
  format.

The [benchmarks](../benchmarks.md)' reference configuration, on a 32 GB RTX 5090 (CUDA device 0) with the image
encoder on the second GPU (`--vision-devices 1`):

```bash
./target/release/luma-server \
  --model /models/Qwen3.8-Flash-Next-UD-IQ3_XXS-00001-of-00004.gguf \
  --expert-profile /models/expert-profile.bin \
  --mtp /models/mtp/rt --mtp-draft-vocab /models/draft_vocab_en.bin \
  --mmproj /models/mmproj-BF16.gguf --vision-encoder /opt/strata-vision --vision-devices 1 \
  --ctx 262144 --kv-int8 --expert-gb 19.0 --cpu-threads 14 \
  --tier 4/8/384/0/0.85/1/1.5/256/128/0/1 \
  --host 0.0.0.0 --port 8090
```

`--tier` sets the adaptive expert tier, which moves experts between the GPU store and the CPU as the conversation's
routing changes. A start takes 12-15 s when the model's files are in the page cache.

Requests:

- Thinking: `"reasoning_effort"` (`none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`) or
  `"chat_template_kwargs": {"enable_thinking": false}`. The default sampling is the model card's: temperature 1.0,
  top_p 0.95, top_k 20.
- `max_tokens` counts the thinking: from 1,024 tokens on, the thinking is closed early enough to leave the answer a
  quarter of it, or at `reasoning_budget_tokens`. Without `max_tokens` a reply may use the rest of the context.
- Images: OpenAI `image_url` parts as data URLs or base64, `input_image`, and Anthropic image blocks. Remote URLs and
  file paths are refused. At most 1,024 image tokens a picture by default (`--vision-max-tokens`).
- `/v1/responses` answers 400; `response_format` supports `text` and `json_object`; `logprobs` is not supported.

Endpoints and fields: [API](../api.md).

## Memory

On the reference configuration above:

- **GPU (32 GB):** 19.0 GiB of routed experts (9,998 of 24,576), the dense layers, the MTP drafter and the attention
  caches. The caches are elastic (`--kv-floor`, default 16,384 positions): until a conversation needs the cells,
  their memory holds about 1,800 more experts. 194 MiB stay free after load.
- **RAM:** every expert in pinned memory for the CPU threads (about 47 GB), the per-layer embedding table locked in
  RAM (27 GB), 8 GB pinned for parked conversations (`--park-gb`) and 16 prompt-cache snapshots of about 118 MB each
  (`--snapshots`). Plan for about 96 GB with the default caches.

## Quality and speed

The engine's Qwen3.8 kernels are checked against reference dumps and Strata's residuals (the GPU tests in
[development](../development.md)); speculative decoding gives the same tokens as plain decoding.

Greedy replies through the server on the reference configuration, Luma 1.0.0, one run each: a short coding answer
238.5 tok/s, an answer after a 7.9K-token document 311.6 tok/s, a tool call 215.3 tok/s, an image description
251.0 tok/s. A 261,802-token prompt was read in 35.9 s on a development build before 1.0.0 with the same outputs.
More in [benchmarks](../benchmarks.md).

The conversation cache matters as much as raw speed for agents:

- A state snapshot is kept at each prompt's last message boundary, so an agent's next turn reads only what is new.
- A system prompt and tool schemas of 2,048 tokens or more leave a head snapshot, so a new conversation that opens
  the same way resumes after them: 0.12-0.20 s to the first token instead of 2.3 s for a 7.7K-token one.
- A long cold prompt leaves mid snapshots at chunk ends, so another conversation over the same document resumes
  there with the same values as a cold read: a 118K-token prompt 30.5 s to first token cold, 6.0 s resumed.
- With `QW_KV_DISK_DIR` (or `LUMA_KV_DISK_DIR`) conversations persist on disk across restarts.

## Options

Qwen options are in [Settings](../settings.md#qwen-options), the `QW_*` environment variables in
[Settings: Qwen](../settings.md#qwen), the options all families share in
[Server options](../settings.md#server-options).
The ones most often changed: `--expert-gb`, `--expert-profile`, `--cpu-threads`, `--kv-int8`, `--kv-floor`,
`--tier`, `--snapshots`, `--park-gb`, `--mtp` and `--mtp-draft-vocab`, and the image options. How the engine
works: [architecture](../architecture.md).
