# API

`luma-server` serves OpenAI- and Anthropic-compatible endpoints, llama.cpp-compatible utility endpoints, a JSON
metrics API, a live dashboard and a chat playground, all on one port (`--host`, `--port`; default `127.0.0.1:8090`).
Server options are in [settings](settings.md#server-options).

## Endpoints

Every route the server registers (`engine/src/server/mod.rs`):

| Endpoint | Description |
|---|---|
| `POST /v1/chat/completions` | OpenAI Chat Completions: streaming, tool calls, image input and reasoning |
| `POST /v1/responses` | OpenAI Responses (DeepSeek V4.1 Flash; the Qwen models answer 400) |
| `POST /v1/messages` | Anthropic Messages |
| `POST /v1/messages/count_tokens` | Anthropic token counting |
| `GET /v1/models` | The served model |
| `GET /health`, `GET /v1/health` | `200` once the model is loaded; `503` while it loads, drains or after a failure |
| `GET /props` | Server properties in llama.cpp's format (context size and modalities), for existing llama.cpp clients |
| `GET /slots` | Request slots and their state, in llama.cpp's format |
| `POST /tokenize`, `POST /detokenize`, `POST /apply-template` | Tokenizer and chat-template utilities, in llama.cpp's format |
| `GET /metrics` | All metrics as one JSON object |
| `GET /metrics/live`, `/metrics/requests`, `/metrics/history`, `/metrics/experts` | The dashboard's incremental pieces |
| `GET /`, `GET /dashboard` | The dashboard |
| `GET /assets/{name}`, `GET /favicon.ico` | The dashboard's scripts, styles, fonts and images |
| `GET /playground` | A chat page |

`LUMA_WEB_UI=0` removes `/`, `/dashboard`, `/playground`, `/assets/*` and `/favicon.ico`; `LUMA_PLAYGROUND=0` removes
`/playground` only. Any other path answers 404. Request bodies may be up to 256 MiB (a 1M-token conversation is
several MB of JSON before any images).

`/v1/models` lists one model: `id` (`--model-name`), `context_length` and `meta.n_ctx` (`--ctx`), `max_tokens`
(`--max-tokens`) and `architecture.input_modalities` (`image` when image input is loaded). `/health` answers
`{"status", "model", "pending"}` with status `ok`, `loading`, `draining` or `error`; what the server does while it
loads, drains and after a failure is in [architecture](architecture.md#lifecycle).

### Model families

DeepSeek V4.1 Flash serves every endpoint above. The Qwen models (Qwen3.8-Flash-Next, Qwen4-35B-A3B) serve chat
completions and Anthropic Messages (with token counting) and answer 400 on `/v1/responses`; how their requests are
converted is in [architecture](architecture.md#request-handling).

## Requests

**Reasoning.** DeepSeek V4.1 Flash thinks by default: `"reasoning_effort"` selects the effort, and `"none"` (or
Anthropic's `"thinking": {"type": "disabled"}`) turns thinking off. The Qwen models take the same
`"reasoning_effort"` values (none, minimal, low, medium, high, xhigh, max), `reasoning.effort`, or
`"chat_template_kwargs": {"enable_thinking": false}` (also `template_vars`).

**Thinking budget.** DeepSeek takes Anthropic's `thinking.budget_tokens`: at the budget the thinking is closed with a
one-pass `</think>` wrap-up. When a DeepSeek turn stops inside `<think>` with empty content and no tool calls, the
server continues it with `</think>` (`LUMA_THINK_RECOVER`). The Qwen models take `reasoning_budget_tokens`,
`thinking_budget_tokens` or `thinking.budget_tokens`, and `max_tokens` counts the thinking.

**Sampling.** Requests may set `temperature`, `top_p`, `top_k`, `presence_penalty`, `frequency_penalty` and
`max_tokens` (`max_completion_tokens`); the server's defaults apply otherwise. The Qwen models also take `seed`.
DeepSeek requests may set `hesitation_penalty`, a logit penalty on hesitation tokens ("Wait", "But",
"Alternatively", ...) while reasoning, overriding `--hesitation-penalty`.

**Tools and output.** Tool definitions, `tool_choice`, tool results and streamed tool calls work on chat completions
and Messages. `stop` (chat completions) and `stop_sequences` (Messages) end the answer. The Qwen models support
`response_format` `text` and `json_object`; `json_schema` answers 400.

### Request extras

| Field | Endpoints | Effect |
|---|---|---|
| `"ablate": true \| false` | chat completions, Messages, Responses | With `LUMA_ABLATE` loaded, applies the ablation to this request's prefill and decode or not; without the field `LUMA_ABLATE_DEFAULT` decides; without `LUMA_ABLATE` it is ignored ([architecture](architecture.md#ablation)) |
| `"return_progress": true` | streamed chat completions | `prompt_progress` chunks during the prefill (below) |
| `"logprobs": true`, `"top_logprobs": N` | chat completions (DeepSeek) | Log-probabilities per generated token (below) |
| `"hesitation_penalty": X` | DeepSeek | See Sampling above |

### Images

DeepSeek V4.1 Flash takes images as data URLs or inline bytes when its vision weights are loaded (`vision.safetensors`
beside the model, or `--vision`); they are expanded into their spans in the prompt. The server remembers the size and content
hash of the last 1,024 images, so a conversation that sends its images again with every turn has only those decoded that the
KV cache does not hold.

The Qwen models take images when `--mmproj` and `--vision-encoder` are given (else 400):

- OpenAI `image_url` parts (a data URL or bare base64), Responses-style `input_image` parts and Anthropic image blocks
  (`source` with base64 data).
- JPEG, PNG, BMP and GIF pass through unchanged; WebP and JPEGs whose EXIF orientation rotates them are decoded,
  turned upright and sent as PNG. TIFF and AVIF are not decoded.
- At most 1,024 image tokens per picture by default (`--vision-max-tokens`; 300 with `--vision-cpu`).
- Remote URLs and file paths are refused: the server downloads nothing and reads no files. Send images inline.
- The encoded rows of recent images are cached by content (up to 64 images or 1 GiB), so a conversation that sends its
  pictures again with every turn encodes each once, and decodes none of those again.

## Responses

### Usage

Usage reports the prompt tokens reused from the conversation cache: OpenAI `prompt_tokens_details.cached_tokens` and
DeepSeek `prompt_cache_hit_tokens`; Anthropic `cache_read_input_tokens`, with `input_tokens` the rest of the prompt
(`cache_creation_input_tokens` stays 0). The start of a response waits for the engine to pick its cache source.

### Timings and progress

- Streamed chat completions end with llama.cpp's `timings`: `prompt_n` the prompt tokens processed (not reused from
  the conversation cache), `cache_n` the reused ones, `prompt_ms`, `prompt_per_second` = prompt_n / prompt_ms, and
  the decode figures.
- With `return_progress: true`, streamed chat completions send `prompt_progress` `{total, cache, processed, time_ms}`
  chunks during the prefill.

### Log-probabilities

Chat completions `logprobs: true` with `top_logprobs` (0-20): each token's log-softmax under the raw logits (before
the hesitation penalty and sampling, which they do not change). The array covers every generated token in order,
the thinking's included (not the stop token): it does not follow the `reasoning_content` / `content` split.
Streamed, a chunk carries the tokens generated since the previous chunk, whichever field their text went to.
DeepSeek V4.1 Flash only; the Qwen models do not return log-probabilities.

### Errors

A streamed request whose generation fails mid-stream ends with an error event instead of looking finished: chat
completions send `data: {"error": {...}}` and then `[DONE]`; Anthropic Messages and Responses send `event: error`.
While the model loads, generation endpoints answer 503 with `Retry-After` ([architecture](architecture.md#lifecycle)).

## llama.cpp-compatible endpoints

`server/compat.rs` serves llama.cpp's shapes for existing clients:

- `GET /props`: the model name, context size, modalities, sampling defaults, chat format and template, build info.
- `GET /slots`: one entry per engine slot (`--slots`) with `n_ctx` and `is_processing`.
- `POST /tokenize` `{content, add_special, with_pieces}` -> `{tokens}`.
- `POST /detokenize` `{tokens}` -> `{content}`.
- `POST /apply-template` (a chat completions body) -> `{prompt}`.

The tokenizer and template endpoints need no engine, so they answer while the model loads.

## Dashboard and metrics

<p align="center">
  <img src="media/dashboard.png" width="900" alt="The Luma dashboard: expert placement across GPU, RAM and NVMe, and where decoding found the experts it picked">
</p>

`luma-server` serves a live dashboard at `/` (also `/dashboard`; startup log: `dashboard: http://<host>:<port>/`). While
its tab is visible it polls `/metrics/live` every second (a hidden tab stops, and catches up when shown) and fetches the
rest incrementally:

| Endpoint | Contents |
|---|---|
| `/metrics/live` | the current state, polled every second |
| `/metrics/requests?after=<seq>` | the last 2,000 requests: queue / prefill / decode times, where each prompt resumed in the conversation cache, a conversation tag (a hash of the first 1,024 prompt token ids), the slot |
| `/metrics/history?since=<unix s>` | 24 h at 10 s per row |
| `/metrics/experts` | the 40 x 384 expert map and decode picks per layer by where they were served |
| `/metrics` | everything in one object (the newest 200 requests, the 60 s sparklines, the engine's `version` and `commit`) |

The page shows: a health strip computed by the server (each GPU's temperature, NVML throttle reasons and SM clock, CPU
Tctl from hwmon `k10temp`, MemAvailable, PSI memory and I/O, swap read back over the last 10 s (swap merely held is no
alarm), context fill, disk reads while only decode runs (informational when the file tier outgrows the RAM left for the
page cache), decode speed against the median of recent requests of the same context size); the current request
(prefill chunk, layer, last chunk's speed and an ETA range); the decode budget per token (the CPU expert worker's
forward / prep / idle ms, its expert read GB/s while in forward, file-tier picks per token, lookahead hits, the share of
picks served from VRAM); 60 s sparklines (with two GPUs, each GPU's under its number and name); per-core CPU load by
role; a session timeline; a 24 h history chart (each GPU's series); decode and prefill speed against prompt size; the
expert placement heatmap; VRAM by use on each GPU and RAM by use; the conversation cache; the NVML readings of the GPUs
the engine runs on (matched by UUID: NVML also lists the GPUs `CUDA_VISIBLE_DEVICES` hides); the request table and
session benchmarks. Its sampler thread runs on the aux CPUs from load on: once a second while someone polled in the
last 10 s, else once per 10 s without NVML's PCIe throughput. The engine thread adds one relaxed atomic per token and a
few per prefill layer, the CPU expert worker one relaxed store per layer job. No prompt or answer text is stored.

The dashboard and the metrics serve the Qwen models too: the request records carry where each prompt resumed (`live`,
`snapshot`, `mid`, `parked`, `disk`, `none`), its conversation tag and timings; prefill progress updates per chunk;
the expert map shows the VRAM store (code 0) and the CPU arena (3) as loaded (the adaptive tier's later moves are not
shown); the decode budget has the CPU expert worker's busy time only; VRAM by part breaks out dense weights, KV/GDN
cache, MTP drafter, GPU expert store, rest and free; the conversation cache lists the parked conversations against
`--snapshots` and `--park-gb` and (when `QW_KV_DISK_DIR` or `LUMA_KV_DISK_DIR` is set) the `.qkc` conversation lines
persisted on disk across restarts.

## Playground

`/playground` is a chat page over `/v1/chat/completions` on the dashboard's design (`playground.html`,
`dashboard/playground.js`, `dashboard/markdown.js`): streamed replies with safe DOM-built Markdown (incremental block
updates, headings, lists, tables, blockquotes, `http:`/`https:` links, fenced code with Copy), live prefill progress
and reasoning timer, tool calls, model-aware defaults from `/props`, context-window fill bar, per-message actions
(edit & re-run, regenerate, branch, retry, delete, copy), multi-conversation `localStorage` persistence with
JSON/Markdown export and import, and pasted/dropped/attached images when vision is enabled. All text is set as text,
never as HTML. `LUMA_PLAYGROUND=0` turns `/playground` off; `LUMA_WEB_UI=0` disables `/`, `/dashboard`, `/playground`
and `/assets/*`.

## Logs

The server logs to standard output (`RUST_LOG` sets the filter, default `info`). The lines most useful for diagnosis:

| Line | Family | Contents |
|---|---|---|
| `prompt cache` | DeepSeek | `reused` tokens, `from` (live, snapshot, checkpoint, parked, parked checkpoint, slot checkpoint, none), `exact`, `ablate` |
| `prefill timing` | DeepSeek | per prefill: tokens, total, admission, buffers, MoE time and the slowest layer, file-tier waits and experts (and how many came from the page cache), Engram waits, CPU experts' time, prompt-end checkpoint |
| `slow layer: waited for file-tier experts` | DeepSeek | a prefill layer that waited longer than `LUMA_SLOW_LAYER_MS` for its file-tier experts: experts read, the slowest read, reads over 100 ms, memory pressure |
| `qwen4exp prompt in … s, … tok/s decode` | Qwen | per request: prompt tokens, where it resumed (`resumed`, `from`), tokens fed, speculative rounds and accepted drafts, prompt-lookup rounds, CPU expert picks |

`LUMA_PROF=1` adds per-section timings (synchronizing, so slower); the other debug variables are in
[settings](settings.md#debug).
