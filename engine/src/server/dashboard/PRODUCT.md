# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Users

The operator of a single-user inference server: one machine with one or two consumer GPUs and a large RAM arena,
serving coding agents that run on other machines. The dashboard stays open in a desktop browser while the agents work;
when the operator tunes the engine, they dig into it.

## Product Purpose

The live dashboard of Luma's server (`luma-server`), at `/` on port 8080. It shows:

- what the server is doing now: the request in progress, its speed, progress and ETA;
- whether the box is healthy: each check with its thresholds, and since when it has been in that state;
- the measurements used to tune the engine: the decode budget per token, expert placement and where decode picks are
  served from, memory, the conversation cache, per-request records, and up to 24 h of history.

Success: a glance answers "is it generating, how fast, is anything wrong", and a tuning session finds every reading
without leaving the page.

## Positioning

One engine's dashboard for every model it serves: DeepSeek V4.1 Flash and the Qwen models. It must feel like one
engine, not a puzzle of different engines. Its readings come from the engine's own counters, which a generic system
monitor cannot show:

- the CPU expert worker's idle / prep / forward time;
- expert tiers (GPU, lent tail, CPU arena, file);
- the lookahead prefetch;
- parked conversations and checkpoints.

## Operating Context

- Served by `luma-server`, one model at a time, on a trusted LAN with no authentication. Every model serves this same
  dashboard from the same `/metrics/*` API.
- The page polls `/metrics/live` every second while it is visible (a hidden tab pauses and catches up on return) and
  fetches the rest incrementally: `/metrics/requests`, `/metrics/history` (10-s rows kept 24 h) and `/metrics/experts`.
- A chat page is at `/playground` (`LUMA_PLAYGROUND=0` turns it off). It shares the dashboard's design system: the
  theme, the fonts, the top bar, the cards, badges and buttons; each reply ends with its numbers in the live tile's
  chips.

## Capabilities and Constraints

- Pages and their assets embedded in the server binary (`/assets/`): no dependencies, no build step, no external
  requests, text written with `textContent`.
- Every field and reading of the page stays.
- States to carry:
  - idle, prefill (ETA, chunk and layer progress), decode, several slots, queued requests;
  - disconnected (the last readings, marked stale);
  - health levels ok / warning / critical, with their thresholds;
  - empty history; no GPU readings (NVML unavailable);
  - one GPU or two (DeepSeek split across GPU 0 and GPU 1): each GPU's readings, health checks, history series and
    VRAM named by its number.
- This design was candidate 4 of the proof-of-concept designs; it is the engine's page.

## Brand Commitments

- The theme is tweakcn's "Darkmatter" in dark mode: Geist Mono as the sans, JetBrains Mono as the mono, an orange
  primary, a teal secondary and a 0.75rem radius. The reference is tweakcn's dashboard preview.
- It must not read as another engine's monitor: the first version was laid out after one and was replaced.

## Evidence on Hand

- Live data from a running server; recorded responses of every endpoint and the previous pages' source were kept
  beside the proof-of-concept designs, outside this repository.
- Qwen's data shapes come from its `metrics.rs`.

## Product Principles

1. Live state first: the first screen answers "is it generating, how fast, is anything unhealthy".
2. One engine: each model's readings sit in the same places of one layout; nothing looks bolted on.
3. Organise the readings; never drop one.
4. Status colours mean status: warnings and criticals stand out because nothing else uses those colours.

## Accessibility & Inclusion

Keep what the current page has:

- level shapes, so a level is never shown by colour alone;
- polite live announcements of state changes;
- sortable table headers that work from the keyboard;
- visible focus;
- reduced motion.
