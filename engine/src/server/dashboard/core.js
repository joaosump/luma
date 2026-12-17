// Luma dashboard: the data layer. It polls /metrics/live every second and fetches the rest incrementally
// (/metrics/requests?after= when new records exist, /metrics/history?since= when a 10-s row was added,
// /metrics/experts when the expert map's version changes and every 10 s for the per-layer counts), and turns each
// reading into view models; app.js lays them out. Text is written with textContent only, and only when it changed.

export const $ = (id) => document.getElementById(id);
export const SVGNS = "http://www.w3.org/2000/svg";
export const nf = (v, d = 0) => (v == null || !isFinite(v) ? "–" : Number(v).toLocaleString("en-US", {minimumFractionDigits: d, maximumFractionDigits: d}));
export const gb = (b, d = 1) => (b == null ? "–" : nf(b / 1e9, d));
export const mb = (b) => (b == null ? "–" : nf(b / 1e6, 0));
export const mbs = (v) => (v == null ? "–" : nf(v, v < 10 ? 1 : 0));
export const ms = (v) => (v == null ? "–" : v >= 10000 ? nf(v / 1000, 1) + " s" : nf(v) + " ms");
// a share in percent: 0% and 100% only when exact; near the ends one more decimal, then "<0.1" / ">99.9"
export function pctv(p, d = 0) {
  if (p == null || !isFinite(p)) return "–";
  if (p <= 0 || p >= 100) return nf(p, d);
  const inside = (k) => { const r = Math.round(p * 10 ** k) / 10 ** k; return r > 0 && r < 100; };
  if (inside(d)) return nf(p, d);
  const k = Math.max(1, d);
  if (k > d && inside(k)) return nf(p, k);
  return p < 50 ? `<${nf(10 ** -k, k)}` : `>${nf(100 - 10 ** -k, k)}`;
}
export const pct = (f, d = 0) => (f == null || !isFinite(f) ? "–" : pctv(f * 100, d) + "%");
export const avg = (b) => (b && b.ms ? b.tokens / (b.ms / 1000) : null);
export const LV = ["ok", "warn", "crit"], LVW = {ok: "ok", warn: "warning", crit: "critical"};
// the engine's finish reasons as words: "ToolCalls" → "tool calls"
export const finishText = (f) => String(f || "–").replace(/([a-z])([A-Z])/g, "$1 $2").toLowerCase();
const FROM = {none: "new", live: "live cache", mid: "mid-prompt snapshot"};
export const from = (f) => (f ? FROM[f] || f : "–");
export function clock(t) { return new Date(t * 1000).toLocaleTimeString("en-GB", {hour: "2-digit", minute: "2-digit", second: "2-digit"}); }
export function hhmm(t) { return new Date(t * 1000).toLocaleTimeString("en-GB", {hour: "2-digit", minute: "2-digit"}); }
export function ago(t, now) { const s = Math.max(0, now - t); return s < 90 ? `${Math.round(s)} s` : s < 5400 ? `${Math.round(s / 60)} min` : `${nf(s / 3600, 1)} h`; }
export function dur(msv) { const s = (msv || 0) / 1000; return s < 90 ? `${nf(s, 1)} s` : s < 5400 ? `${nf(s / 60, 1)} min` : `${nf(s / 3600, 1)} h`; }
export function mmss(s) { if (s == null || !isFinite(s)) return "–"; s = Math.max(0, Math.round(s)); const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), x = s % 60; return h ? `${h}:${String(m).padStart(2, "0")}:${String(x).padStart(2, "0")}` : `${m}:${String(x).padStart(2, "0")}`; }
export function convColor(c) { if (!c) return "var(--accent)"; return `oklch(0.74 0.09 ${(parseInt(c, 16) * 137) % 360})`; }

// ---- DOM helpers: every write is skipped when nothing changed
export function setText(el, t) { t = String(t ?? ""); if (el && el.textContent !== t) el.textContent = t; }
export function T(id, t) { setText($(id), t); }
export function setStyle(el, k, v) { if (el && el.style[k] !== v) el.style[k] = v; }
export function setData(el, k, v) { if (!el) return; if (v == null) { if (k in el.dataset) delete el.dataset[k]; return; } if (el.dataset[k] !== v) el.dataset[k] = v; }
export function changed(node, sig) { if (node._sig === sig) return false; node._sig = sig; return true; }
export function mk(tag, cls, text) { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; }
export function svg(tag, attrs, text) { const e = document.createElementNS(SVGNS, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); if (text != null) e.textContent = text; return e; }
export function icon(name, cls = "i") { const s = svg("svg", {class: cls, "aria-hidden": "true"}); s.append(svg("use", {href: `/assets/icons.svg#${name}`})); return s; }
export function setBar(el, frac) { setStyle(el.firstElementChild, "width", `${(Math.max(0, Math.min(1, frac || 0)) * 100).toFixed(2)}%`); }
export const store = {get: (k, d) => { try { return localStorage.getItem("luma." + k) ?? d; } catch { return d; } }, set: (k, v) => { try { localStorage.setItem("luma." + k, v); } catch {} }};

// copy: Clipboard API in secure contexts (localhost), else selection fallback (LAN http)
export async function copy(text) {
  try { if (window.isSecureContext && navigator.clipboard) { await navigator.clipboard.writeText(text); return true; } } catch (_) { /* fall back */ }
  const ta = mk("textarea"); ta.value = text; ta.setAttribute("readonly", ""); Object.assign(ta.style, {position: "fixed", top: "0", opacity: "0"});
  document.body.append(ta); ta.select();
  let ok = false;
  try { ok = document.execCommand("copy"); } catch (_) { ok = false; }
  ta.remove();
  return ok;
}

// ---- state kept between polls
export const S = {
  spark: {}, sparkT: 0, needSpark: true,
  recs: [], seq: 0, kept: 2000, run: null,
  hist: {t: []}, histT: 0,
  expVer: -1, expAt: 0, ex: null,
  range: +store.get("range", 300), series: store.get("series", "tok_s"), scMode: store.get("scMode", "decode"),
  sort: {col: "time", dir: -1}, reqLimit: 20, reqFilter: {q: "", finish: "", from: "", slow: false}, selectedSeq: null,
  budget: null, decStreak: 0, failures: 0, lastOk: 0, lastState: null,
  dirty: {recs: true, hist: true, ex: true}, m: null, stale: false, paused: false,
};

// health check kind -> history series key for drilldown jump
export const HEALTH_SERIES = {
  gpu_temp: "gpu_temp", gpu_throttle: "gpu_util", gpu1_temp: "gpu1_temp", gpu1_throttle: "gpu1_util", cpu_temp: "cpu_temp",
  mem_available: "ram_available_gb", psi_mem: "psi_mem", psi_io: "psi_io",
  swap: "ram_available_gb", decode_disk: "disk_read_mb", slow_decode: "tok_s",
};

export const RANGES = [[300, "5 min"], [3600, "1 h"], [21600, "6 h"], [86400, "24 h"]];
if (!RANGES.some((r) => r[0] === S.range)) S.range = 300;
export const rangeName = () => RANGES.find((r) => r[0] === S.range)[1];
// [key, label, scale, unit, group]; speed series draw idle time as gaps, not zeros. GPU 1's series (gpu1_*) are offered
// only on two GPUs (seriesList), where every GPU series is named by its GPU.
export const SERIES = [
  ["tok_s", "Decode", 1, "tok/s", "Speed"], ["prefill_tok_s", "Prefill", 1, "tok/s", "Speed"],
  ["cpu_busy_frac", "CPU experts busy", 100, "%", "CPU"], ["cpu_fwd_gbs", "CPU expert read", 1, "GB/s", "CPU"], ["cpu", "CPU", 1, "%", "CPU"], ["cpu_temp", "CPU Tctl", 1, "°C", "CPU"],
  ["gpu_util", "GPU load", 1, "%", "GPU"], ["gpu_temp", "GPU temp", 1, "°C", "GPU"], ["gpu_power", "GPU power", 1, "W", "GPU"], ["gpu_mem_used_gb", "VRAM", 1, "GB", "GPU"],
  ["gpu1_util", "GPU 1 load", 1, "%", "GPU"], ["gpu1_temp", "GPU 1 temp", 1, "°C", "GPU"], ["gpu1_power", "GPU 1 power", 1, "W", "GPU"], ["gpu1_mem_used_gb", "GPU 1 VRAM", 1, "GB", "GPU"],
  ["ram_available_gb", "RAM available", 1, "GB", "Memory and I/O"], ["disk_read_mb", "Disk read", 1, "MB/s", "Memory and I/O"], ["psi_mem", "PSI memory", 1, "%", "Memory and I/O"], ["psi_io", "PSI I/O", 1, "%", "Memory and I/O"],
];
export const GAPS = new Set(["tok_s", "prefill_tok_s"]);
if (!SERIES.some((s) => s[0] === S.series)) S.series = "tok_s";
export const seriesColor = (k) => (k === "prefill_tok_s" ? "var(--prefill)" : k === "tok_s" ? "var(--decode)" : k.startsWith("cpu") ? "var(--cpu)" : k.startsWith("gpu1") ? "var(--gpu1)" : k.startsWith("gpu") ? "var(--gpu)" : "var(--chart-5)");

// ---- the engine's GPUs (GPU 0 first); two of them name each GPU reading by its GPU
export const gpuList = (m) => (m.hardware || {}).gpus || [];
export const dualGpu = (m) => gpuList(m).length > 1;
// "NVIDIA GeForce RTX 5090" -> "RTX 5090"
export const gpuShort = (name) => String(name || "").replace(/^NVIDIA\s+(GeForce\s+)?/i, "");
const GPU0_LABEL = {gpu_util: "GPU 0 load", gpu_temp: "GPU 0 temp", gpu_power: "GPU 0 power", gpu_mem_used_gb: "GPU 0 VRAM"};
// the history chart's series for this server: GPU 1's only with two GPUs
export function seriesList(m) {
  const dual = dualGpu(m);
  return SERIES.filter((s) => dual || !s[0].startsWith("gpu1_")).map((s) => (dual && GPU0_LABEL[s[0]] ? [s[0], GPU0_LABEL[s[0]], ...s.slice(2)] : s));
}

// the hardware readings with a 60-s sparkline (series name in hardware / history); with two GPUs the GPU readings come
// once per GPU (cardsView), GPU 1's series named gpu1_*
export const CARDS = [
  {key: "busy", label: "CPU experts busy", unit: "%", series: "cpu_busy_frac", max: 1},
  {key: "fwd", label: "CPU expert read", unit: "GB/s", series: "cpu_fwd_gbs", max: 100},
  {key: "gpu", label: "GPU load", unit: "%", series: "gpu_util", max: 100, gpu: true},
  {key: "vram", label: "VRAM", unit: "GB", series: "gpu_mem_used", gpu: true},
  {key: "temp", label: "GPU temp", unit: "°C", series: "gpu_temp", max: 90, gpu: true},
  {key: "power", label: "GPU power", unit: "W", series: "gpu_power", max: 100, gpu: true},
  {key: "pcie", label: "PCIe RX", unit: "MB/s", series: "gpu_pcie_rx_mb", max: 1000, gpu: true},
  {key: "cpu", label: "CPU", unit: "%", series: "cpu", max: 100},
  {key: "ram", label: "RAM used", unit: "GB", series: "ram_used"},
  {key: "disk", label: "Disk read", unit: "MB/s", series: "disk_read_mb", max: 100},
];
const GPU1_SERIES = CARDS.filter((c) => c.gpu).map((c) => c.series.replace(/^gpu_/, "gpu1_"));

// ---- transport
// a read that hangs (a suspended laptop, a dropped tunnel) fails after 10 s, so the poll ends and the page goes stale
async function getJson(path) { const r = await fetch(path, {cache: "no-store", signal: AbortSignal.timeout(10000)}); if (!r.ok) throw new Error(`${path}: HTTP ${r.status}`); return r.json(); }

// a sparkline's reading in /metrics/live's hardware: GPU 1's gpu1_<field> is gpus[1].<field>
const hwValue = (hw, k) => (k.startsWith("gpu1_") ? ((hw.gpus || [])[1] || {})[k.slice(5)] : hw[k]);
function takeSpark(m) {
  const hw = m.hardware || {}, keys = [...CARDS.map((c) => c.series), ...GPU1_SERIES, "tok_s", "prefill_tok_s"];
  if (m.history) {
    for (const k of keys) S.spark[k] = (m.history[k] || []).slice();
    S.spark.t = (m.history.t || []).slice();
    S.sparkT = hw.t || 0; S.needSpark = false;
    return;
  }
  if (!hw.t || hw.t === S.sparkT) return;
  S.sparkT = hw.t;
  for (const k of [...keys, "t"]) { const a = (S.spark[k] ||= []); a.push(k === "t" ? hw.t : hwValue(hw, k) ?? null); if (a.length > 60) a.shift(); }
}

// a restarted server (its start time, totals.since, changed) numbers its requests from 1 again
async function syncRequests(m) {
  const seq = m.requests_seq || 0, run = (m.totals || {}).since ?? null;
  if (seq < S.seq || run !== S.run) { S.recs = []; S.seq = 0; S.run = run; S.dirty.recs = true; }
  if (seq === S.seq) return;
  const r = await getJson(`/metrics/requests?after=${S.seq}`);
  S.recs.push(...(r.requests || []).filter((x) => x.seq > S.seq));
  S.kept = r.kept || S.kept;
  if (S.recs.length > S.kept) S.recs.splice(0, S.recs.length - S.kept);
  S.seq = r.seq || seq;
  S.dirty.recs = true;
}

async function syncHistory(m) {
  const last = m.history_last || 0;
  if (last < S.histT) { S.hist = {t: []}; S.histT = 0; }
  if (!last || last === S.histT) return;
  const h = await getJson(`/metrics/history?since=${S.histT}`);
  const cut = m.time - 86400, start = (h.t || []).findIndex((t) => t > S.histT);
  if (start >= 0) for (const k of Object.keys(h)) {
    if (!Array.isArray(h[k])) continue;
    (S.hist[k] ||= []).push(...h[k].slice(start));
  }
  let drop = 0;
  while (drop < S.hist.t.length && S.hist.t[drop] < cut) drop++;
  if (drop) for (const k of Object.keys(S.hist)) S.hist[k].splice(0, drop);
  S.histT = S.hist.t.length ? S.hist.t[S.hist.t.length - 1] : last;
  S.dirty.hist = true;
}

async function syncExperts(m) {
  const v = (m.engine || {}).experts_version || 0;
  if (v === S.expVer && (Date.now() - S.expAt < 10000 || !v)) return;
  S.ex = await getJson("/metrics/experts");
  S.expVer = v; S.expAt = Date.now();
  S.dirty.ex = true;
}

// a budget reading counts only when its ~2-s window was all decode: four polls in a row in decode, and the worker's
// idle + busy time within a quarter of the window's time per token (busy is prep + forward + the rest of its work, the
// next layer's lookahead prefetch and the hand-off: idle + prep + forward alone cover only ~2/3 of a step)
function takeBudget(m) {
  const hw = m.hardware || {}, st = (m.live || {}).state;
  S.decStreak = st === "decode" ? S.decStreak + 1 : 0;
  const sp = hw.cpu_split_ms_per_tok, busy = hw.cpu_busy_ms_per_tok, acc = sp && busy != null ? sp[0] + busy : 0;
  const steady = S.decStreak >= 4 && hw.step_ms && Math.abs(acc - hw.step_ms) <= 0.25 * hw.step_ms;
  if (steady) S.budget = {hw, t: m.time, steady: true};
  else if (S.budget) S.budget.steady = false;
}

const subs = [];
export function onUpdate(fn) { subs.push(fn); }
const staleSubs = [];
export function onStale(fn) { staleSubs.push(fn); }
// one more render outside the poll (a control changed)
export function rerender() { if (S.m) for (const f of subs) f(S.m); }

// a hidden tab does not poll (each /metrics/live read also keeps the server's sampler at 1 Hz); back in view it reads at
// once, asks for the 60-s sparklines again, and the incremental fetches pick up the records and history rows missed
let timer = 0, staleTick = 0, polling = false, started = false;
function stopStaleTick() { if (staleTick) { clearInterval(staleTick); staleTick = 0; } }
function startStaleTick() {
  if (staleTick) return;
  staleTick = setInterval(() => { if (S.stale && !document.hidden) for (const f of staleSubs) f(); else stopStaleTick(); }, 1000);
}
async function poll(force = false) {
  clearTimeout(timer); timer = 0;
  if (polling || (S.paused && !force)) return;
  polling = true;
  try {
    const m = await getJson("/metrics/live" + (S.needSpark ? "?spark=1" : ""));
    takeSpark(m);
    const results = await Promise.allSettled([syncRequests(m), syncHistory(m), syncExperts(m)]);
    for (const r of results) if (r.status === "rejected") console.warn("secondary metrics fetch failed:", r.reason);
    takeBudget(m);
    S.m = m; S.failures = 0; S.lastOk = Date.now(); S.stale = false;
    stopStaleTick();
    setData(document.body, "stale", null);
    for (const f of subs) f(m);
    S.dirty = {recs: false, hist: false, ex: false};
  } catch (e) {
    console.error(e);
    S.needSpark = true;
    if (++S.failures >= 2) {
      S.stale = true;
      setData(document.body, "stale", "1");
      startStaleTick();
      for (const f of staleSubs) f();
    }
  } finally {
    polling = false;
    if (!document.hidden && !S.paused) timer = setTimeout(poll, 1000);
  }
}
document.addEventListener("visibilitychange", () => {
  if (!started) return;
  if (document.hidden) { clearTimeout(timer); timer = 0; stopStaleTick(); return; }
  if (S.stale) startStaleTick();
  if (!S.paused) { S.needSpark = true; poll(); }
});
export function start() { started = true; poll(); }
export function setPaused(on) {
  S.paused = !!on;
  setData(document.body, "paused", S.paused ? "1" : null);
  if (S.paused) { clearTimeout(timer); timer = 0; }
  else { S.needSpark = true; poll(true); }
}
export function retryNow() {
  S.needSpark = true;
  if (S.paused) setPaused(false);
  else poll(true);
}
export function staleText() {
  return S.lastOk ? `Disconnected · last reading ${clock(S.lastOk / 1000)} (${ago(S.lastOk / 1000, Date.now() / 1000)} ago) · retrying` : "Not connected · retrying";
}

// ---- identity: one engine, the model second; the build when the server publishes it (older servers do not)
export function identity(m) {
  const eng = m.engine || {}, id = eng.model || "";
  const named = [
    [/^deepseek-v4\.1-flash/i, "DeepSeek V4.1 Flash"],
    [/^qwen3\.8-flash-next/i, "Qwen3.8 Flash Next"],
    [/^qwen4|^qwen35b/i, "Qwen4-35B-A3B"],
  ].find(([re]) => re.test(id));
  const quant = /ud-iq3_xxs/i.test(id) ? "UD-IQ3_XXS" : null;
  const build = eng.version ? `Luma ${eng.version}` + (eng.commit && eng.commit !== "unknown" ? ` · ${eng.commit}` : "") : null;
  return {engine: "Luma", model: named ? named[1] : id || "–", quant, id, build, ctx: eng.max_context, ctxShort: eng.max_context ? (eng.max_context >= 1 << 20 ? `${nf(eng.max_context / (1 << 20))}M` : `${nf(eng.max_context / 1024)}K`) : "–", slots: (m.live || {}).slots || 1};
}

// ---- view models
export function liveView(m) {
  const live = m.live || {}, eng = m.engine || {}, reqs = S.recs, last = reqs[reqs.length - 1], active = live.active || [];
  const life = eng.life || "ready", lifeErr = eng.life_error || "";
  const st = live.state || "idle", q = live.queued || 0;
  const v = {st, life, badge: {idle: "Idle", prefill: "Prefill", decode: "Decode"}[st] || st, label: "", hero: null, heroUnit: "tok/s", what: "", chips: [],
    progress: null, ticks: {n: 0, done: 0, part: 0}, active: active.length > 1 ? active : [], pill: "", spark: [], sparkKey: "tok_s", onset: null, last, queued: q};
  if (st === "prefill") {
    const tot = live.prompt_total || 0, read = live.prompt_read || 0, cached = live.cached_tokens || 0, frac = tot ? read / tot : 0;
    const newTot = Math.max(0, tot - cached), newRead = Math.max(0, read - cached);
    const eta = live.eta_s != null || live.eta_optimistic_s != null
      ? (live.eta_optimistic_s != null && live.eta_s != null ? `${mmss(live.eta_optimistic_s)}–${mmss(live.eta_s)}` : mmss(live.eta_s ?? live.eta_optimistic_s))
      : live.eta_prior_s != null ? `~${mmss(live.eta_prior_s)} (past prompts)` : null;
    v.label = `Reading the prompt · ${pct(frac)}` + (cached && newTot ? ` (${nf(newRead)} / ${nf(newTot)} new)` : "") + (eta ? ` · ETA ${eta}` : "");
    v.eta = eta; v.frac = frac;
    v.hero = nf(live.prefill_tok_s); v.what = "prefill, mean of this prompt";
    v.chips = [
      ["tokens", `${nf(read)} / ${nf(tot)}`],
      cached ? ["cached", `${nf(cached)} (${pct(tot ? cached / tot : 0)})`] : null,
      newTot ? ["new", `${nf(newRead)} / ${nf(newTot)}`] : null,
      live.from && live.from !== "none" ? ["resumed from", from(live.from)] : null,
      live.chunks > 1 ? ["chunk", `${nf(live.chunk)} / ${nf(live.chunks)}`] : null, live.layer ? ["layer", `${live.layer} / ${live.layers}`] : null,
      live.last_chunk_tok_s ? ["tok/s last chunk", nf(live.last_chunk_tok_s)] : null, ["elapsed", `${nf(live.elapsed_s, 1)} s`],
      life === "draining" ? ["server", "draining"] : null,
    ].filter(Boolean);
    v.progress = {frac, kind: "prefill"};
    v.pill = `Prefill ${pct(frac)}` + (live.prefill_tok_s ? ` · ${nf(live.prefill_tok_s)} t/s` : "");
    if ((live.chunks || 0) > 1) v.ticks = {n: live.chunks <= 200 ? live.chunks : 0, done: (live.chunk || 1) - 1, part: live.layer && live.layers ? live.layer / live.layers : 0};
    v.spark = S.spark.prefill_tok_s || []; v.sparkKey = "prefill_tok_s";
    v.onset = m.time - (live.elapsed_s || 0);
  } else if (st === "decode") {
    const tot = live.prompt_total || 0, cached = live.cached_tokens || 0, ctx = eng.max_context || 0;
    v.label = `Generating · ${nf(live.generated)} of ${nf(live.max_tokens)} tokens`;
    v.hero = nf(live.tok_s, 1); v.what = "decode, last ~2 s";
    v.chips = [
      ["prompt", nf(tot)],
      ["cached", tot ? `${nf(cached)} (${pct(cached / tot)})` : nf(cached)],
      live.from && live.from !== "none" ? ["resumed from", from(live.from)] : null,
      live.ttft_s != null ? ["TTFT", `${nf(live.ttft_s, 2)} s`] : null,
      ctx ? ["context", pct((tot + (live.generated || 0)) / ctx)] : null,
      ["elapsed", `${nf(live.elapsed_s, 1)} s`],
      life === "draining" ? ["server", "draining"] : null,
    ].filter(Boolean);
    v.progress = {frac: live.max_tokens ? live.generated / live.max_tokens : 0, kind: "decode"};
    v.pill = `Decode · ${nf(live.tok_s, 1)} t/s`;
    v.spark = S.spark.tok_s || [];
    v.onset = m.time - (live.elapsed_s || 0);
  } else if (life === "loading") {
    v.st = "loading"; v.badge = "Loading"; v.pill = "Loading model";
    v.label = "Loading the model… requests will be admitted once ready.";
    v.what = "Engine is initializing weights and caches.";
    v.spark = S.spark.tok_s || [];
  } else if (life === "draining") {
    v.st = "draining"; v.badge = "Draining"; v.pill = "Draining";
    v.label = "Server is draining — not admitting new requests.";
    v.what = last ? "Waiting for shutdown." : "Shutting down.";
    v.spark = S.spark.tok_s || [];
  } else if (life === "failed") {
    v.st = "error"; v.badge = "Failed"; v.pill = "Engine failed";
    v.label = lifeErr ? `Engine failed: ${lifeErr}` : "Engine failed to load.";
    v.what = "Check server logs for details.";
    v.spark = S.spark.tok_s || [];
  } else {
    v.label = last ? `Waiting for a request · the last one ended ${ago(last.time, m.time)} ago` : "Waiting for a request";
    // a one-token reply has no decode step, so no rate (the requests table shows "–" too)
    v.hero = last ? (last.generated > 1 ? nf(last.decode_tok_s, 1) : "–") : null; v.what = last ? "decode, last request" : "No requests since the server started.";
    v.chips = last ? [["tokens generated", nf(last.generated)], ["prompt", nf(last.prompt_tokens)], ["cached", nf(last.cached_tokens)], ["tok/s prefill", nf(last.prefill_tok_s)], ["finish", finishText(last.finish)]] : [];
    v.pill = "Idle";
    v.spark = S.spark.tok_s || [];
  }
  if (life === "draining" && (st === "prefill" || st === "decode")) v.pill += " · draining";
  if (active.length > 1) v.pill += ` · ${active.length} active`;
  if (q > 0) v.pill += ` · ${q} queued`;
  v.sparkT = S.spark.t || [];
  v.activeRows = v.active.map((a) => ({id: a.id, slot: a.slot, state: a.state,
    frac: a.state === "prefill" ? (a.prompt_total ? a.prompt_read / a.prompt_total : 0) : (a.max_tokens ? a.generated / a.max_tokens : 0),
    text: a.state === "prefill" ? `${nf(a.prompt_read)} / ${nf(a.prompt_total)} prompt · ${nf(a.prefill_tok_s)} tok/s` : `${nf(a.generated)} tokens · ${nf(a.decode_s ? a.generated / a.decode_s : 0, 1)} tok/s`}));
  return v;
}

export function healthView(m) {
  const h = m.health || {}, checks = h.checks || [], alerts = h.alerts || [], events = h.events || [];
  const lv = (c) => (c.level == null ? "na" : LV[c.level] || "crit");
  const probs = checks.filter((c) => c.level > 0).sort((a, b) => b.level - a.level);
  const oks = checks.filter((c) => !(c.level > 0));
  const nc = probs.filter((c) => c.level >= 2).length, nw = probs.length - nc;
  const okN = oks.filter((c) => c.level != null).length;
  const sum = !checks.length ? "No health readings" : !probs.length ? `All ${okN} checks ok` : [nc ? `${nc} critical` : null, nw ? `${nw} warning${nw > 1 ? "s" : ""}` : null].filter(Boolean).join(" · ");
  const lastEv = events[events.length - 1];
  return {
    sum, level: nc ? "crit" : nw ? "warn" : checks.length ? "ok" : null, okN, n: checks.length,
    probs: probs.map((c) => { const a = alerts.find((x) => x.kind === c.kind); return {kind: c.kind, lv: lv(c), label: c.label, value: c.value, limit: c.limit, since: a ? a.since : null, sinceText: a ? `since ${hhmm(a.since)} (${ago(a.since, m.time)})` : null}; }),
    oks: oks.map((c) => ({kind: c.kind, lv: lv(c), label: c.label, value: c.value, na: c.level == null, title: c.level == null ? `${c.label}: no reading` : `${c.label}: ok · ${c.limit || ""}`})),
    events: events.slice().reverse().map((ev) => ({time: ev.time, clock: clock(ev.time), lv: LV[ev.level] || "crit", text: `${ev.label}: ${LVW[LV[ev.level] || "crit"]} (${ev.value})`})),
    evSummary: lastEv ? `Recent changes (${events.length}) · last ${hhmm(lastEv.time)}: ${lastEv.label} ${LVW[LV[lastEv.level] || "crit"]}` : "No health changes since start",
  };
}

export function budgetView(m) {
  const b = S.budget, h = b ? b.hw : {}, sp = h.cpu_split_ms_per_tok || [null, null, null];
  const other = sp[2] != null && h.cpu_busy_ms_per_tok != null ? Math.max(0, h.cpu_busy_ms_per_tok - sp[1] - sp[2]) : null;
  return {
    has: !!b, steady: !!(b && b.steady),
    when: !b ? "no steady decode yet" : b.steady ? "live, last ~2 s" : `last steady decode, ${ago(b.t, m.time)} ago`,
    stepMs: h.step_ms, total: b ? `${nf(h.step_ms, 1)} ms` : "–", tps: b ? nf(1000 / h.step_ms, 1) : null,
    parts: [{name: "CPU forward", bytes: sp[2], color: "var(--cpu)"}, {name: "CPU prep", bytes: sp[1], color: "var(--cpu-2)"},
      {name: "CPU other (lookahead prefetch, hand-off)", bytes: other, color: "var(--cpu-3)"}, {name: "CPU idle (waiting on the GPU)", bytes: sp[0], color: "var(--gpu)"}],
    gbs: h.cpu_fwd_gbs, gbsText: h.cpu_fwd_gbs == null ? "–" : `${nf(h.cpu_fwd_gbs, 1)} GB/s of ~90`, gbsFrac: h.cpu_fwd_gbs == null ? 0 : Math.min(1, h.cpu_fwd_gbs / 108),
    facts: [
      ["File-tier picks per token", nf(h.file_picks_per_tok, 2)],
      ["Lookahead prefetch hit", pct(h.lookahead_hit, 1)],
      ["Picks served from VRAM", pct(h.vram_served, 1)],
      ["CPU worker busy", h.cpu_busy_ms_per_tok != null ? `${nf(h.cpu_busy_ms_per_tok, 1)} ms/token` : "–"],
    ],
  };
}

// one GPU's readings for the GPU tiles: [value, sub-line] by card key
function gpuVals(g) {
  return {
    gpu: [g.util == null ? null : nf(g.util), g.sm_clock ? `SM ${nf(g.sm_clock)} MHz` : ""],
    vram: [g.mem_used == null ? null : gb(g.mem_used), g.mem_total ? `of ${gb(g.mem_total)} GB` : ""],
    temp: [g.temp == null ? null : nf(g.temp), ""],
    power: [g.power == null ? null : nf(g.power), g.power_limit ? `limit ${nf(g.power_limit)} W` : ""],
    pcie: [g.pcie_rx_mb == null ? null : mbs(g.pcie_rx_mb), g.pcie_gen ? `Gen ${g.pcie_gen} x${g.pcie_width}` : ""],
  };
}
// the hardware tiles in order; one GPU: CARDS as they are. Two: the host's tiles, then each GPU's under a heading
// ({head}), GPU 1's keyed <key>1 on its gpu1_* series
export function cardsView(m) {
  const hw = m.hardware || {}, live = m.live || {}, last = S.recs[S.recs.length - 1], gpus = gpuList(m);
  const busyMs = live.cpu_busy_ms_per_tok || (last && last.cpu_busy_ms_per_tok);
  const noBudget = (m.engine || {}).budget === false;
  const host = {
    busy: [pctv((hw.cpu_busy_frac || 0) * 100), busyMs ? `${nf(busyMs, 1)} ms per token` : "of wall time"],
    fwd: [hw.cpu_fwd_gbs == null ? null : nf(hw.cpu_fwd_gbs, 1), noBudget ? "not metered on this model" : "in forward · DRAM ~90"],
    cpu: [hw.cpu == null ? null : pctv(hw.cpu), hw.cpu_temp != null ? `Tctl ${nf(hw.cpu_temp)} °C` : ""],
    ram: [hw.ram_used == null ? null : gb(hw.ram_used), hw.ram_available != null ? `${gb(hw.ram_available)} GB available` : ""],
    disk: [hw.disk_read_mb == null ? null : mbs(hw.disk_read_mb), ""],
  };
  const tile = (c, v, off, key = c.key, series = c.series) => ({...c, key, series, value: v[0], sub: v[1], spark: S.spark[series] || [], off});
  const noGpu = (g) => g.util == null && g.mem_used == null;
  if (gpus.length < 2) {
    const g = gpus[0] || {}, val = {...host, ...gpuVals(g)};
    return CARDS.map((c) => tile(c, val[c.key], (c.gpu && noGpu(g)) || (c.key === "fwd" && noBudget)));
  }
  const out = CARDS.filter((c) => !c.gpu).map((c) => tile(c, host[c.key], c.key === "fwd" && noBudget));
  gpus.slice(0, 2).forEach((g, i) => {
    const v = gpuVals(g);
    out.push({head: `GPU ${i}`, name: g.name, color: i ? "var(--gpu1)" : "var(--gpu)", key: `head${i}`});
    for (const c of CARDS.filter((c) => c.gpu)) out.push(tile(c, v[c.key], noGpu(g), i ? c.key + i : c.key, i ? c.series.replace(/^gpu_/, "gpu1_") : c.series));
  });
  return out;
}

// the CPU, then the GPU, or each GPU by number
export function hwNames(m) {
  const hs = m.hardware_static || {}, names = hs.gpu_names || gpuList(m).map((g) => g.name);
  return [hs.cpu_name, ...(names.length > 1 ? names.map((n, i) => `GPU ${i} ${n}`) : [hs.gpu_name])].filter(Boolean).join(" · ");
}

export function engineFacts(m) {
  const live = m.live || {}, eng = m.engine || {}, ex = eng.experts || {}, active = live.active || [];
  const showFileTier = !!(eng.lent_tail || ex.file > 0);
  const rows = [
    ...(identity(m).build ? [["Build", identity(m).build]] : []),
    ...(eng.life && eng.life !== "ready" ? [["Lifecycle", eng.life + (eng.life_error ? ` · ${eng.life_error}` : "")]] : []),
    ["Model", eng.model ? `${eng.model} · ${nf(eng.max_context)} context` : "–"],
    ["Experts on GPU", ex.gpu1 ? `${nf(ex.gpu0)} on GPU 0 · ${nf(ex.gpu1)} on GPU 1` : nf(ex.gpu0)],
    ["Expert order", (eng.expert_order || "default") + (eng.placement_fnv ? ` · placement ${eng.placement_fnv}` : "")],
    ["Experts in the CPU arena", `${nf(ex.arena)} (${gb(ex.arena_bytes)} GB)`],
    ...(showFileTier ? [["Experts read from the file", nf(ex.file)]] : []),
    ...(showFileTier ? [["Lent tail (LUMA_LEND)", eng.lent_tail ? (eng.lent_on ? "on (between prompts)" : "off (prefill has the VRAM)") : "not used"]] : []),
    ...(eng.prefill_chunk ? [["Prefill chunk", `${nf(eng.prefill_chunk)} tokens`]] : []),
    ["Slots · active · queued", `${nf(live.slots || 1)} · ${nf(active.length)} · ${nf(live.queued || 0)}`],
    ["Images", eng.images ? "on" : "off"],
    ...(eng.ablate ? [["Ablation (LUMA_ABLATE)", eng.ablate_default ? "loaded (default on)" : "loaded (default off)"]] : []),
  ];
  // a model's own facts join the same list (Qwen MTP/tier/elastic-KV/park, DeepSeek extras)
  for (const [k, v] of eng.extras || []) rows.push([k, v]);
  return rows;
}

// the GPU table (two GPUs): what each GPU's tiles do not show, its clock, the throttle reasons and the PCIe link
// against its maximum
export function gpuRows(m) {
  const gpus = gpuList(m);
  return {many: gpus.length > 1, none: !gpus.length, rows: gpus.map((g) => [
    `${g.index}: ${gpuShort(g.name)}`, g.sm_clock == null ? "–" : `${nf(g.sm_clock)} MHz`,
    g.throttle == null ? "–" : g.throttle.length ? g.throttle.join(", ") : "none",
    g.pcie_gen == null ? "–" : `Gen${g.pcie_gen} x${g.pcie_width}` + (g.pcie_max_gen ? ` / Gen${g.pcie_max_gen} x${g.pcie_max_width}` : "")])};
}

// colours of memory parts: experts keep their tier colours in every chart; the other parts get the neutral ramp
export function partColor(name) {
  const n = name.toLowerCase();
  if (n.startsWith("free")) return "var(--free)";
  if (n.includes("expert store") || n.includes("routed experts")) return "var(--gpu)";
  if (n.includes("expert arena")) return "var(--cpu)";
  if (n.includes("lent tail")) return "var(--lent)";
  if (n.includes("page cache")) return "var(--file)";
  if (n.includes("kv")) return n.includes("other") ? "oklch(0.55 0.09 49.98)" : "var(--prefill)";
  if (n.includes("parked") || n.includes("park arena")) return "oklch(0.58 0.11 49.98)";
  if (n.includes("dense")) return "oklch(0.72 0 0)";
  if (n.startsWith("ple")) return "oklch(0.80 0.05 300)";
  if (n.includes("engram")) return "oklch(0.80 0.05 300)";
  if (n.includes("indexer") || n.includes("mtp")) return "oklch(0.62 0.04 300)";
  if (n.includes("image") || n.includes("vision")) return "oklch(0.70 0.06 140)";
  if (n.startsWith("rest") || n.startsWith("other")) return "oklch(0.52 0 0)";
  return "oklch(0.60 0 0)";
}
// VRAM by part at load: GPU 0's, and GPU 1's with two GPUs (its expert store in GPU 1's tier colour)
export function memoryView(m) {
  const eng = m.engine || {}, ram = (m.memory || {}).ram_parts || null, gpus = gpuList(m);
  const sum = (p) => p.reduce((a, x) => a + (x.bytes || 0), 0);
  const vram = [eng.vram_parts || [], eng.vram_parts_gpu1 || []].map((parts, i) => (parts.length ? {
    parts: parts.map((p) => ({...p, color: i && partColor(p.name) === "var(--gpu)" ? "var(--gpu1)" : partColor(p.name)})), total: sum(parts),
    gpu: i, name: gpus.length > 1 && gpus[i] ? gpuShort(gpus[i].name) : null} : null)).filter(Boolean);
  return {vram, ram: ram ? ram.map((p) => ({...p, color: partColor(p.name)})) : null, ramTotal: ram ? sum(ram) : 0};
}

export function cacheView(m) {
  const live = m.live || {}, eng = m.engine || {}, cc = m.conversation_cache || {}, st = live.state || "idle", last = S.recs[S.recs.length - 1];
  const ctx = eng.max_context || 0, liveTok = st === "idle" ? cc.live_tokens || 0 : Math.max(cc.live_tokens || 0, (live.prompt_read || 0) + (live.generated || 0));
  const entries = cc.entries || [];
  const allMarks = entries.reduce((a, e) => a + (e.marks || 0), cc.live_marks || 0);
  return {
    enabled: !!cc.enabled, liveTok, ctx,
    ctxFrac: ctx ? liveTok / (ctx * (live.slots || 1)) : 0, ctxText: `${nf(liveTok)} / ${nf(ctx)}` + (live.slots > 1 ? ` × ${live.slots}` : ""),
    slotsFrac: cc.slots ? (cc.parked || 0) / cc.slots : 0, slotsText: cc.enabled ? `${nf(cc.parked)} / ${nf(cc.slots)}` : "off", parked: cc.parked || 0, slots: cc.slots || 0,
    bytesFrac: cc.budget_bytes ? (cc.bytes || 0) / cc.budget_bytes : 0, bytesText: cc.enabled ? `${gb(cc.bytes, 2)} / ${gb(cc.budget_bytes)} GB` : "–",
    diskEnabled: !!cc.disk_enabled,
    diskFrac: cc.disk_budget_bytes ? (cc.disk_bytes || 0) / cc.disk_budget_bytes : 0,
    diskText: cc.disk_enabled ? `${gb(cc.disk_bytes, 2)} / ${gb(cc.disk_budget_bytes)} GB (${nf(cc.disk_parked)} parked)` : "off",
    facts: [
      ["Live checkpoints", nf(cc.live_marks)],
      ["Checkpoints (all)", nf(allMarks)],
      ["Last request reused", last ? `${nf(last.cached_tokens)} of ${nf(last.prompt_tokens)} tokens` + (last.from && last.from !== "none" ? ` (${from(last.from)})` : "") : "–"],
      ["Parks · restores · evictions", `${nf(cc.parks)} · ${nf(cc.restores)} · ${nf(cc.evictions)}`],
    ],
    rows: entries.map((e, i) => [`#${i + 1}`, nf(e.tokens), nf(e.marks), `${mb(e.bytes)} MB`]),
  };
}

// the request table: [key, header, cell(r), sort value(r)]
export const COLS = [
  ["time", "Time", (r) => clock(r.time), (r) => r.time], ["slot", "Slot", (r) => String(r.slot ?? "–"), (r) => r.slot ?? -1],
  ["conv", "Conv", (r) => ({conv: r.conv || "–", color: r.conv ? convColor(r.conv) : null}), (r) => r.conv || ""],
  ["from", "From", (r) => ({src: from(r.from)}), (r) => r.from || ""],
  ["prompt", "Prompt", (r) => nf(r.prompt_tokens), (r) => r.prompt_tokens], ["cached", "Cached", (r) => nf(r.cached_tokens), (r) => r.cached_tokens],
  ["prefill", "Prefill", (r) => ms(r.prefill_ms), (r) => r.prefill_ms], ["prefill_s", "Prefill t/s", (r) => nf(r.prefill_tok_s), (r) => r.prefill_tok_s],
  ["out", "Output", (r) => nf(r.generated), (r) => r.generated], ["decode", "Decode", (r) => ms(r.decode_ms), (r) => r.decode_ms],
  // a one-token reply has no decode step: no rate
  ["decode_s", "Decode t/s", (r) => (r.generated > 1 ? nf(r.decode_tok_s, 1) : "–"), (r) => (r.generated > 1 ? r.decode_tok_s : -1)], ["cpu", "CPU ms/tok", (r) => (r.cpu_busy_ms_per_tok ? nf(r.cpu_busy_ms_per_tok, 1) : "–"), (r) => r.cpu_busy_ms_per_tok || 0],
  ["queue", "Queue", (r) => ms(r.queue_ms), (r) => r.queue_ms], ["finish", "Finish", (r) => finishText(r.finish), (r) => String(r.finish || "")],
];
export function filteredRequests() {
  const f = S.reqFilter || {};
  const q = (f.q || "").trim().toLowerCase();
  const fin = f.finish || "", src = f.from || "", slow = !!f.slow;
  const med = slow ? decodeMedians() : null;
  return S.recs.filter((r) => {
    if (q && !(String(r.id || "").toLowerCase().includes(q) || String(r.conv || "").toLowerCase().includes(q))) return false;
    if (fin && finishText(r.finish) !== fin) return false;
    if (src && (r.from || "none") !== src) return false;
    if (slow) {
      const m = med(r.prompt_tokens);
      if (!(r.generated >= 16 && r.decode_tok_s > 0 && m && r.decode_tok_s < 0.8 * m)) return false;
    }
    return true;
  });
}
export function sortedRequests(limit) {
  const col = COLS.find((c) => c[0] === S.sort.col) || COLS[0], dir = S.sort.dir;
  const all = filteredRequests().sort((a, b) => {
    const x = col[3](a), y = col[3](b);
    return (x < y ? -1 : x > y ? 1 : 0) * dir;
  });
  const lim = limit != null ? limit : S.reqLimit;
  return lim > 0 ? all.slice(0, lim) : all;
}
export function reqCount() {
  const total = S.recs.length;
  if (!total) return "";
  const matched = filteredRequests().length;
  const lim = S.reqLimit;
  const shown = lim > 0 ? Math.min(matched, lim) : matched;
  return matched === total
    ? `${nf(shown)} of ${nf(total)} kept (up to ${nf(S.kept)})`
    : `${nf(shown)} of ${nf(matched)} matching (${nf(total)} kept, up to ${nf(S.kept)})`;
}
export function totalsLine(m) {
  const t = m.totals || {};
  if (!t.requests) return "";
  const read = (t.prompt_tokens || 0) - (t.cached_tokens || 0);
  return `Since ${new Date(t.since * 1000).toLocaleString("en-GB")}: ${nf(t.requests)} requests · ${nf(read)} prompt tokens read at ${nf(t.prefill_ms ? read / (t.prefill_ms / 1000) : 0)} tok/s (${nf(t.cached_tokens)} reused) · ${nf(t.generated)} generated at ${nf(t.decode_ms ? t.generated / (t.decode_ms / 1000) : 0, 1)} tok/s`;
}
export function totalsView(m) {
  const t = m.totals || {}, dec = t.decode || {}, pre = t.prefill || [];
  const read = (t.prompt_tokens || 0) - (t.cached_tokens || 0);
  const preAll = pre.reduce((a, b) => ({requests: a.requests + (b.requests || 0), tokens: a.tokens + (b.tokens || 0), ms: a.ms + (b.ms || 0), best: Math.max(a.best, b.best || 0)}), {requests: 0, tokens: 0, ms: 0, best: 0});
  const lastPre = S.recs.length ? S.recs[S.recs.length - 1].prefill_tok_s : null;
  return {
    requests: t.requests || 0, since: t.since, generated: t.generated || 0, promptTokens: t.prompt_tokens || 0, cached: t.cached_tokens || 0, read,
    reuse: t.prompt_tokens ? (t.cached_tokens || 0) / t.prompt_tokens : null,
    decodeAvg: avg(dec), decodeBest: dec.best, decodeLast: dec.last, decodeReqs: dec.requests || 0,
    prefillAvg: avg(preAll), prefillBest: preAll.best, prefillLast: lastPre, prefillReqs: preAll.requests,
  };
}
export const BENCH_SIZES = ["Prefill, < 1K new tokens", "Prefill, 1K–8K", "Prefill, 8K–32K", "Prefill, ≥ 32K"];
export function benchRows(m) {
  const t = m.totals || {}, dec = t.decode || {}, pre = t.prefill || [];
  const row = (name, b) => ({name, cells: [nf(b.requests), nf(b.tokens), dur(b.ms), b.requests ? nf(avg(b), 1) : "–", b.requests ? nf(b.best, 1) : "–", b.requests ? nf(b.last, 1) : "–"]});
  return {since: t.since ? `since ${new Date(t.since * 1000).toLocaleString("en-GB")} (server start)` : "", rows: [row("Decode", dec), ...BENCH_SIZES.map((s, i) => row(s, pre[i] || {}))]};
}
export const BENCH_NOTE = "Averages are token-weighted (all tokens / all time); requests under 16 tokens are left out. Decode counts the tokens after the first; prefill the new (uncached) prompt tokens, by prompt size.";

// the median decode speed of finished requests of similar prompt length (bins of a quarter decade)
export function decodeMedians() {
  const bins = new Map();
  for (const r of S.recs) if (r.generated >= 16 && r.decode_tok_s > 0) { const b = Math.floor(Math.log10(Math.max(1, r.prompt_tokens)) * 4); (bins.get(b) || bins.set(b, []).get(b)).push(r.decode_tok_s); }
  const med = new Map([...bins].map(([b, v]) => { v.sort((a, c) => a - c); return [b, v[Math.floor(v.length / 2)]]; }));
  return (promptTokens) => med.get(Math.floor(Math.log10(Math.max(1, promptTokens)) * 4)) ?? null;
}

// ---- chart data
export function timelineData(m) {
  const now = m.time, t0 = now - S.range, live = m.live || {}, slots = Math.max(1, live.slots || 1);
  const bars = [], spans = [];
  for (const r of S.recs) {
    if (r.time < t0) continue;
    const pe = Math.min(r.time, r.begin + r.prefill_ms / 1000);
    bars.push({lane: r.slot || 0, rec: r, segs: [[r.start, r.begin, "var(--queue)"], [r.begin, pe, "var(--prefill)"], [pe, r.time, "var(--decode)"]], label: r.from && r.from !== "none" ? from(r.from) : null, conv: r.conv,
      tip: `${clock(r.start)} – ${clock(r.time)} · slot ${r.slot} · conv ${r.conv || "–"} · from ${from(r.from)}\nprompt ${nf(r.prompt_tokens)} (cached ${nf(r.cached_tokens)}) · queue ${ms(r.queue_ms)} · prefill ${ms(r.prefill_ms)} at ${nf(r.prefill_tok_s)} tok/s\n${nf(r.generated)} generated in ${ms(r.decode_ms)} at ${nf(r.decode_tok_s, 1)} tok/s · ${finishText(r.finish)}`});
    spans.push([r.start, r.time]);
  }
  for (const a of live.active || []) {
    if (!a.begin) continue;
    const pe = a.decode_s != null ? Math.max(a.begin, now - a.decode_s) : now;
    bars.push({lane: a.slot || 0, live: true, segs: [[a.begin, pe, "var(--prefill)"], [pe, now, "var(--decode)"]], label: a.from && a.from !== "none" ? from(a.from) : null, conv: a.conv, tip: `in progress since ${clock(a.begin)} · slot ${a.slot} · ${a.state} · from ${from(a.from)}`});
    spans.push([a.begin, now]);
  }
  spans.sort((a, b) => a[0] - b[0]);
  let busy = 0, end = t0;
  for (const [a, b] of spans) { const s = Math.max(a, end, t0); if (b > s) { busy += b - s; end = b; } }
  return {t0, now, slots, bars, count: spans.length, busyFrac: busy / S.range,
    busyText: spans.length ? `busy ${pct(busy / S.range)} of the last ${rangeName()} · ${nf(spans.length)} request${spans.length > 1 ? "s" : ""}` : `No requests in the last ${rangeName()}`};
}

// at most ~600 points: averages of the rows in each; speed series skip idle rows (zero) instead of averaging them in.
// "No history" only when the range has no rows: a range of idle rows says so over the axis instead.
export function historyPoints(m, key = S.series, range = S.range) {
  const now = m.time, t0 = now - range;
  const [, label, scale = 1, unit = ""] = seriesList(m).find((s) => s[0] === key) || SERIES.find((s) => s[0] === key);
  const ts = S.hist.t || [], vs = S.hist[key] || [], gaps = GAPS.has(key);
  let i0 = 0;
  while (i0 < ts.length && ts[i0] < t0) i0++;
  const n = ts.length - i0, per = Math.max(1, Math.ceil(n / 600)), pts = [];
  for (let i = i0; i < ts.length; i += per) {
    let s = 0, c = 0;
    for (let j = i; j < Math.min(ts.length, i + per); j++) if (vs[j] != null && !(gaps && vs[j] === 0)) { s += vs[j]; c++; }
    pts.push([ts[Math.min(ts.length - 1, i + per - 1)], c ? (s / c) * scale : null]);
  }
  const has = pts.some((p) => p[1] != null), name = (RANGES.find((r) => r[0] === range) || [0, `${nf(range)} s`])[1];
  const rows = `${label}: ${nf(n)} row${n === 1 ? "" : "s"} of 10 s in this range`, kept = " (kept 24 h by the server, also while this page is closed).";
  return {key, label, unit, t0, t1: now, pts, n, gaps, step: 10 * per, color: seriesColor(key), empty: !has,
    emptyText: !n ? "No history in this range yet" : has ? null : gaps ? `No ${label.toLowerCase()} in the last ${name} · 0 ${unit}` : `No ${label} readings in the last ${name}`,
    note: !n ? "No history in this range yet: the server adds a row every 10 s." : rows + (gaps ? (has ? ", idle time left out" : ", all idle") : "") + kept};
}

export function scatterData(mode = S.scMode) {
  const dec = mode === "decode";
  const pts = S.recs.filter((r) => (dec ? r.generated >= 16 && r.decode_tok_s > 0 : r.prompt_tokens - r.cached_tokens >= 16 && r.prefill_tok_s > 0))
    .map((r) => ({x: dec ? r.prompt_tokens : r.prompt_tokens - r.cached_tokens, y: dec ? r.decode_tok_s : r.prefill_tok_s, r}));
  const title = dec ? "Decode speed vs prompt length" : "Prefill speed vs new tokens";
  if (!pts.length) return {title, pts, empty: true, note: "No finished requests with at least 16 tokens yet."};
  const lx = pts.map((p) => Math.log10(Math.max(1, p.x)));
  const x0 = Math.floor(Math.min(...lx) * 2) / 2, x1 = Math.max(x0 + 0.5, Math.ceil(Math.max(...lx) * 2) / 2), hi = Math.max(...pts.map((p) => p.y)) * 1.1;
  const bins = new Map();
  pts.forEach((p, i) => { const b = Math.floor(lx[i] * 4); (bins.get(b) || bins.set(b, []).get(b)).push(p.y); });
  const med = new Map([...bins].map(([b, v]) => { v.sort((a, c) => a - c); return [b, v[Math.floor(v.length / 2)]]; }));
  let slow = 0;
  pts.forEach((p, i) => { const md = med.get(Math.floor(lx[i] * 4)); p.low = !!(md && p.y < 0.8 * md); if (p.low) slow++; p.tip = `${clock(p.r.time)} · ${nf(p.x)} tokens · ${nf(p.y, 1)} tok/s · from ${from(p.r.from)}`; });
  return {title, dec, pts, x0, x1, hi, med: [...med].sort((a, b) => a[0] - b[0]), slow, empty: false,
    note: `${nf(pts.length)} requests · dashed: the median speed of requests of similar length (bins of ×1.78) · amber: under 0.8× that median (${nf(slow)}) · x: ${dec ? "prompt tokens" : "new prompt tokens"}, log scale`};
}

// where experts live, fastest first; and where decode picks were served from
export const TIERS = [["GPU 0", "var(--gpu)"], ["GPU 1", "var(--gpu1)"], ["lent tail (GPU 0)", "var(--lent)"], ["CPU arena (RAM)", "var(--cpu)"], ["file (page cache / disk)", "var(--file)"]];
export const SERVED = [["GPU-resident", "var(--gpu)"], ["lent tail", "var(--lent)"], ["CPU from RAM", "var(--cpu)"], ["CPU from the file", "var(--file)"]];
// with experts on GPU 1 too, the GPU-resident picks are both GPUs'
const SERVED_DUAL = [["GPU-resident (GPU 0 + 1)", "var(--gpu)"], ...SERVED.slice(1)];
export function expertsView() {
  const e = S.ex || {}, L = e.layers || 0, E = e.experts || 0;
  if (!L || !E) return {L: 0, E: 0};
  const codes = Uint8Array.from(atob(e.codes || ""), (c) => c.charCodeAt(0));
  const count = [0, 0, 0, 0, 0];
  for (let i = 0; i < L * E; i++) count[codes[i] ?? 4]++;
  const served = e.served || [];
  let vr = 0, all = 0;
  for (const s of served) { const tot = s.reduce((a, b) => a + b, 0); all += tot; vr += s[0] + s[1]; }
  return {L, E, codes, count, lentOn: !!e.lent_on, served, servedLegend: count[1] ? SERVED_DUAL : SERVED,
    legend: TIERS.map(([n, c], i) => (count[i] ? {name: n, color: c, count: count[i], text: `${n}: ${nf(count[i])}` + (i === 2 && !e.lent_on ? " (switched off now)" : "")} : null)).filter(Boolean),
    vramText: all ? `served from VRAM since start: ${pct(vr / all, 1)} of ${nf(all)} picks` : "no decode picks yet", vramFrac: all ? vr / all : null, picks: all};
}

export const ROLE_COLOR = {"expert pool": "var(--cpu)", "expert worker": "var(--cpu-2)", main: "oklch(0.88 0 0)", aux: "oklch(0.55 0 0)", sampler: "var(--decode)", "prefill staging": "var(--prefill)", other: "transparent"};
