// Luma dashboard: one page, the request in progress first, on its own last 60 s; health beside it, the session's
// numbers and the decode budget under them, then Performance, Hardware, Experts, Memory and Requests.
import * as C from "./core.js";
import * as W from "./widgets.js";
import * as B from "./blocks.js";
const {$, S, nf, T, setData, setText, changed, mk, pct} = C;

W.bindTips();

// ---- cross-widget interactions: health drilldown & bidirectional request selection
let reqsBlock = null;
function jumpHealth(_kind, series) {
  if (!series) return;
  S.series = series;
  C.store.set("series", series);
  S.dirty.hist = true;
  C.rerender();
  const perf = $("performance");
  if (perf) perf.scrollIntoView({behavior: "smooth", block: "start"});
}
function pickRequest(rec, opts = {}) {
  S.selectedSeq = rec ? rec.seq : null;
  if (S.selectedSeq != null && !opts.fromTable && reqsBlock) reqsBlock.ensureVisible(S.selectedSeq);
  C.rerender();
  if (S.selectedSeq != null && !opts.fromTable && reqsBlock) reqsBlock.focusSelected();
}
const getSelected = () => S.selectedSeq;

// ---- blocks in their slots
const health = B.healthCard({onJump: jumpHealth}); $("slot-health").replaceWith(health.el); health.el.classList.add("health");
const budget = B.budget(); $("slot-budget").replaceWith(budget.el); budget.el.classList.add("budget");
const blocks = [health, budget];
const slotSpecs = [
  ["slot-tl", () => B.timeline({onPick: pickRequest, selected: getSelected})],
  ["slot-hist", B.history],
  ["slot-sc", () => B.scatter({onPick: pickRequest, selected: getSelected})],
  ["slot-metrics", B.metricTiles],
  ["slot-cores", B.coresCard],
  ["slot-engine", B.engineCard],
  ["slot-experts", B.expertsCard],
  ["slot-mem", B.memoryCard],
  ["slot-cache", B.cacheCard],
  ["slot-reqs", () => { reqsBlock = B.requestsCard({onPick: pickRequest}); return reqsBlock; }],
  ["slot-bench", B.benchCard],
];
for (const [id, make] of slotSpecs) {
  const b = make(); $(id).replaceWith(b.el); blocks.push(b);
}

// ---- top bar polling controls
const pauseBtn = $("pause"), retryBtn = $("retry");
if (pauseBtn) {
  pauseBtn.onclick = () => {
    C.setPaused(!S.paused);
    pauseBtn.setAttribute("aria-pressed", String(S.paused));
    setText(pauseBtn, S.paused ? "Resume" : "Pause");
    if (S.paused) T("conn", "Paused");
    else if (!S.stale) T("conn", "Live");
  };
}
if (retryBtn) {
  retryBtn.onclick = () => {
    T("conn", "Retrying…");
    C.retryNow();
  };
}

// ---- the session's numbers, in the reference's KPI form
const K = {dec: B.kpi("Decode, this session"), pre: B.kpi("Prefill, this session"), reuse: B.kpi("Prompt tokens from cache"), reqs: B.kpi("Requests")};
$("kpis").append(...Object.values(K).map((k) => k.el));
function renderKpis(m) {
  const t = C.totalsView(m), cc = m.conversation_cache || {}, tl = C.timelineData(m);
  const trend = (last, avg) => (last == null || avg == null ? null : last >= avg ? "trending-up" : "trending-down");
  K.dec.update({value: t.decodeReqs ? nf(t.decodeAvg, 1) : "–", unit: "tok/s", badge: t.decodeReqs ? `best ${nf(t.decodeBest, 1)}` : null, badgeIcon: "trending-up",
    line1: t.decodeReqs ? `last request ${nf(t.decodeLast, 1)} tok/s` : "No decode measured yet", line1Icon: trend(t.decodeLast, t.decodeAvg),
    line2: t.decodeReqs ? `token-weighted, ${nf(t.decodeReqs)} requests` : "requests of 16+ tokens count"});
  K.pre.update({value: t.prefillReqs ? nf(t.prefillAvg) : "–", unit: "tok/s", badge: t.prefillReqs ? `best ${nf(t.prefillBest)}` : null, badgeIcon: "trending-up",
    line1: t.prefillLast != null ? `last request ${nf(t.prefillLast)} tok/s` : "No prefill measured yet", line1Icon: trend(t.prefillLast, t.prefillAvg),
    line2: "new prompt tokens per second, all sizes"});
  K.reuse.update({value: t.reuse == null ? "–" : pct(t.reuse), badge: cc.enabled ? `${nf(cc.parked)} parked` : null, badgeIcon: "database",
    line1: `${nf(t.cached)} of ${nf(t.promptTokens)} tokens`, line2: cc.enabled ? `${nf(cc.restores)} restores · ${nf(cc.evictions)} evictions` : "conversation cache off"});
  K.reqs.update({value: nf(t.requests), badge: `busy ${pct(tl.busyFrac)} · ${C.rangeName()}`, badgeIcon: "activity",
    line1: `${nf(t.generated)} tokens generated`, line2: t.since ? `since ${C.hhmm(t.since)}, the server's start` : ""});
}

// ---- the live tile
function renderLive(m) {
  const v = C.liveView(m), id = C.identity(m);
  T("model", id.model + (id.quant ? ` · ${id.quant}` : ""));
  T("ctx", `${id.ctxShort} context` + (id.slots > 1 ? ` · ${id.slots} slots` : ""));
  if ($("brand").title !== (id.build || "Luma")) $("brand").title = id.build || "Luma";
  document.title = `Luma · ${v.st === "idle" ? "idle" : v.pill}`;
  setData($("st-badge"), "state", v.st); T("st-badge-t", v.badge);
  T("st-label", v.label);
  T("st-num", v.hero ?? ""); T("st-unit", v.hero == null ? "" : v.heroUnit); T("st-what", v.what);
  W.chips($("st-chips"), v.chips);
  $("st-prog").hidden = !v.progress;
  if (v.progress) W.progress($("st-bar"), v.progress.frac, v.progress.kind);
  W.ticks($("st-ticks"), v.ticks);
  W.activeSlots($("st-active"), v.activeRows);
  $("st-queue").hidden = !v.queued; T("st-queue", `${nf(v.queued)} queued`);
  setData($("pill"), "state", v.st); T("pill-t", v.pill);
  T("conn", S.paused ? "Paused" : "Live");
  if (retryBtn) retryBtn.hidden = true;
  $("pg").hidden = !(m.engine || {}).playground;
  if (S.lastState !== v.st) { S.lastState = v.st; T("announce", {idle: "Idle", prefill: "Reading a prompt", decode: "Generating", loading: "Loading model", draining: "Draining", error: "Engine failed"}[v.st] || v.st); }
  // the speed on its own last 60 s: the state's series, the request's start marked
  const ts = v.sparkT.length === v.spark.length ? v.sparkT : v.spark.map((_, i) => m.time - (v.spark.length - 1 - i));
  const color = v.sparkKey === "prefill_tok_s" ? "var(--prefill)" : "var(--decode)";
  const peak = Math.max(1e-9, ...v.spark.map((x) => x || 0));
  W.areaChart($("st-area"), {series: [{pts: ts.map((t, i) => [t, v.spark[i]]), color, top: 0.5}], t0: m.time - 60, t1: m.time, height: 120, top: 6, xAxis: false, max: peak * 1.45,
    marker: v.onset && v.onset > m.time - 60 ? {t: v.onset, label: "this request"} : null, markerRow: 32, label: `${v.sparkKey === "prefill_tok_s" ? "prefill" : "decode"} speed over the last 60 s`});
  T("st-cap", `${v.sparkKey === "prefill_tok_s" ? "prefill" : "decode"} tok/s · last 60 s`);
}

function onStale() {
  T("conn", C.staleText());
  if (retryBtn) retryBtn.hidden = false;
  setData($("pill"), "state", "error"); T("pill-t", "Server not reachable");
  setData($("st-badge"), "state", "error"); T("st-badge-t", "Offline");
  T("st-label", "The server is not answering; these readings are from before it stopped.");
  if (S.lastState !== "offline") { S.lastState = "offline"; T("announce", "Server not reachable"); }
}

// ---- the section in view, marked in the pills
const links = [...document.querySelectorAll(".pills a")];
function markSection() {
  const end = innerHeight + scrollY >= document.documentElement.scrollHeight - 4;
  let cur = links[0];
  // the section in view: the last whose heading has reached the upper third of the window
  for (const a of links) { const s = $(a.hash.slice(1)); if (s && !s.hidden && s.getBoundingClientRect().top <= Math.max(140, innerHeight / 3)) cur = a; }
  if (end) cur = links[links.length - 1];
  for (const a of links) a.setAttribute("aria-current", String(a === cur));
}
let queued = false;
addEventListener("scroll", () => { if (!queued) { queued = true; requestAnimationFrame(() => { queued = false; markSection(); }); } }, {passive: true});
markSection();

C.onUpdate((m) => {
  renderLive(m);
  renderKpis(m);
  T("hw-names", C.hwNames(m));
  for (const b of blocks) b.update(m);
});
C.onStale(onStale);
C.start();
