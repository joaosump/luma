// Luma dashboard: the blocks app.js places (budget, timeline, history, scatter, hardware, cores, engine, experts,
// memory, cache, requests, benchmarks, health). Each returns {el, update(m, o)}; a block that is not displayed
// defers its charts until it is.
import * as C from "./core.js";
import * as W from "./widgets.js";
const {S, mk, svg, nf, setText, setStyle, setData, changed, icon} = C;

const shown = (el) => el.offsetParent !== null || el.getClientRects().length > 0;
let resized = 0;
addEventListener("resize", () => { resized = Date.now(); });

export function card(title, {desc, cls = "", actions = [], id} = {}) {
  const el = mk("section", "card block " + cls);
  if (id) el.id = id;
  const head = mk("header", "card-head");
  const t = mk("div", "titles");
  const h = mk("h3", "card-title", title);
  t.append(h);
  const d = mk("p", "card-desc", desc || "");
  t.append(d);
  const a = mk("div", "actions");
  a.append(...actions);
  head.append(t, a);
  const body = mk("div", "card-body");
  el.append(head, body);
  return {el, head, title: h, desc: d, actions: a, body};
}
export function toggle(items, cur, onPick, label) {
  const box = mk("div", "toggle"); box.setAttribute("role", "group"); box.setAttribute("aria-label", label);
  for (const [k, text] of items) {
    const b = mk("button", null, text); b.type = "button";
    b.setAttribute("aria-pressed", String(k === cur));
    b.onclick = () => { for (const x of box.children) x.setAttribute("aria-pressed", String(x === b)); onPick(k); };
    box.append(b);
  }
  return box;
}
// the range is one setting for every time chart on the page
const rangeBoxes = [];
export function rangeToggle() {
  const box = toggle(C.RANGES, S.range, (k) => { S.range = k; C.store.set("range", k); for (const b of rangeBoxes) for (const x of b.children) x.setAttribute("aria-pressed", String(x.textContent === C.rangeName())); S.dirty.recs = S.dirty.hist = true; C.rerender(); }, "Time range");
  rangeBoxes.push(box);
  return box;
}

// a chart that redraws on its own triggers, at its current width, only while displayed
function chartGate(el, every, isDirty) {
  let at = 0, pending = true, w = 0;
  return (o = {}) => {
    const due = o.force || pending || isDirty() || Date.now() - at > every || resized > at || el.clientWidth !== w;
    if (!due) return false;
    if (!shown(el)) { pending = true; return false; }
    pending = false; at = Date.now(); w = el.clientWidth;
    return true;
  };
}

// ---- KPI card, the reference's form: label, value, a badge, two lines under it
export function kpi(label) {
  const el = mk("article", "card kpi");
  const top = mk("div", "kpi-top");
  const l = mk("span", "kpi-label", label);
  const b = mk("span", "badge"); b.hidden = true;
  top.append(l, b);
  const v = mk("div", "kpi-value");
  const l1 = mk("div", "kpi-line1"), l2 = mk("div", "kpi-line2");
  el.append(top, v, l1, l2);
  return {el, update({value, unit, badge, badgeIcon, badgeLevel, badgeState, line1, line1Icon, line2, tip}) {
    if (changed(v, `${value}|${unit}`)) { v.textContent = value ?? "–"; if (unit && value != null) v.append(mk("small", null, unit)); }
    b.hidden = !badge;
    if (badge && changed(b, `${badge}|${badgeIcon}`)) { b.replaceChildren(); if (badgeIcon) b.append(icon(badgeIcon, "i xs")); b.append(badge); }
    setData(b, "level", badgeLevel || null); setData(b, "state", badgeState || null);
    if (changed(l1, `${line1}|${line1Icon}`)) { l1.replaceChildren(line1 || ""); if (line1Icon) l1.append(icon(line1Icon, "i sm")); }
    setText(l2, line2 || "");
    if (tip) el.dataset.tip = tip; else delete el.dataset.tip;
  }};
}

// ---- decode budget
export function budget() {
  const c = card("Decode budget per token", {cls: "budget"});
  c.body.innerHTML = `<div class="bd-grid"><div><div class="bd-big"><span class="v"></span><small></small></div><div class="stack bd-stack"></div><div class="legend bd-legend"></div>
    <p class="hint">The CPU expert worker's time per generated token over the last ~2 s of steady decode: its idle / prep / forward counters, and the rest of its busy time (the next layer's lookahead prefetch, the hand-off). Idle is the wait for the GPU's next layer, so it approximates the GPU-only part of a step.</p></div>
    <div><div class="bd-read"><span class="muted">CPU expert read</span><div class="progress cpu bd-gauge" data-tip="the mark: ~90 GB/s, the DRAM's read rate"><i></i><b class="mark"></b></div><span class="bd-gbs"></span></div><dl class="facts bd-facts"></dl></div></div>`;
  const q = (s) => c.body.querySelector(s);
  return {el: c.el, update(m) {
    const b = C.budgetView(m);
    // an engine without the worker's idle / prep / forward counters (Qwen's) has no budget to show
    const none = (m.engine || {}).budget === false;
    c.el.classList.toggle("unmeasured", none);
    setText(c.desc, none ? "not measured for this model" : b.when);
    const big = q(".bd-big");
    setText(big.querySelector(".v"), b.has && !none ? `${b.total} per token` : "");
    setText(big.querySelector("small"), none ? "This model's CPU expert worker counts only its busy time, not the idle / prep / forward split a step's budget needs; the hardware readings below have its busy time."
      : b.has ? `${b.tps} tok/s` : "Shown after a few seconds of decode while this page is open.");
    W.stack(q(".bd-stack"), q(".bd-legend"), b.parts, (v) => (v == null ? "–" : `${nf(v, 1)} ms`));
    setStyle(q(".bd-gauge i"), "width", `${(b.gbsFrac * 100).toFixed(1)}%`);
    setText(q(".bd-gbs"), b.gbsText);
    W.facts(q(".bd-facts"), b.facts);
  }};
}

// ---- timeline of requests
export function timeline({title = "Timeline", onPick, selected} = {}) {
  const c = card(title, {cls: "tl", actions: [rangeToggle()]});
  const s = svg("svg", {class: "chart", role: "img", "aria-label": "requests over time"});
  const lg = mk("div", "legend");
  lg.innerHTML = `<span><i style="background:var(--queue)"></i>queued</span><span><i style="background:var(--prefill)"></i>prefill</span><span><i style="background:var(--decode)"></i>decode</span><span><b>underline: conversation · label: where the prompt resumed · click a bar to inspect</b></span>`;
  c.body.append(s, lg);
  let lastSel = null;
  const due = chartGate(s, 5000, () => S.dirty.recs || ((S.m && S.m.live && S.m.live.active) || []).length > 0 || (selected ? selected() : null) !== lastSel);
  return {el: c.el, update(m, o) {
    if (!due(o)) return;
    lastSel = selected ? selected() : null;
    const d = C.timelineData(m);
    W.timeline(s, d, {onPick, selected: lastSel});
    setText(c.desc, d.count ? d.busyText : "");
  }};
}

// ---- history: one series of the 10-s rows, over the page's range
export function history({height = 230, title = "History", series = true} = {}) {
  const sel = mk("select", "select"); sel.setAttribute("aria-label", "Series");
  // the series this server has (GPU 1's with two GPUs), grouped; rebuilt when that list changes
  const fill = (list) => {
    if (!changed(sel, list.map((s) => s[0] + s[1]).join("|"))) return;
    const groups = {};
    sel.replaceChildren();
    for (const [k, label, , unit, g] of list) { const og = (groups[g] ||= sel.appendChild(Object.assign(document.createElement("optgroup"), {label: g}))); og.append(new Option(`${label} (${unit})`, k, false, k === S.series)); }
  };
  fill(C.seriesList({}));
  const c = card(title, {cls: "hist", actions: series ? [sel] : []});
  const ro = mk("div", "readout"), s = svg("svg", {class: "chart", role: "img"});
  c.body.append(ro, s);
  let force = false, lastSeries = S.series;
  sel.onchange = () => { S.series = sel.value; C.store.set("series", sel.value); force = true; C.rerender(); };
  const due = chartGate(s, 10000, () => S.dirty.hist || force || S.series !== lastSeries);
  return {el: c.el, update(m, o) {
    const list = C.seriesList(m);
    fill(list);
    // a GPU 1 series kept from a two-GPU server, on one GPU now
    if (!list.some((x) => x[0] === S.series)) S.series = "tok_s";
    if (sel.value !== S.series) sel.value = S.series;
    if (!due(o)) return;
    force = false; lastSeries = S.series;
    const h = C.historyPoints(m);
    W.areaChart(s, {series: [{pts: h.pts, color: h.color}], t0: h.t0, t1: h.t1, height, yAxis: true, vgrid: true, bars: h.gaps, step: h.step, empty: h.emptyText,
      label: `${h.label} over the last ${C.rangeName()}`, onHover: (t, hits) => setText(ro, t == null ? "" : W.hoverText(t, h.label, hits[0][1], h.unit))});
    setText(c.desc, h.note);
  }};
}

// ---- speed of finished requests by prompt length
export function scatter({height = 250, onPick, selected} = {}) {
  const c = card("", {cls: "sc", actions: [toggle([["decode", "Decode"], ["prefill", "Prefill"]], S.scMode, (k) => { S.scMode = k; C.store.set("scMode", k); force = true; C.rerender(); }, "Measure")]});
  const s = svg("svg", {class: "chart", role: "img", "aria-label": "speed of finished requests by prompt length"});
  c.body.append(s);
  let force = false, lastSel = null;
  const due = chartGate(s, 60000, () => S.dirty.recs || force || (selected ? selected() : null) !== lastSel);
  return {el: c.el, update(m, o = {}) {
    if (!due(o)) return;
    force = false; lastSel = selected ? selected() : null;
    const d = C.scatterData();
    setText(c.title, d.title);
    W.scatter(s, d, {height, onPick, selected: lastSel});
    setText(c.desc, d.note);
  }};
}

// ---- hardware readings: value, sub-line, 60-s sparkline; two GPUs: each GPU's tiles under its name
export function metricTiles() {
  const el = mk("div", "metrics");
  let tiles = [];
  const build = (list) => {
    tiles = list.map((c) => {
      if (c.head) { const h = mk("h3", "m-head"), k = mk("i"); k.style.background = c.color; h.append(k, c.head, mk("span", "muted", c.name)); return {c, t: h}; }
      const t = mk("article", "card metric");
      const v = mk("div", "m-val"), sub = mk("div", "m-sub"), sp = svg("svg", {class: "m-spark", "aria-hidden": "true"});
      t.append(mk("div", "m-lbl", c.label), v, sub, sp);
      return {c, t, v, sub, sp};
    });
    el.replaceChildren(...tiles.map((x) => x.t));
  };
  build(C.CARDS);
  changed(el, C.CARDS.map((x) => x.key).join("|"));
  return {el, update(m) {
    const view = C.cardsView(m);
    if (changed(el, view.map((x) => x.key + (x.name || "")).join("|"))) build(view);
    view.forEach((x, i) => {
      const tile = tiles[i];
      if (x.head) return;
      if (changed(tile.v, `${x.value}|${x.unit}`)) { tile.v.textContent = x.value ?? "–"; if (x.value != null) tile.v.append(mk("small", null, x.unit)); }
      setText(tile.sub, x.sub);
      W.sparkArea(tile.sp, x.spark, C.seriesColor(x.series), x.max);
      tile.t.classList.toggle("off", !!x.off);
    });
  }};
}

export function coresCard() {
  const c = card("CPU cores", {desc: "busy % per logical CPU, outlined by role"});
  const box = mk("div", "cores"), lg = mk("div", "legend core-legend");
  c.body.append(box, lg);
  return {el: c.el, update(m) { W.cores(box, lg, m); }};
}

function copyAction(label, getText) {
  const b = mk("button", "btn outline xs"); b.type = "button";
  const set = (ic, txt) => b.replaceChildren(icon(ic, "i xs"), txt);
  set("copy", label);
  b.onclick = async () => {
    const ok = await C.copy(getText());
    set(ok ? "check" : "x", ok ? "Copied" : "Failed");
    setTimeout(() => set("copy", label), 1500);
  };
  return b;
}

export function engineCard() {
  const c = card("Engine", {desc: ""});
  const dl = mk("dl", "facts");
  const apiBar = mk("div", "api-bar");
  const baseUrl = `${location.origin}/v1`;
  let curModel = "luma";
  const apiCode = mk("code", "api-url", baseUrl);
  const btnUrl = copyAction("Copy URL", () => baseUrl);
  const btnCurl = copyAction("Copy curl", () => `curl ${baseUrl}/chat/completions -H 'Content-Type: application/json' -d '${JSON.stringify({model: curModel, messages: [{role: "user", content: "Hello"}]})}'`);
  apiBar.append(mk("span", "muted", "API"), apiCode, btnUrl, btnCurl);
  const wrap = mk("div", "table-wrap gpu-table");
  wrap.innerHTML = `<table class="table"><thead><tr><th>GPU</th><th>SM clock</th><th>Throttle</th><th>PCIe link / max</th></tr></thead><tbody></tbody></table>`;
  const empty = mk("p", "empty", "No GPU readings (NVML not available).");
  c.body.append(dl, apiBar, wrap, empty);
  return {el: c.el, update(m) {
    curModel = (m.engine || {}).model || "luma";
    W.facts(dl, C.engineFacts(m));
    const g = C.gpuRows(m);
    W.rows(wrap.querySelector("tbody"), g.rows);
    wrap.hidden = !g.many; empty.hidden = !g.none;
    setText(c.desc, C.hwNames(m));
  }};
}

export function expertsCard() {
  const c = card("Expert placement", {desc: "one cell per expert: columns are experts, rows are layers", cls: "experts"});
  c.body.innerHTML = `<div class="exmap"><canvas role="img"></canvas><div class="cur"></div></div><div class="readout ex-read"></div><div class="legend ex-legend"></div>
    <div class="sub-head"><h4>Decode picks served from, per layer (since start)</h4><span class="muted ex-vram"></span></div><svg class="chart ex-served" role="img" aria-label="decode picks per layer by where they were served from"></svg><div class="legend ex-legend2"></div>`;
  const q = (s) => c.body.querySelector(s);
  const due = chartGate(q("canvas"), 600000, () => S.dirty.ex);
  return {el: c.el, update(m, o) {
    const ev = C.expertsView();
    const show = !!ev.L;
    c.el.hidden = !show;
    const sect = c.el.closest("section.sect");
    if (sect) sect.hidden = !show;
    const navLink = document.querySelector('.pills a[href="#experts"]');
    if (navLink) navLink.hidden = !show;
    // the picks served per layer come with the worker's budget counters (the DeepSeek engine's)
    const served = (m.engine || {}).budget !== false;
    // toggleAttribute: the chart is an <svg>, which has no `hidden` property
    for (const s of [".sub-head", ".ex-served", ".ex-legend2"]) q(s).toggleAttribute("hidden", !served);
    if (!show || !due(o)) return;
    W.expertMap(q("canvas"), q(".cur"), q(".ex-read"), ev);
    W.legendList(q(".ex-legend"), ev.legend.map((t) => [t.text, t.color]));
    if (!served) return;
    W.servedBars(q(".ex-served"), ev);
    setText(q(".ex-vram"), ev.vramText);
    W.legendList(q(".ex-legend2"), ev.servedLegend);
  }};
}

export function memoryCard() {
  const c = card("Memory", {desc: "where the VRAM went at load, and the RAM now"});
  c.body.innerHTML = `<div class="mem-row"><div class="mem-h"><b>VRAM</b><span class="muted vt"></span></div><div class="stack mem-vram"></div><div class="legend mem-vram-l"></div></div>
    <div class="mem-row mem-gpu1" hidden><div class="mem-h"><b>VRAM</b><span class="muted vt1"></span></div><div class="stack mem-vram1"></div><div class="legend mem-vram1-l"></div></div>
    <div class="mem-row"><div class="mem-h"><b>RAM</b><span class="muted rt"></span></div><div class="stack mem-ram"></div><div class="legend mem-ram-l"></div></div>`;
  const q = (s) => c.body.querySelector(s);
  // each GPU's line: "GPU 0 at load", with two GPUs also its name
  const head = (g) => `GPU ${g.gpu}` + (g.name ? ` · ${g.name}` : "") + ` at load · ${C.gb(g.total, 1)} GB`;
  return {el: c.el, update(m) {
    const v = C.memoryView(m), [g0, g1] = v.vram;
    if (g0) W.stack(q(".mem-vram"), q(".mem-vram-l"), g0.parts, (b) => `${C.gb(b, 2)} GB`);
    else setText(q(".mem-vram-l"), "No breakdown (no GPU readings).");
    setText(q(".vt"), g0 ? head(g0) : "");
    q(".mem-gpu1").hidden = !g1;
    if (g1) { W.stack(q(".mem-vram1"), q(".mem-vram1-l"), g1.parts, (b) => `${C.gb(b, 2)} GB`); setText(q(".vt1"), head(g1)); }
    if (v.ram) W.stack(q(".mem-ram"), q(".mem-ram-l"), v.ram, (b) => `${C.gb(b, 1)} GB`);
    setText(q(".rt"), v.ram ? `now · ${C.gb(v.ramTotal, 1)} GB` : "");
  }};
}

export function cacheCard() {
  const c = card("Conversation cache", {desc: "the live context and the conversations parked for later turns"});
  c.body.innerHTML = `<div class="barline"><span>Context (live KV)</span><div class="progress prefill cc-ctx"><i></i></div><span class="cc-ctx-t"></span></div>
    <div class="barline"><span>Parked conversations</span><div class="progress lent cc-slots"><i></i></div><span class="cc-slots-t"></span></div>
    <div class="barline"><span>Parked RAM</span><div class="progress cpu cc-bytes"><i></i></div><span class="cc-bytes-t"></span></div>
    <div class="barline cc-disk-row" hidden><span>Parked Disk</span><div class="progress file cc-disk"><i></i></div><span class="cc-disk-t"></span></div>
    <dl class="facts cc-facts"></dl>
    <div class="table-wrap"><table class="table"><thead><tr><th>Parked (oldest first)</th><th>Tokens</th><th>Checkpoints</th><th>Size</th></tr></thead><tbody></tbody></table></div><p class="empty cc-empty">Nothing parked.</p>`;
  const q = (s) => c.body.querySelector(s);
  return {el: c.el, update(m) {
    const v = C.cacheView(m);
    C.setBar(q(".cc-ctx"), v.ctxFrac); setText(q(".cc-ctx-t"), v.ctxText);
    C.setBar(q(".cc-slots"), v.slotsFrac); setText(q(".cc-slots-t"), v.slotsText);
    C.setBar(q(".cc-bytes"), v.bytesFrac); setText(q(".cc-bytes-t"), v.bytesText);
    q(".cc-disk-row").hidden = !v.diskEnabled;
    if (v.diskEnabled) { C.setBar(q(".cc-disk"), v.diskFrac); setText(q(".cc-disk-t"), v.diskText); }
    W.facts(q(".cc-facts"), v.facts);
    W.rows(q("tbody"), v.rows);
    q(".table-wrap").hidden = !v.rows.length; q(".cc-empty").hidden = v.rows.length > 0;
  }};
}

// ---- requests: filterable, sortable, expandable detail panel, CSV/JSON export
function downloadBlob(name, mime, text) {
  const url = URL.createObjectURL(new Blob([text], {type: mime}));
  const a = mk("a"); a.href = url; a.download = name; a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
function csvCell(v) {
  const s = String(v ?? "");
  return /[",\n\r]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
}
function buildDetailRow(r, onFilterConv) {
  const tr = mk("tr", "detail-row");
  const td = mk("td"); td.colSpan = C.COLS.length;
  const box = mk("div", "detail-box");
  const top = mk("div", "detail-head");
  const idSpan = mk("span", "detail-id", `ID: ${r.id || "–"}`);
  const copyId = copyAction("Copy ID", () => r.id || "");
  top.append(idSpan, copyId);
  if (r.conv) {
    const convBtn = mk("button", "btn outline xs", `Filter conv ${r.conv}`); convBtn.type = "button";
    convBtn.onclick = (e) => { e.stopPropagation(); onFilterConv(r.conv); };
    top.append(convBtn);
  }
  const closeBtn = mk("button", "btn ghost xs", "Close"); closeBtn.type = "button";
  closeBtn.style.marginLeft = "auto";
  closeBtn.onclick = (e) => { e.stopPropagation(); S.selectedSeq = null; C.rerender(); };
  top.append(closeBtn);

  const totalMs = Math.max(1, (r.queue_ms || 0) + (r.prefill_ms || 0) + (r.decode_ms || 0));
  const bar = mk("div", "stack detail-bar");
  for (const [name, val, col] of [["Queue", r.queue_ms || 0, "var(--queue)"], ["Prefill", r.prefill_ms || 0, "var(--prefill)"], ["Decode", r.decode_ms || 0, "var(--decode)"]]) {
    const seg = mk("div"); seg.style.background = col; seg.style.width = `${((val / totalMs) * 100).toFixed(2)}%`;
    seg.dataset.tip = `${name}: ${C.ms(val)} (${C.pct(val / totalMs, 1)})`;
    bar.append(seg);
  }
  const cacheHit = r.prompt_tokens ? C.pct((r.cached_tokens || 0) / r.prompt_tokens, 1) : "–";
  const newTok = Math.max(0, (r.prompt_tokens || 0) - (r.cached_tokens || 0));
  const grid = mk("dl", "facts detail-facts");
  W.facts(grid, [
    ["Timing", `queue ${C.ms(r.queue_ms)} · TTFT ${C.ms(r.ttft_ms)} · prefill ${C.ms(r.prefill_ms)} · decode ${C.ms(r.decode_ms)} · total ${C.ms(totalMs)}`],
    ["Prompt", `${nf(r.prompt_tokens)} total · ${nf(r.cached_tokens)} cached (${cacheHit}) · ${nf(newTok)} new · from ${C.from(r.from)}`],
    ["Generation", `${nf(r.generated)} tokens · prefill ${nf(r.prefill_tok_s)} tok/s · decode ${r.generated > 1 ? nf(r.decode_tok_s, 1) + " tok/s" : "–"} · CPU ${r.cpu_busy_ms_per_tok ? nf(r.cpu_busy_ms_per_tok, 1) + " ms/tok" : "–"}`],
    ["Metadata", `slot ${r.slot ?? 0} · conv ${r.conv || "–"} · finish ${C.finishText(r.finish)} · ended ${C.clock(r.time)}`],
  ]);
  box.append(top, bar, grid);
  td.append(box); tr.append(td);
  return tr;
}

export function requestsCard({title = "Recent requests", limitRows, onPick} = {}) {
  const limitToggle = limitRows ? null : toggle([[20, "20"], [100, "100"], [0, "All"]], S.reqLimit, (k) => { S.reqLimit = k; force = true; C.rerender(); }, "Rows shown");
  const expCsv = mk("button", "btn outline sm", "CSV"); expCsv.type = "button"; expCsv.dataset.tip = "Export filtered requests as CSV";
  const expJson = mk("button", "btn outline sm", "JSON"); expJson.type = "button"; expJson.dataset.tip = "Export filtered requests as JSON";
  const c = card(title, {actions: [limitToggle, expCsv, expJson].filter(Boolean), cls: "reqs"});

  // filter bar (DOM-built)
  const fbar = mk("div", "req-filters");
  const fSearch = mk("input", "req-search"); fSearch.type = "search"; fSearch.placeholder = "Search id or conv…"; fSearch.setAttribute("aria-label", "Filter by request id or conversation tag");
  const fFinish = mk("select", "select"); fFinish.setAttribute("aria-label", "Filter by finish reason");
  for (const [v, l] of [["", "All finishes"], ["stop", "stop"], ["length", "length"], ["tool calls", "tool calls"], ["error", "error"], ["cancelled", "cancelled"]]) fFinish.append(new Option(l, v));
  const fFrom = mk("select", "select"); fFrom.setAttribute("aria-label", "Filter by cache source");
  for (const [v, l] of [["", "All sources"], ["none", "new"], ["live", "live cache"], ["checkpoint", "checkpoint"], ["parked", "parked"], ["mid", "mid-prompt snapshot"]]) fFrom.append(new Option(l, v));
  const fSlow = mk("button", "btn outline sm", "Slow (<0.8×)"); fSlow.type = "button"; fSlow.setAttribute("aria-pressed", "false");
  const fClear = mk("button", "btn ghost sm", "Clear"); fClear.type = "button"; fClear.hidden = true;
  fbar.append(fSearch, fFinish, fFrom, fSlow, fClear);

  const tableWrap = mk("div", "table-wrap scroll");
  const tbl = mk("table", "table"), thead = mk("thead"), head = mk("tr"), tbody = mk("tbody");
  thead.append(head); tbl.append(thead, tbody); tableWrap.append(tbl);
  const emptyEl = mk("p", "empty", "No requests yet. They appear here as each one finishes.");
  const totalsEl = mk("p", "totals muted");
  c.body.append(fbar, tableWrap, emptyEl, totalsEl);

  let force = true, lastSel = null;
  const syncClear = () => {
    const f = S.reqFilter;
    fClear.hidden = !(f.q || f.finish || f.from || f.slow);
  };
  const triggerFilter = () => { syncClear(); force = true; C.rerender(); };
  fSearch.oninput = () => { S.reqFilter.q = fSearch.value; triggerFilter(); };
  fFinish.onchange = () => { S.reqFilter.finish = fFinish.value; triggerFilter(); };
  fFrom.onchange = () => { S.reqFilter.from = fFrom.value; triggerFilter(); };
  fSlow.onclick = () => { S.reqFilter.slow = !S.reqFilter.slow; fSlow.setAttribute("aria-pressed", String(S.reqFilter.slow)); triggerFilter(); };
  fClear.onclick = () => {
    S.reqFilter = {q: "", finish: "", from: "", slow: false};
    fSearch.value = ""; fFinish.value = ""; fFrom.value = ""; fSlow.setAttribute("aria-pressed", "false");
    triggerFilter();
  };
  const filterByConv = (conv) => {
    S.reqFilter.q = conv; fSearch.value = conv; triggerFilter();
  };

  expCsv.onclick = () => {
    const list = C.sortedRequests(0);
    const cols = ["seq", "id", "time", "slot", "conv", "from", "prompt_tokens", "cached_tokens", "prefill_ms", "prefill_tok_s", "generated", "decode_ms", "decode_tok_s", "cpu_busy_ms_per_tok", "queue_ms", "ttft_ms", "finish"];
    const lines = [cols.join(","), ...list.map((r) => cols.map((k) => csvCell(r[k])).join(","))];
    downloadBlob(`luma-requests-${new Date().toISOString().slice(0, 19).replace(/[:T]/g, "-")}.csv`, "text/csv;charset=utf-8", lines.join("\n"));
  };
  expJson.onclick = () => {
    const list = C.sortedRequests(0);
    downloadBlob(`luma-requests-${new Date().toISOString().slice(0, 19).replace(/[:T]/g, "-")}.json`, "application/json;charset=utf-8", JSON.stringify(list, null, 2));
  };

  head.replaceChildren(...C.COLS.map(([k, label]) => {
    const th = mk("th"), b = mk("button", null, label); b.type = "button"; th.dataset.col = k;
    b.onclick = () => { S.sort = {col: k, dir: S.sort.col === k ? -S.sort.dir : -1}; force = true; C.rerender(); };
    th.append(b); return th;
  }));

  function renderRows(list) {
    const sig = JSON.stringify({seqs: list.map((r) => r.seq), sel: S.selectedSeq});
    if (!changed(tbody, sig)) return;
    const frag = document.createDocumentFragment();
    for (const r of list) {
      const tr = mk("tr");
      tr.dataset.seq = String(r.seq);
      tr.style.cursor = "pointer";
      const isSel = S.selectedSeq != null && r.seq === S.selectedSeq;
      if (isSel) tr.classList.add("selected");
      tr.append(...C.COLS.map((col) => {
        const cval = col[2](r), td = mk("td");
        if (cval && typeof cval === "object") {
          if (cval.conv != null) { const s = mk("span", "tag"), i = mk("i"); i.style.background = cval.color || "var(--accent)"; s.append(i, cval.conv); td.append(s); }
          else if (cval.src != null) td.append(mk("span", "pill-src", cval.src));
          else { td.textContent = cval.t; if (cval.cls) td.className = cval.cls; }
        } else td.textContent = cval;
        return td;
      }));
      tr.onclick = () => {
        const next = S.selectedSeq === r.seq ? null : r.seq;
        if (onPick) onPick(next ? r : null, {fromTable: true});
        else { S.selectedSeq = next; force = true; C.rerender(); }
      };
      frag.append(tr);
      if (isSel) frag.append(buildDetailRow(r, filterByConv));
    }
    tbody.replaceChildren(frag);
  }

  return {
    el: c.el,
    focusSelected() {
      if (S.selectedSeq == null) return;
      const row = tbody.querySelector(`tr[data-seq="${S.selectedSeq}"]`);
      if (row) row.scrollIntoView({behavior: "smooth", block: "center"});
    },
    ensureVisible(seq) {
      if (seq == null) return;
      const visible = C.sortedRequests(limitRows).some((r) => r.seq === seq);
      if (visible) return;
      // if filtered out, clear filters; if cut off by limit, expand limit to All
      if (!C.filteredRequests().some((r) => r.seq === seq)) {
        S.reqFilter = {q: "", finish: "", from: "", slow: false};
        fSearch.value = ""; fFinish.value = ""; fFrom.value = ""; fSlow.setAttribute("aria-pressed", "false");
        syncClear();
      }
      if (!limitRows && S.reqLimit > 0 && !C.sortedRequests().some((r) => r.seq === seq)) {
        S.reqLimit = 0;
        if (limitToggle) [...limitToggle.children].forEach((b) => b.setAttribute("aria-pressed", String(b.textContent === "All")));
      }
      force = true;
    },
    update(m) {
      if (S.dirty.recs || force || S.selectedSeq !== lastSel) {
        force = false; lastSel = S.selectedSeq;
        const list = C.sortedRequests(limitRows);
        renderRows(list);
        for (const th of head.children) th.setAttribute("aria-sort", th.dataset.col === S.sort.col ? (S.sort.dir > 0 ? "ascending" : "descending") : "none");
        const hasAny = S.recs.length > 0;
        emptyEl.hidden = list.length > 0;
        setText(emptyEl, hasAny ? "No requests match the current filters." : "No requests yet. They appear here as each one finishes.");
        tableWrap.hidden = list.length === 0;
        fbar.hidden = !hasAny;
        expCsv.disabled = expJson.disabled = list.length === 0;
      }
      setText(c.desc, C.reqCount());
      setText(totalsEl, C.totalsLine(m));
    },
  };
}

export function benchCard() {
  const c = card("Session benchmarks", {cls: "bench"});
  c.body.innerHTML = `<div class="table-wrap"><table class="table"><thead><tr><th>Measure</th><th>Requests</th><th>Tokens</th><th>Time</th><th>Average tok/s</th><th>Best tok/s</th><th>Last tok/s</th></tr></thead><tbody></tbody></table></div><p class="totals muted"></p>`;
  setText(c.body.querySelector(".totals"), C.BENCH_NOTE);
  const tb = c.body.querySelector("tbody");
  return {el: c.el, update(m) {
    const b = C.benchRows(m);
    W.rows(tb, b.rows.map((r) => [{t: r.name, cls: "kind"}, ...r.cells.map((x, i) => (i === 3 ? {t: x, cls: "avg"} : i === 4 ? {t: x, cls: "best"} : x))]));
    [...tb.children].forEach((tr, i) => tr.classList.toggle("sep", i === 1));
    setText(c.desc, b.since);
  }};
}

// ---- health: problems first with their thresholds, then every check that is fine, then the log of changes
export function healthCard({title = "Health", onJump} = {}) {
  const sum = mk("span", "badge");
  const c = card(title, {actions: [sum], cls: "health"});
  c.body.innerHTML = `<div class="probs"></div><div class="okgrid"></div><details class="changes"><summary><svg class="i sm" aria-hidden="true"><use href="/assets/icons.svg#chevron-right"></use></svg><span class="t"></span></summary><ol></ol></details>`;
  const q = (s) => c.body.querySelector(s);
  return {el: c.el, update(m) {
    const h = C.healthView(m);
    if (changed(sum, h.sum + h.level)) { sum.replaceChildren(); if (h.level === "warn" || h.level === "crit") sum.append(W.lvShape(h.level)); else if (h.level === "ok") sum.append(icon("circle-check", "i xs")); sum.append(h.sum); }
    setData(sum, "level", h.level === "ok" ? null : h.level);
    setText(c.desc, h.probs.length ? `${h.okN} of ${h.n} checks ok` : "every check within its thresholds");
    W.problems(q(".probs"), h, onJump); q(".probs").hidden = !h.probs.length;
    W.oks(q(".okgrid"), h, false, onJump);
    W.changes(q("summary"), q("ol"), h);
  }};
}
