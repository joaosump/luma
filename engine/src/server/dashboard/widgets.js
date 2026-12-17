// Luma dashboard: renderers the page's blocks share (charts, tables, health lists, stacks). Each writes only when
// its input changed; charts are drawn at their element's pixel width and redrawn on resize.
import {S, mk, svg, changed, setText, setStyle, setData, nf, clock, hhmm, convColor, icon, LVW, ROLE_COLOR, TIERS, HEALTH_SERIES, pct, pctv} from "./core.js";

// ---- tooltips: any element (HTML or SVG) with data-tip shows it next to the pointer or focused element
let tip;
function showTipAt(el, px, py) {
  if (!el || !el.dataset.tip) { tip.hidden = true; return; }
  setText(tip, el.dataset.tip); tip.hidden = false;
  const w = tip.offsetWidth, h = tip.offsetHeight;
  let x = px + 14, y = py + 16;
  if (x + w > innerWidth - 8) x = px - w - 14;
  if (y + h > innerHeight - 8) y = py - h - 12;
  x = Math.max(8, x);
  y = Math.max(8, y);
  tip.style.left = `${x}px`; tip.style.top = `${y}px`;
}
export function bindTips() {
  tip = mk("div", "tip"); tip.hidden = true; tip.setAttribute("role", "tooltip"); document.body.append(tip);
  document.addEventListener("pointermove", (e) => {
    const el = e.target && e.target.closest && e.target.closest("[data-tip]");
    if (!el) { tip.hidden = true; return; }
    showTipAt(el, e.clientX, e.clientY);
  }, {passive: true});
  document.addEventListener("pointerleave", () => { tip.hidden = true; });
  addEventListener("scroll", () => { tip.hidden = true; }, {passive: true});
  document.addEventListener("focusin", (e) => {
    const el = e.target && e.target.closest && e.target.closest("[data-tip]");
    if (!el) { tip.hidden = true; return; }
    const r = el.getBoundingClientRect();
    showTipAt(el, Math.min(r.left + r.width / 2, innerWidth - 20), r.bottom);
  });
  document.addEventListener("focusout", () => { tip.hidden = true; });
}

// CSS colours (var(--x) included) resolved for canvas
const rootStyle = () => getComputedStyle(document.documentElement);
export function cssColor(v) { let s = v; for (let i = 0; i < 4 && s.startsWith("var("); i++) s = rootStyle().getPropertyValue(s.slice(4, -1).trim()).trim(); return s; }

// ---- small blocks
// [key, value] badges: "12,521 prompt"; a key ending in "from" reads first ("resumed from checkpoint")
export function chips(el, pairs) {
  if (!changed(el, JSON.stringify(pairs))) return;
  el.replaceChildren(...pairs.map(([k, v]) => {
    const c = mk("span", "badge"), b = mk("b", null, v);
    b.style.fontWeight = "600";
    if (/from$/.test(k)) c.append(k + " ", b); else c.append(b, " " + k);
    return c;
  }));
}
export function facts(dl, pairs) {
  if (!changed(dl, JSON.stringify(pairs))) return;
  dl.replaceChildren(...pairs.flatMap(([k, v]) => [mk("dt", null, k), mk("dd", null, v)]));
}
// cells: a string, {conv, color} (a conversation tag), {src} (where a prompt resumed), {t, cls}
export function rows(tbody, list, onRow) {
  if (!changed(tbody, JSON.stringify(list))) return;
  tbody.replaceChildren(...list.map((cells, ri) => {
    const tr = mk("tr");
    tr.append(...cells.map((c) => {
      const td = mk("td");
      if (c && typeof c === "object") {
        if (c.conv != null) { const s = mk("span", "tag"); const i = mk("i"); i.style.background = c.color || "var(--accent)"; s.append(i, c.conv); td.append(s); }
        else if (c.src != null) td.append(mk("span", "pill-src", c.src));
        else { td.textContent = c.t; if (c.cls) td.className = c.cls; }
      } else td.textContent = c;
      return td;
    }));
    if (onRow) onRow(tr, ri);
    return tr;
  }));
}
export function stack(bar, legend, parts, fmt) {
  const total = parts.reduce((a, p) => a + (p.bytes || 0), 0) || 1;
  if (changed(bar, parts.map((p) => p.name + p.color).join("|"))) {
    bar.replaceChildren(...parts.map((p) => { const d = mk("div"); d.style.background = p.color; return d; }));
    if (legend) legend.replaceChildren(...parts.map((p) => { const s = mk("span"); const c = mk("i"); c.style.background = p.color; s.append(c, p.name + " ", mk("b")); return s; }));
  }
  parts.forEach((p, i) => {
    const d = bar.children[i];
    setStyle(d, "width", `${((p.bytes || 0) / total * 100).toFixed(2)}%`);
    d.dataset.tip = `${p.name}: ${fmt(p.bytes)}`;
    if (legend) setText(legend.children[i].lastChild, fmt(p.bytes));
  });
}
export function progress(el, frac, kind) {
  el.className = "progress" + (kind === "prefill" ? " prefill" : "");
  setStyle(el.firstElementChild, "width", `${(Math.max(0, Math.min(1, frac || 0)) * 100).toFixed(2)}%`);
}
export function ticks(el, t) {
  if (changed(el, String(t.n))) el.replaceChildren(...Array.from({length: t.n}, () => mk("span")));
  el.hidden = !t.n;
  [...el.children].forEach((s, i) => { const c = i < t.done ? "done" : i === t.done ? "now" : ""; if (s.className !== c) s.className = c; if (i === t.done) s.style.setProperty("--p", `${(t.part * 100).toFixed(1)}%`); });
}
export function activeSlots(el, list) {
  if (changed(el, list.map((a) => a.id + a.state).join("|"))) {
    el.replaceChildren(...list.map((a) => {
      const row = mk("div", "act"), b = mk("span", "badge", a.state === "prefill" ? "Prefill" : "Decode"); b.dataset.state = a.state;
      const bar = mk("div", "progress" + (a.state === "prefill" ? " prefill" : "")); bar.append(mk("i"));
      row.append(b, mk("span", "id", `slot ${a.slot} · ${a.id.slice(-8)}`), bar, mk("span", "muted"));
      return row;
    }));
  }
  list.forEach((a, i) => { const row = el.children[i]; if (!row) return; setStyle(row.children[2].firstElementChild, "width", `${(Math.min(1, a.frac) * 100).toFixed(1)}%`); setText(row.children[3], a.text); });
}

// ---- health
export function lvShape(level) { const i = mk("i", "lv " + level); i.setAttribute("aria-hidden", "true"); return i; }
function bindHealthJump(el, kind, onJump) {
  el.tabIndex = 0;
  const series = HEALTH_SERIES[kind];
  if (onJump && series) {
    el.classList.add("jumpable");
    el.setAttribute("role", "button");
    const go = () => onJump(kind, series);
    el.onclick = go;
    el.onkeydown = (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); go(); } };
  }
}
// problems: shape, label · level, value, and the thresholds with since when
export function problems(el, hv, onJump) {
  if (changed(el, hv.probs.map((c) => c.kind + c.lv).join("|"))) {
    el.replaceChildren(...hv.probs.map((c) => {
      const e = mk("div", "prob"); e.dataset.kind = c.kind; e.dataset.level = c.lv;
      e.append(lvShape(c.lv), mk("span", "t", `${c.label} · ${LVW[c.lv]}`), mk("span", "v"), mk("span", "lim"));
      bindHealthJump(e, c.kind, onJump);
      return e;
    }));
  }
  for (const c of hv.probs) {
    const e = el.querySelector(`[data-kind="${c.kind}"]`); if (!e) continue;
    setText(e.children[2], c.value);
    setText(e.children[3], [c.limit, c.sinceText].filter(Boolean).join(" · "));
    e.dataset.tip = HEALTH_SERIES[c.kind] ? `${c.label}: ${c.limit || ""}\nClick to view in History chart` : (c.limit || "");
  }
}
// the checks that are fine: label and value, thresholds on hover
export function oks(el, hv, withShape = false, onJump) {
  if (changed(el, hv.oks.map((c) => c.kind).join("|"))) {
    el.replaceChildren(...hv.oks.map((c) => {
      const s = mk("div", "okc"); s.dataset.kind = c.kind;
      if (withShape) s.append(lvShape(c.na ? "na" : "ok"));
      s.append(mk("span", "k", c.label), mk("span", "v"));
      bindHealthJump(s, c.kind, onJump);
      return s;
    }));
  }
  for (const c of hv.oks) {
    const s = el.querySelector(`[data-kind="${c.kind}"]`); if (!s) continue;
    setText(s.querySelector(".v"), c.value);
    setData(s, "na", c.na ? "1" : null);
    s.dataset.tip = HEALTH_SERIES[c.kind] ? `${c.title}\nClick to view in History chart` : c.title;
  }
}
export function changes(summary, list, hv) {
  setText(summary.querySelector(".t") || summary, hv.evSummary);
  if (changed(list, hv.events.length + "|" + (hv.events[0] ? hv.events[0].time : 0))) {
    list.replaceChildren(...hv.events.map((ev) => { const li = mk("li"); li.append(mk("time", null, ev.clock), lvShape(ev.lv), mk("span", null, ev.text)); return li; }));
  }
}

// ---- charts
function timeTicks(g, t0, t1, w, y, h, left = 0) {
  const span = t1 - t0, steps = [10, 30, 60, 120, 300, 600, 1800, 3600, 7200, 10800, 21600];
  const step = steps.find((s) => span / s <= Math.max(3, Math.floor(w / 130))) || 21600;
  for (let t = Math.ceil(t0 / step) * step; t <= t1; t += step) {
    const x = left + ((t - t0) / span) * w;
    if (h) g.append(svg("line", {class: "grid", x1: x, x2: x, y1: 0, y2: h, "stroke-dasharray": "2 4"}));
    g.append(svg("text", {x, y, "text-anchor": "middle"}, step < 60 ? clock(t) : hhmm(t)));
  }
}
// monotone cubic through the points (Fritsch–Carlson), as recharts draws tweakcn's areas
function smooth(p) {
  const n = p.length;
  if (n < 2) return n ? `M${p[0][0]},${p[0][1]}` : "";
  const dx = [], dy = [], m = [], t = [];
  for (let i = 0; i < n - 1; i++) { dx[i] = p[i + 1][0] - p[i][0]; dy[i] = p[i + 1][1] - p[i][1]; m[i] = dx[i] ? dy[i] / dx[i] : 0; }
  t[0] = m[0]; t[n - 1] = m[n - 2];
  for (let i = 1; i < n - 1; i++) t[i] = m[i - 1] * m[i] <= 0 ? 0 : (3 * (dx[i - 1] + dx[i])) / ((2 * dx[i] + dx[i - 1]) / m[i - 1] + (dx[i] + 2 * dx[i - 1]) / m[i]);
  let d = `M${p[0][0].toFixed(1)},${p[0][1].toFixed(1)}`;
  for (let i = 0; i < n - 1; i++) {
    const h = dx[i] / 3;
    d += `C${(p[i][0] + h).toFixed(1)},${(p[i][1] + t[i] * h).toFixed(1)} ${(p[i + 1][0] - h).toFixed(1)},${(p[i + 1][1] - t[i + 1] * h).toFixed(1)} ${p[i + 1][0].toFixed(1)},${p[i + 1][1].toFixed(1)}`;
  }
  return d;
}
let gradN = 0;
function gradient(defs, color, top = 0.42, bottom = 0.02) {
  const id = `g${++gradN}`, lg = svg("linearGradient", {id, x1: 0, x2: 0, y1: 0, y2: 1});
  lg.append(svg("stop", {offset: "0%", "stop-color": color, "stop-opacity": top}), svg("stop", {offset: "100%", "stop-color": color, "stop-opacity": bottom}));
  defs.append(lg);
  return `url(#${id})`;
}
// series: [{pts: [[t, v|null]], color, label, unit, digits}]; gaps (null) break the line
export function areaChart(el, o) {
  const W = el.clientWidth || 800, H = o.height || 220, top = o.top ?? 10, bottom = o.xAxis === false ? 4 : 26, left = o.yAxis ? 54 : 0, right = o.right ?? 0;
  const iw = W - left - right, ih = H - top - bottom;
  const vals = o.series.flatMap((s) => s.pts.map((p) => p[1]).filter((v) => v != null));
  const yMax = o.max ?? Math.max(1e-9, ...vals);
  const hi = o.max ? yMax : yMax * 1.12, lo = 0;
  const x = (t) => left + ((t - o.t0) / (o.t1 - o.t0)) * iw, y = (v) => top + ih - ((v - lo) / (hi - lo)) * ih;
  const g = svg("g"), defs = svg("defs");
  g.append(defs);
  if (o.yAxis) for (const f of [0, 0.5, 1]) {
    const v = lo + (yMax - lo) * f, yy = y(v);
    g.append(svg("line", {class: "grid", x1: left, x2: W - right, y1: yy, y2: yy}));
    if (!o.empty) g.append(svg("text", {x: left - 8, y: yy + 4, "text-anchor": "end"}, nf(v, v && v < 10 ? 1 : 0)));
  } else g.append(svg("line", {class: "grid", x1: left, x2: W - right, y1: top + ih + 0.5, y2: top + ih + 0.5}));
  if (o.xAxis !== false) timeTicks(g, o.t0, o.t1, iw, H - 6, o.vgrid ? top + ih : 0, left);
  for (const s of o.series) {
    // speed series are bursts: one column per row (gaps are idle), where an area would draw dots and slivers
    if (o.bars) {
      const fill = gradient(defs, s.color, 0.95, 0.35), stepPx = o.step ? (o.step / (o.t1 - o.t0)) * iw : iw / Math.max(1, s.pts.length);
      const bw = Math.max(1.5, Math.min(16, stepPx * 0.72));
      for (const [t, v] of s.pts) {
        if (v == null || t < o.t0) continue;
        const xc = x(t - (o.step || 0) / 2), yy = y(v);
        g.append(svg("rect", {x: Math.max(left, xc - bw / 2), y: yy, width: bw, height: Math.max(1, top + ih - yy), fill, rx: Math.min(2, bw / 2)}));
      }
      continue;
    }
    const fill = gradient(defs, s.color, s.top ?? 0.42, 0.02);
    let seg = [];
    const flush = () => {
      if (seg.length > 1) {
        const d = smooth(seg);
        g.append(svg("path", {d: `${d}L${seg[seg.length - 1][0].toFixed(1)},${top + ih}L${seg[0][0].toFixed(1)},${top + ih}Z`, fill, stroke: "none"}));
        g.append(svg("path", {d, fill: "none", stroke: s.color, "stroke-width": s.width || 1.6, "stroke-linejoin": "round", "stroke-linecap": "round"}));
      } else if (seg.length === 1) g.append(svg("circle", {cx: seg[0][0], cy: seg[0][1], r: 2, fill: s.color}));
      seg = [];
    };
    for (const [t, v] of s.pts) { if (v == null || t < o.t0) { flush(); continue; } seg.push([x(t), y(v)]); }
    flush();
  }
  if (o.marker && o.marker.t > o.t0) {
    const mx = x(o.marker.t);
    g.append(svg("line", {x1: mx, x2: mx, y1: top, y2: top + ih, stroke: "var(--foreground)", "stroke-width": 1, "stroke-dasharray": "2 3", opacity: 0.55}));
    // the label sits on the line's second row (the first is the chart's caption), left of the line near the right edge
    const flip = mx > left + iw - 110;
    if (o.marker.label) g.append(svg("text", {x: flip ? mx - 5 : mx + 5, y: top + (o.markerRow ?? 11), "text-anchor": flip ? "end" : "start", style: "fill:var(--foreground);opacity:.7"}, o.marker.label));
  }
  if (o.empty) g.append(svg("text", {x: left + iw / 2, y: top + ih / 2, "text-anchor": "middle"}, o.empty));
  const cur = svg("line", {class: "cursor", x1: 0, x2: 0, y1: top, y2: top + ih, visibility: "hidden"});
  const dots = o.series.map((s) => svg("circle", {r: 3.5, cx: 0, cy: 0, fill: s.color, stroke: "var(--card)", "stroke-width": 2, visibility: "hidden"}));
  g.append(cur, ...dots);
  el.setAttribute("viewBox", `0 0 ${W} ${H}`); el.style.height = `${H}px`;
  el.replaceChildren(g);
  if (o.label) el.setAttribute("aria-label", o.label);
  const centerT = (p) => (o.bars ? p[0] - (o.step || 0) / 2 : p[0]);
  const maxDist = Math.max((o.step || 1) * 1.5, (o.t1 - o.t0) * 0.03);
  const hideHover = () => {
    cur.setAttribute("visibility", "hidden");
    dots.forEach((d) => d.setAttribute("visibility", "hidden"));
    if (o.onHover) o.onHover(null);
  };
  el.onpointermove = (ev) => {
    const r = el.getBoundingClientRect();
    const px = (ev.clientX - r.left) * (W / (r.width || W));
    const t = o.t0 + ((px - left) / iw) * (o.t1 - o.t0);
    const hits = o.series.map((s) => {
      let best = null, bestD = Infinity;
      for (const p of s.pts) {
        if (p[1] == null || p[0] < o.t0) continue;
        const d = Math.abs(centerT(p) - t);
        if (d < bestD) { best = p; bestD = d; }
      }
      return best && bestD <= maxDist ? best : null;
    });
    const b = hits.find(Boolean);
    if (!b) { hideHover(); return; }
    const cx = x(centerT(b));
    cur.setAttribute("x1", cx); cur.setAttribute("x2", cx); cur.setAttribute("visibility", "visible");
    hits.forEach((h, i) => {
      dots[i].setAttribute("visibility", h ? "visible" : "hidden");
      if (h) { dots[i].setAttribute("cx", x(centerT(h))); dots[i].setAttribute("cy", y(h[1])); }
    });
    if (o.onHover) o.onHover(b[0], hits);
  };
  el.onpointerleave = hideHover;
}
export function sparkArea(el, values, color, max) {
  const v = (values || []).map((x) => (x == null ? 0 : x));
  if (!changed(el, v.join(",") + color)) return;
  el.setAttribute("viewBox", "0 0 100 32"); el.setAttribute("preserveAspectRatio", "none");
  el.replaceChildren();
  if (v.length < 2) return;
  const topv = Math.max(max || 0, ...v, 1e-9);
  const pts = v.map((x, i) => [(i / (v.length - 1)) * 100, 30 - (x / topv) * 26]);
  const defs = svg("defs"), fill = gradient(defs, color, 0.35, 0.0), d = smooth(pts);
  el.append(defs, svg("path", {d: `${d}L100,32L0,32Z`, fill}), svg("path", {d, fill: "none", stroke: color, "stroke-width": 1.5, "vector-effect": "non-scaling-stroke", "stroke-linejoin": "round"}));
}

// requests over time: one lane per slot; queued grey, prefill orange, decode teal; underline: the conversation
export function timeline(el, d, o = {}) {
  const W = el.clientWidth || 1000, laneH = o.laneH || 26, top = 4, axis = 22, H = top + d.slots * laneH + axis;
  const x = (t) => Math.max(0, Math.min(W, ((t - d.t0) / (d.now - d.t0)) * W));
  const g = svg("g");
  timeTicks(g, d.t0, d.now, W, H - 6, top + d.slots * laneH);
  for (let s = 0; s < d.slots; s++) g.append(svg("rect", {x: 0, y: top + s * laneH + 2, width: W, height: laneH - 6, fill: "var(--muted)", opacity: 0.35, rx: 4}));
  for (const b of d.bars) {
    const y = top + Math.min(b.lane, d.slots - 1) * laneH + 4, h = laneH - 13;
    const grp = svg("g"); grp.dataset.tip = b.tip;
    for (const [a, z, color] of b.segs) if (z > d.t0 && z > a) grp.append(svg("rect", {x: x(a), y, width: Math.max(2, x(z) - x(a)), height: h, fill: color, rx: 2}));
    const a = b.segs[0][0], z = b.segs[b.segs.length - 1][1];
    const barW = Math.max(2, x(z) - x(a));
    grp.append(svg("rect", {x: x(a), y: y + h + 1.5, width: barW, height: 2.5, fill: convColor(b.conv), rx: 1}));
    if (o.selected && b.rec && b.rec.seq === o.selected) {
      grp.append(svg("rect", {x: x(a) - 1, y: y - 1, width: barW + 2, height: h + 6, fill: "none", stroke: "var(--foreground)", "stroke-width": 1.5, rx: 3}));
    }
    const contentSeg = b.segs.find((seg) => seg[2] !== "var(--queue)" && seg[1] > Math.max(seg[0], d.t0)) || b.segs[0];
    const lx = x(Math.max(contentSeg[0], d.t0)), lz = x(z), availW = lz - lx;
    if (b.label && h >= 12 && availW > b.label.length * 7 + 12) {
      const darkBg = contentSeg[2] === "var(--queue)";
      grp.append(svg("text", {x: lx + 5, y: y + h - 3.5, style: `fill:${darkBg ? "var(--foreground)" : "var(--primary-foreground)"};font-weight:600;font-size:11px;pointer-events:none`}, b.label));
    }
    if (b.rec && o.onPick) { grp.style.cursor = "pointer"; grp.addEventListener("click", () => o.onPick(b.rec)); }
    g.append(grp);
  }
  if (d.slots > 1) for (let s = 0; s < d.slots; s++) g.append(svg("text", {x: 4, y: top + s * laneH + 14}, `slot ${s}`));
  if (!d.bars.length) g.append(svg("text", {x: W / 2, y: top + laneH / 2 + 3, "text-anchor": "middle"}, d.busyText));
  el.setAttribute("viewBox", `0 0 ${W} ${H}`); el.style.height = `${H}px`;
  el.replaceChildren(g);
}

// finished requests by prompt length (log x); dashed: median per quarter decade; amber: under 0.8x that median
export function scatter(el, d, o = {}) {
  const W = el.clientWidth || 800, H = o.height || 240, pad = 24, left = 8;
  el.setAttribute("viewBox", `0 0 ${W} ${H}`); el.style.height = `${H}px`;
  if (d.empty) { el.replaceChildren(svg("text", {x: W / 2, y: H / 2, "text-anchor": "middle"}, d.note)); return; }
  const x = (v) => left + pad + ((Math.log10(Math.max(1, v)) - d.x0) / (d.x1 - d.x0)) * (W - 2 * pad - left), y = (v) => H - pad - (v / d.hi) * (H - 2 * pad);
  const g = svg("g");
  for (const f of [0.5, 1]) { const yy = y(d.hi / 1.1 * f); g.append(svg("line", {class: "grid", x1: left, x2: W, y1: yy, y2: yy, "stroke-dasharray": "2 4"}), svg("text", {x: left, y: yy - 4}, `${nf(d.hi / 1.1 * f, 0)} tok/s`)); }
  for (let e = Math.ceil(d.x0); e <= d.x1; e++) {
    const xv = x(10 ** e);
    g.append(svg("line", {class: "grid", x1: xv, x2: xv, y1: pad / 2, y2: H - pad}), svg("text", {x: xv, y: H - 6, "text-anchor": "middle"}, e >= 6 ? `${10 ** (e - 6)}M` : e >= 3 ? `${10 ** (e - 3)}K` : String(10 ** e)));
  }
  let path = "";
  d.med.forEach(([b, v], i) => { path += `${i ? "L" : "M"}${x(10 ** ((b + 0.5) / 4)).toFixed(1)},${y(v).toFixed(1)}`; });
  g.append(svg("path", {d: path, fill: "none", stroke: "var(--foreground)", opacity: 0.55, "stroke-width": 1.4, "stroke-dasharray": "4 3"}));
  for (const p of d.pts) {
    const sel = o.selected && p.r.seq === o.selected;
    const c = svg("circle", {cx: x(p.x), cy: y(p.y), r: sel ? 6 : p.low ? 4.2 : 3.4, fill: p.low ? "var(--warn)" : d.dec ? "var(--decode)" : "var(--prefill)", opacity: sel ? 1 : 0.85,
      stroke: sel ? "var(--foreground)" : "none", "stroke-width": 2});
    c.dataset.tip = p.tip;
    if (o.onPick) { c.style.cursor = "pointer"; c.addEventListener("click", () => o.onPick(p.r)); }
    g.append(c);
  }
  el.replaceChildren(g);
}

// ---- experts: the placement map (columns experts, rows layers) and decode picks served from, per layer
export function expertMap(cv, cur, readout, ev) {
  const {L, E, codes, served, lentOn, servedLegend} = ev;
  if (cv.width !== E * 3) cv.width = E * 3;
  if (cv.height !== L * 6) cv.height = L * 6;
  const ctx = cv.getContext("2d"), cols = TIERS.map((t) => cssColor(t[1]));
  ctx.clearRect(0, 0, cv.width, cv.height);
  for (let l = 0; l < L; l++) for (let xx = 0; xx < E; xx++) {
    const c = codes[l * E + xx] ?? 4;
    ctx.globalAlpha = c === 2 && !lentOn ? 0.35 : 1;
    ctx.fillStyle = cols[c] || cols[4];
    ctx.fillRect(xx * 3, l * 6, 3, 5);
  }
  ctx.globalAlpha = 1;
  cv.setAttribute("aria-label", `expert placement over ${L} layers × ${E} experts: ` + ev.legend.map((t) => t.text).join(", "));
  const idle = "Hover the map for a layer and expert.";
  if (readout && !readout.textContent) readout.textContent = idle;
  cv.onpointermove = (e) => {
    const r = cv.getBoundingClientRect(), xx = Math.floor(((e.clientX - r.left) / r.width) * E), l = Math.floor(((e.clientY - r.top) / r.height) * L);
    if (xx < 0 || xx >= E || l < 0 || l >= L) return;
    const cw = r.width / E, ch = r.height / L;
    Object.assign(cur.style, {display: "block", left: `${xx * cw - 1}px`, top: `${l * ch - 1}px`, width: `${Math.max(3, cw + 2)}px`, height: `${ch + 2}px`});
    const s = served[l] || [0, 0, 0, 0], tot = s.reduce((a, b) => a + b, 0);
    setText(readout, `Layer ${l} · expert ${xx}: ${(TIERS[codes[l * E + xx]] || TIERS[4])[0]}` + (tot ? ` · layer ${l}'s decode picks: ${servedLegend.map(([n], i) => `${n} ${pct(s[i] / tot)}`).join(", ")}` : ""));
  };
  cv.onpointerleave = () => { cur.style.display = "none"; setText(readout, idle); };
}
export function servedBars(el, ev, height = 110) {
  const served = ev.served, W = el.clientWidth || 1000, H = height, bw = W / Math.max(1, served.length), g = svg("g");
  served.forEach((s, l) => {
    const tot = s.reduce((a, b) => a + b, 0);
    let yy = H;
    s.forEach((v, i) => { const h = tot ? (v / tot) * H : 0; yy -= h; if (h > 0) g.append(svg("rect", {x: l * bw + 1, y: yy, width: Math.max(1, bw - 2), height: h, fill: ev.servedLegend[i][1]})); });
    const t = svg("rect", {x: l * bw, y: 0, width: bw, height: H, fill: "transparent"});
    t.dataset.tip = `layer ${l}: ${nf(tot)} picks\n` + ev.servedLegend.map(([n], i) => `${n} ${pct(tot ? s[i] / tot : null)}`).join(" · ");
    g.append(t);
  });
  el.setAttribute("viewBox", `0 0 ${W} ${H}`); el.style.height = `${H}px`;
  el.replaceChildren(g);
}
export function legendList(el, items) {
  if (!changed(el, JSON.stringify(items))) return;
  el.replaceChildren(...items.map(([n, c]) => { const s = mk("span"); const k = mk("i"); k.style.background = c; s.append(k, n); return s; }));
}

// ---- CPU cores: busy % per logical CPU (brighter sand when busier), outlined by role
export function cores(box, legend, m) {
  const hs = m.hardware_static || {}, roles = hs.core_roles || [], grp = hs.core_group || [], vals = (m.hardware || {}).cores || [];
  if (changed(box, `${roles.join(",")}|${grp.join(",")}`)) {
    const groups = [...new Set(grp)].sort((a, b) => a - b);
    box.replaceChildren(...groups.map((gi) => {
      const d = mk("div", "grp"); d.append(mk("span", "grp-l", groups.length > 1 ? `L3 ${gi}` : "CPUs"));
      roles.forEach((r, i) => { if (grp[i] !== gi) return; const c = mk("div", "cell", String(i)); c.dataset.cpu = i; c.style.borderColor = ROLE_COLOR[r] || "transparent"; d.append(c); });
      return d;
    }));
    const used = [...new Set(roles)].filter((r) => r !== "other");
    legend.replaceChildren(...used.map((r) => { const s = mk("span"); const i = mk("i"); i.style.border = `2px solid ${ROLE_COLOR[r] || "transparent"}`; s.append(i, r); return s; }));
  }
  for (const c of box.querySelectorAll(".cell")) {
    const i = +c.dataset.cpu, v = vals[i];
    setStyle(c, "background", v == null ? "var(--muted)" : `oklch(${(0.25 + Math.min(100, v) * 0.0045).toFixed(3)} ${(0.012 + Math.min(100, v) * 0.0007).toFixed(4)} 68.5)`);
    setStyle(c, "color", v != null && v > 60 ? "var(--primary-foreground)" : "var(--foreground)");
    c.dataset.tip = `CPU ${i} · ${roles[i]} · ${v == null ? "–" : pctv(v) + "% busy"}`;
  }
}

// one time format for "now" readouts
export function hoverText(t, label, v, unit) { return `${clock(t)} · ${label} ${unit === "%" ? pctv(v, 1) : nf(v, v < 10 ? 2 : 1)} ${unit}`; }
export {icon};
