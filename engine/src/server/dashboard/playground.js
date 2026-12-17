// Luma playground: chat UI over /v1/chat/completions with safe DOM-built Markdown,
// multi-conversation localStorage v2 persistence, live prefill/reasoning/decode telemetry,
// per-message actions, and model-aware /props discovery.
// STRICT SECURITY INVARIANT: ZERO raw HTML parsing or injection; DOM createElement + textContent only.
import {mk, nf, pct, mmss, copy, icon, identity, from, finishText} from "./core.js";
import {bindTips} from "./widgets.js";
import {renderMarkdown} from "./markdown.js";

const $ = (id) => document.getElementById(id);
const KEY_V2 = "luma-playground-v2";
const KEY_V1 = "luma-playground";
const FIELDS = ["system", "temperature", "top_p", "max_tokens", "thinking", "ablate", "top_k", "presence_penalty", "seed", "reasoning_budget_tokens"];

let state = {version: 2, activeId: null, conversations: []};
let pending = []; // [{url, label}]
let ctl = null;
let editingIdx = null;
let lifeTimer = 0;
let lifeDismissed = false;

const serverInfo = {
  modelId: "luma",
  ctx: 0,
  vision: false,
  isQwen: false,
  ablate: false,
  ablateDefault: null,
  defaults: {},
  life: "ready",
  lifeError: "",
  offline: false,
};

bindTips();

// ---- helpers
const uid = () => Date.now().toString(36) + "-" + Math.random().toString(36).slice(2, 8);
const clock = (t) => new Date(t).toLocaleTimeString("en-GB", {hour: "2-digit", minute: "2-digit"});
const shortDate = (t) => {
  const d = new Date(t), now = new Date();
  if (d.toDateString() === now.toDateString()) return clock(t);
  return d.toLocaleDateString("en-GB", {month: "short", day: "numeric"});
};
const finishWord = (f) => (f ? finishText(f).replace(/_/g, " ") : "");
function activeConv() {
  let c = state.conversations.find((x) => x.id === state.activeId);
  if (!c) {
    c = makeConv();
    state.conversations.unshift(c);
    state.activeId = c.id;
  }
  return c;
}
function activeChat() { return activeConv().chat; }
function emptySettings() { return Object.fromEntries(FIELDS.map((f) => [f, ""])); }
function readSettings() { return Object.fromEntries(FIELDS.map((f) => [f, $(f) ? $(f).value : ""])); }
function applySettings(s) {
  for (const f of FIELDS) {
    const el = $(f);
    if (el) el.value = (s && s[f] != null) ? String(s[f]) : "";
  }
}
function makeConv(title = "New chat", chat = [], settings = null) {
  const now = Date.now();
  return {id: uid(), title, createdAt: now, updatedAt: now, chat, settings: settings ? {...emptySettings(), ...settings} : readSettings()};
}
function autoTitle(conv) {
  if (conv.title && conv.title !== "New chat" && !conv.autoTitled) return;
  const firstUser = conv.chat.find((m) => m.role === "user" && (m.content || "").trim());
  if (!firstUser) { conv.title = "New chat"; conv.autoTitled = true; return; }
  const line = firstUser.content.trim().split(/\r?\n/)[0].replace(/\s+/g, " ");
  conv.title = line.length > 48 ? line.slice(0, 47) + "…" : line;
  conv.autoTitled = true;
}

function cleanLoadedChat(arr) {
  const kept = (m) => m.content || m.reasoning || m.error || (m.tool_calls || []).some((c) => c.name);
  const out = Array.isArray(arr) ? arr.filter((m) => m && (m.role === "user" || (m.role === "assistant" && kept(m)))) : [];
  for (const m of out) {
    if (m.role === "assistant" && !(m.stats && m.stats.finish)) m.stats = {...m.stats, finish: "stopped"};
  }
  return out;
}

// ---- persistence (v2 with v1 migration & oldest-first quota-safe image eviction)
function stripImagesFromConv(conv) {
  let stripped = 0;
  conv.chat = conv.chat.map(({images, ...m}) => {
    if (images && images.length) {
      stripped += images.length;
      return {...m, imagesDropped: images.length + (m.imagesDropped || 0)};
    }
    return m;
  });
  return stripped;
}

function save() {
  const cur = activeConv();
  cur.settings = readSettings();
  cur.updatedAt = Date.now();
  autoTitle(cur);

  try {
    localStorage.setItem(KEY_V2, JSON.stringify(state));
    return;
  } catch (_) { /* over storage quota */ }

  // Clone and strip images from oldest non-active chats first, then active chat if needed
  const copyState = JSON.parse(JSON.stringify(state));
  const others = copyState.conversations
    .filter((c) => c.id !== copyState.activeId)
    .sort((a, b) => (a.updatedAt || 0) - (b.updatedAt || 0));
  for (const oc of others) {
    if (stripImagesFromConv(oc) > 0) {
      try {
        localStorage.setItem(KEY_V2, JSON.stringify(copyState));
        status("Storage tight: trimmed images from older saved chats to save this one.", "warn");
        return;
      } catch (_) { /* keep stripping */ }
    }
  }
  const copyCur = copyState.conversations.find((c) => c.id === copyState.activeId);
  if (copyCur) stripImagesFromConv(copyCur);
  try {
    localStorage.setItem(KEY_V2, JSON.stringify(copyState));
    status("Saved without images: they do not fit in browser storage. They stay active until reload.", "warn");
  } catch (_) {
    status("Not saved: browser storage is full.", "warn");
  }
}

let saveDebounce = 0;
function saveDebounced() {
  clearTimeout(saveDebounce);
  saveDebounce = setTimeout(() => { saveDebounce = 0; save(); renderChatList(); }, 250);
}

function load() {
  try {
    const rawV2 = localStorage.getItem(KEY_V2);
    if (rawV2) {
      const parsed = JSON.parse(rawV2);
      if (parsed && Array.isArray(parsed.conversations) && parsed.conversations.length) {
        state = {
          version: 2,
          activeId: parsed.activeId || parsed.conversations[0].id,
          conversations: parsed.conversations.map((c) => ({
            id: String(c.id || uid()),
            title: String(c.title || "New chat"),
            autoTitled: c.autoTitled !== false,
            createdAt: Number(c.createdAt) || Date.now(),
            updatedAt: Number(c.updatedAt) || Date.now(),
            chat: cleanLoadedChat(c.chat),
            settings: {...emptySettings(), ...(c.settings || {})},
          })),
        };
        if (!state.conversations.some((c) => c.id === state.activeId)) state.activeId = state.conversations[0].id;
        applySettings(activeConv().settings);
        return;
      }
    }
    // Seamless migration from legacy "luma-playground"
    const rawV1 = localStorage.getItem(KEY_V1);
    if (rawV1) {
      const s = JSON.parse(rawV1);
      const chat = cleanLoadedChat(s.chat);
      const settings = {...emptySettings(), ...(s.settings || {})};
      const conv = makeConv("New chat", chat, settings);
      autoTitle(conv);
      state = {version: 2, activeId: conv.id, conversations: [conv]};
      applySettings(conv.settings);
      save();
      return;
    }
  } catch (_) { /* fall through to fresh state */ }
  const fresh = makeConv("New chat", [], emptySettings());
  state = {version: 2, activeId: fresh.id, conversations: [fresh]};
  applySettings(fresh.settings);
}

// ---- status line, header state pill, announcements
function status(text, level) {
  const el = $("status");
  el.textContent = text;
  if (level) el.dataset.level = level; else delete el.dataset.level;
}
function pill(stateName, text) { $("pill").dataset.state = stateName; $("pill-t").textContent = text; }
const announce = (t) => { $("announce").textContent = t; };

// ---- copy button helper (uses shared core.copy)
function copyButton(get, label, withText = false) {
  const b = mk("button", "btn ghost xs" + (withText ? "" : " icon-btn")); b.type = "button";
  b.setAttribute("aria-label", label); b.dataset.tip = label;
  const set = (name, text) => { b.replaceChildren(icon(name, "i xs")); if (withText) b.append(text); };
  set("copy", "Copy");
  b.onclick = async (e) => {
    e.stopPropagation();
    const ok = await copy(get());
    set(ok ? "check" : "x", ok ? "Copied" : "Copy failed");
    b.dataset.tip = ok ? "Copied" : "Copy failed: the browser refused";
    setTimeout(() => { set("copy", "Copy"); b.dataset.tip = label; }, 1500);
  };
  return b;
}
function actionBtn(label, tip, onClick, cls = "btn ghost xs") {
  const b = mk("button", cls, label); b.type = "button";
  if (tip) b.dataset.tip = tip;
  b.onclick = (e) => { e.stopPropagation(); onClick(); };
  return b;
}

// ---- context-window fill bar
function estimateTokens(text) {
  const s = String(text || "");
  return s ? Math.ceil(s.length / 4) : 0;
}
function updateContextBar() {
  const ctx = serverInfo.ctx;
  const sideWrap = $("ctx-side"), miniWrap = $("ctx-mini");
  if (!ctx || ctx <= 0) { sideWrap.hidden = true; miniWrap.hidden = true; return; }
  const chat = activeChat();
  const lastReply = [...chat].reverse().find((m) => m.role === "assistant" && m.stats && m.stats.prompt != null);
  let used = 0;
  let exact = false;
  if (lastReply) {
    used = (lastReply.stats.prompt || 0) + (lastReply.stats.completion || 0);
    exact = true;
    // add any turns added after that last measured reply
    const idx = chat.indexOf(lastReply);
    for (let i = idx + 1; i < chat.length; i++) used += estimateTokens(chat[i].content);
  } else {
    used = estimateTokens($("system").value);
    for (const m of chat) used += estimateTokens(m.content) + 4;
  }
  const draftTok = estimateTokens($("input").value);
  const totalEst = used + draftTok;
  const frac = Math.min(1, totalEst / ctx);
  const cls = frac >= 0.98 ? "progress crit" : frac >= 0.90 ? "progress warn" : "progress";
  const label = `${exact && !draftTok ? "" : "~"}${nf(totalEst)} / ${nf(ctx)} (${pct(frac, 1)})`;

  sideWrap.hidden = false;
  $("ctx-side-val").textContent = label;
  $("ctx-side-bar").className = cls;
  $("ctx-side-bar").firstElementChild.style.width = `${(frac * 100).toFixed(2)}%`;

  miniWrap.hidden = totalEst === 0;
  $("ctx-mini-val").textContent = label;
  $("ctx-mini-bar").className = cls;
  $("ctx-mini-bar").firstElementChild.style.width = `${(frac * 100).toFixed(2)}%`;
}

// ---- stats chips
function statPairs(st, liveMeta) {
  if (!st && !liveMeta) return [];
  const s = st || {};
  const cachePct = s.prompt && s.cached != null ? ` (${pct(s.cached / s.prompt)})` : "";
  const pairs = [
    s.prompt != null && ["prompt", nf(s.prompt)],
    s.cached != null && ["cached", `${nf(s.cached)}${cachePct}`],
    s.from && s.from !== "none" && ["resumed from", from(s.from)],
    s.completion != null && ["generated", nf(s.completion)],
    s.reasoning ? ["reasoning", nf(s.reasoning)] : null,
    s.ttft_ms != null && ["TTFT", `${nf(s.ttft_ms / 1000, 2)} s`, "Time to first token measured in this browser (queue + prefill included)."],
    s.prefill_tok_s ? ["tok/s prefill", nf(s.prefill_tok_s), "New (uncached) prompt tokens per second."] : null,
    s.tok_s ? ["tok/s decode", nf(s.tok_s, 1), "Decode speed (tokens per second)."] : null,
  ];
  if (liveMeta) {
    if (!s.tok_s && liveMeta.tok_s > 0) pairs.push(["tok/s live", nf(liveMeta.tok_s, 1), "Live decode speed."]);
    if (liveMeta.elapsed_s != null) pairs.push(["elapsed", `${nf(liveMeta.elapsed_s, 1)} s`]);
  }
  return pairs.filter(Boolean);
}

function chipsInto(el, pairs) {
  const sig = JSON.stringify(pairs);
  if (el._sig === sig) return;
  el._sig = sig;
  el.replaceChildren(...pairs.map(([k, v, tip]) => {
    const c = mk("span", "badge"), b = mk("b", null, v);
    b.style.fontWeight = "600";
    if (/from$/.test(k)) c.append(k + " ", b); else c.append(b, " " + k);
    if (tip) c.dataset.tip = tip;
    return c;
  }));
}

// ---- turns rendering & per-message actions
function userView(m, idx) {
  const el = mk("article", "turn user"), gut = mk("div", "gut"), body = mk("div", "turn-body");
  gut.append(mk("span", "you", "You"));

  const head = mk("div", "user-head");
  if (m.at) head.append(mk("time", null, clock(m.at)));
  const acts = mk("div", "turn-acts");
  acts.append(
    copyButton(() => m.content || "", "Copy message"),
    actionBtn("Edit", "Edit and re-run from this message", () => startEdit(idx)),
    actionBtn("Delete", "Delete this turn", () => deleteTurn(idx)),
  );
  head.append(acts);
  body.append(head);

  if (editingIdx === idx) {
    const box = mk("div", "edit-box");
    const ta = mk("textarea"); ta.value = m.content || ""; ta.setAttribute("aria-label", "Edit message");
    const bar = mk("div", "edit-bar");
    const saveBtn = mk("button", "btn primary xs", "Save & Send"); saveBtn.type = "button";
    const cancelBtn = mk("button", "btn outline xs", "Cancel"); cancelBtn.type = "button";
    saveBtn.onclick = () => commitEdit(idx, ta.value);
    cancelBtn.onclick = () => { editingIdx = null; redraw(); };
    ta.onkeydown = (e) => {
      if (e.key === "Escape") { e.preventDefault(); editingIdx = null; redraw(); }
      else if ((e.ctrlKey || e.metaKey) && e.key === "Enter") { e.preventDefault(); commitEdit(idx, ta.value); }
    };
    bar.append(saveBtn, cancelBtn, mk("span", "muted", "Ctrl+Enter saves · Esc cancels"));
    box.append(ta, bar);
    body.append(box);
    setTimeout(() => ta.focus(), 0);
  } else {
    const md = mk("div", "md");
    renderMarkdown(md, m.content || "", {makeCopyButton: copyButton});
    body.append(md);
  }

  if ((m.images || []).length) {
    const imgs = mk("div", "imgs");
    for (const src of m.images) { const img = mk("img"); img.src = src; img.alt = "attached image"; imgs.append(img); }
    body.append(imgs);
  }
  if (m.imagesDropped) {
    body.append(mk("p", "hint", `${nf(m.imagesDropped)} image${m.imagesDropped > 1 ? "s" : ""} not kept: browser storage was full. A new turn sends this one without ${m.imagesDropped > 1 ? "them" : "it"}.`));
  }
  el.append(gut, body);
  return {el};
}

function replyView(m, idx) {
  const el = mk("article", "turn reply"), gut = mk("div", "gut"), card = mk("div", "card");
  const mark = mk("img"); mark.src = "/assets/luma-mark-64.png"; mark.alt = ""; gut.append(mark);

  const head = mk("header", "turn-head"), badge = mk("span", "badge"), bt = mk("span");
  badge.append(mk("span", "dot"), bt);
  const time = mk("time", null, m.at ? clock(m.at) : "");
  const acts = mk("div", "turn-acts");
  const regenBtn = actionBtn("Regenerate", "Regenerate this reply", () => regenerateAt(idx));
  const branchBtn = actionBtn("Branch", "Clone conversation up to here into a new chat", () => branchAt(idx));
  const delBtn = actionBtn("Delete", "Delete this reply", () => deleteReply(idx));
  acts.append(copyButton(() => m.content || "", "Copy reply"), regenBtn, branchBtn, delBtn);
  head.append(mk("b", null, "Luma"), badge, time, acts);

  // live prefill progress container
  const pfBox = mk("div", "pf-box"); pfBox.hidden = true;
  const pfRow = mk("div", "pf-row"), pfMain = mk("b"), pfMeta = mk("span");
  pfRow.append(pfMain, pfMeta);
  const pfBar = mk("div", "progress prefill"); pfBar.append(mk("i"));
  pfBox.append(pfRow, pfBar);

  // reasoning disclosure with live timer + Copy reasoning button
  const think = mk("details", "think"), sum = mk("summary"), thinkLabel = mk("span", "think-label", "Reasoning");
  const chev = icon("chevron-right", "i sm chev");
  const copyThink = copyButton(() => m.reasoning || "", "Copy reasoning");
  sum.append(chev, thinkLabel, copyThink);
  const thinkBody = mk("div", "body");
  think.append(sum, thinkBody);

  const md = mk("div", "md"), tools = mk("div", "tools-list"), err = mk("div", "prob"), chips = mk("div", "chips");
  err.dataset.level = "crit";
  const lv = mk("i", "lv crit"); lv.setAttribute("aria-hidden", "true");
  const errLim = mk("span", "lim");
  const errActs = mk("div", "err-actions");
  const retryBtn = actionBtn("Retry reply", "Re-run the preceding user prompt, replacing this failed reply", () => regenerateAt(idx), "btn primary xs");
  errActs.append(retryBtn);
  err.append(lv, mk("span", "t", "The reply failed"), mk("span", "v"), errLim, errActs);

  card.append(head, pfBox, think, md, tools, err, chips);
  el.append(gut, card);
  const v = {el, badge, bt, acts, pfBox, pfMain, pfMeta, pfBar, think, thinkLabel, thinkBody, md, tools, err, errLim, chips};
  paint(v, m);
  return v;
}

function paintPrefill(v, pf) {
  if (!pf || !pf.total) { v.pfBox.hidden = true; return; }
  v.pfBox.hidden = false;
  const done = Math.min(pf.total, (pf.cached || 0) + (pf.processed || 0));
  const frac = pf.total > 0 ? done / pf.total : 0;
  v.pfMain.textContent = `Prefilling prompt · ${pct(frac)} (${nf(done)} / ${nf(pf.total)} tokens)`;
  const parts = [];
  if (pf.cached > 0) parts.push(`${nf(pf.cached)} cached (${pct(pf.cached / pf.total)})`);
  if (pf.tok_s > 0) parts.push(`${nf(pf.tok_s)} tok/s`);
  if (pf.eta_s != null && isFinite(pf.eta_s) && pf.eta_s > 0) parts.push(`ETA ${mmss(pf.eta_s)}`);
  v.pfMeta.textContent = parts.join(" · ");
  v.pfBar.firstElementChild.style.width = `${(Math.max(0, Math.min(1, frac)) * 100).toFixed(1)}%`;
}

function paint(v, m, live, liveMeta) {
  // prefill progress bar only visible while waiting for first token
  if (live === "wait" && liveMeta && liveMeta.prefill) paintPrefill(v, liveMeta.prefill);
  else v.pfBox.hidden = true;

  v.think.hidden = !m.reasoning;
  if (m.reasoning && v.thinkBody.textContent !== m.reasoning) v.thinkBody.textContent = m.reasoning;
  if (m.reasoning) {
    const durS = (live === "think" && liveMeta && liveMeta.think_s != null)
      ? liveMeta.think_s
      : (m.stats && m.stats.think_s != null ? m.stats.think_s : null);
    const rtok = m.stats && m.stats.reasoning ? ` · ${nf(m.stats.reasoning)} tokens` : "";
    if (live === "think") v.thinkLabel.textContent = durS != null ? `Reasoning… ${nf(durS, 1)} s` : "Reasoning…";
    else v.thinkLabel.textContent = durS != null ? `Thought for ${nf(durS, 1)} s${rtok}` : `Reasoning${rtok}`;
  }

  renderMarkdown(v.md, m.content || "", {makeCopyButton: copyButton});

  const calls = m.tool_calls || [];
  const callsSig = JSON.stringify(calls);
  if (v.tools._n !== callsSig) {
    v.tools._n = callsSig;
    v.tools.replaceChildren(...calls.map((c) => {
      const box = mk("div", "tool"), head = mk("div", "code-head"), pre = mk("pre");
      let args = c.arguments || "";
      try { args = JSON.stringify(JSON.parse(args), null, 2); } catch (_) { /* streaming or invalid JSON */ }
      head.append(icon("wrench", "i xs"), "Tool call ", mk("b", null, c.name || "…"), copyButton(() => args, "Copy tool arguments", true));
      pre.textContent = args;
      box.append(head, pre);
      return box;
    }));
  }

  v.err.hidden = !m.error;
  if (m.error) v.errLim.textContent = m.error;
  chipsInto(v.chips, statPairs(m.stats, live ? liveMeta : null));

  const f = (m.stats || {}).finish;
  const [st, text, level] = live === "wait" ? ["prefill", "Prefilling", null]
    : live === "think" ? ["decode", "Reasoning", null]
    : live ? ["decode", "Generating", null]
    : f === "error" ? ["error", "Failed", null]
    : f === "stopped" ? ["idle", "Stopped", null]
    : f === "length" ? [null, "Cut at max_tokens", "warn"]
    : f ? [null, finishWord(f), null] : [null, "", null];
  v.badge.hidden = !text;
  if (st) v.badge.dataset.state = st; else delete v.badge.dataset.state;
  if (level) v.badge.dataset.level = level; else delete v.badge.dataset.level;
  v.bt.textContent = text;
  v.badge.firstChild.hidden = !st;
  v.acts.hidden = !!live;
}

function view(m, idx) {
  const v = m.role === "user" ? userView(m, idx) : replyView(m, idx);
  $("log").append(v.el);
  return v;
}

function lastReplyPanel(m) {
  const st = (m && m.stats) || {};
  const tokens = (n) => `${nf(n)} token${n === 1 ? "" : "s"}`;
  $("last-desc").textContent = m ? (m.at ? `at ${clock(m.at)}` : "") + (st.id ? ` · ${st.id}` : "") : "No reply yet.";
  const cachePct = st.prompt && st.cached != null ? ` (${pct(st.cached / st.prompt)})` : "";
  const rows = !m ? [] : [
    ["Prompt", st.prompt == null ? "–" : tokens(st.prompt)],
    ["From cache", st.cached == null ? "–" : tokens(st.cached) + cachePct + (st.from && st.from !== "none" ? ` · ${from(st.from)}` : "")],
    ["Generated", st.completion == null ? "–" : tokens(st.completion) + (st.reasoning ? ` (${nf(st.reasoning)} reasoning)` : "")],
    ["First token", st.ttft_ms == null ? "–" : `${nf(st.ttft_ms / 1000, 2)} s`],
    ["Prefill", st.prefill_tok_s ? `${nf(st.prefill_tok_s)} tok/s` : "–"],
    ["Decode", st.tok_s ? `${nf(st.tok_s, 1)} tok/s` : "–"],
    ["Finish", finishWord(st.finish) || "–"],
  ];
  $("last").replaceChildren(...rows.flatMap(([k, v]) => [mk("dt", null, k), mk("dd", null, v)]));
  updateContextBar();
}

function emptyState() {
  if (activeChat().length) return;
  const box = mk("div", "start");
  box.append(
    mk("h1", null, "Ask the model something"),
    mk("p", null, "Streams from this server's /v1/chat/completions with live prefill progress, reasoning timer, decode speed, and cache-hit metrics. Saved conversations stay in this browser; the server keeps no text."),
  );
  $("log").append(box);
}

function redraw() {
  $("log").replaceChildren();
  const chat = activeChat();
  chat.forEach((m, idx) => view(m, idx));
  emptyState();
  lastReplyPanel([...chat].reverse().find((m) => m.role === "assistant"));
  renderChatList();
  scroll(true);
}

const atBottom = () => innerHeight + scrollY >= document.documentElement.scrollHeight - 120;
function scroll(force) { if (force || atBottom()) scrollTo(0, document.documentElement.scrollHeight); }

// ---- conversation sidebar list (search, switch, rename, delete)
function renderChatList() {
  const listEl = $("chat-list"), q = ($("chat-search").value || "").trim().toLowerCase();
  const convs = state.conversations.filter((c) => !q || (c.title || "").toLowerCase().includes(q));
  $("chats-desc").textContent = `${nf(state.conversations.length)} saved chat${state.conversations.length === 1 ? "" : "s"}`;
  if (!convs.length) {
    listEl.replaceChildren(mk("p", "empty", q ? "No matching chats." : "No saved chats."));
    return;
  }
  const frag = document.createDocumentFragment();
  for (const c of convs) {
    const row = mk("div", "chat-item" + (c.id === state.activeId ? " active" : ""));
    row.tabIndex = 0;
    row.setAttribute("role", "button");
    const main = mk("div", "ci-main");
    const turns = c.chat.filter((m) => m.role === "user").length;
    main.append(mk("span", "ci-title", c.title || "New chat"), mk("span", "ci-meta", `${turns} turn${turns === 1 ? "" : "s"} · ${shortDate(c.updatedAt || c.createdAt)}`));
    const acts = mk("div", "ci-acts");
    const ren = mk("button", "btn ghost xs", "Ren"); ren.type = "button"; ren.dataset.tip = "Rename conversation";
    ren.onclick = (e) => {
      e.stopPropagation();
      if (ctl) return;
      const next = window.prompt("Rename conversation:", c.title || "");
      if (next != null && next.trim()) { c.title = next.trim(); c.autoTitled = false; save(); renderChatList(); }
    };
    const del = mk("button", "btn ghost xs icon-btn"); del.type = "button"; del.setAttribute("aria-label", "Delete conversation"); del.dataset.tip = "Delete conversation";
    del.append(icon("x", "i xs"));
    del.onclick = (e) => {
      e.stopPropagation();
      if (ctl) return;
      deleteConv(c.id);
    };
    acts.append(ren, del);
    row.append(main, acts);
    const open = () => { if (!ctl) switchConv(c.id); };
    row.onclick = open;
    row.onkeydown = (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); open(); } };
    frag.append(row);
  }
  listEl.replaceChildren(frag);
}

function switchConv(id) {
  if (ctl || state.activeId === id) return;
  save();
  editingIdx = null;
  state.activeId = id;
  clearPending();
  applySettings(activeConv().settings);
  redraw();
  $("input").focus();
}

function newConv() {
  if (ctl) return;
  // if active chat is already empty, just focus composer
  if (!activeChat().length) { $("input").focus(); return; }
  save();
  editingIdx = null;
  const c = makeConv("New chat", [], readSettings());
  state.conversations.unshift(c);
  state.activeId = c.id;
  clearPending();
  save();
  redraw();
  status("Started a new chat (previous chat saved).");
  $("input").focus();
}

function deleteConv(id) {
  const idx = state.conversations.findIndex((c) => c.id === id);
  if (idx < 0) return;
  state.conversations.splice(idx, 1);
  if (!state.conversations.length) {
    const fresh = makeConv("New chat", [], readSettings());
    state.conversations.push(fresh);
    state.activeId = fresh.id;
  } else if (state.activeId === id) {
    state.activeId = state.conversations[Math.min(idx, state.conversations.length - 1)].id;
  }
  editingIdx = null;
  applySettings(activeConv().settings);
  save();
  redraw();
}

// ---- per-message edit, regenerate, branch, delete
function startEdit(idx) {
  if (ctl) return;
  editingIdx = idx;
  redraw();
}
function commitEdit(idx, newText) {
  if (ctl) return;
  const chat = activeChat();
  const msg = chat[idx];
  if (!msg || msg.role !== "user") return;
  if (!newText.trim() && !(msg.images && msg.images.length)) {
    status("Message cannot be empty.", "warn");
    return;
  }
  msg.content = newText;
  msg.at = Date.now();
  // truncate everything after this user turn and re-run
  chat.splice(idx + 1);
  editingIdx = null;
  save();
  redraw();
  runCompletion();
}
function deleteTurn(idx) {
  if (ctl) return;
  const chat = activeChat();
  if (chat[idx] && chat[idx].role === "user") {
    const count = (chat[idx + 1] && chat[idx + 1].role === "assistant") ? 2 : 1;
    chat.splice(idx, count);
    editingIdx = null;
    save();
    redraw();
  }
}
function deleteReply(idx) {
  if (ctl) return;
  const chat = activeChat();
  if (chat[idx] && chat[idx].role === "assistant") {
    chat.splice(idx, 1);
    save();
    redraw();
  }
}
function regenerateAt(idx) {
  if (ctl) return;
  const chat = activeChat();
  if (!chat[idx] || chat[idx].role !== "assistant") return;
  // ensure there is a preceding user message
  if (idx === 0 || chat[idx - 1].role !== "user") {
    status("Nothing to regenerate: no preceding user prompt.", "warn");
    return;
  }
  chat.splice(idx);
  save();
  redraw();
  runCompletion();
}
function branchAt(idx) {
  if (ctl) return;
  const cur = activeConv();
  const sliced = JSON.parse(JSON.stringify(cur.chat.slice(0, idx + 1)));
  const branch = makeConv(`${cur.title || "Chat"} (branch)`, sliced, cur.settings);
  branch.autoTitled = false;
  state.conversations.unshift(branch);
  state.activeId = branch.id;
  save();
  redraw();
  status(`Branched into "${branch.title}".`);
}

// ---- export & import
function downloadFile(name, mime, text) {
  const url = URL.createObjectURL(new Blob([text], {type: mime}));
  const a = mk("a"); a.href = url; a.download = name; a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
function exportJson() {
  const c = activeConv();
  const payload = {format: "luma-playground-chat", version: 2, exportedAt: new Date().toISOString(), model: serverInfo.modelId, conversation: c};
  const slug = (c.title || "chat").toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "").slice(0, 32) || "chat";
  downloadFile(`luma-${slug}.json`, "application/json;charset=utf-8", JSON.stringify(payload, null, 2));
}
function exportMarkdown() {
  const c = activeConv();
  const lines = [`# ${c.title || "Luma conversation"}`, ""];
  if (c.settings && c.settings.system && c.settings.system.trim()) {
    lines.push(`> **System:** ${c.settings.system.trim()}`, "");
  }
  for (const m of c.chat) {
    if (m.role === "user") {
      lines.push("## User", "", m.content || "", "");
    } else {
      lines.push("## Assistant", "");
      if (m.reasoning) lines.push("<details><summary>Reasoning</summary>", "", m.reasoning, "", "</details>", "");
      if (m.content) lines.push(m.content, "");
      if (m.error) lines.push(`> Error: ${m.error}`, "");
    }
  }
  const slug = (c.title || "chat").toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "").slice(0, 32) || "chat";
  downloadFile(`luma-${slug}.md`, "text/markdown;charset=utf-8", lines.join("\n"));
}
function importJsonFile(file) {
  const rd = new FileReader();
  rd.onload = () => {
    try {
      const parsed = JSON.parse(String(rd.result || ""));
      const src = parsed && parsed.conversation ? parsed.conversation : parsed;
      if (!src || !Array.isArray(src.chat)) throw new Error("Expected a JSON object with a chat array.");
      const cleaned = cleanLoadedChat(src.chat).map((m) => ({
        role: m.role === "user" ? "user" : "assistant",
        content: typeof m.content === "string" ? m.content : "",
        at: Number(m.at) || Date.now(),
        ...(Array.isArray(m.images) ? {images: m.images.filter((u) => typeof u === "string" && u.startsWith("data:image/"))} : {}),
        ...(typeof m.reasoning === "string" && m.reasoning ? {reasoning: m.reasoning} : {}),
        ...(Array.isArray(m.tool_calls) ? {tool_calls: m.tool_calls.filter((t) => t && typeof t.name === "string").map((t) => ({id: String(t.id || ""), name: String(t.name), arguments: String(t.arguments || "")}))} : {}),
        ...(m.stats && typeof m.stats === "object" ? {stats: m.stats} : {}),
        ...(typeof m.error === "string" && m.error ? {error: m.error} : {}),
      }));
      const imported = makeConv(typeof src.title === "string" && src.title.trim() ? src.title.trim() : "Imported chat", cleaned, src.settings && typeof src.settings === "object" ? src.settings : emptySettings());
      imported.autoTitled = !src.title;
      autoTitle(imported);
      state.conversations.unshift(imported);
      state.activeId = imported.id;
      applySettings(imported.settings);
      save();
      redraw();
      status(`Imported "${imported.title}" (${nf(cleaned.length)} messages).`);
    } catch (e) {
      status(`Import failed: ${e.message || e}`, "crit");
    }
  };
  rd.readAsText(file);
}

// ---- building the /v1/chat/completions payload
function isValidToolCall(c) {
  if (!c || !c.name) return false;
  const raw = (c.arguments || "").trim();
  if (!raw) return true;
  try { JSON.parse(raw); return true; } catch (_) { return false; }
}

function buildRequestBody() {
  const msgs = [];
  const sys = $("system").value.trim();
  if (sys) msgs.push({role: "system", content: sys});
  for (const m of activeChat()) {
    if (m.role === "user") {
      msgs.push(m.images && m.images.length
        ? {role: "user", content: [{type: "text", text: m.content}, ...m.images.map((url) => ({type: "image_url", image_url: {url}}))]}
        : {role: "user", content: m.content});
      continue;
    }
    // drop failed/empty replies and drop truncated/invalid-JSON tool_calls from stopped turns (#32738)
    const calls = (m.tool_calls || []).filter(isValidToolCall);
    if (!m.content && !calls.length) continue;
    const a = {role: "assistant", content: m.content || ""};
    if (calls.length) {
      a.tool_calls = calls.map((c, i) => ({id: c.id || `call_${i}`, type: "function", function: {name: c.name, arguments: (c.arguments || "").trim() || "{}"}}));
    }
    msgs.push(a);
  }
  const b = {
    model: serverInfo.modelId || "luma",
    messages: msgs,
    stream: true,
    stream_options: {include_usage: true},
    return_progress: true,
  };
  const num = (id) => { const el = $(id); if (!el) return null; const v = el.value.trim(), n = Number(v); return v === "" || !isFinite(n) ? null : n; };
  if (num("temperature") != null) b.temperature = num("temperature");
  if (num("top_p") != null) b.top_p = num("top_p");
  const mt = num("max_tokens");
  if (mt != null && Math.round(mt) >= 1) b.max_tokens = Math.round(mt);
  if ($("thinking").value) b.reasoning_effort = $("thinking").value;
  if (serverInfo.ablate && $("ablate").value) b.ablate = $("ablate").value === "true";
  const tk = num("top_k");
  if (tk != null && Math.round(tk) >= 0) b.top_k = Math.round(tk);
  const pp = num("presence_penalty");
  if (pp != null) b.presence_penalty = pp;
  const sd = num("seed");
  if (sd != null) b.seed = Math.round(sd);
  if (serverInfo.isQwen) {
    const rb = num("reasoning_budget_tokens");
    if (rb != null && Math.round(rb) >= 0) b.reasoning_budget_tokens = Math.round(rb);
  }
  return b;
}

function busy(on) {
  $("send").disabled = on;
  $("stop").disabled = !on;
  $("clear").disabled = on;
  $("reset-settings").disabled = on;
}

async function errorText(r) {
  const t = await r.text().catch(() => "");
  try { const j = JSON.parse(t); if (j.error) return `HTTP ${r.status}: ${j.error.message || JSON.stringify(j.error)}`; } catch (_) { /* not JSON */ }
  return `HTTP ${r.status}` + (t ? `: ${t.slice(0, 500)}` : "");
}

// ---- send new user turn or re-run completion on current activeChat()
async function send() {
  if (ctl) return;
  const text = $("input").value;
  if (!text.trim() && !pending.length) return;
  const chat = activeChat();
  if (!chat.length) $("log").replaceChildren();
  const user = {role: "user", content: text, images: pending.map((p) => p.url), at: Date.now()};
  chat.push(user);
  view(user, chat.length - 1);
  $("input").value = "";
  autoGrow();
  clearPending();
  await runCompletion();
}

async function runCompletion() {
  if (ctl) return;
  const abort = (ctl = new AbortController());
  const chat = activeChat();
  busy(true);

  const req = JSON.stringify(buildRequestBody());
  const reply = {role: "assistant", content: "", reasoning: "", tool_calls: [], stats: {}, at: Date.now()};
  chat.push(reply);
  const v = view(reply, chat.length - 1);
  const liveMeta = {prefill: null, tok_s: 0, elapsed_s: 0, think_s: null};
  paint(v, reply, "wait", liveMeta);
  scroll(true);
  save();
  renderChatList();
  status("Waiting for the first token…");
  pill("prefill", "Prefilling");

  let seq0 = null, first = null, finish = null, done = false, timings = null;
  let timer = 0, painted = 0, saved = performance.now(), phase = "wait";
  let thinkStart = null, thinkEnd = null, chunkToks = 0;
  let gotSseProgress = false, livePollTimer = 0, tickTimer = 0;
  const t0 = performance.now();

  const updateMeta = () => {
    const now = performance.now();
    liveMeta.elapsed_s = (now - t0) / 1000;
    if (thinkStart != null) {
      liveMeta.think_s = ((thinkEnd ?? now) - thinkStart) / 1000;
    }
    if (first != null && chunkToks > 1) {
      const decS = (now - first) / 1000;
      if (decS > 0.25) liveMeta.tok_s = liveMeta.serverTokS || (chunkToks / decS);
    }
  };

  const repaint = () => {
    if (timer) return;
    timer = setTimeout(() => {
      timer = 0; painted = performance.now();
      updateMeta();
      paint(v, reply, phase, liveMeta);
      scroll();
      if (painted - saved >= 2000) { saved = painted; save(); }
    }, Math.max(0, painted + 100 - performance.now()));
  };

  // 250 ms live tick for reasoning elapsed timer & live decode chips
  tickTimer = setInterval(() => {
    if (!ctl) return;
    updateMeta();
    paint(v, reply, phase, liveMeta);
  }, 250);

  // 1 Hz /metrics/live fallback poll for prefill progress (especially Qwen) & live tok/s
  const pollLiveMetrics = async () => {
    try {
      const m = await (await fetch("/metrics/live", {cache: "no-store", signal: abort.signal})).json();
      if (seq0 == null && m.requests_seq != null) seq0 = m.requests_seq;
      const lv = m.live || {};
      if (phase === "wait" && !gotSseProgress && lv.state === "prefill" && lv.prompt_total > 0) {
        const cached = lv.cached_tokens || 0;
        const processed = Math.max(0, (lv.prompt_read || 0) - cached);
        liveMeta.prefill = {
          total: lv.prompt_total,
          cached,
          processed,
          tok_s: lv.prefill_tok_s || 0,
          eta_s: lv.eta_s ?? lv.eta_optimistic_s ?? lv.eta_prior_s ?? null,
        };
        if (lv.cached_tokens != null) reply.stats.cached = lv.cached_tokens;
        reply.stats.prompt = lv.prompt_total;
        paint(v, reply, phase, liveMeta);
      } else if (phase !== "wait" && lv.state === "decode" && lv.tok_s > 0) {
        liveMeta.serverTokS = lv.tok_s;
      }
    } catch (_) { /* ignore transient poll errors */ }
  };

  const processEvent = (ev) => {
    for (const line of ev.split("\n")) {
      if (!line.startsWith("data:")) continue;
      const data = line.slice(5).trim();
      if (!data) continue;
      if (data === "[DONE]") { done = true; continue; }
      let c;
      try { c = JSON.parse(data); } catch (_) { continue; }
      if (c.error) throw new Error(c.error.message || JSON.stringify(c.error));
      if (c.id) reply.stats.id = c.id;

      // llama.cpp / DeepSeek prompt_progress chunks
      if (c.prompt_progress && phase === "wait") {
        gotSseProgress = true;
        const pp = c.prompt_progress;
        const total = pp.total || 0, cached = pp.cache || 0, processed = pp.processed || 0, ms = pp.time_ms || 0;
        const tokS = ms > 0 && processed > 0 ? (processed * 1000) / ms : 0;
        const rem = Math.max(0, total - cached - processed);
        liveMeta.prefill = {total, cached, processed, tok_s: tokS, eta_s: tokS > 0 ? rem / tokS : null};
        reply.stats.prompt = total;
        reply.stats.cached = cached;
        repaint();
      }

      const ch = (c.choices || [])[0];
      if (ch) {
        const d = ch.delta || {};
        if (d.reasoning_content) {
          if (thinkStart == null) thinkStart = performance.now();
          reply.reasoning += d.reasoning_content;
          if (phase !== "gen") phase = "think";
          chunkToks++;
        }
        if (d.content) {
          if (thinkStart != null && thinkEnd == null) thinkEnd = performance.now();
          reply.content += d.content;
          phase = "gen";
          chunkToks++;
        }
        for (const tc of d.tool_calls || []) {
          if (thinkStart != null && thinkEnd == null) thinkEnd = performance.now();
          const k = tc.index ?? reply.tool_calls.length, cur = (reply.tool_calls[k] ||= {id: "", name: "", arguments: ""});
          if (tc.id) cur.id = tc.id;
          if (tc.function && tc.function.name) cur.name = tc.function.name;
          if (tc.function && tc.function.arguments) cur.arguments += tc.function.arguments;
          phase = "gen";
          chunkToks++;
        }
        if ((d.content || d.reasoning_content || d.tool_calls) && first == null) {
          first = performance.now();
          reply.stats.ttft_ms = first - t0;
          status(phase === "think" ? "Reasoning…" : "Generating…");
          pill("decode", phase === "think" ? "Reasoning" : "Generating");
        }
        if (ch.finish_reason) finish = ch.finish_reason;
      }
      if (c.usage) {
        reply.stats.prompt = c.usage.prompt_tokens;
        reply.stats.completion = c.usage.completion_tokens;
        reply.stats.reasoning = (c.usage.completion_tokens_details || {}).reasoning_tokens;
        const cached = (c.usage.prompt_tokens_details || {}).cached_tokens;
        if (cached != null) reply.stats.cached = cached;
      }
      if (c.timings) timings = c.timings;
      repaint();
    }
  };

  try {
    try { seq0 = (await (await fetch("/metrics/live", {cache: "no-store", signal: abort.signal})).json()).requests_seq; } catch (e) { if (e.name === "AbortError") throw e; }
    livePollTimer = setInterval(pollLiveMetrics, 1000);
    const r = await fetch("/v1/chat/completions", {method: "POST", headers: {"content-type": "application/json"}, body: req, signal: abort.signal});
    if (!r.ok) throw new Error(await errorText(r));
    const rd = r.body.getReader(), dec = new TextDecoder();
    let buf = "";
    for (;;) {
      const {value, done: end} = await rd.read();
      if (end) {
        buf += dec.decode();
        break;
      }
      buf += dec.decode(value, {stream: true});
      buf = buf.replace(/\r\n/g, "\n");
      let i;
      while ((i = buf.indexOf("\n\n")) >= 0) {
        const ev = buf.slice(0, i);
        buf = buf.slice(i + 2);
        processEvent(ev);
      }
    }
    // flush any trailing event without final blank line (P4)
    buf = buf.replace(/\r\n/g, "\n").trim();
    if (buf) processEvent(buf);

    if (!done && !finish) throw new Error("The stream ended before the reply finished.");
    reply.stats.finish = finish || "stop";
    status(finish === "length" ? "Stopped at max_tokens." : "Done.");
  } catch (e) {
    if (e.name === "AbortError") { reply.stats.finish = "stopped"; status("Stopped."); }
    else { reply.stats.finish = "error"; reply.error = String(e.message || e); status(reply.error, "crit"); }
  }

  clearTimeout(timer);
  clearInterval(livePollTimer);
  clearInterval(tickTimer);
  if (thinkStart != null) reply.stats.think_s = ((thinkEnd ?? performance.now()) - thinkStart) / 1000;
  if (timings) {
    const st = reply.stats;
    if (timings.predicted_per_second && (st.completion ?? timings.predicted_n) > 1) st.tok_s = timings.predicted_per_second;
    if (timings.cache_n != null) { st.cached ??= timings.cache_n; if (timings.prompt_per_second) st.prefill_tok_s = timings.prompt_per_second; }
    else if (st.cached != null && timings.prompt_ms > 0 && timings.prompt_n > st.cached) st.prefill_tok_s = ((timings.prompt_n - st.cached) * 1000) / timings.prompt_ms;
  }
  ctl = null;
  busy(false);
  paint(v, reply);
  scroll();
  updateLifePill();
  announce(reply.error ? "The reply failed" : reply.stats.finish === "stopped" ? "Stopped" : "Reply finished");
  lastReplyPanel(reply);
  save();
  renderChatList();
  $("input").focus();

  // Pull server's exact cache/prefill record from /metrics/requests
  if (reply.stats.id && seq0 != null) {
    for (let k = 0; k < 5; k++) {
      try {
        const rr = await (await fetch(`/metrics/requests?after=${seq0}`, {cache: "no-store"})).json();
        const rec = (rr.requests || []).find((x) => x.id === reply.stats.id);
        if (rec) {
          Object.assign(reply.stats, {cached: rec.cached_tokens, from: rec.from, prefill_tok_s: rec.prefill_tok_s || reply.stats.prefill_tok_s});
          reply.stats.prompt ??= rec.prompt_tokens;
          reply.stats.completion ??= rec.generated;
          if (!reply.stats.tok_s && rec.generated > 1) reply.stats.tok_s = rec.decode_tok_s;
          paint(v, reply);
          if (activeChat()[activeChat().length - 1] === reply) lastReplyPanel(reply);
          save();
          break;
        }
      } catch (_) { break; }
      await new Promise((res) => setTimeout(res, 200));
    }
  }
}

// ---- images: file picker, drag-and-drop, paste, clean re-indexing (P7)
function clearPending() { pending = []; $("pending").replaceChildren(); $("pending").hidden = true; }
function renderPending() {
  const box = $("pending");
  box.replaceChildren(...pending.map((item, idx) => {
    const wrap = mk("div", "thumb");
    const img = mk("img"); img.src = item.url; img.alt = `Staged image ${idx + 1}`;
    const btn = mk("button"); btn.type = "button";
    btn.setAttribute("aria-label", `Remove image ${idx + 1}`);
    btn.dataset.tip = "Remove image";
    btn.append(icon("x", "i xs"));
    btn.onclick = () => {
      pending.splice(idx, 1);
      renderPending();
      $("input").focus();
    };
    const meta = mk("span", null, item.label || `Image ${idx + 1}`);
    wrap.append(img, btn, meta);
    return wrap;
  }));
  box.hidden = !pending.length;
}
function addImageFile(file) {
  if (!serverInfo.vision) {
    status("Image input is disabled on this server (no vision encoder loaded).", "warn");
    return;
  }
  if (!file || !file.type.startsWith("image/")) return;
  const rd = new FileReader();
  rd.onload = () => {
    const url = String(rd.result || "");
    if (!url.startsWith("data:image/")) return;
    const kb = Math.max(1, Math.round(file.size / 1024));
    const entry = {url, label: `${kb} KB`};
    pending.push(entry);
    renderPending();
    const probe = new Image();
    probe.onload = () => { entry.label = `${probe.naturalWidth}×${probe.naturalHeight} · ${kb} KB`; renderPending(); };
    probe.src = url;
  };
  rd.readAsDataURL(file);
}

$("attach-btn").onclick = () => { if (serverInfo.vision) $("file-input").click(); };
$("file-input").onchange = () => {
  for (const f of $("file-input").files || []) addImageFile(f);
  $("file-input").value = "";
};
$("input").onpaste = (e) => {
  const items = e.clipboardData ? e.clipboardData.items : [];
  for (const it of items) {
    if (!it.type.startsWith("image/")) continue;
    const f = it.getAsFile();
    if (!f) continue;
    e.preventDefault();
    addImageFile(f);
  }
};
const composerEl = $("form");
composerEl.addEventListener("dragover", (e) => {
  if ([...(e.dataTransfer ? e.dataTransfer.types : [])].includes("Files")) {
    e.preventDefault();
    composerEl.classList.add("drag-over");
  }
});
composerEl.addEventListener("dragleave", (e) => {
  if (!composerEl.contains(e.relatedTarget)) composerEl.classList.remove("drag-over");
});
composerEl.addEventListener("drop", (e) => {
  composerEl.classList.remove("drag-over");
  const files = [...(e.dataTransfer ? e.dataTransfer.files : [])].filter((f) => f.type.startsWith("image/"));
  if (!files.length) return;
  e.preventDefault();
  for (const f of files) addImageFile(f);
});

// ---- auto-growing composer & keyboard shortcuts
function autoGrow() {
  const ta = $("input");
  ta.style.height = "auto";
  ta.style.height = Math.min(Math.max(ta.scrollHeight, 68), Math.round(innerHeight * 0.45)) + "px";
}
$("input").addEventListener("input", () => { autoGrow(); updateContextBar(); });
$("form").onsubmit = (e) => { e.preventDefault(); send(); };
$("input").onkeydown = (e) => {
  if (e.isComposing || e.keyCode === 229) return;
  if ((e.ctrlKey || e.metaKey) && e.key === "Enter") { e.preventDefault(); send(); return; }
  if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); send(); }
};
document.addEventListener("keydown", (e) => {
  if (e.key !== "Escape") return;
  if (ctl) { e.preventDefault(); ctl.abort(); }
  else if (editingIdx != null) { e.preventDefault(); editingIdx = null; redraw(); }
});

$("stop").onclick = () => { if (ctl) ctl.abort(); };
$("clear").onclick = newConv;
$("toggle-chats").onclick = () => {
  const card = $("chats-card");
  card.hidden = !card.hidden;
  $("toggle-chats").setAttribute("aria-expanded", String(!card.hidden));
};
$("chat-search").oninput = renderChatList;
$("export-json").onclick = exportJson;
$("export-md").onclick = exportMarkdown;
$("import-btn").onclick = () => $("import-input").click();
$("import-input").onchange = () => {
  const f = ($("import-input").files || [])[0];
  if (f) importJsonFile(f);
  $("import-input").value = "";
};
$("reset-settings").onclick = () => {
  if (ctl) return;
  applySettings(emptySettings());
  save();
  updateContextBar();
  status("Sampling settings reset to server defaults.");
};
for (const f of FIELDS) {
  const el = $(f);
  if (!el) continue;
  el.onchange = () => { save(); updateContextBar(); };
  el.oninput = () => { saveDebounced(); if (f === "system") updateContextBar(); };
}
addEventListener("beforeunload", (e) => { if (ctl) e.preventDefault(); });

// ---- server discovery & lifecycle polling (/props, /v1/models, /metrics/live)
function updateLifePill() {
  if (ctl) return;
  if (serverInfo.offline) pill("error", "Offline");
  else if (serverInfo.life === "loading") pill("loading", "Loading model");
  else if (serverInfo.life === "draining") pill("draining", "Draining");
  else if (serverInfo.life === "failed") pill("error", "Engine failed");
  else pill("idle", "Ready");
}

function updateLifeBanner() {
  const banner = $("life-banner"), msg = $("life-msg");
  const abnormal = serverInfo.offline || (serverInfo.life && serverInfo.life !== "ready");
  if (!abnormal) {
    banner.hidden = true;
    lifeDismissed = false;
    clearTimeout(lifeTimer); lifeTimer = 0;
    updateLifePill();
    return;
  }
  updateLifePill();
  if (!lifeDismissed) {
    banner.hidden = false;
    if (serverInfo.offline) {
      banner.dataset.level = "crit";
      msg.textContent = "Server is unreachable. Retrying automatically…";
    } else if (serverInfo.life === "loading") {
      delete banner.dataset.level;
      msg.textContent = "Server is loading the model — requests will be admitted as soon as it is ready.";
    } else if (serverInfo.life === "draining") {
      delete banner.dataset.level;
      msg.textContent = "Server is draining and not admitting new requests.";
    } else {
      banner.dataset.level = "crit";
      msg.textContent = serverInfo.lifeError ? `Engine failed: ${serverInfo.lifeError}` : "Engine failed to start.";
    }
  }
  if (!lifeTimer && !document.hidden) {
    lifeTimer = setTimeout(() => { lifeTimer = 0; checkLife(); }, 2000);
  }
}

async function checkLife() {
  try {
    const r = await fetch("/metrics/live", {cache: "no-store", signal: AbortSignal.timeout(5000)});
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    const m = await r.json();
    serverInfo.offline = false;
    applyMetricsInfo(m);
  } catch (_) {
    serverInfo.offline = true;
  }
  updateLifeBanner();
}

function applyMetricsInfo(m) {
  const eng = (m && m.engine) || {};
  const id = identity(m);
  if (id.build) $("brand").title = id.build;
  if (eng.life) serverInfo.life = eng.life;
  serverInfo.lifeError = eng.life_error || "";
  if (eng.max_context) serverInfo.ctx = eng.max_context;
  if (typeof eng.images === "boolean") serverInfo.vision = serverInfo.vision || eng.images;
  serverInfo.ablate = !!eng.ablate;
  serverInfo.ablateDefault = eng.ablate_default ?? null;
  const abWrap = $("ablate-wrap");
  abWrap.hidden = !serverInfo.ablate;
  if (serverInfo.ablate) {
    const defOpt = $("ablate").options[0];
    if (defOpt) defOpt.textContent = serverInfo.ablateDefault == null ? "default" : serverInfo.ablateDefault ? "default (on)" : "default (off)";
  }
  syncVisionUi();
  updateContextBar();
}

function syncVisionUi() {
  $("attach-btn").hidden = !serverInfo.vision;
  $("input").placeholder = serverInfo.vision
    ? "Message the model · attach, drop, or paste an image"
    : "Message the model";
}

function applyPropsInfo(p) {
  if (!p) return;
  const dgs = p.default_generation_settings || {};
  const params = dgs.params || {};
  if (dgs.n_ctx) serverInfo.ctx = dgs.n_ctx;
  if (p.modalities && typeof p.modalities.vision === "boolean") serverInfo.vision = p.modalities.vision;
  serverInfo.isQwen = /qwen/i.test(String(params.chat_format || p.model_alias || ""));
  $("reasoning-budget-wrap").hidden = !serverInfo.isQwen;
  serverInfo.defaults = params;

  const setPh = (id, v) => { const el = $(id); if (el && v != null && v !== "") el.placeholder = `default (${v})`; };
  setPh("temperature", params.temperature);
  setPh("top_p", params.top_p);
  if (params.top_k > 0) setPh("top_k", params.top_k);
  if (params.max_tokens > 0) setPh("max_tokens", params.max_tokens);

  const bits = [];
  if (params.temperature != null) bits.push(`temperature ${params.temperature}`);
  if (params.top_p != null) bits.push(`top_p ${params.top_p}`);
  if (params.top_k > 0) bits.push(`top_k ${params.top_k}`);
  if (params.max_tokens > 0) bits.push(`max_tokens ${nf(params.max_tokens)}`);
  $("defaults-hint").textContent = (bits.length ? `Server defaults: ${bits.join(", ")}. ` : "")
    + "Thinking sends reasoning_effort (high / medium / low / none)."
    + (serverInfo.isQwen ? " reasoning_budget sets Qwen's reasoning_budget_tokens (0 = off)." : "");
  syncVisionUi();
  updateContextBar();
}

$("life-retry").onclick = () => { lifeDismissed = false; checkLife(); };
$("life-dismiss").onclick = () => { lifeDismissed = true; $("life-banner").hidden = true; };

async function discoverServer() {
  const [modelsRes, propsRes, liveRes] = await Promise.allSettled([
    fetch("/v1/models", {cache: "no-store"}).then((r) => (r.ok ? r.json() : null)),
    fetch("/props", {cache: "no-store"}).then((r) => (r.ok ? r.json() : null)),
    fetch("/metrics/live", {cache: "no-store"}).then((r) => (r.ok ? r.json() : null)),
  ]);

  if (modelsRes.status === "fulfilled" && modelsRes.value) {
    const d = (modelsRes.value.data || [])[0];
    if (d && d.id) {
      serverInfo.modelId = d.id;
      if (d.context_length) serverInfo.ctx = d.context_length;
      const id = identity({engine: {model: d.id, max_context: d.context_length || serverInfo.ctx}});
      $("model").textContent = id.model + (id.quant ? ` · ${id.quant}` : "");
      if (d.context_length) { $("ctx").textContent = `${id.ctxShort} context`; $("ctx").hidden = false; }
      $("endpoint").textContent = `${d.id} · /v1/chat/completions, streamed`;
    }
  }
  if (propsRes.status === "fulfilled" && propsRes.value) applyPropsInfo(propsRes.value);
  if (liveRes.status === "fulfilled" && liveRes.value) {
    serverInfo.offline = false;
    applyMetricsInfo(liveRes.value);
  } else if (modelsRes.status === "rejected" && propsRes.status === "rejected") {
    serverInfo.offline = true;
  }
  updateLifeBanner();
}

load();
redraw();
discoverServer();
$("input").focus();
