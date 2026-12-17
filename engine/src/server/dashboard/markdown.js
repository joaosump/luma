// Safe DOM-built Markdown renderer for Luma playground.
// STRICT INVARIANT: ZERO raw HTML parsing or injection.
// Every node is created with document.createElement + textContent / createTextNode.
// Links [label](url) allow ONLY http: and https: protocols and always set target="_blank" rel="noopener noreferrer".

const mk = (tag, cls, text) => {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text != null) e.textContent = text;
  return e;
};

export function safeUrl(raw) {
  if (!raw || typeof raw !== "string") return null;
  const s = raw.trim();
  if (!s) return null;
  try {
    const u = new URL(s);
    if (u.protocol === "http:" || u.protocol === "https:") return u.href;
  } catch (_) { /* reject invalid or relative-without-base URLs */ }
  return null;
}

// ---- Block parser
const FENCE_OPEN = /^ {0,3}(`{3,}|~{3,})\s*([\w+#.-]*).*$/;
const HEADING = /^ {0,3}(#{1,4})\s+(.+?)\s*#*\s*$/;
const HR = /^ {0,3}([-*_])(?:\s*\1){2,}\s*$/;
const QUOTE = /^ {0,3}>\s?(.*)$/;
const UL_ITEM = /^(\s*)[-*+]\s+(.*)$/;
const OL_ITEM = /^(\s*)(\d+)\.\s+(.*)$/;
const TABLE_SEP = /^\s*\|?(?:\s*:?-{3,}:?\s*\|)+\s*:?-{3,}:?\s*\|?\s*$/;

function splitTableRow(line) {
  let s = line.trim();
  if (s.startsWith("|")) s = s.slice(1);
  if (s.endsWith("|")) s = s.slice(0, -1);
  const cells = [];
  let cur = "", esc = false;
  for (let i = 0; i < s.length; i++) {
    const ch = s[i];
    if (esc) { cur += ch; esc = false; continue; }
    if (ch === "\\") { esc = true; continue; }
    if (ch === "|") { cells.push(cur.trim()); cur = ""; continue; }
    cur += ch;
  }
  cells.push(cur.trim());
  return cells;
}

function tableAligns(sepLine) {
  return splitTableRow(sepLine).map((c) => {
    const t = c.trim();
    const l = t.startsWith(":"), r = t.endsWith(":");
    return l && r ? "center" : r ? "right" : "left";
  });
}

function isBlockStart(lines, i) {
  const line = lines[i];
  if (!line.trim()) return true;
  if (FENCE_OPEN.test(line) || HEADING.test(line) || HR.test(line) || QUOTE.test(line)) return true;
  if (UL_ITEM.test(line) || OL_ITEM.test(line)) return true;
  if (i + 1 < lines.length && line.includes("|") && TABLE_SEP.test(lines[i + 1])) return true;
  return false;
}

export function parseBlocks(raw) {
  const text = String(raw || "").replace(/\r\n?/g, "\n");
  if (!text) return [];
  const lines = text.split("\n");
  const blocks = [];
  let i = 0;

  while (i < lines.length) {
    const line = lines[i];
    if (!line.trim()) { i++; continue; }

    // 1. Fenced code block (matching char ` or ~ and closing length >= opening length)
    const fm = FENCE_OPEN.exec(line);
    if (fm) {
      const fChar = fm[1][0], fLen = fm[1].length, lang = fm[2] || "";
      const closeRe = new RegExp(`^ {0,3}${fChar === "`" ? "`" : "~"}{${fLen},}\\s*$`);
      const codeLines = [];
      let closed = false;
      i++;
      while (i < lines.length) {
        if (closeRe.test(lines[i])) { closed = true; i++; break; }
        codeLines.push(lines[i]);
        i++;
      }
      blocks.push({type: "code", lang, code: codeLines.join("\n"), open: !closed, lines: codeLines.length});
      continue;
    }

    // 2. Horizontal rule (check before list since --- / *** can resemble bullets)
    if (HR.test(line)) {
      blocks.push({type: "hr"});
      i++;
      continue;
    }

    // 3. Heading (# - ####)
    const hm = HEADING.exec(line);
    if (hm) {
      blocks.push({type: "heading", level: hm[1].length, text: hm[2]});
      i++;
      continue;
    }

    // 4. Blockquote
    if (QUOTE.test(line)) {
      const qLines = [];
      while (i < lines.length) {
        const qm = QUOTE.exec(lines[i]);
        if (!qm) break;
        qLines.push(qm[1]);
        i++;
      }
      blocks.push({type: "quote", text: qLines.join("\n")});
      continue;
    }

    // 5. GFM Table
    if (i + 1 < lines.length && line.includes("|") && TABLE_SEP.test(lines[i + 1])) {
      const headers = splitTableRow(line);
      const aligns = tableAligns(lines[i + 1]);
      const rows = [];
      i += 2;
      while (i < lines.length && lines[i].trim() && lines[i].includes("|")) {
        rows.push(splitTableRow(lines[i]));
        i++;
      }
      blocks.push({type: "table", headers, aligns, rows});
      continue;
    }

    // 6. Unordered or Ordered List (with basic nesting by indent)
    const ulm = UL_ITEM.exec(line);
    const olm = !ulm ? OL_ITEM.exec(line) : null;
    if (ulm || olm) {
      const ordered = !!olm;
      const items = [];
      while (i < lines.length) {
        const cur = lines[i];
        if (!cur.trim()) break;
        const m = ordered ? OL_ITEM.exec(cur) : UL_ITEM.exec(cur);
        if (m) {
          items.push({indent: m[1].replace(/\t/g, "  ").length, text: ordered ? m[3] : m[2], ordered});
          i++;
          continue;
        }
        // allow nested item of opposite list kind when indented
        const other = ordered ? UL_ITEM.exec(cur) : OL_ITEM.exec(cur);
        if (other && other[1].replace(/\t/g, "  ").length > (items[0] ? items[0].indent : 0)) {
          items.push({indent: other[1].replace(/\t/g, "  ").length, text: ordered ? other[2] : other[3], ordered: !ordered});
          i++;
          continue;
        }
        // continuation line indented under previous item
        if (/^\s{2,}/.test(cur) && items.length) {
          items[items.length - 1].text += "\n" + cur.trim();
          i++;
          continue;
        }
        break;
      }
      blocks.push({type: "list", ordered, items});
      continue;
    }

    // 7. Paragraph
    const pLines = [line];
    i++;
    while (i < lines.length && !isBlockStart(lines, i)) {
      pLines.push(lines[i]);
      i++;
    }
    blocks.push({type: "p", text: pLines.join("\n")});
  }

  return blocks;
}

// ---- Inline tokenizer (strictly DOM-built, zero HTML parsing)
export function appendInline(parent, text, depth = 0) {
  const s = String(text || "");
  if (!s) return;
  if (depth > 4) { parent.append(document.createTextNode(s)); return; }

  let i = 0, plain = "";
  const flushPlain = () => { if (plain) { parent.append(document.createTextNode(plain)); plain = ""; } };

  while (i < s.length) {
    const ch = s[i];

    // 1. Inline code (`...` or ``...``)
    if (ch === "`") {
      let tickLen = 1;
      while (s[i + tickLen] === "`") tickLen++;
      const delim = "`".repeat(tickLen);
      const end = s.indexOf(delim, i + tickLen);
      if (end > i + tickLen) {
        let content = s.slice(i + tickLen, end);
        if (content.includes("\n")) { plain += ch; i++; continue; }
        if (tickLen > 1 && content.startsWith(" ") && content.endsWith(" ") && content.trim()) content = content.slice(1, -1);
        flushPlain();
        parent.append(mk("code", null, content));
        i = end + tickLen;
        continue;
      }
    }

    // 2. Link [label](url)
    if (ch === "[") {
      const closeBracket = s.indexOf("]", i + 1);
      if (closeBracket > i + 1 && s[closeBracket + 1] === "(") {
        // scan matching ) allowing one level of balanced parentheses in URLs (e.g., Wikipedia)
        let pDepth = 1, j = closeBracket + 2;
        while (j < s.length && pDepth > 0) {
          if (s[j] === "(") pDepth++;
          else if (s[j] === ")") pDepth--;
          else if (s[j] === "\n") break;
          if (pDepth > 0) j++;
        }
        if (pDepth === 0 && j > closeBracket + 2) {
          const label = s.slice(i + 1, closeBracket);
          const rawUrl = s.slice(closeBracket + 2, j);
          const href = safeUrl(rawUrl);
          if (href) {
            flushPlain();
            const a = mk("a");
            a.href = href;
            a.target = "_blank";
            a.rel = "noopener noreferrer";
            appendInline(a, label, depth + 1);
            parent.append(a);
          } else {
            // disallowed protocol (javascript:, data:, vbscript:, etc.) -> literal plain text
            plain += s.slice(i, j + 1);
          }
          i = j + 1;
          continue;
        }
      }
    }

    // 3. Bold **...**
    if (ch === "*" && s[i + 1] === "*") {
      const end = s.indexOf("**", i + 2);
      if (end > i + 2) {
        const inner = s.slice(i + 2, end);
        if (inner.trim() && !inner.startsWith(" ") && !inner.endsWith(" ")) {
          flushPlain();
          const st = mk("strong");
          appendInline(st, inner, depth + 1);
          parent.append(st);
          i = end + 2;
          continue;
        }
      }
    }

    // 4. Strikethrough ~~...~~
    if (ch === "~" && s[i + 1] === "~") {
      const end = s.indexOf("~~", i + 2);
      if (end > i + 2) {
        const inner = s.slice(i + 2, end);
        if (inner.trim()) {
          flushPlain();
          const del = mk("del");
          appendInline(del, inner, depth + 1);
          parent.append(del);
          i = end + 2;
          continue;
        }
      }
    }

    // 5. Italic *...* or _..._ (word-boundary safe for _)
    if (ch === "*" || ch === "_") {
      const prev = i > 0 ? s[i - 1] : " ";
      const okOpen = ch === "*" ? s[i + 1] !== "*" && s[i + 1] !== " " : !/[A-Za-z0-9]/.test(prev) && s[i + 1] !== "_" && s[i + 1] !== " ";
      if (okOpen) {
        let end = -1, scan = i + 1;
        while (scan < s.length) {
          const idx = s.indexOf(ch, scan);
          if (idx < 0) break;
          if (s[idx - 1] !== " " && (ch === "*" || !/[A-Za-z0-9]/.test(s[idx + 1] || " "))) {
            end = idx;
            break;
          }
          scan = idx + 1;
        }
        if (end > i + 1) {
          const inner = s.slice(i + 1, end);
          if (!inner.includes("\n")) {
            flushPlain();
            const em = mk("em");
            appendInline(em, inner, depth + 1);
            parent.append(em);
            i = end + 1;
            continue;
          }
        }
      }
    }

    plain += ch;
    i++;
  }
  flushPlain();
}

// ---- DOM builders per block
function buildList(items, defaultOrdered) {
  const root = mk(defaultOrdered ? "ol" : "ul");
  const baseIndent = items.length ? items[0].indent : 0;
  const stack = [{el: root, indent: baseIndent}];

  for (const it of items) {
    while (stack.length > 1 && it.indent < stack[stack.length - 1].indent) stack.pop();
    if (it.indent > stack[stack.length - 1].indent && stack[stack.length - 1].el.lastElementChild) {
      const sub = mk(it.ordered ? "ol" : "ul");
      stack[stack.length - 1].el.lastElementChild.append(sub);
      stack.push({el: sub, indent: it.indent});
    }
    const li = mk("li");
    appendInline(li, it.text);
    stack[stack.length - 1].el.append(li);
  }
  return root;
}

function buildCodeBlock(b, makeCopyButton) {
  const f = mk("figure", "code");
  const head = mk("div", "code-head");
  const langSpan = mk("span", "code-lang", b.lang || "code");
  const metaSpan = mk("span", "code-meta", `${b.lines} line${b.lines === 1 ? "" : "s"}`);
  const pre = mk("pre");
  const code = mk("code", null, b.code);
  f._codeEl = code;
  f._metaEl = metaSpan;
  f._langEl = langSpan;
  f._getCode = () => f._codeText;
  f._codeText = b.code;
  head.append(langSpan, metaSpan);
  if (makeCopyButton) head.append(makeCopyButton(() => f._codeText, "Copy code", true));
  if (b.open) f.dataset.open = "";
  pre.append(code);
  f.append(head, pre);
  return f;
}

function buildBlock(b, opts) {
  switch (b.type) {
    case "code":
      return buildCodeBlock(b, opts.makeCopyButton);
    case "heading": {
      const h = mk(`h${Math.min(4, Math.max(1, b.level))}`);
      appendInline(h, b.text);
      return h;
    }
    case "hr":
      return mk("hr");
    case "quote": {
      const q = mk("blockquote");
      for (const para of b.text.split(/\n{2,}/)) {
        const p = mk("p");
        appendInline(p, para);
        q.append(p);
      }
      return q;
    }
    case "table": {
      const wrap = mk("div", "table-wrap md-table-wrap");
      const tbl = mk("table", "table md-table");
      const thead = mk("thead"), trH = mk("tr");
      b.headers.forEach((cell, ci) => {
        const th = mk("th");
        if (b.aligns[ci]) th.style.textAlign = b.aligns[ci];
        appendInline(th, cell);
        trH.append(th);
      });
      thead.append(trH);
      const tbody = mk("tbody");
      for (const row of b.rows) {
        const tr = mk("tr");
        const cols = Math.max(b.headers.length, row.length);
        for (let ci = 0; ci < cols; ci++) {
          const td = mk("td");
          if (b.aligns[ci]) td.style.textAlign = b.aligns[ci];
          appendInline(td, row[ci] || "");
          tr.append(td);
        }
        tbody.append(tr);
      }
      tbl.append(thead, tbody);
      wrap.append(tbl);
      return wrap;
    }
    case "list":
      return buildList(b.items, b.ordered);
    case "p":
    default: {
      const p = mk("p");
      appendInline(p, b.text);
      return p;
    }
  }
}

function blockSig(b) {
  if (b.type === "code") return `code|${b.open ? 1 : 0}|${b.lang}|${b.code}`;
  if (b.type === "p") return `p|${b.text}`;
  if (b.type === "heading") return `h${b.level}|${b.text}`;
  if (b.type === "hr") return "hr";
  if (b.type === "quote") return `q|${b.text}`;
  return `${b.type}|${JSON.stringify(b)}`;
}

// ---- Incremental block reconciliation: completed earlier blocks stay untouched in DOM
export function renderMarkdown(el, text, opts = {}) {
  const s = String(text || "");
  if (el._mdText === s) return;
  el._mdText = s;
  el.hidden = !s;
  if (!s) {
    el._mdBlocks = [];
    el.replaceChildren();
    return;
  }

  const nextBlocks = parseBlocks(s);
  const prev = el._mdBlocks || [];

  // Keep identical prefix blocks completely untouched
  let i = 0;
  while (i < prev.length && i < nextBlocks.length && prev[i].sig === blockSig(nextBlocks[i])) i++;

  // Remove any excess trailing nodes past nextBlocks.length
  while (prev.length > nextBlocks.length) {
    const popped = prev.pop();
    if (popped && popped.node.parentNode === el) popped.node.remove();
  }

  // Update or append from index i onward
  for (; i < nextBlocks.length; i++) {
    const b = nextBlocks[i];
    const sig = blockSig(b);
    const existing = prev[i];

    // Fast-path: update a streaming code block in place to preserve horizontal scroll & Copy button state
    if (existing && existing.type === "code" && b.type === "code" && existing.node._codeEl) {
      const f = existing.node;
      f._codeText = b.code;
      if (f._codeEl.textContent !== b.code) f._codeEl.textContent = b.code;
      const meta = `${b.lines} line${b.lines === 1 ? "" : "s"}`;
      if (f._metaEl.textContent !== meta) f._metaEl.textContent = meta;
      const lang = b.lang || "code";
      if (f._langEl.textContent !== lang) f._langEl.textContent = lang;
      if (b.open) f.dataset.open = "";
      else delete f.dataset.open;
      existing.sig = sig;
      continue;
    }

    const node = buildBlock(b, opts);
    if (existing && existing.node.parentNode === el) {
      el.replaceChild(node, existing.node);
      prev[i] = {type: b.type, sig, node};
    } else {
      el.append(node);
      prev[i] = {type: b.type, sig, node};
    }
  }
  el._mdBlocks = prev;
}
