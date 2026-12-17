---
version: 1
slug: "index-html"
primary_target: "index.html"
related_targets: ["app.js","core.js","playground.js","../playground.html"]
---

# Surface: the Luma dashboard (`/`)

Mode: Operate. The operator runs the server alone and keeps the page open beside their agents. Job: a glance
answers whether it is generating, how fast, and whether anything is wrong. Tuning sessions find every reading on the
same page. Constraints: the same `/metrics/*` API for DeepSeek and Qwen; every reading of the previous page kept;
assets embedded in the binary, no external requests; the Darkmatter tokens.

## Direction contract

THESIS: the request in progress, drawn on its own last 60 seconds, owns the first screen. It refuses the
category default of two equal status cards side by side.

OWN-WORLD: Darkmatter, dark mode. Near-black ground with bordered 16 px cards, everything set in Geist Mono with
tabular numerals, an orange primary for the one action, and teal pills marking where you are. Decode and GPU are
teal, prefill is orange, CPU is sand, file and idle are grey; amber and red appear only for health problems. Luma's
mark sits beside the engine name.

STORY: the operator sees the live speed, its trend and progress, and the health problems with their thresholds.
Then the session's numbers and the budget of a token. Then they scroll, or jump with the pills, to the details.

FIRST VIEWPORT: a sticky bar holds the mark, "Luma / model · context", the section pills, the state pill and
Playground. Below it, the live tile (7 of 12 columns) shows the badge, the label, a 60 px speed figure, chips and a
progress bar over a full-bleed 60-second area chart marked at the request's start. Health takes the other 5 columns.
Under them come four KPI cards and the full-width decode budget.

FORM: the board (one page, a bento first screen, sections below). It was candidate 4 of 7 in the ranked list and
the dealt lead, and was chosen. seed:2f827e835e1719c8

COMPANION: the playground (`/playground`, served by the same `luma-server` for both models) lives in this world: the
same sticky bar (the pills read Dashboard / Playground), cards, badges and buttons, and each reply ends with its
numbers in the live tile's chips. Its turns read as a log, not chat bubbles.

FINISH: unreviewed and undocumented is unfinished; this build ends with the finish review, the verdict, DESIGN.md, and every shipping raster carrying its provenance
