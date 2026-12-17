//! Speculative decoding for qwen4exp with the MTP drafter (crate::qwen_mtp): Strata v0.2.12's round, on Luma.
//!
//! A round: the drafter proposes `d_0 ..` from the main model's final residual rows of the last window; the window
//! `[x, d_0 .. d_{T-2}]` (x = the last emitted token) goes through the main model in one T-row verify forward at
//! positions `p .. p+T-1`; row t's pick (greedy, or Strata's sampler chain with the draw keyed by the row's position,
//! counter p + t) is the token at p + t + 1; the longest prefix with `d_t == pick_t` is accepted (exact match, so the
//! text equals non-speculative decoding with the same sampling: greedy or seed), `commit(a + 1)` keeps those
//! positions, and `pick_0 .. pick_a` are emitted (`pick_a` = the bonus / correction token, the next window's x).
//!
//! Window rule (Strata `choose_window`): `--spec-min-p`, the leading drafts whose probability is >= min_p; or
//! `STRATA_SPEC_COST=1` (SpecCfg::cost, `CostPolicy`), the window of the best expected tokens per ms of measured round
//! time. Either way at most `max_drafts`, and no more than the target's window allows. Under sampling the drafter
//! samples with the target's chain and the uniform of the row that will verify its draft (Strata `--coupled-draft`),
//! which raises agreement without changing the text.
use super::dflash2::DFlash2;
use super::gpu::QwenGpu;
use crate::gpu::Gpu;
use crate::qwen_mtp::{HCD, Picker, QwenMtp, Sampling};
use anyhow::{Result, ensure};
use std::collections::HashMap;
use std::time::Instant;

/// QwenGpu::verify's window limit (1 + 7 drafts, Strata's F1 window)
pub const MAX_WINDOW: usize = super::gpu::MAXT;

/// a resumed context's tail of at most this many tokens goes through verify windows, not the batched prefill: its fixed
/// cost (a host round trip per layer, the tier parked and its regions in the prefill buffers emptied) is larger. A
/// thinking budget's wrap-up is 19 tokens: 140 ms by the prefill against 128 by windows with the tier off (q241a). A
/// tail whose prefill the target forces (`Target::prefill_forced`) takes the prefill at any length.
pub const WINDOWS_MAX: usize = 32;

/// A batched prefill stopped between chunks because its caller's `keep` said so: the target holds the chunks done
/// (positions up to its `pos()`, a prefix of the context), and the drafter their cells.
#[derive(Debug)]
pub struct Cancelled;

impl std::fmt::Display for Cancelled {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("prefill stopped between chunks")
    }
}

impl std::error::Error for Cancelled {}

/// What the round needs from the main model (implemented by `QwenGpu`).
pub trait Target {
    fn gpu(&self) -> &Gpu;
    fn n_vocab(&self) -> usize;
    /// final residual width (`hc * dim`: 10240 for Qwen3.8, 8192 for Qwen4-35B)
    fn hcd(&self) -> usize {
        HCD
    }
    /// the next position to be filled
    fn pos(&self) -> usize;
    /// the most tokens one verify window takes
    fn max_window(&self) -> usize;
    /// the most tokens the next verify window may take (<= max_window): the adaptive tier's boundaries can limit it
    fn window_cap(&self) -> usize {
        self.max_window()
    }
    /// tokens at positions pos() .. pos() + T through every layer; logits and final residuals of all T rows on the
    /// device; nothing committed yet
    fn verify(&mut self, toks: &[u32]) -> Result<()>;
    /// keep the first n positions of the last verify (pos() advances by n)
    fn commit(&mut self, n: usize) -> Result<()>;
    /// device [T][vocab] f32 logits of the last verify
    fn logits_dev(&self) -> u64;
    /// device [T][4][2560] f32 final residual (after the last layer, before the output mixer) of the last verify
    fn final_res(&self) -> u64;
    /// (CPU expert picks, CPU busy seconds) so far, for the decode breakdown (None: no CPU experts)
    fn cpu_experts(&self) -> Option<(u64, f64)> {
        None
    }
    /// Batched prefill of the whole prompt (positions pos() ..), if the target has one: `on_chunk(gpu, rows, p0, n)`
    /// gets each chunk's final residual rows [n][4][2560] on the device; afterwards, with `head`, logits_dev() row 0
    /// holds the last token's logits and final_res() row 0 its residual (without: neither is written). Ok(false): no
    /// batched prefill (verify windows instead).
    fn prefill(&mut self, _toks: &[u32], _head: bool, _on_chunk: &mut dyn FnMut(&Gpu, u64, usize, usize) -> Result<()>) -> Result<bool> {
        Ok(false)
    }
    /// whether positions [a, b) hold image rows (qwen::image), which only the batched prefill feeds
    fn image_cells_in(&self, _a: usize, _b: usize) -> bool {
        false
    }
    /// whether the next feed must take the batched prefill at any length (a prefix cache's resume continuing a cold
    /// prefill's chunks)
    fn prefill_forced(&self) -> bool {
        false
    }
    /// [qwen35b-dflash2] the target as a DFlash2 drafter's (None: no DFlash2 drafts on this target)
    fn df2_target(&self) -> Option<&dyn super::dflash2::DraftTarget> {
        None
    }
    /// [qwen35b-dflash2] the last batched prefill's positions in the drafter's prefill taps [from, end)
    fn dflash_prefill_taps(&self) -> (usize, usize) {
        (0, 0)
    }
}

impl Target for QwenGpu<'_> {
    fn gpu(&self) -> &Gpu {
        &self.g
    }
    fn n_vocab(&self) -> usize {
        self.c.vocab
    }
    fn hcd(&self) -> usize {
        self.c.hc * self.c.dim
    }
    fn pos(&self) -> usize {
        self.pos
    }
    fn max_window(&self) -> usize {
        MAX_WINDOW
    }
    fn window_cap(&self) -> usize {
        QwenGpu::window_cap(self).min(MAX_WINDOW)
    }
    fn verify(&mut self, toks: &[u32]) -> Result<()> {
        QwenGpu::verify(self, toks)
    }
    fn commit(&mut self, n: usize) -> Result<()> {
        QwenGpu::commit(self, n)
    }
    fn logits_dev(&self) -> u64 {
        QwenGpu::logits_dev(self)
    }
    fn final_res(&self) -> u64 {
        QwenGpu::final_res(self)
    }
    fn cpu_experts(&self) -> Option<(u64, f64)> {
        self.expert_stats().map(|s| (s.1, s.2))
    }
    fn prefill(&mut self, toks: &[u32], head: bool, on_chunk: &mut dyn FnMut(&Gpu, u64, usize, usize) -> Result<()>) -> Result<bool> {
        if !self.can_prefill() {
            return Ok(false);
        }
        let mode = if head {
            if std::env::var("QW_PF_DEV_LOGITS").is_ok_and(|v| v == "0") {
                super::gpu::prefill::LogitsMode::Last
            } else {
                super::gpu::prefill::LogitsMode::LastDevice
            }
        } else {
            super::gpu::prefill::LogitsMode::None
        };
        QwenGpu::prefill(self, toks, mode, on_chunk)?;
        Ok(true)
    }
    fn image_cells_in(&self, a: usize, b: usize) -> bool {
        QwenGpu::image_cells_in(self, a, b)
    }
    fn prefill_forced(&self) -> bool {
        self.long_prefill_forced()
    }
    fn df2_target(&self) -> Option<&dyn super::dflash2::DraftTarget> {
        self.df2_taps.is_some().then_some(self as &dyn super::dflash2::DraftTarget)
    }
    fn dflash_prefill_taps(&self) -> (usize, usize) {
        QwenGpu::dflash_prefill_taps(self)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct SpecCfg {
    /// drafts per round at most (the window is 1 + drafts, capped by the target)
    pub max_drafts: usize,
    /// Strata `--spec-min-p`: drafts are verified while their probability is >= min_p (F1: 0.70)
    pub min_p: f32,
    /// Strata `STRATA_SPEC_COST=1` instead of min_p (`CostPolicy`, Strata's DraftPolicy::keep_draft): the window whose
    /// expected tokens per ms of measured round time is best, drafting on while one or two more drafts could beat it
    pub cost: bool,
    /// the cost rule's starting round ms by window size (index T - 1; 0: not given) per context bucket (< 6K, < 24K,
    /// longer), worth 6 rounds each; the rounds' own times take over (Strata STRATA_SPEC_COST_TABLE)
    pub cost_seed: [[f32; MAX_WINDOW]; 3],
    /// synchronize after commit so `Stats::commit_s` is its own (otherwise the commit overlaps the next draft)
    pub prof: bool,
    /// prompt lookup (Strata's suffix drafter, on by default in its --serve): where the context's last tokens repeat
    /// earlier text (prompt + reply), the tokens that followed there are a draft; the policy (`CostPolicy::choose`)
    /// takes that window instead of the MTP's when its expected tokens per ms are better. Needs the cost rule's round
    /// times: with min_p windows they are measured too.
    pub lookup: bool,
}

impl Default for SpecCfg {
    fn default() -> SpecCfg {
        SpecCfg { max_drafts: 7, min_p: 0.70, cost: false, cost_seed: [[0.0; MAX_WINDOW]; 3], prof: false, lookup: false }
    }
}

impl SpecCfg {
    /// Luma's measured round ms by window size (draft + verify + pick, RTX 3090, 15 GiB of experts in VRAM, prompts of
    /// 209 and 3,845 tokens), the cost rule's start for contexts < 6K
    pub const COST_SEED: [f32; MAX_WINDOW] = [12.6, 15.3, 18.5, 21.5, 24.3, 27.5, 30.5, 33.5];
    /// [qwen35b-dflash2] the round ms by window size with DFlash2 drafts (the draft graph + verify + pick, RTX 5090,
    /// qwen35b on the 5.05 bpw quant, prompts of ~100 tokens), the cost rule's start for contexts < 6K
    pub const DF2_COST_SEED: [f32; MAX_WINDOW] = [4.6, 5.0, 5.4, 5.8, 6.2, 6.6, 7.0, 7.4];

    /// The window rule that measured fastest for the sampling mode (spec2 runs on the 209- and 3,845-token prompts):
    /// the cost rule for greedy and plain sampling; min_p 0.9 with a presence penalty (the drafter is not penalized,
    /// so its probabilities overstate the agreement and the cost rule's windows run long)
    pub fn auto(s: &Sampling) -> SpecCfg {
        let mut cost_seed = [[0.0; MAX_WINDOW]; 3];
        cost_seed[0] = Self::COST_SEED;
        if s.has_penalty() {
            SpecCfg { min_p: 0.9, cost_seed, ..SpecCfg::default() }
        } else {
            SpecCfg { cost: true, cost_seed, ..SpecCfg::default() }
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct Stats {
    pub rounds: usize,
    /// drafts the drafter made / that went into a window / that were accepted
    pub drafted: usize,
    pub verified: usize,
    pub accepted: usize,
    pub prompt_s: f64,
    pub decode_s: f64,
    pub draft_s: f64,
    /// verify forward + picks (synchronous: the picks come back to the host)
    pub verify_s: f64,
    /// commit (state replay) enqueue; with SpecCfg::prof also its GPU time
    pub commit_s: f64,
    /// rounds and accepted drafts per window size T (index T)
    pub windows: [usize; 9],
    pub win_acc: [usize; 9],
    /// verify + pick seconds per window size T
    pub win_verify_s: [f64; 9],
    /// CPU expert picks and busy seconds of the decode (after the prompt)
    pub cpu_picks: u64,
    pub cpu_busy_s: f64,
    /// rounds that verified a prompt-lookup window, and their accepted drafts
    pub lookup_rounds: usize,
    pub lookup_acc: usize,
    /// the cost rule's round ms by context bucket and window size (index T - 1) for the sizes this call measured, 0
    /// for the others: a server seeds its next request's rule with them (`SpecCfg::cost_seed`)
    pub cost_table: [[f32; MAX_WINDOW]; 3],
}

impl Stats {
    pub fn tokens_per_round(&self) -> f64 {
        (self.rounds + self.accepted) as f64 / self.rounds.max(1) as f64
    }
}

/// The cost rule (SpecCfg::cost): Strata v0.2.12's DraftPolicy (src/spec/draft_policy.cpp, MIT; its robust mode, the
/// MTP window's part: keep_draft, observe_probs, the round-cost table) ported. Round ms by window size and context
/// bucket (< 6K, < 24K, longer): a running mean for the first samples, then an EMA (0.1); a size not measured yet
/// scales from the measured ones by Strata's cost shape; a size's first round (its graph capture) and outliers past
/// twice the known cost are clamped. A draft of probability p holds with the measured rate of its eighth of [0, 1]
/// (decayed 0.995, the prior p worth 4 observations). With SpecCfg::lookup also DraftPolicy::choose / observe's
/// lookup part: the MTP windows' committed tokens by size (EMA 0.05) against a lookup window's 1 + q + .. + q^k, q the
/// acceptance of lookup drafts by match length (4 buckets, decayed 0.97, prior 0.75 / 0.88 / 0.93 / 0.96 worth 4).
struct CostPolicy {
    cost: [[f64; 9]; 3],
    n: [[f64; 9]; 3],
    bk: usize,
    pa_ok: [f64; 8],
    pa_n: [f64; 8],
    mtp_tok: [f64; 9],
    mtp_n: [f64; 9],
    lk_ok: [f64; 4],
    lk_bad: [f64; 4],
    /// [bucket][T]: measured by this policy (`observe`), not only seeded
    measured: [[bool; 9]; 3],
}

/// Strata's chain state: P(every draft so far holds), expected tokens, the best window's tokens per ms and rows
struct Chain {
    q: f64,
    e: f64,
    best_v: f64,
    best_rows: usize,
}

impl CostPolicy {
    const SHAPE: [f64; 9] = [0.0, 1.0, 1.35, 1.7, 2.05, 2.45, 2.85, 3.25, 3.6];
    const MARGIN: f64 = 0.03;
    const PRIOR_N: f64 = 4.0;
    const PROBES: f64 = 3.0;

    fn new(seed: &[[f32; MAX_WINDOW]; 3]) -> CostPolicy {
        let mut p = CostPolicy {
            cost: [[0.0; 9]; 3],
            n: [[0.0; 9]; 3],
            bk: 0,
            pa_ok: [0.0; 8],
            pa_n: [0.0; 8],
            mtp_tok: [0.0; 9],
            mtp_n: [0.0; 9],
            lk_ok: [0.0; 4],
            lk_bad: [0.0; 4],
            measured: [[false; 9]; 3],
        };
        for (b, row) in seed.iter().enumerate() {
            for (i, &ms) in row.iter().enumerate().filter(|x| *x.1 > 0.0) {
                (p.cost[b][i + 1], p.n[b][i + 1]) = (ms as f64, 6.0);
            }
        }
        p
    }

    fn set_context(&mut self, pos: usize) {
        let nb = if pos < 6000 { 0 } else if pos < 24000 { 1 } else { 2 };
        if nb == self.bk {
            return;
        }
        // nothing measured at this length yet: the nearest bucket with data is the prior (one sample's worth)
        let has = |p: &CostPolicy, b: usize| (1..9).any(|t| p.n[b][t] > 0.0);
        if !has(self, nb) {
            if let Some(src) = (1..3).flat_map(|d| [nb.wrapping_sub(d), nb + d]).find(|&s| s < 3 && has(self, s)) {
                for t in 1..9 {
                    if self.n[src][t] > 0.0 {
                        (self.cost[nb][t], self.n[nb][t]) = (self.cost[src][t], 1.0);
                    }
                }
            }
        }
        self.bk = nb;
    }

    fn cost_ms(&self, t: usize) -> f64 {
        let (c, n) = (&self.cost[self.bk], &self.n[self.bk]);
        if n[t] > 0.0 {
            return c[t];
        }
        let (mut num, mut den) = (0.0, 0.0);
        for u in (1..9).filter(|&u| n[u] > 0.0) {
            let w = n[u].min(20.0);
            num += w * c[u] * Self::SHAPE[t] / Self::SHAPE[u];
            den += w;
        }
        if den > 0.0 { num / den } else { Self::SHAPE[t] }
    }

    fn observe(&mut self, t: usize, ms: f64) {
        let known = self.cost_ms(t);
        let n = self.n[self.bk][t];
        let ms = if n == 0.0 {
            // a size's first round captures its graph: the guess from the other sizes stands in
            if (1..9).any(|u| self.n[self.bk][u] > 0.0) { known } else { ms }
        } else {
            ms.min(2.0 * known)
        };
        let alpha = (1.0 / (n + 1.0)).max(0.1);
        let c = &mut self.cost[self.bk][t];
        *c = if n > 0.0 { (1.0 - alpha) * *c + alpha * ms } else { ms };
        self.n[self.bk][t] += 1.0;
        self.measured[self.bk][t] = true;
    }

    /// the round ms of the sizes measured, by bucket and window size (index T - 1); 0 for the others
    fn table(&self) -> [[f32; MAX_WINDOW]; 3] {
        let mut out = [[0.0; MAX_WINDOW]; 3];
        for (b, row) in out.iter_mut().enumerate() {
            for (i, ms) in row.iter_mut().enumerate() {
                if self.measured[b][i + 1] {
                    *ms = self.cost[b][i + 1] as f32;
                }
            }
        }
        out
    }

    fn p_bucket(p: f32) -> usize {
        ((p * 8.0) as usize).min(7)
    }

    fn draft_rate(&self, p: f32) -> f64 {
        let b = Self::p_bucket(p);
        (self.pa_ok[b] + Self::PRIOR_N * (p as f64).clamp(0.0, 1.0)) / (self.pa_n[b] + Self::PRIOR_N)
    }

    /// the window's drafts (probabilities `p`), `accepted` of them held: draft j was judged when j <= accepted
    fn observe_probs(&mut self, p: &[f32], accepted: usize) {
        for (j, &pj) in p.iter().enumerate().take(accepted + 1) {
            let b = Self::p_bucket(pj);
            self.pa_ok[b] = 0.995 * self.pa_ok[b] + (j < accepted) as u8 as f64;
            self.pa_n[b] = 0.995 * self.pa_n[b] + 1.0;
        }
    }

    fn start(&self) -> Chain {
        Chain { q: 1.0, e: 1.0, best_v: 1.0 / self.cost_ms(1), best_rows: 1 }
    }

    /// draft `idx` (0-based, probability p) was just made: update `st` (st.best_rows: the window to verify) and say
    /// whether to make draft idx + 1; `cap` the widest window (rows)
    fn keep_draft(&self, st: &mut Chain, idx: usize, p: f32, cap: usize) -> bool {
        let a = self.draft_rate(p);
        st.q *= a;
        st.e += st.q;
        let rows = idx + 2;
        let n = &self.n[self.bk];
        if rows <= cap {
            let v = st.e / self.cost_ms(rows);
            if v > st.best_v * (1.0 + Self::MARGIN / 3.0) {
                (st.best_v, st.best_rows) = (v, rows);
            }
            // a width not measured yet is tried a few times when the chain is likely to hold that far
            if n[rows] < Self::PROBES && st.q >= 0.15 {
                st.best_rows = rows;
            }
        }
        if rows + 1 > cap {
            return false;
        }
        // one or two more drafts, each as likely to hold as this one, could they beat the best width so far?
        let v1 = (st.e + st.q * a) / self.cost_ms(rows + 1);
        let v2 = if rows + 2 <= cap { (st.e + st.q * a + st.q * a * a) / self.cost_ms(rows + 2) } else { 0.0 };
        v1.max(v2) > st.best_v * (1.0 + Self::MARGIN / 3.0) || (n[rows + 1] < Self::PROBES && st.q * a >= 0.15)
    }

    /// [qwen35b-dflash2] drafts made all at once (probabilities `p`): the window (rows) of the best expected tokens per
    /// ms, a width not measured yet tried a few times when the chain is likely to hold that far (as keep_draft)
    fn best_rows(&self, p: &[f32], cap: usize) -> usize {
        let n = &self.n[self.bk];
        let (mut q, mut e) = (1.0, 1.0);
        let (mut best_v, mut best) = (1.0 / self.cost_ms(1), 1);
        for (i, &pi) in p.iter().enumerate() {
            let rows = i + 2;
            if rows > cap {
                break;
            }
            q *= self.draft_rate(pi);
            e += q;
            let v = e / self.cost_ms(rows);
            if v > best_v * (1.0 + Self::MARGIN / 3.0) {
                (best_v, best) = (v, rows);
            }
            if n[rows] < Self::PROBES && q >= 0.15 {
                best = rows;
            }
        }
        best
    }

    fn lk_bucket(m: usize) -> usize {
        if m < 6 { 0 } else if m < 12 { 1 } else if m < 24 { 2 } else { 3 }
    }

    fn lookup_rate(&self, m: usize) -> f64 {
        const PRIOR_Q: [f64; 4] = [0.75, 0.88, 0.93, 0.96];
        let b = Self::lk_bucket(m);
        (self.lk_ok[b] + Self::PRIOR_N * PRIOR_Q[b]) / (self.lk_ok[b] + self.lk_bad[b] + Self::PRIOR_N)
    }

    fn mtp_tokens(&self, t: usize) -> f64 {
        if self.mtp_n[t] > 0.0 { self.mtp_tok[t] } else { 1.0 + 0.7 * (t - 1) as f64 }
    }

    /// Strata's DraftPolicy::choose: the lookup window's rows (Some) when its best expected tokens per ms beat the MTP
    /// window of `t_mtp` rows by the margin, or when a confident lookup needs a size not measured yet (a probe)
    fn choose(&self, t_mtp: usize, k: usize, m: usize, cap: usize) -> Option<usize> {
        let base = self.mtp_tokens(t_mtp) / self.cost_ms(t_mtp);
        let q = self.lookup_rate(m);
        let (mut e, mut qi, mut best, mut best_t) = (1.0, 1.0, 0.0, 0);
        for j in 1..=k.min(cap - 1) {
            qi *= q;
            e += qi;
            let r = e / self.cost_ms(j + 1);
            if r > best {
                (best, best_t) = (r, j + 1);
            }
        }
        let t_full = k.min(cap - 1) + 1;
        if best_t > 0 && best > base * (1.0 + Self::MARGIN) {
            return Some(best_t);
        }
        (t_full > t_mtp && self.n[self.bk][t_full] < Self::PROBES && q >= 0.85).then_some(t_full)
    }

    /// a round's outcome (Strata DraftPolicy::observe without the time): `t` rows, `accepted` drafts held
    fn observe_outcome(&mut self, lookup: Option<usize>, t: usize, accepted: usize) {
        if let Some(m) = lookup {
            let b = Self::lk_bucket(m);
            self.lk_ok[b] = 0.97 * self.lk_ok[b] + accepted as f64;
            self.lk_bad[b] = 0.97 * self.lk_bad[b] + (accepted + 1 < t) as u8 as f64;
        } else {
            let got = accepted as f64 + 1.0;
            self.mtp_tok[t] = if self.mtp_n[t] > 0.0 { 0.95 * self.mtp_tok[t] + 0.05 * got } else { got };
            self.mtp_n[t] += 1.0;
        }
    }
}

/// Strata's SuffixDrafter (src/spec/suffix_drafter.cpp, MIT; min match 3, max 64 as its serve loop): every trigram of
/// the history (prompt + committed tokens) keeps its 4 most recent end positions; a proposal extends each candidate's
/// match backwards (up to 64) and takes the longest (the most recent on ties), proposing what followed it.
struct Suffix {
    hist: Vec<u32>,
    ends: HashMap<[u32; 3], ([u32; 4], u8)>,
}

impl Suffix {
    const MIN_MATCH: usize = 3;
    const MAX_MATCH: usize = 64;
    const SLOTS: usize = 4;

    fn new(toks: &[u32]) -> Suffix {
        let mut s = Suffix { hist: Vec::with_capacity(toks.len() + 1024), ends: HashMap::with_capacity(toks.len()) };
        for &t in toks {
            s.push(t);
        }
        s
    }

    fn push(&mut self, t: u32) {
        self.hist.push(t);
        let end = self.hist.len() - 1;
        if end >= 2 {
            let e = self.ends.entry([self.hist[end - 2], self.hist[end - 1], t]).or_insert(([0; Self::SLOTS], 0));
            e.0.copy_within(0..Self::SLOTS - 1, 1);
            e.0[0] = end as u32;
            e.1 = (e.1 + 1).min(Self::SLOTS as u8);
        }
    }

    /// up to `max_k` proposed next tokens into `out`, and the match length (0: none)
    fn propose(&self, max_k: usize, out: &mut Vec<u32>) -> usize {
        out.clear();
        let h = &self.hist;
        let n = h.len();
        if n < 4 || max_k == 0 {
            return 0;
        }
        let cur = n - 1;
        let Some(&(pos, cnt)) = self.ends.get(&[h[cur - 2], h[cur - 1], h[cur]]) else { return 0 };
        let (mut best_end, mut best_len) = (0, 0);
        for &p in &pos[..cnt as usize] {
            let p = p as usize;
            if p >= cur {
                continue;
            }
            let mut len = 0;
            while len < Self::MAX_MATCH && len <= p && h[p - len] == h[cur - len] {
                len += 1;
            }
            if len > best_len {
                (best_len, best_end) = (len, p);
            }
        }
        if best_len < Self::MIN_MATCH {
            return 0;
        }
        out.extend(h[best_end + 1..=cur].iter().take(max_k));
        best_len
    }
}

/// The drafter's K/V for the cells p0 .. p0 + n of a batched prefill (`rows`: the chunk's final residual rows) that its
/// attention window can reach from the context's end (those before it would be overwritten in its ring unread: at
/// 205K tokens they were 172K of the cells, ~3 s of a cold prompt's prefill)
fn drafter_cells(g: &Gpu, m: &mut QwenMtp, rows: u64, ctx: &[u32], p0: usize, n: usize) -> Result<()> {
    let s = ctx.len().saturating_sub(m.window()).saturating_sub(p0).min(n);
    if s < n {
        m.prefill(g, rows + (s * m.hcd() * 4) as u64, &ctx[p0 + s + 1..p0 + 1 + n], p0 + s)?;
    }
    Ok(())
}

/// The context's tokens from `t.pos()` up to `end` (< ctx.len()) into `t`, and with a drafter its K/V for those cells
/// (each pairs its row with the next token of the context), as `prompt` feeds them; no pick, so a batched prefill skips
/// the head (QW_FEED_HEAD=1: its last token's logits made all the same). A server feeds a prompt to its last message
/// boundary this way, snapshots the state there (the next turn of a conversation shares the prompt up to it, not the
/// generation prompt after it), then generates. `keep(gpu, done)` after each chunk of a batched prefill (`done`
/// positions in, the state there on the stream): false stops it there with `Cancelled`.
pub fn feed<T: Target>(
    t: &mut T,
    mtp: Option<&mut QwenMtp>,
    df2: Option<&mut DFlash2>,
    ctx: &[u32],
    end: usize,
    keep: &mut dyn FnMut(&Gpu, usize) -> Result<bool>,
) -> Result<()> {
    let start = t.pos();
    ensure!(start <= end && end < ctx.len(), "spec feed: positions {start} .. {end} of a {}-token context", ctx.len());
    if start == end {
        return Ok(());
    }
    let mut mtp = mtp;
    let mut df2 = df2;
    if let Some(d) = df2.as_deref_mut() {
        d.align(t.gpu(), ctx, start)?;
    }
    let w = t.max_window();
    // image cells take the batched prefill at any length (their rows replace the pad token's embedding there only)
    let img = t.image_cells_in(start, end);
    let batched = (img || (t.prefill_forced() || end - start > WINDOWS_MAX.max(2 * w)) && !std::env::var("QW_PREFILL").is_ok_and(|v| v == "0")) && {
        let mut m = mtp.as_deref_mut();
        let mut cells_of = |g: &Gpu, rows: u64, p0: usize, n: usize| -> Result<()> {
            if let Some(m) = m.as_deref_mut() {
                drafter_cells(g, m, rows, ctx, p0, n)?;
            }
            // the context goes on past `end` (the caller's `prompt`), so every chunk end is a stopping point
            if !keep(g, p0 + n)? {
                return Err(Cancelled.into());
            }
            Ok(())
        };
        t.prefill(&ctx[start..end], std::env::var("QW_FEED_HEAD").is_ok_and(|v| v == "1"), &mut cells_of)?
    };
    ensure!(batched || !img, "spec feed: image cells at {start} .. {end} and no batched prefill");
    if let (Some(d), true) = (df2.as_deref_mut(), batched) {
        let (a, b) = t.dflash_prefill_taps();
        d.ingest_prefill(t.gpu(), b - a, a, ctx)?;
    }
    let mut p0 = start;
    while !batched && p0 < end {
        let n = w.min(end - p0);
        if let Some(d) = df2.as_deref_mut() {
            d.flush(t.gpu())?;
        }
        t.verify(&ctx[p0..p0 + n])?;
        t.commit(n)?;
        if let Some(d) = df2.as_deref_mut() {
            d.commit_rows(t.gpu(), p0, &ctx[p0..p0 + n], Some(ctx))?;
        }
        if let Some(m) = mtp.as_deref_mut() {
            m.prefill(t.gpu(), t.final_res(), &ctx[p0 + 1..p0 + 1 + n], p0)?;
        }
        p0 += n;
    }
    Ok(())
}

/// The context `ctx` through `t` from its position on (the first `t.pos()` tokens are in it already: a resumed
/// conversation): the batched prefill, or verify windows of max_window() for a tail of at most WINDOWS_MAX tokens (a
/// resumed conversation's last few tokens) unless the target forces the prefill; with a drafter, its K/V for the cells
/// of the fed positions but the last (those of the last verify window enqueued after the pick, which does not wait for
/// them; QW_FIRST_EARLY=0: before it). Returns the first pick (the token at position ctx.len()), its row's residual left
/// in `t.final_res()` row `last`. `keep(gpu, done)` after each chunk of a batched prefill but the last: false stops it
/// there with `Cancelled`.
fn prompt<T: Target>(
    t: &mut T,
    mtp: Option<&mut QwenMtp>,
    df2: Option<&mut DFlash2>,
    picker: &Picker,
    ctx: &[u32],
    s: &Sampling,
    keep: &mut dyn FnMut(&Gpu, usize) -> Result<bool>,
) -> Result<(u32, usize)> {
    let start = t.pos();
    ensure!(start < ctx.len(), "spec: {start} tokens in the target of a {}-token context", ctx.len());
    let toks = &ctx[start..];
    let w = t.max_window();
    let mut mtp = mtp;
    let mut df2 = df2;
    if let Some(d) = df2.as_deref_mut() {
        d.align(t.gpu(), ctx, start)?;
    }
    // batched prefill (QW_PREFILL=0: verify windows, the reference path); p0 is the chunk's position
    let img = t.image_cells_in(start, ctx.len());
    let batched = (img || (t.prefill_forced() || toks.len() > WINDOWS_MAX.max(2 * w)) && !std::env::var("QW_PREFILL").is_ok_and(|v| v == "0")) && {
        let mut m = mtp.as_deref_mut();
        let mut cells_of = |g: &Gpu, rows: u64, p0: usize, n: usize| -> Result<()> {
            let cells = if p0 + n == ctx.len() { n - 1 } else { n };
            if let (Some(m), true) = (m.as_deref_mut(), cells > 0) {
                drafter_cells(g, m, rows, ctx, p0, cells)?;
            }
            if p0 + n < ctx.len() && !keep(g, p0 + n)? {
                return Err(Cancelled.into());
            }
            Ok(())
        };
        t.prefill(toks, true, &mut cells_of)?
    };
    ensure!(batched || !img, "spec prompt: image cells at {start} .. {} and no batched prefill", ctx.len());
    if let (Some(d), true) = (df2.as_deref_mut(), batched) {
        let (a, b) = t.dflash_prefill_taps();
        d.ingest_prefill(t.gpu(), b - a, a, ctx)?;
    }
    let mut last = 0;
    let mut p0 = start;
    let early = !std::env::var("QW_FIRST_EARLY").is_ok_and(|v| v == "0");
    // the last window's drafter cells (position, count), when they wait for the pick
    let mut after = None;
    while !batched && p0 < ctx.len() {
        let n = w.min(ctx.len() - p0);
        if let Some(d) = df2.as_deref_mut() {
            d.flush(t.gpu())?;
        }
        t.verify(&ctx[p0..p0 + n])?;
        t.commit(n)?;
        if let Some(d) = df2.as_deref_mut() {
            d.commit_rows(t.gpu(), p0, &ctx[p0..p0 + n], Some(ctx))?;
        }
        // cells p0 .. p0 + n - 1 pair row i with the token at p0 + i + 1; the prompt's last cell waits for the first pick
        let cells = if p0 + n == ctx.len() { n - 1 } else { n };
        if let (Some(m), true) = (mtp.as_deref_mut(), cells > 0) {
            if early && p0 + n == ctx.len() {
                after = Some((p0, cells));
            } else {
                m.prefill(t.gpu(), t.final_res(), &ctx[p0 + 1..p0 + 1 + cells], p0)?;
            }
        }
        last = n - 1;
        p0 += n;
    }
    let v = t.n_vocab();
    let mut first_pick = [(0u32, 0.0f32); 1];
    picker.pick_into(t.gpu(), t.logits_dev() + (last * v * 4) as u64, v, v, 1, s, ctx.len() - 1, &mut first_pick, false)?;
    let x = first_pick[0].0;
    // the same cells from the same rows (the pick reads the logits only); the drafter's next work, the first round's
    // catch-up, comes after them on the stream
    if let (Some(m), Some((p0, cells))) = (mtp.as_deref_mut(), after) {
        m.prefill(t.gpu(), t.final_res(), &ctx[p0 + 1..p0 + 1 + cells], p0)?;
    }
    Ok((x, last))
}

/// Generate `n_new` tokens after `prompt_toks` (stopping early after a token in `stop`). With `mtp`: speculative
/// rounds; without: one-token windows (the T = 1 graph, the reference path, same picks).
pub fn generate<T: Target>(
    t: &mut T,
    mtp: Option<&mut QwenMtp>,
    picker: &Picker,
    prompt_toks: &[u32],
    n_new: usize,
    stop: &[u32],
    s: &Sampling,
    cfg: &SpecCfg,
) -> Result<(Vec<u32>, Stats)> {
    ensure!(!prompt_toks.is_empty() && t.pos() == 0, "spec: a fresh target and a non-empty prompt");
    let mut out = Vec::with_capacity(n_new);
    let st = generate_stream(t, mtp, None, picker, prompt_toks, n_new, s, cfg, &mut |_, _| Ok(true), &mut |_| Ok(()), &mut |tok| {
        out.push(tok);
        out.len() < n_new && !stop.contains(&tok)
    })?;
    Ok((out, st))
}

/// Up to `n_new` tokens after the context `ctx`, of which the target holds the first `t.pos()` already; each goes to
/// `emit` as it is picked, until `emit` returns false (a stop token, the length, a cancel). `keep(gpu, done)` between
/// the prompt's batched prefill chunks (`prompt`): false stops the call with `Cancelled`. `after_prompt` runs once the whole
/// context is in the target (a server's prefix-cache snapshot). With `mtp` or `df2` (DFlash2: one forward drafts 7
/// tokens, the policy keeps a prefix): speculative rounds; without: one-token windows (the T = 1 graph, the reference
/// path, same picks).
#[allow(clippy::too_many_arguments)]
pub fn generate_stream<T: Target>(
    t: &mut T,
    mut mtp: Option<&mut QwenMtp>,
    mut df2: Option<&mut DFlash2>,
    picker: &Picker,
    ctx: &[u32],
    n_new: usize,
    s: &Sampling,
    cfg: &SpecCfg,
    keep: &mut dyn FnMut(&Gpu, usize) -> Result<bool>,
    after_prompt: &mut dyn FnMut(&mut T) -> Result<()>,
    emit: &mut dyn FnMut(u32) -> bool,
) -> Result<Stats> {
    let mut st = Stats::default();
    let v = t.n_vocab();
    if let Some(m) = mtp.as_deref_mut() {
        m.set_sampling(Some(*s));
    }
    let t0 = Instant::now();
    let (mut x, last) = prompt(t, mtp.as_deref_mut(), df2.as_deref_mut(), picker, ctx, s, keep)?;
    // the first token goes out before `after_prompt` (a snapshot's copies do not delay it; QW_FIRST_EARLY=0: after)
    let first = (!std::env::var("QW_FIRST_EARLY").is_ok_and(|v| v == "0")).then(|| emit(x));
    after_prompt(t)?;
    st.prompt_s = t0.elapsed().as_secs_f64();
    let t1 = Instant::now();
    let c0 = t.cpu_experts();
    // the reply so far (the presence penalty's history) and whether emit wants more
    let mut out = vec![x];
    let mut more = first.unwrap_or_else(|| emit(x));
    // the drafter's catch-up input: residual rows [res0 .. res0 + k) of the last window and the picks after them
    let mut res0 = t.final_res() + (last * t.hcd() * 4) as u64;
    let cap = t.max_window().min(9);
    let mut catch: Vec<u32> = Vec::with_capacity(cap);
    catch.push(x);
    let mut window: Vec<u32> = Vec::with_capacity(cap);
    let mut picks: Vec<(u32, f32)> = vec![(0, 0.0); cap];
    let mut cell0 = ctx.len() - 1;
    let mut pol = CostPolicy::new(&cfg.cost_seed);
    let mut probs: Vec<f32> = Vec::with_capacity(8);
    let mut drafts: Vec<(u32, f32)> = Vec::with_capacity(8);
    let timed = cfg.cost || cfg.lookup;
    let mut sfx = cfg.lookup.then(|| {
        let mut s = Suffix::new(ctx);
        s.push(x);
        s
    });
    let mut sbuf: Vec<u32> = Vec::with_capacity(8);
    // [QW-D73] Fast suffix copy path: when a long exact repeat (mm >= threshold) exists in the context and
    // lookup acceptance is high, skip the ~0.54 ms DFlash2 forward and verify the copy window directly (exact).
    let lookup_fast = !std::env::var("QW_LOOKUP_FAST").is_ok_and(|v| v == "0");
    let lookup_fast_min: usize = std::env::var("QW_LOOKUP_FAST_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(12);
    while more && out.len() < n_new {
        let tr = Instant::now();
        let p = t.pos();
        window.clear();
        window.push(x);
        probs.clear();
        let budget = cfg.max_drafts.min(cap.min(t.window_cap()) - 1).min(n_new - out.len());
        // the lookup's match length when this round verifies a lookup window
        let mut lk: Option<usize> = None;
        if timed {
            pol.set_context(p);
        }
        // the drafter's first guess (greedy lookups need it to agree) and when its draft started
        let mut first: Option<u32> = None;
        let td = Instant::now();
        let mut fast_hit = false;
        if lookup_fast && df2.is_some() && budget > 0 {
            if let Some(sf) = sfx.as_ref() {
                let mm = sf.propose(budget, &mut sbuf);
                if mm >= lookup_fast_min && sbuf.len() >= 2 && pol.lookup_rate(mm) >= 0.85 {
                    let q = pol.lookup_rate(mm);
                    let (mut e, mut qi, mut best, mut best_t) = (1.0, 1.0, 0.0, 0usize);
                    for j in 1..=sbuf.len().min(budget) {
                        qi *= q;
                        e += qi;
                        let r = e / pol.cost_ms(j + 1);
                        if r > best {
                            (best, best_t) = (r, j + 1);
                        }
                    }
                    if best_t >= 2 {
                        if let Some(df) = df2.as_deref_mut() {
                            df.flush(t.gpu())?;
                        }
                        window.extend_from_slice(&sbuf[..best_t - 1]);
                        lk = Some(mm);
                        fast_hit = true;
                        st.draft_s += td.elapsed().as_secs_f64();
                    }
                }
            }
        }
        if !fast_hit {
            if let (Some(df), Some(dt), true) = (df2.as_deref_mut(), t.df2_target(), budget > 0) {
                // [qwen35b-dflash2] the 7 proposals at once; the cost rule (or min_p) keeps their best prefix
                let d = df.draft(dt, x, p)?;
                first = Some(d[0].0);
                if cfg.cost {
                    let k = budget.min(d.len());
                    st.drafted += k;
                    let mut ps = [0f32; super::dflash2::DRAFTS];
                    for (q, x) in ps.iter_mut().zip(&d[..k]) {
                        *q = x.1;
                    }
                    for &(tok, pr) in &d[..pol.best_rows(&ps[..k], budget + 1) - 1] {
                        window.push(tok);
                        probs.push(pr);
                    }
                } else {
                    for &(tok, pr) in d.iter().take(budget) {
                        st.drafted += 1;
                        if pr < cfg.min_p {
                            break;
                        }
                        window.push(tok);
                        probs.push(pr);
                    }
                }
            } else if let Some(df) = df2.as_deref_mut() {
                // no draft this round: the last round's rows go into the ring before the verify overwrites them
                df.flush(t.gpu())?;
            }
        }
        if let (Some(m), true) = (mtp.as_deref_mut(), budget > 0) {
            m.set_history(t.gpu(), &out)?;
            let mut d = m.begin(t.gpu(), res0, &catch, cell0)?;
            first = Some(d.token);
            if cfg.cost {
                // Strata keep_draft: draft on while one or two more drafts could beat the best window so far, then
                // verify the best window
                let mut ch = pol.start();
                drafts.clear();
                loop {
                    st.drafted += 1;
                    drafts.push((d.token, d.prob));
                    if !pol.keep_draft(&mut ch, drafts.len() - 1, d.prob, budget + 1) {
                        break;
                    }
                    d = m.next(t.gpu())?;
                }
                for &(tok, pr) in &drafts[..ch.best_rows - 1] {
                    window.push(tok);
                    probs.push(pr);
                }
            } else {
                loop {
                    st.drafted += 1;
                    if d.prob < cfg.min_p {
                        break;
                    }
                    window.push(d.token);
                    probs.push(d.prob);
                    if window.len() > budget {
                        break;
                    }
                    d = m.next(t.gpu())?;
                }
            }
        }
        if let (Some(first), true) = (first, budget > 0) {
            // a repeat of earlier context: the policy takes the lookup window when it beats the drafter's (greedy: only
            // where the drafter's first guess agrees with the lookup's, as Strata's serve loop)
            if let Some(sf) = sfx.as_ref() {
                let mm = sf.propose(budget, &mut sbuf);
                if mm > 0 && (!s.is_greedy() || sbuf[0] == first) {
                    if let Some(tl) = pol.choose(window.len(), sbuf.len(), mm, budget + 1) {
                        window.truncate(1);
                        window.extend_from_slice(&sbuf[..tl - 1]);
                        probs.clear();
                        lk = Some(mm);
                    }
                }
            }
            st.draft_s += td.elapsed().as_secs_f64();
        }
        let tv = Instant::now();
        t.verify(&window)?;
        // row r follows the reply so far and the window's drafts before it (the prompt's first pick has no reply yet)
        picker.presence(t.gpu(), t.logits_dev(), v, window.len(), s, &out, &window[1..])?;
        picker.pick_into(t.gpu(), t.logits_dev(), v, v, window.len(), s, p, &mut picks[..window.len()], false)?;
        let mut a = 0;
        while a + 1 < window.len() && window[a + 1] == picks[a].0 {
            a += 1;
        }
        if cfg.cost && lk.is_none() {
            pol.observe_probs(&probs, a);
        }
        if cfg.lookup {
            pol.observe_outcome(lk, window.len(), a);
        }
        if lk.is_some() {
            st.lookup_rounds += 1;
            st.lookup_acc += a;
        }
        let tc = Instant::now();
        st.verify_s += (tc - tv).as_secs_f64();
        st.win_verify_s[window.len()] += (tc - tv).as_secs_f64();
        let mut emitted = 0;
        for &(tok, _) in &picks[..=a] {
            if !more || out.len() >= n_new {
                break;
            }
            out.push(tok);
            if let Some(sf) = sfx.as_mut() {
                sf.push(tok);
            }
            more = emit(tok);
            emitted += 1;
        }
        // the window's tokens up to the last pick emitted (pick i follows window token i): a stop inside the window
        // (a stop token, the length, a server's thinking budget) leaves the state at the reply as sent, so a request
        // that continues it resumes from the live state
        let tc2 = Instant::now();
        let committed = emitted.clamp(1, a + 1);
        t.commit(committed)?;
        if let Some(df) = df2.as_deref_mut() {
            df.commit_rows(t.gpu(), p, &window[..committed], None)?;
        }
        if cfg.prof {
            t.gpu().sync()?;
        }
        st.commit_s += tc2.elapsed().as_secs_f64();
        if timed {
            pol.observe(window.len(), tr.elapsed().as_secs_f64() * 1e3);
        }
        st.rounds += 1;
        st.verified += window.len() - 1;
        st.accepted += a;
        st.windows[window.len()] += 1;
        st.win_acc[window.len()] += a;
        x = picks[a].0;
        res0 = t.final_res();
        catch.clear();
        catch.extend(picks[..=a].iter().map(|p| p.0));
        cell0 = p;
    }
    if let Some(df) = df2.as_deref_mut() {
        df.flush(t.gpu())?;
    }
    st.decode_s = t1.elapsed().as_secs_f64();
    if let (Some(a), Some(b)) = (c0, t.cpu_experts()) {
        (st.cpu_picks, st.cpu_busy_s) = (b.0 - a.0, b.1 - a.1);
    }
    st.cost_table = pol.table();
    Ok(st)
}

#[cfg(test)]
mod tests {
    use super::Suffix;

    #[test]
    fn suffix_proposes_what_followed_the_longest_match() {
        // "1 2 3 4 5 6 | 9 2 3 4 7 | 1 2 3 4": the suffix 1 2 3 4 matches the first run (4 tokens) better than the
        // second (3 tokens), so the proposal is 5 6 9 ...
        let mut s = Suffix::new(&[1, 2, 3, 4, 5, 6, 9, 2, 3, 4, 7, 1, 2, 3]);
        let mut out = vec![];
        s.push(4);
        assert_eq!(s.propose(3, &mut out), 4);
        assert_eq!(out, [5, 6, 9]);
        // no earlier occurrence of the last trigram: nothing
        s.push(8);
        assert_eq!(s.propose(3, &mut out), 0);
        assert!(out.is_empty());
        // periodic text: the continuation runs into the current suffix
        let s = Suffix::new(&[5, 6, 7, 5, 6, 7, 5, 6, 7]);
        assert_eq!(s.propose(5, &mut out), 6);
        assert_eq!(out, [5, 6, 7]);
    }
}
