//! CPU token sampling on a logits vector: greedy at temperature 0, else temperature + top-p with a seeded RNG.

use super::engine::GenParams;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering::*};
use std::sync::{LazyLock, Mutex};

/// splitmix64: tiny, seedable, good enough for sampling
#[derive(Debug, Clone)]
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// uniform in [0, 1)
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
}

#[derive(Debug, Clone)]
pub struct Sampler {
    pub temperature: f32,
    pub top_p: f32,
    rng: Rng,
    /// this token's weights exp((l - max) / T), computed once: the sum and the pick read them (the plain
    /// path computed every `exp` twice, the nucleus path the top-k's again)
    w: Vec<f64>,
}

impl Sampler {
    pub fn new(temperature: f32, top_p: f32, seed: Option<u64>) -> Self {
        let seed = seed.unwrap_or_else(|| {
            let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default();
            t.as_nanos() as u64 ^ (std::process::id() as u64) << 32
        });
        Self { temperature, top_p, rng: Rng::new(seed), w: vec![] }
    }

    pub fn from_params(p: &GenParams) -> Self {
        Self::new(p.temperature, p.top_p, p.seed)
    }

    pub fn sample(&mut self, logits: &[f32]) -> u32 {
        if self.temperature <= 0.0 || !self.temperature.is_finite() {
            return argmax(logits);
        }
        let mx = max_non_nan(logits);
        if !mx.is_finite() {
            return argmax(logits);
        }
        let inv_t = 1.0 / self.temperature as f64;
        let sum = weights(logits, mx, inv_t, &mut self.w);
        let w = &self.w;
        let top_p = self.top_p as f64;
        if !(top_p < 1.0) {
            // plain temperature sampling: the pick walks the weights the sum was taken over
            let mut r = self.rng.next_f64() * sum;
            let mut last = 0;
            for (i, &p) in w.iter().enumerate() {
                if p > 0.0 {
                    last = i;
                    r -= p;
                    if r < 0.0 {
                        return i as u32;
                    }
                }
            }
            return last as u32;
        }
        // nucleus: grow a sorted top-k until it covers top_p of the mass (usually a few dozen tokens)
        let target = top_p.max(0.0) * sum;
        let (idx, cut, mass) = nucleus_fast(logits, w, target).unwrap_or_else(|| nucleus_select(logits, w, target));
        let mut r = self.rng.next_f64() * mass;
        for &i in &idx[..cut] {
            r -= w[i as usize];
            if r < 0.0 {
                return i;
            }
        }
        idx[cut - 1]
    }
}

/// A request's token choice: its sampler, with the hesitation penalty until `</think>` is picked (the
/// real engine's decode loop and the server's slot scheduler both sample through it).
pub struct Picker {
    sampler: Sampler,
    hes: Option<super::engine::Hesitation>,
    top_k: usize,
    presence: f32,
    frequency: f32,
    /// the tokens picked so far and their counts (presence/frequency penalty), sorted by token ID
    counts: Vec<(u32, u32)>,
}

impl Picker {
    pub fn new(p: &GenParams) -> Self {
        Self {
            sampler: Sampler::from_params(p),
            hes: p.hesitation.clone(),
            top_k: p.top_k,
            presence: p.presence_penalty,
            frequency: p.frequency_penalty,
            counts: vec![],
        }
    }

    /// The next token from `logits` (the penalties and the top-k cut are applied in place).
    pub fn pick(&mut self, logits: &mut [f32]) -> u32 {
        if let Some(h) = &self.hes {
            for &i in h.ids.iter() {
                if let Some(l) = logits.get_mut(i as usize) {
                    *l -= h.lambda;
                }
            }
        }
        if self.presence != 0.0 || self.frequency != 0.0 {
            for &(i, c) in &self.counts {
                if let Some(l) = logits.get_mut(i as usize) {
                    *l -= self.presence + self.frequency * c as f32;
                }
            }
        }
        // greedy picks the top logit whatever the cut
        if self.top_k > 0 && self.top_k < logits.len() && self.sampler.temperature > 0.0 {
            top_k_mask(logits, self.top_k);
        }
        let tok = self.sampler.sample(logits);
        if self.hes.as_ref().is_some_and(|h| tok == h.close) {
            self.hes = None;
        }
        if self.presence != 0.0 || self.frequency != 0.0 {
            match self.counts.binary_search_by_key(&tok, |&(id, _)| id) {
                Ok(at) => self.counts[at].1 = self.counts[at].1.saturating_add(1),
                Err(at) => self.counts.insert(at, (tok, 1)),
            }
        }
        tok
    }

    /// Whether `pick_topk` with `max_k` GPU-extracted candidates is bit-exact and faster than `pick` on the full
    /// vocabulary: true when no per-token penalties (hesitation, presence, frequency) are active and sampled top-k
    /// decoding (`temperature > 0` and `1 <= top_k <= max_k`) is requested. Greedy decoding (`temperature <= 0`) keeps
    /// the pinned-host `step_slice` linear scan, which avoids the GPU top-128 bitonic sort overhead. Callers requesting
    /// logprobs must still use full logits.
    pub fn can_use_topk(&self, max_k: usize) -> bool {
        if self.hes.is_some() || self.presence != 0.0 || self.frequency != 0.0 || max_k == 0 {
            return false;
        }
        if self.sampler.temperature <= 0.0 || !self.sampler.temperature.is_finite() {
            return false;
        }
        self.top_k > 0 && self.top_k <= max_k
    }

    /// Sample the next token from the top-K logits `(vals, ids)` sorted descending by `(val, -id)`
    /// (NaN canonicalized to `-inf`, unused sentinel slots having `id == i32::MAX` or `< 0`).
    /// Bit-exact with `pick` on the full vocabulary whenever `can_use_topk(vals.len())` is true
    /// (and any ties at the `top_k`-th boundary fit within `vals`).
    pub fn pick_topk(&mut self, vals: &[f32], ids: &[i32]) -> u32 {
        debug_assert_eq!(vals.len(), ids.len());
        let valid = ids.iter().take_while(|&&id| id >= 0 && id < i32::MAX).count();
        if valid == 0 {
            return 0;
        }
        let argmax_id = if vals[0] > f32::NEG_INFINITY { ids[0] as u32 } else { 0 };
        let temp = self.sampler.temperature;
        if temp <= 0.0 || !temp.is_finite() {
            return argmax_id;
        }
        let mx = vals[0];
        if !mx.is_finite() {
            return argmax_id;
        }
        // Match top_k_mask: keep all candidates with key(l) >= cut (including ties at the k-th boundary).
        let k = if self.top_k > 0 && self.top_k < valid { self.top_k } else { valid };
        let cut_val = key(vals[k - 1]);
        let mut m = k;
        while m < valid && key(vals[m]) >= cut_val {
            m += 1;
        }
        let inv_t = 1.0 / temp as f64;
        // Accumulate `sum` (and plain top_p >= 1.0 walk) in ascending token-ID order to match `weights()` bit-for-bit.
        let mut by_id = [(0u32, 0.0f64); 128];
        let mut by_id_vec: Vec<(u32, f64)>;
        let pairs: &mut [(u32, f64)] = if m <= by_id.len() {
            &mut by_id[..m]
        } else {
            by_id_vec = vec![(0u32, 0.0f64); m];
            &mut by_id_vec[..m]
        };
        for j in 0..m {
            pairs[j] = (ids[j] as u32, weight(vals[j], mx, inv_t));
        }
        pairs.sort_unstable_by_key(|&(id, _)| id);
        let mut sum = 0.0f64;
        for &(_, p) in pairs.iter() {
            sum += p;
        }
        let top_p = self.sampler.top_p as f64;
        if !(top_p < 1.0) {
            let mut r = self.sampler.rng.next_f64() * sum;
            let mut last = 0u32;
            for &(id, p) in pairs.iter() {
                if p > 0.0 {
                    last = id;
                    r -= p;
                    if r < 0.0 {
                        return id;
                    }
                }
            }
            return last;
        }
        // Nucleus (top_p < 1.0): vals[..m] is already sorted descending by (val, -id).
        let target = top_p.max(0.0) * sum;
        let mut w_desc = [0.0f64; 128];
        let mut w_desc_vec: Vec<f64>;
        let wd: &mut [f64] = if m <= w_desc.len() {
            &mut w_desc[..m]
        } else {
            w_desc_vec = vec![0.0f64; m];
            &mut w_desc_vec[..m]
        };
        let mut acc = 0.0f64;
        let mut cut = m;
        for j in 0..m {
            let p = weight(vals[j], mx, inv_t);
            wd[j] = p;
            acc += p;
            if acc >= target {
                cut = j + 1;
                break;
            }
        }
        let mut r = self.sampler.rng.next_f64() * acc;
        for j in 0..cut {
            r -= wd[j];
            if r < 0.0 {
                return ids[j] as u32;
            }
        }
        ids[cut - 1] as u32
    }

    pub fn temperature(&self) -> f32 {
        self.sampler.temperature
    }

    pub fn next_f64(&mut self) -> f64 {
        self.sampler.rng.next_f64()
    }

    /// The draws the next picks will make, without making them
    pub fn coming_draws<const N: usize>(&self) -> [f64; N] {
        let mut r = self.sampler.rng.clone();
        std::array::from_fn(|_| r.next_f64())
    }

    /// Whether GPU full-vocabulary categorical sampling (`step_sample_full`) applies:
    /// no per-token penalties, unbounded `top_k == 0`, finite `temperature > 0`, and `top_p >= 1.0` (or NaN).
    pub fn can_use_gpu_sample_full(&self) -> bool {
        self.hes.is_none()
            && self.presence == 0.0
            && self.frequency == 0.0
            && self.top_k == 0
            && self.sampler.temperature > 0.0
            && self.sampler.temperature.is_finite()
            && !(self.sampler.top_p < 1.0)
    }

    /// Whether GPU top-K + full-vocab exp-sum nucleus sampling (`step_topk_sum` + `pick_topk_nucleus`) applies:
    /// no per-token penalties, unbounded `top_k == 0`, finite `temperature > 0`, and `top_p < 1.0`.
    pub fn can_use_gpu_topk_nucleus(&self, max_k: usize) -> bool {
        max_k > 0
            && self.hes.is_none()
            && self.presence == 0.0
            && self.frequency == 0.0
            && self.top_k == 0
            && self.sampler.temperature > 0.0
            && self.sampler.temperature.is_finite()
            && (self.sampler.top_p as f64) < 1.0
    }

    /// Exact nucleus sampling from GPU-extracted top-K `(vals, ids)` sorted descending by `(val, -id)` and
    /// full-vocabulary `sum_exp`. Returns `None` without advancing the RNG whenever the nucleus exceeds `vals`
    /// or hits a tie at or inside the cut, so the caller can fall back to `pick(full_logits)` with identical RNG state.
    pub fn pick_topk_nucleus(&mut self, vals: &[f32], ids: &[i32], sum_exp: f64) -> Option<u32> {
        debug_assert_eq!(vals.len(), ids.len());
        let valid = ids.iter().take_while(|&&id| id >= 0 && id < i32::MAX).count();
        if valid == 0 {
            return Some(0);
        }
        let argmax_id = if vals[0] > f32::NEG_INFINITY { ids[0] as u32 } else { 0 };
        let temp = self.sampler.temperature;
        if temp <= 0.0 || !temp.is_finite() {
            return Some(argmax_id);
        }
        let mx = vals[0];
        if !mx.is_finite() {
            return Some(argmax_id);
        }
        if !sum_exp.is_finite() || sum_exp <= 0.0 {
            return None;
        }
        let inv_t = 1.0 / temp as f64;
        let target = (self.sampler.top_p as f64).max(0.0) * sum_exp;
        let mut w_desc = [0.0f64; 128];
        let mut w_desc_vec: Vec<f64>;
        let wd: &mut [f64] = if valid <= w_desc.len() {
            &mut w_desc[..valid]
        } else {
            w_desc_vec = vec![0.0f64; valid];
            &mut w_desc_vec[..valid]
        };
        let mut acc = 0.0f64;
        let mut cut = None;
        for j in 0..valid {
            let p = weight(vals[j], mx, inv_t);
            wd[j] = p;
            acc += p;
            if acc >= target {
                cut = Some(j + 1);
                break;
            }
        }
        let cut = cut?;
        // Require strict descending order through the cut boundary (no ties inside 0..cut or at cut-1 vs cut),
        // matching `nucleus_fast`; otherwise fall back to full logits without touching the RNG.
        if cut >= valid || !vals[..=cut].windows(2).all(|p| p[0] > p[1]) {
            return None;
        }
        let mut r = self.sampler.rng.next_f64() * acc;
        for j in 0..cut {
            r -= wd[j];
            if r < 0.0 {
                return Some(ids[j] as u32);
            }
        }
        Some(ids[cut - 1] as u32)
    }
}

/// Every logit below the `k`-th largest becomes -inf (ties at the cut are kept). One pass with a k-entry min-heap.
pub fn top_k_mask(logits: &mut [f32], k: usize) {
    use std::cmp::Reverse;
    use std::collections::BinaryHeap;
    // one order for all four traits: f32's, which the heap's sift operators (PartialOrd) always used; the keys are
    // never NaN (`key`)
    struct F(f32);
    impl PartialEq for F {
        fn eq(&self, o: &Self) -> bool {
            self.0 == o.0
        }
    }
    impl Eq for F {}
    impl PartialOrd for F {
        fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
            Some(self.cmp(o))
        }
    }
    impl Ord for F {
        fn cmp(&self, o: &Self) -> std::cmp::Ordering {
            self.0.partial_cmp(&o.0).unwrap_or(std::cmp::Ordering::Equal)
        }
    }
    let mut heap: BinaryHeap<Reverse<F>> = BinaryHeap::with_capacity(k + 1);
    for &l in logits.iter() {
        let l = key(l);
        if heap.len() < k {
            heap.push(Reverse(F(l)));
        } else if heap.peek().is_some_and(|m| l > m.0.0) {
            heap.pop();
            heap.push(Reverse(F(l)));
        }
    }
    let Some(Reverse(F(cut))) = heap.peek() else { return };
    let cut = *cut;
    for l in logits.iter_mut() {
        if key(*l) < cut {
            *l = f32::NEG_INFINITY;
        }
    }
}

/// key of a logit in the nucleus order: descending by total_cmp, NaN last
fn key(l: f32) -> f32 {
    if l.is_nan() { f32::NEG_INFINITY } else { l }
}

/// The nucleus as (indices, cut, mass): idx[..cut], in descending key order, is the shortest prefix whose weights add
/// up to `target` (in that order), mass their sum. The top-k is grown 64, 256, ... and each round reorders `idx` with
/// select_nth_unstable + sort_unstable, so tied keys come out in those algorithms' order.
fn nucleus_select(logits: &[f32], w: &[f64], target: f64) -> (Vec<u32>, usize, f64) {
    let mut idx: Vec<u32> = (0..logits.len() as u32).collect();
    let key = |i: &u32| key(logits[*i as usize]);
    let mut k = 64.min(idx.len());
    loop {
        if k < idx.len() {
            idx.select_nth_unstable_by(k - 1, |a, b| key(b).total_cmp(&key(a)));
        }
        idx[..k].sort_unstable_by(|a, b| key(b).total_cmp(&key(a)));
        let mut acc = 0.0;
        let mut found = None;
        for (j, &i) in idx[..k].iter().enumerate() {
            acc += w[i as usize];
            if acc >= target {
                found = Some(j + 1);
                break;
            }
        }
        match found {
            Some(c) => return (idx, c, acc),
            None if k == idx.len() => return (idx, k, acc),
            None => k = (k * 4).min(idx.len()),
        }
    }
}

/// `nucleus_select`'s result without ordering the whole vocabulary, wherever that result does not depend
/// on how ties are broken: in every round the k largest keys are distinct and the k-th is larger than the (k+1)-th,
/// so select + sort leave the same unique order. Each round scans for the k + 1 largest keys (the scan skips
/// 64-value blocks with nothing at or above the running threshold). None where a tie decides, or once the top-k would
/// be the whole vocabulary: `nucleus_select` then runs as before, from scratch.
fn nucleus_fast(logits: &[f32], w: &[f64], target: f64) -> Option<(Vec<u32>, usize, f64)> {
    let n = logits.len();
    let mut k = 64;
    let mut cand: Vec<(f32, u32)> = Vec::with_capacity(8 * 65);
    loop {
        if k >= n {
            return None;
        }
        // the k + 1 largest: keep candidates at or above the (k+1)-th largest key seen so far
        let keep = k + 1;
        cand.clear();
        let mut tau = f32::NEG_INFINITY;
        let desc = |a: &(f32, u32), b: &(f32, u32)| b.0.total_cmp(&a.0);
        for (c, blk) in logits.chunks(64).enumerate() {
            if !blk.iter().fold(false, |a, &l| a | (l >= tau)) {
                continue;
            }
            for (j, &l) in blk.iter().enumerate() {
                if l >= tau {
                    cand.push((l, (c * 64 + j) as u32));
                }
            }
            if cand.len() >= 4 * keep {
                cand.select_nth_unstable_by(keep - 1, desc);
                cand.truncate(keep);
                tau = cand.iter().fold(f32::INFINITY, |a, x| a.min(x.0));
            }
        }
        // -inf keys (NaN logits have them too, and are not candidates) or a tie: leave it to nucleus_select
        if cand.len() < keep {
            return None;
        }
        cand.sort_unstable_by(desc);
        if cand[keep - 1].0 == f32::NEG_INFINITY || cand[..keep].windows(2).any(|p| p[0].0.total_cmp(&p[1].0) != std::cmp::Ordering::Greater) {
            return None;
        }
        let mut acc = 0.0;
        for (j, &(_, i)) in cand[..k].iter().enumerate() {
            acc += w[i as usize];
            if acc >= target {
                return Some((cand[..k].iter().map(|x| x.1).collect(), j + 1, acc));
            }
        }
        k *= 4;
    }
}

/// The largest non-NaN logit (-inf if none). 16 lanes the compiler vectorizes (the filtered `fold` with
/// f32::max stayed scalar). Only the sign of a zero maximum can differ from that fold, and the weights do not see it:
/// (l - mx) is then +-0 or l itself, and exp(+-0) = 1.
fn max_non_nan(logits: &[f32]) -> f32 {
    let mut m = [f32::NEG_INFINITY; 16];
    let mut it = logits.chunks_exact(16);
    for c in &mut it {
        for j in 0..16 {
            if c[j] > m[j] {
                m[j] = c[j];
            }
        }
    }
    it.remainder().iter().chain(&m).fold(f32::NEG_INFINITY, |a, &v| if v > a { v } else { a })
}

/// exp((l - mx) * inv_t) as f64, 0 for NaN
#[inline]
fn weight(l: f32, mx: f32, inv_t: f64) -> f64 {
    if l.is_nan() { 0.0 } else { ((l - mx) as f64 * inv_t).exp() }
}

/// Every logit's weight into `w`, returning their sum taken in index order (as `Iterator::sum` did).
/// Vocabulary-sized inputs are split into PIECES pieces that helper threads and the caller compute (each value by the
/// same `exp`); the caller adds them up piece by piece as they complete.
fn weights(logits: &[f32], mx: f32, inv_t: f64, w: &mut Vec<f64>) -> f64 {
    w.clear();
    if logits.len() < PAR_MIN {
        w.extend(logits.iter().map(|&l| weight(l, mx, inv_t)));
        return w.iter().sum();
    }
    w.resize(logits.len(), 0.0);
    let hp = &*HELPERS;
    let _one_at_a_time = hp.lock.lock().unwrap_or_else(|e| e.into_inner());
    let j = &hp.job;
    // epoch 0 is skipped: the done flags start there
    let epoch = ((j.claim.load(Relaxed) >> 32) + 1) & 0xffff_ffff;
    let epoch = epoch.max(1);
    j.logits.store(logits.as_ptr() as usize, Relaxed);
    j.len.store(logits.len(), Relaxed);
    j.w.store(w.as_mut_ptr() as usize, Relaxed);
    j.mx.store(mx.to_bits(), Relaxed);
    j.inv_t.store(inv_t.to_bits(), Relaxed);
    j.claim.store(epoch << 32, Release);
    for t in &hp.threads {
        t.unpark();
    }
    let mut sum = -0.0;
    let mut next = 0;
    while next < PIECES {
        if j.done[next].load(Acquire) == epoch {
            let (a, b) = piece(logits.len(), next);
            // written by whoever claimed the piece, published by its done flag
            for &x in unsafe { std::slice::from_raw_parts((j.w.load(Relaxed) as *const f64).add(a), b - a) } {
                sum += x;
            }
            next += 1;
        } else if !j.run_one() {
            std::hint::spin_loop();
        }
    }
    sum
}

/// inputs at least this long use the helpers
const PAR_MIN: usize = 16384;
/// pieces per weights pass (~2K values each for the 129K vocabulary)
const PIECES: usize = 64;

/// values a..b of piece p
fn piece(n: usize, p: usize) -> (usize, usize) {
    let s = n.div_ceil(PIECES);
    ((p * s).min(n), ((p + 1) * s).min(n))
}

/// The weights pass being computed: its inputs and output, a claim counter (epoch << 32 | next piece) and, per piece,
/// the epoch it was last done in. A claimed piece's inputs stay valid: the caller does not return before every piece
/// of its epoch is done, and claims taken after that are invalid (piece >= PIECES) or belong to the next epoch.
struct Job {
    claim: AtomicU64,
    logits: AtomicUsize,
    len: AtomicUsize,
    w: AtomicUsize,
    mx: AtomicU32,
    inv_t: AtomicU64,
    done: [AtomicU64; PIECES],
}

impl Job {
    /// claim and compute one piece; false when none is left
    fn run_one(&self) -> bool {
        if (self.claim.load(Relaxed) & 0xffff_ffff) as usize >= PIECES {
            return false;
        }
        let c = self.claim.fetch_add(1, AcqRel);
        let (epoch, p) = (c >> 32, (c & 0xffff_ffff) as usize);
        if p >= PIECES {
            return false;
        }
        let n = self.len.load(Relaxed);
        let (a, b) = piece(n, p);
        let (mx, inv_t) = (f32::from_bits(self.mx.load(Relaxed)), f64::from_bits(self.inv_t.load(Relaxed)));
        let l = unsafe { std::slice::from_raw_parts((self.logits.load(Relaxed) as *const f32).add(a), b - a) };
        let w = unsafe { std::slice::from_raw_parts_mut((self.w.load(Relaxed) as *mut f64).add(a), b - a) };
        for (o, &x) in w.iter_mut().zip(l) {
            *o = weight(x, mx, inv_t);
        }
        self.done[p].store(epoch, Release);
        true
    }
}

struct Helpers {
    job: &'static Job,
    threads: Vec<std::thread::Thread>,
    /// one weights pass at a time (tests sample from several threads)
    lock: Mutex<()>,
}

static HELPERS: LazyLock<Helpers> = LazyLock::new(|| {
    let job: &'static Job = Box::leak(Box::new(Job {
        claim: AtomicU64::new(PIECES as u64),
        logits: AtomicUsize::new(0),
        len: AtomicUsize::new(0),
        w: AtomicUsize::new(0),
        mx: AtomicU32::new(0),
        inv_t: AtomicU64::new(0),
        done: std::array::from_fn(|_| AtomicU64::new(0)),
    }));
    let threads = crate::cpu::pool::sample_cpus()
        .iter()
        .map(|&cpu| {
            std::thread::Builder::new()
                .name("sample-exp".into())
                .spawn(move || {
                    crate::cpu::pool::pin_to(cpu);
                    loop {
                        std::thread::park();
                        while job.run_one() {}
                    }
                })
                .expect("spawn sampler helper")
                .thread()
                .clone()
        })
        .collect();
    Helpers { job, threads, lock: Mutex::new(()) }
});

/// Index of the first largest non-NaN logit (0 if there is none). The maximum vectorized, then the first
/// position equal to it: the same index as a scan keeping the first strictly larger value (zeros of either sign
/// compare equal in both).
pub fn argmax(logits: &[f32]) -> u32 {
    let mx = max_non_nan(logits);
    if !(mx > f32::NEG_INFINITY) {
        return 0;
    }
    let c = logits.chunks(64).position(|c| c.iter().fold(false, |a, &v| a | (v == mx))).unwrap();
    (c * 64 + logits[c * 64..].iter().position(|&v| v == mx).unwrap()) as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    fn logits() -> Vec<f32> {
        // probabilities at T=1 ~ softmax([3, 2, 1, 0, -1, ...])
        let mut l = vec![-10.0f32; 1000];
        l[17] = 3.0;
        l[400] = 2.0;
        l[3] = 1.0;
        l[999] = 0.0;
        l
    }

    fn hist(s: &mut Sampler, l: &[f32], n: usize) -> std::collections::HashMap<u32, usize> {
        let mut h = std::collections::HashMap::new();
        for _ in 0..n {
            *h.entry(s.sample(l)).or_insert(0) += 1;
        }
        h
    }

    #[test]
    fn greedy_is_argmax() {
        let l = logits();
        let mut s = Sampler::new(0.0, 0.9, Some(1));
        for _ in 0..10 {
            assert_eq!(s.sample(&l), 17);
        }
        assert_eq!(argmax(&[f32::NAN, 1.0, 2.0, -1.0]), 2);
    }

    #[test]
    fn seeded_is_deterministic() {
        let l = logits();
        let a: Vec<u32> = { let mut s = Sampler::new(1.0, 1.0, Some(42)); (0..200).map(|_| s.sample(&l)).collect() };
        let b: Vec<u32> = { let mut s = Sampler::new(1.0, 1.0, Some(42)); (0..200).map(|_| s.sample(&l)).collect() };
        let c: Vec<u32> = { let mut s = Sampler::new(1.0, 1.0, Some(43)); (0..200).map(|_| s.sample(&l)).collect() };
        assert_eq!(a, b);
        assert_ne!(a, c);
    }

    #[test]
    fn temperature_matches_softmax() {
        let l = logits();
        let n = 200_000;
        let h = hist(&mut Sampler::new(1.0, 1.0, Some(7)), &l, n);
        let z: f64 = l.iter().map(|&x| (x as f64).exp()).sum();
        for i in [17u32, 400, 3, 999] {
            let p = (l[i as usize] as f64).exp() / z;
            let got = *h.get(&i).unwrap_or(&0) as f64 / n as f64;
            assert!((got - p).abs() < 0.01, "token {i}: {got} vs {p}");
        }
        // T=0.5 sharpens: the top token gets more mass than at T=1
        let h2 = hist(&mut Sampler::new(0.5, 1.0, Some(7)), &l, 20_000);
        assert!(h2[&17] as f64 / 20_000.0 > 0.85);
    }

    #[test]
    fn top_k_keeps_the_k_largest() {
        let mut l = vec![0.5, 3.0, -1.0, 2.0, f32::NAN, 2.0, 1.0];
        top_k_mask(&mut l, 3);
        let kept: Vec<usize> = (0..l.len()).filter(|&i| l[i] > f32::NEG_INFINITY).collect();
        assert_eq!(kept, [1, 3, 5]);
        // top_k 1 at any temperature is the argmax
        let l = logits();
        let p = GenParams {
            max_new: 1,
            temperature: 1.5,
            top_p: 1.0,
            top_k: 1,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            seed: Some(1),
            stop_token_ids: vec![],
            hesitation: None,
            ablate: None,
            images: Default::default(),
            logprobs: None,
            progress: false,
            qwen_images: Default::default(),
            think_stop: None,
            text_stop: None,
        };
        let mut picker = Picker::new(&p);
        for _ in 0..50 {
            assert_eq!(picker.pick(&mut l.clone()), argmax(&l));
        }
    }

    #[test]
    fn top_p_truncates() {
        let l = logits();
        // p(17) ~ 0.64, p(400) ~ 0.24: top_p 0.5 keeps only 17, 0.8 keeps {17, 400}
        let h = hist(&mut Sampler::new(1.0, 0.5, Some(3)), &l, 5_000);
        assert_eq!(h.len(), 1);
        assert!(h.contains_key(&17));
        let h = hist(&mut Sampler::new(1.0, 0.8, Some(3)), &l, 20_000);
        assert_eq!(h.keys().copied().collect::<std::collections::BTreeSet<_>>(), [17, 400].into());
        let r = h[&17] as f64 / h[&400] as f64; // renormalized ratio stays e^1
        assert!((r - std::f64::consts::E).abs() < 0.2, "{r}");
    }

    #[test]
    fn top_p_grows_past_initial_k() {
        // flat distribution over 129k tokens: the nucleus is far larger than the first top-k window
        let l = vec![0.0f32; 129_280];
        let mut s = Sampler::new(1.0, 0.95, Some(9));
        let mut seen = std::collections::HashSet::new();
        for _ in 0..300 {
            let t = s.sample(&l);
            assert!((t as usize) < l.len());
            seen.insert(t);
        }
        assert!(seen.len() > 290);
    }

    /// Exact CPU simulation of `luma_topk128_stage1` + `luma_topk128_stage2` (bitonic256 streaming top-128),
    /// matching the GPU kernel's exact comparator, tie-break, NaN canonicalization, and non-finite flag.
    fn sim_gpu_topk128(logits: &[f32]) -> ([f32; 128], [i32; 128], bool) {
        #[inline]
        fn better(va: f32, ia: i32, vb: f32, ib: i32) -> bool {
            va > vb || (va == vb && ia < ib)
        }
        fn bitonic256_desc(sv: &mut [f32; 256], si: &mut [i32; 256]) {
            let mut k = 2usize;
            while k <= 256 {
                let mut j = k >> 1;
                while j > 0 {
                    for tid in 0..256 {
                        let ixj = tid ^ j;
                        if ixj > tid {
                            let asc = (tid & k) != 0;
                            let (va, ia, vb, ib) = (sv[tid], si[tid], sv[ixj], si[ixj]);
                            let swap = if asc { better(va, ia, vb, ib) } else { better(vb, ib, va, ia) };
                            if swap {
                                sv[tid] = vb;
                                si[tid] = ib;
                                sv[ixj] = va;
                                si[ixj] = ia;
                            }
                        }
                    }
                    j >>= 1;
                }
                k <<= 1;
            }
        }
        fn stream_merge(sv: &mut [f32; 256], si: &mut [i32; 256], chunk_v: &[f32; 256], chunk_i: &[i32; 256]) {
            let (tv, ti) = (sv[127], si[127]);
            let mut qual = [false; 256];
            let mut nq = 0usize;
            for tid in 0..256 {
                if better(chunk_v[tid], chunk_i[tid], tv, ti) {
                    qual[tid] = true;
                    nq += 1;
                }
            }
            if nq == 0 {
                return;
            }
            if nq <= 128 {
                for tid in 128..256 {
                    sv[tid] = f32::NEG_INFINITY;
                    si[tid] = i32::MAX;
                }
                let mut pos = 0usize;
                for tid in 0..256 {
                    if qual[tid] {
                        sv[128 + pos] = chunk_v[tid];
                        si[128 + pos] = chunk_i[tid];
                        pos += 1;
                    }
                }
                bitonic256_desc(sv, si);
            } else {
                for tid in 0..128 {
                    sv[128 + tid] = chunk_v[tid];
                    si[128 + tid] = chunk_i[tid];
                }
                bitonic256_desc(sv, si);
                for tid in 128..256 {
                    sv[tid] = chunk_v[tid];
                    si[tid] = chunk_i[tid];
                }
                bitonic256_desc(sv, si);
            }
        }

        let vocab = logits.len();
        let nblocks = vocab.div_ceil(256).clamp(1, 32);
        let chunk = (vocab.div_ceil(nblocks) + 255) & !255;
        let mut part_v = vec![f32::NEG_INFINITY; nblocks * 128];
        let mut part_i = vec![i32::MAX; nblocks * 128];
        let mut part_nf = vec![false; nblocks];

        for b in 0..nblocks {
            let start = b * chunk;
            let end = (start + chunk).min(vocab);
            let mut sv = [f32::NEG_INFINITY; 256];
            let mut si = [i32::MAX; 256];
            let mut nf = false;
            let mut base = start;
            while base < end {
                let mut cv = [f32::NEG_INFINITY; 256];
                let mut ci = [i32::MAX; 256];
                for tid in 0..256 {
                    let idx = base + tid;
                    if idx < end {
                        let raw = logits[idx];
                        if !raw.is_finite() {
                            nf = true;
                        }
                        cv[tid] = if raw.is_nan() { f32::NEG_INFINITY } else { raw };
                        ci[tid] = idx as i32;
                    }
                }
                stream_merge(&mut sv, &mut si, &cv, &ci);
                base += 256;
            }
            part_v[b * 128..(b + 1) * 128].copy_from_slice(&sv[..128]);
            part_i[b * 128..(b + 1) * 128].copy_from_slice(&si[..128]);
            part_nf[b] = nf;
        }

        let total = nblocks * 128;
        let mut sv = [f32::NEG_INFINITY; 256];
        let mut si = [i32::MAX; 256];
        let mut base = 0;
        while base < total {
            let mut cv = [f32::NEG_INFINITY; 256];
            let mut ci = [i32::MAX; 256];
            for tid in 0..256 {
                let idx = base + tid;
                if idx < total {
                    cv[tid] = part_v[idx];
                    ci[tid] = part_i[idx];
                }
            }
            stream_merge(&mut sv, &mut si, &cv, &ci);
            base += 256;
        }
        let mut out_v = [f32::NEG_INFINITY; 128];
        let mut out_i = [i32::MAX; 128];
        out_v.copy_from_slice(&sv[..128]);
        out_i.copy_from_slice(&si[..128]);
        (out_v, out_i, part_nf.into_iter().any(|x| x))
    }

    fn make_params(temperature: f32, top_p: f32, top_k: usize, presence_penalty: f32, seed: u64) -> GenParams {
        GenParams {
            max_new: 16,
            temperature,
            top_p,
            top_k,
            presence_penalty,
            frequency_penalty: 0.0,
            seed: Some(seed),
            stop_token_ids: vec![],
            hesitation: None,
            ablate: None,
            images: Default::default(),
            logprobs: None,
            progress: false,
            qwen_images: Default::default(),
            think_stop: None,
            text_stop: None,
        }
    }

    #[test]
    fn can_use_topk_gate() {
        // Greedy (T <= 0) stays on pinned-host argmax rather than running GPU top-128 bitonic sort
        assert!(!Picker::new(&make_params(0.0, 0.95, 0, 0.0, 1)).can_use_topk(128));
        assert!(!Picker::new(&make_params(-1.0, 0.95, 40, 0.0, 1)).can_use_topk(128));
        assert!(Picker::new(&make_params(0.7, 0.95, 1, 0.0, 1)).can_use_topk(128));
        assert!(Picker::new(&make_params(0.7, 0.95, 40, 0.0, 1)).can_use_topk(128));
        assert!(Picker::new(&make_params(0.7, 0.95, 128, 0.0, 1)).can_use_topk(128));
        // top_k = 0 (unbounded) or > max_k with T > 0 cannot use top_k
        assert!(!Picker::new(&make_params(0.7, 0.95, 0, 0.0, 1)).can_use_topk(128));
        assert!(!Picker::new(&make_params(0.7, 0.95, 129, 0.0, 1)).can_use_topk(128));
        // presence, frequency penalty or hesitation disables top_k
        assert!(!Picker::new(&make_params(0.7, 0.95, 40, 0.5, 1)).can_use_topk(128));
        let mut fp = make_params(0.7, 0.95, 40, 0.0, 1);
        fp.frequency_penalty = 0.25;
        assert!(!Picker::new(&fp).can_use_topk(128));
        fp.frequency_penalty = -0.25;
        assert!(!Picker::new(&fp).can_use_topk(128));
        let mut hp = make_params(0.7, 0.95, 40, 0.0, 1);
        hp.hesitation = Some(super::super::engine::Hesitation {
            ids: std::sync::Arc::new(vec![10]),
            lambda: 1.0,
            close: 2,
        });
        assert!(!Picker::new(&hp).can_use_topk(128));
    }

    #[test]
    fn pick_topk_bit_exact_full_vocab() {
        const VOCAB: usize = 129_280;
        let mut rng = Rng(0xfeed_face_cafe_babe);
        let mut base_logits = Vec::with_capacity(VOCAB);
        for i in 0..VOCAB {
            // Distinct realistic logit distribution with sharp peaks + long tail
            let u = (rng.next_u64() >> 40) as f32 / (1u64 << 24) as f32;
            let mut v = (u - 0.5) * 18.0;
            if i % 1021 == 0 {
                v += 12.0;
            }
            base_logits.push(v);
        }

        // 1. Adversarial greedy cases (ties, -0.0/+0.0, NaN, +INF, all-NaN, all-equal, small vocab)
        let greedy_cases: Vec<Vec<f32>> = vec![
            base_logits.clone(),
            vec![f32::NAN; 512],
            vec![f32::NEG_INFINITY; 300],
            vec![0.0; 500],
            vec![-0.0, 0.0, -1.0, 0.0],
            vec![f32::NAN, 1.0, 2.0, -1.0],
            vec![1.0, f32::INFINITY, 5.0, f32::INFINITY],
            {
                let mut l = vec![-5.0f32; VOCAB];
                l[10] = 7.25;
                l[50_000] = 7.25;
                l[129_279] = 7.25;
                l[777] = f32::NAN;
                l
            },
        ];
        for (ci, logits) in greedy_cases.iter().enumerate() {
            let (vals, ids, nf) = sim_gpu_topk128(logits);
            let expected_nf = logits.iter().any(|x| !x.is_finite());
            assert_eq!(nf, expected_nf, "case {ci} non_finite mismatch");
            let mut p_full = Picker::new(&make_params(0.0, 0.95, 0, 0.0, 1));
            let mut p_topk = Picker::new(&make_params(0.0, 0.95, 0, 0.0, 1));
            let got_full = p_full.pick(&mut logits.clone());
            let got_topk = p_topk.pick_topk(&vals, &ids);
            assert_eq!(got_topk, got_full, "greedy case {ci} mismatch");
        }

        // 2. Sampled decode across 129,280 vocab: top_k in {1, 20, 40, 128}, temperatures, top_p, seeds, multi-step
        let (vals, ids, nf) = sim_gpu_topk128(&base_logits);
        assert!(!nf);
        for &top_k in &[1usize, 20, 40, 128] {
            for &temp in &[0.3f32, 0.7, 1.0, 1.5] {
                for &top_p in &[0.5f32, 0.9, 0.95, 1.0] {
                    for &seed in &[1u64, 42, 999_999] {
                        let params = make_params(temp, top_p, top_k, 0.0, seed);
                        let mut p_full = Picker::new(&params);
                        let mut p_topk = Picker::new(&params);
                        assert!(p_topk.can_use_topk(128));
                        // Run 5 consecutive draws to verify exact RNG state lockstep too!
                        for step in 0..5 {
                            let got_full = p_full.pick(&mut base_logits.clone());
                            let got_topk = p_topk.pick_topk(&vals, &ids);
                            assert_eq!(
                                got_topk, got_full,
                                "top_k={top_k} temp={temp} top_p={top_p} seed={seed} step={step}"
                            );
                        }
                    }
                }
            }
        }

        // 3. Ties at the top_k boundary (e.g. top_k=20 with 5-way tie at rank 20)
        let mut tied = base_logits.clone();
        let cut = vals[19];
        for idx in [100usize, 2000, 40_000, 90_000] {
            tied[idx] = cut;
        }
        let (tvals, tids, _) = sim_gpu_topk128(&tied);
        for &top_p in &[1.0f32] {
            let params = make_params(0.8, top_p, 20, 0.0, 77);
            let mut p_full = Picker::new(&params);
            let mut p_topk = Picker::new(&params);
            for step in 0..10 {
                assert_eq!(p_topk.pick_topk(&tvals, &tids), p_full.pick(&mut tied.clone()), "tied boundary step {step}");
            }
        }

        // 4. Non-finite +INF / NaN with temperature > 0
        let mut nf_logits = base_logits.clone();
        nf_logits[42] = f32::INFINITY;
        nf_logits[99] = f32::NAN;
        let (nvals, nids, nnf) = sim_gpu_topk128(&nf_logits);
        assert!(nnf);
        let params = make_params(0.8, 0.95, 40, 0.0, 123);
        let mut p_full = Picker::new(&params);
        let mut p_topk = Picker::new(&params);
        assert_eq!(p_topk.pick_topk(&nvals, &nids), p_full.pick(&mut nf_logits.clone()));
    }

    #[test]
    fn frequency_and_presence_penalty_math() {
        // Greedy with frequency_penalty = 1.0:
        // base logits: tok 0 = 5.0, tok 1 = 3.5, tok 2 = 2.0
        // step 1: counts=[]         -> [5.0, 3.5, 2.0] -> picks 0 (count[0]=1)
        // step 2: counts=[(0,1)]    -> [4.0, 3.5, 2.0] -> picks 0 (count[0]=2)
        // step 3: counts=[(0,2)]    -> [3.0, 3.5, 2.0] -> picks 1 (count[1]=1)
        // step 4: counts=[(0,2),(1,1)] -> [3.0, 2.5, 2.0] -> picks 0 (count[0]=3)
        // step 5: counts=[(0,3),(1,1)] -> [2.0, 2.5, 2.0] -> picks 1 (count[1]=2)
        // step 6: counts=[(0,3),(1,2)] -> [2.0, 1.5, 2.0] -> tie 0 vs 2 -> picks 0 (first argmax, count[0]=4)
        // step 7: counts=[(0,4),(1,2)] -> [1.0, 1.5, 2.0] -> picks 2 (count[2]=1)
        let mut p = make_params(0.0, 1.0, 0, 0.0, 1);
        p.frequency_penalty = 1.0;
        let mut picker = Picker::new(&p);
        let base = vec![5.0f32, 3.5, 2.0];
        let got: Vec<u32> = (0..7).map(|_| picker.pick(&mut base.clone())).collect();
        assert_eq!(got, vec![0, 0, 1, 0, 1, 0, 2]);
        assert_eq!(picker.counts, vec![(0, 4), (1, 2), (2, 1)]);

        // Combined presence = 0.5 and frequency = 1.0:
        // step 1: [5.0, 3.5, 2.0] -> picks 0 (penalty next = 0.5 + 1.0*1 = 1.5 -> 3.5, tie with 1 -> picks 0)
        // step 2: [3.5, 3.5, 2.0] -> picks 0 (penalty next = 0.5 + 1.0*2 = 2.5 -> 2.5)
        // step 3: [2.5, 3.5, 2.0] -> picks 1 (penalty next for 1 = 1.5 -> 2.0)
        // step 4: [2.5, 2.0, 2.0] -> picks 0 (penalty next for 0 = 3.5 -> 1.5)
        // step 5: [1.5, 2.0, 2.0] -> picks 1 (tie 1 vs 2 -> picks 1)
        let mut p2 = make_params(0.0, 1.0, 0, 0.5, 1);
        p2.frequency_penalty = 1.0;
        let mut picker2 = Picker::new(&p2);
        let got2: Vec<u32> = (0..5).map(|_| picker2.pick(&mut base.clone())).collect();
        assert_eq!(got2, vec![0, 0, 1, 0, 1]);

        // Negative frequency_penalty boosts already-picked tokens; zero penalties keep counts empty.
        let mut p3 = make_params(0.0, 1.0, 0, 0.0, 1);
        p3.frequency_penalty = -1.0;
        let mut picker3 = Picker::new(&p3);
        let mut l = vec![5.0f32, 4.5];
        assert_eq!(picker3.pick(&mut l), 0);
        let mut l2 = vec![4.2f32, 4.5];
        // token 0 boosted by +1.0 -> 5.2 > 4.5
        assert_eq!(picker3.pick(&mut l2), 0);

        let p0 = make_params(0.0, 1.0, 0, 0.0, 1);
        let mut picker0 = Picker::new(&p0);
        assert_eq!(picker0.pick(&mut base.clone()), 0);
        assert!(picker0.counts.is_empty(), "counts must stay empty when penalties are 0");
    }

    /// Exact CPU simulation of `luma_sample_full_stage1/2/3`.
    fn sim_gpu_sample_full(logits: &[f32], inv_t: f64, u: f64) -> (u32, bool) {
        let vocab = logits.len();
        let nblocks = vocab.div_ceil(2048).clamp(1, 256);
        let chunk = vocab.div_ceil(nblocks);
        let mut part_max = vec![f32::NEG_INFINITY; nblocks];
        let mut part_argmax = vec![0i32; nblocks];
        let mut part_nf = vec![0i32; nblocks];

        for b in 0..nblocks {
            let start = b * chunk;
            let end = (start + chunk).min(vocab);
            let mut best_v = f32::NEG_INFINITY;
            let mut best_i = i32::MAX;
            let mut nf = 0;
            for idx in start..end {
                let raw = logits[idx];
                if !raw.is_finite() {
                    nf = 1;
                }
                if raw > best_v || (raw == best_v && (idx as i32) < best_i) {
                    best_v = raw;
                    best_i = idx as i32;
                }
            }
            part_max[b] = best_v;
            part_argmax[b] = if best_v > f32::NEG_INFINITY { best_i } else { 0 };
            part_nf[b] = nf;
        }

        // Stage 2 global reduction + per-block exp sum
        let mut mx = f32::NEG_INFINITY;
        let mut global_argmax = i32::MAX;
        let mut any_nf = 0;
        for b in 0..nblocks {
            if part_nf[b] != 0 {
                any_nf = 1;
            }
            let (v, i) = (part_max[b], part_argmax[b]);
            if v > mx || (v == mx && i < global_argmax) {
                mx = v;
                global_argmax = i;
            }
        }
        let global_argmax = if mx > f32::NEG_INFINITY { global_argmax } else { 0 };
        if !mx.is_finite() {
            return (global_argmax as u32, any_nf != 0);
        }
        let mut part_sum = vec![0.0f64; nblocks];
        let mut part_last = vec![-1i32; nblocks];
        for b in 0..nblocks {
            let start = b * chunk;
            let end = (start + chunk).min(vocab);
            let mut tsum = [0.0f64; 256];
            let mut tlast = [-1i32; 256];
            for tid in 0..256 {
                let mut idx = start + tid;
                while idx < end {
                    let raw = logits[idx];
                    let w = if raw.is_nan() { 0.0 } else { ((raw - mx) as f64 * inv_t).exp() };
                    tsum[tid] += w;
                    if w > 0.0 {
                        tlast[tid] = idx as i32;
                    }
                    idx += 256;
                }
            }
            let mut stride = 128;
            while stride > 0 {
                for tid in 0..stride {
                    tsum[tid] += tsum[tid + stride];
                    if tlast[tid + stride] > tlast[tid] {
                        tlast[tid] = tlast[tid + stride];
                    }
                }
                stride >>= 1;
            }
            part_sum[b] = tsum[0];
            part_last[b] = tlast[0];
        }

        // Stage 3
        let mut total_sum = 0.0f64;
        let mut last_blk = -1i32;
        for b in 0..nblocks {
            total_sum += part_sum[b];
            if part_last[b] >= 0 {
                last_blk = b as i32;
            }
        }
        let mut r = u * total_sum;
        let mut target_blk = -1i32;
        for b in 0..nblocks {
            let ps = part_sum[b];
            if ps > 0.0 {
                if r - ps < 0.0 {
                    target_blk = b as i32;
                    break;
                }
                r -= ps;
            }
        }
        if target_blk < 0 {
            let tok = if last_blk >= 0 { part_last[last_blk as usize] } else { global_argmax };
            return (tok as u32, any_nf != 0);
        }
        let tb = target_blk as usize;
        let start = tb * chunk;
        let end = (start + chunk).min(vocab);
        let mut picked = if part_last[tb] >= 0 {
            part_last[tb]
        } else if last_blk >= 0 {
            part_last[last_blk as usize]
        } else {
            global_argmax
        };
        for idx in start..end {
            let raw = logits[idx];
            let p = if raw.is_nan() { 0.0 } else { ((raw - mx) as f64 * inv_t).exp() };
            if p > 0.0 {
                picked = idx as i32;
                r -= p;
                if r < 0.0 {
                    break;
                }
            }
        }
        (picked as u32, any_nf != 0)
    }

    /// Exact CPU simulation of `luma_sum_exp_stage1/2`.
    fn sim_gpu_sum_exp(logits: &[f32], mx: f32, inv_t: f64) -> f64 {
        if !mx.is_finite() {
            return 0.0;
        }
        let vocab = logits.len();
        let nblocks = vocab.div_ceil(2048).clamp(1, 256);
        let chunk = vocab.div_ceil(nblocks);
        let mut total = 0.0f64;
        for b in 0..nblocks {
            let start = b * chunk;
            let end = (start + chunk).min(vocab);
            let mut tsum = [0.0f64; 256];
            for tid in 0..256 {
                let mut idx = start + tid;
                while idx < end {
                    let raw = logits[idx];
                    tsum[tid] += if raw.is_nan() { 0.0 } else { ((raw - mx) as f64 * inv_t).exp() };
                    idx += 256;
                }
            }
            let mut stride = 128;
            while stride > 0 {
                for tid in 0..stride {
                    tsum[tid] += tsum[tid + stride];
                }
                stride >>= 1;
            }
            total += tsum[0];
        }
        total
    }

    #[test]
    fn can_use_gpu_sample_gates() {
        // Full categorical: top_k == 0, T > 0 finite, top_p >= 1.0 (or NaN), no penalties/hesitation
        assert!(Picker::new(&make_params(0.7, 1.0, 0, 0.0, 1)).can_use_gpu_sample_full());
        assert!(Picker::new(&make_params(1.2, 1.5, 0, 0.0, 1)).can_use_gpu_sample_full());
        assert!(Picker::new(&make_params(0.7, f32::NAN, 0, 0.0, 1)).can_use_gpu_sample_full());
        assert!(!Picker::new(&make_params(0.7, 0.95, 0, 0.0, 1)).can_use_gpu_sample_full());
        assert!(!Picker::new(&make_params(0.0, 1.0, 0, 0.0, 1)).can_use_gpu_sample_full());
        assert!(!Picker::new(&make_params(f32::INFINITY, 1.0, 0, 0.0, 1)).can_use_gpu_sample_full());
        assert!(!Picker::new(&make_params(0.7, 1.0, 40, 0.0, 1)).can_use_gpu_sample_full());
        assert!(!Picker::new(&make_params(0.7, 1.0, 0, 0.2, 1)).can_use_gpu_sample_full());

        // Top-K nucleus: top_k == 0, T > 0 finite, top_p < 1.0, max_k > 0, no penalties/hesitation
        assert!(Picker::new(&make_params(0.7, 0.95, 0, 0.0, 1)).can_use_gpu_topk_nucleus(128));
        assert!(Picker::new(&make_params(0.7, 0.0, 0, 0.0, 1)).can_use_gpu_topk_nucleus(128));
        assert!(!Picker::new(&make_params(0.7, 0.95, 0, 0.0, 1)).can_use_gpu_topk_nucleus(0));
        assert!(!Picker::new(&make_params(0.7, 1.0, 0, 0.0, 1)).can_use_gpu_topk_nucleus(128));
        assert!(!Picker::new(&make_params(0.7, f32::NAN, 0, 0.0, 1)).can_use_gpu_topk_nucleus(128));
        assert!(!Picker::new(&make_params(0.0, 0.95, 0, 0.0, 1)).can_use_gpu_topk_nucleus(128));
        assert!(!Picker::new(&make_params(0.7, 0.95, 40, 0.0, 1)).can_use_gpu_topk_nucleus(128));
        assert!(!Picker::new(&make_params(0.7, 0.95, 0, 0.2, 1)).can_use_gpu_topk_nucleus(128));

        let mut fp = make_params(0.7, 1.0, 0, 0.0, 1);
        fp.frequency_penalty = 0.25;
        assert!(!Picker::new(&fp).can_use_gpu_sample_full());
        fp.top_p = 0.95;
        assert!(!Picker::new(&fp).can_use_gpu_topk_nucleus(128));

        let mut hp = make_params(0.7, 1.0, 0, 0.0, 1);
        hp.hesitation = Some(super::super::engine::Hesitation { ids: std::sync::Arc::new(vec![10]), lambda: 1.0, close: 2 });
        assert!(!Picker::new(&hp).can_use_gpu_sample_full());
        hp.top_p = 0.95;
        assert!(!Picker::new(&hp).can_use_gpu_topk_nucleus(128));
    }

    #[test]
    fn pick_topk_nucleus_exact_and_fallback() {
        const VOCAB: usize = 129_280;
        let mut rng = Rng(0x1234_5678_9abc_def0);
        let mut base_logits = Vec::with_capacity(VOCAB);
        for i in 0..VOCAB {
            let u = (rng.next_u64() >> 40) as f32 / (1u64 << 24) as f32;
            let mut v = (u - 0.5) * 18.0;
            if i % 1021 == 0 {
                v += 12.0;
            }
            base_logits.push(v);
        }
        let (vals, ids, nf) = sim_gpu_topk128(&base_logits);
        assert!(!nf);

        // 1. Exact match vs pick() across temperatures, top_p, seeds, and multi-step RNG lockstep
        for &temp in &[0.3f32, 0.7, 1.0, 1.5] {
            let inv_t = 1.0 / temp as f64;
            let sum_exp = sim_gpu_sum_exp(&base_logits, vals[0], inv_t);
            for &top_p in &[0.0f32, 0.5, 0.9, 0.95] {
                for &seed in &[1u64, 42, 999_999] {
                    let params = make_params(temp, top_p, 0, 0.0, seed);
                    let mut p_full = Picker::new(&params);
                    let mut p_nuc = Picker::new(&params);
                    assert!(p_nuc.can_use_gpu_topk_nucleus(128));
                    for step in 0..5 {
                        let want = p_full.pick(&mut base_logits.clone());
                        let got = p_nuc.pick_topk_nucleus(&vals, &ids, sum_exp).unwrap_or_else(|| p_nuc.pick(&mut base_logits.clone()));
                        assert_eq!(got, want, "temp={temp} top_p={top_p} seed={seed} step={step}");
                    }
                }
            }
        }

        // 2. Flat distribution: nucleus needs >> 128 tokens -> MUST return None without consuming RNG!
        let flat = vec![0.0f32; VOCAB];
        let (fvals, fids, _) = sim_gpu_topk128(&flat);
        let fsum = sim_gpu_sum_exp(&flat, fvals[0], 1.0);
        let params = make_params(1.0, 0.95, 0, 0.0, 777);
        let mut p_ref = Picker::new(&params);
        let mut p_nuc = Picker::new(&params);
        let rng_before = p_nuc.sampler.rng.0;
        assert_eq!(p_nuc.pick_topk_nucleus(&fvals, &fids, fsum), None);
        assert_eq!(p_nuc.sampler.rng.0, rng_before, "flat fallback must not advance RNG");
        // Falling back to pick() matches p_ref exactly (identical RNG state)
        assert_eq!(p_nuc.pick(&mut flat.clone()), p_ref.pick(&mut flat.clone()));

        // 3. Boundary tie: top-2 cover top_p, but rank 1 == rank 2 -> MUST return None without consuming RNG!
        let mut tied = vec![-20.0f32; 500];
        tied[10] = 5.0;
        tied[20] = 4.0;
        tied[30] = 4.0;
        let (tvals, tids, _) = sim_gpu_topk128(&tied);
        let tsum = sim_gpu_sum_exp(&tied, tvals[0], 1.0);
        let params = make_params(1.0, 0.75, 0, 0.0, 888);
        let mut p_ref = Picker::new(&params);
        let mut p_nuc = Picker::new(&params);
        let rng_before = p_nuc.sampler.rng.0;
        assert_eq!(p_nuc.pick_topk_nucleus(&tvals, &tids, tsum), None);
        assert_eq!(p_nuc.sampler.rng.0, rng_before, "tie fallback must not advance RNG");
        assert_eq!(p_nuc.pick(&mut tied.clone()), p_ref.pick(&mut tied.clone()));

        // 4. NaN / -inf / +inf / all-NaN / all--inf / empty edge cases
        let edge_cases: Vec<Vec<f32>> = vec![
            vec![f32::NAN; 512],
            vec![f32::NEG_INFINITY; 512],
            {
                let mut v = base_logits.clone();
                v[42] = f32::INFINITY;
                v[99] = f32::NAN;
                v
            },
            {
                let mut v = base_logits.clone();
                v[123] = f32::NAN;
                v[456] = f32::NEG_INFINITY;
                v
            },
        ];
        for (ci, logits) in edge_cases.iter().enumerate() {
            let (ev, ei, _) = sim_gpu_topk128(logits);
            let esum = sim_gpu_sum_exp(logits, ev[0], 1.0 / 0.8f64);
            let params = make_params(0.8, 0.95, 0, 0.0, 321);
            let mut p_ref = Picker::new(&params);
            let mut p_nuc = Picker::new(&params);
            let want = p_ref.pick(&mut logits.clone());
            let got = p_nuc.pick_topk_nucleus(&ev, &ei, esum).unwrap_or_else(|| p_nuc.pick(&mut logits.clone()));
            assert_eq!(got, want, "edge case {ci}");
            assert_eq!(p_nuc.sampler.rng.0, p_ref.sampler.rng.0, "edge case {ci} rng drift");
        }
        // Empty sentinel array -> Some(0) without touching RNG
        let mut p_empty = Picker::new(&make_params(0.8, 0.95, 0, 0.0, 1));
        assert_eq!(p_empty.pick_topk_nucleus(&[f32::NEG_INFINITY; 4], &[i32::MAX; 4], 1.0), Some(0));
    }

    #[test]
    fn sim_gpu_sample_full_exact() {
        const VOCAB: usize = 129_280;
        let mut rng = Rng(0xaaaa_bbbb_cccc_dddd);
        let mut base_logits = Vec::with_capacity(VOCAB);
        for i in 0..VOCAB {
            let u = (rng.next_u64() >> 40) as f32 / (1u64 << 24) as f32;
            let mut v = (u - 0.5) * 18.0;
            if i % 1021 == 0 {
                v += 12.0;
            }
            base_logits.push(v);
        }
        for &temp in &[0.3f32, 0.7, 1.0, 1.5] {
            let inv_t = 1.0 / temp as f64;
            for &seed in &[1u64, 42, 999_999] {
                let mut cpu = Sampler::new(temp, 1.0, Some(seed));
                let mut r_gpu = Rng::new(seed);
                for step in 0..10 {
                    let want = cpu.sample(&base_logits);
                    let (got, nf) = sim_gpu_sample_full(&base_logits, inv_t, r_gpu.next_f64());
                    assert!(!nf);
                    assert_eq!(got, want, "temp={temp} seed={seed} step={step}");
                }
            }
        }
        // NaN / +INF / -INF / all-NaN / boundary u
        let mut with_nan = base_logits.clone();
        with_nan[17] = f32::NAN;
        with_nan[50_000] = f32::NEG_INFINITY;
        let mut cpu = Sampler::new(0.8, 1.0, Some(99));
        let mut r_gpu = Rng::new(99);
        let (got, nf) = sim_gpu_sample_full(&with_nan, 1.0 / 0.8f64, r_gpu.next_f64());
        assert!(nf);
        assert_eq!(got, cpu.sample(&with_nan));

        assert_eq!(sim_gpu_sample_full(&vec![f32::NAN; 5000], 1.0, 0.5), (0, true));
        assert_eq!(sim_gpu_sample_full(&vec![f32::NEG_INFINITY; 5000], 1.0, 0.5), (0, true));
        let mut infs = vec![1.0f32; 5000];
        infs[2050] = f32::INFINITY;
        infs[4000] = f32::INFINITY;
        assert_eq!(sim_gpu_sample_full(&infs, 1.0, 0.5), (2050, true));
        let (tok_hi, nf_hi) = sim_gpu_sample_full(&base_logits, 1.0, 1.0 - 1e-16);
        assert!(!nf_hi && (tok_hi as usize) < VOCAB);
    }
}
