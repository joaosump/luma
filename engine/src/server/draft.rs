//! Drafts for several-token passes (gpumodel/pass.rs), copied from the conversation itself: where its last tokens came
//! before, what followed them there. Code being edited, file names, tool output quoted back: agents repeat a lot.
//!
//! Each drafted place is judged on its own: by how long the match behind it is, and by how many of the earlier places the
//! text matched agree on it. How often such drafts turned out right is learned as the replies go (`rates`), what a pass of
//! T tokens costs next to a step is measured (`timed`), and the drafts sent are those that make the most tokens per time.
//! A draft model's guesses at the same places are judged together with the copies (`SHARED`): a token both name is far surer than
//! either makes it, one the other source contradicts less sure.
//! Right or wrong, drafts change the speed alone: the caller compares them with the tokens it picks.

/// most tokens of a pass
pub const PASS_T: usize = 4;

/// tokens of a match at least
const MIN: usize = 1;
/// earlier matches compared, the longest `PLACES` among at most `WALK` latest occurrences of the same hash
const PLACES: usize = 7;
const WALK: usize = 256;
/// a match counts no longer than this
const LONGEST: usize = 64;
const BUCKETS: usize = 1 << 17;
/// One-token matches have their own rate, so common words do not dilute longer matches.
const LENGTHS: [usize; 8] = [2, 3, 4, 5, 6, 8, 12, 24];
const RIGHT: [f32; 9] = [0.10, 0.30, 0.40, 0.50, 0.60, 0.68, 0.75, 0.85, 0.95];
/// the same by agreement (`agreement`), as a factor
const AGREE: [f32; 6] = [1.0, 1.1, 1.2, 0.9, 0.7, 0.4];
/// what a pass of T tokens costs to begin with, in steps
const COST: [f32; PASS_T + 1] = [0.0, 1.0, 1.48, 1.95, 2.43];

/// A draft model's guesses count by their place and the probability it gave them
const PROBS: [f32; 11] = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.985];
/// The chance of a place, in log-odds: a constant, by the log-odds of the copy's and the guess's own rates, what it is past the
/// first place. Fitted by logistic regression of whether drafts were right.
type Fit = [f32; 4];
/// both sources name the token; they differ: the copy, the guess
const SHARED: [Fit; 3] = [[1.1, 0.35, 0.95, -0.4], [-1.45, 0.85, -0.25, -0.1], [-0.6, -0.25, 0.8, -0.8]];
/// one source alone, or behind a place where they differed: the copy, the guess
const ALONE: [Fit; 2] = [[-0.1, 0.9, 0.0, 0.0], [-0.05, 0.0, 0.95, -0.2]];
/// where asking the draft model has not paid lately, it is asked once in so many times all the same
const PROBE: u32 = 16;
/// a call may lose so many tokens by `worth` and is made all the same: what it teaches the rates is not counted there
const LOSS: f32 = 0.04;

/// what a draft's outcome counts for
#[derive(Clone, Copy)]
enum Key {
    Copy(usize, usize),
    Guess(usize, usize),
}

pub struct Drafter {
    /// the conversation: the prompt and the reply so far
    toks: Vec<u32>,
    /// Per last token, 1 + its last position; per position, the one before it.
    head: Vec<u32>,
    prev: Vec<u32>,
    /// [length][agreement]: drafts right and drafts seen, both decaying
    rates: [[(f32, f32); 6]; RIGHT.len()],
    /// [place][`PROBS`]: a draft model's guesses, the same
    guesses: [[(f32, f32); PROBS.len() + 1]; PASS_T - 1],
    /// what asking the draft model costs, in steps
    asked: f32,
    /// The tokens asking gained beyond those its time was worth: by the rate of the first copied token (0: none, then tenths),
    /// and what the conversation's last token adds to that. The times not asked.
    worth: [f32; 11],
    behind: Vec<f32>,
    skipped: u32,
    /// tokens per step made lately; tokens since the last `timed`, whether the draft model was asked for them
    pace: f32,
    got: usize,
    called: bool,
    /// the copied tokens, what their outcome counts for, their rates
    copied: Vec<(u32, Key, f32)>,
    /// what the copies alone promise beyond their time's worth
    copies: f32,
    /// ms of a step (0: none yet); a pass's cost in steps by its tokens
    step: f32,
    cost: [f32; PASS_T + 1],
    /// drafts whose outcome the next tokens tell: the rate they count for, the token
    open: [Vec<(Key, u32)>; 2],
    out: Vec<u32>,
}

fn bucket(t: u32) -> usize {
    t as usize % BUCKETS
}

/// `agree` of `of` matches have the token
fn agreement(agree: usize, of: usize) -> usize {
    match of {
        1 => 0,
        2 if agree == 2 => 1,
        _ if agree == of => 2,
        _ if 3 * agree >= 2 * of => 3,
        _ if 2 * agree >= of => 4,
        _ => 5,
    }
}

fn odds(p: f32) -> f32 {
    let p = p.clamp(0.005, 0.995);
    (p / (1.0 - p)).ln()
}

/// the chance `fit` gives a place, `later` than the first or not
fn chance(fit: &Fit, copy: f32, guess: f32, later: bool) -> f32 {
    let x = fit[0] + fit[1] * copy + fit[2] * guess + if later { fit[3] } else { 0.0 };
    1.0 / (1.0 + (-x).exp())
}

impl Default for Drafter {
    fn default() -> Self {
        // (every rate begins as if a few such drafts had been seen)
        let rates = std::array::from_fn(|l| std::array::from_fn(|a| (4.0 * (RIGHT[l] * AGREE[a]).min(0.97), 4.0)));
        let guesses = std::array::from_fn(|_| std::array::from_fn(|b| (2.0 * (if b > 0 { PROBS[b - 1] } else { 0.0 } + PROBS.get(b).unwrap_or(&1.0)), 4.0)));
        Drafter { toks: vec![], head: vec![0; BUCKETS], prev: vec![], rates, guesses, asked: 0.06, worth: [0.05; 11], behind: vec![0.0; BUCKETS], skipped: 0, pace: 1.15, got: 0, called: false, copied: vec![], copies: 0.0, step: 0.0, cost: COST, open: Default::default(), out: vec![] }
    }
}

impl Drafter {
    /// The conversation is `toks` from here on. What it shares with the last one from the start stays indexed.
    pub fn sync(&mut self, toks: &[u32]) {
        let same = self.toks.iter().zip(toks).take_while(|(a, b)| a == b).count();
        while self.toks.len() > same {
            let i = self.toks.len() - 1;
            self.head[bucket(self.toks[i])] = self.prev[i];
            self.toks.pop();
            self.prev.pop();
        }
        self.open = Default::default();
        toks[same..].iter().for_each(|&t| self.push(t));
        (self.got, self.called) = (0, false);
    }

    /// The conversation's next token; also how the last draft of it turned out
    pub fn push(&mut self, t: u32) {
        for open in &mut self.open {
            if open.is_empty() {
                continue;
            }
            let (key, d) = open.remove(0);
            let (right, seen) = match key {
                Key::Copy(l, a) => &mut self.rates[l][a],
                Key::Guess(j, b) => &mut self.guesses[j][b],
            };
            (*right, *seen) = (0.98 * *right + (d == t) as u32 as f32, 0.98 * *seen + 1.0);
            if d != t {
                open.clear();
            }
        }
        self.got += 1;
        self.toks.push(t);
        let i = self.toks.len() - 1;
        self.prev.push(std::mem::replace(&mut self.head[bucket(t)], i as u32 + 1));
    }

    /// The tokens worth sending with the conversation's last one, for a pass of at most `most` tokens; empty: a step
    pub fn draft(&mut self, most: usize) -> &[u32] {
        self.copy(most);
        self.copies = self.plan(most, &[]);
        &self.out
    }

    /// `copied`: what followed the conversation's last tokens where they came before
    fn copy(&mut self, most: usize) {
        self.copied.clear();
        let n = self.toks.len();
        if most < 2 || n <= MIN {
            return;
        }
        // the longest `PLACES` matches among up to `WALK` latest places the last tokens came before: (length, end)
        let last = n - 1;
        let mut at = [(0usize, 0usize); PLACES];
        let mut found = 0;
        let mut p = self.prev[last] as usize;
        for _ in 0..WALK {
            if p == 0 {
                break;
            }
            let e = p - 1;
            if self.toks[e] == self.toks[last] {
                let same = 1 + (1..LONGEST.min(e + 1)).take_while(|&k| self.toks[e - k] == self.toks[last - k]).count();
                if found < PLACES {
                    at[found] = (same, e);
                    found += 1;
                } else if let Some((idx, &(min_len, _))) = at.iter().enumerate().min_by_key(|&(_, &(l, pos))| (l, pos))
                    && same > min_len
                {
                    at[idx] = (same, e);
                }
            }
            p = self.prev[e] as usize;
        }
        // longest first, and latest first on equal lengths
        let mut at = &mut at[..found];
        at.sort_by_key(|&(l, pos)| (std::cmp::Reverse(l), std::cmp::Reverse(pos)));
        // Do not mix the weaker one-token votes into a longer suffix's confidence.
        if at.first().is_some_and(|m| m.0 > 1) {
            let n = at.partition_point(|m| m.0 > 1);
            at = &mut at[..n];
        }
        // per place: what followed the longest match (on a tie the token more of them have, then the latest one's)
        for j in 0..most.min(PASS_T) - 1 {
            // (a match that ends here has nothing after it yet)
            let next = |m: &(usize, usize)| (m.1 + 1 + j < n).then(|| self.toks[m.1 + 1 + j]);
            let Some(top) = at.iter().find(|m| next(m).is_some()).map(|m| m.0) else { break };
            let mut pick: Option<(usize, u32)> = None;
            for t in at.iter().filter(|m| m.0 == top).filter_map(next) {
                let c = at.iter().filter(|m| m.0 == top && next(m) == Some(t)).count();
                if pick.is_none_or(|(b, _)| c > b) {
                    pick = Some((c, t));
                }
            }
            let t = pick.unwrap().1;
            let of = at.len();
            let agree = {
                let mut k = 0;
                for i in 0..of {
                    if next(&at[i]) == Some(t) {
                        at.swap(k, i);
                        k += 1;
                    }
                }
                k
            };
            at = &mut at[..agree];
            let key = (LENGTHS.iter().filter(|&&l| top + j >= l).count(), agreement(agree, of));
            let (right, seen) = self.rates[key.0][key.1];
            self.copied.push((t, Key::Copy(key.0, key.1), right / seen));
        }
    }

    /// The drafts for `out` from the copies and a draft model's guesses: of each source's chain the length that brings the most
    /// tokens beyond those its time is worth at the pace of late; how many those are
    fn plan(&mut self, most: usize, guesses: &[(u32, f32)]) -> f32 {
        let over = |tokens: f32, t: usize| tokens - self.pace * (self.cost[t] + if t > 1 { 0.005 } else { 0.0 });
        let mut best = (over(1.0, 1), 0, 0);
        let mut chains = [(1.0f32, 1.0f32); 2];
        self.open.iter_mut().for_each(Vec::clear);
        // (places up to which the sources say the same)
        let mut same = 0;
        for j in 0..most.clamp(1, PASS_T) - 1 {
            let copy = self.copied.get(j).map(|&(t, key, rate)| (t, key, odds(rate)));
            let guess = guesses.get(j).map(|&(t, p)| {
                let b = PROBS.iter().filter(|&&x| p >= x).count();
                let (right, seen) = self.guesses[j][b];
                (t, Key::Guess(j, b), odds(right / seen))
            });
            let fits = match (copy, guess) {
                (Some(c), Some(g)) if same == j && c.0 == g.0 => {
                    same += 1;
                    [&SHARED[0]; 2]
                }
                (Some(_), Some(_)) if same == j => [&SHARED[1], &SHARED[2]],
                _ => [&ALONE[0], &ALONE[1]],
            };
            let odds = [copy, guess].map(|x| x.map_or(0.0, |x| x.2));
            for (w, x) in [copy, guess].into_iter().enumerate() {
                let Some((t, key, _)) = x else { continue };
                let (tokens, chain) = &mut chains[w];
                *chain *= chance(fits[w], odds[0], odds[1], j > 0);
                *tokens += *chain;
                self.open[w].push((key, t));
                let v = over(*tokens, j + 2);
                if v > best.0 {
                    best = (v, j + 1, w);
                }
            }
        }
        let (gain, sent, w) = best;
        self.out.clear();
        self.out.extend(self.open[w][..sent].iter().map(|x| x.1));
        // what the pass will tell: of the drafts sent and of the first one held back
        self.open[w].truncate(sent.max(1));
        self.open[1 - w].truncate(same.min(sent).max(1));
        gain
    }

    /// The drafts chosen last
    pub fn drafts(&self) -> &[u32] {
        &self.out
    }

    /// where `worth` and `behind` count now
    fn here(&self) -> (usize, usize) {
        (self.copied.first().map_or(0, |c| (c.2 * 10.0).ceil() as usize), self.toks.last().map_or(0, |&t| bucket(t)))
    }

    /// After `draft`: whether to ask a draft model as well
    pub fn ask(&mut self) -> bool {
        let (w, b) = self.here();
        if self.worth[w] + self.behind[b] > -LOSS {
            return true;
        }
        self.skipped += 1;
        self.skipped % PROBE == 0
    }

    /// After `draft`: a draft model's guesses at the same places and their probabilities, which took `ms`. The drafts are
    /// chosen anew from both.
    pub fn guessed(&mut self, most: usize, guesses: &[(u32, f32)], ms: f32) {
        if self.step > 0.0 {
            self.asked += 0.03 * ((ms / self.step).min(0.3) - self.asked);
        }
        self.called = true;
        let gain = self.plan(most, guesses) - self.copies - self.pace * self.asked;
        let (w, b) = self.here();
        let off = gain - self.worth[w] - self.behind[b];
        self.worth[w] += 0.01 * off;
        self.behind[b] += 0.1 * off;
    }

    /// A step (1) or a pass of `t` tokens took `ms`
    pub fn timed(&mut self, t: usize, ms: f32) {
        if t == 1 {
            self.step = if self.step == 0.0 { ms } else { self.step + 0.03 * (ms.min(3.0 * self.step) - self.step) };
        } else if self.step > 0.0 {
            let c = (ms / self.step).clamp(0.7 * COST[t], 1.5 * COST[t]);
            self.cost[t] += 0.03 * (c - self.cost[t]);
        }
        let cost = self.cost[t] + if self.called { self.asked } else { 0.0 };
        self.pace += 0.01 * (self.got as f32 - self.pace * cost);
        (self.got, self.called) = (0, false);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// drafts for the text's last token, with every rate at `p`
    fn drafts(d: &mut Drafter, p: f32) -> Vec<u32> {
        d.rates = [[(4.0 * p, 4.0); 6]; RIGHT.len()];
        d.draft(PASS_T).to_vec()
    }

    #[test]
    fn copies_what_followed() {
        let mut d = Drafter::default();
        d.sync(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 1, 2, 3]);
        assert_eq!(drafts(&mut d, 0.95), [4, 5, 6]);
        // too unlikely to pay for a pass
        assert!(drafts(&mut d, 0.4).is_empty());
        // worth one draft, not three
        assert_eq!(drafts(&mut d, 0.62), [4]);
        d.push(50);
        assert!(drafts(&mut d, 0.95).is_empty());
        assert!(d.draft(1).is_empty());
    }

    #[test]
    fn longest_match_then_majority_then_latest() {
        let mut d = Drafter::default();
        // "7 1 2 3" was followed by 10 once; "1 2 3" by 20 twice since
        d.sync(&[7, 1, 2, 3, 10, 11, 12, 30, 1, 2, 3, 20, 21, 22, 31, 1, 2, 3, 20, 21, 22, 7, 1, 2, 3]);
        assert_eq!(drafts(&mut d, 0.95), [10, 11, 12]);
        d.sync(&[1, 2, 3, 20, 21, 22, 30, 1, 2, 3, 20, 21, 22, 31, 1, 2, 3, 40, 41, 42, 32, 1, 2, 3]);
        assert_eq!(drafts(&mut d, 0.95), [20, 21, 22]);
        d.sync(&[1, 2, 3, 20, 21, 22, 30, 1, 2, 3, 40, 41, 42, 32, 1, 2, 3]);
        assert_eq!(drafts(&mut d, 0.95), [40, 41, 42]);
    }

    #[test]
    fn a_match_running_into_the_end() {
        // "5 5" matches one token back, where only one token follows
        let mut d = Drafter::default();
        d.sync(&[9, 5, 5, 5]);
        assert_eq!(drafts(&mut d, 0.95), [5]);
    }

    #[test]
    fn sync_is_a_fresh_index() {
        let texts: [&[u32]; 5] = [&[1, 2, 3, 4, 1, 2, 3], &[1, 2, 3, 4, 1, 2, 3, 9, 1, 2, 3], &[1, 2, 3, 4], &[5, 1, 2, 3], &[]];
        let mut d = Drafter::default();
        for t in texts {
            d.sync(t);
            let mut f = Drafter::default();
            f.sync(t);
            assert!(d.toks == f.toks && d.prev == f.prev && d.head == f.head, "{t:?}");
        }
    }

    #[test]
    fn learns_from_the_text() {
        let mut d = Drafter::default();
        d.sync(&[1, 2, 3, 4, 5, 6, 7, 1, 2, 3]);
        let key = (2, 0);
        let r = |d: &Drafter, k: (usize, usize)| d.rates[k.0][k.1].0 / d.rates[k.0][k.1].1;
        let before = r(&d, key);
        d.draft(PASS_T);
        d.push(4);
        assert!(r(&d, key) > before);
        let after = r(&d, key);
        d.sync(&[1, 2, 3, 4, 5, 6, 7, 1, 2, 3]);
        d.draft(PASS_T);
        d.push(99);
        assert!(r(&d, key) < after);
        assert!(d.open.iter().all(Vec::is_empty));
    }

    #[test]
    fn a_models_guesses_against_copies() {
        let mut d = Drafter::default();
        d.sync(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 1, 2, 3]);
        d.rates = [[(2.4, 4.0); 6]; RIGHT.len()];
        d.draft(PASS_T);
        assert!(d.ask());
        d.guessed(PASS_T, &[(40, 0.99), (50, 0.99), (60, 0.99)], 0.8);
        assert_eq!(d.drafts(), [40, 50, 60]);
        // both sources learn from the next token
        d.push(4);
        assert!(d.rates[2][0].0 / d.rates[2][0].1 > 0.6 && d.guesses[0][PROBS.len()].0 / d.guesses[0][PROBS.len()].1 < 0.99);
        // unlikely guesses leave the copies; where they always do, the model is soon asked no more, but for a probe
        d.sync(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 1, 2, 3]);
        d.rates = [[(3.8, 4.0); 6]; RIGHT.len()];
        d.draft(PASS_T);
        d.guessed(PASS_T, &[(40, 0.2), (50, 0.2), (60, 0.2)], 0.8);
        assert_eq!(d.drafts(), [4, 5, 6]);
        for _ in 0..50 {
            d.draft(PASS_T);
            d.guessed(PASS_T, &[(40, 0.2), (50, 0.2), (60, 0.2)], 0.8);
        }
        assert_eq!((0..2 * PROBE).filter(|_| d.ask()).count(), 2);
    }

    #[test]
    fn two_sources_naming_a_token_are_surer() {
        let mut d = Drafter::default();
        d.sync(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 1, 2, 3]);
        d.rates = [[(2.0, 4.0); 6]; RIGHT.len()];
        // neither is enough alone, nor are they where they differ
        assert!(d.draft(PASS_T).is_empty());
        d.guessed(PASS_T, &[(40, 0.45), (50, 0.45), (60, 0.45)], 0.8);
        assert!(d.drafts().is_empty());
        d.guessed(PASS_T, &[(4, 0.45), (50, 0.45), (60, 0.45)], 0.8);
        assert_eq!(d.drafts(), [4]);
    }

    #[test]
    fn asks_by_the_last_token() {
        let mut d = Drafter::default();
        for _ in 0..60 {
            for (last, p) in [(1000, 0.99), (2000, 0.05)] {
                d.sync(&[last]);
                d.draft(PASS_T);
                d.guessed(PASS_T, &[(40, p), (50, p), (60, p)], 0.8);
            }
        }
        let mut asks = |last| {
            d.sync(&[last]);
            d.draft(PASS_T);
            (0..PROBE).filter(|_| d.ask()).count()
        };
        assert_eq!((asks(1000), asks(2000)), (PROBE as usize, 1));
    }

    #[test]
    fn one_token_agreement_and_bucket_collisions() {
        let mut d = Drafter::default();
        d.sync(&[3, 5, 10, 7, 5, 10, 9, 5]);
        assert_eq!(drafts(&mut d, 0.65), [10]);
        d.sync(&[3, 5, 10, 7, 5, 10, 9, BUCKETS as u32 + 5]);
        assert!(drafts(&mut d, 0.95).is_empty());
    }

    #[test]
    fn costs_follow_the_clock() {
        let mut d = Drafter::default();
        for _ in 0..500 {
            d.timed(1, 10.0);
            d.timed(2, 14.0);
            // (one stall among many passes)
            d.timed(3, 20.0);
        }
        assert!((d.cost[2] - 1.4).abs() < 0.02 && (d.cost[3] - 2.0).abs() < 0.02, "{:?}", d.cost);
        d.timed(2, 1e6);
        assert!(d.cost[2] < 1.45);
    }
}
