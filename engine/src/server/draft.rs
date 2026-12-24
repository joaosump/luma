//! Drafts for several-token passes (gpumodel/pass.rs), copied from the conversation itself: where its last tokens came
//! before, what followed them there. Code being edited, file names, tool output quoted back: agents repeat a lot.
//!
//! Each drafted place is judged on its own: by how long the match behind it is, and by how many of the earlier places the
//! text matched agree on it. How often such drafts turned out right is learned as the replies go (`rates`), what a pass of
//! T tokens costs next to a step is measured (`timed`), and the drafts sent are those that make the most tokens per time.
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

pub struct Drafter {
    /// the conversation: the prompt and the reply so far
    toks: Vec<u32>,
    /// Per last token, 1 + its last position; per position, the one before it.
    head: Vec<u32>,
    prev: Vec<u32>,
    /// [length][agreement]: drafts right and drafts seen, both decaying
    rates: [[(f32, f32); 6]; RIGHT.len()],
    /// ms of a step (0: none yet); a pass's cost in steps by its tokens
    step: f32,
    cost: [f32; PASS_T + 1],
    /// drafts whose outcome the next tokens tell: the rate they count for, the token
    open: Vec<((usize, usize), u32)>,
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

impl Default for Drafter {
    fn default() -> Self {
        // (every rate begins as if a few such drafts had been seen)
        let rates = std::array::from_fn(|l| std::array::from_fn(|a| (4.0 * (RIGHT[l] * AGREE[a]).min(0.97), 4.0)));
        Drafter { toks: vec![], head: vec![0; BUCKETS], prev: vec![], rates, step: 0.0, cost: COST, open: vec![], out: vec![] }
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
        self.open.clear();
        toks[same..].iter().for_each(|&t| self.push(t));
    }

    /// The conversation's next token; also how the last draft of it turned out
    pub fn push(&mut self, t: u32) {
        if !self.open.is_empty() {
            let ((l, a), d) = self.open.remove(0);
            let (right, seen) = &mut self.rates[l][a];
            (*right, *seen) = (0.98 * *right + (d == t) as u32 as f32, 0.98 * *seen + 1.0);
            if d != t {
                self.open.clear();
            }
        }
        self.toks.push(t);
        let i = self.toks.len() - 1;
        self.prev.push(std::mem::replace(&mut self.head[bucket(t)], i as u32 + 1));
    }

    /// The tokens worth sending with the conversation's last one, for a pass of at most `most` tokens; empty: a step
    pub fn draft(&mut self, most: usize) -> &[u32] {
        self.out.clear();
        self.open.clear();
        let n = self.toks.len();
        if most < 2 || n <= MIN {
            return &self.out;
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
        let (mut tokens, mut chance, mut best, mut sent) = (1.0f32, 1.0f32, 1.01 / self.cost[1], 1);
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
            chance *= right / seen;
            tokens += chance;
            self.out.push(t);
            self.open.push((key, t));
            let speed = tokens / (self.cost[j + 2] + 0.005);
            if speed > best {
                (best, sent) = (speed, j + 2);
            }
        }
        self.out.truncate(sent - 1);
        // drafts held back tell as much, but only the first one's chance was not a guess about guesses
        self.open.truncate((sent - 1).max(1));
        &self.out
    }

    /// A step (1) or a pass of `t` tokens took `ms`
    pub fn timed(&mut self, t: usize, ms: f32) {
        if t == 1 {
            self.step = if self.step == 0.0 { ms } else { self.step + 0.03 * (ms.min(3.0 * self.step) - self.step) };
        } else if self.step > 0.0 {
            let c = (ms / self.step).clamp(0.7 * COST[t], 1.5 * COST[t]);
            self.cost[t] += 0.03 * (c - self.cost[t]);
        }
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
        assert!(d.open.is_empty());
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
