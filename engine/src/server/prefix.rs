//! The conversation cache's choice of where a prompt resumes (`resume`), free of GPU types so it is
//! unit-tested. `real.rs` describes its states (the live conversation, the parked ones, the other slots') as `View`s
//! and acts on the answer.

/// A restore point: its position, whether its next-token logits are stored (prompt ends store them; the system
/// prompt's checkpoint does not), its identity and, for a mid-prompt checkpoint, its grid.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Point {
    pub pos: usize,
    pub logits: bool,
    /// the state's identity (`gpumodel::Snapshot::id` / `Mark::id`), which a mid-prompt checkpoint names as its base
    pub id: u64,
    /// a mid-prompt checkpoint's grid (None: any other restore point); `resume` leaves these to `resume_mid`
    pub grid: Option<Grid>,
}

/// Where a mid-prompt checkpoint lies (LUMA_MID_CKPT): at a chunk end of a prefill that started at position `at` from
/// the restore point `base` (its `Point::id`; 0 = token 0, a cold prefill), so on `at + k * tmax`. Two prefills from
/// the same restore point over the same tokens cut the same chunks, so their states agree at every such chunk end.
/// Under chunks sized by the prompt (LUMA_PF_CHUNK_ADAPT) they do not: `base` is then `Grid::ANY`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Grid {
    pub base: u64,
    pub at: usize,
}

impl Grid {
    /// no state's identity: a checkpoint cut by chunks sized to its own prompt, on no other prefill's grid
    pub const ANY: u64 = u64::MAX;
}

/// A conversation as `resume` sees it: its tokens (cache keys), its snapshot (the live conversation's last prompt end;
/// a parked conversation's state, at the end of its tokens), its checkpoints by position.
pub struct View<'a> {
    pub toks: &'a [u32],
    pub snap: Option<Point>,
    pub marks: &'a [Point],
}

/// Where a prompt resumes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Resume {
    /// the live state, which the prompt extends
    Live,
    /// the live conversation's snapshot
    Snap,
    /// the live conversation's checkpoint
    Mark(usize),
    /// parked conversation i at its snapshot (None) or at its checkpoint
    Parked(usize, Option<usize>),
    /// another slot's checkpoint: (slot, checkpoint)
    Fork(usize, usize),
    /// token 0
    Cold,
}

impl Resume {
    /// for the log
    pub fn name(self) -> &'static str {
        match self {
            Resume::Live => "live",
            Resume::Snap => "snapshot",
            Resume::Mark(_) => "checkpoint",
            Resume::Parked(_, None) => "parked",
            Resume::Parked(_, Some(_)) => "parked checkpoint",
            Resume::Fork(..) => "slot checkpoint",
            Resume::Cold => "none",
        }
    }
}

fn lcp(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

/// The longest reusable prefix of the prompt `key` (non-empty) and where it is: the live conversation (`live`, its
/// state at `live_pos`), a parked one, or a checkpoint of another slot's (`others`, None at the current slot). The live
/// state continues when the prompt extends all of it; otherwise a parked conversation wins if it reaches further than
/// the live conversation's snapshot and checkpoints, and another slot's checkpoint if it reaches further than both.
///
/// The next-token logits need at least one prompt token fed, so a state at the prompt's end serves it only when its
/// logits are stored: an exact retry, which then prefills nothing.
pub fn resume(key: &[u32], live: &View, live_pos: usize, parked: &[View], others: &[Option<View>]) -> (Resume, usize) {
    let len = key.len();
    let fits = |p: &Point, common: usize| p.grid.is_none() && p.pos <= common && (p.pos < len || p.logits);
    let last_fit = |marks: &[Point], common: usize| marks.iter().rposition(|m| fits(m, common));
    let common = lcp(key, live.toks);
    let fed = common.min(len - 1);
    let extends = fed == live.toks.len() && live_pos == live.toks.len();
    let snap = live.snap.filter(|s| fits(s, common));
    let at = if extends { fed } else { snap.map_or(0, |s| s.pos) };
    // a live checkpoint past that (the prompt diverges inside the live conversation's prompt)
    let live_mark = last_fit(live.marks, common).filter(|&j| live.marks[j].pos > at);
    let here = live_mark.map_or(at, |j| live.marks[j].pos);
    // the furthest point in a parked conversation: its end if the prompt extends it, else its last checkpoint before
    // the divergence
    let best = parked
        .iter()
        .enumerate()
        .filter_map(|(i, v)| {
            let c = lcp(key, v.toks);
            if c == v.toks.len() && v.snap.is_some_and(|s| fits(&s, c)) {
                Some((i, None, c))
            } else {
                last_fit(v.marks, c).map(|j| (i, Some(j), v.marks[j].pos))
            }
        })
        .max_by_key(|&(_, _, n)| n)
        .filter(|&(_, _, n)| n > here);
    let fork = others
        .iter()
        .enumerate()
        .filter_map(|(j, v)| {
            let v = v.as_ref()?;
            last_fit(v.marks, lcp(key, v.toks)).map(|i| (j, i, v.marks[i].pos))
        })
        .max_by_key(|&(_, _, n)| n)
        .filter(|&(_, _, n)| n > here && best.is_none_or(|(_, _, b)| n > b));
    if let Some((j, i, n)) = fork {
        return (Resume::Fork(j, i), n);
    }
    if let Some((i, m, n)) = best {
        return (Resume::Parked(i, m), n);
    }
    if let Some(j) = live_mark {
        return (Resume::Mark(j), live.marks[j].pos);
    }
    if extends {
        return (Resume::Live, fed);
    }
    match snap {
        Some(s) => (Resume::Snap, s.pos),
        None => (Resume::Cold, 0),
    }
}

/// A mid-prompt checkpoint further into the prompt `key` than the restore point `resume` chose, or None. `grid`: where
/// the prefill `resume`'s choice leads to starts cutting chunks of `tmax` tokens and from which restore point; `hi`:
/// the end of that prefill's first part (the system prompt's cut, else the prompt's end). A checkpoint qualifies only
/// where that prefill would cut a chunk itself: on the same grid (same base, same start, a multiple of `tmax` past it)
/// and at least `rest` tokens before `hi`, so that every chunk before it is a full chunk of that prefill and its last
/// chunk (which recomputes the decoder cone) runs as it would. `tmax` None: chunks are sized to each prompt, so no other
/// prefill's values are its cold ones bit for bit, and any checkpoint past the start and `rest` tokens before `hi`
/// qualifies, as a prompt end's does. The furthest one wins; on a tie the live conversation's, then a parked one's, then
/// another slot's.
#[allow(clippy::too_many_arguments)]
pub fn resume_mid(key: &[u32], live: &View, parked: &[View], others: &[Option<View>], grid: Grid, hi: usize, tmax: Option<usize>, rest: usize) -> Option<(Resume, usize)> {
    let on_grid = |p: &Point| match tmax {
        Some(t) => p.grid == Some(grid) && p.pos > grid.at && (p.pos - grid.at) % t == 0,
        None => p.grid.is_some() && p.pos > grid.at,
    };
    let ok = |p: &Point, common: usize| on_grid(p) && p.pos + rest <= hi && p.pos <= common;
    let best = |marks: &[Point], toks: &[u32]| {
        let c = lcp(key, toks);
        marks.iter().rposition(|m| ok(m, c)).map(|j| (j, marks[j].pos))
    };
    let mut out: Option<(Resume, usize)> = best(live.marks, live.toks).map(|(j, n)| (Resume::Mark(j), n));
    let mut take = |r: Resume, n: usize| {
        if out.is_none_or(|(_, b)| n > b) {
            out = Some((r, n));
        }
    };
    for (i, v) in parked.iter().enumerate() {
        if let Some((j, n)) = best(v.marks, v.toks) {
            take(Resume::Parked(i, Some(j)), n);
        }
    }
    for (s, v) in others.iter().enumerate() {
        if let Some((j, n)) = v.as_ref().and_then(|v| best(v.marks, v.toks)) {
            take(Resume::Fork(s, j), n);
        }
    }
    out
}

/// Which `max` of a prefill's chunk ends (`ends`, ascending) to keep as mid-prompt checkpoints when chunks are sized to the
/// prompt: the last one and others evenly before it, so a prompt that changes anywhere finds one not too far back.
pub fn spread(ends: &[usize], max: usize) -> Vec<usize> {
    let n = max.min(ends.len());
    (1..=n).map(|i| ends[(i * ends.len()).div_ceil(n) - 1]).collect()
}

/// Which of a conversation's checkpoints (`marks`, by position) to keep after a prompt end was added:
/// the system prompt's (no logits), the newest `recent` prompt ends (with logits), and older prompt ends each at least
/// `gap` tokens past the previous checkpoint kept. A recent prompt end that ages out stays only if the gap rule keeps
/// it, so with `recent` 0 this is the gap rule applied to each prompt end as it is added.
pub fn keep_marks(marks: &[Point], gap: usize, recent: usize) -> Vec<bool> {
    let ends = marks.iter().filter(|m| m.logits).count();
    let (mut seen, mut last) = (0, 0);
    marks
        .iter()
        .map(|m| {
            if !m.logits {
                last = m.pos;
                return true;
            }
            seen += 1;
            if seen + recent > ends {
                return true;
            }
            let keep = m.pos >= last + gap;
            if keep {
                last = m.pos;
            }
            keep
        })
        .collect()
}

/// The tag `tag_unablated` puts on a key's first position: token ids (below 2^28) become 0x1..., image keys
/// (`vision::cache_key`, 0xf...) become 0xe..., so a tagged position equals no untagged one.
const UNABLATED: u32 = 0x1000_0000;

/// Mark the cache key of a request computed without LUMA_ABLATE (the server has it loaded, the request
/// turned it off): every state whose tokens it is compared with (the live conversation, its snapshot and checkpoints,
/// parked conversations, other slots' checkpoints) then shares a prefix with it only if computed the same way, and a
/// state computed the other way diverges at token 0.
pub fn tag_unablated(key: &mut [u32]) {
    if let Some(k) = key.first_mut() {
        *k ^= UNABLATED;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pt(pos: usize, logits: bool) -> Point {
        Point { pos, logits, id: 0, grid: None }
    }

    fn mid(pos: usize, base: u64, at: usize) -> Point {
        Point { pos, logits: false, id: 0, grid: Some(Grid { base, at }) }
    }

    /// Mid-prompt checkpoints: never a choice of `resume`; `resume_mid` takes one only on the grid of the prefill the
    /// prompt would run (same base and start, a multiple of the chunk past it) and `rest` tokens or more before its
    /// first part's end.
    #[test]
    fn mid_checkpoints_on_the_grid_only() {
        let (tmax, rest) = (1000, 300);
        let conv = toks(5000);
        let g0 = Grid { base: 0, at: 0 };
        let marks = [mid(1000, 0, 0), mid(2000, 0, 0), mid(3000, 0, 0)];
        let other: Vec<u32> = (100_000..100_010).collect();
        let cur = View { toks: &other, snap: None, marks: &[] };
        let parked = [View { toks: &conv[..4500], snap: Some(pt(4500, true)), marks: &marks }];
        let mut b = conv[..4000].to_vec();
        b.extend(200_000..201_000u32);
        // resume ignores them: cold
        assert_eq!(resume(&b, &cur, 10, &parked, &[]), (Resume::Cold, 0));
        let tmax = Some(tmax);
        assert_eq!(resume_mid(&b, &cur, &parked, &[], g0, b.len(), tmax, rest), Some((Resume::Parked(0, Some(2)), 3000)));
        // the furthest one at least `rest` before the end of the first part
        assert_eq!(resume_mid(&b, &cur, &parked, &[], g0, 3200, tmax, rest), Some((Resume::Parked(0, Some(1)), 2000)));
        // another base or start: none
        assert_eq!(resume_mid(&b, &cur, &parked, &[], Grid { base: 7, at: 0 }, b.len(), tmax, rest), None);
        assert_eq!(resume_mid(&b, &cur, &parked, &[], Grid { base: 0, at: 500 }, b.len(), tmax, rest), None);
        // a divergence at 2,500: the one at 2,000
        let mut d = b.clone();
        d[2500] = 99;
        assert_eq!(resume_mid(&d, &cur, &parked, &[], g0, d.len(), tmax, rest), Some((Resume::Parked(0, Some(1)), 2000)));
        // off the grid (a chunk size none of them is a multiple of): none
        assert_eq!(resume_mid(&b, &cur, &parked, &[], g0, b.len(), Some(700), rest), None);
        // the live conversation's wins a tie; another slot's when further
        let live = View { toks: &conv[..3000], snap: None, marks: &marks[..2] };
        assert_eq!(resume_mid(&b, &live, &parked, &[], g0, 2500, tmax, rest), Some((Resume::Mark(1), 2000)));
        let om = [mid(3000, 0, 0)];
        let others = [None, Some(View { toks: &conv, snap: None, marks: &om })];
        assert_eq!(resume_mid(&b, &live, &[], &others, g0, b.len(), tmax, rest), Some((Resume::Fork(1, 0), 3000)));
    }

    /// Chunks sized to each prompt (`tmax` None): a prompt resumes at the furthest checkpoint it shares whatever the chunks
    /// that cut it, `rest` tokens before its end and past where `resume` starts it; never past the first changed token.
    /// Those checkpoints are on nobody's grid when chunks have a fixed size.
    #[test]
    fn mid_checkpoints_of_any_chunks() {
        let rest = 300;
        let conv = toks(9000);
        let any = |at: usize| Grid { base: Grid::ANY, at };
        let marks = [mid(1700, Grid::ANY, 0), mid(4100, Grid::ANY, 0), mid(8000, Grid::ANY, 0)];
        let other: Vec<u32> = (100_000..100_010).collect();
        let cur = View { toks: &other, snap: None, marks: &[] };
        let parked = [View { toks: &conv, snap: Some(pt(9000, true)), marks: &marks }];
        // changed at 7,000: the one at 4,100; changed right after one, and right at one
        for (at, want) in [(7000, Some(4100)), (8000, Some(8000)), (7999, Some(4100)), (4100, Some(4100)), (1700, Some(1700)), (1699, None)] {
            let mut b = conv.clone();
            b[at] = 77;
            assert_eq!(resume_mid(&b, &cur, &parked, &[], any(0), b.len(), None, rest).map(|r| r.1), want, "changed at {at}");
        }
        // too close to the prompt's end; not further than the start `resume` found
        assert_eq!(resume_mid(&conv[..4300], &cur, &parked, &[], any(0), 4300, None, rest).map(|r| r.1), Some(1700));
        assert_eq!(resume_mid(&conv, &cur, &parked, &[], any(8000), conv.len(), None, rest), None);
        // a fixed chunk they happen to be a multiple of: still none
        assert_eq!(resume_mid(&conv, &cur, &parked, &[], Grid { base: 0, at: 0 }, conv.len(), Some(100), rest), None);
    }

    #[test]
    fn mid_checkpoints_spread() {
        assert!(spread(&[], 3).is_empty() && spread(&[1, 2, 3], 0).is_empty());
        assert_eq!(spread(&[5], 3), [5]);
        assert_eq!(spread(&[1, 2, 3], 3), [1, 2, 3]);
        assert_eq!(spread(&[1, 2, 3, 4], 3), [2, 3, 4]);
        assert_eq!(spread(&(1..=30).collect::<Vec<_>>(), 3), [10, 20, 30]);
    }

    fn toks(n: usize) -> Vec<u32> {
        (0..n as u32).collect()
    }

    /// An unablated request's key matches no ablated state's tokens (token or image key first), and resumes nothing of
    /// a conversation computed the other way; its own kind it reuses as before.
    #[test]
    fn ablation_flag_divides_the_cache() {
        for first in [0u32, 1, 128_815, 129_279, (1 << 28) - 1, 0xf000_0000, 0xf123_4567, u32::MAX] {
            let mut k = [first, 5, 6];
            tag_unablated(&mut k);
            assert_ne!(k[0], first);
            for other in [0u32, 1, 128_815, 129_279, (1 << 28) - 1, 0xf000_0000, 0xf123_4567, u32::MAX] {
                assert_ne!(k[0], other, "tagged {first:#x} equals untagged {other:#x}");
            }
            tag_unablated(&mut k);
            assert_eq!(k[0], first);
        }
        let conv = toks(3000);
        let marks = [pt(1000, false), pt(2000, true)];
        let mut off = conv.clone();
        tag_unablated(&mut off);
        // the live conversation was ablated: an unablated retry, extension or edit starts at token 0
        let live = View { toks: &conv[..2500], snap: Some(pt(2500, true)), marks: &marks };
        for key in [&off[..2500], &off[..], &off[..2200]] {
            assert_eq!(resume(key, &live, 2500, &[], &[]), (Resume::Cold, 0));
        }
        let parked = [View { toks: &conv[..2500], snap: Some(pt(2500, true)), marks: &marks }];
        let others = [Some(View { toks: &conv, snap: None, marks: &marks })];
        let cur = View { toks: &off[..2500], snap: Some(pt(2500, true)), marks: &marks };
        // an unablated live conversation, next to ablated parked and slot states: only the live one is reused
        assert_eq!(resume(&off, &cur, 2500, &parked, &others), (Resume::Live, 2500));
        assert_eq!(resume(&off[..2500], &cur, 2500, &parked, &others), (Resume::Snap, 2500));
        // and an ablated request does not take the unablated live state
        assert_eq!(resume(&conv, &cur, 2500, &[], &[]), (Resume::Cold, 0));
    }

    /// `Real::prompt_done`'s use of `keep_marks`: the previous prompt end at `pos` added, then the list thinned.
    fn add_end(marks: &mut Vec<Point>, pos: usize, gap: usize, recent: usize) {
        if pos <= marks.last().map_or(0, |m| m.pos) {
            return;
        }
        marks.push(pt(pos, true));
        let mut keep = keep_marks(marks, gap, recent).into_iter();
        marks.retain(|_| keep.next().unwrap());
    }

    /// LUMA_MARK_RECENT=0 keeps what the gap rule alone kept (a prompt end at least `gap` past the last checkpoint),
    /// through rewinds to earlier checkpoints.
    #[test]
    fn no_recent_is_the_gap_rule() {
        let mut rng = crate::server::sample::Rng::new(11);
        let mut r = |n: usize| (rng.next_u64() % n as u64) as usize;
        for _ in 0..3000 {
            let gap = 1 + r(10000);
            let (mut before, mut now): (Vec<Point>, Vec<Point>) = (vec![], vec![]);
            if r(2) == 0 {
                let s = 512 + r(5000);
                before.push(pt(s, false));
                now.push(pt(s, false));
            }
            let mut pos = now.last().map_or(0, |m| m.pos);
            for _ in 0..40 {
                if r(8) == 0 && !now.is_empty() {
                    let j = r(now.len());
                    before.truncate(j + 1);
                    now.truncate(j + 1);
                    pos = now[j].pos;
                }
                pos += 1 + r(6000);
                if pos >= before.last().map_or(0, |m| m.pos) + gap {
                    before.push(pt(pos, true));
                }
                add_end(&mut now, pos, gap, 0);
                assert_eq!(before, now);
            }
        }
    }

    /// The newest LUMA_MARK_RECENT prompt ends stay checkpoints next to the gap-spaced older ones, so an edit inside
    /// the last few turns resumes at the prompt end before it.
    #[test]
    fn recent_prompt_ends() {
        let (gap, conv) = (8192, toks(42000));
        let (mut few, mut recent) = (vec![pt(1000, false)], vec![pt(1000, false)]);
        for pos in (2000..=40000).step_by(2000) {
            add_end(&mut few, pos, gap, 0);
            add_end(&mut recent, pos, gap, 8);
        }
        let pos = |m: &[Point]| m.iter().map(|m| m.pos).collect::<Vec<_>>();
        assert_eq!(pos(&few), [1000, 10000, 20000, 30000, 40000]);
        assert_eq!(pos(&recent), [1000, 10000, 20000, 26000, 28000, 30000, 32000, 34000, 36000, 38000, 40000]);
        // an aged-out recent prompt end the gap rule keeps (30000) stays; the others went
        add_end(&mut recent, 42000, gap, 8);
        assert_eq!(pos(&recent), [1000, 10000, 20000, 28000, 30000, 32000, 34000, 36000, 38000, 40000, 42000]);
        for _ in 0..2 {
            let n = recent.last().unwrap().pos + 2000;
            add_end(&mut recent, n, gap, 8);
        }
        assert_eq!(pos(&recent), [1000, 10000, 20000, 30000, 32000, 34000, 36000, 38000, 40000, 42000, 44000, 46000]);
        // an edit at 35,500 of the conversation (snapshot at 42,000): the prompt end at 34,000, not the one at 30,000
        let mut edited = conv.clone();
        edited[35500] = 99999;
        let live = View { toks: &conv, snap: Some(pt(42000, true)), marks: &few };
        assert_eq!(resume(&edited, &live, 42000, &[], &[]), (Resume::Mark(3), 30000));
        let marks: Vec<Point> = recent.iter().copied().filter(|m| m.pos < 42000).collect();
        let live = View { toks: &conv, snap: Some(pt(42000, true)), marks: &marks };
        assert_eq!(resume(&edited, &live, 42000, &[], &[]), (Resume::Mark(5), 34000));
    }

    /// The prompt equal to the live conversation's last prompt (its snapshot holds the logits) resumes there with
    /// nothing to feed; without stored logits it falls back to the last checkpoint before it, as before.
    #[test]
    fn exact_retry_of_the_live_prompt() {
        let conv = toks(1200);
        let key = &conv[..1000];
        let marks = [pt(600, false)];
        let live = View { toks: &conv, snap: Some(pt(1000, true)), marks: &marks };
        assert_eq!(resume(key, &live, 1200, &[], &[]), (Resume::Snap, 1000));
        let live = View { toks: &conv, snap: Some(pt(1000, false)), marks: &marks };
        assert_eq!(resume(key, &live, 1200, &[], &[]), (Resume::Mark(0), 600));
        // a prompt one token longer than the snapshot rewinds to it and feeds that token
        let longer = [&conv[..1000], &[7777]].concat();
        let live = View { toks: &conv, snap: Some(pt(1000, true)), marks: &marks };
        assert_eq!(resume(&longer, &live, 1200, &[], &[]), (Resume::Snap, 1000));
    }

    /// An earlier prompt of the conversation with a checkpoint at its end is served from that checkpoint, live or parked.
    #[test]
    fn exact_retry_at_a_checkpoint() {
        let conv = toks(20000);
        let marks = [pt(1000, false), pt(9000, true), pt(17000, true)];
        let live = View { toks: &conv, snap: Some(pt(19000, true)), marks: &marks };
        assert_eq!(resume(&conv[..9000], &live, 20000, &[], &[]), (Resume::Mark(1), 9000));
        // a checkpoint without logits at the prompt's end is not enough
        assert_eq!(resume(&conv[..1000], &live, 20000, &[], &[]), (Resume::Cold, 0));
        let other: Vec<u32> = (100_000..100_500).collect();
        let cur = View { toks: &other, snap: None, marks: &[] };
        let parked = [View { toks: &conv[..19000], snap: Some(pt(19000, true)), marks: &marks }];
        assert_eq!(resume(&conv[..17000], &cur, 500, &parked, &[]), (Resume::Parked(0, Some(2)), 17000));
        assert_eq!(resume(&conv[..19000], &cur, 500, &parked, &[]), (Resume::Parked(0, None), 19000));
        let others = [None, Some(View { toks: &conv, snap: None, marks: &marks })];
        assert_eq!(resume(&conv[..9000], &cur, 500, &[], &others), (Resume::Fork(1, 1), 9000));
    }

    /// Without stored logits the choice is the one made before exact retries existed: the common prefix capped one
    /// token short of the prompt, for every source.
    #[test]
    fn without_logits_one_token_is_fed() {
        let conv = toks(3000);
        let marks = [pt(1000, false), pt(2000, false)];
        let live = View { toks: &conv[..2500], snap: Some(pt(2500, false)), marks: &marks };
        // extends the live state
        assert_eq!(resume(&conv, &live, 2500, &[], &[]), (Resume::Live, 2500));
        // equal to the live tokens: the last checkpoint before the end
        assert_eq!(resume(&conv[..2500], &live, 2500, &[], &[]), (Resume::Mark(1), 2000));
        // a parked conversation equal to the prompt: its last checkpoint
        let cur = View { toks: &conv[..10], snap: None, marks: &[] };
        let parked = [View { toks: &conv[..2500], snap: Some(pt(2500, false)), marks: &marks }];
        assert_eq!(resume(&conv[..2500], &cur, 10, &parked, &[]), (Resume::Parked(0, Some(1)), 2000));
        // ... and its end when the prompt extends it
        assert_eq!(resume(&conv, &cur, 10, &parked, &[]), (Resume::Parked(0, None), 2500));
    }

    /// Ties and order between the sources: the live state unless a parked conversation reaches strictly further;
    /// another slot's checkpoint only past both.
    #[test]
    fn source_order() {
        let conv = toks(10000);
        let marks = [pt(4000, true)];
        let live = View { toks: &conv[..5000], snap: Some(pt(5000, true)), marks: &marks };
        let mut diverged = conv[..6000].to_vec();
        diverged[4500] = 99999;
        let parked = [View { toks: &conv[..4000], snap: Some(pt(4000, true)), marks: &[] }];
        assert_eq!(resume(&diverged, &live, 5000, &parked, &[]), (Resume::Mark(0), 4000));
        let parked = [View { toks: &conv[..4400], snap: Some(pt(4400, true)), marks: &[] }];
        assert_eq!(resume(&diverged, &live, 5000, &parked, &[]), (Resume::Parked(0, None), 4400));
        let om = [pt(4400, true)];
        let others = [Some(View { toks: &conv, snap: None, marks: &om })];
        assert_eq!(resume(&diverged, &live, 5000, &parked, &others), (Resume::Parked(0, None), 4400));
        let om = [pt(4450, false)];
        let others = [Some(View { toks: &conv, snap: None, marks: &om })];
        assert_eq!(resume(&diverged, &live, 5000, &parked, &others), (Resume::Fork(0, 0), 4450));
    }

    /// `Real::admit`'s choice before stored logits existed, over the same views.
    fn before(key: &[u32], live: &View, live_pos: usize, parked: &[View], others: &[Option<View>]) -> (Resume, usize) {
        let lcp = lcp(key, live.toks).min(key.len() - 1);
        let extends = lcp == live.toks.len() && live_pos == live.toks.len();
        let at = if extends { lcp } else { live.snap.filter(|s| s.pos <= lcp).map_or(0, |s| s.pos) };
        let live_mark = live.marks.iter().rposition(|m| m.pos <= lcp).filter(|&j| live.marks[j].pos > at);
        let here = live_mark.map_or(at, |j| live.marks[j].pos);
        let best = parked
            .iter()
            .enumerate()
            .filter_map(|(i, e)| {
                let c = super::lcp(key, e.toks).min(key.len() - 1);
                if c == e.toks.len() { Some((i, None, c)) } else { e.marks.iter().rposition(|m| m.pos <= c).map(|j| (i, Some(j), e.marks[j].pos)) }
            })
            .max_by_key(|&(_, _, n)| n)
            .filter(|&(_, _, n)| n > here);
        let fork = others
            .iter()
            .enumerate()
            .filter_map(|(j, c)| {
                let c = c.as_ref()?;
                let n = super::lcp(key, c.toks).min(key.len() - 1);
                c.marks.iter().rposition(|m| m.pos <= n).map(|i| (j, i, c.marks[i].pos))
            })
            .max_by_key(|&(_, _, n)| n)
            .filter(|&(_, _, n)| n > here && best.is_none_or(|(_, _, b)| n > b));
        if let Some((j, i, n)) = fork {
            (Resume::Fork(j, i), n)
        } else if let Some((i, m, n)) = best {
            (Resume::Parked(i, m), n)
        } else if let Some(j) = live_mark {
            (Resume::Mark(j), live.marks[j].pos)
        } else if extends {
            (Resume::Live, lcp)
        } else {
            match live.snap.filter(|s| s.pos <= lcp) {
                Some(s) => (Resume::Snap, s.pos),
                None => (Resume::Cold, 0),
            }
        }
    }

    /// With no logits stored anywhere `resume` chooses what `admit` chose before, on random conversations that share
    /// prefixes (positions, prompts equal to a conversation, divergences, snapshots behind generated tokens).
    #[test]
    fn without_logits_as_before() {
        let mut rng = crate::server::sample::Rng::new(7);
        let mut r = |n: usize| (rng.next_u64() % n as u64) as usize;
        let base: Vec<u32> = (0..48).collect();
        for _ in 0..50_000 {
            let conv = |r: &mut dyn FnMut(usize) -> usize| {
                let mut t = base[..1 + r(48)].to_vec();
                if r(3) == 0 {
                    let at = r(t.len());
                    t[at] = 1000 + r(2) as u32;
                }
                t
            };
            let key = conv(&mut r);
            let convs: Vec<Vec<u32>> = (0..6).map(|_| conv(&mut r)).collect();
            let marks: Vec<Vec<Point>> = convs
                .iter()
                .map(|t| {
                    let mut p: Vec<usize> = (0..r(4)).map(|_| 1 + r(t.len())).filter(|&p| p < t.len()).collect();
                    p.sort_unstable();
                    p.dedup();
                    p.into_iter().map(|pos| pt(pos, false)).collect()
                })
                .collect();
            let snap = 1 + r(convs[0].len());
            let live = View { toks: &convs[0], snap: (r(4) > 0).then(|| pt(snap, false)), marks: &marks[0] };
            let live_pos = if r(4) > 0 { convs[0].len() } else { r(convs[0].len() + 1) };
            let live_marks: Vec<Point> = marks[0].iter().copied().filter(|m| live.snap.is_none_or(|s| m.pos < s.pos)).collect();
            let live = View { marks: &live_marks, ..live };
            let parked: Vec<View> = (1..4).take(r(4)).map(|i| View { toks: &convs[i], snap: Some(pt(convs[i].len(), false)), marks: &marks[i] }).collect();
            let others: Vec<Option<View>> = (3..6).take(r(4)).map(|i| (r(3) > 0).then(|| View { toks: &convs[i], snap: None, marks: &marks[i] })).collect();
            assert_eq!(resume(&key, &live, live_pos, &parked, &others), before(&key, &live, live_pos, &parked, &others));
        }
    }
}
