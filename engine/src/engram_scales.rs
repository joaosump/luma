//! An FP8 Engram table's scales in RAM. A row is `hd` E4M3 bytes and `hd / 32` = 8 E8M0 exponents; its reader needs both.
//! The exponents of a whole table are 3 GB and nearly all one of four neighbouring values, so they are kept at 2 bits
//! each (a quarter of that) in locked memory, and the few rows with any other value whole beside them: the same bytes as
//! the file's. In the page cache they were the first pages to go when a long prompt read the other table's rows, and
//! every decode step then waited for the storage.

use crate::model::EngramPart;
use anyhow::{Context, Result};
use std::collections::HashMap;
use std::os::unix::fs::FileExt;

/// scale values per row
const N: usize = 8;
/// rows per block of `odd_at`
const BLOCK: u32 = 10;
const ONES: u64 = 0x0101_0101_0101_0101;

pub struct PackedScales {
    /// a value is `base` + its 2-bit code
    base: u8,
    /// [rows] u16 (little-endian): value j's code in bits 2j..2j + 2
    codes: memmap2::MmapMut,
    /// rows with a value outside base..base + 4
    odd: HashMap<u64, [u8; N]>,
    /// bit b: a row of block b (row >> BLOCK) is in `odd`
    odd_at: Vec<u64>,
}

/// 8 values as 2-bit codes over `base`; None when one is outside base..base + 4
fn pack(v: u64, base: u8) -> Option<u16> {
    const H: u64 = 0x80 * ONES;
    let b = base as u64 * ONES;
    // v - b in every byte
    let d = ((v | H) - (b & !H)) ^ ((v ^ !b) & H);
    if d & (0xFC * ONES) != 0 {
        return None;
    }
    let x = (d | d >> 6) & 0x000F_000F_000F_000F;
    let x = (x | x >> 12) & 0x0000_00FF_0000_00FF;
    Some((x | x >> 24) as u16)
}

fn unpack(c: u16, base: u8) -> u64 {
    let x = c as u64;
    let x = (x | x << 24) & 0x0000_00FF_0000_00FF;
    let x = (x | x << 12) & 0x000F_000F_000F_000F;
    let x = (x | x << 6) & (3 * ONES);
    // base <= 252: no byte carries into the next
    x + base as u64 * ONES
}

/// the lowest of the four neighbouring values that cover the most of `sample`, and the share they cover
fn best_base(sample: &[u8]) -> (u8, f64) {
    let mut n = [0usize; 256];
    for &v in sample {
        n[v as usize] += 1;
    }
    let (b, c) = (0..=252usize).map(|b| (b, n[b..b + 4].iter().sum::<usize>())).max_by_key(|&(b, c)| (c, std::cmp::Reverse(b))).unwrap();
    (b as u8, c as f64 / sample.len().max(1) as f64)
}

impl PackedScales {
    /// The scales of `rows` rows from `part` of `file` (`direct`: its O_DIRECT handle, so the reads leave the page cache
    /// alone), read and packed on `threads` threads. None when they do not pack: not 8 a row, or more than one row in 256
    /// outside the four values.
    pub fn load(file: &std::fs::File, direct: Option<&std::fs::File>, part: EngramPart, rows: u64, threads: usize) -> Result<Option<PackedScales>> {
        /// rows per read (4 MB)
        const CHUNK: usize = 1 << 19;
        const AL: usize = 4096;
        if part.bytes != N || rows == 0 {
            return Ok(None);
        }
        let mut sample = vec![0u8; (rows as usize * N).min(1 << 20)];
        file.read_exact_at(&mut sample, part.off)?;
        let (base, share) = best_base(&sample);
        if share < 0.999 {
            return Ok(None);
        }
        let mut codes = memmap2::MmapOptions::new().len(rows as usize * 2).map_anon().context("engram scales: memory")?;
        let _ = codes.advise(memmap2::Advice::HugePage);
        let next = std::sync::atomic::AtomicUsize::new(0);
        let limit = rows as usize / 256 + 1;
        let odd = std::sync::Mutex::new(HashMap::new());
        let out: Vec<std::sync::Mutex<&mut [u8]>> = codes.chunks_mut(2 * CHUNK).map(std::sync::Mutex::new).collect();
        let work = || -> Result<()> {
            let mut buf = memmap2::MmapOptions::new().len(CHUNK * N + 2 * AL).map_anon()?; // page-aligned, for O_DIRECT
            loop {
                let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let Some(o) = out.get(i) else { return Ok(()) };
                let mut o = o.lock().unwrap();
                let (r0, n) = ((i * CHUNK) as u64, o.len() / 2);
                let off = part.off + r0 * N as u64;
                let skip = (off % AL as u64) as usize;
                let want = skip + n * N;
                // a direct read's end is rounded up and may lie past the file's: what counts is the bytes wanted
                let got = direct.is_some_and(|f| {
                    let (mut at, end) = (0, want.next_multiple_of(AL));
                    while at < want {
                        match f.read_at(&mut buf[at..end], off - skip as u64 + at as u64) {
                            Ok(k) if k > 0 => at += k,
                            _ => return false,
                        }
                        if at < want && at % AL != 0 {
                            return false;
                        }
                    }
                    true
                });
                if !got {
                    file.read_exact_at(&mut buf[skip..want], off)?;
                }
                let mut mine = vec![];
                for (k, (c, v)) in o.chunks_exact_mut(2).zip(buf[skip..want].chunks_exact(N)).enumerate() {
                    let v: [u8; N] = v.try_into().unwrap();
                    match pack(u64::from_le_bytes(v), base) {
                        Some(p) => c.copy_from_slice(&p.to_le_bytes()),
                        None => mine.push((r0 + k as u64, v)),
                    }
                }
                if !mine.is_empty() {
                    let mut odd = odd.lock().unwrap();
                    odd.extend(mine);
                    if odd.len() > limit {
                        next.store(out.len(), std::sync::atomic::Ordering::Relaxed);
                        return Ok(());
                    }
                }
            }
        };
        std::thread::scope(|s| {
            let h: Vec<_> = (0..threads.max(1)).map(|_| s.spawn(work)).collect();
            h.into_iter().try_for_each(|h| h.join().expect("engram scales thread"))
        })?;
        drop(out);
        let odd = odd.into_inner().unwrap();
        if odd.len() > limit {
            return Ok(None);
        }
        let mut odd_at = vec![0u64; ((rows >> BLOCK) as usize + 1).div_ceil(64)];
        for r in odd.keys() {
            let b = (r >> BLOCK) as usize;
            odd_at[b / 64] |= 1 << (b % 64);
        }
        if let Err(e) = codes.lock() {
            eprintln!("engram scales: not locked in RAM ({e}): they may be swapped out");
        }
        Ok(Some(PackedScales { base, codes, odd, odd_at }))
    }

    /// row `row`'s scale bytes, as in the file
    #[inline]
    pub fn row(&self, row: u64) -> [u8; N] {
        let b = (row >> BLOCK) as usize;
        if self.odd_at[b / 64] >> (b % 64) & 1 == 1
            && let Some(v) = self.odd.get(&row)
        {
            return *v;
        }
        let at = 2 * row as usize;
        unpack(u16::from_le_bytes([self.codes[at], self.codes[at + 1]]), self.base).to_le_bytes()
    }

    /// bytes of RAM, and the rows kept whole
    pub fn size(&self) -> (usize, usize) {
        (self.codes.len() + self.odd_at.len() * 8 + self.odd.capacity() * 17, self.odd.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn table(rows: usize, base: u8, odd_every: usize) -> Vec<u8> {
        let mut r = 7u64;
        let mut v = Vec::with_capacity(rows * N);
        for i in 0..rows * N {
            r = r.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            v.push(if odd_every > 0 && i % odd_every == odd_every - 1 { (r >> 56) as u8 } else { base + (r >> 62) as u8 });
        }
        v
    }

    fn check(rows: usize, base: u8, odd_every: usize, lead: usize, packs: bool) {
        let p = std::env::temp_dir().join(format!("luma-engram-scales-{}-{rows}-{base}-{odd_every}-{lead}", std::process::id()));
        let t = table(rows, base, odd_every);
        let mut f = vec![0xAAu8; lead];
        f.extend_from_slice(&t);
        std::fs::write(&p, &f).unwrap();
        let (file, direct) = (std::fs::File::open(&p).unwrap(), crate::model::open_direct_opt(&p));
        let part = EngramPart { file: 0, off: lead as u64, bytes: N };
        for d in [None, direct.as_ref()] {
            let s = PackedScales::load(&file, d, part, rows as u64, 3).unwrap();
            assert_eq!(s.is_some(), packs, "rows {rows} base {base} odd_every {odd_every}");
            if let Some(s) = s {
                for r in 0..rows {
                    assert_eq!(s.row(r as u64)[..], t[r * N..(r + 1) * N], "row {r}");
                }
            }
        }
        std::fs::remove_file(&p).unwrap();
    }

    /// every row comes back as the file's bytes: more than one read, an unaligned start, rows with other values, the
    /// lowest and highest bases
    #[test]
    fn packed_scales_read_back() {
        check((1 << 19) + 12345, 118, 100_003, 1234, true);
        check(5000, 0, 0, 0, true);
        check(5000, 252, 40_000, 4096, true);
        check(1, 118, 0, 8, true);
    }

    #[test]
    fn scales_that_do_not_pack_are_left_to_the_file() {
        check(20_000, 118, 3, 0, false);
    }

    #[test]
    fn four_values_pack_and_others_do_not() {
        for base in [0u8, 118, 252] {
            for v in 0..=255u8 {
                for j in 0..N {
                    let mut b = [base; N];
                    b[j] = v;
                    let p = pack(u64::from_le_bytes(b), base);
                    assert_eq!(p.is_some(), v >= base && v - base < 4, "base {base} value {v}");
                    if let Some(p) = p {
                        assert_eq!(unpack(p, base).to_le_bytes(), b);
                    }
                }
            }
        }
    }
}
