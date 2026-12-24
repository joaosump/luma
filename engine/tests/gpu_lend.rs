#![cfg(feature = "cuda")]
//! LUMA_LEND's expert tail (GpuExperts::tail_begin / tail_wait / tail_end): a store whose tail holds more
//! experts computes exactly what one store built with all of them computes (every output bit, T = 1 / 2 / 8, T16 and
//! codebook layers, a layer that the tail makes mixed, layers whose experts mix T16 and EXL3 mul1 roles
//! (T16 gate / up with an EXL3 down and the reverse), picks resident nowhere); with the tail uploaded but not switched
//! on, and after it is dropped, exactly what the store without it computes.
use luma::experts::{ExpCfg, GpuExperts, RawExpert, Trade};
use luma::gguf::GType;
use luma::gpu::*;
use luma::t16;

fn rng(seed: &mut u64) -> u64 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    *seed
}

/// a T16 matrix with random trellis bits and scales near 0.02 (as tests/gpu_t16.rs)
fn t16_matrix(ty: GType, k: usize, n: usize, seed: &mut u64) -> Vec<u8> {
    let tb = t16::trellis_bytes(t16::k2(ty).unwrap(), k, n);
    let mut v: Vec<u8> = (0..t16::matrix_bytes(ty, k, n)).map(|_| rng(seed) as u8).collect();
    for c in v[tb..].chunks_exact_mut(2) {
        let s = 0.02 * (0.5 + (rng(seed) % 1000) as f32 / 1000.0) * if rng(seed) % 2 == 0 { 1.0 } else { -1.0 };
        c.copy_from_slice(&half::f16::from_f32(s).to_le_bytes());
    }
    v
}

/// random codebook blocks with sane fp16 scales (as tests/gpu_expert_fast.rs)
fn cb_rows(ty: GType, rows: usize, cols: usize, seed: &mut u64) -> Vec<u8> {
    let (w, b) = ty.block();
    let nb = rows * cols / w;
    let mut v: Vec<u8> = (0..nb * b).map(|_| rng(seed) as u8).collect();
    let at: &[usize] = if ty == GType::Q2K { &[80, 82] } else { &[0] };
    for blk in 0..nb {
        for &o in at {
            let s = half::f16::from_f32(0.01 * (1.0 + (rng(seed) % 100) as f32 * 0.01)).to_le_bytes();
            v[blk * b + o..blk * b + o + 2].copy_from_slice(&s);
        }
    }
    v
}

struct Mats {
    gu: GType,
    dn: GType,
    gate: Vec<u8>,
    up: Vec<u8>,
    down: Vec<u8>,
}

fn raw(m: &Mats) -> RawExpert<'_> {
    RawExpert { gate: &m.gate, up: &m.up, down: &m.down, gu: m.gu, dn: m.dn }
}

/// out of `st` on layer l for these picks
fn run(g: &Gpu, st: &GpuExperts, l: usize, sel: &[i32], wts: &[f32], x: &[f32], k: usize, t: usize, dim: usize) -> Vec<u32> {
    g.htod_sync(st.sel.ptr, sel).unwrap();
    g.htod_sync(st.wts.ptr, wts).unwrap();
    g.htod_sync(st.x.ptr, x).unwrap();
    g.memset(st.out.ptr, t * dim * 4).unwrap();
    st.run_device_fast(g, l, st.sel.ptr, st.wts.ptr, k, t, st.x.ptr, st.out.ptr).unwrap();
    g.download::<f32>(st.out.ptr, t * dim).unwrap().iter().map(|v| v.to_bits()).collect()
}

#[test]
fn lent_tail_equals_one_store() {
    let g = Gpu::new(0).unwrap();
    let c = ExpCfg { n_layers: 5, n_experts: 12, inter: 2304, dim: 5120, lim: 10.0 };
    let mut seed = 0x1e4d_7a11_0000_0001u64;
    let t16e = |seed: &mut u64| {
        let (gu, dn) = (GType::T16K15, GType::T16K2);
        Mats { gu, dn, gate: t16_matrix(gu, c.dim, c.inter, seed), up: t16_matrix(gu, c.dim, c.inter, seed), down: t16_matrix(dn, c.inter, c.dim, seed) }
    };
    let cbe = |gu: GType, dn: GType, seed: &mut u64| Mats { gu, dn, gate: cb_rows(gu, c.inter, c.dim, seed), up: cb_rows(gu, c.inter, c.dim, seed), down: cb_rows(dn, c.dim, c.inter, seed) };
    // layer 0: T16 experts 0..8 (base 0..4, tail 4..8); layer 1: codebook 0..6 (base 0..3, tail 3..6); layer 2:
    // codebook 0..2 in the base, T16 2..4 in the tail (mixed only with it)
    let mut base: Vec<((usize, usize), Mats)> = vec![];
    let mut tail: Vec<((usize, usize), Mats)> = vec![];
    for e in 0..8 {
        let m = t16e(&mut seed);
        if e < 4 { base.push(((0, e), m)) } else { tail.push(((0, e), m)) }
    }
    let kinds = [(GType::Q2K, GType::Q2K), (GType::Iq3Xxs, GType::Iq3Xxs), (GType::Q2K, GType::Iq3Xxs)];
    for e in 0..6 {
        let (gu, dn) = kinds[e % 3];
        let m = cbe(gu, dn, &mut seed);
        if e < 3 { base.push(((1, e), m)) } else { tail.push(((1, e), m)) }
    }
    for e in 0..4 {
        if e < 2 {
            base.push(((2, e), cbe(GType::Iq3Xxs, GType::Q2K, &mut seed)));
        } else {
            tail.push(((2, e), t16e(&mut seed)));
        }
    }
    // layers 3 and 4: experts mixing trellis families per role (T16 gate / up + EXL3 mul1 down, and the reverse)
    let tre = |gu: GType, dn: GType, seed: &mut u64| Mats { gu, dn, gate: t16_matrix(gu, c.dim, c.inter, seed), up: t16_matrix(gu, c.dim, c.inter, seed), down: t16_matrix(dn, c.inter, c.dim, seed) };
    for (l, gu, dn, nb) in [(3usize, GType::T16K2, GType::Exl3M1K15, 2usize), (4, GType::Exl3M1K2, GType::T16K25, 1)] {
        for e in 0..5 {
            let m = tre(gu, dn, &mut seed);
            if e < nb { base.push(((l, e), m)) } else { tail.push(((l, e), m)) }
        }
    }
    fn ri(v: &[((usize, usize), Mats)]) -> Vec<((usize, usize), RawExpert<'_>)> {
        v.iter().map(|(k, m)| (*k, raw(m))).collect()
    }
    let all: Vec<_> = ri(&base).into_iter().chain(ri(&tail)).collect();
    let full = GpuExperts::build(&g, c, &all, true).unwrap();
    let only = GpuExperts::build(&g, c, &ri(&base), true).unwrap();
    let mut st = GpuExperts::build(&g, c, &ri(&base), true).unwrap();
    let bg = g.bg_stream().unwrap();
    let k = 6;
    let cases = |seed: &mut u64| -> Vec<(usize, usize, Vec<i32>, Vec<f32>, Vec<f32>)> {
        let mut v = vec![];
        for l in 0..5 {
            for t in [1usize, 2, 8] {
                // a mix of base, tail and absent (10, 11) experts
                let sel: Vec<i32> = (0..t * k).map(|j| [0, 5, 2, 10, 7, 3, 1, 4, 11, 6, 2, 3][(j + 5 * (j / k) + l) % 12]).collect();
                let wts: Vec<f32> = (0..t * k).map(|_| 0.05 + (rng(seed) % 100) as f32 * 0.003).collect();
                let x: Vec<f32> = (0..t * c.dim).map(|_| (rng(seed) % 2001) as f32 / 1000.0 - 1.0).collect();
                v.push((l, t, sel, wts, x));
            }
        }
        v
    };
    let cs = cases(&mut seed);
    let cmp = |a: &GpuExperts, b: &GpuExperts, what: &str| {
        let mut nonzero = 0;
        for (l, t, sel, wts, x) in &cs {
            let (p, q) = (run(&g, a, *l, sel, wts, x, k, *t, c.dim), run(&g, b, *l, sel, wts, x, k, *t, c.dim));
            let d = p.iter().zip(&q).filter(|(u, v)| u != v).count();
            nonzero += p.iter().filter(|&&u| f32::from_bits(u) != 0.0).count();
            println!("{what}: layer {l} T = {t}: {d} of {} outputs differ", p.len());
            assert_eq!(d, 0, "{what}: layer {l} T = {t}");
        }
        assert!(nonzero > 0);
    };
    // full and base-only stores differ (the tail's experts are picked)
    let (l, t, sel, wts, x) = &cs[1];
    assert_ne!(run(&g, &full, *l, sel, wts, x, k, *t, c.dim), run(&g, &only, *l, sel, wts, x, k, *t, c.dim));
    st.tail_begin(&g, &bg, &ri(&tail), 0, false).unwrap();
    assert_eq!(st.tail_info().map(|i| (i.0, i.2)), Some((tail.len(), false)));
    cmp(&st, &only, "tail uploading, off");
    st.tail_wait(&g, &bg).unwrap();
    assert_eq!(st.tail_info().map(|i| i.2), Some(true));
    cmp(&st, &full, "tail on");
    st.tail_end(&g, &bg).unwrap();
    assert!(st.tail_info().is_none());
    cmp(&st, &only, "tail dropped");
    // again, fed in batches while "steps" run, and switched on by polling
    st.tail_begin(&g, &bg, &ri(&tail), 0, false).unwrap();
    assert!(!st.tail_poll(&g).unwrap(), "nothing enqueued yet: the tail cannot be on");
    let t0 = std::time::Instant::now();
    while st.tail_info().is_some_and(|i| !i.2) {
        assert!(t0.elapsed().as_secs() < 60, "the tail never switched on");
        st.tail_feed(&g, &bg, 5).unwrap();
        st.tail_poll(&g).unwrap();
    }
    cmp(&st, &full, "tail on again (poll)");
}

/// [wild] LUMA_LEND_SWAP: after `tail_swap_begin` the store computes exactly what one store with the base and the tail
/// minus the leaving experts computes; once the entering ones are fed and polled in, what one store with those added
/// computes (a T16 expert entering a codebook expert's larger region included)
#[test]
fn tail_swap_equals_one_store() {
    let g = Gpu::new(0).unwrap();
    let c = ExpCfg { n_layers: 3, n_experts: 12, inter: 2304, dim: 5120, lim: 10.0 };
    let mut seed = 0x5a17_0000_0000_0007u64;
    let t16e = |seed: &mut u64| {
        let (gu, dn) = (GType::T16K15, GType::T16K2);
        Mats { gu, dn, gate: t16_matrix(gu, c.dim, c.inter, seed), up: t16_matrix(gu, c.dim, c.inter, seed), down: t16_matrix(dn, c.inter, c.dim, seed) }
    };
    let cbe = |gu: GType, dn: GType, seed: &mut u64| Mats { gu, dn, gate: cb_rows(gu, c.inter, c.dim, seed), up: cb_rows(gu, c.inter, c.dim, seed), down: cb_rows(dn, c.dim, c.inter, seed) };
    let mut base: Vec<((usize, usize), Mats)> = vec![];
    let mut tail: Vec<((usize, usize), Mats)> = vec![];
    for e in 0..8 {
        let m = t16e(&mut seed);
        if e < 4 { base.push(((0, e), m)) } else { tail.push(((0, e), m)) }
    }
    for e in 0..6 {
        let m = cbe(GType::Iq3Xxs, GType::Iq3Xxs, &mut seed);
        if e < 3 { base.push(((1, e), m)) } else { tail.push(((1, e), m)) }
    }
    base.push(((2, 0), t16e(&mut seed)));
    tail.push(((2, 1), t16e(&mut seed)));
    let leaving = [(0usize, 5usize), (0, 7), (1, 4)];
    let entering: Vec<((usize, usize), Mats)> = vec![((0, 8), t16e(&mut seed)), ((0, 9), t16e(&mut seed)), ((2, 4), t16e(&mut seed))];
    fn ri<'a>(v: impl IntoIterator<Item = &'a ((usize, usize), Mats)>) -> Vec<((usize, usize), RawExpert<'a>)> {
        v.into_iter().map(|(k, m)| (*k, raw(m))).collect()
    }
    let kept: Vec<&((usize, usize), Mats)> = tail.iter().filter(|(k, _)| !leaving.contains(k)).collect();
    let mid = GpuExperts::build(&g, c, &ri(base.iter().chain(kept.iter().copied())), true).unwrap();
    let fin = GpuExperts::build(&g, c, &ri(base.iter().chain(kept.iter().copied()).chain(entering.iter())), true).unwrap();
    let mut st = GpuExperts::build(&g, c, &ri(&base), true).unwrap();
    let bg = g.bg_stream().unwrap();
    st.tail_begin(&g, &bg, &ri(&tail), 0, false).unwrap();
    st.tail_wait(&g, &bg).unwrap();
    let k = 6;
    let mut cs = vec![];
    for l in 0..3 {
        for t in [1usize, 2, 8] {
            let sel: Vec<i32> = (0..t * k).map(|j| [0, 5, 8, 4, 7, 3, 1, 9, 11, 6, 2, 4][(j + 5 * (j / k) + l) % 12]).collect();
            let wts: Vec<f32> = (0..t * k).map(|_| 0.05 + (rng(&mut seed) % 100) as f32 * 0.003).collect();
            let x: Vec<f32> = (0..t * c.dim).map(|_| (rng(&mut seed) % 2001) as f32 / 1000.0 - 1.0).collect();
            cs.push((l, t, sel, wts, x));
        }
    }
    let cmp = |a: &GpuExperts, b: &GpuExperts, what: &str| {
        for (l, t, sel, wts, x) in &cs {
            let (p, q) = (run(&g, a, *l, sel, wts, x, k, *t, c.dim), run(&g, b, *l, sel, wts, x, k, *t, c.dim));
            let d = p.iter().zip(&q).filter(|(u, v)| u != v).count();
            println!("{what}: layer {l} T = {t}: {d} of {} outputs differ", p.len());
            assert_eq!(d, 0, "{what}: layer {l} T = {t}");
        }
    };
    let (placed, extra_leaving) = st.tail_swap_begin(&g, &bg, &leaving, &ri(&entering), &[], false, None, &[]).unwrap();
    assert!(extra_leaving.is_empty());
    assert_eq!(placed, vec![(0, 8), (0, 9), (2, 4)], "every entering expert fits a freed region");
    assert!(st.tail_swap_poll(&g).unwrap().is_none(), "nothing uploaded yet");
    cmp(&st, &mid, "swap begun (leaving out, entering not yet in)");
    let t0 = std::time::Instant::now();
    loop {
        assert!(t0.elapsed().as_secs() < 60, "the re-pick never switched in");
        st.tail_feed(&g, &bg, 2).unwrap();
        if let Some((ent, _)) = st.tail_swap_poll(&g).unwrap() {
            assert_eq!(ent, placed);
            break;
        }
    }
    cmp(&st, &fin, "swap done");
    assert_eq!(st.tail_info().map(|i| (i.0, i.2)), Some((tail.len() - leaving.len() + entering.len(), true)));
}

/// LUMA_LEND_KEEP: `tail_evict` over the end of the tail's buffer computes exactly what one store without
/// the evicted experts computes, and `slot_ptrs_live` stops naming them; the region it returns, overwritten (as a short
/// prompt's prefill buffers would) and given back as `tail_swap_begin`'s extra free region, takes them in again, split
/// among them, and the store computes what one store with the whole tail computes
#[test]
fn tail_keep_evict_refill_equals_one_store() {
    let g = Gpu::new(0).unwrap();
    let c = ExpCfg { n_layers: 2, n_experts: 12, inter: 2304, dim: 5120, lim: 10.0 };
    let mut seed = 0x5a17_0000_0000_0011u64;
    let t16e = |seed: &mut u64| {
        let (gu, dn) = (GType::T16K15, GType::T16K2);
        Mats { gu, dn, gate: t16_matrix(gu, c.dim, c.inter, seed), up: t16_matrix(gu, c.dim, c.inter, seed), down: t16_matrix(dn, c.inter, c.dim, seed) }
    };
    let cbe = |seed: &mut u64| Mats { gu: GType::Iq3Xxs, dn: GType::Iq3Xxs, gate: cb_rows(GType::Iq3Xxs, c.inter, c.dim, seed), up: cb_rows(GType::Iq3Xxs, c.inter, c.dim, seed), down: cb_rows(GType::Iq3Xxs, c.dim, c.inter, seed) };
    let base: Vec<((usize, usize), Mats)> = vec![((0, 0), t16e(&mut seed)), ((1, 0), cbe(&mut seed))];
    let mut tail: Vec<((usize, usize), Mats)> = vec![];
    for e in 1..7 {
        tail.push(((0, e), t16e(&mut seed)));
        tail.push(((1, e), cbe(&mut seed)));
    }
    fn ri<'a>(v: impl IntoIterator<Item = &'a ((usize, usize), Mats)>) -> Vec<((usize, usize), RawExpert<'a>)> {
        v.into_iter().map(|(k, m)| (*k, raw(m))).collect()
    }
    let full = GpuExperts::build(&g, c, &ri(base.iter().chain(tail.iter())), true).unwrap();
    let mut st = GpuExperts::build(&g, c, &ri(&base), true).unwrap();
    let bg = g.bg_stream().unwrap();
    st.tail_begin(&g, &bg, &ri(&tail), 0, false).unwrap();
    st.tail_wait(&g, &bg).unwrap();
    let k = 6;
    let mut cs = vec![];
    for l in 0..2 {
        for t in [1usize, 2, 8] {
            let sel: Vec<i32> = (0..t * k).map(|j| [0, 5, 8, 4, 6, 3, 1, 9, 11, 2, 7, 10][(j + 5 * (j / k) + l) % 12]).collect();
            let wts: Vec<f32> = (0..t * k).map(|_| 0.05 + (rng(&mut seed) % 100) as f32 * 0.003).collect();
            let x: Vec<f32> = (0..t * c.dim).map(|_| (rng(&mut seed) % 2001) as f32 / 1000.0 - 1.0).collect();
            cs.push((l, t, sel, wts, x));
        }
    }
    let cmp = |a: &GpuExperts, b: &GpuExperts, what: &str| {
        for (l, t, sel, wts, x) in &cs {
            let (p, q) = (run(&g, a, *l, sel, wts, x, k, *t, c.dim), run(&g, b, *l, sel, wts, x, k, *t, c.dim));
            let d = p.iter().zip(&q).filter(|(u, v)| u != v).count();
            println!("{what}: layer {l} T = {t}: {d} of {} outputs differ", p.len());
            assert_eq!(d, 0, "{what}: layer {l} T = {t}");
        }
    };
    cmp(&st, &full, "tail on");
    // the last third of the buffer: the region given back starts where the first expert reaching into it does
    let (start, total) = st.tail_span().unwrap();
    let (hi, lo) = (start + total as u64, start + total as u64 - (total / 3) as u64);
    let (gone, low) = st.tail_evict(&g, &bg, lo, hi).unwrap();
    assert!(gone.len() >= 4 && low <= lo && low >= start, "{} evicted, region from {low:#x}", gone.len());
    let kept: Vec<&((usize, usize), Mats)> = tail.iter().filter(|(k, _)| !gone.contains(k)).collect();
    let mid = GpuExperts::build(&g, c, &ri(base.iter().chain(kept.iter().copied())), true).unwrap();
    cmp(&st, &mid, "evicted");
    for (key, _) in &tail {
        assert_eq!(st.slot_ptrs_live(key.0, key.1).is_some(), !gone.contains(key), "slot_ptrs_live {key:?}");
        assert!(st.slot_ptrs(key.0, key.1).is_none(), "slot_ptrs names only the base store");
    }
    assert!(st.slot_ptrs_live(0, 0).is_some());
    // the region used for something else, then given back
    g.memset(low, (hi - low) as usize).unwrap();
    g.sync().unwrap();
    cmp(&st, &mid, "region overwritten");
    let back: Vec<&((usize, usize), Mats)> = tail.iter().filter(|(k, _)| gone.contains(k)).collect();
    let (placed, extra_leaving) = st.tail_swap_begin(&g, &bg, &[], &ri(back.iter().copied()), &[(low, (hi - low) as usize)], false, None, &[]).unwrap();
    assert!(extra_leaving.is_empty());
    assert_eq!(placed.len(), gone.len(), "the region holds every evicted expert again");
    let t0 = std::time::Instant::now();
    loop {
        assert!(t0.elapsed().as_secs() < 60, "the refill never switched in");
        st.tail_feed(&g, &bg, 2).unwrap();
        if st.tail_swap_poll(&g).unwrap().is_some() {
            break;
        }
    }
    cmp(&st, &full, "refilled");
}

/// LUMA_LEND_DEFRAG: coalescing two non-contiguous small freed holes (or adjacent freed slots) fits a larger mixed-width
/// entering expert and produces bit-identical outputs to a single combined store.
#[test]
fn tail_swap_defrag_equals_one_store() {
    let g = Gpu::new(0).unwrap();
    let c = ExpCfg { n_layers: 2, n_experts: 12, inter: 2304, dim: 5120, lim: 10.0 };
    let mut seed = 0xdef4_a900_0000_0001u64;
    let tre = |gu: GType, dn: GType, seed: &mut u64| Mats {
        gu,
        dn,
        gate: t16_matrix(gu, c.dim, c.inter, seed),
        up: t16_matrix(gu, c.dim, c.inter, seed),
        down: t16_matrix(dn, c.inter, c.dim, seed),
    };
    let base: Vec<((usize, usize), Mats)> = vec![
        ((0, 0), tre(GType::Exl3M1K2, GType::Exl3M1K2, &mut seed)),
        ((1, 0), tre(GType::Exl3M1K15, GType::Exl3M1K15, &mut seed)),
    ];
    let tail: Vec<((usize, usize), Mats)> = vec![
        ((0, 1), tre(GType::Exl3M1K2, GType::Exl3M1K2, &mut seed)),
        ((0, 2), tre(GType::Exl3M1K2, GType::Exl3M1K2, &mut seed)),
        ((1, 1), tre(GType::Exl3M1K15, GType::Exl3M1K15, &mut seed)),
        ((1, 2), tre(GType::Exl3M1K15, GType::Exl3M1K15, &mut seed)),
        ((1, 3), tre(GType::Exl3M1K15, GType::Exl3M1K15, &mut seed)),
    ];
    let entering: Vec<((usize, usize), Mats)> = vec![
        ((0, 3), tre(GType::Exl3M1K3, GType::Exl3M1K3, &mut seed)),
    ];
    fn ri<'a>(v: impl IntoIterator<Item = &'a ((usize, usize), Mats)>) -> Vec<((usize, usize), RawExpert<'a>)> {
        v.into_iter().map(|(k, m)| (*k, raw(m))).collect()
    }
    let mut st = GpuExperts::build(&g, c, &ri(&base), true).unwrap();
    let bg = g.bg_stream().unwrap();
    let total: usize = ri(&tail).iter().map(|(_, x)| x.gate.len().next_multiple_of(256) + x.up.len().next_multiple_of(256) + x.down.len().next_multiple_of(256)).sum();
    st.tail_begin(&g, &bg, &ri(&tail), total, true).unwrap();
    st.tail_wait(&g, &bg).unwrap();
    // Leave two adjacent 1.5-bit experts; together their coalesced hole fits one 3-bit expert that fits neither alone.
    let leaving = vec![(1, 1), (1, 2)];
    let (placed, extra_leaving) = st.tail_swap_begin(&g, &bg, &leaving, &ri(&entering), &[], true, None, &[]).unwrap();
    assert!(extra_leaving.is_empty());
    assert_eq!(placed, vec![(0, 3)], "coalesced 2x1.5-bit hole fits 3-bit entering expert");
    let t0 = std::time::Instant::now();
    loop {
        assert!(t0.elapsed().as_secs() < 60, "defrag swap never switched in");
        st.tail_feed(&g, &bg, 2).unwrap();
        if let Some((ent, _)) = st.tail_swap_poll(&g).unwrap() {
            assert_eq!(ent, placed);
            break;
        }
    }
    let kept: Vec<&((usize, usize), Mats)> = tail.iter().filter(|(k, _)| !leaving.contains(k)).chain(entering.iter()).collect();
    let fin = GpuExperts::build(&g, c, &ri(base.iter().chain(kept.iter().copied())), true).unwrap();
    let k = 4;
    for l in 0..2 {
        for t in [1usize, 2] {
            let sel: Vec<i32> = (0..t * k).map(|j| [0, 1, 2, 3][(j + l) % 4]).collect();
            let wts: Vec<f32> = (0..t * k).map(|_| 0.1 + (rng(&mut seed) % 100) as f32 * 0.002).collect();
            let x: Vec<f32> = (0..t * c.dim).map(|_| (rng(&mut seed) % 2001) as f32 / 1000.0 - 1.0).collect();
            let (p, q) = (run(&g, &st, l, &sel, &wts, &x, k, t, c.dim), run(&g, &fin, l, &sel, &wts, &x, k, t, c.dim));
            assert_eq!(p, q, "defrag swap layer {l} T={t}");
        }
    }
}

/// LUMA_TRADE: experts of the store that change places with others of their types, in their own layer and across layers, while
/// the tail is picked again: at each stage the store computes what one store built with the experts it has then computes; also
/// after the tail has gone, and where it goes with a trade's uploads still to come
#[test]
fn traded_store_equals_one_store() {
    let g = Gpu::new(0).unwrap();
    let c = ExpCfg { n_layers: 3, n_experts: 12, inter: 2304, dim: 5120, lim: 10.0 };
    let mut seed = 0x7a4d_e000_0000_0003u64;
    let mut t16e = || {
        let (gu, dn, seed) = (GType::T16K15, GType::T16K2, &mut seed);
        Mats { gu, dn, gate: t16_matrix(gu, c.dim, c.inter, seed), up: t16_matrix(gu, c.dim, c.inter, seed), down: t16_matrix(dn, c.inter, c.dim, seed) }
    };
    type Item = ((usize, usize), Mats);
    let base: Vec<Item> = [(0, 0), (0, 1), (1, 0), (1, 1), (1, 2), (2, 0)].map(|k| (k, t16e())).into();
    let tail: Vec<Item> = [(0, 4), (1, 5), (2, 6)].map(|k| (k, t16e())).into();
    // (0, 1) for (0, 7), (1, 2) for (2, 9), then (0, 7) for (1, 8); the tail's (1, 5) for (0, 5)
    let inn: Vec<Item> = [(0, 7), (2, 9), (1, 8)].map(|k| (k, t16e())).into();
    let entering: Vec<Item> = vec![((0, 5), t16e())];
    fn ri<'a>(v: impl IntoIterator<Item = &'a Item>) -> Vec<((usize, usize), RawExpert<'a>)> {
        v.into_iter().map(|(k, m)| (*k, raw(m))).collect()
    }
    let all = || base.iter().chain(&tail).chain(&inn).chain(&entering);
    let with = |keys: &[(usize, usize)]| GpuExperts::build(&g, c, &ri(all().filter(|x| keys.contains(&x.0))), true).unwrap();
    let k = 6;
    let mut cs = vec![];
    for l in 0..3 {
        for t in [1usize, 2, 8] {
            let sel: Vec<i32> = (0..t * k).map(|j| [0, 1, 2, 4, 5, 7, 8, 9, 6, 11, 0, 7][(j + 5 * (j / k) + l) % 12]).collect();
            let wts: Vec<f32> = (0..t * k).map(|j| 0.05 + (j % 7) as f32 * 0.03).collect();
            let x: Vec<f32> = (0..t * c.dim).map(|j| ((j * 7919 + l) % 2001) as f32 / 1000.0 - 1.0).collect();
            cs.push((l, t, sel, wts, x));
        }
    }
    let same = |st: &GpuExperts, keys: &[(usize, usize)], what: &str| {
        let one = with(keys);
        for (l, t, sel, wts, x) in &cs {
            let (p, q) = (run(&g, st, *l, sel, wts, x, k, *t, c.dim), run(&g, &one, *l, sel, wts, x, k, *t, c.dim));
            assert!(p == q, "{what}: layer {l} T = {t}");
        }
    };
    let trade = |out, i: usize| (Trade { out, inn: inn[i].0 }, raw(&inn[i].1));
    let mut st = GpuExperts::build(&g, c, &ri(&base), true).unwrap();
    let bg = g.bg_stream().unwrap();
    st.tail_begin(&g, &bg, &ri(&tail), 0, false).unwrap();
    st.tail_wait(&g, &bg).unwrap();
    st.tail_swap_begin(&g, &bg, &[(1, 5)], &ri(&entering), &[], true, None, &[trade((0, 1), 0), trade((1, 2), 1)]).unwrap();
    assert!(st.trading() && !st.has(0, 1) && !st.has(1, 2) && !st.has(0, 7));
    same(&st, &[(0, 0), (1, 0), (1, 1), (2, 0), (0, 4), (2, 6)], "begun");
    st.tail_feed(&g, &bg, usize::MAX).unwrap();
    g.sync_bg(&bg).unwrap();
    st.tail_swap_poll(&g).unwrap().expect("uploaded");
    assert!(!st.trading() && st.has(0, 7) && st.has(2, 9));
    same(&st, &[(0, 0), (1, 0), (1, 1), (2, 0), (0, 7), (2, 9), (0, 4), (2, 6), (0, 5)], "in");
    st.tail_end(&g, &bg).unwrap();
    same(&st, &[(0, 0), (1, 0), (1, 1), (2, 0), (0, 7), (2, 9)], "without the tail");
    // the tail again, and dropped with a trade begun and nothing of it uploaded
    st.tail_begin(&g, &bg, &ri(&tail), 0, false).unwrap();
    st.tail_wait(&g, &bg).unwrap();
    st.tail_swap_begin(&g, &bg, &[], &[], &[], true, None, &[trade((0, 7), 2)]).unwrap();
    st.tail_end(&g, &bg).unwrap();
    assert!(st.has(1, 8) && !st.has(0, 7));
    same(&st, &[(0, 0), (1, 0), (1, 1), (2, 0), (1, 8), (2, 9)], "dropped with a trade under way");
}
