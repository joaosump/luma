//! CPU expert kernel benchmark: weight GB/s per format and thread count over 64 experts (far beyond L3),
//! ms per layer for 6 mixed-type experts, and the pool's fixed per-call overhead.
//! cargo run --release --bin cpubench [-- quick] [fmt=Q2_0] [t16]
//! LUMA_BENCH_CPUS=a,b,..: the CPUs to run on (the first one for single-thread rates, the next ones for
//! the pools, the last for the spinning caller); default 0.. (one thread per P-core at 8). `t16`: only the T16 rows
//! (in-cache kernel rate and 6-expert layer calls of dsx-t16's two layer mixes next to IQ2_XXS and IQ1_M).

use luma::cpu::moe::{CpuMoe, ExpertW};
use luma::cpu::pool::{Ctx, Pool};
use luma::cpu::qdot::{QAct, dot_rows};
use luma::gguf::GType;
use half::f16;
use std::time::{Duration, Instant};

const DIM: usize = 5120;
const INTER: usize = 2304;

struct Rng(u64);
impl Rng {
    fn u64(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn normal(&mut self) -> f32 {
        let a = ((self.u64() >> 40) as f32 / (1u64 << 24) as f32).max(1e-7);
        let b = (self.u64() >> 40) as f32 / (1u64 << 24) as f32;
        (-2.0 * a.ln()).sqrt() * (std::f32::consts::TAU * b).cos()
    }
}

fn rand_rows(ty: GType, nr: usize, cols: usize, rng: &mut Rng) -> Vec<u8> {
    if luma::t16::k2(ty).is_some() {
        return t16_mat(ty, cols, nr, rng);
    }
    let n = ty.row_bytes(cols) * nr;
    let mut v = vec![0u8; n.div_ceil(8) * 8];
    for c in v.chunks_exact_mut(8) {
        c.copy_from_slice(&rng.u64().to_le_bytes());
    }
    v.truncate(n);
    let (_, bs) = ty.block();
    let (at, d) = match ty {
        GType::Q2_0 | GType::Q8_0 => (0, 0.02),
        GType::Iq2Xxs | GType::Iq2Xs | GType::Iq3Xxs | GType::Iq2S | GType::Iq1S | GType::Iq1M => (0, 0.0005),
        GType::Ptq1_0 => (26, 0.02),
        GType::Q2K => (80, 0.001),
        _ => (108, 0.001),
    };
    for blk in v.chunks_exact_mut(bs) {
        if ty == GType::Iq1M {
            // d's bits in the top nibbles of the four scale words
            let h = f16::from_f32(d).to_bits();
            for i in 0..4 {
                blk[49 + 2 * i] = (blk[49 + 2 * i] & 0x0f) | (((h >> (4 * i)) & 15) as u8) << 4;
            }
            continue;
        }
        blk[at..at + 2].copy_from_slice(&f16::from_f32(d).to_le_bytes());
        if ty == GType::Q2K {
            blk[82..84].copy_from_slice(&f16::from_f32(d * 0.5).to_le_bytes());
        }
    }
    v
}

/// a random T16 matrix (k inputs, n outputs): random trellis bits, suh / svh ~ +-0.01..0.03
fn t16_mat(ty: GType, k: usize, n: usize, rng: &mut Rng) -> Vec<u8> {
    let tb = luma::t16::trellis_bytes(luma::t16::k2(ty).unwrap(), k, n);
    let mut v: Vec<u8> = (0..luma::t16::matrix_bytes(ty, k, n)).map(|_| rng.u64() as u8).collect();
    for c in v[tb..].chunks_exact_mut(2) {
        let s = 0.02 * (0.5 + (rng.u64() % 1000) as f32 / 1000.0) * if rng.u64() % 2 == 0 { 1.0 } else { -1.0 };
        c.copy_from_slice(&f16::from_f32(s).to_le_bytes());
    }
    v
}

struct Ex {
    gu: GType,
    dn: GType,
    gate: Vec<u8>,
    up: Vec<u8>,
    down: Vec<u8>,
}

fn make(types: &[(GType, GType)], n: usize, rng: &mut Rng) -> Vec<Ex> {
    (0..n)
        .map(|i| {
            let (gu, dn) = types[i % types.len()];
            Ex {
                gu,
                dn,
                gate: rand_rows(gu, INTER, DIM, rng),
                up: rand_rows(gu, INTER, DIM, rng),
                down: rand_rows(dn, DIM, INTER, rng),
            }
        })
        .collect()
}

fn views(exs: &[Ex]) -> Vec<ExpertW<'_>> {
    exs.iter()
        .map(|e| ExpertW {
            gu: e.gu,
            gate: &e.gate,
            up: &e.up,
            dn: e.dn,
            down: &e.down,
            tails: luma::cpu::moe::NO_TAILS,
        })
        .collect()
}

/// Layer calls of 6 experts each, cycling through all of them `passes` times: (GB/s of weights, ms per call).
fn layer_rate(moe: &mut CpuMoe, ew: &[ExpertW], t: usize, passes: usize, rng: &mut Rng) -> (f64, f64) {
    let x: Vec<f32> = (0..t * DIM).map(|_| rng.normal()).collect();
    let w = vec![1.0f32 / 6.0; 6 * t];
    let mut out = vec![0f32; t * DIM];
    let groups = ew.len() / 6;
    let mut call = |g: usize| moe.forward(&ew[6 * g..6 * g + 6], DIM, &x, t, &w, &mut out);
    for g in 0..groups {
        call(g); // warm-up pass (page faults, pool spin-up)
    }
    let t0 = Instant::now();
    let mut bytes = 0usize;
    for _ in 0..passes {
        for g in 0..groups {
            call(g);
            bytes += ew[6 * g..6 * g + 6].iter().map(|e| e.bytes()).sum::<usize>();
        }
    }
    let dt = t0.elapsed().as_secs_f64();
    (bytes as f64 / dt / 1e9, dt / (passes * groups) as f64 * 1e3)
}

/// LUMA_BENCH_CPUS, else 0.. (n = 8: one thread per P-core of the i7-12700K); at least 3 (single-thread, pool, caller)
fn bench_cpus() -> Option<Vec<usize>> {
    let v = std::env::var("LUMA_BENCH_CPUS").ok()?;
    let l: Vec<usize> = v.split(',').filter(|c| !c.trim().is_empty()).map(|c| c.trim().parse()).collect::<Result<_, _>>().unwrap_or_default();
    if l.len() < 3 {
        eprintln!("LUMA_BENCH_CPUS={v}: want at least 3 comma-separated CPU numbers (single-thread, pool..., caller)");
        std::process::exit(2);
    }
    Some(l)
}

fn cpus(n: usize) -> Vec<usize> {
    if let Some(l) = bench_cpus() {
        // the first is the single-thread CPU, the last the caller's
        return if n == 1 { l[..1].to_vec() } else { l[1..(n + 1).min(l.len() - 1)].to_vec() };
    }
    match n {
        1 => vec![0],
        8 => (0..8).map(|c| 2 * c).collect(), // one thread per P-core
        _ => (0..n).collect(),
    }
}

fn caller_cpu() -> usize {
    bench_cpus().map_or_else(luma::cpu::pool::main_cpu, |l| *l.last().unwrap())
}

/// T16 next to the IQ experts: single-thread in-cache rate of the T16 kernel (64 outputs of a 5120-input
/// matrix, gemv_multi), then 6-expert layer calls streamed from RAM for dsx-t16's layer mixes (gate/up / down 1.5 / 2
/// in layers 0-19, 2 / 2.5 in 20-39) and uniform IQ2_XXS / IQ1_M; and the EXL3 mul1 kernel (m1k) at the
/// 1.68bpw quant's rates (K 1.5 in layers 6-34, 2 elsewhere, all roles) and K 2.5 next to T16 K 2.5
fn t16_bench(nexp: usize, threads: &[usize], rng: &mut Rng) {
    use luma::cpu::t16k::{Act, isa, scales};
    use GType::*;
    luma::cpu::pool::pin_to(cpus(1)[0]);
    println!("T16 / EXL3 mul1 kernels: {:?}; in-cache rate, 1 thread (64 outputs x 5120 inputs, L2-resident)", isa());
    for ty in [T16K15, T16K2, T16K25, Exl3M1K15, Exl3M1K2, Exl3M1K25, Exl3M1K3] {
        let (k2, m1) = (luma::t16::k2(ty).unwrap(), luma::t16::mul1(ty));
        let m = t16_mat(ty, DIM, INTER, rng);
        let bytes = 4 * (DIM / 16) * luma::t16::tile_bytes(k2);
        let mut line = format!("  {ty:?}:");
        for t in [1usize, 2, 4, 6, 8] {
            let acts: Vec<Act> = (0..t)
                .map(|_| {
                    let x: Vec<f32> = (0..DIM).map(|_| rng.normal()).collect();
                    let mut a = Act::default();
                    let suh = scales(&m, k2, DIM, INTER).0;
                    if m1 { luma::cpu::m1k::prep(&x, suh, DIM, &mut a) } else { luma::cpu::t16k::prep(&x, suh, DIM, &mut a) }
                    a
                })
                .collect();
            let ar: Vec<&Act> = acts.iter().collect();
            let mut outs = vec![vec![0f32; 64]; t];
            let reps = 2000;
            let t0 = Instant::now();
            for _ in 0..reps {
                let mut or: Vec<&mut [f32]> = outs.iter_mut().map(|v| &mut v[..]).collect();
                if m1 {
                    luma::cpu::m1k::gemv_multi(&m, k2, DIM, INTER, &ar, 0, 4, &mut or);
                } else {
                    luma::cpu::t16k::gemv_multi(&m, k2, DIM, INTER, &ar, 0, 4, &mut or);
                }
            }
            let gbs = (bytes * reps) as f64 / t0.elapsed().as_secs_f64() / 1e9;
            line += &format!("  T={t} {gbs:5.1} GB/s");
        }
        println!("{line}");
    }
    for ty in [Iq2Xxs, Iq1M] {
        let rows = rand_rows(ty, 64, DIM, rng);
        let mut line = format!("  {ty:?}:");
        for t in [1usize, 6] {
            let x: Vec<f32> = (0..t * DIM).map(|_| rng.normal()).collect();
            let act = QAct::new(&x, t, DIM, &[ty]);
            let mut out = vec![0f32; t * 64];
            let reps = 2000;
            let t0 = Instant::now();
            for _ in 0..reps {
                dot_rows(ty, &rows, DIM, &act, &mut out);
            }
            let gbs = (rows.len() * reps) as f64 / t0.elapsed().as_secs_f64() / 1e9;
            line += &format!("  T={t} {gbs:5.1} GB/s");
        }
        println!("{line}");
    }
    luma::cpu::pool::pin_to(caller_cpu());
    println!("\n6-expert layer calls streamed from RAM, {nexp} experts per set");
    println!("{:12} {:>7} {:>9} {:>16} {:>16}", "set", "threads", "MB/call", "T=1 GB/s (ms)", "T=6 GB/s (ms)");
    for (name, gu, dn) in [("T16 1.5/2", T16K15, T16K2), ("T16 2/2.5", T16K2, T16K25), ("EXL3 1.5", Exl3M1K15, Exl3M1K15), ("EXL3 2", Exl3M1K2, Exl3M1K2), ("T16 2.5", T16K25, T16K25), ("EXL3 2.5", Exl3M1K25, Exl3M1K25), ("EXL3 3", Exl3M1K3, Exl3M1K3), ("IQ2_XXS", Iq2Xxs, Iq2Xxs), ("IQ1_M", Iq1M, Iq1M)] {
        let exs = make(&[(gu, dn)], nexp, rng);
        let ew = views(&exs);
        let mb = ew[..6].iter().map(|e| e.bytes()).sum::<usize>() as f64 / 1e6;
        for &th in threads {
            let mut moe = CpuMoe::new(Pool::new(&cpus(th), Duration::from_millis(5)));
            let (a, am) = layer_rate(&mut moe, &ew, 1, 3, rng);
            let (b, bm) = layer_rate(&mut moe, &ew, 6, 3, rng);
            println!("{name:12} {th:>7} {mb:>9.1} {a:>8.1} ({am:5.2}) {b:>8.1} ({bm:5.2})");
        }
    }
}

fn main() {
    let quick = std::env::args().any(|a| a == "quick");
    let nexp = if quick { 12 } else { 64 };
    let mut rng = Rng(0x2545f4914f6cdd1d);
    use GType::*;
    if std::env::args().any(|a| a == "t16") {
        let n = bench_cpus().map_or(16, |l| l.len().saturating_sub(2).max(1));
        let th: Vec<usize> = [1usize, 8, 16].into_iter().filter(|&t| t <= n).chain((n > 1 && ![8, 16].contains(&n)).then_some(n)).collect();
        t16_bench(nexp, &th, &mut rng);
        return;
    }

    // in-cache single-thread kernel rate on a P-core: the compute ceiling per thread
    luma::cpu::pool::pin_to(cpus(1)[0]);
    println!("in-cache kernel rate, 1 thread on a P-core (64 rows x 5120, L2-resident)");
    for ty in [Q2_0, Ptq1_0, Q2K, Q3K, Q8_0, Iq2Xxs, Iq2Xs, Iq3Xxs, Iq2S, Iq1S, Iq1M] {
        let rows = rand_rows(ty, 64, DIM, &mut rng);
        let mut line = format!("  {ty:?}:");
        for t in [1usize, 6] {
            let x: Vec<f32> = (0..t * DIM).map(|_| rng.normal()).collect();
            let act = QAct::new(&x, t, DIM, &[ty]);
            let mut out = vec![0f32; t * 64];
            let reps = 2000;
            let t0 = Instant::now();
            for _ in 0..reps {
                dot_rows(ty, &rows, DIM, &act, &mut out);
            }
            let gbs = (rows.len() * reps) as f64 / t0.elapsed().as_secs_f64() / 1e9;
            line += &format!("  T={t} {gbs:5.1} GB/s");
        }
        println!("{line}");
    }

    // the caller spins while workers run: keep it off the pool's CPUs (16 = first E-core)
    luma::cpu::pool::pin_to(caller_cpu());
    println!(
        "\nweights streamed from RAM, {nexp} experts per format, calls of 6 experts (all T tokens routed to each)"
    );
    println!(
        "{:8} {:>7} {:>16} {:>16}",
        "format", "threads", "T=1 GB/s (ms)", "T=6 GB/s (ms)"
    );
    let only = std::env::args().find_map(|a| a.strip_prefix("fmt=").map(str::to_string));
    for ty in [Q2_0, Ptq1_0, Q2K, Q3K, Q8_0, Iq2Xxs, Iq2Xs, Iq3Xxs, Iq2S, Iq1S, Iq1M] {
        if only.as_ref().is_some_and(|o| *o != format!("{ty:?}")) {
            continue;
        }
        let n = if ty == Q8_0 { nexp.min(24) } else { nexp };
        let exs = make(&[(ty, ty)], n, &mut rng);
        let ew = views(&exs);
        for th in [1usize, 8, 16] {
            let mut moe = CpuMoe::new(Pool::new(&cpus(th), Duration::from_millis(5)));
            let passes = if th == 1 { 1 } else { 3 };
            let (a, am) = layer_rate(&mut moe, &ew, 1, passes, &mut rng);
            let (b, bm) = layer_rate(&mut moe, &ew, 6, passes, &mut rng);
            println!(
                "{:8} {:>7} {:>8.1} ({:5.2}) {:>8.1} ({:5.2})",
                format!("{ty:?}"),
                th,
                a,
                am,
                b,
                bm
            );
        }
    }

    println!("\nmixed layer: 6 experts per call over {nexp}, gate+up / down types cycling");
    let mix = [
        (Q2_0, Q3K),
        (Ptq1_0, Q2_0),
        (Q2_0, Q2_0),
        (Q3K, Q3K),
        (Ptq1_0, Ptq1_0),
        (Q2_0, Ptq1_0),
        (Q2K, Iq3Xxs),
        (Iq3Xxs, Q2K),
    ];
    let exs = make(&mix, nexp, &mut rng);
    let ew = views(&exs);
    let per6: f64 = ew.iter().map(|e| e.bytes()).sum::<usize>() as f64 / ew.len() as f64 * 6.0 / 1e6;
    println!("  {per6:.1} MB of weights per layer call");
    for th in [8usize, 16] {
        let mut moe = CpuMoe::new(Pool::new(&cpus(th), Duration::from_millis(5)));
        for t in [1usize, 6] {
            let (g, ms) = layer_rate(&mut moe, &ew, t, 3, &mut rng);
            println!("  {th:2} threads T={t}: {ms:.3} ms per layer ({g:.1} GB/s)");
        }
    }

    println!("\nfixed overhead per call, 16 threads");
    let pool = Pool::new(&cpus(16), Duration::from_millis(2));
    let empty = |c: &Ctx| c.barrier();
    let time = |f: &mut dyn FnMut(), n: usize, gap: Duration| -> f64 {
        let mut tot = 0.0;
        for _ in 0..n {
            if gap > Duration::from_millis(1) {
                std::thread::sleep(gap);
            } else {
                let t = Instant::now();
                while t.elapsed() < gap {} // caller busy elsewhere (e.g. waiting on the GPU)
            }
            let t0 = Instant::now();
            f();
            tot += t0.elapsed().as_secs_f64();
        }
        tot / n as f64 * 1e6
    };
    for _ in 0..1000 {
        pool.run(&empty);
    }
    println!(
        "  pool.run + 1 barrier, hot:          {:6.2} us",
        time(&mut || pool.run(&empty), 20000, Duration::ZERO)
    );
    println!(
        "  pool.run + 1 barrier, 0.5 ms busy gap:{:6.2} us",
        time(&mut || pool.run(&empty), 2000, Duration::from_micros(500))
    );
    println!(
        "  pool.run + 1 barrier, parked (5 ms sleep):{:6.2} us",
        time(&mut || pool.run(&empty), 200, Duration::from_millis(5))
    );
    let mut moe = CpuMoe::new(pool);
    let few = &ew[..6];
    for t in [1usize, 6] {
        let x: Vec<f32> = (0..t * DIM).map(|_| rng.normal()).collect();
        let w0 = vec![0f32; 6 * t]; // nothing routed: quantize x, dispatch, barrier, return
        let mut out = vec![0f32; t * DIM];
        let us = time(
            &mut || moe.forward(few, DIM, &x, t, &w0, &mut out),
            5000,
            Duration::ZERO,
        );
        println!("  CpuMoe::forward with no routed rows, T={t}: {us:6.2} us (incl. quantizing x)");
    }
}
