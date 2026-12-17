//! Persistent pinned worker pool: one job per call, all workers run it, spin-then-park between calls.
//! The caller does not take part; it spins until every worker is done.

use std::cell::UnsafeCell;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::*};
use std::thread::{self, JoinHandle, Thread};
use std::time::{Duration, Instant};

#[repr(align(128))]
#[derive(Default)]
struct Line<T>(T);

type Job = *const (dyn Fn(&Ctx) + Sync);

struct Shared {
    n: usize,
    epoch: Line<AtomicU64>,
    done: Line<AtomicUsize>,
    bar_count: Line<AtomicUsize>,
    bar_gen: Line<AtomicUsize>,
    sleeping: Vec<Line<AtomicBool>>,
    stop: AtomicBool,
    spin: Duration,
    job: UnsafeCell<Option<Job>>,
}
unsafe impl Sync for Shared {}
unsafe impl Send for Shared {}

pub struct Ctx<'a> {
    pub id: usize,
    pub n: usize,
    sh: &'a Shared,
}

impl Ctx<'_> {
    /// Spin barrier across the pool's workers.
    pub fn barrier(&self) {
        let sh = self.sh;
        let g = sh.bar_gen.0.load(Acquire);
        if sh.bar_count.0.fetch_add(1, AcqRel) == sh.n - 1 {
            sh.bar_count.0.store(0, Relaxed);
            sh.bar_gen.0.store(g + 1, Release);
        } else {
            while sh.bar_gen.0.load(Acquire) == g {
                std::hint::spin_loop();
            }
        }
    }
}

pub struct Pool {
    sh: Arc<Shared>,
    threads: Vec<Thread>,
    handles: Vec<JoinHandle<()>>,
}

unsafe extern "C" {
    fn sched_setaffinity(pid: i32, cpusetsize: usize, mask: *const u64) -> i32;
    fn sched_getaffinity(pid: i32, cpusetsize: usize, mask: *mut u64) -> i32;
}

/// Logical CPUs in this process's affinity mask (sorted ascending), read once via `sched_getaffinity(0, ...)`.
pub fn allowed_cpus() -> &'static [usize] {
    static ALLOWED: std::sync::OnceLock<&'static [usize]> = std::sync::OnceLock::new();
    *ALLOWED.get_or_init(|| {
        let mut set = [0u64; 16]; // up to 1024 CPUs, matching pin_to_set
        let mut cpus = Vec::new();
        if unsafe { sched_getaffinity(0, std::mem::size_of_val(&set), set.as_mut_ptr()) } == 0 {
            for (wi, &word) in set.iter().enumerate() {
                let mut w = word;
                while w != 0 {
                    let bit = w.trailing_zeros() as usize;
                    cpus.push(wi * 64 + bit);
                    w &= w - 1;
                }
            }
        }
        Box::leak(cpus.into_boxed_slice())
    })
}

/// Pin the calling thread to one logical CPU.
pub fn pin_to(cpu: usize) -> bool {
    pin_to_set(&[cpu])
}

/// restrict the calling thread to `cpus`; false (the caller warns) when it cannot, or a CPU id is past the mask
pub fn pin_to_set(cpus: &[usize]) -> bool {
    let mut set = [0u64; 16]; // up to 1024 CPUs
    for &cpu in cpus {
        let Some(w) = set.get_mut(cpu / 64) else { return false };
        *w |= 1 << (cpu % 64);
    }
    unsafe { sched_setaffinity(0, std::mem::size_of_val(&set), set.as_ptr()) == 0 }
}

// CPU layout. Every spinning thread gets a physical core of its own: two spinners on one CPU time-slice, and the
// loser sees its flag milliseconds late. Defaults are for the Ryzen 9 9950X (16 cores, SMT siblings at +16, two
// CCDs 0-7 / 8-15); each list can be overridden: LUMA_POOL_CPUS, LUMA_MAIN_CPU, LUMA_WORKER_CPU, LUMA_AUX_CPUS
// (lists as "0-13" or "0,1,2"). The original layout was the i7-12700K's (P-cores 0-15, E-cores 16-19).
fn parse_list(v: &str) -> Option<Vec<usize>> {
    let mut out = vec![];
    for part in v.split(',').map(str::trim).filter(|p| !p.is_empty()) {
        match part.split_once('-') {
            Some((a, b)) => out.extend(a.trim().parse::<usize>().ok()?..=b.trim().parse::<usize>().ok()?),
            None => out.push(part.parse().ok()?),
        }
    }
    Some(out)
}
/// A CPU list variable, else `default()`. A value that is not a list stops the process with the variable named (read at
/// the first use, which may be a worker thread's start).
fn env_list(key: &str, default: impl FnOnce() -> Vec<usize>) -> &'static [usize] {
    let v = match std::env::var(key) {
        Ok(v) => parse_list(&v).unwrap_or_else(|| panic!("{key}={v:?}: not a CPU list (\"0-13\" or \"0,1,2\")")),
        Err(_) => default(),
    };
    Box::leak(v.into_boxed_slice())
}
fn env_one(key: &str, default: impl FnOnce() -> usize) -> usize {
    std::env::var(key).ok().and_then(|v| v.trim().parse().ok()).unwrap_or_else(default)
}

fn all_in_allowed(default: &[usize], allowed: &[usize]) -> bool {
    allowed.is_empty() || default.iter().all(|c| allowed.contains(c))
}
fn default_main_cpu(allowed: &[usize]) -> usize {
    if all_in_allowed(&[15], allowed) { 15 } else { *allowed.last().unwrap() }
}
fn default_worker_cpu(allowed: &[usize]) -> usize {
    if allowed.is_empty() {
        return 14;
    }
    let main = default_main_cpu(allowed);
    if allowed.contains(&14) && main != 14 {
        14
    } else {
        allowed.iter().rev().copied().find(|&c| c != main).unwrap_or(allowed[0])
    }
}
fn default_aux_cpus(allowed: &[usize]) -> Vec<usize> {
    const DEF: &[usize] = &[29, 30, 31];
    if all_in_allowed(DEF, allowed) {
        DEF.to_vec()
    } else {
        allowed[allowed.len().saturating_sub(3)..].to_vec()
    }
}
fn default_all_cpus(allowed: &[usize]) -> Vec<usize> {
    let def: Vec<usize> = (0..32).collect();
    if all_in_allowed(&def, allowed) { def } else { allowed.to_vec() }
}
fn default_pin_cpus(allowed: &[usize]) -> Vec<usize> {
    const DEF: &[usize] = &[24, 25, 26, 27];
    if all_in_allowed(DEF, allowed) {
        DEF.to_vec()
    } else {
        allowed[allowed.len().saturating_sub(4)..].to_vec()
    }
}
fn default_p_cores(allowed: &[usize]) -> Vec<usize> {
    let def: Vec<usize> = (0..14).collect();
    if all_in_allowed(&def, allowed) {
        return def;
    }
    let main = default_main_cpu(allowed);
    let worker = default_worker_cpu(allowed);
    let rest: Vec<usize> = allowed.iter().copied().filter(|&c| c != main && c != worker).collect();
    if !rest.is_empty() {
        return rest;
    }
    let other: Vec<usize> = allowed.iter().copied().filter(|&c| c != main).collect();
    if !other.is_empty() { other } else { vec![allowed[0]] }
}
fn default_sample_cpus(allowed: &[usize]) -> Vec<usize> {
    let def: Vec<usize> = (16..24).collect();
    if all_in_allowed(&def, allowed) {
        def
    } else {
        allowed[..allowed.len().min(8)].to_vec()
    }
}
fn default_engram_cpus(allowed: &[usize]) -> Vec<usize> {
    let def: Vec<usize> = (16..32).collect();
    if all_in_allowed(&def, allowed) {
        def
    } else {
        allowed.to_vec()
    }
}

macro_rules! cached {
    ($name:ident, $t:ty, $e:expr) => {
        pub fn $name() -> $t {
            static C: std::sync::OnceLock<$t> = std::sync::OnceLock::new();
            *C.get_or_init(|| $e)
        }
    };
}
cached!(main_cpu, usize, env_one("LUMA_MAIN_CPU", || default_main_cpu(allowed_cpus())));
cached!(worker_cpu, usize, env_one("LUMA_WORKER_CPU", || default_worker_cpu(allowed_cpus())));
cached!(aux_cpus, &'static [usize], env_list("LUMA_AUX_CPUS", || default_aux_cpus(allowed_cpus())));
cached!(all_cpus, &'static [usize], env_list("LUMA_ALL_CPUS", || default_all_cpus(allowed_cpus())));
// [DS-P35] Engram gather pool CPUs (LUMA_ENGRAM_CPUS): SMT siblings 16..31 so 128 pread/dequant threads do not
// preempt CpuMoe's P-cores 0..13 during prefill layer 0/1
cached!(engram_cpus, &'static [usize], env_list("LUMA_ENGRAM_CPUS", || default_engram_cpus(allowed_cpus())));
// the cold-expert readahead helpers (experts::cold_io)
cached!(cold_cpus, &'static [usize], env_list("LUMA_COLD_CPUS", || aux_cpus().to_vec()));
// prefill's pinned-staging helpers (gpumodel/prefill.rs PinStage): SMT siblings of expert-pool cores 8-11
cached!(pin_cpus, &'static [usize], env_list("LUMA_PREFILL_PIN_CPUS", || default_pin_cpus(allowed_cpus())));
// p_cores: the CPU expert pool's candidate CPUs (the first LUMA_CPU_THREADS of them are used)
cached!(p_cores, &'static [usize], env_list("LUMA_POOL_CPUS", || default_p_cores(allowed_cpus())));
// the server sampler's helper threads (server/sample.rs): SMT siblings of expert-pool cores, whose workers
// only spin while a token is sampled; the helpers park between tokens
cached!(sample_cpus, &'static [usize], env_list("LUMA_SAMPLE_CPUS", || default_sample_cpus(allowed_cpus())));

impl Pool {
    /// One worker per entry of `cpus`, pinned there; workers spin `spin` after a job before parking.
    pub fn new(cpus: &[usize], spin: Duration) -> Pool {
        let n = cpus.len();
        assert!(n > 0, "a CPU pool of no CPUs (LUMA_CPU_THREADS, LUMA_POOL_CPUS)");
        let sh = Arc::new(Shared {
            n,
            epoch: Line(AtomicU64::new(0)),
            done: Default::default(),
            bar_count: Default::default(),
            bar_gen: Default::default(),
            sleeping: (0..n).map(|_| Line::default()).collect(),
            stop: AtomicBool::new(false),
            spin,
            job: UnsafeCell::new(None),
        });
        let handles: Vec<JoinHandle<()>> = cpus
            .iter()
            .enumerate()
            .map(|(id, &cpu)| {
                let sh = sh.clone();
                thread::Builder::new()
                    .name(format!("cpu-exp-{id}"))
                    .spawn(move || worker(&sh, id, cpu))
                    .expect("spawn pool worker")
            })
            .collect();
        let threads = handles.iter().map(|h| h.thread().clone()).collect();
        Pool { sh, threads, handles }
    }

    pub fn threads(&self) -> usize {
        self.sh.n
    }

    /// Run `f` on every worker (ctx.id = 0..n) and wait for all of them.
    pub fn run<F: Fn(&Ctx) + Sync>(&self, f: &F) {
        self.run_beside(f, || ())
    }

    /// Run `f` on every worker (as `run`) while the calling thread runs `beside`, and return `beside`'s
    /// result once every worker is done, also when `beside` panics (the workers may borrow the caller's data).
    pub fn run_beside<F: Fn(&Ctx) + Sync, R>(&self, f: &F, beside: impl FnOnce() -> R) -> R {
        let sh = &*self.sh;
        let job: *const (dyn Fn(&Ctx) + Sync + '_) = f;
        // lifetime erased: we do not return before every worker has finished with it
        unsafe { *sh.job.get() = Some(std::mem::transmute::<*const (dyn Fn(&Ctx) + Sync + '_), Job>(job)) };
        sh.done.0.store(0, Relaxed);
        sh.epoch.0.fetch_add(1, SeqCst);
        for (i, t) in self.threads.iter().enumerate() {
            if sh.sleeping[i].0.load(SeqCst) {
                t.unpark();
            }
        }
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(beside));
        while sh.done.0.load(Acquire) != sh.n {
            std::hint::spin_loop();
        }
        match r {
            Ok(v) => v,
            Err(e) => std::panic::resume_unwind(e),
        }
    }
}

fn worker(sh: &Shared, id: usize, cpu: usize) {
    if !pin_to(cpu) {
        eprintln!("cpu pool: could not pin worker {id} to cpu {cpu}");
    }
    let mut seen = 0u64;
    loop {
        // wait for the next generation: spin, then park
        let t0 = Instant::now();
        let mut i = 0u32;
        loop {
            if sh.epoch.0.load(Acquire) != seen {
                break;
            }
            std::hint::spin_loop();
            i = i.wrapping_add(1);
            if i % 1024 == 0 && t0.elapsed() > sh.spin {
                sh.sleeping[id].0.store(true, SeqCst);
                if sh.epoch.0.load(SeqCst) == seen {
                    thread::park();
                }
                sh.sleeping[id].0.store(false, Relaxed);
            }
        }
        seen = sh.epoch.0.load(Acquire);
        if sh.stop.load(Acquire) {
            return;
        }
        let job = unsafe { (*sh.job.get()).unwrap() };
        let ctx = Ctx { id, n: sh.n, sh };
        if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe { (*job)(&ctx) })).is_err() {
            eprintln!("cpu pool worker {id} panicked");
            std::process::abort();
        }
        sh.done.0.fetch_add(1, Release);
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.sh.stop.store(true, Release);
        self.sh.epoch.0.fetch_add(1, SeqCst);
        for t in &self.threads {
            t.unpark();
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runs_and_barriers() {
        let pool = Pool::new(&[0, 1, 2, 3], Duration::from_micros(200));
        let hits = AtomicUsize::new(0);
        for round in 0..200 {
            let before = hits.load(Relaxed);
            pool.run(&|c: &Ctx| {
                hits.fetch_add(1, Relaxed);
                c.barrier();
                // everyone incremented before anyone passes the barrier
                assert!(hits.load(Relaxed) >= before + c.n);
                c.barrier();
            });
            assert_eq!(hits.load(Relaxed), 4 * (round + 1));
            if round % 50 == 0 {
                thread::sleep(Duration::from_millis(2)); // let workers park
            }
        }
    }

    #[test]
    fn defaults_preserve_9950x_when_full_mask_allowed() {
        let full: Vec<usize> = (0..32).collect();
        assert_eq!(default_main_cpu(&full), 15);
        assert_eq!(default_worker_cpu(&full), 14);
        assert_eq!(default_aux_cpus(&full), vec![29, 30, 31]);
        assert_eq!(default_all_cpus(&full), full);
        assert_eq!(default_pin_cpus(&full), vec![24, 25, 26, 27]);
        assert_eq!(default_p_cores(&full), (0..14).collect::<Vec<_>>());
        assert_eq!(default_sample_cpus(&full), (16..24).collect::<Vec<_>>());

        // Larger host containing 0..32 also preserves the exact 9950X defaults
        let big: Vec<usize> = (0..64).collect();
        assert_eq!(default_main_cpu(&big), 15);
        assert_eq!(default_worker_cpu(&big), 14);
        assert_eq!(default_aux_cpus(&big), vec![29, 30, 31]);
        assert_eq!(default_all_cpus(&big), (0..32).collect::<Vec<_>>());
        assert_eq!(default_pin_cpus(&big), vec![24, 25, 26, 27]);
        assert_eq!(default_p_cores(&big), (0..14).collect::<Vec<_>>());
        assert_eq!(default_sample_cpus(&big), (16..24).collect::<Vec<_>>());
    }

    #[test]
    fn defaults_fallback_within_restricted_affinity_masks() {
        for mask in [
            vec![0, 1, 2, 3],
            vec![4, 5, 6, 7, 8, 9, 10, 11],
            vec![2],
            vec![0, 1],
            vec![0, 14],
            vec![0, 15],
            vec![14, 15, 16, 17],
            (0..12).collect(),
        ] {
            let main = default_main_cpu(&mask);
            let worker = default_worker_cpu(&mask);
            let aux = default_aux_cpus(&mask);
            let all = default_all_cpus(&mask);
            let pin = default_pin_cpus(&mask);
            let pool = default_p_cores(&mask);
            let sample = default_sample_cpus(&mask);

            assert!(mask.contains(&main), "main {main} not in {mask:?}");
            assert!(mask.contains(&worker), "worker {worker} not in {mask:?}");
            for (name, set) in [
                ("aux", &aux),
                ("all", &all),
                ("pin", &pin),
                ("p_cores", &pool),
                ("sample", &sample),
            ] {
                assert!(!set.is_empty(), "{name} empty for {mask:?}");
                for c in set {
                    assert!(mask.contains(c), "{name} cpu {c} not in {mask:?}");
                }
            }
            if mask.len() >= 2 {
                assert_ne!(main, worker, "main and worker collided for {mask:?}");
            }
            if mask.len() >= 3 {
                assert!(!pool.contains(&main), "p_cores contains main for {mask:?}");
                assert!(!pool.contains(&worker), "p_cores contains worker for {mask:?}");
            }
        }
    }

    #[test]
    fn live_allowed_cpus_is_valid() {
        let allowed = allowed_cpus();
        assert!(!allowed.is_empty(), "sched_getaffinity returned no allowed CPUs");
        assert!(allowed.windows(2).all(|w| w[0] < w[1]), "allowed_cpus not strictly sorted");
        assert!(allowed.contains(&main_cpu()));
        assert!(allowed.contains(&worker_cpu()));
        assert!(!p_cores().is_empty() && p_cores().iter().all(|c| allowed.contains(c)));
        assert!(!aux_cpus().is_empty() && aux_cpus().iter().all(|c| allowed.contains(c)));
        assert!(!all_cpus().is_empty() && all_cpus().iter().all(|c| allowed.contains(c)));
        assert!(!pin_cpus().is_empty() && pin_cpus().iter().all(|c| allowed.contains(c)));
        assert!(!sample_cpus().is_empty() && sample_cpus().iter().all(|c| allowed.contains(c)));
    }
}
