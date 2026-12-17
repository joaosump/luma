#![cfg(feature = "cuda")]
//! The decode path's quality on the prefill gate's set (gpu_qwen_prefill `quality_set`: 25 real sequences, 28,396
//! positions, the llama.cpp FP32 oracle's logits of every position). Every sequence is teacher-forced through verify
//! windows of QWEN_TF_T (8) tokens, all committed: exactly the arithmetic of decoding (a verify row's is a plain
//! step's). Per decode variant (QWEN_TF_VARIANTS, comma list, default `fp32,mma,mmh`: the dense GEMVs as
//! QwenGpu::set_dense_mma 0 / 1 / 2, `+mix` the hc mixers on tensor cores too (set_mix_mma), `+few` the GEMVs of fewer
//! than 2048 rows (set_few_mma); `name:K=V;K=V` sets
//! environment variables before the variant's first pass, so env-selected kernels can be compared too), per position KL(oracle || engine) and argmax agreement; each later
//! variant against the first: the paired difference of the KLs (cluster bootstrap over blocks of 1,024 positions, as
//! the prefill gate: it passes when the 95% lower bound is <= 0, i.e. not statistically worse) and KL(first || variant),
//! how far the variant moves the logits. Tier off (the loaded store), hybrid experts as decoding runs them.
//! cargo test --release --features cuda --test gpu_qwen_tfgate -- --ignored --nocapture
//! Env: QWEN_TF_SET (default QWEN_FIXTURES' prefill/gate/set-g.txt), QWEN_TF_SEQS (the first n sequences; all),
//! QWEN_TF_OUT (per-position KL files kl-<variant>.f64, cluster.u32; default the temp dir's qwen-tfgate),
//! QW_CPU_THREADS (14), QW_LOAD_THREADS (8), QWEN_TF_EXPERT_GB (15). Inputs: QWEN_DATA, QWEN_SHARED, QWEN_FIXTURES
//! (tests/qwen_paths/mod.rs).
use luma::gguf::Gguf;
use luma::qwen::gpu::{Opts, QwenGpu};
use std::path::Path;

mod qwen_paths;
use qwen_paths::FIXTURES as W;

fn ids(p: &str) -> Vec<u32> {
    std::fs::read_to_string(p).unwrap().split(|c: char| c == ',' || c.is_whitespace()).filter(|s| !s.is_empty()).map(|s| s.parse().unwrap()).collect()
}

fn env<T: std::str::FromStr>(k: &str, d: T) -> T {
    std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d)
}

fn log_softmax(x: &[f32]) -> Vec<f64> {
    let m = x.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b)) as f64;
    let s: f64 = x.iter().map(|&v| (v as f64 - m).exp()).sum();
    let l = s.ln();
    x.iter().map(|&v| v as f64 - m - l).collect()
}

/// KL(p || q) over the vocabulary (natural log)
fn kl(p: &[f32], q: &[f32]) -> f64 {
    let (lp, lq) = (log_softmax(p), log_softmax(q));
    lp.iter().zip(&lq).map(|(a, b)| a.exp() * (a - b)).sum()
}

fn argmax(x: &[f32]) -> u32 {
    x.iter().enumerate().fold((0, f32::NEG_INFINITY), |a, (i, &v)| if v > a.1 { (i, v) } else { a }).0 as u32
}

/// per row of [rows][v]: (KL(want || got), argmax equal, KL(base || got) when `base` is given), rows over threads
fn rows(want: &[f32], got: &[f32], base: Option<&[f32]>, v: usize) -> Vec<(f64, bool, f64)> {
    let n = got.len() / v;
    let mut out = vec![(0f64, false, 0f64); n];
    std::thread::scope(|s| {
        for (r, x) in out.iter_mut().enumerate() {
            s.spawn(move || {
                let (a, b) = (&want[r * v..(r + 1) * v], &got[r * v..(r + 1) * v]);
                *x = (kl(a, b), argmax(a) == argmax(b), base.map_or(0.0, |c| kl(&c[r * v..(r + 1) * v], b)));
            });
        }
    });
    out
}

/// cluster bootstrap of the mean of `d` (clusters `c`: blocks of 1,024 positions of one sequence; 4,000 resamples,
/// fixed seed), as gpu_qwen_prefill's: (mean, 95% low, high)
fn boot_ci(d: &[f64], c: &[u32]) -> (f64, f64, f64) {
    let nc = *c.iter().max().unwrap() as usize + 1;
    let (mut sum, mut cnt) = (vec![0f64; nc], vec![0f64; nc]);
    for (x, &k) in d.iter().zip(c) {
        sum[k as usize] += x;
        cnt[k as usize] += 1.0;
    }
    let mut s = 0x9E37_79B9_7F4A_7C15u64;
    let mut means: Vec<f64> = (0..4000)
        .map(|_| {
            let (mut a, mut b) = (0.0, 0.0);
            for _ in 0..nc {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                let k = (s % nc as u64) as usize;
                a += sum[k];
                b += cnt[k];
            }
            a / b
        })
        .collect();
    means.sort_by(f64::total_cmp);
    (d.iter().sum::<f64>() / d.len() as f64, means[100], means[3899])
}

fn read_f32(path: &str, n: usize) -> Vec<f32> {
    use std::io::Read;
    let mut v = vec![0f32; n];
    std::fs::File::open(path).unwrap().read_exact(unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, n * 4) }).unwrap();
    v
}

fn write_f64(path: &str, x: &[f64]) {
    std::fs::write(path, x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
}

/// a variant: name, dense_mma mode, mixers on tensor cores, few-row GEMVs on tensor cores, environment
fn variant(s: &str) -> (String, u8, bool, bool, Vec<(String, String)>) {
    let (name, envs) = s.split_once(':').unwrap_or((s, ""));
    let mut parts = name.split('+');
    let mma = match parts.next().unwrap() {
        "fp32" => 0,
        "mma" => 1,
        "mmh" => 2,
        x => panic!("variant {x}: fp32 / mma / mmh[+mix][+few][+tag][:K=V;..]"),
    };
    let flags: Vec<&str> = parts.collect();
    let envs = envs.split(';').filter_map(|kv| kv.split_once('=')).map(|(k, v)| (k.to_string(), v.to_string())).collect();
    (name.to_string(), mma, flags.contains(&"mix"), flags.contains(&"few"), envs)
}

#[test]
#[ignore]
fn tf_gate() {
    let set = std::env::var("QWEN_TF_SET").unwrap_or_else(|_| format!("{W}/prefill/gate/set-g.txt"));
    let full = |p: &str| if p.starts_with('/') { p.to_string() } else { format!("{W}/{p}") };
    let mut seqs: Vec<Vec<String>> = std::fs::read_to_string(&set).unwrap().lines().map(|l| l.split_whitespace().map(full).collect::<Vec<_>>()).filter(|f| f.len() >= 2).collect();
    seqs.truncate(env("QWEN_TF_SEQS", usize::MAX));
    let vars: Vec<_> = std::env::var("QWEN_TF_VARIANTS").unwrap_or_else(|_| "fp32,mma,mmh".into()).split(',').filter(|s| !s.is_empty()).map(variant).collect();
    let tw: usize = env("QWEN_TF_T", 8);
    let out = std::env::var("QWEN_TF_OUT").unwrap_or_else(|_| std::env::temp_dir().join("qwen-tfgate").display().to_string());
    std::fs::create_dir_all(&out).unwrap();
    let gg = Gguf::open(Path::new(&qwen_paths::gguf(1))).unwrap();
    let need = seqs.iter().map(|f| ids(&f[0]).len()).max().unwrap();
    let opts = Opts {
        max_ctx: (need + 64).next_multiple_of(256),
        expert_gb: env("QWEN_TF_EXPERT_GB", 15.0),
        profile: Some(qwen_paths::profile().into()),
        cpu_threads: env("QW_CPU_THREADS", 14),
        load_threads: env("QW_LOAD_THREADS", 8),
        ..Default::default()
    };
    let mut m = QwenGpu::new(&gg, 0, &opts, false).unwrap();
    m.set_tier(None).unwrap();
    let v = m.c.vocab;
    eprintln!("tf gate: {} sequences of {set}, verify windows of {tw}, variants {}", seqs.len(), vars.iter().map(|x| x.0.as_str()).collect::<Vec<_>>().join(", "));
    // per variant: per position (KL vs oracle, argmax equal, KL vs the first variant)
    let mut res: Vec<Vec<(f64, bool, f64)>> = vec![vec![]; vars.len()];
    let mut cl: Vec<u32> = vec![];
    let t0 = std::time::Instant::now();
    for (si, f) in seqs.iter().enumerate() {
        let toks = ids(&f[0]);
        let p = toks.len().min(std::fs::metadata(&f[1]).unwrap().len() as usize / (v * 4));
        let ora = read_f32(&f[1], p * v);
        let c0 = cl.last().map_or(0, |&c| c + 1);
        cl.extend((0..p).map(|i| c0 + (i / 1024) as u32));
        let mut first: Vec<f32> = vec![];
        let mut means = vec![];
        for (vi, (_, mma, mix, few, envs)) in vars.iter().enumerate() {
            for (k, val) in envs {
                unsafe { std::env::set_var(k, val) };
            }
            m.set_dense_mma(*mma).unwrap();
            m.set_mix_mma(*mix).unwrap();
            m.set_few_mma(*few).unwrap();
            m.reset().unwrap();
            let n0 = res[vi].len();
            for r0 in (0..p).step_by(tw) {
                let n = tw.min(p - r0);
                m.verify(&toks[r0..r0 + n]).unwrap();
                m.g.sync().unwrap();
                let lg: Vec<f32> = m.g.download(m.logits_dev(), n * v).unwrap();
                m.commit(n).unwrap();
                let base = (vi > 0).then(|| &first[r0 * v..(r0 + n) * v]);
                res[vi].extend(rows(&ora[r0 * v..(r0 + n) * v], &lg[..n * v], base, v));
                if vi == 0 {
                    first.extend_from_slice(&lg[..n * v]);
                }
            }
            means.push(format!("{:.5}", res[vi][n0..].iter().map(|x| x.0).sum::<f64>() / p as f64));
            for (k, _) in envs {
                unsafe { std::env::remove_var(k) };
            }
        }
        eprintln!("  seq {si} ({p} positions, {}): KL mean {} ({:.0} s)", f[0].rsplit('/').next().unwrap(), means.join(" / "), t0.elapsed().as_secs_f64());
    }
    let mut ok = true;
    let k0: Vec<f64> = res[0].iter().map(|x| x.0).collect();
    for (vi, r) in res.iter().enumerate() {
        let k: Vec<f64> = r.iter().map(|x| x.0).collect();
        let (mean, lo, hi) = boot_ci(&k, &cl);
        let ag = r.iter().filter(|x| x.1).count() as f64 * 100.0 / r.len() as f64;
        eprintln!("  {}: {} positions, KL vs FP32 oracle {mean:.5} (95% {lo:.5} .. {hi:.5}), argmax agreement {ag:.2}%", vars[vi].0, k.len());
        write_f64(&format!("{out}/kl-{}.f64", vars[vi].0), &k);
        if vi > 0 {
            let d: Vec<f64> = k.iter().zip(&k0).map(|(a, b)| a - b).collect();
            let (dm, lo, hi) = boot_ci(&d, &cl);
            let c_ok = lo <= 0.0;
            let mv: Vec<f64> = r.iter().map(|x| x.2).collect();
            let mut s = mv.clone();
            s.sort_by(f64::total_cmp);
            eprintln!(
                "    - {}: {dm:+.5} (95% {lo:+.5} .. {hi:+.5}): {}; KL({} || {}) mean {:.6} median {:.6} p99 {:.5} max {:.4}",
                vars[0].0,
                if c_ok { "ok (not worse)" } else { "FAIL (statistically worse)" },
                vars[0].0,
                vars[vi].0,
                mv.iter().sum::<f64>() / mv.len() as f64,
                s[s.len() / 2],
                s[s.len() * 99 / 100],
                s[s.len() - 1]
            );
            ok &= c_ok;
        }
    }
    std::fs::write(format!("{out}/cluster.u32"), cl.iter().flat_map(|c| c.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
    assert!(ok, "a variant is statistically worse than {}", vars[0].0);
}
