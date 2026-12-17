//! T16 on real dsx-t16 expert matrices (lxe/DeepSeek-V4.1-Flash-1017-dsx-t16, range-fetched; not in the
//! repo): LUMA_T16_DATA=DIR of l{L}.{role}.e{E}.t{TY}.k{K}.n{N}.bin, each one matrix `trellis | suh | svh`. Skipped
//! without it.
//! - Reference: our t16::decode_inner / dequant_effective / forward against upstream dsx's own results on the same bytes
//!   (LUMA_T16_EXPECT=FILE: lines `NAME key=hash ...` from t16check, dsx's core + CPU kernel, and t16_ref.py, dsx's
//!   numpy reader): every hash present must match (sha256 prefixes of the f32 outputs, so bit for bit).
//! - CPU kernel (t16k): the SIMD gemv equals the scalar decode bit for bit, and with the output Hadamard and svh it is
//!   within the int8-activation error of the f32 reference forward.
//! - CpuMoe::forward over each layer's experts (gate, up, down of the same expert id) against the f32 reference expert,
//!   1 and 3 tokens (pool on LUMA_TEST_CPUS, default 0-5).
use luma::cpu::moe::{CpuMoe, ExpertW, swiglu};
use luma::cpu::pool::Pool;
use luma::cpu::t16k::{Act, gemv, gemv_scalar, isa, post_block, prep, scales};
use luma::gguf::GType;
use luma::t16;
use sha2::Digest;
use std::collections::HashMap;

/// the same deterministic input as t16check
fn xvec(k: usize) -> Vec<f32> {
    let mut s = 0x9e37_79b9_7f4a_7c15u64;
    (0..k)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 33) % 2001) as f32 / 1000.0 - 1.0
        })
        .collect()
}

fn h(v: &[f32]) -> String {
    let b: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
    sha2::Sha256::digest(&b).iter().take(8).map(|x| format!("{x:02x}")).collect()
}

fn rel_rms(got: &[f32], want: &[f32]) -> f64 {
    let e: f64 = got.iter().zip(want).map(|(a, b)| ((a - b) as f64).powi(2)).sum();
    let w: f64 = want.iter().map(|b| (*b as f64).powi(2)).sum();
    (e / w).sqrt()
}

struct Mat {
    name: String,
    layer: usize,
    role: String,
    expert: usize,
    ty: GType,
    k: usize,
    n: usize,
    bytes: Vec<u8>,
}

fn load(dir: &str) -> Vec<Mat> {
    let mut v: Vec<Mat> = std::fs::read_dir(dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .map(|e| e.file_name().into_string().unwrap())
        .filter(|n| n.ends_with(".bin"))
        .map(|name| {
            let f: Vec<&str> = name.trim_end_matches(".bin").split('.').collect();
            let ty = GType::from_id(f[3][1..].parse().unwrap()).unwrap();
            let (k, n) = (f[4][1..].parse().unwrap(), f[5][1..].parse().unwrap());
            let bytes = std::fs::read(format!("{dir}/{name}")).unwrap();
            assert_eq!(bytes.len(), t16::matrix_bytes(ty, k, n), "{name}");
            Mat { layer: f[0][1..].parse().unwrap(), role: f[1].to_string(), expert: f[2][1..].parse().unwrap(), name, ty, k, n, bytes }
        })
        .collect();
    v.sort_by(|a, b| a.name.cmp(&b.name));
    v
}

#[test]
fn t16_real_blocks() {
    let Ok(dir) = std::env::var("LUMA_T16_DATA") else {
        eprintln!("LUMA_T16_DATA not set: skipped");
        return;
    };
    let mats = load(&dir);
    assert!(!mats.is_empty(), "no .bin matrices in {dir}");
    // expected hashes: NAME -> key -> [hash, source]
    let mut expect: HashMap<String, HashMap<String, Vec<(String, String)>>> = HashMap::new();
    if let Ok(p) = std::env::var("LUMA_T16_EXPECT") {
        for line in std::fs::read_to_string(&p).unwrap().lines().filter(|l| !l.starts_with('#')) {
            let mut it = line.split_whitespace();
            let (Some(name), Some(src)) = (it.next(), it.next()) else { continue };
            for kv in it {
                let (k, v) = kv.split_once('=').unwrap();
                expect.entry(name.to_string()).or_default().entry(k.to_string()).or_default().push((v.to_string(), src.to_string()));
            }
        }
    }
    println!("T16 CPU kernel: {:?}", isa());
    let mut checked = 0;
    for m in &mats {
        let (k, n) = (m.k, m.n);
        let k2 = t16::k2(m.ty).unwrap();
        let (tr, _, _) = t16::parts(&m.bytes, m.ty, k, n);
        let x = xvec(k);
        let fwd = t16::forward(&m.bytes, m.ty, k, n, &x);
        let (suh, svh) = scales(&m.bytes, k2, k, n);
        let mut a = Act::default();
        prep(&x, suh, k, &mut a);
        let (mut yk, mut ys) = (vec![0f32; n], vec![0f32; n]);
        gemv(&m.bytes, k2, k, n, &a, 0, n / 16, &mut yk);
        gemv_scalar(&m.bytes, k2, k, n, &a, 0, n / 16, &mut ys);
        assert!(yk.iter().zip(&ys).all(|(a, b)| a.to_bits() == b.to_bits()), "{}: SIMD gemv vs scalar", m.name);
        for o in (0..n).step_by(128) {
            post_block(&mut yk[o..], svh, o);
        }
        let err = rel_rms(&yk, &fwd);
        let mut ours = HashMap::new();
        ours.insert("inner", h(&t16::decode_inner(tr, m.ty, k, n)));
        ours.insert("eff", h(&t16::dequant_effective(&m.bytes, m.ty, k, n)));
        ours.insert("fwd", h(&fwd));
        ours.insert("kern", h(&yk));
        let mut line = format!("{} kernel vs f32 forward rel rms {err:.3e};", m.name);
        if let Some(e) = expect.get(&m.name) {
            for (key, list) in e {
                for (want, src) in list {
                    match ours.get(key.as_str()) {
                        Some(got) => {
                            assert_eq!(got, want, "{}: {key} differs from {src}", m.name);
                            line += &format!(" {key}={got} == {src};");
                            checked += 1;
                        }
                        // keys we do not compute (t16check's `kscal`: dsx's unfused scalar epilogue) are skipped
                        None => {}
                    }
                }
            }
        }
        println!("{line}");
        assert!(err < 0.03, "{}: CPU kernel vs f32 reference {err}", m.name);
    }
    println!("{checked} hashes equal to upstream's");

    // whole experts on the pool
    let cpus: Vec<usize> = std::env::var("LUMA_TEST_CPUS").ok().map(|v| v.split(',').filter_map(|c| c.trim().parse().ok()).collect()).unwrap_or((0..6).collect());
    let mut moe = CpuMoe::new(Pool::new(&cpus, std::time::Duration::from_millis(1)));
    let mut layers: Vec<usize> = mats.iter().map(|m| m.layer).collect();
    layers.dedup();
    for l in layers {
        let mut ids: Vec<usize> = mats.iter().filter(|m| m.layer == l).map(|m| m.expert).collect();
        ids.sort();
        ids.dedup();
        let get = |e: usize, r: &str| mats.iter().find(|m| m.layer == l && m.expert == e && m.role == r).unwrap();
        let ex: Vec<ExpertW> = ids
            .iter()
            .map(|&e| {
                let (g, u, d) = (get(e, "gate"), get(e, "up"), get(e, "down"));
                ExpertW { gu: g.ty, gate: &g.bytes, up: &u.bytes, dn: d.ty, down: &d.bytes, tails: luma::cpu::moe::NO_TAILS }
            })
            .collect();
        let (dim, inter) = (get(ids[0], "gate").k, get(ids[0], "gate").n);
        assert_eq!(ex[0].inter(dim), inter);
        for t in [1usize, 3] {
            // inputs of the size a layer sees (rmsnorm'd hidden state ~ unit rms)
            let x: Vec<f32> = (0..t).flat_map(|j| xvec(dim + j).into_iter().skip(j).map(|v| v * 1.7)).collect();
            let w: Vec<f32> = (0..ex.len() * t).map(|i| 0.1 + 0.05 * (i % 4) as f32).collect();
            let mut want = vec![0f32; t * dim];
            for (e, &id) in ids.iter().enumerate() {
                let (g, u, d) = (get(id, "gate"), get(id, "up"), get(id, "down"));
                for j in 0..t {
                    let xr = &x[j * dim..(j + 1) * dim];
                    let (gv, uv) = (t16::forward(&g.bytes, g.ty, dim, inter, xr), t16::forward(&u.bytes, u.ty, dim, inter, xr));
                    let hv: Vec<f32> = gv.iter().zip(&uv).map(|(&a, &b)| swiglu(a, b, w[e * t + j])).collect();
                    for (o, v) in want[j * dim..].iter_mut().zip(&t16::forward(&d.bytes, d.ty, inter, dim, &hv)) {
                        *o += v;
                    }
                }
            }
            let mut got = vec![0f32; t * dim];
            moe.forward(&ex, dim, &x, t, &w, &mut got);
            let err = rel_rms(&got, &want);
            println!("layer {l}: {} experts ({:?} / {:?}), T {t}: CpuMoe vs f32 reference rel rms {err:.3e}", ex.len(), ex[0].gu, ex[0].dn);
            assert!(err < 0.05, "layer {l} T {t}: {err}");
        }
    }
}
