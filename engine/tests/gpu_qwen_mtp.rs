#![cfg(feature = "cuda")]
//! qwen4exp MTP draft layer (qwen_mtp.rs) on the model's files (cargo test --release --features cuda --test gpu_qwen_mtp
//! -- --ignored --nocapture --test-threads 1):
//! - `mtp_vs_cpu_reference`: GPU logits vs an f32 CPU transcription of the same layer on the same weights, on the
//!   oracle's real final residuals (prefill, catch-up of 1 and 3 rows, chained drafts);
//! - `mtp_acceptance`: the decode-loop calling pattern over the oracle prompt; draft 0 vs the main model's argmax
//!   (Strata teacher-forced logits), chain acceptance, per-draft wall time;
//! - `mtp_latency`: per-draft time at a filled 32k window.
//! Paths: QWEN_MTP_RT (Strata's mtp/rt), QWEN_GGUF (the shard with token_embd / output.weight), QWEN_MTP_VOCAB,
//! QWEN_MTP_DATA (final_R.f32 [208][4][2560], tokens.i32, main_argmax.i32 for tf positions 3..207); by default under
//! QWEN_DATA, QWEN_SHARED and QWEN_FIXTURES (tests/qwen_paths/mod.rs).
use luma::formats::dequant_row;
use luma::gguf::{GType, Gguf};
use luma::gpu::Gpu;
use luma::model::Mat;
use luma::qwen_mtp::*;
use rayon::prelude::*;
use std::path::PathBuf;
use std::time::Instant;

mod qwen_paths;
use qwen_paths::{DATA as M, FIXTURES as W};

/// `k`'s path, else the default (formatted only then: its own variable may be unset)
fn env_path(k: &str, d: impl FnOnce() -> String) -> PathBuf {
    PathBuf::from(std::env::var(k).unwrap_or_else(|_| d()))
}
fn rt() -> PathBuf {
    env_path("QWEN_MTP_RT", || format!("{M}/mtp/rt"))
}
fn gguf() -> Gguf {
    // shard 2 alone holds token_embd / output.weight (opening it by its own name reads only that shard)
    Gguf::open(&env_path("QWEN_GGUF", || qwen_paths::gguf(2))).unwrap()
}
fn vocab() -> DraftVocab {
    DraftVocab::load(&env_path("QWEN_MTP_VOCAB", qwen_paths::draft_vocab)).unwrap()
}
fn data(name: &str) -> Vec<u8> {
    std::fs::read(env_path("QWEN_MTP_DATA", || format!("{W}/mtp/data")).join(name)).unwrap()
}
fn f32s(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}
fn i32s(b: &[u8]) -> Vec<i32> {
    b.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect()
}

// ---------------------------------------------------------------- CPU reference (f32, the same quantized weights)

fn f16(b: &[u8], i: usize) -> f32 {
    half::f16::from_le_bytes([b[i], b[i + 1]]).to_f32()
}
fn q8_f32(raw: &[u8]) -> Vec<f32> {
    let mut o = vec![0f32; raw.len() / 34 * 32];
    dequant_row(GType::Q8_0, raw, &mut o);
    o
}
fn bf16_f32(raw: &[u8]) -> Vec<f32> {
    raw.chunks_exact(2).map(|c| half::bf16::from_le_bytes([c[0], c[1]]).to_f32()).collect()
}
fn mv(w: &[f32], x: &[f32]) -> Vec<f32> {
    let k = x.len();
    w.par_chunks(k).map(|r| r.iter().zip(x).map(|(a, b)| a * b).sum()).collect()
}
fn rms(x: &[f32], w: &[f32]) -> Vec<f32> {
    let s = (x.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>() / x.len() as f64) as f32;
    let r = 1.0 / (s + 1e-6).sqrt();
    x.iter().zip(w).map(|(v, g)| v * r * g).collect()
}
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}
fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}
fn rope(x: &mut [f32], pos: usize) {
    for i in 0..32 {
        let ang = pos as f32 * 1e7f32.powf(-(i as f32) / 32.0);
        let (s, c) = ang.sin_cos();
        let (a, b) = (x[i], x[i + 32]);
        x[i] = a * c - b * s;
        x[i + 32] = a * s + b * c;
    }
}

struct Hc {
    norm: Vec<f32>,
    down: Vec<f32>,
    up: Vec<f32>,
    inj: Option<Vec<f32>>,
}

struct Ref {
    fc_emb: Vec<f32>,
    fc_hid: Vec<f32>,
    kw: Vec<f32>,
    vw: Vec<f32>,
    qw: Vec<f32>,
    ow: Vec<f32>,
    sgate: Vec<f32>,
    sup: Vec<f32>,
    sdown: Vec<f32>,
    router: Vec<f32>,
    shg: Vec<f32>,
    hca: Hc,
    hcm: Hc,
    hch: Hc,
    pre_emb: Vec<f32>,
    pre_hid: Vec<f32>,
    qn: Vec<f32>,
    kn: Vec<f32>,
    experts: Vec<u8>,
    head: Vec<f32>,
    embd: Mat,
    /// own K/V per cell (normed + roped k, v), f32
    kv: std::collections::HashMap<usize, (Vec<f32>, Vec<f32>)>,
    window: usize,
}

impl Ref {
    fn load(g: &Gguf, vocab: &[u32], window: usize) -> Ref {
        let txt = std::fs::read_to_string(rt().join("dense.txt")).unwrap();
        let bin = std::fs::read(rt().join("dense.bin")).unwrap();
        let get = |name: &str| -> Vec<f32> {
            let l = txt.lines().find(|l| l.split_whitespace().next() == Some(name)).unwrap_or_else(|| panic!("{name}"));
            let f: Vec<&str> = l.split_whitespace().collect();
            let (off, bytes) = (f[4].parse::<usize>().unwrap(), f[5].parse::<usize>().unwrap());
            let raw = &bin[off..off + bytes];
            match f[1] {
                "q8_0" => q8_f32(raw),
                "bf16" => bf16_f32(raw),
                _ => f32s(raw),
            }
        };
        let hc = |p: &str, inj: bool| Hc {
            norm: get(&format!("{p}.hc_norm.weight")),
            down: get(&format!("{p}.input_mix_weight_down.weight")),
            up: get(&format!("{p}.input_mix_weight_up.weight")),
            inj: inj.then(|| get(&format!("{p}.block_inject_weight.weight"))),
        };
        let out = Mat::from_gguf(g, g.get("output.weight").unwrap());
        let mut head = vec![0f32; vocab.len() * N];
        head.par_chunks_mut(N).zip(vocab.par_iter()).for_each(|(o, &id)| dequant_row(GType::Q6K, out.row(id as usize), o));
        Ref {
            fc_emb: get("fc_embedding.weight"),
            fc_hid: get("fc_hidden.weight"),
            kw: get("self_attn.k_proj.weight"),
            vw: get("self_attn.v_proj.weight"),
            qw: get("self_attn.q_proj.weight"),
            ow: get("self_attn.o_proj.weight"),
            sgate: get("mlp.shared_expert.gate_proj.weight"),
            sup: get("mlp.shared_expert.up_proj.weight"),
            sdown: get("mlp.shared_expert.down_proj.weight"),
            router: get("mlp.gate.weight"),
            shg: get("mlp.shared_expert_gate.weight"),
            hca: hc("attn_hyper_connection", true),
            hcm: hc("mlp_hyper_connection", true),
            hch: hc("hyper_connection_mixer", false),
            pre_emb: get("pre_fc_norm_embedding.weight"),
            pre_hid: get("pre_fc_norm_hidden.weight"),
            qn: get("self_attn.q_norm.weight"),
            kn: get("self_attn.k_norm.weight"),
            experts: std::fs::read(rt().join("experts.bin")).unwrap(),
            head,
            embd: Mat::from_gguf(g, g.get("token_embd.weight").unwrap()),
            kv: Default::default(),
            window,
        }
    }

    /// (mixed, inject); R updated in place when `apply`
    fn hc_read(hc: &Hc, r: &mut [f32], apply: Option<(&[f32], &[f32])>) -> (Vec<f32>, Vec<f32>) {
        if let Some((bo, inj)) = apply {
            for c in 0..4 {
                let w = 2.0 * sigmoid(inj[c] / 4.0);
                for d in 0..N {
                    r[c * N + d] += bo[d] * w;
                }
            }
        }
        let xn: Vec<f32> = (0..4).flat_map(|c| rms(&r[c * N..(c + 1) * N], &hc.norm[c * N..(c + 1) * N])).collect();
        let lo: Vec<f32> = mv(&hc.down, &xn).into_iter().map(|v| silu(v / 4.0)).collect();
        let gate = mv(&hc.up, &lo);
        let mixed = (0..N).map(|d| (0..4).map(|c| xn[c * N + d] * sigmoid(gate[c * N + d])).sum::<f32>() / 4.0).collect();
        let inj = hc.inj.as_ref().map_or(vec![], |w| mv(w, &xn));
        (mixed, inj)
    }

    fn emb(&self, tok: u32) -> Vec<f32> {
        let mut o = vec![0f32; N];
        dequant_row(GType::Q6K, self.embd.row(tok as usize), &mut o);
        o
    }

    /// front: (R, mixed, inject); stores K/V at `cell`
    fn front(&mut self, rin: &[f32], tok: u32, cell: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let e = mv(&self.fc_emb, &rms(&self.emb(tok), &self.pre_emb));
        let hn = rms(rin, &self.pre_hid);
        let mut r: Vec<f32> = (0..4).flat_map(|c| mv(&self.fc_hid, &hn[c * N..(c + 1) * N])).collect();
        for c in 0..4 {
            for d in 0..N {
                r[c * N + d] += e[d];
            }
        }
        let (mixed, inj) = Self::hc_read(&self.hca, &mut r, None);
        let k = mv(&self.kw, &mixed);
        let v = mv(&self.vw, &mixed);
        let mut kk = vec![0f32; 512];
        for h in 0..2 {
            let mut x = rms(&k[h * 256..(h + 1) * 256], &self.kn);
            rope(&mut x, cell);
            kk[h * 256..(h + 1) * 256].copy_from_slice(&x);
        }
        self.kv.insert(cell, (kk, v));
        (r, mixed, inj)
    }

    fn q2_row(&self, e: usize, codes_off: usize, sc_off: usize, row: usize, nblk: usize, out: &mut [f32]) {
        let b = &self.experts[e * 1_382_400..];
        for blk in 0..nblk {
            let d = f16(b, sc_off + (row * nblk + blk) * 2);
            for j in 0..64 {
                let byte = b[codes_off + (row * nblk + blk) * 16 + j / 4];
                out[blk * 64 + j] = (((byte >> (2 * (j % 4))) & 3) as f32 - 1.0) * d;
            }
        }
    }

    /// the rest on (R, mixed, inject) at `cell`: logits over the draft vocabulary; R becomes the post-MoE residual
    fn rest(&self, r: &mut [f32], mixed: &[f32], inj: &[f32], cell: usize) -> Vec<f32> {
        let qf = mv(&self.qw, mixed);
        let lo_c = cell.saturating_sub(self.window - 1);
        let mut attn = vec![0f32; 6144];
        for h in 0..24 {
            let mut q = rms(&qf[h * 512..h * 512 + 256], &self.qn);
            rope(&mut q, cell);
            let kvh = h / 12;
            let cells: Vec<usize> = (lo_c..=cell).collect();
            let s: Vec<f32> = cells.iter().map(|c| self.kv[c].0[kvh * 256..(kvh + 1) * 256].iter().zip(&q).map(|(a, b)| a * b).sum::<f32>() / 16.0).collect();
            let m = s.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let p: Vec<f32> = s.iter().map(|v| (v - m).exp()).collect();
            let l: f32 = p.iter().sum();
            for d in 0..256 {
                let o: f32 = cells.iter().zip(&p).map(|(c, p)| p * self.kv[c].1[kvh * 256 + d]).sum::<f32>() / l;
                attn[h * 256 + d] = o * sigmoid(qf[h * 512 + 256 + d]);
            }
        }
        let bo = mv(&self.ow, &attn);
        let (m2, inj2) = Self::hc_read(&self.hcm, r, Some((&bo, inj)));
        // MoE
        let lg = mv(&self.router, &m2);
        let mx = lg.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let p: Vec<f32> = lg.iter().map(|v| (v - mx).exp()).collect();
        let ps: f32 = p.iter().sum();
        let mut order: Vec<usize> = (0..512).collect();
        order.sort_by(|&a, &b| lg[b].partial_cmp(&lg[a]).unwrap().then(a.cmp(&b)));
        let sel = &order[..10];
        let wsum: f32 = sel.iter().map(|&e| p[e] / ps).sum::<f32>().max(6.103515625e-5);
        let mut y = vec![0f32; N];
        for &e in sel {
            let w = p[e] / ps / wsum;
            let mut h = vec![0f32; 640];
            let (mut gr, mut ur) = (vec![0f32; N], vec![0f32; N]);
            for r_ in 0..640 {
                self.q2_row(e, 0, 1_228_800, 2 * r_, 40, &mut gr);
                self.q2_row(e, 0, 1_228_800, 2 * r_ + 1, 40, &mut ur);
                let g: f32 = gr.iter().zip(&m2).map(|(a, b)| a * b).sum();
                let u: f32 = ur.iter().zip(&m2).map(|(a, b)| a * b).sum();
                h[r_] = silu(g) * u;
            }
            let mut dr = vec![0f32; 640];
            for (d, yd) in y.iter_mut().enumerate() {
                self.q2_row(e, 819_200, 1_331_200, d, 10, &mut dr);
                *yd += w * dr.iter().zip(&h).map(|(a, b)| a * b).sum::<f32>();
            }
        }
        let g = mv(&self.sgate, &m2);
        let u = mv(&self.sup, &m2);
        let hs: Vec<f32> = g.iter().zip(&u).map(|(a, b)| silu(*a) * b).collect();
        let sd = mv(&self.sdown, &hs);
        let sg = sigmoid(self.shg.iter().zip(&m2).map(|(a, b)| a * b).sum());
        for d in 0..N {
            y[d] += sg * sd[d];
        }
        let (sample, _) = Self::hc_read(&self.hch, r, Some((&y, &inj2)));
        mv(&self.head, &sample)
    }
}

fn pick(l: &[f32]) -> (usize, f32) {
    let mut bi = 0;
    for i in 1..l.len() {
        if l[i] > l[bi] {
            bi = i;
        }
    }
    let s: f32 = l.iter().map(|v| (v - l[bi]).exp()).sum();
    (bi, 1.0 / s)
}

fn compare(what: &str, gpu: &[f32], cpu: &[f32], vocab: &[u32], d: Draft) -> f32 {
    let amax = cpu.iter().map(|v| v.abs()).fold(0f32, f32::max);
    let err = gpu.iter().zip(cpu).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    let (ci, cp) = pick(cpu);
    let (gi, _) = pick(gpu);
    eprintln!("{what}: max |logit diff| {err:.4} (max |logit| {amax:.2}); cpu pick {} p {cp:.4}, gpu pick {} p {:.4}", vocab[ci], d.token, d.prob);
    assert_eq!(vocab[gi], d.token, "{what}: the GPU's pick is not its logits' argmax");
    if ci != gi {
        let mut s = cpu.to_vec();
        s.sort_by(|a, b| b.partial_cmp(a).unwrap());
        assert!(s[0] - s[1] < 2.0 * err, "{what}: picks differ beyond the logit error ({} vs {})", vocab[ci], vocab[gi]);
    }
    assert!(err < 0.02 * amax.max(1.0), "{what}: logits differ by {err}");
    err
}

#[test]
#[ignore]
fn mtp_vs_cpu_reference() {
    let g = Gpu::new(0).unwrap();
    let gg = gguf();
    let t0 = Instant::now();
    let mut m = QwenMtp::load(&g, &rt(), &gg, vocab(), DEFAULT_WINDOW).unwrap();
    eprintln!("load {:.1} s, {:.2} GB VRAM, draft vocabulary {}", t0.elapsed().as_secs_f64(), m.vram_bytes() as f64 / 1e9, m.vocab().len());
    let mut r = Ref::load(&gg, m.vocab(), DEFAULT_WINDOW);
    let fr = f32s(&data("final_R.f32"));
    let tok: Vec<u32> = i32s(&data("tokens.i32")).into_iter().map(|v| v as u32).collect();
    let rows = g.upload(&fr).unwrap();
    let row = |c: usize| rows.ptr + (c * HCD * 4) as u64;
    let rin = |c: usize| &fr[c * HCD..(c + 1) * HCD];

    // prefill cells 0..20, a 1-row round at 20 with 3 chained drafts
    m.prefill(&g, row(0), &tok[1..21], 0).unwrap();
    for c in 0..20 {
        r.front(rin(c), tok[c + 1], c);
    }
    let mut d = m.begin(&g, row(20), &tok[21..22], 20).unwrap();
    let (mut rr, mixed, inj) = r.front(rin(20), tok[21], 20);
    let l = r.rest(&mut rr, &mixed, &inj, 20);
    compare("cell 20 draft 0", &m.probe(&g, Probe::Logits).unwrap(), &l, m.vocab(), d);
    let res = m.probe(&g, Probe::Residual).unwrap();
    let rerr = res.iter().zip(&rr).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    eprintln!("  post-MoE residual max |diff| {rerr:.5}");
    for j in 1..4 {
        let prev = d.token;
        d = m.next(&g).unwrap();
        let (mut r2, mixed, inj) = r.front(&rr.clone(), prev, 20 + j);
        let l = r.rest(&mut r2, &mixed, &inj, 20 + j);
        compare(&format!("cell {} draft {j}", 20 + j), &m.probe(&g, Probe::Logits).unwrap(), &l, m.vocab(), d);
        rr = r2;
    }
    // a 3-row catch-up at cells 21..23 (overwriting the chained cells, as after a round with 2 accepted), then a draft
    let d = m.begin(&g, row(21), &tok[22..25], 21).unwrap();
    r.front(rin(21), tok[22], 21);
    r.front(rin(22), tok[23], 22);
    let (mut rr, mixed, inj) = r.front(rin(23), tok[24], 23);
    let l = r.rest(&mut rr, &mixed, &inj, 23);
    compare("3-row catch-up, cell 23 draft 0", &m.probe(&g, Probe::Logits).unwrap(), &l, m.vocab(), d);
}

/// Long attention spans: many partial blocks, chunk sizes past the minimum, and a wrapped K/V ring (window 512)
#[test]
#[ignore]
fn mtp_long_vs_cpu() {
    let g = Gpu::new(0).unwrap();
    let gg = gguf();
    let fr = f32s(&data("final_R.f32"));
    let tok: Vec<u32> = i32s(&data("tokens.i32")).into_iter().map(|v| v as u32).collect();
    let n = fr.len() / HCD;
    let rows = g.upload(&fr).unwrap();
    // cell c: residual row c % n, token tok[c % n + 1]
    let rin = |c: usize| &fr[c % n * HCD..(c % n + 1) * HCD];
    for (window, cell) in [(512usize, 1500usize), (DEFAULT_WINDOW, 5000)] {
        let mut m = QwenMtp::load(&g, &rt(), &gg, vocab(), window).unwrap();
        let mut r = Ref::load(&gg, m.vocab(), window);
        let mut c = 0;
        while c < cell {
            let k = (n - c % n).min(cell - c);
            m.prefill(&g, rows.ptr + ((c % n) * HCD * 4) as u64, &tok[c % n + 1..c % n + 1 + k], c).unwrap();
            c += k;
        }
        let t = Instant::now();
        for c in cell.saturating_sub(window - 1)..cell {
            r.front(rin(c), tok[c % n + 1], c);
        }
        eprintln!("window {window}: CPU K/V for {} cells in {:.1} s", cell.min(window - 1), t.elapsed().as_secs_f64());
        let mut d = m.begin(&g, rows.ptr + ((cell % n) * HCD * 4) as u64, &tok[cell % n + 1..cell % n + 2], cell).unwrap();
        let (mut rr, mixed, inj) = r.front(rin(cell), tok[cell % n + 1], cell);
        let l = r.rest(&mut rr, &mixed, &inj, cell);
        compare(&format!("window {window}, cell {cell} draft 0"), &m.probe(&g, Probe::Logits).unwrap(), &l, m.vocab(), d);
        for j in 1..3 {
            let prev = d.token;
            d = m.next(&g).unwrap();
            let (mut r2, mixed, inj) = r.front(&rr.clone(), prev, cell + j);
            let l = r.rest(&mut r2, &mixed, &inj, cell + j);
            compare(&format!("window {window}, cell {} draft {j}", cell + j), &m.probe(&g, Probe::Logits).unwrap(), &l, m.vocab(), d);
            rr = r2;
        }
    }
}

#[test]
#[ignore]
fn mtp_acceptance() {
    let g = Gpu::new(0).unwrap();
    let gg = gguf();
    let mut m = QwenMtp::load(&g, &rt(), &gg, vocab(), DEFAULT_WINDOW).unwrap();
    let fr = f32s(&data("final_R.f32"));
    let tok: Vec<u32> = i32s(&data("tokens.i32")).into_iter().map(|v| v as u32).collect();
    let am: Vec<u32> = i32s(&data("main_argmax.i32")).into_iter().map(|v| v as u32).collect(); // positions 3..207
    let rows = g.upload(&fr).unwrap();
    let n = fr.len() / HCD; // 208 positions
    // main argmax at position p (predicts p + 1), when known
    let main = |p: usize| (3..=207).contains(&p).then(|| am[p - 3]);
    let in_vocab: std::collections::HashSet<u32> = m.vocab().iter().copied().collect();
    let (mut n0, mut hit0, mut hit0_tok) = (0usize, 0usize, 0usize);
    let mut step_n = [0usize; 7];
    let mut step_hit = [0usize; 7];
    let mut accepted_len = 0usize;
    let mut rounds = 0usize;
    let mut oov = 0usize;
    let (mut t_begin, mut t_next, mut n_next) = (0f64, 0f64, 0usize);
    let mut draft0 = Vec::with_capacity(n - 1);
    // the decode loop's pattern with one accepted token per round: cell c from final_R[c] and token c + 1
    for c in 0..n - 1 {
        let t = Instant::now();
        let d0 = m.begin(&g, rows.ptr + (c * HCD * 4) as u64, &tok[c + 1..c + 2], c).unwrap();
        t_begin += t.elapsed().as_secs_f64();
        let mut ds = vec![d0];
        for _ in 1..7 {
            let t = Instant::now();
            ds.push(m.next(&g).unwrap());
            t_next += t.elapsed().as_secs_f64();
            n_next += 1;
        }
        draft0.push(ds[0].token as i32);
        // draft j predicts the token at c + 2 + j; the main model's greedy pick there is main(c + 1 + j), valid ground
        // truth while the teacher-forced prompt agrees with the main model's own picks before it
        let Some(a0) = main(c + 1) else { continue };
        n0 += 1;
        hit0 += (ds[0].token == a0) as usize;
        hit0_tok += (ds[0].token == tok[c + 2]) as usize;
        oov += !in_vocab.contains(&a0) as usize;
        rounds += 1;
        let mut len = 0;
        for (j, d) in ds.iter().enumerate() {
            let Some(aj) = main(c + 1 + j) else { break };
            if j > 0 && main(c + j) != Some(tok[c + 1 + j]) {
                break; // the prompt left the model's greedy path: no ground truth for the chain past here
            }
            step_n[j] += 1;
            if d.token != aj {
                break;
            }
            step_hit[j] += 1;
            len += 1;
        }
        accepted_len += len;
    }
    if let Ok(p) = std::env::var("QWEN_MTP_DUMP") {
        // draft 0 per cell 0..n-2 (raw int32), for bf16_ref.py
        std::fs::write(p, draft0.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
    }
    eprintln!(
        "draft 0 == main argmax: {hit0}/{n0} = {:.3} (main argmax outside the draft vocabulary: {oov}); == next prompt token {:.3}",
        hit0 as f64 / n0 as f64,
        hit0_tok as f64 / n0 as f64
    );
    for j in 0..7 {
        if step_n[j] > 0 {
            eprintln!("  step {j}: accepted {}/{} = {:.3} given the prefix held", step_hit[j], step_n[j], step_hit[j] as f64 / step_n[j] as f64);
        }
    }
    eprintln!("mean accepted drafts per round (7 drafted, greedy chain) {:.2}", accepted_len as f64 / rounds as f64);
    eprintln!("wall: begin (catch-up + draft 0) {:.1} us, chained draft {:.1} us", t_begin / (n - 1) as f64 * 1e6, t_next / n_next as f64 * 1e6);
    assert!(hit0 as f64 / n0 as f64 > 0.6, "draft 0 agrees with the main model on only {hit0}/{n0}");
}

#[test]
#[ignore]
fn mtp_latency() {
    let g = Gpu::new(0).unwrap();
    let gg = gguf();
    let mut m = QwenMtp::load(&g, &rt(), &gg, vocab(), DEFAULT_WINDOW).unwrap();
    let fr = f32s(&data("final_R.f32"));
    let tok: Vec<u32> = i32s(&data("tokens.i32")).into_iter().map(|v| v as u32).collect();
    let n = fr.len() / HCD;
    let rows = g.upload(&fr).unwrap();
    // a long context: the 208 real rows repeated (prefill in 207-row pieces), K/V for cells 0..ctx-1
    let ctxs: Vec<usize> = std::env::var("QWEN_MTP_CTX").map_or(vec![256, 4096, 32768, 120_000], |v| v.split(',').map(|s| s.parse().unwrap()).collect());
    for ctx in ctxs {
        g.sync().unwrap();
        let t = Instant::now();
        let mut c = 0;
        while c < ctx - 1 {
            let k = (n - 1).min(ctx - 1 - c);
            m.prefill(&g, rows.ptr, &tok[1..1 + k], c).unwrap();
            c += k;
        }
        g.sync().unwrap();
        let pf = t.elapsed().as_secs_f64();
        let last = rows.ptr + ((n - 1) * HCD * 4) as u64;
        let (mut tb, mut tn, iters) = (0f64, 0f64, 50);
        for _ in 0..iters {
            let t = Instant::now();
            m.begin(&g, last, &tok[n..n + 1], ctx - 1).unwrap();
            tb += t.elapsed().as_secs_f64();
            let t = Instant::now();
            for _ in 0..6 {
                m.next(&g).unwrap();
            }
            tn += t.elapsed().as_secs_f64();
        }
        eprintln!(
            "context {ctx}: prefill K/V {:.1} us/token; begin {:.1} us, chained draft {:.1} us (7-draft round {:.2} ms)",
            pf / (ctx - 1) as f64 * 1e6,
            tb / iters as f64 * 1e6,
            tn / (iters * 6) as f64 * 1e6,
            (tb + tn) / iters as f64 * 1e3
        );
    }
}

/// qm_q8_T (the drafter's Q8_0 GEMVs) at the drafter's shapes: time and bandwidth per T
#[test]
#[ignore]
fn mtp_q8_bench() {
    use luma::gpu::Arg;
    let g = Gpu::new(0).unwrap();
    let x = g.upload(&vec![0.5f32; 8 * 6144]).unwrap();
    let y = g.alloc(8 * 12288 * 4).unwrap();
    for (rows, k) in [(2560usize, 2560usize), (12288, 2560), (2560, 6144), (1024, 2560)] {
        let qs = g.upload(&vec![1i8; rows * k]).unwrap();
        let d = g.upload(&vec![0x2000u16; rows * k / 32]).unwrap();
        for t in [1usize, 2, 4, 8] {
            let kern = g.kernel(&format!("qm_q8_{t}")).unwrap();
            let a = [Arg::P(qs.ptr), Arg::P(d.ptr), Arg::P(x.ptr), Arg::P(y.ptr), Arg::I(rows as i32), Arg::I(k as i32), Arg::I(k as i32)];
            g.launch(kern, ((rows as u32).div_ceil(4), 1, 1), 128, 0, &a).unwrap();
            g.sync().unwrap();
            let t0 = Instant::now();
            for _ in 0..200 {
                g.launch(kern, ((rows as u32).div_ceil(4), 1, 1), 128, 0, &a).unwrap();
            }
            g.sync().unwrap();
            let us = t0.elapsed().as_secs_f64() / 200.0 * 1e6;
            eprintln!("q8 {rows}x{k} T={t}: {us:.1} us ({:.0} GB/s)", (rows * k * 17 / 16) as f64 / us / 1e3);
        }
    }
}

// ---------------------------------------------------------------- picks (qwen_spec.cuh) vs a CPU transcription

fn philox_uniform(seed: u64, counter: u64) -> f32 {
    let (mut c0, mut c1, mut c2, mut c3) = (counter as u32, (counter >> 32) as u32, seed as u32, (seed >> 32) as u32);
    for i in 0..10u32 {
        let (hi0, hi1) = (((0x9E3779B9u64 * c0 as u64) >> 32) as u32, ((0xBB67AE85u64 * c2 as u64) >> 32) as u32);
        let (lo0, lo1) = (0x9E3779B9u32.wrapping_mul(c0), 0xBB67AE85u32.wrapping_mul(c2));
        let (n0, n2) = (hi1 ^ c1 ^ i, hi0 ^ c3);
        c0 = n0;
        c1 = lo1;
        c2 = n2;
        c3 = lo0;
    }
    (c0 >> 8) as f32 * (1.0 / 16777216.0)
}

/// Strata's chain on one row: (index, probability)
fn cpu_pick(l: &[f32], s: &Sampling, counter: u64) -> (u32, f32) {
    let mut order: Vec<usize> = (0..l.len()).collect();
    order.sort_by(|&a, &b| l[b].partial_cmp(&l[a]).unwrap().then(a.cmp(&b)));
    if s.is_greedy() {
        let m = l[order[0]];
        let tot: f32 = l.iter().map(|v| (v - m).exp()).sum();
        return (order[0] as u32, 1.0 / tot);
    }
    let k = s.k();
    let sel: Vec<(f32, usize)> = order[..k].iter().map(|&i| (l[i], i)).collect();
    let mut n_keep = k;
    if s.top_p < 1.0 {
        let mx = sel[0].0 as f64;
        let ex: Vec<f64> = sel.iter().map(|v| (v.0 as f64 - mx).exp()).collect();
        let sum: f64 = ex.iter().sum();
        let mut cum = 0.0;
        for (i, e) in ex.iter().enumerate() {
            cum += e / sum;
            if cum >= s.top_p as f64 {
                n_keep = i + 1;
                break;
            }
        }
    }
    if s.min_p > 0.0 {
        let th = sel[0].0 + s.min_p.ln();
        if let Some(i) = (1..n_keep).find(|&i| sel[i].0 < th) {
            n_keep = i;
        }
    }
    let inv = 1.0 / s.temperature;
    let smx = (sel[0].0 * inv) as f64;
    let ex: Vec<f64> = sel[..n_keep].iter().map(|v| ((v.0 * inv) as f64 - smx).exp()).collect();
    let sum: f64 = ex.iter().sum();
    let u = philox_uniform(s.seed, counter) as f64;
    let mut cum = 0.0;
    let mut pi = n_keep - 1;
    for (i, e) in ex.iter().enumerate() {
        cum += e / sum;
        if u < cum {
            pi = i;
            break;
        }
    }
    (sel[pi].1 as u32, (ex[pi] / sum) as f32)
}

#[test]
#[ignore]
fn spec_picks_vs_cpu() {
    let g = Gpu::new(0).unwrap();
    let picker = Picker::new(&g, 8).unwrap();
    let nv = 248_320usize;
    let mut seed = 0x1234_5678u64;
    let mut rnd = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 11) as f64 / (1u64 << 53) as f64
    };
    // logits: a Gaussian-ish background, a few strong tokens, some exact ties
    let t = 6;
    let mut l = vec![0f32; t * nv];
    for (i, v) in l.iter_mut().enumerate() {
        *v = ((rnd() + rnd() + rnd() - 1.5) * 4.0) as f32;
        if i % 50_000 == 7 {
            *v += 12.0 + (rnd() * 3.0) as f32;
        }
    }
    l[3 * nv + 10] = 30.0;
    l[3 * nv + 11] = 30.0;
    let ld = g.upload(&l).unwrap();
    let cfgs = [
        Sampling::greedy(),
        Sampling { temperature: 1.0, top_k: 20, top_p: 0.95, min_p: 0.0, seed: 42, ..Sampling::greedy() },
        Sampling { temperature: 0.7, top_k: 64, top_p: 0.8, min_p: 0.05, seed: 7, ..Sampling::greedy() },
        Sampling { temperature: 1.3, top_k: 5, top_p: 1.0, min_p: 0.0, seed: 99, ..Sampling::greedy() },
    ];
    let (mut n, mut same) = (0, 0);
    for s in &cfgs {
        for c0 in [0usize, 1000, 123_456] {
            let got = picker.pick(&g, ld.ptr, nv, nv, t, s, c0).unwrap();
            for r in 0..t {
                let want = cpu_pick(&l[r * nv..(r + 1) * nv], s, (c0 + r) as u64);
                n += 1;
                same += (want.0 == got[r].0) as usize;
                assert!((want.1 - got[r].1).abs() < 1e-3, "{s:?} row {r}: prob {} vs {}", got[r].1, want.1);
                if s.is_greedy() {
                    assert_eq!(want.0, got[r].0, "greedy row {r}");
                }
            }
        }
    }
    eprintln!("picks equal to the CPU chain: {same}/{n}");
    assert_eq!(same, n);
    // timing: T = 6 rows of the full vocabulary, greedy and top-20
    for s in &cfgs[..2] {
        let t0 = Instant::now();
        for _ in 0..100 {
            picker.pick(&g, ld.ptr, nv, nv, t, s, 0).unwrap();
        }
        eprintln!("pick of 6 rows x {nv} ({}): {:.1} us", if s.is_greedy() { "greedy" } else { "top-20 sampled" }, t0.elapsed().as_secs_f64() / 100.0 * 1e6);
    }
}

#[test]
#[ignore]
fn qs_topk_part_bitonic_exact() {
    use luma::gpu::Arg;
    let g = Gpu::new(0).unwrap();
    let k_ref = g.kernel("qs_topk_part").unwrap();
    let k_bit = g.kernel("qs_topk_part_bitonic").unwrap();
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut rnd = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 11) as f64 / (1u64 << 53) as f64
    };
    for &(nv, ld, t) in &[(248_320usize, 248_320usize, 4usize), (40_525, 40_528, 3), (40_525, 40_525, 2), (32_768, 32_768, 2)] {
        let mut l = vec![0f32; t * ld];
        for r in 0..t {
            for i in 0..nv {
                l[r * ld + i] = ((rnd() + rnd() + rnd() - 1.5) * 4.0) as f32;
            }
            if nv > 50 {
                l[r * ld + 3] = 25.0;
                l[r * ld + 17] = 25.0;
                l[r * ld + 19] = -0.0;
                l[r * ld + 20] = 0.0;
                l[r * ld + 21] = f32::NEG_INFINITY;
            }
        }
        let lb = g.upload(&l).unwrap();
        let nb = 64usize;
        let cv_ref = g.alloc(t * nb * 64 * 4).unwrap();
        let ci_ref = g.alloc(t * nb * 64 * 4).unwrap();
        let cv_bit = g.alloc(t * nb * 64 * 4).unwrap();
        let ci_bit = g.alloc(t * nb * 64 * 4).unwrap();
        for &k in &[2usize, 5, 20, 32, 33, 40, 64] {
            let args_r = [Arg::P(lb.ptr), Arg::I(ld as i32), Arg::I(nv as i32), Arg::I(k as i32), Arg::P(cv_ref.ptr), Arg::P(ci_ref.ptr), Arg::P(0)];
            let args_b = [Arg::P(lb.ptr), Arg::I(ld as i32), Arg::I(nv as i32), Arg::I(k as i32), Arg::P(cv_bit.ptr), Arg::P(ci_bit.ptr), Arg::P(0)];
            g.launch(k_ref, (nb as u32, t as u32, 1), 256, 0, &args_r).unwrap();
            g.launch(k_bit, (nb as u32, t as u32, 1), 256, 0, &args_b).unwrap();
            let vr: Vec<f32> = g.download(cv_ref.ptr, t * nb * k).unwrap();
            let ir: Vec<i32> = g.download(ci_ref.ptr, t * nb * k).unwrap();
            let vb: Vec<f32> = g.download(cv_bit.ptr, t * nb * k).unwrap();
            let ib: Vec<i32> = g.download(ci_bit.ptr, t * nb * k).unwrap();
            assert_eq!(ir, ib, "indices mismatch nv={nv} ld={ld} k={k}");
            for j in 0..vr.len() {
                assert_eq!(vr[j].to_bits(), vb[j].to_bits(), "val bits mismatch nv={nv} ld={ld} k={k} at {j}: {} vs {}", vr[j], vb[j]);
            }
        }
    }
}

/// Coupled sampled drafts: the drafter samples with the chain at counter cell + 1; the same seed replays the same
/// drafts, and greedy drafting is unchanged after switching back
#[test]
#[ignore]
fn mtp_coupled_sampling() {
    let g = Gpu::new(0).unwrap();
    let gg = gguf();
    let mut m = QwenMtp::load(&g, &rt(), &gg, vocab(), DEFAULT_WINDOW).unwrap();
    let fr = f32s(&data("final_R.f32"));
    let tok: Vec<u32> = i32s(&data("tokens.i32")).into_iter().map(|v| v as u32).collect();
    let rows = g.upload(&fr).unwrap();
    m.prefill(&g, rows.ptr, &tok[1..100], 0).unwrap();
    let row = rows.ptr + (99 * HCD * 4) as u64;
    let greedy0 = m.draft(&g, row, &tok[100..101], 99, 5, 0.0).unwrap();
    let s = Sampling { temperature: 1.0, top_k: 20, top_p: 0.95, min_p: 0.0, seed: 1234, ..Sampling::greedy() };
    m.set_sampling(Some(s));
    let a = m.draft(&g, row, &tok[100..101], 99, 5, 0.0).unwrap();
    let b = m.draft(&g, row, &tok[100..101], 99, 5, 0.0).unwrap();
    m.set_sampling(Some(Sampling { seed: 99, ..s }));
    let c = m.draft(&g, row, &tok[100..101], 99, 5, 0.0).unwrap();
    m.set_sampling(None);
    let greedy1 = m.draft(&g, row, &tok[100..101], 99, 5, 0.0).unwrap();
    eprintln!("greedy {greedy0:?}\nseed 1234 {a:?}\nseed 99 {c:?}");
    assert_eq!(a, b, "same seed, same drafts");
    assert_eq!(greedy0, greedy1);
    assert!(a.iter().all(|d| d.prob > 0.0 && d.prob <= 1.0 && m.vocab().contains(&d.token)));
}
