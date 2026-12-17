#![cfg(feature = "cuda")]
//! Qwen4-35B-A3B's embedded MTP drafter (`QwenMtp::load_embedded`, blk.40) teacher-forced over a `luma qwen-tf` dump
//! (cargo test --release --features cuda --test gpu_qwen4_mtp -- --ignored --nocapture): cell i takes the final
//! residual of position i and token i + 1 and drafts token i + 2, compared with the main model's argmax at position
//! i + 1. Paths: QWEN4_GGUF (the model), QWEN4_PLE (its engram shard), QWEN4_TF (the dump: l_last.f32, logits.f32),
//! QWEN4_TOKENS (the dump's token ids), QWEN4_N (positions, default 512). QWEN4_PROBE_CELL: that cell's intermediates
//! are written to QWEN4_TF/probe-<name>.f32 for a comparison with a reference.
use luma::gguf::Gguf;
use luma::gpu::Gpu;
use luma::qwen_mtp::*;
use std::path::PathBuf;

fn env(k: &str) -> String {
    std::env::var(k).unwrap_or_else(|_| panic!("set {k}"))
}

#[test]
#[ignore]
fn qwen4_mtp_teacher_forced() {
    let (hc, dim, layers, vocab) = (4usize, 2048usize, 40usize, 248320usize);
    let hcd = hc * dim;
    let n: usize = std::env::var("QWEN4_N").ok().and_then(|s| s.parse().ok()).unwrap_or(512);
    let tf = PathBuf::from(env("QWEN4_TF"));
    let toks: Vec<u32> = std::fs::read_to_string(env("QWEN4_TOKENS")).unwrap().replace(',', " ").split_whitespace().map(|s| s.parse().unwrap()).take(n).collect();
    assert_eq!(toks.len(), n);
    let raw = std::fs::read(tf.join("l_last.f32")).unwrap();
    let ll: &[f32] = unsafe { std::slice::from_raw_parts(raw.as_ptr() as *const f32, raw.len() / 4) };
    let mut rows = vec![0f32; n * hcd];
    for i in 0..n {
        let src = &ll[(i * layers + layers - 1) * hcd..(i * layers + layers) * hcd];
        rows[i * hcd..(i + 1) * hcd].copy_from_slice(src);
    }
    let lraw = std::fs::read(tf.join("logits.f32")).unwrap();
    let lg: &[f32] = unsafe { std::slice::from_raw_parts(lraw.as_ptr() as *const f32, lraw.len() / 4) };
    let am: Vec<u32> = (0..n)
        .map(|i| {
            let r = &lg[i * vocab..(i + 1) * vocab];
            (0..vocab).fold(0, |b, j| if r[j] > r[b] { j } else { b }) as u32
        })
        .collect();
    let g = Gpu::new(0).unwrap();
    let ple = std::env::var("QWEN4_PLE").ok().map(PathBuf::from);
    let gg = Gguf::open_with_ple(&PathBuf::from(env("QWEN4_GGUF")), ple.as_deref()).unwrap();
    let mut m = QwenMtp::load_embedded(&g, &gg, DraftVocab::full(vocab), DEFAULT_WINDOW).unwrap();
    let dev = g.upload(&rows).unwrap();
    let probe: Option<usize> = std::env::var("QWEN4_PROBE_CELL").ok().and_then(|s| s.parse().ok());
    let t = n - 1;
    // QWEN4_PREFILL=P: the drafter's cells 0..P by its prompt path (`prefill`: batched from BATCH_MIN cells), drafts
    // from cell P on; QWEN4_CHAIN=1: after each first draft one chained draft (`next`), scored when the first held
    let p0: usize = std::env::var("QWEN4_PREFILL").ok().and_then(|s| s.parse().ok()).unwrap_or(0);
    let chain = std::env::var("QWEN4_CHAIN").is_ok_and(|v| v == "1");
    if p0 > 0 {
        m.prefill(&g, dev.ptr, &toks[1..p0 + 1], 0).unwrap();
    }
    let (mut ch_n, mut ch_ok) = (0usize, 0usize);
    let mut cbins = [(0usize, 0usize); 5];
    let mut chained = vec![u32::MAX; n];
    let mut agree = 0usize;
    let mut bins = [(0usize, 0usize); 5];
    let edges = [0.5f32, 0.7, 0.9, 0.95, 1.01];
    let mut picks = Vec::with_capacity(t);
    for c in p0..t {
        let d = m.begin(&g, dev.ptr + (c * hcd * 4) as u64, &toks[c + 1..c + 2], c).unwrap();
        let ok = d.token == am[c + 1];
        agree += ok as usize;
        let b = edges.iter().position(|&e| d.prob < e).unwrap_or(4);
        bins[b].0 += 1;
        bins[b].1 += ok as usize;
        picks.push(d.token);
        if chain && c + 2 < n {
            let d2 = m.next(&g).unwrap();
            if ok {
                ch_n += 1;
                ch_ok += (d2.token == am[c + 2]) as usize;
                let b = [0.5f32, 0.7, 0.9, 0.95, 1.01].iter().position(|&e| d2.prob < e).unwrap_or(4);
                cbins[b].0 += 1;
                cbins[b].1 += (d2.token == am[c + 2]) as usize;
                chained[c] = d2.token;
            }
        }
        if probe == Some(c) {
            for (name, p) in [
                ("residual", Probe::Residual),
                ("mixed", Probe::Mixed),
                ("attn", Probe::Attn),
                ("mixed2", Probe::Mixed2),
                ("moeout", Probe::MoeOut),
                ("sample", Probe::Sample),
                ("logits", Probe::Logits),
            ] {
                let v = m.probe(&g, p).unwrap();
                let b: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
                std::fs::write(tf.join(format!("probe-{name}.f32")), b).unwrap();
            }
            eprintln!("cell {c}: probes written (draft {} p {:.4}, main {})", d.token, d.prob, am[c + 1]);
        }
    }
    eprintln!("cells {}..{t}: drafter top-1 == main argmax at i+1: {:.1}%", p0, 100.0 * agree as f64 / (t - p0) as f64);
    if chain {
        eprintln!("chained draft after a correct first draft == main argmax at i+2: {ch_ok} / {ch_n} ({:.1}%)", 100.0 * ch_ok as f64 / ch_n.max(1) as f64);
        for (i, (cnt, ok)) in cbins.iter().enumerate() {
            if *cnt > 0 {
                eprintln!("  chained p bin {i}: {cnt:4} cells, agreement {:.1}%", 100.0 * *ok as f64 / *cnt as f64);
            }
        }
        let b: Vec<u8> = chained.iter().flat_map(|x| x.to_le_bytes()).collect();
        std::fs::write(tf.join("luma_mtp_chained.u32"), b).unwrap();
    }
    let lo = [0.0f32, 0.5, 0.7, 0.9, 0.95];
    for (i, (cnt, ok)) in bins.iter().enumerate() {
        if *cnt > 0 {
            eprintln!("  p in [{:.2}, {:.2}): {cnt:4} cells, agreement {:.1}%", lo[i], edges[i], 100.0 * *ok as f64 / *cnt as f64);
        }
    }
    let b: Vec<u8> = picks.iter().flat_map(|x| x.to_le_bytes()).collect();
    std::fs::write(tf.join("luma_mtp_picks.u32"), b).unwrap();
}
