//! The dsx-t16 GGUF through Luma's loader (LUMA_T16_GGUF=FILE; skipped without it). The file may be the
//! real 252 GB GGUF or a sparse stand-in: its header (range-fetched) at offset 0 and holes elsewhere, plus the matrices
//! of LUMA_T16_DATA (l{L}.{role}.e{E}.t{TY}.k{K}.n{N}.bin, range-fetched) at their offsets. Checks: the header parses
//! (tensor count, T16 types per layer half: 1.5 / 1.5 / 2 bits in layers 0-19, 2 / 2 / 2.5 in 20-39, tensor sizes),
//! Model::load builds every layer's experts with per-layer matrix sizes, and each fetched matrix is exactly the bytes
//! Model hands out for that (layer, expert, role) (what the arena, the GPU store and prefill's staging copy).
use luma::cpu::moe::ExpertW;
use luma::gguf::{GType, Gguf};
use luma::model::Model;
use luma::t16;

#[test]
fn t16_gguf_loads() {
    let Ok(path) = std::env::var("LUMA_T16_GGUF") else {
        eprintln!("LUMA_T16_GGUF not set: skipped");
        return;
    };
    let path = std::path::Path::new(&path);
    let g = Gguf::open(path).unwrap();
    let mut by_type = std::collections::BTreeMap::<String, usize>::new();
    for t in g.tensors.values() {
        *by_type.entry(format!("{:?}", t.ty)).or_default() += 1;
    }
    println!("{}: {} tensors {:?}, {} metadata keys", path.display(), g.tensors.len(), by_type, g.kv.len());
    let (d, i, e) = (5120usize, 2304usize, 384usize);
    for l in 0..40 {
        let want = if l < 20 { [GType::T16K15, GType::T16K15, GType::T16K2] } else { [GType::T16K2, GType::T16K2, GType::T16K25] };
        for (role, ty, k, n) in [("gate", want[0], d, i), ("up", want[1], d, i), ("down", want[2], i, d)] {
            let t = g.get(&format!("blk.{l}.ffn_{role}_exps.weight")).unwrap();
            assert_eq!((t.ty, t.dims.as_slice()), (ty, &[k as u64, n as u64, e as u64][..]), "blk.{l} {role}");
            assert_eq!(t.bytes, (t16::matrix_bytes(ty, k, n) * e) as u64, "blk.{l} {role} bytes");
        }
    }
    let t0 = std::time::Instant::now();
    let m = Model::load(path, None).unwrap();
    println!("Model::load {:.1} s: {} layers, dim {}, inter {}, {} experts per layer", t0.elapsed().as_secs_f64(), m.layers.len(), m.cfg.dim, m.cfg.inter, m.cfg.n_experts);
    for (l, layer) in m.layers.iter().enumerate() {
        let x = &layer.experts[0];
        let ew = ExpertW { gu: x.gate.ty, gate: x.gate.bytes(), up: x.up.bytes(), dn: x.down.ty, down: x.down.bytes(), tails: luma::cpu::moe::NO_TAILS };
        assert_eq!(ew.inter(m.cfg.dim), m.cfg.inter, "layer {l}");
        let per: usize = layer.experts.iter().map(|x| x.gate.bytes().len() + x.up.bytes().len() + x.down.bytes().len()).sum();
        if l == 0 || l == 20 {
            println!("layer {l}: {:?} / {:?} / {:?}, {} B per expert, {:.3} GB per layer", x.gate.ty, x.up.ty, x.down.ty, ew.bytes(), per as f64 / 1e9);
        }
        // consecutive experts' matrices are adjacent in the file
        let (a, b) = (layer.experts[0].gate.bytes(), layer.experts[1].gate.bytes());
        assert_eq!(b.as_ptr() as usize - a.as_ptr() as usize, a.len(), "layer {l}: expert stride");
    }
    let total: usize = m.layers.iter().flat_map(|l| &l.experts).map(|x| x.gate.bytes().len() + x.up.bytes().len() + x.down.bytes().len()).sum();
    println!("routed experts: {:.2} GB", total as f64 / 1e9);
    if let Ok(dir) = std::env::var("LUMA_T16_DATA") {
        let mut n = 0;
        for f in std::fs::read_dir(&dir).unwrap().filter_map(|e| e.ok()).map(|e| e.file_name().into_string().unwrap()).filter(|n| n.ends_with(".bin")) {
            let p: Vec<&str> = f.trim_end_matches(".bin").split('.').collect();
            let (l, role, ex): (usize, &str, usize) = (p[0][1..].parse().unwrap(), p[1], p[2][1..].parse().unwrap());
            let x = &m.layers[l].experts[ex];
            let mat = match role {
                "gate" => &x.gate,
                "up" => &x.up,
                _ => &x.down,
            };
            assert!(mat.bytes() == std::fs::read(format!("{dir}/{f}")).unwrap().as_slice(), "{f}: Model's bytes differ from the fetched matrix");
            n += 1;
        }
        println!("{n} fetched matrices equal to Model's (layer, expert, role) bytes");
    }
}
