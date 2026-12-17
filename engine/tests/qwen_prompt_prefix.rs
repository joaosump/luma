//! The served prompts of consecutive agent turns share their tokens up to the earlier prompt's last `<|im_start|>`
//! (the server's prefix-cache boundary, qwen/serve.rs). No GPU: the GGUF's tokenizer and chat template only.
//! QWEN_GGUF (the first shard) and QWEN_PREFIX_REQS (a comma list of OpenAI request files in turn order).
//! cargo test --release --test qwen_prompt_prefix -- --ignored --nocapture
use luma::server::qwen::Qwen;
use std::path::Path;

#[test]
#[ignore]
fn consecutive_turns_share_the_boundary_prefix() {
    let gguf = std::env::var("QWEN_GGUF").expect("QWEN_GGUF");
    let q = Qwen::from_gguf(Path::new(&gguf), None).unwrap();
    let im = q.tok.token_id("<|im_start|>").unwrap();
    let files = std::env::var("QWEN_PREFIX_REQS").expect("QWEN_PREFIX_REQS");
    let ids: Vec<Vec<u32>> = files
        .split(',')
        .map(|f| {
            let req: serde_json::Map<String, serde_json::Value> = serde_json::from_str(&std::fs::read_to_string(f).unwrap()).unwrap();
            q.prepare(&req).unwrap_or_else(|e| panic!("{f}: {}", e.0)).ids
        })
        .collect();
    let mut bad = 0;
    for w in ids.windows(2) {
        let (a, b) = (&w[0], &w[1]);
        let last = a.iter().rposition(|&x| x == im).unwrap();
        let first_diff = a.iter().zip(b).position(|(x, y)| x != y).unwrap_or(a.len().min(b.len()));
        let ok = b.len() > last && b[..last] == a[..last];
        eprintln!("{} -> {} tokens: last <|im_start|> at {last}, first difference at {first_diff}: {}", a.len(), b.len(), if ok { "ok" } else { "NOT A PREFIX" });
        if !ok {
            bad += 1;
            let lo = first_diff.saturating_sub(12);
            eprintln!("  a: {:?}\n  b: {:?}", q.tok.decode(&a[lo..(first_diff + 12).min(a.len())]), q.tok.decode(&b[lo..(first_diff + 12).min(b.len())]));
        }
    }
    assert_eq!(bad, 0, "turns whose prompt does not extend the previous one's boundary prefix");
}
