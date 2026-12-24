use anyhow::Result;
use clap::{Parser, Subcommand};
use luma::model::{Model, RefState};
use std::path::PathBuf;
use std::time::Instant;

#[derive(Parser)]
#[command(
    name = "luma",
    version = luma::BUILD,
    about = "Luma's command-line tools: reference forward passes, decode checks, quality evaluation and model utilities"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

/// Qwen3.8-Flash-Next expert placement options
#[derive(clap::Args, Clone, Debug)]
struct QwenOpts {
    /// exact M1 experts (all zero-copy from pinned RAM, f32 activations, no CPU experts)
    #[arg(long)]
    exact: bool,
    /// GB of VRAM for resident experts
    #[arg(long, default_value_t = 15.0)]
    expert_gb: f64,
    /// expert ranking (Strata STRP expert-profile.bin)
    #[arg(long)]
    profile: Option<PathBuf>,
    /// CPU expert pool threads (default QW_CPU_THREADS or 12)
    #[arg(long)]
    cpu_threads: Option<usize>,
    /// launch kernel by kernel instead of one CUDA graph per token
    #[arg(long)]
    no_graphs: bool,
    /// int8 KV cache (row scales) instead of f16
    #[arg(long)]
    kv_int8: bool,
    /// separate PLE / Engram GGUF shard (`per_layer_token_embd.weight`)
    #[arg(long)]
    ple: Option<PathBuf>,
    /// MTP draft layer (`embedded` for Qwen4 blk.40, or Strata mtp/rt dir)
    #[arg(long)]
    mtp: Option<PathBuf>,
    /// optional draft vocabulary int32 binary for --mtp
    #[arg(long)]
    mtp_draft_vocab: Option<PathBuf>,
}

#[cfg(feature = "cuda")]
fn qwen_opts(q: &QwenOpts, max_ctx: usize) -> luma::qwen::gpu::Opts {
    // the load phases are memory-bound copies: 8 threads saturate the bandwidth (decode threads stay separate)
    let cpu_threads = q.cpu_threads.unwrap_or_else(|| luma::qwen::gpu::env_threads("QW_CPU_THREADS", 12));
    luma::qwen::gpu::Opts { max_ctx, exact: q.exact, expert_gb: q.expert_gb, profile: q.profile.clone(), cpu_threads, graphs: !q.no_graphs, kv_int8: q.kv_int8, load_threads: luma::qwen::gpu::env_threads("QW_LOAD_THREADS", 8), kv_elastic: std::env::var("QW_KV_ELASTIC").ok().and_then(|v| v.parse().ok()), images: false, whole_arena: false }
}

#[cfg(feature = "cuda")]
fn read_ids(p: &std::path::Path) -> Result<Vec<u32>> {
    Ok(std::fs::read_to_string(p)?.split(|c: char| c == ',' || c.is_whitespace()).filter(|s| !s.is_empty()).map(|s| s.parse()).collect::<Result<_, _>>()?)
}

#[derive(Subcommand)]
enum Cmd {
    /// CPU reference forward, token by token: prints the top-5 after every prompt token, then decodes greedily.
    Ref {
        /// a GGUF export, or DeepSeek's HF checkpoint dir (FP8/FP4: the exact reference)
        #[arg(long)]
        model: PathBuf,
        /// HF checkpoint dir holding the FP8 Engram tables, or a GGUF Engram table file (GGUF models only)
        #[arg(long)]
        engram: Option<PathBuf>,
        /// prompt token ids, comma separated
        #[arg(long, value_delimiter = ',')]
        ids: Vec<u32>,
        #[arg(short, default_value_t = 8)]
        n: usize,
        /// write the final logits (f32 LE) here
        #[arg(long)]
        dump_logits: Option<PathBuf>,
    },
    /// DSpark acceptance on the CPU reference (HF checkpoint): greedy main decode, a 5-token draft after every
    /// token, scored against the tokens the main model actually produces next.
    Spec {
        #[arg(long)]
        model: PathBuf,
        #[arg(long, value_delimiter = ',')]
        ids: Vec<u32>,
        #[arg(short, default_value_t = 32)]
        n: usize,
    },
    /// Prefill a prompt in chunks, then decode greedily; --check (without --arena-gb) also runs the prompt token by
    /// token and compares.
    #[cfg(feature = "cuda")]
    Gen {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        engram: Option<PathBuf>,
        /// prompt token ids, comma separated, or @file with comma/whitespace separated ids
        #[arg(long)]
        ids: String,
        #[arg(short, default_value_t = 32)]
        n: usize,
        #[arg(long, default_value_t = 32768)]
        ctx: usize,
        #[arg(long, default_value_t = 4096)]
        chunk: usize,
        #[arg(long, default_value_t = 0.0, allow_negative_numbers = true)]
        gpu0_gb: f64,
        #[arg(long, default_value_t = 0.0, allow_negative_numbers = true)]
        gpu1_gb: f64,
        #[arg(long, default_value_t = 0.0)]
        arena_gb: f64,
        #[arg(long)]
        check: bool,
        /// expert hotness ranking (rank.json from calibration)
        #[arg(long)]
        rank: Option<PathBuf>,
        /// decode in several-token passes, drafting from FILE (the tokens an earlier run of the same command generated)
        /// with some drafts made wrong: the output and the logits' fnv must be that run's
        #[arg(long)]
        drafts: Option<PathBuf>,
        /// after decoding, the decoded tokens again, one at a time and in passes of T, alternated: what a pass costs
        /// next to a step where every draft is right
        #[arg(long, default_value_t = 0)]
        bench_pass: usize,
    },
    /// Quality on a held-out set against teacher top-k log-probs (Lucebox's 1017 eval: 8 x 1024 tokens, top-256):
    /// KL(teacher || model) over the teacher's top-k, top-1 agreement, perplexity.
    #[cfg(feature = "cuda")]
    Eval {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        engram: Option<PathBuf>,
        /// directory with heldout.i32 [S][L], teacher_idx.i32 / teacher_lp.f32 [S*(L-1)][K]
        #[arg(long)]
        eval: PathBuf,
        #[arg(long, default_value_t = 8)]
        seqs: usize,
        #[arg(long, default_value_t = 1024)]
        len: usize,
        #[arg(long, default_value_t = 256)]
        topk: usize,
        #[arg(long, default_value_t = 0.0, allow_negative_numbers = true)]
        gpu0_gb: f64,
        #[arg(long, default_value_t = 0.0, allow_negative_numbers = true)]
        gpu1_gb: f64,
        #[arg(long, default_value_t = 0.0)]
        arena_gb: f64,
        #[arg(long)]
        rank: Option<PathBuf>,
        /// feed each sequence token by token through decode (step) instead of one prefill pass
        #[arg(long)]
        decode: bool,
        /// context and prefill chunk to size the caches and buffers as the server does (the experts take
        /// the VRAM left, so placement follows); default the sequence length + 64 and the sequence length
        #[arg(long)]
        ctx: Option<usize>,
        #[arg(long)]
        chunk: Option<usize>,
        /// write this model's top-k log-probs over the set as a teacher for later runs (DIR/heldout.i32,
        /// teacher_idx.i32, teacher_lp.f32; e.g. the checkpoint's FP4 experts on an in-domain set) instead of scoring
        #[arg(long)]
        dump: Option<PathBuf>,
        /// serving path: prefill the first N tokens of each sequence as the server does (chunks, decoder
        /// cone), then feed the rest token by token through decode; positions N - 1 .. len - 2 are scored (the
        /// prefill's last logits, then each step's), so the prefill's numerics reach the scores through the caches.
        /// The teacher / dump rows are those positions. 0 (default): all positions, one pass (--decode: step by step).
        #[arg(long, default_value_t = 0)]
        prefill: usize,
    },
    /// GPU0 decode (experts on the CPU) next to the CPU reference, per-token logit comparison.
    #[cfg(feature = "cuda")]
    Cmp {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        engram: Option<PathBuf>,
        #[arg(long, value_delimiter = ',')]
        ids: Vec<u32>,
        #[arg(long, default_value_t = 4096)]
        ctx: usize,
        /// skip the CPU reference (GPU only, greedy)
        #[arg(long)]
        no_ref: bool,
        #[arg(short, default_value_t = 0)]
        n: usize,
        /// GB of routed experts to keep on GPU0 / on GPU1 (negative = all free memory minus that headroom)
        #[arg(long, default_value_t = 0.0, allow_negative_numbers = true)]
        gpu0_gb: f64,
        #[arg(long, default_value_t = 0.0, allow_negative_numbers = true)]
        gpu1_gb: f64,
        #[arg(long, default_value_t = 0.0)]
        arena_gb: f64,
    },
    /// [qwen4exp] Teacher-forced decode of a token list through the GPU T=1 path: per position the logits, every
    /// layer's residual (l_last) and routed experts, written to DIR for qwen_oracle_cmp.py.
    #[cfg(feature = "cuda")]
    QwenTf {
        /// first shard of the qwen4exp GGUF
        #[arg(long)]
        gguf: PathBuf,
        /// token ids, comma/whitespace separated
        #[arg(long)]
        tokens: PathBuf,
        #[arg(long)]
        dump: PathBuf,
        #[arg(long, default_value_t = 4096)]
        ctx: usize,
        /// only the first N tokens
        #[arg(long)]
        n: Option<usize>,
        #[command(flatten)]
        qo: QwenOpts,
    },
    /// [qwen4exp] Feed a prompt token by token, then decode greedily; reports decode tok/s.
    #[cfg(feature = "cuda")]
    QwenGen {
        #[arg(long)]
        gguf: PathBuf,
        /// prompt token ids file (comma/whitespace separated)
        #[arg(long)]
        tokens: PathBuf,
        /// prompt length to use (repeating the file's tokens if longer)
        #[arg(long)]
        prompt: Option<usize>,
        #[arg(short, default_value_t = 64)]
        n: usize,
        #[arg(long, default_value_t = 8192)]
        ctx: usize,
        /// also check the verify / commit path: prompt in verify windows of T tokens, then greedy decode with T-token
        /// windows of which only the first is kept (commit(1): the replay); tokens must match the step() run
        #[arg(long, default_value_t = 0)]
        verify_t: usize,
        #[command(flatten)]
        qo: QwenOpts,
    },
    /// Copy the vision tower, aligner and image delimiter embeddings (bf16) from the official checkpoint into one
    /// `vision.safetensors` (what `luma-server` loads from beside the model, or with `--vision`).
    VisionExtract {
        checkpoint: PathBuf,
        out: PathBuf,
    },
    /// Run the vision tower alone on one image, timed, and write its span rows (raw f32 [tokens][dim]).
    #[cfg(feature = "cuda")]
    VisionCheck {
        /// `vision.safetensors` or the official checkpoint directory
        #[arg(long)]
        vision: PathBuf,
        #[arg(long)]
        image: PathBuf,
        #[arg(long)]
        out: PathBuf,
    },
}

fn top(logits: &[f32], k: usize) -> Vec<(u32, f32)> {
    // partial selection, not a full sort of the 129K vocabulary
    let mut v: Vec<(u32, f32)> = logits.iter().enumerate().map(|(i, &x)| (i as u32, x)).collect();
    let k = k.min(v.len());
    v.select_nth_unstable_by(k - 1, |a, b| b.1.partial_cmp(&a.1).unwrap());
    v.truncate(k);
    v.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    v
}

/// bytes this process has caused to be read from storage (/proc/self/io read_bytes: page faults and
/// readahead of its mappings included)
#[cfg(feature = "cuda")]
fn storage_read_bytes() -> Option<u64> {
    std::fs::read_to_string("/proc/self/io").ok()?.lines().find_map(|l| l.strip_prefix("read_bytes:")?.trim().parse().ok())
}

fn load(p: &std::path::Path, engram: Option<&std::path::Path>) -> Result<Model> {
    if p.is_dir() { Model::load_hf(p) } else { Model::load(p, engram) }
}

fn main() -> Result<()> {
    match Cli::parse().cmd {
        Cmd::Ref { model, engram, ids, n, dump_logits } => {
            anyhow::ensure!(!ids.is_empty(), "--ids: empty prompt");
            let t0 = Instant::now();
            let m = load(&model, engram.as_deref())?;
            eprintln!("loaded in {:.1} s", t0.elapsed().as_secs_f32());
            let mut st = RefState::new(&m);
            let mut logits = vec![];
            for (i, &tok) in ids.iter().enumerate() {
                let t = Instant::now();
                logits = m.ref_step(&mut st, tok)?;
                println!("prompt[{i}] tok {tok}: top5 {:?}  ({:.2} s)", top(&logits, 5), t.elapsed().as_secs_f32());
            }
            let mut out = vec![];
            for _ in 0..n {
                let next = top(&logits, 1)[0].0;
                out.push(next);
                let t = Instant::now();
                logits = m.ref_step(&mut st, next)?;
                println!("gen tok {next}: next top5 {:?}  ({:.2} s)", top(&logits, 5), t.elapsed().as_secs_f32());
            }
            println!("generated ids: {out:?}");
            // expert overlap: distinct experts per layer over windows of w consecutive tokens (verify-batch cost)
            let n_tok = st.routes.len();
            for w in [1usize, 2, 4, 5, 6, 8] {
                if n_tok < w { break; }
                let mut tot = 0f64; let mut cnt = 0f64;
                for s0 in 0..=n_tok - w {
                    for l in 0..m.cfg.n_layers {
                        let mut set: Vec<u16> = (s0..s0 + w).flat_map(|t| st.routes[t][l].iter().cloned()).collect();
                        set.sort(); set.dedup();
                        tot += set.len() as f64; cnt += 1.0;
                    }
                }
                println!("window {w}: {:.1} distinct experts per layer (of {} picks)", tot / cnt, w * m.cfg.top_k);
            }
            if let Some(p) = dump_logits {
                let b: Vec<u8> = logits.iter().flat_map(|v| v.to_le_bytes()).collect();
                std::fs::write(p, b)?;
            }
        }
        Cmd::Spec { model, ids, n } => {
            anyhow::ensure!(!ids.is_empty(), "--ids: empty prompt");
            let m = Model::load_hf(&model)?;
            let st_hf = luma::safetensors::SafeTensors::open(&model, &[])?;
            let ds = luma::dspark::Dspark::load(&m, &st_hf, &model)?;
            let mut dst = ds.new_state(&m);
            let mut st = RefState::new(&m);
            let mut logits = vec![];
            for &tok in &ids {
                logits = m.ref_step(&mut st, tok)?;
                ds.observe(&m, &mut dst, &st.main_hidden, st.pos - 1);
            }
            let mut drafts: Vec<(usize, Vec<u32>, Vec<f32>)> = vec![];
            let mut seq: Vec<u32> = vec![];
            for _ in 0..n {
                let next = top(&logits, 1)[0].0;
                // draft from the newest position before feeding `next`
                let (d, cf) = ds.draft(&m, &dst, st.pos - 1, next);
                drafts.push((seq.len() + 1, d, cf));
                seq.push(next);
                logits = m.ref_step(&mut st, next)?;
                ds.observe(&m, &mut dst, &st.main_hidden, st.pos - 1);
            }
            let mut hist = vec![0usize; ds.block + 1];
            for (start, d, cf) in &drafts {
                let mut a = 0;
                while a < d.len() && start + a < seq.len() && d[a] == seq[start + a] {
                    a += 1;
                }
                if start + d.len() <= seq.len() {
                    hist[a] += 1;
                }
                println!("at {start}: drafts {d:?} conf {:?} accepted {a}", cf.iter().map(|x| (x * 100.0).round() / 100.0).collect::<Vec<_>>());
            }
            let tot: usize = hist.iter().sum();
            let mean = hist.iter().enumerate().map(|(a, n)| a * n).sum::<usize>() as f64 / tot.max(1) as f64;
            println!("accepted-draft histogram {hist:?}; mean {mean:.2} drafts accepted per step (+1 main token)");
            // verify-batch cost: distinct experts per layer over windows of consecutive tokens
            let n_tok = st.routes.len();
            for w in [1usize, 2, 4, 6] {
                if n_tok < w { break; }
                let (mut tot, mut cnt) = (0f64, 0f64);
                for s0 in 0..=n_tok - w {
                    for l in 0..m.cfg.n_layers {
                        let mut set: Vec<u16> = (s0..s0 + w).flat_map(|t| st.routes[t][l].iter().cloned()).collect();
                        set.sort();
                        set.dedup();
                        tot += set.len() as f64;
                        cnt += 1.0;
                    }
                }
                println!("window {w}: {:.1} distinct experts per layer (of {} picks)", tot / cnt, w * m.cfg.top_k);
            }
            println!("generated ids: {seq:?}");
        }
        #[cfg(feature = "cuda")]
        Cmd::Gen { model, engram, ids, n, ctx, chunk, gpu0_gb, gpu1_gb, arena_gb, check, rank, drafts, bench_pass } => {
            // a model's arena is never freed (leaked for the CPU worker's 'static use): the check's second model would pin
            // a second one beside it
            anyhow::ensure!(!check || arena_gb == 0.0, "--check builds a second model and each pins its own arena; use --arena-gb 0 with --check");
            let ids: Vec<u32> = if let Some(f) = ids.strip_prefix('@') {
                read_ids(std::path::Path::new(f)).map_err(|e| anyhow::anyhow!("--ids {ids}: {e}"))?
            } else {
                ids.split(',').map(|x| x.trim().parse::<u32>()).collect::<Result<_, _>>().map_err(|e| anyhow::anyhow!("--ids {ids}: {e}"))?
            };
            anyhow::ensure!(!ids.is_empty(), "--ids: empty prompt");
            let m = load(&model, engram.as_deref())?;
            let mut gm = luma::gpumodel::GpuModel::with_placement(&m, 0, ctx, luma::gpumodel::Placement { gpu0_gb, gpu1_gb, arena_gb, prefill_chunk: chunk, rank: rank.clone(), slots: 1 })?;
            let total = ids.len();
            let pb = gm.take_pb_for(total)?;
            let mut bounds = vec![];
            let mut s0 = 0;
            while s0 < total {
                let e = gm.chunk_end(&pb, s0, total);
                bounds.push((s0, e));
                s0 = e;
            }
            let t0 = Instant::now();
            let mut logits = vec![];
            for (i, &(a, b)) in bounds.iter().enumerate() {
                let tc = Instant::now();
                gm.engram_lookahead = bounds.get(i + 1).map(|&(a2, b2)| ids[a2..b2].to_vec()).unwrap_or_default();
                let r = gm.prefill_chunk(&pb, &ids[a..b], i + 1 == bounds.len())?;
                eprintln!("prefill chunk {a}..{b}: {:.2} s", tc.elapsed().as_secs_f64());
                if let Some(l) = r { logits = l; }
            }
            let tp = t0.elapsed().as_secs_f64();
            println!("prefill {total} tokens in {tp:.2} s ({:.0} tok/s); next top5 {:?}", total as f64 / tp, top(&logits, 5));
            gm.vram_note("prefill")?;
            // the buffers back with the model while decode runs (LUMA_LEND lends their VRAM to experts)
            gm.pb = Some(pb);
            if let Some(p) = &gm.prof {
                for (k, v) in p {
                    println!("  {k:<28} {:.2} s", v);
                }
            }
            let mut out = vec![];
            let snap0 = if bench_pass > 0 { Some(gm.snapshot()?) } else { None };
            if let Some(p) = gm.prof.as_mut() {
                p.clear();
            }
            if let Some(p) = gm.evprof.as_mut() {
                p.clear();
            }
            let busy0 = gm.cpu_busy_s();
            let split0 = gm.cpu_split_s();
            let fb0 = gm.cpu_fwd_bytes();
            let tp0 = luma::cpu::moe::t16_prof::snapshot();
            let la0 = gm.cpu_lookahead();
            let pf0 = luma::cpu::moe::pf_stats::snapshot();
            let lc0 = luma::cpu::moe::lane_check::snapshot();
            let l20 = gm.cpu_lookahead2();
            let io0 = storage_read_bytes();
            let td = Instant::now();
            // every step's logits kept (moved, not copied) for the bit-exactness hash printed below
            let mut seen = Vec::with_capacity(n);
            if let Some(f) = &drafts {
                use luma::gpumodel::{PASS_T, RowPost};
                let text = read_ids(f)?;
                let mut rng = 0x9e37_79b9_7f4a_7c15u64;
                let mut roll = |n: u64| {
                    rng ^= rng << 13;
                    rng ^= rng >> 7;
                    rng ^= rng << 17;
                    rng % n
                };
                // passes, by tokens fed; tokens fed and kept in them
                let (mut passes, mut fed, mut kept) = ([0usize; PASS_T + 1], 0, 0);
                while out.len() < n {
                    let mut toks = vec![top(&logits, 1)[0].0];
                    let (at, most) = (out.len() + 1, (roll(PASS_T as u64) as usize + 1).min(n - out.len()));
                    toks.extend(text.iter().skip(at).take(most - 1));
                    if toks.len() > 1 && roll(3) == 0 {
                        let j = 1 + roll(toks.len() as u64 - 1) as usize;
                        toks[j] = (toks[j] + 1 + roll(1000) as u32) % m.cfg.vocab as u32;
                    }
                    if toks.len() == 1 {
                        out.push(toks[0]);
                        seen.push(std::mem::replace(&mut logits, gm.step(toks[0])?));
                        continue;
                    }
                    let t = gm.pass(&toks, RowPost::Logits, &[])?;
                    let mut keep = 0;
                    while keep < t && (keep == 0 || top(&logits, 1)[0].0 == toks[keep]) {
                        out.push(toks[keep]);
                        seen.push(std::mem::replace(&mut logits, gm.pass_row(keep).to_vec()));
                        keep += 1;
                    }
                    gm.pass_commit(keep, top(&logits, 1)[0].0)?;
                    passes[t] += 1;
                    (fed, kept) = (fed + t, kept + keep);
                }
                println!("drafts: passes by tokens fed {passes:?}, {kept} of {fed} tokens kept");
            }
            while out.len() < n {
                let next = top(&logits, 1)[0].0;
                out.push(next);
                seen.push(std::mem::replace(&mut logits, gm.step(next)?));
            }
            let el = td.elapsed().as_secs_f64();
            gm.vram_note("decode")?;
            println!("decode {n} tokens in {el:.2} s ({:.2} tok/s); CPU experts busy {:.1} ms/token", n as f64 / el, (gm.cpu_busy_s() - busy0) * 1e3 / n as f64);
            // what the process (readahead helpers included) fetched from storage while decoding
            if let (Some(a), Some(b)) = (io0, storage_read_bytes()) {
                println!("  storage reads {:.1} MB/token ({:.2} GB/s) during decode", (b - a) as f64 / 1e6 / n as f64, (b - a) as f64 / 1e9 / el);
            }
            let h = seen.iter().chain([&logits]).flatten().fold(0xcbf29ce484222325u64, |h, v| (h ^ v.to_bits() as u64).wrapping_mul(0x100000001b3));
            println!("decode logits fnv {h:016x}; last next top5 {:?}", top(&logits, 5));
            if let Some(p) = &gm.prof {
                for (k, v) in p {
                    println!("  {k:<28} {:.2} ms/token", v * 1e3 / n as f64);
                }
            }
            let legs = gm.handoff_legs_us();
            if !legs.is_empty() && std::env::var_os("LUMA_SPIN_WAIT").is_some() {
                let s: Vec<String> = legs.iter().enumerate().map(|(l, (a, b))| format!("{l}:{a:.0}/{b:.0}")).collect();
                println!("  handoff legs us (GPU->CPU / CPU->GPU): {}", s.join(" "));
            }
            let sp = gm.cpu_split_s();
            let fb = (gm.cpu_fwd_bytes() - fb0) as f64;
            println!("  CPU forward read {:.3} GB/token, {:.1} GB/s while in forward", fb / n as f64 / 1e9, fb / 1e9 / ((sp[2] - split0[2]).max(1e-9)));
            println!("  CPU worker idle / prep / forward: {:.2} / {:.2} / {:.2} ms/token", (sp[0] - split0[0]) * 1e3 / n as f64, (sp[1] - split0[1]) * 1e3 / n as f64, (sp[2] - split0[2]) * 1e3 / n as f64);
            let la: Vec<f64> = gm.cpu_lookahead().iter().zip(la0).map(|(a, b)| (a - b) as f64).collect();
            if la[0] > 0.0 {
                println!(
                    "  lookahead: {:.1} prefetches/token, {:.0}% got through all predicted CPU experts; {:.0} of {:.0} MB/token loaded; {:.0}% of the CPU picks prefetched",
                    la[0] / n as f64,
                    100.0 * la[1] / la[0],
                    la[2] / 1e6 / n as f64,
                    la[3] / 1e6 / n as f64,
                    100.0 * la[5] / la[4].max(1.0)
                );
            }
            // how much of the prefetch the next forward used (its whole experts that were picked), and what
            // LUMA_PF_EARLY's idle workers loaded during the forward before
            let pf = luma::cpu::moe::pf_stats::snapshot();
            let pd = |i: usize| (pf[i] - pf0[i]) as f64 / 1e6 / n as f64;
            if pd(0) > 0.0 {
                println!("  prefetch: {:.0} MB/token loaded as whole experts, {:.0} MB/token of them used ({:.0}%); {:.0} MB/token loaded early", pd(0), pd(1), 100.0 * pd(1) / pd(0), pd(2));
            }
            // LUMA_LANE_CHECK: GPU0's lane outputs against the CPU's own, bit for bit
            let lc = luma::cpu::moe::lane_check::snapshot();
            if lc[0] > lc0[0] {
                println!("  lane check: {} raw outputs compared, {} differ", lc[0] - lc0[0], lc[1] - lc0[1]);
            }
            // LUMA_LOOKAHEAD2: per rank of the CPU-computed predicted experts, the share the route picked, for
            // the prediction on this layer's FFN input (PRED) and on the next layer's input (PRED2)
            let l2 = gm.cpu_lookahead2();
            if (0..8).any(|r| l2[1][r][0] > l20[1][r][0]) {
                for (j, name) in ["PRED (this layer's FFN input)", "PRED2 (next layer's input)"].iter().enumerate() {
                    let s: Vec<String> = (0..8)
                        .map(|r| {
                            let (p, h) = (l2[j][r][0] - l20[j][r][0], l2[j][r][1] - l20[j][r][1]);
                            format!("{:.0}% of {:.1}", 100.0 * h as f64 / p.max(1) as f64, p as f64 / n as f64)
                        })
                        .collect();
                    println!("  lookahead2 {name}: picked by rank (share of predicted, predicted/token): {}", s.join(", "));
                }
            }
            if la[6] > 0.0 {
                // forward calls with a pick outside the arena (read from the GGUF mapping) against the others
                println!(
                    "  file tier: {:.2} picks/token in {:.2} layer calls/token, forward {:.2} ms/token in those ({:.3} per call), {:.2} in the others; {:.2} predicted ones requested ahead/token",
                    la[7] / n as f64,
                    la[6] / n as f64,
                    la[8] / 1e6 / n as f64,
                    la[8] / 1e6 / la[6],
                    la[9] / 1e6 / n as f64,
                    la[10] / n as f64
                );
            }
            if luma::cpu::moe::t16_prof::on() {
                // per token: forward_t16's wall time, and each phase summed over the pool's workers (wall x threads total)
                use luma::cpu::moe::t16_prof::{NAMES, snapshot};
                let tp = snapshot();
                let d = |i: usize| (tp[i] - tp0[i]) as f64 / 1e6 / n as f64;
                let s: Vec<String> = NAMES.iter().enumerate().map(|(i, k)| format!("{k} {:.2}", d(i))).collect();
                println!("  T16 forward: {:.0} calls/token, wall {:.2} ms/token; worker ms/token: {}", d(10) * 1e6, d(9), s.join(", "));
            }
            if let Some(p) = &gm.evprof {
                let steps = p.get("steps").copied().unwrap_or(1.0);
                for (k, v) in p.iter().filter(|(k, _)| **k != "steps") {
                    println!("  {k:<40} {:.2} ms/token", v / steps);
                }
            }
            println!("generated: {out:?}");
            // LUMA_GEN_TURN2=N: a second turn as a server conversation goes on: the prompt's first N tokens
            // again (at the next positions), then 32 decode steps; its prefill time includes taking the prefill buffers
            // back (LUMA_LEND) and its fnv covers the turn's prefill and decode logits
            if let Some(n2) = std::env::var("LUMA_GEN_TURN2").ok().and_then(|v| v.parse::<usize>().ok()) {
                let n2 = n2.min(ids.len()).min(chunk);
                let t = Instant::now();
                let pb = gm.take_pb_for(n2)?;
                let mut l2 = gm.prefill(&pb, &ids[..n2])?;
                gm.pb = Some(pb);
                let tp2 = t.elapsed().as_secs_f64();
                let mut h = l2.iter().fold(0xcbf29ce484222325u64, |h, v| (h ^ v.to_bits() as u64).wrapping_mul(0x100000001b3));
                let hp = h;
                let td = Instant::now();
                for _ in 0..32 {
                    l2 = gm.step(top(&l2, 1)[0].0)?;
                    h = l2.iter().fold(h, |h, v| (h ^ v.to_bits() as u64).wrapping_mul(0x100000001b3));
                }
                println!("turn 2: prefill {n2} tokens in {tp2:.3} s (prefill logits fnv {hp:016x}); decode 32 tokens in {:.2} s; fnv {h:016x}", td.elapsed().as_secs_f64());
            }
            if bench_pass > 0 {
                use luma::gpumodel::{PASS_T, RowPost};
                let t = bench_pass;
                anyhow::ensure!((2..=PASS_T).contains(&t), "--bench-pass: 2..={PASS_T} tokens");
                for round in 0..4 {
                    for pass in [round % 2 == 1, round % 2 == 0] {
                        gm.restore(snap0.as_ref().unwrap())?;
                        let (sp0, fb0) = (gm.cpu_split_s(), gm.cpu_fwd_bytes());
                        // ms and tokens of each launch into the model; the logits' hash outside the timed part
                        let (mut ms, mut h, mut k) = (vec![], 0xcbf29ce484222325u64, 0);
                        let mut hash = |l: &[f32]| h = l.iter().fold(h, |h, v| (h ^ v.to_bits() as u64).wrapping_mul(0x100000001b3));
                        let end = n - n % t;
                        while k < end {
                            let t0 = Instant::now();
                            if pass {
                                let fed = gm.pass(&out[k..(k + t).min(end)], RowPost::Logits, &[])?;
                                gm.pass_commit(fed, out[(k + fed).min(n - 1)])?;
                                ms.push((t0.elapsed().as_secs_f64() * 1e3, fed));
                                (0..fed).for_each(|j| hash(gm.pass_row(j)));
                                k += fed;
                            } else {
                                let l = gm.step_slice(out[k])?;
                                ms.push((t0.elapsed().as_secs_f64() * 1e3, 1));
                                hash(l);
                                k += 1;
                            }
                        }
                        // (the few passes a switch-in cut short are left out of the times)
                        let want = if pass { t } else { 1 };
                        let mut full: Vec<f64> = ms.iter().filter(|x| x.1 == want).map(|x| x.0).collect();
                        full.sort_by(|a, b| a.total_cmp(b));
                        let (sp, per) = (gm.cpu_split_s(), ms.len() as f64);
                        println!(
                            "bench T={want} round {round}: mean {:.2} median {:.2} ms ({} of {} full); CPU forward {:.2} ms, {:.3} GB; fnv {h:016x}",
                            full.iter().sum::<f64>() / full.len() as f64,
                            full[full.len() / 2],
                            full.len(),
                            ms.len(),
                            (sp[2] - sp0[2]) * 1e3 / per,
                            (gm.cpu_fwd_bytes() - fb0) as f64 / 1e9 / per
                        );
                    }
                }
            }
            drop(seen);
            if check {
                drop(gm);
                let mut g2 = luma::gpumodel::GpuModel::with_placement(&m, 0, ctx, luma::gpumodel::Placement { gpu0_gb, gpu1_gb, arena_gb, prefill_chunk: 0, rank: rank.clone(), slots: 1 })?;
                let mut l2 = vec![];
                for &t in &ids { l2 = g2.step(t)?; }
                let maxd = l2.iter().zip(&logits).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                let _ = maxd;
                println!("token-by-token next top5 {:?}", top(&l2, 5));
                let mut out2 = vec![];
                for _ in 0..n {
                    let next = top(&l2, 1)[0].0;
                    out2.push(next);
                    l2 = g2.step(next)?;
                }
                let same = out.iter().zip(&out2).take_while(|(a, b)| a == b).count();
                println!("token-by-token generated: {out2:?}\nidentical prefix: {same}/{n}");
            }
        }
        #[cfg(feature = "cuda")]
        Cmd::Eval { model, engram, eval, seqs, len, topk, gpu0_gb, gpu1_gb, arena_gb, rank, decode, ctx, chunk, dump, prefill } => {
            anyhow::ensure!(topk >= 1, "--topk {topk}: at least 1");
            let rd = |f: &str| std::fs::read(eval.join(f));
            let toks: Vec<u32> = rd("heldout.i32")?.chunks(4).map(|b| i32::from_le_bytes(b.try_into().unwrap()) as u32).collect();
            let (tidx, tlp): (Vec<i32>, Vec<f32>) = if dump.is_some() {
                (vec![], vec![])
            } else {
                (
                    rd("teacher_idx.i32")?.chunks(4).map(|b| i32::from_le_bytes(b.try_into().unwrap())).collect(),
                    rd("teacher_lp.f32")?.chunks(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect(),
                )
            };
            let (mut didx, mut dlp) = (Vec::<i32>::new(), Vec::<f32>::new());
            let m = load(&model, engram.as_deref())?;
            anyhow::ensure!(topk <= m.cfg.vocab, "--topk {topk}: at most the vocabulary, {}", m.cfg.vocab);
            let mut gm = luma::gpumodel::GpuModel::with_placement(&m, 0, ctx.unwrap_or(len + 64), luma::gpumodel::Placement { gpu0_gb, gpu1_gb, arena_gb, prefill_chunk: chunk.unwrap_or(len), rank, slots: 1 })?;
            let (mut nll, mut kl, mut agree, mut cnt) = (0f64, 0f64, 0usize, 0usize);
            let t0 = Instant::now();
            anyhow::ensure!(prefill < len, "--prefill {prefill} must be below --len {len}");
            // --prefill: the scored positions start at prefill - 1
            let p0 = prefill.saturating_sub(1);
            let rows = len - 1 - p0;
            for sq in 0..seqs {
                gm.reset();
                let seq = &toks[sq * len..(sq + 1) * len];
                let lg = if prefill > 0 {
                    let pb = gm.take_pb_for(prefill)?;
                    let first = gm.prefill(&pb, &seq[..prefill]);
                    gm.pb = Some(pb);
                    let mut lg = vec![first?];
                    // the teacher-forced steps' time (the same tokens in every run: a decode A/B on fixed routing)
                    let (td, busy0) = (Instant::now(), gm.cpu_busy_s());
                    for &tk in &seq[prefill..len - 1] {
                        lg.push(gm.step(tk)?);
                    }
                    let (el, steps) = (td.elapsed().as_secs_f64(), len - 1 - prefill);
                    eprintln!("eval decode {steps} teacher-forced steps in {el:.3} s ({:.3} tok/s); CPU experts busy {:.2} ms/token", steps as f64 / el, (gm.cpu_busy_s() - busy0) * 1e3 / steps as f64);
                    lg
                } else if decode {
                    seq[..len - 1].iter().map(|&tk| gm.step(tk)).collect::<Result<Vec<_>>>()?
                } else {
                    gm.eval_logits(seq)?
                };
                for p in p0..len - 1 {
                    let l = &lg[p - p0];
                    let mx = l.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
                    let lse = mx + l.iter().map(|&v| (v as f64 - mx).exp()).sum::<f64>().ln();
                    let lq = |i: usize| l[i] as f64 - lse;
                    nll -= lq(seq[p + 1] as usize);
                    let row = sq * rows + p - p0;
                    if dump.is_some() {
                        let mut ix: Vec<usize> = (0..l.len()).collect();
                        ix.select_nth_unstable_by(topk - 1, |&a, &b| l[b].total_cmp(&l[a]));
                        ix.truncate(topk);
                        ix.sort_unstable_by(|&a, &b| l[b].total_cmp(&l[a]));
                        didx.extend(ix.iter().map(|&i| i as i32));
                        dlp.extend(ix.iter().map(|&i| lq(i) as f32));
                        cnt += 1;
                        continue;
                    }
                    let (ti, tl) = (&tidx[row * topk..(row + 1) * topk], &tlp[row * topk..(row + 1) * topk]);
                    kl += ti.iter().zip(tl).map(|(&i, &lt)| (lt as f64).exp() * (lt as f64 - lq(i as usize))).sum::<f64>();
                    let am = l.iter().enumerate().fold((0usize, f32::NEG_INFINITY), |a, (i, &v)| if v > a.1 { (i, v) } else { a }).0;
                    agree += (am as i32 == ti[0]) as usize;
                    cnt += 1;
                }
                eprintln!("seq {sq}: running ppl {:.3} kl {:.4} top1 {:.4} ({:.0} s)", (nll / cnt as f64).exp(), kl / cnt as f64, agree as f64 / cnt as f64, t0.elapsed().as_secs_f64());
                let lc = luma::cpu::moe::lane_check::snapshot();
                if lc[0] > 0 {
                    eprintln!("lane check: {} raw outputs compared, {} differ", lc[0], lc[1]);
                }
            }
            if let Some(d) = &dump {
                std::fs::create_dir_all(d)?;
                let w32 = |f: &str, v: Vec<u8>| std::fs::write(d.join(f), v);
                w32("heldout.i32", toks[..seqs * len].iter().flat_map(|&t| (t as i32).to_le_bytes()).collect())?;
                w32("teacher_idx.i32", didx.iter().flat_map(|v| v.to_le_bytes()).collect())?;
                w32("teacher_lp.f32", dlp.iter().flat_map(|v| v.to_le_bytes()).collect())?;
                eprintln!("teacher: {} rows x top-{topk} -> {}", cnt, d.display());
            }
            println!("{{\"tokens\": {cnt}, \"nll\": {:.6}, \"ppl\": {:.4}, \"kl_top{topk}\": {:.6}, \"top1_agree\": {:.6}}}", nll / cnt as f64, (nll / cnt as f64).exp(), kl / cnt as f64, agree as f64 / cnt as f64);
        }
        #[cfg(feature = "cuda")]
        Cmd::Cmp { model, engram, ids, ctx, no_ref, n, gpu0_gb, gpu1_gb, arena_gb } => {
            let m = load(&model, engram.as_deref())?;
            let mut gm = luma::gpumodel::GpuModel::with_placement(&m, 0, ctx, luma::gpumodel::Placement { gpu0_gb, gpu1_gb, arena_gb, prefill_chunk: 0, rank: None, slots: 1 })?;
            let t_all = Instant::now();
            let mut st = RefState::new(&m);
            let mut toks = ids.clone();
            let mut i = 0;
            while i < toks.len() {
                let tok = toks[i];
                let t = Instant::now();
                let gl = gm.step(tok)?;
                let tg = t.elapsed().as_secs_f32();
                let gt = top(&gl, 5);
                if no_ref {
                    println!("[{i}] tok {tok}: gpu top5 {gt:?} ({tg:.3} s)");
                } else {
                    let t = Instant::now();
                    let rl = m.ref_step(&mut st, tok)?;
                    let tr = t.elapsed().as_secs_f32();
                    let rt = top(&rl, 5);
                    let maxd = gl.iter().zip(&rl).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                    println!("[{i}] tok {tok}: gpu {:?} ref {:?} max|dlogit| {maxd:.4} (gpu {tg:.3} s, ref {tr:.2} s)", &gt[..3], &rt[..3]);
                }
                if i + 1 == toks.len() && toks.len() < ids.len() + n {
                    toks.push(gt[0].0);
                }
                i += 1;
            }
            println!("ids: {toks:?}");
            let el = t_all.elapsed().as_secs_f64();
            if let Some(p) = &gm.prof {
                for (k, v) in p {
                    println!("  {k:<10} {:.1} ms/token", v * 1e3 / toks.len() as f64);
                }
            }
            println!("{} tokens in {el:.1} s ({:.2} tok/s); CPU experts {:.1} s; routed evals GPU0/GPU1/CPU {:?}", toks.len(), toks.len() as f64 / el, gm.t_experts, gm.n_routed);
        }
        #[cfg(feature = "cuda")]
        Cmd::QwenTf { gguf, tokens, dump, ctx, n, qo } => {
            use std::io::Write;
            let toks = read_ids(&tokens)?;
            let toks = &toks[..n.unwrap_or(toks.len()).min(toks.len())];
            std::fs::create_dir_all(&dump)?;
            let t0 = Instant::now();
            let gg = luma::gguf::Gguf::open_with_ple(&gguf, qo.ple.as_deref())?;
            let mut m = luma::qwen::gpu::QwenGpu::new(&gg, 0, &qwen_opts(&qo, ctx), true)?;
            eprintln!("loaded in {:.1} s", t0.elapsed().as_secs_f32());
            let c = m.c.clone();
            let mut f_log = std::io::BufWriter::new(std::fs::File::create(dump.join("logits.f32"))?);
            let mut f_last = std::io::BufWriter::new(std::fs::File::create(dump.join("l_last.f32"))?);
            let mut f_sel = std::io::BufWriter::new(std::fs::File::create(dump.join("topk.i32"))?);
            let mut f_wts = std::io::BufWriter::new(std::fs::File::create(dump.join("weights.f32"))?);
            let bytes = |v: &[f32]| unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }.to_vec();
            let t1 = Instant::now();
            // QW_TF_T=k (>= 2): the tokens in verify windows of k, each kept whole (commit(k)): every row's logits and
            // final residual (final_res.f32), so the T > 1 kernels' bits compare between builds (l_last / picks empty)
            let tw: usize = std::env::var("QW_TF_T").ok().and_then(|s| s.parse().ok()).unwrap_or(1);
            if std::env::var("QW_TF_PREFILL").is_ok_and(|v| v == "1") {
                // [qwen4-35b] QW_TF_PREFILL=1: the tokens through the batched prefill (one chunk) and every position's
                // logits from it, so prefill changes compare with a teacher's teacher-forced logits (kl_eval)
                use luma::qwen::gpu::prefill::LogitsMode;
                m.prefill(toks, LogitsMode::Last, &mut |_, _, _, _| Ok(()))?;
                let taps = m.prefill_buffers_mut().map(|pf| std::mem::take(&mut pf.taps)).unwrap_or_default();
                if !taps.is_empty() {
                    // [qwen35b-dflash2] QW_PF_TAPS: the tap rows [tap][row][D] f16 (taps.f16) instead of the logits
                    std::fs::write(dump.join("taps.f16"), unsafe { std::slice::from_raw_parts(taps.as_ptr() as *const u8, taps.len() * 2) })?;
                } else {
                    for r0 in (0..toks.len()).step_by(64) {
                        f_log.write_all(&bytes(&m.prefill_all_logits(r0, 64.min(toks.len() - r0))?))?;
                    }
                }
                if let Some(s) = m.prefill_stats() {
                    eprintln!("{}", s.report());
                }
            } else if tw >= 2 {
                let mut f_res = std::io::BufWriter::new(std::fs::File::create(dump.join("final_res.f32"))?);
                for (i, w) in toks.chunks(tw).enumerate() {
                    m.verify(w)?;
                    m.g.sync()?;
                    let lg = m.g.download::<f32>(m.logits_dev(), w.len() * c.vocab)?;
                    f_log.write_all(&bytes(&lg))?;
                    f_res.write_all(&bytes(&m.g.download::<f32>(m.final_res(), w.len() * c.hc * c.dim)?))?;
                    m.commit(w.len())?;
                    if i % 10 == 0 {
                        eprintln!("window {i} pos {}: top {:?}", i * tw, top(&lg[..c.vocab], 3));
                    }
                }
            } else {
                for (i, &tok) in toks.iter().enumerate() {
                    let lg = m.step(tok)?.to_vec();
                    f_log.write_all(&bytes(&lg))?;
                    f_last.write_all(&bytes(&m.g.download::<f32>(m.l_last.as_ref().unwrap().ptr, c.n_layers * c.hc * c.dim)?))?;
                    f_sel.write_all(&bytes(&m.g.download::<f32>(m.l_sel.ptr, c.n_layers * c.n_used)?))?;
                    f_wts.write_all(&bytes(&m.g.download::<f32>(m.l_wts.ptr, c.n_layers * c.n_used)?))?;
                    if i % 20 == 0 || i + 1 == toks.len() {
                        eprintln!("pos {i} tok {tok}: top {:?}", top(&lg, 3));
                    }
                }
            }
            eprintln!("{} tokens in {:.1} s, experts {:?}", toks.len(), t1.elapsed().as_secs_f32(), m.expert_stats());
            std::fs::write(dump.join("meta.json"), format!("{{\"n\": {}, \"vocab\": {}, \"layers\": {}, \"hc\": {}, \"dim\": {}, \"k\": {}}}", toks.len(), c.vocab, c.n_layers, c.hc, c.dim, c.n_used))?;
        }
        #[cfg(feature = "cuda")]
        Cmd::QwenGen { gguf, tokens, prompt, n, ctx, verify_t, qo } => {
            let src = read_ids(&tokens)?;
            let plen = prompt.unwrap_or(src.len());
            anyhow::ensure!(plen > 0 && !src.is_empty(), "{}: empty prompt", tokens.display());
            let toks: Vec<u32> = (0..plen).map(|i| src[i % src.len()]).collect();
            let gg = luma::gguf::Gguf::open_with_ple(&gguf, qo.ple.as_deref())?;
            let mut m = luma::qwen::gpu::QwenGpu::new(&gg, 0, &qwen_opts(&qo, ctx), false)?;
            let mut out = vec![];
            let mtp_only = qo.mtp.is_some() && std::env::var("QW_MTP_ONLY").is_ok_and(|v| v == "1");
            if !mtp_only {
                let t0 = Instant::now();
                let mut lg = vec![];
                // batched prefill (QW_PREFILL=0 or --exact: token by token through step())
                if m.can_prefill() && !std::env::var("QW_PREFILL").is_ok_and(|v| v == "0") {
                    use luma::qwen::gpu::prefill::LogitsMode;
                    // QW_KV_ELASTIC=FLOOR: the server's elastic caches (their expert reserve made here), mapped for the run
                    if m.kv_mapped().is_some() {
                        m.kv_grow(plen + n)?;
                    }
                    lg = m.prefill(&toks, LogitsMode::Last, &mut |_, _, _, _| Ok(()))?.unwrap();
                    if let Some(s) = m.prefill_stats() {
                        eprintln!("{}", s.report());
                    }
                    // [qwen4-35b] QW_PF_DUMP=FILE: the prefill's last logits, then every recurrent state region (f32), for
                    // byte comparisons of prefill changes
                    if let Ok(path) = std::env::var("QW_PF_DUMP") {
                        let mut bytes: Vec<u8> = lg.iter().flat_map(|x| x.to_le_bytes()).collect();
                        for (p, nb) in m.state_regions() {
                            bytes.extend(m.g.download::<f32>(p, nb / 4)?.iter().flat_map(|x| x.to_le_bytes()));
                        }
                        std::fs::write(&path, &bytes)?;
                    }
                } else {
                    for (i, &t) in toks.iter().enumerate() {
                        lg = m.step(t)?.to_vec();
                        if i % 4096 == 4095 {
                            eprintln!("prompt {}/{} ({:.0} tok/s)", i + 1, plen, (i + 1) as f64 / t0.elapsed().as_secs_f64());
                        }
                    }
                }
                let tp = t0.elapsed().as_secs_f64();
                let s0 = m.expert_stats();
                let t1 = Instant::now();
                for _ in 0..n {
                    let next = top(&lg, 1)[0].0;
                    out.push(next);
                    lg = m.step(next)?.to_vec();
                }
                let td = t1.elapsed().as_secs_f64();
                let s1 = m.expert_stats();
                println!("prompt {plen} tokens in {tp:.1} s ({:.1} tok/s); decode {n} tokens in {td:.2} s = {:.2} tok/s ({:.2} ms/token)", plen as f64 / tp, n as f64 / td, td * 1e3 / n as f64);
                if let (Some(a), Some(b)) = (s0, s1) {
                    println!("experts: {} resident; CPU picks {:.1}/token, CPU busy {:.2} ms/token", b.0, (b.1 - a.1) as f64 / n as f64, (b.2 - a.2) * 1e3 / n as f64);
                }
                println!("generated: {out:?}");
            }
            if let Some(rt) = &qo.mtp {
                use luma::qwen::spec::{SpecCfg, generate};
                use luma::qwen_mtp::{DEFAULT_WINDOW, DraftVocab, Picker, QwenMtp, Sampling};
                let dv = match &qo.mtp_draft_vocab {
                    Some(v) => DraftVocab::load(v)?,
                    None => DraftVocab::full(m.c.vocab),
                };
                let mut mtp = if rt == std::path::Path::new("embedded") {
                    QwenMtp::load_embedded(&m.g, &gg, dv, DEFAULT_WINDOW)?
                } else {
                    QwenMtp::load(&m.g, rt, &gg, dv, DEFAULT_WINDOW)?
                };
                eprintln!("mtp loaded ({:.1} MB VRAM, vocab {})", mtp.vram_bytes() as f64 / 1e6, mtp.vocab().len());
                mtp.warm(&m.g)?;
                let picker = Picker::new(&m.g, 8)?;
                // QW_SPEC_CFG=server: the server's window rule (the cost rule with the fixed seed, prompt lookup)
                let cfg = if std::env::var("QW_SPEC_CFG").is_ok_and(|v| v == "server") { SpecCfg { lookup: true, ..SpecCfg::auto(&Sampling::greedy()) } } else { SpecCfg::default() };
                m.reset()?;
                let (spec_out, st) = generate(&mut m, Some(&mut mtp), &picker, &toks, n, &[], &Sampling::greedy(), &cfg)?;
                let same = mtp_only || spec_out == out;
                let first_diff = if mtp_only { None } else { out.iter().zip(&spec_out).position(|(a, b)| a != b) };
                let n_gen = spec_out.len();
                println!(
                    "mtp spec: prompt {plen} tok in {:.2} s ({:.1} tok/s); decode {n_gen} tok in {:.2} s = {:.2} tok/s ({:.2} ms/tok); rounds {} accept {:.2}/round ({:.1}% of {} drafted); identical to step(): {same} (first diff {first_diff:?})",
                    st.prompt_s,
                    plen as f64 / st.prompt_s,
                    st.decode_s,
                    n_gen as f64 / st.decode_s,
                    st.decode_s * 1e3 / n_gen.max(1) as f64,
                    st.rounds,
                    st.accepted as f64 / st.rounds.max(1) as f64,
                    if st.drafted > 0 { 100.0 * st.accepted as f64 / st.drafted as f64 } else { 0.0 },
                    st.drafted,
                );
                if mtp_only {
                    println!("generated: {spec_out:?}");
                }
            }
            if let Ok(dp) = std::env::var("QW_DFLASH") {
                // [qwen35b-dflash2] QW_DFLASH=PATH: the same greedy tokens with DFlash2 drafts through spec's rounds,
                // checked against step()'s: the window rule as the MTP run's (QW_SPEC_CFG), or QW_DF2_MINP: the leading
                // drafts of selector probability >= it
                use luma::qwen::dflash2::DFlash2;
                use luma::qwen::spec::{SpecCfg, generate_stream};
                use luma::qwen_mtp::{Picker, Sampling};
                // QW_DF2_VOCAB=FILE: the head's rows of a draft vocabulary (an --mtp-draft-vocab file) only
                let dv = match std::env::var("QW_DF2_VOCAB") {
                    Ok(v) => Some(luma::qwen_mtp::DraftVocab::load(std::path::Path::new(&v))?.ids),
                    Err(_) => None,
                };
                if let Some(ids) = &dv {
                    m.set_draft_head(ids)?;
                }
                let mut df = DFlash2::load(&m, std::path::Path::new(&dp), m.c.vocab, luma::qwen::gpu::MAXT, dv.as_deref())?;
                eprintln!("dflash2 loaded ({:.1} MB VRAM)", df.vram_bytes() as f64 / 1e6);
                // QW_DF2_DUMP=FILE: every draft's anchor, position, tokens and probabilities' bits (DFlash2::dump)
                if let Ok(f) = std::env::var("QW_DF2_DUMP") {
                    df.dump = Some(std::io::BufWriter::new(std::fs::File::create(&f)?));
                }
                m.set_dflash_taps(df.taps_v.ptr, df.taps_p.ptr)?;
                m.reset()?;
                m.warm()?;
                let picker = Picker::new(&m.g, luma::qwen::gpu::MAXT)?;
                let s = Sampling::greedy();
                let mut cfg = if std::env::var("QW_SPEC_CFG").is_ok_and(|v| v == "server") { SpecCfg { lookup: true, ..SpecCfg::auto(&s) } } else { SpecCfg::default() };
                cfg.cost_seed[0] = SpecCfg::DF2_COST_SEED;
                if let Some(mp) = std::env::var("QW_DF2_MINP").ok().and_then(|v| v.parse::<f32>().ok()) {
                    (cfg.cost, cfg.min_p) = (false, mp);
                }
                m.reset()?;
                let mut dout = Vec::with_capacity(n);
                let st = generate_stream(&mut m, None, Some(&mut df), &picker, &toks, n, &s, &cfg, &mut |_, _| Ok(true), &mut |_| Ok(()), &mut |tok| {
                    dout.push(tok);
                    dout.len() < n
                })?;
                let same = mtp_only || dout == out;
                let first_diff = if mtp_only { None } else { out.iter().zip(&dout).position(|(a, b)| a != b) };
                let r = st.rounds.max(1) as f64;
                println!(
                    "dflash2 ({}): prompt {plen} tok in {:.2} s; decode {} tok in {:.2} s = {:.2} tok/s; rounds {} accept {:.2}/round (AL {:.2}, {:.1}% of {} verified); lookup rounds {}; draft {:.3} ms/round, verify + pick {:.3} ms/round; identical to step(): {same} (first diff {first_diff:?})",
                    if cfg.cost { "cost rule".to_string() } else { format!("min_p {}", cfg.min_p) },
                    st.prompt_s,
                    dout.len(),
                    st.decode_s,
                    dout.len() as f64 / st.decode_s,
                    st.rounds,
                    st.accepted as f64 / r,
                    (st.accepted + st.rounds) as f64 / r,
                    100.0 * st.accepted as f64 / st.verified.max(1) as f64,
                    st.verified,
                    st.lookup_rounds,
                    st.draft_s * 1e3 / r,
                    st.verify_s * 1e3 / r,
                );
                // per window size: rounds, accepted drafts per round, verify + pick ms
                let per: Vec<String> = (1..9).filter(|&w| st.windows[w] > 0).map(|w| format!("T{w} {} x {:.2} acc {:.2} ms", st.windows[w], st.win_acc[w] as f64 / st.windows[w] as f64, st.win_verify_s[w] * 1e3 / st.windows[w] as f64)).collect();
                println!("dflash2 windows: {}", per.join(", "));
                if mtp_only {
                    println!("generated: {dout:?}");
                }
            }
            if verify_t > 0 {
                // row-wise check of one window against step()
                let v = m.c.vocab;
                let vat: usize = std::env::var("QW_VERIFY_AT").ok().and_then(|s| s.parse().ok()).unwrap_or(0);
                anyhow::ensure!(vat + verify_t <= toks.len(), "--verify-t {verify_t} at QW_VERIFY_AT {vat}: past the prompt's {} tokens", toks.len());
                let wtoks = &toks[vat..vat + verify_t];
                m.reset()?;
                for &t in &toks[..vat] {
                    m.step(t)?;
                }
                let mut want = vec![];
                for &t in wtoks {
                    want.push(m.step(t)?.to_vec());
                }
                let res_want = m.g.download::<f32>(m.final_res(), 4 * m.c.dim)?;
                let st_want: Vec<Vec<f32>> = m.state_regions().iter().map(|&(p, n)| m.g.download::<f32>(p, n / 4)).collect::<Result<_>>()?;
                m.reset()?;
                if std::env::var("QW_PREFIX_WIN").is_ok() {
                    for ch in toks[..vat].chunks(verify_t) {
                        m.verify(ch)?;
                        m.commit(ch.len())?;
                    }
                } else {
                    for &t in &toks[..vat] {
                        m.step(t)?;
                    }
                }
                m.verify(wtoks)?;
                {
                    let got = m.g.download::<f32>(m.final_res() + ((verify_t - 1) * 4 * m.c.dim * 4) as u64, 4 * m.c.dim)?;
                    let d = res_want.iter().zip(&got).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                    println!("final residual of the last row: max |d| vs step {d:.3e}");
                }
                for (r, w) in want.iter().enumerate() {
                    let got = m.g.download::<f32>(m.logits_dev() + (r * v * 4) as u64, v)?;
                    let d = w.iter().zip(&got).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                    println!("verify row {r}: max |dlogit| vs step {d:.4}, argmax {} vs {}", top(&got, 1)[0].0, top(w, 1)[0].0);
                }
                // the window's states once committed and folded in (verify keeps GDN windows pending)
                m.commit(verify_t)?;
                m.settle()?;
                {
                    for (i, (&(p, n), w)) in m.state_regions().iter().zip(&st_want).enumerate() {
                        let got = m.g.download::<f32>(p, n / 4)?;
                        let mx = w.iter().fold(0f32, |a, b| a.max(b.abs()));
                        let d = w.iter().zip(&got).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                        if d > 0.0 {
                            println!("state region {i} ({n} B): max |d| {d:.3e} (max |x| {mx:.3e})");
                        }
                    }
                }
                m.reset()?;
                let t1 = Instant::now();
                for ch in toks.chunks(verify_t) {
                    m.verify(ch)?;
                    m.commit(ch.len())?;
                }
                let v = m.c.vocab;
                let last = |m: &luma::qwen::gpu::QwenGpu, row: usize| -> Result<Vec<f32>> { Ok(m.g.download::<f32>(m.logits_dev() + (row * v * 4) as u64, v)?) };
                let rows = toks.len().div_ceil(verify_t);
                let tail = toks.len() - (rows - 1) * verify_t;
                let mut lg = last(&m, tail - 1)?;
                let tp = t1.elapsed().as_secs_f64();
                let t2 = Instant::now();
                let mut out2 = vec![];
                for _ in 0..n {
                    let next = top(&lg, 1)[0].0;
                    out2.push(next);
                    // a window of the token plus junk (copies of earlier tokens), keep only the first
                    let win: Vec<u32> = (0..verify_t).map(|j| if j == 0 { next } else { toks[j % toks.len()] }).collect();
                    m.verify(&win)?;
                    m.commit(1)?;
                    lg = last(&m, 0)?;
                }
                let td = t2.elapsed().as_secs_f64();
                let same = out2 == out;
                let first_diff = out.iter().zip(&out2).position(|(a, b)| a != b);
                println!("verify T={verify_t}: prompt {:.1} tok/s, decode (T-token windows, commit 1) {:.2} ms/window; greedy tokens identical to step(): {same} (first difference at {first_diff:?})", plen as f64 / tp, td * 1e3 / n as f64);
            }
        }
        Cmd::VisionExtract { checkpoint, out } => {
            let idx: serde_json::Value = serde_json::from_slice(&std::fs::read(checkpoint.join("model.safetensors.index.json"))?)?;
            let wm = idx["weight_map"].as_object().ok_or_else(|| anyhow::anyhow!("{}: no weight_map in model.safetensors.index.json", checkpoint.display()))?;
            let mut names: Vec<String> = wm.keys()
                .filter(|k| k.starts_with("vision.") || k.starts_with("aligner.") || k.starts_with("image_")).cloned().collect();
            names.sort();
            anyhow::ensure!(!names.is_empty(), "no vision tensors in {}", checkpoint.display());
            let want: Vec<&str> = names.iter().map(|s| s.as_str()).collect();
            let st = luma::safetensors::SafeTensors::open(&checkpoint, &want)?;
            let (mut hdr, mut off) = (serde_json::Map::new(), 0usize);
            for n in &names {
                let t = st.get(n)?;
                let len = t.end - t.start;
                hdr.insert(n.clone(), serde_json::json!({"dtype": t.dtype, "shape": t.shape, "data_offsets": [off, off + len]}));
                off += len;
            }
            hdr.insert("__metadata__".into(), serde_json::json!({"format": "pt", "source": "deepseek-ai/DeepSeek-V4.1-Flash-1017"}));
            let mut h = serde_json::to_vec(&serde_json::Value::Object(hdr))?;
            while h.len() % 8 != 0 {
                h.push(b' ');
            }
            use std::io::Write;
            let mut w = std::io::BufWriter::new(std::fs::File::create(&out)?);
            w.write_all(&(h.len() as u64).to_le_bytes())?;
            w.write_all(&h)?;
            for n in &names {
                w.write_all(st.bytes(st.get(n)?))?;
            }
            w.flush()?;
            println!("{}: {} tensors, {:.2} GB", out.display(), names.len(), off as f64 / 1e9);
        }
        #[cfg(feature = "cuda")]
        Cmd::VisionCheck { vision, image, out } => {
            let g = luma::gpu::Gpu::new(0)?;
            let mut k = std::collections::HashMap::new();
            for &n in luma::gpumodel::KERNELS {
                k.insert(n, g.kernel(n)?);
            }
            let t0 = Instant::now();
            let vw = luma::gpumodel::VisionWeights::load(&vision)?;
            eprintln!("vision weights in {:.1} s", t0.elapsed().as_secs_f64());
            let t1 = Instant::now();
            let im = luma::vision::load(&std::fs::read(&image)?, 0)?;
            eprintln!(
                "image: vit {}x{} llm {}x{}, span {} tokens; decoded + patchified in {:.0} ms",
                im.n_vit_h, im.n_vit_w, im.n_llm_h, im.n_llm_w, im.len(), t1.elapsed().as_secs_f64() * 1e3
            );
            for pass in 0..2 {
                let t = Instant::now();
                let rows = luma::gpumodel::encode_image(&g, &k, &vw, &im)?;
                eprintln!("pass {pass}: {}x{} patches -> {} tokens in {:.0} ms", im.n_vit_h, im.n_vit_w, im.len(), t.elapsed().as_secs_f64() * 1e3);
                if pass == 1 {
                    std::fs::write(&out, rows.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
                }
            }
        }
    }
    Ok(())
}
