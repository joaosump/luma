//! luma-server: the Luma engine's OpenAI / Anthropic compatible API server, for DeepSeek V4.1 Flash and (a `qwen4exp`
//! GGUF as `--model`, or `--family qwen`) Qwen3.8-Flash-Next.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use anyhow::{Result, anyhow};
use clap::Parser;
use luma::server::mock::{MockEngine, MockMode};
use luma::server::qwen::Qwen;
use luma::server::qwen::vision::{Process, ProcessArgs, Vision};
use luma::server::{AppState, EngineHandle, ServerConfig};
use tokenizers::Tokenizer;

#[derive(Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
enum Family {
    /// Qwen3.8 when --model is a GGUF whose general.architecture is qwen4exp, else DeepSeek V4.1
    Auto,
    Deepseek,
    Qwen,
}

#[derive(Parser)]
#[command(
    name = "luma-server",
    version = luma::BUILD,
    about = "Luma: an OpenAI and Anthropic compatible API server for DeepSeek V4.1 Flash, Qwen4-35B-A3B and \
             Qwen3.8-Flash-Next",
    after_help = "Placement and tuning variables (LUMA_*, QW_*) are described in docs/settings.md. The server's dashboard \
                  is at /, a chat playground at /playground."
)]
struct Cli {
    /// The model: a GGUF file (the first shard of a split GGUF) or a Hugging Face checkpoint directory
    #[arg(long, help_heading = "Model")]
    model: Option<PathBuf>,
    /// Model family: chat template, tokenizer and output parser
    #[arg(long, value_enum, default_value_t = Family::Auto, help_heading = "Model")]
    family: Family,
    /// DeepSeek V4.1's tokenizer.json (Qwen3.8 reads its tokenizer from the GGUF)
    #[arg(long, help_heading = "Model")]
    tokenizer: Option<PathBuf>,
    /// Qwen3.8: a Jinja chat template to use instead of the GGUF's tokenizer.chat_template
    #[arg(long, help_heading = "Model")]
    chat_template: Option<PathBuf>,
    /// The model id /v1/models reports [default: deepseek-v4.1-flash; Qwen3.8: qwen3.8-flash-next]
    #[arg(long, help_heading = "Model")]
    model_name: Option<String>,
    /// Context window in tokens: the prompt plus the generated tokens
    #[arg(long, default_value_t = 32768, help_heading = "Model")]
    ctx: usize,
    /// Address to listen on
    #[arg(long, default_value = "127.0.0.1", help_heading = "Server")]
    host: String,
    /// Port to listen on
    #[arg(long, default_value_t = 8090, help_heading = "Server")]
    port: u16,
    /// Output cap of a request that sets no max_tokens (DeepSeek V4.1; a Qwen3.8 request without one may use the rest
    /// of the context)
    #[arg(long, default_value_t = 8192, help_heading = "Sampling defaults")]
    max_tokens: usize,
    /// Temperature of a request that sets none [default: 1.0]
    #[arg(long, help_heading = "Sampling defaults")]
    temperature: Option<f32>,
    /// top_p of a request that sets none [default: 1.0; Qwen3.8: 0.95]
    #[arg(long, help_heading = "Sampling defaults")]
    top_p: Option<f32>,
    /// top_k of a request that sets none, 0 = off [default: off; Qwen3.8: 20, at most 64, off meaning 64]
    #[arg(long, help_heading = "Sampling defaults")]
    top_k: Option<usize>,
    /// Logit penalty on hesitation tokens ("Wait", "But", "Alternatively", ...) while reasoning, 0 = off; a request's
    /// `hesitation_penalty` field overrides it
    #[arg(long, default_value_t = 0.0, help_heading = "Sampling defaults")]
    hesitation_penalty: f32,
    /// The Engram tables: the official checkpoint's directory (FP8 rows) or a GGUF Engram table
    #[arg(long, help_heading = "DeepSeek V4.1 Flash")]
    engram: Option<PathBuf>,
    /// Expert ranking (rank.json from calibration): the most routed experts take the fastest tiers
    #[arg(long, help_heading = "DeepSeek V4.1 Flash")]
    rank: Option<std::path::PathBuf>,
    /// GPU memory for experts on the first GPU, in GB; negative: all free memory but that much
    #[arg(long, default_value_t = 0.0, allow_negative_numbers = true, help_heading = "DeepSeek V4.1 Flash")]
    gpu0_gb: f64,
    /// GPU memory for experts on a second GPU, in GB; negative: all free memory but that much
    #[arg(long, default_value_t = 0.0, allow_negative_numbers = true, help_heading = "DeepSeek V4.1 Flash")]
    gpu1_gb: f64,
    /// Pinned RAM arena for experts the CPU computes, in GB; experts in neither tier are read from the model file
    #[arg(long, default_value_t = 0.0, help_heading = "DeepSeek V4.1 Flash")]
    arena_gb: f64,
    /// Prefill chunk, in tokens
    #[arg(long, default_value_t = 4096, help_heading = "DeepSeek V4.1 Flash")]
    chunk: usize,
    /// Requests decoded at the same time, each in its own KV slot; 1 = one at a time, the rest queued
    #[arg(long, default_value_t = 1, help_heading = "DeepSeek V4.1 Flash")]
    slots: usize,
    /// Expert deferral (also LUMA_DEFER=R): in decode, the CPU's experts the router ranked R or lower (0 = best) enter
    /// the residual one layer later. Changes outputs; off unless set
    #[arg(long, help_heading = "DeepSeek V4.1 Flash")]
    defer_rank: Option<usize>,
    /// Vision weights (`vision.safetensors`, or the official checkpoint directory) for image input [default:
    /// `vision.safetensors` beside the model, when present]
    #[arg(long, help_heading = "DeepSeek V4.1 Flash")]
    vision: Option<PathBuf>,
    /// Text only: no vision weights, even with `vision.safetensors` beside the model
    #[arg(long, help_heading = "DeepSeek V4.1 Flash")]
    no_vision: bool,
    /// GPU memory for resident routed experts, in GB; the rest run on the CPU
    #[arg(long, default_value_t = 15.0, help_heading = "Qwen3.8-Flash-Next")]
    expert_gb: f64,
    /// Expert ranking for the GPU store (an STRP expert-profile.bin) [default: layer-major order]
    #[arg(long, help_heading = "Qwen3.8-Flash-Next")]
    expert_profile: Option<PathBuf>,
    /// CPU expert threads (also the prefill's CPU share)
    #[arg(long, default_value_t = 8, help_heading = "Qwen3.8-Flash-Next")]
    cpu_threads: usize,
    /// Threads of the load's parallel copies and of the rayon pool
    #[arg(long, default_value_t = 8, help_heading = "Qwen3.8-Flash-Next")]
    load_threads: usize,
    /// Exact experts: all zero-copy from pinned RAM, f32 activations, no CPU experts (the reference path)
    #[arg(long, help_heading = "Qwen3.8-Flash-Next")]
    exact: bool,
    /// int8 KV cache (row scales) instead of f16: half the memory
    #[arg(long, help_heading = "Qwen3.8-Flash-Next")]
    kv_int8: bool,
    /// Launch decode kernel by kernel instead of one CUDA graph per token
    #[arg(long, help_heading = "Qwen3.8-Flash-Next")]
    no_graphs: bool,
    /// Prefix-cache state snapshots kept in pinned host memory (~118 MB each; 0 = only the live state): one per
    /// conversation turn, so this many turns, of any conversations, can resume
    #[arg(long, default_value_t = 16, help_heading = "Qwen3.8-Flash-Next")]
    snapshots: usize,
    /// Pinned host memory for parked conversations, in GB: attention-cache rows (~17 KB a position) another
    /// conversation would overwrite move here and come back when it resumes (0 = dropped)
    #[arg(long, default_value_t = 8.0, help_heading = "Qwen3.8-Flash-Next")]
    park_gb: f64,
    /// Elastic attention caches: the positions always mapped; the rest of their GPU memory holds experts until a
    /// request needs the cells (0 = caches fixed at --ctx)
    #[arg(long, default_value_t = 16384, help_heading = "Qwen3.8-Flash-Next")]
    kv_floor: usize,
    /// MTP draft layer for speculative decoding (a directory in Strata's mtp/rt format); needs --mtp-draft-vocab
    #[arg(long, help_heading = "Qwen3.8-Flash-Next")]
    mtp: Option<PathBuf>,
    /// The MTP draft vocabulary (Strata's draft_vocab_*.bin format)
    #[arg(long, help_heading = "Qwen3.8-Flash-Next")]
    mtp_draft_vocab: Option<PathBuf>,
    /// [qwen35b-dflash2] A DFlash2 drafter (its model.safetensors or directory, e.g. RadixArk/Qwen4-35B-A3B-Dflash2)
    /// instead of --mtp
    #[arg(long, help_heading = "Qwen3.8-Flash-Next")]
    dflash: Option<PathBuf>,
    /// Adaptive expert tier: qwen::tier::TierCfg's fields joined by '/' (e.g. 4/8/384/0/0.7/1/1.5/256/128/0/1)
    /// [default: the store as loaded]
    #[arg(long, help_heading = "Qwen3.8-Flash-Next")]
    tier: Option<String>,
    /// Separate PLE / Engram GGUF shard (`per_layer_token_embd.weight`), overriding the split model's final shard
    #[arg(long, help_heading = "Qwen3.8-Flash-Next")]
    ple: Option<PathBuf>,
    /// The vision encoder's mmproj GGUF (e.g. mmproj-BF16.gguf): enables image input, run by --vision-encoder
    #[arg(long, help_heading = "Images (Qwen3.8-Flash-Next)")]
    mmproj: Option<PathBuf>,
    /// The vision encoder executable (Strata's `strata-vision`), started before the model loads
    #[arg(long, help_heading = "Images (Qwen3.8-Flash-Next)")]
    vision_encoder: Option<PathBuf>,
    /// Image tokens one picture may become, 0 = no limit [default: 1024; with --vision-cpu: 300]
    #[arg(long, help_heading = "Images (Qwen3.8-Flash-Next)")]
    vision_max_tokens: Option<usize>,
    /// Run the vision encoder on the CPU
    #[arg(long, help_heading = "Images (Qwen3.8-Flash-Next)")]
    vision_cpu: bool,
    /// CUDA_VISIBLE_DEVICES for the vision encoder's process, so it can run on another GPU than the model (the
    /// numbering follows the server's CUDA_DEVICE_ORDER) [default: the server's own]
    #[arg(long, help_heading = "Images (Qwen3.8-Flash-Next)")]
    vision_devices: Option<String>,
    /// Serve a deterministic mock engine instead of the model (no GPU needed): scripted replies. The family's
    /// tokenizer is still read: --tokenizer for DeepSeek V4.1, the GGUF given as --model for Qwen3.8
    #[arg(long, help_heading = "Testing")]
    mock: bool,
    /// Mock: echo the prompt's tokens instead of the scripted replies
    #[arg(long, help_heading = "Testing")]
    mock_echo: bool,
    /// Mock: delay per generated token, in ms
    #[arg(long, default_value_t = 0, help_heading = "Testing")]
    mock_delay_ms: u64,
}

#[tokio::main]
async fn main() -> Result<()> {
    guard_terminal();
    let r = run().await;
    if let Err(e) = &r {
        eprintln!("Error: {e:?}");
    }
    drain_terminal();
    if r.is_err() {
        std::process::exit(1);
    }
    Ok(())
}

async fn run() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()))
        .init();
    let mut cli = Cli::parse();
    tracing::info!("Luma {}", luma::BUILD);
    if let Some(r) = cli.defer_rank {
        // read once (handoff::defer) when the model starts, single-threaded here
        unsafe { std::env::set_var("LUMA_DEFER", r.to_string()) };
    }
    if cli.no_vision {
        cli.vision = None;
    } else if cli.vision.is_none() {
        // vision.safetensors next to the model (the quant repo ships it beside the shards)
        let dir = cli.model.as_ref().and_then(|m| if m.is_dir() { Some(m.clone()) } else { m.parent().map(|p| p.to_path_buf()) });
        cli.vision = dir.map(|d| d.join("vision.safetensors")).filter(|p| p.is_file());
    }
    if let Some(v) = &cli.vision {
        tracing::info!("vision: {}", v.display());
    }
    let qwen = match cli.family {
        Family::Deepseek => None,
        Family::Qwen => Some(cli.model.clone().ok_or_else(|| anyhow!("--family qwen needs --model <the qwen4exp GGUF>"))?),
        Family::Auto => cli.model.clone().filter(|m| {
            m.is_file() && luma::server::qwen::gguf_architecture(m).is_ok_and(|a| a == luma::server::qwen::ARCH)
        }),
    };
    if cli.mmproj.is_none() && (cli.vision_encoder.is_some() || cli.vision_max_tokens.is_some() || cli.vision_cpu || cli.vision_devices.is_some()) {
        anyhow::bail!("--vision-encoder, --vision-max-tokens, --vision-cpu and --vision-devices go with --mmproj");
    }
    install_signal_handlers();
    let qwen = match qwen {
        Some(m) => {
            let mut q = Qwen::from_gguf(&m, cli.chat_template.as_deref())?;
            tracing::info!("Qwen (qwen4exp, n_embd={}): tokenizer and chat template from {}", q.n_embd, m.display());
            if let Some(mmproj) = &cli.mmproj {
                // started, and READY, before the engine thread loads the model: the encoder's GPU memory is taken
                // first, and the engine sizes its caches from what is left
                let n_embd = q.n_embd;
                q = q.with_vision(vision_encoder(&cli, &m, mmproj, n_embd)?)?;
            }
            Some(Arc::new(q))
        }
        None if cli.mmproj.is_some() => anyhow::bail!("--mmproj is for the Qwen3.8 family (a qwen4exp --model)"),
        None => None,
    };
    if SIGNALS.load(Ordering::SeqCst) > 0 {
        tracing::info!("interrupted before model load: stopping");
        if let Some(v) = qwen.as_ref().and_then(|q| q.vision.as_ref()) {
            v.shutdown();
        } else {
            kill_vision_child();
        }
        drain_terminal();
        return Ok(());
    }
    if qwen.is_some() && cli.hesitation_penalty != 0.0 {
        eprintln!("warning: --hesitation-penalty ({}) is not supported by Qwen3.8-Flash-Next and will be ignored", cli.hesitation_penalty);
    }
    // a flag of the other family has no effect: said once at startup rather than served as if it had (the defaults
    // are not flagged)
    let ignored: Vec<&str> = if qwen.is_some() {
        [
            ("--engram", cli.engram.is_some()),
            ("--rank", cli.rank.is_some()),
            ("--gpu0-gb", cli.gpu0_gb != 0.0),
            ("--gpu1-gb", cli.gpu1_gb != 0.0),
            ("--arena-gb", cli.arena_gb != 0.0),
            ("--chunk", cli.chunk != 4096),
            ("--slots", cli.slots != 1),
            ("--defer-rank", cli.defer_rank.is_some()),
            ("--tokenizer", cli.tokenizer.is_some()),
            ("--hesitation-penalty", cli.hesitation_penalty != 0.0),
        ]
        .into_iter()
        .filter_map(|(f, set)| set.then_some(f))
        .collect()
    } else {
        [
            ("--expert-gb", cli.expert_gb != 15.0),
            ("--expert-profile", cli.expert_profile.is_some()),
            ("--cpu-threads", cli.cpu_threads != 8),
            ("--load-threads", cli.load_threads != 8),
            ("--exact", cli.exact),
            ("--kv-int8", cli.kv_int8),
            ("--no-graphs", cli.no_graphs),
            ("--snapshots", cli.snapshots != 16),
            ("--park-gb", cli.park_gb != 8.0),
            ("--kv-floor", cli.kv_floor != 16384),
            ("--mtp", cli.mtp.is_some()),
            ("--mtp-draft-vocab", cli.mtp_draft_vocab.is_some()),
            ("--dflash", cli.dflash.is_some()),
            ("--tier", cli.tier.is_some()),
            ("--ple", cli.ple.is_some()),
            ("--chat-template", cli.chat_template.is_some()),
        ]
        .into_iter()
        .filter_map(|(f, set)| set.then_some(f))
        .collect()
    };
    if !ignored.is_empty() {
        tracing::warn!("{} not used by the {} engine", ignored.join(", "), if qwen.is_some() { "Qwen3.8-Flash-Next" } else { "DeepSeek V4.1" });
    }
    let tok = match (&qwen, &cli.tokenizer) {
        (Some(q), _) => q.tok.hf.clone(),
        (None, Some(t)) => Arc::new(Tokenizer::from_file(t).map_err(|e| anyhow!("{}: {e}", t.display()))?),
        (None, None) => anyhow::bail!("--tokenizer is required for DeepSeek V4.1"),
    };
    // the engine loads on its thread while the listener is already bound: requests get 503 + Retry-After
    // and /health `loading` until it is ready
    let engine = if cli.mock {
        let mode = match (cli.mock_echo, qwen.is_some()) {
            (true, _) => MockMode::Echo,
            (false, true) => MockMode::ScriptedQwen,
            (false, false) => MockMode::Scripted,
        };
        let (tok, delay) = (tok.clone(), cli.mock_delay_ms);
        EngineHandle::spawn_loading(1, move |_| {
            let mut m = MockEngine::new(tok, mode);
            m.delay = Duration::from_millis(delay);
            Ok(Box::new(m) as Box<dyn luma::server::Engine>)
        })?
    } else if let Some(q) = &qwen {
        qwen_engine(&cli, q)?
    } else {
        real(&cli, &tok)?
    };
    let is_qwen = qwen.is_some();
    let is_qwen4 = qwen.as_ref().is_some_and(|q| q.template.is_qwen4());
    let cfg = ServerConfig {
        model_name: cli.model_name.clone().unwrap_or_else(|| {
            if is_qwen4 {
                "qwen4-35b-a3b"
            } else if is_qwen {
                "qwen3.8-flash-next"
            } else {
                "deepseek-v4.1-flash"
            }
            .into()
        }),
        ctx: cli.ctx,
        default_max_tokens: cli.max_tokens,
        default_temperature: cli.temperature.unwrap_or(1.0),
        default_top_p: cli.top_p.unwrap_or(if is_qwen { 0.95 } else { 1.0 }),
        default_top_k: cli.top_k.unwrap_or(if is_qwen { 20 } else { 0 }),
        hesitation_penalty: cli.hesitation_penalty,
        vision: cli.vision.is_some() && !cli.mock && !is_qwen,
        ..ServerConfig::default()
    };
    // after the drain the vision encoder is told to QUIT and its directory removed
    let vision = qwen.clone().filter(|q| q.vision.is_some());
    let st = match qwen {
        Some(q) => AppState::new_qwen(engine.clone(), q, cfg)?,
        None => AppState::new(engine.clone(), tok, cfg)?,
    };
    let listener = tokio::net::TcpListener::bind((cli.host.as_str(), cli.port)).await?;
    let addr = listener.local_addr()?;
    tracing::info!(
        "listening on http://{addr}: {}{}",
        if is_qwen4 { "Qwen4-35B-A3B" } else if is_qwen { "Qwen3.8-Flash-Next" } else { "DeepSeek V4.1 Flash" },
        if cli.mock { " (mock engine)" } else { "" }
    );
    // the live dashboard; a wildcard bind is shown under the host name, which other machines resolve
    let hostname = std::fs::read_to_string("/proc/sys/kernel/hostname").map(|h| h.trim().to_string()).ok().filter(|h| !h.is_empty());
    let host = match hostname {
        Some(h) if addr.ip().is_unspecified() => format!("{h}:{}", addr.port()),
        _ => addr.to_string(),
    };
    tracing::info!("dashboard: http://{host}/");
    // a model that fails to load ends the process, as it did before the early bind, and so does an engine that fails
    // while serving (a panic): a second after, for the request it ran in to get its error event
    let h = engine.clone();
    tokio::spawn(async move {
        let t = std::time::Instant::now();
        let hr = h.clone();
        match tokio::task::spawn_blocking(move || hr.wait_ready()).await {
            Ok(Ok(())) => tracing::info!(secs = t.elapsed().as_secs(), "engine ready"),
            Ok(Err(e)) => {
                tracing::error!("{e:#}");
                drain_terminal();
                std::process::exit(1);
            }
            Err(e) => {
                tracing::error!("engine wait: {e}");
                drain_terminal();
                std::process::exit(1);
            }
        }
        let after = tokio::task::spawn_blocking(move || {
            h.wait_stopped();
            h.life.state()
        });
        if let Ok(luma::server::engine::LifeState::Failed(e)) = after.await {
            tracing::error!("{e}: exiting");
            tokio::time::sleep(Duration::from_secs(1)).await;
            drain_terminal();
            std::process::exit(1);
        }
    });
    // SIGTERM / SIGINT: stop admitting (503), let the running request finish for up to LUMA_DRAIN_S
    // (default 30) seconds, then the engine parks its live conversation and flushes the conversation cache to disk
    // (LUMA_KV_DISK_DIR) before the process exits. A second signal exits at once.
    let drain = Duration::from_secs_f64(std::env::var("LUMA_DRAIN_S").ok().and_then(|v| v.parse::<f64>().ok()).unwrap_or(30.0).max(0.0));
    let eh = engine.clone();
    let shutdown = async move {
        while SIGNALS.load(Ordering::SeqCst) == 0 {
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        tracing::info!(drain_s = drain.as_secs_f64(), pending = eh.pending(), "shutting down: draining");
        eh.life.drain(drain);
    };
    let served = luma::server::serve_until(listener, st, shutdown);
    // open connections past the deadline (a client that stopped reading) do not hold the exit back for long
    let overdue = async {
        while SIGNALS.load(Ordering::SeqCst) == 0 {
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        tokio::time::sleep(drain + Duration::from_secs(10)).await;
    };
    tokio::select! {
        r = served => r?,
        _ = overdue => tracing::warn!("connections still open after the drain deadline: closing them"),
    }
    if engine.life.state() == luma::server::engine::LifeState::Loading {
        tracing::info!("interrupted while loading: stopping immediately");
        if let Some(q) = vision {
            tracing::info!("stopping the vision encoder");
            q.vision.as_ref().expect("filtered").shutdown();
        } else {
            kill_vision_child();
        }
        drain_terminal();
        std::process::exit(0);
    }
    let h = engine.clone();
    let t = std::time::Instant::now();
    tokio::task::spawn_blocking(move || h.wait_stopped()).await?;
    tracing::info!(ms = t.elapsed().as_millis() as u64, "engine stopped");
    if let Some(q) = vision {
        tracing::info!("stopping the vision encoder");
        q.vision.as_ref().expect("filtered").shutdown();
    }
    Ok(())
}

/// The read end of the pipe that stands in for the terminal (`guard_terminal`).
static TERMINAL: std::sync::OnceLock<libc::c_int> = std::sync::OnceLock::new();
/// The copier holds bytes it has read and not yet written.
static COPYING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// A launcher may run a detached server on a pseudo-terminal whose other end its own process reads, and the
/// stop command's SIGTERM ends that process too. Every later write to stdout / stderr then failed (EIO), and tracing's
/// report of the failed write panicked inside the shutdown future: the server kept serving until SIGKILL, so the drain
/// never parked or flushed the conversation cache. Terminal output now goes through a pipe whose copier thread drops
/// it once the terminal fails. Only a terminal is replaced; files and pipes keep their direct writes.
fn guard_terminal() {
    // SAFETY: plain fd syscalls on descriptors this function owns or that stdio owns for the process' lifetime
    unsafe {
        let tty: Vec<libc::c_int> = [1, 2].into_iter().filter(|&fd| libc::isatty(fd) == 1).collect();
        let Some(&first) = tty.first() else { return };
        let dev = |fd| {
            let mut st: libc::stat = std::mem::zeroed();
            libc::fstat(fd, &mut st);
            st.st_rdev
        };
        let out = libc::fcntl(first, libc::F_DUPFD_CLOEXEC, 3);
        let mut p = [0 as libc::c_int; 2];
        if out < 0 || libc::pipe2(p.as_mut_ptr(), libc::O_CLOEXEC) != 0 {
            return;
        }
        // the usual case: stdout and stderr are the same terminal and share the pipe; a second terminal stays direct
        for &fd in tty.iter().filter(|&&fd| dev(fd) == dev(first)) {
            libc::dup2(p[1], fd);
        }
        libc::close(p[1]);
        let r = p[0];
        let _ = TERMINAL.set(r);
        let copier = move || {
            let mut buf = vec![0u8; 1 << 16];
            let mut live = true;
            loop {
                let n = libc::read(r, buf.as_mut_ptr().cast(), buf.len());
                if n < 0 && std::io::Error::last_os_error().kind() == std::io::ErrorKind::Interrupted {
                    continue;
                }
                if n <= 0 {
                    break;
                }
                COPYING.store(true, Ordering::SeqCst);
                let mut off = 0usize;
                while live && off < n as usize {
                    let w = libc::write(out, buf[off..].as_ptr().cast(), n as usize - off);
                    if w >= 0 {
                        off += w as usize;
                    } else if std::io::Error::last_os_error().kind() != std::io::ErrorKind::Interrupted {
                        live = false;
                    }
                }
                COPYING.store(false, Ordering::SeqCst);
            }
        };
        let _ = std::thread::Builder::new().name("terminal".into()).spawn(copier);
    }
    let default = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        default(info);
        drain_terminal();
    }));
}

/// Before the process exits: up to 2 s for the copier to pass on what is already written.
fn drain_terminal() {
    let Some(&r) = TERMINAL.get() else { return };
    use std::io::Write;
    let _ = std::io::stdout().flush();
    let t = std::time::Instant::now();
    let mut idle = 0;
    while idle < 2 && t.elapsed() < Duration::from_secs(2) {
        let mut n: libc::c_int = 0;
        // SAFETY: FIONREAD on the pipe's read end, which stays open for the process' lifetime
        let pending = unsafe { libc::ioctl(r, libc::FIONREAD, &mut n) } == 0 && n > 0;
        idle = if pending || COPYING.load(Ordering::SeqCst) { 0 } else { idle + 1 };
        std::thread::sleep(Duration::from_millis(5));
    }
}

/// SIGTERM / SIGINT received so far (`on_signal`).
static SIGNALS: AtomicUsize = AtomicUsize::new(0);

fn kill_vision_child() {
    let pid = luma::server::qwen::vision::active_pid();
    if pid > 0 {
        // SAFETY: async-signal-safe syscall to stop the tracked vision child before exiting.
        unsafe { libc::kill(pid as libc::pid_t, libc::SIGTERM) };
    }
}

extern "C" fn on_signal(_: libc::c_int) {
    // async-signal-safe: an atomic add, and _exit on the second signal (stopping any vision child first)
    if SIGNALS.fetch_add(1, Ordering::SeqCst) > 0 {
        kill_vision_child();
        unsafe { libc::_exit(130) };
    }
}

/// SIGHUP: a drain like SIGTERM's, never the second signal that exits at once. Under such a launcher the
/// server runs on a pseudo-terminal below a shell: its stop sends SIGTERM to the process group, the shell exits,
/// and the terminal's hangup then sent SIGHUP, whose default action killed the server before its drain and flush.
extern "C" fn on_hangup(_: libc::c_int) {
    let _ = SIGNALS.compare_exchange(0, 1, Ordering::SeqCst, Ordering::SeqCst);
}

fn install_signal_handlers() {
    for (sig, f) in [(libc::SIGTERM, on_signal as extern "C" fn(libc::c_int)), (libc::SIGINT, on_signal), (libc::SIGHUP, on_hangup)] {
        // SAFETY: the handlers only touch an atomic and call _exit, both async-signal-safe
        let mut sa: libc::sigaction = unsafe { std::mem::zeroed() };
        sa.sa_sigaction = f as libc::sighandler_t;
        sa.sa_flags = libc::SA_RESTART;
        unsafe {
            libc::sigemptyset(&mut sa.sa_mask);
            libc::sigaction(sig, &sa, std::ptr::null_mut());
        }
    }
}

#[cfg(feature = "cuda")]
fn real(cli: &Cli, tok: &Tokenizer) -> Result<EngineHandle> {
    let args = luma::server::real::RealEngineArgs {
        model: cli.model.clone().ok_or_else(|| anyhow!("--model is required (or --mock)"))?,
        engram: cli.engram.clone(),
        ctx: cli.ctx,
        chunk: cli.chunk,
        gpu0_gb: cli.gpu0_gb,
        gpu1_gb: cli.gpu1_gb,
        arena_gb: cli.arena_gb,
        rank: cli.rank.clone(),
        vision: cli.vision.clone(),
        // prompt-cache checkpoints go before each turn
        turn_token: tok.token_to_id("<｜User｜>"),
        tokenizer: cli.tokenizer.clone().ok_or_else(|| anyhow!("--tokenizer is required for DeepSeek V4.1"))?,
        slots: cli.slots,
    };
    EngineHandle::spawn_loading(cli.slots.max(1), move |metrics| luma::server::real::real_engine(&args, metrics))
}

#[cfg(not(feature = "cuda"))]
fn real(_: &Cli, _: &Tokenizer) -> Result<EngineHandle> {
    anyhow::bail!("built without the cuda feature: only --mock is available")
}

/// The vision encoder of `--mmproj`, started (Strata's `strata-vision`, given the server's `--model`).
fn vision_encoder(cli: &Cli, model: &Path, mmproj: &Path, n_embd: usize) -> Result<Vision> {
    let exe = cli.vision_encoder.clone().ok_or_else(|| anyhow!("--mmproj needs --vision-encoder <the strata-vision executable>"))?;
    let max_tokens = cli.vision_max_tokens.unwrap_or(if cli.vision_cpu { 300 } else { 1024 });
    tracing::info!("vision: starting {} with {}{}", exe.display(), mmproj.display(), cli.vision_devices.as_ref().map_or(String::new(), |d| format!(" (CUDA_VISIBLE_DEVICES={d})")));
    let args = ProcessArgs { exe, mmproj: mmproj.to_path_buf(), model: model.to_path_buf(), gpu: !cli.vision_cpu, max_tokens, cuda_devices: cli.vision_devices.clone(), n_embd };
    Ok(Vision::with_dim(Box::new(Process::start(args)?), max_tokens, n_embd))
}

/// The Qwen3.8 (qwen4exp) engine for `--model <gguf>` without `--mock` (engine/src/qwen/serve.rs), built on the engine
/// thread while the listener is bound (as the DeepSeek engine). Its context is `--ctx` (KV cache size).
#[cfg(feature = "cuda")]
fn qwen_engine(cli: &Cli, qwen: &Qwen) -> Result<EngineHandle> {
    let gguf = cli.model.clone().ok_or_else(|| anyhow!("--model is required (or --mock)"))?;
    let o = luma::qwen::serve::ServeOpts {
        gpu: luma::qwen::gpu::Opts {
            max_ctx: cli.ctx,
            exact: cli.exact,
            expert_gb: cli.expert_gb,
            profile: cli.expert_profile.clone(),
            cpu_threads: cli.cpu_threads,
            graphs: !cli.no_graphs,
            kv_int8: cli.kv_int8,
            load_threads: cli.load_threads,
            kv_elastic: (cli.kv_floor > 0).then_some(cli.kv_floor),
            images: cli.mmproj.is_some(),
            // the tier registers the whole arena: the load fills it whole
            whole_arena: cli.tier.is_some(),
        },
        snapshots: cli.snapshots,
        park_bytes: (cli.park_gb * 1e9) as usize,
        mtp: match (&cli.mtp, &cli.mtp_draft_vocab, &cli.dflash) {
            (Some(_), _, Some(_)) => anyhow::bail!("--mtp and --dflash: one drafter"),
            (Some(rt), v, None) if rt == Path::new("embedded") => Some((rt.clone(), v.clone())),
            (Some(rt), Some(v), None) => Some((rt.clone(), Some(v.clone()))),
            (None, None, _) | (None, Some(_), Some(_)) => None,
            _ => anyhow::bail!("--mtp and --mtp-draft-vocab go together (except --mtp embedded)"),
        },
        // the draft vocabulary restricts the DFlash2 drafter's head as it does the MTP layer's
        dflash: cli.dflash.clone().map(|p| (p, cli.mtp_draft_vocab.clone())),
        tier: cli.tier.clone(),
        turn_start: qwen.tok.token_id("<|im_start|>"),
        ple: cli.ple.clone(),
    };
    let mmproj = cli.mmproj.clone();
    let chat_template = cli.chat_template.clone();
    if let Some(cfg) = luma::server::qwen_kvdisk::QwenDiskConfig::from_env() {
        let mode = match cfg.idle_wait {
            Some(d) => format!("{}s idle writeback", d.as_secs()),
            None => "shutdown-only".into(),
        };
        tracing::info!(
            dir = %cfg.dir.display(),
            budget_gb = format_args!("{:.1}", cfg.budget_bytes as f64 / 1e9),
            mode = %mode,
            "qwen4exp: persistent SSD conversation cache enabled (.qkc)"
        );
    }
    // the load's parallel copies (expert arena, weight repacks) run on rayon's global pool: --load-threads wide (an
    // all-core copy with the GPU busy tripped the box, 2026-11-08)
    rayon::ThreadPoolBuilder::new().num_threads(cli.load_threads.max(1)).build_global().map_err(|e| anyhow!("rayon pool: {e}"))?;
    EngineHandle::spawn_loading(1, move |metrics| {
        luma::qwen::serve::qwen_engine_with_inputs(&gguf, &o, mmproj.as_deref(), chat_template.as_deref(), metrics)
    })
}

#[cfg(not(feature = "cuda"))]
fn qwen_engine(_: &Cli, _: &Qwen) -> Result<EngineHandle> {
    anyhow::bail!("built without the cuda feature: only --mock is available")
}
