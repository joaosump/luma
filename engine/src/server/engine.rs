//! The engine abstraction and the single OS thread that runs it (GPU contexts are thread-bound).

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::sync::mpsc as std_mpsc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use deepseek_recipe::stream::state_machine::{OutputAction, ParsingOptions, StateMachine};
use tokenizers::Tokenizer;
use tokio::sync::mpsc;

use super::metrics::{Metrics, Record};
use super::sample::Picker;

#[derive(Debug, Clone)]
pub struct GenParams {
    pub max_new: usize,
    /// 0 = greedy
    pub temperature: f32,
    pub top_p: f32,
    /// keep the `top_k` most likely tokens before top-p (0 = off)
    pub top_k: usize,
    /// subtracted from the logit of every token this request has generated (0 = off)
    pub presence_penalty: f32,
    /// subtracted from the logit of every token this request has generated, scaled by its count (0 = off)
    pub frequency_penalty: f32,
    pub seed: Option<u64>,
    /// EOS and friends. The worker enforces these and `max_new` too, so an engine may ignore them.
    pub stop_token_ids: Vec<u32>,
    /// logit penalty on hesitation tokens while the model is reasoning (None = off)
    pub hesitation: Option<Hesitation>,
    /// LUMA_ABLATE on this request's prefill and decode (the request's `ablate`; None = LUMA_ABLATE_DEFAULT);
    /// ignored without LUMA_ABLATE
    pub ablate: Option<bool>,
    /// images in the prompt, in order (their spans already expanded in the prompt ids)
    pub images: Arc<Vec<crate::vision::ImageInput>>,
    /// OpenAI `logprobs` with `top_logprobs` alternatives (None = off): each token's log-probability
    /// under the raw logits, before any penalty or sampling (`Event::Logprobs`)
    pub logprobs: Option<usize>,
    /// llama.cpp's `return_progress`: `Event::Progress` while the prompt is prefilled
    pub progress: bool,
    /// [qwen4exp] the prompt's images, in order: each one's run of `<|image_pad|>` cells and the encoder's rows
    pub qwen_images: Arc<Vec<crate::qwen::image::QwenImage>>,
    /// a thinking budget's stop, enforced by the worker like `max_new`: after this many generated tokens unless this
    /// token (`</think>`) came first. The server wraps the thinking up there; a stop in the engine keeps its state at
    /// the reply as sent, where the wrap-up's request resumes (a cancel lands a few tokens later)
    pub think_stop: Option<(usize, u32)>,
    /// the request's text stops (None: it has none, or its handler matches them itself), enforced by the worker too: the
    /// reply ends at the token that completes one, not at whichever token the handler's cancel finds the engine at
    pub text_stop: Option<TextStop>,
}

/// The reply parser's settings, its stops among them, and the tokenizer its text comes from.
#[derive(Debug, Clone)]
pub struct TextStop {
    pub tok: Arc<Tokenizer>,
    pub parsing: ParsingOptions,
}

/// Matches a request's text stops as `StreamProcessor` does in the request handler: the same parser on the same pieces of
/// text, one token at a time.
struct StopMatcher {
    tok: Arc<Tokenizer>,
    parser: StateMachine,
    /// tokens that do not decode to whole characters yet
    ids: Vec<u32>,
}

impl StopMatcher {
    fn new(s: &TextStop) -> Self {
        Self { tok: s.tok.clone(), parser: StateMachine::new(s.parsing.clone()), ids: vec![] }
    }

    /// Whether `tok` completes a stop.
    fn feed(&mut self, tok: u32) -> bool {
        self.ids.push(tok);
        // (a decoder's failure is the handler's to report)
        let Ok(text) = self.tok.decode(&self.ids, false) else { return false };
        if text.is_empty() || text.ends_with('\u{FFFD}') {
            return false;
        }
        self.ids.clear();
        self.parser.feed(&text).iter().any(|s| s.action == OutputAction::StopSequence)
    }
}

/// Subtract `lambda` from the logits of `ids` until `close` (`</think>`) is generated.
#[derive(Debug, Clone)]
pub struct Hesitation {
    pub lambda: f32,
    pub ids: std::sync::Arc<Vec<u32>>,
    pub close: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Finish {
    Stop,
    Length,
    Cancelled,
}

/// What an engine knows about its last `generate` call. Unset timings fall back to the worker's wall clock
/// (prefill = until the first token, decode = the rest).
#[derive(Debug, Clone, Copy, Default)]
pub struct GenStats {
    pub prefill: Option<Duration>,
    pub decode: Option<Duration>,
    /// prompt tokens served from a KV/prefix cache
    pub cached_prompt_tokens: usize,
    /// CPU expert worker busy time during the decode (None: no worker), for the dashboard
    pub cpu_busy: Option<Duration>,
}

/// The worker's side of `Engine::generate`: what the engine reports while it serves a request.
pub trait Emit {
    /// The prompt is admitted, `cached` of its tokens taken from the conversation cache (before its prefill): the
    /// usage's cache hits (OpenAI `cached_tokens`, Anthropic `cache_read_input_tokens`).
    fn admitted(&mut self, cached: usize);
    /// Between two prefill chunks, `done` prompt tokens in the KV state: false = stop the prefill there (the client is
    /// gone and the next queued request does not continue this prompt past `done`, or the drain deadline passed).
    fn prefill_chunk(&mut self, done: usize) -> bool;
    /// `token` wants the logits each token was sampled from (logprobs).
    fn wants_logits(&self) -> bool;
    /// A generated token; false = stop generating (stop token, length, client gone). `raw`: the logits it
    /// was sampled from, before any penalty, when `wants_logits`.
    fn token(&mut self, tok: u32, raw: Option<&[f32]>) -> bool;
}

pub trait Engine: Send {
    /// Generate after `prompt`: `out.admitted` once the prompt's cache source is chosen, then
    /// `out.token(token)` per generated token; stop early when it returns false.
    fn generate(&mut self, prompt: &[u32], p: &GenParams, out: &mut dyn Emit) -> Result<Finish>;
    /// Timings/cache stats of the last `generate` call.
    fn last_stats(&self) -> GenStats {
        GenStats::default()
    }
    /// Sequences decoded at the same time. Above 1 the engine thread runs `serve_slots` on the `slot_*`
    /// calls instead of one `generate` per request.
    fn slots(&self) -> usize {
        1
    }
    /// The slot of `free` to start `prompt` in.
    fn slot_pick(&mut self, _prompt: &[u32], _p: &GenParams, free: &[usize]) -> usize {
        free[0]
    }
    /// Start `prompt` in slot `s` (prefix reuse); its prefill runs in `slot_prefill` calls. The prompt
    /// tokens reused from the cache (`Emit::admitted`).
    fn slot_begin(&mut self, _s: usize, _prompt: &[u32], _p: &GenParams) -> Result<usize> {
        anyhow::bail!("this engine has one slot")
    }
    /// One prefill chunk of slot `s`; the last token's logits once the whole prompt is in.
    fn slot_prefill(&mut self, _s: usize) -> Result<Option<Vec<f32>>> {
        anyhow::bail!("this engine has one slot")
    }
    /// One decode step on each (slot, token), all at once; per entry the logits, None when that slot's
    /// context is full (the token was not fed).
    fn slot_step(&mut self, _toks: &[(usize, u32)]) -> Result<Vec<Option<Vec<f32>>>> {
        anyhow::bail!("this engine has one slot")
    }
    /// Slot `s`'s request is over (finished, cancelled or failed): its stats.
    fn slot_end(&mut self, _s: usize) -> GenStats {
        GenStats::default()
    }
    /// Prompt tokens of slot `s`'s request in its KV state (reused and prefilled so far).
    fn slot_done(&self, _s: usize) -> usize {
        0
    }
    /// Stop slot `s`'s prefill at this chunk boundary (`Emit::prefill_chunk`'s rule): its state goes back
    /// to its last restore point; `slot_end` follows.
    fn slot_cancel(&mut self, _s: usize) {}
    /// Called about every `TICK` while no request is queued or running, `idle` after the last one ended:
    /// background work (persisting the conversation cache) that stops early once `busy()` says a request came in.
    fn idle(&mut self, _idle: Duration, _busy: &dyn Fn() -> bool) {}
    /// The engine thread is stopping (SIGTERM / SIGINT drained, or every handle dropped): save what should
    /// outlive the process.
    fn shutdown(&mut self) {}
}

/// How often the engine thread wakes while idle (`Engine::idle`, the drain check).
const TICK: Duration = Duration::from_millis(250);

/// Where the engine is in its life.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LifeState {
    /// `make` is still building the engine (loading the model): the API answers 503
    Loading,
    Ready,
    /// `make` failed, or the engine panicked / hit a fatal GPU fault (while loading or serving)
    Failed(String),
    /// the engine thread is gone (drained and shut down)
    Stopped,
}

/// The engine's lifecycle, shared by the HTTP side and the engine thread: the listener is bound while the
/// model loads (requests get 503 until `Ready`), and SIGTERM / SIGINT (`drain`) stops admitting, lets the running
/// request go on until the drain deadline, then the engine thread shuts the engine down (`Engine::shutdown`).
pub struct Life {
    state: Mutex<LifeState>,
    cv: Condvar,
    stop: AtomicBool,
    t0: Instant,
    /// the drain deadline in ms after `t0`
    deadline_ms: AtomicU64,
    /// the engine's slots once built
    slots: AtomicUsize,
}

impl Life {
    fn new() -> Self {
        Self { state: Mutex::new(LifeState::Loading), cv: Condvar::new(), stop: AtomicBool::new(false), t0: Instant::now(), deadline_ms: AtomicU64::new(0), slots: AtomicUsize::new(0) }
    }

    fn set(&self, s: LifeState) {
        *self.state.lock().unwrap() = s;
        self.cv.notify_all();
    }

    pub fn state(&self) -> LifeState {
        self.state.lock().unwrap().clone()
    }

    /// Stop admitting requests: queued ones are refused, the running ones may go on for `grace`.
    pub fn drain(&self, grace: Duration) {
        if !self.stop.load(Ordering::SeqCst) {
            self.deadline_ms.store((self.t0.elapsed() + grace).as_millis() as u64, Ordering::SeqCst);
            self.stop.store(true, Ordering::SeqCst);
        }
    }

    pub fn draining(&self) -> bool {
        self.stop.load(Ordering::Acquire)
    }

    /// Draining and past the deadline: the running requests stop (one atomic load per token while not draining).
    fn past_deadline(&self) -> bool {
        self.draining() && self.t0.elapsed().as_millis() as u64 >= self.deadline_ms.load(Ordering::Relaxed)
    }

    /// Block until the state leaves `Loading`; the state then.
    fn wait_loaded(&self) -> LifeState {
        let g = self.state.lock().unwrap();
        self.cv.wait_while(g, |s| *s == LifeState::Loading).unwrap().clone()
    }
}

/// Engine thread -> request handler.
#[derive(Debug)]
pub enum Event {
    /// the prompt is admitted with `cached` tokens from the conversation cache; always the first event
    Admitted { cached: usize },
    /// prefill progress (`GenParams::progress`): prompt tokens in all, reused from the cache, prefilled so
    /// far, ms since admission
    Progress { total: usize, cache: usize, processed: usize, ms: u64 },
    /// the next token's log-probabilities (`GenParams::logprobs`), sent just before its `Token`
    Logprobs(Box<TokenLogprobs>),
    Token(u32),
    /// `cached_prompt_tokens`: the engine's prompt-cache hit for this request (GenStats)
    Done { finish: Finish, cached_prompt_tokens: usize },
    Error(String),
}

/// A generated token's log-probability and the most likely alternatives, by id (`logprobs`).
#[derive(Debug, Clone, PartialEq)]
pub struct TokenLogprobs {
    pub token: u32,
    pub logprob: f32,
    pub top: Vec<(u32, f32)>,
}

/// Log-softmax of `raw` (the model's logits, temperature 1) at `tok`, and the `n` most likely tokens in
/// descending order (ties by id). Reads the logits only: what is sampled does not change.
pub fn logprobs(raw: &[f32], tok: u32, n: usize) -> TokenLogprobs {
    let mx = raw.iter().copied().filter(|x| x.is_finite()).fold(f32::NEG_INFINITY, f32::max) as f64;
    let sum: f64 = raw.iter().filter(|x| !x.is_nan()).map(|&x| (x as f64 - mx).exp()).sum();
    let lse = mx + sum.ln();
    let lp = |i: u32| raw.get(i as usize).map_or(f32::NEG_INFINITY, |&x| if x.is_nan() { f32::NEG_INFINITY } else { (x as f64 - lse) as f32 });
    let key = |i: &u32| {
        let x = raw[*i as usize];
        if x.is_nan() { f32::NEG_INFINITY } else { x }
    };
    let mut idx: Vec<u32> = (0..raw.len() as u32).collect();
    let n = n.min(idx.len());
    let order = |a: &u32, b: &u32| key(b).total_cmp(&key(a)).then(a.cmp(b));
    if n > 0 && n < idx.len() {
        idx.select_nth_unstable_by(n - 1, order);
    }
    idx.truncate(n);
    idx.sort_unstable_by(order);
    TokenLogprobs { token: tok, logprob: lp(tok), top: idx.into_iter().map(|i| (i, lp(i))).collect() }
}

struct Job {
    id: String,
    prompt: Vec<u32>,
    params: GenParams,
    tx: mpsc::UnboundedSender<Event>,
    queued: Instant,
}

/// Cloneable handle to the engine thread: a FIFO of jobs, one at a time (or `slots` at a time).
#[derive(Clone)]
pub struct EngineHandle {
    tx: std_mpsc::Sender<Job>,
    pending: Arc<AtomicUsize>,
    /// sequences the engine decodes at the same time
    pub slots: usize,
    /// the dashboard's request records and live state (server/metrics.rs)
    pub metrics: Arc<Metrics>,
    /// loading / ready / draining
    pub life: Arc<Life>,
}

impl EngineHandle {
    /// Construct the engine on a dedicated thread (`make` runs there, given the dashboard metrics it may feed) and
    /// start serving jobs.
    pub fn spawn(make: impl FnOnce(&Arc<Metrics>) -> Result<Box<dyn Engine>> + Send + 'static) -> Result<Self> {
        let mut h = Self::spawn_loading(1, make)?;
        h.wait_ready()?;
        h.slots = h.life.slots.load(Ordering::SeqCst);
        Ok(h)
    }

    /// `spawn` without waiting for `make`: the server binds while the model loads (`life` says when it
    /// is ready; requests answer 503 until then). `slots` is what the engine will have (`--slots`).
    pub fn spawn_loading(slots: usize, make: impl FnOnce(&Arc<Metrics>) -> Result<Box<dyn Engine>> + Send + 'static) -> Result<Self> {
        let (tx, rx) = std_mpsc::channel::<Job>();
        let pending = Arc::new(AtomicUsize::new(0));
        let pend = pending.clone();
        let metrics = Arc::new(Metrics::default());
        let mt = metrics.clone();
        let life = Arc::new(Life::new());
        let lt = life.clone();
        std::thread::Builder::new()
            .name("luma-engine".into())
            .spawn(move || {
                // a panic while loading is a failed load
                let mut engine = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| make(&mt))) {
                    Ok(Ok(e)) => e,
                    Ok(Err(e)) => {
                        lt.set(LifeState::Failed(format!("{e:#}")));
                        return;
                    }
                    Err(p) => {
                        lt.set(LifeState::Failed(format!("engine panicked while loading: {}", panic_message(&*p))));
                        return;
                    }
                };
                lt.slots.store(engine.slots(), Ordering::SeqCst);
                lt.set(LifeState::Ready);
                // a request's panic comes back as Err from the loop (`run_job`); one outside a request (the idle work)
                // unwinds the loop itself
                let served = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    if engine.slots() > 1 {
                        serve_slots(engine.as_mut(), &rx, &pend, &mt, &lt)
                    } else {
                        serve_one(engine.as_mut(), &rx, &pend, &mt, &lt)
                    }
                }))
                .unwrap_or_else(|p| Err(format!("engine panicked: {}", panic_message(&*p))));
                match served {
                    Ok(()) => {
                        engine.shutdown();
                        lt.set(LifeState::Stopped);
                    }
                    Err(msg) => {
                        // a panic or fatal GPU fault: the requests it ran in got the error, and so do those still
                        // waiting. The engine's state is unknown after the failure, so it is neither shut down nor
                        // dropped (either could act on a poisoned CUDA context, or wait on worker threads left waiting).
                        tracing::error!("{msg}: the engine stopped serving");
                        lt.set(LifeState::Failed(msg.clone()));
                        refuse(&mut rx.try_iter().collect(), &pend, &msg);
                        std::mem::forget(engine);
                    }
                }
            })?;
        Ok(Self { tx, pending, slots: slots.max(1), metrics, life })
    }

    /// Block until the engine is built: Ok once ready, the construction error if it failed.
    pub fn wait_ready(&self) -> Result<()> {
        match self.life.wait_loaded() {
            LifeState::Failed(e) => Err(anyhow::anyhow!("{e}")).context("engine construction failed"),
            _ => Ok(()),
        }
    }

    /// Requests are served: the engine is built and not draining.
    pub fn accepting(&self) -> bool {
        !self.life.draining() && self.life.state() == LifeState::Ready
    }

    /// After `Life::drain`: block until the engine thread has finished its last request and shut the
    /// engine down (at once when it never got built).
    pub fn wait_stopped(&self) {
        let g = self.life.state.lock().unwrap();
        let _g = self.life.cv.wait_while(g, |s| *s == LifeState::Ready).unwrap();
    }

    /// Queue a generation; tokens and the final event arrive on the returned channel.
    /// Dropping the receiver cancels the job (queued or running).
    pub fn submit(&self, id: String, prompt: Vec<u32>, params: GenParams) -> Result<mpsc::UnboundedReceiver<Event>> {
        let (tx, rx) = mpsc::unbounded_channel();
        let ahead = self.pending.fetch_add(1, Ordering::SeqCst);
        tracing::info!(%id, prompt_tokens = prompt.len(), max_new = params.max_new, queue_position = ahead, "queued");
        let job = Job { id, prompt, params, tx, queued: Instant::now() };
        if self.tx.send(job).is_err() {
            self.pending.fetch_sub(1, Ordering::SeqCst);
            anyhow::bail!("engine thread is gone");
        }
        Ok(rx)
    }

    /// Jobs queued or running.
    pub fn pending(&self) -> usize {
        self.pending.load(Ordering::SeqCst)
    }
}

/// A request from leaving the queue to its last event: the stop / length / disconnect checks on every
/// token, then the final event, the log line and the dashboard record (`run_job` and `serve_slots`).
struct Run {
    id: String,
    prompt_len: usize,
    max_new: usize,
    stop: Vec<u32>,
    tx: mpsc::UnboundedSender<Event>,
    wait: Duration,
    t0: Instant,
    first: Option<Instant>,
    generated: usize,
    hit_stop: bool,
    hit_len: bool,
    gone: bool,
    /// `GenParams::think_stop`, until its token comes
    think_stop: Option<(usize, u32)>,
    /// `GenParams::text_stop`
    text_stop: Option<StopMatcher>,
    /// the dashboard's count of this request's tokens (`Metrics::begin`)
    counter: Arc<AtomicU64>,
    /// `Event::Admitted` sent
    admitted: bool,
    /// the drain deadline, and whether it stopped this request
    life: Arc<Life>,
    drained: bool,
    /// `GenParams::logprobs` and `progress`; the prompt tokens reused and when they were (`Event::Progress`)
    logprobs: Option<usize>,
    progress: bool,
    cached: usize,
    admitted_at: Instant,
}

impl Run {
    /// The job leaves the queue (None: its client left while it waited).
    fn start(job: &Job, metrics: &Metrics, life: &Arc<Life>) -> Option<Run> {
        if job.tx.is_closed() {
            tracing::info!(id = %job.id, "cancelled while queued");
            return None;
        }
        let counter = metrics.begin(&job.id, job.prompt.len(), job.params.max_new);
        Some(Run {
            id: job.id.clone(),
            prompt_len: job.prompt.len(),
            max_new: job.params.max_new,
            stop: job.params.stop_token_ids.clone(),
            tx: job.tx.clone(),
            wait: job.queued.elapsed(),
            t0: Instant::now(),
            first: None,
            generated: 0,
            hit_stop: false,
            hit_len: false,
            gone: false,
            think_stop: job.params.think_stop,
            text_stop: job.params.text_stop.as_ref().map(StopMatcher::new),
            counter,
            admitted: false,
            life: life.clone(),
            drained: false,
            logprobs: job.params.logprobs,
            progress: job.params.progress,
            cached: 0,
            admitted_at: Instant::now(),
        })
    }

    /// `done` prompt tokens are in the KV state (`return_progress`).
    fn progress(&mut self, done: usize) {
        if self.progress {
            let processed = done.saturating_sub(self.cached);
            let _ = self.tx.send(Event::Progress { total: self.prompt_len, cache: self.cached, processed, ms: self.admitted_at.elapsed().as_millis() as u64 });
        }
    }

    /// The first event, once: the prompt tokens reused from the cache (`finish` sends 0 when the engine
    /// never said, after an error before admission or with max_tokens 0).
    fn admitted(&mut self, cached: usize) {
        if !self.admitted {
            self.admitted = true;
            (self.cached, self.admitted_at) = (cached.min(self.prompt_len), Instant::now());
            let _ = self.tx.send(Event::Admitted { cached: self.cached });
            self.progress(self.cached);
        }
    }

    /// Hand a generated token on; false = stop generating (stop token, length, client gone). `raw`: the
    /// logits it was sampled from, for its logprobs.
    fn emit(&mut self, tok: u32, raw: Option<&[f32]>, metrics: &Metrics) -> bool {
        if self.hit_stop || self.hit_len || self.gone || self.drained {
            return false;
        }
        // the server is shutting down and the drain deadline passed: this token is not sent
        if self.life.past_deadline() {
            self.drained = true;
            return false;
        }
        if self.first.is_none() {
            self.first = Some(Instant::now());
            metrics.decoding(&self.id);
            self.admitted(0);
            self.progress(self.prompt_len);
        }
        if self.stop.contains(&tok) {
            self.hit_stop = true;
            return false;
        }
        self.generated += 1;
        metrics.token(&self.counter);
        if let (Some(n), Some(raw)) = (self.logprobs, raw) {
            let _ = self.tx.send(Event::Logprobs(Box::new(logprobs(raw, tok, n))));
        }
        if self.tx.send(Event::Token(tok)).is_err() {
            self.gone = true;
            return false;
        }
        if self.text_stop.as_mut().is_some_and(|m| m.feed(tok)) {
            self.hit_stop = true;
            return false;
        }
        if self.generated >= self.max_new {
            self.hit_len = true;
            return false;
        }
        match self.think_stop {
            Some((_, close)) if tok == close => self.think_stop = None,
            Some((n, _)) if self.generated >= n => {
                self.hit_len = true;
                return false;
            }
            _ => {}
        }
        true
    }

    fn finish(mut self, r: Result<Finish>, st: GenStats, metrics: &Metrics) {
        self.admitted(0);
        let total = self.t0.elapsed();
        let ttft = self.first.map(|f| f - self.t0).unwrap_or(total);
        let prefill = st.prefill.unwrap_or(ttft);
        let decode = st.decode.unwrap_or(total.saturating_sub(ttft));
        let r = if self.drained { Err(anyhow::anyhow!("server shutting down: generation stopped at the drain deadline (LUMA_DRAIN_S)")) } else { r };
        let finish = match r {
            Ok(f) => {
                // the worker's own stop/length/disconnect checks win over what the engine says
                let f = if self.hit_stop { Finish::Stop } else if self.hit_len { Finish::Length } else if self.gone { Finish::Cancelled } else { f };
                let _ = self.tx.send(Event::Done { finish: f, cached_prompt_tokens: st.cached_prompt_tokens });
                format!("{f:?}")
            }
            Err(e) => {
                tracing::error!(id = %self.id, "engine error: {e:#}");
                let _ = self.tx.send(Event::Error(format!("{e:#}")));
                "Error".into()
            }
        };
        let generated = self.generated;
        let decode_tps = if generated > 1 { (generated - 1) as f64 / decode.as_secs_f64().max(1e-9) } else { 0.0 };
        let prefill_tps = (self.prompt_len - st.cached_prompt_tokens.min(self.prompt_len)) as f64 / prefill.as_secs_f64().max(1e-9);
        tracing::info!(
            id = %self.id,
            prompt_tokens = self.prompt_len,
            cached_prompt_tokens = st.cached_prompt_tokens,
            generated,
            queue_ms = self.wait.as_millis() as u64,
            prefill_ms = prefill.as_millis() as u64,
            decode_ms = decode.as_millis() as u64,
            prefill_tps = %format_args!("{prefill_tps:.1}"),
            decode_tps = %format_args!("{decode_tps:.2}"),
            %finish,
            "done"
        );
        metrics.finish(Record {
            id: self.id,
            time: std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64()),
            finish,
            prompt_tokens: self.prompt_len,
            cached_tokens: st.cached_prompt_tokens,
            generated,
            queue_ms: self.wait.as_millis() as u64,
            ttft_ms: ttft.as_millis() as u64,
            prefill_ms: prefill.as_millis() as u64,
            decode_ms: decode.as_millis() as u64,
            prefill_tok_s: prefill_tps,
            decode_tok_s: decode_tps,
            cpu_busy_ms_per_tok: st.cpu_busy.map_or(0.0, |b| b.as_secs_f64() * 1e3 / generated.max(1) as f64),
        });
    }
}

/// The prompt as the prefix caches compare it: an image's run of image tokens keyed by the image's content (two
/// pictures of one size are the same token run).
fn keyed<'a>(prompt: &'a [u32], p: &GenParams) -> std::borrow::Cow<'a, [u32]> {
    if !p.images.is_empty() {
        crate::vision::cache_key(prompt, &p.images).into()
    } else if !p.qwen_images.is_empty() {
        crate::qwen::image::keyed(prompt, &p.qwen_images).into()
    } else {
        prompt.into()
    }
}

/// Whether a prefill of `prompt` (`keyed`) with `done` tokens in should go on: yes while its client is there, and
/// when it left, while the next queued request (whose client is still there) shares at least those `done` tokens
/// (it resumes from the state this prefill reaches), or nothing waits (a client retrying the same prompt resumes
/// from its end; asked again at every chunk, so a request arriving meanwhile is seen). Never past the drain deadline.
fn keep_prefilling(run: &mut Run, prompt: &[u32], done: usize, queue: &VecDeque<Job>) -> bool {
    if run.life.past_deadline() {
        run.drained = true;
        return false;
    }
    if !run.tx.is_closed() {
        return true;
    }
    let Some(next) = queue.iter().find(|j| !j.tx.is_closed()) else { return true };
    let shared = keyed(&next.prompt, &next.params).iter().zip(prompt).take_while(|(a, b)| a == b).count();
    if shared >= done {
        return true;
    }
    tracing::info!(id = %run.id, done, of = prompt.len(), next = %next.id, shared, "prefill stopped: its client left and the next request does not continue it");
    run.gone = true;
    false
}

/// `Emit` for a single-slot `generate` call: the job's run, and the queue behind it (`keep_prefilling`).
struct Worker<'a> {
    run: &'a mut Run,
    metrics: &'a Metrics,
    /// the job's prompt as `keyed`
    prompt: &'a [u32],
    queue: &'a mut VecDeque<Job>,
    rx: &'a std_mpsc::Receiver<Job>,
}

impl Emit for Worker<'_> {
    fn admitted(&mut self, cached: usize) {
        self.run.admitted(cached);
    }
    fn prefill_chunk(&mut self, done: usize) -> bool {
        self.run.progress(done);
        while let Ok(j) = self.rx.try_recv() {
            self.queue.push_back(j);
        }
        keep_prefilling(self.run, self.prompt, done, self.queue)
    }
    fn wants_logits(&self) -> bool {
        self.run.logprobs.is_some()
    }
    fn token(&mut self, tok: u32, raw: Option<&[f32]>) -> bool {
        self.run.emit(tok, raw, self.metrics)
    }
}

/// Sticky GPU/driver faults (e.g. CUDA_ERROR_LAUNCH_FAILED) poison the CUDA context until the process exits.
fn is_fatal_engine_error(e: &anyhow::Error) -> bool {
    #[cfg(feature = "cuda")]
    {
        crate::gpu::is_fatal_error(e)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = e;
        false
    }
}

/// One request through `generate`. A panic or fatal CUDA context fault fails the request and comes back as Err: the
/// engine is not used again and the server exits so a supervisor can restart it cleanly.
fn run_job(engine: &mut dyn Engine, job: Job, metrics: &Metrics, life: &Arc<Life>, queue: &mut VecDeque<Job>, rx: &std_mpsc::Receiver<Job>) -> Result<(), String> {
    let Some(mut run) = Run::start(&job, metrics, life) else { return Ok(()) };
    let (r, stats) = if job.params.max_new == 0 {
        (Ok(Finish::Length), GenStats::default())
    } else {
        let key = keyed(&job.prompt, &job.params);
        let mut w = Worker { run: &mut run, metrics, prompt: &key, queue, rx };
        let r = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| engine.generate(&job.prompt, &job.params, &mut w))) {
            Ok(r) => r,
            Err(p) => {
                let msg = format!("engine panicked: {}", panic_message(&*p));
                run.finish(Err(anyhow::anyhow!("{msg}")), GenStats::default(), metrics);
                return Err(msg);
            }
        };
        (r, engine.last_stats())
    };
    let fatal = r.as_ref().err().filter(|e| is_fatal_engine_error(e)).map(|e| format!("{e:#}"));
    run.finish(r, stats, metrics);
    match fatal {
        Some(msg) => Err(msg),
        None => Ok(()),
    }
}

/// Refuse the queued requests (the server is shutting down, or the engine failed: `why`).
fn refuse(queue: &mut VecDeque<Job>, pend: &AtomicUsize, why: &str) {
    for job in queue.drain(..) {
        tracing::info!(id = %job.id, "refused: {why}");
        let _ = job.tx.send(Event::Error(why.to_string()));
        pend.fetch_sub(1, Ordering::SeqCst);
    }
}

/// A panic payload's message.
fn panic_message(p: &(dyn std::any::Any + Send)) -> String {
    match (p.downcast_ref::<&str>(), p.downcast_ref::<String>()) {
        (Some(s), _) => s.to_string(),
        (_, Some(s)) => s.clone(),
        _ => "(no message)".to_string(),
    }
}

/// Wait for the next job while nothing is queued or running: `Engine::idle` every `TICK` meanwhile, and once per idle
/// stretch the heap trim (`trim_heap`). None: stop serving (draining, or every handle dropped).
fn next_job(engine: &mut dyn Engine, rx: &std_mpsc::Receiver<Job>, pend: &AtomicUsize, life: &Life, since: Instant) -> Option<Job> {
    let mut trimmed = false;
    loop {
        if life.draining() {
            return None;
        }
        match rx.recv_timeout(TICK) {
            Ok(j) => return Some(j),
            Err(std_mpsc::RecvTimeoutError::Timeout) => {
                engine.idle(since.elapsed(), &|| pend.load(Ordering::SeqCst) > 0);
                if !trimmed && trim_wait().is_some_and(|w| since.elapsed() >= w) {
                    trim_heap();
                    trimmed = true;
                }
            }
            Err(std_mpsc::RecvTimeoutError::Disconnected) => return None,
        }
    }
}

/// glibc's malloc keeps what each thread frees in that thread's arena, for reuse. A server with hundreds of threads
/// (HTTP workers parsing request bodies of a million-token conversation, cache writes, samplers) ends up holding
/// gigabytes of it. When most of RAM is a pinned expert arena that memory is swapped out cold, and read back from swap
/// when malloc hands it out again in a later request. `LUMA_TRIM_IDLE_S` (60; 0 = never) after the last request, once
/// per idle stretch, the free memory goes back to the kernel (`malloc_trim`): no output changes, and later requests
/// get fresh pages instead of swapped ones.
fn trim_wait() -> Option<Duration> {
    static WAIT: std::sync::LazyLock<Option<Duration>> = std::sync::LazyLock::new(|| {
        let s = std::env::var("LUMA_TRIM_IDLE_S").ok().and_then(|v| v.parse::<f64>().ok()).unwrap_or(60.0);
        (s > 0.0).then(|| Duration::from_secs_f64(s))
    });
    *WAIT
}

/// Free heap memory back to the kernel, logged with the process's resident and swapped size before and after.
fn trim_heap() {
    #[cfg(target_env = "gnu")]
    {
        let t = Instant::now();
        let before = rss_swap_mb();
        let released = unsafe { libc::malloc_trim(0) } != 0;
        if let (Some((r0, s0)), Some((r1, s1))) = (before, rss_swap_mb()) {
            tracing::info!(released, ms = t.elapsed().as_millis() as u64, "heap trimmed while idle: resident {r0} -> {r1} MB, swapped {s0} -> {s1} MB");
        }
    }
}

/// This process's resident and swapped memory (VmRSS, VmSwap), MB.
fn rss_swap_mb() -> Option<(u64, u64)> {
    let s = std::fs::read_to_string("/proc/self/status").ok()?;
    let mb = |k: &str| s.lines().find_map(|l| l.strip_prefix(k)?.trim().strip_suffix("kB")?.trim().parse::<u64>().ok()).map(|kb| kb / 1024);
    Some((mb("VmRSS:")?, mb("VmSwap:").unwrap_or(0)))
}

/// The engine thread with one slot: the queued requests in order, one `generate` each. Err: a request panicked or
/// hit a fatal GPU error (its message); the queue is refused.
fn serve_one(engine: &mut dyn Engine, rx: &std_mpsc::Receiver<Job>, pend: &AtomicUsize, metrics: &Metrics, life: &Arc<Life>) -> Result<(), String> {
    let mut queue: VecDeque<Job> = VecDeque::new();
    let mut since = Instant::now();
    let mut failed = None;
    loop {
        if queue.is_empty() {
            let Some(j) = next_job(engine, rx, pend, life, since) else { break };
            queue.push_back(j);
        }
        while let Ok(j) = rx.try_recv() {
            queue.push_back(j);
        }
        if life.draining() {
            break;
        }
        let job = queue.pop_front().expect("a queued job");
        let r = run_job(engine, job, metrics, life, &mut queue, rx);
        pend.fetch_sub(1, Ordering::SeqCst);
        if let Err(msg) = r {
            failed = Some(msg);
            break;
        }
        since = Instant::now();
    }
    while let Ok(j) = rx.try_recv() {
        queue.push_back(j);
    }
    refuse(&mut queue, pend, failed.as_deref().unwrap_or("server shutting down"));
    failed.map_or(Ok(()), Err)
}

/// A request in a slot: its bookkeeping, sampler, and the logits to sample from next (None while its
/// prompt is still being prefilled).
struct InSlot {
    run: Run,
    picker: Picker,
    logits: Option<Vec<f32>>,
    /// its prompt (`keyed`), and the prefill chunks run so far (`keep_prefilling` between chunks)
    prompt: Vec<u32>,
    chunks: usize,
}

/// The engine thread with several slots. Each turn admits the oldest queued request into a free slot
/// (one prefill at a time), runs one prefill chunk, then decode rounds: every decoding slot samples and emits a token
/// and all of them step together (`Engine::slot_step`). While a prompt is being prefilled the rounds between its
/// chunks take LUMA_DECODE_SHARE (default 0.5) of the chunk's time, so a long prompt slows the other conversations
/// instead of stopping them. Err: a turn panicked or hit a fatal GPU error (its message); every request in a slot
/// fails with it and the queue is refused.
fn serve_slots(engine: &mut dyn Engine, rx: &std_mpsc::Receiver<Job>, pend: &AtomicUsize, metrics: &Metrics, life: &Arc<Life>) -> Result<(), String> {
    let n = engine.slots();
    let share = std::env::var("LUMA_DECODE_SHARE").ok().and_then(|v| v.parse::<f64>().ok()).unwrap_or(0.5).max(0.0);
    let mut queue: VecDeque<Job> = VecDeque::new();
    let mut slots: Vec<Option<InSlot>> = (0..n).map(|_| None).collect();
    let end = |engine: &mut dyn Engine, slots: &mut Vec<Option<InSlot>>, s: usize, r: Result<Finish>| {
        let a = slots[s].take().expect("slot in use");
        let st = engine.slot_end(s);
        a.run.finish(r, st, metrics);
        pend.fetch_sub(1, Ordering::SeqCst);
    };
    let mut since = Instant::now();
    loop {
        let turn = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> Result<bool, String> {
            if queue.is_empty() && slots.iter().all(Option::is_none) {
                match next_job(engine, rx, pend, life, since) {
                    Some(j) => queue.push_back(j),
                    None => return Ok(false),
                }
            }
            while let Ok(j) = rx.try_recv() {
                queue.push_back(j);
            }
            // draining: nothing more is admitted; the running requests finish (or stop at the deadline)
            if life.draining() {
                refuse(&mut queue, pend, "server shutting down");
                if slots.iter().all(Option::is_none) {
                    return Ok(false);
                }
            }
            // admit the oldest queued request: one prefill at a time, into a free slot
            let prefilling = slots.iter().flatten().any(|a| a.logits.is_none());
            let free: Vec<usize> = (0..n).filter(|&s| slots[s].is_none()).collect();
            if !prefilling && !free.is_empty() {
                if let Some(job) = queue.pop_front() {
                    match Run::start(&job, metrics, life) {
                        None => {
                            pend.fetch_sub(1, Ordering::SeqCst);
                        }
                        Some(run) if job.params.max_new == 0 => {
                            run.finish(Ok(Finish::Length), GenStats::default(), metrics);
                            pend.fetch_sub(1, Ordering::SeqCst);
                        }
                        Some(run) => {
                            let s = engine.slot_pick(&job.prompt, &job.params, &free);
                            let picker = Picker::new(&job.params);
                            slots[s] = Some(InSlot { run, picker, logits: None, prompt: vec![], chunks: 0 });
                            let r = engine.slot_begin(s, &job.prompt, &job.params);
                            slots[s].as_mut().unwrap().prompt = if job.params.images.is_empty() && job.params.qwen_images.is_empty() { job.prompt } else { keyed(&job.prompt, &job.params).into_owned() };
                            match r {
                                Ok(cached) => slots[s].as_mut().unwrap().run.admitted(cached),
                                Err(e) if is_fatal_engine_error(&e) => return Err(format!("{e:#}")),
                                Err(e) => end(engine, &mut slots, s, Err(e)),
                            }
                        }
                    }
                }
            }
            // one chunk of the prompt being prefilled; the decode rounds after it get a share of its time
            let mut budget = None;
            if let Some(s) = (0..n).find(|&s| slots[s].as_ref().is_some_and(|a| a.logits.is_none())) {
                // between chunks: a prefill nobody needs any more stops here
                let a = slots[s].as_mut().unwrap();
                if a.chunks > 0 && !keep_prefilling(&mut a.run, &a.prompt, engine.slot_done(s), &queue) {
                    engine.slot_cancel(s);
                    end(engine, &mut slots, s, Ok(Finish::Cancelled));
                } else {
                    let t = Instant::now();
                    match engine.slot_prefill(s) {
                        Ok(Some(l)) => slots[s].as_mut().unwrap().logits = Some(l),
                        Ok(None) => {
                            let a = slots[s].as_mut().unwrap();
                            a.chunks += 1;
                            a.run.progress(engine.slot_done(s));
                            budget = Some(t.elapsed().mul_f64(share));
                        }
                        Err(e) if is_fatal_engine_error(&e) => return Err(format!("{e:#}")),
                        Err(e) => end(engine, &mut slots, s, Err(e)),
                    }
                }
            }
            let t = Instant::now();
            loop {
                let mut toks = vec![];
                for s in 0..n {
                    let Some(a) = slots[s].as_mut() else { continue };
                    let Some(mut l) = a.logits.take() else { continue };
                    // logprobs read the logits as they were before the sampler's penalties
                    let raw = a.run.logprobs.is_some().then(|| l.clone());
                    let tok = a.picker.pick(&mut l);
                    if a.run.emit(tok, raw.as_deref(), metrics) {
                        toks.push((s, tok));
                    } else {
                        end(engine, &mut slots, s, Ok(Finish::Cancelled));
                    }
                }
                if toks.is_empty() {
                    break;
                }
                match engine.slot_step(&toks) {
                    Ok(out) => {
                        for (&(s, _), l) in toks.iter().zip(out) {
                            match l {
                                Some(l) => slots[s].as_mut().unwrap().logits = Some(l),
                                None => end(engine, &mut slots, s, Ok(Finish::Length)),
                            }
                        }
                    }
                    Err(e) if is_fatal_engine_error(&e) => return Err(format!("{e:#}")),
                    Err(e) => {
                        let msg = format!("{e:#}");
                        for &(s, _) in &toks {
                            end(engine, &mut slots, s, Err(anyhow::anyhow!("{msg}")));
                        }
                    }
                }
                // without a prompt in progress: one round, then back to the queue
                if budget.is_none_or(|b| t.elapsed() >= b) {
                    break;
                }
            }
            if slots.iter().all(Option::is_none) {
                since = Instant::now();
            }
            Ok(true)
        }));
        let turn = match turn {
            Ok(r) => r,
            Err(p) => Err(format!("engine panicked: {}", panic_message(&*p))),
        };
        match turn {
            Ok(true) => {}
            Ok(false) => return Ok(()),
            Err(msg) => {
                for a in slots.iter_mut().filter_map(Option::take) {
                    a.run.finish(Err(anyhow::anyhow!("{msg}")), GenStats::default(), metrics);
                    pend.fetch_sub(1, Ordering::SeqCst);
                }
                while let Ok(j) = rx.try_recv() {
                    queue.push_back(j);
                }
                refuse(&mut queue, pend, &msg);
                return Err(msg);
            }
        }
    }
}

static REQ: AtomicU64 = AtomicU64::new(0);

/// Unique-enough request id: prefix + unix seconds + counter.
pub fn request_id(prefix: &str) -> String {
    let n = REQ.fetch_add(1, Ordering::Relaxed);
    let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    format!("{prefix}{t:x}{n:04x}")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn job(prompt: Vec<u32>) -> (Job, mpsc::UnboundedReceiver<Event>) {
        let (tx, rx) = mpsc::unbounded_channel();
        let params = GenParams { max_new: 8, temperature: 0.0, top_p: 1.0, top_k: 0, presence_penalty: 0.0, frequency_penalty: 0.0, seed: None, stop_token_ids: vec![], hesitation: None, ablate: None, images: Arc::new(vec![]), qwen_images: Arc::new(vec![]), think_stop: None, text_stop: None, logprobs: None, progress: false };
        (Job { id: format!("j{}", prompt.len()), prompt, params, tx, queued: Instant::now() }, rx)
    }

    /// A prefill goes on while its client is there; once it left, while the next live request shares the
    /// tokens done or nothing waits; it stops at the drain deadline.
    #[test]
    fn dead_prefills_stop_only_when_unneeded() {
        let (metrics, life) = (Metrics::default(), Arc::new(Life::new()));
        let prompt: Vec<u32> = (0..10_000).collect();
        let (j, rx) = job(prompt.clone());
        let mut run = Run::start(&j, &metrics, &life).unwrap();
        let mut queue = VecDeque::new();
        assert!(keep_prefilling(&mut run, &prompt, 4096, &queue));
        drop(rx);
        // client gone, nothing queued: a retry of the same prompt would resume from its end
        assert!(keep_prefilling(&mut run, &prompt, 4096, &queue));
        // the next request continues past the tokens done: keep going
        let (next, _keep) = job([&prompt[..9000], &[7, 7]].concat());
        queue.push_back(next);
        assert!(keep_prefilling(&mut run, &prompt, 8192, &queue));
        // a request whose client also left does not count; one that diverges before the tokens done stops it
        let (dead, dead_rx) = job(prompt.clone());
        drop(dead_rx);
        let (other, _keep2) = job([&prompt[..3000], &[1]].concat());
        queue = VecDeque::from([dead, other]);
        assert!(!keep_prefilling(&mut run, &prompt, 4096, &queue));
        assert!(run.gone && !run.drained);
        // draining: past the deadline the prefill stops whoever waits
        let (j2, _rx2) = job(prompt.clone());
        let mut run2 = Run::start(&j2, &metrics, &life).unwrap();
        life.drain(Duration::ZERO);
        assert!(!keep_prefilling(&mut run2, &prompt, 4096, &VecDeque::new()));
        assert!(run2.drained);
    }

    /// An abandoned prompt is continued by a request with the same picture, not by one with another picture of the
    /// same size (the same run of image tokens).
    #[test]
    fn dead_prefills_compare_images_by_content() {
        let (metrics, life) = (Metrics::default(), Arc::new(Life::new()));
        let prompt: Vec<u32> = (0..10_000).collect();
        let with = |hash: u64| {
            let (mut j, rx) = job(prompt.clone());
            let im = crate::vision::ImageInput { start: 100, pixels: crate::vision::Pixels::Patches(vec![]), n_vit_h: 0, n_vit_w: 0, n_llm_h: 0, n_llm_w: 0, types: vec![0; 50], hash };
            j.params.images = Arc::new(vec![im]);
            (j, rx)
        };
        let (j, rx) = with(1);
        let mut run = Run::start(&j, &metrics, &life).unwrap();
        let key = keyed(&j.prompt, &j.params);
        drop(rx);
        let (same, _keep) = with(1);
        assert!(keep_prefilling(&mut run, &key, 4096, &VecDeque::from([same])));
        let (other, _keep2) = with(2);
        assert!(!keep_prefilling(&mut run, &key, 4096, &VecDeque::from([other])));
        assert!(run.gone);
    }

    /// logprobs are the log-softmax of the raw logits; the alternatives come most likely first.
    #[test]
    fn logprobs_are_log_softmax() {
        let raw = [1.0f32, 3.0, f32::NAN, 2.0, 3.0, f32::NEG_INFINITY];
        let lse = (1f64.exp() + 3f64.exp() * 2.0 + 2f64.exp()).ln();
        let l = logprobs(&raw, 3, 3);
        assert!((l.logprob as f64 - (2.0 - lse)).abs() < 1e-6);
        assert_eq!(l.top.iter().map(|t| t.0).collect::<Vec<_>>(), [1, 4, 3]);
        assert!((l.top[0].1 as f64 - (3.0 - lse)).abs() < 1e-6);
        let p: f64 = (0..raw.len() as u32).map(|i| (logprobs(&raw, i, 0).logprob as f64).exp()).sum();
        assert!((p - 1.0).abs() < 1e-6);
        assert_eq!(logprobs(&raw, 2, 0).logprob, f32::NEG_INFINITY);
        assert_eq!(logprobs(&raw, 0, 10).top.len(), raw.len());
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn fatal_cuda_error_stops_engine_loop() {
        struct FailingEngine {
            calls: usize,
        }
        impl Engine for FailingEngine {
            fn generate(&mut self, _prompt: &[u32], _params: &GenParams, _emit: &mut dyn Emit) -> Result<Finish> {
                self.calls += 1;
                if self.calls == 1 {
                    // non-fatal error: engine should keep serving subsequent requests
                    crate::gpu::check(cudarc::driver::sys::CUresult::CUDA_ERROR_OUT_OF_MEMORY, "cuMemAlloc")?;
                }
                // fatal context-poisoning error: engine loop must abort and refuse queued work
                crate::gpu::check(cudarc::driver::sys::CUresult::CUDA_ERROR_LAUNCH_FAILED, "cuStreamSynchronize")?;
                Ok(Finish::Stop)
            }
        }
        let (tx, rx) = std_mpsc::channel();
        let pend = AtomicUsize::new(3);
        let metrics = Metrics::default();
        let life = Arc::new(Life::new());
        let (j1, mut r1) = job(vec![1]);
        let (j2, mut r2) = job(vec![2]);
        let (j3, mut r3) = job(vec![3]);
        tx.send(j1).unwrap();
        tx.send(j2).unwrap();
        tx.send(j3).unwrap();
        drop(tx);
        let mut eng = FailingEngine { calls: 0 };
        let res = serve_one(&mut eng, &rx, &pend, &metrics, &life);
        assert!(res.is_err(), "fatal CUDA error must abort serve_one");
        assert_eq!(eng.calls, 2, "non-fatal error continued to j2, fatal error on j2 stopped before j3");
        assert_eq!(pend.load(Ordering::SeqCst), 0);
        assert!(matches!(r1.try_recv(), Ok(Event::Admitted { cached: 0 })));
        assert!(matches!(r1.try_recv(), Ok(Event::Error(_))));
        assert!(matches!(r2.try_recv(), Ok(Event::Admitted { cached: 0 })));
        assert!(matches!(r2.try_recv(), Ok(Event::Error(_))));
        assert!(matches!(r3.try_recv(), Ok(Event::Error(_))));
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn fatal_cuda_error_stops_serve_slots() {
        struct FailingSlotEngine {
            prefill_calls: usize,
            slot_end_calls: usize,
        }
        impl Engine for FailingSlotEngine {
            fn generate(&mut self, _prompt: &[u32], _params: &GenParams, _emit: &mut dyn Emit) -> Result<Finish> {
                unreachable!()
            }
            fn slots(&self) -> usize {
                2
            }
            fn slot_begin(&mut self, _s: usize, _prompt: &[u32], _params: &GenParams) -> Result<usize> {
                Ok(0)
            }
            fn slot_prefill(&mut self, _s: usize) -> Result<Option<Vec<f32>>> {
                self.prefill_calls += 1;
                if self.prefill_calls == 1 {
                    // non-fatal error: slot ends normally and serve_slots continues
                    crate::gpu::check(cudarc::driver::sys::CUresult::CUDA_ERROR_OUT_OF_MEMORY, "cuMemAlloc")?;
                }
                // fatal context-poisoning error: serve_slots must abort without calling slot_end and refuse queued work
                crate::gpu::check(cudarc::driver::sys::CUresult::CUDA_ERROR_LAUNCH_FAILED, "cuStreamSynchronize")?;
                Ok(Some(vec![1.0]))
            }
            fn slot_end(&mut self, _s: usize) -> GenStats {
                self.slot_end_calls += 1;
                GenStats::default()
            }
        }
        let (tx, rx) = std_mpsc::channel();
        let pend = AtomicUsize::new(3);
        let metrics = Metrics::default();
        let life = Arc::new(Life::new());
        let (j1, mut r1) = job(vec![1]);
        let (j2, mut r2) = job(vec![2]);
        let (j3, mut r3) = job(vec![3]);
        tx.send(j1).unwrap();
        tx.send(j2).unwrap();
        tx.send(j3).unwrap();
        drop(tx);
        let mut eng = FailingSlotEngine { prefill_calls: 0, slot_end_calls: 0 };
        let res = serve_slots(&mut eng, &rx, &pend, &metrics, &life);
        assert!(res.is_err(), "fatal CUDA error must abort serve_slots");
        assert_eq!(eng.prefill_calls, 2, "non-fatal OOM continued to j2, fatal LAUNCH_FAILED stopped before j3");
        assert_eq!(eng.slot_end_calls, 1, "slot_end called for non-fatal j1 only, not after fatal CUDA context loss");
        assert_eq!(pend.load(Ordering::SeqCst), 0);
        assert!(matches!(r1.try_recv(), Ok(Event::Admitted { cached: 0 })));
        assert!(matches!(r1.try_recv(), Ok(Event::Error(_))));
        assert!(matches!(r2.try_recv(), Ok(Event::Admitted { cached: 0 })));
        assert!(matches!(r2.try_recv(), Ok(Event::Error(_))));
        assert!(matches!(r3.try_recv(), Ok(Event::Error(_))));
    }
}
