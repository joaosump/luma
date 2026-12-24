//! Image input for the Qwen family, as Strata's `Vision` class runs it: an image of a request (a data: URL or base64)
//! is normalized (JPEG, PNG, BMP and GIF pass through, anything else becomes PNG), hashed, and encoded by Strata's
//! `strata-vision` (llama.cpp mtmd and Unsloth's mmproj GGUF), a separate process that answers one `ENC` line at a
//! time with a file of nx * ny rows of the model's width. The rows are cached by the hash of the normalized bytes, so
//! a conversation that sends its pictures again with every turn encodes each once, and normalizes each once while its rows
//! are cached.
//!
//! The encoder is an `Encoder`: the process (`Process`) in the server, a stand-in in the tests.

use std::fs;
use std::io::{BufRead, BufReader, Cursor, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicI32, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use base64::Engine as _;
use image::metadata::Orientation;
use image::{DynamicImage, ImageDecoder, ImageFormat, ImageReader};
use sha2::{Digest, Sha256};

/// the width of the encoder's rows: the text model's embedding width
pub const N_EMBD: usize = 2560;
/// Strata's VISION_READY_S and VISION_ENCODE_S
const READY_TIMEOUT: Duration = Duration::from_secs(300);
const ENCODE_TIMEOUT: Duration = Duration::from_secs(300);
/// the encoded images kept (Strata keeps 64 files), and the bytes of rows they may hold (64 pictures at the default
/// limit of 1024 tokens are 671 MB)
const CACHE_ENTRIES: usize = 64;
const CACHE_BYTES: usize = 1 << 30;
/// sources whose normalized hash is remembered: one picture may come as several
const SOURCES: usize = 256;
/// lines the encoder prints on its output that are not an answer, logged before the rest are only counted
const STRAY_LOG: usize = 20;
/// the SVE1 file's magic, 'SVE1'
const SVE_MAGIC: i32 = 0x3145_5653;

/// Why an image was not encoded.
#[derive(Debug)]
pub enum VisionError {
    /// the request's image (unreadable, refused by the encoder): answered 400
    Image(String),
    /// the encoder (it did not start, it stopped, its output is wrong): answered 503
    Encoder(String),
}

/// An encoder's answer: nx * ny rows of N_EMBD, row i at (x, y) = (i % nx, i / nx).
pub struct Rows {
    pub nx: usize,
    pub ny: usize,
    pub rows: Vec<f32>,
}

/// What turns a normalized image into its rows; calls are serialized (one encoder).
pub trait Encoder: Send {
    /// `key`: the image's hash in hex (a file name); `data`: a JPEG, PNG, BMP or GIF
    fn encode(&mut self, key: &str, data: &[u8]) -> Result<Rows, VisionError>;
    /// stop it for good (the server is exiting)
    fn shutdown(&mut self) {}
}

/// An encoded image of a request.
#[derive(Debug, Clone)]
pub struct Encoded {
    /// the first 8 bytes (little-endian) of the sha256 of the normalized image: its identity in the prefix cache
    pub key: u64,
    pub nx: usize,
    pub ny: usize,
    pub rows: Arc<Vec<f32>>,
}

/// The encoder and its cache of encoded images.
pub struct Vision {
    encoder: Mutex<Box<dyn Encoder>>,
    /// least recently used first
    cache: Mutex<Vec<([u8; 32], Encoded)>>,
    /// (sha256 of a source as requests send it, that of its normalized bytes), oldest first
    sources: Mutex<Vec<([u8; 32], [u8; 32])>>,
    /// the encoder's --max-tokens (0: none), for `warn_if_over_limit`
    max_tokens: usize,
    /// the text model's embedding width (2560 for Qwen3.8, 2048 for Qwen4-35B)
    n_embd: usize,
}

impl Vision {
    pub fn new(encoder: Box<dyn Encoder>, max_tokens: usize) -> Self {
        Self::with_dim(encoder, max_tokens, N_EMBD)
    }

    pub fn with_dim(encoder: Box<dyn Encoder>, max_tokens: usize, n_embd: usize) -> Self {
        Self { encoder: Mutex::new(encoder), cache: Mutex::new(vec![]), sources: Mutex::new(vec![]), max_tokens, n_embd }
    }

    pub fn n_embd(&self) -> usize {
        self.n_embd
    }

    /// The images of one request (their sources as the request gave them), in order. Blocking: run it off the async
    /// runtime's workers.
    pub fn encode_all(&self, sources: &[String]) -> Result<Vec<Encoded>, VisionError> {
        sources.iter().enumerate().map(|(i, s)| self.encode(s).map_err(|e| numbered(e, i, sources.len()))).collect()
    }

    /// One image: from the cache, or through the encoder.
    pub fn encode(&self, source: &str) -> Result<Encoded, VisionError> {
        let sent: [u8; 32] = Sha256::digest(source).into();
        let known = self.sources.lock().unwrap().iter().find(|s| s.0 == sent).map(|s| s.1);
        if let Some(e) = known.and_then(|h| self.cached(&h)) {
            return Ok(e);
        }
        let data = normalize(load(source).map_err(VisionError::Image)?).map_err(VisionError::Image)?;
        let hash: [u8; 32] = Sha256::digest(&data).into();
        if known.is_none() {
            let mut sources = self.sources.lock().unwrap();
            if sources.len() >= SOURCES {
                sources.remove(0);
            }
            sources.push((sent, hash));
        }
        if let Some(e) = self.cached(&hash) {
            return Ok(e);
        }
        let mut enc = self.encoder.lock().unwrap();
        if let Some(e) = self.cached(&hash) {
            return Ok(e); // another request encoded it while this one waited
        }
        let hex: String = hash[..16].iter().map(|b| format!("{b:02x}")).collect();
        let r = enc.encode(&hex, &data)?;
        drop(enc);
        if r.nx == 0 || r.ny == 0 || r.rows.len() != r.nx * r.ny * self.n_embd {
            return Err(VisionError::Encoder(format!(
                "the vision encoder answered a {}x{} grid with {} values (rows of {})",
                r.nx,
                r.ny,
                r.rows.len(),
                self.n_embd
            )));
        }
        self.warn_if_over_limit(r.nx * r.ny);
        let e = Encoded { key: u64::from_le_bytes(hash[..8].try_into().unwrap()), nx: r.nx, ny: r.ny, rows: Arc::new(r.rows) };
        let mut cache = self.cache.lock().unwrap();
        cache.push((hash, e.clone()));
        // a request keeps its own images' rows (Arc) whatever leaves the cache
        let mut bytes: usize = cache.iter().map(|(_, e)| e.rows.len() * 4).sum();
        while cache.len() > 1 && (cache.len() > CACHE_ENTRIES || bytes > CACHE_BYTES) {
            bytes -= cache.remove(0).1.rows.len() * 4;
        }
        Ok(e)
    }

    fn cached(&self, hash: &[u8; 32]) -> Option<Encoded> {
        let mut cache = self.cache.lock().unwrap();
        let i = cache.iter().position(|(h, _)| h == hash)?;
        let hit = cache.remove(i);
        let e = hit.1.clone();
        cache.push(hit); // most recently used last
        Some(e)
    }

    /// Strata I7: a picture that became more than 4 times the limit means the encoder is not applying it.
    fn warn_if_over_limit(&self, tokens: usize) {
        if self.max_tokens > 0 && tokens > 4 * self.max_tokens {
            tracing::warn!(
                "images: one picture became {tokens} image tokens, more than 4 times the limit of {} (--vision-max-tokens): the vision encoder is not applying its limit",
                self.max_tokens
            );
        }
    }

    /// Stop the encoder (QUIT); the server is exiting.
    pub fn shutdown(&self) {
        self.encoder.lock().unwrap_or_else(|e| e.into_inner()).shutdown();
    }
}

/// "image k of n: ..." when a request has more than one
fn numbered(e: VisionError, i: usize, n: usize) -> VisionError {
    if n < 2 {
        return e;
    }
    match e {
        VisionError::Image(m) => VisionError::Image(format!("image {} of {n}: {m}", i + 1)),
        other => other,
    }
}

/// An image's bytes from its source: a data: URL or bare base64. This server downloads nothing and reads no files.
pub fn load(source: &str) -> Result<Vec<u8>, String> {
    let b64 = base64::engine::GeneralPurpose::new(
        &base64::alphabet::STANDARD,
        base64::engine::GeneralPurposeConfig::new().with_decode_padding_mode(base64::engine::DecodePaddingMode::Indifferent),
    );
    let clean = |s: &str| -> String { s.chars().filter(|c| !c.is_ascii_whitespace()).collect() };
    let source = source.trim();
    if source.is_empty() {
        return Err("an image part has no image: send it as a data: URL (image_url.url)".into());
    }
    if let Some(rest) = source.strip_prefix("data:") {
        let Some((_, data)) = rest.split_once(',') else { return Err("the image's data: URL could not be read (it has no comma)".into()) };
        return b64.decode(clean(data)).map_err(|e| format!("the image's data: URL could not be read ({e})"));
    }
    if source.starts_with("http://") || source.starts_with("https://") {
        return Err("this server does not download image URLs: send the image inline, as a data: URL (data:image/png;base64,...)".into());
    }
    b64.decode(clean(source))
        .map_err(|_| "an image must be a data: URL or base64 data: this server does not read files or download URLs".into())
}

/// Strata's `Vision.normalize`: what the encoder's decoder (stb_image) reads passes through, a JPEG only when no EXIF
/// orientation turns it; anything else is decoded, turned upright, put on white where it is transparent, and sent
/// as PNG.
pub fn normalize(data: Vec<u8>) -> Result<Vec<u8>, String> {
    let jpeg = data.starts_with(&[0xff, 0xd8, 0xff]);
    if (jpeg && !exif_rotated(&data))
        || data.starts_with(b"\x89PNG\r\n\x1a\n")
        || data.starts_with(b"BM")
        || data.starts_with(b"GIF87a")
        || data.starts_with(b"GIF89a")
    {
        return Ok(data);
    }
    let unreadable = |e: image::ImageError| format!("the image could not be read ({e}): send JPEG, PNG, BMP, GIF or WebP");
    let reader = ImageReader::new(Cursor::new(&data)).with_guessed_format().map_err(|e| format!("the image could not be read ({e})"))?;
    let mut dec = reader.into_decoder().map_err(unreadable)?;
    let orientation = dec.orientation().unwrap_or(Orientation::NoTransforms);
    let mut im = DynamicImage::from_decoder(dec).map_err(unreadable)?;
    im.apply_orientation(orientation);
    let rgb = if im.color().has_alpha() {
        let rgba = im.to_rgba8();
        let mut rgb = image::RgbImage::new(rgba.width(), rgba.height());
        for (o, p) in rgb.pixels_mut().zip(rgba.pixels()) {
            let a = p[3] as u32;
            *o = image::Rgb([0, 1, 2].map(|c| ((p[c] as u32 * a + 255 * (255 - a) + 127) / 255) as u8));
        }
        rgb
    } else {
        im.to_rgb8()
    };
    let mut out = Cursor::new(Vec::new());
    rgb.write_to(&mut out, ImageFormat::Png).map_err(|e| format!("the image could not be converted to PNG ({e})"))?;
    Ok(out.into_inner())
}

/// a JPEG whose EXIF Orientation says it is stored turned (phones' portrait photos): stb_image ignores the tag
fn exif_rotated(data: &[u8]) -> bool {
    image::codecs::jpeg::JpegDecoder::new(Cursor::new(data))
        .and_then(|mut d| d.orientation())
        .is_ok_and(|o| o != Orientation::NoTransforms)
}

/// An SVE1 file: int32 {magic, n_tokens, nx, ny, n_embd} then float32 [n_tokens][n_embd], checked against `width`.
pub fn read_sve(bytes: &[u8], width: usize) -> Result<Rows> {
    if bytes.len() < 20 {
        bail!("{} bytes, shorter than its header", bytes.len());
    }
    let h: Vec<i32> = bytes[..20].chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect();
    if h[0] != SVE_MAGIC {
        bail!("not an SVE1 file (magic {:#x})", h[0]);
    }
    if h[1..].iter().any(|&v| v <= 0) {
        bail!("header {:?}: a count is not positive", &h[1..]);
    }
    let (n, nx, ny, d) = (h[1] as usize, h[2] as usize, h[3] as usize, h[4] as usize);
    if nx * ny != n {
        bail!("{n} rows for a {nx}x{ny} grid");
    }
    if d != width {
        bail!("rows of {d}, the model's are {width}");
    }
    if bytes.len() != 20 + n * d * 4 {
        bail!("{} bytes for {n} rows of {d}", bytes.len());
    }
    let rows = bytes[20..].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    Ok(Rows { nx, ny, rows })
}

/// How the server runs `strata-vision`.
#[derive(Debug, Clone)]
pub struct ProcessArgs {
    pub exe: PathBuf,
    pub mmproj: PathBuf,
    /// the text model's GGUF (its first shard): the encoder opens it vocab-only
    pub model: PathBuf,
    pub gpu: bool,
    /// the image tokens one picture may become (0: no limit)
    pub max_tokens: usize,
    /// CUDA_VISIBLE_DEVICES for the process (None: the server's own)
    pub cuda_devices: Option<String>,
    /// the text model's embedding width (0 = default N_EMBD)
    pub n_embd: usize,
}

/// The encoder process, resident: `READY <n_embd> <reader> [fallback]` once started, then per line on its input
/// `ENC <image> <output>` -> `OK <n> <nx> <ny> <ms>` or `ERR <message>`, and `QUIT`. It runs in its own directory
/// (a run directory under /dev/shm, removed at exit), where the ENC lines name their files.
pub struct Process {
    args: ProcessArgs,
    dir: PathBuf,
    live: Option<Live>,
}

struct Live {
    child: Child,
    stdin: ChildStdin,
    /// its output's lines (a reader thread; disconnected at its end)
    lines: Receiver<String>,
}

/// PID of the active `strata-vision` child process (0 if none), read by signal handlers before `_exit`.
static ACTIVE_PID: AtomicI32 = AtomicI32::new(0);

/// PID of the active `strata-vision` child process, or 0 if none. Async-signal-safe.
pub fn active_pid() -> i32 {
    ACTIVE_PID.load(Ordering::SeqCst)
}

fn clear_active_pid(pid: u32) {
    if let Ok(p) = i32::try_from(pid) {
        let _ = ACTIVE_PID.compare_exchange(p, 0, Ordering::SeqCst, Ordering::SeqCst);
    }
}

impl Process {
    /// Start the encoder and wait for READY (it allocates its GPU memory before it says so).
    pub fn start(args: ProcessArgs) -> Result<Self> {
        reap_stale_dirs();
        let dir = run_dir()?;
        let mut p = Self { args, dir, live: None };
        p.spawn().map_err(anyhow::Error::msg)?;
        Ok(p)
    }

    /// its run directory
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    fn argv(&self) -> Vec<std::ffi::OsString> {
        // the encoder runs in the run directory: a path with a directory in it is made absolute (Strata reader_args)
        let abs = |p: &Path| -> std::ffi::OsString {
            if p.parent().is_some_and(|d| !d.as_os_str().is_empty()) { std::path::absolute(p).unwrap_or_else(|_| p.to_path_buf()).into() } else { p.into() }
        };
        let a = &self.args;
        let mut v = vec![abs(&a.exe), "--mmproj".into(), abs(&a.mmproj), "--model".into(), abs(&a.model)];
        if a.gpu {
            v.push("--gpu".into());
        }
        if a.max_tokens > 0 {
            v.extend(["--max-tokens".into(), a.max_tokens.to_string().into()]);
        }
        v
    }

    fn spawn(&mut self) -> Result<(), String> {
        if !self.dir.is_dir() {
            fs::create_dir_all(&self.dir).map_err(|e| format!("cannot make the vision encoder's directory {}: {e}", self.dir.display()))?;
        }
        let argv = self.argv();
        let mut cmd = Command::new(&argv[0]);
        cmd.args(&argv[1..]).current_dir(&self.dir).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::inherit());
        if let Some(d) = &self.args.cuda_devices {
            cmd.env("CUDA_VISIBLE_DEVICES", d);
        }
        let mut child = cmd
            .spawn()
            .map_err(|e| format!("cannot start the vision encoder {}: {e}", self.args.exe.display()))?;
        let child_pid = child.id();
        if let Ok(p) = i32::try_from(child_pid) {
            ACTIVE_PID.store(p, Ordering::SeqCst);
        }
        let stdin = child.stdin.take().expect("piped");
        let stdout = child.stdout.take().expect("piped");
        let (tx, lines) = mpsc::channel();
        if let Err(e) = std::thread::Builder::new().name("vision-out".into()).spawn(move || {
            let mut r = BufReader::new(stdout);
            let mut buf = vec![];
            loop {
                buf.clear();
                match r.read_until(b'\n', &mut buf) {
                    Ok(0) | Err(_) => return,
                    Ok(_) => {
                        if tx.send(String::from_utf8_lossy(&buf).trim_end().to_string()).is_err() {
                            return;
                        }
                    }
                }
            }
        }) {
            let _ = child.kill();
            let _ = child.wait();
            clear_active_pid(child_pid);
            return Err(format!("cannot start the vision encoder's reader thread: {e}"));
        }
        self.live = Some(Live { child, stdin, lines });
        let t0 = Instant::now();
        let line = match self.answer(&["READY", "ERR"], READY_TIMEOUT) {
            Ok(l) => l,
            Err(Wait::Timeout) => {
                self.kill();
                return Err(format!("the vision encoder did not start: it said nothing for {} s", READY_TIMEOUT.as_secs()));
            }
            Err(Wait::Ended(status)) => return Err(format!("the vision encoder did not start: it exited ({status}); its log is above")),
        };
        if let Some(msg) = line.strip_prefix("ERR") {
            self.kill();
            return Err(format!("the vision encoder did not start: {}", msg.trim()));
        }
        let words: Vec<&str> = line.split_whitespace().collect();
        let want_embd = if self.args.n_embd > 0 { self.args.n_embd } else { N_EMBD };
        let n_embd = words.get(1).and_then(|w| w.parse::<usize>().ok());
        if n_embd != Some(want_embd) {
            self.kill();
            return Err(format!("the vision encoder's rows are {} wide, the model's {want_embd} (is --mmproj this model's?)", words.get(1).unwrap_or(&"?")));
        }
        tracing::info!(
            "vision encoder ready in {:.1} s ({} reader{}, at most {} image tokens a picture, {})",
            t0.elapsed().as_secs_f64(),
            words.get(2).unwrap_or(&"its"),
            if words.get(3..).is_some_and(|w| w.contains(&"fallback")) { ", llama.cpp's in place of Strata's: see its log" } else { "" },
            self.args.max_tokens,
            if self.args.gpu { "GPU" } else { "CPU" }
        );
        Ok(())
    }

    /// The next line on the encoder's output that starts with one of `answers` (other lines are strays: logged and
    /// skipped), within `timeout`.
    fn answer(&mut self, answers: &[&str], timeout: Duration) -> Result<String, Wait> {
        let deadline = Instant::now() + timeout;
        let mut strays = 0usize;
        let live = self.live.as_mut().ok_or(Wait::Ended("not running".into()))?;
        loop {
            match live.lines.recv_timeout(deadline.saturating_duration_since(Instant::now())) {
                Ok(line) if answers.iter().any(|a| line.starts_with(a)) => return Ok(line),
                Ok(line) => {
                    strays += 1;
                    if strays <= STRAY_LOG && !line.trim().is_empty() {
                        tracing::warn!("the vision encoder printed on its output, not an answer: {}", line.chars().take(200).collect::<String>());
                    }
                }
                Err(RecvTimeoutError::Timeout) => return Err(Wait::Timeout),
                Err(RecvTimeoutError::Disconnected) => {
                    let live = self.live.take().expect("live");
                    return Err(Wait::Ended(reap(live)));
                }
            }
        }
    }

    fn alive(&mut self) -> bool {
        self.live.as_mut().is_some_and(|l| matches!(l.child.try_wait(), Ok(None)))
    }

    fn kill(&mut self) {
        if let Some(mut l) = self.live.take() {
            let pid = l.child.id();
            let _ = l.child.kill();
            let _ = l.child.wait();
            clear_active_pid(pid);
        }
    }

    fn exchange(&mut self, img: &str, out: &str) -> Result<String, VisionError> {
        let stopped = |why: String| VisionError::Encoder(format!("the vision encoder stopped ({why}); it starts again with the next image"));
        let live = self.live.as_mut().expect("started");
        if let Err(e) = writeln!(live.stdin, "ENC {img} {out}").and_then(|_| live.stdin.flush()) {
            let why = format!("its input: {e}");
            self.kill();
            return Err(stopped(why));
        }
        match self.answer(&["OK", "ERR"], ENCODE_TIMEOUT) {
            Ok(line) => Ok(line),
            Err(Wait::Timeout) => {
                self.kill();
                Err(stopped(format!("it said nothing for {} s and was ended", ENCODE_TIMEOUT.as_secs())))
            }
            Err(Wait::Ended(status)) => Err(stopped(format!("{status}; its log is above"))),
        }
    }
}

enum Wait {
    Timeout,
    /// the encoder's output ended: its exit status
    Ended(String),
}

/// the exit status of an encoder whose output has ended
fn reap(mut l: Live) -> String {
    let pid = l.child.id();
    for _ in 0..40 {
        if let Ok(Some(s)) = l.child.try_wait() {
            clear_active_pid(pid);
            return s.to_string();
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    let _ = l.child.kill();
    let res = l.child.wait().map_or_else(|e| e.to_string(), |s| format!("its output closed; {s}"));
    clear_active_pid(pid);
    res
}

impl Encoder for Process {
    fn encode(&mut self, key: &str, data: &[u8]) -> Result<Rows, VisionError> {
        if !self.alive() {
            self.kill();
            tracing::info!("starting the vision encoder again");
            self.spawn().map_err(|e| VisionError::Encoder(format!("the vision encoder could not be started again: {e}")))?;
        }
        let (img, out) = (format!("{key}.img"), format!("{key}.sve"));
        let (img_path, out_path) = (self.dir.join(&img), self.dir.join(&out));
        fs::write(&img_path, data).map_err(|e| VisionError::Encoder(format!("cannot write {}: {e}", img_path.display())))?;
        let line = self.exchange(&img, &out);
        let _ = fs::remove_file(&img_path);
        let line = line?;
        if let Some(msg) = line.strip_prefix("ERR") {
            let _ = fs::remove_file(&out_path);
            return Err(VisionError::Image(format!("the image could not be read: {}", msg.trim())));
        }
        let bytes = fs::read(&out_path);
        let _ = fs::remove_file(&out_path);
        let want_embd = if self.args.n_embd > 0 { self.args.n_embd } else { N_EMBD };
        let bad = |e: String| VisionError::Encoder(format!("the vision encoder's output for an image is not usable: {e}"));
        let rows = read_sve(&bytes.map_err(|e| bad(format!("{}: {e}", out_path.display())))?, want_embd).map_err(|e| bad(e.to_string()))?;
        let said: Vec<usize> = line.split_whitespace().skip(1).take(3).filter_map(|w| w.parse().ok()).collect();
        if said != [rows.nx * rows.ny, rows.nx, rows.ny] {
            return Err(bad(format!("it answered {line:?} for a {}x{} file", rows.nx, rows.ny)));
        }
        Ok(rows)
    }

    fn shutdown(&mut self) {
        if let Some(mut l) = self.live.take() {
            let pid = l.child.id();
            let _ = writeln!(l.stdin, "QUIT").and_then(|_| l.stdin.flush());
            drop(l.stdin);
            let t = Instant::now();
            while t.elapsed() < Duration::from_secs(10) && matches!(l.child.try_wait(), Ok(None)) {
                std::thread::sleep(Duration::from_millis(50));
            }
            let _ = l.child.kill();
            let _ = l.child.wait();
            clear_active_pid(pid);
        }
        let _ = fs::remove_dir_all(&self.dir);
    }
}

impl Drop for Process {
    fn drop(&mut self) {
        Encoder::shutdown(self);
    }
}

/// Remove stale `luma-vision-<old_pid>-*` directories in `/dev/shm` and `temp_dir` whose owner PID is dead.
fn reap_stale_dirs() {
    let me = std::process::id();
    let mut roots = vec![PathBuf::from("/dev/shm")];
    let tmp = std::env::temp_dir();
    if tmp != Path::new("/dev/shm") {
        roots.push(tmp);
    }
    for root in roots {
        reap_stale_in(&root, me);
    }
}

fn reap_stale_in(root: &Path, me: u32) {
    let Ok(entries) = fs::read_dir(root) else { return };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(s) = name.to_str() else { continue };
        let Some(rest) = s.strip_prefix("luma-vision-") else { continue };
        let Some((pid_s, _)) = rest.split_once('-') else { continue };
        let Ok(pid) = pid_s.parse::<u32>() else { continue };
        if pid == 0 || pid == me || pid > i32::MAX as u32 {
            continue;
        }
        // SAFETY: kill(pid, 0) probes process existence without sending a signal.
        let rc = unsafe { libc::kill(pid as libc::pid_t, 0) };
        if rc == -1 && std::io::Error::last_os_error().raw_os_error() == Some(libc::ESRCH) {
            let p = entry.path();
            if fs::remove_dir_all(&p).is_ok() {
                tracing::info!("reaped stale vision directory {}", p.display());
            }
        }
    }
}

/// The encoder's run directory: /dev/shm/luma-vision-<pid>-<n>, else in the temp directory; one a dead process of
/// the same pid left is emptied.
fn run_dir() -> Result<PathBuf> {
    static N: AtomicUsize = AtomicUsize::new(0);
    let name = format!("luma-vision-{}-{}", std::process::id(), N.fetch_add(1, Ordering::Relaxed));
    let tmp = std::env::temp_dir().join(&name);
    for dir in [Path::new("/dev/shm").join(&name), tmp.clone()] {
        let _ = fs::remove_dir_all(&dir);
        if fs::create_dir_all(&dir).is_ok() {
            return Ok(dir);
        }
    }
    fs::create_dir_all(&tmp).with_context(|| format!("cannot make the vision encoder's directory {}", tmp.display()))?;
    Ok(tmp)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One row a picture, its values the picture's first pixel; counts the calls
    struct Pixel(Arc<AtomicUsize>);
    impl Encoder for Pixel {
        fn encode(&mut self, _: &str, data: &[u8]) -> Result<Rows, VisionError> {
            self.0.fetch_add(1, Ordering::Relaxed);
            let p = image::load_from_memory(data).unwrap().to_rgb8().get_pixel(0, 0)[0];
            Ok(Rows { nx: 1, ny: 1, rows: vec![p as f32; 4] })
        }
    }

    #[test]
    fn known_sources_give_their_own_rows() {
        let url = |v: u8| {
            let mut b = Cursor::new(Vec::new());
            image::RgbImage::from_pixel(8, 8, image::Rgb([v; 3])).write_to(&mut b, ImageFormat::WebP).unwrap();
            format!("data:image/webp;base64,{}", base64::engine::general_purpose::STANDARD.encode(b.get_ref()))
        };
        let calls = Arc::new(AtomicUsize::new(0));
        let v = Vision::with_dim(Box::new(Pixel(calls.clone())), 0, 4);
        let ask = |p: &[u8]| -> Vec<(u64, f32)> { v.encode_all(&p.iter().map(|&p| url(p)).collect::<Vec<_>>()).unwrap().iter().map(|e| (e.key, e.rows[0])).collect() };
        let first = ask(&[10, 20]);
        assert_eq!(first.iter().map(|e| e.1).collect::<Vec<_>>(), [10.0, 20.0]);
        // the second picture exchanged in place
        let next = ask(&[10, 99]);
        assert_eq!((next[0], next[1].1), (first[0], 99.0));
        assert_ne!(next[1].0, first[1].0);
        assert_eq!(calls.load(Ordering::Relaxed), 3);
        // a source whose rows have left the cache is encoded again, to the same
        v.cache.lock().unwrap().clear();
        assert_eq!(ask(&[10, 20]), first);
        assert_eq!((calls.load(Ordering::Relaxed), v.sources.lock().unwrap().len()), (5, 3));
    }

    #[test]
    fn reap_stale_removes_only_dead_pid_dirs() {
        let root = std::env::temp_dir().join(format!("luma-vision-reap-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        let me = std::process::id();
        // Spawn and immediately reap a short-lived child to get a guaranteed-dead PID.
        let mut child = Command::new("true").spawn().unwrap();
        let dead_pid = child.id();
        let _ = child.wait();
        let dead_dir = root.join(format!("luma-vision-{dead_pid}-0"));
        let live_dir = root.join(format!("luma-vision-{me}-0"));
        let other_dir = root.join("unrelated-dir");
        for d in [&dead_dir, &live_dir, &other_dir] {
            fs::create_dir_all(d).unwrap();
        }
        reap_stale_in(&root, me);
        assert!(!dead_dir.exists(), "dead PID vision dir should be reaped");
        assert!(live_dir.exists(), "own PID vision dir must stay");
        assert!(other_dir.exists(), "unrelated dir must stay");
        let _ = fs::remove_dir_all(&root);
    }
}
