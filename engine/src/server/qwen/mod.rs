//! The Qwen3.8-Flash-Next (GGUF architecture `qwen4exp`) family of the server: its tokenizer, chat template, request
//! conversion and output parser, behaving as Strata's serve/server.py does for this model (the server it replaces).
//! Only /v1/chat/completions is served for this family; the engine behind it is any `Engine` (server/engine.rs).

pub mod chat;
pub mod messages;
pub mod parser;
pub mod pyjson;
pub mod request;
pub mod template;
pub mod tokenizer;
pub mod vision;

use std::path::Path;

use anyhow::{Context, Result, bail, ensure};

use crate::qwen::image::{IMAGE_PAD, QwenImage};
use request::{BadRequest, Converted};
use template::ChatTemplate;
use tokenizer::QwenTokenizer;

/// GGUF `general.architecture` of the models this family serves.
pub const ARCH: &str = "qwen4exp";
pub const IM_END: &str = "<|im_end|>";
pub const END_OF_TEXT: &str = "<|endoftext|>";
pub const VISION_START: &str = "<|vision_start|>";
pub const IMAGE_PAD_TEXT: &str = "<|image_pad|>";

/// A request ready for the engine (Qwen::prepare).
pub struct Prepared {
    pub conv: Converted,
    /// the opening of the call `tool_choice` forces
    pub force: Option<String>,
    pub prompt: String,
    /// one `<|image_pad|>` per image of `conv.images` (Qwen::expand_images makes them their rows' runs)
    pub ids: Vec<u32>,
}

pub struct Qwen {
    pub tok: QwenTokenizer,
    pub template: ChatTemplate,
    /// precompiled literal-tag matcher (request::LiteralMatcher)
    literals: request::LiteralMatcher,
    /// `<|im_end|>`, `<|endoftext|>`
    pub stop_ids: Vec<u32>,
    /// the image encoder (`--mmproj`): None = text only
    pub vision: Option<vision::Vision>,
    /// the text model's embedding width (from GGUF `qwen4exp.embedding_length`, default 2560)
    pub n_embd: usize,
}

/// The `general.architecture` of a GGUF (the first shard of a split model).
pub fn gguf_architecture(path: &Path) -> Result<String> {
    let kv = crate::gguf::read_metadata(path)?;
    kv.get("general.architecture").and_then(|v| v.as_str()).map(str::to_string).context("GGUF has no general.architecture")
}

impl Qwen {
    pub fn new(tok: QwenTokenizer, template_source: String) -> Result<Self> {
        let stop_ids = [IM_END, END_OF_TEXT].iter().map(|t| tok.token_id(t).with_context(|| format!("tokenizer has no {t}"))).collect::<Result<_>>()?;
        let literals = request::LiteralMatcher::from_controls(&tok.controls);
        Ok(Self { template: ChatTemplate::new(template_source)?, tok, literals, stop_ids, vision: None, n_embd: vision::N_EMBD })
    }

    /// Image input through `v`.
    pub fn with_vision(mut self, v: vision::Vision) -> Result<Self> {
        ensure!(self.tok.token_id(IMAGE_PAD_TEXT) == Some(IMAGE_PAD), "the tokenizer's {IMAGE_PAD_TEXT} is not token {IMAGE_PAD}");
        ensure!(self.tok.token_id(VISION_START).is_some(), "the tokenizer has no {VISION_START}");
        self.vision = Some(v);
        Ok(self)
    }

    /// Tokenizer and chat template from the model's GGUF; `template` overrides the GGUF's chat template.
    pub fn from_gguf(path: &Path, template: Option<&Path>) -> Result<Self> {
        let kv = crate::gguf::read_metadata(path)?;
        let arch = kv.get("general.architecture").and_then(|v| v.as_str()).unwrap_or("");
        if arch != ARCH {
            bail!("{}: general.architecture is {arch:?}, not {ARCH}", path.display());
        }
        let tok = QwenTokenizer::from_gguf_metadata(&kv)?;
        let src = match template {
            Some(p) => std::fs::read_to_string(p).with_context(|| format!("read {}", p.display()))?,
            None => kv.get("tokenizer.chat_template").and_then(|v| v.as_str()).context("GGUF has no tokenizer.chat_template")?.to_string(),
        };
        let mut q = Self::new(tok, src)?;
        if let Some(dim) = kv.get("qwen4exp.embedding_length").and_then(|v| v.as_u64()) {
            q.n_embd = dim as usize;
        }
        Ok(q)
    }

    /// The rendered prompt and its ids (Strata's Service.encode_prompt): a literal tag written inside a message is
    /// encoded as the text it is, only the template's own tags are tokens.
    pub fn encode_prompt(&self, conv: &Converted) -> Result<(String, Vec<u32>), BadRequest> {
        let (marked_msgs, tools, changed) = self.literals.mark_cow(&conv.messages, conv.tools.as_deref());
        let prompt = match marked_msgs {
            None => {
                let n = conv.messages.len();
                let has_empty = n > 1 && conv.messages[..n - 1].iter().any(request::is_empty_assistant_turn);
                if has_empty {
                    let kept: Vec<&serde_json::Value> = conv
                        .messages
                        .iter()
                        .enumerate()
                        .filter(|(i, m)| *i == n - 1 || !request::is_empty_assistant_turn(m))
                        .map(|(_, m)| m)
                        .collect();
                    self.template.render_refs(&kept, tools.as_deref(), true, &conv.kwargs)
                } else {
                    self.template.render(&conv.messages, tools.as_deref(), true, &conv.kwargs)
                }
            }
            Some(msgs) => {
                let n = msgs.len();
                let kept: Vec<&serde_json::Value> = msgs
                    .iter()
                    .enumerate()
                    .filter(|(i, m)| *i == n - 1 || !request::is_empty_assistant_turn(m))
                    .map(|(_, m)| m.as_ref())
                    .collect();
                self.template.render_refs(&kept, tools.as_deref(), true, &conv.kwargs)
            }
        }
        .map_err(BadRequest)?;
        let (prompt, plain) = if changed { self.literals.unmark_owned(prompt) } else { (prompt, vec![]) };
        let ids = self.tok.encode(&prompt, &plain).map_err(|e| BadRequest(format!("tokenizer: {e}")))?;
        Ok((prompt, ids))
    }

    /// A Chat Completions request's prompt, as Strata's `_openai` + `Service.prepare` build it: the template's inputs
    /// (`tool_choice: "none"` offers no tools), the forced call's opening (`tool_choice` required / named; without
    /// thinking it ends the prompt), the rendered prompt and its ids. A request with images needs the encoder.
    pub fn prepare(&self, req: &request::Obj) -> Result<Prepared, BadRequest> {
        let mut conv = request::openai_to_messages(req)?;
        if conv.messages.is_empty() {
            return Err("messages must be a non-empty list of objects".into());
        }
        if let (Some((i, _)), None) = (conv.images.first(), &self.vision) {
            return Err(BadRequest(format!("messages[{i}] has an image: this server was started without --mmproj (text only)")));
        }
        if request::tool_choice_of(req.get("tool_choice")).0 == "none" {
            conv.tools = None;
        }
        let force = request::forced_call(req.get("tool_choice"), conv.tools.as_deref());
        let (prompt, mut ids) = self.encode_prompt(&conv)?;
        if let (Some(f), false) = (&force, conv.kwargs.thinking()) {
            ids.extend(self.tok.encode(f, &[]).map_err(|e| BadRequest(format!("tokenizer: {e}")))?);
        }
        Ok(Prepared { conv, force, prompt, ids })
    }

    /// Strata's expansion in `Service.prepare`: each `<|image_pad|>` the template wrote for an image (right after
    /// `<|vision_start|>`) becomes its image's nx * ny pads, in order; a pad anywhere else is its text. Returns the
    /// prompt and its images, checked as the engine places them (qwen::image::plan).
    pub fn expand_images(&self, ids: &[u32], encoded: &[vision::Encoded]) -> Result<(Vec<u32>, Vec<QwenImage>), BadRequest> {
        let mismatch = || BadRequest("the prompt and its images do not match".into());
        let start = self.tok.token_id(VISION_START).ok_or_else(mismatch)?;
        let literal = self.tok.encode(IMAGE_PAD_TEXT, &[(0, IMAGE_PAD_TEXT.len())]).map_err(|e| BadRequest(format!("tokenizer: {e}")))?;
        let n: usize = encoded.iter().map(|e| e.nx * e.ny).sum();
        let mut out = Vec::with_capacity(ids.len() + n);
        let mut images = Vec::with_capacity(encoded.len());
        for (j, &t) in ids.iter().enumerate() {
            if t == IMAGE_PAD && j > 0 && ids[j - 1] == start {
                let e = encoded.get(images.len()).ok_or_else(mismatch)?;
                images.push(QwenImage { start: out.len(), nx: e.nx, ny: e.ny, key: e.key, rows: e.rows.clone() });
                out.resize(out.len() + e.nx * e.ny, IMAGE_PAD);
            } else if t == IMAGE_PAD {
                out.extend_from_slice(&literal);
            } else {
                out.push(t);
            }
        }
        if images.len() != encoded.len() {
            return Err(mismatch());
        }
        let n_embd = self.vision.as_ref().map_or(self.n_embd, |v| v.n_embd());
        crate::qwen::image::plan(&out, &images, n_embd).map_err(|e| BadRequest(format!("the prompt and its images do not match: {e}")))?;
        Ok((out, images))
    }
}
