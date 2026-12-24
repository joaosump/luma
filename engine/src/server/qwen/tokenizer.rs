//! The Qwen3.8 (`qwen4exp`) tokenizer, built from the GGUF's metadata: byte-level BPE (`tokenizer.ggml.tokens` and
//! `merges`) behind llama.cpp's `qwen35` pre-tokenizer regex, with the CONTROL (type 3) and USER_DEFINED (type 4)
//! tokens matched as literals. Encoding follows Strata's `tools/strata_tokenizer.py` (the server's reference, itself
//! checked against llama.cpp): a prompt is split at literal matches, each stretch between two of them is BPE'd on its
//! own, and a match that starts inside a `plain` span (a tag quoted inside a message) is text. The ids of the long
//! stretches are kept (`Stretches`): an agent's next turn sends its whole conversation again.

use std::collections::HashMap;
use std::path::Path;

use aho_corasick::{AhoCorasick, MatchKind};
use anyhow::{Context, Result, anyhow, bail};
use tokenizers::models::bpe::BPE;
use tokenizers::pre_tokenizers::byte_level::ByteLevel;
use tokenizers::pre_tokenizers::sequence::Sequence;
use tokenizers::pre_tokenizers::split::{Split, SplitPattern};
use tokenizers::{
    AddedToken, Model, OffsetReferential, OffsetType, PreTokenizedString, PreTokenizer, SplitDelimiterBehavior, Tokenizer,
};

use crate::gguf::Value;
use crate::server::stretches::Stretches;

/// llama.cpp `LLAMA_VOCAB_PRE_TYPE_QWEN35` (src/llama-vocab.cpp): QWEN3's split with `\p{M}` beside `\p{L}`.
pub const QWEN35_PATTERN: &str = concat!(
    r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])",
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+",
    r"|\p{N}",
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*",
    r"|\s*[\r\n]+",
    r"|\s+(?!\S)",
    r"|\s+",
);

/// GGUF token types
pub const TYPE_CONTROL: u32 = 3;
pub const TYPE_USER_DEFINED: u32 = 4;

pub struct QwenTokenizer {
    /// The same vocabulary as a `tokenizers::Tokenizer` (BPE, pre-tokenizer, the literals as added tokens): what the
    /// rest of the server (mock engine, hesitation ids) reads, and the plain BPE of `encode`.
    pub hf: std::sync::Arc<Tokenizer>,
    /// token id -> its bytes (a literal's text; otherwise the byte-level alphabet mapped back)
    bytes: Vec<Box<[u8]>>,
    /// every type 3 / type 4 literal, leftmost-longest
    literals: AhoCorasick,
    literal_ids: Vec<u32>,
    /// CONTROL literals' text, in id order (`<|endoftext|>`, `<|im_start|>`, ...)
    pub controls: Vec<String>,
    ids: HashMap<String, u32>,
    /// earlier prompts' long stretches and their ids (None: QW_TOK_CACHE_MB=0)
    stretches: Option<Stretches>,
}

/// GPT-2's byte -> printable character map.
fn byte_to_unicode() -> [char; 256] {
    let mut bs: Vec<u32> = (0x21..0x7f).chain(0xa1..0xad).chain(0xae..0x100).collect();
    let mut cs = bs.clone();
    let mut n = 0;
    for b in 0..256u32 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut out = ['\0'; 256];
    for (b, c) in bs.into_iter().zip(cs) {
        out[b as usize] = char::from_u32(c).unwrap();
    }
    out
}

impl QwenTokenizer {
    /// From the metadata of a GGUF (the first shard of a split model).
    pub fn from_gguf_metadata(kv: &HashMap<String, Value>) -> Result<Self> {
        let strs = |k: &str| -> Result<Vec<String>> {
            match kv.get(k) {
                Some(Value::Arr(v)) => v.iter().map(|x| x.as_str().map(str::to_string).with_context(|| format!("{k}: not a string"))).collect(),
                _ => bail!("GGUF has no {k}: it carries no tokenizer"),
            }
        };
        let model = kv.get("tokenizer.ggml.model").and_then(|v| v.as_str()).unwrap_or("");
        if model != "gpt2" {
            bail!("expected a byte-level BPE tokenizer (tokenizer.ggml.model gpt2), got {model:?}");
        }
        let pre = kv.get("tokenizer.ggml.pre").and_then(|v| v.as_str()).unwrap_or("");
        if pre != "qwen35" && pre != "qwen4" {
            bail!("expected the qwen35 or qwen4 pre-tokenizer, got {pre:?}");
        }
        let types = match kv.get("tokenizer.ggml.token_type") {
            Some(Value::Arr(v)) => v
                .iter()
                .map(|x| match x {
                    Value::I32(i) => Ok(*i as u32),
                    other => other.as_u64().map(|u| u as u32).context("token_type: not an integer"),
                })
                .collect::<Result<Vec<_>>>()?,
            _ => bail!("GGUF has no tokenizer.ggml.token_type"),
        };
        Self::from_parts_ext(strs("tokenizer.ggml.tokens")?, strs("tokenizer.ggml.merges")?, types, pre == "qwen4")
    }

    pub fn from_gguf(path: &Path) -> Result<Self> {
        Self::from_gguf_metadata(&crate::gguf::read_metadata(path)?)
    }

    pub fn from_parts(tokens: Vec<String>, merges: Vec<String>, types: Vec<u32>) -> Result<Self> {
        Self::from_parts_ext(tokens, merges, types, false)
    }

    pub fn from_parts_ext(tokens: Vec<String>, merges: Vec<String>, types: Vec<u32>, ignore_merges: bool) -> Result<Self> {
        if types.len() != tokens.len() {
            bail!("{} token types for {} tokens", types.len(), tokens.len());
        }
        let vocab: tokenizers::models::bpe::Vocab = tokens.iter().enumerate().map(|(i, t)| (t.clone(), i as u32)).collect();
        if vocab.len() != tokens.len() {
            bail!("vocabulary has duplicate tokens");
        }
        let merges = merges
            .iter()
            .enumerate()
            .map(|(i, m)| m.split_once(' ').map(|(a, b)| (a.to_string(), b.to_string())).with_context(|| format!("merge {i} is not a pair: {m:?}")))
            .collect::<Result<Vec<_>>>()?;
        let bpe = BPE::builder().vocab_and_merges(vocab, merges).ignore_merges(ignore_merges).build().map_err(|e| anyhow!("BPE: {e}"))?;
        let mut tok = Tokenizer::new(bpe);
        let split = Split::new(SplitPattern::Regex(QWEN35_PATTERN.into()), SplitDelimiterBehavior::Isolated, false).map_err(|e| anyhow!("{e}"))?;
        tok.with_pre_tokenizer(Some(Sequence::new(vec![split.into(), ByteLevel::new(false, false, false).into()])));
        tok.with_decoder(Some(ByteLevel::new(false, false, false)));
        // CONTROL literals are special (decode can skip them); USER_DEFINED ones (`<think>`, `<tool_call>`) are not
        let added = |ty: u32, special: bool| {
            tokens
                .iter()
                .zip(&types)
                .filter(move |(_, t)| **t == ty)
                .map(move |(s, _)| AddedToken::from(s.clone(), special).normalized(false))
                .collect::<Vec<_>>()
        };
        tok.add_special_tokens(added(TYPE_CONTROL, true)).map_err(|e| anyhow!("{e}"))?;
        tok.add_tokens(added(TYPE_USER_DEFINED, false)).map_err(|e| anyhow!("{e}"))?;
        Self::wrap(tok)
    }

    /// From a `tokenizers` JSON written by `from_parts` (the test fixture): CONTROL = special added tokens,
    /// USER_DEFINED = the other added tokens.
    pub fn from_hf(tok: Tokenizer) -> Result<Self> {
        Self::wrap(tok)
    }

    fn wrap(tok: Tokenizer) -> Result<Self> {
        let n = tok.get_vocab_size(true);
        let added = tok.get_added_tokens_decoder();
        let b2u = byte_to_unicode();
        let mut u2b: HashMap<char, u8> = HashMap::new();
        for (b, c) in b2u.iter().enumerate() {
            u2b.insert(*c, b as u8);
        }
        let mut bytes = Vec::with_capacity(n);
        let mut ids = HashMap::with_capacity(n);
        let mut lits: Vec<(String, u32)> = vec![];
        let mut controls: Vec<(u32, String)> = vec![];
        for id in 0..n as u32 {
            let Some(t) = tok.id_to_token(id) else {
                bytes.push(Box::from(&[][..]));
                continue;
            };
            if let Some(a) = added.get(&id) {
                bytes.push(t.as_bytes().into());
                if !t.is_empty() {
                    lits.push((t.clone(), id));
                }
                if a.special {
                    controls.push((id, t.clone()));
                }
            } else {
                let b: Vec<u8> = t.chars().map(|c| u2b.get(&c).copied().with_context(|| format!("token {id} {t:?}: not byte-level"))).collect::<Result<_>>()?;
                bytes.push(b.into());
            }
            ids.insert(t, id);
        }
        controls.sort();
        let literals = AhoCorasick::builder().match_kind(MatchKind::LeftmostLongest).build(lits.iter().map(|(s, _)| s.as_str()))?;
        let mut t = Self {
            hf: std::sync::Arc::new(tok),
            bytes,
            literals,
            literal_ids: lits.iter().map(|(_, i)| *i).collect(),
            controls: controls.into_iter().map(|(_, s)| s).collect(),
            ids,
            stretches: None,
        };
        t.set_stretch_cache(std::env::var("QW_TOK_CACHE_MB").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(64) << 20);
        Ok(t)
    }

    /// Keep up to `bytes` of earlier prompts' stretches and their ids (`Stretches`); 0: none, every stretch BPE'd
    /// each time. Either way the same ids.
    pub fn set_stretch_cache(&mut self, bytes: usize) {
        self.stretches = Stretches::new(bytes);
    }

    pub fn token_id(&self, s: &str) -> Option<u32> {
        self.ids.get(s).copied()
    }

    pub fn vocab_size(&self) -> usize {
        self.bytes.len()
    }

    /// The raw bytes of one token (a character can be split across tokens).
    pub fn token_bytes(&self, id: u32) -> &[u8] {
        self.bytes.get(id as usize).map(|b| &b[..]).unwrap_or(&[])
    }

    /// The text of `ids` (invalid UTF-8 as U+FFFD).
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut b = vec![];
        for &i in ids {
            b.extend_from_slice(self.token_bytes(i));
        }
        String::from_utf8_lossy(&b).into_owned()
    }

    /// Tokenize a rendered prompt: every literal (CONTROL and USER_DEFINED) is its token, except one that starts inside a
    /// `plain` (start, end) byte span, which stays text with the stretch around it (Strata's `encode(parse_special=True,
    /// plain=...)`).
    pub fn encode(&self, text: &str, plain: &[(usize, usize)]) -> Result<Vec<u32>> {
        let mut spans: Vec<(usize, usize)> = plain.to_vec();
        spans.sort_unstable();
        let mut next = 0usize;
        let mut plain_end = 0usize;
        let mut out = vec![];
        let mut pos = 0;
        let stamp = self.stretches.as_ref().map_or(0, |c| c.tick());
        for m in self.literals.find_iter(text) {
            let start = m.start();
            while next < spans.len() && spans[next].0 <= start {
                plain_end = plain_end.max(spans[next].1);
                next += 1;
            }
            if start < plain_end {
                continue;
            }
            if start > pos {
                self.stretch(&text[pos..start], stamp, &mut out)?;
            }
            out.push(self.literal_ids[m.pattern().as_usize()]);
            pos = m.end();
        }
        if pos < text.len() {
            self.stretch(&text[pos..], stamp, &mut out)?;
        }
        Ok(out)
    }

    /// `encode_plain` of a stretch, or its kept ids (`Stretches`)
    fn stretch(&self, text: &str, stamp: u64, out: &mut Vec<u32>) -> Result<()> {
        match &self.stretches {
            Some(c) => c.ids(text, stamp, out, |t, out| self.encode_plain(t, out)),
            None => self.encode_plain(text, out),
        }
    }

    /// Byte-level BPE of a stretch with no literal in it (the pre-tokenizer splits it, the model merges each piece).
    fn encode_plain(&self, text: &str, out: &mut Vec<u32>) -> Result<()> {
        let mut pts = PreTokenizedString::from(text);
        let pre = self.hf.get_pre_tokenizer().context("tokenizer has no pre-tokenizer")?;
        pre.pre_tokenize(&mut pts).map_err(|e| anyhow!("pre-tokenize: {e}"))?;
        let model = self.hf.get_model();
        pts.tokenize(|n| model.tokenize(n.get())).map_err(|e| anyhow!("bpe: {e}"))?;
        for (_, _, toks) in pts.get_splits(OffsetReferential::Original, OffsetType::Byte) {
            out.extend(toks.iter().flatten().map(|t| t.id));
        }
        Ok(())
    }
}

/// Incremental UTF-8 decode of generated tokens (Strata's Detokenizer): complete characters come out, a character split
/// across tokens is held until it is whole, and invalid bytes become U+FFFD as a whole-text lossy decode makes them.
#[derive(Default)]
pub struct Detokenizer {
    held: Vec<u8>,
}

impl Detokenizer {
    pub fn push(&mut self, bytes: &[u8]) -> String {
        self.held.extend_from_slice(bytes);
        let mut out = String::new();
        let mut rest: &[u8] = &self.held;
        loop {
            match std::str::from_utf8(rest) {
                Ok(s) => {
                    out.push_str(s);
                    rest = &[];
                    break;
                }
                Err(e) => {
                    let good = e.valid_up_to();
                    out.push_str(std::str::from_utf8(&rest[..good]).unwrap());
                    match e.error_len() {
                        Some(n) => {
                            out.push('\u{fffd}');
                            rest = &rest[good + n..];
                        }
                        None => {
                            rest = &rest[good..];
                            break;
                        }
                    }
                }
            }
        }
        self.held = rest.to_vec();
        out
    }

    /// A character's first bytes are held.
    pub fn pending(&self) -> bool {
        !self.held.is_empty()
    }
}
