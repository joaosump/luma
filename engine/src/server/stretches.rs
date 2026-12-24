//! The token ids of earlier prompts' text, kept between requests: a prompt is cut at its special tokens and each stretch
//! between two of them is tokenized on its own, a pure function of its text. So a kept stretch's ids are the ids it gets
//! again, and an agent's next turn, which sends the whole conversation again, tokenizes only its new messages.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use aho_corasick::{AhoCorasick, MatchKind};
use anyhow::{Result, anyhow};
use tokenizers::Tokenizer;

/// stretches shorter than this are tokenized every time (a lookup costs about what they do)
const STRETCH_MIN: usize = 8;

/// The stretches of earlier prompts with their ids, up to `cap` bytes (`size`), the least recently used dropped first.
pub struct Stretches(Mutex<Kept>);

struct Kept {
    map: HashMap<Box<str>, (Box<[u32]>, u64)>,
    bytes: usize,
    cap: usize,
    clock: u64,
}

impl Stretches {
    /// None at 0 bytes
    pub fn new(cap: usize) -> Option<Self> {
        (cap > 0).then(|| Self(Mutex::new(Kept { map: HashMap::new(), bytes: 0, cap, clock: 0 })))
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Kept> {
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The cache's clock: one tick a prompt
    pub fn tick(&self) -> u64 {
        let mut c = self.lock();
        c.clock += 1;
        c.clock
    }

    /// `text`'s ids appended to `out`: kept ones, else `encode`'s, kept from now on. `stamp`: the prompt's `tick`
    pub fn ids(&self, text: &str, stamp: u64, out: &mut Vec<u32>, encode: impl FnOnce(&str, &mut Vec<u32>) -> Result<()>) -> Result<()> {
        if text.len() < STRETCH_MIN {
            return encode(text, out);
        }
        if let Some(e) = self.lock().map.get_mut(text) {
            e.1 = stamp;
            out.extend_from_slice(&e.0);
            return Ok(());
        }
        // tokenized outside the lock (other requests encode meanwhile)
        let n = out.len();
        encode(text, out)?;
        self.lock().insert(text, &out[n..], stamp);
        Ok(())
    }
}

/// The bytes a kept stretch takes: its text, its ids and about what its entry does
fn size(text: &str, ids: &[u32]) -> usize {
    text.len() + 4 * ids.len() + 64
}

impl Kept {
    fn insert(&mut self, text: &str, ids: &[u32], stamp: u64) {
        let n = size(text, ids);
        if n > self.cap || self.map.contains_key(text) {
            return;
        }
        self.bytes += n;
        self.map.insert(text.into(), (ids.into(), stamp));
        if self.bytes <= self.cap {
            return;
        }
        // the least recently used down to 3/4 of the cap
        let mut by: Vec<(u64, usize)> = self.map.iter().map(|(k, e)| (e.1, size(k, &e.0))).collect();
        by.sort_unstable();
        let need = self.bytes - self.cap * 3 / 4;
        let (mut freed, mut upto) = (0, 0);
        for (s, n) in by {
            if freed >= need {
                break;
            }
            freed += n;
            upto = s;
        }
        self.map.retain(|_, e| e.1 > upto);
        self.bytes = self.map.iter().map(|(k, e)| size(k, &e.0)).sum();
    }
}

/// A Hugging Face tokenizer that keeps the stretches between its added tokens: `Tokenizer::encode(text, false)`'s ids.
pub struct PromptTokenizer {
    tok: Arc<Tokenizer>,
    /// the added tokens as the tokenizer looks for them, first those matched in the raw text, then, between them, those
    /// matched in the normalized text, with their ids; None: this tokenizer's prompts are tokenized whole
    kept: Option<([(AhoCorasick, Vec<u32>); 2], Stretches)>,
}

impl PromptTokenizer {
    /// Up to `cap` bytes kept (0: none)
    pub fn new(tok: Arc<Tokenizer>, cap: usize) -> Result<Self> {
        // no normalizer (or an empty chain) and no added token that depends on the text around it: a stretch is then
        // tokenized the same alone as in its prompt
        let normalizer = serde_json::to_value(tok.get_normalizer())?;
        let plain = normalizer.is_null() || normalizer["normalizers"].as_array().is_some_and(|v| v.is_empty());
        let added = tok.get_added_tokens_decoder();
        let whole = !plain || tok.get_truncation().is_some() || tok.get_padding().is_some() || added.values().any(|t| t.single_word || t.lstrip || t.rstrip);
        let kept = match Stretches::new(cap).filter(|_| !whole) {
            Some(c) => {
                let find = |normalized: bool| -> Result<(AhoCorasick, Vec<u32>)> {
                    let (ids, text): (Vec<u32>, Vec<&str>) = added.iter().filter(|(_, t)| t.normalized == normalized && !t.content.is_empty()).map(|(&i, t)| (i, t.content.as_str())).unzip();
                    Ok((AhoCorasick::builder().match_kind(MatchKind::LeftmostLongest).build(text)?, ids))
                };
                Some(([find(false)?, find(true)?], c))
            }
            None => None,
        };
        Ok(Self { tok, kept })
    }

    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let whole = |t: &str, out: &mut Vec<u32>| -> Result<()> {
            out.extend_from_slice(self.tok.encode_fast(t, false).map_err(|e| anyhow!("{e}"))?.get_ids());
            Ok(())
        };
        let mut out = vec![];
        let Some(([raw, normalized], cache)) = &self.kept else {
            whole(text, &mut out)?;
            return Ok(out);
        };
        let stamp = cache.tick();
        cut(raw, text, &mut out, &mut |t, out| cut(normalized, t, out, &mut |t, out| cache.ids(t, stamp, out, whole)))?;
        Ok(out)
    }
}

/// `text` cut at `tokens`: their ids, and `between` on what lies between them
fn cut((find, ids): &(AhoCorasick, Vec<u32>), text: &str, out: &mut Vec<u32>, between: &mut dyn FnMut(&str, &mut Vec<u32>) -> Result<()>) -> Result<()> {
    let mut pos = 0;
    for m in find.find_iter(text) {
        if m.start() > pos {
            between(&text[pos..m.start()], out)?;
        }
        out.push(ids[m.pattern().as_usize()]);
        pos = m.end();
    }
    if pos < text.len() {
        between(&text[pos..], out)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kept_stretches_give_the_same_ids() {
        use std::io::Read;
        let mut bytes = vec![];
        let gz = std::fs::read(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/tokenizer-v41.json.gz")).unwrap();
        flate2::read::GzDecoder::new(&gz[..]).read_to_end(&mut bytes).unwrap();
        let tok = Arc::new(Tokenizer::from_bytes(bytes).unwrap());
        let p = PromptTokenizer::new(tok.clone(), 4096).unwrap();
        assert!(p.kept.is_some());
        // every kind of added token, whole, cut short, side by side, inside words and around blanks
        let mut added: Vec<_> = tok.get_added_tokens_decoder().iter().map(|(&i, t)| (i, t.content.clone())).collect();
        added.sort();
        let filler = ["  fn main() {\n\tlet x = 12345;\n}\n\n", "caf\u{e9} \u{4f60}\u{597d}\u{4e16}\u{754c} 0.5\u{1f600}", " a\r\n  b   ", "<\u{ff5c}", "\u{2581}>", "x"];
        let mut text = String::new();
        for (i, (_, t)) in added.iter().enumerate() {
            let cut = t.char_indices().nth(i % 5 + 1).map_or(t.len(), |c| c.0);
            text += &format!("{}{t}{}{}", filler[i % 6], &t[..cut], filler[i / 6 % 6].repeat(i % 23));
            if i % 7 == 0 {
                text += &t.repeat(2);
            }
            // a conversation that grows: long stretches come from the cache, and leave it as it fills
            if i % 331 == 0 || i + 1 == added.len() {
                assert_eq!(p.encode(&text).unwrap(), tok.encode(text.as_str(), false).unwrap().get_ids(), "{i}");
            }
        }
        for t in ["", " ", "<", &"word ".repeat(3000)] {
            assert_eq!(p.encode(t).unwrap(), tok.encode(t, false).unwrap().get_ids());
        }
    }
}
