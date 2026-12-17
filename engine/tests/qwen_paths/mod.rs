//! Where the Qwen3.8 GPU tests (`tests/gpu_qwen_*.rs`, all `#[ignore]`d) find their inputs: three variables, no
//! defaults (a test that needs an unset one stops with its name).
//! - `QWEN_DATA`: the model in Strata's layout (`models/unsloth-UD-IQ3_XXS/Qwen3.8-Flash-Next-UD-IQ3_XXS-0000N-of-00004.gguf`,
//!   the MTP layer `mtp/rt`);
//! - `QWEN_SHARED`: the expert ranking `expert-profile.bin` and the draft vocabulary `draft_vocab_en.bin`;
//! - `QWEN_FIXTURES`: the reference dumps and prompts (`llamacpp/dump-f32`, `attn`, `mtp/data`, `spec`, `prefill`).
#![allow(dead_code)]
use std::fmt;

/// A directory named by an environment variable, read where it is formatted (`format!("{DATA}/mtp/rt")`).
pub struct Dir(&'static str);

impl fmt::Display for Dir {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let v = std::env::var(self.0).unwrap_or_else(|_| panic!("{} is not set: the Qwen3.8 GPU tests' inputs (tests/qwen_paths/mod.rs)", self.0));
        f.write_str(&v)
    }
}

impl Dir {
    /// the directory, or None when its variable is not set (a test that runs by default and skips without it)
    pub fn get(&self) -> Option<String> {
        std::env::var(self.0).ok()
    }
}

pub const DATA: Dir = Dir("QWEN_DATA");
pub const SHARED: Dir = Dir("QWEN_SHARED");
pub const FIXTURES: Dir = Dir("QWEN_FIXTURES");

/// shard `n` (1-4) of the model
pub fn gguf(n: usize) -> String {
    format!("{DATA}/models/unsloth-UD-IQ3_XXS/Qwen3.8-Flash-Next-UD-IQ3_XXS-0000{n}-of-00004.gguf")
}

pub fn profile() -> String {
    format!("{SHARED}/expert-profile.bin")
}

pub fn draft_vocab() -> String {
    format!("{SHARED}/draft_vocab_en.bin")
}
