//! Deterministic stand-in engine for tests and client bring-up: no weights, no GPU.

use std::sync::Arc;
use std::time::Duration;

use anyhow::{Result, anyhow};
use tokenizers::Tokenizer;

use super::engine::{Emit, Engine, Finish, GenParams};

pub const MOCK_REASONING: &str = "The user wants a short answer.";
pub const MOCK_REPLY: &str = "Hello from the Luma mock engine.";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MockMode {
    /// Reads the decoded prompt and answers like the model would: reasoning when the prompt opens `<think>`,
    /// a DSML call to the first declared tool, a summary after a tool result, else a canned reply.
    Scripted,
    /// The same for a Qwen3.8 prompt: `...</think>`, a `<tool_call>` to the first declared tool, `<|im_end|>`.
    ScriptedQwen,
    /// Repeats the prompt tokens.
    Echo,
}

pub struct MockEngine {
    tok: Arc<Tokenizer>,
    pub mode: MockMode,
    /// sleep per token (cancellation tests, eyeballing streams)
    pub delay: Duration,
    /// the previous prompt: its common prefix with the next one is reported as cached, like the real
    /// engine's live conversation (the usage tests)
    last: Vec<u32>,
}

impl MockEngine {
    pub fn new(tok: Arc<Tokenizer>, mode: MockMode) -> Self {
        Self { tok, mode, delay: Duration::ZERO, last: vec![] }
    }

    /// The reply text the scripted mock produces for a rendered prompt (special tokens included).
    pub fn scripted_reply(prompt: &str) -> String {
        const EOS: &str = "<｜end▁of▁sentence｜>";
        const DSML: &str = "｜DSML｜";
        // inside a forced tool-call block (tool_choice required): the prompt already opened `<｜DSML｜ calls>`
        let forced = prompt.ends_with(&format!("<{DSML} calls>\n"));
        let thinking = prompt.ends_with("<think>");
        // the turn being answered: everything after the last finished assistant turn
        let last = prompt.rsplit(EOS).next().unwrap_or(prompt);
        let tool = first_tool(prompt);
        let mut out = String::new();
        if thinking {
            out += MOCK_REASONING;
            out += "</think>";
        }
        if let Some(i) = last.rfind("<tool_result>") {
            let res = &last[i + "<tool_result>".len()..];
            let res = res.split("</tool_result>").next().unwrap_or(res);
            out += &format!("The tool returned: {}", res.chars().take(200).collect::<String>());
        } else if let Some((name, required)) = tool {
            let params: Vec<String> = required
                .iter()
                .map(|p| format!("<{DSML} parameter name=\"{p}\" string=\"true\">mock</{DSML} parameter>"))
                .collect();
            let invoke = format!("<{DSML} invoke name=\"{name}\">\n{}\n</{DSML} invoke>\n</{DSML} calls>", params.join("\n"));
            if forced {
                out = invoke; // no reasoning inside a forced block
            } else {
                out += &format!("I'll call {name}.\n\n<{DSML} calls>\n{invoke}");
            }
        } else {
            out += MOCK_REPLY;
        }
        out += EOS;
        out
    }

    /// The reply text the Qwen-scripted mock produces for a rendered Qwen3.8 prompt (special tokens included).
    pub fn scripted_reply_qwen(prompt: &str) -> String {
        const END: &str = "<|im_end|>";
        let thinking = prompt.ends_with("<think>\n");
        let forced = prompt.ends_with("<tool_call>\n");
        // the message answered: the block before the generation prompt's `<|im_start|>assistant`
        let blocks: Vec<&str> = prompt.split("<|im_start|>").collect();
        let last = if blocks.len() >= 2 { blocks[blocks.len() - 2] } else { prompt };
        let tool = prompt.split("<tools>\n").nth(1).and_then(|s| {
            let v: serde_json::Value = serde_json::from_str(s.lines().next()?).ok()?;
            let name = v["name"].as_str()?.to_string();
            let req: Option<Vec<String>> = v["parameters"]["required"].as_array().map(|r| r.iter().filter_map(|p| p.as_str().map(String::from)).collect());
            Some((name, req.unwrap_or_default()))
        });
        let call = |name: &str, required: &[String]| {
            let params: String = required.iter().map(|p| format!("<parameter={p}>\nmock\n</parameter>\n")).collect();
            format!("<function={name}>\n{params}</function>\n</tool_call>")
        };
        let mut out = String::new();
        if forced {
            if let Some((name, required)) = &tool {
                return call(name, required) + END;
            }
        }
        if thinking {
            out += MOCK_REASONING;
            out += "\n</think>\n\n";
        }
        if let Some(i) = last.find("<tool_response>\n") {
            let res = &last[i + "<tool_response>\n".len()..];
            let res = res.split("\n</tool_response>").next().unwrap_or(res);
            out += &format!("The tool returned: {}", res.chars().take(200).collect::<String>());
        } else if let Some((name, required)) = &tool {
            out += &format!("I'll call {name}.\n\n<tool_call>\n{}", call(name, required));
        } else {
            out += MOCK_REPLY;
        }
        out + END
    }
}

/// First tool in the rendered `### Available Tool Schemas` section (one JSON object per line): name and `required`.
fn first_tool(prompt: &str) -> Option<(String, Vec<String>)> {
    let s = prompt.split("### Available Tool Schemas").nth(1)?;
    let v: serde_json::Value = serde_json::from_str(s.trim_start().lines().next()?).ok()?;
    let name = v["name"].as_str()?.to_string();
    let required = v["parameters"]["required"].as_array().map(|r| r.iter().filter_map(|p| p.as_str().map(String::from)).collect());
    Some((name, required.unwrap_or_default()))
}

impl Engine for MockEngine {
    fn generate(&mut self, prompt: &[u32], _p: &GenParams, out: &mut dyn Emit) -> Result<Finish> {
        // one token is always fed, as `prefix::resume` does without stored logits
        let cached = prompt.iter().zip(&self.last).take_while(|(a, b)| a == b).count().min(prompt.len().saturating_sub(1));
        out.admitted(cached);
        self.last = prompt.to_vec();
        let reply: Vec<u32> = match self.mode {
            MockMode::Echo => prompt.to_vec(),
            MockMode::Scripted | MockMode::ScriptedQwen => {
                let text = self.tok.decode(prompt, false).map_err(|e| anyhow!("{e}"))?;
                let reply = if self.mode == MockMode::Scripted { Self::scripted_reply(&text) } else { Self::scripted_reply_qwen(&text) };
                self.tok.encode(reply, false).map_err(|e| anyhow!("{e}"))?.get_ids().to_vec()
            }
        };
        // logprobs asked: logits that favour each scripted token (5.0 against 0.0 elsewhere)
        let vocab = if out.wants_logits() { self.tok.get_vocab_size(true) } else { 0 };
        for t in reply {
            if !self.delay.is_zero() {
                std::thread::sleep(self.delay);
            }
            let raw = (vocab > 0).then(|| {
                let mut l = vec![0.0f32; vocab.max(t as usize + 1)];
                l[t as usize] = 5.0;
                l
            });
            if !out.token(t, raw.as_deref()) {
                return Ok(Finish::Cancelled);
            }
        }
        Ok(Finish::Stop)
    }
}
