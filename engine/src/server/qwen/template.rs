//! The model's Jinja chat template (GGUF `tokenizer.chat_template`), rendered as Strata renders it: Jinja2's
//! ImmutableSandboxedEnvironment with trim_blocks + lstrip_blocks, `tojson` = `json.dumps(ensure_ascii=False)`, and
//! `raise_exception`. minijinja with Python's string methods (minijinja-contrib pycompat); `trim` and `tojson` are
//! replaced by Python's exact `str.strip` and `json.dumps`.

use minijinja::syntax::SyntaxConfig;
use minijinja::value::Value as JValue;
use minijinja::{Environment, Error, ErrorKind};
use serde_json::Value;

use super::pyjson;

pub struct ChatTemplate {
    env: Environment<'static>,
    pub source: String,
    is_qwen4: bool,
}

/// The template's keyword arguments beyond messages / tools / add_generation_prompt.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TemplateKwargs {
    /// Some(false): thinking off
    pub enable_thinking: Option<bool>,
    /// Qwen3.8: "low" | "medium" | "xhigh"; Qwen4: "low" | "high" | "xhigh" | "off"
    pub reasoning_effort: Option<String>,
}

impl TemplateKwargs {
    pub fn thinking(&self) -> bool {
        self.enable_thinking != Some(false) && self.reasoning_effort.as_deref() != Some("off")
    }
}

/// Strip Hugging Face `{%- generation -%}` / `{%- endgeneration -%}` tags that minijinja does not implement.
fn strip_generation_tags(src: &str) -> String {
    let mut out = String::with_capacity(src.len());
    let mut rest = src;
    while let Some(i) = rest.find("{%") {
        out.push_str(&rest[..i]);
        let after = &rest[i..];
        let Some(end) = after.find("%}") else {
            out.push_str(after);
            return out;
        };
        let inner = after[2..end].trim().trim_start_matches('-').trim_end_matches('-').trim();
        if inner == "generation" || inner == "endgeneration" {
            // Also drop a single trailing newline when the tag sat on its own line (matches trim_blocks)
            rest = &after[end + 2..];
            if let Some(r) = rest.strip_prefix('\n') {
                rest = r;
            }
        } else {
            out.push_str(&after[..end + 2]);
            rest = &after[end + 2..];
        }
    }
    out.push_str(rest);
    out
}

/// serde_json -> minijinja, object key order kept (minijinja's maps keep insertion order with `preserve_order`).
pub fn to_jinja(v: &Value) -> JValue {
    JValue::from(minijinja::value::Serde(v))
}

/// minijinja -> serde_json (for `tojson`).
fn from_jinja(v: &JValue) -> Result<Value, Error> {
    serde_json::to_value(v).map_err(|e| Error::new(ErrorKind::InvalidOperation, format!("tojson: {e}")))
}

impl ChatTemplate {
    pub fn new(source: String) -> anyhow::Result<Self> {
        let mut env = Environment::new();
        env.set_syntax(SyntaxConfig::builder().trim_blocks(true).lstrip_blocks(true).build()?);
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        minijinja_contrib::add_to_environment(&mut env);
        env.add_filter("tojson", |v: JValue| -> Result<JValue, Error> { Ok(JValue::from_safe_string(pyjson::dumps(&from_jinja(&v)?, false))) });
        env.add_filter("trim", |v: JValue| -> Result<JValue, Error> {
            let s = if let Some(s) = v.as_str() { s.to_string() } else if v.is_undefined() { String::new() } else { v.to_string() };
            Ok(JValue::from(pyjson::strip(&s)))
        });
        env.add_function("raise_exception", |msg: String| -> Result<JValue, Error> { Err(Error::new(ErrorKind::InvalidOperation, msg)) });
        let is_qwen4 = source.contains("('xhigh', 'high', 'low', 'off')") || source.contains("Supported efforts are xhigh, high, low and off");
        let cleaned = strip_generation_tags(&source);
        env.add_template_owned("chat", cleaned)?;
        Ok(Self { env, source, is_qwen4 })
    }

    pub fn is_qwen4(&self) -> bool {
        self.is_qwen4
    }

    /// Render `messages` (template form) and `tools` (function objects, None = no tools).
    pub fn render(&self, messages: &[Value], tools: Option<&[Value]>, add_generation_prompt: bool, kw: &TemplateKwargs) -> Result<String, String> {
        self.render_inner(messages, tools, add_generation_prompt, kw)
    }

    /// Render borrowed message references without cloning into a `Vec<Value>`.
    pub(crate) fn render_refs(&self, messages: &[&Value], tools: Option<&[Value]>, add_generation_prompt: bool, kw: &TemplateKwargs) -> Result<String, String> {
        self.render_inner(messages, tools, add_generation_prompt, kw)
    }

    fn render_inner<M: serde::Serialize>(&self, messages: M, tools: Option<&[Value]>, add_generation_prompt: bool, kw: &TemplateKwargs) -> Result<String, String> {
        #[derive(serde::Serialize)]
        struct RenderCtx<'a, M: serde::Serialize> {
            messages: M,
            tools: Option<&'a [Value]>,
            add_generation_prompt: bool,
            #[serde(skip_serializing_if = "Option::is_none")]
            enable_thinking: Option<bool>,
            #[serde(skip_serializing_if = "Option::is_none")]
            reasoning_effort: Option<&'a str>,
        }
        let reasoning_effort = kw.reasoning_effort.as_deref().map(|e| {
            if self.is_qwen4 {
                match e {
                    "medium" => "high",
                    other => other,
                }
            } else {
                match e {
                    "high" => "xhigh",
                    other => other,
                }
            }
        });
        let ctx = RenderCtx {
            messages,
            tools,
            add_generation_prompt,
            enable_thinking: kw.enable_thinking,
            reasoning_effort,
        };
        let ctx = JValue::from(minijinja::value::Serde(&ctx));
        let t = self.env.get_template("chat").map_err(|e| e.to_string())?;
        t.render(ctx).map_err(|e| match e.kind() {
            // raise_exception's message, as Strata's 400 carries it
            ErrorKind::InvalidOperation => e.detail().unwrap_or("chat template error").to_string(),
            _ => format!("chat template: {e}"),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn strip_generation_and_qwen4_efforts() {
        let src = r#"
{%- set reasoning_effort = reasoning_effort | default(none) -%}
{%- if reasoning_effort is not none and reasoning_effort not in ('xhigh', 'high', 'low', 'off') -%}
    {{- raise_exception('Unexpected reasoning effort ' ~ reasoning_effort ~ '. Supported efforts are xhigh, high, low and off.') -}}
{%- endif -%}
{%- set effort = 'off' if enable_thinking is defined and not enable_thinking else (reasoning_effort if reasoning_effort is not none else 'high') -%}
{{- '<|im_start|>system\nReasoning effort is set to ' + effort + '.<|im_end|>\n' -}}
{%- for m in messages -%}
{%- if m.role == 'assistant' -%}
{{- '<|im_start|>assistant\n' -}}
{%- generation -%}
{{- '<think></think>' + m.content + '<|im_end|>' -}}
{%- endgeneration -%}
{{- '\n' -}}
{%- else -%}
{{- '<|im_start|>' + m.role + '\n' + m.content + '<|im_end|>\n' -}}
{%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}
{{- '<|im_start|>assistant\n<think>' -}}
{%- if effort == 'off' -%}{{- '</think>' -}}{%- endif -%}
{%- endif -%}
"#;
        let t = ChatTemplate::new(src.to_string()).unwrap();
        assert!(t.is_qwen4());
        let msgs = vec![json!({"role": "user", "content": "hi"}), json!({"role": "assistant", "content": "yo"}), json!({"role": "user", "content": "2+2"})];
        // default -> high, ends with <think>
        let r = t.render(&msgs, None, true, &TemplateKwargs::default()).unwrap();
        assert!(r.contains("Reasoning effort is set to high."));
        assert!(r.ends_with("<|im_start|>assistant\n<think>"));
        // medium -> mapped to high for Qwen4
        let r_med = t.render(&msgs, None, true, &TemplateKwargs { reasoning_effort: Some("medium".into()), ..Default::default() }).unwrap();
        assert!(r_med.contains("Reasoning effort is set to high."));
        // xhigh -> xhigh
        let r_xh = t.render(&msgs, None, true, &TemplateKwargs { reasoning_effort: Some("xhigh".into()), ..Default::default() }).unwrap();
        assert!(r_xh.contains("Reasoning effort is set to xhigh."));
        // enable_thinking=false -> off + <think></think>
        let r_off = t.render(&msgs, None, true, &TemplateKwargs { enable_thinking: Some(false), ..Default::default() }).unwrap();
        assert!(r_off.contains("Reasoning effort is set to off."));
        assert!(r_off.ends_with("<|im_start|>assistant\n<think></think>"));

        // With QWEN4_JINJA set to the real Qwen4-35B-A3B chat template, exercise all Jinja features (tools,
        // tool_calls, tool results, images, efforts)
        if let Some(real) = std::env::var("QWEN4_JINJA").ok().and_then(|p| std::fs::read_to_string(p).ok()) {
            let qt = ChatTemplate::new(real).unwrap();
            assert!(qt.is_qwen4());
            let tools = vec![json!({"name": "get_weather", "description": "Get weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}})];
            let full_msgs = vec![
                json!({"role": "system", "content": "Be helpful."}),
                json!({"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Weather in Lisbon?"}]}),
                json!({"role": "assistant", "reasoning_content": "Need tool", "content": "", "tool_calls": [{"id": "c1", "name": "get_weather", "arguments": {"city": "Lisbon"}}]}),
                json!({"role": "tool", "tool_call_id": "c1", "content": "12C"}),
            ];
            let rendered = qt.render(&full_msgs, Some(&tools), true, &TemplateKwargs { reasoning_effort: Some("high".into()), ..Default::default() }).unwrap();
            assert!(rendered.contains("Reasoning effort is set to high."));
            assert!(rendered.contains("<|vision_start|><|image_pad|><|vision_end|>Weather in Lisbon?"));
            assert!(rendered.contains("<think>Need tool</think><tool_call>\n<function=get_weather>\n<parameter=city>\nLisbon\n</parameter>\n</function>\n</tool_call><|im_end|>"));
            assert!(rendered.ends_with("<|im_start|>assistant\n<think>"));
            let rendered_off = qt.render(&full_msgs, Some(&tools), true, &TemplateKwargs { enable_thinking: Some(false), ..Default::default() }).unwrap();
            assert!(rendered_off.contains("Reasoning effort is set to off."));
            assert!(rendered_off.ends_with("<|im_start|>assistant\n<think></think>"));
        }
    }
}
