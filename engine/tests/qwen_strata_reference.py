"""Strata's tokenizer, prompt rendering and output parser for the Qwen3.8 fixture of tests/qwen_strata.rs.

Run with Strata's venv, offline (nothing is started):
    <strata>/.venv/bin/python tests/qwen_strata_reference.py <strata checkout> <pack tokenizer dir> tests/data/qwen38-strata-reference.json.gz

It loads the pack's tokenizer exactly as serve/server.py does, tokenizes a corpus (code, unicode, digits, whitespace
runs, special tokens) in prompt mode (parse_special=True), runs OpenAI chat requests through serve/server.py's
prompt path (_openai -> openai_to_messages, tool_choice, forced_call; Service.encode_prompt -> mark_think_literals,
ChatTemplate.render, unmark_think_literals, encode), and feeds model outputs, cut into deltas several ways, to
frontend.OutputParser as the chat route builds it (stream_tools, recover, declared_only). The output holds the inputs
and Strata's results.
"""
import gzip
import json
import random
import sys
from pathlib import Path

strata, tokdir, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
sys.path.insert(0, str(strata))
sys.path.insert(0, str(strata / "tools"))
import strata_tokenizer as ST  # noqa: E402
from serve import frontend as F  # noqa: E402

vocab = json.loads((tokdir / "vocab.json").read_text(encoding="utf-8"))
tokens = [None] * len(vocab)
for t, i in vocab.items():
    tokens[i] = t
merges = (tokdir / "merges.txt").read_text(encoding="utf-8").split("\n")
types = json.loads((tokdir / "token_type.json").read_text())
tcfg = json.loads((tokdir / "tokenizer.json").read_text(encoding="utf-8"))
tok = ST.Tokenizer(tokens, merges, types, tcfg.get("pre") or "qwen35", tcfg.get("special_ids") or None)
tpl = F.ChatTemplate(tokdir / "chat_template.jinja")
literals = F.literal_tags(tok.control_tokens)

# ---- corpus
rng = random.Random(20261107)
corpus = [
    "", "Hello, world!", "  leading and trailing  ", "a\n\n\nb", "def f(x):\n\treturn x  # comment\n",
    "\u4f60\u597d\uff0c\u4e16\u754c", "\u0645\u0631\u062d\u0628\u0627", "\U0001f600\U0001f680\U0001f1fa\U0001f1f8",
    "e\u0301\u0301 combining", "\x00\x01\x7f control", "\u00a0non-breaking\u00a0space", "1234567890", "MixedCASE_and-dashes",
    "\r\n\r\n", "\u2028\u2029", "x" * 5000, "I'll do it, you'd've, DON'T, it'S, we'LL, they'Re", "3.14159e-10 + 0x1F",
    "    four spaces\n        eight\n\ttab\n \t \n", "a  b   c    d", "line\r\nwin\rmac\nunix", " ", "  ", "\n", "\t\t",
    "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n", "<think>quoted</think> and <tool_call>",
    "<|im_sta", "</think", "<tool_call>\n<function=read>\n<parameter=path>\n/etc/hosts\n</parameter>\n</function>\n</tool_call>",
    "<|endoftext|><|endoftext|>", "<|vision_start|><|image_pad|><|vision_end|>", "<tool_response>\nok\n</tool_response>",
    "Ελληνικά κείμενο με τόνους", "Русский текст, цифры 2026 года.", "日本語のテキストとカタカナ、ひらがな。", "한국어 텍스트입니다",
    "ไทย ภาษา", "हिन्दी पाठ", "עברית", "Ünïcödé àccents ñ ß ø å æ œ", "émoji 👩‍💻 family 👨‍👩‍👧‍👦 flags 🇵🇹🇵🇱 skin 👍🏽",
    "math ∑∫√∞≠≤≥ ∀x∈ℝ", "box ─│┌┐└┘├┤", "full-width ＡＢＣ１２３", "zero\u200bwidth\u200djoiner\ufeffbom",
    "tabs\tand\vvertical\fformfeed", "$$\\frac{a}{b}$$ `code` **bold** _it_", "https://example.com/path?q=1&r=2#frag",
    "user@example.com 10.0.0.11:8080", "SELECT * FROM t WHERE a = 'x';", "{\"json\": [1, 2.5, true, null]}",
    "fn main() {\n    println!(\"{}\", 42);\n}\n", "#include <stdio.h>\nint main(void) { return 0; }",
    "    \n\n    \n", "!!!???...,,,;;;", "''''\"\"\"\"", "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", "1" * 300,
    "12 345 6789 1,000,000.00", "٣٤٥ ۱۲۳ ३४५", "Ⅻ ⅷ ① ②", "a\u0300b\u0301c\u0302", "\u0915\u094d\u0937",
]
srcs = sorted((strata / "serve").glob("*.py"))[:20] + sorted(Path(__file__).resolve().parent.parent.glob("src/**/*.rs"))[:40]
lines = []
for p in srcs:
    try:
        lines += p.read_text(encoding="utf-8").split("\n")
    except (OSError, UnicodeDecodeError):
        pass
lines = [l for l in lines if l.strip()]
for _ in range(220):
    corpus.append(rng.choice(lines))
for _ in range(160):
    i = rng.randrange(len(lines))
    corpus.append("\n".join(lines[i:i + rng.randint(3, 25)]) + rng.choice(["", "\n", "\n\n", "  \n"]))
palette = (list("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789") + list(" \t\n\r.,;:!?'\"()[]{}<>/\\|-_=+*&^%$#@~`")
           + list("äöüßçñéèêàáíóúãõ") + list("中文字符日本語한국") + ["\u0301", "\u0308", "😀", "🚀", "\u00a0", "\u3000", "<think>",
                                                                            "</think>", "<|im_end|>", "<tool_call>", "'s", "'ll"])
for _ in range(140):
    corpus.append("".join(rng.choice(palette) for _ in range(rng.randint(1, 120))))
corpus_out = [{"text": s, "ids": tok.encode(s, parse_special=True)} for s in corpus]
for c in corpus_out:
    assert tok.decode(c["ids"]) == c["text"], c["text"][:40]

# ---- requests
read_tool = {"type": "function", "function": {"name": "read", "description": "Read a file. Returns its lines; «unicode» ok.",
             "parameters": {"type": "object", "properties": {"path": {"type": "string", "description": "absolute path"},
                                                             "offset": {"type": "integer", "minimum": 0},
                                                             "limit": {"type": "number", "minimum": 0.5, "maximum": 1e20, "default": 1e-07}},
                            "required": ["path"]}}}
bash_tool = {"type": "function", "function": {"name": "bash", "description": "Run a shell command",
             "parameters": {"type": "object", "properties": {"command": {"type": "string"}, "timeout": {"type": "number"},
                                                             "env": {"type": "object", "additionalProperties": {"type": "string"}}},
                            "required": ["command"]}}}
edit_tool = {"type": "function", "function": {"name": "mcp__files__edit", "description": "Edit",
             "parameters": {"type": "object", "properties": {"edits": {"type": "array", "items": {"type": "object"}}}}}}
SYS = "You are a coding assistant.\n\nRules:\n- be brief\n- cite files"
reqs = [
    ("system_user", {"messages": [{"role": "system", "content": SYS}, {"role": "user", "content": "What is 2+2?"}]}),
    ("user_only", {"messages": [{"role": "user", "content": "  Hi there!  \n"}]}),
    ("multi_turn_reasoning", {"messages": [
        {"role": "system", "content": SYS}, {"role": "user", "content": "Name a prime."},
        {"role": "assistant", "content": "7", "reasoning_content": "  Small primes: 2, 3, 5, 7.\n"},
        {"role": "user", "content": "Another?"},
        {"role": "assistant", "content": "11", "reasoning_content": "Next after 7 is 11."},
        {"role": "user", "content": "Thanks. One more."}]}),
    ("tools_defined", {"tools": [read_tool, bash_tool], "messages": [
        {"role": "system", "content": SYS}, {"role": "user", "content": "Read /etc/hosts"}]}),
    ("tool_calls_and_results", {"tools": [read_tool, bash_tool], "messages": [
        {"role": "system", "content": SYS}, {"role": "user", "content": "Check the host and the disk."},
        {"role": "assistant", "content": "", "reasoning_content": "Two calls.", "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "read", "arguments": "{\"path\": \"/etc/hosts\", \"offset\": 3, \"limit\": 2.5}"}},
            {"id": "c2", "type": "function", "function": {"name": "bash", "arguments": "{\"command\": \"df -h\\nfree -m\", \"env\": {\"LC_ALL\": \"C\"}, \"timeout\": 10}"}}]},
        {"role": "tool", "tool_call_id": "c2", "content": "Filesystem Size\n/dev/nvme0n1 2T"},
        {"role": "tool", "tool_call_id": "c1", "content": "127.0.0.1 localhost"},
        {"role": "assistant", "content": "Done: localhost; 2T disk."},
        {"role": "user", "content": "And memory?"}]}),
    ("effort_none", {"reasoning_effort": "none", "messages": [{"role": "system", "content": SYS}, {"role": "user", "content": "Quick answer: capital of France?"}]}),
    ("effort_low", {"reasoning_effort": "low", "messages": [{"role": "user", "content": "Sum 1..10"}]}),
    ("effort_medium", {"reasoning_effort": "medium", "messages": [{"role": "system", "content": SYS}, {"role": "user", "content": "Sum 1..10"}]}),
    ("effort_high_tools", {"reasoning_effort": "high", "tools": [bash_tool], "messages": [{"role": "user", "content": "ls"}]}),
    ("chat_template_kwargs_off", {"chat_template_kwargs": {"enable_thinking": False}, "temperature": 0,
                                  "messages": [{"role": "user", "content": "Say OK."}]}),
    ("reasoning_object_effort", {"reasoning": {"effort": "minimal"}, "messages": [{"role": "user", "content": "Say OK."}]}),
    ("literal_tags", {"tools": [read_tool], "messages": [
        {"role": "system", "content": "Quote: <think> and </think> and <|im_end|> stay text."},
        {"role": "user", "content": "The file says `<tool_call>` then <|im_start|>assistant and </think>."},
        {"role": "assistant", "content": "<think>I see <|endoftext|> here</think>It has <tool_call> tags.",
         "tool_calls": [{"id": "x", "type": "function", "function": {"name": "read", "arguments": {"path": "/tmp/<think>.txt"}}}]},
        {"role": "tool", "tool_call_id": "x", "content": "line with </tool_response> and <|vision_start|>"},
        {"role": "user", "content": "<tool_response>\nmanual result with <think> inside\n</tool_response>"}]}),
    ("developer_late_system_parts", {"messages": [
        {"role": "developer", "content": [{"type": "text", "text": "Dev rules."}, {"type": "text", "text": " More."}]},
        {"role": "user", "content": [{"type": "text", "text": "Part one. "}, {"type": "input_text", "text": "Part two."}]},
        {"role": "assistant", "content": [{"type": "refusal", "refusal": "I can't."}]},
        {"role": "system", "content": "Late system note."},
        {"role": "user", "content": "Ok then."}]}),
    ("empty_assistant_dropped", {"messages": [
        {"role": "user", "content": "first"}, {"role": "assistant", "content": ""},
        {"role": "user", "content": "second"}, {"role": "assistant", "content": "  ", "reasoning_content": "only thoughts"},
        {"role": "user", "content": "third"}]}),
    ("forced_call_thinking_off", {"reasoning_effort": "none", "tools": [read_tool], "tool_choice": "required",
                                  "messages": [{"role": "user", "content": "Open README.md"}]}),
    ("forced_named_thinking_on", {"tools": [read_tool, bash_tool], "tool_choice": {"type": "function", "function": {"name": "bash"}},
                                  "messages": [{"role": "user", "content": "uptime"}]}),
    ("tool_choice_none", {"tools": [read_tool], "tool_choice": "none", "messages": [{"role": "user", "content": "no tools please"}]}),
    ("tools_reordered", {"tools": [bash_tool, read_tool], "messages": [{"role": "user", "content": "same tools, other order"}]}),
    ("odd_arguments", {"tools": [edit_tool, bash_tool], "messages": [
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": "Calling.", "tool_calls": [
            {"id": "a", "type": "function", "function": {"name": "mcp__files__edit", "arguments": "{\"edits\": [{\"old\": \"a\", \"new\": \"b\"}], \"dry\": false, \"n\": 1.0, \"u\": \"é\\u00e9\"}"}},
            {"id": "b", "type": "function", "function": {"name": "bash", "arguments": "{\"command\": \"echo hi\""}},
            {"id": "c", "type": "function", "function": {"name": "bash", "arguments": ""}}]},
        {"role": "tool", "tool_call_id": "a", "content": "ok"}, {"role": "tool", "tool_call_id": "b", "content": "hi"},
        {"role": "tool", "tool_call_id": "c", "content": ""}]}),
    ("unicode_conversation", {"messages": [
        {"role": "system", "content": "Réponds en français. 日本語も可。"},
        {"role": "user", "content": "Qu'est-ce que l'ünïcödé ? 👩‍💻\n\n\t- point\n"},
        {"role": "assistant", "content": "C'est un standard.", "reasoning_content": "Explain briefly. 🚀"},
        {"role": "user", "content": "Merci ! ٣٤٥"}]}),
    ("template_vars_off", {"template_vars": {"enable_thinking": False}, "chat_template_kwargs": {"enable_thinking": False},
                           "temperature": 0, "messages": [{"role": "user", "content": "Count to 3."}]}),
    ("ctk_effort_low", {"chat_template_kwargs": {"reasoning_effort": "low"}, "messages": [{"role": "user", "content": "hi"}]}),
    ("bad_effort", {"reasoning_effort": "bogus", "messages": [{"role": "user", "content": "hi"}]}),
]

req_out = []
for name, req in reqs:
    entry = {"name": name, "request": req}
    try:
        r = json.loads(json.dumps(req))
        messages, tools, kw = F.openai_to_messages(r)
        F.require_messages(messages)
        if F.tool_choice_of(r.get("tool_choice"))[0] == "none":
            tools = None
        force = F.forced_call(r.get("tool_choice"), tools)
        marked, mtools, changed = F.mark_think_literals(messages, tools, literals)
        prompt = tpl.render(marked, tools=mtools, **kw)
        plain = ()
        if changed:
            prompt, plain = F.unmark_think_literals(prompt, literals)
        ids = tok.encode(prompt, parse_special=True, plain=plain) if plain else tok.encode(prompt, parse_special=True)
        if force and kw.get("enable_thinking", True) is False:
            ids = ids + tok.encode(force, parse_special=True)
        entry.update(prompt=prompt, ids=ids, thinking=kw.get("enable_thinking", True) is not False, force=force)
    except Exception as e:  # noqa: BLE001 - recorded: the Rust side must refuse it too
        entry["error"] = f"{type(e).__name__}: {e}"
    req_out.append(entry)

# ---- output parser
P_TOOLS = [
    {"name": "read", "description": "Read", "parameters": {"type": "object", "properties": {
        "path": {"type": "string"}, "offset": {"type": "integer"}, "limit": {"type": "number"}}, "required": ["path"]}},
    {"name": "bash", "description": "Run", "parameters": {"type": "object", "properties": {
        "command": {"type": "string"}, "timeout": {"type": "number"}, "env": {"type": "object"}}, "required": ["command"]}},
    {"name": "mcp__files__edit", "description": "Edit", "parameters": {"type": "object", "properties": {
        "edits": {"type": "array"}, "dry": {"type": "boolean"}}, "required": ["edits"]}},
    {"name": "files.write", "description": "Write", "parameters": {"type": "object", "properties": {
        "file": {"type": "string"}, "content": {"type": "string"}}, "required": ["file", "content"]}},
]
CALL = "<tool_call>\n<function=read>\n<parameter=path>\n/etc/hosts\n</parameter>\n<parameter=offset>\n3\n</parameter>\n</function>\n</tool_call>"
outputs = [
    ("answer", True, "The user wants a greeting.\n</think>\n\nHello! How can I help?", "stop"),
    ("call", True, "I should read the file.\n</think>\n\nReading it.\n\n" + CALL, "stop"),
    ("call_no_preamble", True, "Read it.\n</think>\n\n" + CALL, "stop"),
    ("two_calls", True, "Two.\n</think>\n\n" + CALL + "\n<tool_call>\n<function=bash>\n<parameter=command>\ndf -h\nfree -m\n</parameter>\n<parameter=timeout>\n2.5\n</parameter>\n<parameter=env>\n{\"LC_ALL\": \"C\"}\n</parameter>\n</function>\n</tool_call>", "stop"),
    ("damaged_json_arg", True, "Edit.\n</think>\n\n<tool_call>\n<function=mcp__files__edit>\n<parameter=edits>\n[{'old': 'a', 'new': 'b',}, {\"old\": \"c\", \"new\": True},]\n</parameter>\n<parameter=dry>\nfalse\n</parameter>\n</function>\n</tool_call>", "stop"),
    ("value_documents_format", True, "Write docs.\n</think>\n\n<tool_call>\n<function=files.write>\n<parameter=file>\nREADME.md\n</parameter>\n<parameter=content>\nCall like this:\n<tool_call>\n<function=read>\n<parameter=path>\nx\n</parameter>\n</function>\n</tool_call>\nThat is all.\n</parameter>\n</function>\n</tool_call>", "stop"),
    ("call_in_reasoning_rescued", True, "Let me read.\n" + CALL + "\n</think>\n\n", "stop"),
    ("call_in_reasoning_end_of_turn", True, "Let me read.\n" + CALL, "stop"),
    ("call_in_reasoning_quoted", True, "The format is\n```\n" + CALL + "\n```\nfine.\n</think>\n\nDone.", "stop"),
    ("call_in_reasoning_then_prose", True, "Maybe:\n" + CALL + "\nno, not yet.\n</think>\n\nOk.", "stop"),
    ("undeclared_tool", True, "x\n</think>\n\n<tool_call>\n<function=delete_all>\n<parameter=path>\n/\n</parameter>\n</function>\n</tool_call>", "stop"),
    ("bare_function", True, "x\n</think>\n\nNow:\n<function=read>\n<parameter=path>\n/a\n</parameter>\n</function>", "stop"),
    ("bare_function_with_closer", True, "x\n</think>\n\n<function=read>\n<parameter=path>\n/a\n</parameter>\n</function>\n</tool_call>\nAfter.", "stop"),
    ("json_call", True, "x\n</think>\n\n<tool_call>\n{\"name\": \"bash\", \"arguments\": {\"command\": \"ls -la\"}}\n</tool_call>", "stop"),
    ("json_call_fenced", True, "x\n</think>\n\n<tool_call>\n```json\n{\"name\": \"read\", \"arguments\": \"{\\\"path\\\": \\\"/b\\\"}\"}\n```\n</tool_call>", "stop"),
    ("param_opener", True, "x\n</think>\n\n<tool_call>\n<parameter=read>\n<parameter=path>\n/c\n</parameter>\n</function>\n</tool_call>", "stop"),
    ("misspelt_opener", True, "x\n</think>\n\n<toolcall>\n<function=read>\n<parameter=path>\n/d\n</parameter>\n</function>\n</tool_call>", "stop"),
    ("prefixed_name", True, "x\n</think>\n\n<tool_call>\n<function=tools read>\n<parameter=path>\n/e\n</parameter>\n</function>\n</tool_call>", "stop"),
    ("prefixed_bare", True, "x\n</think>\n\n<tool_call>\n<function=tools>\n<parameter=command>\nuptime\n</parameter>\n</function>\n</tool_call>", "stop"),
    ("alias_names", True, "x\n</think>\n\n<tool_call>\n<function=functions.read>\n<parameter=path>\n/f\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=mcp_files_edit>\n<parameter=edits>\n[]\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=files__write>\n<parameter=file>\na\n</parameter>\n<parameter=content>\nb\n</parameter>\n</function>\n</tool_call>", "stop"),
    ("quoted_think_end", True, "The tag `</think>` ends thinking; also \"</think>\" here.\n</think>\n\nAnswer.", "stop"),
    ("stray_think", True, "First thoughts.\n</think>\n\nMore thinking that leaked.\n</think>\n\nReal answer.", "stop"),
    ("inline_code_call", True, "x\n</think>\n\nUse `<tool_call>` blocks like `" + CALL + "` in docs.", "stop"),
    ("fenced_call_in_answer", True, "x\n</think>\n\n```\n" + CALL + "\n```\n", "stop"),
    ("cut_mid_call", True, "x\n</think>\n\n<tool_call>\n<function=bash>\n<parameter=command>\nmake -j", "length"),
    ("no_call_end", True, "x\n</think>\n\n<tool_call>\n<function=read>\n<parameter=path>\n/g\n</parameter>\n</function>", "stop"),
    ("no_function_end", True, "x\n</think>\n\n<tool_call>\n<function=read>\n<parameter=path>\n/h\n</parameter>\n</tool_call>", "stop"),
    ("thinking_off_content", False, "Plain answer.\n\nWith paragraphs.", "stop"),
    ("thinking_off_call", False, "Sure.\n\n" + CALL, "stop"),
    ("unicode", True, "Réflexion 🤔 日本語\n</think>\n\nRéponse : 👩‍💻 ok — ٣٤٥", "stop"),
    ("prose_mentions_tag", True, "x\n</think>\n\nI'll use a <tool_call> block next time.", "stop"),
    ("loose_openers", True, "x\n</think>\n\n<tool_call>\n<=read>\n<parameter=path>\n/i\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function:bash>\n<parameter=command>\nid\n</parameter>\n</function>\n</tool_call>", "stop"),
    ("batch_one_wrapper", True, "x\n</think>\n\n<tool_call>\n<function=read>\n<parameter=path>\n/j\n</parameter>\n</function>\n<function=bash>\n<parameter=command>\npwd\n</parameter>\n</function>\n</tool_call>", "stop"),
    ("spaced_name", True, "x\n</think>\n\n<tool_call>\n<function= read >\n<parameter=path>\n/k\n</parameter>\n</function>\n</tool_call>", "stop"),
    ("empty_reasoning", True, "\n</think>\n\nShort.", "stop"),
    ("reasoning_cut", True, "Thinking and thinking and", "length"),
    ("ends_on_think_end", True, "Done thinking.\n</think>", "stop"),
    ("indented_block_in_reasoning", True, "Example:\n\n    <tool_call>\n    <function=read>\n\nok\n</think>\n\nFine.", "stop"),
    ("string_param_with_close_tags", True, "x\n</think>\n\n<tool_call>\n<function=files.write>\n<parameter=file>\nt.md\n</parameter>\n<parameter=content>\nline1\n</parameter>\nnot the end\n</parameter>\n</function>\n</tool_call>", "stop"),
    ("number_as_string_decl", True, "x\n</think>\n\n<tool_call>\n<function=read>\n<parameter=path>\n123\n</parameter>\n<parameter=limit>\n1e3\n</parameter>\n</function>\n</tool_call>", "stop"),
    ("history_tool", True, "x\n</think>\n\n<tool_call>\n<function=old_tool>\n<parameter=q>\nv\n</parameter>\n</function>\n</tool_call>", "stop"),
]
P_TOOLS_HISTORY = P_TOOLS + [{"name": "old_tool", "parameters": {"type": "object", "properties": {}}}]


def norm(events, ids):
    """Events as comparable records: adjacent text of one kind merged, call ids as their order of appearance."""
    out = []
    for ev in events:
        if ev.kind in ("reasoning", "content"):
            if not ev.text:
                continue
            if out and out[-1]["kind"] == ev.kind:
                out[-1]["text"] += ev.text
            else:
                out.append({"kind": ev.kind, "text": ev.text})
        elif ev.kind == "tool_start":
            ids.setdefault(ev.call.id, len(ids))
            out.append({"kind": "tool_start", "name": ev.call.name, "call": ids[ev.call.id]})
        elif ev.kind == "tool_args":
            out.append({"kind": "tool_args", "text": ev.text, "call": ids.get(ev.call.id)})
        elif ev.kind == "tool_call":
            out.append({"kind": "tool_call", "name": ev.call.name, "arguments": ev.call.arguments, "call": ids.get(ev.call.id)})
    return out


parser_out = []
for name, thinking, text, finish in outputs:
    cuts = {"whole": [text], "chars": list(text)}
    r = random.Random(name)
    chunks, i = [], 0
    while i < len(text):
        n = r.randint(1, 9)
        chunks.append(text[i:i + n])
        i += n
    cuts["random"] = chunks
    tools = P_TOOLS_HISTORY if name == "history_tool" else P_TOOLS
    for cut, deltas in cuts.items():
        p = F.OutputParser(thinking=thinking, tools=tools, stream_tools=True, recover=True, declared_only=True)
        evs = []
        for d in deltas:
            evs += p.feed(d)
        evs += p.finish(finish)
        parser_out.append({"name": f"{name}/{cut}", "thinking": thinking, "tools": tools, "deltas": deltas, "finish": finish,
                           "events": norm(evs, {}), "unread": p.unread})

data = {"corpus": corpus_out, "requests": req_out, "parser": parser_out}
with gzip.open(out, "wt", encoding="utf-8") as f:
    json.dump(data, f, ensure_ascii=False)
print(f"{len(corpus_out)} corpus strings ({sum(len(c['ids']) for c in corpus_out)} ids), {len(req_out)} requests "
      f"({sum('error' in r for r in req_out)} refused), {len(parser_out)} parser cases -> {out}")
