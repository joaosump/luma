#!/usr/bin/env python3
"""Check the documentation against the code and itself.

(a) Every LUMA_* / QW_* environment variable named in a string literal in engine/src (*.rs, *.cu, *.cuh) is listed in
    docs/settings.md, and every such name docs/settings.md lists is read by the code.
(b) Every relative link in every git-tracked *.md file ([text](path), ![alt](path), [ref]: path, <img src>, <a href>)
    resolves to an existing path, and every #anchor matches a heading of the target file (GitHub's slug rules).

Run from anywhere inside the repository: python3 tools/check_docs.py. Python 3 standard library only.
Exits 1 with a list of the failures, 0 otherwise.
"""

import re
import subprocess
import sys
import urllib.parse
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SETTINGS = ROOT / "docs" / "settings.md"
SOURCE_DIR = ROOT / "engine" / "src"
SOURCE_SUFFIXES = {".rs", ".cu", ".cuh"}

# String literals that are prefixes, not variables. Each maps to the full variable names the code builds from it
# (those count as read by the code); an empty list means the prefix only filters std::env::vars().
PREFIXES = {
    # server/kvdisk.rs, server/qwen_kvdisk.rs: every LUMA_* (and QW_*) variable set goes into the disk cache's
    # fingerprint
    "LUMA_": [],
    "QW_": [],
    # qwen/prefill.rs LEND_PLANS + lend_params(): format!("{pre}_CHUNK"), "{pre}_SUB", "{pre}_RING_MB" per lent plan
    "QW_PREFILL_LEND": ["QW_PREFILL_LEND_CHUNK", "QW_PREFILL_LEND_SUB", "QW_PREFILL_LEND_RING_MB"],
    "QW_PREFILL_MID": ["QW_PREFILL_MID_CHUNK", "QW_PREFILL_MID_SUB", "QW_PREFILL_MID_RING_MB"],
}

LITERAL_NAME = re.compile(r'"((?:LUMA|QW)_[A-Z0-9_]*)')
DOC_NAME = re.compile(r"(?<![A-Za-z0-9_])((?:LUMA|QW)_[A-Z0-9_]*[A-Z0-9])(?![A-Za-z0-9_])")


def git_files(*patterns):
    out = subprocess.run(["git", "ls-files", "-z", "--", *patterns], cwd=ROOT, capture_output=True, check=True)
    return [ROOT / p for p in out.stdout.decode().split("\0") if p]


def check_variables():
    """(a): the variables of the code against those of docs/settings.md."""
    errors = []
    code = {}  # name -> first file:line
    literals = set()
    for path in sorted(p for p in SOURCE_DIR.rglob("*") if p.suffix in SOURCE_SUFFIXES and p.is_file()):
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            for name in LITERAL_NAME.findall(line):
                literals.add(name)
                if name not in PREFIXES:
                    code.setdefault(name, f"{path.relative_to(ROOT)}:{n}")
    for prefix, built in PREFIXES.items():
        if prefix not in literals:
            errors.append(f"tools/check_docs.py: allowlisted prefix {prefix!r} no longer appears in engine/src")
        for name in built:
            code.setdefault(name, f"built from {prefix!r}")
    if not SETTINGS.is_file():
        return errors + [f"{SETTINGS.relative_to(ROOT)}: missing"], len(code), 0
    documented = set(DOC_NAME.findall(SETTINGS.read_text(encoding="utf-8")))
    for name in sorted(set(code) - documented):
        errors.append(f"{name} ({code[name]}) is not in docs/settings.md")
    for name in sorted(documented - set(code)):
        errors.append(f"docs/settings.md lists {name}, which engine/src does not read")
    return errors, len(code), len(documented)


FENCE = re.compile(r"^\s{0,3}(`{3,}|~{3,})")
ATX = re.compile(r"^\s{0,3}(#{1,6})\s+(.*?)\s*#*\s*$")
SETEXT = re.compile(r"^\s{0,3}(=+|-+)\s*$")
HTML_ANCHOR = re.compile(r"""<a\s[^>]*?(?:name|id)\s*=\s*["']([^"']+)["']""", re.I)
INLINE_LINK = re.compile(r"!?\[(?:[^\[\]]|\[[^\]]*\])*\]\(\s*(<[^>]*>|[^)\s]*)(?:\s+(?:\"[^\"]*\"|'[^']*'|\([^)]*\)))?\s*\)")
REF_DEF = re.compile(r"^\s{0,3}\[[^\]]+\]:\s*(<[^>]*>|\S+)")
HTML_LINK = re.compile(r"""<(?:img|a|source)\s[^>]*?(?:src|href|srcset)\s*=\s*["']([^"']*)["']""", re.I)
CODE_SPAN = re.compile(r"(`+)(.+?)\1")


def prose_lines(text):
    """(line number, line) outside fenced code blocks"""
    fence = None
    for n, line in enumerate(text.splitlines(), 1):
        m = FENCE.match(line)
        if fence:
            if m and m.group(1)[0] == fence[0] and len(m.group(1)) >= len(fence):
                fence = None
            continue
        if m:
            fence = m.group(1)
            continue
        yield n, line


def slug(heading):
    """GitHub's heading anchor: the rendered text lowercased, punctuation but '-' and '_' dropped, spaces to '-'."""
    text = re.sub(r"!\[([^\]]*)\]\([^)]*\)", r"\1", heading)
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"<[^>]+>", "", text)
    text = text.strip().lower()
    text = "".join(c for c in text if c.isalnum() or c in " -_")
    return text.replace(" ", "-")


_anchors = {}


def anchors(path):
    if path not in _anchors:
        found = set()
        counts = {}
        prev = None
        for _, line in prose_lines(path.read_text(encoding="utf-8")):
            found.update(a.lower() for a in HTML_ANCHOR.findall(line))
            m = ATX.match(line)
            heading = m.group(2) if m else None
            if heading is None and prev and SETEXT.match(line) and prev.strip() and not ATX.match(prev):
                heading = prev.strip()
            prev = line
            if heading is None:
                continue
            base = slug(heading)
            n = counts.get(base, 0)
            counts[base] = n + 1
            found.add(base if n == 0 else f"{base}-{n}")
        _anchors[path] = found
    return _anchors[path]


def check_links():
    """(b): every relative link of every tracked markdown file."""
    errors = []
    files = git_files("*.md")
    links = 0
    for md in files:
        if not md.is_file():
            continue
        for n, line in prose_lines(md.read_text(encoding="utf-8")):
            bare = CODE_SPAN.sub("", line)
            targets = [t.strip("<>") for t in INLINE_LINK.findall(bare)]
            targets += [t.strip("<>") for t in REF_DEF.findall(bare)]
            targets += HTML_LINK.findall(bare)
            for target in targets:
                if not target or re.match(r"^[A-Za-z][A-Za-z0-9+.-]*:", target) or target.startswith("//"):
                    continue  # http(s), mailto and other schemes
                links += 1
                where = f"{md.relative_to(ROOT)}:{n}"
                path_part, _, anchor = target.partition("#")
                path_part = urllib.parse.unquote(path_part.split("?", 1)[0])
                if path_part:
                    dest = (ROOT / path_part.lstrip("/")) if path_part.startswith("/") else (md.parent / path_part)
                    dest = dest.resolve()
                else:
                    dest = md
                if not dest.exists():
                    errors.append(f"{where}: {target}: {path_part} does not exist")
                    continue
                if anchor and dest.suffix == ".md" and dest.is_file():
                    if urllib.parse.unquote(anchor).lower() not in anchors(dest):
                        errors.append(f"{where}: {target}: no heading #{anchor} in {dest.relative_to(ROOT)}")
    return errors, len(files), links


def main():
    var_errors, n_code, n_doc = check_variables()
    link_errors, n_files, n_links = check_links()
    print(f"variables: {n_code} read in engine/src, {n_doc} named in docs/settings.md")
    print(f"links: {n_links} relative links in {n_files} tracked markdown files")
    for title, errors in (("variable check", var_errors), ("link check", link_errors)):
        if errors:
            print(f"\n{title}: {len(errors)} failure(s)")
            for e in errors:
                print(f"  {e}")
    if var_errors or link_errors:
        return 1
    print("ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
