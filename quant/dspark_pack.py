#!/usr/bin/env python3
"""DeepSeek V4.1's draft model (DSpark, the checkpoint's mtp.* tensors) as LUMA_DSPARK reads it.

  dspark_pack.py CHECKPOINT OUT --tokens COUNTS [--vocab N] [--counts FILE --experts A,B,C]

CHECKPOINT  a directory with the shards that hold mtp.* and the output head (head.weight); the others are not needed
OUT         the directory to write: drafter.safetensors, words.safetensors, config.json
--tokens    which tokens to be able to draft: a text file of token ids, separated by white space, in any text like
            what will be generated; the N (--vocab, default 32768) most frequent are kept, then the lowest ids. While
            serving, words of the conversation replace the least frequent of them, from words.safetensors (every token's
            rows; read from the file as needed)
--counts    which experts to keep: the file LUMA_DSPARK_COUNTS wrote while a pack with every expert ran
--experts   how many of each stage's 128, most picked first (default: all, 4.3 GB of VRAM; 32,20,12 take 1.1 GB)

The experts become 2-bit, every other matrix MXFP4 (docs/formats.md). numpy only.
"""

import argparse
import json
import mmap
import os
import struct
import sys
from pathlib import Path

import numpy as np

STAGES, EXPERTS, NOISE = 3, 128, 128799
E2M1 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6], np.float32)
# (lo, hi) of the 2-bit pairs
PAIRS = ((1.0, 3.0), (1.5, 4.0), (1.0, 4.0), (2.0, 6.0))


class Shards:
    """The checkpoint's tensors by name, from every *.safetensors file in it."""

    def __init__(self, path):
        self.at = {}
        for p in sorted(Path(path).glob("*.safetensors")):
            with open(p, "rb") as f:
                m = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            n = struct.unpack("<Q", m[:8])[0]
            for name, t in json.loads(m[8 : 8 + n]).items():
                if name != "__metadata__":
                    self.at[name] = (m, 8 + n + t["data_offsets"][0], 8 + n + t["data_offsets"][1], t["dtype"], t["shape"])

    def raw(self, name):
        if name not in self.at:
            sys.exit(f"{name}: not in the checkpoint's shards")
        m, a, b, dtype, shape = self.at[name]
        return np.frombuffer(m, {"BF16": "<u2", "F32": "<f4"}.get(dtype, "u1"), offset=a, count=(b - a) // {"BF16": 2, "F32": 4}.get(dtype, 1)), dtype, shape

    def bf16(self, name):
        x, dtype, shape = self.raw(name)
        assert dtype == "BF16", f"{name}: {dtype}"
        return x.reshape(shape)

    def f32(self, name):
        x, dtype, shape = self.raw(name)
        return x.reshape(shape) if dtype == "F32" else (self.bf16(name).astype(np.uint32) << 16).view(np.float32)

    def scale(self, name):
        x, _, shape = self.raw(name)
        return np.exp2(x.reshape(shape).astype(np.float32) - 127)

    def fp8(self, name):
        """An E4M3 matrix with a scale per 32 x 32 block."""
        x, _, shape = self.raw(name + ".weight")
        s = self.scale(name + ".scale").repeat(32, 0)[: shape[0]].repeat(32, 1)[:, : shape[1]]
        e, m = (x >> 3 & 15).astype(np.int32), (x & 7).astype(np.float32)
        v = np.where(e > 0, np.ldexp(1 + m / 8, e - 7), np.ldexp(m / 8, -6)).astype(np.float32)
        # (what the checkpoint's own code computes with: bf16)
        return round_bf16(np.where(x >> 7, -v, v).reshape(shape) * s)

    def fp4(self, name):
        """An E2M1 matrix, two values a byte, with a scale per 32 inputs."""
        x, _, shape = self.raw(name + ".weight")
        x = x.reshape(shape)
        c = np.stack([x & 15, x >> 4], -1).reshape(shape[0], -1)
        v = E2M1[c & 7] * np.where(c >> 3, -1, 1).astype(np.float32)
        return v * self.scale(name + ".scale").repeat(32, 1)


def round_bf16(x):
    u = x.view(np.uint32)
    return ((u + 0x7FFF + (u >> 16 & 1)) & 0xFFFF0000).astype(np.uint32).view(np.float32)


def blocks(w):
    y = w.reshape(len(w), -1, 32)
    top = np.maximum(np.abs(y).max(-1, keepdims=True), 1e-30)
    return y, np.abs(y), np.ceil(np.log2(top / 6)).astype(np.int32)


def by_rows(f, w, step=1024):
    parts = [f(w[i : i + step]) for i in range(0, len(w), step)]
    return tuple(np.concatenate(p) for p in zip(*parts))


def mxfp4(w):
    """[rows][k] -> nibbles [rows][k / 2], the first value low; UE8M0 scales [rows][k / 32]; least squared error"""
    y, a, e0 = blocks(w)
    cut, best = (E2M1[1:] + E2M1[:-1]) / 2, None
    for d in range(-3, 1):
        s = np.exp2((e0 + d).astype(np.float32))
        c = np.searchsorted(cut, a / s).astype(np.uint8)
        err = np.square(E2M1[c] * s - a).sum(-1, keepdims=True)
        if best is None:
            best, code, exp = err, c, e0 + d
        else:
            k = err < best
            best, code, exp = np.where(k, err, best), np.where(k, c, code), np.where(k, e0 + d, exp)
    code = (code | (y < 0).astype(np.uint8) << 3).reshape(len(w), -1)
    return code[:, 0::2] | code[:, 1::2] << 4, np.clip(exp[..., 0] + 127, 1, 254).astype(np.uint8)


def two_bit(w):
    """[rows][k] -> words [rows][k / 4 bytes], the blocks' pair and scale [rows][k / 32]"""
    y, a, e0 = blocks(w)
    best = None
    for d in range(-3, 2):
        s = np.exp2((e0 + d).astype(np.float32))
        for p, (lo, hi) in enumerate(PAIRS):
            h = a / s > (lo + hi) / 2
            err = np.square(np.where(h, np.float32(hi), np.float32(lo)) * s - a).sum(-1, keepdims=True)
            if best is None:
                best, up, exp, pair = err, h, e0 + d, np.full_like(e0, p)
            else:
                k = err < best
                best, up, exp, pair = np.where(k, err, best), np.where(k, h, up), np.where(k, e0 + d, exp), np.where(k, p, pair)
    exp = exp[..., 0] + 127
    assert exp.min() >= 64 and exp.max() < 128, "a scale outside 2^-63 .. 1"
    h, n = (x.astype(np.uint8).reshape(len(w), -1, 2, 4, 8) for x in (up, y < 0))
    v = h[:, :, 0] | h[:, :, 1] << 1 | n[:, :, 1] << 2 | n[:, :, 0] << 3
    return (v[..., 0::2] | v[..., 1::2] << 4).reshape(len(w), -1), (pair[..., 0] << 6 | exp - 64).astype(np.uint8)


def save(path, tensors):
    names = {np.dtype("u1"): "U8", np.dtype("<u2"): "BF16", np.dtype("<f4"): "F32", np.dtype("<i4"): "I32"}
    head, at = {}, 0
    for n, x in tensors.items():
        head[n] = {"dtype": names[x.dtype], "shape": list(x.shape), "data_offsets": [at, at + x.nbytes]}
        at += x.nbytes
    h = json.dumps(head).encode()
    h += b" " * (-len(h) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)) + h)
        for x in tensors.values():
            f.write(np.ascontiguousarray(x).tobytes())
    return at


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint")
    p.add_argument("out")
    p.add_argument("--tokens", required=True)
    p.add_argument("--vocab", type=int, default=32768)
    p.add_argument("--counts")
    p.add_argument("--experts", default=f"{EXPERTS}")
    a = p.parse_args()
    keep = [int(x) for x in a.experts.split(",")]
    keep = keep * STAGES if len(keep) == 1 else keep
    if len(keep) != STAGES or not all(3 <= k <= EXPERTS for k in keep):
        p.error(f"--experts: one number or {STAGES}, each 3 to {EXPERTS}")
    if min(keep) < EXPERTS and not a.counts:
        p.error("--experts below all of them needs --counts")
    counts = np.zeros((STAGES, EXPERTS), np.int64)
    for z, e, n in json.load(open(a.counts)) if a.counts else []:
        counts[z, e] = n
    st, out = Shards(a.checkpoint), {}

    def put(name, w):
        out[name + ".q"], out[name + ".s"] = by_rows(mxfp4, w)

    kept, ctx = [], []
    for z in range(STAGES):
        t = f"mtp.{z}."
        e = np.sort(np.argsort(-counts[z], kind="stable")[: keep[z]])
        kept.append([int(x) for x in e])
        kv = st.fp8(t + "attn.wkv")
        ctx.append(kv)
        put(f"{z}.qkv", np.concatenate([st.fp8(t + "attn.wq_a"), kv]))
        for n in ("wq_b", "wo_a", "wo_b"):
            put(f"{z}.{n}", st.fp8(t + "attn." + n))
        for n, k in (("q_norm", "attn.q_norm.weight"), ("kv_norm", "attn.kv_norm.weight"), ("sink", "attn.attn_sink"), ("attn_norm", "attn_norm.weight"), ("ffn_norm", "ffn_norm.weight"), ("bias", "ffn.gate.bias")):
            out[f"{z}.{n}"] = st.f32(t + k)
        for n in ("hc_attn_fn", "hc_attn_scale", "hc_attn_base", "hc_ffn_fn", "hc_ffn_scale", "hc_ffn_base"):
            out[f"{z}.{n}"] = st.f32(t + n)
        out[f"{z}.gate"] = st.bf16(t + "ffn.gate.weight")
        put(f"{z}.sh_gu", np.concatenate([st.fp8(t + "ffn.shared_experts.w1"), st.fp8(t + "ffn.shared_experts.w3")]))
        put(f"{z}.sh_dn", st.fp8(t + "ffn.shared_experts.w2"))
        x = lambda e, w: st.fp4(f"{t}ffn.experts.{e}.{w}")
        for n, m in (("gu", lambda e: np.concatenate([x(e, "w1"), x(e, "w3")])), ("dn", lambda e: x(e, "w2"))):
            q = [by_rows(two_bit, m(i)) for i in e]
            out[f"{z}.{n}.q"], out[f"{z}.{n}.s"] = (np.stack([v[i] for v in q]) for i in (0, 1))
        print(f"stage {z}: {len(e)} experts" + (f", {100 * counts[z][e].sum() / counts[z].sum():.0f}% of the picks" if a.counts else ""), flush=True)
    put("main_proj", st.fp8("mtp.0.main_proj"))
    out["main_norm"] = st.f32("mtp.0.main_norm.weight")
    put("ctx_kv", np.concatenate(ctx))
    last = f"mtp.{STAGES - 1}."
    out["norm"] = st.f32(last + "norm.weight")
    out["markov_embed"] = st.bf16(last + "markov_head.embed.weight")
    head = st.bf16("head.weight")
    ids = np.array(open(a.tokens).read().split(), np.int64)
    order = np.argsort(-np.bincount(ids, minlength=len(head)), kind="stable")
    ids = np.sort(order[: a.vocab])
    q, s = by_rows(lambda w: mxfp4((w.astype(np.uint32) << 16).view(np.float32)), head)
    words = {"order": order.astype(np.int32), "head.q": q, "head.s": s, "markov_head": st.bf16(last + "markov_head.head.weight")}
    for n in ("head.q", "head.s", "markov_head"):
        out[n] = words[n][ids]
    out["ids"] = ids.astype(np.int32)
    os.makedirs(a.out, exist_ok=True)
    save(Path(a.out) / "words.safetensors", words)
    n = save(Path(a.out) / "drafter.safetensors", out)
    inter = out["0.sh_dn.q"].shape[1] * 2
    cfg = dict(format="dspark-1", dim=int(head.shape[1]), inter=inter, target_layers=[37, 38, 39], noise=NOISE, route_scale=1.5, swiglu_limit=10.0, vocab=a.vocab, experts=kept)
    with open(Path(a.out) / "config.json", "w") as f:
        json.dump(cfg, f)
    print(f"{n / 1e6:.0f} MB, {(n - out['markov_embed'].nbytes) / 1e6:.0f} of it on the GPU")


if __name__ == "__main__":
    main()
