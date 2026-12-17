"""Check a GGUF written by splice_exl3m1.py, every byte that matters:

    python quant/verify_exl3m1.py --dense DSX_T16.gguf --exl3 EXL3_DIR --model OUT-00001-of-0000N.gguf

- metadata: every key of --dense's first shard but split.* / dsx.experts_source, byte for byte;
- dense half: the same tensor names, dims, types and bytes as --dense (every tensor but the routed experts);
- routed experts: the same tensors as --dense's (all of them, unless the splice says it took only some layers:
  --layers), each with --dense's expert count; for every layer, role and expert, the stored matrix inverted back (tiles
  transposed to input-major, each u32 word's bytes reversed) equals the checkpoint's .trellis bytes, and suh / svh
  equal .suh / .svh; .mul1 is 0x83DCD12D; the type matches the trellis width.
Bounded memory (one matrix / 64 MiB chunk at a time). Prints VERIFY-OK and counts, or stops at the first difference.
"""
import argparse
import os
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from splice_exl3m1 import EXP, MUL1, ROLE, TAB, TYPE_OF_WIDTH, Exl3, load_split, matrix_bytes, nbytes  # noqa: E402

CH = 64 << 20


def same_bytes(fa, oa, fb, ob, n):
    done = 0
    while done < n:
        m = min(CH, n - done)
        if os.pread(fa, m, oa + done) != os.pread(fb, m, ob + done):
            return False
        done += m
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dense", required=True)
    ap.add_argument("--exl3", required=True)
    ap.add_argument("--model", required=True)
    a = ap.parse_args()
    dense, out = load_split(a.dense), load_split(a.model)
    skip = lambda k: k.startswith("split.") or k == "dsx.experts_source"
    dk = {k: v for k, v in dense[0].kv.items() if not skip(k)}
    ok = {k: v for k, v in out[0].kv.items() if not skip(k)}
    assert dk == ok, f"metadata differs: {sorted(set(dk) ^ set(ok)) or [k for k in dk if dk[k] != ok[k]]}"
    print(f"metadata: {len(dk)} keys equal; experts source: {out[0].kvval.get('dsx.experts_source')}", flush=True)
    fds = {}

    def fd(p):
        if p not in fds:
            fds[p] = os.open(p, os.O_RDONLY)
        return fds[p]

    src = {n: (h.path, h.data + off, dims, ty) for h in dense for n, dims, ty, off in h.tensors}
    got = {n: (h.path, h.data + off, dims, ty) for h in out for n, dims, ty, off in h.tensors}
    nd = ne = 0
    for name, (p, off, dims, ty) in src.items():
        m = EXP.match(name)
        if m or TAB.match(name):
            continue
        q, qoff, qdims, qty = got[name]
        assert (dims, ty) == (qdims, qty), (name, dims, ty, qdims, qty)
        assert same_bytes(fd(p), off, fd(q), qoff, nbytes(dims, ty)), f"{name}: bytes differ"
        nd += 1
    print(f"dense: {nd} tensors equal byte for byte", flush=True)
    # every routed expert tensor of the dense source, with its expert count (a splice of some layers says so)
    want = {n: dims for n, (_, _, dims, _) in src.items() if EXP.match(n)}
    have = {n: dims for n, (_, _, dims, _) in got.items() if EXP.match(n)}
    partial = "experts of layers" in str(out[0].kvval.get("dsx.experts_source", ""))
    extra, missing = sorted(set(have) - set(want)), sorted(set(want) - set(have))
    assert not extra, f"routed expert tensors the dense source lacks: {extra[:6]}"
    assert partial or not missing, f"{len(missing)} routed expert tensors missing: {missing[:6]}"
    for n, d in have.items():
        assert d[2] == want[n][2], f"{n}: {d[2]} experts, the dense source has {want[n][2]}"
    x = Exl3(a.exl3)
    exp = sorted((int(EXP.match(n).group(1)), n) for n in got if EXP.match(n))
    for L, name in exp:
        role = EXP.match(name).group(2)
        q, qoff, (k, n, E), ty = got[name]
        mb = matrix_bytes(ty, k, n)
        kt, nt = k // 16, n // 16
        for e in range(E):
            key = f"layers.{L}.ffn.experts.{e}.{ROLE[role]}"
            shape = x.t[key + ".trellis"][4]
            assert shape == [kt, nt, shape[2]] and TYPE_OF_WIDTH[shape[2]] == ty, (key, shape, ty)
            assert struct.unpack("<I", x.read(key + ".mul1"))[0] == MUL1, key
            blob = os.pread(fd(q), mb, qoff + e * mb)
            tb = mb - 2 * k - 2 * n
            st = np.frombuffer(blob[:tb], dtype=np.uint8).reshape(nt, kt, shape[2] // 2, 4)
            native = np.ascontiguousarray(st[:, :, :, ::-1].transpose(1, 0, 2, 3)).tobytes()
            assert native == x.read(key + ".trellis"), f"{name} expert {e}: trellis differs"
            assert blob[tb:tb + 2 * k] == x.read(key + ".suh") and blob[tb + 2 * k:] == x.read(key + ".svh"), f"{name} expert {e}: scales differ"
            ne += 1
        print(f"{name}: {E} matrices equal (type {ty})", flush=True)
    some = f" (a --layers splice: {len(have)} of {len(want)} expert tensors)" if missing else ""
    print(f"VERIFY-OK: metadata, {nd} dense tensors, {ne} expert matrices{some}")


if __name__ == "__main__":
    main()
