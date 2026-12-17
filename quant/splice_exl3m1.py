"""dsx-t16's dense half + turboderp's EXL3 mul1 routed experts -> a split GGUF set (types 1020-1023).

    python quant/splice_exl3m1.py \
        --dense models/dsx-t16/DeepSeek-V4.1-Flash-1017-dsx-t16.gguf \
        --exl3 /path/to/DeepSeek-V4.1-Flash-1017-exl3-1.68bpw \
        --out model/DeepSeek-V4.1-Flash-1017-dsx-exl3m1 [--expert-shards 4] [--layers A-B[,C-D...]]

Every tensor of --dense except its routed experts (blk.L.ffn_{gate,up,down}_exps.weight, and expert type tables if
any) is copied byte for byte (copy_file_range: reflinks on btrfs), with the metadata of its first shard (split.*
rewritten, dsx.experts_source set). The routed experts come from the EXL3 safetensors (`layers.L.ffn.experts.E.{w1,
w3,w2}`: gate, up, down), each matrix re-laid without re-encoding (engine/src/t16.rs `from_exl3`): the trellis
int16 [in/16][out/16][16 K] as tiles by output column (tile (kb, nb) at nb * in/16 + kb), every little-endian u32 word
of a tile byte-reversed (stream order), then suh f16 [in] and svh f16 [out] verbatim. One GGUF tensor per layer and
role, dims [in, out, experts], type 1020 / 1021 / 1022 / 1023 for K = 1.5 / 2 / 2.5 / 3 (from the trellis width 16 K);
each matrix's .mul1 marker must be 0x83DCD12D. Expert shards hold whole layers. quant/verify_exl3m1.py checks the
result. --layers A-B[,C-D...] writes only those layers' experts (a source for harness/mix_experts.py, not a loadable model);
the EXL3 download may then lack the other shards.
"""
import argparse
import json
import os
import re
import struct

import numpy as np

EXP = re.compile(r"^blk\.(\d+)\.ffn_(gate|up|down)_exps(\.[a-z0-9_]+)?\.weight$")
TAB = re.compile(r"^blk\.\d+\.ffn_exps_(gu|down)_type$")
SCALAR = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
ROLE = {"gate": "w1", "up": "w3", "down": "w2"}
TYPE_OF_WIDTH = {24: 1020, 32: 1021, 40: 1022, 48: 1023}  # trellis u16 per tile = 16 K
MUL1 = 0x83DCD12D
# ggml (block weights, block bytes) of the dense half's types; T16 / EXL3 mul1 blobs are sized by trellis_bytes
BLOCK = {0: (1, 4), 1: (1, 2), 8: (32, 34), 10: (256, 84), 11: (256, 110), 12: (256, 144), 13: (256, 176),
         14: (256, 210), 16: (256, 66), 17: (256, 74), 18: (256, 98), 19: (256, 50), 20: (32, 18), 22: (256, 82),
         24: (1, 1), 26: (1, 4), 29: (256, 56), 30: (1, 2), 39: (32, 17), 42: (64, 18), 143: (128, 28)}
K2 = {1010: 3, 1011: 4, 1012: 5, 1020: 3, 1021: 4, 1022: 5, 1023: 6}


def matrix_bytes(ty, k, n):
    return (k // 16) * (n // 16) * 16 * K2[ty] + 2 * k + 2 * n


def nbytes(dims, ty):
    if ty in K2:
        e = 1
        for d in dims[2:]:
            e *= d
        return matrix_bytes(ty, dims[0], dims[1]) * e
    w, b = BLOCK[ty]
    n = 1
    for d in dims[1:]:
        n *= d
    assert dims[0] % w == 0, (dims, ty)
    return n * dims[0] // w * b


def split_paths(first):
    m = re.search(r"-00001-of-(\d{5})\.gguf$", first)
    if not m:
        return [first]
    n = int(m.group(1))
    return [first[:m.start()] + f"-{k:05d}-of-{n:05d}.gguf" for k in range(1, n + 1)]


class Header:
    """One GGUF shard: kv entries as raw bytes (copied verbatim), tensor infos, the data section's offset."""

    def __init__(self, path, align=32):
        self.path = path
        with open(path, "rb") as f:
            self.b = f.read(64 << 20)
        self.o = 0
        assert self.take(4) == b"GGUF", path
        ver, nt, nkv = struct.unpack("<IQQ", self.take(20))
        assert ver == 3, (path, ver)
        self.kv, self.kvval = {}, {}
        for _ in range(nkv):
            s = self.o
            k = self.string()
            v = self.value(self.u("I"))
            self.kv[k], self.kvval[k] = self.b[s:self.o], v
        self.align = int(self.kvval.get("general.alignment", align))
        self.tensors = []
        for _ in range(nt):
            name = self.string()
            dims = [self.u("Q") for _ in range(self.u("I"))]
            ty, off = self.u("I"), self.u("Q")
            self.tensors.append((name, dims, ty, off))
        self.data = (self.o + self.align - 1) // self.align * self.align
        del self.b

    def take(self, n):
        v = self.b[self.o:self.o + n]
        assert len(v) == n, "GGUF header exceeds 64 MiB"
        self.o += n
        return v

    def u(self, f):
        v = struct.unpack_from("<" + f, self.b, self.o)[0]
        self.o += struct.calcsize(f)
        return v

    def string(self):
        return self.take(self.u("Q")).decode()

    def value(self, t):
        if t in SCALAR:
            return self.u(SCALAR[t])
        if t == 8:
            return self.string()
        if t == 9:
            at, n = self.u("I"), self.u("Q")
            if at in SCALAR:
                self.o += n * struct.calcsize(SCALAR[at])
                return None
            return [self.value(at) for _ in range(n)]
        raise ValueError(t)


def load_split(first):
    hs = []
    for p in split_paths(first):
        hs.append(Header(p, hs[0].align if hs else 32))
    return hs


class Exl3:
    """The EXL3 checkpoint's safetensors: (file, absolute offset, nbytes, dtype, shape) per tensor."""

    def __init__(self, d):
        self.dir = d
        wm = json.load(open(os.path.join(d, "model.safetensors.index.json")))["weight_map"]
        self.t, self.fds = {}, {}
        for fn in sorted(set(wm.values())):
            p = os.path.join(d, fn)
            if not os.path.exists(p):  # a partial download (--layers): its tensors stay unknown
                continue
            with open(p, "rb") as f:
                hl = struct.unpack("<Q", f.read(8))[0]
                h = json.loads(f.read(hl))
            for k, v in h.items():
                if k != "__metadata__":
                    a, b = v["data_offsets"]
                    self.t[k] = (p, 8 + hl + a, b - a, v["dtype"], v["shape"])

    def read(self, key):
        p, off, n, _, _ = self.t[key]
        if p not in self.fds:
            self.fds[p] = os.open(p, os.O_RDONLY)
        b = os.pread(self.fds[p], n, off)
        assert len(b) == n, key
        return b

    def matrix(self, L, e, role):
        """(type, in, out, blob bytes) of one routed expert matrix in the GGUF layout"""
        key = f"layers.{L}.ffn.experts.{e}.{ROLE[role]}"
        _, _, _, dt, shape = self.t[key + ".trellis"]
        assert dt == "I16" and len(shape) == 3 and shape[2] in TYPE_OF_WIDTH, (key, dt, shape)
        kt, nt, w = shape
        k, n, ty = 16 * kt, 16 * nt, TYPE_OF_WIDTH[w]
        for s, ln in (("suh", k), ("svh", n)):
            assert self.t[f"{key}.{s}"][3:] == ("F16", [ln]), (key, s, self.t[f"{key}.{s}"][3:])
        assert self.t[key + ".mul1"][3:] == ("I32", []), key
        m = struct.unpack("<I", self.read(key + ".mul1"))[0]
        assert m == MUL1, f"{key}.mul1 = {m:#x}, not the mul1 codebook's {MUL1:#x}"
        tr = np.frombuffer(self.read(key + ".trellis"), dtype=np.uint8).reshape(kt, nt, 2 * w // 4, 4)
        blob = np.ascontiguousarray(tr[:, :, :, ::-1].transpose(1, 0, 2, 3)).tobytes()
        blob += self.read(key + ".suh") + self.read(key + ".svh")
        assert len(blob) == matrix_bytes(ty, k, n)
        return ty, k, n, blob


def kv_entry(key, fmt_type, fmt, value):
    k = key.encode()
    return struct.pack("<Q", len(k)) + k + struct.pack("<I", fmt_type) + struct.pack("<" + fmt, value)


def kv_string(key, s):
    k, v = key.encode(), s.encode()
    return struct.pack("<Q", len(k)) + k + struct.pack("<I", 8) + struct.pack("<Q", len(v)) + v


def write_shard(path, kvs, items, align):
    """items: (name, dims, type, nbytes, src) with src ("copy", path, offset) or ("gen", iterator of bytes)"""
    hdr = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(items), len(kvs)))
    for e in kvs:
        hdr += e
    off, offs = 0, []
    for name, dims, ty, n, _ in items:
        nm = name.encode()
        hdr += struct.pack("<Q", len(nm)) + nm + struct.pack("<I", len(dims)) + struct.pack(f"<{len(dims)}Q", *dims)
        hdr += struct.pack("<IQ", ty, off)
        offs.append(off)
        off += (n + align - 1) // align * align
    data0 = (len(hdr) + align - 1) // align * align
    hdr += b"\0" * (data0 - len(hdr))
    tmp = path + ".tmp"
    with open(tmp, "wb") as out:
        out.write(hdr)
        out.truncate(data0 + off)
        fds = {}
        for (name, dims, ty, n, src), o in zip(items, offs):
            if src[0] == "copy":
                if src[1] not in fds:
                    fds[src[1]] = os.open(src[1], os.O_RDONLY)
                done = 0
                while done < n:
                    moved = os.copy_file_range(fds[src[1]], out.fileno(), min(n - done, 1 << 30), src[2] + done, data0 + o + done)
                    if moved == 0:
                        raise IOError(f"{name}: copy_file_range from {src[1]} returned 0 at {done} of {n} bytes")
                    done += moved
            else:
                done = 0
                for b in src[1]:
                    os.pwrite(out.fileno(), b, data0 + o + done)
                    done += len(b)
                assert done == n, (name, done, n)
        for fd in fds.values():
            os.close(fd)
        out.flush()
        os.fsync(out.fileno())
    os.replace(tmp, path)
    return data0 + off


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dense", required=True, help="dsx-t16 GGUF (first shard)")
    ap.add_argument("--exl3", required=True, help="the EXL3 checkpoint directory (model.safetensors.index.json)")
    ap.add_argument("--out", required=True, help="output prefix (-0000k-of-0000n.gguf appended)")
    ap.add_argument("--expert-shards", type=int, default=4)
    ap.add_argument("--layers", help="A-B[,C-D...]: only these layers' experts (a mix_experts.py source, not a loadable "
                    "model), e.g. 6-34 of a checkpoint whose other layers are a K the engine has no type for")
    a = ap.parse_args()
    dense = load_split(a.dense)
    align = dense[0].align
    x = Exl3(a.exl3)

    dense_items, old = [], {}
    for h in dense:
        for name, dims, ty, off in h.tensors:
            m = EXP.match(name)
            if m or TAB.match(name):
                if m and m.group(3) is None:
                    old[(int(m.group(1)), m.group(2))] = dims
                continue
            dense_items.append((name, dims, ty, nbytes(dims, ty), ("copy", h.path, h.data + off)))
    layers = sorted({L for L, _ in old})
    n_layers = int(dense[0].kvval.get("deepseek41.block_count", len(layers)))
    assert layers == list(range(n_layers)) and len(old) == 3 * n_layers, (layers, n_layers, len(old))

    def tensor(L, role):
        k, n, ne = old[(L, role)]
        ty, kk, nn, _ = x.matrix(L, 0, role)
        assert (kk, nn) == (k, n), (L, role, (kk, nn), (k, n))
        for e in range(ne):  # every expert of the layer present, with this layer's K for the role
            key = f"layers.{L}.ffn.experts.{e}.{ROLE[role]}.trellis"
            assert x.t[key][4] == x.t[f"layers.{L}.ffn.experts.0.{ROLE[role]}.trellis"][4], key
        def gen():
            for e in range(ne):
                t, _, _, blob = x.matrix(L, e, role)
                assert t == ty
                yield blob
        return (f"blk.{L}.ffn_{role}_exps.weight", [k, n, ne], ty, matrix_bytes(ty, k, n) * ne, ("gen", gen()))

    keep = set()
    for item in (a.layers or f"0-{n_layers - 1}").split(","):
        lo, _, hi = item.partition("-")
        keep.update(range(int(lo), int(hi or lo) + 1))
    layers = [L for L in layers if L in keep]
    by_layer = {L: [tensor(L, r) for r in ("gate", "up", "down")] for L in layers}
    total = sum(it[3] for L in layers for it in by_layer[L])
    groups, cur, acc = [], [], 0
    for L in layers:
        cur += by_layer[L]
        acc += sum(it[3] for it in by_layer[L])
        if acc >= total * (len(groups) + 1) / a.expert_shards and len(groups) < a.expert_shards - 1:
            groups.append(cur)
            cur = []
    groups.append(cur)
    n = 1 + len(groups)

    def split_kv(k):
        kv = [kv_entry("split.no", 2, "H", k), kv_entry("split.count", 2, "H", n),
              kv_entry("split.tensors.count", 5, "i", len(dense_items) + sum(len(g) for g in groups))]
        return kv + ([kv_entry("general.alignment", 4, "I", align)] if k > 0 else [])

    base = [v for k, v in dense[0].kv.items() if not k.startswith("split.") and k != "dsx.experts_source"]
    qc = json.load(open(os.path.join(a.exl3, "quantization_config.json")))
    mf = os.path.join(a.exl3, "download-manifest.json")  # repo / branch / revision, when the download script left it
    rev = json.load(open(mf)) if os.path.exists(mf) else {}
    name = f"{rev['repo']}@{rev['branch']} ({rev['revision'][:12]})" if rev else os.path.basename(os.path.normpath(a.exl3))
    src = f"{name}: exl3 {qc.get('version')} {qc.get('codebook')}, {qc.get('bits')} bpw"
    if a.layers:
        src += f", experts of layers {a.layers} only"
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    paths = [f"{a.out}-{k:05d}-of-{n:05d}.gguf" for k in range(1, n + 1)]
    sz = write_shard(paths[0], base + split_kv(0) + [kv_string("dsx.experts_source", src)], dense_items, align)
    print(f"{paths[0]}: {len(dense_items)} dense tensors, {sz / 1e9:.2f} GB", flush=True)
    for k, g in enumerate(groups, 1):
        sz = write_shard(paths[k], split_kv(k), g, align)
        tys = sorted({it[2] for it in g})
        print(f"{paths[k]}: {len(g)} expert tensors (layers {g[0][0].split('.')[1]}-{g[-1][0].split('.')[1]}, types {tys}), "
              f"{sz / 1e9:.2f} GB", flush=True)
    print("SPLICE-DONE")


if __name__ == "__main__":
    main()
