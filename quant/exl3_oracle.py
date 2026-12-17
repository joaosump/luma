"""exllamav3's own decode as an oracle for the EXL3 mul1 expert types (engine tests exl3_real / gpu_exl3).

    python quant/exl3_oracle.py --ext /path/to/exllamav3/exllamav3_ext --exl3 /path/to/exl3-checkpoint \
        --model model/DeepSeek-V4.1-Flash-1017-dsx-exl3m1-00001-of-00005.gguf --out DIR \
        [--layers 0,6,34,39] [--experts 1,250]

JIT-builds exllamav3's `reconstruct` (exllamav3_ext/quant/reconstruct.cu: the tensor-core dequant of its inference
kernels, exl3_dq.cuh / codebook.cuh, integer and half-integer K) with torch and writes, per sampled (layer, expert,
role), into DIR:
  l{L}.{role}.e{E}.t{TY}.k{K}.n{N}.bin     the matrix as stored in the converted GGUF (trellis | suh | svh)
  l{L}.{role}.e{E}.t{TY}.k{K}.n{N}.oracle  exllamav3's reconstruct of the checkpoint's trellis: fp16 [K][N] (row = input)
  ORACLE-REV                               the exllamav3 checkout's commit and its local changes (`git status`)
The engine's tests compare their decoders against the .oracle bits (they never see the safetensors).
"""
import argparse
import os
import subprocess
import sys

import numpy as np
import torch
from torch.utils.cpp_extension import load

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from splice_exl3m1 import EXP, Exl3, load_split, matrix_bytes  # noqa: E402

BIND = r"""
#include <torch/extension.h>
#include "quant/reconstruct.cuh"
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("reconstruct", &reconstruct, "reconstruct"); }
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ext", required=True, help="exllamav3_ext source directory")
    ap.add_argument("--exl3", required=True)
    ap.add_argument("--model", required=True, help="converted GGUF, first shard")
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", default="0,6,34,39")
    ap.add_argument("--experts", default="1,250")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    # the oracle is exllamav3's decode at this checkout: its commit and whether it had local changes, with the data
    def git(*c):
        try:
            return subprocess.run(["git", "-C", a.ext, *c], capture_output=True, text=True).stdout.strip()
        except OSError:
            return ""

    with open(os.path.join(a.out, "ORACLE-REV"), "w") as f:
        f.write(f"{git('rev-parse', 'HEAD') or 'not a git checkout'}\n{git('status', '--porcelain') or 'clean'}\n")
    build = os.path.join(a.out, "build")
    os.makedirs(build, exist_ok=True)
    with open(os.path.join(build, "bind.cpp"), "w") as f:
        f.write(BIND)
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.6")
    ext = load(name="exl3_oracle", sources=[os.path.join(build, "bind.cpp"), os.path.join(a.ext, "quant", "reconstruct.cu")],
               extra_include_paths=[a.ext], extra_cflags=["-O2"], extra_cuda_cflags=["-O3", "-lineinfo"], build_directory=build,
               verbose=False)
    x = Exl3(a.exl3)
    gguf = {}
    for h in load_split(a.model):
        for name, dims, ty, off in h.tensors:
            if EXP.match(name):
                gguf[name] = (h.path, h.data + off, dims, ty)
    role_w = {"gate": "w1", "up": "w3", "down": "w2"}
    n = 0
    for L in map(int, a.layers.split(",")):
        for e in map(int, a.experts.split(",")):
            for role in ("gate", "up", "down"):
                path, off, dims, ty = gguf[f"blk.{L}.ffn_{role}_exps.weight"]
                k, nn = dims[0], dims[1]
                mb = matrix_bytes(ty, k, nn)
                with open(path, "rb") as f:
                    f.seek(off + e * mb)
                    blob = f.read(mb)
                key = f"layers.{L}.ffn.experts.{e}.{role_w[role]}"
                _, _, _, _, shape = x.t[key + ".trellis"]
                tr = torch.frombuffer(bytearray(x.read(key + ".trellis")), dtype=torch.int16).reshape(shape).cuda()
                K = shape[2] / 16
                w = torch.empty((k, nn), dtype=torch.half, device="cuda")
                ext.reconstruct(w, tr, K, False, True)
                torch.cuda.synchronize()
                stem = f"l{L}.{role}.e{e}.t{ty}.k{k}.n{nn}"
                with open(os.path.join(a.out, stem + ".bin"), "wb") as f:
                    f.write(blob)
                w.cpu().numpy().view(np.uint16).astype("<u2").tofile(os.path.join(a.out, stem + ".oracle"))
                n += 1
                print(f"{stem}: K {K}, oracle |w| max {w.abs().max().item():.4f}", flush=True)
    print(f"ORACLE-DONE {n} matrices")


if __name__ == "__main__":
    main()
