"""Compare a `luma qwen-tf` dump against the llama.cpp FP32 oracle dump (qwen4exp-dump, dump-f32).

usage: python qwen_oracle_cmp.py <luma dump dir> <oracle dump dir> [--taps] [--json out.json]

Reports per position KL(oracle || luma) over the full vocabulary (natural log), argmax agreement, max |dlogit|,
per-layer rel L2 of l_last (all 4 hc streams) and routed-set overlap per layer. With --taps also compares every
QW_TAPS file (<oracle key>.f32, one row per position) in the luma dump dir against the oracle node of that key.
"""
import json
import os
import sys

import numpy as np


class Oracle:
    def __init__(self, d):
        self.d = d
        self.ix = json.load(open(f"{d}/index.json"))
        self.by_key = {t["key"]: t for t in self.ix["tensors"]}

    def get(self, key):
        t = self.by_key[key]
        dt = np.int32 if t["dtype"] == "int32" else np.float32
        shape = [n for n in reversed(t["ne"])]
        return np.fromfile(f"{self.d}/{t['file']}", dtype=dt).reshape(shape).squeeze()

    def logits(self):
        a = self.ix["api_logits"]
        return np.fromfile(f"{self.d}/{a['file']}", dtype=np.float32).reshape(a["shape"])


def log_softmax(x):
    x = x.astype(np.float64)
    m = x.max(-1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(-1, keepdims=True))


def rel_l2(a, b):
    a = a.astype(np.float64).reshape(len(a), -1)
    b = b.astype(np.float64).reshape(len(b), -1)
    return np.linalg.norm(a - b, axis=1) / np.maximum(np.linalg.norm(a, axis=1), 1e-30)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    mine, odir = args[0], args[1]
    out_json = sys.argv[sys.argv.index("--json") + 1] if "--json" in sys.argv else None
    meta = json.load(open(f"{mine}/meta.json"))
    P, V, L, hc, D, K = meta["n"], meta["vocab"], meta["layers"], meta["hc"], meta["dim"], meta["k"]
    o = Oracle(odir)
    rep = {}

    a = o.logits()[:P]
    b = np.fromfile(f"{mine}/logits.f32", dtype=np.float32).reshape(-1, V)[:P]
    P = min(len(a), len(b))
    a, b = a[:P], b[:P]
    la, lb = log_softmax(a), log_softmax(b)
    kl = (np.exp(la) * (la - lb)).sum(-1)
    am = a.argmax(-1) == b.argmax(-1)
    d = np.abs(a - b)
    rep.update(positions=P, kl_mean=float(kl.mean()), kl_median=float(np.median(kl)), kl_p95=float(np.quantile(kl, 0.95)),
               kl_max=float(kl.max()), kl_max_pos=int(kl.argmax()), argmax_agree=float(am.mean()),
               argmax_disagree=[int(i) for i in np.nonzero(~am)[0]], max_abs_dlogit=float(d.max()), mean_abs_dlogit=float(d.mean()))

    ll = np.fromfile(f"{mine}/l_last.f32", dtype=np.float32).reshape(-1, L, hc * D)[:P]
    sel = np.fromfile(f"{mine}/topk.i32", dtype=np.int32).reshape(-1, L, K)[:P]
    per_layer = []
    for l in range(L):
        ol = o.get(f"l_last-{l}#0").reshape(-1, hc * D)[:P]
        r = rel_l2(ol, ll[:, l])
        ot = o.get(f"ffn_moe_topk-{l}#0").reshape(-1, K)[:P]
        ov = np.mean([len(set(ot[i]) & set(sel[i, l])) / K for i in range(P)])
        per_layer.append(dict(layer=l, l_last_rel_l2_mean=float(r.mean()), l_last_rel_l2_max=float(r.max()), expert_overlap=float(ov)))
    rep["expert_overlap_mean"] = float(np.mean([x["expert_overlap"] for x in per_layer]))
    rep["layers"] = per_layer

    if "--taps" in sys.argv:
        taps = {}
        for f in sorted(os.listdir(mine)):
            if not f.endswith(".f32") or f in ("logits.f32", "l_last.f32", "weights.f32"):
                continue
            key = f[:-4]
            if key not in o.by_key:
                continue
            mv = np.fromfile(f"{mine}/{f}", dtype=np.float32)
            ov = o.get(key)
            n = ov.size // len(o.get("model.input_embed#0")) if ov.ndim > 0 else 1
            ov = ov.reshape(-1, n)
            mv = mv.reshape(-1, n)
            q = min(len(mv), len(ov))
            r = rel_l2(ov[:q], mv[:q])
            taps[key] = dict(rows=q, rel_l2_mean=float(r.mean()), rel_l2_max=float(r.max()), worst_pos=int(r.argmax()))
        rep["taps"] = taps

    print(f"positions {P}: KL mean {rep['kl_mean']:.5f} median {rep['kl_median']:.5f} p95 {rep['kl_p95']:.4f} max {rep['kl_max']:.4f} (pos {rep['kl_max_pos']})")
    print(f"argmax agreement {rep['argmax_agree'] * 100:.1f}% (disagree at {rep['argmax_disagree']}), max |dlogit| {rep['max_abs_dlogit']:.3f}, mean {rep['mean_abs_dlogit']:.4f}")
    print(f"expert overlap mean {rep['expert_overlap_mean']:.4f}")
    for x in per_layer:
        print(f"  L{x['layer']:2d}: l_last rel L2 mean {x['l_last_rel_l2_mean']:.2e} max {x['l_last_rel_l2_max']:.2e}  overlap {x['expert_overlap']:.3f}")
    for k, v in rep.get("taps", {}).items():
        print(f"  tap {k:32s} rows {v['rows']:3d} rel L2 mean {v['rel_l2_mean']:.2e} max {v['rel_l2_max']:.2e} (pos {v['worst_pos']})")
    if out_json:
        json.dump(rep, open(out_json, "w"), indent=1)


if __name__ == "__main__":
    main()
