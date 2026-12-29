"""Pilot 1. At an equal parameter budget, how much Frobenius energy do SVD and MPO cuts capture,
for real weights vs (a) iid Gaussian of the same shape and (b) the same weights with permuted rows/columns?
Usage: spectra.py <repo> <layers> <TT orders beyond 2, may be empty> <tag>"""
import sys, json, torch
from tnlib import *
torch.manual_seed(0)
repo, layers, orders, tag = sys.argv[1], [int(x) for x in sys.argv[2].split(",")], [int(x) for x in sys.argv[3].split(",") if x], sys.argv[4]
W_ = Weights(repo)
mods = ["self_attn.q_proj","self_attn.k_proj","self_attn.v_proj","self_attn.o_proj","mlp.gate_proj","mlp.up_proj","mlp.down_proj"]
rhos = [0.1, 0.25, 0.5, 0.75]
def analyse(W):
    m, n = W.shape; tot = float((W.double()**2).sum()); out = {}
    e = svals2(W).cumsum(0) / tot
    out["svd"] = [float(e[max(1, min(len(e), int(r*m*n/(m+n))))-1]) for r in rhos]
    ms, ns = shapes(m, n, 2)
    T = to_mpo_tensor(W, ms, ns); e = svals2(T).cumsum(0) / tot
    out["mpo2"] = [float(e[max(1, min(len(e), int(r*m*n/sum(T.shape))))-1]) for r in rhos]
    for d in orders:
        ms, ns = shapes(m, n, d); T = to_mpo_tensor(W, ms, ns); v = []
        for r in rhos:
            c = tt_budget(T, r*m*n, 9); v.append(1 - float(((tt_full(c) - T.double())**2).sum())/tot)
        out[f"mpo{d}"] = v
    return out
res = []
for l in layers:
    for md in mods:
        W = W_.get(f"model.layers.{l}.{md}.weight"); m, n = W.shape
        G = torch.randn_like(W)
        P = W[torch.randperm(m, device="cuda")][:, torch.randperm(n, device="cuda")]
        row = dict(layer=l, mod=md, shape=[m, n], real=analyse(W), gauss=analyse(G), perm=analyse(P))
        res.append(row)
        print(l, md, {k: [round(x, 3) for x in v] for k, v in row["real"].items()}, "| G", {k: [round(x, 3) for x in v] for k, v in row["gauss"].items()}, flush=True)
        json.dump(dict(repo=repo, rhos=rhos, rows=res), open(f"results/spectra_{tag}.json", "w"), indent=1)
