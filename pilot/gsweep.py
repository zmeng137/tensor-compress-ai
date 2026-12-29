"""Pilot 4. Granularity sweep at exactly equal parameters. A two-core MPO with modes m=(g, M/g), n=(N/g, g) and bond r
stores r(M+N) numbers for every g: g=1 is the matrix SVD, larger g is a sum of Kronecker products, and direct
contraction costs g/c times dense FLOPs (c = compression). Which g truncates real weights best, in Frobenius norm and
in the full activation metric (optimised on WikiText-2 train covariance, scored on train and on held-out test)?"""
import argparse, json, torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from tnlib import *
ap = argparse.ArgumentParser(); ap.add_argument("--repo", default="Qwen/Qwen3-1.7B"); ap.add_argument("--dev", default="cuda:0"); ap.add_argument("--out", required=True)
ap.add_argument("--layers", type=int, nargs="+", default=[5, 14, 23]); ap.add_argument("--gs", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64]); ap.add_argument("--rhos", type=float, nargs="+", default=[0.5, 0.25])
ap.add_argument("--mods", nargs="+", default=["self_attn.q_proj", "self_attn.o_proj", "mlp.up_proj", "mlp.down_proj"]); ap.add_argument("--iters", type=int, default=100); ap.add_argument("--ncal", type=int, default=128)
a = ap.parse_args(); repo, dev, layers, mods, gs, rhos = a.repo, a.dev, a.layers, a.mods, a.gs, a.rhos
torch.manual_seed(0)
src = lambda n: n.replace("k_proj", "q_proj").replace("v_proj", "q_proj").replace("up_proj", "gate_proj")
tok = AutoTokenizer.from_pretrained(repo); model = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.bfloat16).to(dev).eval()
lin = {f"model.layers.{l}.{m}": model.get_submodule(f"model.layers.{l}.{m}") for l in layers for m in mods}
def second_moments(split, n, seed=0):
    """Input second moments of the selected layers: n random windows from train, or the first n windows of test."""
    ids = tok("\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split)["text"]), return_tensors="pt").input_ids[0]
    st = torch.randint(0, len(ids) - 2048, (n,), generator=torch.Generator().manual_seed(seed)).tolist() if split == "train" else [i * 2048 for i in range(n)]
    acc = {src(k): torch.zeros(p.in_features, p.in_features, device=dev) for k, p in lin.items()}; hs = []
    for k in acc:
        def hook(mod, inp, k=k): x = inp[0].reshape(-1, inp[0].shape[-1]).float(); acc[k].addmm_(x.T, x)
        hs.append(model.get_submodule(k).register_forward_pre_hook(hook))
    with torch.no_grad():
        for t in st: model.model(ids[t:t+2048][None].to(dev), use_cache=False)
    [h.remove() for h in hs]; return {k: (v / (n * 2048)).cpu() for k, v in acc.items()}
cov, held = second_moments("train", a.ncal), second_moments("test", 100)
W0 = {n: p.weight.data.float().clone() for n, p in lin.items()}; del model, lin; torch.cuda.empty_cache()
rows = []
def raw_err(W, X, C):   # undamped metric
    D = X.double() - W.double(); C = C.double(); return float(((D @ C) * D).sum() / ((W.double() @ C) * W.double()).sum())
for n, W in W0.items():
    M, N = W.shape; Ctr, Cte = cov[src(n)].to(dev), held[src(n)].to(dev); tot = float((W.double()**2).sum()); G = torch.randn_like(W)
    for rho in rhos:
        r = int(rho * M * N / (M + N)); s = raw_err(W, wsvd(W, Ctr, r), Ctr), raw_err(W, wsvd(W, Ctr, r), Cte)
        for g in gs:
            md = ([g, M//g], [N//g, g]); e = svals2(to_mpo_tensor(W, *md)); eg = svals2(to_mpo_tensor(G, *md))
            X, l0, l1 = wmpo2(W, Ctr, rho, a.iters, md)
            row = dict(name=n, rho=rho, g=g, frob=float(1 - e[:r].sum()/tot), frob_gauss=float(1 - eg[:r].sum()/eg.sum()), w_train=raw_err(W, X, Ctr), w_test=raw_err(W, X, Cte), wsvd_train=s[0], wsvd_test=s[1])
            rows.append(row); print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
            json.dump(rows, open(a.out, "w"), indent=1)
