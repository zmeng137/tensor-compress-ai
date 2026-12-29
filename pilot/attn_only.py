"""Pilot 5. Attention-only compression, activation-weighted SVD against activation-weighted two-core MPO, same storage for every
matrix, no healing. Run the stages in order; `fit` can be split over GPUs with --part i/n.
  cov   input second moments of q_proj (= k, v) and o_proj on WikiText-2 train
  fit   reconstructions for every layer and ratio, saved to --cache
  eval  WikiText-2 test and C4 validation, per-segment losses, dense MLPs"""
import os, json, math, argparse, torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from tnlib import *
ap = argparse.ArgumentParser(); ap.add_argument("stage", choices=["cov", "fit", "eval"]); ap.add_argument("--repo", required=True); ap.add_argument("--cache", required=True)
ap.add_argument("--rhos", type=float, nargs="+", default=[0.75, 0.5]); ap.add_argument("--iters", type=int, default=200); ap.add_argument("--part", default="0/1"); ap.add_argument("--dev", default="cuda:0"); ap.add_argument("--out")
a = ap.parse_args(); dev = a.dev; tag = a.repo.split("/")[-1]; covf = f"{a.cache}/{tag}_attncov.pt"; T4 = ("q_proj", "k_proj", "v_proj", "o_proj"); fn = lambda n, rho: f"{a.cache}/{tag}_attn_{n}_{rho}_{a.iters}.pt"
if a.stage == "fit":
    W_ = Weights(a.repo); cov = torch.load(covf, mmap=True); L = 1 + max(int(n.split(".")[2]) for n in cov); i, k = map(int, a.part.split("/"))
    for l in range(i, L, k):
        for t in T4:
            n = f"model.layers.{l}.self_attn.{t}"
            if all(os.path.exists(fn(n, r)) for r in a.rhos): continue
            W = W_.get(n + ".weight", dev); C = cov[n if t == "o_proj" else n.replace(t, "q_proj")].to(dev); m, d = W.shape
            for rho in a.rhos:
                S = wsvd(W, C, int(rho * m * d / (m + d))); M, l0, l1 = wmpo2(W, C, rho, a.iters)
                e = dict(svd=werr(W, S, C), mpo=werr(W, M, C)); torch.save(dict(svd=S.to(torch.bfloat16).cpu(), mpo=M.to(torch.bfloat16).cpu(), werr=e), fn(n, rho)); print(n, rho, {k: round(float(v), 5) for k, v in e.items()}, flush=True)
    raise SystemExit
tok = AutoTokenizer.from_pretrained(a.repo); model = AutoModelForCausalLM.from_pretrained(a.repo, dtype=torch.bfloat16).to(dev).eval()
lin = {n: p for n, p in model.named_modules() if isinstance(p, torch.nn.Linear) and "self_attn" in n}
wiki = lambda s: tok("\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=s)["text"]), return_tensors="pt").input_ids[0]
if a.stage == "cov":
    train = wiki("train"); st = torch.randint(0, len(train) - 2048, (128,), generator=torch.Generator().manual_seed(0)); acc = {}
    for n, p in lin.items():
        if n.endswith(("q_proj", "o_proj")):
            acc[n] = torch.zeros(p.in_features, p.in_features, device=dev)
            def hook(mod, inp, n=n):
                x = inp[0][0].float(); acc[n].addmm_(x.T, x)
            p.register_forward_pre_hook(hook)
    with torch.no_grad():
        for s in st: model.model(train[s:s+2048][None].to(dev), use_cache=False)
    torch.save({n: (c / (128 * 2048)).cpu() for n, c in acc.items()}, covf); raise SystemExit
c4 = load_dataset("json", data_files="https://huggingface.co/datasets/allenai/c4/resolve/main/en/c4-validation.00000-of-00008.json.gz", split="train")
ids = {"wikitext2": wiki("test"), "c4": tok("\n\n".join(c4[i]["text"] for i in range(600)), return_tensors="pt").input_ids[0]}; res = {}
@torch.no_grad()
def nll(x, L=2048): return [float(torch.nn.functional.cross_entropy(model(x[i*L:(i+1)*L][None].to(dev), use_cache=False).logits[0, :-1].float(), x[i*L+1:(i+1)*L].to(dev))) for i in range(min(len(x) // L, 145))]
def score(name): res[name] = {k: nll(v) for k, v in ids.items()}; print(name, {k: round(math.exp(sum(v) / len(v)), 2) for k, v in res[name].items()}, flush=True); json.dump(res, open(a.out, "w"))
orig = {n: p.weight.data.cpu().clone() for n, p in lin.items()}; score("dense")
for bits in (4, 3):
    for n, p in lin.items(): p.weight.data.copy_(rtn(orig[n].to(dev).float(), bits).to(torch.bfloat16))
    score(f"rtn{bits}")
for rho in a.rhos:
    D = {n: torch.load(fn(n, rho)) for n in lin}; print(rho, "mean weighted error", {k: round(sum(float(d["werr"][k]) for d in D.values()) / len(D), 4) for k in ("svd", "mpo")})
    for k in ("svd", "mpo"):
        for n, p in lin.items(): p.weight.data.copy_(D[n][k])
        score(f"{k}:{rho}")
