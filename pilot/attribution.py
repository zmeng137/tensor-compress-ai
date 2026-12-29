"""Pilot 4. Why does the activation-weighted MPO give a lower whole-model PPL than the activation-weighted SVD although its
weighted error is higher? Start from all-SVD, switch one matrix type at a time to MPO (and the reverse), and score on two
text domains: WikiText-2 test (same domain as calibration) and C4 validation (different domain). Needs MPO fits cached by ppl.py --cache."""
import sys, json, math, argparse, torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from tnlib import *
ap = argparse.ArgumentParser(); ap.add_argument("--repo", default="Qwen/Qwen3-1.7B"); ap.add_argument("--cov", required=True); ap.add_argument("--cache", required=True)
ap.add_argument("--rho", default="0.75"); ap.add_argument("--iters", type=int, default=200); ap.add_argument("--skip", nargs="*", default=["layers.2.mlp"]); ap.add_argument("--dev", default="cuda:1"); ap.add_argument("--out", required=True)
a = ap.parse_args(); dev = a.dev; rho = float(a.rho)
tok = AutoTokenizer.from_pretrained(a.repo); model = AutoModelForCausalLM.from_pretrained(a.repo, dtype=torch.bfloat16).to(dev).eval()
c4 = load_dataset("json", data_files="https://huggingface.co/datasets/allenai/c4/resolve/main/en/c4-validation.00000-of-00008.json.gz", split="train")
txt = {"wikitext2": "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"]), "c4": "\n\n".join(c4[i]["text"] for i in range(600))}
ids = {k: tok(v, return_tensors="pt").input_ids[0] for k, v in txt.items()}
@torch.no_grad()
def nll(x, L=2048):   # per-segment mean NLL
    return torch.tensor([float(torch.nn.functional.cross_entropy(model(x[i*L:(i+1)*L][None].to(dev), use_cache=False).logits[0, :-1].float(), x[i*L+1:(i+1)*L].to(dev))) for i in range(min(len(x) // L, 145))])
lin = {n: p for n, p in model.named_modules() if isinstance(p, torch.nn.Linear) and ".layers." in n and not any(x in n for x in a.skip)}
cov = torch.load(a.cov); C_of = lambda n: cov[n.replace("k_proj", "q_proj").replace("v_proj", "q_proj").replace("up_proj", "gate_proj")].to(dev)
R = {"dense": {n: p.weight.data.cpu().clone() for n, p in lin.items()}, "svd": {}, "mpo": {}}; res = {}
def score(name, pick):
    for n, p in lin.items(): p.weight.data.copy_(R[pick(n)][n])
    s = {k: nll(v) for k, v in ids.items()}; res[name] = {k: v.tolist() for k, v in s.items()}
    print(f"{name:14s}", {k: round(math.exp(float(v.mean())), 2) for k, v in s.items()}, flush=True); json.dump(res, open(a.out, "w"))
score("dense", lambda n: "dense")
for n, p in lin.items():
    W = R["dense"][n].to(dev).float(); m, k = W.shape
    R["svd"][n] = wsvd(W, C_of(n), int(rho * m * k / (m + k))).to(torch.bfloat16).cpu(); R["mpo"][n] = torch.load(f"{a.cache}/{a.repo.split('/')[-1]}_{n}_{rho}_{a.iters}.pt").to(torch.bfloat16)
types = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
score("all svd", lambda n: "svd"); score("all mpo", lambda n: "mpo")
score("mpo attn", lambda n: "mpo" if "self_attn" in n else "svd"); score("mpo mlp", lambda n: "mpo" if "mlp" in n else "svd")
for t in types: score("mpo " + t, lambda n: "mpo" if n.endswith(t) else "svd")
score("svd down_proj", lambda n: "svd" if n.endswith("down_proj") else "mpo")
