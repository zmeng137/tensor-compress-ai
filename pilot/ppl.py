"""Pilot 2. End-to-end perplexity (WikiText-2 test, seqlen 2048) with every decoder linear layer replaced,
no fine-tuning, at equal storage. Methods: rtn, gptq (4+32/128 bits per weight etc.), svd, wsvd (activation-weighted, optimal), mpo2,
mpo3, wmpo2 (activation-weighted MPO: Kronecker-factored metric init, then L-BFGS on the full metric),
hybrid (per matrix, the better of wsvd and wmpo2 on calibration error)."""
import sys, json, os, math, time, argparse, torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from tnlib import *
ap = argparse.ArgumentParser()
ap.add_argument("--repo", default="Qwen/Qwen3-1.7B"); ap.add_argument("--jobs", nargs="+", required=True)
ap.add_argument("--cov", default=None); ap.add_argument("--out", required=True); ap.add_argument("--dev", default="cuda:0"); ap.add_argument("--cdev", default="cuda:1", help="device for factorisations")
ap.add_argument("--iters", type=int, default=200); ap.add_argument("--cache", default=None, help="directory for reusing fitted MPO reconstructions")
ap.add_argument("--skip", nargs="*", default=[], help="substrings of module names left uncompressed, e.g. layers.2.mlp")
a = ap.parse_args(); dev = a.dev; torch.manual_seed(0)

tok = AutoTokenizer.from_pretrained(a.repo)
model = AutoModelForCausalLM.from_pretrained(a.repo, dtype=torch.bfloat16).to(dev).eval()
test = tok("\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"]), return_tensors="pt").input_ids[0]
@torch.no_grad()
def ppl(L=2048):
    N = len(test) // L; nll = 0.
    for i in range(N):
        x = test[i*L:(i+1)*L][None].to(dev); lg = model(x, use_cache=False).logits[0, :-1].float()
        nll += float(torch.nn.functional.cross_entropy(lg, x[0, 1:], reduction="sum"))
    return math.exp(nll / (N * (L - 1)))
lin = {n: p for n, p in model.named_modules() if isinstance(p, torch.nn.Linear) and ".layers." in n and not any(x in n for x in a.skip)}
orig = {n: p.weight.data.to("cpu", copy=True) for n, p in lin.items()}
npar = sum(w.numel() for w in orig.values())

if a.cov and not os.path.exists(a.cov):
    # input second moments on WikiText-2 train; q/k/v share an input, gate/up share an input
    train = tok("\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")["text"]), return_tensors="pt").input_ids[0]
    g = torch.Generator().manual_seed(0); st = torch.randint(0, len(train) - 2048, (128,), generator=g); cov = {}
    keys = [n for n, p in model.named_modules() if isinstance(p, torch.nn.Linear) and n.endswith(("q_proj", "o_proj", "gate_proj", "down_proj"))]
    nl = 1 + max(int(n.split(".layers.")[1].split(".")[0]) for n in keys)
    for part in range(0, nl, 9):
        acc, hs = {}, []
        for n in keys:
            if part <= int(n.split(".layers.")[1].split(".")[0]) < part + 9:
                acc[n] = torch.zeros(dict(model.named_modules())[n].in_features, dict(model.named_modules())[n].in_features, device="cuda:1")
                def hook(mod, inp, n=n):
                    x = inp[0].reshape(-1, inp[0].shape[-1]).to("cuda:1").float(); acc[n].addmm_(x.T, x)
                hs.append(dict(model.named_modules())[n].register_forward_pre_hook(hook))
        with torch.no_grad():
            for s in st: model(train[s:s+2048][None].to(dev), use_cache=False)
        for h in hs: h.remove()
        cov.update({n: c.div_(128*2048).cpu() for n, c in acc.items()}); print("cov", part, flush=True)
    torch.save(cov, a.cov)
cov = torch.load(a.cov) if a.cov else None
def C_of(n):
    n = n.replace("k_proj", "q_proj").replace("v_proj", "q_proj").replace("up_proj", "gate_proj"); return cov[n].to(a.cdev)

res = json.load(open(a.out)) if os.path.exists(a.out) else {}
if "dense" not in res: res["dense"] = dict(ppl=ppl()); print("dense", res["dense"], flush=True)
for job in a.jobs:
    if job in res: continue
    meth, v = job.split(":"); t = time.time(); info = {}; stored = 0
    for n, mod in lin.items():
        W = orig[n].to(a.cdev).float(); m, k = W.shape
        if meth == "rtn": X = rtn(W, int(v)); stored += W.numel() * (int(v) + 32/128) / 16
        elif meth == "gptq": X = gptq(W, C_of(n), int(v)); stored += W.numel() * (int(v) + 32/128) / 16
        else:
            rho = float(v); r = max(1, int(rho * m * k / (m + k)))
            if meth == "svd": X = trunc(W, r); stored += r * (m + k)
            elif meth == "wsvd": X = wsvd(W, C_of(n), r); stored += r * (m + k)
            elif meth == "mpo2":
                ms, ns = shapes(m, k, 2); T = to_mpo_tensor(W, ms, ns); r2 = int(rho * m * k / sum(T.shape))
                X = from_mpo_tensor(trunc(T, r2), ms, ns); stored += r2 * sum(T.shape)
            elif meth == "mpo3":
                ms, ns = shapes(m, k, 3); c = tt_budget(to_mpo_tensor(W, ms, ns), rho * m * k, 8); X = from_mpo_tensor(tt_full(c), ms, ns); stored += tt_params(c)
            elif meth in ("wmpo2", "hybrid"):   # hybrid: per matrix, keep whichever of wsvd / wmpo2 has lower calibration error
                f = f"{a.cache}/{a.repo.split('/')[-1]}_{n}_{rho}_{a.iters}.pt" if a.cache else None
                if f and os.path.exists(f): X = torch.load(f).to(a.cdev).double()
                else:
                    X, l0, l1 = wmpo2(W, C_of(n), rho, a.iters); info.setdefault("lbfgs", []).append((l0, l1))
                    if f: torch.save(X.float().cpu(), f)
                if meth == "hybrid":
                    Y = wsvd(W, C_of(n), r); pick = werr(W, X, C_of(n)) < werr(W, Y, C_of(n)); X = X if pick else Y; info.setdefault("mpo_chosen", {})[n] = pick
                stored += rho * m * k
        if cov is not None: info.setdefault("werr", {})[n] = werr(W, X, C_of(n))
        info.setdefault("ferr", {})[n] = float(((X.double() - W.double())**2).sum() / (W.double()**2).sum())
        mod.weight.data.copy_(X.to(torch.bfloat16))
    p = ppl(); mean = lambda q: sum(q.values()) / len(q)
    res[job] = dict(ppl=p, bytes_frac_vs_bf16=stored / npar, ferr=mean(info["ferr"]), werr=mean(info["werr"]) if "werr" in info else None, secs=time.time() - t, detail=info)
    print(job, {k: v for k, v in res[job].items() if k != "detail"}, flush=True)
    json.dump(res, open(a.out, "w"))
