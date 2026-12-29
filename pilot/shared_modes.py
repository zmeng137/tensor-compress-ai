"""Pilot 3. Natural tensor modes. Is there shared structure across experts (OLMoE) and layers (Qwen3-8B)?
Compares independent per-matrix SVD with a shared residual-stream basis at equal total parameters,
and measures the spectrum of the expert mode before/after neuron alignment. Gaussian controls throughout."""
import json, torch
from scipy.optimize import linear_sum_assignment
from tnlib import *
torch.manual_seed(0); rhos = [0.1, 0.25, 0.5, 0.75]; out = {}
def compare(Ws):
    """Ws: list of (m x n) with n the shared residual index."""
    E, (m, n) = len(Ws), Ws[0].shape; tot = sum(float((W.double()**2).sum()) for W in Ws)
    ind = sum(svals2(W).cumsum(0) for W in Ws) / tot
    G = sum(W.double().T @ W.double() for W in Ws); sh = torch.linalg.eigvalsh(G).flip(0).clamp_min(0).cumsum(0) / tot
    r = dict(independent=[], shared=[])
    for rho in rhos:
        B = rho * E * m * n
        r["independent"].append(float(ind[min(len(ind), max(1, int(B / (E*(m+n))))) - 1]))
        r["shared"].append(float(sh[min(n, max(1, int(B / (E*m + n)))) - 1]))
    return r
def expert_mode(Ws, align):
    X = [W.double() / W.double().norm() for W in Ws]
    if align:
        ref = X[0] / X[0].norm(dim=1, keepdim=True)
        for i in range(1, len(X)):
            c = (ref @ (X[i] / X[i].norm(dim=1, keepdim=True)).T).cpu().numpy(); _, j = linear_sum_assignment(-c); X[i] = X[i][torch.as_tensor(j, device=X[i].device)]
    F = torch.stack([x.flatten() for x in X]); e = torch.linalg.eigvalsh(F @ F.T).flip(0) / len(X)
    return [float(e[0]), float(e[:len(X)//4].sum())]
W_ = Weights("allenai/OLMoE-1B-7B-0924")
for l in (0, 5, 10, 15):
    for p in ("gate_proj", "up_proj", "down_proj"):
        Ws = [W_.get(f"model.layers.{l}.mlp.experts.{e}.{p}.weight") for e in range(64)]
        if p == "down_proj": Ws = [W.T for W in Ws]
        Gs = [torch.randn_like(W) * W.std() for W in Ws]
        out[f"olmoe.{l}.{p}"] = r = dict(shape=list(Ws[0].shape), real=compare(Ws), gauss=compare(Gs), expert_mode_raw=expert_mode(Ws, 0), expert_mode_aligned=expert_mode(Ws, 1), expert_mode_gauss_aligned=expert_mode(Gs, 1))
        print(f"olmoe.{l}.{p}", json.dumps(r), flush=True)
W_ = Weights("Qwen/Qwen3-8B")
for p, tr in (("self_attn.q_proj",0),("self_attn.k_proj",0),("self_attn.v_proj",0),("self_attn.o_proj",1),("mlp.gate_proj",0),("mlp.up_proj",0),("mlp.down_proj",1)):
    Ws = [W_.get(f"model.layers.{l}.{p}.weight") for l in range(0, 36, 3)]
    if tr: Ws = [W.T for W in Ws]
    out[f"qwen.layers.{p}"] = r = dict(shape=list(Ws[0].shape), n=len(Ws), real=compare(Ws)); print(p, json.dumps(r), flush=True); del Ws
json.dump(dict(rhos=rhos, rows=out), open("results/shared_modes.json", "w"), indent=1)
