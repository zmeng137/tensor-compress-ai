"""Pilot 6. Tensor factors stored at low bit width against quantizers at equal bytes, attention matrices only, no healing.
Stages, run in order:
  cov      input second moments of q_proj (= k, v) and o_proj on WikiText-2 train (dense model)
  fit      activation-weighted SVD factors and two-core MPO cores at each storage ratio, saved to --cache (bf16)
  gptqval  whole-model sequential GPTQ (act-order, g128) at --bits, WikiText-2 / C4 PPL: checks the quantizer against published numbers
  eval     attention-only variants: RTN and GPTQ at 4/3/2 bits; SVD and MPO with factors in bf16, RTN, or quantize-refit-quantize
Every quantized group of 128 values carries a 16-bit scale and a 16-bit zero, counted in the bit totals for all methods alike."""
import os, json, math, argparse, time, torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from tnlib import Weights, chol, leftbasis, shapes, to_mpo_tensor, from_mpo_tensor, kron_metric, werr

# ---------------- quantizers ----------------
def qparams(X, bits):
    """Asymmetric min-max grid with an integer zero point, per row of X (GPTQ reference convention)."""
    mx = 2**bits - 1; lo = X.amin(1).clamp(max=0); hi = X.amax(1).clamp(min=0)
    s = (hi - lo).clamp_min(1e-9) / mx; z = (-lo / s).round(); return s, z, mx

def qdq(x, s, z, mx): return ((x / s + z).round().clamp(0, mx) - z) * s

def rtn(W, bits, g=128):
    """Round to nearest, groups of g consecutive entries along each row (last group may be short)."""
    W = W.float(); Q = torch.empty_like(W)
    for b in range(0, W.shape[1], g):
        B = W[:, b:b+g]; s, z, mx = qparams(B, bits); Q[:, b:b+g] = qdq(B, s[:, None], z[:, None], mx)
    return Q

def qbits(rows, cols, bits, g=128): return rows * cols * bits + rows * math.ceil(cols / g) * 32

def gptq(W, H, bits, g=128, damp=0.01, act_order=True):
    """GPTQ (Frantar et al. 2022) with act-order: columns processed by descending H diagonal, groups of g consecutive
    processed columns (a per-column group index, as in the reference implementation)."""
    W = W.float().clone(); H = H.double().clone(); m, n = W.shape
    dead = H.diagonal() == 0; H[dead, dead] = 1; W[:, dead] = 0
    perm = torch.argsort(H.diagonal(), descending=True) if act_order else torch.arange(n, device=W.device)
    W = W[:, perm]; H = H[perm][:, perm]
    H += damp * H.diagonal().mean() * torch.eye(n, device=H.device, dtype=H.dtype)
    U = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True).float()
    Q = torch.zeros_like(W)
    for b in range(0, n, g):
        e = min(b + g, n); B = W[:, b:e].clone(); E = torch.zeros_like(B); s, z, mx = qparams(B, bits)
        for j in range(e - b):
            q = qdq(B[:, j], s, z, mx); err = (B[:, j] - q) / U[b+j, b+j]; Q[:, b+j] = q; E[:, j] = err
            B[:, j:] -= err[:, None] * U[b+j, b+j:e][None]
        W[:, e:] -= E @ U[b:e, e:]
    return Q[:, torch.argsort(perm)]

# ---------------- factorizations with stored factors ----------------
def wsvd_factors(W, C, k):
    """Weighted SVD as two factors: W ~ A B with A = top-k left vectors of W L, B = A^T W (L = chol(C))."""
    L, _ = chol(C); A, _ = leftbasis(W.double() @ L); A = A[:, :k]; return A.float(), (A.T @ W.double()).float()

def wmpo2_cores(W, C, rho, iters, modes=None):
    """As tnlib.wmpo2, but return the cores. The MPO is fitted to Y = W K with K = L1 (x) L2, so W ~ from_mpo(U V) K^-1;
    K^-1 is a bond-dimension-1 MPO (two small triangular factors) that is kept in 16 bits and counted."""
    m, n = W.shape; (m1, m2), (n1, n2) = modes or shapes(m, n, 2); r = int(rho * m * n / (m1*n1 + m2*n2))
    _, Cd = chol(C); W = W.double(); C1, C2 = kron_metric(Cd, n1, n2); L1, L2 = torch.linalg.cholesky(C1), torch.linalg.cholesky(C2)
    K = torch.kron(L1, L2); Y = W @ K
    T = to_mpo_tensor(Y, [m1, m2], [n1, n2]); U, _ = leftbasis(T); U = U[:, :r]; V = U.T @ T
    s = V.norm(dim=1).clamp_min(1e-12).sqrt(); U, V = (U * s).float(), (V / s[:, None]).float()
    M = dict(U=U, V=V, L1=L1.float(), L2=L2.float(), ms=[m1, m2], ns=[n1, n2])
    U, V = refit(M, W, C, iters, which="UV")
    M.update(U=U, V=V); return M

def whitened(M, W, C):
    K = torch.kron(M["L1"].double(), M["L2"].double()); Y = (W.double() @ K).float()
    Ct = torch.linalg.solve_triangular(K, C.double(), upper=False); Ct = torch.linalg.solve_triangular(K, Ct.T, upper=False)
    return K, Y, Ct.float()

def refit(M, W, C, iters, which):
    """L-BFGS on the cores named in `which` ("UV", "U" or "V") under the activation metric, the others fixed."""
    _, C = chol(C); K, Y, Ct = whitened(M, W, C); ms, ns = M["ms"], M["ns"]; scale = float(((Y @ Ct) * Y).sum())
    P = {k: M[k].float().clone().contiguous().requires_grad_(k in which) for k in ("U", "V")}
    def loss():
        D = from_mpo_tensor(P["U"] @ P["V"], ms, ns) - Y; return ((D @ Ct) * D).sum() / scale
    opt = torch.optim.LBFGS([P[k] for k in which], lr=1, max_iter=iters, history_size=10, line_search_fn="strong_wolfe")
    def closure():
        opt.zero_grad(); l = loss(); l.backward(); return l
    opt.step(closure); return P["U"].detach(), P["V"].detach()

def mpo_full(M):
    K = torch.kron(M["L1"].double(), M["L2"].double())
    X = from_mpo_tensor((M["U"].double() @ M["V"].double()), M["ms"], M["ns"])
    return torch.linalg.solve_triangular(K, X, upper=False, left=False)

def mpo_bits(M, bits):
    (a, r), (_, b) = M["U"].shape, M["V"].shape; n1, n2 = M["ns"]
    core = 16 * (a * r + r * b) if bits == 16 else qbits(a, r, bits) + qbits(r, b, bits)
    return core + 16 * (n1 * n1 + n2 * n2)

def svd_variant(A, B, W, C, how, bits):
    """Returns the reconstruction and its bits. how: bf16 | rtn (both factors) | seq (GPTQ on B under C, refit A, GPTQ on A
    under B C B^T). The singular values are first split evenly between the factors, which lowers the quantized error."""
    m, k = A.shape; n = B.shape[1]
    if how == "bf16": return A.double() @ B.double(), 16 * k * (m + n)
    s = B.norm(dim=1).clamp_min(1e-12).sqrt(); A, B = A * s, B / s[:, None]
    if how == "rtn": return rtn(A, bits).double() @ rtn(B, bits).double(), qbits(m, k, bits) + qbits(k, n, bits)
    _, Cd = chol(C); Bq = gptq(B, Cd, bits).double(); G = Bq @ Cd @ Bq.T
    Gd = G + 1e-6 * G.diagonal().mean() * torch.eye(k, device=G.device, dtype=G.dtype)
    A2 = torch.linalg.solve(Gd, (W.double() @ Cd @ Bq.T).T).T
    return gptq(A2.float(), G, bits).double() @ Bq, qbits(m, k, bits) + qbits(k, n, bits)

def mpo_variant(M, W, C, how, bits, iters=100):
    """how: bf16 | rtn (both cores) | seq (RTN on the larger core, refit the other, RTN on it). Cores are quantized in the
    whitened variable, where the activation metric is close to the identity."""
    if how == "bf16": return mpo_full(M), mpo_bits(M, 16)
    if how == "rtn": Q = dict(M, U=rtn(M["U"], bits), V=rtn(M["V"], bits)); return mpo_full(Q), mpo_bits(M, bits)
    first, second = ("U", "V") if M["U"].numel() >= M["V"].numel() else ("V", "U")
    Q = dict(M); Q[first] = rtn(M[first], bits); U, V = refit(Q, W, C, iters, which=second); Q.update(U=U, V=V)
    Q[second] = rtn(Q[second], bits); return mpo_full(Q), mpo_bits(M, bits)

# ---------------- driver ----------------
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("stage", choices=["cov", "fit", "gptqval", "eval"])
    ap.add_argument("--repo", required=True); ap.add_argument("--cache", required=True); ap.add_argument("--dev", default="cuda:0")
    ap.add_argument("--rhos", type=float, nargs="+", default=[0.75, 0.5]); ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--bits", type=int, nargs="+", default=[4, 3]); ap.add_argument("--only", nargs="*"); ap.add_argument("--out")
    ap.add_argument("--nseg", type=int, default=145)
    a = ap.parse_args(); dev = a.dev; tag = a.repo.split("/")[-1]; os.makedirs(a.cache, exist_ok=True)
    covf = f"{a.cache}/{tag}_attncov.pt"; T4 = ("q_proj", "k_proj", "v_proj", "o_proj")
    fitf = lambda n, rho: f"{a.cache}/{tag}_{n}_{rho}_{a.iters}.pt"
    Cname = lambda n: n if n.endswith("o_proj") else n.rsplit(".", 1)[0] + ".q_proj"

    if a.stage == "fit":
        W_ = Weights(a.repo); cov = torch.load(covf, mmap=True); L = 1 + max(int(n.split(".")[2]) for n in cov)
        for l in range(L):
            for t in T4:
                n = f"model.layers.{l}.self_attn.{t}"
                if all(os.path.exists(fitf(n, r)) for r in a.rhos): continue
                W = W_.get(n + ".weight", dev); C = cov[Cname(n)].to(dev); m, d = W.shape
                for rho in a.rhos:
                    t0 = time.time(); A, B = wsvd_factors(W, C, int(rho * m * d / (m + d))); M = wmpo2_cores(W, C, rho, a.iters)
                    e = dict(svd=werr(W, A.double() @ B.double(), C), mpo=werr(W, mpo_full(M), C))
                    bf = lambda x: x.to(torch.bfloat16).cpu()
                    torch.save(dict(A=bf(A), B=bf(B), U=bf(M["U"]), V=bf(M["V"]), L1=M["L1"].cpu(), L2=M["L2"].cpu(), ms=M["ms"], ns=M["ns"], werr=e), fitf(n, rho))
                    print(n, rho, {k: round(v, 5) for k, v in e.items()}, f"{time.time()-t0:.0f}s", flush=True)
        raise SystemExit

    tok = AutoTokenizer.from_pretrained(a.repo)
    model = AutoModelForCausalLM.from_pretrained(a.repo, dtype=torch.bfloat16)
    if a.stage != "gptqval": model = model.to(dev)
    model.eval()
    wiki = lambda s: tok("\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=s)["text"]), return_tensors="pt").input_ids[0]
    train = wiki("train"); starts = torch.randint(0, len(train) - 2048, (128,), generator=torch.Generator().manual_seed(0))
    calib = [train[s:s+2048] for s in starts]

    if a.stage == "cov":
        lin = {n: p for n, p in model.named_modules() if isinstance(p, torch.nn.Linear) and n.endswith(("q_proj", "o_proj"))}; acc = {}
        for n, p in lin.items():
            acc[n] = torch.zeros(p.in_features, p.in_features, device=dev)
            def hook(mod, inp, n=n): x = inp[0][0].float(); acc[n].addmm_(x.T, x)
            p.register_forward_pre_hook(hook)
        with torch.no_grad():
            for x in calib: model.model(x[None].to(dev), use_cache=False)
        torch.save({n: (c / (128 * 2048)).cpu() for n, c in acc.items()}, covf); raise SystemExit

    c4url = "https://huggingface.co/datasets/allenai/c4/resolve/main/en/c4-validation.00000-of-00008.json.gz"
    if os.environ.get("HF_HUB_OFFLINE"):
        from huggingface_hub import hf_hub_download
        c4url = hf_hub_download("allenai/c4", "en/c4-validation.00000-of-00008.json.gz", repo_type="dataset")
    c4 = load_dataset("json", data_files=c4url, split="train")
    ids = {"wikitext2": wiki("test"), "c4": tok("\n\n".join(c4[i]["text"] for i in range(600)), return_tensors="pt").input_ids[0]}
    res = json.load(open(a.out)) if a.out and os.path.exists(a.out) else {}
    @torch.no_grad()
    def nll(x, L=2048): return [float(torch.nn.functional.cross_entropy(model(x[i*L:(i+1)*L][None].to(dev), use_cache=False).logits[0, :-1].float(), x[i*L+1:(i+1)*L].to(dev))) for i in range(min(len(x) // L, a.nseg))]
    def score(name, **meta):
        res[name] = dict(meta, **{k: nll(v) for k, v in ids.items()})
        print(name, {k: round(math.exp(sum(res[name][k]) / len(res[name][k])), 3) for k in ids}, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in meta.items()}, flush=True)
        if a.out: json.dump(res, open(a.out, "w"))

    if a.stage == "gptqval":
        # Sequential GPTQ over all decoder linears: inputs to layer l come from the already-quantized layers < l.
        layers = model.model.layers; model.model.embed_tokens.to(dev); model.model.rotary_emb.to(dev); cap = {}
        class Stop(Exception): pass
        def grab(mod, args, kw): cap["kw"] = kw; cap.setdefault("x", []).append(args[0] if args else kw["hidden_states"]); raise Stop
        layers[0].to(dev); h = layers[0].register_forward_pre_hook(grab, with_kwargs=True)
        with torch.no_grad():
            for x in calib:
                try: model.model(x[None].to(dev), use_cache=False)
                except Stop: pass
        h.remove(); X = cap["x"]; kw = {k: v for k, v in cap["kw"].items() if k != "hidden_states"}
        assert len(a.bits) == 1, "one bit width per run (layers are quantized in place)"
        bits = a.bits[0]; t0 = time.time()
        for l, layer in enumerate(layers):
            layer.to(dev); lin = {n: p for n, p in layer.named_modules() if isinstance(p, torch.nn.Linear)}; H = {}; hs = []
            for n, p in lin.items():
                H[n] = torch.zeros(p.in_features, p.in_features, device=dev, dtype=torch.float32)
                def hook(mod, inp, n=n): x = inp[0].reshape(-1, inp[0].shape[-1]).float(); H[n].addmm_(x.T, x)
                hs.append(p.register_forward_pre_hook(hook))
            with torch.no_grad():
                for x in X: layer(x, **kw)
            for hk in hs: hk.remove()
            for n, p in lin.items(): p.weight.data.copy_(gptq(p.weight.data, H[n] / (128 * 2048), bits).to(torch.bfloat16))
            del H
            with torch.no_grad():
                X = [(lambda o: o[0] if isinstance(o, tuple) else o)(layer(x, **kw)) for x in X]
            layer.cpu(); print("layer", l, f"{time.time()-t0:.0f}s", flush=True)
        del X; model.to(dev); score(f"gptq{bits}_all", bits_per_param=bits + 32 / 128); raise SystemExit

    # ---- eval: attention-only variants ----
    lin = {n: p for n, p in model.named_modules() if isinstance(p, torch.nn.Linear) and "self_attn" in n}
    orig = {n: p.weight.data.cpu().clone() for n, p in lin.items()}; nparam = sum(w.numel() for w in orig.values())
    cov = torch.load(covf, mmap=True)
    want = lambda name: (not a.only or any(name.startswith(o) for o in a.only)) and name not in res
    def apply(name, fn):
        """fn(n, W, C) -> (reconstruction, bits). Installs reconstructions in every attention matrix and scores the model."""
        if not want(name): return
        t0 = time.time(); tot = 0; ws = []
        for n, p in lin.items():
            W = orig[n].to(dev).float(); C = cov[Cname(n)].to(dev); X, b = fn(n, W, C); tot += b
            ws.append(werr(W, X, C)); p.weight.data.copy_(X.to(torch.bfloat16))
        score(name, bits_per_param=tot / nparam, mean_werr=sum(ws) / len(ws), secs=time.time() - t0)
        for n, p in lin.items(): p.weight.data.copy_(orig[n])
    if want("dense"): score("dense", bits_per_param=16.0)
    for bits in (4, 3, 2):
        apply(f"rtn{bits}", lambda n, W, C: (rtn(W, bits), qbits(*W.shape, bits)))
        apply(f"gptq{bits}", lambda n, W, C: (gptq(W, chol(C)[1], bits), qbits(*W.shape, bits)))
    for rho in a.rhos:
        F = lambda n: torch.load(fitf(n, rho))
        def svdf(how, bits):
            def f(n, W, C): D = F(n); return svd_variant(D["A"].to(dev).float(), D["B"].to(dev).float(), W, C, how, bits)
            return f
        def mpof(how, bits):
            def f(n, W, C):
                D = F(n); M = dict(U=D["U"].to(dev).float(), V=D["V"].to(dev).float(), L1=D["L1"].to(dev), L2=D["L2"].to(dev), ms=D["ms"], ns=D["ns"])
                return mpo_variant(M, W, C, how, bits)
            return f
        for meth, mk in (("svd", svdf), ("mpo", mpof)):
            apply(f"{meth}{rho}_bf16", mk("bf16", 16))
            for bits in a.bits:
                for how in ("rtn", "seq"): apply(f"{meth}{rho}_{how}{bits}", mk(how, bits))
