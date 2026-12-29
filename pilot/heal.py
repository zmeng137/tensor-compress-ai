"""Pilot 7. Does healing (short retraining) rescue tensor factors stored at low bit width? Equal bytes, equal tokens.
Attention matrices are replaced by trainable modules; the rest of the model is frozen. Training is knowledge distillation
(KL to the uncompressed model) with fake quantization in the loop (straight-through rounding), so the trained model is
exactly the stored low-bit model.
  --kind mpo   two-core MPO from tn_quant.py's fit cache, cores fake-quantized to --bits (groups of 128, 16-bit scale and zero)
  --kind q     dense weights initialized from GPTQ at --bits, fake-quantized to --bits (quantization-aware training)
Healing data: C4 validation shard 0, documents 2000 onward. Evaluation: WikiText-2 test and C4 documents 0-599, as in
tn_quant.py. Validation loss for learning-rate choice: C4 documents 1000-1199."""
import os, math, json, time, argparse, torch, torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from tnlib import chol
from tn_quant import gptq, qbits

ap = argparse.ArgumentParser()
ap.add_argument("--repo", default="Qwen/Qwen3-1.7B"); ap.add_argument("--cache", required=True); ap.add_argument("--kind", choices=["mpo", "q"], required=True)
ap.add_argument("--rho", type=float, default=0.75); ap.add_argument("--bits", type=int, default=4); ap.add_argument("--fit_iters", type=int, default=200)
ap.add_argument("--lr", type=float, default=1e-5); ap.add_argument("--steps", type=int, default=1000); ap.add_argument("--mb", type=int, default=2)
ap.add_argument("--accum", type=int, default=4); ap.add_argument("--seq", type=int, default=1024); ap.add_argument("--dev", default="cuda:0")
ap.add_argument("--nseg", type=int, default=145); ap.add_argument("--out", required=True); ap.add_argument("--name", required=True)
ap.add_argument("--learnq", action="store_true", help="learned per-group step and zero point (both kinds)")
ap.add_argument("--qlr_mult", type=float, default=10.0, help="learning rate of step/zero parameters relative to --lr")
ap.add_argument("--eval_only_val", action="store_true", help="report validation loss only (learning-rate sweep)")
a = ap.parse_args(); LEARN = a.learnq; dev = a.dev; tag = a.repo.split("/")[-1]; torch.manual_seed(0)

def fq(x, bits, g=128):
    """Fake quantization with a straight-through gradient; min-max asymmetric grid per group of g along rows."""
    m, n = x.shape; pad = (-n) % g; xp = F.pad(x, (0, pad)) if pad else x; X = xp.reshape(m, -1, g)
    mx = 2**bits - 1; lo = X.amin(2, keepdim=True).clamp(max=0); hi = X.amax(2, keepdim=True).clamp(min=0)
    s = ((hi - lo).clamp_min(1e-9) / mx).detach(); z = (-lo / s).round().detach()
    Q = ((X / s + z).round().clamp(0, mx) - z) * s; Q = X + (Q - X).detach()
    return Q.reshape(m, -1)[:, :n]

class LearnedQ(torch.nn.Module):
    """Learned step and zero point per group of g (LSQ+/EfficientQAT style), initialized at min-max. The scale is stored as
    a log so that Adam steps are relative; the zero point is a float in grid units. Bits counted as 16 + 16 per group."""
    def __init__(s, x, bits, g=128):
        super().__init__(); m, n = x.shape; s.bits, s.g, s.n, s.pad = bits, g, n, (-n) % g
        X = (F.pad(x, (0, s.pad)) if s.pad else x).reshape(m, -1, g); mx = 2**bits - 1
        lo = X.amin(2, keepdim=True).clamp(max=0); hi = X.amax(2, keepdim=True).clamp(min=0); st = (hi - lo).clamp_min(1e-9) / mx
        s.ls = torch.nn.Parameter(st.log().detach().clone()); s.z = torch.nn.Parameter((-lo / st).detach().clone())
    def forward(s, x):
        m = x.shape[0]; X = (F.pad(x, (0, s.pad)) if s.pad else x).reshape(m, -1, s.g); st = s.ls.exp(); mx = 2**s.bits - 1
        zq = s.z + (s.z.round() - s.z).detach(); v = (X / st + zq).clamp(0, mx); v = v + (v.round() - v).detach()
        return ((v - zq) * st).reshape(m, -1)[:, :s.n]

class MPOLinear(torch.nn.Module):
    """y = W x with W = from_mpo(U V) (L1 (x) L2)^-1; the Kronecker factor is a fixed bond-dimension-1 MPO."""
    def __init__(s, D, bits):
        super().__init__(); s.U = torch.nn.Parameter(D["U"].float()); s.V = torch.nn.Parameter(D["V"].float()); s.bits = bits
        s.register_buffer("A", torch.linalg.inv(D["L1"].double()).float()); s.register_buffer("B", torch.linalg.inv(D["L2"].double()).float())
        s.ms, s.ns = D["ms"], D["ns"]; s.learn = LEARN
        if LEARN: s.qU, s.qV = LearnedQ(s.U.data, bits), LearnedQ(s.V.data, bits)
    def weight_(s):
        (m1, m2), (n1, n2) = s.ms, s.ns
        U, V = (s.qU(s.U), s.qV(s.V)) if s.learn else (fq(s.U, s.bits), fq(s.V, s.bits))
        T = (U @ V).reshape(m1, n1, m2, n2).permute(0, 2, 1, 3)              # [i1, i2, j1, j2]
        Y = T.reshape(m1 * m2, n1, n2)
        return torch.einsum("mij,ia,jb->mab", Y, s.A, s.B).reshape(m1 * m2, n1 * n2)
    def forward(s, x): return F.linear(x, s.weight_().to(x.dtype))
    def bits_(s): (a_, r), (_, b) = s.U.shape, s.V.shape; n1, n2 = s.ns; return qbits(a_, r, s.bits) + qbits(r, b, s.bits) + 16 * (n1*n1 + n2*n2)

class QLinear(torch.nn.Module):
    def __init__(s, W, bits):
        super().__init__(); s.W = torch.nn.Parameter(W.float()); s.bits = bits; s.learn = LEARN
        if LEARN: s.q = LearnedQ(s.W.data, bits)
    def weight_(s): return s.q(s.W) if s.learn else fq(s.W, s.bits)
    def forward(s, x): return F.linear(x, s.weight_().to(x.dtype))
    def bits_(s): return qbits(*s.W.shape, s.bits)

tok = AutoTokenizer.from_pretrained(a.repo)
teacher = AutoModelForCausalLM.from_pretrained(a.repo, dtype=torch.bfloat16).to(dev).eval().requires_grad_(False)
student = AutoModelForCausalLM.from_pretrained(a.repo, dtype=torch.bfloat16).to(dev).requires_grad_(False)
cov = torch.load(f"{a.cache}/{tag}_attncov.pt", mmap=True); Cname = lambda n: n if n.endswith("o_proj") else n.rsplit(".", 1)[0] + ".q_proj"
names = [n for n, p in student.named_modules() if isinstance(p, torch.nn.Linear) and "self_attn" in n]; nparam = 0; nbits = 0
for n in names:
    parent, child = n.rsplit(".", 1); P = student.get_submodule(parent); W = getattr(P, child).weight.data.float(); nparam += W.numel()
    if a.kind == "mpo":
        D = torch.load(f"{a.cache}/{tag}_{n}_{a.rho}_{a.fit_iters}.pt"); D = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in D.items()}; M = MPOLinear(D, a.bits)
    else:
        M = QLinear(gptq(W, chol(cov[Cname(n)].to(dev))[1], a.bits), a.bits)
    setattr(P, child, M.to(dev)); nbits += M.bits_()
bpp = nbits / nparam; params = [p for p in student.parameters() if p.requires_grad]
print(a.name, "bits/param", round(bpp, 4), "trainable", sum(p.numel() for p in params), flush=True)
student.gradient_checkpointing_enable(); student.enable_input_require_grads(); student.config.use_cache = False

c4url = "https://huggingface.co/datasets/allenai/c4/resolve/main/en/c4-validation.00000-of-00008.json.gz"
if os.environ.get("HF_HUB_OFFLINE"):
    from huggingface_hub import hf_hub_download
    c4url = hf_hub_download("allenai/c4", "en/c4-validation.00000-of-00008.json.gz", repo_type="dataset")
c4 = load_dataset("json", data_files=c4url, split="train")
enc = lambda lo, hi: tok("\n\n".join(c4[i]["text"] for i in range(lo, min(hi, len(c4)))), return_tensors="pt").input_ids[0]
train = enc(2000, len(c4)); val = enc(1000, 1200)
need = a.steps * a.accum * a.mb * a.seq; print("train tokens", len(train), "needed", need, flush=True); assert len(train) >= need
chunks = train[: len(train) // a.seq * a.seq].reshape(-1, a.seq); chunks = chunks[torch.randperm(len(chunks), generator=torch.Generator().manual_seed(0))]

def kd_loss(x):
    with torch.no_grad(): t = teacher(x, use_cache=False).logits.float()
    s = student(x, use_cache=False).logits.float()
    return F.kl_div(F.log_softmax(s, -1).flatten(0, 1), F.log_softmax(t, -1).flatten(0, 1), log_target=True, reduction="batchmean")

@torch.no_grad()
def val_nll(L=1024):
    student.eval(); r = [float(F.cross_entropy(student(val[i*L:(i+1)*L][None].to(dev), use_cache=False).logits[0, :-1].float(), val[i*L+1:(i+1)*L].to(dev))) for i in range(len(val) // L)]
    student.train(); return sum(r) / len(r)

qp = [p for n, p in student.named_parameters() if p.requires_grad and (n.endswith(".ls") or n.endswith(".z"))]; qid = {id(p) for p in qp}
wp = [p for p in params if id(p) not in qid]
opt = torch.optim.AdamW([dict(params=wp, lr=a.lr)] + ([dict(params=qp, lr=a.lr * a.qlr_mult)] if qp else []), weight_decay=0.0, betas=(0.9, 0.95))
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 50) * 0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps)))
log = dict(name=a.name, learnq=a.learnq, kind=a.kind, rho=a.rho, bits=a.bits, lr=a.lr, steps=a.steps, tokens=need, bits_per_param=bpp, val=[(0, val_nll())])
print("step 0 val", round(log["val"][-1][1], 4), flush=True); student.train(); t0 = time.time(); k = 0
for step in range(a.steps):
    tot = 0.0
    for _ in range(a.accum):
        x = chunks[k:k+a.mb].to(dev); k += a.mb; l = kd_loss(x) / a.accum; l.backward(); tot += float(l)
    torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
    if (step + 1) % 50 == 0: print(f"step {step+1} kd {tot:.4f} {time.time()-t0:.0f}s", flush=True)
    if (step + 1) % max(1, a.steps // 4) == 0: log["val"].append((step + 1, val_nll())); print("val", round(log["val"][-1][1], 4), flush=True)
res = json.load(open(a.out)) if os.path.exists(a.out) else {}
if not a.eval_only_val:
    del teacher; torch.cuda.empty_cache(); student.eval()
    for n in names:   # freeze the exact stored low-bit weights into ordinary bf16 linears for evaluation
        parent, child = n.rsplit(".", 1); P = student.get_submodule(parent); M = getattr(P, child)
        with torch.no_grad(): W = M.weight_()
        lin = torch.nn.Linear(W.shape[1], W.shape[0], bias=False, device=dev, dtype=torch.bfloat16); lin.weight.data.copy_(W); setattr(P, child, lin)
    wiki = tok("\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"]), return_tensors="pt").input_ids[0]
    ids = {"wikitext2": wiki, "c4": enc(0, 600)}
    @torch.no_grad()
    def nll(x, L=2048): return [float(F.cross_entropy(student(x[i*L:(i+1)*L][None].to(dev), use_cache=False).logits[0, :-1].float(), x[i*L+1:(i+1)*L].to(dev))) for i in range(min(len(x) // L, a.nseg))]
    for kk, v in ids.items(): log[kk] = nll(v)
    print(a.name, {kk: round(math.exp(sum(log[kk]) / len(log[kk])), 3) for kk in ids}, flush=True)
res[a.name] = log; json.dump(res, open(a.out, "w"))
