"""Shared helpers: weight loading, matrix SVD and TT-matrix (MPO) truncation at a fixed parameter budget."""
import json, os, glob, math
import torch
from safetensors import safe_open

def snapshot(repo):
    root = os.environ["HF_HOME"] + "/hub/models--" + repo.replace("/", "--") + "/snapshots/*"
    return sorted(glob.glob(root))[-1]

class Weights:
    def __init__(self, repo):
        self.dir = snapshot(repo)
        idx = os.path.join(self.dir, "model.safetensors.index.json")
        self.map = json.load(open(idx))["weight_map"]
    def get(self, name, device="cuda", dtype=torch.float32):
        with safe_open(os.path.join(self.dir, self.map[name]), "pt", device="cpu") as f:
            return f.get_tensor(name).to(device, dtype)

def factor(n, d):
    """Split n into d integer factors as evenly as possible (greedy over prime factors)."""
    p, q, x = [], 2, n
    while x > 1:
        while x % q == 0:
            p.append(q); x //= q
        q += 1
    f = [1] * d
    for q in sorted(p, reverse=True):
        i = f.index(min(f)); f[i] *= q
    return sorted(f)

def shapes(m, n, d):
    """Row/column factorisations; columns reversed so that products m_i*n_i stay balanced."""
    return factor(m, d), factor(n, d)[::-1]

def to_mpo_tensor(W, ms, ns):
    d = len(ms)
    T = W.reshape(*ms, *ns)
    perm = [x for i in range(d) for x in (i, d + i)]
    return T.permute(perm).reshape([ms[i] * ns[i] for i in range(d)])

def from_mpo_tensor(T, ms, ns):
    d = len(ms)
    T = T.reshape([x for i in range(d) for x in (ms[i], ns[i])])
    perm = list(range(0, 2 * d, 2)) + list(range(1, 2 * d, 2))
    return T.permute(perm).reshape(math.prod(ms), math.prod(ns))

def svals2(A):
    """Squared singular values, descending, via the smaller Gram matrix in float64."""
    A = A.double()
    G = A @ A.T if A.shape[0] <= A.shape[1] else A.T @ A
    return torch.linalg.eigvalsh(G).flip(0).clamp_min(0)

def leftbasis(A):
    """Left singular vectors and squared singular values (descending) of A."""
    A = A.double()
    if A.shape[0] <= A.shape[1]:
        e, U = torch.linalg.eigh(A @ A.T)
        return U.flip(1), e.flip(0).clamp_min(0)
    U, s, _ = torch.linalg.svd(A, full_matrices=False)
    return U, s ** 2

def tt_svd(T, eps2_per_cut):
    """TT-SVD with an absolute squared-error allowance per cut. Returns cores (float64)."""
    dims, cores, r = list(T.shape), [], 1
    C = T.double()
    for k in range(len(dims) - 1):
        C = C.reshape(r * dims[k], -1)
        U, e = leftbasis(C)
        tail = e.flip(0).cumsum(0).flip(0)               # tail[j] = sum_{i>=j} e_i
        keep = max(1, int((tail > eps2_per_cut).sum()))
        U = U[:, :keep]
        cores.append(U.reshape(r, dims[k], keep))
        C, r = U.T @ C, keep
    cores.append(C.reshape(r, dims[-1], 1))
    return cores

def tt_full(cores):
    X = cores[0]
    for G in cores[1:]:
        X = torch.tensordot(X, G, dims=1)
    return X.squeeze(0).squeeze(-1)

def tt_params(cores):
    return sum(G.numel() for G in cores)

def tt_budget(T, budget, iters=14):
    """Bisect the per-cut tolerance so the TT uses at most `budget` parameters."""
    nrm = float((T.double() ** 2).sum()); lo, hi = 0.0, 1.0; best = None
    for _ in range(iters):
        mid = (lo + hi) / 2
        c = tt_svd(T, mid * nrm)
        if tt_params(c) <= budget: best, hi = c, mid
        else: lo = mid
    return best if best is not None else tt_svd(T, nrm)

# --- quantiser baseline and activation-weighted truncation ---

def rtn(W, bits, g=128):
    m, n = W.shape; X = W.reshape(-1, g)
    lo, hi = X.amin(1, keepdim=True), X.amax(1, keepdim=True); s = (hi - lo).clamp_min(1e-9) / (2**bits - 1)
    return (((X - lo) / s).round() * s + lo).reshape(m, n)

def trunc(X, k):
    """Best rank-k approximation of X (float64)."""
    U, _ = leftbasis(X); U = U[:, :k]; return U @ (U.T @ X.double())

def chol(C, damp=0.01):
    C = C.double(); C = C + damp * C.diagonal().mean() * torch.eye(len(C), device=C.device, dtype=C.dtype)
    return torch.linalg.cholesky(C), C

def wsvd(W, C, k):
    L, _ = chol(C); X = trunc(W.double() @ L, k)
    return torch.linalg.solve_triangular(L, X, upper=False, left=False)

def kron_metric(C, n1, n2, it=20):
    """Positive Kronecker approximation C ~ C1 (x) C2 by alternating partial traces (matrix-normal flip-flop)."""
    T = C.reshape(n1, n2, n1, n2); C2 = torch.eye(n2, device=C.device, dtype=C.dtype)
    for _ in range(it):
        C1 = torch.einsum("abcd,db->ac", T, torch.linalg.inv(C2)) / n2
        C1 = C1 / C1.diagonal().mean()
        C2 = torch.einsum("abcd,ca->bd", T, torch.linalg.inv(C1)) / n1
    return C1, C2

def wmpo2(W, C, rho, iters, modes=None):
    m, n = W.shape; (m1, m2), (n1, n2) = modes or shapes(m, n, 2); r = int(rho * m * n / (m1*n1 + m2*n2))
    _, C = chol(C); W = W.double()
    C1, C2 = kron_metric(C, n1, n2); L1, L2 = torch.linalg.cholesky(C1), torch.linalg.cholesky(C2)
    # work in the whitened variable Y = X (L1 (x) L2); the metric becomes Ct = K^-1 C K^-T
    K = torch.kron(L1, L2); Y = W @ K
    Ct = torch.linalg.solve_triangular(K, C, upper=False)
    Ct = torch.linalg.solve_triangular(K, Ct.T, upper=False)
    T = to_mpo_tensor(Y, [m1, m2], [n1, n2]); U, _ = leftbasis(T); U = U[:, :r]; V = U.T @ T
    s = V.norm(dim=1).clamp_min(1e-12).sqrt(); U = (U * s).float().clone(memory_format=torch.contiguous_format)
    V = (V / s[:, None]).float().clone(memory_format=torch.contiguous_format)
    Yf, Cf = Y.float(), Ct.float(); scale = float(((Yf @ Cf) * Yf).sum())
    U.requires_grad_(); V.requires_grad_()
    def loss():
        D = from_mpo_tensor(U @ V, [m1, m2], [n1, n2]) - Yf
        return ((D @ Cf) * D).sum() / scale
    l0 = loss().item(); opt = torch.optim.LBFGS([U, V], lr=1, max_iter=iters, history_size=10, line_search_fn="strong_wolfe")
    def closure():
        opt.zero_grad(); l = loss(); l.backward(); return l
    opt.step(closure); l1 = loss().item()
    with torch.no_grad():
        X = from_mpo_tensor((U @ V).double(), [m1, m2], [n1, n2])
        X = torch.linalg.solve_triangular(K, X, upper=False, left=False)
    return X, l0, l1

def werr(W, X, C):
    _, C = chol(C); D = X.double() - W.double(); return float(((D @ C) * D).sum() / ((W.double() @ C) * W.double()).sum())

def gptq(W, C, bits, g=128, damp=0.01):
    """GPTQ (Frantar et al. 2022): error-feedback quantisation under the metric C, groups of g input columns."""
    W = W.float().clone(); m, n = W.shape; Q = torch.zeros_like(W)
    _, H = chol(C, damp); Hi = torch.cholesky_inverse(torch.linalg.cholesky(H)); U = torch.linalg.cholesky(Hi, upper=True).float()
    for b in range(0, n, g):
        e = min(b + g, n); B = W[:, b:e].clone(); E = torch.zeros_like(B)
        lo, hi = B.amin(1), B.amax(1); s = (hi - lo).clamp_min(1e-9) / (2**bits - 1)
        for j in range(e - b):
            q = ((B[:, j] - lo) / s).round().clamp(0, 2**bits - 1) * s + lo
            err = (B[:, j] - q) / U[b+j, b+j]; Q[:, b+j] = q; E[:, j] = err
            B[:, j:] -= err[:, None] * U[b+j, b+j:e][None]
        W[:, e:] -= E @ U[b:e, e:]
    return Q
