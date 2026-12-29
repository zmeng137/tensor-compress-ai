"""Self-checks for tnlib: exact round trip, exact TT recovery, budget respected, SVD/MPO parameter formula."""
import torch
from tnlib import *
torch.manual_seed(1)
W = torch.randn(48, 64)
for d in (2, 3):
    ms, ns = shapes(48, 64, d); T = to_mpo_tensor(W, ms, ns)
    assert torch.equal(from_mpo_tensor(T, ms, ns), W)
    c = tt_svd(T, 1e-20); assert torch.allclose(tt_full(c), T.double(), atol=1e-6)
# Kronecker product must be rank 1 across the MPO cut
A, B = torch.randn(6, 8), torch.randn(8, 8)
T = to_mpo_tensor(torch.kron(A, B), [6, 8], [8, 8]); e = svals2(T); assert e[1] / e[0] < 1e-10
# planted TT with bond 3 is recovered within budget
gs = [torch.randn(1, 12, 3), torch.randn(3, 16, 3), torch.randn(3, 16, 1)]
X = tt_full([g.double() for g in gs]); c = tt_budget(X, sum(g.numel() for g in gs))
assert tt_params(c) <= sum(g.numel() for g in gs) and ((tt_full(c)-X)**2).sum()/(X**2).sum() < 1e-3, ((tt_full(c)-X)**2).sum()/(X**2).sum()
# activation-weighted truncation on an ill-conditioned synthetic metric
m = n = 64; W = torch.randn(m, n)
Z = torch.randn(4*n, n) @ torch.diag(torch.logspace(1, -1, n)) @ torch.linalg.qr(torch.randn(n, n))[0]; C = Z.T @ Z / len(Z)
ms, ns = shapes(m, n, 2); rho = 0.5; r = int(rho*m*n/(m+n)); T = to_mpo_tensor(W, ms, ns)
E_svd, E_wsvd, E_mpo = werr(W, trunc(W, r), C), werr(W, wsvd(W, C, r), C), werr(W, from_mpo_tensor(trunc(T, r), ms, ns), C)
X, l0, l1 = wmpo2(W, C, rho, 200); E_w = werr(W, X, C)
print(f"weighted err: svd {E_svd:.4f} wsvd {E_wsvd:.4f} mpo2 {E_mpo:.4f} wmpo2 init {l0:.4f} final {l1:.4f} recomputed {E_w:.4f}")
assert E_wsvd < E_svd and l1 <= l0 and abs(l1 - E_w) < 1e-3 and E_w < E_mpo
e = svals2(to_mpo_tensor(X.float(), ms, ns)); assert int((e > 1e-9*e[0]).sum()) <= r      # result really is a bond-r MPO
A, B = torch.randn(20, 8), torch.randn(20, 8); K = torch.kron((A.T@A).double(), (B.T@B).double()); C1, C2 = kron_metric(K, 8, 8)
assert (torch.kron(C1, C2) - K).norm() / K.norm() < 1e-6                                   # exact Kronecker metric recovered
W = torch.randn(64, 256); Z = torch.randn(1024, 256) @ torch.diag(torch.logspace(1, -1, 256)) @ torch.linalg.qr(torch.randn(256, 256))[0]; C = Z.T @ Z / len(Z)
q, r_ = werr(W, gptq(W, C, 3), C), werr(W, rtn(W, 3), C); print(f"weighted err at 3 bits: gptq {q:.4f} rtn {r_:.4f}"); assert q < r_
print("ok")
