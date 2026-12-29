#!/usr/bin/env python3
"""Cost model for y = W x with W (M x N) stored as a TT-matrix / MPO, versus dense GEMM and rank-k SVD.

Conventions
  M = m1*...*md (output), N = n1*...*nd (input), cores G_i[r_{i-1}, m_i, n_i, r_i], r_0 = r_d = 1.
  X has B columns (B = tokens processed together by the layer).
  1 FLOP = one multiply or one add, so an (a x b)@(b x c) GEMM costs 2abc. Dense = 2MNB.
  Interior ranks are capped at the exact (lossless) TT rank.

Sections (python3 tt_cost_model.py [verify|tables|roofline|recon|model|checks|bench|all])
  verify    closed forms vs instrumented numpy contractions vs numpy.einsum_path('optimal')
  tables    params / FLOPs / intermediates / break-even ranks
  roofline  idealised GPU time (max of compute and DRAM time per GEMM); a MODEL, not a measurement
  recon     decompress-to-dense-then-GEMM versus direct contraction
  model     weight bytes vs KV-cache bytes per decode step for real model configs
  checks    arithmetic on numbers quoted from papers (each input is cited in the notes)
  bench     CPU wall-clock (numpy/BLAS, float32); the only MEASUREMENT in this file
Only numpy is needed. No GPU is used.
"""
import itertools, sys, time
from math import prod
import numpy as np

# ---------------------------------------------------------------- shapes
FACT = {  # balanced factorisations; asymmetric ones are explored separately in tables()
    4096:  {2: (64, 64),   3: (16, 16, 16), 4: (8, 8, 8, 8)},
    11008: {2: (128, 86),  3: (32, 43, 8),  4: (8, 16, 43, 2)},   # 11008 = 2^8 * 43
    14336: {2: (128, 112), 3: (32, 28, 16), 4: (16, 14, 8, 8)},   # 14336 = 2^11 * 7
}
SHAPES = [(4096, 4096), (11008, 4096), (14336, 4096)]  # (M, N): up-projections; down-proj is the transpose
RANKS = [16, 32, 64, 128, 256, 512]


def capped_ranks(ms, ns, r):
    d = len(ms)
    out = [1]
    for i in range(1, d):
        left = prod(ms[:i]) * prod(ns[:i])
        right = prod(ms[i:]) * prod(ns[i:])
        out.append(min(r, left, right))
    return out + [1]


def tt_params(ms, ns, rk):
    return sum(rk[i] * ms[i] * ns[i] * rk[i + 1] for i in range(len(ms)))


def sweep(ms, ns, rk, B):
    """Closed form, left-to-right sweep. Returns (flops, [sizes of the d-1 intermediates])."""
    d, fl, inter = len(ms), 0, []
    for i in range(d):
        mult = prod(ms[:i]) * prod(ns[i + 1:]) * B       # how often each entry of core i is used
        fl += 2 * mult * rk[i] * ms[i] * ns[i] * rk[i + 1]
        if i < d - 1:
            inter.append(prod(ms[:i + 1]) * rk[i + 1] * prod(ns[i + 1:]) * B)
    return fl, inter


def sweep_r2l(ms, ns, rk, B):
    return sweep(ms[::-1], ns[::-1], rk[::-1], B)


# ---------------------------------------------------------------- exact optimal contraction tree (subset DP)
def network(ms, ns, rk, B):
    d = len(ms)
    size = {'B': B}
    size.update({f'm{i}': ms[i] for i in range(d)})
    size.update({f'n{i}': ns[i] for i in range(d)})
    size.update({f'r{i}': rk[i] for i in range(d + 1)})
    ten = [frozenset(['B'] + [f'n{i}' for i in range(d)])]
    ten += [frozenset([f'r{i}', f'm{i}', f'n{i}', f'r{i+1}']) for i in range(d)]
    out = frozenset(['B'] + [f'm{i}' for i in range(d)])
    return ten, out, size


def optimal(ms, ns, rk, B, step_cost=None):
    """Best contraction tree. Default objective: FLOPs, ties broken by intermediate size.
    step_cost(flops, a, b, o, is_final) -> float replaces FLOPs as objective; a, b = (n_elements, kind)."""
    ten, out, size = network(ms, ns, rk, B)
    n = len(ten)
    full = (1 << n) - 1
    vol = lambda s: prod(size[i] for i in s)
    idx = {}
    for S in range(1, full + 1):
        inside = frozenset().union(*[ten[i] for i in range(n) if S >> i & 1])
        outside = out.union(*[ten[i] for i in range(n) if not S >> i & 1])
        idx[S] = inside & outside if S != full else out
    kind = lambda S: ('x' if S == 1 else 'w') if S & (S - 1) == 0 else 'i'
    best = {1 << i: (0.0, 0, 0, 0, ()) for i in range(n)}  # cost, flops, sum_inter, max_inter, tree
    for S in sorted(range(1, full + 1), key=lambda s: bin(s).count('1')):
        if S in best:
            continue
        cand = None
        A = (S - 1) & S
        while A:
            Bm = S ^ A
            if A < Bm:
                fl = 2 * vol(idx[A] | idx[Bm])
                o = vol(idx[S])
                inter = 0 if S == full else o
                c = fl if step_cost is None else step_cost(fl, (vol(idx[A]), kind(A)), (vol(idx[Bm]), kind(Bm)), o, S == full)
                a, b = best[A], best[Bm]
                t = (a[0] + b[0] + c, a[1] + b[1] + fl, a[2] + b[2] + inter, max(a[3], b[3], inter), (a[4] or A, b[4] or Bm))
                if cand is None or (t[0], t[2]) < (cand[0], cand[2]):
                    cand = t
            A = (A - 1) & S
        best[S] = cand
    return best[full]


def recon_flops(ms, ns, rk):
    """Cheapest way to contract the cores alone into dense W (interval DP)."""
    d = len(ms)
    sz = lambda i, j: rk[i] * prod(ms[i:j]) * prod(ns[i:j]) * rk[j]
    C = {(i, i + 1): 0 for i in range(d)}
    for L in range(2, d + 1):
        for i in range(d - L + 1):
            j = i + L
            C[i, j] = min(C[i, k] + C[k, j] + 2 * sz(i, k) * prod(ms[k:j]) * prod(ns[k:j]) * rk[j] for k in range(i + 1, j))
    return C[0, d]


# ---------------------------------------------------------------- numerical verification
def rand_cores(ms, ns, rk, rng, dtype=np.float64):
    return [rng.standard_normal((rk[i], ms[i], ns[i], rk[i + 1])).astype(dtype) for i in range(len(ms))]


def to_dense(cores):
    ms = [c.shape[1] for c in cores]; ns = [c.shape[2] for c in cores]
    W = cores[0][0]                                             # m1 n1 r1
    for c in cores[1:]:
        W = np.einsum('abr,rmns->ambns', W, c)
        W = W.reshape(W.shape[0] * W.shape[1], W.shape[2] * W.shape[3], W.shape[4])
    assert W.shape == (prod(ms), prod(ns), 1)
    return W[..., 0]


def apply_l2r(cores, X, count=None):
    """X[N, B] row-major. ZERO explicit permutations of the activations: step i is a strided-batched GEMM with
    batch count m1..m_{i-1}, a shared left matrix (m_i r_i) x (r_{i-1} n_i), and right-hand side width n_{>i} B."""
    d, B = len(cores), X.shape[1]
    ns = [c.shape[2] for c in cores]
    T, mdone = X, 1
    for i, c in enumerate(cores):
        r0, m, n, r1 = c.shape
        L = c.transpose(1, 3, 0, 2).reshape(m * r1, r0 * n)     # core layout, fixed offline
        width = prod(ns[i + 1:]) * B
        T = np.matmul(L, T.reshape(mdone, r0 * n, width))
        if count is not None:
            count['flops'] += 2 * mdone * (m * r1) * (r0 * n) * width
            if i < d - 1:
                count['inter'].append(T.size)
        mdone *= m
    return T.reshape(mdone, B)


def verify():
    rng = np.random.default_rng(0)
    print('== verify: closed form vs instrumented contraction vs numpy.einsum_path ==')
    cases = [((4, 6), (5, 3), 7, 1), ((4, 6), (5, 3), 7, 9), ((3, 4, 5), (4, 2, 6), 5, 1), ((3, 4, 5), (4, 2, 6), 5, 16),
             ((2, 3, 4, 2), (3, 2, 2, 5), 4, 3), ((2, 3, 4, 2), (3, 2, 2, 5), 6, 50)]
    for ms, ns, r, B in cases:
        rk = capped_ranks(ms, ns, r)
        cores = rand_cores(ms, ns, rk, rng)
        W = to_dense(cores)
        X = rng.standard_normal((prod(ns), B))
        cnt = {'flops': 0, 'inter': []}
        Y = apply_l2r(cores, X, cnt)
        err = np.linalg.norm(Y - W @ X) / np.linalg.norm(Y)
        fl, inter = sweep(ms, ns, rk, B)
        assert err < 1e-12 and fl == cnt['flops'] and inter == cnt['inter']
        assert sum(c.size for c in cores) == tt_params(ms, ns, rk)
        # optimal tree vs numpy's exhaustive path search
        d = len(ms); L = 'abcdefghijklmnopqrstuvwxyz'
        n_, m_, r_ = L[:d], L[d:2 * d], L[2 * d:3 * d + 1]
        expr = ','.join([n_ + 'z'] + [r_[i] + m_[i] + n_[i] + r_[i + 1] for i in range(d)]) + '->' + m_ + 'z'
        path, _ = np.einsum_path(expr, X.reshape(*ns, B), *cores, optimize=('optimal', 1e18))
        ours = optimal(ms, ns, rk, B)[1]
        assert ours <= fl
        ref = path_flops(expr, [X.reshape(*ns, B)] + cores, path[1:])
        assert ref >= ours, (ref, ours)
        print(f'  m={ms} n={ns} r={rk} B={B}: rel.err={err:.1e} sweep={fl} (counted {cnt["flops"]}) optimal(DP)={ours} einsum_path={ref}')
    # rank-k SVD is the d=2 TT with m=(1,M), n=(N,1)
    M, N, k, B = 24, 30, 5, 7
    fl, inter = sweep((1, M), (N, 1), [1, k, 1], B)
    assert fl == 2 * k * (M + N) * B and inter == [k * B] and tt_params((1, M), (N, 1), [1, k, 1]) == k * (M + N)
    # d=2 with m=(g, M/g), n=(N/g, g): sweep FLOPs / dense == g / c, c = parameter compression
    for M, N, g, r in ((4096, 4096, 64, 512), (4096, 4096, 8, 512), (14336, 4096, 16, 300)):
        ms, ns, rk = (g, M // g), (N // g, g), [1, r, 1]
        assert abs(sweep(ms, ns, rk, 1)[0] / (2 * M * N) - g / (M * N / tt_params(ms, ns, rk))) < 1e-12
    print('  d=2 identity FLOPs/dense = g/c: ok')
    # sum of r Kronecker products == d=2 TT of rank r
    r = 3; A = rng.standard_normal((r, 4, 5)); C = rng.standard_normal((r, 6, 3))
    W1 = sum(np.kron(A[i], C[i]) for i in range(r))
    W2 = to_dense([A.transpose(1, 2, 0)[None], C[..., None]])
    assert np.allclose(W1, W2)
    print('  SVD == TT(d=2, m=(1,M), n=(N,1)): ok;  sum of r Kronecker products == TT(d=2, rank r): ok')


def path_flops(expr, ops, path):
    lhs, out = expr.split('->'); terms = [frozenset(t) for t in lhs.split(',')]
    size = {c: s for t, o in zip(lhs.split(','), ops) for c, s in zip(t, o.shape)}
    tot = 0
    for p in path:
        picked = [terms[i] for i in sorted(p)]
        terms = [t for i, t in enumerate(terms) if i not in p]
        allidx = frozenset().union(*picked)
        # numpy may contract >2 tensors at the end if that is not worse; expand cost pairwise upper bound
        keep = frozenset(out).union(*terms) if terms else frozenset(out)
        tot += (2 if len(picked) > 1 else 0) * prod(size[c] for c in allidx) * max(1, len(picked) - 1)
        terms.append(allidx & keep)
    return tot


# ---------------------------------------------------------------- tables
def fmt(x):
    for u in ('', 'K', 'M', 'G', 'T'):
        if abs(x) < 1000:
            return f'{x:.3g}{u}'
        x /= 1000
    return f'{x:.3g}P'


def tables():
    print('\n== tables: per-vector cost, relative to dense ==')
    print('comp = dense params / TT params. F_l2r, F_r2l = sweep FLOPs / dense FLOPs (independent of B).')
    print('F_opt(B) = best contraction tree / dense. k_eq = SVD rank with the same params; F_svd = its FLOPs / dense.')
    print('inter/x = elements in the d-1 intermediates of the cheaper sweep, divided by N (per vector).')
    for M, N in SHAPES:
        D = M * N
        print(f'\nW = {M} x {N} (M x N), dense params {fmt(D)}, dense FLOPs/vector {fmt(2*D)}')
        print(f'{"d":>2} {"r":>4} {"params":>8} {"comp":>7} {"F_l2r":>7} {"F_r2l":>7} {"F_opt(1)":>8} {"F_opt(32)":>9} {"F_opt(2048)":>11} {"k_eq":>6} {"F_svd":>7} {"TT/SVD":>7} {"inter/x":>8}')
        for d in (2, 3, 4):
            ms, ns = FACT[M][d], FACT[N][d]
            for r in RANKS:
                rk = capped_ranks(ms, ns, r)
                p = tt_params(ms, ns, rk)
                (a, ia), (b, ib) = sweep(ms, ns, rk, 1), sweep_r2l(ms, ns, rk, 1)
                it = sum(ia) if a <= b else sum(ib)
                k = p / (M + N)
                opt = [optimal(ms, ns, rk, B)[1] / (2 * D * B) for B in (1, 32, 2048)]
                print(f'{d:>2} {r:>4} {fmt(p):>8} {D/p:>7.2f} {a/2/D:>7.3f} {b/2/D:>7.3f} {opt[0]:>8.3f} {opt[1]:>9.3f} {opt[2]:>11.3f} {k:>6.0f} {p/D:>7.3f} {min(a,b)/2/p:>7.1f} {it/N:>8.1f}')
    print('\n-- break-even rank: largest r with sweep FLOPs <= dense, and the parameter compression there --')
    for M, N in SHAPES:
        for d in (2, 3, 4):
            ms, ns = FACT[M][d], FACT[N][d]
            r = 1
            while min(sweep(ms, ns, capped_ranks(ms, ns, r + 1), 1)[0], sweep_r2l(ms, ns, capped_ranks(ms, ns, r + 1), 1)[0]) <= 2 * M * N:
                r += 1
            rk = capped_ranks(ms, ns, r)
            print(f'  {M}x{N} d={d} m={ms} n={ns}: r*={r}, params compression at r* = {M*N/tt_params(ms, ns, rk):.0f}x')
    print('\n-- FLOPs / dense at a fixed parameter compression (rank solved per row; cheaper sweep; optimal tree at B=1) --')
    for M, N in SHAPES:
        for comp in (2, 4, 10):
            row = []
            for d in (2, 3, 4):
                ms, ns = FACT[M][d], FACT[N][d]
                r = 1
                while tt_params(ms, ns, capped_ranks(ms, ns, r + 1)) <= M * N / comp and r < 20000:
                    r += 1
                rk = capped_ranks(ms, ns, r)
                f = min(sweep(ms, ns, rk, 1)[0], sweep_r2l(ms, ns, rk, 1)[0]) / (2 * M * N)
                row.append(f'd={d}: r={r}, sweep {f:.1f}x, opt(B=1) {optimal(ms, ns, rk, 1)[1]/(2*M*N):.1f}x')
            print(f'  {M}x{N} {comp:>2}x compression  SVD {1/comp:.2f}x | ' + ' | '.join(row))
    print('\n-- d=2 granularity: m=(g, M/g), n=(N/g, g). Params r(M+N) for every g; FLOPs = g * SVD FLOPs --')
    for g in (1, 2, 4, 8, 16, 32, 64):
        ms, ns = (g, 4096 // g), (4096 // g, g)
        rk = [1, 256, 1]
        a, ia = sweep(ms, ns, rk, 1)
        print(f'  4096x4096 r=256 g={g:>2}: params {fmt(tt_params(ms, ns, rk))}, FLOPs/dense {a/2/4096**2:.3f}, intermediate {ia[0]} elements/vector')


# ---------------------------------------------------------------- idealised roofline
# name: (BF16 dense FLOP/s, DRAM bytes/s, L2 bytes). Vendor peak values; sources are in the notes.
HW = {'A100-80GB SXM': (312e12, 2.039e12, 40e6), 'H100 SXM': (989.4e12, 3.35e12, 50e6)}


def step_time(hw, wb, ab, t_launch, cache_frac=0.5, fused=False):
    P, BW, L2 = HW[hw]
    def f(fl, a, b, o, final):
        by = 0
        for (sz, k) in (a, b):
            if k == 'w':
                by += sz * wb                                    # weights always come from DRAM
            elif k == 'x' or (sz * ab > cache_frac * L2 and not fused):
                by += sz * ab                                    # input vector, or an intermediate that spilled
        by += o * ab if final or (o * ab > cache_frac * L2 and not fused) else 0
        return max(fl / P, by / BW) + t_launch
    return f


def roofline():
    print('\n== roofline: idealised per-layer time in microseconds (MODEL: peak FLOP/s, peak DRAM bandwidth, no RoPE/attention) ==')
    print('Weights read from DRAM each time; intermediates are free if <= half of L2, otherwise written and re-read.')
    print('TT tree is chosen to minimise this time. dense4 = dense with 4-bit weights. launch = fixed cost per GEMM.')
    M, N = 4096, 4096
    for hw in HW:
        P, BW, L2 = HW[hw]
        print(f'\n{hw}: machine balance {P/BW:.0f} FLOP/byte; dense BF16 becomes compute bound at B ~ {P/BW:.0f}')
        for t_launch in (0.0, 3e-6):
            print(f' launch = {t_launch*1e6:.0f} us     (ratio = dense BF16 time / this time; >1 is a speedup)')
            print(f'  {"config":<26}{"comp":>6} ' + ''.join(f'{"B="+str(B):>10}' for B in (1, 8, 32, 128, 512, 2048)))
            dense = {B: max(2 * M * N * B / P, (2 * M * N + 2 * (M + N) * B) / BW) + t_launch for B in (1, 8, 32, 128, 512, 2048)}
            print(f'  {"dense BF16 [us]":<26}{1:>6} ' + ''.join(f'{dense[B]*1e6:>10.2f}' for B in dense))
            print(f'  {"dense 4-bit":<26}{4:>6} ' + ''.join(f'{dense[B]/(max(2*M*N*B/P, (M*N/2+2*(M+N)*B)/BW)+t_launch):>10.2f}' for B in dense))
            for comp in (2, 4, 10):
                k = M * N / comp / (M + N)
                row = [dense[B] / (max(2 * k * N * B / P, (2 * k * N + 2 * N * B) / BW) + max(2 * k * M * B / P, (2 * k * M + 2 * M * B) / BW) + 2 * t_launch) for B in dense]
                print(f'  {"SVD k=%d" % k:<26}{comp:>6} ' + ''.join(f'{x:>10.2f}' for x in row))
            for d, comp in itertools.product((2, 3), (2, 4, 10)):
                ms, ns = FACT[M][d], FACT[N][d]
                r = 1
                while tt_params(ms, ns, capped_ranks(ms, ns, r + 1)) <= M * N / comp:
                    r += 1
                rk = capped_ranks(ms, ns, r)
                row = [dense[B] / optimal(ms, ns, rk, B, step_time(hw, 2, 2, t_launch))[0] for B in dense]
                print(f'  {"TT d=%d r=%d" % (d, r):<26}{comp:>6} ' + ''.join(f'{x:>10.2f}' for x in row))
                if d == 2:
                    row = [dense[B] / optimal(ms, ns, rk, B, step_time(hw, 2, 2, t_launch, fused=True))[0] for B in dense]
                    print(f'  {"  same, ideal fused kernel":<26}{comp:>6} ' + ''.join(f'{x:>10.2f}' for x in row))
            for g, comp in ((8, 2), (8, 4), (8, 10)):
                ms, ns, rk = (g, M // g), (N // g, g), [1, M * N // comp // (M + N), 1]
                row = [dense[B] / optimal(ms, ns, rk, B, step_time(hw, 2, 2, t_launch, fused=True))[0] for B in dense]
                print(f'  {"TT d=2 g=8 r=%d fused" % rk[1]:<26}{comp:>6} ' + ''.join(f'{x:>10.2f}' for x in row))
        print('  Ideal fused d=2 TT stops beating dense at about B = balance*c/g: ' + ', '.join(f'c={c} g={g}: {P/BW*c/g:.0f}' for c in (2, 4, 10) for g in (64, 8)))


# ---------------------------------------------------------------- decompress then GEMM
def recon():
    print('\n== recon: contract cores to dense W, then dense GEMM. FLOPs / dense = 1 + F_rec/(2MNB) ==')
    M = N = 4096
    print(f'{"d":>2} {"comp":>5} {"r":>5} {"F_rec/2MN":>10} {"direct sweep/dense":>19} {"B where recon beats sweep":>26} {"recon path at B=2048":>21}')
    for d, comp in itertools.product((2, 3, 4), (2, 4, 10)):
        ms, ns = FACT[M][d], FACT[N][d]
        r = 1
        while tt_params(ms, ns, capped_ranks(ms, ns, r + 1)) <= M * N / comp:
            r += 1
        rk = capped_ranks(ms, ns, r)
        rec = recon_flops(ms, ns, rk) / (2 * M * N)
        s = min(sweep(ms, ns, rk, 1)[0], sweep_r2l(ms, ns, rk, 1)[0]) / (2 * M * N)
        be = rec / (s - 1) if s > 1 else float('inf')
        print(f'{d:>2} {comp:>5} {r:>5} {rec:>10.0f} {s:>19.1f} {be:>26.0f} {1 + rec/2048:>21.2f}')
    print('  For d=2 the reconstruction costs exactly 2rMN FLOPs, so the ratio is 1 + r/B.')


# ---------------------------------------------------------------- whole-model memory and traffic
# params, active params per token, kv bytes per token (all layers, BF16). Values derived from the config files cited in the notes.
def kv_std(layers, kv_heads, head_dim, bytes_=2):
    return layers * 2 * kv_heads * head_dim * bytes_


MODELS = {
    'Llama-3.1-8B':  (8.03e9, 8.03e9, kv_std(32, 8, 128)),
    'Qwen3-32B':     (32.8e9, 32.8e9, kv_std(64, 8, 128)),
    'Llama-3.1-70B': (70.6e9, 70.6e9, kv_std(80, 8, 128)),
    'DeepSeek-V3':   (671e9, 37e9, 61 * (512 + 64) * 2),   # MLA: kv_lora_rank 512 + qk_rope_head_dim 64
}


def model():
    print('\n== model: weights vs KV cache (KV in BF16) ==')
    print('B*(ctx) = concurrent sequences at which KV bytes equal weight bytes. For a dense model every decode step reads all')
    print('weights once and every KV cache once, so B* is also where KV read traffic equals weight read traffic.')
    print(f'{"model":<15}{"KV KB/token":>12}{"weights FP16 GB":>16}{"weights 4bit GB":>16}' + ''.join(f'{"B* "+p+"@"+str(c//1024)+"K":>14}' for p in ('fp16', '4bit') for c in (8192, 32768, 131072)))
    for name, (p, act, kv) in MODELS.items():
        print(f'{name:<15}{kv/1024:>12.0f}{2*p/1e9:>16.0f}{p/2/1e9:>16.0f}' + ''.join(f'{w*p/(kv*c):>14.1f}' for w in (2, 0.5) for c in (8192, 32768, 131072)))
    print('\n  Amdahl bound on decode-step DRAM traffic when weights shrink by c (dense models, weights + KV reads only):')
    for name in ('Llama-3.1-8B', 'Llama-3.1-70B'):
        p, _, kv = MODELS[name]
        for wb, lab in ((2, 'fp16'), (0.5, '4bit')):
            for B, ctx in ((1, 8192), (32, 8192), (128, 8192)):
                w, k = wb * p, kv * ctx * B
                print(f'   {name} {lab} B={B:>3} ctx={ctx}: weights {w/(w+k):5.1%} of traffic; 2x -> {(w+k)/(w/2+k):.2f}x, 4x -> {(w+k)/(w/4+k):.2f}x, inf -> {(w+k)/k:.2f}x')
    print('\n  Physical check of a reported baseline: 32.8e9 params * 2 B * 40 tok/s = %.2f TB/s of weight reads (A100 80GB peak 2.04 TB/s)' % (32.8e9 * 2 * 40 / 1e12))
    print('  KV for 50 requests at 8K context, Qwen3-32B: %.0f GB' % (MODELS['Qwen3-32B'][2] * 8192 * 50 / 1e9))


# ---------------------------------------------------------------- arithmetic on published numbers
def checks():
    print('\n== checks: arithmetic on numbers quoted from papers ==')
    t_c, t_f, tok = 23.56, 28.79, 1 - 0.1811          # arXiv 2507.08836: minutes (1000-token config), relative tokens generated
    g_c, g_f = 3.97e-2, 8.01e-2                       # GPU kWh
    print(f'  CompactifAI/SopraSteria: time ratio {t_c/t_f:.3f}, token ratio {tok:.3f} -> time per token ratio {t_c/t_f/tok:.3f}; '
          f'GPU energy per token ratio {g_c/g_f/tok:.3f}; mean GPU power {g_f*60/t_f*1e3:.0f} W dense, {g_c*60/t_c*1e3:.0f} W compressed')
    print(f'  Minima baseline: {32.8e9*2*40/1e12:.2f} TB/s of weight reads needed; ceiling on A100 80GB = {2.039e12/(32.8e9*2):.0f} tok/s at batch 1')
    print(f'  FlashSVD v1.5: {30.8e3/1174:.0f} us per launch before, {12.1e3/54:.0f} us after')
    for dev, d, s in (('A100', (3507.69, 1730.49, 6101.17), (3852.98, 3031.04, 11251.25)), ('L40S', (3793.12, 4179.39, 11919.05), (4111.04, 3883.31, 11251.31))):
        print(f'  LowRankArena {dev} SVD-LLM v1 keep 0.8, dense/SVD end-to-end time: ' + ', '.join(f'{n} {a/b:.2f}x' for n, a, b in zip(('prefill-heavy', 'balanced', 'decode-heavy'), d, s)))
    for n, m, t, b in (('L2', (47, 7.1), (144, 20.2), (129, 17.8)), ('L4', (77, 11.6), (243, 33.5), (222, 30.6))):
        print(f'  On-FPGA paper Table V, RTX 3090 {n}: TT/dense time {t[0]/m[0]:.2f}x energy {t[1]/m[1]:.2f}x; BTT/dense time {b[0]/m[0]:.2f}x energy {b[1]/m[1]:.2f}x')
    print('  Xeon 6 CompactifAI: per-user output rate 2.00 -> 3.86 tok/s; disk 130 -> 65 GiB, so speedup %.2fx at 2.00x fewer bytes' % (3.86 / 2.00))
    # FPGA LLM accelerator (arXiv 2501.19135): interleaved MPO, r = 16
    for lab, ms, ns in (('LinearO 4096x4096', (16, 8, 8, 4), (4, 8, 8, 16)), ('MLP 4096->11008', (4, 4, 16, 43), (16, 8, 8, 4))):
        rk = capped_ranks(ms, ns, 16); D = prod(ms) * prod(ns)
        a, b = sweep(ms, ns, rk, 1)[0], sweep_r2l(ms, ns, rk, 1)[0]
        print(f'  2501.19135 {lab}: compression {D/tt_params(ms, ns, rk):.2f}x, sweep FLOPs/dense {a/2/D:.2f} (l2r) {b/2/D:.2f} (r2l)')
    # CoMERA: all input modes first, then all output modes -> a rank-r_d matrix whose two factors are tensor trains
    N1, N2, r = 768, 3072, 30
    print(f'  CoMERA feed-forward 768x3072, TT rank 30, non-interleaved: matrix rank <= 30, large-batch FLOPs/dense = {r*(N1+N2)/(N1*N2):.3f}')


# ---------------------------------------------------------------- CPU measurement
def bench():
    print('\n== bench: MEASURED CPU wall-clock, numpy matmul, float32, 4096 x 4096 ==')
    try:
        cfg = np.show_config(mode='dicts')['Build Dependencies']['blas']
        print('  BLAS:', cfg.get('name'), cfg.get('version'))
    except Exception:
        pass
    M = N = 4096
    rng = np.random.default_rng(1)
    W = rng.standard_normal((M, N), dtype=np.float32)
    Bs = (1, 8, 64, 512)

    def timeit(f):
        f(); best = 1e9
        for _ in range(7):
            t = time.perf_counter(); f(); best = min(best, time.perf_counter() - t)
        return best * 1e3
    X = {B: rng.standard_normal((N, B), dtype=np.float32) for B in Bs}
    base = {B: timeit(lambda: W @ X[B]) for B in Bs}
    print(f'  {"config":<22}{"comp":>6}{"FLOPs/dense":>12}' + ''.join(f'{"B="+str(B)+" ms (x)":>20}' for B in Bs))
    print(f'  {"dense":<22}{1:>6}{1:>12}' + ''.join(f'{base[B]:>20.3f}' for B in Bs))
    for comp in (4, 16):
        k = M * N // comp // (M + N)
        U, V = rng.standard_normal((M, k), dtype=np.float32), rng.standard_normal((k, N), dtype=np.float32)
        t = {B: timeit(lambda: U @ (V @ X[B])) for B in Bs}
        print(f'  {"SVD k=%d" % k:<22}{comp:>6}{1/comp:>12.3f}' + ''.join(f'{t[B]:>12.3f} ({base[B]/t[B]:4.2f})' for B in Bs))
        for d in (2, 3):
            ms, ns = FACT[M][d], FACT[N][d]
            r = 1
            while tt_params(ms, ns, capped_ranks(ms, ns, r + 1)) <= M * N / comp:
                r += 1
            rk = capped_ranks(ms, ns, r)
            cores = rand_cores(ms, ns, rk, rng, np.float32)
            L = [c.transpose(1, 3, 0, 2).reshape(c.shape[1] * c.shape[3], c.shape[0] * c.shape[2]).copy() for c in cores]

            def run(Xb):
                T, md, B = Xb, 1, Xb.shape[1]
                for i in range(d):
                    T = np.matmul(L[i], T.reshape(md, L[i].shape[1], prod(ns[i + 1:]) * B)); md *= ms[i]
                return T
            t = {B: timeit(lambda: run(X[B])) for B in Bs}
            print(f'  {"TT d=%d r=%d sweep" % (d, r):<22}{comp:>6}{sweep(ms, ns, rk, 1)[0]/2/M/N:>12.2f}' + ''.join(f'{t[B]:>12.3f} ({base[B]/t[B]:4.2f})' for B in Bs))
            if d == 2:
                a, b = cores[0][0].reshape(-1, r).copy(), cores[1][..., 0].reshape(r, -1).copy()

                def dec(Xb):                                     # contract cores to dense, permute to matrix order, then GEMM
                    W2 = (a @ b).reshape(ms[0], ns[0], ms[1], ns[1]).transpose(0, 2, 1, 3).reshape(M, N)
                    return W2 @ Xb
                t = {B: timeit(lambda: dec(X[B])) for B in Bs}
                print(f'  {"  decompress + GEMM":<22}{comp:>6}{"1+r/B":>12}' + ''.join(f'{t[B]:>12.3f} ({base[B]/t[B]:4.2f})' for B in Bs))
        g = 4
        ms, ns, rk = (g, M // g), (N // g, g), [1, k, 1]
        L = [c.transpose(1, 3, 0, 2).reshape(c.shape[1] * c.shape[3], c.shape[0] * c.shape[2]).copy() for c in rand_cores(ms, ns, rk, rng, np.float32)]
        t = {B: timeit(lambda: np.matmul(L[1], np.matmul(L[0], X[B].reshape(1, N // g, g * B)).reshape(g, k * g, B))) for B in Bs}
        print(f'  {"TT d=2 g=4 r=%d sweep" % k:<22}{comp:>6}{g/comp:>12.2f}' + ''.join(f'{t[B]:>12.3f} ({base[B]/t[B]:4.2f})' for B in Bs))


if __name__ == '__main__':
    what = sys.argv[1] if len(sys.argv) > 1 else 'all'
    for name, f in (('verify', verify), ('tables', tables), ('roofline', roofline), ('recon', recon), ('model', model), ('checks', checks), ('bench', bench)):
        if what in (name, 'all'):
            f()
