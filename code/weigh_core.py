"""Weighing: every measurement returns the sum of the labels of a pool plus noise.

z_s = sum_{i in s} y_i + e_s,   y_i = f(x_i) + eta_i,   Var(eta_i) = r,   Var(e_s) = R(|s|) = sigma^2 |s|^(2 alpha)

fit, predict : Gaussian process that learns the relevance of every input from the sums
weigh        : selection of the pools by the remaining covariance
"""

import os, ctypes, subprocess, numpy as np
from scipy.linalg import cho_factor, cho_solve, blas

H = os.path.dirname(os.path.abspath(__file__))
_so = os.path.join(H, "liblml.so")
if not os.path.exists(_so):
    subprocess.check_call(
        ["gcc", "-Ofast", "-march=native", "-shared", "-fPIC", os.path.join(H, "lml.c"), "-o", _so, "-lm"]
    )
_L = ctypes.CDLL(_so)
_p = lambda a: a.ctypes.data_as(ctypes.c_void_p)
_i, _d = ctypes.c_int, ctypes.c_double
_L.forward.argtypes = [
    _i,
    _i,
    _i,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_void_p,
    _d,
    _d,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_void_p,
]
_L.backward.argtypes = [
    _i,
    _i,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_void_p,
]


class Law:
    """noise variance of one measurement of a pool of k examples: sigma^2 k^(2 alpha)"""

    def __init__(self, sig, alpha=0.0):
        self.sig, self.alpha = float(sig), float(alpha)

    def __call__(self, k):
        return self.sig**2 * np.maximum(np.asarray(k, float), 1e-9) ** (2 * self.alpha)


def _csc(S):
    n = S.shape[1]
    J, R = np.nonzero(S.T)
    ptr = np.zeros(n + 1, np.int32)
    np.add.at(ptr, J + 1, 1)
    return np.cumsum(ptr).astype(np.int32), R.astype(np.int32)


def chol(G):
    """Cholesky factor, with a small multiple of the mean diagonal where rounding makes it necessary"""
    for j in (0.0, 1e-6, 1e-5, 1e-4):
        try:
            return cho_factor(G + j * np.diag(G).mean() * np.eye(len(G)) if j else G, lower=True)
        except np.linalg.LinAlgError:
            pass
    raise np.linalg.LinAlgError("matrix is not positive definite")


def lml(lw, la, X, s, ptr, idx, Z, base, size, buf):
    """negative log marginal likelihood without the priors, and its gradient in the log relevances lw and the log scales la"""
    n, d = X.shape
    m, T = Z.shape
    w = np.exp(lw)
    a = np.exp(la)
    A = (X * w).astype(np.float32)
    K1, P = buf
    np.dot(A, A.T, out=K1)
    SKS = np.zeros((m, m))
    _L.forward(n, d, m, _p(A), _p(ptr), _p(idx), a[0], a[1], _p(K1), _p(P), _p(SKS))
    G = SKS + np.diag(base + 0.05 * a[2] * size + 1e-4)
    c = chol(G)
    al = cho_solve(c, Z)
    Gi = cho_solve(c, np.eye(m))
    loss = 0.5 * (Z * al).sum() + T * np.log(np.diag(c[0])).sum()
    M = 0.5 * (T * Gi - al @ al.T)
    MS = M.astype(np.float32) @ s
    rs = np.zeros(n, np.float32)
    t0 = np.zeros(1)
    _L.backward(n, m, _p(MS), _p(ptr), _p(idx), _p(K1), _p(rs), _p(t0))
    VA = K1 @ A
    gw = -(2 * (rs[:, None] * A**2).sum(0) - 2 * (A * VA).sum(0)).astype(float)
    SA = (s @ A).astype(float)
    ML = 0.1 * a[1] * M
    gw += 2 * (SA * (ML @ SA)).sum(0)
    g1 = (ML * np.outer(size, size)).sum() + (SA * (ML @ SA)).sum()
    return loss, gw, np.array([t0[0], g1, 0.05 * a[2] * (np.diag(M) * size).sum()])


AMP = np.array(
    [0.5, 0.5, 1.0]
)  # prior standard deviations of the log scales a0, a1 and a2


def fit(X, S, z, law, steps=40, start=None, lr=0.12, cap=1500, seed=0, centre=None, spread=1.0):
    """relevances w and scales a that maximize the marginal likelihood of the sums and the normal priors, found with Adam"""
    Z = np.asarray(z, float).reshape(len(S), -1)
    use = np.where(S.any(0))[0]
    full = S.sum(1).astype(float)
    if len(use) > cap:
        use = np.sort(np.random.default_rng(seed).permutation(use)[:cap])
    s = np.ascontiguousarray(S[:, use], np.float32)
    keep = s.any(1)
    s, Z, full = s[keep], Z[keep], full[keep]
    scale = full / s.sum(1)
    XU = X[use].astype(np.float32)
    d = X.shape[1]
    ptr, idx = _csc(s)
    Zs = Z / scale[:, None]
    size = s.sum(1).astype(float)
    base = law(full) / scale**2  # a pool that lost members to the cap is rescaled through its target
    buf = (np.zeros((len(use),) * 2, np.float32), np.zeros((len(s), len(use)), np.float32))
    c0 = np.r_[np.full(d, -0.5 * np.log(d)), np.zeros(3)] if centre is None else centre
    sd = np.r_[np.full(d, spread), AMP]
    p = c0.copy() if start is None else np.log(np.r_[start[0], start[1]])
    m1 = np.zeros_like(p)
    m2 = np.zeros_like(p)
    best = (np.inf, p.copy())
    for t in range(1, steps + 1):
        L, gw, ga = lml(p[:d], p[d:], XU, s, ptr, idx, Zs, base, size, buf)
        L += 0.5 * (((p - c0) / sd) ** 2).sum()
        g = np.r_[gw, ga] + (p - c0) / sd**2
        if L < best[0]:
            best = (L, p.copy())
        m1 = 0.9 * m1 + 0.1 * g
        m2 = 0.999 * m2 + 0.001 * g * g
        p = p - lr * (m1 / (1 - 0.9**t)) / (np.sqrt(m2 / (1 - 0.999**t)) + 1e-8)
    return np.exp(best[1][:d]), np.exp(best[1][d:]), best[0]


class Committee:
    """one or several sets of parameters.  With one member, the parameters are the estimates of fit."""

    def __init__(self, X, law, size=4, spread=1.0, steps=30, seed=0):
        d = X.shape[1]
        g = np.random.default_rng(seed)
        self.X, self.law, self.steps, self.spread = X, law, steps, spread
        self.g = g
        self.c = [
            np.r_[
                -0.5 * np.log(d) + (spread * g.normal(size=d) if size > 1 else np.zeros(d)),
                AMP * g.normal(size=3) if size > 1 else np.zeros(3),
            ]
            for _ in range(size)
        ]
        self.th = [(np.exp(c[:d]), np.exp(c[d:])) for c in self.c]
        self.e = [None] * size

    def update(self, S, z):
        z = np.asarray(z, float)
        k = S.sum(1)
        for h in range(len(self.th)):
            e = 0.0
            if len(self.th) > 1:
                old = self.e[h]
                new = self.g.normal(size=(len(z) - (0 if old is None else len(old)),) + z.shape[1:])
                self.e[h] = new if old is None else np.concatenate([old, new])
                e = self.e[h] * np.sqrt(self.law(k) + 0.05 * self.th[h][1][2] * k).reshape(
                    (-1,) + (1,) * (z.ndim - 1)
                )
            self.th[h] = fit(
                self.X, S, z + e, self.law, self.steps, start=self.th[h], centre=self.c[h], spread=self.spread
            )[:2]

    def predict(self, Xt, S, z):
        return np.mean([predict(self.X, Xt, S, z, self.law, th) for th in self.th], 0)


PRECISION = np.float32  # np.float64 for pools of several hundred examples


def kern(A, B, a):
    A, B = A.astype(PRECISION), B.astype(PRECISION)
    I = A @ B.T
    D = (A * A).sum(1)[:, None] + (B * B).sum(1)[None] - 2 * I
    return PRECISION(a[0]) * np.exp(-0.5 * np.maximum(D, 0)) + PRECISION(0.1 * a[1]) * (1 + I)


def predict(X, Xt, S, z, law, th):
    """prediction at new inputs"""
    w, a = th[:2]
    use = np.where(S.any(0))[0]
    s = S[:, use].astype(PRECISION)
    A, At = X[use] * w, Xt * w
    KS = kern(A, A, a) @ s.T
    k = s.sum(1).astype(float)
    G = (s @ KS).astype(float) + np.diag(law(k) + 0.05 * a[2] * k + 1e-4)
    al = cho_solve(chol(G), np.asarray(z, float))
    return kern(At, A, a) @ (s.T @ al.astype(PRECISION))


def features(X, th, D=250, seed=0):
    """feature vectors from the covariance with D randomly selected examples (Nystroem approximation)"""
    T = [th] if isinstance(th, tuple) else th
    ix = np.random.default_rng(seed).permutation(len(X))[: min(D, len(X))]
    KZ = sum(kern(X * w, X[ix] * w, a).astype(float) for w, a in T) / len(T)
    K = KZ[ix]
    e, U = np.linalg.eigh((K + K.T) / 2)
    ok = e > 1e-6 * e[-1]
    return KZ @ (U[:, ok] / np.sqrt(e[ok]))


def geometry(X, th):
    """inputs multiplied by their relevances"""
    T = [th] if isinstance(th, tuple) else th
    return X * np.sqrt(np.mean([w**2 for w, _ in T], 0))


def leftover(th):
    T = [th] if isinstance(th, tuple) else th
    return 0.05 * float(np.mean([a[2] for _, a in T]))


def condition(F, S, law, r):
    """features H of the remaining covariance P = H H' after the measurements S"""
    Q = (
        np.linalg.inv(np.eye(F.shape[1]) + (S @ F).T @ ((S @ F) / (law(S.sum(1)) + r * S.sum(1))[:, None]))
        if len(S)
        else np.eye(F.shape[1])
    )
    Lq = np.linalg.cholesky(Q + 1e-12 * np.eye(len(Q)))
    H = F @ Lq
    e, U = np.linalg.eigh(H.T @ H)
    o = np.argsort(-e)
    return H @ U[:, o]


def near(X, c, sizes):
    q = (X * X).sum(1)
    D = q[c][:, None] + q[None] - 2 * X[c] @ X.T
    o = np.argpartition(D, max(sizes) - 1 if max(sizes) < len(X) else len(X) - 1, 1)[:, : max(sizes)]
    o = np.take_along_axis(o, np.argsort(np.take_along_axis(D, o, 1), 1), 1)
    S = np.zeros((len(c) * len(sizes), len(X)), np.float32)
    r = 0
    for k in sizes:
        for i in range(len(c)):
            S[r, o[i, :k]] = 1
            r += 1
    return S


def weigh(
    X,
    th,
    S,
    m,
    law,
    B,
    rng,
    refine=0,
    F=None,
    centres=400,
    modes=40,
    sizes=(1, 2, 5, 10, 20, 40, 80, 160),
    D=250,
    cost=None,
    info=False,
):
    """selects m pools of at most B examples one after another by the information score or the variance score"""
    T = [th] if isinstance(th, tuple) else th
    n = len(X)
    sz = sorted({k for k in sizes if k <= B} | {B})
    kk = np.arange(1, B + 1)
    price = (lambda k: 1.0) if cost is None else cost
    M = []
    C = []
    for t in T:
        r = 0.05 * t[1][2]
        H = condition(features(X, t, D) if F is None else F, S, law, r)
        g2 = (H * H).sum(0)
        M.append(
            dict(
                r=r,
                H=H,
                g2=g2,
                Q=np.eye(H.shape[1]),
                R=law(kk) + r * kk,
                dk=law(kk + 0.5) - law(kk - 0.5) + r,
                tot=g2.sum(),
            )
        )
        C.append(near(X * t[0], rng.permutation(n)[: max(1, centres // len(T))], sz))
        q = max(0, modes // len(T))
        for v in (H[:, :q]).T:
            for u in (v, -v):
                e = np.zeros((1, n), np.float32)
                e[0, np.argsort(-u)[:B]] = 1
                C.append(e)
    C = np.concatenate(C)
    ks = C.sum(1).astype(int)
    out = []
    for x in M:
        x["A"] = C @ x["H"]
        x["AQ"] = x["A"].copy()

    def gain(V, VQ, x, k):
        if info:
            return np.log1p(np.einsum("ij,ij->i", VQ, V) / x["R"][k - 1])
        return (VQ**2 @ x["g2"]) / (np.einsum("ij,ij->i", VQ, V) + x["R"][k - 1]) / x["tot"]

    for _ in range(m):
        g = sum(gain(x["A"], x["AQ"], x, ks) for x in M) / price(ks)
        j = int(np.argmax(g))
        s = C[j].copy()
        best = g[j]
        for _ in range(
            refine
        ):  # optional refinement of a pool: rank the examples by the gradient of the score and compare all sizes up to B
            k = int(s.sum())
            sl = 0.0
            for x in M:
                v = s @ x["H"]
                q = v @ x["Q"]
                num = (q * q) @ x["g2"]
                den = q @ v + x["R"][k - 1]
                Hq = x["H"] @ q
                sl = sl + (
                    (2 * Hq + x["dk"][k - 1]) / den - x["dk"][k - 1] / x["R"][k - 1]
                    if info
                    else (
                        2 * (x["H"] @ (x["Q"] @ (x["g2"] * q))) / den
                        - num / den**2 * (2 * Hq + x["dk"][k - 1])
                    )
                    / x["tot"]
                )
            o = np.argpartition(-sl, B - 1)[:B] if B < n else np.arange(n)
            o = o[np.argsort(-sl[o])]
            gg = 0.0
            for x in M:
                V = np.cumsum(x["H"][o], 0)
                gg = gg + gain(V, V @ x["Q"], x, kk)
            gg = gg / price(kk)
            k = int(np.argmax(gg))
            if gg[k] <= best * (1 + 1e-6):
                break
            best = gg[k]
            s = np.zeros(n, np.float32)
            s[o[: k + 1]] = 1
        out.append(s)
        k = int(s.sum())
        for x in M:
            v = s @ x["H"]
            q = x["Q"] @ v
            den = v @ q + x["R"][k - 1]
            x["Q"] -= np.outer(q, q) / den
            x["AQ"] -= np.outer(x["A"] @ q, q) / den
    return np.array(out, np.float32)
