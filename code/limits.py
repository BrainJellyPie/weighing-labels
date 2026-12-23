"""Limits for a given covariance K = F F' over n examples (average remaining variance after m measurements).
The remaining covariance does not depend on the measured values, and every bound also holds for adaptive designs.
floor(m)      m sums of any size without noise determine at most m directions:  V >= sum_{j>m} kappa_j / n
single(m)     limit for m single labels: convex problem over all allocations, with a certified lower bound
pooled(m, B)  limit for m sums of at most B examples: allocation of the information m max_k k/(R(k)+rk) to the m leading directions"""

import numpy as np


def floor(kappa, m):
    return kappa[m:].sum()


def pooled(kappa, m, law, r, B):
    k = np.arange(1, B + 1)
    T = m * (k / (law(k) + r * k)).max()
    inv = 1 / np.maximum(kappa[:m], 1e-12)  # information per measurement = trace of s s'/(R + r k)
    lo, hi = inv.min(), inv.max() + T
    for _ in range(200):
        c = (lo + hi) / 2
        lo, hi = (c, hi) if np.maximum(c - inv, 0).sum() < T else (lo, c)
    return (1 / np.maximum(hi, inv)).sum() + kappa[m:].sum()


def single(F, m, law, r, w=None, iters=400, tol=5e-3):
    """min over w >= 0, sum w = T of tr F (I + F' diag(w) F)^-1 F'.  Returns (value of the best allocation found, certified lower bound, allocation)."""
    n, D = F.shape
    T = m / (float(law(1)) + r)
    G = F.T @ F
    w = np.full(n, T / n) if w is None else 0.98 * w * T / w.sum() + 0.02 * T / n
    best = -np.inf
    val = np.inf
    for it in range(iters):
        Q = np.linalg.inv(np.eye(D) + (F * w[:, None]).T @ F)
        f = np.trace(Q @ G)
        C = F @ Q
        g = np.einsum("ij,ij->i", C @ G, C)  # g_i = -df/dw_i
        val = min(val, f)
        best = max(best, f - (T * g.max() - (w * g).sum()))
        if val - best < tol * val:
            break
        w = w * np.sqrt(g)
        w *= T / w.sum()  # update of Yu (Annals of Statistics, 2010)
    return val, best, w


def achieved(F, S, law, r):
    A = S @ F
    k = S.sum(1)
    Q = np.linalg.inv(np.eye(F.shape[1]) + A.T @ (A / (law(k) + r * k)[:, None]))
    return np.trace(Q @ (F.T @ F))


def exchange(k, sig, alpha, r):
    k = np.asarray(k, float)
    return k**2 * (sig**2 + r) / (sig**2 * k ** (2 * alpha) + r * k)


def critical_alpha(k, sig, r):
    return 1 + np.log(1 + (r / sig**2) * (1 - 1 / k)) / (2 * np.log(k))
