"""Two comparison designs in their original form.
aggregated AL, given pools : selection among 700 random pools of B examples that are given in advance (Iwata 2022)
k-means bags, raw inputs   : k-means pools of equal size on the unweighted inputs (Agarwal et al. 2025)
"""

import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_all_weighing_experiments import *
import designs as D_


def given_pools(X, th, S, m, law, B, rng, ctx):
    g = np.random.default_rng([11, len(X), int(abs(X[:50]).sum() * 1e3) % 100003])
    n = len(X)
    C = np.array([np.isin(np.arange(n), g.permutation(n)[:B]).astype(np.float32) for _ in range(700)])
    if len(S):
        C = C[~(C @ S.T >= B - 0.5).any(1)]
    H = condition(features(X, th), S, law, leftover(th))
    A = C @ H
    AQ = A.copy()
    Q = np.eye(H.shape[1])
    N = law(B) + leftover(th) * B
    alive = np.ones(len(C), bool)
    out = []
    for _ in range(m):
        v = np.einsum("ij,ij->i", AQ, A) / N
        v[~alive] = -1
        j = int(np.argmax(v))
        alive[j] = False
        out.append(C[j])
        q = Q @ A[j]
        den = A[j] @ q + N
        Q -= np.outer(q, q) / den
        AQ -= np.outer(A @ q, q) / den
    return np.array(out)


def raw_kmeans(X, th, S, m, law, B, rng, ctx):
    d = X.shape[1]
    return D_.kmeans_bags(
        X,
        (np.ones(d) / np.sqrt(d), np.array(th[1] if isinstance(th, tuple) else th[0][1])),
        S,
        m,
        law,
        B,
        rng,
        ctx,
    )


FORMS = {"aggregated AL, given pools": given_pools, "k-means bags, raw inputs": raw_kmeans}


def forms(name, seed, sig):
    X, y, Xt, yt = task(name, seed)
    law = Law(sig)
    rows = []
    for k, f in FORMS.items():
        P, S, z, com = loop(
            f, X, read_with(y, law, noise(name, seed, sig)), MARKS, law, B, pick(name, seed), Xt
        )
        rows.append(
            dict(
                name=name,
                seed=seed,
                sig=sig,
                method=k,
                r2=[r2(yt, p) for p in P],
                size=float(S.sum(1).mean()),
                touched=int(S.any(0).sum()),
            )
        )
    return rows


if __name__ == "__main__":
    everything(
        [(n, s, g) for s in (20, 21, 22, 23, 24) for n in NAMES for g in (0.3, 1.0, 3.0)],
        forms,
        "bench_original_forms",
    )
