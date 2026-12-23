"""Uncertainty left by the pools of weighing with the full noise covariance r S S' + diag(R(|s|)) of pools that share examples.
python limit_full_covariance.py   ->  OUT/limit_full_covariance.json   (after run_all_weighing_experiments.py limit)"""

import os, sys, json, numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_all_weighing_experiments as R
from run_all_weighing_experiments import *


def full(F, S, law, r):
    A = S @ F
    G = A @ A.T + r * (S @ S.T).astype(float) + np.diag(law(S.sum(1)))
    W = A @ (F.T @ F)
    return np.trace(F.T @ F) - np.trace(np.linalg.solve(G, W @ A.T))


def one_set(name, sig=1.0):
    X, y, Xt, yt = task(name, 20)
    law = Law(sig)
    n = len(X)
    com = Committee(X, Law(0.05), 1, SPREAD, FULL)
    E = np.eye(n, dtype=np.float32)
    com.update(E, y)
    th = com.th[0]
    r = 0.05 * th[1][2]
    F = features(X, th, D=300)
    S0 = np.zeros((0, n), np.float32)
    rng = pick(name, 20)
    S1 = weigh(X, th, S0, EARLY, law, B, rng, F=F, info=True, modes=0)
    S = np.r_[S1, weigh(X, th, S1, 120 - EARLY, law, B, rng, F=F, modes=0)].astype(float)
    L = json.load(open(done("limit", f"{name}_{sig}")))["rows"]
    out = []
    for m, l in zip(MARKS, L):
        out.append(
            dict(
                name=name,
                m=m,
                n=n,
                r=r,
                diagonal=achieved(F, S[:m], law, r) / n,
                full=full(F, S[:m], law, r) / n,
                stored=l["weighing"],
                single_low=l["single_low"],
                pooled=l["pooled"],
                prior=l["prior"],
                overlap=float((S[:m].sum(0) > 1).sum() / n),
            )
        )
    return out


if __name__ == "__main__":
    names = sys.argv[1:] or NAMES
    O = [r for n in names for r in one_set(n)]
    if len(sys.argv) == 1:
        os.makedirs(OUT, exist_ok=True)
        json.dump(
            O,
            open(
                os.path.join(OUT, "limit_full_covariance.json"),
                "w",
            ),
        )
    print(O[-1])
