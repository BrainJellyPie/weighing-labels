"""Comparison of designs, limits, noise models, variants and imperfect measurements.
python run_all_weighing_experiments.py NAME [NAME ...]   (no name: all)   ->  OUT/<name>/*.json, one file for each dataset and condition"""

import os, sys, json, numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from joblib import Parallel, delayed
from weigh_core import *
from designs import *
from data import *
from limits import *

OUT = os.environ.get("OUT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results"))
NAMES = list(ALL)
MARKS = [10, 20, 40, 60, 90, 120]
B = 40
MAIN = list(SINGLE) + list(POOLED) + list(WEIGHING)
r2 = lambda y, p: float(1 - ((y - p) ** 2).mean() / y.var())


def noise(name, seed, *key):
    return np.random.default_rng([7 + seed, NAMES.index(name), *[int(1000 * k) for k in key]])


def pick(name, seed):
    return np.random.default_rng([100 + seed, NAMES.index(name)])


def read_with(y, law, q):
    return lambda S: S @ y + np.sqrt(law(S.sum(1))) * q.normal(size=len(S))


def done(stage, key):
    return os.path.join(OUT, stage, key.replace("/", "-").replace(" ", "_") + ".json")


def save(f, o):
    os.makedirs(os.path.dirname(f), exist_ok=True)
    json.dump(o, open(f + ".tmp", "w"))
    os.replace(f + ".tmp", f)


def everything(jobs, fn, stage, n=2):
    todo = [j for j in jobs if not os.path.exists(done(stage, "_".join(map(str, j))))]
    print(stage, flush=True)

    def one_(j):
        save(done(stage, "_".join(map(str, j))), fn(*j))

    Parallel(n)(delayed(one_)(j) for j in todo)


# 1. comparison of designs: 36 datasets, 5 random splits, 3 noise levels, 6 numbers of measurements
def bench(name, seed, sig, only=None):
    X, y, Xt, yt = task(name, seed)
    law = Law(sig)
    rows = []
    for k in only or MAIN:
        P, S, z, com = loop(
            k, X, read_with(y, law, noise(name, seed, sig)), MARKS, law, B, pick(name, seed), Xt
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
                w=com.th[0][0].tolist(),
            )
        )
    return rows


# 2. accuracy with all labels and no added noise
def ceiling(name, seed):
    X, y, Xt, yt = task(name, seed)
    law = Law(0.05)
    com = Committee(X, law, 1, SPREAD, FULL)
    S = np.eye(len(X), dtype=np.float32)
    com.update(S, y)
    return dict(
        name=name,
        seed=seed,
        r2=r2(yt, com.predict(Xt, S, y)),
        n=len(X),
        d=X.shape[1],
        w=com.th[0][0].tolist(),
        a=com.th[0][1].tolist(),
    )


# 3. single labels up to 1,500 measurements
def singles(name, seed, sig):
    X, y, Xt, yt = task(name, seed)
    law = Law(sig)
    n = len(X)
    marks = [m for m in (10, 20, 40, 60, 90, 120, 180, 260, 380, 550, 800, 1100, 1500) if m <= n]
    rows = []
    for k in ("random", "maxdet"):
        P, *_ = loop(k, X, read_with(y, law, noise(name, seed, sig)), marks, law, 1, pick(name, seed), Xt)
        rows.append(dict(name=name, seed=seed, sig=sig, method=k, m=marks, r2=[r2(yt, p) for p in P]))
    return rows


# 4. noise that grows with the pool: Var = sigma^2 k^(2 alpha)
def laws(name, seed, sig, alpha):
    X, y, Xt, yt = task(name, seed)
    law = Law(sig, alpha)
    rows = []
    for k in ("maxdet", "lcmd", "random", "k-means bags", "aggregated AL", "weighing"):
        P, S, *_ = loop(
            k,
            X,
            read_with(y, law, noise(name, seed, sig, alpha)),
            [10, 20, 40, 60],
            law,
            B,
            pick(name, seed),
            Xt,
        )
        rows.append(
            dict(
                name=name,
                seed=seed,
                sig=sig,
                alpha=alpha,
                method=k,
                r2=[r2(yt, p) for p in P],
                size=float(S.sum(1).mean()),
                sizes=S.sum(1).astype(int).tolist(),
            )
        )
    return rows


# 5. limits with the covariance learned from all labels
def limit(name, sig):
    X, y, Xt, yt = task(name, 20)
    law = Law(sig)
    n = len(X)
    com = Committee(X, Law(0.05), 1, SPREAD, FULL)
    E = np.eye(n, dtype=np.float32)
    com.update(E, y)
    th = com.th[0]
    r = 0.05 * th[1][2]
    F = features(X, th, D=300)
    kap = np.maximum(np.sort(np.linalg.eigvalsh(F.T @ F))[::-1], 0)
    S0 = np.zeros((0, n), np.float32)
    rng = pick(name, 20)
    out = []
    S1 = weigh(X, th, S0, EARLY, law, B, rng, F=F, info=True, modes=0)
    Sw = np.r_[S1, weigh(X, th, S1, 120 - EARLY, law, B, rng, F=F, modes=0)]
    Ss = weigh(X, th, S0, 120, law, 1, rng, F=F, centres=n, modes=0, sizes=(1,))
    Si = aggregated_al(X, th, S0, 120, law, B, rng, {})
    w = None
    for m in MARKS:
        v, lb, w = single(F, m, law, r, w)
        out.append(
            dict(
                name=name,
                sig=sig,
                m=m,
                r=r,
                prior=kap.sum() / n,
                floor=floor(kap, m) / n,
                pooled=pooled(kap, m, law, r, B) / n,
                single_low=lb / n,
                single_best=v / n,
                weighing=achieved(F, Sw[:m], law, r) / n,
                greedy_single=achieved(F, Ss[:m], law, r) / n,
                aggregated=achieved(F, Si[:m], law, r) / n,
                random=achieved(F, one(rng.permutation(n)[:m], n), law, r) / n,
            )
        )
    return dict(rows=out, kappa=(kap / n)[:200].tolist())


# 6. error against the effective noise variance
def collapse(name, seed):
    X, y, Xt, yt = task(name, seed)
    n = len(X)
    com = Committee(X, Law(0.05), 1, SPREAD, FULL)
    E = np.eye(n, dtype=np.float32)
    com.update(E, y)
    th = com.th[0]
    r = 0.05 * th[1][2]
    rows = []
    m = 60
    rng = pick(name, seed)
    c = neighbour_pools(X, th, E[:0], m, None, 1, rng, {}).argmax(1)
    A = X * th[0]
    for k in (1, 2, 4, 8, 16, 32, 64):
        S = near(A, c, [k])
        for sig in (0.5, 1.0, 2.0, 4.0, 8.0):
            for al in (0.0, 0.5, 1.0):
                if k == 1 and al:
                    continue
                law = Law(sig, al)
                e = np.mean(
                    [
                        (
                            (
                                yt
                                - predict(
                                    X,
                                    Xt,
                                    S,
                                    S @ y + np.sqrt(law(k)) * noise(name, seed, sig, al, k, q).normal(size=m),
                                    law,
                                    th,
                                )
                            )
                            ** 2
                        ).mean()
                        for q in range(3)
                    ]
                )
                rows.append(
                    dict(
                        name=name,
                        seed=seed,
                        k=k,
                        sig=sig,
                        alpha=al,
                        r=r,
                        mse=float(e / yt.var()),
                        eff=float(law(k) / k**2 + r / k),
                    )
                )
    return rows


# 7. variants of weighing
def ablation(name, seed, sig):
    X, y, Xt, yt = task(name, seed)
    law = Law(sig)
    rows = []
    rd = lambda: read_with(y, law, noise(name, seed, sig))
    for k in ("weighing", *ABLATION):
        P, S, *_ = loop(k, X, rd(), MARKS, law, B, pick(name, seed), Xt)
        rows.append(dict(name=name, seed=seed, sig=sig, method=k, r2=[r2(yt, p) for p in P]))
    P, *_ = loop("weighing", X, rd(), MARKS, law, B, pick(name, seed), Xt, blind=True)
    rows.append(dict(name=name, seed=seed, sig=sig, method="fixed geometry", r2=[r2(yt, p) for p in P]))
    P, *_ = loop("weighing", X, rd(), MARKS, law, 1, pick(name, seed), Xt)
    rows.append(
        dict(name=name, seed=seed, sig=sig, method="one example per reading", r2=[r2(yt, p) for p in P])
    )
    P = [loop("weighing", X, rd(), [m], law, B, pick(name, seed), Xt)[0][0] for m in MARKS]
    rows.append(dict(name=name, seed=seed, sig=sig, method="one round", r2=[r2(yt, p) for p in P]))
    return rows


# 8. maximum pool size, assumed noise level and imperfect measurements
STRESS = (
    [("cap", c) for c in (1, 2, 5, 10, 20, 40, 80, 160, 320)]
    + [("sigma off", c) for c in (0.1, 0.3, 1, 3, 10)]
    + [("outliers", c) for c in (0, 0.05, 0.1, 0.2)]
    + [("misplaced", c) for c in (0, 0.05, 0.1, 0.2, 0.4)]
    + [("shared error", c) for c in (0, 0.5, 1, 2)]
)


def stress(name, seed, kind, c):
    X, y, Xt, yt = task(name, seed)
    true = Law(1.0)
    law = Law(c) if kind == "sigma off" else true
    cap = int(c) if kind == "cap" else B
    rows = []
    for k in ("maxdet", "aggregated AL", "k-means bags", "weighing"):
        q = noise(name, seed, 5)
        mix = noise(name, seed, 6)

        def rd(S):
            if (
                kind == "misplaced"
            ):  # a share c of the members of every pool is replaced by random other examples
                S = S.copy()
                for s in S:
                    on = np.where(s)[0]
                    h = on[mix.random(len(on)) < c]
                    s[h] = 0
                    s[mix.choice(np.where(s == 0)[0], len(h), replace=False)] = 1
            e = q.normal(size=len(S))
            if kind == "outliers":
                e = np.where(mix.random(len(S)) < c, 10 * e, e)
            if kind == "shared error":
                e = e + c * q.normal()  # one offset shared by all measurements of a round
            return S @ y + e

        P, *_ = loop(k, X, rd, [10, 20, 40, 60], law, cap, pick(name, seed), Xt)
        rows.append(dict(name=name, seed=seed, kind=kind, level=c, method=k, r2=[r2(yt, p) for p in P]))
    return rows


if __name__ == "__main__":
    S5 = range(20, 25)
    st = sys.argv[1:] or ["limit", "bench", "ceiling", "singles", "laws", "collapse", "ablation", "stress"]
    J = dict(
        bench=(bench, [(n, s, g) for s in S5 for n in NAMES for g in (0.3, 1.0, 3.0)]),
        ceiling=(ceiling, [(n, s) for n in NAMES for s in S5]),
        singles=(singles, [(n, s, g) for s in S5[:3] for n in NAMES for g in (1.0,)]),
        laws=(
            laws,
            [
                (n, 20, g, a)
                for g in (0.1, 0.3, 1.0, 3.0, 10.0)
                for a in (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5)
                for n in NAMES
            ],
        ),
        limit=(limit, [(n, g) for g in (1.0,) for n in NAMES]),
        collapse=(collapse, [(n, s) for s in S5[:2] for n in NAMES]),
        ablation=(ablation, [(n, s, g) for s in S5[:2] for n in NAMES for g in (1.0,)]),
        stress=(stress, [(n, 20, *x) for x in STRESS for n in NAMES[::3]]),
    )
    for k in st:
        everything(J[k][1], J[k][0], k)
