"""learners (other models), map (California, longitude and latitude as inputs), modes (uncertainty left in the patterns of the function after 60 measurements)"""

import os, sys, json, time, numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_all_weighing_experiments as R
from weigh_core import *
from designs import *
from data import *
from learners import LEARNERS

OUT = R.OUT
NAMES = R.NAMES


def learners(name, seed):
    X, y, Xt, yt = task(name, seed)
    law = Law(1.0)
    rows = []
    for k in ("random", "maxdet", "lcmd", "k-means bags", "aggregated AL", "weighing"):
        P, S, z, com = loop(
            k,
            X,
            R.read_with(y, law, R.noise(name, seed, 1.0)),
            [10, 20, 40, 60],
            law,
            40,
            R.pick(name, seed),
            Xt,
        )
        v = law(S.sum(1)) + leftover(com.th) * S.sum(1)
        rows.append(dict(name=name, seed=seed, design=k, learner="Gaussian process", r2=R.r2(yt, P[-1])))
        for l, f in LEARNERS.items():
            rows.append(dict(name=name, seed=seed, design=k, learner=l, r2=R.r2(yt, f(X, S, z, v)(Xt))))
    return rows


def california():
    X, y = pmlb("537_houses")
    la = [i for i in range(X.shape[1]) if 32 < X[:, i].min() < 42.5 and X[:, i].max() < 43][0]
    lo = [i for i in range(X.shape[1]) if X[:, i].max() < -110][0]
    return np.c_[X[:, lo], X[:, la]], np.log(y)


def map_(seed, keep):
    L, t = california()
    p = np.random.default_rng([seed, 31]).permutation(len(t))
    t = (t - t.mean()) / t.std()
    Z = (L - L.mean(0)) / L.std(0)
    n = 1500
    a, b = p[:n], p[n:]
    law = Law(1.0)
    marks = [10, 20, 40, 60, 90, 120]
    rows = []
    pic = dict(L=L, t=t, train=a, test=b)
    for k in ("random", "maxdet", "lcmd", "k-means bags", "aggregated AL", "weighing"):
        q = np.random.default_rng([seed, 32])
        P, S, z, com = loop(
            k,
            Z[a],
            lambda S: S @ t[a] + q.normal(size=len(S)),
            marks,
            law,
            40,
            np.random.default_rng([seed, 33]),
            Z[b],
        )
        rows.append(dict(seed=seed, method=k, m=marks, r2=[R.r2(t[b], x) for x in P]))
        if keep:
            pic["P " + k] = np.array(P, np.float32)
            pic["S " + k] = S.astype(np.uint8)
            pic["z " + k] = z
    if keep:
        np.savez_compressed(os.path.join(OUT, "map", "picture.npz"), **pic)
    return rows


def modes(name):
    """share of the variance that is left in every pattern (eigenvector of the covariance matrix) after 60 measurements"""
    X, y, Xt, yt = task(name, 20)
    n = len(X)
    com = Committee(X, Law(0.05), 1, SPREAD, FULL)
    E = np.eye(n, dtype=np.float32)
    com.update(E, y)
    th = com.th[0]
    r = 0.05 * th[1][2]
    F = features(X, th, D=500)
    k, V = np.linalg.eigh(F.T @ F)
    o = np.argsort(-k)[:120]
    U = F @ V[:, o] / np.sqrt(k[o])
    law = Law(1.0)
    rng = R.pick(name, 21)
    S0 = np.zeros((0, n), np.float32)
    out = dict(name=name)
    D = {
        "weighing": (lambda a: np.r_[a, weigh(X, th, a, 60 - EARLY, law, 40, rng, F=F, modes=0)])(
            weigh(X, th, S0, EARLY, law, 40, rng, F=F, info=True, modes=0)
        ),
        "maxdet": bmdal("maxdet")(X, th, S0, 60, law, 1, rng, {}),
        "random": one(rng.permutation(n)[:60], n),
        "random pools": random_pools(X, th, S0, 60, law, 40, rng, {}),
    }
    for m, S in D.items():
        H = condition(F, S, law, r)
        out[m] = (((U.T @ H) ** 2).sum(1) / k[o]).tolist()
    return out


if __name__ == "__main__":
    st = sys.argv[1:] or ["map", "modes", "learners"]
    if "map" in st:
        os.makedirs(os.path.join(OUT, "map"), exist_ok=True)
        R.everything([(s, s == 20) for s in range(20, 25)], map_, "map")
    if "modes" in st:
        R.everything([(n,) for n in NAMES], modes, "modes")
    if "learners" in st:
        R.everything([(n, s) for s in (20, 21) for n in NAMES[::2]], learners, "learners")
