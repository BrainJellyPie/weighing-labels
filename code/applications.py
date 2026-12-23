"""Applications: light on one detector and wages under privacy protection, and the data of the blood cells.
python applications.py [light] [people]   ->  OUT/*.json"""

import os, sys, json, numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from weigh_core import *
from designs import *
from data import ROOT, _get
import designs as D_


# ---------- light ----------
def nebula(q=64):
    """Horsehead nebula, red photographic plate (Astropy tutorial file), reduced to q x q pixels by the median over square blocks"""
    f = _get(
        "https://raw.githubusercontent.com/astropy/astropy-data/gh-pages/tutorials/FITS-images/HorseHead.fits",
        "HorseHead.fits",
    )
    b = open(f, "rb").read()
    i = 0
    while True:
        blk = b[i : i + 2880].decode("latin1")
        i += 2880
        if any(blk[j : j + 80].startswith("END ") for j in range(0, 2880, 80)):
            break
    a = np.frombuffer(b, ">i2", count=891 * 893, offset=i).reshape(893, 891).astype(float)
    c = 891 // q
    a = a[(893 - c * q) // 2 :][: c * q, (891 - c * q) // 2 :][:, : c * q]
    im = np.median(a.reshape(q, c, q, c).transpose(0, 2, 1, 3).reshape(q, q, -1), 2)
    g = np.stack(np.meshgrid(np.arange(q), np.arange(q), indexing="ij"), -1).reshape(-1, 2).astype(float)
    y = im.ravel()
    y = (y - y.mean()) / y.std()
    return (g - g.mean(0)) / g.std(0), y


# ---------- cells ----------
PROT = [
    "CD3",
    "CD4",
    "CD8a",
    "CD14",
    "CD15",
    "CD16",
    "CD56",
    "CD19",
    "CD25",
    "CD45RA",
    "CD45RO",
    "PD-1",
    "TIGIT",
    "CD127",
]


def cells(genes=60):
    """Blood cells with 14 surface proteins (scVI-data).  Inputs: surface proteins.  Labels: molecule counts of the 60 transcripts with the largest ratio of variance to mean among those detected in at least a quarter of the cells."""
    f = os.path.join(ROOT, f"pbmc_{genes}.npz")
    if not os.path.exists(f):
        import h5py

        h = h5py.File(
            _get(
                "https://raw.githubusercontent.com/YosefLab/scVI-data/master/pbmc_10k_protein_v3.h5ad",
                "pbmc_10k_protein_v3.h5ad",
            ),
            "r",
        )
        P = h["obsm/protein_expression"][:].astype(float)
        C = h["X"][:]
        v = h["var"][:]
        nm = np.array([x[0].decode() if isinstance(x[0], bytes) else x[0] for x in v])
        L = np.log1p(P)
        L = L - L.mean(1, keepdims=True)
        mu, va = C.mean(0), C.var(0)
        ok = np.where((mu >= 0.5) & ((C > 0).mean(0) >= 0.25))[0]
        g = ok[np.argsort(-(va / mu)[ok])[:genes]]
        np.savez_compressed(f, X=L, Y=C[:, g], genes=nm[g])
    d = np.load(f, allow_pickle=True)
    X = d["X"]
    return (X - X.mean(0)) / X.std(0), d["Y"].astype(float), list(d["genes"])


# ---------- people ----------
LO, HI = np.log(50.0), np.log(2500.0)
UNIT = 0.75


def wages():
    """Current Population Survey, March 1988 (R package AER).  Labels: logarithm of the weekly wage, limited to 50 to 2,500 dollars"""
    d = pd.read_csv(
        _get(
            "https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/master/csv/AER/CPS1988.csv",
            "CPS1988.csv",
        )
    )
    X = np.c_[
        d.education,
        d.experience,
        d.ethnicity == "afam",
        d.smsa == "yes",
        d.parttime == "yes",
        *[d.region == r for r in ("northeast", "midwest", "south", "west")],
    ].astype(float)
    return (X - X.mean(0)) / X.std(0), (np.clip(np.log(d.wage.values), LO, HI) - (LO + HI) / 2) / UNIT


def rr_on_bins(y, eps, rng, grid=80):
    """randomized response on intervals that minimize the squared error for the distribution of the labels (Ghazi et al., ICLR 2023), scaled so that the mean report of an interval is its mean label"""
    e = np.linspace(y.min(), y.max(), grid + 1)
    mid = (e[1:] + e[:-1]) / 2
    h = np.clip(np.digitize(y, e) - 1, 0, grid - 1)
    p = np.bincount(h, minlength=grid) / len(y)
    P, S1, S2 = (np.r_[0, np.cumsum(p * mid**j)] for j in (0, 1, 2))
    mu, m2 = S1[-1], S2[-1]
    best = (np.inf,)
    for d in range(2, 21):
        A, Bc = 1 / (np.exp(eps) + d - 1), (np.exp(eps) - 1) / (np.exp(eps) + d - 1)
        w = P[None] - P[:, None]
        s = S1[None] - S1[:, None]
        q = S2[None] - S2[:, None]
        c = (A * mu + Bc * s) / (A + Bc * w)
        cost = A * (m2 - 2 * c * mu + c * c) + Bc * (q - 2 * c * s + c * c * w)
        cost[np.tril_indices(grid + 1)] = np.inf
        f = np.full(grid + 1, np.inf)
        f[0] = 0
        back = []
        for _ in range(d):
            t = f[:, None] + cost
            back.append(t.argmin(0))
            f = t.min(0)
        if f[-1] < best[0]:
            j = grid
            cut = [grid]
            for b in back[::-1]:
                j = b[j]
                cut.append(j)
            cut = cut[::-1]
            best = (
                f[-1],
                d,
                cut,
                np.array([(s / np.maximum(w, 1e-12))[cut[i], cut[i + 1]] for i in range(d)]),
                A,
                Bc,
            )
    _, d, cut, c, A, Bc = best
    b = np.searchsorted(cut, h, side="right") - 1
    flip = rng.random(len(y)) < d * A
    out = np.where(flip, rng.integers(d, size=len(y)), b)
    v = c[out]
    return (v - A * c.sum()) / Bc


def disjoint(design):
    """every example enters at most one pool"""

    def f(X, th, S, m, law, B, rng, ctx):
        free = ~S.any(0) if len(S) else np.ones(len(X), bool)
        ix = np.where(free)[0]
        m = min(m, len(ix) // B)
        if design == "random pools":
            g = rng.permutation(ix)[: m * B].reshape(m, B)
        elif design == "PriorBoost":
            q = rng.permutation(ix)[: m * B]
            g = (q[np.argsort(ctx["pred"][q])] if ctx.get("pred") is not None else q).reshape(m, B)
        elif design == "k-means bags":
            from scipy.optimize import linear_sum_assignment

            A = geometry(X, th)
            q = rng.permutation(ix)[: m * B]
            c = D_._centres(A[q], m, rng).cluster_centers_
            for _ in range(3):
                dd = ((A[q][:, None] - c[None]) ** 2).sum(2)
                _, col = linear_sum_assignment(np.repeat(dd, B, 1))
                c = np.array([A[q][col // B == j].mean(0) for j in range(m)])
            g = [q[col // B == j] for j in range(m)]
        out = np.zeros((m, len(X)), np.float32)
        for i in range(m):
            out[i, g[i]] = 1
        return out

    return f


# ---------- comparisons ----------
def r2(y, p):
    return float(1 - ((y - p) ** 2).mean() / y.var())


PHOTON = dict(random="Random pixels", maxdet="maxdet")


def light(
    seed,
    sig,
    keep=False,
    marks=(32, 64, 128, 256, 512),
    B=64,
    designs=(
        "random",
        "variance reduction",
        "random pools",
        "k-means bags",
        "aggregated AL",
        "weighing",
    ),
):
    X, y = nebula()
    law = Law(sig)
    rows = []
    pic = {"truth": y}
    for k in designs:
        q = np.random.default_rng([seed, int(10 * sig), 3])
        P, S, z, com = loop(
            k,
            X,
            lambda S: S @ y + sig * q.normal(size=len(S)),
            list(marks),
            law,
            B,
            np.random.default_rng([seed, 5]),
            X,
            steps=20,
        )
        rows.append(
            dict(
                seed=seed,
                sig=sig,
                method=k,
                m=list(marks),
                r2=[r2(y, p) for p in P],
                size=float(S.sum(1).mean()),
            )
        )
        if keep:
            pic[k] = np.array(P)
            pic["S " + k] = np.packbits(S.astype(bool), axis=1)
    return rows, pic


def people(
    seed,
    eps,
    n=4000,
    nt=4000,
    B=100,
    rounds=4,
    designs=("random pools", "k-means bags", "PriorBoost"),
):
    """Every release is eps-differentially private for the label of every person.  The distribution of the labels is public and gives the intervals of randomized response and the bounds at its 5% and 95% points.  Each person enters one pool, and one draw of Laplace noise with scale range/eps protects every label in the pool."""
    X, y = wages()
    pic = {}
    p = np.random.default_rng([seed, 21]).permutation(len(X))[: n + nt]
    a, b = p[:n], p[n:]
    lo, hi = np.quantile(y, [0.05, 0.95])
    c = np.clip(y[a], lo, hi)
    sens = hi - lo
    sg = float(np.sqrt(2) * sens / eps)
    law = Law(sg)
    rows = []
    m = n // B
    marks = list(np.linspace(0, m, rounds + 1).astype(int)[1:])
    E = np.eye(n, dtype=np.float32)
    t = lambda k: np.random.default_rng([seed, int(eps * 1000), k])
    pic.update(train=a, test=b)
    for k in designs:
        q = t(1)
        P, S, z, com = (
            loop(
                disjoint(k),
                X[a],
                lambda S: S @ c + q.laplace(scale=sens / eps, size=len(S)),
                marks,
                law,
                B,
                t(2),
                X[b],
                steps=20,
            )
            if k != "PriorBoost"
            else pb(X[a], c, sens / eps, marks, law, B, t(1), t(2), X[b])
        )
        assert S.sum(0).max() <= 1
        pic[k] = P[-1]
        pic["S " + k] = np.packbits(S.astype(bool), axis=1)
        rows.append(
            dict(seed=seed, eps=eps, method=k, r2=r2(y[b], P[-1]), size=float(S.sum(1).mean()), sigma=sg)
        )
    for k, z, v in (
        ("noisy single labels", c + t(3).laplace(scale=sens / eps, size=n), sg),
        ("randomised response", rr_on_bins(y[a], eps, t(4)), None),
    ):
        best = (np.inf,)
        for s in (
            (v,) if v else z.std() * np.array([0.4, 0.7, 1.0])
        ):  # noise level of randomized response: the most likely of three values
            t0 = fit(X[a], E, z, Law(s), 20, cap=1000)
            best = min(best, (t0[2], s, t0), key=lambda u: u[0])
        s = float(best[1])
        com = Committee(X[a], Law(s), 1, 1.0, 20)
        com.th = [best[2][:2]]
        pic[k] = com.predict(X[b], E, z)
        rows.append(dict(seed=seed, eps=eps, method=k, r2=r2(y[b], pic[k]), size=1.0, sigma=s))
    com = Committee(X[a], Law(0.05), 1, 1.0, 40)
    com.update(E, y[a])
    pic["no privacy"] = com.predict(X[b], E, y[a])
    rows.append(
        dict(seed=seed, eps=eps, method="no privacy", r2=r2(y[b], pic["no privacy"]), size=1.0, sigma=0.0)
    )
    return [{k: float(v) if isinstance(v, np.floating) else v for k, v in r.items()} for r in rows], pic


def pb(X, y, scale, marks, law, B, q, rng, Xt):
    S = np.zeros((0, len(X)), np.float32)
    z = np.zeros(0)
    com = Committee(X, law, 1, 1.0, 20)
    ctx = {"pred": None}
    f = disjoint("PriorBoost")
    P = []
    for k in np.diff(np.r_[0, marks]).astype(int):
        new = f(X, com.th, S, k, law, B, rng, ctx)
        z = np.r_[z, new @ y + q.laplace(scale=scale, size=len(new))]
        S = np.r_[S, new]
        com.update(S, z)
        ctx = {"pred": com.predict(X, S, z)}
        P.append(com.predict(Xt, S, z))
    return P, S, z, com


if __name__ == "__main__":
    from joblib import Parallel, delayed

    OUT = os.environ.get(
        "OUT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "applications")
    )
    os.makedirs(OUT, exist_ok=True)

    def go(kind, *a):
        f = os.path.join(OUT, "_".join(map(str, (kind, *a))) + ".json")
        if os.path.exists(f):
            return
        rows, pic = people(*a) if kind == "people" else light(*a, keep=a[0] == 20)
        np.savez_compressed(f.replace(".json", ".npz"), **pic) if a[0] == 20 else None
        json.dump(rows, open(f, "w"))
        print(
            kind,
            a,
            {r["method"]: np.round(r["r2"], 3).tolist() for r in rows},
            flush=True,
        )

    S = range(20, 25)
    jobs = (
        [("light", s, g) for s in S for g in (1.0, 3.0)]
        + [("people", s, e) for s in S for e in (0.1, 0.25, 0.5, 1.0, 2.0, 4.0)]
    )
    want = sys.argv[1:]
    Parallel(2)(delayed(go)(*j) for j in jobs if not want or j[0] in want)
