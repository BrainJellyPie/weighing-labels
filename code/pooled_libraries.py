"""Libraries prepared physically from pools (Tian et al., Nat. Methods 2019; github.com/LuyiTian/sc_mixology, GEO GSE118767).
1. noise exponent from repeated libraries with 3.75, 7.5, 15 and 30 pg of the same RNA mixtures
2. RNA levels of three cell lines from libraries of one cell and of 90 cells
python pooled_libraries.py [folder of the csv files]   ->  OUT/pooled_libraries.json"""

import os, sys, json, numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import ROOT, _get

OUT = os.environ.get("OUT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results"))
os.makedirs(OUT, exist_ok=True)
D = sys.argv[1] if len(sys.argv) > 1 else None
L = ["H1975", "H2228", "HCC827"]
URL = "https://raw.githubusercontent.com/LuyiTian/sc_mixology/master/data/csv/"


def path(f):
    return os.path.join(D, f) if D else _get(URL + f, "mixology_" + f)


def load(k):
    c = pd.read_csv(path(k + ".count.csv.gz"), index_col=0)
    m = pd.read_csv(path(k + ".metadata.csv.gz"), index_col=0)
    return c, m.loc[c.columns]


out = {}


# 1. noise exponent.  A sum of k equal parts has mean k m and variance sigma^2 k^(2 alpha), so log(sd / mean) falls with log k at the rate 1 - alpha
def exponent(k, floor):
    c, m = load(k)
    A = c.values.astype(float)
    g = (
        m[["H2228_prop", "H1975_prop", "HCC827_prop"]]
        .astype(float)
        .round(2)
        .astype(str)
        .agg("_".join, axis=1)
        .values
    )
    am = m["mRNA_amount"].astype(float).values
    amounts = np.unique(am)
    spike = np.array([str(i).startswith("ERCC") for i in c.index])
    mu, cv = [], []
    for a in amounts:
        M, V, df = [], [], []
        for h in np.unique(g):
            j = (am == a) & (g == h)
            if j.sum() >= 4:
                u = A[:, j].mean(1)
                M.append(u)
                V.append(A[:, j].var(1, ddof=1) / np.maximum(u, 1e-9) ** 2)
                df.append(j.sum() - 1)
        M, V, df = np.array(M), np.array(V), np.array(df, float)[:, None]
        w = df * (M > 0)
        mu.append((M * df).sum(0) / df.sum())
        cv.append(np.sqrt((np.where(M > 0, V, 0) * w).sum(0) / np.maximum(w.sum(0), 1)))
    mu, cv = np.array(mu), np.array(cv)
    ok = (mu.min(0) >= floor) & (cv.min(0) > 0) & ~spike
    x = np.log(amounts)
    x = x - x.mean()
    al = 1 + (x[:, None] * np.log(cv[:, ok])).sum(0) / (x**2).sum()
    return dict(
        platform=k,
        floor=floor,
        libraries=int(len(am)),
        genes=int(ok.sum()),
        alpha=float(np.median(al)),
        low=float(np.percentile(al, 25)),
        high=float(np.percentile(al, 75)),
        below_one=float((al < 1).mean()),
        cv=dict(zip(map(str, amounts), np.median(cv[:, ok], 1).round(4).tolist())),
    )


out["exponent"] = [exponent(k, f) for k in ("RNAmix_celseq2", "RNAmix_sortseq") for f in (1.0, 2.0, 5.0)]
# 2. libraries of one cell against libraries of ninety cells.  Reference: 895 cells of the same lines on another method (10x Chromium)
tenx, mt = load("sc_10x")
sc, ms = load("sc_celseq2")
c9, m9 = load("cellmix5")
a = (mt.demuxlet_cls == "SNG").values
tenx, mt = tenx.loc[:, a], mt[a]
a = (ms.demuxlet_cls == "SNG").values
sc, ms = sc.loc[:, a], ms[a]
genes = sorted(set(tenx.index) & set(sc.index) & set(c9.index))
ref = np.stack([tenx.loc[genes, (mt.cell_line_demuxlet == l).values].sum(axis=1).values for l in L]).astype(
    float
)
ref = ref / ref.sum(1, keepdims=True) * 1e6
lr = np.log2(ref + 10)
sel = (ref.max(0) >= 100) & (np.ptp(lr, axis=0) >= 1)
true = (lr - lr.mean(0))[:, sel]
W1 = np.stack([(ms.cell_line_demuxlet == l).values.astype(float) for l in L], 1)
W9 = m9[L].values.astype(float)
size9 = W9.sum(1)
W9 = W9 / size9[:, None]


def counts(c, depth=None):
    A = c.loc[genes].values.T.astype(int)
    A = A if depth is None else np.random.default_rng(0).binomial(A, np.minimum(1, depth / A.sum(1))[:, None])
    return A / A.sum(1, keepdims=True) * 1e6


def recover(A, W, lam=0.02):
    return np.maximum(
        np.linalg.solve(W.T @ W + lam * np.eye(3), W.T @ A + lam * np.ones((3, 1)) * A.mean(0)), 0
    )


def score(P):
    x = np.log2(P[:, sel] + 10)
    return float(np.corrcoef((x - x.mean(0)).ravel(), true.ravel())[0, 1] ** 2)


def curve(A, W, reps=200):
    rng = np.random.default_rng(0)
    o = {}
    for m in (3, 6, 12, 20):
        v = []
        for _ in range(reps):
            for _ in range(500):
                i = rng.choice(len(A), m, replace=False)
                if np.linalg.cond(W[i]) < 30:
                    break
            v.append(score(recover(A[i], W[i])))
        o[m] = float(np.mean(v))
    return o


depth = float(np.median(sc.loc[genes].values.sum(0)))
out["libraries"] = dict(
    genes=int(sel.sum()),
    one_cell=dict(n=int(len(W1)), molecules=float(np.median(sc.values.sum(0))), r2=curve(counts(sc), W1)),
    ninety_cells=dict(n=int(len(W9)), molecules=float(np.median(c9.values.sum(0))), r2=curve(counts(c9), W9)),
    equal_depth=dict(
        depth=depth, one_cell=curve(counts(sc, depth), W1), ninety_cells=curve(counts(c9, depth), W9)
    ),
)
print(json.dumps(out, indent=1))
json.dump(
    out,
    open(
        os.path.join(OUT, "pooled_libraries.json"),
        "w",
    ),
    indent=1,
)
