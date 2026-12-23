"""Further experiments.   python further_experiments.py NAME [NAME ...]   ->  OUT/<name>/*.json
known                  single labels and sums with the reference covariance, learned from all labels
matched                number of single labels at which the limit of single labels equals the uncertainty left by weighing
                       (after ceiling, limit and limit_full_covariance.py)
laws_near_one          noise exponents near one, three noise levels
singles_random_maxdet  random and MaxDet labels at sigma = 0.3 (up to 800), random labels at sigma = 3 (up to 1,500)
singles_other_rules    variance score, LCMD and BAIT at sigma = 0.3 (up to 550 labels) and 1 (up to 800)
exclusive              pools without common examples, at most ten examples in a pool
hadamard               Hadamard designs, at most 40 examples in a sum or no maximum
light_masks            Hadamard masks, and weighing with up to 2,048 pixels
cells_once             blood cells, every cell enters at most one library, without and with library noise
people_once            wages, weighing and private statistics of a linear model
stress_other_rules     imperfect measurements, further single-label rules and a second random split
"""

import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import weigh_core as W
import run_all_weighing_experiments as RA
from run_all_weighing_experiments import *
import applications as CA
import designs as DS


def pools_once(sizes=(1, 2, 5, 10, 20, 40), info=None, centres=100):
    """weighing without common examples between pools: before every selection, new candidates are formed from the examples outside all earlier pools"""

    def f(X, th, S, m, law, B, rng, ctx):
        n = len(X)
        r = leftover(th)
        free = ~S.any(0) if len(S) else np.ones(n, bool)
        H = condition(features(X, th), S, law, r)
        g2 = (H * H).sum(0)
        Q = np.eye(H.shape[1])
        A = geometry(X, th)
        out = []
        early = (len(S) < EARLY) if info is None else info
        for _ in range(m):
            ix = np.where(free)[0]
            if not len(ix):
                break
            sz = sorted({k for k in sizes if k <= min(B, len(ix))} | {min(B, len(ix))})
            C = near(A[ix], rng.permutation(len(ix))[:centres], sz)
            k = C.sum(1)
            V = C @ H[ix]
            VQ = V @ Q
            v = np.einsum("ij,ij->i", VQ, V)
            N = law(k) + r * k
            j = int(np.argmax(np.log1p(v / N) if early else (VQ**2 @ g2) / (v + N)))
            s = np.zeros(n, np.float32)
            s[ix[C[j] > 0]] = 1
            free[s > 0] = False
            out.append(s)
            q = Q @ V[j]
            Q = Q - np.outer(q, q) / (V[j] @ q + N[j])
        return np.array(out, np.float32)

    return f


def smatrix(q):
    """S-matrix of prime order q = 3 mod 4: circulant, ones at the quadratic residues and at zero"""
    if q == 1:
        return np.ones((1, 1))
    a = np.zeros(q)
    a[[i * i % q for i in range(q)]] = 1
    S = np.array([np.roll(a, i) for i in range(q)])
    G = S @ S.T
    assert np.allclose(G, (q + 1) / 4 * (np.eye(q) + 1))
    return S


def hadamard_designs(limit):
    def f(X, th, S, m, law, B, rng, ctx):
        g = DS._centres(geometry(X, th), m, rng).labels_
        o = rng.permutation(m)
        out = np.zeros((m, len(X)), np.float32)
        i0 = 0
        while i0 < m:
            q = max(
                p for p in (1, 3, 7, 11, 19, 23, 31, 43, 47, 59, 67, 71, 79, 83, 103, 107, 127) if p <= m - i0
            )
            W = smatrix(q)
            ones = (q + 1) // 2 if q > 1 else 1
            cl = o[i0 : i0 + q]
            pick = [np.where(g == c)[0] for c in cl]
            pick = [rng.permutation(p)[: max(1, B // ones)] for p in pick] if limit else pick
            for i in range(q):
                for j in np.where(W[i] > 0)[0]:
                    out[i0 + i, pick[j]] = 1
            i0 += q
        return out

    return f


def rows_of(k, P, y, **a):
    return dict(method=k, r2=[r2(y, p) for p in P], **a)


def known(name, seed):
    X, y, Xt, yt = task(name, seed)
    law = Law(1.0)
    c = json.load(open(done("ceiling", f"{name}_{seed}")))
    th = (np.array(c["w"]), np.array(c["a"]))
    rows = []
    D_ = {
        "weighing": DS.weighing_design,
        "aggregated AL": DS.aggregated_al,
        "variance reduction": DS.variance_single,
        "maxdet": SINGLE["maxdet"],
        "lcmd": SINGLE["lcmd"],
        "bait": SINGLE["bait"],
        "random": SINGLE["random"],
    }
    for k, f in D_.items():
        rng = pick(name, seed)
        rd = read_with(y, law, noise(name, seed, 1.0))
        S = np.zeros((0, len(X)), np.float32)
        z = np.zeros(0)
        P = []
        for a in np.diff(np.r_[0, MARKS]).astype(int):
            new = f(X, th, S, a, law, B, rng, {"pred": None}).astype(np.float32)
            z = np.r_[z, rd(new)]
            S = np.r_[S, new]
            P.append(predict(X, Xt, S, z, law, th))
        rows.append(rows_of(k, P, yt, name=name, seed=seed))
    return rows


def matched(name):
    X, y, Xt, yt = task(name, 20)
    law = Law(1.0)
    n = len(X)
    c = json.load(open(done("ceiling", f"{name}_20")))
    th = (np.array(c["w"]), np.array(c["a"]))
    r = 0.05 * th[1][2]
    F = features(X, th, D=300)
    V = {
        x["m"]: x["full"]
        for x in json.load(
            open(
                os.path.join(OUT, "limit_full_covariance.json")
            )
        )
        if x["name"] == name
    }
    rows = []
    w = None
    for m in (10, 20, 60, 40, 90, 120):
        lo, hi = np.log(m), np.log(3e5)
        for _ in range(11):
            t = (lo + hi) / 2
            v, lb, w = single(F, np.exp(t), law, r, w, iters=150, tol=1e-2)
            lo, hi = (t, hi) if lb / n > V[m] else (lo, t)
        rows.append(dict(name=name, m=m, labels=float(np.exp((lo + hi) / 2)), bound=lb / n, target=V[m]))
    return rows


def laws_near_one(name, seed, sig):
    X, y, Xt, yt = task(name, seed)
    rows = []
    for a in (0.75, 0.9, 1.0, 1.1, 1.25):
        law = Law(sig, a)
        for k in ("aggregated AL", "weighing"):
            P, S, *_ = loop(
                k,
                X,
                read_with(y, law, noise(name, seed, sig, a)),
                [10, 20, 40, 60],
                law,
                B,
                pick(name, seed),
                Xt,
            )
            rows.append(
                rows_of(k, P, yt, name=name, seed=seed, sig=sig, alpha=a, size=float(S.sum(1).mean()))
            )
    for k in ("random", "lcmd", "variance reduction"):
        law = Law(sig)
        P, *_ = loop(
            k,
            X,
            read_with(y, law, noise(name, seed, sig, 0.0)),
            [10, 20, 40, 60],
            law,
            B,
            pick(name, seed),
            Xt,
        )
        rows.append(rows_of(k, P, yt, name=name, seed=seed, sig=sig, alpha=-1.0, size=1.0))
    return rows


def singles_random_maxdet(name, seed, sig):
    X, y, Xt, yt = task(name, seed)
    law = Law(sig)
    rows = []
    marks = [10, 20, 40, 60, 90, 120, 180, 260, 380, 550, 800] + ([1100, 1500] if sig > 1 else [])
    for k in (("random", "maxdet") if sig < 1 else ("random",)):
        P, *_ = loop(k, X, read_with(y, law, noise(name, seed, sig)), marks, law, 1, pick(name, seed), Xt)
        rows.append(dict(name=name, seed=seed, sig=sig, method=k, m=marks, r2=[r2(yt, p) for p in P]))
    return rows


def singles_other_rules(name, seed, sig):
    X, y, Xt, yt = task(name, seed)
    law = Law(sig)
    rows = []
    marks = [10, 20, 40, 60, 90, 120, 180, 260, 380, 550] + ([800] if sig == 1 else [])
    for k in ("variance reduction", "lcmd", "bait"):
        P, *_ = loop(k, X, read_with(y, law, noise(name, seed, sig)), marks, law, 1, pick(name, seed), Xt)
        rows.append(dict(name=name, seed=seed, sig=sig, method=k, m=marks, r2=[r2(yt, p) for p in P]))
    return rows


def exclusive(name, seed):
    X, y, Xt, yt = task(name, seed)
    law = Law(1.0)
    rows = []
    cap = min(10, len(X) // 120)
    for k, f in (
        ("weighing, once", pools_once()),
        ("weighing, same limit", DS.weighing_design),
        ("random", "random"),
        ("variance reduction", "variance reduction"),
    ):
        P, S, *_ = loop(
            f, X, read_with(y, law, noise(name, seed, 1.0)), MARKS, law, cap, pick(name, seed), Xt
        )
        assert k != "weighing, once" or S.sum(0).max() <= 1
        rows.append(
            rows_of(
                k,
                P,
                yt,
                name=name,
                seed=seed,
                cap=cap,
                size=float(S.sum(1).mean()),
                distinct=int(S.any(0).sum()),
            )
        )
    return rows


def hadamard(name, seed, sig):
    X, y, Xt, yt = task(name, seed)
    law = Law(sig)
    rows = []
    for k, l in (("Hadamard, at most 40", True),) + (
        (("Hadamard, no limit", False),) if sig == 1 and seed < 22 else ()
    ):
        W.PRECISION = np.float32 if l else np.float64
        P, S, *_ = loop(
            hadamard_designs(l),
            X,
            read_with(y, law, noise(name, seed, sig)),
            MARKS,
            law,
            B,
            pick(name, seed),
            Xt,
        )
        rows.append(rows_of(k, P, yt, name=name, seed=seed, sig=sig, size=float(S.sum(1).mean())))
        W.PRECISION = np.float32
    return rows


def light_masks(seed, sig):
    from scipy.linalg import hadamard as hd

    X, y = CA.nebula()
    marks = [32, 64, 128, 256, 512]
    law = Law(sig)
    q = 64
    W = hd(q)
    W = W[np.argsort((np.diff(W, axis=1) != 0).sum(1))]
    o = sorted(((i + j, max(i, j), i, j) for i in range(q) for j in range(q)))[:512]
    M = np.array([(np.outer(W[i], W[j]).ravel() > 0) for *_, i, j in o], np.float32)
    rows = []

    def masks(X, th, S, m, law, B, rng, ctx):
        return M[len(S) : len(S) + m]

    def free(X, th, S, m, law, B, rng, ctx):
        return weigh(
            X,
            th,
            S,
            m,
            law,
            B,
            rng,
            info=len(S) < EARLY,
            modes=0,
            sizes=(1, 2, 5, 10, 20, 40, 80, 160, 320, 640, 1280, 2048),
        )

    for k, f, cap in (("Hadamard masks, half open", masks, 4096), ("weighing, no limit", free, 2048)):
        g = np.random.default_rng([seed, int(10 * sig), 3])
        P, S, *_ = loop(
            f,
            X,
            lambda S: S @ y + sig * g.normal(size=len(S)),
            marks,
            law,
            cap,
            np.random.default_rng([seed, 5]),
            X,
            steps=20,
        )
        rows.append(rows_of(k, P, y, seed=seed, sig=sig, m=marks, size=float(S.sum(1).mean())))
    return rows


def cells_once(seed, sig):
    from sklearn.cluster import KMeans

    marks = [10, 20, 40, 60, 80]
    X, Y, g = CA.cells()
    n = 4000
    p = np.random.default_rng([seed, 11]).permutation(len(X))
    a, b = p[:n], p[n:]
    mu, sd = Y[a].mean(0), Y[a].std(0)
    Z = (Y - mu) / sd
    law = Law(sig if sig else 1e-3, 0.72 if sig else 0.0)
    rows = []
    pic = dict(test=b, train=a)
    st = KMeans(60, n_init=2, random_state=seed).fit_predict(X[b])
    nb = np.bincount(st, minlength=60).astype(float)
    G = np.eye(60)[st] / nb[st][:, None]
    T = G.T @ Z[b]
    w = nb / nb.sum()
    mt = w @ T
    score = lambda P: 1 - (w @ (T - G.T @ P) ** 2) / (w @ (T - mt) ** 2)
    D_ = {
        "weighing": pools_once(),
        "aggregated AL": pools_once(sizes=(40,), info=True),
        "k-means bags": CA.disjoint("k-means bags"),
        "PriorBoost": "PriorBoost",
        "random pools": CA.disjoint("random pools"),
        "random": SINGLE["random"],
        "maxdet": SINGLE["maxdet"],
        "lcmd": SINGLE["lcmd"],
    }
    for k, f in D_.items():
        q = np.random.default_rng([seed, 9])
        old = DS.METHODS["PriorBoost"]
        DS.METHODS["PriorBoost"] = CA.disjoint("PriorBoost")
        P, S, *_ = loop(
            f,
            X[a],
            lambda S: S @ Z[a]
            + (np.sqrt(law(S.sum(1)))[:, None] * q.normal(size=(len(S), Z.shape[1])) if sig else 0.0),
            marks,
            law,
            40,
            np.random.default_rng([seed, 5]),
            X[b],
            steps=20,
        )
        DS.METHODS["PriorBoost"] = old
        assert S.sum(0).max() <= 1
        rows.append(
            dict(
                seed=seed,
                noise=sig,
                method=k,
                m=marks,
                r2=[float(score(x).mean()) for x in P],
                size=float(S.sum(1).mean()),
            )
        )
        pic[k] = P[-2].astype(np.float32)
        pic["S " + k] = np.packbits(S[:60].astype(bool), axis=1)
    com = Committee(X[a], Law(1e-3), 1, 1.0, 40)
    E = np.eye(n, dtype=np.float32)
    com.update(E, Z[a])
    P = com.predict(X[b], E, Z[a])
    rows.append(dict(seed=seed, noise=sig, method="all cells", m=[n], r2=[float(score(P).mean())], size=1.0))
    pic["all cells"] = P.astype(np.float32)
    if seed == 20 and not sig:
        os.makedirs(os.path.join(OUT, "cells_once_map"), exist_ok=True)
        np.savez_compressed(os.path.join(OUT, "cells_once_map", "cells_20.npz"), **pic)
    return rows


def people_once(seed, eps):
    X, y = CA.wages()
    n, nt, BB = 4000, 4000, 100
    p = np.random.default_rng([seed, 21]).permutation(len(X))[: n + nt]
    a, b = p[:n], p[n:]
    lo, hi = np.quantile(y, [0.05, 0.95])
    c = np.clip(y[a], lo, hi)
    sens = hi - lo
    law = Law(np.sqrt(2) * sens / eps)
    marks = [10, 20, 30, 40]
    t = lambda k: np.random.default_rng([seed, int(eps * 1000), k])
    rows = []
    pic = dict(train=a, test=b)
    q = t(1)
    P, S, *_ = loop(
        pools_once(sizes=(10, 20, 50, 100)),
        X[a],
        lambda S: S @ c + q.laplace(scale=sens / eps, size=len(S)),
        marks,
        law,
        BB,
        t(2),
        X[b],
        steps=20,
    )
    assert S.sum(0).max() <= 1
    rows.append(rows_of("weighing", [P[-1]], y[b], seed=seed, eps=eps, size=float(S.sum(1).mean())))
    pic["weighing"] = P[-1]
    pic["S weighing"] = np.packbits(S.astype(bool), axis=1)
    # statistics of a linear model, released once: X'y with Laplace noise.  One label moves X'y by at most sens * |x|_1; inputs are scaled so that this norm is at most one for the largest person
    for k, Fe in (
        ("linear statistics", lambda U: np.c_[np.ones(len(U)), U]),
        ("quadratic statistics", lambda U: np.c_[np.ones(len(U)), U, U[:, :2] ** 2, U[:, 0] * U[:, 1]]),
    ):
        U = Fe(X[a])
        mu, sd = np.r_[0.0, U[:, 1:].mean(0)], np.r_[1.0, U[:, 1:].std(0)]
        f = lambda V: (Fe(V) - mu) / sd
        U = f(X[a])
        mid = (lo + hi) / 2
        s1 = np.abs(U).sum(1).max() * sens
        q = t(6)
        g = U.T @ (c - mid) + q.laplace(scale=s1 / eps, size=U.shape[1])
        v = 2 * (s1 / eps) ** 2
        res = 0.8 * c.var()
        prior = c.var()
        G = U.T @ U
        C = G * res + v * np.eye(len(G))
        K = prior / len(G) * np.eye(len(G))
        beta = K @ G @ np.linalg.solve(G @ K @ G + C, g)
        rows.append(rows_of(k, [f(X[b]) @ beta + mid], y[b], seed=seed, eps=eps, size=float(n)))
    if seed == 20 and eps == 0.1:
        os.makedirs(os.path.join(OUT, "people_once_map"), exist_ok=True)
        np.savez_compressed(os.path.join(OUT, "people_once_map", "people_20_0.1.npz"), **pic)
    return rows


def stress_other_rules(name, seed, kind, c):
    X, y, Xt, yt = task(name, seed)
    true = Law(1.0)
    law = Law(c) if kind == "sigma off" else true
    cap = int(c) if kind == "cap" else B
    rows = []
    for k in ("random", "lcmd", "variance reduction") + (
        ("maxdet", "aggregated AL", "k-means bags", "weighing") if seed != 20 else ()
    ):
        if kind == "cap" and c > 1 and k in ("random", "lcmd", "variance reduction", "maxdet"):
            continue
        q = noise(name, seed, 5)
        mix = noise(name, seed, 6)

        def rd(S):
            if kind == "misplaced":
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
                e = e + c * q.normal()
            return S @ y + e

        P, *_ = loop(k, X, rd, [10, 20, 40, 60], law, cap, pick(name, seed), Xt)
        rows.append(rows_of(k, P, yt, name=name, seed=seed, kind=kind, level=c))
    return rows


if __name__ == "__main__":
    S5 = range(20, 25)
    J = dict(
        known=(known, [(n, s) for s in S5 for n in NAMES]),
        matched=(matched, [(n,) for n in NAMES]),
        laws_near_one=(laws_near_one, [(n, s, g) for s in (21,) for n in NAMES for g in (0.3, 1.0, 3.0)]),
        singles_random_maxdet=(
            singles_random_maxdet,
            [
                (n, s, g)
                for s in S5[:2]
                for n in NAMES
                if n not in DEVELOPMENT and n not in ("Airfoil noise", "Concrete", "Heating load", "Wine")
                for g in (0.3, 3.0)
            ],
        ),
        singles_other_rules=(
            singles_other_rules,
            [
                (n, s, g)
                for s in S5[:3]
                for n in NAMES
                if n not in DEVELOPMENT and n not in ("Airfoil noise", "Concrete", "Heating load", "Wine")
                for g in (1.0, 0.3)
                if s < 22 or g == 1
            ],
        ),
        exclusive=(exclusive, [(n, s) for s in S5[:2] for n in NAMES]),
        hadamard=(hadamard, [(n, s, g) for s in S5 for n in NAMES for g in (0.3, 1.0, 3.0)]),
        light_masks=(light_masks, [(s, g) for s in S5 for g in (1.0, 3.0)]),
        cells_once=(cells_once, [(s, g) for s in S5 for g in (0.0, 1.0)]),
        people_once=(people_once, [(s, e) for s in S5 for e in (0.1, 0.25, 0.5, 1.0, 2.0, 4.0)]),
        stress_other_rules=(stress_other_rules, [(n, s, *x) for s in (20, 21) for x in STRESS for n in NAMES[::3]]),
    )
    for k in sys.argv[1:]:
        everything(J[k][1], J[k][0], k)
