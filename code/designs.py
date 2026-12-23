"""Weighing and the comparison designs.  All designs share the model, the noise model and the rounds and differ in the choice of the measurements.
f(X, th, S, m, law, B, rng, ctx) returns m new rows of the pool matrix.  ctx holds the measurements z and the current predictions of the labels."""

import os, sys, warnings, numpy as np
from weigh_core import *

warnings.filterwarnings("ignore")
BM = os.environ.get(
    "BMDAL", os.path.join(H_ := os.path.dirname(os.path.abspath(__file__)), "third_party", "bmdal_reg")
)
for p in (BM,):
    if os.path.isdir(p):
        sys.path.insert(1, p)
        break


def one(ix, n):
    S = np.zeros((len(ix), n), np.float32)
    S[np.arange(len(ix)), ix] = 1
    return S


def unread(S, n, rng):
    seen = S.any(0) if len(S) else np.zeros(n, bool)
    return rng.permutation(np.where(~seen)[0]), np.where(seen)[0]


def random_single(X, th, S, m, law, B, rng, ctx):
    return one(unread(S, len(X), rng)[0][:m], len(X))


def variance_single(X, th, S, m, law, B, rng, ctx):
    return weigh(X, th, S, m, law, 1, rng, refine=8, centres=len(X), modes=0, sizes=(1,))


def bmdal(method):
    """selection rules of Holzmueller et al. (JMLR 2023), github.com/dholzmueller/bmdal_reg, on the features of the current model"""

    def f(X, th, S, m, law, B, rng, ctx):
        import torch

        torch.set_num_threads(1)
        np.Inf = np.inf
        from bmdal_reg.bmdal.algorithms import select_batch
        from bmdal_reg.bmdal.feature_data import TensorFeatureData

        po, tr = unread(S, len(X), rng)
        extra = []
        if not len(tr):
            extra = list(po[:2])
            tr, po = (
                po[:2],
                po[2:],
            )  # the first two measurements of every rule are random and count toward the total
        T = torch.tensor(features(X, th), dtype=torch.float32)
        sg = float(np.sqrt(law(1) + leftover(th)))
        torch.manual_seed(int(rng.integers(1 << 30)))
        k = m - len(extra)
        ix, _ = select_batch(
            batch_size=k,
            models=[torch.nn.Linear(T.shape[1], 1)],
            data={"train": TensorFeatureData(T[tr]), "pool": TensorFeatureData(T[po])},
            y_train=torch.zeros(len(tr), 1),
            selection_method=method,
            sel_with_train=method in ("lcmd", "maxdist", "kmeanspp"),
            base_kernel="linear",
            kernel_transforms=[("train", [sg])] if method in ("maxdiag", "maxdet", "bait", "fw") else [],
            maxdet_sigma=sg,
            bait_sigma=sg,
            fw_sigma_scale=1.0,
        )
        return one(np.r_[np.array(extra, int), po[ix.numpy()]].astype(int), len(X))

    return f


def random_pools(X, th, S, m, law, B, rng, ctx):
    return np.array(
        [np.isin(np.arange(len(X)), rng.permutation(len(X))[:B]).astype(np.float32) for _ in range(m)]
    )


def _centres(A, m, rng):
    from sklearn.cluster import KMeans

    return KMeans(m, n_init=1, max_iter=50, random_state=int(rng.integers(1 << 30))).fit(A)


def neighbour_pools(X, th, S, m, law, B, rng, ctx):
    A = geometry(X, th)
    c = _centres(A, m, rng).cluster_centers_
    return near(A, ((A[:, None] - c[None]) ** 2).sum(2).argmin(0), [B])


def kmeans_bags(X, th, S, m, law, B, rng, ctx):
    """k-means pools of equal size (Agarwal et al., UAI 2025; Javanmard et al., ICML 2024)"""
    from scipy.optimize import linear_sum_assignment

    A = geometry(X, th)
    out = []
    left = m
    while left:
        b = min(left, max(1, len(X) // B))
        ix = rng.permutation(len(X))[: b * B]
        c = _centres(A[ix], b, rng).cluster_centers_
        for _ in range(3):
            D = ((A[ix][:, None] - c[None]) ** 2).sum(2)
            _, col = linear_sum_assignment(np.repeat(D, B, 1))
            g = col // B
            c = np.array([A[ix][g == j].mean(0) for j in range(b)])
        for j in range(b):
            e = np.zeros(len(X), np.float32)
            e[ix[g == j]] = 1
            out.append(e)
        left -= b
    return np.array(out)


def priorboost(X, th, S, m, law, B, rng, ctx):
    """PriorBoost (Javanmard et al., ICML 2024): random pools in the first round, then consecutive groups of the examples sorted by their predicted labels"""
    out = []
    left = m
    while left:
        b = min(left, max(1, len(X) // B))
        ix = rng.permutation(len(X))[: b * B]
        if ctx.get("pred") is not None:
            ix = ix[np.argsort(ctx["pred"][ix])]
        for g in ix.reshape(b, B):
            e = np.zeros(len(X), np.float32)
            e[g] = 1
            out.append(e)
        left -= b
    return np.array(out)


def aggregated_al(X, th, S, m, law, B, rng, ctx):
    """aggregated active learning (Iwata 2022): neighborhoods of B examples with the largest mutual information, selected one after another"""
    C = near(geometry(X, th), rng.permutation(len(X))[:700], [B])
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


EARLY = 40


def weighing_design(X, th, S, m, law, B, rng, ctx):
    """weighing: neighborhoods of several sizes compete.  The information score guides the rounds that start with fewer than 40 measurements, and the variance score guides the later rounds."""
    return weigh(X, th, S, m, law, B, rng, info=len(S) < EARLY, modes=0)


def ab_variance(X, th, S, m, law, B, rng, ctx):
    return weigh(X, th, S, m, law, B, rng, modes=0)


def ab_information(X, th, S, m, law, B, rng, ctx):
    return weigh(X, th, S, m, law, B, rng, info=True, modes=0)


def ab_modes(X, th, S, m, law, B, rng, ctx):
    return weigh(X, th, S, m, law, B, rng, info=len(S) < EARLY, modes=40)


def ab_fixedsize(X, th, S, m, law, B, rng, ctx):
    return weigh(X, th, S, m, law, B, rng, info=len(S) < EARLY, modes=0, sizes=(B,))


SINGLE = {
    "random": random_single,
    "variance reduction": variance_single,
    **{k: bmdal(k) for k in ("maxdiag", "maxdet", "bait", "fw", "maxdist", "kmeanspp", "lcmd")},
}
POOLED = {
    "random pools": random_pools,
    "k-means bags": kmeans_bags,
    "PriorBoost": priorboost,
    "aggregated AL": aggregated_al,
}
WEIGHING = {"weighing": weighing_design}
ABLATION = {
    "variance only": ab_variance,
    "information only": ab_information,
    "with kernel directions": ab_modes,
    "one pool size": ab_fixedsize,
}
METHODS = {**SINGLE, **POOLED, **WEIGHING, **ABLATION}

COMMITTEE, SPREAD, STEPS, FULL = 1, 1.0, 20, 40  # FULL: optimizer steps with all labels


def loop(
    design,
    X,
    read,
    marks,
    law,
    B,
    rng,
    Xt=None,
    learn=True,
    committee=None,
    spread=None,
    steps=None,
    keep=None,
    seed=0,
    blind=False,
):
    """Rounds of measurement, learning and selection.  marks: cumulative numbers of measurements.  blind: the design uses unweighted inputs, and the final predictions use the learned relevances."""
    f = METHODS[design] if isinstance(design, str) else design
    S = np.zeros((0, len(X)), np.float32)
    z = None
    com = Committee(X, law, committee or COMMITTEE, spread or SPREAD, steps or STEPS, seed)
    th0 = list(com.th)
    ctx = {"pred": None}
    out = []
    for k in np.diff(np.r_[0, marks]).astype(int):
        new = f(X, th0 if blind else com.th, S, k, law, B, rng, ctx).astype(np.float32)
        got = np.asarray(read(new), float)
        z = got if z is None else np.concatenate([z, got])
        S = np.r_[S, new]
        if learn:
            com.update(S, z)
        if design == "PriorBoost" or ctx.get("want"):
            q = com.predict(X, S, z)
            q = q if q.ndim == 1 else np.linalg.svd(q - q.mean(0), full_matrices=False)[0][:, 0]
        ctx = {"pred": q if design == "PriorBoost" else None}
        out.append(None if Xt is None else com.predict(Xt, S, z))
        if keep is not None:
            keep.append((S, z, list(com.th)))
    return out, S, z, com
