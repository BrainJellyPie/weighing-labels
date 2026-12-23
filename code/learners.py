"""Other models that learn from sums.  Each function receives (X, S, z, noise variance of every measurement) and returns a function of new inputs."""

import numpy as np
from weigh_core import *


def ridge_on_sums(X, S, z, v, lam=1.0):
    A = np.c_[S @ X, S.sum(1)] / np.sqrt(v)[:, None]
    b = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ (z / np.sqrt(v)))
    return lambda Q: Q @ b[:-1] + b[-1]


def network_on_sums(X, S, z, v, seed=0, epochs=400, width=64, nets=3):
    """neural network trained on the squared error of the sums"""
    import torch

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    use = np.where(S.any(0))[0]
    Xt = torch.tensor(X[use], dtype=torch.float32)
    St = torch.tensor(S[:, use] / np.sqrt(v)[:, None], dtype=torch.float32)
    zt = torch.tensor(z / np.sqrt(v), dtype=torch.float32)
    M = []
    for _ in range(nets):
        f = torch.nn.Sequential(
            torch.nn.Linear(X.shape[1], width),
            torch.nn.SiLU(),
            torch.nn.Linear(width, width),
            torch.nn.SiLU(),
            torch.nn.Linear(width, 1),
        )
        torch.nn.init.zeros_(f[-1].weight)
        torch.nn.init.zeros_(f[-1].bias)
        o = torch.optim.AdamW(f.parameters(), 3e-3, weight_decay=0.3)
        for e in range(epochs):
            for g in o.param_groups:
                g["lr"] = 3e-3 * 0.5 * (1 + np.cos(np.pi * e / epochs))
            l = ((St @ f(Xt)[:, 0] - zt) ** 2).mean()
            o.zero_grad()
            l.backward()
            o.step()
        M.append(f)
    return lambda Q: np.mean([m(torch.tensor(Q, dtype=torch.float32)).detach().numpy()[:, 0] for m in M], 0)


def trees_on_sums(X, S, z, v, seed=0, rounds=150, lr=0.1, leaves=8):
    """boosted trees: every tree follows the gradient of the squared error of the sums, and its leaf values are fitted to the sums"""
    from sklearn.tree import DecisionTreeRegressor

    use = np.where(S.any(0))[0]
    Z = X[use]
    s = S[:, use] / np.sqrt(v)[:, None]
    t = z / np.sqrt(v)
    F = np.zeros(len(use))
    T = []
    rng = np.random.default_rng(seed)
    for _ in range(rounds):
        rho = t - s @ F
        row = rng.random(len(s)) < 0.8
        g = s[row].T @ rho[row]
        h = DecisionTreeRegressor(
            max_leaf_nodes=leaves,
            min_samples_leaf=max(1, len(use) // 60),
            max_features=0.7,
            random_state=int(rng.integers(1 << 30)),
        ).fit(Z, g)
        lf = h.apply(Z)
        u, ix = np.unique(lf, return_inverse=True)
        L = np.eye(len(u))[ix]
        A = s @ L
        b = np.linalg.solve(A.T @ A + 1.0 * np.eye(len(u)), A.T @ rho)
        F = F + lr * L @ b
        T.append((h, dict(zip(u, b))))

    def f(Q):
        o = np.zeros(len(Q))
        for h, b in T:
            o += lr * np.array([b[k] for k in h.apply(Q)])
        return o

    return f


def kernel_on_sums(X, S, z, v, seed=0):
    """kernel ridge regression with equal relevances"""
    th = (np.full(X.shape[1], 1 / np.sqrt(X.shape[1])), np.array([1.0, 1.0, 1.0]))
    use = np.where(S.any(0))[0]
    s = S[:, use].astype(np.float32)
    A = X[use] * th[0]
    G = (s @ kern(A, A, th[1]) @ s.T).astype(float) + np.diag(v)
    al = np.linalg.solve(G, z)
    return lambda Q: kern(Q * th[0], A, th[1]) @ (s.T @ al.astype(np.float32))


LEARNERS = {
    "Linear": ridge_on_sums,
    "Kernel ridge": kernel_on_sums,
    "Boosted trees": trees_on_sums,
    "Neural network": network_on_sums,
}
