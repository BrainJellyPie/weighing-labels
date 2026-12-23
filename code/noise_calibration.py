"""Weighing with known, estimated and assumed noise models, sigma = 1.  The model receives the true noise model, a noise model estimated from 5 or 20 repeated measurements of one example and of one pool of 40 examples, or a wrong exponent.
python noise_calibration.py   ->  OUT/calibration/*.json"""

import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_all_weighing_experiments import *

TRUE, REPEATS = (0.0, 0.5, 1.0, 1.25), 5


def estimated(true, g, k=40, n=REPEATS):
    s1, sk = (np.std(np.sqrt(true(j)) * g.normal(size=n), ddof=1) for j in (1, k))
    return Law(s1, max(0.0, np.log(sk / s1) / np.log(k)))


def calibration(name, seed, alpha):
    X, y, Xt, yt = task(name, seed)
    true = Law(1.0, alpha)
    rows = []
    e5 = estimated(true, noise(name, seed, 1.0, alpha, 9))
    e20 = estimated(true, noise(name, seed, 1.0, alpha, 10), n=20)
    for what, law in [("true law", true), ("estimated law", e5), ("estimated law, 20", e20)] + [
        (f"assumed {a:g}", Law(1.0, a)) for a in (0.0, 0.5, 1.0) if a != alpha
    ]:
        P, S, *_ = loop(
            "weighing",
            X,
            read_with(y, true, noise(name, seed, 1.0, alpha)),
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
                alpha=alpha,
                what=what,
                sigma_used=law.sig,
                alpha_used=law.alpha,
                r2=[r2(yt, p) for p in P],
                size=float(S.sum(1).mean()),
            )
        )
    P, *_ = loop(
        "random",
        X,
        read_with(y, true, noise(name, seed, 1.0, alpha)),
        [10, 20, 40, 60],
        true,
        B,
        pick(name, seed),
        Xt,
    )
    rows.append(
        dict(
            name=name,
            seed=seed,
            alpha=alpha,
            what="random labels",
            sigma_used=1.0,
            alpha_used=alpha,
            r2=[r2(yt, p) for p in P],
            size=1.0,
        )
    )
    return rows


if __name__ == "__main__":
    everything([(n, 20, a) for a in TRUE for n in NAMES], calibration, "calibration")
