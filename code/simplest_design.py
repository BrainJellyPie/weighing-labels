"""The simplest form of weighing: one round of equally large pools of neighbors in the unweighted inputs.   python simplest_design.py"""

import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_all_weighing_experiments import *


def one_shot(X, th, S, m, law, B, rng, ctx):
    return weigh(X, th, S, m, law, B, rng, info=True, modes=0, sizes=(B,))


def simplest(name, seed, sig):
    X, y, Xt, yt = task(name, seed)
    law = Law(sig)
    P = [
        loop(one_shot, X, read_with(y, law, noise(name, seed, sig)), [m], law, B, pick(name, seed), Xt)[0][0]
        for m in MARKS
    ]
    return [dict(name=name, seed=seed, sig=sig, method="simplest", r2=[r2(yt, p) for p in P])]


if __name__ == "__main__":
    everything([(n, s, 1.0) for s in (20, 21) for n in NAMES], simplest, "ablation_simplest")
