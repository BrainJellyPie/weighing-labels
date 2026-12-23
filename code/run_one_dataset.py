"""One dataset, one random split and one noise level.   python run_one_dataset.py [DATASET] [SPLIT] [SIGMA]
Prints the accuracy (R2) of weighing and of the comparison methods after 10, 20, 40, 60, 90 and 120 measurements."""

import os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_all_weighing_experiments import *
from original_forms import forms
from further_experiments import hadamard

LABELS = {
    "weighing": "Weighing",
    "aggregated AL": "Aggregated AL",
    "k-means bags": "k-means pools",
    "k-means bags, raw inputs": "k-means (unweighted)",
    "Hadamard, at most 40": "Hadamard designs",
    "aggregated AL, given pools": "Aggregated AL (fixed)",
    "PriorBoost": "PriorBoost",
    "random pools": "Random pools",
    "variance reduction": "Variance score",
    "bait": "BAIT",
    "fw": "Frank-Wolfe",
    "random": "Random labels",
    "kmeanspp": "k-means++",
    "lcmd": "LCMD",
    "maxdist": "MaxDist",
    "maxdet": "MaxDet",
    "maxdiag": "MaxDiag",
}

if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "Concrete"
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    sigma = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
    rows = {r["method"]: r["r2"] for f in (bench, forms, hadamard) for r in f(name, seed, sigma)}
    print(f"{name}, split {seed}, sigma {sigma:g}")
    print(f"{'Design':24s}" + "".join(f"{m:>7d}" for m in MARKS))
    for k, label in LABELS.items():
        print(f"{label:24s}" + "".join(f"{v:7.2f}" for v in rows[k]))
