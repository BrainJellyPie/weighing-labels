# Weighing: learning from sums of labels

Code of the experiments on weighing, a method that measures the sum of the labels of similar examples in place of one label at a time.

One measurement of a pool returns the sum of the labels of its members plus noise,

    z = sum(y_i) + e,    Var(e) = sigma^2 k^(2 alpha),    k = number of examples in the pool.

Weighing selects pools of similar examples, measures the sum of the labels in each pool and learns from the sums with a Gaussian process.

## Installation

```
pip install -r requirements.txt
git clone https://github.com/dholzmueller/bmdal_reg code/third_party/bmdal_reg
git -C code/third_party/bmdal_reg checkout 08c28e1
```

The package `bmdal_reg` provides seven of the rules that select single labels. A C compiler is needed, because `lml.c` is compiled at first use.

## One dataset

```
python code/run_one_dataset.py Concrete 20 1.0
```

The arguments are the dataset, the number of the random split and the noise level sigma. The script prints the accuracy of weighing and of the comparison methods by the number of measurements.

## All experiments

```
OUT=results ./run_experiments.sh
```

Each experiment writes one JSON file for each dataset and condition to the folder `OUT`. Finished files are kept, and an interrupted run continues where it stopped.

## Data

The repository contains no data. The scripts download the public datasets at first use to `code/data`, or to the folder in the environment variable `WEIGHING_DATA`. The addresses are in `data.py`, `applications.py` and `pooled_libraries.py`.

## Files

| File in `code/` | Content |
|---|---|
| `weigh_core.py`, `lml.c` | Gaussian process that learns from sums, scores, selection of pools |
| `designs.py`, `original_forms.py`, `simplest_design.py` | weighing, its variants and the comparison methods |
| `limits.py`, `limit_full_covariance.py` | limits for single labels and for sums, worth of a sum, critical exponent |
| `data.py` | the 36 datasets and their public addresses |
| `run_one_dataset.py` | comparison of all designs on one dataset |
| `run_all_weighing_experiments.py`, `further_experiments.py` | comparison of designs, limits, noise models, variants, imperfect measurements |
| `noise_calibration.py` | noise model estimated from repeated measurements |
| `applications.py`, `pooled_libraries.py` | light, cells, people, libraries prepared from pooled cells |
| `learners.py`, `run_learners_map_modes.py` | other models, California, patterns of the function |

The code uses short names for some terms of the paper. `bags` are pools, `law` is the noise model, `seed` is the number of the random split, and `sig` is sigma.
