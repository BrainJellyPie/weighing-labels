#!/usr/bin/env bash
# Runs all experiments. The results are written to OUT, one JSON file for each dataset and condition.
# Usage: PY=python OUT=folder ./run_experiments.sh
set -e
PY=${PY:-python}
mkdir -p "${OUT:-results}"
OUT=$(cd "${OUT:-results}" && pwd)
export OUT
cd "$(dirname "$0")/code"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

# comparison of designs and limits
$PY run_all_weighing_experiments.py bench ceiling limit
$PY original_forms.py
$PY limit_full_covariance.py

# noise models, variants, imperfect measurements, other models
$PY run_all_weighing_experiments.py laws ablation collapse singles stress
$PY simplest_design.py
$PY noise_calibration.py
$PY run_learners_map_modes.py map modes learners

# light, cells, people and libraries prepared from pooled cells
OUT=$OUT/applications $PY applications.py light people
$PY pooled_libraries.py

# further comparisons
$PY further_experiments.py known matched exclusive hadamard light_masks cells_once people_once stress_other_rules laws_near_one singles_random_maxdet singles_other_rules
