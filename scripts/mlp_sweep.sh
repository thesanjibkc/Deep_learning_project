#!/bin/bash
# MLP architecture sweep (residual, no history): width, depth, dropout, weight decay.
# 18 runs per setting (6 assignments x seeds 42, 1, 2); pick on validation RMSE only.
# Results: results/mlp_sweep/<tag>/rot*_seed*/metrics.csv ; summary: python3 scripts/mlp_sweep_summary.py
set -e
cd "$(dirname "$0")/.."
run() {  # tag hidden dropout wd
  for s in 42 1 2; do for r in 123 132 213 231 312 321; do
    python3 train_basic.py --rotation $r --seed $s --hidden $2 --dropout $3 --wd $4 --residual-only \
      --out results/mlp_sweep/$1 > /dev/null
  done; done; echo "done $1"
}
run h64-32_d0.1        64,32        0.1 1e-4
run h256-128_d0.1      256,128      0.1 1e-4
run h512-256_d0.1      512,256      0.1 1e-4
run h128-64-32_d0.1    128,64,32    0.1 1e-4
run h256-128-64_d0.1   256,128,64   0.1 1e-4
run h128-64_d0.0       128,64       0.0 1e-4
run h128-64_d0.3       128,64       0.3 1e-4
run h256-128_d0.3      256,128      0.3 1e-4
run h512-256_d0.3      512,256      0.3 1e-4
run h256-128-64_d0.3   256,128,64   0.3 1e-4
run h128-64_d0.1_wd1e-2 128,64      0.1 1e-2
run h256-128_d0.2      256,128      0.2 1e-4
# round 2: dropout 0.3 won round 1 at the edge of the grid, so extend it
run h128-64_d0.4       128,64       0.4 1e-4
run h128-64_d0.5       128,64       0.5 1e-4
run h64-32_d0.3        64,32        0.3 1e-4
run h256-128-64_d0.4   256,128,64   0.4 1e-4
# round 3: dropout 0.5 won round 2, again at the edge
run h128-64_d0.6       128,64       0.6 1e-4
run h128-64_d0.7       128,64       0.7 1e-4
run h256-128_d0.5      256,128      0.5 1e-4
