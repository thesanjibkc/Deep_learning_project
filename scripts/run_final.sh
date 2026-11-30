#!/usr/bin/env bash
# Final runs with the settings chosen on validation: width 16 and weight decay 0.01 (rotation 123), then dropout
# (scripts/temporal_dropout_sweep.sh, seed 42, all assignments): 0.7 for Flat MLP, CNN-MLP, TCN; 0.5 for the Transformers.
# All 6 rotations x 3 seeds x both cadences. (Dropout-0.3 runs: results/temporal_final_d0.3, *_weighted_d0.3.)
# Extra: residual Transformer with weighted Huber loss (x4 for A > 15).
set -u
cd "$(dirname "$0")/.."
for s in 42 1 2; do
  for c in 1H 5M; do
    for r in 123 132 213 231 312 321; do
      echo "== $c rot $r seed $s"
      python3 train_temporal.py --cadence "$c" --rotation "$r" --seed "$s" \
        --width 16 --dropout 0.7 --wd 0.01 --models FlatMLP,CNN-MLP,TCN --tag _final 2>&1 | grep -E " val |rror"
      python3 train_temporal.py --cadence "$c" --rotation "$r" --seed "$s" \
        --width 16 --dropout 0.5 --wd 0.01 --models Transformer,Transformer-direct --tag _final_trf 2>&1 | grep -E " val |rror"
      python3 train_temporal.py --cadence "$c" --rotation "$r" --seed "$s" \
        --width 16 --dropout 0.5 --wd 0.01 --models Transformer --loss huber --hiw 4 \
        --tag _final_weighted 2>&1 | grep -E " val |rror"
    done
  done
done
python3 scripts/merge_final.py results/temporal_final results/temporal_final_trf results/temporal_final   # adds the Transformers to each run folder
echo DONE
