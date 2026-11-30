#!/usr/bin/env bash
# Fairness check (2026-11-29): the MLP got a dropout search (up to 0.7); the temporal networks were only run at 0.3.
# Seed 42, all 6 assignments, both histories, dropout 0.5 and 0.7 (0.3 = results/temporal_final). Select on validation.
set -u
cd "$(dirname "$0")/.."
for p in 0.5 0.7; do for c in 1H 5M; do for r in 123 132 213 231 312 321; do
  python3 train_temporal.py --cadence "$c" --rotation "$r" --seed 42 --width 16 --dropout $p --wd 0.01 \
    --models FlatMLP,CNN-MLP,TCN,Transformer --tag _drop$p > /dev/null 2>&1 || echo "FAIL $p $c $r"
done; echo "done dropout $p $c"; done; done
echo SWEEP_DONE
# ---- step 2: full 18 runs for the dropout chosen on validation (seed 42 step above):
# Flat MLP, CNN-MLP, TCN -> 0.7 ; Transformer (residual, direct, weighted) -> 0.5
for s in 1 2; do for c in 1H 5M; do for r in 123 132 213 231 312 321; do
  python3 train_temporal.py --cadence "$c" --rotation "$r" --seed $s --width 16 --dropout 0.7 --wd 0.01 \
    --models FlatMLP,CNN-MLP,TCN --tag _drop0.7 > /dev/null 2>&1 || echo "FAIL 0.7 $c $r $s"
done; done; done; echo "done 0.7 seeds 1,2"
for s in 42 1 2; do for c in 1H 5M; do for r in 123 132 213 231 312 321; do
  if [ "$s" = 42 ]; then M=Transformer-direct; else M=Transformer,Transformer-direct; fi
  python3 train_temporal.py --cadence "$c" --rotation "$r" --seed $s --width 16 --dropout 0.5 --wd 0.01 \
    --models $M --tag _drop0.5 > /dev/null 2>&1 || echo "FAIL 0.5 $c $r $s"
  python3 train_temporal.py --cadence "$c" --rotation "$r" --seed $s --width 16 --dropout 0.5 --wd 0.01 \
    --models Transformer --loss huber --hiw 4 --tag _drop0.5_weighted > /dev/null 2>&1 || echo "FAIL w $c $r $s"
done; done; done; echo "done 0.5 Transformers"
echo FULL_DONE
