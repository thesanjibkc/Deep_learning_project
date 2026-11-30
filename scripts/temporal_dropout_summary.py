"""Compare temporal networks at dropout 0.3 (results/temporal_final), 0.5 and 0.7 (results/temporal_drop0.5|0.7).

Seed 42 runs only (6 assignments per history), so this is the selection step: decide on VALIDATION RMSE,
report test RMSE only for information. Usage: python3 scripts/temporal_dropout_summary.py [seeds, e.g. 42 or 42,1,2]
Writes results/temporal_dropout_summary.csv.
"""
import glob
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SEEDS = [int(s) for s in (sys.argv[1] if len(sys.argv) > 1 else "42").split(",")]
DIRS = {0.3: "results/temporal_final", 0.5: "results/temporal_drop0.5", 0.7: "results/temporal_drop0.7"}
rows = []
for p, d in DIRS.items():
    for c, hist in (("5M", "1 h"), ("1H", "24 h")):
        for s in SEEDS:
            for f in glob.glob(str(ROOT / d / c / f"rot*_seed{s}" / "metrics.csv")):
                m = pd.read_csv(f)
                m = m[m.model.str.endswith("(residual)")]
                for model, g in m.groupby("model"):
                    g = g.set_index("set")
                    rows.append({"dropout": p, "history": hist, "model": model.replace(" (residual)", ""),
                                 "run": Path(f).parent.name, "val": g.loc["val", "rmse_all"], "val_high": g.loc["val", "rmse_high"],
                                 "test": g.loc["test", "rmse_all"], "test_high": g.loc["test", "rmse_high"]})
df = pd.DataFrame(rows)
summ = (df.groupby(["model", "history", "dropout"])
          .agg(runs=("val", "size"), val=("val", "mean"), val_high=("val_high", "mean"), test=("test", "mean"),
               test_high=("test_high", "mean")).reset_index())
summ.to_csv(ROOT / "results/temporal_dropout_summary.csv", index=False)
pd.set_option("display.width", 200)
for (model, hist), g in summ.groupby(["model", "history"]):
    best = g.loc[g.val.idxmin(), "dropout"]
    print(f"\n{model}, {hist}: best on validation = dropout {best}")
    print(g.drop(columns=["model", "history"]).round(3).to_string(index=False))
