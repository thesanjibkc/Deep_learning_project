"""Summarize the MLP architecture sweep (scripts/mlp_sweep.sh) against the original MLP (128-64, dropout 0.1).

Selection uses validation RMSE only; test RMSE is reported for the chosen settings.
Writes results/mlp_sweep/summary.csv.
"""
import glob
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def runs(folder, tag):
    rows = []
    for f in glob.glob(str(ROOT / folder / "rot*_seed*" / "metrics.csv")):
        df = pd.read_csv(f); df = df[df.model == "MLP (residual)"]
        run = Path(f).parent.name
        g = df.set_index("set")
        rows.append({"tag": tag, "run": run, "val": g.loc["val", "rmse_all"], "test": g.loc["test", "rmse_all"],
                     "test_high": g.loc["test", "rmse_high"], "params": int(g.loc["test", "params"]),
                     "best_epoch": g.loc["test", "best_epoch"]})
    return pd.DataFrame(rows)


all_ = [runs("results/basic_d0.1", "h128-64_d0.1 (original)")]
for d in sorted(glob.glob(str(ROOT / "results/mlp_sweep/h*"))):
    all_.append(runs(Path(d).relative_to(ROOT), Path(d).name))
df = pd.concat(all_)
base = df[df.tag.str.contains("original")].set_index("run")
out = []
for tag, g in df.groupby("tag"):
    if len(g) < 18:
        print(f"skip {tag}: {len(g)} runs"); continue
    g = g.set_index("run").loc[base.index]
    dv, dt, dh = g.val - base.val, g.test - base.test, g.test_high - base.test_high
    out.append({"setting": tag, "params": g.params.iloc[0], "val": g.val.mean(), "test": g.test.mean(),
                "test_sd": g.test.std(), "test_high": g.test_high.mean(),
                "d_val": dv.mean(), "d_test": dt.mean(), "d_test_se": dt.std() / np.sqrt(len(dt)),
                "d_high": dh.mean(), "test_better_runs": int((dt < 0).sum()), "epoch": g.best_epoch.median()})
s = pd.DataFrame(out).sort_values("val")
s.to_csv(ROOT / "results/mlp_sweep/summary.csv", index=False)
pd.set_option("display.width", 200)
print(s.round(3).to_string(index=False))
