"""Is the tuned MLP really better, and does it change the 'history helps' result?

Same method as src/final_stats.py (3-seed ensembles per assignment, paired flight bootstrap, 1000 draws),
for the MLP chosen by scripts/mlp_sweep.sh (validation RMSE). Does not touch results/final/.
Usage: python3 scripts/mlp_sweep_stats.py h128-64_d0.3     -> results/mlp_sweep/significance_<tag>.csv
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TAG = sys.argv[1]
sys.argv = sys.argv[:1]
import os
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "src"))
src = (ROOT / "src/final_stats.py").read_text()
head = src.split("rm = lambda")[0].replace('OUT = Path("results/final")', 'OUT = Path("results/mlp_sweep")')
body = "rm = lambda" + src.split("rm = lambda")[1].split("tests = [")[0]
body = body.replace('E.to_csv(OUT / "ensemble.csv", index=False)', 'E.to_csv(OUT / f"ensemble_{TAG}.csv", index=False)')
ns = {"__name__": "mlp_sweep_stats", "TAG": TAG, "__file__": str(ROOT / "src/final_stats.py")}
exec(head, ns)
ns["MODELS"]["MLP tuned (no history)"] = (f"results/mlp_sweep/{TAG}", "MLP_residual")
exec(body, ns)
tests = [("MLP tuned (no history)", "MLP (no history)"), ("MLP tuned (no history)", "NAIRAS V3"),
         ("CNN–MLP, 24 h", "MLP tuned (no history)"), ("TCN, 24 h", "MLP tuned (no history)"),
         ("Transformer, 24 h", "MLP tuned (no history)"), ("Transformer, 1 h", "MLP tuned (no history)"),
         ("Transformer + high-dose weight, 1 h", "MLP tuned (no history)")]
S = pd.DataFrame([ns["compare"](m, r, g) for m, r in tests for g in ("all", "high")])
S.to_csv(ROOT / f"results/mlp_sweep/significance_{TAG}.csv", index=False)
print("\nPaired flight bootstrap: RMSE(model) - RMSE(reference), averaged over 6 assignments")
print(S.round(3).to_string(index=False))
