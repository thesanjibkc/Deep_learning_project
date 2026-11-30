"""Merge two sets of temporal runs into one folder per run (results/<dest>/<cadence>/rot*_seed*).

  python3 scripts/merge_final.py SRC_A SRC_B DEST
SRC_A gives the Flat MLP, CNN-MLP and TCN (and NAIRAS rows); SRC_B gives the Transformer and the direct Transformer.
Copies weights (.pt) and predictions (.npy), and merges metrics.csv and histories.json.
"""
import json
import shutil
import sys
from pathlib import Path

import pandas as pd

A, B, D = (Path(x) for x in sys.argv[1:4])
TRF = ("Transformer_residual", "Transformer_direct")
n = 0
for cad in ("1H", "5M"):
    for ra in sorted((A / cad).glob("rot*_seed*")):
        rb, rd = B / cad / ra.name, D / cad / ra.name
        rd.mkdir(parents=True, exist_ok=True)
        if ra.resolve() != rd.resolve():
            for f in ra.iterdir():
                if f.suffix in (".pt", ".npy") and not f.stem.replace("pred_", "").startswith(TRF):
                    shutil.copy2(f, rd / f.name)
        for f in rb.iterdir():
            if f.suffix in (".pt", ".npy") and f.stem.replace("pred_", "").startswith(TRF):
                shutil.copy2(f, rd / f.name)
        ma, mb = pd.read_csv(ra / "metrics.csv"), pd.read_csv(rb / "metrics.csv")
        ma = ma[~ma.model.str.startswith("Transformer")]
        mb = mb[mb.model.str.startswith("Transformer")]
        pd.concat([ma, mb]).to_csv(rd / "metrics.csv", index=False)
        ha, hb = json.load(open(ra / "histories.json")), json.load(open(rb / "histories.json"))
        h = {k: v for k, v in ha.items() if not k.startswith("Transformer")}
        h.update({k: v for k, v in hb.items() if k.startswith("Transformer")})
        json.dump(h, open(rd / "histories.json", "w"))
        n += 1
print("merged", n, "runs into", D)
