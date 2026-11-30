"""Export the 20 MLPs of the architecture sweep for the Model Zoo's sweep explorer.

Same flight, split and seed as scripts/export_model_zoo.py (9 Sept 2017 G-IV flight, rotation 231, seed 42).
Writes
  poster/zoo/sweep_meta.json  small: every setting's 18-run validation/test RMSE (results/mlp_sweep/summary.csv),
                              inlined into the page by poster/zoo/build.py so the table shows at once
  poster/zoo/sweep.json       large: the trained weights (float16, base64) and the standardized inputs along the
                              flight, fetched by the page only when someone opens the explorer
"""
import base64
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from data import load, split, Scaler, DATA, PARTS

ROT, SEED = "231", 42
d = load("1H"); A, N = d["A"], d["N"]
tr, va, te = (f"P{c}" for c in ROT); m = split(d, tr, va, te)
t_all = pd.to_datetime(pd.Series(d["time"]))

# ---- the race flight, selected exactly as in export_model_zoo.py
veh = []
for p in PARTS:
    for line in (DATA / "1H" / f"ARMAS_TIMESERIES_1H_20132023_{p}.json").open():
        if line.strip():
            veh.append(json.loads(line)["Vehicle_ID"])
veh = np.array(veh)
storm_i = int(np.where(t_all.dt.strftime("%Y-%m-%d %H:%M") == "2017-09-09 06:24")[0][0])
same = np.where((veh == veh[storm_i]) & (t_all.dt.strftime("%Y-%m-%d").values == "2017-09-09"))[0]
same = same[np.argsort(t_all.iloc[same].values)]
secs = t_all.iloc[same].values.astype("datetime64[s]").astype(np.int64)
seg_id = np.concatenate([[0], np.cumsum(np.diff(secs) > 600)])
flight = same[seg_id == seg_id[list(same).index(storm_i)]]
step = max(1, len(flight) // 160); sel = np.arange(0, len(flight), step); fl = flight[sel]

xb = d["current"]; s_b = Scaler().fit(xb[m["train"]]); Xb = s_b(xb).astype(np.float32)
y = A - N; mu, sd = float(y[m["train"]].mean()), float(y[m["train"]].std())

summary = pd.read_csv(ROOT / "results/mlp_sweep/summary.csv")


def parse(tag):
    h, *rest = tag.split(" ")[0].split("_")
    hidden = [int(x) for x in h[1:].split("-")]
    drop = float(rest[0][1:])
    wd = float(rest[1][2:]) if len(rest) > 1 else 1e-4
    return hidden, drop, wd


def forward(sdict, x):
    """(Linear, ReLU, Dropout)* then Linear, with float16-rounded weights as the page uses them."""
    keys = sorted({k.rsplit(".", 1)[0] for k in sdict}, key=lambda k: int(k.split(".")[1]))
    h = x
    for i, k in enumerate(keys):
        W = sdict[k + ".weight"].astype(np.float16).astype(np.float32); b = sdict[k + ".bias"].astype(np.float16).astype(np.float32)
        h = h @ W.T + b
        if i < len(keys) - 1:
            h = np.maximum(h, 0)
    return h[:, 0]


models, meta = [], []
rm = lambda e: float(np.sqrt(np.mean(e ** 2)))
for _, r in summary.iterrows():
    tag = r["setting"]; original = "original" in tag
    folder = ROOT / ("results/basic_d0.1" if original else f"results/mlp_sweep/{tag}") / f"rot{ROT}_seed{SEED}"
    sdict = {k: v.numpy() for k, v in torch.load(folder / "MLP_(residual).pt", map_location="cpu").items()}
    hidden, drop, wd = parse(tag)
    pred_full = N[flight] + forward(sdict, Xb[flight]) * sd + mu
    pred_line = N[fl] + forward(sdict, Xb[fl]) * sd + mu
    saved = np.load(folder / "pred_MLP_residual.npy")[flight]
    key = tag.split(" ")[0]
    info = {"key": key, "hidden": hidden, "dropout": drop, "wd": wd, "params": int(r["params"]),
            "val": round(float(r["val"]), 4), "test": round(float(r["test"]), 4), "test_sd": round(float(r["test_sd"]), 4),
            "high": round(float(r["test_high"]), 4), "epoch": float(r["epoch"]),
            "flight": round(rm(pred_full - A[flight]), 3), "chosen": key == "h128-64_d0.7", "original": original}
    meta.append(info)
    models.append({"key": key, "line": np.round(pred_line, 3).tolist(),
                   "w": {k: {"s": list(v.shape), "b": base64.b64encode(v.astype("<f2").tobytes()).decode()} for k, v in sdict.items()}})
    print(f"{key:22s} params {info['params']:7d}  val {info['val']:.3f}  test {info['test']:.3f}  flight {info['flight']:.2f}"
          f"  |float16 - saved| max {np.abs(pred_full - saved).max():.4f}")

out = ROOT / "poster/zoo"
json.dump({"rows": meta, "n": int(len(summary))}, open(out / "sweep_meta.json", "w"), separators=(",", ":"))
json.dump({"xb": np.round(Xb[fl], 4).tolist(), "N": np.round(N[fl], 3).tolist(), "ymu": round(mu, 5), "ysd": round(sd, 5),
           "models": models}, open(out / "sweep.json", "w"), separators=(",", ":"))
print("wrote", out / "sweep.json", (out / "sweep.json").stat().st_size // 1024, "KB;", len(models), "models;", len(fl), "points")
