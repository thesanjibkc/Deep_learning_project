"""Patch the 18-slide Team 5 deck for the tuned MLP baseline (2026-11-29). Idempotent; run after deck_polish.py.

The no-history MLP now uses dropout 0.7 (chosen on validation by scripts/mlp_sweep.sh; was 0.1). It reaches 3.668,
tying the temporal networks overall; the CNN-MLP and TCN stay better on high doses (results/final/significance.csv).
  slide 11  title, chart (adds 'MLP, dropout 0.1'), history card now on high doses, notes
  slide 12  weighted Transformer vs MLP: +0.06 overall (a small cost, significant), notes
  slide 13  ablation table: residual MLP row, dropout row (replaces 'Transformer vs MLP'), history row
  slide 18  conclusions: regularization first; weighting costs a little overall
"""
import sys
from pathlib import Path

from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor

ROOT = Path(__file__).resolve().parents[1]
DECK = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "poster" / "Team5_Sanjib_KC_slides.pptx"
prs = Presentation(DECK)
S = lambda n: prs.slides[n - 1]
TEAL, RED, INK = RGBColor(0x24, 0x90, 0x7F), RGBColor(0xC8, 0x55, 0x3D), RGBColor(0x1B, 0x1F, 0x2A)


def shape(slide, name):
    return next(sh for sh in slide.shapes if sh.name == name)


def set_runs(sh, *texts, para=0):
    for r, t in zip(sh.text_frame.paragraphs[para].runs, texts):
        r.text = t


# ---- slide 11: all models, both histories, worst at the top (18-run means)
set_runs(shape(S(11), "Title"), "History helps high doses when read in order")
GRAY, TEALH, LIGHTTEAL, LIGHT, ORANGE, REDH = "9AA3AF", "24907F", "8CC7BC", "F2B880", "E8892B", "C8553D"
rows = [("NAIRAS V3 (physics)", 4.044, GRAY), ("Flat MLP · 24 h", 3.909, REDH), ("Flat MLP · 1 h", 3.874, REDH),
        ("MLP, direct · no history", 3.761, TEALH), ("MLP, dropout 0.1 · no history", 3.740, LIGHTTEAL),
        ("Transformer, direct · 24 h", 3.712, ORANGE), ("Transformer · 1 h", 3.688, LIGHT),
        ("CNN–MLP · 1 h", 3.686, LIGHT), ("Transformer · 24 h", 3.683, ORANGE),
        ("Transformer, direct · 1 h", 3.683, LIGHT), ("TCN · 24 h", 3.679, ORANGE), ("TCN · 1 h", 3.678, LIGHT),
        ("MLP · no history", 3.668, TEALH), ("CNN–MLP · 24 h", 3.667, ORANGE)]
chart = next(sh for sh in S(11).shapes if sh.has_chart).chart
cd = CategoryChartData(number_format="0.000")
cd.categories = [r[0] for r in rows]
cd.add_series("Test RMSE, all flights", [r[1] for r in rows])
chart.replace_data(cd)
for pt, (_, _, col) in zip(chart.plots[0].series[0].points, rows):
    pt.format.fill.solid(); pt.format.fill.fore_color.rgb = RGBColor.from_string(col)
set_runs(shape(S(11), "TextBox 6"),
         "Test RMSE (µSv/h), mean of 18 runs; shorter is better. Light orange: 1-hour history; orange: 24-hour; "
         "teal: no history (MLP, dropout 0.7); red: Flat MLP (history without time order).")
set_runs(shape(S(11), "TextBox 11"), "−0.17")
set_runs(shape(S(11), "TextBox 12"), "µSv/h high-dose error vs the no-history MLP (CNN–MLP, 24 h, 95% CI −0.29 to −0.07); overall a tie")
S(11).notes_slide.notes_text_frame.text = (
    "With strong dropout (0.7, chosen on validation from 20 MLP settings) the no-history MLP reaches 3.668, the same as "
    "the CNN–MLP, TCN and Transformer overall (CNN–MLP 24 h −0.02, 95% CI −0.04 to +0.01). History still helps on high "
    "doses: CNN–MLP −0.17 and TCN −0.15 (24 h), −0.18 and −0.20 (1 h); the Transformer does not. The Flat MLP is worst "
    "among networks: same history, no time order, more parameters. 1-hour and 24-hour windows give the same error.")

# ---- slide 12: weighted Transformer vs MLP overall
set_runs(shape(S(12), "TextBox 14"), "+0.06")
set_runs(shape(S(12), "TextBox 15"), "change in overall error vs the MLP: a small cost")
S(12).notes_slide.notes_text_frame.text = (
    "Left three panels: NAIRAS, the best overall model (CNN–MLP, 24 h) and the weighted Transformer against the measurement, "
    "all on unseen flights. Right: the error grows with the true dose for every model. Weighting high-dose errors four times "
    "(weighted Huber) cuts the high-dose error 19% vs NAIRAS (−0.81 vs the MLP, 95% CI −0.92 to −0.71) at a small cost "
    "overall (+0.06 vs the MLP, 95% CI +0.02 to +0.09; +0.08 vs the unweighted Transformer). All models still "
    "underpredict the highest doses. XGBoost 2025 did not report high-dose error.")

# ---- slide 13: ablation table (8 rows kept; 'Transformer vs MLP' gives way to the dropout row)
t = next(sh for sh in S(13).shapes if sh.has_table).table


def cell(r, c, text, sig=None):
    run = t.rows[r].cells[c].text_frame.paragraphs[0].runs[0]
    run.text = text
    if sig is not None:                      # number cells: bold teal (helps), bold red (hurts), plain (n.s.)
        run.font.bold = sig != "ns"
        run.font.color.rgb = {"good": TEAL, "bad": RED, "ns": INK}[sig]


cell(1, 1, "−0.09", "good"); cell(1, 2, "−0.40", "good")
cell(3, 0, "Stronger dropout in the MLP (0.7 vs 0.1)"); cell(3, 1, "−0.04", "good"); cell(3, 2, "−0.01", "ns")
cell(3, 3, "Helps overall")
cell(4, 1, "−0.02", "ns"); cell(4, 2, "−0.17", "good"); cell(4, 3, "Helps high doses")

# ---- slide 15: occlusion figure (new MLP column) and the altitude range across networks
import os, subprocess, tempfile
from PIL import Image

d = tempfile.mkdtemp()
subprocess.run(["osascript", "-l", "JavaScript", str(ROOT / "scripts/pdf2png.js"),
                str(ROOT / "figures/paper/occlusion_models.pdf"), d, "8"], check=True, capture_output=True)
o = Image.open(os.path.join(d, "page-01.png")).convert("RGB")
crop = ROOT / "figures/poster/occlusion_models_ab.png"
o.crop((0, 0, int(1660 * 8 / 5), o.height)).save(crop)                      # panels (a, b), as deck_add_interpretation.py
old = shape(S(15), "Picture B1")
x, y, w, h = old.left, old.top, old.width, old.height
old._element.getparent().remove(old._element)
pic = S(15).shapes.add_picture(str(crop), x, y, w, h); pic.name = "Picture B1"
set_runs(shape(S(15), "TextBox 8"), "hiding GPS altitude costs +0.60 to +0.80 µSv/h in every network except the Flat MLP")

# ---- slide 18: conclusions
set_runs(shape(S(18), "TextBox 9"), "Regularize first")
set_runs(shape(S(18), "TextBox 10"), "With strong dropout a no-history MLP tied them overall; history helped on high doses.")
set_runs(shape(S(18), "TextBox 13"), "Weighting high doses cut their error by 19% vs NAIRAS at a small overall cost.")

prs.save(DECK)
print("patched", DECK)
