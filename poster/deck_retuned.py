"""Patch the 18-slide Team 5 deck for the retuned temporal networks (2026-11-29). Idempotent; run after deck_mlp_tuned.py.

Dropout was chosen on validation for every network (MLP, Flat MLP, CNN-MLP, TCN 0.7; Transformers 0.5).
With equal tuning every temporal network beats the MLP overall (-0.03 to -0.04) and the CNN-MLP/TCN on high doses
(-0.19 to -0.24); best overall TCN 1 h 3.637 (-10.1%). Numbers: results/final/significance.csv, README.
  slide 10  settings line: dropout chosen on validation for every network
  slide 11  title, chart (14 bars, +-1 SD error bars over 18 runs), cards, caption, notes
  slide 12  weighted Transformer: 89% -> 72% underpredicted, +0.05 vs MLP, notes
  slide 13  ablation table: residual Transformer, history row (TCN), structure, window, weighting
  slide 18  conclusions
"""
import copy
import sys
from pathlib import Path

from lxml import etree
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_LABEL_POSITION
from pptx.oxml.ns import qn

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


def replace_in_runs(slide, old, new):
    """Replace text inside whichever run holds it (keeps that run's formatting)."""
    for sh in slide.shapes:
        if sh.has_text_frame:
            for p in sh.text_frame.paragraphs:
                for r in p.runs:
                    if old in r.text:
                        r.text = r.text.replace(old, new)


# ---- slide 10: how settings were chosen
replace_in_runs(S(10), "Settings chosen on validation only (one split).",
                "Settings chosen on validation only; dropout tuned for every network.")

# ---- slide 11: all models, both histories (18-run mean and SD), worst at the top
set_runs(shape(S(11), "Title"), "Read in order, history beats no history")
GRAY, TEALH, LIGHTTEAL, LIGHT, ORANGE, REDH = "9AA3AF", "24907F", "8CC7BC", "F2B880", "E8892B", "C8553D"
rows = [("NAIRAS V3 (physics)", 4.044, 0.040, GRAY), ("Flat MLP · 24 h", 3.873, 0.046, REDH), ("Flat MLP · 1 h", 3.800, 0.025, REDH),
        ("MLP, direct · no history", 3.761, 0.044, TEALH), ("MLP, dropout 0.1 · no history", 3.740, 0.044, LIGHTTEAL),
        ("Transformer, direct · 24 h", 3.682, 0.055, ORANGE), ("MLP · no history", 3.668, 0.042, TEALH),
        ("Transformer · 1 h", 3.668, 0.038, LIGHT), ("Transformer · 24 h", 3.664, 0.041, ORANGE),
        ("Transformer, direct · 1 h", 3.652, 0.032, LIGHT), ("CNN–MLP · 1 h", 3.649, 0.037, LIGHT),
        ("CNN–MLP · 24 h", 3.640, 0.050, ORANGE), ("TCN · 24 h", 3.638, 0.038, ORANGE), ("TCN · 1 h", 3.637, 0.042, LIGHT)]
chart = next(sh for sh in S(11).shapes if sh.has_chart).chart
cd = CategoryChartData(number_format="0.000")
cd.categories = [r[0] for r in rows]
cd.add_series("Test RMSE, all flights", [r[1] for r in rows])
chart.replace_data(cd)
ser = chart.plots[0].series[0]
for pt, r in zip(ser.points, rows):
    pt.format.fill.solid(); pt.format.fill.fore_color.rgb = RGBColor.from_string(r[3])
dl = chart.plots[0].data_labels                       # values at the bar base, so the error bars stay clear
dl.position = XL_LABEL_POSITION.INSIDE_BASE
dl.font.color.rgb = INK; dl.font.bold = True

# error bars: +-1 standard deviation over the 18 runs (custom values)
C = "http://schemas.openxmlformats.org/drawingml/2006/chart"
A_ = "http://schemas.openxmlformats.org/drawingml/2006/main"
s_el = ser._element
for old in s_el.findall(qn("c:errBars")):
    s_el.remove(old)


def numlit(vals):
    nl = etree.SubElement(etree.Element("x"), qn("c:numLit"))
    etree.SubElement(nl, qn("c:formatCode")).text = "0.000"
    etree.SubElement(nl, qn("c:ptCount")).set("val", str(len(vals)))
    for i, v in enumerate(vals):
        pt = etree.SubElement(nl, qn("c:pt")); pt.set("idx", str(i))
        etree.SubElement(pt, qn("c:v")).text = f"{v:.3f}"
    return nl


eb = etree.Element(qn("c:errBars"))
etree.SubElement(eb, qn("c:errBarType")).set("val", "both")
etree.SubElement(eb, qn("c:errValType")).set("val", "cust")
etree.SubElement(eb, qn("c:noEndCap")).set("val", "0")
for tag in ("c:plus", "c:minus"):
    etree.SubElement(eb, qn(tag)).append(numlit([r[2] for r in rows]))
sp = etree.SubElement(eb, qn("c:spPr"))
ln = etree.SubElement(sp, f"{{{A_}}}ln"); ln.set("w", "15875")
fill = etree.SubElement(ln, f"{{{A_}}}solidFill"); etree.SubElement(fill, f"{{{A_}}}srgbClr").set("val", "1B1F2A")
s_el.find(qn("c:cat")).addprevious(eb)

set_runs(shape(S(11), "TextBox 6"),
         "Test RMSE (µSv/h), mean of 18 runs; whiskers ±1 SD (runs differ mostly by split; slide 13 tests models on the same "
         "flights). Light orange 1 h, orange 24 h, teal no history, red Flat MLP. Dropout tuned for every network.")
set_runs(shape(S(11), "TextBox 8"), "−10.1%")
set_runs(shape(S(11), "TextBox 9"), "error vs NAIRAS for the best model, TCN with 1 h history")
set_runs(shape(S(11), "TextBox 11"), "−0.24")
set_runs(shape(S(11), "TextBox 12"), "µSv/h high-dose error vs the no-history MLP (TCN, 24 h, 95% CI −0.32 to −0.15); −0.04 overall")
set_runs(shape(S(11), "TextBox 14"), "3.64")
set_runs(shape(S(11), "TextBox 15"), "close to the 2025 static XGBoost (3.671); different data, so no claim of a win")
S(11).notes_slide.notes_text_frame.text = (
    "Dropout was chosen on validation for every network (MLP, Flat MLP, CNN–MLP, TCN 0.7; Transformers 0.5). With equal "
    "tuning every temporal network beats the no-history MLP overall (−0.03 to −0.04, all 95% intervals exclude zero) and "
    "the CNN–MLP and TCN beat it on high doses (−0.19 to −0.24). Best overall: TCN, 1 h, 3.637 (−10.1% vs NAIRAS). "
    "Whiskers are ±1 SD over 18 runs; most of that spread comes from which partition is the test set, so the paired "
    "flight bootstrap on slide 13 is the right test. The Flat MLP is worst: same history, no time order, more parameters.")

# ---- slide 12: weighted Transformer
set_runs(shape(S(12), "TextBox 11"), "89% → 72%")
set_runs(shape(S(12), "TextBox 14"), "+0.05")
S(12).notes_slide.notes_text_frame.text = (
    "Left three panels: NAIRAS, the best overall model (TCN, 1 h) and the weighted Transformer against the measurement, "
    "all on unseen flights. Right: the error grows with the true dose for every model. Weighting high-dose errors four "
    "times (weighted Huber) cuts the high-dose error 19% vs NAIRAS (−0.79 vs the MLP, 95% CI −0.90 to −0.69) at a small "
    "cost overall (+0.05 vs the MLP; +0.09 vs the unweighted Transformer). All models still underpredict the highest "
    "doses. XGBoost 2025 did not report high-dose error.")

# ---- slide 13: ablation table (8 rows)
t = next(sh for sh in S(13).shapes if sh.has_table).table


def cell(r, c, text, sig=None):
    run = t.rows[r].cells[c].text_frame.paragraphs[0].runs[0]
    run.text = text
    if sig is not None:
        run.font.bold = sig != "ns"
        run.font.color.rgb = {"good": TEAL, "bad": RED, "ns": INK}[sig]


cell(1, 1, "−0.09", "good"); cell(1, 2, "−0.40", "good"); cell(1, 3, "Helps")
cell(2, 1, "−0.02", "ns"); cell(2, 2, "−0.07", "ns"); cell(2, 3, "Not significant")
cell(3, 0, "Tune dropout on validation (MLP: 0.7 vs 0.1)"); cell(3, 1, "−0.04", "good"); cell(3, 2, "−0.01", "ns"); cell(3, 3, "Helps overall")
cell(4, 0, "Add 24 h history (TCN vs MLP, equal tuning)"); cell(4, 1, "−0.04", "good"); cell(4, 2, "−0.24", "good"); cell(4, 3, "Helps")
cell(5, 1, "−0.24", "good"); cell(5, 2, "−0.44", "good"); cell(5, 3, "Helps most")
cell(6, 0, "Longer window (24 h vs 1 h TCN)"); cell(6, 1, "0.00", "ns"); cell(6, 2, "−0.01", "ns"); cell(6, 3, "No difference")
cell(7, 1, "+0.09", "bad"); cell(7, 2, "−0.62", "good"); cell(7, 3, "Trade-off")

# ================= analysis-dependent slides (after scripts/run_analysis.sh) =================
import io
import json
import os
import subprocess
import tempfile

from PIL import Image
from pptx.util import Pt


def render(pdf, scale=8):
    d = tempfile.mkdtemp()
    subprocess.run(["osascript", "-l", "JavaScript", str(ROOT / "scripts/pdf2png.js"), str(pdf), d, str(scale)],
                   check=True, capture_output=True)
    return Image.open(os.path.join(d, "page-01.png")).convert("RGB")


def swap_picture(slide, name, path):
    """Replace a picture's image, keeping its position and size (same aspect ratio checked)."""
    old = shape(slide, name)
    w, h = Image.open(path).size; ow, oh = Image.open(io.BytesIO(old.image.blob)).size
    assert abs(w / h - ow / oh) < 0.01, (path, w / h, ow / oh)
    x, y, cx, cy = old.left, old.top, old.width, old.height
    tree = old._element.getparent(); pos = list(tree).index(old._element)
    tree.remove(old._element)
    new = slide.shapes.add_picture(str(path), x, y, cx, cy); new.name = name
    tree.remove(new._element); tree.insert(pos, new._element)          # keep the original layer (z-order)


# slide 9: beam width = real attention of the retrained 24-hour Transformer at its best epoch (P1/P2, scripts/track_training.py)
trk = json.load(open(ROOT / "poster/animation/tracking.json"))
best = trk["best_epoch_transformer"]; att = trk["transformer"]["attention_storm_flight"][best]
beams = [sh for sh in S(9).shapes if sh.shape_type == 9]
assert len(beams) == 24
lo, hi_ = min(att), max(att)
for ln, a in zip(beams, att):
    ln.line.width = Pt(0.5 + 7 * max(0.0, (a - lo) / (hi_ - lo)))
replace_in_runs(S(9), "(epoch 8)", f"(epoch {best})")
for e in range(0, 40):
    replace_in_runs(S(9), f"(epoch {e})", f"(epoch {best})")

# slide 14: inputs (crops of figures/paper/features.pdf, as in deck_add_interpretation.py) and cards
K = 8 / 5
OUT = ROOT / "figures/poster"
f = render(ROOT / "figures/paper/features.pdf")
f.crop((0, 0, int(904 * K), f.height)).save(OUT / "inputs_shuffle.png")
c = f.crop((int(1536 * K), 0, f.width, f.height))
c.paste((255, 255, 255), (0, int(0.70 * c.height), int(14 * K), int(0.82 * c.height)))
c.save(OUT / "inputs_history.png")
swap_picture(S(14), "Picture A1", OUT / "inputs_shuffle.png")
swap_picture(S(14), "Picture A2", OUT / "inputs_history.png")
set_runs(shape(S(14), "TextBox 7"), "+0.47")
set_runs(shape(S(14), "TextBox 8"), "µSv/h error when altitude is shuffled; shielding +0.42 (+0.63 on high-dose flights)")
set_runs(shape(S(14), "TextBox 10"), "+0.21")
set_runs(shape(S(14), "TextBox 14"), "the one history that adds beyond its current value (+0.03 of the +0.033 from all histories)")

# slide 15: occlusion of every network (crop of figures/paper/occlusion_models.pdf) and cards
o = render(ROOT / "figures/paper/occlusion_models.pdf")
o.crop((0, 0, int(1660 * K), o.height)).save(OUT / "occlusion_models_ab.png")
swap_picture(S(15), "Picture B1", OUT / "occlusion_models_ab.png")
set_runs(shape(S(15), "TextBox 8"), "hiding GPS altitude costs +0.61 to +0.90 µSv/h in every network except the Flat MLP")
set_runs(shape(S(15), "TextBox 10"), "≤ 0.05")
set_runs(shape(S(15), "TextBox 14"), "the only network tied to the last time step (+0.10 µSv/h when it is hidden)")

# slide 16: training dynamics figure and text
swap_picture(S(16), "Picture 5", ROOT / "figures/results/T1_training_evolution.png")
set_runs(shape(S(16), "TextBox 6"), "Flat MLP: ", "even weights; training error falls, validation stalls.", para=2)

# slide 17: remaining error figure and cards
swap_picture(S(17), "Picture 5", ROOT / "figures/results/E1_why_error.png")
set_runs(shape(S(17), "TextBox 10"), "85%")
set_runs(shape(S(17), "TextBox 13"), "15% → 4%")

# ---- slide 18: conclusions
set_runs(shape(S(18), "TextBox 7"),
         "With the same inputs, learning NAIRAS's correction beat learning the dose for the MLP; for the Transformer, a tie.")
set_runs(shape(S(18), "TextBox 10"), "Tuning dropout helped every network; with equal tuning, history read in order wins.")

prs.save(DECK)
print("patched", DECK)
