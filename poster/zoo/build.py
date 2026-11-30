"""Rebuild index.html from template.html + zoo_data.json (data inlined, so the page works offline)."""
import json
from pathlib import Path
here = Path(__file__).parent
data = json.load(open(here / "zoo_data.json"))
sweep = json.load(open(here / "sweep_meta.json"))      # MLP sweep table; weights stay in sweep.json (fetched on demand)
html = (here / "template.html").read_text().replace("/*DATA*/", json.dumps(data, separators=(",", ":")))
(here / "index.html").write_text(html.replace("/*SWEEP*/", json.dumps(sweep, separators=(",", ":"))))
print("built", here / "index.html")
