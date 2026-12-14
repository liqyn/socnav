"""Writes the demo's held-out table. Table 1 (results/heldout/final_table.csv) in the page's format:
per split and rater group, r of ours, ours + robot's mind, the Paper metrics and the GRU, per-rater and group only.

    python paper/replay/heldout_table.py results/heldout/final_table.csv docs/heldout_groups.json   (from the repo root)
"""
import json
import sys

import pandas as pd

T = pd.read_csv(sys.argv[1])
KEYS = {"Ours": "ours", "Ours + robot's mind": "mind", "Paper metrics": "metrics_rs", "GRU (raters / groups)": "gru"}
out = {}
for (sp, g), d in T.groupby(["split", "group"]):
    row = {KEYS[m] + ("" if f == "per-rater" else "_free"): float(r) for m, f, r in zip(d.model, d.fit, d.r) if m in KEYS}
    row["n"] = int(d[d.model == "Ours"].n.iloc[0])   # the test ratings (the GRU misses two in src4 and half)
    out.setdefault(sp, {})[g] = row
json.dump(out, open(sys.argv[2], "w"), indent=1)
print("wrote", sys.argv[2], len(out), "splits")
