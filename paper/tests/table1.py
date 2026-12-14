"""Recomputes every r in Table 1 (results/heldout/final_table.csv) from the saved held-out predictions.

    python paper/tests/table1.py   (from the repo root)

"mean of six" is r averaged over src1-6, weighted by each source's number of ratings from that group.
"""
import numpy as np
import pandas as pd

H = "results/heldout"
P = pd.read_csv(f"{H}/predictions_by_rating.csv", dtype={"rater": str}, low_memory=False)
G = pd.read_csv(f"{H}/predictions_gru.csv").query("in_table")
T = pd.read_csv(f"{H}/final_table.csv")
COLS = {"Ours": "ours", "Ours + robot's mind": "ours_mind", "Paper metrics": "paper_metrics"}
SIX = ["src1", "src2", "src3", "src4", "src5", "src6"]


def r_n(d, col):
    """r between column col and the ratings, and the number of ratings."""
    d = d[[col, "label"]].dropna()
    if len(d) <= 2:
        return np.nan, 0
    return np.corrcoef(d[col], d.label)[0, 1], len(d)


def cell(split, group, model, fit):
    """(r, n) of one table cell."""
    if split == "mean of six":
        rn = [cell(s, group, model, fit) for s in SIX]
        rn = [(x, n) for x, n in rn if not np.isnan(x)]
        n = sum(n for _, n in rn)
        return sum(x * k for x, k in rn) / n, n
    if model.startswith("GRU"):
        version = "raters" if fit == "per-rater" else "groups"
        d = G[(G.split == split) & (G.version == version)]
        col = "pred"
    else:
        d = P[P.split == split]
        col = f"{COLS[model]}_{'per_rater' if fit == 'per-rater' else 'group_only'}"
    if group != "all":
        d = d[d.group == group]
    return r_n(d, col)


bad = 0
for t in T.itertuples():
    r, n = cell(t.split, t.group, t.model, t.fit)
    same = abs(r - t.r) < 1e-6 or (np.isnan(r) and np.isnan(t.r))
    if not same:
        bad += 1
        print(f"{t.split} {t.group} {t.model} {t.fit}: table {t.r:.4f}, recomputed {r:.4f}")
print(f"{len(T) - bad} of {len(T)} cells match")
