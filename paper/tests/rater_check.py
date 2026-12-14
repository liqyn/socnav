"""Change in r from removing the comparison, per long-session rater ("lower for 9 of 11").

    python paper/tests/rater_check.py   (from the repo root)

Reads the ablation predictions: fresh ones after fit.sh and score.py, otherwise the saved ones.
"""
import os

import numpy as np
import pandas as pd

from common import r

FRESH = "paper/tests/run/lesion_predictions.csv"
A = pd.read_csv(FRESH if os.path.exists(FRESH) else "paper/tests/saved/lesion_predictions.csv", dtype={"rater": str})
SIX = ["src1", "src2", "src3", "src4", "src5", "src6"]


def change(L, rater):
    """The rater's no-comparison change in r, averaged over environments where they gave 10 or more ratings."""
    num = den = 0
    for sp in SIX:
        G = L[(L.split == sp) & (L.rater == rater)]
        if len(G) < 10:
            continue
        d = r(G.no_comparison, G.label, more_than=2) - r(G.final, G.label, more_than=2)
        if not np.isnan(d):
            num += len(G) * d
            den += len(G)
    return num / den if den else np.nan


for fit in ["per_rater", "group_only"]:
    for subset in ["all", "arrived"]:
        L = A[(A.fit == fit) & (A.grp == "long") & A.split.isin(SIX)]
        if subset == "arrived":
            L = L[L.ok]
        ch = np.array([change(L, x) for x in sorted(L.rater.unique())])
        print(f"{fit} {subset}: no-comparison change for each rater {np.round(ch, 3)}  "
              f"negative for {int(np.sum(ch < 0))} of {int(np.sum(~np.isnan(ch)))}")
