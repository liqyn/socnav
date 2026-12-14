"""Ablation table. Held-out r and log density of every variant, and its change from the full model.

    python paper/tests/score.py   (from the repo root)

Uses fresh fits in paper/tests/run/out/ once fit.sh main has run every one, otherwise the saved predictions in
paper/tests/saved/.
"""
import os

import numpy as np
import pandas as pd

from common import r

SIX = ["src1", "src2", "src3", "src4", "src5", "src6"]
ORDER = ["src4", "src1", "src2", "src3", "src5", "src6", "half"]
FITS = ["per_rater", "group_only"]
SUBSETS = ["all runs", "arrived only"]
VARIANTS = {
    "final": "Final model",
    "no_comparison": "No comparison (rel = 0)",
    "crowding_instead": "Crowd leniency instead of comparison",
    "comparison_plus_crowding": "Final + crowd leniency",
    "no_hindsight": "No hindsight",
    "no_urgency": "No urgency",
    "no_hindsight_no_urgency": "No hindsight, no urgency",
    "arrival_only": "Arrival only",
}


def load_fresh(run):
    """One row per held-out rating, with every variant's prediction, from the fits in run/out/."""
    R = pd.read_csv("results/inputs/ratings.csv", usecols=["idx", "group", "reached", "rater_group", "rater"],
                    dtype={"rater": str}, low_memory=False)
    scene = R.drop_duplicates("idx").set_index("idx")
    rater_group = R.drop_duplicates("rater").set_index("rater").rater_group
    rows = []
    for sp in ORDER:
        for fit in FITS:
            D = None
            for v in VARIANTS:
                p = pd.read_csv(f"{run}/out/{v}_{fit}_{sp}/heldout/predictions.csv", dtype={"rater": str})
                if D is None:
                    D = p[["rater", "idx", "label"]].copy()
                assert (D.idx.values == p.idx.values).all()
                D[v] = p.pred.values
                D[v + "_lpd"] = p.lpd.values
            D["scene"] = scene.group.reindex(D.idx).values
            D["ok"] = scene.reached.reindex(D.idx).values == 1
            D["grp"] = rater_group.reindex(D.rater).values
            D["split"] = sp
            D["fit"] = fit
            rows.append(D)
    return pd.concat(rows, ignore_index=True)


RUN = "paper/tests/run"
NEEDED = [f"{RUN}/out/{v}_{fit}_{sp}/heldout/predictions.csv" for sp in ORDER for fit in FITS for v in VARIANTS]
if all(os.path.exists(f) for f in NEEDED):
    A = load_fresh(RUN)
    OUT = RUN
    A.to_csv(f"{OUT}/lesion_predictions.csv", index=False)
else:
    A = pd.read_csv("paper/tests/saved/lesion_predictions.csv", dtype={"rater": str})
    OUT = "paper/tests/saved"

# r and mean log density per split and variant; "mean6" weights src1-6 by their number of ratings
out = []
for fit in FITS:
    for subset in SUBSETS:
        L = A[(A.fit == fit) & (A.grp == "long")]
        if subset == "arrived only":
            L = L[L.ok]
        per = {sp: L[L.split == sp] for sp in ORDER}
        n = {sp: len(per[sp]) for sp in SIX}
        s = {}
        for sp in ORDER:
            for v in VARIANTS:
                s[sp, v, "r"] = r(per[sp][v], per[sp].label, more_than=2)
                s[sp, v, "lpd"] = per[sp][v + "_lpd"].mean()
        for v in VARIANTS:
            for m in ["r", "lpd"]:
                s["mean6", v, m] = np.nansum([n[sp] * s[sp, v, m] for sp in SIX]) / sum(n.values())
        for sp in ORDER + ["mean6"]:
            for v in VARIANTS:
                for m in ["r", "lpd"]:
                    out.append(dict(fit=fit, subset=subset, split=sp, variant=v, metric=m, value=s[sp, v, m],
                                    diff_vs_final=s[sp, v, m] - s[sp, "final", m],
                                    n=len(per[sp]) if sp != "mean6" else sum(n.values())))
O = pd.DataFrame(out)
O.to_csv(f"{OUT}/lesion_table.csv", index=False)

for fit in FITS:
    for subset in SUBSETS:
        for m in ["r", "lpd"]:
            T = O[(O.fit == fit) & (O.subset == subset) & (O.metric == m)]
            what = "held-out r" if m == "r" else "mean log predictive density"
            print(f"\n=== {'per-rater' if fit == 'per_rater' else 'group only'}, long raters, {subset}, {what} "
                  f"(value; difference from the final model) ===")
            for v, label in VARIANTS.items():
                line = f"{label:38s}"
                for sp in ORDER + ["mean6"]:
                    x = T[(T.split == sp) & (T.variant == v)].iloc[0]
                    line += f" | {sp}: {x.value:+.3f}" + ("" if v == "final" else f" ({x.diff_vs_final:+.3f})")
                print(line)
