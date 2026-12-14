"""Seed noise: held-out r of the main ablation fits refitted with other MCMC seeds.

    python paper/tests/seeds.py   (from the repo root, after make_configs.py and fit.sh main)

Refits are named e.g. final_seed1_group_only_src4. Also prints the no-comparison effect in each seed.
"""
import os

import numpy as np
import pandas as pd

from common import r

SIX = ["src1", "src2", "src3", "src4", "src5", "src6"]
R = pd.read_csv("results/inputs/ratings.csv", usecols=["rater", "rater_group"], dtype={"rater": str}, low_memory=False)
rater_group = R.drop_duplicates("rater").set_index("rater").rater_group


def load(v, seed, fit, sp):
    """Long-session held-out predictions of one fit (None if not fitted)."""
    name = f"{v}{'' if seed == 0 else '_seed' + str(seed)}_{fit}_{sp}"
    f = f"paper/tests/run/out/{name}/heldout/predictions.csv"
    if not os.path.exists(f):
        return None
    p = pd.read_csv(f, dtype={"rater": str})
    return p[rater_group.reindex(p.rater).values == "long"]


def scores(v, seed, fit):
    """r per split, and r and log density averaged over src1-6 weighted by ratings (None if a split is missing)."""
    rs, lpd, n = {}, {}, {}
    for sp in SIX + ["half"]:
        p = load(v, seed, fit, sp)
        if p is None:
            return None
        rs[sp], lpd[sp], n[sp] = r(p.pred, p.label), p.lpd.mean(), len(p)
    w = [n[s] for s in SIX]
    return dict(**rs, mean6=np.average([rs[s] for s in SIX], weights=w),
                lpd6=np.average([lpd[s] for s in SIX], weights=w))


RUNS = [("group_only", [0, 1, 2], ["final", "no_comparison", "no_hindsight_no_urgency", "no_hindsight"]),
        ("per_rater", [0, 1], ["final", "no_comparison", "no_hindsight_no_urgency"])]
for fit, seeds, variants in RUNS:
    print(f"\n=== {fit}: held-out r, long raters, by seed ===")
    tab = {(v, sd): s for v in variants for sd in seeds if (s := scores(v, sd, fit)) is not None}
    if not tab:
        print("no fits found")
        continue
    T = pd.DataFrame(tab).T
    print(T.round(4).to_string())
    print("spread across seeds (max - min) per variant:")
    print(T.groupby(level=0).agg(lambda x: x.max() - x.min()).round(4).to_string())
    for v in variants[1:]:
        same = [T.loc[(v, sd), "mean6"] - T.loc[("final", sd), "mean6"]
                for sd in seeds if (v, sd) in T.index and ("final", sd) in T.index]
        cross = [T.loc[(v, a), "mean6"] - T.loc[("final", b), "mean6"]
                 for a in seeds for b in seeds if (v, a) in T.index and ("final", b) in T.index]
        if cross:
            print(f"  {v} - final, weighted mean r: same-seed {np.round(same, 4)}; "
                  f"all seed pairings range [{min(cross):+.4f}, {max(cross):+.4f}]")
