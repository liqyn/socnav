"""Hand-crafted metrics with their own weights per survey round: each metric split into one column per rater_group
(the metric for that group's raters, 0 for the others), plus an indicator of the short round for its own baseline.
The linear model then fits one weight per metric per round, as the planner rater fits its weights per round.

    python scripts/inputs/group_features.py <ratings csv in> <ratings csv out>
"""
import sys

import pandas as pd

METRICS = ["min_ped_dist", "intrusion_frac", "path_eff", "ped_collision", "reached"]


def add(R: pd.DataFrame) -> pd.DataFrame:
    for g in ("long", "short"):
        on = (R.rater_group == g).astype(float)
        for c in METRICS:
            R[f"{c}_{g}"] = R[c] * on
    R["round_short"] = (R.rater_group == "short").astype(float)
    return R


if __name__ == "__main__":
    add(pd.read_csv(sys.argv[1], dtype={"rater": str})).to_csv(sys.argv[2], index=False)
