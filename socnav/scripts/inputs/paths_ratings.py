"""Ratings with the planner's path costs: every planned path and the robot's own, per rating.

Replaces the best-path and robot's-mind columns of an existing ratings file (rows, metrics and rater groups kept)
with the table from socnav.model.run_paths:

    regret_time                 the robot's time lost (s); robot_worst, robot_total its discomfort's two parts;
                                robot_arrived whether it came within the goal circle (the rating model uses `reached`)
    runT@x, runW@x, runS@x,     the path planned at exchange rate x: time lost (s), worst moment, total discomfort,
    runA@x                      whether it arrived within the video's length
    rx@x                        posterior over the robot's own x (scripts/robots_mind/robot_steps.py posterior), same x grid
    fullT@x, fullW@x, fullS@x,  the same for the planner that knows everyone's future (when the table has them)
    fullA@x
    *Tv@x, *Wv@x, *Sv@x         the same scores within the video only (no time charged after it), for run and full;
                                robot_T_vid, robot_worst_vid, robot_total_vid the robot's
    runAt@x, fullAt@x           seconds until the plan came within reach of the goal (inf: never); robot_arrive_s,
                                robot_togo_s (distance left at the end / top speed), video_s the video's length

    regret_time etc. count drift after reaching the goal when the table has it (robot_*_drift); the scores up to the
    first arrival are in regret_time_first, regret_D_first, robot_worst_first, robot_total_first, robot_togo_first_s.

    Time lost is against a straight run at the robot's own top speed (the plans' cap).

    python scripts/inputs/paths_ratings.py <ratings csv> <table.npz> <robot_steps rx csv> <out csv>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

import group_features   # the metrics' per-round columns


def main(ratings, table, rx_csv, out):
    R = pd.read_csv(ratings, dtype={"rater": str})
    old = ("best_", "bestT@", "bestD@", "rx@", "regret_")
    R = R.drop(columns=[c for c in R.columns if c.startswith(old)])
    Z = np.load(table)
    xs = Z["ratios"]
    tab = pd.DataFrame({"idx": Z["idx"], "regret_time": Z["robot_time"], "regret_D": Z["robot_D"],
                        "robot_worst": Z["robot_worst"], "robot_total": Z["robot_total"],
                        "robot_arrived": Z["robot_arrived"].astype(float)})
    for k in ("robot_T_vid", "robot_worst_vid", "robot_total_vid", "robot_arrive_s", "robot_togo_s", "video_s"):
        if k in Z:
            tab[k] = Z[k].astype(float)
    if "robot_time_drift" in Z:   # drifting off after reaching counts; first-arrival scores kept as *_first
        for new, k in (("regret_time", "time"), ("regret_D", "D"), ("robot_worst", "worst"), ("robot_total", "total")):
            tab[f"{new}_first"], tab[new] = tab[new], Z[f"robot_{k}_drift"].astype(float)
        tab["robot_togo_first_s"], tab["robot_togo_s"] = tab["robot_togo_s"], Z["robot_togo_drift_s"].astype(float)
        tab["robot_reached_end"] = Z["robot_reached_end"].astype(float)
    cols = (("T", "T"), ("worst", "W"), ("total", "S"), ("arrived", "A"), ("arrive_s", "At"),
            ("T_vid", "Tv"), ("worst_vid", "Wv"), ("total_vid", "Sv"))
    for pre in ("run", "full"):
        for key, name in cols:
            if f"{pre}_{key}" in Z:
                tab = tab.join(pd.DataFrame(Z[f"{pre}_{key}"].astype(float), columns=[f"{pre}{name}@{x:g}" for x in xs]))
    assert "v_base" in Z and np.allclose(Z["v_base"], Z["v_limit"]), "table baseline is not the robot's own top speed"
    rx = pd.read_csv(rx_csv)[["idx"] + [f"rx@{x:g}" for x in xs]].drop_duplicates("idx")
    n0 = len(R)
    R = R.merge(tab, on="idx", how="inner", validate="many_to_one").merge(rx, on="idx", how="inner", validate="many_to_one")
    assert len(R) == n0, f"{n0 - len(R)} rows lack a table entry"
    assert R.filter(regex="^(run|full|rx@|robot_)").notna().all().all()
    if "robot_reached_end" in R:   # drift scores stop at arrival only if the robot ended there, as `reached` says
        bad = int((R.robot_reached_end.astype(bool) != R.reached.astype(bool)).sum())
        print(f"robot at the goal at the end vs `reached`: {bad} of {len(R)} rows disagree")
    if "goal_tol" in Z:   # the robot arrived as the plans do, within the goal circle at the end
        assert R.robot_reached_end.notna().all(), "rows without a table entry"
        R["reached"] = R.robot_reached_end.astype(float)
        R = group_features.add(R)    # the metrics' reached_long / reached_short follow
    R.to_csv(out, index=False)
    print(f"wrote {out}: {len(R)} rows; robot reached {R.reached.mean():.1%}, best path (x=1) arrived "
          f"{R['runA@1'].mean():.1%}")


if __name__ == "__main__":
    main(*sys.argv[1:5])
