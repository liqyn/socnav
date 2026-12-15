"""One row per rating, before the planner columns are added.

One row per modelled rating (data section of params/setup.yaml). Per video, measured at full rate (outcomes.dt):
    harm, harm_peak, harm_end, time_lost, reached   what happened, with the measured 0.5 m zone (baselines/outcomes.py)
    min_ped_dist, intrusion_frac, ped_collision,    the hand-crafted metrics (baselines/outcomes.py)
    success, path_eff, duration
Per rating:
    ctx_urgency                                     the urgency the stated context calls for (inputs/ratings.py)
    rater_group                                     survey round, long or short
    <metric>_long, <metric>_short, round_short      the metrics split per round (group_features.py)
Videos whose robot track still jumps after cleaning are dropped (Trajectory.robot_jumps).

    python scripts/inputs/base_ratings.py params/setup.yaml <out csv>
"""
import sys

import pandas as pd

import group_features
from socnav.inputs import load_map, load_trajectory
from socnav.inputs.maps import robot_radius
from socnav.inputs.trajectories import raw_json
from socnav.inputs.common import config_from_argv, modelled_ratings, parallel_map
from socnav.inputs.ratings import context_urgency, rater_groups
from socnav.baselines import handcrafted, outcomes


def per_video(cfg, item):
    idx, file, src = item
    c = cfg.for_source(src)
    tr, m = load_trajectory(c, idx, file, c.outcomes.dt), load_map(c, idx, file)
    o = outcomes(tr, m, c.policy, c.outcomes.dt, c.grid.max_step, c.outcomes.end_window)
    return {**handcrafted(tr, m, c.metrics, robot_radius(raw_json(c, file), c.map.robot_radius)), **o, "jumps": tr.robot_jumps > 0}


def main():
    out = sys.argv.pop(2)                    # the rest is the config and overrides
    cfg = config_from_argv()
    R = modelled_ratings(cfg)
    T = R.drop_duplicates("idx")
    rows = {}

    def done(i, row):
        rows[T.idx.iloc[i]] = row
        if len(rows) % 200 == 0 or len(rows) == len(T):
            print(f"{len(rows)}/{len(T)} videos", flush=True)
    parallel_map(cfg, per_video, zip(T.idx, T.file, T.src), done)

    V = pd.DataFrame.from_dict(rows, orient="index")
    R = R.join(V, on="idx")
    R["ctx_urgency"] = [context_urgency(u, cfg.context.urgency_prior) for u in R.urgency]
    R["rater_group"] = rater_groups(R.rater)
    print(f"dropping {R.jumps.sum()} ratings of {V.jumps.sum()} videos with robot jumps", flush=True)
    R = group_features.add(R[~R.jumps].drop(columns="jumps"))
    R.to_csv(out, index=False)
    print(R.groupby("src").size().to_string())
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
