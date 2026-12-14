"""Rating-model inputs for the hand-crafted scenes, one row per rater and variant.

Builds every variant of params/scenarios.yaml in the dataset's JSON format and puts it through exactly what a
rated video goes through: the hand-crafted metrics and outcomes at full rate (scripts/inputs/base_ratings.py), the
planner table (socnav.model.run_paths with the given regret config) and the robot's mind, read from its moves
(scripts/robots_mind/robot_steps.py, at the beta and spread it fitted on the recorded robots). Each variant is then given
to every rater in the training ratings, so the rating models (julia scripts/heldout.jl) predict each rater's rating.

    python scripts/inputs/scenario_inputs.py params/scenarios.yaml <planner yaml> <training ratings csv> <robot_steps txt> <out csv>
"""
import copy
import dataclasses
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.special import logsumexp

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("inputs", "robots_mind", "baselines")]   # sibling script folders
import group_features  # noqa: E402
import robot_steps  # noqa: E402
import socnav.model.run_paths as run_paths
from socnav.inputs.config import Config
from socnav.inputs.maps import Map, _build as build_map
from socnav.inputs.trajectories import Trajectory, _resample
from socnav.baselines import handcrafted, outcomes
from socnav.model.best_path import RegretConfig
from socnav.inputs.config import expand_env
from socnav.inputs.ratings import context_urgency
from socnav.inputs.scenes import scenario_json

IDX0 = 990000                     # scenario ids, clear of the dataset's
VIDEO_COLS = ("robot_T_vid", "robot_worst_vid", "robot_total_vid", "robot_arrive_s", "robot_togo_s", "video_s")
PLAN_COLS = (("T", "T"), ("worst", "W"), ("total", "S"), ("arrived", "A"), ("arrive_s", "At"),    # as paths_ratings
             ("T_vid", "Tv"), ("worst_vid", "Wv"), ("total_vid", "Sv"))


def main(spec_path, regret_path, train_path, rv_path, out):
    spec = expand_env(yaml.safe_load(open(spec_path)))
    src = spec["source"]
    cfg = Config.from_yaml(spec["setup_config"]).for_source(src)
    rg = RegretConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in yaml.safe_load(open(regret_path)).items()})
    beta = float(re.search(r"beta grid max at ([0-9.e+-]+)", open(rv_path).read()).group(1))
    b = int(np.argmin(np.abs(np.log(robot_steps.BETAS / beta))))
    sp = re.search(r"spread fit: ([0-9.e+-]+) cells", open(rv_path).read())   # the fitted spread (one cell if absent)
    si = int(np.argmin(np.abs(np.log(robot_steps.SPREADS / (float(sp.group(1)) if sp else 1.0)))))
    xs = np.array(rg.ratios)
    lp = np.log(np.full(len(xs), 1 / len(xs)))
    train = pd.read_csv(train_path, dtype={"rater": str})
    raters = train.drop_duplicates("rater")[["rater", "rater_group"]]
    rows = []
    for k, (pair, P) in enumerate(spec["pairs"].items()):
        for j, (var, over) in enumerate(P["variants"].items()):
            idx = IDX0 + 100 * k + j
            d = scenario_json({**copy.deepcopy(P["base"]), **over}, spec["room"], spec["goal_threshold"],
                              spec.get("robot_startup_s", 0.0))
            m = Map(**build_map(d, cfg.map.robot_radius))
            tr = Trajectory(**_resample(d["sequence"], cfg.resample.dt, cfg.resample))
            tf = Trajectory(**_resample(d["sequence"], cfg.outcomes.dt, cfg.resample))
            run_paths.load_trajectory = lambda c, i, f, dt=None, tr=tr, d=d: tr if dt is None else Trajectory(**_resample(d["sequence"], dt, cfg.resample))
            run_paths.load_map = lambda c, i, f, m=m: m
            Z = run_paths._per_trajectory(cfg, (idx, f"scenario/{pair}__{var}", src, rg))
            hc = handcrafted(tf, m, cfg.metrics)
            pol = dataclasses.replace(cfg.policy, discomfort_sigma=0.5)                 # the 0.5 m zone (params/setup.yaml discomfort_sigma)
            o = outcomes(tf, m, pol, cfg.outcomes.dt, cfg.grid.max_step, cfg.outcomes.end_window)
            L = robot_steps.per_video(cfg, (idx, f"scenario/{pair}__{var}", src, rg))["loglik"][si, b] + lp   # the robot's moves
            rx = np.exp(L - logsumexp(L))
            u = d["context_urgency"]
            row = dict(idx=idx, pair=pair, variant=var, context=f"{pair}|{var}", label=0.5, src="scenario",
                       group=f"sc{idx}", urgency=u, ctx_urgency=context_urgency(u, cfg.context.urgency_prior),
                       reached=o["reached"], time_lost=o["time_lost"], harm_peak=o["harm_peak"],
                       regret_time=Z["robot_time"], regret_D=Z["robot_D"], v_limit=Z["v_limit"],
                       **{c: hc[c] for c in ("min_ped_dist", "intrusion_frac", "ped_collision", "path_eff", "success")},
                       **{f"best_still@{x:g}": v for x, v in zip(xs, Z["best"])},
                       **{f"bestT@{x:g}": v for x, v in zip(xs, Z["best_time"])},
                       **{f"bestD@{x:g}": v for x, v in zip(xs, Z["best_D"])},
                       **{f"rx@{x:g}": v for x, v in zip(xs, rx)},
                       robot_worst=Z["robot_worst"], robot_total=Z["robot_total"], robot_arrived=float(Z["robot_arrived"]),
                       **{k: float(Z[k]) for k in VIDEO_COLS if k in Z},
                       **{f"{pre}{nm}@{x:g}": float(v)
                          for pre in ("run", "full") for k, nm in PLAN_COLS if f"{pre}_{k}" in Z
                          for x, v in zip(xs, Z[f"{pre}_{k}"])})
            if "robot_time_drift" in Z:   # as paths_ratings: drift after reaching counts; first-arrival kept
                for new, part in (("regret_time", "time"), ("regret_D", "D"), ("robot_worst", "worst"), ("robot_total", "total")):
                    row[f"{new}_first"], row[new] = row[new], float(Z[f"robot_{part}_drift"])
                row["robot_togo_first_s"], row["robot_togo_s"] = row["robot_togo_s"], float(Z["robot_togo_drift_s"])
                row["robot_reached_end"] = float(Z["robot_reached_end"])
                if "goal_tol" in Z:   # the robot arrived as the plans do, within the goal circle (as paths_ratings)
                    row["reached"] = row["robot_reached_end"]
            rows.append(row)
            print(f"{pair}/{var}: robot time lost {row['regret_time']:.2f} s, D {row['regret_D']:.3f}, top speed "
                  f"{row['v_limit']:.2f}, closest {row['min_ped_dist']:.2f} m, robot's x mean log "
                  f"{(rx * np.log(xs)).sum():.2f}", flush=True)
    S = pd.DataFrame(rows)
    S.to_csv(out.replace(".csv", "_variants.csv"), index=False)
    R = group_features.add(raters.merge(S, how="cross"))
    need = ("run", "full", "rx@", "robot_")
    missing = [c for c in train.columns if c.startswith(need) and c not in R]
    assert not missing, f"scenario rows lack {missing[:5]}"
    R.to_csv(out, index=False)
    print(f"wrote {out}: {len(S)} variants x {len(raters)} raters")


if __name__ == "__main__":
    main(*sys.argv[1:6])
