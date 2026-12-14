"""Splits and fit configs for every refit behind paper/tests.

    python paper/tests/make_configs.py   (from the repo root)

Writes into paper/tests/run/, one set per fit.sh run:
    main     splits/ and yaml/: the ablations and the crowding test, 8 variants x per-rater/group-only x 7 splits,
             plus 77 refits with other MCMC seeds (seeds.py)
    other    other_splits/ and other_yaml/: the other rater group, a left-out rater, and new clips
    scenes   yaml_scenes/: the final model on all ratings, scored on the hand-crafted scenes, with seeds 0-3 (rhat.py)
             and once without the comparison
Every config is the final model (results/heldout/fits/ours_per_rater.yaml, or results/scenes/fits/ for the scenes)
with switches that already exist in value_model.jl.
"""
import os
import re

import numpy as np
import pandas as pd

from common import config, final_model

RUN = os.path.abspath("paper/tests/run")
SIX = ["src1", "src2", "src3", "src4", "src5", "src6"]
SPLITS = SIX + ["half"]
t, FULL, GO = final_model()


# main: ablations and crowding, on the 7 held-out splits
VARIANTS = {
    "final": lambda b: b,
    "no_comparison": lambda b: b + ", rel_fixed: 0.0",
    "crowding_instead": lambda b: b + ", rel_fixed: 0.0, crowd: crowd_direct",
    "comparison_plus_crowding": lambda b: b + ", crowd: crowd_direct",
    "no_hindsight": lambda b: b.replace("hindsight: true", "hindsight: false"),
    "no_urgency": lambda b: b.replace("context: true", "context: false"),
    "no_hindsight_no_urgency": lambda b: b.replace("hindsight: true", "hindsight: false").replace("context: true", "context: false"),
}
ARRIVAL = "[reached_long, reached_short, round_short]"
SEEDS = {"group_only": ([1, 2], {"final", "no_comparison", "no_hindsight_no_urgency", "no_hindsight"}),
         "per_rater": ([1], {"final", "no_comparison", "no_hindsight_no_urgency"})}


def model_line(v, fit, base):
    if v != "arrival_only":
        return f"  m: {{{VARIANTS[v](base)}}}"
    if fit == "per_rater":   # Beta regression on arrival only
        return f"  m: {{features: {ARRIVAL}, rater_slopes: true}}"
    return f"  m: {{features: {ARRIVAL}, rater_slopes: false, rater_leniency: false}}"


def main_set():
    os.makedirs(f"{RUN}/splits", exist_ok=True)
    os.makedirs(f"{RUN}/yaml", exist_ok=True)
    # crowding: the worst-moment discomfort on the fastest planned path
    R = pd.read_csv("results/inputs/ratings.csv", dtype={"rater": str}, low_memory=False)
    R = pd.concat([R, R["runW@0.01"].rename("crowd_direct")], axis=1)
    half = {int(i) for i in open("results/inputs/src4_half_train_ids.txt").read().split()}
    for sp in SPLITS:
        test = (R.src == "src4") & ~R.idx.isin(half) if sp == "half" else R.src == sp
        R[~test].to_csv(f"{RUN}/splits/{sp}_train.csv", index=False)
        R[test].to_csv(f"{RUN}/splits/{sp}_test.csv", index=False)

    def write(name, m, sp, seed=0):
        y = config(t, f"{RUN}/splits/{sp}_train.csv", f"{RUN}/out", m, name, seed)
        open(f"{RUN}/yaml/{name}.yaml", "w").write(y)

    for sp in SPLITS:
        for v in list(VARIANTS) + ["arrival_only"]:
            for fit, base in [("per_rater", FULL), ("group_only", GO)]:
                m = model_line(v, fit, base)
                write(f"{v}_{fit}_{sp}", m, sp)
                seeds, refit = SEEDS[fit]
                if v in refit:
                    for sd in seeds:
                        write(f"{v}_seed{sd}_{fit}_{sp}", m, sp, sd)
    print(len(os.listdir(f"{RUN}/yaml")), "configs in", f"{RUN}/yaml")


# other: other rater group, left-out rater, new clips
def other_set():
    splits, yamls = f"{RUN}/other_splits", f"{RUN}/other_yaml"
    os.makedirs(splits, exist_ok=True)
    os.makedirs(yamls, exist_ok=True)
    A = pd.read_csv("results/inputs/ratings.csv", dtype={"rater": str}, low_memory=False)
    L, S = A[A.rater_group == "long"], A[A.rater_group == "short"]
    names = []

    def emit(name, train, test, per_rater=False):
        """Write one split and its config, if both sides have enough ratings."""
        if len(train) < 30 or len(test) < 5:
            return
        train.to_csv(f"{splits}/{name}_train.csv", index=False)
        test.to_csv(f"{splits}/{name}_test.csv", index=False)
        m = "  m: {" + (FULL if per_rater else GO) + "}"
        open(f"{yamls}/{name}.yaml", "w").write(config(t, f"{splits}/{name}_train.csv", f"{RUN}/out", m, name))
        names.append(name)

    raters = sorted(L.rater.unique())
    rid = {x: f"rater{i + 1:02d}" for i, x in enumerate(raters)}
    pd.Series(rid).to_csv(f"{splits}/rater_ids.csv")

    # train on one rater group, predict the other; test raters are relabelled as the trained group, so its values are used
    for sp in SIX:
        tt = S[S.src == sp].copy()
        tt["rater_group"] = "long"
        emit(f"long_to_short_{sp}", L[L.src != sp], tt)
        tt = L[L.src == sp].copy()
        tt["rater_group"] = "short"
        emit(f"short_to_long_{sp}", S[S.src != sp], tt)
        emit(f"short_only_{sp}", S[S.src != sp], S[S.src == sp])
        emit(f"long_only_{sp}", L[L.src != sp], L[L.src == sp])

    # each long-session rater left out in turn
    for x in raters:
        emit(f"leave_out_{rid[x]}", L[L.rater != x], L[L.rater == x])

    # new clips: 5 folds by scene
    scenes = sorted(L.group.unique())
    fold = dict(zip(scenes, np.random.default_rng(0).integers(0, 5, len(scenes))))
    L = L.assign(fold=L.group.map(fold))
    for k in range(5):
        train, test = L[L.fold != k].drop(columns="fold"), L[L.fold == k].drop(columns="fold")
        emit(f"new_clips_group_only_fold{k}", train, test)
        emit(f"new_clips_per_rater_fold{k}", train, test, per_rater=True)

    open(f"{RUN}/other_names.txt", "w").write("\n".join(names) + "\n")
    print(len(names), "configs in", yamls)


# scenes: all ratings, scored on the hand-crafted scenes
def scenes_set():
    yamls = f"{RUN}/yaml_scenes"
    os.makedirs(yamls, exist_ok=True)
    ratings = os.path.abspath("results/inputs/ratings_all.csv")
    for fit, model in (("per_rater", "ours_per_rater"), ("group_only", "ours_group_only")):
        ts = open(f"results/scenes/fits/ours_{fit}.yaml").read()
        spec = re.search(rf"^  {model}: \{{(.*)\}}$", ts, re.M).group(1)
        for v, s, seeds in (("final", spec, (0, 1, 2, 3)), ("no_comparison", spec + ", rel_fixed: 0.0", (0,))):
            for sd in seeds:
                name = f"{v}_{fit}_seed{sd}"
                y = config(ts, ratings, f"{RUN}/out_scenes", f"  {model}: {{{s}}}", name, sd)
                open(f"{yamls}/{name}.yaml", "w").write(y)
    print(len(os.listdir(yamls)), "configs in", yamls)


main_set()
other_set()
scenes_set()
