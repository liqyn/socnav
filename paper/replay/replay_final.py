"""Builds the demo's data files (replay.json, best_paths.json, fitted.json) from the final planner and the final scene fits:
the recorded episodes (picked by hand) and every hand-crafted scene of params/scenarios.yaml,
each with the plan the knowledge-limited planner makes at every exchange rate x (run_paths with keep_paths), the
robot's own time and discomfort, what the robot seems to value (the robot_steps posterior over x, the rx@ columns),
and, for the scenes, each model's predicted rating for the long-session raters and the pair's gap.

    python ../paper/replay/replay_final.py params/scenarios.yaml params/planner.yaml <scenes dir> <out dir>

<scenes dir> holds ratings_all.csv and scenes.csv (scenario_inputs.py), page/gru_scenes.csv
(scripts/baselines/gru_scenes.py, the all-ratings GRU) and page/heldout/ (final_all_<split>.csv: the per-rater held-out predictions;
gru_<split>.json: the GRU's test predictions). The scene predictions come from SCEN_GO; the sweeps and the drawn plans' values (w, penalty) from SCEN, as the page's
rater slider (it needs the per-rater spread).
"""
import copy
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

import socnav.model.run_paths as run_paths
from replay_scene import FPS, scene
from socnav.inputs.config import Config
from socnav.inputs.maps import Map, _build as build_map
from socnav.inputs.trajectories import Trajectory, _resample, raw_json
from socnav.model.limited_knowledge import limited_path, hindsight_table, steps
from socnav.model.lattice import hex_lattice
from socnav.model.best_path import RegretConfig, path_xy, score_full
from socnav.inputs.config import expand_env
from socnav.inputs.scenes import scenario_json

IDX0 = 990000                       # as scripts/inputs/scenario_inputs.py
RECORDED = [("Close pass that people liked", 1824), ("Close pass that people disliked", 2241),   # picked by hand
            ("Never got there", 3345), ("Typical episode 1", 264), ("Typical episode 2", 330),
            ("Typical episode 3", 1133), ("Typical episode 4", 3341)]
METRICS = "paper_metrics_per_rater"   # the Paper metrics (their Table III) with per-rater slopes
OURS = "ours_per_rater"           # the final model: rater-only, limited + hindsight
MIND = "ours_robot_mind_per_rater"
SCEN = "scenes_per_rater"           # the per-rater scene fit on all ratings: its value sweeps
SCEN_GO = "scenes_group_only"       # the group-only scene fit (no rater IDs): the scene predictions and fitted values
SCEN_PM = "scenes_paper_metrics"    # the Paper metrics' scene fits (scripts/baselines/paper_metric_scenes.py); held-out: PMHELD_<split>
PMHELD = "pmheld"
GO = {"ours_group_only": OURS, "ours_robot_mind_group_only": MIND}   # shown under the page's names

# names our runs wrote for the final models and scene fits
OLD_MODEL = {"paths_full_group_ga": "ours_per_rater", "paths_full_group": "ours_per_rater",     # held-out; scene fits
             "paths_full_group_go": "ours_group_only",
             "paths_full_mind_group_ga": "ours_robot_mind_per_rater", "paths_full_mind_group": "ours_robot_mind_per_rater",
             "paths_full_mind_group_go": "ours_robot_mind_group_only",
             "paths_full_vary4_group_ga": "ours_each_rater_own_four_values",
             "papermetrics_group_rs": "paper_metrics_per_rater", "papermetrics_group_go": "paper_metrics_group_only",
             "metrics_group_rs": "old_metrics_regression_per_rater", "metrics_group_go": "old_metrics_regression_group_only"}
OLD_RUN = {"scenes_per_rater": "scen_nocap_pr", "scenes_group_only": "scen_nocap_go", "scenes_paper_metrics": "scen_nocap_pm"}


def new_models(df: pd.DataFrame) -> pd.DataFrame:
    """`df` with old model names replaced by new ones (other names unchanged)."""
    return df.assign(model=df.model.replace(OLD_MODEL))


def run_dir(res: Path, name: str) -> Path:
    """The run folder `name` under `res`, or its as-run (old) name if only that exists."""
    p = Path(res) / name
    return p if p.exists() or name not in OLD_RUN else Path(res) / OLD_RUN[name]


def model_file(d: Path, model: str, suffix: str) -> Path:
    """`<d>/<model><suffix>`, or the same file under the model's old name if only that exists (e.g. scene sweeps)."""
    p = Path(d) / f"{model}{suffix}"
    if p.exists():
        return p
    old = [Path(d) / f"{o}{suffix}" for o, n in OLD_MODEL.items() if n == model]
    return next((q for q in old if q.exists()), p)


def scene_preds(res, sdir):
    """Each scene row's prediction from the group-only fits (no rater IDs) of ours, + robot's mind and the Paper
    metrics, plus the GRU with survey-round groups trained on all ratings (one value per variant and group)."""
    SC = pd.read_csv(sdir / "scenes.csv", dtype={"rater": str}, low_memory=False)
    P = new_models(pd.read_csv(run_dir(res, SCEN_GO) / "heldout" / "predictions.csv", dtype={"rater": str}))
    P = P[P.model.isin(GO)].assign(model=lambda d: d.model.map(GO))
    assert set(P.model) == set(GO.values()), set(P.model)
    M = new_models(pd.read_csv(run_dir(res, SCEN_PM) / "heldout" / "predictions.csv", dtype={"rater": str})).query("model == 'paper_metrics_group_only'")
    assert len(M) == len(SC), (len(M), len(SC))
    P = pd.concat([P, M.assign(model=METRICS)])
    G = pd.read_csv(sdir / "page" / "gru_scenes.csv", dtype={"rater": str}).query("model == 'gru_round'")
    G = SC[["rater", "context", "rater_group"]].merge(G[["context", "rater", "pred"]].rename(columns={"rater": "rater_group"}),
                                                      on=["context", "rater_group"], validate="many_to_one").assign(model="gru")
    return pd.concat([P[["model", "rater", "context", "pred"]], G])


def long_params(res):
    """The final model's fitted values on all ratings (per-rater fit)."""
    return new_models(pd.read_csv(run_dir(res, SCEN) / "heldout" / "params.csv")).query("model == 'ours_per_rater'").set_index("param")["mean"]


def long_values(res):
    """The final model's long-group worst-moment weight and not-arrived penalty (s), as fitted on all ratings (per-rater fit,
    the page's slider values)."""
    p = long_params(res)
    return float(p["w_worst_group1"]), float(p["arrive_penalty_s_group1"])   # group 1: the long sessions


def page_values(res, R):
    """The page's rate slider for the long-session raters: lambda (s of extra travel per unit discomfort at the typical
    rater, in planner units as value_model.jl's to_planner), its sd in log, the not-arrived penalty (s) and the
    urgency 5% / 50% / 95% of the long raters' tasks."""
    p = long_params(res)
    lam = np.exp(p["care_mean_logz_group1"]) * R.regret_time.std() / R.regret_D.std()
    urg = np.quantile(R[R.rater_group == "long"].ctx_urgency, [.05, .5, .95])
    return dict(lam=round(float(lam), 1), sd=round(float(p["care_sd_group1"]), 3), pen=round(float(p["arrive_penalty_s_group1"]), 1),
                urg_c=[round(float(u), 3) for u in urg])


WALK_ON_S = 60.0   # page only: how long the continued plans may take after they stop (s)


def walk_on(P, m, n, dt):
    """People P [T,N,2] (nan: absent) over n more steps of dt, each keeping their last velocity and stopping where a
    wall or object begins; leaving the map is allowed."""
    k = min(5, len(P) - 1)
    cur, vel = P[-1].copy(), np.nan_to_num((P[-1] - P[-1 - k]) / (k * dt))
    out = []
    for _ in range(n):
        nxt = cur + vel * dt
        c0, c1 = (m.lookup(m.clearance, np.nan_to_num(q, nan=1e9)) for q in (cur, nxt))
        stop = (c1 < 0.2) & (c1 < c0)                       # stepping into a wall: stand there
        vel[stop] = 0.0
        cur = np.where(stop[:, None], cur, nxt)
        out.append(cur.copy())
    return np.array(out).reshape(n, *P.shape[1:])


def continuer(cfg, item, rg, Z):
    """Page only: each shown plan driven on from where it stops to the goal's centre by the same planner (lattice,
    step, hop and x), the limited plan by the limited planner and the hindsight plan with hindsight, while people walk
    on (walk_on). No score uses it: the numbers are the plans' own, which stop where they count as arrived."""
    idx, file, src, _ = item
    v = float(Z["v_limit"])
    c = cfg.for_source(src)
    c = dataclasses.replace(c, policy=dataclasses.replace(c.policy, v_max=v))
    m, dtf = run_paths.load_map(c, idx, file), c.outcomes.dt
    dtp, _, pol, _ = run_paths.planner_setup(c, idx, file, m, v, rg)
    kp, H, cs = int(round(dtp / dtf)), steps(WALK_ON_S, dtp), v * dtp
    peds = run_paths.load_trajectory(c, idx, file, dtf).peds
    E = np.concatenate([peds, walk_on(peds, m, (2 * H + 4) * kp + 200, dtf)])
    goal, sg, xs, lats, lim, cache = np.asarray(Z["goal"], float)[:2], c.policy.discomfort_sigma, rg.ratios, {}, {}, {}

    def setup(xy):
        if len(xy) - 1 not in lats or xy[-1].tobytes() not in lats[len(xy) - 1]:
            P = E[len(xy) - 1:]
            tp = Trajectory(t=np.arange(len(P[::kp])) * dtp, robot=np.c_[xy[::kp], np.zeros(len(xy[::kp]))],
                            peds=P[::kp], goal=np.r_[goal, 0.0])
            lat = run_paths.to_region(hex_lattice(m, tp, cs, v, dtp, rg.free_route), tp, m, cs / np.sqrt(3), pol, dtp)
            lats.setdefault(len(xy) - 1, {})[xy[-1].tobytes()] = (lat, tuple(lat.cell(xy[-1:])[0]), P)
        return lats[len(xy) - 1][xy[-1].tobytes()]

    def join(xy, lat, cells, n):
        on = path_xy(lat, cells, n, dtp, dtf, v)
        tail = [goal] if np.hypot(*(on[-1] - goal)) > 1e-6 else []
        return np.vstack([xy, on, *tail])

    def limited_run(xy, x):
        key = (len(xy), xy[-1].tobytes(), x)
        if key not in lim:
            lat, s0, P = setup(xy)
            lim[key] = limited_path(pol, m, lat, P, dtf, s0, H, x, rg)
        return lim[key]

    def limited(xy, x):
        """The limited plan at x, driven on to the goal by the limited planner at the same x."""
        lat, _, _ = setup(xy)
        cells, n, _ = limited_run(xy, x)
        return join(xy, lat, cells, n)

    def hindsight(xy, i):
        """The hindsight plan at xs[i], driven on to the goal with hindsight at the same x (its limited runs from
        there among the candidates when full_with_fair, as in the table)."""
        key = (len(xy), xy[-1].tobytes())
        lat, s0, P = setup(xy)
        if key not in cache:
            score = lambda cells, n, tg: score_full(path_xy(lat, cells, n, dtp, dtf, v), P, sg, rg.w_peak, dtf, tg * dtp,
                                                    0.0, parts=True)
            reached = lambda cells, n: bool(lat.goal[tuple(cells[min(n, len(cells) - 1)])])
            ex = [limited_run(xy, x) for x in xs] if rg.full_with_fair else []
            cache[key] = hindsight_table(pol, lat, P, dtf, s0, H, rg, score, reached, extra=ex)["full_path"]
        cells = cache[key][i]
        return join(xy, lat, cells, len(cells) - 1)

    return limited, hindsight


def extend_scene(sc, m, n, dt):
    """The replay run on to n frames after the video: the robot stays where it stopped, people walk on (walk_on)."""
    F = len(sc["robot"])
    sc["video_frames"] = F
    if n <= F:
        return sc
    ids = [p[0] for p in sc["people"][-1]]
    last = sc["people"][-6:]
    P = np.full((len(last), len(ids), 2), np.nan)
    for t, fr in enumerate(last):
        for p in fr:
            if p[0] in ids:
                P[t, ids.index(p[0])] = p[1:]
    sc["robot"] += [sc["robot"][-1]] * (n - F)
    sc["people"] += [[[i, round(float(q[0]), 2), round(float(q[1]), 2)] for i, q in zip(ids, w) if np.isfinite(q).all()]
                     for w in walk_on(P, m, n - F, dt)]
    return sc


def plans(cfg, item, rg, row, w, pen):
    """Each x's plan for one video, drawn from the planner (10 Hz positions) but with every number from the row the
    model was fitted on (row: its ratings row): time and discomfort per plan and for the robot, and which is better
    at each x once the robot pays the not-arrived penalty (plans pay none: raters presume the task was feasible)."""
    Z = run_paths._per_trajectory(cfg, item)
    Z["goal"] = run_paths.load_trajectory(cfg.for_source(item[2]), item[0], item[1]).goal
    limited, hindsight = continuer(cfg, item, rg, Z)          # drawn on to the goal's centre; numbers unchanged
    xs = rg.ratios
    T = np.array([row[f"runT@{x:g}"] for x in xs])
    D = np.array([w * row[f"runW@{x:g}"] + (1 - w) * row[f"runS@{x:g}"] for x in xs])
    rt, rD = float(row.regret_time), w * row.robot_worst + (1 - w) * row.robot_total
    rc = rt + pen / float(row.ctx_urgency) * (1 - float(row.reached))   # the model's c T + G N over c: T + x D in seconds
    assert np.allclose(np.asarray(Z["run_worst"]), [row[f"runW@{x:g}"] for x in xs], atol=1e-6), "plans differ from the table"
    paths, keys, plan, own = [], {}, [], []
    for x, xy, t, d in zip(xs, Z["run_xy"], T, D):
        own.append(bool(rc + x * rD <= t + x * d))            # the robot's own run was at least as good as the plan
        p = limited(np.asarray(xy, float), x).round(2)
        k = p.tobytes()
        if k not in keys:
            keys[k] = len(paths)
            paths.append(p.tolist())
        plan.append(keys[k])
    HT = np.array([row[f"fullT@{x:g}"] for x in xs])                  # with hindsight: what the robot could not see
    HD = np.array([w * row[f"fullW@{x:g}"] + (1 - w) * row[f"fullS@{x:g}"] for x in xs])
    assert np.allclose(np.asarray(Z["full_worst"]), [row[f"fullW@{x:g}"] for x in xs], atol=1e-6), "hindsight differs"
    hind = []
    for i, xy in enumerate(Z["full_xy"]):
        p = hindsight(np.asarray(xy, float), i).round(2)
        k = p.tobytes()
        if k not in keys:
            keys[k] = len(paths)
            paths.append(p.tolist())
        hind.append(keys[k])
    return dict(xs=list(map(float, xs)), plan=plan, own=own, paths=paths, time=[round(float(t), 2) for t in T],
                hind=hind, hind_time=[round(float(t), 2) for t in HT], hind_D=[round(float(d), 3) for d in HD],
                D=[round(float(d), 3) for d in D], robot_time=round(rt, 2), robot_D=round(float(rD), 3),
                robot_reached=bool(row.reached), penalty_s=round(pen / float(row.ctx_urgency), 1), w=round(w, 4))


def heldout(hd, idx, src, r, res):
    """Each rating of a recorded episode with the held-out predictions (its source left out): ours (+hindsight),
    the Paper metrics, and the GRU (its test row with the same context and label: the same rating)."""
    p = new_models(pd.read_csv(hd / f"final_all_{src}.csv", dtype={"rater": str}))
    m = new_models(pd.read_csv(res / f"{PMHELD}_{src}" / "heldout" / "predictions.csv", dtype={"rater": str})).query("model == @METRICS")
    p = pd.concat([p[p.model != METRICS], m])
    p = p[p.idx == idx].pivot_table(index="rater", columns="model", values="pred")
    g = json.load(open(hd / f"gru_{src}.json"))
    lab = Path(expand_env("${SOCNAV_DATA}")) / "raw" / "labeled"
    gru = {}                                              # (context, label) -> prediction, as scripts/baselines/gru_retrain matches raters
    for f, pr in zip(g["files"], g["pred"]):
        if int(Path(f).name[:9]) == idx:
            d = json.load(open(lab / f))
            gru.setdefault((d["context_description"].rstrip(), round(d["label"], 4)), []).append(pr)
    out = []
    for _, q in r.iterrows():
        gp = gru.get((q.context.rstrip(), round(q.label, 4)), [])
        gp = gp if len(gp) == 1 else []                   # unresolved tie: show none
        out.append(dict(rating=float(q.label), context=q.context, group=q.rater_group,
                        ours=float(p.loc[q.rater, "ours_per_rater"]), metrics=float(p.loc[q.rater, METRICS]),
                        gru=float(gp[0]) if gp else None))
    return out


def mind(row, xs):
    return dict(atoms=list(map(float, xs)), p=[round(float(row[f"rx@{x:g}"]), 3) for x in xs])


def gaps(pred, first, other):
    """first - other for the long-session group (group-only, so every rater's row is the same); pred: rater x variant."""
    return float((pred[first] - pred[other]).mean())


def made_up(sw, pair, first, other, sign):
    """The sweep's rater who shows the pair most (largest gap in the average's direction), and how they differ."""
    say = dict(care_z="cares {v:+g} sd from the average about people",
               rel="judges {v:.0%} against the best path",
               rel1_care_z="judges fully against the best path and cares {v:+g} sd about people",
               rel1_m0_care_z="judges fully against what the robot could know and cares {v:+g} sd about people",
               hindsight_m="gives hindsight a share of {v:g}", w_worst="weighs the worst moment {v:g}")
    d = sw[sw.context.str.startswith(pair + "|") & sw.latent.isin(say)]
    d = d.assign(var=d.context.str.split("|").str[1]).pivot_table(index=["latent", "value"], columns="var", values="pred")
    g = (d[first] - d[other]) * sign
    lat, v = g.idxmax()
    return [float(g.max() * sign), say[lat].format(v=v).replace(" and cares +0 sd about people", ", with average care for people")]


def group_preds(res, sdir, spec):
    """Each scene variant's group-only predicted rating per rater group (all, long, short) for ours, the Paper
    metrics and the rater-blind GRU, all trained on every rating: {pair__variant: {group: {ours, metrics, gru}}}."""
    SC = pd.read_csv(sdir / "scenes.csv", dtype={"rater": str}, low_memory=False)
    grp = SC.drop_duplicates("rater").set_index("rater").rater_group
    P = scene_preds(res, sdir).assign(group=lambda d: d.rater.map(grp)).dropna(subset=["group"])
    P = P[P.context.isin([f"{p}|{v}" for p, Pp in spec["pairs"].items() for v in Pp["variants"]])]
    m = pd.concat([P, P.assign(group="all")]).groupby(["context", "group", "model"]).pred.mean()
    return {c.replace("|", "__"): {g: dict(ours=m[c, g, OURS], metrics=m[c, g, METRICS], gru=m[c, g, "gru"])
                                   for g in ("all", "long", "short")} for c in P.context.unique()}


def sweeps(res):
    """Our model's prediction for each scene variant when the typical long-session rater's values change one at a
    time (scene_sweep: care for people in sd, rel the weight on the best path, the hindsight share):
    {pair|variant: {latent: {value: pred}}}."""
    sw = pd.read_csv(model_file(run_dir(res, SCEN) / "scene_sweep", OURS, "_long.csv"))
    sw = sw[sw.latent.isin(["care_z", "rel", "hindsight_m"])]
    return {c: {l: {f"{v:g}": float(p) for v, p in zip(e.value, e.pred)} for l, e in d.groupby("latent")}
            for c, d in sw.groupby("context")}


def main(spec_path, rg_path, sdir, out):
    sdir, out = Path(sdir), Path(out)
    spec = expand_env(yaml.safe_load(open(spec_path)))
    cfg0 = Config.from_yaml(spec["setup_config"])
    rg = dataclasses.replace(RegretConfig(**{k: tuple(v) if isinstance(v, list) else v
                                             for k, v in yaml.safe_load(open(rg_path)).items()}), keep_paths=True)
    xs = rg.ratios
    R = pd.read_csv(sdir / "ratings_all.csv", dtype={"rater": str}, low_memory=False)
    SC = pd.read_csv(sdir / "scenes.csv", dtype={"rater": str}, low_memory=False)
    res = cfg0.paths.results
    long = set(SC[SC.rater_group == "long"].rater)
    P = scene_preds(res, sdir)
    P = P[P.rater.isin(long)]
    w, pen = long_values(res)
    sw = pd.read_csv(model_file(run_dir(res, SCEN) / "scene_sweep", OURS, "_long.csv"))
    scenes, B = [], {}
    for title, idx in RECORDED:
        r = R[R.idx == idx]
        f = r.iloc[0]
        c = cfg0.for_source(f.src)
        print(f"{title} ({idx})", flush=True)
        B[str(idx)] = {**plans(c, (idx, f.file, f.src, rg), rg, f, w, pen), "robot_rate": mind(f, xs)}
        scenes.append(extend_scene(dict(title=title, kind="recorded", src=f.src, idx=idx, **scene(raw_json(c, f.file)),
                           ratings=heldout(sdir / "page" / "heldout", idx, f.src, r, res),
                           model=dict(time_lost=float(f.regret_time), harm=B[str(idx)]["robot_D"],
                                      min_ped_dist=float(f.min_ped_dist), reached=bool(f.reached))),
                                   run_paths.load_map(c, idx, f.file), max(map(len, B[str(idx)]["paths"])), 1 / FPS))
    src = spec["source"]
    c = cfg0.for_source(src)
    for k, (pair, Pp) in enumerate(spec["pairs"].items()):
        vs = list(Pp["variants"])
        pred = {m: P[P.model == m].assign(var=lambda d: d.context.str.split("|").str[1])[lambda d: d.context.str.startswith(pair + "|")]
                .pivot_table(index="rater", columns="var", values="pred") for m in (METRICS, "gru", OURS, MIND)}
        sign = np.sign(gaps(pred[OURS], vs[0], vs[1])) or 1.0
        for j, var in enumerate(vs):
            idx = IDX0 + 100 * k + j
            d = scenario_json({**copy.deepcopy(Pp["base"]), **Pp["variants"][var]}, spec["room"], spec["goal_threshold"],
                              spec.get("robot_startup_s", 0.0))
            m = Map(**build_map(d, c.map.robot_radius))
            tr = Trajectory(**_resample(d["sequence"], c.resample.dt, c.resample))
            # scenes have no files on disk: serve the built track and map
            run_paths.load_trajectory = lambda cc, i, f, dt=None, tr=tr, d=d: tr if dt is None else Trajectory(**_resample(d["sequence"], dt, c.resample))
            run_paths.load_map = lambda cc, i, f, m=m: m
            key = f"{pair}__{var}"
            row = SC[SC.idx == idx].iloc[0]
            assert row.context == f"{pair}|{var}", (idx, row.context)
            print(key, flush=True)
            B[key] = {**plans(c, (idx, f"scenario/{key}", src, rg), rg, row, w, pen), "robot_rate": mind(row, xs)}
            mean = lambda mm: float(pred[mm][var].mean())   # noqa: E731
            sc = dict(title=f"{pair.replace('_', ' ')}: {var}", kind="scenario", pair=pair, variant=var,
                      question=Pp["question"], urgency=d["context_urgency"], **scene(d, c.map.robot_radius),
                      model=dict(time_lost=float(row.regret_time), harm=B[key]["robot_D"], min_ped_dist=float(row.min_ped_dist),
                                 reached=bool(row.reached), pred_metrics=mean(METRICS), pred_gru=mean("gru"),
                                 pred_ours=mean(OURS), pred_mind=mean(MIND)))
            if j == 0:
                sc["diff"] = dict(first=vs[0], other=vs[1], metrics=gaps(pred[METRICS], *vs), gru=gaps(pred["gru"], *vs),
                                  ours=gaps(pred[OURS], *vs), mind=gaps(pred[MIND], *vs),
                                  made_up=made_up(sw, pair, vs[0], vs[1], sign))
            scenes.append(extend_scene(sc, m, max(map(len, B[key]["paths"])), 1 / FPS))
    gp = group_preds(res, sdir, spec)
    for sc in scenes:
        if sc["kind"] == "scenario":
            sc["groups"] = gp[f"{sc['pair']}__{sc['variant']}"]
            sc["sweep"] = sweeps(res)[f"{sc['pair']}|{sc['variant']}"]
    out.mkdir(parents=True, exist_ok=True)
    json.dump(scenes, open(out / "replay.json", "w"), separators=(",", ":"), default=float)
    json.dump(B, open(out / "best_paths.json", "w"), separators=(",", ":"), default=float)
    json.dump(page_values(res, R), open(out / "fitted.json", "w"))
    print(f"wrote {out}: {len(scenes)} scenes")


if __name__ == "__main__":
    main(*sys.argv[1:5])
