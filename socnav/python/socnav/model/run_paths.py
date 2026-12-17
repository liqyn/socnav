"""The robot's own scores and every planned path, for each rated video.

For every rated trajectory: the robot's own scores, and the path the limited planner plans at each exchange
rate x on the grid (and, with full_info, the hindsight planner's), against the pedestrians with their dodge of the
real robot undone. See model/best_path.py and model/limited_knowledge.py.

    python -m socnav.model.run_paths params/setup.yaml params/planner.yaml [section.key=value ...]
Writes <results>/<run>/regret/{table.npz, partial.pkl}; resumes from partial.pkl.
"""
from __future__ import annotations

import dataclasses
import pickle
import os
import sys

import numpy as np
import yaml

from socnav.inputs import load_map, load_trajectory
from socnav.inputs.maps import robot_radius
from socnav.inputs.trajectories import raw_json
from socnav.model.lattice import HEX_MOVES, hex_lattice, make_robot
from socnav.model.limited_knowledge import UNSETTLED, limited_table, hindsight_table, steps
from socnav.model.best_path import RegretConfig, demonstrated_speed, start_loss, path_xy, robot_free, score_full, to_rate
from socnav.inputs.common import config_from_argv, modelled_ratings, parallel_map, save_run_metadata


def beyond_map_goal(goal_r, tr, m) -> float:
    """How far the goal region (radius goal_r) reaches past the map's, which D_fill already measures to (maps._build:
    radius max(goal threshold, map cell))."""
    return max(goal_r - max(tr.goal[2], m.meta[2]), 0.0)


def connected(lat, start, offsets) -> bool:
    """Whether the start can reach a goal cell with the lattice's moves (else every plan never arrives)."""
    seen = np.zeros_like(lat.free)
    seen[start] = True
    front = [start]
    H, W = lat.free.shape
    while front:
        nxt = []
        for r, c in front:
            if lat.goal[r, c]:
                return True
            for dr, dc in offsets:
                a, b = r + dr, c + dc
                if 0 <= a < H and 0 <= b < W and lat.free[a, b] and not seen[a, b]:
                    seen[a, b] = True
                    nxt.append((a, b))
        front = nxt
    return False


def goal_tol(cfg, file) -> float:
    """Distance past the goal's radius that still counts as arrived: half the robot's width, as the videos drew it
    (scenes: the config's robot radius)."""
    return cfg.map.robot_radius if file.startswith("scenario/") else robot_radius(raw_json(cfg, file), cfg.map.robot_radius)


def planner_setup(cfg, idx, file, m, v_lim, rg):
    """The planner's step, tracks at that step, policy and hex lattice: one hop is one step at exactly the speed cap
    v_lim (no rounding), so the plan is what gets driven (whole full-rate steps, one cache each)."""
    dtf = cfg.outcomes.dt
    goal = load_trajectory(cfg, idx, file).goal
    tol = goal_tol(cfg, file)                                        # the planner aims for the goal circle
    at_goal = lambda t: dataclasses.replace(t, goal=np.r_[goal[:2], goal[2] + tol])
    dtp = max(int(np.ceil(rg.hex_cell_min / (v_lim * dtf) - 1e-9)), 1) * dtf
    cs = v_lim * dtp
    cfp = dataclasses.replace(cfg, resample=dataclasses.replace(cfg.resample, dt=dtp),
                              grid=dataclasses.replace(cfg.grid, cell_size=cs))
    tp = at_goal(load_trajectory(cfg, idx, file, dtp))
    polp = make_robot(cfp)
    polp.offsets = HEX_MOVES
    return dtp, tp, polp, to_region(hex_lattice(m, tp, cs, polp.cfg.v_max, dtp, rg.free_route), tp, m, cs / np.sqrt(3), polp, dtp)


def to_region(lat, tp, m, floor, pol, dt):
    """The lattice with its steps to go measured to its own goal region (radius max(goal, floor)), not the map's."""
    lat.togo = np.maximum(lat.togo - beyond_map_goal(max(tp.goal[2], floor), tp, m) / (pol.cfg.v_max * dt), 0.0)
    return lat


def _per_trajectory(cfg, item):
    idx, file, src, rg = item
    cfg = cfg.for_source(src)
    tr, m = load_trajectory(cfg, idx, file), load_map(cfg, idx, file)
    tf = load_trajectory(cfg, idx, file, cfg.outcomes.dt)                       # same people, full rate
    v_lim = v_src = cfg.policy.v_max          # v_src: the source's top speed (kept in the output)
    v = demonstrated_speed(tf.robot[:, :2], cfg.outcomes.dt, rg)   # the robot can't be expected to beat the speed it has shown
    v_lim = min(v, v_lim) if np.isfinite(v) and v > 0 else v_lim
    cfg = dataclasses.replace(cfg, policy=dataclasses.replace(cfg.policy, v_max=v_lim))
    v_base = v_lim                             # time lost judged against what this robot could do
    pol = make_robot(cfg)
    assert abs(cfg.policy.discomfort_sigma - rg.zone_sigma) < 1e-9, \
        "the robot's scoring (policy.discomfort_sigma) and the planner's zone (zone_sigma) must match"
    lat = pol.lattice(m, tr)                                                    # the people's step-aside grid
    dtf, sg, cs = cfg.outcomes.dt, cfg.policy.discomfort_sigma, lat.cs
    # time lost = total time minus the shortest route to the goal at top speed, for the robot and every plan alike
    tol = goal_tol(cfg, file)
    reach = tr.goal[2] + tol                                                    # at the goal, for plans and robot alike
    goal_r = reach                                                              # the goal circle
    extra = beyond_map_goal(goal_r, tr, m)
    dist = max(float(m.lookup(m.D_fill, tr.robot[:1, :2])[0]) - extra, 0.0)   # shortest route to the region (m)
    shortest = dist / v_base

    # the robot, against the recorded people (who reacted to it), at full rate
    r = tf.robot[:, :2]
    at = np.hypot(*(r - tr.goal[:2]).T) <= goal_r
    n = int(np.argmax(at)) if at.any() else len(r) - 1
    left = lambda p: max(float(m.lookup(m.D_fill, p[None])[0]) - extra, 0.0) / v_base   # route left to the region (s)
    togo = 0.0 if at.any() else left(r[-1])
    rt, rD, r_worst, r_total = score_full(r[:n + 1], tf.peds, sg, rg.w_peak, dtf, togo, shortest, parts=True)
    # the robot arrived only if at the goal when the video ends; drifting off after reaching costs time
    nd = (len(r) - int(np.argmax(~at[::-1])) if not at.all() else 0) if at[-1] else len(r) - 1
    dg = score_full(r[:nd + 1], tf.peds, sg, rg.w_peak, dtf, 0.0 if at[-1] else left(r[-1]), shortest, parts=True)

    # robot-free pedestrians: their dodge of the real robot undone, at full rate
    dev = robot_free(tr.peds, tr.robot[:, :2], rg, pol.offsets, cs)
    base_f = tf.peds - to_rate(dev, tr.t, tf.t)

    dtp, tp, polp, latp = planner_setup(cfg, idx, file, m, v_lim, rg)
    pos = lambda c: latp.centers[c[:, 0], c[:, 1]]   # cells -> positions

    def reachedp(cells, k):   # inside the goal circle when the video ends
        rc = cells[:min(len(tp.peds) - 1, len(cells) - 1) + 1]
        return bool(np.hypot(*(pos(rc[-1:]) - tr.goal[:2]).T)[0] <= reach)

    def whenp(cells, k):      # seconds until the plan first comes inside the goal circle (inf: never)
        rc = cells[:k + 1]
        near = np.hypot(*(pos(rc) - tr.goal[:2]).T) <= reach
        return float(np.argmax(near) * dtp) if near.any() else np.inf

    def scorep(cells, k, tg):  # every planner step (a wait too) takes dtp, as the plan assumed; arrival judged as
        xy = path_xy(latp, cells, k, dtp, dtf, v_lim)            # the robot's: first full-rate point within goal_r
        xv = xy[:len(base_f)]                                    # within the video only (no time to go charged)
        inside = np.hypot(*(xy - tr.goal[:2]).T) <= goal_r
        if inside.any():
            xy, tg = xy[:int(np.argmax(inside)) + 1], 0
        iv = np.hypot(*(xv - tr.goal[:2]).T) <= goal_r
        xv = xv[:int(np.argmax(iv)) + 1] if iv.any() else xv
        vid = score_full(xv, base_f, sg, rg.w_peak, dtf, 0.0, shortest, parts=True)
        return score_full(xy, base_f, sg, rg.w_peak, dtf, tg * dtp, shortest, parts=True) + (vid[0], *vid[2:])
    u0 = UNSETTLED[0]                          # per video, so worker processes report theirs
    Hp = len(tp.peds) + steps(rg.horizon_margin_s, dtp)
    s0 = tuple(latp.cell(tp.robot[:1, :2])[0])
    still = limited_table(polp, m, latp, base_f, dtf, s0, Hp, rg, scorep, reachedp, whenp)
    ex = {"extra": [b["run_cand"] for b in still]} if rg.full_with_fair else {}   # hindsight may pick a limited plan
    full = hindsight_table(polp, latp, base_f, dtf, s0, Hp, rg, scorep, reachedp, whenp, **ex) if rg.full_info else {}
    out = dict(v_limit=v_lim, robot_time=rt, robot_D=rD, robot_worst=r_worst, robot_total=r_total, robot_arrived=bool(at.any()), best=np.array([b["best"] for b in still]),
               best_time=np.array([b["time"] for b in still]), best_D=np.array([b["D"] for b in still]))
    out["arrived"] = np.array([b["arrived"] for b in still])
    out["unsettled"] = UNSETTLED[0] - u0
    out["start_free"], out["connected"] = bool(latp.free[s0]), connected(latp, s0, polp.offsets)
    near = np.hypot(*(tf.robot[:, :2] - tr.goal[:2]).T) <= reach   # as the plans'
    out["robot_arrive_s"] = float(np.argmax(near) * dtf) if near.any() else np.inf
    out["video_s"] = (len(tf.robot) - 1) * dtf
    out["start_loss_s"] = start_loss(tf.robot[:, :2], dtf, v_lim, rg)       # speeding up from rest; plans start at speed
    out["robot_togo_s"] = togo                                           # distance left at the end / v_base
    out["robot_time_drift"], out["robot_D_drift"], out["robot_worst_drift"], out["robot_total_drift"] = dg
    out["robot_togo_drift_s"] = 0.0 if at[-1] else left(r[-1])
    out["robot_reached_end"] = bool(at[-1])        # the drift scores' arrival; paths_ratings checks it against `reached`
    out["goal_tol"] = tol                                            # and takes the robot's `reached` from it, as the plans
    out["shortest_m"], out["v_base"], out["v_src"] = dist, v_base, v_src
    rv = score_full(r[:n + 1], tf.peds, sg, rg.w_peak, dtf, 0.0, shortest, parts=True)   # within the video
    out["robot_T_vid"], out["robot_worst_vid"], out["robot_total_vid"] = rv[0], rv[2], rv[3]
    for k in ("run_T", "run_worst", "run_total", "run_arrived", "run_arrive_s", "run_T_vid", "run_worst_vid", "run_total_vid"):              # every planned path, one per x
        out[k] = np.array([b[k] for b in still])
    out.update(full)                                                           # full_T, full_worst, ...: with hindsight
    if rg.keep_paths:                                                          # the page's drawn plans, one per x
        out["run_xy"] = [path_xy(latp, b["run_path"], len(b["run_path"]) - 1, dtp, 0.1, v_lim) for b in still]
        if "full_path" in out:                                                 # and the hindsight plans
            out["full_xy"] = [path_xy(latp, c, len(c) - 1, dtp, 0.1, v_lim) for c in out.pop("full_path")]
    return out


def main():
    rpath = sys.argv[2]
    sys.argv = sys.argv[:2] + sys.argv[3:]
    cfg = config_from_argv()
    rg = RegretConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in yaml.safe_load(open(rpath)).items()})
    out = save_run_metadata(cfg, "regret")
    (out / "info" / "regret.yaml").write_text(open(rpath).read())
    T = modelled_ratings(cfg).drop_duplicates("idx")
    ck = out / "partial.pkl"
    res = pickle.loads(ck.read_bytes()) if ck.exists() else {}
    todo = T[~T.idx.isin(list(res))]
    if os.environ.get("SOCNAV_REVERSE"):   # a second machine works the list from the other end; partial.pkl files merge by idx
        todo = todo.iloc[::-1]
    print(f"{len(res)} trajectories from checkpoint, {len(todo)} to go", flush=True)

    def done(i, r):
        res[todo.idx.iloc[i]] = r
        if len(res) % 50 == 0:
            ck.write_bytes(pickle.dumps(res))
    parallel_map(cfg, _per_trajectory, [(i, f, s, rg) for i, f, s in zip(todo.idx, todo.file, todo.src)], done)
    ck.write_bytes(pickle.dumps(res))
    keys = list(res)
    np.savez_compressed(out / "table.npz", idx=np.array(keys), ratios=np.array(rg.ratios),
                        **{k: np.array([res[i][k] for i in keys]) for k in res[keys[0]]})
    if "unsettled" in res[keys[0]]:
        print(f"unsettled frozen_value calls: {sum(res[i]['unsettled'] for i in keys)}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
