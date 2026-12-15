"""Measures the discomfort zone from how pedestrians step away from the robot.

The planner charges the robot for discomfort exp(-d^2 / 2 sigma^2) around each
pedestrian. This script reads sigma off the pedestrians (the value in setup.yaml).
Each step a pedestrian takes is scored under the fitted goal model, tilted away from
the robot:

    p(a) ∝ p_goal(a) exp(-w k(s+a, robot))

with p_goal the goal model's one-step predictive (goal posterior held at the
base model's). Zone shapes k compared:

    gauss      exp(-d^2 / 2 sigma^2), the planner's own
    exp        exp(-d / sigma), Helbing & Molnar's (1995) social force potential
    ellipse    exp(-b / sigma), b the semi-minor axis of an ellipse through the
               robot now and where it will be in 2 s (their Eq. 4): people make
               room for where the robot is going
    +sight     the robot counts c = 0.5 when it is behind the person (their
               Eq. 7, 200 degree field of view)

w and sigma are picked on half the scene groups and scored on the other half, as
in fit_pedestrians. The same fit with other pedestrians in place of the robot
gives a person-to-person zone to compare against. No ratings used.
Steps are saved per trajectory, so a rerun resumes.

    python scripts/inputs/discomfort_zone.py params/setup.yaml [section.key=value ...]
Writes <results>/discomfort_zone/{steps/*.npz, fit.csv}.
"""
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
from scipy.special import logsumexp

from socnav.inputs import load_map, load_trajectory
from socnav.model.lattice import Robot
from socnav.inputs.pedestrian_goals import PedestrianModel
from socnav.inputs.common import config_from_argv, modelled_ratings

NEAR = 6.0                                   # m; farther steps can't tell zone sizes apart
AHEAD, FOV, BEHIND = 2.0, 200.0, 0.5         # s, degrees, weight (Helbing & Molnar 1995)
SIGMAS = [0.1, 0.15, 0.2, 0.25, 0.35, 0.5, 0.7, 1.0, 1.4, 2.0]
WEIGHTS = [0, 0.25, 0.5, 1, 2, 4, 8]
MAX_OTHERS = 8


def _one(cfg, out, item):
    idx, file, src = item
    c = cfg.for_source(src)
    tr, m = load_trajectory(c, idx, file), load_map(c, idx, file)
    pol = Robot(c.policy, c.grid, c.resample.dt, c.pedestrians)
    lat = pol.lattice(m, tr)
    pm = PedestrianModel(c.pedestrians, pol.offsets, c.grid.cell_size, c.grid.max_step)
    sc = pm.scene(m, lat.centers, tr, lat.cell)
    Hc, Wc = lat.free.shape
    P, R = tr.peds, tr.robot[:, :2]
    T, N = P.shape[:2]
    valid = ~np.isnan(P[..., 0])
    base, a_obs, d2r, d2p, rel, vel, head = [], [], [], [], [], [], []
    for n in range(N):
        rc = lat.cell(np.where(valid[:, n, None], P[:, n], 0.0))
        lp = None
        for t in range(T - 1):
            _, lp, _ = pm.filter_step(sc, lp, t, rc, valid[:, n], valid[:, n])
            if not (valid[t, n] and valid[t + 1, n]):
                continue
            if np.hypot(*(R[t] - P[t, n])) > NEAR:
                continue
            b = logsumexp(lp[:, None] + sc.logpi[:, rc[t, 0], rc[t, 1], :], axis=0)   # predictive over moves
            a = pm.snap((rc[t + 1] - rc[t])[None])[0]
            if not np.isfinite(b[a]):
                continue                                  # tracking glitch: the goal model can't make this move
            cand = np.clip(rc[t] + pol.offsets, 0, [Hc - 1, Wc - 1])
            xy = lat.centers[cand[:, 0], cand[:, 1]]      # [A,2] where each move lands
            # the pedestrian reacts to where the robot and the others are now
            others = P[t, [k for k in range(N) if k != n and valid[t, k]]][:MAX_OTHERS]
            o = np.full((len(xy), MAX_OTHERS), np.inf)
            o[:, :len(others)] = ((xy[:, None] - others[None]) ** 2).sum(-1)
            base.append(b)
            a_obs.append(a)
            d2r.append(((xy - R[t]) ** 2).sum(-1))
            rel.append(xy - R[t])
            vel.append(R[t + 1] - R[t])
            # which way the person faces: their last move, if they moved
            h = P[t, n] - P[t - 1, n] if t > 0 and valid[t - 1, n] else np.zeros(2)
            head.append(h if np.hypot(*h) > 0.05 else np.zeros(2))
            d2p.append(o)
    A = len(pol.offsets)
    np.savez(out / f"{idx}.npz", base=np.array(base).reshape(-1, A), a=np.array(a_obs, int),
             d2r=np.array(d2r).reshape(-1, A), d2p=np.array(d2p).reshape(-1, A, MAX_OTHERS),
             rel=np.array(rel).reshape(-1, A, 2), vel=np.array(vel).reshape(-1, 2), head=np.array(head).reshape(-1, 2))
    return len(base)


def score(base, a, push):
    """Held-out log-lik per step of the tilted model, for each (w, sigma)."""
    out = np.zeros((len(WEIGHTS), len(SIGMAS)))
    for j, s in enumerate(SIGMAS):
        k = push(s)                                        # [n,A] closeness of each landing spot
        for i, w in enumerate(WEIGHTS):
            lo = base - w * k
            out[i, j] = np.mean(lo[np.arange(len(a)), a] - logsumexp(lo, 1))
    return out


def main():
    cfg = config_from_argv()
    out = cfg.paths.results / "discomfort_zone"
    (out / "steps").mkdir(parents=True, exist_ok=True)
    dt = cfg.resample.dt
    T = modelled_ratings(cfg).drop_duplicates("idx")
    todo = [(i, f, s) for i, f, s in zip(T.idx, T.file, T.src) if not (out / "steps" / f"{i}.npz").exists()]
    print(f"{len(T) - len(todo)} done, {len(todo)} to go", flush=True)
    with ProcessPoolExecutor(cfg.run.workers, max_tasks_per_child=1) as ex:
        futs = {ex.submit(_one, cfg, out / "steps", it): it for it in todo}
        for k, fu in enumerate(as_completed(futs), 1):
            print(f"{k}/{len(todo)} idx={futs[fu][0]} steps={fu.result()}", flush=True)

    # same split as fit_pedestrians: half the scene groups pick (w, sigma), the other half scores it
    rng = np.random.default_rng(cfg.pedestrian_fit.seed)
    groups = T.group.unique()
    test = set(rng.choice(groups, len(groups) // 2, replace=False))
    D = {h: {k: [] for k in ("base", "a", "d2r", "d2p", "rel", "vel", "head")} for h in ("fit", "test")}
    # sources move at different speeds, so their move sets differ in size: pad with impossible moves
    Z = {i: dict(np.load(out / "steps" / f"{i}.npz")) for i in T.idx}
    A = max(z["base"].shape[1] for z in Z.values())
    fill = dict(base=-np.inf, d2r=np.inf, d2p=np.inf, rel=np.nan)
    for i, g in zip(T.idx, T.group):
        z = Z[i]
        for k in D["fit"]:
            v = z[k]
            if k in fill:
                v = np.pad(v, [(0, 0), (0, A - v.shape[1])] + [(0, 0)] * (v.ndim - 2), constant_values=fill[k])
            D["test" if g in test else "fit"][k].append(v)
    D = {h: {k: np.concatenate(v) for k, v in d.items()} for h, d in D.items()}
    rows = []
    def ellipse_b(d):
        v = d["vel"][:, None] * (AHEAD / dt)                       # where the robot will be in 2 s
        r, rv = np.hypot(*np.moveaxis(d["rel"], -1, 0)), np.hypot(*np.moveaxis(d["rel"] - v, -1, 0))
        return np.nan_to_num(0.5 * np.sqrt(np.maximum((r + rv) ** 2 - (v ** 2).sum(-1), 0)), nan=np.inf)

    def sight(d):
        h = d["head"]
        to_robot = -np.nanmean(d["rel"], 1)                               # person -> robot, roughly
        cos = (h * to_robot).sum(-1) / (np.hypot(*h.T) * np.hypot(*to_robot.T) + 1e-9)
        seen = (cos >= np.cos(np.radians(FOV / 2))) | (np.hypot(*h.T) == 0)   # still people: no facing
        return np.where(seen, 1.0, BEHIND)[:, None]

    for h in D:
        D[h]["b"], D[h]["w_sight"] = ellipse_b(D[h]), sight(D[h])
    shapes = [("robot gauss", lambda d, s: np.exp(-d["d2r"] / (2 * s * s))),
              ("robot exp", lambda d, s: np.exp(-np.sqrt(d["d2r"]) / s)),
              ("robot ellipse", lambda d, s: np.exp(-d["b"] / s)),
              ("robot gauss+sight", lambda d, s: d["w_sight"] * np.exp(-d["d2r"] / (2 * s * s))),
              ("robot ellipse+sight", lambda d, s: d["w_sight"] * np.exp(-d["b"] / s)),
              ("pedestrians gauss", lambda d, s: np.exp(-d["d2p"] / (2 * s * s)).sum(-1)),
              ("pedestrians exp", lambda d, s: np.exp(-np.sqrt(d["d2p"]) / s).sum(-1))]
    for who, push in shapes:
        for h in ("fit", "test"):
            ll = score(D[h]["base"], D[h]["a"], lambda s: push(D[h], s))
            for i, w in enumerate(WEIGHTS):
                for j, s in enumerate(SIGMAS):
                    rows.append(dict(who=who, split=h, w=w, sigma=s, ll=ll[i, j], gain=ll[i, j] - ll[0, 0],
                                     n=len(D[h]["a"])))
    df = pd.DataFrame(rows)
    df.to_csv(out / "fit.csv", index=False)
    for who, _ in shapes:
        f, t = df[(df.who == who) & (df.split == "fit")], df[(df.who == who) & (df.split == "test")]
        best = f.loc[f.ll.idxmax()]
        held = t[(t.w == best.w) & (t.sigma == best.sigma)].gain.iloc[0]
        prof = t[t.w > 0].groupby("sigma").gain.max()
        print(f"\n{who}: best on fit half sigma={best.sigma} w={best.w}; held-out gain {held * 1e3:+.2f} "
              f"millinats/step over no avoidance (n={int(t.n.iloc[0])} steps)")
        print("held-out gain by sigma (best w), millinats/step: "
              + "  ".join(f"{s:g}:{g * 1e3:+.2f}" for s, g in prof.items()))
    print(f"\nwrote {out}")


if __name__ == "__main__":       # read argv here only: macOS workers re-run the module top
    main()
