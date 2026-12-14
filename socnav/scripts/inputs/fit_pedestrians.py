"""Fits the pedestrian goal model to pedestrian steps.

Fits the pedestrian goal model (beta, effort types, goal switching, goal spacing)
by one-step predictive log-likelihood, grid search on one half of the scenes and
scored on the other. Ziebart et al. (2009) compare models the same way. No
ratings are used. Baselines:

    uniform     every lattice move equally likely
    stay        goal-free agent that prefers to stand still, Q(a) = |a| / L
    const_vel   prefers repeating its last move, Q(a) = |a - a_prev| / L

A move the goal model can't make (through a wall: tracking glitch) is scored
as uniform. Scores are reported over all steps and over moving steps only,
since moving people are the ones the robot has to forecast. The grid is
`pedestrian_fit` in the config.

    python scripts/inputs/fit_pedestrians.py params/setup.yaml
"""
from __future__ import annotations

import dataclasses
import itertools

import numpy as np
import pandas as pd
from scipy.special import logsumexp

from socnav.inputs import load_map, load_trajectory
from socnav.model.lattice import Robot
from socnav.inputs.pedestrian_goals import PedestrianModel
from socnav.inputs.common import config_from_argv, modelled_ratings, parallel_map, save_run_metadata

BASELINE_BETA = (0.5, 1, 2, 4, 8, 16)


def _tracks(lat, tr):
    """Per pedestrian: lattice cells [T,2] and observed mask [T]."""
    for n in range(tr.peds.shape[1]):
        v = ~np.isnan(tr.peds[:, n, 0])
        yield lat.cell(np.where(v[:, None], tr.peds[:, n], 0.0)), v


def _add(res, key, ll, moving):
    a = res.setdefault(key, np.zeros(4))
    a += [ll.sum(), len(ll), ll[moving].sum(), moving.sum()]


def _per_trajectory(cfg, item):
    idx, file, src = item
    cfg = cfg.for_source(src)
    tr, m = load_trajectory(cfg, idx, file), load_map(cfg, idx, file)
    pol = Robot(cfg.policy, cfg.grid, cfg.resample.dt, cfg.pedestrians)
    lat = pol.lattice(m, tr)
    off, cs, L = pol.offsets, cfg.grid.cell_size, cfg.grid.max_step
    tracks = list(_tracks(lat, tr))
    moves = []
    for rc, v in tracks:
        a = np.argmin((((rc[1:] - rc[:-1])[:, None] - off[None]) ** 2).sum(-1), 1)
        moves.append((a, v[1:] & v[:-1]))
    res = {}
    g = cfg.pedestrian_fit
    for spacing, beta, effort in itertools.product(g.goal_spacing, g.beta, g.effort):
        pm = PedestrianModel(dataclasses.replace(cfg.pedestrians, beta=beta, effort=effort, goal_spacing=spacing),
                             off, cs, L)
        sc = pm.scene(m, lat.centers, tr, lat.cell)
        for sw in g.switch:
            pm.cfg = dataclasses.replace(pm.cfg, switch=sw)
            for (rc, v), (a, ok) in zip(tracks, moves):
                ll = pm.filter(sc, rc, v)[1]
                ll = np.where(np.isnan(ll), -np.log(len(off)), ll)   # moves impossible under the model: scored uniform
                _add(res, ("goals", beta, effort, sw, spacing), ll[ok], a[ok] != 0)

    norm = np.hypot(*off.T) * cs / L
    for a, ok in moves:
        _add(res, ("uniform", 0, (), 0, 0), np.full(ok.sum(), -np.log(len(off))), a[ok] != 0)
        for b in BASELINE_BETA:
            lo = -b * norm
            _add(res, ("stay", b, (), 0, 0), (lo[a] - logsumexp(lo))[ok], a[ok] != 0)
            dev = -b * np.hypot(*(off[None] - off[a[:-1]][:, None]).transpose(2, 0, 1)) * cs / L
            lp = dev[np.arange(len(a) - 1), a[1:]] - logsumexp(dev, 1)
            ok2 = ok[1:] & ok[:-1]
            _add(res, ("const_vel", b, (), 0, 0), lp[ok2], a[1:][ok2] != 0)
    return res


def main():
    cfg = config_from_argv()
    out = save_run_metadata(cfg, step="pedestrian_fit")
    T = modelled_ratings(cfg).drop_duplicates("idx")
    groups = T.group.unique()
    rng = np.random.default_rng(cfg.pedestrian_fit.seed)
    test_groups = set(rng.choice(groups, len(groups) // 2, replace=False))
    res = parallel_map(cfg, _per_trajectory, zip(T.idx, T.file, T.src))

    rows = []
    for split in ["fit", "test"]:
        agg = {}
        for r, grp in zip(res, T.group):
            if (grp in test_groups) == (split == "test"):
                for k, v in r.items():
                    agg[k] = agg.get(k, 0) + v
        for (model, beta, eff, sw, sp), (ll, n, llm, nm) in agg.items():
            rows.append(dict(split=split, model=model, beta=beta, effort=str(list(eff)) if eff else "", switch=sw,
                             goal_spacing=sp,
                             ll_per_step=ll / n, ll_moving=llm / max(nm, 1), n=int(n), n_moving=int(nm)))
    df = pd.DataFrame(rows)
    df.to_csv(out / "pedestrian_fit.csv", index=False)
    fit = df[df.split == "fit"]
    keys = ["model", "beta", "effort", "switch", "goal_spacing"]
    best = fit.loc[fit.groupby("model").ll_per_step.idxmax(), keys]
    print("best on fit half, scored on held-out half:\n"
          + df[df.split == "test"].merge(best).round(4).to_string(index=False))
    gm = fit[fit.model == "goals"]
    for k in ["goal_spacing", "effort", "beta", "switch"]:
        print(f"\ngoal model on fit half, best over the rest, by {k}:\n"
              + gm.groupby(k)[["ll_per_step", "ll_moving"]].max().round(4).to_string())
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
