"""What the robot values, read from its moves.

At each planner step the robot knows what the rater's best path knows (model/limited_knowledge.py: people in its line of
sight, looked at every sample_s, remembered for memory_s, walking on at speed_scale times their last seen velocity) and moves. A robot that trades x seconds per unit
of discomfort picks move a with probability proportional to exp(-beta Q_x(a)), Q_x the planner's cost of a and the
best plan after it (steps). Its recorded move lies between lattice moves, so each lattice move is weighted by how
close its end is to where the robot went: the robot's step is its chosen move's end plus round Gaussian noise of
width SPREADS (in cells), p(step) = sum_a pi(a | x, beta) N(step; end_a, s^2). People are as recorded (the robot
faced the real ones). beta and the spread are chosen together by marginal likelihood over all robots.

    python scripts/robots_mind/robot_steps.py table params/setup.yaml <planner yaml> <out npz> [run.workers=2]
    python scripts/robots_mind/robot_steps.py posterior <steps npz> <ratings csv> <out csv> <out txt>
    python scripts/robots_mind/robot_steps.py patch params/setup.yaml <planner yaml> <steps npz> <idx,idx,...>   (rerun rows)
"""
import dataclasses
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.special import logsumexp

import socnav.model.run_paths as run_paths
from socnav.model.limited_knowledge import UNSETTLED, Knowledge, q_values, steps
from socnav.model.best_path import RegretConfig, demonstrated_speed, move_xy, zone_k

def met(kn, robot_f: np.ndarray, t: int, dtf: float, rg) -> float:
    """Worst discomfort the robot really met over planner step t -> t+1: its recorded full-rate positions against
    the recorded people (round zone, as score_full)."""
    worst, last = 0.0, len(robot_f) - 1
    for f in range(t * kn.k + 1, (t + 1) * kn.k + 1):
        X = robot_f[min(f, last)]
        p = kn.Pf[f]
        p = p[~np.isnan(p[:, 0])]
        if len(p):
            worst = max(worst, float(zone_k(p, X, rg.zone_sigma).sum()))
    return worst


def retreat(lat, rc, off) -> np.ndarray:
    """[A] Moves from cell rc that end farther from the goal along the route (lat.togo)."""
    out = np.zeros(len(off), bool)
    for a, (dr, dc) in enumerate(off):
        r, c = rc[0] + dr, rc[1] + dc
        if 0 <= r < lat.togo.shape[0] and 0 <= c < lat.togo.shape[1]:
            out[a] = lat.togo[r, c] > lat.togo[tuple(rc)] + 1e-9
    return out


SKIPPED = [0, 0]   # planner steps not read (fewer than two possible moves), and as many without mind_no_retreat; per worker


SPREADS = np.array([0.1, 0.14, 0.2, 0.28, 0.4, 0.57, 0.8, 1.0, 1.4, 2.0])   # cells: how far the robot's step lands
                                                                          #   from its move's end (fitted)
BETAS = np.exp(np.linspace(np.log(0.01), np.log(1000), 36))   # per second of cost, log-spaced; the same in every video, whatever its step


def step_loglik(pol, m, lat, robot: np.ndarray, robot_f: np.ndarray, peds_f: np.ndarray, dtf: float, n: int,
                rg) -> np.ndarray:
    """[S, B, X] log p(the robot's n steps | x, beta, spread) on SPREADS x BETAS x rg.ratios (robot_f, peds_f: the same at the full rate
    dtf, for where it looked from and what it saw)."""
    xs, off, cs = np.asarray(rg.ratios, float), pol.offsets, lat.cs
    L = steps(rg.lookahead_s, pol.dt)
    kn = Knowledge(pol, m, peds_f, dtf, rg, n + 2)
    LL, peak = np.zeros((len(SPREADS), len(BETAS), len(xs))), 0.0
    ends = move_xy(pol, lat)                                                 # (dx, dy) of each move
    for t in range(n):
        rc = lat.cell(robot[t])
        kn.catch_up(t, lambda f: robot_f[min(f, len(robot_f) - 1)])
        Q = q_values(pol, lat, rc, kn.forecast(t, L), peak, xs, rg)          # [X, A]
        SKIPPED[1] += int(np.isfinite(Q[0]).sum() < 2)
        if rg.mind_no_retreat:
            Q = np.where(retreat(lat, rc, off)[None], np.inf, Q)
        ok = np.isfinite(Q[0])
        if ok.sum() < 2:
            SKIPPED[0] += 1
            continue
        d2 = ((robot[t + 1] - robot[t] - ends) ** 2).sum(1)
        sd = SPREADS * cs                                                     # [S] m
        w = -d2[None] / (2 * sd[:, None] ** 2) - np.log(2 * np.pi * sd[:, None] ** 2)   # [S, A] log N(step; end_a, sd^2)
        w = np.where(ok[None], w, -np.inf)
        Qk = np.where(ok[None], Q - Q[:, ok].min(1, keepdims=True), np.inf)
        z = -BETAS[:, None, None] * Qk[None] * pol.dt                        # [B, X, A], Q in steps -> seconds
        z = np.where(ok[None, None], z, -np.inf)
        LL += logsumexp(z[None] + w[:, None, None], axis=3) - logsumexp(z, axis=2)[None]
        peak = max(peak, met(kn, robot_f, t, dtf, rg))
    return LL


def per_video(cfg, item):
    idx, file, src, rg = item
    cfg = cfg.for_source(src)
    m = run_paths.load_map(cfg, idx, file)
    tf = run_paths.load_trajectory(cfg, idx, file, cfg.outcomes.dt)
    v_lim = cfg.policy.v_max
    v = demonstrated_speed(tf.robot[:, :2], cfg.outcomes.dt, rg)     # the speed this robot has shown
    v_lim = min(v, v_lim) if np.isfinite(v) and v > 0 else v_lim
    cfg = dataclasses.replace(cfg, policy=dataclasses.replace(cfg.policy, v_max=v_lim))
    dtp, tp, pol, lat = run_paths.planner_setup(cfg, idx, file, m, v_lim, rg)
    r = tp.robot[:, :2]
    at = lat.goal[tuple(lat.cell(r).T)]
    n = int(np.argmax(at)) if at.any() else len(r) - 1
    u0, s0, s1 = UNSETTLED[0], SKIPPED[0], SKIPPED[1]                       # per video: workers keep their own count
    ll = step_loglik(pol, m, lat, r, tf.robot[:, :2], tf.peds, cfg.outcomes.dt, n, rg)
    return dict(loglik=ll.astype(np.float32), n=n, unsettled=UNSETTLED[0] - u0, skipped=SKIPPED[0] - s0, skipped_free=SKIPPED[1] - s1)


def table(rpath, out):
    from socnav.inputs.common import config_from_argv, modelled_ratings, parallel_map
    cfg = config_from_argv()
    rg = RegretConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in yaml.safe_load(open(rpath)).items()})
    T = modelled_ratings(cfg).drop_duplicates("idx")
    out = Path(out)
    ck = out.with_suffix(".partial.pkl")
    res = pickle.loads(ck.read_bytes()) if ck.exists() else {}
    todo = T[~T.idx.isin(list(res))]
    if os.environ.get("SOCNAV_REVERSE"):   # a second machine works the list from the other end; partial.pkl files merge by idx
        todo = todo.iloc[::-1]
    print(f"{len(res)} videos from checkpoint, {len(todo)} to go", flush=True)

    def done(i, r):
        res[todo.idx.iloc[i]] = r
        if len(res) % 50 == 0:
            ck.write_bytes(pickle.dumps(res))
    parallel_map(cfg, per_video, [(i, f, s, rg) for i, f, s in zip(todo.idx, todo.file, todo.src)], done)
    ck.write_bytes(pickle.dumps(res))
    keys = list(res)
    np.savez_compressed(out, idx=np.array(keys), ratios=np.array(rg.ratios), betas=BETAS, spreads=SPREADS,
                        loglik=np.stack([res[i]["loglik"] for i in keys]), n=np.array([res[i]["n"] for i in keys]))
    print(f"unsettled frozen_value calls: {sum(res[i].get('unsettled', 0) for i in keys)}")
    print(f"steps not read (fewer than two possible moves): {sum(res[i].get('skipped', 0) for i in keys)} of {sum(res[i]['n'] for i in keys)} "
          f"(without mind_no_retreat: {sum(res[i].get('skipped_free', 0) for i in keys)})")
    print(f"wrote {out}")


def patch(rpath, path, ids):
    """Rerun some videos' rows of a finished steps table with the current code; prints each row's log-likelihood
    at the table's best beta (max over x) before and after."""
    from socnav.inputs.common import config_from_argv, modelled_ratings, parallel_map
    cfg = config_from_argv()
    rg = RegretConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in yaml.safe_load(open(rpath)).items()})
    V = modelled_ratings(cfg).drop_duplicates("idx").set_index("idx")
    Z = dict(np.load(path))
    assert "spreads" not in Z, "patch: tables with a spread grid not supported"
    ids = [int(i) for i in ids.split(",")]
    b = int(np.argmax(logsumexp(Z["loglik"] - np.log(len(Z["ratios"])), axis=2).sum(0)))
    res = parallel_map(cfg, per_video, [(i, V.file[i], V.src[i], rg) for i in ids])
    pos = {int(i): j for j, i in enumerate(Z["idx"])}
    for i, r in zip(ids, res):
        j = pos[i]
        print(f"{i} {V.src[i]}: steps {Z['n'][j]} -> {r['n']}, log-lik (best x, beta {Z['betas'][b]:.3g}) "
              f"{Z['loglik'][j, b].max():.1f} -> {r['loglik'][b].max():.1f}", flush=True)
        Z["loglik"][j], Z["n"][j] = r["loglik"], r["n"]
    np.savez_compressed(path, **Z)
    print(f"patched {len(ids)} rows of {path}")


def posterior_at(LL: np.ndarray, b: int) -> np.ndarray:
    """[V, X] posterior over the robot's x at BETAS[b], log-uniform prior on the grid."""
    L = LL[:, b]
    return np.exp(L - logsumexp(L, axis=1, keepdims=True))


def posterior(steps, ratings, out_csv, out_txt):
    Z = np.load(steps)
    xs, LL, betas = Z["ratios"], Z["loglik"].astype(float), Z["betas"]
    spreads = Z["spreads"] if "spreads" in Z else None
    if spreads is not None:                                                  # [V, S, B, X]: spread and beta together
        mls = logsumexp(LL - np.log(len(xs)), axis=3).sum(0)                 # [S, B]
        si, b = np.unravel_index(int(np.argmax(mls)), mls.shape)
        LL, ml = LL[:, si], mls[si]
    else:
        ml = logsumexp(LL - np.log(len(xs)), axis=2).sum(0)                 # [B] marginal likelihood
        b = int(np.argmax(ml))
    post = posterior_at(LL, b)
    P = pd.DataFrame(post, columns=[f"rx@{x:g}" for x in xs]); P.insert(0, "idx", Z["idx"])
    R = pd.read_csv(ratings)
    R = R.drop(columns=[c for c in R.columns if c.startswith("rx@")]).merge(P, on="idx", how="left")
    assert R.filter(like="rx@").notna().all().all()
    R.to_csv(out_csv, index=False)
    mlx = (post * np.log(xs)).sum(1)
    sd = np.sqrt((post * (np.log(xs)[None] - mlx[:, None]) ** 2).sum(1))
    lines = [f"beta grid max at {betas[b]:.3g} per second (edge of grid: {b in (0, len(betas) - 1)}); log-lik {ml[b]:.1f}",
             f"videos {len(post)}; posterior max >= 0.9 on one x: {(post.max(1) >= 0.9).mean():.1%}; "
             f"posterior sd of log x: median {np.median(sd):.2f} (prior {np.log(xs).std():.2f})",
             f"robot's x, posterior mean of log x: median exp {np.exp(np.median(mlx)):.3g} s/unit D, "
             f"IQR [{np.exp(np.quantile(mlx, .25)):.3g}, {np.exp(np.quantile(mlx, .75)):.3g}]",
             "beta profile: " + ", ".join(f"{bb:.3g}:{m:.0f}" for bb, m in zip(betas[::3], ml[::3]))]
    if spreads is not None:
        lines = [f"spread fit: {spreads[si]:g} cells (edge of grid: {si in (0, len(spreads) - 1)}); profile (best beta each): "
                 + ", ".join(f"{sp:g}:{m:.0f}" for sp, m in zip(spreads, mls.max(1)))] + lines
    print("\n".join(lines)); open(out_txt, "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    if sys.argv[1] == "table":
        rpath, out = sys.argv[3], sys.argv[4]
        sys.argv = [sys.argv[0], sys.argv[2]] + sys.argv[5:]
        table(rpath, out)
    elif sys.argv[1] == "patch":
        rpath, path, ids = sys.argv[3:6]
        sys.argv = [sys.argv[0], sys.argv[2]] + sys.argv[6:]
        patch(rpath, path, ids)
    else:
        posterior(*sys.argv[2:6])
