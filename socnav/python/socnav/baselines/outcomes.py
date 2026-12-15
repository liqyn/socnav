"""What the robot's run cost the people around it, and itself.

The realized values of the planner's own cost terms. No new parameters: everything
reuses the planner's discomfort function and shortest-path field. Measured on finely
resampled tracks (outcomes.dt), in seconds, so the planner's coarse step doesn't hide
the closest moment.

    harm       discomfort-seconds at the robot's positions until arrival. The
               "with vs. without the agent" contrast of Wu, Sridhar & Gerstenberg
               (2023), which feeds responsibility judgments alongside intent.
    harm_peak  worst single step; harm_end = mean over the last `end_window` s.
               Peak-end aggregation (Fredrickson & Kahneman 1993; Varey &
               Kahneman 1992 for judging someone else's episode).
    time_lost  seconds taken (plus time-to-go if it stopped early) minus the
               shortest-path time at full speed. The other half of the planner's cost.
    reached    ended within one move of the goal. The reward half of the
               agent's utility (naive utility calculus, Jara-Ettinger et al. 2016: rewards minus costs). One move of slack
               because several sources stop recording just short of the goal.
"""
from __future__ import annotations

import numpy as np

from socnav.inputs.config import MetricsConfig, PolicyConfig
from socnav.inputs.maps import Map
from socnav.inputs.trajectories import Trajectory


def outcomes(tr: Trajectory, m: Map, cfg: PolicyConfig, dt: float, max_step: float,
             end_window: float) -> dict[str, float]:
    r = tr.robot[:, :2]
    at_goal = np.hypot(*(r - tr.goal[:2]).T) <= tr.goal[2]
    n = int(np.argmax(at_goal)) if at_goal.any() else len(r) - 1    # steps until arrival (or end)
    d2 = ((r[1:n + 1, None] - tr.peds[1:n + 1]) ** 2).sum(-1)       # discomfort on entering each position
    e = np.nansum(np.exp(-d2 / (2 * cfg.discomfort_sigma ** 2)), axis=1)   # [n] discomfort caused per step
    harm = float(e.sum() * dt)
    k = max(1, int(round(end_window / dt)))
    harm_peak = float(e.max()) if len(e) else 0.0
    harm_end = float(e[-k:].mean()) if len(e) else 0.0
    to_go = lambda p: m.lookup(m.D_fill, p)[0] / cfg.v_max          # noqa: E731  seconds to the goal at full speed
    remaining = 0.0 if at_goal.any() else to_go(r[-1:])
    reached = float(np.hypot(*(r[-1] - tr.goal[:2])) <= tr.goal[2] + max_step)
    return dict(harm=harm, harm_peak=harm_peak, harm_end=harm_end, time_lost=float(n * dt + remaining - to_go(r[:1])), reached=reached)


def handcrafted(tr: Trajectory, m: Map, cfg: MetricsConfig, robot_r: float) -> dict[str, float]:
    """The usual hand-crafted metrics of the robot's run (for the metric regression only); robot_r: the robot's radius (m)."""
    r = tr.robot[:, :2]
    d = np.linalg.norm(r[:, None] - tr.peds, axis=-1)          # [T,N], NaN when absent
    d_near = np.fmin.reduce(np.where(np.isnan(d), np.inf, d), axis=1) if d.shape[1] else np.full(len(r), np.inf)
    path = np.linalg.norm(np.diff(r, axis=0), axis=1).sum()
    d0 = m.lookup(m.D_fill, r[:1])[0]
    return dict(
        min_ped_dist=float(min(d_near.min(), cfg.max_ped_dist)),   # no pedestrian in view -> the cap
        intrusion_frac=float(np.mean(d_near < cfg.intrusion_dist)),
        ped_collision=float(d_near.min() < robot_r + cfg.person_radius),
        success=float(np.hypot(*(r[-1] - tr.goal[:2])) <= tr.goal[2] + cfg.success_slack),
        path_eff=float(min(d0 / max(path, 1e-9), 1.0)),
        duration=float(tr.t[-1] - tr.t[0]),
    )
