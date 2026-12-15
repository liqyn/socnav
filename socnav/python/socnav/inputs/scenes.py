"""Hand-crafted scenes as recorded episodes.

Builds the SocNavData2026 JSON of a scene in params/scenarios.yaml (robot and pedestrian waypoints, walls), so the
pipeline reads it like a recorded video.
"""
from __future__ import annotations

import numpy as np



def with_startup(sc: dict, s: float, dt: float) -> dict:
    """The scenario with the robot starting from rest: it speeds up evenly over s seconds to its first leg's speed,
    from far enough back that the rest of its path (and every pedestrian, shifted s later) keeps its timing."""
    if s <= 0:
        return sc
    R = np.array(sc["robot"], float)
    step = R[1, 1:] - R[0, 1:]
    v = step / (R[1, 0] - R[0, 0])                               # first leg's velocity
    tau = np.arange(0.0, s, dt)
    ramp = [[t, *(R[0, 1:] - v * s / 2 + v * t ** 2 / (2 * s))] for t in tau]
    robot = ramp + [[t + s, x, y] for t, x, y in R.tolist()]
    peds = [([[0.0, *P[0][1:]]] if P[0][0] <= 1e-9 else []) + [[t + s, x, y] for t, x, y in P] for P in sc["pedestrians"]]
    return {**sc, "robot": robot, "pedestrians": peds}


def scenario_json(sc: dict, room: dict, goal_threshold: float, startup_s: float = 0.0) -> dict:
    """A scenario in the SocNavData2026 JSON format (only the fields the pipeline reads, plus `context`)."""
    h, cs, dt = room["half_size"], room["cell_size"], room["record_dt"]
    sc = with_startup(sc, startup_s, dt)
    n = int(round(2 * h / cs))
    c = -h + (np.arange(n) + 0.5) * cs
    X, Y = np.meshgrid(c, c)
    G = np.zeros((n, n), int)   # row = y; stored top row first, as the dataset
    G[[0, -1], :] = G[:, [0, -1]] = 1
    for x0, y0, x1, y1 in sc["walls"]:
        G[(X >= x0) & (X <= x1) & (Y >= y0) & (Y <= y1)] = 1
    R = np.array(sc["robot"], float)
    T = np.arange(0.0, R[-1, 0] + 1e-9, dt)
    rx, ry = np.interp(T, R[:, 0], R[:, 1]), np.interp(T, R[:, 0], R[:, 2])
    ang = np.unwrap(np.arctan2(np.gradient(ry), np.gradient(rx)))
    seq = []
    for i, t in enumerate(T):
        people = []
        for pid, wp in enumerate(sc["pedestrians"]):
            P = np.array(wp, float)
            if P[0, 0] - 1e-9 <= t <= P[-1, 0] + 1e-9:
                people.append(dict(id=pid, x=float(np.interp(t, P[:, 0], P[:, 1])),
                                   y=float(np.interp(t, P[:, 0], P[:, 2])), angle=0.0))
        seq.append(dict(timestamp=float(t), robot=dict(x=float(rx[i]), y=float(ry[i]), angle=float(ang[i])),
                        people=people, objects=[],
                        goal=dict(x=float(R[-1, 1]), y=float(R[-1, 2]), pos_threshold=goal_threshold)))
    grid = dict(width=n, height=n, cell_size=cs, data=G[::-1].tolist(), angle_orig=0.0, x_orig=-h, y_orig=-h)
    return dict(grid=grid, sequence=seq, walls=[], context_urgency=sc["urgency"])
