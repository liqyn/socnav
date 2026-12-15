"""Occupancy map and shortest-path distance-to-goal field (Dijkstra over any-angle moves). Cached per trajectory.

All grids are axis-aligned (angle_orig 0). The dataset stores the top row (largest y) first, as its view_data.py
draws it; it is flipped on reading, so here row = y and col = x. Objects are taken from the first frame
(static except src1, whose objects move), the goal from the last.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import gcd
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

from socnav.inputs.config import Config
from socnav.inputs.cache import cache_dir, cached_npz
from socnav.inputs.trajectories import raw_json

VERSION = 10  # cache version
ANY_R = 6    # longest move of the distance field, cells (within ~0.5% of the true any-angle distance)


@dataclass
class Map:
    D: np.ndarray      # [H,W] shortest-path distance to the goal region (m); inf if unreachable
    D_fill: np.ndarray # [H,W] D, with unreachable cells given the value of the nearest reachable cell
                       #       (recorded positions sometimes sit inside the inflated obstacle margin)
    free: np.ndarray   # [H,W] robot centre may be here (clearance > robot radius)
    clearance: np.ndarray  # [H,W] distance to the nearest wall/object (m)
    wall_clearance: np.ndarray  # [H,W] distance to the nearest wall only (m); objects (furniture) excluded
    meta: np.ndarray   # [3] x_orig, y_orig, cell_size

    def lookup(self, field: np.ndarray, xy: np.ndarray) -> np.ndarray:
        """Nearest-cell value of `field` at world points xy[...,2]; out of bounds -> inf / False."""
        x0, y0, cs = self.meta
        c = np.floor((xy[..., 0] - x0) / cs).astype(int)
        r = np.floor((xy[..., 1] - y0) / cs).astype(int)
        ok = (r >= 0) & (c >= 0) & (r < field.shape[0]) & (c < field.shape[1])
        out = np.full(xy.shape[:-1], np.inf if field.dtype.kind == "f" else False, dtype=field.dtype)
        out[ok] = field[r[ok], c[ok]]
        return out


@lru_cache(maxsize=None)
def _dir(caches: Path, radius: float) -> Path:
    return cache_dir(caches, "map", dict(version=VERSION, robot_radius=radius))


def load_map(cfg: Config, idx: int, file: str) -> Map:
    d = _dir(cfg.paths.caches, cfg.map.robot_radius)

    def build():
        j = raw_json(cfg, file)
        return _build(j, robot_radius(j, cfg.map.robot_radius))
    return Map(**cached_npz(d, str(idx), build))


def robot_radius(d: dict, default: float) -> float:
    """Half the recorded robot's width (m); `default` (the setup's map.robot_radius) for scenes that record no shape."""
    sh = d["sequence"][0]["robot"].get("shape")
    return sh["width"] / 2 if sh else default


def grid_array(grid: dict) -> np.ndarray:
    """The grid's cells with row = y (the dataset stores the top row first)."""
    return np.array(grid["data"])[::-1]


def cell_centers(grid: dict, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    cs = grid["cell_size"]
    xs = grid["x_orig"] + (np.arange(shape[1]) + 0.5) * cs   # col -> x
    ys = grid["y_orig"] + (np.arange(shape[0]) + 0.5) * cs   # row -> y
    return np.meshgrid(xs, ys)


def rasterize_objects(objects: list[dict], X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Rectangles: length along the object's local x, width along local y (verified: the swapped
    convention puts recorded robot/pedestrian positions inside tables). Circles: diameter = width."""
    occ = np.zeros(X.shape, bool)
    for o in objects:
        dx, dy = X - o["x"], Y - o["y"]
        if o["shape"]["type"] == "circle":
            occ |= dx**2 + dy**2 <= (o["shape"]["width"] / 2) ** 2
        else:
            c, s = np.cos(-o["angle"]), np.sin(-o["angle"])
            lx, ly = c * dx - s * dy, s * dx + c * dy
            occ |= (np.abs(lx) <= o["shape"]["length"] / 2) & (np.abs(ly) <= o["shape"]["width"] / 2)
    return occ


def _build(d: dict, radius: float) -> dict[str, np.ndarray]:
    g = d["grid"]
    if g["angle_orig"] != 0.0:
        raise NotImplementedError("rotated grids")
    G = grid_array(g)
    cs = g["cell_size"]
    X, Y = cell_centers(g, G.shape)
    # 1 = wall, -1 = unmapped (not an obstacle)
    occ = (G == 1) | rasterize_objects(d["sequence"][0]["objects"], X, Y)
    clearance = ndimage.distance_transform_edt(~occ) * cs
    free = clearance > radius
    goal = d["sequence"][-1]["goal"]
    r_goal = max(goal["pos_threshold"], goal.get("pos_th", 0.0), cs)   # src3 gives pos_th
    in_goal = (X - goal["x"]) ** 2 + (Y - goal["y"]) ** 2 <= r_goal ** 2
    free |= in_goal & ~occ   # keep the goal region reachable even next to an obstacle
    # if the robot drove through it, it was passable (inflation can seal a doorway it used)
    r = np.array([[s["robot"]["x"], s["robot"]["y"]] for s in d["sequence"]])
    seg = np.linalg.norm(np.diff(r, axis=0), axis=1)
    k = np.maximum(1, np.ceil(seg / (cs / 2)).astype(int))
    path = np.concatenate([r[i] + np.linspace(0, 1, k[i], endpoint=False)[:, None] * (r[i + 1] - r[i])
                           for i in range(len(seg))] + [r[-1:]])
    pc = np.floor((path[:, 0] - g["x_orig"]) / cs).astype(int)
    pr = np.floor((path[:, 1] - g["y_orig"]) / cs).astype(int)
    ok = (pr >= 0) & (pc >= 0) & (pr < G.shape[0]) & (pc < G.shape[1])
    free[pr[ok], pc[ok]] = True

    D = dijkstra(any_angle_graph(free, cs), directed=False, indices=np.flatnonzero(in_goal & free),
                 min_only=True).reshape(G.shape)
    bad = ~np.isfinite(D)
    _, (ri, ci) = ndimage.distance_transform_edt(bad, return_indices=True)
    return dict(D=D.astype(np.float32), D_fill=D[ri, ci].astype(np.float32), free=free,
                clearance=clearance.astype(np.float32),
                wall_clearance=(ndimage.distance_transform_edt(G != 1) * cs).astype(np.float32), meta=np.array([g["x_orig"], g["y_orig"], cs]))


def any_angle_graph(free: np.ndarray, cs: float, R: int = ANY_R):
    """Undirected graph over free cells: every move up to R cells, one per direction, whose straight line stays on
    free cells (sampled twice per cell crossed, rounded symmetrically so no direction is favoured); weight = length.
    The 8-neighbour graph overstates a straight route by up to 8% (at 22.5 deg); this is within ~0.5%."""
    H, W = free.shape
    node = np.arange(H * W).reshape(H, W)
    rnd = lambda v: int(np.sign(v) * np.floor(abs(v) + 0.5 - 1e-9))   # noqa: E731
    rows, cols, w = [], [], []
    for dr, dc in [(dr, dc) for dr in range(0, R + 1) for dc in range(-R, R + 1)
                   if (dr > 0 or dc > 0) and gcd(dr, abs(dc)) == 1 and np.hypot(dr, dc) <= R]:
        a = (slice(0, H - dr), slice(max(0, -dc), W - max(0, dc)))
        ok = free[a].copy()
        n = 2 * max(dr, abs(dc))
        for s in range(1, n + 1):
            rr, cc = rnd(s / n * dr), rnd(s / n * dc)
            ok &= free[rr:H - dr + rr, max(0, -dc) + cc:W - max(0, dc) + cc]
        b = (slice(dr, H), slice(max(0, dc), W - max(0, -dc)))
        rows.append(node[a][ok])
        cols.append(node[b][ok])
        w.append(np.full(ok.sum(), cs * np.hypot(dr, dc)))
    return coo_matrix((np.concatenate(w), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(H * W, H * W)).tocsr()


def grid_graph(free: np.ndarray, cs: float):
    """Sparse 8-connected graph over free cells; edge weight = metric step length."""
    H, W = free.shape
    node = np.arange(H * W).reshape(H, W)
    rows, cols, w = [], [], []
    for dr, dc in [(0, 1), (1, 0), (1, 1), (1, -1)]:
        a = (slice(0, H - dr), slice(max(0, -dc), W - max(0, dc)))
        b = (slice(dr, H), slice(max(0, dc), W - max(0, -dc)))
        m = free[a] & free[b]
        rows.append(node[a][m])
        cols.append(node[b][m])
        w.append(np.full(m.sum(), cs * np.hypot(dr, dc)))
    return coo_matrix((np.concatenate(w), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(H * W, H * W)).tocsr()
