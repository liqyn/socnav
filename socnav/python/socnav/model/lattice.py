"""The hex lattice the best paths are planned on, the robot's moves, and line of sight (walls and furniture block it)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from socnav.inputs.config import GridConfig, PedestrianConfig, PolicyConfig
from socnav.inputs.maps import Map
from socnav.inputs.trajectories import Trajectory


@dataclass
class Lattice:
    free: np.ndarray       # [Hc,Wc]
    goal: np.ndarray       # [Hc,Wc]
    togo: np.ndarray       # [Hc,Wc] shortest-path distance to goal in steps at full speed
    centers: np.ndarray    # [Hc,Wc,2]
    origin: np.ndarray     # [2] x, y of the lattice corner
    cs: float
    steps: np.ndarray | None = None   # [A,2] (dx, dy) of each move (hex); None: square, offsets * cs
    hex_off: int | None = None        # hex: column index of axial q = 0 (rows are axial r)

    def cell(self, xy: np.ndarray) -> np.ndarray:
        """World points [...,2] -> integer (row, col) [...,2], clipped to the lattice."""
        if self.hex_off is not None:      # nearest hex centre: axial coordinates, then cube rounding
            r = (xy[..., 1] - self.origin[1]) / (self.cs * np.sqrt(3) / 2) - 0.5
            q = (xy[..., 0] - self.origin[0]) / self.cs - 0.5 - r / 2
            s = -q - r
            Q, R, S = np.round(q), np.round(r), np.round(s)
            dq, dr, ds = np.abs(Q - q), np.abs(R - r), np.abs(S - s)
            Q = np.where((dq > dr) & (dq > ds), -R - S, Q)
            R = np.where(~((dq > dr) & (dq > ds)) & (dr > ds), -Q - S, R)
            rc = np.stack([R, Q + self.hex_off], -1).astype(int)
        else:
            rc = np.floor((xy[..., ::-1] - self.origin[::-1]) / self.cs).astype(int)
        return np.clip(rc, 0, np.array(self.free.shape) - 1)


HEX_MOVES = np.array([(0, 0), (0, 1), (0, -1), (1, 0), (-1, 0), (1, -1), (-1, 1)])   # (dr, dc) axial; index 0 = stay


def free_route(lat: Lattice, robot_xy: np.ndarray) -> None:
    """Mark every cell along the robot's driven route free (and the goal): it evidently got through."""
    xy = robot_xy[np.isfinite(robot_xy).all(1)]
    if len(xy) > 1:                       # fill in between samples, so no cell along the way is skipped
        n = np.maximum(np.ceil(np.hypot(*np.diff(xy, axis=0).T) / (lat.cs / 2)).astype(int), 1)
        xy = np.concatenate([a + np.linspace(0, 1, k, endpoint=False)[:, None] * (b - a)
                             for a, b, k in zip(xy[:-1], xy[1:], n)] + [xy[-1:]])
    rc = lat.cell(xy)
    lat.free[rc[:, 0], rc[:, 1]] = True
    if lat.hex_off is None:                                    # square lattice: a diagonal move also frees the
        corner = (np.abs(np.diff(rc, axis=0)) > 0).all(1)      # cell beside it
        lat.free[rc[1:][corner, 0], rc[:-1][corner, 1]] = True
    lat.free |= lat.goal


def hex_lattice(m: Map, tr: Trajectory, cs: float, v: float, dt: float, free: bool = True) -> Lattice:
    """Hexagonal lattice of spacing cs over the map, one neighbour along +x: rows are axial r, columns axial q
    (shifted by hex_off), so a move is a fixed (dr, dc) shift as on the square lattice and all six are cs long."""
    x0, y0, fcs = m.meta
    w, h = m.free.shape[1] * fcs, m.free.shape[0] * fcs
    dy = cs * np.sqrt(3) / 2
    oy = y0 - dy                          # one row below the map and one above: the rows' pointed edges leave gaps
    Hc = int(np.ceil(h / dy)) + 2
    off = int(np.ceil(Hc / 2)) + 1
    Wc = int(np.ceil(w / cs)) + off + 2
    R, Q = np.meshgrid(np.arange(Hc), np.arange(Wc) - off, indexing="ij")
    centers = np.stack([x0 + cs * (Q + R / 2 + 0.5), oy + dy * (R + 0.5)], -1)
    steps = np.stack([cs * (HEX_MOVES[:, 1] + HEX_MOVES[:, 0] / 2), dy * HEX_MOVES[:, 0]], -1)
    lat = Lattice(free=m.lookup(m.free, centers),
                  goal=np.hypot(*(centers - tr.goal[:2]).transpose(2, 0, 1)) <= max(tr.goal[2], cs / np.sqrt(3)),
                  togo=m.lookup(m.D_fill, centers) / (v * dt), centers=centers, origin=np.array([x0, oy]), cs=cs,
                  steps=steps, hex_off=off)
    if free:                              # free: the robot's driven route passable; else only the goal
        free_route(lat, tr.robot[:, :2])
    else:
        lat.free |= lat.goal
    return lat


class Robot:
    """The robot's moves, its lattice, and what it can see."""
    def __init__(self, cfg: PolicyConfig, grid: GridConfig, dt: float, peds: PedestrianConfig):
        self.cfg, self.grid, self.dt, self.peds = cfg, grid, dt, peds
        r = int(np.floor(grid.max_step / grid.cell_size))
        off = [(dr, dc) for dr in range(-r, r + 1) for dc in range(-r, r + 1)
               if np.hypot(dr, dc) * grid.cell_size <= grid.max_step]
        off.sort(key=lambda o: (o != (0, 0), o))          # index 0 = stay
        self.offsets = np.array(off)
        self.pad = r

    # ------------------------------------------------------------ scene
    def lattice(self, m: Map, tr: Trajectory) -> Lattice:
        x0, y0, fcs = m.meta
        cs = self.grid.cell_size
        Hc, Wc = int(m.free.shape[0] * fcs / cs), int(m.free.shape[1] * fcs / cs)
        X, Y = np.meshgrid(x0 + (np.arange(Wc) + 0.5) * cs, y0 + (np.arange(Hc) + 0.5) * cs)
        centers = np.stack([X, Y], -1)
        lat = Lattice(free=m.lookup(m.free, centers),
                      # at least one lattice centre lies in the goal (src3 goals have threshold 0)
                      goal=np.hypot(X - tr.goal[0], Y - tr.goal[1]) <= max(tr.goal[2], cs / np.sqrt(2)),
                      togo=m.lookup(m.D_fill, centers) / (self.cfg.v_max * self.dt),
                      centers=centers, origin=np.array([x0, y0]), cs=cs)
        free_route(lat, tr.robot[:, :2])      # cells the robot passed through were evidently reachable
        return lat

    def _visible(self, m: Map, robot_xy: np.ndarray, P: np.ndarray) -> np.ndarray:
        tracked = ~np.isnan(P[..., 0])
        if self.peds.perception == "omniscient" or not P.shape[1]:
            return tracked
        if self.peds.perception not in ("isovist", "isovist_walls"):
            raise ValueError(f"unknown perception {self.peds.perception!r}")
        occl = m.clearance if self.peds.perception == "isovist" else m.wall_clearance   # walls only (as in Baker et al. 2017)
        # fixed number of samples per sight line, so a percept doesn't depend on what else is evaluated
        k = int(np.ceil(np.hypot(*m.clearance.shape) * 2)) + 2
        f = np.linspace(0.0, 1.0, k)[1:-1]                                       # interior points of the sight line
        out = np.zeros(tracked.shape, bool)
        for i in range(0, len(P), 16):                                           # chunks bound memory
            a = robot_xy[i:i + 16, None, :]                                     # [t,1,2]
            d = np.where(tracked[i:i + 16, :, None], P[i:i + 16], a) - a        # [t,N,2]
            pts = a[:, :, None] + f[None, None, :, None] * d[:, :, None]
            clear = m.lookup(occl, pts.reshape(-1, 2)).reshape(pts.shape[:3]) > 0
            out[i:i + 16] = clear.all(-1)
        return tracked & out


def make_robot(cfg) -> Robot:
    """The robot as the rater pictures it, from the run config."""
    return Robot(cfg.policy, cfg.grid, cfg.resample.dt, cfg.pedestrians)
