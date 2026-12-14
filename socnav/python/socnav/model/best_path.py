"""The best path a rater would have wanted, and how much worse the robot's path was.

A rater who values discomfort at lam seconds per unit judges a path by

    C(path) = urgency * time + lam * D,    D = w_peak * worst moment + (1 - w_peak) * total discomfort

where time includes the time still to go if the path never arrives. The best path minimises C in the same
scene: actions are judged against what the situation allowed (Csibra 2003; Dragan, Lee & Srinivasa 2013).

The best path depends only on x = lam / urgency, so it is tabulated on a grid of x.

The worst moment is not a sum over steps, so it is handled with ceilings c (0, a log grid and none):

    best(x) = min_c [ V_c + x * w_peak * c ]

where V_c is the cheapest path with no step above c under the per-step cost 1 + x (1 - w_peak) d.

The rater has seen the whole video, so pedestrians' paths are known. The recorded pedestrians stepped aside for
the real robot, so that step-aside is first undone (sidestep below), and the plans meet the pedestrians on their
robot-free paths. The robot's own path is scored against the recorded pedestrians.

Plans are made on the lattice at resample.dt and scored at outcomes.dt, retimed so they never exceed top speed,
the same way as the robot's own path. Time is time lost: total time (plus time to go) minus the shortest time
at top speed.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp

from socnav.model.lattice import Lattice, Robot


@dataclass(frozen=True)
class RegretConfig:
    ratios: tuple[float, ...]   # exchange rates x = lam / urgency (s per unit discomfort)
    w_peak: float               # weight of the worst moment in D
    n_caps: int                 # number of worst-moment ceilings, besides 0 and none
    avoid_w: float              # how strongly pedestrians step aside (scripts/inputs/discomfort_zone.py)
    avoid_sigma: float          # m, step-aside zone width
    return_rate: float          # fraction of a pedestrian's displacement kept each step
    zone_sigma: float = 0.5     # m, discomfort zone width
    zone_dt: float = 0.5        # s, step over which the robot's speed is measured
    v_quantile: float = 0.95    # top speed = this quantile of the robot's own speed (capped at v_max)
    lookahead_s: float = 3.0    # limited planner: s it plans ahead
    memory_s: float = 3.0       # limited planner: s it remembers someone out of sight
    speed_scale: float = 1.0    # limited planner: share of a person's last velocity it expects them to keep
    sample_s: float = 0.5       # limited planner: s between looks and discomfort checks
    free_route: bool = True     # cells on the robot's own route are passable (fills map gaps)
    checks_exact: int = 0       # if > 0, discomfort checks per move (else every sample_s)
    full_info: bool = True      # also plan in hindsight, knowing everyone's future
    full_with_fair: bool = True   # hindsight may also pick the limited planner's paths, so it is never worse
    keep_paths: bool = False    # also return each x's path (for the demo)
    horizon_margin_s: float = 0.0    # s planned beyond the recording
    hex_cell_min: float = 0.2   # m, smallest hex move; each move is one step at top speed
    mind_no_retreat: bool = False   # robot's mind: forbid moves away from the goal


def zone_k(P: np.ndarray, X: np.ndarray, sigma: float) -> np.ndarray:
    """Round discomfort zone exp(-d^2 / 2 sigma^2) of people at P [..., 2] around a robot at X [..., 2] (broadcast;
    NaN people give NaN)."""
    d = P - X
    r = np.hypot(d[..., 0], d[..., 1])
    return np.exp(-r ** 2 / (2 * sigma ** 2))


def demonstrated_speed(xy: np.ndarray, dt: float, cfg: "RegretConfig") -> float:
    """The robot's top speed as shown in this video: the v_quantile of its speed over zone_dt windows (NaN if the
    track is shorter than one window)."""
    lag = max(int(round(cfg.zone_dt / dt)), 1)
    if len(xy) <= lag:
        return float("nan")
    return float(np.quantile(np.hypot(*(xy[lag:] - xy[:-lag]).T) / (lag * dt), cfg.v_quantile))


START_FROM_REST = 0.2   # m/s: a robot slower than this over its first zone_dt window started from rest
START_MOVED = 0.03      # m: has moved (above tracking jitter)
START_RAMP_MAX = 4.0    # s: longest speed-up counted


def start_loss(xy: np.ndarray, dt: float, v_lim: float, cfg: "RegretConfig") -> float:
    """Seconds a robot starting from rest loses to speeding up, against one at top speed from the start: time from
    its first motion (first step more than START_MOVED m from where it stood) until its speed (over zone_dt windows,
    as demonstrated_speed) first reaches 0.9 v_lim, minus the distance covered then over v_lim. 0 if it was already
    moving. Standing before it moves stays the robot's own time lost. The plans start at top speed, so this is added
    to their time to compare like with like (an even speed-up over s seconds loses s / 2, whatever the path)."""
    lag = max(int(round(cfg.zone_dt / dt)), 1)
    xy = xy[np.isfinite(xy).all(1)]
    if len(xy) <= lag or not np.isfinite(v_lim) or v_lim <= 0:
        return 0.0
    v = np.hypot(*(xy[lag:] - xy[:-lag]).T) / (lag * dt)                          # v[i]: speed over steps i .. i + lag
    if v[0] >= START_FROM_REST:
        return 0.0
    moved = np.flatnonzero(np.hypot(*(xy - xy[0]).T) > START_MOVED)
    if not len(moved):
        return 0.0
    j = max(moved[0] - 1, 0)                                                     # last step standing
    cap = j + int(round(START_RAMP_MAX / dt))
    up = np.flatnonzero(v[j:cap] >= 0.9 * v_lim)
    k = min(j + up[0] + lag if len(up) else cap, len(xy) - 1)                     # end of that window (or the cap)
    return float(max((k - j) * dt - np.hypot(*np.diff(xy[j:k + 1], axis=0).T).sum() / v_lim, 0.0))


def move_xy(pol, lat) -> np.ndarray:
    """[A,2] (dx, dy) of each move: the lattice's own (hex) or the offsets times the cell size (square)."""
    return lat.steps if lat.steps is not None else pol.offsets[:, ::-1] * lat.cs


def lattice_disc_sub(pol: Robot, lat: Lattice, peds: np.ndarray, H: int, cfg: "RegretConfig"):
    """(mean, max) discomfort of each move into each cell at each step, [H+1, A, Hc, Wc] each (round zone of width
    zone_sigma), checked every sample_s or less along the move (robot and people moving straight between steps), so
    a long step does not skip a pass."""
    n = cfg.checks_exact or max(int(np.ceil(pol.dt / cfg.sample_s - 1e-9)), 1)
    P = _held(peds, H + 1)
    step = move_xy(pol, lat)                                                     # [A,2] move, (dx, dy)
    mean = np.zeros((H + 1, len(step)) + lat.free.shape, np.float32)
    top = np.zeros_like(mean)
    for t in range(H + 1):
        P1, P0 = P[t], P[max(t - 1, 0)]
        P0 = np.where(np.isnan(P0), P1, P0)                                     # appeared: where first seen
        ok = ~np.isnan(P1[:, 0])                                                 # gone at t: not counted
        if not ok.any():
            continue
        for s in range(1, n + 1):
            f = s / n
            p = (P0 + f * (P1 - P0))[ok]
            X = lat.centers[None] - (1 - f) * step[:, None, None, :]               # [A,Hc,Wc,2] robot along the move
            z = zone_k(p[None, None, None], X[..., None, :], cfg.zone_sigma)
            z = z.sum(-1)
            mean[t] += z / n
            np.maximum(top[t], z, out=top[t])
    return mean, top


def _moves(pol_offsets: np.ndarray, rc: np.ndarray, n: int) -> np.ndarray:
    """Index of the lattice move into each position 1..n (nearest offset, for tracked robot paths)."""
    d = np.diff(rc[:n + 1], axis=0)
    return ((d[:, None] - pol_offsets[None]) ** 2).sum(-1).argmin(1)


def step_disc(disc: np.ndarray, rc: np.ndarray, n: int, offsets=None) -> np.ndarray:
    """Discomfort charged on entering positions 1..n of a lattice path."""
    if not n:
        return np.zeros(0)
    t, r, c = np.arange(1, n + 1), rc[1:n + 1, 0], rc[1:n + 1, 1]
    return disc[t, r, c] if disc.ndim == 3 else disc[t, _moves(offsets, rc, n), r, c]


def path_cost(disc: np.ndarray, rc: np.ndarray, n: int, togo: float, w_peak: float, dt: float, offsets=None):
    """(time s, D) of a path on the lattice: rc [T,2] cells, n steps until arrival (or the end), togo steps
    still to go at the end. Discomfort is charged on entering each position, steps 1..n."""
    d = step_disc(disc, rc, n, offsets)
    peak = float(d.max()) if len(d) else 0.0
    return (n + togo) * dt, w_peak * peak + (1 - w_peak) * float(d.sum()) * dt


class BestPath:
    def __init__(self, policy: Robot, cfg: RegretConfig):
        self.pol, self.cfg = policy, cfg

    def _backward(self, lat: Lattice, disc, x, cap, H, V_end=None, disc_cap=None):
        """Cheapest additive cost-to-go (steps) for each (x, cap) pair at once; returns V list over t. At H the cost
        to go is V_end [pairs, Hc, Wc] if given, else steps to the goal ignoring people. disc_cap (default disc): the
        discomfort held to the cap (the worst moment within the move)."""
        disc_cap = disc if disc_cap is None else disc_cap
        P, INF = self.pol.pad, np.inf
        care = np.asarray(x, float) * (1 - self.cfg.w_peak) * self.pol.dt   # discomfort-seconds per step
        cap = np.asarray(cap, float)[:, None, None]
        V = np.broadcast_to(lat.togo if V_end is None else V_end, (len(care),) + lat.togo.shape).copy()
        V[:, lat.goal] = 0.0
        Vs = [None] * (H + 1)
        Vs[H] = V
        Hc, Wc = lat.free.shape

        def padded(d, dc):
            W = 1.0 + care[:, None, None] * d[None] + V
            W[(dc[None] > cap) | ~lat.free[None]] = INF
            return np.pad(W, ((0, 0), (P, P), (P, P)), constant_values=INF)
        for t in range(H - 1, -1, -1):
            Wp = padded(disc[t + 1], disc_cap[t + 1]) if disc.ndim == 3 else None
            Vn = np.full((len(care), Hc, Wc), INF)
            for a, (dr, dc) in enumerate(self.pol.offsets):
                Wa = Wp if Wp is not None else padded(disc[t + 1, a], disc_cap[t + 1, a])   # per move: checked along it
                np.minimum(Vn, Wa[:, P + dr:P + dr + Hc, P + dc:P + dc + Wc], out=Vn)
            Vn[:, lat.goal] = 0.0
            V = Vn
            Vs[t] = V
        return Vs

    def _rollout(self, lat, disc, Vs, j, x, cap, start, H, disc_cap=None):
        """Greedy path from `start` under V[j]; returns cells [n+1,2], steps to arrival, steps to go at H."""
        disc_cap = disc if disc_cap is None else disc_cap
        rc = np.array(start)
        path = [rc.copy()]
        care = x * (1 - self.cfg.w_peak) * self.pol.dt
        for t in range(H):
            if lat.goal[tuple(rc)]:
                return np.array(path), t, 0.0
            best, arg = np.inf, rc
            for a, (dr, dc) in enumerate(self.pol.offsets):
                r, c = rc[0] + dr, rc[1] + dc
                if not (0 <= r < lat.free.shape[0] and 0 <= c < lat.free.shape[1] and lat.free[r, c]):
                    continue
                d = disc[t + 1, r, c] if disc.ndim == 3 else disc[t + 1, a, r, c]
                dc = disc_cap[t + 1, r, c] if disc.ndim == 3 else disc_cap[t + 1, a, r, c]
                if dc <= cap:
                    q = 1.0 + care * d + Vs[t + 1][j, r, c]
                    if q < best:
                        best, arg = q, np.array([r, c])
            rc = arg
            path.append(rc.copy())
        return np.array(path), H, float(lat.togo[tuple(rc)])

    def caps(self, disc, extra=(), top=None):
        """0, a log grid up to the scene's largest discomfort (or `top`), `extra` peaks, and unbounded."""
        top = float(disc[1:].max()) if top is None else top
        mid = np.geomspace(1e-3 * top, top, self.cfg.n_caps) if top > 0 else np.zeros(0)
        return np.unique(np.concatenate([[0.0], mid, np.asarray(extra, float), [np.inf]]))

    def candidates(self, lat: Lattice, disc: np.ndarray, start, H: int, xs, peaks=(), disc_cap=None, end=None) -> list[tuple]:
        """Every path the capped planner finds for any x and cap: [(time s, D, cells)]. disc_cap (default disc):
        the discomfort held to the cap (the worst moment within the move). end: (mean, worst) discomfort [A, H, W]
        of moves with people frozen after the horizon; the cost to go at H is then frozen_value (goal the only
        way out), else steps to the goal ignoring people."""
        xs = np.asarray(xs, float)
        cs = self.caps(disc if disc_cap is None else disc_cap, peaks)
        care, capv = np.repeat(xs, len(cs)), np.tile(cs, len(xs))
        V_end = None
        if end is not None:
            from socnav.model.limited_knowledge import frozen_value   # imported here: it imports this module
            V_end = frozen_value(self.pol, lat, end[0], end[1], care * (1 - self.cfg.w_peak) * self.pol.dt, capv)
        Vs = self._backward(lat, disc, care, capv, H, V_end=V_end, disc_cap=disc_cap)
        out = []
        for j in np.flatnonzero(np.isfinite(Vs[0][:, start[0], start[1]])):
            path, n, togo = self._rollout(lat, disc, Vs, j, xs[j // len(cs)], cs[j % len(cs)], start, H, disc_cap)
            out.append(path_cost(disc, path, n, togo, self.cfg.w_peak, self.pol.dt, self.pol.offsets) + (path, n, togo))
        return out

def sidestep(base: np.ndarray, robot_xy: np.ndarray, cfg: RegretConfig, offsets: np.ndarray, cs: float) -> np.ndarray:
    """Displacement [T,N,2] of pedestrians walking `base` [T,N,2] (planner steps) away from a robot at robot_xy
    [T',2] (held at its last position): each step a person's displacement moves to the mean of a step
    distribution over lattice offsets, tilted by exp(-avoid_w * k), k the round zone of width avoid_sigma around
    the robot, then shrinks by return_rate."""
    T, N = base.shape[:2]
    dev = np.zeros((T, N, 2))
    if N == 0:
        return dev
    step = (offsets * cs)[:, ::-1]                                           # (row, col) -> (dx, dy)
    s2 = 2 * cfg.avoid_sigma ** 2
    d = np.zeros((N, 2))
    for t in range(1, T):
        r = robot_xy[min(t, len(robot_xy) - 1)]
        cand = base[t][:, None] + d[:, None] + step[None]                    # [N,A,2]
        k = np.exp(-((cand - r) ** 2).sum(-1) / s2)
        logit = -cfg.avoid_w * k - (step ** 2).sum(-1)[None] / (2 * cs ** 2)   # near the base step
        w = np.exp(logit - logsumexp(logit, 1, keepdims=True))
        ok = ~np.isnan(base[t, :, 0])
        d = np.where(ok[:, None], cfg.return_rate * (d + (w[..., None] * step[None]).sum(1)), 0.0)   # absent: reset
        dev[t] = d
    return dev


def robot_free(peds: np.ndarray, robot_xy: np.ndarray, cfg: RegretConfig, offsets: np.ndarray, cs: float,
               iters: int = 3) -> np.ndarray:
    """Displacement the real robot caused: dev with base = peds - dev, base = peds - sidestep(base, robot)."""
    dev = np.zeros_like(peds)
    for _ in range(iters):
        dev = np.nan_to_num(sidestep(peds - dev, robot_xy, cfg, offsets, cs))
    return dev


def to_rate(dev: np.ndarray, t_from: np.ndarray, t_to: np.ndarray) -> np.ndarray:
    """Displacements [T,N,2] at times t_from, linearly interpolated to times t_to."""
    out = np.zeros((len(t_to),) + dev.shape[1:])
    for n in range(dev.shape[1]):
        for j in range(2):
            out[:, n, j] = np.interp(t_to, t_from, dev[:, n, j])
    return out


def _held(P: np.ndarray, K: int) -> np.ndarray:
    """P [T,N,2] extended to K steps, each person held where last seen."""
    if K <= len(P):
        return P[:K]
    last = np.full(P.shape[1:], np.nan)
    for n in range(P.shape[1]):
        seen = np.flatnonzero(~np.isnan(P[:, n, 0]))
        if len(seen):
            last[n] = P[seen[-1], n]
    return np.concatenate([P, np.repeat(last[None], K - len(P), 0)])


def score_full(xy: np.ndarray, peds: np.ndarray, sigma: float, w_peak: float, dt: float, togo_s: float,
               shortest_s: float, parts: bool = False) -> tuple:
    """(time lost s, D) of positions xy [K,2] at full rate (arrival at the last one, or togo_s still to go),
    against pedestrians [T,N,2] at the same rate; discomfort charged on entering positions 1..K-1 (`parts`: also the
    worst moment and the total, D's two parts); round zone of width sigma."""
    P = _held(peds, len(xy))[1:]
    if len(xy) < 2:
        e = np.zeros(0)
    else:
        e = np.nansum(np.exp(-((xy[1:, None] - P) ** 2).sum(-1) / (2 * sigma ** 2)), axis=1)
    peak = float(e.max()) if len(e) else 0.0
    T, total = (len(xy) - 1) * dt + togo_s - shortest_s, float(e.sum()) * dt
    return (T, w_peak * peak + (1 - w_peak) * total) + ((peak, total) if parts else ())


def path_xy(lat: Lattice, cells: np.ndarray, n: int, dt: float, dt_full: float, v_max: float) -> np.ndarray:
    """Lattice path's positions up to step n at steps of dt_full, retimed so no move is faster than v_max (a lattice
    step takes max(dt, length / v_max)): the best path is one the robot could have driven."""
    xy = cells[:n + 1] if cells.dtype.kind == "f" else lat.centers[cells[:n + 1, 0], cells[:n + 1, 1]]   # float: positions
    t = np.concatenate([[0.0], np.cumsum(np.maximum(dt, np.hypot(*np.diff(xy, axis=0).T) / v_max))])
    s = np.arange(0, t[-1] + 1e-9, dt_full)
    return np.stack([np.interp(s, t, xy[:, 0]), np.interp(s, t, xy[:, 1])], 1)
