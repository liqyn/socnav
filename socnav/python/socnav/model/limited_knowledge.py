"""The best paths of a planner that knows only what the robot could know at each moment.

The limited planner uses the same lattice, moves and costs as model/best_path.py. At each step it:
  - sees the pedestrians in its line of sight, every sample_s;
  - remembers each where last seen, walking on at their last seen velocity, and forgets them after memory_s;
  - plans lookahead_s ahead on that forecast, then on to the goal with everyone held where they will be;
  - takes the first move (on a near-tie it keeps its previous move, so it does not rock back and forth).
It is run against the pedestrians' robot-free paths, once per exchange rate x, and each path is scored as the
robot's is.
"""
from __future__ import annotations

import numpy as np

from socnav.model.lattice import Lattice
from socnav.model.best_path import BestPath, _held, lattice_disc_sub, move_xy, zone_k

TIE = 1e-6        # steps; a move this close to the best counts as tied


def steps(s: float, dt: float) -> int:
    """Fewest planner steps of dt covering s seconds (at least one): every time setting means the same seconds
    whatever the step."""
    return max(int(np.ceil(s / dt - 1e-9)), 1)


NO_EXIT = [0]       # hindsight videos whose goal can't be reached on the map
UNSETTLED = [0]   # frozen_value calls that hit the sweep limit before settling (should stay 0)


def _crop(lat: Lattice, rc, R: int):
    """The part of the lattice within R cells of rc, and its corner (row, col)."""
    r0, c0 = max(rc[0] - R, 0), max(rc[1] - R, 0)
    r1, c1 = min(rc[0] + R + 1, lat.free.shape[0]), min(rc[1] + R + 1, lat.free.shape[1])
    s = np.s_[r0:r1, c0:c1]
    return Lattice(free=lat.free[s], goal=lat.goal[s], togo=lat.togo[s], centers=lat.centers[s],
                   origin=lat.origin, cs=lat.cs, steps=lat.steps, hex_off=lat.hex_off), np.array([r0, c0])


class Knowledge:
    """What the robot knows about the pedestrians Pf [T,N,2] (full rate dtf; planner step t is full-rate step
    t dt/dtf): who it has seen, where and how fast. It looks every sample_s, on a fixed clock, whatever the step."""

    def __init__(self, pol, m, Pf: np.ndarray, dtf: float, rg, T: int):
        self.pol, self.m, self.dtf, self.mem_s, self.a = pol, m, dtf, rg.memory_s, rg.speed_scale
        self.g, self.k = int(round(rg.sample_s / dtf)), int(round(pol.dt / dtf))   # full-rate steps per look, per step
        assert abs(self.g * dtf - rg.sample_s) < 1e-9 and abs(self.k * dtf - pol.dt) < 1e-9
        self.Pf = _held(Pf, (T + 1) * self.k + 1)
        N = Pf.shape[1]
        self.p, self.v, self.tl = np.full((N, 2), np.nan), np.zeros((N, 2)), np.full(N, -10 ** 9)
        self.next = 0                                                          # full-rate step of the next look

    def look(self, f: int, xy: np.ndarray):
        """Look from xy [2] at full-rate step f: a person seen now and at the last look walks at their movement
        between the two (times speed_scale); seen only now, standing still."""
        P, g = self.Pf, self.g
        vis = self.pol._visible(self.m, xy[None], P[f][None])[0]
        moved = vis & (self.tl == f - g)
        self.v[vis] = 0.0
        self.v[moved] = self.a * (P[f, moved] - P[f - g, moved]) / (g * self.dtf)
        self.v[~np.isfinite(self.v).all(1)] = 0.0
        self.p[vis], self.tl[vis] = P[f, vis], f

    def catch_up(self, t: int, where):
        """Every look up to planner step t, from where(f) [2], the robot's position at full-rate step f."""
        if not self.Pf.shape[1]:
            return
        while self.next <= t * self.k:
            self.look(self.next, where(self.next))
            self.next += self.g

    def forecast(self, t: int, L: int) -> np.ndarray:
        """[L+1, N, 2] where it expects each remembered person over the next L steps (NaN: unknown or forgotten)."""
        age = (t * self.k - self.tl) * self.dtf                                # s since last seen
        known = age <= self.mem_s + 1e-9
        k = np.arange(L + 1)[:, None, None]
        return np.where(known[None, :, None], self.p[None] + self.v[None] * (age[None, :, None] + k * self.pol.dt),
                        np.nan)


def frozen_value(pol, lat: Lattice, d: np.ndarray, dcap: np.ndarray, care: np.ndarray, cap: np.ndarray) -> np.ndarray:
    """[pairs, H, W] cost to go (steps) on the whole map with people frozen where they are expected at the horizon:
    moves cost 1 + care d (care per step, as in the window; d [A, H, W], the mean discomfort of each move into
    each cell), none whose worst moment dcap is above its cap; the goal is
    the only way out (a stop at the edge of the planning window would ignore the people beyond it and invent a way
    around them, so plans would circle as the window moves)."""
    P, INF = pol.pad, np.inf
    h, w = lat.free.shape
    stop = np.where(lat.goal, 0.0, INF)[None].repeat(len(care), 0)
    V = stop.copy()
    W = 1.0 + care[:, None, None, None] * d[None]                                     # [pairs, A, h, w]
    W[(dcap[None] > cap[:, None, None, None]) | ~lat.free[None, None]] = INF
    for _ in range(int(lat.free.sum()) + 1):                                         # enough for any path
        Tp = np.pad(W + V[:, None], ((0, 0), (0, 0), (P, P), (P, P)), constant_values=INF)   # at the destination
        Vn = stop.copy()
        for a, (dr, dc) in enumerate(pol.offsets):
            np.minimum(Vn, Tp[:, a, P + dr:P + dr + h, P + dc:P + dc + w], out=Vn)
        if np.array_equal(Vn, V):
            return V
        V = Vn
    UNSETTLED[0] += 1
    return V


def window_values(pol, lat: Lattice, rc, F: np.ndarray, peak: float, xs, rg):
    """The window plan around cell rc on forecast F: (sub-lattice, its corner, mean and worst discomfort of each
    move [L+1, A, h, w], caps >= peak, cost to go at the next step [len(xs), caps, h, w])."""
    dt, w = pol.dt, rg.w_peak
    xs = np.asarray(xs, float)
    L = len(F) - 1
    bp = BestPath(pol, rg)
    sub, o = _crop(lat, rc, L * pol.pad)
    disc, discx = lattice_disc_sub(pol, sub, F, L, rg)                    # [L+1, A, h, w] mean, worst in move
    # beyond the horizon people stay where it expects them then (not gone): a long plan on that frozen scene
    dend, dendx = (d[1] for d in lattice_disc_sub(pol, lat, np.repeat(F[L:], 2, 0), 1, rg))   # [A, H, W] whole map
    # caps span the worst moment ahead within the horizon and beyond it (else a pass beyond it has no cost)
    top = max(float(discx[1:].max()), float(dendx[..., lat.free].max()))
    caps = bp.caps(discx, [peak], top=top)
    caps = caps[caps >= peak]
    nc = len(caps)
    care, capv = np.repeat(xs / dt, nc), np.tile(caps, len(xs))      # x per second; _backward makes it x (1 - w) per step
    h, ww = sub.free.shape
    Vend = frozen_value(pol, lat, dend, dendx, np.repeat(xs * (1 - w), nc), capv)[:, o[0]:o[0] + h, o[1]:o[1] + ww]
    Vs = bp._backward(sub, disc, care, capv, L, V_end=Vend, disc_cap=discx)
    return sub, o, disc, discx, caps, Vs[1].reshape(len(xs), nc, *sub.free.shape)


def q_values(pol, lat: Lattice, rc, F: np.ndarray, peak: float, xs, rg) -> np.ndarray:
    """[len(xs), A] cost in steps of each move from cell rc and then the best plan over F's horizon, at each
    exchange rate (inf: move not possible). Worst moment so far `peak` is carried through the caps."""
    dt, w, off = pol.dt, rg.w_peak, pol.offsets
    xs = np.asarray(xs, float)
    sub, o, disc, discx, caps, V1 = window_values(pol, lat, rc, F, peak, xs, rg)
    s = np.asarray(rc) - o
    Q = np.full((len(xs), len(off)), np.inf)
    for a, (dr, dc) in enumerate(off):
        r2, c2 = s[0] + dr, s[1] + dc
        if not (0 <= r2 < sub.free.shape[0] and 0 <= c2 < sub.free.shape[1] and sub.free[r2, c2]):
            continue
        d = float(disc[1, a, r2, c2] if disc.ndim == 4 else disc[1, r2, c2])
        dx = float(discx[1, a, r2, c2] if discx.ndim == 4 else discx[1, r2, c2])
        ok = caps >= max(peak, dx)
        if ok.any():
            Q[:, a] = 1.0 + xs * (1 - w) * d + np.min(V1[:, ok, r2, c2] + xs[:, None] * w * caps[ok][None] / dt, axis=1)
    return Q


def entered(pol, lat: Lattice, kn: Knowledge, t: int, rc, a: int, rg) -> float:
    """Worst discomfort actually met on move a into cell rc over steps t -> t+1: at every full-rate step, against
    the people's recorded tracks (kn.Pf) and the robot moving straight along the move."""
    n = kn.k
    step = move_xy(pol, lat)[a]                                                  # (dx, dy), as lattice_disc_sub
    end, worst = lat.centers[tuple(rc)], 0.0
    for s in range(1, n + 1):
        p = kn.Pf[t * kn.k + s]
        p = p[~np.isnan(p[:, 0])]
        if len(p):
            worst = max(worst, float(zone_k(p, end - (1 - s / n) * step, rg.zone_sigma).sum()))
    return worst


def limited_path(pol, m, lat: Lattice, peds_f: np.ndarray, dtf: float, start, H: int, x: float, rg):
    """One limited-planner rollout at exchange rate x (s per unit D) against the people peds_f (full rate dtf): cells [n+1,2],
    steps to arrival (or H), steps to go."""
    L = steps(rg.lookahead_s, pol.dt)
    kn = Knowledge(pol, m, peds_f, dtf, rg, H + 2)
    rc, prev, peak = np.array(start), 0, 0.0
    path = [rc.copy()]

    def where(f):                                       # its position at full-rate step f, straight along each move
        i, r = divmod(f, kn.k)
        a = lat.centers[tuple(path[i])]
        return a if r == 0 else a + r / kn.k * (lat.centers[tuple(path[i + 1])] - a)
    for t in range(H):
        if lat.goal[tuple(rc)]:
            return np.array(path), t, 0.0
        kn.catch_up(t, where)
        q = q_values(pol, lat, rc, kn.forecast(t, L), peak, [x], rg)[0]
        if not np.isfinite(q).any():                                              # boxed in: wait
            a = 0
        else:
            a = prev if q[prev] <= q.min() + TIE else int(np.argmin(q))
        rc = rc + pol.offsets[a]
        prev = a
        peak = max(peak, entered(pol, lat, kn, t, rc, a, rg))
        path.append(rc.copy())
    return np.array(path), H, float(lat.togo[tuple(rc)])


def limited_table(pol, m, lat: Lattice, peds_f: np.ndarray, dtf: float, start, H: int, rg, score, reached, when=None):
    """best(x) in seconds for every x in rg.ratios: the lowest T + x D over the limited paths planned at every x (each
    one a path the robot could have driven with what it knew), scored by `score(cells, n, togo) -> (T, D, worst,
    total)`. Not capped by the robot's own path: a robot can beat what its knowledge warranted. Each entry also
    carries the path planned at its own x (run_*: time, worst, total, and `reached(cells, n)`, judged as the robot's
    arrival is), so the choice can be redone with another worst-moment weight and a cost for not arriving; and,
    given `when(cells, n)`, the seconds until it first came within reach of the goal (run_arrive_s)."""
    xs = np.asarray(rg.ratios, float)
    runs = []
    for x in xs:
        cells, n, togo = limited_path(pol, m, lat, peds_f, dtf, start, H, x, rg)
        s = score(cells, n, togo)
        runs.append((*s[:4], cells, bool(reached(cells, n)), when(cells, n) if when else np.nan, s[4:], n, togo))
    TD = np.array([r[:4] for r in runs])
    k = (TD[:, :1] + xs[None] * TD[:, 1:2]).argmin(0)
    return [dict(x=x, best=TD[k[i], 0] + x * TD[k[i], 1], time=TD[k[i], 0], D=TD[k[i], 1], path=runs[k[i]][4],
                 arrived=runs[k[i]][5], run_T=TD[i, 0], run_worst=TD[i, 2], run_total=TD[i, 3], run_arrived=runs[i][5],
                 run_arrive_s=runs[i][6], run_path=runs[i][4], run_cand=(runs[i][4], runs[i][8], runs[i][9]), **{f"run_{k}_vid": v for k, v in zip(("T", "worst", "total"), runs[i][7])})
            for i, x in enumerate(xs)]


def hindsight_table(pol, lat: Lattice, peds_f: np.ndarray, dtf: float, start, H: int, rg, score, reached, when=None, extra=()):
    """The yardstick with hindsight: paths planned once for the whole video by a planner that knows where everyone
    will be (same lattice, step, discomfort checks and caps as the limited planner). For every x in rg.ratios the
    candidate with the lowest T + x D after `score(cells, n, togo) -> (T, D, worst, total)`: its time, worst moment,
    total discomfort, `reached(cells, n)` and `when(cells, n)` (seconds to come within reach of the goal). extra: more
    (cells, n, togo) candidates, e.g. the limited planner's paths (full_with_fair), scored the same way."""
    k = int(round(pol.dt / dtf))
    n0, P = NO_EXIT[0], _held(peds_f, H * k + 1)[::k]
    d, dx = lattice_disc_sub(pol, lat, P, H, rg)
    end = tuple(e[1] for e in lattice_disc_sub(pol, lat, np.repeat(P[H:], 2, 0), 1, rg))   # as the limited planner's
    xs = np.asarray(rg.ratios, float)
    cand = BestPath(pol, rg).candidates(lat, d, start, H, xs / pol.dt, disc_cap=dx, end=end)   # x per second, as the limited planner's
    if not cand:                     # goal unreachable on the map: end with the steps still to go
        cand = BestPath(pol, rg).candidates(lat, d, start, H, xs / pol.dt, disc_cap=dx)
        NO_EXIT[0] += 1
    cand = list(cand) + [(0.0, 0.0, *e) for e in extra]
    S = np.array([score(c[2], c[3], c[4]) for c in cand])                        # [paths, 4]
    A = np.array([reached(c[2], c[3]) for c in cand])
    W = np.array([when(c[2], c[3]) if when else np.nan for c in cand])
    j = (S[:, :1] + xs[None] * S[:, 1:2]).argmin(0)
    vid = {f"full_{k}_vid": S[j, 4 + i] for i, k in enumerate(("T", "worst", "total"))} if S.shape[1] > 4 else {}
    path = {"full_path": [cand[i][2][:cand[i][3] + 1] for i in j]} if rg.keep_paths else {}   # for the demo
    return dict(full_no_exit=NO_EXIT[0] - n0, full_T=S[j, 0], full_worst=S[j, 2], full_total=S[j, 3], full_arrived=A[j], full_arrive_s=W[j], **vid, **path)
