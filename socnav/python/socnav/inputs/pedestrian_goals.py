"""Pedestrian goal inference and step prediction.

Each pedestrian is a goal-directed planner on the robot's lattice and move set
(Baker, Saxe & Tenenbaum 2009, model M2; Ziebart et al. 2009):

    goals          blocks of free space, uniform prior (Baker Eq. 1). Every free
                   cell is in one block, so someone who stopped is "at their goal".
    Q_g(s, a)    = [s not in g] + c |a| / L + d_g(s + a) / L
                   time until the goal (absorbing), effort per metre walked, and
                   time-to-go; d_g = shortest path to block g, L = max step
    effort type    c is a per-person latent from a few types, so one model covers
                   people who stand and people who walk (Jara-Ettinger et al. 2020;
                   Gerstenberg et al. 2018 for reasoning over types)
    pi_g(a | s)  ∝ exp(-beta_p * Q_g(s, a))
    goal filter    P(c, g_t | x_0..t), switching goal with prob. gamma per step
                   (Baker M2). A move no hypothesis allows (tracking glitch) is
                   treated as uninformative.
    prediction     p(x_{t+k}) = sum_g P(g | x_0..t) p(x_{t+k} | x_t, g)  (Baker
                   Eq. 2, Ziebart Eq. 9); goals held fixed over the forecast,
                   goals under `prune_mass` dropped.

Pedestrians are predicted independently of the robot (Ziebart et al. 2009, Sec. F).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse.csgraph import dijkstra
from scipy.special import logsumexp

from socnav.inputs.config import PedestrianConfig
from socnav.inputs.maps import Map, grid_graph
from socnav.inputs.trajectories import Trajectory


@dataclass
class PedScene:
    free: np.ndarray       # [Hc,Wc] cells a pedestrian centre may occupy
    block: np.ndarray      # [Hc,Wc] goal index of each cell (-1 if not free)
    logpi: np.ndarray      # [K*G,Hc,Wc,A] log pi_h(a | s), hypothesis h = (effort type, goal), type-major
    pi: np.ndarray         # [K*G,A,Hc,Wc] pi_h(a | s), float32, laid out for forecasting
    offsets: np.ndarray    # [A,2]
    n_types: int


class PedestrianModel:
    def __init__(self, cfg: PedestrianConfig, offsets: np.ndarray, cell_size: float, max_step: float):
        self.cfg, self.offsets, self.cs, self.L = cfg, offsets, cell_size, max_step
        self.pad = int(np.abs(offsets).max())

    # ------------------------------------------------------------ scene
    def scene(self, m: Map, centers: np.ndarray, tr: Trajectory, cell) -> PedScene:
        free = m.lookup(m.clearance, centers) > 0
        P = tr.peds.reshape(-1, 2)
        P = P[~np.isnan(P[:, 0])]
        if len(P):
            rc = cell(P)
            free[rc[:, 0], rc[:, 1]] = True       # recorded positions are evidently free
        b = max(1, int(round(self.cfg.goal_spacing / self.cs)))
        Hc, Wc = free.shape
        bid = (np.arange(Hc)[:, None] // b) * (-(-Wc // b)) + np.arange(Wc)[None] // b
        bid = np.where(free, bid, -1)
        goals = np.unique(bid[bid >= 0])
        block = np.searchsorted(goals, bid).astype(int)
        block[bid < 0] = -1

        graph = grid_graph(free, self.cs)
        G = len(goals)
        d = np.full((G, Hc * Wc), np.inf)
        flat = block.ravel()
        for g in range(G):
            d[g] = dijkstra(graph, directed=False, indices=np.flatnonzero(flat == g), min_only=True)
        d = d.reshape(G, Hc, Wc)

        p = self.pad
        dp = np.pad(d, ((0, 0), (p, p), (p, p)), constant_values=np.inf)
        here = (block[None] == np.arange(G)[:, None, None])               # [G,Hc,Wc] s in g
        step = np.hypot(*self.offsets.T) * self.cs / self.L                # [A]
        Q0 = np.stack([dp[:, p + dr:p + dr + Hc, p + dc:p + dc + Wc] for dr, dc in self.offsets], -1) / self.L
        Q0 += np.where(here, 0.0, 1.0)[..., None]
        logpi = []
        for c in self.cfg.effort:
            logits = -self.cfg.beta * (Q0 + c * step)
            logits[~np.isfinite(logits)] = -np.inf
            lse = logsumexp(logits, axis=-1, keepdims=True)
            logpi.append(np.where(free[None, :, :, None], logits - np.where(np.isfinite(lse), lse, 0.0),
                                  -np.inf).astype(np.float32))
        logpi = np.concatenate(logpi)
        pi = np.ascontiguousarray(np.exp(logpi).transpose(0, 3, 1, 2), dtype=np.float32)
        return PedScene(free=free, block=block, logpi=logpi, pi=pi, offsets=self.offsets,
                        n_types=len(self.cfg.effort))

    # ------------------------------------------------------------ inference
    def snap(self, d_rc: np.ndarray) -> np.ndarray:
        """Cell displacements [N,2] -> nearest move index [N]."""
        return np.argmin(((d_rc[:, None, :] - self.offsets[None]) ** 2).sum(-1), 1)

    def filter(self, sc: PedScene, rc: np.ndarray, valid: np.ndarray, seen: np.ndarray | None = None):
        """Online (effort type, goal) posterior for one pedestrian.
        rc[T,2] cells, valid[T] tracked, seen[T] perceived by the observer (default: whenever tracked). Moves update
        the posterior only between consecutive seen steps; while unseen the posterior evolves by goal switching
        alone (prediction step). It resets only when the track itself reappears (identity unknown), not after
        an occlusion. Returns (logpost[T,K*G] given what was seen up to t, step_ll[T-1] one-step predictive
        log-lik of the observed move, nan if not seen on both steps or impossible)."""
        seen = valid if seen is None else seen & valid
        T = len(rc)
        lp = None
        out = np.full((T, sc.logpi.shape[0]), np.nan)
        step_ll = np.full(T - 1, np.nan)
        for t in range(T):
            post, lp, z = self.filter_step(sc, lp, t, rc, valid, seen)
            out[t] = post
            if t > 0:
                step_ll[t - 1] = z
        return out, step_ll

    def filter_step(self, sc: PedScene, lp, t: int, rc: np.ndarray, valid: np.ndarray, seen: np.ndarray):
        """One step of `filter` (seen must already include valid). `lp` is the prior for step t (None at t=0).
        Returns (posterior at t, prior for t+1 after goal switching, one-step predictive log-lik or nan)."""
        H = sc.logpi.shape[0]
        K = sc.n_types
        G = H // K
        log_u = np.full(H, -np.log(H))
        if lp is None:
            lp = log_u
        z = np.nan
        if t > 0 and seen[t] and seen[t - 1]:
            a = self.snap((rc[t] - rc[t - 1])[None])[0]
            ll = sc.logpi[:, rc[t - 1, 0], rc[t - 1, 1], a]
            zz = logsumexp(lp + ll)
            if np.isfinite(zz):
                z = zz
                lp = lp + ll - zz
        elif valid[t] and not (t > 0 and valid[t - 1]):
            lp = log_u                            # (re)appearance: no information yet
        post = lp
        g_ = self.cfg.switch
        if g_ > 0:                                # switch goals within the (fixed) effort type
            type_mass = logsumexp(lp.reshape(K, G), axis=1)                         # [K]
            lp = np.logaddexp(np.log1p(-g_) + lp, np.log(g_) + np.repeat(type_mass, G) - np.log(G))
        return post, lp, z


