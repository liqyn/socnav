"""Trajectories resampled to a common decision step (native dt differs by source). Cached per trajectory."""
from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from socnav.inputs.config import Config
from socnav.inputs.cache import cache_dir, cached_npz

VERSION = 7   # cache version; bump when _resample changes


@dataclass
class Trajectory:
    t: np.ndarray        # [T]
    robot: np.ndarray    # [T,3] x, y, angle (unwrapped)
    peds: np.ndarray     # [T,N,2] x, y; NaN while a person is absent
    goal: np.ndarray     # [3] x, y, goal radius, from the last frame
    robot_jumps: int = 0 # robot localization jumps left after cleaning (the track can't be split)


def raw_json(cfg: Config, file: str) -> dict:
    return json.loads((cfg.paths.raw / cfg.data.labeled_dir / file).read_text())


@lru_cache(maxsize=None)
def _dir(caches: Path, dt: float, rc) -> Path:
    return cache_dir(caches, "traj", dict(version=VERSION, dt=dt, max_ped_speed=rc.max_ped_speed,
                                          max_robot_speed=rc.max_robot_speed, min_track=rc.min_track,
                                          min_jump=rc.min_jump, max_gap=rc.max_gap))


def load_trajectory(cfg: Config, idx: int, file: str, dt: float | None = None) -> Trajectory:
    """Tracks at the planner's step (default), or at `dt` to measure what happened."""
    dt = dt or cfg.resample.dt
    return Trajectory(**cached_npz(_dir(cfg.paths.caches, dt, cfg.resample), str(idx), lambda: _resample(raw_json(cfg, file)["sequence"], dt, cfg.resample)))


def _clean(t: np.ndarray, xy: np.ndarray, vmax: float, jmin: float) -> list[np.ndarray]:
    """Index runs of one raw track with tracking jumps removed. A sample that jumps away and straight back is a
    glitch and is dropped; a jump that stays is an ID swap or relocalization, so the track is split there."""
    keep = np.ones(len(t), bool)
    for i in range(1, len(t) - 1):
        out = np.hypot(*(xy[i] - xy[i - 1])) > max(vmax * (t[i] - t[i - 1]), jmin)
        back = np.hypot(*(xy[i + 1] - xy[i - 1])) <= max(vmax * (t[i + 1] - t[i - 1]), jmin)
        keep[i] = not (out and back)
    k = np.flatnonzero(keep)
    step = np.hypot(*np.diff(xy[k], axis=0).T)
    return np.split(k, np.flatnonzero(step > np.maximum(vmax * np.diff(t[k]), jmin)) + 1)


def _resample(seq: list[dict], dt: float, rc) -> dict[str, np.ndarray]:
    t = np.array([s["timestamp"] for s in seq])
    T = np.arange(t[0], t[-1] + 1e-9, dt)
    r = np.array([[s["robot"]["x"], s["robot"]["y"], s["robot"]["angle"]] for s in seq])
    rruns = _clean(t, r[:, :2], rc.max_robot_speed, rc.min_jump)
    # one-sample glitches dropped; a robot jump that stays can't be split, so it is interpolated straight through
    # and counted in robot_jumps: analyses exclude those videos (also any multi-sample robot glitch lands here)
    t, r = t[np.concatenate(rruns)], r[np.concatenate(rruns)]
    robot = np.stack([np.interp(T, t, r[:, 0]), np.interp(T, t, r[:, 1]),
                      np.interp(T, t, np.unwrap(r[:, 2]))], 1)

    tracks: dict[int, list] = {}
    for s in seq:
        for q in s["people"]:
            tracks.setdefault(q["id"], []).append((s["timestamp"], q["x"], q["y"]))
    segs = []
    for pid in sorted(tracks):
        a = np.array(tracks[pid])
        runs = [i for i in _clean(a[:, 0], a[:, 1:], rc.max_ped_speed, rc.min_jump) if len(i)]
        # after a split, pieces shorter than min_track are the middle of a multi-sample glitch, not a person;
        # an unsplit track is kept however briefly the person was in view
        kept = [a[i] for i in runs if len(runs) == 1 or a[i[-1], 0] - a[i[0], 0] >= rc.min_track]
        # a longer gap is an absence, as the video shows
        segs += [p for k in kept for p in np.split(k, np.flatnonzero(np.diff(k[:, 0]) > rc.max_gap) + 1)]
    peds = np.full((len(T), len(segs), 2), np.nan)
    for n, seg in enumerate(segs):
        tp, x, y = seg.T
        m = (T >= tp[0] - 1e-9) & (T <= tp[-1] + 1e-9)
        peds[m, n, 0] = np.interp(T[m], tp, x)
        peds[m, n, 1] = np.interp(T[m], tp, y)

    g = seq[-1]["goal"]
    return dict(t=T, robot=robot, peds=peds, goal=np.array([g["x"], g["y"], max(g["pos_threshold"], g.get("pos_th", 0.0))]),   # src3 gives no pos_threshold; its pos_th is 0.1 m
                robot_jumps=len(rruns) - 1)
