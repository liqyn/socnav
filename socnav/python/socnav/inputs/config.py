"""Typed config loaded from YAML. Unknown keys raise; lists become tuples (hashable, cache-keyable).
Data paths are named by environment variables (${VAR}) rather than hard-coded."""
from __future__ import annotations

import dataclasses
import os
import re
from dataclasses import dataclass, fields, is_dataclass
from pathlib import Path
from typing import Any, get_type_hints

import yaml

_ENV_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


def expand_env(obj: Any) -> Any:
    """Expand ${VAR} in every string of a loaded config tree. Undefined variables raise."""
    if isinstance(obj, str):
        missing = sorted({m for m in _ENV_RE.findall(obj) if m not in os.environ})
        if missing:
            raise KeyError(f"undefined in {obj!r}: {', '.join(missing)} (set it; see the README)")
        return _ENV_RE.sub(lambda m: os.environ[m.group(1)], obj)
    if isinstance(obj, dict):
        return {k: expand_env(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [expand_env(v) for v in obj]
    return obj


def _tuples(v):
    return tuple(_tuples(x) for x in v) if isinstance(v, (list, tuple)) else v


def _build(cls: type, d: dict[str, Any]):
    """Strictly construct dataclass `cls` from dict `d`, recursing into nested dataclasses."""
    known = {f.name for f in fields(cls)}
    unknown = set(d) - known
    if unknown:
        raise ValueError(f"unknown keys for {cls.__name__}: {sorted(unknown)}")
    hints = get_type_hints(cls)
    kw = {}
    for name, v in d.items():
        t = hints[name]
        if is_dataclass(t):
            kw[name] = _build(t, v or {})
        elif t is Path:
            kw[name] = Path(v)
        elif isinstance(v, list):
            kw[name] = _tuples(v)
        elif isinstance(v, dict):
            kw[name] = dict(v)
        else:
            kw[name] = v
    return cls(**kw)


def as_dict(cfg) -> dict:
    """Plain-dict view (Paths -> str, tuples -> lists) for JSON/YAML dumps and cache keys."""
    def conv(x):
        if isinstance(x, Path):
            return str(x)
        if isinstance(x, (tuple, list)):
            return [conv(v) for v in x]
        if isinstance(x, dict):
            return {k: conv(v) for k, v in x.items()}
        return x
    return conv(dataclasses.asdict(cfg))


@dataclass(frozen=True)
class PathsConfig:
    raw: Path          # downloaded SocNavData2026 files
    caches: Path       # model-independent preprocessing caches
    results: Path      # run outputs


@dataclass(frozen=True)
class DataConfig:
    labeled_dir: str          # relative to paths.raw
    ratings_dir: str          # relative to paths.raw; per-rater JSONs
    contexts_dir: str         # relative to paths.raw
    context_csv: str          # LLM context-feature table used for urgency
    variants_file: str        # relative to labeled_dir; scene-variant groups
    sources: tuple[str, ...]  # trajectory sources to model
    control_indices: tuple[int, ...]
    control_labeled_dir: str  # relative to raw; flat directory of the control trajectories
    subset: str               # which ratings to model: non_control | control (held out from all fitting)


@dataclass(frozen=True)
class ResampleConfig:
    dt: float                 # decision step (s)
    max_ped_speed: float      # m/s; faster raw steps are tracking glitches or ID swaps (see trajectories._clean)
    max_robot_speed: float    # m/s; same for the robot's localization
    min_jump: float           # m; smaller moves are never jumps (src5 samples every 0.01 s, so noise looks fast)
    min_track: float          # s; shorter pedestrian pieces left by a split are phantoms of a multi-sample glitch
    max_gap: float            # s; longest tracking gap a pedestrian track is interpolated across


@dataclass(frozen=True)
class MapConfig:
    robot_radius: float       # obstacle inflation (m), scenes only


@dataclass(frozen=True)
class PolicyConfig:
    v_max: float                    # m/s, the robot's top speed
    discomfort_sigma: float         # m, Gaussian discomfort length scale around predicted pedestrians


@dataclass(frozen=True)
class GridConfig:
    cell_size: float          # m, planning lattice resolution
    max_step: float           # m, longest lattice move per step (>= v_max * dt)


@dataclass(frozen=True)
class PedestrianConfig:
    goal_spacing: float       # m, side of the goal blocks partitioning free space (goal hypothesis space)
    beta: float               # pedestrian Boltzmann rationality (fit on pedestrian tracks, not ratings)
    effort: tuple[float, ...] # effort types: cost per max-step walked, in time steps (latent per pedestrian)
    switch: float             # per-step goal-switch probability (Baker 2009 M2 gamma)
    prune_mass: float         # posterior mass of least-likely goals dropped from forecasts
    perception: str           # "isovist": robot knows a pedestrian only from line-of-sight sightings (Baker et al.
                              # 2017 BToM) | "omniscient": every tracked pedestrian (their TrueBelief lesion)


@dataclass(frozen=True)
class PedestrianFitConfig:
    beta: tuple[float, ...]          # search grid for scripts/inputs/fit_pedestrians.py
    effort: tuple[tuple[float, ...], ...]   # candidate sets of effort types
    switch: tuple[float, ...]
    goal_spacing: tuple[float, ...]
    seed: int                        # fit/test half split of the scene groups (also scripts/inputs/discomfort_zone.py)


@dataclass(frozen=True)
class UrgencyPriorConfig:
    at_llm_0: float           # prior median time multiplier when the LLM urgency score is 0
    at_llm_100: float         # ... when it is 100 (log-linear in between)


@dataclass(frozen=True)
class ContextConfig:
    urgency_prior: UrgencyPriorConfig


@dataclass(frozen=True)
class MetricsConfig:
    intrusion_dist: float     # m, robot-pedestrian distance counted as intrusion
    person_radius: float      # m
    max_ped_dist: float       # m, value used when no pedestrian is ever in view
    success_slack: float      # m, added to the goal threshold when scoring success


@dataclass(frozen=True)
class OutcomesConfig:
    end_window: float         # s, final stretch averaged for the end snapshot of harm (Fredrickson & Kahneman 1993: 10 s)
    dt: float                 # s, tracks are resampled this finely to measure what happened; resample.dt is for planning


@dataclass(frozen=True)
class RunConfig:
    name: str                 # results subdirectory
    workers: int              # multiprocessing pool size


@dataclass(frozen=True)
class Config:
    paths: PathsConfig
    data: DataConfig
    resample: ResampleConfig
    map: MapConfig
    policy: PolicyConfig
    grid: GridConfig
    pedestrians: PedestrianConfig
    pedestrian_fit: PedestrianFitConfig
    context: ContextConfig
    metrics: MetricsConfig
    outcomes: OutcomesConfig
    run: RunConfig
    source_overrides: dict = dataclasses.field(default_factory=dict)   # {src: {section: {key: value}}}

    @classmethod
    def from_yaml(cls, path: str | Path, overrides: dict | None = None) -> "Config":
        """Load `path`; `overrides` {section: {key: value}} replace individual keys (unknown keys raise)."""
        with open(path) as f:
            d = expand_env(yaml.safe_load(f) or {})
        for section, kv in (overrides or {}).items():
            if section not in d or not isinstance(d[section], dict):
                raise ValueError(f"unknown config section {section!r}")
            unknown = set(kv) - set(d[section])
            if unknown:
                raise ValueError(f"unknown keys for {section}: {sorted(unknown)}")
            d[section].update(kv)
        return _build(cls, d)

    def for_source(self, src: str) -> "Config":
        """This config with `source_overrides[src]` applied (e.g. the source's robot speed)."""
        over = self.source_overrides.get(src, {})
        if not over:
            return self
        d = as_dict(self)
        for section, kv in over.items():
            unknown = set(kv) - set(d[section])
            if unknown:
                raise ValueError(f"unknown override keys for {section}: {sorted(unknown)}")
            d[section].update(kv)
        return _build(Config, d)

    @property
    def results_dir(self) -> Path:
        return self.paths.results / self.run.name
