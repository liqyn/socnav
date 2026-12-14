"""Shared pipeline helpers: config loading from argv, run metadata, parallel map."""
from __future__ import annotations

import subprocess
import sys
from multiprocessing import Pool
from pathlib import Path
from typing import Callable, Iterable

import yaml

from socnav.inputs.config import Config, as_dict

_CFG: Config | None = None


def config_from_argv() -> Config:
    """`<config.yaml> [section.key=value ...]`; values are parsed as YAML (e.g. data.sources=[src1,src2])."""
    if len(sys.argv) < 2:
        spec = sys.modules["__main__"].__spec__
        prog = f"-m {spec.name}" if spec else sys.argv[0]
        sys.exit(f"usage: python {prog} <config.yaml> [section.key=value ...]")
    over = {}
    for arg in sys.argv[2:]:
        key, _, val = arg.partition("=")
        section, _, name = key.partition(".")
        if not name:
            sys.exit(f"override {arg!r} is not section.key=value")
        over.setdefault(section, {})[name] = yaml.safe_load(val)
    return Config.from_yaml(sys.argv[1], over)


def save_run_metadata(cfg: Config, step: str | None = None) -> Path:
    """Write `<results>/<run>[/<step>]/info/{config.yaml,commit.txt}`; return that directory."""
    out = cfg.results_dir if step is None else cfg.results_dir / step
    info = out / "info"
    info.mkdir(parents=True, exist_ok=True)
    (info / "config.yaml").write_text(yaml.safe_dump(as_dict(cfg), sort_keys=False))
    (info / "commit.txt").write_text(_git_commit() + "\n")
    return out


def _git_commit() -> str:
    try:
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True).strip()
        dirty = subprocess.check_output(["git", "status", "--porcelain"], stderr=subprocess.DEVNULL, text=True).strip()
        return head + ("-dirty" if dirty else "")
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def _init(cfg: Config) -> None:
    global _CFG
    _CFG = cfg


def _call(args):
    fn, item = args
    return fn(_CFG, item)


def parallel_map(cfg: Config, fn: Callable, items: Iterable, done: Callable | None = None, every: int = 50) -> list:
    """[fn(cfg, item) for item in items] over `cfg.run.workers` processes (fn must be module-level).

    Prints progress every `every` items; `done(i, result)` is called as each finishes (for checkpoints).
    """
    items = list(items)
    out = [None] * len(items)
    with Pool(cfg.run.workers, initializer=_init, initargs=(cfg,), maxtasksperchild=25) as p:   # fresh workers every 25 tasks keep memory down
        for k, (i, r) in enumerate(p.imap_unordered(_call_i, [(i, fn, it) for i, it in enumerate(items)]), 1):
            out[i] = r
            if done:
                done(i, r)
            if k % every == 0 or k == len(items):
                print(f"{k}/{len(items)} items", flush=True)
    return out


def _call_i(arg):
    i, fn, it = arg
    return i, _call((fn, it))


def modelled_ratings(cfg: Config):
    """Ratings restricted to the configured trajectory sources and subset (non_control | control)."""
    from socnav.inputs import ratings_table
    R = ratings_table(cfg)
    if cfg.data.subset not in ("non_control", "control"):
        raise ValueError(f"data.subset must be non_control or control, got {cfg.data.subset}")
    R = R[R.src.isin(cfg.data.sources) & (R.control == (cfg.data.subset == "control"))]
    return R.drop(columns="control").reset_index(drop=True)

