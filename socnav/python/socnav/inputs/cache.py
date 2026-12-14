"""Parameter-keyed on-disk caches for deterministic, model-independent preprocessing.

A cache is `<caches>/<name>_<hash>/` with:
  * `meta.json` — the parameters (and builder version) the cache was built with.
  * one file per item.
The directory hash is over the parameters, so changing any of them builds a new cache
instead of serving stale data. Bump a builder's `VERSION` when its code changes.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Callable

import numpy as np


def cache_dir(root: Path, name: str, params: dict) -> Path:
    key = hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()[:10]
    d = Path(root) / f"{name}_{key}"
    d.mkdir(parents=True, exist_ok=True)
    meta = d / "meta.json"
    if meta.exists():
        if json.loads(meta.read_text()) != params:
            raise RuntimeError(f"{meta} does not match params {params}")
    else:
        _atomic_write(meta, lambda p: Path(p).write_text(json.dumps(params, indent=2, sort_keys=True)))
    return d


def cached_npz(d: Path, key: str, build: Callable[[], dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """Load `<d>/<key>.npz`, building and saving it first if missing."""
    p = d / f"{key}.npz"
    if p.exists():
        with np.load(p) as z:
            return dict(z)
    out = build()
    _atomic_write(p, lambda tmp: np.savez_compressed(tmp, **out))
    return out


def _atomic_write(path: Path, write: Callable[[str], None]) -> None:
    """Write to a temp file then rename, so parallel workers never see partial files."""
    tmp = f"{path}.tmp{os.getpid()}{path.suffix}"
    write(tmp)
    os.replace(tmp, path)
