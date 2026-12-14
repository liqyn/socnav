"""Ratings table: one row per (rater, trajectory, context) rating, joined with trajectory
file, source, LLM urgency and scene-variant group. Cached as CSV."""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from socnav.inputs.config import Config, UrgencyPriorConfig
from socnav.inputs.cache import _atomic_write, cache_dir

VERSION = 2


def ratings_table(cfg: Config) -> pd.DataFrame:
    """All ratings from all sources (filter by `src` and `control` downstream).
    Columns: rater, idx, context, label, src, file (relative to labeled_dir), urgency, group, control
    (True for the control trajectories every rater rated)."""
    dc = cfg.data
    params = dict(version=VERSION, ratings_dir=dc.ratings_dir, context_csv=dc.context_csv,
                  control_indices=list(dc.control_indices), control_labeled_dir=dc.control_labeled_dir,
                  variants_file=dc.variants_file)
    p = cache_dir(cfg.paths.caches, "ratings", params) / "ratings.csv"
    if p.exists():
        return pd.read_csv(p)

    rows = []
    for f in sorted((cfg.paths.raw / dc.ratings_dir).glob("*.json")):
        d = json.loads(f.read_text(), strict=False)  # files contain raw control characters
        for i in range(len(d["answers"])):
            rows.append(dict(rater=f.stem, idx=int(d["indices"][i]),
                             context=d["descriptions"][i].rstrip(),
                             label=float(d["answers"][str(i)])))
    df = pd.DataFrame(rows)
    df["control"] = df.idx.isin(dc.control_indices)

    # any labeled copy of a trajectory works: geometry is identical across copies
    lab = cfg.paths.raw / dc.labeled_dir
    src = {}
    for f in sorted(lab.glob("src*/*.json")):
        src.setdefault(int(f.name[:9]), (f.parent.name, str(f.relative_to(lab))))
    # controls live in one flat directory; recover each one's source from its index range
    ranges = pd.DataFrame([(s, i) for i, (s, _) in src.items()], columns=["src", "idx"]).groupby("src").idx.agg(["min", "max"])
    for f in sorted((cfg.paths.raw / dc.control_labeled_dir).glob("*.json")):
        i = int(f.name[:9])
        s = ranges.index[(ranges["min"] <= i) & (i <= ranges["max"])]
        src.setdefault(i, (s[0], os.path.relpath(f, lab)))
    df["src"] = [src[i][0] for i in df.idx]
    df["file"] = [src[i][1] for i in df.idx]

    ctx = pd.read_csv(cfg.paths.raw / dc.contexts_dir / dc.context_csv)
    ctx["context"] = ctx.context.str.rstrip()
    df = df.merge(ctx.drop_duplicates("context")[["context", "urgency"]], on="context", how="left")
    if df.urgency.isna().any():
        raise ValueError(f"{df.urgency.isna().sum()} ratings have no context row in {dc.context_csv}")

    var = json.loads((lab / dc.variants_file).read_text())
    grp = {int(n[:9]): f"g{k}" for k, v in var.items() for n in v}
    df["group"] = [grp.get(i, f"solo{i}") for i in df.idx]

    _atomic_write(p, lambda tmp: df.to_csv(tmp, index=False))
    return df


def context_urgency(llm_urgency: float, p: UrgencyPriorConfig) -> float:
    """Urgency multiplier of the stated context: log-linear in the LLM urgency score (0-100)."""
    return float(np.exp(np.log(p.at_llm_0) + llm_urgency / 100 * (np.log(p.at_llm_100) - np.log(p.at_llm_0))))


def rater_groups(raters: pd.Series) -> np.ndarray:
    """Survey round of each rater, from data collection: sequential numbers
    (100-video sessions, "short") vs the session start time (300-video sessions, "long")."""
    return np.where(raters.astype(str).str.isdigit(), "short", "long")
