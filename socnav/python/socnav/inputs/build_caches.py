"""Build all model-independent caches (ratings table, resampled trajectories, maps) and sanity-check them.

    python -m socnav.inputs.build_caches params/setup.yaml
"""
from __future__ import annotations

import numpy as np

from socnav.inputs import load_map, load_trajectory
from socnav.inputs.common import config_from_argv, modelled_ratings, parallel_map


def _check(cfg, item):
    idx, file, src = item
    cfg = cfg.for_source(src)
    tr, m = load_trajectory(cfg, idx, file), load_map(cfg, idx, file)
    xy = tr.robot[:, :2]
    D = m.lookup(m.D, xy)
    end = np.hypot(*(xy[-1] - tr.goal[:2]))
    return m.lookup(m.free, xy).mean(), np.isfinite(D[0]), D[0], end <= tr.goal[2] + cfg.metrics.success_slack


def main():
    cfg = config_from_argv()
    R = modelled_ratings(cfg)
    T = R.drop_duplicates("idx")
    print(f"ratings {len(R)} ({', '.join(cfg.data.sources)}), trajectories {len(T)}, raters {R.rater.nunique()}")
    res = np.array(parallel_map(cfg, _check, zip(T.idx, T.file, T.src)), float)
    print(f"robot positions in free space: median {np.median(res[:, 0]):.3f}, min {res[:, 0].min():.3f}")
    print(f"start reachable: {int(res[:, 1].sum())}/{len(res)}")
    print(f"start path distance (m) 5/50/95%: {np.percentile(res[res[:, 1] > 0, 2], [5, 50, 95]).round(2)}")
    print(f"ended at goal: {int(res[:, 3].sum())}/{len(res)}")
    for src in sorted(T.src.unique()):
        s = (T.src == src).to_numpy()
        print(f"  {src}: n {s.sum()}, robot in free {np.median(res[s, 0]):.3f}, start reachable {res[s, 1].mean():.3f}, "
              f"ended at goal {res[s, 3].mean():.3f}")
    print(f"caches in {cfg.paths.caches}")


if __name__ == "__main__":
    main()
