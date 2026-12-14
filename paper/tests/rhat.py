"""MCMC convergence: split R-hat and effective sample size of every shared value.

    python paper/tests/rhat.py   (from the repo root, after make_configs.py and fit.sh scenes)

Uses the four seeds of the all-data scene fits. R-hat under 1.01 (Vehtari et al. 2021) or 1.1 (the older rule)
means the four runs agree.
"""
import glob

import numpy as np
import pandas as pd


def rhat_ess(x):
    """Split R-hat and a simple effective sample size for draws x [chains, draws]."""
    n = x.shape[1] // 2
    c = np.concatenate([x[:, :n], x[:, n:2 * n]])   # each chain split in two
    m = len(c)
    B = n * c.mean(1).var(ddof=1)
    W = c.var(1, ddof=1).mean()
    if W == 0:
        return np.nan, np.nan
    var = (n - 1) / n * W + B / n
    z = c - c.mean(1, keepdims=True)
    rho = []
    for t in range(1, n):   # autocorrelation at lag t, pooled over chains, until it drops below .05
        ac = 1 - (W - (z[:, t:] * z[:, :-t]).sum(1).mean() / (n - t)) / var
        if ac < 0.05:
            break
        rho.append(ac)
    return np.sqrt(var / W), m * n / (1 + 2 * sum(rho))


for fit in ("per_rater", "group_only"):
    fs = sorted(glob.glob(f"paper/tests/run/out_scenes/final_{fit}_seed[0-3]/heldout/draws_*.csv"))
    if len(fs) < 4:
        print(fit, f"only {len(fs)} of 4 seeds done")
        continue
    D = [pd.read_csv(f) for f in fs]
    rows = []
    for c in D[0].columns:
        if c in ("model", "draw") or not all(c in d for d in D):
            continue
        x = np.stack([d[c].values for d in D])
        if np.allclose(x, x.flat[0]):   # fixed or unused value
            continue
        rh, ess = rhat_ess(x)
        rows.append(dict(value=c, mean=x.mean(), rhat=rh, ess=ess))
    T = pd.DataFrame(rows).sort_values("rhat", ascending=False)
    print(f"\n== {'per-rater' if fit == 'per_rater' else 'group-only'}: {len(D)} seeds x {D[0].shape[0]} draws; "
          f"max R-hat {T.rhat.max():.3f}, {int((T.rhat > 1.01).sum())} of {len(T)} above 1.01, "
          f"{int((T.rhat > 1.1).sum())} above 1.1 ==")
    print(T.round(3).to_string(index=False))
