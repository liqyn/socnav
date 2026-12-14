"""Model-free check of the comparison.

    python paper/tests/model_free_check.py   (from the repo root)

Regresses long-session ratings (logit) on the robot's own time lost, worst discomfort and arrival, with environment
and rater fixed effects, then adds the cost of the best limited or hindsight path.
"""
import numpy as np
import pandas as pd

LAM = 165.0   # s per unit discomfort, about the fitted exchange rate

d = pd.read_csv("results/inputs/ratings.csv", low_memory=False)
d = d[d.rater_group == "long"].reset_index(drop=True).copy()
xs = [c[5:] for c in d.columns if c.startswith("runT@")]
urg = d.ctx_urgency.values[:, None]

# cost of each planned path: urgency x time lost + LAM x worst moment
lim = urg * d[["runT@" + x for x in xs]].values + LAM * d[["runW@" + x for x in xs]].values
hind = urg * d[["fullT@" + x for x in xs]].values + LAM * d[["fullW@" + x for x in xs]].values
robot = urg[:, 0] * d.regret_time.values + LAM * d.robot_worst.values   # no arrival penalty (plans pay none)
d["best_lim"] = np.minimum(lim.min(1), robot)
d["best_hind"] = np.minimum(hind.min(1), d.best_lim)

d["robT"] = urg[:, 0] * d.regret_time
d["robW"] = d.robot_worst
d["notarr"] = 1 - d.reached
n = len(d)
p = (d.label * (n - 1) + .5) / n   # squeezed off 0 and 1
d["y"] = np.log(p / (1 - p))


def fit(D, cols):
    """Standardised coefficients of cols and R^2, with source and rater fixed effects."""
    X = np.column_stack([np.ones(len(D))]
                        + [(D[k] - D[k].mean()) / D[k].std() for k in cols]
                        + [(D.src == s).astype(float) for s in sorted(D.src.unique())[1:]]
                        + [(D.rater == x).astype(float) for x in sorted(D.rater.unique())[1:]])
    b = np.linalg.lstsq(X, D.y.values, rcond=None)[0]
    res = D.y.values - X @ b
    return b[1:1 + len(cols)], 1 - res.var() / D.y.var()


def run(D, cols, name):
    b, r2 = fit(D, cols)
    print(f"\n{name}  n={len(D)}  R2={r2:.3f}")
    for k, bk in zip(cols, b):
        print(f"   {k:10s} {bk:+.3f}")


own = ["robT", "robW", "notarr"]
run(d, own, "robot's own cost only (logit rating; source + rater fixed effects; std. coefficients)")
run(d, own + ["best_lim"], "+ best limited path's cost")
run(d, own + ["best_hind"], "+ best hindsight path's cost")
a = d[d.reached == 1]
run(a, ["robT", "robW"], "arrived runs: own cost only")
run(a, ["robT", "robW", "best_lim"], "arrived runs: + best limited")
print(d[["robT", "robW", "best_lim", "best_hind"]].corr().round(2))
