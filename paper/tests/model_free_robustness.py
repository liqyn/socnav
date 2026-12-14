"""Robustness of the model-free check.

    python paper/tests/model_free_robustness.py   (from the repo root)

Exchange rates 10 to 500, extra terms, each environment alone, the time and discomfort parts of the best path, and
a placebo with best-path costs shuffled between scenes within an environment.
"""
import numpy as np
import pandas as pd

d = pd.read_csv("results/inputs/ratings.csv", low_memory=False)
d = d[d.rater_group == "long"].reset_index(drop=True).copy()
xs = [c[5:] for c in d.columns if c.startswith("runT@")]
urg = d.ctx_urgency.values[:, None]
T = d[["runT@" + x for x in xs]].values
W = d[["runW@" + x for x in xs]].values
n = len(d)
p = (d.label * (n - 1) + .5) / n   # squeezed off 0 and 1
base = pd.DataFrame(dict(
    y=np.log(p / (1 - p)), label=d.label, src=d.src, rater=d.rater, group=d.group,
    robT=urg[:, 0] * d.regret_time, robW=d.robot_worst, notarr=1 - d.reached,
    mind=d.min_ped_dist, intr=d.intrusion_frac, pe=d.path_eff, coll=d.ped_collision, dur=d.duration))
rng = np.random.default_rng(1)


def design(D, cols, fe):
    """Intercept, standardised cols, and fixed effects: source + rater, or source x rater."""
    Z = [np.ones(len(D))] + [(D[k] - D[k].mean()) / (D[k].std() or 1) for k in cols]
    if fe == "src+rater":
        Z += [(D.src == s).astype(float) for s in sorted(D.src.unique())[1:]]
        Z += [(D.rater == x).astype(float) for x in sorted(D.rater.unique())[1:]]
    else:
        sr = D.src + "|" + D.rater
        Z += [(sr == s).astype(float) for s in sorted(sr.unique())[1:]]
    return np.column_stack(Z)


def coef(D, cols, target, fe="src+rater", y="y"):
    """Standardised coefficient of target."""
    b = np.linalg.lstsq(design(D, cols, fe), D[y].values, rcond=None)[0]
    return b[1 + cols.index(target)]


def run(D, cols, target, name, fe="src+rater", y="y"):
    print(f"{name:70s} {coef(D, cols, target, fe, y):+.3f}")


def with_best(lam):
    """base plus the best limited path's cost at exchange rate lam (the robot's own run counts as a path)."""
    D = base.copy()
    D["best"] = np.minimum((urg * T + lam * W).min(1), D.robT.values + lam * D.robW.values)
    return D


own = ["robT", "robW", "notarr"]
print("coefficient of best limited path's cost (std.), long raters")
for lam in [10, 50, 165, 500]:
    run(with_best(lam), own + ["best"], "best", f"lambda={lam}")

LAM = 165
D = with_best(LAM)
D["robW2"] = D.robW ** 2
D["robW3"] = D.robW ** 3
D["robT2"] = D.robT ** 2
D["lmind"] = np.log(D.mind.clip(0.05))
poly = ["robT", "robT2", "robW", "robW2", "robW3", "notarr"]
run(D, poly + ["best"], "best", "+ polynomial terms in own time and worst moment")
run(D, poly + ["mind", "lmind", "intr", "pe", "coll", "dur", "best"], "best",
    "+ polynomials + closest distance, intrusion, path eff., collision, duration")
run(D, own + ["best"], "best", "source x rater fixed effects", fe="srcxrater")
run(D, own + ["best"], "best", "raw 0-1 rating instead of logit", y="label")

# the best path's time and discomfort parts
k = (urg * T + LAM * W).argmin(1)
D["bestT"] = urg[:, 0] * T[np.arange(len(D)), k]
D["bestW"] = W[np.arange(len(D)), k]
run(D, own + ["bestT", "bestW"], "bestT", "best path's time part")
run(D, own + ["bestT", "bestW"], "bestW", "best path's discomfort part")

for s in sorted(D.src.unique()):
    S = D[D.src == s].reset_index(drop=True)
    cols = own + ["best"] if S.notarr.std() > 0 else ["robT", "robW", "best"]
    run(S, cols, "best", f"  {s} only (n={len(S)})")

# placebo: shuffle the best-path cost between scenes within each source
placebo = []
for _ in range(300):
    P = D.copy()
    sc = P.drop_duplicates("group")[["group", "src", "best"]]
    sc["best"] = sc.groupby("src").best.transform(lambda v: rng.permutation(v.values))
    P = P.drop(columns="best").merge(sc[["group", "best"]], on="group")
    placebo.append(coef(P, own + ["best"], "best"))
print("placebo (best shuffled across scenes within source): 95% range", np.percentile(placebo, [2.5, 97.5]).round(3))

# how much one rater's ratings of the same clip vary
P = pd.read_csv("results/heldout/predictions_by_rating.csv", dtype={"rater": str}, low_memory=False)
P = P[P.split.isin(["src1", "src2", "src3", "src4", "src5", "src6"]) & (P.group == "long")]
V = d.drop_duplicates("idx")[["idx", "group", "ctx_urgency"]].rename(columns={"idx": "video", "group": "scene"})
P = P.merge(V, on="video")
P["k"] = P.scene + "|" + P.rater
P = P[P.groupby("k").label.transform("size") >= 2]
g = P.groupby("k")
print("same rater same clip: sets", g.ngroups,
      "within-set sd of rating", np.sqrt(g.label.var().mean()).round(3),
      "overall sd", P.label.std().round(3),
      "| within-set urgency sd", np.sqrt(g.ctx_urgency.var().mean()).round(2),
      "| sets with identical context", (g.context.nunique() == 1).sum())
