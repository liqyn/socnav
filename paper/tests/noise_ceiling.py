"""Noise ceiling: how well people predict a rating, against the model on the same rows.

    python paper/tests/noise_ceiling.py   (from the repo root)

People: the same rater's repeat rating of a clip (1), or other raters' ratings of it (2). Model: the final model and
the no-hindsight, no-urgency variant, from the ablation fits (fresh after fit.sh and score.py, otherwise saved).
Intervals resample whole clips.
"""
import os

import numpy as np
import pandas as pd

import common

SIX = ["src1", "src2", "src3", "src4", "src5", "src6"]
MODELS = ["no_hindsight_no_urgency_per_rater", "no_hindsight_no_urgency_group_only", "final_per_rater", "final_group_only"]
FRESH = "paper/tests/run/lesion_predictions.csv"
rng = np.random.default_rng(0)

d = pd.read_csv("results/inputs/ratings.csv", low_memory=False, dtype={"rater": str},
                usecols=["rater", "idx", "label", "src", "group", "rater_group", "reached", "context"])
L = d[d.rater_group == "long"].reset_index(drop=True)
V = pd.read_csv(FRESH if os.path.exists(FRESH) else "paper/tests/saved/lesion_predictions.csv",
                dtype={"rater": str}, low_memory=False)
V = V[V.split.isin(SIX)]
for fit in ["per_rater", "group_only"]:
    for v in ["no_hindsight_no_urgency", "final"]:
        m = V[V.fit == fit].drop_duplicates(["rater", "idx"]).set_index(["rater", "idx"])[v]
        L[f"{v}_{fit}"] = m.reindex(pd.MultiIndex.from_frame(L[["rater", "idx"]])).values
print("long ratings", len(L), "missing model preds", L.no_hindsight_no_urgency_per_rater.isna().sum())


def r(a, b):
    return common.r(a, b, more_than=5)


def wr(D, a, b):
    """r within each environment, weighted by its rows (as in the headline)."""
    return common.wr(D, "src", a, b, more_than=5)


def boot(D, f, B=1000):
    """95% interval of f over clip resamples."""
    D = D.reset_index(drop=True)
    ix = {k: g.index.values for k, g in D.groupby("group")}
    keys = list(ix)
    out = []
    for _ in range(B):
        pick = rng.integers(0, len(keys), len(keys))
        out.append(f(D.loc[np.concatenate([ix[keys[j]] for j in pick])]))
    return np.nanpercentile(np.array(out, float), [2.5, 97.5], axis=0)


def line(name, D, f):
    """f's values (pooled r, environment-weighted r) with their intervals."""
    v = np.atleast_1d(f(D))
    q = boot(D, f)
    lo, hi = (q[0], q[1]) if q.ndim > 1 else ([q[0]], [q[1]])
    print(f"  {name:58s} " + "  ".join(f"{x:.3f} [{a:.3f},{b:.3f}]" for x, a, b in zip(v, lo, hi)))


def both(a, b):
    """Pooled and environment-weighted r of columns a and b."""
    return lambda Z: (r(Z[a], Z[b]), wr(Z, a, b))


def ceiling(a, b):
    """Square root of both(a, b): the ceiling for a model if the other rating were as noisy as this one."""
    return lambda Z: (np.sqrt(max(r(Z[a], Z[b]), 0)), np.sqrt(max(wr(Z, a, b), 0)))


# 1. the same rater, the same clip
def pairs_same(D, key):
    """Every ordered pair of one rater's ratings that share key: y is one, other is the other."""
    model_cols = [c for c in D.columns if c.startswith(("no_hindsight_no_urgency", "final"))]
    rows = []
    for (rater, _), g in D.groupby(["rater", key]):
        if len(g) < 2:
            continue
        g = g.reset_index(drop=True)
        for i in range(len(g)):
            for j in range(len(g)):
                if i != j:
                    rows.append(dict(rater=rater, group=g.group[i], src=g.src[i], reached=g.reached[i],
                                     y=g.label[i], other=g.label[j], **{c: g[c][i] for c in model_cols}))
    return pd.DataFrame(rows)


def report(T, title):
    print(f"\n{title}: {len(T)} ordered rows, {T.group.nunique()} clips, {T.rater.nunique()} raters; "
          f"by env {T.src.value_counts().to_dict()}")
    for name, S in [("all runs", T), ("arrived only", T[T.reached == 1])]:
        if len(S) < 30:
            continue
        print(f" {name} (n={len(S)}), columns: pooled r | environment-weighted r")
        line("people: the other rating", S, both("y", "other"))
        line("  ideal ceiling = sqrt of that", S, ceiling("y", "other"))
        for c in MODELS:
            line("model: " + c, S, both("y", c))
        line("mean abs difference between the two ratings", S,
             lambda Z: (np.abs(Z.y - Z.other).mean(), np.abs(Z.y - Z.other).mean()))


report(pairs_same(L, "idx"), "1a. SAME RATER, same video id (context sentences differ)")
report(pairs_same(L, "group"), "1b. SAME RATER, same clip, any context sentence")

# 2. different raters, the same clip: each rater's mean rating of a clip against the other raters'
G = L.groupby(["rater", "group"]).agg(
    y=("label", "mean"), src=("src", "first"), reached=("reached", "first"),
    **{c: (c, "mean") for c in L.columns if c.startswith(("no_hindsight_no_urgency", "final"))}).reset_index()
rows = []
for _, g in G.groupby("group"):
    if len(g) < 2:
        continue
    for i in g.index:
        o = g.y.drop(i)
        rows.append(dict(G.loc[i], other=o.mean(), n_other=len(o), one=o.iloc[rng.integers(len(o))]))
T3 = pd.DataFrame(rows)
print(f"\n2. DIFFERENT RATERS, same clip: {len(T3)} rater-clip rows, {T3.group.nunique()} clips; "
      f"other raters per clip {T3.n_other.value_counts().sort_index().to_dict()}; by env {T3.src.value_counts().to_dict()}")
for name, S in [("all runs", T3), ("arrived only", T3[T3.reached == 1])]:
    print(f" {name} (n={len(S)}), columns: pooled r | environment-weighted r")
    line("people: one other rater", S, both("y", "one"))
    line("people: mean of the other raters", S, both("y", "other"))
    line("  ideal ceiling = sqrt(one other rater)", S, ceiling("y", "one"))
    for c in MODELS:
        line("model: " + c, S, both("y", c))

# the same, with each rater's average level (leniency) removed
T3c = T3.copy()
T3c["y"] = T3c.y - T3c.rater.map(G.groupby("rater").y.mean())
print(" all runs, each rater's average level removed:")
line("people: mean of the other raters", T3c, both("y", "other"))

# 3. reference: the model on all long ratings
print("\n3. reference: model on ALL long ratings (pooled | environment-weighted)")
for c in MODELS:
    print(f"  {c:36s} {r(L.label, L[c]):.3f} | {wr(L, 'label', c):.3f}")
print("per environment: between-rater (mean of others) vs the final model (Fig. 5 bars: group-only) on the same rows")
for s in sorted(L.src.unique()):
    S = T3[T3.src == s]
    print(f"  {s} n={len(S):4d} people {r(S.y, S.other):.3f}  final group-only {r(S.y, S.final_group_only):.3f}  "
          f"final per-rater {r(S.y, S.final_per_rater):.3f}")
