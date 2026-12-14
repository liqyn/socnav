"""Scores the other held-out tests: the other rater group, a left-out rater, and new clips.

    python paper/tests/score_other_splits.py   (from the repo root)

Needs the fits: make_configs.py, then fit.sh main "final_*" and fit.sh other.
Intervals resample whole scenes.
"""
import os

import numpy as np
import pandas as pd

import common

RUN = "paper/tests/run"
SIX = ["src1", "src2", "src3", "src4", "src5", "src6"]
rng = np.random.default_rng(0)

R = pd.read_csv("results/inputs/ratings.csv", usecols=["idx", "group", "rater_group", "rater", "reached", "src"],
                dtype={"rater": str}, low_memory=False)
scene = R.drop_duplicates("idx").set_index("idx")
rater_group = R.drop_duplicates("rater").set_index("rater").rater_group
ids = f"{RUN}/other_splits/rater_ids.csv"
ids = ids if os.path.exists(ids) else "paper/tests/saved/other_splits_rater_ids.csv"
RATER_IDS = sorted(pd.read_csv(ids, index_col=0).iloc[:, 0])


def r(a, b):
    return common.r(a, b, more_than=4)


def wr(D, by, col="pred"):
    """r within each group of by, weighted by its rows."""
    return common.wr(D, by, col, more_than=4)


def read(name):
    """One fit's held-out predictions with scene, source and rater group added (None if not fitted)."""
    f = f"{RUN}/out/{name}/heldout/predictions.csv"
    if not os.path.exists(f):
        return None
    p = pd.read_csv(f, dtype={"rater": str})
    p["rater"] = p.rater.str.lstrip("s")   # short-session ids are saved with an s prefix
    p["ok"] = scene.reached.reindex(p.idx).values == 1
    p["scene"] = scene.group.reindex(p.idx).values
    p["src"] = scene.src.reindex(p.idx).values
    p["grp"] = rater_group.reindex(p.rater).values
    return p


def read_all(names):
    """Several fits' predictions stacked (missing fits reported and skipped)."""
    out = []
    for n in names:
        p = read(n)
        if p is None:
            print("   missing", n)
            continue
        p["unit"] = n
        out.append(p)
    return pd.concat(out, ignore_index=True) if out else None


def add(A, B, name):
    """A with B's predictions for the same (rater, video) as column name."""
    B = B.copy()
    B["rater"] = B.rater.str.lstrip("s")
    m = B.drop_duplicates(["rater", "idx"]).set_index(["rater", "idx"]).pred
    A[name] = m.reindex(pd.MultiIndex.from_frame(A[["rater", "idx"]])).values
    return A


def interval(D, f, B=1000):
    """95% interval of f over scene resamples."""
    D = D.reset_index(drop=True)
    ix = {k: g.index.values for k, g in D.groupby("scene")}
    keys = list(ix)
    out = [f(D.loc[np.concatenate([ix[keys[j]] for j in rng.integers(0, len(keys), len(keys))])]) for _ in range(B)]
    return np.nanpercentile(np.array(out, float), [2.5, 97.5], axis=0)


def show(title, D, cols, by):
    """Weighted r of each column, and its difference from the first, with intervals."""
    S = D.dropna(subset=cols)
    print(title, f"(n={len(S)})")
    first = cols[0]
    for c in cols:
        v = wr(S, by, c)
        q = interval(S, lambda Z: (wr(Z, by, c), wr(Z, by, c) - wr(Z, by, first)))
        print(f"   {c:34s} weighted r {v:.3f} [{q[0, 0]:.3f},{q[1, 0]:.3f}]   "
              f"vs {first}: {v - wr(S, by, first):+.3f} [{q[0, 1]:+.3f},{q[1, 1]:+.3f}]   pooled {r(S[c], S.label):.3f}")


print("=== Train on one rater group, predict the other (held-out environments, group-only model) ===")
both = read_all([f"final_group_only_{sp}" for sp in SIX])
if both is None:
    raise SystemExit("no fits found: run make_configs.py, fit.sh main and fit.sh other first")
S = both[both.grp == "short"].copy()
S = add(S, read_all([f"long_to_short_{sp}" for sp in SIX]), "trained on long only")
S = add(S, read_all([f"short_only_{sp}" for sp in SIX]), "trained on short only")
S["trained on both"] = S.pred
show(" predicting SHORT-session raters:", S, ["trained on both", "trained on short only", "trained on long only"], "src")
L = both[both.grp == "long"].copy()
L = add(L, read_all([f"short_to_long_{sp}" for sp in SIX]), "trained on short only")
L = add(L, read_all([f"long_only_{sp}" for sp in SIX]), "trained on long only")
L["trained on both"] = L.pred
show(" predicting LONG-session raters:", L, ["trained on both", "trained on long only", "trained on short only"], "src")

print("\n=== A new rater (each long-session rater left out in turn; environments seen; group-only) ===")
Lo = read_all([f"leave_out_{k}" for k in RATER_IDS])
if Lo is not None:
    rows = [dict(rater=x[-8:], n=len(g), r_within_env=wr(g, "src"), pooled=r(g.pred, g.label),
                 mean_rating=g.label.mean(), mean_pred=g.pred.mean(), mae=np.abs(g.pred - g.label).mean())
            for x, g in Lo.groupby("rater")]
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    Lo["u"] = Lo.rater + Lo.src
    print(f"  all left-out raters: r within rater and environment (weighted) {wr(Lo, 'u'):.3f}; "
          f"within environment {wr(Lo, 'src'):.3f}; pooled {r(Lo.pred, Lo.label):.3f}")

print("\n=== New clips (5 folds by scene; rater and environment seen; long-session raters) ===")
C = read_all([f"new_clips_group_only_fold{k}" for k in range(5)])
C["group-only"] = C.pred
P = read_all([f"new_clips_per_rater_fold{k}" for k in range(5)])
if P is not None:
    C = add(C, P, "per-rater (shared model)")
cols = [c for c in ["group-only", "per-rater (shared model)"] if c in C]
C["u"] = C.rater + C.src
show(" within environment:", C, cols, "src")
show(" within rater and environment:", C, cols, "u")
show(" arrived only, within environment:", C[C.ok], cols, "src")
print(" by rater (r within environment):")
print(pd.DataFrame([dict(rater=x[-8:], n=len(g), **{c: wr(g, "src", c) for c in cols})
                    for x, g in C.groupby("rater")]).round(3).to_string(index=False))
C.to_csv(f"{RUN}/new_clips_predictions.csv", index=False)
