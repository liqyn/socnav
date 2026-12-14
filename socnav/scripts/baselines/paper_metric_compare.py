"""Adds the metric regression column to Table 1.

r per split and rater group (long, short, all) for the paper-metric fits (per-rater slopes / group only), read from
$SOCNAV_RESULTS/<prefix>_<split>/heldout/predictions.csv, beside a finished final table's rows (its csv, long format).
"mean of six" weights each source by its ratings from that group. Splits not yet fitted are skipped.

    python scripts/baselines/paper_metric_compare.py <final table csv> <ratings csv> <prefix> <out prefix>
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SPLITS = ["src4", "src1", "src2", "src3", "src5", "src6", "half"]
SIX = SPLITS[:6]
SHOW = ["Ours", "Ours + robot's mind", "Paper metrics", "GRU (raters / groups)"]   # the final table: Paper metrics replace our metrics regression


def main(table, ratings, prefix, out):
    R = pd.read_csv(ratings, dtype={"rater": str}, low_memory=False)
    grp = R.drop_duplicates("rater").set_index("rater").rater_group
    rows = []
    for sp in SPLITS:
        f = Path(os.environ["SOCNAV_RESULTS"]) / f"{prefix}_{sp}" / "heldout" / "predictions.csv"
        if not f.exists():
            continue
        p = pd.read_csv(f, dtype={"rater": str}).assign(group=lambda d: d.rater.map(grp))
        test = pd.read_csv(Path(ratings).parent / f"{sp}_test.csv", dtype={"rater": str}, low_memory=False)
        for m, q in p.groupby("model"):
            assert len(q) == len(test) and np.allclose(q.label.values, test.label.values), f"{sp} {m}: rows differ from the test set"
        for m, kind in (("paper_metrics_per_rater", "per-rater"), ("paper_metrics_group_only", "group only")):
            q = p[p.model == m]
            for g in ("long", "short", "all"):
                d = q if g == "all" else q[q.group == g]
                rows.append(dict(split=sp, group=g, model="Paper metrics", fit=kind,
                                 r=float(np.corrcoef(d.pred, d.label)[0, 1]), n=len(d)))
    P = pd.DataFrame(rows)
    done = sorted(P.split.unique(), key=SPLITS.index)
    if set(SIX) <= set(done):
        six = P[P.split.isin(SIX)].groupby(["group", "model", "fit"]).apply(
            lambda d: pd.Series(dict(r=np.average(d.r, weights=d.n), n=d.n.sum())), include_groups=False).reset_index()
        P = pd.concat([P, six.assign(split="mean of six")], ignore_index=True)
        done.insert(6, "mean of six")
    T = pd.concat([P, pd.read_csv(table)], ignore_index=True)
    T.to_csv(f"{out}.csv", index=False)
    md = []
    for g in ("long", "short", "all"):
        md.append(f"\n### {g} raters: held-out r, per-rater / group only\n\n| held out | " + " | ".join(SHOW) + " |\n|" + "---|" * (len(SHOW) + 1))
        for sp in done:
            cell = lambda m, k: T[(T.split == sp) & (T.group == g) & (T.model == m) & (T.fit == k)].r  # noqa: E731
            md.append(f"| {sp} | " + " | ".join(" / ".join(f"{v.iloc[0]:.3f}" if len(v) else "-" for v in (cell(m, "per-rater"), cell(m, "group only")))
                                                 for m in SHOW) + " |")
    open(f"{out}.md", "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main(*sys.argv[1:5])
