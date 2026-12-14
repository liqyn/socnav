"""Held-out fit configs for the metric regression on the paper's metrics.

Takes the held-out splits of a finished run (its <split>_train/test.csv), adds the paper's Table III metrics (15 of 16, see METRICS) per
video (results/paper_metrics/metrics_all_videos.csv, capped as in paper_table3.capped), split by rater group as our metrics
regression's features are (<metric>_long / _short, plus round_short), and writes one fit yaml per split with the paper
metrics in our metrics regression's two forms: per-rater slopes, and group only.

    python scripts/baselines/paper_metric_heldout.py <run dir with splits> <paper metrics csv> <out dir> <name prefix> [split,split,...]
"""
import re
import sys
from pathlib import Path

import pandas as pd

ARGS = [str(Path(a).resolve()) for a in sys.argv[1:4]] + sys.argv[4:6]   # before gru_retrain's chdir
TEMPLATE = (Path(__file__).resolve().parents[3] / "results/heldout/fits/paper_metrics.yaml")   # the shipped src4 config
sys.path.insert(0, str(Path(__file__).resolve().parent))
from paper_table3 import PAPER, capped  # noqa: E402

SPLITS = ["src1", "src2", "src3", "src4", "src5", "src6", "half"]
# Table III's 15 reproducible metrics (heading change is defined nowhere and matches no reading)
METRICS = [k for k in PAPER if not k.startswith("learned") and k != "cumulative heading changes"]


def col(k):
    """Column name for one paper metric."""
    return "pm_" + re.sub(r"[^a-z0-9]+", "_", k.lower()).strip("_")


def main(run, pm_csv, out, prefix, splits=",".join(SPLITS)):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    V = pd.read_csv(pm_csv)
    V["file"] = V.file.str.replace("SocNav3_trajectories_labeled/", "", regex=False)
    V = V.drop_duplicates("file").set_index("file")
    pm = pd.DataFrame({col(k): capped(V[k].rename(k)) for k in METRICS}, index=V.index)
    feats = None
    for sp in splits.split(","):
        D = {}
        for part in ("train", "test"):
            d = pd.read_csv(Path(run) / f"{sp}_{part}.csv", dtype={"rater": str}, low_memory=False)
            assert d.file.isin(pm.index).all(), f"{sp} {part}: videos without paper metrics"
            x = pm.loc[d.file].reset_index(drop=True)
            L = (d.rater_group == "long").values
            for c in pm.columns:
                d[c + "_long"], d[c + "_short"] = x[c].where(L, 0.0).values, x[c].where(~L, 0.0).values
            D[part] = d
        cols = [c + g for c in pm.columns for g in ("_long", "_short")]
        keep = [c for c in cols if D["train"][c].std() > 0] + ["round_short"]
        feats = keep if feats is None else feats
        assert keep == feats, f"{sp}: a metric is constant in training here: {sorted(set(feats) ^ set(keep))}"
        for part, d in D.items():
            d.to_csv(out / f"{sp}_{part}.csv", index=False)
        t = open(TEMPLATE).read()
        f = "[" + ", ".join(feats) + "]"
        models = {"paper_metrics_per_rater": "{features: %s, rater_slopes: true}" % f,
                  "paper_metrics_group_only": "{features: %s, rater_slopes: false, rater_leniency: false}" % f}
        s = re.sub(r"ratings: .*", f"ratings: {(out / f'{sp}_train.csv').resolve()}", t)
        s = re.sub(r"name: .*", f"name: {prefix}_{sp}", s)
        s = re.sub(r"^models:\n(  .*\n)+", "models:\n" + "".join(f"  {k}: {v}\n" for k, v in models.items()), s, flags=re.M)
        open(out / f"paper_metrics_{sp}.yaml", "w").write(s)
    print(f"{len(feats)} features: {feats}")


if __name__ == "__main__":
    main(*ARGS)
