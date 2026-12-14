"""The paper's metrics, and the metric regression's predictions, for the hand-crafted scenes.

Scores each scene variant with the paper's Table III metrics (paper_metric_heldout.METRICS) (paper_table3.video, through their loader, on the scene
JSON scripts/baselines/gru_scenes.py builds for it; no load-time copies), capped as in paper_table3.capped. Adds them, split by
rater group (paper_metric_heldout.col; <metric>_long / _short, plus round_short), to the scene rows and to the
all-ratings training rows (by video, from the paper metrics csv), and writes a scene-fit yaml from a finished one with
the paper-metric rater (per-rater slopes, and group only) as its only models.

    python scripts/baselines/paper_metric_scenes.py params/scenarios.yaml <scene fit yaml> <scenes dir> <paper metrics csv> <out dir>
"""
import re
import sys
from pathlib import Path

ARGS = [str(Path(a).resolve()) for a in sys.argv[1:6]]   # before gru_retrain's chdir
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd  # noqa: E402
import yaml  # noqa: E402

import gru_retrain as G  # noqa: E402
import paper_table3 as T3  # noqa: E402
from gru_scenes import write_scenes  # noqa: E402
from paper_metric_heldout import METRICS, col  # noqa: E402


def scene_metrics(spec, work):
    """The Table III metrics of every scene variant, keyed by its context (pair|variant)."""
    C = yaml.safe_load(open(G.BASELINE / "train.yaml"))
    work.mkdir(parents=True, exist_ok=True)
    names, cf = write_scenes(spec, work, C)
    ds = G.TrajectoryDataset(names, str(cf), path=str(work), frame_threshold=C["FRAME THRESHOLD"], data_augmentation=False)
    assert len(ds.data) == len(names), f"{len(ds.data)} loaded of {len(names)}"
    S = pd.DataFrame([T3.video(d) for d in ds.data], index=[n[:-5].replace("__", "|") for n in names])
    return S


def add(d, x):
    """The metrics as <col>_long / <col>_short columns: the value for that group's raters, 0 for the other's."""
    L = (d.rater_group == "long").values
    for c in x.columns:
        d[c + "_long"], d[c + "_short"] = x[c].where(L, 0.0).values, x[c].where(~L, 0.0).values
    return d


def main(spec_path, fit_yaml, sdir, pm_csv, out):
    spec, sdir, out = yaml.safe_load(open(spec_path)), Path(sdir), Path(out)
    S = scene_metrics(spec, out / "json")
    S.to_csv(out / "paper_metrics_inputs.csv", index_label="context")   # uncapped; the features are capped
    V = pd.read_csv(pm_csv)
    V["file"] = V.file.str.replace("SocNav3_trajectories_labeled/", "", regex=False)
    V = V.drop_duplicates("file").set_index("file")
    pm = lambda D: pd.DataFrame({col(k): T3.capped(D[k].rename(k)) for k in METRICS}, index=D.index)  # noqa: E731
    tr = pd.read_csv(sdir / "ratings_all.csv", dtype={"rater": str}, low_memory=False)
    sc = pd.read_csv(sdir / "scenes.csv", dtype={"rater": str}, low_memory=False)
    assert tr.file.isin(V.index).all(), "training videos without paper metrics"
    assert sc.context.isin(S.index).all() and set(S.index) == set(sc.context), "scene rows and scene variants differ"
    tr = add(tr, pm(V).loc[tr.file].reset_index(drop=True))
    sc = add(sc, pm(S).loc[sc.context].reset_index(drop=True))
    cols = [col(k) + g for k in METRICS for g in ("_long", "_short")]
    feats = [c for c in cols if tr[c].std() > 0] + ["round_short"]
    assert len(feats) == 2 * len(METRICS) + 1, f"{len(feats)} features (held-out fits used {2 * len(METRICS) + 1})"
    tr.to_csv(out / "ratings_all_pm.csv", index=False)
    sc.to_csv(out / "scenes_pm.csv", index=False)
    f = "[" + ", ".join(feats) + "]"
    models = {"paper_metrics_per_rater": "{features: %s, rater_slopes: true}" % f,
              "paper_metrics_group_only": "{features: %s, rater_slopes: false, rater_leniency: false}" % f}
    t = open(fit_yaml).read()
    t, n = re.subn(r"^  ratings: .*$", f"  ratings: {out / 'ratings_all_pm.csv'}", t, flags=re.M)
    assert n == 1, "fit yaml: no single ratings path"
    t = re.sub(r"^models:\n(  .*\n)+", "models:\n" + "".join(f"  {k}: {v}\n" for k, v in models.items()), t, flags=re.M)
    t, n = re.subn(r"^  name: scenes_(?:per_rater|group_only)$", "  name: scenes_paper_metrics", t, flags=re.M)
    assert n == 1 and "w_worst_mean: 0.95" in t and re.search(r"^  seed: 0$", t, re.M), "fit yaml: name, w or seed"
    (out / "paper_metrics.yaml").write_text(t)
    print(S.round(3).T.to_string())
    print(f"{len(tr)} training rows, {len(sc)} scene rows, {len(feats)} features")


if __name__ == "__main__":
    main(*ARGS)
