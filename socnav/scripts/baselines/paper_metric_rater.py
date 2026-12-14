"""The metric regression on the paper's own test split.

Each rated video gets the Table III metrics (scripts/baselines/paper_table3.py video(); all 16 are saved, the 15 that reproduce
are used); a least-squares fit on their train split
turns them into a rating, scored by Pearson / Spearman on their 211 test videos, beside the released model's .797 / .684.
Missing values and caps follow the paper (paper_table3.capped). Per-video metrics are saved for our own held-out fits.

    python scripts/baselines/paper_metric_rater.py <out dir>
"""
import hashlib
import inspect
import sys
from pathlib import Path

OUT = Path(sys.argv[1]).resolve() if __name__ == "__main__" else None   # before gru_retrain's chdir
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from scipy import stats  # noqa: E402

import gru_retrain as G  # noqa: E402
import paper_table3 as T3  # noqa: E402

METRICS = [k for k in T3.PAPER if not k.startswith("learned") and k != "cumulative heading changes"]   # as paper_metric_heldout


def split_videos(split, C):
    """Every video of one of their splits, with its metrics and rating."""
    names = [l.strip() for l in open(G.RAW / "split" / f"{split}_set_socnav3.txt") if l.strip()]
    ds = G.TrajectoryDataset(names, str(G.RAW / "contexts" / Path(C["CONTEXTQ_FILE"]).name), path=str(G.RAW / "labeled"),
                             frame_threshold=C["FRAME THRESHOLD"], data_augmentation=False)
    assert len(ds.data) == len(names), f"{split}: {len(ds.data)} loaded of {len(names)}"
    V = pd.DataFrame([T3.video(d) for d in ds.data])
    V.insert(0, "file", names)
    V.insert(1, "split", split)
    V["rating"] = np.array(ds.labels, float)
    print(f"{split}: {len(V)} videos", flush=True)
    return V


def main():
    C = yaml.safe_load(open(G.BASELINE / "train.yaml"))
    OUT.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha1(inspect.getsource(T3.video).encode()).hexdigest()[:12]   # the cache is only good for these definitions
    cache, stamp = OUT / "metrics_all.csv", OUT / "metrics_all.key"
    if cache.exists() and stamp.exists() and stamp.read_text() == key:
        V = pd.read_csv(cache)
    else:
        V = pd.concat([split_videos(s, C) for s in ("train", "val", "test")], ignore_index=True)
        V.to_csv(cache, index=False)
        stamp.write_text(key)
    X = pd.DataFrame({k: T3.capped(V[k].rename(k)) for k in METRICS})
    tr, te = (V.split == "train").values, (V.split == "test").values
    A = np.column_stack([np.ones(len(X)), X.values])
    w, *_ = np.linalg.lstsq(A[tr], V.rating[tr], rcond=None)
    pred = A @ w
    r, s = stats.pearsonr(pred[te], V.rating[te])[0], stats.spearmanr(pred[te], V.rating[te])[0]
    pd.DataFrame({"term": ["intercept"] + METRICS, "weight": w}).to_csv(OUT / "weights.csv", index=False)
    V.assign(pred=pred)[["file", "split", "rating", "pred"]].to_csv(OUT / "predictions.csv", index=False)
    print(f"metric rater on their test split ({te.sum()} videos): r {r:.3f}, Spearman {s:.3f}  "
          f"(released learned metric: r .797, Spearman .684)")


if __name__ == "__main__":
    main()
