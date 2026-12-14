"""Reproduces the paper's Table III (Bachiller-Burgos et al. 2025).

Their code computes every metric per frame (baseline/metrics.py, through their loader, as their model sees it); the
paper does not say how a video's frames are summed up, so each reading below was found by matching Table III: reached
the goal at any frame, minimum distances and time to collision over the video, the number of separate collisions (with
humans: within 5 cm, as if a slightly larger body), the share of frames with someone inside 0.4/0.6/0.8 m (intrusion
ratio A/B/C), the most people inside those radii at once, the largest fear and panic, path efficiency at the last frame,
and the summed absolute heading change (not in their code: a guess, and the one row that does not match). Missing
values read 10 and values cap at 10 (capped()). Pearson and Spearman against the ratings of their test split (211 rated
videos), and the released model's predictions on the same videos (the table's .797 / .684).

    python scripts/baselines/paper_table3.py <out csv>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from scipy import stats
from torch.nn.utils.rnn import pad_sequence

OUT = Path(sys.argv[1]).resolve() if __name__ == "__main__" else None   # before gru_retrain's chdir
sys.path.insert(0, str(Path(__file__).resolve().parent))
import gru_retrain as G  # noqa: E402
import metrics as M  # noqa: E402  (theirs, on the path gru_retrain set)

PAPER = {"success": (0.366, 0.280), "min. distance to humans": (0.009, 0.397), "min. distance to objects": (-0.006, 0.100),
         "collisions with humans": (-0.385, -0.374), "collisions with objects": (-0.387, -0.365),
         "social space intrusions ratio (A)": (-0.316, -0.422), "social space intrusions ratio (B)": (-0.271, -0.341),
         "social space intrusions ratio (C)": (-0.184, -0.252), "max. num. of near humans (A)": (-0.415, -0.420),
         "max. num. of near humans (B)": (-0.303, -0.328), "max. num. of near humans (C)": (-0.253, -0.283),
         "min. time to collision": (0.121, 0.313), "max. fear": (-0.341, -0.303), "maximum panic": (-0.128, -0.156),
         "path efficiency ratio": (0.105, 0.050), "cumulative heading changes": (0.049, 0.035),
         "learned metric (released model)": (0.797, 0.684)}


def capped(x):
    """The paper's handling, found by matching Table III: no one there / never on a collision course reads 10, and every
    metric but heading change is capped at 10 (this makes distance, time to collision and panic match exactly)."""
    x = pd.Series(x, dtype=float).replace([np.inf, -np.inf], 10.0)
    return x if x.name == "cumulative heading changes" else x.clip(upper=10.0)


def video(d):
    """One video's metrics from its per-frame values."""
    s = {k: v.numpy() if torch.is_tensor(v) else v for k, v in M.compute_metrics(d).items()}
    a = s["robot_a"]
    events = lambda c: int(np.sum(np.diff(np.r_[0, np.asarray(c, int)]) > 0))  # noqa: E731  separate contacts
    return {"success": s["success"].max(), "min. distance to humans": s["dist_nearest_hum"].min(),
            "min. distance to objects": s["dist_nearest_obj"].min(),
            "collisions with humans": events(s["dist_nearest_hum"] <= 0.05),   # 5 cm margin: matches to .001
            "collisions with objects": events(s["object_collision_flag"]),
            **{f"social space intrusions ratio ({c})": s[f"social_space_intrusion{c}"].mean() for c in "ABC"},
            **{f"max. num. of near humans ({c})": s[f"num_near_humans{c}"].max() for c in "ABC"},
            "min. time to collision": s["min_time_to_collision"].min(), "max. fear": s["max_fear"].max(),
            "maximum panic": s["max_panic"].max(), "path efficiency ratio": s["path_efficiency_ratio"][-1],
            "cumulative heading changes": np.abs(np.arctan2(np.sin(np.diff(a)), np.cos(np.diff(a)))).sum()}


def main():
    C = yaml.safe_load(open(G.BASELINE / "train.yaml"))
    names = [l.strip() for l in open(G.RAW / "split" / "test_set_socnav3.txt") if l.strip()]
    ds = G.TrajectoryDataset(names, str(G.RAW / "contexts" / Path(C["CONTEXTQ_FILE"]).name), path=str(G.RAW / "labeled"),
                             frame_threshold=C["FRAME THRESHOLD"], data_augmentation=False)
    assert len(ds.data) == len(names), f"{len(ds.data)} loaded of {len(names)}"
    V = pd.DataFrame([video(d) for d in ds.data])
    V["rating"] = np.array(ds.labels, float)
    ck = torch.load(G.RAW / "models" / "baseline.pytorch", map_location="cpu", weights_only=False)
    m = G.RNNModel(ck["input_size"], ck["hidden_size"], ck["num_layers"], rnn_type=ck.get("rnn_type", "GRU"),
                   linear_layers=ck.get("linear_layers", []), activation=ck.get("activation", "linear"),
                   context_vars=ck.get("context_features", 0))
    m.load_state_dict(ck["model_state_dict"], strict=True)
    items = [ds[i][0] for i in range(len(ds))]
    with torch.no_grad():
        V["learned metric (released model)"] = m.eval()(pad_sequence(items, batch_first=True),
                                                       torch.tensor([s.shape[0] - 1 for s in items])).squeeze(-1).numpy()
    rows = []
    for k, (pr, ps) in PAPER.items():
        x = capped(V[k])
        ok = x.nunique() > 1
        r, rp = stats.pearsonr(x, V.rating) if ok else (np.nan, np.nan)
        s, sp = stats.spearmanr(x, V.rating) if ok else (np.nan, np.nan)
        rows.append(dict(metric=k, paper_r=pr, ours_r=round(r, 3), paper_spearman=ps, ours_spearman=round(s, 3),
                         p_pearson=rp, n_inf=int(V[k].isin([np.inf, -np.inf]).sum())))
    T = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    T.to_csv(OUT, index=False)
    V.to_csv(OUT.with_name(OUT.stem + "_videos.csv"), index=False)
    print(f"{len(V)} test videos\n" + T.drop(columns="p_pearson").to_string(index=False))


if __name__ == "__main__":
    main()
