"""The authors' GRU's predictions for the hand-crafted scenes.

Scores each scene variant of a scenarios file with the GRUs retrained with src4 held out (scripts/baselines/gru_retrain.py,
patience 80): rater-blind, with the survey round (long), and with the rater embedding of every training rater
(both sessions) (and the unknown-rater slot). Our scene JSON lacks some fields their loader reads, so each scene gets: wall
segments (room edges and every wall rectangle's edges), the goal's angle with threshold pi (any heading), the robot's
shape, and a context row: the median of all LLM context answers with urgency set to the scene's, so urgency is the
only context difference, as for the other models.

    python scripts/baselines/gru_scenes.py params/scenarios.yaml <out.csv>
    GRU_SCENES_RUN=all_p80 GRU_BLIND_ONLY=1 python scripts/baselines/gru_scenes.py params/scenarios.yaml <out.csv>   # all-ratings GRU
"""
import copy
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch.nn.utils.rnn import pad_sequence

SCEN, OUT = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()   # before gru_retrain's chdir
sys.path.insert(0, str(Path(__file__).resolve().parent))
import gru_retrain as G  # noqa: E402
from socnav.inputs.scenes import scenario_json  # noqa: E402

FEATS = ["urgency", "importance", "risk", "distance_from_human", "distance_from_object", "speed", "comfort",
         "bumping_human", "bumping_object", "predictability"]
SHAPE = {"type": "circle", "width": 0.5, "length": 0.5}       # as the dataset's robots


def gru_json(sc: dict, spec: dict) -> dict:
    """The scene in the fields their loader reads."""
    d = scenario_json(sc, spec["room"], spec["goal_threshold"], spec.get("robot_startup_s", 0.0))
    h = spec["room"]["half_size"]
    segs = [s for x0, y0, x1, y1 in [[-h, -h, h, h]] + sc["walls"]
            for s in ([x0, y0, x1, y0], [x1, y0, x1, y1], [x1, y1, x0, y1], [x0, y1, x0, y0])]
    for f in d["sequence"]:
        f["robot"]["shape"] = SHAPE
        f["goal"].update(type="go-to", angle=0.0, angle_threshold=float(np.pi))
    return dict(grid=d["grid"], sequence=d["sequence"], walls=segs, context_description=f"scene urgency {sc['urgency']}",
                label=0.5)


def predict(m, X, L, rid):
    with torch.no_grad():
        return (m(X, L, rid) if rid is not None else m(X, L)).squeeze(-1).numpy()


def write_scenes(spec, work, C):
    """Every scene variant as a dataset json in work/, and a contexts csv (median context, the scene's urgency).
    Returns the json names and the csv path."""
    names, urg = [], set()
    for pair, P in spec["pairs"].items():
        for var, over in P["variants"].items():
            sc = {**copy.deepcopy(P["base"]), **over}
            sc.setdefault("walls", [])
            (work / f"{pair}__{var}.json").write_text(json.dumps(gru_json(sc, spec)))
            names.append(f"{pair}__{var}.json")
            urg.add(sc["urgency"])
    ctx = pd.read_csv(G.RAW / "contexts" / Path(C["CONTEXTQ_FILE"]).name, index_col="context")[FEATS].median()
    cf = work / "contexts.csv"
    pd.DataFrame([{"context": f"scene urgency {u}", **ctx.to_dict(), "urgency": float(u)} for u in sorted(urg)]).to_csv(cf, index=False)
    return names, cf


def main():
    spec = yaml.safe_load(open(SCEN))
    C = yaml.safe_load(open(G.BASELINE / "train.yaml"))
    work = OUT.parent / (OUT.stem + "_json")
    work.mkdir(parents=True, exist_ok=True)
    names, cf = write_scenes(spec, work, C)
    ds = G.TrajectoryDataset(names, str(cf), path=str(work), frame_threshold=C["FRAME THRESHOLD"])
    k = len(ds.data) // len(names)                            # load-time copies of each file, in a row
    items = [ds[i][0] for i in range(len(ds))]
    X = pad_sequence(items, batch_first=True, padding_value=0)
    L = torch.tensor([s.shape[0] - 1 for s in items], dtype=torch.long)
    nf, nc = len(ds.get_all_features()), len(ds.get_context_features())
    arch = dict(linear_layers=C["LINEAR_LAYERS"], activation=C["ACTIVATION"], dropout=C["DROPOUT"])
    load = lambda m, run: (m.load_state_dict(torch.load(G.RESULTS / "gru_retrain" / run / "best.pytorch",   # noqa: E731
                                                        weights_only=True, map_location="cpu")), m.eval())[1]
    tr, _, _ = G.split("src4")
    fr = G.file_raters()
    known = sorted({fr[f] for f in tr if fr.get(f) is not None})
    rows = []
    add = lambda model, rater, p: rows.extend(dict(model=model, rater=rater, context=n[:-5].replace("__", "|"),   # noqa: E731
                                                   pred=float(np.mean(p[i * k:(i + 1) * k]))) for i, n in enumerate(names))
    blind = load(G.RNNModel(nf, C["HIDDEN_SIZE"], C["NUM_LAYERS"], C["RNN_TYPE"], context_vars=nc if C["ADD_CONTEXT_TO_OUTPUT"] else 0, **arch),
                 os.environ.get("GRU_SCENES_RUN", "src4_p80"))
    add("gru", "any", predict(blind, X, L, None))
    if os.environ.get("GRU_BLIND_ONLY"):                      # e.g. the all-ratings GRU (gru_retrain all): rater-blind only
        pd.DataFrame(rows).to_csv(OUT, index=False)
        print(f"wrote {OUT}: {len(names)} variants, {len(rows)} rows (rater-blind only)")
        return
    rnd = load(G.RaterRNN(nf, C["HIDDEN_SIZE"], C["NUM_LAYERS"], C["RNN_TYPE"], n_ctx=nc, n_raters=2, emb=8, **arch),
               os.environ["GRU_SCENES_ROUND_RUN"])   # required: src4_p80_round (src4 held out) or all_p80_round (every rating)
    for g in ("long", "short"):                               # their sorted rounds: long 1, short 2
        add("gru_round", g, predict(rnd, X, L, torch.full((len(items),), ["long", "short"].index(g) + 1)))
    if os.environ.get("GRU_ROUND_ONLY"):                      # the all-ratings GRU with groups: no per-rater model to add
        pd.DataFrame(rows).to_csv(OUT, index=False)
        print(f"wrote {OUT}: {len(names)} variants, {len(rows)} rows (rater-blind + with groups)")
        return
    rr = load(G.RaterRNN(nf, C["HIDDEN_SIZE"], C["NUM_LAYERS"], C["RNN_TYPE"], n_ctx=nc, n_raters=len(known), emb=8, **arch), "src4_p80_rater")
    add("gru_rater", "unknown", predict(rr, X, L, torch.zeros(len(items), dtype=torch.long)))
    for j, r in enumerate(known):                             # every training rater, both sessions
        add("gru_rater", str(r), predict(rr, X, L, torch.full((len(items),), j + 1)))
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print(f"wrote {OUT}: {len(names)} variants, {len(rows)} rows, {k} copies per file")


if __name__ == "__main__":
    main()
