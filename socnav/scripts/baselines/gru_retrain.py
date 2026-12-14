"""Retrains the authors' GRU with one source held out.

Their test split shares sources, raters and scenes with training, so it only
measures in-distribution fit. This retrains their model -- their code, features
and train.yaml, plotting dropped -- either on their split (sanity check against
the released test r = .798) or with one source held out entirely.

    python scripts/baselines/gru_retrain.py none     # their split
    python scripts/baselines/gru_retrain.py src4     # train on the other five, test on all of src4
    python scripts/baselines/gru_retrain.py all      # train on every rating but their val split, for the hand-crafted scenes
    GRU_HALF=<ids file> python scripts/baselines/gru_retrain.py src4_half   # as src4, plus the listed src4 videos in training
    python scripts/baselines/gru_retrain.py src4_check   # as src4 but their test split kept out of training, to check
                                             # the retrained model still reaches their r on the five it saw

Held out: train = their train + test minus the source, val = their val minus the
source (early stopping only), test = every rating of the source.
GRU_RATER=1 adds who is rating: a learned rater embedding joined to the context at the output layer, with a shared
"unknown rater" slot (index 0) used for raters never seen in training and, during training, for a random
GRU_RATER_DROP share of ratings (default 0.1) so the slot is learned. Results then go to <holdout>_rater.
GRU_RATER=round instead gives it only the survey round (long or short sessions), as the per-round weights of the
other models; results then go to <holdout>_round.
GRU_PATIENCE=<n> overrides their early-stopping patience (20); results then go to <holdout>_p<n>.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn, optim
from torch.utils.data import DataLoader

RAW = Path(os.environ["SOCNAV_DATA"]).resolve() / "raw"
RESULTS = Path(os.environ["SOCNAV_RESULTS"]).resolve()   # before the chdir below
BASELINE = Path(__file__).resolve().parents[3] / "external/SocNavData2026/baseline"   # the dataset's code, a submodule
sys.path.insert(0, str(BASELINE))
os.chdir(BASELINE)
from dataset_rnn import TrajectoryDataset, collate_fn  # noqa: E402
from rnn import RNNModel  # noqa: E402
from torch.nn.utils.rnn import pad_sequence  # noqa: E402

LABELED = "SocNav3_trajectories_labeled"


def file_raters() -> dict:
    """The rater of each labeled file's rating, matched on (trajectory, context, label) to the raw ratings files."""
    from socnav.inputs.config import Config
    from socnav.inputs.ratings import ratings_table
    here = os.getcwd()
    os.chdir(Path(__file__).resolve().parents[2])            # params/ paths are relative to socnav/
    try:
        R = ratings_table(Config.from_yaml("params/setup.yaml"))
    finally:
        os.chdir(here)
    R = R.assign(label=R.label.round(4), context=R.context.str.rstrip()).drop_duplicates(["idx", "context", "label"])
    key = {(i, c, lb): r for i, c, lb, r in zip(R.idx, R.context, R.label, R.rater)}
    out = {}
    for f in sorted((RAW / "labeled" / LABELED).glob("src*/*.json")):
        d = json.loads(f.read_text())
        out[f"{LABELED}/{f.parent.name}/{f.name}"] = key.get((int(f.name[:9]), d["context_description"].rstrip(), round(d["label"], 4)))
    return out


class WithRater(torch.utils.data.Dataset):
    """Their dataset plus each item's rater index (0 = unknown)."""
    def __init__(self, ds, files, rid):
        self.ds, k = ds, len(ds.data) // len(files)          # load-time augmentation stores each file k times in a row
        self.r = [rid.get(f, 0) for f in files for _ in range(k)]
        assert len(self.r) == len(ds.data)

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        x, y = self.ds[i]
        return x, y, self.r[i]


def collate_r(batch):
    seq, lab, r = zip(*batch)
    return (pad_sequence(seq, batch_first=True, padding_value=0), torch.stack(lab),
            torch.tensor([s.shape[0] - 1 for s in seq], dtype=torch.long), torch.tensor(r, dtype=torch.long))


class RaterRNN(RNNModel):
    """Their GRU with a rater embedding joined to the context features before the output layers."""
    def __init__(self, *a, n_ctx, n_raters, emb, **k):
        super().__init__(*a, context_vars=n_ctx + emb, **k)
        self.n_ctx, self.emb = n_ctx, nn.Embedding(n_raters + 1, emb)

    def forward(self, x, slengths, rid):
        out, _ = self.layer(x)
        out = torch.cat((out[torch.arange(out.shape[0]), slengths], x[:, 0, -self.n_ctx:], self.emb(rid)), 1)
        out = self.fc_layers(out)
        out = self.activation(out) if self.activation is not None else out
        return (out + 1.) / 2. if self.correct_output else out


def split(holdout: str):
    s = {k: (RAW / f"split/{k}_set_socnav3.txt").read_text().splitlines() for k in ("train", "val", "test")}
    if holdout == "none":
        return s["train"], s["val"], s["test"]
    if holdout == "all":   # every rating trains except their val split (early stopping); "test" = val, not a held-out score
        return s["train"] + s["test"], s["val"], s["val"]
    if holdout.endswith("_check"):   # their train/val minus the source; test = their test minus it (in-distribution) + all of it
        src = f"/{holdout[:-len('_check')]}/"
        return ([f for f in s["train"] if src not in f], [f for f in s["val"] if src not in f],
                [f for f in s["test"] if src not in f] + [f for f in s["train"] + s["val"] + s["test"] if src in f])
    if holdout.endswith("_half"):   # as the source held out, but the videos listed in GRU_HALF go to training
        src, half = f"/{holdout[:-len('_half')]}/", {int(l) for l in open(os.environ["GRU_HALF"]).read().split()}
        pool, vid = s["train"] + s["test"], lambda f: int(Path(f).name.split("_")[0])
        return ([f for f in pool if src not in f or vid(f) in half], [f for f in s["val"] if src not in f],
                [f for f in pool + s["val"] if src in f and vid(f) not in half])
    src = f"/{holdout}/"
    pool = s["train"] + s["test"]
    return ([f for f in pool if src not in f], [f for f in s["val"] if src not in f],
            [f for f in pool + s["val"] if src in f])


def main(holdout: str):
    C = yaml.safe_load(open(BASELINE / "train.yaml"))
    C["MAX_PATIENCE"] = int(os.environ.get("GRU_PATIENCE", C["MAX_PATIENCE"]))   # sensitivity check; theirs is 20
    if "GRU_THREADS" in os.environ:                          # CPU threads; torch's own choice otherwise
        torch.set_num_threads(int(os.environ["GRU_THREADS"]))
    dev = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")   # GPU when there is one
    torch.manual_seed(C["SEED"])
    np.random.seed(C["SEED"])
    ctx = str(RAW / "contexts" / Path(C["CONTEXTQ_FILE"]).name)
    lab, ft = str(RAW / "labeled"), C["FRAME THRESHOLD"]
    tr, va, te = split(holdout)
    mode = os.environ.get("GRU_RATER", "0")                  # 0: rater-blind; 1: rater identity; round: survey round
    use_r = mode in ("1", "round")
    out = RESULTS / "gru_retrain" / (holdout + ("" if C["MAX_PATIENCE"] == 20 else f"_p{C['MAX_PATIENCE']}")
                                     + {"0": "", "1": "_rater", "round": "_round"}[mode])
    out.mkdir(parents=True, exist_ok=True)
    print(f"{holdout}: train {len(tr)}  val {len(va)}  test {len(te)}", flush=True)
    dtr = TrajectoryDataset(tr, ctx, path=lab, frame_threshold=ft, data_augmentation=True)
    dva = TrajectoryDataset(va, ctx, path=lab, frame_threshold=ft, data_augmentation=True)
    dte = TrajectoryDataset(te, ctx, path=lab, frame_threshold=ft)
    if use_r:                                                 # rater indices from training raters only; others -> 0
        fr = file_raters()
        if mode == "round":                                   # session ids: digits = short round, timestamps = long
            fr = {f: ("short" if str(r).isdigit() else "long") for f, r in fr.items() if r is not None}
        known = sorted({fr[f] for f in tr if fr.get(f) is not None})
        rid = {f: known.index(fr[f]) + 1 for f in tr + va + te if fr.get(f) in known}
        print(f"raters: {len(known)} in training; test ratings by an unseen rater "
              f"{sum(f not in rid for f in te)}/{len(te)}", flush=True)
        dtr, dva, dte = WithRater(dtr, tr, rid), WithRater(dva, va, rid), WithRater(dte, te, rid)
        drop = 0.0 if mode == "round" else float(os.environ.get("GRU_RATER_DROP", 0.1))
        gen = torch.Generator().manual_seed(C["SEED"])
        coll = collate_r
        m = RaterRNN(len(dtr.ds.get_all_features()), C["HIDDEN_SIZE"], C["NUM_LAYERS"], C["RNN_TYPE"],
                     linear_layers=C["LINEAR_LAYERS"], activation=C["ACTIVATION"], dropout=C["DROPOUT"],
                     n_ctx=len(dtr.ds.get_context_features()), n_raters=len(known), emb=8).to(dev)
        fwd = lambda x, L, r: m(x, L, r.to(dev))              # noqa: E731
    else:
        coll = lambda b: (*collate_fn(b), torch.zeros(len(b), dtype=torch.long))   # noqa: E731
        m = RNNModel(len(dtr.get_all_features()), C["HIDDEN_SIZE"], C["NUM_LAYERS"], C["RNN_TYPE"],
                     linear_layers=C["LINEAR_LAYERS"], activation=C["ACTIVATION"],
                     context_vars=len(dtr.get_context_features()) if C["ADD_CONTEXT_TO_OUTPUT"] else 0,
                     dropout=C["DROPOUT"]).to(dev)
        fwd = lambda x, L, r: m(x, L)                         # noqa: E731
    Ltr = DataLoader(dtr, batch_size=C["BATCH_SIZE"], shuffle=True, collate_fn=coll, drop_last=True)
    Lva = DataLoader(dva, batch_size=C["BATCH_SIZE"], shuffle=False, collate_fn=coll)
    crit, opt = nn.MSELoss(), optim.Adam(m.parameters(), lr=C["LR"])
    best, patience, ck, rk = float("inf"), C["MAX_PATIENCE"], out / "best.pytorch", out / "resume.pt"
    ep0, best_ep = 1, 0
    if rk.exists():                                           # resume: weights, optimizer, counters after the last epoch
        R = torch.load(rk, weights_only=False, map_location=dev)
        m.load_state_dict(R["model"])
        if R.get("opt") is not None:
            opt.load_state_dict(R["opt"])
        if R.get("gen") is not None:
            gen.set_state(R["gen"].cpu())         # map_location moved it to the GPU
        best, patience, best_ep, ep0 = R["best"], R["patience"], R["best_ep"], R["ep"] + 1
        print(f"resumed after epoch {R['ep']} (best {best:.4f}@{best_ep}, patience {patience})", flush=True)
    for ep in range(ep0, C["MAX_EPOCHS"] + 1):
        t0 = time.time()
        m.train()
        tl = 0.0
        for x, y, L, rr in Ltr:
            x, y, L = x.to(dev), y.to(dev), L.to(dev)
            if use_r:                                         # rater dropout: teaches the unknown slot
                rr = torch.where(torch.rand(len(rr), generator=gen) < drop, 0, rr)
            loss = crit(fwd(x, L, rr).squeeze(), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tl += loss.item() * len(y)
        m.eval()
        vl = 0.0
        with torch.no_grad():
            for x, y, L, rr in Lva:
                x, y, L = x.to(dev), y.to(dev), L.to(dev)
                vl += crit(fwd(x, L, rr).squeeze(), y).item() * len(y)
        tl, vl = tl / len(dtr), vl / len(dva)
        if vl < best:
            best, patience, best_ep = vl, C["MAX_PATIENCE"], ep
            torch.save(m.state_dict(), ck)
        else:
            patience -= 1
        print(f"[{dev}] epoch {ep} train {tl:.4f} val {vl:.4f} best {best:.4f}@{best_ep} patience {patience} "
              f"{time.time() - t0:.0f}s", flush=True)
        torch.save(dict(model=m.state_dict(), opt=opt.state_dict(), gen=gen.get_state() if use_r else None, best=best,
                        patience=patience, best_ep=best_ep, ep=ep), rk)
        if patience == 0:
            break
    m.load_state_dict(torch.load(ck, weights_only=True, map_location=dev))
    m.eval()
    P, Y = [], []
    with torch.no_grad():
        for x, y, L, rr in DataLoader(dte, batch_size=32, shuffle=False, collate_fn=coll):
            P += fwd(x.to(dev), L.to(dev), rr).squeeze(-1).tolist()
            Y += y.tolist()
    P, Y = np.array(P), np.array(Y)
    r = float(np.corrcoef(P, Y)[0, 1])
    (out / "test.json").write_text(json.dumps(dict(holdout=holdout, best_epoch=best_ep, val_loss=best, r=r,
                                                   mse=float(np.mean((P - Y) ** 2)), files=te,
                                                   pred=P.tolist(), label=Y.tolist())))
    print(f"{holdout} test n={len(Y)} r={r:.3f} MSE={np.mean((P - Y) ** 2):.4f} best epoch {best_ep}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
