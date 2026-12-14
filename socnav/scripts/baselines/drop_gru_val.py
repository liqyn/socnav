"""Same training ratings as the GRU: drop the GRU's early-stopping ratings (their val split, minus the held-out source).

The GRU keeps its validation ratings out of training to decide when to stop. Our models need no such set, so
for the strictest comparison they also leave those ratings out. Matched on trajectory, context and label.

    python scripts/baselines/drop_gru_val.py <ratings csv in> <ratings csv out> [held-out source]
"""
import json
import os
import sys
from pathlib import Path

import pandas as pd

RAW = Path(os.environ["SOCNAV_DATA"]) / "raw"


def main(src_csv, out, holdout="src4"):
    val = [f for f in (RAW / "split/val_set_socnav3.txt").read_text().splitlines() if f"/{holdout}/" not in f]
    key = {(int(f.split("/")[-1][:9]), json.loads((RAW / "labeled" / f).read_text())["context_description"].rstrip(),
            round(json.loads((RAW / "labeled" / f).read_text())["label"], 4)) for f in val}
    R = pd.read_csv(src_csv, dtype={"rater": str})
    hit = [(i, c.rstrip(), round(lb, 4)) in key for i, c, lb in zip(R.idx, R.context, R.label)]
    R[[not h for h in hit]].to_csv(out, index=False)
    print(f"{len(val)} GRU val ratings; dropped {sum(hit)} of {len(R)} rows; wrote {out}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
