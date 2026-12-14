"""Posterior means and 95% intervals behind Fig. 3, for the long-session group.

    python paper/tests/posteriors.py   (from the repo root)

One row per held-out split (the per-rater fits), and "all": the per-rater fit on all ratings (results/scenes/).
"""
import numpy as np
import pandas as pd

SPLITS = ["src1", "src2", "src3", "src4", "src5", "src6", "half"]
ROWS = [  # (label, parameter, transform)
    ("comparison weight rho", "rel_group1", None),
    ("worst-moment weight w", "w_worst_group1", None),
    ("hindsight share m", "hindsight_m_group1", None),
    ("exchange rate lambda (s per unit of discomfort)", "m_lam", np.exp),
    ("not-arrived penalty G (s)", "arrive_penalty_s_group1", None),
    ("raters' spread in log lambda", "sd_lam", None),
    ("raters' spread in leniency tau", "tau_group1", None),
]

Q = pd.read_csv("results/heldout/params.csv")
fits = {sp: Q[Q.split == sp] for sp in SPLITS}
fits["all"] = pd.read_csv("results/scenes/params.csv")

out = []
for sp, p in fits.items():
    p = p[p.model == "ours_per_rater"].set_index("param")
    for label, key, f in ROWS:
        f = f or (lambda v: v)
        out.append(dict(param=label, held_out=sp, **{c: f(p.loc[key, c]) for c in ("mean", "q025", "q975")}))
T = pd.DataFrame(out)
T.to_csv("paper/tests/saved/posteriors.csv", index=False)

for label, g in T.groupby("param", sort=False):
    print(f"{label:32s} " + "  ".join(f"{x.held_out}: {x['mean']:.2f} [{x.q025:.2f}, {x.q975:.2f}]"
                                      for _, x in g.iterrows()))
