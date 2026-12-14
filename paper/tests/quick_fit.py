"""Quick refit: the final model with one source held out, against the shipped fit.

    python paper/tests/quick_fit.py [split] [--group-only]   (from the repo root; split src1-src6, default src4)

Fits the per-rater model (a few minutes; --group-only: about 30 s) on every other source, prints held-out r per rater group, and plots each fitted
value with its 95% interval beside the shipped estimate (results/heldout/params.csv) for the same split.
Writes paper/tests/run/quick/<split>_<fit>/ (the fit) and quick_fit_<split>_<fit>.png.
"""
import os
import subprocess
import sys

import matplotlib.pyplot as plt
import pandas as pd

from common import config, final_model, r

ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
SPLIT = ARGS[0] if ARGS else "src4"
FIT = "group_only" if "--group-only" in sys.argv else "per_rater"
OUT = os.path.abspath(f"paper/tests/run/quick/{SPLIT}_{FIT}")
VALUES = [  # (parameter stem, label)
    ("rel", "comparison weight rho\n(0 = outcome only, 1 = against the best path)"),
    ("w_worst", "worst-moment weight w\n(vs total discomfort)"),
    ("hindsight_m", "hindsight share m\n(0 = what the robot could know)"),
    ("arrive_penalty_s", "not-arrived penalty G (s)"),
]
GROUPS = [("group1", "long sessions"), ("group2", "short sessions")]

# split and config
os.makedirs(OUT, exist_ok=True)
R = pd.read_csv("results/inputs/ratings.csv", dtype={"rater": str}, low_memory=False)
test = R.src == SPLIT
R[~test].to_csv(f"{OUT}/train.csv", index=False)
R[test].to_csv(f"{OUT}/test.csv", index=False)
t, per_rater, group_only = final_model()
spec = per_rater if FIT == "per_rater" else group_only
open(f"{OUT}/fit.yaml", "w").write(config(t, f"{OUT}/train.csv", OUT, "  m: {" + spec + "}", "fit"))

# fit (the same command fit.sh runs)
print(f"fitting the final model ({FIT}) without {SPLIT} ...")
subprocess.run(["julia", "--project=julia/SocNavRating", "julia/SocNavRating/scripts/heldout.jl",
                f"{OUT}/fit.yaml", f"{OUT}/test.csv"], cwd="socnav", check=True)

# held-out r, refit vs shipped
pred = pd.read_csv(f"{OUT}/fit/heldout/predictions.csv", dtype={"rater": str})
rater_group = R.drop_duplicates("rater").set_index("rater").rater_group
pred["group"] = rater_group.reindex(pred.rater.str.lstrip("s")).values   # short-session ids are saved with an s prefix
shipped = pd.read_csv("results/heldout/predictions_by_rating.csv", dtype={"rater": str})
shipped = shipped[shipped.split == SPLIT]
print(f"\nheld-out r on {SPLIT}       refit   shipped")
for g in ("long", "short"):
    a = pred[pred.group == g]
    b = shipped[shipped.group == g]
    print(f"  {g:5s} sessions ({len(a):4d})   {r(a.pred, a.label):.3f}   {r(b[f"ours_{FIT}"], b.label):.3f}")

# fitted values with intervals
new = pd.read_csv(f"{OUT}/fit/heldout/params.csv").set_index("param")
old = pd.read_csv("results/heldout/params.csv")
old = old[(old.split == SPLIT) & (old.model == f"ours_{FIT}")].set_index("param")

fig, axes = plt.subplots(1, len(VALUES), figsize=(3.2 * len(VALUES), 3.4))
for ax, (stem, label) in zip(axes, VALUES):
    for i, (suffix, gname) in enumerate(GROUPS):
        key = f"{stem}_{suffix}"
        for dy, P, style in ((-0.12, new, dict(color="C0", label="refit")),
                             (0.12, old, dict(color="0.5", mfc="white", label="shipped"))):
            m, lo, hi = P.loc[key, ["mean", "q025", "q975"]]
            ax.errorbar(m, i + dy, xerr=[[m - lo], [hi - m]], fmt="o", capsize=3, **style)
    ax.set_yticks(range(len(GROUPS)), [g for _, g in GROUPS])
    ax.set_ylim(-0.6, len(GROUPS) - 0.4)
    ax.invert_yaxis()
    ax.set_title(label, fontsize=9)
    ax.grid(axis="x", alpha=0.3)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles[:2], labels[:2], loc="lower center", ncol=2, frameon=False)
fig.suptitle(f"Final model ({FIT.replace('_', '-')}), {SPLIT} held out: posterior mean and 95% interval", fontsize=10)
fig.tight_layout(rect=(0, 0.08, 1, 0.95))
png = f"paper/tests/run/quick/quick_fit_{SPLIT}_{FIT}.png"
fig.savefig(png, dpi=150)
print("\nplot:", png)
print("largest |refit - shipped| over the plotted means:",
      f"{max(abs(new.loc[f'{s}_{g}', 'mean'] - old.loc[f'{s}_{g}', 'mean']) for s, _ in VALUES for g, _ in GROUPS):.2e}")
