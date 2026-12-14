"""How well urgency alone predicts long-session ratings.

    python paper/tests/urgency_check.py   (from the repo root)

Prints r of urgency with the rating, and the mean rating in three groups split at the urgency terciles.
"""
import numpy as np
import pandas as pd

d = pd.read_csv("results/inputs/ratings.csv", low_memory=False, usecols=["rater_group", "ctx_urgency", "label"])
d = d[d.rater_group == "long"]
print(f"long ratings {len(d)}; urgency range {d.ctx_urgency.min():.2f} to {d.ctx_urgency.max():.2f}, "
      f"median {d.ctx_urgency.median():.2f}")
print(f"r(urgency, rating) = {np.corrcoef(d.ctx_urgency, d.label)[0, 1]:.3f}")

# tasks with the same urgency stay in one group, so the group sizes differ a little
g = pd.qcut(d.ctx_urgency, 3, labels=["relaxed", "moderate", "urgent"])
print(d.groupby(g, observed=True)
       .agg(n=("label", "size"), urgency=("ctx_urgency", "median"), mean_rating=("label", "mean"))
       .round(3))
