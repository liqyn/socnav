"""Correlations and fit configs shared by the paper tests."""
import re

import numpy as np


def r(a, b, more_than=None):
    """Pearson r; with more_than, nan unless there are more than that many values and neither side is constant."""
    if more_than is None:
        return np.corrcoef(a, b)[0, 1]
    a, b = np.asarray(a, float), np.asarray(b, float)
    return np.corrcoef(a, b)[0, 1] if len(a) > more_than and a.std() > 0 and b.std() > 0 else np.nan


def wr(D, by, a, b="label", more_than=None):
    """r within each group of `by`, averaged with weights = group size (groups with no r skipped)."""
    rs = [(r(g[a], g[b], more_than), len(g)) for _, g in D.groupby(by)]
    rs = [(x, n) for x, n in rs if not np.isnan(x)]
    return sum(x * n for x, n in rs) / sum(n for _, n in rs) if rs else np.nan


def final_model():
    """The shipped src4 config and its final model spec, per-rater (FULL) and group-only (GO)."""
    t = open("results/heldout/fits/ours_per_rater.yaml").read()
    full = re.search(r"^  ours_per_rater: \{(.*)\}$", t, re.M).group(1)
    go = full.replace("per_rater: true, rater_scale: true, ", "") + ", per_rater: false, rater_scale: false, rater_leniency: false"
    return t, full, go


def config(t, ratings, results, models, name, seed=0):
    """Config text t with its training ratings, results folder, model lines, run name and MCMC seed replaced."""
    y = re.sub(r"ratings: .*", f"ratings: {ratings}", t)
    y = re.sub(r"results: .*", f"results: {results}", y)
    y = re.sub(r"models:\n(  .*\n)+", "models:\n" + models + "\n", y)
    y = re.sub(r"seed: 0", f"seed: {seed}", y)
    return re.sub(r"name: .*", f"name: {name}", y)
