# Tests

The analyses behind the results. Run every script from the repo root, e.g. `python paper/tests/score.py`.
Most scripts read the saved predictions (`results/heldout/`, `paper/tests/saved/`). Those marked "needs the fits"
need the refits at the end of this file; their saved output is listed beside them.

## Which script gives which result

| Test | Script | Prints |
|---|---|---|
| Ablations, crowding instead of comparison, arrival only | `score.py` | e.g. no comparison .639; arrival src6 .859 |
| Removing the comparison, per long-session rater | `rater_check.py` | "negative for 9 of 11" |
| Whether urgency alone predicts ratings | `urgency_check.py` | r .003; three group means |
| Comparison with human raters (691 clips; 252 clips rated twice) | `noise_ceiling.py` | sections 1b and 2 |
| Independent regression (limited and hindsight best paths) | `model_free_check.py` | all of these |
| Same, at exchange rates 10 to 500, and the shuffled placebo | `model_free_robustness.py` | placebo 95% range [−0.101, 0.104] |
| Seed variation (77 refits) | `seeds.py` (needs the fits) | `saved/seeds_output.txt` |
| Convergence (R-hat over four chains on all ratings) | `rhat.py` (needs the fits) | `saved/rhat_output.txt` |
| Posteriors | `posteriors.py` | `saved/posteriors.csv` |
| Held-out table | `table1.py` | "192 of 192 cells match" |
| New rater, one rater group predicting the other, new clips | `score_other_splits.py` (needs the fits) | `saved/score_other_splits_output.txt` |

The GRU reproduction and the dataset paper's metrics are in `socnav/scripts/baselines/` (`paper_table3.py`,
`paper_metric_*.py`), with results in `results/paper_metrics/`.

## Ablations

Each variant is the final model (`results/heldout/fits/ours_per_rater.yaml`) with one change, fitted per-rater and
group-only on the seven held-out splits. Fits are named `<variant>_<per_rater|group_only>_<split>`; seed refits add
`_seed1`, `_seed2`.

| Name | Row | Change |
|---|---|---|
| `final` | Ours | none |
| `no_comparison` | No comparison | `rel_fixed: 0.0` |
| `crowding_instead` | Crowding instead of comparison | `rel_fixed: 0.0, crowd: crowd_direct` |
| `comparison_plus_crowding` | Full model + crowding | `crowd: crowd_direct` |
| `no_hindsight` | No hindsight | `hindsight: false` |
| `no_urgency` | No urgency | `context: false` |
| `no_hindsight_no_urgency` | No hindsight, no urgency | `hindsight: false, context: false` |
| `arrival_only` | Arrival only | Beta regression on `reached_long, reached_short, round_short` |

`crowd_direct` is the worst-moment discomfort on the planner's fastest path, i.e. how crowded the direct route was.
`make_configs.py` adds it to the split files.

## Rerunning the fits

```
python paper/tests/make_configs.py    # splits and configs: 189 main (ablations, seed refits), 45 other, 8 scenes
JOBS=8 bash paper/tests/fit.sh main     # skips finished fits; fit.sh main "no_comparison_*" runs a subset
JOBS=8 bash paper/tests/fit.sh other    # new rater, other rater group, new clips
bash paper/tests/fit.sh scenes         # four chains on all ratings, for rhat.py
```

Fits land in `paper/tests/run/`, and the scripts that use them read them there instead of the saved outputs.
