# Paper tests

The analyses behind the paper's numbers. Run every script from the repo root, e.g. `python paper/tests/score.py`.
No new fits are needed: the scripts read the saved predictions (`results/heldout/`, `paper/tests/saved/`), or fresh
ones if you rerun the fits (end of this file).

## Which script gives which number

| In the paper | Script | Prints |
|---|---|---|
| Ablations table, crowding instead of comparison, arrival only (src6 r = .86) | `score.py` | e.g. no comparison .608; arrival src6 .859 |
| Removing the comparison lowers r for 9 of 11 long-session raters | `rater_check.py` | "negative for 9 of 11" |
| Urgency alone does not predict ratings (r = .003; .60, .63, .61 by urgency) | `urgency_check.py` | r .003; three group means |
| Comparison with human raters (691 clips: .65 vs .58; 252 clips: .81 vs .62) | `noise_ceiling.py` | sections 1b and 2 |
| Independent regression (+0.48, +0.60, hindsight +0.47, costs correlate .95) | `model_free_check.py` | all of these |
| Same, at exchange rates 10 to 500, and the shuffled placebo | `model_free_robustness.py` | placebo 95% range [−0.13, +0.14] |
| Seed variation (77 refits vary r by .001 to .003) | `seeds.py` (needs the refits) | `saved/seeds_output.txt` |
| Convergence (R-hat over four chains on all ratings) | `rhat.py` (needs the scene fits) | `saved/rhat_output.txt` |
| Posteriors (Fig. 3) | `posteriors.py` | `saved/posteriors.csv` |
| Table 1 | `table1.py` | "192 of 192 cells match" |
| New rater (.634), one rater group predicting the other (.52 vs .63), new clips (.639, .672) | `score_other_splits.py` (needs the fits) | `saved/score_other_splits_output.txt` |

Table 1 is saved in `results/heldout/final_table.md`; `table1.py` recomputes every cell from the saved predictions.
The GRU reproduction and the dataset paper's metrics are in `socnav/scripts/baselines/` (`paper_table3.py`,
`paper_metric_*.py`), with results in `results/paper_metrics/`.

The saved `score_other_splits_output.txt` also prints two tests not in the paper (each rater fitted alone, and
training on arrived runs only), which the script does not run.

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

## Quick refit (a few minutes)

```
python paper/tests/quick_fit.py        # or: python paper/tests/quick_fit.py src3; add --group-only for a 30 s fit
```

Refits the final per-rater model with src4 held out, prints its held-out r per rater group beside the shipped
fit's (.613 for the long sessions), and plots each fitted value with its 95% interval beside the shipped one
(`paper/tests/run/quick/quick_fit_src4_per_rater.png`). The two agree to rounding error.

## Rerunning the fits (slow)

```
python paper/tests/make_configs.py    # splits and configs: 189 main (ablations, seed refits), 45 other, 10 scenes
JOBS=8 bash paper/tests/fit.sh main     # skips finished fits; fit.sh main "no_comparison_*" runs a subset
JOBS=8 bash paper/tests/fit.sh other    # new rater, other rater group, new clips
bash paper/tests/fit.sh scenes         # four chains on all ratings, for rhat.py
```

A group-only src3 fit takes about 3 minutes on one core. Rerunning six of them reproduced the saved predictions exactly.
