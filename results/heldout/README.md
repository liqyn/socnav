# Held-out results

Each model is fitted with one environment held out (src1 to src6), or half of src4 (`half`), and predicts the held-out
ratings.

- `final_table.csv`, `final_table.md`: the held-out table. `paper/tests/table1.py` recomputes it from the files below.
- `predictions_by_rating.csv`: one row per held-out rating with every model's prediction, for paired comparisons.
  Columns: `split`, `source`, `video`, `rater`, `group` (long or short session), `context`, `label` (the rating, 0 to 1),
  then `ours_*`, `ours_mind_*` (ours + robot's mind), `paper_metrics_*` and `gru_*`. `per_rater` knows the rater;
  `group_only` knows only the rater group.
- `predictions_gru.csv`: the GRU's predictions. `version` is `raters` (it knows the rater) or `groups`. The held-out table uses
  the rows with `in_table` True; two ratings each in src4 and half cannot be told apart in its output, so they are
  blank in `predictions_by_rating.csv`.
- `params.csv`: posterior mean and 95% interval of every fitted value, per model and split.
- `fits/`: the fit config of each model. The seven splits differ only in the training file.

A src4 rating can appear in both src4 and half, so use one split at a time. The ratings are not independent (several
raters rate each video, each rater rates many videos): resample whole videos or whole raters, not single ratings.
There is one trained GRU per split and version (seed 123456, the authors' setting), so these files show uncertainty
over ratings, not over retraining.
