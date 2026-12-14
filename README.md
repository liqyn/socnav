# socnav

**Demo: [replays of our scenes](https://liqyn.github.io/socnav/)**, with what each model predicts people would say.

![A test pair from the demo](docs/media/forced_vs_chosen.gif)

*Our model forgives the forced pass (+.13 predicted rating), because the best available path could do little better.*

Code for our paper on how people rate a robot's navigation, using the SocNavData2026 ratings. A rater judges the robot
against the paths it could have taken, costed by the rater's own trade-off between time lost and the discomfort it
causes people nearby.

## Code structure

- `socnav/`: the model.
  - `params/`: every setting. `setup.yaml` (data, maps, per-source constants), `planner.yaml` (the paths a rater
    imagines), `rating_models.yaml` (the rating model, ours is `ours_per_rater`), `scenarios.yaml` (our scenes).
  - `python/socnav/model/`: the planner. `lattice.py` (moves and discomfort), `best_path.py` (the best path for a
    given trade-off), `limited_knowledge.py` (the driver who sees only what the robot saw, and its hindsight version),
    `run_paths.py` (runs it on every rated video).
  - `julia/SocNavRating/`: the rating. `src/value_model.jl` is the cost and the rating, `src/inference.jl` the MCMC,
    `scripts/heldout.jl` fits on training ratings and predicts held-out ones.
  - `python/socnav/inputs/`, `scripts/inputs/`: reading the dataset, and the tables the model reads.
  - `scripts/robots_mind/`: what the robot seems to value, read from its moves.
  - `scripts/baselines/`, `python/socnav/baselines/`: the GRU and the metric regression (the dataset paper's
    metrics, called "Paper metrics" in the tables and the demo).
- `paper/tests/`: the paper's analyses. Its README says which script gives which number.
- `paper/replay/`: builds the data for the demo.
- `results/`: what the paper reports. `inputs/` holds the tables the models read, `heldout/` the held-out fits
  (`final_table.md` is Table 1), `scenes/` the scene fits, `paper_metrics/` the dataset paper's metrics.
- `docs/`: the demo page.

## Install

Clone with `git clone --recursive`, or run `git submodule update --init` in a clone made without it: the dataset's
code (the GRU and their metrics) comes in as a submodule at `external/SocNavData2026/`, pinned to the version we used.

Python 3.12 and Julia 1.13 or later (the manifest was made with 1.13).

```bash
uv venv .venv && uv pip install numpy scipy pandas pyyaml shapely matplotlib torch   # torch only for the GRU, matplotlib only for quick_fit.py
julia --project=socnav/julia/SocNavRating -e 'using Pkg; Pkg.instantiate()'
```

## Data

Everything comes from SocNavData2026. Their code ([GitHub](https://github.com/SocNavData/SocNavData2026)) is the
submodule above; the data is on their
[Dropbox](https://www.dropbox.com/scl/fo/5mdx98kxux31tpz17t737/ABZuqYOXVMrcGJmUGeBQBo0?rlkey=70f89t67bg4zoa6g6lw5dcflg&st=2o6n9lbn&dl=0).
From the Dropbox, download the folders `dataset/labeled`, `ratings`, `contexts` and `dataset/split`. Each downloads
as a zip (`labeled.zip`, `ratings.zip`, `contexts.zip`, `split.zip`). Below, `<zips>` is the folder the four zips
were saved to (e.g. `~/Downloads`), and `<data>` is a folder you choose to keep the dataset in (e.g. `~/socnav_data`;
the code also builds its caches there). Unzip into `<data>/raw/`:

```bash
mkdir -p <data>/raw && cd <data>/raw
for z in labeled ratings contexts split; do unzip <zips>/$z.zip -d $z; done
(cd labeled && unzip SocNav3_trajectories_labeled.zip && unzip SocNav3_trajectories_control_labeled.zip)
(cd ratings && unzip selected_ratings.zip)
```

This gives:

```
<data>/raw/
├── labeled/
│   ├── SocNav3_trajectories_labeled/
│   │   ├── src1/ ... src6/
│   │   └── trajectory_variants.json
│   └── SocNav3_trajectories_control_labeled/
├── ratings/
│   └── selected_ratings/
├── contexts/
└── split/
```

The zips left inside `labeled/` and `ratings/` are not used.

Then set, as absolute paths:

```bash
export SOCNAV_DATA=<data>          # caches/ is built here
export SOCNAV_RESULTS=<results>    # run outputs
export PYTHONPATH=<repo>/socnav/python
```

The tables in `results/` are built from their ratings. Their repository is GPL-3; please cite their paper
([arXiv 2509.01251](https://arxiv.org/abs/2509.01251)) if you use them.

## Checking our numbers

`paper/tests/README.md` lists the script behind every number in the paper, which numbers need refits, and how to run
them.

### Quick refit check

This needs only the install above, not the raw data. From the repo root:

```bash
python paper/tests/quick_fit.py          # or another held-out source: python paper/tests/quick_fit.py src3
open paper/tests/run/quick/quick_fit_src4_per_rater.png
```

It refits the final per-rater model with src4 held out (`--group-only` fits the group-only model) and prints its
held-out r beside the saved fit's. It also plots each fitted value with its 95%
interval beside the saved one: the comparison weight, the worst-moment weight, the hindsight share and the not-arrived
penalty.

## Reproducing our results

This reruns everything, from the raw data to the fits and the demo. From `socnav/`, with
`B=$SOCNAV_RESULTS/base`:

```bash
# 1. caches: ratings table, tracks, maps
python -m socnav.inputs.build_caches params/setup.yaml
# 2. one row per rating; drop the GRU's early-stopping ratings so all models train on the same ones
python scripts/inputs/base_ratings.py params/setup.yaml $B/ratings_base.csv
python scripts/baselines/drop_gru_val.py $B/ratings_base.csv $B/ratings_base_noval.csv
# 3. the imagined paths for every video (run.workers=N runs videos in parallel)
python -m socnav.model.run_paths params/setup.yaml params/planner.yaml run.name=<table>
# 4. the robot's mind
python scripts/robots_mind/robot_steps.py table params/setup.yaml params/planner.yaml <steps.npz>
python scripts/robots_mind/robot_steps.py posterior <steps.npz> $B/ratings_base.csv <rx.csv> <beta.txt>
# 5. the tables the rating model reads (<table.npz> is $SOCNAV_RESULTS/<table>/regret/table.npz):
#    ratings.csv for the held-out fits, ratings_all.csv (every rating) for the scenes
python scripts/inputs/paths_ratings.py $B/ratings_base_noval.csv <table.npz> <rx.csv> ratings.csv
python scripts/inputs/paths_ratings.py $B/ratings_base.csv <table.npz> <rx.csv> ratings_all.csv
# 6. leave one environment out: the splits and fit configs come from ../paper/tests/make_configs.py
#    (the training file and run name are the only changes from the configs in ../results/heldout/fits/)
julia --project=julia/SocNavRating julia/SocNavRating/scripts/heldout.jl <fit.yaml> <test.csv>
#    (paper/tests/README.md has the commands for every fit behind the paper's numbers)
# 7. the GRU with each environment held out (src1 to src6): rater-blind, with raters and with rater groups;
#    for half of src4 run src4_half with GRU_HALF=../results/inputs/src4_half_train_ids.txt.
#    Each run writes $SOCNAV_RESULTS/gru_retrain/<split>_p80[_rater|_round]/test.json
GRU_PATIENCE=80 python scripts/baselines/gru_retrain.py src4
GRU_PATIENCE=80 GRU_RATER=1 python scripts/baselines/gru_retrain.py src4
GRU_PATIENCE=80 GRU_RATER=round python scripts/baselines/gru_retrain.py src4
# 8. the dataset paper's metrics: per video, then the held-out fits of the metric regression
python scripts/baselines/paper_table3.py <table3.csv>
python scripts/baselines/paper_metric_rater.py <pm dir>        # writes <pm dir>/metrics_all.csv
python scripts/baselines/paper_metric_heldout.py <dir with the step-6 splits> <pm dir>/metrics_all.csv <pm out> pmheld
julia --project=julia/SocNavRating julia/SocNavRating/scripts/heldout.jl <pm out>/paper_metrics_<split>.yaml <test.csv>
# 9. our scenes, with every rating in training (the GRU too). First set paths.ratings in the two scene fit configs
#    (../results/scenes/fits/) to ratings_all.csv
GRU_PATIENCE=80 GRU_RATER=round python scripts/baselines/gru_retrain.py all
python scripts/inputs/scenario_inputs.py params/scenarios.yaml params/planner.yaml ratings_all.csv <beta.txt> <scenes dir>/scenes.csv
cp ratings_all.csv <scenes dir>/
julia --project=julia/SocNavRating julia/SocNavRating/scripts/heldout.jl ../results/scenes/fits/ours_per_rater.yaml <scenes dir>/scenes.csv
julia --project=julia/SocNavRating julia/SocNavRating/scripts/heldout.jl ../results/scenes/fits/ours_group_only.yaml <scenes dir>/scenes.csv
julia --project=julia/SocNavRating ../paper/replay/scene_sweep.jl ../results/scenes/fits/ours_per_rater.yaml <scenes dir>/scenes.csv ours_per_rater long
python scripts/baselines/paper_metric_scenes.py params/scenarios.yaml ../results/scenes/fits/ours_group_only.yaml <scenes dir> <pm dir>/metrics_all.csv <pm scenes>
julia --project=julia/SocNavRating julia/SocNavRating/scripts/heldout.jl <pm scenes>/paper_metrics.yaml <scenes dir>/scenes.csv
GRU_SCENES_ROUND_RUN=all_p80_round GRU_ROUND_ONLY=1 python scripts/baselines/gru_scenes.py params/scenarios.yaml <scenes dir>/page/gru_scenes.csv
# 10. the demo. First copy into <scenes dir>/page/heldout/: final_all_<split>.csv, the per-rater fit's
#     heldout/predictions.csv from step 6, and gru_<split>.json, the per-rater GRU's test.json from step 7
python ../paper/replay/replay_final.py params/scenarios.yaml params/planner.yaml <scenes dir> ../docs
python ../paper/replay/heldout_table.py ../results/heldout/final_table.csv ../docs/heldout_groups.json
```

Table 1 (`results/heldout/final_table.csv`) and `results/heldout/predictions_by_rating.csv` are assembled from the
held-out predictions of steps 6 to 8 (one row per rating, every model); `paper/tests/table1.py` checks every cell.

The fit configs we used are in `results/heldout/fits/`, one per model (the seven splits differ only in the training
file; `paper/tests/make_configs.py` writes runnable ones). Any setting can be changed on the command line as
`section.key=value`.
