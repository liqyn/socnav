#!/bin/bash
# Fit the configs of one set, skipping finished ones, $JOBS at a time (default 4). Run from the repo root:
#   bash paper/tests/fit.sh main ["no_comparison_*"] main configs from make_configs.py, each tested on its held-out source
#   bash paper/tests/fit.sh other ["leave_out_*"]   other configs from make_configs.py, each with its own test csv
#   bash paper/tests/fit.sh scenes             scene configs from make_configs.py, on the scenes; every draw saved for rhat.py
W=$PWD/paper/tests/run; S=$PWD/results/scenes/scenes.csv
case $1 in
  main)   Y=yaml;        O=out;        testcsv() { echo $W/splits/${1##*_}_test.csv; } ;;
  other)  Y=other_yaml;  O=out;        testcsv() { echo $W/other_splits/$1_test.csv; } ;;
  scenes) Y=yaml_scenes; O=out_scenes; testcsv() { echo $S; }; export HELDOUT_DRAWS=1 ;;
  *) echo "usage: bash paper/tests/fit.sh main|other|scenes [pattern]"; exit 1 ;;
esac
mkdir -p $W/$O; cd socnav
for y in $W/$Y/${2:-*}.yaml; do
  n=$(basename $y .yaml)
  [ -f $W/$O/$n/heldout/predictions.csv ] && continue
  echo "julia --project=julia/SocNavRating julia/SocNavRating/scripts/heldout.jl $y $(testcsv $n) > $W/$O/$n.log 2>&1"
done | tr "\n" "\0" | xargs -0 -n 1 -P ${JOBS:-4} sh -c
