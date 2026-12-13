#!/usr/bin/env bash
# Runs every experiment of the project in order. ~1.5 h for the brain dataset on a laptop CPU,
# much less on a Colab/Kaggle GPU. Each stage can be run on its own: ./run_experiments.sh 2
set -e
cd "$(dirname "$0")"
PY=${PY:-python}
STAGE=${1:-all}

# Stage 1 - the paper's 6 architectures on our dataset, VALIDATION only (paper Table 3)
if [[ $STAGE == all || $STAGE == 1 ]]; then
  for m in arch1 arch2 arch3 arch4 arch5 arch6; do $PY src/train.py --dataset brain --model $m --seed 42; done
fi

# Stage 2 - bonus: choose the improvement on the VALIDATION set (seed 42)
if [[ $STAGE == all || $STAGE == 2 ]]; then
  for m in arch6_aug improved improved_noaug improved_nobn improved_nodrop; do
    $PY src/train.py --dataset brain --model $m --seed 42
  done
fi

# Stage 3 - final runs, TEST set used once: paper model, baseline, improved model; 3 seeds each
if [[ $STAGE == all || $STAGE == 3 ]]; then
  for s in 42 7 2024; do
    for m in arch6 mlp arch6_aug; do $PY src/train.py --dataset brain --model $m --seed $s --test --tag final; done
  done
fi

# Stage 4 - bonus: the paper's own dataset (malaria) - original vs improved, 3 seeds each
if [[ $STAGE == all || $STAGE == 4 ]]; then
  for s in 42 7 2024; do
    for m in arch6 arch6_aug; do $PY src/train.py --dataset malaria --model $m --seed $s --test --tag final; done
  done
fi

# Stage 5 - bonus: additional Arabic dataset (AHCD, 28 handwritten letters): paper model,
# baseline and the selected augmentation WITHOUT flips (a mirrored letter is another letter).
# The fixed (official, writer-independent) test set is evaluated only in these final runs.
if [[ $STAGE == all || $STAGE == 5 ]]; then
  for s in 42 7 2024; do
    for m in arch6 mlp arch6_aug_noflip; do
      $PY src/train.py --dataset arabic --model $m --seed $s --test --tag final
    done
  done
fi

$PY src/summarize.py
