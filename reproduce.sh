#!/bin/bash
# Reproduce the README results: train both algorithms on 3 seeds, then the learning curves and the GIFs.
# --skip-training   # only the figure and GIFs, from the models already in models/
set -euo pipefail
cd "$(dirname "$0")"

SEEDS=(0 1 2)
OUT=${OUT:-docs}
export MPLBACKEND=Agg  # save the GIFs without opening a window
export MUJOCO_GL=egl   # render them without a display

if [[ "${1:-}" != "--skip-training" ]]; then
  for i in "${SEEDS[@]}"; do
    python -m ppo.train_ppo train_seed="$i" name="ppo_flip_seed$i"            
    python -m tdmpc2.train_tdmpc2 train_seed="$i" name="tdmpc2_flip_seed$i"   
  done
fi

python -m scripts.plot_curves out="$OUT/learning_curves.png"
python -m scripts.animate_rollout policy=ppo_flip_seed0 plots=false save="$OUT/ppo_flip.gif"
python -m scripts.animate_rollout policy=tdmpc2_flip_seed0 plots=false save="$OUT/tdmpc2_flip.gif"
python -m scripts.animate_rollout policy=tdmpc2_flip_seed0 plan=false plots=false save="$OUT/tdmpc2_flip_no_plan.gif"
