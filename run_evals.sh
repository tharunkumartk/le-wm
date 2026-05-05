#!/usr/bin/env bash
# Run PushT planning eval on baseline + RIDe final checkpoints sequentially
# (eval is GPU-heavy; run on a single GPU to avoid memory issues).

set -e

EXP_ROOT=/scratch/gpfs/EHAZAN/tharuntk/leworldmodel-exp/ride_runs
export STABLEWM_HOME=/scratch/gpfs/EHAZAN/tharuntk/leworldmodel-exp/stablewm_home
export MUJOCO_GL=egl

NUM_EVAL=${NUM_EVAL:-50}
N_STEPS=${N_STEPS:-30}
GPU=${GPU:-0}

OUT=$EXP_ROOT/eval_results.jsonl
echo "writing to $OUT"

for run in baseline_v1 ride_v1; do
  ckpt=$EXP_ROOT/$run/checkpoints/lewm_final_object.ckpt
  if [ ! -f $ckpt ]; then
    echo "SKIP $run: no $ckpt"
    continue
  fi
  echo "=== eval $run ==="
  CUDA_VISIBLE_DEVICES=$GPU /home/tt6444/le-wm/.venv/bin/python /home/tt6444/le-wm/eval_ride.py \
    --ckpt_path $ckpt \
    --num_eval $NUM_EVAL \
    --n_steps $N_STEPS \
    --out_path $OUT 2>&1 | tail -5
done
