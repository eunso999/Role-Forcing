#!/bin/bash
# Run role-split memory inference with Self-Forcing base model (1 GPU)
# Memory frames are compressed per head: diagonal -> per-(h,w) EMA,
# non-diagonal -> content-matched EMA.  Split comes from model_kwargs.head_types_csv
# with model_kwargs.diag_threshold; change it in the config.
# One memory frame per model_kwargs.ema_alphas entry (2 if unset); the recent window
# shrinks to match.  Default config is the 4-slot one: [Sink 3][Mem 4][Recent 2][New 3];
# pass configs/selfforcing/role_60s.yaml for the 2-slot [Sink 3][Mem 2][Recent 4] layout.
# Usage: [GPU=n] bash scripts/run_selfforcing_role_1gpu.sh [config] [start_idx] [end_idx]

CONFIG=${1:-configs/selfforcing/role_60s_mem4.yaml}
START=${2:-4}
END=${3:-5}
GPU=${GPU:-0}

echo "Config: $CONFIG"
echo "Prompts: $START to $END"

CUDA_VISIBLE_DEVICES=${GPU} python inference.py \
    --config_path "$CONFIG" \
    --start_idx "$START" \
    --end_idx "$END"
