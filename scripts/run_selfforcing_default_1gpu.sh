#!/bin/bash
# Run plain Self-Forcing inference (no memory tokens) with Self-Forcing base model (1 GPU)
# Cache: [Sink] + [Recent] + [New];  recent = local_attn_size - sink_size - num_frame_per_block
# Change the split by picking a config with a different sink_size.
# Usage: [GPU=n] bash scripts/run_selfforcing_default_1gpu.sh [config] [start_idx] [end_idx]

CONFIG=${1:-configs/selfforcing/default_60s.yaml}
START=${2:-3}
END=${3:-4}
GPU=${GPU:-0}

echo "Config: $CONFIG"
echo "Prompts: $START to $END"

CUDA_VISIBLE_DEVICES=${GPU} python inference.py \
    --config_path "$CONFIG" \
    --start_idx "$START" \
    --end_idx "$END"
