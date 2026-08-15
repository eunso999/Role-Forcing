#!/bin/bash
# Run MemRoPE inference with Self-Forcing base model (1 GPU, 40GB+ VRAM)
# Usage: [GPU=n] bash scripts/run_selfforcing_memrope_1gpu.sh [config] [start_idx] [end_idx]

CONFIG=${1:-configs/selfforcing/memrope_60s_mem4.yaml}
START=${2:-4}
END=${3:-5}
GPU=${GPU:-1}

echo "Config: $CONFIG"
echo "Prompts: $START to $END"

CUDA_VISIBLE_DEVICES=${GPU} python inference.py \
    --config_path "$CONFIG" \
    --start_idx "$START" \
    --end_idx "$END"
