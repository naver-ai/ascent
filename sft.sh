#!/bin/bash
# --------------------------------------------------------
# ASCENT
# Copyright (c) 2026-present NAVER Corp.
# Apache-2.0
# --------------------------------------------------------

TRAIN_CONFIGS=("sft")
EVAL_CONFIGS=("inference")

for (( i=0; i<${#TRAIN_CONFIGS[@]}; i++ )); do
    train_config="${TRAIN_CONFIGS[$i]}"
    eval_config="${EVAL_CONFIGS[$i]}"

    echo "===== Training: $train_config ====="
    python3 sft.py --config "$train_config"

    echo "===== Evaluation: $eval_config ====="
    python3 inference.py --config "$eval_config"
done