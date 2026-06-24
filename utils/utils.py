# --------------------------------------------------------
# ASCENT
# Copyright (c) 2026-present NAVER Corp.
# Apache-2.0
# --------------------------------------------------------

import logging
import re
from datetime import datetime, timedelta

import wandb
from omegaconf import OmegaConf


def setup_logging(level: str = "INFO"):
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def load_config(config_path: str) -> OmegaConf:
    return OmegaConf.load(config_path)


def initialize_wandb(cfg, time_now: str) -> None:
    wandb.init(
        project=cfg.wandb.wandb_project,
        name=f"{cfg.model.saved_name}_{time_now}",
        config=OmegaConf.to_container(cfg, resolve=True),
    )


def get_current_time() -> str:
    time_ = datetime.now() + timedelta(hours=9)
    return time_.strftime("%m%d%H%M")


def extract_boxed_numbers(text):
    m = re.search(r"\\boxed{([0-9,\s]+)}", text)
    if m:
        nums = [int(x.strip()) for x in m.group(1).split(",")]
        return nums
    return []


def micro_metrics(df, col):
    tp = fp = fn = 0
    for _, row in df.iterrows():
        ans = row[col]
        answer_len = row["answer_len"]
        t = ans.count(1)
        f = len([a for a in ans if a in [2, 3, 4]])
        tp += t
        fp += f
        fn += max(answer_len - t, 0)

    # Calculate micro-averaged precision and recall
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0

    # Calculate F1 score from micro P and R
    f1 = (
        2 * (precision * recall) / (precision + recall)
        if (precision + recall) > 0
        else 0
    )

    return precision, recall, f1
