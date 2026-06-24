# --------------------------------------------------------
# ASCENT
# Copyright (c) 2026-present NAVER Corp.
# Apache-2.0
# --------------------------------------------------------

import os

from datasets import load_from_disk


def ascent_w_reason_formatting_func(example):
    return f"<|im_start|>user\n{example['Text']}<|im_end|>\n<|im_start|>assistant\nReason: {example['gt_rationale']}\n\\boxed{{{example['gt_diagnosis']}}}<|im_end|>"


def ascent_formatting_func(example):
    return f"<|im_start|>user\n{example['Text']}<|im_end|>\n<|im_start|>assistant\n\\boxed{{{example['gt_diagnosis']}}}<|im_end|>"


def inference_formatting_func(example):
    return {
        "formatted": f"<|im_start|>user\n{example['Text']}<|im_end|>\n<|im_start|>assistant\n"
    }


def huatuo_no_think_formatting_func(example):
    return f"<|im_start|>user\n{example['Text']}<|im_end|>\n<|im_start|>assistant\n{example['response_huatuo']}\n{example['Completion']}<|im_end|>"


def _load_dataset(cfg: dict):
    data_path = os.path.join(cfg.data.default_path, cfg.data.data_path)
    dataset = load_from_disk(data_path)

    train_dataset = dataset.get("train", None)

    return train_dataset


def prepare_dataset_for_sft(cfg: dict):
    return _load_dataset(cfg)
