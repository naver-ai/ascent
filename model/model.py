# --------------------------------------------------------
# ASCENT
# Copyright (c) 2026-present NAVER Corp.
# Apache-2.0
# --------------------------------------------------------

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def model_init(cfg: dict):
    model_name = cfg.model.model_name
    bf16 = cfg.train.bf16

    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        device_map="auto",
        torch_dtype=torch.bfloat16 if bf16 else None,
        trust_remote_code=True,
    )

    return model, tokenizer
