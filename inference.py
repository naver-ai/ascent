# --------------------------------------------------------
# ASCENT
# Copyright (c) 2026-present NAVER Corp.
# Apache-2.0
# --------------------------------------------------------

import argparse
import json
import os

from datasets import load_from_disk
from vllm import LLM, SamplingParams

from datamodule.datamodule import inference_formatting_func
from utils.utils import load_config


def save_outputs(outputs, output_path: str):
    with open(output_path, "w", encoding="utf-8") as f:
        for output in outputs:
            result = {"prompt": output.prompt, "text": output.outputs[0].text}
            f.write(json.dumps(result, ensure_ascii=False) + "\n")


def load_and_format_dataset(dataset_path: str, split: str = "test"):
    ds = load_from_disk(dataset_path)[split]
    return ds.map(inference_formatting_func)

# =========================================================
# Paper Section: Experimental Settings - Inference Settings
# =========================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="inference")
    args, _ = parser.parse_known_args()

    # Load configuration as described in the "Experimental Settings – Inference Settings" section of the paper. 
    cfg = load_config(f"config/{args.config}.yaml")
    os.makedirs(cfg.output.output_dir, exist_ok=True)

    llm = LLM(
        model=os.path.join(cfg.model.default_path, cfg.model.model_name),
        gpu_memory_utilization=cfg.inference.gpu_memory_utilization,
        tensor_parallel_size=cfg.num_processes,
    )
    sampling_params = SamplingParams(**cfg.sampling_params)

    ds = load_and_format_dataset("data/ascent")
    ds_reason = load_and_format_dataset("data/ascent_w_reason")

    outputs = llm.generate(ds["formatted"], sampling_params)
    outputs_reason = llm.generate(ds_reason["formatted"], sampling_params)

    output_base = os.path.join(cfg.output.output_dir, cfg.output.saved_name)
    save_outputs(outputs, f"{output_base}.json")
    save_outputs(outputs_reason, f"{output_base}_reason.json")


if __name__ == "__main__":
    main()
