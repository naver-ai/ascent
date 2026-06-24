# --------------------------------------------------------
# ASCENT
# Copyright (c) 2026-present NAVER Corp.
# Apache-2.0
# --------------------------------------------------------

import argparse
import asyncio
import json
import os
import re

from datasets import load_from_disk
from langchain_openai import ChatOpenAI

from utils.utils import load_config


def setup(cfg):
    ds_path = "data/ascent_w_reason" if cfg.mode == "reason" else "data/ascent"
    ds = load_from_disk(ds_path)
    outputs = load_outputs(cfg.model_output_path)
    if cfg.mode == "reason":
        outputs = get_impression(outputs)

    return ds, outputs


def load_outputs(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


# For reasoning-enhanced models and the rationale-impression-generation task (`Imp + Reason`),
# due to the length of the generated output, 
# only the content within \\boxed{} is extracted from the output.
def get_impression(outputs):
    pattern = r"boxed\{.*?\}"
    return [
        (
            "\\" + re.findall(pattern, x["text"])[-1]
            if re.findall(pattern, x["text"])
            else None
        )
        for x in outputs
    ]


def write_grouped_results(filename, grouped_results):
    with open(filename, "w", encoding="utf-8") as f:
        for idx, group in enumerate(grouped_results):
            for result in group:
                record = {"idx": idx, "text": result.content}
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

# =================================
# Paper Section: Evaluation Metrics
# =================================

async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="evaluation")
    args, _ = parser.parse_known_args()

    cfg = load_config(f"config/{args.config}.yaml")
    os.makedirs(cfg.output.output_dir, exist_ok=True)

    ds, outputs = setup(cfg)
    # Corresponds to the Paper Appendix A-3: Evaluation Prompt Template 
    prompt = cfg.prompt
    # Set LLM temperature to 0 for evaluation, as described in the "Evaluation Metrics" section of the paper. 
    llm = ChatOpenAI(api_key=cfg.api_key, model="gpt-4.1", temperature=0)

    # To ensure consistency in the LLM-as-a-Judge evaluation, each inference was performed 5 times.
    prompts = [
        prompt.format(
            inference_prompt=d["Text"],
            model_generaged_impression=output,
            ground_truth_diagnosis=d["gt_diagnosis"],
        )
        for _ in range(5)
        for output, d in zip(outputs, ds["test"])
    ]

    results = await llm.abatch(prompts, config={"max_concurrency": 50})

    num_samples = len(ds["test"])
    grouped_results = [results[i::num_samples] for i in range(num_samples)]

    output_json_path = f"{cfg.output.output_dir}/{cfg.output.saved_name}.jsonl"
    write_grouped_results(output_json_path, grouped_results)


if __name__ == "__main__":
    asyncio.run(main())
