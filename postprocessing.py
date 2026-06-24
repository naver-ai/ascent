# --------------------------------------------------------
# ASCENT
# Copyright (c) 2026-present NAVER Corp.
# Apache-2.0
# --------------------------------------------------------

import argparse
import asyncio
import json
from collections import Counter, defaultdict

import pandas as pd
from datasets import load_from_disk

from utils.utils import extract_boxed_numbers, load_config, micro_metrics


def setup(cfg):
    ds_path = "data/ascent_w_reason" if cfg.mode == "reason" else "data/ascent"
    ds = load_from_disk(ds_path)
    return ds


def collect_results_by_idx(path):
    results_by_idx = defaultdict(list)
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            sample = json.loads(line)
            idx = sample["idx"]
            boxed = extract_boxed_numbers(sample["text"])
            results_by_idx[idx].append(boxed)
    return results_by_idx


def get_majority_votes(results_by_idx):
    majority_votes = []
    for idx in sorted(results_by_idx):
        all_boxed = results_by_idx[idx]
        majority = []
        for i in range(len(all_boxed[0])):
            values_at_pos = [boxed[i] for boxed in all_boxed]
            vote = Counter(values_at_pos).most_common(1)[0][0]
            majority.append(vote)
        majority_votes.append(majority)
    return majority_votes


def build_dataframe(ds, majority_votes, model_name):
    records = [
        {
            "prompt": d["Text"],
            "answer": d["gt_diagnosis"],
            "answer_len": len(d["gt_diagnosis"].split(",")),
            "step": step,
        }
        for d, step in zip(ds["test"], ds["test"]["step"])
    ]
    df = pd.DataFrame(records)
    df["section"] = [
        case[-1].get("Section") if case and isinstance(case[-1], dict) else None
        for case in ds["test"]["diagnostic_context"]
    ]
    df[model_name] = majority_votes
    return df

# =================================================================================
# Paper Section: Evaluation Metrics and Appendix B
#
# evaluation.py and postprocessing.py are separated to facilitate manual correction
# of LLM-induced output errors during evaluation (e.g., {1} instead of \\boxed{1}).
# =================================================================================

async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="evaluation")
    args, _ = parser.parse_known_args()

    cfg = load_config(f"config/{args.config}.yaml")

    ds = setup(cfg)
    output_path = f"{cfg.output.output_dir}/{cfg.output.saved_name}"

    # To improve the consistency of the LLM-as-a-Judge approach,
    # inference is repeated 5 times using the same prompt.
    # NOTE:
    # (1) In cases of LLM-induced formatting errors (e.g., missing \\boxed{{}}), manual correction is needed.
    # (2) If the number of evaluation outputs ≠ the number of provided impressions,
    #     apply position-wise majority voting (e.g., 2 impressions → [2,4,2,4], [2,4], [2,4,4] → [2,4])
    #     and retain only the first k positions, discarding any surplus values for consistency.
    results_by_idx = collect_results_by_idx(f"{output_path}.jsonl")
    majority_votes = get_majority_votes(results_by_idx)

    df = build_dataframe(ds, majority_votes, cfg.model_name)
    df.to_csv(f"{output_path}.csv", index=False)

    # Micro precision, recall, and F1 scores are calculated for evaluation, 
    # as described in the Evaluation Metrics and Appendix B of the paper.
    micro_p, micro_r, micro_f1 = micro_metrics(df, cfg.model_name)
    print(f"--- {cfg.model_name} ---")
    print(
        f"  Micro -> Precision: {micro_p:.3f}, Recall: {micro_r:.3f}, F1-score: {micro_f1:.3f}"
    )


if __name__ == "__main__":
    asyncio.run(main())
