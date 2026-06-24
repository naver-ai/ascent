# --------------------------------------------------------
# ASCENT
# Copyright (c) 2026-present NAVER Corp.
# Apache-2.0
# --------------------------------------------------------

import argparse
import logging
import os
import warnings

from omegaconf import OmegaConf
from transformers import set_seed
from trl import (
    DataCollatorForCompletionOnlyLM,
    RichProgressCallback,
    SFTConfig,
    SFTTrainer,
)

import datamodule.datamodule as datamodule
from model.model import model_init
from utils.utils import get_current_time, initialize_wandb, load_config, setup_logging

warnings.filterwarnings(action="ignore")

# =============================================
# Paper Section: Experimental Settings - Models
# =============================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="sft")
    args, _ = parser.parse_known_args()

    # Loads configuration as described in the "Experimental Settings – Models" section of the paper.
    cfg = load_config(f"config/{args.config}.yaml")
    setup_logging("INFO")
    time_now = get_current_time()
    initialize_wandb(cfg, time_now)
    os.makedirs(cfg.output.output_dir, exist_ok=True)
    set_seed(cfg.train.seed)

    logging.info(OmegaConf.to_yaml(cfg, resolve=True))

    logging.info("*** Loading model ***")
    model, tokenizer = model_init(cfg)

    logging.info("*** Loading dataset ***")
    train_ds = datamodule.prepare_dataset_for_sft(cfg)
    formatting_func = getattr(datamodule, cfg.model.formatting_func)

    training_args = SFTConfig(
        # <Training Config>
        num_train_epochs=cfg.train.epochs,
        per_device_train_batch_size=cfg.train.batch_size,
        gradient_accumulation_steps=cfg.train.gradient_accumulation,
        optim=cfg.optimizer.optimizer_name,
        learning_rate=cfg.optimizer.learning_rate,
        lr_scheduler_type=cfg.optimizer.scheduler_name,
        warmup_ratio=cfg.train.warmup_ratio,
        weight_decay=cfg.optimizer.weight_decay,
        max_length=None,
        bf16=cfg.train.bf16,
        # <Save & Log>
        output_dir=cfg.output.output_dir,
        overwrite_output_dir=True,
        save_strategy="no",
        save_safetensors=False,
        logging_strategy=cfg.log.strategy,
        logging_steps=cfg.log.logging_step,
        report_to="wandb",
    )

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        args=training_args,
        train_dataset=train_ds,
        formatting_func=formatting_func,
        data_collator=DataCollatorForCompletionOnlyLM(
            tokenizer=tokenizer,
            response_template="<|im_start|>assistant\n",
        ),
        callbacks=[RichProgressCallback],
    )

    logging.info("*** SFT started with Trainer ***")
    trainer.train()
    trainer.save_model(cfg.output.output_dir)


if __name__ == "__main__":
    main()
