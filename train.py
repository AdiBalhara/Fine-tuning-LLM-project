"""
train.py — QLoRA fine-tuning with SFTTrainer (TRL)
====================================================

Usage:
    python src/finetune/train.py \
        --model meta-llama/Meta-Llama-3-8B-Instruct \
        --data data/processed/train.jsonl \
        --output models/llama3-support-copilot \
        --epochs 3
"""

from __future__ import annotations

import os
import json
import typer
from pathlib import Path
from typing import Optional

import torch
from datasets import Dataset, load_dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
)
from trl import SFTTrainer, DataCollatorForCompletionOnlyLM

from src.finetune.config import ModelConfig, TrainConfig
from src.finetune.dataset import load_training_data

app = typer.Typer()


def setup_model_and_tokenizer(cfg: ModelConfig):
    """Load 4-bit quantised base model + tokenizer."""
    print(f"🔧  Loading base model: {cfg.base_model}")

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=cfg.load_in_4bit,
        bnb_4bit_quant_type=cfg.bnb_4bit_quant_type,
        bnb_4bit_compute_dtype=getattr(torch, cfg.bnb_4bit_compute_dtype),
        bnb_4bit_use_double_quant=cfg.use_double_quant,
    )

    model = AutoModelForCausalLM.from_pretrained(
        cfg.base_model,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
        attn_implementation="flash_attention_2",   # faster if available
    )
    model = prepare_model_for_kbit_training(model)

    tokenizer = AutoTokenizer.from_pretrained(cfg.base_model, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    return model, tokenizer


def apply_lora(model, cfg: ModelConfig):
    """Attach LoRA adapters to attention layers."""
    print(f"🔗  Applying LoRA (r={cfg.lora_r}, alpha={cfg.lora_alpha})")

    lora_config = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        target_modules=cfg.target_modules,
        lora_dropout=cfg.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
    )
    return get_peft_model(model, lora_config)


@app.command()
def train(
    model:   str = typer.Option("meta-llama/Meta-Llama-3-8B-Instruct", "--model"),
    data:    str = typer.Option("data/processed/train.jsonl",           "--data"),
    output:  str = typer.Option("models/llama3-support-copilot",        "--output"),
    epochs:  int = typer.Option(3,                                      "--epochs"),
    val:     Optional[str] = typer.Option(None,                         "--val"),
):
    """Fine-tune Llama 3 with QLoRA on developer support Q&A data."""
    model_cfg = ModelConfig(base_model=model)
    train_cfg = TrainConfig(
        train_file=data,
        output_dir=output,
        num_train_epochs=epochs,
        val_file=val or "data/processed/val.jsonl",
    )

    # ── Load data ─────────────────────────────────────────────────────────────
    print(f"📂  Loading training data from {data}")
    train_dataset = load_training_data(train_cfg.train_file)
    eval_dataset  = load_training_data(train_cfg.val_file) if Path(train_cfg.val_file).exists() else None
    print(f"    Train: {len(train_dataset)} examples")
    if eval_dataset:
        print(f"    Val:   {len(eval_dataset)} examples")

    # ── Load model ────────────────────────────────────────────────────────────
    base_model, tokenizer = setup_model_and_tokenizer(model_cfg)
    model_peft = apply_lora(base_model, model_cfg)
    model_peft.print_trainable_parameters()

    # ── Training args ─────────────────────────────────────────────────────────
    training_args = TrainingArguments(
        output_dir=train_cfg.output_dir,
        num_train_epochs=train_cfg.num_train_epochs,
        per_device_train_batch_size=train_cfg.per_device_train_batch_size,
        gradient_accumulation_steps=train_cfg.gradient_accumulation_steps,
        learning_rate=train_cfg.learning_rate,
        warmup_ratio=train_cfg.warmup_ratio,
        lr_scheduler_type=train_cfg.lr_scheduler_type,
        weight_decay=train_cfg.weight_decay,
        bf16=train_cfg.bf16,
        logging_steps=train_cfg.logging_steps,
        eval_steps=train_cfg.eval_steps if eval_dataset else None,
        evaluation_strategy="steps" if eval_dataset else "no",
        save_steps=train_cfg.save_steps,
        save_total_limit=train_cfg.save_total_limit,
        load_best_model_at_end=bool(eval_dataset),
        report_to="tensorboard",
        seed=train_cfg.seed,
    )

    # ── Trainer ───────────────────────────────────────────────────────────────
    trainer = SFTTrainer(
        model=model_peft,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
        dataset_text_field="text",
        max_seq_length=train_cfg.max_seq_len,
        packing=True,      # pack short examples together for efficiency
    )

    print("🏋️  Starting training...")
    trainer.train()

    # ── Save adapter ──────────────────────────────────────────────────────────
    Path(output).mkdir(parents=True, exist_ok=True)
    trainer.save_model(output)
    tokenizer.save_pretrained(output)
    print(f"✅  Adapter saved to {output}")


if __name__ == "__main__":
    app()
