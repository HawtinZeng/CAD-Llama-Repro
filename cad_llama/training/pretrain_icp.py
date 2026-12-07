"""Stage 1: SPCC-Adaptive Pretraining (CAD-Llama Sec 3.4 & 4.1).

Paper setup:
- Backbone: LLaMA3-8B-HF (`meta-llama/Meta-Llama-3-8B`)
- Objective: standard autoregressive language modeling on ICP-packed SPCC contexts
- Context window: 2048
- Optimizer: AdamW, lr=2e-5, linear warmup
- Paper uses full fine-tuning with DeepSpeed + Flash-Attention 2 on 4xA100.
- For single-GPU Google Colab (L4/T4/A100-40G), pass `--use_qlora` to run 4-bit QLoRA
  and merge weights into a standalone checkpoint for Stage 2.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict

import yaml


def load_config(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main() -> None:
    parser = argparse.ArgumentParser(description="CAD-Llama Stage 1: SPCC-Adaptive Pretraining")
    parser.add_argument("--config", type=str, default="configs/pretrain_icp.yaml")
    parser.add_argument("--train_file", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--model_name_or_path", type=str, default=None)
    parser.add_argument("--use_qlora", action="store_true")
    parser.add_argument("--deepspeed", type=str, default=None)
    parser.add_argument("--local_rank", type=int, default=-1)
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.train_file:
        cfg["train_file"] = args.train_file
    if args.output_dir:
        cfg["output_dir"] = args.output_dir
    if args.model_name_or_path:
        cfg["model_name_or_path"] = args.model_name_or_path
    if args.use_qlora:
        cfg["use_qlora"] = True

    import torch
    from datasets import load_dataset
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        DataCollatorForLanguageModeling,
        Trainer,
        TrainingArguments,
    )

    model_name = cfg["model_name_or_path"]
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model_kwargs: Dict[str, Any] = {
        "torch_dtype": torch.bfloat16 if cfg.get("bf16", True) else torch.float16,
    }
    try:
        import triton  # noqa: F401
    except ImportError:
        model_kwargs["use_kernels"] = False
    if cfg.get("use_flash_attention_2", False):
        try:
            import flash_attn  # noqa: F401

            model_kwargs["attn_implementation"] = "flash_attention_2"
        except ImportError:
            print("[Warn] flash-attn not installed; falling back to sdpa.")
            model_kwargs["attn_implementation"] = "sdpa"

    if cfg.get("use_qlora", False):
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16 if cfg.get("bf16", True) else torch.float16,
        )
        model_kwargs["device_map"] = "auto"

    model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)
    if cfg.get("gradient_checkpointing", True):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.config.use_cache = False

    if cfg.get("use_qlora", False):
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=bool(cfg.get("gradient_checkpointing", True))
        )
        lora_cfg = LoraConfig(
            r=int(cfg.get("lora_r", 64)),
            lora_alpha=int(cfg.get("lora_alpha", 128)),
            lora_dropout=float(cfg.get("lora_dropout", 0.05)),
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_cfg)
        model.print_trainable_parameters()

    raw_ds = load_dataset("json", data_files=cfg["train_file"], split="train")
    max_len = int(cfg.get("max_seq_length", 2048))

    def tokenize_fn(batch: Dict[str, Any]) -> Dict[str, Any]:
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=max_len,
            padding=False,
        )

    tokenized_ds = raw_ds.map(
        tokenize_fn,
        batched=True,
        remove_columns=raw_ds.column_names,
        desc="Tokenizing ICP SPCC contexts",
    )

    import inspect

    default_optim = "adamw_bnb_8bit" if cfg.get("use_qlora", False) else "adamw_torch"
    ta_params = inspect.signature(TrainingArguments.__init__).parameters
    warmup_val = float(cfg.get("warmup_ratio", 0.03))
    warmup_kw = {"warmup_ratio": warmup_val} if "warmup_ratio" in ta_params else {"warmup_steps": warmup_val}
    training_args = TrainingArguments(
        output_dir=cfg["output_dir"],
        num_train_epochs=float(cfg.get("num_train_epochs", 1)),
        per_device_train_batch_size=int(cfg.get("per_device_train_batch_size", 2)),
        gradient_accumulation_steps=int(cfg.get("gradient_accumulation_steps", 16)),
        learning_rate=float(cfg.get("learning_rate", 2e-5)),
        lr_scheduler_type=str(cfg.get("lr_scheduler_type", "linear")),
        **warmup_kw,
        weight_decay=float(cfg.get("weight_decay", 0.01)),
        optim=str(cfg.get("optim", default_optim)),
        gradient_checkpointing=bool(cfg.get("gradient_checkpointing", True)),
        gradient_checkpointing_kwargs={"use_reentrant": False} if cfg.get("gradient_checkpointing", True) else None,
        bf16=bool(cfg.get("bf16", True)),
        fp16=not bool(cfg.get("bf16", True)),
        logging_steps=int(cfg.get("logging_steps", 10)),
        save_steps=int(cfg.get("save_steps", 500)),
        save_total_limit=2,
        deepspeed=args.deepspeed,
        seed=int(cfg.get("seed", 42)),
        report_to="none",
    )

    collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_ds,
        data_collator=collator,
    )
    trainer.train()

    out_path = Path(cfg["output_dir"])
    out_path.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(out_path))
    tokenizer.save_pretrained(str(out_path))
    print(f"[Done] Saved CAD-Llama Stage 1 checkpoint to {out_path}")


if __name__ == "__main__":
    main()
