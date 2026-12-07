"""Stage 2: CAD-centric Instruction Tuning -> CAD-Llama-INS (Sec 3.4 & 4.1).

Paper setup:
- Base checkpoint: Stage 1 pretrained CAD-Llama
- Method: LoRA (r=256, lora_alpha=128)
- Context window: 4096
- Optimizer: AdamW, lr=2e-5, linear warmup
- Loss: computed ONLY on output tokens Y_i given instruction X_i (Eq. 5).
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List

import yaml


PROMPT_TEMPLATE = "### Instruction:\n{instruction}\n\n### Response:\n"


def load_config(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main() -> None:
    parser = argparse.ArgumentParser(description="CAD-Llama Stage 2: Instruction Tuning (LoRA)")
    parser.add_argument("--config", type=str, default="configs/instruct_lora.yaml")
    parser.add_argument("--train_file", type=str, default=None)
    parser.add_argument("--model_name_or_path", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--use_qlora", action="store_true")
    parser.add_argument("--resume_from_checkpoint", type=str, default=None)
    parser.add_argument("--deepspeed", type=str, default=None)
    parser.add_argument("--local_rank", type=int, default=-1)
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.train_file:
        cfg["train_file"] = args.train_file
    if args.model_name_or_path:
        cfg["model_name_or_path"] = args.model_name_or_path
    if args.output_dir:
        cfg["output_dir"] = args.output_dir
    if args.use_qlora:
        cfg["use_qlora"] = True

    import json

    import torch
    from datasets import load_dataset
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        DataCollatorForSeq2Seq,
        Trainer,
        TrainingArguments,
    )

    model_name = cfg["model_name_or_path"]
    adapter_cfg_path = Path(model_name) / "adapter_config.json"
    stage1_adapter_path: str | None = None
    if adapter_cfg_path.exists():
        # Stage 1 was trained with QLoRA/LoRA and saved as a PEFT adapter
        with open(adapter_cfg_path, "r", encoding="utf-8") as f:
            base_model_name = json.load(f)["base_model_name_or_path"]
        stage1_adapter_path = model_name
        print(f"[Info] Detected PEFT adapter at {model_name}; loading base model {base_model_name}.")
    else:
        base_model_name = model_name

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

    model = AutoModelForCausalLM.from_pretrained(base_model_name, **model_kwargs)
    if cfg.get("gradient_checkpointing", True):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.config.use_cache = False

    if cfg.get("use_qlora", False):
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=bool(cfg.get("gradient_checkpointing", True))
        )

    if stage1_adapter_path is not None:
        model = PeftModel.from_pretrained(model, stage1_adapter_path, is_trainable=True)
    else:
        lora_cfg = LoraConfig(
            r=int(cfg.get("lora_r", 256)),
            lora_alpha=int(cfg.get("lora_alpha", 128)),
            lora_dropout=float(cfg.get("lora_dropout", 0.05)),
            target_modules=list(
                cfg.get(
                    "lora_target_modules",
                    ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                )
            ),
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    raw_ds = load_dataset("json", data_files=cfg["train_file"], split="train")
    max_len = int(cfg.get("max_seq_length", 4096))
    eos_id = tokenizer.eos_token_id

    def preprocess_fn(example: Dict[str, Any]) -> Dict[str, List[int]]:
        prompt = PROMPT_TEMPLATE.format(instruction=example["instruction"])
        target = example["output"]
        prompt_ids = tokenizer(prompt, add_special_tokens=True)["input_ids"]
        target_ids = tokenizer(target, add_special_tokens=False)["input_ids"] + [eos_id]

        input_ids = (prompt_ids + target_ids)[:max_len]
        # Mask prompt tokens with -100 so loss is only computed on Y_i | X_i (Eq. 5)
        labels = ([-100] * len(prompt_ids) + target_ids)[:max_len]
        return {
            "input_ids": input_ids,
            "attention_mask": [1] * len(input_ids),
            "labels": labels,
        }

    tokenized_ds = raw_ds.map(
        preprocess_fn,
        remove_columns=raw_ds.column_names,
        desc="Tokenizing 48K multitask instruction dataset",
    )

    import inspect

    default_optim = "adamw_bnb_8bit" if cfg.get("use_qlora", False) else "adamw_torch"
    ta_params = inspect.signature(TrainingArguments.__init__).parameters
    warmup_val = float(cfg.get("warmup_ratio", 0.03))
    warmup_kw = {"warmup_ratio": warmup_val} if "warmup_ratio" in ta_params else {"warmup_steps": warmup_val}
    training_args = TrainingArguments(
        output_dir=cfg["output_dir"],
        num_train_epochs=float(cfg.get("num_train_epochs", 3)),
        per_device_train_batch_size=int(cfg.get("per_device_train_batch_size", 1)),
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

    collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, padding=True, label_pad_token_id=-100)
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_ds,
        data_collator=collator,
    )
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)

    out_path = Path(cfg["output_dir"])
    out_path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_path))
    tokenizer.save_pretrained(str(out_path))
    print(f"[Done] Saved CAD-Llama-INS LoRA checkpoint to {out_path}")


if __name__ == "__main__":
    main()
