"""Unified Inference Interface for CAD-Llama & CAD-Llama-INS (Sec 3.3, 4.2–4.4).

Supports:
- Unconditional generation (Sec 4.2): prompt `# Description of the CAD model:`
- Text-to-CAD, Caption, Completion, Addition, Deletion
- Two-step SPCC editing (`addition*` / `deletion*`):
  C(D_j) --(Caption via CAD-Llama-INS)--> D_tilde_j --(Edit)--> D_tilde_edited
"""

from __future__ import annotations

import argparse
from typing import Optional

from cad_llama.data.multitask_builder import TASK_PROMPTS
from cad_llama.training.train_instruct import PROMPT_TEMPLATE


class CADLlamaEngine:
    def __init__(
        self,
        base_model_path: str,
        lora_path: Optional[str] = None,
        load_in_4bit: bool = False,
    ):
        import json
        from pathlib import Path

        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        resolved_base = base_model_path
        resolved_lora = lora_path
        adapter_cfg = Path(base_model_path) / "adapter_config.json"
        if adapter_cfg.exists():
            with open(adapter_cfg, "r", encoding="utf-8") as f:
                resolved_base = json.load(f)["base_model_name_or_path"]
            if not resolved_lora:
                resolved_lora = base_model_path

        self.tokenizer = AutoTokenizer.from_pretrained(resolved_lora or base_model_path, use_fast=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        kwargs = {"torch_dtype": torch.bfloat16, "device_map": "auto"}
        try:
            import triton  # noqa: F401
        except ImportError:
            kwargs["use_kernels"] = False
        if load_in_4bit:
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            )

        model = AutoModelForCausalLM.from_pretrained(resolved_base, **kwargs)
        if resolved_lora:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, resolved_lora)
        self.model = model.eval()

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 1024,
        temperature: float = 0.7,
        top_p: float = 0.9,
        do_sample: bool = True,
    ) -> str:
        import torch

        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature if do_sample else 1.0,
                top_p=top_p if do_sample else 1.0,
                do_sample=do_sample,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
        gen_ids = output_ids[0, inputs["input_ids"].shape[1] :]
        text = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
        # Stop cleanly at `# End of code` if present
        if "# End of code" in text:
            text = text.split("# End of code", 1)[0] + "# End of code"
        return text.strip()

    def unconditional(self, temperature: float = 0.9, top_p: float = 0.95) -> str:
        prefix = "# Description of the CAD model:"
        return prefix + " " + self.generate(prefix, temperature=temperature, top_p=top_p, do_sample=True)

    def run_task(
        self,
        task: str,
        input_text: str,
        edit_instruction: Optional[str] = None,
        do_sample: bool = False,
    ) -> str:
        if task in ("addition*", "deletion*"):
            # Paper Sec 3.3 test-time two-step pipeline:
            # First caption raw CAD code C(D_j) -> SPCC D_tilde_j, then apply SPCC edit.
            if "# Description of the CAD model:" not in input_text:
                input_text = self.run_task("caption", input_text, do_sample=False)

        if task in ("addition", "addition*", "deletion", "deletion*"):
            instr = TASK_PROMPTS[task].format(instruction=edit_instruction or "", input=input_text)
        else:
            instr = TASK_PROMPTS[task].format(input=input_text)

        prompt = PROMPT_TEMPLATE.format(instruction=instr)
        return self.generate(prompt, do_sample=do_sample)


def main() -> None:
    parser = argparse.ArgumentParser(description="CAD-Llama / CAD-Llama-INS Inference CLI")
    parser.add_argument("--base_model", type=str, required=True)
    parser.add_argument("--lora_path", type=str, default=None)
    parser.add_argument("--load_in_4bit", action="store_true")
    parser.add_argument(
        "--task",
        type=str,
        default="text-to-CAD",
        choices=["unconditional", "text-to-CAD", "caption", "completion", "addition", "addition*", "deletion", "deletion*"],
    )
    parser.add_argument("--input", type=str, default="")
    parser.add_argument("--edit_instruction", type=str, default=None)
    parser.add_argument("--render_out", type=str, default=None, help="Directory to save 3D preview PNG")
    parser.add_argument("--open", action="store_true", help="Open rendered 3D preview image after generation")
    args = parser.parse_args()

    engine = CADLlamaEngine(args.base_model, args.lora_path, load_in_4bit=args.load_in_4bit)
    if args.task == "unconditional":
        result = engine.unconditional()
    else:
        result = engine.run_task(args.task, args.input, edit_instruction=args.edit_instruction)
    print(result)

    if args.render_out:
        import os
        from pathlib import Path

        from cad_llama.annotation.renderer import OutlinesImagesExtractor
        from cad_llama.spcc.formatter import group_components
        from cad_llama.spcc.parser import parse_cad_code

        seq, ok, errs = parse_cad_code(result)
        if not ok or not seq.pairs:
            print(f"[Warn] Cannot render: CAD code parse failed (ok={ok}, errors={errs})")
        else:
            out_dir = Path(args.render_out)
            out_dir.mkdir(parents=True, exist_ok=True)
            comps = group_components(seq)
            full_img, _ = OutlinesImagesExtractor().render_outlines(comps, out_dir, prefix="generated")
            (out_dir / "generated_spcc.txt").write_text(result, encoding="utf-8")
            print(f"[Done] Rendered 3D preview -> {full_img}")
            if args.open and hasattr(os, "startfile"):
                os.startfile(str(full_img))


if __name__ == "__main__":
    main()
