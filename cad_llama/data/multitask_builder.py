"""Multitask Instructional Dataset Builder (CAD-Llama Sec 3.3, Table 2 & Sec 4.1).

Tasks implemented (matching Table 2):
1. `text-to-CAD`  : Input = (A_j, T_j) or A_j       -> Output = D_tilde_j (or D_dot_j)
2. `caption`      : Input = C(D_j)                  -> Output = D_tilde_j
3. `completion`   : Input = Partial(D_tilde_j)      -> Output = D_tilde_j (initial 30%–50%)
4. `addition`     : Input = C(D_{j\\P^k}) + instr   -> Output = C(D_j)
5. `addition*`    : Input = D_tilde_{j\\P^k} + inst -> Output = D_tilde_j
6. `deletion`     : Input = C(D_j) + instr          -> Output = C(D_{j\\P^k})
7. `deletion*`    : Input = D_tilde_j + instr       -> Output = D_tilde_{j\\P^k}

In the paper (Sec 4.1), 12K entries are sampled per core task group to form 48K entries total.
"""

from __future__ import annotations

import random
from typing import Dict, List, Optional, Sequence, Tuple

from cad_llama.spcc.cad_types import CADComponent, CADSequence
from cad_llama.spcc.formatter import format_cad_code, group_components
from cad_llama.spcc.spcc_builder import CADAnnotations, build_spcc_document

TASK_PROMPTS: Dict[str, str] = {
    "text-to-CAD": (
        "Given the following textual description of a 3D CAD model, generate its "
        "Structured Parametric CAD Code (SPCC).\n\nDescription:\n{input}"
    ),
    "caption": (
        "Given the following raw parametric CAD code, generate the corresponding "
        "Structured Parametric CAD Code (SPCC) with hierarchical descriptions.\n\nCAD Code:\n{input}"
    ),
    "completion": (
        "Given the following partial Structured Parametric CAD Code (SPCC), complete "
        "the missing parts to form a valid 3D CAD model.\n\nPartial SPCC:\n{input}"
    ),
    "addition": (
        "Given the following CAD code and an editing instruction, add the specified "
        "component to the CAD model and output the updated CAD code.\n\n"
        "Instruction: {instruction}\n\nCAD Code:\n{input}"
    ),
    "addition*": (
        "Given the following Structured Parametric CAD Code (SPCC) and an editing "
        "instruction, add the specified component to the CAD model and output the updated SPCC.\n\n"
        "Instruction: {instruction}\n\nSPCC:\n{input}"
    ),
    "deletion": (
        "Given the following CAD code and an editing instruction, remove the specified "
        "component from the CAD model and output the updated CAD code.\n\n"
        "Instruction: {instruction}\n\nCAD Code:\n{input}"
    ),
    "deletion*": (
        "Given the following Structured Parametric CAD Code (SPCC) and an editing "
        "instruction, remove the specified component from the CAD model and output the updated SPCC.\n\n"
        "Instruction: {instruction}\n\nSPCC:\n{input}"
    ),
}


def remove_component_from_model(
    seq: CADSequence,
    ann: CADAnnotations,
    remove_idx: int,
    repeat_threshold: int = 3,
) -> Tuple[CADSequence, CADAnnotations]:
    """Construct D_{j\\P^k} and its matching annotations after removing component k."""
    comps = group_components(seq, repeat_threshold=repeat_threshold)
    kept_comps: List[CADComponent] = [c for i, c in enumerate(comps) if i != remove_idx]
    kept_pairs = [p for c in kept_comps for p in c.pairs]
    new_seq = CADSequence(pairs=kept_pairs, model_id=f"{seq.model_id}_rm{remove_idx}")

    kept_descs = [d for i, d in enumerate(ann.component_descriptions) if i != remove_idx]
    kept_names = [n for i, n in enumerate(ann.component_names) if i != remove_idx]
    if len(kept_comps) == 1:
        new_abs = kept_descs[0] if kept_descs else ann.abstract_description
        new_det = ""
    else:
        new_abs = f"A CAD assembly composed of {', '.join(n.lower() for n in kept_names)}."
        new_det = ann.detailed_description

    new_ann = CADAnnotations(
        model_id=new_seq.model_id,
        component_descriptions=kept_descs,
        abstract_description=new_abs,
        detailed_description=new_det,
        component_names=kept_names,
    )
    return new_seq, new_ann


def make_partial_spcc(spcc_text: str, ratio_range: Tuple[float, float] = (0.3, 0.5), rng: Optional[random.Random] = None) -> str:
    """Take the initial 30%–50% lines of SPCC as input for the Completion task (Sec 3.3)."""
    lines = [ln for ln in spcc_text.splitlines() if ln.strip() and not ln.strip().startswith("# End of code")]
    if len(lines) <= 2:
        return "\n".join(lines[:1])
    picker = rng or random
    ratio = picker.uniform(ratio_range[0], ratio_range[1])
    cut = max(2, min(len(lines) - 1, int(round(len(lines) * ratio))))
    return "\n".join(lines[:cut])


def build_multitask_dataset(
    items: Sequence[Tuple[CADSequence, CADAnnotations]],
    editing_records: Optional[Dict[str, Dict[str, object]]] = None,
    max_per_task: Optional[int] = None,
    include_spcc_edit_variants: bool = True,
    repeat_threshold: int = 3,
    seed: int = 42,
) -> List[Dict[str, str]]:
    """Build the CAD-centric multitask instructional dataset (Table 2).

    Each record has fields: `{"task", "model_id", "instruction", "output"}`.
    """
    rng = random.Random(seed)
    editing_records = editing_records or {}

    buckets: Dict[str, List[Dict[str, str]]] = {
        "text-to-CAD": [],
        "caption": [],
        "completion": [],
        "addition": [],
        "addition*": [],
        "deletion": [],
        "deletion*": [],
    }

    for seq, ann in items:
        spcc_full = build_spcc_document(seq, ann, include_detailed=True, repeat_threshold=repeat_threshold)
        raw_code = format_cad_code(seq, include_end_comment=True)

        # 1. Text-to-CAD
        use_detailed = bool(ann.detailed_description.strip()) and rng.random() > 0.3
        text_prompt_body = (
            f"{ann.abstract_description.strip()} {ann.detailed_description.strip()}".strip()
            if use_detailed
            else ann.abstract_description.strip()
        )
        spcc_target = build_spcc_document(
            seq, ann, include_detailed=use_detailed, repeat_threshold=repeat_threshold
        )
        buckets["text-to-CAD"].append(
            {
                "task": "text-to-CAD",
                "model_id": seq.model_id,
                "instruction": TASK_PROMPTS["text-to-CAD"].format(input=text_prompt_body),
                "output": spcc_target,
            }
        )

        # 2. Caption
        buckets["caption"].append(
            {
                "task": "caption",
                "model_id": seq.model_id,
                "instruction": TASK_PROMPTS["caption"].format(input=raw_code),
                "output": spcc_full,
            }
        )

        # 3. Completion (30%–50% prefix)
        partial = make_partial_spcc(spcc_full, (0.3, 0.5), rng=rng)
        buckets["completion"].append(
            {
                "task": "completion",
                "model_id": seq.model_id,
                "instruction": TASK_PROMPTS["completion"].format(input=partial),
                "output": spcc_full,
            }
        )

        # 4 & 5. Addition / Deletion (and SPCC variants Addition* / Deletion*)
        edit_info = editing_records.get(seq.model_id)
        if edit_info is not None:
            k = int(edit_info["removable_index"])
            comps = group_components(seq, repeat_threshold=repeat_threshold)
            if len(comps) >= 2 and 0 <= k < len(comps):
                edited_seq, edited_ann = remove_component_from_model(
                    seq, ann, k, repeat_threshold=repeat_threshold
                )
                edited_code = format_cad_code(edited_seq, include_end_comment=True)
                edited_spcc = build_spcc_document(
                    edited_seq, edited_ann, include_detailed=True, repeat_threshold=repeat_threshold
                )
                del_instr = str(edit_info["deletion_instruction"])
                add_instr = str(edit_info["addition_instruction"])

                buckets["deletion"].append(
                    {
                        "task": "deletion",
                        "model_id": seq.model_id,
                        "instruction": TASK_PROMPTS["deletion"].format(
                            instruction=del_instr, input=raw_code
                        ),
                        "output": edited_code,
                    }
                )
                buckets["addition"].append(
                    {
                        "task": "addition",
                        "model_id": seq.model_id,
                        "instruction": TASK_PROMPTS["addition"].format(
                            instruction=add_instr, input=edited_code
                        ),
                        "output": raw_code,
                    }
                )
                if include_spcc_edit_variants:
                    buckets["deletion*"].append(
                        {
                            "task": "deletion*",
                            "model_id": seq.model_id,
                            "instruction": TASK_PROMPTS["deletion*"].format(
                                instruction=del_instr, input=spcc_full
                            ),
                            "output": edited_spcc,
                        }
                    )
                    buckets["addition*"].append(
                        {
                            "task": "addition*",
                            "model_id": seq.model_id,
                            "instruction": TASK_PROMPTS["addition*"].format(
                                instruction=add_instr, input=edited_spcc
                            ),
                            "output": spcc_full,
                        }
                    )

    dataset: List[Dict[str, str]] = []
    for task_name, records in buckets.items():
        if max_per_task is not None and len(records) > max_per_task:
            rng.shuffle(records)
            records = records[:max_per_task]
        dataset.extend(records)

    rng.shuffle(dataset)
    return dataset
