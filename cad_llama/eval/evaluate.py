"""CLI runner to evaluate predictions JSONL files against ground truth."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

from cad_llama.eval.metrics import (
    compute_acc_cmd_param,
    compute_bleu_rouge,
    compute_exact_match,
    evaluate_text_to_cad,
)
from cad_llama.spcc.parser import parse_cad_code, parse_spcc


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate CAD-Llama predictions")
    parser.add_argument("--task", type=str, required=True, choices=["text-to-CAD", "caption", "completion", "addition", "deletion"])
    parser.add_argument("--pred_file", type=str, required=True, help="JSONL with fields: prediction, ground_truth")
    parser.add_argument("--num_points", type=int, default=2000)
    args = parser.parse_args()

    records: List[Dict[str, str]] = []
    with open(args.pred_file, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))

    preds = [r["prediction"] for r in records]
    gts = [r["ground_truth"] for r in records]

    if args.task == "text-to-CAD":
        gt_seqs = [parse_cad_code(g)[0] for g in gts]
        res = evaluate_text_to_cad(preds, gt_seqs, num_points=args.num_points)
    elif args.task == "caption":
        pred_descs = [parse_spcc(p).global_description or p for p in preds]
        gt_descs = [parse_spcc(g).global_description or g for g in gts]
        res = compute_bleu_rouge(pred_descs, gt_descs)
    elif args.task in ("completion", "addition"):
        cmds, params = [], []
        for p, g in zip(preds, gts):
            ps, ok_p, _ = parse_cad_code(p)
            gs, ok_g, _ = parse_cad_code(g)
            if ok_p and ok_g:
                c, pr = compute_acc_cmd_param(ps, gs)
                cmds.append(c)
                params.append(pr)
            else:
                cmds.append(0.0)
                params.append(0.0)
        res = {
            "ACC_cmd": 100.0 * sum(cmds) / max(1, len(cmds)),
            "ACC_param": 100.0 * sum(params) / max(1, len(params)),
        }
    else:  # deletion
        ems = []
        for p, g in zip(preds, gts):
            ps, ok_p, _ = parse_cad_code(p)
            gs, ok_g, _ = parse_cad_code(g)
            ems.append(compute_exact_match(ps, gs) if (ok_p and ok_g) else 0.0)
        res = {"EM": 100.0 * sum(ems) / max(1, len(ems))}

    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
