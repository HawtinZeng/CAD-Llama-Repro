"""End-to-end data preparation script for CAD-Llama.

Runs:
1. Load DeepCAD `.h5` directory (or generate synthetic demo CAD models if `--demo`).
2. Deduplicate & filter trivial models (Sec 4.1).
3. Two-stage Hierarchical VLM Annotation (GPT-4o / Gemini OpenAI-compat / Mock).
4. Build SPCC Corpus D_SPCC = {D_tilde, D_dot}.
5. Build ICP Pretraining Contexts (`icp_pretrain_contexts.jsonl`).
6. Build Multitask Instructional Dataset (`multitask_instruct.jsonl`).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import sys
import threading
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from tqdm import tqdm

# Ensure project root is on sys.path when invoked as a script
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cad_llama.annotation.annotator import HierarchicalAnnotator, VLMConfig
from cad_llama.data.dedup import deduplicate_sequences, load_deepcad_h5_dir
from cad_llama.data.icp_packer import build_icp_contexts, extract_clip_embeddings
from cad_llama.data.multitask_builder import build_multitask_dataset
from cad_llama.spcc.cad_types import (
    ArcCmd,
    CADSequence,
    CircleCmd,
    ExtrudeOp,
    LineCmd,
    Loop,
    Sketch,
    SketchExtrudePair,
)
from cad_llama.spcc.spcc_builder import CADAnnotations, build_spcc_corpus


def make_demo_sequences() -> List[CADSequence]:
    """Generate diverse synthetic CAD models matching Figure 8 & 9 patterns for quick verification."""
    # Model 1: Cylinder base + cylindrical ring + 2 rectangular cutouts (Figure 8 top)
    p1 = SketchExtrudePair(
        sketch=Sketch([Loop([CircleCmd(center=(48, 0), radius=48)])]),
        extrude=ExtrudeOp((0, 0, 0), (-96, 0, 0), 2.0, (59, 0), "New", "One-sided"),
    )
    p2 = SketchExtrudePair(
        sketch=Sketch(
            [
                Loop([CircleCmd(center=(48, 0), radius=48)]),
                Loop([CircleCmd(center=(48, 0), radius=34)]),
            ]
        ),
        extrude=ExtrudeOp((0, 0, 0), (-32, 0, 61), 0.68, (35, 0), "Joining", "One-sided"),
    )
    p3 = SketchExtrudePair(
        sketch=Sketch(
            [
                Loop(
                    [
                        LineCmd((55, -42)),
                        LineCmd((55, -37)),
                        LineCmd((40, -37)),
                        LineCmd((40, -42)),
                    ]
                ),
                Loop(
                    [
                        LineCmd((55, 37)),
                        LineCmd((55, 42)),
                        LineCmd((40, 42)),
                        LineCmd((40, 37)),
                    ]
                ),
            ]
        ),
        extrude=ExtrudeOp((0, 0, 0), (-96, 0, 0), 2.0, (60, 0), "Cutting", "One-sided"),
    )
    seq1 = CADSequence(pairs=[p1, p2, p3], model_id="demo_0001")

    # Model 2: Central cylinder + 6 identical circular pillars (Figure 9 bottom, tests >3 grouping!)
    base = SketchExtrudePair(
        sketch=Sketch([Loop([CircleCmd(center=(48, 0), radius=48)])]),
        extrude=ExtrudeOp((0, 0, 0), (-60, 0, 0), 1.25, (72, 0), "New", "One-sided"),
    )
    pillars = []
    pillar_origins = [(-10, 60, 0), (-61, 30, 0), (-61, -30, 0), (-10, -60, 0), (42, -30, 0), (42, 30, 0)]
    for orig in pillar_origins:
        pillars.append(
            SketchExtrudePair(
                sketch=Sketch([Loop([CircleCmd(center=(48, 0), radius=48)])]),
                extrude=ExtrudeOp((0, 0, 0), orig, 0.2, (96, 0), "Joining", "One-sided"),
            )
        )
    seq2 = CADSequence(pairs=[base] + pillars, model_id="demo_0002")

    # Model 3: Plate with arcs + slot (Figure 9 top)
    plate = SketchExtrudePair(
        sketch=Sketch(
            [
                Loop(
                    [
                        LineCmd((95, 10)),
                        ArcCmd((94, 29), degrees=180, counterclockwise=False),
                        LineCmd((0, 39)),
                        ArcCmd((0, 0), degrees=168, counterclockwise=False),
                    ]
                ),
                Loop(
                    [
                        LineCmd((64, 14)),
                        ArcCmd((64, 24), degrees=180, counterclockwise=True),
                        LineCmd((25, 24)),
                        ArcCmd((25, 14), degrees=180, counterclockwise=True),
                    ]
                ),
            ]
        ),
        extrude=ExtrudeOp((0, 0, 0), (3, -17, 0), 0.89, (7, 0), "New", "One-sided"),
    )
    seq3 = CADSequence(pairs=[plate], model_id="demo_0003")

    return [seq1, seq2, seq3]


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare SPCC, ICP, and Multitask datasets")
    parser.add_argument("--deepcad_dir", type=str, default=None, help="Path to DeepCAD .h5 directory")
    parser.add_argument("--demo", action="store_true", help="Use built-in synthetic demo CAD models")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of models to process")
    parser.add_argument("--output_dir", type=str, default="data")
    parser.add_argument("--mock_vlm", action="store_true", help="Use deterministic mock VLM (no API cost)")
    parser.add_argument("--vlm_model", type=str, default="gemini-3.5-flash-lite")
    parser.add_argument(
        "--vlm_base_url",
        type=str,
        default="https://generativelanguage.googleapis.com/v1beta/openai/",
        help="OpenAI-compatible base URL (defaults to Google Gemini OpenAI endpoint)",
    )
    parser.add_argument("--use_clip", action="store_true", help="Use real CLIP image embeddings for ICP")
    parser.add_argument("--max_seq_length", type=int, default=2048)
    parser.add_argument("--workers", type=int, default=6, help="Concurrent VLM annotation workers (1 for mock)")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    render_dir = out_dir / "renders"

    if args.demo or not args.deepcad_dir:
        raw_seqs = make_demo_sequences()
        print(f"[Info] Using {len(raw_seqs)} synthetic demo CAD sequences.")
    else:
        raw_seqs = load_deepcad_h5_dir(Path(args.deepcad_dir), limit=args.limit)
        print(f"[Info] Loaded {len(raw_seqs)} DeepCAD sequences from {args.deepcad_dir}.")

    seqs, dedup_stats = deduplicate_sequences(raw_seqs)
    print(f"[Info] Deduplication stats: {dedup_stats}")

    vlm_cfg = VLMConfig(
        model=args.vlm_model,
        base_url=args.vlm_base_url if not args.mock_vlm else None,
        mock=args.mock_vlm,
    )
    annotator = HierarchicalAnnotator(vlm_cfg, render_dir=render_dir)

    # Load existing annotation cache for resume support
    cache_path = out_dir / "annotations_cache.jsonl"
    cached: Dict[str, Tuple[CADAnnotations, Optional[Dict[str, object]]]] = {}
    if not args.mock_vlm and cache_path.exists():
        with open(cache_path, "r", encoding="utf-8") as cf:
            for line in cf:
                if not line.strip():
                    continue
                row = json.loads(line)
                ann_d = row["annotation"]
                cached[row["model_id"]] = (
                    CADAnnotations(
                        model_id=ann_d["model_id"],
                        component_descriptions=ann_d["component_descriptions"],
                        abstract_description=ann_d["abstract_description"],
                        detailed_description=ann_d["detailed_description"],
                        component_names=ann_d["component_names"],
                    ),
                    row.get("edit"),
                )
        if cached:
            print(f"[Info] Resuming from cache: loaded {len(cached)} already-annotated models.")

    cache_lock = threading.Lock()
    results_map: Dict[str, Tuple[CADSequence, CADAnnotations, Optional[Dict[str, object]]]] = {}
    pending_seqs: List[CADSequence] = []
    for seq in seqs:
        mid = seq.model_id or "unnamed"
        if mid in cached:
            ann, edit = cached[mid]
            results_map[mid] = (seq, ann, edit)
        else:
            pending_seqs.append(seq)

    def _process_one(seq: CADSequence) -> Tuple[str, CADSequence, CADAnnotations, Optional[Dict[str, object]]]:
        mid = seq.model_id or "unnamed"
        ann = annotator.annotate(seq, render_images=not args.mock_vlm)
        edit = annotator.generate_editing_instruction(seq, ann)
        if not args.mock_vlm:
            rec = {
                "model_id": mid,
                "annotation": {
                    "model_id": ann.model_id,
                    "component_descriptions": ann.component_descriptions,
                    "abstract_description": ann.abstract_description,
                    "detailed_description": ann.detailed_description,
                    "component_names": ann.component_names,
                },
                "edit": edit,
            }
            with cache_lock:
                with open(cache_path, "a", encoding="utf-8") as cf:
                    cf.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return mid, seq, ann, edit

    workers = 1 if args.mock_vlm else max(1, int(args.workers))
    failed = 0
    if pending_seqs:
        if workers == 1:
            for seq in tqdm(pending_seqs, desc="Annotating CAD models"):
                try:
                    mid, s, ann, edit = _process_one(seq)
                    results_map[mid] = (s, ann, edit)
                except Exception as e:
                    failed += 1
                    print(f"[Warn] Failed {seq.model_id}: {e}")
        else:
            with ThreadPoolExecutor(max_workers=workers) as ex:
                futs = {ex.submit(_process_one, s): s for s in pending_seqs}
                for fut in tqdm(as_completed(futs), total=len(futs), desc=f"Annotating ({workers} workers)"):
                    s0 = futs[fut]
                    try:
                        mid, s, ann, edit = fut.result()
                        results_map[mid] = (s, ann, edit)
                    except Exception as e:
                        failed += 1
                        print(f"[Warn] Failed {s0.model_id}: {e}")
    if failed:
        print(f"[Warn] Skipped {failed} models due to errors; succeeded {len(results_map)}/{len(seqs)}.")

    items: List[Tuple[CADSequence, CADAnnotations]] = []
    editing_records: Dict[str, Dict[str, object]] = {}
    for seq in seqs:
        mid = seq.model_id or "unnamed"
        if mid not in results_map:
            continue
        s, ann, edit = results_map[mid]
        items.append((s, ann))
        if edit is not None:
            editing_records[mid] = edit

    # 1. Save SPCC corpus
    spcc_records = build_spcc_corpus(items)
    spcc_path = out_dir / "spcc_corpus.jsonl"
    with open(spcc_path, "w", encoding="utf-8") as f:
        for rec in spcc_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"[Done] Wrote {len(spcc_records)} SPCC documents to {spcc_path}")

    # 2. Pack ICP pretraining contexts
    docs = [r["text"] for r in spcc_records]
    if args.use_clip:
        img_paths = [render_dir / r["model_id"] / f"{r['model_id']}_full.png" for r in spcc_records]
        embs = extract_clip_embeddings(img_paths)
    else:
        rng = np.random.default_rng(42)
        embs = rng.normal(size=(len(docs), 64)).astype(np.float32)

    icp_contexts = build_icp_contexts(
        documents=docs,
        embeddings=embs,
        token_len_fn=lambda s: max(1, len(s) // 4),
        max_seq_length=args.max_seq_length,
    )
    icp_path = out_dir / "icp_pretrain_contexts.jsonl"
    with open(icp_path, "w", encoding="utf-8") as f:
        for ctx in icp_contexts:
            f.write(json.dumps(ctx, ensure_ascii=False) + "\n")
    print(f"[Done] Wrote {len(icp_contexts)} ICP contexts to {icp_path}")

    # 3. Build Multitask Instructional Dataset
    instruct_ds = build_multitask_dataset(items, editing_records=editing_records)
    instruct_path = out_dir / "multitask_instruct.jsonl"
    with open(instruct_path, "w", encoding="utf-8") as f:
        for rec in instruct_ds:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"[Done] Wrote {len(instruct_ds)} multitask instruction entries to {instruct_path}")


if __name__ == "__main__":
    main()
