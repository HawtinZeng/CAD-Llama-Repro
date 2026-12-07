"""End-to-end verification tests for CAD-Llama reproduction (CPU, zero API cost)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from cad_llama.annotation.annotator import HierarchicalAnnotator, VLMConfig
from cad_llama.annotation.prompts import build_prompt1, build_prompt2, classify_complexity_level
from cad_llama.data.dedup import deduplicate_sequences
from cad_llama.data.icp_packer import build_icp_contexts
from cad_llama.data.multitask_builder import build_multitask_dataset
from cad_llama.eval.metrics import (
    compute_acc_cmd_param,
    compute_acc_t,
    compute_bleu_rouge,
    compute_cov_mmd,
    compute_exact_match,
    compute_jsd_point_clouds,
    compute_novel_score,
    evaluate_text_to_cad,
)
from cad_llama.spcc.cad_types import CADSequence
from cad_llama.spcc.formatter import format_cad_code, group_components
from cad_llama.spcc.parser import parse_cad_code, parse_spcc
from cad_llama.spcc.spcc_builder import build_spcc_corpus, build_spcc_document
from scripts.prepare_data import make_demo_sequences


class TestCADLlamaEndToEnd(unittest.TestCase):
    def setUp(self) -> None:
        self.demo_seqs = make_demo_sequences()

    def test_component_grouping_threshold(self) -> None:
        # demo_0002 has 1 base + 6 identical pillars (>3) -> should collapse to 2 components
        comps = group_components(self.demo_seqs[1], repeat_threshold=3)
        self.assertEqual(len(comps), 2)
        self.assertEqual(comps[0].count, 1)
        self.assertEqual(comps[1].count, 6)

    def test_cad_code_and_vec_roundtrip(self) -> None:
        for seq in self.demo_seqs:
            code = format_cad_code(seq)
            parsed_seq, is_valid, err = parse_cad_code(code, model_id=seq.model_id)
            self.assertTrue(is_valid, msg=f"Failed to parse {seq.model_id}: {err}")
            self.assertEqual(len(parsed_seq.pairs), len(seq.pairs))

            # Verify DeepCAD (N, 17) vector round-trip
            vec = parsed_seq.to_vec()
            rebuilt = CADSequence.from_vec(vec, model_id=seq.model_id)
            ac, ap = compute_acc_cmd_param(rebuilt, seq, param_tol=3)
            self.assertAlmostEqual(ac, 1.0, places=5)
            self.assertGreaterEqual(ap, 0.99)

    def test_hierarchical_annotation_and_spcc_corpus(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            annotator = HierarchicalAnnotator(VLMConfig(mock=True), render_dir=Path(tmp))
            items = []
            for seq in self.demo_seqs:
                ann = annotator.annotate(seq, render_images=False)
                items.append((seq, ann))
                spcc = build_spcc_document(seq, ann, include_detailed=True)
                parsed = parse_spcc(spcc, model_id=seq.model_id)
                self.assertTrue(parsed.is_valid, msg=f"SPCC parse failed: {parsed.error}")
                self.assertTrue(len(parsed.global_description) > 10)
                self.assertEqual(len(parsed.sequence.pairs), len(seq.pairs))

            # Multi-component models (demo_0001, demo_0002) produce 2 variants; single (demo_0003) produces 1
            corpus = build_spcc_corpus(items)
            self.assertEqual(len(corpus), 5)

    def test_prompts_and_complexity_levels(self) -> None:
        seq = self.demo_seqs[0]
        comps = group_components(seq)
        level = classify_complexity_level(seq)
        self.assertIn(level, [1, 2, 3, 4, 5])
        p1 = build_prompt1(comps[0], complexity_level=level)
        self.assertIn("extrusion length of 59 units", p1)
        p2 = build_prompt2(["desc 1", "desc 2", "desc 3"], complexity_level=level)
        self.assertIn("3 modules", p2)

    def test_dedup_icp_and_multitask_pipeline(self) -> None:
        # Duplicate one sequence and ensure deduplication removes it
        kept, stats = deduplicate_sequences(self.demo_seqs + [self.demo_seqs[0]])
        self.assertEqual(len(kept), 3)
        self.assertEqual(stats["dropped_dup"], 1)

        with tempfile.TemporaryDirectory() as tmp:
            annotator = HierarchicalAnnotator(VLMConfig(mock=True), render_dir=Path(tmp))
            items = []
            edits = {}
            for seq in kept:
                ann = annotator.annotate(seq, render_images=False)
                items.append((seq, ann))
                ed = annotator.generate_editing_instruction(seq, ann)
                if ed is not None:
                    edits[seq.model_id] = ed

            corpus = build_spcc_corpus(items)
            docs = [r["text"] for r in corpus]
            rng = np.random.default_rng(0)
            embs = rng.normal(size=(len(docs), 32)).astype(np.float32)
            contexts = build_icp_contexts(docs, embs, token_len_fn=lambda s: len(s) // 4, max_seq_length=600)
            self.assertGreaterEqual(len(contexts), 1)
            self.assertIn("<|end_of_text|>", contexts[0]["text"])

            mt_ds = build_multitask_dataset(items, editing_records=edits)
            tasks_present = {r["task"] for r in mt_ds}
            for expected in ("text-to-CAD", "caption", "completion", "addition", "addition*", "deletion", "deletion*"):
                self.assertIn(expected, tasks_present)

    def test_all_evaluation_metrics(self) -> None:
        # Perfect predictions should score 100% ACC_T, 0 MCD/MMD/JSD
        gt_seqs = self.demo_seqs
        pred_codes = [format_cad_code(s) for s in gt_seqs]
        res = evaluate_text_to_cad(pred_codes, gt_seqs, num_points=256)
        self.assertAlmostEqual(res["ACC_cmd"], 100.0, places=3)
        self.assertAlmostEqual(res["ACC_param"], 100.0, places=3)
        self.assertAlmostEqual(res["SR"], 100.0, places=3)
        self.assertAlmostEqual(res["ACC_T"], 100.0, places=3)
        self.assertAlmostEqual(res["MCD_x100"], 0.0, places=3)

        # EM, Novel, BLEU/ROUGE
        self.assertEqual(compute_exact_match(gt_seqs[0], gt_seqs[0]), 1.0)
        self.assertEqual(compute_novel_score([gt_seqs[0]], [gt_seqs[1]]), 1.0)
        self.assertEqual(compute_novel_score([gt_seqs[0]], [gt_seqs[0]]), 0.0)
        br = compute_bleu_rouge(["a cylindrical disk with hole"], ["a cylindrical disk with hole"])
        self.assertAlmostEqual(br["BLEU@1"], 100.0, places=2)
        self.assertAlmostEqual(br["Rouge"], 100.0, places=2)

        # Unconditional COV/MMD/JSD sanity
        rng = np.random.default_rng(1)
        pcs = [rng.uniform(-1, 1, size=(128, 3)).astype(np.float32) for _ in range(3)]
        cov, mmd = compute_cov_mmd(pcs, pcs)
        jsd = compute_jsd_point_clouds(pcs, pcs)
        self.assertAlmostEqual(cov, 1.0, places=5)
        self.assertAlmostEqual(mmd, 0.0, places=5)
        self.assertAlmostEqual(jsd, 0.0, places=5)


if __name__ == "__main__":
    unittest.main()
