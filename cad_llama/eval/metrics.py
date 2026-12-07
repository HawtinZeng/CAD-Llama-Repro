"""All evaluation metrics reported in CAD-Llama (Sec 4.1, Tables 3–6).

1. Unconditional Generation (Table 3):
   - COV (Coverage, %)
   - MMD (Minimum Matching Distance, x10^2)
   - JSD (Jensen-Shannon Divergence on 28^3 voxel grids, x10^2)
   - S_R (Success Ratio, %)
   - Novel (%)
2. Text-to-CAD (Table 4 & Table 6):
   - ACC_cmd, ACC_param, S_R
   - ACC_T = 0.5 * ((ACC_cmd + ACC_param) / 2 + S_R)
   - MCD (Median Chamfer Distance, x10^2), MMD, JSD
3. Downstream Tasks (Table 5):
   - Caption: BLEU@1, BLEU@4, ROUGE-L
   - Completion & Addition / Addition*: ACC_cmd, ACC_param
   - Deletion / Deletion*: Exact Match (EM)
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy.spatial import cKDTree

from cad_llama.annotation.renderer import sample_point_cloud_from_sequence
from cad_llama.data.dedup import sequence_canonical_hash
from cad_llama.spcc.cad_types import (
    ARC_IDX,
    CIRCLE_IDX,
    EOS_IDX,
    EXT_IDX,
    LINE_IDX,
    CADSequence,
)
from cad_llama.spcc.parser import parse_cad_code


# Active parameter column indices (in the 17-col vector) per DeepCAD command
ACTIVE_PARAM_COLS = {
    LINE_IDX: [1, 2],
    ARC_IDX: [1, 2, 3, 4],
    CIRCLE_IDX: [1, 2, 5],
    EXT_IDX: [6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16],
}


def chamfer_distance(pc1: np.ndarray, pc2: np.ndarray) -> float:
    """Symmetric squared Chamfer Distance between two point clouds (N, 3) and (M, 3)."""
    tree1 = cKDTree(pc1)
    tree2 = cKDTree(pc2)
    d12, _ = tree2.query(pc1, k=1)
    d21, _ = tree1.query(pc2, k=1)
    return float(np.mean(d12 ** 2) + np.mean(d21 ** 2))


def compute_cov_mmd(
    gen_pcs: Sequence[np.ndarray],
    ref_pcs: Sequence[np.ndarray],
) -> Tuple[float, float]:
    """Compute Coverage (COV in [0, 1]) and Minimum Matching Distance (MMD) using Chamfer Distance."""
    if not gen_pcs or not ref_pcs:
        return 0.0, float("nan")
    n_gen = len(gen_pcs)
    n_ref = len(ref_pcs)
    dist_mat = np.zeros((n_gen, n_ref), dtype=np.float64)
    for i, gp in enumerate(gen_pcs):
        for j, rp in enumerate(ref_pcs):
            dist_mat[i, j] = chamfer_distance(gp, rp)

    # COV: fraction of ref shapes matched as nearest neighbor to at least one generated shape
    matched_refs = set(int(x) for x in np.argmin(dist_mat, axis=1))
    cov = len(matched_refs) / float(n_ref)

    # MMD: average distance from each ref shape to its closest generated shape
    mmd = float(np.mean(np.min(dist_mat, axis=0)))
    return cov, mmd


def _point_clouds_to_voxel_dist(pcs: Sequence[np.ndarray], grid_size: int = 28) -> np.ndarray:
    """Discretize normalized [-1, 1]^3 point clouds into a flattened 3D occupancy distribution."""
    counts = np.zeros((grid_size, grid_size, grid_size), dtype=np.float64)
    for pc in pcs:
        # Map [-1, 1] -> [0, grid_size - 1]
        coords = np.floor((np.clip(pc, -1.0, 0.99999) + 1.0) * 0.5 * grid_size).astype(np.int32)
        np.add.at(counts, (coords[:, 0], coords[:, 1], coords[:, 2]), 1.0)
    flat = counts.ravel()
    total = flat.sum()
    if total > 0:
        flat = flat / total
    return flat


def compute_jsd_point_clouds(
    gen_pcs: Sequence[np.ndarray],
    ref_pcs: Sequence[np.ndarray],
    grid_size: int = 28,
) -> float:
    """Jensen-Shannon Divergence between generated and reference 3D point cloud distributions."""
    if not gen_pcs or not ref_pcs:
        return float("nan")
    p = _point_clouds_to_voxel_dist(gen_pcs, grid_size=grid_size)
    q = _point_clouds_to_voxel_dist(ref_pcs, grid_size=grid_size)
    m = 0.5 * (p + q)
    eps = 1e-12
    kl_pm = float(np.sum(np.where(p > 0, p * np.log((p + eps) / (m + eps)), 0.0)))
    kl_qm = float(np.sum(np.where(q > 0, q * np.log((q + eps) / (m + eps)), 0.0)))
    return 0.5 * (kl_pm + kl_qm)


def compute_acc_cmd_param(
    pred_seq: CADSequence,
    gt_seq: CADSequence,
    param_tol: int = 3,
) -> Tuple[float, float]:
    """DeepCAD [58] command accuracy ACC_cmd and parameter accuracy ACC_param (tolerance η=3)."""
    pred_vec = pred_seq.to_vec()
    gt_vec = gt_seq.to_vec()
    # Strip trailing EOS
    pred_vec = pred_vec[pred_vec[:, 0] != EOS_IDX]
    gt_vec = gt_vec[gt_vec[:, 0] != EOS_IDX]

    n_gt = len(gt_vec)
    if n_gt == 0:
        return (1.0 if len(pred_vec) == 0 else 0.0), (1.0 if len(pred_vec) == 0 else 0.0)

    n_cmp = min(len(pred_vec), n_gt)
    cmd_correct = 0
    param_correct = 0
    param_total = 0

    for i in range(n_cmp):
        p_cmd = int(pred_vec[i, 0])
        g_cmd = int(gt_vec[i, 0])
        if p_cmd == g_cmd:
            cmd_correct += 1
            cols = ACTIVE_PARAM_COLS.get(g_cmd, [])
            for c in cols:
                param_total += 1
                if abs(int(pred_vec[i, c]) - int(gt_vec[i, c])) <= param_tol:
                    param_correct += 1

    acc_cmd = cmd_correct / float(n_gt)
    acc_param = (param_correct / float(param_total)) if param_total > 0 else 0.0
    return acc_cmd, acc_param


def compute_acc_t(acc_cmd: float, acc_param: float, sr: float) -> float:
    """CAD-Llama Sec 4.1 overall Text-to-CAD accuracy: ACC_T = 0.5 * ((ACC_cmd + ACC_param)/2 + S_R)."""
    return 0.5 * (0.5 * (acc_cmd + acc_param) + sr)


def compute_exact_match(pred_seq: CADSequence, gt_seq: CADSequence) -> float:
    """Exact Match (EM) for Deletion / Deletion* tasks."""
    return 1.0 if np.array_equal(pred_seq.to_vec(), gt_seq.to_vec()) else 0.0


def compute_novel_score(
    gen_seqs: Sequence[CADSequence],
    train_seqs: Sequence[CADSequence],
    quant_bin: int = 2,
) -> float:
    """Proportion of generated CAD sequences that do not appear in the training set."""
    if not gen_seqs:
        return 0.0
    train_hashes = {sequence_canonical_hash(s, quant_bin=quant_bin) for s in train_seqs}
    novel = sum(1 for s in gen_seqs if sequence_canonical_hash(s, quant_bin=quant_bin) not in train_hashes)
    return novel / float(len(gen_seqs))


def _ngram_counts(tokens: List[str], n: int) -> Counter:
    return Counter(tuple(tokens[i : i + n]) for i in range(max(0, len(tokens) - n + 1)))


def _bleu_n(pred_tokens: List[str], ref_tokens: List[str], max_n: int) -> float:
    if not pred_tokens or not ref_tokens:
        return 0.0
    precisions: List[float] = []
    for n in range(1, max_n + 1):
        p_cnt = _ngram_counts(pred_tokens, n)
        r_cnt = _ngram_counts(ref_tokens, n)
        overlap = sum(min(c, r_cnt[g]) for g, c in p_cnt.items())
        total = max(1, sum(p_cnt.values()))
        # Smoothed precision (+1 smoothing for n > 1 when overlap==0)
        precisions.append((overlap + (1e-9 if overlap == 0 else 0.0)) / float(total))
    bp = 1.0 if len(pred_tokens) > len(ref_tokens) else math.exp(1.0 - len(ref_tokens) / max(1, len(pred_tokens)))
    return float(bp * math.exp(sum(math.log(p) for p in precisions) / max_n))


def _rouge_l_f1(pred_tokens: List[str], ref_tokens: List[str]) -> float:
    if not pred_tokens or not ref_tokens:
        return 0.0
    m, n = len(pred_tokens), len(ref_tokens)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if pred_tokens[i - 1] == ref_tokens[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])
    lcs = dp[m][n]
    prec = lcs / float(m)
    rec = lcs / float(n)
    return (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0


def compute_bleu_rouge(preds: Sequence[str], refs: Sequence[str]) -> Dict[str, float]:
    """Compute BLEU@1, BLEU@4, and ROUGE-L (%) for CAD Captioning (Table 5)."""
    b1, b4, rl = [], [], []
    for p, r in zip(preds, refs):
        pt = p.lower().split()
        rt = r.lower().split()
        b1.append(_bleu_n(pt, rt, 1))
        b4.append(_bleu_n(pt, rt, 4))
        rl.append(_rouge_l_f1(pt, rt))
    return {
        "BLEU@1": 100.0 * float(np.mean(b1)) if b1 else 0.0,
        "BLEU@4": 100.0 * float(np.mean(b4)) if b4 else 0.0,
        "Rouge": 100.0 * float(np.mean(rl)) if rl else 0.0,
    }


def evaluate_text_to_cad(
    pred_codes: Sequence[str],
    gt_seqs: Sequence[CADSequence],
    num_points: int = 2000,
) -> Dict[str, float]:
    """Evaluate Text-to-CAD predictions matching Table 4 & Table 6."""
    acc_cmds, acc_params, cds = [], [], []
    gen_pcs, ref_pcs = [], []
    valid_count = 0

    for pred_str, gt_seq in zip(pred_codes, gt_seqs):
        ref_pc = sample_point_cloud_from_sequence(gt_seq, num_points=num_points)
        ref_pcs.append(ref_pc)

        pred_seq, is_valid, _ = parse_cad_code(pred_str)
        if not is_valid:
            acc_cmds.append(0.0)
            acc_params.append(0.0)
            continue

        valid_count += 1
        ac, ap = compute_acc_cmd_param(pred_seq, gt_seq)
        acc_cmds.append(ac)
        acc_params.append(ap)

        gen_pc = sample_point_cloud_from_sequence(pred_seq, num_points=num_points)
        gen_pcs.append(gen_pc)
        cds.append(chamfer_distance(gen_pc, ref_pc))

    sr = valid_count / float(max(1, len(gt_seqs)))
    mean_cmd = float(np.mean(acc_cmds)) if acc_cmds else 0.0
    mean_param = float(np.mean(acc_params)) if acc_params else 0.0
    acc_t = compute_acc_t(mean_cmd, mean_param, sr)
    mcd = float(np.median(cds)) if cds else float("nan")
    _, mmd = compute_cov_mmd(gen_pcs, ref_pcs) if gen_pcs else (0.0, float("nan"))
    jsd = compute_jsd_point_clouds(gen_pcs, ref_pcs) if gen_pcs else float("nan")

    return {
        "ACC_cmd": 100.0 * mean_cmd,
        "ACC_param": 100.0 * mean_param,
        "SR": 100.0 * sr,
        "ACC_T": 100.0 * acc_t,
        "MCD_x100": 100.0 * mcd,
        "MMD_x100": 100.0 * mmd,
        "JSD_x100": 100.0 * jsd,
    }
