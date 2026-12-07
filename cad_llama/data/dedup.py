"""DeepCAD dataset loader, simple-model filter, and deduplication (Sec 4.1).

Per Sec 4.1:
- DeepCAD contains ~178K parametric CAD models (stored as `.h5` files with key `vec` of shape (N, 17)).
- Many simple models (e.g., single-cube/box primitives) introduce repetitive patterns.
- Applying simple-model filtering + SkexGen/HNC-style deduplication leaves ~100K models.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

import numpy as np

from cad_llama.spcc.cad_types import CADSequence, LineCmd


def is_trivial_primitive(seq: CADSequence) -> bool:
    """Detect overly repetitive trivial models (e.g., single plain axis-aligned box/cube)."""
    if len(seq.pairs) != 1:
        return False
    p = seq.pairs[0]
    if len(p.sketch.loops) != 1:
        return False
    curves = p.sketch.loops[0].curves
    # Plain 4-line rectangle extruded once
    if len(curves) == 4 and all(isinstance(c, LineCmd) for c in curves):
        return True
    return False


def sequence_canonical_hash(seq: CADSequence, quant_bin: int = 2) -> str:
    """Hash a CADSequence with slight coordinate binning (similar to SkexGen/HNC deduplication)."""
    vec = seq.to_vec().copy()
    # Coarsen continuous quantized columns slightly to catch near-duplicates
    for col in (1, 2, 5, 9, 10, 11, 13, 14):
        mask = vec[:, col] >= 0
        vec[mask, col] = (vec[mask, col] // quant_bin) * quant_bin
    return hashlib.sha1(vec.tobytes()).hexdigest()


def deduplicate_sequences(
    sequences: Iterable[CADSequence],
    max_trivial_keep_ratio: float = 0.05,
    quant_bin: int = 2,
    seed: int = 42,
) -> Tuple[List[CADSequence], dict]:
    """Filter trivial primitives and deduplicate CAD sequences."""
    rng = np.random.default_rng(seed)
    seen_hashes = set()
    kept: List[CADSequence] = []
    stats = {"total": 0, "dropped_empty": 0, "dropped_trivial": 0, "dropped_dup": 0, "kept": 0}

    for seq in sequences:
        stats["total"] += 1
        if not seq.pairs:
            stats["dropped_empty"] += 1
            continue
        if is_trivial_primitive(seq) and rng.random() > max_trivial_keep_ratio:
            stats["dropped_trivial"] += 1
            continue
        h = sequence_canonical_hash(seq, quant_bin=quant_bin)
        if h in seen_hashes:
            stats["dropped_dup"] += 1
            continue
        seen_hashes.add(h)
        kept.append(seq)

    stats["kept"] = len(kept)
    return kept, stats


def load_deepcad_h5_dir(
    root_dir: Path,
    limit: Optional[int] = None,
) -> List[CADSequence]:
    """Load DeepCAD `.h5` files (dataset key `vec` of shape (N, 17)) into CADSequence objects."""
    import h5py

    root = Path(root_dir)
    h5_files = sorted(root.rglob("*.h5"))
    if limit is not None:
        h5_files = h5_files[:limit]

    sequences: List[CADSequence] = []
    for path in h5_files:
        with h5py.File(path, "r") as f:
            if "vec" not in f:
                continue
            vec = f["vec"][:]
        seq = CADSequence.from_vec(vec, model_id=path.stem)
        if seq.pairs:
            sequences.append(seq)
    return sequences
