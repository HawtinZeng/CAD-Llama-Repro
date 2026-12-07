"""CAD Code formatter and Component Grouper (CAD-Llama Sec 3.3, Appendix C & D.1)."""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import numpy as np

from .cad_types import (
    ArcCmd,
    CADComponent,
    CADSequence,
    CircleCmd,
    ExtrudeOp,
    LineCmd,
    SketchExtrudePair,
)


def group_components(
    seq: CADSequence,
    repeat_threshold: int = 3,
) -> List[CADComponent]:
    """Group consecutive identical sketch-extrude pairs into a single component.

    Per Appendix D.1:
    - Typically, a single sketch-extrude pair is an individual component.
    - When identical sketch-extrude pairs occur consecutively and their count
      exceeds `repeat_threshold` (default 3 in paper), collectively define them
      as a single component.
    - Equivalence: all commands & parameters match except sketch plane origin (px, py, pz).
    """
    pairs = seq.pairs
    if not pairs:
        return []

    components: List[CADComponent] = []
    i = 0
    n = len(pairs)
    while i < n:
        key_i = pairs[i].equivalence_key()
        j = i + 1
        while j < n and pairs[j].equivalence_key() == key_i:
            j += 1
        run_len = j - i
        if run_len > repeat_threshold:
            components.append(CADComponent(pairs=list(pairs[i:j])))
        else:
            for k in range(i, j):
                components.append(CADComponent(pairs=[pairs[k]]))
        i = j
    return components


def euler_zxz_to_normal(theta_deg: int, phi_deg: int, gamma_deg: int) -> np.ndarray:
    """Compute sketch plane normal (local +Z axis in world frame) from Euler angles."""
    th = math.radians(theta_deg)
    ph = math.radians(phi_deg)
    gm = math.radians(gamma_deg)

    # Standard Z-Y-X / DeepCAD rotation convention
    Rz1 = np.array(
        [[math.cos(th), -math.sin(th), 0.0], [math.sin(th), math.cos(th), 0.0], [0.0, 0.0, 1.0]]
    )
    Ry = np.array(
        [[math.cos(ph), 0.0, math.sin(ph)], [0.0, 1.0, 0.0], [-math.sin(ph), 0.0, math.cos(ph)]]
    )
    Rz2 = np.array(
        [[math.cos(gm), -math.sin(gm), 0.0], [math.sin(gm), math.cos(gm), 0.0], [0.0, 0.0, 1.0]]
    )
    R = Rz1 @ Ry @ Rz2
    return R @ np.array([0.0, 0.0, 1.0])


def infer_extrusion_direction(ext: ExtrudeOp, cos_tol: float = 0.98) -> Optional[str]:
    """Infer axis-aligned extrusion direction (up/down/left/right/front/back) per Appendix D.3."""
    normal = euler_zxz_to_normal(*ext.orientation_degrees)
    e1, e2 = ext.extrude_distance
    sign = 1.0 if e1 >= 0 else -1.0
    vec = normal * sign
    norm = float(np.linalg.norm(vec))
    if norm < 1e-6:
        return None
    vec = vec / norm

    axes = {
        "up": np.array([0.0, 0.0, 1.0]),
        "down": np.array([0.0, 0.0, -1.0]),
        "right": np.array([1.0, 0.0, 0.0]),
        "left": np.array([-1.0, 0.0, 0.0]),
        "front": np.array([0.0, -1.0, 0.0]),
        "back": np.array([0.0, 1.0, 0.0]),
    }
    for name, axis in axes.items():
        if float(np.dot(vec, axis)) >= cos_tol:
            return name
    return None


def format_pair_code(pair: SketchExtrudePair, sketch_idx: int) -> str:
    """Format a single sketch-extrude pair into CAD-Llama Python-like code (Figures 8 & 9)."""
    lines: List[str] = [f"sketch{sketch_idx} = []"]
    for l_idx, loop in enumerate(pair.sketch.loops):
        loop_var = f"loop{sketch_idx}_{l_idx}"
        lines.append(f"{loop_var} = Loop()")
        for curve in loop.curves:
            if isinstance(curve, LineCmd):
                lines.append(f"{loop_var}.Line(endpoint=({curve.endpoint[0]}, {curve.endpoint[1]}))")
            elif isinstance(curve, ArcCmd):
                lines.append(
                    f"{loop_var}.Arc(endpoint=({curve.endpoint[0]}, {curve.endpoint[1]}), "
                    f"degrees={curve.degrees}, counterclockwise={curve.counterclockwise})"
                )
            elif isinstance(curve, CircleCmd):
                lines.append(
                    f"{loop_var}.Circle(center=({curve.center[0]}, {curve.center[1]}), "
                    f"radius={curve.radius})"
                )
        lines.append(f"sketch{sketch_idx}.add({loop_var})")

    ext = pair.extrude
    ox, oy, oz = ext.origin
    t, p, g = ext.orientation_degrees
    e1, e2 = ext.extrude_distance
    lines.append(
        f"Extrude(sketch=sketch{sketch_idx}, orientation_degrees=({t}, {p}, {g}), "
        f"origin=({ox}, {oy}, {oz}), scale={ext.scale}, "
        f"extrude_distance=({e1}, {e2}), boolean_type='{ext.boolean_type}', "
        f"extent_type='{ext.extent_type}')"
    )
    return "\n".join(lines)


def format_component_code(component: CADComponent, start_sketch_idx: int) -> Tuple[str, int]:
    """Format all pairs in a component and return (code_str, next_sketch_idx)."""
    blocks: List[str] = []
    idx = start_sketch_idx
    for pair in component.pairs:
        blocks.append(format_pair_code(pair, idx))
        idx += 1
    return "\n".join(blocks), idx


def format_cad_code(seq: CADSequence, include_end_comment: bool = True) -> str:
    """Format a full CADSequence into raw CAD code C(D_j) without semantic comments."""
    blocks = [format_pair_code(pair, idx) for idx, pair in enumerate(seq.pairs)]
    if include_end_comment:
        blocks.append("# End of code")
    return "\n".join(blocks)
