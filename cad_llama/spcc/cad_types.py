"""Core DeepCAD command & parameter definitions following CAD-Llama Appendix C.

Parameter vector (16 dims, matching DeepCAD [58] and CAD-Llama Appendix C):
    p_i = [x, y, alpha, f, r, theta, phi, gamma, px, py, pz, s, e1, e2, b, u]

Quantization & recentering rules (CAD-Llama Sec 3.3 & Appendix C):
- Coordinates (x, y), circle radius r, sketch origin (px, py, pz), and extrude
  distances (e1, e2): 8-bit quantized (256 levels), recentered from (128, 128)
  to (0, 0), so signed integer values lie in [-128, 127].
- Orientation angles (theta, phi, gamma): discrete degrees in [-180, 180].
- Arc sweep angle alpha: discrete degrees in [0, 360].
- Arc counterclockwise flag f: bool (True / False).
- Sketch profile scale s: float in [0, 2] (rounded to 2 decimal places in code).
- Boolean type b: 'New' | 'Joining' | 'Cutting' | 'Intersection'.
- Extent type u: 'One-sided' | 'Symmetric' | 'Two-sided'.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple, Union

import numpy as np

# DeepCAD command indices
LINE_IDX = 0
ARC_IDX = 1
CIRCLE_IDX = 2
EOS_IDX = 3
SOL_IDX = 4
EXT_IDX = 5

ALL_COMMANDS = ["Line", "Arc", "Circle", "EOS", "SOL", "Ext"]

BOOLEAN_MAP = {
    0: "New",
    1: "Joining",
    2: "Cutting",
    3: "Intersection",
}
BOOLEAN_MAP_INV = {v: k for k, v in BOOLEAN_MAP.items()}
# Aliases seen in literature / Appendix C prose
BOOLEAN_ALIASES = {
    "new": "New",
    "new body": "New",
    "newbodyfeatureoperation": "New",
    "join": "Joining",
    "joining": "Joining",
    "joinfeatureoperation": "Joining",
    "cut": "Cutting",
    "cutting": "Cutting",
    "cutfeatureoperation": "Cutting",
    "intersect": "Intersection",
    "intersection": "Intersection",
    "intersectfeatureoperation": "Intersection",
}

EXTENT_MAP = {
    0: "One-sided",
    1: "Symmetric",
    2: "Two-sided",
}
EXTENT_MAP_INV = {v: k for k, v in EXTENT_MAP.items()}
EXTENT_ALIASES = {
    "one-sided": "One-sided",
    "onesided": "One-sided",
    "onesidefeatureextenttype": "One-sided",
    "symmetric": "Symmetric",
    "symmetricfeatureextenttype": "Symmetric",
    "two-sided": "Two-sided",
    "twosided": "Two-sided",
    "twosidesfeatureextenttype": "Two-sided",
}

QUANT_BITS = 8
QUANT_LEVELS = 2 ** QUANT_BITS  # 256
QUANT_CENTER = 128
PAD_VAL = -1


def recenter_quant(val_0_255: int) -> int:
    """Convert DeepCAD [0, 255] quantized int (origin 128) to [-128, 127] (origin 0)."""
    return int(val_0_255) - QUANT_CENTER


def uncenter_quant(val_signed: int) -> int:
    """Convert SPCC signed int [-128, 127] back to DeepCAD [0, 255]."""
    return int(np.clip(int(val_signed) + QUANT_CENTER, 0, 255))


def quant_to_deg_signed(val_0_255: int) -> int:
    """Map DeepCAD 8-bit quantized angle in [-pi, pi] to integer degrees [-180, 180]."""
    return int(round((int(val_0_255) / 255.0) * 360.0 - 180.0))


def deg_signed_to_quant(deg: int) -> int:
    """Map signed degrees [-180, 180] back to DeepCAD 8-bit int [0, 255]."""
    return int(np.clip(round(((deg + 180.0) / 360.0) * 255.0), 0, 255))


def quant_to_deg_sweep(val_0_255: int) -> int:
    """Map DeepCAD 8-bit quantized arc sweep angle in [0, 2*pi] to degrees [0, 360]."""
    return int(round((int(val_0_255) / 255.0) * 360.0))


def deg_sweep_to_quant(deg: int) -> int:
    """Map sweep degrees [0, 360] back to DeepCAD 8-bit int [0, 255]."""
    return int(np.clip(round((deg / 360.0) * 255.0), 0, 255))


def quant_to_scale(val_0_255: int) -> float:
    """Map DeepCAD 8-bit quantized scale in [0, 2] to float rounded to 2 decimals."""
    return round((int(val_0_255) / 255.0) * 2.0, 2)


def scale_to_quant(scale: float) -> int:
    """Map scale in [0, 2] back to DeepCAD 8-bit int [0, 255]."""
    return int(np.clip(round((float(scale) / 2.0) * 255.0), 0, 255))


@dataclass(frozen=True)
class LineCmd:
    endpoint: Tuple[int, int]  # (x, y) recentered to (0, 0)

    def to_vec_row(self) -> np.ndarray:
        row = np.full(17, PAD_VAL, dtype=np.int32)
        row[0] = LINE_IDX
        row[1] = uncenter_quant(self.endpoint[0])
        row[2] = uncenter_quant(self.endpoint[1])
        return row


@dataclass(frozen=True)
class ArcCmd:
    endpoint: Tuple[int, int]  # (x, y)
    degrees: int  # [0, 360]
    counterclockwise: bool

    def to_vec_row(self) -> np.ndarray:
        row = np.full(17, PAD_VAL, dtype=np.int32)
        row[0] = ARC_IDX
        row[1] = uncenter_quant(self.endpoint[0])
        row[2] = uncenter_quant(self.endpoint[1])
        row[3] = deg_sweep_to_quant(self.degrees)
        row[4] = 1 if self.counterclockwise else 0
        return row


@dataclass(frozen=True)
class CircleCmd:
    center: Tuple[int, int]  # (x, y)
    radius: int  # quantized radius (non-negative int)

    def to_vec_row(self) -> np.ndarray:
        row = np.full(17, PAD_VAL, dtype=np.int32)
        row[0] = CIRCLE_IDX
        row[1] = uncenter_quant(self.center[0])
        row[2] = uncenter_quant(self.center[1])
        row[5] = int(np.clip(self.radius, 0, 255))
        return row


CurveCmd = Union[LineCmd, ArcCmd, CircleCmd]


@dataclass
class Loop:
    curves: List[CurveCmd] = field(default_factory=list)

    def signature(self) -> tuple:
        return tuple(self.curves)


@dataclass
class Sketch:
    loops: List[Loop] = field(default_factory=list)

    def signature(self) -> tuple:
        return tuple(loop.signature() for loop in self.loops)


@dataclass(frozen=True)
class ExtrudeOp:
    orientation_degrees: Tuple[int, int, int]  # (theta, phi, gamma) in [-180, 180]
    origin: Tuple[int, int, int]  # (px, py, pz) recentered
    scale: float  # [0, 2]
    extrude_distance: Tuple[int, int]  # (e1, e2)
    boolean_type: str = "New"  # New | Joining | Cutting | Intersection
    extent_type: str = "One-sided"  # One-sided | Symmetric | Two-sided

    def signature_without_origin(self) -> tuple:
        """Equivalence key used in Appendix D.1 component grouping."""
        return (
            self.orientation_degrees,
            round(self.scale, 2),
            self.extrude_distance,
            self.boolean_type,
            self.extent_type,
        )

    def to_vec_row(self) -> np.ndarray:
        row = np.full(17, PAD_VAL, dtype=np.int32)
        row[0] = EXT_IDX
        row[6] = deg_signed_to_quant(self.orientation_degrees[0])
        row[7] = deg_signed_to_quant(self.orientation_degrees[1])
        row[8] = deg_signed_to_quant(self.orientation_degrees[2])
        row[9] = uncenter_quant(self.origin[0])
        row[10] = uncenter_quant(self.origin[1])
        row[11] = uncenter_quant(self.origin[2])
        row[12] = scale_to_quant(self.scale)
        row[13] = uncenter_quant(self.extrude_distance[0])
        row[14] = uncenter_quant(self.extrude_distance[1])
        row[15] = BOOLEAN_MAP_INV.get(self.boolean_type, 0)
        row[16] = EXTENT_MAP_INV.get(self.extent_type, 0)
        return row


@dataclass
class SketchExtrudePair:
    sketch: Sketch
    extrude: ExtrudeOp

    def equivalence_key(self) -> tuple:
        """Two pairs are equivalent iff all commands & params match except origin (px,py,pz)."""
        return (self.sketch.signature(), self.extrude.signature_without_origin())

    def to_vec(self) -> np.ndarray:
        rows: List[np.ndarray] = []
        for loop in self.sketch.loops:
            sol = np.full(17, PAD_VAL, dtype=np.int32)
            sol[0] = SOL_IDX
            rows.append(sol)
            for curve in loop.curves:
                rows.append(curve.to_vec_row())
        rows.append(self.extrude.to_vec_row())
        return np.stack(rows, axis=0)


@dataclass
class CADComponent:
    """A semantic CAD component (1 pair, or >3 consecutive equivalent pairs per Appendix D.1)."""

    pairs: List[SketchExtrudePair]
    name: Optional[str] = None
    description: Optional[str] = None

    @property
    def is_cutting(self) -> bool:
        return any(p.extrude.boolean_type == "Cutting" for p in self.pairs)

    @property
    def count(self) -> int:
        return len(self.pairs)


@dataclass
class CADSequence:
    """Full parametric CAD model D_j = {P_j^1, ..., P_j^m}."""

    pairs: List[SketchExtrudePair]
    model_id: str = ""

    @property
    def num_commands(self) -> int:
        total = 1  # EOS
        for p in self.pairs:
            total += 1  # Extrude
            for loop in p.sketch.loops:
                total += 1 + len(loop.curves)  # SOL + curves
        return total

    def to_vec(self) -> np.ndarray:
        """Convert back to DeepCAD (N, 17) quantized command-parameter matrix."""
        chunks = [p.to_vec() for p in self.pairs]
        eos = np.full((1, 17), PAD_VAL, dtype=np.int32)
        eos[0, 0] = EOS_IDX
        chunks.append(eos)
        return np.concatenate(chunks, axis=0)

    @classmethod
    def from_vec(cls, vec: np.ndarray, model_id: str = "") -> "CADSequence":
        """Parse a DeepCAD (N, 17) quantized matrix into a structured CADSequence."""
        vec = np.asarray(vec, dtype=np.int32)
        pairs: List[SketchExtrudePair] = []
        current_loops: List[Loop] = []
        current_curves: List[CurveCmd] = []
        in_loop = False

        for row in vec:
            cmd = int(row[0])
            if cmd == EOS_IDX:
                break
            elif cmd == SOL_IDX:
                if in_loop and current_curves:
                    current_loops.append(Loop(curves=current_curves))
                current_curves = []
                in_loop = True
            elif cmd == LINE_IDX:
                if not in_loop:
                    in_loop = True
                    current_curves = []
                current_curves.append(
                    LineCmd(endpoint=(recenter_quant(row[1]), recenter_quant(row[2])))
                )
            elif cmd == ARC_IDX:
                if not in_loop:
                    in_loop = True
                    current_curves = []
                current_curves.append(
                    ArcCmd(
                        endpoint=(recenter_quant(row[1]), recenter_quant(row[2])),
                        degrees=quant_to_deg_sweep(row[3]),
                        counterclockwise=bool(int(row[4]) != 0),
                    )
                )
            elif cmd == CIRCLE_IDX:
                if not in_loop:
                    in_loop = True
                    current_curves = []
                current_curves.append(
                    CircleCmd(
                        center=(recenter_quant(row[1]), recenter_quant(row[2])),
                        radius=max(0, int(row[5])),
                    )
                )
            elif cmd == EXT_IDX:
                if in_loop and current_curves:
                    current_loops.append(Loop(curves=current_curves))
                current_curves = []
                in_loop = False
                ext = ExtrudeOp(
                    orientation_degrees=(
                        quant_to_deg_signed(row[6]),
                        quant_to_deg_signed(row[7]),
                        quant_to_deg_signed(row[8]),
                    ),
                    origin=(
                        recenter_quant(row[9]),
                        recenter_quant(row[10]),
                        recenter_quant(row[11]),
                    ),
                    scale=quant_to_scale(row[12]),
                    extrude_distance=(
                        recenter_quant(row[13]),
                        recenter_quant(row[14]),
                    ),
                    boolean_type=BOOLEAN_MAP.get(int(row[15]), "New"),
                    extent_type=EXTENT_MAP.get(int(row[16]), "One-sided"),
                )
                pairs.append(SketchExtrudePair(sketch=Sketch(loops=current_loops), extrude=ext))
                current_loops = []

        return cls(pairs=pairs, model_id=model_id)
