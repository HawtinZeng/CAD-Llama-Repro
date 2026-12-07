"""Parser for CAD Code C(D_j) and SPCC D_tilde_j back into CADSequence.

Handles both:
- Strict formatted output produced by `formatter.py` / `spcc_builder.py`
- Slightly noisy LLM-generated SPCC outputs (minor spacing variations, `loop = Loop()` vs `loop0_0 = Loop()`,
  `sketch.append(...)` vs `sketch.add(...)`, multi-line Extrude calls).
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from .cad_types import (
    BOOLEAN_ALIASES,
    EXTENT_ALIASES,
    ArcCmd,
    CADSequence,
    CircleCmd,
    CurveCmd,
    ExtrudeOp,
    LineCmd,
    Loop,
    Sketch,
    SketchExtrudePair,
)


@dataclass
class ParsedSPCC:
    """Structured result of parsing an SPCC document."""

    global_description: str
    component_comments: List[Tuple[str, str]]  # [(short_name, description), ...]
    sequence: CADSequence
    is_valid: bool
    error: Optional[str] = None


def _normalize_boolean(val: str) -> str:
    return BOOLEAN_ALIASES.get(str(val).strip().lower(), "New")


def _normalize_extent(val: str) -> str:
    return EXTENT_ALIASES.get(str(val).strip().lower(), "One-sided")


def _extract_kwargs(call_node: ast.Call) -> Dict[str, object]:
    kwargs: Dict[str, object] = {}
    for kw in call_node.keywords:
        if kw.arg is None:
            continue
        if isinstance(kw.value, ast.Name):
            kwargs[kw.arg] = kw.value.id
        else:
            kwargs[kw.arg] = ast.literal_eval(kw.value)
    return kwargs


def _strip_comments_and_extract_headers(
    text: str,
) -> Tuple[str, str, List[Tuple[str, str]]]:
    """Separate Python code lines from SPCC semantic comment headers."""
    global_desc_lines: List[str] = []
    comp_comments: List[Tuple[str, str]] = []
    code_lines: List[str] = []

    seen_first_code = False
    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue
        if stripped.startswith("#"):
            body = stripped.lstrip("#").strip()
            if body.lower().startswith("end of code"):
                break
            if body.lower().startswith("description of the cad model:") or body.lower().startswith(
                "description of the model:"
            ):
                desc = body.split(":", 1)[1].strip()
                global_desc_lines.append(desc)
            elif not seen_first_code and global_desc_lines and ":" not in body:
                global_desc_lines.append(body)
            else:
                if ":" in body:
                    name, desc = body.split(":", 1)
                    comp_comments.append((name.strip(), desc.strip()))
                else:
                    comp_comments.append(("", body))
        else:
            seen_first_code = True
            code_lines.append(raw_line)

    return "\n".join(code_lines), " ".join(global_desc_lines).strip(), comp_comments


def parse_cad_code(code_text: str, model_id: str = "") -> Tuple[CADSequence, bool, Optional[str]]:
    """Parse raw CAD code (or SPCC with comments) into a CADSequence.

    Returns:
        (sequence, is_valid, error_message)
    """
    clean_code, _, _ = _strip_comments_and_extract_headers(code_text)
    if not clean_code.strip():
        return CADSequence(pairs=[], model_id=model_id), False, "Empty CAD code"

    # Join accidental broken spaces like `loop1_0 .Circle`
    clean_code = re.sub(r"(\w+)\s+\.(Line|Arc|Circle|add|append)\b", r"\1.\2", clean_code)

    try:
        tree = ast.parse(clean_code)
    except SyntaxError as exc:
        return CADSequence(pairs=[], model_id=model_id), False, f"SyntaxError: {exc}"

    sketches: Dict[str, List[Loop]] = {}
    loops: Dict[str, List[CurveCmd]] = {}
    pairs: List[SketchExtrudePair] = []

    try:
        for stmt in tree.body:
            # sketch0 = []  OR  loop0_0 = Loop()
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(
                stmt.targets[0], ast.Name
            ):
                var = stmt.targets[0].id
                if isinstance(stmt.value, ast.List):
                    sketches[var] = []
                elif (
                    isinstance(stmt.value, ast.Call)
                    and isinstance(stmt.value.func, ast.Name)
                    and stmt.value.func.id == "Loop"
                ):
                    loops[var] = []
                continue

            if not isinstance(stmt, ast.Expr) or not isinstance(stmt.value, ast.Call):
                continue

            call = stmt.value
            # Method call: loop.Line(...), loop.Arc(...), loop.Circle(...), sketch.add(loop)
            if isinstance(call.func, ast.Attribute) and isinstance(call.func.value, ast.Name):
                obj_name = call.func.value.id
                method = call.func.attr
                if method == "Line":
                    kw = _extract_kwargs(call)
                    ep = kw["endpoint"]
                    loops.setdefault(obj_name, []).append(
                        LineCmd(endpoint=(int(round(ep[0])), int(round(ep[1]))))
                    )
                elif method == "Arc":
                    kw = _extract_kwargs(call)
                    ep = kw["endpoint"]
                    loops.setdefault(obj_name, []).append(
                        ArcCmd(
                            endpoint=(int(round(ep[0])), int(round(ep[1]))),
                            degrees=int(round(kw["degrees"])),
                            counterclockwise=bool(kw["counterclockwise"]),
                        )
                    )
                elif method == "Circle":
                    kw = _extract_kwargs(call)
                    center = kw["center"]
                    loops.setdefault(obj_name, []).append(
                        CircleCmd(
                            center=(int(round(center[0])), int(round(center[1]))),
                            radius=int(round(kw["radius"])),
                        )
                    )
                elif method in ("add", "append"):
                    if call.args and isinstance(call.args[0], ast.Name):
                        loop_var = call.args[0].id
                        curves = loops.get(loop_var, [])
                        if curves:
                            sketches.setdefault(obj_name, []).append(Loop(curves=list(curves)))
                continue

            # Extrude(...)
            if isinstance(call.func, ast.Name) and call.func.id == "Extrude":
                kw = _extract_kwargs(call)
                sketch_name = str(kw["sketch"])
                sketch_loops = sketches.get(sketch_name, [])
                if not sketch_loops:
                    return (
                        CADSequence(pairs=[], model_id=model_id),
                        False,
                        f"Extrude references empty or undefined sketch '{sketch_name}'",
                    )
                ori = kw["orientation_degrees"]
                orig = kw["origin"]
                dist = kw["extrude_distance"]
                ext = ExtrudeOp(
                    orientation_degrees=(
                        int(round(ori[0])),
                        int(round(ori[1])),
                        int(round(ori[2])),
                    ),
                    origin=(
                        int(round(orig[0])),
                        int(round(orig[1])),
                        int(round(orig[2])),
                    ),
                    scale=round(float(kw["scale"]), 2),
                    extrude_distance=(int(round(dist[0])), int(round(dist[1]))),
                    boolean_type=_normalize_boolean(str(kw.get("boolean_type", "New"))),
                    extent_type=_normalize_extent(str(kw.get("extent_type", "One-sided"))),
                )
                pairs.append(
                    SketchExtrudePair(sketch=Sketch(loops=list(sketch_loops)), extrude=ext)
                )
    except (KeyError, TypeError, ValueError, IndexError) as exc:
        return CADSequence(pairs=[], model_id=model_id), False, f"ParseError: {exc}"

    if not pairs:
        return CADSequence(pairs=[], model_id=model_id), False, "No Extrude operations parsed"

    return CADSequence(pairs=pairs, model_id=model_id), True, None


def parse_spcc(spcc_text: str, model_id: str = "") -> ParsedSPCC:
    """Parse an SPCC document into global description, component comments, and CADSequence."""
    _, global_desc, comp_comments = _strip_comments_and_extract_headers(spcc_text)
    seq, is_valid, err = parse_cad_code(spcc_text, model_id=model_id)
    return ParsedSPCC(
        global_description=global_desc,
        component_comments=comp_comments,
        sequence=seq,
        is_valid=is_valid,
        error=err,
    )
