"""SPCC Corpus Builder (CAD-Llama Sec 3.3).

Constructs both:
- D_tilde_j = {A_j, T_j, P_tilde_j^1, ..., P_tilde_j^m}  (abstract + detailed global desc)
- D_dot_j   = {A_j, P_tilde_j^1, ..., P_tilde_j^m}       (abstract-only global desc)
- Single-component special case: D_tilde_k = D_dot_k = {I_k^1, C(P_k^1)}

Final SPCC corpus: D_SPCC = {D_tilde, D_dot}.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from .cad_types import CADComponent, CADSequence
from .formatter import format_component_code, group_components


@dataclass
class CADAnnotations:
    """Hierarchical annotations F(D_j) = {I_j, A_j, T_j, S_j}."""

    model_id: str
    component_descriptions: List[str]  # I_j^1 .. I_j^m
    abstract_description: str  # A_j
    detailed_description: str  # T_j
    component_names: List[str]  # S_j^1 .. S_j^m

    def to_dict(self) -> Dict[str, object]:
        return {
            "model_id": self.model_id,
            "component_descriptions": self.component_descriptions,
            "abstract_description": self.abstract_description,
            "detailed_description": self.detailed_description,
            "component_names": self.component_names,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, object]) -> "CADAnnotations":
        return cls(
            model_id=str(data.get("model_id", "")),
            component_descriptions=list(data["component_descriptions"]),
            abstract_description=str(data.get("abstract_description", "")),
            detailed_description=str(data.get("detailed_description", "")),
            component_names=list(data.get("component_names", [])),
        )


def build_spcc_document(
    seq: CADSequence,
    ann: CADAnnotations,
    include_detailed: bool = True,
    repeat_threshold: int = 3,
    components: Optional[List[CADComponent]] = None,
) -> str:
    """Assemble an SPCC string (either D_tilde_j or D_dot_j) from sequence + annotations."""
    comps = components if components is not None else group_components(seq, repeat_threshold)
    if len(comps) == 0:
        return "# End of code"

    # Single-component special case (Sec 3.2 & 3.3, Figure 10 bottom):
    # D_tilde_k = D_dot_k = {I_k^1, C(P_k^1)}
    if len(comps) == 1:
        desc = ann.component_descriptions[0] if ann.component_descriptions else ann.abstract_description
        code_str, _ = format_component_code(comps[0], 0)
        return f"# Description of the CAD model: {desc.strip()}\n{code_str}\n# End of code"

    # Multi-component case (Figures 8 & 9)
    header_parts = [ann.abstract_description.strip()]
    if include_detailed and ann.detailed_description.strip():
        header_parts.append(ann.detailed_description.strip())
    global_header = "# Description of the CAD model: " + " ".join(p for p in header_parts if p)

    lines: List[str] = [global_header]
    sketch_idx = 0
    for i, comp in enumerate(comps):
        name = (
            ann.component_names[i].strip()
            if i < len(ann.component_names) and ann.component_names[i].strip()
            else f"Component {i + 1}"
        )
        desc = (
            ann.component_descriptions[i].strip()
            if i < len(ann.component_descriptions)
            else ""
        )
        lines.append(f"# {name}: {desc}")
        code_str, sketch_idx = format_component_code(comp, sketch_idx)
        lines.append(code_str)

    lines.append("# End of code")
    return "\n".join(lines)


def build_spcc_corpus(
    items: List[Tuple[CADSequence, CADAnnotations]],
    repeat_threshold: int = 3,
) -> List[Dict[str, str]]:
    """Build D_SPCC = {D_tilde, D_dot} for pretraining.

    For single-component models, D_tilde == D_dot, so we include it once (avoiding exact duplicates).
    For multi-component models, we include both detailed+abstract (D_tilde) and abstract-only (D_dot).
    """
    records: List[Dict[str, str]] = []
    for seq, ann in items:
        comps = group_components(seq, repeat_threshold=repeat_threshold)
        d_tilde = build_spcc_document(seq, ann, include_detailed=True, components=comps)
        records.append(
            {
                "model_id": seq.model_id,
                "variant": "detailed",
                "text": d_tilde,
            }
        )
        if len(comps) > 1:
            d_dot = build_spcc_document(seq, ann, include_detailed=False, components=comps)
            records.append(
                {
                    "model_id": seq.model_id,
                    "variant": "abstract",
                    "text": d_dot,
                }
            )
    return records
