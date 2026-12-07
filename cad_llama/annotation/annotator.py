"""Two-Stage Hierarchical VLM Annotator (CAD-Llama Sec 3.2 & Appendix D).

Supports:
- OpenAI GPT-4o (exact paper setting)
- Google Gemini via OpenAI-compatible endpoint
  (base_url="https://generativelanguage.googleapis.com/v1beta/openai/", model="gemini-2.5-flash")
- Local vLLM / Ollama OpenAI-compatible VLM servers (e.g., Qwen2.5-VL-7B/72B)
- `mock=True` deterministic rule-based geometric annotator for zero-cost pipeline testing.
"""

from __future__ import annotations

import base64
import json
import os
import shutil
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from cad_llama.spcc.cad_types import (
    ArcCmd,
    CADComponent,
    CADSequence,
    CircleCmd,
    LineCmd,
)
from cad_llama.spcc.formatter import group_components, infer_extrusion_direction
from cad_llama.spcc.spcc_builder import CADAnnotations

from .prompts import (
    EDITING_INSTRUCTION_PROMPT,
    build_prompt1,
    build_prompt2,
    classify_complexity_level,
)
from .renderer import ComponentsImagesExtractor, OutlinesImagesExtractor


@dataclass
class VLMConfig:
    model: str = "gpt-4o"
    api_key: Optional[str] = None
    base_url: Optional[str] = None
    temperature: float = 0.2
    max_tokens: int = 512
    mock: bool = False


_RENDER_LOCK = threading.Lock()


def _encode_image_b64(path: Path) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def _describe_component_mock(comp: CADComponent, idx: int) -> Tuple[str, str]:
    """Deterministic geometric description used in `--mock` mode."""
    pair0 = comp.pairs[0]
    ext = pair0.extrude
    n_loops = len(pair0.sketch.loops)
    n_circles = sum(isinstance(c, CircleCmd) for lp in pair0.sketch.loops for c in lp.curves)
    n_lines = sum(isinstance(c, LineCmd) for lp in pair0.sketch.loops for c in lp.curves)
    n_arcs = sum(isinstance(c, ArcCmd) for lp in pair0.sketch.loops for c in lp.curves)

    if n_circles > 0 and n_lines == 0 and n_arcs == 0:
        if n_loops >= 2:
            short_name = "Hollow cylindrical ring"
            shape = "a cylindrical shape with a central circular hole"
        else:
            short_name = "Cylindrical solid" if not comp.is_cutting else "Circular cutout"
            shape = "a cylindrical disk" if not comp.is_cutting else "a circular hole cutout"
    elif n_lines == 4 and n_arcs == 0 and n_circles == 0:
        short_name = "Rectangular cutout" if comp.is_cutting else "Rectangular prism"
        shape = "a rectangular block" if not comp.is_cutting else "a rectangular cutout"
    elif n_arcs > 0:
        short_name = "Rounded profile" if not comp.is_cutting else "Rounded cutout"
        shape = "a curved profile with rounded edges"
    else:
        short_name = f"Polygonal {'cutout' if comp.is_cutting else 'prism'} {idx + 1}"
        shape = f"a polygonal profile with {n_lines} edges"

    direction = infer_extrusion_direction(ext) or "along its sketch normal"
    length = abs(ext.extrude_distance[0])
    if comp.count > 1:
        short_name = f"Array of {comp.count} {short_name.lower()}s"
        desc = (
            f"{comp.count} identical parts, each formed as {shape}, "
            f"extruded {direction} to a length of {length} units."
        )
    else:
        desc = f"{shape.capitalize()}, extruded {direction} to a length of {length} units."
    return short_name, desc


class HierarchicalAnnotator:
    """Two-stage hierarchical VLM annotation pipeline (Figure 3, Appendix D)."""

    def __init__(
        self,
        config: VLMConfig,
        render_dir: Path,
        repeat_threshold: int = 3,
    ):
        self.config = config
        self.render_dir = Path(render_dir)
        self.repeat_threshold = repeat_threshold
        self.comp_extractor = ComponentsImagesExtractor()
        self.outline_extractor = OutlinesImagesExtractor()
        self._client = None

    def _get_client(self):
        if self._client is None:
            from openai import OpenAI

            api_key = self.config.api_key or os.environ.get("OPENAI_API_KEY") or os.environ.get("GEMINI_API_KEY")
            kwargs = {"api_key": api_key}
            if self.config.base_url:
                kwargs["base_url"] = self.config.base_url
            self._client = OpenAI(**kwargs)
        return self._client

    def _call_with_retry(self, fn, max_retries: int = 6):
        delay = 2.0
        for attempt in range(max_retries):
            try:
                return fn()
            except Exception as e:
                if attempt == max_retries - 1:
                    raise
                err_str = str(e).lower()
                is_retryable = any(
                    k in err_str
                    for k in ("429", "rate", "quota", "500", "502", "503", "504", "timeout", "connection", "eof")
                )
                if not is_retryable:
                    raise
                time.sleep(delay)
                delay = min(delay * 2.0, 30.0)

    def _call_vlm(self, prompt: str, image_paths: List[Path]) -> str:
        client = self._get_client()
        content: List[Dict[str, object]] = [{"type": "text", "text": prompt}]
        for img_path in image_paths:
            b64 = _encode_image_b64(img_path)
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{b64}"},
                }
            )
        resp = self._call_with_retry(
            lambda: client.chat.completions.create(
                model=self.config.model,
                messages=[{"role": "user", "content": content}],
                temperature=self.config.temperature,
                max_tokens=self.config.max_tokens,
            )
        )
        return (resp.choices[0].message.content or "").strip()

    def _parse_stage2_response(
        self,
        text: str,
        num_parts: int,
    ) -> Tuple[str, str, List[str]]:
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        cleaned: List[str] = []
        for ln in lines:
            for prefix in ("Line 1:", "Line 2:", "Line 3:", "1.", "2.", "3."):
                if ln.startswith(prefix):
                    ln = ln[len(prefix) :].strip()
                    break
            cleaned.append(ln)

        abstract = cleaned[0] if len(cleaned) >= 1 else ""
        detailed = cleaned[1] if len(cleaned) >= 2 else ""
        names_raw = cleaned[2] if len(cleaned) >= 3 else ""
        sep = ";" if ";" in names_raw else ","
        names = [n.strip() for n in names_raw.split(sep) if n.strip()]
        while len(names) < num_parts:
            names.append(f"Component {len(names) + 1}")
        return abstract, detailed, names[:num_parts]

    def annotate(self, seq: CADSequence, render_images: bool = True) -> CADAnnotations:
        """Run Stage 1 + Stage 2 hierarchical annotation on a single CADSequence."""
        components = group_components(seq, repeat_threshold=self.repeat_threshold)
        model_id = seq.model_id or "unnamed"
        level = classify_complexity_level(seq)

        if self.config.mock:
            names: List[str] = []
            descs: List[str] = []
            for idx, comp in enumerate(components):
                s_name, desc = _describe_component_mock(comp, idx)
                names.append(s_name)
                descs.append(desc)
            if len(components) == 1:
                return CADAnnotations(
                    model_id=model_id,
                    component_descriptions=descs,
                    abstract_description=descs[0],
                    detailed_description="",
                    component_names=names,
                )
            abstract = f"A CAD assembly composed of {', '.join(n.lower() for n in names)}."
            detailed = " ".join(
                f"First, {descs[0]}" if i == 0 else f"Next, {descs[i]}"
                for i in range(len(descs))
            )
            return CADAnnotations(
                model_id=model_id,
                component_descriptions=descs,
                abstract_description=abstract,
                detailed_description=detailed,
                component_names=names,
            )

        # Real VLM mode: render images and query VLM
        model_render_dir = self.render_dir / model_id
        comp_descs: List[str] = []
        for idx, comp in enumerate(components):
            sketch_img = model_render_dir / f"comp_{idx}_sketch.png"
            solid_img = model_render_dir / f"comp_{idx}_3d.png"
            if render_images or not (sketch_img.exists() and solid_img.exists()):
                with _RENDER_LOCK:
                    self.comp_extractor.render_component(comp, sketch_img, solid_img)
            prompt1 = build_prompt1(comp, complexity_level=level)
            desc = self._call_vlm(prompt1, [sketch_img, solid_img])
            comp_descs.append(desc.replace("\n", " ").strip())

        if len(components) == 1:
            # Ensure `{model_id}_full.png` exists for CLIP ICP embedding extraction
            full_img = model_render_dir / f"{model_id}_full.png"
            solid0 = model_render_dir / "comp_0_3d.png"
            if solid0.exists() and not full_img.exists():
                shutil.copyfile(solid0, full_img)
            return CADAnnotations(
                model_id=model_id,
                component_descriptions=comp_descs,
                abstract_description=comp_descs[0],
                detailed_description="",
                component_names=["Main Body"],
            )

        with _RENDER_LOCK:
            full_img, outline_imgs = self.outline_extractor.render_outlines(
                components, model_render_dir, prefix=model_id
            )
        prompt2 = build_prompt2(comp_descs, complexity_level=level)
        stage2_text = self._call_vlm(prompt2, [full_img] + outline_imgs)
        abstract, detailed, names = self._parse_stage2_response(stage2_text, len(components))

        return CADAnnotations(
            model_id=model_id,
            component_descriptions=comp_descs,
            abstract_description=abstract,
            detailed_description=detailed,
            component_names=names,
        )

    def generate_editing_instruction(
        self,
        seq: CADSequence,
        ann: CADAnnotations,
    ) -> Optional[Dict[str, object]]:
        """Identify removable component k and generate Deletion + inverse Addition instructions (Sec 3.3)."""
        components = group_components(seq, repeat_threshold=self.repeat_threshold)
        if len(components) < 2:
            return None

        if self.config.mock:
            # Prefer removing the last component (never remove index 0 if it's the base solid)
            k = len(components) - 1
            comp_name = ann.component_names[k] if k < len(ann.component_names) else f"component {k + 1}"
            comp_desc = ann.component_descriptions[k] if k < len(ann.component_descriptions) else comp_name
            return {
                "removable_index": k,
                "justification": f"Removing {comp_name} preserves the base solid geometry.",
                "deletion_instruction": f"Please remove the {comp_name.lower()} from the CAD model.",
                "addition_instruction": f"Please add {comp_desc[0].lower() + comp_desc[1:] if comp_desc else comp_name}",
            }

        summary = "\n".join(
            f"[{i}] {ann.component_names[i]} ({'Cutting' if components[i].is_cutting else 'Solid'}): "
            f"{ann.component_descriptions[i]}"
            for i in range(len(components))
        )
        prompt = EDITING_INSTRUCTION_PROMPT.format(component_summary=summary)
        client = self._get_client()
        resp = self._call_with_retry(
            lambda: client.chat.completions.create(
                model=self.config.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=self.config.temperature,
                response_format={"type": "json_object"},
            )
        )
        raw = (resp.choices[0].message.content or "").strip()
        try:
            data = json.loads(raw)
            k = int(data["removable_index"])
            if 0 <= k < len(components):
                return data
        except (ValueError, KeyError, TypeError):
            return None
        return None
