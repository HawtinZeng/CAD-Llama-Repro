"""Hierarchical Annotation Pipeline (CAD-Llama Sec 3.2 & Appendix D)."""

from .annotator import HierarchicalAnnotator, VLMConfig
from .prompts import (
    BASELINE_2SHOT_PROMPT,
    PROMPT_1_TEMPLATE,
    PROMPT_2_TEMPLATE,
    build_prompt1,
    build_prompt2,
    classify_complexity_level,
)
from .renderer import (
    ComponentsImagesExtractor,
    OutlinesImagesExtractor,
    sample_point_cloud_from_sequence,
)

__all__ = [
    "ComponentsImagesExtractor",
    "OutlinesImagesExtractor",
    "sample_point_cloud_from_sequence",
    "PROMPT_1_TEMPLATE",
    "PROMPT_2_TEMPLATE",
    "BASELINE_2SHOT_PROMPT",
    "classify_complexity_level",
    "build_prompt1",
    "build_prompt2",
    "VLMConfig",
    "HierarchicalAnnotator",
]
