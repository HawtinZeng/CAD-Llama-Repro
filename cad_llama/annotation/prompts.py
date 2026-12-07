"""Exact Prompts from CAD-Llama Appendix D.3 & E.1, plus 5-level 2-shot selector."""

from __future__ import annotations

import random
from typing import Dict, List, Optional, Tuple

from cad_llama.spcc.cad_types import CADComponent, CADSequence
from cad_llama.spcc.formatter import infer_extrusion_direction

# Exact Prompt1 from Appendix D.3
PROMPT_1_TEMPLATE = (
    "Background: The user now has a CAD model, which is formed by extruding a sketch. "
    "User input: The user will input two pictures, the first is the sketch, and the second "
    "is the CAD model after the sketch is extruded. "
    "Task: Describe the CAD model. Please describe the sketch in detail first, include the "
    "additional information in the description and output the final description result as a "
    "single line. "
    "Additional information: {additional_info} "
    "Examples: {examples}"
)

# Exact Prompt2 from Appendix D.3
PROMPT_2_TEMPLATE = (
    "A CAD model may consist of multiple modules. Each module constitutes a part of the model, "
    "which can be a solid or a feature used for cutting, such as creating a hole. "
    "The user has a CAD consisting of {num_parts} modules. "
    "The user will input {num_parts_plus_1} pictures, the first image is the original CAD model, "
    "followed by {num_parts} images where each module is rendered with enhanced highlighting. "
    "These modules collectively form the original CAD model. Modules used for cutting are "
    "highlighted in blue. The subsequent description explains each of the {num_parts} modules "
    "individually, following the order presented in the module images: {component_descriptions} "
    "Task: You need to output three lines, "
    "Line 1: A concise description of the overall macro of CAD based on first image. "
    "Line 2: A detailed description that includes the specific characteristics of each of the "
    "{num_parts} modules mentioned above, as well as the process by which they are assembled "
    "based on all provided images and component descriptions. "
    "Line 3: Short names for {num_parts} modules (separated by semicolons ';'). "
    "Example: {examples}"
)

# Editing instruction generator prompt (Sec 3.3: identify removable component k, justify validity,
# generate Deletion and inverse Addition instructions)
EDITING_INSTRUCTION_PROMPT = (
    "You are given a multi-component CAD model in Structured Parametric CAD Code (SPCC) format.\n"
    "Components (0-indexed):\n{component_summary}\n\n"
    "Task:\n"
    "1. Identify ONE component index `k` whose removal results in a logically valid remaining CAD model "
    "(for example, do NOT remove the sole base solid while leaving only a cutting feature).\n"
    "2. Briefly justify why deleting component `k` is logically valid.\n"
    "3. Write a natural language Deletion instruction asking to remove component `k`.\n"
    "4. Write the corresponding inverse Addition instruction asking to add component `k` back.\n"
    "Return strict JSON with keys: "
    "`removable_index` (int), `justification` (str), `deletion_instruction` (str), `addition_instruction` (str)."
)

# Exact Baseline 2-shot prompt from Appendix Figure 11
BASELINE_2SHOT_PROMPT = """<background information>
Computer-Aided Design (CAD) is a technology used in engineering and manufacturing to create precise 2D and 3D models. In CAD modeling, common geometric operations include drawing lines (Line), arcs (Arc), and circles (Circle) to form sketches that define the shape of the object.
These sketches are usually composed of multiple loops, with each loop made up of various geometric entities like lines, arcs, and circles to form a closed surface. Once the sketch is created, an extrusion operation can be applied to extend the 2D profile into 3D space, thus forming a solid body. The extrusion process involves setting parameters such as the orientation of the sketch plane and the distance of extrusion.
In CAD systems, the creation of 3D objects usually begins with 2D sketches consisting of geometric entities like lines, arcs, and circles. Each of these entities is defined by specific parameters. The default starting point of each loop is (0,0).
`Line` command is determined by its `endpoint` coordinates.
`Arc` command requires its `endpoint`, a sweep angle (`degrees`), and a direction flag (`counterclockwise`) to indicate whether it is drawn clockwise or counterclockwise.
`Circle` command is defined by its `center` coordinates and `radius`. Once the sketch is complete.
`Extrude` command is used to transform the 2D sketch into a 3D object. The extrusion process involves parameters such as the orientation of the sketch plane, defined by three angles (`orientation_degrees`), and the sketch plane's position in 3D space (`origin`). The `scale` parameter controls the size of the sketch profile, while `extrude_distance` defines how far the sketch is extended in both directions. The `boolean_type` specifies how the new geometry interacts with the existing model, with options like 'New' (creating a new solid), 'Joining' (merging with the existing body), 'Cutting' (removing material), and 'Intersection' (keeping only the overlapping portion). The `extent_type` controls the extrusion direction, with options such as 'One-sided' (extending in one direction), 'Symmetric' (extending equally in both directions), or 'Two-sided' (with different distances on each side).
Note: All coordinate values are quantized to integers between 0 and 255, so your output coordinate value should be less than or equal to 255.
</background information>
<task>{task_definition}</task>
<example><input>{e1_input}</input><output>{e1_output}</output></example>
<example><input>{e2_input}</input><output>{e2_output}</output></example>"""


# Built-in 5-level complexity few-shot examples (paper Sec 3.2: 5 complexity levels by sequence length)
DEFAULT_STAGE1_EXAMPLES: Dict[int, List[str]] = {
    1: [
        "A cylindrical disk with a uniform circular cross-section, extruded upwards to a length of 48 units.",
        "A rectangular prism with equal opposite sides, extruded backward to a length of 24 units.",
    ],
    2: [
        "A cylindrical shape with a central circular hole, resembling a thick washer, extruded upwards to a length of 35 units.",
        "A hexagonal prism with a central cylindrical hole running through its length, extruded backward to a length of 96 units.",
    ],
    3: [
        "A central cylindrical disk with two symmetrically positioned rectangular blocks extending from opposite sides of the disk's circumference, extruded upwards with an extrusion length of 12 units.",
        "A rectangular plate featuring two large semicircular cutouts on opposite sides and a central elongated oval slot, extruded upwards to a length of 7 units.",
    ],
    4: [
        "Six evenly spaced cylindrical pillars arranged in a circular pattern, extruded upwards to a length of 96 units.",
        "Two rectangular cutouts positioned symmetrically on the surface of the cylindrical base and extending partially through its thickness, extruded upwards to a length of 60 units.",
    ],
    5: [
        "A regular octagonal plate featuring a large central circular hole and eight smaller circular holes arranged symmetrically around the center, extruded upwards to a length of 18 units.",
        "A cross-shaped profile featuring a central circular hole with four extending rectangular cutouts linked by triangular channels, extruded backward to a length of 30 units.",
    ],
}

DEFAULT_STAGE2_EXAMPLES: Dict[int, List[str]] = {
    level: [
        (
            "Line 1: A cylindrical disc with two rectangular cutouts on its top surface combined with a thick-walled cylindrical ring with a hollow center.\n"
            "Line 2: The thick-walled cylindrical ring is placed on top of the cylindrical disc, aligning the hollow center of the ring with the center of the disc, with two rectangular cutouts on the top surface of the disc.\n"
            "Line 3: Cylinder base; Cylindrical extension with hole; Rectangular cutouts"
        ),
        (
            "Line 1: A central cylinder surrounded by six evenly spaced cylindrical pillars arranged in a circular pattern.\n"
            "Line 2: The central cylinder is extruded vertically, and the six evenly spaced cylindrical pillars are also extruded vertically and arranged in a circular pattern around the central cylinder.\n"
            "Line 3: Central Cylinder; Circular array of cylindrical pillars"
        ),
    ]
    for level in range(1, 6)
}


def classify_complexity_level(seq: CADSequence) -> int:
    """Classify CAD sequence into 5 complexity levels (1..5) based on command length (Sec 3.2)."""
    n = seq.num_commands
    if n <= 12:
        return 1
    elif n <= 24:
        return 2
    elif n <= 40:
        return 3
    elif n <= 64:
        return 4
    return 5


def build_prompt1(
    component: CADComponent,
    complexity_level: int,
    example_pool: Optional[Dict[int, List[str]]] = None,
    rng: Optional[random.Random] = None,
) -> str:
    """Construct Stage 1 Prompt1 with extrusion direction, length, quantity info, and 2-shot examples."""
    ext = component.pairs[0].extrude
    direction = infer_extrusion_direction(ext)
    length = abs(ext.extrude_distance[0])
    if ext.extent_type == "Symmetric":
        length = abs(ext.extrude_distance[0]) * 2
    elif ext.extent_type == "Two-sided":
        length = abs(ext.extrude_distance[0]) + abs(ext.extrude_distance[1])

    info_parts: List[str] = []
    if direction:
        info_parts.append(f"extruded {direction}")
    info_parts.append(f"extrusion length of {length} units")
    if component.count > 1:
        info_parts.append(f"contains {component.count} identical repeated parts")
    if component.is_cutting:
        info_parts.append("boolean operation is cutting (creates a cutout/hole)")
    additional_info = ", ".join(info_parts) + "."

    pool = (example_pool or DEFAULT_STAGE1_EXAMPLES).get(complexity_level, DEFAULT_STAGE1_EXAMPLES[1])
    picker = rng or random
    chosen = picker.sample(pool, k=min(2, len(pool)))
    examples_str = " | ".join(chosen)

    return PROMPT_1_TEMPLATE.format(additional_info=additional_info, examples=examples_str)


def build_prompt2(
    component_descriptions: List[str],
    complexity_level: int,
    example_pool: Optional[Dict[int, List[str]]] = None,
    rng: Optional[random.Random] = None,
) -> str:
    """Construct Stage 2 Prompt2 with component descriptions and 2-shot examples."""
    num_parts = len(component_descriptions)
    comp_desc_str = "\n".join(
        f"Module {i + 1}: {desc}" for i, desc in enumerate(component_descriptions)
    )
    pool = (example_pool or DEFAULT_STAGE2_EXAMPLES).get(complexity_level, DEFAULT_STAGE2_EXAMPLES[1])
    picker = rng or random
    chosen = picker.sample(pool, k=min(2, len(pool)))
    examples_str = "\n---\n".join(chosen)

    return PROMPT_2_TEMPLATE.format(
        num_parts=num_parts,
        num_parts_plus_1=num_parts + 1,
        component_descriptions=comp_desc_str,
        examples=examples_str,
    )
