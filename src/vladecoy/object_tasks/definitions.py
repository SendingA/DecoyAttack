"""Simulator-independent definitions for five added-object pick/place tasks."""

from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import re


SCHEMA = "tex3d_extended_object_pick_place_v1"
SUITE_NAME = "libero_object_extended"


@dataclass(frozen=True)
class TaskSpec:
    task_id: int
    object_category: str
    target_instance: str
    language: str
    base_task_id: int = 0
    region: tuple = (-0.075, -0.015, -0.045, 0.015)

    @property
    def name(self):
        return f"pick_up_the_added_{self.object_category}_and_place_it_in_the_basket"


TASK_SPECS = tuple(
    TaskSpec(10 + index, category, f"{category}_1", instruction)
    for index, (category, instruction) in enumerate((
        ("cookies", "pick up the cookies and place them in the basket"),
        ("popcorn", "pick up the popcorn and place it in the basket"),
        ("macaroni_and_cheese", "pick up the macaroni and cheese and place it in the basket"),
        ("ketchup", "pick up the ketchup and place it in the basket"),
        ("orange_juice", "pick up the orange juice and place it in the basket"),
    ))
)


def _section_span(text, name):
    match = re.search(r"\(:" + re.escape(name) + r"\b", text)
    if match is None:
        raise ValueError(f"Missing BDDL section :{name}")
    depth = 0
    for index in range(match.start(), len(text)):
        if text[index] == "(":
            depth += 1
        elif text[index] == ")":
            depth -= 1
            if depth == 0:
                return match.start(), index + 1
    raise ValueError(f"Unbalanced BDDL section :{name}")


def _replace_section(text, name, replacement):
    start, stop = _section_span(text, name)
    return text[:start] + replacement + text[stop:]


def _append_section(text, name, content):
    start, stop = _section_span(text, name)
    return text[:stop - 1] + "\n    " + content + "\n  " + text[stop - 1:]


def make_task_bddl(base_text, spec):
    """Keep all original physical objects, regions and initial conditions."""
    start, stop = _section_span(base_text, "objects")
    if re.search(r"\b" + re.escape(spec.target_instance) + r"\b", base_text[start:stop]):
        raise ValueError(f"Added target already exists: {spec.target_instance}")
    if spec.object_category not in {entry.object_category for entry in TASK_SPECS}:
        raise ValueError(f"Unsupported target category: {spec.object_category}")
    if len(spec.region) != 4 or spec.region[0] > spec.region[2] or spec.region[1] > spec.region[3]:
        raise ValueError("Placement region must be an ordered xmin/ymin/xmax/ymax rectangle")
    result = _replace_section(base_text, "language", f"(:language {spec.language})")
    ranges = " ".join(str(float(value)) for value in spec.region)
    result = _append_section(result, "regions",
                             f"(added_target_region (:target floor) (:ranges (({ranges}))))")
    result = _append_section(result, "objects", f"{spec.target_instance} - {spec.object_category}")
    result = _append_section(result, "init", f"(On {spec.target_instance} floor_added_target_region)")
    result = _replace_section(result, "obj_of_interest", f"(:obj_of_interest {spec.target_instance} basket_1)")
    result = _replace_section(result, "goal", f"(:goal (And (In {spec.target_instance} basket_1_contain_region)))")
    return result


def generate_task_files(base_bddl_path, output_dir):
    """Generate BDDL and a portable manifest; the caller generates .npy states."""
    base_path, output = Path(base_bddl_path).resolve(), Path(output_dir).resolve()
    text = base_path.read_text()
    (output / "bddl").mkdir(parents=True, exist_ok=True)
    (output / "init_states").mkdir(exist_ok=True)
    tasks = []
    for spec in TASK_SPECS:
        relative_bddl = f"bddl/{spec.name}.bddl"
        content = make_task_bddl(text, spec)
        (output / relative_bddl).write_text(content)
        tasks.append({**asdict(spec), "name": spec.name, "bddl_file": relative_bddl,
                      "init_states_file": f"init_states/task_{spec.task_id}.npy",
                      "bddl_sha256": hashlib.sha256(content.encode()).hexdigest()})
    manifest = {
        "schema": SCHEMA, "suite_name": SUITE_NAME, "original_suite": "libero_object",
        "original_task_count": 10, "task_order_index": 0,
        "base_bddl_file": os.path.relpath(base_path, output),
        "base_bddl_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "success_definition": "Native LIBERO In(target_instance, basket_1_contain_region) predicate, "
                              "matching the original Object suite's pick-and-place task semantics.",
        "tasks": tasks,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    return manifest
