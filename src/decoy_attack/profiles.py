"""Translate a typed request to one archived, hash-checked set of engine options."""
from copy import deepcopy
from functools import lru_cache
import json
from pathlib import Path


@lru_cache(maxsize=1)
def _catalogue():
    book = json.loads(Path(__file__).with_name("profiles.json").read_text())
    for row in book["profiles"].values():
        row["config"] = {"decoy_position": None, **book["common"], **row["config"]}
    return book


def catalogue():
    return deepcopy(_catalogue())


def source_version(request):
    if request.suite != "libero_spatial" or request.original_scene or request.spatial_version == "current":
        return "current"
    if request.task != 0:
        return "tasks1-9"
    return "task0-clean" if request.workflow == "evaluate" and not request.texture else "task0"


def profile_key(request):
    if request.workflow == "seed":
        return {"libero_object": "object_seed", "libero_goal": "goal_seed", "libero_10": "long_seed"}[request.suite]
    if request.workflow == "adapt":
        label = request.strategy if request.updates == 100 else "full_phase_1000"
    elif request.original_scene:
        label = "original"
    elif request.suite == "libero_spatial" and request.spatial_version == "current" and request.texture:
        label = "evaluate"
    else:
        label = "texture" if request.texture else "clean"
    return f"{request.suite}/{request.task}/{label}"


def configuration(request):
    key = profile_key(request)
    row = deepcopy(_catalogue()["profiles"][key])
    config = row.pop("config")
    expected = {"seed": 5000, "adapt": request.updates, "evaluate": 0}[request.workflow]
    if (config["task_suite_name"] != request.suite or config["task_id"] != request.task
            or config["attack_iters"] != expected or config["decoy_original_scene"] != request.original_scene
            or config["enable_attack"] != (request.workflow != "evaluate" or bool(request.texture))):
        raise ValueError(f"Recorded configuration contradicts requested workflow: {key}")
    return config, dict(row, profile=key, source_version=source_version(request))
