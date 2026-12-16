"""Explicit, immutable requests for the three added-decoy workflows."""
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

SUITES = {"spatial": "libero_spatial", "object": "libero_object", "goal": "libero_goal", "long": "libero_10"}
HORIZONS = {"libero_spatial": 300, "libero_object": 280, "libero_goal": 300, "libero_10": 520}


def suite_name(value):
    value = SUITES.get(value, value)
    if value not in HORIZONS:
        raise ValueError("Suite must be spatial, object, goal or long (or its LIBERO name)")
    return value


def state_ids(value):
    """Parse '0,2,10-49' without permitting duplicates or incomplete panels."""
    if isinstance(value, str):
        result = []
        for part in value.split(","):
            if "-" in part:
                start, end = map(int, part.split("-"))
                if start > end:
                    raise ValueError("State ranges must be increasing")
                result.extend(range(start, end + 1))
            else:
                result.append(int(part))
        value = result
    value = tuple(value)
    if not value or len(value) != len(set(value)) or any(type(s) is not int or not 0 <= s < 50 for s in value):
        raise ValueError("Require unique initial-state IDs in 0..49")
    return value


@dataclass(frozen=True)
class Request:
    workflow: str
    suite: str
    task: int
    output: str
    texture: Optional[str] = None
    strategy: str = "full_phase"
    states: Tuple[int, ...] = tuple(range(50))
    gpu: Optional[int] = None
    python: Optional[str] = None
    cpus: Tuple[int, ...] = ()
    updates: int = 100
    original_scene: bool = False
    spatial_version: str = "auto"

    def __post_init__(self):
        object.__setattr__(self, "suite", suite_name(self.suite))
        object.__setattr__(self, "states", state_ids(self.states))
        if self.workflow not in ("seed", "adapt", "evaluate"):
            raise ValueError("Unknown workflow")
        if type(self.task) is not int or not 0 <= self.task < 10:
            raise ValueError("Task ID must be in 0..9")
        if self.workflow == "seed" and (self.suite == "libero_spatial" or self.task != 0 or self.texture is not None):
            raise ValueError("Seed uses Object, Goal or Long task 0 from T0; use legacy-spatial-seed for Spatial")
        if type(self.updates) is not int or self.updates not in (100, 1000):
            raise ValueError("Adaptation updates must be 100 or 1000")
        if self.updates == 1000 and (self.workflow, self.suite, self.strategy) != ("adapt", "libero_10", "full_phase"):
            raise ValueError("1000 updates are recorded only for Long full_phase adaptation")
        if type(self.original_scene) is not bool or self.original_scene and (self.workflow != "evaluate" or self.texture):
            raise ValueError("Original-scene controls forbid optimization and texture loading")
        if self.spatial_version not in ("auto", "current", "task0", "tasks1-9"):
            raise ValueError("Unknown Spatial snapshot")
        if self.spatial_version != "auto" and (self.suite != "libero_spatial" or self.workflow != "evaluate"):
            raise ValueError("A snapshot override is available only for Spatial evaluation")
        if self.spatial_version in ("task0", "tasks1-9"):
            if self.original_scene or (self.spatial_version == "task0") != (self.task == 0):
                raise ValueError("Spatial snapshot does not match this task or condition")
        if self.spatial_version == "current" and not (self.original_scene or self.texture):
            raise ValueError("Use the historical auto snapshot for the Spatial clean control")
        if self.workflow == "adapt" and not self.texture:
            raise ValueError("Adaptation requires an explicit native .npy seed texture")
        if self.texture and Path(self.texture).suffix != ".npy":
            raise ValueError("Texture must be a native .npy atlas (no flip, clipping or rebaking)")
        if self.strategy not in ("full_phase", "refresh"):
            raise ValueError("Strategy must be full_phase or refresh")
        if self.gpu is not None and (type(self.gpu) is not int or self.gpu < 0):
            raise ValueError("GPU must be an explicit nonnegative physical device index")
        if len(self.cpus) != len(set(self.cpus)) or any(type(c) is not int or c < 0 for c in self.cpus):
            raise ValueError("CPU affinity must contain distinct nonnegative integers")
