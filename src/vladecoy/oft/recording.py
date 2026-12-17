"""Provenance and record validation for normal OFT evaluations (no model imports)."""

import hashlib
import json
from pathlib import Path

from .suites import get_suite


def file_sha256(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def array_sha256(value):
    import numpy as np
    array = np.ascontiguousarray(value)
    header = json.dumps({"dtype": array.dtype.str, "shape": list(array.shape)}, sort_keys=True).encode()
    return hashlib.sha256(header + b"\0" + array.tobytes()).hexdigest()


def checkpoint_identity(checkpoint, suite):
    """Check suite-specific OFT components and fingerprint the selected files.

    Download manifests provide full tensor hashes. Here tensor size and mtime
    catch accidental replacement on resume without repeatedly reading 14 GB.
    Small inference metadata and component names are always checked explicitly.
    """
    checkpoint = Path(checkpoint).resolve()
    spec = get_suite(suite)
    required = ("config.json", "dataset_statistics.json", "preprocessor_config.json",
                "tokenizer_config.json", "model.safetensors.index.json",
                spec["action_head_filename"], spec["proprio_projector_filename"])
    for filename in required:
        path = checkpoint / filename
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"Missing OFT {spec['suite']} checkpoint file: {filename}")
        with path.open("rb") as stream:
            if stream.read(80).startswith(b"version https://git-lfs.github.com/spec/v1"):
                raise ValueError(f"Checkpoint file is only a Git LFS pointer: {filename}")
    for prefix, expected in (("action_head", spec["action_head_filename"]),
                             ("proprio_projector", spec["proprio_projector_filename"])):
        if sorted(p.name for p in checkpoint.glob(f"*{prefix}*.pt")) != [expected]:
            raise ValueError(f"Expected exactly the suite-specific {prefix} component: {expected}")
    statistics = json.loads((checkpoint / "dataset_statistics.json").read_text())
    keys = (spec["suite"], spec["suite"] + "_no_noops")
    selected = next((key for key in keys if key in statistics), None)
    if selected is None or not all(key in statistics[selected] for key in ("action", "proprio")):
        raise ValueError("Checkpoint lacks matching suite action/proprio normalization statistics")
    index = json.loads((checkpoint / "model.safetensors.index.json").read_text())
    mapping = index.get("weight_map")
    if not isinstance(mapping, dict) or not mapping or not all(isinstance(v, str) and v for v in mapping.values()):
        raise ValueError("Model weight index must contain a nonempty tensor-to-shard mapping")
    shards = sorted(set(mapping.values()))
    for filename in shards:
        path = (checkpoint / filename).resolve()
        if not path.is_relative_to(checkpoint) or not path.is_file() or path.stat().st_size < 1024:
            raise ValueError(f"Missing, incomplete, or escaping model shard: {filename}")
    files = {}
    for path in sorted(checkpoint.iterdir()):
        if not path.is_file() or path.name.startswith("."):
            continue
        stat = path.stat()
        if path.suffix in (".pt", ".bin", ".safetensors"):
            files[path.name] = {"size_bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}
        else:
            files[path.name] = {"size_bytes": stat.st_size, "sha256": file_sha256(path)}
    return {"files": files, "normalization_key": selected, "indexed_shards": shards,
            "tensor_verification": "presence, byte counts, mtime; full checksums in download manifest"}


def source_identity(project, oft_source, libero_source):
    """Hash code actually used, including uncommitted changes and scene helpers."""
    project, oft_source, libero_source = map(Path, (project, oft_source, libero_source))
    groups = {
        "runner": [project / "scripts/run_oft_clean_eval.py"],
        "oft_eval": sorted((project / "src/vladecoy/oft").glob("*.py")),
        "scene_helper": [project / "vendor/tex3d/openvla/experiments/robot/libero/tex3d_decoy.py"],
        "oft": sorted((oft_source / "prismatic").rglob("*.py")) +
               sorted((oft_source / "experiments/robot").rglob("*.py")),
        "libero": sorted((libero_source / "libero").rglob("*.py")),
    }
    bases = {"runner": project, "oft_eval": project, "scene_helper": project,
             "oft": oft_source, "libero": libero_source}
    return {group: {str(path.relative_to(bases[group])): file_sha256(path) for path in paths}
            for group, paths in groups.items()}


def validate_existing_records(records, identity):
    """Resume never silently accepts duplicates, foreign episodes, or bad statuses."""
    paired = identity.get("evaluation_mode") == "fixed_texture_pair"
    conditions = ("clean_decoy", "fixed_texture") if paired else ("original_clean",)
    allowed = {(task, init, condition) for task in identity["task_ids"]
               for init in identity["init_indices"] for condition in conditions}
    seen = set()
    for row in records:
        if any(type(row.get(name)) is not int for name in ("task_id", "init_index", "seed", "environment_seed")):
            raise ValueError("Episode IDs and seeds must be integers")
        key = (row["task_id"], row["init_index"], row.get("condition", "original_clean"))
        if key not in allowed or key in seen:
            raise ValueError(f"Unexpected or duplicate recorded episode: {key}")
        if row.get("suite", identity["suite"]) != identity["suite"]:
            raise ValueError("Recorded suite differs from run identity")
        if row.get("status") not in ("success", "failure", "error"):
            raise ValueError("Invalid recorded episode status")
        if row.get("success") is not (row["status"] == "success"):
            raise ValueError("Recorded success flag disagrees with status")
        errors = row.get("errors")
        if not isinstance(errors, list) or any(not isinstance(error, str) or not error for error in errors):
            raise ValueError("Episode errors must be a list of nonempty strings")
        if bool(errors) != (row["status"] == "error"):
            raise ValueError("An error episode must have errors; task outcomes must not have errors")
        if row.get("seed") != identity["seed"] or row.get("environment_seed") != 0:
            raise ValueError("Recorded seeds differ from run configuration")
        seen.add(key)
    return seen
