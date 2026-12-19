"""Exact-environment worker; GPU admission precedes any torch import."""
import json
import os
from pathlib import Path
import runpy
import sys

from .config import HORIZONS
from .engine import helpers, save, sha256
from .layout import Project


def main(plan_path):
    path = Path(plan_path).resolve()
    stage = path.parent
    record = json.loads(path.read_text())
    project = Project.discover(os.environ["DECOY_ATTACK_ROOT"])
    base = helpers(project)
    cpus = record["request"].get("cpus")
    if cpus:
        os.sched_setaffinity(0, cpus)
    import decoy_gpu_admission as admission
    proof = admission.admit_gpu(record["physical_gpu"], allow_shared=False,
                                expected_uuid=record["parent_admission"]["gpu_uuid"])
    save(stage / "worker_admission.json", {"passed": True, "observation": proof})
    source_file = stage / "source_hashes.json"
    if sha256(source_file) != record["source_manifest_sha256"]:
        raise ValueError("Source manifest changed before worker launch")
    for name, expected in json.loads(source_file.read_text()).items():
        if sha256(stage / "source" / name) != expected:
            raise ValueError(f"Snapshot changed: {name}")
    texture = project.path(record["texture"]) if record["texture"] else None
    if texture and sha256(texture) != record["input_sha256"]:
        raise ValueError("Input texture changed before worker launch")
    base.exact.verify_bundle(project.bundle)
    save(stage / "environment.json", base.runtime_report(project.bundle, project.path(record["python"]).parent.parent.resolve()))
    command = record["command"]
    sys.argv = command[2:]
    # The historical bootstrap reserves CUDA before importing the engine.
    import torch
    torch.empty(1, device="cuda")
    capability = torch.cuda.get_device_capability()
    os.environ["TORCH_CUDA_ARCH_LIST"] = f"{capability[0]}.{capability[1]}"
    save(stage / "worker_cuda.json", {"compute_capability": list(capability),
                                     "torch_cuda_arch_list": os.environ["TORCH_CUDA_ARCH_LIST"]})
    runpy.run_path(sys.argv[0], run_name="__main__")
    summary = json.loads((stage / "summary.json").read_text())
    expected_updates = record["optimizer_updates"]
    if summary.get("status") != "complete":
        raise ValueError("Engine did not produce a complete summary")
    if expected_updates:
        base.validate_training(stage, summary, expected_updates)
        if summary.get("total_episodes") != 0 or not (stage / "final_texture.npy").is_file():
            raise ValueError("Training must finish its texture with no test-based selection")
    else:
        import numpy as np
        if summary.get("completed_updates", 0) != 0:
            raise ValueError("Evaluation unexpectedly performed optimization")
        rows = summary.get("episodes", [])
        states = record["request"]["states"]
        if len(rows) != len(states) or [row.get("state_id") for row in rows] != states:
            raise ValueError("Evaluation initial-state panel is missing, reordered or duplicated")
        horizon = HORIZONS[record["request"]["suite"]]
        for row in rows:
            if (row.get("complete") is not True or type(row.get("success")) is not bool
                    or type(row.get("policy_steps")) is not int or not 1 <= row["policy_steps"] <= horizon
                    or (not row["success"] and row["policy_steps"] != horizon)):
                raise ValueError("Incomplete rollout cannot be counted as failure")
            for key in ("benchmark_initial_state_sha256", "initial_state_sha256", "initial_full_state_sha256"):
                if not isinstance(row.get(key), str) or len(row[key]) != 64:
                    raise ValueError("Rollout is missing physical-state provenance")
        if texture:
            import hashlib
            array = np.ascontiguousarray(np.load(texture, allow_pickle=False))
            h = hashlib.sha256(f"{array.dtype.str}:{array.shape}:".encode())
            h.update(memoryview(array).cast("B"))
            if summary.get("texture_sha256") != h.hexdigest():
                raise ValueError("Evaluated atlas differs from the explicitly supplied texture")
    save(stage / "validation.json", {"passed": True, "optimizer_updates": expected_updates,
         "evaluation_episodes": record["evaluation_episodes"], "summary_sha256": sha256(stage / "summary.json"),
         "source_manifest_sha256": sha256(source_file), "validation_scope": "completion, update continuity, native texture and state provenance; paired ASR requires matched control"})


if __name__ == "__main__":
    main(sys.argv[1])

