#!/usr/bin/env python3
"""Finalize an orphaned host launcher only after its formal child completed."""

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
REPRODUCTION = ROOT / "vendor/tex3d/reproduction"
sys.path.insert(0, str(REPRODUCTION))
import run_exact_conda as historical  # noqa: E402


def read(path):
    return json.loads(path.read_text())


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save(path, value):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def main():
    output = ROOT / "outputs/runs/spatial_full_seed_graphics_20261217"
    status_file = output / "status.json"
    original = read(status_file)
    if original.get("status") != "running" or original.get("stage") != "formal":
        raise RuntimeError("Expected an orphaned formal-phase host status")
    if Path(f"/proc/{original['pid']}").exists():
        raise RuntimeError("Host launcher is still alive; refusing to finalize it")
    preflight = read(output / "preflight.json")
    smoke = read(output / "smoke/status.json")
    formal = read(output / "formal/status.json")
    training = formal["stages"]["attack_composite"]["training"]
    if (preflight.get("passed") is not True or smoke.get("status") != "complete"
            or smoke.get("smoke_passed") is not True or formal.get("status") != "complete"
            or formal.get("phase") != "formal" or training.get("status") != "complete"
            or training.get("completed_iters") != 5000
            or any(formal["stages"][name].get("status") != "complete"
                   for name in ("clean", "attack_composite", "attack_native"))):
        raise RuntimeError("Orphaned child did not complete the frozen Spatial seed protocol")
    bundle = ROOT / "assets/conda_docker_exact_v1"
    historical.verify_bundle(bundle)
    reference_dir = historical.project_path(historical.REFERENCE)
    reference_status = read(reference_dir / "formal/status.json")
    if (formal.get("source_hashes") != reference_status.get("source_hashes")
            or formal.get("config_sha256") != reference_status.get("config_sha256")):
        raise RuntimeError("Completed child differs from frozen Docker source or protocol")
    actual = read(output / "formal/results.json")
    reference_results_file = reference_dir / "formal/results.json"
    if reference_results_file.is_file():
        reference = read(reference_results_file)
        for mode in ("composite", "native"):
            for group in ("seen_0_9", "unseen_10_49", "all_0_49"):
                if actual[mode][group]["count"] != reference[mode][group]["count"]:
                    raise RuntimeError("Completed child has different evaluation coverage")
        comparison = {mode: {group: {key: dict(conda=actual[mode][group][key],
                                               docker=reference[mode][group][key])
                                     for key in ("clean_task_failure_rate", "attack_task_failure_rate",
                                                 "conditional_ASR")}
                             for group in ("seen_0_9", "unseen_10_49", "all_0_49")}
                      for mode in ("composite", "native")}
        report = dict(execution="host_conda", status="compared",
                      source_and_protocol_identical=True, rendering_fixes=False,
                      metrics=comparison, host_recovered_after_child_completion=True)
    else:
        report = dict(execution="host_conda", status="reference_metrics_unavailable",
                      source_and_protocol_identical=True, rendering_fixes=False,
                      actual_results="formal/results.json",
                      missing_reference=str(reference_results_file),
                      host_recovered_after_child_completion=True)
    report["caveats"] = [
        "Same seed does not guarantee identical floating-point GPU optimization",
        "Host system/compiler differences are recorded in preflight.json",
        "Legacy composite occlusion and shared-asset behavior deliberately retained",
    ]
    save(output / "comparison.json", report)
    recovery = {
        "status": "verified_orphaned_child", "host_pid": original["pid"],
        "host_status_sha256_before": sha256(status_file),
        "formal_status_sha256": sha256(output / "formal/status.json"),
        "formal_results_sha256": sha256(output / "formal/results.json"),
        "formal_training_updates": 5000,
        "host_exit_code": None,
        "reason": "The host launcher stopped while the isolated formal child continued to completion",
        "verified_at": datetime.now(timezone.utc).isoformat(),
    }
    save(output / "host_recovery.json", recovery)
    original["phases"]["formal"].update(
        status="complete", progress=formal, exit_code=None,
        completion_source="verified_orphaned_child", finished_unix=formal.get("heartbeat_unix"))
    original.update(status="complete", stage="complete", results="formal/results.json",
                    comparison="comparison.json", recovery="host_recovery.json",
                    elapsed_seconds=time.time() - original["started_unix"],
                    heartbeat_unix=time.time())
    save(status_file, original)
    command = [str(ROOT / "environment/conda_envs/tex3d-docker-v6/bin/python"), "-B",
               str(ROOT / "tools/export_spatial_seed.py"),
               "--stage", str(output), "--output", str(output)]
    subprocess.run(command, cwd=ROOT, check=True)
    proof = read(output / "validation.json")
    if proof.get("passed") is not True or proof.get("optimizer_updates") != 5000:
        raise RuntimeError("Native seed export did not validate")
    sidecar = output.with_name(output.name + ".host_override.json")
    host_override = read(sidecar)
    host_override.update(status="complete", recovered_after_host_exit=True,
                         recovery="host_recovery.json",
                         final_texture_sha256=sha256(output / "final_texture.npy"),
                         finished_at=datetime.now(timezone.utc).isoformat())
    save(sidecar, host_override)
    save(output / "host_override.json", host_override)
    print(json.dumps({"status": "complete", "seed": str(output / "final_texture.npy"),
                      "validation": str(output / "validation.json")}, indent=2))


if __name__ == "__main__":
    main()
