#!/usr/bin/env python3
"""Run the frozen Spatial seed payload with a graphics-only GPU 1 allowance.

The immutable 5000-update protocol and its numerical source are unchanged.
Only the host admission threshold and CUDA compilation target are adjusted
for this RTX A6000 desktop; both adjustments are recorded alongside the run.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
REPRODUCTION = ROOT / "vendor/tex3d/reproduction"
sys.path.insert(0, str(REPRODUCTION))
import run_exact_conda as historical  # noqa: E402


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def graphics_only_guard():
    row = subprocess.check_output(
        ["nvidia-smi", "-i", "1", "--query-gpu=uuid,memory.used,utilization.gpu",
         "--format=csv,noheader,nounits"], text=True).strip().split(",")
    uuid, used, utilization = [value.strip() for value in row]
    compute_pids = subprocess.check_output(
        ["nvidia-smi", "-i", "1", "--query-compute-apps=pid",
         "--format=csv,noheader,nounits"], text=True).strip()
    if int(used) >= 4096 or int(utilization) >= 10 or compute_pids:
        raise RuntimeError("GPU 1 needs <4 GiB display memory, <10% utilization and no compute process")
    return uuid


original_environment = historical.environment


def a6000_environment(bundle, prefix):
    env = original_environment(bundle, prefix)
    env["TORCH_CUDA_ARCH_LIST"] = "8.6"
    return env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = (ROOT / args.output).resolve()
    if not output.is_relative_to(ROOT / "outputs/runs") or output.exists():
        parser.error("Output must be a new directory under outputs/runs")
    record = {
        "schema": 1, "reason": "GPU 1 desktop graphics use 0.7-1.5 GiB without a compute process",
        "frozen_training_protocol": "5000 updates, GPU 1, original object, epsilon 128/255",
        "frozen_numerical_source_modified": False,
        "admission": "<4 GiB used, <10% utilization, no compute-app PID; physical GPU 1",
        "cuda_arch_override": "8.6 for RTX A6000",
        "historical_launcher_sha256": sha256(REPRODUCTION / "run_exact_conda.py"),
        "wrapper_sha256": sha256(__file__),
        "started_at": datetime.now(timezone.utc).isoformat(),
    }
    sidecar = output.with_name(output.name + ".host_override.json")
    sidecar.write_text(json.dumps(record, indent=2) + "\n")
    historical.gpu_guard = graphics_only_guard
    historical.environment = a6000_environment
    sys.argv = [str(REPRODUCTION / "run_exact_conda.py"),
                "--bundle", str(ROOT / "assets/conda_docker_exact_v1"),
                "--prefix", str(ROOT / "environment/conda_envs/tex3d-docker-v6"),
                "--output", str(output)]
    historical.main()
    subprocess.run([str(ROOT / "environment/conda_envs/tex3d-docker-v6/bin/python"),
                    "-B", str(ROOT / "tools/export_spatial_seed.py"),
                    "--stage", str(output), "--output", str(output)],
                   cwd=ROOT, check=True)
    record.update(status="complete", finished_at=datetime.now(timezone.utc).isoformat(),
                  final_texture_sha256=sha256(output / "final_texture.npy"))
    sidecar.write_text(json.dumps(record, indent=2) + "\n")
    (output / "host_override.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main()
