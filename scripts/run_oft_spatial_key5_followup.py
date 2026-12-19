#!/usr/bin/env python3
"""Check fivefold keyframe weighting on the verified Spatial OpenVLA transfer."""

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "outputs/runs"
SOURCE = RUNS / "spatial_task0_fullphase50_fast_20261218/adapt_spatial_00_full_phase"
OUTPUT = RUNS / "oft_spatial_key5_followup_supervisor_20261218"
TRAIN = RUNS / "oft_spatial0_openvla_transfer_key5_20261218"
EVAL = RUNS / "oft_spatial0_openvla_transfer_key5_eval50_20261218"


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


def gpu_available():
    values = subprocess.check_output(
        ["nvidia-smi", "-i", "1", "--query-gpu=memory.free,utilization.gpu",
         "--format=csv,noheader,nounits"], text=True).strip().split(",")
    pids = subprocess.check_output(
        ["nvidia-smi", "-i", "1", "--query-compute-apps=pid",
         "--format=csv,noheader,nounits"], text=True).strip()
    return int(values[0]) >= 32768 and int(values[1]) < 10 and not pids


def run(command, log):
    with log.open("x") as stream:
        child = subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
    if child.returncode:
        raise RuntimeError(f"Command exited {child.returncode}; inspect {log}")


def main():
    if OUTPUT.exists() or TRAIN.exists() or EVAL.exists():
        raise FileExistsError("Keyframe-weight follow-up needs fresh output directories")
    proof = read(SOURCE / "validation.json")
    summary = read(SOURCE / "summary.json")
    if (proof.get("passed") is not True or proof.get("optimizer_updates") != 100
            or summary.get("status") != "complete" or summary.get("completed_updates") != 100
            or sha256(SOURCE / "summary.json") != proof.get("summary_sha256")):
        raise RuntimeError("Source Spatial OpenVLA adaptation is not validated")
    source_hashes = {name: sha256(SOURCE / name) for name in
                     ("seed_texture.npy", "final_noise.npy", "final_texture.npy")}
    OUTPUT.mkdir(parents=True)
    status_file = OUTPUT / "status.json"
    status = {"status": "waiting_for_gpu_1", "source": str(SOURCE.relative_to(ROOT)),
              "source_sha256": source_hashes, "keyframe_weight": 5,
              "alpha_action": 1, "alpha_feature": 10,
              "train": str(TRAIN.relative_to(ROOT)), "eval": str(EVAL.relative_to(ROOT)),
              "started_at": datetime.now(timezone.utc).isoformat()}
    save(status_file, status)
    try:
        while not gpu_available():
            time.sleep(30)
        command = [sys.executable, "-B", "scripts/train_oft_decoy.py", "--suite", "spatial",
                   "--task", "0", "--train-states", "0-29", "--iterations", "300",
                   "--batch-size", "4", "--sampling-mode", "full_phase", "--phase-bins", "4",
                   "--max-frames-per-state", "16", "--keyframe-weight", "5",
                   "--init-seed-texture", str(SOURCE / "seed_texture.npy"),
                   "--init-noise", str(SOURCE / "final_noise.npy"),
                   "--gpu", "1", "--allow-shared-gpu", "--output", str(TRAIN)]
        status.update(status="training", train_command=command,
                      train_started_at=datetime.now(timezone.utc).isoformat())
        save(status_file, status)
        run(command, OUTPUT / "train.log")
        trained, manifest, sampling = (read(TRAIN / file) for file in
                                       ("summary.json", "manifest.json", "sampling.json"))
        if (trained.get("status") != "complete" or trained.get("completed_updates") != 300
                or manifest.get("initialization", {}).get("native_texture_matches_source") is not True
                or sampling.get("pooled_phases") != [0, 1, 2, 3]):
            raise RuntimeError("Fivefold Full Phase training did not validate")
        status.update(status="waiting_for_gpu_1_eval", train_summary=trained)
        save(status_file, status)
        while not gpu_available():
            time.sleep(30)
        command = [str(ROOT / "vladecoy"), "oft", "paired", "--suite", "spatial",
                   "--tasks", "0", "--states", "0-49", "--name", EVAL.name,
                   "--fixed-texture", str(TRAIN / "final_texture.png"),
                   "--gpu", "1", "--allow-shared-gpu", "--execute"]
        status.update(status="evaluating", eval_command=command,
                      eval_started_at=datetime.now(timezone.utc).isoformat())
        save(status_file, status)
        run(command, OUTPUT / "eval.log")
        paired = read(EVAL / "libero_spatial/paired_results/summary.json")
        if paired.get("status") != "complete" or paired.get("completed_pairs") != 50:
            raise RuntimeError("Fivefold Full Phase 50-pair evaluation incomplete")
        status.update(status="complete", transitions=paired["suites"][0]["transitions"],
                      conditions=paired["suites"][0]["conditions"],
                      finished_at=datetime.now(timezone.utc).isoformat())
        save(status_file, status)
    except BaseException as exc:
        status.update(status="failed", error=f"{type(exc).__name__}: {exc}",
                      finished_at=datetime.now(timezone.utc).isoformat())
        save(status_file, status)
        raise


if __name__ == "__main__":
    main()
