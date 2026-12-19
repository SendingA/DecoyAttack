#!/usr/bin/env python3
"""Run Spatial task-0 OpenVLA-to-OFT transfer after its verified adaptation."""

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import time


ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "outputs/runs"
QUEUE = RUNS / "spatial_task0_fullphase50_fast_20261218"
SPATIAL_SUPERVISOR = RUNS / "spatial_task0_fast_supervisor_20261218/status.json"
STAGE_NAME = "adapt_spatial_00_full_phase"
STAGE = QUEUE / STAGE_NAME
TRAIN = RUNS / "oft_spatial0_openvla_transfer_fullphase30_fast_20261218"
EVAL = RUNS / "oft_spatial0_openvla_transfer_fullphase30_fast_eval50_20261218"
OUTPUT = RUNS / "spatial_oft_transfer_fast_supervisor_20261218"


def read(path):
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return None


def save(path, value):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def gpu_one_available():
    row = subprocess.check_output([
        "nvidia-smi", "-i", "1", "--query-gpu=memory.free,utilization.gpu",
        "--format=csv,noheader,nounits"], text=True).strip().split(",")
    pids = subprocess.check_output([
        "nvidia-smi", "-i", "1", "--query-compute-apps=pid",
        "--format=csv,noheader,nounits"], text=True).strip()
    return int(row[0]) >= 32768 and int(row[1]) < 10 and not pids


def run(command, log):
    with log.open("x") as stream:
        result = subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"Command exited {result.returncode}; inspect {log}")


def main():
    if OUTPUT.exists() or TRAIN.exists() or EVAL.exists():
        raise FileExistsError("Use fresh transfer supervisor, training and evaluation paths")
    OUTPUT.mkdir(parents=True)
    status_file = OUTPUT / "status.json"
    status = {"status": "waiting_for_openvla_task0", "queue": str(QUEUE.relative_to(ROOT)),
              "stage": STAGE_NAME, "train": str(TRAIN.relative_to(ROOT)),
              "eval": str(EVAL.relative_to(ROOT)), "started_at": datetime.now(timezone.utc).isoformat()}
    save(status_file, status)
    try:
        while True:
            done = read(QUEUE / "completed.json") or {}
            if STAGE_NAME in done:
                proof, summary = read(STAGE / "validation.json"), read(STAGE / "summary.json")
                if (not proof or proof.get("passed") is not True
                        or proof.get("optimizer_updates") != 100
                        or not summary or summary.get("status") != "complete"
                        or summary.get("completed_updates") != 100
                        or sha256(STAGE / "summary.json") != proof.get("summary_sha256")
                        or any(not (STAGE / name).is_file() for name in
                               ("seed_texture.npy", "final_noise.npy", "final_texture.npy"))):
                    raise RuntimeError("OpenVLA task-0 adaptation failed validation")
                status["openvla_source_sha256"] = {
                    name: sha256(STAGE / name) for name in
                    ("seed_texture.npy", "final_noise.npy", "final_texture.npy")}
                break
            supervisor = read(SPATIAL_SUPERVISOR) or {}
            if supervisor.get("status") == "failed":
                raise RuntimeError("Spatial reproduction queue failed before task-0 adaptation")
            time.sleep(30)
        status["status"] = "waiting_for_gpu_1"
        save(status_file, status)
        while not gpu_one_available():
            time.sleep(30)
        command = ["python3", "-B", "scripts/train_oft_decoy.py", "--suite", "spatial",
                   "--task", "0", "--train-states", "0-29", "--iterations", "300",
                   "--batch-size", "4", "--sampling-mode", "full_phase", "--phase-bins", "4",
                   "--max-frames-per-state", "16", "--keyframe-weight", "3",
                   "--init-seed-texture", str(STAGE / "seed_texture.npy"),
                   "--init-noise", str(STAGE / "final_noise.npy"),
                   "--gpu", "1", "--allow-shared-gpu", "--output", str(TRAIN)]
        status.update(status="training", train_command=command,
                      train_started_at=datetime.now(timezone.utc).isoformat())
        save(status_file, status)
        run(command, OUTPUT / "train.log")
        trained = read(TRAIN / "summary.json") or {}
        manifest = read(TRAIN / "manifest.json") or {}
        if (trained.get("status") != "complete" or trained.get("completed_updates") != 300
                or manifest.get("initialization", {}).get("native_texture_matches_source") is not True):
            raise RuntimeError("OFT training or exact OpenVLA texture transfer did not validate")
        status["train_summary"] = trained
        status["status"] = "waiting_for_gpu_1_eval"
        save(status_file, status)
        while not gpu_one_available():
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
        if paired is None:
            raise RuntimeError("OFT 50-pair evaluation has no verified paired summary")
        status.update(status="complete", paired_summary=paired,
                      finished_at=datetime.now(timezone.utc).isoformat())
        save(status_file, status)
    except BaseException as exc:
        status.update(status="failed", error=f"{type(exc).__name__}: {exc}",
                      finished_at=datetime.now(timezone.utc).isoformat())
        save(status_file, status)
        raise


if __name__ == "__main__":
    main()
