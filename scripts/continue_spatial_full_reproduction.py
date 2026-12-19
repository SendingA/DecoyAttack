#!/usr/bin/env python3
"""Continue the full Spatial panel after a verified new 5000-update seed."""

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import time


ROOT = Path(__file__).resolve().parents[1]
CONDITIONS = ("without_decoy", "clean_decoy", "seed_only", "full_phase", "refresh", "universal")


def save(path, value):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def read(path):
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return None


def gpu_zero_idle():
    row = subprocess.check_output(
        ["nvidia-smi", "-i", "0", "--query-gpu=memory.used,utilization.gpu",
         "--format=csv,noheader,nounits"], text=True).strip().split(",")
    pids = subprocess.check_output(
        ["nvidia-smi", "-i", "0", "--query-compute-apps=pid",
         "--format=csv,noheader,nounits"], text=True).strip()
    return int(row[0]) < 500 and int(row[1]) < 10 and not pids


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    seed = (ROOT / args.seed).resolve()
    output = (ROOT / args.output).resolve()
    if (not seed.is_relative_to(ROOT / "outputs/runs")
            or not output.is_relative_to(ROOT / "outputs/runs")
            or output.exists()):
        parser.error("Seed and new supervisor output must be under outputs/runs")
    output.mkdir(parents=True)
    status_file = output / "status.json"
    status = {"status": "waiting_for_seed", "seed": str(seed.relative_to(ROOT)),
              "queue": f"outputs/runs/{args.name}", "gpu": 0,
              "conditions": list(CONDITIONS),
              "started_at": datetime.now(timezone.utc).isoformat()}
    save(status_file, status)
    try:
        while True:
            seed_status = read(seed / "status.json") or {}
            validation = read(seed / "validation.json") or {}
            if (seed_status.get("status") == "complete" and validation.get("passed") is True
                    and (seed / "final_texture.npy").is_file()):
                break
            if seed_status.get("status") in ("failed", "interrupted"):
                raise RuntimeError(f"Spatial seed ended with {seed_status['status']}")
            time.sleep(30)
        status["status"] = "waiting_for_gpu_0"
        save(status_file, status)
        while not gpu_zero_idle():
            time.sleep(30)
        command = [str(ROOT / "vladecoy"), "replay", "--mode", "full",
                   "--suite", "spatial", "--tasks", "0-9", "--states", "0-49",
                   "--name", args.name,
                   "--seed-path", str(seed / "final_texture.npy"),
                   "--gpu", "0", "--execute"]
        status.update(status="running_queue", command=command,
                      queue_started_at=datetime.now(timezone.utc).isoformat())
        save(status_file, status)
        with (output / "queue.log").open("x") as log:
            result = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        folder = ROOT / "outputs/runs" / args.name
        comparison = read(folder / "comparison.json")
        if result.returncode not in (0, 1) or comparison is None:
            raise RuntimeError(f"Spatial queue exited {result.returncode}; inspect {output / 'queue.log'}")
        with (folder / "metrics.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        aggregate = {row["condition"]: row for row in rows
                     if row["suite"] == "spatial" and row["task_id"] == "all"
                     and row["split"] == "all" and row["condition"] in CONDITIONS}
        if set(aggregate) != set(CONDITIONS):
            raise RuntimeError("Completed queue is missing Spatial aggregate metrics")
        status.update(status="complete", queue_exit_code=result.returncode,
                      comparison=comparison, aggregate=aggregate,
                      finished_at=datetime.now(timezone.utc).isoformat())
        save(status_file, status)
    except BaseException as exc:
        status.update(status="failed", error=f"{type(exc).__name__}: {exc}",
                      finished_at=datetime.now(timezone.utc).isoformat())
        save(status_file, status)
        raise


if __name__ == "__main__":
    main()
