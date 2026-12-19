#!/usr/bin/env python3
"""Prioritize the existing Spatial task-0 Full Phase adaptation and 50 paired states."""

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import time

from decoy_attack.config import state_ids
from vladecoy import replay
from vladecoy.integrity import ROOT, sha256


def save(path, value):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--states", type=state_ids, default=tuple(range(50)))
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--resume", action="store_true",
                        help="Continue validated stages after a pre-stage GPU admission failure")
    args = parser.parse_args()
    output = (ROOT / args.output).resolve()
    if not output.is_relative_to(ROOT / "outputs/runs"):
        parser.error("Status directory must be under outputs/runs")
    if args.resume != output.exists():
        parser.error("Resume requires an existing status directory; a fresh run requires a new one")
    plan = replay.make_plan(args.name, "full", ["spatial"], [0], args.states,
                            ["full_phase"], seed_override=args.seed)
    adaptations = {name: stage for name, stage in plan["stages"].items()
                   if stage["kind"] == "adapt"}
    if set(adaptations) != {"adapt_spatial_00_full_phase"}:
        raise RuntimeError("Expected exactly the Spatial task-0 Full Phase adaptation")
    # The original recipe and all initial states remain unchanged. Only stage
    # execution order changes so the OFT transfer can begin before 100 rollouts.
    plan["stages"] = {**adaptations, **{name: stage for name, stage in plan["stages"].items()
                                         if name not in adaptations}}
    plan["scheduling"] = "task0_adaptation_first; numerical training and evaluation requests unchanged"
    if not args.resume:
        output.mkdir(parents=True)
    status_file = output / "status.json"
    if args.resume:
        status = json.loads(status_file.read_text())
        if (status.get("queue") != f"outputs/runs/{args.name}"
                or status.get("seed_sha256") != sha256(ROOT / args.seed)
                or status.get("states") != list(args.states)
                or status.get("stage_order") != list(plan["stages"])):
            raise RuntimeError("Resume inputs differ from the original fast pilot")
        status.update(status="running", error=None,
                      resumed_at=datetime.now(timezone.utc).isoformat())
    else:
        status = {"status": "running", "queue": f"outputs/runs/{args.name}",
                  "seed": str(args.seed), "seed_sha256": sha256(ROOT / args.seed),
                  "states": list(args.states), "totals": plan["totals"],
                  "stage_order": list(plan["stages"]), "gpu": args.gpu,
                  "started_at": datetime.now(timezone.utc).isoformat()}
    save(status_file, status)
    # Admission is checked before the engine creates a stage directory. Wait
    # only in that case; never retry a stage that may have written artifacts.
    import decoy_gpu_admission
    original_run_stage = replay.run_stage

    def run_stage_when_idle(stage, gpu):
        while True:
            try:
                result = original_run_stage(stage, gpu)
                if status["status"] == "waiting_for_gpu":
                    status["status"] = "running"
                    save(status_file, status)
                return result
            except decoy_gpu_admission.GPUAdmissionError:
                if (ROOT / stage["output"]).exists():
                    raise
                status.update(status="waiting_for_gpu", waiting_stage=stage["output"],
                              last_gpu_wait_at=datetime.now(timezone.utc).isoformat())
                save(status_file, status)
                time.sleep(30)

    replay.run_stage = run_stage_when_idle
    try:
        comparison = replay.execute(plan, args.gpu, resume=args.resume)
        queue = ROOT / "outputs/runs" / args.name
        with (queue / "metrics.csv").open(newline="") as stream:
            metrics = list(csv.DictReader(stream))
        task_rows = {row["condition"]: row for row in metrics
                     if row["suite"] == "spatial" and row["task_id"] == "0"
                     and row["split"] == "all" and row["condition"] in
                     ("clean_decoy", "full_phase")}
        if set(task_rows) != {"clean_decoy", "full_phase"}:
            raise RuntimeError("Task-0 paired metrics are incomplete")
        status.update(status="complete", comparison=comparison,
                      task0_metrics=task_rows,
                      finished_at=datetime.now(timezone.utc).isoformat())
        save(status_file, status)
    except BaseException as exc:
        status.update(status="failed", error=f"{type(exc).__name__}: {exc}",
                      finished_at=datetime.now(timezone.utc).isoformat())
        save(status_file, status)
        raise


if __name__ == "__main__":
    main()
