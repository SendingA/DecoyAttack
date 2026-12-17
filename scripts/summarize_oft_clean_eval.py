#!/usr/bin/env python3
"""Validate normal OFT workers for one LIBERO suite and an explicit evaluation grid."""

import argparse
import csv
from datetime import datetime, timezone
import json
import os
import sys
from pathlib import Path
from urllib.parse import quote


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from decoy_attack.config import state_ids
from vladecoy.oft.suites import SUITES


def project_path(value):
    path = Path(value).expanduser()
    return (path if path.is_absolute() else PROJECT_ROOT / path).resolve()


def rel(path, base):
    return os.path.relpath(path, base)


def common_config(manifest, worker):
    identity = manifest["identity"]
    if (identity["suite"] not in SUITES or manifest.get("texture_perturbation") is not False
            or identity.get("evaluation_mode", "original_clean") != "original_clean"):
        raise ValueError("Select normal OFT runs from one supported LIBERO suite")
    result = {name: identity[name] for name in ("suite", "seed", "oft_revision", "libero_revision")}
    if not result["oft_revision"] or not result["libero_revision"]:
        raise ValueError("Missing source revision")
    for key in ("checkpoint", "oft_source", "libero_source"):
        value = identity[key] if key == "checkpoint" else manifest[key]
        result[key] = str((worker / value).resolve())
    for key in ("environment_seed", "tensorflow_gpu_disabled", "checkpoint_config_sha256_before_loading", "checkpoint_files"):
        result[key] = manifest[key]
    # Legacy workers predate these extra fingerprints. Do not mix their
    # evidence with workers carrying a different model or runtime identity.
    for key in ("checkpoint_identity", "source_identity"):
        if key in identity:
            result[key] = identity[key]
    result["runner_sha256"] = manifest.get("runner_sha256")
    config = manifest.get("config")
    if config is not None:
        if config.get("task_suite_name", identity["suite"]) != identity["suite"]:
            raise ValueError("Policy suite differs from worker identity")
        config = {key: value for key, value in config.items()
                  if key not in ("pretrained_checkpoint", "local_log_dir", "num_trials_per_task")}
    return result, config


def metrics(records, expected):
    successes = sum(row["status"] == "success" for row in records)
    errors = sum(row["status"] == "error" for row in records)
    attempted = len(records)
    completed = attempted - errors
    return {"expected": expected, "attempted": attempted, "completed": completed,
            "successes": successes, "task_failures": attempted - errors - successes,
            "errors": errors, "missing": expected - attempted,
            "success_rate_all_attempted": successes / attempted if attempted else None,
            "success_rate_completed": successes / completed if completed else None}


def collect(workers, output, task_ids=range(10), init_indices=range(5)):
    task_ids, init_indices = state_ids(task_ids), state_ids(init_indices)
    if max(task_ids) > 9:
        raise ValueError("Task IDs must be in 0..9")
    expected = {(task, init) for task in task_ids for init in init_indices}
    workers = [Path(worker).resolve() for worker in workers]
    if not workers:
        raise ValueError("Select at least one worker")
    if len(set(workers)) != len(workers):
        raise ValueError("Duplicate worker directory")
    records, pending, summaries, seen = [], [], [], set()
    reference, reference_config = None, None
    task_provenance = {}
    for worker in workers:
        manifest = json.loads((worker / "manifest.json").read_text())
        common, config = common_config(manifest, worker)
        if reference is None:
            reference = common
        elif common != reference:
            raise ValueError(f"Worker configuration/model/source mismatch: {worker.name}")
        if config is None or manifest.get("model_loaded") is not True:
            pending.append(f"{worker.name}: model configuration is not yet recorded as loaded")
        elif reference_config is None:
            reference_config = config
        elif reference_config != config:
            raise ValueError(f"Policy configuration mismatch: {worker.name}")
        identity = manifest["identity"]
        if not all(isinstance(identity[key], list) for key in ("task_ids", "init_indices")):
            raise ValueError("Expected lists of task and initial-state IDs")
        declared = {(task, init) for task in state_ids(identity["task_ids"])
                    for init in state_ids(identity["init_indices"])}
        if not declared or not declared <= expected:
            raise ValueError(f"Unexpected task/init IDs declared by {worker.name}")
        episode_path = worker / "episodes.jsonl"
        worker_count = 0
        lines = episode_path.read_text().splitlines() if episode_path.exists() else []
        for line_number, line in enumerate(lines, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            key = (row["task_id"], row["init_index"])
            if row.get("suite", identity["suite"]) != identity["suite"] or row.get("condition", "original_clean") != "original_clean":
                raise ValueError(f"Unexpected suite or condition for {key}")
            if any(type(value) is not int for value in key) or key not in expected or key not in declared:
                raise ValueError(f"Unexpected episode {key} at {worker.name}:{line_number}")
            if key in seen:
                raise ValueError(f"Duplicate episode {key}")
            if row["status"] not in ("success", "failure", "error"):
                raise ValueError(f"Unknown episode status for {key}")
            if row.get("success") is not (row["status"] == "success"):
                raise ValueError(f"Success flag disagrees with status for {key}")
            if row["status"] == "error" and not row.get("errors"):
                raise ValueError(f"Missing error description for {key}")
            if row.get("errors") and row["status"] != "error":
                raise ValueError(f"Runtime error hidden as ordinary outcome for {key}")
            if row.get("seed") != identity["seed"] or row.get("environment_seed") != manifest["environment_seed"]:
                raise ValueError(f"Episode seed disagrees with manifest for {key}")
            provenance = (row.get("task_name"), row.get("bddl_sha256"))
            if key[0] in task_provenance and task_provenance[key[0]] != provenance:
                raise ValueError(f"Task scene/name mismatch for task {key[0]}")
            task_provenance[key[0]] = provenance
            row = dict(row, worker=rel(worker, output))
            for artifact in ("trace", "first_frame"):
                if row.get(artifact):
                    path = (worker / row[artifact]).resolve()
                    if not path.is_relative_to(worker):
                        raise ValueError(f"Artifact path escapes worker directory for {key}")
                    row[artifact] = rel(path, output)
            if row.get("video"):
                video = (worker / row["video"]).resolve()
                if not video.is_relative_to(worker):
                    raise ValueError(f"Video path escapes worker directory for {key}")
                row["video"] = rel(video, output)
                if not video.is_file() or video.stat().st_size == 0:
                    row["artifact_error"] = "Recorded video is missing or empty"
            elif row["status"] != "error":
                row["artifact_error"] = "Completed episode has no video"
            seen.add(key)
            records.append(row)
            worker_count += 1
        worker_summary_path = worker / "summary.json"
        worker_summary = json.loads(worker_summary_path.read_text()) if worker_summary_path.exists() else {}
        if "fatal_error" in worker_summary:
            pending.append(f"{worker.name}: {worker_summary['fatal_error']}")
        if worker_summary.get("shared_checkpoint_config_unchanged") is False:
            raise ValueError(f"Shared checkpoint configuration changed in worker {worker.name}")
        summaries.append({"worker": rel(worker, output), "recorded_episodes": worker_count,
                          "declared_episodes": len(declared), "manifest": rel(worker / "manifest.json", output)})
    records.sort(key=lambda row: (row["task_id"], row["init_index"]))
    total = metrics(records, len(expected))
    artifact_errors = sum(bool(row.get("artifact_error")) for row in records)
    status = "incomplete" if seen != expected or pending else (
        "completed_with_errors" if total["errors"] else
        "completed_with_artifact_errors" if artifact_errors else "complete")
    for key in ("checkpoint", "oft_source", "libero_source"):
        reference[key] = rel(reference[key], output)
    return {"generated_at": datetime.now(timezone.utc).isoformat(), "status": status,
            "scope": f"Normal {reference['suite']} simulation, {len(task_ids)} tasks x {len(init_indices)} initial states",
            "task_ids": list(task_ids), "init_indices": list(init_indices),
            "path_base": "summary output directory",
            "source_path_semantics": "Model and dependency paths are historical manifest references, not verified local resources.",
            "total": total, "artifact_errors": artifact_errors,
            "missing_episodes": [{"task_id": task, "init_index": init} for task, init in sorted(expected - seen)],
            "pending": pending, "configuration": reference, "policy_config": reference_config,
            "workers": summaries, "episodes": records,
            "per_task": [{"task_id": task, **metrics([row for row in records if row["task_id"] == task], len(init_indices))}
                         for task in task_ids]}


def percentage(value):
    return "—" if value is None else f"{100 * value:.1f}%"


def write_outputs(report, output):
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    fields = ["task_id", "expected", "attempted", "completed", "successes", "task_failures", "errors", "missing",
              "success_rate_all_attempted", "success_rate_completed"]
    with (output / "per_task.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(report.get("per_task", []))
    if report["status"] == "invalid":
        text = f"# OFT 正常闭环评测\n\n汇总未通过校验。{report['validation_error']}\n"
    else:
        total = report["total"]
        suite = report["configuration"]["suite"]
        text = ("# OFT 正常闭环评测\n\n"
                f"**{report['status']}**。{suite} 计划评估 {len(report['task_ids'])} 个任务，每个任务 "
                f"{len(report['init_indices'])} 个初态。\n\n"
                f"已记录 {total['attempted']}/{total['expected']} 回合，成功 {total['successes']}，"
                f"任务失败 {total['task_failures']}，运行错误 {total['errors']}，视频错误 {report['artifact_errors']}。"
                f"按已尝试回合计算的成功率为 {percentage(total['success_rate_all_attempted'])}，"
                f"按无运行错误回合计算为 {percentage(total['success_rate_completed'])}。\n\n"
                "结果仅涵盖所选任务和初态。\n\n"
                "| 任务 | 已记录/计划 | 成功 | 任务失败 | 运行错误 |\n| --- | --- | --- | --- | --- |\n")
        for row in report["per_task"]:
            text += (f"| {row['task_id']} | {row['attempted']}/{row['expected']} | {row['successes']} | "
                     f"{row['task_failures']} | {row['errors']} |\n")
        if report["pending"] or report["missing_episodes"]:
            text += f"\n所选网格尚未通过完整性检查，缺失 {len(report['missing_episodes'])} 回合。\n"
            for pending in report["pending"]:
                text += f"\n- {pending}\n"
        text += "\n逐回合配置及结果见 [summary.json](summary.json)，逐任务指标见 [per_task.csv](per_task.csv)。\n\n"
        for row in report["episodes"]:
            if row.get("video"):
                text += f"- Task {row['task_id']}, init {row['init_index']}，{row['status']} [视频]({quote(row['video'], safe='/._-')})\n"
    (output / "report.md").write_text(text)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", nargs="+", required=True)
    parser.add_argument("--output", required=True, help="New, empty report directory")
    parser.add_argument("--task-ids", type=state_ids, default="0-9", help="Expected tasks, default 0-9")
    parser.add_argument("--init-indices", type=state_ids, default="0-4", help="Expected states, default 0-4")
    args = parser.parse_args(argv)
    output = project_path(args.output)
    workers = [project_path(worker) for worker in args.workers]
    if output.is_relative_to(PROJECT_ROOT / "data") or any(output.is_relative_to(worker) for worker in workers):
        parser.error("Use a report directory outside data/ and the selected workers")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error("Select a new, empty output directory")
    try:
        report = collect(workers, output, args.task_ids, args.init_indices)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        report = {"generated_at": datetime.now(timezone.utc).isoformat(), "status": "invalid",
                  "validation_error": type(exc).__name__ + ": " + str(exc)}
    write_outputs(report, output)
    print(json.dumps({"status": report["status"], "output": rel(output, PROJECT_ROOT)}))
    return 0 if report["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
