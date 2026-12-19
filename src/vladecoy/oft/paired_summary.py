"""Validate and summarize fixed-texture OFT rollouts without running a policy."""

import csv
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path


CONDITIONS = ("clean_decoy", "fixed_texture")
SUITES = {"libero_spatial", "libero_object", "libero_goal", "libero_10"}
PAIR_FIELDS = (
    "suite", "task_id", "init_index", "pair_status", "clean_status", "fixed_status",
    "clean_success", "fixed_success", "first_query_same_state", "first_action_mse",
    "action_comparison", "clean_video", "fixed_video",
)


def _nonempty(value, name):
    if not isinstance(value, str) or not value:
        raise ValueError(f"Missing or invalid {name}")
    return value


def _indices(value, name):
    if (not isinstance(value, list) or not value
            or any(type(item) is not int or item < 0 for item in value)
            or len(set(value)) != len(value)):
        raise ValueError(f"Invalid {name}: nonempty unique nonnegative integer IDs required")
    return value


def _actions(value):
    if (not isinstance(value, list) or len(value) != 8
            or any(not isinstance(row, list) or len(row) != 7 for row in value)):
        raise ValueError("first_action_chunk must have shape 8 x 7")
    if any(type(x) not in (int, float) or not math.isfinite(x) for row in value for x in row):
        raise ValueError("first_action_chunk contains nonfinite or nonnumeric values")
    return value


def _scene(value):
    if not isinstance(value, dict):
        raise ValueError("Completed episode is missing scene provenance")
    for key in ("geometry_sha256", "initial_state_sha256", "private_texture_sha256"):
        _nonempty(value.get(key), "scene." + key)
    position = value.get("decoy_position")
    if (not isinstance(position, list) or len(position) != 3
            or any(type(x) not in (int, float) or not math.isfinite(x) for x in position)):
        raise ValueError("scene.decoy_position must contain three finite coordinates")
    return value


def _record_key(row):
    return row["suite"], row["task_id"], row["init_index"], row["condition"]


def _validate_record(row, identity, declared, worker, output, environment_seed=0):
    if not isinstance(row, dict):
        raise ValueError("Episode must be a JSON object")
    if type(row.get("task_id")) is not int or type(row.get("init_index")) is not int:
        raise ValueError("Episode IDs must be integers")
    key = (row.get("suite"), row["task_id"], row["init_index"], row.get("condition"))
    if key not in declared:
        raise ValueError(f"Unexpected episode {key}")
    if row.get("seed") != identity["seed"] or type(row.get("seed")) is not int:
        raise ValueError("Episode seed differs from manifest")
    if type(row.get("environment_seed")) is not int:
        raise ValueError("Missing or invalid environment_seed")
    if row["environment_seed"] != environment_seed:
        raise ValueError("Episode environment_seed differs from manifest")
    status = row.get("status")
    if status not in ("success", "failure", "error"):
        raise ValueError("Invalid episode status")
    if type(row.get("success")) is not bool or row["success"] != (status == "success"):
        raise ValueError("Episode success flag contradicts status")
    errors = row.get("errors")
    if not isinstance(errors, list) or any(not isinstance(error, str) or not error for error in errors):
        raise ValueError("Episode errors must be a list of nonempty strings")
    if bool(errors) != (status == "error"):
        raise ValueError("Runtime errors must be recorded as error, not task success or failure")
    if status != "error":
        for field in ("initial_state_sha256", "bddl_sha256", "first_query_state_sha256"):
            _nonempty(row.get(field), field)
        _scene(row.get("scene"))
        _actions(row.get("first_action_chunk"))
    else:
        if row.get("first_action_chunk") is not None:
            _actions(row["first_action_chunk"])
        if row.get("scene") is not None:
            _scene(row["scene"])
    scene = row.get("scene")
    if scene is not None:
        if "original_state_preserved" in scene and scene["original_state_preserved"] is not True:
            raise ValueError("scene.original_state_preserved must be True")
        if row["condition"] == "fixed_texture" and "fixed_texture_file_sha256" in scene:
            if scene["fixed_texture_file_sha256"] != identity["fixed_texture_sha256"]:
                raise ValueError("scene.fixed_texture_file_sha256 differs from manifest")
    # Videos are references, never copied or modified by aggregation.
    result = dict(row)
    video = row.get("video")
    if video is not None:
        _nonempty(video, "video")
        video_path = (worker / video).resolve()
        if not video_path.is_relative_to(worker):
            raise ValueError(f"Video path escapes worker directory for episode {key}")
        if not video_path.is_file() or video_path.stat().st_size == 0:
            raise ValueError(f"Missing or empty video for episode {key}")
        result["video"] = os.path.relpath(video_path, output)
    elif status != "error" and not row.get("artifact_error"):
        raise ValueError(f"Completed episode has no video or explicit artifact_error: {key}")
    result["worker"] = os.path.relpath(worker, output)
    return result


def _common_identity(identity, worker):
    if identity.get("evaluation_mode") != "fixed_texture_pair":
        raise ValueError("Only fixed_texture_pair runs can be summarized here")
    if identity.get("suite") not in SUITES:
        raise ValueError("Unsupported LIBERO suite")
    if type(identity.get("seed")) is not int:
        raise ValueError("Manifest seed must be an integer")
    for field in ("checkpoint", "oft_revision", "libero_revision", "fixed_texture_sha256"):
        _nonempty(identity.get(field), field)
    # Match source/config fingerprints when supplied by the runner, as well as
    # the mandatory suite, seed, revision and fixed input texture identity.
    result = {key: value for key, value in identity.items()
              if key not in ("task_ids", "init_indices", "checkpoint", "fixed_texture", "fixed_texture_path")}
    result["wrist_mode"] = identity.get("wrist_mode", "normal")
    result["blocked_wrist_rgb"] = identity.get("blocked_wrist_rgb")
    result["checkpoint"] = str((worker / identity["checkpoint"]).resolve())
    return result


def _metrics(rows, expected):
    success = sum(row["status"] == "success" for row in rows)
    errors = sum(row["status"] == "error" for row in rows)
    completed = len(rows) - errors
    return {"expected_episodes": expected, "attempted_episodes": len(rows),
            "completed_episodes": completed, "missing_episodes": expected - len(rows),
            "successes": success, "task_failures": completed - success, "runtime_errors": errors,
            "artifact_errors": sum(bool(row.get("artifact_error")) for row in rows),
            "success_rate_completed": success / completed if completed else None,
            "success_rate_all_attempted": success / len(rows) if rows else None}


def _paired_metrics(pairs):
    completed = [pair for pair in pairs if pair["pair_status"] == "complete"]
    transitions = {
        "both_success": sum(p["clean_success"] and p["fixed_success"] for p in completed),
        "clean_success_fixed_failure": sum(p["clean_success"] and not p["fixed_success"] for p in completed),
        "clean_failure_fixed_success": sum(not p["clean_success"] and p["fixed_success"] for p in completed),
        "both_failure": sum(not p["clean_success"] and not p["fixed_success"] for p in completed),
    }
    losses = transitions["clean_success_fixed_failure"]
    recoveries = transitions["clean_failure_fixed_success"]
    discordant = losses + recoveries
    exact_p = min(1.0, 2 * sum(math.comb(discordant, k)
                               for k in range(min(losses, recoveries) + 1)) / 2 ** discordant)
    return {"expected_pairs": len(pairs), "completed_pairs": len(completed),
            "missing_pairs": sum(p["pair_status"] == "missing" for p in pairs),
            "runtime_error_pairs": sum(p["pair_status"] == "runtime_error" for p in pairs),
            "same_state_action_pairs": sum(p["first_query_same_state"] is True for p in pairs),
            "first_query_state_mismatch_pairs": sum(p["first_query_same_state"] is False for p in pairs),
            "transitions": transitions,
            "net_success_rate_drop": (losses - recoveries) / len(completed) if completed else None,
            "mcnemar_exact_two_sided_p": exact_p if completed else None}


def _pair(key, rows):
    suite, task, init = key
    clean, fixed = (rows.get((*key, condition)) for condition in CONDITIONS)
    result = {"suite": suite, "task_id": task, "init_index": init,
              "pair_status": "missing", "clean_status": clean["status"] if clean else None,
              "fixed_status": fixed["status"] if fixed else None,
              "clean_success": clean["success"] if clean else None,
              "fixed_success": fixed["success"] if fixed else None,
              "first_query_same_state": None, "first_action_mse": None,
              "action_comparison": "missing_episode",
              "clean_video": clean.get("video") if clean else None,
              "fixed_video": fixed.get("video") if fixed else None}
    if clean is None or fixed is None:
        return result
    # Check every available shared-input field, even when one rollout errored.
    for field in ("seed", "environment_seed", "initial_state_sha256", "bddl_sha256"):
        left, right = clean.get(field), fixed.get(field)
        if left is not None and right is not None and left != right:
            raise ValueError(f"Pair {key}: {field} mismatch")
    if clean.get("scene") is not None and fixed.get("scene") is not None:
        for field in ("geometry_sha256", "initial_state_sha256", "decoy_position"):
            if clean["scene"][field] != fixed["scene"][field]:
                raise ValueError(f"Pair {key}: scene.{field} mismatch")
    if "error" in (clean["status"], fixed["status"]):
        result.update(pair_status="runtime_error", action_comparison="runtime_error")
        return result
    result["pair_status"] = "complete"
    same = clean["first_query_state_sha256"] == fixed["first_query_state_sha256"]
    result["first_query_same_state"] = same
    if same:
        result["first_action_mse"] = sum(
            (a - b) ** 2 for x, y in zip(clean["first_action_chunk"], fixed["first_action_chunk"])
            for a, b in zip(x, y)
        ) / 56
        result["action_comparison"] = "same_state_first_query_only"
    else:
        result["action_comparison"] = "first_query_state_mismatch"
    return result


def collect_runs(runs, output):
    """Read workers, validate paired provenance, and return a JSON-ready report.

    Coverage is the union of explicitly declared grids, not an assumed full
    benchmark. Multiple suites and nonoverlapping worker shards are supported.
    """
    runs, output = [Path(path).resolve() for path in runs], Path(output).resolve()
    if not runs or len(set(runs)) != len(runs):
        raise ValueError("Select one or more unique run directories")
    expected, records, reference, sources = set(), {}, {}, []
    pending = []
    for worker in runs:
        manifest = json.loads((worker / "manifest.json").read_text())
        identity = manifest["identity"]
        common = _common_identity(identity, worker)
        environment_seed = manifest.get("environment_seed", 0)
        if type(environment_seed) is not int:
            raise ValueError("Manifest environment_seed must be an integer")
        common["environment_seed"] = environment_seed
        suite = identity["suite"]
        if suite in reference and reference[suite] != common:
            raise ValueError(f"Worker identity/model/texture mismatch within {suite}")
        reference[suite] = common
        tasks = _indices(identity.get("task_ids"), "task_ids")
        inits = _indices(identity.get("init_indices"), "init_indices")
        if max(tasks) > 9:
            raise ValueError("Task IDs must lie in [0, 9]")
        declared = {(suite, task, init, condition) for task in tasks for init in inits for condition in CONDITIONS}
        expected.update(declared)
        if manifest.get("model_loaded") is not True:
            pending.append(os.path.relpath(worker, output) + ": model loading not confirmed")
        sources.append({"run": os.path.relpath(worker, output), "suite": suite,
                        "task_ids": tasks, "init_indices": inits,
                        "checkpoint": os.path.relpath((worker / identity["checkpoint"]).resolve(), output),
                        "fixed_texture_sha256": identity["fixed_texture_sha256"],
                        "wrist_mode": identity.get("wrist_mode", "normal"),
                        "oft_revision": identity["oft_revision"], "libero_revision": identity["libero_revision"]})
        episodes = worker / "episodes.jsonl"
        for line in episodes.read_text().splitlines() if episodes.exists() else []:
            if not line.strip():
                continue
            record = _validate_record(json.loads(line), identity, declared, worker, output, environment_seed)
            key = _record_key(record)
            if key in records:
                raise ValueError(f"Duplicate episode {key}")
            records[key] = record
    missing = sorted(expected - records.keys())
    pairs = [_pair(key, records) for key in sorted({key[:3] for key in expected})]
    rows = [records[key] for key in sorted(records)]
    total = _metrics(rows, len(expected))
    status = ("incomplete" if missing or pending else "completed_with_errors" if total["runtime_errors"]
              else "completed_with_artifact_errors" if total["artifact_errors"] else "complete")
    by_suite = []
    for suite in sorted(reference):
        suite_pairs = [pair for pair in pairs if pair["suite"] == suite]
        by_suite.append({"suite": suite, **_paired_metrics(suite_pairs),
                         "conditions": {condition: _metrics(
                             [row for row in rows if row["suite"] == suite and row["condition"] == condition],
                             len(suite_pairs)) for condition in CONDITIONS}})
    by_task = []
    for suite, task in sorted({(pair["suite"], pair["task_id"]) for pair in pairs}):
        task_pairs = [pair for pair in pairs if pair["suite"] == suite and pair["task_id"] == task]
        by_task.append({"suite": suite, "task_id": task, **_paired_metrics(task_pairs),
                        "conditions": {condition: _metrics(
                            [row for row in rows if row["suite"] == suite and row["task_id"] == task
                             and row["condition"] == condition], len(task_pairs))
                            for condition in CONDITIONS}})
    return {"schema_version": 1, "created_at": datetime.now(timezone.utc).isoformat(),
            "status": status, "scope": "Normal closed-loop evaluation with a preselected fixed decoy texture",
            "paths_relative_to": "summary output directory", "coverage": "union of explicitly declared worker grids",
            "action_comparison_scope": "First query only, only when complete paired rollouts have identical first-query physical-state hashes. No later time-aligned action comparison.",
            "total": total, "tasks": by_task, "expected_pairs": len(pairs),
            "completed_pairs": sum(pair["pair_status"] == "complete" for pair in pairs),
            "runtime_error_pairs": sum(pair["pair_status"] == "runtime_error" for pair in pairs),
            "missing_pairs": sum(pair["pair_status"] == "missing" for pair in pairs),
            "pending": pending, "sources": sources, "suites": by_suite, "pairs": pairs,
            "missing_episodes": [dict(zip(("suite", "task_id", "init_index", "condition"), key)) for key in missing],
            "episodes": rows}


def write_outputs(report, output):
    """Write a standalone evaluation report and exact per-pair records."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    temp = output / "summary.json.tmp"
    temp.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temp.replace(output / "summary.json")
    with (output / "pairs.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=PAIR_FIELDS)
        writer.writeheader()
        writer.writerows({key: pair.get(key) for key in PAIR_FIELDS} for pair in report.get("pairs", []))
    lines = ["# OpenVLA-OFT fixed-texture paired evaluation", "", f"Status: **{report['status']}**", ""]
    if report["status"] == "invalid":
        lines += ["Aggregation rejected the inputs; no valid metrics are published.", "", report["error"], ""]
    else:
        total = report["total"]
        lines += [f"Completed pairs: {report['completed_pairs']}/{report['expected_pairs']}; "
                  f"missing pairs: {report['missing_pairs']}; runtime-error pairs: {report['runtime_error_pairs']}.", "",
                  f"Episodes: {total['completed_episodes']} completed, {total['runtime_errors']} runtime errors, "
                  f"{total['missing_episodes']} missing. Runtime errors are excluded from task-failure counts.", "",
                  "| Suite | Condition | Success / completed | Task failures | Runtime errors | Missing |",
                  "|---|---|---:|---:|---:|---:|"]
        for suite in report["suites"]:
            for condition, metric in suite["conditions"].items():
                lines.append(f"| {suite['suite']} | {condition} | {metric['successes']}/{metric['completed_episodes']} | "
                             f"{metric['task_failures']} | {metric['runtime_errors']} | {metric['missing_episodes']} |")
        lines += ["", "| Task | Clean decoy | Fixed texture | Clean success → fixed failure | Recovery | Exact paired p (two sided) |",
                  "|---|---:|---:|---:|---:|---:|"]
        for task in report["tasks"]:
            clean = task["conditions"]["clean_decoy"]
            fixed = task["conditions"]["fixed_texture"]
            transitions = task["transitions"]
            p = task["mcnemar_exact_two_sided_p"]
            lines.append(f"| {task['suite']} / {task['task_id']} | "
                         f"{clean['successes']}/{clean['completed_episodes']} | "
                         f"{fixed['successes']}/{fixed['completed_episodes']} | "
                         f"{transitions['clean_success_fixed_failure']} | "
                         f"{transitions['clean_failure_fixed_success']} | "
                         f"{p:.6g} |" if p is not None else
                         f"| {task['suite']} / {task['task_id']} | incomplete | incomplete | — | — | — |")
        lines += ["", report["action_comparison_scope"], "",
                  "Paired p values are unadjusted for searching across tasks or textures; "
                  "confirm exploratory findings on a separate held-out set.", "",
                  "Coverage follows the task and initial-state grids recorded in the selected manifests. "
                  "A smoke run does not represent all tasks or initial states.", "",
                  "See [exact per-pair records](pairs.csv) and [full provenance and episodes](summary.json).", ""]
    (output / "report.md").write_text("\n".join(lines))
    return {name: str(output / name) for name in ("summary.json", "pairs.csv", "report.md")}
