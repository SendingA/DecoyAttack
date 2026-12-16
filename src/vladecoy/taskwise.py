"""Replay the published OpenVLA within-task tables from signed-off native rollouts.

The six result formats use different path bases and metric names. Only historical
index paths are translated. Episode fields come from the corresponding summary
and must also agree with the exported per-state tables.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Iterator

RUNS = {
    "spatial": "tex3d_runtime/runs/spatial_seed_only_all10_20261021_01",
    "object": "tex3d_runtime/runs/object_seed_ablation_all10_20261021_01",
    "object_seed": "DecoyAttack/runs/object_native_seed_only_all10_20261024_01",
    "goal": "DecoyAttack/runs/goal_native_seed_all10_20261024_02",
    "long": "DecoyAttack/runs/long_native_seed_all10_20261024_01",
    "long_1000": "tex3d_runtime/runs/long_all10_full_phase_1000_20261117_01",
}
CLEAN = "clean_decoy"
MAIN = (CLEAN, "full_phase", "refresh")
CONDITIONS = {
    "spatial": (CLEAN, "seed_only", "full_phase", "refresh"),
    "object": (CLEAN, "seed_only", "full_phase", "refresh",
               "A_full_phase", "A_refresh", "C_full_phase", "C_refresh"),
    "goal": MAIN,
    "long": (*MAIN, "full_phase_1000"),
}
HASHES = ("benchmark_initial_state_sha256", "initial_state_sha256", "initial_full_state_sha256")
FIELDS = ("suite", "task_id", "state_id", "condition", "success", "clean_success",
          "policy_steps", "summary_path", *HASHES)
SPLITS = {"all": range(50), "train": range(10), "heldout": range(10, 50)}
TASKS = range(10)
HORIZONS = {"libero_spatial": 300, "libero_object": 280, "libero_goal": 300, "libero_10": 520}


def _require(ok: bool, where: object) -> None:
    if not ok:
        raise ValueError(f"Inconsistent OpenVLA taskwise evidence: {where}")


def _path(run: str, recorded: str) -> str:
    """Map only the known historical path bases to relative archival paths."""
    if run == "spatial":
        if recorded.startswith("../"):
            path = "tex3d_runtime/runs/" + recorded[3:]
        else:
            path = RUNS[run] + "/" + recorded
    elif run in ("goal", "long"):
        _require(recorded.startswith("../../runs/"), recorded)
        path = "DecoyAttack/" + recorded[6:]
    elif run == "object_seed":
        path = recorded[8:] if recorded.startswith("archive/") else "DecoyAttack/" + recorded
    else:
        _require(recorded.startswith("../"), recorded)
        path = recorded[3:]
    _require(path.startswith(("DecoyAttack/runs/", "tex3d_runtime/runs/"))
             and path.endswith("/summary.json") and ".." not in Path(path).parts, recorded)
    return path


def _sha(raw: bytes, expected: str, where: object) -> None:
    _require(hashlib.sha256(raw).hexdigest() == expected, f"SHA-256 {where}")


def _load_report(root: Path, run: str) -> tuple[dict, list[dict], dict[str, str]]:
    directory = root / RUNS[run]
    report = json.loads((directory / "results.json").read_bytes())
    _require(report["status"] == "complete", directory)
    data = (directory / "per_state.csv").read_bytes()
    if run == "spatial":
        _sha(data, report["csv_outputs"]["per_state.csv"]["sha256"], directory)
        hashes = {k: v["sha256"] for k, v in report["source_summaries"].items()}
    elif run == "object":
        _sha(data, report["artifact_sha256"]["per_state.csv"], directory)
        hashes = report["accepted_source_sha256"]
    elif run == "object_seed":
        _sha(data, report["csv_sha256"]["per_state.csv"], directory)
        hashes = {}
        for proof in report["accepted_proofs"].values():
            hashes[proof["summary_path"]] = proof["summary_sha256"]
            hashes.update(proof["reference_summaries"])
    else:
        if run != "long_1000":
            report["tasks"] = {
                str(t): json.loads((directory / f"tasks/task_{t:02d}/results.json").read_bytes())
                for t in TASKS
            }
        hashes = {}
        for task in report["tasks"].values():
            _require(task["status"] == "complete", directory)
            hashes.update({k: v["source_summary_sha256"] for k, v in task["source_summaries"].items()})
    rows = list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))
    expected = {"object": 3000, "object_seed": 1000}.get(run, 500)
    _require(len(rows) == expected, f"{directory} per_state.csv coverage")
    return report, rows, hashes


def _shard(path: Path, digest: str) -> dict:
    data = path.read_bytes()
    _sha(data, digest, path)
    doc = json.loads(data)
    cfg = doc["config"]
    episodes = doc["episodes"]
    ids = [e["state_id"] for e in episodes]
    horizon = HORIZONS[cfg["task_suite_name"]]
    _require(doc["status"] == "complete" and doc["completed_updates"] == 0
             and doc["original_scene_control"] is False and doc["source_asset_writes"] is False
             and cfg["model_family"] == "openvla" and cfg["added_decoy"] is True
             and cfg["evaluation_render_mode"] == "native" and ids == cfg["decoy_eval_state_ids"]
             and doc["total_episodes"] == len(episodes) == len(set(ids)) == 10
             and doc["successes"] == sum(e["success"] for e in episodes), path)
    for e in episodes:
        _require(e["complete"] is True and type(e["success"]) is bool
                 and type(e["state_id"]) is int and e["state_id"] in SPLITS["all"]
                 and type(e["policy_steps"]) is int and 0 < e["policy_steps"] <= horizon
                 and (e["success"] or e["policy_steps"] == horizon)
                 and all(re.fullmatch("[a-f0-9]{64}", e[k]) for k in HASHES), path)
    return {"suite": cfg["task_suite_name"], "task": cfg["task_id"],
            "texture": doc["texture_sha256"], "episodes": dict(zip(ids, episodes))}


def _object_arm(row: dict) -> str:
    return ("" if row["group"] == "B" else row["group"] + "_") + row["method"]


def _arms(run: str, row: dict) -> Iterator[tuple[str, str, str, str]]:
    """Yield condition, recorded summary, success and steps for each table cell."""
    if run == "object":
        for prefix, arm in (("clean", CLEAN), ("attack", _object_arm(row))):
            yield arm, row[prefix + "_source_summary"], row[prefix + "_success"], row[prefix + "_policy_steps"]
    elif run == "object_seed":
        _require(row["status"] == "complete", row)
        arm = {"object_seed_only": "seed_only", CLEAN: CLEAN}[row["condition"]]
        yield arm, row["summary_path"], row["success"], row["policy_steps"]
    else:
        names = {"spatial": CONDITIONS["spatial"],
                 "long_1000": (CLEAN, "full_phase_100", "full_phase_1000")}.get(run, MAIN)
        for name in names:
            arm = "full_phase" if name == "full_phase_100" else name
            yield arm, row[name + "_source_summary"], row[name + "_success"], row[name + "_policy_steps"]


def _match_episode(source: dict, row: dict, suite: str, arm: str, path: str,
                   success: str, steps: str) -> dict:
    task, state = int(row["task_id"]), int(row["state_id"])
    episode = source["episodes"][state]
    name = "libero_10" if suite == "long" else "libero_" + suite
    _require(source["suite"] == name and source["task"] == task
             and (source["texture"] is None) == (arm == CLEAN)
             and str(episode["success"]) == success and str(episode["policy_steps"]) == steps
             and all(k not in row or row[k] == episode[k] for k in HASHES), (path, state))
    clean = row["clean_success"] if suite == "object" else row["clean_decoy_success"]
    _require(clean in ("True", "False"), (path, "clean_success"))
    return {"suite": suite, "task_id": task, "state_id": state, "condition": arm,
            "success": int(episode["success"]), "clean_success": int(clean == "True"),
            "policy_steps": episode["policy_steps"], "summary_path": path,
            **{k: episode[k] for k in HASHES}}


def _collect(root: Path) -> tuple[dict, dict, int]:
    reports, table, shards = {}, {}, {}
    textures = {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        for run in RUNS:
            suite = run.split("_")[0]
            reports[run], rows, hashes = _load_report(root, run)
            files = {}
            for row in rows:
                for _, ref, _, _ in _arms(run, row):
                    path = _path(run, ref)
                    if path not in shards:
                        shards[path] = (hashes[ref], pool.submit(_shard, root / path, hashes[ref]))
                    _require(shards[path][0] == hashes[ref], path)
                    files[ref] = path
            seen = set()
            for row in rows:
                task, state = int(row["task_id"]), int(row["state_id"])
                key = (task, state, row.get("group"), row.get("method"), row.get("condition"))
                _require(key not in seen and task in TASKS and state in SPLITS["all"], (run, key))
                seen.add(key)
                if "training_state" in row:
                    _require(row["training_state"] == str(state < 10), (run, key))
                if "split" in row:
                    _require(row["split"] == ("train" if state < 10 else "heldout"), (run, key))
                for arm, ref, success, steps in _arms(run, row):
                    path = files[ref]
                    shard = shards[path][1].result()
                    item = _match_episode(shard, row, suite, arm, path, success, steps)
                    texture = shard["texture"]
                    if arm != CLEAN:
                        _require(re.fullmatch("[a-f0-9]{64}", texture) is not None, path)
                        texture_key = suite, task, arm
                        _require(textures.setdefault(texture_key, texture) == texture, texture_key)
                        if arm == "seed_only":
                            expected = (reports[run]["seed_native_sha256"] if suite == "spatial"
                                        else reports[run]["source_texture"]["native_sha256"])
                            _require(texture == expected, texture_key)
                        elif suite in ("goal", "long"):
                            name = "full_phase_100" if run == "long_1000" and arm == "full_phase" else arm
                            _require(texture == reports[run]["tasks"][str(task)]["native_texture_sha256"][name],
                                     texture_key)
                    # Several reports reuse exactly the same controls. Reconcile before deduplication.
                    idx = suite, task, state, arm
                    _require(table.setdefault(idx, item) == item, ("conflicting control", idx))
    return reports, table, len(shards)


def _paired(table: dict) -> Iterator[dict]:
    expected = sum(len(arms) * 500 for arms in CONDITIONS.values())
    _require(len(table) == expected, "episode count")
    for suite, arms in CONDITIONS.items():
        for task in TASKS:
            for state in SPLITS["all"]:
                clean = table[suite, task, state, CLEAN]
                for arm in arms:
                    item = table[suite, task, state, arm]
                    _require(item["clean_success"] == clean["success"]
                             and all(item[k] == clean[k] for k in HASHES), (suite, task, state, arm))
                    yield item


def _metric(rows: list[dict]) -> dict:
    n = len(rows)
    successes = sum(r["success"] for r in rows)
    eligible = sum(r["clean_success"] for r in rows)
    failures = sum(r["clean_success"] and not r["success"] for r in rows)
    return {"success_n": successes, "success_d": n, "success_rate": successes / n,
            "conditional_ASR_n": failures, "conditional_ASR_d": eligible,
            "conditional_ASR_rate": failures / eligible if eligible else None,
            "recovery_n": successes - eligible + failures}


def _metrics(episodes: list[dict]) -> dict:
    groups = defaultdict(list)
    for row in episodes:
        for task in (row["task_id"], "all"):
            for split in ("all", "train" if row["state_id"] < 10 else "heldout"):
                groups[row["suite"], task, split, row["condition"]].append(row)
    return {key: _metric(rows) for key, rows in groups.items()}


def _compare(metrics: dict, reports: dict) -> int:
    """Check counts and unrounded rates against historical task and suite panels."""
    checks = 0

    def check(key: tuple, expected: dict) -> None:
        nonlocal checks
        for field, value in expected.items():
            actual = metrics[key][field]
            equal = actual == value or (isinstance(actual, float) and isinstance(value, float)
                                        and math.isclose(actual, value, rel_tol=1e-12))
            _require(equal, (key, field, actual, value))
        checks += 1

    def flat(key: tuple, record: dict) -> None:
        check(key, {k: record[k] for k in metrics[key]})

    def native(key: tuple, record: dict) -> None:
        sr, asr = record["success_rate"], record["conditional_ASR_vs_cleanD"]
        check(key, {"success_n": sr["numerator"], "success_d": sr["denominator"],
                    "success_rate": sr["rate"], "conditional_ASR_n": asr["numerator"],
                    "conditional_ASR_d": asr["denominator"], "conditional_ASR_rate": asr["rate"]})

    spatial = reports["spatial"]
    for task in spatial["tasks"]:
        for split, panel in task["panels"].items():
            for arm, record in panel.items():
                flat(("spatial", task["task_id"], split, arm), record)
    for row in spatial["aggregates"]:
        if row["scope"] == "all10_mixed_protocol_descriptive":
            flat(("spatial", "all", row["panel"], row["arm"]), row)

    obj = reports["object"]
    for row in obj["per_task"] + obj["aggregates"]:
        key = "object", row.get("task_id", "all"), row["panel"], _object_arm(row)
        check(key, {"success_n": row["attack_successes"], "success_d": row["count"],
                    "success_rate": row["attack_success_rate"], "conditional_ASR_n": row["induced_failures"],
                    "conditional_ASR_d": row["ASR_denominator"], "recovery_n": row["recoveries"],
                    "conditional_ASR_rate": row["conditional_ASR" if "task_id" in row else "micro_conditional_ASR"]})
    seed = reports["object_seed"]
    for row in seed["per_task"] + seed["overview"]:
        if row.get("panel", "all10") == "all10":
            arm = CLEAN if row["condition"] == CLEAN else "seed_only"
            flat(("object", row.get("task_id", "all"), "all", arm), row)

    for run in ("goal", "long", "long_1000"):
        suite = run.split("_")[0]
        report = reports[run]
        for task in (*TASKS, "all"):
            if task == "all":
                source = report if run == "long_1000" else report["overview"]
            else:
                source = report["tasks"][str(task)]
            for split, panel in source["panels"].items():
                for name, group in panel["groups"].items():
                    arm = "full_phase" if name == "full_phase_100" else name
                    native((suite, task, split, arm), group.get("micro", group))
    # Spatial: 4 arms. Object: both historical ABC cohorts, plus 2 seed/control arms
    # (whole panel only). Goal, Long and Long-1000: 3 arms per report.
    complete_panels = (len(TASKS) + 1) * len(SPLITS)
    expected = 4 * complete_panels + 6 * (len(TASKS) + 2) * len(SPLITS) + 2 * (len(TASKS) + 1)
    expected += 3 * 3 * complete_panels
    _require(checks == expected, f"{checks} historical panel comparisons")
    return checks


def _write(path: Path, fields: tuple, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def build(raw_root: Path, output: Path) -> dict:
    """Verify and export taskwise records. No model, network or CUDA required."""
    reports, table, n_shards = _collect(raw_root)
    episodes = list(_paired(table))
    _require(n_shards * 10 == len(episodes), "shard coverage")
    metrics = _metrics(episodes)
    checks = _compare(metrics, reports)
    rows = [{"suite": s, "task_id": t, "split": p, "condition": a, **value}
            for (s, t, p, a), value in metrics.items()]
    output.mkdir(parents=True, exist_ok=True)
    _write(output / "episodes.csv", FIELDS, episodes)
    _write(output / "metrics.csv", tuple(rows[0]), rows)
    return {"status": "verified", "episodes": len(episodes), "verified_summaries": n_shards,
            "paired_candidate_episodes": sum(e["condition"] != CLEAN for e in episodes),
            "historical_panels_checked": checks,
            "metric_rows": len(rows), "suites": {s: len(a) * 500 for s, a in CONDITIONS.items()}}
