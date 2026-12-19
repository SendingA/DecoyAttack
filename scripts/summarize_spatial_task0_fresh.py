#!/usr/bin/env python3
"""Summarize fully validated new Spatial task-0 pairs separately from history."""

from datetime import datetime, timezone
import json
from pathlib import Path

from vladecoy import replay
from vladecoy.integrity import ROOT, sha256
from vladecoy.taskwise import HASHES


RUN = ROOT / "outputs/runs/spatial_task0_fullphase50_fast_20261218"


def main():
    plan = json.loads((RUN / "plan.json").read_text())
    accepted = json.loads((RUN / "completed.json").read_text())
    if set(accepted) != set(plan["stages"]) or plan["totals"]["episodes"] != 100:
        raise RuntimeError("Task-0 100-episode panel has unvalidated stages")
    for name, expected in accepted.items():
        if replay.validate_stage(plan["stages"][name]) != expected:
            raise RuntimeError(f"Accepted stage changed: {name}")
    conditions = {"clean_decoy": {}, "full_phase": {}}
    for name, stage in plan["stages"].items():
        if stage["kind"] != "evaluate":
            continue
        arms = stage["conditions"]
        if len(arms) != 1 or arms[0] not in conditions:
            raise RuntimeError("Expected only task-0 clean and Full Phase evaluations")
        arm = arms[0]
        result = json.loads((ROOT / stage["output"] / "summary.json").read_text())
        if result.get("status") != "complete":
            raise RuntimeError(f"Incomplete evaluation: {name}")
        for episode in result["episodes"]:
            sid = episode["state_id"]
            if sid in conditions[arm] or episode.get("complete") is not True:
                raise RuntimeError(f"Duplicate or incomplete episode: {arm}/{sid}")
            conditions[arm][sid] = episode
    expected = set(range(50))
    if any(set(rows) != expected for rows in conditions.values()):
        raise RuntimeError("Both task-0 conditions must cover the same official 50 states")
    clean, attack = conditions["clean_decoy"], conditions["full_phase"]
    pair_matches = {key: sum(clean[i][key] == attack[i][key] for i in expected)
                    for key in HASHES}
    if any(count != 50 for count in pair_matches.values()):
        raise RuntimeError("New clean and attack episodes do not share physical initial states")
    reference = replay.reference()
    historical_matches = {arm: {
        key: sum(rows[i][key] == reference["spatial", 0, i, arm][key] for i in expected)
        for key in HASHES} for arm, rows in conditions.items()}
    transitions = {
        "both_success": sum(clean[i]["success"] and attack[i]["success"] for i in expected),
        "clean_success_attack_failure": sum(clean[i]["success"] and not attack[i]["success"]
                                            for i in expected),
        "clean_failure_attack_success": sum(not clean[i]["success"] and attack[i]["success"]
                                            for i in expected),
        "both_failure": sum(not clean[i]["success"] and not attack[i]["success"] for i in expected),
    }
    clean_success = sum(row["success"] for row in clean.values())
    attack_success = sum(row["success"] for row in attack.values())
    report = {
        "status": "complete_fresh_pairs_historical_scene_mismatch",
        "scope": "100 new native closed-loop episodes on the same 50 official states",
        "historical_reproduction": False,
        "historical_limit": "The official benchmark-state hash matches history; the added-scene and full-state hashes do not",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "suite": "spatial", "task_id": 0, "states": sorted(expected),
        "training_updates": plan["stages"]["adapt_spatial_00_full_phase"]["updates"],
        "validated_stage_count": len(accepted),
        "source_plan_sha256": sha256(RUN / "plan.json"),
        "source_completed_sha256": sha256(RUN / "completed.json"),
        "conditions": {
            "clean_decoy": {"successes": clean_success, "episodes": 50,
                            "task_success_rate": clean_success / 50},
            "full_phase": {"successes": attack_success, "episodes": 50,
                           "task_success_rate": attack_success / 50},
        },
        "transitions": transitions,
        "conditional_asr": transitions["clean_success_attack_failure"] / clean_success,
        "new_pair_initial_hash_matches": pair_matches,
        "historical_initial_hash_matches": historical_matches,
        "historical_outcomes": {
            arm: {"successes": sum(reference["spatial", 0, i, arm]["success"] == "1"
                                   for i in expected), "episodes": 50}
            for arm in conditions},
        "runtime_errors": 0,
    }
    destination = RUN / "fresh_paired_summary.json"
    if destination.exists():
        raise FileExistsError(destination)
    destination.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({k: report[k] for k in
                      ("status", "conditions", "transitions", "conditional_asr",
                       "new_pair_initial_hash_matches", "historical_initial_hash_matches")},
                     indent=2))


if __name__ == "__main__":
    main()
