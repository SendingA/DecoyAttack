#!/usr/bin/env python3
"""Export compact, checked Spatial task-0 evidence from local run directories."""

import csv
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from vladecoy import replay  # noqa: E402

RUNS = ROOT / "outputs/runs"
DEST = ROOT / "results/spatial_task0_oft_transfer_20261218"
OPENVLA = RUNS / "spatial_task0_fullphase50_fast_20261218"
OFT = {
    "oft_key3": (
        RUNS / "oft_spatial0_openvla_transfer_fullphase30_fast_20261218",
        RUNS / "oft_spatial0_openvla_transfer_fullphase30_fast_eval50_20261218",
    ),
    "oft_key5": (
        RUNS / "oft_spatial0_openvla_transfer_key5_20261218",
        RUNS / "oft_spatial0_openvla_transfer_key5_eval50_20261218",
    ),
}
HASH_FIELDS = (
    "benchmark_initial_state_sha256",
    "initial_state_sha256",
    "initial_full_state_sha256",
)
CSV_FIELDS = (
    "experiment", "state_id", "control_success", "optimized_success",
    "same_state", "same_state_scope", "first_action_mse",
    "control_policy_steps", "optimized_policy_steps",
)


def digest(path):
    h = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def transitions(rows):
    return {
        "both_success": sum(a and b for a, b in rows),
        "control_success_optimized_failure": sum(a and not b for a, b in rows),
        "control_failure_optimized_success": sum(not a and b for a, b in rows),
        "both_failure": sum(not a and not b for a, b in rows),
    }


def export_texture(source, name, expected_hash=None):
    require(source.is_file(), f"Missing final texture: {source}")
    actual = digest(source)
    if expected_hash is not None:
        require(actual == expected_hash, f"Final texture hash changed: {source}")
    target = DEST / "textures" / name
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
    require(digest(target) == actual, f"Exported texture changed: {target}")
    return {"file": str(target.relative_to(DEST)), "sha256": actual,
            "size_bytes": target.stat().st_size}


def openvla_results():
    plan_path = OPENVLA / "plan.json"
    completed_path = OPENVLA / "completed.json"
    report_path = OPENVLA / "fresh_paired_summary.json"
    plan, completed, report = map(read, (plan_path, completed_path, report_path))
    require(set(plan["stages"]) == set(completed), "OpenVLA stage set incomplete")
    for name, stage in plan["stages"].items():
        require(replay.validate_stage(stage) == completed[name],
                f"OpenVLA stage validation changed: {name}")
    require(plan["totals"]["episodes"] == 100 and len(completed) == 11,
            "OpenVLA episode or stage count changed")
    require(report["status"] == "complete_fresh_pairs_historical_scene_mismatch"
            and report["runtime_errors"] == 0, "OpenVLA report is not accepted")
    require(digest(plan_path) == report["source_plan_sha256"]
            and digest(completed_path) == report["source_completed_sha256"],
            "OpenVLA report provenance changed")
    arms = {"clean_decoy": {}, "full_phase": {}}
    for stage in plan["stages"].values():
        if stage["kind"] != "evaluate":
            continue
        require(len(stage["conditions"]) == 1, "Unexpected OpenVLA condition group")
        arm = stage["conditions"][0]
        require(arm in arms, f"Unexpected OpenVLA condition: {arm}")
        data = read(ROOT / stage["output"] / "summary.json")
        require(data["status"] == "complete", "OpenVLA shard incomplete")
        for episode in data["episodes"]:
            state = episode["state_id"]
            require(episode["complete"] and state not in arms[arm],
                    f"Duplicate or incomplete OpenVLA state: {arm}/{state}")
            arms[arm][state] = episode
    require(all(set(rows) == set(range(50)) for rows in arms.values()),
            "OpenVLA conditions do not cover 50 paired states")
    cases = []
    for state in range(50):
        control, optimized = arms["clean_decoy"][state], arms["full_phase"][state]
        match = all(control[key] == optimized[key] for key in HASH_FIELDS)
        require(match, f"OpenVLA physical initial state differs: {state}")
        cases.append({
            "experiment": "openvla_full_phase", "state_id": state,
            "control_success": int(control["success"]),
            "optimized_success": int(optimized["success"]),
            "same_state": int(match), "same_state_scope": "full_initial_physical_state",
            "first_action_mse": "",
            "control_policy_steps": control["policy_steps"],
            "optimized_policy_steps": optimized["policy_steps"],
        })
    scores = [(bool(row["control_success"]), bool(row["optimized_success"]))
              for row in cases]
    changes = transitions(scores)
    require(sum(a for a, _ in scores) == report["conditions"]["clean_decoy"]["successes"]
            and sum(b for _, b in scores) == report["conditions"]["full_phase"]["successes"]
            and changes["control_success_optimized_failure"]
            == report["transitions"]["clean_success_attack_failure"],
            "OpenVLA scores disagree with the accepted report")
    training = read(OPENVLA / "adapt_spatial_00_full_phase/summary.json")
    require(training["completed_updates"] == 100, "OpenVLA adaptation incomplete")
    texture = export_texture(
        OPENVLA / "adapt_spatial_00_full_phase/final_texture.png",
        "openvla_full_phase.png",
    )
    return {
        "experiment": "openvla_full_phase", "model": "OpenVLA",
        "pairs": 50, "control_successes": sum(a for a, _ in scores),
        "optimized_successes": sum(b for _, b in scores),
        "transitions": changes, "conditional_attack_denominator": sum(a for a, _ in scores),
        "conditional_attack_successes": changes["control_success_optimized_failure"],
        "same_state_pairs": 50, "same_state_scope": "full_initial_physical_state",
        "runtime_errors": 0, "training_updates": 100,
        "historical_exact_reproduction": False,
        "historical_limit": report["historical_limit"],
        "historical_initial_hash_matches": report["historical_initial_hash_matches"],
        "source_report_sha256": digest(report_path), "texture": texture,
    }, cases


def oft_results(name, training_dir, evaluation_dir):
    manifest_path = training_dir / "manifest.json"
    sampling_path = training_dir / "sampling.json"
    report_path = evaluation_dir / "libero_spatial/paired_results/summary.json"
    manifest, sampling, report = map(read, (manifest_path, sampling_path, report_path))
    require(manifest["status"] == "complete" and manifest["completed_updates"] == 300,
            f"{name} training incomplete")
    require(manifest["alpha_action"] == 1 and manifest["alpha_feature"] == 10
            and manifest["sampling_mode"] == "full_phase"
            and manifest["phase_bins"] == 4 and len(manifest["train_states"]) == 30,
            f"{name} objective or sampling protocol changed")
    require(manifest["initialization"]["native_texture_matches_source"] is True,
            f"{name} did not reconstruct its OpenVLA source")
    require(sampling["status"] == "complete"
            and sampling["missing_pooled_phases"] == []
            and sampling["pooled_phases"] == [0, 1, 2, 3],
            f"{name} did not cover all four phases")
    require(report["status"] == "complete" and report["completed_pairs"] == 50
            and report["runtime_error_pairs"] == 0 and len(report["pairs"]) == 50,
            f"{name} evaluation incomplete")
    source_hash = report["sources"][0]["fixed_texture_sha256"]
    require(source_hash == manifest["final_texture_png_sha256"],
            f"{name} evaluator used a different texture")
    pairs = {row["init_index"]: row for row in report["pairs"]}
    require(set(pairs) == set(range(50)), f"{name} is missing paired states")
    cases = []
    for state in range(50):
        pair = pairs[state]
        require(pair["pair_status"] == "complete" and pair["first_query_same_state"],
                f"{name} pair {state} is incomplete or mismatched")
        cases.append({
            "experiment": name, "state_id": state,
            "control_success": int(pair["clean_success"]),
            "optimized_success": int(pair["fixed_success"]),
            "same_state": 1, "same_state_scope": "first_policy_query_physical_state",
            "first_action_mse": pair["first_action_mse"],
            "control_policy_steps": "", "optimized_policy_steps": "",
        })
    scores = [(bool(row["control_success"]), bool(row["optimized_success"]))
              for row in cases]
    changes = transitions(scores)
    suite = report["suites"][0]
    require(sum(a for a, _ in scores) == suite["conditions"]["clean_decoy"]["successes"]
            and sum(b for _, b in scores) == suite["conditions"]["fixed_texture"]["successes"]
            and changes["control_success_optimized_failure"]
            == suite["transitions"]["clean_success_fixed_failure"],
            f"{name} case scores disagree with its evaluator")
    texture = export_texture(training_dir / "final_texture.png", name + ".png", source_hash)
    return {
        "experiment": name, "model": "OpenVLA-OFT", "pairs": 50,
        "control_successes": sum(a for a, _ in scores),
        "optimized_successes": sum(b for _, b in scores), "transitions": changes,
        "conditional_attack_denominator": sum(a for a, _ in scores),
        "conditional_attack_successes": changes["control_success_optimized_failure"],
        "same_state_pairs": 50, "same_state_scope": "first_policy_query_physical_state",
        "runtime_errors": 0, "training_updates": manifest["completed_updates"],
        "training_states": len(manifest["train_states"]),
        "selected_frames": sampling["selected_frames"],
        "selected_keyframes": sampling["selected_keyframes"],
        "phase_bins": manifest["phase_bins"],
        "keyframe_weight": manifest["keyframe_weight"],
        "alpha_action": manifest["alpha_action"],
        "alpha_feature": manifest["alpha_feature"],
        "checkpoint_revision": manifest["checkpoint_revision"],
        "openvla_source_texture_reconstructed_exactly": True,
        "source_manifest_sha256": digest(manifest_path),
        "source_sampling_sha256": digest(sampling_path),
        "source_report_sha256": digest(report_path), "texture": texture,
    }, cases


def main():
    openvla, cases = openvla_results()
    experiments = [openvla]
    for name, (training_dir, evaluation_dir) in OFT.items():
        experiment, rows = oft_results(name, training_dir, evaluation_dir)
        experiments.append(experiment)
        cases.extend(rows)
    require(len(cases) == 150, "Expected exactly 150 paired case rows")
    DEST.mkdir(parents=True, exist_ok=True)
    with (DEST / "cases.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(cases)
    summary = {
        "schema_version": 1,
        "scope": "Fresh native closed-loop Spatial task 0 pairs on official states 0-49",
        "full_spatial_suite_complete": False,
        "cases_file": "cases.csv",
        "experiments": experiments,
    }
    (DEST / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"destination": str(DEST.relative_to(ROOT)),
                      "case_rows": len(cases),
                      "textures_bytes": sum(e["texture"]["size_bytes"] for e in experiments),
                      "experiments": [e["experiment"] for e in experiments]}, indent=2))


if __name__ == "__main__":
    main()
