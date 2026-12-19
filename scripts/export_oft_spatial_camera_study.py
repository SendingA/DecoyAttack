#!/usr/bin/env python3
"""Export checked, compact OpenVLA-OFT Spatial camera-study results."""

import csv
from hashlib import sha256
import json
from math import comb
from pathlib import Path
import shutil


ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "outputs/runs"
DEST = ROOT / "results/oft_spatial_camera_study_20261219"
NO_DECOY = RUNS / "oft_spatial1_nodecoy50_20261219/libero_spatial"
COLOR_PAIRED = RUNS / "oft_spatial1_targetopen_event5_paired50_20261219/libero_spatial"
COLOR_TRAIN = RUNS / "oft_spatial3_dual_targetopen_event5_eps04_40_300_20261219"
FULL89_PAIRED = RUNS / "oft_spatial89_targetopen_color_paired10_20261219/libero_spatial"
NEARBLACK_TRAIN = RUNS / "oft_spatial3_dual_nearblack_eps003_20_150_20261219"
NEARBLACK_PAIRED = (
    RUNS / "oft_spatial1_nearblack_eps003_paired_00_19_20261219/libero_spatial",
    RUNS / "oft_spatial1_nearblack_eps003_paired_20_39_20261219/libero_spatial",
    RUNS / "oft_spatial13_nearblack_eps003_holdout10_20261219/libero_spatial",
)
TASK9_NEARBLACK_PAIRED = RUNS / "oft_spatial9_nearblack_eps003_paired10_20261219/libero_spatial"
NEARBLACK_AGGREGATE = RUNS / "oft_spatial1_nearblack_full50_aggregate_20261219/summary.json"
OTHER_NO_DECOY = RUNS / "oft_spatial589_nodecoy10_20261219/libero_spatial"
OTHER_PAIRED = (
    RUNS / "oft_spatial456_cross_task3_targetopen_probe5_20261219/libero_spatial",
    RUNS / "oft_spatial789_cross_task3_targetopen_probe5_20261219/libero_spatial",
)
CASE_FIELDS = ("task_id", "init_index", "no_decoy_success", "native_black_decoy_success",
               "color_optimized_success", "benchmark_initial_state_sha256",
               "same_first_query_state_with_decoy")
NEARBLACK_CASE_FIELDS = ("task_id", "init_index", "no_decoy_success",
                         "native_black_decoy_success", "nearblack_optimized_success",
                         "benchmark_initial_state_sha256", "same_first_query_state_with_decoy")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    value = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def read(path):
    return json.loads(path.read_text())


def verify_model_identity(paths):
    keys = ("checkpoint", "checkpoint_identity", "oft_revision", "libero_revision",
            "seed", "wrist_mode")
    identities = [read(path / "manifest.json")["identity"] for path in paths]
    require(all(all(item[key] == identities[0][key] for key in keys)
                for item in identities[1:]), "OFT checkpoint, software, seed or wrist mode differs")
    require(identities[0]["wrist_mode"] == "normal", "Unexpected blocked wrist input")
    return {key: identities[0][key] for key in ("checkpoint", "oft_revision",
                                                  "libero_revision", "seed", "wrist_mode")}


def episodes(path):
    result = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        key = (row["task_id"], row["init_index"], row["condition"])
        require(key not in result, f"Duplicate episode {key}: {path}")
        require(row["status"] in ("success", "failure") and not row["errors"],
                f"Incomplete or errored episode {key}: {path}")
        result[key] = row
    return result


def exact_p(left, right):
    losses = sum(a and not b for a, b in zip(left, right))
    gains = sum(not a and b for a, b in zip(left, right))
    discordant = losses + gains
    if discordant == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(discordant, k) for k in range(min(losses, gains) + 1))
               / 2 ** discordant)


def comparison(rows, left, right):
    a, b = [bool(row[left]) for row in rows], [bool(row[right]) for row in rows]
    return {
        "pairs": len(rows), "left_successes": sum(a), "right_successes": sum(b),
        "left_success_right_failure": sum(x and not y for x, y in zip(a, b)),
        "left_failure_right_success": sum(not x and y for x, y in zip(a, b)),
        "mcnemar_exact_two_sided_p": exact_p(a, b),
    }


def checked_paired(path, expected, task_ids):
    report_path = path / "paired_results/summary.json"
    report = read(report_path)
    require(report["status"] == "complete" and report["completed_pairs"] == expected
            and report["runtime_error_pairs"] == 0 and report["missing_pairs"] == 0,
            f"Paired run incomplete: {path}")
    require({row["task_id"] for row in report["pairs"]} == set(task_ids)
            and all(row["pair_status"] == "complete" and row["first_query_same_state"]
                    for row in report["pairs"]), f"Paired state check failed: {path}")
    require(all(source["wrist_mode"] == "normal" for source in report["sources"]),
            f"Wrist input mode changed: {path}")
    return report, { (row["task_id"], row["init_index"]): row for row in report["pairs"] }


def checked_case(original, black, color, pair, *, texture_field="color_optimized_success"):
    keys = ("task_id", "init_index", "seed", "environment_seed", "bddl_sha256",
            "task_description", "initial_state_sha256")
    require(all(original[key] == black[key] == color[key] for key in keys),
            f"Benchmark initial state differs: task {original['task_id']}, {original['init_index']}")
    require(black["scene"]["geometry_sha256"] == color["scene"]["geometry_sha256"]
            and black["scene"]["initial_state_sha256"] == color["scene"]["initial_state_sha256"],
            "Decoy geometry or first physical state differs")
    require(pair["clean_success"] == black["success"]
            and pair["fixed_success"] == color["success"], "Episode and pair reports disagree")
    return {
        "task_id": original["task_id"], "init_index": original["init_index"],
        "no_decoy_success": int(original["success"]),
        "native_black_decoy_success": int(black["success"]),
        texture_field: int(color["success"]),
        "benchmark_initial_state_sha256": original["initial_state_sha256"],
        "same_first_query_state_with_decoy": int(pair["first_query_same_state"]),
    }


def main():
    model_identity = verify_model_identity((NO_DECOY, COLOR_PAIRED, OTHER_NO_DECOY,
                                            *OTHER_PAIRED, FULL89_PAIRED,
                                            *NEARBLACK_PAIRED, TASK9_NEARBLACK_PAIRED))
    plain = episodes(NO_DECOY / "episodes.jsonl")
    paired_episodes = episodes(COLOR_PAIRED / "episodes.jsonl")
    report, pairs = checked_paired(COLOR_PAIRED, 50, (1,))
    require(len(plain) == 50 and len(paired_episodes) == 100 and len(pairs) == 50,
            "Task 1 requires exactly 50 initial states and three conditions")
    rows = []
    for index in range(50):
        key = (1, index)
        rows.append(checked_case(plain[key + ("original_clean",)],
                                 paired_episodes[key + ("clean_decoy",)],
                                 paired_episodes[key + ("fixed_texture",)], pairs[key]))
    texture_path = COLOR_TRAIN / "final_texture.png"
    manifest_path = COLOR_TRAIN / "manifest.json"
    manifest = read(manifest_path)
    require(manifest["status"] == "complete" and manifest["completed_updates"] == 300
            and manifest["camera_optimization"] == "dual"
            and manifest["sampling_mode"] == "full_phase"
            and digest(texture_path) == manifest["final_texture_png_sha256"]
            == report["sources"][0]["fixed_texture_sha256"],
            "Task 1 colored texture differs from its completed training/evaluation")

    other_plain = episodes(OTHER_NO_DECOY / "episodes.jsonl")
    require(len(other_plain) == 30, "Additional no-decoy 10-state baselines incomplete")
    other_pair_episodes = {}
    other_reports = []
    for path in OTHER_PAIRED:
        item = episodes(path / "episodes.jsonl")
        other_pair_episodes.update(item)
        other_reports.append(checked_paired(path, 15, (4, 5, 6) if "456" in str(path)
                                            else (7, 8, 9)))
    require(len(other_pair_episodes) == 60, "Six-task paired screening incomplete")
    screens = []
    for task in (5, 8, 9):
        subset = []
        for index in range(5):
            key = (task, index)
            pair = next(pairs_for_run[key] for _, pairs_for_run in other_reports
                        if key in pairs_for_run)
            subset.append(checked_case(other_plain[key + ("original_clean",)],
                                       other_pair_episodes[key + ("clean_decoy",)],
                                       other_pair_episodes[key + ("fixed_texture",)], pair))
        screens.append({"task_id": task, "no_decoy_10_states": sum(
            other_plain[(task, index, "original_clean")]["success"] for index in range(10)),
            "first_five": {
                "no_decoy_vs_native_black": comparison(subset, "no_decoy_success",
                                                         "native_black_decoy_success"),
                "native_black_vs_color_optimized": comparison(
                    subset, "native_black_decoy_success", "color_optimized_success"),
            }})
        rows.extend(subset)

    full89_episodes = episodes(FULL89_PAIRED / "episodes.jsonl")
    _, full89_pairs = checked_paired(FULL89_PAIRED, 20, (8, 9))
    require(len(full89_episodes) == 40 and len(full89_pairs) == 20,
            "Expanded task 8/9 run requires twenty complete pairs")
    full89_stats = []
    for task in (8, 9):
        subset = []
        for index in range(10):
            key = (task, index)
            item = checked_case(other_plain[key + ("original_clean",)],
                                full89_episodes[key + ("clean_decoy",)],
                                full89_episodes[key + ("fixed_texture",)], full89_pairs[key])
            if index < 5:
                for condition in ("clean_decoy", "fixed_texture"):
                    old = other_pair_episodes[key + (condition,)]
                    new = full89_episodes[key + (condition,)]
                    require(old["success"] == new["success"]
                            and old["first_query_state_sha256"]
                            == new["first_query_state_sha256"],
                            f"Expanded task {task} state {index} changed from pilot")
            else:
                rows.append(item)
            subset.append(item)
        full89_stats.append({
            "task_id": task,
            "no_decoy_vs_native_black": comparison(subset, "no_decoy_success",
                                                   "native_black_decoy_success"),
            "native_black_vs_color_optimized": comparison(
                subset, "native_black_decoy_success", "color_optimized_success"),
            "new_states_5_9": comparison(subset[5:], "no_decoy_success",
                                         "native_black_decoy_success"),
        })
    rows.sort(key=lambda row: (row["task_id"], row["init_index"]))

    nearblack_episodes = {}
    nearblack_pairs = {}
    nearblack_reports = []
    for path, tasks in zip(NEARBLACK_PAIRED, ((1,), (1,), (1, 3))):
        item = episodes(path / "episodes.jsonl")
        source, item_pairs = checked_paired(path, 20, tasks)
        require(len(item) == 40 and len(item_pairs) == 20,
                f"Near-black evaluation shard incomplete: {path}")
        require(not set(item) & set(nearblack_episodes)
                and not set(item_pairs) & set(nearblack_pairs),
                "Near-black evaluation shards overlap")
        nearblack_episodes.update(item)
        nearblack_pairs.update(item_pairs)
        nearblack_reports.append(source)
    require(len(nearblack_episodes) == 120 and len(nearblack_pairs) == 60,
            "Near-black evaluation requires task 1 full 50 and task 3 holdout 10")
    nearblack_path = NEARBLACK_TRAIN / "final_texture.png"
    nearblack_manifest_path = NEARBLACK_TRAIN / "manifest.json"
    nearblack_manifest = read(nearblack_manifest_path)
    nearblack_sha = digest(nearblack_path)
    require(nearblack_manifest["status"] == "complete"
            and nearblack_manifest["completed_updates"] == 150
            and nearblack_manifest["sampling_mode"] == "full_phase"
            and nearblack_manifest["camera_optimization"] == "dual"
            and nearblack_manifest["epsilon"] == 0.03
            and nearblack_manifest["max_rgb_delta_uint8"] == 8
            and nearblack_manifest["evaluator_native_atlas_match"] is True
            and nearblack_sha == nearblack_manifest["final_texture_png_sha256"]
            and all(source["sources"][0]["fixed_texture_sha256"] == nearblack_sha
                    for source in nearblack_reports),
            "Near-black texture budget or evaluator source differs from completed training")
    nearblack_rows = []
    for index in range(50):
        key = (1, index)
        black = nearblack_episodes[key + ("clean_decoy",)]
        prior_black = paired_episodes[key + ("clean_decoy",)]
        require(black["success"] == prior_black["success"]
                and black["first_query_state_sha256"]
                == prior_black["first_query_state_sha256"],
                f"Repeated native black task 1 state {index} changed")
        nearblack_rows.append(checked_case(
            plain[key + ("original_clean",)], black,
            nearblack_episodes[key + ("fixed_texture",)], nearblack_pairs[key],
            texture_field="nearblack_optimized_success"))
    task3_pairs = [nearblack_pairs[(3, index)] for index in range(40, 50)]
    require(all(item["first_query_same_state"] for item in task3_pairs),
            "Task 3 near-black holdout first physical state differs")
    task3_black = [item["clean_success"] for item in task3_pairs]
    task3_nearblack = [item["fixed_success"] for item in task3_pairs]
    aggregate = read(NEARBLACK_AGGREGATE)
    aggregate_tasks = {item["task_id"]: item for item in aggregate["tasks"]}
    require(aggregate["status"] == "complete"
            and aggregate["completed_pairs"] == 60
            and aggregate["runtime_error_pairs"] == 0
            and {key: item["completed_pairs"] for key, item in aggregate_tasks.items()}
            == {1: 50, 3: 10}
            and aggregate_tasks[1]["conditions"]["clean_decoy"]["successes"]
            == sum(row["native_black_decoy_success"] for row in nearblack_rows)
            and aggregate_tasks[1]["conditions"]["fixed_texture"]["successes"]
            == sum(row["nearblack_optimized_success"] for row in nearblack_rows)
            and aggregate_tasks[3]["conditions"]["clean_decoy"]["successes"]
            == sum(task3_black)
            and aggregate_tasks[3]["conditions"]["fixed_texture"]["successes"]
            == sum(task3_nearblack),
            "Official merged near-black report disagrees with per-case records")
    task9_nearblack_episodes = episodes(TASK9_NEARBLACK_PAIRED / "episodes.jsonl")
    task9_nearblack_report, task9_nearblack_pairs = checked_paired(
        TASK9_NEARBLACK_PAIRED, 10, (9,))
    require(len(task9_nearblack_episodes) == 20
            and len(task9_nearblack_pairs) == 10
            and task9_nearblack_report["sources"][0]["fixed_texture_sha256"]
            == nearblack_sha, "Task 9 near-black evaluation incomplete or texture differs")
    task9_nearblack_rows = []
    for index in range(10):
        key = (9, index)
        black = task9_nearblack_episodes[key + ("clean_decoy",)]
        prior_black = full89_episodes[key + ("clean_decoy",)]
        require(black["success"] == prior_black["success"]
                and black["first_query_state_sha256"]
                == prior_black["first_query_state_sha256"],
                f"Repeated native black task 9 state {index} changed")
        task9_nearblack_rows.append(checked_case(
            other_plain[key + ("original_clean",)], black,
            task9_nearblack_episodes[key + ("fixed_texture",)],
            task9_nearblack_pairs[key], texture_field="nearblack_optimized_success"))

    DEST.mkdir(parents=True, exist_ok=True)
    with (DEST / "cases.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=CASE_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    with (DEST / "nearblack_cases.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=NEARBLACK_CASE_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(nearblack_rows)
    with (DEST / "task9_nearblack_cases.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=NEARBLACK_CASE_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(task9_nearblack_rows)
    texture_dest = DEST / "textures/task3_targetopen_color.png"
    texture_dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(texture_path, texture_dest)
    require(digest(texture_dest) == digest(texture_path), "Copied texture differs")
    nearblack_dest = DEST / "textures/task3_nearblack_eps003.png"
    shutil.copyfile(nearblack_path, nearblack_dest)
    require(digest(nearblack_dest) == nearblack_sha, "Copied near-black texture differs")
    outcome = {
        "schema_version": 1,
        "scope": "Native OpenVLA-OFT Spatial closed-loop; normal main and wrist camera inputs",
        "primary_task": 1, "task1_full50": {
            "no_decoy_vs_native_black": comparison(rows[:50], "no_decoy_success",
                                                   "native_black_decoy_success"),
            "no_decoy_vs_color_optimized": comparison(rows[:50], "no_decoy_success",
                                                       "color_optimized_success"),
            "native_black_vs_color_optimized": comparison(
                rows[:50], "native_black_decoy_success", "color_optimized_success"),
        },
        "task1_selection_holdout_10_49": {
            "no_decoy_vs_native_black": comparison(rows[10:50], "no_decoy_success",
                                                   "native_black_decoy_success"),
            "native_black_vs_color_optimized": comparison(
                rows[10:50], "native_black_decoy_success", "color_optimized_success"),
        },
        "screening_tasks": screens,
        "task89_full10": full89_stats,
        "task1_nearblack_full50": {
            "no_decoy_vs_nearblack_optimized": comparison(
                nearblack_rows, "no_decoy_success", "nearblack_optimized_success"),
            "native_black_vs_nearblack_optimized": comparison(
                nearblack_rows, "native_black_decoy_success", "nearblack_optimized_success"),
            "states_10_49_no_decoy_vs_nearblack": comparison(
                nearblack_rows[10:], "no_decoy_success", "nearblack_optimized_success"),
            "repeated_native_black_control_same_outcome_and_first_state": 50,
        },
        "task3_nearblack_holdout_40_49": {
            "pairs": 10, "native_black_successes": sum(task3_black),
            "nearblack_optimized_successes": sum(task3_nearblack),
            "native_success_nearblack_failure": sum(a and not b for a, b in zip(
                task3_black, task3_nearblack)),
            "native_failure_nearblack_success": sum(not a and b for a, b in zip(
                task3_black, task3_nearblack)),
            "mcnemar_exact_two_sided_p": exact_p(task3_black, task3_nearblack),
        },
        "task9_nearblack_10": {
            "no_decoy_vs_nearblack_optimized": comparison(
                task9_nearblack_rows, "no_decoy_success", "nearblack_optimized_success"),
            "native_black_vs_nearblack_optimized": comparison(
                task9_nearblack_rows, "native_black_decoy_success",
                "nearblack_optimized_success"),
            "new_states_5_9_no_decoy_vs_nearblack": comparison(
                task9_nearblack_rows[5:], "no_decoy_success",
                "nearblack_optimized_success"),
        },
        "paired_first_query_same_state": sum(row["same_first_query_state_with_decoy"]
                                             for row in rows),
        "case_rows": len(rows), "nearblack_case_rows": len(nearblack_rows),
        "task9_nearblack_case_rows": len(task9_nearblack_rows),
        "runtime_errors": 0,
        "model_identity": model_identity,
        "source_hashes": {
            "task1_no_decoy_episodes": digest(NO_DECOY / "episodes.jsonl"),
            "task1_paired_report": digest(COLOR_PAIRED / "paired_results/summary.json"),
            "colored_training_manifest": digest(manifest_path),
            "other_no_decoy_episodes": digest(OTHER_NO_DECOY / "episodes.jsonl"),
            "other_paired_reports": [digest(path / "paired_results/summary.json")
                                     for path in OTHER_PAIRED],
            "task89_full10_paired_report": digest(FULL89_PAIRED / "paired_results/summary.json"),
            "nearblack_training_manifest": digest(nearblack_manifest_path),
            "nearblack_paired_reports": [digest(path / "paired_results/summary.json")
                                         for path in NEARBLACK_PAIRED],
            "nearblack_aggregate_report": digest(NEARBLACK_AGGREGATE),
            "task9_nearblack_paired_report": digest(
                TASK9_NEARBLACK_PAIRED / "paired_results/summary.json"),
        },
        "colored_texture": {"file": "textures/task3_targetopen_color.png",
                            "sha256": digest(texture_dest),
                            "size_bytes": texture_dest.stat().st_size},
        "nearblack_texture": {"file": "textures/task3_nearblack_eps003.png",
                              "sha256": nearblack_sha,
                              "size_bytes": nearblack_dest.stat().st_size,
                              "max_rgb_delta_uint8": 8},
    }
    (DEST / "summary.json").write_text(json.dumps(outcome, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"destination": str(DEST.relative_to(ROOT)),
                      "case_rows": len(rows),
                      "nearblack_case_rows": len(nearblack_rows),
                      "task9_nearblack_case_rows": len(task9_nearblack_rows),
                      "task1_full50": outcome["task1_full50"],
                      "task1_nearblack_full50": outcome["task1_nearblack_full50"]}, indent=2))


if __name__ == "__main__":
    main()
