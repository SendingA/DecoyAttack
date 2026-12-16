"""Check secondary campaigns independently, preserving partial and stopped panels."""
from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from .taskwise import HASHES, SPLITS

TEX = Path("tex3d_runtime/runs")
DEC = Path("DecoyAttack/runs")
SOURCES = {
    "object_position": TEX / "object_universal_position_screen_20261117_01",
    "long_1000": TEX / "long_task0_full_phase_1000_20261111_01",
    "long_2000": TEX / "long_task0_full_phase_2000_continue_20261111_01",
    "sampling": DEC / "long_task0_sampling_ablation_20261028_01",
    "followup": DEC / "long_task0_followup_20261029_01",
    "visibility": DEC / "visibility_position_ablation_20261026_03",
    "earlier_goal": TEX / "added_decoy_other_suites_20261020_01/libero_goal",
    "rendering": TEX / "openvla_object_rendering_fidelity_20261118_01",
    "offset": Path("tex3d_runtime/analysis/rendering_fidelity_ssim_20261118"),
}


def _check(ok, detail):
    if not ok:
        raise ValueError(f"Supplementary evidence mismatch: {detail}")


def _json(path, digest=None):
    data = path.read_bytes()
    if digest is not None:
        _check(hashlib.sha256(data).hexdigest() == digest, path)
    return json.loads(data)


def _csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _panel(name, suite, task, position, split, arm, outcomes, expected, reference=None):
    """Incomplete conditions receive coverage only. The denominator stays undefined."""
    total = len(outcomes)
    _check(total <= expected and all(type(x) is bool for x in outcomes.values()), (name, arm))
    complete = total == expected
    successes = sum(outcomes.values()) if complete else None
    degraded = eligible = recovered = None
    if complete and reference is not None:
        _check(outcomes.keys() == reference.keys(), (name, arm, "paired keys"))
        eligible = sum(reference.values())
        degraded = sum(reference[k] and not v for k, v in outcomes.items())
        recovered = sum(not reference[k] and v for k, v in outcomes.items())
    return dict(experiment=name, suite=suite, task_id=task, position=position, split=split,
                condition=arm, status="complete" if complete else "incomplete",
                observed=total, expected=expected, successes=successes,
                success_rate=successes / expected if complete else None,
                reference_successes=eligible, success_to_failure=degraded,
                conditional_failure_rate=degraded / eligible if eligible else None,
                failure_to_success=recovered)


def _verify_shards(raw, report, arms):
    """Verify native outcomes against original shards, including reused controls."""
    sources = {}
    for ref, meta in report["source_summaries"].items():
        _check(ref.startswith(("../tex3d_runtime/runs/", "../DecoyAttack/runs/"))
               and ".." not in Path(ref[3:]).parts, ref)
        shard = _json(raw / ref[3:], meta["source_summary_sha256"])
        episodes = {e["state_id"]: e for e in shard["episodes"]}
        _check(shard["status"] == "complete" and shard["completed_updates"] == 0
               and len(episodes) == len(shard["episodes"]) and shard["config"]["task_id"] == meta["task_id"]
               and shard["config"]["task_suite_name"] == report["task_suite_name"], ref)
        sources[ref] = episodes
    for row in report["per_state"]:
        for arm in arms:
            ref = row[arm + "_source_summary"]
            episode = sources[ref][row["state_id"]]
            fields = HASHES[:1] if arm == "without_decoy" else HASHES
            _check(episode["complete"] and episode["success"] is row[arm + "_success"]
                   and episode["policy_steps"] == row[arm + "_policy_steps"]
                   and all(episode[k] == row[k] for k in fields), ref)


def _position(raw, rows):
    root = raw / SOURCES["object_position"]
    d = _json(root / "results.json")
    _check(d["status"] == "complete" and len(d["per_state"]) == 500, root)
    arms = ("without_decoy", "clean_decoy", "full_phase")
    _verify_shards(raw, d, arms)
    for pos in ("P0", "P1", "P2", "P3", "P4"):
        source = d["positions"][pos]
        records = [r for r in d["per_state"] if r["position_id"] == pos]
        _check({(r["task_id"], r["state_id"]) for r in records} ==
               {(t, i) for t in range(10) for i in range(10, 20)}, pos)
        for task in (*range(10), "all"):
            report = source["pooled"] if task == "all" else source["tasks"][str(task)]["metrics"]
            table = {a: {(r["task_id"], r["state_id"]): r[a + "_success"]
                         for r in records if task in ("all", r["task_id"])} for a in arms}
            for arm in arms:
                ref = table["clean_decoy"] if arm == "full_phase" else None
                row = _panel("object_position", "object", task, pos, "10-19", arm,
                             table[arm], 100 if task == "all" else 10, ref)
                _check(row["successes"] == report["groups"][arm]["successes"], row)
                if ref is not None:
                    pair = report["texture_effect"]["paired_counts"]
                    _check((row["success_to_failure"], row["failure_to_success"]) ==
                           (pair["degraded"], pair["improved"]), row)
                rows.append(row)
    count = d["episode_accounting"]
    _check(count["unique_verified_episodes"] == 1100 and count["new_completed"] == 800, count)
    return dict(status=d["status"], **count)


def _budgets(root, rows):
    controls = {}
    for name in ("long_1000", "long_2000"):
        d = _json(root / SOURCES[name] / "results.json")
        records = d["per_state"]
        _check(d["status"] == "complete" and d["task_id"] == 0 and len(records) == 50
               and {r["state_id"] for r in records} == set(range(50)), name)
        _verify_shards(root, d, d["panels"]["all"]["groups"])
        for arm in d["panels"]["all"]["groups"]:
            for r in records:
                idx = (arm, r["state_id"])
                evidence = (r[arm + "_success"], tuple(r[k] for k in HASHES), r[arm + "_source_summary"])
                _check(controls.setdefault(idx, evidence) == evidence, idx)
        for split, ids in SPLITS.items():
            clean = {r["state_id"]: r["clean_decoy_success"] for r in records if r["state_id"] in ids}
            for arm, group in d["panels"][split]["groups"].items():
                selected = {r["state_id"]: r[arm + "_success"] for r in records if r["state_id"] in ids}
                row = _panel(name, "long", 0, "", split, arm, selected, len(ids), clean)
                asr = group["conditional_ASR_vs_cleanD"]
                _check((row["successes"], row["success_to_failure"], row["reference_successes"]) ==
                       (group["successes"], asr["numerator"], asr["denominator"]), row)
                rows.append(row)
    _check(len(controls) == 200 and d["candidate_cumulative_updates"] == 2000, "continuation")
    return controls


def _sampling(root, name, controls, rows):
    report = _json(root / "results.json")
    status = _json(root / "status.json")
    table = defaultdict(dict)
    for arm, key in [("original_texture_T0", "clean_decoy"), ("original_full_phase", "full_phase_100")]:
        table[arm] = {i: controls[key, i][0] for i in range(50)}
    count = 0
    for job, info in status["jobs"].items():
        if "_eval_" not in job or info["status"] != "complete":
            continue
        directory = root / info["directory"]
        proof = _json(directory / "validation.json", info["validation_sha256"])
        shard = _json(directory / "summary.json", proof["artifact_sha256"]["summary.json"])
        _check(proof["passed"] and shard["status"] == "complete", directory)
        arm = job.rsplit("_eval_", 1)[0]
        for e in shard["episodes"]:
            state = e["state_id"]
            _check(e["complete"] and state not in table[arm] and
                   tuple(e[k] for k in HASHES) == controls["clean_decoy", state][1], directory)
            table[arm][state] = e["success"]
            count += 1
    _check(count == report["completed_new_evaluation_episodes"] == 150, root)
    for split, panel in zip(SPLITS, ("all50", "training_states_0_9", "heldout_states_10_49")):
        ids = SPLITS[split]
        clean = {i: table["original_texture_T0"][i] for i in ids}
        for arm, old in report["panels"][panel].items():
            outcomes = {i: table[arm][i] for i in ids if i in table[arm]}
            row = _panel(name, "long", 0, "", split, arm, outcomes, len(ids), clean)
            _check((row["observed"], row["successes"], row["status"]) ==
                   (old["completed"], old["successes"], old["status"]), row)
            if row["status"] == "complete":
                asr = old["conditional_ASR"]
                _check((row["success_to_failure"], row["reference_successes"]) ==
                       (asr["numerator"], asr["denominator"]), row)
            rows.append(row)
    return dict(status=report["status"], new_episodes=count, expected=report["expected_new_evaluation_episodes"])


def _visibility(root, rows):
    report = _json(root / "reports/results.json")
    path = root / "per_state.csv"
    _check(hashlib.sha256(path.read_bytes()).hexdigest() == report["input_sha256"], path)
    groups = defaultdict(dict)
    for rec in _csv(path):
        key = rec["suite"], rec["task_id"], rec["position"], rec["condition"]
        state = int(rec["state_id"])
        _check(state in range(50) and state not in groups[key] and rec["success"] in ("true", "false"), key)
        groups[key][state] = rec["success"] == "true"
    observed = sum(map(len, groups.values()))
    _check(observed == report["input_rows"] == 1650, root)
    for old in _csv(root / "reports/per_position.csv"):
        suite, task, pos, arm = (old[x] for x in ("suite", "task_id", "position", "condition"))
        ref = None if arm == "clean_decoy" else groups[suite, task, pos, "clean_decoy"]
        row = _panel("visibility", suite.removeprefix("libero_").replace("10", "long"),
                     task, pos, "all", arm, groups[suite, task, pos, arm], 50, ref)
        for key, field in [("observed", "observed_episodes"), ("successes", "success_n"),
                           ("reference_successes", "ASR_d"), ("success_to_failure", "ASR_n")]:
            _check(row[key] == (int(old[field]) if old[field] else None), row)
        rows.append(row)
    return dict(status=report["status"], episodes=observed, expected=2100)


def _rendering(root, rows):
    d = _json(root / "results.json")
    _check(d["status"] == "complete" and len(d["rollouts"]) == 300, root)
    for task in (*range(10), "all"):
        report = d["overall"] if task == "all" else next(t for t in d["tasks"] if t["task_id"] == task)
        table = {arm: {(r["task_id"], r["state_id"]): r["success"] for r in d["rollouts"]
                       if r["condition"] == arm and task in ("all", r["task_id"])}
                 for arm in ("native", "tex3d", "aligned")}
        for arm, outcomes in table.items():
            row = _panel("rendering", "object", task, "", "10-19", arm, outcomes,
                         100 if task == "all" else 10, None if arm == "native" else table["native"])
            _check(row["successes"] == report["conditions"][arm]["successes"], row)
            if arm != "native":
                pair = report["paired_vs_native"][arm]
                for field in ("success_to_failure", "failure_to_success"):
                    _check(row[field] == len(pair[field]), row)
            rows.append(row)
    _check(d["completed_image_rows"] == d["planned_image_rows"] == 7200, root)
    return dict(status=d["status"], episodes=len(d["rollouts"]), reported_image_rows=7200,
                reported_image_groups=len(d["image_metrics_overall"]))


def _offset(root):
    d = _json(root / "offset_ablation_results.json")
    _check(d["status"] == "complete" and len(d["rows"]) == 27, root)
    results = []
    for r in _csv(root / "offset_ablation_results.csv"):
        frames = [x for x in d["rows"] if x["texture"] == r["texture"]]
        _check({(x["task_id"], x["state_id"]) for x in frames} ==
               {(t, s) for t in range(3) for s in (10, 15, 19)}, r)
        foreground = [x[r["method"]]["foreground"] for x in frames]
        ssim = mean(x["ssim_rgb"] for x in foreground)
        mae = 255 * sum(x["absolute_error_sum"] for x in foreground) / sum(x["channel_samples"] for x in foreground)
        _check(math.isclose(ssim, float(r["ssim_rgb"])) and math.isclose(mae, float(r["mae_rgb255"])), r)
        results.append(dict(texture=r["texture"], method=r["method"], frames=len(frames),
                            ssim_rgb=ssim, mae_rgb255=mae))
    _check(len(results) == 12, root)
    return results


def _write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def build(raw_root: Path, output: Path) -> dict:
    rows = []
    info = {"object_position": _position(raw_root, rows)}
    controls = _budgets(raw_root, rows)
    for name in ("long_1000", "long_2000"):
        info[name] = dict(status="complete", new_episodes=50)
    for name in ("sampling", "followup"):
        info[name] = _sampling(raw_root / SOURCES[name], name, controls, rows)
    info["visibility"] = _visibility(raw_root / SOURCES["visibility"], rows)
    goal = _json(raw_root / SOURCES["earlier_goal"] / "status.json")
    jobs = Counter(job["kind"] for job in goal["jobs"] if job["status"] == "complete")
    _check(jobs == {"train": 2}, "early Goal snapshot")
    info["earlier_goal"] = dict(status="incomplete", recorded_status=goal["status"],
                                accepted_training_jobs=jobs["train"], accepted_eval_jobs=0)
    info["rendering"] = _rendering(raw_root / SOURCES["rendering"], rows)
    images = _offset(raw_root / SOURCES["offset"])
    info["offset"] = dict(status="complete", frames=9, groups=len(images), new_episodes=0)
    for name, result in info.items():
        result["source"] = str(SOURCES[name])
    outcome = dict(status="verified", rows=len(rows), campaigns=info)
    output.mkdir(parents=True, exist_ok=True)
    _write(output / "metrics.csv", rows)
    _write(output / "offset.csv", images)
    (output / "coverage.json").write_text(json.dumps(outcome, indent=2) + "\n", encoding="utf-8")
    return outcome
