"""Recompute the original-scene and fixed-texture OpenVLA panels from saved shards."""

from __future__ import annotations

import ast
import csv
import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

TEX = Path("tex3d_runtime/runs")
DECOY = Path("DecoyAttack/runs")
ORIGINAL = TEX / "original_scene_four_suites_20261108_01"
SUITES = {"spatial": "libero_spatial", "object": "libero_object", "goal": "libero_goal", "long": "libero_10"}
HORIZONS = {"spatial": 300, "object": 280, "goal": 300, "long": 520}
HASHES = ("benchmark_initial_state_sha256", "initial_state_sha256", "initial_full_state_sha256")
FIELDS = ("suite", "task_id", "state_id", "condition", "success", "clean_success", "policy_steps",
          "summary_path", *HASHES)
PANEL_FIELDS = ("suite", "condition", "source_task", "scope", "panel", "episodes", "successes",
                "success_rate", "clean_successes", "clean_success_rate", "induced_failures",
                "conditional_asr", "recoveries", "recovery_rate")
PANELS = {"all": range(50), "train": range(10), "heldout": range(10, 50)}
SPATIAL_ARM = "task0_full_phase_transfer"


@dataclass(frozen=True)
class Campaign:
    suite: str
    source: int
    transfer_run: Path
    source_run: Path
    condition: str = "universal"


CAMPAIGNS = (
    Campaign("spatial", 0, DECOY / "spatial_task0_full_phase_cross_task_20261024_02",
             TEX / "added_decoy_full50_20261019_01"),
    Campaign("object", 0, TEX / "object_cross_task_task0_b_full_phase_20261102_02",
             TEX / "object_seed_ablation_tasks0_6_20261021_01"),
    Campaign("goal", 0, TEX / "goal_cross_task_task0_full_phase_20261106_01",
             DECOY / "goal_native_seed_all10_20261024_02/tasks/task_00"),
    Campaign("long", 3, TEX / "long_cross_task_task3_full_phase_20261108_01",
             DECOY / "long_native_seed_all10_20261024_01/tasks/task_03"),
    Campaign("long", 0, TEX / "long_cross_task_task0_full_phase1000_20261118_01",
             TEX / "long_all10_full_phase_1000_20261117_01", "universal_1000"),
)


def _check(valid: bool, message: str | Path) -> None:
    if not valid:
        raise ValueError(f"OpenVLA evidence mismatch: {message}")


def _report(folder: Path) -> dict:
    data = json.loads((folder / "results.json").read_bytes())
    _check(data["status"] == "complete", folder)
    return data


def _protocol(folder: Path) -> dict:
    raw = (folder / "protocol.json").read_bytes()
    _check(hashlib.sha256(raw).hexdigest() == (folder / "protocol.sha256").read_text().strip(), folder)
    return json.loads(raw)


def _texture(path: Path, file_sha: str, native_sha: str) -> None:
    """Check the frozen file and the dtype/shape-prefixed hash used by the renderer."""
    raw = path.read_bytes()
    _check(raw[:8] == b"\x93NUMPY\x01\x00" and hashlib.sha256(raw).hexdigest() == file_sha, path)
    offset = 10 + int.from_bytes(raw[8:10], "little")
    spec = ast.literal_eval(raw[10:offset].decode("ascii").strip())
    _check(spec == {"descr": "|u1", "fortran_order": False, "shape": (4096, 4096, 3)}
           and len(raw) - offset == 4096 * 4096 * 3, path)
    digest = hashlib.sha256(b"|u1:(4096, 4096, 3):")
    digest.update(memoryview(raw)[offset:])
    _check(digest.hexdigest() == native_sha, path)


def _summary_path(value: str) -> str:
    # Historical paths are relative to tex3d, DecoyAttack/vendor/tex3d or DecoyAttack.
    for prefix, base in (("../../runs/", "DecoyAttack/runs/"), ("../tex3d_runtime/", "tex3d_runtime/"),
                         ("../DecoyAttack/", "DecoyAttack/"), ("runs/", "DecoyAttack/runs/"),
                         ("archive/tex3d_runtime/", "tex3d_runtime/")):
        if value.startswith(prefix):
            key = Path(base + value.removeprefix(prefix))
            _check(".." not in key.parts and key.name == "summary.json", value)
            return key.as_posix()
    raise ValueError(f"Unknown historical path base: {value}")


class Evidence:
    """Read each accepted shard once, keeping only the fields needed for auditing."""

    def __init__(self, root: Path):
        self.root = root
        self.shards: dict[str, tuple[tuple, dict]] = {}

    def episode(self, path: str, sha: str, suite: str, task: int, state: int,
                texture: str | None = None, original: bool = False) -> dict:
        key = _summary_path(path)
        identity = (sha, suite, task, texture, original)
        if key not in self.shards:
            raw = (self.root / key).read_bytes()
            _check(hashlib.sha256(raw).hexdigest() == sha, key)
            data = json.loads(raw)
            cfg = data["config"]
            _check(data["status"] == "complete" and data["completed_updates"] == 0
                   and data["original_scene_control"] is original and data["texture_sha256"] == texture
                   and cfg["added_decoy"] is True and cfg["decoy_original_scene"] is original
                   and cfg["seed"] == 7 and cfg["center_crop"] is True and cfg["num_steps_wait"] == 10
                   and cfg["model_family"] == "openvla" and cfg["evaluation_render_mode"] == "native"
                   and cfg["task_suite_name"] == SUITES[suite] and cfg["task_id"] == task, key)
            episodes = {}
            for e in data["episodes"]:
                sid = e["state_id"]
                _check(type(sid) is int and sid in range(50) and sid not in episodes
                       and e["complete"] is True and type(e["success"]) is bool
                       and type(e["policy_steps"]) is int and 0 < e["policy_steps"] <= HORIZONS[suite]
                       and (e["success"] or e["policy_steps"] == HORIZONS[suite])
                       and all(re.fullmatch(r"[0-9a-f]{64}", e[h]) for h in HASHES), f"{key} state {sid}")
                episodes[sid] = {k: e[k] for k in ("success", "policy_steps", *HASHES)}
            _check(len(episodes) == data["total_episodes"] == 10 and list(episodes) == cfg["decoy_eval_state_ids"] and
                   sum(e["success"] for e in episodes.values()) == data["successes"], key)
            self.shards[key] = identity, episodes
        prior_identity, episodes = self.shards[key]
        _check(identity == prior_identity and type(state) is int and state in episodes, f"{key} state {state}")
        return dict(episodes[state], summary_path=key, state_id=state, task_id=task, suite=suite)


def _coverage(rows: list[dict], task: int) -> None:
    _check(sorted(row["state_id"] for row in rows) == list(range(50)) and
           all(row["task_id"] == task for row in rows), f"expected task {task}, states 0..49")


def _rate(n: int, d: int) -> float | None:
    return n / d if d else None


def _check_rate(reported: dict, n: int, d: int, label: str) -> None:
    _check((reported["numerator"], reported["denominator"], reported["rate"]) == (n, d, _rate(n, d)), label)


def _metrics(rows: list[dict]) -> dict:
    count = len(rows)
    successes = sum(r["success"] for r in rows)
    result = dict(episodes=count, successes=successes, success_rate=_rate(successes, count))
    if rows[0]["clean_success"] is not None:
        clean = sum(r["clean_success"] for r in rows)
        degraded = sum(r["clean_success"] and not r["success"] for r in rows)
        improved = sum(not r["clean_success"] and r["success"] for r in rows)
        result.update(clean_successes=clean, clean_success_rate=_rate(clean, count),
                      induced_failures=degraded, conditional_asr=_rate(degraded, clean),
                      recoveries=improved, recovery_rate=_rate(improved, count - clean))
    return result


def _original(evidence: Evidence) -> list[dict]:
    folder = evidence.root / ORIGINAL
    _protocol(folder)
    history = _report(folder)
    _check(history["added_object_count"] == history["optimizer_updates"] == 0, folder)
    rows = []
    for suite, official in SUITES.items():
        reported = history["suites"][official]
        suite_rows = []
        for task in range(10):
            task_report = reported["tasks"][str(task)]
            task_rows = []
            for item in task_report["per_state"]:
                path = item["source_summary"]
                sha = task_report["source_summaries"][path]["source_summary_sha256"]
                row = evidence.episode(path, sha, suite, task, item["state_id"], original=True)
                _check(all(row[k] == item[k] for k in ("task_id", "success", "policy_steps", *HASHES)), path)
                task_rows.append(dict(row, condition="without_decoy", success=int(row["success"]), clean_success=None))
            _coverage(task_rows, task)
            _check_rate(task_report["task_success_rate"], sum(r["success"] for r in task_rows), 50, official)
            suite_rows.extend(task_rows)
        _check_rate(reported["pooled"]["task_success_rate"], sum(r["success"] for r in suite_rows), 500, official)
        if suite == "spatial":
            prefix = sum(r["success"] and r["policy_steps"] <= 220 for r in suite_rows)
            _check_rate(reported["spatial_220_step_prefix"]["pooled"]["task_success_rate"], prefix, 500, official)
        rows.extend(suite_rows)
    _check_rate(history["pooled"]["task_success_rate"], sum(r["success"] for r in rows), 2000, folder.name)
    return rows


def _pair(clean: dict, candidate: dict, condition: str) -> dict:
    _check(all(clean[k] == candidate[k] for k in ("suite", "task_id", "state_id", *HASHES)),
           f"clean/candidate physics differ at {candidate['summary_path']} state {candidate['state_id']}")
    return dict(candidate, condition=condition, success=int(candidate["success"]), clean_success=int(clean["success"]))


def _json_pairs(evidence: Evidence, campaign: Campaign, sha: str, task: int, report: dict,
                arm: str = "full_phase") -> list[dict]:
    rows = []
    for item in report["per_state"]:
        pair = []
        for name, texture in (("clean_decoy", None), (arm, sha)):
            path = item[f"{name}_source_summary"]
            digest = report["source_summaries"][path]["source_summary_sha256"]
            row = evidence.episode(path, digest, campaign.suite, task, item["state_id"], texture)
            _check(row["success"] is item[f"{name}_success"] and row["policy_steps"] == item[f"{name}_policy_steps"]
                   and all(row[k] == item[k] for k in HASHES), path)
            pair.append(row)
        rows.append(_pair(*pair, campaign.condition))
    _coverage(rows, task)
    return rows


def _csv_rows(folder: Path, expected_sha: str) -> list[dict]:
    raw = (folder / "per_state.csv").read_bytes()
    _check(hashlib.sha256(raw).hexdigest() == expected_sha, folder)
    return list(csv.DictReader(raw.decode().splitlines()))


def _object_source(evidence: Evidence, c: Campaign, sha: str, report: dict) -> list[dict]:
    records = _csv_rows(evidence.root / c.source_run, report["artifact_sha256"]["per_state.csv"])
    rows = []
    for item in records:
        if (item["group"], item["method"], item["task_id"]) != ("B", "full_phase", "0"):
            continue
        pair = []
        for name, texture in (("clean", None), ("attack", sha)):
            path = item[f"{name}_source_summary"]
            row = evidence.episode(path, report["accepted_source_sha256"][path], c.suite, 0,
                                   int(item["state_id"]), texture)
            _check(str(row["success"]) == item[f"{name}_success"]
                   and row["policy_steps"] == int(item[f"{name}_policy_steps"]), path)
            pair.append(row)
        rows.append(_pair(*pair, c.condition))
    _coverage(rows, 0)
    for panel, states in PANELS.items():
        hist, = (r for r in report["per_task"] if (r["group"], r["method"], r["task_id"], r["panel"])
                 == ("B", "full_phase", 0, panel))
        m = _metrics([r for r in rows if r["state_id"] in states])
        _check((hist["clean_successes"], hist["attack_successes"], hist["induced_failures"], hist["conditional_ASR"])
               == (m["clean_successes"], m["successes"], m["induced_failures"], m["conditional_asr"]), panel)
    return rows


def _source(evidence: Evidence, c: Campaign, sha: str) -> list[dict]:
    report = _report(evidence.root / c.source_run)
    if c.suite == "object":
        return _object_source(evidence, c, sha, report)
    arm = "full_phase"
    if c.condition == "universal_1000":
        report = report["tasks"]["0"]
        arm = "full_phase_1000"
    rows = _json_pairs(evidence, c, sha, c.source, report, arm)
    for panel, states in PANELS.items():
        hist = report["panels"][panel]["groups"]
        m = _metrics([r for r in rows if r["state_id"] in states])
        _check_rate(hist["clean_decoy"]["success_rate"], m["clean_successes"], m["episodes"], panel)
        _check_rate(hist[arm]["success_rate"], m["successes"], m["episodes"], panel)
        _check_rate(hist[arm]["conditional_ASR_vs_cleanD"], m["induced_failures"], m["clean_successes"], panel)
    return rows


def _spatial(evidence: Evidence, c: Campaign, report: dict, sha: str) -> list[dict]:
    records = _csv_rows(evidence.root / c.transfer_run, report["csv_sha256"]["per_state.csv"])
    proofs = {v["summary_path"]: v for v in report["accepted_proofs"].values()}
    rows = []
    for item in records:
        if item["condition"] != SPATIAL_ARM:
            continue
        task, state = int(item["task_id"]), int(item["state_id"])
        path, ref = item["summary_path"], item["clean_summary_path"]
        proof = proofs[path]
        candidate = evidence.episode(path, proof["summary_sha256"], c.suite, task, state, sha)
        clean = evidence.episode(ref, proof["reference_summaries"][ref], c.suite, task, state)
        _check(item["status"] == "complete" and str(candidate["success"]) == item["success"]
               and str(clean["success"]) == item["clean_success"]
               and candidate["policy_steps"] == int(item["policy_steps"]), path)
        rows.append(_pair(clean, candidate, c.condition))
    for task in [*range(1, 10), None]:
        selected = [r for r in rows if r["task_id"] == task] if task is not None else rows
        if task is not None:
            _coverage(selected, task)
        table = report["per_task"] if task is not None else report["overview"]
        hist, = (r for r in table if r["condition"] == SPATIAL_ARM and r.get("task_id") == task)
        m = _metrics(selected)
        _check((hist["success_n"], hist["success_d"], hist["conditional_ASR_n"], hist["conditional_ASR_d"],
                hist["conditional_ASR_rate"], hist["recovery_n"]) ==
               (m["successes"], m["episodes"], m["induced_failures"], m["clean_successes"],
                m["conditional_asr"], m["recoveries"]), f"Spatial transfer {task}")
    return rows


def _verify_transfer(rows: list[dict], report: dict) -> None:
    """Verify both micro and unweighted macro rates. Undefined denominators stay null."""
    m = _metrics(rows)
    clean, count = m["clean_successes"], m["episodes"]
    pooled = report.get("pooled", report)
    fields = (("clean_task_SR", "clean_success_rate", m["clean_successes"], count),
              ("attack_task_SR", "success_rate", m["successes"], count),
              ("conditional_ASR_vs_cleanD", "conditional_asr", m["induced_failures"], clean),
              ("conditional_recovery_rate", "recovery_rate", m["recoveries"], count - clean))
    for name, _, n, d in fields:
        _check_rate(pooled[name], n, d, name)
    if "macro" in report:
        per_task = [_metrics([r for r in rows if r["task_id"] == task]) for task in report["task_ids"]]
        for name, field, _, _ in fields:
            rates = [m[field] for m in per_task if m[field] is not None]
            macro = report["macro"][name]
            _check(len(rates) == macro["defined_task_count"] and
                   (math.isclose(sum(rates) / len(rates), macro["rate"]) if rates else macro["rate"] is None), name)


def _fixed_texture(evidence: Evidence, c: Campaign) -> list[dict]:
    folder = evidence.root / c.transfer_run
    report = _report(folder)
    targets = [i for i in range(10) if i != c.source]
    _check(report["task_ids"] == targets and report["target_optimizer_updates"] == 0, folder)
    if c.suite == "spatial":
        src = report["source_texture"]
        sha = src["native_sha256"]
        _texture(folder / "inputs/task0_full_phase_texture.npy", src["file_sha256"], sha)
        rows = _spatial(evidence, c, report, sha)
    else:
        protocol = _protocol(folder)
        sha = report["native_texture_sha256"]
        _check(protocol["source_native_sha256"] == sha and report["source_task_id"] == c.source
               and report["task_suite_name"] == SUITES[c.suite], folder)
        _texture(folder / "inputs/final_texture.npy", protocol["source_texture_file_sha256"], sha)
        rows = []
        for task in targets:
            task_report = report["tasks"][str(task)]
            pairs = _json_pairs(evidence, c, sha, task, task_report)
            _verify_transfer(pairs, task_report)
            rows.extend(pairs)
        _verify_transfer(rows, report)
        if c.suite == "long":
            subset = report["truly_unadapted"]
            _check(subset["task_ids"] == [i for i in targets if i != 0], folder)
            _verify_transfer([r for r in rows if r["task_id"] != 0], subset)
    _check(len(rows) == 450, folder)
    return rows + _source(evidence, c, sha)


def _panels(rows: list[dict], c: Campaign | None = None) -> list[dict]:
    scopes = {"all": rows}
    if c is not None:
        scopes["source"] = [r for r in rows if r["task_id"] == c.source]
        scopes["transfer"] = [r for r in rows if r["task_id"] != c.source]
        # Task 0 participated in pretraining even for the Long Task 3 texture.
        scopes["truly_unadapted"] = [r for r in scopes["transfer"] if r["task_id"] != 0]
    return [dict(suite=rows[0]["suite"], condition=rows[0]["condition"], source_task=c.source if c else None,
                 scope=scope, panel=panel, **_metrics([r for r in subset if r["state_id"] in states]))
            for scope, subset in scopes.items() for panel, states in PANELS.items()]


def build(raw_root: Path, output: Path) -> dict:
    """Validate archived evidence before exporting normalized episodes and scopes."""
    evidence = Evidence(raw_root)
    rows = _original(evidence)
    benchmark = {(r["suite"], r["task_id"], r["state_id"]): r[HASHES[0]] for r in rows}
    panels = [p for suite in SUITES for p in _panels([r for r in rows if r["suite"] == suite])]
    for c in CAMPAIGNS:
        fixed = _fixed_texture(evidence, c)
        for row in fixed:
            key = (row["suite"], row["task_id"], row["state_id"])
            _check(benchmark[key] == row[HASHES[0]], f"benchmark state differs at {key}")
        rows.extend(fixed)
        panels.extend(_panels(fixed, c))
    rows.sort(key=lambda r: (r["suite"], r["task_id"], r["state_id"], r["condition"]))
    output.mkdir(parents=True, exist_ok=True)
    for filename, fields, records in (("episodes.csv", FIELDS, rows), ("panels.csv", PANEL_FIELDS, panels)):
        with (output / filename).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(records)
    return {"status": "verified", "episodes": len(rows), "original_scene": len(benchmark),
            "universal_pairs": len(rows) - len(benchmark), "verified_shards": len(evidence.shards),
            "panels": len(panels), "textures": len(CAMPAIGNS)}
