"""Extract immutable OpenVLA options from recorded commands without importing ML packages."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEX = Path("tex3d_runtime/runs")
DECOY = Path("DecoyAttack/runs")
SPATIAL = TEX / "added_decoy_spatial_tasks1_9_20261019_01"
FULL50 = TEX / "added_decoy_full50_20261019_01"
SEED_ONLY = TEX / "spatial_seed_only_all10_20261021_01"
OBJECT = TEX / "added_decoy_other_suites_20261020_01/libero_object"
PART = TEX / "object_seed_ablation_tasks0_6_20261021_01"
REMAINING = TEX / "object_seed_ablation_all10_20261021_01"
GOAL = DECOY / "goal_native_seed_all10_20261024_02"
LONG = DECOY / "long_native_seed_all10_20261024_01"
LONG_1000 = TEX / "long_all10_full_phase_1000_20261117_01"
WITHOUT = TEX / "original_scene_four_suites_20261108_01"
DYNAMIC = {"pretrained_checkpoint", "local_log_dir", "decoy_eval_state_ids", "num_trials_per_task",
           "decoy_init_texture_path", "load_texture_path"}


def job(run, label, attempt=1):
    return run / "jobs" / label / f"attempt_{attempt:03d}/command.json"


def references():
    yield "object_seed", job(PART, "b_seed_5000")
    yield "goal_seed", job(DECOY / "goal_native_seed_all10_20261023_01", "goal_task0_seed_5000")
    yield "long_seed", job(LONG, "task0_seed_5000")
    for suite, run in [("libero_object", OBJECT), ("libero_goal", GOAL),
                       ("libero_10", LONG), ("libero_spatial", SPATIAL)]:
        for task in range(10):
            label = f"task_{task:02d}"
            key = f"{suite}/{task}/"
            yield key + "original", job(WITHOUT, f"{suite}_{label}_eval_00")
            if suite == "libero_spatial":
                yield key + "evaluate", job(SEED_ONLY, label + "_seed_only_eval_00")
                if task == 0:
                    yield key + "clean", FULL50 / "jobs/clean_decoy_01/command.json"
                    yield key + "texture", FULL50 / "jobs/full_phase_01/command.json"
                    for mode in ("full_phase", "refresh"):
                        yield key + mode, TEX / f"added_decoy_adaptation_{mode}_20261019_03/train/train_command.json"
                    continue
            if suite == "libero_10":
                yield key + "full_phase_1000", job(LONG_1000, label + "_train_1000", 2 if task == 8 else 1)
            yield key + "clean", job(run, label + "_clean_decoy_eval_00")
            training, prefix = run, label
            if suite == "libero_object":
                training, prefix = (PART if task in (0, 6) else REMAINING), "b_" + label
            yield key + "texture", job(training, prefix + "_full_phase_eval_00")
            for mode in ("full_phase", "refresh"):
                yield key + mode, job(training, prefix + "_" + mode + "_train")


def parse(value):
    try:
        return ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return value


def freeze(source):
    rows = {}
    for name, path in references():
        payload = (source / path).read_bytes()
        argv = json.loads(payload)
        args = argv[argv.index("--pretrained_checkpoint"):]
        params = dict(zip((key.removeprefix("--") for key in args[::2]), args[1::2], strict=True))
        if len(params) * 2 != len(args):
            raise ValueError(f"Duplicate options in {path}")
        frozen = {k: v for k, v in params.items() if k not in DYNAMIC}
        rows[name] = dict(source=str(path), source_sha256=hashlib.sha256(payload).hexdigest(),
                          configuration_status="recorded_configuration",
                          options_sha256=hashlib.sha256(json.dumps(frozen, sort_keys=True).encode()).hexdigest(),
                          config={k: parse(v) for k, v in frozen.items()})
    common = {k: v for k, v in rows["object_seed"]["config"].items()
              if all(r["config"].get(k) == v for r in rows.values())}
    for row in rows.values():
        row["config"] = {k: v for k, v in row["config"].items() if k not in common}
    return {"schema": "vladecoy_openvla_profiles_v2", "common": common, "profiles": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "data/raw")
    parser.add_argument("--output", type=Path, required=True, help="New JSON file. Does not overwrite profiles.")
    args = parser.parse_args()
    result = freeze(args.source)
    with args.output.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print(f"Reconstructed {len(result['profiles'])} profiles")
