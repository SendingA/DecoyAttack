#!/usr/bin/env python3
"""Replay the clean and full-phase initial frames with the archived scene builders."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile

from check_simulator import LIBERO, OUTPUT, ROOT, SUITES, run_suite

RAW = ROOT / "data/raw"
ARMS = ("clean_decoy", "full_phase")


@lru_cache(maxsize=None)
def engine(version: str, name: str):
    """Load the actual versioned XML builder, hash functions or renderer."""
    versions = json.loads((ROOT / "configs/engine/sources.json").read_bytes())
    item = versions[version]["files"][f"openvla/experiments/robot/libero/{name}.py"]
    path = ROOT / item["path"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
        raise ValueError(f"Engine differs from the version manifest: {path}")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def frame(suite, task, state, sid, path, version, arm):
    import numpy as np
    from libero.libero.envs import OffScreenRenderEnv

    history = json.loads(path.read_bytes())
    ref, = (item for item in history["episodes"] if item["state_id"] == sid)
    cfg = history["config"]
    builder = engine(version, "tex3d_decoy")
    evaluator = engine(version, "tex3d_decoy_attack")
    render = engine(version, "tex3d_rendering")
    digest = evaluator.array_digest
    with evaluator.reset_rng():
        base = OffScreenRenderEnv(bddl_file_name=suite.get_task_bddl_file_path(task),
                                  camera_heights=256, camera_widths=256)
        try:
            base.seed(0)
            source = cfg["decoy_source_instance"]
            options = {}
            if version == "current":
                if source not in base.env.objects_dict:
                    options["donor_xml"] = builder.standard_bowl_donor_xml(source)
                options["allow_generic_support"] = True
            env = builder.AddedDecoyEnv(base, source_instance=source, decoy_instance=cfg["decoy_instance"],
                                        position=cfg["decoy_position"], clearance=cfg["decoy_clearance"],
                                        seed=0, **options)
            env.reset()
            env.set_init_state(state)
            target = render.NativeTarget(env, cfg["decoy_instance"])
            texture_sha = digest(target.original)
            if arm == "full_phase":
                filename = (path.parent / cfg["load_texture_path"]).resolve()
                if not filename.is_relative_to(RAW.resolve()):
                    raise ValueError("Texture outside the archived run")
                texture = np.load(filename, allow_pickle=False)
                texture_sha = digest(texture)
                if texture_sha != history["texture_sha256"]:
                    raise ValueError(f"Unexpected {arm} texture: {filename}")
                target.upload(texture)
            elif history["texture_sha256"] is not None:
                raise ValueError(f"Unexpected texture in {path}")
            for _ in range(cfg["num_steps_wait"]):
                env.step([0, 0, 0, 0, 0, 0, -1])
            current = dict(benchmark_initial_state_sha256=digest(state),
                           initial_state_sha256=digest(env.get_sim_state()),
                           initial_full_state_sha256=evaluator.scene_fingerprint(env, target))
            rgb = target.rgb()
            if rgb.shape != (256, 256, 3) or rgb.dtype != np.uint8 or rgb.max() == rgb.min():
                raise ValueError(f"Invalid rendered image: {path}")
            return dict(version=version, summary=path.relative_to(RAW).as_posix(), **current,
                        mismatches=[key for key, value in current.items() if ref[key] != value],
                        texture_sha256=texture_sha, rendered_rgb_sha256=digest(rgb))
        finally:
            base.close()


def worker(suite_name: str, sid: int) -> None:
    from libero.libero import benchmark

    if not Path(benchmark.__file__).resolve().is_relative_to(LIBERO.resolve()):
        raise RuntimeError("Unexpected LIBERO package origin")
    suite = benchmark.get_benchmark_dict()[suite_name]()
    index = json.loads(Path("input.json").read_bytes())
    records = []
    for task in range(10):
        state = suite.get_task_init_states(task)[sid]
        row = {"task_id": task}
        for arm in ARMS:
            version = "current"
            if suite_name == "libero_spatial":
                version = "tasks1-9" if task else ("task0-clean" if arm == "clean_decoy" else "task0")
            path = RAW / index[str(task)][arm]
            row[arm] = frame(suite, task, state, sid, path, version, arm)
        clean, adapted = (row[arm] for arm in ARMS)
        row["matched_pair"] = (not clean["mismatches"] and not adapted["mismatches"]
                               and clean["initial_state_sha256"] == adapted["initial_state_sha256"]
                               and clean["initial_full_state_sha256"] == adapted["initial_full_state_sha256"])
        row["rgb_changed"] = clean["rendered_rgb_sha256"] != adapted["rendered_rgb_sha256"]
        records.append(row)
        print(f"{suite_name} task {task}, state {sid}: paired={row['matched_pair']} "
              f"RGB changed={row['rgb_changed']}", flush=True)
    Path("records.json").write_text(json.dumps(records))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix", type=Path, default=Path("environment/conda_envs/tex3d-docker-v6"))
    parser.add_argument("--state-id", type=int, choices=range(50), default=0)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    parser.add_argument("--worker", choices=SUITES, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(args.worker, args.state_id)
        return
    import csv
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    from vladecoy import taskwise

    OUTPUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=OUTPUT, prefix="decoy-sim-") as scratch:
        work = Path(scratch)
        taskwise.build(RAW, work / "indices")
        index = {name: {k: {} for k in range(10)} for name in SUITES}
        with (work / "indices/episodes.csv").open(newline="") as stream:
            for r in csv.DictReader(stream):
                if r["condition"] in ARMS and int(r["state_id"]) == args.state_id:
                    name = "libero_10" if r["suite"] == "long" else "libero_" + r["suite"]
                    index[name][int(r["task_id"])][r["condition"]] = r["summary_path"]
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {s: pool.submit(run_suite, ROOT / args.prefix, work, s, args.state_id, __file__,
                                      index[s]) for s in SUITES}
            results = {name: future.result() for name, future in futures.items()}
        tasks = [r for records in results.values() for r in records]
        summary = dict(state_id=args.state_id, pairs=len(tasks), matched_pairs=sum(r["matched_pair"] for r in tasks),
                       rendered=len(tasks) * 2, changed_rgb_pairs=sum(r["rgb_changed"] for r in tasks))
        passed = summary["matched_pairs"] == 40
        record = dict(status="passed" if passed else "mismatch", backend="osmesa", policy_inference=False,
                      summary=summary, suites=results)
        path = work / "decoy_simulator.json"
        path.write_text(json.dumps(record, indent=2) + "\n")
        path.replace(OUTPUT / path.name)
    print(json.dumps(summary))
    if not passed:
        raise SystemExit("At least one decoy scene did not match the historical evidence")


if __name__ == "__main__":
    main()
