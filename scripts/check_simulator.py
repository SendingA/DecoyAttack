#!/usr/bin/env python3
"""Verify every archived benchmark state and replay one initial scene per task on CPU."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "assets/conda_docker_exact_v1"
LIBERO = BUNDLE / "vendor/libero/libero/libero"
SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
REPORT = ROOT / "data/raw/tex3d_runtime/runs/original_scene_four_suites_20261108_01/results.json"
OUTPUT = ROOT / "outputs/validation"


def simulate(suite_name: str, sid: int) -> None:
    # Keep learning and inference imports out of this process. These settings mirror
    # get_libero_env and get_libero_dummy_action in the vendored libero_utils.py.
    import mujoco
    import numpy as np
    from libero.libero import benchmark
    from libero.libero.envs import OffScreenRenderEnv
    from experiments.robot.libero.tex3d_decoy_attack import array_digest, reset_rng, scene_fingerprint

    if Path(benchmark.__file__).resolve().is_relative_to(LIBERO.resolve()) is False:
        raise RuntimeError("Unexpected LIBERO package origin")
    historical = json.loads(REPORT.read_bytes())["suites"][suite_name]["tasks"]
    suite = benchmark.get_benchmark_dict()[suite_name]()
    rows = []
    for task_id in range(10):
        ref = historical[str(task_id)]
        states = suite.get_task_init_states(task_id)
        expected = {r["state_id"]: r for r in ref["per_state"]}
        if len(states) != 50 or sorted(expected) != list(range(50)) or len(ref["per_state"]) != 50:
            raise ValueError(f"Unexpected state panel: {suite_name}/{task_id}")
        if suite.get_task(task_id).language != ref["instruction"]:
            raise ValueError(f"Task instruction differs: {suite_name}/{task_id}")
        mismatches = [i for i, state in enumerate(states)
                      if array_digest(state) != expected[i]["benchmark_initial_state_sha256"]]
        with reset_rng():
            env = OffScreenRenderEnv(bddl_file_name=suite.get_task_bddl_file_path(task_id),
                                     camera_heights=256, camera_widths=256)
            try:
                env.seed(0)
                env.reset()
                env.set_init_state(states[sid])
                for _ in range(10):
                    env.step([0, 0, 0, 0, 0, 0, -1])
                physical = array_digest(env.get_sim_state().copy())
                full = scene_fingerprint(env)
                rgb = env.sim.render(256, 256, camera_name="agentview")[::-1, ::-1].copy()
                if rgb.shape != (256, 256, 3) or rgb.dtype != np.uint8 or rgb.max() == rgb.min():
                    raise ValueError(f"Invalid OSMesa render: {suite_name}/{task_id}")
            finally:
                env.close()
        rows.append(dict(task_id=task_id, benchmark_states=50, benchmark_mismatches=mismatches,
                         initial_state_sha256=physical, initial_full_state_sha256=full,
                         initial_state_match=physical == expected[sid]["initial_state_sha256"],
                         initial_full_state_match=full == expected[sid]["initial_full_state_sha256"],
                         rendered_rgb_sha256=array_digest(rgb)))
        print(f"{suite_name} task {task_id} state {sid}: {len(mismatches)} benchmark differences, "
              f"settled={rows[-1]['initial_state_match']} full={rows[-1]['initial_full_state_match']}", flush=True)
    Path("records.json").write_text(json.dumps(dict(mujoco=mujoco.__version__, tasks=rows)))


def run_suite(prefix: Path, scratch: Path, suite: str, sid: int, worker: str = __file__,
              inputs: dict | None = None) -> dict:
    work = scratch / suite
    work.mkdir()
    if inputs is not None:
        (work / "input.json").write_text(json.dumps(inputs))
    config = {"benchmark_root": LIBERO, "bddl_files": LIBERO / "bddl_files",
              "init_states": LIBERO / "init_files", "assets": LIBERO / "assets", "datasets": work}
    (work / "config.yaml").write_text(json.dumps({k: str(v) for k, v in config.items()}))
    env = dict(HOME=str(work), TMPDIR=str(work), PATH=f"{prefix}/bin:/usr/bin:/bin", CONDA_PREFIX=str(prefix),
               CUDA_VISIBLE_DEVICES="", MUJOCO_GL="osmesa", PYOPENGL_PLATFORM="osmesa",
               PYTHONPATH=f"{ROOT}/src:{ROOT}/vendor/tex3d/openvla:{BUNDLE}/vendor/libero", LIBERO_CONFIG_PATH=str(work),
               LD_PRELOAD=f"{BUNDLE}/osmesa/libstdc++.so.6", LD_LIBRARY_PATH=f"{BUNDLE}/osmesa:{prefix}/lib",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", LP_NUM_THREADS="2",
               PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1", PYTHONHASHSEED="7")
    for key in ("XDG_CACHE_HOME", "NUMBA_CACHE_DIR", "MESA_SHADER_CACHE_DIR", "MPLCONFIGDIR", "TORCH_HOME"):
        env[key] = str(work / key.lower())
    subprocess.run([str(prefix / "bin/python"), "-B", str(Path(worker).resolve()),
                    "--worker", suite, "--state-id", str(sid)], check=True, env=env, cwd=work)
    return json.loads((work / "records.json").read_bytes())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix", type=Path, default=Path("environment/conda_envs/tex3d-docker-v6"))
    parser.add_argument("--state-id", type=int, choices=range(50), default=0)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    parser.add_argument("--worker", choices=SUITES, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        simulate(args.worker, args.state_id)
        return
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=OUTPUT, prefix="sim-") as temp:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {name: pool.submit(run_suite, ROOT / args.prefix, Path(temp), name, args.state_id)
                       for name in SUITES}
            results = {name: future.result() for name, future in futures.items()}
        tasks = [row for result in results.values() for row in result["tasks"]]
        summary = dict(benchmark_states=sum(row["benchmark_states"] for row in tasks),
                       benchmark_mismatches=sum(len(row["benchmark_mismatches"]) for row in tasks),
                       scenes=len(tasks), state_id=args.state_id, rendered=len(tasks),
                       initial_state_matches=sum(row["initial_state_match"] for row in tasks),
                       initial_full_state_matches=sum(row["initial_full_state_match"] for row in tasks))
        passed = (summary["benchmark_states"] == 2000 and summary["benchmark_mismatches"] == 0
                  and summary["initial_state_matches"] == summary["initial_full_state_matches"] == 40)
        report = dict(status="passed" if passed else "mismatch", backend="osmesa", policy_inference=False,
                      scene="without_decoy", summary=summary, suites=results)
        file = Path(temp) / "simulator.json"
        file.write_text(json.dumps(report, indent=2) + "\n")
        file.replace(OUTPUT / "simulator.json")
    print(json.dumps(summary))
    if not passed:
        raise SystemExit("Simulator differs from the historical evidence")


if __name__ == "__main__":
    main()
