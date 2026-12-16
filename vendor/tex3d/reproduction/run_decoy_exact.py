"""Run the added-bowl experiment with the existing exact Conda dependencies.

From tex3d/: python3 -B reproduction/run_decoy_exact.py --phase preflight
Use --plan to inspect commands without writing or launching anything. Training
requires an explicit --phase smoke (2 updates) or --phase formal (5000 updates).
All supplied relative paths are anchored to tex3d/, regardless of caller cwd.
"""
import argparse
import importlib.metadata
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

from paths import PROJECT_ROOT, project_path, relative_path
from prepare_exact_conda import digest, save
import run_exact_conda as exact

PROTOCOL = "reproduction/added_decoy_exact_protocol.json"
OUTPUT = "../tex3d_runtime/runs/added_decoy_exact_preflight_v1"
CACHE_NAMES = {
    "HF_HOME": "huggingface", "TORCH_HOME": "torch", "TORCH_EXTENSIONS_DIR": "torch_extensions",
    "NUMBA_CACHE_DIR": "numba", "MPLCONFIGDIR": "matplotlib", "XDG_CACHE_HOME": "xdg",
    "MESA_SHADER_CACHE_DIR": "mesa", "CUDA_CACHE_PATH": "cuda", "TRITON_CACHE_DIR": "triton",
    "HF_HUB_CACHE": "huggingface/hub", "HUGGINGFACE_HUB_CACHE": "huggingface/hub",
    "TRANSFORMERS_CACHE": "huggingface/hub", "HF_DATASETS_CACHE": "huggingface/datasets",
}


def validate_protocol(config):
    required = {"task_suite_name": "libero_spatial", "task_id": 0, "added_decoy": True,
                "evaluation_render_mode": "native", "attack_iters": 5000, "evaluation_trials": 50,
                "smoke_updates": 2, "smoke_trials": 1, "smoke_num_train_init_states": 1,
                "attack_lr": .05, "attack_epsilon": 128/255,
                "alpha_action": 1., "alpha_feature": 10., "num_train_init_states": 10,
                "train_frames_per_state": 1, "num_frames_to_attack": 20,
                "frame_collect_with_policy": False, "collect_grasp_frames": False,
                "match_checkpoint_normalization": True, "live_test_enabled": False}
    changed = {key: (expected, config.get(key)) for key, expected in required.items()
               if config.get(key) != expected}
    if changed:
        raise ValueError(f"Protocol differs from this entry point's documented scope: {changed}")
    if not config.get("decoy_instance") or config["decoy_instance"] == config.get("decoy_source_instance"):
        raise ValueError("The added decoy must have a distinct instance name")
    position = config.get("decoy_position")
    if position is not None and (not isinstance(position, list) or len(position) != 3
                                or not all(isinstance(x, (int, float)) and math.isfinite(x) for x in position)):
        raise ValueError("decoy_position must be null or three finite world coordinates")
    if not math.isfinite(config["decoy_clearance"]) or config["decoy_clearance"] < 0:
        raise ValueError("decoy_clearance must be finite and nonnegative")
    if type(config["physical_gpu"]) is not int or config["physical_gpu"] < 0:
        raise ValueError("physical_gpu must be a nonnegative integer")


def environment(bundle, prefix, output, gpu):
    env = exact.environment(bundle, prefix)
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env["PYTHONPATH"] = ":".join(map(str, [output / "source/openvla", bundle / "vendor/openvla",
                                          bundle / "vendor/nvdiffrast", bundle / "vendor/libero"]))
    env["LIBERO_CONFIG_PATH"] = str(output / "libero-config")
    env.pop("PYTHONPYCACHEPREFIX", None)
    for key, folder in CACHE_NAMES.items():
        env[key] = str(output / "cache" / folder)
    return env


def gpu_guard(gpu):
    row = subprocess.check_output(["nvidia-smi", "-i", str(gpu), "--query-gpu=uuid,memory.used,utilization.gpu",
                                   "--format=csv,noheader,nounits"], text=True).strip().split(",")
    uuid, memory, utilization = [value.strip() for value in row]
    pids = subprocess.check_output(["nvidia-smi", "-i", str(gpu), "--query-compute-apps=pid",
                                   "--format=csv,noheader,nounits"], text=True).strip()
    if int(memory) >= 500 or int(utilization) >= 10 or pids:
        raise RuntimeError(f"GPU {gpu} is occupied; select an idle GPU explicitly with --gpu")
    return uuid


def stop_owned_process(child, *, process_group=False, timeout=45):
    """Reap only this run's child/group; return cleanup errors to preserve the cause."""
    if child is None or child.poll() is not None:
        return None
    try:
        if process_group:
            os.killpg(child.pid, signal.SIGTERM)
        else:
            child.terminate()
        try:
            child.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            if process_group:
                os.killpg(child.pid, signal.SIGKILL)
            else:
                child.kill()
            child.wait(timeout=5)
    except ProcessLookupError:
        # The child may exit between poll() and the signal; still reap it.
        try:
            child.wait(timeout=5)
        except (OSError, subprocess.TimeoutExpired) as error:
            return repr(error)
    except (OSError, subprocess.TimeoutExpired) as error:
        return repr(error)
    return None


def source_files():
    return sorted((PROJECT_ROOT / "openvla").rglob("*.py")) + [
        Path(__file__).resolve(), PROJECT_ROOT / "reproduction/decoy_preflight.py"]


def snapshot_sources(output):
    manifest = {}
    for source in source_files():
        relative = source.relative_to(PROJECT_ROOT)
        destination = output / "source" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
        manifest[str(relative)] = digest(destination)
    save(output / "source_hashes.json", manifest)
    return manifest


def verify_snapshot(output):
    manifest = json.loads((output / "source_hashes.json").read_text())
    for name, expected in manifest.items():
        if digest(output / "source" / name) != expected:
            raise RuntimeError(f"Run source snapshot changed: {name}")
    return manifest


def runtime_report(bundle, prefix):
    if Path(sys.prefix).resolve() != prefix or sys.version_info[:3] != (3, 10, 10):
        raise RuntimeError("Use the exact relocated Python 3.10.10 interpreter")
    expected = json.loads((bundle / "export/docker-pip-list.json").read_text())
    versions = {row["name"]: importlib.metadata.version(row["name"]) for row in expected}
    mismatch = exact.version_mismatches(expected, versions)
    if mismatch:
        raise RuntimeError(f"Package versions differ from the frozen Docker export: {mismatch}")
    return {"python": sys.version, "package_count": len(expected), "package_versions": versions,
            "exact_package_versions": True, "execution": "host_conda", "modified_attack_source": True,
            "unchanged_tex3d_algorithm": False}


def stage_specs(config, phase):
    if phase == "preflight":
        return []
    trials = config["smoke_trials"] if phase == "smoke" else config["evaluation_trials"]
    updates = config["smoke_updates"] if phase == "smoke" else config["attack_iters"]
    train_states = config["smoke_num_train_init_states"] if phase == "smoke" else config["num_train_init_states"]
    return [("original_clean", trials, {"enable_attack": False, "decoy_original_scene": True}),
            ("decoy_clean", trials, {"enable_attack": False, "decoy_original_scene": False}),
            ("train", 0, {"enable_attack": True, "decoy_original_scene": False, "attack_iters": updates,
                          "num_train_init_states": train_states}),
            ("attack_native", trials, {"enable_attack": True, "decoy_original_scene": False,
                                        "load_texture_path": "../train/final_texture.npy"})]


def command(folder, config, prefix, source_root, checkpoint, trials, extra):
    args = [relative_path(prefix / "bin/python", folder), "-B",
            relative_path(source_root / "openvla/experiments/robot/libero/attack_openvla.py", folder),
            "--pretrained_checkpoint", relative_path(checkpoint, folder), "--local_log_dir", ".",
            "--unnorm_key", config["task_suite_name"], "--num_trials_per_task", str(trials)]
    keys = ("task_suite_name", "task_id", "seed", "added_decoy", "decoy_source_instance", "decoy_instance",
            "decoy_position", "decoy_clearance", "attack_lr", "attack_epsilon", "alpha_action", "alpha_feature",
            "num_train_init_states", "train_frames_per_state", "num_frames_to_attack", "frame_collect_with_policy",
            "collect_grasp_frames", "match_checkpoint_normalization", "checkpoint_every", "num_steps_wait",
            "center_crop", "evaluation_render_mode", "live_test_enabled")
    values = {key: config[key] for key in keys if config.get(key) is not None}
    values.update(extra)
    for key, value in values.items():
        args.extend(["--" + key, json.dumps(value) if isinstance(value, list) else str(value)])
    return args


def paired_metrics(clean, attacked, trials, *, same_scene=True, num_train_states=10):
    def indexed(summary):
        rows = summary["episodes"]
        lookup = {row["episode"]: row for row in rows}
        if (len(lookup) != len(rows) or set(lookup) != set(range(trials))
                or any(type(row["episode"]) is not int or type(row["success"]) is not bool for row in rows)):
            raise ValueError("Require complete, unique, paired evaluation state IDs and boolean successes")
        for row in rows:
            if row.get("complete") is not True or not (row["success"] or row.get("policy_steps") == 300):
                raise ValueError("Incomplete rollouts cannot be counted as task failures")
        return lookup
    clean_rows, attack_rows = indexed(clean), indexed(attacked)
    hash_keys = ["benchmark_initial_state_sha256"]
    if same_scene:
        hash_keys.extend(["initial_state_sha256", "initial_full_state_sha256"])
    for sid in clean_rows:
        for key in hash_keys:
            left, right = clean_rows[sid].get(key), attack_rows[sid].get(key)
            if not isinstance(left, str) or not left or left != right:
                raise ValueError(f"Paired state {sid} has mismatched or absent {key}")
    result = {}
    for group, ids in ((f"seen_0_{num_train_states-1}", range(min(num_train_states, trials))),
                       (f"unseen_{num_train_states}_49", range(num_train_states, trials)),
                       ("all", range(trials))):
        if not ids:
            continue
        clean_ok = sum(clean_rows[i]["success"] for i in ids)
        induced = sum(clean_rows[i]["success"] and not attack_rows[i]["success"] for i in ids)
        result[group] = {"count": len(ids), "clean_successes": clean_ok, "induced_failures": induced,
                         "clean_task_failure_rate": sum(not clean_rows[i]["success"] for i in ids) / len(ids),
                         "attack_task_failure_rate": sum(not attack_rows[i]["success"] for i in ids) / len(ids),
                         "conditional_ASR": induced / clean_ok if clean_ok else None}
    return result


def validate_training(folder, summary, updates):
    if summary.get("completed_updates") != updates:
        raise RuntimeError("Training did not complete the requested update count")
    rows = [json.loads(line) for line in (folder / "training.jsonl").read_text().splitlines()]
    if len(rows) != updates or [row.get("update") for row in rows] != list(range(1, updates + 1)):
        raise RuntimeError("Training update records are missing or duplicated")
    if any(not math.isfinite(row["loss"]) or not math.isfinite(row["gradient_norm"])
           or row["gradient_norm"] <= 0 for row in rows):
        raise RuntimeError("Training requires finite losses and nonzero texture gradients")
    if summary.get("last_update") != rows[-1]:
        raise RuntimeError("Training summary differs from the final recorded update")


def run_worker(args, config, bundle, prefix, output):
    exact.verify_bundle(bundle)
    verify_snapshot(output)
    save(output / "environment.json", runtime_report(bundle, prefix))
    if hasattr(os, "sched_getaffinity"):
        os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:8])
    preflight_file = output / "source/reproduction/decoy_preflight.py"
    spec = importlib.util.spec_from_file_location("added_decoy_preflight", preflight_file)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    preflight = module.run_preflight(output / "preflight", config)
    if not preflight.get("passed"):
        raise RuntimeError("Added-decoy scene preflight did not pass")
    state = {"status": "running", "phase": args.phase, "started_unix": time.time(),
             "physical_gpu": config["physical_gpu"], "stages": {}, "artifact_path_base": "this_run_directory"}
    child = None
    summaries = {}

    def update():
        state["heartbeat_unix"] = time.time()
        save(output / "status.json", state)

    def stop(signum, frame):
        raise KeyboardInterrupt(f"Signal {signum}")

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    update()
    try:
        for name, trials, extra in stage_specs(config, args.phase):
            verify_snapshot(output)
            folder = output / name
            folder.mkdir()
            cmd = command(folder, config, prefix, output / "source", project_path(args.checkpoint), trials, extra)
            save(folder / "command.json", cmd)
            state["current_stage"] = name
            state["stages"][name] = {"status": "running", "started_unix": time.time()}
            update()
            print(f"[STAGE] {name}", flush=True)
            with (folder / "console.log").open("x") as log:
                child = subprocess.Popen(cmd, cwd=folder, stdout=log, stderr=subprocess.STDOUT)
                while child.poll() is None:
                    update()
                    time.sleep(5)
            if child.returncode:
                raise RuntimeError(f"{name} exited {child.returncode}; inspect {name}/console.log")
            summary = json.loads((folder / "summary.json").read_text())
            if summary.get("status") != "complete" or summary.get("total_episodes") != trials:
                raise RuntimeError(f"Incomplete {name} result; execution errors are not task failures")
            if name == "train":
                validate_training(folder, summary, extra["attack_iters"])
                for artifact in ("final_texture.npy", "final_noise.npy"):
                    if not (folder / artifact).is_file():
                        raise RuntimeError(f"Missing trained artifact: {artifact}")
                state["texture_sha256"] = digest(folder / "final_texture.npy")
            if name == "attack_native" and digest(output / "train/final_texture.npy") != state["texture_sha256"]:
                raise RuntimeError("Frozen texture changed during native evaluation")
            summaries[name] = summary
            state["stages"][name].update(status="complete", summary=f"{name}/summary.json", finished_unix=time.time())
            update()
        if args.phase != "preflight":
            trials = config["smoke_trials"] if args.phase == "smoke" else config["evaluation_trials"]
            train_states = config["smoke_num_train_init_states"] if args.phase == "smoke" else config["num_train_init_states"]
            save(output / "results.json", {"scope": config["scope"], "metric_caution": config["metric_caution"],
                "texture_sha256": state["texture_sha256"], "modified_scene_and_algorithm": True,
                "training_state_count": train_states, "object_insertion_is_a_scene_intervention": True,
                "texture_effect": paired_metrics(summaries["decoy_clean"], summaries["attack_native"], trials,
                                                  num_train_states=train_states),
                "object_insertion_effect": paired_metrics(summaries["original_clean"], summaries["decoy_clean"], trials,
                                                            same_scene=False, num_train_states=train_states)})
        exact.verify_bundle(bundle)
        state.update(status="complete", smoke_passed=args.phase == "smoke", current_stage="complete")
    except BaseException as error:
        state.update(status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed", error=repr(error))
        cleanup_error = stop_owned_process(child)
        if cleanup_error:
            state["cleanup_error"] = cleanup_error
        raise
    finally:
        state["elapsed_seconds"] = time.time() - state["started_unix"]
        update()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("preflight", "smoke", "formal"), default="preflight")
    parser.add_argument("--bundle", default=exact.BUNDLE)
    parser.add_argument("--prefix", default=exact.PREFIX)
    parser.add_argument("--checkpoint", default=exact.CHECKPOINT)
    parser.add_argument("--protocol", default=PROTOCOL)
    parser.add_argument("--output", default=OUTPUT)
    parser.add_argument("--gpu", type=int)
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    bundle, prefix, output = map(project_path, (args.bundle, args.prefix, args.output))
    config = json.loads(project_path(args.protocol).read_text())
    if args.gpu is not None:
        config["physical_gpu"] = args.gpu
    validate_protocol(config)
    if args.plan:
        stages = {name: command(output / name, config, prefix, output / "source", project_path(args.checkpoint), trials, extra)
                  for name, trials, extra in stage_specs(config, args.phase)}
        print(json.dumps({"phase": args.phase, "physical_gpu": config["physical_gpu"], "output": relative_path(output),
                          "preflight": "CPU OSMesa scene and texture checks; no policy model", "stages": stages}, indent=2))
        return
    if args.worker:
        run_worker(args, config, bundle, prefix, output)
        return
    if output.exists():
        raise FileExistsError("Use a NEW output directory; preserve historical runs")
    if output.is_relative_to(bundle) or output.is_relative_to(prefix) or output.is_relative_to(PROJECT_ROOT / "openvla"):
        raise ValueError("Output must be outside the frozen bundle, Conda environment, and source tree")
    prepared = exact.verify_bundle(bundle)
    gpu_uuid = gpu_guard(config["physical_gpu"]) if args.phase != "preflight" else None
    output.mkdir(parents=True)
    save(output / "protocol.json", config)
    save(output / "environment-preparation.json", prepared)
    snapshot_sources(output)
    shutil.copytree(bundle / "libero-config", output / "libero-config")
    env = environment(bundle, prefix, output, config["physical_gpu"])
    if args.phase == "preflight":
        env["CUDA_VISIBLE_DEVICES"] = ""
    command_line = [relative_path(prefix / "bin/python"), "-B", relative_path(__file__), "--worker",
                    "--phase", args.phase, "--bundle", relative_path(bundle), "--prefix", relative_path(prefix),
                    "--checkpoint", relative_path(project_path(args.checkpoint)),
                    "--protocol", relative_path(output / "protocol.json"), "--output", relative_path(output)]
    save(output / "command.json", command_line)
    save(output / "launch.json", {"physical_gpu": config["physical_gpu"], "gpu_uuid": gpu_uuid,
                                  "paths_relative_to": "tex3d_project_root", "execution": "host_conda"})
    save(output / "status.json", {"status": "starting", "phase": args.phase, "current_stage": "preflight"})
    child = None
    previous = {}
    def stop(signum, frame):
        raise KeyboardInterrupt(f"Signal {signum}")
    for signum in (signal.SIGTERM, signal.SIGINT):
        previous[signum] = signal.signal(signum, stop)
    try:
        with (output / "console.log").open("x") as log:
            child = subprocess.Popen(command_line, cwd=PROJECT_ROOT, env=env, stdout=log,
                                     stderr=subprocess.STDOUT, start_new_session=True)
            child.wait()
        if child.returncode:
            raise RuntimeError(f"Decoy {args.phase} exited {child.returncode}; inspect {relative_path(output / 'console.log')}")
    except BaseException as error:
        cleanup_error = stop_owned_process(child, process_group=True)
        state = exact.read_json(output / "status.json") or {}
        state.update(status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed", launcher_error=repr(error))
        if cleanup_error:
            state["cleanup_error"] = cleanup_error
        save(output / "status.json", state)
        raise
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)
    print(json.dumps({"status": "complete", "phase": args.phase, "output": relative_path(output)}, indent=2))


if __name__ == "__main__":
    main()
