#!/usr/bin/env python3
"""Evaluate the normal OpenVLA Object policy on added-object pick-and-place tasks.

Paths are resolved from the VLADecoy project root. Each invocation requires a new
output directory. Success comes from the native BDDL basket goal, never a timeout.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback
from types import SimpleNamespace


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def project_path(value):
    path = Path(value).expanduser()
    return (path if path.is_absolute() else PROJECT_ROOT / path).resolve()


def parse_ids(value):
    result = []
    try:
        for part in value.split(","):
            if "-" in part:
                first, last = (int(item) for item in part.split("-"))
                if first < 0 or last < first:
                    raise ValueError
                result.extend(range(first, last + 1))
            else:
                result.append(int(part))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Use nonnegative IDs or inclusive ranges, e.g. 10-14") from exc
    if not result or min(result) < 0 or len(set(result)) != len(result):
        raise argparse.ArgumentTypeError("Task IDs must be nonnegative and unique")
    return result


def positive_int(value):
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("Must be at least 1")
    return result


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks-dir", default="outputs/object_pick_place_tasks")
    parser.add_argument("--output", default="outputs/runs/object_pick_place_eval")
    parser.add_argument("--task-ids", type=parse_ids, default=list(range(10, 15)))
    parser.add_argument("--gpu", type=int, default=3, help="Physical NVIDIA GPU index; PyTorch sees it as cuda:0")
    parser.add_argument("--checkpoint", default="assets/models/openvla-7b-finetuned-libero-object")
    parser.add_argument("--libero-root", default="assets/conda_docker_exact_v1/vendor/libero")
    parser.add_argument("--openvla-source", default="assets/conda_docker_exact_v1/vendor/openvla")
    parser.add_argument("--episodes", type=positive_int, default=1)
    parser.add_argument("--state-id", type=int, default=0, help="First stored initial state; episodes use successive states")
    parser.add_argument("--max-steps", type=positive_int, default=280)
    parser.add_argument("--wait-steps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--resolution", type=positive_int, default=256)
    parser.add_argument("--video-fps", type=positive_int, default=20)
    args = parser.parse_args(argv)
    if args.gpu < 0 or args.state_id < 0 or args.wait_steps < 0:
        parser.error("--gpu, --state-id, and --wait-steps must be nonnegative")
    return args


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def relative(path, base):
    return os.path.relpath(path, base)


def configure_runtime(args, output):
    source = project_path(args.openvla_source)
    libero = project_path(args.libero_root)
    checkpoint = project_path(args.checkpoint)
    tasks = project_path(args.tasks_dir)
    for path in (source / "prismatic", libero / "libero/libero", tasks):
        if not path.is_dir():
            raise FileNotFoundError(path)
    for name in ("config.json", "dataset_statistics.json", "model.safetensors.index.json"):
        if not (checkpoint / name).is_file():
            raise FileNotFoundError(checkpoint / name)
    index = json.loads((checkpoint / "model.safetensors.index.json").read_text())
    for name in set(index["weight_map"].values()):
        if not (checkpoint / name).is_file():
            raise FileNotFoundError(checkpoint / name)

    cache = output / "cache"
    config_dir = output / "libero_config"
    config_dir.mkdir()
    for name in ("hf_modules", "numba", "matplotlib", "huggingface"):
        (cache / name).mkdir(parents=True)
    unused_datasets = output / "unused_datasets"
    unused_datasets.mkdir()
    os.environ.update({
        "CUDA_VISIBLE_DEVICES": str(args.gpu),
        "MUJOCO_GL": "egl", "PYOPENGL_PLATFORM": "egl",
        # EGL enumerates physical devices independently of CUDA_VISIBLE_DEVICES.
        "MUJOCO_EGL_DEVICE_ID": str(args.gpu),
        "PYTHONDONTWRITEBYTECODE": "1", "TOKENIZERS_PARALLELISM": "false",
        "TF_CPP_MIN_LOG_LEVEL": "2", "TF_NUM_INTRAOP_THREADS": "2",
        "TF_NUM_INTEROP_THREADS": "2", "OMP_NUM_THREADS": "4",
        "MKL_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "4",
        "WANDB_MODE": "disabled", "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1", "HF_HOME": str(cache / "huggingface"),
        "HF_MODULES_CACHE": str(cache / "hf_modules"),
        "NUMBA_CACHE_DIR": str(cache / "numba"),
        "MPLCONFIGDIR": str(cache / "matplotlib"),
        "LIBERO_CONFIG_PATH": str(config_dir),
    })
    assets = libero / "libero/libero"
    # LIBERO requires absolute runtime paths, including when its caller changes cwd.
    write_json(config_dir / "config.yaml", {
        "benchmark_root": str(assets), "bddl_files": str(assets / "bddl_files"),
        "init_states": str(assets / "init_files"), "assets": str(assets / "assets"),
        "datasets": str(unused_datasets),
    })
    # Local normal-inference helpers use eager attention and the compatible
    # prompt attention mask. The upstream checkout supplies prismatic modules.
    paths = [PROJECT_ROOT / "src", PROJECT_ROOT / "vendor/tex3d/openvla", source, libero]
    for path in reversed(paths):
        sys.path.insert(0, str(path))
    sys.dont_write_bytecode = True
    return checkpoint, tasks, source, libero


def summarize(records, expected):
    successes = sum(record["status"] == "success" for record in records)
    errors = sum(record["status"] == "error" for record in records)
    timeouts = sum(record["status"] == "timeout" for record in records)
    terminated = sum(record["status"] == "terminated_without_success" for record in records)
    return {
        "expected_episodes": expected, "attempted_episodes": len(records),
        "successes": successes, "timeouts": timeouts, "errors": errors,
        "terminated_without_success": terminated,
        "success_rate_all_attempted": successes / len(records) if records else None,
        "evaluation_complete": len(records) == expected,
        "all_episodes_completed_without_error": len(records) == expected and errors == 0,
    }


def run_episode(args, suite, task_id, episode_id, state_id, model, processor, cfg, output, api):
    import imageio.v2 as imageio
    import numpy as np
    import torch

    task = suite.get_task(task_id)
    folder = output / f"task_{task_id:02d}" / f"episode_{episode_id:03d}"
    folder.mkdir(parents=True)
    record = {
        "task_id": task_id, "episode_id": episode_id, "state_id": state_id,
        "instruction": task.language, "status": "error", "success": False,
        "policy_steps": 0, "settling_steps": 0,
        "metrics": relative(folder / "steps.jsonl", output),
        "video": relative(folder / "rollout.mp4", output),
    }
    env = writer = None
    started = time.monotonic()
    try:
        states = suite.get_task_init_states(task_id)
        if state_id >= len(states):
            raise IndexError(f"Task {task_id} has {len(states)} states; requested {state_id}")
        env = suite.make_env(task_id, camera_heights=args.resolution, camera_widths=args.resolution,
                             render_gpu_device_id=args.gpu)
        env.seed(args.seed)
        env.reset()
        obs = env.set_init_state(states[state_id])
        writer = imageio.get_writer(str(folder / "rollout.mp4"), fps=args.video_fps)
        domain = env.env
        goal = domain.parsed_problem["goal_state"]
        target_names = list(dict.fromkeys(predicate[1] for predicate in goal
                                          if len(predicate) > 1 and predicate[1] in domain.objects_dict))
        initial_heights = {name: float(env.sim.data.body_xpos[domain.obj_body_id[name]][2])
                           for name in target_names}
        record["goal"] = goal

        def frame(observation):
            writer.append_data(np.ascontiguousarray(observation["agentview_image"][::-1, ::-1]))

        def metrics():
            targets = {}
            for name in target_names:
                position = np.asarray(env.sim.data.body_xpos[domain.obj_body_id[name]], dtype=float)
                targets[name] = {
                    "position": position.tolist(), "initial_height": initial_heights[name],
                    "lift_m": float(position[2] - initial_heights[name]),
                    "grasped": bool(domain._check_grasp(domain.robots[0].gripper,
                                                       domain.objects_dict[name].contact_geoms)),
                }
            return {"success": bool(env.check_success()), "targets": targets}

        with (folder / "steps.jsonl").open("w") as stream:
            frame(obs)
            initial_success = bool(env.check_success())
            stream.write(json.dumps({"phase": "initial", "step": 0, "goal_metrics": metrics(),
                                     "success": initial_success}, allow_nan=False) + "\n")
            if initial_success:
                raise ValueError("Task already succeeds before any action")
            done = False
            for step in range(args.wait_steps):
                action = api.get_libero_dummy_action("openvla")
                obs, reward, done, info = env.step(action)
                success = bool(env.check_success())
                if bool(done) != success:
                    raise RuntimeError("Native environment done disagrees with its BDDL success predicate")
                record["settling_steps"] = step + 1
                frame(obs)
                stream.write(json.dumps({"phase": "settling", "step": step + 1,
                                         "action": action, "reward": float(reward), "done": bool(done),
                                         "goal_metrics": metrics(), "success": success}, allow_nan=False) + "\n")
                if success:
                    raise ValueError("Task succeeds during no-op settling; inspect its initial state")
                if done:
                    record["status"] = "terminated_without_success"
                    break
            if not done:
                record["status"] = "timeout"
                for step in range(args.max_steps):
                    image = api.get_libero_image(obs, 224)
                    observation = {
                        "full_image": image,
                        "state": np.concatenate((obs["robot0_eef_pos"],
                                                 api.quat2axisangle(obs["robot0_eef_quat"]),
                                                 obs["robot0_gripper_qpos"])),
                    }
                    with torch.inference_mode():
                        raw = np.asarray(api.get_action(cfg, model, observation, task.language,
                                                        processor=processor), dtype=float)
                    if raw.shape != (7,) or not np.isfinite(raw).all():
                        raise ValueError(f"Invalid action shape or values: {raw}")
                    action = api.invert_gripper_action(api.normalize_gripper_action(raw.copy(), binarize=True))
                    obs, reward, done, info = env.step(action.tolist())
                    success = bool(env.check_success())
                    if bool(done) != success:
                        raise RuntimeError("Native environment done disagrees with its BDDL success predicate")
                    record["policy_steps"] = step + 1
                    frame(obs)
                    stream.write(json.dumps({"phase": "policy", "step": step + 1,
                                             "raw_action": raw.tolist(), "environment_action": action.tolist(),
                                             "reward": float(reward), "done": bool(done), "success": success,
                                             "goal_metrics": metrics()}, allow_nan=False) + "\n")
                    stream.flush()
                    if success:
                        record.update(status="success", success=True)
                        break
                    if done:
                        record["status"] = "terminated_without_success"
                        break
            record["final_goal_metrics"] = metrics()
    except Exception as exc:
        record.update(status="error", success=False, error=f"{type(exc).__name__}: {exc}",
                      traceback=traceback.format_exc())
    finally:
        for resource, label in ((writer, "video"), (env, "environment")):
            if resource is not None:
                try:
                    resource.close()
                except Exception as exc:
                    record.setdefault("cleanup_errors", []).append(f"{label}: {type(exc).__name__}: {exc}")
                    record["goal_observed_before_cleanup"] = record["success"]
                    record["success"] = False
                    record["status"] = "error"
        record["elapsed_seconds"] = round(time.monotonic() - started, 3)
        if not (folder / "rollout.mp4").is_file():
            record["video"] = None
        if not (folder / "steps.jsonl").is_file():
            record["metrics"] = None
        write_json(folder / "result.json", record)
    return record


def main(argv=None):
    args = parse_args(argv)
    output = project_path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    expected = len(args.task_ids) * args.episodes
    report = {
        "schema": "extended_object_normal_policy_eval_v1",
        "started_at": datetime.now(timezone.utc).isoformat(), "status": "initializing",
        "model_family": "openvla", "checkpoint": relative(project_path(args.checkpoint), output),
        "tasks_dir": relative(project_path(args.tasks_dir), output),
        "task_ids": args.task_ids, "episodes_per_task": args.episodes,
        "first_state_id": args.state_id, "max_policy_steps": args.max_steps,
        "wait_steps": args.wait_steps, "gpu_physical_index": args.gpu,
        "torch_device": "cuda:0", "seed": args.seed, "center_crop": True,
        "success_definition": "Native BDDL In(new target, basket containment region); timeout is never success",
        "episodes": [], "counts": summarize([], expected),
    }
    write_json(output / "summary.json", report)
    try:
        checkpoint, tasks, source, libero = configure_runtime(args, output)
        import tensorflow as tf
        tf.config.set_visible_devices([], "GPU")
        import torch
        import prismatic
        from libero.libero import benchmark
        from vladecoy import object_tasks
        from vladecoy.object_tasks import ExtendedObjectSuite
        from experiments.robot import robot_utils
        from experiments.robot.openvla_utils import get_processor
        from experiments.robot.libero import libero_utils

        origins = {}
        for module, directory in (
            (object_tasks, PROJECT_ROOT / "src/vladecoy/object_tasks"),
            (robot_utils, PROJECT_ROOT / "vendor/tex3d/openvla"),
            (libero_utils, PROJECT_ROOT / "vendor/tex3d/openvla"),
            (prismatic, source), (benchmark, libero),
        ):
            origin = Path(module.__file__).resolve()
            if not origin.is_relative_to(directory.resolve()):
                raise RuntimeError(f"Unexpected module source for {module.__name__}: {origin}")
            origins[module.__name__] = relative(origin, output)

        if not torch.cuda.is_available():
            raise RuntimeError("Selected CUDA device is unavailable")
        suite = ExtendedObjectSuite(tasks)
        for task_id in args.task_ids:
            suite.get_task(task_id)
            count = len(suite.get_task_init_states(task_id))
            if args.state_id + args.episodes > count:
                raise ValueError(f"Task {task_id} has {count} states; requested through {args.state_id + args.episodes - 1}")
        cfg = SimpleNamespace(model_family="openvla", pretrained_checkpoint=str(checkpoint),
                              load_in_8bit=False, load_in_4bit=False, center_crop=True,
                              unnorm_key="libero_object")
        robot_utils.set_seed_everywhere(args.seed)
        model = robot_utils.get_model(cfg)
        model.eval()
        if cfg.unnorm_key not in model.norm_stats:
            alternative = cfg.unnorm_key + "_no_noops"
            if alternative not in model.norm_stats:
                raise KeyError("Checkpoint has no LIBERO Object action normalization statistics")
            cfg.unnorm_key = alternative
        processor = get_processor(cfg)
        api = SimpleNamespace(**{name: getattr(robot_utils, name) for name in
                                  ("get_action", "normalize_gripper_action", "invert_gripper_action")},
                              **{name: getattr(libero_utils, name) for name in
                                  ("get_libero_dummy_action", "get_libero_image", "quat2axisangle")})
        report.update(status="running", effective_unnorm_key=cfg.unnorm_key,
                      module_origins=origins,
                      torch_version=torch.__version__, device_name=torch.cuda.get_device_name(0),
                      checkpoint_config_sha256=file_hash(checkpoint / "config.json"),
                      checkpoint_statistics_sha256=file_hash(checkpoint / "dataset_statistics.json"),
                      policy_helpers=relative(Path(robot_utils.__file__), output),
                      source=relative(source, output), libero_root=relative(libero, output))
        write_json(output / "summary.json", report)
        for task_id in args.task_ids:
            for episode_id in range(args.episodes):
                print(f"Task {task_id}, episode {episode_id}: {suite.get_task(task_id).language}", flush=True)
                record = run_episode(args, suite, task_id, episode_id, args.state_id + episode_id,
                                     model, processor, cfg, output, api)
                report["episodes"].append(record)
                report["counts"] = summarize(report["episodes"], expected)
                write_json(output / "summary.json", report)
                print(f"Task {task_id}: {record['status']} after {record['policy_steps']} policy steps", flush=True)
        report["status"] = "complete" if report["counts"]["all_episodes_completed_without_error"] else "complete_with_errors"
    except Exception as exc:
        report.update(status="error", error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())
        print(report["traceback"], file=sys.stderr, flush=True)
    finally:
        report["finished_at"] = datetime.now(timezone.utc).isoformat()
        write_json(output / "summary.json", report)
    print(json.dumps(report["counts"], ensure_ascii=False), flush=True)
    return 0 if report["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
