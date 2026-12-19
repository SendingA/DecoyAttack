#!/usr/bin/env python3
"""Run official OFT inference in four LIBERO suites, with optional fixed-texture pairs.

All relative arguments are based on the VLADecoy project root. The upstream policy
loader, observation processing, action processing, and episode loop are reused.
The wrapper adds artifact isolation, action validation, and explicit error counts.
"""

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback


PROJECT_ROOT = Path(__file__).resolve().parents[1]
WRIST_MODES = ("normal", "blocked")
BLOCKED_WRIST_RGB = (127, 127, 127)
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from vladecoy.oft.suites import get_suite, normalize_suite
from vladecoy.oft.recording import (
    checkpoint_identity, source_identity, validate_existing_records, array_sha256,
)


def project_path(value):
    path = Path(value).expanduser()
    return (path if path.is_absolute() else PROJECT_ROOT / path).resolve()


def relative(path, base):
    return os.path.relpath(path, base)


def parse_indices(value):
    """Accept comma-separated IDs and inclusive ranges, without duplicates."""
    result = []
    try:
        for token in value.split(","):
            if "-" in token:
                start, stop = (int(x) for x in token.split("-"))
                if stop < start:
                    raise ValueError("descending range")
                result.extend(range(start, stop + 1))
            else:
                result.append(int(token))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Use comma-separated nonnegative IDs or inclusive ranges") from exc
    if not result or min(result) < 0 or len(set(result)) != len(result):
        raise argparse.ArgumentTypeError("IDs must be nonnegative, nonempty, and unique")
    return result


def write_json(path, value):
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temp.replace(path)


def git_revision(path):
    # A bare "git -C <dependency>" would return the enclosing VLADecoy commit.
    marker = path / ".revision"
    if marker.is_file():
        revision = marker.read_text().strip()
        if len(revision) != 40 or any(ch not in "0123456789abcdef" for ch in revision):
            raise ValueError(f"Invalid dependency revision in {marker}")
        return revision
    if not (path / ".git").exists():
        return None
    result = subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else None


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def isolate_checkpoint(source, destination):
    """Copy editable metadata/code and reference read-only large tensor files."""
    if destination.is_symlink() or destination.resolve() == source.resolve():
        raise ValueError("Checkpoint metadata needs its own private worker directory")
    if not (source / "config.json").is_file():
        raise FileNotFoundError(f"No checkpoint config at {source}")
    destination.mkdir(parents=True, exist_ok=True)
    files = []
    for path in sorted(source.iterdir()):
        if not path.is_file() or path.name.startswith("."):
            continue
        target = destination / path.name
        is_tensor = path.suffix in (".safetensors", ".pt", ".bin")
        if not is_tensor and (target.is_symlink() or (target.is_file() and target.stat().st_nlink > 1)):
            raise ValueError(f"Editable checkpoint metadata must be a private file: {path.name}")
        if target.exists() and not target.is_file():
            raise ValueError(f"Isolated checkpoint entry is not a file: {path.name}")
        if is_tensor and target.is_symlink() and target.resolve() != path.resolve():
            raise ValueError(f"Isolated tensor points at another checkpoint: {path.name}")
        if not target.exists():
            if is_tensor:
                target.symlink_to(relative(path, destination))
            else:
                shutil.copy2(path, target)
        elif is_tensor and (not target.is_symlink() or target.resolve() != path.resolve()):
            raise ValueError(f"Isolated tensor does not reference the selected checkpoint: {path.name}")
        files.append({"name": path.name, "size": path.stat().st_size,
                      "mode": "relative_tensor_symlink" if is_tensor else "local_copy"})
    return files


def configure_runtime(args, output, source, libero):
    os.environ.update({
        "CUDA_VISIBLE_DEVICES": str(args.gpu), "MUJOCO_GL": "egl", "PYOPENGL_PLATFORM": "egl",
        "MUJOCO_EGL_DEVICE_ID": str(args.gpu), "PYTHONDONTWRITEBYTECODE": "1",
        "TOKENIZERS_PARALLELISM": "false", "WANDB_MODE": "disabled",
        "TF_CPP_MIN_LOG_LEVEL": "2", "TF_NUM_INTRAOP_THREADS": "2", "TF_NUM_INTEROP_THREADS": "2",
        "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "4",
        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
        "HF_MODULES_CACHE": str(output / "cache/hf_modules"),
        "NUMBA_CACHE_DIR": str(output / "cache/numba"),
        "MPLCONFIGDIR": str(output / "cache/matplotlib"),
    })
    config_dir = output / "libero_config"
    config_dir.mkdir(exist_ok=True)
    assets = libero / "libero/libero"
    unused_datasets = output / "unused_datasets"
    unused_datasets.mkdir(exist_ok=True)
    # JSON is a valid YAML subset; paths are derived at runtime for LIBERO.
    write_json(config_dir / "config.yaml", {
        "benchmark_root": str(assets), "bddl_files": str(assets / "bddl_files"),
        "init_states": str(assets / "init_files"), "assets": str(assets / "assets"),
        "datasets": str(unused_datasets),
    })
    os.environ["LIBERO_CONFIG_PATH"] = str(config_dir)
    for path in (libero, source):
        sys.path.insert(0, str(path))
    # Upstream checkpoint code synchronization scans ./prismatic.
    prismatic_link = output / "prismatic"
    if prismatic_link.exists() and prismatic_link.resolve() != (source / "prismatic").resolve():
        raise ValueError("The previous worker uses a different OFT source")
    if not prismatic_link.exists():
        prismatic_link.symlink_to(relative(source / "prismatic", output), target_is_directory=True)
    os.chdir(output)


def validate_action_chunk(actions, expected_rows=8, expected_columns=7):
    """Validate without coercing or changing the actions returned to the caller."""
    if len(actions) != expected_rows or any(len(row) != expected_columns for row in actions):
        raise ValueError(f"Expected action shape ({expected_rows}, {expected_columns})")
    values = [[float(value) for value in row] for row in actions]
    if not all(math.isfinite(value) for row in values for value in row):
        raise ValueError("Policy returned non-finite actions")
    return values


class EpisodeLog:
    """Capture errors swallowed by the upstream episode loop, keeping its log."""
    def __init__(self, stream):
        self.stream = stream
        self.errors = []

    def write(self, message):
        self.stream.write(message)
        for line in message.splitlines():
            if line.startswith("Episode error:"):
                self.errors.append(line.removeprefix("Episode error:").strip())

    def flush(self):
        self.stream.flush()


class ActionAudit:
    def __init__(self, function, output, rows, columns, wrist_mode="normal"):
        if wrist_mode not in WRIST_MODES:
            raise ValueError(f"Unknown wrist mode: {wrist_mode}")
        self.function, self.output = function, output
        self.rows, self.columns = rows, columns
        self.wrist_mode = wrist_mode
        self.calls = 0
        self.episode_calls = 0
        self.environment = None
        self.queries = []

    def begin_episode(self, environment):
        self.environment = environment
        self.episode_calls = 0
        self.queries = []

    def __call__(self, *args, **kwargs):
        # The upstream helper replaces observation['state'] in place. Capture
        # raw proprioception and images before calling it.
        observation = args[2] if len(args) > 2 else kwargs.get("obs")
        policy_args, policy_kwargs = args, kwargs
        policy_observation = observation
        if self.wrist_mode == "blocked":
            import numpy as np

            if observation is None or "wrist_image" not in observation:
                raise ValueError("Blocked wrist mode requires a wrist_image observation")
            wrist = np.asarray(observation["wrist_image"])
            if wrist.dtype != np.uint8 or wrist.ndim != 3 or wrist.shape[-1] != 3:
                raise ValueError("Wrist image must be HWC uint8 RGB before blocking")
            policy_observation = dict(observation)
            policy_observation["wrist_image"] = np.full(wrist.shape, BLOCKED_WRIST_RGB[0],
                                                        dtype=np.uint8)
            if len(args) > 2:
                policy_args = (*args[:2], policy_observation, *args[3:])
            else:
                policy_kwargs = dict(kwargs, obs=policy_observation)
        query = {"query_index": self.episode_calls, "wrist_mode": self.wrist_mode}
        if observation is not None:
            query["raw_proprio"] = [float(x) for x in observation["state"]]
            query["source_image_sha256"] = {key: array_sha256(observation[key]) for key in
                                             ("full_image", "wrist_image") if key in observation}
            query["image_sha256"] = {key: array_sha256(policy_observation[key]) for key in
                                      ("full_image", "wrist_image") if key in policy_observation}
        if self.environment is not None:
            query["simulation_steps"] = self.environment.steps
            query["state_sha256"] = array_sha256(self.environment.get_sim_state())
        actions = self.function(*policy_args, **policy_kwargs)
        values = validate_action_chunk(actions, self.rows, self.columns)
        query["actions"] = values
        self.queries.append(query)
        self.calls += 1
        self.episode_calls += 1
        if self.calls == 1:
            write_json(self.output / "inference_check.json", {
                "status": "passed", "shape": [self.rows, self.columns], "finite": True,
                "actions_before_environment_processing": values,
                "wrist_mode": self.wrist_mode,
                "blocked_wrist_rgb": list(BLOCKED_WRIST_RGB) if self.wrist_mode == "blocked" else None,
                "observation_source": "First policy query during a real closed-loop episode",
            })
        return actions


class CountedEnvironment:
    def __init__(self, env):
        self.env = env
        self.steps = 0
        self.executed_actions = []

    def __getattr__(self, name):
        return getattr(self.env, name)

    def step(self, action):
        result = self.env.step(action)
        self.executed_actions.append([float(value) for value in action])
        self.steps += 1
        return result


def summarize(records, expected):
    success = sum(record["status"] == "success" for record in records)
    errors = sum(record["status"] == "error" for record in records)
    attempted = len(records)
    completed = attempted - errors
    return {"expected_episodes": expected, "attempted_episodes": attempted,
            "completed_episodes": completed, "successes": success,
            "task_failures": attempted - success - errors, "errors": errors,
            "success_rate_all_attempted": success / attempted if attempted else None,
            "success_rate_completed": success / completed if completed else None,
            "evaluation_complete": attempted == expected,
            "all_requested_episodes_completed_without_error": attempted == expected and errors == 0}


def save_video(images, path):
    if not images:
        return None
    import imageio
    with imageio.get_writer(str(path), fps=30) as writer:
        for frame in images:
            writer.append_data(frame)
    return path.name


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oft-source", default="assets/oft/openvla-oft")
    parser.add_argument("--libero-root", default="assets/oft/libero")
    parser.add_argument("--suite", type=normalize_suite, default="libero_spatial")
    parser.add_argument("--checkpoint", help="Local OFT checkpoint; defaults to the selected suite")
    parser.add_argument("--output")
    parser.add_argument("--gpu", type=int, default=3)
    parser.add_argument("--task-ids", type=parse_indices, default=list(range(10)))
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--init-indices", type=parse_indices)
    group.add_argument("--trials-per-task", type=int, default=5)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--wrist-mode", choices=WRIST_MODES, default="normal",
                        help="Policy wrist input: normal observation or constant RGB (127,127,127)")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--paired-textures", action="store_true",
                        help="Compare the same added decoy with original and fixed textures")
    parser.add_argument("--fixed-texture", help="Opaque PNG texture; omitted uses a fixed neutral checkerboard")
    parser.add_argument("--decoy-position", type=float, nargs=3, metavar=("X", "Y", "Z"))
    parser.add_argument("--decoy-clearance", type=float, default=0.015)
    args = parser.parse_args(argv)
    if args.gpu < 0 or not 1 <= args.trials_per_task <= 50 or max(args.task_ids) > 9:
        parser.error("GPU must be nonnegative, trials in [1, 50], and task IDs in [0, 9]")
    if not math.isfinite(args.decoy_clearance) or args.decoy_clearance < 0:
        parser.error("Decoy clearance must be finite and nonnegative")
    if args.decoy_position is not None and not all(math.isfinite(v) for v in args.decoy_position):
        parser.error("Decoy position must contain finite values")
    if not args.paired_textures and (args.fixed_texture or args.decoy_position):
        parser.error("Fixed texture and decoy position require --paired-textures")
    if args.checkpoint is None:
        args.checkpoint = get_suite(args.suite)["checkpoint_dir"]
    if args.output is None:
        mode = "oft_paired" if args.paired_textures else "oft_clean"
        args.output = f"outputs/runs/{mode}/{args.suite}"
    if args.init_indices is None:
        args.init_indices = list(range(args.trials_per_task))
    if max(args.init_indices) > 49:
        parser.error("Official LIBERO initial state IDs must lie in [0, 49]")
    return args


def main(argv=None):
    args = parse_args(argv)
    source, libero, checkpoint, output = (project_path(getattr(args, key)) for key in
                                         ("oft_source", "libero_root", "checkpoint", "output"))
    manifest_path = output / "manifest.json"
    if manifest_path.exists() and not args.resume:
        raise FileExistsError("Output already contains a run; choose a new --output or use --resume")
    if args.resume and not manifest_path.exists():
        raise FileNotFoundError("--resume requires an existing manifest")
    if output.exists() and not manifest_path.exists() and any(output.iterdir()):
        raise FileExistsError("Output is not empty and has no run manifest")
    # Validate the model before creating a run or loading large tensors.
    for path in (source / "experiments/robot/libero/run_libero_eval.py",
                 source / "prismatic/models/action_heads.py", libero / "libero/libero/benchmark/__init__.py"):
        if not path.is_file():
            raise FileNotFoundError(f"Required OFT/LIBERO source is missing: {path}")
    model_identity = checkpoint_identity(checkpoint, args.suite)
    code_identity = source_identity(PROJECT_ROOT, source, libero)
    output.mkdir(parents=True, exist_ok=True)
    texture_info, texture_path = None, None
    if args.paired_textures:
        from vladecoy.oft.fixed_scene import prepare_fixed_texture
        texture_path = output / "inputs/fixed_texture.png"
        texture_info = prepare_fixed_texture(
            project_path(args.fixed_texture) if args.fixed_texture else None, texture_path)
    conditions = ("clean_decoy", "fixed_texture") if args.paired_textures else ("original_clean",)
    identity = {"suite": args.suite, "task_ids": args.task_ids, "init_indices": args.init_indices,
                "seed": args.seed, "checkpoint": relative(checkpoint, output),
                "oft_revision": git_revision(source), "libero_revision": git_revision(libero),
                "evaluation_mode": "fixed_texture_pair" if args.paired_textures else "original_clean",
                "wrist_mode": args.wrist_mode,
                "blocked_wrist_rgb": list(BLOCKED_WRIST_RGB) if args.wrist_mode == "blocked" else None,
                "fixed_texture_sha256": texture_info["snapshot_sha256"] if texture_info else None,
                "decoy_position": args.decoy_position if args.paired_textures else None,
                "decoy_clearance": args.decoy_clearance if args.paired_textures else None,
                "checkpoint_identity": model_identity, "source_identity": code_identity}
    records, previous = [], None
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text())
        if previous["identity"] != identity:
            raise ValueError("Resume model/code/texture/configuration differs; use a new output directory")
        episode_file = output / "episodes.jsonl"
        if episode_file.exists():
            records = [json.loads(line) for line in episode_file.read_text().splitlines() if line.strip()]
    completed_keys = validate_existing_records(records, identity)
    for row in records:
        if row["status"] == "error":
            continue
        for field in ("video", "trace"):
            path = (output / row.get(field, "")).resolve()
            if not path.is_relative_to(output) or not path.is_file() or path.stat().st_size == 0:
                raise ValueError(f"Completed episode has a missing/invalid {field}; preserve run and use new output")
    local_checkpoint = output / "checkpoint"
    files = isolate_checkpoint(checkpoint, local_checkpoint)
    manifest = previous or {
        "created_at": datetime.now(timezone.utc).isoformat(), "identity": identity,
        "scope": "Normal OFT closed-loop inference with predetermined, fixed appearance conditions"
                 if args.paired_textures else "Normal OFT inference in original LIBERO scenes",
        "texture_perturbation": args.paired_textures, "texture_optimization": False,
        "environment_seed": 0, "tensorflow_gpu_disabled": True, "checkpoint_files": files,
        "runner_sha256": sha256(Path(__file__).resolve()), "paths_relative_to": "worker output directory",
        "oft_source": relative(source, output), "libero_source": relative(libero, output),
        "checkpoint_config_sha256_before_loading": sha256(checkpoint / "config.json"),
        "fixed_texture": texture_info, "conditions": list(conditions),
        "video_semantics": "Native main-camera frames before policy center crop; no synthetic compositing",
        "action_semantics": "8x7 unnormalized outputs before environment gripper processing",
        "resume_semantics": "Recorded errors remain errors; use a new run for retries",
    }
    manifest["gpu"] = args.gpu
    write_json(manifest_path, manifest)
    expected = len(args.task_ids) * len(args.init_indices) * len(conditions)
    configure_runtime(args, output, source, libero)
    write_json(output / "summary.json", summarize(records, expected))
    upstream, original_get_action = None, None
    try:
        import tensorflow as tf
        tf.config.set_visible_devices([], "GPU")
        import torch
        import numpy as np
        from experiments.robot.libero import run_libero_eval as upstream
        from prismatic.vla.constants import ACTION_DIM, NUM_ACTIONS_CHUNK
        if NUM_ACTIONS_CHUNK != 8 or ACTION_DIM != 7:
            raise ValueError("Official LIBERO OFT configuration must use an 8x7 action chunk")
        upstream.set_seed_everywhere(args.seed)
        cfg = upstream.GenerateConfig(pretrained_checkpoint=str(local_checkpoint),
                                      task_suite_name=args.suite, num_trials_per_task=len(args.init_indices),
                                      seed=args.seed, local_log_dir=str(output / "logs"), use_wandb=False)
        upstream.validate_config(cfg)
        started = time.monotonic()
        model, action_head, proprio_projector, noisy_action_projector, processor = upstream.initialize_model(cfg)
        manifest.update({"model_load_seconds": time.monotonic() - started,
                         "torch_version": torch.__version__, "cuda_version": torch.version.cuda,
                         "gpu_name": torch.cuda.get_device_name(0), "model_loaded": True,
                         "config": {**asdict(cfg), "pretrained_checkpoint": "checkpoint", "local_log_dir": "logs"}})
        write_json(manifest_path, manifest)
        original_get_action = upstream.get_action
        audit = ActionAudit(original_get_action, output, NUM_ACTIONS_CHUNK, ACTION_DIM,
                            wrist_mode=args.wrist_mode)
        upstream.get_action = audit
        suite = upstream.benchmark.get_benchmark_dict()[args.suite]()
        resize_size = upstream.get_image_resize_size(cfg)
        for name in ("videos", "traces", "frames"):
            (output / name).mkdir(exist_ok=True)
        index = {(r["task_id"], r["init_index"], r.get("condition", "original_clean")): r for r in records}
        with (output / "episodes.jsonl").open("a") as episode_stream, (output / "episodes.log").open("a") as log_stream:
            for task_id in args.task_ids:
                task = suite.get_task(task_id)
                initial_states = suite.get_task_init_states(task_id)
                if max(args.init_indices) >= len(initial_states):
                    raise IndexError(f"Requested init state exceeds task {task_id} initial-state count")
                bddl = libero / "libero/libero/bddl_files" / task.problem_folder / task.bddl_file
                for init_index in args.init_indices:
                    for condition in conditions:
                        key = (task_id, init_index, condition)
                        if key in completed_keys:
                            continue
                        start = time.monotonic()
                        record = {"suite": args.suite, "condition": condition, "task_id": task_id,
                                  "task_name": task.name, "task_description": task.language,
                                  "init_index": init_index, "seed": args.seed, "environment_seed": 0,
                                  "bddl_sha256": sha256(bddl), "status": "error", "success": False,
                                  "initial_state_sha256": hashlib.sha256(np.asarray(initial_states[init_index]).tobytes()).hexdigest(),
                                  "errors": []}
                        log = EpisodeLog(log_stream)
                        frames, env, scene_env = [], None, None
                        audit.begin_episode(None)
                        stem = f"task_{task_id:02d}_init_{init_index:02d}_{condition}"
                        try:
                            # Reset RNG for each condition, using a fresh environment.
                            # Pair placement depends only on scene geometry, never policy output.
                            upstream.set_seed_everywhere(args.seed)
                            base_env, _ = upstream.get_libero_env(task, cfg.model_family, resolution=cfg.env_img_res)
                            env = base_env
                            if args.paired_textures:
                                from vladecoy.oft.fixed_scene import wrap_fixed_decoy
                                position = args.decoy_position
                                if condition == "fixed_texture":
                                    baseline = index[(task_id, init_index, "clean_decoy")]
                                    if "scene" not in baseline:
                                        raise ValueError("Clean condition has no valid scene/placement to pair")
                                    position = baseline["scene"]["decoy_position"]
                                scene_env = wrap_fixed_decoy(base_env, condition=condition,
                                    texture_path=texture_path if condition == "fixed_texture" else None,
                                    position=position, clearance=args.decoy_clearance, seed=0)
                                env = scene_env
                            env = CountedEnvironment(env)
                            audit.begin_episode(env)
                            success, frames = upstream.run_episode(cfg, env, task.language, model, resize_size,
                                processor, action_head, proprio_projector, noisy_action_projector,
                                initial_states[init_index], log)
                            record.update({"success": bool(success) and not log.errors,
                                           "status": "error" if log.errors else ("success" if success else "failure"),
                                           "errors": log.errors,
                                           "simulation_steps_including_settle": env.steps,
                                           "policy_action_chunks": audit.episode_calls})
                            if scene_env is not None:
                                record["scene"] = scene_env.fixed_scene_metadata()
                            if audit.queries:
                                record["first_query_state_sha256"] = audit.queries[0].get("state_sha256")
                                record["first_action_chunk"] = audit.queries[0]["actions"]
                            else:
                                raise ValueError("Episode produced no validated policy query")
                            if condition == "fixed_texture":
                                baseline = index[(task_id, init_index, "clean_decoy")]
                                for field in ("geometry_sha256", "initial_state_sha256", "decoy_position"):
                                    if record["scene"][field] != baseline["scene"][field]:
                                        raise ValueError(f"Fixed-texture pair differs in {field}")
                        except Exception as exc:
                            record.update({"status": "error", "success": False,
                                           "errors": list(log.errors) + [type(exc).__name__ + ": " + str(exc)],
                                           "traceback": traceback.format_exc()})
                            if scene_env is not None and "scene" not in record:
                                try:
                                    record["scene"] = scene_env.fixed_scene_metadata()
                                except Exception:
                                    pass
                        finally:
                            if env is not None:
                                try:
                                    env.close()
                                except Exception as exc:
                                    record.update(status="error", success=False)
                                    record["errors"].append("Environment close: " + str(exc))
                        try:
                            trace_path = output / "traces" / (stem + ".json")
                            write_json(trace_path, {"queries": audit.queries,
                                "executed_actions": getattr(env, "executed_actions", []) if env is not None else [],
                                "settle_steps": cfg.num_steps_wait,
                                "query_action_units": "Unnormalized OFT output before gripper processing",
                                "executed_action_units": "Actual simulator control after gripper processing"})
                            record["trace"] = relative(trace_path, output)
                            if frames:
                                from PIL import Image
                                first_frame = output / "frames" / (stem + ".png")
                                Image.fromarray(frames[0]).save(first_frame)
                                record["first_frame"] = relative(first_frame, output)
                                video_path = output / "videos" / (stem + ".mp4")
                                save_video(frames, video_path)
                                record["video"] = relative(video_path, output)
                                record["video_frames"] = len(frames)
                            elif record["status"] != "error":
                                raise ValueError("Completed episode has no replay frames")
                        except Exception as exc:
                            record["artifact_error"] = type(exc).__name__ + ": " + str(exc)
                        record["elapsed_seconds"] = time.monotonic() - start
                        episode_stream.write(json.dumps(record) + "\n")
                        episode_stream.flush()
                        records.append(record)
                        index[key] = record
                        write_json(output / "summary.json", summarize(records, expected))
                        print(json.dumps({"suite": args.suite, "task_id": task_id, "init_index": init_index,
                            "condition": condition, "status": record["status"],
                            "elapsed_seconds": record["elapsed_seconds"]}), flush=True)
        final = summarize(records, expected)
        final["artifact_errors"] = sum("artifact_error" in record for record in records)
        final["shared_checkpoint_config_unchanged"] = sha256(checkpoint / "config.json") == manifest["checkpoint_config_sha256_before_loading"]
        final["finished_at"] = datetime.now(timezone.utc).isoformat()
        if args.paired_textures:
            from vladecoy.oft.paired_summary import collect_runs, write_outputs
            pair_output = output / "paired_results"
            report = collect_runs([output], pair_output)
            write_outputs(report, pair_output)
            final["paired_results"] = "paired_results/summary.json"
        write_json(output / "summary.json", final)
        return 0 if (final["all_requested_episodes_completed_without_error"] and not final["artifact_errors"]
                     and final["shared_checkpoint_config_unchanged"]) else 1
    except Exception as exc:
        failure = summarize(records, expected)
        failure.update({"fatal_error": type(exc).__name__ + ": " + str(exc), "traceback": traceback.format_exc()})
        write_json(output / "summary.json", failure)
        traceback.print_exc()
        return 1
    finally:
        if upstream is not None and original_get_action is not None:
            upstream.get_action = original_get_action


if __name__ == "__main__":
    sys.exit(main())
