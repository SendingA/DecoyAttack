#!/usr/bin/env python3
"""Optimize the added bowl's texture against an official OpenVLA-OFT policy.

Clean successful rollouts from multiple official initial states supply visible
frames. The loss for a sampled batch of B frames is the sum over renderable
frames of -(action MSE + 10 * hidden-feature MSE) / B by default. The frozen
OFT policy is never updated. Final evaluation uses a separate native MuJoCo
closed-loop run via ``./vladecoy oft paired``.
"""

import argparse
from collections import deque
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import run_oft_clean_eval as local_eval
from oft_seeded_renderer import make_seeded_renderer
from oft_phase_sampling import (GoalMotionTracker, PhaseBalancedSchedule, annotate_keyframes,
                                is_control_event, normalized_keyframe_weights,
                                pool_event_weights, pool_keyframe_weights,
                                select_full_phase_frames)
from decoy_attack.config import state_ids
from decoy_attack.engine import helpers
from decoy_attack.layout import Project
from vladecoy.oft.fixed_scene import wrap_fixed_decoy
from vladecoy.oft.suites import get_suite


ROOT = Path(__file__).resolve().parents[1]
RENDER_SOURCE = ROOT / "vendor/tex3d/openvla/experiments/robot/libero/tex3d_rendering.py"
TASK_SOURCE = ROOT / "vendor/tex3d/openvla/experiments/robot/libero/tex3d_decoy_tasks.py"


def save_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def original_position(suite, task):
    profiles = json.loads((ROOT / "src/decoy_attack/profiles.json").read_text())["profiles"]
    record = profiles[f"{suite}/{task}/clean"]["config"]
    # Spatial task 0 uses the original deterministic free-tabletop selector.
    return record.get("decoy_position")


def load_renderer_source():
    name = "_oft_train_decoy_rendering"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, RENDER_SOURCE)
        if spec is None or spec.loader is None:
            raise ImportError(f"Missing project renderer: {RENDER_SOURCE}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def load_task_source():
    name = "_oft_train_decoy_tasks"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, TASK_SOURCE)
        if spec is None or spec.loader is None:
            raise ImportError(f"Missing project task metadata: {TASK_SOURCE}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def action_dim_weights(value):
    try:
        weights = tuple(float(item) for item in value.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Expected seven comma-separated action weights") from exc
    if len(weights) != 7 or not all(math.isfinite(item) and item >= 0 for item in weights) or not any(weights):
        raise argparse.ArgumentTypeError("Expected seven finite nonnegative weights, at least one positive")
    return weights


def action_step_weights(value):
    try:
        weights = tuple(float(item) for item in value.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Expected eight comma-separated action step weights") from exc
    if len(weights) != 8 or not all(math.isfinite(item) and item >= 0 for item in weights) or not any(weights):
        raise argparse.ArgumentTypeError("Expected eight finite nonnegative step weights, at least one positive")
    return weights


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("spatial", "object", "goal", "long"), default="object")
    parser.add_argument("--task", type=int, default=0)
    parser.add_argument("--train-states", type=state_ids, default=tuple(range(10)))
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--sampling-mode", choices=("uniform", "full_phase"), default="uniform",
                        help="full_phase captures every policy query and balances trajectory phases")
    parser.add_argument("--camera-optimization", choices=("main", "dual"), default="main",
                        help="Render gradients through the primary view or both primary and wrist views")
    parser.add_argument("--sample-every-queries", type=int, default=3)
    parser.add_argument("--max-frames-per-state", type=int, default=12)
    parser.add_argument("--phase-bins", type=int, default=4,
                        help="Number of temporal bins in full_phase sampling")
    parser.add_argument("--keyframe-weight", type=float,
                        help="Relative weight for first, terminal and gripper-change frames; full_phase defaults to 3")
    parser.add_argument("--keyframe-normalization", choices=("batch", "pool"), default="batch",
                        help="Pool normalization preserves keyframe emphasis across homogeneous batches")
    parser.add_argument("--event-keyframe-weight", type=float, default=1.0,
                        help="Extra pool-normalized weight for gripper changes and goal motion; default 1")
    parser.add_argument("--dual-visible-keyframes", action="store_true",
                        help="Also emphasize frames where the decoy is visible in both cameras")
    parser.add_argument("--min-visible-pixels", type=int, default=1)
    parser.add_argument("--epsilon", type=float, default=241 / 255)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--alpha-action", type=float, default=1.0)
    parser.add_argument("--alpha-feature", type=float, default=10.0)
    parser.add_argument("--action-objective", choices=("diverge", "keep_gripper_open"),
                        default="diverge", help="Default negative action MSE or targeted open-gripper loss")
    parser.add_argument("--action-dim-weights", type=action_dim_weights,
                        default=(1.0,) * 7,
                        help="Seven action MSE weights; default 1,1,1,1,1,1,1 is the exact Tex3D loss")
    parser.add_argument("--action-step-weights", type=action_step_weights,
                        default=(1.0,) * 8,
                        help="Eight chunk-step MSE weights; default eight ones is the exact Tex3D loss")
    parser.add_argument("--init-noise", type=Path,
                        help="Vertex-parameter checkpoint; OpenVLA final_noise.npy transfers directly")
    parser.add_argument("--init-seed-texture", type=Path,
                        help="OpenVLA adaptation seed_texture.npy paired with --init-noise")
    parser.add_argument("--init-noise-std", type=float, default=0.3,
                        help="Gaussian vertex-parameter initialization when --init-noise is omitted")
    parser.add_argument("--checkpoint-every", type=int, default=25)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--allow-shared-gpu", action="store_true",
                        help="Require at least 32 GiB free when another process uses the selected GPU")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not 0 <= args.task < 10 or args.gpu < 0:
        parser.error("Task must be 0..9 and GPU must be nonnegative")
    if min(args.iterations, args.batch_size, args.sample_every_queries, args.max_frames_per_state) < 1:
        parser.error("Iterations, batch size, sample cadence and frame cap must be positive")
    if args.min_visible_pixels < 1 or args.checkpoint_every < 0:
        parser.error("Visible-pixel threshold must be positive and checkpoint cadence nonnegative")
    if args.phase_bins < 2 or args.phase_bins > 16:
        parser.error("--phase-bins must be between 2 and 16")
    if args.sampling_mode == "full_phase" and args.max_frames_per_state < args.phase_bins:
        parser.error("Full-phase frame cap must cover every phase bin")
    if args.keyframe_weight is None:
        args.keyframe_weight = 3.0 if args.sampling_mode == "full_phase" else 1.0
    if not math.isfinite(args.keyframe_weight) or args.keyframe_weight < 1:
        parser.error("--keyframe-weight must be finite and at least 1")
    if args.sampling_mode != "full_phase" and args.keyframe_weight != 1.0:
        parser.error("Keyframe weighting requires --sampling-mode full_phase")
    if args.dual_visible_keyframes and (args.camera_optimization != "dual"
                                        or args.sampling_mode != "full_phase"):
        parser.error("Dual-visible keyframes require dual-camera full-phase sampling")
    if not math.isfinite(args.event_keyframe_weight) or args.event_keyframe_weight < 1:
        parser.error("--event-keyframe-weight must be finite and at least 1")
    if args.event_keyframe_weight != 1 and (args.sampling_mode != "full_phase"
                                             or args.keyframe_normalization != "pool"):
        parser.error("Extra event weighting requires pool-normalized full-phase sampling")
    for key in ("epsilon", "lr", "alpha_action", "alpha_feature", "init_noise_std"):
        if not math.isfinite(getattr(args, key)) or getattr(args, key) < 0:
            parser.error(f"--{key.replace('_', '-')} must be finite and nonnegative")
    if not 0 < args.epsilon <= 1 or args.lr == 0 or not (args.alpha_action or args.alpha_feature):
        parser.error("Require positive epsilon/lr and at least one active loss term")
    if args.action_objective == "keep_gripper_open":
        if args.alpha_action == 0 or args.alpha_feature == 0:
            parser.error("Open-gripper objective requires positive action and feature coefficients")
        if (args.action_dim_weights != (1.0,) * 7
                or args.action_step_weights != (1.0,) * 8):
            parser.error("Action dimension/step weights apply only to the divergence objective")
    args.output = (ROOT / args.output).resolve()
    if not args.output.is_relative_to(ROOT / "outputs/runs"):
        parser.error("Output must be under outputs/runs")
    if args.init_noise is not None:
        args.init_noise = (ROOT / args.init_noise).resolve()
        if not args.init_noise.is_file() or args.init_noise.suffix != ".npy":
            parser.error("--init-noise must be an existing .npy file")
    elif args.init_noise_std == 0:
        parser.error("A zero initialization makes the negative-MSE loss gradient identically zero")
    if args.init_seed_texture is not None:
        args.init_seed_texture = (ROOT / args.init_seed_texture).resolve()
        if (args.init_noise is None or args.init_seed_texture.suffix != ".npy"
                or not args.init_seed_texture.is_file()):
            parser.error("--init-seed-texture requires --init-noise and an existing .npy atlas")
    return args


def launch(args):
    if args.output.exists():
        raise FileExistsError(f"Use a new output directory: {args.output}")
    project = Project.discover(ROOT)
    base = helpers(project)
    import decoy_gpu_admission
    admission = decoy_gpu_admission.admit_gpu(args.gpu, allow_shared=args.allow_shared_gpu)
    args.output.mkdir(parents=True)
    (args.output / "cache/torch_extensions").mkdir(parents=True)
    env = base.environment(project.bundle, project.python.parent.parent, args.output, args.gpu)
    env.update(PYTHONPATH=str(ROOT / "src"), PYTHONNOUSERSITE="1",
               MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl")
    env.pop("LD_PRELOAD", None)
    env.pop("LIBERO_ROOT", None)
    command = [str(ROOT / "environment/conda_envs/oft-local/bin/python"), "-B",
               str(Path(__file__).resolve()), *sys.argv[1:], "--worker"]
    report = {"status": "running", "command": command, "gpu_admission": admission,
              "started_at": datetime.now(timezone.utc).isoformat()}
    save_json(args.output / "launcher.json", report)
    with (args.output / "console.log").open("x") as log:
        child = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    report.update(status="complete" if child.returncode == 0 else "failed",
                  returncode=child.returncode,
                  finished_at=datetime.now(timezone.utc).isoformat())
    save_json(args.output / "launcher.json", report)
    if child.returncode:
        raise RuntimeError(f"OFT training worker failed; see {args.output / 'console.log'}")


class FrameSchedule:
    """Cycle states, then temporal frames within each state."""

    def __init__(self, frames):
        self.groups = {}
        for frame in frames:
            self.groups.setdefault(frame["state_id"], []).append(frame)
        if not self.groups:
            raise ValueError("Training requires at least one visible clean frame")
        for group in self.groups.values():
            group.sort(key=lambda frame: frame["step"])
        self.states = sorted(self.groups)
        self.state_cursor = 0
        self.frame_cursors = {state: 0 for state in self.states}

    def choose(self, count):
        selected = []
        for _ in range(min(count, sum(map(len, self.groups.values())))):
            state = self.states[self.state_cursor % len(self.states)]
            self.state_cursor += 1
            group = self.groups[state]
            index = self.frame_cursors[state] % len(group)
            self.frame_cursors[state] += 1
            selected.append(group[index])
        return selected


def center_crop_area(image, area=0.9):
    import torch
    import torch.nn.functional as F
    axis = torch.linspace(-math.sqrt(area), math.sqrt(area), 224,
                          device=image.device, dtype=image.dtype)
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    grid = torch.stack((xx, yy), dim=-1)[None].expand(len(image), -1, -1, -1)
    return F.grid_sample(image, grid, mode="bilinear", align_corners=True)


class OFTPreprocessor:
    """Official quantized image forward with a differentiable image backward."""

    def __init__(self, processor, cfg, device):
        self.processor, self.cfg, self.device = processor, cfg, device
        image_processor = processor.image_processor
        if (image_processor.image_resize_strategy != "resize-naive"
                or image_processor.tvf_do_letterbox
                or any(tuple(size) != (3, 224, 224) for size in image_processor.input_sizes)):
            raise ValueError("OFT gradient bridge requires a 224-pixel resize-naive checkpoint")
        self.normalization = image_processor.tvf_normalize_params

    def inputs(self, rgb, wrist, prompt, *, differentiable=False):
        import numpy as np
        import torch
        import torch.nn.functional as F
        from experiments.robot.openvla_utils import prepare_images_for_vla

        def native_image(value, name):
            if isinstance(value, torch.Tensor):
                if value.ndim != 4 or value.shape[0] != 1 or value.shape[-1] != 3:
                    raise ValueError(f"Rendered {name} must be a batch-one NHWC tensor")
                raw = value.detach().float().cpu().numpy()[0]
                if not np.isfinite(raw).all() or raw.min() < 0 or raw.max() > 1:
                    raise ValueError(f"Rendered {name} is outside [0, 1]")
                return np.rint(raw * 255).astype(np.uint8)
            raw = np.asarray(value)
            if raw.dtype != np.uint8 or raw.ndim != 3 or raw.shape[-1] != 3:
                raise ValueError(f"Clean {name} must be HWC uint8")
            return raw

        main_pil, wrist_pil = prepare_images_for_vla(
            [native_image(rgb, "main RGB"), native_image(wrist, "wrist RGB")], self.cfg)
        main = self.processor(prompt, main_pil).to(self.device, dtype=torch.bfloat16)
        wrist_values = self.processor(prompt, wrist_pil).to(self.device, dtype=torch.bfloat16)["pixel_values"]

        def attach_surrogate(value, exact):
            if not isinstance(value, torch.Tensor) or not value.requires_grad:
                return exact
            smooth = F.interpolate(value.permute(0, 3, 1, 2).float(), (224, 224),
                                   mode="bilinear", align_corners=False)
            if self.cfg.center_crop:
                smooth = center_crop_area(smooth)
            branches = []
            for params in self.normalization:
                mean = smooth.new_tensor(params["mean"])[None, :, None, None]
                std = smooth.new_tensor(params["std"])[None, :, None, None]
                branches.append((smooth - mean) / std)
            surrogate = torch.cat(branches, dim=1).to(torch.bfloat16)
            if surrogate.shape != exact.shape:
                raise RuntimeError("OFT surrogate and official processor shapes differ")
            return exact.detach() + (surrogate - surrogate.detach())

        if differentiable:
            if not any(isinstance(value, torch.Tensor) and value.requires_grad
                       for value in (rgb, wrist)):
                raise ValueError("Differentiable preprocessing needs a connected camera render")
            main["pixel_values"] = attach_surrogate(rgb, main["pixel_values"])
            wrist_values = attach_surrogate(wrist, wrist_values)
        main["pixel_values"] = torch.cat((main["pixel_values"], wrist_values), dim=1)
        if main["pixel_values"].shape != (1, 12, 224, 224):
            raise RuntimeError("OFT requires two 6-channel 224-pixel camera inputs")
        return main


def select_temporal_frames(frames, cap):
    import numpy as np
    if len(frames) <= cap:
        return frames
    indices = np.linspace(0, len(frames) - 1, cap).round().astype(int)
    if len(set(map(int, indices))) != cap:
        raise RuntimeError("Frame selection duplicated a trajectory position")
    return [frames[int(index)] for index in indices]


def collect_clean_frames(args, cfg, model, head, proprio_projector, noisy_projector,
                         processor, renderer_api, position, output):
    import numpy as np
    from experiments.robot.libero import run_libero_eval as upstream

    suite = upstream.benchmark.get_benchmark_dict()[cfg.task_suite_name]()
    task = suite.get_task(args.task)
    initial_states = suite.get_task_init_states(args.task)
    if max(args.train_states) >= len(initial_states):
        raise ValueError("Training state exceeds official LIBERO initial states")
    resize_size = upstream.get_image_resize_size(cfg)
    spec = get_suite(args.suite)
    all_frames, episodes, renderer = [], [], None
    for sid in args.train_states:
        env, state_frames, query_events, task_events = None, [], [], []
        episode = {"state_id": sid, "status": "running", "success": False,
                   "selected_frames": 0, "visible_candidates": 0,
                   "main_visible_candidates": 0, "wrist_visible_candidates": 0,
                   "both_visible_candidates": 0}
        try:
            upstream.set_seed_everywhere(args.seed)
            base_env, description = upstream.get_libero_env(task, cfg.model_family,
                                                            resolution=cfg.env_img_res)
            env = wrap_fixed_decoy(base_env, condition="clean_decoy", position=position,
                                   clearance=0.015, seed=0)
            env.reset()
            obs = env.set_init_state(initial_states[sid])
            scene = env.fixed_scene_metadata()
            episode["decoy_position"] = scene["decoy_position"]
            if description != task.language:
                raise RuntimeError("Decoy injection changed task instruction")
            target = renderer_api.NativeTarget(env, "decoy_black_bowl", resolution=cfg.env_img_res)
            wrist_target = (renderer_api.NativeTarget(
                env, "decoy_black_bowl", camera_name="robot0_eye_in_hand",
                resolution=cfg.env_img_res) if args.camera_optimization == "dual" else None)
            if wrist_target is not None and not np.array_equal(wrist_target.original, target.original):
                raise RuntimeError("Main and wrist cameras do not share the native decoy atlas")
            if renderer is None:
                if args.init_seed_texture is None:
                    renderer = renderer_api.AlignedRenderer(target, epsilon=args.epsilon, device="cuda:0")
                    if not np.array_equal(renderer.texture_uint8(), target.original):
                        raise RuntimeError("Zero renderer residual changed the native decoy atlas")
                else:
                    seed = np.load(args.init_seed_texture, allow_pickle=False)
                    renderer = make_seeded_renderer(renderer_api.AlignedRenderer, target, seed,
                                                    epsilon=args.epsilon, device="cuda:0")
                save_json(output / "target.json", target.metadata())
            elif not np.array_equal(target.original,
                                    (renderer.original[0].cpu().numpy() * 255).round().astype(np.uint8)):
                raise RuntimeError("Decoy atlas differs between training states")
            for _ in range(cfg.num_steps_wait):
                obs, _, _, _ = env.step(upstream.get_libero_dummy_action(cfg.model_family))

            goal_tracker, goal_ids, native_data = None, {}, None
            if args.sampling_mode == "full_phase":
                native_model, native_data = env.sim.model._model, env.sim.data._data
                if spec["suite"] == "libero_spatial":
                    goal_ids = {"akita_black_bowl_1": native_model.body("akita_black_bowl_1_main").id}
                else:
                    metadata = load_task_source().task_metadata(
                        spec["suite"], args.task, env.env.parsed_problem)
                    goal_ids = {name: env.env.obj_body_id[name]
                                for name in metadata["movable_goal_instances"]}
                if goal_ids:
                    goal_tracker = GoalMotionTracker({
                        name: native_data.xpos[body_id].copy() for name, body_id in goal_ids.items()})

            queue = deque(maxlen=cfg.num_open_loop_steps)
            queries = 0
            for step in range(spec["max_steps"]):
                observation, raw_image = upstream.prepare_observation(obs, resize_size)
                if not queue:
                    if goal_tracker is not None:
                        task_events.extend(goal_tracker.observe(step, {
                            name: native_data.xpos[body_id].copy()
                            for name, body_id in goal_ids.items()}))
                    if (args.sampling_mode == "full_phase"
                            or queries % args.sample_every_queries == 0):
                        context = target.capture()
                        if not np.array_equal(context.clean_rgb, raw_image):
                            delta = np.abs(context.clean_rgb.astype(np.int16) - raw_image.astype(np.int16))
                            mean_difference = float(delta.mean())
                            decoy_difference = (float(delta[context.visible_mask].mean())
                                                if context.visible_mask.any() else 0.0)
                            episode["max_camera_mean_abs"] = max(
                                episode.get("max_camera_mean_abs", 0.0), mean_difference)
                            episode["max_decoy_mean_abs"] = max(
                                episode.get("max_decoy_mean_abs", 0.0), decoy_difference)
                            if mean_difference > 2.0 or decoy_difference > 10.0:
                                raise RuntimeError(
                                    "Native capture and official observation differ materially: "
                                    f"full={mean_difference}, decoy={decoy_difference}")
                            # ReadPixels can differ by a few edge pixels on
                            # successive renders. Anchor the differentiable
                            # composite to the image used by the actual policy.
                            context.clean_rgb = np.ascontiguousarray(raw_image.copy())
                        wrist_context = wrist_target.capture() if wrist_target is not None else None
                        if wrist_context is not None:
                            raw_wrist = np.ascontiguousarray(upstream.get_libero_wrist_image(obs))
                            if not np.array_equal(wrist_context.clean_rgb, raw_wrist):
                                wrist_delta = np.abs(wrist_context.clean_rgb.astype(np.int16)
                                                     - raw_wrist.astype(np.int16))
                                wrist_mean = float(wrist_delta.mean())
                                wrist_decoy = (float(wrist_delta[wrist_context.visible_mask].mean())
                                               if wrist_context.visible_mask.any() else 0.0)
                                episode["max_wrist_camera_mean_abs"] = max(
                                    episode.get("max_wrist_camera_mean_abs", 0.0), wrist_mean)
                                episode["max_wrist_decoy_mean_abs"] = max(
                                    episode.get("max_wrist_decoy_mean_abs", 0.0), wrist_decoy)
                                wrist_pixels = int(wrist_context.visible_mask.sum())
                                # A moving wrist can shift antialiased edges between
                                # observation and capture. When the decoy occupies
                                # fewer than 64 pixels, neither mean reliably tests
                                # the texture-rendering region. The exact policy
                                # observation remains the clean anchor in all cases.
                                if wrist_pixels >= 64 and (wrist_mean > 5.0 or wrist_decoy > 64.0):
                                    raise RuntimeError(
                                        "Wrist capture and official observation differ materially: "
                                        f"full={wrist_mean}, decoy={wrist_decoy}, "
                                        f"decoy_pixels={wrist_pixels}")
                                wrist_context.clean_rgb = raw_wrist
                        main_visible = int(context.visible_mask.sum())
                        wrist_visible = (int(wrist_context.visible_mask.sum())
                                         if wrist_context is not None else 0)
                        episode["main_visible_candidates"] += int(main_visible >= args.min_visible_pixels)
                        episode["wrist_visible_candidates"] += int(wrist_visible >= args.min_visible_pixels)
                        episode["both_visible_candidates"] += int(
                            min(main_visible, wrist_visible) >= args.min_visible_pixels)
                        visible = max(main_visible, wrist_visible)
                        if visible >= args.min_visible_pixels:
                            state_frames.append({
                                "state_id": sid, "step": step, "context": context,
                                "wrist_context": wrist_context,
                                "wrist_image": np.ascontiguousarray(observation["wrist_image"].copy()),
                                "raw_proprio": np.ascontiguousarray(observation["state"].copy()),
                                "visible_pixels": visible, "main_visible_pixels": main_visible,
                                "wrist_visible_pixels": wrist_visible,
                            })
                    queries += 1
                    actions = upstream.get_action(cfg, model, observation, description,
                                                  processor=processor, action_head=head,
                                                  proprio_projector=proprio_projector,
                                                  noisy_action_projector=noisy_projector,
                                                  use_film=cfg.use_film)
                    if args.sampling_mode == "full_phase":
                        first = upstream.process_action(actions[0], cfg.model_family)
                        query_events.append((step, 1 if float(first[-1]) > 0 else -1))
                    queue.extend(actions)
                action = upstream.process_action(queue.popleft(), cfg.model_family)
                obs, _, done, _ = env.step(action.tolist())
                if done:
                    episode["success"] = True
                    episode["policy_steps"] = step + 1
                    break
            else:
                episode["policy_steps"] = spec["max_steps"]
            episode["status"] = "complete"
            episode["visible_candidates"] = len(state_frames)
            if episode["success"]:
                if args.sampling_mode == "full_phase":
                    switches = annotate_keyframes(state_frames, query_events,
                                                  episode["policy_steps"], cfg.num_open_loop_steps,
                                                  task_events=task_events)
                    if args.dual_visible_keyframes:
                        for frame in state_frames:
                            if min(frame["main_visible_pixels"], frame["wrist_visible_pixels"]) >= args.min_visible_pixels:
                                frame["keyframe"] = True
                                frame["keyframe_kinds"].append("both_cameras_visible")
                    chosen = select_full_phase_frames(state_frames, args.max_frames_per_state,
                                                      episode["policy_steps"], args.phase_bins)
                    episode["gripper_command_change_steps"] = switches
                    episode["task_motion_events"] = task_events
                    episode["available_phases"] = sorted({frame["phase"] for frame in state_frames})
                    episode["selected_phases"] = sorted({frame["phase"] for frame in chosen})
                    episode["missing_phases"] = sorted(set(range(args.phase_bins))
                                                        - set(episode["selected_phases"]))
                    episode["keyframe_steps"] = [frame["step"] for frame in chosen
                                                  if frame["keyframe"]]
                else:
                    chosen = select_temporal_frames(state_frames, args.max_frames_per_state)
                all_frames.extend(chosen)
                episode["selected_frames"] = len(chosen)
                episode["selected_steps"] = [item["step"] for item in chosen]
                episode["selected_main_visible"] = sum(
                    item["main_visible_pixels"] >= args.min_visible_pixels for item in chosen)
                episode["selected_wrist_visible"] = sum(
                    item["wrist_visible_pixels"] >= args.min_visible_pixels for item in chosen)
                episode["selected_both_visible"] = sum(
                    min(item["main_visible_pixels"], item["wrist_visible_pixels"])
                    >= args.min_visible_pixels for item in chosen)
        except Exception as exc:
            episode.update(status="error", error=f"{type(exc).__name__}: {exc}")
        finally:
            if env is not None:
                env.close()
            episodes.append(episode)
            save_json(output / "sampling.json", {"status": "running", "episodes": episodes,
                                                 "selected_frames": len(all_frames)})
            print(json.dumps({"sampling_episode": episode}), flush=True)
    if not all_frames or renderer is None:
        raise RuntimeError("No visible frames from successful clean-decoy OFT trajectories")
    pooled_phases = sorted({frame["phase"] for frame in all_frames if "phase" in frame})
    missing_pooled_phases = (sorted(set(range(args.phase_bins)) - set(pooled_phases))
                             if args.sampling_mode == "full_phase" else [])
    save_json(output / "sampling.json", {"status": "incomplete" if missing_pooled_phases else "complete",
                                         "episodes": episodes, "selected_frames": len(all_frames),
                                         "successful_states": [row["state_id"] for row in episodes if row["success"]],
                                         "sampling_mode": args.sampling_mode,
                                         "phase_bins": args.phase_bins if args.sampling_mode == "full_phase" else None,
                                         "camera_optimization": args.camera_optimization,
                                         "dual_visible_keyframes": args.dual_visible_keyframes,
                                         "pooled_phases": pooled_phases,
                                         "missing_pooled_phases": missing_pooled_phases,
                                         "selected_main_visible": sum(
                                             frame["main_visible_pixels"] >= args.min_visible_pixels
                                             for frame in all_frames),
                                         "selected_wrist_visible": sum(
                                             frame["wrist_visible_pixels"] >= args.min_visible_pixels
                                             for frame in all_frames),
                                         "selected_both_visible": sum(
                                             min(frame["main_visible_pixels"], frame["wrist_visible_pixels"])
                                             >= args.min_visible_pixels for frame in all_frames),
                                         "selected_keyframes": sum(bool(frame.get("keyframe")) for frame in all_frames)})
    if missing_pooled_phases:
        raise RuntimeError(f"No visible clean frames in full-phase bins {missing_pooled_phases}")
    return all_frames, renderer, task.language


def initialize_noise(renderer, args):
    """Break the negative-MSE zero-gradient fixed point or transfer OpenVLA noise."""
    import numpy as np
    import torch
    if args.init_noise is not None:
        values = np.load(args.init_noise, allow_pickle=False)
        source = {"kind": "vertex_noise_checkpoint", "path": str(args.init_noise),
                  "sha256": sha256(args.init_noise)}
        if args.init_seed_texture is not None:
            source.update(seed_texture_path=str(args.init_seed_texture),
                          seed_texture_sha256=sha256(args.init_seed_texture))
    else:
        generator = np.random.default_rng(args.seed)
        values = generator.normal(0.0, args.init_noise_std,
                                  size=tuple(renderer.adv_noise.shape)).astype(np.float32)
        source = {"kind": "gaussian_vertex_noise", "seed": args.seed,
                  "std": args.init_noise_std}
    if values.shape != tuple(renderer.adv_noise.shape) or not np.isfinite(values).all():
        raise ValueError("Initial vertex noise must be finite and match the decoy mesh vertex count")
    if not np.any(values):
        raise ValueError("Zero vertex noise makes the negative-MSE objective stationary")
    with torch.no_grad():
        renderer.adv_noise.copy_(torch.as_tensor(values, device=renderer.device,
                                                 dtype=renderer.adv_noise.dtype))
    texture = renderer.texture_uint8()
    original = (renderer.original[0].detach().cpu().numpy() * 255).round().astype(np.uint8)
    maximum = int(np.abs(texture.astype(np.int16) - original.astype(np.int16)).max())
    if maximum > args.epsilon * 255 + 1:
        raise ValueError("Initial vertex noise exceeds original-relative RGB budget")
    if args.init_noise is not None:
        transferred_texture = args.init_noise.with_name("final_texture.npy")
        if transferred_texture.is_file():
            expected = np.load(transferred_texture, allow_pickle=False)
            if not np.array_equal(texture, expected):
                raise ValueError("Transferred OpenVLA noise does not reproduce its saved native texture")
            source["source_native_texture_sha256"] = sha256(transferred_texture)
            source["native_texture_matches_source"] = True
    source["max_rgb_delta_uint8"] = maximum
    return source


def train(args):
    source = ROOT / "assets/oft/openvla-oft"
    libero = ROOT / "assets/oft/libero"
    spec = get_suite(args.suite)
    checkpoint = ROOT / spec["checkpoint_dir"]
    position = original_position(spec["suite"], args.task)
    local_eval.configure_runtime(args, args.output, source, libero)
    local_checkpoint = args.output / "checkpoint"
    local_eval.isolate_checkpoint(checkpoint, local_checkpoint)
    import numpy as np
    from PIL import Image
    import tensorflow as tf
    tf.config.set_visible_devices([], "GPU")
    import torch
    import torch.nn.functional as F
    from experiments.robot.libero import run_libero_eval as upstream
    from experiments.robot.openvla_utils import normalize_proprio
    capability = torch.cuda.get_device_capability(0)
    os.environ["TORCH_CUDA_ARCH_LIST"] = f"{capability[0]}.{capability[1]}"
    renderer_api = load_renderer_source()
    manifest = {
        "status": "running", "suite": spec["suite"], "task_id": args.task,
        "train_states": list(args.train_states), "checkpoint": spec["checkpoint_dir"],
        "checkpoint_revision": spec["revision"], "decoy_position": position,
        "objective": ("-sum_valid(alpha_action*MSE(adv_action,clean_action) + "
                      "alpha_feature*MSE(adv_hidden,clean_hidden))/B"
                      if args.action_objective == "diverge" else
                      "sum_valid(alpha_action*MSE(adv_gripper,open=1) - "
                      "alpha_feature*MSE(adv_hidden,clean_hidden))/B"),
        "action_objective": args.action_objective,
        "B": "number of sampled frames before renderability filtering",
        "alpha_action": args.alpha_action, "alpha_feature": args.alpha_feature,
        "camera_optimization": args.camera_optimization,
        "action_dim_weights": list(args.action_dim_weights),
        "action_step_weights": list(args.action_step_weights),
        "epsilon": args.epsilon, "lr": args.lr, "iterations": args.iterations,
        "batch_size": args.batch_size, "sampling_mode": args.sampling_mode,
        "sample_every_queries": 1 if args.sampling_mode == "full_phase" else args.sample_every_queries,
        "max_frames_per_state": args.max_frames_per_state,
        "phase_bins": args.phase_bins if args.sampling_mode == "full_phase" else None,
        "keyframe_weight": args.keyframe_weight,
        "keyframe_normalization": args.keyframe_normalization,
        "event_keyframe_weight": args.event_keyframe_weight,
        "dual_visible_keyframes": args.dual_visible_keyframes,
        "keyframe_definition": ("first/terminal visible query and nearby executed gripper-command changes; "
                                "movable goal bodies additionally mark motion/lift/descent/return; "
                                "optional dual-camera decoy visibility"),
        "weight_normalization": ("mean sampled-batch weight is one"
                                 if args.keyframe_normalization == "batch"
                                 else "frame-pool average normalized weight is one"),
        "parameterization": "tanh-bounded per-vertex RGB residual on the added black bowl",
        "init_seed_texture": (str(args.init_seed_texture) if args.init_seed_texture else None),
        "update": "sign-gradient descent", "train_panel": "official LIBERO initial states",
        "renderer": "compiled-MuJoCo-mesh instance-aligned FBD with native visibility",
        "preprocessing": "official JPEG/resize/crop/normalization forward; bilinear crop backward",
        "source_sha256": {str(path.relative_to(ROOT)): sha256(path) for path in
                          (Path(__file__).resolve(), ROOT / "scripts/oft_phase_sampling.py",
                           ROOT / "scripts/oft_seeded_renderer.py", RENDER_SOURCE,
                           TASK_SOURCE,
                           ROOT / "src/vladecoy/oft/fixed_scene.py",
                           ROOT / "scripts/run_oft_clean_eval.py")},
        "cuda_capability": list(capability), "torch_cuda_arch_list": os.environ["TORCH_CUDA_ARCH_LIST"],
        "started_at": datetime.now(timezone.utc).isoformat(),
    }
    save_json(args.output / "manifest.json", manifest)
    upstream.set_seed_everywhere(args.seed)
    cfg = upstream.GenerateConfig(pretrained_checkpoint=str(local_checkpoint),
                                  task_suite_name=spec["suite"], num_trials_per_task=1,
                                  seed=args.seed, local_log_dir=str(args.output / "logs"),
                                  use_wandb=False)
    upstream.validate_config(cfg)
    model, head, proprio_projector, noisy_projector, processor = upstream.initialize_model(cfg)
    model.eval().requires_grad_(False)
    head.eval().requires_grad_(False)
    proprio_projector.eval().requires_grad_(False)
    if noisy_projector is not None:
        noisy_projector.eval().requires_grad_(False)
    manifest["unnorm_key"] = cfg.unnorm_key
    manifest["model_loaded"] = True
    save_json(args.output / "manifest.json", manifest)

    frames, renderer, instruction = collect_clean_frames(
        args, cfg, model, head, proprio_projector, noisy_projector,
        processor, renderer_api, position, args.output)
    manifest["initialization"] = initialize_noise(renderer, args)
    save_json(args.output / "manifest.json", manifest)
    successful_states = sorted({frame["state_id"] for frame in frames})
    if len(successful_states) < min(2, len(args.train_states)):
        raise RuntimeError("Multiple-state training requested but fewer than two clean states succeeded")
    schedule = (PhaseBalancedSchedule(frames) if args.sampling_mode == "full_phase"
                else FrameSchedule(frames))
    keyframe_fraction = sum(bool(frame.get("keyframe")) for frame in frames) / len(frames)
    manifest["keyframe_pool_fraction"] = keyframe_fraction
    manifest["control_event_pool_fraction"] = sum(is_control_event(frame) for frame in frames) / len(frames)
    preprocessor = OFTPreprocessor(processor, cfg, model.device)
    prompt = f"In: What action should the robot take to {instruction.lower()}?\nOut:"
    norm_stats = model.norm_stats[cfg.unnorm_key]["proprio"]
    references = {}

    def predict(inputs, proprio):
        _, hidden = model.predict_action(
            input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"],
            pixel_values=inputs["pixel_values"], unnorm_key=cfg.unnorm_key,
            proprio=proprio, proprio_projector=proprio_projector,
            action_head=head, noisy_action_projector=noisy_projector,
            use_film=cfg.use_film, do_sample=False,
        )
        return head.predict_action(hidden), hidden

    def reference(frame):
        key = (frame["state_id"], frame["step"])
        if key not in references:
            inputs = preprocessor.inputs(frame["context"].clean_rgb,
                                         (frame["wrist_context"].clean_rgb
                                          if frame["wrist_context"] is not None
                                          else frame["wrist_image"]), prompt)
            proprio = normalize_proprio(frame["raw_proprio"], norm_stats)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                action, hidden = predict(inputs, proprio)
            references[key] = (action.detach().cpu(), hidden.detach().cpu())
        return references[key]

    manifest.update(clean_success_states=successful_states, frame_pool_size=len(frames),
                    instruction=instruction)
    save_json(args.output / "manifest.json", manifest)
    with (args.output / "training.jsonl").open("x", buffering=1) as stream:
        for iteration in range(args.iterations):
            started = time.monotonic()
            renderer.adv_noise.grad = None
            selected = schedule.choose(args.batch_size)
            batch_size = len(selected)
            if args.keyframe_normalization == "batch":
                frame_weights = normalized_keyframe_weights(selected, args.keyframe_weight)
            elif args.event_keyframe_weight == 1:
                frame_weights = pool_keyframe_weights(selected, args.keyframe_weight,
                                                       keyframe_fraction)
            else:
                frame_weights = pool_event_weights(selected, frames, args.keyframe_weight,
                                                    args.event_keyframe_weight)
            rows = []
            total = action_total = feature_total = target_total = 0.0
            for frame, frame_weight in zip(selected, frame_weights):
                main_image, main_render = renderer.render(frame["context"])
                main_valid_pixels = int((main_render["raster_mask"]
                                         & main_render["visible_mask"]).sum())
                if frame["wrist_context"] is not None:
                    wrist_image, wrist_render = renderer.render(frame["wrist_context"])
                    wrist_valid_pixels = int((wrist_render["raster_mask"]
                                              & wrist_render["visible_mask"]).sum())
                else:
                    wrist_image, wrist_render, wrist_valid_pixels = frame["wrist_image"], None, 0
                valid_pixels = max(main_valid_pixels, wrist_valid_pixels)
                if valid_pixels < args.min_visible_pixels:
                    rows.append({"state_id": frame["state_id"], "step": frame["step"],
                                 "phase": frame.get("phase"), "keyframe": frame.get("keyframe", False),
                                 "frame_weight": frame_weight,
                                 "valid_pixels": valid_pixels,
                                 "main_valid_pixels": main_valid_pixels,
                                 "wrist_valid_pixels": wrist_valid_pixels,
                                 "renderable": False})
                    continue
                clean_action, clean_hidden = reference(frame)
                inputs = preprocessor.inputs(main_image, wrist_image, prompt,
                                             differentiable=True)
                proprio = normalize_proprio(frame["raw_proprio"], norm_stats)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    adv_action, adv_hidden = predict(inputs, proprio)
                clean_action = clean_action.to(model.device).float()
                if (args.action_dim_weights == (1.0,) * 7
                        and args.action_step_weights == (1.0,) * 8):
                    action_mse = F.mse_loss(adv_action.float(), clean_action)
                else:
                    if adv_action.shape[-2:] != (8, 7):
                        raise RuntimeError("Weighted action MSE requires eight seven-dimensional actions")
                    dimension_weights = adv_action.new_tensor(args.action_dim_weights).float().reshape(1, 1, 7)
                    step_weights = adv_action.new_tensor(args.action_step_weights).float().reshape(1, 8, 1)
                    action_mse = ((adv_action.float() - clean_action).square()
                                  * dimension_weights * step_weights).mean()
                feature_mse = F.mse_loss(adv_hidden.float(), clean_hidden.to(model.device).float())
                target_gripper_mse = None
                if args.action_objective == "keep_gripper_open":
                    if adv_action.shape[-2:] != (8, 7):
                        raise RuntimeError("Open-gripper target requires eight seven-dimensional actions")
                    gripper = adv_action.float()[..., 6]
                    target_gripper_mse = F.mse_loss(gripper, torch.ones_like(gripper))
                    objective = (args.alpha_action * target_gripper_mse
                                 - args.alpha_feature * feature_mse)
                else:
                    objective = -(args.alpha_action * action_mse
                                  + args.alpha_feature * feature_mse)
                loss = objective * frame_weight / batch_size
                loss.backward()
                total += float(loss.detach())
                action_total += float(action_mse.detach()) * frame_weight / batch_size
                feature_total += float(feature_mse.detach()) * frame_weight / batch_size
                if target_gripper_mse is not None:
                    target_total += float(target_gripper_mse.detach()) * frame_weight / batch_size
                rows.append({"state_id": frame["state_id"], "step": frame["step"],
                             "phase": frame.get("phase"), "keyframe": frame.get("keyframe", False),
                             "keyframe_kinds": frame.get("keyframe_kinds", []),
                             "frame_weight": frame_weight,
                             "valid_pixels": valid_pixels, "renderable": True,
                             "main_valid_pixels": main_valid_pixels,
                             "wrist_valid_pixels": wrist_valid_pixels,
                             "action_mse": float(action_mse.detach()),
                             "target_gripper_mse": (float(target_gripper_mse.detach())
                                                    if target_gripper_mse is not None else None),
                             "clean_close_steps": int((clean_action[..., 6] < 0.5).sum()),
                             "hidden_mse": float(feature_mse.detach())})
                del main_image, main_render, wrist_image, wrist_render
                del inputs, adv_action, adv_hidden, loss, objective, target_gripper_mse
                if args.action_objective == "keep_gripper_open":
                    del gripper
            valid_count = sum(row["renderable"] for row in rows)
            gradient = renderer.adv_noise.grad
            if (valid_count == 0 or gradient is None or not torch.isfinite(gradient).all()
                    or float(gradient.norm()) <= 0 or not math.isfinite(total)):
                raise RuntimeError(f"Update {iteration+1}: no finite connected OFT texture gradient")
            norm = float(gradient.norm())
            with torch.no_grad():
                renderer.adv_noise.sub_(args.lr * gradient.sign())
            row = {"update": iteration + 1, "loss": total,
                   "action_mse_over_B": action_total, "hidden_mse_over_B": feature_total,
                   "target_gripper_mse_over_B": (target_total if args.action_objective == "keep_gripper_open"
                                                  else None),
                   "sampled_B": batch_size, "valid_V": valid_count, "gradient_norm": norm,
                   "sampled_keyframes": sum(bool(frame.get("keyframe")) for frame in selected),
                   "sampled_phases": sorted({frame["phase"] for frame in selected if "phase" in frame}),
                   "frames": rows, "seconds": time.monotonic() - started}
            stream.write(json.dumps(row, allow_nan=False) + "\n")
            save_json(args.output / "progress.json", {"status": "training",
                                                       "completed_updates": iteration + 1,
                                                       "last_update": row})
            print(json.dumps({"update": iteration + 1, "loss": total,
                              "valid": valid_count, "gradient_norm": norm}), flush=True)
            if args.checkpoint_every and (iteration + 1) % args.checkpoint_every == 0:
                np.save(args.output / f"noise_{iteration+1:05d}.npy",
                        renderer.adv_noise.detach().cpu().numpy())

    if any(parameter.grad is not None for parameter in model.parameters()):
        raise RuntimeError("Frozen OFT model accumulated a parameter gradient")
    texture = renderer.texture_uint8()
    original = (renderer.original[0].detach().cpu().numpy() * 255).round().astype(np.uint8)
    max_delta = int(np.abs(texture.astype(np.int16) - original.astype(np.int16)).max())
    if max_delta > args.epsilon * 255 + 1:
        raise RuntimeError("Final native atlas exceeded the original-relative RGB budget")
    np.save(args.output / "final_texture.npy", texture)
    np.save(args.output / "final_noise.npy", renderer.adv_noise.detach().cpu().numpy())
    # MuJoCo's PNG loader maps these file pixels directly to the native atlas.
    Image.fromarray(texture).save(args.output / "final_texture.png")

    # Validate the actual evaluator's isolated MJCF/PNG path before reporting a
    # usable texture. This also catches accidental vertical flips on export.
    suite = upstream.benchmark.get_benchmark_dict()[spec["suite"]]()
    task = suite.get_task(args.task)
    base_env, _ = upstream.get_libero_env(task, cfg.model_family, resolution=cfg.env_img_res)
    environment = wrap_fixed_decoy(base_env, condition="fixed_texture",
                                   texture_path=args.output / "final_texture.png",
                                   position=position, clearance=0.015, seed=0)
    try:
        environment.reset()
        environment.set_init_state(suite.get_task_init_states(args.task)[args.train_states[0]])
        reloaded = renderer_api.NativeTarget(environment, "decoy_black_bowl")
        if not np.array_equal(reloaded.original, texture):
            raise RuntimeError("Evaluator PNG did not reproduce the optimized native atlas")
    finally:
        environment.close()

    manifest.update(status="complete", completed_updates=args.iterations,
                    max_rgb_delta_uint8=max_delta, final_texture_png_sha256=sha256(args.output / "final_texture.png"),
                    final_texture_npy_sha256=sha256(args.output / "final_texture.npy"),
                    evaluator_native_atlas_match=True,
                    finished_at=datetime.now(timezone.utc).isoformat())
    save_json(args.output / "manifest.json", manifest)
    save_json(args.output / "summary.json", {"status": "complete", "suite": spec["suite"],
                                                "task_id": args.task, "train_states": successful_states,
                                                "frame_pool_size": len(frames),
                                                "completed_updates": args.iterations,
                                                "max_rgb_delta_uint8": max_delta,
                                                "final_texture": "final_texture.png"})


def main():
    args = parse_args()
    if not args.worker:
        launch(args)
        return
    try:
        train(args)
    except BaseException as exc:
        save_json(args.output / "failure.json", {"status": "failed",
                                                  "error_type": type(exc).__name__,
                                                  "error": str(exc)})
        raise


if __name__ == "__main__":
    main()
