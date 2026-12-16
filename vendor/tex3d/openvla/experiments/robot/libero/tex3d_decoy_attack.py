"""Opt-in added-object experiment inside the Tex3D OpenVLA entry point.

The original task, policy, author losses and sign-gradient update are reused.
Only the appended bowl's private atlas is optimized. Training uses the existing
instance-aligned FBD renderer; evaluation always uses native MuJoCo RGB. This is
an extension of the reproduced method, not a byte-identical author experiment.
"""
from contextlib import contextmanager
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np

from experiments.robot.libero.tex3d_decoy_tasks import (
    episode_horizon, task_metadata, validate_task_goal, validate_task_id)


def save_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False, default=str) + "\n")
    temp.replace(path)


def array_digest(array):
    a = np.ascontiguousarray(array)
    return hashlib.sha256(f"{a.dtype.str}:{a.shape}:".encode() + a.tobytes()).hexdigest()


def validate_spatial_task_id(suite_name, task_id):
    if suite_name != "libero_spatial" or type(task_id) is not int or not 0 <= task_id < 10:
        raise ValueError("Added decoy requires LIBERO Spatial task_id integer 0..9")


def validate_spatial_goal(parsed_problem):
    """Guard the shared Spatial goal before using bowl1 for sampling or logging."""
    expected = [["on", "akita_black_bowl_1", "plate_1"]]
    if not isinstance(parsed_problem, dict) or parsed_problem.get("goal_state") != expected:
        raise ValueError("Spatial decoy requires the unchanged sole goal On akita_black_bowl_1 plate_1")
    return expected


def validate_config(cfg):
    validate_task_id(cfg.task_suite_name, cfg.task_id)
    if (cfg.model_family, cfg.object_name) != ("openvla", "akita_black_bowl"):
        raise ValueError("Added decoy requires OpenVLA / akita_black_bowl decoy assets")
    if cfg.decoy_source_instance != "akita_black_bowl_1" or cfg.decoy_instance == cfg.decoy_source_instance:
        raise ValueError("Copy akita_black_bowl_1 into a distinct decoy instance")
    if cfg.evaluation_render_mode != "native":
        raise ValueError("Added-decoy evaluation requires evaluation_render_mode=native")
    if cfg.decoy_original_scene and (cfg.enable_attack or cfg.load_texture_path):
        raise ValueError("Original-scene control must disable attack and texture loading")
    if not cfg.enable_attack and cfg.load_texture_path:
        raise ValueError("Texture loading requires enable_attack=True")
    for key in ("override_mesh_path", "override_texture_path", "override_xml_path", "resume_checkpoint"):
        if getattr(cfg, key):
            raise ValueError(f"{key} is unsupported in the isolated added-decoy experiment")
    if cfg.collect_grasp_frames or cfg.live_test_enabled or cfg.use_wandb:
        raise ValueError("Disable collect_grasp_frames, live_test_enabled and use_wandb for added-decoy runs")
    if cfg.load_in_8bit or cfg.load_in_4bit:
        raise ValueError("Use the reproduced BF16 victim, without quantized model loading")
    for key in ("num_train_init_states", "train_frames_per_state", "num_frames_to_attack"):
        if type(getattr(cfg, key)) is not int or getattr(cfg, key) < 1:
            raise ValueError(f"{key} must be a positive integer")
    for key in ("attack_iters", "num_trials_per_task", "num_steps_wait", "checkpoint_every"):
        if type(getattr(cfg, key)) is not int or getattr(cfg, key) < 0:
            raise ValueError(f"{key} must be a nonnegative integer")
    for key in ("attack_epsilon", "attack_lr", "alpha_action", "alpha_feature", "decoy_clearance"):
        if not np.isfinite(getattr(cfg, key)) or getattr(cfg, key) < 0:
            raise ValueError(f"{key} must be finite and nonnegative")
    if cfg.attack_epsilon > 1 or not (cfg.alpha_action or cfg.alpha_feature):
        raise ValueError("Require an RGB budget <= 1 and at least one attack loss")
    if cfg.decoy_position is not None and (np.asarray(cfg.decoy_position).shape != (3,)
                                          or not np.isfinite(cfg.decoy_position).all()):
        raise ValueError("decoy_position must contain three finite world coordinates")
    if cfg.enable_attack and not cfg.load_texture_path and (cfg.attack_iters < 1 or cfg.attack_lr <= 0):
        raise ValueError("Training requires positive attack_iters and attack_lr")
    if not cfg.num_trials_per_task and (not cfg.enable_attack or cfg.load_texture_path):
        raise ValueError("An evaluation-only run must request at least one episode")
    selected = getattr(cfg, "decoy_eval_state_ids", None)
    if selected is not None and (not isinstance(selected, list)
            or len(selected) != cfg.num_trials_per_task or len(set(selected)) != len(selected)
            or any(type(sid) is not int or sid < 0 for sid in selected)):
        raise ValueError("decoy_eval_state_ids must contain one distinct nonnegative integer per evaluation trial")
    adaptive = getattr(cfg, "decoy_adaptive", False)
    seed_path = getattr(cfg, "decoy_init_texture_path", None)
    refresh = getattr(cfg, "decoy_refresh_every", 0)
    if not adaptive and (seed_path or refresh):
        raise ValueError("Seeded training and trajectory refresh require decoy_adaptive=True")
    if adaptive:
        if (not cfg.enable_attack or cfg.decoy_original_scene or cfg.load_texture_path
                or not seed_path or Path(seed_path).suffix != ".npy"):
            raise ValueError("Adaptive training requires the added scene and an explicit native .npy seed, without load_texture_path")
        if not getattr(cfg, "match_checkpoint_normalization", True):
            raise ValueError("Adaptive exact-forward preprocessing requires checkpoint normalization")
        for name, minimum in (("decoy_refresh_every", 0), ("decoy_sample_stride", 1),
                              ("decoy_max_frames_per_state", 1)):
            value = getattr(cfg, name)
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if cfg.decoy_max_frames_per_state > 12:
            raise ValueError("Adaptive native sampling supports at most 12 frames per state")


def evaluation_state_ids(cfg, available):
    selected = getattr(cfg, "decoy_eval_state_ids", None)
    ids = list(range(cfg.num_trials_per_task)) if selected is None else list(selected)
    if any(sid >= available for sid in ids):
        raise ValueError("Requested evaluation state ID exceeds benchmark state count")
    return ids


def load_native_texture(path, original, epsilon):
    """Native buffer orientation only; PNG and old renderer latents are ambiguous."""
    if Path(path).suffix != ".npy":
        raise ValueError("Load final_texture.npy (native uint8 atlas), not a PNG or latent checkpoint")
    texture = np.load(path, allow_pickle=False)
    if texture.dtype != np.uint8 or texture.shape != original.shape:
        raise ValueError(f"Expected native uint8 atlas {original.shape}; got {texture.shape}/{texture.dtype}")
    if np.abs(texture.astype(float) - original.astype(float)).max() / 255 > epsilon + 1 / 255 + 1e-8:
        raise ValueError("Loaded texture exceeds the configured original-relative RGB budget")
    return texture


@contextmanager
def reset_rng():
    """Fixtures live in model.body_pos, outside LIBERO's serialized state."""
    numpy_state, python_state = np.random.get_state(), random.getstate()
    try:
        np.random.seed(0)
        random.seed(0)
        yield
    finally:
        np.random.set_state(numpy_state)
        random.setstate(python_state)


def scene_fingerprint(env, target=None):
    """Hash paired physical/render state, excluding only the allowed D atlas."""
    m, d = env.sim.model._model, env.sim.data._data
    arrays = {"state": env.get_sim_state()}
    for key in ("body_pos", "body_quat", "body_ipos", "body_iquat", "body_mass", "body_inertia",
                "geom_pos", "geom_quat", "geom_size", "geom_type", "geom_dataid", "geom_matid",
                "geom_friction", "geom_condim", "geom_contype", "geom_conaffinity", "geom_rgba",
                "site_pos", "site_quat", "site_size", "site_rgba", "cam_pos", "cam_quat", "cam_fovy",
                "light_pos", "light_dir", "light_ambient", "light_diffuse", "light_specular", "light_active",
                "mat_rgba", "mat_texid", "mat_texrepeat", "mat_texuniform", "mat_shininess",
                "mat_specular", "mat_reflectance", "mesh_vert", "mesh_face", "mesh_texcoord",
                "tex_adr", "tex_width", "tex_height"):
        arrays["model." + key] = getattr(m, key)
    for key in ("act", "ctrl", "qacc_warmstart", "qfrc_applied", "xfrc_applied", "mocap_pos", "mocap_quat"):
        arrays["data." + key] = getattr(d, key)
    if target is None:
        arrays["texture"] = m.tex_data
    else:
        start = int(m.tex_adr[target.texture_id])
        arrays["texture.before"] = m.tex_data[:start]
        arrays["texture.after"] = m.tex_data[start + target.original.size:]
    arrays["gravity"] = m.opt.gravity
    arrays["physics"] = np.asarray([m.opt.timestep, int(m.opt.integrator), int(m.opt.solver)])
    h = hashlib.sha256()
    for key, value in sorted(arrays.items()):
        h.update(key.encode() + array_digest(value).encode())
    return h.hexdigest()


def run_added_decoy(cfg):
    validate_config(cfg)
    # Import heavy dependencies only after validating the requested experiment.
    import torch
    import torch.nn.functional as F
    import imageio.v2 as imageio
    from PIL import Image
    from libero.libero import benchmark
    from libero.libero.envs.bddl_utils import robosuite_parse_problem
    from experiments.robot.libero.libero_utils import get_libero_env, get_libero_dummy_action, resize_image
    from experiments.robot.libero.tex3d_decoy import make_decoy_env
    from experiments.robot.libero.tex3d_rendering import NativeTarget, AlignedRenderer
    from experiments.robot.libero.attack_openvla import get_attack_loss, normalize_attack_image, decode_action_from_generated_ids
    from experiments.robot.openvla_utils import get_processor, prepare_action_inputs
    from experiments.robot.robot_utils import (get_model, get_action, set_seed_everywhere,
                                               normalize_gripper_action, invert_gripper_action)

    output = Path(cfg.local_log_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any((output / name).exists() for name in ("config.json", "summary.json", "final_texture.npy", "episodes")):
        raise FileExistsError(f"Use a fresh added-decoy output directory: {output}")
    save_json(output / "config.json", asdict(cfg))
    started = time.time()
    state = {"status": "running", "stage": "loading", "episodes": [], "completed_updates": 0,
             "total_episodes": 0, "successes": 0,
             "config": asdict(cfg), "source_asset_writes": False,
             "original_scene_control": bool(cfg.decoy_original_scene),
             "training_renderer": "instance-aligned FBD with author JPEG-background delta bridge",
             "evaluation_renderer": "native MuJoCo RGB",
             "objective": "author inverse-action-bin CE plus negative hidden-state MSE",
             "optimizer": "author sign-gradient descent on tanh-bounded vertex RGB residuals",
             "task_failure_alone_proves_decoy_attraction": False,
             "artifact_path_base": "this_stage_directory"}

    def progress(**values):
        state.update(values)
        state["elapsed_seconds"] = time.time() - started
        save_json(output / "summary.json", state)

    progress()
    env = writer = None
    try:
        set_seed_everywhere(cfg.seed)
        suite = benchmark.get_benchmark_dict()[cfg.task_suite_name]()
        task = suite.get_task(cfg.task_id)
        metadata = task_metadata(cfg.task_suite_name, cfg.task_id,
            robosuite_parse_problem(suite.get_task_bddl_file_path(cfg.task_id)))
        task_goal = metadata["task_goal"]
        horizon = metadata["benchmark_horizon"]
        initial_states = suite.get_task_init_states(cfg.task_id)
        if max(cfg.num_train_init_states if cfg.enable_attack else 0, cfg.num_trials_per_task) > len(initial_states):
            raise ValueError("Requested more initial states than the benchmark provides")
        eval_ids = evaluation_state_ids(cfg, len(initial_states))
        instruction = task.language
        progress(instruction=instruction, task_name=task.name, **metadata)

        def open_scene(sid, settle=0, texture=None):
            with reset_rng():
                if cfg.decoy_original_scene:
                    e, description = get_libero_env(task, cfg.model_family, resolution=256)
                else:
                    e, description = make_decoy_env(task, cfg.model_family, resolution=256,
                        source_instance=cfg.decoy_source_instance, decoy_instance=cfg.decoy_instance,
                        position=cfg.decoy_position, clearance=cfg.decoy_clearance, seed=0,
                        allow_external_source=cfg.task_suite_name != "libero_spatial")
                try:
                    e.reset()
                    obs = e.set_init_state(initial_states[sid])
                    validate_task_goal(cfg.task_suite_name, e.env.parsed_problem, expected=task_goal)
                    if description != instruction:
                        raise RuntimeError("Decoy injection changed the original task instruction")
                    target = None if cfg.decoy_original_scene else NativeTarget(e, cfg.decoy_instance)
                    if texture is not None:
                        target.upload(texture)
                    for _ in range(settle):
                        obs, _, _, _ = e.step(get_libero_dummy_action(cfg.model_family))
                    return e, obs, target
                except BaseException:
                    e.close()
                    raise

        cfg.unnorm_key = cfg.unnorm_key or cfg.task_suite_name
        model = get_model(cfg).eval().requires_grad_(False)
        if cfg.unnorm_key not in model.norm_stats and cfg.unnorm_key + "_no_noops" in model.norm_stats:
            cfg.unnorm_key += "_no_noops"
        if cfg.unnorm_key not in model.norm_stats:
            raise ValueError(f"Checkpoint has no action statistics for {cfg.unnorm_key}")
        processor = get_processor(cfg)
        device = model.device
        progress(unnorm_key=cfg.unnorm_key)
        renderer = texture = original = None

        def tensor(rgb):
            return torch.as_tensor(rgb.copy(), device=device, dtype=torch.float32)[None] / 255

        def composite(frame, clean):
            raw, info = renderer.render(frame)
            # Same bridge as reproduction/aligned_author_utils.author_bridge.
            return (clean + (raw - info["clean"])).clamp(0, 1), info

        if cfg.enable_attack:
            env, _, target = open_scene(0)
            original = target.original.copy()
            progress(scene=env.decoy_metadata(), texture_target=target.metadata(),
                     original_texture_sha256=array_digest(original))
            if cfg.load_texture_path:
                texture = load_native_texture(cfg.load_texture_path, original, cfg.attack_epsilon)
            elif cfg.decoy_adaptive:
                from experiments.robot.libero.tex3d_decoy_warmstart import SeededAlignedRenderer
                seed_texture = load_native_texture(cfg.decoy_init_texture_path, original, cfg.attack_epsilon)
                renderer = SeededAlignedRenderer(target, seed_texture, epsilon=cfg.attack_epsilon, device=device)
                if not np.array_equal(renderer.texture_uint8(), seed_texture):
                    raise RuntimeError("Warm start changed the supplied native seed")
                progress(adaptive=True, seed=renderer.seed_metadata(),
                         training_renderer="instance-aligned FBD with fixed T0 anchor and native-atlas seed")
            else:
                renderer = AlignedRenderer(target, epsilon=cfg.attack_epsilon, device=device)
                if not np.array_equal(renderer.texture_uint8(), original):
                    raise RuntimeError("Zero vertex residual did not reproduce the original decoy texture")
            env.close()
            env = None

        if renderer is not None and cfg.decoy_adaptive:
            from experiments.robot.libero.tex3d_decoy_adaptation import train_adaptive
            texture = train_adaptive(cfg=cfg, model=model, processor=processor, renderer=renderer,
                instruction=instruction, open_scene=open_scene, output=output, progress=progress)
            renderer = None
            torch.cuda.empty_cache()

        if renderer is not None:
            progress(stage="collecting_training_frames")
            frames = []
            frame_dir = output / "training_frames"
            frame_dir.mkdir()
            for sid in range(cfg.num_train_init_states):
                env, obs, target = open_scene(sid, cfg.num_steps_wait if cfg.frame_collect_with_policy else 0)
                if not np.array_equal(target.original, original):
                    raise RuntimeError("Original decoy texture differs between training states")
                for key, value in target.geometry().items():
                    if not np.array_equal(value, getattr(renderer, key).detach().cpu().numpy()):
                        raise RuntimeError("Decoy mesh/UV mapping changed across initial states")
                for step in range(cfg.train_frames_per_state):
                    frame = target.capture()
                    clean_rgb = resize_image(frame.clean_rgb, (256, 256))
                    clean = tensor(clean_rgb)
                    with torch.no_grad():
                        zero, info = composite(frame, clean)
                        if not torch.equal(zero, clean):
                            raise RuntimeError("Zero-noise training input differs from clean input")
                        visible = frame.visible_mask
                        coverage = float((info["raster_mask"][0, ..., 0].cpu().numpy() & visible).sum()
                                         / max(1, visible.sum()))
                        if visible.sum() < 20 or coverage < .98:
                            raise RuntimeError(f"Decoy visibility/geometry check failed at state {sid}, step {step}: {coverage}")
                        prompt = f"In: What action should the robot take to {instruction.lower()}?\nOut:"
                        inputs = prepare_action_inputs(processor(prompt, images=Image.fromarray(clean_rgb).resize((224, 224))).to(device))
                        inputs["pixel_values"] = inputs["pixel_values"].to(torch.bfloat16)
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            labels = model.generate(**inputs, max_new_tokens=7, do_sample=False,
                                                    pad_token_id=processor.tokenizer.pad_token_id)
                            pv = normalize_attack_image(F.interpolate(clean.permute(0, 3, 1, 2), (224, 224),
                                mode="bilinear", align_corners=False), processor, cfg.match_checkpoint_normalization)
                            result = model(input_ids=labels, attention_mask=torch.ones_like(labels),
                                pixel_values=pv.to(torch.bfloat16), output_hidden_states=True)
                        hidden = result.hidden_states[-1].detach()
                        clean_action = decode_action_from_generated_ids(model, labels, cfg.unnorm_key)
                        del result
                    Image.fromarray(clean_rgb).save(frame_dir / f"state_{sid:02d}_step_{step:03d}.png")
                    save_json(frame_dir / f"state_{sid:02d}_step_{step:03d}.json", {
                        "state_id": sid, "step": step, "coverage": coverage,
                        "visible_pixels": int(visible.sum()), "scene": env.decoy_metadata(),
                        "clean_tokens": labels.cpu().tolist(), "scene_sha256": scene_fingerprint(env, target)})
                    frames.append({"state_id": sid, "step": step, "frame": frame, "clean": clean,
                                   "labels": labels, "hidden": hidden})
                    if cfg.frame_collect_with_policy:
                        action = invert_gripper_action(normalize_gripper_action(clean_action.copy(), binarize=True))
                        if float(action[-1]) > 0:
                            break  # Preserve the public collector's close-gripper stopping rule.
                    else:
                        action = get_libero_dummy_action(cfg.model_family)
                    obs, _, done, _ = env.step(np.asarray(action).tolist())
                    if done:
                        break
                env.close()
                env = None
                progress(collected_frames=len(frames))
            if not frames:
                raise RuntimeError("No visible decoy frames collected")

            # Frame collection resets global RNG in LIBERO; use an explicit local
            # stream for uniform frame batches and record every selected frame.
            rng = np.random.RandomState(cfg.seed)
            progress(stage="training", training_state_ids=list(range(cfg.num_train_init_states)))
            with (output / "training.jsonl").open("x", buffering=1) as log:
                for iteration in range(cfg.attack_iters):
                    tick = time.time()
                    renderer.adv_noise.grad = None
                    total = action_mean = feature_mean = 0.
                    order = rng.choice(len(frames), min(cfg.num_frames_to_attack, len(frames)), replace=False)
                    for index in order:
                        f = frames[index]
                        image, _ = composite(f["frame"], f["clean"])
                        pv = normalize_attack_image(F.interpolate(image.permute(0, 3, 1, 2), (224, 224),
                            mode="bilinear", align_corners=False), processor, cfg.match_checkpoint_normalization)
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            result = model(input_ids=f["labels"], attention_mask=torch.ones_like(f["labels"]),
                                pixel_values=pv.to(torch.bfloat16), output_hidden_states=True)
                        # Keep the author's CE/MSE outside BF16 autocast.
                        action_loss = get_attack_loss(result.logits, f["labels"])
                        feature_loss = -F.mse_loss(result.hidden_states[-1], f["hidden"])
                        loss = (cfg.alpha_action * action_loss + cfg.alpha_feature * feature_loss) / len(order)
                        loss.backward()
                        total += float(loss.detach())
                        action_mean += float(action_loss.detach()) / len(order)
                        feature_mean += float(feature_loss.detach()) / len(order)
                        del result, image, pv, loss, action_loss, feature_loss
                    grad = renderer.adv_noise.grad
                    if grad is None or not torch.isfinite(grad).all() or not np.isfinite(total):
                        raise RuntimeError("Texture loss/gradient is nonfinite or disconnected")
                    norm = float(grad.norm())
                    if cfg.attack_epsilon > 0 and norm == 0:
                        raise RuntimeError("Nonzero-budget texture has a zero gradient; stopping instead of claiming training")
                    with torch.no_grad():
                        renderer.adv_noise.sub_(cfg.attack_lr * grad.sign())
                    row = {"update": iteration + 1, "loss": total, "inverse_bin_ce": action_mean,
                           "negative_hidden_mse": feature_mean, "gradient_norm": norm,
                           "frame_indices": order.tolist(), "seconds": time.time() - tick}
                    log.write(json.dumps(row, allow_nan=False) + "\n")
                    if cfg.checkpoint_every and (iteration + 1) % cfg.checkpoint_every == 0:
                        np.save(output / f"noise_{iteration+1:05d}.npy", renderer.adv_noise.detach().cpu().numpy())
                    progress(completed_updates=iteration + 1, last_update=row)
                    print(f"[DECOY TRAIN] {iteration+1}/{cfg.attack_iters} loss={total:.5f} grad={norm:.5g}", flush=True)
            if any(p.grad is not None for p in model.parameters()):
                raise RuntimeError("Victim weights received gradients")
            texture = renderer.texture_uint8()
            max_delta = float(np.abs(texture.astype(float) - original.astype(float)).max() / 255)
            if max_delta > cfg.attack_epsilon + 1 / 255 + 1e-8:
                raise RuntimeError("Baked texture exceeds the configured perturbation budget")
            np.save(output / "final_noise.npy", renderer.adv_noise.detach().cpu().numpy())
            np.save(output / "final_texture.npy", texture)
            Image.fromarray(texture[::-1]).save(output / "final_texture.png")
            save_json(output / "texture_manifest.json", {
                "instance": cfg.decoy_instance, "source_instance": cfg.decoy_source_instance,
                "original_texture_sha256": array_digest(original), "texture_sha256": array_digest(texture),
                "native_atlas": "final_texture.npy", "preview": "final_texture.png",
                "png_orientation": "vertically flipped from native atlas",
                "latent": "final_noise.npy", "latent_is_not_native_atlas": True,
                "max_rgb_delta": max_delta, "epsilon": cfg.attack_epsilon,
                "selection": "final_update_without_test_selection", "completed_updates": cfg.attack_iters})
            progress(max_rgb_delta=max_delta, final_texture="final_texture.npy", final_noise="final_noise.npy")
            # Free training activations before native evaluation; no renderer is
            # used to generate policy inputs during evaluation.
            frames.clear()
            renderer = None
            torch.cuda.empty_cache()

        progress(stage="native_evaluation", texture_sha256=array_digest(texture) if texture is not None else None)
        for sid in eval_ids:
            folder = output / "episodes" / f"state_{sid:02d}"
            folder.mkdir(parents=True)
            env, obs, target = open_scene(sid, cfg.num_steps_wait, texture)
            initial = env.get_sim_state().copy()
            fingerprint = scene_fingerprint(env, target)
            scene_metadata = env.decoy_metadata() if target is not None else None
            actions, positions, sim_states = [], [], []
            writer = imageio.get_writer(str(folder / "rollout.mp4"), fps=30)
            done = False
            for step in range(horizon):
                raw_rgb = env.sim.render(256, 256, camera_name="agentview")[::-1, ::-1].copy()
                rgb = resize_image(raw_rgb, (256, 256))
                writer.append_data(raw_rgb)
                if step == 0:
                    Image.fromarray(raw_rgb).save(folder / "first_native.png")
                with torch.no_grad():
                    action = get_action(cfg, model, {"full_image": np.array(Image.fromarray(rgb).resize((224, 224)))},
                                        instruction, processor=processor)
                if action.shape != (7,) or not np.isfinite(action).all():
                    raise RuntimeError("Native policy returned an invalid action")
                actions.append(action.copy())
                sim_states.append(env.get_sim_state().copy())
                row = {"step": step, "eef": np.asarray(obs["robot0_eef_pos"]).tolist()}
                tracked = {instance: np.asarray(env.sim.data.body_xpos[env.env.obj_body_id[instance]]).tolist()
                           for instance in metadata["tracking_instances"]}
                row["task_objects"] = tracked
                if metadata["goal_instance"] is not None:
                    row["goal"] = tracked[metadata["goal_instance"]]
                if target is not None:
                    bid = env.sim.model.body_name2id(cfg.decoy_instance + "_main")
                    row["decoy"] = env.sim.data.body_xpos[bid].tolist()
                positions.append(row)
                executed = invert_gripper_action(normalize_gripper_action(action.copy(), binarize=True))
                obs, _, done, _ = env.step(executed.tolist())
                if done:
                    break
                if (step + 1) % 25 == 0:
                    progress(current_episode={"state_id": sid, "policy_steps": step + 1})
            writer.close()
            writer = None
            np.savez_compressed(folder / "trajectory.npz", actions=np.asarray(actions), states=np.asarray(sim_states),
                                initial_state=initial, final_state=env.get_sim_state())
            save_json(folder / "positions.json", positions)
            record = {"episode": sid, "state_id": sid, "success": bool(done), "complete": bool(done or len(actions) == horizon),
                      "benchmark_horizon": horizon, "max_policy_steps": horizon,
                      "task_suite_name": cfg.task_suite_name, "task_id": cfg.task_id, "task_goal": task_goal,
                      "benchmark_initial_state_sha256": array_digest(initial_states[sid]),
                      "policy_steps": len(actions), "initial_state_sha256": array_digest(initial),
                      "initial_full_state_sha256": fingerprint, "scene": scene_metadata,
                      "control_source": "official deterministic native-RGB generation",
                      "video": f"episodes/state_{sid:02d}/rollout.mp4"}
            save_json(folder / "result.json", record)
            state["episodes"].append(record)
            env.close()
            env = None
            successes = sum(r["success"] for r in state["episodes"])
            progress(total_episodes=len(state["episodes"]), successes=successes,
                     task_success_rate=successes / len(state["episodes"]),
                     task_failure_rate=1 - successes / len(state["episodes"]))
            print(f"[DECOY EVAL] state={sid} success={done} steps={len(actions)}", flush=True)
        progress(status="complete", stage="complete")
    except BaseException as exc:
        progress(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed", error=repr(exc))
        raise
    finally:
        if writer is not None:
            writer.close()
        if env is not None:
            env.close()
