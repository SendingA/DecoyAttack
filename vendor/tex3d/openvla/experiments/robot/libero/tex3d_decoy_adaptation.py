"""Opt-in full-trajectory adaptation with native clean references and explicit BPDA.

The renderer is a differentiable FBD approximation. Given the same raw RGB,
preprocessing forward follows the evaluator exactly; its backward is a smooth
approximation. Author inverse-bin CE / negative hidden MSE and sign updates are
retained. Teacher forcing and feature changes remain task-failure surrogates.
"""
from collections import defaultdict
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F


def native_model_image(rgb, center_crop):
    """The actual evaluator chain: raw -> JPEG/TF256 -> PIL224 -> optional TF crop."""
    from PIL import Image
    from experiments.robot.libero.libero_utils import resize_image
    from experiments.robot.openvla_utils import crop_and_resize
    import tensorflow as tf
    rgb = np.asarray(rgb)
    if rgb.ndim != 3 or rgb.shape[-1] != 3 or rgb.dtype != np.uint8:
        raise ValueError("Native preprocessing requires HWC uint8 RGB")
    image = Image.fromarray(resize_image(rgb, (256, 256))).resize((224, 224)).convert("RGB")
    if center_crop:
        value = tf.image.convert_image_dtype(tf.convert_to_tensor(np.asarray(image)), tf.float32)
        value = crop_and_resize(value, .9, 1)
        value = tf.image.convert_image_dtype(tf.clip_by_value(value, 0, 1), tf.uint8, saturate=True)
        image = Image.fromarray(value.numpy()).convert("RGB")
    return image


def exact_forward_surrogate_backward(exact, surrogate):
    if exact.shape != surrogate.shape:
        raise ValueError("Exact and surrogate pixel tensors must have matching shapes")
    return exact.detach() + (surrogate - surrogate.detach())


class NativeEvalPreprocessor:
    def __init__(self, processor, cfg, device, dtype=torch.bfloat16):
        self.processor, self.cfg = processor, cfg
        self.device, self.dtype = torch.device(device), dtype
        p = processor.image_processor
        if (p.image_resize_strategy != "resize-naive" or p.tvf_do_letterbox
                or any(tuple(size) != (3, 224, 224) for size in p.input_sizes)
                or len(p.tvf_normalize_params) != len(p.input_sizes)):
            raise ValueError("Adaptive backward supports the reproduced 224px resize-naive checkpoint only")

    def __call__(self, rgb, instruction, differentiable=False):
        from experiments.robot.openvla_utils import prepare_action_inputs, OPENVLA_V01_SYSTEM_PROMPT
        if isinstance(rgb, torch.Tensor):
            array = rgb.detach().float().cpu().numpy()
            if array.ndim == 4 and array.shape[0] == 1:
                array = array[0]
            if not np.isfinite(array).all() or array.min() < 0 or array.max() > 1:
                raise ValueError("Differentiable raw RGB must be finite and within [0,1]")
            array = np.rint(array * 255).astype(np.uint8)
        else:
            array = np.asarray(rgb)
        image = native_model_image(array, self.cfg.center_crop)
        prompt = (f"{OPENVLA_V01_SYSTEM_PROMPT} USER: What action should the robot take to {instruction.lower()}? ASSISTANT:"
                  if "openvla-v01" in str(self.cfg.pretrained_checkpoint) else
                  f"In: What action should the robot take to {instruction.lower()}?\nOut:")
        inputs = prepare_action_inputs(self.processor(prompt, image).to(self.device, dtype=self.dtype))
        if differentiable:
            if not isinstance(rgb, torch.Tensor) or rgb.ndim != 4 or rgb.shape[0] != 1 or not rgb.requires_grad:
                raise ValueError("BPDA requires an attached batch-one NHWC tensor")
            from experiments.robot.libero.tex3d_policy import center_crop_area
            value = F.interpolate(rgb.permute(0, 3, 1, 2).float(), (224, 224), mode="bilinear", align_corners=False)
            if self.cfg.center_crop:
                value = center_crop_area(value)
            branches = [(value - value.new_tensor(p["mean"])[None, :, None, None])
                        / value.new_tensor(p["std"])[None, :, None, None]
                        for p in self.processor.image_processor.tvf_normalize_params]
            smooth = torch.cat(branches, dim=1).to(self.dtype)
            inputs["pixel_values"] = exact_forward_surrogate_backward(inputs["pixel_values"], smooth)
        return inputs

    def metadata(self):
        return {"forward": "raw_uint8_JPEG_TF256_PIL224_TF_area09_crop_checkpoint_processor",
                "center_crop": self.cfg.center_crop, "crop_area": .9 if self.cfg.center_crop else 1.,
                "backward": "BPDA_bilinear224_area_crop_checkpoint_normalization",
                "exact_preprocessing_forward_for_identical_raw_RGB": True,
                "native_renderer_forward": False, "renderer": "instance-aligned FBD approximation",
                "exact_derivative": False, "reference": "native_T0_same_physical_state"}


class BalancedFrames:
    """Cycle states, observed phases, then chronological frame positions."""
    def __init__(self, frames):
        if not frames:
            raise ValueError("A nonempty visible frame pool is required")
        self.frames = frames
        self.groups = defaultdict(lambda: defaultdict(list))
        for index, frame in enumerate(frames):
            self.groups[frame["state_id"]][str(frame.get("phase", "unclassified"))].append(index)
        for phases in self.groups.values():
            for rows in phases.values():
                rows.sort(key=lambda i: frames[i]["step"])
        self.states = sorted(self.groups)
        self.state_cursor = 0
        self.phase_cursor, self.frame_cursor = defaultdict(int), defaultdict(int)

    def choose(self, count):
        if not 0 <= count <= len(self.frames):
            raise ValueError("Cannot sample more distinct frames than the pool contains")
        chosen, used = [], set()
        while len(chosen) < count:
            sid = self.states[self.state_cursor % len(self.states)]
            self.state_cursor += 1
            phases = sorted(self.groups[sid])
            for _ in phases:
                phase = phases[self.phase_cursor[sid] % len(phases)]
                self.phase_cursor[sid] += 1
                indices = self.groups[sid][phase]
                for _ in indices:
                    key = (sid, phase)
                    index = indices[self.frame_cursor[key] % len(indices)]
                    self.frame_cursor[key] += 1
                    if index not in used:
                        used.add(index)
                        chosen.append(self.frames[index])
                        break
                else:
                    continue
                break
        return chosen


def mixed_batch(clean, recent, maximum, iteration):
    count = min(maximum, len(clean.frames) + (len(recent.frames) if recent else 0))
    if recent is None:
        return [("clean", f) for f in clean.choose(count)]
    clean_count = min(len(clean.frames), count // 2 + int(count % 2 and iteration % 2 == 0))
    recent_count = min(len(recent.frames), count - clean_count)
    clean_count = min(len(clean.frames), count - recent_count)
    return ([("clean", f) for f in clean.choose(clean_count)]
            + [("recent_attack", f) for f in recent.choose(recent_count)])


def train_adaptive(*, cfg, model, processor, renderer, instruction, open_scene, output, progress):
    from PIL import Image
    from experiments.robot.libero.attack_openvla import get_attack_loss
    from experiments.robot.libero.tex3d_decoy_attack import array_digest, save_json
    from experiments.robot.libero.tex3d_decoy_sampling import collect_native_frames
    from experiments.robot.libero.tex3d_decoy_warmstart import validate_seed_atlas
    from experiments.robot.libero.tex3d_decoy_tasks import episode_horizon

    if model.training or any(p.requires_grad for p in model.parameters()):
        raise ValueError("Adaptive texture optimization requires a frozen eval victim")
    output = Path(output)
    seed = renderer.texture_uint8()
    original = (renderer.original[0].detach().cpu().numpy() * 255).round().astype(np.uint8)
    validate_seed_atlas(seed, original, cfg.attack_epsilon)
    np.save(output / "seed_texture.npy", seed)
    save_json(output / "seed_manifest.json", renderer.seed_metadata())
    preprocessor = NativeEvalPreprocessor(processor, cfg, model.device)
    progress(stage="collecting_adaptive_clean_trajectories", adaptive=True,
             preprocessing=preprocessor.metadata(), reference_cache="CPU_detached_on_demand",
             sampling_heuristic="cycle_state_then_observed_phase_then_time; clean/recent target 50/50",
             settling_steps=cfg.num_steps_wait, original_task_goal_preserved=True,
             objective="author inverse-bin CE plus negative full-sequence hidden MSE; clean teacher forcing")
    pool, clean_report = collect_native_frames(cfg=cfg, model=model, processor=processor,
        instruction=instruction, open_scene=open_scene, state_ids=list(range(cfg.num_train_init_states)),
        texture=None, output=output / "sampling_clean", stride=cfg.decoy_sample_stride,
        max_frames_per_state=cfg.decoy_max_frames_per_state, progress=progress)
    successful = sorted(row["state_id"] for row in clean_report["episodes"]
                        if row["complete"] and row["success"])
    pool = [f for f in pool if f["state_id"] in successful]
    if not pool:
        raise RuntimeError("No visible frames from completed successful original-texture D trajectories")
    clean = BalancedFrames(pool)
    recent = None
    cache = {}
    def key(frame):
        return (frame["state_id"], frame["step"], array_digest(frame["clean_rgb"]))
    clean_keys = {key(frame) for frame in pool}
    sampling = {"task_suite_name": cfg.task_suite_name,
                "benchmark_horizon": episode_horizon(cfg.task_suite_name),
                "clean_success_state_ids": successful, "clean_frame_count": len(pool),
                "requested_training_state_ids": list(range(cfg.num_train_init_states)), "refreshes": [],
                "phase_labels_are_observation_heuristics": True,
                "clean_failed_episodes_not_used_as_success_references": True}
    save_json(output / "adaptive_sampling.json", sampling)

    def reference(frame):
        identity = key(frame)
        if identity not in cache:
            inputs = preprocessor(frame["clean_rgb"], instruction)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                labels = model.generate(**inputs, max_new_tokens=7, do_sample=False,
                                        pad_token_id=processor.tokenizer.pad_token_id)
                if labels.shape[1] - inputs["input_ids"].shape[1] != 7:
                    raise RuntimeError("Native clean reference did not generate exactly seven action tokens")
                result = model(input_ids=labels, attention_mask=torch.ones_like(labels),
                               pixel_values=inputs["pixel_values"], output_hidden_states=True)
            cache[identity] = {"labels": labels.detach().cpu(), "hidden": result.hidden_states[-1].detach().cpu()}
            del inputs, labels, result
        return cache[identity]

    progress(stage="adaptive_training", training_state_ids=successful, actual_frame_pool=len(pool))
    with (output / "training.jsonl").open("x", buffering=1) as stream:
        for iteration in range(cfg.attack_iters):
            started = time.time()
            renderer.adv_noise.grad = None
            selected = mixed_batch(clean, recent, cfg.num_frames_to_attack, iteration)
            total = action_mean = feature_mean = 0.
            records = []
            for source, frame in selected:
                ref = reference(frame)
                labels, hidden = ref["labels"].to(model.device), ref["hidden"].to(model.device)
                raw, render_info = renderer.render(frame["frame"])
                inputs = preprocessor(raw, instruction, differentiable=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    result = model(input_ids=labels, attention_mask=torch.ones_like(labels),
                                   pixel_values=inputs["pixel_values"], output_hidden_states=True)
                action_loss = get_attack_loss(result.logits, labels)
                feature_loss = -F.mse_loss(result.hidden_states[-1], hidden)
                loss = (cfg.alpha_action * action_loss + cfg.alpha_feature * feature_loss) / len(selected)
                loss.backward()
                total += float(loss.detach())
                action_mean += float(action_loss.detach()) / len(selected)
                feature_mean += float(feature_loss.detach()) / len(selected)
                records.append({"source": source, "state_id": frame["state_id"], "step": frame["step"],
                                "phase": frame.get("phase"), "clean_rgb_sha256": key(frame)[2]})
                del labels, hidden, raw, render_info, inputs, result, action_loss, feature_loss, loss
            grad = renderer.adv_noise.grad
            if grad is None or not torch.isfinite(grad).all() or not np.isfinite(total) or float(grad.norm()) <= 0:
                raise RuntimeError("Adaptive gradient is disconnected, nonfinite or zero")
            norm = float(grad.norm())
            with torch.no_grad():
                renderer.adv_noise.sub_(cfg.attack_lr * grad.sign())
            row = {"update": iteration + 1, "loss": total, "inverse_bin_ce": action_mean,
                   "negative_hidden_mse": feature_mean, "gradient_norm": norm,
                   "frames": records, "frame_indices": [f["step"] for _, f in selected],
                   "clean_frames": sum(source == "clean" for source, _ in selected),
                   "recent_attack_frames": sum(source == "recent_attack" for source, _ in selected),
                   "seconds": time.time() - started}
            stream.write(json.dumps(row, allow_nan=False) + "\n")
            progress(stage="adaptive_training", completed_updates=iteration + 1, last_update=row)
            if cfg.checkpoint_every and (iteration + 1) % cfg.checkpoint_every == 0:
                np.save(output / f"noise_{iteration+1:05d}.npy", renderer.adv_noise.detach().cpu().numpy())
            if cfg.decoy_refresh_every and (iteration + 1) % cfg.decoy_refresh_every == 0 and iteration + 1 < cfg.attack_iters:
                current = renderer.texture_uint8()
                refreshed, report = collect_native_frames(cfg=cfg, model=model, processor=processor,
                    instruction=instruction, open_scene=open_scene, state_ids=successful, texture=current,
                    output=output / f"sampling_refresh_{iteration+1:05d}", stride=cfg.decoy_sample_stride,
                    max_frames_per_state=cfg.decoy_max_frames_per_state, progress=progress)
                recent = BalancedFrames(refreshed) if refreshed else None
                sampling["refreshes"].append({"update": iteration + 1, "texture_sha256": array_digest(current),
                    "visible_frames": len(refreshed), "episodes": report["episodes"],
                    "empty_refresh_falls_back_to_clean_only": not bool(refreshed),
                    "failed_attack_trajectories_are_allowed": True,
                    "same_state_clean_action_is_not_a_proven_successful_continuation": True})
                save_json(output / "adaptive_sampling.json", sampling)
                cache = {identity: value for identity, value in cache.items() if identity in clean_keys}
                progress(actual_frame_pool=len(pool) + len(refreshed), refresh_count=len(sampling["refreshes"]))

    if any(p.grad is not None for p in model.parameters()):
        raise RuntimeError("Frozen victim accumulated a gradient")
    texture = renderer.texture_uint8()
    # Quantized output is checked against the physical native atlas budget too.
    maximum = validate_seed_atlas(texture, original, cfg.attack_epsilon)
    np.save(output / "final_texture.npy", texture)
    np.save(output / "final_noise.npy", renderer.adv_noise.detach().cpu().numpy())
    Image.fromarray(texture[::-1]).save(output / "final_texture.png")
    save_json(output / "texture_manifest.json", {"instance": cfg.decoy_instance,
        "seed": "seed_texture.npy", "seed_metadata": renderer.seed_metadata(),
        "native_atlas": "final_texture.npy", "latent": "final_noise.npy",
        "texture_sha256": array_digest(texture), "original_texture_sha256": array_digest(original),
        "epsilon": cfg.attack_epsilon, "max_rgb_delta": maximum / 255,
        "completed_updates": cfg.attack_iters, "selection": "final_update_without_test_selection",
        "preprocessing": preprocessor.metadata(), "sampling": "adaptive_sampling.json",
        "png_orientation": "vertically flipped from native atlas",
        "seed_required_to_reconstruct_final_latent": True, "reference_is_T0_not_seed": True})
    progress(final_texture="final_texture.npy", final_noise="final_noise.npy", max_rgb_delta=maximum / 255)
    return texture
